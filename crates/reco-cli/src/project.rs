//! Project manifest CLI (`reco project init | inspect | stitch`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Context;
use clap::{Args as ClapArgs, Subcommand};
use reco_io::project::group::{
    ChapterMedia, GroupingOptions, build_project_from_takes, group_camera_chapters,
    probe_chapter_media, scan_video_dir,
};
use reco_io::project::run::{
    ProjectExportMode, ProjectRunHooks, ProjectRunOptions, run_project_job,
};
use reco_io::project::{DEFAULT_PROJECT_FILENAME, PeriodSource, Project, ProjectSelection};

use crate::{OutputSize, helpers, parse_blend, parse_max_width, parse_seam_offset, stitch};

/// Top-level arguments for `reco project`.
#[derive(ClapArgs, Debug)]
pub(crate) struct Args {
    #[command(subcommand)]
    pub(crate) command: ProjectCommand,
}

impl Args {
    /// Whether this command emits machine-readable JSON on stdout.
    pub(crate) fn is_json_stdout(&self) -> bool {
        matches!(
            &self.command,
            ProjectCommand::Init(a) if a.json
        ) || matches!(
            &self.command,
            ProjectCommand::Inspect(a) if a.json
        )
    }

    /// Whether this command is a lightweight metadata operation (or an oversized manifest
    /// guaranteed to be rejected before execution) that should not write Chrome profiling
    /// traces when compiled with `--features profiling`.
    #[cfg(feature = "profiling")]
    pub(crate) fn skips_profiling_trace(&self) -> bool {
        match &self.command {
            ProjectCommand::Init(_) | ProjectCommand::Inspect(_) => true,
            ProjectCommand::Stitch(args) => std::fs::metadata(&args.manifest)
                .is_ok_and(|m| m.is_file() && m.len() > MAX_MANIFEST_BYTES),
        }
    }

    /// Register input/output paths that profiling must not clobber.
    #[cfg(feature = "profiling")]
    pub(crate) fn collect_protected_paths(&self, protected: &mut crate::profiling::ProtectedPaths) {
        if let ProjectCommand::Stitch(args) = &self.command {
            protected.push_literal(&args.manifest);
            if let Some(cal) = &args.calibration {
                protected.push_literal(cal);
            }
            if let Some(out) = &args.output {
                protected.push_ffmpeg_path(out);
            }
            if let Some(dir) = &args.output_dir {
                protected.push_directory(Path::new(dir));
            }
            if let Some(model) = &args.model {
                protected.push_model(model);
            }
            if let Some(cfg) = &args.panner_config {
                protected.push_literal(cfg);
            }
            if let Some(reco_io::output::AudioMode::External(path)) = &args.audio_source {
                if let Some(raw) = path.to_str() {
                    protected.push_ffmpeg_path(raw);
                } else {
                    protected.push_literal(path);
                }
            }
            if let Some(comm) = &args.commentary {
                if let Some(raw) = comm.to_str() {
                    protected.push_ffmpeg_path(raw);
                } else {
                    protected.push_literal(comm);
                }
            }
            collect_manifest_protected_paths(&args.manifest, protected);
        }
    }
}

/// Subcommands under `reco project`.
#[derive(Subcommand, Debug)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum ProjectCommand {
    /// Group split camera chapters into a portable `reco-project.json` manifest.
    Init(InitArgs),
    /// Validate a project manifest and inspect its resolved periods, chapters, and files.
    Inspect(InspectArgs),
    /// Stitch selected periods and clips from a project manifest.
    Stitch(ProjectStitchArgs),
}

/// Arguments for `reco project init`.
#[derive(ClapArgs, Debug)]
pub(crate) struct InitArgs {
    /// Camera chapter source (repeatable, one per camera in projection order).
    /// Each value may be a directory of chapter videos or a `;`-separated list of files.
    #[arg(long = "camera", value_name = "DIR_OR_FILES", required = true)]
    pub(crate) cameras: Vec<String>,

    /// Destination path for the generated project manifest.
    #[arg(short, long, default_value = DEFAULT_PROJECT_FILENAME)]
    pub(crate) output: PathBuf,

    /// Optional default calibration JSON path stored relative to the manifest.
    #[arg(short, long)]
    pub(crate) calibration: Option<PathBuf>,

    /// Optional human-readable project title.
    #[arg(long)]
    pub(crate) title: Option<String>,

    /// Maximum gap (seconds) between consecutive chapters in the same continuous take.
    #[arg(long, default_value_t = 15.0)]
    pub(crate) max_chapter_gap: f64,

    /// Maximum overlap (seconds) tolerated between consecutive chapters in one take.
    #[arg(long, default_value_t = 5.0)]
    pub(crate) max_chapter_overlap: f64,

    /// Maximum start-time skew (seconds) tolerated when pairing takes across cameras.
    #[arg(long, default_value_t = 120.0)]
    pub(crate) max_take_skew: f64,

    /// Emit machine-readable JSON summary to stdout.
    #[arg(long)]
    pub(crate) json: bool,
}

/// Arguments for `reco project inspect`.
#[derive(ClapArgs, Debug)]
pub(crate) struct InspectArgs {
    /// Path to the project manifest JSON file.
    pub(crate) manifest: PathBuf,

    /// Emit machine-readable JSON to stdout.
    #[arg(long)]
    pub(crate) json: bool,
}

/// Arguments for `reco project stitch`.
#[derive(ClapArgs, Debug)]
pub(crate) struct ProjectStitchArgs {
    /// Path to the project manifest JSON file.
    pub(crate) manifest: PathBuf,

    /// Select specific period IDs to export (repeatable; preserves given order).
    #[arg(long = "period", value_name = "ID", conflicts_with = "group")]
    pub(crate) periods: Vec<String>,

    /// Select all periods belonging to this logical group slug.
    #[arg(long, value_name = "GROUP", conflicts_with = "periods")]
    pub(crate) group: Option<String>,

    /// Export one output file per period/clip into this directory.
    #[arg(long, value_name = "DIR", conflicts_with = "output")]
    pub(crate) output_dir: Option<String>,

    /// Combine all selected periods/clips into one chaptered output video file.
    #[arg(short, long, value_name = "FILE", conflicts_with = "output_dir")]
    pub(crate) output: Option<String>,

    /// Fallback calibration JSON path for periods that do not specify one.
    #[arg(short, long)]
    pub(crate) calibration: Option<PathBuf>,

    /// Override audio source for all selected periods (zero-based camera index, 'external:<PATH_OR_URL>', or 'none').
    #[arg(long, value_parser = stitch::input::parse_audio_source)]
    pub(crate) audio_source: Option<reco_io::output::AudioMode>,

    /// Enable standard outdoor sports audio cleanup (100 Hz wind high-pass filter and loudness leveler).
    #[arg(long, default_value_t = false)]
    pub(crate) audio_cleanup: bool,

    /// Enable 2nd-order Butterworth wind high-pass filter at cutoff HZ (20..=500; overrides --audio-cleanup default).
    #[arg(long, value_name = "HZ", value_parser = stitch::input::parse_audio_highpass)]
    pub(crate) audio_highpass: Option<f32>,

    /// Enable real-time loudness leveling with noise gate and soft-knee peak limiter.
    #[arg(long, default_value_t = false)]
    pub(crate) audio_level: bool,

    /// External commentary audio file, pipe/FIFO, or stream URL mixed over primary audio with auto-ducking.
    #[arg(long, value_name = "PATH_OR_URL")]
    pub(crate) commentary: Option<PathBuf>,

    /// Commentary track gain in dB (-24.0..=24.0, default 0.0).
    #[arg(
        long,
        value_name = "DB",
        default_value_t = 0.0,
        allow_hyphen_values = true,
        value_parser = stitch::input::parse_commentary_gain_db
    )]
    pub(crate) commentary_gain_db: f32,

    /// Automatic primary-bed ducking attenuation in dB when commentary voice is active (-24.0..=0.0, default -10.0; 0 disables ducking).
    #[arg(
        long,
        value_name = "DB",
        default_value_t = reco_io::output::DEFAULT_COMMENTARY_DUCKING_DB,
        allow_hyphen_values = true,
        value_parser = stitch::input::parse_commentary_ducking_db
    )]
    pub(crate) commentary_ducking_db: f32,

    /// Commentary timestamp delay offset in milliseconds (`auto` aligns to pipeline delay, or signed milliseconds).
    #[arg(
        long,
        value_name = "MS",
        default_value = "auto",
        allow_hyphen_values = true,
        value_parser = stitch::input::parse_audio_delay_ms
    )]
    pub(crate) commentary_delay_ms: reco_io::output::AudioDelaySync,

    /// Output sizing mode (`native` derives dimensions and fixed pose from calibration).
    #[arg(
        long,
        value_enum,
        conflicts_with_all = ["width", "height", "model"]
    )]
    pub(crate) size: Option<OutputSize>,

    /// Maximum output width in pixels when using `--size native`.
    #[arg(long, requires = "size", value_parser = parse_max_width)]
    pub(crate) max_width: Option<u32>,

    /// Output width in pixels (default: 1920). Conflicts with `--size native`.
    #[arg(long)]
    pub(crate) width: Option<u32>,

    /// Output height in pixels (default: 1080). Conflicts with `--size native`.
    #[arg(long)]
    pub(crate) height: Option<u32>,

    /// Hard cap on output frames per rendered entry (must be >= 1).
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) max_frames: Option<u64>,

    /// Force a specific encoder (e.g., h264_nvenc, hevc_nvenc, libx264).
    #[arg(long)]
    pub(crate) encoder: Option<String>,

    /// VAAPI render node or NVENC GPU index. Requires `--encoder`.
    #[arg(long, requires = "encoder")]
    pub(crate) encoder_device: Option<String>,

    /// Output codec (`h264`, `hevc`, `av1`).
    #[arg(long)]
    pub(crate) codec: Option<String>,

    /// Output bit depth (`auto`, `8`, `10`).
    #[arg(long, default_value = "auto")]
    pub(crate) bit_depth: reco_io::output::BitDepthPolicy,

    /// HDR-to-SDR tone-mapping (`auto`, `off`, `bt2390`, `reinhard`).
    #[arg(long, default_value = "auto")]
    pub(crate) tone_map: reco_io::output::ToneMapPolicy,

    /// Single-pass color grading preset (`none`, `daylight`, `dramatic`, `vivid`, `auto`).
    #[arg(long, default_value = "none")]
    pub(crate) color_preset: reco_core::render::color::ColorGradePreset,

    /// Dynamic inter-camera exposure and color matching (`off` or `auto`).
    #[arg(long, default_value = "off")]
    pub(crate) color_match: reco_core::render::color::ColorMatchMode,

    /// Quality preset (`fast`, `balanced`, `high`).
    #[arg(long, default_value = "balanced")]
    pub(crate) quality: String,

    /// Explicit normalized quality (0-100); overrides `--quality`.
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub(crate) quality_value: Option<u8>,

    /// Override encoder speed preset (e.g., `ultrafast`, `p4`, `medium`).
    #[arg(long)]
    pub(crate) preset: Option<String>,

    /// Output container format (`mp4`, `fmp4`, `mkv`, `mov`).
    #[arg(long)]
    pub(crate) container: Option<String>,

    /// Seam blend width in radians (0.0-0.5).
    #[arg(long, value_parser = parse_blend)]
    pub(crate) blend: Option<f32>,

    /// Seam horizontal offset in radians.
    #[arg(long, value_parser = parse_seam_offset)]
    pub(crate) seam_offset: Option<f32>,

    /// Draw a bright red vertical seam debug line on the output.
    #[arg(long, default_value_t = false)]
    pub(crate) show_seam_line: bool,

    /// Disable GPU zero-copy decode (deliver host frames while keeping HW decode).
    #[arg(long, default_value_t = false)]
    pub(crate) no_zero_copy: bool,

    /// Use CPU software stitching and encoding.
    #[arg(long, default_value_t = false)]
    pub(crate) cpu: bool,

    /// Optional ONNX/TensorRT detection model for AI camera tracking.
    #[arg(long)]
    pub(crate) model: Option<String>,

    /// Run AI detection every N frames.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) detection_interval: u64,

    /// Lookahead window in seconds for AI tracking (0 disables lookahead).
    #[arg(long, default_value_t = 10.0)]
    pub(crate) lookahead: f64,

    /// Lookahead frame-retention strategy (`auto`, `in-memory`, `two-pass`, `packet-ring`).
    #[arg(long, default_value = "auto")]
    pub(crate) lookahead_mode: reco_core::session::LookaheadPolicy,

    /// Memory budget for lookahead frame buffering, in MiB.
    #[arg(long = "lookahead-memory-mb", value_name = "MB")]
    pub(crate) lookahead_memory_mb: Option<u64>,

    /// Tracking panner mode (`field`, `ball`, `sweep`).
    #[arg(long, default_value = "field", value_parser = ["field", "ball", "sweep"])]
    pub(crate) tracking: String,

    /// FieldPanner tuning JSON (field mode).
    #[arg(long)]
    pub(crate) panner_config: Option<String>,

    /// Named FieldPanner preset (`broadcast`, `action`, `frame_all`).
    #[arg(long)]
    pub(crate) panner_preset: Option<String>,
}

/// Dispatch `reco project <subcommand>`.
pub(crate) fn run_project(args: Args, interrupted: &Arc<AtomicBool>) -> anyhow::Result<()> {
    match args.command {
        ProjectCommand::Init(init_args) => run_init(init_args, interrupted),
        ProjectCommand::Inspect(inspect_args) => run_inspect(inspect_args),
        ProjectCommand::Stitch(stitch_args) => run_stitch(stitch_args, interrupted),
    }
}

#[cfg(feature = "profiling")]
const MAX_MANIFEST_BYTES: u64 = 1_048_576;

#[cfg(feature = "profiling")]
fn collect_manifest_protected_paths(
    manifest_path: &Path,
    protected: &mut crate::profiling::ProtectedPaths,
) {
    use std::io::Read;

    let base_dir = manifest_base_dir(manifest_path);
    let push_path = |protected: &mut crate::profiling::ProtectedPaths, p: &Path| {
        if let Some(raw) = p.to_str() {
            protected.push_ffmpeg_path(raw);
        } else {
            protected.push_literal(p);
        }
    };

    if let Ok(project) = Project::from_file(manifest_path) {
        if let Some(cal) = &project.calibration {
            if let Ok(resolved) =
                reco_io::project::resolve_manifest_path(base_dir, "calibration", cal)
            {
                protected.push_literal(resolved);
            } else {
                protected.push_literal(base_dir.join(cal));
            }
        }
        if let Ok(periods) = project.resolve_all(base_dir) {
            for period in periods {
                for path in period.source.file_paths() {
                    push_path(protected, path);
                }
                if let Some(cal) = period.calibration {
                    protected.push_literal(cal);
                }
                if let reco_io::output::AudioMode::External(audio_path) = period.audio {
                    push_path(protected, &audio_path);
                }
            }
            return;
        }
    }

    // Best-effort bounded untyped JSON fallback so even a manifest with unknown fields or
    // validation errors still shields its referenced calibrations and media before
    // `profiling::init` opens the trace file.
    let Ok(file) = std::fs::File::open(manifest_path) else {
        return;
    };
    let mut raw = Vec::new();
    if file
        .take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut raw)
        .is_err()
        || raw.len() as u64 > MAX_MANIFEST_BYTES
    {
        return;
    }
    let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return;
    };
    if let Some(cal) = doc.get("calibration").and_then(serde_json::Value::as_str) {
        protected.push_literal(base_dir.join(cal));
    }
    if let Some(periods) = doc.get("periods").and_then(serde_json::Value::as_array) {
        for period in periods {
            if let Some(cal) = period
                .get("calibration")
                .and_then(serde_json::Value::as_str)
            {
                protected.push_literal(base_dir.join(cal));
            }
            if let Some(audio) = period.get("audio")
                && let Some(path) = audio.get("path").and_then(serde_json::Value::as_str)
            {
                push_path(protected, &base_dir.join(path));
            }
            if let Some(source) = period.get("source") {
                if let Some(path) = source.get("path").and_then(serde_json::Value::as_str) {
                    push_path(protected, &base_dir.join(path));
                }
                if let Some(cameras) = source.get("cameras").and_then(serde_json::Value::as_array) {
                    for cam in cameras {
                        if let Some(chapters) = cam.as_array() {
                            for ch in chapters.iter().filter_map(serde_json::Value::as_str) {
                                push_path(protected, &base_dir.join(ch));
                            }
                        }
                    }
                }
            }
        }
    }
}

fn manifest_base_dir(manifest_path: &Path) -> &Path {
    match manifest_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

fn expand_camera_input(raw: &str) -> anyhow::Result<Vec<PathBuf>> {
    let path = Path::new(raw);
    if path.is_dir() {
        let files = scan_video_dir(path)?;
        anyhow::ensure!(
            !files.is_empty(),
            "camera directory '{}' contains no supported video files",
            path.display()
        );
        return Ok(files);
    }

    let parsed: reco_io::FileInput = raw
        .parse()
        .map_err(|e| anyhow::anyhow!("invalid camera input '{raw}': {e}"))?;
    Ok(parsed.segments().to_vec())
}

fn run_init(args: InitArgs, interrupted: &Arc<AtomicBool>) -> anyhow::Result<()> {
    anyhow::ensure!(
        !interrupted.load(Ordering::Relaxed),
        "project init cancelled"
    );
    anyhow::ensure!(
        args.max_chapter_gap.is_finite() && args.max_chapter_gap >= 0.0,
        "--max-chapter-gap must be a finite non-negative number"
    );
    anyhow::ensure!(
        args.max_chapter_overlap.is_finite() && args.max_chapter_overlap >= 0.0,
        "--max-chapter-overlap must be a finite non-negative number"
    );
    anyhow::ensure!(
        args.max_take_skew.is_finite() && args.max_take_skew >= 0.0,
        "--max-take-skew must be a finite non-negative number"
    );

    let mut per_camera_media: Vec<Vec<ChapterMedia>> = Vec::with_capacity(args.cameras.len());
    let mut all_inputs: Vec<PathBuf> = Vec::new();

    for (cam_idx, raw_cam) in args.cameras.iter().enumerate() {
        anyhow::ensure!(
            !interrupted.load(Ordering::Relaxed),
            "project init cancelled"
        );
        let paths = expand_camera_input(raw_cam)
            .with_context(|| format!("camera {cam_idx} input failed"))?;
        let mut media = Vec::with_capacity(paths.len());
        for path in paths {
            anyhow::ensure!(
                !interrupted.load(Ordering::Relaxed),
                "project init cancelled"
            );
            let probed = probe_chapter_media(&path).with_context(|| {
                format!(
                    "camera {cam_idx}: failed to probe chapter '{}'",
                    path.display()
                )
            })?;
            all_inputs.push(path);
            media.push(probed);
        }
        per_camera_media.push(media);
    }

    // `Project::save` writes `&args.output` literally (not via FFmpeg protocol parsing), so
    // validate `&args.output` directly against both literal and FFmpeg-unwrapped input paths.
    let mut init_protected = crate::path_guard::ProtectedPaths::default();
    init_protected.push_source_inputs(&args.cameras);
    for input in &all_inputs {
        init_protected.push_literal(input);
        if let Some(raw) = input.to_str() {
            init_protected.push_ffmpeg_path(raw);
        }
    }
    if let Some(cal) = &args.calibration {
        init_protected.push_literal(cal);
    }
    // Validate with lexical/parent-aware resolution BEFORE creating missing directories so
    // paths like `new/../clip.mp4` cannot pass and then alias `clip.mp4` once `new/` exists.
    crate::path_guard::validate_against_protected(
        &args.output,
        &init_protected,
        "manifest output",
    )?;

    let base_dir = manifest_base_dir(&args.output);
    if !base_dir.exists() {
        std::fs::create_dir_all(base_dir).with_context(|| {
            format!("cannot create manifest directory '{}'", base_dir.display())
        })?;
    }
    crate::path_guard::validate_against_protected(
        &args.output,
        &init_protected,
        "manifest output",
    )?;

    let group_opts = GroupingOptions {
        max_chapter_gap_secs: args.max_chapter_gap,
        max_chapter_overlap_secs: args.max_chapter_overlap,
        max_take_start_skew_secs: args.max_take_skew,
        ..GroupingOptions::default()
    };
    let per_camera_takes: Vec<_> = per_camera_media
        .iter()
        .map(|chapters| group_camera_chapters(chapters, &group_opts))
        .collect();
    let mut built = build_project_from_takes(
        &per_camera_takes,
        base_dir,
        args.calibration.as_deref(),
        &group_opts,
    )?;
    built.project.title = args.title;

    anyhow::ensure!(
        !interrupted.load(Ordering::Relaxed),
        "project init cancelled"
    );
    built.project.save(&args.output)?;

    for warning in &built.warnings {
        eprintln!("WARNING: {warning}");
    }

    if args.json {
        let summary = serde_json::json!({
            "manifest": args.output.display().to_string(),
            "title": built.project.title,
            "calibration": built.project.calibration,
            "periods": built.project.periods.len(),
            "warnings": built.warnings.iter().map(ToString::to_string).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "Created project manifest '{}' with {} period(s)",
            args.output.display(),
            built.project.periods.len()
        );
        for period in &built.project.periods {
            let desc = match &period.source {
                PeriodSource::Cameras { cameras } => {
                    let counts: Vec<String> = cameras.iter().map(|c| c.len().to_string()).collect();
                    format!(
                        "{} camera(s), chapters [{}]",
                        cameras.len(),
                        counts.join(", ")
                    )
                }
                PeriodSource::Stacked {
                    rows,
                    cols,
                    camera_count,
                    ..
                } => format!("stacked {rows}x{cols} ({camera_count} cameras)"),
            };
            println!("  - {}: {desc}", period.id);
        }
    }
    Ok(())
}

fn run_inspect(args: InspectArgs) -> anyhow::Result<()> {
    let project = Project::from_file(&args.manifest)?;
    let base_dir = manifest_base_dir(&args.manifest);
    let resolved = project.resolve_all(base_dir)?;

    let mut missing_paths: Vec<PathBuf> = Vec::new();
    let default_cal_resolved = project
        .calibration
        .as_deref()
        .map(|raw| reco_io::project::resolve_manifest_path(base_dir, "calibration", raw))
        .transpose()?;
    if let Some(cal) = &default_cal_resolved
        && !cal.exists()
    {
        missing_paths.push(cal.clone());
    }
    let mut period_summaries = Vec::with_capacity(resolved.len());

    for (raw, res) in project.periods.iter().zip(resolved.iter()) {
        let mut period_missing = Vec::new();
        for p in res.source.file_paths() {
            if !p.exists() {
                period_missing.push(p.display().to_string());
                if !missing_paths.contains(&p.to_path_buf()) {
                    missing_paths.push(p.to_path_buf());
                }
            }
        }
        if let Some(cal) = &res.calibration
            && !cal.exists()
        {
            period_missing.push(cal.display().to_string());
            if !missing_paths.contains(cal) {
                missing_paths.push(cal.clone());
            }
        }
        let chapter_counts = match &raw.source {
            PeriodSource::Cameras { cameras } => cameras.iter().map(Vec::len).collect::<Vec<_>>(),
            PeriodSource::Stacked { .. } => vec![1],
        };
        period_summaries.push(serde_json::json!({
            "id": res.id,
            "label": res.label,
            "group": res.group,
            "source_kind": match &raw.source {
                PeriodSource::Cameras { .. } => "cameras",
                PeriodSource::Stacked { .. } => "stacked",
            },
            "cameras": raw.source.camera_count(),
            "chapters_per_camera": chapter_counts,
            "calibration": res.calibration.as_ref().map(|p| p.display().to_string()),
            "sync": res.sync().map(|s| serde_json::json!({
                "offset_us": s.offset_us(),
                "drift_ppm": s.drift_ppm(),
            })),
            "audio": format!("{:?}", res.audio),
            "clips": res.clips.iter().map(|c| serde_json::json!({
                "start_secs": c.window.start(),
                "end_secs": c.window.end(),
                "label": c.label,
            })).collect::<Vec<_>>(),
            "missing_files": period_missing,
        }));
    }

    if args.json {
        let report = serde_json::json!({
            "schema_version": project.schema_version,
            "manifest": args.manifest.display().to_string(),
            "title": project.title,
            "default_calibration": project.calibration,
            "periods": period_summaries,
            "all_files_present": missing_paths.is_empty(),
        });
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Project: {} ({} period(s))",
            project
                .title
                .as_deref()
                .unwrap_or_else(|| args.manifest.to_str().unwrap_or("<project>")),
            resolved.len()
        );
        if let Some(cal) = &project.calibration {
            let status = if default_cal_resolved.as_ref().is_some_and(|p| p.exists()) {
                ""
            } else {
                " [MISSING]"
            };
            println!("Default calibration: {cal}{status}");
        }
        for (raw, res) in project.periods.iter().zip(resolved.iter()) {
            let label_suffix = res
                .label
                .as_deref()
                .map(|l| format!(" ({l})"))
                .unwrap_or_default();
            let group_suffix = res
                .group
                .as_deref()
                .map(|g| format!(" [group: {g}]"))
                .unwrap_or_default();
            println!("  * {}{label_suffix}{group_suffix}", res.id);
            match &raw.source {
                PeriodSource::Cameras { cameras } => {
                    let counts: Vec<String> = cameras.iter().map(|c| c.len().to_string()).collect();
                    println!(
                        "    Source: {} camera(s), chapters [{}]",
                        cameras.len(),
                        counts.join(", ")
                    );
                }
                PeriodSource::Stacked {
                    path,
                    rows,
                    cols,
                    camera_count,
                } => {
                    println!("    Source: stacked {rows}x{cols} ({camera_count} cameras) {path}");
                }
            }
            if let Some(cal) = &res.calibration {
                let status = if cal.exists() { "" } else { " [MISSING]" };
                println!("    Calibration: {}{status}", cal.display());
            } else {
                println!("    Calibration: <none>");
            }
            if let Some(sync) = res.sync() {
                println!(
                    "    Sync: offset={:+.3} ms ({} us), drift={:.2} ppm",
                    sync.offset_ms(),
                    sync.offset_us(),
                    sync.drift_ppm()
                );
            }
            if !raw.clips.is_empty() {
                println!("    Clips: {}", raw.clips.len());
            }
        }
        if !missing_paths.is_empty() {
            eprintln!(
                "WARNING: {} referenced file(s) not found on disk:",
                missing_paths.len()
            );
            for p in &missing_paths {
                eprintln!("  - {}", p.display());
            }
        }
    }

    Ok(())
}

fn run_stitch(args: ProjectStitchArgs, interrupted: &Arc<AtomicBool>) -> anyhow::Result<()> {
    let export = match (args.output_dir.as_deref(), args.output.as_deref()) {
        (Some(dir), None) => ProjectExportMode::Separate {
            output_dir: PathBuf::from(dir),
            extension: None,
        },
        (None, Some(file)) => ProjectExportMode::Combined {
            output: PathBuf::from(file),
        },
        (None, None) => {
            anyhow::bail!("specify either --output-dir <DIR> or -o/--output <FILE>");
        }
        (Some(_), Some(_)) => {
            anyhow::bail!("--output-dir and -o/--output are mutually exclusive");
        }
    };

    let selection = if !args.periods.is_empty() {
        ProjectSelection::Periods(args.periods.clone())
    } else if let Some(group) = &args.group {
        ProjectSelection::Group(group.clone())
    } else {
        ProjectSelection::All
    };

    let project = Project::from_file(&args.manifest)?;
    let base_dir = manifest_base_dir(&args.manifest);

    let codec = args
        .codec
        .as_deref()
        .map(str::parse)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let quality = match args.quality_value {
        Some(v) => reco_io::output::Quality::Value(v),
        None => args.quality.parse().map_err(anyhow::Error::msg)?,
    };
    let container = args
        .container
        .as_deref()
        .map(str::parse)
        .transpose()
        .map_err(|e: String| anyhow::anyhow!("{e} (expected mp4, fmp4, mkv, mov, or flv)"))?;

    if args.max_width.is_some() && !matches!(args.size, Some(OutputSize::Native)) {
        anyhow::bail!("--max-width requires --size native");
    }
    if matches!(args.size, Some(OutputSize::Native)) {
        anyhow::ensure!(
            args.model.is_none() && args.tracking != "sweep",
            "--size native uses a fixed panorama pose and cannot be combined with --model or --tracking sweep"
        );
    }
    let geometry = if matches!(args.size, Some(OutputSize::Native)) {
        reco_io::OutputGeometry::NativePanorama {
            max_width: args.max_width,
        }
    } else {
        const MAX_DIM: u32 = 8192;
        let w = args.width.unwrap_or(1920);
        let h = args.height.unwrap_or(1080);
        anyhow::ensure!(
            (1..=MAX_DIM).contains(&w) && (1..=MAX_DIM).contains(&h),
            "Output dimensions {w}x{h} out of range: must be 1..={MAX_DIM}"
        );
        reco_io::OutputGeometry::Fixed {
            width: w,
            height: h,
            fixed_pose: None,
        }
    };

    let mut cli_protected = crate::path_guard::ProtectedPaths::default();
    cli_protected.push_literal(&args.manifest);
    if let Some(model) = &args.model {
        cli_protected.push_model(model);
    }
    if let Some(cfg) = &args.panner_config {
        cli_protected.push_literal(cfg);
    }
    if let Some(reco_io::output::AudioMode::External(path)) = &args.audio_source {
        if let Some(raw) = path.to_str() {
            cli_protected.push_ffmpeg_path(raw);
        } else {
            cli_protected.push_literal(path);
        }
    }
    if let Some(comm) = &args.commentary {
        if let Some(raw) = comm.to_str() {
            cli_protected.push_ffmpeg_path(raw);
        } else {
            cli_protected.push_literal(comm);
        }
    }
    match &export {
        ProjectExportMode::Combined { output } => {
            crate::path_guard::validate_against_protected(
                reco_io::output::local_ffmpeg_path(output),
                &cli_protected,
                "output path",
            )?;
        }
        ProjectExportMode::Separate { output_dir, .. } => {
            crate::path_guard::validate_against_protected(
                output_dir,
                &cli_protected,
                "output directory",
            )?;
            let ext = match container.unwrap_or(reco_io::output::Container::Mp4) {
                reco_io::output::Container::Mov => "mov",
                reco_io::output::Container::Mkv => "mkv",
                reco_io::output::Container::Flv => "flv",
                _ => "mp4",
            };
            // Validate every planned output path (including existing symlinks inside `output_dir`
            // targeting files inside a model bundle directory) before starting any render.
            for period in project.resolve_selection(base_dir, &selection)? {
                let multi_clip = period.clips.len() > 1;
                for clip_index in 0..period.clips.len() {
                    let filename = if multi_clip {
                        format!("{}_clip{:02}.{ext}", period.id, clip_index + 1)
                    } else {
                        format!("{}.{ext}", period.id)
                    };
                    crate::path_guard::validate_against_protected(
                        &output_dir.join(filename),
                        &cli_protected,
                        "output path",
                    )?;
                }
            }
        }
    }

    #[cfg(not(feature = "autocam"))]
    if args.model.is_some() || args.tracking == "sweep" {
        anyhow::bail!("AI tracking is unavailable in this build");
    }
    #[cfg(feature = "autocam")]
    let tracking_mode = helpers::parse_tracking_mode(&args.tracking)?;

    let lookahead_memory_bytes = args
        .lookahead_memory_mb
        .map(|mb| {
            usize::try_from(mb.saturating_mul(1024 * 1024))
                .map_err(|_| anyhow::anyhow!("--lookahead-memory-mb {mb} exceeds usize"))
        })
        .transpose()?;
    let lookahead_secs = if args.model.is_some() && args.tracking != "sweep" {
        args.lookahead.max(0.0)
    } else {
        0.0
    };

    let commentary = stitch::input::resolve_commentary(
        args.commentary,
        args.commentary_gain_db,
        args.commentary_ducking_db,
        args.commentary_delay_ms,
    )
    .map_err(anyhow::Error::msg)?;

    let mut stitch_config = reco_io::StitchConfig {
        codec,
        bit_depth: args.bit_depth,
        tone_map: args.tone_map,
        color_grade: args.color_preset.mode(),
        color_match: args.color_match,
        quality,
        container,
        audio_cleanup: stitch::input::resolve_audio_cleanup(
            args.audio_cleanup,
            args.audio_highpass,
            args.audio_level,
        ),
        commentary,
        geometry,
        encoder_name: args.encoder.clone(),
        encoder_device: args.encoder_device.clone(),
        preset: args.preset.clone(),
        max_frames: args.max_frames,
        blend_width: args.blend,
        seam_offset: args.seam_offset,
        show_seam_line: args.show_seam_line,
        force_cpu_decode: args.no_zero_copy,
        cpu_stitch: args.cpu,
        lookahead_secs,
        lookahead_policy: args.lookahead_mode,
        lookahead_memory_bytes,
        ..Default::default()
    };
    stitch_config
        .protected_inputs
        .extend(cli_protected.files.iter().cloned());

    #[cfg(feature = "autocam")]
    let panner_cfg: Option<reco_autocam::panners::FieldPannerConfig> = {
        use reco_autocam::panners::{FieldPannerConfig, PRESET_NAMES};
        let base = match args.panner_preset.as_deref() {
            Some(name) => Some(FieldPannerConfig::from_preset_name(name).ok_or_else(|| {
                anyhow::anyhow!(
                    "unknown --panner-preset '{name}' (expected: {})",
                    PRESET_NAMES.join(", ")
                )
            })?),
            None => None,
        };
        match args.panner_config.as_deref() {
            Some(path) => {
                let contents = std::fs::read_to_string(path)
                    .with_context(|| format!("failed to read --panner-config '{path}'"))?;
                let cfg = if let Some(b) = base {
                    let mut v = serde_json::to_value(&b).expect("config serializes");
                    let over: serde_json::Value = serde_json::from_str(&contents)
                        .with_context(|| format!("failed to parse --panner-config '{path}'"))?;
                    if let (Some(bm), serde_json::Value::Object(om)) = (v.as_object_mut(), over) {
                        bm.extend(om);
                    }
                    serde_json::from_value(v)
                        .with_context(|| format!("invalid --panner-config '{path}'"))?
                } else {
                    serde_json::from_str(&contents)
                        .with_context(|| format!("invalid --panner-config '{path}'"))?
                };
                Some(cfg)
            }
            None => base,
        }
    };

    #[cfg(feature = "autocam")]
    let model_path = args.model.clone();
    #[cfg(feature = "autocam")]
    let detection_interval = args.detection_interval;

    let make_stitch_hooks: reco_io::project::run::StitchHooksFactory =
        Box::new(move |_period, _clip_idx| {
            let progress = helpers::ProgressReporter::new(10);
            #[cfg(feature = "autocam")]
            let on_session: Option<reco_io::stitch_job::SessionHook> = {
                if tracking_mode == reco_autocam::TrackingMode::Sweep {
                    Some(Box::new(|session, _source| {
                        let max_fov = session
                            .prepare_coverage()
                            .map_err(|e| reco_io::StitchError::Other(e.to_string()))?;
                        let sweep_fov = (max_fov * 0.8).clamp(1.0, 50.0);
                        session.set_panner(Box::new(
                            reco_autocam::panners::SweepPanner::new(0.8, 10.0).with_fov(sweep_fov),
                        ));
                        Ok(())
                    }))
                } else if let Some(ref model) = model_path {
                    let model = model.clone();
                    let cfg = panner_cfg.clone();
                    Some(Box::new(move |session, source| {
                        let is_10bit = source
                            .gpu_pixel_formats()
                            .contains(&reco_core::render::renderer::GpuPixelFormat::P010);
                        let mut ac = reco_autocam::AutocamConfig::new(&model)
                            .with_tracking_mode(tracking_mode)
                            .with_detection_interval(detection_interval)
                            .with_10bit(is_10bit);
                        if tracking_mode == reco_autocam::TrackingMode::Ball {
                            ac.confidence_threshold = Some(0.25);
                        }
                        if let Some(c) = cfg {
                            ac.field_panner_config = Some(c);
                        }
                        let ok = reco_autocam::setup_autocam(
                            session,
                            &ac,
                            source.info().fps as f32,
                            source.is_gpu_resident(),
                        )
                        .map_err(|e| reco_io::StitchError::Other(format!("autocam setup: {e}")))?;
                        if !ok {
                            return Err(reco_io::StitchError::Other(
                                "tracking unavailable in current decode mode; pass --no-zero-copy"
                                    .into(),
                            ));
                        }
                        Ok(())
                    }))
                } else {
                    None
                }
            };
            #[cfg(not(feature = "autocam"))]
            let on_session = None;

            reco_io::StitchHooks {
                on_progress: Some(Box::new(move |p: &reco_core::session::FrameProgress| {
                    progress.report_phase_with_elapsed(p.phase, p.frames_completed, p.elapsed);
                })),
                on_session,
                ..Default::default()
            }
        });

    let hooks = ProjectRunHooks {
        on_entry_start: Some(Box::new(|idx, total, period, clip_idx, out| {
            println!(
                "[{}/{}] Period '{}' (clip {}) -> {}",
                idx + 1,
                total,
                period.id,
                clip_idx + 1,
                out.display()
            );
        })),
        on_entry_finish: Some(Box::new(|idx, total, entry| {
            println!(
                "[{}/{}] Done '{}': {} frames in {:.2}s ({:.1} fps)",
                idx + 1,
                total,
                entry.period_id,
                entry.frames_processed,
                entry.elapsed_secs,
                entry.fps
            );
        })),
        make_stitch_hooks: Some(make_stitch_hooks),
    };

    let result = run_project_job(
        &project,
        base_dir,
        ProjectRunOptions {
            selection,
            export,
            default_calibration: args.calibration,
            audio_override: args.audio_source,
            stitch_config,
        },
        hooks,
        interrupted,
    )?;

    if let Some(combined) = &result.combined_output {
        println!(
            "Combined project export complete: {} ({} chapter(s), {} frames in {:.2}s)",
            combined.display(),
            result.chapters_written,
            result.total_frames,
            result.total_elapsed_secs
        );
    } else {
        println!(
            "Project export complete: {} file(s), {} total frames in {:.2}s",
            result.entries.len(),
            result.total_frames,
            result.total_elapsed_secs
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn project_cli_parses_init_inspect_and_stitch_modes() {
        let init = crate::Cli::try_parse_from([
            "reco",
            "project",
            "init",
            "--camera",
            "left_dir",
            "--camera",
            "right_dir",
            "-o",
            "match/reco-project.json",
            "-c",
            "match/cal.json",
            "--title",
            "Final",
            "--json",
        ])
        .unwrap();
        let crate::Commands::Project(args) = init.command else {
            panic!("expected project command");
        };
        assert!(args.is_json_stdout());

        let inspect = crate::Cli::try_parse_from([
            "reco",
            "project",
            "inspect",
            "reco-project.json",
            "--json",
        ])
        .unwrap();
        let crate::Commands::Project(args) = inspect.command else {
            panic!("expected project command");
        };
        assert!(args.is_json_stdout());

        // --period and --group are mutually exclusive; --output and --output-dir are mutually exclusive.
        assert!(
            crate::Cli::try_parse_from([
                "reco",
                "project",
                "stitch",
                "reco-project.json",
                "--period",
                "p1",
                "--group",
                "g1",
                "-o",
                "out.mp4",
            ])
            .is_err()
        );
        assert!(
            crate::Cli::try_parse_from([
                "reco",
                "project",
                "stitch",
                "reco-project.json",
                "-o",
                "out.mp4",
                "--output-dir",
                "out_dir",
            ])
            .is_err()
        );

        let stitch_combined = crate::Cli::try_parse_from([
            "reco",
            "project",
            "stitch",
            "reco-project.json",
            "--period",
            "half-1",
            "--period",
            "half-2",
            "-o",
            "match.mp4",
            "--cpu",
        ])
        .unwrap();
        let crate::Commands::Project(args) = stitch_combined.command else {
            panic!("expected project command");
        };
        assert!(!args.is_json_stdout());
    }

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "reco-project-cli-test-{name}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn project_init_inspect_and_stitch_end_to_end() {
        let dir = TempDirGuard::new("e2e");
        let left_dir = dir.path().join("left");
        let right_dir = dir.path().join("right");
        std::fs::create_dir_all(&left_dir).unwrap();
        std::fs::create_dir_all(&right_dir).unwrap();

        let make_clip = |path: &Path| {
            let out = std::process::Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=gray:s=64x64:r=30:d=1",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                ])
                .arg(path)
                .output()
                .expect("ffmpeg fixture");
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
        };
        make_clip(&left_dir.join("GX010010.MP4"));
        make_clip(&left_dir.join("GX020010.MP4"));
        make_clip(&right_dir.join("GX010010.MP4"));
        make_clip(&right_dir.join("GX020010.MP4"));
        // macOS AppleDouble sidecar file must be ignored by directory expansion.
        std::fs::write(left_dir.join("._GX010010.MP4"), b"appledouble").unwrap();

        let cal_path = dir.path().join("cal.json");
        let cal = reco_core::calibration::Calibration::new(
            vec![
                reco_core::calibration::Lens::flat(64, 64),
                reco_core::calibration::Lens::flat(64, 64),
            ],
            reco_core::projection::CameraRig::dual_yaw(0.7, 0.05),
            reco_core::calibration::Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        cal.to_file(&cal_path).unwrap();

        let manifest = dir.path().join("reco-project.json");
        let stop = Arc::new(AtomicBool::new(false));
        run_project(
            Args {
                command: ProjectCommand::Init(InitArgs {
                    cameras: vec![
                        left_dir.to_string_lossy().into_owned(),
                        right_dir.to_string_lossy().into_owned(),
                    ],
                    output: manifest.clone(),
                    calibration: Some(cal_path),
                    title: Some("CLI E2E".into()),
                    max_chapter_gap: 15.0,
                    max_chapter_overlap: 5.0,
                    max_take_skew: 120.0,
                    json: false,
                }),
            },
            &stop,
        )
        .unwrap();
        assert!(manifest.exists());

        let loaded = Project::from_file(&manifest).unwrap();
        assert_eq!(loaded.periods.len(), 1);
        assert_eq!(loaded.calibration.as_deref(), Some("cal.json"));

        run_project(
            Args {
                command: ProjectCommand::Inspect(InspectArgs {
                    manifest: manifest.clone(),
                    json: true,
                }),
            },
            &stop,
        )
        .unwrap();

        let out_file = dir.path().join("combined.mp4");
        let parsed = crate::Cli::try_parse_from([
            "reco",
            "project",
            "stitch",
            manifest.to_str().unwrap(),
            "-o",
            out_file.to_str().unwrap(),
            "--width",
            "64",
            "--height",
            "64",
            "--encoder",
            "libx264",
            "--preset",
            "ultrafast",
            "--cpu",
            "--max-frames",
            "10",
        ])
        .unwrap();
        let crate::Commands::Project(args) = parsed.command else {
            panic!("expected project command");
        };
        run_project(args, &stop).unwrap();
        assert!(out_file.exists());

        // Capture package manifest emission helper creates a reloadable stacked manifest
        // and never overwrites an existing file or protected path.
        let replay = dir.path().join("session_raw.mkv");
        let primary = dir.path().join("session_out.mp4");
        let cal_for_replay = dir.path().join("cal.json");
        let mut protected = crate::path_guard::ProtectedPaths::default();
        protected.push_literal(&cal_for_replay);
        protected.push_ffmpeg_path(primary.to_str().unwrap());
        protected.push_ffmpeg_path(replay.to_str().unwrap());
        helpers::write_replay_capture_manifest(&replay, &cal_for_replay, &protected);
        let cap_manifest = reco_io::project::capture_package_manifest_path(&replay);
        assert!(cap_manifest.exists());
        let cap_proj = Project::from_file(&cap_manifest).unwrap();
        assert_eq!(cap_proj.calibration.as_deref(), Some("cal.json"));
        assert_eq!(cap_proj.periods.len(), 1);

        // Existing capture manifest must be preserved intact on re-run.
        let sentinel = b"{\"custom\":true}\n";
        std::fs::write(&cap_manifest, sentinel).unwrap();
        helpers::write_replay_capture_manifest(&replay, &cal_for_replay, &protected);
        assert_eq!(std::fs::read(&cap_manifest).unwrap(), sentinel);

        // Colliding protected path (e.g. `--events` or `--benchmark-json`) skips manifest creation.
        let replay2 = dir.path().join("session2_raw.mkv");
        let cap_manifest2 = reco_io::project::capture_package_manifest_path(&replay2);
        protected.push_literal(&cap_manifest2);
        helpers::write_replay_capture_manifest(&replay2, &cal_for_replay, &protected);
        assert!(!cap_manifest2.exists());

        // Pre-cancelled `reco project init` does not write the output manifest.
        let cancelled = Arc::new(AtomicBool::new(true));
        let cancel_manifest = dir.path().join("cancelled.reco-project.json");
        let cancel_err = run_project(
            Args {
                command: ProjectCommand::Init(InitArgs {
                    cameras: vec![
                        left_dir.to_string_lossy().into_owned(),
                        right_dir.to_string_lossy().into_owned(),
                    ],
                    output: cancel_manifest.clone(),
                    calibration: None,
                    title: None,
                    max_chapter_gap: 15.0,
                    max_chapter_overlap: 5.0,
                    max_take_skew: 120.0,
                    json: false,
                }),
            },
            &cancelled,
        )
        .unwrap_err();
        assert!(cancel_err.to_string().contains("cancelled"));
        assert!(!cancel_manifest.exists());

        // `--size native --tracking sweep` is rejected upfront.
        let parsed_bad = crate::Cli::try_parse_from([
            "reco",
            "project",
            "stitch",
            manifest.to_str().unwrap(),
            "-o",
            dir.path().join("sweep_native.mp4").to_str().unwrap(),
            "--size",
            "native",
            "--tracking",
            "sweep",
        ])
        .unwrap();
        let crate::Commands::Project(bad_args) = parsed_bad.command else {
            panic!("expected project command");
        };
        let sweep_err = run_project(bad_args, &stop).unwrap_err();
        assert!(sweep_err.to_string().contains("--size native"));

        // Output colliding with `--model`, `.labels`, or `--panner-config` is rejected.
        let model_file = dir.path().join("detector.onnx");
        let labels_file = dir.path().join("detector.labels");
        let panner_file = dir.path().join("panner.json");
        std::fs::write(&model_file, b"model").unwrap();
        std::fs::write(&labels_file, b"ball\n").unwrap();
        std::fs::write(&panner_file, b"{}").unwrap();
        for bad_out in [&model_file, &labels_file, &panner_file] {
            let parsed_col = crate::Cli::try_parse_from([
                "reco",
                "project",
                "stitch",
                manifest.to_str().unwrap(),
                "-o",
                bad_out.to_str().unwrap(),
                "--model",
                model_file.to_str().unwrap(),
                "--panner-config",
                panner_file.to_str().unwrap(),
            ])
            .unwrap();
            let crate::Commands::Project(col_args) = parsed_col.command else {
                panic!("expected project command");
            };
            let err = run_project(col_args, &stop).unwrap_err();
            assert!(
                err.to_string().contains("must be distinct"),
                "expected collision error for {}, got: {err}",
                bad_out.display()
            );
        }
        assert_eq!(std::fs::read(&model_file).unwrap(), b"model");
        assert_eq!(std::fs::read(&labels_file).unwrap(), b"ball\n");
        assert_eq!(std::fs::read(&panner_file).unwrap(), b"{}");

        // `reco project init` must reject `new/../clip.mp4` collisions BEFORE creating `new/`.
        let nonexistent_traversal = dir.path().join("nonexistent_dir/../left/GX010010.MP4");
        let gx_bytes = std::fs::read(left_dir.join("GX010010.MP4")).unwrap();
        let init_col_err = run_project(
            Args {
                command: ProjectCommand::Init(InitArgs {
                    cameras: vec![left_dir.to_string_lossy().into_owned()],
                    output: nonexistent_traversal,
                    calibration: None,
                    title: None,
                    max_chapter_gap: 15.0,
                    max_chapter_overlap: 5.0,
                    max_take_skew: 120.0,
                    json: false,
                }),
            },
            &stop,
        )
        .unwrap_err();
        assert!(init_col_err.to_string().contains("must be distinct"));
        assert!(!dir.path().join("nonexistent_dir").exists());
        assert_eq!(
            std::fs::read(left_dir.join("GX010010.MP4")).unwrap(),
            gx_bytes
        );

        // `reco project init` must also reject FFmpeg protocol-wrapped inputs (e.g. `concat:`).
        let gx_path = left_dir.join("GX010010.MP4");
        let concat_col_err = run_project(
            Args {
                command: ProjectCommand::Init(InitArgs {
                    cameras: vec![format!("concat:{}", gx_path.display())],
                    output: gx_path.clone(),
                    calibration: None,
                    title: None,
                    max_chapter_gap: 15.0,
                    max_chapter_overlap: 5.0,
                    max_take_skew: 120.0,
                    json: false,
                }),
            },
            &stop,
        )
        .unwrap_err();
        assert!(concat_col_err.to_string().contains("must be distinct"));
        assert_eq!(std::fs::read(&gx_path).unwrap(), gx_bytes);

        // Literal `file:`-prefixed calibration path passed to both `-c` and `-o` must be rejected.
        #[cfg(unix)]
        {
            let literal_file_cal = dir.path().join("file:literal_cal.json");
            std::fs::write(&literal_file_cal, b"literal-cal").unwrap();
            let lit_err = run_project(
                Args {
                    command: ProjectCommand::Init(InitArgs {
                        cameras: vec![left_dir.to_string_lossy().into_owned()],
                        output: literal_file_cal.clone(),
                        calibration: Some(literal_file_cal.clone()),
                        title: None,
                        max_chapter_gap: 15.0,
                        max_chapter_overlap: 5.0,
                        max_take_skew: 120.0,
                        json: false,
                    }),
                },
                &stop,
            )
            .unwrap_err();
            assert!(lit_err.to_string().contains("must be distinct"));
            assert_eq!(std::fs::read(&literal_file_cal).unwrap(), b"literal-cal");
        }

        // Separate export must reject symlinks inside `--output-dir` targeting a model bundle member.
        #[cfg(unix)]
        {
            let bundle_dir = dir.path().join("model.mlmodelc");
            std::fs::create_dir_all(&bundle_dir).unwrap();
            let member = bundle_dir.join("metadata.json");
            std::fs::write(&member, b"bundle-meta").unwrap();
            let sep_out_dir = dir.path().join("sep_symlink_out");
            std::fs::create_dir_all(&sep_out_dir).unwrap();
            let period_id = &loaded.periods[0].id;
            std::os::unix::fs::symlink(&member, sep_out_dir.join(format!("{period_id}.mp4")))
                .unwrap();
            let parsed_sep = crate::Cli::try_parse_from([
                "reco",
                "project",
                "stitch",
                manifest.to_str().unwrap(),
                "--output-dir",
                sep_out_dir.to_str().unwrap(),
                "--model",
                bundle_dir.to_str().unwrap(),
            ])
            .unwrap();
            let crate::Commands::Project(sep_args) = parsed_sep.command else {
                panic!("expected project command");
            };
            let sep_err = run_project(sep_args, &stop).unwrap_err();
            assert!(
                sep_err.to_string().contains("must be distinct"),
                "expected bundle collision error, got: {sep_err}"
            );
            assert_eq!(std::fs::read(&member).unwrap(), b"bundle-meta");
        }

        #[cfg(feature = "profiling")]
        {
            let parsed_prof = crate::Cli::try_parse_from([
                "reco",
                "project",
                "stitch",
                manifest.to_str().unwrap(),
                "-o",
                out_file.to_str().unwrap(),
            ])
            .unwrap();
            let crate::Commands::Project(prof_args) = parsed_prof.command else {
                panic!("expected project command");
            };
            let mut prof_protected = crate::profiling::ProtectedPaths::default();
            prof_args.collect_protected_paths(&mut prof_protected);
            assert!(
                crate::path_guard::validate_against_protected(
                    &cal_for_replay,
                    &prof_protected,
                    "profiling trace path",
                )
                .is_err(),
                "manifest-referenced calibration must be protected from RECO_TRACE_PATH"
            );
            assert!(
                crate::path_guard::validate_against_protected(
                    &left_dir.join("GX010010.MP4"),
                    &prof_protected,
                    "profiling trace path",
                )
                .is_err(),
                "manifest-referenced media must be protected from RECO_TRACE_PATH"
            );

            // Even a manifest containing an unknown property must still protect its referenced files.
            let bad_manifest = dir.path().join("unknown_field.reco-project.json");
            let mut raw_val: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&manifest).unwrap()).unwrap();
            raw_val["unexpected_extra_key"] = serde_json::json!(true);
            std::fs::write(&bad_manifest, serde_json::to_string(&raw_val).unwrap()).unwrap();
            let parsed_bad_prof = crate::Cli::try_parse_from([
                "reco",
                "project",
                "stitch",
                bad_manifest.to_str().unwrap(),
                "-o",
                out_file.to_str().unwrap(),
            ])
            .unwrap();
            let crate::Commands::Project(bad_prof_args) = parsed_bad_prof.command else {
                panic!("expected project command");
            };
            let mut bad_prof_protected = crate::profiling::ProtectedPaths::default();
            bad_prof_args.collect_protected_paths(&mut bad_prof_protected);
            assert!(
                crate::path_guard::validate_against_protected(
                    &left_dir.join("GX010010.MP4"),
                    &bad_prof_protected,
                    "profiling trace path",
                )
                .is_err(),
                "manifest with unknown keys must still protect referenced media from RECO_TRACE_PATH"
            );

            // An oversized (> 1 MiB) manifest must skip profiling trace initialization entirely.
            let huge_manifest = dir.path().join("oversized.reco-project.json");
            std::fs::write(&huge_manifest, vec![b' '; 1_048_577]).unwrap();
            let parsed_huge = crate::Cli::try_parse_from([
                "reco",
                "project",
                "stitch",
                huge_manifest.to_str().unwrap(),
                "-o",
                out_file.to_str().unwrap(),
            ])
            .unwrap();
            let crate::Commands::Project(huge_args) = parsed_huge.command else {
                panic!("expected project command");
            };
            assert!(huge_args.skips_profiling_trace());
        }

        // Symlinked directory (`usb -> real/storage`): `reco project init` and
        // `write_replay_capture_manifest` must emit `../../cal.json` that resolves
        // identically via both `usb/` and `real/storage/`.
        #[cfg(unix)]
        {
            let real_storage = dir.path().join("real/storage");
            std::fs::create_dir_all(&real_storage).unwrap();
            let usb = dir.path().join("usb");
            std::os::unix::fs::symlink(&real_storage, &usb).unwrap();

            let usb_manifest = usb.join("reco-project.json");
            let real_manifest = real_storage.join("reco-project.json");
            run_project(
                Args {
                    command: ProjectCommand::Init(InitArgs {
                        cameras: vec![
                            left_dir.to_string_lossy().into_owned(),
                            right_dir.to_string_lossy().into_owned(),
                        ],
                        output: usb_manifest.clone(),
                        calibration: Some(cal_for_replay.clone()),
                        title: Some("Symlinked Storage".into()),
                        max_chapter_gap: 15.0,
                        max_chapter_overlap: 5.0,
                        max_take_skew: 120.0,
                        json: false,
                    }),
                },
                &stop,
            )
            .unwrap();
            let sym_loaded = Project::from_file(&real_manifest).unwrap();
            assert_eq!(sym_loaded.calibration.as_deref(), Some("../../cal.json"));

            let canon_cal = std::fs::canonicalize(&cal_for_replay).unwrap();
            let canon_left = std::fs::canonicalize(left_dir.join("GX010010.MP4")).unwrap();
            for mpath in [&usb_manifest, &real_manifest] {
                let p = Project::from_file(mpath).unwrap();
                let res = p.resolve_all(manifest_base_dir(mpath)).unwrap();
                assert_eq!(
                    std::fs::canonicalize(res[0].calibration.as_deref().unwrap()).unwrap(),
                    canon_cal
                );
                assert_eq!(
                    std::fs::canonicalize(res[0].source.file_paths()[0]).unwrap(),
                    canon_left
                );
                run_project(
                    Args {
                        command: ProjectCommand::Inspect(InspectArgs {
                            manifest: mpath.clone(),
                            json: true,
                        }),
                    },
                    &stop,
                )
                .unwrap();
            }

            let usb_replay = usb.join("rig.mkv");
            std::fs::write(&usb_replay, b"mkv").unwrap();
            let mut usb_protected = crate::path_guard::ProtectedPaths::default();
            usb_protected.push_literal(&cal_for_replay);
            usb_protected.push_ffmpeg_path(usb_replay.to_str().unwrap());
            helpers::write_replay_capture_manifest(&usb_replay, &cal_for_replay, &usb_protected);
            let usb_cap_manifest = reco_io::project::capture_package_manifest_path(&usb_replay);
            let real_cap_manifest = real_storage.join("rig.reco-project.json");
            assert!(usb_cap_manifest.exists() && real_cap_manifest.exists());
            let cap_proj = Project::from_file(&real_cap_manifest).unwrap();
            assert_eq!(cap_proj.calibration.as_deref(), Some("../../cal.json"));
            for mpath in [&usb_cap_manifest, &real_cap_manifest] {
                let res = Project::from_file(mpath)
                    .unwrap()
                    .resolve_all(manifest_base_dir(mpath))
                    .unwrap();
                assert_eq!(
                    std::fs::canonicalize(res[0].calibration.as_deref().unwrap()).unwrap(),
                    canon_cal
                );
            }
        }
    }
}
