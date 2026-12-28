//! Multi-period and clip-list project execution with optional chaptered combined export.
//!
//! Executes a validated [`Project`] by running [`crate::run_stitch_job`] over each selected
//! `(ResolvedPeriod, ResolvedClip)` entry, either writing separate per-period/per-clip files
//! into an output directory or concatenating the rendered segments losslessly into one
//! container with native FFmpeg chapter markers (`AVChapter`).

use std::collections::HashSet;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ffmpeg_next::{self as ffmpeg, Rational, codec, ffi, format};
use thiserror::Error;

use crate::ffmpeg::ColorMetadata;
use crate::ffmpeg::encoder::container::{ContainerPolicy, OutputColor, apply_video_codec_tag};
use crate::output::{
    AudioMode, Container, has_ffmpeg_protocol_prefix, is_network_destination, local_ffmpeg_path,
    paths_collide, validate_local_destination, validate_local_ffmpeg_destination,
};
use crate::project::{Project, ProjectError, ProjectSelection, ResolvedClip, ResolvedPeriod};
use crate::stitch_job::{
    CalibrationInput, StagedAudioSource, StitchConfig, StitchError, StitchHooks,
    run_stitch_job_with_low_latency,
};

/// Export layout for [`run_project_job`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectExportMode {
    /// Export one file per `(period, clip)` into `output_dir`:
    /// `<period.id>.<ext>` when the period has one clip, or
    /// `<period.id>_clip01.<ext>` when the period defines multiple clips.
    Separate {
        /// Target output directory (created if missing).
        output_dir: PathBuf,
        /// Optional output file extension without leading dot (defaults to container extension).
        extension: Option<String>,
    },
    /// Stitch every selected `(period, clip)` and losslessly concatenate them into one
    /// container with native MP4/MOV/MKV chapter markers.
    Combined {
        /// Destination output file path.
        output: PathBuf,
    },
}

/// Configuration for [`run_project_job`].
#[derive(Debug, Clone)]
pub struct ProjectRunOptions {
    /// Period subset to execute.
    pub selection: ProjectSelection,
    /// Separate-files or chaptered-combined export layout.
    pub export: ProjectExportMode,
    /// Fallback calibration file when neither the period nor project specifies one.
    pub default_calibration: Option<PathBuf>,
    /// Optional audio mode overriding every period's manifest audio setting.
    pub audio_override: Option<AudioMode>,
    /// Base stitching configuration applied to each rendered entry.
    pub stitch_config: StitchConfig,
}

/// Callback invoked before an entry begins stitching.
pub type EntryStartHook = Box<dyn FnMut(usize, usize, &ResolvedPeriod, usize, &Path) + Send>;

/// Callback invoked after an entry finishes stitching.
pub type EntryFinishHook = Box<dyn FnMut(usize, usize, &ProjectExportEntry) + Send>;

/// Factory constructing per-entry [`StitchHooks`] (e.g. progress reporting or autocam setup).
pub type StitchHooksFactory = Box<dyn FnMut(&ResolvedPeriod, usize) -> StitchHooks + Send>;

/// Optional lifecycle hooks for [`run_project_job`].
#[derive(Default)]
pub struct ProjectRunHooks {
    /// Called immediately before entry `index` (0-based out of `total`) starts stitching.
    pub on_entry_start: Option<EntryStartHook>,
    /// Called immediately after entry `index` finishes stitching.
    pub on_entry_finish: Option<EntryFinishHook>,
    /// Optional factory producing fresh [`StitchHooks`] for each stitched entry.
    pub make_stitch_hooks: Option<StitchHooksFactory>,
}

/// Metrics and metadata for one rendered `(period, clip)` entry.
#[derive(Debug, Clone)]
pub struct ProjectExportEntry {
    /// Period identifier.
    pub period_id: String,
    /// Optional period display label.
    pub period_label: Option<String>,
    /// Zero-based clip index within the period.
    pub clip_index: usize,
    /// Optional clip display label.
    pub clip_label: Option<String>,
    /// Chapter title assigned to this entry in combined mode.
    pub chapter_title: String,
    /// Final file path for this entry (`Separate` file path or `Combined` output path).
    pub output_path: PathBuf,
    /// Rendered video frames.
    pub frames_processed: u64,
    /// Average encoding speed for this entry.
    pub fps: f64,
    /// Wall-clock duration for this entry.
    pub elapsed_secs: f64,
}

/// Summary returned by [`run_project_job`].
#[derive(Debug, Clone)]
pub struct ProjectRunResult {
    /// Per-entry results in execution order.
    pub entries: Vec<ProjectExportEntry>,
    /// Final combined output path when [`ProjectExportMode::Combined`] was selected.
    pub combined_output: Option<PathBuf>,
    /// Number of container chapter markers written to [`Self::combined_output`].
    pub chapters_written: usize,
    /// Total rendered frames across all entries.
    pub total_frames: u64,
    /// Total wall-clock elapsed time across all entries and final remux.
    pub total_elapsed_secs: f64,
}

/// Errors returned by [`run_project_job`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ProjectRunError {
    /// Manifest validation or period resolution failed.
    #[error(transparent)]
    Project(#[from] ProjectError),
    /// A selected period has neither a per-period/project calibration nor a fallback calibration.
    #[error(
        "period '{period_id}' has no calibration; set 'calibration' in the project manifest or pass --calibration"
    )]
    MissingCalibration {
        /// Period lacking calibration.
        period_id: String,
    },
    /// Invalid project execution configuration.
    #[error("invalid project run configuration: {0}")]
    InvalidConfig(String),
    /// A planned output path collides with another output, input file, or calibration file.
    #[error("output path '{path}' collides with {reason}")]
    OutputCollision {
        /// Colliding destination path.
        path: String,
        /// Human-readable description of what it collides with.
        reason: String,
    },
    /// Stitching failed for one `(period, clip)` entry.
    #[error("period '{period_id}' clip {clip_index} failed: {source}")]
    Stitch {
        /// Failing period identifier.
        period_id: String,
        /// Zero-based clip index.
        clip_index: usize,
        /// Underlying stitch error.
        #[source]
        source: StitchError,
    },
    /// Rendered segments cannot be losslessly concatenated into one combined container.
    #[error("cannot combine period '{period_id}' clip {clip_index}: {reason}")]
    IncompatibleCombinedSegment {
        /// Incompatible period identifier.
        period_id: String,
        /// Zero-based clip index.
        clip_index: usize,
        /// Human-readable incompatibility explanation.
        reason: String,
    },
    /// Filesystem or FFmpeg muxing error while assembling the combined output.
    #[error("combined project mux error: {0}")]
    CombinedMux(String),
    /// Filesystem error while staging or finalizing a separate output file.
    #[error("output filesystem error: {0}")]
    OutputIo(String),
    /// Execution was interrupted before completion.
    #[error("project execution cancelled")]
    Cancelled,
}

struct PlannedEntry {
    period_index: usize,
    clip_index: usize,
    /// Per-entry output file path in `Separate` mode (`None` in `Combined` mode).
    separate_output: Option<PathBuf>,
}

struct StagingDir {
    path: PathBuf,
}

impl StagingDir {
    fn create_in(
        parent: &Path,
        make_err: impl Fn(String) -> ProjectRunError,
    ) -> Result<Self, ProjectRunError> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let base = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        std::fs::create_dir_all(base).map_err(|e| {
            make_err(format!(
                "cannot create output directory '{}': {e}",
                base.display()
            ))
        })?;
        let pid = std::process::id();
        for _ in 0..1024 {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = base.join(format!(".reco-project-stage-{pid}-{seq}"));
            match std::fs::create_dir(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(make_err(format!(
                        "cannot create staging directory '{}': {err}",
                        candidate.display()
                    )));
                }
            }
        }
        Err(make_err(
            "failed to allocate unique staging directory".into(),
        ))
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn container_extension(container: Option<Container>) -> &'static str {
    match container.unwrap_or(Container::Mp4) {
        Container::Mp4 | Container::Mp4Fragmented => "mp4",
        Container::Mov => "mov",
        Container::Mkv => "mkv",
        Container::Flv => "flv",
    }
}

fn validate_extension(ext: &str) -> Result<String, ProjectRunError> {
    let trimmed = ext.trim_start_matches('.');
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(ProjectRunError::InvalidConfig(format!(
            "invalid output extension '{ext}'; expected ASCII alphanumeric extension such as 'mp4' or 'mkv'"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn entry_chapter_title(period: &ResolvedPeriod, clip_index: usize, clip: &ResolvedClip) -> String {
    if let Some(label) = clip.label.as_deref() {
        return label.to_owned();
    }
    let base = period.label.as_deref().unwrap_or(&period.id);
    if period.clips.len() > 1 {
        format!("{base} - Clip {}", clip_index + 1)
    } else {
        base.to_owned()
    }
}

fn check_not_colliding_with_protected(
    candidate: &Path,
    protected: &[PathBuf],
) -> Result<(), ProjectRunError> {
    let norm = local_ffmpeg_path(candidate);
    for input in protected {
        for variant in crate::output::local_ffmpeg_path_variants(input) {
            if paths_collide(norm, variant) {
                return Err(ProjectRunError::OutputCollision {
                    path: candidate.display().to_string(),
                    reason: format!("input or calibration path '{}'", input.display()),
                });
            }
        }
    }
    Ok(())
}

/// Validate a final destination path that will be published via atomic rename.
///
/// Rejects FFmpeg protocol prefixes, missing/non-directory parents, dangling symlinks,
/// existing non-regular files (directories, FIFOs, sockets, devices — checked via metadata
/// without opening so FIFOs never block), and existing read-only or non-writable files.
fn validate_atomic_destination(path: &Path) -> Result<(), String> {
    validate_local_ffmpeg_destination(path)?;
    validate_local_destination(path)?;
    let norm = local_ffmpeg_path(path);
    match std::fs::symlink_metadata(norm) {
        Ok(meta) => {
            let target_meta = if meta.file_type().is_symlink() {
                std::fs::metadata(norm).map_err(|e| {
                    format!(
                        "cannot access output symlink target '{}': {e}",
                        path.display()
                    )
                })?
            } else {
                meta
            };
            if !target_meta.is_file() {
                return Err(format!(
                    "output path '{}' already exists and is not a regular file",
                    path.display()
                ));
            }
            if target_meta.permissions().readonly() {
                return Err(format!("output path '{}' is read-only", path.display()));
            }
            std::fs::OpenOptions::new()
                .write(true)
                .open(norm)
                .map_err(|e| format!("output path '{}' is not writable: {e}", path.display()))?;
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(format!(
                "cannot access output path '{}': {err}",
                path.display()
            ));
        }
    }
    Ok(())
}

/// Execute a validated [`Project`] across its selected periods and clips.
pub fn run_project_job(
    project: &Project,
    base_dir: &Path,
    options: ProjectRunOptions,
    mut hooks: ProjectRunHooks,
    interrupted: &Arc<AtomicBool>,
) -> Result<ProjectRunResult, ProjectRunError> {
    if interrupted.load(Ordering::Relaxed) {
        return Err(ProjectRunError::Cancelled);
    }
    let started = Instant::now();
    // Resolve ALL periods upfront so even unselected footage and calibrations are protected
    // from accidental overwrites when running with `--period` or `--group`.
    let all_periods = project.resolve_all(base_dir)?;
    let periods = project.resolve_selection(base_dir, &options.selection)?;

    if options.stitch_config.stream_url.is_some() {
        return Err(ProjectRunError::InvalidConfig(
            "project execution does not support live RTMP streaming (--stream-url)".into(),
        ));
    }
    if options.stitch_config.replay.is_some() {
        return Err(ProjectRunError::InvalidConfig(
            "project execution does not support stacked replay recording (--replay)".into(),
        ));
    }
    if !options.stitch_config.window.is_full() {
        return Err(ProjectRunError::InvalidConfig(
            "project execution uses per-period clip windows instead of a global time window".into(),
        ));
    }
    if options.stitch_config.sync_offset_us.is_some() && periods.len() > 1 {
        return Err(ProjectRunError::InvalidConfig(
            "a global sync_offset_us override cannot be applied across multiple periods; set per-period sync in the project manifest".into(),
        ));
    }

    let total_entries: usize = periods.iter().map(|p| p.clips.len()).sum();
    if options.stitch_config.events_path.is_some() && total_entries > 1 {
        return Err(ProjectRunError::InvalidConfig(
            "pipeline event logging (--events) requires a single period and clip selection".into(),
        ));
    }

    let mut protected_inputs = options.stitch_config.protected_inputs.clone();
    if let Some(default_cal) = &options.default_calibration {
        protected_inputs.push(default_cal.clone());
    }
    if let Some(proj_cal) = &project.calibration {
        protected_inputs.push(crate::project::resolve_manifest_path(
            base_dir,
            "calibration",
            proj_cal,
        )?);
    }
    for period in &all_periods {
        for path in period.source.file_paths() {
            protected_inputs.push(path.to_path_buf());
        }
        if let Some(cal) = &period.calibration {
            protected_inputs.push(cal.clone());
        }
        if let AudioMode::External(ref audio_path) = period.audio {
            crate::output::validate_audio_source_path(audio_path)
                .map_err(ProjectRunError::InvalidConfig)?;
            if !is_network_destination(audio_path) {
                for variant in crate::output::local_ffmpeg_path_variants(audio_path) {
                    protected_inputs.push(variant.to_path_buf());
                }
            }
        }
    }
    if let Some(AudioMode::External(ref audio_path)) = options.audio_override {
        crate::output::validate_audio_source_path(audio_path)
            .map_err(ProjectRunError::InvalidConfig)?;
        if !is_network_destination(audio_path) {
            for variant in crate::output::local_ffmpeg_path_variants(audio_path) {
                protected_inputs.push(variant.to_path_buf());
            }
        }
    }
    if let Some(ref comm) = options.stitch_config.commentary {
        crate::output::validate_audio_source_path(&comm.source)
            .map_err(ProjectRunError::InvalidConfig)?;
        if !is_network_destination(&comm.source) {
            for variant in crate::output::local_ffmpeg_path_variants(&comm.source) {
                protected_inputs.push(variant.to_path_buf());
            }
        }
    }
    if let Some(events_path) = &options.stitch_config.events_path {
        check_not_colliding_with_protected(events_path, &protected_inputs)?;
    }

    let mut period_calibrations = Vec::with_capacity(periods.len());
    let mut period_audio = Vec::with_capacity(periods.len());
    for period in &periods {
        let cal = period
            .calibration
            .clone()
            .or_else(|| options.default_calibration.clone())
            .ok_or_else(|| ProjectRunError::MissingCalibration {
                period_id: period.id.clone(),
            })?;
        period_calibrations.push(cal);
        period_audio.push(
            options
                .audio_override
                .clone()
                .unwrap_or_else(|| period.audio.clone()),
        );
    }

    let (planned, combined_target) = match &options.export {
        ProjectExportMode::Separate {
            output_dir,
            extension,
        } => {
            if is_network_destination(output_dir) {
                return Err(ProjectRunError::InvalidConfig(
                    "output directory must be a local filesystem path".into(),
                ));
            }
            if output_dir.exists() && !output_dir.is_dir() {
                return Err(ProjectRunError::InvalidConfig(format!(
                    "output directory '{}' already exists and is not a directory",
                    output_dir.display()
                )));
            }
            let ext = match extension.as_deref() {
                Some(raw) => validate_extension(raw)?,
                None => container_extension(options.stitch_config.container).to_owned(),
            };
            let mut entries = Vec::with_capacity(total_entries);
            let mut planned_outputs: Vec<PathBuf> = Vec::with_capacity(total_entries);
            let mut seen_lower: HashSet<String> = HashSet::with_capacity(total_entries);
            for (period_index, period) in periods.iter().enumerate() {
                let multi_clip = period.clips.len() > 1;
                for clip_index in 0..period.clips.len() {
                    let filename = if multi_clip {
                        format!("{}_clip{:02}.{ext}", period.id, clip_index + 1)
                    } else {
                        format!("{}.{ext}", period.id)
                    };
                    let out_path = output_dir.join(&filename);
                    validate_local_ffmpeg_destination(&out_path)
                        .map_err(ProjectRunError::InvalidConfig)?;
                    check_not_colliding_with_protected(&out_path, &protected_inputs)?;
                    if let Some(events_path) = &options.stitch_config.events_path
                        && paths_collide(
                            local_ffmpeg_path(&out_path),
                            local_ffmpeg_path(events_path),
                        )
                    {
                        return Err(ProjectRunError::OutputCollision {
                            path: out_path.display().to_string(),
                            reason: format!("events log path '{}'", events_path.display()),
                        });
                    }
                    // Enforce case-insensitive uniqueness upfront so Windows/macOS volumes
                    // never overwrite sibling period outputs (e.g. `Half.mp4` vs `half.mp4`).
                    if !seen_lower.insert(filename.to_ascii_lowercase()) {
                        return Err(ProjectRunError::OutputCollision {
                            path: out_path.display().to_string(),
                            reason: "another planned output filename (case-insensitive collision)"
                                .into(),
                        });
                    }
                    for prev in &planned_outputs {
                        if paths_collide(local_ffmpeg_path(&out_path), local_ffmpeg_path(prev)) {
                            return Err(ProjectRunError::OutputCollision {
                                path: out_path.display().to_string(),
                                reason: format!("planned output '{}'", prev.display()),
                            });
                        }
                    }
                    planned_outputs.push(out_path.clone());
                    entries.push(PlannedEntry {
                        period_index,
                        clip_index,
                        separate_output: Some(out_path),
                    });
                }
            }
            (entries, None)
        }
        ProjectExportMode::Combined { output } => {
            if is_network_destination(output) {
                return Err(ProjectRunError::InvalidConfig(
                    "combined project output must be a local file path".into(),
                ));
            }
            validate_atomic_destination(output).map_err(ProjectRunError::InvalidConfig)?;
            check_not_colliding_with_protected(output, &protected_inputs)?;
            if let Some(events_path) = &options.stitch_config.events_path
                && paths_collide(local_ffmpeg_path(output), local_ffmpeg_path(events_path))
            {
                return Err(ProjectRunError::OutputCollision {
                    path: output.display().to_string(),
                    reason: format!("events log path '{}'", events_path.display()),
                });
            }
            let container = options
                .stitch_config
                .container
                .unwrap_or_else(|| Container::for_output(output.to_str().unwrap_or("")));
            if container == Container::Flv {
                return Err(ProjectRunError::InvalidConfig(
                    "combined chaptered export requires an MP4, MOV, or MKV container".into(),
                ));
            }
            let mut entries = Vec::with_capacity(total_entries);
            for (period_index, period) in periods.iter().enumerate() {
                for clip_index in 0..period.clips.len() {
                    entries.push(PlannedEntry {
                        period_index,
                        clip_index,
                        separate_output: None,
                    });
                }
            }
            (entries, Some((output.clone(), container)))
        }
    };

    match &options.export {
        ProjectExportMode::Separate { output_dir, .. } => {
            std::fs::create_dir_all(output_dir).map_err(|e| {
                ProjectRunError::InvalidConfig(format!(
                    "cannot create output directory '{}': {e}",
                    output_dir.display()
                ))
            })?;
            // Re-check collisions and validate every destination (regular file & writable)
            // after directory creation so canonical parent paths detect case-insensitive or
            // symlinked overlaps on Windows and macOS before rendering begins.
            for (i, entry) in planned.iter().enumerate() {
                let final_output = entry
                    .separate_output
                    .as_deref()
                    .expect("separate entry has output path");
                validate_atomic_destination(final_output)
                    .map_err(ProjectRunError::InvalidConfig)?;
                check_not_colliding_with_protected(final_output, &protected_inputs)?;
                if let Some(events_path) = &options.stitch_config.events_path
                    && paths_collide(
                        local_ffmpeg_path(final_output),
                        local_ffmpeg_path(events_path),
                    )
                {
                    return Err(ProjectRunError::OutputCollision {
                        path: final_output.display().to_string(),
                        reason: format!("events log path '{}'", events_path.display()),
                    });
                }
                for prev in &planned[..i] {
                    let prev_out = prev
                        .separate_output
                        .as_deref()
                        .expect("separate entry has output path");
                    if paths_collide(local_ffmpeg_path(final_output), local_ffmpeg_path(prev_out)) {
                        return Err(ProjectRunError::OutputCollision {
                            path: final_output.display().to_string(),
                            reason: format!("planned output '{}'", prev_out.display()),
                        });
                    }
                }
            }
        }
        ProjectExportMode::Combined { .. } => {}
    }

    let staging = match (&combined_target, &options.export) {
        (Some((output, _)), _) => {
            let parent = local_ffmpeg_path(output)
                .parent()
                .unwrap_or_else(|| Path::new("."));
            StagingDir::create_in(parent, ProjectRunError::CombinedMux)?
        }
        (None, ProjectExportMode::Separate { output_dir, .. }) => {
            StagingDir::create_in(output_dir, ProjectRunError::OutputIo)?
        }
        (None, ProjectExportMode::Combined { .. }) => unreachable!(),
    };

    let mut results = Vec::with_capacity(planned.len());
    let mut staged_segments: Vec<StagedSegment> = Vec::with_capacity(planned.len());
    let mut total_frames = 0u64;

    for (idx, entry) in planned.iter().enumerate() {
        if interrupted.load(Ordering::Relaxed) {
            return Err(ProjectRunError::Cancelled);
        }
        let period = &periods[entry.period_index];
        let clip = &period.clips[entry.clip_index];
        let final_output = entry
            .separate_output
            .as_deref()
            .or_else(|| combined_target.as_ref().map(|(o, _)| o.as_path()))
            .expect("entry has final output path");

        // Stage in the destination container so every codec, audio format, and muxer capability
        // matches the final output. Fragmented MP4 stages as plain MP4 (the same ISOBMFF muxer)
        // with `force_low_latency = true` so the zero-B-frame policy is preserved without
        // `empty_moov` clamping frame 0 to `tfdt = 0` while AAC priming shifts frames 1..N.
        // Separate exports also stage inside the destination directory and atomically publish
        // only after clean finalization so failed/cancelled runs never destroy existing files.
        let (stage_container, force_low_latency) = match combined_target.as_ref() {
            Some((_, Container::Mp4Fragmented)) => (Some(Container::Mp4), true),
            Some((_, container)) => (Some(*container), false),
            None => (None, false),
        };
        let target_path = match stage_container {
            Some(sc) => {
                let ext = container_extension(Some(sc));
                staging.path.join(format!("seg_{idx:04}.{ext}"))
            }
            None => {
                let file_name = final_output
                    .file_name()
                    .expect("planned separate output has file name");
                staging.path.join(file_name)
            }
        };

        if let Some(cb) = hooks.on_entry_start.as_mut() {
            cb(idx, planned.len(), period, entry.clip_index, final_output);
        }

        let mut cfg = options.stitch_config.clone();
        cfg.window = clip.window;
        cfg.audio = Some(period_audio[entry.period_index].clone());
        cfg.protected_inputs = protected_inputs.clone();
        if let Some(sc) = stage_container {
            cfg.container = Some(sc);
        }
        // Only clear global `sync_offset_us` when multiple distinct periods are selected;
        // a single period with multiple clips preserves its explicit sync override.
        if periods.len() > 1 {
            cfg.sync_offset_us = None;
        }

        #[derive(Clone, Copy)]
        struct CapturedFps {
            fps: f64,
            rational: Option<(i32, i32)>,
        }
        let captured_fps: Arc<Mutex<Option<CapturedFps>>> = Arc::new(Mutex::new(None));
        let mut stitch_hooks = match hooks.make_stitch_hooks.as_mut() {
            Some(factory) => factory(period, entry.clip_index),
            None => StitchHooks::default(),
        };
        let prev_on_session = stitch_hooks.on_session.take();
        let fps_slot = captured_fps.clone();
        stitch_hooks.on_session = Some(Box::new(move |session, source| {
            let info = source.info();
            if let Ok(mut guard) = fps_slot.lock() {
                *guard = Some(CapturedFps {
                    fps: info.fps,
                    rational: info.fps_rational,
                });
            }
            if let Some(prev) = prev_on_session {
                prev(session, source)?;
            }
            Ok(())
        }));

        let mut staged_audio_source: Option<StagedAudioSource> = None;
        let stitch_res = run_stitch_job_with_low_latency(
            period.source.clone().into(),
            CalibrationInput::File(period_calibrations[entry.period_index].clone()),
            &target_path,
            cfg,
            stitch_hooks,
            interrupted,
            force_low_latency,
            combined_target
                .is_some()
                .then_some(&mut staged_audio_source),
        )
        .map_err(|source| ProjectRunError::Stitch {
            period_id: period.id.clone(),
            clip_index: entry.clip_index,
            source,
        })?;

        if interrupted.load(Ordering::Relaxed)
            || stitch_res.completion == reco_core::session::RunCompletion::Cancelled
        {
            return Err(ProjectRunError::Cancelled);
        }

        if combined_target.is_none() {
            let dst = local_ffmpeg_path(final_output);
            std::fs::rename(&target_path, dst).map_err(|e| {
                ProjectRunError::OutputIo(format!("finalize output '{}': {e}", dst.display()))
            })?;
        }

        let (encoder_fps, encoder_fps_rational) = captured_fps
            .lock()
            .ok()
            .and_then(|g| *g)
            .map_or((0.0, None), |c| (c.fps, c.rational));

        total_frames = total_frames.saturating_add(stitch_res.frames_processed);
        let export_entry = ProjectExportEntry {
            period_id: period.id.clone(),
            period_label: period.label.clone(),
            clip_index: entry.clip_index,
            clip_label: clip.label.clone(),
            chapter_title: entry_chapter_title(period, entry.clip_index, clip),
            output_path: final_output.to_path_buf(),
            frames_processed: stitch_res.frames_processed,
            fps: stitch_res.fps(),
            elapsed_secs: stitch_res.elapsed.as_secs_f64(),
        };
        if let Some(cb) = hooks.on_entry_finish.as_mut() {
            cb(idx, planned.len(), &export_entry);
        }
        if combined_target.is_some() {
            let audio_source = (!options.stitch_config.audio_mute.is_local_muted())
                .then_some(staged_audio_source)
                .flatten();
            staged_segments.push(StagedSegment {
                path: target_path,
                period_index: entry.period_index,
                clip_index: entry.clip_index,
                frames_processed: stitch_res.frames_processed,
                encoder_fps,
                encoder_fps_rational,
                audio_source,
            });
        }
        results.push(export_entry);
    }

    let (combined_output, chapters_written) = match combined_target {
        Some((output, container)) => {
            let chapters = concat_segments_with_chapters(
                &periods,
                &staged_segments,
                &staging.path,
                &output,
                container,
                options.stitch_config.metadata_comment.as_deref(),
                options.stitch_config.audio_mute.is_local_muted(),
                interrupted,
            )?;
            (Some(output), chapters)
        }
        None => (None, 0),
    };

    Ok(ProjectRunResult {
        entries: results,
        combined_output,
        chapters_written,
        total_frames,
        total_elapsed_secs: started.elapsed().as_secs_f64(),
    })
}

struct StagedSegment {
    path: PathBuf,
    period_index: usize,
    clip_index: usize,
    frames_processed: u64,
    encoder_fps: f64,
    encoder_fps_rational: Option<(i32, i32)>,
    audio_source: Option<StagedAudioSource>,
}

struct LeadAudioPacket {
    packet: ffmpeg::Packet,
    src_tb: Rational,
    /// Normalized start timestamp (`<= 0` within rounding) in sample-clock ticks.
    norm_pts_clock: i64,
    /// Decoded packet duration (`> 0`) in sample-clock ticks.
    pkt_dur_clock: i64,
}

struct ProbedSegment {
    video_index: usize,
    video_tb: Rational,
    video_fps: Rational,
    video_fps_f64: f64,
    video_params: codec::Parameters,
    video_color: ColorMetadata,
    video_full_range: Option<bool>,
    /// Earliest non-discard video presentation timestamp in `video_tb`.
    /// Subtracted from both video and audio packets so container-level `avoid_negative_ts`
    /// shifts (e.g. AAC priming in MKV or fragmented MP4) never offset video past chapter boundaries.
    video_origin_ticks: i64,
    /// Non-negative lead time (microseconds) by which the first audio packet precedes video
    /// frame 0 (e.g. ~21.3 ms for 48 kHz AAC priming). Containers without edit-list support
    /// (MKV, fragmented MP4) shift all media timestamps forward by this lead.
    audio_lead_us: i64,
    /// Normalized start offset (microseconds >= 0) of this segment's first non-discard,
    /// non-priming audio packet relative to `video_origin_ticks`. Used as sub-frame lookahead
    /// when no straddling lead packet is available.
    first_audio_norm_us: Option<i64>,
    /// Optional single source audio packet straddling `t = 0` (`pts < start < pts + dur`)
    /// recovered when a non-zero clip start falls mid-audio-frame so combined seams preserve
    /// full audio coverage across all clip phase offsets without cumulative drift or gaps.
    lead_audio_packet: Option<LeadAudioPacket>,
    duration_us: i64,
    /// Precomputed strictly monotonic synthetic DTS values (in `video_tb`) when the staged
    /// container omits video DTS (e.g. Matroska with B-frames).
    synthetic_video_dts: Option<Vec<i64>>,
    audio_index: Option<usize>,
    audio_tb: Option<Rational>,
    audio_params: Option<codec::Parameters>,
}

fn is_valid_rational(r: Rational) -> bool {
    r.0 > 0 && r.1 > 0
}

fn extradata_bytes(raw: &ffi::AVCodecParameters) -> &[u8] {
    if raw.extradata.is_null() || raw.extradata_size <= 0 {
        &[]
    } else {
        // SAFETY: `raw` is a live `AVCodecParameters` with non-null `extradata` of `extradata_size` bytes.
        unsafe { std::slice::from_raw_parts(raw.extradata, raw.extradata_size as usize) }
    }
}

fn packet_is_discard(packet: &ffmpeg::Packet) -> bool {
    // SAFETY: `packet` owns a live `AVPacket`; reading raw flags preserves `AV_PKT_FLAG_DISCARD`.
    unsafe { ((*ffmpeg::packet::Ref::as_ptr(packet)).flags & ffi::AV_PKT_FLAG_DISCARD) != 0 }
}

fn rescale_us(us: i64, dst_tb: Rational) -> Result<i64, ProjectRunError> {
    if !is_valid_rational(dst_tb) {
        return Err(ProjectRunError::CombinedMux(
            "output stream has invalid time base".into(),
        ));
    }
    // SAFETY: pure rational rescaling with validated positive time base.
    let v = unsafe { ffi::av_rescale_q(us, Rational(1, ffi::AV_TIME_BASE).into(), dst_tb.into()) };
    if v == ffi::AV_NOPTS_VALUE {
        return Err(ProjectRunError::CombinedMux(
            "timestamp rescaling overflowed".into(),
        ));
    }
    Ok(v)
}

fn rescale_to_us(ts: i64, src_tb: Rational) -> Result<i64, ProjectRunError> {
    if !is_valid_rational(src_tb) {
        return Err(ProjectRunError::CombinedMux(
            "input stream has invalid time base".into(),
        ));
    }
    // SAFETY: pure rational rescaling with validated positive time base.
    let v = unsafe { ffi::av_rescale_q(ts, src_tb.into(), Rational(1, ffi::AV_TIME_BASE).into()) };
    if v == ffi::AV_NOPTS_VALUE {
        return Err(ProjectRunError::CombinedMux(
            "timestamp rescaling overflowed".into(),
        ));
    }
    Ok(v)
}

fn rescale_between(ts: i64, src_tb: Rational, dst_tb: Rational) -> Result<i64, ProjectRunError> {
    if ts == 0 {
        return Ok(0);
    }
    if !is_valid_rational(src_tb) || !is_valid_rational(dst_tb) {
        return Err(ProjectRunError::CombinedMux(
            "stream has invalid time base".into(),
        ));
    }
    // SAFETY: pure rational rescaling with validated positive time bases.
    let v = unsafe { ffi::av_rescale_q(ts, src_tb.into(), dst_tb.into()) };
    if v == ffi::AV_NOPTS_VALUE {
        return Err(ProjectRunError::CombinedMux(
            "timestamp rescaling overflowed".into(),
        ));
    }
    Ok(v)
}

fn probe_staged_segment(
    period_id: &str,
    seg: &StagedSegment,
    local_muted: bool,
    interrupted: &Arc<AtomicBool>,
) -> Result<ProbedSegment, ProjectRunError> {
    if seg.frames_processed == 0 {
        return Err(ProjectRunError::IncompatibleCombinedSegment {
            period_id: period_id.to_owned(),
            clip_index: seg.clip_index,
            reason: "rendered 0 video frames".into(),
        });
    }
    let mut ictx = format::input(&seg.path).map_err(|e| {
        ProjectRunError::CombinedMux(format!("open staged segment '{}': {e}", seg.path.display()))
    })?;
    let (
        video_index,
        video_tb,
        stream_avg_rate,
        stream_r_rate,
        stream_duration,
        video_params,
        video_color,
        video_full_range,
    ) = {
        let vstream = ictx
            .streams()
            .best(ffmpeg::media::Type::Video)
            .ok_or_else(|| ProjectRunError::IncompatibleCombinedSegment {
                period_id: period_id.to_owned(),
                clip_index: seg.clip_index,
                reason: "staged segment has no video stream".into(),
            })?;
        let tb = vstream.time_base();
        if !is_valid_rational(tb) {
            return Err(ProjectRunError::CombinedMux(
                "staged segment video stream has invalid time base".into(),
            ));
        }
        let params = vstream.parameters().clone();
        let color = ColorMetadata::from_stream(&vstream);
        // SAFETY: `params` owns a live `AVCodecParameters`.
        let full_range = unsafe {
            match (*params.as_ptr()).color_range {
                ffi::AVColorRange::AVCOL_RANGE_JPEG => Some(true),
                ffi::AVColorRange::AVCOL_RANGE_MPEG => Some(false),
                _ => None,
            }
        };
        (
            vstream.index(),
            tb,
            vstream.avg_frame_rate(),
            vstream.rate(),
            vstream.duration(),
            params,
            color,
            full_range,
        )
    };

    // Prefer the exact rational cadence supplied by the encoder's source info over FFmpeg's
    // heuristic `r_frame_rate` estimate (which can round `120000/1001` to `120/1`).
    let video_fps = seg
        .encoder_fps_rational
        .map(|(n, d)| Rational(n, d))
        .filter(|&r| is_valid_rational(r))
        .or_else(|| is_valid_rational(stream_avg_rate).then_some(stream_avg_rate))
        .or_else(|| is_valid_rational(stream_r_rate).then_some(stream_r_rate))
        .ok_or_else(|| {
            ProjectRunError::CombinedMux("staged segment has unknown video frame rate".into())
        })?;
    let video_fps_f64 = if seg.encoder_fps.is_finite() && seg.encoder_fps > 0.0 {
        seg.encoder_fps
    } else {
        f64::from(video_fps.0) / f64::from(video_fps.1)
    };

    // Derive exact segment duration in microseconds from encoder rational cadence when known,
    // falling back to container stream duration or actual scanned packet span.
    let rational_dur_us = seg
        .encoder_fps_rational
        .filter(|&(n, d)| n > 0 && d > 0)
        .and_then(|(n, d)| {
            let num = u128::from(seg.frames_processed) * u128::from(d as u32) * 1_000_000u128;
            let den = u128::from(n as u32);
            i64::try_from(((num + den / 2) / den).max(1)).ok()
        });

    let (audio_index, audio_tb, audio_params) =
        match ictx.streams().best(ffmpeg::media::Type::Audio) {
            Some(astream) => {
                let tb = astream.time_base();
                if !is_valid_rational(tb) {
                    return Err(ProjectRunError::CombinedMux(
                        "staged segment audio stream has invalid time base".into(),
                    ));
                }
                (
                    Some(astream.index()),
                    Some(tb),
                    Some(astream.parameters().clone()),
                )
            }
            None => (None, None, None),
        };

    // Scan video packets to measure the exact earliest displayed video PTS (`video_origin_ticks`),
    // so container-level `avoid_negative_ts` shifts (e.g. AAC priming in MKV or fragmented MP4)
    // can be normalized cleanly before applying chapter offsets. Containers that omit video DTS
    // (Matroska/WebM) or lack exact rational duration scan the full segment; other containers
    // inspect only the initial reorder window (32 video packets).
    let fmt_name = ictx.format().name().to_ascii_lowercase();
    let needs_full_scan = fmt_name.contains("matroska")
        || fmt_name.contains("webm")
        || (rational_dur_us.is_none() && stream_duration <= 0);
    let mut synthetic_video_dts = None;
    let mut scanned_dur_us = None;
    let mut min_pts: Option<i64> = None;
    let mut min_audio_dts: Option<i64> = None;
    let mut initial_audio_ts: Vec<(i64, i64)> = Vec::with_capacity(8);
    {
        let mut raw_pts: Vec<i64> = if needs_full_scan {
            Vec::with_capacity(seg.frames_processed as usize)
        } else {
            Vec::new()
        };
        let mut saw_missing_dts = false;
        let mut max_end: Option<i64> = None;
        let mut video_pkts_seen = 0usize;
        let mut audio_pkts_seen = 0usize;
        let mut pkt_counter = 0u32;
        let one_frame_ticks = rescale_us((1_000_000.0 / video_fps_f64).round() as i64, video_tb)
            .unwrap_or(1)
            .max(1);
        loop {
            pkt_counter = pkt_counter.wrapping_add(1);
            if pkt_counter.is_multiple_of(256) && interrupted.load(Ordering::Relaxed) {
                return Err(ProjectRunError::Cancelled);
            }
            let mut pkt = ffmpeg::Packet::empty();
            match pkt.read(&mut ictx) {
                Ok(()) => {
                    if pkt.stream() == video_index {
                        video_pkts_seen += 1;
                        if pkt.dts().is_none() {
                            saw_missing_dts = true;
                        }
                        if let Some(p) = pkt.pts().or_else(|| pkt.dts()) {
                            if !packet_is_discard(&pkt) {
                                min_pts = Some(min_pts.map_or(p, |m| m.min(p)));
                            }
                            if needs_full_scan {
                                raw_pts.push(p);
                                let dur = if pkt.duration() > 0 {
                                    pkt.duration()
                                } else {
                                    one_frame_ticks
                                };
                                let end = p.saturating_add(dur);
                                max_end = Some(max_end.map_or(end, |m| m.max(end)));
                            }
                        }
                    } else if Some(pkt.stream()) == audio_index {
                        audio_pkts_seen += 1;
                        if let Some(d) = pkt.dts().or_else(|| pkt.pts()) {
                            min_audio_dts = Some(min_audio_dts.map_or(d, |m| m.min(d)));
                            if !packet_is_discard(&pkt) && initial_audio_ts.len() < 8 {
                                let p = pkt.pts().unwrap_or(d);
                                initial_audio_ts.push((p, d.min(p)));
                            }
                        }
                    }
                    if !needs_full_scan
                        && video_pkts_seen >= 32
                        && (audio_index.is_none() || audio_pkts_seen >= 8)
                    {
                        break;
                    }
                }
                Err(ffmpeg::Error::Eof) => break,
                Err(e) => {
                    return Err(ProjectRunError::CombinedMux(format!(
                        "scan staged segment '{}': {e}",
                        seg.path.display()
                    )));
                }
            }
        }
        if interrupted.load(Ordering::Relaxed) {
            return Err(ProjectRunError::Cancelled);
        }
        if let (Some(start), Some(end)) = (min_pts, max_end)
            && end > start
        {
            scanned_dur_us = Some(rescale_to_us(end - start, video_tb)?);
        }
        if needs_full_scan && saw_missing_dts && !raw_pts.is_empty() {
            let mut sorted = raw_pts.clone();
            sorted.sort_unstable();
            let max_delay = sorted
                .iter()
                .zip(&raw_pts)
                .map(|(s, r)| s.saturating_sub(*r))
                .max()
                .unwrap_or(0)
                .max(0);
            let mut dts_vec: Vec<i64> = Vec::with_capacity(raw_pts.len());
            for (s, r) in sorted.into_iter().zip(&raw_pts) {
                let mut d = s.saturating_sub(max_delay);
                if let Some(&prev) = dts_vec.last()
                    && d <= prev
                {
                    d = prev.saturating_add(1).min(*r);
                }
                dts_vec.push(d);
            }
            synthetic_video_dts = Some(dts_vec);
        }
    }
    let video_origin_ticks = min_pts.unwrap_or(0);
    let (audio_lead_us, first_audio_norm_us) = if let Some(a_tb) = audio_tb {
        let v_orig_in_atb = rescale_between(video_origin_ticks, video_tb, a_tb)?;
        let lead = if let Some(a_dts) = min_audio_dts {
            let norm_a_dts = a_dts.saturating_sub(v_orig_in_atb);
            if norm_a_dts < 0 {
                rescale_to_us(norm_a_dts.saturating_neg(), a_tb)?.max(0)
            } else {
                0
            }
        } else {
            0
        };
        let seam_slop = rescale_between(1, video_tb, a_tb).unwrap_or(1).max(1);
        let first_norm = initial_audio_ts.iter().find_map(|&(pts, dts)| {
            let norm_dts = dts.saturating_sub(v_orig_in_atb);
            if norm_dts >= -seam_slop {
                let norm_pts = pts.saturating_sub(v_orig_in_atb).max(0);
                rescale_to_us(norm_pts, a_tb).ok()
            } else {
                None
            }
        });
        (lead, first_norm)
    } else {
        (0, None)
    };

    let lead_audio_packet = if local_muted {
        None
    } else {
        match (
            seg.audio_source.as_ref(),
            audio_params.as_ref(),
            audio_tb,
            first_audio_norm_us,
        ) {
            (Some(audio_src), Some(aparams), Some(a_tb), Some(first_us))
                if !audio_src.cleaned
                    && (audio_src.window.start() - audio_src.delay_secs) > 0.0
                    && first_us > 0 =>
            {
                let (clock_tb, fixed_frame_samples) = audio_clock_spec(aparams, a_tb);
                rescale_us(first_us, clock_tb).ok().and_then(|first_clock| {
                    probe_straddling_lead_audio_packet(
                        audio_src,
                        aparams,
                        a_tb,
                        clock_tb,
                        fixed_frame_samples,
                        first_clock,
                    )
                })
            }
            _ => None,
        }
    };

    let duration_us = rational_dur_us
        .or_else(|| {
            (stream_duration > 0)
                .then(|| rescale_to_us(stream_duration, video_tb).ok())
                .flatten()
                .filter(|&d| d > 0)
        })
        .or(scanned_dur_us)
        .unwrap_or_else(|| {
            ((seg.frames_processed as f64 / video_fps_f64) * 1_000_000.0).round() as i64
        })
        .max(1);

    Ok(ProbedSegment {
        video_index,
        video_tb,
        video_fps,
        video_fps_f64,
        video_params,
        video_color,
        video_full_range,
        video_origin_ticks,
        audio_lead_us,
        first_audio_norm_us,
        lead_audio_packet,
        duration_us,
        synthetic_video_dts,
        audio_index,
        audio_tb,
        audio_params,
    })
}

fn audio_clock_spec(params: &codec::Parameters, fallback_tb: Rational) -> (Rational, Option<i64>) {
    // SAFETY: `params` owns a live `AVCodecParameters`.
    let raw = unsafe { &*params.as_ptr() };
    if raw.sample_rate > 0 {
        (
            Rational(1, raw.sample_rate),
            (raw.frame_size > 0).then_some(i64::from(raw.frame_size)),
        )
    } else {
        (fallback_tb, None)
    }
}

fn packet_duration_clock(
    raw_dur_in_tb: i64,
    src_tb: Rational,
    clock_tb: Rational,
    fixed_frame_samples: Option<i64>,
) -> Result<i64, ProjectRunError> {
    let raw_dur_clock = if raw_dur_in_tb > 0 {
        rescale_between(raw_dur_in_tb, src_tb, clock_tb)?
    } else {
        0
    };
    Ok(match fixed_frame_samples {
        Some(fixed) if raw_dur_clock <= 0 || raw_dur_clock <= fixed * 11 / 10 => fixed,
        Some(fixed) => raw_dur_clock.max(fixed),
        None => raw_dur_clock,
    })
}

fn audio_params_match(
    ba: &codec::Parameters,
    ca: &codec::Parameters,
    strict_container_fields: bool,
) -> bool {
    // SAFETY: both `Parameters` values own live `AVCodecParameters`.
    let (ba_raw, ca_raw) = unsafe { (&*ba.as_ptr(), &*ca.as_ptr()) };
    let layout_mismatch = ba_raw.ch_layout.order != ffi::AVChannelOrder::AV_CHANNEL_ORDER_UNSPEC
        && ca_raw.ch_layout.order != ffi::AVChannelOrder::AV_CHANNEL_ORDER_UNSPEC
        // SAFETY: both `ch_layout` structs live inside valid `AVCodecParameters`.
        && unsafe { ffi::av_channel_layout_compare(&ba_raw.ch_layout, &ca_raw.ch_layout) } != 0;
    let container_fields_ok = !strict_container_fields
        || (ba_raw.bits_per_coded_sample == ca_raw.bits_per_coded_sample
            && ba_raw.block_align == ca_raw.block_align);
    ba_raw.codec_id == ca_raw.codec_id
        && ba_raw.sample_rate == ca_raw.sample_rate
        && ba_raw.ch_layout.nb_channels == ca_raw.ch_layout.nb_channels
        && container_fields_ok
        && !layout_mismatch
        && extradata_bytes(ba_raw) == extradata_bytes(ca_raw)
}

fn source_chapter_timing(ictx: &format::context::Input) -> Option<(f64, f64)> {
    let stream = ictx
        .streams()
        .best(ffmpeg::media::Type::Video)
        .or_else(|| ictx.streams().best(ffmpeg::media::Type::Audio))?;
    let tick = f64::from(stream.time_base());
    let start = if stream.start_time() == ffi::AV_NOPTS_VALUE {
        0.0
    } else {
        stream.start_time() as f64 * tick
    };
    let duration = if stream.duration() > 0 {
        stream.duration() as f64 * tick
    } else if stream.frames() > 0 && stream.avg_frame_rate().0 > 0 {
        stream.frames() as f64 / f64::from(stream.avg_frame_rate())
    } else {
        ictx.duration() as f64 / f64::from(ffi::AV_TIME_BASE)
    };
    (duration.is_finite() && duration > 0.0).then_some((start, duration))
}

/// Video stream start time for single-file origin rebasing, matching `FileAudio::open_single`
/// (0.0 for audio-only files so AAC priming and delayed audio-only clips keep their native origin).
fn single_file_video_origin(ictx: &format::context::Input) -> f64 {
    let Some(stream) = ictx.streams().best(ffmpeg::media::Type::Video) else {
        return 0.0;
    };
    let tb = stream.time_base();
    if stream.start_time() == ffi::AV_NOPTS_VALUE || !is_valid_rational(tb) {
        return 0.0;
    }
    let secs = stream.start_time() as f64 * f64::from(tb);
    if secs.is_finite() { secs } else { 0.0 }
}

/// Recover the single source audio packet straddling `audio_source.window.start() - delay_secs`
/// (`pts < start < pts + dur`, or dropped at `start` by coarse container rounding) that
/// file-audio passthrough omits when a clip begins mid-audio-frame.
fn probe_straddling_lead_audio_packet(
    audio_source: &StagedAudioSource,
    expected_params: &codec::Parameters,
    staged_audio_tb: Rational,
    clock_tb: Rational,
    fixed_frame_samples: Option<i64>,
    first_staged_norm_clock: i64,
) -> Option<LeadAudioPacket> {
    let start_secs = audio_source.window.start() - audio_source.delay_secs;
    if !start_secs.is_finite() || start_secs <= 0.0 || first_staged_norm_clock <= 0 {
        return None;
    }
    // Only reopen local regular files; one-shot FIFOs, pipes, and remote URLs must never
    // be reopened after staging completes (reopening a FIFO blocks waiting for a new writer).
    if !audio_source.paths.iter().all(|p| {
        let norm = local_ffmpeg_path(p);
        norm.to_str().is_none_or(|s| !has_ffmpeg_protocol_prefix(s))
            && std::fs::metadata(norm).is_ok_and(|m| m.is_file())
    }) {
        return None;
    }
    let chained = audio_source.paths.len() > 1;
    let mut next_start_secs = 0.0;
    let (mut ictx, shift_secs, chapter_start_secs) = {
        let mut found = None;
        for path in &audio_source.paths {
            let ictx = format::input(path).ok()?;
            let chapter_start = next_start_secs;
            let shift = if chained {
                let (origin, duration) = source_chapter_timing(&ictx)?;
                let shift = next_start_secs - origin;
                next_start_secs += duration;
                if next_start_secs <= start_secs {
                    continue;
                }
                shift
            } else {
                -single_file_video_origin(&ictx)
            };
            if ictx.streams().best(ffmpeg::media::Type::Audio).is_some() {
                found = Some((ictx, shift, chapter_start));
                break;
            }
        }
        found?
    };

    let (src_aidx, src_atb, src_params) = {
        let astream = ictx.streams().best(ffmpeg::media::Type::Audio)?;
        let tb = astream.time_base();
        if !is_valid_rational(tb) {
            return None;
        }
        (astream.index(), tb, astream.parameters().clone())
    };
    // Compare codec/stream identity across source and staged containers without rejecting
    // container-specific placeholders (e.g. MP4 `bits_per_coded_sample=16` vs MKV `32` for AAC).
    if !audio_params_match(expected_params, &src_params, false) {
        return None;
    }

    let target_in_file_secs = start_secs - shift_secs;
    if target_in_file_secs > 0.5 {
        let seek_ts = ((target_in_file_secs - 0.5) * f64::from(ffi::AV_TIME_BASE)).round() as i64;
        let _ = ictx.seek(seek_ts, ..seek_ts);
    }

    let start_clock = rescale_us(
        (start_secs * f64::from(ffi::AV_TIME_BASE)).round() as i64,
        clock_tb,
    )
    .ok()?;
    let shift_clock = rescale_us(
        (shift_secs * f64::from(ffi::AV_TIME_BASE)).round() as i64,
        clock_tb,
    )
    .ok()?;
    let chapter_lower_clock = if chained && chapter_start_secs > 0.0 {
        rescale_us(
            (chapter_start_secs * f64::from(ffi::AV_TIME_BASE)).round() as i64,
            clock_tb,
        )
        .ok()?
        .saturating_sub(start_clock)
    } else {
        i64::MIN
    };
    let delta_clock = shift_clock.saturating_sub(start_clock);
    let src_tick_clock = rescale_between(1, src_atb, clock_tb).unwrap_or(0).max(0);
    let staged_tick_clock = rescale_between(1, staged_audio_tb, clock_tb)
        .unwrap_or(0)
        .max(0);
    // Account for 1 ms container timescale / MP4 `mvhd` edit-list quantization.
    let ms_tick_clock = rescale_us(1_000, clock_tb).unwrap_or(0).max(0);
    let jitter_tol = src_tick_clock
        .max(staged_tick_clock)
        .max(ms_tick_clock)
        .saturating_mul(2)
        .saturating_add(4);

    let mut best: Option<LeadAudioPacket> = None;
    loop {
        let mut pkt = ffmpeg::Packet::empty();
        match pkt.read(&mut ictx) {
            Ok(()) => {
                if pkt.stream() != src_aidx || packet_is_discard(&pkt) {
                    continue;
                }
                let raw_pts = pkt.pts();
                let raw_dts = pkt.dts();
                let (Some(in_pts), Some(in_dts)) = (raw_pts.or(raw_dts), raw_dts.or(raw_pts))
                else {
                    continue;
                };
                let in_dts = in_dts.min(in_pts);
                let norm_pts_clock = rescale_between(in_pts, src_atb, clock_tb)
                    .ok()?
                    .checked_add(delta_clock)?;
                let norm_dts_clock = rescale_between(in_dts, src_atb, clock_tb)
                    .ok()?
                    .checked_add(delta_clock)?;
                if norm_dts_clock < chapter_lower_clock {
                    continue;
                }
                if norm_pts_clock >= first_staged_norm_clock.saturating_sub(jitter_tol) {
                    break;
                }
                if norm_dts_clock > jitter_tol {
                    break;
                }
                let pkt_dur_clock =
                    packet_duration_clock(pkt.duration(), src_atb, clock_tb, fixed_frame_samples)
                        .ok()?;
                if pkt_dur_clock <= 0 {
                    continue;
                }
                let norm_end_clock = norm_pts_clock.saturating_add(pkt_dur_clock);
                if norm_end_clock > 0
                    && norm_end_clock.saturating_sub(first_staged_norm_clock).abs() <= jitter_tol
                {
                    best = Some(LeadAudioPacket {
                        packet: pkt,
                        src_tb: src_atb,
                        norm_pts_clock,
                        pkt_dur_clock,
                    });
                }
            }
            Err(_) => break,
        }
    }
    best
}

fn check_combined_compatibility(
    base: &ProbedSegment,
    cand: &ProbedSegment,
    period_id: &str,
    clip_index: usize,
) -> Result<(), ProjectRunError> {
    let err = |reason: String| ProjectRunError::IncompatibleCombinedSegment {
        period_id: period_id.to_owned(),
        clip_index,
        reason,
    };
    // SAFETY: both `Parameters` values own live `AVCodecParameters`.
    let (bv, cv) = unsafe { (&*base.video_params.as_ptr(), &*cand.video_params.as_ptr()) };
    if bv.codec_id != cv.codec_id {
        return Err(err(format!(
            "video codec {:?} does not match {:?}",
            cand.video_params.id(),
            base.video_params.id()
        )));
    }
    if (bv.width, bv.height) != (cv.width, cv.height) {
        return Err(err(format!(
            "output resolution {}x{} does not match {}x{} (use fixed --width/--height when combining periods with different calibrations)",
            cv.width, cv.height, bv.width, bv.height
        )));
    }
    if extradata_bytes(bv) != extradata_bytes(cv) {
        return Err(err(
            "encoded video bitstream headers (extradata) differ between periods".into(),
        ));
    }
    if bv.codec_id == ffi::AVCodecID::AV_CODEC_ID_HEVC && bv.codec_tag != cv.codec_tag {
        return Err(err(
            "HEVC container sample entry tags differ between periods".into(),
        ));
    }
    if base.video_color != cand.video_color || base.video_full_range != cand.video_full_range {
        return Err(err(
            "video colorimetry or HDR metadata differs between periods; export separately with --output-dir"
                .into(),
        ));
    }
    let base_fps = base.video_fps_f64;
    let cand_fps = cand.video_fps_f64;
    if (base_fps - cand_fps).abs() / base_fps.max(cand_fps) > 1e-4 {
        return Err(err(format!(
            "video frame rate {cand_fps:.3} fps does not match {base_fps:.3} fps"
        )));
    }
    match (&base.audio_params, &cand.audio_params) {
        (None, None) => {}
        (Some(ba), Some(ca)) => {
            if !audio_params_match(ba, ca, true) {
                return Err(err(
                    "audio stream parameters differ between periods; export separately with --output-dir or disable audio with --audio-source none"
                        .into(),
                ));
            }
        }
        _ => {
            return Err(err(
                "audio presence differs between periods; export separately with --output-dir or disable audio with --audio-source none"
                    .into(),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn concat_segments_with_chapters(
    periods: &[ResolvedPeriod],
    segments: &[StagedSegment],
    staging_dir: &Path,
    output: &Path,
    container: Container,
    metadata_comment: Option<&str>,
    local_muted: bool,
    interrupted: &Arc<AtomicBool>,
) -> Result<usize, ProjectRunError> {
    if segments.is_empty() {
        return Err(ProjectRunError::CombinedMux(
            "no rendered segments to combine".into(),
        ));
    }
    crate::init();

    let mut probed = Vec::with_capacity(segments.len());
    for seg in segments {
        if interrupted.load(Ordering::Relaxed) {
            return Err(ProjectRunError::Cancelled);
        }
        probed.push(probe_staged_segment(
            &periods[seg.period_index].id,
            seg,
            local_muted,
            interrupted,
        )?);
    }
    for (seg, cand) in segments.iter().zip(probed.iter()).skip(1) {
        check_combined_compatibility(
            &probed[0],
            cand,
            &periods[seg.period_index].id,
            seg.clip_index,
        )?;
    }

    let seg0_leading_silence_limit_us = if container == Container::Mp4Fragmented {
        segments[0].audio_source.as_ref().map_or(0, |src| {
            let gap_secs = (src.delay_secs - src.window.start()).max(0.0);
            let gap_us = (gap_secs * 1_000_000.0).round() as i64;
            if src.cleaned && gap_us > 0 {
                // Cleaned segments are freshly AAC-encoded with an initial priming frame before
                // the delayed audio; reserve that frame so `LeadingSilence` stays strictly before it.
                let priming_us = probed[0].audio_params.as_ref().map_or(0, |p| {
                    // SAFETY: `p` owns a live `AVCodecParameters`.
                    let raw = unsafe { &*p.as_ptr() };
                    if raw.sample_rate > 0 && raw.initial_padding > 0 {
                        (i64::from(raw.initial_padding) * 1_000_000) / i64::from(raw.sample_rate)
                    } else {
                        0
                    }
                });
                gap_us.saturating_sub(priming_us).max(0)
            } else {
                gap_us
            }
        })
    } else {
        0
    };
    if seg0_leading_silence_limit_us > 0
        && let Some(aparams) = &probed[0].audio_params
        && !crate::egress::can_substitute_silence(aparams)
    {
        return Err(ProjectRunError::InvalidConfig(
            "positive audio delay on fragmented MP4 requires AAC or PCM audio".into(),
        ));
    }

    let policy = ContainerPolicy::for_container(container);
    let output_norm = local_ffmpeg_path(output);
    let ext = container_extension(Some(container));
    // Place temporary combined output inside the exclusively created `staging_dir` on the
    // same filesystem so atomic rename works without colliding with any pre-existing file.
    let tmp_path = staging_dir.join(format!("combined.{ext}"));

    let chapters_written = {
        let mut octx = format::output_as(&tmp_path, policy.muxer_name()).map_err(|e| {
            ProjectRunError::CombinedMux(format!(
                "open combined output '{}': {e}",
                tmp_path.display()
            ))
        })?;

        let base = &probed[0];
        let hev1_tag = u32::from_le_bytes(*b"hev1");
        // SAFETY: `base.video_params` owns a live `AVCodecParameters`.
        let preserve_hev1 = base.video_params.id() == codec::Id::HEVC
            && unsafe { (*base.video_params.as_ptr()).codec_tag } == hev1_tag
            && matches!(
                container,
                Container::Mp4 | Container::Mp4Fragmented | Container::Mov
            );
        let out_vidx = {
            let mut ost = octx
                .add_stream(ffmpeg::encoder::find(codec::Id::None))
                .map_err(|e| ProjectRunError::CombinedMux(format!("add video stream: {e}")))?;
            let mut out_vparams = base.video_params.clone();
            base.video_color
                .hdr_static
                .apply_to_codec_parameters(&mut out_vparams);
            ost.set_parameters(out_vparams);
            // SAFETY: newly added stream owns writable codec parameters until `write_header`.
            unsafe {
                (*ost.parameters().as_mut_ptr()).codec_tag =
                    if preserve_hev1 { hev1_tag } else { 0 };
            }
            ost.set_rate(base.video_fps);
            ost.set_avg_frame_rate(base.video_fps);
            ost.set_time_base(base.video_tb);
            ost.index()
        };
        if !preserve_hev1 {
            apply_video_codec_tag(&mut octx, out_vidx, base.video_params.id());
        }

        // Preserve codec priming metadata (`initial_padding`) only when segment 0 starts at
        // `t = 0` with a negative-PTS priming packet; mid-stream trims align a valid audio
        // packet to `pts >= 0` and must not instruct muxers (e.g. MKV `CodecDelay`) to discard
        // leading samples.
        let preserve_initial_padding = base.audio_lead_us > 0
            && base.lead_audio_packet.is_none()
            && !segments[0]
                .audio_source
                .as_ref()
                .is_some_and(|src| src.window.start() > 0.0 || src.delay_secs != 0.0);
        let out_aidx = if let (Some(aparams), Some(atb)) = (&base.audio_params, base.audio_tb) {
            let mut ost = octx
                .add_stream(ffmpeg::encoder::find(codec::Id::None))
                .map_err(|e| ProjectRunError::CombinedMux(format!("add audio stream: {e}")))?;
            ost.set_parameters(aparams.clone());
            ost.set_time_base(atb);
            // SAFETY: newly added stream owns writable codec parameters until `write_header`.
            unsafe {
                let out_params = ost.parameters().as_mut_ptr();
                (*out_params).codec_tag = 0;
                if !preserve_initial_padding {
                    (*out_params).initial_padding = 0;
                }
            }
            Some(ost.index())
        } else {
            None
        };

        if let Some(comment) = metadata_comment {
            let key = CString::new("comment").expect("static key");
            let val = CString::new(comment).map_err(|_| {
                ProjectRunError::CombinedMux("metadata comment contains NUL byte".into())
            })?;
            // SAFETY: `octx` owns a live `AVFormatContext` until drop.
            let rc = unsafe {
                ffi::av_dict_set(
                    &mut (*octx.as_mut_ptr()).metadata,
                    key.as_ptr(),
                    val.as_ptr(),
                    0,
                )
            };
            if rc < 0 {
                return Err(ProjectRunError::CombinedMux(format!(
                    "set metadata comment: {}",
                    ffmpeg::Error::from(rc)
                )));
            }
        }

        // Align chapter markers with the actual presented video timeline:
        // - Plain MP4/MOV preserve negative priming via edit lists (`chapter_lead_us = 0`).
        // - Fragmented MP4 (`empty_moov`) shifts frames 1..N forward by `base.audio_lead_us`
        //   while clamping frame 0 to `tfdt = 0`.
        // - Matroska's `avoid_negative_ts` behavior varies across FFmpeg versions (6.x shifts
        //   all packets by the negative priming/B-frame lead; 9.x writes signed block offsets
        //   keeping video at 0). Since `seg_0.mkv` was muxed by the same linked `matroska`
        //   muxer, `base.video_origin_ticks` directly reports the exact shift it will apply.
        let chapter_lead_us = match container {
            Container::Mp4Fragmented => base.audio_lead_us,
            Container::Mkv if base.video_origin_ticks > 0 => {
                rescale_to_us(base.video_origin_ticks, base.video_tb)?
            }
            _ => 0,
        };
        let mut chapter_offset_us = chapter_lead_us;
        for (idx, (seg, info)) in segments.iter().zip(probed.iter()).enumerate() {
            let start_us = if idx == 0 && container == Container::Mp4Fragmented {
                // `empty_moov` clamps fragment 0's first frame to `tfdt = 0` while shifting
                // frames 1..N (and every subsequent chapter boundary) by `chapter_lead_us`.
                0
            } else {
                chapter_offset_us
            };
            let end_us = chapter_offset_us
                .checked_add(info.duration_us)
                .ok_or_else(|| ProjectRunError::CombinedMux("chapter timestamp overflow".into()))?;
            let period = &periods[seg.period_index];
            let title = entry_chapter_title(period, seg.clip_index, &period.clips[seg.clip_index]);
            octx.add_chapter(
                idx as i64,
                Rational(1, ffi::AV_TIME_BASE),
                start_us,
                end_us,
                &title,
            )
            .map_err(|e| ProjectRunError::CombinedMux(format!("add chapter '{title}': {e}")))?;
            chapter_offset_us = end_us;
        }

        let color = OutputColor {
            metadata: base.video_color,
            full_range: base.video_full_range,
            rgba_matrix: None,
        };
        octx.write_header_with(policy.muxer_options(color))
            .map_err(|e| ProjectRunError::CombinedMux(format!("write combined header: {e}")))?;

        let out_vtb = octx
            .stream(out_vidx)
            .expect("added video stream")
            .time_base();
        let out_atb = out_aidx.map(|i| octx.stream(i).expect("added audio stream").time_base());
        let allow_equal_dts = {
            let name = CString::new(policy.muxer_name()).expect("static muxer name");
            // SAFETY: static format descriptor lookup.
            let fmt =
                unsafe { ffi::av_guess_format(name.as_ptr(), std::ptr::null(), std::ptr::null()) };
            !fmt.is_null() && unsafe { ((*fmt).flags & ffi::AVFMT_TS_NONSTRICT) != 0 }
        };

        let (audio_clock_tb, audio_fixed_frame_samples) = match (&base.audio_params, out_atb) {
            (Some(aparams), Some(dst_atb)) => {
                let (clock_tb, fixed) = audio_clock_spec(aparams, dst_atb);
                (Some(clock_tb), fixed)
            }
            _ => (None, None),
        };

        let silent_audio_template = if seg0_leading_silence_limit_us > 0 {
            base.audio_params
                .as_ref()
                .and_then(crate::egress::SilentAudioFrame::for_params)
        } else {
            None
        };

        struct CombinedAudioState {
            last_audio_dts: Option<i64>,
            last_audio_end_clock: Option<i64>,
            leading_silence: crate::egress::LeadingSilence,
            seg_audio_last_dts: Option<i64>,
            seg_audio_snapped_shift: Option<i64>,
            seg_audio_written: bool,
        }

        let mut offset_us = 0i64;
        let mut last_video_dts: Option<i64> = None;
        let mut audio_state = CombinedAudioState {
            last_audio_dts: None,
            last_audio_end_clock: None,
            leading_silence: crate::egress::LeadingSilence::new(seg0_leading_silence_limit_us),
            seg_audio_last_dts: None,
            seg_audio_snapped_shift: None,
            seg_audio_written: false,
        };

        for seg_idx in 0..segments.len() {
            if interrupted.load(Ordering::Relaxed) {
                return Err(ProjectRunError::Cancelled);
            }
            let seg = &segments[seg_idx];
            let lead_audio_packet = probed[seg_idx].lead_audio_packet.take();
            let had_lead_audio_packet = lead_audio_packet.is_some();
            let info = &probed[seg_idx];
            let mut ictx = format::input(&seg.path).map_err(|e| {
                ProjectRunError::CombinedMux(format!(
                    "reopen staged segment '{}': {e}",
                    seg.path.display()
                ))
            })?;
            let next_offset_us = offset_us
                .checked_add(info.duration_us)
                .ok_or_else(|| ProjectRunError::CombinedMux("combined duration overflow".into()))?;
            let v_shift = rescale_us(offset_us, out_vtb)?;
            let v_origin = info.video_origin_ticks;
            let a_origin_in = info
                .audio_tb
                .map(|tb| rescale_between(v_origin, info.video_tb, tb))
                .transpose()?;
            let a_seam_slop_in = info
                .audio_tb
                .map(|tb| rescale_between(1, info.video_tb, tb).unwrap_or(1).max(1))
                .unwrap_or(1);
            let a_shift_clock = audio_clock_tb
                .map(|tb| rescale_us(offset_us, tb))
                .transpose()?;
            let a_upper_clock = audio_clock_tb
                .map(|tb| rescale_us(next_offset_us, tb))
                .transpose()?;
            let next_first_clock = probed
                .get(seg_idx + 1)
                .filter(|next| next.lead_audio_packet.is_none())
                .and_then(|next| next.first_audio_norm_us)
                .zip(audio_clock_tb)
                .map(|(us, tb)| rescale_us(us, tb))
                .transpose()?;
            let a_jitter_tol_clock = info
                .audio_tb
                .zip(audio_clock_tb)
                .map(|(in_tb, clock_tb)| {
                    let in_tick = rescale_between(1, in_tb, clock_tb).unwrap_or(0).max(0);
                    // Cover 1 ms MP4 `mvhd` edit-list quantization and MKV millisecond rounding.
                    let ms_tick = rescale_us(1_000, clock_tb).unwrap_or(0).max(0);
                    in_tick.max(ms_tick)
                })
                .unwrap_or(0);

            let boundary_audio_min_dts = audio_state.last_audio_dts;
            audio_state.seg_audio_last_dts = None;
            audio_state.seg_audio_snapped_shift = None;
            audio_state.seg_audio_written = false;
            let mut seg_video_pkt_idx = 0usize;
            let mut packet_counter = 0u32;

            let write_audio_packet = |octx: &mut format::context::Output,
                                      audio_state: &mut CombinedAudioState,
                                      mut packet: ffmpeg::Packet,
                                      pkt_in_tb: Rational,
                                      norm_pts_clock: i64,
                                      pkt_dur_clock: i64,
                                      is_lead_packet: bool|
             -> Result<(), ProjectRunError> {
                let (Some(dst_aidx), Some(dst_atb), Some(clock_tb), Some(shift_clock)) =
                    (out_aidx, out_atb, audio_clock_tb, a_shift_clock)
                else {
                    return Ok(());
                };

                // For segment 0 when a mid-frame clip start dropped a straddling packet,
                // pick whichever of the lead packet or first staged packet lies closer to
                // `0` and align it to `0` (<= half an audio frame shift) so fMP4 `empty_moov`
                // never stretches packet 0's `tfdt` and MP4/MKV have zero opening gap.
                if seg_idx == 0 && had_lead_audio_packet {
                    if is_lead_packet {
                        if pkt_dur_clock <= 0
                            || norm_pts_clock.saturating_add(pkt_dur_clock / 2) < 0
                        {
                            return Ok(());
                        }
                        audio_state.seg_audio_snapped_shift =
                            Some(shift_clock.saturating_sub(norm_pts_clock));
                    } else if audio_state.seg_audio_snapped_shift.is_none()
                        && pkt_dur_clock > 0
                        && norm_pts_clock > 0
                        && norm_pts_clock <= pkt_dur_clock
                    {
                        audio_state.seg_audio_snapped_shift =
                            Some(shift_clock.saturating_sub(norm_pts_clock));
                    }
                }

                let nominal_pts_clock = norm_pts_clock
                    .checked_add(shift_clock)
                    .ok_or_else(|| ProjectRunError::CombinedMux("audio PTS overflow".into()))?;

                // Before locking segment `seg_idx > 0`'s seam offset, skip any leading
                // packet whose midpoint is already covered by `prev_end` so the seam picks
                // whichever of the straddling lead packet or first staged packet aligns
                // closest to `prev_end` (keeping cumulative drift bounded within ±half a
                // frame with zero gaps).
                if seg_idx > 0
                    && audio_state.seg_audio_snapped_shift.is_none()
                    && let Some(prev_end) = audio_state.last_audio_end_clock
                    && pkt_dur_clock > 0
                    && nominal_pts_clock.saturating_add(pkt_dur_clock / 2) <= prev_end
                {
                    return Ok(());
                }

                let effective_shift_clock = if seg_idx > 0 {
                    *audio_state.seg_audio_snapped_shift.get_or_insert_with(|| {
                        if let Some(prev_end) = audio_state.last_audio_end_clock {
                            let diff = prev_end.saturating_sub(nominal_pts_clock);
                            if prev_end >= nominal_pts_clock
                                || (pkt_dur_clock > 0 && (-diff) <= pkt_dur_clock)
                            {
                                shift_clock.saturating_add(diff)
                            } else {
                                shift_clock
                            }
                        } else {
                            shift_clock
                        }
                    })
                } else {
                    audio_state.seg_audio_snapped_shift.unwrap_or(shift_clock)
                };

                let mut out_pts_clock = norm_pts_clock
                    .checked_add(effective_shift_clock)
                    .ok_or_else(|| ProjectRunError::CombinedMux("audio PTS overflow".into()))?;
                if let Some(prev_end) = audio_state.last_audio_end_clock {
                    let delta = out_pts_clock.saturating_sub(prev_end);
                    if delta.abs() <= a_jitter_tol_clock {
                        out_pts_clock = prev_end;
                    } else if out_pts_clock < prev_end {
                        if pkt_dur_clock > 0
                            && out_pts_clock.saturating_add(pkt_dur_clock) <= prev_end
                        {
                            return Ok(());
                        }
                        out_pts_clock = prev_end;
                    }
                }

                if let Some(upper_clock) = a_upper_clock {
                    let lookahead_clock = next_first_clock
                        .filter(|&v| v > 0 && pkt_dur_clock > 0)
                        .map_or(0, |v| v.min(pkt_dur_clock));
                    let cutoff_clock = upper_clock.saturating_add(lookahead_clock);
                    let keep_minimum_first = seg_idx == 0
                        && !audio_state.seg_audio_written
                        && out_pts_clock < cutoff_clock;
                    if !keep_minimum_first {
                        if pkt_dur_clock > 0 {
                            if out_pts_clock.saturating_add(pkt_dur_clock / 2) >= cutoff_clock {
                                return Ok(());
                            }
                        } else if out_pts_clock >= cutoff_clock {
                            return Ok(());
                        }
                    }
                }

                packet.rescale_ts(pkt_in_tb, dst_atb);
                let mut out_pts = rescale_between(out_pts_clock, clock_tb, dst_atb)?;
                let mut out_dts = out_pts;
                if seg_idx == 0
                    && let Some(template) = silent_audio_template.as_ref()
                {
                    audio_state.leading_silence.emit_before_first_audio(
                        template,
                        dst_aidx,
                        dst_atb,
                        out_dts,
                        true,
                        |silent| {
                            let s_dts = silent.dts().or_else(|| silent.pts());
                            silent.write_interleaved(octx).map_err(|e| {
                                ProjectRunError::CombinedMux(format!(
                                    "write leading silent audio: {e}"
                                ))
                            })?;
                            if let Some(d) = s_dts {
                                audio_state.seg_audio_last_dts = Some(d);
                                audio_state.last_audio_dts = Some(d);
                            }
                            Ok::<_, ProjectRunError>(())
                        },
                    )?;
                    if audio_state
                        .leading_silence
                        .last_dst_dts()
                        .is_some_and(|prev| out_dts <= prev)
                    {
                        return Ok(());
                    }
                }
                if boundary_audio_min_dts.is_some_and(|min| out_dts <= min) {
                    return Ok(());
                }
                if let Some(prev) = audio_state.seg_audio_last_dts {
                    if out_dts < prev {
                        return Ok(());
                    }
                    if out_dts == prev && !allow_equal_dts {
                        out_dts = prev.checked_add(1).ok_or_else(|| {
                            ProjectRunError::CombinedMux("audio DTS overflow".into())
                        })?;
                        out_pts = out_pts.max(out_dts);
                    }
                }
                if pkt_dur_clock > 0 {
                    let out_dur = rescale_between(pkt_dur_clock, clock_tb, dst_atb)?;
                    if out_dur > 0 {
                        packet.set_duration(out_dur);
                    }
                }
                packet.set_pts(Some(out_pts));
                packet.set_dts(Some(out_dts));
                packet.set_stream(dst_aidx);
                packet.write_interleaved(octx).map_err(|e| {
                    ProjectRunError::CombinedMux(format!("write audio packet: {e}"))
                })?;
                if out_pts_clock >= 0 {
                    audio_state.seg_audio_written = true;
                }
                audio_state.seg_audio_last_dts = Some(out_dts);
                audio_state.last_audio_dts = Some(out_dts);
                audio_state.last_audio_end_clock = if pkt_dur_clock > 0 {
                    Some(out_pts_clock.saturating_add(pkt_dur_clock))
                } else {
                    None
                };
                Ok(())
            };

            if let Some(lead) = lead_audio_packet {
                write_audio_packet(
                    &mut octx,
                    &mut audio_state,
                    lead.packet,
                    lead.src_tb,
                    lead.norm_pts_clock,
                    lead.pkt_dur_clock,
                    true,
                )?;
            }

            loop {
                packet_counter = packet_counter.wrapping_add(1);
                if packet_counter.is_multiple_of(256) && interrupted.load(Ordering::Relaxed) {
                    return Err(ProjectRunError::Cancelled);
                }
                let mut packet = ffmpeg::Packet::empty();
                match packet.read(&mut ictx) {
                    Ok(()) => {
                        let stream_idx = packet.stream();
                        if stream_idx == info.video_index {
                            let synth_dts_in_tb = info
                                .synthetic_video_dts
                                .as_ref()
                                .and_then(|v| v.get(seg_video_pkt_idx).copied());
                            seg_video_pkt_idx += 1;
                            // When a PTS-only container (e.g. Matroska with B-frames) omitted DTS,
                            // apply the segment-wide monotonic synthetic DTS timeline consistently
                            // across all video packets (including keyframes where demuxers fill dts=pts).
                            if let Some(sd) = synth_dts_in_tb {
                                packet.set_dts(Some(sd));
                            }
                            if v_origin != 0 {
                                if let Some(p) = packet.pts() {
                                    packet.set_pts(Some(p.checked_sub(v_origin).ok_or_else(
                                        || {
                                            ProjectRunError::CombinedMux(
                                                "video PTS origin overflow".into(),
                                            )
                                        },
                                    )?));
                                }
                                if let Some(d) = packet.dts() {
                                    packet.set_dts(Some(d.checked_sub(v_origin).ok_or_else(
                                        || {
                                            ProjectRunError::CombinedMux(
                                                "video DTS origin overflow".into(),
                                            )
                                        },
                                    )?));
                                }
                            }
                            packet.rescale_ts(info.video_tb, out_vtb);
                            let raw_pts = packet.pts();
                            let raw_dts = packet.dts();
                            let (Some(pts), Some(dts)) = (raw_pts.or(raw_dts), raw_dts.or(raw_pts))
                            else {
                                continue;
                            };
                            let mut out_pts = pts.checked_add(v_shift).ok_or_else(|| {
                                ProjectRunError::CombinedMux("video PTS overflow".into())
                            })?;
                            let mut out_dts = dts.checked_add(v_shift).ok_or_else(|| {
                                ProjectRunError::CombinedMux("video DTS overflow".into())
                            })?;
                            // Clamp only colliding DTS at segment seams (e.g. short zero-B-frame
                            // segment followed by B-pyramid segment) so presentation timestamps
                            // stay locked to chapter and audio offsets.
                            if let Some(prev) = last_video_dts
                                && out_dts <= prev
                            {
                                out_dts = prev.checked_add(1).ok_or_else(|| {
                                    ProjectRunError::CombinedMux(
                                        "video DTS monotonic overflow".into(),
                                    )
                                })?;
                            }
                            if out_pts < out_dts {
                                out_pts = out_dts;
                            }
                            if seg_idx == 0
                                && audio_state.leading_silence.is_pending()
                                && let (Some(dst_aidx), Some(dst_atb), Some(template)) =
                                    (out_aidx, out_atb, silent_audio_template.as_ref())
                            {
                                let video_dts_us = rescale_to_us(out_dts, out_vtb)?;
                                audio_state.leading_silence.emit_up_to_video(
                                    template,
                                    dst_aidx,
                                    dst_atb,
                                    video_dts_us,
                                    |silent| {
                                        let s_dts = silent.dts().or_else(|| silent.pts());
                                        silent.write_interleaved(&mut octx).map_err(|e| {
                                            ProjectRunError::CombinedMux(format!(
                                                "write leading silent audio: {e}"
                                            ))
                                        })?;
                                        if let Some(d) = s_dts {
                                            audio_state.seg_audio_last_dts = Some(d);
                                            audio_state.last_audio_dts = Some(d);
                                        }
                                        Ok::<_, ProjectRunError>(())
                                    },
                                )?;
                            }
                            packet.set_pts(Some(out_pts));
                            packet.set_dts(Some(out_dts));
                            packet.set_stream(out_vidx);
                            packet.write_interleaved(&mut octx).map_err(|e| {
                                ProjectRunError::CombinedMux(format!("write video packet: {e}"))
                            })?;
                            last_video_dts = Some(out_dts);
                        } else if Some(stream_idx) == info.audio_index
                            && let (Some(in_atb), Some(clock_tb), Some(a_orig_in)) =
                                (info.audio_tb, audio_clock_tb, a_origin_in)
                        {
                            if seg_idx > 0 && packet_is_discard(&packet) {
                                continue;
                            }
                            let raw_pts = packet.pts();
                            let raw_dts = packet.dts();
                            let (Some(in_pts), Some(in_dts)) =
                                (raw_pts.or(raw_dts), raw_dts.or(raw_pts))
                            else {
                                continue;
                            };
                            let in_dts = in_dts.min(in_pts);
                            let mut norm_pts_in =
                                in_pts.checked_sub(a_orig_in).ok_or_else(|| {
                                    ProjectRunError::CombinedMux("audio PTS origin overflow".into())
                                })?;
                            let norm_dts_in = in_dts.checked_sub(a_orig_in).ok_or_else(|| {
                                ProjectRunError::CombinedMux("audio DTS origin overflow".into())
                            })?;
                            if seg_idx > 0 {
                                if norm_dts_in < -a_seam_slop_in {
                                    continue;
                                }
                                if norm_dts_in < 0 {
                                    norm_pts_in = norm_pts_in.max(0);
                                }
                            }
                            let pkt_dur_clock = packet_duration_clock(
                                packet.duration(),
                                in_atb,
                                clock_tb,
                                audio_fixed_frame_samples,
                            )?;
                            let norm_pts_clock = rescale_between(norm_pts_in, in_atb, clock_tb)?;
                            write_audio_packet(
                                &mut octx,
                                &mut audio_state,
                                packet,
                                in_atb,
                                norm_pts_clock,
                                pkt_dur_clock,
                                false,
                            )?;
                        }
                    }
                    Err(ffmpeg::Error::Eof) => break,
                    Err(e) => {
                        return Err(ProjectRunError::CombinedMux(format!(
                            "read staged segment '{}': {e}",
                            seg.path.display()
                        )));
                    }
                }
            }
            if seg_idx == 0
                && audio_state.leading_silence.is_pending()
                && let (Some(dst_aidx), Some(dst_atb), Some(template)) =
                    (out_aidx, out_atb, silent_audio_template.as_ref())
            {
                audio_state.leading_silence.emit_up_to_video(
                    template,
                    dst_aidx,
                    dst_atb,
                    info.duration_us,
                    |silent| {
                        let s_dts = silent.dts().or_else(|| silent.pts());
                        let s_dur = silent.duration();
                        silent.write_interleaved(&mut octx).map_err(|e| {
                            ProjectRunError::CombinedMux(format!("write leading silent audio: {e}"))
                        })?;
                        if let Some(d) = s_dts {
                            audio_state.seg_audio_last_dts = Some(d);
                            audio_state.last_audio_dts = Some(d);
                            if !audio_state.seg_audio_written
                                && let Some(clock_tb) = audio_clock_tb
                                && let Ok(c_dts) = rescale_between(d, dst_atb, clock_tb)
                                && let Ok(c_dur) = rescale_between(s_dur.max(0), dst_atb, clock_tb)
                            {
                                audio_state.last_audio_end_clock =
                                    Some(c_dts.saturating_add(c_dur));
                            }
                        }
                        Ok::<_, ProjectRunError>(())
                    },
                )?;
            }
            offset_us = next_offset_us;
        }

        if interrupted.load(Ordering::Relaxed) {
            return Err(ProjectRunError::Cancelled);
        }
        octx.write_trailer()
            .map_err(|e| ProjectRunError::CombinedMux(format!("write combined trailer: {e}")))?;
        segments.len()
    };

    if interrupted.load(Ordering::Relaxed) {
        return Err(ProjectRunError::Cancelled);
    }
    std::fs::rename(&tmp_path, output_norm).map_err(|e| {
        ProjectRunError::CombinedMux(format!(
            "finalize combined output '{}': {e}",
            output_norm.display()
        ))
    })?;
    Ok(chapters_written)
}
