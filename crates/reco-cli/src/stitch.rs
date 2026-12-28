//! Stitch subcommand: encode per-camera video files into a panoramic
//! output.
//!
//! Uses [`reco_io::run_stitch_job`] + [`reco_io::StitchConfig`] for all cases,
//! including autocam via `StitchHooks::on_session`.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub mod input;

/// Typed CLI selector for `--output-projection`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum OutputProjection {
    /// Standard rectilinear perspective view (supports AI autocam / trajectory panning).
    Perspective,
    /// Generalized Panini wide-angle panorama (straight verticals, natural perspective).
    Panini,
    /// Equirectangular longitude/latitude panorama (up to 360°).
    Equirectangular,
    /// Cylindrical panorama (`lon × tan(lat)`).
    Cylinder,
}

impl OutputProjection {
    /// Canonical lowercase name for export metadata and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Perspective => "perspective",
            Self::Panini => "panini",
            Self::Equirectangular => "equirectangular",
            Self::Cylinder => "cylinder",
        }
    }
}

/// Arguments for the stitch subcommand, collected from CLI parsing.
pub struct StitchArgs<'a> {
    /// Input videos, one per camera in projection order (or one frame-packed file with `input_layout`).
    pub inputs: &'a [String],
    /// Optional frame-packed grid layout (`vstack`, `hstack`, or `ROWSxCOLS`) for single-file stacked rigs.
    pub input_layout: Option<input::InputLayout>,
    /// Explicit live input cadence and synchronization controls.
    pub live_input: input::LiveInputArgs,
    pub audio_source: reco_io::output::AudioMode,
    pub audio_mute: reco_io::output::AudioMuteControl,
    pub audio_delay: reco_io::output::AudioDelaySync,
    pub audio_cleanup: reco_io::output::AudioCleanupConfig,
    pub commentary: Option<reco_io::output::CommentaryConfig>,
    pub calibration: &'a str,
    pub output: &'a str,
    pub stream_url: Option<String>,
    /// Derive output dimensions and fixed pose from calibration geometry (`--size native`).
    pub native_size: bool,
    /// Optional width cap for `--size native`.
    pub max_width: Option<u32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub blend: Option<f32>,
    pub seam_offset: Option<f32>,
    pub show_seam_line: bool,
    /// Output projection map (`None` = default Perspective, or Panini when `--panorama-arc` is set).
    pub output_projection: Option<OutputProjection>,
    /// Optional Generalized Panini compression factor `d ∈ [0.0, 2.0]` (defaults to `1.0` when Panini is active).
    pub panini_d: Option<f64>,
    pub panorama_arc: Option<f64>,
    pub panorama_vertical_fov: Option<f64>,
    pub window: reco_io::ProcessingWindow,
    pub max_frames: Option<u64>,
    pub encoder_name: Option<String>,
    /// Device identifier for the named encoder.
    pub encoder_device: Option<String>,
    pub codec: Option<&'a str>,
    pub bit_depth: reco_io::output::BitDepthPolicy,
    pub tone_map: reco_io::output::ToneMapPolicy,
    pub color_preset: reco_core::render::color::ColorGradePreset,
    pub color_match: reco_core::render::color::ColorMatchMode,
    pub quality: &'a str,
    pub sync_offset_us: Option<i64>,
    pub model_path: Option<&'a str>,
    pub detection_interval: u64,
    pub lookahead: f64,
    pub lookahead_mode: reco_core::session::LookaheadPolicy,
    pub lookahead_memory_bytes: Option<usize>,
    pub tracking_mode: &'a str,
    pub quality_value: Option<u8>,
    pub preset: Option<String>,
    /// Output container selector (`mp4` / `fmp4` / `mkv`). None
    /// means default (plain MP4, finalized at close). `mkv` or
    /// `fmp4` for streamable tee use.
    pub container: Option<&'a str>,
    /// Optional replay-recording output path. When `Some`, the
    /// stitch job writes a stacked-video copy of the source frames
    /// alongside the stitched output (requires the `replay` feature
    /// flag on reco-cli).
    pub replay_path: Option<&'a str>,
    /// Optional replay-tile downscale `(width, height)`. When
    /// `Some`, the GPU pack shader produces smaller replay tiles.
    /// Has no effect without [`Self::replay_path`]. GPU path only -
    /// CPU-resident sources log a warn and record at source dims.
    pub replay_scale: Option<(u32, u32)>,
    /// Deliver host images for CPU preprocessing while allowing hardware decoding.
    pub no_zero_copy: bool,
    pub cpu: bool,
    /// Path for pipeline event JSONL output.
    pub events_path: Option<&'a str>,
    /// Precomputed trajectory CSV (overrides AI panner).
    pub trajectory_path: Option<&'a str>,
    /// FieldPanner tuning JSON (field mode); only present keys override.
    pub panner_config_path: Option<&'a str>,
    /// Named panner preset (base config); JSON overlays on top.
    pub panner_preset: Option<&'a str>,
    /// Optional path to write the privacy-safe full-session benchmark report JSON.
    pub benchmark_json_path: Option<&'a str>,
}

const MAX_OUTPUT_DIM: u32 = 8192;

/// Validate size/tracking option combinations before touching calibration or media files.
fn validate_size_args(args: &StitchArgs<'_>) -> anyhow::Result<()> {
    if args.max_width.is_some() && !args.native_size {
        anyhow::bail!("--max-width requires --size native");
    }
    if let Some(max_w) = args.max_width {
        anyhow::ensure!(
            max_w >= 2,
            "--max-width must be at least 2 pixels, got {max_w}"
        );
    }
    if args.panorama_arc.is_some() != args.panorama_vertical_fov.is_some() {
        anyhow::bail!("--panorama-arc and --panorama-vertical-fov must be provided together");
    }
    if args.output_projection == Some(OutputProjection::Perspective) && args.panorama_arc.is_some()
    {
        anyhow::bail!(
            "--output-projection perspective cannot be combined with --panorama-arc / --panorama-vertical-fov"
        );
    }
    if args.input_layout.is_some() && args.sync_offset_us.is_some() {
        anyhow::bail!(
            "--input-layout cannot be combined with --sync-offset-ms (packed frames are already synchronized)"
        );
    }
    let effective_chart_kind = match args.output_projection {
        Some(kind) => kind,
        None if args.panorama_arc.is_some() => OutputProjection::Panini,
        None => OutputProjection::Perspective,
    };
    if args.panini_d.is_some() && effective_chart_kind != OutputProjection::Panini {
        anyhow::bail!(
            "--panini-d requires a Panini output chart (pass --output-projection panini or --panorama-arc)"
        );
    }
    let has_fixed_chart = effective_chart_kind != OutputProjection::Perspective;
    if has_fixed_chart {
        anyhow::ensure!(
            args.model_path.is_none()
                && args.trajectory_path.is_none()
                && args.tracking_mode != "sweep",
            "fixed panorama output does not support --model, --trajectory, or --tracking sweep"
        );
    }
    if args.native_size {
        anyhow::ensure!(
            args.width.is_none() && args.height.is_none(),
            "--size native cannot be combined with --width or --height"
        );
        anyhow::ensure!(
            args.panorama_arc.is_none() && args.panorama_vertical_fov.is_none(),
            "--size native cannot be combined with --panorama-arc"
        );
        anyhow::ensure!(
            args.model_path.is_none()
                && args.trajectory_path.is_none()
                && args.tracking_mode != "sweep",
            "--size native uses a fixed panorama pose and cannot be combined with --model, --trajectory, or --tracking sweep"
        );
    } else {
        if let Some(w) = args.width {
            anyhow::ensure!(
                (1..=MAX_OUTPUT_DIM).contains(&w),
                "Output width {w} out of range: must be 1..={MAX_OUTPUT_DIM}",
            );
        }
        if let Some(h) = args.height {
            anyhow::ensure!(
                (1..=MAX_OUTPUT_DIM).contains(&h),
                "Output height {h} out of range: must be 1..={MAX_OUTPUT_DIM}",
            );
        }
    }
    Ok(())
}

/// Resolve final `(width, height)` for perspective, fitted native, or fixed chart outputs.
fn resolve_output_dimensions(
    args: &StitchArgs<'_>,
    resolved_output_chart: Option<reco_core::projection::SphericalMap>,
    fitted_chart_size: Option<(u32, u32)>,
    resolved_native: Option<reco_core::projection::FittedMap>,
) -> anyhow::Result<(u32, u32)> {
    let (w, h) = match (resolved_output_chart, fitted_chart_size, resolved_native) {
        (Some(_), Some((w, h)), _) if args.width.is_none() && args.height.is_none() => (w, h),
        (Some(chart), _, _) => {
            let natural = chart.natural_aspect();
            match (args.width, args.height) {
                (Some(w), Some(h)) => (w, h),
                (Some(w), None) => {
                    let w = (w & !1).max(2);
                    let h = (((f64::from(w) / natural).round() as u32) & !1).max(2);
                    (w, h)
                }
                (None, Some(h)) => {
                    let h = (h & !1).max(2);
                    let w = (((f64::from(h) * natural).round() as u32) & !3).max(4);
                    (w, h)
                }
                (None, None) => {
                    let mut w = args.max_width.unwrap_or(3840).clamp(64, MAX_OUTPUT_DIM) & !3;
                    let mut h = (((f64::from(w) / natural).round() as u32).max(64)) & !3;
                    if h > MAX_OUTPUT_DIM {
                        h = MAX_OUTPUT_DIM & !3;
                        w = (((f64::from(h) * natural).round() as u32).clamp(64, MAX_OUTPUT_DIM))
                            & !3;
                    }
                    (w, h)
                }
            }
        }
        (_, _, Some(native)) => (native.width, native.height),
        _ => (args.width.unwrap_or(1920), args.height.unwrap_or(1080)),
    };
    if !args.native_size {
        anyhow::ensure!(
            (1..=MAX_OUTPUT_DIM).contains(&w) && (1..=MAX_OUTPUT_DIM).contains(&h),
            "Resolved output dimensions {w}x{h} out of range: width and height must be 1..={MAX_OUTPUT_DIM}",
        );
    }
    Ok((w, h))
}

/// Run the stitch subcommand.
pub fn run_stitch(args: StitchArgs<'_>, interrupted: &Arc<AtomicBool>) -> anyhow::Result<()> {
    #[cfg(feature = "autocam")]
    let tracking_mode = crate::helpers::parse_tracking_mode(args.tracking_mode)?;
    validate_size_args(&args)?;

    #[cfg(feature = "autocam")]
    if args.trajectory_path.is_none()
        && tracking_mode != reco_autocam::TrackingMode::Sweep
        && let Some(model_path) = args.model_path
    {
        reco_autocam::validate_model_path(Path::new(model_path))?;
    }

    let progress = crate::helpers::ProgressReporter::new(30);
    let stream = Arc::new(std::sync::OnceLock::<reco_io::egress::StreamMonitor>::new());
    let stream_ready = stream.clone();
    let stream_progress = stream.clone();
    let mut last_stream_status = None;

    // Load and validate the accepted calibration.
    let cal = reco_core::calibration::Calibration::from_file(Path::new(args.calibration))?;
    let (resolved_output_chart, fitted_chart_size) = resolve_output_chart(&args, &cal)?;
    if let (Some(chart), Some((w, h))) = (resolved_output_chart, fitted_chart_size) {
        let name = match chart {
            reco_core::projection::SphericalMap::Panini(_) => "Native Panini",
            reco_core::projection::SphericalMap::Equirectangular(_) => "Native Equirectangular",
            reco_core::projection::SphericalMap::Cylinder(_) => "Native Cylinder",
            reco_core::projection::SphericalMap::Perspective(_) => "Native perspective",
        };
        println!("{name}: {w}x{h}");
        log::info!("{name}: {w}x{h} ({chart:?})");
    }
    if resolved_output_chart.is_some() {
        anyhow::ensure!(
            args.model_path.is_none()
                && args.trajectory_path.is_none()
                && args.tracking_mode != "sweep",
            "fixed panorama output does not support autocam or trajectory pan/zoom"
        );
    }
    let resolved_native = if args.native_size && resolved_output_chart.is_none() {
        let native = cal.fit_map(
            reco_core::projection::FitMapRequest::Perspective,
            args.max_width,
        )?;
        let pose = native
            .perspective_pose()
            .expect("perspective fit yields pose");
        println!(
            "Native panorama: {}x{} (yaw={:.2} deg, pitch={:.2} deg, vfov={:.2} deg)",
            native.width,
            native.height,
            pose.yaw.to_degrees(),
            pose.pitch.to_degrees(),
            pose.fov_degrees,
        );
        log::info!(
            "Native panorama: {}x{} (yaw={:.2} deg, pitch={:.2} deg, vfov={:.2} deg)",
            native.width,
            native.height,
            pose.yaw.to_degrees(),
            pose.pitch.to_degrees(),
            pose.fov_degrees,
        );
        Some(native)
    } else {
        None
    };
    let (out_width, out_height) = resolve_output_dimensions(
        &args,
        resolved_output_chart,
        fitted_chart_size,
        resolved_native,
    )?;
    let metadata_comment = build_export_metadata_comment(
        &args,
        &cal,
        resolved_native,
        resolved_output_chart,
        out_width,
        out_height,
    );
    let source_spec = args.live_input.source_spec(
        args.inputs,
        args.input_layout,
        cal.projection.camera_count(),
    )?;
    let mut protected = crate::path_guard::ProtectedPaths::default();
    for p in [
        Some(args.calibration),
        args.trajectory_path,
        args.panner_config_path,
    ]
    .into_iter()
    .flatten()
    {
        protected.push_literal(p);
    }
    if let Some(model) = args.model_path {
        protected.push_model(model);
    }
    if let reco_io::output::AudioMode::External(ref path) = args.audio_source {
        if let Some(raw) = path.to_str() {
            protected.push_ffmpeg_path(raw);
        } else {
            protected.push_literal(path);
        }
    }
    if let Some(ref comm) = args.commentary {
        if let Some(raw) = comm.source.to_str() {
            protected.push_ffmpeg_path(raw);
        } else {
            protected.push_literal(&comm.source);
        }
    }
    let protected_inputs = protected.files.clone();
    protected.push_source_inputs(args.inputs);
    if let Some(events) = args.events_path {
        protected.push_literal(events);
    }
    for p in [Some(args.output), args.replay_path].into_iter().flatten() {
        protected.push_ffmpeg_path(p);
    }
    if let Some(bench_path) = args.benchmark_json_path {
        validate_benchmark_json_destination(Path::new(bench_path), &protected)?;
    }

    let quality = match args.quality_value {
        Some(qv) => reco_io::output::Quality::Value(qv),
        None => args.quality.parse().map_err(anyhow::Error::msg)?,
    };
    let codec = args
        .codec
        .map(str::parse)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let container = args
        .container
        .map(|c| {
            c.parse::<reco_io::output::Container>()
                .map_err(|e: String| anyhow::anyhow!("{e} (expected mp4, fmp4, mkv, mov, or flv)"))
        })
        .transpose()?;
    let geometry = if let Some(chart) = resolved_output_chart {
        reco_io::OutputGeometry::Chart {
            width: out_width,
            height: out_height,
            chart,
        }
    } else if resolved_native.is_some() {
        reco_io::OutputGeometry::NativePanorama {
            max_width: args.max_width,
        }
    } else {
        reco_io::OutputGeometry::Fixed {
            width: out_width,
            height: out_height,
            fixed_pose: None,
        }
    };

    let tracking_active = args.trajectory_path.is_none()
        && args.model_path.is_some()
        && args.tracking_mode != "sweep";
    let lookahead_secs = if args.lookahead > 0.0 {
        if tracking_active {
            log::info!(
                "Lookahead: {:.1}s buffer enabled (AI tracking active)",
                args.lookahead
            );
            args.lookahead
        } else {
            log::debug!(
                "Lookahead {:.1}s ignored: no tracking (needs --model with field or ball tracking); \
                 a plain stitch needs none",
                args.lookahead
            );
            0.0
        }
    } else {
        0.0
    };

    let replay = args.replay_path.map(|replay_path| {
        let mut cfg = reco_io::ReplayConfig::new(replay_path);
        if let Some((w, h)) = args.replay_scale {
            cfg.scale = Some((w, h));
            println!("Replay recording: {replay_path} (scaled to {w}x{h} per tile)");
        } else {
            println!("Replay recording: {replay_path}");
        }
        cfg
    });
    if args.replay_scale.is_some() && args.replay_path.is_none() {
        log::warn!("--replay-scale specified without --replay; ignoring.");
    }

    let config = reco_io::StitchConfig {
        codec,
        bit_depth: args.bit_depth,
        tone_map: args.tone_map,
        color_grade: args.color_preset.mode(),
        color_match: args.color_match,
        quality,
        container,
        audio: Some(args.audio_source),
        audio_mute: args.audio_mute,
        audio_delay: args.audio_delay,
        audio_cleanup: args.audio_cleanup,
        commentary: args.commentary,
        geometry,
        encoder_name: args.encoder_name,
        encoder_device: args.encoder_device,
        preset: args.preset,
        stream_url: args.stream_url,
        metadata_comment: Some(metadata_comment),
        window: args.window,
        max_frames: args.max_frames,
        sync_offset_us: args.sync_offset_us,
        blend_width: args.blend,
        seam_offset: args.seam_offset,
        show_seam_line: args.show_seam_line,
        force_cpu_decode: args.no_zero_copy,
        cpu_stitch: args.cpu,
        lookahead_secs,
        lookahead_policy: args.lookahead_mode,
        lookahead_memory_bytes: args.lookahead_memory_bytes,
        events_path: args.events_path.map(std::path::PathBuf::from),
        replay,
        protected_inputs,
    };

    #[cfg(not(feature = "autocam"))]
    if args.model_path.is_some() || args.trajectory_path.is_some() || args.tracking_mode == "sweep"
    {
        anyhow::bail!("AI tracking is unavailable in this build");
    }

    let on_session: Option<reco_io::stitch_job::SessionHook> = {
        #[cfg(feature = "autocam")]
        {
            if let Some(traj_path) = args.trajectory_path {
                let traj_path = traj_path.to_owned();
                Some(Box::new(move |session, _source| {
                    match reco_autocam::panners::FilePanner::from_csv(std::path::Path::new(
                        &traj_path,
                    )) {
                        Ok(panner) => {
                            session.set_panner(Box::new(panner));
                            log::info!("Tracking mode: precomputed trajectory from {traj_path}");
                            Ok(())
                        }
                        Err(e) => Err(reco_io::StitchError::Other(format!(
                            "Failed to load trajectory {traj_path}: {e}"
                        ))),
                    }
                }))
            } else if args.tracking_mode == "sweep" {
                Some(Box::new(|session, _source| {
                    let max_fov = session
                        .prepare_coverage()
                        .map_err(|error| reco_io::StitchError::Other(error.to_string()))?;
                    let sweep_fov = (max_fov * 0.8).clamp(1.0, 50.0);
                    let panner = Box::new(
                        reco_autocam::panners::SweepPanner::new(0.8, 10.0).with_fov(sweep_fov),
                    );
                    session.set_panner(panner);
                    log::info!("Tracking mode: sweep (debug, FOV={sweep_fov:.1} deg)");
                    Ok(())
                }))
            } else if let Some(model_path) = args.model_path {
                let model_path = model_path.to_owned();
                let interval = args.detection_interval;
                let panner_cfg: Option<reco_autocam::panners::FieldPannerConfig> = {
                    use reco_autocam::panners::{FieldPannerConfig, PRESET_NAMES};
                    let base = match args.panner_preset {
                        Some(name) => {
                            let c = FieldPannerConfig::from_preset_name(name).ok_or_else(|| {
                                anyhow::anyhow!(
                                    "unknown --panner-preset '{name}' (expected: {})",
                                    PRESET_NAMES.join(", ")
                                )
                            })?;
                            log::info!("FieldPanner preset: {name}");
                            Some(c)
                        }
                        None => None,
                    };
                    match args.panner_config_path {
                        Some(p) => {
                            let contents = std::fs::read_to_string(p)
                                .map_err(|e| anyhow::anyhow!("reading panner config {p}: {e}"))?;
                            let cfg = if let Some(b) = base {
                                let mut v = serde_json::to_value(&b).expect("config serializes");
                                let over: serde_json::Value = serde_json::from_str(&contents)
                                    .map_err(|e| {
                                        anyhow::anyhow!("parsing panner config {p}: {e}")
                                    })?;
                                if let (Some(bm), serde_json::Value::Object(om)) =
                                    (v.as_object_mut(), over)
                                {
                                    bm.extend(om);
                                }
                                serde_json::from_value(v).map_err(|e| {
                                    anyhow::anyhow!("applying panner config {p}: {e}")
                                })?
                            } else {
                                serde_json::from_str(&contents).map_err(|e| {
                                    anyhow::anyhow!("parsing panner config {p}: {e}")
                                })?
                            };
                            log::info!("FieldPanner config loaded from {p}");
                            Some(cfg)
                        }
                        None => base,
                    }
                };
                Some(Box::new(move |session, source| {
                    let info = source.info();
                    let is_10bit = source
                        .gpu_pixel_formats()
                        .contains(&reco_core::render::renderer::GpuPixelFormat::P010);
                    let mut autocam_config = reco_autocam::AutocamConfig::new(&model_path)
                        .with_tracking_mode(tracking_mode)
                        .with_detection_interval(interval)
                        .with_10bit(is_10bit);
                    if tracking_mode == reco_autocam::TrackingMode::Ball {
                        autocam_config.confidence_threshold = Some(0.25);
                    }
                    if let Some(ref cfg) = panner_cfg {
                        autocam_config.field_panner_config = Some(cfg.clone());
                    }
                    match reco_autocam::setup_autocam(
                        session,
                        &autocam_config,
                        info.fps as f32,
                        source.is_gpu_resident(),
                    ) {
                        Ok(true) => match session.detector_info() {
                            Some((name, ep)) => {
                                println!(
                                    "Autocam: tracking enabled (detector={name}, provider={ep})"
                                );
                                if ep.starts_with("CPU") {
                                    log::warn!(
                                        "Autocam: inference running on {ep} (no GPU execution provider active)"
                                    );
                                }
                            }
                            None => println!("Autocam: tracking enabled"),
                        },
                        Ok(false) => {
                            let msg = "Tracking requested but detection cannot run in zero-copy mode. \
                                       Build with --features tensorrt for GPU detection, \
                                       or use host image delivery (--no-zero-copy).";
                            return Err(reco_io::StitchError::Other(msg.into()));
                        }
                        Err(e) => {
                            return Err(reco_io::StitchError::Other(format!(
                                "Autocam setup failed: {e}"
                            )));
                        }
                    }
                    Ok(())
                }))
            } else {
                None
            }
        }
        #[cfg(not(feature = "autocam"))]
        {
            None
        }
    };

    let hooks = reco_io::StitchHooks {
        on_stream_ready: Some(Box::new(move |monitor| {
            let _ = stream_ready.set(monitor);
        })),
        on_progress: Some(Box::new(move |p: &reco_core::session::FrameProgress| {
            if let Some(monitor) = stream_progress.get() {
                let status = monitor.status();
                if last_stream_status.as_ref() != Some(&status) {
                    eprintln!("Stream: {status:?}");
                    last_stream_status = Some(status);
                }
            }
            progress.report_phase_with_elapsed(p.phase, p.frames_completed, p.elapsed);
        })),
        on_session,
        ..Default::default()
    };

    let result = reco_io::run_stitch_job(
        source_spec.into(),
        cal.into(),
        args.output,
        config,
        hooks,
        interrupted,
    );
    if let Some(monitor) = stream.get() {
        eprintln!("Stream: {:?}", monitor.status());
    }
    let result = result?;
    if result.frames_processed > 0
        && result.completion != reco_core::session::RunCompletion::Cancelled
        && !interrupted.load(std::sync::atomic::Ordering::Relaxed)
        && result.replay_finalized
        && let Some(replay_path) = args.replay_path
        && !replay_path.contains("://")
        && reco_io::output::local_ffmpeg_path(Path::new(replay_path)).exists()
    {
        let mut manifest_protected = protected.clone();
        if let Some(bench) = args.benchmark_json_path {
            manifest_protected.push_literal(bench);
        }
        crate::helpers::write_replay_capture_manifest(
            Path::new(replay_path),
            Path::new(args.calibration),
            &manifest_protected,
        );
    }
    report_result(&result, args.output, args.benchmark_json_path, &protected)
}

fn build_export_metadata_comment(
    args: &StitchArgs<'_>,
    cal: &reco_core::calibration::Calibration,
    resolved_native: Option<reco_core::projection::FittedMap>,
    resolved_output_chart: Option<reco_core::projection::SphericalMap>,
    out_width: u32,
    out_height: u32,
) -> String {
    let size_mode = if args.native_size { "native" } else { "fixed" };
    let fixed_pose = resolved_native.and_then(|native| native.perspective_pose());
    let blend_width = if cal.projection.has_seam() {
        args.blend.unwrap_or_else(|| cal.projection.blend_width())
    } else {
        0.0
    };
    let seam_offset = if cal.projection.has_seam() {
        args.seam_offset
            .unwrap_or_else(|| cal.projection.seam_offset())
    } else {
        0.0
    };
    let is_fixed_panorama = resolved_native.is_some() || resolved_output_chart.is_some();
    let autocam_enabled = !is_fixed_panorama
        && args.trajectory_path.is_none()
        && (args.model_path.is_some() || args.tracking_mode == "sweep");
    let tracking_active = !is_fixed_panorama
        && args.trajectory_path.is_none()
        && args.model_path.is_some()
        && args.tracking_mode != "sweep";
    let effective_lookahead = if tracking_active {
        args.lookahead.max(0.0)
    } else {
        0.0
    };

    let effective_projection = match resolved_output_chart {
        Some(reco_core::projection::SphericalMap::Panini(_)) => "panini",
        Some(reco_core::projection::SphericalMap::Equirectangular(_)) => "equirectangular",
        Some(reco_core::projection::SphericalMap::Cylinder(_)) => "cylinder",
        Some(reco_core::projection::SphericalMap::Perspective(_)) | None => args
            .output_projection
            .map_or("perspective", OutputProjection::as_str),
    };

    serde_json::json!({
        "reco_export": {
            "codec": args.codec,
            "quality": args.quality,
            "quality_value": args.quality_value,
            "resolution": format!("{out_width}x{out_height}"),
            "size_mode": size_mode,
            "output_projection": effective_projection,
            "output_chart": resolved_output_chart,
            "fixed_pose": fixed_pose,
            "blend_width": blend_width,
            "seam_offset": seam_offset,
            "color_preset": args.color_preset.as_str(),
            "color_match": args.color_match.as_str(),
            "autocam": {
                "enabled": autocam_enabled,
                "model_path": tracking_active.then_some(args.model_path).flatten(),
                "tracking_mode": autocam_enabled.then_some(args.tracking_mode),
                "detection_interval": args.detection_interval,
                "lookahead_secs": effective_lookahead,
                "panner_preset": tracking_active.then_some(args.panner_preset).flatten(),
                "panner_config_path": tracking_active.then_some(args.panner_config_path).flatten(),
            },
        }
    })
    .to_string()
}

fn rate_fps(frames: u64, elapsed: std::time::Duration) -> f64 {
    let secs = elapsed.as_secs_f64();
    if secs > 0.0 {
        frames as f64 / secs
    } else {
        0.0
    }
}

fn validate_benchmark_json_destination(
    benchmark_path: &Path,
    protected: &crate::path_guard::ProtectedPaths,
) -> anyhow::Result<()> {
    let raw = benchmark_path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("--benchmark-json path is not valid UTF-8"))?;
    anyhow::ensure!(
        !raw.trim().is_empty(),
        "--benchmark-json path must not be empty"
    );
    anyhow::ensure!(
        !raw.contains("://") && !reco_io::output::has_ffmpeg_protocol_prefix(raw),
        "--benchmark-json must be a local file path, not a URL or protocol path: {raw}"
    );
    // Reject existing non-regular files (FIFOs, sockets, devices, directories) via lstat/stat before collision checks.
    if let Ok(m) = std::fs::symlink_metadata(benchmark_path) {
        let non_reg = if m.file_type().is_symlink() {
            std::fs::metadata(benchmark_path).is_ok_and(|t| !t.is_file())
        } else {
            !m.is_file()
        };
        anyhow::ensure!(
            !non_reg,
            "--benchmark-json must refer to a regular file: {raw}"
        );
    }
    reco_io::output::validate_local_destination(benchmark_path).map_err(anyhow::Error::msg)?;
    crate::path_guard::validate_against_protected(benchmark_path, protected, "--benchmark-json")
}

fn write_file_atomic(target: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::{ErrorKind, Write};
    use std::sync::atomic::{AtomicU64, Ordering};
    static NONCE: AtomicU64 = AtomicU64::new(1);

    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("benchmark.json");
    let pid = std::process::id();
    let (tmp, mut file) = loop {
        let cand = parent.join(format!(
            ".{name}.reco-tmp-{pid}-{}",
            NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&cand)
        {
            Ok(f) => break (cand, f),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => anyhow::bail!(
                "failed to create temp benchmark file in {}: {e}",
                parent.display()
            ),
        }
    };
    let res = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    if let Err(e) = res.and_then(|()| std::fs::rename(&tmp, target)) {
        let _ = std::fs::remove_file(&tmp);
        anyhow::bail!("failed to write benchmark file {}: {e}", target.display());
    }
    Ok(())
}

fn format_result_line(result: &reco_io::StitchResult, output: &str) -> String {
    let wall = result
        .elapsed
        .max(result.startup_elapsed + result.run_elapsed + result.finalize_elapsed);
    let wall_fps = rate_fps(result.frames_processed, wall);
    let (setup_s, finalize_s) = (
        result.startup_elapsed.as_secs_f64(),
        result.finalize_elapsed.as_secs_f64(),
    );
    if !result.run_elapsed.is_zero() {
        format!(
            "Done: {} frames in {:.1}s export / {:.1}s wall ({:.1} export / {:.1} wall fps; {:.1}s setup, {:.1}s finalize) -> {}",
            result.frames_processed,
            result.run_elapsed.as_secs_f64(),
            wall.as_secs_f64(),
            rate_fps(result.frames_processed, result.run_elapsed),
            wall_fps,
            setup_s,
            finalize_s,
            output
        )
    } else {
        format!(
            "Done: {} frames in {:.1}s wall ({:.1} fps; {:.1}s setup, {:.1}s finalize) -> {}",
            result.frames_processed,
            wall.as_secs_f64(),
            wall_fps,
            setup_s,
            finalize_s,
            output
        )
    }
}

fn emit_benchmark(
    bench: &reco_io::ExportBenchmarkReport,
    benchmark_json_path: Option<&str>,
    protected: &crate::path_guard::ProtectedPaths,
) -> anyhow::Result<()> {
    println!("\n{}", bench.to_shareable_text());
    if let Some(json_path) = benchmark_json_path {
        let target = Path::new(json_path);
        validate_benchmark_json_destination(target, protected)?;
        let mut json = serde_json::to_string_pretty(bench)?;
        json.push('\n');
        write_file_atomic(target, json.as_bytes())?;
        println!("Benchmark JSON written to {json_path}");
    }
    Ok(())
}

fn report_result(
    result: &reco_io::StitchResult,
    output: &str,
    benchmark_json_path: Option<&str>,
    protected: &crate::path_guard::ProtectedPaths,
) -> anyhow::Result<()> {
    let output = if output.contains("://") {
        "network output"
    } else {
        output
    };
    if result.completion == reco_core::session::RunCompletion::Cancelled {
        if let Some(bench) = &result.benchmark {
            emit_benchmark(bench, benchmark_json_path, protected)?;
        }
        if result.frames_processed == 0 {
            anyhow::bail!("stitch cancelled before first frame; no output written");
        }
        anyhow::bail!(
            "stitch cancelled after {} frames; finalized output: {}",
            result.frames_processed,
            output
        );
    }
    println!("\n{}", format_result_line(result, output));
    if let Some(bench) = &result.benchmark {
        emit_benchmark(bench, benchmark_json_path, protected)?;
    } else if let Some(snap) = &result.telemetry {
        let summary = reco_core::telemetry::SessionSummary {
            snapshot: snap.clone(),
        };
        println!("\n{summary}");
    }
    Ok(())
}

type ResolvedChart = (
    Option<reco_core::projection::SphericalMap>,
    Option<(u32, u32)>,
);

fn resolve_output_chart(
    args: &StitchArgs<'_>,
    cal: &reco_core::calibration::Calibration,
) -> anyhow::Result<ResolvedChart> {
    let mut fitted_chart_size: Option<(u32, u32)> = None;
    let panini_d = args
        .panini_d
        .unwrap_or(reco_core::projection::DEFAULT_PANINI_D);
    let resolved_output_chart: Option<reco_core::projection::SphericalMap> = match args
        .output_projection
    {
        Some(OutputProjection::Perspective) => {
            anyhow::ensure!(
                args.panorama_arc.is_none() && args.panorama_vertical_fov.is_none(),
                "--output-projection perspective cannot be combined with --panorama-arc / --panorama-vertical-fov"
            );
            anyhow::ensure!(
                args.panini_d.is_none(),
                "--panini-d requires a Panini output chart"
            );
            None
        }
        None => {
            if let (Some(arc_deg), Some(vertical_fov_deg)) =
                (args.panorama_arc, args.panorama_vertical_fov)
            {
                let chart =
                    reco_core::projection::Panini::symmetric(panini_d, arc_deg, vertical_fov_deg)
                        .map_err(|e| anyhow::anyhow!("invalid Panini chart: {e}"))?;
                Some(reco_core::projection::SphericalMap::Panini(chart))
            } else {
                anyhow::ensure!(
                    args.panini_d.is_none(),
                    "--panini-d requires a Panini output chart (pass --output-projection panini or --panorama-arc)"
                );
                None
            }
        }
        Some(OutputProjection::Panini) => {
            if args.native_size && args.panorama_arc.is_none() {
                let fit = cal.fit_map(
                    reco_core::projection::FitMapRequest::Panini {
                        d: panini_d,
                        axis_pitch: 0.0,
                    },
                    args.max_width,
                )?;
                fitted_chart_size = Some((fit.width, fit.height));
                Some(fit.map)
            } else {
                let hfov_deg = args.panorama_arc.unwrap_or(150.0);
                let vfov_deg = args.panorama_vertical_fov.unwrap_or(75.0);
                let chart = reco_core::projection::Panini::symmetric(panini_d, hfov_deg, vfov_deg)
                    .map_err(|e| anyhow::anyhow!("invalid Panini chart: {e}"))?;
                Some(reco_core::projection::SphericalMap::Panini(chart))
            }
        }
        Some(OutputProjection::Equirectangular) => {
            anyhow::ensure!(
                args.panini_d.is_none(),
                "--panini-d cannot be combined with --output-projection equirectangular"
            );
            if args.native_size && args.panorama_arc.is_none() {
                let fit = cal.fit_map(
                    reco_core::projection::FitMapRequest::Equirectangular,
                    args.max_width,
                )?;
                fitted_chart_size = Some((fit.width, fit.height));
                Some(fit.map)
            } else {
                let hfov_deg = args.panorama_arc.unwrap_or(180.0);
                let vfov_deg = args.panorama_vertical_fov.unwrap_or(hfov_deg * 0.5);
                let chart = reco_core::projection::Equirectangular {
                    lon_min: -(hfov_deg * 0.5).to_radians(),
                    lon_max: (hfov_deg * 0.5).to_radians(),
                    lat_min: -(vfov_deg * 0.5).to_radians(),
                    lat_max: (vfov_deg * 0.5).to_radians(),
                };
                chart
                    .validate()
                    .map_err(|e| anyhow::anyhow!("invalid Equirectangular chart: {e}"))?;
                Some(reco_core::projection::SphericalMap::Equirectangular(chart))
            }
        }
        Some(OutputProjection::Cylinder) => {
            anyhow::ensure!(
                args.panini_d.is_none(),
                "--panini-d cannot be combined with --output-projection cylinder"
            );
            if args.native_size && args.panorama_arc.is_none() {
                let fit = cal.fit_map(
                    reco_core::projection::FitMapRequest::Cylinder,
                    args.max_width,
                )?;
                fitted_chart_size = Some((fit.width, fit.height));
                Some(fit.map)
            } else {
                let hfov_deg = args.panorama_arc.unwrap_or(180.0);
                let vfov_deg = args.panorama_vertical_fov.unwrap_or(75.0);
                anyhow::ensure!(
                    vfov_deg.is_finite() && vfov_deg > 0.0 && vfov_deg < 180.0,
                    "invalid --panorama-vertical-fov ({vfov_deg}): cylindrical vertical FOV must be finite and strictly between 0 and 180 degrees"
                );
                let chart = reco_core::projection::Cylinder::symmetric_deg(hfov_deg, vfov_deg);
                chart
                    .validate()
                    .map_err(|e| anyhow::anyhow!("invalid Cylinder chart: {e}"))?;
                Some(reco_core::projection::SphericalMap::Cylinder(chart))
            }
        }
    };
    Ok((resolved_output_chart, fitted_chart_size))
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::session::RunCompletion;

    fn sample_result(
        frames: u64,
        setup_ms: u64,
        run_ms: u64,
        fin_ms: u64,
        wall_ms: u64,
    ) -> reco_io::StitchResult {
        use std::time::Duration;
        reco_io::StitchResult {
            completion: RunCompletion::Completed,
            frames_processed: frames,
            elapsed: Duration::from_millis(wall_ms),
            startup_elapsed: Duration::from_millis(setup_ms),
            run_elapsed: Duration::from_millis(run_ms),
            finalize_elapsed: Duration::from_millis(fin_ms),
            first_output_elapsed: Some(Duration::from_millis(12)),
            gpu_name: "software (CPU)".into(),
            encoder_name: "libx264".into(),
            decode_mode: "Host YUV420P".into(),
            telemetry: None,
            export_report: None,
            benchmark: None,
            stream_status: None,
            replay_finalized: false,
        }
    }

    #[test]
    fn partial_export_is_not_reported_as_command_success() {
        let mut res = sample_result(300, 1_500, 3_000, 500, 5_000);
        let empty = crate::path_guard::ProtectedPaths::default();
        assert!(report_result(&res, "output.mp4", None, &empty).is_ok());
        assert_eq!(
            format_result_line(&res, "out.mp4"),
            "Done: 300 frames in 3.0s export / 5.0s wall (100.0 export / 60.0 wall fps; 1.5s setup, 0.5s finalize) -> out.mp4"
        );
        res.completion = RunCompletion::Cancelled;
        let err = report_result(&res, "output.mp4", None, &empty).unwrap_err();
        assert!(
            err.to_string()
                .contains("cancelled after 300 frames; finalized output: output.mp4")
        );
        let mut zero_cancel = sample_result(0, 500, 0, 0, 500);
        zero_cancel.completion = RunCompletion::Cancelled;
        let err = report_result(&zero_cancel, "output.mp4", None, &empty).unwrap_err();
        assert!(
            err.to_string()
                .contains("stitch cancelled before first frame; no output written")
        );
        let zero = format_result_line(&sample_result(0, 0, 0, 0, 0), "out.mp4");
        assert!(zero.contains("0.0 fps") && !zero.contains("inf") && !zero.contains("NaN"));
    }

    fn base_stitch_args<'a>(inputs: &'a [String]) -> StitchArgs<'a> {
        StitchArgs {
            inputs,
            input_layout: None,
            live_input: Default::default(),
            audio_source: reco_io::output::AudioMode::Disabled,
            audio_mute: reco_io::output::AudioMuteControl::default(),
            audio_delay: reco_io::output::AudioDelaySync::Auto,
            audio_cleanup: reco_io::output::AudioCleanupConfig::default(),
            commentary: None,
            calibration: "missing-cal.json",
            output: "missing-out.mp4",
            stream_url: None,
            native_size: false,
            max_width: None,
            width: None,
            height: None,
            blend: None,
            seam_offset: None,
            show_seam_line: false,
            output_projection: None,
            panini_d: None,
            panorama_arc: None,
            panorama_vertical_fov: None,
            window: reco_io::ProcessingWindow::full(),
            max_frames: None,
            encoder_name: None,
            encoder_device: None,
            codec: None,
            bit_depth: reco_io::output::BitDepthPolicy::Auto,
            tone_map: reco_io::output::ToneMapPolicy::Auto,
            color_preset: reco_core::render::color::ColorGradePreset::None,
            color_match: reco_core::render::color::ColorMatchMode::Off,
            quality: "balanced",
            sync_offset_us: None,
            model_path: None,
            detection_interval: 1,
            lookahead: 0.0,
            lookahead_mode: reco_core::session::LookaheadPolicy::Auto,
            lookahead_memory_bytes: None,
            tracking_mode: "field",
            quality_value: None,
            preset: None,
            container: None,
            replay_path: None,
            replay_scale: None,
            no_zero_copy: false,
            cpu: true,
            events_path: None,
            trajectory_path: None,
            panner_config_path: None,
            panner_preset: None,
            benchmark_json_path: None,
        }
    }

    fn stereo_lshape_calibration(
        blend_width: f32,
        seam_offset: f32,
    ) -> reco_core::calibration::Calibration {
        use reco_core::calibration::{Calibration, Framing, Lens};
        use reco_core::projection::CameraRig;

        let lens = Lens::fisheye(
            3840,
            2160,
            1950.0,
            1950.0,
            1920.0,
            1080.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        Calibration::new(
            vec![lens.clone(), lens],
            {
                let mut r = CameraRig::dual_yaw(60.0_f64.to_radians(), blend_width);
                r.cameras[0].seam_bias_rad = f64::from(seam_offset);
                r
            },
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        )
    }

    #[test]
    fn export_metadata_snapshot_captures_native_panorama_and_resolved_seam_values() {
        let inputs = vec!["left.mp4".to_string(), "right.mp4".to_string()];
        let cal = stereo_lshape_calibration(0.08, -0.125);
        let native = cal
            .fit_map(
                reco_core::projection::FitMapRequest::Perspective,
                Some(4200),
            )
            .unwrap();

        let mut args = base_stitch_args(&inputs);
        args.native_size = true;
        args.max_width = Some(4200);
        args.codec = Some("hevc");
        args.quality = "high";
        args.quality_value = Some(82);
        // Default CLI lookahead must still resolve to 0.0 when autocam is disabled.
        args.lookahead = 0.75;

        let raw = build_export_metadata_comment(
            &args,
            &cal,
            Some(native),
            None,
            native.width,
            native.height,
        );
        let json: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON");
        let export = &json["reco_export"];

        assert_eq!(export["codec"], "hevc");
        assert_eq!(export["quality"], "high");
        assert_eq!(export["quality_value"], 82);
        assert_eq!(
            export["resolution"],
            format!("{}x{}", native.width, native.height)
        );
        assert_eq!(export["size_mode"], "native");
        let native_pose = native.perspective_pose().unwrap();
        assert!(
            (export["fixed_pose"]["yaw"].as_f64().unwrap() - f64::from(native_pose.yaw)).abs()
                < 1e-6
        );
        assert!(
            (export["fixed_pose"]["pitch"].as_f64().unwrap() - f64::from(native_pose.pitch)).abs()
                < 1e-6
        );
        assert!(
            (export["fixed_pose"]["fov_degrees"].as_f64().unwrap()
                - f64::from(native_pose.fov_degrees))
            .abs()
                < 1e-6
        );
        assert!((export["blend_width"].as_f64().unwrap() - 0.08).abs() < 1e-6);
        assert!((export["seam_offset"].as_f64().unwrap() - (-0.125)).abs() < 1e-6);
        assert_eq!(export["color_preset"], "none");
        assert_eq!(export["color_match"], "off");
        assert_eq!(export["autocam"]["enabled"], false);
        assert!(export["autocam"]["model_path"].is_null());
        assert!(export["autocam"]["tracking_mode"].is_null());
        assert_eq!(export["autocam"]["lookahead_secs"], 0.0);

        // Explicit CLI overrides for blend and seam_offset take precedence over calibration values.
        args.blend = Some(0.15);
        args.seam_offset = Some(0.2);
        args.color_preset = reco_core::render::color::ColorGradePreset::Dramatic;
        args.color_match = reco_core::render::color::ColorMatchMode::Auto;
        let overridden_raw = build_export_metadata_comment(
            &args,
            &cal,
            Some(native),
            None,
            native.width,
            native.height,
        );
        let overridden: serde_json::Value = serde_json::from_str(&overridden_raw).unwrap();
        assert!((overridden["reco_export"]["blend_width"].as_f64().unwrap() - 0.15).abs() < 1e-6);
        assert!((overridden["reco_export"]["seam_offset"].as_f64().unwrap() - 0.2).abs() < 1e-6);
        assert_eq!(overridden["reco_export"]["color_preset"], "dramatic");
        assert_eq!(overridden["reco_export"]["color_match"], "auto");

        args.color_preset = reco_core::render::color::ColorGradePreset::Auto;
        let auto_raw = build_export_metadata_comment(
            &args,
            &cal,
            Some(native),
            None,
            native.width,
            native.height,
        );
        let auto_doc: serde_json::Value = serde_json::from_str(&auto_raw).unwrap();
        assert_eq!(auto_doc["reco_export"]["color_preset"], "auto");
    }

    #[test]
    fn export_metadata_snapshot_captures_fixed_mode_autocam_and_cylinder_seams() {
        use reco_core::calibration::{Calibration, Framing, Lens};
        use reco_core::projection::Cylinder;

        let inputs = vec!["left.mp4".to_string(), "right.mp4".to_string()];
        let cal = stereo_lshape_calibration(0.05, 0.02);

        let mut args = base_stitch_args(&inputs);
        args.codec = Some("h264");
        args.quality = "balanced";
        args.model_path = Some("models/yolo.onnx");
        args.tracking_mode = "ball";
        args.detection_interval = 3;
        args.lookahead = 1.25;
        args.panner_preset = Some("soccer");
        args.panner_config_path = Some("panner.json");

        let raw = build_export_metadata_comment(&args, &cal, None, None, 1920, 1080);
        let json: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON");
        let export = &json["reco_export"];

        assert_eq!(export["resolution"], "1920x1080");
        assert_eq!(export["size_mode"], "fixed");
        assert!(export["fixed_pose"].is_null());
        assert_eq!(export["autocam"]["enabled"], true);
        assert_eq!(export["autocam"]["model_path"], "models/yolo.onnx");
        assert_eq!(export["autocam"]["tracking_mode"], "ball");
        assert_eq!(export["autocam"]["detection_interval"], 3);
        assert_eq!(export["autocam"]["lookahead_secs"], 1.25);
        assert_eq!(export["autocam"]["panner_preset"], "soccer");
        assert_eq!(export["autocam"]["panner_config_path"], "panner.json");

        // Cylinder projections have no seam; CLI blend/seam overrides are ignored.
        let cylinder = Calibration::new(
            vec![Lens::flat(1920, 1080)],
            Cylinder::default(),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        args.blend = Some(0.2);
        args.seam_offset = Some(0.1);
        let cyl_raw = build_export_metadata_comment(&args, &cylinder, None, None, 1920, 1080);
        let cyl_json: serde_json::Value = serde_json::from_str(&cyl_raw).unwrap();
        assert_eq!(cyl_json["reco_export"]["blend_width"], 0.0);
        assert_eq!(cyl_json["reco_export"]["seam_offset"], 0.0);
    }

    #[test]
    fn native_size_rejects_sweep_and_conflicting_flags_before_opening_files() {
        let inputs = vec!["left.mp4".to_string(), "right.mp4".to_string()];

        // Default fixed size (omitted width/height -> 1920x1080) is valid.
        assert!(validate_size_args(&base_stitch_args(&inputs)).is_ok());

        // --size native with --tracking sweep must fail before touching calibration or inputs.
        let mut sweep = base_stitch_args(&inputs);
        sweep.native_size = true;
        sweep.tracking_mode = "sweep";
        let err = run_stitch(sweep, &Arc::new(AtomicBool::new(false))).unwrap_err();
        assert!(
            err.to_string().contains("--tracking sweep"),
            "expected sweep conflict error before opening calibration, got: {err}"
        );

        // --max-width without --size native must fail.
        let mut orphan_max = base_stitch_args(&inputs);
        orphan_max.max_width = Some(4096);
        assert!(validate_size_args(&orphan_max).is_err());

        // --size native with explicit --width or --height must fail.
        let mut with_w = base_stitch_args(&inputs);
        with_w.native_size = true;
        with_w.width = Some(1920);
        assert!(validate_size_args(&with_w).is_err());

        let mut with_h = base_stitch_args(&inputs);
        with_h.native_size = true;
        with_h.height = Some(1080);
        assert!(validate_size_args(&with_h).is_err());

        // --size native with --max-width 0 must fail.
        let mut zero_max = base_stitch_args(&inputs);
        zero_max.native_size = true;
        zero_max.max_width = Some(0);
        assert!(validate_size_args(&zero_max).is_err());

        // Valid --size native with optional --max-width.
        let mut valid_native = base_stitch_args(&inputs);
        valid_native.native_size = true;
        valid_native.max_width = Some(5760);
        assert!(validate_size_args(&valid_native).is_ok());
    }

    #[test]
    fn output_projection_resolution_and_metadata_match_effective_chart() {
        use reco_core::projection::SphericalMap;

        let inputs = vec!["left.mp4".to_string(), "right.mp4".to_string()];
        let cal = stereo_lshape_calibration(0.05, 0.0);

        // Equirectangular with --panorama-arc > 180 uses exact cropped longitude/latitude bounds.
        let mut equi_wide = base_stitch_args(&inputs);
        equi_wide.output_projection = Some(OutputProjection::Equirectangular);
        equi_wide.panorama_arc = Some(220.0);
        equi_wide.panorama_vertical_fov = Some(100.0);
        assert!(validate_size_args(&equi_wide).is_ok());
        let (chart, size) = resolve_output_chart(&equi_wide, &cal).unwrap();
        assert!(size.is_none());
        match chart {
            Some(m @ SphericalMap::Equirectangular(e)) => {
                assert!((e.lon_max - e.lon_min - 220.0_f64.to_radians()).abs() < 1e-9);
                assert!((m.natural_aspect() - 2.2).abs() < 1e-9);
            }
            other => panic!("expected Equirectangular chart, got {other:?}"),
        }

        // --size native --output-projection panini routes through fit_map with fitted dimensions
        // and records size_mode = "native" in export metadata.
        let mut native_panini = base_stitch_args(&inputs);
        native_panini.native_size = true;
        native_panini.max_width = Some(1600);
        native_panini.output_projection = Some(OutputProjection::Panini);
        assert!(validate_size_args(&native_panini).is_ok());
        let (chart, size) = resolve_output_chart(&native_panini, &cal).unwrap();
        assert!(matches!(chart, Some(SphericalMap::Panini(_))));
        let (w, h) = size.expect("native panini must provide fitted dimensions");
        assert!(w <= 1600 && h > 0);
        let raw_native = build_export_metadata_comment(&native_panini, &cal, None, chart, w, h);
        let json_native: serde_json::Value = serde_json::from_str(&raw_native).unwrap();
        assert_eq!(json_native["reco_export"]["size_mode"], "native");

        // Single --width on a panini chart aligns odd width and derives height from natural_aspect().
        let mut width_only = base_stitch_args(&inputs);
        width_only.output_projection = Some(OutputProjection::Panini);
        width_only.width = Some(2001);
        assert!(validate_size_args(&width_only).is_ok());
        let (chart_w, _) = resolve_output_chart(&width_only, &cal).unwrap();
        let (rw, rh) = resolve_output_dimensions(&width_only, chart_w, None, None).unwrap();
        assert_eq!(rw, 2000);
        assert!(rh > 0 && rh % 2 == 0 && rh != 1080);

        // Tall chart default dimensions fit inside MAX_OUTPUT_DIM x MAX_OUTPUT_DIM.
        let mut tall = base_stitch_args(&inputs);
        tall.output_projection = Some(OutputProjection::Equirectangular);
        tall.panorama_arc = Some(40.0);
        tall.panorama_vertical_fov = Some(160.0);
        assert!(validate_size_args(&tall).is_ok());
        let (chart_t, _) = resolve_output_chart(&tall, &cal).unwrap();
        let (tw, th) = resolve_output_dimensions(&tall, chart_t, None, None).unwrap();
        assert!(tw <= MAX_OUTPUT_DIM && th <= MAX_OUTPUT_DIM && tw >= 64 && th >= 64);

        // --size native --output-projection equirectangular routes through fit_map.
        let mut native_equi = base_stitch_args(&inputs);
        native_equi.native_size = true;
        native_equi.max_width = Some(1600);
        native_equi.output_projection = Some(OutputProjection::Equirectangular);
        assert!(validate_size_args(&native_equi).is_ok());
        let (chart, size) = resolve_output_chart(&native_equi, &cal).unwrap();
        assert!(matches!(chart, Some(SphericalMap::Equirectangular(_))));
        let (w, h) = size.expect("native equirectangular must provide fitted dimensions");
        assert!(w <= 1600 && h > 0);

        // --size native --output-projection cylinder passes validation AND routes through fit_map(Cylinder).
        let mut native_cyl = base_stitch_args(&inputs);
        native_cyl.native_size = true;
        native_cyl.max_width = Some(1600);
        native_cyl.output_projection = Some(OutputProjection::Cylinder);
        assert!(validate_size_args(&native_cyl).is_ok());
        let (chart, size) = resolve_output_chart(&native_cyl, &cal).unwrap();
        assert!(matches!(chart, Some(SphericalMap::Cylinder(_))));
        let (w, h) = size.expect("native cylinder must provide fitted dimensions");
        assert!(w <= 1600 && h > 0);

        // Fixed --output-projection cylinder with explicit arc passes validation cleanly.
        let mut fixed_cyl = base_stitch_args(&inputs);
        fixed_cyl.output_projection = Some(OutputProjection::Cylinder);
        fixed_cyl.panorama_arc = Some(180.0);
        fixed_cyl.panorama_vertical_fov = Some(75.0);
        assert!(validate_size_args(&fixed_cyl).is_ok());
        let (chart, size) = resolve_output_chart(&fixed_cyl, &cal).unwrap();
        assert!(size.is_none());
        assert!(matches!(chart, Some(SphericalMap::Cylinder(_))));

        // Omitted output_projection promoted to Panini via --panorama-arc + --panorama-vertical-fov
        // must record "panini" as output_projection in export metadata.
        let mut promoted = base_stitch_args(&inputs);
        promoted.panorama_arc = Some(150.0);
        promoted.panorama_vertical_fov = Some(70.0);
        assert!(validate_size_args(&promoted).is_ok());
        let (chart, _) = resolve_output_chart(&promoted, &cal).unwrap();
        assert!(matches!(chart, Some(SphericalMap::Panini(_))));
        let raw = build_export_metadata_comment(&promoted, &cal, None, chart, 1920, 1080);
        let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(json["reco_export"]["output_projection"], "panini");
        assert_eq!(json["reco_export"]["size_mode"], "fixed");

        // Explicit --output-projection perspective + --panorama-arc is rejected.
        let mut persp_arc = base_stitch_args(&inputs);
        persp_arc.output_projection = Some(OutputProjection::Perspective);
        persp_arc.panorama_arc = Some(150.0);
        persp_arc.panorama_vertical_fov = Some(70.0);
        assert!(validate_size_args(&persp_arc).is_err());
        assert!(resolve_output_chart(&persp_arc, &cal).is_err());

        // Explicit --panini-d with non-Panini effective chart is rejected.
        let mut d_persp = base_stitch_args(&inputs);
        d_persp.panini_d = Some(1.5);
        assert!(validate_size_args(&d_persp).is_err());
        let mut d_equi = base_stitch_args(&inputs);
        d_equi.output_projection = Some(OutputProjection::Equirectangular);
        d_equi.panini_d = Some(1.5);
        assert!(validate_size_args(&d_equi).is_err());
        assert!(resolve_output_chart(&d_equi, &cal).is_err());
        let mut d_cyl = base_stitch_args(&inputs);
        d_cyl.output_projection = Some(OutputProjection::Cylinder);
        d_cyl.panini_d = Some(1.5);
        assert!(validate_size_args(&d_cyl).is_err());
        assert!(resolve_output_chart(&d_cyl, &cal).is_err());
    }

    struct TestDir(std::path::PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("reco-cli-{label}-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create test temp dir");
            Self(path)
        }

        fn join(&self, name: &str) -> std::path::PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_synthetic_video(path: &Path, width: u32, height: u32, frames: usize, luma: u8) {
        use reco_io::ffmpeg::encoder::{EncoderConfig, VideoEncoder};
        use reco_io::output::Codec;

        let config = EncoderConfig {
            software_only: true,
            codec: Some(Codec::H264),
            ..Default::default()
        };
        let mut enc =
            VideoEncoder::new(path, width, height, (30, 1).into(), &config).expect("open encoder");
        let rgba = vec![luma; (width * height * 4) as usize];
        for _ in 0..frames {
            enc.write_frame(&rgba, None).expect("write frame");
        }
        enc.finish().expect("finish encoder");
    }

    fn small_stereo_calibration() -> reco_core::calibration::Calibration {
        use reco_core::calibration::{Calibration, Framing, Lens};
        use reco_core::projection::CameraRig;

        let lens = Lens::fisheye(128, 96, 64.0, 64.0, 64.0, 48.0, [-0.02, 0.004, 0.0, 0.0]);
        Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        )
    }

    fn run_parsed_stitch_cli(argv: &[&str]) -> anyhow::Result<()> {
        use clap::Parser;
        let parsed = crate::Cli::try_parse_from(argv)?;
        let crate::Commands::Stitch {
            inputs,
            input_layout,
            live_input,
            audio_source,
            audio_cleanup,
            audio_highpass,
            audio_level,
            commentary,
            commentary_gain_db,
            commentary_ducking_db,
            commentary_delay_ms,
            mute_local,
            mute_live,
            audio_delay_ms,
            calibration,
            output,
            stream_url,
            size,
            max_width,
            width,
            height,
            start_time,
            end_time,
            max_frames,
            encoder,
            encoder_device,
            codec,
            bit_depth,
            tone_map,
            color_preset,
            color_match,
            quality,
            blend,
            seam_offset,
            show_seam_line,
            output_projection,
            panini_d,
            panorama_arc,
            panorama_vertical_fov,
            sync_offset_us,
            model,
            detection_interval,
            lookahead,
            lookahead_mode,
            lookahead_memory_bytes,
            tracking,
            quality_value,
            preset,
            container,
            replay,
            replay_scale,
            no_zero_copy,
            cpu,
            events,
            trajectory,
            panner_config,
            panner_preset,
            benchmark_json,
        } = parsed.command
        else {
            panic!("expected Stitch subcommand");
        };
        let window = reco_io::ProcessingWindow::from_bounds(start_time, end_time)?;
        let commentary = input::resolve_commentary(
            commentary,
            commentary_gain_db,
            commentary_ducking_db,
            commentary_delay_ms,
        )
        .map_err(anyhow::Error::msg)?;
        run_stitch(
            StitchArgs {
                inputs: &inputs,
                input_layout,
                live_input,
                audio_source,
                audio_mute: reco_io::output::AudioMuteControl::new(mute_local, mute_live),
                audio_delay: audio_delay_ms,
                audio_cleanup: input::resolve_audio_cleanup(
                    audio_cleanup,
                    audio_highpass,
                    audio_level,
                ),
                commentary,
                calibration: &calibration,
                output: &output,
                stream_url,
                native_size: matches!(size, Some(crate::OutputSize::Native)),
                max_width,
                width,
                height,
                blend,
                seam_offset,
                show_seam_line,
                output_projection,
                panini_d,
                panorama_arc,
                panorama_vertical_fov,
                window,
                max_frames,
                encoder_name: encoder,
                encoder_device,
                codec: codec.as_deref(),
                bit_depth,
                tone_map,
                color_preset,
                color_match,
                quality: &quality,
                sync_offset_us,
                model_path: model.as_deref(),
                detection_interval,
                lookahead,
                lookahead_mode,
                lookahead_memory_bytes,
                tracking_mode: &tracking,
                quality_value,
                preset,
                container: container.as_deref(),
                replay_path: replay.as_deref(),
                replay_scale,
                no_zero_copy,
                cpu,
                events_path: events.as_deref(),
                trajectory_path: trajectory.as_deref(),
                panner_config_path: panner_config.as_deref(),
                panner_preset: panner_preset.as_deref(),
                benchmark_json_path: benchmark_json.as_deref(),
            },
            &Arc::new(AtomicBool::new(false)),
        )
    }

    #[test]
    fn cli_cylinder_output_native_and_explicit_arc_run_end_to_end() {
        let dir = TestDir::new("cyl-out");
        let left = dir.join("left.mp4");
        let right = dir.join("right.mp4");
        let cal_path = dir.join("cal.json");
        let out_native = dir.join("out_native.mp4");
        let out_arc = dir.join("out_arc.mp4");

        write_synthetic_video(&left, 128, 96, 3, 180);
        write_synthetic_video(&right, 128, 96, 3, 200);
        small_stereo_calibration().to_file(&cal_path).unwrap();

        let left_s = left.to_str().unwrap();
        let right_s = right.to_str().unwrap();
        let cal_s = cal_path.to_str().unwrap();
        let out_native_s = out_native.to_str().unwrap();
        let out_arc_s = out_arc.to_str().unwrap();

        // 1. --output-projection cylinder --size native
        run_parsed_stitch_cli(&[
            "reco",
            "stitch",
            left_s,
            right_s,
            "-c",
            cal_s,
            "-o",
            out_native_s,
            "--output-projection",
            "cylinder",
            "--size",
            "native",
            "--cpu",
            "--audio-source",
            "none",
        ])
        .expect("--output-projection cylinder --size native must succeed");
        let dec = reco_io::ffmpeg::decoder::VideoDecoder::open_software(&out_native).unwrap();
        assert!(dec.width() > 0 && dec.height() > 0);

        // 2. --output-projection cylinder --panorama-arc 180 --panorama-vertical-fov 75
        run_parsed_stitch_cli(&[
            "reco",
            "stitch",
            left_s,
            right_s,
            "-c",
            cal_s,
            "-o",
            out_arc_s,
            "--output-projection",
            "cylinder",
            "--panorama-arc",
            "180",
            "--panorama-vertical-fov",
            "75",
            "--width",
            "256",
            "--height",
            "128",
            "--cpu",
            "--audio-source",
            "none",
        ])
        .expect("--output-projection cylinder --panorama-arc 180 --panorama-vertical-fov 75 must succeed");
        let dec = reco_io::ffmpeg::decoder::VideoDecoder::open_software(&out_arc).unwrap();
        assert_eq!((dec.width(), dec.height()), (256, 128));
    }

    #[test]
    fn cli_stacked_input_layout_and_replay_roundtrip_run_end_to_end() {
        let dir = TestDir::new("stacked-cli");
        let left = dir.join("left.mp4");
        let right = dir.join("right.mp4");
        let cal_path = dir.join("cal.json");
        let first_out = dir.join("first.mp4");
        let replay_path = dir.join("replay.mkv");
        let replayed_out = dir.join("replayed.mp4");
        let hstack_in = dir.join("hstack.mp4");
        let hstack_out = dir.join("hstack_out.mp4");

        write_synthetic_video(&left, 128, 96, 3, 170);
        write_synthetic_video(&right, 128, 96, 3, 210);
        small_stereo_calibration().to_file(&cal_path).unwrap();

        let left_s = left.to_str().unwrap();
        let right_s = right.to_str().unwrap();
        let cal_s = cal_path.to_str().unwrap();
        let first_out_s = first_out.to_str().unwrap();
        let replay_s = replay_path.to_str().unwrap();
        let replayed_out_s = replayed_out.to_str().unwrap();

        // Step 1: Record a stacked replay file alongside a normal stereo stitch.
        run_parsed_stitch_cli(&[
            "reco",
            "stitch",
            left_s,
            right_s,
            "-c",
            cal_s,
            "-o",
            first_out_s,
            "--replay",
            replay_s,
            "--width",
            "160",
            "--height",
            "96",
            "--cpu",
            "--audio-source",
            "none",
        ])
        .expect("stereo stitch with --replay must succeed");
        assert!(replay_path.exists());

        // Step 2: Re-ingest that stacked replay file via CLI `--input-layout vstack`
        // (leaving default --audio-source 0 active to verify silent/no-audio packed files work).
        run_parsed_stitch_cli(&[
            "reco",
            "stitch",
            replay_s,
            "-c",
            cal_s,
            "-o",
            replayed_out_s,
            "--input-layout",
            "vstack",
            "--width",
            "160",
            "--height",
            "96",
            "--cpu",
        ])
        .expect("stacked replay ingestion via --input-layout vstack must succeed");
        let dec = reco_io::ffmpeg::decoder::VideoDecoder::open_software(&replayed_out).unwrap();
        assert_eq!((dec.width(), dec.height()), (160, 96));

        // Step 3: Side-by-side 2-camera packed file via `--input-layout hstack`.
        write_synthetic_video(&hstack_in, 256, 96, 3, 190);
        run_parsed_stitch_cli(&[
            "reco",
            "stitch",
            hstack_in.to_str().unwrap(),
            "-c",
            cal_s,
            "-o",
            hstack_out.to_str().unwrap(),
            "--input-layout",
            "hstack",
            "--width",
            "160",
            "--height",
            "96",
            "--cpu",
            "--audio-source",
            "none",
        ])
        .expect("side-by-side packed ingestion via --input-layout hstack must succeed");
        let dec = reco_io::ffmpeg::decoder::VideoDecoder::open_software(&hstack_out).unwrap();
        assert_eq!((dec.width(), dec.height()), (160, 96));
    }

    #[test]
    fn cylindrical_vertical_fov_rejects_out_of_range_and_non_finite_values() {
        let inputs = vec!["left.mp4".to_string(), "right.mp4".to_string()];
        let cal = small_stereo_calibration();

        for bad_vfov in [
            0.0,
            -10.0,
            180.0,
            435.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let mut args = base_stitch_args(&inputs);
            args.output_projection = Some(OutputProjection::Cylinder);
            args.panorama_arc = Some(180.0);
            args.panorama_vertical_fov = Some(bad_vfov);
            let err = resolve_output_chart(&args, &cal)
                .err()
                .unwrap_or_else(|| panic!("cylindrical vfov={bad_vfov} must be rejected"));
            assert!(
                err.to_string().contains("--panorama-vertical-fov"),
                "unexpected error for vfov={bad_vfov}: {err}"
            );
        }

        // Valid values in (0, 180) must still succeed.
        for good_vfov in [1.0, 75.0, 179.0] {
            let mut args = base_stitch_args(&inputs);
            args.output_projection = Some(OutputProjection::Cylinder);
            args.panorama_arc = Some(180.0);
            args.panorama_vertical_fov = Some(good_vfov);
            let (chart, _) = resolve_output_chart(&args, &cal)
                .unwrap_or_else(|e| panic!("cylindrical vfov={good_vfov} should succeed: {e}"));
            assert!(matches!(
                chart,
                Some(reco_core::projection::SphericalMap::Cylinder(_))
            ));
        }
    }

    #[test]
    fn cli_stacked_start_time_exports_exact_inter_gop_frame() {
        use reco_core::source::Yuv420pFrame;
        use reco_io::output::{Container, Quality, QualityPreset};
        use reco_io::stacked_video::{
            GridLayout,
            encoder::{StackedEncoder, StackedEncoderConfig},
        };

        let dir = TestDir::new("stacked-start-time");
        let stacked_path = dir.join("gop30_10fps.mp4");
        let cal_path = dir.join("cal.json");
        let out_path = dir.join("frame17.mp4");

        // 40 frames @ 10 fps with GOP 30; each frame `i` has distinct luma `32 + 4 * i`.
        let layout = GridLayout::vstack(128, 96, 2).unwrap();
        let mut cfg = StackedEncoderConfig::default();
        cfg.inner.encoder_name = Some("libx264".into());
        cfg.inner.container = Container::Mp4;
        cfg.inner.quality = Quality::Preset(QualityPreset::Fast);
        cfg.inner.gop_size = Some(30);
        cfg.fps = Some((10, 1));
        let mut enc = StackedEncoder::new(layout, &stacked_path, cfg).unwrap();
        for i in 0..40usize {
            let y_val = (32 + 4 * i) as u8;
            let tile = Yuv420pFrame {
                y: vec![y_val; 128 * 96],
                u: vec![128; 64 * 48],
                v: vec![128; 64 * 48],
                width: 128,
                height: 96,
                timestamp_us: (i as i64) * 100_000,
            };
            enc.push_all(&[&tile, &tile]).unwrap();
        }
        enc.finish().unwrap();
        drop(enc);

        small_stereo_calibration().to_file(&cal_path).unwrap();

        // --start-time 1.7 @ 10 fps -> exact frame 17 (expected luma ~100, NOT frame 0 ~32).
        run_parsed_stitch_cli(&[
            "reco",
            "stitch",
            stacked_path.to_str().unwrap(),
            "-c",
            cal_path.to_str().unwrap(),
            "-o",
            out_path.to_str().unwrap(),
            "--input-layout",
            "vstack",
            "--start-time",
            "1.7",
            "--max-frames",
            "1",
            "--width",
            "160",
            "--height",
            "96",
            "--cpu",
            "--audio-source",
            "none",
        ])
        .expect("--input-layout vstack --start-time 1.7 must succeed");

        let mut dec = reco_io::ffmpeg::decoder::VideoDecoder::open_software(&out_path).unwrap();
        let frame = dec.next_frame().unwrap().expect("exported frame 17");
        let y_mean = frame.y.iter().map(|&b| f64::from(b)).sum::<f64>() / frame.y.len() as f64;
        assert!(
            (y_mean - 100.0).abs() <= 6.0,
            "--start-time 1.7 on 10fps GOP-30 stacked video exported wrong frame (y_mean={y_mean:.1}, expected ~100 for frame 17, not ~32 for frame 0)"
        );
    }

    #[test]
    fn benchmark_json_guards_collisions_clocks_and_cancelled_write() {
        let dir = TestDir::new("bench-json");
        let (left, cal, model, out, safe, sub, hard, ncnn) = (
            dir.join("l.mp4"),
            dir.join("c.json"),
            dir.join("m.onnx"),
            dir.join("o.mp4"),
            dir.join("b.json"),
            dir.join("sub"),
            dir.join("hc.json"),
            dir.join("ncnn"),
        );
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&ncnn).unwrap();
        for p in [&left, &cal, &model] {
            std::fs::write(p, b"s").unwrap();
        }
        std::fs::hard_link(&cal, &hard).unwrap();
        let labels = model.with_extension("labels");
        let mut prot = crate::path_guard::ProtectedPaths::default();
        prot.push_source_inputs(&[format!("file:{}", left.display())]);
        prot.push_literal(&cal);
        prot.push_model(&model);
        prot.push_model(&ncnn);
        prot.push_ffmpeg_path(out.to_str().unwrap());
        for bad in [
            left.as_path(),
            cal.as_path(),
            hard.as_path(),
            model.as_path(),
            labels.as_path(),
            ncnn.join("x.bin").as_path(),
            out.as_path(),
            sub.as_path(),
            Path::new("https://example.com/b.json"),
            Path::new("file:b.json"),
        ] {
            assert!(
                validate_benchmark_json_destination(bad, &prot).is_err(),
                "{}",
                bad.display()
            );
        }
        #[cfg(unix)]
        {
            let (sym, dang, fifo) = (
                dir.join("sym.json"),
                dir.join("dang.json"),
                dir.join("b.fifo"),
            );
            std::os::unix::fs::symlink(&left, &sym).unwrap();
            std::os::unix::fs::symlink(dir.join("missing.json"), &dang).unwrap();
            for p in [&fifo, &labels] {
                assert!(
                    std::process::Command::new("mkfifo")
                        .arg(p)
                        .status()
                        .unwrap()
                        .success()
                );
            }
            assert!(
                [&sym, &dang, &fifo]
                    .iter()
                    .all(|p| validate_benchmark_json_destination(p, &prot).is_err())
            );
        }
        validate_benchmark_json_destination(&safe, &prot).unwrap();
        write_file_atomic(&safe, b"{\"schema_version\":1}\n").unwrap();
        assert_eq!(
            std::fs::read_to_string(&safe).unwrap(),
            "{\"schema_version\":1}\n"
        );
        let entries = std::fs::read_dir(&dir.0).unwrap().filter_map(Result::ok);
        assert!(
            entries
                .into_iter()
                .all(|e| !e.file_name().to_string_lossy().contains(".reco-tmp-"))
        );

        // End-to-end CLI: reject collision without touching input, write valid JSON on success & cancel.
        let (cl, cr, cc, co) = (
            dir.join("cl.mp4"),
            dir.join("cr.mp4"),
            dir.join("cc.json"),
            dir.join("co.mp4"),
        );
        write_synthetic_video(&cl, 128, 96, 2, 160);
        write_synthetic_video(&cr, 128, 96, 2, 180);
        small_stereo_calibration().to_file(&cc).unwrap();
        let orig = std::fs::read(&cl).unwrap();
        let inputs = vec![cl.to_str().unwrap().into(), cr.to_str().unwrap().into()];
        let run_with = |bench: &Path, cancel: bool| {
            let mut a = base_stitch_args(&inputs);
            a.calibration = cc.to_str().unwrap();
            a.output = co.to_str().unwrap();
            (a.width, a.height, a.cpu) = (Some(160), Some(96), true);
            a.benchmark_json_path = Some(bench.to_str().unwrap());
            run_stitch(a, &Arc::new(AtomicBool::new(cancel)))
        };
        let err = run_with(&cl, false).unwrap_err();
        assert!(
            err.to_string().contains("--benchmark-json") && std::fs::read(&cl).unwrap() == orig
        );

        let (ok_json, cancel_json) = (dir.join("ok.json"), dir.join("cancel.json"));
        run_with(&ok_json, false).unwrap();
        let body = std::fs::read_to_string(&ok_json).unwrap();
        assert!(body.contains("\"schema_version\"") && !body.contains("cl.mp4"));
        let existing_out = std::fs::read(&co).unwrap();
        let err = run_with(&cancel_json, true).unwrap_err();
        assert!(
            err.to_string()
                .contains("stitch cancelled before first frame; no output written"),
            "{err}"
        );
        let cancel_body = std::fs::read_to_string(&cancel_json).unwrap();
        assert!(cancel_body.contains("\"schema_version\""));
        assert!(cancel_body.contains("\"completion\": \"cancelled\""));
        assert_eq!(
            std::fs::read(&co).unwrap(),
            existing_out,
            "pre-first-frame cancel must restore pre-existing output"
        );
    }

    #[test]
    fn replay_manifest_not_emitted_on_cancelled_stitch_or_failed_replay_finalization() {
        let dir = TestDir::new("replay-manifest-guard");
        let (cl, cr, cc) = (dir.join("l.mp4"), dir.join("r.mp4"), dir.join("cal.json"));
        write_synthetic_video(&cl, 128, 96, 12, 160);
        write_synthetic_video(&cr, 128, 96, 12, 180);
        small_stereo_calibration().to_file(&cc).unwrap();
        let inputs = vec![cl.to_str().unwrap().into(), cr.to_str().unwrap().into()];

        // 1. Clean stitch with replay emits the sidecar `*.reco-project.json` manifest.
        let ok_out = dir.join("ok_out.mp4");
        let ok_replay = dir.join("ok_replay.mkv");
        let ok_manifest = reco_io::project::capture_package_manifest_path(&ok_replay);
        let mut ok_args = base_stitch_args(&inputs);
        ok_args.calibration = cc.to_str().unwrap();
        ok_args.output = ok_out.to_str().unwrap();
        ok_args.replay_path = Some(ok_replay.to_str().unwrap());
        ok_args.max_frames = Some(3);
        (ok_args.width, ok_args.height, ok_args.cpu) = (Some(160), Some(96), true);
        run_stitch(ok_args, &Arc::new(AtomicBool::new(false))).unwrap();
        assert!(ok_replay.exists());
        assert!(
            ok_manifest.exists(),
            "clean stitch with finalized replay must emit sidecar manifest"
        );

        // 2. Stitch cancelled mid-run (`interrupted` set after frames are rendered) must NOT
        //    emit a replay manifest even though the partial replay file exists on disk.
        let cancel_out = dir.join("cancel_out.mp4");
        let cancel_replay = dir.join("cancel_replay.mkv");
        let cancel_manifest = reco_io::project::capture_package_manifest_path(&cancel_replay);
        let flag = Arc::new(AtomicBool::new(false));
        let trigger = flag.clone();
        let mut cfg = reco_io::StitchConfig {
            cpu_stitch: true,
            geometry: reco_io::OutputGeometry::Fixed {
                width: 160,
                height: 96,
                fixed_pose: None,
            },
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            audio: Some(reco_io::output::AudioMode::Disabled),
            replay: Some(reco_io::ReplayConfig::new(&cancel_replay)),
            ..Default::default()
        };
        let cancel_res = reco_io::run_stitch_job(
            reco_io::SourceSpec::stereo_files(cl.as_path(), cr.as_path()).into(),
            cc.as_path().into(),
            &cancel_out,
            cfg.clone(),
            reco_io::StitchHooks {
                on_progress: Some(Box::new(move |p| {
                    if p.frames_completed >= 2 {
                        trigger.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                })),
                ..Default::default()
            },
            &flag,
        )
        .unwrap();
        assert_eq!(
            cancel_res.completion,
            reco_core::session::RunCompletion::Cancelled
        );
        assert!(cancel_res.frames_processed > 0);
        assert!(cancel_replay.exists());
        assert!(!cancel_manifest.exists());

        // Also test `run_stitch` directly with a pre-set cancel flag.
        let pre_cancel_out = dir.join("pre_cancel_out.mp4");
        let pre_cancel_replay = dir.join("pre_cancel_replay.mkv");
        let pre_cancel_manifest =
            reco_io::project::capture_package_manifest_path(&pre_cancel_replay);
        let mut cancel_args = base_stitch_args(&inputs);
        cancel_args.calibration = cc.to_str().unwrap();
        cancel_args.output = pre_cancel_out.to_str().unwrap();
        cancel_args.replay_path = Some(pre_cancel_replay.to_str().unwrap());
        (cancel_args.width, cancel_args.height, cancel_args.cpu) = (Some(160), Some(96), true);
        let _ = run_stitch(cancel_args, &Arc::new(AtomicBool::new(true)));
        assert!(!pre_cancel_manifest.exists());

        // 3. When primary encoding succeeds but replay write/finalization fails (e.g. disk full
        //    via `/dev/full`), `StitchResult::replay_finalized` must be false and `run_stitch`
        //    must NOT emit a sidecar manifest advertising the failed replay file.
        #[cfg(target_os = "linux")]
        if Path::new("/dev/full").exists() {
            let full_replay = dir.join("full_replay.mkv");
            std::os::unix::fs::symlink("/dev/full", &full_replay).unwrap();
            let full_manifest = reco_io::project::capture_package_manifest_path(&full_replay);
            let full_out = dir.join("full_out.mp4");

            cfg.max_frames = Some(4);
            cfg.replay = Some(reco_io::ReplayConfig::new(&full_replay));
            let res = reco_io::run_stitch_job(
                reco_io::SourceSpec::stereo_files(cl.as_path(), cr.as_path()).into(),
                cc.as_path().into(),
                &full_out,
                cfg,
                reco_io::StitchHooks::default(),
                &Arc::new(AtomicBool::new(false)),
            )
            .unwrap();
            assert_eq!(res.frames_processed, 4);
            assert!(
                !res.replay_finalized,
                "failed replay finalization must report replay_finalized = false"
            );

            let full_cli_out = dir.join("full_cli_out.mp4");
            let mut full_args = base_stitch_args(&inputs);
            full_args.calibration = cc.to_str().unwrap();
            full_args.output = full_cli_out.to_str().unwrap();
            full_args.replay_path = Some(full_replay.to_str().unwrap());
            full_args.max_frames = Some(4);
            (full_args.width, full_args.height, full_args.cpu) = (Some(160), Some(96), true);
            run_stitch(full_args, &Arc::new(AtomicBool::new(false))).unwrap();
            assert!(
                !full_manifest.exists(),
                "failed replay finalization must not emit a sidecar capture manifest"
            );
        }
    }

    #[test]
    fn benchmark_json_and_stitch_protect_file_uri_audio_and_reject_concat() {
        let dir = TestDir::new("audio-file-uri-guard");
        let (cl, cr, cc) = (dir.join("l.mp4"), dir.join("r.mp4"), dir.join("cal.json"));
        write_synthetic_video(&cl, 128, 96, 6, 160);
        write_synthetic_video(&cr, 128, 96, 6, 180);
        small_stereo_calibration().to_file(&cc).unwrap();
        let mic = dir.join("mic.wav");
        std::fs::write(&mic, b"precious-mic-audio").unwrap();
        let mic_uri = format!("file://{}", mic.display());
        let out = dir.join("out.mp4");
        let inputs = vec![cl.to_str().unwrap().into(), cr.to_str().unwrap().into()];

        // 1. `--commentary file:///.../mic.wav` and 9+ nested `file:` prefixes vs `--benchmark-json` must fail without overwriting `mic.wav`.
        let deep_file_uri = format!("{}{}", "file:".repeat(9), mic.display());
        for uri in [&mic_uri, &deep_file_uri] {
            let mut args = base_stitch_args(&inputs);
            args.calibration = cc.to_str().unwrap();
            args.output = out.to_str().unwrap();
            args.commentary = Some(reco_io::output::CommentaryConfig::new(uri));
            args.benchmark_json_path = Some(mic.to_str().unwrap());
            (args.width, args.height, args.cpu) = (Some(160), Some(96), true);
            let err = run_stitch(args, &Arc::new(AtomicBool::new(false))).unwrap_err();
            assert!(
                err.to_string().contains("distinct") || err.to_string().contains("collide"),
                "expected collision error for commentary '{uri}' vs --benchmark-json, got: {err}"
            );
            assert_eq!(std::fs::read(&mic).unwrap(), b"precious-mic-audio");
        }

        // 2. `--audio-source external:file:///.../mic.wav --benchmark-json .../mic.wav` must fail without overwriting.
        let mut args = base_stitch_args(&inputs);
        args.calibration = cc.to_str().unwrap();
        args.output = out.to_str().unwrap();
        args.audio_source =
            reco_io::output::AudioMode::External(std::path::PathBuf::from(&mic_uri));
        args.benchmark_json_path = Some(mic.to_str().unwrap());
        (args.width, args.height, args.cpu) = (Some(160), Some(96), true);
        let err = run_stitch(args, &Arc::new(AtomicBool::new(false))).unwrap_err();
        assert!(
            err.to_string().contains("distinct") || err.to_string().contains("collide"),
            "expected collision error for external audio file:// URI vs --benchmark-json, got: {err}"
        );
        assert_eq!(std::fs::read(&mic).unwrap(), b"precious-mic-audio");

        // 3. Compound `concat:` audio input is rejected cleanly without touching `mic.wav`.
        let mut args = base_stitch_args(&inputs);
        args.calibration = cc.to_str().unwrap();
        args.output = out.to_str().unwrap();
        args.audio_source = reco_io::output::AudioMode::External(std::path::PathBuf::from(
            format!("concat:{}", mic.display()),
        ));
        (args.width, args.height, args.cpu) = (Some(160), Some(96), true);
        let err = run_stitch(args, &Arc::new(AtomicBool::new(false))).unwrap_err();
        assert!(
            err.to_string().contains("protocol"),
            "expected protocol rejection for concat: audio source, got: {err}"
        );
        assert_eq!(std::fs::read(&mic).unwrap(), b"precious-mic-audio");
    }
}
