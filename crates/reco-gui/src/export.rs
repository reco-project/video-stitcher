//! Export worker thread.
//!
//! Runs [`reco_io::run_stitch_job`] on a background thread,
//! pumping progress back to the Slint UI via `invoke_from_event_loop`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use reco_core::calibration::Calibration;

use crate::RecoApp;
use reco_io::egress::{StreamMonitor, StreamStatus};

/// Choose the initial dialog codec. Publishing uses H.264. HDR file export
/// selects HEVC when offered, and other file exports use the saved preference.
pub(crate) fn initial_codec(
    streaming: bool,
    hdr: bool,
    hevc_available: bool,
    user_default: &str,
) -> &str {
    if streaming {
        "h264"
    } else if hdr && hevc_available {
        "hevc"
    } else {
        user_default
    }
}

/// Settings snapshotted on the UI thread for one processed-output job.
pub struct ExportRequest {
    pub source: reco_io::SourceSpec,
    pub calibration: Calibration,
    pub calibration_path: Option<PathBuf>,
    pub output: PathBuf,
    pub stream_url: Option<String>,
    pub audio: reco_io::output::AudioMode,
    pub audio_cleanup: reco_io::output::AudioCleanupConfig,
    pub audio_mute: reco_io::output::AudioMuteControl,
    pub commentary: Option<reco_io::output::CommentaryConfig>,
    pub replay_enabled: bool,
    pub events_path: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub fixed_pose: Option<reco_core::geometry::RenderPose>,
    pub codec: String,
    pub quality: String,
    pub window: reco_io::ProcessingWindow,
    pub autocam: AutocamUiConfig,
}

/// Observes optional publishing independently of the output worker's progress.
#[derive(Default)]
pub struct StreamState {
    monitor: Arc<OnceLock<StreamMonitor>>,
    last: Option<StreamStatus>,
    active: bool,
}

impl StreamState {
    /// Create a stream state, marking it active only when live publishing is enabled.
    pub fn new(active: bool) -> Self {
        Self {
            active,
            ..Self::default()
        }
    }

    /// Whether an export stream is actively publishing and needs status updates.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Share the job's eventual monitor without creating another transport worker.
    pub fn monitor(&self) -> Arc<OnceLock<StreamMonitor>> {
        self.monitor.clone()
    }

    /// Refresh only changed transport state, including idle and terminal failures.
    pub fn update(&mut self, app: &RecoApp) {
        let Some(monitor) = self.monitor.get() else {
            return;
        };
        let status = monitor.status();
        if self.last.as_ref() == Some(&status) {
            return;
        }
        let (text, failed) = stream_status(&status);
        app.set_export_stream_status(text.into());
        app.set_export_stream_failed(failed);
        self.last = Some(status);
    }

    /// Finalize visible status even when the job failed before creating an encoder.
    pub fn finish(&mut self, app: &RecoApp) {
        self.update(app);
        self.active = false;
        if self.monitor.get().is_none() && !app.get_export_stream_status().is_empty() {
            app.set_export_stream_status("Stream: not started".into());
            app.set_export_stream_failed(false);
        }
    }
}

fn stream_status(status: &StreamStatus) -> (String, bool) {
    match status {
        StreamStatus::Connecting => ("Stream: connecting…".into(), false),
        StreamStatus::Live => (
            "Stream: live (check playback on your service)".into(),
            false,
        ),
        StreamStatus::Degraded { dropped_packets } => (
            format!("Stream: degraded ({dropped_packets} packets dropped)"),
            false,
        ),
        StreamStatus::Reconnecting { attempt, .. } => {
            (format!("Stream: reconnecting (attempt {attempt})…"), false)
        }
        StreamStatus::Finished => ("Stream: finished".into(), false),
        StreamStatus::Cancelled => ("Stream: stopped".into(), false),
        StreamStatus::Failed(error) => (format!("Stream failed: {error}"), true),
    }
}

/// Validate optional publishing before opening resources, without exposing its URL in errors.
pub fn validate_stream(url: Option<&str>, codec: &str) -> Result<(), String> {
    if let Some(url) = url {
        if !(url.starts_with("rtmp://") || url.starts_with("rtmps://"))
            || url
                .split_once("://")
                .is_none_or(|(_, rest)| rest.is_empty())
            || url
                .bytes()
                .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
        {
            return Err("Enter a complete RTMP or RTMPS publishing URL.".into());
        }
        if codec != "h264" {
            return Err("Recording and streaming share one encode; select H.264 to stream.".into());
        }
    }
    Ok(())
}

/// Result published by the export thread.
#[derive(Debug)]
pub enum ExportOutcome {
    /// Finished successfully — retains the finalized [`reco_io::StitchResult`]
    /// (including `ExportReport` and privacy-safe `ExportBenchmarkReport`) alongside the output path.
    Ok {
        result: Box<reco_io::StitchResult>,
        output: PathBuf,
    },
    /// Export was cancelled by the user.
    Cancelled,
    /// Export failed with the structured error.
    Failed(reco_io::stitch_job::StitchError),
}

/// Autocam + panner settings captured from the GUI export panel.
///
/// Slint properties can only be read on the UI thread, so the caller
/// snapshots them into this struct before spawning the worker thread.
/// String fields (`tracking_mode`, `framing`, `cluster_mode`) carry the
/// Slint combo values and are mapped to the reco-autocam enums inside
/// [`run_export`].
#[derive(Debug, Clone)]
#[cfg_attr(test, derive(Default))]
pub struct AutocamUiConfig {
    /// Master toggle for the AI tracking pipeline.
    pub enabled: bool,
    /// Path to the YOLO model (ONNX/engine/NCNN dir). Empty = no-op.
    pub model_path: String,
    /// `"field"`, `"ball"`, or `"sweep"`.
    pub tracking_mode: String,
    /// Run the detector every N frames.
    pub detection_interval: u32,
    /// Lookahead buffer depth in seconds (0 = off).
    pub lookahead_secs: f64,
    /// Preset name used as the config base; visible knobs overlay it.
    pub preset: String,
    /// `"action"` or `"frame_all"`.
    pub framing: String,
    /// Horizontal-only pan (hold pitch level).
    pub lock_pitch: bool,
    /// `"density"` or `"trimmed_mean"`.
    pub cluster_mode: String,
    /// Density-peak neighborhood / trim window, radians.
    pub cluster_bandwidth_rad: f32,
    /// Soft dead-zone radius, radians.
    pub dead_zone_rad: f32,
    /// Ball-vs-cluster blend weight (0..1); forced to 1.0 in ball mode.
    pub ball_weight: f32,
    /// Tight / wide / default field-of-view, degrees.
    pub fov_tight: f32,
    pub fov_wide: f32,
    pub fov_default: f32,
    /// Margin added around detected players in frame-all mode, degrees.
    pub frame_all_margin_deg: f32,
}

/// Format the highest-priority sink issue for compact GUI and diagnostics display.
fn format_sink_issue(sinks: &[reco_core::telemetry::SinkTelemetry]) -> String {
    use reco_core::telemetry::SinkHealth;

    let priority = |s: &reco_core::telemetry::SinkTelemetry| -> Option<u8> {
        match s.health {
            SinkHealth::Failed => Some(3),
            SinkHealth::Detached => Some(2),
            SinkHealth::Degraded => Some(1),
            SinkHealth::Healthy | SinkHealth::Finished if s.frames_dropped > 0 => Some(1),
            SinkHealth::Healthy | SinkHealth::Finished => None,
        }
    };

    let Some(sink) = sinks
        .iter()
        .filter_map(|s| priority(s).map(|p| (p, s)))
        .max_by_key(|(p, _)| *p)
        .map(|(_, s)| s)
    else {
        return String::new();
    };

    if let Some(err) = sink
        .last_error
        .as_deref()
        .and_then(|e| e.lines().next())
        .filter(|line| !line.is_empty())
    {
        format!("{}: {} ({err})", sink.name, sink.health)
    } else if sink.frames_dropped > 0 {
        format!("{}: {} dropped", sink.name, sink.frames_dropped)
    } else {
        format!("{}: {}", sink.name, sink.health)
    }
}

/// Apply a structured [`TelemetrySnapshot`](reco_core::telemetry::TelemetrySnapshot) to UI properties.
pub fn apply_telemetry_snapshot(app: &RecoApp, snap: &reco_core::telemetry::TelemetrySnapshot) {
    app.set_telem_fps_avg(snap.fps_average);
    app.set_telem_fps_recent(snap.fps_recent);
    app.set_telem_source_wait_ms(snap.avg_source_wait_ms);
    app.set_telem_upload_ms(snap.avg_upload_ms);
    app.set_telem_stitch_ms(snap.avg_stitch_ms);
    app.set_telem_readback_ms(snap.avg_readback_ms);
    app.set_telem_submit_ms(snap.avg_submit_ms);
    app.set_telem_sink_wait_ms(snap.avg_sink_wait_ms);
    app.set_telem_total_ms(snap.avg_total_ms);
    app.set_telem_p99_ms(snap.p99_total_ms);
    app.set_telem_detection_ms(snap.avg_detection_ms);
    app.set_telem_tracking_ms(snap.avg_tracking_ms);
    app.set_telem_encode_ms(snap.avg_encode_worker_ms);
    app.set_telem_backpressure_ms(snap.backpressure_ms);
    app.set_telem_delay_ms(snap.pipeline_delay_ms);
    app.set_telem_bottleneck(snap.bottleneck.to_string().into());
    app.set_telem_health_status(snap.health.status.to_string().into());
    app.set_telem_recording_unaffected(snap.health.recording_unaffected);
    app.set_telem_sink_issue(format_sink_issue(&snap.sinks).into());
    app.set_telem_frames_dropped(snap.health.sink_frames_dropped.min(i32::MAX as u64) as i32);
    app.set_telem_active_tracks(snap.active_tracks as i32);
    app.set_telem_ball_pct(snap.ball_presence_pct);
    app.set_telem_det_per_frame(snap.detections_per_frame);
    app.set_telem_gpu_name(snap.gpu_name.clone().into());
}

/// Apply a finalized full-session [`ExportReport`](reco_core::telemetry::ExportReport)
/// to the "Last export" diagnostics UI so post-export stats reflect the entire run
/// rather than the last 256-frame rolling window.
pub fn apply_export_report(app: &RecoApp, report: &reco_core::telemetry::ExportReport) {
    let run_fps = report.run_fps as f32;
    app.set_telem_fps_avg(run_fps);
    app.set_telem_fps_recent(run_fps);
    app.set_telem_source_wait_ms(report.stages.source_wait.mean_ms as f32);
    app.set_telem_upload_ms(report.stages.upload.mean_ms as f32);
    app.set_telem_stitch_ms(report.stages.stitch.mean_ms as f32);
    app.set_telem_readback_ms(report.stages.readback.mean_ms as f32);
    app.set_telem_submit_ms(report.stages.submit.mean_ms as f32);
    app.set_telem_sink_wait_ms(report.stages.sink_wait.mean_ms as f32);
    app.set_telem_total_ms(report.stages.total.mean_ms as f32);
    app.set_telem_p99_ms(report.stages.total.p99_ms as f32);
    app.set_telem_detection_ms(report.stages.detection_amortized_ms as f32);
    app.set_telem_tracking_ms(report.stages.tracking.mean_ms as f32);
    app.set_telem_encode_ms(
        report
            .encode_worker
            .as_ref()
            .map_or(0.0, |w| w.mean_ms as f32),
    );
    app.set_telem_backpressure_ms(report.backpressure_ms as f32);
    app.set_telem_delay_ms(report.pipeline_delay_ms as f32);
    app.set_telem_bottleneck(report.bottleneck.to_string().into());
    app.set_telem_health_status(report.health.status.to_string().into());
    app.set_telem_recording_unaffected(report.health.recording_unaffected);
    app.set_telem_frames_dropped(report.health.sink_frames_dropped.min(i32::MAX as u64) as i32);
    app.set_telem_ball_pct(report.ball_presence_pct as f32);
    app.set_telem_det_per_frame(report.detections_per_frame as f32);
    app.set_telem_gpu_name(report.gpu_name.clone().into());
}

/// Format the concise GUI status-bar summary using explicit `run_elapsed` and `elapsed` clocks.
pub fn format_export_completion_summary(
    result: &reco_io::StitchResult,
    path: &std::path::Path,
) -> String {
    let frames = result.frames_processed;
    let wall_s = result.elapsed.as_secs_f64();
    if !result.run_elapsed.is_zero() {
        let run_s = result.run_elapsed.as_secs_f64();
        let run_fps = result.run_fps();
        format!(
            "Export complete: {frames} frames in {run_s:.1}s export / {wall_s:.1}s wall ({run_fps:.1} export fps) -> {}",
            path.display()
        )
    } else {
        format!(
            "Export complete: {frames} frames in {wall_s:.1}s wall -> {}",
            path.display()
        )
    }
}

/// Clear all export telemetry UI properties before starting a new export.
pub fn reset_telemetry(app: &RecoApp) {
    let empty = reco_core::telemetry::TelemetryCollector::new().snapshot();
    apply_telemetry_snapshot(app, &empty);
}

/// Telemetry sink that forwards snapshots to the Slint UI thread while the owning export
/// is still active; late queued callbacks drop silently once the export finishes so they
/// cannot overwrite the finalized `ExportReport` in "Last export".
struct ExportTelemetrySink {
    window: slint::Weak<RecoApp>,
    active: Arc<AtomicBool>,
}

impl reco_core::telemetry::TelemetrySink for ExportTelemetrySink {
    fn on_snapshot(&mut self, snap: &reco_core::telemetry::TelemetrySnapshot) {
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        let snap = snap.clone();
        let weak = self.window.clone();
        let active = Arc::clone(&self.active);
        let _ = slint::invoke_from_event_loop(move || {
            if active.load(Ordering::Acquire)
                && let Some(app) = weak.upgrade()
                && app.get_export_in_progress()
            {
                apply_telemetry_snapshot(&app, &snap);
            }
        });
    }
}

struct ActiveTelemetryGuard(Arc<AtomicBool>);

impl Drop for ActiveTelemetryGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Run a stitch job on the worker thread.
pub fn run_export(
    request: ExportRequest,
    stream_monitor: Arc<OnceLock<StreamMonitor>>,
    app_weak: slint::Weak<RecoApp>,
    interrupted: &Arc<AtomicBool>,
) -> ExportOutcome {
    use reco_io::output::{Codec, Quality};

    let ExportRequest {
        source,
        calibration: cal,
        calibration_path,
        output,
        stream_url,
        audio,
        audio_cleanup,
        audio_mute,
        commentary,
        replay_enabled,
        events_path,
        width,
        height,
        fixed_pose,
        codec: codec_str,
        quality: quality_str,
        window,
        autocam,
    } = request;
    if let Err(error) = validate_stream(stream_url.as_deref(), &codec_str) {
        return ExportOutcome::Failed(reco_io::StitchError::Other(error));
    }

    let (codec, quality) = match (codec_str.parse::<Codec>(), quality_str.parse::<Quality>()) {
        (Ok(codec), Ok(quality)) => (codec, quality),
        (Err(reason), _) | (_, Err(reason)) => {
            return ExportOutcome::Failed(reco_io::StitchError::Other(reason));
        }
    };

    let post_status = |text: String| {
        let weak = app_weak.clone();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(app) = weak.upgrade() {
                app.set_export_status_text(text.into());
            }
        });
    };

    let autocam_active = autocam.enabled && fixed_pose.is_none();
    #[cfg(not(feature = "autocam"))]
    if autocam_active {
        return ExportOutcome::Failed(reco_io::StitchError::Other(
            "AI tracking is unavailable in this build".into(),
        ));
    }

    #[cfg(feature = "autocam")]
    if autocam_active
        && autocam.tracking_mode != "sweep"
        && !autocam.model_path.is_empty()
        && let Err(error) =
            reco_autocam::validate_model_path(std::path::Path::new(&autocam.model_path))
    {
        return ExportOutcome::Failed(reco_io::StitchError::Other(error.to_string()));
    }

    post_status("Opening encoder and decoders...".into());
    if window.start() > 0.0 {
        post_status(format!("Seeking to {:.0}s...", window.start()));
    }

    let progress_weak = app_weak.clone();
    let total_frames = Arc::new(AtomicU64::new(0));
    let progress_total = Arc::clone(&total_frames);
    let output_str = output.to_string_lossy();
    let format = reco_io::output::Container::for_output(&output_str);
    let metadata_comment = should_embed_export_metadata(&output_str, format).then(|| {
        build_export_metadata_comment(
            &codec_str,
            &quality_str,
            width,
            height,
            fixed_pose,
            &cal,
            &autocam,
        )
    });

    let live = source.is_live();
    let mut protected_inputs = Vec::new();
    if let Some(path) = calibration_path {
        protected_inputs.push(path);
    }
    if autocam_active && !autocam.model_path.is_empty() {
        protected_inputs.push(PathBuf::from(&autocam.model_path));
    }
    #[cfg(feature = "profiling")]
    if let Some(trace_path) = crate::profiling::active_trace_path() {
        protected_inputs.push(trace_path);
    }
    let replay = replay_enabled.then(|| {
        let replay_path = output.with_extension("replay.mkv");
        log::info!("Replay recording: {}", replay_path.display());
        reco_io::ReplayConfig::new(replay_path)
    });
    if let Some(ref ep) = events_path {
        log::info!("Pipeline events: {}", ep.display());
    }

    #[cfg(feature = "autocam")]
    let lookahead_secs = if autocam_active && autocam.lookahead_secs > 0.0 {
        autocam.lookahead_secs
    } else {
        0.0
    };
    #[cfg(not(feature = "autocam"))]
    let lookahead_secs = 0.0;

    let geometry = if fixed_pose.is_some() {
        reco_io::OutputGeometry::NativePanorama { max_width: None }
    } else {
        reco_io::OutputGeometry::Fixed {
            width,
            height,
            fixed_pose: None,
        }
    };
    let config = reco_io::StitchConfig {
        codec: Some(codec),
        quality,
        container: Some(format),
        audio: Some(audio),
        audio_mute,
        audio_cleanup,
        commentary,
        geometry,
        stream_url,
        metadata_comment,
        window,
        lookahead_secs,
        events_path,
        replay,
        protected_inputs,
        ..Default::default()
    };

    let finalizing_weak = app_weak.clone();
    let telem_weak = app_weak.clone();
    #[cfg(feature = "autocam")]
    let status_weak = app_weak.clone();
    let telemetry_active = Arc::new(AtomicBool::new(true));
    let _telemetry_guard = ActiveTelemetryGuard(Arc::clone(&telemetry_active));
    let telem_active_for_session = Arc::clone(&telemetry_active);
    let hooks = reco_io::StitchHooks {
        on_stream_ready: Some(Box::new(move |monitor| {
            let _ = stream_monitor.set(monitor);
        })),
        on_progress: Some(Box::new(move |p: &reco_core::session::FrameProgress| {
            use reco_core::session::RunPhase;
            let frames = p.frames_completed;
            let elapsed = p.elapsed.as_secs_f64();
            let fps = if elapsed > 0.0 {
                frames as f64 / elapsed
            } else {
                0.0
            };
            let total = progress_total.load(Ordering::Relaxed);
            let phase = p.phase;

            let weak = progress_weak.clone();
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(app) = weak.upgrade() {
                    if total > 0 {
                        let frac = (frames as f32 / total as f32).min(1.0);
                        let overall = match phase {
                            RunPhase::Standard => frac,
                            RunPhase::Analyze => frac * 0.5,
                            RunPhase::Render => 0.5 + frac * 0.5,
                        };
                        app.set_export_progress(overall);
                    }
                    let eta = if total > 0 && fps > 0.0 {
                        let remaining = (total as f64 - frames as f64).max(0.0) / fps;
                        let mins = remaining as u64 / 60;
                        let secs = remaining as u64 % 60;
                        match phase {
                            RunPhase::Analyze => {
                                format!(" - ~{mins}:{secs:02} analysis remaining")
                            }
                            RunPhase::Standard | RunPhase::Render => {
                                format!(" - ~{mins}:{secs:02} remaining")
                            }
                        }
                    } else {
                        String::new()
                    };
                    let label = match phase {
                        RunPhase::Standard => format!("Frame {frames} ({fps:.0} fps){eta}"),
                        RunPhase::Analyze => {
                            format!("Pass 1/2: Analyzing frame {frames} ({fps:.0} fps){eta}")
                        }
                        RunPhase::Render => {
                            format!("Pass 2/2: Rendering frame {frames} ({fps:.0} fps){eta}")
                        }
                    };
                    app.set_export_status_text(label.into());
                }
            });
        })),
        on_finalizing: Some(Box::new(move || {
            let weak = finalizing_weak;
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(app) = weak.upgrade() {
                    app.set_export_status_text("Finalizing output file...".into());
                }
            });
        })),
        on_session: Some(Box::new(move |session, source| {
            let total = estimated_export_frames(&source.info(), window).unwrap_or(0);
            total_frames.store(total, Ordering::Relaxed);
            let sink = ExportTelemetrySink {
                window: telem_weak,
                active: telem_active_for_session,
            };
            session.set_telemetry_sink(Box::new(sink), 30);

            #[cfg(feature = "autocam")]
            if autocam_active && !autocam.model_path.is_empty() {
                let info = source.info();
                let mode = match autocam.tracking_mode.as_str() {
                    "ball" => reco_autocam::TrackingMode::Ball,
                    "sweep" => reco_autocam::TrackingMode::Sweep,
                    _ => reco_autocam::TrackingMode::Field,
                };
                let is_10bit = source
                    .gpu_pixel_formats()
                    .contains(&reco_core::render::renderer::GpuPixelFormat::P010);
                let framing = match autocam.framing.as_str() {
                    "frame_all" => reco_autocam::panners::FramingMode::FrameAll,
                    _ => reco_autocam::panners::FramingMode::Action,
                };
                let cluster_mode = match autocam.cluster_mode.as_str() {
                    "trimmed_mean" => reco_autocam::panners::ClusterMode::TrimmedMean,
                    _ => reco_autocam::panners::ClusterMode::Density,
                };
                let panner_cfg = reco_autocam::panners::FieldPannerConfig {
                    framing,
                    cluster_mode,
                    cluster_bandwidth_rad: autocam.cluster_bandwidth_rad,
                    dead_zone_rad: autocam.dead_zone_rad,
                    ball_weight: autocam.ball_weight,
                    lock_pitch: autocam.lock_pitch,
                    fov_tight: autocam.fov_tight,
                    fov_wide: autocam.fov_wide,
                    fov_default: autocam.fov_default,
                    frame_all_margin_deg: autocam.frame_all_margin_deg,
                    ..reco_autocam::panners::FieldPannerConfig::from_preset_name(&autocam.preset)
                        .unwrap_or_default()
                };

                let mut autocam_config = reco_autocam::AutocamConfig::new(&autocam.model_path)
                    .with_tracking_mode(mode)
                    .with_detection_interval(autocam.detection_interval as u64)
                    .with_10bit(is_10bit);
                autocam_config.field_panner_config = Some(panner_cfg);
                if mode == reco_autocam::TrackingMode::Ball {
                    autocam_config.confidence_threshold = Some(0.25);
                }
                match reco_autocam::setup_autocam(
                    session,
                    &autocam_config,
                    info.fps as f32,
                    source.is_gpu_resident(),
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        return Err(reco_io::StitchError::Other(
                            "AI tracking unavailable - build with --features tensorrt, or use CPU decode"
                                .into(),
                        ));
                    }
                    Err(e) => {
                        return Err(reco_io::StitchError::Other(format!(
                            "AI tracking failed: {e}"
                        )));
                    }
                }
                let banner = "AI tracking: active";
                log::info!("Export: {banner}");
                let weak = status_weak.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(app) = weak.upgrade() {
                        app.set_export_status_text(banner.into());
                    }
                });
            }
            Ok(())
        })),
    };

    match reco_io::run_stitch_job(
        source.into(),
        cal.into(),
        &output,
        config,
        hooks,
        interrupted,
    ) {
        Ok(r) => match r.completion {
            reco_core::session::RunCompletion::Completed => ExportOutcome::Ok {
                result: Box::new(r),
                output,
            },
            reco_core::session::RunCompletion::Cancelled if live && r.frames_processed > 0 => {
                ExportOutcome::Ok {
                    result: Box::new(r),
                    output,
                }
            }
            reco_core::session::RunCompletion::Cancelled => ExportOutcome::Cancelled,
        },
        Err(
            reco_io::StitchError::Encoder(reco_core::sink::SinkError::Cancelled)
            | reco_io::StitchError::Session(reco_core::session::SessionError::Sink(
                reco_core::sink::SinkError::Cancelled,
            )),
        ) => ExportOutcome::Cancelled,
        Err(e) => ExportOutcome::Failed(e),
    }
}

fn should_embed_export_metadata(output: &str, container: reco_io::output::Container) -> bool {
    !container.is_streaming() && (!output.contains("://") || output.starts_with("file://"))
}

fn build_export_metadata_comment(
    codec_str: &str,
    quality_str: &str,
    width: u32,
    height: u32,
    fixed_pose: Option<reco_core::geometry::RenderPose>,
    cal: &Calibration,
    autocam: &AutocamUiConfig,
) -> String {
    let autocam_active = autocam.enabled && fixed_pose.is_none();
    let size_mode = if fixed_pose.is_some() {
        "native"
    } else {
        "fixed"
    };
    let effective_lookahead = if autocam_active {
        autocam.lookahead_secs.max(0.0)
    } else {
        0.0
    };

    serde_json::json!({
        "reco_export": {
            "codec": codec_str,
            "quality": quality_str,
            "quality_value": serde_json::Value::Null,
            "resolution": format!("{width}x{height}"),
            "size_mode": size_mode,
            "fixed_pose": fixed_pose,
            "blend_width": cal.projection.blend_width(),
            "seam_offset": cal.projection.seam_offset(),
            "autocam": {
                "enabled": autocam_active,
                "model_path": (autocam_active && !autocam.model_path.is_empty())
                    .then_some(autocam.model_path.as_str()),
                "tracking_mode": autocam_active.then_some(autocam.tracking_mode.as_str()),
                "detection_interval": autocam.detection_interval,
                "lookahead_secs": effective_lookahead,
                "panner_preset": (autocam_active && !autocam.preset.is_empty())
                    .then_some(autocam.preset.as_str()),
                "framing": &autocam.framing,
                "lock_pitch": autocam.lock_pitch,
                "cluster_mode": &autocam.cluster_mode,
                "cluster_bandwidth_rad": autocam.cluster_bandwidth_rad,
                "dead_zone_rad": autocam.dead_zone_rad,
                "ball_weight": autocam.ball_weight,
                "fov_tight": autocam.fov_tight,
                "fov_wide": autocam.fov_wide,
                "fov_default": autocam.fov_default,
                "frame_all_margin_deg": autocam.frame_all_margin_deg,
            },
        }
    })
    .to_string()
}

// Delegate frame estimation directly to ProcessingWindow so GUI progress
// matches run_stitch_job's exact frame resolution.
fn estimated_export_frames(
    info: &reco_core::source::SourceInfo,
    window: reco_io::ProcessingWindow,
) -> Option<u64> {
    let total = info.total_frames?;
    let resolved = window.resolve(info.fps).ok()?;
    Some(resolved.estimated_frames(total))
}

/// Poll a worker without confusing a missing result with ongoing work.
pub fn poll_export(rx: &std::sync::mpsc::Receiver<ExportOutcome>) -> Option<ExportOutcome> {
    match rx.try_recv() {
        Ok(outcome) => Some(outcome),
        Err(std::sync::mpsc::TryRecvError::Empty) => None,
        Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(ExportOutcome::Failed(
            reco_io::stitch_job::StitchError::Other(
                "Export worker stopped without a result".into(),
            ),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_dialog_initial_codec() {
        assert_eq!(initial_codec(false, true, true, "h264"), "hevc");
        assert_eq!(initial_codec(true, true, true, "av1"), "h264");
        assert_eq!(initial_codec(false, false, true, "av1"), "av1");
        assert_eq!(initial_codec(false, true, false, "av1"), "av1");
    }

    #[test]
    #[cfg(feature = "autocam")]
    fn missing_model_fails_before_opening_inputs_or_touching_output() {
        use reco_core::calibration::{Framing, Lens};
        use reco_core::projection::Cylinder;

        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("missing-model.onnx");
        for existing in [false, true] {
            let output = dir
                .path()
                .join(if existing { "existing.mp4" } else { "new.mp4" });
            if existing {
                std::fs::write(&output, b"keep existing output").unwrap();
            }
            let monitor = Arc::new(OnceLock::new());
            let result = run_export(
                ExportRequest {
                    source: reco_io::SourceSpec::file(dir.path().join("unopened-input.mp4")),
                    calibration_path: None,
                    calibration: Calibration::new(
                        vec![Lens::flat(64, 36)],
                        Cylinder::default(),
                        Framing {
                            yaw: 0.0,
                            tilt: 0.0,
                            roll: 0.0,
                        },
                    ),
                    output: output.clone(),
                    stream_url: None,
                    audio: reco_io::output::AudioMode::default(),
                    audio_cleanup: reco_io::output::AudioCleanupConfig::default(),
                    audio_mute: reco_io::output::AudioMuteControl::default(),
                    commentary: None,
                    replay_enabled: false,
                    events_path: None,
                    width: 64,
                    height: 36,
                    fixed_pose: None,
                    codec: "h264".into(),
                    quality: "fast".into(),
                    window: reco_io::ProcessingWindow::full(),
                    autocam: AutocamUiConfig {
                        enabled: true,
                        model_path: model.to_string_lossy().into_owned(),
                        tracking_mode: "field".into(),
                        ..Default::default()
                    },
                },
                monitor.clone(),
                slint::Weak::default(),
                &Arc::new(AtomicBool::new(false)),
            );
            let ExportOutcome::Failed(reco_io::stitch_job::StitchError::Other(error)) = result
            else {
                panic!("Expected model preflight failure, got {result:?}");
            };
            assert!(error.contains("AI model path does not exist"), "{error}");
            assert!(error.contains(model.to_str().unwrap()), "{error}");
            assert!(monitor.get().is_none());
            if existing {
                assert_eq!(std::fs::read(&output).unwrap(), b"keep existing output");
            } else {
                assert!(!output.exists());
            }
        }
    }

    #[test]
    fn publishing_validation_keeps_urls_out_of_errors() {
        assert!(validate_stream(None, "hevc").is_ok());
        assert!(validate_stream(Some("rtmps://127.0.0.1/live/key"), "h264").is_ok());
        for url in [
            "",
            "https://private-key.invalid/",
            "rtmp://",
            "rtmp://private-key.invalid/\n",
        ] {
            let error = validate_stream(Some(url), "h264").unwrap_err();
            assert!(!error.contains("private-key"));
        }
        assert!(validate_stream(Some("rtmp://127.0.0.1/live/key"), "hevc").is_err());
        assert!(!stream_status(&StreamStatus::Live).1);
        assert!(stream_status(&StreamStatus::Failed("disconnected".into())).1);
        assert!(
            stream_status(&StreamStatus::Live)
                .0
                .contains("check playback")
        );
        assert!(!stream_status(&StreamStatus::Degraded { dropped_packets: 4 }).1);
        assert!(
            !stream_status(&StreamStatus::Reconnecting {
                attempt: 1,
                reason: "eof".into()
            })
            .1
        );
    }

    #[test]
    fn export_estimate_uses_aligned_source_count_and_rounded_trim() {
        use reco_io::ProcessingWindow;

        let mut info = reco_core::source::SourceInfo {
            layout: reco_core::source::StreamLayout::separate(vec![(128, 96); 2]),
            fps: 30000.0 / 1001.0,
            fps_rational: Some((30000, 1001)),
            total_frames: Some(48),
        };
        for (window, expected) in [
            (ProcessingWindow::full(), 48),
            (ProcessingWindow::new(0.051, Some(0.149)).unwrap(), 2),
            (ProcessingWindow::new(0.051, Some(99.0)).unwrap(), 46),
            (ProcessingWindow::from_start(0.051).unwrap(), 46),
            (ProcessingWindow::from_start(99.0).unwrap(), 0),
        ] {
            assert_eq!(estimated_export_frames(&info, window), Some(expected));
        }
        assert!(ProcessingWindow::new(0.2, Some(0.1)).is_err());
        info.total_frames = None;
        assert_eq!(
            estimated_export_frames(&info, ProcessingWindow::until(1.0).unwrap()),
            None
        );
        info.total_frames = Some(48);
        info.fps = f64::NAN;
        assert_eq!(
            estimated_export_frames(&info, ProcessingWindow::until(1.0).unwrap()),
            None
        );
    }

    #[test]
    #[ignore = "requires a GPU and RECO_EXPORT_TEST_VIDEO pointing to a readable video"]
    fn export_worker_cancels_optional_handshake_and_keeps_recording() {
        exercise_optional_stream(true);
    }

    #[test]
    #[ignore = "requires a GPU and RECO_EXPORT_TEST_VIDEO with at least two seconds of video"]
    fn export_worker_keeps_recording_when_optional_peer_fails() {
        exercise_optional_stream(false);
    }

    fn exercise_optional_stream(cancel_output: bool) {
        use reco_core::calibration::{Framing, Lens};
        use reco_core::projection::Cylinder;
        use std::io::Read;
        use std::net::TcpListener;
        use std::sync::atomic::Ordering;
        use std::time::{Duration, Instant};

        let input = PathBuf::from(std::env::var("RECO_EXPORT_TEST_VIDEO").unwrap());
        let source = reco_io::ffmpeg::decoder::VideoDecoder::open_software(&input).unwrap();
        let expected_frames = (source.fps().unwrap() * 2.0).round() as u64;
        let cal = Calibration::new(
            vec![Lens::flat(source.width(), source.height())],
            Cylinder::default(),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        drop(source);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("rtmp://{}/test/cancel", listener.local_addr().unwrap());
        let flag = Arc::new(AtomicBool::new(false));
        let cancel = flag.clone();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let peer = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut socket = loop {
                match listener.accept() {
                    Ok((socket, _)) => break socket,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        if !matches!(
                            release_rx.try_recv(),
                            Err(std::sync::mpsc::TryRecvError::Empty)
                        ) {
                            return Duration::MAX;
                        }
                        assert!(Instant::now() < deadline, "export never connected");
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(e) => panic!("accept: {e}"),
                }
            };
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            assert!(socket.read(&mut [0; 4096]).unwrap() > 0);
            if !cancel_output {
                return Duration::ZERO;
            }
            let cancelled_at = Instant::now();
            cancel.store(true, Ordering::Relaxed);
            // Keep the unanswered connection open until the export reports cancellation.
            release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            cancelled_at.elapsed()
        });
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("recording.mp4");
        let monitor = Arc::new(OnceLock::new());
        let outcome = run_export(
            ExportRequest {
                source: reco_io::SourceSpec::file(input),
                calibration: cal,
                calibration_path: None,
                output: output.clone(),
                stream_url: Some(url),
                audio: reco_io::output::AudioMode::default(),
                audio_cleanup: reco_io::output::AudioCleanupConfig::default(),
                audio_mute: reco_io::output::AudioMuteControl::default(),
                commentary: None,
                replay_enabled: false,
                events_path: None,
                width: 64,
                height: 36,
                fixed_pose: None,
                codec: "h264".into(),
                quality: "fast".into(),
                window: reco_io::ProcessingWindow::until(2.0).unwrap(),
                autocam: AutocamUiConfig::default(),
            },
            monitor.clone(),
            slint::Weak::default(),
            &flag,
        );
        let _ = release_tx.send(());
        let cancel_latency = peer.join().unwrap();
        assert!(
            matches!(outcome, ExportOutcome::Cancelled | ExportOutcome::Ok { .. }),
            "{outcome:?}"
        );
        if cancel_output {
            assert_eq!(monitor.get().unwrap().status(), StreamStatus::Cancelled);
            assert!(cancel_latency < Duration::from_secs(2));
            assert!(std::fs::metadata(&output).unwrap().len() > 0);
        } else {
            let ExportOutcome::Ok {
                result,
                output: path,
            } = outcome
            else {
                panic!("recording failed");
            };
            let frames = result.frames_processed;
            assert_eq!(path, output);
            assert_eq!(frames, expected_frames);
            assert!(matches!(
                monitor.get().unwrap().status(),
                StreamStatus::Failed(_)
            ));
            let mut recording =
                reco_io::ffmpeg::decoder::VideoDecoder::open_software(&output).unwrap();
            for _ in 0..expected_frames {
                assert!(recording.next_frame().unwrap().is_some());
            }
            assert!(recording.next_frame().unwrap().is_none());
        }
    }

    #[test]
    fn worker_poll_distinguishes_pending_result_and_disconnection() {
        let (tx, rx) = std::sync::mpsc::channel();
        assert!(poll_export(&rx).is_none());
        tx.send(ExportOutcome::Cancelled).unwrap();
        drop(tx);
        assert!(matches!(poll_export(&rx), Some(ExportOutcome::Cancelled)));
        assert!(matches!(poll_export(&rx), Some(ExportOutcome::Failed(_))));
    }

    #[test]
    fn native_panorama_export_request_skips_autocam_and_preflights_h264_dimensions() {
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
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            {
                let mut r = CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05);
                r.cameras[0].seam_bias_rad = 0.0;
                r
            },
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let native = cal
            .fit_map(reco_core::projection::FitMapRequest::Perspective, None)
            .unwrap();
        assert!(native.width > 4096);

        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("native-h264.mp4");
        let outcome = run_export(
            ExportRequest {
                source: reco_io::SourceSpec::stereo_files(
                    dir.path().join("missing-left.mp4"),
                    dir.path().join("missing-right.mp4"),
                ),
                calibration: cal,
                calibration_path: None,
                output: output.clone(),
                stream_url: None,
                audio: reco_io::output::AudioMode::Disabled,
                audio_cleanup: reco_io::output::AudioCleanupConfig::default(),
                audio_mute: reco_io::output::AudioMuteControl::default(),
                commentary: None,
                replay_enabled: false,
                events_path: None,
                width: native.width,
                height: native.height,
                fixed_pose: native.perspective_pose(),
                codec: "h264".into(),
                quality: "fast".into(),
                window: reco_io::ProcessingWindow::full(),
                // Even if stale autocam fields were populated with an empty model path,
                // fixed_pose bypasses autocam and hits H.264 dimension preflight cleanly.
                autocam: AutocamUiConfig {
                    enabled: true,
                    model_path: String::new(),
                    tracking_mode: "field".into(),
                    ..Default::default()
                },
            },
            Arc::new(OnceLock::new()),
            slint::Weak::default(),
            &Arc::new(AtomicBool::new(false)),
        );
        let ExportOutcome::Failed(error) = outcome else {
            panic!("expected early H.264 dimension preflight failure, got {outcome:?}");
        };
        let msg = error.to_string();
        assert!(msg.contains("4096"), "{msg}");
        assert!(msg.contains("--codec hevc"), "{msg}");
        assert!(!output.exists());
    }

    #[test]
    fn export_metadata_snapshot_captures_native_panorama_seam_and_autocam_state() {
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
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            {
                let mut r = CameraRig::dual_yaw(60.0_f64.to_radians(), 0.075);
                r.cameras[0].seam_bias_rad = -0.05;
                r
            },
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let native = cal
            .fit_map(reco_core::projection::FitMapRequest::Perspective, None)
            .unwrap();
        let autocam = AutocamUiConfig {
            enabled: true,
            model_path: "models/player.onnx".into(),
            tracking_mode: "field".into(),
            detection_interval: 2,
            lookahead_secs: 1.5,
            preset: "soccer".into(),
            framing: "frame_all".into(),
            lock_pitch: true,
            cluster_mode: "density".into(),
            cluster_bandwidth_rad: 0.2,
            dead_zone_rad: 0.05,
            ball_weight: 0.4,
            fov_tight: 35.0,
            fov_wide: 85.0,
            fov_default: 60.0,
            frame_all_margin_deg: 6.0,
        };

        // Native panorama export disables autocam even if stale UI fields are populated.
        let native_pose = native.perspective_pose().unwrap();
        let native_raw = build_export_metadata_comment(
            "hevc",
            "high",
            native.width,
            native.height,
            Some(native_pose),
            &cal,
            &autocam,
        );
        let native_json: serde_json::Value = serde_json::from_str(&native_raw).expect("valid JSON");
        let export = &native_json["reco_export"];
        assert_eq!(export["codec"], "hevc");
        assert_eq!(export["quality"], "high");
        assert!(export["quality_value"].is_null());
        assert_eq!(
            export["resolution"],
            format!("{}x{}", native.width, native.height)
        );
        assert_eq!(export["size_mode"], "native");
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
        assert!((export["blend_width"].as_f64().unwrap() - 0.075).abs() < 1e-6);
        assert!((export["seam_offset"].as_f64().unwrap() - (-0.05)).abs() < 1e-6);
        assert_eq!(export["autocam"]["enabled"], false);
        assert!(export["autocam"]["model_path"].is_null());
        assert!(export["autocam"]["tracking_mode"].is_null());
        assert_eq!(export["autocam"]["lookahead_secs"], 0.0);

        // Fixed resolution export with autocam active records model and panner state.
        let fixed_raw =
            build_export_metadata_comment("h264", "balanced", 1920, 1080, None, &cal, &autocam);
        let fixed_json: serde_json::Value = serde_json::from_str(&fixed_raw).expect("valid JSON");
        let fixed = &fixed_json["reco_export"];
        assert_eq!(fixed["resolution"], "1920x1080");
        assert_eq!(fixed["size_mode"], "fixed");
        assert!(fixed["fixed_pose"].is_null());
        assert_eq!(fixed["autocam"]["enabled"], true);
        assert_eq!(fixed["autocam"]["model_path"], "models/player.onnx");
        assert_eq!(fixed["autocam"]["tracking_mode"], "field");
        assert_eq!(fixed["autocam"]["detection_interval"], 2);
        assert_eq!(fixed["autocam"]["lookahead_secs"], 1.5);
        assert_eq!(fixed["autocam"]["panner_preset"], "soccer");
        assert_eq!(fixed["autocam"]["framing"], "frame_all");
        assert_eq!(fixed["autocam"]["lock_pitch"], true);
        assert_eq!(fixed["autocam"]["frame_all_margin_deg"], 6.0);
    }

    #[test]
    fn export_metadata_embedding_skips_streaming_destinations() {
        use reco_io::output::Container;

        assert!(should_embed_export_metadata("match.mp4", Container::Mp4));
        assert!(should_embed_export_metadata("match.mkv", Container::Mkv));
        assert!(should_embed_export_metadata("match.mov", Container::Mov));
        assert!(should_embed_export_metadata(
            "file:///tmp/match.mp4",
            Container::Mp4
        ));
        assert!(!should_embed_export_metadata(
            "rtmp://127.0.0.1/live/key",
            Container::Flv
        ));
        assert!(!should_embed_export_metadata(
            "rtmps://127.0.0.1/live/key",
            Container::Flv
        ));
        assert!(!should_embed_export_metadata(
            "srt://127.0.0.1:9000",
            Container::Mkv
        ));
    }

    #[test]
    fn format_sink_issue_prioritizes_failures_and_ignores_healthy_backpressure() {
        use reco_core::telemetry::{SinkDeliveryKind, SinkHealth, SinkPolicyKind, SinkTelemetry};

        let healthy = SinkTelemetry {
            name: "h264_nvenc".into(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: SinkPolicyKind::Abort,
            health: SinkHealth::Healthy,
            frames_submitted: 100,
            frames_consumed: 98,
            frames_dropped: 0,
            queue_depth: 2,
            queue_capacity: 2,
            avg_consume_ms: 12.0,
            backpressure_stalls: 40,
            backpressure_ms: 120.0,
            backpressure_recent: true,
            last_error: None,
        };
        assert_eq!(format_sink_issue(std::slice::from_ref(&healthy)), "");

        let detached = SinkTelemetry {
            name: "rtmp".into(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: SinkPolicyKind::Detach,
            health: SinkHealth::Detached,
            frames_submitted: 20,
            frames_consumed: 18,
            frames_dropped: 2,
            queue_depth: 0,
            queue_capacity: 2,
            avg_consume_ms: 3.0,
            backpressure_stalls: 0,
            backpressure_ms: 0.0,
            backpressure_recent: false,
            last_error: Some("broken pipe\ndetail".into()),
        };
        assert_eq!(
            format_sink_issue(&[healthy.clone(), detached.clone()]),
            "rtmp: detached (broken pipe)"
        );

        let failed = SinkTelemetry {
            name: "h264_nvenc".into(),
            health: SinkHealth::Failed,
            last_error: Some("disk full".into()),
            ..healthy
        };
        assert_eq!(
            format_sink_issue(&[detached, failed]),
            "h264_nvenc: failed (disk full)"
        );
    }

    #[test]
    fn gui_export_completion_formats_explicit_export_and_wall_clocks() {
        use std::time::Duration;
        let out = PathBuf::from("/tmp/match.mp4");
        let res = reco_io::StitchResult {
            completion: reco_core::session::RunCompletion::Completed,
            frames_processed: 600,
            elapsed: Duration::from_millis(2750),
            startup_elapsed: Duration::from_millis(500),
            run_elapsed: Duration::from_secs(2),
            finalize_elapsed: Duration::from_millis(250),
            first_output_elapsed: Some(Duration::from_millis(15)),
            gpu_name: "Test GPU".into(),
            encoder_name: "h264_nvenc".into(),
            decode_mode: "GPU zero-copy".into(),
            telemetry: None,
            export_report: None,
            benchmark: None,
            stream_status: None,
            replay_finalized: false,
        };
        assert!(
            format_export_completion_summary(&res, &out)
                .contains("600 frames in 2.0s export / 2.8s wall (300.0 export fps)")
        );
    }
}
