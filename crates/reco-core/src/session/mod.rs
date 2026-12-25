//! Unified stitching session: rendering, preview, tracking, lookahead, and sink delivery.

mod calibration;
mod packet_ring;
mod pose;
mod render;
mod run_loop;
mod sinks;
mod two_pass;
mod types;

#[cfg(test)]
mod tests;

#[cfg(feature = "gpu")]
pub use crate::gpu::importer::PreviewFrame;
pub use calibration::PreparedCoverage;
pub use sinks::{SinkDelivery, SinkErrorPolicy, SinkOptions};
pub use types::{
    FrameProgress, LookaheadMode, LookaheadPolicy, ProgressCallback, RunCompletion, RunPhase,
    RunResult, SessionError, StackedReplayHostRecorder, compute_frame_limit,
};
#[cfg(feature = "gpu")]
pub use types::{SessionConfig, StackedReplayGpuRecorder};

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

use crate::calibration::Calibration;
use crate::detect::DetectionFilter;
use crate::detect::detector::Detector;
use crate::detect::mapped_detection::MappedDetection;
use crate::detect::panner::Panner;
use crate::detect::pipeline_event::PipelineEventSink;
use crate::detect::tracker::Tracker;
use crate::geometry::{CameraIndex, RenderPose, WorldPose};
#[cfg(feature = "gpu")]
use crate::gpu::GpuContext;
#[cfg(feature = "gpu")]
use crate::gpu::yuv_stack_packer::YuvStackPacker;
use crate::log_throttle::LogThrottle;
use crate::projection::coverage::controller::Controller;
use crate::render::color::{
    ColorGrade, ColorGradeMode, ColorMatchMode, OutputColorMode, YuvColor,
    effective_delivery_matrix,
};
use crate::sink::{DeliveryFormat, OutputSink, SinkError};
use crate::source::StreamLayout;
use crate::stitch::{CpuRenderQuality, Executor, StitchError};
#[cfg(feature = "gpu")]
use crate::stitch::{GpuExecutor, GpuExecutorConfig};
use crate::telemetry::{
    ExportReport, SinkHealth, TelemetryCollector, TelemetrySink, TelemetrySnapshot,
};

/// Recorded native GPU lookahead admission state.
#[cfg(feature = "gpu")]
pub(crate) struct AdmittedNativeLookahead {
    pub(crate) lookahead: usize,
    pub(crate) formats: Vec<crate::render::renderer::GpuPixelFormat>,
    pub(crate) decoder_reserve: usize,
    pub(crate) allocated_bytes: usize,
    /// True only after `prepare_lookahead` and consumed once by the immediately
    /// following `run` (when the caller may have already started decoders).
    pub(crate) prepared_for_next_run: bool,
}

/// Unified CPU/GPU stitching session owning execution, coverage, AI control,
/// preview presentation, lookahead scheduling, and output sink fan-out.
pub struct Session {
    pub(crate) id: u64,
    // Drop sinks and replay recorders BEFORE executor/packer so worker threads
    // and encoders finish before GPU/executor teardown.
    pub(crate) sinks: Vec<sinks::SinkRunner>,
    pub(crate) stacked_host_recorder: Option<Box<dyn StackedReplayHostRecorder>>,
    #[cfg(feature = "gpu")]
    pub(crate) stacked_gpu_recorder: Option<Box<dyn StackedReplayGpuRecorder>>,
    pub(crate) executor: Executor,
    #[cfg(feature = "gpu")]
    pub(crate) stacked_packer: Option<YuvStackPacker>,

    pub(crate) rgba_frame: Vec<u8>,
    pub(crate) delivery_pool: sinks::FrameBufferPool,

    pub(crate) coverage_motion: Option<Controller>,
    pub(crate) coverage_error: Option<String>,
    pub(crate) coverage_revision: u64,
    pub(crate) coverage_step: u64,
    pub(crate) last_coverage_frame: Option<u64>,
    pub(crate) last_constrained_pose: Option<calibration::ConstrainedPoseCache>,
    pub(crate) constrained_look: bool,
    pub(crate) fixed_render_pose: Option<RenderPose>,

    pub(crate) detector: Option<Box<dyn Detector>>,
    pub(crate) detection_filter: Option<Box<dyn DetectionFilter>>,
    pub(crate) detection_interval: u64,
    pub(crate) last_detections: Vec<MappedDetection>,
    pub(crate) fresh_cameras: Vec<CameraIndex>,
    pub(crate) detected_capture_times: Vec<Option<i64>>,
    pub(crate) detector_error_throttles: Vec<LogThrottle>,
    pub(crate) ball_tracker: Option<Box<dyn Tracker>>,
    pub(crate) player_tracker: Option<Box<dyn Tracker>>,
    pub(crate) panner: Option<Box<dyn Panner>>,
    pub(crate) requested_world_pose: WorldPose,
    pub(crate) event_sink: Option<Box<dyn PipelineEventSink>>,

    pub(crate) lookahead_frames: usize,
    pub(crate) active_lookahead_frames: usize,
    pub(crate) lookahead_memory_bytes: usize,
    pub(crate) packet_ring_memory_bytes: usize,
    pub(crate) lookahead_policy: LookaheadPolicy,
    pub(crate) lookahead_mode: LookaheadMode,
    pub(crate) frame_count: u64,
    pub(crate) session_start: Option<Instant>,
    pub(crate) telemetry: TelemetryCollector,
    pub(crate) synced_sink_epoch: u64,
    telemetry_sink: Option<(Box<dyn TelemetrySink>, u64)>,
    pub(crate) retired_sinks: Vec<sinks::RetiredSink>,
    pub(crate) delivery_delay_frames: u32,
    pub(crate) delivery_color: YuvColor,

    #[cfg(feature = "gpu")]
    pub(crate) current_vram_slot: Option<usize>,
    #[cfg(feature = "gpu")]
    pub(crate) gpu_pixel_formats: Vec<crate::render::renderer::GpuPixelFormat>,
    #[cfg(feature = "gpu")]
    pub(crate) admitted_native_lookahead: Option<AdmittedNativeLookahead>,
}

fn delivery_color_for(matrix: crate::render::color::YuvMatrix, format: DeliveryFormat) -> YuvColor {
    let mut color = YuvColor::delivery(matrix);
    color.samples = match format {
        DeliveryFormat::Nv12 => crate::render::color::YuvSampleFormat::Unorm8,
        DeliveryFormat::P010 => crate::render::color::YuvSampleFormat::P010,
    };
    color
}

impl Session {
    /// Create a session around a pre-configured CPU, GPU, or custom [`Executor`].
    pub fn with_executor(executor: Executor) -> Self {
        log::info!("Session constructed over '{}' executor", executor.name());
        let delivery_matrix =
            effective_delivery_matrix(executor.source_color(), executor.output_color_mode());
        let delivery_color = delivery_color_for(delivery_matrix, executor.delivery_format());
        #[cfg(feature = "gpu")]
        let delivery_delay_frames = if executor.gpu().is_some() {
            crate::gpu::yuv_converter::YuvConverter::LATENCY_FRAMES
        } else {
            0
        };
        #[cfg(not(feature = "gpu"))]
        let delivery_delay_frames = 0;
        Self {
            id: NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed),
            sinks: Vec::new(),
            stacked_host_recorder: None,
            #[cfg(feature = "gpu")]
            stacked_gpu_recorder: None,
            executor,
            #[cfg(feature = "gpu")]
            stacked_packer: None,
            rgba_frame: Vec::new(),
            delivery_pool: sinks::FrameBufferPool::new(),
            coverage_motion: None,
            coverage_error: None,
            coverage_revision: 0,
            coverage_step: 0,
            last_coverage_frame: None,
            last_constrained_pose: None,
            constrained_look: true,
            fixed_render_pose: None,
            detector: None,
            detection_filter: None,
            detection_interval: 1,
            last_detections: Vec::new(),
            fresh_cameras: Vec::new(),
            detected_capture_times: Vec::new(),
            detector_error_throttles: Vec::new(),
            ball_tracker: None,
            player_tracker: None,
            panner: None,
            requested_world_pose: WorldPose::default(),
            event_sink: None,
            lookahead_frames: 0,
            active_lookahead_frames: 0,
            lookahead_memory_bytes: 0,
            packet_ring_memory_bytes: crate::lookahead::DEFAULT_PACKET_RING_BYTES,
            lookahead_policy: LookaheadPolicy::Auto,
            lookahead_mode: LookaheadMode::Disabled,
            frame_count: 0,
            session_start: None,
            telemetry: TelemetryCollector::new(),
            synced_sink_epoch: 0,
            telemetry_sink: None,
            retired_sinks: Vec::new(),
            delivery_delay_frames,
            delivery_color,
            #[cfg(feature = "gpu")]
            current_vram_slot: None,
            #[cfg(feature = "gpu")]
            gpu_pixel_formats: Vec::new(),
            #[cfg(feature = "gpu")]
            admitted_native_lookahead: None,
        }
    }

    /// Create a GPU session on an existing [`GpuContext`].
    #[cfg(feature = "gpu")]
    pub fn with_gpu(gpu: GpuContext, config: SessionConfig) -> Result<Self, SessionError> {
        let executor = GpuExecutor::new(
            gpu,
            GpuExecutorConfig {
                calibration: config.calibration,
                viewport_size: config.viewport_size,
                stream_layout: config.stream_layout,
                input_format: config.input_format,
                output_format: config.output_format.into(),
                full_range: false,
            },
        )?;
        Ok(Self::with_executor(Executor::Gpu(Box::new(executor))))
    }

    /// Active calibration document.
    pub fn calibration(&self) -> &Calibration {
        self.executor.calibration()
    }

    /// Output viewport dimensions `(width, height)` in pixels.
    pub fn output_dims(&self) -> (u32, u32) {
        self.executor.output_dims()
    }

    /// Physical-stream-to-logical-camera sampling layout.
    pub fn stream_layout(&self) -> &StreamLayout {
        self.executor.stream_layout()
    }

    /// Physical stream frame dimensions `(width, height)`.
    pub fn source_sizes(&self) -> &[(u32, u32)] {
        self.executor.source_sizes()
    }

    /// Logical camera count consumed by the active projection.
    pub fn camera_count(&self) -> usize {
        self.executor.projection().camera_count()
    }

    /// Number of frames processed so far.
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Shared reference to the GPU context, or `None` on a CPU or custom executor.
    #[cfg(feature = "gpu")]
    pub fn gpu(&self) -> Option<&GpuContext> {
        self.executor.gpu().map(|g| &g.gpu)
    }

    /// Name of the active GPU adapter (panics on a non-GPU executor).
    #[cfg(feature = "gpu")]
    pub fn gpu_name(&self) -> &str {
        self.gpu_exec_ref().gpu.gpu_name()
    }

    /// Baseline 4:2:0 delivery contract (8-bit `Nv12` or 10-bit `P010`) used for alignment
    /// and sink validation.
    ///
    /// On non-GPU sessions using [`DeliveryFormat::Nv12`], frames may be delivered in planar
    /// [`crate::sink::PixelFormat::Yuv420p`] instead of interleaved `Nv12` when every attached
    /// sink opts in via [`OutputSink::prefers_yuv420p`].
    pub fn delivery_format(&self) -> DeliveryFormat {
        self.executor.delivery_format()
    }

    /// Packed frame dimensions delivered to sinks (NV12 rounds down to 4x2 alignment).
    pub fn delivery_dims(&self) -> (u32, u32) {
        let vp = self.executor.viewport_size();
        self.delivery_format().viewport_dims(vp.width, vp.height)
    }

    /// Whether any output sinks are currently attached.
    pub fn has_sinks(&self) -> bool {
        !self.sinks.is_empty()
    }

    /// Connected coverage vertical FOV cap, or `None` before coverage is prepared.
    pub fn coverage_max_fov_degrees(&self) -> Option<f32> {
        self.coverage_motion.as_ref().map(|c| c.cap())
    }

    /// Monotonic revision incremented whenever coverage geometry, readiness, or error state changes.
    ///
    /// Unchanged across pure appearance edits (such as blend width or seam bias), allowing
    /// consumers and [`crate::pose_control::PoseControl`] to skip redundant coverage rebuilds
    /// and pose constraints.
    pub fn coverage_revision(&self) -> u64 {
        self.coverage_revision
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn bump_coverage_revision(&mut self) {
        self.coverage_revision = self.coverage_revision.wrapping_add(1);
    }

    /// Whether pose resolution clamps through the coverage boundary.
    pub fn constrained_look(&self) -> bool {
        self.constrained_look
    }

    /// Enable or disable constrained-look coverage clamping.
    pub fn set_constrained_look(&mut self, enabled: bool) {
        if enabled != self.constrained_look {
            if let Some(c) = &mut self.coverage_motion {
                c.reset();
            }
            self.reset_coverage_clock();
        }
        self.constrained_look = enabled;
    }

    /// Active fixed render-space pose, if any.
    pub fn fixed_pose(&self) -> Option<RenderPose> {
        self.fixed_render_pose
    }

    /// Lock presentation pose resolution to a fixed render-space pose (or clear with `None`).
    pub fn set_fixed_pose(&mut self, pose: Option<RenderPose>) {
        if pose.is_some() {
            self.set_constrained_look(false);
        }
        self.fixed_render_pose = pose;
    }

    /// Whether source YUV uses full range (0-255) rather than limited range (16-235).
    pub fn set_full_range(&mut self, full_range: bool) {
        self.executor.set_full_range(full_range);
    }

    /// Configure source YUV matrix, range, sample storage, and colourimetry.
    pub fn set_source_color(&mut self, color: YuvColor) {
        self.executor.set_source_color(color);
        let matrix = effective_delivery_matrix(color, self.executor.output_color_mode());
        self.delivery_color = delivery_color_for(matrix, self.delivery_format());
    }

    /// Active output colour transfer mode (passthrough or single-pass HDR-to-SDR tone-mapping).
    pub fn output_color_mode(&self) -> OutputColorMode {
        self.executor.output_color_mode()
    }

    /// Configure output colour transfer mode (passthrough or single-pass HDR-to-SDR tone-mapping).
    pub fn set_output_color_mode(&mut self, mode: OutputColorMode) {
        self.executor.set_output_color_mode(mode);
        let matrix = effective_delivery_matrix(self.executor.source_color(), mode);
        self.delivery_color = delivery_color_for(matrix, self.delivery_format());
    }

    /// Active single-pass linear color grade (`ColorGrade::IDENTITY` = disabled).
    ///
    /// In [`ColorGradeMode::Auto`], returns the most recently adapted grade.
    pub fn color_grade(&self) -> ColorGrade {
        self.executor.color_grade()
    }

    /// Configure a fixed single-pass linear color grade dynamically without recreating the session.
    pub fn set_color_grade(&mut self, grade: ColorGrade) -> Result<(), SessionError> {
        self.executor.set_color_grade(grade)?;
        Ok(())
    }

    /// Active single-pass linear color grading mode (`Static` or `Auto`).
    pub fn color_grade_mode(&self) -> ColorGradeMode {
        self.executor.color_grade_mode()
    }

    /// Configure single-pass linear color grading mode (`Static` or `Auto`) dynamically.
    pub fn set_color_grade_mode(&mut self, mode: ColorGradeMode) -> Result<(), SessionError> {
        self.executor.set_color_grade_mode(mode)?;
        Ok(())
    }

    /// Reset temporal history and pending GPU readbacks for adaptive color grading and
    /// dynamic inter-camera color matching (e.g. after timeline seeks).
    pub fn reset_temporal_color(&mut self) {
        self.executor.reset_temporal_color();
    }

    /// Active dynamic inter-camera color matching mode (`Off` or `Auto`).
    pub fn color_match_mode(&self) -> ColorMatchMode {
        self.executor.color_match_mode()
    }

    /// Enable or disable dynamic inter-camera exposure and color matching without recreating the session.
    pub fn set_color_match_mode(&mut self, mode: ColorMatchMode) {
        self.executor.set_color_match_mode(mode);
    }

    /// Configure clockwise source camera rotations (`0`, `90`, `180`, `270` degrees).
    pub fn set_camera_rotations(&mut self, rotations: &[i32]) -> Result<(), SessionError> {
        self.executor.set_camera_rotations(rotations)?;
        Ok(())
    }

    /// Toggle the seam debug overlay line (GPU only; no-op on CPU).
    pub fn set_show_seam_line(&mut self, show: bool) {
        self.executor.set_show_seam_line(show);
    }

    /// Configure CPU delivery rendering quality (`Reference` or `FastRealtime`; no-op on GPU).
    pub fn set_cpu_render_quality(&mut self, quality: CpuRenderQuality) {
        if let Some(cpu) = self.executor.cpu_mut() {
            cpu.set_render_quality(quality);
        }
    }

    /// Configure the CPU delivery worker thread count (`None` = auto, `Some(1)` = inline,
    /// `Some(n)` = `n` total workers; rejects `Some(0)` with an invalid-config error).
    pub fn set_cpu_worker_threads(&mut self, threads: Option<usize>) -> Result<(), SessionError> {
        if threads == Some(0) {
            return Err(
                StitchError::InvalidConfig("worker_threads must be at least 1".into()).into(),
            );
        }
        if let Some(cpu) = self.executor.cpu_mut() {
            cpu.set_worker_threads(threads)?;
        }
        Ok(())
    }

    /// Whether a static non-perspective output chart override is active on the executor.
    pub fn has_output_chart_override(&self) -> bool {
        self.executor.has_output_chart_override()
    }

    /// Override the output chart (`Panini` / `Equirectangular` / `Cylinder`), or `None` for dynamic perspective.
    pub fn set_output_chart_override(
        &mut self,
        chart: Option<crate::projection::SphericalMap>,
    ) -> Result<(), SessionError> {
        if let Some(c) = chart {
            c.validate()
                .map_err(|e| SessionError::Config(e.to_string()))?;
        }
        let was_active = self.executor.has_output_chart_override();
        self.executor.set_output_chart_override(chart)?;
        let active = chart.is_some();
        if active != was_active {
            self.bump_coverage_revision();
        }
        if active {
            self.set_constrained_look(false);
        }
        Ok(())
    }

    /// Attach an output sink with the specified delivery mode and error policy.
    pub fn add_sink(
        &mut self,
        sink: Box<dyn OutputSink>,
        options: SinkOptions,
    ) -> Result<(), SessionError> {
        let (width, height) = self.delivery_dims();
        let descriptor = sinks::validate_sink(
            self.delivery_format(),
            (width, height),
            self.executor.accepts_dmabuf_output(),
            sink.as_ref(),
        )
        .map_err(SessionError::Config)?;
        if self.sinks.is_empty() && !self.retired_sinks.is_empty() {
            let had_unexpired = self.retired_sinks.iter().any(|r| !r.rolling_expired);
            let wave = self
                .retired_sinks
                .drain(..)
                .map(|r| (r.telemetry, r.export_report, r.realtime_over_budget));
            self.telemetry.retire_sink_wave(wave);
            if had_unexpired {
                self.telemetry.reset_rolling_window();
            }
        }
        #[cfg(feature = "gpu")]
        if self.executor.gpu().is_some() {
            self.delivery_delay_frames = crate::gpu::yuv_converter::YuvConverter::LATENCY_FRAMES;
        }
        if let SinkDelivery::Threaded { queue_depth } = options.delivery {
            self.delivery_pool
                .ensure_capacity(queue_depth.saturating_add(4));
        }
        self.sync_sink_windows();
        self.sinks.push(sinks::SinkRunner::from_validated(
            sink,
            descriptor,
            options,
            self.synced_sink_epoch,
        ));
        Ok(())
    }

    /// Set the lookahead depth and retained source-image memory budget in bytes.
    pub fn set_lookahead(&mut self, frames: usize, max_image_bytes: usize) {
        self.lookahead_frames = frames;
        self.active_lookahead_frames = frames;
        self.lookahead_memory_bytes = max_image_bytes;
        self.lookahead_mode = LookaheadMode::Disabled;
        self.telemetry.set_lookahead_mode(LookaheadMode::Disabled);
        #[cfg(feature = "gpu")]
        {
            self.admitted_native_lookahead = None;
        }
    }

    /// Set the lookahead execution policy (`Auto`, `InMemory`, `PacketRing`, or `TwoPass`).
    pub fn set_lookahead_policy(&mut self, policy: LookaheadPolicy) {
        self.lookahead_policy = policy;
        #[cfg(feature = "gpu")]
        {
            self.admitted_native_lookahead = None;
        }
    }

    /// Set the host RAM cap in bytes for [`LookaheadMode::PacketRing`] compressed packet storage.
    pub fn set_packet_ring_budget(&mut self, max_bytes: usize) {
        self.packet_ring_memory_bytes = max_bytes;
    }

    /// Configured lookahead buffer depth in frames (`0` disables lookahead).
    pub fn lookahead_frames(&self) -> usize {
        self.lookahead_frames
    }

    /// Configured lookahead execution policy.
    pub fn lookahead_policy(&self) -> LookaheadPolicy {
        self.lookahead_policy
    }

    /// Active lookahead execution mode resolved by [`Self::prepare_lookahead`] or [`Self::run`].
    pub fn lookahead_mode(&self) -> LookaheadMode {
        self.lookahead_mode
    }

    /// Total fixed pipeline latency in frames (`delivery_delay_frames + active_lookahead_frames`).
    ///
    /// Single source of truth consumed by telemetry, export reports, and audio delay alignment.
    pub fn pipeline_delay_frames(&self) -> u32 {
        self.delivery_delay_frames
            .saturating_add(u32::try_from(self.active_lookahead_frames).unwrap_or(u32::MAX))
    }

    /// Total fixed pipeline latency in milliseconds at the given frame rate (`fps`).
    ///
    /// Returns `0.0` when delay is zero or `fps` is non-positive or non-finite.
    pub fn pipeline_delay_ms(&self, fps: f64) -> f64 {
        let delay = self.pipeline_delay_frames();
        if delay == 0 || !fps.is_finite() || fps <= 0.0 {
            0.0
        } else {
            f64::from(delay) * 1000.0 / fps
        }
    }

    /// Attach a detector, clearing cached detections and capture-time history.
    pub fn set_detector(&mut self, detector: Box<dyn Detector>) {
        self.clear_detection_cache();
        self.telemetry.set_detector(
            detector.name().to_string(),
            detector.execution_provider().to_string(),
        );
        self.detector = Some(detector);
    }

    /// Active detector backend name and execution provider, if attached.
    pub fn detector_info(&self) -> Option<(&str, &str)> {
        self.detector
            .as_deref()
            .map(|d| (d.name(), d.execution_provider()))
    }

    /// Replace the post-inference detection filter and clear cached detections.
    pub fn set_detection_filter(&mut self, filter: Option<Box<dyn DetectionFilter>>) {
        self.clear_detection_cache();
        self.detection_filter = filter;
    }

    /// Set how often detection runs (`1` = every frame; values `< 1` clamp to `1`).
    pub fn set_detection_interval(&mut self, interval: u64) {
        self.detection_interval = interval.max(1);
        self.telemetry
            .set_detection_interval(self.detection_interval);
    }

    /// Current detection interval.
    pub fn detection_interval(&self) -> u64 {
        self.detection_interval
    }

    /// Most recent world-mapped detections.
    pub fn last_detections(&self) -> &[MappedDetection] {
        &self.last_detections
    }

    /// Attach a singleton ball tracker.
    pub fn set_ball_tracker(&mut self, tracker: Box<dyn Tracker>) {
        self.ball_tracker = Some(tracker);
    }

    /// Attach a multi-entity player tracker.
    pub fn set_player_tracker(&mut self, tracker: Box<dyn Tracker>) {
        self.player_tracker = Some(tracker);
    }

    /// Attach a camera panner.
    pub fn set_panner(&mut self, panner: Box<dyn Panner>) {
        self.panner = Some(panner);
    }

    /// Detach the panner while retaining the stored world pose request.
    pub fn clear_panner(&mut self) {
        self.panner = None;
    }

    /// Whether a dynamic camera panner (AI, sweep, or trajectory) is attached.
    pub fn has_panner(&self) -> bool {
        self.panner.is_some()
    }

    /// Attach a structured pipeline event sink.
    pub fn set_event_sink(&mut self, sink: Box<dyn PipelineEventSink>) {
        self.event_sink = Some(sink);
    }

    /// Snapshot of session telemetry, per-sink stats, bottleneck, and health.
    pub fn telemetry_snapshot(&self) -> TelemetrySnapshot {
        let stale_windows = self.synced_sink_epoch != self.telemetry.window_epoch();
        let mut sinks = Vec::with_capacity(self.retired_sinks.len() + self.sinks.len());
        for retired in &self.retired_sinks {
            sinks.push(retired.telemetry.clone());
        }
        sinks.extend(self.sinks.iter().map(sinks::SinkRunner::telemetry));
        if stale_windows {
            for sink in &mut sinks {
                sink.avg_consume_ms = 0.0;
                sink.backpressure_recent = false;
            }
        }
        let delay = self.pipeline_delay_frames();
        self.telemetry.snapshot_for_session(sinks, delay)
    }

    /// Full-session cumulative [`ExportReport`] over every frame processed by this session.
    ///
    /// Unlike [`Self::telemetry_snapshot`] (which uses a 256-frame rolling ring for live
    /// interactive health), `export_report` computes exact full-run counts, means, maxima,
    /// histogram quantiles (`p50`/`p95`/`p99`), and evidence-based parallel bottleneck
    /// classification across the entire export.
    pub fn export_report(&self) -> ExportReport {
        let retired_sinks: Vec<_> = self
            .retired_sinks
            .iter()
            .map(|r| (r.export_report.clone(), r.realtime_over_budget))
            .collect();
        let active_sinks: Vec<_> = self
            .sinks
            .iter()
            .map(sinks::SinkRunner::export_report)
            .collect();
        let delay = self.pipeline_delay_frames();
        #[cfg(all(feature = "gpu", feature = "profiling"))]
        let gpu_timestamps = self
            .executor
            .gpu()
            .and_then(|gpu| gpu.gpu_timestamp_report());
        #[cfg(not(all(feature = "gpu", feature = "profiling")))]
        let gpu_timestamps = None;
        self.telemetry
            .export_report_for_session(retired_sinks, active_sinks, delay, gpu_timestamps)
    }

    pub(super) fn sync_sink_windows(&mut self) {
        let epoch = self.telemetry.window_epoch();
        if self.synced_sink_epoch != epoch {
            self.synced_sink_epoch = epoch;
            for sink in &mut self.sinks {
                sink.reset_rolling_window(epoch);
            }
            for retired in &mut self.retired_sinks {
                retired.telemetry.avg_consume_ms = 0.0;
                retired.telemetry.backpressure_recent = false;
                retired.rolling_expired = true;
            }
        }
    }

    /// Expire rolling encode/backpressure metrics on retired `Finished` sinks once rendering
    /// resumes after `finish_sinks()`, resetting the rolling telemetry window once so stale
    /// pre-finish queue stalls and deadline misses never bleed into resumed preview/recording
    /// while preserving all lifetime counters and the immediate post-`finish_sinks()` snapshot.
    pub(super) fn expire_finished_sinks(&mut self) {
        let mut expired_any = false;
        for retired in &mut self.retired_sinks {
            if retired.telemetry.health == SinkHealth::Finished && !retired.rolling_expired {
                retired.telemetry.avg_consume_ms = 0.0;
                retired.telemetry.backpressure_recent = false;
                retired.rolling_expired = true;
                expired_any = true;
            }
        }
        if expired_any {
            self.telemetry.reset_rolling_window();
            self.sync_sink_windows();
        }
    }

    /// Set the nominal FPS used to compute fixed `pipeline_delay_ms` for manual loops.
    pub fn set_nominal_fps(&mut self, fps: f64) {
        self.telemetry.set_nominal_fps(fps);
        self.sync_sink_windows();
    }

    /// Mutable access to the telemetry collector for backend/encoder/decode labels.
    pub fn telemetry_mut(&mut self) -> &mut TelemetryCollector {
        &mut self.telemetry
    }

    /// Deliver telemetry snapshots every `interval_frames` frames and on finalization.
    pub fn set_telemetry_sink(&mut self, sink: Box<dyn TelemetrySink>, interval_frames: u64) {
        self.telemetry_sink = Some((sink, interval_frames.max(1)));
    }

    /// Flush pending delivery frames, finalize every attached sink, and detach them
    /// while keeping native preview/import caches alive for further interactive recordings.
    pub fn finish_sinks(&mut self) -> Result<(), SessionError> {
        let fin_t0 = Instant::now();
        self.telemetry.freeze_active_run(fin_t0);
        let result = self.drain_and_finish_sinks();
        self.telemetry.add_finalize_elapsed(fin_t0.elapsed());
        self.publish_telemetry(true);
        self.delivery_delay_frames = 0;
        result
    }

    /// Flush pending delivery frames, finalize replay recorders, all sinks and event output, and finish native run state.
    pub fn finish(&mut self) -> Result<(), SessionError> {
        let fin_t0 = Instant::now();
        self.telemetry.freeze_active_run(fin_t0);
        self.clear_stacked_host_recorder();
        #[cfg(feature = "gpu")]
        self.clear_stacked_gpu_recorder();
        #[cfg(feature = "gpu")]
        let native_result = self.executor.gpu_mut().map_or(Ok(()), |e| {
            e.importer.finish_run().map_err(SessionError::ZeroCopy)
        });
        #[cfg(not(feature = "gpu"))]
        let native_result: Result<(), SessionError> = Ok(());

        let sinks_result = self.drain_and_finish_sinks();
        let events = self
            .event_sink
            .as_mut()
            .map(|sink| sink.flush())
            .transpose()
            .map_err(|e| SinkError::Finish {
                reason: format!("event output: {e}"),
            });
        self.telemetry.add_finalize_elapsed(fin_t0.elapsed());
        #[cfg(all(feature = "gpu", feature = "profiling"))]
        if let Some(report) = self
            .executor
            .gpu()
            .and_then(|gpu| gpu.gpu_timestamp_report())
        {
            if let Some(cov) = report.stitch
                && cov.skipped > 0
            {
                tracing::debug!(
                    target: "reco::gpu_timing",
                    attempted = cov.attempted,
                    collected = cov.collected,
                    skipped = cov.skipped,
                    "gpu_stitch_timestamp_coverage"
                );
            }
            if let Some(cov) = report.yuv_convert
                && cov.skipped > 0
            {
                tracing::debug!(
                    target: "reco::gpu_timing",
                    attempted = cov.attempted,
                    collected = cov.collected,
                    skipped = cov.skipped,
                    "gpu_yuv_convert_timestamp_coverage"
                );
            }
        }
        self.publish_telemetry(true);
        if native_result.is_err()
            && let Err(error) = &sinks_result
        {
            log::warn!("sink finalization also failed: {error}");
        }
        native_result?;
        sinks_result?;
        events?;
        Ok(())
    }

    pub(crate) fn clear_detection_cache(&mut self) {
        self.last_detections.clear();
        self.fresh_cameras.clear();
        self.detected_capture_times.clear();
        self.detector_error_throttles.clear();
    }

    pub(super) fn anchor_session_start(&mut self) {
        self.session_start.get_or_insert_with(Instant::now);
    }

    pub(super) fn publish_telemetry(&mut self, final_snapshot: bool) {
        if self.telemetry_sink.as_ref().is_some_and(|(_, interval)| {
            final_snapshot || self.frame_count.is_multiple_of(*interval)
        }) && let Some((mut sink, interval)) = self.telemetry_sink.take()
        {
            sink.on_snapshot(&self.telemetry_snapshot());
            self.telemetry_sink = Some((sink, interval));
        }
    }

    #[cfg(feature = "gpu")]
    pub(super) fn flush_gpu_delivery(&mut self) -> Result<(), SessionError> {
        while let Some(exec) = self.executor.gpu_mut() {
            let pool = &self.delivery_pool;
            let Some(out) = exec.flush_delivery_into(|len| pool.checkout(len))? else {
                break;
            };
            if self.sinks.is_empty() {
                self.delivery_pool.recycle(out.data);
                self.telemetry.record_output_delivered();
                continue;
            }
            let frame = sinks::OwnedOutputFrame {
                data: self.delivery_pool.share(out.data),
                width: out.dims.0,
                height: out.dims.1,
                format: out.format.pixel_format(),
                pts_us: out.pts_us,
            };
            sinks::deliver_owned_frame(&mut self.sinks, &mut self.retired_sinks, &frame)?;
            self.telemetry.record_output_delivered();
        }
        Ok(())
    }

    fn drain_and_finish_sinks(&mut self) -> Result<(), SessionError> {
        #[cfg(not(feature = "gpu"))]
        let delivery_result: Result<(), SessionError> = Ok(());
        #[cfg(feature = "gpu")]
        let delivery_result = self.flush_gpu_delivery();

        let result = sinks::finish_all(
            &mut self.sinks,
            &mut self.retired_sinks,
            self.telemetry.realtime_deadline_period_ms(),
        );
        if delivery_result.is_err() {
            #[cfg(feature = "gpu")]
            if let Some(exec) = self.executor.gpu_mut() {
                exec.discard_delivery();
            }
            if let Err(error) = &result {
                log::warn!("sink finalization also failed: {error}");
            }
        }
        delivery_result?;
        result?;
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(super) fn try_gpu(&self) -> Result<&GpuExecutor, SessionError> {
        self.executor.gpu().ok_or(SessionError::RequiresGpu)
    }

    #[cfg(feature = "gpu")]
    pub(super) fn try_gpu_mut(&mut self) -> Result<&mut GpuExecutor, SessionError> {
        self.executor.gpu_mut().ok_or(SessionError::RequiresGpu)
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_exec(&mut self) -> &mut GpuExecutor {
        self.executor
            .gpu_mut()
            .expect("operation requires the GPU executor")
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_exec_ref(&self) -> &GpuExecutor {
        self.executor
            .gpu()
            .expect("operation requires the GPU executor")
    }
}
