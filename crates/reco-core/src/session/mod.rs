//! High-level stitching session.
//!
//! [`StitchSession`] is the pull-loop orchestrator over the engine:
//! it renders stitched panoramic frames and fans them out to the
//! attached [`OutputSink`](crate::sink::OutputSink)s (encoders,
//! snapshots, streams). This keeps delivery orchestration inside
//! `reco-core` so that every consumer (CLI, GUI, OBS plugin, cloud
//! worker) gets the same optimized frame loop without duplicating
//! pipeline plumbing.
//!
//! ## Two-level API
//!
//! - [`StitchSession::render_frame`] - render one frame and deliver
//!   it to the sinks. Use this for interactive/GUI applications or
//!   when the caller controls the frame loop (e.g. zero-copy GPU
//!   decode).
//!
//! - [`StitchSession::run`] - batch-process an entire `FrameSource`
//!   into the sinks, with optional progress reporting and interrupt
//!   support. Use this for CLI batch encoding.

/// Sink attachment options and delivery fan-out.
pub mod sinks;
/// Session type definitions, error types, and builder.
pub mod types;

/// Detection dispatch entry points (detect_and_update_world_pose_* variants).
mod detection_dispatch;
/// Lookahead frame buffer for temporal-aware processing.
pub(crate) mod frame_buffer;
/// Per-frame render and encode methods (step, render_frame, submit_render_output).
mod frame_processing;
/// Batch processing entry points (run, run_immediate).
mod run_loop;
/// Configuration wiring (set/clear/attach methods).
mod wiring;

#[cfg(test)]
mod tests;

pub use sinks::{SinkDelivery, SinkErrorPolicy, SinkOptions};

use crate::core::StitchCore;
#[cfg(feature = "gpu")]
use crate::core::types::StitchCoreError;
#[cfg(feature = "gpu")]
use crate::gpu::{GpuContext, OutputFormat};
#[cfg(feature = "gpu")]
use crate::render::renderer::InputFormat;
use crate::stitch::Executor;
#[cfg(feature = "gpu")]
use crate::stitch::{GpuExecutor, GpuExecutorConfig};

use types::SessionError;
#[cfg(feature = "gpu")]
use types::{SessionConfig, StitchSessionBuilder};

/// A high-level stitching session: a pull-loop orchestrator over the
/// engine, adding frame buffering, sink fan-out, and telemetry.
///
/// Created once per encoding job or application lifetime. Call
/// [`add_sink`](Self::add_sink) to attach output sinks before
/// rendering, then use [`render_frame`](Self::render_frame)
/// for per-frame control or [`run`](Self::run) for batch processing.
/// Call [`finish`](Self::finish) to flush the last frame and finalize
/// every sink.
pub struct StitchSession {
    /// Attached output sinks in delivery order. Drop them before the core so
    /// threaded sinks finish and release their outputs before engine teardown.
    pub(crate) sinks: Vec<sinks::AttachedSink>,
    /// The canonical push-first engine. Owns the render substrate,
    /// readback staging, coverage boundary, and the single AI stack
    /// (detector, trackers, panner, event sink). The session is the
    /// pull-loop orchestrator over it: frame buffering, sink
    /// fan-out, telemetry, progress.
    pub(crate) core: StitchCore,
    /// Reused software RGBA-to-NV12 conversion storage, empty on GPU sessions.
    pub(crate) cpu_nv12: Vec<u8>,
    /// Number of lookahead frames (0 = disabled).
    pub(crate) lookahead_frames: usize,
    /// Lookahead frames active on the most recent processing path (`0` for immediate/manual renders).
    pub(crate) active_lookahead_frames: usize,
    pub(crate) lookahead_memory_bytes: usize,
    pub(crate) frame_count: u64,
    pub(crate) telemetry: crate::telemetry::TelemetryCollector,
    telemetry_sink: Option<(Box<dyn crate::telemetry::TelemetrySink>, u64)>,
    /// Final telemetry snapshots of detached or finalized sinks in the current recording cycle.
    pub(crate) retired_sinks: Vec<crate::telemetry::SinkTelemetry>,
    /// Fixed delivery-ring latency in frames (`0` on CPU, `2` on GPU packed delivery).
    pub(crate) delivery_delay_frames: u32,
    /// VRAM pool slot for the frame currently being rendered
    /// (buffered lookahead path; the pool itself lives on the
    /// GPU executor).
    #[cfg(feature = "gpu")]
    pub(crate) current_vram_slot: Option<usize>,

    /// Camera rotation from stream metadata, populated by
    /// [`configure_from_source`](Self::configure_from_source).
    /// Used to tell the GPU detector to flip frames during preprocessing.
    #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
    pub(crate) left_rotation: i32,
    /// Right camera rotation from stream metadata.
    #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
    pub(crate) right_rotation: i32,
    delivery_color: crate::render::color::YuvColor,
    /// GPU pixel format (NV12 or P010) for D3D11VA staging pool creation.
    #[cfg(feature = "gpu")]
    pub(crate) gpu_pixel_format: crate::render::renderer::GpuPixelFormat,
}

impl StitchSession {
    /// Create a builder for configuring and constructing a session.
    #[cfg(feature = "gpu")]
    pub fn builder() -> StitchSessionBuilder {
        StitchSessionBuilder {
            calibration: None,
            viewport_size: None,
            source_sizes: None,
            output_format: OutputFormat::Rgba8Unorm,
            input_format: InputFormat::Yuv420p,
            gpu: None,
            sinks: Vec::new(),
            detector: None,
            detection_interval: 1,
        }
    }

    /// Create a new session, initializing the GPU automatically.
    #[cfg(feature = "gpu")]
    pub async fn new(config: SessionConfig) -> Result<Self, SessionError> {
        let gpu = GpuContext::new().await?;
        Self::with_gpu(gpu, config)
    }

    /// Create a session with an existing GPU context.
    ///
    /// Use this when the caller needs to control GPU selection (e.g.
    /// for zero-copy decode where the GPU must match the CUDA device).
    #[cfg(feature = "gpu")]
    pub fn with_gpu(gpu: GpuContext, config: SessionConfig) -> Result<Self, SessionError> {
        // The executor owns the pipeline + projection + packed delivery;
        // the core layers readback + coverage on top. The session
        // layers on sink delivery, lookahead, and the per-platform
        // frame dispatch.
        //
        // Source rotation is applied automatically by `configure_from_source()`
        // in `run()` for GPU-resident sources (and in the decoder for CPU sources).
        let executor = GpuExecutor::new(
            gpu,
            GpuExecutorConfig {
                calibration: config.calibration,
                viewport_size: config.viewport_size,
                source_sizes: config.source_sizes,
                input_format: config.input_format,
                output_format: config.output_format.into(),
                full_range: false,
            },
        )
        .map_err(StitchCoreError::from)?;
        Self::with_executor(Executor::Gpu(Box::new(executor)))
    }

    /// Create a session over an already-configured executor.
    ///
    /// A [`CpuExecutor`](crate::stitch::CpuExecutor) uses software rendering
    /// in the shared frame loop without the `gpu` feature or a GPU context.
    /// GPU constructors and resident-frame entry points require the `gpu`
    /// feature; GPU-only methods panic on a CPU executor.
    ///
    /// ```
    /// use reco_core::{calibration::Calibration, render::viewport::ViewportSize};
    /// use reco_core::{session::StitchSession, stitch::{CpuExecutor, Executor}};
    ///
    /// fn cpu_session(calibration: Calibration) -> Result<StitchSession, Box<dyn std::error::Error>> {
    ///     let source_sizes = vec![(1920, 1080); calibration.projection.camera_count()];
    ///     let executor = CpuExecutor::new(
    ///         calibration, ViewportSize { width: 640, height: 360 }, source_sizes, false,
    ///     )?;
    ///     Ok(StitchSession::with_executor(Executor::Cpu(Box::new(executor)))?)
    /// }
    /// ```
    pub fn with_executor(executor: Executor) -> Result<Self, SessionError> {
        let core = StitchCore::new(executor)?;

        Ok(Self {
            sinks: Vec::new(),
            core,
            cpu_nv12: Vec::new(),
            lookahead_frames: 0,
            active_lookahead_frames: 0,
            lookahead_memory_bytes: 0,
            frame_count: 0,
            telemetry: crate::telemetry::TelemetryCollector::new(),
            telemetry_sink: None,
            retired_sinks: Vec::new(),
            delivery_delay_frames: 0,
            #[cfg(feature = "gpu")]
            current_vram_slot: None,
            #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
            left_rotation: 0,
            #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
            right_rotation: 0,
            delivery_color: Default::default(),
            #[cfg(feature = "gpu")]
            gpu_pixel_format: crate::render::renderer::GpuPixelFormat::Nv12,
        })
    }

    /// Number of frames processed so far.
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Borrow the underlying [`StitchCore`]. Useful for consumers that
    /// want to reach through to the push-first API
    /// (`submit_frame_*`, replay buffer, etc.) without giving up the
    /// session's encode-loop features.
    pub fn core(&self) -> &StitchCore {
        &self.core
    }

    /// Mutable borrow of the underlying [`StitchCore`].
    pub fn core_mut(&mut self) -> &mut StitchCore {
        &mut self.core
    }

    /// GPU-only entry points use the executor's resident-frame surface.
    /// The shared batch loop dispatches CPU frames without calling this.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_exec(&mut self) -> &mut GpuExecutor {
        self.core
            .executor
            .gpu_mut()
            .expect("the streaming session runs on the GPU executor")
    }

    /// Shared-reference sibling of [`Self::gpu_exec`].
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_exec_ref(&self) -> &GpuExecutor {
        self.core
            .executor
            .gpu()
            .expect("the streaming session runs on the GPU executor")
    }

    /// Shared reference to the GPU context, for consumers that create
    /// auxiliary resources on the session's device (demosaic kernels,
    /// preview textures). Panics on a CPU-executor session - use
    /// [`DetectionTarget::gpu`](crate::detect::DetectionTarget::gpu)
    /// for executor-agnostic access.
    #[cfg(feature = "gpu")]
    pub fn gpu(&self) -> &GpuContext {
        self.gpu_exec_ref().pipeline.gpu()
    }

    /// Packed CPU format delivered to all attached sinks.
    ///
    /// Delivery uses limited range and the configured source matrix.
    pub fn delivery_format(&self) -> crate::sink::DeliveryFormat {
        self.core.delivery_format()
    }

    /// Dimensions of the packed frame delivered to sinks.
    ///
    /// NV12 rounds down to a width divisible by four and an even height.
    /// P010 uses the configured even viewport dimensions.
    pub fn delivery_dims(&self) -> (u32, u32) {
        let vp = self.core.executor.viewport_size();
        self.delivery_format().viewport_dims(vp.width, vp.height)
    }

    /// The name of the GPU this session is running on.
    #[cfg(feature = "gpu")]
    pub fn gpu_name(&self) -> &str {
        self.gpu().gpu_name()
    }

    /// Snapshot of the session's telemetry, including per-sink health,
    /// overlapped worker timings, bottleneck classification, and fixed `pipeline_delay_ms`.
    pub fn telemetry_snapshot(&self) -> crate::telemetry::TelemetrySnapshot {
        let mut sinks = Vec::with_capacity(self.retired_sinks.len() + self.sinks.len());
        sinks.extend(self.retired_sinks.iter().cloned());
        sinks.extend(self.sinks.iter().map(sinks::AttachedSink::telemetry));
        let pipeline_delay_frames = self
            .delivery_delay_frames
            .saturating_add(u32::try_from(self.active_lookahead_frames).unwrap_or(u32::MAX));
        self.telemetry
            .snapshot_for_session(sinks, pipeline_delay_frames)
    }

    /// Set the nominal frame rate used to compute fixed `pipeline_delay_ms` for manual loops.
    /// Batch [`Self::run`] configures this automatically from `source.info().fps`.
    pub fn set_nominal_fps(&mut self, fps: f64) {
        self.telemetry.set_nominal_fps(fps);
    }

    /// Mutable reference to the telemetry collector.
    pub fn telemetry_mut(&mut self) -> &mut crate::telemetry::TelemetryCollector {
        &mut self.telemetry
    }

    /// Deliver the same enriched snapshot as polling every `interval_frames` submitted frames and after sink finalization.
    pub fn set_telemetry_sink(
        &mut self,
        sink: Box<dyn crate::telemetry::TelemetrySink>,
        interval_frames: u64,
    ) {
        self.telemetry_sink = Some((sink, interval_frames.max(1)));
    }

    fn publish_telemetry(&mut self, final_snapshot: bool) {
        if self.telemetry_sink.as_ref().is_some_and(|(_, interval)| {
            final_snapshot || self.frame_count.is_multiple_of(*interval)
        }) && let Some((mut sink, interval)) = self.telemetry_sink.take()
        {
            sink.on_snapshot(&self.telemetry_snapshot());
            self.telemetry_sink = Some((sink, interval));
        }
    }

    /// Whether any output sinks are currently attached to this session.
    pub fn has_sinks(&self) -> bool {
        !self.sinks.is_empty()
    }

    fn drain_and_finish_sinks(&mut self) -> Result<(), SessionError> {
        #[cfg(not(feature = "gpu"))]
        let delivery_result: Result<(), SessionError> = Ok(());
        #[cfg(feature = "gpu")]
        let delivery_result = (|| -> Result<(), SessionError> {
            while let Some(exec) = self.core.executor.gpu_mut() {
                let Some(frame) = exec.flush_delivery()? else {
                    break;
                };
                sinks::deliver_frame(&mut self.sinks, &mut self.retired_sinks, frame)?;
            }
            Ok(())
        })();

        let result = sinks::finish_all(&mut self.sinks, &mut self.retired_sinks);
        // Finalize every attached sink even when pending delivery failed,
        // and discard any undrained GPU delivery frames so a subsequent
        // recording on this session cannot inherit stale images or timestamps.
        if delivery_result.is_err() {
            #[cfg(feature = "gpu")]
            if let Some(exec) = self.core.executor.gpu_mut() {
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

    /// Flush any pending delivery frames, finalize every attached sink, and detach them.
    ///
    /// Unlike [`Self::finish`], this keeps the session and any native preview/import caches
    /// live so interactive preview sessions can start and stop multiple recordings on the
    /// same open source.
    pub fn finish_sinks(&mut self) -> Result<(), SessionError> {
        let result = self.drain_and_finish_sinks();
        self.publish_telemetry(true);
        self.delivery_delay_frames = 0;
        result
    }

    /// Flush any pending delivery frames and finalize every sink.
    ///
    /// The GPU arm's packed delivery is triple-buffered, so its last two
    /// frames are drained here and fanned out to the attached sinks;
    /// the CPU arm delivers synchronously and has nothing pending.
    /// Then calls
    /// [`OutputSink::finish`](crate::sink::OutputSink::finish) on each
    /// sink in attach order. Must be called after the frame loop ends.
    pub fn finish(&mut self) -> Result<(), SessionError> {
        #[cfg(feature = "gpu")]
        let native_result = if let Some(exec) = self.core.executor.gpu_mut() {
            exec.finish_native_run().map_err(SessionError::ZeroCopy)
        } else {
            Ok(())
        };
        #[cfg(not(feature = "gpu"))]
        let native_result: Result<(), SessionError> = Ok(());

        let sinks_result = self.drain_and_finish_sinks();
        let events = self
            .core
            .event_sink
            .as_mut()
            .map(|sink| sink.flush())
            .transpose()
            .map_err(|e| crate::sink::SinkError::Finish {
                reason: format!("event output: {e}"),
            });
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
}

impl crate::detect::DetectionTarget for StitchSession {
    fn set_detection_filter(&mut self, filter: Option<Box<dyn crate::detect::DetectionFilter>>) {
        self.core.set_detection_filter(filter);
    }
    fn set_detector(&mut self, detector: Box<dyn crate::detect::detector::Detector>) {
        self.set_detector(detector);
    }
    fn set_detection_interval(&mut self, interval: u64) {
        self.set_detection_interval(interval);
    }
    fn set_ball_tracker(&mut self, tracker: Box<dyn crate::detect::tracker::Tracker>) {
        self.set_ball_tracker(tracker);
    }
    fn set_player_tracker(&mut self, tracker: Box<dyn crate::detect::tracker::Tracker>) {
        self.set_player_tracker(tracker);
    }
    fn set_panner(&mut self, panner: Box<dyn crate::detect::panner::Panner>) {
        self.set_panner(panner);
    }
    fn source_sizes(&self) -> &[(u32, u32)] {
        self.core.source_sizes()
    }
    #[cfg(feature = "gpu")]
    fn gpu(&self) -> Option<&crate::gpu::GpuContext> {
        self.core.executor.gpu().map(|g| g.pipeline.gpu())
    }
}
