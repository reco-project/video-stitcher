//! Session types, configuration, progress reporting, and unified error enum.

#[cfg(feature = "gpu")]
use crate::calibration::Calibration;
#[cfg(feature = "gpu")]
use crate::gpu::yuv_converter::YuvConvertError;
#[cfg(feature = "gpu")]
use crate::gpu::yuv_stack_packer::{PackerError, StackedAtlas};
#[cfg(feature = "gpu")]
use crate::gpu::{GpuError, OutputFormat};
#[cfg(feature = "gpu")]
use crate::render::PipelineError;
#[cfg(feature = "gpu")]
use crate::render::renderer::InputFormat;
#[cfg(feature = "gpu")]
use crate::render::viewport::ViewportSize;
use crate::sink::SinkError;
use crate::source::SourceError;
use crate::stitch::StitchError;
use thiserror::Error;

pub use crate::lookahead::{LookaheadMode, LookaheadPolicy};

/// Why a frame-processing loop stopped successfully.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunCompletion {
    /// The source ended or the requested frame limit was reached.
    Completed,
    /// The loop observed a cancellation request.
    Cancelled,
}

/// Processing result before pending frames and sinks are finalized.
#[derive(Debug, Clone, Copy)]
pub struct RunResult {
    /// Number of frames processed by the session.
    pub frames_processed: u64,
    /// The stop reason observed by the processing loop.
    pub completion: RunCompletion,
}

/// Compute the frame limit from optional duration and max-frames constraints.
///
/// When both are provided, the stricter (lower) limit wins. Returns [`u64::MAX`]
/// when neither is set. Non-positive `fps` falls back to `30.0`.
pub fn compute_frame_limit(duration_secs: Option<f64>, max_frames: Option<u64>, fps: f64) -> u64 {
    let fps = if fps > 0.0 { fps } else { 30.0 };
    match (duration_secs, max_frames) {
        (Some(dur), Some(mf)) if dur > 0.0 => ((dur * fps) as u64).min(mf),
        (Some(dur), None) if dur > 0.0 => (dur * fps) as u64,
        (_, Some(mf)) => mf,
        _ => u64::MAX,
    }
}

/// GPU configuration for creating a [`Session`](super::Session) via [`Session::with_gpu`](super::Session::with_gpu).
#[derive(Debug)]
#[cfg(feature = "gpu")]
pub struct SessionConfig {
    /// Camera calibration document.
    pub calibration: Calibration,
    /// Output viewport dimensions.
    pub viewport_size: ViewportSize,
    /// Physical-stream-to-logical-camera sampling layout.
    pub stream_layout: crate::source::StreamLayout,
    /// GPU render target format (`Rgb10a2Unorm` selects P010 delivery; others use NV12).
    pub output_format: OutputFormat,
    /// Input pixel format (YUV420P or NV12).
    pub input_format: InputFormat,
}

/// Active processing phase reported in [`FrameProgress`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RunPhase {
    /// Single-pass processing (`lookahead == 0` or in-memory lookahead).
    #[default]
    Standard,
    /// Two-pass lookahead Pass 1: decoding and AI tracking/panning analysis.
    Analyze,
    /// Two-pass lookahead Pass 2: decoding, stitching, and encoding.
    Render,
}

/// Progress information passed to [`ProgressCallback`].
#[derive(Debug, Clone)]
pub struct FrameProgress {
    /// Number of frames completed in the active phase.
    pub frames_completed: u64,
    /// Elapsed wall-clock time since the active phase started.
    pub elapsed: std::time::Duration,
    /// Active processing phase (`Standard`, `Analyze`, or `Render`).
    pub phase: RunPhase,
}

/// Callback for progress reporting during [`Session::run`](super::Session::run).
pub type ProgressCallback = Box<dyn FnMut(&FrameProgress) + Send>;

/// Recorder hook for host-memory stacked replay frames (invoked once per rendered frame).
pub trait StackedReplayHostRecorder: Send {
    /// Record one rendered host [`FrameSet`](crate::source::FrameSet) to the stacked replay output.
    fn record_frame(&mut self, frames: &crate::source::FrameSet);
    /// Best-effort flush of buffered bytes to disk.
    fn flush(&mut self) {}
    /// Finalize the recording when detached or when the session ends.
    fn finish(&mut self) {}
}

/// Recorder hook for the GPU-packed stacked replay path.
#[cfg(feature = "gpu")]
pub trait StackedReplayGpuRecorder: Send {
    /// Receive a packed YUV420P atlas ready from the triple-buffered staging ring.
    fn record_atlas(&mut self, atlas: &StackedAtlas<'_>);
    /// Record an upstream readback/packing error so finalization knows the recording is incomplete.
    fn mark_error(&mut self) {}
    /// Best-effort flush of buffered bytes to disk.
    fn flush(&mut self) {}
    /// Finalize the recording when detached or when the session ends.
    fn finish(&mut self) {}
}

/// Unified error type for [`Session`](super::Session).
///
/// `Clone + Send + Sync` so worker-thread consumers carry typed errors across channels.
#[derive(Debug, Clone, Error)]
pub enum SessionError {
    /// The proposed calibration document is invalid.
    #[error("invalid calibration: {0}")]
    Calibration(#[from] crate::calibration::CalibrationError),
    /// Applying this change requires reconstructing the session and its dependent state.
    #[error("calibration change requires rebuilding the session: {0}")]
    CalibrationRequiresRebuild(&'static str),
    /// Stitch executor construction or rendering error.
    #[error("executor: {0}")]
    Executor(#[from] StitchError),
    /// GPU initialization or readback error.
    #[cfg(feature = "gpu")]
    #[error("GPU: {0}")]
    Gpu(#[from] GpuError),
    /// GPU pipeline error.
    #[cfg(feature = "gpu")]
    #[error("pipeline: {0}")]
    Pipeline(#[from] PipelineError),
    /// GPU delivery conversion or readback error.
    #[cfg(feature = "gpu")]
    #[error("YUV converter: {0}")]
    Delivery(#[from] YuvConvertError),
    /// GPU stacked-replay packer error.
    #[cfg(feature = "gpu")]
    #[error("stacked packer: {0}")]
    StackedPacker(#[from] PackerError),
    /// CPU NV12 conversion error.
    #[error("CPU NV12 conversion: {0}")]
    CpuNv12(#[from] crate::render::nv12_cpu::Nv12CpuError),
    /// Output sink error.
    #[error("sink: {0}")]
    Sink(#[from] SinkError),
    /// Frame source error.
    #[error("source: {0}")]
    Source(#[from] SourceError),
    /// Zero-copy setup or runtime error.
    #[error("zero-copy: {0}")]
    ZeroCopy(String),
    /// Operation requires the GPU executor, but this session runs the CPU executor.
    #[error("operation requires the GPU executor; this session runs the CPU executor")]
    RequiresGpu,
    /// Missing or invalid configuration.
    #[error("config: {0}")]
    Config(String),
}

const _: fn() = || {
    fn assert_clone_send_sync<T: Clone + Send + Sync + 'static>() {}
    assert_clone_send_sync::<SessionError>();
    assert_clone_send_sync::<crate::render::nv12_cpu::Nv12CpuError>();
    assert_clone_send_sync::<SinkError>();
    assert_clone_send_sync::<SourceError>();
    assert_clone_send_sync::<crate::detect::detector::DetectorError>();
};
