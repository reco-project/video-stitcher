//! Pure types and traits extracted from the `core` module.
//!
//! Houses error types and the GPU recorder trait that decouples
//! reco-core from I/O implementations.

use thiserror::Error;

#[cfg(feature = "gpu")]
use crate::gpu::GpuError;
#[cfg(feature = "gpu")]
use crate::gpu::yuv_stack_packer::{PackerError, StackedAtlas};
#[cfg(feature = "gpu")]
use crate::render::pipeline::PipelineError;
use crate::stitch::StitchError;

/// Errors from [`super::StitchCore`]. `Clone + Send + Sync` so consumers
/// posting render results to worker-thread channels carry the typed
/// error instead of stringifying at the boundary.
#[derive(Debug, Clone, Error)]
pub enum StitchCoreError {
    /// The proposed calibration document is invalid.
    #[error("invalid calibration: {0}")]
    Calibration(#[from] crate::calibration::CalibrationError),
    /// Applying this change requires reconstructing the engine and its dependent state.
    #[error("calibration change requires rebuilding the engine: {0}")]
    CalibrationRequiresRebuild(&'static str),
    /// Executor construction or stitch error. The `From` impl lets
    /// consumers `?` a `GpuExecutor` (with the `gpu` feature)
    /// build straight into the engine's error type.
    #[error("executor: {0}")]
    Executor(#[from] StitchError),
    /// GPU pipeline error (upload, render, or state mismatch).
    #[cfg(feature = "gpu")]
    #[error("pipeline: {0}")]
    Pipeline(#[from] PipelineError),
    /// Readback staging / mapping error.
    #[cfg(feature = "gpu")]
    #[error("readback: {0}")]
    Readback(#[from] GpuError),
    /// GPU packed delivery conversion or readback error.
    #[cfg(feature = "gpu")]
    #[error("delivery: {0}")]
    Delivery(#[from] crate::gpu::yuv_converter::YuvConvertError),
    /// Caller-facing configuration error (e.g. unsupported combination).
    #[error("config: {0}")]
    Config(String),
    /// The operation needs the GPU executor (streaming render,
    /// zero-copy import, GPU readback) but the engine is running the
    /// CPU executor. Route through the byte submit paths instead.
    #[error("operation requires the GPU executor; this engine runs the CPU executor")]
    RequiresGpu,
    /// GPU stacked-replay packer error (shader pipeline build, dim check).
    #[cfg(feature = "gpu")]
    #[error("stacked packer: {0}")]
    StackedPacker(#[from] PackerError),
}

/// Recorder hook for the GPU-pack replay path.
///
/// The GPU-pack path is chosen by
/// [`super::StitchCore::enable_gpu_stacked_replay`] when the source frames
/// are already on the GPU: the pack shader reads the renderer's
/// YUV textures into a tiled atlas and reads back a single
/// YUV420P buffer via a triple-buffered staging ring. Consumers
/// receive that buffer here, two frames after the submit that
/// produced it.
///
/// Early submits during the warm-up (first two frames) produce no
/// `record_atlas` call at all. GPU replay packing is enabled explicitly
/// per session via [`super::StitchCore::enable_gpu_stacked_replay`].
///
/// # Thread safety
///
/// Owned by `StitchCore` on the render thread; `Send` is enough.
#[cfg(feature = "gpu")]
pub trait StackedReplayGpuRecorder: Send {
    /// Receive a packed YUV420P atlas. The bytes live in
    /// `atlas.y / u / v`; dimensions are `atlas.width x atlas.height`
    /// (Y-plane). Called at most once per `submit_frame` call,
    /// and only when the triple-buffer produces a ready slot.
    fn record_atlas(&mut self, atlas: &StackedAtlas);
    /// Best-effort push buffered bytes to disk.
    fn flush(&mut self) {}
    /// Finalize the recording. Called when the session ends.
    fn finish(&mut self) {}
}
