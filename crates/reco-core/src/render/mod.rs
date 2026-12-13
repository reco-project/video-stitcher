//! Rendering subsystem: pixel formats, color conversion, viewport, and frame planes.

pub mod color;
pub mod nv12_cpu;
pub mod planes;
#[cfg(feature = "gpu")]
pub mod renderer;
pub mod viewport;

/// Errors from GPU pipeline setup, frame validation, and rendering.
#[cfg(feature = "gpu")]
#[derive(Debug, Clone, thiserror::Error)]
pub enum PipelineError {
    /// GPU initialization or readback failed.
    #[error("GPU error: {0}")]
    Gpu(#[from] crate::gpu::GpuError),
    /// The calibration document is invalid.
    #[error("invalid calibration: {0}")]
    Calibration(#[from] crate::calibration::CalibrationError),
    /// Frame upload or render error.
    #[error("render error: {0}")]
    Render(#[from] renderer::RenderError),
    /// Wrong FrameSet variant for this render method.
    #[error("unsupported frame variant: {reason}")]
    UnsupportedFrameVariant {
        /// Description of the mismatch.
        reason: &'static str,
    },
    /// Invalid configuration or frame/target dimensions.
    #[error("invalid config: {reason}")]
    InvalidConfig {
        /// What is wrong.
        reason: String,
    },
}

#[cfg(feature = "gpu")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuPass {
    CameraRig,
    MonoSurface,
}

#[cfg(feature = "gpu")]
#[derive(Clone, Copy)]
pub(crate) struct GpuProgram {
    pub wgsl: &'static str,
    pub vs_entry: &'static str,
    pub fs_entry: &'static str,
    pub blend: wgpu::BlendState,
    pub pass: GpuPass,
}

/// Strip sRGB encoding from a texture format to obtain the equivalent UNORM format.
#[cfg(feature = "gpu")]
pub fn strip_srgb(format: wgpu::TextureFormat) -> wgpu::TextureFormat {
    match format {
        wgpu::TextureFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8Unorm,
        other => other,
    }
}
