//! Rendering subsystem: pixel formats, color conversion, viewport, and frame planes.
//!
//! `color`, `nv12_cpu`, `planes`, and `viewport` remain available without the `gpu` feature.

pub mod color;
pub mod nv12_cpu;
pub mod planes;
#[cfg(feature = "gpu")]
pub mod renderer;
pub mod viewport;

/// Errors from GPU pipeline setup, frame validation, and rendering.
///
/// `Clone + Send + Sync` so consumers posting results to worker threads can
/// carry the typed error.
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

/// Projection-specific uniform and draw layout for a fullscreen GPU composite.
#[cfg(feature = "gpu")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuPass {
    /// `N in [1..4]` concentric `SO(3)` cameras composited via weighted Voronoi.
    CameraRig,
    /// Single fullscreen mono spherical input (`Panini`, `Equirectangular`, `Cylinder`).
    MonoSurface,
}

/// Shader and draw configuration supplied by a projection.
#[cfg(feature = "gpu")]
#[derive(Clone, Copy)]
pub(crate) struct GpuProgram {
    /// WGSL source, compiled at pipeline creation.
    pub wgsl: &'static str,
    /// Vertex entry point in `wgsl`.
    pub vs_entry: &'static str,
    /// Fragment entry point in `wgsl`.
    pub fs_entry: &'static str,
    /// Blend state for the composite draws (the GPU dual of the CPU
    /// side's `BlendRule` ordering).
    pub blend: wgpu::BlendState,
    /// Geometry, camera resources and uniform layout consumed by this program.
    pub pass: GpuPass,
}

/// Strip sRGB encoding from a texture format.
///
/// The stitch shader writes the source's nonlinear R'G'B' values directly.
/// An sRGB-format render attachment would apply another transfer function.
/// Returns the equivalent UNORM format for surface creation.
#[cfg(feature = "gpu")]
pub fn strip_srgb(format: wgpu::TextureFormat) -> wgpu::TextureFormat {
    match format {
        wgpu::TextureFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8Unorm,
        other => other,
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::strip_srgb;

    #[test]
    fn strip_srgb_converts_known_formats_and_preserves_others() {
        assert_eq!(
            strip_srgb(wgpu::TextureFormat::Rgba8UnormSrgb),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        assert_eq!(
            strip_srgb(wgpu::TextureFormat::Bgra8UnormSrgb),
            wgpu::TextureFormat::Bgra8Unorm,
        );
        assert_eq!(
            strip_srgb(wgpu::TextureFormat::Rgba8Unorm),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        assert_eq!(
            strip_srgb(wgpu::TextureFormat::Rgba16Float),
            wgpu::TextureFormat::Rgba16Float,
        );
    }
}
