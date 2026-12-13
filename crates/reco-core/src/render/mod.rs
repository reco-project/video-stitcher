//! Rendering subsystem: GPU pipeline, scene geometry, viewport, and frame planes.
//!
//! Groups the modules responsible for turning decoded video frames into a
//! stitched panoramic output on the GPU. The `planes` and `viewport` value types also serve the CPU stitch path and remain available without the `gpu` feature.

pub mod color;
pub mod nv12_cpu;
#[cfg(feature = "gpu")]
pub mod pipeline;
pub mod planes;
#[cfg(feature = "gpu")]
pub(crate) mod preview;
#[cfg(feature = "gpu")]
pub mod renderer;
pub mod viewport;

/// Projection-specific uniform & draw layout for a fullscreen GPU composite.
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
    fn strip_srgb_converts_known_formats() {
        assert_eq!(
            strip_srgb(wgpu::TextureFormat::Rgba8UnormSrgb),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        assert_eq!(
            strip_srgb(wgpu::TextureFormat::Bgra8UnormSrgb),
            wgpu::TextureFormat::Bgra8Unorm,
        );
    }

    #[test]
    fn strip_srgb_passes_through_non_srgb() {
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
