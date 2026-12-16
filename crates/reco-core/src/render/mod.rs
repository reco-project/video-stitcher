//! Rendering subsystem: pixel formats, color conversion, viewport, and frame planes.

pub(crate) mod adaptive_color;
pub mod color;
pub mod color_match;
pub mod nv12_cpu;
pub mod planes;
#[cfg(feature = "gpu")]
pub mod renderer;
pub mod viewport;

/// Convert a clockwise camera rotation in degrees (`0`, `90`, `180`, `270`)
/// into the shared orientation code (`0=0°`, `1=180°`, `2=90°`, `3=270°`).
/// SYNC_WITH: `shaders/video_sampling.wgsl` `orient_uv`.
pub(crate) fn rotation_to_orientation(rotation: i32) -> Result<u32, String> {
    match rotation.rem_euclid(360) {
        0 => Ok(0),
        180 => Ok(1),
        90 => Ok(2),
        270 => Ok(3),
        _ => Err(format!("unsupported camera rotation {rotation}°")),
    }
}

/// Convert a shared orientation code (`0=0°`, `1=180°`, `2=90°`, `3=270°`)
/// back to a clockwise rotation in degrees.
#[inline]
pub(crate) const fn orientation_to_rotation(orientation: u32) -> i32 {
    match orientation {
        1 => 180,
        2 => 90,
        3 => 270,
        _ => 0,
    }
}

/// Displayed stream dimensions after applying an orientation code (`0=0°`, `1=180°`, `2=90°`, `3=270°`).
#[inline]
pub(crate) fn displayed_stream_size((w, h): (u32, u32), orientation: u32) -> (u32, u32) {
    if orientation == 2 || orientation == 3 {
        (h, w)
    } else {
        (w, h)
    }
}

/// Validate per-stream clockwise camera rotations against `layout` and return one orientation code per stream.
pub(crate) fn validate_camera_rotations(
    layout: &crate::source::StreamLayout,
    rotations: &[i32],
    subsampled: bool,
) -> Result<Vec<u32>, String> {
    let codes: Vec<u32> = rotations
        .iter()
        .map(|&deg| rotation_to_orientation(deg))
        .collect::<Result<_, _>>()?;
    for (cam, binding) in layout.cameras.iter().enumerate() {
        if let Some(rect) = binding.rect {
            let ori = codes.get(binding.stream).copied().unwrap_or(0);
            if (ori == 2 || ori == 3)
                && let Some(&(w, h)) = layout.stream_sizes.get(binding.stream)
                && w != h
            {
                rect.validate((h, w), subsampled).map_err(|e| {
                    format!(
                        "camera {cam} tile incompatible with rotated stream {} ({h}x{w}): {e}",
                        binding.stream
                    )
                })?;
            }
        }
    }
    Ok((0..layout.stream_sizes.len())
        .map(|i| codes.get(i).copied().unwrap_or(0))
        .collect())
}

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
