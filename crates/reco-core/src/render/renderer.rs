//! GPU input pixel formats and shared video-plane binding helpers.

use crate::gpu::GpuContext;
use thiserror::Error;

pub use reco_interop::format::GpuPixelFormat;

/// Errors from frame upload into GPU plane textures.
#[derive(Debug, Clone, Error)]
pub enum RenderError {
    /// Frame data has wrong size.
    #[error("frame data size mismatch: expected {expected} bytes, got {actual}")]
    FrameSizeMismatch {
        /// Expected tightly packed byte count.
        expected: usize,
        /// Actual supplied byte count.
        actual: usize,
    },
}

/// Input pixel format for the GPU stitching backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputFormat {
    /// YUV420P: three separate R8 textures (Y full-res, U half-res, V half-res).
    Yuv420p,
    /// NV12: Y as R8 (full-res) + interleaved UV as Rg8 (half-res).
    Nv12,
    /// Packed RGBA: a single `Rgba8Unorm` texture at full resolution.
    Rgba,
    /// 10-bit P010: Y as R16Unorm (full-res) + interleaved UV as Rg16Unorm (half-res).
    P010,
}

/// Per-camera video sampling metadata packed into shader uniform flags.
#[derive(Clone, Copy)]
pub(crate) struct VideoSampling {
    pub(crate) format: InputFormat,
    pub(crate) orientation: u32,
    pub(crate) color: super::color::YuvColor,
}

impl VideoSampling {
    pub(crate) fn flags(self, camera: u32, mode: super::color::OutputColorMode) -> [u32; 4] {
        let layout = match self.format {
            InputFormat::Yuv420p => 0u32,
            InputFormat::Nv12 | InputFormat::P010 => 1u32,
            InputFormat::Rgba => 2u32,
        };
        [
            camera,
            layout,
            self.orientation,
            super::color::yuv_flags(self.color, mode),
        ]
    }

    pub(crate) fn extended(self, mode: super::color::OutputColorMode) -> bool {
        self.format != InputFormat::Rgba && super::color::yuv_flags(self.color, mode) != 0
    }
}

/// Convert a clockwise camera rotation in degrees (`0`, `90`, `180`, `270`)
/// into the WGSL `VideoSampling.orientation` code (`0=0°`, `1=180°`, `2=90°`, `3=270°`).
pub(crate) fn rotation_to_orientation(rotation: i32) -> Result<u32, String> {
    match rotation.rem_euclid(360) {
        0 => Ok(0),
        180 => Ok(1),
        90 => Ok(2),
        270 => Ok(3),
        _ => Err(format!("unsupported camera rotation {rotation}°")),
    }
}

pub(crate) fn video_compilation_options(
    extended: bool,
) -> wgpu::PipelineCompilationOptions<'static> {
    wgpu::PipelineCompilationOptions {
        constants: if extended {
            &[("extended_video_color", 1.0)]
        } else {
            &[]
        },
        ..Default::default()
    }
}

pub(crate) fn video_plane(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("video_plane"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// Upload a tightly packed video plane.
pub(crate) fn write_video_plane(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    data: &[u8],
    row_bytes: u32,
) {
    gpu.queue().write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row_bytes),
            rows_per_image: Some(texture.height()),
        },
        texture.size(),
    );
}

pub(crate) fn video_texture_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let texture_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("texture_layout"),
        entries: &[
            texture_entry(0),
            texture_entry(1),
            texture_entry(2),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

pub(crate) fn video_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("video_sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

pub(crate) fn video_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    [y, u, v]: [&wgpu::TextureView; 3],
    label: &str,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(y),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(u),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(v),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}
