//! wgpu compute shader for detection and framing preprocessing.
//!
//! Converts NV12/P010 texture views into a float32 CHW tensor ready for
//! host-input inference. Applies authoritative [`YuvColor`] (matrix, range, and
//! P010 sample scaling), supports rectangular letterbox or stretch resize, and
//! configurable channel normalization.

use crate::preprocess::geometry::{ImageTransform, NormalizeMode, ResizeMode};
use reco_core::detect::detector::DetectorError;
use reco_core::gpu::GpuContext;
use reco_core::render::color::{YuvColor, YuvMatrix, YuvSampleFormat};
use std::borrow::Cow;

#[cfg(test)]
mod tests;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    pad_x: u32,
    pad_y: u32,
    content_w: u32,
    content_h: u32,
    scale_x: f32,
    scale_y: f32,
    flip180: u32,
    _pad_align: u32,
    y_black: f32,
    uv_neutral: f32,
    y_scale: f32,
    c_scale: f32,
    m_r_cr: f32,
    m_g_cb: f32,
    m_g_cr: f32,
    m_b_cb: f32,
    norm_scale: [f32; 3],
    _pad0: f32,
    norm_bias: [f32; 3],
    _pad1: f32,
    pad_rgb: [f32; 3],
    _pad2: f32,
}

fn color_uniforms(color: YuvColor) -> (f32, f32, f32, f32, [f32; 4]) {
    let (black, neutral, y_scale, c_scale) = match (color.samples, color.full_range) {
        (YuvSampleFormat::Unorm8, false) => {
            (16.0 / 255.0, 128.0 / 255.0, 255.0 / 219.0, 255.0 / 224.0)
        }
        (YuvSampleFormat::Unorm8, true) => (0.0, 128.0 / 255.0, 1.0, 1.0),
        (YuvSampleFormat::P010, full) => {
            let codes_per_unorm = 65535.0_f64 / 64.0;
            let neutral = (512.0 / codes_per_unorm) as f32;
            if full {
                (
                    0.0,
                    neutral,
                    (codes_per_unorm / 1023.0) as f32,
                    (codes_per_unorm / 1023.0) as f32,
                )
            } else {
                (
                    (64.0 / codes_per_unorm) as f32,
                    neutral,
                    (codes_per_unorm / 876.0) as f32,
                    (codes_per_unorm / 896.0) as f32,
                )
            }
        }
    };
    let matrix = match color.matrix {
        YuvMatrix::Bt709 => [1.5748, 0.1873, 0.4681, 1.8556],
        YuvMatrix::Bt2020Ncl => [1.4746, 0.16455312, 0.57135314, 1.8814],
        YuvMatrix::Bt601 => [1.402, 0.3441363, 0.7141363, 1.772],
    };
    (black, neutral, y_scale, c_scale, matrix)
}

fn norm_uniforms(mode: NormalizeMode) -> ([f32; 3], [f32; 3]) {
    match mode {
        NormalizeMode::Scale01 => ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
        NormalizeMode::ImageNet => (
            [
                1.0 / NormalizeMode::IMAGENET_STD[0],
                1.0 / NormalizeMode::IMAGENET_STD[1],
                1.0 / NormalizeMode::IMAGENET_STD[2],
            ],
            [
                -NormalizeMode::IMAGENET_MEAN[0] / NormalizeMode::IMAGENET_STD[0],
                -NormalizeMode::IMAGENET_MEAN[1] / NormalizeMode::IMAGENET_STD[1],
                -NormalizeMode::IMAGENET_MEAN[2] / NormalizeMode::IMAGENET_STD[2],
            ],
        ),
        NormalizeMode::Raw255 => ([255.0, 255.0, 255.0], [0.0, 0.0, 0.0]),
    }
}

const SHADER: &str = r#"
struct Uniforms {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    pad_x: u32,
    pad_y: u32,
    content_w: u32,
    content_h: u32,
    scale_x: f32,
    scale_y: f32,
    flip180: u32,
    _pad_align: u32,
    y_black: f32,
    uv_neutral: f32,
    y_scale: f32,
    c_scale: f32,
    m_r_cr: f32,
    m_g_cb: f32,
    m_g_cr: f32,
    m_b_cb: f32,
    norm_scale: vec3<f32>,
    _pad0: f32,
    norm_bias: vec3<f32>,
    _pad1: f32,
    pad_rgb: vec3<f32>,
    _pad2: f32,
}

@group(0) @binding(0) var y_tex: texture_2d<f32>;
@group(0) @binding(1) var uv_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> u: Uniforms;
@group(0) @binding(4) var bilinear_sampler: sampler;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    if (ox >= u.dst_w || oy >= u.dst_h) {
        return;
    }

    let hw = u.dst_w * u.dst_h;
    let idx = oy * u.dst_w + ox;

    // Letterbox padding region
    if (ox < u.pad_x || ox >= u.pad_x + u.content_w ||
        oy < u.pad_y || oy >= u.pad_y + u.content_h) {
        output[idx] = u.pad_rgb.x;
        output[idx + hw] = u.pad_rgb.y;
        output[idx + 2u * hw] = u.pad_rgb.z;
        return;
    }

    // Pixel-center sampling matches PIL/OpenCV/PyTorch and stays symmetric under 180-degree flip.
    var src_x = (f32(ox - u.pad_x) + 0.5) / u.scale_x - 0.5;
    var src_y = (f32(oy - u.pad_y) + 0.5) / u.scale_y - 0.5;

    if (u.flip180 != 0u) {
        src_x = f32(u.src_w - 1u) - src_x;
        src_y = f32(u.src_h - 1u) - src_y;
    }

    // Normalized coords for bilinear sampling
    let tex_x = (src_x + 0.5) / f32(u.src_w);
    let tex_y = (src_y + 0.5) / f32(u.src_h);
    let uv_coord = vec2<f32>(tex_x, tex_y);

    // Sample NV12/P010 planes
    let y_raw = textureSampleLevel(y_tex, bilinear_sampler, uv_coord, 0.0).r;
    let uv_raw = textureSampleLevel(uv_tex, bilinear_sampler, uv_coord, 0.0).rg;

    let y_val = (y_raw - u.y_black) * u.y_scale;
    let cb = (uv_raw.r - u.uv_neutral) * u.c_scale;
    let cr = (uv_raw.g - u.uv_neutral) * u.c_scale;
    let r = clamp(y_val + u.m_r_cr * cr, 0.0, 1.0);
    let g = clamp(y_val - u.m_g_cb * cb - u.m_g_cr * cr, 0.0, 1.0);
    let b = clamp(y_val + u.m_b_cb * cb, 0.0, 1.0);

    // CHW layout with configured channel normalization
    output[idx] = r * u.norm_scale.x + u.norm_bias.x;
    output[idx + hw] = g * u.norm_scale.y + u.norm_bias.y;
    output[idx + 2u * hw] = b * u.norm_scale.z + u.norm_bias.z;
}
"#;

/// GPU preprocessor for NV12/P010 → float32 CHW tensor conversion.
pub struct WgpuPreprocessor {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    output_buffer: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    dst_size: (u32, u32),
    resize: ResizeMode,
    normalize: NormalizeMode,
    tensor_bytes: usize,
    tensor: Vec<f32>,
}

impl WgpuPreprocessor {
    /// Create reusable GPU and host tensor storage for a square YOLO letterbox input.
    pub fn new(device: &wgpu::Device, input_size: u32) -> Result<Self, DetectorError> {
        Self::with_spec(
            device,
            (input_size, input_size),
            ResizeMode::YOLO_LETTERBOX,
            NormalizeMode::Scale01,
        )
    }

    /// Create reusable GPU and host tensor storage for an arbitrary rectangular raster,
    /// resize mode, and channel normalization.
    pub fn with_spec(
        device: &wgpu::Device,
        dst_size: (u32, u32),
        resize: ResizeMode,
        normalize: NormalizeMode,
    ) -> Result<Self, DetectorError> {
        let (dst_w, dst_h) = dst_size;
        let tensor_bytes = u64::from(dst_w)
            .checked_mul(u64::from(dst_h))
            .and_then(|pixels| pixels.checked_mul(12))
            .filter(|&bytes| {
                bytes != 0
                    && bytes <= u64::from(device.limits().max_storage_buffer_binding_size)
                    && bytes <= device.limits().max_buffer_size
                    && dst_w.div_ceil(16) <= device.limits().max_compute_workgroups_per_dimension
                    && dst_h.div_ceil(16) <= device.limits().max_compute_workgroups_per_dimension
            })
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| {
                DetectorError::InferenceFailed(
                    "model tensor exceeds device limits or is empty".into(),
                )
            })?;
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("detect_preprocess"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADER)),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("detect_preprocess_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("detect_preprocess_layout"),
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("detect_preprocess_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("detect_bilinear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("detect_output"),
            size: tensor_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let staging_buffer = Self::create_staging_buffer(device, tensor_bytes);

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("detect_uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            pipeline,
            bind_group_layout,
            sampler,
            output_buffer,
            staging_buffer,
            uniform_buffer,
            dst_size,
            resize,
            normalize,
            tensor_bytes,
            tensor: vec![0.0; tensor_bytes / 4],
        })
    }

    fn create_staging_buffer(device: &wgpu::Device, tensor_bytes: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("detect_staging"),
            size: tensor_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Preprocess NV12/P010 views into a float32 CHW tensor on CPU using explicit `color`.
    ///
    /// Accepts full Y/UV views of NV12 or P010 planes on `gpu`, using the supplied source size,
    /// 0/180-degree rotation, and [`YuvColor`]. The returned slice borrows reusable storage until
    /// the next call.
    pub fn preprocess(
        &mut self,
        gpu: &GpuContext,
        (y_view, uv_view): (&wgpu::TextureView, &wgpu::TextureView),
        size: (u32, u32),
        rotation: i32,
        color: YuvColor,
    ) -> Result<(&[f32], ImageTransform), DetectorError> {
        let transform = ImageTransform::new(size, self.dst_size, self.resize)?;
        let (y, uv) = (y_view.texture(), uv_view.texture());
        use wgpu::TextureFormat as F;
        let (uv_size, detected_samples) = match (y.format(), uv.format()) {
            (F::R8Unorm, F::Rg8Unorm) => (Some((size.0 / 2, size.1 / 2)), YuvSampleFormat::Unorm8),
            (F::R16Unorm, F::Rg16Unorm) => (Some((size.0 / 2, size.1 / 2)), YuvSampleFormat::P010),
            (F::NV12, F::NV12) if y == uv => (Some(size), YuvSampleFormat::Unorm8),
            (F::P010, F::P010) if y == uv => (Some(size), YuvSampleFormat::P010),
            _ => (None, YuvSampleFormat::Unorm8),
        };
        if !size.0.is_multiple_of(2)
            || !size.1.is_multiple_of(2)
            || !matches!(rotation, 0 | 180)
            || (y.width(), y.height()) != size
            || uv_size != Some((uv.width(), uv.height()))
            || [y, uv].iter().any(|t| {
                t.dimension() != wgpu::TextureDimension::D2
                    || t.depth_or_array_layers() != 1
                    || t.mip_level_count() != 1
                    || t.sample_count() != 1
                    || !t.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
            })
        {
            return Err(DetectorError::InferenceFailed(
                "invalid NV12/P010 source layout or rotation".into(),
            ));
        }
        if gpu.is_device_lost() {
            return Err(DetectorError::InferenceFailed(
                "wgpu tensor readback: GPU device lost".into(),
            ));
        }
        // Align sample storage with actual texture format so P010 code-range scaling matches.
        let effective_color = YuvColor {
            samples: detected_samples,
            ..color
        };
        let (y_black, uv_neutral, y_scale, c_scale, matrix) = color_uniforms(effective_color);
        let (norm_scale, norm_bias) = norm_uniforms(self.normalize);
        let pad_rgb = match self.resize {
            ResizeMode::Letterbox { pad_value } => self.normalize.pad_rgb(pad_value),
            ResizeMode::Stretch => [0.0; 3],
        };
        let device = gpu.device();
        let queue = gpu.queue();
        let uniforms = Uniforms {
            src_w: size.0,
            src_h: size.1,
            dst_w: self.dst_size.0,
            dst_h: self.dst_size.1,
            pad_x: transform.pad_x,
            pad_y: transform.pad_y,
            content_w: transform.content_size.0,
            content_h: transform.content_size.1,
            scale_x: transform.scale_x,
            scale_y: transform.scale_y,
            flip180: u32::from(rotation == 180),
            _pad_align: 0,
            y_black,
            uv_neutral,
            y_scale,
            c_scale,
            m_r_cr: matrix[0],
            m_g_cb: matrix[1],
            m_g_cr: matrix[2],
            m_b_cb: matrix[3],
            norm_scale,
            _pad0: 0.0,
            norm_bias,
            _pad1: 0.0,
            pad_rgb,
            _pad2: 0.0,
        };
        let submission = {
            reco_core::profile_scope!("wgpu_preprocess_submit");
            queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("detect_preprocess_bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(y_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(uv_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.output_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });

            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("detect_preprocess"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(
                    self.dst_size.0.div_ceil(16),
                    self.dst_size.1.div_ceil(16),
                    1,
                );
            }
            encoder.copy_buffer_to_buffer(
                &self.output_buffer,
                0,
                &self.staging_buffer,
                0,
                self.tensor_bytes as u64,
            );
            queue.submit(std::iter::once(encoder.finish()))
        };

        {
            reco_core::profile_scope!("wgpu_preprocess_readback");
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            self.staging_buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
            let poll_res = device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            });
            let map_err = match poll_res {
                Err(error) => {
                    if !gpu.is_device_lost()
                        && matches!(
                            rx.try_recv(),
                            Err(std::sync::mpsc::TryRecvError::Empty) | Ok(Ok(()))
                        )
                    {
                        self.staging_buffer.unmap();
                    }
                    Some(error.to_string())
                }
                Ok(_) => match rx.recv() {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(error.to_string()),
                    Err(error) => Some(error.to_string()),
                },
            };
            if let Some(error) = map_err {
                if !gpu.is_device_lost() {
                    self.staging_buffer = Self::create_staging_buffer(device, self.tensor_bytes);
                }
                return Err(DetectorError::InferenceFailed(format!(
                    "wgpu tensor readback: {error}"
                )));
            }
            if gpu.is_device_lost() {
                return Err(DetectorError::InferenceFailed(
                    "wgpu tensor readback: GPU device lost".into(),
                ));
            }

            let data = self.staging_buffer.slice(..).get_mapped_range();
            self.tensor.copy_from_slice(bytemuck::cast_slice(&data));
            drop(data);
            if !gpu.is_device_lost() {
                self.staging_buffer.unmap();
            }
        }
        Ok((&self.tensor, transform))
    }

    /// Model input size `(width, height)`.
    pub const fn dst_size(&self) -> (u32, u32) {
        self.dst_size
    }

    /// Square model input dimension (returns width when square).
    pub const fn input_size(&self) -> u32 {
        self.dst_size.0
    }
}
