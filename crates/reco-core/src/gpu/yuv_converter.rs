//! GPU conversion from the stitch render target to NV12 or P010.
//!
//! Both formats share a triple-buffered `StagingRing` so readback overlaps
//! the current submission with the frame from two submissions ago.

use super::{GpuContext, staging_ring::StagingRing};
use crate::{render::color::YuvColor, sink::DeliveryFormat};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ConvertParams {
    width: u32,
    height: u32,
}

/// GPU-accelerated NV12 or P010 converter with triple-buffered readback.
///
/// Returns `None` on the first two calls (2-frame warmup latency) and the frame
/// from two submissions ago thereafter. Call [`flush_pending`](Self::flush_pending)
/// in a loop after the frame loop to drain the remaining pending frames.
pub struct YuvConverter {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    params_buffer: wgpu::Buffer,
    output_buffer: wgpu::Buffer,
    ring: StagingRing<3>,
    /// Cached bind group keyed by GPU texture identity to avoid per-frame
    /// descriptor-pool churn (wgpu#7525).
    cached_bind_group: Option<(wgpu::Texture, wgpu::BindGroup)>,
    width: u32,
    height: u32,
    format: DeliveryFormat,
    dispatch_x: u32,
    dispatch_y: u32,
}

impl YuvConverter {
    /// Fixed structural readback latency of the triple-buffered staging ring, in frames.
    pub const LATENCY_FRAMES: u32 = StagingRing::<3>::LATENCY_FRAMES;

    /// Create a new NV12 converter for the given output dimensions.
    ///
    /// Dimensions must be nonzero, width divisible by four and height even, and
    /// fit the device's texture, allocation, and storage-binding limits.
    pub fn new(gpu: &GpuContext, width: u32, height: u32) -> Result<Self, YuvConvertError> {
        Self::with_color(gpu, width, height, Default::default())
    }

    /// Create an 8-bit NV12 converter with the specified matrix and range.
    pub fn with_color(
        gpu: &GpuContext,
        width: u32,
        height: u32,
        color: YuvColor,
    ) -> Result<Self, YuvConvertError> {
        Self::with_format(gpu, width, height, DeliveryFormat::Nv12, color)
    }

    /// Create a converter with the given delivery format, color matrix and range.
    ///
    /// P010 requires an even, nonzero viewport and an `Rgb10a2Unorm` source.
    /// NV12 supports cropping an 8-bit source to a width divisible by four and an even height.
    pub fn with_format(
        gpu: &GpuContext,
        width: u32,
        height: u32,
        format: DeliveryFormat,
        color: YuvColor,
    ) -> Result<Self, YuvConvertError> {
        let frame_len = Self::validate_layout(gpu, width, height, format)?;
        let device = gpu.device();

        let (shader_name, source) = match format {
            DeliveryFormat::Nv12 => ("rgba_to_nv12", include_str!("../shaders/rgba_to_nv12.wgsl")),
            DeliveryFormat::P010 => ("rgba_to_p010", include_str!("../shaders/rgba_to_p010.wgsl")),
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(shader_name),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("yuv_bind_group_layout"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    2,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("yuv_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
        });

        let ([kr, kg, kb], [cb_r, cb_g, _], [_, cr_g, cr_b]) =
            crate::render::color::yuv_encode_coefficients(color);
        let (y_offset, y_scale, c_scale) = match format {
            DeliveryFormat::Nv12 => crate::render::color::yuv_encode_range(color),
            DeliveryFormat::P010 if color.full_range => (0.0, 1023.0, 1023.0),
            DeliveryFormat::P010 => (64.0, 876.0, 896.0),
        };
        let constants = [
            ("kr", f64::from(kr)),
            ("kg", f64::from(kg)),
            ("kb", f64::from(kb)),
            ("cb_r", f64::from(-cb_r)),
            ("cb_g", f64::from(-cb_g)),
            ("cr_g", f64::from(-cr_g)),
            ("cr_b", f64::from(-cr_b)),
            ("y_offset", f64::from(y_offset)),
            ("y_scale", f64::from(y_scale)),
            ("c_scale", f64::from(c_scale)),
        ];
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("yuv_compute_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            cache: None,
        });

        let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv_gpu"),
            size: frame_len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ring = StagingRing::new(device, frame_len, "yuv");
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("yuv_params"),
            contents: bytemuck::bytes_of(&ConvertParams { width, height }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let (blocks_x, blocks_y) = match format {
            DeliveryFormat::Nv12 => (width / 4, height),
            DeliveryFormat::P010 => (width / 2, height / 2),
        };
        let dispatch_x = blocks_x.div_ceil(16);
        let dispatch_y = blocks_y.div_ceil(4);

        log::debug!(
            "{format:?} converter: {width}x{height} -> {frame_len} bytes ({:.1} MB), dispatch ({dispatch_x}, {dispatch_y}, 1)",
            frame_len as f64 / 1_048_576.0,
        );

        Ok(Self {
            pipeline,
            bind_group_layout,
            params_buffer,
            output_buffer,
            ring,
            cached_bind_group: None,
            width,
            height,
            format,
            dispatch_x,
            dispatch_y,
        })
    }

    pub(crate) fn validate_layout(
        gpu: &GpuContext,
        width: u32,
        height: u32,
        format: DeliveryFormat,
    ) -> Result<usize, YuvConvertError> {
        let limits = gpu.device().limits();
        format
            .frame_bytes(width, height)
            .filter(|_| format != DeliveryFormat::Nv12 || width.is_multiple_of(4))
            .filter(|&size| {
                width <= limits.max_texture_dimension_2d
                    && height <= limits.max_texture_dimension_2d
                    && size as u64 <= limits.max_buffer_size
                    && size as u64 <= u64::from(limits.max_storage_buffer_binding_size)
            })
            .ok_or_else(|| {
                YuvConvertError::InvalidDimensions(format!(
                    "{format:?} layout {width}x{height} must have nonzero, even dimensions and fit device and host limits (NV12 width must be divisible by 4)"
                ))
            })
    }

    /// Convert the RGB render target and read back packed NV12 or P010 bytes.
    ///
    /// Submits `render_commands` together with the conversion and staging copy
    /// in one `queue.submit`, then polls the slot from two submissions ago.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "yuv_convert_readback")
    )]
    pub fn convert_and_readback(
        &mut self,
        gpu: &GpuContext,
        render_target: &wgpu::Texture,
        render_commands: wgpu::CommandBuffer,
    ) -> Result<Option<&[u8]>, YuvConvertError> {
        self.ensure_bind_group(gpu, render_target)?;
        let (_, bind_group) = self
            .cached_bind_group
            .as_ref()
            .expect("bind group populated above");

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("yuv_encoder"),
            });
        {
            crate::profile_scope!("yuv_compute");
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("yuv_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(self.dispatch_x, self.dispatch_y, 1);
        }
        self.ring.enqueue_copy(&mut encoder, &self.output_buffer);
        {
            crate::profile_scope!("yuv_submit");
            gpu.queue().submit([render_commands, encoder.finish()]);
        }

        crate::profile_scope!("yuv_readback");
        self.ring
            .poll_ready(gpu)
            .map_err(|_| YuvConvertError::BufferMapFailed)
    }

    /// Flush one pending frame from the triple-buffer pipeline.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "yuv_flush")
    )]
    pub fn flush_pending(&mut self, gpu: &GpuContext) -> Result<Option<&[u8]>, YuvConvertError> {
        crate::profile_scope!("yuv_readback_blocking");
        self.ring
            .flush_next(gpu)
            .map_err(|_| YuvConvertError::BufferMapFailed)
    }

    fn ensure_bind_group(
        &mut self,
        gpu: &GpuContext,
        render_target: &wgpu::Texture,
    ) -> Result<(), YuvConvertError> {
        if self
            .cached_bind_group
            .as_ref()
            .is_some_and(|(texture, _)| texture == render_target)
        {
            return Ok(());
        }
        let input = render_target.format();
        let is_p010 = self.format == DeliveryFormat::P010;
        if (input == wgpu::TextureFormat::Rgb10a2Unorm) != is_p010 {
            return Err(YuvConvertError::InputFormat {
                input,
                output: self.format,
            });
        }
        if is_p010 && (render_target.width(), render_target.height()) != (self.width, self.height) {
            return Err(YuvConvertError::InvalidDimensions(format!(
                "P010 source is {}x{}, expected {}x{}",
                render_target.width(),
                render_target.height(),
                self.width,
                self.height,
            )));
        }
        let render_target_view = render_target.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv_bind_group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&render_target_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.params_buffer.as_entire_binding(),
                },
            ],
        });
        self.cached_bind_group = Some((render_target.clone(), bind_group));
        Ok(())
    }
}

/// Errors from the GPU delivery converter.
#[derive(Debug, Clone, thiserror::Error)]
pub enum YuvConvertError {
    /// GPU buffer mapping failed.
    #[error("YUV buffer mapping failed")]
    BufferMapFailed,

    /// Invalid output dimensions.
    #[error("invalid delivery dimensions: {0}")]
    InvalidDimensions(String),

    /// The source format does not match the requested delivery format.
    #[error("cannot convert {input:?} to {output:?}")]
    InputFormat {
        /// Input texture format.
        input: wgpu::TextureFormat,
        /// Requested delivery format.
        output: DeliveryFormat,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::GpuError;
    use crate::render::color::{YuvMatrix, YuvSampleFormat};

    fn p010_reference(rgb: &[[u16; 3]], width: usize, height: usize, color: YuvColor) -> Vec<u16> {
        let (kr, kb) = match color.matrix {
            YuvMatrix::Bt709 => (0.2126, 0.0722),
            YuvMatrix::Bt2020Ncl => (0.2627, 0.0593),
            YuvMatrix::Bt601 => (0.299, 0.114),
        };
        let (black, y_span, c_span) = if color.full_range {
            (0.0, 1023.0, 1023.0)
        } else {
            (64.0, 876.0, 896.0)
        };
        let quantize = |code: f64| code.round().clamp(0.0, 1023.0) as u16;
        let ycbcr: Vec<_> = rgb
            .iter()
            .map(|sample| {
                let [r, g, b] = sample.map(|code| f64::from(code) / 1023.0);
                let y = kr * r + (1.0 - kr - kb) * g + kb * b;
                (
                    y,
                    (b - y) / (2.0 * (1.0 - kb)),
                    (r - y) / (2.0 * (1.0 - kr)),
                )
            })
            .collect();
        let mut codes = Vec::with_capacity(width * height * 3 / 2);
        codes.extend(ycbcr.iter().map(|&(y, _, _)| quantize(black + y_span * y)));
        for row in ycbcr.chunks_exact(width * 2) {
            for x in (0..width).step_by(2) {
                let xl = x.saturating_sub(1);
                let xr = (x + 1).min(width - 1);
                let mut chroma = [0.0; 2];
                for (i, w) in [
                    (xl, 1.0),
                    (x, 2.0),
                    (xr, 1.0),
                    (xl + width, 1.0),
                    (x + width, 2.0),
                    (xr + width, 1.0),
                ] {
                    chroma[0] += row[i].1 * w;
                    chroma[1] += row[i].2 * w;
                }
                codes.extend(chroma.map(|c| quantize(512.0 + c_span * c / 8.0)));
            }
        }
        codes
    }

    #[test]
    fn replacing_a_texture_handle_preserves_frame_identity_and_drain_order() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let make_texture = |value: u8| {
            let size = wgpu::Extent3d {
                width: 4,
                height: 2,
                depth_or_array_layers: 1,
            };
            let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("nv12-frame-identity"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            gpu.queue().write_texture(
                texture.as_image_copy(),
                &[value; 32],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(16),
                    rows_per_image: Some(2),
                },
                size,
            );
            texture
        };
        let mut converter = YuvConverter::new(&gpu, 4, 2).unwrap();
        let mut texture = Box::new(make_texture(0));
        for values in [&[0u8][..], &[255, 0][..], &[0, 255, 0, 255, 0][..]] {
            let mut output = Vec::new();
            for &value in values {
                *texture = make_texture(value);
                let commands = gpu
                    .device()
                    .create_command_encoder(&Default::default())
                    .finish();
                if let Some(bytes) = converter
                    .convert_and_readback(&gpu, &texture, commands)
                    .unwrap()
                {
                    output.push(bytes[0]);
                }
            }
            while let Some(bytes) = converter.flush_pending(&gpu).unwrap() {
                output.push(bytes[0]);
            }
            let expected: Vec<_> = values
                .iter()
                .map(|&v| if v == 0 { 16 } else { 235 })
                .collect();
            assert_eq!(output, expected);
            assert!(converter.flush_pending(&gpu).unwrap().is_none());
        }
    }

    #[test]
    fn gpu_p010_matches_cpu_reference_in_all_matrices_and_ranges() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let size = wgpu::Extent3d {
            width: 38,
            height: 10,
            depth_or_array_layers: 1,
        };
        let colors = [
            [0; 3],
            [1023; 3],
            [512; 3],
            [513; 3],
            [1023, 0, 0],
            [0, 1023, 1023],
            [0, 0, 1023],
            [1023, 1023, 0],
        ];
        let rgb: Vec<_> = (0..size.height)
            .flat_map(|y| {
                (0..size.width).map(move |x| {
                    if y < 2 && x < 32 {
                        colors[(x / 4) as usize]
                    } else {
                        [233 * x + 91 * y, 599 * y + 79 * x, 885 * x + 199 * y]
                            .map(|code| (code % 1024) as u16)
                    }
                })
            })
            .collect();
        let packed: Vec<_> = rgb
            .iter()
            .flat_map(|&[r, g, b]| {
                (u32::from(r) | (u32::from(g) << 10) | (u32::from(b) << 20) | (3 << 30))
                    .to_le_bytes()
            })
            .collect();
        let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("P010 oracle input"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgb10a2Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue().write_texture(
            texture.as_image_copy(),
            &packed,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width * 4),
                rows_per_image: Some(size.height),
            },
            size,
        );
        let commands = || {
            gpu.device()
                .create_command_encoder(&Default::default())
                .finish()
        };

        for matrix in [YuvMatrix::Bt709, YuvMatrix::Bt2020Ncl, YuvMatrix::Bt601] {
            for full_range in [false, true] {
                let color = YuvColor {
                    matrix,
                    full_range,
                    samples: YuvSampleFormat::P010,
                };
                let mut converter = YuvConverter::with_format(
                    &gpu,
                    size.width,
                    size.height,
                    DeliveryFormat::P010,
                    color,
                )
                .unwrap();
                assert!(
                    converter
                        .convert_and_readback(&gpu, &texture, commands())
                        .unwrap()
                        .is_none()
                );
                let bytes = converter.flush_pending(&gpu).unwrap().unwrap();
                assert_eq!(bytes.len(), size.width as usize * size.height as usize * 3);
                let expected =
                    p010_reference(&rgb, size.width as usize, size.height as usize, color);
                let actual: Vec<_> = bytes
                    .chunks_exact(2)
                    .map(|bytes| {
                        let word = u16::from_le_bytes([bytes[0], bytes[1]]);
                        assert_eq!(word & 63, 0);
                        word >> 6
                    })
                    .collect();
                assert_eq!(actual.len(), expected.len());
                for (index, (&actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        actual.abs_diff(expected) <= 1,
                        "{color:?} sample {index}: {actual} != {expected}"
                    );
                }
                assert_eq!(
                    (actual[0], actual[4]),
                    if full_range { (0, 1023) } else { (64, 940) }
                );
                let chroma = &actual[(size.width * size.height) as usize..];
                assert_eq!(&chroma[..16], &[512; 16]);
                assert_eq!(
                    (chroma[19], chroma[23], chroma[26], chroma[30]),
                    if full_range {
                        (1023, 1, 1023, 1)
                    } else {
                        (960, 64, 960, 64)
                    }
                );
                assert!(
                    actual[8] < actual[12],
                    "adjacent ten-bit greys must stay distinct"
                );
                assert!(converter.flush_pending(&gpu).unwrap().is_none());
            }
        }

        // The 8-bit RGBA readback must never reinterpret a packed RGB10A2 texel.
        assert!(matches!(
            crate::gpu::readback_rgba_sync(&gpu, &texture, Some(commands())),
            Err(GpuError::BufferMapFailed(msg)) if msg.contains("Rgb10a2Unorm")
        ));
    }

    #[test]
    fn converter_dimensions_respect_device_limits() {
        let limits = wgpu::Limits {
            max_texture_dimension_2d: 128,
            max_buffer_size: 8192,
            max_storage_buffer_binding_size: 4096,
            ..wgpu::Limits::downlevel_defaults()
        };
        let Some(gpu) = crate::stitch::test_support::gpu_with_test_limits(limits) else {
            return;
        };
        for (width, height) in [
            (0, 2),
            (4, 0),
            (u32::MAX - 3, 2),
            (4, u32::MAX - 1),
            (128, 64),
            (64, 64),
        ] {
            assert!(
                matches!(
                    YuvConverter::new(&gpu, width, height),
                    Err(YuvConvertError::InvalidDimensions(_))
                ),
                "NV12 {width}x{height}"
            );
        }
        assert!(YuvConverter::new(&gpu, 32, 32).is_ok());
        assert!(YuvConverter::new(&gpu, 4, 2).is_ok());
    }
}
