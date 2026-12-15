//! GPU conversion from the stitch render target to NV12 or P010 with triple-buffered readback.

#[cfg(feature = "profiling")]
use super::gpu_timestamps::{GpuPassKind, GpuPassTimer};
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

/// Packed NV12 or P010 frame bytes paired with their slot-attached presentation timestamp.
pub type ConvertedFrame<'a> = (&'a [u8], Option<i64>);

/// Owned packed NV12 or P010 frame bytes paired with their slot-attached presentation timestamp.
pub(crate) type OwnedConvertedFrame = (Vec<u8>, Option<i64>);

/// GPU-accelerated NV12 or P010 converter with triple-buffered readback.
pub struct YuvConverter {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    params_buffer: wgpu::Buffer,
    output_buffer: wgpu::Buffer,
    ring: StagingRing<3, Option<i64>>,
    /// Cached bind group keyed by texture identity to avoid descriptor-pool churn (wgpu#7525).
    cached_bind_group: Option<(wgpu::Texture, wgpu::BindGroup)>,
    width: u32,
    height: u32,
    format: DeliveryFormat,
    dispatch_x: u32,
    dispatch_y: u32,
    #[cfg(feature = "profiling")]
    compute_timer: Option<GpuPassTimer<8>>,
}

impl YuvConverter {
    /// Fixed structural readback latency of the triple-buffered staging ring, in frames.
    pub const LATENCY_FRAMES: u32 = StagingRing::<3, Option<i64>>::LATENCY_FRAMES;

    /// Create a new NV12 converter for the given output dimensions.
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
    pub fn with_format(
        gpu: &GpuContext,
        width: u32,
        height: u32,
        format: DeliveryFormat,
        color: YuvColor,
    ) -> Result<Self, YuvConvertError> {
        let frame_len = Self::validate_layout(gpu, width, height, format)?;
        let dev = gpu.device();
        let (label, src) = match format {
            DeliveryFormat::Nv12 => ("rgba_to_nv12", include_str!("../shaders/rgba_to_nv12.wgsl")),
            DeliveryFormat::P010 => ("rgba_to_p010", include_str!("../shaders/rgba_to_p010.wgsl")),
        };
        let shader = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buf_ty = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let bind_group_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("yuv_bgl"),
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
                    buf_ty(wgpu::BufferBindingType::Storage { read_only: false }),
                ),
                entry(2, buf_ty(wgpu::BufferBindingType::Uniform)),
            ],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("yuv_pl"),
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
        let pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("yuv_pipe"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            cache: None,
        });
        let output_buffer = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv_gpu"),
            size: frame_len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params_buffer = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("yuv_params"),
            contents: bytemuck::bytes_of(&ConvertParams { width, height }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let (bx, by) = match format {
            DeliveryFormat::Nv12 => (width / 4, height),
            DeliveryFormat::P010 => (width / 2, height / 2),
        };
        Ok(Self {
            pipeline,
            bind_group_layout,
            params_buffer,
            output_buffer,
            ring: StagingRing::new(dev, frame_len, "yuv"),
            cached_bind_group: None,
            width,
            height,
            format,
            dispatch_x: bx.div_ceil(16),
            dispatch_y: by.div_ceil(4),
            #[cfg(feature = "profiling")]
            compute_timer: GpuPassTimer::new(gpu, GpuPassKind::YuvConvert, "yuv_compute"),
        })
    }

    pub(crate) fn validate_layout(
        gpu: &GpuContext,
        width: u32,
        height: u32,
        format: DeliveryFormat,
    ) -> Result<usize, YuvConvertError> {
        let lim = gpu.device().limits();
        format
            .frame_bytes(width, height)
            .filter(|_| format != DeliveryFormat::Nv12 || width.is_multiple_of(4))
            .filter(|&size| {
                width <= lim.max_texture_dimension_2d
                    && height <= lim.max_texture_dimension_2d
                    && size as u64 <= lim.max_buffer_size
                    && size as u64 <= u64::from(lim.max_storage_buffer_binding_size)
            })
            .ok_or_else(|| {
                YuvConvertError::InvalidDimensions(format!(
                    "{format:?} layout {width}x{height} must have nonzero, even dimensions and fit device limits"
                ))
            })
    }

    fn submit_conversion(
        &mut self,
        gpu: &GpuContext,
        render_target: &wgpu::Texture,
        render_commands: wgpu::CommandBuffer,
        pts_us: Option<i64>,
    ) -> Result<(), YuvConvertError> {
        self.ensure_bind_group(gpu, render_target)?;
        let (_, bg) = self.cached_bind_group.as_ref().expect("populated above");
        let mut enc = gpu.device().create_command_encoder(&Default::default());
        #[cfg(feature = "profiling")]
        let ts_slot = self
            .compute_timer
            .as_mut()
            .and_then(GpuPassTimer::try_begin_slot);
        {
            crate::profile_scope!("yuv_compute");
            #[cfg(feature = "profiling")]
            let pass_desc = {
                let timestamp_writes = ts_slot.and_then(|s| {
                    self.compute_timer
                        .as_ref()
                        .map(|t| t.compute_timestamp_writes(s))
                });
                wgpu::ComputePassDescriptor {
                    label: Some("yuv_compute"),
                    timestamp_writes,
                }
            };
            #[cfg(not(feature = "profiling"))]
            let pass_desc = wgpu::ComputePassDescriptor::default();
            let mut pass = enc.begin_compute_pass(&pass_desc);
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(self.dispatch_x, self.dispatch_y, 1);
        }
        #[cfg(feature = "profiling")]
        if let Some(timer) = self.compute_timer.as_mut() {
            timer.finish_pass(&mut enc, ts_slot);
        }
        self.ring
            .enqueue_copy(&mut enc, &self.output_buffer, pts_us);
        let submission = {
            crate::profile_scope!("yuv_submit");
            gpu.queue().submit([render_commands, enc.finish()])
        };
        self.ring.record_submission(submission);
        Ok(())
    }

    /// Convert the RGB render target and read back packed NV12 or P010 bytes with its slot timestamp.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "yuv_convert_readback")
    )]
    pub fn convert_and_readback(
        &mut self,
        gpu: &GpuContext,
        render_target: &wgpu::Texture,
        render_commands: wgpu::CommandBuffer,
        pts_us: Option<i64>,
    ) -> Result<Option<ConvertedFrame<'_>>, YuvConvertError> {
        self.submit_conversion(gpu, render_target, render_commands, pts_us)?;
        crate::profile_scope!("yuv_readback");
        let res = self
            .ring
            .poll_ready(gpu)
            .map_err(|_| YuvConvertError::BufferMapFailed);
        #[cfg(feature = "profiling")]
        if let Some(timer) = self.compute_timer.as_mut() {
            let _ = timer.collect_ready();
        }
        res
    }

    /// Convert the RGB render target and read back directly into a caller-supplied buffer.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "yuv_convert_readback")
    )]
    pub(crate) fn convert_and_readback_into(
        &mut self,
        gpu: &GpuContext,
        render_target: &wgpu::Texture,
        render_commands: wgpu::CommandBuffer,
        pts_us: Option<i64>,
        make_buf: impl FnOnce(usize) -> Vec<u8>,
    ) -> Result<Option<OwnedConvertedFrame>, YuvConvertError> {
        self.submit_conversion(gpu, render_target, render_commands, pts_us)?;
        crate::profile_scope!("yuv_readback");
        let res = self
            .ring
            .poll_ready_into(gpu, make_buf)
            .map_err(|_| YuvConvertError::BufferMapFailed);
        #[cfg(feature = "profiling")]
        if let Some(timer) = self.compute_timer.as_mut() {
            let _ = timer.collect_ready();
        }
        res
    }

    /// Flush one pending frame and its slot timestamp from the triple-buffer pipeline.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "yuv_flush")
    )]
    pub fn flush_pending(
        &mut self,
        gpu: &GpuContext,
    ) -> Result<Option<ConvertedFrame<'_>>, YuvConvertError> {
        crate::profile_scope!("yuv_readback_blocking");
        let res = self
            .ring
            .flush_next(gpu)
            .map_err(|_| YuvConvertError::BufferMapFailed);
        #[cfg(feature = "profiling")]
        if let Some(timer) = self.compute_timer.as_mut() {
            if matches!(res, Ok(None)) {
                let _ = timer.flush_ready();
            } else {
                let _ = timer.collect_ready();
            }
        }
        res
    }

    /// Flush one pending frame directly into a caller-supplied buffer.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "yuv_flush")
    )]
    pub(crate) fn flush_pending_into(
        &mut self,
        gpu: &GpuContext,
        make_buf: impl FnOnce(usize) -> Vec<u8>,
    ) -> Result<Option<OwnedConvertedFrame>, YuvConvertError> {
        crate::profile_scope!("yuv_readback_blocking");
        let res = self
            .ring
            .flush_next_into(gpu, make_buf)
            .map_err(|_| YuvConvertError::BufferMapFailed);
        #[cfg(feature = "profiling")]
        if let Some(timer) = self.compute_timer.as_mut() {
            if matches!(res, Ok(None)) {
                let _ = timer.flush_ready();
            } else {
                let _ = timer.collect_ready();
            }
        }
        res
    }

    /// Flush any pending compute timestamp samples (used on teardown so deferred Metal
    /// passes are not lost when an executor is dropped without a final delivery flush).
    #[cfg(feature = "profiling")]
    pub(crate) fn flush_timestamps(&mut self) {
        if let Some(timer) = self.compute_timer.as_mut() {
            let _ = timer.flush_ready();
        }
    }

    #[cfg(feature = "profiling")]
    pub(crate) fn timestamp_coverage(&self) -> Option<crate::telemetry::GpuPassTimestampCoverage> {
        self.compute_timer.as_ref().map(GpuPassTimer::coverage)
    }

    fn ensure_bind_group(
        &mut self,
        gpu: &GpuContext,
        target: &wgpu::Texture,
    ) -> Result<(), YuvConvertError> {
        if self
            .cached_bind_group
            .as_ref()
            .is_some_and(|(t, _)| t == target)
        {
            return Ok(());
        }
        let input = target.format();
        let is_p010 = self.format == DeliveryFormat::P010;
        if (input == wgpu::TextureFormat::Rgb10a2Unorm) != is_p010 {
            return Err(YuvConvertError::InputFormat {
                input,
                output: self.format,
            });
        }
        if is_p010 && (target.width(), target.height()) != (self.width, self.height) {
            return Err(YuvConvertError::InvalidDimensions(format!(
                "P010 source is {}x{}, expected {}x{}",
                target.width(),
                target.height(),
                self.width,
                self.height,
            )));
        }
        let view = target.create_view(&Default::default());
        let e = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                e(0, wgpu::BindingResource::TextureView(&view)),
                e(1, self.output_buffer.as_entire_binding()),
                e(2, self.params_buffer.as_entire_binding()),
            ],
        });
        self.cached_bind_group = Some((target.clone(), bg));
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

    fn upload_tex(
        gpu: &GpuContext,
        w: u32,
        h: u32,
        fmt: wgpu::TextureFormat,
        data: &[u8],
    ) -> wgpu::Texture {
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let t = gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue().write_texture(
            t.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            size,
        );
        t
    }

    fn p010_ref(rgb: &[[u16; 3]], w: usize, h: usize, color: YuvColor) -> Vec<u16> {
        let (kr, kb) = match color.matrix {
            YuvMatrix::Bt709 => (0.2126, 0.0722),
            YuvMatrix::Bt2020Ncl => (0.2627, 0.0593),
            YuvMatrix::Bt601 => (0.299, 0.114),
        };
        let (black, ys, cs) = if color.full_range {
            (0.0, 1023.0, 1023.0)
        } else {
            (64.0, 876.0, 896.0)
        };
        let q = |v: f64| v.round().clamp(0.0, 1023.0) as u16;
        let ycc: Vec<_> = rgb
            .iter()
            .map(|s| {
                let [r, g, b] = s.map(|c| f64::from(c) / 1023.0);
                let y = kr * r + (1.0 - kr - kb) * g + kb * b;
                (
                    y,
                    (b - y) / (2.0 * (1.0 - kb)),
                    (r - y) / (2.0 * (1.0 - kr)),
                )
            })
            .collect();
        let mut codes: Vec<u16> = ycc.iter().map(|&(y, _, _)| q(black + ys * y)).collect();
        for row in ycc.chunks_exact(w * 2) {
            for x in (0..w).step_by(2) {
                let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let (mut u, mut v) = (0.0, 0.0);
                for (i, wt) in [
                    (xl, 1.0),
                    (x, 2.0),
                    (xr, 1.0),
                    (xl + w, 1.0),
                    (x + w, 2.0),
                    (xr + w, 1.0),
                ] {
                    u += row[i].1 * wt;
                    v += row[i].2 * wt;
                }
                codes.extend([q(512.0 + cs * u / 8.0), q(512.0 + cs * v / 8.0)]);
            }
        }
        assert_eq!(codes.len(), w * h * 3 / 2);
        codes
    }

    #[test]
    fn nv12_drain_order_p010_color_oracle_and_device_limits() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let empty = || {
            gpu.device()
                .create_command_encoder(&Default::default())
                .finish()
        };

        let mut conv = YuvConverter::new(&gpu, 4, 2).unwrap();
        let mut tex = Box::new(upload_tex(
            &gpu,
            4,
            2,
            wgpu::TextureFormat::Rgba8Unorm,
            &[0; 32],
        ));
        for vals in [&[0u8][..], &[255, 0][..], &[0, 255, 0, 255, 0][..]] {
            let mut out = Vec::new();
            for (idx, &v) in vals.iter().enumerate() {
                *tex = upload_tex(&gpu, 4, 2, wgpu::TextureFormat::Rgba8Unorm, &[v; 32]);
                if let Some((b, pts)) = conv
                    .convert_and_readback(&gpu, &tex, empty(), Some(idx as i64))
                    .unwrap()
                {
                    out.push((b[0], pts));
                }
            }
            while let Some((b, pts)) = conv.flush_pending(&gpu).unwrap() {
                out.push((b[0], pts));
            }
            assert_eq!(
                out,
                vals.iter()
                    .enumerate()
                    .map(|(idx, &v)| (if v == 0 { 16 } else { 235 }, Some(idx as i64)))
                    .collect::<Vec<_>>()
            );
            assert!(conv.flush_pending(&gpu).unwrap().is_none());
        }

        let (w, h) = (38u32, 10u32);
        let patches = [
            [0; 3],
            [1023; 3],
            [512; 3],
            [513; 3],
            [1023, 0, 0],
            [0, 1023, 1023],
            [0, 0, 1023],
            [1023, 1023, 0],
        ];
        let rgb: Vec<_> = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    if y < 2 && x < 32 {
                        patches[(x / 4) as usize]
                    } else {
                        [233 * x + 91 * y, 599 * y + 79 * x, 885 * x + 199 * y]
                            .map(|c| (c % 1024) as u16)
                    }
                })
            })
            .collect();
        let packed: Vec<u8> = rgb
            .iter()
            .flat_map(|&[r, g, b]| {
                (u32::from(r) | (u32::from(g) << 10) | (u32::from(b) << 20) | (3 << 30))
                    .to_le_bytes()
            })
            .collect();
        let t10 = upload_tex(&gpu, w, h, wgpu::TextureFormat::Rgb10a2Unorm, &packed);
        for matrix in [YuvMatrix::Bt709, YuvMatrix::Bt2020Ncl, YuvMatrix::Bt601] {
            for full_range in [false, true] {
                let color = YuvColor {
                    matrix,
                    full_range,
                    samples: YuvSampleFormat::P010,
                    ..Default::default()
                };
                let mut c =
                    YuvConverter::with_format(&gpu, w, h, DeliveryFormat::P010, color).unwrap();
                assert!(
                    c.convert_and_readback(&gpu, &t10, empty(), Some(7))
                        .unwrap()
                        .is_none()
                );
                let (bytes, pts) = c.flush_pending(&gpu).unwrap().unwrap();
                assert_eq!(pts, Some(7));
                let actual: Vec<u16> = bytes
                    .chunks_exact(2)
                    .map(|b| {
                        let word = u16::from_le_bytes([b[0], b[1]]);
                        assert_eq!(word & 63, 0);
                        word >> 6
                    })
                    .collect();
                let expected = p010_ref(&rgb, w as usize, h as usize, color);
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(&a, e)| a.abs_diff(e) <= 1)
                );
                assert!(actual[8] < actual[12] && c.flush_pending(&gpu).unwrap().is_none());
            }
        }
        assert!(
            matches!(crate::gpu::readback_rgba_sync(&gpu, &t10, Some(empty())), Err(GpuError::BufferMapFailed(m)) if m.contains("Rgb10a2Unorm"))
        );

        let limits = wgpu::Limits {
            max_texture_dimension_2d: 128,
            max_buffer_size: 8192,
            max_storage_buffer_binding_size: 4096,
            ..wgpu::Limits::downlevel_defaults()
        };
        if let Some(lim_gpu) = crate::stitch::test_support::gpu_with_test_limits(limits) {
            for (w, h) in [(0, 2), (4, 0), (u32::MAX - 3, 2), (128, 64), (64, 64)] {
                assert!(matches!(
                    YuvConverter::new(&lim_gpu, w, h),
                    Err(YuvConvertError::InvalidDimensions(_))
                ));
            }
            assert!(
                YuvConverter::new(&lim_gpu, 32, 32).is_ok()
                    && YuvConverter::new(&lim_gpu, 4, 2).is_ok()
            );
        }
    }
}
