//! GPU YUV420P stacked-video packer.
//!
//! Produces a grid-packed YUV420P atlas from N GPU-resident source tiles with
//! optional bilinear downscale and triple-buffered `StagingRing` readback.

use super::{GpuContext, staging_ring::StagingRing};
use crate::render::renderer::{video_plane, video_sampler};
use bytemuck::{Pod, Zeroable};
use thiserror::Error;

/// Grid layout describing how source tiles map into the atlas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackGridLayout {
    rows: u32,
    cols: u32,
}

impl StackGridLayout {
    /// Vertical stack of `n` tiles, each `width x height`.
    ///
    /// Returns `None` for odd `width`/`height` or `n == 0`.
    pub fn vstack(width: u32, height: u32, n: u32) -> Option<Self> {
        Self::grid(width, height, n, 1)
    }

    /// Generic `rows x cols` grid where all tiles share dimensions.
    pub fn grid(width: u32, height: u32, rows: u32, cols: u32) -> Option<Self> {
        if width == 0
            || height == 0
            || rows == 0
            || cols == 0
            || !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
        {
            return None;
        }
        Some(Self { rows, cols })
    }

    /// Tile slot capacity (`rows * cols`).
    pub fn capacity(&self) -> u32 {
        self.rows * self.cols
    }
}

/// Packer errors.
#[derive(Debug, Clone, Error)]
pub enum PackerError {
    /// Width or height failed YUV420P or 4-column packing alignment checks.
    #[error("invalid dimensions for packer: {0}")]
    InvalidDimensions(String),
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct PackParams {
    tile_y_row_offset: u32,
    tile_y_col_offset: u32,
    out_tile_width: u32,
    out_tile_height: u32,
    atlas_y_stride: u32,
    atlas_uv_stride: u32,
    y_plane_u32_offset: u32,
    u_plane_u32_offset: u32,
    v_plane_u32_offset: u32,
    sample_encoding: u32,
}

/// Source plane layout the packer consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceFormat {
    /// Three separate R8Unorm textures (Y full-res, U/V half-res).
    Yuv420p,
    /// NV12 or P010: full-resolution Y and interleaved half-resolution UV.
    Nv12,
}

/// Output tile dimensions after optional linear downscale.
#[derive(Debug, Clone, Copy)]
pub struct OutputTileSize {
    /// Y-plane width per tile.
    pub width: u32,
    /// Y-plane height per tile.
    pub height: u32,
}

impl OutputTileSize {
    /// Match source dims with no scaling.
    pub fn unscaled(tile_width: u32, tile_height: u32) -> Self {
        Self {
            width: tile_width,
            height: tile_height,
        }
    }

    /// Downscale to `(w, h)`. `w` must be divisible by 8 and `h` must be even.
    pub fn scaled(w: u32, h: u32) -> Self {
        Self {
            width: w,
            height: h,
        }
    }
}

/// External source views for [`YuvStackPacker::pack_tile_from_views`].
pub enum StackedPackSource<'a> {
    /// Three separate planes (Y full-res, U + V half-res).
    Yuv420p {
        /// Y plane view (R8Unorm / R16Unorm, full-res).
        y: &'a wgpu::TextureView,
        /// U plane view (R8Unorm / R16Unorm, half-res).
        u: &'a wgpu::TextureView,
        /// V plane view (R8Unorm / R16Unorm, half-res).
        v: &'a wgpu::TextureView,
    },
    /// NV12 or P010: Y full-res, UV interleaved half-res.
    Nv12 {
        /// Y plane view (R8Unorm or R16Unorm, full-res).
        y: &'a wgpu::TextureView,
        /// UV plane view (Rg8Unorm or Rg16Unorm, half-res, interleaved).
        uv: &'a wgpu::TextureView,
    },
}

/// Packed YUV420P atlas readback split into tightly packed Y/U/V planes.
pub struct StackedAtlas {
    /// Y plane, `width * height` bytes.
    pub y: Vec<u8>,
    /// U plane, `(width / 2) * (height / 2)` bytes.
    pub u: Vec<u8>,
    /// V plane, `(width / 2) * (height / 2)` bytes.
    pub v: Vec<u8>,
    /// Atlas Y-plane width.
    pub width: u32,
    /// Atlas Y-plane height.
    pub height: u32,
}

/// GPU-accelerated stacked-video packer with triple-buffered readback.
pub struct YuvStackPacker {
    source_format: SourceFormat,
    full_range: bool,
    pipeline_y: wgpu::ComputePipeline,
    pipeline_u: wgpu::ComputePipeline,
    pipeline_v: wgpu::ComputePipeline,
    pipeline_uv_nv12: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    params_buffers: Vec<wgpu::Buffer>,
    atlas_buffer: wgpu::Buffer,
    ring: StagingRing<3>,
    layout: StackGridLayout,
    output: OutputTileSize,
    y_plane_bytes: u32,
    uv_plane_bytes: u32,
    dummy_v_view: wgpu::TextureView,
}

impl YuvStackPacker {
    /// Create a packer for a given layout, output tile size, and source format.
    pub fn new(
        gpu: &GpuContext,
        layout: StackGridLayout,
        output: OutputTileSize,
        source_format: SourceFormat,
    ) -> Result<Self, PackerError> {
        if output.width == 0 || !output.width.is_multiple_of(8) {
            return Err(PackerError::InvalidDimensions(format!(
                "output tile width must be non-zero and divisible by 8 (Y 4-to-u32, UV 4-to-u32 over half-width), got {}",
                output.width
            )));
        }
        if output.height == 0 || !output.height.is_multiple_of(2) {
            return Err(PackerError::InvalidDimensions(format!(
                "output tile height must be non-zero and even (YUV420P subsampling), got {}",
                output.height
            )));
        }

        let device = gpu.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("yuv420p_stack_pack"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/yuv420p_stack_pack.wgsl").into(),
            ),
        });

        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let tex_ty = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("yuv_stack_pack_bgl"),
            entries: &[
                entry(0, tex_ty),
                entry(1, tex_ty),
                entry(2, tex_ty),
                entry(
                    3,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(
                    4,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    5,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("yuv_stack_pack_pl"),
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
        });
        let make_pipeline = |label, entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipeline_y = make_pipeline("yuv_stack_pack_y", "pack_y");
        let pipeline_u = make_pipeline("yuv_stack_pack_u", "pack_u");
        let pipeline_v = make_pipeline("yuv_stack_pack_v", "pack_v");
        let pipeline_uv_nv12 = make_pipeline("yuv_stack_pack_uv_nv12", "pack_uv_from_nv12");
        let sampler = video_sampler(device);

        let atlas_w = output.width * layout.cols;
        let atlas_h = output.height * layout.rows;
        let y_plane_bytes = atlas_w * atlas_h;
        let uv_plane_bytes = (atlas_w / 2) * (atlas_h / 2);
        let atlas_bytes = (y_plane_bytes + 2 * uv_plane_bytes) as usize;

        let atlas_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv_stack_pack_atlas"),
            size: atlas_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ring = StagingRing::new(device, atlas_bytes, "yuv_stack_pack");
        let params_buffers = (0..layout.capacity())
            .map(|i| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("yuv_stack_pack_params_{i}")),
                    size: std::mem::size_of::<PackParams>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let dummy_v_view = video_plane(device, 1, 1, wgpu::TextureFormat::R8Unorm)
            .create_view(&Default::default());

        Ok(Self {
            source_format,
            full_range: false,
            pipeline_y,
            pipeline_u,
            pipeline_v,
            pipeline_uv_nv12,
            bind_group_layout,
            sampler,
            params_buffers,
            atlas_buffer,
            ring,
            layout,
            output,
            y_plane_bytes,
            uv_plane_bytes,
            dummy_v_view,
        })
    }

    /// Layout the packer was built for.
    pub fn layout(&self) -> &StackGridLayout {
        &self.layout
    }

    /// Atlas dimensions in Y-plane pixels.
    pub fn atlas_dims(&self) -> (u32, u32) {
        (
            self.output.width * self.layout.cols,
            self.output.height * self.layout.rows,
        )
    }

    /// Select full-range quantization for P010 input (default: limited range).
    pub fn set_full_range(&mut self, full_range: bool) {
        self.full_range = full_range;
    }

    /// Dispatch the plane-packing kernels for one tile slot.
    pub fn pack_tile(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        tile_index: u32,
        src_y: &wgpu::TextureView,
        src_u: &wgpu::TextureView,
        src_v: &wgpu::TextureView,
    ) {
        assert!(
            tile_index < self.layout.capacity(),
            "tile_index {tile_index} out of range (capacity {})",
            self.layout.capacity()
        );

        let atlas_w = self.output.width * self.layout.cols;
        let p010 = self.source_format == SourceFormat::Nv12
            && matches!(
                src_y.texture().format(),
                wgpu::TextureFormat::R16Unorm | wgpu::TextureFormat::P010
            );
        let params = PackParams {
            tile_y_row_offset: (tile_index / self.layout.cols) * self.output.height,
            tile_y_col_offset: (tile_index % self.layout.cols) * self.output.width,
            out_tile_width: self.output.width,
            out_tile_height: self.output.height,
            atlas_y_stride: atlas_w,
            atlas_uv_stride: atlas_w / 2,
            y_plane_u32_offset: 0,
            u_plane_u32_offset: self.y_plane_bytes / 4,
            v_plane_u32_offset: (self.y_plane_bytes + self.uv_plane_bytes) / 4,
            sample_encoding: u32::from(p010) * (1 + u32::from(self.full_range)),
        };
        gpu.queue().write_buffer(
            &self.params_buffers[tile_index as usize],
            0,
            bytemuck::bytes_of(&params),
        );

        let bind_group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("yuv_stack_pack_bg_tile_{tile_index}")),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_y),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src_u),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(src_v),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.atlas_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.params_buffers[tile_index as usize].as_entire_binding(),
                },
            ],
        });

        let y_groups_x = self.output.width.div_ceil(32);
        let y_groups_y = self.output.height.div_ceil(8);
        let uv_groups_x = (self.output.width / 2).div_ceil(32);
        let uv_groups_y = (self.output.height / 2).div_ceil(8);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&format!("yuv_stack_pack_pass_tile_{tile_index}")),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind_group, &[]);
        pass.set_pipeline(&self.pipeline_y);
        pass.dispatch_workgroups(y_groups_x, y_groups_y, 1);

        match self.source_format {
            SourceFormat::Yuv420p => {
                pass.set_pipeline(&self.pipeline_u);
                pass.dispatch_workgroups(uv_groups_x, uv_groups_y, 1);
                pass.set_pipeline(&self.pipeline_v);
                pass.dispatch_workgroups(uv_groups_x, uv_groups_y, 1);
            }
            SourceFormat::Nv12 => {
                pass.set_pipeline(&self.pipeline_uv_nv12);
                pass.dispatch_workgroups(uv_groups_x, uv_groups_y, 1);
            }
        }
    }

    /// Pack a tile from an explicit [`StackedPackSource`].
    pub fn pack_tile_from_views(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        tile_index: u32,
        source: StackedPackSource<'_>,
    ) {
        match (self.source_format, source) {
            (SourceFormat::Yuv420p, StackedPackSource::Yuv420p { y, u, v }) => {
                self.pack_tile(gpu, encoder, tile_index, y, u, v);
            }
            (SourceFormat::Nv12, StackedPackSource::Nv12 { y, uv }) => {
                self.pack_tile(gpu, encoder, tile_index, y, uv, &self.dummy_v_view);
            }
            (want, _) => {
                debug_assert!(
                    false,
                    "YuvStackPacker: source_format mismatch (configured for {want:?})"
                );
                log::error!(
                    "YuvStackPacker::pack_tile_from_views: source_format mismatch \
                     (configured={want:?}); skipping tile {tile_index}"
                );
            }
        }
    }

    /// Copy the atlas buffer into the next staging slot.
    pub fn copy_to_staging(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.ring.enqueue_copy(encoder, &self.atlas_buffer);
    }

    /// Poll for the frame two submits ago; returns `None` during the 2-frame warmup.
    pub fn poll_ready(&mut self, gpu: &GpuContext) -> Option<StackedAtlas> {
        let dims = self.atlas_dims();
        let y_end = self.y_plane_bytes as usize;
        let uv_len = self.uv_plane_bytes as usize;
        self.ring
            .poll_ready(gpu)
            .ok()
            .flatten()
            .map(|bytes| split_atlas(bytes, dims, y_end, uv_len))
    }

    pub(crate) fn read_oldest(&mut self, gpu: &GpuContext) -> Option<StackedAtlas> {
        let dims = self.atlas_dims();
        let y_end = self.y_plane_bytes as usize;
        let uv_len = self.uv_plane_bytes as usize;
        self.ring
            .flush_next(gpu)
            .ok()
            .flatten()
            .map(|bytes| split_atlas(bytes, dims, y_end, uv_len))
    }
}

fn split_atlas(
    bytes: &[u8],
    (width, height): (u32, u32),
    y_end: usize,
    uv_len: usize,
) -> StackedAtlas {
    let u_end = y_end + uv_len;
    StackedAtlas {
        y: bytes[..y_end].to_vec(),
        u: bytes[y_end..u_end].to_vec(),
        v: bytes[u_end..u_end + uv_len].to_vec(),
        width,
        height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_plane(
        gpu: &GpuContext,
        w: u32,
        h: u32,
        format: wgpu::TextureFormat,
        pixel: &[u8],
    ) -> wgpu::TextureView {
        let texture = video_plane(gpu.device(), w, h, format);
        crate::render::renderer::write_video_plane(
            gpu,
            &texture,
            &pixel.repeat((w * h) as usize),
            w * pixel.len() as u32,
        );
        texture.create_view(&Default::default())
    }

    fn assert_two_tile_atlas(atlas: &StackedAtlas, top: [u8; 3], bot: [u8; 3]) {
        assert_eq!((atlas.width, atlas.height), (8, 16));
        for (plane, a, b, split) in [
            (&atlas.y, top[0], bot[0], 64usize),
            (&atlas.u, top[1], bot[1], 16),
            (&atlas.v, top[2], bot[2], 16),
        ] {
            assert!(plane[..split].iter().all(|&v| v == a));
            assert!(plane[split..].iter().all(|&v| v == b));
        }
    }

    fn pump_packer(
        packer: &mut YuvStackPacker,
        gpu: &GpuContext,
        dispatch: impl Fn(&mut wgpu::CommandEncoder, &YuvStackPacker),
    ) -> StackedAtlas {
        for _ in 0..8 {
            let mut enc = gpu.device().create_command_encoder(&Default::default());
            dispatch(&mut enc, packer);
            packer.copy_to_staging(&mut enc);
            gpu.queue().submit(Some(enc.finish()));
            if let Some(atlas) = packer.poll_ready(gpu) {
                return atlas;
            }
        }
        panic!("packer never produced a frame after 8 submits");
    }

    #[test]
    #[ignore = "requires a GPU (wgpu adapter init)"]
    fn vstack_yuv420p_unscaled_and_downscaled_and_nv12_round_trip() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let layout = StackGridLayout::vstack(8, 8, 2).unwrap();
        let r8 = |w, h, v| make_plane(&gpu, w, h, wgpu::TextureFormat::R8Unorm, &[v]);

        for (src, output, top, bot) in [
            (
                8u32,
                OutputTileSize::unscaled(8, 8),
                [100u8, 110, 120],
                [200u8, 210, 220],
            ),
            (
                16,
                OutputTileSize::scaled(8, 8),
                [77, 88, 99],
                [177, 188, 199],
            ),
        ] {
            let mut packer =
                YuvStackPacker::new(&gpu, layout, output, SourceFormat::Yuv420p).unwrap();
            let (ly, lu, lv) = (
                r8(src, src, top[0]),
                r8(src / 2, src / 2, top[1]),
                r8(src / 2, src / 2, top[2]),
            );
            let (ry, ru, rv) = (
                r8(src, src, bot[0]),
                r8(src / 2, src / 2, bot[1]),
                r8(src / 2, src / 2, bot[2]),
            );
            let atlas = pump_packer(&mut packer, &gpu, |enc, p| {
                p.pack_tile(&gpu, enc, 0, &ly, &lu, &lv);
                p.pack_tile(&gpu, enc, 1, &ry, &ru, &rv);
            });
            assert_two_tile_atlas(&atlas, top, bot);
        }

        let mut packer = YuvStackPacker::new(
            &gpu,
            layout,
            OutputTileSize::unscaled(8, 8),
            SourceFormat::Nv12,
        )
        .unwrap();
        let ly = r8(8, 8, 50);
        let luv = make_plane(&gpu, 4, 4, wgpu::TextureFormat::Rg8Unorm, &[60, 70]);
        let ry = r8(8, 8, 150);
        let ruv = make_plane(&gpu, 4, 4, wgpu::TextureFormat::Rg8Unorm, &[160, 170]);
        let atlas = pump_packer(&mut packer, &gpu, |enc, p| {
            p.pack_tile_from_views(&gpu, enc, 0, StackedPackSource::Nv12 { y: &ly, uv: &luv });
            p.pack_tile_from_views(&gpu, enc, 1, StackedPackSource::Nv12 { y: &ry, uv: &ruv });
        });
        assert_two_tile_atlas(&atlas, [50, 60, 70], [150, 160, 170]);
    }

    #[test]
    #[ignore = "requires a GPU (wgpu adapter init)"]
    fn p010_vstack_packs_range_aware_codes() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let layout = StackGridLayout::vstack(8, 8, 2).unwrap();
        let mut packer = YuvStackPacker::new(
            &gpu,
            layout,
            OutputTileSize::unscaled(8, 8),
            SourceFormat::Nv12,
        )
        .unwrap();

        for (full_range, [y_code, u_code, v_code], expected) in [
            (false, [940u16, 960, 512], [235u8, 240, 128]),
            (false, [942, 66, 510], [236, 17, 128]),
            (true, [1023, 1023, 512], [255, 255, 128]),
            (true, [512, 0, 515], [128, 0, 129]),
        ] {
            packer.set_full_range(full_range);
            let y_bytes = (y_code << 6).to_le_bytes();
            let uv_words = [u_code << 6, v_code << 6];
            let y = make_plane(&gpu, 8, 8, wgpu::TextureFormat::R16Unorm, &y_bytes);
            let uv = make_plane(
                &gpu,
                4,
                4,
                wgpu::TextureFormat::Rg16Unorm,
                bytemuck::cast_slice(&uv_words),
            );
            let mut encoder = gpu.device().create_command_encoder(&Default::default());
            for tile in 0..2 {
                packer.pack_tile_from_views(
                    &gpu,
                    &mut encoder,
                    tile,
                    StackedPackSource::Nv12 { y: &y, uv: &uv },
                );
            }
            packer.copy_to_staging(&mut encoder);
            gpu.queue().submit(Some(encoder.finish()));
            let atlas = packer.read_oldest(&gpu).expect("packed atlas");
            for (plane, code) in [&atlas.y, &atlas.u, &atlas.v].into_iter().zip(expected) {
                assert_eq!(plane[0], code);
                assert!(plane.iter().all(|&actual| actual == code));
            }
        }
    }

    #[test]
    fn rejects_zero_output_tile_dimensions() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let layout = StackGridLayout::vstack(8, 8, 2).unwrap();
        for (w, h) in [(0, 8), (8, 0)] {
            let err = YuvStackPacker::new(
                &gpu,
                layout,
                OutputTileSize::unscaled(w, h),
                SourceFormat::Yuv420p,
            )
            .err()
            .expect("zero tile dimensions must be rejected");
            assert!(matches!(err, PackerError::InvalidDimensions(_)));
        }
    }
}
