//! GPU YUV420P stacked-video packer with optional downscale and triple-buffered readback.

use super::{GpuContext, GpuError, staging_ring::StagingRing};
use crate::log_throttle::{LogThrottle, ThrottleEmission};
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
    pub fn vstack(width: u32, height: u32, n: u32) -> Option<Self> {
        Self::grid(width, height, n, 1)
    }

    /// Generic `rows x cols` grid where all tiles share dimensions.
    pub fn grid(width: u32, height: u32, rows: u32, cols: u32) -> Option<Self> {
        (width > 0
            && height > 0
            && rows > 0
            && cols > 0
            && width.is_multiple_of(2)
            && height.is_multiple_of(2))
        .then_some(Self { rows, cols })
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
    orientation: u32,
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
    pub fn unscaled(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Downscale to `(w, h)`. `w` must be divisible by 8 and `h` must be even.
    pub fn scaled(width: u32, height: u32) -> Self {
        Self { width, height }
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

/// Borrowed packed YUV420P atlas planes backed by the packer's staging ring.
#[derive(Debug, Clone, Copy)]
pub struct StackedAtlas<'a> {
    /// Y plane, `width * height` bytes.
    pub y: &'a [u8],
    /// U plane, `(width / 2) * (height / 2)` bytes.
    pub u: &'a [u8],
    /// V plane, `(width / 2) * (height / 2)` bytes.
    pub v: &'a [u8],
    /// Atlas Y-plane width.
    pub width: u32,
    /// Atlas Y-plane height.
    pub height: u32,
}

/// Per-tile throttle state for repeating source-format mismatch errors.
struct TileMismatchThrottles {
    per_tile: Vec<LogThrottle>,
    overflow: LogThrottle,
}

impl TileMismatchThrottles {
    fn new(capacity: usize) -> Self {
        Self {
            per_tile: vec![LogThrottle::new(); capacity],
            overflow: LogThrottle::new(),
        }
    }

    fn record(
        &mut self,
        tile_index: u32,
        want: SourceFormat,
        got: SourceFormat,
    ) -> Option<ThrottleEmission> {
        if let Some(throttle) = self.per_tile.get_mut(tile_index as usize) {
            throttle.record_args(format_args!("{want:?}:{got:?}"))
        } else {
            self.overflow
                .record_args(format_args!("{tile_index}:{want:?}:{got:?}"))
        }
    }

    fn reset(&mut self, tile_index: u32) {
        if let Some(throttle) = self.per_tile.get_mut(tile_index as usize) {
            throttle.reset();
        }
    }
}

/// GPU-accelerated stacked-video packer with triple-buffered readback.
pub struct YuvStackPacker {
    source_format: SourceFormat,
    full_range: bool,
    orientations: Vec<u32>,
    pipelines: [wgpu::ComputePipeline; 4], // y, u, v, uv_nv12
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
    mismatch_throttles: TileMismatchThrottles,
}

fn checked_atlas_layout(
    layout: StackGridLayout,
    output: OutputTileSize,
    max_buffer_size: u64,
    max_storage_binding: u64,
) -> Result<(u32, u32, usize), PackerError> {
    if output.width == 0
        || !output.width.is_multiple_of(8)
        || output.height == 0
        || !output.height.is_multiple_of(2)
    {
        return Err(PackerError::InvalidDimensions(format!(
            "output tile dimensions must be nonzero with width divisible by 8 and even height, got {}x{}",
            output.width, output.height
        )));
    }
    let _slots = layout.rows.checked_mul(layout.cols).ok_or_else(|| {
        PackerError::InvalidDimensions(format!(
            "atlas grid slot count {}x{} overflows u32",
            layout.rows, layout.cols
        ))
    })?;
    let atlas_w = output.width.checked_mul(layout.cols).ok_or_else(|| {
        PackerError::InvalidDimensions(format!(
            "atlas width {} * {} overflows u32",
            output.width, layout.cols
        ))
    })?;
    let atlas_h = output.height.checked_mul(layout.rows).ok_or_else(|| {
        PackerError::InvalidDimensions(format!(
            "atlas height {} * {} overflows u32",
            output.height, layout.rows
        ))
    })?;
    let y_plane_bytes = atlas_w.checked_mul(atlas_h).ok_or_else(|| {
        PackerError::InvalidDimensions(format!(
            "atlas Y plane size {atlas_w}x{atlas_h} overflows u32"
        ))
    })?;
    let uv_plane_bytes = (atlas_w / 2).checked_mul(atlas_h / 2).ok_or_else(|| {
        PackerError::InvalidDimensions(format!(
            "atlas UV plane size {}x{} overflows u32",
            atlas_w / 2,
            atlas_h / 2
        ))
    })?;
    let atlas_bytes_u32 = uv_plane_bytes
        .checked_mul(2)
        .and_then(|uv2| y_plane_bytes.checked_add(uv2))
        .ok_or_else(|| {
            PackerError::InvalidDimensions(format!(
                "atlas buffer size for {atlas_w}x{atlas_h} overflows u32"
            ))
        })?;
    let limit = max_buffer_size.min(max_storage_binding);
    if u64::from(atlas_bytes_u32) > limit {
        return Err(PackerError::InvalidDimensions(format!(
            "atlas buffer size {atlas_bytes_u32} bytes for {atlas_w}x{atlas_h} exceeds GPU limit {limit} bytes"
        )));
    }
    let atlas_bytes = usize::try_from(atlas_bytes_u32).map_err(|_| {
        PackerError::InvalidDimensions(format!(
            "atlas buffer size {atlas_bytes_u32} bytes exceeds host usize"
        ))
    })?;
    Ok((y_plane_bytes, uv_plane_bytes, atlas_bytes))
}

impl YuvStackPacker {
    /// Create a packer for a given layout, output tile size, and source format.
    pub fn new(
        gpu: &GpuContext,
        layout: StackGridLayout,
        output: OutputTileSize,
        source_format: SourceFormat,
    ) -> Result<Self, PackerError> {
        let dev = gpu.device();
        let limits = dev.limits();
        let (y_plane_bytes, uv_plane_bytes, atlas_bytes) = checked_atlas_layout(
            layout,
            output,
            limits.max_buffer_size,
            u64::from(limits.max_storage_buffer_binding_size),
        )?;
        let shader = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("yuv420p_stack_pack"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/yuv420p_stack_pack.wgsl").into(),
            ),
        });
        let bgl_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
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
        let buf_ty = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let bind_group_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("yuv_stack_pack_bgl"),
            entries: &[
                bgl_entry(0, tex_ty),
                bgl_entry(1, tex_ty),
                bgl_entry(2, tex_ty),
                bgl_entry(
                    3,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                bgl_entry(
                    4,
                    buf_ty(wgpu::BufferBindingType::Storage { read_only: false }),
                ),
                bgl_entry(5, buf_ty(wgpu::BufferBindingType::Uniform)),
            ],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("yuv_stack_pack_pl"),
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
        });
        let pipelines = ["pack_y", "pack_u", "pack_v", "pack_uv_from_nv12"].map(|ep| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(ep),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let mk_buf = |size, usage| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let atlas_buffer = mk_buf(
            atlas_bytes as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let params_buffers = (0..layout.capacity())
            .map(|_| {
                mk_buf(
                    std::mem::size_of::<PackParams>() as u64,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                )
            })
            .collect();
        Ok(Self {
            source_format,
            full_range: false,
            orientations: vec![0; layout.capacity() as usize],
            pipelines,
            bind_group_layout,
            sampler: video_sampler(dev),
            params_buffers,
            atlas_buffer,
            ring: StagingRing::new(dev, atlas_bytes, "yuv_stack_pack"),
            layout,
            output,
            y_plane_bytes,
            uv_plane_bytes,
            dummy_v_view: video_plane(dev, 1, 1, wgpu::TextureFormat::R8Unorm)
                .create_view(&Default::default()),
            mismatch_throttles: TileMismatchThrottles::new(layout.capacity() as usize),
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

    pub(crate) fn set_orientations(&mut self, orientations: &[u32]) {
        self.orientations.clear();
        self.orientations.extend_from_slice(orientations);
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
            "tile_index {tile_index} out of range"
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
            orientation: self
                .orientations
                .get(tile_index as usize)
                .copied()
                .unwrap_or(0),
        };
        gpu.queue().write_buffer(
            &self.params_buffers[tile_index as usize],
            0,
            bytemuck::bytes_of(&params),
        );
        let e = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bind_group_layout,
            entries: &[
                e(0, wgpu::BindingResource::TextureView(src_y)),
                e(1, wgpu::BindingResource::TextureView(src_u)),
                e(2, wgpu::BindingResource::TextureView(src_v)),
                e(3, wgpu::BindingResource::Sampler(&self.sampler)),
                e(4, self.atlas_buffer.as_entire_binding()),
                e(
                    5,
                    self.params_buffers[tile_index as usize].as_entire_binding(),
                ),
            ],
        });
        let (yx, yy) = (
            self.output.width.div_ceil(32),
            self.output.height.div_ceil(8),
        );
        let (uvx, uvy) = (
            (self.output.width / 2).div_ceil(32),
            (self.output.height / 2).div_ceil(8),
        );
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &bg, &[]);
        pass.set_pipeline(&self.pipelines[0]);
        pass.dispatch_workgroups(yx, yy, 1);
        match self.source_format {
            SourceFormat::Yuv420p => {
                for p in [&self.pipelines[1], &self.pipelines[2]] {
                    pass.set_pipeline(p);
                    pass.dispatch_workgroups(uvx, uvy, 1);
                }
            }
            SourceFormat::Nv12 => {
                pass.set_pipeline(&self.pipelines[3]);
                pass.dispatch_workgroups(uvx, uvy, 1);
            }
        }
    }

    /// Pack a tile from an explicit [`StackedPackSource`].
    pub fn pack_tile_from_views(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        tile_index: u32,
        source: StackedPackSource<'_>,
    ) {
        match (self.source_format, source) {
            (SourceFormat::Yuv420p, StackedPackSource::Yuv420p { y, u, v }) => {
                self.mismatch_throttles.reset(tile_index);
                self.pack_tile(gpu, encoder, tile_index, y, u, v);
            }
            (SourceFormat::Nv12, StackedPackSource::Nv12 { y, uv }) => {
                self.mismatch_throttles.reset(tile_index);
                self.pack_tile(gpu, encoder, tile_index, y, uv, &self.dummy_v_view);
            }
            (want, got_source) => {
                let got = match got_source {
                    StackedPackSource::Yuv420p { .. } => SourceFormat::Yuv420p,
                    StackedPackSource::Nv12 { .. } => SourceFormat::Nv12,
                };
                debug_assert!(
                    false,
                    "YuvStackPacker: source_format mismatch (expected {want:?}, got {got:?})"
                );
                if let Some(emit) = self.mismatch_throttles.record(tile_index, want, got) {
                    log::error!(
                        "YuvStackPacker: source_format mismatch (expected {want:?}, got {got:?}); skipping tile {tile_index}{}",
                        emit.suffix()
                    );
                }
            }
        }
    }

    /// Copy the atlas buffer into the next staging slot.
    pub fn copy_to_staging(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.ring.enqueue_copy(encoder, &self.atlas_buffer, ());
    }

    /// Record the queue submission index for the most recent [`Self::copy_to_staging`]
    /// so readback waits only for that slot's GPU work.
    pub(crate) fn record_submission(&mut self, submission: wgpu::SubmissionIndex) {
        self.ring.record_submission(submission);
    }

    fn split_atlas(
        bytes: &[u8],
        width: u32,
        height: u32,
        y_plane_bytes: u32,
        uv_plane_bytes: u32,
    ) -> StackedAtlas<'_> {
        let (y_end, uv_len) = (y_plane_bytes as usize, uv_plane_bytes as usize);
        let u_end = y_end + uv_len;
        StackedAtlas {
            y: &bytes[..y_end],
            u: &bytes[y_end..u_end],
            v: &bytes[u_end..u_end + uv_len],
            width,
            height,
        }
    }

    /// Poll for the frame two submits ago; returns `Ok(None)` during the 2-frame warmup.
    ///
    /// Returned plane slices borrow directly from the internal staging ring without
    /// copying or allocating per frame.
    pub fn poll_ready(&mut self, gpu: &GpuContext) -> Result<Option<StackedAtlas<'_>>, GpuError> {
        let (width, height) = self.atlas_dims();
        let (y_bytes, uv_bytes) = (self.y_plane_bytes, self.uv_plane_bytes);
        Ok(self
            .ring
            .poll_ready(gpu)?
            .map(|(bytes, ())| Self::split_atlas(bytes, width, height, y_bytes, uv_bytes)))
    }

    pub(crate) fn read_oldest(
        &mut self,
        gpu: &GpuContext,
    ) -> Result<Option<StackedAtlas<'_>>, GpuError> {
        let (width, height) = self.atlas_dims();
        let (y_bytes, uv_bytes) = (self.y_plane_bytes, self.uv_plane_bytes);
        Ok(self
            .ring
            .flush_next(gpu)?
            .map(|(bytes, ())| Self::split_atlas(bytes, width, height, y_bytes, uv_bytes)))
    }

    pub(crate) fn discard_pending(&mut self) {
        self.ring.discard_pending();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(
        gpu: &GpuContext,
        w: u32,
        h: u32,
        fmt: wgpu::TextureFormat,
        px: &[u8],
    ) -> wgpu::TextureView {
        let t = video_plane(gpu.device(), w, h, fmt);
        crate::render::renderer::write_video_plane(
            gpu,
            &t,
            &px.repeat((w * h) as usize),
            w * px.len() as u32,
        );
        t.create_view(&Default::default())
    }

    #[test]
    fn checked_atlas_layout_rejects_overflow_and_gpu_limit_excess() {
        let layout = StackGridLayout::vstack(8, 8, 2).unwrap();
        // Valid layout within limits succeeds.
        assert_eq!(
            checked_atlas_layout(layout, OutputTileSize::unscaled(8, 8), 1024, 1024).unwrap(),
            (128, 32, 192)
        );
        // Width/height multiplication overflow.
        assert!(matches!(
            checked_atlas_layout(
                StackGridLayout::grid(8, 8, u32::MAX, 1).unwrap(),
                OutputTileSize::unscaled(8, 2),
                u64::MAX,
                u64::MAX,
            ),
            Err(PackerError::InvalidDimensions(_))
        ));
        // Plane byte count overflow (65536 * 65536 exceeds u32).
        assert!(matches!(
            checked_atlas_layout(
                StackGridLayout::vstack(8, 8, 2).unwrap(),
                OutputTileSize::unscaled(65_536, 32_768),
                u64::MAX,
                u64::MAX,
            ),
            Err(PackerError::InvalidDimensions(_))
        ));
        // Total atlas bytes exceeds GPU storage binding limit.
        assert!(matches!(
            checked_atlas_layout(layout, OutputTileSize::unscaled(8, 8), 1024, 128),
            Err(PackerError::InvalidDimensions(_))
        ));
        // Total atlas bytes exceeds GPU max buffer size.
        assert!(matches!(
            checked_atlas_layout(layout, OutputTileSize::unscaled(8, 8), 128, 1024),
            Err(PackerError::InvalidDimensions(_))
        ));
    }

    #[test]
    fn mismatch_throttles_track_tiles_independently_and_reset_on_recovery() {
        let mut throttles = TileMismatchThrottles::new(2);
        let mut tile0_emitted = Vec::new();
        for _ in 0..8 {
            if let Some(emit) = throttles.record(0, SourceFormat::Nv12, SourceFormat::Yuv420p) {
                tile0_emitted.push((emit.occurrence, emit.suppressed));
            }
            // Tile 1 succeeding every frame must not reset tile 0's throttle.
            throttles.reset(1);
        }
        assert_eq!(tile0_emitted, vec![(1, 0), (2, 0), (4, 1), (8, 3)]);

        // Tile 0 recovery resets its throttle so a later mismatch logs immediately.
        throttles.reset(0);
        assert_eq!(
            throttles.record(0, SourceFormat::Nv12, SourceFormat::Yuv420p),
            Some(ThrottleEmission {
                occurrence: 1,
                suppressed: 0,
            })
        );

        // Out-of-range tile indices fall back without panicking.
        assert_eq!(
            throttles.record(9, SourceFormat::Nv12, SourceFormat::Yuv420p),
            Some(ThrottleEmission {
                occurrence: 1,
                suppressed: 0,
            })
        );
        assert_eq!(
            throttles.record(9, SourceFormat::Nv12, SourceFormat::Yuv420p),
            Some(ThrottleEmission {
                occurrence: 2,
                suppressed: 0,
            })
        );
        assert_eq!(
            throttles.record(9, SourceFormat::Nv12, SourceFormat::Yuv420p),
            None
        );
    }

    #[test]
    fn split_atlas_borrows_ring_bytes_without_copying() {
        let mut backing = Vec::with_capacity(64 + 16 + 16);
        backing.extend((0u8..64).map(|i| i.wrapping_add(1)));
        backing.extend((0u8..16).map(|i| i.wrapping_add(100)));
        backing.extend((0u8..16).map(|i| i.wrapping_add(200)));
        let atlas = YuvStackPacker::split_atlas(&backing, 8, 8, 64, 16);
        assert_eq!((atlas.width, atlas.height), (8, 8));
        assert_eq!(atlas.y, &backing[..64]);
        assert_eq!(atlas.u, &backing[64..80]);
        assert_eq!(atlas.v, &backing[80..96]);
        assert_eq!(atlas.y.as_ptr(), backing.as_ptr());
        assert_eq!(atlas.u.as_ptr(), unsafe { backing.as_ptr().add(64) });
        assert_eq!(atlas.v.as_ptr(), unsafe { backing.as_ptr().add(80) });
    }

    #[test]
    fn rejects_zero_output_tile_dimensions() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let layout = StackGridLayout::vstack(8, 8, 2).unwrap();
        for (w, h) in [(0, 8), (8, 0)] {
            assert!(matches!(
                YuvStackPacker::new(
                    &gpu,
                    layout,
                    OutputTileSize::unscaled(w, h),
                    SourceFormat::Yuv420p
                ),
                Err(PackerError::InvalidDimensions(_))
            ));
        }
    }

    #[test]
    #[ignore = "requires a GPU (wgpu adapter init)"]
    fn vstack_yuv420p_nv12_and_p010_round_trip() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let layout = StackGridLayout::vstack(8, 8, 2).unwrap();
        let r8 = |w, h, v| plane(&gpu, w, h, wgpu::TextureFormat::R8Unorm, &[v]);
        let check = |a: &StackedAtlas<'_>, top: [u8; 3], bot: [u8; 3]| {
            assert_eq!((a.width, a.height), (8, 16));
            for (p, x, y, split) in [
                (a.y, top[0], bot[0], 64),
                (a.u, top[1], bot[1], 16),
                (a.v, top[2], bot[2], 16),
            ] {
                assert!(p[..split].iter().all(|&v| v == x) && p[split..].iter().all(|&v| v == y));
            }
        };
        let pump_and_check = |p: &mut YuvStackPacker,
                              f: &dyn Fn(&mut wgpu::CommandEncoder, &mut YuvStackPacker),
                              top: [u8; 3],
                              bot: [u8; 3]| {
            for _ in 0..8 {
                let mut enc = gpu.device().create_command_encoder(&Default::default());
                f(&mut enc, p);
                p.copy_to_staging(&mut enc);
                gpu.queue().submit(Some(enc.finish()));
                if let Some(a) = p.poll_ready(&gpu).unwrap() {
                    check(&a, top, bot);
                    return;
                }
            }
            panic!("packer never produced frame")
        };
        for (s, out, top, bot) in [
            (
                8u32,
                OutputTileSize::unscaled(8, 8),
                [100u8, 110, 120],
                [200, 210, 220],
            ),
            (
                16,
                OutputTileSize::scaled(8, 8),
                [77, 88, 99],
                [177, 188, 199],
            ),
        ] {
            let mut p = YuvStackPacker::new(&gpu, layout, out, SourceFormat::Yuv420p).unwrap();
            let (ly, lu, lv) = (
                r8(s, s, top[0]),
                r8(s / 2, s / 2, top[1]),
                r8(s / 2, s / 2, top[2]),
            );
            let (ry, ru, rv) = (
                r8(s, s, bot[0]),
                r8(s / 2, s / 2, bot[1]),
                r8(s / 2, s / 2, bot[2]),
            );
            pump_and_check(
                &mut p,
                &|e, pk| {
                    pk.pack_tile(&gpu, e, 0, &ly, &lu, &lv);
                    pk.pack_tile(&gpu, e, 1, &ry, &ru, &rv);
                },
                top,
                bot,
            );
        }
        let mut p = YuvStackPacker::new(
            &gpu,
            layout,
            OutputTileSize::unscaled(8, 8),
            SourceFormat::Nv12,
        )
        .unwrap();
        let (ly, luv) = (
            r8(8, 8, 50),
            plane(&gpu, 4, 4, wgpu::TextureFormat::Rg8Unorm, &[60, 70]),
        );
        let (ry, ruv) = (
            r8(8, 8, 150),
            plane(&gpu, 4, 4, wgpu::TextureFormat::Rg8Unorm, &[160, 170]),
        );
        pump_and_check(
            &mut p,
            &|e, pk| {
                pk.pack_tile_from_views(&gpu, e, 0, StackedPackSource::Nv12 { y: &ly, uv: &luv });
                pk.pack_tile_from_views(&gpu, e, 1, StackedPackSource::Nv12 { y: &ry, uv: &ruv });
            },
            [50, 60, 70],
            [150, 160, 170],
        );
        while p.read_oldest(&gpu).unwrap().is_some() {}
        // Verify FIFO ordering across full 3-slot staging ring wraparound and flush.
        let mut observed = Vec::new();
        let seq: Vec<u8> = (10..17).map(|i| i * 10).collect();
        for &val in &seq {
            let ty = r8(8, 8, val);
            let tuv = plane(&gpu, 4, 4, wgpu::TextureFormat::Rg8Unorm, &[128, 128]);
            let by = r8(8, 8, val.wrapping_add(5));
            let buv = plane(&gpu, 4, 4, wgpu::TextureFormat::Rg8Unorm, &[128, 128]);
            let mut enc = gpu.device().create_command_encoder(&Default::default());
            p.pack_tile_from_views(
                &gpu,
                &mut enc,
                0,
                StackedPackSource::Nv12 { y: &ty, uv: &tuv },
            );
            p.pack_tile_from_views(
                &gpu,
                &mut enc,
                1,
                StackedPackSource::Nv12 { y: &by, uv: &buv },
            );
            p.copy_to_staging(&mut enc);
            gpu.queue().submit(Some(enc.finish()));
            if let Some(a) = p.poll_ready(&gpu).unwrap() {
                observed.push((a.y[0], a.y[64]));
            }
        }
        while let Some(a) = p.read_oldest(&gpu).unwrap() {
            observed.push((a.y[0], a.y[64]));
        }
        let expected: Vec<(u8, u8)> = seq.iter().map(|&v| (v, v.wrapping_add(5))).collect();
        assert_eq!(observed, expected);
        for (full_range, [yc, uc, vc], exp) in [
            (false, [940u16, 960, 512], [235u8, 240, 128]),
            (true, [1023, 1023, 512], [255, 255, 128]),
        ] {
            p.set_full_range(full_range);
            let y = plane(
                &gpu,
                8,
                8,
                wgpu::TextureFormat::R16Unorm,
                &(yc << 6).to_le_bytes(),
            );
            let uv = plane(
                &gpu,
                4,
                4,
                wgpu::TextureFormat::Rg16Unorm,
                bytemuck::cast_slice(&[uc << 6, vc << 6]),
            );
            let mut enc = gpu.device().create_command_encoder(&Default::default());
            for tile in 0..2 {
                p.pack_tile_from_views(
                    &gpu,
                    &mut enc,
                    tile,
                    StackedPackSource::Nv12 { y: &y, uv: &uv },
                );
            }
            p.copy_to_staging(&mut enc);
            gpu.queue().submit(Some(enc.finish()));
            let a = p.read_oldest(&gpu).unwrap().unwrap();
            assert!(
                [a.y, a.u, a.v]
                    .into_iter()
                    .zip(exp)
                    .all(|(pl, c)| pl.iter().all(|&v| v == c))
            );
        }
    }
}
