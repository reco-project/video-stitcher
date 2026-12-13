//! Unified native GPU residency, import caching, and lookahead staging.
//!
//! Replaces platform-specific dispatch across the session and GPU executor with
//! one cohesive owner for lazy import caches, lookahead staging pools, and
//! backend-specific completion synchronization:
//! - Linux CUDA/Vulkan: exclusive leases pinned through [`NativeReadGuard`],
//!   staged into [`VramPool`](super::vram_pool::VramPool) for lookahead.
//! - Linux NVMM / VAAPI: DMA-BUF imports (cached by allocation identity for
//!   fixed NVMM capture pools, imported directly per frame for VAAPI
//!   `DRM_PRIME_2`), retired asynchronously via `DmaBufCompletion` on the
//!   immediate path and staged into [`VramPool`](super::vram_pool::VramPool) for lookahead.
//! - Apple Metal: `CVPixelBuffer` imports via `MetalTextureCache` with
//!   queue-completion retention; lookahead retains the pixel buffers directly.
//! - Windows D3D11VA: `D3D11` -> `DX12` shared staging pool sized for immediate
//!   or lookahead occupancy, synchronized against prior wgpu reads before
//!   overwriting any slot.

use std::marker::PhantomData;

use crate::geometry::RenderPose;
use crate::gpu::GpuContext;
use crate::render::pipeline::StitchPipeline;
use crate::render::renderer::GpuPixelFormat;
use crate::source::FrameSet;

#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "ios",
    target_os = "windows"
))]
use crate::source::NativeFrameSet;

/// Pins borrowed native surfaces through GPU read completion, including early
/// errors and unwinding.
///
/// Call [`finish`](Self::finish) on the normal path to propagate device-lost or
/// poll errors; `Drop` performs the same wait as a safety net.
pub(crate) struct NativeReadGuard<'a> {
    #[cfg(target_os = "linux")]
    device: Option<wgpu::Device>,
    _frame: PhantomData<&'a FrameSet>,
}

impl NativeReadGuard<'_> {
    /// Wait for all submitted GPU reads of the guarded frame to complete.
    pub(crate) fn finish(#[allow(unused_mut)] mut self) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        if let Some(device) = self.device.take() {
            reco_interop::gpu::wait_for_reads(&device)?;
        }
        Ok(())
    }
}

impl Drop for NativeReadGuard<'_> {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(device) = self.device.take()
            && let Err(error) = reco_interop::gpu::wait_for_reads(&device)
        {
            log::error!("{error}");
        }
    }
}

/// Self-contained imported plane views for one immediate render submission.
///
/// Borrows at most from the input [`NativeFrameSet`] (never from
/// [`NativeImporter`]), so callers may invoke mutable render/delivery methods
/// while holding the views and their completion guards alive.
#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "ios",
    target_os = "windows"
))]
pub(crate) enum ImportedNative<'a> {
    #[cfg(target_os = "linux")]
    Cuda(Vec<(&'a wgpu::TextureView, &'a wgpu::TextureView)>),
    #[cfg(target_os = "linux")]
    DmaBuf {
        views: Vec<(wgpu::TextureView, wgpu::TextureView)>,
        _textures: Vec<reco_interop::dmabuf::DmaBufTextures>,
        _reads: crate::stitch::dmabuf_completion::DmaBufRead,
    },
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    Metal {
        views: Vec<(wgpu::TextureView, wgpu::TextureView)>,
        _frame: reco_interop::metal::ImportedFrame,
        _marker: PhantomData<&'a ()>,
    },
    #[cfg(target_os = "windows")]
    D3d11 {
        views: Vec<(wgpu::TextureView, wgpu::TextureView)>,
        _marker: PhantomData<&'a ()>,
    },
}

#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "ios",
    target_os = "windows"
))]
impl ImportedNative<'_> {
    /// Borrow camera-ordered `(Y, UV)` plane views for rendering and replay.
    pub(crate) fn views(&self) -> Vec<(&wgpu::TextureView, &wgpu::TextureView)> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Cuda(views) => views.clone(),
            #[cfg(target_os = "linux")]
            Self::DmaBuf { views, .. } => views.iter().map(|(y, uv)| (y, uv)).collect(),
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            Self::Metal { views, .. } => views.iter().map(|(y, uv)| (y, uv)).collect(),
            #[cfg(target_os = "windows")]
            Self::D3d11 { views, .. } => views.iter().map(|(y, uv)| (y, uv)).collect(),
        }
    }
}

/// Lazily-populated native import and lookahead staging state for one
/// [`GpuExecutor`](crate::stitch::GpuExecutor).
///
/// Sessions that only consume host frames allocate nothing here.
#[derive(Default)]
pub(crate) struct NativeImporter {
    #[cfg(target_os = "linux")]
    vram_pool: Option<crate::gpu::vram_pool::VramPool>,
    #[cfg(target_os = "linux")]
    dmabuf_cache: Option<reco_interop::dmabuf::DmaBufTextureCache>,
    #[cfg(target_os = "linux")]
    dmabuf_completion: Option<crate::stitch::dmabuf_completion::DmaBufCompletion>,
    #[cfg(target_os = "linux")]
    prepared_dmabuf: Option<(u64, Vec<reco_interop::dmabuf::DmaBufTextures>)>,
    #[cfg(target_os = "linux")]
    last_staged_slot: Option<(u64, usize)>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    metal_cache: Option<reco_interop::metal::MetalTextureCache>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    metal_imports: u64,
    #[cfg(target_os = "windows")]
    d3d11_staging: Option<reco_interop::d3d11::D3d11StagingPool>,
}

impl NativeImporter {
    /// Whether this target stages native lookahead frames into a GPU pool
    /// (rather than retaining decoded native buffers directly like Metal).
    pub(crate) const fn uses_lookahead_pool() -> bool {
        cfg!(any(target_os = "linux", target_os = "windows"))
    }

    /// Whether a native lookahead staging pool is currently allocated.
    pub(crate) fn has_lookahead_pool(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.vram_pool.is_some()
        }
        #[cfg(target_os = "windows")]
        {
            self.d3d11_staging.is_some()
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            false
        }
    }

    /// Drop any allocated native lookahead staging pools (e.g. before a host run).
    pub(crate) fn clear_staging(&mut self) {
        #[cfg(target_os = "linux")]
        {
            self.vram_pool = None;
            self.last_staged_slot = None;
        }
        #[cfg(target_os = "windows")]
        {
            self.d3d11_staging = None;
        }
    }

    /// Validate that any already-allocated staging pool matches the upcoming run.
    pub(crate) fn validate_lookahead_pool(
        &self,
        sizes: &[(u32, u32)],
        pool_size: usize,
        pixel_format: GpuPixelFormat,
    ) -> Result<(), String> {
        let _ = (sizes, pool_size, pixel_format);
        #[cfg(target_os = "linux")]
        if self
            .vram_pool
            .as_ref()
            .is_some_and(|p| p.capacity() != pool_size || p.pixel_format != pixel_format)
        {
            return Err("lookahead pool size or pixel format changed; create a new session".into());
        }
        #[cfg(target_os = "windows")]
        if self
            .d3d11_staging
            .as_ref()
            .is_some_and(|p| !p.matches(sizes, pool_size, pixel_format))
        {
            return Err("D3D11 staging layout changed; create a new session".into());
        }
        Ok(())
    }

    /// Allocate the upfront VRAM lookahead pool when this platform uses one.
    pub(crate) fn create_lookahead_pool(
        &mut self,
        gpu: &GpuContext,
        pipeline: &StitchPipeline,
        slots: usize,
        pixel_format: GpuPixelFormat,
    ) -> Result<(), String> {
        let _ = (gpu, pipeline, slots, pixel_format);
        #[cfg(target_os = "linux")]
        if self.vram_pool.is_none() {
            let pool = crate::gpu::vram_pool::VramPool::new(gpu, pipeline, slots, pixel_format)?;
            self.vram_pool = Some(pool);
        }
        Ok(())
    }

    /// Begin a GPU read-completion scope for borrowed native frames (CUDA leases).
    pub(crate) fn begin_reads<'a>(
        gpu: &GpuContext,
        frame: &'a FrameSet,
    ) -> Option<NativeReadGuard<'a>> {
        let _ = gpu;
        #[cfg(target_os = "linux")]
        if matches!(frame, FrameSet::Native(NativeFrameSet::Cuda(_))) {
            return Some(NativeReadGuard {
                device: Some(gpu.device().clone()),
                _frame: PhantomData,
            });
        }
        let _ = frame;
        None
    }

    /// Stage native frames that require an upfront import or GPU-to-GPU copy
    /// before immediate-mode detection and rendering (Linux VAAPI DMA-BUF and
    /// Windows D3D11VA).
    ///
    /// Returns `Ok(true)` when staging/import occurred, `Ok(false)` when no-op.
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "windows"
    ))]
    pub(crate) fn prepare_immediate(
        &mut self,
        gpu: &GpuContext,
        sizes: &[(u32, u32)],
        native: &NativeFrameSet,
        sequence: u64,
        lookahead_frames: usize,
        pixel_format: GpuPixelFormat,
    ) -> Result<bool, String> {
        let _ = (gpu, sizes, native, sequence, lookahead_frames, pixel_format);
        #[cfg(target_os = "linux")]
        if let NativeFrameSet::DmaBuf(cameras) = native
            && !cameras.iter().all(|frame| frame.is_nvmm())
        {
            let imported = Self::import_uncached_dmabuf(gpu, cameras)?;
            self.prepared_dmabuf = Some((sequence, imported));
            return Ok(true);
        }
        #[cfg(target_os = "windows")]
        if let NativeFrameSet::D3d11(cameras) = native {
            self.stage_d3d11(
                gpu,
                sizes,
                cameras,
                sequence,
                lookahead_frames,
                pixel_format,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Stage native frames into a persistent lookahead slot, releasing borrowed
    /// decode/capture surfaces once this call returns `Ok(Some(slot))`.
    ///
    /// Returns `Ok(None)` when the backend retains native buffers directly
    /// (Metal) or no lookahead pool is configured.
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "windows"
    ))]
    pub(crate) fn stage_for_lookahead(
        &mut self,
        gpu: &GpuContext,
        sizes: &[(u32, u32)],
        native: &NativeFrameSet,
        sequence: u64,
        lookahead_frames: usize,
        pixel_format: GpuPixelFormat,
    ) -> Result<Option<usize>, String> {
        let _ = (gpu, sizes, sequence, lookahead_frames, pixel_format);
        match native {
            #[cfg(target_os = "linux")]
            NativeFrameSet::Cuda(cameras) => {
                let textures: Vec<_> = cameras.iter().map(|lease| lease.textures()).collect();
                self.stage_textures_to_pool(gpu, &textures)
            }
            #[cfg(target_os = "linux")]
            NativeFrameSet::DmaBuf(cameras) => {
                if self.vram_pool.is_none() {
                    return Ok(None);
                }
                let slot = if cameras.iter().all(|frame| frame.is_nvmm()) {
                    let imported = self.import_cached_dmabuf(gpu, cameras)?;
                    let refs: Vec<_> = imported.iter().map(|(y, uv)| (y, uv)).collect();
                    self.stage_textures_to_pool(gpu, &refs)?
                } else {
                    let imported = Self::import_uncached_dmabuf(gpu, cameras)?;
                    let refs: Vec<_> = imported
                        .iter()
                        .map(|tex| (&tex.y_texture, &tex.uv_texture))
                        .collect();
                    self.stage_textures_to_pool(gpu, &refs)?
                };
                if let Some(slot) = slot {
                    self.last_staged_slot = Some((sequence, slot));
                }
                Ok(slot)
            }
            #[cfg(target_os = "windows")]
            NativeFrameSet::D3d11(cameras) => self
                .stage_d3d11(
                    gpu,
                    sizes,
                    cameras,
                    sequence,
                    lookahead_frames,
                    pixel_format,
                )
                .map(Some),
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            NativeFrameSet::Metal(_) => Ok(None),
        }
    }

    /// Copy native plane textures into a VRAM lookahead pool slot and await completion.
    #[cfg(target_os = "linux")]
    pub(crate) fn stage_textures_to_pool(
        &mut self,
        gpu: &GpuContext,
        cameras: &[(&wgpu::Texture, &wgpu::Texture)],
    ) -> Result<Option<usize>, String> {
        let Some(pool) = self.vram_pool.as_mut() else {
            return Ok(None);
        };
        let slot = pool.acquire().ok_or_else(|| {
            format!(
                "VRAM pool exhausted ({} slots, {} available)",
                pool.capacity(),
                pool.available()
            )
        })?;
        pool.copy_from_textures(gpu, slot, cameras);
        if let Err(error) = reco_interop::gpu::wait_for_reads(gpu.device()) {
            pool.release(slot);
            return Err(error);
        }
        Ok(Some(slot))
    }

    /// Release a lookahead staging slot after its frame has been rendered.
    pub(crate) fn release_staged_slot(&mut self, slot: usize) {
        let _ = slot;
        #[cfg(target_os = "linux")]
        {
            if self.last_staged_slot.is_some_and(|(_, s)| s == slot) {
                self.last_staged_slot = None;
            }
            if let Some(pool) = self.vram_pool.as_mut() {
                pool.release(slot);
            }
        }
    }

    /// Import a native frame set for immediate rendering, returning self-contained
    /// plane views plus any completion guard required through queue submission.
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "windows"
    ))]
    pub(crate) fn import_for_render<'a>(
        &mut self,
        gpu: &GpuContext,
        sizes: &[(u32, u32)],
        native: &'a NativeFrameSet,
        sequence: u64,
    ) -> Result<ImportedNative<'a>, String> {
        let _ = (gpu, sizes, sequence);
        match native {
            #[cfg(target_os = "linux")]
            NativeFrameSet::Cuda(cameras) => Ok(ImportedNative::Cuda(
                cameras.iter().map(|lease| lease.views()).collect(),
            )),
            #[cfg(target_os = "linux")]
            NativeFrameSet::DmaBuf(cameras) => {
                let reads = self.hold_dmabuf_reads(gpu, cameras.to_vec())?;
                if cameras.iter().all(|frame| frame.is_nvmm()) {
                    let imported = self.import_cached_dmabuf(gpu, cameras)?;
                    let views = imported
                        .iter()
                        .map(|(y, uv)| {
                            (
                                y.create_view(&wgpu::TextureViewDescriptor::default()),
                                uv.create_view(&wgpu::TextureViewDescriptor::default()),
                            )
                        })
                        .collect();
                    Ok(ImportedNative::DmaBuf {
                        views,
                        _textures: Vec::new(),
                        _reads: reads,
                    })
                } else {
                    let imported = match self.prepared_dmabuf.take() {
                        Some((seq, imported)) if seq == sequence => imported,
                        _ => Self::import_uncached_dmabuf(gpu, cameras)?,
                    };
                    let views = imported
                        .iter()
                        .map(|tex| {
                            (
                                tex.y_texture
                                    .create_view(&wgpu::TextureViewDescriptor::default()),
                                tex.uv_texture
                                    .create_view(&wgpu::TextureViewDescriptor::default()),
                            )
                        })
                        .collect();
                    Ok(ImportedNative::DmaBuf {
                        views,
                        _textures: imported,
                        _reads: reads,
                    })
                }
            }
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            NativeFrameSet::Metal(cameras) => {
                if cameras.len() != sizes.len()
                    || cameras
                        .iter()
                        .zip(sizes)
                        .any(|(frame, &size)| (frame.width(), frame.height()) != size)
                {
                    return Err("Metal camera count or dimensions do not match the executor".into());
                }
                let frame = self.import_metal_frame(gpu, cameras)?;
                let views = frame.views();
                Ok(ImportedNative::Metal {
                    views,
                    _frame: frame,
                    _marker: PhantomData,
                })
            }
            #[cfg(target_os = "windows")]
            NativeFrameSet::D3d11(_) => {
                let views = self
                    .d3d11_views_for_sequence(sequence)
                    .ok_or_else(|| "D3D11 frame slot not staged".to_string())?;
                Ok(ImportedNative::D3d11 {
                    views,
                    _marker: PhantomData,
                })
            }
        }
    }

    /// Render a previously staged lookahead slot (Linux `VramPool` or Windows `D3d11StagingPool`).
    pub(crate) fn render_staged_slot(
        &self,
        pipeline: &mut StitchPipeline,
        slot: usize,
        pose: RenderPose,
    ) -> Result<wgpu::CommandBuffer, String> {
        let _ = (&pipeline, slot, pose);
        #[cfg(target_os = "linux")]
        {
            let pool = self
                .vram_pool
                .as_ref()
                .ok_or_else(|| "VRAM lookahead pool not created".to_string())?;
            pipeline
                .render_with_bind_groups(pool.bind_groups(slot), pose)
                .map_err(|e| e.to_string())
        }
        #[cfg(target_os = "windows")]
        {
            let views = self
                .d3d11_staging
                .as_ref()
                .ok_or_else(|| "D3D11 staging pool not created".to_string())?
                .views(slot)
                .ok_or_else(|| "D3D11 frame slot not staged".to_string())?;
            let refs: Vec<_> = views.iter().map(|(y, uv)| (y, uv)).collect();
            pipeline
                .render_imported_views(&refs, pose)
                .map_err(|e| e.to_string())
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        Err("staged lookahead rendering is unavailable on this platform".into())
    }

    /// Borrow stereo Y/UV plane views from a staged lookahead slot for GPU stacked replay.
    pub(crate) fn staged_stereo_views(&self, slot: usize) -> Option<[[wgpu::TextureView; 2]; 2]> {
        let _ = slot;
        #[cfg(target_os = "linux")]
        {
            self.vram_pool.as_ref()?.stereo_views(slot)
        }
        #[cfg(target_os = "windows")]
        {
            let views = self.d3d11_staging.as_ref()?.views(slot)?;
            let [(ly, lu), (ry, ru)]: [(wgpu::TextureView, wgpu::TextureView); 2] =
                views.try_into().ok()?;
            Some([[ly, lu], [ry, ru]])
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            None
        }
    }

    /// Camera-ordered plane views for a staged or prepared non-NVMM DMA-BUF
    /// sequence number (for `WgpuNv12` detection without double import).
    #[cfg(target_os = "linux")]
    pub(crate) fn dmabuf_views_for_sequence(
        &self,
        sequence: u64,
    ) -> Option<Vec<(wgpu::TextureView, wgpu::TextureView)>> {
        if let Some((seq, slot)) = self.last_staged_slot
            && seq == sequence
            && let Some(pool) = self.vram_pool.as_ref()
        {
            return Some(pool.camera_views(slot));
        }
        if let Some((seq, imported)) = self.prepared_dmabuf.as_ref()
            && *seq == sequence
        {
            return Some(
                imported
                    .iter()
                    .map(|tex| {
                        (
                            tex.y_texture
                                .create_view(&wgpu::TextureViewDescriptor::default()),
                            tex.uv_texture
                                .create_view(&wgpu::TextureViewDescriptor::default()),
                        )
                    })
                    .collect(),
            );
        }
        None
    }

    /// Camera-ordered plane views for a staged D3D11 sequence number (for detection).
    #[cfg(target_os = "windows")]
    pub(crate) fn d3d11_views_for_sequence(
        &self,
        sequence: u64,
    ) -> Option<Vec<(wgpu::TextureView, wgpu::TextureView)>> {
        let pool = self.d3d11_staging.as_ref()?;
        pool.views(pool.slot(sequence))
    }

    /// Drain pending asynchronous native completions and drop per-run import caches.
    pub(crate) fn finish_run(&mut self) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        {
            let result = self
                .dmabuf_completion
                .take()
                .map_or(Ok(()), |mut completion| completion.finish());
            // Do not retain imports from a stopped source across later runs.
            self.dmabuf_cache = None;
            self.prepared_dmabuf = None;
            self.last_staged_slot = None;
            result
        }
        #[cfg(not(target_os = "linux"))]
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn import_cached_dmabuf(
        &mut self,
        gpu: &GpuContext,
        cameras: &[reco_interop::dmabuf::DmaBufFrame],
    ) -> Result<Vec<(wgpu::Texture, wgpu::Texture)>, String> {
        if self.dmabuf_cache.is_none() {
            self.dmabuf_cache = Some(reco_interop::dmabuf::DmaBufTextureCache::new());
        }
        let cache = self.dmabuf_cache.as_mut().expect("created above");
        for (camera, frame) in cameras.iter().enumerate() {
            cache
                .ensure_imported(gpu, frame.info())
                .map_err(|e| format!("camera {camera} NVMM DMA-BUF import: {e}"))?;
        }
        Ok(cameras
            .iter()
            .map(|frame| {
                let imported = cache.get(frame.info());
                (imported.y_texture.clone(), imported.uv_texture.clone())
            })
            .collect())
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn import_uncached_dmabuf(
        gpu: &GpuContext,
        cameras: &[reco_interop::dmabuf::DmaBufFrame],
    ) -> Result<Vec<reco_interop::dmabuf::DmaBufTextures>, String> {
        cameras
            .iter()
            .enumerate()
            .map(|(camera, frame)| {
                reco_interop::dmabuf::import_dmabuf(gpu, frame.info())
                    .map_err(|e| format!("camera {camera} DMA-BUF import: {e}"))
            })
            .collect()
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(crate) fn import_metal_frame(
        &mut self,
        gpu: &GpuContext,
        cameras: &[reco_interop::metal::RetainedCVPixelBuffer],
    ) -> Result<reco_interop::metal::ImportedFrame, String> {
        if self.metal_cache.is_none() {
            self.metal_cache =
                Some(reco_interop::metal::MetalTextureCache::new(gpu).map_err(|e| e.to_string())?);
        }
        let cache = self.metal_cache.as_mut().expect("created above");
        let imported = cache
            .import_frame(cameras, gpu)
            .map_err(|e| e.to_string())?;
        self.metal_imports = self.metal_imports.wrapping_add(1);
        if self.metal_imports.is_multiple_of(60) {
            cache.flush();
        }
        Ok(imported)
    }

    #[cfg(target_os = "linux")]
    fn hold_dmabuf_reads(
        &mut self,
        gpu: &GpuContext,
        frames: Vec<reco_interop::dmabuf::DmaBufFrame>,
    ) -> Result<crate::stitch::dmabuf_completion::DmaBufRead, String> {
        if self.dmabuf_completion.is_none() {
            self.dmabuf_completion = Some(crate::stitch::dmabuf_completion::DmaBufCompletion::new(
                gpu,
            )?);
        }
        Ok(self
            .dmabuf_completion
            .as_ref()
            .expect("created above")
            .hold(frames))
    }

    #[cfg(target_os = "windows")]
    fn stage_d3d11(
        &mut self,
        gpu: &GpuContext,
        sizes: &[(u32, u32)],
        cameras: &[reco_interop::d3d11::D3d11CameraFrame],
        sequence: u64,
        lookahead_frames: usize,
        pixel_format: GpuPixelFormat,
    ) -> Result<usize, String> {
        let slots = crate::lookahead::pool_slots(lookahead_frames)?;
        if let Some(pool) = self.d3d11_staging.as_ref() {
            if !pool.matches(sizes, slots, pixel_format) {
                return Err("D3D11 staging layout changed; create a new session".into());
            }
            // FFmpeg's D3D11 CopySubresourceRegion is outside wgpu queue ordering.
            // Finish prior GPU reads before overwriting a reused staging slot in
            // both immediate and lookahead modes.
            reco_interop::gpu::wait_for_reads(gpu.device())?;
        } else {
            self.d3d11_staging = Some(
                reco_interop::d3d11::D3d11StagingPool::new(gpu, sizes, slots, pixel_format)
                    .map_err(|e| format!("D3D11 staging pool: {e}"))?,
            );
        }
        let pool = self.d3d11_staging.as_mut().expect("created above");
        let slot = pool.slot(sequence);
        pool.stage_frames(cameras, slot)
            .map_err(|e| format!("D3D11 staging: {e}"))?;
        Ok(slot)
    }
}
