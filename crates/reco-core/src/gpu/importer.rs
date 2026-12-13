//! Unified native GPU residency, lookahead staging, preview storage, and completion.
//!
//! Owns all per-executor GPU frame staging and native surface lifecycle in one place:
//! - One lazy background completion reaper (`GpuCompletion`) shared by Linux DMA-BUF
//!   read retirement and paused preview native-copy completion (Linux CUDA/DMA-BUF,
//!   Apple Metal).
//! - Linux lookahead VRAM texture pool (`VramPool`) and DMA-BUF import caches
//!   (cached for fixed NVMM pools, per-frame for VAAPI `DRM_PRIME_2`).
//! - Apple Metal `CVPixelBuffer` texture cache with periodic flushes.
//! - Windows `D3D11 -> DX12` batch lookahead staging pool and an isolated
//!   generation-tagged 2-slot preview staging pool that never invalidates live
//!   [`PreviewFrame`]s.
//! - Two-slot prepared [`PreviewFrame`] storage so paused redraws sample prepared
//!   planes with zero re-uploads and failed candidates never clobber display.

use std::marker::PhantomData;
use std::sync::Arc;

use crate::gpu::GpuContext;
use crate::render::PipelineError;
use crate::render::color::YuvColor;
#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::render::color::YuvSampleFormat;
use crate::render::renderer::{
    GpuPixelFormat, InputFormat, VideoSampling, rotation_to_orientation, video_bind_group,
    video_plane, write_video_plane,
};
use crate::source::FrameSet;

#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "ios",
    target_os = "windows"
))]
use crate::source::NativeFrameSet;

// ---------------------------------------------------------------------------
// Unified background completion reaper (Linux DMA-BUF + Linux/Apple preview copies)
// ---------------------------------------------------------------------------

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
enum CompletionWork {
    Wake,
    #[cfg(target_os = "linux")]
    RetireDmaBuf(Vec<crate::source::DmaBufFrame>),
}

#[cfg(target_os = "linux")]
fn poll_completion(device: &wgpu::Device) -> Result<(), String> {
    reco_interop::gpu::wait_for_reads(device)
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn poll_completion(device: &wgpu::Device) -> Result<(), String> {
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map(|_| ())
        .map_err(|error| format!("GPU completion poll: {error}"))
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
struct GpuCompletion {
    device: wgpu::Device,
    sender: Option<std::sync::mpsc::SyncSender<CompletionWork>>,
    worker: Option<std::thread::JoinHandle<Result<(), String>>>,
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
impl GpuCompletion {
    fn new(gpu: &GpuContext) -> Result<Self, String> {
        // Bounded to 2 queued items plus the one retiring so DMA-BUF capture
        // pools get deterministic backpressure without stalling on future frames.
        let (sender, receiver) = std::sync::mpsc::sync_channel::<CompletionWork>(2);
        let device = gpu.device().clone();
        let worker = std::thread::Builder::new()
            .name("gpu_completion".into())
            .spawn(move || {
                let mut result = Ok(());
                while let Ok(work) = receiver.recv() {
                    if let Err(error) = poll_completion(&device) {
                        result = Err(error);
                    }
                    drop(work);
                }
                result
            })
            .map_err(|e| format!("start GPU completion worker: {e}"))?;
        Ok(Self {
            device: gpu.device().clone(),
            sender: Some(sender),
            worker: Some(worker),
        })
    }

    fn wake(&self) {
        use std::sync::mpsc::TrySendError;
        let Some(sender) = self.sender.as_ref() else {
            if let Err(error) = poll_completion(&self.device) {
                log::error!("{error}");
            }
            return;
        };
        // A full channel already holds an unread wake that will poll after our submission.
        if let Err(TrySendError::Disconnected(_)) = sender.try_send(CompletionWork::Wake)
            && let Err(error) = poll_completion(&self.device)
        {
            log::error!("{error}");
        }
    }

    #[cfg(target_os = "linux")]
    fn hold_dmabuf(&self, frames: Vec<crate::source::DmaBufFrame>) -> DmaBufRead {
        DmaBufRead {
            device: self.device.clone(),
            sender: self
                .sender
                .as_ref()
                .expect("active completion worker")
                .clone(),
            frames: Some(frames),
        }
    }

    fn finish(&mut self) -> Result<(), String> {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| "GPU completion worker panicked".to_string())??;
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
impl Drop for GpuCompletion {
    fn drop(&mut self) {
        if let Err(error) = self.finish() {
            log::error!("{error}");
        }
    }
}

/// Scope guard retiring Linux DMA-BUF inputs after GPU reads complete, including unwinding.
#[cfg(target_os = "linux")]
pub(crate) struct DmaBufRead {
    device: wgpu::Device,
    sender: std::sync::mpsc::SyncSender<CompletionWork>,
    frames: Option<Vec<crate::source::DmaBufFrame>>,
}

#[cfg(target_os = "linux")]
impl Drop for DmaBufRead {
    fn drop(&mut self) {
        let frames = self.frames.take().expect("owned native inputs");
        if let Err(error) = self.sender.send(CompletionWork::RetireDmaBuf(frames)) {
            let CompletionWork::RetireDmaBuf(frames) = error.0 else {
                unreachable!();
            };
            if let Err(error) = reco_interop::gpu::wait_for_reads(&self.device) {
                log::error!("{error}");
            }
            drop(frames);
        }
    }
}

// ---------------------------------------------------------------------------
// Linux VRAM lookahead pool
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
struct VramSlot {
    textures: Vec<[wgpu::Texture; 2]>,
    bind_groups: Vec<wgpu::BindGroup>,
}

#[cfg(target_os = "linux")]
struct VramPool {
    pixel_format: GpuPixelFormat,
    slots: Vec<VramSlot>,
    free: std::collections::VecDeque<usize>,
}

#[cfg(target_os = "linux")]
impl VramPool {
    fn new(
        gpu: &GpuContext,
        source_sizes: &[(u32, u32)],
        texture_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        n_slots: usize,
        pixel_format: GpuPixelFormat,
    ) -> Result<Self, String> {
        let vram_bytes =
            crate::lookahead::image_bytes(source_sizes, pixel_format.bytes_per_sample())?
                .checked_mul(n_slots)
                .ok_or("lookahead pool byte size overflow")?;
        let vram_mb = vram_bytes as f64 / (1024.0 * 1024.0);
        let y_format = pixel_format.y_format();
        let uv_format = pixel_format.uv_format();

        let mut slots = Vec::with_capacity(n_slots);
        let mut free = std::collections::VecDeque::with_capacity(n_slots);
        let device = gpu.device();

        // Catch wgpu OOM panics per slot without error scopes (which can deadlock post-OOM).
        for i in 0..n_slots {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let textures: Vec<_> = source_sizes
                    .iter()
                    .map(|&(w, h)| {
                        [
                            video_plane(device, w, h, y_format),
                            video_plane(device, w / 2, h / 2, uv_format),
                        ]
                    })
                    .collect();
                let bind_groups = textures
                    .iter()
                    .map(|[y, uv]| {
                        let yv = y.create_view(&Default::default());
                        let uvv = uv.create_view(&Default::default());
                        video_bind_group(
                            device,
                            texture_layout,
                            sampler,
                            [&yv, &uvv, &uvv],
                            "vram_camera",
                        )
                    })
                    .collect();
                VramSlot {
                    textures,
                    bind_groups,
                }
            }));
            match result {
                Ok(slot) => {
                    slots.push(slot);
                    free.push_back(i);
                }
                Err(_) => {
                    return Err(format!(
                        "VRAM allocation failed at slot {i}/{n_slots} (~{vram_mb:.0} MB). \
                         Reduce --lookahead or use --no-zero-copy."
                    ));
                }
            }
        }

        log::info!("VramPool: {n_slots} per-input {pixel_format:?} slots, ~{vram_mb:.0} MB VRAM");
        Ok(Self {
            pixel_format,
            slots,
            free,
        })
    }

    fn acquire(&mut self) -> Option<usize> {
        self.free.pop_front()
    }

    fn release(&mut self, slot: usize) {
        debug_assert!(slot < self.slots.len(), "slot index out of bounds");
        self.free.push_back(slot);
    }

    fn copy_from_textures(
        &self,
        gpu: &GpuContext,
        slot: usize,
        sources: &[(&wgpu::Texture, &wgpu::Texture)],
    ) {
        let dst = &self.slots[slot];
        assert_eq!(sources.len(), dst.textures.len());
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vram_pool_copy"),
            });
        for ((y, uv), [dst_y, dst_uv]) in sources.iter().zip(&dst.textures) {
            assert_eq!((y.width(), y.height()), (dst_y.width(), dst_y.height()));
            assert_eq!((uv.width(), uv.height()), (dst_uv.width(), dst_uv.height()));
            encoder.copy_texture_to_texture(y.as_image_copy(), dst_y.as_image_copy(), dst_y.size());
            encoder.copy_texture_to_texture(
                uv.as_image_copy(),
                dst_uv.as_image_copy(),
                dst_uv.size(),
            );
        }
        gpu.queue().submit(Some(encoder.finish()));
    }

    fn camera_views(&self, slot: usize) -> Vec<(wgpu::TextureView, wgpu::TextureView)> {
        self.slots[slot]
            .textures
            .iter()
            .map(|[y, uv]| plane_views(y, uv))
            .collect()
    }

    fn stereo_views(&self, slot: usize) -> Option<[[wgpu::TextureView; 2]; 2]> {
        let [left, right] = self.slots[slot].textures.as_slice() else {
            return None;
        };
        Some([left, right].map(|planes| {
            planes
                .each_ref()
                .map(|t| t.create_view(&Default::default()))
        }))
    }

    fn bind_groups(&self, slot: usize) -> &[wgpu::BindGroup] {
        &self.slots[slot].bind_groups
    }
}

// ---------------------------------------------------------------------------
// Prepared PreviewFrame & slot ownership
// ---------------------------------------------------------------------------

/// One complete set of prepared camera images, in calibration projection order.
///
/// A frame owns a slot on the preparing GPU device, with each camera's plane
/// layout, sample depth, YUV matrix/range and sampling orientation. Panorama
/// preview renderers require matching camera dimensions, while single-camera
/// lens preview can render into independent output dimensions.
/// Its storage is independent of viewport dimensions, pose and lens parameters.
///
/// Host planes are uploaded once into preview storage. CUDA, DMA-BUF, and Metal
/// planes are copied once on the preview queue, before any draw that samples
/// them, and their native owners survive until the copy completes (driven even
/// while playback is paused). On D3D11 the frame holds the shared staging slot
/// itself; the native stage completes before publication and cannot be
/// overwritten while a frame owns it or its GPU draws are outstanding.
///
/// Keep the displayed frame until preparation succeeds, then replace it with
/// the returned candidate. Invalid input or a failed import cannot change the
/// displayed frame. Paused redraws sample the same planes without uploads or
/// copies, even after the source stops or is dropped.
pub struct PreviewFrame {
    device: wgpu::Device,
    slot: Arc<PreviewSlot>,
    sampling: Vec<VideoSampling>,
}

impl PreviewFrame {
    pub(crate) fn validate(
        &self,
        device: &wgpu::Device,
        sizes: &[(u32, u32)],
    ) -> Result<(), PipelineError> {
        if self.device != *device || self.slot.sizes != sizes {
            return Err(invalid(
                "preview frame device or camera dimensions do not match",
            ));
        }
        Ok(())
    }

    pub(crate) fn lens_camera(
        &self,
        device: &wgpu::Device,
        camera: usize,
    ) -> Result<(&wgpu::BindGroup, VideoSampling), PipelineError> {
        if self.device != *device || camera >= self.slot.sizes.len() {
            return Err(invalid(
                "preview frame device or camera index does not match",
            ));
        }
        Ok(self.camera(camera))
    }

    pub(crate) fn camera(&self, index: usize) -> (&wgpu::BindGroup, VideoSampling) {
        (&self.slot.bindings[index], self.sampling[index])
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotLayout {
    Owned(InputFormat, GpuPixelFormat),
    #[cfg(target_os = "windows")]
    D3d11(u64),
}

struct PreviewSlot {
    layout: SlotLayout,
    sizes: Vec<(u32, u32)>,
    textures: Vec<Vec<wgpu::Texture>>,
    bindings: Vec<wgpu::BindGroup>,
}

impl PreviewSlot {
    fn owned(
        device: &wgpu::Device,
        texture_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        sizes: &[(u32, u32)],
        layout: SlotLayout,
        format: InputFormat,
        depth: GpuPixelFormat,
    ) -> Self {
        let planar = format == InputFormat::Yuv420p;
        let textures: Vec<_> = sizes
            .iter()
            .map(|&(w, h)| {
                let mut planes = vec![
                    video_plane(device, w, h, depth.y_format()),
                    video_plane(
                        device,
                        w / 2,
                        h / 2,
                        if planar {
                            depth.y_format()
                        } else {
                            depth.uv_format()
                        },
                    ),
                ];
                if planar {
                    planes.push(video_plane(device, w / 2, h / 2, depth.y_format()));
                }
                planes
            })
            .collect();
        let bindings = textures
            .iter()
            .map(|planes| {
                let views: [wgpu::TextureView; 3] = std::array::from_fn(|i| {
                    planes[i.min(planes.len() - 1)].create_view(&Default::default())
                });
                video_bind_group(
                    device,
                    texture_layout,
                    sampler,
                    views.each_ref(),
                    "preview_camera",
                )
            })
            .collect();
        Self {
            layout,
            sizes: sizes.to_vec(),
            textures,
            bindings,
        }
    }
}

// ---------------------------------------------------------------------------
// Immediate read guards & imported views
// ---------------------------------------------------------------------------

/// Pins borrowed native surfaces through GPU read completion, including early
/// errors and unwinding.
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
        _reads: DmaBufRead,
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

// ---------------------------------------------------------------------------
// Unified NativeImporter (native imports + lookahead pools + preview storage)
// ---------------------------------------------------------------------------

/// Lazily populated native import, lookahead staging, preview storage, and
/// completion state owned directly by [`GpuExecutor`](crate::stitch::GpuExecutor).
#[derive(Default)]
pub(crate) struct NativeImporter {
    preview_slots: [Option<Arc<PreviewSlot>>; 2],
    #[cfg(test)]
    pub(crate) preview_plane_transfers: usize,
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
    completion: Option<GpuCompletion>,
    #[cfg(target_os = "linux")]
    vram_pool: Option<VramPool>,
    #[cfg(target_os = "linux")]
    dmabuf_cache: Option<reco_interop::dmabuf::DmaBufTextureCache>,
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
    /// Dedicated 2-slot preview D3D11 staging pool, isolated from batch lookahead
    /// staging so source switches can recreate the pool with a new generation
    /// without invalidating a live `PreviewFrame`.
    #[cfg(target_os = "windows")]
    d3d11_preview: Option<(u64, reco_interop::d3d11::D3d11StagingPool)>,
    #[cfg(target_os = "windows")]
    d3d11_next_generation: u64,
}

impl NativeImporter {
    /// Whether this target stages native lookahead frames into a GPU pool.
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
            .is_some_and(|p| p.slots.len() != pool_size || p.pixel_format != pixel_format)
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
        source_sizes: &[(u32, u32)],
        texture_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        slots: usize,
        pixel_format: GpuPixelFormat,
    ) -> Result<(), String> {
        let _ = (
            gpu,
            source_sizes,
            texture_layout,
            sampler,
            slots,
            pixel_format,
        );
        #[cfg(target_os = "linux")]
        if self.vram_pool.is_none() {
            self.vram_pool = Some(VramPool::new(
                gpu,
                source_sizes,
                texture_layout,
                sampler,
                slots,
                pixel_format,
            )?);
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
    /// before immediate-mode detection and rendering.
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
            self.stage_d3d11_batch(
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

    /// Stage native frames into a persistent lookahead slot.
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
                .stage_d3d11_batch(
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
                pool.slots.len(),
                pool.free.len()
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

    /// Import a native frame set for immediate rendering.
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
                let reads = self.ensure_completion(gpu)?.hold_dmabuf(cameras.to_vec());
                if cameras.iter().all(|frame| frame.is_nvmm()) {
                    let imported = self.import_cached_dmabuf(gpu, cameras)?;
                    let views = imported.iter().map(|(y, uv)| plane_views(y, uv)).collect();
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
                        .map(|t| plane_views(&t.y_texture, &t.uv_texture))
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

    #[cfg(target_os = "linux")]
    pub(crate) fn vram_bind_groups(&self, slot: usize) -> Result<&[wgpu::BindGroup], String> {
        let pool = self
            .vram_pool
            .as_ref()
            .ok_or_else(|| "VRAM lookahead pool not created".to_string())?;
        Ok(pool.bind_groups(slot))
    }

    #[cfg(target_os = "windows")]
    pub(crate) fn d3d11_slot_views(
        &self,
        slot: usize,
    ) -> Result<Vec<(wgpu::TextureView, wgpu::TextureView)>, String> {
        self.d3d11_staging
            .as_ref()
            .ok_or_else(|| "D3D11 staging pool not created".to_string())?
            .views(slot)
            .ok_or_else(|| "D3D11 frame slot not staged".to_string())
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
                    .map(|t| plane_views(&t.y_texture, &t.uv_texture))
                    .collect(),
            );
        }
        None
    }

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
                .completion
                .take()
                .map_or(Ok(()), |mut completion| completion.finish());
            self.dmabuf_cache = None;
            self.prepared_dmabuf = None;
            self.last_staged_slot = None;
            result
        }
        #[cfg(not(target_os = "linux"))]
        Ok(())
    }

    // -----------------------------------------------------------------
    // Preview frame preparation (2-slot owned + native copy/stage)
    // -----------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_preview(
        &mut self,
        gpu: &GpuContext,
        sizes: &[(u32, u32)],
        texture_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        frames: FrameSet,
        color: YuvColor,
        rotations: &[i32],
    ) -> Result<PreviewFrame, PipelineError> {
        if sizes.iter().any(|&(w, h)| w % 2 != 0 || h % 2 != 0) {
            return Err(invalid("preview requires even camera dimensions"));
        }
        let index = self
            .preview_slots
            .iter()
            .position(|slot| {
                slot.as_ref()
                    .is_none_or(|slot| Arc::strong_count(slot) == 1)
            })
            .ok_or_else(|| invalid("both preview frame slots are in use"))?;

        let mut sampling =
            vec![video_sampling(InputFormat::Nv12, GpuPixelFormat::Nv12, color, 0)?; sizes.len()];
        #[cfg(not(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "ios",
            target_os = "windows"
        )))]
        let _ = rotations;
        frames.validate_host_images(sizes).map_err(invalid)?;

        let slot = match frames {
            FrameSet::Yuv420p(images) => {
                sampling.fill(video_sampling(
                    InputFormat::Yuv420p,
                    GpuPixelFormat::Nv12,
                    color,
                    0,
                )?);
                let slot = self.owned_preview_slot(
                    index,
                    gpu.device(),
                    texture_layout,
                    sampler,
                    sizes,
                    InputFormat::Yuv420p,
                    GpuPixelFormat::Nv12,
                );
                for (planes, image) in slot.textures.iter().zip(images) {
                    for (plane, bytes) in planes.iter().zip([&image.y, &image.u, &image.v]) {
                        write_video_plane(gpu, plane, bytes, plane.width());
                        #[cfg(test)]
                        {
                            self.preview_plane_transfers += 1;
                        }
                    }
                }
                slot
            }
            FrameSet::Nv12(images) => {
                let slot = self.owned_preview_slot(
                    index,
                    gpu.device(),
                    texture_layout,
                    sampler,
                    sizes,
                    InputFormat::Nv12,
                    GpuPixelFormat::Nv12,
                );
                for (planes, image) in slot.textures.iter().zip(images) {
                    write_video_plane(gpu, &planes[0], &image.y, planes[0].width());
                    write_video_plane(gpu, &planes[1], &image.uv, planes[1].width() * 2);
                    #[cfg(test)]
                    {
                        self.preview_plane_transfers += 2;
                    }
                }
                slot
            }
            #[cfg(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "ios",
                target_os = "windows"
            ))]
            FrameSet::Native(native) => match native {
                #[cfg(target_os = "linux")]
                NativeFrameSet::Cuda(images) => {
                    check_count(images.len(), sizes)?;
                    let format = images[0].pixel_format();
                    for (i, image) in images.iter().enumerate() {
                        if image.device() != gpu.device() || image.pixel_format() != format {
                            return Err(invalid(format!(
                                "camera {i} CUDA image device or format does not match"
                            )));
                        }
                        sampling[i] = video_sampling(
                            InputFormat::Nv12,
                            format,
                            image.color(),
                            image.cuda_frame().rotation,
                        )?;
                    }
                    let slot = self.copy_native_preview(
                        index,
                        gpu,
                        texture_layout,
                        sampler,
                        sizes,
                        format,
                        images.iter().map(|image| image.textures()),
                    )?;
                    gpu.queue().on_submitted_work_done(move || drop(images));
                    self.wake_completion(gpu);
                    slot
                }
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                NativeFrameSet::Metal(images) => {
                    check_count(images.len(), sizes)?;
                    let (format, _) = images[0].video_layout().map_err(interop_error)?;
                    validate_copy_format(gpu, format)?;
                    for (i, image) in images.iter().enumerate() {
                        let (pixel_format, full_range) =
                            image.video_layout().map_err(interop_error)?;
                        if pixel_format != format || (image.width(), image.height()) != sizes[i] {
                            return Err(invalid(format!(
                                "camera {i} Metal image format or size does not match"
                            )));
                        }
                        sampling[i] = video_sampling(
                            InputFormat::Nv12,
                            format,
                            YuvColor {
                                full_range,
                                ..color
                            },
                            rotations.get(i).copied().unwrap_or(0),
                        )?;
                    }
                    let imported = self
                        .import_metal_frame(gpu, &images)
                        .map_err(interop_error)?;
                    let copied = self.copy_native_preview(
                        index,
                        gpu,
                        texture_layout,
                        sampler,
                        sizes,
                        format,
                        imported.textures(),
                    );
                    let slot = match copied {
                        Ok(slot) => slot,
                        Err(error) => {
                            imported.discard_unsubmitted();
                            return Err(error);
                        }
                    };
                    // Drop registers both native owners with the queue after the copy submission.
                    drop(imported);
                    self.wake_completion(gpu);
                    slot
                }
                #[cfg(target_os = "windows")]
                NativeFrameSet::D3d11(images) => {
                    check_count(images.len(), sizes)?;
                    let format = if color.samples == YuvSampleFormat::P010 {
                        GpuPixelFormat::P010
                    } else {
                        GpuPixelFormat::Nv12
                    };
                    for i in 0..images.len() {
                        sampling[i] = video_sampling(
                            InputFormat::Nv12,
                            format,
                            color,
                            rotations.get(i).copied().unwrap_or(0),
                        )?;
                    }
                    self.stage_d3d11_preview(
                        index,
                        gpu,
                        texture_layout,
                        sampler,
                        sizes,
                        &images,
                        format,
                    )?
                }
                #[cfg(target_os = "linux")]
                NativeFrameSet::DmaBuf(images) => {
                    check_count(images.len(), sizes)?;
                    let all_nvmm = images.iter().all(|image| image.is_nvmm());
                    let any_nvmm = images.iter().any(|image| image.is_nvmm());
                    if any_nvmm && !all_nvmm {
                        return Err(invalid(
                            "cannot mix NVMM and non-NVMM DMA-BUF preview frames",
                        ));
                    }
                    let sample_format = images[0].info().sample_format;
                    let format = match sample_format {
                        YuvSampleFormat::Unorm8 => GpuPixelFormat::Nv12,
                        YuvSampleFormat::P010 => GpuPixelFormat::P010,
                    };
                    validate_copy_format(gpu, format)?;
                    for (i, image) in images.iter().enumerate() {
                        let info = image.info();
                        if info.sample_format != sample_format
                            || (info.width, info.height) != sizes[i]
                        {
                            return Err(invalid(format!(
                                "camera {i} DMA-BUF image format or size does not match"
                            )));
                        }
                        sampling[i] = video_sampling(
                            InputFormat::Nv12,
                            format,
                            color,
                            rotations.get(i).copied().unwrap_or(0),
                        )?;
                    }
                    let slot = if all_nvmm {
                        let imported = self
                            .import_cached_dmabuf(gpu, &images)
                            .map_err(interop_error)?;
                        let slot = self.copy_native_preview(
                            index,
                            gpu,
                            texture_layout,
                            sampler,
                            sizes,
                            format,
                            imported.iter().map(|(y, uv)| (y, uv)),
                        )?;
                        gpu.queue()
                            .on_submitted_work_done(move || drop((imported, images)));
                        slot
                    } else {
                        let imported =
                            Self::import_uncached_dmabuf(gpu, &images).map_err(interop_error)?;
                        let slot = self.copy_native_preview(
                            index,
                            gpu,
                            texture_layout,
                            sampler,
                            sizes,
                            format,
                            imported.iter().map(|t| (&t.y_texture, &t.uv_texture)),
                        )?;
                        gpu.queue()
                            .on_submitted_work_done(move || drop((imported, images)));
                        slot
                    };
                    self.wake_completion(gpu);
                    slot
                }
            },
        };
        self.preview_slots[index] = Some(Arc::clone(&slot));
        Ok(PreviewFrame {
            device: gpu.device().clone(),
            slot,
            sampling,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn owned_preview_slot(
        &self,
        index: usize,
        device: &wgpu::Device,
        texture_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        sizes: &[(u32, u32)],
        format: InputFormat,
        depth: GpuPixelFormat,
    ) -> Arc<PreviewSlot> {
        let layout = SlotLayout::Owned(format, depth);
        match &self.preview_slots[index] {
            Some(slot) if slot.layout == layout && slot.sizes == sizes => Arc::clone(slot),
            _ => Arc::new(PreviewSlot::owned(
                device,
                texture_layout,
                sampler,
                sizes,
                layout,
                format,
                depth,
            )),
        }
    }

    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
    #[allow(clippy::too_many_arguments)]
    fn copy_native_preview<'a>(
        &mut self,
        index: usize,
        gpu: &GpuContext,
        texture_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        sizes: &[(u32, u32)],
        format: GpuPixelFormat,
        images: impl ExactSizeIterator<Item = (&'a wgpu::Texture, &'a wgpu::Texture)> + Clone,
    ) -> Result<Arc<PreviewSlot>, PipelineError> {
        check_count(images.len(), sizes)?;
        for ((y, uv), &(w, h)) in images.clone().zip(sizes) {
            if y.format() != format.y_format()
                || uv.format() != format.uv_format()
                || (y.width(), y.height()) != (w, h)
                || (uv.width(), uv.height()) != (w / 2, h / 2)
                || [y, uv]
                    .iter()
                    .any(|plane| !plane.usage().contains(wgpu::TextureUsages::COPY_SRC))
            {
                return Err(invalid(
                    "native preview plane format, dimensions or copy usage do not match",
                ));
            }
        }
        validate_copy_format(gpu, format)?;
        self.ensure_completion(gpu).map_err(interop_error)?;
        let slot = self.owned_preview_slot(
            index,
            gpu.device(),
            texture_layout,
            sampler,
            sizes,
            InputFormat::Nv12,
            format,
        );
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview_native_copy"),
            });
        for ((y, uv), planes) in images.zip(&slot.textures) {
            for (source, target) in [y, uv].into_iter().zip(planes) {
                encoder.copy_texture_to_texture(
                    source.as_image_copy(),
                    target.as_image_copy(),
                    target.size(),
                );
                #[cfg(test)]
                {
                    self.preview_plane_transfers += 1;
                }
            }
        }
        gpu.queue().submit(Some(encoder.finish()));
        Ok(slot)
    }

    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
    fn ensure_completion(&mut self, gpu: &GpuContext) -> Result<&GpuCompletion, String> {
        if self.completion.is_none() {
            self.completion = Some(GpuCompletion::new(gpu)?);
        }
        Ok(self.completion.as_ref().expect("created above"))
    }

    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
    fn wake_completion(&self, gpu: &GpuContext) {
        if let Some(completion) = self.completion.as_ref() {
            completion.wake();
        } else if let Err(error) = poll_completion(gpu.device()) {
            log::error!("{error}");
        }
    }

    // -----------------------------------------------------------------
    // Platform-specific native import & staging helpers
    // -----------------------------------------------------------------

    #[cfg(target_os = "linux")]
    fn import_cached_dmabuf(
        &mut self,
        gpu: &GpuContext,
        cameras: &[reco_interop::dmabuf::DmaBufFrame],
    ) -> Result<Vec<(wgpu::Texture, wgpu::Texture)>, String> {
        let cache = self
            .dmabuf_cache
            .get_or_insert_with(reco_interop::dmabuf::DmaBufTextureCache::new);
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
    fn import_uncached_dmabuf(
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
    fn import_metal_frame(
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

    #[cfg(target_os = "windows")]
    fn stage_d3d11_batch(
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
            reco_interop::gpu::wait_for_reads(gpu.device())?;
        } else {
            let pool = reco_interop::d3d11::D3d11StagingPool::new(gpu, sizes, slots, pixel_format)
                .map_err(|e| format!("D3D11 staging pool: {e}"))?;
            self.d3d11_staging = Some(pool);
        }
        let pool = self.d3d11_staging.as_mut().expect("created above");
        let slot = pool.slot(sequence);
        pool.stage_frames(cameras, slot)
            .map_err(|e| format!("D3D11 staging: {e}"))?;
        Ok(slot)
    }

    #[cfg(target_os = "windows")]
    #[allow(clippy::too_many_arguments)]
    fn stage_d3d11_preview(
        &mut self,
        index: usize,
        gpu: &GpuContext,
        texture_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        sizes: &[(u32, u32)],
        images: &[crate::source::D3d11CameraFrame],
        format: GpuPixelFormat,
    ) -> Result<Arc<PreviewSlot>, PipelineError> {
        let mut next = None;
        let (generation, pool, reusing) = match &mut self.d3d11_preview {
            Some((generation, pool))
                if pool.matches(sizes, self.preview_slots.len(), format)
                    && pool
                        .matches_source_device(&images[0])
                        .map_err(interop_error)? =>
            {
                (*generation, pool, true)
            }
            _ => {
                let generation = self.d3d11_next_generation;
                let pool = reco_interop::d3d11::D3d11StagingPool::new(
                    gpu,
                    sizes,
                    self.preview_slots.len(),
                    format,
                )
                .map_err(interop_error)?;
                let (_, pool) = next.insert((generation, pool));
                (generation, pool, false)
            }
        };
        let layout = SlotLayout::D3d11(generation);
        let cached = self.preview_slots[index]
            .as_ref()
            .filter(|slot| slot.layout == layout);
        if reusing {
            // External D3D11 writes are outside wgpu queue ordering.
            reco_interop::gpu::wait_for_reads(gpu.device()).map_err(interop_error)?;
        }
        pool.stage_frames(images, index).map_err(interop_error)?;
        let slot = cached.cloned().unwrap_or_else(|| {
            let views = pool.views(index).expect("completed staging slot");
            let bindings = views
                .into_iter()
                .map(|(y, uv)| {
                    video_bind_group(
                        gpu.device(),
                        texture_layout,
                        sampler,
                        [&y, &uv, &uv],
                        "preview_camera",
                    )
                })
                .collect();
            Arc::new(PreviewSlot {
                layout,
                sizes: sizes.to_vec(),
                textures: Vec::new(),
                bindings,
            })
        });
        if let Some(installed) = next {
            self.d3d11_next_generation = installed.0 + 1;
            self.d3d11_preview = Some(installed);
        }
        Ok(slot)
    }
}

#[cfg(target_os = "linux")]
fn plane_views(y: &wgpu::Texture, uv: &wgpu::Texture) -> (wgpu::TextureView, wgpu::TextureView) {
    (
        y.create_view(&Default::default()),
        uv.create_view(&Default::default()),
    )
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
fn validate_copy_format(gpu: &GpuContext, format: GpuPixelFormat) -> Result<(), PipelineError> {
    if format == GpuPixelFormat::P010
        && !gpu
            .device()
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        return Err(invalid("P010 preview requires 16-bit normalized textures"));
    }
    Ok(())
}

fn video_sampling(
    format: InputFormat,
    depth: GpuPixelFormat,
    mut color: YuvColor,
    rotation: i32,
) -> Result<VideoSampling, PipelineError> {
    color.samples = depth.sample_format();
    let orientation = rotation_to_orientation(rotation).map_err(invalid)?;
    Ok(VideoSampling {
        format,
        orientation,
        color,
    })
}

#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "ios",
    target_os = "windows"
))]
fn check_count(count: usize, sizes: &[(u32, u32)]) -> Result<(), PipelineError> {
    if count != sizes.len() {
        return Err(invalid(format!(
            "expected {} preview cameras, got {count}",
            sizes.len()
        )));
    }
    Ok(())
}

#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "ios",
    target_os = "windows"
))]
fn interop_error(error: impl std::fmt::Display) -> PipelineError {
    invalid(error.to_string())
}

fn invalid(reason: impl Into<String>) -> PipelineError {
    PipelineError::InvalidConfig {
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Calibration, Framing, Lens};
    use crate::geometry::RenderPose;
    use crate::render::color::{YuvMatrix, yuv_to_rgb};
    use crate::render::renderer::{video_sampler, video_texture_layout};
    use crate::render::viewport::ViewportSize;
    use crate::session::{SinkDelivery, SinkErrorPolicy, SinkOptions, StitchSession};
    use crate::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use crate::source::{Nv12Data, Yuv420pData};
    use crate::stitch::{Executor, GpuExecutor, GpuExecutorConfig, test_support::gpu_or_skip};
    use std::sync::Mutex;

    const SIZE: (u32, u32) = (64, 48);

    fn engine(gpu: &GpuContext) -> StitchSession {
        let calibration = Calibration::new(
            vec![Lens::flat(SIZE.0, SIZE.1)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        StitchSession::with_executor(Executor::Gpu(Box::new(
            GpuExecutor::new(
                gpu.clone(),
                GpuExecutorConfig {
                    viewport_size: ViewportSize {
                        width: SIZE.0,
                        height: SIZE.1,
                    },
                    ..GpuExecutorConfig::new(calibration, vec![SIZE], InputFormat::Yuv420p)
                },
            )
            .unwrap(),
        )))
        .unwrap()
    }

    fn capture(gpu: &GpuContext, target: &wgpu::Texture) -> Vec<u8> {
        crate::gpu::readback_rgba_sync(gpu, target, None).unwrap()
    }

    fn panorama(session: &StitchSession, frame: &PreviewFrame, pose: RenderPose) -> Vec<u8> {
        let (width, height) = session.core().output_dims();
        let target = session
            .gpu()
            .device()
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("preview_pixel_oracle"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
        session
            .render_to_view(frame, pose, &target.create_view(&Default::default()))
            .unwrap();
        capture(session.gpu(), &target)
    }

    fn record(session: &mut StitchSession, frame: &PreviewFrame, pose: RenderPose) -> Vec<u8> {
        struct SingleCapture(Arc<Mutex<Vec<Vec<u8>>>>);
        impl OutputSink for SingleCapture {
            fn name(&self) -> &str {
                "single_capture"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
                self.0.lock().unwrap().push(frame.data.to_vec());
                Ok(())
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Ok(())
            }
        }

        let captured = Arc::new(Mutex::new(Vec::new()));
        session
            .add_sink(
                Box::new(SingleCapture(captured.clone())),
                SinkOptions {
                    delivery: SinkDelivery::Inline,
                    on_error: SinkErrorPolicy::Abort,
                },
            )
            .unwrap();
        session.render_prepared_frame(frame, pose, None).unwrap();
        assert!(captured.lock().unwrap().is_empty());
        session.finish_sinks().unwrap();
        let mut frames = captured.lock().unwrap();
        assert_eq!(frames.len(), 1);
        frames.pop().unwrap()
    }

    fn transfers(session: &StitchSession) -> usize {
        session
            .core()
            .executor
            .gpu()
            .unwrap()
            .preview_plane_transfers()
    }

    fn nv12(yuv: [u8; 3]) -> Nv12Data {
        let [y, u, v] = yuv;
        let pixels = (SIZE.0 * SIZE.1) as usize;
        Nv12Data {
            size: SIZE,
            y: vec![y; pixels],
            uv: [u, v].repeat(pixels / 4),
        }
    }

    fn center_index() -> usize {
        ((SIZE.1 / 2) * SIZE.0 + SIZE.0 / 2) as usize
    }

    fn lens_rgba(session: &mut StitchSession, frame: &PreviewFrame, lens: &Lens) -> Vec<u8> {
        let tex = session
            .render_lens_preview(frame, 0, SIZE, lens, wgpu::TextureFormat::Rgba8Unorm)
            .unwrap();
        capture(session.gpu(), &tex)
    }

    fn assert_center_color(rgba: &[u8], expected: [f64; 3]) {
        let center = center_index() * 4;
        for (actual, expected) in rgba[center..center + 3].iter().zip(expected) {
            let code = (expected * 255.0).round() as u8;
            assert!(actual.abs_diff(code) <= 1, "got {actual}, expected {code}");
        }
    }

    #[test]
    fn host_layouts_share_panorama_lens_and_recording_color() {
        let Some(gpu) = gpu_or_skip() else { return };
        let mut session = engine(&gpu);
        let pose = RenderPose::default();
        let cal_lens = session.core().calibration().lenses[0].clone();
        for matrix in [YuvMatrix::Bt709, YuvMatrix::Bt601, YuvMatrix::Bt2020Ncl] {
            for full_range in [false, true] {
                let yuv = [140, 82, 149];
                let image = nv12(yuv);
                let color = YuvColor {
                    matrix,
                    full_range,
                    ..Default::default()
                };
                let [y, u, v] = yuv.map(|code| f64::from(code) / 255.0);
                let expected = yuv_to_rgb(y, u, v, color);
                let planar = session
                    .prepare_preview_frame(
                        FrameSet::Yuv420p(vec![
                            Yuv420pData {
                                size: SIZE,
                                y: image.y.clone(),
                                u: image.uv.iter().step_by(2).copied().collect(),
                                v: image.uv.iter().skip(1).step_by(2).copied().collect(),
                            }
                            .into(),
                        ]),
                        color,
                        &[0; 2],
                    )
                    .unwrap();
                let interleaved = session
                    .prepare_preview_frame(FrameSet::Nv12(vec![image.into()]), color, &[0; 2])
                    .unwrap();
                let planar_panorama = panorama(&session, &planar, pose);
                assert_center_color(&planar_panorama, expected);
                assert_eq!(panorama(&session, &interleaved, pose), planar_panorama);
                let planar_lens = lens_rgba(&mut session, &planar, &cal_lens);
                assert_center_color(&planar_lens, expected);
                assert_eq!(
                    lens_rgba(&mut session, &interleaved, &cal_lens),
                    planar_lens
                );
                let recording = record(&mut session, &planar, pose);
                assert_eq!(recording.len(), (SIZE.0 * SIZE.1 * 3 / 2) as usize);
                let rgb_center = &planar_panorama[center_index() * 4..][..3];
                let y = crate::render::color::yuv_matrix_luma(matrix)
                    .iter()
                    .zip(rgb_center)
                    .map(|(weight, code)| weight * f32::from(*code) / 255.0)
                    .sum::<f32>();
                assert!(recording[center_index()].abs_diff((16.0 + 219.0 * y).round() as u8) <= 1);
                assert_eq!(record(&mut session, &interleaved, pose), recording);
            }
        }
    }

    #[test]
    fn failed_candidate_preserves_display_and_slots_reuse_after_release() {
        let Some(gpu) = gpu_or_skip() else { return };
        let mut session = engine(&gpu);
        let pose = RenderPose::default();
        let prepare = |s: &mut StitchSession, y| {
            s.prepare_preview_frame(
                FrameSet::Nv12(vec![nv12([y, 128, 128]).into()]),
                Default::default(),
                &[0; 2],
            )
        };
        let displayed = prepare(&mut session, 75).unwrap();
        let before = panorama(&session, &displayed, pose);
        for invalid_set in [
            vec![],
            vec![
                Nv12Data {
                    size: (SIZE.0 * 2, SIZE.1 / 2),
                    ..nv12([170, 128, 128])
                }
                .into(),
            ],
            vec![
                Nv12Data {
                    uv: vec![128],
                    ..nv12([170, 128, 128])
                }
                .into(),
            ],
        ] {
            assert!(
                session
                    .prepare_preview_frame(FrameSet::Nv12(invalid_set), Default::default(), &[0; 2])
                    .is_err()
            );
            assert_eq!(panorama(&session, &displayed, pose), before);
        }
        let candidate = prepare(&mut session, 170).unwrap();
        assert!(prepare(&mut session, 210).is_err());
        assert_eq!(panorama(&session, &displayed, pose), before);
        assert_ne!(panorama(&session, &candidate, pose), before);

        let old_plane = displayed.slot.textures[0][0].clone();
        let old_binding = displayed.slot.bindings[0].clone();
        drop(displayed);
        let next = prepare(&mut session, 210).unwrap();
        assert_eq!(next.slot.textures[0][0], old_plane);
        assert_eq!(next.slot.bindings[0], old_binding);
        assert_ne!(panorama(&session, &next, pose), before);
    }

    #[test]
    fn paused_host_redraw_releases_source_and_leaves_planes_untouched() {
        let Some(gpu) = gpu_or_skip() else { return };
        let mut session = engine(&gpu);
        let image = Arc::new(nv12([120, 110, 145]));
        let source = Arc::downgrade(&image);
        let frame = session
            .prepare_preview_frame(FrameSet::Nv12(vec![image]), Default::default(), &[0; 2])
            .unwrap();
        assert!(source.upgrade().is_none());
        assert_eq!(transfers(&session), 2);

        let original = panorama(&session, &frame, RenderPose::default());
        session.resize_preview(92, 44).unwrap();
        let pose = RenderPose {
            yaw: 0.17,
            ..Default::default()
        };
        let mut calibration = session.core().calibration().clone();
        calibration.lenses[0].correction = 0.4;
        session.update_calibration_preview(calibration).unwrap();
        let cal_lens = session.core().calibration().lenses[0].clone();
        let lens_image = session
            .render_lens_preview(&frame, 0, SIZE, &cal_lens, wgpu::TextureFormat::Rgba8Unorm)
            .unwrap();
        assert!(
            capture(&gpu, &lens_image)
                .chunks_exact(4)
                .any(|px| px[0] > 64)
        );
        assert_eq!(panorama(&session, &frame, pose).len(), 92 * 44 * 4);
        assert_eq!(record(&mut session, &frame, pose).len(), 92 * 44 * 3 / 2);
        assert_eq!(transfers(&session), 2);
        session.resize_preview(SIZE.0, SIZE.1).unwrap();
        assert_eq!(panorama(&session, &frame, RenderPose::default()), original);
    }

    #[test]
    fn preview_frame_supports_three_and_four_camera_rigs() {
        let Some(gpu) = gpu_or_skip() else { return };
        let layout = video_texture_layout(gpu.device());
        let sampler = video_sampler(gpu.device());
        let mut importer = NativeImporter::default();
        for n in [3usize, 4usize] {
            let sizes = vec![(16u32, 16u32); n];
            let frames = FrameSet::Nv12(
                (0..n)
                    .map(|i| {
                        Arc::new(Nv12Data {
                            size: (16, 16),
                            y: vec![(40 + i * 30) as u8; 16 * 16],
                            uv: vec![128; 16 * 8],
                        })
                    })
                    .collect(),
            );
            let frame = importer
                .prepare_preview(
                    &gpu,
                    &sizes,
                    &layout,
                    &sampler,
                    frames,
                    Default::default(),
                    &vec![0; n],
                )
                .unwrap();
            for cam in 0..n {
                let _ = frame.camera(cam);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires NVIDIA CUDA and Vulkan external-memory interop"]
    fn cuda_preview_recycles_leases_while_paused_and_preserves_nv12_p010_pixels() {
        use reco_interop::cuda::{cuda_ensure_context, cuda_memcpy_htod_2d, cuda_synchronize};
        use reco_interop::cuda_lease::CudaSlotPool;
        use std::time::{Duration, Instant};

        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        assert!(
            gpu.supports_zero_copy(),
            "select the CUDA device's Vulkan adapter"
        );
        cuda_ensure_context().unwrap();
        for format in [GpuPixelFormat::Nv12, GpuPixelFormat::P010] {
            for full_range in [false, true] {
                let source_color = YuvColor {
                    matrix: YuvMatrix::Bt2020Ncl,
                    full_range,
                    ..Default::default()
                };
                let pool = CudaSlotPool::new(&gpu, SIZE, format, source_color, 180).unwrap();
                let lease = pool.try_acquire().unwrap();
                let held = pool.try_acquire().unwrap();
                assert!(pool.try_acquire().is_none());
                let frame = lease.cuda_frame();

                let mut upright = nv12([180, 104, 155]);
                upright.y[..(SIZE.0 * SIZE.1 / 4) as usize].fill(56);
                upright.uv[..(SIZE.0 * SIZE.1 / 8) as usize]
                    .chunks_exact_mut(2)
                    .for_each(|pair| pair.copy_from_slice(&[113, 80]));
                let native_y: Vec<_> = upright.y.iter().rev().copied().collect();
                let native_uv: Vec<_> = upright
                    .uv
                    .chunks_exact(2)
                    .rev()
                    .flatten()
                    .copied()
                    .collect();
                let pack = |codes: &[u8]| {
                    if format == GpuPixelFormat::P010 {
                        codes
                            .iter()
                            .flat_map(|&sample| (u16::from(sample) << 8).to_le_bytes())
                            .collect()
                    } else {
                        codes.to_vec()
                    }
                };
                let upload_cuda = |y: &[u8], uv: &[u8]| {
                    let row = SIZE.0 as usize * format.bytes_per_sample();
                    cuda_memcpy_htod_2d(
                        frame.y_ptr,
                        frame.y_pitch,
                        y.as_ptr(),
                        row,
                        row,
                        SIZE.1 as usize,
                    )
                    .unwrap();
                    cuda_memcpy_htod_2d(
                        frame.uv_ptr,
                        frame.uv_pitch,
                        uv.as_ptr(),
                        row,
                        row,
                        (SIZE.1 / 2) as usize,
                    )
                    .unwrap();
                    cuda_synchronize().unwrap();
                };
                upload_cuda(&pack(&native_y), &pack(&native_uv));

                let mut session = engine(&gpu);
                let mut reference = engine(&gpu);
                let host = reference
                    .prepare_preview_frame(
                        FrameSet::Nv12(vec![upright.into()]),
                        source_color,
                        &[0; 2],
                    )
                    .unwrap();
                let preview = session
                    .prepare_preview_frame(
                        FrameSet::Native(NativeFrameSet::Cuda(vec![lease])),
                        Default::default(),
                        &[0; 2],
                    )
                    .unwrap();

                assert_eq!(transfers(&session), 2);

                let deadline = Instant::now() + Duration::from_secs(5);
                let recycled = loop {
                    if let Some(recycled) = pool.try_acquire() {
                        break recycled;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "paused preview pinned the CUDA slot"
                    );
                    std::thread::sleep(Duration::from_millis(1));
                };
                assert_eq!(recycled.cuda_frame().y_ptr, frame.y_ptr);
                upload_cuda(
                    &pack(&vec![16; native_y.len()]),
                    &pack(&vec![128; native_uv.len()]),
                );
                drop((recycled, held, pool));

                for (width, height, yaw, correction) in [(64, 48, 0.0, 1.0), (92, 44, 0.21, 0.4)] {
                    for engine in [&mut session, &mut reference] {
                        engine.resize_preview(width, height).unwrap();
                    }
                    let mut params = session.core().calibration().lenses[0].clone();
                    params.correction = correction;
                    let pose = RenderPose {
                        yaw,
                        ..Default::default()
                    };
                    let assert_pixels = |actual: &[u8], expected: &[u8]| {
                        assert_eq!(actual.len(), expected.len());
                        let limit = if format == GpuPixelFormat::P010 { 2 } else { 1 };
                        let max = actual
                            .iter()
                            .zip(expected)
                            .map(|(a, b)| a.abs_diff(*b))
                            .max()
                            .unwrap();
                        assert!(
                            max <= limit,
                            "{format:?}, full range={full_range}: max pixel difference {max}"
                        );
                    };
                    assert_pixels(
                        &panorama(&session, &preview, pose),
                        &panorama(&reference, &host, pose),
                    );
                    let image = session
                        .render_lens_preview(
                            &preview,
                            0,
                            SIZE,
                            &params,
                            wgpu::TextureFormat::Rgba8Unorm,
                        )
                        .unwrap();
                    let expected = reference
                        .render_lens_preview(
                            &host,
                            0,
                            SIZE,
                            &params,
                            wgpu::TextureFormat::Rgba8Unorm,
                        )
                        .unwrap();
                    assert_pixels(&capture(&gpu, &image), &capture(&gpu, &expected));
                    assert_pixels(
                        &record(&mut session, &preview, pose),
                        &record(&mut reference, &host, pose),
                    );
                }
                assert_eq!(transfers(&session), 2);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a GPU; lifetime-only inputs, no DMA-BUF import"]
    fn dmabuf_completion_progresses_with_one_capture_buffer() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        struct Recycle {
            completed: Arc<AtomicBool>,
            free: mpsc::Sender<()>,
        }
        impl Drop for Recycle {
            fn drop(&mut self) {
                assert!(
                    self.completed.load(Ordering::Acquire),
                    "recycled before GPU completion"
                );
                self.free.send(()).unwrap();
            }
        }

        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let mut completion = GpuCompletion::new(&gpu).unwrap();
        let buffer = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("completion regression"),
            size: 1024 * 1024,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (free, recycled) = mpsc::channel();
        for _ in 0..900 {
            let completed = Arc::new(AtomicBool::new(false));
            let frame = crate::source::lifetime_test_dmabuf_frame(Recycle {
                completed: completed.clone(),
                free: free.clone(),
            });
            let reads = completion.hold_dmabuf(vec![frame.clone(), frame]);
            let mut encoder = gpu.device().create_command_encoder(&Default::default());
            encoder.clear_buffer(&buffer, 0, None);
            gpu.queue().submit([encoder.finish()]);
            gpu.queue()
                .on_submitted_work_done(move || completed.store(true, Ordering::Release));
            drop(reads);
            recycled.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        completion.finish().unwrap();
        completion.finish().unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a GPU; lifetime-only inputs, no DMA-BUF import"]
    fn dmabuf_completion_drains_after_failed_frame_and_drop() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        for explicit_finish in [false, true] {
            let mut completion = GpuCompletion::new(&gpu).unwrap();
            let owner = Arc::new(());
            let weak = Arc::downgrade(&owner);
            let frame = crate::source::lifetime_test_dmabuf_frame(owner);
            let submit_then_fail = || -> Result<(), &'static str> {
                let _reads = completion.hold_dmabuf(vec![frame.clone(), frame.clone()]);
                gpu.queue().submit([]);
                Err("sink failed")
            };
            assert_eq!(submit_then_fail(), Err("sink failed"));
            drop(frame);
            if explicit_finish {
                completion.finish().unwrap();
            }
            drop(completion);
            assert!(weak.upgrade().is_none());
        }
    }
}
