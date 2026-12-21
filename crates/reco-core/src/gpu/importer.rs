//! Unified native GPU residency, lookahead staging, preview storage, and completion.

use std::marker::PhantomData;
use std::sync::Arc;

use crate::gpu::GpuContext;
use crate::render::PipelineError;
use crate::render::color::YuvColor;
#[cfg(target_os = "linux")]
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
        .map_err(|e| format!("GPU completion poll: {e}"))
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
        let (sender, receiver) = std::sync::mpsc::sync_channel::<CompletionWork>(2);
        let device = gpu.device().clone();
        let worker = std::thread::Builder::new()
            .name("gpu_completion".into())
            .spawn(move || {
                let mut result = Ok(());
                while let Ok(work) = receiver.recv() {
                    if let Err(e) = poll_completion(&device) {
                        result = Err(e);
                    }
                    #[cfg(target_os = "linux")]
                    drop(work);
                    #[cfg(not(target_os = "linux"))]
                    let _ = work;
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
        let disconnected = match self.sender.as_ref() {
            None => true,
            Some(tx) => matches!(
                tx.try_send(CompletionWork::Wake),
                Err(std::sync::mpsc::TrySendError::Disconnected(_))
            ),
        };
        if disconnected && let Err(e) = poll_completion(&self.device) {
            log::error!("{e}");
        }
    }

    #[cfg(target_os = "linux")]
    fn hold_dmabuf(&self, frames: Vec<crate::source::DmaBufFrame>) -> DmaBufRead {
        DmaBufRead {
            device: self.device.clone(),
            sender: self.sender.as_ref().expect("active worker").clone(),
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
        if let Err(e) = self.finish() {
            log::error!("{e}");
        }
    }
}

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
        if let Err(err) = self.sender.send(CompletionWork::RetireDmaBuf(frames)) {
            let CompletionWork::RetireDmaBuf(frames) = err.0 else {
                unreachable!()
            };
            if let Err(e) = reco_interop::gpu::wait_for_reads(&self.device) {
                log::error!("{e}");
            }
            drop(frames);
        }
    }
}

#[cfg(target_os = "linux")]
struct VramSlot {
    textures: Vec<[wgpu::Texture; 2]>,
    bind_groups: Vec<wgpu::BindGroup>,
}

#[cfg(target_os = "linux")]
struct VramPool {
    pixel_formats: Vec<GpuPixelFormat>,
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
        pixel_formats: &[GpuPixelFormat],
    ) -> Result<Self, String> {
        if source_sizes.len() != pixel_formats.len() {
            return Err(format!(
                "VramPool camera format count ({}) does not match stream count ({})",
                pixel_formats.len(),
                source_sizes.len()
            ));
        }
        if pixel_formats.contains(&GpuPixelFormat::P010)
            && !gpu
                .device()
                .features()
                .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            return Err(
                "VramPool P010 lookahead requires GPU TEXTURE_FORMAT_16BIT_NORM support".into(),
            );
        }
        let bps: Vec<usize> = pixel_formats.iter().map(|f| f.bytes_per_sample()).collect();
        let vram_bytes = crate::lookahead::image_bytes_per_camera(source_sizes, &bps)?
            .checked_mul(n_slots)
            .ok_or("lookahead pool byte size overflow")?;
        let vram_mb = vram_bytes as f64 / (1024.0 * 1024.0);
        let device = gpu.device();
        let (mut slots, mut free) = (
            Vec::with_capacity(n_slots),
            std::collections::VecDeque::with_capacity(n_slots),
        );
        for i in 0..n_slots {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let textures: Vec<_> = source_sizes
                    .iter()
                    .zip(pixel_formats)
                    .map(|(&(w, h), &fmt)| {
                        [
                            video_plane(device, w, h, fmt.y_format()),
                            video_plane(device, w / 2, h / 2, fmt.uv_format()),
                        ]
                    })
                    .collect();
                let bind_groups = textures
                    .iter()
                    .map(|[y, uv]| {
                        let (yv, uvv) = plane_views(y, uv);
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
            match res {
                Ok(slot) => {
                    slots.push(slot);
                    free.push_back(i);
                }
                Err(_) => {
                    return Err(format!(
                        "VRAM allocation failed at slot {i}/{n_slots} (~{vram_mb:.0} MB). Reduce --lookahead or use --no-zero-copy."
                    ));
                }
            }
        }
        log::info!("VramPool: {n_slots} per-input {pixel_formats:?} slots, ~{vram_mb:.0} MB VRAM");
        Ok(Self {
            pixel_formats: pixel_formats.to_vec(),
            slots,
            free,
        })
    }

    fn copy_from_textures(
        &self,
        gpu: &GpuContext,
        slot: usize,
        sources: &[(&wgpu::Texture, &wgpu::Texture)],
    ) -> Result<wgpu::SubmissionIndex, String> {
        let dst = &self.slots[slot];
        if sources.len() != dst.textures.len() {
            return Err(format!(
                "VRAM pool source count ({}) does not match configured streams ({})",
                sources.len(),
                dst.textures.len()
            ));
        }
        for (cam, (&(y, uv), [dy, duv])) in sources.iter().zip(&dst.textures).enumerate() {
            if (y.size(), uv.size()) != (dy.size(), duv.size())
                || (y.format(), uv.format()) != (dy.format(), duv.format())
            {
                return Err(format!(
                    "camera {cam} VRAM pool texture layout or format mismatch"
                ));
            }
        }
        let mut enc = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vram_pool_copy"),
            });
        for ((y, uv), [dy, duv]) in sources.iter().zip(&dst.textures) {
            enc.copy_texture_to_texture(y.as_image_copy(), dy.as_image_copy(), dy.size());
            enc.copy_texture_to_texture(uv.as_image_copy(), duv.as_image_copy(), duv.size());
        }
        let submission = gpu.queue().submit(Some(enc.finish()));
        Ok(submission)
    }
}

static NEXT_PREVIEW_FRAME_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Prepared camera images owning a preview slot on the GPU for zero-reupload redraws.
pub struct PreviewFrame {
    id: u64,
    device: wgpu::Device,
    slot: Arc<PreviewSlot>,
    sampling: Vec<VideoSampling>,
}

impl PreviewFrame {
    /// Monotonic identity unique to each prepared preview frame upload/import.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Displayed dimensions `(width, height)` for `camera` after applying its rotation.
    pub fn displayed_size(&self, camera: usize) -> Option<(u32, u32)> {
        let size = *self.slot.sizes.get(camera)?;
        let orientation = self.sampling.get(camera).map_or(0, |s| s.orientation);
        Some(crate::render::displayed_stream_size(size, orientation))
    }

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

    pub(crate) fn mark_d3d11_read(&self) -> Result<(), PipelineError> {
        #[cfg(target_os = "windows")]
        if let Some((sync, slot)) = &self.slot.d3d11_sync {
            sync.mark_slot_read(*slot).map_err(interop_error)?;
        }
        Ok(())
    }
}

#[derive(Clone, PartialEq, Eq)]
enum SlotLayout {
    Owned(InputFormat, Vec<GpuPixelFormat>),
    #[cfg(target_os = "windows")]
    D3d11(u64),
}

struct PreviewSlot {
    layout: SlotLayout,
    sizes: Vec<(u32, u32)>,
    textures: Vec<Vec<wgpu::Texture>>,
    bindings: Vec<wgpu::BindGroup>,
    #[cfg(target_os = "windows")]
    d3d11_sync: Option<(reco_interop::d3d11::D3d11SlotSync, usize)>,
}

impl PreviewSlot {
    fn owned(
        device: &wgpu::Device,
        texture_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        sizes: &[(u32, u32)],
        layout: SlotLayout,
        format: InputFormat,
        depths: &[GpuPixelFormat],
    ) -> Self {
        let planar = format == InputFormat::Yuv420p;
        let textures: Vec<_> = sizes
            .iter()
            .zip(depths)
            .map(|(&(w, h), &depth)| {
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
            #[cfg(target_os = "windows")]
            d3d11_sync: None,
        }
    }
}

/// Pins borrowed native surfaces through GPU read completion, including early errors and unwinding.
pub(crate) struct NativeReadGuard<'a> {
    #[cfg(target_os = "linux")]
    gpu: Option<GpuContext>,
    #[cfg(target_os = "linux")]
    leases: &'a [reco_interop::cuda_lease::CudaLease],
    _frame: PhantomData<&'a FrameSet>,
}

impl NativeReadGuard<'_> {
    #[cfg(target_os = "linux")]
    fn release_and_wait(&mut self) -> Result<(), String> {
        let Some(gpu) = self.gpu.take() else {
            return Ok(());
        };
        let shared: Vec<&reco_interop::vulkan::SharedTexture> = self
            .leases
            .iter()
            .flat_map(|lease| lease.shared_textures())
            .collect();
        let res = reco_interop::vulkan::release_shared_textures_to_external(&gpu, &shared)
            .map_err(|e| format!("CUDA/Vulkan release barrier: {e}"))
            .and_then(|sub| reco_interop::gpu::wait_for_submission(&gpu, sub));
        if res.is_err() {
            for lease in self.leases {
                lease.quarantine();
            }
        }
        res
    }

    pub(crate) fn finish(#[allow(unused_mut)] mut self) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        {
            self.release_and_wait()?;
        }
        Ok(())
    }
}

impl Drop for NativeReadGuard<'_> {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Err(e) = self.release_and_wait() {
            log::error!("{e}");
        }
    }
}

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
    pub(crate) fn views(&self) -> Vec<(&wgpu::TextureView, &wgpu::TextureView)> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Cuda(v) => v.clone(),
            #[cfg(target_os = "linux")]
            Self::DmaBuf { views, .. } => views.iter().map(|(y, uv)| (y, uv)).collect(),
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            Self::Metal { views, .. } => views.iter().map(|(y, uv)| (y, uv)).collect(),
            #[cfg(target_os = "windows")]
            Self::D3d11 { views, .. } => views.iter().map(|(y, uv)| (y, uv)).collect(),
        }
    }
}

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
    #[cfg(target_os = "windows")]
    d3d11_preview: Option<(u64, reco_interop::d3d11::D3d11StagingPool)>,
    #[cfg(target_os = "windows")]
    d3d11_next_generation: u64,
}

impl NativeImporter {
    pub(crate) const fn uses_lookahead_pool() -> bool {
        cfg!(any(target_os = "linux", target_os = "windows"))
    }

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

    pub(crate) fn has_allocated_lookahead_pool(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.vram_pool.is_some()
        }
        #[cfg(target_os = "windows")]
        {
            self.d3d11_staging
                .as_ref()
                .is_some_and(|pool| pool.is_allocated())
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            false
        }
    }

    #[cfg(target_os = "windows")]
    pub(crate) fn matches_d3d11_device(
        &self,
        device: Option<&reco_interop::d3d11::RetainedD3d11Device>,
    ) -> bool {
        match device {
            Some(dev) => self
                .d3d11_staging
                .as_ref()
                .is_some_and(|pool| pool.matches_retained_device(dev)),
            None => true,
        }
    }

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

    pub(crate) fn validate_lookahead_pool(
        &self,
        sizes: &[(u32, u32)],
        pool_size: usize,
        pixel_formats: &[GpuPixelFormat],
    ) -> Result<(), String> {
        let _ = (sizes, pool_size, pixel_formats);
        #[cfg(target_os = "linux")]
        if self
            .vram_pool
            .as_ref()
            .is_some_and(|p| p.slots.len() != pool_size || p.pixel_formats != pixel_formats)
        {
            return Err("lookahead pool size or pixel format changed; create a new session".into());
        }
        #[cfg(target_os = "windows")]
        if self
            .d3d11_staging
            .as_ref()
            .is_some_and(|p| !p.matches(sizes, pool_size, pixel_formats))
        {
            return Err("D3D11 staging layout changed; create a new session".into());
        }
        Ok(())
    }

    pub(crate) fn create_lookahead_pool(
        &mut self,
        gpu: &GpuContext,
        source_sizes: &[(u32, u32)],
        texture_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        slots: usize,
        pixel_formats: &[GpuPixelFormat],
    ) -> Result<(), String> {
        let _ = (
            gpu,
            source_sizes,
            texture_layout,
            sampler,
            slots,
            pixel_formats,
        );
        #[cfg(target_os = "linux")]
        if self.vram_pool.is_none() {
            self.vram_pool = Some(VramPool::new(
                gpu,
                source_sizes,
                texture_layout,
                sampler,
                slots,
                pixel_formats,
            )?);
        }
        #[cfg(target_os = "windows")]
        if self.d3d11_staging.is_none() {
            self.d3d11_staging = Some(
                reco_interop::d3d11::D3d11StagingPool::new(gpu, source_sizes, slots, pixel_formats)
                    .map_err(|e| format!("D3D11 staging pool: {e}"))?,
            );
        }
        Ok(())
    }

    #[cfg(target_os = "windows")]
    pub(crate) fn bind_d3d11_lookahead_device(
        &mut self,
        device: &reco_interop::d3d11::RetainedD3d11Device,
    ) -> Result<(), String> {
        if let Some(pool) = self.d3d11_staging.as_mut() {
            pool.init_with_retained_device(device)
                .map_err(|e| format!("D3D11 staging pool: {e}"))?;
        }
        Ok(())
    }

    pub(crate) fn begin_reads<'a>(
        gpu: &GpuContext,
        frame: &'a FrameSet,
    ) -> Result<Option<NativeReadGuard<'a>>, String> {
        let _ = (gpu, frame);
        #[cfg(target_os = "linux")]
        if let FrameSet::Native(NativeFrameSet::Cuda(leases)) = frame {
            let shared: Vec<&reco_interop::vulkan::SharedTexture> = leases
                .iter()
                .flat_map(|lease| lease.shared_textures())
                .collect();
            reco_interop::vulkan::acquire_shared_textures_from_external(gpu, &shared)
                .map_err(|e| format!("CUDA/Vulkan acquire barrier: {e}"))?;
            return Ok(Some(NativeReadGuard {
                gpu: Some(gpu.clone()),
                leases,
                _frame: PhantomData,
            }));
        }
        Ok(None)
    }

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
        pixel_formats: &[GpuPixelFormat],
    ) -> Result<bool, String> {
        let _ = (
            gpu,
            sizes,
            native,
            sequence,
            lookahead_frames,
            pixel_formats,
        );
        #[cfg(target_os = "windows")]
        {
            let NativeFrameSet::D3d11(cams) = native;
            self.stage_d3d11_batch(gpu, sizes, cams, sequence, lookahead_frames, pixel_formats)?;
            Ok(true)
        }
        #[cfg(not(target_os = "windows"))]
        {
            #[cfg(target_os = "linux")]
            if let NativeFrameSet::DmaBuf(cams) = native
                && !cams.iter().all(|f| f.is_nvmm())
            {
                self.prepared_dmabuf = Some((sequence, Self::import_uncached_dmabuf(gpu, cams)?));
                return Ok(true);
            }
            Ok(false)
        }
    }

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
        pixel_formats: &[GpuPixelFormat],
    ) -> Result<Option<usize>, String> {
        let _ = (gpu, sizes, sequence, lookahead_frames, pixel_formats);
        match native {
            #[cfg(target_os = "linux")]
            NativeFrameSet::Cuda(cams) => {
                let texs: Vec<_> = cams.iter().map(|l| l.textures()).collect();
                self.stage_textures_to_pool(gpu, &texs)
            }
            #[cfg(target_os = "linux")]
            NativeFrameSet::DmaBuf(cams) => {
                if self.vram_pool.is_none() {
                    return Ok(None);
                }
                let slot = if cams.iter().all(|f| f.is_nvmm()) {
                    let imp = self.import_cached_dmabuf(gpu, cams)?;
                    let refs: Vec<_> = imp.iter().map(|(y, uv)| (y, uv)).collect();
                    self.stage_textures_to_pool(gpu, &refs)?
                } else {
                    let imp = Self::import_uncached_dmabuf(gpu, cams)?;
                    let refs: Vec<_> = imp.iter().map(|t| (&t.y_texture, &t.uv_texture)).collect();
                    self.stage_textures_to_pool(gpu, &refs)?
                };
                if let Some(slot) = slot {
                    self.last_staged_slot = Some((sequence, slot));
                }
                Ok(slot)
            }
            #[cfg(target_os = "windows")]
            NativeFrameSet::D3d11(cams) => self
                .stage_d3d11_batch(gpu, sizes, cams, sequence, lookahead_frames, pixel_formats)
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
        let slot = pool
            .free
            .pop_front()
            .ok_or_else(|| format!("VRAM pool exhausted ({} slots)", pool.slots.len()))?;
        let submission = match pool.copy_from_textures(gpu, slot, cameras) {
            Ok(sub) => sub,
            Err(e) => {
                pool.free.push_back(slot);
                return Err(e);
            }
        };
        if let Err(e) = reco_interop::gpu::wait_for_submission(gpu, submission) {
            pool.free.push_back(slot);
            return Err(e);
        }
        Ok(Some(slot))
    }

    pub(crate) fn release_staged_slot(&mut self, slot: usize) {
        let _ = slot;
        #[cfg(target_os = "linux")]
        {
            if self.last_staged_slot.is_some_and(|(_, s)| s == slot) {
                self.last_staged_slot = None;
            }
            if let Some(pool) = self.vram_pool.as_mut() {
                debug_assert!(slot < pool.slots.len());
                pool.free.push_back(slot);
            }
        }
    }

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
            NativeFrameSet::Cuda(cams) => Ok(ImportedNative::Cuda(
                cams.iter().map(|l| l.views()).collect(),
            )),
            #[cfg(target_os = "linux")]
            NativeFrameSet::DmaBuf(cams) => {
                let reads = self.ensure_completion(gpu)?.hold_dmabuf(cams.to_vec());
                if cams.iter().all(|f| f.is_nvmm()) {
                    let views = self
                        .import_cached_dmabuf(gpu, cams)?
                        .iter()
                        .map(|(y, uv)| plane_views(y, uv))
                        .collect();
                    Ok(ImportedNative::DmaBuf {
                        views,
                        _textures: Vec::new(),
                        _reads: reads,
                    })
                } else {
                    let imported = match self.prepared_dmabuf.take() {
                        Some((seq, imp)) if seq == sequence => imp,
                        _ => Self::import_uncached_dmabuf(gpu, cams)?,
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
            NativeFrameSet::Metal(cams) => {
                if cams.len() != sizes.len()
                    || cams
                        .iter()
                        .zip(sizes)
                        .any(|(f, &s)| (f.width(), f.height()) != s)
                {
                    return Err("Metal camera count or dimensions do not match the executor".into());
                }
                let frame = self.import_metal_frame(gpu, cams)?;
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
    pub(crate) fn vram_slot_for_render(
        &self,
        slot: usize,
    ) -> Result<(&[wgpu::BindGroup], &[GpuPixelFormat]), String> {
        let pool = self
            .vram_pool
            .as_ref()
            .ok_or("VRAM lookahead pool not created")?;
        Ok((&pool.slots[slot].bind_groups, &pool.pixel_formats))
    }

    #[cfg(target_os = "windows")]
    pub(crate) fn d3d11_slot_views(
        &self,
        slot: usize,
    ) -> Result<Vec<(wgpu::TextureView, wgpu::TextureView)>, String> {
        self.d3d11_staging
            .as_ref()
            .ok_or("D3D11 staging pool not created")?
            .views(slot)
            .ok_or_else(|| "D3D11 frame slot not staged".into())
    }

    pub(crate) fn staged_stereo_views(&self, slot: usize) -> Option<[[wgpu::TextureView; 2]; 2]> {
        let _ = slot;
        #[cfg(target_os = "linux")]
        {
            let [l, r] = self.vram_pool.as_ref()?.slots[slot].textures.as_slice() else {
                return None;
            };
            Some([l, r].map(|p| p.each_ref().map(|t| t.create_view(&Default::default()))))
        }
        #[cfg(target_os = "windows")]
        {
            let [(ly, lu), (ry, ru)]: [(wgpu::TextureView, wgpu::TextureView); 2] =
                self.d3d11_staging.as_ref()?.views(slot)?.try_into().ok()?;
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
            return Some(
                pool.slots[slot]
                    .textures
                    .iter()
                    .map(|[y, uv]| plane_views(y, uv))
                    .collect(),
            );
        }
        if let Some((seq, imp)) = self.prepared_dmabuf.as_ref()
            && *seq == sequence
        {
            return Some(
                imp.iter()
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

    #[cfg(target_os = "windows")]
    pub(crate) fn mark_d3d11_slot_read(&self, slot: usize) -> Result<(), String> {
        if let Some(pool) = self.d3d11_staging.as_ref() {
            pool.mark_slot_read(slot)
                .map_err(|e| format!("D3D11 slot read sync: {e}"))?;
        }
        Ok(())
    }

    #[cfg(target_os = "windows")]
    pub(crate) fn mark_d3d11_sequence_read(&self, sequence: u64) -> Result<(), String> {
        if let Some(pool) = self.d3d11_staging.as_ref() {
            pool.mark_slot_read(pool.slot(sequence))
                .map_err(|e| format!("D3D11 slot read sync: {e}"))?;
        }
        Ok(())
    }

    pub(crate) fn finish_immediate_detect(&mut self, gpu: &GpuContext) -> Result<(), String> {
        let _ = gpu;
        #[cfg(target_os = "linux")]
        if self.prepared_dmabuf.is_some() {
            let sync = reco_interop::gpu::wait_for_reads(gpu.device());
            self.prepared_dmabuf = None;
            return sync;
        }
        Ok(())
    }

    pub(crate) fn finish_run(&mut self) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        {
            let res = self.completion.take().map_or(Ok(()), |mut c| c.finish());
            self.dmabuf_cache = None;
            self.prepared_dmabuf = None;
            self.last_staged_slot = None;
            res
        }
        #[cfg(target_os = "windows")]
        {
            if let Some(pool) = self.d3d11_staging.as_mut() {
                pool.drain_in_flight_copies()
                    .map_err(|e| format!("D3D11 staging drain: {e}"))?;
            }
            Ok(())
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        Ok(())
    }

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
            .position(|s| s.as_ref().is_none_or(|s| Arc::strong_count(s) == 1))
            .ok_or_else(|| invalid("both preview frame slots are in use"))?;

        let mut sampling =
            vec![video_sampling(InputFormat::Nv12, GpuPixelFormat::Nv12, color, 0)?; sizes.len()];
        let host_sampling = |fmt: InputFormat,
                             pixel: GpuPixelFormat|
         -> Result<Vec<VideoSampling>, PipelineError> {
            (0..sizes.len())
                .map(|i| video_sampling(fmt, pixel, color, rotations.get(i).copied().unwrap_or(0)))
                .collect()
        };
        frames.validate_host_images(sizes).map_err(invalid)?;

        let slot = match frames {
            FrameSet::Yuv420p(images) => {
                sampling = host_sampling(InputFormat::Yuv420p, GpuPixelFormat::Nv12)?;
                let depths = vec![GpuPixelFormat::Nv12; sizes.len()];
                let slot = self.owned_preview_slot(
                    index,
                    gpu.device(),
                    texture_layout,
                    sampler,
                    sizes,
                    InputFormat::Yuv420p,
                    &depths,
                );
                for (planes, img) in slot.textures.iter().zip(images) {
                    for (plane, bytes) in planes.iter().zip([&img.y, &img.u, &img.v]) {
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
                sampling = host_sampling(InputFormat::Nv12, GpuPixelFormat::Nv12)?;
                let depths = vec![GpuPixelFormat::Nv12; sizes.len()];
                let slot = self.owned_preview_slot(
                    index,
                    gpu.device(),
                    texture_layout,
                    sampler,
                    sizes,
                    InputFormat::Nv12,
                    &depths,
                );
                for (planes, img) in slot.textures.iter().zip(images) {
                    write_video_plane(gpu, &planes[0], &img.y, planes[0].width());
                    write_video_plane(gpu, &planes[1], &img.uv, planes[1].width() * 2);
                    #[cfg(test)]
                    {
                        self.preview_plane_transfers += 2;
                    }
                }
                slot
            }
            FrameSet::P010(images) => {
                validate_copy_format(gpu, GpuPixelFormat::P010)?;
                sampling = host_sampling(InputFormat::P010, GpuPixelFormat::P010)?;
                let depths = vec![GpuPixelFormat::P010; sizes.len()];
                let slot = self.owned_preview_slot(
                    index,
                    gpu.device(),
                    texture_layout,
                    sampler,
                    sizes,
                    InputFormat::P010,
                    &depths,
                );
                for (planes, img) in slot.textures.iter().zip(images) {
                    write_video_plane(
                        gpu,
                        &planes[0],
                        bytemuck::cast_slice(&img.y),
                        planes[0].width() * 2,
                    );
                    write_video_plane(
                        gpu,
                        &planes[1],
                        bytemuck::cast_slice(&img.uv),
                        planes[1].width() * 4,
                    );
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
                    let mut formats = Vec::with_capacity(images.len());
                    for (i, img) in images.iter().enumerate() {
                        if img.device() != gpu.device() {
                            return Err(invalid(format!(
                                "camera {i} CUDA image device does not match"
                            )));
                        }
                        let fmt = img.pixel_format();
                        formats.push(fmt);
                        sampling[i] = video_sampling(
                            InputFormat::Nv12,
                            fmt,
                            img.color(),
                            img.cuda_frame().rotation,
                        )?;
                    }
                    // Unwind- and error-safe ownership guard: guarantees acquired CUDA
                    // leases are either released back to VK_QUEUE_FAMILY_EXTERNAL and
                    // waited on, or quarantined so producers never reuse them after a
                    // copy error, device loss, or panic unwind.
                    struct PreviewCudaGuard<'a> {
                        gpu: &'a GpuContext,
                        images: Option<Vec<reco_interop::cuda_lease::CudaLease>>,
                    }
                    impl Drop for PreviewCudaGuard<'_> {
                        fn drop(&mut self) {
                            let Some(images) = self.images.take() else {
                                return;
                            };
                            let shared: Vec<&reco_interop::vulkan::SharedTexture> =
                                images.iter().flat_map(|i| i.shared_textures()).collect();
                            let released =
                                reco_interop::vulkan::release_shared_textures_to_external(
                                    self.gpu, &shared,
                                )
                                .map_err(|e| e.to_string())
                                .and_then(|sub| {
                                    reco_interop::gpu::wait_for_submission(self.gpu, sub)
                                });
                            if released.is_err() {
                                for img in &images {
                                    img.quarantine();
                                }
                            }
                            drop(images);
                        }
                    }

                    let shared: Vec<&reco_interop::vulkan::SharedTexture> =
                        images.iter().flat_map(|i| i.shared_textures()).collect();
                    reco_interop::vulkan::acquire_shared_textures_from_external(gpu, &shared)
                        .map_err(|e| invalid(format!("CUDA/Vulkan acquire barrier: {e}")))?;
                    let mut guard = PreviewCudaGuard {
                        gpu,
                        images: Some(images),
                    };
                    let slot = self.copy_native_preview(
                        index,
                        gpu,
                        texture_layout,
                        sampler,
                        sizes,
                        &formats,
                        guard
                            .images
                            .as_ref()
                            .expect("preview CUDA leases live")
                            .iter()
                            .map(|i| i.textures()),
                    )?;
                    {
                        let imgs = guard.images.as_ref().expect("preview CUDA leases live");
                        let shared: Vec<&reco_interop::vulkan::SharedTexture> =
                            imgs.iter().flat_map(|i| i.shared_textures()).collect();
                        reco_interop::vulkan::release_shared_textures_to_external(gpu, &shared)
                            .map_err(|e| invalid(format!("CUDA/Vulkan release barrier: {e}")))?;
                    }
                    let images = guard.images.take().expect("disarm preview CUDA guard");
                    let gpu_for_cb = gpu.clone();
                    gpu.queue().on_submitted_work_done(move || {
                        if gpu_for_cb.is_device_lost() {
                            for img in &images {
                                img.quarantine();
                            }
                        } else {
                            for img in &images {
                                if img.is_retired() {
                                    img.quarantine();
                                }
                            }
                        }
                        drop(images);
                    });
                    self.wake_completion(gpu);
                    slot
                }
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                NativeFrameSet::Metal(images) => {
                    check_count(images.len(), sizes)?;
                    let mut formats = Vec::with_capacity(images.len());
                    for (i, img) in images.iter().enumerate() {
                        let (pf, full_range) = img.video_layout().map_err(interop_error)?;
                        validate_copy_format(gpu, pf)?;
                        if (img.width(), img.height()) != sizes[i] {
                            return Err(invalid(format!(
                                "camera {i} Metal image size does not match"
                            )));
                        }
                        formats.push(pf);
                        sampling[i] = video_sampling(
                            InputFormat::Nv12,
                            pf,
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
                    let slot = match self.copy_native_preview(
                        index,
                        gpu,
                        texture_layout,
                        sampler,
                        sizes,
                        &formats,
                        imported.textures(),
                    ) {
                        Ok(s) => s,
                        Err(e) => {
                            imported.discard_unsubmitted();
                            return Err(e);
                        }
                    };
                    drop(imported);
                    self.wake_completion(gpu);
                    slot
                }
                #[cfg(target_os = "windows")]
                NativeFrameSet::D3d11(images) => {
                    check_count(images.len(), sizes)?;
                    let mut formats = Vec::with_capacity(images.len());
                    for (i, (img, slot_s)) in images.iter().zip(sampling.iter_mut()).enumerate() {
                        let fmt = img.pixel_format().map_err(interop_error)?;
                        formats.push(fmt);
                        *slot_s = video_sampling(
                            InputFormat::Nv12,
                            fmt,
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
                        &formats,
                    )?
                }
                #[cfg(target_os = "linux")]
                NativeFrameSet::DmaBuf(images) => {
                    check_count(images.len(), sizes)?;
                    let all_nvmm = images.iter().all(|i| i.is_nvmm());
                    if images.iter().any(|i| i.is_nvmm()) && !all_nvmm {
                        return Err(invalid(
                            "cannot mix NVMM and non-NVMM DMA-BUF preview frames",
                        ));
                    }
                    let mut formats = Vec::with_capacity(images.len());
                    for (i, img) in images.iter().enumerate() {
                        let info = img.info();
                        if (info.width, info.height) != sizes[i] {
                            return Err(invalid(format!(
                                "camera {i} DMA-BUF image size does not match"
                            )));
                        }
                        let fmt = match info.sample_format {
                            YuvSampleFormat::Unorm8 => GpuPixelFormat::Nv12,
                            YuvSampleFormat::P010 => GpuPixelFormat::P010,
                        };
                        validate_copy_format(gpu, fmt)?;
                        formats.push(fmt);
                        sampling[i] = video_sampling(
                            InputFormat::Nv12,
                            fmt,
                            color,
                            rotations.get(i).copied().unwrap_or(0),
                        )?;
                    }
                    let slot = if all_nvmm {
                        let imp = self
                            .import_cached_dmabuf(gpu, &images)
                            .map_err(interop_error)?;
                        let s = self.copy_native_preview(
                            index,
                            gpu,
                            texture_layout,
                            sampler,
                            sizes,
                            &formats,
                            imp.iter().map(|(y, uv)| (y, uv)),
                        )?;
                        gpu.queue()
                            .on_submitted_work_done(move || drop((imp, images)));
                        s
                    } else {
                        let imp =
                            Self::import_uncached_dmabuf(gpu, &images).map_err(interop_error)?;
                        let s = self.copy_native_preview(
                            index,
                            gpu,
                            texture_layout,
                            sampler,
                            sizes,
                            &formats,
                            imp.iter().map(|t| (&t.y_texture, &t.uv_texture)),
                        )?;
                        gpu.queue()
                            .on_submitted_work_done(move || drop((imp, images)));
                        s
                    };
                    self.wake_completion(gpu);
                    slot
                }
            },
        };
        self.preview_slots[index] = Some(Arc::clone(&slot));
        Ok(PreviewFrame {
            id: NEXT_PREVIEW_FRAME_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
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
        layout_bg: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        sizes: &[(u32, u32)],
        format: InputFormat,
        depths: &[GpuPixelFormat],
    ) -> Arc<PreviewSlot> {
        let layout = SlotLayout::Owned(format, depths.to_vec());
        match &self.preview_slots[index] {
            Some(slot) if slot.layout == layout && slot.sizes == sizes => Arc::clone(slot),
            _ => Arc::new(PreviewSlot::owned(
                device, layout_bg, sampler, sizes, layout, format, depths,
            )),
        }
    }

    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
    #[allow(clippy::too_many_arguments)]
    fn copy_native_preview<'a>(
        &mut self,
        index: usize,
        gpu: &GpuContext,
        layout_bg: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        sizes: &[(u32, u32)],
        formats: &[GpuPixelFormat],
        images: impl ExactSizeIterator<Item = (&'a wgpu::Texture, &'a wgpu::Texture)> + Clone,
    ) -> Result<Arc<PreviewSlot>, PipelineError> {
        check_count(images.len(), sizes)?;
        check_count(formats.len(), sizes)?;
        for (((y, uv), &(w, h)), &format) in images.clone().zip(sizes).zip(formats) {
            validate_copy_format(gpu, format)?;
            if y.format() != format.y_format()
                || uv.format() != format.uv_format()
                || (y.width(), y.height()) != (w, h)
                || (uv.width(), uv.height()) != (w / 2, h / 2)
                || [y, uv]
                    .iter()
                    .any(|p| !p.usage().contains(wgpu::TextureUsages::COPY_SRC))
            {
                return Err(invalid(
                    "native preview plane format, dimensions or copy usage do not match",
                ));
            }
        }
        self.ensure_completion(gpu).map_err(interop_error)?;
        let slot = self.owned_preview_slot(
            index,
            gpu.device(),
            layout_bg,
            sampler,
            sizes,
            InputFormat::Nv12,
            formats,
        );
        let mut enc = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview_native_copy"),
            });
        for ((y, uv), planes) in images.zip(&slot.textures) {
            for (src, dst) in [y, uv].into_iter().zip(planes) {
                enc.copy_texture_to_texture(src.as_image_copy(), dst.as_image_copy(), dst.size());
                #[cfg(test)]
                {
                    self.preview_plane_transfers += 1;
                }
            }
        }
        gpu.queue().submit(Some(enc.finish()));
        Ok(slot)
    }

    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
    fn ensure_completion(&mut self, gpu: &GpuContext) -> Result<&GpuCompletion, String> {
        if self.completion.is_none() {
            self.completion = Some(GpuCompletion::new(gpu)?);
        }
        Ok(self.completion.as_ref().expect("created"))
    }

    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
    fn wake_completion(&self, gpu: &GpuContext) {
        if let Some(c) = self.completion.as_ref() {
            c.wake();
        } else if let Err(e) = poll_completion(gpu.device()) {
            log::error!("{e}");
        }
    }

    #[cfg(target_os = "linux")]
    fn import_cached_dmabuf(
        &mut self,
        gpu: &GpuContext,
        cameras: &[reco_interop::dmabuf::DmaBufFrame],
    ) -> Result<Vec<(wgpu::Texture, wgpu::Texture)>, String> {
        let cache = self
            .dmabuf_cache
            .get_or_insert_with(reco_interop::dmabuf::DmaBufTextureCache::new);
        for (cam, f) in cameras.iter().enumerate() {
            cache
                .ensure_imported(gpu, f)
                .map_err(|e| format!("camera {cam} NVMM DMA-BUF import: {e}"))?;
        }
        Ok(cameras
            .iter()
            .map(|f| {
                let i = cache.get(f.info());
                (i.y_texture.clone(), i.uv_texture.clone())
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
            .map(|(c, f)| {
                reco_interop::dmabuf::import_dmabuf(gpu, f)
                    .map_err(|e| format!("camera {c} DMA-BUF import: {e}"))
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
        let cache = self.metal_cache.as_mut().expect("created");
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
        pixel_formats: &[GpuPixelFormat],
    ) -> Result<usize, String> {
        let slots = crate::lookahead::pool_slots(lookahead_frames)?;
        if let Some(pool) = self.d3d11_staging.as_ref() {
            if !pool.matches(sizes, slots, pixel_formats) {
                return Err("D3D11 staging layout changed; create a new session".into());
            }
        } else {
            self.d3d11_staging = Some(
                reco_interop::d3d11::D3d11StagingPool::new(gpu, sizes, slots, pixel_formats)
                    .map_err(|e| format!("D3D11 staging pool: {e}"))?,
            );
        }
        let pool = self.d3d11_staging.as_mut().expect("created");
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
        formats: &[GpuPixelFormat],
    ) -> Result<Arc<PreviewSlot>, PipelineError> {
        let mut next = None;
        let (generation, pool) = match &mut self.d3d11_preview {
            Some((g, p))
                if p.matches(sizes, self.preview_slots.len(), formats)
                    && p.matches_source_device(&images[0]).map_err(interop_error)? =>
            {
                (*g, p)
            }
            _ => {
                let g = self.d3d11_next_generation;
                let p = reco_interop::d3d11::D3d11StagingPool::new(
                    gpu,
                    sizes,
                    self.preview_slots.len(),
                    formats,
                )
                .map_err(interop_error)?;
                let (_, p) = next.insert((g, p));
                (g, p)
            }
        };
        let layout = SlotLayout::D3d11(generation);
        let cached = self.preview_slots[index]
            .as_ref()
            .filter(|s| s.layout == layout);
        pool.stage_frames(images, index).map_err(interop_error)?;
        let slot = cached.cloned().unwrap_or_else(|| {
            let bindings = pool
                .views(index)
                .expect("staged slot")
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
                d3d11_sync: Some((pool.slot_sync(), index)),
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
    Ok(VideoSampling {
        format,
        orientation: rotation_to_orientation(rotation).map_err(invalid)?,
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
    (count == sizes.len()).then_some(()).ok_or_else(|| {
        invalid(format!(
            "expected {} preview cameras, got {count}",
            sizes.len()
        ))
    })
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
    use crate::session::{Session, SessionConfig, SinkDelivery, SinkErrorPolicy, SinkOptions};
    use crate::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use crate::source::{Nv12Data, StreamLayout, Yuv420pData};
    use crate::stitch::test_support::{gpu_or_skip, tex2d, vp};
    use std::sync::Mutex;

    const SIZE: (u32, u32) = (64, 48);

    fn preview_session(gpu: &GpuContext) -> Session {
        let cal = Calibration::new(
            vec![Lens::flat(SIZE.0, SIZE.1)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        let cfg = SessionConfig {
            calibration: cal,
            viewport_size: vp(SIZE.0, SIZE.1),
            stream_layout: StreamLayout::separate(vec![SIZE]),
            input_format: InputFormat::Yuv420p,
            output_format: crate::gpu::OutputFormat::Rgba8Unorm,
        };
        Session::with_gpu(gpu.clone(), cfg).unwrap()
    }

    fn panorama(s: &Session, frame: &PreviewFrame, pose: RenderPose) -> Vec<u8> {
        let ((w, h), gpu) = (s.output_dims(), s.gpu().unwrap());
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let t = tex2d(gpu, w, h, wgpu::TextureFormat::Rgba8Unorm, usage);
        s.render_to_view(frame, pose, &t.create_view(&Default::default()))
            .unwrap();
        crate::gpu::readback_rgba_sync(gpu, &t, None).unwrap()
    }

    fn record(s: &mut Session, frame: &PreviewFrame, pose: RenderPose) -> Vec<u8> {
        struct Cap(Arc<Mutex<Vec<Vec<u8>>>>);
        impl OutputSink for Cap {
            fn name(&self) -> &str {
                "cap"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn consume(&mut self, f: OutputFrame<'_>) -> Result<(), SinkError> {
                self.0.lock().unwrap().push(f.data.to_vec());
                Ok(())
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Ok(())
            }
        }
        let cap = Arc::new(Mutex::new(Vec::new()));
        let opts = SinkOptions {
            delivery: SinkDelivery::Inline,
            on_error: SinkErrorPolicy::Abort,
        };
        s.add_sink(Box::new(Cap(cap.clone())), opts).unwrap();
        s.render_prepared_frame(frame, pose, None).unwrap();
        s.finish_sinks().unwrap();
        cap.lock().unwrap().pop().unwrap()
    }

    fn nv12(yuv: [u8; 3]) -> Nv12Data {
        let n = (SIZE.0 * SIZE.1) as usize;
        Nv12Data {
            size: SIZE,
            y: vec![yuv[0]; n],
            uv: [yuv[1], yuv[2]].repeat(n / 4),
        }
    }

    #[test]
    fn preview_host_color_two_slot_isolation_paused_redraw_and_multicam() {
        let Some(gpu) = gpu_or_skip() else { return };
        let mut s = preview_session(&gpu);
        let (pose, lens, center) = (
            RenderPose::default(),
            s.calibration().lenses[0].clone(),
            ((SIZE.1 / 2) * SIZE.0 + SIZE.0 / 2) as usize,
        );
        for color in [
            YuvColor::default(),
            YuvColor {
                matrix: YuvMatrix::Bt601,
                full_range: true,
                ..Default::default()
            },
            YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                full_range: true,
                ..Default::default()
            },
        ] {
            let yuv = [140u8, 82, 149];
            let img = nv12(yuv);
            let [yf, uf, vf] = yuv.map(|c| f64::from(c) / 255.0);
            let exp = yuv_to_rgb(yf, uf, vf, color);
            let yuv420 = Yuv420pData {
                size: SIZE,
                y: img.y.clone(),
                u: img.uv.iter().step_by(2).copied().collect(),
                v: img.uv.iter().skip(1).step_by(2).copied().collect(),
            };
            let planar = s
                .prepare_preview_frame(FrameSet::Yuv420p(vec![yuv420.into()]), color, &[0; 2])
                .unwrap();
            let inter = s
                .prepare_preview_frame(FrameSet::Nv12(vec![img.into()]), color, &[0; 2])
                .unwrap();
            let p_pano = panorama(&s, &planar, pose);
            assert!(
                p_pano[center * 4..center * 4 + 3]
                    .iter()
                    .zip(exp)
                    .all(|(a, e)| a.abs_diff((e * 255.0).round() as u8) <= 1)
            );
            assert_eq!(panorama(&s, &inter, pose), p_pano);
            let mut lp = |f| {
                let t = s
                    .render_lens_preview(f, 0, SIZE, &lens, wgpu::TextureFormat::Rgba8Unorm)
                    .unwrap();
                crate::gpu::readback_rgba_sync(&gpu, &t, None).unwrap()
            };
            let p_lens = lp(&planar);
            assert_eq!(lp(&inter), p_lens);
            assert_eq!(record(&mut s, &inter, pose), record(&mut s, &planar, pose));
        }

        let mut s = preview_session(&gpu);
        let prep = |s: &mut Session, y| {
            s.prepare_preview_frame(
                FrameSet::Nv12(vec![nv12([y, 128, 128]).into()]),
                Default::default(),
                &[0; 2],
            )
        };
        let displayed = prep(&mut s, 75).unwrap();
        let before = panorama(&s, &displayed, pose);
        for bad in [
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
                s.prepare_preview_frame(FrameSet::Nv12(bad), Default::default(), &[0; 2])
                    .is_err()
            );
            assert_eq!(panorama(&s, &displayed, pose), before);
        }
        let cand = prep(&mut s, 170).unwrap();
        assert!(prep(&mut s, 210).is_err() && panorama(&s, &cand, pose) != before);
        let old_plane = displayed.slot.textures[0][0].clone();
        drop(displayed);
        let next = prep(&mut s, 210).unwrap();
        assert_eq!(next.slot.textures[0][0], old_plane);
        drop((cand, next));

        let mut s = preview_session(&gpu);
        let img = Arc::new(nv12([120, 110, 145]));
        let weak = Arc::downgrade(&img);
        let frame = s
            .prepare_preview_frame(FrameSet::Nv12(vec![img]), Default::default(), &[0; 2])
            .unwrap();
        assert!(weak.upgrade().is_none() && s.gpu_exec_ref().importer.preview_plane_transfers == 2);
        let orig = panorama(&s, &frame, pose);
        s.resize_preview(92, 44).unwrap();
        s.edit_calibration(|c| c.lenses[0].correction = 0.4)
            .unwrap();
        let cur_lens = s.calibration().lenses[0].clone();
        let _ = s
            .render_lens_preview(&frame, 0, SIZE, &cur_lens, wgpu::TextureFormat::Rgba8Unorm)
            .unwrap();
        let p2 = RenderPose { yaw: 0.17, ..pose };
        assert_eq!(
            (
                panorama(&s, &frame, p2).len(),
                record(&mut s, &frame, p2).len()
            ),
            (92 * 44 * 4, 92 * 44 * 3 / 2)
        );
        assert_eq!(s.gpu_exec_ref().importer.preview_plane_transfers, 2);
        s.resize_preview(SIZE.0, SIZE.1).unwrap();
        assert_eq!(panorama(&s, &frame, pose), orig);

        let (layout, sampler, mut imp) = (
            video_texture_layout(gpu.device()),
            video_sampler(gpu.device()),
            NativeImporter::default(),
        );
        for n in [3usize, 4] {
            let frames = FrameSet::Nv12(
                (0..n)
                    .map(|i| {
                        Arc::new(Nv12Data {
                            size: (16, 16),
                            y: vec![(40 + i * 30) as u8; 256],
                            uv: vec![128; 128],
                        })
                    })
                    .collect(),
            );
            let f = imp
                .prepare_preview(
                    &gpu,
                    &vec![(16, 16); n],
                    &layout,
                    &sampler,
                    frames,
                    Default::default(),
                    &vec![0; n],
                )
                .unwrap();
            for cam in 0..n {
                let _ = f.camera(cam);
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
        assert!(gpu.supports_zero_copy());
        cuda_ensure_context().unwrap();
        for format in [GpuPixelFormat::Nv12, GpuPixelFormat::P010] {
            for full_range in [false, true] {
                let color = YuvColor {
                    matrix: YuvMatrix::Bt2020Ncl,
                    full_range,
                    ..Default::default()
                };
                let pool = CudaSlotPool::new(&gpu, SIZE, format, color, 180).unwrap();
                let (lease, held) = (pool.try_acquire().unwrap(), pool.try_acquire().unwrap());
                assert!(pool.try_acquire().is_none());
                let frame = lease.cuda_frame();
                let mut upright = nv12([180, 104, 155]);
                upright.y[..(SIZE.0 * SIZE.1 / 4) as usize].fill(56);
                let native_y: Vec<_> = upright.y.iter().rev().copied().collect();
                let native_uv: Vec<_> = upright
                    .uv
                    .chunks_exact(2)
                    .rev()
                    .flatten()
                    .copied()
                    .collect();
                let pack = |c: &[u8]| {
                    if format == GpuPixelFormat::P010 {
                        c.iter()
                            .flat_map(|&s| (u16::from(s) << 8).to_le_bytes())
                            .collect()
                    } else {
                        c.to_vec()
                    }
                };
                let upload = |y: &[u8], uv: &[u8]| {
                    let row = SIZE.0 as usize * format.bytes_per_sample();
                    // SAFETY: `frame` owns valid device Y and UV planes allocated for `SIZE`.
                    unsafe {
                        cuda_memcpy_htod_2d(
                            frame.y_ptr,
                            frame.y_pitch,
                            y,
                            row,
                            row,
                            SIZE.1 as usize,
                        )
                        .unwrap();
                        cuda_memcpy_htod_2d(
                            frame.uv_ptr,
                            frame.uv_pitch,
                            uv,
                            row,
                            row,
                            (SIZE.1 / 2) as usize,
                        )
                        .unwrap();
                    }
                    cuda_synchronize().unwrap();
                };
                upload(&pack(&native_y), &pack(&native_uv));
                let (mut s, mut r) = (preview_session(&gpu), preview_session(&gpu));
                let host = r
                    .prepare_preview_frame(FrameSet::Nv12(vec![upright.into()]), color, &[0; 2])
                    .unwrap();
                let prev = s
                    .prepare_preview_frame(
                        FrameSet::Native(NativeFrameSet::Cuda(vec![lease])),
                        Default::default(),
                        &[0; 2],
                    )
                    .unwrap();
                let deadline = Instant::now() + Duration::from_secs(5);
                let recycled = loop {
                    if let Some(l) = pool.try_acquire() {
                        break l;
                    }
                    assert!(Instant::now() < deadline);
                    std::thread::sleep(Duration::from_millis(1));
                };
                assert_eq!(recycled.cuda_frame().y_ptr, frame.y_ptr);
                upload(
                    &pack(&vec![16; native_y.len()]),
                    &pack(&vec![128; native_uv.len()]),
                );
                drop((recycled, held, pool));
                let (p, lim) = (
                    RenderPose {
                        yaw: 0.21,
                        ..Default::default()
                    },
                    if format == GpuPixelFormat::P010 { 2 } else { 1 },
                );
                assert!(
                    panorama(&s, &prev, p)
                        .iter()
                        .zip(panorama(&r, &host, p))
                        .all(|(a, b)| a.abs_diff(b) <= lim)
                );
                assert!(
                    record(&mut s, &prev, p)
                        .iter()
                        .zip(record(&mut r, &host, p))
                        .all(|(a, b)| a.abs_diff(b) <= lim)
                );
                assert_eq!(s.gpu_exec_ref().importer.preview_plane_transfers, 2);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a GPU; lifetime-only inputs, no DMA-BUF import"]
    fn dmabuf_completion_progresses_and_drains_on_error() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        };
        use std::time::Duration;
        struct Recycle(Arc<AtomicBool>, mpsc::Sender<()>);
        impl Drop for Recycle {
            fn drop(&mut self) {
                assert!(self.0.load(Ordering::Acquire));
                self.1.send(()).unwrap();
            }
        }
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let mut comp = GpuCompletion::new(&gpu).unwrap();
        let buf = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 1024 * 1024,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (tx, rx) = mpsc::channel();
        for _ in 0..900 {
            let done = Arc::new(AtomicBool::new(false));
            let f = crate::source::lifetime_test_dmabuf_frame(Recycle(done.clone(), tx.clone()));
            let reads = comp.hold_dmabuf(vec![f.clone(), f]);
            let mut enc = gpu.device().create_command_encoder(&Default::default());
            enc.clear_buffer(&buf, 0, None);
            gpu.queue().submit([enc.finish()]);
            gpu.queue()
                .on_submitted_work_done(move || done.store(true, Ordering::Release));
            drop(reads);
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        comp.finish().unwrap();
        for explicit in [false, true] {
            let (mut c, owner) = (GpuCompletion::new(&gpu).unwrap(), Arc::new(()));
            let weak = Arc::downgrade(&owner);
            let f = crate::source::lifetime_test_dmabuf_frame(owner);
            let reads = c.hold_dmabuf(vec![f.clone(), f]);
            gpu.queue().submit([]);
            drop(reads);
            if explicit {
                c.finish().unwrap();
            }
            drop(c);
            assert!(weak.upgrade().is_none());
        }
    }
}
