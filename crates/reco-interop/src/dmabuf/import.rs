//! Unified Linux DMA-BUF Vulkan import for Jetson NVMM and Linux VAAPI (`DRM_PRIME_2`).
//!
//! Imports semi-planar NV12 (`R8Unorm` + `Rg8Unorm`) and P010 (`R16Unorm` +
//! `Rg16Unorm`) DMA-BUF frames into wgpu textures via
//! `VK_EXT_external_memory_dma_buf`, `VK_EXT_queue_family_foreign`, and (for
//! VAAPI) `VK_EXT_image_drm_format_modifier`.
//!
//! Shared-BO `DrmModifier` frames are imported as a single non-disjoint
//! multi-planar `VkImage` (`G8_B8R8_2PLANE_420_UNORM` /
//! `G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16`), while separate-BO, `Linear`,
//! and `Optimal` frames use one raw `VkImage` per plane (`initialLayout =
//! UNDEFINED`, `TRANSFER_SRC` usage). Imported planes are copied on the GPU
//! via `vkCmdCopyImage` into wgpu-owned destination textures inside a single
//! `wgpu::Queue::submit` (`pre_transit -> raw_copy -> post_transit`):
//!
//! 1. `pre_transit`: `CommandEncoder::transition_resources` moves the
//!    wgpu-owned destination textures to `COPY_DST` (`TRANSFER_DST_OPTIMAL`).
//! 2. `raw_copy` (`CommandEncoder::as_hal_mut::<Vulkan>`): acquires the raw
//!    DMA-BUF planes from `VK_QUEUE_FAMILY_FOREIGN_EXT` (`GENERAL ->
//!    TRANSFER_SRC_OPTIMAL`), emits `vkCmdCopyImage` for both planes, and
//!    releases ownership back to `VK_QUEUE_FAMILY_FOREIGN_EXT`
//!    (`TRANSFER_SRC_OPTIMAL -> GENERAL`).
//! 3. `post_transit`: `CommandEncoder::transition_resources` moves the
//!    destination textures to `RESOURCE` (`SHADER_READ_ONLY_OPTIMAL`).
//!
//! This coordinates all queue submissions with wgpu's internal `VkQueue`
//! synchronization and avoids wrapping external DMA-BUF images through
//! `Device::create_texture_from_hal` (which in `wgpu-core` 28 tracks initial
//! layout as `UNDEFINED`, allowing drivers to discard contents on first use).

use std::collections::HashMap;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::sync::{Mutex, OnceLock};

use ash::vk;
use thiserror::Error;
use wgpu::hal::api::Vulkan;

use super::{DRM_FORMAT_MOD_INVALID, DmaBufFrame, DmaBufFrameInfo, DmaBufPlane, DmaBufTiling};
use crate::format::YuvSampleFormat;
use crate::gpu::GpuContext;

/// Cached DRM modifier capability metadata for `(device_uuid, driver_uuid, vk_format, modifier)`.
#[derive(Clone, Copy)]
struct CachedDrmModifier {
    plane_count: u32,
    tiling_features: vk::FormatFeatureFlags,
    importable: bool,
    dedicated_only: bool,
    max_extent: vk::Extent3D,
}

type ModifierCacheKey = ([u8; 16], [u8; 16], i32, u64);

/// Process-wide cache of queried DRM format modifier capabilities keyed by
/// immutable Vulkan device and driver UUIDs (never recyclable object handles).
///
/// Avoids repeated `vkGetPhysicalDeviceFormatProperties2` queries on every frame
/// while enforcing VUID-02264/02265 on all direct `import_dmabuf` calls.
/// Transient Vulkan query errors are never cached.
static DRM_MODIFIER_CACHE: OnceLock<Mutex<HashMap<ModifierCacheKey, Option<CachedDrmModifier>>>> =
    OnceLock::new();

/// Errors returned while validating or importing a Linux DMA-BUF frame into Vulkan.
#[derive(Debug, Error)]
pub enum DmaBufImportError {
    /// The active wgpu backend is not Vulkan.
    #[error("wgpu backend is not Vulkan")]
    NotVulkan,
    /// A required Vulkan external-memory, foreign-queue, or DRM-modifier extension is missing.
    #[error("missing required Vulkan extension: {0}")]
    MissingExtension(&'static str),
    /// The frame dimensions, sample format, or DRM modifier layout are unsupported.
    #[error("unsupported DMA-BUF layout: {0}")]
    UnsupportedLayout(String),
    /// A Vulkan or wgpu API call failed during image creation, binding, copy, or sync.
    #[error("Vulkan error: {0}")]
    Vulkan(String),
    /// Duplicating a DMA-BUF file descriptor via `fcntl(F_DUPFD_CLOEXEC)` failed.
    #[error("dup() failed: {0}")]
    DupFd(std::io::Error),
    /// Querying kernel inode identity via `fstat` failed.
    #[error("DMA-buf identity query failed: {0}")]
    Identity(std::io::Error),
}

/// Y + UV textures imported from a semi-planar NV12 or P010 DMA-BUF frame.
pub struct DmaBufTextures {
    /// Imported Y (luma) plane texture (`R8Unorm` or `R16Unorm`).
    pub y_texture: wgpu::Texture,
    /// Imported UV (interleaved chroma) plane texture (`Rg8Unorm` or `Rg16Unorm`).
    pub uv_texture: wgpu::Texture,
}

/// Whether `gpu` is a non-CPU Vulkan device with the extensions required for
/// `DRM_PRIME_2` DMA-BUF import (`VK_KHR_external_memory_fd`,
/// `VK_EXT_external_memory_dma_buf`, `VK_EXT_image_drm_format_modifier`,
/// `VK_EXT_queue_family_foreign`).
pub fn supports_drm_modifier_import(gpu: &GpuContext) -> bool {
    if !gpu.is_vulkan() || gpu.adapter_info.device_type == wgpu::DeviceType::Cpu {
        return false;
    }
    // SAFETY: guard borrows `gpu.device` until end of block.
    let Some(hal_device) = (unsafe { gpu.device.as_hal::<Vulkan>() }) else {
        return false;
    };
    let exts = hal_device.enabled_device_extensions();
    exts.contains(&ash::khr::external_memory_fd::NAME)
        && exts.contains(&ash::ext::external_memory_dma_buf::NAME)
        && exts.contains(&ash::ext::image_drm_format_modifier::NAME)
        && exts.contains(&ash::ext::queue_family_foreign::NAME)
}

/// Reuses Vulkan DMA-BUF imports and paired destination textures for fixed
/// capture pools (Jetson NVMM) while file descriptors still identify the same
/// kernel allocation and plane layout. Recycled fd numbers replace the stale
/// cache entry.
///
/// Every [`Self::ensure_imported`] call (hit or miss) runs the GPU acquire,
/// `vkCmdCopyImage`, and release into the cached destination textures so newly
/// decoded frames in a ring-buffer pool are always synchronized and refreshed.
#[derive(Default)]
pub struct DmaBufTextureCache {
    cache: HashMap<(i32, i32), CachedImport>,
}

struct CachedImport {
    identity: ImportIdentity,
    vk_device: vk::Device,
    queue_family: u32,
    queue: wgpu::Queue,
    raw: Option<RawDmaBufSource>,
    textures: DmaBufTextures,
}

impl CachedImport {
    fn raw_images(&self) -> RawSourceImages {
        self.raw
            .as_ref()
            .expect("CachedImport raw planes live until Drop")
            .images()
    }
}

impl Drop for CachedImport {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            // Defer Vulkan destruction until submitted GPU copies referencing these
            // images finish. `raw` holds only `wgpu::Device` (not `wgpu::Queue`),
            // avoiding any reference cycle with `Queue`'s lifetime tracker.
            self.queue.on_submitted_work_done(move || drop(raw));
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ImportIdentity {
    y_alloc: (libc::dev_t, libc::ino_t),
    uv_alloc: (libc::dev_t, libc::ino_t),
    width: u32,
    height: u32,
    sample_format: YuvSampleFormat,
    y_layout: (u64, u64, u64, DmaBufTiling),
    uv_layout: (u64, u64, u64, DmaBufTiling),
}

impl ImportIdentity {
    fn read(info: &DmaBufFrameInfo) -> Result<Self, DmaBufImportError> {
        let y_alloc = stat_fd(info.y.fd)?;
        let uv_alloc = if info.uv.fd == info.y.fd {
            y_alloc
        } else {
            stat_fd(info.uv.fd)?
        };
        Ok(Self {
            y_alloc,
            uv_alloc,
            width: info.width,
            height: info.height,
            sample_format: info.sample_format,
            y_layout: (
                info.y.offset,
                info.y.pitch,
                info.y.object_size,
                info.y.tiling,
            ),
            uv_layout: (
                info.uv.offset,
                info.uv.pitch,
                info.uv.object_size,
                info.uv.tiling,
            ),
        })
    }
}

fn stat_fd(fd: i32) -> Result<(libc::dev_t, libc::ino_t), DmaBufImportError> {
    let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: fstat writes the complete structure on success. The caller keeps
    // the owning frame (and therefore this fd's allocation) alive throughout.
    if unsafe { libc::fstat(fd, stat.as_mut_ptr()) } != 0 {
        return Err(DmaBufImportError::Identity(std::io::Error::last_os_error()));
    }
    let stat = unsafe { stat.assume_init() };
    Ok((stat.st_dev, stat.st_ino))
}

impl DmaBufTextureCache {
    /// Create an empty DMA-BUF texture cache.
    pub fn new() -> Self {
        Self {
            cache: HashMap::with_capacity(8),
        }
    }

    /// Import (on cache miss) and copy the current DMA-BUF frame into its cached
    /// destination textures. Retains a [`DmaBufFrame`] clone until the GPU copy
    /// submission finishes. Call before [`Self::get`].
    pub fn ensure_imported(
        &mut self,
        gpu: &GpuContext,
        frame: &DmaBufFrame,
    ) -> Result<(), DmaBufImportError> {
        let info = frame.info();
        if gpu.is_device_lost() {
            return Err(DmaBufImportError::Vulkan(
                "GPU device lost before DMA-BUF import".into(),
            ));
        }
        let identity = ImportIdentity::read(info)?;
        let vk_device = {
            // SAFETY: guard borrows `gpu.device` until end of block.
            let hal_device =
                unsafe { gpu.device.as_hal::<Vulkan>() }.ok_or(DmaBufImportError::NotVulkan)?;
            hal_device.raw_device().handle()
        };
        let key = (info.y.fd, info.uv.fd);

        if let Some(entry) = self.cache.get(&key)
            && entry.identity == identity
            && entry.vk_device == vk_device
        {
            copy_dmabuf_to_textures(
                gpu,
                entry.queue_family,
                entry.raw_images(),
                &entry.textures,
                info.width,
                info.height,
                false,
                frame.clone(),
                None,
            )?;
            return Ok(());
        }

        crate::profile_scope!("dmabuf_cache_miss");
        let (raw_source, textures, queue_family, vk_device) = prepare_import_resources(gpu, info)?;
        let entry = CachedImport {
            identity,
            vk_device,
            queue_family,
            queue: gpu.queue.clone(),
            raw: Some(raw_source),
            textures,
        };
        copy_dmabuf_to_textures(
            gpu,
            entry.queue_family,
            entry.raw_images(),
            &entry.textures,
            info.width,
            info.height,
            true,
            frame.clone(),
            None,
        )?;
        log::debug!(
            "DMA-BUF cache: imported fds={key:?} ({}x{} {:?}, pool size: {})",
            info.width,
            info.height,
            info.sample_format,
            self.cache.len() + usize::from(!self.cache.contains_key(&key)),
        );
        self.cache.insert(key, entry);
        Ok(())
    }

    /// Borrow cached textures for a frame previously passed to [`Self::ensure_imported`].
    pub fn get(&self, info: &DmaBufFrameInfo) -> &DmaBufTextures {
        &self
            .cache
            .get(&(info.y.fd, info.uv.fd))
            .expect("DmaBufTextureCache::get called before ensure_imported")
            .textures
    }
}

/// Probe whether `gpu` can import a DMA-BUF with `frame`'s formats, dimensions,
/// and DRM format modifiers, including an end-to-end test import that waits for
/// its GPU copy submission to finish before returning so the caller can safely
/// drop or recycle the probed surface immediately.
pub fn probe_dmabuf_import(gpu: &GpuContext, frame: &DmaBufFrame) -> Result<(), DmaBufImportError> {
    let (textures, submission_index) = import_dmabuf_with_submission(gpu, frame)?;
    // Wait for the probe's copy + release submission to finish before returning
    // so the producer cannot recycle or unmap the probed DMA-BUF while Vulkan is
    // still executing `vkCmdCopyImage`. Catch backend device-loss panics from
    // `wgpu::Device::poll` and surface them as `DmaBufImportError::Vulkan`.
    let poll_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gpu.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission_index),
            timeout: None,
        })
    }));
    match poll_result {
        Ok(Ok(_)) => {}
        Ok(Err(e)) => {
            return Err(DmaBufImportError::Vulkan(format!(
                "wgpu device poll after probe: {e}"
            )));
        }
        Err(payload) => {
            let msg = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("device poll panicked");
            return Err(DmaBufImportError::Vulkan(format!(
                "wgpu device poll panicked after probe: {msg}"
            )));
        }
    }
    drop(textures);
    if gpu.is_device_lost() {
        return Err(DmaBufImportError::Vulkan(
            "GPU device lost during DMA-BUF probe".into(),
        ));
    }
    Ok(())
}

/// Import a semi-planar NV12 or P010 DMA-BUF frame as two wgpu textures (`Y`, `UV`).
///
/// Each plane's fd is duplicated internally (`F_DUPFD_CLOEXEC`) and copied on
/// the GPU into wgpu-owned textures in a single synchronized `wgpu::Queue::submit`.
/// A clone of `frame` is retained internally until the submitted GPU copy finishes,
/// preventing producer surface recycling even if callers drop `frame` early.
pub fn import_dmabuf(
    gpu: &GpuContext,
    frame: &DmaBufFrame,
) -> Result<DmaBufTextures, DmaBufImportError> {
    let (textures, _submission) = import_dmabuf_with_submission(gpu, frame)?;
    Ok(textures)
}

fn import_dmabuf_with_submission(
    gpu: &GpuContext,
    frame: &DmaBufFrame,
) -> Result<(DmaBufTextures, wgpu::SubmissionIndex), DmaBufImportError> {
    crate::profile_scope!("dmabuf_import");
    let info = frame.info();
    if gpu.is_device_lost() {
        return Err(DmaBufImportError::Vulkan(
            "GPU device lost before DMA-BUF import".into(),
        ));
    }
    let (raw_source, textures, queue_family, _vk_device) = prepare_import_resources(gpu, info)?;
    let src_images = raw_source.images();
    let submission = copy_dmabuf_to_textures(
        gpu,
        queue_family,
        src_images,
        &textures,
        info.width,
        info.height,
        true,
        frame.clone(),
        Some(raw_source),
    )?;
    Ok((textures, submission))
}

fn same_dmabuf_bo(y_fd: i32, uv_fd: i32) -> Result<bool, DmaBufImportError> {
    if y_fd == uv_fd {
        return Ok(true);
    }
    let (y_dev, y_ino) = stat_fd(y_fd)?;
    let (uv_dev, uv_ino) = stat_fd(uv_fd)?;
    Ok(y_ino != 0 && y_dev == uv_dev && y_ino == uv_ino)
}

fn ranges_overlap(a_start: u64, a_size: u64, b_start: u64, b_size: u64) -> bool {
    let a_end = a_start.saturating_add(a_size);
    let b_end = b_start.saturating_add(b_size);
    a_start < b_end && b_start < a_end
}

fn prepare_import_resources(
    gpu: &GpuContext,
    info: &DmaBufFrameInfo,
) -> Result<(RawDmaBufSource, DmaBufTextures, u32, vk::Device), DmaBufImportError> {
    let (y_fmt, uv_fmt) = validate_frame_formats(gpu, info)?;
    validate_extensions(gpu, info)?;
    if info.y.fd < 0 {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "dmabuf_y: invalid DMA-BUF fd {}",
            info.y.fd
        )));
    }
    if info.uv.fd < 0 {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "dmabuf_uv: invalid DMA-BUF fd {}",
            info.uv.fd
        )));
    }
    let shared_bo = same_dmabuf_bo(info.y.fd, info.uv.fd)?;
    let shared_drm_modifier = match (shared_bo, info.y.tiling, info.uv.tiling) {
        (true, DmaBufTiling::DrmModifier(y_mod), DmaBufTiling::DrmModifier(uv_mod))
            if y_mod == uv_mod =>
        {
            Some(y_mod)
        }
        _ => None,
    };

    let (raw_source, queue_family, vk_device) = unsafe {
        let hal_device = gpu
            .device
            .as_hal::<Vulkan>()
            .ok_or(DmaBufImportError::NotVulkan)?;
        let raw_device = hal_device.raw_device();
        let instance = hal_device.shared_instance().raw_instance();
        let physical = hal_device.raw_physical_device();
        let queue_family = hal_device.queue_family_index();
        let vk_device = raw_device.handle();

        let source = if let Some(modifier) = shared_drm_modifier {
            let vk_format = multiplanar_vk_format(info.sample_format);
            let external_dedicated_only = validate_drm_modifier(
                instance,
                physical,
                vk_format,
                modifier,
                2,
                info.width,
                info.height,
            )?;
            let plane = prepare_multiplanar_drm_modifier(
                &gpu.device,
                instance,
                raw_device,
                physical,
                info,
                vk_format,
                modifier,
                external_dedicated_only,
            )?;
            RawDmaBufSource::MultiPlanar(plane)
        } else {
            let y_dedicated_only = validate_plane_format_support(
                instance,
                physical,
                wgpu_format_to_vk(y_fmt),
                info.y.tiling,
                info.width,
                info.height,
            )?;
            let uv_dedicated_only = validate_plane_format_support(
                instance,
                physical,
                wgpu_format_to_vk(uv_fmt),
                info.uv.tiling,
                info.width / 2,
                info.height / 2,
            )?;

            let (y, (y_off, y_size)) = prepare_plane(
                &gpu.device,
                instance,
                raw_device,
                physical,
                &info.y,
                info.width,
                info.height,
                y_fmt,
                y_dedicated_only,
                "dmabuf_y",
            )?;
            let (uv, (uv_off, uv_size)) = prepare_plane(
                &gpu.device,
                instance,
                raw_device,
                physical,
                &info.uv,
                info.width / 2,
                info.height / 2,
                uv_fmt,
                uv_dedicated_only,
                "dmabuf_uv",
            )?;
            if shared_bo && ranges_overlap(y_off, y_size, uv_off, uv_size) {
                return Err(DmaBufImportError::UnsupportedLayout(format!(
                    "shared DMA-BUF plane memory ranges overlap: Y [{y_off}..{}) vs UV [{uv_off}..{})",
                    y_off.saturating_add(y_size),
                    uv_off.saturating_add(uv_size),
                )));
            }
            RawDmaBufSource::Separate { y, uv }
        };
        (source, queue_family, vk_device)
    };

    let scopes = WgpuErrorScopes::push(&gpu.device);
    let y_texture = allocate_destination_texture(gpu, info.width, info.height, y_fmt, "dmabuf_y")?;
    let uv_texture =
        allocate_destination_texture(gpu, info.width / 2, info.height / 2, uv_fmt, "dmabuf_uv")?;
    scopes.check()?;

    Ok((
        raw_source,
        DmaBufTextures {
            y_texture,
            uv_texture,
        },
        queue_family,
        vk_device,
    ))
}

/// Captures wgpu Validation, OutOfMemory, and Internal errors synchronously on the
/// current thread and pops them in reverse push order on drop or [`Self::check`].
struct WgpuErrorScopes {
    // Dropped in declaration order (innermost -> outermost), matching reverse push order.
    validation: wgpu::ErrorScopeGuard,
    oom: wgpu::ErrorScopeGuard,
    internal: wgpu::ErrorScopeGuard,
}

impl WgpuErrorScopes {
    fn push(device: &wgpu::Device) -> Self {
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        Self {
            validation,
            oom,
            internal,
        }
    }

    fn check(self) -> Result<(), DmaBufImportError> {
        // On wgpu-core native backends, `ErrorScopeGuard::pop` resolves immediately
        // via `core::future::ready` without polling the device.
        let val_err = pollster::block_on(self.validation.pop());
        let oom_err = pollster::block_on(self.oom.pop());
        let int_err = pollster::block_on(self.internal.pop());
        if let Some(err) = val_err.or(oom_err).or(int_err) {
            return Err(DmaBufImportError::Vulkan(format!("wgpu: {err}")));
        }
        Ok(())
    }
}

fn validate_frame_formats(
    gpu: &GpuContext,
    info: &DmaBufFrameInfo,
) -> Result<(wgpu::TextureFormat, wgpu::TextureFormat), DmaBufImportError> {
    if info.width == 0
        || info.height == 0
        || !info.width.is_multiple_of(2)
        || !info.height.is_multiple_of(2)
    {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "DMA-BUF requires non-zero even dimensions, got {}x{}",
            info.width, info.height
        )));
    }
    let max_dim = gpu.max_texture_dimension_2d();
    if info.width > max_dim || info.height > max_dim {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "DMA-BUF dimensions {}x{} exceed max texture dimension {max_dim}",
            info.width, info.height
        )));
    }
    match info.sample_format {
        YuvSampleFormat::Unorm8 => {
            Ok((wgpu::TextureFormat::R8Unorm, wgpu::TextureFormat::Rg8Unorm))
        }
        YuvSampleFormat::P010 => {
            if !gpu
                .device
                .features()
                .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
            {
                return Err(DmaBufImportError::UnsupportedLayout(
                    "P010 DMA-BUF requires TEXTURE_FORMAT_16BIT_NORM".into(),
                ));
            }
            Ok((
                wgpu::TextureFormat::R16Unorm,
                wgpu::TextureFormat::Rg16Unorm,
            ))
        }
    }
}

/// Validate required Vulkan extensions on `gpu`.
fn validate_extensions(gpu: &GpuContext, info: &DmaBufFrameInfo) -> Result<(), DmaBufImportError> {
    let hal_device =
        unsafe { gpu.device.as_hal::<Vulkan>() }.ok_or(DmaBufImportError::NotVulkan)?;
    let exts = hal_device.enabled_device_extensions();
    if !exts.contains(&ash::khr::external_memory_fd::NAME) {
        return Err(DmaBufImportError::MissingExtension(
            "VK_KHR_external_memory_fd",
        ));
    }
    if !exts.contains(&ash::ext::external_memory_dma_buf::NAME) {
        return Err(DmaBufImportError::MissingExtension(
            "VK_EXT_external_memory_dma_buf",
        ));
    }
    if !exts.contains(&ash::ext::queue_family_foreign::NAME) {
        return Err(DmaBufImportError::MissingExtension(
            "VK_EXT_queue_family_foreign",
        ));
    }
    let uses_modifier = matches!(info.y.tiling, DmaBufTiling::DrmModifier(_))
        || matches!(info.uv.tiling, DmaBufTiling::DrmModifier(_));
    if uses_modifier && !exts.contains(&ash::ext::image_drm_format_modifier::NAME) {
        return Err(DmaBufImportError::MissingExtension(
            "VK_EXT_image_drm_format_modifier",
        ));
    }
    Ok(())
}

unsafe fn physical_device_uuids(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> ([u8; 16], [u8; 16]) {
    let mut id_props = vk::PhysicalDeviceIDProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
    unsafe {
        instance.get_physical_device_properties2(physical, &mut props2);
    }
    (id_props.device_uuid, id_props.driver_uuid)
}

unsafe fn list_drm_format_modifiers(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    vk_format: vk::Format,
) -> Vec<vk::DrmFormatModifierPropertiesEXT> {
    let mut mod_list = vk::DrmFormatModifierPropertiesListEXT::default();
    let mut fmt_props = vk::FormatProperties2::default().push_next(&mut mod_list);
    unsafe {
        instance.get_physical_device_format_properties2(physical, vk_format, &mut fmt_props);
    }
    if mod_list.drm_format_modifier_count == 0 {
        return Vec::new();
    }
    let mut modifiers = vec![
        vk::DrmFormatModifierPropertiesEXT::default();
        mod_list.drm_format_modifier_count as usize
    ];
    let mut mod_list = vk::DrmFormatModifierPropertiesListEXT::default()
        .drm_format_modifier_properties(&mut modifiers);
    let mut fmt_props = vk::FormatProperties2::default().push_next(&mut mod_list);
    unsafe {
        instance.get_physical_device_format_properties2(physical, vk_format, &mut fmt_props);
    }
    modifiers
}

unsafe fn query_dmabuf_image_format_props(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    vk_format: vk::Format,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    modifier: Option<u64>,
) -> Result<Option<(vk::ExternalMemoryProperties, vk::Extent3D)>, DmaBufImportError> {
    let mut mod_info = modifier.map(|m| {
        vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(m)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
    });
    let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut query = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(vk_format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(tiling)
        .usage(usage)
        .push_next(&mut ext_info);
    if let Some(mod_info) = mod_info.as_mut() {
        query = query.push_next(mod_info);
    }
    let mut ext_props = vk::ExternalImageFormatProperties::default();
    let mut img_props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
    match unsafe {
        instance.get_physical_device_image_format_properties2(physical, &query, &mut img_props)
    } {
        Ok(()) => {
            let max_extent = img_props.image_format_properties.max_extent;
            Ok(Some((ext_props.external_memory_properties, max_extent)))
        }
        Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => Ok(None),
        Err(err) => Err(DmaBufImportError::Vulkan(format!(
            "vkGetPhysicalDeviceImageFormatProperties2({vk_format:?}, {tiling:?}, modifier={modifier:?}): {err:?}"
        ))),
    }
}

unsafe fn query_drm_modifier_caps(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    vk_format: vk::Format,
    modifier: u64,
    expected_plane_count: u32,
) -> Result<Option<CachedDrmModifier>, DmaBufImportError> {
    let modifiers = unsafe { list_drm_format_modifiers(instance, physical, vk_format) };
    let Some(entry) = modifiers
        .iter()
        .find(|props| props.drm_format_modifier == modifier)
    else {
        return Ok(None);
    };
    let plane_count = entry.drm_format_modifier_plane_count;
    let tiling_features = entry.drm_format_modifier_tiling_features;

    if plane_count != expected_plane_count
        || !tiling_features.contains(vk::FormatFeatureFlags::TRANSFER_SRC)
    {
        return Ok(Some(CachedDrmModifier {
            plane_count,
            tiling_features,
            importable: false,
            dedicated_only: false,
            max_extent: vk::Extent3D::default(),
        }));
    }

    let (importable, dedicated_only, max_extent) = match unsafe {
        query_dmabuf_image_format_props(
            instance,
            physical,
            vk_format,
            vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
            vk::ImageUsageFlags::TRANSFER_SRC,
            Some(modifier),
        )?
    } {
        Some((ext_mem, max_extent)) => (
            ext_mem
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
                && ext_mem
                    .compatible_handle_types
                    .contains(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT),
            ext_mem
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY),
            max_extent,
        ),
        None => (false, false, vk::Extent3D::default()),
    };

    Ok(Some(CachedDrmModifier {
        plane_count,
        tiling_features,
        importable,
        dedicated_only,
        max_extent,
    }))
}

/// Validate DRM modifier support and return whether `VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT`
/// is required for DMA-BUF imports of this `(format, modifier)`.
unsafe fn validate_drm_modifier(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    vk_format: vk::Format,
    modifier: u64,
    expected_plane_count: u32,
    width: u32,
    height: u32,
) -> Result<bool, DmaBufImportError> {
    if modifier == DRM_FORMAT_MOD_INVALID {
        return Err(DmaBufImportError::UnsupportedLayout(
            "DRM_FORMAT_MOD_INVALID cannot be imported".into(),
        ));
    }

    let (device_uuid, driver_uuid) = unsafe { physical_device_uuids(instance, physical) };
    let key: ModifierCacheKey = (device_uuid, driver_uuid, vk_format.as_raw(), modifier);
    let cache = DRM_MODIFIER_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cached = {
        let guard = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.get(&key).copied()
    };
    let caps = match cached {
        Some(val) => val,
        None => {
            let val = unsafe {
                query_drm_modifier_caps(
                    instance,
                    physical,
                    vk_format,
                    modifier,
                    expected_plane_count,
                )
            }?;
            let mut guard = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.len() < 256 {
                guard.insert(key, val);
            }
            val
        }
    };

    let Some(caps) = caps else {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "DRM modifier {modifier:#x} is not supported for {vk_format:?}"
        )));
    };
    if caps.plane_count != expected_plane_count {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "DRM modifier {modifier:#x} for {vk_format:?} requires {} memory planes (expected {expected_plane_count})",
            caps.plane_count
        )));
    }
    if !caps
        .tiling_features
        .contains(vk::FormatFeatureFlags::TRANSFER_SRC)
    {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "DRM modifier {modifier:#x} for {vk_format:?} lacks TRANSFER_SRC ({:?})",
            caps.tiling_features
        )));
    }
    if !caps.importable {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "DRM modifier {modifier:#x} for {vk_format:?} is not DMA-BUF importable"
        )));
    }
    if width > caps.max_extent.width || height > caps.max_extent.height {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "plane {width}x{height} exceeds max extent {}x{} for modifier {modifier:#x}",
            caps.max_extent.width, caps.max_extent.height
        )));
    }
    Ok(caps.dedicated_only)
}

/// Validate non-modifier DMA-BUF importability and return whether
/// `VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT` is required.
unsafe fn validate_non_modifier_dmabuf(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    vk_format: vk::Format,
    tiling: vk::ImageTiling,
    width: u32,
    height: u32,
) -> Result<bool, DmaBufImportError> {
    let props = unsafe {
        query_dmabuf_image_format_props(
            instance,
            physical,
            vk_format,
            tiling,
            vk::ImageUsageFlags::TRANSFER_SRC,
            None,
        )?
    };
    let Some((ext_mem, max_extent)) = props else {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "{vk_format:?} with tiling {tiling:?} does not support DMA-BUF import"
        )));
    };
    let importable = ext_mem
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        && ext_mem
            .compatible_handle_types
            .contains(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    if !importable {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "{vk_format:?} with tiling {tiling:?} is not DMA-BUF importable"
        )));
    }
    if width > max_extent.width || height > max_extent.height {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "plane {width}x{height} exceeds max extent {}x{} for {vk_format:?} ({tiling:?})",
            max_extent.width, max_extent.height
        )));
    }
    Ok(ext_mem
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY))
}

unsafe fn validate_plane_format_support(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    vk_format: vk::Format,
    tiling: DmaBufTiling,
    width: u32,
    height: u32,
) -> Result<bool, DmaBufImportError> {
    match tiling {
        DmaBufTiling::DrmModifier(modifier) => unsafe {
            validate_drm_modifier(instance, physical, vk_format, modifier, 1, width, height)
        },
        DmaBufTiling::Linear => unsafe {
            validate_non_modifier_dmabuf(
                instance,
                physical,
                vk_format,
                vk::ImageTiling::LINEAR,
                width,
                height,
            )
        },
        DmaBufTiling::Optimal => unsafe {
            validate_non_modifier_dmabuf(
                instance,
                physical,
                vk_format,
                vk::ImageTiling::OPTIMAL,
                width,
                height,
            )
        },
    }
}

fn multiplanar_vk_format(sample_format: YuvSampleFormat) -> vk::Format {
    match sample_format {
        YuvSampleFormat::Unorm8 => vk::Format::G8_B8R8_2PLANE_420_UNORM,
        YuvSampleFormat::P010 => vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
    }
}

fn wgpu_format_to_vk(format: wgpu::TextureFormat) -> vk::Format {
    match format {
        wgpu::TextureFormat::R8Unorm => vk::Format::R8_UNORM,
        wgpu::TextureFormat::Rg8Unorm => vk::Format::R8G8_UNORM,
        wgpu::TextureFormat::R16Unorm => vk::Format::R16_UNORM,
        wgpu::TextureFormat::Rg16Unorm => vk::Format::R16G16_UNORM,
        other => unreachable!("validated DMA-BUF format: {other:?}"),
    }
}

/// Owns a raw external Vulkan DMA-BUF image + memory allocation.
///
/// Only retains a `wgpu::Device` handle (never `wgpu::Queue`) so it can safely
/// be captured in `Queue::on_submitted_work_done` callbacks without creating a
/// reference cycle with wgpu's queue lifetime tracker.
struct RawDmaBufPlane {
    device: wgpu::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
}

impl Drop for RawDmaBufPlane {
    fn drop(&mut self) {
        if self.image == vk::Image::null() && self.memory == vk::DeviceMemory::null() {
            return;
        }
        unsafe {
            if let Some(hal_device) = self.device.as_hal::<Vulkan>() {
                let raw = hal_device.raw_device();
                if self.image != vk::Image::null() {
                    raw.destroy_image(self.image, None);
                }
                if self.memory != vk::DeviceMemory::null() {
                    raw.free_memory(self.memory, None);
                }
            }
        }
    }
}

/// Owns the imported raw Vulkan DMA-BUF image(s) for a frame.
enum RawDmaBufSource {
    /// Two separate single-plane images (separate BOs, or `Linear`/`Optimal`).
    Separate {
        y: RawDmaBufPlane,
        uv: RawDmaBufPlane,
    },
    /// One non-disjoint 2-plane image (shared-BO `DrmModifier` NV12/P010).
    MultiPlanar(RawDmaBufPlane),
}

impl RawDmaBufSource {
    fn images(&self) -> RawSourceImages {
        match self {
            Self::Separate { y, uv } => RawSourceImages::Separate {
                y: y.image,
                uv: uv.image,
            },
            Self::MultiPlanar(plane) => RawSourceImages::MultiPlanar(plane.image),
        }
    }
}

#[derive(Clone, Copy)]
enum RawSourceImages {
    Separate { y: vk::Image, uv: vk::Image },
    MultiPlanar(vk::Image),
}

fn query_dmabuf_lseek_size(fd: i32) -> u64 {
    unsafe {
        let size = libc::lseek(fd, 0, libc::SEEK_END);
        if size >= 0 {
            let _ = libc::lseek(fd, 0, libc::SEEK_SET);
            size as u64
        } else {
            0
        }
    }
}

struct ValidatedPlaneImage {
    pending: RawDmaBufPlane,
    bind_offset: u64,
    linear_subresource_size: Option<u64>,
    mem_reqs: vk::MemoryRequirements,
    requires_dedicated_allocation: bool,
    prefers_dedicated_allocation: bool,
}

unsafe fn query_image_memory_requirements(
    raw_device: &ash::Device,
    vk_image: vk::Image,
) -> (vk::MemoryRequirements, bool, bool) {
    let req_info = vk::ImageMemoryRequirementsInfo2::default().image(vk_image);
    let mut dedicated_reqs = vk::MemoryDedicatedRequirements::default();
    let mut mem_reqs2 = vk::MemoryRequirements2::default().push_next(&mut dedicated_reqs);
    unsafe {
        raw_device.get_image_memory_requirements2(&req_info, &mut mem_reqs2);
    }
    (
        mem_reqs2.memory_requirements,
        dedicated_reqs.requires_dedicated_allocation == vk::TRUE,
        dedicated_reqs.prefers_dedicated_allocation == vk::TRUE,
    )
}

fn validate_bind_offset_alignment(
    bind_offset: u64,
    alignment: u64,
    label: &'static str,
) -> Result<(), DmaBufImportError> {
    // Validate memoryOffset alignment before allocating or binding
    // (VUID-vkBindImageMemory-memoryOffset-01048).
    if alignment != 0 && !bind_offset.is_multiple_of(alignment) {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "{label}: bind offset {bind_offset} is not aligned to required alignment {alignment}"
        )));
    }
    Ok(())
}

/// Import `src_fd` into a `VkDeviceMemory` and bind it to `pending.image` at `bind_offset`.
///
/// Validates alignment, backing BO size, optional `Linear` subresource size,
/// and `VUID-VkMemoryDedicatedAllocateInfo-image-02964` before allocating or
/// binding memory. Returns `(pending, mem_reqs.size)`.
#[allow(clippy::too_many_arguments)]
unsafe fn import_dmabuf_memory_and_bind(
    instance: &ash::Instance,
    raw_device: &ash::Device,
    physical_device: vk::PhysicalDevice,
    mut pending: RawDmaBufPlane,
    src_fd: i32,
    explicit_object_size: u64,
    bind_offset: u64,
    linear_subresource_size: Option<u64>,
    mem_reqs: vk::MemoryRequirements,
    requires_dedicated_allocation: bool,
    prefers_dedicated_allocation: bool,
    external_dedicated_only: bool,
    prefer_dedicated: bool,
    multiplanar_shared_bo: bool,
    label: &'static str,
) -> Result<(RawDmaBufPlane, u64), DmaBufImportError> {
    let vk_image = pending.image;
    validate_bind_offset_alignment(bind_offset, mem_reqs.alignment, label)?;

    let dup_fd = unsafe { libc::fcntl(src_fd, libc::F_DUPFD_CLOEXEC, 0) };
    if dup_fd < 0 {
        return Err(DmaBufImportError::DupFd(std::io::Error::last_os_error()));
    }
    // SAFETY: fcntl(F_DUPFD_CLOEXEC) returned a new fd owned exclusively by this call.
    let owned_fd = unsafe { OwnedFd::from_raw_fd(dup_fd) };
    let fd = owned_fd.as_raw_fd();

    // Intersect image memory type bits with DMA-BUF fd compatible memory types
    // (VUID-VkMemoryAllocateInfo-memoryTypeIndex-00648).
    let ext_fd_device = ash::khr::external_memory_fd::Device::new(instance, raw_device);
    let mut fd_props = vk::MemoryFdPropertiesKHR::default();
    unsafe {
        ext_fd_device.get_memory_fd_properties(
            vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            fd,
            &mut fd_props,
        )
    }
    .map_err(|e| {
        DmaBufImportError::Vulkan(format!(
            "{label}: vkGetMemoryFdPropertiesKHR(fd={fd}): {e:?}"
        ))
    })?;
    let compatible_bits = mem_reqs.memory_type_bits & fd_props.memory_type_bits;

    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    let memory_type_index = (0..mem_props.memory_type_count)
        .find(|&i| (compatible_bits & (1 << i)) != 0)
        .ok_or_else(|| {
            DmaBufImportError::Vulkan(format!(
                "{label}: no compatible memory type (image={:#x}, fd={:#x})",
                mem_reqs.memory_type_bits, fd_props.memory_type_bits
            ))
        })?;

    let dmabuf_lseek = query_dmabuf_lseek_size(fd);
    let bo_size = if explicit_object_size > 0 {
        explicit_object_size
    } else if dmabuf_lseek > 0 {
        dmabuf_lseek
    } else {
        mem_reqs.size
    };

    if let Some(linear_size) = linear_subresource_size {
        let linear_end = bind_offset.checked_add(linear_size).ok_or_else(|| {
            DmaBufImportError::UnsupportedLayout(format!(
                "{label}: linear plane offset + subresource size overflow"
            ))
        })?;
        if bo_size < linear_end {
            return Err(DmaBufImportError::UnsupportedLayout(format!(
                "{label}: DMA-BUF size {bo_size} smaller than linear subresource end {linear_end}"
            )));
        }
    }

    let required_end = bind_offset.checked_add(mem_reqs.size).ok_or_else(|| {
        DmaBufImportError::UnsupportedLayout(format!("{label}: bind offset + size overflow"))
    })?;
    if bo_size < required_end {
        return Err(DmaBufImportError::Vulkan(format!(
            "{label}: DMA-BUF size {bo_size} smaller than required {required_end} (offset={bind_offset}, mem_reqs={})",
            mem_reqs.size
        )));
    }

    // Vulkan forbids VkMemoryDedicatedAllocateInfo with non-zero bind memoryOffset
    // (VUID-vkBindImageMemory-memory-02628) and requires allocationSize == mem_reqs.size
    // (VUID-VkMemoryDedicatedAllocateInfo-image-02964). Per Vulkan external memory rules,
    // VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT may require dedicated allocation even
    // when VkMemoryDedicatedRequirements::requiresDedicatedAllocation is false.
    let requires_dedicated = requires_dedicated_allocation || external_dedicated_only;
    let wants_dedicated = prefers_dedicated_allocation || prefer_dedicated;
    let (use_dedicated, alloc_size) = if requires_dedicated {
        if bind_offset != 0 {
            return Err(DmaBufImportError::UnsupportedLayout(format!(
                "{label}: driver requires dedicated allocation but bind_offset={bind_offset}"
            )));
        }
        (true, mem_reqs.size)
    } else if wants_dedicated
        && bind_offset == 0
        && (multiplanar_shared_bo || bo_size == mem_reqs.size)
    {
        (true, mem_reqs.size)
    } else {
        (false, bo_size)
    };

    let mut import_info = vk::ImportMemoryFdInfoKHR::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
        .fd(fd);
    let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().image(vk_image);
    // Keep import_info chained after dedicated_info when dedicated is enabled
    // (alloc -> dedicated -> import) for embedded drivers that inspect dedicated->pNext.
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(alloc_size)
        .memory_type_index(memory_type_index)
        .push_next(&mut import_info);
    if use_dedicated {
        alloc_info = alloc_info.push_next(&mut dedicated_info);
    }

    log::trace!(
        "DMA-BUF import {label}: alloc={alloc_size} (bo={bo_size}, lseek={dmabuf_lseek}, req={}) offset={bind_offset} align={} dedicated={use_dedicated} memType={memory_type_index} imgBits={:#x} fdBits={:#x}",
        mem_reqs.size,
        mem_reqs.alignment,
        mem_reqs.memory_type_bits,
        fd_props.memory_type_bits,
    );

    // Transfer fd ownership out of `OwnedFd` before `vkAllocateMemory`:
    // Vulkan consumes (closes) the fd on successful import, and some drivers
    // also close it on certain error paths; ignoring `EBADF` via `libc::close`
    // avoids panicking on a double-close while preventing fd leaks on failure.
    let raw_fd = owned_fd.into_raw_fd();
    let device_memory = unsafe { raw_device.allocate_memory(&alloc_info, None) }.map_err(|e| {
        let _ = unsafe { libc::close(raw_fd) };
        DmaBufImportError::Vulkan(format!("{label}: vkAllocateMemory(fd={raw_fd}): {e:?}"))
    })?;
    pending.memory = device_memory;

    unsafe { raw_device.bind_image_memory(vk_image, device_memory, bind_offset) }
        .map_err(|e| DmaBufImportError::Vulkan(format!("{label}: vkBindImageMemory: {e:?}")))?;

    Ok((pending, mem_reqs.size))
}

#[allow(clippy::too_many_arguments)]
unsafe fn prepare_multiplanar_drm_modifier(
    device: &wgpu::Device,
    instance: &ash::Instance,
    raw_device: &ash::Device,
    physical_device: vk::PhysicalDevice,
    info: &DmaBufFrameInfo,
    vk_format: vk::Format,
    modifier: u64,
    external_dedicated_only: bool,
) -> Result<RawDmaBufPlane, DmaBufImportError> {
    if modifier == DRM_FORMAT_MOD_INVALID {
        return Err(DmaBufImportError::UnsupportedLayout(
            "DRM_FORMAT_MOD_INVALID cannot be imported".into(),
        ));
    }
    if info.y.pitch == 0 || info.uv.pitch == 0 {
        return Err(DmaBufImportError::UnsupportedLayout(
            "dmabuf_multiplanar: DRM modifier planes require non-zero row pitch".into(),
        ));
    }

    let mut external_info = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    // Per Vulkan spec (VUID-VkImageDrmFormatModifierExplicitCreateInfoEXT-size-02267..02269),
    // `size`, `array_pitch`, and `depth_pitch` MUST be 0 for single-layer 2D modifier imports.
    let plane_layouts = [
        vk::SubresourceLayout {
            offset: info.y.offset,
            size: 0,
            row_pitch: info.y.pitch,
            array_pitch: 0,
            depth_pitch: 0,
        },
        vk::SubresourceLayout {
            offset: info.uv.offset,
            size: 0,
            row_pitch: info.uv.pitch,
            array_pitch: 0,
            depth_pitch: 0,
        },
    ];
    let mut modifier_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
        .drm_format_modifier(modifier)
        .plane_layouts(&plane_layouts);

    // Non-disjoint multi-planar image: both planes share one DMA-BUF BO bound at offset 0.
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk_format)
        .extent(vk::Extent3D {
            width: info.width,
            height: info.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(vk::ImageUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut external_info)
        .push_next(&mut modifier_info);

    let vk_image = unsafe { raw_device.create_image(&image_info, None) }.map_err(|e| {
        DmaBufImportError::Vulkan(format!("dmabuf_multiplanar: vkCreateImage: {e:?}"))
    })?;
    let pending = RawDmaBufPlane {
        device: device.clone(),
        image: vk_image,
        memory: vk::DeviceMemory::null(),
    };

    let explicit_size = match (info.y.object_size, info.uv.object_size) {
        (0, 0) => 0,
        (y, 0) => y,
        (0, uv) => uv,
        (y, uv) => y.min(uv),
    };
    let (mem_reqs, requires_dedicated_allocation, prefers_dedicated_allocation) =
        unsafe { query_image_memory_requirements(raw_device, vk_image) };
    let (plane, _mem_size) = unsafe {
        import_dmabuf_memory_and_bind(
            instance,
            raw_device,
            physical_device,
            pending,
            info.y.fd,
            explicit_size,
            0,
            None,
            mem_reqs,
            requires_dedicated_allocation,
            prefers_dedicated_allocation,
            external_dedicated_only,
            false,
            true,
            "dmabuf_multiplanar",
        )
    }?;
    Ok(plane)
}

/// Create the external `VkImage` for a single plane and run all pre-FD layout and
/// alignment checks (`Linear` pitch / subresource offset and `memoryOffset` alignment).
#[allow(clippy::too_many_arguments)]
unsafe fn create_and_validate_plane_image(
    device: &wgpu::Device,
    raw_device: &ash::Device,
    plane: &DmaBufPlane,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    label: &'static str,
) -> Result<ValidatedPlaneImage, DmaBufImportError> {
    let vk_format = wgpu_format_to_vk(format);
    let mut external_info = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);

    // Per Vulkan spec (VUID-VkImageDrmFormatModifierExplicitCreateInfoEXT-size-02267..02269),
    // `size`, `array_pitch`, and `depth_pitch` MUST be 0 for single-layer 2D modifier imports.
    let subresource_layout = [vk::SubresourceLayout {
        offset: plane.offset,
        size: 0,
        row_pitch: plane.pitch,
        array_pitch: 0,
        depth_pitch: 0,
    }];
    let mut modifier_info = match plane.tiling {
        DmaBufTiling::DrmModifier(modifier) => {
            if modifier == DRM_FORMAT_MOD_INVALID {
                return Err(DmaBufImportError::UnsupportedLayout(
                    "DRM_FORMAT_MOD_INVALID cannot be imported".into(),
                ));
            }
            if plane.pitch == 0 {
                return Err(DmaBufImportError::UnsupportedLayout(format!(
                    "{label}: DRM modifier plane requires non-zero row pitch"
                )));
            }
            Some(
                vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
                    .drm_format_modifier(modifier)
                    .plane_layouts(&subresource_layout),
            )
        }
        DmaBufTiling::Optimal | DmaBufTiling::Linear => None,
    };

    let (tiling, bind_offset) = match plane.tiling {
        DmaBufTiling::Optimal => (vk::ImageTiling::OPTIMAL, plane.offset),
        DmaBufTiling::Linear => (vk::ImageTiling::LINEAR, plane.offset),
        // Offset is encoded in VkSubresourceLayout.offset; bind at memoryOffset = 0.
        DmaBufTiling::DrmModifier(_) => (vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT, 0),
    };

    // Per VUID-VkImageCreateInfo-pNext-01443, external memory images must specify
    // initialLayout = UNDEFINED; ownership + GENERAL -> TRANSFER_SRC_OPTIMAL
    // transition happens in the acquire barrier before vkCmdCopyImage.
    let mut image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk_format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(tiling)
        .usage(vk::ImageUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut external_info);
    if let Some(mod_info) = modifier_info.as_mut() {
        image_info = image_info.push_next(mod_info);
    }

    let vk_image = unsafe { raw_device.create_image(&image_info, None) }
        .map_err(|e| DmaBufImportError::Vulkan(format!("{label}: vkCreateImage: {e:?}")))?;
    let pending = RawDmaBufPlane {
        device: device.clone(),
        image: vk_image,
        memory: vk::DeviceMemory::null(),
    };

    let (bind_offset, linear_subresource_size) = if matches!(plane.tiling, DmaBufTiling::Linear) {
        let layout = unsafe {
            raw_device.get_image_subresource_layout(
                vk_image,
                vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    array_layer: 0,
                },
            )
        };
        if plane.pitch != 0 && plane.pitch != layout.row_pitch {
            return Err(DmaBufImportError::UnsupportedLayout(format!(
                "{label}: linear pitch {} does not match Vulkan row_pitch {}",
                plane.pitch, layout.row_pitch
            )));
        }
        // Vulkan addresses linear pixels at `bind_offset + layout.offset`.
        let adjusted_bind_offset = plane.offset.checked_sub(layout.offset).ok_or_else(|| {
            DmaBufImportError::UnsupportedLayout(format!(
                "{label}: linear plane offset {} smaller than Vulkan subresource offset {}",
                plane.offset, layout.offset
            ))
        })?;
        let end_from_bind = layout.offset.checked_add(layout.size).ok_or_else(|| {
            DmaBufImportError::UnsupportedLayout(format!("{label}: linear subresource overflow"))
        })?;
        (adjusted_bind_offset, Some(end_from_bind))
    } else {
        (bind_offset, None)
    };

    let (mem_reqs, requires_dedicated_allocation, prefers_dedicated_allocation) =
        unsafe { query_image_memory_requirements(raw_device, vk_image) };
    validate_bind_offset_alignment(bind_offset, mem_reqs.alignment, label)?;

    Ok(ValidatedPlaneImage {
        pending,
        bind_offset,
        linear_subresource_size,
        mem_reqs,
        requires_dedicated_allocation,
        prefers_dedicated_allocation,
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn prepare_plane(
    device: &wgpu::Device,
    instance: &ash::Instance,
    raw_device: &ash::Device,
    physical_device: vk::PhysicalDevice,
    plane: &DmaBufPlane,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    external_dedicated_only: bool,
    label: &'static str,
) -> Result<(RawDmaBufPlane, (u64, u64)), DmaBufImportError> {
    let validated = unsafe {
        create_and_validate_plane_image(device, raw_device, plane, width, height, format, label)
    }?;
    let bind_offset = validated.bind_offset;
    let (bound, mem_size) = unsafe {
        import_dmabuf_memory_and_bind(
            instance,
            raw_device,
            physical_device,
            validated.pending,
            plane.fd,
            plane.object_size,
            bind_offset,
            validated.linear_subresource_size,
            validated.mem_reqs,
            validated.requires_dedicated_allocation,
            validated.prefers_dedicated_allocation,
            external_dedicated_only,
            matches!(plane.tiling, DmaBufTiling::Optimal),
            false,
            label,
        )
    }?;
    Ok((bound, (bind_offset, mem_size)))
}

/// Allocate a standard wgpu-owned destination texture whose pixels will be
/// populated by raw `vkCmdCopyImage`.
///
/// Created via [`wgpu::Device::create_texture`] with `TEXTURE_BINDING`,
/// `COPY_DST`, and `COPY_SRC`; [`copy_dmabuf_to_textures`] runs a 1x1 tracked
/// `copy_buffer_to_texture` before the first raw copy so wgpu's
/// `TextureInitTracker` initializes the texture before `vkCmdCopyImage`
/// overwrites every pixel.
fn allocate_destination_texture(
    gpu: &GpuContext,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    label: &'static str,
) -> Result<wgpu::Texture, DmaBufImportError> {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    Ok(gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    }))
}

/// Keeps the producer [`DmaBufFrame`] lease and any one-shot raw Vulkan DMA-BUF
/// planes alive until the submitted GPU copy finishes, including if `submit()`
/// unwinds after handing commands to Vulkan.
struct SubmitRetirementGuard {
    queue: wgpu::Queue,
    payload: Option<(DmaBufFrame, Option<RawDmaBufSource>)>,
    submitted: bool,
}

impl SubmitRetirementGuard {
    fn new(queue: wgpu::Queue, frame: DmaBufFrame, raw: Option<RawDmaBufSource>) -> Self {
        Self {
            queue,
            payload: Some((frame, raw)),
            submitted: false,
        }
    }

    fn mark_submitted(&mut self) {
        self.submitted = true;
    }

    fn retire(mut self) {
        if let Some(payload) = self.payload.take() {
            self.queue.on_submitted_work_done(move || drop(payload));
        }
    }
}

impl Drop for SubmitRetirementGuard {
    fn drop(&mut self) {
        if self.submitted
            && let Some(payload) = self.payload.take()
        {
            let queue = self.queue.clone();
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                queue.on_submitted_work_done(move || drop(payload));
            }));
        }
    }
}

/// Synchronize and copy raw DMA-BUF Y/UV planes into wgpu-owned destination
/// textures in one `wgpu::Queue::submit([pre_transit, raw_copy, post_transit])`.
#[allow(clippy::too_many_arguments)]
fn copy_dmabuf_to_textures(
    gpu: &GpuContext,
    queue_family: u32,
    src: RawSourceImages,
    dst: &DmaBufTextures,
    width: u32,
    height: u32,
    initialize_dst: bool,
    frame_lease: DmaBufFrame,
    retire_on_done: Option<RawDmaBufSource>,
) -> Result<wgpu::SubmissionIndex, DmaBufImportError> {
    if gpu.is_device_lost() {
        return Err(DmaBufImportError::Vulkan(
            "GPU device lost before DMA-BUF copy".into(),
        ));
    }

    let mut retirement = SubmitRetirementGuard::new(gpu.queue.clone(), frame_lease, retire_on_done);
    let scopes = WgpuErrorScopes::push(&gpu.device);

    // 1. On freshly allocated destination textures, run a 1x1 tracked
    // `copy_buffer_to_texture` from a tiny 4-byte zero buffer so wgpu's
    // `TextureInitTracker` initializes both planes using its own internal
    // `zero_buffer` BEFORE `raw_copy` overwrites every pixel via
    // `vkCmdCopyImage`. Works identically for 8-bit NV12 (`R8Unorm`/`Rg8Unorm`)
    // and 10-bit P010 (`R16Unorm`/`Rg16Unorm`) without `RENDER_ATTACHMENT` or
    // `CLEAR_TEXTURE` and with negligible allocation (4 bytes).
    // Then transition both destination textures to TRANSFER_DST_OPTIMAL.
    let mut pre_transit = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dmabuf_pre_copy_transit"),
        });
    if initialize_dst {
        let tiny_zero = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dmabuf_init_dst_seed"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let one_pixel = wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        };
        for texture in [&dst.y_texture, &dst.uv_texture] {
            pre_transit.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &tiny_zero,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: None,
                        rows_per_image: None,
                    },
                },
                texture.as_image_copy(),
                one_pixel,
            );
        }
    }
    pre_transit.transition_resources(
        std::iter::empty(),
        [&dst.y_texture, &dst.uv_texture]
            .into_iter()
            .map(|texture| wgpu::TextureTransition {
                texture,
                selector: None,
                state: wgpu::TextureUses::COPY_DST,
            }),
    );

    // 2. Acquire raw DMA-BUF image(s) from VK_QUEUE_FAMILY_FOREIGN_EXT, copy full
    // planes on GPU into destination textures, and release back to foreign queue.
    let mut raw_copy = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dmabuf_raw_copy"),
        });
    let color_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let subresource_layers = |aspect_mask| vk::ImageSubresourceLayers {
        aspect_mask,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    };
    let color_layers = subresource_layers(vk::ImageAspectFlags::COLOR);
    let make_acquire = |image| {
        vk::ImageMemoryBarrier::default()
            // Per Vulkan spec, srcAccessMask MUST be empty on queue-family acquire barriers.
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
            .dst_queue_family_index(queue_family)
            .image(image)
            .subresource_range(color_range)
    };
    let make_release = |image| {
        vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            // Per Vulkan spec, dstAccessMask MUST be empty on queue-family release barriers.
            .dst_access_mask(vk::AccessFlags::empty())
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(queue_family)
            .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
            .image(image)
            .subresource_range(color_range)
    };
    let (
        src_y,
        src_uv,
        y_src_aspect,
        uv_src_aspect,
        acquire_barriers,
        release_barriers,
        barrier_count,
    ) = match src {
        RawSourceImages::Separate { y, uv } => (
            y,
            uv,
            vk::ImageAspectFlags::COLOR,
            vk::ImageAspectFlags::COLOR,
            [make_acquire(y), make_acquire(uv)],
            [make_release(y), make_release(uv)],
            2,
        ),
        RawSourceImages::MultiPlanar(image) => (
            image,
            image,
            vk::ImageAspectFlags::PLANE_0,
            vk::ImageAspectFlags::PLANE_1,
            [make_acquire(image), vk::ImageMemoryBarrier::default()],
            [make_release(image), vk::ImageMemoryBarrier::default()],
            1,
        ),
    };
    let y_region = vk::ImageCopy {
        src_subresource: subresource_layers(y_src_aspect),
        src_offset: vk::Offset3D::default(),
        dst_subresource: color_layers,
        dst_offset: vk::Offset3D::default(),
        extent: vk::Extent3D {
            width,
            height,
            depth: 1,
        },
    };
    let uv_region = vk::ImageCopy {
        src_subresource: subresource_layers(uv_src_aspect),
        src_offset: vk::Offset3D::default(),
        dst_subresource: color_layers,
        dst_offset: vk::Offset3D::default(),
        extent: vk::Extent3D {
            width: width / 2,
            height: height / 2,
            depth: 1,
        },
    };

    // Hold each destination texture's HAL destruction guard sequentially across
    // its corresponding `cmd_copy_image` call (never holding two `as_hal`
    // snatch-lock guards simultaneously) so concurrent `destroy()` on a cloned
    // cached texture cannot invalidate the raw VkImage while recording.
    let recorded = {
        let hal_device =
            unsafe { gpu.device.as_hal::<Vulkan>() }.ok_or(DmaBufImportError::NotVulkan)?;
        let raw_device = hal_device.raw_device();
        unsafe {
            raw_copy.as_hal_mut::<Vulkan, _, _>(|hal_enc| {
                let Some(hal_enc) = hal_enc else {
                    return false;
                };
                let cmd = hal_enc.raw_handle();
                raw_device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &acquire_barriers[..barrier_count],
                );
                {
                    let Some(dst_y_guard) = dst.y_texture.as_hal::<Vulkan>() else {
                        return false;
                    };
                    raw_device.cmd_copy_image(
                        cmd,
                        src_y,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst_y_guard.raw_handle(),
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[y_region],
                    );
                }
                {
                    let Some(dst_uv_guard) = dst.uv_texture.as_hal::<Vulkan>() else {
                        return false;
                    };
                    raw_device.cmd_copy_image(
                        cmd,
                        src_uv,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst_uv_guard.raw_handle(),
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[uv_region],
                    );
                }
                raw_device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &release_barriers[..barrier_count],
                );
                true
            })
        }
    };
    if !recorded {
        return Err(DmaBufImportError::NotVulkan);
    }

    // 3. Transition destination textures TRANSFER_DST_OPTIMAL ->
    // SHADER_READ_ONLY_OPTIMAL so wgpu's tracker is in RESOURCE state.
    let mut post_transit = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dmabuf_post_copy_transit"),
        });
    post_transit.transition_resources(
        std::iter::empty(),
        [&dst.y_texture, &dst.uv_texture]
            .into_iter()
            .map(|texture| wgpu::TextureTransition {
                texture,
                selector: None,
                state: wgpu::TextureUses::RESOURCE,
            }),
    );

    let cmds = [
        pre_transit.finish(),
        raw_copy.finish(),
        post_transit.finish(),
    ];
    retirement.mark_submitted();
    let submission = gpu.queue.submit(cmds);
    retirement.retire();
    scopes.check()?;
    if gpu.is_device_lost() {
        return Err(DmaBufImportError::Vulkan(
            "GPU device lost during DMA-BUF copy submission".into(),
        ));
    }
    Ok(submission)
}

#[cfg(test)]
mod tests {
    use super::super::DmaBufOrigin;
    use super::*;
    use std::os::fd::AsRawFd;

    fn sample_info(
        y_fd: i32,
        uv_fd: i32,
        width: u32,
        height: u32,
        tiling: DmaBufTiling,
    ) -> DmaBufFrameInfo {
        DmaBufFrameInfo {
            width,
            height,
            sample_format: YuvSampleFormat::Unorm8,
            y: DmaBufPlane {
                fd: y_fd,
                offset: 0,
                pitch: u64::from(width),
                object_size: u64::from(width) * u64::from(height) * 3 / 2,
                tiling,
            },
            uv: DmaBufPlane {
                fd: uv_fd,
                offset: u64::from(width) * u64::from(height),
                pitch: u64::from(width),
                object_size: u64::from(width) * u64::from(height) * 3 / 2,
                tiling,
            },
            origin: DmaBufOrigin::Vaapi,
        }
    }

    #[test]
    #[ignore = "requires a GPU backend"]
    fn rejected_import_releases_duplicated_descriptor() {
        let Some(gpu) = crate::gpu::test_support::gpu_or_skip() else {
            return;
        };
        if !gpu.is_vulkan() {
            return;
        }
        let producer_gpu = GpuContext::new_blocking()
            .expect("producer GpuContext::new_blocking() failed unexpectedly");
        let Some(y_plane) =
            export_dmabuf_plane(&producer_gpu, 64, 32, wgpu::TextureFormat::R8Unorm, 1, 0x11)
                .expect("Y DMA-BUF export should not fail unexpectedly")
        else {
            return;
        };
        let y_fd = y_plane.fd.as_raw_fd();
        let fd_count_for_inode = || -> usize {
            let target = stat_fd(y_fd).unwrap();
            std::fs::read_dir("/proc/self/fd")
                .unwrap()
                .flatten()
                .filter_map(|entry| entry.file_name().to_str()?.parse::<i32>().ok())
                .filter(|&fd| stat_fd(fd).ok() == Some(target))
                .count()
        };
        let baseline_fds = fd_count_for_inode();

        // Force a deterministic post-`dup()` / post-`vkGetMemoryFdPropertiesKHR`
        // failure (undersized `object_size = 1`) using a genuine DMA-BUF fd so
        // Vulkan VUID-00673 is never violated.
        let mut undersized = DmaBufFrameInfo {
            width: 64,
            height: 32,
            sample_format: YuvSampleFormat::Unorm8,
            y: DmaBufPlane {
                fd: y_fd,
                offset: y_plane.offset,
                pitch: y_plane.pitch,
                object_size: 1,
                tiling: y_plane.tiling,
            },
            uv: DmaBufPlane {
                fd: y_fd,
                offset: y_plane.offset,
                pitch: y_plane.pitch,
                object_size: 1,
                tiling: y_plane.tiling,
            },
            origin: DmaBufOrigin::Vaapi,
        };
        let invalid_mod = sample_info(
            y_fd,
            y_fd,
            64,
            32,
            DmaBufTiling::DrmModifier(DRM_FORMAT_MOD_INVALID),
        );
        // SAFETY: `y_plane` stays alive across the loop; no GPU reads are submitted.
        let invalid_frame = unsafe { DmaBufFrame::new(invalid_mod, ()) };
        let undersized_frame = unsafe { DmaBufFrame::new(undersized, ()) };
        for _ in 0..8 {
            assert!(import_dmabuf(&gpu, &invalid_frame).is_err());
            assert!(import_dmabuf(&gpu, &undersized_frame).is_err());
        }
        undersized.y.object_size = 0;
        let _ = undersized;
        assert_eq!(fd_count_for_inode(), baseline_fds);
        drop(y_plane);
    }

    #[test]
    fn dmabuf_cache_identity_detects_fd_reuse_and_layout_changes() {
        let first = tempfile::tempfile().unwrap();
        let second = tempfile::tempfile().unwrap();
        let replaced = first.try_clone().unwrap();
        let original = ImportIdentity::read(&sample_info(
            replaced.as_raw_fd(),
            replaced.as_raw_fd(),
            64,
            32,
            DmaBufTiling::Optimal,
        ))
        .unwrap();
        assert_eq!(
            original,
            ImportIdentity::read(&sample_info(
                first.as_raw_fd(),
                first.as_raw_fd(),
                64,
                32,
                DmaBufTiling::Optimal,
            ))
            .unwrap()
        );
        // Replace only our own live descriptor. The File still owns it.
        assert_eq!(
            unsafe { libc::dup2(second.as_raw_fd(), replaced.as_raw_fd()) },
            replaced.as_raw_fd()
        );
        assert_ne!(
            original,
            ImportIdentity::read(&sample_info(
                replaced.as_raw_fd(),
                replaced.as_raw_fd(),
                64,
                32,
                DmaBufTiling::Optimal,
            ))
            .unwrap()
        );
        assert_ne!(
            original,
            ImportIdentity::read(&sample_info(
                first.as_raw_fd(),
                first.as_raw_fd(),
                128,
                32,
                DmaBufTiling::Optimal,
            ))
            .unwrap()
        );
        assert_ne!(
            original,
            ImportIdentity::read(&sample_info(
                first.as_raw_fd(),
                first.as_raw_fd(),
                64,
                32,
                DmaBufTiling::DrmModifier(0),
            ))
            .unwrap()
        );
        assert!(ImportIdentity::read(&sample_info(-1, -1, 64, 32, DmaBufTiling::Optimal)).is_err());
    }

    #[test]
    fn shared_bo_and_range_overlap_helpers() {
        let first = tempfile::tempfile().unwrap();
        let dup_first = first.try_clone().unwrap();
        let second = tempfile::tempfile().unwrap();

        assert!(same_dmabuf_bo(first.as_raw_fd(), first.as_raw_fd()).unwrap());
        assert!(same_dmabuf_bo(first.as_raw_fd(), dup_first.as_raw_fd()).unwrap());
        assert!(!same_dmabuf_bo(first.as_raw_fd(), second.as_raw_fd()).unwrap());

        assert!(ranges_overlap(0, 65536, 0, 131072));
        assert!(ranges_overlap(0, 65536, 32768, 65536));
        assert!(!ranges_overlap(0, 65536, 65536, 32768));
        assert!(!ranges_overlap(65536, 32768, 0, 65536));
    }

    struct ExportedPlane {
        backing: RawDmaBufPlane,
        fd: OwnedFd,
        offset: u64,
        pitch: u64,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        bpp: u32,
        tiling: DmaBufTiling,
        expected: Vec<u8>,
    }

    fn build_pattern(width: u32, height: u32, bpp: u32, seed: u8) -> Vec<u8> {
        let row_bytes = (width * bpp) as usize;
        let mut expected = vec![0u8; row_bytes * height as usize];
        for y in 0..height as usize {
            for x in 0..row_bytes {
                expected[y * row_bytes + x] = seed
                    .wrapping_add((y as u8).wrapping_mul(17))
                    .wrapping_add((x as u8).wrapping_mul(7));
            }
        }
        expected
    }

    fn upload_to_exported_image(
        producer_gpu: &GpuContext,
        image: vk::Image,
        initial: bool,
        copies: &[(&wgpu::Texture, vk::ImageAspectFlags, u32, u32)],
    ) {
        let queue_family = unsafe { producer_gpu.device.as_hal::<Vulkan>() }
            .unwrap()
            .queue_family_index();

        let mut pre_transit =
            producer_gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dmabuf_test_producer_pre_transit"),
                });
        pre_transit.transition_resources(
            std::iter::empty(),
            copies
                .iter()
                .map(|&(texture, _, _, _)| wgpu::TextureTransition {
                    texture,
                    selector: None,
                    state: wgpu::TextureUses::COPY_SRC,
                }),
        );

        let mut encoder =
            producer_gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dmabuf_test_producer_upload"),
                });
        let color_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let layers = |aspect_mask| vk::ImageSubresourceLayers {
            aspect_mask,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let (acquire_old_layout, acquire_src_qf, acquire_dst_qf) = if initial {
            (
                vk::ImageLayout::UNDEFINED,
                vk::QUEUE_FAMILY_IGNORED,
                vk::QUEUE_FAMILY_IGNORED,
            )
        } else {
            (
                vk::ImageLayout::GENERAL,
                vk::QUEUE_FAMILY_FOREIGN_EXT,
                queue_family,
            )
        };
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(acquire_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(acquire_src_qf)
            .dst_queue_family_index(acquire_dst_qf)
            .image(image)
            .subresource_range(color_range);
        let to_foreign = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::empty())
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(queue_family)
            .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
            .image(image)
            .subresource_range(color_range);
        {
            let hal_device = unsafe { producer_gpu.device.as_hal::<Vulkan>() }.unwrap();
            let raw_device = hal_device.raw_device();
            unsafe {
                encoder.as_hal_mut::<Vulkan, _, _>(|hal_enc| {
                    let cmd = hal_enc.unwrap().raw_handle();
                    raw_device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_dst],
                    );
                    for &(staging, dst_aspect, width, height) in copies {
                        let region = vk::ImageCopy {
                            src_subresource: layers(vk::ImageAspectFlags::COLOR),
                            src_offset: vk::Offset3D::default(),
                            dst_subresource: layers(dst_aspect),
                            dst_offset: vk::Offset3D::default(),
                            extent: vk::Extent3D {
                                width,
                                height,
                                depth: 1,
                            },
                        };
                        let staging_vk = staging.as_hal::<Vulkan>().unwrap().raw_handle();
                        raw_device.cmd_copy_image(
                            cmd,
                            staging_vk,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[region],
                        );
                    }
                    raw_device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_foreign],
                    );
                });
            }
        }
        let sub = producer_gpu
            .queue
            .submit([pre_transit.finish(), encoder.finish()]);
        producer_gpu
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: None,
            })
            .unwrap();
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_to_exported_plane(
        producer_gpu: &GpuContext,
        image: vk::Image,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        bpp: u32,
        initial: bool,
        seed: u8,
    ) -> Vec<u8> {
        let expected = build_pattern(width, height, bpp, seed);
        let staging_tex =
            create_staging_with_data(producer_gpu, width, height, format, bpp, &expected);
        upload_to_exported_image(
            producer_gpu,
            image,
            initial,
            &[(&staging_tex, vk::ImageAspectFlags::COLOR, width, height)],
        );
        expected
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn create_exported_dmabuf_image(
        producer_gpu: &GpuContext,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        raw_device: &ash::Device,
        vk_format: vk::Format,
        width: u32,
        height: u32,
        vk_tiling: vk::ImageTiling,
        modifier: Option<u64>,
        ext_features: vk::ExternalMemoryFeatureFlags,
    ) -> Result<(RawDmaBufPlane, OwnedFd), String> {
        let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mod_slice = [modifier.unwrap_or(0)];
        let mut mod_list_info =
            vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&mod_slice);
        let mut img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk_tiling)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_img_info);
        if modifier.is_some() {
            img_info = img_info.push_next(&mut mod_list_info);
        }
        let image = unsafe { raw_device.create_image(&img_info, None) }
            .map_err(|e| format!("vkCreateImage failed: {e:?}"))?;
        let mut backing = RawDmaBufPlane {
            device: producer_gpu.device.clone(),
            image,
            memory: vk::DeviceMemory::null(),
        };
        let (memory, fd) = unsafe {
            bind_and_export_dmabuf_memory(instance, physical, raw_device, image, ext_features)
        }?;
        backing.memory = memory;
        Ok((backing, fd))
    }

    fn export_dmabuf_plane(
        producer_gpu: &GpuContext,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        bpp: u32,
        seed: u8,
    ) -> Result<Option<ExportedPlane>, String> {
        const DRM_FORMAT_MOD_LINEAR: u64 = 0;
        let vk_format = wgpu_format_to_vk(format);

        let (backing, fd, offset, pitch, tiling) = unsafe {
            let Some(hal_device) = producer_gpu.device.as_hal::<Vulkan>() else {
                return Ok(None);
            };
            let exts = hal_device.enabled_device_extensions();
            if !exts.contains(&ash::khr::external_memory_fd::NAME)
                || !exts.contains(&ash::ext::external_memory_dma_buf::NAME)
                || !exts.contains(&ash::ext::queue_family_foreign::NAME)
            {
                return Ok(None);
            }
            let instance = hal_device.shared_instance().raw_instance();
            let physical = hal_device.raw_physical_device();
            let raw_device = hal_device.raw_device();

            let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
            let use_drm_modifier = if supports_drm_modifier_import(producer_gpu) {
                match validate_drm_modifier(
                    instance,
                    physical,
                    vk_format,
                    DRM_FORMAT_MOD_LINEAR,
                    1,
                    width,
                    height,
                ) {
                    Ok(_) => true,
                    Err(
                        DmaBufImportError::UnsupportedLayout(_)
                        | DmaBufImportError::MissingExtension(_)
                        | DmaBufImportError::NotVulkan,
                    ) => false,
                    Err(err) => {
                        return Err(format!("validate_drm_modifier failed unexpectedly: {err}"));
                    }
                }
            } else {
                false
            };

            let (vk_tiling, tiling, modifier) = if use_drm_modifier {
                (
                    vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
                    DmaBufTiling::DrmModifier(DRM_FORMAT_MOD_LINEAR),
                    Some(DRM_FORMAT_MOD_LINEAR),
                )
            } else {
                (vk::ImageTiling::LINEAR, DmaBufTiling::Linear, None)
            };

            let Some((ext_mem, _)) = query_dmabuf_image_format_props(
                instance, physical, vk_format, vk_tiling, usage, modifier,
            )
            .map_err(|err| format!("{err}"))?
            else {
                return Ok(None);
            };
            let ext_features = ext_mem.external_memory_features;
            if !ext_features.contains(
                vk::ExternalMemoryFeatureFlags::EXPORTABLE
                    | vk::ExternalMemoryFeatureFlags::IMPORTABLE,
            ) {
                return Ok(None);
            }

            let (backing, fd) = create_exported_dmabuf_image(
                producer_gpu,
                instance,
                physical,
                raw_device,
                vk_format,
                width,
                height,
                vk_tiling,
                modifier,
                ext_features,
            )?;
            let aspect = if use_drm_modifier {
                vk::ImageAspectFlags::MEMORY_PLANE_0_EXT
            } else {
                vk::ImageAspectFlags::COLOR
            };
            let layout = raw_device.get_image_subresource_layout(
                backing.image,
                vk::ImageSubresource {
                    aspect_mask: aspect,
                    mip_level: 0,
                    array_layer: 0,
                },
            );
            (backing, fd, layout.offset, layout.row_pitch, tiling)
        };

        let expected = upload_to_exported_plane(
            producer_gpu,
            backing.image,
            width,
            height,
            format,
            bpp,
            true,
            seed,
        );

        Ok(Some(ExportedPlane {
            backing,
            fd,
            offset,
            pitch,
            width,
            height,
            format,
            bpp,
            tiling,
            expected,
        }))
    }

    fn rewrite_exported_plane(producer_gpu: &GpuContext, plane: &mut ExportedPlane, new_seed: u8) {
        plane.expected = upload_to_exported_plane(
            producer_gpu,
            plane.backing.image,
            plane.width,
            plane.height,
            plane.format,
            plane.bpp,
            false,
            new_seed,
        );
    }

    fn readback_texture(gpu: &GpuContext, texture: &wgpu::Texture, bpp: u32) -> Vec<u8> {
        let width = texture.width();
        let height = texture.height();
        let row_bytes = width * bpp;
        let padded_row = row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dmabuf_readback"),
            size: u64::from(padded_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dmabuf_readback"),
            });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let sub = gpu.queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: None,
            })
            .unwrap();
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range();
        let mut out = Vec::with_capacity((row_bytes * height) as usize);
        for y in 0..height as usize {
            let start = y * padded_row as usize;
            out.extend_from_slice(&mapped[start..start + row_bytes as usize]);
        }
        drop(mapped);
        staging.unmap();
        out
    }

    #[test]
    #[ignore = "requires a GPU backend"]
    fn imported_dmabuf_preserves_pixels_and_synchronizes_concurrent_queue_submits() {
        use std::sync::atomic::{AtomicBool, Ordering};

        crate::vulkan::tests::capture_validation_errors();
        let validation_before = crate::vulkan::tests::validation_error_count();

        let Some(gpu) = crate::gpu::test_support::gpu_or_skip() else {
            return;
        };
        if !gpu.is_vulkan() {
            return;
        }
        let producer_gpu = GpuContext::new_blocking()
            .expect("producer GpuContext::new_blocking() failed unexpectedly");
        let (width, height) = (128, 64);
        let Some(mut y_plane) = export_dmabuf_plane(
            &producer_gpu,
            width,
            height,
            wgpu::TextureFormat::R8Unorm,
            1,
            0x21,
        )
        .expect("Y plane DMA-BUF export failed unexpectedly") else {
            eprintln!(
                "skipping DMA-BUF roundtrip on {}: Y plane export unavailable",
                gpu.adapter_info.name
            );
            return;
        };
        let Some(mut uv_plane) = export_dmabuf_plane(
            &producer_gpu,
            width / 2,
            height / 2,
            wgpu::TextureFormat::Rg8Unorm,
            2,
            0x93,
        )
        .expect("UV plane DMA-BUF export failed unexpectedly") else {
            eprintln!(
                "skipping DMA-BUF roundtrip on {}: UV plane export unavailable",
                gpu.adapter_info.name
            );
            return;
        };
        let info = DmaBufFrameInfo {
            width,
            height,
            sample_format: YuvSampleFormat::Unorm8,
            y: DmaBufPlane {
                fd: y_plane.fd.as_raw_fd(),
                offset: y_plane.offset,
                pitch: y_plane.pitch,
                object_size: 0,
                tiling: y_plane.tiling,
            },
            uv: DmaBufPlane {
                fd: uv_plane.fd.as_raw_fd(),
                offset: uv_plane.offset,
                pitch: uv_plane.pitch,
                object_size: 0,
                tiling: uv_plane.tiling,
            },
            origin: DmaBufOrigin::Vaapi,
        };
        // SAFETY: `y_plane` and `uv_plane` stay alive until after `gpu.device.poll(wait_indefinitely)` below.
        let frame = unsafe { DmaBufFrame::new(info, ()) };

        // Only skip on established backend/capability limits; Vulkan runtime
        // errors must fail the test loudly.
        match probe_dmabuf_import(&gpu, &frame) {
            Ok(()) => {}
            Err(
                err @ (DmaBufImportError::NotVulkan
                | DmaBufImportError::MissingExtension(_)
                | DmaBufImportError::UnsupportedLayout(_)),
            ) => {
                eprintln!(
                    "skipping linear DMA-BUF roundtrip on {}: {err}",
                    gpu.adapter_info.name
                );
                return;
            }
            Err(err) => panic!("probe_dmabuf_import failed unexpectedly: {err}"),
        }

        // Stress concurrent wgpu::Queue::submit against import_dmabuf to catch
        // Vulkan external VkQueue synchronization races under validation layers.
        struct StopGuard {
            stop: std::sync::Arc<AtomicBool>,
            handle: Option<std::thread::JoinHandle<()>>,
        }
        impl StopGuard {
            fn join(mut self) {
                self.stop.store(true, Ordering::Relaxed);
                if let Some(handle) = self.handle.take() {
                    handle.join().expect("background submit worker panicked");
                }
            }
        }
        impl Drop for StopGuard {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Relaxed);
                if let Some(handle) = self.handle.take() {
                    let _ = handle.join();
                }
            }
        }
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let stop_bg = std::sync::Arc::clone(&stop);
        let bg_device = gpu.device.clone();
        let bg_queue = gpu.queue.clone();
        let bg = StopGuard {
            stop,
            handle: Some(std::thread::spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    let enc = bg_device.create_command_encoder(&Default::default());
                    bg_queue.submit([enc.finish()]);
                }
            })),
        };

        for _ in 0..8 {
            let textures = import_dmabuf(&gpu, &frame).expect("import_dmabuf should succeed");
            assert_eq!(
                readback_texture(&gpu, &textures.y_texture, 1),
                y_plane.expected
            );
            assert_eq!(
                readback_texture(&gpu, &textures.uv_texture, 2),
                uv_plane.expected
            );
        }

        // Verify DmaBufTextureCache on both cache miss and cache hit with fresh
        // producer writes between iterations (ring-buffer NVMM reuse pattern).
        let mut cache = DmaBufTextureCache::new();
        cache
            .ensure_imported(&gpu, &frame)
            .expect("cache miss import should succeed");
        {
            let cached = cache.get(&info);
            assert_eq!(
                readback_texture(&gpu, &cached.y_texture, 1),
                y_plane.expected
            );
            assert_eq!(
                readback_texture(&gpu, &cached.uv_texture, 2),
                uv_plane.expected
            );
        }

        rewrite_exported_plane(&producer_gpu, &mut y_plane, 0x57);
        rewrite_exported_plane(&producer_gpu, &mut uv_plane, 0xC4);
        cache
            .ensure_imported(&gpu, &frame)
            .expect("cache hit re-copy should succeed");
        {
            let cached = cache.get(&info);
            assert_eq!(
                readback_texture(&gpu, &cached.y_texture, 1),
                y_plane.expected
            );
            assert_eq!(
                readback_texture(&gpu, &cached.uv_texture, 2),
                uv_plane.expected
            );
        }
        drop(cache);

        // Also verify 10-bit P010 (`R16Unorm` + `Rg16Unorm`) roundtrip whenever
        // the adapter exposes `TEXTURE_FORMAT_16BIT_NORM` and exports P010 planes.
        if gpu
            .device
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
            && let Some(p010_y) = export_dmabuf_plane(
                &producer_gpu,
                width,
                height,
                wgpu::TextureFormat::R16Unorm,
                2,
                0x3A,
            )
            .expect("P010 Y DMA-BUF export failed unexpectedly")
            && let Some(p010_uv) = export_dmabuf_plane(
                &producer_gpu,
                width / 2,
                height / 2,
                wgpu::TextureFormat::Rg16Unorm,
                4,
                0xB5,
            )
            .expect("P010 UV DMA-BUF export failed unexpectedly")
        {
            let p010_info = DmaBufFrameInfo {
                width,
                height,
                sample_format: YuvSampleFormat::P010,
                y: DmaBufPlane {
                    fd: p010_y.fd.as_raw_fd(),
                    offset: p010_y.offset,
                    pitch: p010_y.pitch,
                    object_size: 0,
                    tiling: p010_y.tiling,
                },
                uv: DmaBufPlane {
                    fd: p010_uv.fd.as_raw_fd(),
                    offset: p010_uv.offset,
                    pitch: p010_uv.pitch,
                    object_size: 0,
                    tiling: p010_uv.tiling,
                },
                origin: DmaBufOrigin::Vaapi,
            };
            // SAFETY: `p010_y` and `p010_uv` stay alive past `poll(wait_indefinitely)` below.
            let p010_frame = unsafe { DmaBufFrame::new(p010_info, ()) };
            probe_dmabuf_import(&gpu, &p010_frame)
                .expect("P010 probe_dmabuf_import should succeed");
            let p010_textures =
                import_dmabuf(&gpu, &p010_frame).expect("P010 import_dmabuf should succeed");
            assert_eq!(
                readback_texture(&gpu, &p010_textures.y_texture, 2),
                p010_y.expected
            );
            assert_eq!(
                readback_texture(&gpu, &p010_textures.uv_texture, 4),
                p010_uv.expected
            );
        }

        bg.join();
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = producer_gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely());
        assert_eq!(
            crate::vulkan::tests::validation_error_count() - validation_before,
            0,
            "Vulkan validation layer reported errors during DMA-BUF import"
        );
    }

    fn create_staging_with_data(
        producer_gpu: &GpuContext,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        bpp: u32,
        data: &[u8],
    ) -> wgpu::Texture {
        let tex = producer_gpu
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("dmabuf_test_producer_staging"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
        producer_gpu.queue.write_texture(
            tex.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * bpp),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        tex
    }

    unsafe fn bind_and_export_dmabuf_memory(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        raw_device: &ash::Device,
        image: vk::Image,
        ext_features: vk::ExternalMemoryFeatureFlags,
    ) -> Result<(vk::DeviceMemory, OwnedFd), String> {
        let req_info = vk::ImageMemoryRequirementsInfo2::default().image(image);
        let mut dedicated_reqs = vk::MemoryDedicatedRequirements::default();
        let mut mem_reqs2 = vk::MemoryRequirements2::default().push_next(&mut dedicated_reqs);
        unsafe {
            raw_device.get_image_memory_requirements2(&req_info, &mut mem_reqs2);
        }
        let mem_reqs = mem_reqs2.memory_requirements;

        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let mem_type = (0..mem_props.memory_type_count)
            .find(|&i| {
                let props = mem_props.memory_types[i as usize].property_flags;
                (mem_reqs.memory_type_bits & (1 << i)) != 0
                    && props.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .or_else(|| {
                (0..mem_props.memory_type_count)
                    .find(|&i| (mem_reqs.memory_type_bits & (1 << i)) != 0)
            })
            .ok_or_else(|| "no compatible Vulkan memory type for exported plane".to_owned())?;

        let mut export_info = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let use_dedicated = dedicated_reqs.requires_dedicated_allocation == vk::TRUE
            || dedicated_reqs.prefers_dedicated_allocation == vk::TRUE
            || ext_features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(mem_type)
            .push_next(&mut export_info);
        if use_dedicated {
            alloc_info = alloc_info.push_next(&mut dedicated_info);
        }
        let memory = unsafe { raw_device.allocate_memory(&alloc_info, None) }
            .map_err(|e| format!("vkAllocateMemory failed: {e:?}"))?;
        if let Err(e) = unsafe { raw_device.bind_image_memory(image, memory, 0) } {
            unsafe { raw_device.free_memory(memory, None) };
            return Err(format!("vkBindImageMemory failed: {e:?}"));
        }
        let ext_fd = ash::khr::external_memory_fd::Device::new(instance, raw_device);
        let fd_raw = match unsafe {
            ext_fd.get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .memory(memory)
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT),
            )
        } {
            Ok(fd) => fd,
            Err(e) => {
                unsafe { raw_device.free_memory(memory, None) };
                return Err(format!("vkGetMemoryFdKHR failed: {e:?}"));
            }
        };
        Ok((memory, unsafe { OwnedFd::from_raw_fd(fd_raw) }))
    }

    /// Independently query Vulkan for non-modifier DMA-BUF import support for an NV12
    /// `(R8_UNORM, R8G8_UNORM)` pair without calling production validators.
    ///
    /// Checks physical-device extension advertisement and logical-device enablement before
    /// querying `DMA_BUF_EXT` or creating a probe image. Returns `Ok(None)` only when the
    /// adapter genuinely lacks required extensions or non-modifier DMA-BUF import support,
    /// `Ok(Some((y_row_pitch, y_layout_offset, y_alignment)))` when supported, and `Err` on
    /// unexpected Vulkan failures.
    fn probe_non_modifier_nv12_props(
        gpu: &GpuContext,
        width: u32,
        height: u32,
        vk_tiling: vk::ImageTiling,
    ) -> Result<Option<(u64, u64, u64)>, String> {
        unsafe {
            let Some(hal_device) = gpu.device.as_hal::<Vulkan>() else {
                return Ok(None);
            };
            let instance = hal_device.shared_instance().raw_instance();
            let physical = hal_device.raw_physical_device();
            let raw_device = hal_device.raw_device();

            let advertised = instance
                .enumerate_device_extension_properties(physical)
                .map_err(|err| format!("vkEnumerateDeviceExtensionProperties failed: {err:?}"))?;
            let has_advertised = |name: &std::ffi::CStr| {
                advertised
                    .iter()
                    .any(|ext| ext.extension_name_as_c_str().ok() == Some(name))
            };
            let required = [
                ash::khr::external_memory_fd::NAME,
                ash::ext::external_memory_dma_buf::NAME,
                ash::ext::queue_family_foreign::NAME,
            ];
            if !required.iter().all(|name| has_advertised(name)) {
                return Ok(None);
            }
            let enabled = hal_device.enabled_device_extensions();
            for name in required {
                if !enabled.contains(&name) {
                    return Err(format!(
                        "required DMA-BUF extension {:?} is advertised by adapter but not enabled on GpuContext",
                        name
                    ));
                }
            }
            for (vk_format, w, h) in [
                (vk::Format::R8_UNORM, width, height),
                (vk::Format::R8G8_UNORM, width / 2, height / 2),
            ] {
                let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
                let query = vk::PhysicalDeviceImageFormatInfo2::default()
                    .format(vk_format)
                    .ty(vk::ImageType::TYPE_2D)
                    .tiling(vk_tiling)
                    .usage(vk::ImageUsageFlags::TRANSFER_SRC)
                    .push_next(&mut ext_info);
                let mut ext_props = vk::ExternalImageFormatProperties::default();
                let mut img_props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
                match instance.get_physical_device_image_format_properties2(
                    physical,
                    &query,
                    &mut img_props,
                ) {
                    Ok(()) => {
                        let max_extent = img_props.image_format_properties.max_extent;
                        let ext_mem = ext_props.external_memory_properties;
                        let importable = ext_mem
                            .external_memory_features
                            .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
                            && ext_mem
                                .compatible_handle_types
                                .contains(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
                        if !importable || w > max_extent.width || h > max_extent.height {
                            return Ok(None);
                        }
                    }
                    Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => return Ok(None),
                    Err(err) => {
                        return Err(format!(
                            "vkGetPhysicalDeviceImageFormatProperties2({vk_format:?}, {vk_tiling:?}): {err:?}"
                        ));
                    }
                }
            }
            let mut ext = vk::ExternalMemoryImageCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let img_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8_UNORM)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk_tiling)
                .usage(vk::ImageUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut ext);
            let img = raw_device
                .create_image(&img_info, None)
                .map_err(|err| format!("vkCreateImage probe failed: {err:?}"))?;
            let alignment = raw_device.get_image_memory_requirements(img).alignment;
            let (row_pitch, layout_offset) = if vk_tiling == vk::ImageTiling::LINEAR {
                let layout = raw_device.get_image_subresource_layout(
                    img,
                    vk::ImageSubresource {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        array_layer: 0,
                    },
                );
                (layout.row_pitch, layout.offset)
            } else {
                (0, 0)
            };
            raw_device.destroy_image(img, None);
            Ok(Some((row_pitch, layout_offset, alignment)))
        }
    }

    struct ExportedMultiPlanarFrame {
        backing: RawDmaBufPlane,
        fd: OwnedFd,
        y_offset: u64,
        y_pitch: u64,
        uv_offset: u64,
        uv_pitch: u64,
        width: u32,
        height: u32,
        sample_format: YuvSampleFormat,
        modifier: u64,
        expected_y: Vec<u8>,
        expected_uv: Vec<u8>,
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_to_exported_multiplanar(
        producer_gpu: &GpuContext,
        image: vk::Image,
        width: u32,
        height: u32,
        sample_format: YuvSampleFormat,
        initial: bool,
        y_seed: u8,
        uv_seed: u8,
    ) -> (Vec<u8>, Vec<u8>) {
        let (y_fmt, y_bpp, uv_fmt, uv_bpp) = match sample_format {
            YuvSampleFormat::Unorm8 => (
                wgpu::TextureFormat::R8Unorm,
                1,
                wgpu::TextureFormat::Rg8Unorm,
                2,
            ),
            YuvSampleFormat::P010 => (
                wgpu::TextureFormat::R16Unorm,
                2,
                wgpu::TextureFormat::Rg16Unorm,
                4,
            ),
        };
        let expected_y = build_pattern(width, height, y_bpp, y_seed);
        let expected_uv = build_pattern(width / 2, height / 2, uv_bpp, uv_seed);
        let y_staging =
            create_staging_with_data(producer_gpu, width, height, y_fmt, y_bpp, &expected_y);
        let uv_staging = create_staging_with_data(
            producer_gpu,
            width / 2,
            height / 2,
            uv_fmt,
            uv_bpp,
            &expected_uv,
        );
        upload_to_exported_image(
            producer_gpu,
            image,
            initial,
            &[
                (&y_staging, vk::ImageAspectFlags::PLANE_0, width, height),
                (
                    &uv_staging,
                    vk::ImageAspectFlags::PLANE_1,
                    width / 2,
                    height / 2,
                ),
            ],
        );
        (expected_y, expected_uv)
    }

    fn export_multiplanar_dmabuf(
        producer_gpu: &GpuContext,
        width: u32,
        height: u32,
        sample_format: YuvSampleFormat,
        y_seed: u8,
        uv_seed: u8,
    ) -> Result<Option<ExportedMultiPlanarFrame>, String> {
        const DRM_FORMAT_MOD_LINEAR: u64 = 0;
        if !supports_drm_modifier_import(producer_gpu) {
            return Ok(None);
        }
        let vk_format = multiplanar_vk_format(sample_format);
        let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;

        let (backing, fd, y_layout, uv_layout, modifier) = unsafe {
            let Some(hal_device) = producer_gpu.device.as_hal::<Vulkan>() else {
                return Ok(None);
            };
            let instance = hal_device.shared_instance().raw_instance();
            let physical = hal_device.raw_physical_device();
            let raw_device = hal_device.raw_device();

            let modifiers = list_drm_format_modifiers(instance, physical, vk_format);
            let required_features =
                vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
            let mut candidates: Vec<u64> = modifiers
                .iter()
                .filter(|props| {
                    props.drm_format_modifier_plane_count == 2
                        && props
                            .drm_format_modifier_tiling_features
                            .contains(required_features)
                })
                .map(|props| props.drm_format_modifier)
                .collect();
            candidates.sort_by_key(|&m| u8::from(m != DRM_FORMAT_MOD_LINEAR));

            let mut selected = None;
            for candidate in candidates {
                let Some((ext_mem, _)) = query_dmabuf_image_format_props(
                    instance,
                    physical,
                    vk_format,
                    vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
                    usage,
                    Some(candidate),
                )
                .map_err(|err| format!("{err}"))?
                else {
                    continue;
                };
                if ext_mem.external_memory_features.contains(
                    vk::ExternalMemoryFeatureFlags::EXPORTABLE
                        | vk::ExternalMemoryFeatureFlags::IMPORTABLE,
                ) && ext_mem
                    .compatible_handle_types
                    .contains(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                {
                    selected = Some((candidate, ext_mem.external_memory_features));
                    break;
                }
            }
            let Some((modifier, ext_features)) = selected else {
                return Ok(None);
            };

            let (backing, fd) = create_exported_dmabuf_image(
                producer_gpu,
                instance,
                physical,
                raw_device,
                vk_format,
                width,
                height,
                vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
                Some(modifier),
                ext_features,
            )?;
            let y_layout = raw_device.get_image_subresource_layout(
                backing.image,
                vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
                    mip_level: 0,
                    array_layer: 0,
                },
            );
            let uv_layout = raw_device.get_image_subresource_layout(
                backing.image,
                vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
                    mip_level: 0,
                    array_layer: 0,
                },
            );
            (backing, fd, y_layout, uv_layout, modifier)
        };

        let (expected_y, expected_uv) = upload_to_exported_multiplanar(
            producer_gpu,
            backing.image,
            width,
            height,
            sample_format,
            true,
            y_seed,
            uv_seed,
        );
        Ok(Some(ExportedMultiPlanarFrame {
            backing,
            fd,
            y_offset: y_layout.offset,
            y_pitch: y_layout.row_pitch,
            uv_offset: uv_layout.offset,
            uv_pitch: uv_layout.row_pitch,
            width,
            height,
            sample_format,
            modifier,
            expected_y,
            expected_uv,
        }))
    }

    #[test]
    #[ignore = "requires a GPU backend"]
    fn shared_bo_drm_modifier_multiplanar_preserves_y_and_uv_pixels() {
        crate::vulkan::tests::capture_validation_errors();
        let validation_before = crate::vulkan::tests::validation_error_count();

        let Some(gpu) = crate::gpu::test_support::gpu_or_skip() else {
            return;
        };
        if !gpu.is_vulkan() {
            return;
        }
        let producer_gpu = GpuContext::new_blocking()
            .expect("producer GpuContext::new_blocking() failed unexpectedly");
        let (width, height) = (128, 64);

        let verify_format = |sample_format: YuvSampleFormat,
                             y_bpp: u32,
                             uv_bpp: u32,
                             y_seed: u8,
                             uv_seed: u8| {
            let Some(mut exported) = export_multiplanar_dmabuf(
                &producer_gpu,
                width,
                height,
                sample_format,
                y_seed,
                uv_seed,
            )
            .expect("multiplanar DMA-BUF export failed unexpectedly") else {
                eprintln!(
                    "skipping shared-BO multiplanar {:?} roundtrip on {}: format/modifier unavailable",
                    sample_format, gpu.adapter_info.name
                );
                return;
            };
            assert!(
                exported.uv_offset > exported.y_offset,
                "expected distinct UV offset inside shared multiplanar BO"
            );

            // Also duplicate the fd to verify `fstat` inode matching catches dup'd FDs.
            let dup_raw = unsafe { libc::fcntl(exported.fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
            assert!(dup_raw >= 0, "fcntl(F_DUPFD_CLOEXEC) failed");
            let dup_uv_fd = unsafe { OwnedFd::from_raw_fd(dup_raw) };
            let make_info = |uv_fd: i32| DmaBufFrameInfo {
                width: exported.width,
                height: exported.height,
                sample_format: exported.sample_format,
                y: DmaBufPlane {
                    fd: exported.fd.as_raw_fd(),
                    offset: exported.y_offset,
                    pitch: exported.y_pitch,
                    object_size: 0,
                    tiling: DmaBufTiling::DrmModifier(exported.modifier),
                },
                uv: DmaBufPlane {
                    fd: uv_fd,
                    offset: exported.uv_offset,
                    pitch: exported.uv_pitch,
                    object_size: 0,
                    tiling: DmaBufTiling::DrmModifier(exported.modifier),
                },
                origin: DmaBufOrigin::Vaapi,
            };

            for uv_fd in [exported.fd.as_raw_fd(), dup_uv_fd.as_raw_fd()] {
                // SAFETY: `exported` and `dup_uv_fd` outlive the GPU wait below.
                let frame = unsafe { DmaBufFrame::new(make_info(uv_fd), ()) };
                probe_dmabuf_import(&gpu, &frame).expect("multiplanar probe should succeed");
                let textures =
                    import_dmabuf(&gpu, &frame).expect("multiplanar import should succeed");
                assert_eq!(
                    readback_texture(&gpu, &textures.y_texture, y_bpp),
                    exported.expected_y,
                    "Y plane mismatch for shared-BO multiplanar {sample_format:?}"
                );
                assert_eq!(
                    readback_texture(&gpu, &textures.uv_texture, uv_bpp),
                    exported.expected_uv,
                    "UV plane mismatch for shared-BO multiplanar {sample_format:?}"
                );
            }

            // Exercise DmaBufTextureCache (miss + producer rewrite + hit) on multiplanar BO.
            let info = make_info(exported.fd.as_raw_fd());
            let frame = unsafe { DmaBufFrame::new(info, ()) };
            let mut cache = DmaBufTextureCache::new();
            cache
                .ensure_imported(&gpu, &frame)
                .expect("multiplanar cache miss should succeed");
            assert_eq!(
                readback_texture(&gpu, &cache.get(&info).y_texture, y_bpp),
                exported.expected_y
            );
            assert_eq!(
                readback_texture(&gpu, &cache.get(&info).uv_texture, uv_bpp),
                exported.expected_uv
            );
            let (new_y, new_uv) = upload_to_exported_multiplanar(
                &producer_gpu,
                exported.backing.image,
                exported.width,
                exported.height,
                exported.sample_format,
                false,
                y_seed.wrapping_add(0x31),
                uv_seed.wrapping_add(0x47),
            );
            exported.expected_y = new_y;
            exported.expected_uv = new_uv;
            cache
                .ensure_imported(&gpu, &frame)
                .expect("multiplanar cache hit should succeed");
            assert_eq!(
                readback_texture(&gpu, &cache.get(&info).y_texture, y_bpp),
                exported.expected_y
            );
            assert_eq!(
                readback_texture(&gpu, &cache.get(&info).uv_texture, uv_bpp),
                exported.expected_uv
            );
            drop(cache);
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            let _ = producer_gpu
                .device
                .poll(wgpu::PollType::wait_indefinitely());
            drop(dup_uv_fd);
            drop(exported);
        };

        verify_format(YuvSampleFormat::Unorm8, 1, 2, 0x19, 0xA4);
        if gpu
            .device
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            verify_format(YuvSampleFormat::P010, 2, 4, 0x3D, 0xC2);
        }

        assert_eq!(
            crate::vulkan::tests::validation_error_count() - validation_before,
            0,
            "Vulkan validation layer reported errors during shared-BO multiplanar import"
        );
    }

    #[test]
    #[ignore = "requires a GPU backend"]
    fn linear_dmabuf_pitch_mismatch_returns_unsupported_layout() {
        crate::vulkan::tests::capture_validation_errors();
        let validation_before = crate::vulkan::tests::validation_error_count();

        let Some(gpu) = crate::gpu::test_support::gpu_or_skip() else {
            return;
        };
        if !gpu.is_vulkan() {
            return;
        }
        let (width, height) = (128, 64);
        let Some((row_pitch, _, _)) =
            probe_non_modifier_nv12_props(&gpu, width, height, vk::ImageTiling::LINEAR)
                .expect("independent Linear DMA-BUF probe failed unexpectedly")
        else {
            eprintln!(
                "skipping Linear pitch mismatch test on {}: adapter does not support non-modifier Linear DMA-BUF",
                gpu.adapter_info.name
            );
            return;
        };
        let plane = DmaBufPlane {
            fd: -1,
            offset: 0,
            pitch: row_pitch + 64,
            object_size: 0,
            tiling: DmaBufTiling::Linear,
        };
        let res = unsafe {
            let hal_device = gpu.device.as_hal::<Vulkan>().expect("Vulkan backend");
            create_and_validate_plane_image(
                &gpu.device,
                hal_device.raw_device(),
                &plane,
                width,
                height,
                wgpu::TextureFormat::R8Unorm,
                "dmabuf_y",
            )
        };
        match res {
            Err(DmaBufImportError::UnsupportedLayout(msg)) => {
                assert!(
                    msg.contains("linear pitch"),
                    "expected linear pitch mismatch message, got: {msg}"
                );
            }
            Err(other) => {
                panic!("expected UnsupportedLayout for Linear pitch mismatch, got: {other:?}")
            }
            Ok(_) => panic!("padded Linear pitch mismatch must fail"),
        }

        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        assert_eq!(
            crate::vulkan::tests::validation_error_count() - validation_before,
            0,
            "Vulkan validation layer reported errors during Linear pitch mismatch test"
        );
    }

    #[test]
    #[ignore = "requires a GPU backend"]
    fn unaligned_dmabuf_offset_returns_unsupported_layout() {
        crate::vulkan::tests::capture_validation_errors();
        let validation_before = crate::vulkan::tests::validation_error_count();

        let Some(gpu) = crate::gpu::test_support::gpu_or_skip() else {
            return;
        };
        if !gpu.is_vulkan() {
            return;
        }
        let (width, height) = (128, 64);
        let mut selected = None;
        for (tiling, vk_tiling) in [
            (DmaBufTiling::Linear, vk::ImageTiling::LINEAR),
            (DmaBufTiling::Optimal, vk::ImageTiling::OPTIMAL),
        ] {
            if let Some((_, layout_offset, align)) =
                probe_non_modifier_nv12_props(&gpu, width, height, vk_tiling)
                    .expect("independent non-modifier DMA-BUF probe failed unexpectedly")
                && align > 1
            {
                selected = Some((tiling, layout_offset));
                break;
            }
        }
        let Some((tiling, layout_offset)) = selected else {
            eprintln!(
                "skipping unaligned offset test on {}: adapter does not support non-modifier DMA-BUF with alignment > 1",
                gpu.adapter_info.name
            );
            return;
        };

        let plane = DmaBufPlane {
            fd: -1,
            offset: layout_offset + 1,
            pitch: 0,
            object_size: 0,
            tiling,
        };
        let res = unsafe {
            let hal_device = gpu.device.as_hal::<Vulkan>().expect("Vulkan backend");
            create_and_validate_plane_image(
                &gpu.device,
                hal_device.raw_device(),
                &plane,
                width,
                height,
                wgpu::TextureFormat::R8Unorm,
                "dmabuf_y",
            )
        };
        match res {
            Err(DmaBufImportError::UnsupportedLayout(msg)) => {
                assert!(
                    msg.contains("not aligned"),
                    "expected alignment error message, got: {msg}"
                );
            }
            Err(other) => {
                panic!("expected UnsupportedLayout for unaligned offset, got: {other:?}")
            }
            Ok(_) => panic!("unaligned plane.offset must fail"),
        }

        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        assert_eq!(
            crate::vulkan::tests::validation_error_count() - validation_before,
            0,
            "Vulkan validation layer reported errors during unaligned offset test"
        );
    }
}
