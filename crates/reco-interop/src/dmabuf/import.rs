//! Unified Linux DMA-BUF Vulkan import for Jetson NVMM and Linux VAAPI (`DRM_PRIME_2`).
//!
//! Imports semi-planar NV12 (`R8Unorm` + `Rg8Unorm`) and P010 (`R16Unorm` +
//! `Rg16Unorm`) DMA-BUF frames directly into wgpu textures via
//! `VK_EXT_external_memory_dma_buf` and (for VAAPI) `VK_EXT_image_drm_format_modifier`.
//!
//! Note on `wgpu` 28: `Device::create_texture_from_hal` initializes tracker
//! state to `TextureUses::UNINITIALIZED`, so wgpu emits an `UNDEFINED ->
//! SHADER_READ_ONLY_OPTIMAL` / `TRANSFER_SRC_OPTIMAL` transition on first use.
//! To avoid discarding compressed aux-plane metadata under that transition,
//! [`probe_dmabuf_import`] enforces `drmFormatModifierPlaneCount == 1` for
//! explicit DRM modifiers.

use std::collections::HashMap;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::sync::Mutex;

use ash::vk;
use thiserror::Error;
use wgpu::hal::api::Vulkan;

use super::{DRM_FORMAT_MOD_INVALID, DmaBufFrameInfo, DmaBufPlane, DmaBufTiling};
use crate::format::YuvSampleFormat;
use crate::gpu::GpuContext;

/// Serializes raw Vulkan queue submissions performed during DMA-BUF acquire barriers.
static RAW_SUBMIT_LOCK: Mutex<()> = Mutex::new(());

/// Errors returned while validating or importing a Linux DMA-BUF frame into Vulkan.
#[derive(Debug, Error)]
pub enum DmaBufImportError {
    /// The active wgpu backend is not Vulkan.
    #[error("wgpu backend is not Vulkan")]
    NotVulkan,
    /// A required Vulkan external-memory or DRM-modifier extension is missing.
    #[error("missing required Vulkan extension: {0}")]
    MissingExtension(&'static str),
    /// The frame dimensions, sample format, or DRM modifier layout are unsupported.
    #[error("unsupported DMA-BUF layout: {0}")]
    UnsupportedLayout(String),
    /// A Vulkan API call failed during image creation, memory binding, or acquire.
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
/// `VK_EXT_external_memory_dma_buf`, `VK_EXT_image_drm_format_modifier`).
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
}

/// Reuses Vulkan imports for fixed capture pools (Jetson NVMM) while file
/// descriptors still identify the same kernel allocation and plane layout.
/// Recycled fd numbers replace the stale cache entry.
#[derive(Default)]
pub struct DmaBufTextureCache {
    cache: HashMap<(i32, i32), (ImportIdentity, DmaBufTextures)>,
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

    /// Import the DMA-BUF if not already cached. Call before [`Self::get`].
    pub fn ensure_imported(
        &mut self,
        gpu: &GpuContext,
        info: &DmaBufFrameInfo,
    ) -> Result<(), DmaBufImportError> {
        let identity = ImportIdentity::read(info)?;
        let key = (info.y.fd, info.uv.fd);
        if self
            .cache
            .get(&key)
            .is_none_or(|(cached, _)| *cached != identity)
        {
            crate::profile_scope!("dmabuf_cache_miss");
            let textures = import_dmabuf(gpu, info)?;
            log::debug!(
                "DMA-BUF cache: imported fds={key:?} ({}x{} {:?}, pool size: {})",
                info.width,
                info.height,
                info.sample_format,
                self.cache.len() + 1,
            );
            self.cache.insert(key, (identity, textures));
        }
        Ok(())
    }

    /// Borrow cached textures for a frame previously passed to [`Self::ensure_imported`].
    pub fn get(&self, info: &DmaBufFrameInfo) -> &DmaBufTextures {
        &self
            .cache
            .get(&(info.y.fd, info.uv.fd))
            .expect("DmaBufTextureCache::get called before ensure_imported")
            .1
    }
}

/// Probe whether `gpu` can import a DMA-BUF with `info`'s formats, dimensions,
/// and DRM format modifiers, including an end-to-end test import that catches
/// cross-GPU or memory-type mismatches at source open time.
pub fn probe_dmabuf_import(
    gpu: &GpuContext,
    info: &DmaBufFrameInfo,
) -> Result<(), DmaBufImportError> {
    let (y_fmt, uv_fmt) = validate_frame_formats(gpu, info)?;
    validate_extensions(gpu, info)?;

    // Pre-flight DRM modifier capability queries (VUID-VkImageDrmFormatModifierExplicitCreateInfoEXT-drmFormatModifier-02264/02265).
    unsafe {
        let hal_device = gpu
            .device
            .as_hal::<Vulkan>()
            .ok_or(DmaBufImportError::NotVulkan)?;
        let instance = hal_device.shared_instance().raw_instance();
        let physical = hal_device.raw_physical_device();

        if let DmaBufTiling::DrmModifier(modifier) = info.y.tiling {
            validate_drm_modifier(
                instance,
                physical,
                wgpu_format_to_vk(y_fmt),
                modifier,
                info.width,
                info.height,
            )?;
        }
        if let DmaBufTiling::DrmModifier(modifier) = info.uv.tiling {
            validate_drm_modifier(
                instance,
                physical,
                wgpu_format_to_vk(uv_fmt),
                modifier,
                info.width / 2,
                info.height / 2,
            )?;
        }
    }

    // End-to-end test import verifies fd memory-type intersection, binding, and acquire barrier.
    let textures = import_dmabuf(gpu, info)?;
    drop(textures);
    Ok(())
}

/// Import a semi-planar NV12 or P010 DMA-BUF frame as two wgpu textures (`Y`, `UV`).
///
/// Each plane's fd is duplicated internally (`F_DUPFD_CLOEXEC`); the caller
/// must still keep the owning [`DmaBufFrame`](super::DmaBufFrame) alive
/// until all submitted GPU reads complete so the producer cannot overwrite or
/// recycle the underlying surface.
pub fn import_dmabuf(
    gpu: &GpuContext,
    info: &DmaBufFrameInfo,
) -> Result<DmaBufTextures, DmaBufImportError> {
    crate::profile_scope!("dmabuf_import");
    let (y_fmt, uv_fmt) = validate_frame_formats(gpu, info)?;
    let use_foreign_queue = validate_extensions(gpu, info)?;

    let (y_handle, uv_handle) = unsafe {
        let hal_device = gpu
            .device
            .as_hal::<Vulkan>()
            .ok_or(DmaBufImportError::NotVulkan)?;
        let raw_device = hal_device.raw_device();
        let instance = hal_device.shared_instance().raw_instance();
        let physical = hal_device.raw_physical_device();
        let queue_family = hal_device.queue_family_index();

        let mut y_pending = prepare_plane(
            instance,
            raw_device,
            physical,
            &info.y,
            info.width,
            info.height,
            y_fmt,
            "dmabuf_y",
        )?;
        let mut uv_pending = prepare_plane(
            instance,
            raw_device,
            physical,
            &info.uv,
            info.width / 2,
            info.height / 2,
            uv_fmt,
            "dmabuf_uv",
        )?;

        acquire_external_images(
            gpu,
            raw_device,
            queue_family,
            use_foreign_queue,
            &[y_pending.image, uv_pending.image],
        )?;

        let y = (y_pending.image, y_pending.memory);
        let uv = (uv_pending.image, uv_pending.memory);
        y_pending.disarm();
        uv_pending.disarm();
        (y, uv)
    };

    let y_texture = wrap_vulkan_texture(
        gpu,
        y_handle.0,
        y_handle.1,
        info.width,
        info.height,
        y_fmt,
        "dmabuf_y",
    )?;
    let uv_texture = wrap_vulkan_texture(
        gpu,
        uv_handle.0,
        uv_handle.1,
        info.width / 2,
        info.height / 2,
        uv_fmt,
        "dmabuf_uv",
    )?;

    Ok(DmaBufTextures {
        y_texture,
        uv_texture,
    })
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

/// Validate required Vulkan extensions on `gpu` and return whether
/// `VK_EXT_queue_family_foreign` is enabled.
fn validate_extensions(
    gpu: &GpuContext,
    info: &DmaBufFrameInfo,
) -> Result<bool, DmaBufImportError> {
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
    let uses_modifier = matches!(info.y.tiling, DmaBufTiling::DrmModifier(_))
        || matches!(info.uv.tiling, DmaBufTiling::DrmModifier(_));
    if uses_modifier && !exts.contains(&ash::ext::image_drm_format_modifier::NAME) {
        return Err(DmaBufImportError::MissingExtension(
            "VK_EXT_image_drm_format_modifier",
        ));
    }
    Ok(exts.contains(&ash::ext::queue_family_foreign::NAME))
}

unsafe fn validate_drm_modifier(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    vk_format: vk::Format,
    modifier: u64,
    width: u32,
    height: u32,
) -> Result<(), DmaBufImportError> {
    if modifier == DRM_FORMAT_MOD_INVALID {
        return Err(DmaBufImportError::UnsupportedLayout(
            "DRM_FORMAT_MOD_INVALID cannot be imported".into(),
        ));
    }

    // 1. Query DRM format modifier properties for this VkFormat.
    let mut mod_list = vk::DrmFormatModifierPropertiesListEXT::default();
    let mut fmt_props = vk::FormatProperties2::default().push_next(&mut mod_list);
    unsafe {
        instance.get_physical_device_format_properties2(physical, vk_format, &mut fmt_props);
    }
    if mod_list.drm_format_modifier_count == 0 {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "Vulkan exposes no DRM format modifiers for {vk_format:?}"
        )));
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

    let required_features =
        vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_SRC;
    let Some(entry) = modifiers
        .iter()
        .find(|props| props.drm_format_modifier == modifier)
    else {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "DRM modifier {modifier:#x} is not supported for {vk_format:?}"
        )));
    };
    if entry.drm_format_modifier_plane_count != 1 {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "DRM modifier {modifier:#x} for {vk_format:?} requires {} memory planes (only single-plane modifiers are supported)",
            entry.drm_format_modifier_plane_count
        )));
    }
    if !entry
        .drm_format_modifier_tiling_features
        .contains(required_features)
    {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "DRM modifier {modifier:#x} for {vk_format:?} lacks SAMPLED_IMAGE|TRANSFER_SRC ({:?})",
            entry.drm_format_modifier_tiling_features
        )));
    }

    // 2. Query external DMA-BUF image format properties for this modifier.
    let mut mod_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
        .drm_format_modifier(modifier)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let query = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(vk_format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC)
        .push_next(&mut mod_info)
        .push_next(&mut ext_info);
    let mut ext_props = vk::ExternalImageFormatProperties::default();
    let mut img_props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
    unsafe {
        instance
            .get_physical_device_image_format_properties2(physical, &query, &mut img_props)
            .map_err(|e| {
                DmaBufImportError::UnsupportedLayout(format!(
                    "modifier {modifier:#x} for {vk_format:?} rejected by image format query: {e:?}"
                ))
            })?;
    }
    let max_extent = img_props.image_format_properties.max_extent;
    let ext_features = ext_props
        .external_memory_properties
        .external_memory_features;
    if !ext_features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE) {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "DRM modifier {modifier:#x} for {vk_format:?} is not DMA-BUF importable"
        )));
    }
    if width > max_extent.width || height > max_extent.height {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "plane {width}x{height} exceeds max extent {}x{} for modifier {modifier:#x}",
            max_extent.width, max_extent.height
        )));
    }
    Ok(())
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

/// Owns a partially constructed Vulkan image + memory allocation until handed to wgpu.
struct PendingPlane<'a> {
    device: &'a ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
}

impl PendingPlane<'_> {
    fn disarm(&mut self) {
        self.image = vk::Image::null();
        self.memory = vk::DeviceMemory::null();
    }
}

impl Drop for PendingPlane<'_> {
    fn drop(&mut self) {
        unsafe {
            if self.image != vk::Image::null() {
                self.device.destroy_image(self.image, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                self.device.free_memory(self.memory, None);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn prepare_plane<'a>(
    instance: &ash::Instance,
    raw_device: &'a ash::Device,
    physical_device: vk::PhysicalDevice,
    plane: &DmaBufPlane,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    label: &'static str,
) -> Result<PendingPlane<'a>, DmaBufImportError> {
    if plane.fd < 0 {
        return Err(DmaBufImportError::UnsupportedLayout(format!(
            "{label}: invalid DMA-BUF fd {}",
            plane.fd
        )));
    }
    let dup_fd = unsafe { libc::fcntl(plane.fd, libc::F_DUPFD_CLOEXEC, 0) };
    if dup_fd < 0 {
        return Err(DmaBufImportError::DupFd(std::io::Error::last_os_error()));
    }
    // SAFETY: fcntl(F_DUPFD_CLOEXEC) returned a new fd owned exclusively by this call.
    let owned_fd = unsafe { OwnedFd::from_raw_fd(dup_fd) };
    let fd = owned_fd.as_raw_fd();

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
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::PREINITIALIZED)
        .push_next(&mut external_info);
    if let Some(mod_info) = modifier_info.as_mut() {
        image_info = image_info.push_next(mod_info);
    }

    let vk_image = unsafe { raw_device.create_image(&image_info, None) }
        .map_err(|e| DmaBufImportError::Vulkan(format!("{label}: vkCreateImage: {e:?}")))?;
    let mut pending = PendingPlane {
        device: raw_device,
        image: vk_image,
        memory: vk::DeviceMemory::null(),
    };

    // Query image memory + dedicated allocation requirements.
    let req_info = vk::ImageMemoryRequirementsInfo2::default().image(vk_image);
    let mut dedicated_reqs = vk::MemoryDedicatedRequirements::default();
    let mut mem_reqs2 = vk::MemoryRequirements2::default().push_next(&mut dedicated_reqs);
    unsafe {
        raw_device.get_image_memory_requirements2(&req_info, &mut mem_reqs2);
    }
    let mem_reqs = mem_reqs2.memory_requirements;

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

    let dmabuf_lseek = unsafe {
        let size = libc::lseek(fd, 0, libc::SEEK_END);
        if size >= 0 {
            let _ = libc::lseek(fd, 0, libc::SEEK_SET);
            size as u64
        } else {
            0
        }
    };
    let alloc_size = if plane.object_size > 0 {
        plane.object_size
    } else if dmabuf_lseek > 0 {
        dmabuf_lseek
    } else {
        mem_reqs.size
    };
    let required_end = bind_offset.saturating_add(mem_reqs.size);
    if alloc_size < required_end {
        return Err(DmaBufImportError::Vulkan(format!(
            "{label}: DMA-BUF size {alloc_size} smaller than required {required_end} (offset={bind_offset}, mem_reqs={})",
            mem_reqs.size
        )));
    }

    // Vulkan forbids VkMemoryDedicatedAllocateInfo with non-zero bind memoryOffset
    // (VUID-vkBindImageMemory-memory-02628). For DrmModifier, bind_offset is always 0.
    let use_dedicated = bind_offset == 0
        && (dedicated_reqs.requires_dedicated_allocation == vk::TRUE
            || dedicated_reqs.prefers_dedicated_allocation == vk::TRUE
            || matches!(plane.tiling, DmaBufTiling::Optimal));
    if dedicated_reqs.requires_dedicated_allocation == vk::TRUE && !use_dedicated {
        return Err(DmaBufImportError::Vulkan(format!(
            "{label}: driver requires dedicated allocation but bind_offset={bind_offset}"
        )));
    }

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
        "DMA-BUF import {label}: {width}x{height} {format:?} tiling={:?} alloc={alloc_size} (lseek={dmabuf_lseek}, req={}) offset={bind_offset} dedicated={use_dedicated} memType={memory_type_index}",
        plane.tiling,
        mem_reqs.size,
    );

    let device_memory = unsafe { raw_device.allocate_memory(&alloc_info, None) }.map_err(|e| {
        DmaBufImportError::Vulkan(format!("{label}: vkAllocateMemory(fd={fd}): {e:?}"))
    })?;
    // Successful import transfers ownership of the dup'd fd to Vulkan.
    let _ = owned_fd.into_raw_fd();
    pending.memory = device_memory;

    unsafe { raw_device.bind_image_memory(vk_image, device_memory, bind_offset) }
        .map_err(|e| DmaBufImportError::Vulkan(format!("{label}: vkBindImageMemory: {e:?}")))?;

    Ok(pending)
}

/// Acquire externally produced DMA-BUF images into the Vulkan queue family in a
/// single batched command buffer submission waited via a fence (no `vkQueueWaitIdle`).
unsafe fn acquire_external_images(
    gpu: &GpuContext,
    raw_device: &ash::Device,
    queue_family: u32,
    use_foreign_queue: bool,
    images: &[vk::Image],
) -> Result<(), DmaBufImportError> {
    struct TransientSync<'a> {
        device: &'a ash::Device,
        pool: vk::CommandPool,
        fence: vk::Fence,
    }
    impl Drop for TransientSync<'_> {
        fn drop(&mut self) {
            unsafe {
                if self.fence != vk::Fence::null() {
                    self.device.destroy_fence(self.fence, None);
                }
                if self.pool != vk::CommandPool::null() {
                    self.device.destroy_command_pool(self.pool, None);
                }
            }
        }
    }

    let src_queue_family = if use_foreign_queue {
        vk::QUEUE_FAMILY_FOREIGN_EXT
    } else {
        vk::QUEUE_FAMILY_EXTERNAL
    };

    let barriers: Vec<vk::ImageMemoryBarrier<'_>> = images
        .iter()
        .map(|&image| {
            vk::ImageMemoryBarrier::default()
                // Per Vulkan spec, srcAccessMask MUST be empty on queue-family acquire barriers.
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::PREINITIALIZED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(src_queue_family)
                .dst_queue_family_index(queue_family)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
        })
        .collect();

    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(queue_family)
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    let cmd_pool = unsafe { raw_device.create_command_pool(&pool_info, None) }
        .map_err(|e| DmaBufImportError::Vulkan(format!("vkCreateCommandPool: {e:?}")))?;
    let mut sync = TransientSync {
        device: raw_device,
        pool: cmd_pool,
        fence: vk::Fence::null(),
    };

    let fence = unsafe { raw_device.create_fence(&vk::FenceCreateInfo::default(), None) }
        .map_err(|e| DmaBufImportError::Vulkan(format!("vkCreateFence: {e:?}")))?;
    sync.fence = fence;

    let alloc_cmd = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd_bufs = unsafe { raw_device.allocate_command_buffers(&alloc_cmd) }
        .map_err(|e| DmaBufImportError::Vulkan(format!("vkAllocateCommandBuffers: {e:?}")))?;
    let cmd = cmd_bufs[0];

    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe {
        raw_device
            .begin_command_buffer(cmd, &begin)
            .map_err(|e| DmaBufImportError::Vulkan(format!("vkBeginCommandBuffer: {e:?}")))?;
        raw_device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers,
        );
        raw_device
            .end_command_buffer(cmd)
            .map_err(|e| DmaBufImportError::Vulkan(format!("vkEndCommandBuffer: {e:?}")))?;
    }

    let submit = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
    {
        let _submit_guard = RAW_SUBMIT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let hal_queue =
            unsafe { gpu.queue.as_hal::<Vulkan>() }.ok_or(DmaBufImportError::NotVulkan)?;
        unsafe {
            raw_device
                .queue_submit(hal_queue.as_raw(), &[submit], fence)
                .map_err(|e| DmaBufImportError::Vulkan(format!("vkQueueSubmit: {e:?}")))?;
        }
    }

    unsafe {
        raw_device
            .wait_for_fences(&[fence], true, u64::MAX)
            .map_err(|e| DmaBufImportError::Vulkan(format!("vkWaitForFences: {e:?}")))?;
    }
    Ok(())
}

fn wrap_vulkan_texture(
    gpu: &GpuContext,
    vk_image: vk::Image,
    device_memory: vk::DeviceMemory,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    label: &'static str,
) -> Result<wgpu::Texture, DmaBufImportError> {
    let device_for_drop = gpu.device.clone();
    let drop_callback: Box<dyn FnOnce() + Send + Sync> = Box::new(move || unsafe {
        if let Some(hal_device) = device_for_drop.as_hal::<Vulkan>() {
            let raw = hal_device.raw_device();
            raw.destroy_image(vk_image, None);
            raw.free_memory(device_memory, None);
        }
    });

    // SAFETY: `vk_image` and `device_memory` are valid external Vulkan handles
    // matching `desc`, owned exclusively by `drop_callback` once wrapped.
    let wgpu_texture = unsafe {
        let hal_device = gpu
            .device
            .as_hal::<Vulkan>()
            .ok_or(DmaBufImportError::NotVulkan)?;
        let hal_texture = hal_device.texture_from_raw(
            vk_image,
            &wgpu::hal::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUses::RESOURCE | wgpu::TextureUses::COPY_SRC,
                memory_flags: wgpu::hal::MemoryFlags::empty(),
                view_formats: vec![],
            },
            Some(drop_callback),
            wgpu::hal::vulkan::TextureMemory::External,
        );
        drop(hal_device);

        gpu.device.create_texture_from_hal::<Vulkan>(
            hal_texture,
            &wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        )
    };
    Ok(wgpu_texture)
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
        let file = tempfile::NamedTempFile::new().unwrap();
        let info = sample_info(
            file.as_raw_fd(),
            file.as_raw_fd(),
            64,
            32,
            DmaBufTiling::DrmModifier(DRM_FORMAT_MOD_INVALID),
        );
        for _ in 0..8 {
            assert!(import_dmabuf(&gpu, &info).is_err());
        }
        let descriptors = std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .flatten()
            .filter_map(|fd| fd.path().read_link().ok())
            .filter(|path| path == file.path())
            .count();
        assert_eq!(descriptors, 1);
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
}
