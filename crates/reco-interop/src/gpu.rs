//! GPU device initialization, capability probing, and memory queries.
//!
//! Handles [`wgpu`] adapter selection, device creation (including Linux Vulkan
//! DMA-BUF external-memory extension negotiation), platform VRAM / Mach VM
//! queries, and provides the [`GpuContext`] that all pipeline stages share.
//!
//! ## Platform Support
//!
//! `wgpu` selects the best available backend per platform:
//! - **Linux**: Vulkan
//! - **macOS/iOS**: Metal
//! - **Windows**: DirectX 12 (or Vulkan via `WGPU_BACKEND=vulkan`)
//! - **Headless (Jetson, CI)**: Vulkan with no surface
//!
//! Override backend selection with `WGPU_BACKEND=vulkan|dx12|metal|gl`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use thiserror::Error;

/// Errors that can occur during GPU initialization or readback.
///
/// All variants are `Clone + Send + Sync` so callers that post
/// results to worker-thread channels (reco-gui export thread,
/// live-calibration worker) can carry the error as a typed enum
/// rather than the legacy `Result<_, String>` pattern. The wgpu
/// request errors are flattened to `String` at the `From` boundary
/// because `wgpu::Request*Error` is not `Clone`.
#[derive(Debug, Clone, Error)]
pub enum GpuError {
    /// No compatible GPU adapter found.
    #[error("no compatible GPU adapter found")]
    NoAdapter,

    /// Failed to request a GPU adapter.
    #[error("failed to request GPU adapter: {0}")]
    AdapterRequest(String),

    /// Failed to request a GPU device.
    #[error("failed to request GPU device: {0}")]
    DeviceRequest(String),

    /// Buffer mapping failed (GPU readback).
    #[error("GPU buffer map failed: {0}")]
    BufferMapFailed(String),
}

impl From<wgpu::RequestAdapterError> for GpuError {
    fn from(e: wgpu::RequestAdapterError) -> Self {
        Self::AdapterRequest(e.to_string())
    }
}

impl From<wgpu::RequestDeviceError> for GpuError {
    fn from(e: wgpu::RequestDeviceError) -> Self {
        Self::DeviceRequest(e.to_string())
    }
}

/// Information about a surface's capabilities, returned by
/// [`GpuContext::for_surface`].
pub struct SurfaceInfo {
    /// The preferred texture format for this surface.
    pub format: wgpu::TextureFormat,
    /// Supported alpha compositing modes.
    pub alpha_modes: Vec<wgpu::CompositeAlphaMode>,
}

/// Raw host physical RAM and optional commit headroom reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemory {
    /// Currently available physical RAM in bytes (cgroup-clamped on Linux;
    /// includes reclaimable standby cache on Windows; Mach-bounded on macOS).
    pub available_bytes: u64,
    /// Total physical RAM in bytes (cgroup-clamped on Linux when bounded).
    pub total_bytes: u64,
    /// Available OS commit headroom in bytes (Windows `ullAvailPageFile`), when reported.
    pub commit_available_bytes: Option<u64>,
}

/// Platform family for unified-memory admission policy selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnifiedMemoryKind {
    /// Apple Silicon / Metal unified memory (preserves stricter Mach host reserve).
    Apple,
    /// Windows DX12 or Linux UMA integrated GPU sharing system RAM.
    Standard,
}

/// Raw GPU and host memory readings queried from the platform driver.
///
/// Consumers apply their own retention policies (such as `reco-core`'s
/// lookahead image-memory budget) on top of these raw snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemoryInfo {
    /// Remaining GPU memory headroom in bytes (`budget - usage`).
    pub gpu_free_bytes: u64,
    /// Driver-reported GPU memory budget / capacity in bytes.
    pub gpu_budget_bytes: u64,
    /// Unified-memory policy family when CPU and GPU share physical memory,
    /// or `None` for discrete GPUs.
    pub unified_memory: Option<UnifiedMemoryKind>,
    /// Live host physical RAM reading, when available on the current platform.
    pub host: Option<HostMemory>,
}

/// Locally unique identifier (LUID) of a Windows DXGI graphics adapter.
///
/// Mirrors Win32 `LUID` (`HighPart`, `LowPart`) as a pure-Rust value type so
/// callers can compare and log adapter identity across D3D11/DX12 interop
/// without exposing Win32 FFI types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AdapterLuid {
    /// Signed high 32 bits (`LUID.HighPart`).
    pub high: i32,
    /// Unsigned low 32 bits (`LUID.LowPart`).
    pub low: u32,
}

impl AdapterLuid {
    /// Construct an adapter LUID from its `(high, low)` parts.
    pub const fn new(high: i32, low: u32) -> Self {
        Self { high, low }
    }
}

impl std::fmt::Display for AdapterLuid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "0x{:08x}{:08x}", self.high as u32, self.low)
    }
}

/// One enumerated DXGI adapter entry used to match a DX12 adapter LUID back to
/// its raw DXGI enumeration index.
#[cfg(any(target_os = "windows", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DxgiAdapterEntry {
    /// Raw DXGI enumeration index (`IDXGIFactory1::EnumAdapters1`).
    pub index: u32,
    /// Adapter LUID (`DXGI_ADAPTER_DESC1.AdapterLuid`).
    pub luid: AdapterLuid,
    /// Whether `DXGI_ADAPTER_FLAG_SOFTWARE` is set (e.g. Microsoft Basic Render Driver / WARP).
    pub is_software: bool,
}

/// Find the raw DXGI enumeration index of the hardware adapter matching `target_luid`.
///
/// Preserves the raw DXGI index (the value FFmpeg's D3D11VA backend passes via
/// `atoi(device)` to `IDXGIFactory2::EnumAdapters`) while skipping software/WARP
/// adapters so hardware decode never binds to a software adapter.
#[cfg(any(target_os = "windows", test))]
pub(crate) fn find_dxgi_adapter_index_by_luid(
    adapters: &[DxgiAdapterEntry],
    target_luid: AdapterLuid,
) -> Option<u32> {
    adapters
        .iter()
        .find(|entry| !entry.is_software && entry.luid == target_luid)
        .map(|entry| entry.index)
}

/// Shared GPU context used by all pipeline stages.
///
/// Created once at startup and passed to the pipeline, scene renderer,
/// and viewport modules. Wrapping in `Arc` is left to the caller.
///
/// Headless consumers create this with [`GpuContext::new`]. Windowed
/// consumers that need surface compatibility use [`GpuContext::for_surface`].
/// The context retains the instance and adapter that created its device so
/// windowed renderers can use the same handles. Clones share those handles
/// and the command queue without allocating GPU resources.
#[derive(Clone)]
pub struct GpuContext {
    /// The wgpu device handle.
    pub(crate) device: wgpu::Device,
    /// The command submission queue.
    pub(crate) queue: wgpu::Queue,
    /// Information about the selected adapter.
    pub(crate) adapter_info: wgpu::AdapterInfo,
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device_lost: Arc<AtomicBool>,
}

impl GpuContext {
    /// Initialize a GPU context using the platform backend policy.
    ///
    /// Enables supported optional video texture formats and clamps device
    /// limits to the adapter's capabilities.
    ///
    /// # Errors
    ///
    /// Returns an error if adapter selection or device creation fails.
    pub async fn new() -> Result<Self, GpuError> {
        Self::request(Self::create_instance(), None).await
    }

    /// Blocking convenience wrapper for [`Self::new`].
    ///
    /// Uses `pollster` internally so callers in synchronous contexts
    /// (OBS plugin callbacks, CLI entry points, test harnesses) can
    /// construct a context without pulling pollster in themselves or
    /// spinning up a runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if adapter selection or device creation fails.
    pub fn new_blocking() -> Result<Self, GpuError> {
        pollster::block_on(Self::new())
    }

    /// Create a context with custom device limits on the same `wgpu::Instance`
    /// and `wgpu::Adapter`, blocking until the device is ready.
    ///
    /// Useful for exercising device-limit validation or acquiring a dedicated
    /// `wgpu::Device` without racing instance teardown across threads.
    ///
    /// # Errors
    ///
    /// Returns an error if device creation fails.
    pub fn with_limits_blocking(&self, limits: wgpu::Limits) -> Result<Self, GpuError> {
        pollster::block_on(Self::from_adapter(
            self.instance.clone(),
            self.adapter.clone(),
            limits,
        ))
    }

    fn create_instance() -> wgpu::Instance {
        let backends = Self::select_backends();
        log::debug!("wgpu backends: {backends:?}");
        wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        })
    }

    async fn request_adapter(
        instance: &wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<wgpu::Adapter, GpuError> {
        Ok(instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: surface,
            })
            .await?)
    }

    async fn request(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self, GpuError> {
        let adapter = Self::request_adapter(&instance, surface).await?;
        let limits = default_device_limits(&adapter.limits());
        Self::from_adapter(instance, adapter, limits).await
    }

    /// Request a device with the supported video texture features and limits
    /// capped at what the adapter exposes.
    async fn from_adapter(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        limits: wgpu::Limits,
    ) -> Result<Self, GpuError> {
        let adapter_info = adapter.get_info();
        log::info!("{}", format_selected_gpu(&adapter_info));
        #[cfg(target_os = "windows")]
        if adapter_info.device_type == wgpu::DeviceType::Cpu {
            log::warn!(
                "Selected Windows software GPU adapter ({}); hardware D3D11VA zero-copy is disabled",
                adapter_info.name
            );
        }

        let features = video_texture_features(adapter.features());
        if !features.contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM) {
            log::warn!(
                "GPU does not support 16-bit texture formats (TEXTURE_FORMAT_16BIT_NORM). \
                 10-bit video input (P010/HEVC) will not be available."
            );
        }
        let memory_hints = device_memory_hints(adapter_info.device_type);
        log::debug!(
            "Requesting device with features: {features:?}, memory_hints: {memory_hints:?}"
        );
        let desc = wgpu::DeviceDescriptor {
            label: Some("reco"),
            required_features: features,
            required_limits: clamp_limits(&limits, &adapter.limits()),
            memory_hints,
            ..Default::default()
        };
        let (device, queue) = Self::request_device(&adapter, &adapter_info, &desc).await?;
        log::debug!("Device created successfully");
        device.on_uncaptured_error(Arc::new(|err| {
            log::error!("wgpu uncaptured error: {err}");
            // Preserve wgpu's default panic behavior so callers using
            // `catch_unwind` recovery (e.g. VRAM pool / D3D11 staging) still
            // observe failed allocations or imports.
            panic!("wgpu uncaptured error: {err}");
        }));
        let device_lost = Arc::new(AtomicBool::new(false));
        {
            let lost = Arc::clone(&device_lost);
            device.set_device_lost_callback(move |reason, message| {
                lost.store(true, Ordering::Release);
                log::warn!("GPU device lost ({reason:?}): {message}");
            });
        }

        Ok(Self {
            instance,
            adapter,
            adapter_info,
            device,
            queue,
            device_lost,
        })
    }

    async fn request_device(
        adapter: &wgpu::Adapter,
        adapter_info: &wgpu::AdapterInfo,
        desc: &wgpu::DeviceDescriptor<'_>,
    ) -> Result<(wgpu::Device, wgpu::Queue), GpuError> {
        #[cfg(target_os = "linux")]
        if adapter_info.backend == wgpu::Backend::Vulkan
            && let Some(result) = Self::request_vulkan_dmabuf_device(adapter, desc)
        {
            return result;
        }
        let _ = adapter_info;
        Ok(adapter.request_device(desc).await?)
    }

    /// Open the Vulkan HAL device with Linux DMA-BUF external-memory extensions
    /// enabled when the physical device advertises them.
    ///
    /// Enables `VK_KHR_external_memory_fd` and `VK_EXT_external_memory_dma_buf`
    /// together with `VK_EXT_queue_family_foreign` (required by DMA-BUF import
    /// for foreign-queue ownership transfers, including on drivers without DRM
    /// format modifiers such as Jetson NVMM) and, independently,
    /// `VK_EXT_image_drm_format_modifier` (plus `VK_KHR_image_format_list` when
    /// advertised, required on Vulkan < 1.2).
    ///
    /// Returns `None` if the adapter is not Vulkan or does not advertise the
    /// base DMA-BUF extensions together with either `VK_EXT_queue_family_foreign`
    /// or DRM format modifiers, allowing the caller to use standard
    /// `adapter.request_device()`.
    #[cfg(target_os = "linux")]
    fn request_vulkan_dmabuf_device(
        adapter: &wgpu::Adapter,
        desc: &wgpu::DeviceDescriptor<'_>,
    ) -> Option<Result<(wgpu::Device, wgpu::Queue), GpuError>> {
        use ash::vk;
        use std::ffi::CStr;
        use wgpu::hal::api::Vulkan;

        let open_device = {
            // SAFETY: guard borrows `adapter` until end of block and is dropped
            // before `create_device_from_hal`.
            let hal_adapter = unsafe { adapter.as_hal::<Vulkan>() }?;
            let instance = hal_adapter.shared_instance().raw_instance();
            let physical = hal_adapter.raw_physical_device();
            let api_version =
                unsafe { instance.get_physical_device_properties(physical) }.api_version;
            let available =
                unsafe { instance.enumerate_device_extension_properties(physical) }.ok()?;
            let supports = |name: &CStr| {
                available.iter().any(|ext| {
                    // SAFETY: Vulkan guarantees `extension_name` is NUL-terminated.
                    unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) == name }
                })
            };

            let extra = select_dmabuf_device_extensions(DmaBufExtensionSupport {
                has_fd: supports(ash::khr::external_memory_fd::NAME),
                has_dmabuf: supports(ash::ext::external_memory_dma_buf::NAME),
                has_foreign: supports(ash::ext::queue_family_foreign::NAME),
                has_modifier: supports(ash::ext::image_drm_format_modifier::NAME),
                needs_format_list: api_version < vk::API_VERSION_1_2,
                has_format_list: supports(ash::khr::image_format_list::NAME),
            })?;

            // SAFETY: every extension pushed in `extra` was verified against
            // `vkEnumerateDeviceExtensionProperties`, none add feature structs,
            // and `desc.required_features` is validated by `from_adapter`.
            let opened = unsafe {
                hal_adapter.open_with_callback(
                    desc.required_features,
                    &desc.memory_hints,
                    Some(Box::new(move |args| {
                        for ext in &extra {
                            if !args.extensions.contains(ext) {
                                args.extensions.push(*ext);
                            }
                        }
                    })),
                )
            };
            match opened {
                Ok(open) => open,
                Err(error) => {
                    log::warn!(
                        "Vulkan HAL open with DMA-BUF extensions failed ({error}); falling back to default request_device"
                    );
                    return None;
                }
            }
        };

        // SAFETY: `open_device` was just created from `adapter` with `desc.required_features`.
        Some(
            unsafe { adapter.create_device_from_hal::<Vulkan>(open_device, desc) }
                .map_err(GpuError::from),
        )
    }

    /// Select wgpu backends based on environment and platform.
    ///
    /// Checks `WGPU_BACKEND` first (user override). Otherwise uses
    /// platform defaults: DX12 on Windows, Vulkan on Linux, Metal
    /// on macOS.
    ///
    /// Use this policy when creating an instance before a window surface.
    pub fn select_backends() -> wgpu::Backends {
        if let Ok(val) = std::env::var("WGPU_BACKEND") {
            match val.to_lowercase().as_str() {
                "vulkan" | "vk" => return wgpu::Backends::VULKAN,
                "dx12" | "d3d12" => return wgpu::Backends::DX12,
                "metal" | "mtl" => return wgpu::Backends::METAL,
                "gl" | "opengl" => return wgpu::Backends::GL,
                _ => log::warn!("Unknown WGPU_BACKEND={val:?}, using platform default"),
            }
        }

        if cfg!(target_os = "windows") {
            // DX12 only — some AMD Vulkan drivers crash during instance
            // creation (STATUS_HEAP_CORRUPTION). Users can opt into
            // Vulkan via WGPU_BACKEND=vulkan if their driver supports it.
            wgpu::Backends::DX12
        } else if cfg!(target_os = "macos") || cfg!(target_os = "ios") {
            wgpu::Backends::METAL
        } else if Self::is_v3d_gpu() {
            // Broadcom V3D (Raspberry Pi 5): Vulkan driver renders black
            // frames due to a V3DV driver bug. Use GL instead.
            log::info!("Detected V3D GPU (RPi), using GL backend to avoid Vulkan driver bug");
            wgpu::Backends::GL
        } else {
            // Linux, Android, etc.
            wgpu::Backends::VULKAN
        }
    }

    /// Detect Broadcom V3D GPU (Raspberry Pi 5) via sysfs.
    ///
    /// V3D's Vulkan driver has a rendering bug that produces black frames.
    /// When detected, we auto-select the GL backend instead.
    fn is_v3d_gpu() -> bool {
        // V3D creates /sys/devices/platform/*.v3d on RPi5
        std::path::Path::new("/sys/bus/platform/drivers/v3d").exists()
    }

    /// Initialize a GPU context for a windowed surface.
    ///
    /// Uses the same video texture features and device limits as [`Self::new`],
    /// while selecting an adapter that can present to the given surface.
    /// The surface must belong to the supplied instance.
    ///
    /// ```rust,ignore
    /// let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
    ///     backends: GpuContext::select_backends(),
    ///     ..Default::default()
    /// });
    /// let surface = instance.create_surface(window)?;
    /// let (gpu, surface_info) = GpuContext::for_surface(&instance, &surface).await?;
    /// ```
    pub async fn for_surface(
        instance: &wgpu::Instance,
        surface: &wgpu::Surface<'_>,
    ) -> Result<(Self, SurfaceInfo), GpuError> {
        let ctx = Self::request(instance.clone(), Some(surface)).await?;
        let caps = surface.get_capabilities(ctx.adapter());
        let surface_info = SurfaceInfo {
            format: caps.formats.first().copied().ok_or(GpuError::NoAdapter)?,
            alpha_modes: caps.alpha_modes,
        };
        Ok((ctx, surface_info))
    }

    /// The name of the selected GPU adapter (e.g. "NVIDIA GeForce RTX 5070").
    pub fn gpu_name(&self) -> &str {
        &self.adapter_info.name
    }

    /// Maximum 2D texture width and height supported by the active GPU device.
    pub fn max_texture_dimension_2d(&self) -> u32 {
        self.device.limits().max_texture_dimension_2d
    }

    /// Best-effort query of raw GPU/host memory readings for the selected adapter,
    /// or `None` if this backend exposes no budget API.
    ///
    /// - **Linux Vulkan**: CUDA `cuMemGetInfo` when the selected Vulkan device
    ///   UUID matches CUDA device 0 (reflecting combined Vulkan + NVDEC + TRT
    ///   allocations), otherwise `VK_EXT_memory_budget` on the selected Vulkan
    ///   adapter's `DEVICE_LOCAL` heaps.
    /// - **Windows DX12**: DXGI `IDXGIAdapter3::QueryVideoMemoryInfo`.
    /// - **macOS/iOS Metal**: Metal `recommendedMaxWorkingSetSize` and
    ///   `currentAllocatedSize`, paired with live host physical RAM from
    ///   `sysctl` + Mach `host_statistics64` on unified-memory devices.
    pub fn device_memory_info(&self) -> Option<DeviceMemoryInfo> {
        if self.adapter_info.device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        #[cfg(target_os = "linux")]
        {
            if let Some((gpu_free_bytes, gpu_budget_bytes)) = self.linux_adapter_memory_info() {
                return Some(DeviceMemoryInfo {
                    gpu_free_bytes,
                    gpu_budget_bytes,
                    unified_memory: self
                        .has_unified_memory()
                        .then_some(UnifiedMemoryKind::Standard),
                    host: query_host_memory(),
                });
            }
        }
        #[cfg(target_os = "windows")]
        {
            use windows::Win32::Graphics::Dxgi::DXGI_MEMORY_SEGMENT_GROUP_LOCAL;
            // The DXGI budget API is reachable only through the DX12 backend.
            if self.adapter_info.backend != wgpu::Backend::Dx12 {
                return None;
            }
            // SAFETY: downcast to the DX12 HAL adapter; the returned guard
            // borrows the adapter and lives until the end of this scope, so the
            // `&DxgiAdapter` from raw_adapter() stays valid for the query.
            let hal_adapter = unsafe { self.adapter().as_hal::<wgpu::hal::api::Dx12>()? };
            let dxgi = hal_adapter.raw_adapter();
            // WDDM maps both discrete VRAM and UMA/integrated GPU system memory
            // to `DXGI_MEMORY_SEGMENT_GROUP_LOCAL`.
            let info = dxgi
                .query_video_memory_info(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)
                .ok()?;
            return Some(DeviceMemoryInfo {
                gpu_free_bytes: info.Budget.saturating_sub(info.CurrentUsage),
                gpu_budget_bytes: info.Budget,
                unified_memory: self
                    .has_unified_memory()
                    .then_some(UnifiedMemoryKind::Standard),
                host: query_host_memory(),
            });
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let (gpu_free_bytes, gpu_budget_bytes, unified) = self.metal_memory_info()?;
            return Some(DeviceMemoryInfo {
                gpu_free_bytes,
                gpu_budget_bytes,
                unified_memory: unified.then_some(UnifiedMemoryKind::Apple),
                host: query_host_memory(),
            });
        }
        #[allow(unreachable_code)]
        None
    }

    /// Estimate driver-aligned GPU memory bytes required by a Y+UV optimal
    /// plane texture pair of dimensions `(width, height)` and `format`, or
    /// `None` when the backend does not expose pre-allocation layout queries.
    ///
    /// Queries `vkGetImageMemoryRequirements` on Linux Vulkan without
    /// allocating device memory, capturing tile padding missed by packed YUV
    /// byte counts.
    pub fn estimate_plane_image_bytes(
        &self,
        width: u32,
        height: u32,
        format: crate::format::GpuPixelFormat,
    ) -> Option<u64> {
        let max_dim = self.max_texture_dimension_2d();
        if width < 2 || height < 2 || width > max_dim || height > max_dim {
            return None;
        }
        #[cfg(target_os = "linux")]
        {
            if self.adapter_info.backend != wgpu::Backend::Vulkan {
                return None;
            }
            use ash::vk;
            let hal_device = unsafe { self.device.as_hal::<wgpu::hal::api::Vulkan>()? };
            let raw_device = hal_device.raw_device();
            let raw_instance = hal_device.shared_instance().raw_instance();
            let phys = hal_device.raw_physical_device();
            let (y_fmt, uv_fmt) = match format {
                crate::format::GpuPixelFormat::Nv12 => {
                    (vk::Format::R8_UNORM, vk::Format::R8G8_UNORM)
                }
                crate::format::GpuPixelFormat::P010 => {
                    (vk::Format::R16_UNORM, vk::Format::R16G16_UNORM)
                }
            };
            let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
            let query_plane = |w: u32, h: u32, vk_format: vk::Format| -> Option<u64> {
                if w == 0 || h == 0 {
                    return None;
                }
                // Validate format support and extent bounds against Vulkan valid-usage
                // rules before creating a temporary image.
                let format_props = unsafe {
                    raw_instance
                        .get_physical_device_image_format_properties(
                            phys,
                            vk_format,
                            vk::ImageType::TYPE_2D,
                            vk::ImageTiling::OPTIMAL,
                            usage,
                            vk::ImageCreateFlags::empty(),
                        )
                        .ok()?
                };
                if w > format_props.max_extent.width || h > format_props.max_extent.height {
                    return None;
                }
                let info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk_format)
                    .extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED);
                // SAFETY: `raw_device` is valid for the duration of `hal_device`,
                // format/extent satisfied `vkGetPhysicalDeviceImageFormatProperties`,
                // and the temporary `VkImage` is destroyed immediately without binding memory.
                unsafe {
                    let img = raw_device.create_image(&info, None).ok()?;
                    let req = raw_device.get_image_memory_requirements(img);
                    raw_device.destroy_image(img, None);
                    Some(req.size)
                }
            };
            let y_bytes = query_plane(width, height, y_fmt)?;
            let uv_bytes = query_plane(width / 2, height / 2, uv_fmt)?;
            y_bytes.checked_add(uv_bytes)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = format;
            None
        }
    }

    #[cfg(target_os = "linux")]
    fn linux_adapter_memory_info(&self) -> Option<(u64, u64)> {
        if self.adapter_info.backend != wgpu::Backend::Vulkan {
            return None;
        }
        use ash::vk;
        // SAFETY: downcast to the Vulkan HAL adapter; the returned guard
        // borrows the adapter for this scope.
        let hal_adapter = unsafe { self.adapter().as_hal::<wgpu::hal::api::Vulkan>()? };
        let raw_instance = hal_adapter.shared_instance().raw_instance();
        let phys = hal_adapter.raw_physical_device();

        // Use CUDA `cuMemGetInfo` only when the selected Vulkan adapter UUID
        // matches CUDA device 0 so hybrid-GPU machines never read another GPU's VRAM.
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        // SAFETY: `raw_instance` and `phys` are valid Vulkan handles owned by `hal_adapter`.
        unsafe { raw_instance.get_physical_device_properties2(phys, &mut props) };
        if crate::cuda::default_cuda_device_uuid().is_ok_and(|cu_uuid| cu_uuid == id.device_uuid)
            && let Ok((free, total)) = crate::cuda::cuda_mem_get_info()
        {
            return Some((free as u64, total as u64));
        }

        // Fall back to adapter-matched `VK_EXT_memory_budget` on AMD/Intel or
        // non-primary NVIDIA Vulkan adapters.
        let has_budget_ext = unsafe { raw_instance.enumerate_device_extension_properties(phys) }
            .ok()?
            .iter()
            .any(|ext| {
                // SAFETY: `extension_name` is a NUL-terminated Vulkan C string.
                let name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
                name == ash::ext::memory_budget::NAME
            });
        if !has_budget_ext {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem_props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: `VK_EXT_memory_budget` is advertised by `phys`.
        unsafe { raw_instance.get_physical_device_memory_properties2(phys, &mut mem_props) };
        let props = mem_props.memory_properties;
        let heap_count = (props.memory_heap_count as usize).min(props.memory_heaps.len());
        let mut free_bytes = 0u64;
        let mut total_bytes = 0u64;
        for (i, heap) in props.memory_heaps[..heap_count].iter().enumerate() {
            if !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                continue;
            }
            let heap_budget = budget.heap_budget[i];
            let heap_usage = budget.heap_usage[i];
            total_bytes = total_bytes.saturating_add(heap_budget);
            free_bytes = free_bytes.saturating_add(heap_budget.saturating_sub(heap_usage));
        }
        (total_bytes > 0).then_some((free_bytes, total_bytes))
    }

    /// Adapter-matched total VRAM in bytes and unified-memory flag for the
    /// selected `wgpu` adapter, or `None` for software adapters or unsupported
    /// backends.
    ///
    /// Unlike [`Self::device_memory_info`] on Linux (which queries CUDA free
    /// memory for lookahead admission), this queries the selected Vulkan
    /// physical device directly via `vkGetPhysicalDeviceMemoryProperties` so
    /// multi-GPU and non-NVIDIA adapters never report another device's VRAM.
    pub fn adapter_vram_info(&self) -> Option<(u64, bool)> {
        if self.adapter_info.device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        #[cfg(target_os = "linux")]
        {
            if self.adapter_info.backend != wgpu::Backend::Vulkan {
                return None;
            }
            // SAFETY: downcast to the Vulkan HAL adapter; the returned guard
            // borrows the adapter for this scope so the raw Vulkan instance and
            // physical device stay valid for the memory-properties query.
            let hal_adapter = unsafe { self.adapter().as_hal::<wgpu::hal::api::Vulkan>()? };
            let raw_instance = hal_adapter.shared_instance().raw_instance();
            let phys = hal_adapter.raw_physical_device();
            // SAFETY: `raw_instance` and `phys` are valid Vulkan handles owned
            // by `hal_adapter`.
            let mem_props = unsafe { raw_instance.get_physical_device_memory_properties(phys) };
            let heap_count =
                (mem_props.memory_heap_count as usize).min(mem_props.memory_heaps.len());
            let total_bytes = mem_props.memory_heaps[..heap_count]
                .iter()
                .filter(|h| h.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL))
                .fold(0u64, |acc, h| acc.saturating_add(h.size));
            return (total_bytes > 0).then_some((total_bytes, self.has_unified_memory()));
        }
        #[cfg(target_os = "windows")]
        {
            if self.adapter_info.backend != wgpu::Backend::Dx12 {
                return None;
            }
            // SAFETY: downcast to the DX12 HAL adapter; the returned guard
            // borrows the adapter for this scope so the `&DxgiAdapter` stays
            // valid for `GetDesc1`.
            let hal_adapter = unsafe { self.adapter().as_hal::<wgpu::hal::api::Dx12>()? };
            // SAFETY: `hal_adapter.raw_adapter()` is a valid `IDXGIAdapter3` COM pointer.
            let desc = unsafe { hal_adapter.raw_adapter().GetDesc1() }.ok()?;
            let unified = self.has_unified_memory();
            // Discrete adapters report static hardware VRAM in
            // `DedicatedVideoMemory`; integrated/UMA adapters often expose only
            // a small carve-out there and draw from `SharedSystemMemory`.
            let dedicated = desc.DedicatedVideoMemory as u64;
            let total_bytes = if unified {
                dedicated.max(desc.SharedSystemMemory as u64)
            } else {
                dedicated
            };
            return (total_bytes > 0).then_some((total_bytes, unified));
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let info = self.device_memory_info()?;
            let unified = info.unified_memory.is_some();
            let total_bytes = if unified {
                info.host
                    .map(|h| h.total_bytes)
                    .unwrap_or(info.gpu_budget_bytes)
            } else {
                info.gpu_budget_bytes
            };
            return (total_bytes > 0).then_some((total_bytes, unified));
        }
        #[allow(unreachable_code)]
        None
    }

    /// Best-effort query of `(free, total)` VRAM in bytes for the selected
    /// adapter, or `None` if this backend exposes no budget API.
    ///
    /// On unified-memory devices, `free` is additionally clamped by live host
    /// available physical RAM so callers do not mistake unused GPU working-set
    /// headroom for spare physical RAM.
    /// Other backends return `None`; callers must fall back to allocation-time
    /// OOM handling when this returns `None`.
    pub fn available_vram(&self) -> Option<(u64, u64)> {
        let info = self.device_memory_info()?;
        if info.unified_memory.is_some() {
            let host = info.host?;
            Some((
                info.gpu_free_bytes.min(host.available_bytes),
                info.gpu_budget_bytes,
            ))
        } else {
            Some((info.gpu_free_bytes, info.gpu_budget_bytes))
        }
    }

    /// Whether the selected GPU shares unified memory with the CPU
    /// (e.g. Apple Silicon).
    pub fn has_unified_memory(&self) -> bool {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if let Some((_, _, unified)) = self.metal_memory_info() {
            return unified;
        }
        self.adapter_info.device_type == wgpu::DeviceType::IntegratedGpu
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn metal_memory_info(&self) -> Option<(u64, u64, bool)> {
        if self.adapter_info.backend != wgpu::Backend::Metal {
            return None;
        }
        // SAFETY: downcast to the Metal HAL device; the guard borrows
        // self.device and lives until end of scope, so raw_device() is
        // valid for the property reads below.
        let hal_device = unsafe { self.device.as_hal::<wgpu::hal::api::Metal>()? };
        let raw = hal_device.raw_device();
        let total = raw.recommended_max_working_set_size();
        let used = raw.current_allocated_size();
        let unified = raw.has_unified_memory();
        Some((total.saturating_sub(used), total, unified))
    }

    /// The GPU backend name (e.g. "Vulkan", "Dx12", "Metal").
    pub fn backend_name(&self) -> &str {
        match self.adapter_info.backend {
            wgpu::Backend::Vulkan => "Vulkan",
            wgpu::Backend::Dx12 => "Dx12",
            wgpu::Backend::Metal => "Metal",
            wgpu::Backend::Gl => "OpenGL",
            _ => "Unknown",
        }
    }

    /// The GPU driver version string.
    pub fn driver_info(&self) -> &str {
        &self.adapter_info.driver_info
    }

    /// Whether the GPU backend is Vulkan (needed for CUDA/Vulkan interop).
    pub fn is_vulkan(&self) -> bool {
        self.adapter_info.backend == wgpu::Backend::Vulkan
    }

    /// Whether the GPU backend is Metal (needed for VideoToolbox interop).
    pub fn is_metal(&self) -> bool {
        self.adapter_info.backend == wgpu::Backend::Metal
    }

    /// Whether the GPU backend is DX12 (needed for D3D11VA interop on Windows).
    pub fn is_dx12(&self) -> bool {
        self.adapter_info.backend == wgpu::Backend::Dx12
    }

    /// Whether the selected adapter is a software renderer (e.g. Windows WARP or llvmpipe).
    pub fn is_software_adapter(&self) -> bool {
        self.adapter_info.device_type == wgpu::DeviceType::Cpu
    }

    /// DXGI adapter LUID of the active DirectX 12 device, or `None` on non-DX12
    /// backends and non-Windows platforms.
    pub fn dx12_adapter_luid(&self) -> Option<AdapterLuid> {
        #[cfg(target_os = "windows")]
        {
            if self.adapter_info.backend != wgpu::Backend::Dx12 {
                return None;
            }
            // SAFETY: downcast to the DX12 HAL device; the guard borrows
            // `self.device` for this scope, so `raw_device()` stays valid
            // across `GetAdapterLuid`.
            let hal_device = unsafe { self.device.as_hal::<wgpu::hal::api::Dx12>()? };
            let luid = unsafe { hal_device.raw_device().GetAdapterLuid() };
            Some(AdapterLuid::new(luid.HighPart, luid.LowPart))
        }
        #[cfg(not(target_os = "windows"))]
        {
            None
        }
    }

    /// Raw DXGI enumeration index of the active DirectX 12 hardware adapter,
    /// or `None` on non-DX12 backends, software/WARP adapters, non-Windows
    /// platforms, or if DXGI enumeration fails.
    pub fn dxgi_adapter_index(&self) -> Option<u32> {
        #[cfg(target_os = "windows")]
        {
            if self.is_software_adapter() {
                return None;
            }
            let luid = self.dx12_adapter_luid()?;
            match crate::d3d11::dxgi_adapter_index_for_luid(luid) {
                Ok(Some(idx)) => Some(idx),
                Ok(None) => {
                    log::warn!("No hardware DXGI adapter matches DX12 LUID {luid}");
                    None
                }
                Err(err) => {
                    log::warn!("DXGI adapter enumeration failed for DX12 LUID {luid}: {err}");
                    None
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            None
        }
    }

    /// Whether this GPU context matches the default CUDA device for Linux CUDA/Vulkan zero-copy.
    pub fn supports_cuda_zero_copy(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            match crate::vulkan::require_matching_cuda_device(self) {
                Ok(()) => true,
                Err(error) => {
                    log::info!("CUDA zero-copy unavailable: {error}");
                    false
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Whether the underlying `wgpu::Device` has reported device loss or destruction.
    ///
    /// Callers holding mapped staging buffers check this before reading back so a
    /// map callback that completed right before device loss does not dereference
    /// destroyed GPU buffers.
    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    /// Whether this GPU context supports Linux Vulkan DMA-BUF import with explicit DRM format modifiers.
    pub fn supports_dmabuf_zero_copy(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            crate::dmabuf::supports_drm_modifier_import(self)
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Whether this GPU context supports any zero-copy decode path.
    ///
    /// On Linux, returns `true` when either CUDA/Vulkan device matching or
    /// Vulkan DMA-BUF DRM-modifier import is available. Other platforms require
    /// their native backend. Per-source format and modifier compatibility is
    /// validated when opening a source.
    pub fn supports_zero_copy(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.supports_cuda_zero_copy() || self.supports_dmabuf_zero_copy()
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            self.is_metal()
        }
        #[cfg(target_os = "windows")]
        {
            self.is_dx12() && !self.is_software_adapter()
        }
        #[cfg(not(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "ios",
            target_os = "windows"
        )))]
        {
            false
        }
    }

    /// Access the wgpu instance that selected this context's adapter.
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    /// Access the wgpu adapter that created this context's device.
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    /// Access the wgpu device handle.
    ///
    /// Windowed consumers need this for surface configuration.
    /// Headless consumers should not need direct device access.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Access the wgpu command queue.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
}

/// Advertised Linux Vulkan DMA-BUF device extension capabilities.
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy)]
struct DmaBufExtensionSupport {
    has_fd: bool,
    has_dmabuf: bool,
    has_foreign: bool,
    has_modifier: bool,
    needs_format_list: bool,
    has_format_list: bool,
}

/// Select the Linux Vulkan DMA-BUF device extensions to enable during HAL open.
///
/// Decouples `VK_EXT_queue_family_foreign` (needed by all DMA-BUF imports,
/// including Jetson NVMM drivers without DRM format modifiers) from
/// `VK_EXT_image_drm_format_modifier`.
#[cfg(target_os = "linux")]
fn select_dmabuf_device_extensions(
    support: DmaBufExtensionSupport,
) -> Option<Vec<&'static std::ffi::CStr>> {
    let modifier_ready =
        support.has_modifier && (!support.needs_format_list || support.has_format_list);
    if !(support.has_fd && support.has_dmabuf && (support.has_foreign || modifier_ready)) {
        return None;
    }

    let mut extra = vec![
        ash::khr::external_memory_fd::NAME,
        ash::ext::external_memory_dma_buf::NAME,
    ];
    if support.has_foreign {
        extra.push(ash::ext::queue_family_foreign::NAME);
    }
    if modifier_ready {
        extra.push(ash::ext::image_drm_format_modifier::NAME);
        if support.has_format_list {
            extra.push(ash::khr::image_format_list::NAME);
        }
    }
    Some(extra)
}

/// Block until a specific GPU queue submission completes.
///
/// Preferred over device-wide `wait_for_reads` when the caller has the exact
/// `SubmissionIndex` covering external-memory reads or ownership release,
/// avoiding stalls on unrelated downstream GPU work and rejecting lost devices.
#[cfg(target_os = "linux")]
pub fn wait_for_submission(
    gpu: &GpuContext,
    submission: wgpu::SubmissionIndex,
) -> Result<(), String> {
    if gpu.is_device_lost() {
        return Err("GPU device lost before submission completion".into());
    }
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .map_err(|error| format!("GPU submission completion: {error}"))?;
    if gpu.is_device_lost() {
        return Err("GPU device lost during submission completion".into());
    }
    Ok(())
}

/// Block until all GPU work submitted before this call completes.
///
/// Used before recycling externally-written native camera memory (Linux
/// CUDA/DMA-BUF) so producers cannot overwrite surfaces while wgpu reads
/// are still in flight.
#[cfg(target_os = "linux")]
pub fn wait_for_reads(device: &wgpu::Device) -> Result<(), String> {
    // No index means the most recent submission at the start of this poll,
    // which includes all reads submitted before the worker received the frame.
    match device.poll(wgpu::PollType::wait_indefinitely()) {
        Ok(_) => Ok(()),
        Err(error) => {
            // There is no index or timeout to reject. Do not recycle camera
            // memory on an unexpected backend failure before proving completion.
            while let Err(retry) = device.poll(wgpu::PollType::wait_indefinitely()) {
                log::error!("GPU completion failed: {retry}");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(format!("GPU submission completion: {error}"))
        }
    }
}

fn format_selected_gpu(info: &wgpu::AdapterInfo) -> String {
    let driver = match (info.driver.trim(), info.driver_info.trim()) {
        ("", "") => "unknown".to_string(),
        (d, "") => d.to_string(),
        ("", di) => di.to_string(),
        (d, di) => format!("{d} {di}"),
    };
    format!(
        "Selected GPU: {} ({:?}, {:?}, vendor=0x{:04x}, device=0x{:04x}, driver={driver})",
        info.name, info.backend, info.device_type, info.vendor, info.device,
    )
}

/// Select wgpu device allocator memory hints for the adapter type.
///
/// Integrated GPUs share system RAM, so [`wgpu::MemoryHints::MemoryUsage`]
/// prevents `gpu-allocator` from pre-reserving multi-GB blocks during 4K/8K
/// stitching while discrete GPUs keep [`wgpu::MemoryHints::Performance`].
fn device_memory_hints(device_type: wgpu::DeviceType) -> wgpu::MemoryHints {
    match device_type {
        wgpu::DeviceType::IntegratedGpu => wgpu::MemoryHints::MemoryUsage,
        _ => wgpu::MemoryHints::Performance,
    }
}

/// Enable only optional features supported by the adapter: video plane
/// formats (native P010 on Windows D3D11VA; 16-bit planes elsewhere) and,
/// in `profiling` builds, hardware timestamp queries for GPU pass profiling.
fn video_texture_features(supported: wgpu::Features) -> wgpu::Features {
    let features = wgpu::Features::TEXTURE_FORMAT_16BIT_NORM | wgpu::Features::TEXTURE_FORMAT_NV12;
    #[cfg(target_os = "windows")]
    let features = features | wgpu::Features::TEXTURE_FORMAT_P010;
    #[cfg(feature = "profiling")]
    let features = features | wgpu::Features::TIMESTAMP_QUERY;
    supported & features
}

/// Build the default device limits requested from an adapter.
///
/// Starts from `downlevel_defaults()` with the adapter's texture resolution
/// limits and raises `max_storage_buffer_binding_size` to what the adapter
/// supports so 8K P010 output buffers (8192x8192x3 = 192 MiB) fit whenever
/// available, while clamping every field to `supported`.
fn default_device_limits(supported: &wgpu::Limits) -> wgpu::Limits {
    let mut limits = wgpu::Limits::downlevel_defaults().using_resolution(supported.clone());
    limits.max_storage_buffer_binding_size = supported.max_storage_buffer_binding_size;
    clamp_limits(&limits, supported)
}

/// Clamp each limit field to what the adapter actually supports.
///
/// For "more is better" limits (max_*), takes the minimum of desired and
/// supported. For "less is better" limits (min_*), takes the maximum.
fn clamp_limits(desired: &wgpu::Limits, supported: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_texture_dimension_1d: desired
            .max_texture_dimension_1d
            .min(supported.max_texture_dimension_1d),
        max_texture_dimension_2d: desired
            .max_texture_dimension_2d
            .min(supported.max_texture_dimension_2d),
        max_texture_dimension_3d: desired
            .max_texture_dimension_3d
            .min(supported.max_texture_dimension_3d),
        max_texture_array_layers: desired
            .max_texture_array_layers
            .min(supported.max_texture_array_layers),
        max_bind_groups: desired.max_bind_groups.min(supported.max_bind_groups),
        max_bindings_per_bind_group: desired
            .max_bindings_per_bind_group
            .min(supported.max_bindings_per_bind_group),
        max_dynamic_uniform_buffers_per_pipeline_layout: desired
            .max_dynamic_uniform_buffers_per_pipeline_layout
            .min(supported.max_dynamic_uniform_buffers_per_pipeline_layout),
        max_dynamic_storage_buffers_per_pipeline_layout: desired
            .max_dynamic_storage_buffers_per_pipeline_layout
            .min(supported.max_dynamic_storage_buffers_per_pipeline_layout),
        max_sampled_textures_per_shader_stage: desired
            .max_sampled_textures_per_shader_stage
            .min(supported.max_sampled_textures_per_shader_stage),
        max_samplers_per_shader_stage: desired
            .max_samplers_per_shader_stage
            .min(supported.max_samplers_per_shader_stage),
        max_storage_buffers_per_shader_stage: desired
            .max_storage_buffers_per_shader_stage
            .min(supported.max_storage_buffers_per_shader_stage),
        max_storage_textures_per_shader_stage: desired
            .max_storage_textures_per_shader_stage
            .min(supported.max_storage_textures_per_shader_stage),
        max_uniform_buffers_per_shader_stage: desired
            .max_uniform_buffers_per_shader_stage
            .min(supported.max_uniform_buffers_per_shader_stage),
        max_uniform_buffer_binding_size: desired
            .max_uniform_buffer_binding_size
            .min(supported.max_uniform_buffer_binding_size),
        max_storage_buffer_binding_size: desired
            .max_storage_buffer_binding_size
            .min(supported.max_storage_buffer_binding_size),
        max_vertex_buffers: desired.max_vertex_buffers.min(supported.max_vertex_buffers),
        max_vertex_attributes: desired
            .max_vertex_attributes
            .min(supported.max_vertex_attributes),
        max_vertex_buffer_array_stride: desired
            .max_vertex_buffer_array_stride
            .min(supported.max_vertex_buffer_array_stride),
        max_inter_stage_shader_components: desired
            .max_inter_stage_shader_components
            .min(supported.max_inter_stage_shader_components),
        max_color_attachments: desired
            .max_color_attachments
            .min(supported.max_color_attachments),
        max_color_attachment_bytes_per_sample: desired
            .max_color_attachment_bytes_per_sample
            .min(supported.max_color_attachment_bytes_per_sample),
        max_compute_workgroup_storage_size: desired
            .max_compute_workgroup_storage_size
            .min(supported.max_compute_workgroup_storage_size),
        max_compute_invocations_per_workgroup: desired
            .max_compute_invocations_per_workgroup
            .min(supported.max_compute_invocations_per_workgroup),
        max_compute_workgroup_size_x: desired
            .max_compute_workgroup_size_x
            .min(supported.max_compute_workgroup_size_x),
        max_compute_workgroup_size_y: desired
            .max_compute_workgroup_size_y
            .min(supported.max_compute_workgroup_size_y),
        max_compute_workgroup_size_z: desired
            .max_compute_workgroup_size_z
            .min(supported.max_compute_workgroup_size_z),
        max_compute_workgroups_per_dimension: desired
            .max_compute_workgroups_per_dimension
            .min(supported.max_compute_workgroups_per_dimension),
        max_buffer_size: desired.max_buffer_size.min(supported.max_buffer_size),
        // "less is better" limits: take the max (stricter alignment)
        min_uniform_buffer_offset_alignment: desired
            .min_uniform_buffer_offset_alignment
            .max(supported.min_uniform_buffer_offset_alignment),
        min_storage_buffer_offset_alignment: desired
            .min_storage_buffer_offset_alignment
            .max(supported.min_storage_buffer_offset_alignment),
        // Copy remaining fields from desired (zero-default features like mesh shaders, RT)
        ..*desired
    }
}

/// Snapshot of macOS Mach `vm_statistics64` page counters and physical RAM size.
#[cfg(any(target_os = "macos", target_os = "ios", test))]
#[derive(Debug, Clone, Copy)]
struct MacosVmSample {
    free_count: u32,
    speculative_count: u32,
    external_page_count: u32,
    purgeable_count: u32,
    internal_page_count: u32,
    wire_count: u32,
    compressor_page_count: u32,
    page_size: u64,
    host_total: u64,
}

/// Compute conservatively reclaimable host memory in bytes from a macOS
/// `vm_statistics64` sample.
///
/// Counts truly free pages (`free_count - speculative_count`, since XNU nests
/// speculative readahead inside `free_count`) plus clean file-backed cache
/// (`external_page_count`) and volatile discardable pages (`purgeable_count`),
/// capped at `host_total - (app + wired + compressed)`. Active/inactive
/// anonymous app memory, wired kernel/driver memory, and compressed pages are
/// excluded so lookahead retention does not induce compressor thrashing.
#[cfg(any(target_os = "macos", target_os = "ios", test))]
fn macos_vm_available_bytes(sample: MacosVmSample) -> u64 {
    let free_pages =
        u64::from(sample.free_count).saturating_sub(u64::from(sample.speculative_count));
    let direct_avail = free_pages
        .saturating_add(u64::from(sample.external_page_count))
        .saturating_add(u64::from(sample.purgeable_count))
        .saturating_mul(sample.page_size);

    let app_pages =
        u64::from(sample.internal_page_count).saturating_sub(u64::from(sample.purgeable_count));
    let used_bytes = app_pages
        .saturating_add(u64::from(sample.wire_count))
        .saturating_add(u64::from(sample.compressor_page_count))
        .saturating_mul(sample.page_size);
    let unused_ram = sample.host_total.saturating_sub(used_bytes);

    direct_avail.min(unused_ram)
}

/// Query `(available, total)` host physical memory in bytes on macOS/iOS via
/// `sysctl(CTL_HW, HW_MEMSIZE)` and Mach `host_statistics64(HOST_VM_INFO64)`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn macos_host_memory() -> Option<(u64, u64)> {
    unsafe extern "C" {
        fn mach_port_deallocate(
            task: libc::mach_port_t,
            name: libc::mach_port_t,
        ) -> libc::kern_return_t;
    }

    let mut host_total: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let mut mib = [libc::CTL_HW, libc::HW_MEMSIZE];
    // SAFETY: `mib` has 2 elements and `host_total` is a valid `u64` out-buffer of length `len`.
    let sysctl_ok = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            2,
            (&raw mut host_total).cast::<libc::c_void>(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        ) == 0
    };
    if !sysctl_ok || host_total == 0 {
        return None;
    }

    // SAFETY: `_SC_PAGESIZE` is a standard POSIX sysconf key.
    let page_size = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
    if page_size == 0 {
        return None;
    }

    let mut stat = std::mem::MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count: libc::mach_msg_type_number_t = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: `mach_host_self` returns a send right to the host name port.
    #[allow(deprecated)]
    let host = unsafe { libc::mach_host_self() };
    // SAFETY: `stat` points to zeroed `vm_statistics64` storage of `HOST_VM_INFO64_COUNT` integers.
    let kr = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            stat.as_mut_ptr().cast::<libc::integer_t>(),
            &raw mut count,
        )
    };
    // SAFETY: release the send right returned by `mach_host_self`.
    unsafe {
        #[allow(deprecated)]
        let task = libc::mach_task_self();
        let _ = mach_port_deallocate(task, host);
    }
    if kr != libc::KERN_SUCCESS {
        return None;
    }
    // SAFETY: `host_statistics64` returned `KERN_SUCCESS`, populating `stat`.
    let stat = unsafe { stat.assume_init() };
    let available = macos_vm_available_bytes(MacosVmSample {
        free_count: stat.free_count,
        speculative_count: stat.speculative_count,
        external_page_count: stat.external_page_count,
        purgeable_count: stat.purgeable_count,
        internal_page_count: stat.internal_page_count,
        wire_count: stat.wire_count,
        compressor_page_count: stat.compressor_page_count,
        page_size,
        host_total,
    });
    Some((available, host_total))
}

/// Query live host physical RAM and optional commit headroom on the current OS.
///
/// - **Linux:** reads `/proc/meminfo` (`MemAvailable`, `MemTotal`) and clamps
///   both against visible cgroup v2/v1 memory limits (returns `None` when
///   cgroup resolution fails so callers never silently ignore container caps).
/// - **Windows:** queries `GlobalMemoryStatusEx` (`ullAvailPhys` which already
///   includes standby/reclaimable pages, `ullTotalPhys`, and `ullAvailPageFile`
///   for commit headroom).
/// - **macOS/iOS:** uses `sysctl(HW_MEMSIZE)` and Mach `host_statistics64`.
pub fn query_host_memory() -> Option<HostMemory> {
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let (avail, total) = parse_proc_meminfo(&meminfo)?;
        let (available_bytes, total_bytes) =
            crate::cgroup::available_and_limit(avail, total).ok()?;
        return Some(HostMemory {
            available_bytes,
            total_bytes,
            commit_available_bytes: None,
        });
    }
    #[cfg(target_os = "windows")]
    {
        use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        // SAFETY: `status.dwLength` is initialized to `size_of::<MEMORYSTATUSEX>()`.
        unsafe { GlobalMemoryStatusEx(&mut status) }.ok()?;
        if status.ullTotalPhys == 0 {
            return None;
        }
        return Some(HostMemory {
            available_bytes: status.ullAvailPhys,
            total_bytes: status.ullTotalPhys,
            commit_available_bytes: Some(status.ullAvailPageFile),
        });
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let (available_bytes, total_bytes) = macos_host_memory()?;
        return Some(HostMemory {
            available_bytes,
            total_bytes,
            commit_available_bytes: None,
        });
    }
    #[allow(unreachable_code)]
    None
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_meminfo(contents: &str) -> Option<(u64, u64)> {
    let mut total_kib = None;
    let mut avail_kib = None;
    for line in contents.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let value = rest.split_whitespace().next()?.parse::<u64>().ok()?;
        match key {
            "MemTotal" => total_kib = Some(value),
            "MemAvailable" => avail_kib = Some(value),
            _ => {}
        }
        if total_kib.is_some() && avail_kib.is_some() {
            break;
        }
    }
    let total = total_kib?.checked_mul(1024)?;
    let avail = avail_kib?.checked_mul(1024)?;
    (total > 0).then_some((avail.min(total), total))
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// Acquire a shared GPU context, or `None` to skip the test unless
    /// `RECO_REQUIRE_GPU` is set.
    pub(crate) fn gpu_or_skip() -> Option<GpuContext> {
        static SHARED_GPU: std::sync::OnceLock<Result<GpuContext, GpuError>> =
            std::sync::OnceLock::new();
        match SHARED_GPU.get_or_init(GpuContext::new_blocking).clone() {
            Ok(gpu) => Some(gpu),
            Err(GpuError::NoAdapter | GpuError::AdapterRequest(_)) => {
                assert!(
                    std::env::var("RECO_REQUIRE_GPU").is_err(),
                    "RECO_REQUIRE_GPU is set but no GPU adapter was found"
                );
                None
            }
            Err(error) => panic!("gpu init: {error}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn gpu_context_retains_the_selected_adapter_and_device_features() {
        let Some(ctx) = test_support::gpu_or_skip() else {
            return;
        };
        assert_eq!(ctx.adapter_info, ctx.adapter().get_info());
        assert_eq!(
            ctx.device().features(),
            video_texture_features(ctx.adapter().features())
        );
        assert_eq!(
            ctx.device().limits().max_storage_buffer_binding_size,
            ctx.adapter().limits().max_storage_buffer_binding_size
        );

        let shared = ctx.clone();
        assert_eq!(shared.instance(), ctx.instance());
        assert_eq!(shared.adapter(), ctx.adapter());
        assert_eq!(shared.device(), ctx.device());
        assert_eq!(shared.queue(), ctx.queue());
    }

    #[test]
    fn default_device_limits_raise_storage_binding_and_clamp_to_adapter() {
        const P010_8K_BYTES: u32 = 8192 * 8192 * 3; // 192 MiB
        let downlevel = wgpu::Limits::downlevel_defaults();

        let large_adapter = wgpu::Limits {
            max_texture_dimension_2d: 16_384,
            max_storage_buffer_binding_size: 512 << 20,
            max_buffer_size: 1 << 30,
            ..downlevel.clone()
        };
        let raised = default_device_limits(&large_adapter);
        assert_eq!(raised.max_storage_buffer_binding_size, 512 << 20);
        assert!(raised.max_storage_buffer_binding_size >= P010_8K_BYTES);
        assert_eq!(raised.max_texture_dimension_2d, 16_384);
        assert_eq!(
            raised.max_uniform_buffer_binding_size,
            downlevel.max_uniform_buffer_binding_size
        );

        let small_adapter = wgpu::Limits {
            max_texture_dimension_2d: 4096,
            max_storage_buffer_binding_size: 64 << 20,
            max_buffer_size: 128 << 20,
            ..downlevel.clone()
        };
        let clamped_small = default_device_limits(&small_adapter);
        assert_eq!(clamped_small.max_storage_buffer_binding_size, 64 << 20);
        assert_eq!(clamped_small.max_buffer_size, 128 << 20);
        assert_eq!(clamped_small.max_texture_dimension_2d, 4096);

        let clamped_desired = clamp_limits(&large_adapter, &small_adapter);
        assert_eq!(clamped_desired.max_storage_buffer_binding_size, 64 << 20);
        assert_eq!(clamped_desired.max_buffer_size, 128 << 20);
    }

    #[test]
    fn video_texture_features_are_optional_and_platform_specific() {
        use wgpu::Features;

        assert_eq!(video_texture_features(Features::empty()), Features::empty());
        for feature in [
            Features::TEXTURE_FORMAT_16BIT_NORM,
            Features::TEXTURE_FORMAT_NV12,
        ] {
            assert_eq!(video_texture_features(feature), feature);
        }
        let expected_ts = if cfg!(feature = "profiling") {
            Features::TIMESTAMP_QUERY
        } else {
            Features::empty()
        };
        assert_eq!(
            video_texture_features(Features::TIMESTAMP_QUERY),
            expected_ts
        );
        let p010 = Features::TEXTURE_FORMAT_P010;
        let expected = if cfg!(target_os = "windows") {
            p010
        } else {
            Features::empty()
        };
        assert_eq!(
            video_texture_features(p010 | Features::PIPELINE_STATISTICS_QUERY),
            expected
        );
    }

    #[test]
    fn macos_vm_available_excludes_app_wired_compressed_and_speculative() {
        let page = 16_384u64; // Apple Silicon 16 KiB pages
        let total = 16 * GIB; // 1,048,576 pages

        // Typical 16 GiB Apple Silicon state:
        // free=180k (includes speculative=10k -> 170k truly free),
        // external=250k, purgeable=20k (subset of internal=320k -> 300k app),
        // wired=240k, compressor=60k.
        let typical = macos_vm_available_bytes(MacosVmSample {
            free_count: 180_000,
            speculative_count: 10_000,
            external_page_count: 250_000,
            purgeable_count: 20_000,
            internal_page_count: 320_000,
            wire_count: 240_000,
            compressor_page_count: 60_000,
            page_size: page,
            host_total: total,
        });
        assert_eq!(typical, (170_000 + 250_000 + 20_000) * page);

        // Compressor thrashing (issue #469 vm_stat): ~5k free, heavy compressor/wired.
        let thrashing = macos_vm_available_bytes(MacosVmSample {
            free_count: 5_000,
            speculative_count: 500,
            external_page_count: 10_000,
            purgeable_count: 1_000,
            internal_page_count: 500_000,
            wire_count: 250_000,
            compressor_page_count: 280_000,
            page_size: page,
            host_total: total,
        });
        assert_eq!(thrashing, (4_500 + 10_000 + 1_000) * page);
        assert!(thrashing < 512 * 1024 * 1024);

        // Non-atomic counter race: speculative_count > free_count and
        // purgeable_count > internal_page_count must saturate cleanly without underflow.
        let raced = macos_vm_available_bytes(MacosVmSample {
            free_count: 1_000,
            speculative_count: 5_000,
            external_page_count: 20_000,
            purgeable_count: 10_000,
            internal_page_count: 5_000,
            wire_count: 200_000,
            compressor_page_count: 0,
            page_size: page,
            host_total: total,
        });
        assert_eq!(raced, (20_000 + 10_000) * page);

        // When used pages exceed host_total, availability clamps to 0.
        let oversubscribed = macos_vm_available_bytes(MacosVmSample {
            free_count: 100_000,
            speculative_count: 0,
            external_page_count: 100_000,
            purgeable_count: 0,
            internal_page_count: 600_000,
            wire_count: 400_000,
            compressor_page_count: 200_000,
            page_size: page,
            host_total: total,
        });
        assert_eq!(oversubscribed, 0);
    }

    #[test]
    fn dxgi_adapter_luid_matching_selects_hardware_index_and_skips_software() {
        let igpu = AdapterLuid::new(0, 0x0001_0a2b);
        let dgpu = AdapterLuid::new(0, 0x0001_2c3d);
        let warp = AdapterLuid::new(0, 0x0001_9999);
        let neg_high = AdapterLuid::new(-1, 0xdead_beef);

        assert_eq!(format!("{dgpu}"), "0x0000000000012c3d");
        assert_eq!(format!("{neg_high}"), "0xffffffffdeadbeef");

        // Hybrid laptop layout: iGPU at index 0, discrete GPU at index 1, WARP at index 2.
        let hybrid = [
            DxgiAdapterEntry {
                index: 0,
                luid: igpu,
                is_software: false,
            },
            DxgiAdapterEntry {
                index: 1,
                luid: dgpu,
                is_software: false,
            },
            DxgiAdapterEntry {
                index: 2,
                luid: warp,
                is_software: true,
            },
        ];
        assert_eq!(find_dxgi_adapter_index_by_luid(&hybrid, igpu), Some(0));
        assert_eq!(find_dxgi_adapter_index_by_luid(&hybrid, dgpu), Some(1));
        assert_eq!(find_dxgi_adapter_index_by_luid(&hybrid, warp), None);
        assert_eq!(find_dxgi_adapter_index_by_luid(&hybrid, neg_high), None);

        // Even if a software entry appears before a hardware adapter, preserve the raw DXGI index.
        let sw_first = [
            DxgiAdapterEntry {
                index: 0,
                luid: warp,
                is_software: true,
            },
            DxgiAdapterEntry {
                index: 1,
                luid: neg_high,
                is_software: false,
            },
        ];
        assert_eq!(
            find_dxgi_adapter_index_by_luid(&sw_first, neg_high),
            Some(1)
        );
        assert_eq!(find_dxgi_adapter_index_by_luid(&sw_first, warp), None);
        assert_eq!(find_dxgi_adapter_index_by_luid(&[], dgpu), None);
    }

    #[test]
    fn dxgi_adapter_index_matches_backend_and_platform() {
        let Some(gpu) = test_support::gpu_or_skip() else {
            return;
        };
        #[cfg(not(target_os = "windows"))]
        assert_eq!(gpu.dxgi_adapter_index(), None);
        #[cfg(target_os = "windows")]
        {
            if !gpu.is_dx12() || gpu.is_software_adapter() {
                assert_eq!(gpu.dxgi_adapter_index(), None);
            } else {
                let luid = gpu
                    .dx12_adapter_luid()
                    .expect("DX12 hardware context must report adapter LUID");
                let expected =
                    crate::d3d11::dxgi_adapter_index_for_luid(luid).expect("DXGI enumeration");
                assert_eq!(gpu.dxgi_adapter_index(), expected);
                assert!(expected.is_some());
            }
        }
    }

    #[test]
    fn device_memory_hints_prefers_memory_usage_only_for_integrated_gpus() {
        assert!(matches!(
            device_memory_hints(wgpu::DeviceType::IntegratedGpu),
            wgpu::MemoryHints::MemoryUsage
        ));
        for device_type in [
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::Cpu,
            wgpu::DeviceType::VirtualGpu,
            wgpu::DeviceType::Other,
        ] {
            assert!(
                matches!(
                    device_memory_hints(device_type),
                    wgpu::MemoryHints::Performance
                ),
                "unexpected memory hints for {device_type:?}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dmabuf_device_extension_selection_decouples_foreign_queue_from_modifiers() {
        let fd = ash::khr::external_memory_fd::NAME;
        let dmabuf = ash::ext::external_memory_dma_buf::NAME;
        let foreign = ash::ext::queue_family_foreign::NAME;
        let modifier = ash::ext::image_drm_format_modifier::NAME;
        let format_list = ash::khr::image_format_list::NAME;

        // Foreign queue without DRM modifiers (e.g. Jetson NVMM): still opens HAL with foreign queue.
        assert_eq!(
            select_dmabuf_device_extensions(DmaBufExtensionSupport {
                has_fd: true,
                has_dmabuf: true,
                has_foreign: true,
                has_modifier: false,
                needs_format_list: false,
                has_format_list: true,
            }),
            Some(vec![fd, dmabuf, foreign])
        );

        // DRM modifiers without foreign queue: opens HAL with modifier extensions only.
        assert_eq!(
            select_dmabuf_device_extensions(DmaBufExtensionSupport {
                has_fd: true,
                has_dmabuf: true,
                has_foreign: false,
                has_modifier: true,
                needs_format_list: false,
                has_format_list: false,
            }),
            Some(vec![fd, dmabuf, modifier])
        );
        assert_eq!(
            select_dmabuf_device_extensions(DmaBufExtensionSupport {
                has_fd: true,
                has_dmabuf: true,
                has_foreign: false,
                has_modifier: true,
                needs_format_list: true,
                has_format_list: true,
            }),
            Some(vec![fd, dmabuf, modifier, format_list])
        );
        assert_eq!(
            select_dmabuf_device_extensions(DmaBufExtensionSupport {
                has_fd: true,
                has_dmabuf: true,
                has_foreign: false,
                has_modifier: true,
                needs_format_list: true,
                has_format_list: false,
            }),
            None
        );

        // Both foreign queue and DRM modifiers: enables all supported extensions.
        assert_eq!(
            select_dmabuf_device_extensions(DmaBufExtensionSupport {
                has_fd: true,
                has_dmabuf: true,
                has_foreign: true,
                has_modifier: true,
                needs_format_list: false,
                has_format_list: true,
            }),
            Some(vec![fd, dmabuf, foreign, modifier, format_list])
        );
        // Vulkan < 1.2 without image_format_list still enables foreign queue when available.
        assert_eq!(
            select_dmabuf_device_extensions(DmaBufExtensionSupport {
                has_fd: true,
                has_dmabuf: true,
                has_foreign: true,
                has_modifier: true,
                needs_format_list: true,
                has_format_list: false,
            }),
            Some(vec![fd, dmabuf, foreign])
        );

        // Missing base extensions or neither foreign nor modifier: falls back to default device open.
        for support in [
            DmaBufExtensionSupport {
                has_fd: false,
                has_dmabuf: true,
                has_foreign: true,
                has_modifier: true,
                needs_format_list: false,
                has_format_list: true,
            },
            DmaBufExtensionSupport {
                has_fd: true,
                has_dmabuf: false,
                has_foreign: true,
                has_modifier: true,
                needs_format_list: false,
                has_format_list: true,
            },
            DmaBufExtensionSupport {
                has_fd: true,
                has_dmabuf: true,
                has_foreign: false,
                has_modifier: false,
                needs_format_list: false,
                has_format_list: true,
            },
        ] {
            assert_eq!(select_dmabuf_device_extensions(support), None);
        }
    }

    #[test]
    fn format_selected_gpu_includes_device_type_ids_and_driver() {
        let mut info = wgpu::AdapterInfo {
            name: "NVIDIA GeForce RTX 5070".to_string(),
            vendor: 0x10de,
            device: 0x00a1,
            device_type: wgpu::DeviceType::DiscreteGpu,
            driver: "NVIDIA".to_string(),
            driver_info: "570.124.04".to_string(),
            backend: wgpu::Backend::Vulkan,
            device_pci_bus_id: String::new(),
            subgroup_min_size: 32,
            subgroup_max_size: 32,
            transient_saves_memory: false,
        };
        assert_eq!(
            format_selected_gpu(&info),
            "Selected GPU: NVIDIA GeForce RTX 5070 (Vulkan, DiscreteGpu, vendor=0x10de, device=0x00a1, driver=NVIDIA 570.124.04)"
        );

        info.driver_info.clear();
        assert_eq!(
            format_selected_gpu(&info),
            "Selected GPU: NVIDIA GeForce RTX 5070 (Vulkan, DiscreteGpu, vendor=0x10de, device=0x00a1, driver=NVIDIA)"
        );

        info.driver.clear();
        info.driver_info = "24.2.1".to_string();
        assert_eq!(
            format_selected_gpu(&info),
            "Selected GPU: NVIDIA GeForce RTX 5070 (Vulkan, DiscreteGpu, vendor=0x10de, device=0x00a1, driver=24.2.1)"
        );

        info.driver_info.clear();
        assert_eq!(
            format_selected_gpu(&info),
            "Selected GPU: NVIDIA GeForce RTX 5070 (Vulkan, DiscreteGpu, vendor=0x10de, device=0x00a1, driver=unknown)"
        );
    }

    #[test]
    fn parse_proc_meminfo_extracts_total_and_available_bytes() {
        let sample = "\
MemTotal:       16384000 kB
MemFree:         2048000 kB
MemAvailable:    8192000 kB
";
        assert_eq!(
            parse_proc_meminfo(sample),
            Some((8_192_000 * 1024, 16_384_000 * 1024))
        );
        assert_eq!(
            parse_proc_meminfo("MemTotal: 1000 kB\nMemAvailable: 2000 kB\n"),
            Some((1000 * 1024, 1000 * 1024))
        );
        assert_eq!(
            parse_proc_meminfo("MemTotal: 0 kB\nMemAvailable: 0 kB\n"),
            None
        );
        assert_eq!(parse_proc_meminfo("MemFree: 1000 kB\n"), None);
    }
}
