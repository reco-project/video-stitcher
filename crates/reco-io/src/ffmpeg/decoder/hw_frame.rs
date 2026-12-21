//! Hardware-accelerated frame wrappers, shared hardware device management,
//! and hwaccel probing/setup.

use super::{DecodeBackend, DecodeError, ffmpeg};
use ffmpeg::ffi;
use ffmpeg::util::frame::video::Video as VideoFrame;
use std::ptr;
#[cfg(target_os = "windows")]
use std::sync::{Arc, Mutex};

/// A decoded NV12 or P010 frame still in CUDA device memory.
///
/// Owns a reference to the decoded allocation so its CUDA pointers remain valid
/// across subsequent decode calls and decoder destruction until dropped.
#[cfg(feature = "gpu")]
pub struct GpuFrame {
    /// CUDA device pointer to the Y (luma) plane.
    pub y_ptr: u64,
    /// CUDA device pointer to the UV (chroma) plane (NV12/P010 interleaved).
    pub uv_ptr: u64,
    /// Row stride (pitch) of the Y plane in bytes.
    pub y_pitch: usize,
    /// Row stride (pitch) of the UV plane in bytes.
    pub uv_pitch: usize,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Presentation timestamp in microseconds.
    pub timestamp_us: i64,
    /// GPU pixel format (NV12 or P010).
    pub pixel_format: reco_core::render::renderer::GpuPixelFormat,
    pub(super) _owner: VideoFrame,
}

/// A decoded frame from VideoToolbox holding a retained `CVPixelBufferRef`.
#[cfg(all(target_os = "macos", feature = "gpu"))]
pub struct VtFrame {
    /// Retained `CVPixelBufferRef` from the decoded AVFrame (`frame->data[3]`).
    pub pixel_buffer: reco_interop::metal::RetainedCVPixelBuffer,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Presentation timestamp in microseconds.
    pub timestamp_us: i64,
}

/// A decoded D3D11VA texture-array slice with a retained `AVFrame` pin.
#[cfg(all(target_os = "windows", feature = "gpu"))]
pub struct D3d11Frame {
    /// Pointer to the D3D11VA decode pool texture (`ID3D11Texture2D*`).
    pub texture: *mut std::ffi::c_void,
    /// Array slice index within the pool texture.
    pub array_slice: usize,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Presentation timestamp in microseconds.
    pub timestamp_us: i64,
    /// Cloned AVFrame pinning the texture slice in the decode pool.
    pub(super) _frame_ref: *mut ffi::AVFrame,
}

#[cfg(all(target_os = "windows", feature = "gpu"))]
impl Drop for D3d11Frame {
    fn drop(&mut self) {
        if !self._frame_ref.is_null() {
            // SAFETY: `_frame_ref` was created by `av_frame_clone` and is exclusively owned here.
            unsafe { ffi::av_frame_free(&mut self._frame_ref) };
        }
    }
}

// SAFETY: The cloned AVFrame and its texture slice are refcounted across threads.
#[cfg(all(target_os = "windows", feature = "gpu"))]
unsafe impl Send for D3d11Frame {}

/// A decoded VAAPI frame exported as a `DRM_PRIME_2` DMA-BUF descriptor.
#[cfg(all(target_os = "linux", feature = "gpu"))]
pub struct VaapiFrame {
    /// Retained DMA-BUF frame descriptor and mapped `AVFrame` owner.
    pub frame: reco_core::source::DmaBufFrame,
    /// Presentation timestamp in microseconds.
    pub timestamp_us: i64,
}

/// Unified hardware-resident decoded frame returned by [`super::VideoDecoder::next_hw_frame`].
#[cfg(feature = "gpu")]
pub enum HwFrame {
    /// NVDEC CUDA device-memory NV12/P010 frame.
    Cuda(GpuFrame),
    /// Linux VAAPI `DRM_PRIME_2` DMA-BUF NV12/P010 frame.
    #[cfg(target_os = "linux")]
    Vaapi(VaapiFrame),
    /// Windows D3D11VA texture-array slice with retained AVFrame reference.
    #[cfg(target_os = "windows")]
    D3d11(D3d11Frame),
    /// macOS VideoToolbox retained `CVPixelBuffer`.
    #[cfg(target_os = "macos")]
    VideoToolbox(VtFrame),
}

#[cfg(feature = "gpu")]
impl HwFrame {
    /// Frame width in pixels.
    pub fn width(&self) -> u32 {
        match self {
            Self::Cuda(f) => f.width,
            #[cfg(target_os = "linux")]
            Self::Vaapi(f) => f.frame.info().width,
            #[cfg(target_os = "windows")]
            Self::D3d11(f) => f.width,
            #[cfg(target_os = "macos")]
            Self::VideoToolbox(f) => f.width,
        }
    }

    /// Frame height in pixels.
    pub fn height(&self) -> u32 {
        match self {
            Self::Cuda(f) => f.height,
            #[cfg(target_os = "linux")]
            Self::Vaapi(f) => f.frame.info().height,
            #[cfg(target_os = "windows")]
            Self::D3d11(f) => f.height,
            #[cfg(target_os = "macos")]
            Self::VideoToolbox(f) => f.height,
        }
    }

    /// Presentation timestamp in microseconds.
    pub fn timestamp_us(&self) -> i64 {
        match self {
            Self::Cuda(f) => f.timestamp_us,
            #[cfg(target_os = "linux")]
            Self::Vaapi(f) => f.timestamp_us,
            #[cfg(target_os = "windows")]
            Self::D3d11(f) => f.timestamp_us,
            #[cfg(target_os = "macos")]
            Self::VideoToolbox(f) => f.timestamp_us,
        }
    }

    /// Extract the inner [`GpuFrame`] if this is a CUDA frame.
    pub fn into_cuda(self) -> Option<GpuFrame> {
        match self {
            Self::Cuda(frame) => Some(frame),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }
}

pub(super) fn is_hw_frame(frame: &VideoFrame) -> bool {
    // SAFETY: `frame` wraps a live `AVFrame` managed by ffmpeg-next.
    unsafe { !(*frame.as_ptr()).hw_frames_ctx.is_null() }
}

/// Pre-created hardware device shared across cameras and chained segments.
pub struct SharedHwDevice {
    device_ref: *mut ffi::AVBufferRef,
    backend: DecodeBackend,
    #[cfg(target_os = "windows")]
    pub(super) decoder_init: Arc<Mutex<()>>,
}

// SAFETY: The underlying AVBufferRef is refcounted and the device is thread-safe
// (CUDA) or serialized via ID3D11Multithread / `decoder_init`.
unsafe impl Send for SharedHwDevice {}

impl SharedHwDevice {
    /// Create a new owned reference for another decoder.
    pub fn try_clone(&self) -> Result<Self, DecodeError> {
        // SAFETY: `self.device_ref` is a valid refcounted `AVBufferRef`.
        let cloned = unsafe { ffi::av_buffer_ref(self.device_ref) };
        if cloned.is_null() {
            return Err(DecodeError::Ffmpeg(
                "failed to clone shared hardware device context (av_buffer_ref returned null)"
                    .into(),
            ));
        }
        Ok(Self {
            device_ref: cloned,
            backend: self.backend,
            #[cfg(target_os = "windows")]
            decoder_init: Arc::clone(&self.decoder_init),
        })
    }

    /// Wrap an existing refcounted hardware device context for segment reuse.
    pub(super) fn from_device_ref(
        device_ref: *mut ffi::AVBufferRef,
        backend: DecodeBackend,
    ) -> Option<Self> {
        if device_ref.is_null() {
            return None;
        }
        // SAFETY: `device_ref` is a valid refcounted `AVBufferRef`.
        let owned = unsafe { ffi::av_buffer_ref(device_ref) };
        (!owned.is_null()).then(|| Self {
            device_ref: owned,
            backend,
            #[cfg(target_os = "windows")]
            decoder_init: Arc::new(Mutex::new(())),
        })
    }

    /// The decode backend this device supports.
    pub fn backend(&self) -> DecodeBackend {
        self.backend
    }

    /// Retained COM handle to the `ID3D11Device` owned by this shared D3D11VA hardware
    /// device context, allowing lookahead staging textures to be allocated upfront before frame 0.
    #[cfg(all(feature = "gpu", target_os = "windows"))]
    pub(crate) fn d3d11_device(&self) -> Option<reco_core::source::RetainedD3d11Device> {
        if self.backend != DecodeBackend::D3d11va {
            return None;
        }
        retained_d3d11_device_from_ref(self.device_ref)
    }
}

#[cfg(all(feature = "gpu", target_os = "windows"))]
pub(super) fn retained_d3d11_device_from_ref(
    device_ref: *mut ffi::AVBufferRef,
) -> Option<reco_core::source::RetainedD3d11Device> {
    if device_ref.is_null() {
        return None;
    }
    // SAFETY: `device_ref` is a live `AVBufferRef` wrapping an `AVHWDeviceContext`
    // whose `hwctx` points to FFmpeg's `AVD3D11VADeviceContext` (`ID3D11Device *device`
    // is its first field at offset 0).
    unsafe {
        let ctx = (*device_ref).data as *const ffi::AVHWDeviceContext;
        if ctx.is_null()
            || (*ctx).type_ != ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_D3D11VA
            || (*ctx).hwctx.is_null()
        {
            return None;
        }
        let raw_device = *((*ctx).hwctx as *const *mut std::ffi::c_void);
        reco_core::source::RetainedD3d11Device::from_raw(raw_device)
    }
}

impl Drop for SharedHwDevice {
    fn drop(&mut self) {
        if !self.device_ref.is_null() {
            // SAFETY: `self.device_ref` is an owned reference released once on drop.
            unsafe { ffi::av_buffer_unref(&mut self.device_ref) };
        }
    }
}

fn create_hw_device_ctx(
    hw_type: ffi::AVHWDeviceType,
    device: Option<&str>,
) -> Result<*mut ffi::AVBufferRef, ffmpeg::Error> {
    let c_device = match device {
        Some(dev) => Some(
            std::ffi::CString::new(dev)
                .map_err(|_| ffmpeg::Error::from(ffi::AVERROR(ffi::EINVAL)))?,
        ),
        None => None,
    };
    let mut device_ref: *mut ffi::AVBufferRef = ptr::null_mut();
    // SAFETY: `device_ref` is a valid out-pointer; `c_device` (when present) is
    // NUL-terminated and outlives the call.
    let ret = unsafe {
        ffi::av_hwdevice_ctx_create(
            &mut device_ref,
            hw_type,
            c_device.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            ptr::null_mut(),
            0,
        )
    };
    if ret >= 0 {
        return Ok(device_ref);
    }

    #[cfg(target_os = "linux")]
    if device.is_none() && hw_type == ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI {
        for path in drm_render_nodes() {
            let Ok(c_path) = std::ffi::CString::new(path.to_string_lossy().as_bytes()) else {
                continue;
            };
            let mut candidate: *mut ffi::AVBufferRef = ptr::null_mut();
            // SAFETY: `candidate` is a valid out-pointer and `c_path` is NUL-terminated.
            let node_ret = unsafe {
                ffi::av_hwdevice_ctx_create(
                    &mut candidate,
                    hw_type,
                    c_path.as_ptr(),
                    ptr::null_mut(),
                    0,
                )
            };
            if node_ret >= 0 {
                log::debug!("VAAPI initialized on DRM render node {}", path.display());
                return Ok(candidate);
            }
        }
    }
    Err(ffmpeg::Error::from(ret))
}

#[cfg(target_os = "linux")]
fn drm_render_nodes() -> Vec<std::path::PathBuf> {
    let Ok(entries) = std::fs::read_dir("/dev/dri") else {
        return Vec::new();
    };
    let mut nodes: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("renderD"))
        })
        .collect();
    nodes.sort();
    nodes
}

/// Create a shared hardware device for a specific decode backend, or `None` if unavailable.
pub(crate) fn create_shared_hw_device_for_backend(
    backend: DecodeBackend,
) -> Option<SharedHwDevice> {
    let spec = super::catalog::decode_path_for_current_platform(backend)?;
    let device_ref = create_hw_device_ctx(spec.hw_device_type, None).ok()?;
    log::info!("Shared hw device created: {}", spec.backend);
    Some(SharedHwDevice {
        device_ref,
        backend: spec.backend,
        #[cfg(target_os = "windows")]
        decoder_init: Arc::new(Mutex::new(())),
    })
}

/// Create a shared hardware device for multi-decoder use, or `None` if unavailable.
pub fn create_shared_hw_device() -> Option<SharedHwDevice> {
    for spec in super::catalog::current_platform_paths() {
        if let Ok(device_ref) = create_hw_device_ctx(spec.hw_device_type, None) {
            log::info!("Shared hw device created: {}", spec.backend);
            return Some(SharedHwDevice {
                device_ref,
                backend: spec.backend,
                #[cfg(target_os = "windows")]
                decoder_init: Arc::new(Mutex::new(())),
            });
        }
    }
    None
}

/// Create a shared Windows D3D11VA hardware device bound to the exact DXGI
/// adapter LUID of `gpu`, verifying the resulting `ID3D11Device` LUID before
/// returning.
///
/// Prevents cross-adapter `OpenSharedHandle` failures (`E_HANDLE / 0x80070006`)
/// on hybrid-graphics laptops where adapter 0 (iGPU) differs from `wgpu`'s
/// selected DX12 discrete GPU.
#[cfg(all(feature = "gpu", target_os = "windows"))]
pub(crate) fn create_shared_d3d11_hw_device_for_gpu(
    gpu: &reco_core::gpu::GpuContext,
) -> Result<SharedHwDevice, String> {
    let target_luid = gpu
        .dx12_adapter_luid()
        .ok_or_else(|| "active GPU is not DX12".to_string())?;
    let adapter_index = reco_interop::d3d11::dxgi_adapter_index_for_luid(target_luid)
        .map_err(|e| format!("DXGI adapter enumeration failed: {e}"))?
        .ok_or_else(|| {
            log::warn!(
                "No hardware DXGI adapter matches DX12 LUID {target_luid}; \
                 disabling D3D11VA zero-copy"
            );
            format!("no hardware DXGI adapter matches DX12 LUID {target_luid}")
        })?;
    let device_str = adapter_index.to_string();
    let device_ref = create_hw_device_ctx(
        ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_D3D11VA,
        Some(&device_str),
    )
    .map_err(|err| {
        format!(
            "D3D11VA device creation failed on DXGI adapter {adapter_index} \
             (LUID {target_luid}): {err}"
        )
    })?;
    let shared = SharedHwDevice {
        device_ref,
        backend: DecodeBackend::D3d11va,
        decoder_init: Arc::new(Mutex::new(())),
    };
    let retained = shared.d3d11_device().ok_or_else(|| {
        log::warn!(
            "D3D11VA device on DXGI adapter {adapter_index} did not expose a \
             thread-safe ID3D11Device; falling back to host delivery"
        );
        "shared D3D11VA device did not expose a thread-safe ID3D11Device".to_string()
    })?;
    let actual_luid = retained.adapter_luid().map_err(|e| {
        log::warn!("Failed to query D3D11VA adapter LUID: {e}");
        format!("failed to verify D3D11VA adapter LUID: {e}")
    })?;
    if actual_luid != target_luid {
        log::warn!(
            "D3D11VA device on DXGI adapter {adapter_index} landed on LUID {actual_luid}, \
             expected DX12 LUID {target_luid}; falling back to host delivery"
        );
        return Err(format!(
            "D3D11VA adapter LUID mismatch (got {actual_luid}, expected {target_luid})"
        ));
    }
    log::info!(
        "Shared hw device created: {} (DXGI adapter {}, LUID {})",
        shared.backend,
        adapter_index,
        actual_luid
    );
    Ok(shared)
}

pub(super) fn attach_shared_hw_device(
    context: &mut ffmpeg::codec::context::Context,
    shared: &SharedHwDevice,
) -> Result<(DecodeBackend, *mut ffi::AVBufferRef), DecodeError> {
    // SAFETY: `shared.device_ref` is valid and `context` owns a live `AVCodecContext`.
    let our_ref = unsafe { ffi::av_buffer_ref(shared.device_ref) };
    if our_ref.is_null() {
        return Err(DecodeError::Ffmpeg(
            "failed to retain shared hardware device context".into(),
        ));
    }
    let ctx_ref = unsafe { ffi::av_buffer_ref(shared.device_ref) };
    if ctx_ref.is_null() {
        let mut cleanup = our_ref;
        // SAFETY: `cleanup` is an owned reference created above.
        unsafe { ffi::av_buffer_unref(&mut cleanup) };
        return Err(DecodeError::Ffmpeg(
            "failed to attach shared hardware device context to decoder".into(),
        ));
    }
    unsafe { (*context.as_mut_ptr()).hw_device_ctx = ctx_ref };
    log::debug!(
        "Hardware decode attached: {} (shared device)",
        shared.backend
    );
    Ok((shared.backend, our_ref))
}

fn format_hw_decode_fallback_summary(failed_attempts: &[(DecodeBackend, String)]) -> String {
    failed_attempts
        .iter()
        .map(|(backend, err)| format!("{backend}: {err}"))
        .collect::<Vec<_>>()
        .join("; ")
}

/// Platform hints guiding hardware decoder selection to match the active GPU context.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HwDecodeTarget {
    /// DXGI adapter ordinal matching the active DX12 GPU on Windows.
    pub d3d11_adapter_index: Option<u32>,
    /// Skip CUDA on Linux hybrid NVIDIA+AMD/Intel systems when the active GPU is DMA-BUF-only.
    #[cfg(target_os = "linux")]
    pub skip_cuda: bool,
}

pub(super) fn try_hwaccel(
    context: &mut ffmpeg::codec::context::Context,
    hw_target: HwDecodeTarget,
) -> (DecodeBackend, *mut ffi::AVBufferRef) {
    #[cfg(not(target_os = "windows"))]
    let _ = hw_target.d3d11_adapter_index;
    let mut failed_attempts: Vec<(DecodeBackend, String)> = Vec::new();
    for spec in super::catalog::current_platform_paths() {
        #[cfg(target_os = "linux")]
        if hw_target.skip_cuda && spec.backend == DecodeBackend::Cuda {
            continue;
        }
        #[cfg(target_os = "windows")]
        if spec.hw_device_type == ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_D3D11VA
            && let Some(adapter_index) = hw_target.d3d11_adapter_index
        {
            let device_str = adapter_index.to_string();
            match create_hw_device_ctx(spec.hw_device_type, Some(&device_str)) {
                Ok(device_ref) => {
                    // SAFETY: `context` owns a live `AVCodecContext` and `device_ref` is valid.
                    let ctx_ref = unsafe { ffi::av_buffer_ref(device_ref) };
                    if ctx_ref.is_null() {
                        let mut cleanup = device_ref;
                        // SAFETY: `cleanup` is an owned reference created above.
                        unsafe { ffi::av_buffer_unref(&mut cleanup) };
                        log::warn!(
                            "Hardware decode {} on DXGI adapter {adapter_index} failed (av_buffer_ref returned null); trying default adapter",
                            spec.backend
                        );
                    } else {
                        unsafe { (*context.as_mut_ptr()).hw_device_ctx = ctx_ref };
                        log::debug!(
                            "Hardware decode enabled: {} (DXGI adapter {})",
                            spec.backend,
                            adapter_index
                        );
                        return (spec.backend, device_ref);
                    }
                }
                Err(err) => log::warn!(
                    "Hardware decode {} on DXGI adapter {adapter_index} failed ({err}); trying default adapter",
                    spec.backend
                ),
            }
        }
        match create_hw_device_ctx(spec.hw_device_type, None) {
            Ok(device_ref) => {
                // SAFETY: `context` owns a live `AVCodecContext` and `device_ref` is valid.
                let ctx_ref = unsafe { ffi::av_buffer_ref(device_ref) };
                if ctx_ref.is_null() {
                    let mut cleanup = device_ref;
                    // SAFETY: `cleanup` is an owned reference created above.
                    unsafe { ffi::av_buffer_unref(&mut cleanup) };
                    failed_attempts.push((
                        spec.backend,
                        "av_buffer_ref returned null while attaching hw device".into(),
                    ));
                    continue;
                }
                unsafe { (*context.as_mut_ptr()).hw_device_ctx = ctx_ref };
                log::debug!("Hardware decode enabled: {}", spec.backend);
                return (spec.backend, device_ref);
            }
            Err(err) => {
                log::debug!("Hardware decode {}: unavailable ({err})", spec.backend);
                failed_attempts.push((spec.backend, err.to_string()));
            }
        }
    }
    if failed_attempts.is_empty() {
        log::warn!("No hardware decoder available; falling back to software decode");
    } else {
        let summary = format_hw_decode_fallback_summary(&failed_attempts);
        log::warn!("Hardware decoders unavailable ({summary}); falling back to software decode");
    }
    (DecodeBackend::Software, ptr::null_mut())
}

/// Layout-safe `i32` to `ffi::AVPixelFormat` conversion (`#[repr(i32)]`).
pub(super) fn raw_i32_to_pix_fmt(v: i32) -> ffi::AVPixelFormat {
    #[repr(C)]
    union Reinterpret {
        i: i32,
        fmt: ffi::AVPixelFormat,
    }
    // SAFETY: `AVPixelFormat` is `#[repr(i32)]`, identical size/alignment to `i32`.
    unsafe { Reinterpret { i: v }.fmt }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_decode_fallback_summary_and_ffmpeg_error_formatting() {
        let err = ffmpeg::Error::from(ffi::AVERROR(ffi::ENOENT));
        let err_str = err.to_string();
        assert!(!err_str.is_empty());
        assert!(
            err_str.parse::<i32>().is_err(),
            "expected human-readable FFmpeg error, got raw code: {err_str}"
        );

        let summary = format_hw_decode_fallback_summary(&[
            (DecodeBackend::Cuda, "Operation not permitted".to_string()),
            (DecodeBackend::Vaapi, err_str.clone()),
        ]);
        assert_eq!(
            summary,
            format!("NVDEC (CUDA): Operation not permitted; VA-API: {err_str}")
        );
        assert_eq!(format_hw_decode_fallback_summary(&[]), "");
    }
}

#[cfg(all(test, feature = "gpu", target_os = "windows"))]
mod windows_luid_tests {
    use super::*;

    #[test]
    fn shared_d3d11_device_matches_gpu_dx12_luid() {
        crate::init();
        let Ok(gpu) = reco_core::gpu::GpuContext::new_blocking() else {
            return;
        };
        if !gpu.is_dx12() || gpu.is_software_adapter() {
            return;
        }
        let expected_luid = gpu
            .dx12_adapter_luid()
            .expect("DX12 GPU must report adapter LUID");
        let shared = create_shared_d3d11_hw_device_for_gpu(&gpu)
            .expect("shared D3D11VA device bound to DX12 adapter LUID");
        assert_eq!(shared.backend(), DecodeBackend::D3d11va);
        let retained = shared
            .d3d11_device()
            .expect("shared D3D11VA device must retain ID3D11Device");
        assert_eq!(
            retained.adapter_luid().expect("D3D11 adapter LUID"),
            expected_luid
        );
    }
}
