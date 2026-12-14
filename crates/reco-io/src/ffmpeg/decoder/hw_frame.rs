//! Hardware-accelerated frame wrappers, shared hardware device management,
//! and hwaccel probing/setup.

use super::{DecodeBackend, ffmpeg};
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
    pub fn new_ref(&self) -> Self {
        Self {
            // SAFETY: `self.device_ref` is a valid refcounted `AVBufferRef`.
            device_ref: unsafe { ffi::av_buffer_ref(self.device_ref) },
            backend: self.backend,
            #[cfg(target_os = "windows")]
            decoder_init: Arc::clone(&self.decoder_init),
        }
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
        if self.backend != DecodeBackend::D3d11va || self.device_ref.is_null() {
            return None;
        }
        // SAFETY: `self.device_ref` is a live `AVBufferRef` wrapping an `AVHWDeviceContext`
        // whose `hwctx` points to FFmpeg's `AVD3D11VADeviceContext` (`ID3D11Device *device`
        // is its first field at offset 0).
        unsafe {
            let ctx = (*self.device_ref).data as *const ffi::AVHWDeviceContext;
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
}

impl Drop for SharedHwDevice {
    fn drop(&mut self) {
        if !self.device_ref.is_null() {
            // SAFETY: `self.device_ref` is an owned reference released once on drop.
            unsafe { ffi::av_buffer_unref(&mut self.device_ref) };
        }
    }
}

fn create_hw_device_ctx(hw_type: ffi::AVHWDeviceType) -> Result<*mut ffi::AVBufferRef, i32> {
    let mut device_ref: *mut ffi::AVBufferRef = ptr::null_mut();
    // SAFETY: `device_ref` is a valid out-pointer; null device/options select defaults.
    let ret = unsafe {
        ffi::av_hwdevice_ctx_create(&mut device_ref, hw_type, ptr::null(), ptr::null_mut(), 0)
    };
    if ret >= 0 {
        return Ok(device_ref);
    }

    #[cfg(target_os = "linux")]
    if hw_type == ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI {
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
    Err(ret)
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

/// Create a shared hardware device for multi-decoder use, or `None` if unavailable.
pub fn create_shared_hw_device() -> Option<SharedHwDevice> {
    for spec in super::catalog::current_platform_paths() {
        if let Ok(device_ref) = create_hw_device_ctx(spec.hw_device_type) {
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

pub(super) fn attach_shared_hw_device(
    context: &mut ffmpeg::codec::context::Context,
    shared: &SharedHwDevice,
) -> (DecodeBackend, *mut ffi::AVBufferRef) {
    // SAFETY: `shared.device_ref` is valid and `context` owns a live `AVCodecContext`.
    let our_ref = unsafe { ffi::av_buffer_ref(shared.device_ref) };
    unsafe { (*context.as_mut_ptr()).hw_device_ctx = ffi::av_buffer_ref(shared.device_ref) };
    log::debug!(
        "Hardware decode attached: {} (shared device)",
        shared.backend
    );
    (shared.backend, our_ref)
}

pub(super) fn try_hwaccel(
    context: &mut ffmpeg::codec::context::Context,
) -> (DecodeBackend, *mut ffi::AVBufferRef) {
    for spec in super::catalog::current_platform_paths() {
        match create_hw_device_ctx(spec.hw_device_type) {
            Ok(device_ref) => {
                // SAFETY: `context` owns a live `AVCodecContext` and `device_ref` is valid.
                unsafe { (*context.as_mut_ptr()).hw_device_ctx = ffi::av_buffer_ref(device_ref) };
                log::debug!("Hardware decode enabled: {}", spec.backend);
                return (spec.backend, device_ref);
            }
            Err(ret) => log::debug!(
                "Hardware decode {}: not available (error {ret})",
                spec.backend
            ),
        }
    }
    log::info!("No hardware decoder available - using software decode");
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
