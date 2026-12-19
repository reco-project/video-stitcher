//! Metal/VideoToolbox interop for macOS/iOS zero-copy decode.
//!
//! Imports VideoToolbox-decoded `CVPixelBuffer`s into wgpu textures via
//! `CVMetalTextureCache`, avoiding CPU copies. The flow:
//!
//! 1. VideoToolbox decodes H.264/HEVC -> `CVPixelBuffer` (IOSurface-backed)
//! 2. `CVMetalTextureCacheCreateTextureFromImage` maps each NV12/P010 plane to an `MTLTexture`
//! 3. `wgpu::Device::create_texture_from_hal::<Metal>()` wraps it as a `wgpu::Texture`
//!
//! ## References
//! - Gyroflow `zero_copy.rs` and `wgpu_interop_metal.rs`
//! - Apple CoreVideo `CVMetalTextureCache` documentation
//! - wgpu HAL interop API (`texture_from_raw`, `create_texture_from_hal`)

use std::ffi::c_void;

use crate::format::GpuPixelFormat;
use crate::gpu::GpuContext;

// ---------------------------------------------------------------------------
// CoreVideo / CoreFoundation FFI
// ---------------------------------------------------------------------------

type CFAllocatorRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CVReturn = i32;

/// Opaque CoreVideo pixel buffer reference.
///
/// On VideoToolbox decode, FFmpeg stores this at `frame->data[3]`.
/// Backed by an IOSurface, it can be mapped to Metal textures.
pub type CVPixelBufferRef = *mut c_void;

type CVMetalTextureCacheRef = *const c_void;
type CVMetalTextureRef = *mut c_void;

const K_CV_RETURN_SUCCESS: CVReturn = 0;
/// `kCFNumberFloat64Type` from CoreFoundation `CFNumber.h`.
const K_CF_NUMBER_FLOAT64_TYPE: isize = 6;

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    static kCVMetalTextureCacheMaximumTextureAgeKey: *const c_void;

    fn CVMetalTextureCacheCreate(
        allocator: CFAllocatorRef,
        cache_attributes: CFDictionaryRef,
        metal_device: *const c_void,
        texture_attributes: CFDictionaryRef,
        cache_out: *mut CVMetalTextureCacheRef,
    ) -> CVReturn;

    fn CVMetalTextureCacheCreateTextureFromImage(
        allocator: CFAllocatorRef,
        texture_cache: CVMetalTextureCacheRef,
        source_image: CVPixelBufferRef,
        texture_attributes: CFDictionaryRef,
        pixel_format: u64, // MTLPixelFormat (NSUInteger = u64 on 64-bit)
        width: u64,
        height: u64,
        plane_index: u64,
        texture_out: *mut CVMetalTextureRef,
    ) -> CVReturn;

    fn CVMetalTextureGetTexture(image: CVMetalTextureRef) -> *mut c_void;

    fn CVPixelBufferGetPixelFormatType(pixel_buffer: CVPixelBufferRef) -> u32;
    fn CVPixelBufferGetPlaneCount(pixel_buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetDataSize(pixel_buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetWidthOfPlane(pixel_buffer: CVPixelBufferRef, plane_index: u64) -> u64;
    fn CVPixelBufferGetHeightOfPlane(pixel_buffer: CVPixelBufferRef, plane_index: u64) -> u64;

    fn CVPixelBufferRetain(pixel_buffer: CVPixelBufferRef) -> CVPixelBufferRef;
    fn CVPixelBufferRelease(pixel_buffer: CVPixelBufferRef);

    fn CVMetalTextureCacheFlush(texture_cache: CVMetalTextureCacheRef, options: u64);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    // Only the addresses of these opaque callback tables are passed to CoreFoundation.
    static kCFTypeDictionaryKeyCallBacks: u8;
    static kCFTypeDictionaryValueCallBacks: u8;

    fn CFNumberCreate(
        allocator: CFAllocatorRef,
        the_type: isize,
        value_ptr: *const c_void,
    ) -> *const c_void;
    fn CFDictionaryCreate(
        allocator: CFAllocatorRef,
        keys: *const *const c_void,
        values: *const *const c_void,
        num_values: isize,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFDictionaryRef;
    fn CFRelease(cf: *const c_void);
}

// ---------------------------------------------------------------------------
// MTLPixelFormat constants (matching objc2-metal values)
// ---------------------------------------------------------------------------

/// `MTLPixelFormat::R8Unorm` - single-channel 8-bit, used for NV12 Y plane.
const MTL_PIXEL_FORMAT_R8_UNORM: u64 = 10;
/// `MTLPixelFormat::RG8Unorm` - two-channel 8-bit, used for NV12 UV plane.
const MTL_PIXEL_FORMAT_RG8_UNORM: u64 = 30;
/// `MTLPixelFormat::R16Unorm` - single-channel 16-bit, used for P010 Y plane.
const MTL_PIXEL_FORMAT_R16_UNORM: u64 = 20;
/// `MTLPixelFormat::RG16Unorm` - two-channel 16-bit, used for P010 UV plane.
const MTL_PIXEL_FORMAT_RG16_UNORM: u64 = 60;

// NV12 (8-bit) FourCC values from VideoToolbox
const K_CV_PIXEL_FORMAT_420_YP_CB_CR_8_BI_PLANAR_VIDEO_RANGE: u32 = 0x34323076; // '420v'
const K_CV_PIXEL_FORMAT_420_YP_CB_CR_8_BI_PLANAR_FULL_RANGE: u32 = 0x34323066; // '420f'
// P010 (10-bit) FourCC values from VideoToolbox
const K_CV_PIXEL_FORMAT_420_YP_CB_CR_10_BI_PLANAR_VIDEO_RANGE: u32 = 0x78343230; // 'x420'
const K_CV_PIXEL_FORMAT_420_YP_CB_CR_10_BI_PLANAR_FULL_RANGE: u32 = 0x78663230; // 'xf20'

/// Read the pixel format FourCC from a CVPixelBuffer.
///
/// Wraps `CVPixelBufferGetPixelFormatType` so downstream crates
/// (`reco-detect`'s Metal preprocess) don't need their own FFI
/// declaration. Returns raw `u32`; compare against `0x34323066`
/// ("420f", full-range NV12) or `0x34323076` ("420v", video-range).
///
/// # Safety
///
/// `cv_pixel_buffer` must be a valid `CVPixelBufferRef` that is
/// retained for the duration of this call.
#[inline]
pub unsafe fn pixel_buffer_format(cv_pixel_buffer: CVPixelBufferRef) -> u32 {
    unsafe { CVPixelBufferGetPixelFormatType(cv_pixel_buffer) }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

fn metal_video_layout(fourcc: u32) -> Result<(GpuPixelFormat, bool), MetalInteropError> {
    use GpuPixelFormat::{Nv12, P010};
    match fourcc {
        K_CV_PIXEL_FORMAT_420_YP_CB_CR_8_BI_PLANAR_VIDEO_RANGE => Ok((Nv12, false)),
        K_CV_PIXEL_FORMAT_420_YP_CB_CR_8_BI_PLANAR_FULL_RANGE => Ok((Nv12, true)),
        K_CV_PIXEL_FORMAT_420_YP_CB_CR_10_BI_PLANAR_VIDEO_RANGE => Ok((P010, false)),
        K_CV_PIXEL_FORMAT_420_YP_CB_CR_10_BI_PLANAR_FULL_RANGE => Ok((P010, true)),
        format => Err(MetalInteropError::UnsupportedFormat(format)),
    }
}

/// Errors from Metal/VideoToolbox interop operations.
#[derive(Debug, Clone, thiserror::Error)]
pub enum MetalInteropError {
    /// The wgpu backend is not Metal.
    #[error("wgpu backend is not Metal")]
    NotMetal,

    /// Failed to create the CVMetalTextureCache.
    #[error("CVMetalTextureCacheCreate failed (CVReturn {0})")]
    CacheCreationFailed(i32),

    /// Failed to create a Metal texture from a CVPixelBuffer plane.
    #[error("CVMetalTextureCacheCreateTextureFromImage failed (CVReturn {0})")]
    TextureImportFailed(i32),

    /// The CVMetalTextureGetTexture call returned a null pointer.
    #[error("CVMetalTextureGetTexture returned null")]
    NullTexture,

    /// wgpu rejected the imported texture.
    #[error("wgpu Metal texture import failed: {0}")]
    WgpuImport(String),

    /// The CVPixelBuffer has an unsupported pixel format.
    #[error("unsupported CVPixelBuffer format: 0x{0:08x}")]
    UnsupportedFormat(u32),

    /// The pixel buffer does not contain two nonempty 4:2:0 planes.
    #[error("invalid NV12/P010 plane layout")]
    InvalidLayout,
}

// ---------------------------------------------------------------------------
// RetainedCVPixelBuffer — Send-safe retained CVPixelBuffer for threaded decode
// ---------------------------------------------------------------------------

/// A CVPixelBuffer with an extra retain, safe to send across threads.
///
/// VideoToolbox's `CVPixelBuffer` is reference-counted. The raw pointer from
/// `AVFrame->data[3]` is only valid until the next decode call. Retaining it
/// via `CVPixelBufferRetain` keeps the IOSurface alive so a decode thread
/// can pass it to the render thread.
pub struct RetainedCVPixelBuffer {
    ptr: CVPixelBufferRef,
}

impl RetainedCVPixelBuffer {
    /// Retain a CVPixelBuffer. The caller must ensure `ptr` is a valid
    /// `CVPixelBufferRef` from a VideoToolbox-decoded AVFrame.
    ///
    /// # Safety
    ///
    /// `ptr` must be a valid, non-null `CVPixelBufferRef`.
    pub unsafe fn retain(ptr: CVPixelBufferRef) -> Self {
        debug_assert!(!ptr.is_null());
        unsafe { CVPixelBufferRetain(ptr) };
        Self { ptr }
    }

    /// Get the raw `CVPixelBufferRef` pointer for import.
    pub fn as_ptr(&self) -> CVPixelBufferRef {
        self.ptr
    }

    /// Query the `(pixel_format, full_range)` layout reported by the pixel buffer's FourCC.
    pub fn video_layout(&self) -> Result<(GpuPixelFormat, bool), MetalInteropError> {
        metal_video_layout(unsafe { CVPixelBufferGetPixelFormatType(self.as_ptr()) })
    }

    /// Total byte size reported by `CVPixelBufferGetDataSize` for this retained surface.
    pub fn data_size(&self) -> usize {
        // SAFETY: this wrapper retains a valid CVPixelBuffer for its lifetime.
        unsafe { CVPixelBufferGetDataSize(self.ptr) }
    }

    /// Frame width in pixels (from Y plane / plane 0).
    pub fn width(&self) -> u32 {
        unsafe { CVPixelBufferGetWidthOfPlane(self.ptr, 0) as u32 }
    }

    /// Frame height in pixels (from Y plane / plane 0).
    pub fn height(&self) -> u32 {
        unsafe { CVPixelBufferGetHeightOfPlane(self.ptr, 0) as u32 }
    }
}

impl Drop for RetainedCVPixelBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { CVPixelBufferRelease(self.ptr) };
        }
    }
}

// CVPixelBuffer is IOSurface-backed and reference-counted; safe to send.
unsafe impl Send for RetainedCVPixelBuffer {}

// ---------------------------------------------------------------------------
// MetalTextureCache
// ---------------------------------------------------------------------------

/// A cache for importing VideoToolbox `CVPixelBuffer`s as wgpu textures.
///
/// Wraps Apple's `CVMetalTextureCache`, which bridges CoreVideo pixel buffers
/// to Metal textures via IOSurface without CPU copies.
///
/// Create one per `GpuContext` and reuse across frames.
pub struct MetalTextureCache {
    cv_cache: CVMetalTextureCacheRef,
    logged_format: bool,
}

// CVMetalTextureCacheRef is thread-safe per Apple docs.
unsafe impl Send for MetalTextureCache {}
unsafe impl Sync for MetalTextureCache {}

impl MetalTextureCache {
    /// Create a new texture cache backed by the Metal device from `gpu`.
    ///
    /// Returns `Err(NotMetal)` if the wgpu backend is not Metal.
    pub fn new(gpu: &GpuContext) -> Result<Self, MetalInteropError> {
        use foreign_types::ForeignTypeRef;
        use wgpu::hal::api::Metal;

        let device_ptr = unsafe {
            let hal_device = gpu
                .device
                .as_hal::<Metal>()
                .ok_or(MetalInteropError::NotMetal)?;
            // wgpu-hal 28 metal backend exposes raw_device() as
            // &metal::Device (metal crate 0.33). ForeignTypeRef::as_ptr
            // returns a *mut MTLDevice objc pointer.
            let raw_device: &metal::Device = hal_device.raw_device();
            raw_device.as_ptr() as *const c_void
        };

        // Set kCVMetalTextureCacheMaximumTextureAgeKey = 0.0 so flush() evicts
        // unused IOSurface-backed textures immediately instead of holding up to
        // CoreVideo's default ~1 s of decoded frames in unified memory.
        let max_age: f64 = 0.0;
        let max_age_num = unsafe {
            CFNumberCreate(
                std::ptr::null(),
                K_CF_NUMBER_FLOAT64_TYPE,
                (&raw const max_age).cast(),
            )
        };
        if max_age_num.is_null() {
            return Err(MetalInteropError::CacheCreationFailed(-1));
        }
        let keys = [unsafe { kCVMetalTextureCacheMaximumTextureAgeKey }];
        let values = [max_age_num];
        let cache_attrs = unsafe {
            CFDictionaryCreate(
                std::ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                1,
                std::ptr::addr_of!(kCFTypeDictionaryKeyCallBacks).cast(),
                std::ptr::addr_of!(kCFTypeDictionaryValueCallBacks).cast(),
            )
        };
        unsafe { CFRelease(max_age_num) };
        if cache_attrs.is_null() {
            return Err(MetalInteropError::CacheCreationFailed(-1));
        }

        let mut cache: CVMetalTextureCacheRef = std::ptr::null();
        let ret = unsafe {
            CVMetalTextureCacheCreate(
                std::ptr::null(), // default allocator
                cache_attrs,
                device_ptr,
                std::ptr::null(), // no texture attributes
                &mut cache,
            )
        };
        unsafe { CFRelease(cache_attrs) };

        if ret != K_CV_RETURN_SUCCESS || cache.is_null() {
            return Err(MetalInteropError::CacheCreationFailed(ret));
        }

        Ok(Self {
            cv_cache: cache,
            logged_format: false,
        })
    }

    /// Flush stale entries from the texture cache.
    ///
    /// Call periodically (e.g. every 60 frames) to release cached textures
    /// that are no longer in use. Without this, the cache can grow unbounded.
    pub fn flush(&self) {
        unsafe { CVMetalTextureCacheFlush(self.cv_cache, 0) };
    }

    /// Import a single plane from a `CVPixelBuffer` as a wgpu texture.
    ///
    /// For 8-bit NV12: plane 0 = Y (`R8Unorm`), plane 1 = UV (`Rg8Unorm`).
    /// For 10-bit P010: plane 0 = Y (`R16Unorm`), plane 1 = UV (`Rg16Unorm`).
    ///
    /// The returned `ImportedPlaneTexture` keeps the underlying
    /// `CVMetalTextureRef` alive. Drop it when the GPU is done reading.
    ///
    /// # Safety
    ///
    /// `cv_pixel_buffer` must be a valid, non-null `CVPixelBufferRef`.
    unsafe fn import_plane(
        &self,
        cv_pixel_buffer: CVPixelBufferRef,
        plane_index: u64,
        is_10bit: bool,
        gpu: &GpuContext,
    ) -> Result<ImportedPlaneTexture, MetalInteropError> {
        let width =
            u32::try_from(unsafe { CVPixelBufferGetWidthOfPlane(cv_pixel_buffer, plane_index) })
                .map_err(|_| MetalInteropError::InvalidLayout)?;
        let height =
            u32::try_from(unsafe { CVPixelBufferGetHeightOfPlane(cv_pixel_buffer, plane_index) })
                .map_err(|_| MetalInteropError::InvalidLayout)?;

        let (mtl_format, wgpu_format) = match (plane_index, is_10bit) {
            (0, false) => (MTL_PIXEL_FORMAT_R8_UNORM, wgpu::TextureFormat::R8Unorm),
            (1, false) => (MTL_PIXEL_FORMAT_RG8_UNORM, wgpu::TextureFormat::Rg8Unorm),
            (0, true) => (MTL_PIXEL_FORMAT_R16_UNORM, wgpu::TextureFormat::R16Unorm),
            (1, true) => (MTL_PIXEL_FORMAT_RG16_UNORM, wgpu::TextureFormat::Rg16Unorm),
            _ => unreachable!("NV12/P010 only has planes 0 and 1"),
        };

        // Create a Metal texture view of this CVPixelBuffer plane
        let mut cv_texture: CVMetalTextureRef = std::ptr::null_mut();
        let ret = unsafe {
            CVMetalTextureCacheCreateTextureFromImage(
                std::ptr::null(), // default allocator
                self.cv_cache,
                cv_pixel_buffer,
                std::ptr::null(), // no texture attributes
                mtl_format,
                width as u64,
                height as u64,
                plane_index,
                &mut cv_texture,
            )
        };

        if ret != K_CV_RETURN_SUCCESS {
            return Err(MetalInteropError::TextureImportFailed(ret));
        }
        if cv_texture.is_null() {
            return Err(MetalInteropError::NullTexture);
        }
        let cv_texture = RetainedMetalTexture(cv_texture);

        // Extract the raw MTLTexture pointer
        let mtl_texture_ptr = unsafe { CVMetalTextureGetTexture(cv_texture.0) };
        if mtl_texture_ptr.is_null() {
            return Err(MetalInteropError::NullTexture);
        }

        // Wrap as a wgpu texture via the Metal HAL
        let wgpu_texture =
            Self::wrap_mtl_texture(mtl_texture_ptr, width, height, wgpu_format, gpu)?;

        Ok(ImportedPlaneTexture {
            texture: wgpu_texture,
            _cv_texture_ref: cv_texture,
            _pixel_buffer: unsafe { RetainedCVPixelBuffer::retain(cv_pixel_buffer) },
        })
    }

    /// Import both Y + UV planes from a `CVPixelBuffer` (NV12 or P010).
    ///
    /// Returns `(y_texture, uv_texture)` ready for use in shader bind groups.
    /// Automatically detects 8-bit (NV12) vs 10-bit (P010) from the pixel format.
    ///
    /// # Safety
    ///
    /// `cv_pixel_buffer` must be a valid, non-null `CVPixelBufferRef`.
    pub unsafe fn import_nv12(
        &mut self,
        cv_pixel_buffer: CVPixelBufferRef,
        gpu: &GpuContext,
    ) -> Result<(ImportedPlaneTexture, ImportedPlaneTexture), MetalInteropError> {
        if cv_pixel_buffer.is_null() || unsafe { CVPixelBufferGetPlaneCount(cv_pixel_buffer) } != 2
        {
            return Err(MetalInteropError::InvalidLayout);
        }
        let (width, height) = unsafe {
            (
                CVPixelBufferGetWidthOfPlane(cv_pixel_buffer, 0),
                CVPixelBufferGetHeightOfPlane(cv_pixel_buffer, 0),
            )
        };
        if width == 0
            || height == 0
            || width % 2 != 0
            || height % 2 != 0
            || unsafe { CVPixelBufferGetWidthOfPlane(cv_pixel_buffer, 1) } != width / 2
            || unsafe { CVPixelBufferGetHeightOfPlane(cv_pixel_buffer, 1) } != height / 2
        {
            return Err(MetalInteropError::InvalidLayout);
        }
        let format = unsafe { CVPixelBufferGetPixelFormatType(cv_pixel_buffer) };
        let (pixel_format, _) = metal_video_layout(format)?;
        let is_10bit = pixel_format == GpuPixelFormat::P010;

        if !self.logged_format {
            let w = unsafe { CVPixelBufferGetWidthOfPlane(cv_pixel_buffer, 0) };
            let h = unsafe { CVPixelBufferGetHeightOfPlane(cv_pixel_buffer, 0) };
            log::info!(
                "Metal import: {}x{} {} (FourCC 0x{:08x})",
                w,
                h,
                if is_10bit {
                    "P010 10-bit"
                } else {
                    "NV12 8-bit"
                },
                format
            );
            self.logged_format = true;
        }

        let y = unsafe { self.import_plane(cv_pixel_buffer, 0, is_10bit, gpu)? };
        let uv = unsafe { self.import_plane(cv_pixel_buffer, 1, is_10bit, gpu)? };
        Ok((y, uv))
    }

    /// Import a complete camera-ordered set of retained pixel buffers, retiring
    /// their CoreVideo handles through queue completion when the returned
    /// [`ImportedFrame`] drops.
    pub fn import_frame(
        &mut self,
        cameras: &[RetainedCVPixelBuffer],
        gpu: &GpuContext,
    ) -> Result<ImportedFrame, MetalInteropError> {
        let planes = cameras
            .iter()
            .map(|frame| {
                // The retained wrapper guarantees a live pixel buffer through import.
                unsafe { self.import_nv12(frame.as_ptr(), gpu) }
            })
            .collect::<Result<_, _>>()?;
        Ok(ImportedFrame {
            planes,
            queue: gpu.queue().clone(),
        })
    }

    /// Wrap a raw `MTLTexture` pointer as a `wgpu::Texture` via the HAL.
    fn wrap_mtl_texture(
        mtl_texture_ptr: *mut c_void,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        gpu: &GpuContext,
    ) -> Result<wgpu::Texture, MetalInteropError> {
        use foreign_types::ForeignTypeRef;
        use metal::MTLTextureType;
        use wgpu::hal::api::Metal;

        if mtl_texture_ptr.is_null() {
            return Err(MetalInteropError::NullTexture);
        }

        // Metal crate 0.33 uses the `foreign_types` pattern: `TextureRef`
        // is a borrowed view over a raw MTLTexture pointer; `.to_owned()`
        // clones it (sends Objective-C `retain`) and returns an owned
        // `Texture`. This matches the wgpu-29 Retained::retain semantics:
        // we bump the refcount so the texture outlives the CVMetalTextureRef.
        let texture: metal::Texture = unsafe {
            let texture_ref = metal::TextureRef::from_ptr(mtl_texture_ptr as *mut _);
            texture_ref.to_owned()
        };

        // Create HAL-level texture
        let hal_texture = unsafe {
            <Metal as wgpu::hal::Api>::Device::texture_from_raw(
                texture,
                format,
                MTLTextureType::D2,
                1, // array layers
                1, // mip levels
                wgpu::hal::CopyExtent {
                    width,
                    height,
                    depth: 1,
                },
            )
        };

        let scope = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
        let texture = unsafe {
            gpu.device.create_texture_from_hal::<Metal>(
                hal_texture,
                &wgpu::TextureDescriptor {
                    label: Some("vt_imported"),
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

        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(MetalInteropError::WgpuImport(error.to_string()));
        }
        Ok(texture)
    }
}

impl Drop for MetalTextureCache {
    fn drop(&mut self) {
        if !self.cv_cache.is_null() {
            unsafe { CFRelease(self.cv_cache) };
        }
    }
}

// ---------------------------------------------------------------------------
// ImportedPlaneTexture
// ---------------------------------------------------------------------------

/// A wgpu texture imported from a single NV12 plane of a VideoToolbox frame.
///
/// Holds the `CVMetalTextureRef` alive so the underlying `MTLTexture` remains
/// valid. Drop this after the GPU render pass that reads it has completed.
pub struct ImportedPlaneTexture {
    /// The wgpu texture, usable in bind groups.
    pub texture: wgpu::Texture,
    /// The CoreVideo texture reference (released on drop via `CFRelease`).
    _cv_texture_ref: RetainedMetalTexture,
    _pixel_buffer: RetainedCVPixelBuffer,
}

struct RetainedMetalTexture(CVMetalTextureRef);

// Immutable retained CoreVideo texture references may be released by a GPU completion thread.
unsafe impl Send for RetainedMetalTexture {}

impl Drop for RetainedMetalTexture {
    fn drop(&mut self) {
        unsafe { CFRelease(self.0 as *const c_void) };
    }
}

/// Holds a complete camera-ordered Metal import through all wgpu reads
/// submitted within its scope.
///
/// On drop, defers release of the underlying CoreVideo texture and pixel-buffer
/// references to `wgpu::Queue::on_submitted_work_done` unless dismissed with
/// [`Self::discard_unsubmitted`].
pub struct ImportedFrame {
    planes: Vec<(ImportedPlaneTexture, ImportedPlaneTexture)>,
    queue: wgpu::Queue,
}

impl ImportedFrame {
    /// Borrow camera-ordered `(Y, UV)` imported plane textures.
    pub fn textures(
        &self,
    ) -> impl ExactSizeIterator<Item = (&wgpu::Texture, &wgpu::Texture)> + Clone {
        self.planes.iter().map(|(y, uv)| (&y.texture, &uv.texture))
    }

    /// Release native owners immediately when no GPU work referencing this
    /// import was submitted to the queue.
    pub fn discard_unsubmitted(mut self) {
        self.planes.clear();
    }

    /// Create default `(Y, UV)` texture views for each camera in this import.
    pub fn views(&self) -> Vec<(wgpu::TextureView, wgpu::TextureView)> {
        self.textures()
            .map(|(y, uv)| {
                (
                    y.create_view(&Default::default()),
                    uv.create_view(&Default::default()),
                )
            })
            .collect()
    }
}

impl Drop for ImportedFrame {
    fn drop(&mut self) {
        if self.planes.is_empty() {
            return;
        }
        let owners: Vec<_> = std::mem::take(&mut self.planes)
            .into_iter()
            .flat_map(|(y, uv)| [y, uv])
            .map(|plane| (plane._cv_texture_ref, plane._pixel_buffer))
            .collect();
        // Submitted commands retain the wgpu textures. Retain only the native
        // owners here, avoiding a device-reference cycle through this callback.
        // Submission/readback polling drives release, including after errors.
        self.queue.on_submitted_work_done(move || drop(owners));
    }
}
