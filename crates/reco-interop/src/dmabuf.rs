//! Owned Linux DMA-BUF video frame descriptors and Vulkan import.
//!
//! Descriptor types ([`DmaBufFrame`], [`DmaBufFrameInfo`], [`DmaBufPlane`],
//! [`DmaBufTiling`], [`DmaBufOrigin`]) and [`DRM_FORMAT_MOD_INVALID`] are pure
//! Rust and remain available without the `gpu` feature. Vulkan DMA-BUF import
//! and caching require the `gpu` feature.

use std::ffi::c_void;
use std::sync::Arc;

use crate::format::YuvSampleFormat;

#[cfg(feature = "gpu")]
mod import;
#[cfg(feature = "gpu")]
pub use import::{
    DmaBufImportError, DmaBufTextureCache, DmaBufTextures, import_dmabuf, probe_dmabuf_import,
    supports_drm_modifier_import,
};

/// Sentinel DRM modifier indicating an unknown/invalid modifier (`DRM_FORMAT_MOD_INVALID`).
pub const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// Memory layout / tiling of a single DMA-BUF plane for Vulkan import.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DmaBufTiling {
    /// Driver-opaque optimal tiling (Jetson NVMM).
    Optimal,
    /// Row-major linear tiling (ION/CMA buffers).
    Linear,
    /// Explicit DRM format modifier (`VK_EXT_image_drm_format_modifier`, Linux VAAPI).
    DrmModifier(u64),
}

/// Descriptor for one plane (Y or UV) inside a DMA-BUF video frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DmaBufPlane {
    /// DMA-BUF file descriptor for the backing GEM/NVMM object.
    pub fd: i32,
    /// Byte offset of this plane within the backing object.
    pub offset: u64,
    /// Row stride (pitch) in bytes.
    pub pitch: u64,
    /// Total backing object size in bytes, or `0` when unknown (queried via `lseek`).
    pub object_size: u64,
    /// Tiling or DRM format modifier for this plane's backing object.
    pub tiling: DmaBufTiling,
}

/// Producer or allocator origin of a [`DmaBufFrame`] or DMA-BUF output surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaBufOrigin {
    /// Jetson NVMM capture buffer carrying a mapped `NvBufSurface*` for TRT detection.
    Nvmm {
        /// Mapped `NvBufSurface*` pointer valid for the lifetime of the frame owner.
        surface_ptr: *mut c_void,
    },
    /// Linux VAAPI decoded surface exported via `DRM_PRIME_2`.
    Vaapi,
    /// Generic external Linux DMA-BUF allocation (e.g., DRM/GBM, V4L2, or hardware encoder pool).
    External,
}

/// Complete plane layout and metadata for a semi-planar DMA-BUF frame (NV12 or P010).
///
/// Descriptors alone do not retain the underlying allocation; ownership lives
/// on [`DmaBufFrame`].
#[derive(Debug, Clone, Copy)]
pub struct DmaBufFrameInfo {
    /// Luma width in pixels (even).
    pub width: u32,
    /// Luma height in pixels (even).
    pub height: u32,
    /// Sample storage (`Unorm8` for NV12, `P010` for 10-bit P010).
    pub sample_format: YuvSampleFormat,
    /// Y (luma) plane descriptor.
    pub y: DmaBufPlane,
    /// UV (interleaved chroma) plane descriptor.
    pub uv: DmaBufPlane,
    /// Producer origin (Jetson NVMM or Linux VAAPI).
    pub origin: DmaBufOrigin,
}

impl DmaBufFrameInfo {
    /// Whether this frame originated from Jetson NVMM capture.
    pub const fn is_nvmm(&self) -> bool {
        matches!(self.origin, DmaBufOrigin::Nvmm { .. })
    }

    /// Mapped `NvBufSurface*` pointer when this frame originated from Jetson NVMM.
    pub const fn nvmm_surface_ptr(&self) -> Option<*mut c_void> {
        match self.origin {
            DmaBufOrigin::Nvmm { surface_ptr } if !surface_ptr.is_null() => Some(surface_ptr),
            _ => None,
        }
    }
}

/// A DMA-BUF video frame owning its native producer buffer (`GstBuffer` mapping
/// for Jetson NVMM, or mapped `AVFrame` for Linux VAAPI).
///
/// Cloning retains ownership without copying pixels. GPU consumers must keep a
/// clone alive until all submitted reads of the imported Vulkan images finish.
#[derive(Clone)]
pub struct DmaBufFrame {
    info: DmaBufFrameInfo,
    _owner: Arc<dyn Send + Sync>,
}

impl DmaBufFrame {
    /// Retain a native semi-planar DMA-BUF frame with its producer owner.
    ///
    /// # Safety
    ///
    /// `info` must describe valid DMA-BUF plane descriptors (and a valid mapped
    /// `NvBufSurface*` when `info.origin` is [`DmaBufOrigin::Nvmm`]). `owner`
    /// must keep all backing allocations and file descriptors alive and prevent
    /// producer writes or surface recycling until it is dropped on any thread.
    pub unsafe fn new(info: DmaBufFrameInfo, owner: impl Send + Sync + 'static) -> Self {
        Self {
            info,
            _owner: Arc::new(owner),
        }
    }

    /// Borrow plane descriptors whose lifetime is bounded by this owned frame.
    pub fn info(&self) -> &DmaBufFrameInfo {
        &self.info
    }

    /// Whether this frame originated from Jetson NVMM capture.
    pub fn is_nvmm(&self) -> bool {
        self.info.is_nvmm()
    }

    /// Mapped `NvBufSurface*` pointer when this frame originated from Jetson NVMM.
    pub fn nvmm_surface_ptr(&self) -> Option<*mut c_void> {
        self.info.nvmm_surface_ptr()
    }
}

// SAFETY: the constructor requires immutable, cross-thread metadata and an
// owner that prevents recycling. Raw pointers are never dereferenced here.
unsafe impl Send for DmaBufFrame {}
unsafe impl Sync for DmaBufFrame {}

impl std::fmt::Debug for DmaBufFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DmaBufFrame")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clones_keep_owner_until_last_frame_drops() {
        let owner = Arc::new(());
        let weak = Arc::downgrade(&owner);
        let frame = unsafe {
            DmaBufFrame::new(
                DmaBufFrameInfo {
                    width: 4,
                    height: 2,
                    sample_format: YuvSampleFormat::Unorm8,
                    y: DmaBufPlane {
                        fd: -1,
                        offset: 0,
                        pitch: 4,
                        object_size: 12,
                        tiling: DmaBufTiling::Optimal,
                    },
                    uv: DmaBufPlane {
                        fd: -1,
                        offset: 8,
                        pitch: 4,
                        object_size: 12,
                        tiling: DmaBufTiling::Optimal,
                    },
                    origin: DmaBufOrigin::Nvmm {
                        surface_ptr: std::ptr::null_mut(),
                    },
                },
                owner,
            )
        };
        let other = frame.clone();
        drop(frame);
        assert!(weak.upgrade().is_some());
        std::thread::spawn(move || drop(other)).join().unwrap();
        assert!(weak.upgrade().is_none());
    }
}
