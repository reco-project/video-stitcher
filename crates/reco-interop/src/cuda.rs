//! CUDA memory, copies, kernels, and external-resource interop.
//!
//! Enables NVDEC-decoded frames to reach wgpu textures without
//! leaving the GPU. Imports Vulkan-owned image memory on Linux into
//! persistent CUDA mappings.
//!
//! ## Architecture (inspired by [Gyroflow](https://github.com/gyroflow/gyroflow)'s approach)
//!
//! ```text
//! NVDEC decode → CUDA device memory (FFmpeg)
//!        ↓  cuMemcpy2D (GPU-to-GPU, no CPU)
//! Vulkan-owned linear image (exported fd, imported by CUDA)
//!        ↓  shared allocation
//! wgpu texture (via HAL) → render pipeline
//! ```
//!
//! ## Platform Support
//!
//! - **Linux**: POSIX file descriptor sharing (`VK_KHR_external_memory_fd`)
//! - **Windows**: CUDA memory and kernel operations, without graphics imports.
//! - CUDA is loaded dynamically (behind the `gpu` feature) — no compile-time CUDA SDK dependency.
//! - [`CudaNv12Frame`] is a pure-Rust descriptor available even without the `gpu` feature.

#[cfg(feature = "gpu")]
mod driver;
#[cfg(feature = "gpu")]
pub use driver::{
    CUdeviceptr, CudaContextGuard, CudaInteropError, CudaKernel, CudaStream, cuda_2d_copy,
    cuda_2d_copy_dtoh, cuda_ensure_context, cuda_mem_alloc, cuda_mem_free, cuda_mem_get_info,
    cuda_memcpy_dtoh, cuda_memcpy_htod_2d, cuda_memcpy_htod_2d_async, cuda_memset_d8,
    cuda_synchronize, cuda_wait_stream, get_cuda_device_uuid, is_cuda_available,
};
#[cfg(all(feature = "gpu", target_os = "linux"))]
pub(crate) use driver::{CudaImageMemory, default_cuda_device_uuid};

/// A GPU-resident NV12 frame described by CUDA device pointers.
///
/// Wraps the raw pointer/pitch/dimension parameters needed to locate the
/// Y and UV planes of an NV12 frame in GPU memory. Passed by reference
/// to detection backends instead of many loose arguments.
#[derive(Debug, Clone, Copy)]
pub struct CudaNv12Frame {
    /// CUDA device pointer to the Y (luma) plane.
    pub y_ptr: u64,
    /// CUDA device pointer to the UV (chroma) plane.
    pub uv_ptr: u64,
    /// Row pitch in bytes for the Y plane.
    pub y_pitch: usize,
    /// Row pitch in bytes for the UV plane.
    pub uv_pitch: usize,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Camera rotation from stream metadata (0, 90, 180, 270 degrees).
    ///
    /// In the GPU zero-copy path, NVDEC decodes without applying rotation
    /// metadata. The rendering shader flips UV coordinates so the display
    /// is correct, but the detector receives raw upside-down frames. When
    /// `rotation == 180`, the detector must flip the frame during
    /// preprocessing so detection models see correctly oriented images.
    pub rotation: i32,
    /// Whether this frame uses P010 (10-bit NV12) pixel format.
    ///
    /// P010 stores 10-bit luma/chroma values in the upper 10 bits of each
    /// `u16` sample. Detectors that expect 8-bit NV12 must convert P010 to
    /// 8-bit first by right-shifting each sample by 8 bits.
    pub is_10bit: bool,
    /// Color matrix coefficients for YUV-to-RGB conversion (BT.601, BT.709, or BT.2020).
    pub matrix: crate::format::YuvMatrix,
    /// Whether YUV uses full-range quantization; false means video range.
    pub is_full_range: bool,
}
