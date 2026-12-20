//! # reco-interop
//!
//! Thin OS and GPU hardware interop layer for Reco.
//!
//! Isolates `wgpu` device/adapter initialization, platform memory queries,
//! shared native frame/format descriptors, and zero-copy graphics/compute
//! FFI (CUDA, Vulkan external memory, Linux DMA-BUF, Apple Metal/CoreVideo,
//! Windows D3D11/DX12) from the core stitching engine (`reco-core`).
//!
//! Building with `--no-default-features` disables `gpu` and omits `wgpu` and
//! all OS FFI dependencies while keeping pure-Rust format and native
//! descriptor types (`format`, `cuda::CudaNv12Frame`, `dmabuf` descriptors)
//! available for CPU-only builds.

#[cfg(feature = "profiling")]
#[allow(unused_macros)]
macro_rules! profile_scope {
    ($name:expr) => {
        let _span = tracing::info_span!($name).entered();
    };
}

#[cfg(not(feature = "profiling"))]
#[allow(unused_macros)]
macro_rules! profile_scope {
    ($name:expr) => {};
}

#[allow(unused_imports)]
pub(crate) use profile_scope;

#[cfg(target_os = "linux")]
pub mod cgroup;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod cuda;
#[cfg(all(feature = "gpu", target_os = "linux"))]
pub mod cuda_lease;
#[cfg(all(feature = "gpu", target_os = "windows"))]
pub mod d3d11;
#[cfg(target_os = "linux")]
pub mod dmabuf;
pub mod format;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
pub mod metal;
#[cfg(all(feature = "gpu", target_os = "linux"))]
pub mod vulkan;
