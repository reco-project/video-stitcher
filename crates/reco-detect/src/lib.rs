//! Detection backends for reco.
//!
//! This crate owns all object detection implementations:
//!
//! - `CpuYoloDetector` - ONNX-based YOLO on CPU (all platforms)
//! - `OrtGpuDetector` - ONNX Runtime + TensorRT/CUDA EP on GPU-resident NV12 frames
//! - `MetalYoloDetector` - Metal compute + CoreML/ORT on macOS zero-copy frames (cfg macos)
//! - `TrtGpuDetector` - Native TensorRT inference, no ORT dependency (feature `tensorrt-native`)
//! - `NcnnYoloDetector` - NCNN inference optimized for ARM/RPi5 (feature `ncnn`)
//!
//! All ORT-based detectors are gated behind the `ort` feature (on by default).
//! The native TensorRT backend is gated behind `tensorrt-native`.
//! The NCNN backend is gated behind `ncnn`.

mod catalog;
mod detectors;
mod letterbox;
#[cfg(all(test, not(all(feature = "ort", target_os = "macos"))))]
#[path = "metal_compute/params.rs"]
mod metal_params;
#[cfg(feature = "ort")]
mod ort_session;
mod probe;

// GPU preprocessing primitives consumed by the backends above. These
// used to live in reco-core but are detection-only concerns (YOLO
// input preprocess + CoreML inference wrap); hosting them here makes
// reco-core's responsibilities narrower and removes an unnecessary
// split.
//
// Types used by these that remain in reco-core:
//   - `reco_core::interop::cuda::*` — CUDA FFI + context mgmt; shared
//     with reco-core's zero-copy bridge.
//   - `reco_core::gpu::GpuContext` — used by `metal_compute`.
//   - `reco_core::interop::metal::*` — shared Metal texture cache.
//
// CUDA kernels (normalize + HWC→CHW, P010→NV12) for GPU YOLO preprocess.
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    any(feature = "ort", feature = "tensorrt-native", test)
))]
mod cuda_kernels;
// NPP (NVIDIA Performance Primitives) color conversion + resize.
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "tensorrt-native"
))]
mod npp_interop;
// CoreML inference wrap (Apple Neural Engine / GPU / CPU).
#[cfg(all(feature = "ort", target_os = "macos"))]
mod coreml_inference;
// Metal compute pipeline (NV12 → CHW f32 preprocess).
#[cfg(all(feature = "ort", target_os = "macos"))]
mod metal_compute;
// wgpu compute preprocessing (NV12 → CHW f32). Universal path for
// DirectML / non-CUDA detection on any GPU with wgpu support.
pub mod wgpu_preprocess;

// Re-export detector types at crate root for convenience.
#[cfg(feature = "ort")]
pub use detectors::cpu::CpuYoloDetector;
#[cfg(all(feature = "ort", target_os = "macos"))]
pub use detectors::metal::MetalYoloDetector;
#[cfg(feature = "ncnn")]
pub use detectors::ncnn::NcnnYoloDetector;
#[cfg(all(feature = "ort", any(target_os = "linux", target_os = "windows")))]
pub use detectors::ort_gpu::OrtGpuDetector;
#[cfg(feature = "tensorrt-native")]
pub use detectors::trt::TrtGpuDetector;

// Re-export shared utilities and runtime capability probes.
pub use detectors::read_labels_file;
#[cfg(feature = "ort")]
pub use ort_session::SessionError;
pub use probe::{
    AiProbeResult, DetectorBackendStatus, DetectorCapabilities, probe_capabilities,
    probe_execution_providers,
};

/// Fuzz entry-point re-export for the ONNX `names` metadata parser.
///
/// `__` prefix + `doc(hidden)` keeps this out of the public API while
/// letting the `reco-fuzz` subcrate drive the parser directly. See
/// `fuzz/fuzz_targets/onnx_names.rs`.
#[cfg(feature = "ort")]
#[doc(hidden)]
pub fn __fuzz_parse_names_dict_string(names: &str) -> Option<Vec<String>> {
    detectors::cpu::parse_names_dict_string(names)
}
