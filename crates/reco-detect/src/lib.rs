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
pub mod decode;
mod detectors;
#[cfg(any(
    all(
        feature = "gpu",
        feature = "ort",
        any(target_os = "linux", target_os = "windows")
    ),
    all(
        feature = "gpu",
        any(feature = "coreml", feature = "ort"),
        target_os = "macos"
    ),
    feature = "tensorrt-native",
    test
))]
mod letterbox;
#[cfg(all(
    test,
    not(all(
        feature = "gpu",
        any(feature = "coreml", feature = "ort"),
        target_os = "macos"
    ))
))]
#[path = "metal_compute/params.rs"]
mod metal_params;
#[cfg(feature = "ort")]
mod ort_session;
pub mod preprocess;
mod probe;

// GPU preprocessing primitives consumed by the backends above. These
// used to live in reco-core but are detection-only concerns (YOLO
// input preprocess + CoreML inference wrap); hosting them here makes
// reco-core's responsibilities narrower and removes an unnecessary
// split.
//
// Types used by these that live in reco-interop:
//   - `reco_interop::cuda::*` — CUDA FFI + context mgmt; shared
//     with reco-core's zero-copy bridge.
//   - `reco_interop::gpu::GpuContext` (re-exported by `reco_core::gpu`) — used by `metal_compute`.
//   - `reco_interop::metal::*` — shared Metal texture cache.
//
// CUDA kernels (P010→NV12, NV12→RGB CHW, RGBA→RGB CHW) for GPU YOLO preprocess.
#[cfg(all(
    feature = "gpu",
    any(target_os = "linux", target_os = "windows"),
    any(feature = "ort", feature = "tensorrt-native", test)
))]
mod cuda_kernels;
// Standalone native CoreML inference (Apple Neural Engine / GPU / CPU).
#[cfg(all(feature = "coreml", any(target_os = "macos", target_os = "ios")))]
mod coreml_inference;
// Standalone native Apple Core AI inference (macOS 27+ / iOS 27+ via Swift bridge).
#[cfg(feature = "coreai")]
mod coreai_inference;
// Metal compute pipeline (NV12 → CHW f32 preprocess).
#[cfg(all(
    feature = "gpu",
    any(feature = "coreml", feature = "ort"),
    target_os = "macos"
))]
mod metal_compute;
// wgpu compute preprocessing (NV12 → CHW f32). Universal path for
// DirectML / non-CUDA detection on any GPU with wgpu support.
#[cfg(feature = "gpu")]
pub mod wgpu_preprocess;

// Re-export portable sessions and composable detectors at crate root.
#[cfg(feature = "coreai")]
pub use coreai_inference::{
    CoreAiComputeUnits, CoreAiSession, CoreAiSessionOptions, find_coreml_fallback_sibling,
    is_coreai_available,
};
#[cfg(all(feature = "coreml", any(target_os = "macos", target_os = "ios")))]
pub use coreml_inference::{CoreMlComputeUnits, CoreMlSession, CoreMlSessionOptions};
#[cfg(feature = "ort")]
pub use detectors::cpu::CpuYoloDetector;
pub use detectors::generic::{
    DetectorHead, SessionDetector, infer_detector_head, infer_detector_head_with_end2end,
    inspect_image_input,
};
#[cfg(all(
    feature = "gpu",
    any(feature = "coreml", feature = "ort"),
    target_os = "macos"
))]
pub use detectors::metal::MetalYoloDetector;
#[cfg(feature = "ncnn")]
pub use detectors::ncnn::{NcnnSession, NcnnYoloDetector};
#[cfg(all(
    feature = "gpu",
    feature = "ort",
    any(target_os = "linux", target_os = "windows")
))]
pub use detectors::ort_gpu::OrtGpuDetector;
#[cfg(feature = "tensorrt-native")]
pub use detectors::trt::{TrtGpuDetector, TrtSession};

// Re-export shared utilities and runtime capability probes.
pub use detectors::read_labels_file;
#[cfg(feature = "ort")]
pub use ort_session::{DevicePreference, OrtSession, OrtSessionOptions, SessionError};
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
    detectors::names::parse_names_dict_string(names)
}

/// Return tuple for [`__fuzz_validate_coreml_tensor_layout`].
#[doc(hidden)]
pub type __FuzzCoreMlLayout = (Vec<usize>, Vec<usize>, usize, usize, bool);

/// Fuzz entry-point re-export for CoreML arbitrary-rank tensor stride validation.
#[doc(hidden)]
pub fn __fuzz_validate_coreml_tensor_layout(
    shape: &[i64],
    strides: &[i64],
    count: i64,
) -> Result<__FuzzCoreMlLayout, String> {
    let layout = detectors::validate_coreml_tensor_layout(shape, strides, count)?;
    Ok((
        layout.shape,
        layout.strides,
        layout.logical_elements,
        layout.required_elements,
        layout.contiguous,
    ))
}
