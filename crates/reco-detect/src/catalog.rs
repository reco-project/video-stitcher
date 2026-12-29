//! Declarative inference backend catalog for `reco-detect`.
//!
//! Each supported detection backend is described once in
//! [`ALL_DETECTOR_BACKENDS`] with its runtime family, platform availability,
//! Cargo feature gate, zero-copy input residency, and model format contract.
//! This single table drives:
//! - ONNX Runtime execution provider registration order in `ort_session`
//! - Runtime capability introspection (`probe_capabilities` / `reco info --json`)
//! - Code-generated documentation (`docs/generated/detectors.json` via
//!   `RECO_UPDATE_DOCS=1`)

/// Inference runtime family backing a detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DetectorRuntime {
    /// ONNX Runtime execution provider (CPU, CUDA, TensorRT, DirectML, CoreML).
    OnnxRuntime,
    /// Direct NVIDIA TensorRT engine runtime without ONNX Runtime.
    TensorRtNative,
    /// Native Apple CoreML framework with Metal compute preprocessing.
    CoreMlNative,
    /// Native Apple Core AI framework (macOS 27+ / iOS 27+) via Swift bridge.
    CoreAiNative,
    /// Lightweight NCNN CPU runtime (ARM / Raspberry Pi / cross-platform).
    Ncnn,
}

impl DetectorRuntime {
    /// Human-readable runtime label for documentation and CLI output.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::OnnxRuntime => "ONNX Runtime",
            Self::TensorRtNative => "TensorRT (native)",
            Self::CoreMlNative => "CoreML (native)",
            Self::CoreAiNative => "Core AI (native)",
            Self::Ncnn => "NCNN",
        }
    }
}

/// ONNX Runtime execution provider identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrtExecutionProvider {
    /// NVIDIA TensorRT execution provider.
    TensorRt,
    /// NVIDIA CUDA execution provider.
    Cuda,
    /// Windows DirectML execution provider.
    DirectMl,
    /// Built-in CPU execution provider fallback.
    Cpu,
}

/// Declarative specification of one detection backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DetectorBackendSpec {
    /// Stable identifier used in JSON catalogs and capability reports.
    pub(crate) id: &'static str,
    /// Display name (matches ORT provider report names for ONNX Runtime EPs).
    pub(crate) name: &'static str,
    /// Underlying inference runtime family.
    pub(crate) runtime: DetectorRuntime,
    /// Corresponding ONNX Runtime execution provider, if this entry runs via ORT.
    pub(crate) ort_ep: Option<OrtExecutionProvider>,
    /// Selection priority within its runtime family (lower runs first).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) priority: u8,
    /// Target operating systems where this backend applies.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) platforms: &'static [&'static str],
    /// Cargo feature that enables this backend in `reco-detect`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) cargo_feature: &'static str,
    /// Whether inference executes on a GPU or hardware accelerator.
    pub(crate) gpu_accelerated: bool,
    /// Zero-copy GPU input residencies accepted directly by this backend
    /// (empty for host-memory inputs).
    pub(crate) zero_copy_inputs: &'static [&'static str],
    /// Accepted model artifact formats (extensions or directory layout).
    pub(crate) model_formats: &'static [&'static str],
    /// Concise contract summary for docs and introspection.
    pub(crate) summary: &'static str,
}

impl DetectorBackendSpec {
    /// Whether this backend is compiled and active in the current build.
    pub(crate) const fn is_compiled(&self) -> bool {
        match self.ort_ep {
            Some(OrtExecutionProvider::TensorRt) => cfg!(feature = "tensorrt"),
            Some(OrtExecutionProvider::Cuda) => cfg!(feature = "cuda"),
            // Windows ORT builds unconditionally link DirectML, but DirectML
            // cannot coexist with TensorRT or CUDA EPs in the same ORT session.
            Some(OrtExecutionProvider::DirectMl) => cfg!(all(
                feature = "ort",
                target_os = "windows",
                not(any(feature = "tensorrt", feature = "cuda"))
            )),
            Some(OrtExecutionProvider::Cpu) => cfg!(feature = "ort"),
            None => match self.runtime {
                DetectorRuntime::TensorRtNative => cfg!(feature = "tensorrt-native"),
                DetectorRuntime::CoreMlNative => {
                    cfg!(all(
                        feature = "coreml",
                        any(target_os = "macos", target_os = "ios")
                    ))
                }
                DetectorRuntime::CoreAiNative => {
                    cfg!(all(
                        feature = "coreai",
                        any(target_os = "macos", target_os = "ios")
                    ))
                }
                DetectorRuntime::Ncnn => cfg!(feature = "ncnn"),
                DetectorRuntime::OnnxRuntime => false,
            },
        }
    }

    /// Whether this backend can consume CUDA device-memory input directly.
    #[cfg(feature = "ort")]
    pub(crate) fn supports_cuda_input(&self) -> bool {
        self.zero_copy_inputs.contains(&"cuda")
    }
}

/// Complete catalog of supported detection backends, ordered by registration
/// priority within each runtime family.
pub(crate) const ALL_DETECTOR_BACKENDS: &[DetectorBackendSpec] = &[
    DetectorBackendSpec {
        id: "ort-tensorrt",
        name: "TensorRT",
        runtime: DetectorRuntime::OnnxRuntime,
        ort_ep: Some(OrtExecutionProvider::TensorRt),
        priority: 1,
        platforms: &["linux", "windows"],
        cargo_feature: "tensorrt",
        gpu_accelerated: true,
        zero_copy_inputs: &["cuda"],
        model_formats: &[".onnx"],
        summary: "ONNX Runtime TensorRT execution provider with FP16 engine caching and fused CUDA preprocessing on NVIDIA GPUs.",
    },
    DetectorBackendSpec {
        id: "ort-cuda",
        name: "CUDA",
        runtime: DetectorRuntime::OnnxRuntime,
        ort_ep: Some(OrtExecutionProvider::Cuda),
        priority: 2,
        platforms: &["linux", "windows"],
        cargo_feature: "cuda",
        gpu_accelerated: true,
        zero_copy_inputs: &["cuda"],
        model_formats: &[".onnx"],
        summary: "ONNX Runtime CUDA execution provider with fused GPU NV12/P010 preprocessing on NVIDIA GPUs.",
    },
    DetectorBackendSpec {
        id: "ort-directml",
        name: "DirectML",
        runtime: DetectorRuntime::OnnxRuntime,
        ort_ep: Some(OrtExecutionProvider::DirectMl),
        priority: 3,
        platforms: &["windows"],
        cargo_feature: "ort",
        gpu_accelerated: true,
        zero_copy_inputs: &["wgpu"],
        model_formats: &[".onnx"],
        summary: "ONNX Runtime DirectML execution provider on Windows (adapter-matched or HighPerformance) paired with wgpu GPU preprocessing.",
    },
    DetectorBackendSpec {
        id: "ort-cpu",
        name: "CPU",
        runtime: DetectorRuntime::OnnxRuntime,
        ort_ep: Some(OrtExecutionProvider::Cpu),
        priority: 4,
        platforms: &["linux", "macos", "windows"],
        cargo_feature: "ort",
        gpu_accelerated: false,
        zero_copy_inputs: &["wgpu"],
        model_formats: &[".onnx"],
        summary: "ONNX Runtime CPU execution provider; universal fallback across all platforms, optionally fed by wgpu GPU preprocessing.",
    },
    DetectorBackendSpec {
        id: "tensorrt-native",
        name: "TensorRT (native)",
        runtime: DetectorRuntime::TensorRtNative,
        ort_ep: None,
        priority: 1,
        platforms: &["linux"],
        cargo_feature: "tensorrt-native",
        gpu_accelerated: true,
        zero_copy_inputs: &["cuda", "nvmm"],
        model_formats: &[".engine"],
        summary: "Direct TensorRT engine runtime without ONNX Runtime dependency; supports multi-tensor, CUDA, and Jetson NVMM inputs.",
    },
    DetectorBackendSpec {
        id: "coreml-native",
        name: "CoreML (native)",
        runtime: DetectorRuntime::CoreMlNative,
        ort_ep: None,
        priority: 1,
        platforms: &["macos", "ios"],
        cargo_feature: "coreml",
        gpu_accelerated: true,
        zero_copy_inputs: &["metal"],
        model_formats: &[".mlmodelc", ".mlpackage"],
        summary: "Standalone native Apple CoreML execution for `.mlmodelc` and cached-compiled `.mlpackage` models with Metal preprocessing.",
    },
    DetectorBackendSpec {
        id: "coreai-native",
        name: "Core AI (native)",
        runtime: DetectorRuntime::CoreAiNative,
        ort_ep: None,
        priority: 1,
        platforms: &["macos", "ios"],
        cargo_feature: "coreai",
        gpu_accelerated: true,
        zero_copy_inputs: &[],
        model_formats: &[".aimodel", ".aimodelc"],
        summary: "Opt-in native Apple Core AI execution (macOS 27+ / iOS 27+) for `.aimodel` and `.aimodelc` bundles via weak-linked Swift bridge, with CoreML fallback on macOS 15-26.",
    },
    DetectorBackendSpec {
        id: "ncnn",
        name: "NCNN",
        runtime: DetectorRuntime::Ncnn,
        ort_ep: None,
        priority: 1,
        platforms: &["linux", "macos"],
        cargo_feature: "ncnn",
        gpu_accelerated: false,
        zero_copy_inputs: &[],
        model_formats: &["ncnn-dir"],
        summary: "Lightweight NCNN CPU runtime optimized for ARM / Raspberry Pi 5 and low-overhead edge deployments.",
    },
];

/// Return all detector backends compiled into the current binary, in catalog order.
pub(crate) fn compiled_detector_backends() -> Vec<&'static DetectorBackendSpec> {
    ALL_DETECTOR_BACKENDS
        .iter()
        .filter(|spec| spec.is_compiled())
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::path::PathBuf;

    use serde::Serialize;

    use super::*;

    #[derive(Serialize)]
    struct DetectorsDoc {
        schema_version: u32,
        detectors: Vec<DetectorEntry>,
    }

    #[derive(Serialize)]
    struct DetectorEntry {
        id: &'static str,
        name: &'static str,
        runtime: &'static str,
        priority: u8,
        platforms: &'static [&'static str],
        cargo_feature: &'static str,
        gpu_accelerated: bool,
        zero_copy_inputs: &'static [&'static str],
        model_formats: &'static [&'static str],
        summary: &'static str,
    }

    fn docs_json_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("docs/generated/detectors.json")
    }

    #[test]
    fn detector_catalog_invariants_hold() {
        let mut ids = HashSet::new();
        let mut last_ort_priority = 0;
        for spec in ALL_DETECTOR_BACKENDS {
            assert!(
                ids.insert(spec.id),
                "duplicate detector backend id: {}",
                spec.id
            );
            assert!(!spec.name.is_empty());
            assert!(!spec.platforms.is_empty());
            assert!(!spec.model_formats.is_empty());
            assert!(!spec.summary.is_empty());
            if spec.ort_ep.is_some() {
                assert_eq!(spec.runtime, DetectorRuntime::OnnxRuntime);
                assert!(
                    spec.priority > last_ort_priority,
                    "ORT backends must have strictly increasing priority: {}",
                    spec.id
                );
                last_ort_priority = spec.priority;
            } else {
                assert_ne!(spec.runtime, DetectorRuntime::OnnxRuntime);
            }
        }
    }

    #[test]
    fn exported_detector_catalog_matches_docs_json() {
        let doc = DetectorsDoc {
            schema_version: 1,
            detectors: ALL_DETECTOR_BACKENDS
                .iter()
                .map(|spec| DetectorEntry {
                    id: spec.id,
                    name: spec.name,
                    runtime: spec.runtime.label(),
                    priority: spec.priority,
                    platforms: spec.platforms,
                    cargo_feature: spec.cargo_feature,
                    gpu_accelerated: spec.gpu_accelerated,
                    zero_copy_inputs: spec.zero_copy_inputs,
                    model_formats: spec.model_formats,
                    summary: spec.summary,
                })
                .collect(),
        };

        let mut actual = serde_json::to_string_pretty(&doc).expect("serialize detector catalog");
        actual.push('\n');

        let path = docs_json_path();
        if std::env::var_os("RECO_UPDATE_DOCS").is_some() {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("create docs/generated");
            }
            std::fs::write(&path, &actual).expect("write docs/generated/detectors.json");
            return;
        }

        let expected = std::fs::read_to_string(&path).unwrap_or_else(|err| {
            panic!(
                "missing {} ({err}); run `RECO_UPDATE_DOCS=1 cargo test -p reco-detect --lib exported_detector_catalog_matches_docs_json`",
                path.display()
            )
        });
        assert_eq!(
            actual,
            expected,
            "{} is out of date; run `RECO_UPDATE_DOCS=1 cargo test -p reco-detect --lib exported_detector_catalog_matches_docs_json`",
            path.display()
        );
    }
}
