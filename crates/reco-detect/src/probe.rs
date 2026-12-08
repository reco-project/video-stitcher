//! Runtime capability probing for detection backends and ONNX Runtime EPs.
//!
//! Uses the same provider configuration as model creation. Registration is not
//! a guarantee that a particular model or input residency is supported.

use serde::Serialize;

use crate::catalog::{DetectorBackendSpec, compiled_detector_backends};

/// ONNX Runtime execution providers registered at runtime, in preference order.
///
/// The GUI and `reco info` use this information before a model has been selected.
#[derive(Debug, Clone, Serialize)]
pub struct AiProbeResult {
    /// Successfully registered providers, including ORT's CPU fallback.
    pub providers: Vec<String>,
    /// Runtime or provider registration failures.
    pub errors: Vec<String>,
}

impl AiProbeResult {
    /// Whether ORT and at least its CPU fallback are available.
    pub fn is_available(&self) -> bool {
        !self.providers.is_empty()
    }
}

/// Summary of one detector backend compiled into the current binary.
#[derive(Debug, Clone, Serialize)]
pub struct DetectorBackendStatus {
    /// Stable catalog identifier.
    pub id: &'static str,
    /// Display name.
    pub name: &'static str,
    /// Inference runtime family label.
    pub runtime: &'static str,
    /// Whether inference executes on a GPU or hardware accelerator.
    pub gpu_accelerated: bool,
    /// Zero-copy GPU input residencies accepted directly by this backend.
    pub zero_copy_inputs: &'static [&'static str],
    /// Accepted model artifact formats.
    pub model_formats: &'static [&'static str],
    /// Concise contract summary.
    pub summary: &'static str,
}

impl DetectorBackendStatus {
    fn from_spec(spec: &'static DetectorBackendSpec) -> Self {
        Self {
            id: spec.id,
            name: spec.name,
            runtime: spec.runtime.label(),
            gpu_accelerated: spec.gpu_accelerated,
            zero_copy_inputs: spec.zero_copy_inputs,
            model_formats: spec.model_formats,
            summary: spec.summary,
        }
    }
}

/// Full runtime detection capability summary for the current build and host.
#[derive(Debug, Clone, Serialize)]
pub struct DetectorCapabilities {
    /// Detector backends compiled into this binary, in catalog order.
    pub compiled_backends: Vec<DetectorBackendStatus>,
    /// Live ONNX Runtime execution provider probe (`None` when compiled without `ort`).
    pub ort_probe: Option<AiProbeResult>,
}

/// Probe ONNX Runtime execution provider registration without loading a model.
///
/// Model compilation and inference can still fail after successful registration.
/// This probe does not initialize or certify native TensorRT engine files.
pub fn probe_execution_providers() -> AiProbeResult {
    #[cfg(feature = "ort")]
    {
        match crate::ort_session::session_builder(false, None) {
            Ok((_, report)) => report,
            Err(error) => AiProbeResult {
                providers: Vec::new(),
                errors: vec![error.to_string()],
            },
        }
    }
    #[cfg(not(feature = "ort"))]
    {
        AiProbeResult {
            providers: Vec::new(),
            errors: vec!["ONNX Runtime support not compiled in this build".into()],
        }
    }
}

/// Probe compiled detector backends and (when `ort` is enabled) live ONNX Runtime EPs.
pub fn probe_capabilities() -> DetectorCapabilities {
    let compiled_backends = compiled_detector_backends()
        .into_iter()
        .map(DetectorBackendStatus::from_spec)
        .collect();
    #[cfg(feature = "ort")]
    let ort_probe = Some(probe_execution_providers());
    #[cfg(not(feature = "ort"))]
    let ort_probe = None;

    DetectorCapabilities {
        compiled_backends,
        ort_probe,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "ort")]
    #[test]
    fn probe_agrees_with_runtime_gate() {
        let result = probe_execution_providers();
        if crate::ort_session::ort_runtime_available().is_ok() {
            assert!(result.providers.contains(&"CPU".to_string()));
            assert!(result.is_available());
        } else {
            assert!(!result.is_available());
            assert!(!result.errors.is_empty());
        }
    }

    #[test]
    fn capabilities_probe_serializes_cleanly() {
        let caps = probe_capabilities();
        let json = serde_json::to_string(&caps).expect("serialize DetectorCapabilities");
        assert!(json.contains("compiled_backends"));
        #[cfg(feature = "ort")]
        assert!(caps.ort_probe.is_some());
        #[cfg(not(feature = "ort"))]
        assert!(caps.ort_probe.is_none());
    }
}
