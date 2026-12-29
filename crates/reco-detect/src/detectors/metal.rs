//! Metal-resident YOLO detector for the macOS zero-copy pipeline.
//!
//! Runs NV12 -> CHW float32 letterbox preprocessing on GPU via Metal compute
//! shaders into Apple Silicon unified memory, then executes inference via:
//! - Standalone native CoreML (`.mlmodelc` or cached-compiled `.mlpackage`, `--features coreml`)
//! - Portable ONNX Runtime (`.onnx`, `--features ort`)
//!
//! Input dimensions and output head contracts (end-to-end YOLO or raw pre-NMS
//! YOLO) are read from the loaded model's tensor metadata.

use std::path::Path;

use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
#[cfg(feature = "ort")]
use reco_core::detect::inference::TensorView;
use reco_core::detect::inference::{InferenceSession, SessionOutputs};
use reco_core::geometry::CameraIndex;
use reco_core::gpu::GpuContext;

#[cfg(feature = "coreml")]
use crate::coreml_inference::{CoreMlSession, CoreMlSessionOptions};
use crate::decode::{YoloEndToEndDecoder, YoloRawNmsDecoder};
use crate::detectors::generic::{
    DetectorHead, HealthMonitor, infer_detector_head_with_end2end, inspect_image_input,
};
use crate::metal_compute::MetalPreprocessPipeline;
#[cfg(feature = "ort")]
use crate::ort_session::{OrtSession, OrtSessionOptions};
use crate::preprocess::{ImageTransform, ResizeMode};

enum MetalBackend {
    #[cfg(feature = "coreml")]
    CoreMl(CoreMlSession),
    #[cfg(feature = "ort")]
    Ort(OrtSession),
}

impl MetalBackend {
    fn as_session(&self) -> &dyn InferenceSession {
        match self {
            #[cfg(feature = "coreml")]
            Self::CoreMl(s) => s,
            #[cfg(feature = "ort")]
            Self::Ort(s) => s,
        }
    }

    fn execution_provider(&self) -> &str {
        &self.as_session().info().device
    }

    fn run_tensor<'a>(
        &'a mut self,
        input_name: &str,
        input_size: u32,
        tensor_data: &mut [f32],
    ) -> Result<SessionOutputs<'a>, DetectorError> {
        let sz = input_size as usize;
        let shape = [1usize, 3, sz, sz];
        match self {
            #[cfg(feature = "coreml")]
            Self::CoreMl(session) => {
                // SAFETY: `MetalPreprocessPipeline` owns a shared-memory float32 buffer of
                // `3 * sz * sz` elements valid for the duration of this synchronous call.
                unsafe { session.run_single_f32_ptr(input_name, &shape, tensor_data.as_mut_ptr()) }
            }
            #[cfg(feature = "ort")]
            Self::Ort(session) => {
                reco_core::profile_scope!("metal_ort_inference");
                let view = TensorView::f32(&shape, tensor_data)?;
                session.run(&[(input_name, view)])
            }
        }
    }
}

enum MetalDecoder {
    YoloEndToEnd(YoloEndToEndDecoder),
    YoloRawNms(YoloRawNmsDecoder),
}

impl MetalDecoder {
    fn decode(
        &self,
        outputs: &SessionOutputs<'_>,
        camera: CameraIndex,
        transform: ImageTransform,
    ) -> Result<Vec<Detection>, DetectorError> {
        let (_, tensor) = outputs.first().ok_or_else(|| {
            DetectorError::InferenceFailed("Metal detector model returned zero outputs".into())
        })?;
        let mut batch = match self {
            Self::YoloEndToEnd(d) => d.decode_batch(tensor, &[(camera, transform)])?,
            Self::YoloRawNms(d) => d.decode_batch(tensor, &[(camera, transform)])?,
        };
        Ok(batch.pop().unwrap_or_default())
    }
}

/// YOLO detector that operates on Metal-resident NV12 frames.
pub struct MetalYoloDetector {
    gpu: GpuContext,
    backend: MetalBackend,
    decoder: MetalDecoder,
    input_name: String,
    preprocess: MetalPreprocessPipeline,
    input_size: u32,
    labels: Vec<String>,
    source_sizes: Vec<(u32, u32)>,
    frame_counter: u64,
    health: HealthMonitor,
}

impl MetalYoloDetector {
    /// Create a Metal YOLO detector for `.mlmodelc`, `.mlpackage`, or `.onnx` models.
    ///
    /// `source_sizes` declares the raw dimensions of each camera in projection order.
    pub fn try_new(
        model_path: impl AsRef<Path>,
        gpu: &GpuContext,
        source_sizes: &[(u32, u32)],
        confidence_threshold: f32,
        labels: Vec<String>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if source_sizes.is_empty() || source_sizes.iter().any(|&(w, h)| w == 0 || h == 0) {
            return Err("Metal detector requires nonempty camera dimensions".into());
        }
        let path = model_path.as_ref();
        let is_coreml = path.extension().is_some_and(|ext| {
            ext.eq_ignore_ascii_case("mlmodelc") || ext.eq_ignore_ascii_case("mlpackage")
        });

        let (mut backend, labels, preferred_input_size, end2end) = if is_coreml {
            #[cfg(feature = "coreml")]
            {
                let session = CoreMlSession::load(path, &CoreMlSessionOptions::default())?;
                let resolved_labels = if !labels.is_empty() {
                    labels
                } else if !session.class_names().is_empty() {
                    session.class_names().to_vec()
                } else {
                    vec!["ball".into()]
                };
                (MetalBackend::CoreMl(session), resolved_labels, None, None)
            }
            #[cfg(not(feature = "coreml"))]
            {
                return Err(
                    "CoreML model requires the `coreml` feature to be enabled in reco-detect"
                        .into(),
                );
            }
        } else {
            #[cfg(feature = "ort")]
            {
                let session = OrtSession::load(path, &OrtSessionOptions::default())?;
                let resolved_labels = if !labels.is_empty() {
                    labels
                } else if !session.class_names().is_empty() {
                    session.class_names().to_vec()
                } else {
                    Vec::new()
                };
                let preferred = session.preferred_input_size();
                let end2end = session.is_end2end();
                (
                    MetalBackend::Ort(session),
                    resolved_labels,
                    preferred,
                    end2end,
                )
            }
            #[cfg(not(feature = "ort"))]
            {
                return Err(
                    "ONNX model requires the `ort` feature to be enabled in reco-detect".into(),
                );
            }
        };

        let (input_name, (w, h)) = inspect_image_input(
            backend.as_session(),
            preferred_input_size.unwrap_or((1280, 1280)),
        )?;
        if w != h {
            return Err(format!(
                "MetalYoloDetector requires square input [1, 3, S, S], got {w}x{h}; use SessionDetector for rectangular models"
            )
            .into());
        }
        let input_size = w;
        let head = infer_detector_head_with_end2end(
            backend.as_session(),
            confidence_threshold,
            &labels,
            end2end,
        )?;
        let decoder = match head {
            DetectorHead::YoloEndToEnd {
                confidence_threshold,
            } => MetalDecoder::YoloEndToEnd(YoloEndToEndDecoder::new(confidence_threshold)?),
            DetectorHead::YoloRawNms(cfg) => MetalDecoder::YoloRawNms(YoloRawNmsDecoder::new(cfg)?),
            DetectorHead::RfDetr(_) => {
                return Err(
                    "MetalYoloDetector preprocesses YOLO letterbox [0..1]; use SessionDetector for RF-DETR"
                        .into(),
                );
            }
        };

        for &size in source_sizes {
            ImageTransform::new(size, (input_size, input_size), ResizeMode::YOLO_LETTERBOX)?;
        }
        let preprocess = MetalPreprocessPipeline::new(gpu, input_size)?;
        let warmup_elems = 3usize
            .checked_mul(input_size as usize)
            .and_then(|n| n.checked_mul(input_size as usize))
            .ok_or("Metal warmup tensor size overflow")?;
        let mut warmup_buf = vec![0.0f32; warmup_elems];
        let warmup_out = backend.run_tensor(&input_name, input_size, &mut warmup_buf)?;
        let warmup_xf = ImageTransform::new(
            (input_size, input_size),
            (input_size, input_size),
            ResizeMode::Stretch,
        )?;
        let _ = decoder.decode(&warmup_out, 0, warmup_xf)?;
        log::info!(
            "MetalYoloDetector ready: ep={}, input={}x{}, {} classes, cameras={source_sizes:?}",
            backend.execution_provider(),
            input_size,
            input_size,
            labels.len(),
        );

        Ok(Self {
            gpu: gpu.clone(),
            backend,
            decoder,
            input_name,
            preprocess,
            input_size,
            labels,
            source_sizes: source_sizes.to_vec(),
            frame_counter: 0,
            health: HealthMonitor::new(),
        })
    }
}

impl Detector for MetalYoloDetector {
    fn name(&self) -> &'static str {
        "metal-coreml"
    }

    fn execution_provider(&self) -> &str {
        self.backend.execution_provider()
    }

    fn detect(
        &mut self,
        camera: CameraIndex,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let (cv_pixel_buffer, width, height) = match frame {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            DetectorFrame::Metal {
                cv_pixel_buffer,
                width,
                height,
            } => (*cv_pixel_buffer, *width, *height),
            _ => return Err(DetectorError::UnsupportedFrameKind),
        };

        if self.source_sizes.get(camera) != Some(&(width, height)) {
            return Err(DetectorError::InferenceFailed(
                "Metal camera or dimensions do not match the detector".into(),
            ));
        }
        let transform = ImageTransform::new(
            (width, height),
            (self.input_size, self.input_size),
            ResizeMode::YOLO_LETTERBOX,
        )?;
        reco_core::profile_scope!("metal_yolo_detect");

        let tensor_data = {
            reco_core::profile_scope!("metal_preprocess");
            // SAFETY: caller guarantees `cv_pixel_buffer` is valid for this synchronous call.
            unsafe {
                self.preprocess
                    .preprocess(cv_pixel_buffer, (width, height), &self.gpu)
            }
            .map_err(|e| DetectorError::InferenceFailed(format!("metal preprocess: {e}")))?
        };

        let outputs = self
            .backend
            .run_tensor(&self.input_name, self.input_size, tensor_data)?;
        let detections = self.decoder.decode(&outputs, camera, transform)?;
        let backend_name = self.backend.as_session().info().runtime;
        self.health.record(backend_name, detections.len());

        super::log_detections("Metal ", camera, &detections, &self.labels);

        self.frame_counter += 1;
        if self.frame_counter.is_multiple_of(60) {
            self.preprocess.flush_cache();
        }

        Ok(detections)
    }

    fn class_names(&self) -> Option<&[String]> {
        Some(&self.labels)
    }
}
