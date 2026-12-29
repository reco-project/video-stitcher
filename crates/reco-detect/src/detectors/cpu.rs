//! YOLO ONNX detector for object detection on CPU frames.
//!
//! Runs a YOLO model exported with end-to-end NMS (output shape `[1, N, 6]`).
//! Preprocessing uses [`CpuPreprocessor`] with the frame's authoritative
//! [`YuvColor`] metadata (BT.601 / BT.709 / BT.2020, full or limited range,
//! YUV420P or strided NV12) or packed RGBA input.

use std::path::Path;

use ort::session::Session;
use ort::value::TensorRef;
use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame, YuvView};
use reco_core::geometry::CameraIndex;

use crate::preprocess::{CpuPreprocessor, NormalizeMode, ResizeMode};

use super::postprocess;

/// YOLO-based object detector using ONNX Runtime on CPU.
///
/// Loads an exported YOLO model (`.onnx`) and runs inference on host camera
/// frames. The model must have end-to-end NMS built in (output shape
/// `[1, N, 6]` where each detection is `[x1, y1, x2, y2, confidence, class_id]`
/// in pixel coordinates).
pub struct CpuYoloDetector {
    session: Session,
    input_size: u32,
    confidence_threshold: f32,
    labels: Vec<String>,
    execution_provider: String,
    preprocessor: CpuPreprocessor,
}

impl CpuYoloDetector {
    /// Load a YOLO ONNX model with custom confidence threshold and class labels.
    ///
    /// If `labels` is empty, labels are auto-detected from the model's `names`
    /// metadata field (Ultralytics convention).
    /// Runs one warmup inference so model execution failures propagate at initialization.
    pub fn with_config(
        path: impl AsRef<Path>,
        confidence_threshold: f32,
        labels: Vec<String>,
    ) -> Result<Self, crate::SessionError> {
        let crate::ort_session::CreatedOrtSession {
            mut session,
            input_size,
            labels,
            placement,
        } = crate::ort_session::create_ort_session(path.as_ref(), labels)?;
        let execution_provider = placement.label;

        let preprocessor = CpuPreprocessor::new(
            (input_size, input_size),
            ResizeMode::YOLO_LETTERBOX,
            NormalizeMode::Scale01,
        )
        .map_err(|e| crate::SessionError::UnsupportedModel(e.to_string()))?;

        let sz = input_size as usize;
        let warmup = vec![114.0 / 255.0_f32; 3 * sz * sz];
        // Provider registration and model loading do not prove its kernels can execute.
        let input = TensorRef::from_array_view(([1, 3, sz, sz], warmup.as_slice()))?;
        session.run(ort::inputs![input])?;

        log::info!(
            "CpuYoloDetector loaded: ep={}, input={}x{}, {} classes, conf_thresh={}",
            execution_provider,
            input_size,
            input_size,
            labels.len(),
            confidence_threshold,
        );

        Ok(Self {
            session,
            input_size,
            confidence_threshold,
            labels,
            execution_provider,
            preprocessor,
        })
    }

    /// Model input size (square dimension, e.g. 640 or 1280).
    pub fn input_size(&self) -> u32 {
        self.input_size
    }

    fn run_tensor(
        &mut self,
        camera: CameraIndex,
        data: &[f32],
        scale: f32,
        pad_x: f32,
        pad_y: f32,
        src_width: u32,
        src_height: u32,
    ) -> Result<Vec<Detection>, DetectorError> {
        let sz = self.input_size as usize;
        let input_tensor = TensorRef::from_array_view(([1, 3, sz, sz], data))
            .map_err(|e| DetectorError::InferenceFailed(format!("tensor build: {e}")))?;

        let outputs = {
            reco_core::profile_scope!("yolo_inference");
            self.session
                .run(ort::inputs![input_tensor])
                .map_err(|e| DetectorError::InferenceFailed(format!("ort run: {e}")))?
        };

        let (shape, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| DetectorError::InferenceFailed(format!("output extract: {e}")))?;
        let n = super::detection_count(shape)?;

        let detections = postprocess(
            slice,
            n,
            camera,
            self.confidence_threshold,
            scale,
            pad_x,
            pad_y,
            src_width,
            src_height,
        );
        drop(outputs);

        super::log_detections("", camera, &detections, &self.labels);
        Ok(detections)
    }

    /// CPU YUV preprocessing and inference, preserving inference errors for the caller.
    fn detect_raw(
        &mut self,
        camera: CameraIndex,
        frame: &YuvView<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        reco_core::profile_scope!("yolo_detect");

        let (tensor, xf) = {
            reco_core::profile_scope!("yolo_preprocess");
            self.preprocessor.preprocess_yuv(frame)?
        };
        let sz = self.input_size as usize;
        let input_tensor = TensorRef::from_array_view(([1, 3, sz, sz], tensor))
            .map_err(|e| DetectorError::InferenceFailed(format!("tensor build: {e}")))?;

        let outputs = {
            reco_core::profile_scope!("yolo_inference");
            self.session
                .run(ort::inputs![input_tensor])
                .map_err(|e| DetectorError::InferenceFailed(format!("ort run: {e}")))?
        };

        let (shape, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| DetectorError::InferenceFailed(format!("output extract: {e}")))?;
        let n = super::detection_count(shape)?;

        let detections = postprocess(
            slice,
            n,
            camera,
            self.confidence_threshold,
            xf.scale_x,
            xf.pad_x as f32,
            xf.pad_y as f32,
            frame.width,
            frame.height,
        );
        drop(outputs);

        super::log_detections("", camera, &detections, &self.labels);
        Ok(detections)
    }

    fn detect_rgba(
        &mut self,
        camera: CameraIndex,
        data: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<Detection>, DetectorError> {
        reco_core::profile_scope!("yolo_detect_rgba");
        let (tensor, xf) = self.preprocessor.preprocess_rgba(data, width, height)?;
        let sz = self.input_size as usize;
        let input_tensor = TensorRef::from_array_view(([1, 3, sz, sz], tensor))
            .map_err(|e| DetectorError::InferenceFailed(format!("tensor build: {e}")))?;

        let outputs = {
            reco_core::profile_scope!("yolo_inference");
            self.session
                .run(ort::inputs![input_tensor])
                .map_err(|e| DetectorError::InferenceFailed(format!("ort run: {e}")))?
        };

        let (shape, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| DetectorError::InferenceFailed(format!("output extract: {e}")))?;
        let n = super::detection_count(shape)?;

        let detections = postprocess(
            slice,
            n,
            camera,
            self.confidence_threshold,
            xf.scale_x,
            xf.pad_x as f32,
            xf.pad_y as f32,
            width,
            height,
        );
        drop(outputs);
        super::log_detections("", camera, &detections, &self.labels);
        Ok(detections)
    }

    fn detect_preprocessed(
        &mut self,
        camera: CameraIndex,
        data: &[f32],
        input_size: u32,
        src_width: u32,
        src_height: u32,
    ) -> Result<Vec<Detection>, DetectorError> {
        reco_core::profile_scope!("yolo_detect_preprocessed");

        if input_size != self.input_size {
            return Err(DetectorError::InferenceFailed(
                "preprocessed tensor dimensions do not match the model".into(),
            ));
        }
        let layout = crate::letterbox::Letterbox::new((src_width, src_height), input_size)?;
        let expected = 3 * (input_size as usize) * (input_size as usize);
        if data.len() != expected {
            return Err(DetectorError::InferenceFailed(format!(
                "PreprocessedChw: expected {expected} floats, got {}",
                data.len()
            )));
        }

        self.run_tensor(
            camera,
            data,
            layout.scale,
            layout.pad_x as f32,
            layout.pad_y as f32,
            src_width,
            src_height,
        )
    }
}

impl Detector for CpuYoloDetector {
    fn name(&self) -> &'static str {
        "ort-cpu"
    }

    fn execution_provider(&self) -> &str {
        &self.execution_provider
    }

    fn detect(
        &mut self,
        camera: CameraIndex,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        match frame {
            DetectorFrame::Yuv(raw) => self.detect_raw(camera, raw),
            DetectorFrame::Rgba {
                data,
                width,
                height,
            } => self.detect_rgba(camera, data, *width, *height),
            DetectorFrame::PreprocessedChw {
                data,
                input_size,
                src_width,
                src_height,
            } => self.detect_preprocessed(camera, data, *input_size, *src_width, *src_height),
            _ => Err(DetectorError::UnsupportedFrameKind),
        }
    }

    fn class_names(&self) -> Option<&[String]> {
        Some(&self.labels)
    }
}

/// Parse class labels from ONNX model's `names` metadata field.
///
/// Ultralytics exports include a `names` field like:
/// `{0: 'person', 1: 'bicycle', 2: 'car', ...}`
///
/// Returns `None` if the metadata is missing or unparseable.
pub(crate) fn parse_onnx_names(session: &Session) -> Option<Vec<String>> {
    let metadata = session.metadata().ok()?;
    let names_str = metadata.custom("names")?;
    super::names::parse_names_dict_string(&names_str)
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod tests {
    use super::*;
    use reco_core::render::color::{YuvColor, YuvMatrix};

    #[test]
    fn preprocessed_coordinates_match_integer_padding_when_shapes_alternate() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("tensor-probe.onnx");
        std::fs::write(&model, super::super::tensor_probe::MODEL).unwrap();
        let mut detector = CpuYoloDetector::with_config(&model, 0.1, Vec::new()).unwrap();
        // Exactly representable by both FP16 providers and the CPU provider.
        let tensor = vec![0.75; 3 * 16 * 16];
        for (camera, size, expected) in [
            (0, (6, 4), (0.46875, 0.609375)),
            (1, (4, 6), (0.515625, 0.53125)),
            (0, (6, 4), (0.46875, 0.609375)),
        ] {
            let detections = detector
                .detect_preprocessed(camera, &tensor, 16, size.0, size.1)
                .unwrap();
            assert_eq!(detections.len(), 1);
            assert_eq!(detections[0].camera, camera);
            assert!((detections[0].center_x - expected.0).abs() < 1e-6);
            assert!((detections[0].center_y - expected.1).abs() < 1e-6);
            assert!((detections[0].confidence - 0.75).abs() < 1e-5);
            let y = vec![200; (size.0 * size.1) as usize];
            let uv = vec![128; (size.0 * size.1 / 2) as usize];
            let raw = YuvView::packed_nv12(
                size.0,
                size.1,
                &y,
                &uv,
                YuvColor {
                    matrix: YuvMatrix::Bt709,
                    full_range: true,
                    ..YuvColor::default()
                },
            );
            let raw_detections = detector.detect_raw(camera, &raw).unwrap();
            assert_eq!(raw_detections.len(), 1);
            assert!((raw_detections[0].center_x - expected.0).abs() < 1e-6);
            assert!((raw_detections[0].center_y - expected.1).abs() < 1e-6);
        }
        assert!(detector.detect_preprocessed(0, &tensor, 8, 6, 4).is_err());
        assert!(detector.detect_preprocessed(0, &tensor, 16, 0, 4).is_err());
        assert!(
            detector
                .detect_preprocessed(0, &tensor[..10], 16, 6, 4)
                .is_err()
        );
    }
}
