//! YOLO ONNX detector for ball detection on raw camera frames.
//!
//! Runs a YOLOv26n model exported with end-to-end NMS (output shape `[1, 300, 6]`).
//! Pre-processing converts YUV camera frames to RGB, letterboxes to the model's
//! input size, and normalizes to `[0, 1]`. Post-processing maps detections back
//! to normalized camera coordinates.
//!
//! ## Canonical preprocessing spec (all backends must match)
//!
//! - **Color**: BT.601 full-range YUV -> RGB (matches JPEG/OpenCV
//!   training pipeline)
//! - **Resize**: bilinear interpolation
//! - **Letterbox**: grey fill at `rgb(114, 114, 114)`, centered
//! - **Normalize**: divide by 255.0 to `[0, 1]`
//! - **Layout**: CHW float32, `[1, 3, H, W]`

use std::path::Path;

use ort::session::Session;
use ort::value::TensorRef;
use reco_core::detect::detector::{
    ChromaPlanes, Detection, Detector, DetectorError, DetectorFrame, YuvView,
};
use reco_core::geometry::CameraIndex;

use super::postprocess;

/// YOLO-based object detector using ONNX Runtime on CPU.
///
/// Loads an exported YOLO model (`.onnx`) and runs inference on raw camera
/// frames. The model must have end-to-end NMS built in (output shape
/// `[1, N, 6]` where each detection is `[x1, y1, x2, y2, confidence, class_id]`
/// in pixel coordinates).
pub struct CpuYoloDetector {
    session: Session,
    input_size: u32,
    confidence_threshold: f32,
    labels: Vec<String>,
    execution_provider: String,
    /// Pre-allocated preprocess scratch for `3 * input_size * input_size`
    /// f32 (4.9 MB at sz=640). A fresh allocation per frame is a
    /// measurable hotspot; this buffer is filled in place and handed
    /// to `TensorRef::from_array_view` without moving ownership.
    rgb_chw_buf: Vec<f32>,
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

        let sz = input_size as usize;
        let rgb_chw_buf = vec![114.0 / 255.0_f32; 3 * sz * sz];
        // Provider registration and model loading do not prove its kernels can execute.
        let input = TensorRef::from_array_view(([1, 3, sz, sz], rgb_chw_buf.as_slice()))?;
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
            rgb_chw_buf,
        })
    }

    /// Model input size (square dimension, e.g. 640 or 1280).
    pub fn input_size(&self) -> u32 {
        self.input_size
    }

    /// Fill `self.rgb_chw_buf` from a raw YUV frame: flat RGB float32 in
    /// CHW layout, letterboxed to `input_size x input_size`, normalized
    /// to `[0, 1]`. The buffer is reused across frames so no allocation
    /// happens per call.
    ///
    /// Returns `(scale, pad_x, pad_y)` for mapping detection coordinates
    /// back to the original frame.
    fn preprocess(&mut self, frame: &YuvView<'_>) -> Result<(f32, f32, f32), DetectorError> {
        let crate::letterbox::Letterbox {
            scale,
            width: new_w,
            height: new_h,
            pad_x,
            pad_y,
        } = crate::letterbox::Letterbox::new((frame.width, frame.height), self.input_size)?;

        let sz = self.input_size as usize;

        // Refill grey pad. Resetting the whole buffer is cheaper than
        // tracking which pixels were last written — at 640×640×3 f32
        // this is a single ~5 MB contiguous write ~2× / sec at 30 fps
        // on the detection interval, not per-frame.
        let grey = 114.0 / 255.0_f32;
        self.rgb_chw_buf.fill(grey);

        let plane = sz * sz;

        let w_max = frame.width - 1;
        let h_max = frame.height - 1;

        for dy in 0..new_h {
            for dx in 0..new_w {
                // Bilinear interpolation: map destination pixel to
                // fractional source coordinates, sample 4 neighbors.
                let src_x = (dx as f32) / scale;
                let src_y = (dy as f32) / scale;
                let x0 = (src_x.floor() as u32).min(w_max);
                let y0 = (src_y.floor() as u32).min(h_max);
                let x1 = (x0 + 1).min(w_max);
                let y1 = (y0 + 1).min(h_max);
                let fx = src_x - src_x.floor();
                let fy = src_y - src_y.floor();

                let sample_rgb = |sx: u32, sy: u32| -> (f32, f32, f32) {
                    let y_val = frame.y[(sy * frame.width + sx) as usize] as f32;
                    let (u_val, v_val) = chroma_sample(frame, sx, sy);
                    // BT.601 full-range YUV -> RGB (matches JPEG/OpenCV
                    // training pipeline)
                    let r = (y_val + 1.402 * (v_val - 128.0)).clamp(0.0, 255.0);
                    let g = (y_val - 0.344136 * (u_val - 128.0) - 0.714136 * (v_val - 128.0))
                        .clamp(0.0, 255.0);
                    let b = (y_val + 1.772 * (u_val - 128.0)).clamp(0.0, 255.0);
                    (r, g, b)
                };

                let (r00, g00, b00) = sample_rgb(x0, y0);
                let (r10, g10, b10) = sample_rgb(x1, y0);
                let (r01, g01, b01) = sample_rgb(x0, y1);
                let (r11, g11, b11) = sample_rgb(x1, y1);

                let lerp = |a: f32, b: f32, c: f32, d: f32| -> f32 {
                    a * (1.0 - fx) * (1.0 - fy)
                        + b * fx * (1.0 - fy)
                        + c * (1.0 - fx) * fy
                        + d * fx * fy
                };
                let r = lerp(r00, r10, r01, r11);
                let g = lerp(g00, g10, g01, g11);
                let b = lerp(b00, b10, b01, b11);

                let ox = (pad_x + dx) as usize;
                let oy = (pad_y + dy) as usize;

                self.rgb_chw_buf[oy * sz + ox] = r / 255.0;
                self.rgb_chw_buf[plane + oy * sz + ox] = g / 255.0;
                self.rgb_chw_buf[2 * plane + oy * sz + ox] = b / 255.0;
            }
        }

        Ok((scale, pad_x as f32, pad_y as f32))
    }
}

/// Sample chroma (U, V) values at a given pixel position.
fn chroma_sample(frame: &YuvView<'_>, x: u32, y: u32) -> (f32, f32) {
    let cx = (x / 2) as usize;
    let cy = (y / 2) as usize;
    let cw = (frame.width / 2) as usize;

    match &frame.chroma {
        ChromaPlanes::Yuv420p { u, v } => {
            let idx = cy * cw + cx;
            (u[idx] as f32, v[idx] as f32)
        }
        ChromaPlanes::Nv12 { uv } => {
            // Interleaved: U at even indices, V at odd indices.
            let idx = cy * (frame.width as usize) + cx * 2;
            (uv[idx] as f32, uv[idx + 1] as f32)
        }
    }
}

impl CpuYoloDetector {
    /// CPU YUV preprocessing and inference, preserving inference errors for the caller.
    fn detect_raw(
        &mut self,
        camera: CameraIndex,
        frame: &YuvView<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        reco_core::profile_scope!("yolo_detect");

        let (scale, pad_x, pad_y) = {
            reco_core::profile_scope!("yolo_preprocess");
            self.preprocess(frame)?
        };

        let sz = self.input_size as usize;
        let input_tensor =
            TensorRef::from_array_view(([1, 3, sz, sz], self.rgb_chw_buf.as_slice()))
                .map_err(|e| DetectorError::InferenceFailed(format!("tensor build: {e}")))?;

        let outputs = {
            reco_core::profile_scope!("yolo_inference");
            self.session
                .run(ort::inputs![input_tensor])
                .map_err(|e| DetectorError::InferenceFailed(format!("ort run: {e}")))?
        };

        // Borrow the output tensor's backing buffer instead of cloning
        // it into a Vec. `outputs` owns it; postprocess finishes before
        // the drop below.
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
            frame.width,
            frame.height,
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
        let sz = input_size as usize;
        let expected = self.rgb_chw_buf.len();
        if data.len() != expected {
            return Err(DetectorError::InferenceFailed(format!(
                "PreprocessedChw: expected {expected} floats, got {}",
                data.len()
            )));
        }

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
            layout.scale,
            layout.pad_x as f32,
            layout.pad_y as f32,
            src_width,
            src_height,
        );
        drop(outputs);

        Ok(detections)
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
    parse_names_dict_string(&names_str)
}

/// Maximum class count accepted when building a dense label vector.
///
/// The ONNX `names` metadata is
/// attacker-controlled (user-supplied model file). A crafted entry
/// like `{9999999999: 'ball'}` would drive a multi-GB
/// `Vec::with_capacity` and a matching loop. Cap the dense index at
/// a generous ceiling - realistic models top out at ~1200 classes
/// (LVIS); 10_000 leaves comfortable headroom while rejecting the
/// OOM primitive.
const MAX_CLASS_COUNT: usize = 10_000;

/// Pure string parser for Ultralytics-style `names` metadata.
///
/// Extracted from [`parse_onnx_names`] so the OOM guard can be
/// exercised without spinning up an ONNX session.
pub(crate) fn parse_names_dict_string(names_str: &str) -> Option<Vec<String>> {
    // Parse Python-dict-style string: {0: 'person', 1: 'bicycle', ...}
    let inner = names_str.trim().strip_prefix('{')?.strip_suffix('}')?;
    if inner.is_empty() {
        return None;
    }

    let mut labels: Vec<(usize, String)> = inner
        .split(',')
        .filter_map(|entry| {
            let entry = entry.trim();
            let (idx_str, name) = entry.split_once(':')?;
            let idx: usize = idx_str.trim().parse().ok()?;
            let name = name.trim().trim_matches('\'').trim_matches('"').to_string();
            Some((idx, name))
        })
        .collect();

    labels.sort_by_key(|(idx, _)| *idx);

    let max_idx = labels.last()?.0;
    if max_idx >= MAX_CLASS_COUNT {
        log::warn!(
            "parse_onnx_names: max class index {max_idx} exceeds cap {MAX_CLASS_COUNT}; \
             refusing to build dense label vector (possible malicious model metadata)"
        );
        return None;
    }
    let mut result = Vec::with_capacity(max_idx + 1);
    let mut label_iter = labels.into_iter().peekable();
    for i in 0..=max_idx {
        if label_iter.peek().is_some_and(|(idx, _)| *idx == i) {
            result.push(label_iter.next().unwrap().1);
        } else {
            result.push(format!("class_{i}"));
        }
    }

    log::info!(
        "Auto-detected {} class labels from model metadata",
        result.len()
    );
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_names_dict_string_valid_and_gap_filling() {
        assert_eq!(
            parse_names_dict_string("{0: 'person', 1: 'bicycle', 2: 'car'}").unwrap(),
            vec!["person", "bicycle", "car"]
        );
        assert_eq!(
            parse_names_dict_string("{0: 'ball', 3: 'goal'}").unwrap(),
            vec!["ball", "class_1", "class_2", "goal"]
        );
        let just_below = MAX_CLASS_COUNT - 1;
        let labels = parse_names_dict_string(&format!("{{0: 'a', {just_below}: 'b'}}")).unwrap();
        assert_eq!(labels.len(), MAX_CLASS_COUNT);
        assert_eq!(labels[0], "a");
        assert_eq!(labels[just_below], "b");
    }

    #[test]
    fn parse_names_dict_string_rejects_malformed_and_oversized_indices() {
        let at_cap = format!("{{{MAX_CLASS_COUNT}: 'class'}}");
        for input in [
            "{}",
            "[0: 'x']",
            "random garbage",
            "{9999999999: 'ball'}",
            at_cap.as_str(),
        ] {
            assert!(
                parse_names_dict_string(input).is_none(),
                "expected None for {input}"
            );
        }
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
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
            let raw = YuvView {
                y: &y,
                chroma: ChromaPlanes::Nv12 { uv: &uv },
                width: size.0,
                height: size.1,
            };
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
