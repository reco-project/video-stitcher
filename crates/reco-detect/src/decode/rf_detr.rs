//! Pure-Rust decoder for RF-DETR ONNX exports (`dets` + `labels` matched by tensor name).
//!
//! Per Roboflow's RF-DETR ONNX export specification, `dets` holds normalized
//! `[B, Q, 4]` `(cx, cy, w, h)` boxes in `[0, 1]` and `labels` holds raw
//! `[B, Q, C]` per-class logits decoded via sigmoid.
//!
//! Because pretrained COCO checkpoints keep all 91 foreground slots while custom
//! checkpoints commonly append a background slot at index `num_classes`,
//! `background_class` is explicit rather than inferred from tensor shapes.

use reco_core::detect::detector::{Detection, DetectorError};
use reco_core::detect::inference::SessionOutputs;
use reco_core::geometry::CameraIndex;

use crate::preprocess::geometry::ImageTransform;

/// Explicit decoding configuration for RF-DETR exports.
#[derive(Debug, Clone)]
pub struct RfDetrConfig {
    /// Name of the `[B, Q, 4]` normalized `cxcywh` boxes output tensor.
    pub boxes_output: String,
    /// Name of the `[B, Q, C]` raw logits output tensor.
    pub logits_output: String,
    /// Minimum post-sigmoid confidence in `[0.0, 1.0]`.
    pub confidence_threshold: f32,
    /// Optional background class index to skip (e.g. `Some(num_classes)` for custom
    /// exports with an explicit background slot, or `None` for pretrained 91-slot COCO).
    pub background_class: Option<u16>,
    /// Maximum detections kept per image (sorted by descending confidence).
    pub max_detections: usize,
}

impl RfDetrConfig {
    /// Standard RF-DETR export names (`"dets"`, `"labels"`) with explicit `background_class`.
    pub fn standard(confidence_threshold: f32, background_class: Option<u16>) -> Self {
        Self {
            boxes_output: "dets".into(),
            logits_output: "labels".into(),
            confidence_threshold,
            background_class,
            max_detections: 300,
        }
    }
}

/// Decoder for named RF-DETR `dets` / `labels` outputs.
#[derive(Debug, Clone)]
pub struct RfDetrDecoder {
    config: RfDetrConfig,
}

impl RfDetrDecoder {
    /// Validate and construct an RF-DETR decoder.
    pub fn new(config: RfDetrConfig) -> Result<Self, DetectorError> {
        if !config.confidence_threshold.is_finite()
            || !(0.0..=1.0).contains(&config.confidence_threshold)
        {
            return Err(DetectorError::InferenceFailed(
                "RF-DETR confidence threshold must be finite and in [0, 1]".into(),
            ));
        }
        if config.boxes_output.is_empty()
            || config.logits_output.is_empty()
            || config.boxes_output == config.logits_output
        {
            return Err(DetectorError::InferenceFailed(
                "RF-DETR boxes and logits output names must be distinct and non-empty".into(),
            ));
        }
        Ok(Self { config })
    }

    /// Decode named RF-DETR `SessionOutputs` into per-batch-item detection vectors.
    ///
    /// Always resolves tensors by exact output name so a 3-class model with a
    /// background slot (`[B, Q, 4]` logits) can never be confused with `[B, Q, 4]` boxes.
    pub fn decode_batch(
        &self,
        outputs: &SessionOutputs<'_>,
        views: &[(CameraIndex, ImageTransform)],
    ) -> Result<Vec<Vec<Detection>>, DetectorError> {
        let boxes = outputs.get(&self.config.boxes_output).ok_or_else(|| {
            DetectorError::InferenceFailed(format!(
                "RF-DETR missing boxes output '{}'",
                self.config.boxes_output
            ))
        })?;
        let logits = outputs.get(&self.config.logits_output).ok_or_else(|| {
            DetectorError::InferenceFailed(format!(
                "RF-DETR missing logits output '{}'",
                self.config.logits_output
            ))
        })?;

        let [b_box, q_box, 4] = *boxes.shape() else {
            return Err(DetectorError::InferenceFailed(format!(
                "expected RF-DETR boxes [B, Q, 4], got {:?}",
                boxes.shape()
            )));
        };
        let [b_log, q_log, num_classes] = *logits.shape() else {
            return Err(DetectorError::InferenceFailed(format!(
                "expected RF-DETR logits [B, Q, C], got {:?}",
                logits.shape()
            )));
        };
        if b_box != b_log || q_box != q_log || b_box != views.len() || num_classes == 0 {
            return Err(DetectorError::InferenceFailed(format!(
                "RF-DETR output shape mismatch: boxes={:?}, logits={:?}, views={}",
                boxes.shape(),
                logits.shape(),
                views.len()
            )));
        }
        if num_classes > usize::from(u16::MAX) + 1 {
            return Err(DetectorError::InferenceFailed(format!(
                "RF-DETR class count {num_classes} exceeds u16 range"
            )));
        }

        let boxes_f32 = boxes.data().as_f32().ok_or_else(|| {
            DetectorError::InferenceFailed(format!(
                "expected f32 RF-DETR boxes, got {:?}",
                boxes.dtype()
            ))
        })?;
        let logits_f32 = logits.data().as_f32().ok_or_else(|| {
            DetectorError::InferenceFailed(format!(
                "expected f32 RF-DETR logits, got {:?}",
                logits.dtype()
            ))
        })?;

        let box_stride = q_box * 4;
        let logit_stride = q_log * num_classes;
        let mut results = Vec::with_capacity(b_box);

        for (b, &(camera, transform)) in views.iter().enumerate() {
            let b_slice = &boxes_f32[b * box_stride..(b + 1) * box_stride];
            let l_slice = &logits_f32[b * logit_stride..(b + 1) * logit_stride];
            let mut dets = Vec::new();
            for q in 0..q_box {
                let row = &l_slice[q * num_classes..(q + 1) * num_classes];
                let mut best_score = 0.0f32;
                let mut best_class = None;
                for (c, &raw_logit) in row.iter().enumerate() {
                    let cid = c as u16;
                    if self.config.background_class == Some(cid) || !raw_logit.is_finite() {
                        continue;
                    }
                    let score = sigmoid(raw_logit);
                    if score >= self.config.confidence_threshold && score > best_score {
                        best_score = score;
                        best_class = Some(cid);
                    }
                }
                let Some(class_id) = best_class else {
                    continue;
                };
                let bb = &b_slice[q * 4..q * 4 + 4];
                if !bb.iter().all(|v| v.is_finite()) {
                    continue;
                }
                let Some((cx, cy, w, h)) =
                    transform.norm_cxcywh_to_src_norm(bb[0], bb[1], bb[2], bb[3])
                else {
                    continue;
                };
                if !(0.0..=1.0).contains(&cx) || !(0.0..=1.0).contains(&cy) || w <= 0.0 || h <= 0.0
                {
                    continue;
                }
                dets.push(Detection {
                    camera,
                    class_id,
                    confidence: best_score,
                    center_x: cx,
                    center_y: cy,
                    width: w.min(1.0),
                    height: h.min(1.0),
                });
            }
            dets.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
            dets.truncate(self.config.max_detections);
            results.push(dets);
        }
        Ok(results)
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocess::geometry::ResizeMode;
    use reco_core::detect::inference::TensorView;

    #[test]
    fn three_class_rf_detr_matches_by_name_not_shape_and_respects_background_slot() {
        // 3 foreground classes + 1 background slot gives [1, 2, 4] logits, matching boxes shape.
        // Put labels first to verify name-based lookup never swaps them.
        let boxes = [0.25f32, 0.50, 0.10, 0.20, 0.75, 0.50, 0.15, 0.25];
        let logits = [
            -5.0f32, 3.0, -5.0,
            10.0, // query 0: class 1 strong, slot 3 (bg) strongest -> bg skipped!
            -5.0, -5.0, -5.0, 8.0, // query 1: only bg slot high -> filtered out
        ];
        let outputs = SessionOutputs::new(vec![
            ("labels", TensorView::f32(&[1, 2, 4], &logits).unwrap()),
            ("dets", TensorView::f32(&[1, 2, 4], &boxes).unwrap()),
        ])
        .unwrap();

        let xf = ImageTransform::new((1920, 1080), (560, 560), ResizeMode::Stretch).unwrap();
        let dec = RfDetrDecoder::new(RfDetrConfig::standard(0.5, Some(3))).unwrap();
        let dets = dec.decode_batch(&outputs, &[(0, xf)]).unwrap();
        assert_eq!(dets[0].len(), 1);
        assert_eq!(dets[0][0].class_id, 1);
        assert!((dets[0][0].center_x - 0.25).abs() < 1e-6);

        // With background_class = None (e.g. pretrained COCO keeping all slots),
        // slot 3 IS kept as foreground class 3.
        let dec_no_bg = RfDetrDecoder::new(RfDetrConfig::standard(0.5, None)).unwrap();
        let dets_no_bg = dec_no_bg.decode_batch(&outputs, &[(0, xf)]).unwrap();
        assert_eq!(dets_no_bg[0].len(), 2);
        assert_eq!(dets_no_bg[0][0].class_id, 3);
    }
}
