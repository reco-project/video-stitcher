//! Pure-Rust YOLO decoders for end-to-end NMS (`[B, N, 6]`) and raw pre-NMS heads.

use reco_core::detect::detector::{Detection, DetectorError};
use reco_core::detect::inference::TensorView;
use reco_core::geometry::CameraIndex;

use crate::preprocess::geometry::ImageTransform;

/// Decoder for end-to-end YOLO outputs `[B, N, 6]` (`[x1, y1, x2, y2, conf, class_id]`).
#[derive(Debug, Clone, Copy)]
pub struct YoloEndToEndDecoder {
    /// Minimum accepted confidence score in `[0.0, 1.0]`.
    pub confidence_threshold: f32,
}

impl YoloEndToEndDecoder {
    /// Create a decoder with a validated finite threshold in `[0.0, 1.0]`.
    pub fn new(confidence_threshold: f32) -> Result<Self, DetectorError> {
        if !confidence_threshold.is_finite() || !(0.0..=1.0).contains(&confidence_threshold) {
            return Err(DetectorError::InferenceFailed(
                "confidence threshold must be finite and in [0, 1]".into(),
            ));
        }
        Ok(Self {
            confidence_threshold,
        })
    }

    /// Decode a `[B, N, 6]` float32 tensor into per-batch-item detection vectors.
    pub fn decode_batch(
        &self,
        output: TensorView<'_>,
        views: &[(CameraIndex, ImageTransform)],
    ) -> Result<Vec<Vec<Detection>>, DetectorError> {
        let [batch, rows, 6] = *output.shape() else {
            return Err(DetectorError::InferenceFailed(format!(
                "expected YOLO end-to-end output [B, N, 6], got {:?}",
                output.shape()
            )));
        };
        if batch != views.len() {
            return Err(DetectorError::InferenceFailed(format!(
                "YOLO batch size {batch} does not match {} input view(s)",
                views.len()
            )));
        }
        let data = output.data().as_f32().ok_or_else(|| {
            DetectorError::InferenceFailed(format!(
                "expected f32 YOLO output, got {:?}",
                output.dtype()
            ))
        })?;
        let stride = rows
            .checked_mul(6)
            .ok_or_else(|| DetectorError::InferenceFailed("YOLO row stride overflow".into()))?;
        let mut results = Vec::with_capacity(batch);
        for (b, &(camera, transform)) in views.iter().enumerate() {
            let slice = &data[b * stride..(b + 1) * stride];
            results.push(decode_e2e_single(
                slice,
                rows,
                camera,
                self.confidence_threshold,
                &transform,
            ));
        }
        Ok(results)
    }
}

fn decode_e2e_single(
    data: &[f32],
    rows: usize,
    camera: CameraIndex,
    confidence_threshold: f32,
    transform: &ImageTransform,
) -> Vec<Detection> {
    let mut detections = Vec::new();
    for i in 0..rows {
        let base = i * 6;
        let conf = data[base + 4];
        if !conf.is_finite() || conf < confidence_threshold || conf > 1.0 {
            continue;
        }
        let x1 = data[base];
        let y1 = data[base + 1];
        let x2 = data[base + 2];
        let y2 = data[base + 3];
        if !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
            continue;
        }
        let class_id_f = data[base + 5];
        // Reject fractional, negative, NaN, or out-of-range class indices.
        if !class_id_f.is_finite()
            || class_id_f.fract() != 0.0
            || !(0.0..=f32::from(u16::MAX)).contains(&class_id_f)
        {
            continue;
        }
        let class_id = class_id_f as u16;
        let (cx, cy, w, h) = transform.model_xyxy_to_src_norm(x1, y1, x2, y2);
        if !(0.0..=1.0).contains(&cx) || !(0.0..=1.0).contains(&cy) {
            continue;
        }
        detections.push(Detection {
            camera,
            class_id,
            confidence: conf,
            center_x: cx.clamp(0.0, 1.0),
            center_y: cy.clamp(0.0, 1.0),
            width: w.clamp(0.0, 1.0),
            height: h.clamp(0.0, 1.0),
        });
    }
    detections
}

/// Memory layout of raw (pre-NMS) YOLO output tensors.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YoloRawLayout {
    /// Channels-first `[B, F, N]` (Ultralytics YOLOv8/11/NCNN default).
    ChannelsFirst,
    /// Proposals-first `[B, N, F]` (YOLOv5 / exported row-major heads).
    ProposalsFirst,
}

/// Box coordinate convention inside a raw YOLO head.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YoloBoxFormat {
    /// Center-size `[cx, cy, w, h]` in model input pixels.
    CxCyWhPixels,
    /// Corner `[x1, y1, x2, y2]` in model input pixels.
    XyXyPixels,
    /// Center-size `[cx, cy, w, h]` normalized to `[0, 1]` of model input raster.
    CxCyWhNorm,
}

/// Explicit contract for decoding raw pre-NMS YOLO tensors.
#[derive(Debug, Clone, Copy)]
pub struct YoloRawNmsConfig {
    /// Tensor axis ordering.
    pub layout: YoloRawLayout,
    /// Whether feature slot 4 is an objectness score multiplying class probabilities (`[4 + 1 + C]`).
    pub has_objectness: bool,
    /// Box coordinate convention for slots `0..4`.
    pub box_format: YoloBoxFormat,
    /// Minimum accepted confidence in `[0.0, 1.0]`.
    pub confidence_threshold: f32,
    /// IoU threshold for class-aware greedy NMS in `(0.0, 1.0]`.
    pub iou_threshold: f32,
    /// Maximum detections kept per image after NMS.
    pub max_detections: usize,
}

impl YoloRawNmsConfig {
    /// Standard Ultralytics v8/v11/NCNN pre-NMS export (`[B, 4+C, N]`, no objectness, pixel cxcywh).
    pub const fn ultralytics_v8(confidence_threshold: f32) -> Self {
        Self {
            layout: YoloRawLayout::ChannelsFirst,
            has_objectness: false,
            box_format: YoloBoxFormat::CxCyWhPixels,
            confidence_threshold,
            iou_threshold: 0.45,
            max_detections: 300,
        }
    }
}

/// Decoder for raw pre-NMS YOLO tensors with class-aware greedy NMS.
#[derive(Debug, Clone, Copy)]
pub struct YoloRawNmsDecoder {
    config: YoloRawNmsConfig,
}

impl YoloRawNmsDecoder {
    /// Validate and construct a raw YOLO decoder.
    pub fn new(config: YoloRawNmsConfig) -> Result<Self, DetectorError> {
        if !config.confidence_threshold.is_finite()
            || !(0.0..=1.0).contains(&config.confidence_threshold)
        {
            return Err(DetectorError::InferenceFailed(
                "confidence threshold must be finite and in [0, 1]".into(),
            ));
        }
        if !config.iou_threshold.is_finite()
            || config.iou_threshold <= 0.0
            || config.iou_threshold > 1.0
        {
            return Err(DetectorError::InferenceFailed(
                "NMS IoU threshold must be finite and in (0, 1]".into(),
            ));
        }
        Ok(Self { config })
    }

    /// Decode a raw `[B, F, N]` or `[B, N, F]` float32 tensor (or 2D `[F, N]` / `[N, F]` for `B=1`).
    pub fn decode_batch(
        &self,
        output: TensorView<'_>,
        views: &[(CameraIndex, ImageTransform)],
    ) -> Result<Vec<Vec<Detection>>, DetectorError> {
        let (batch, dim1, dim2) = match *output.shape() {
            [b, d1, d2] => (b, d1, d2),
            [d1, d2] => (1, d1, d2),
            _ => {
                return Err(DetectorError::InferenceFailed(format!(
                    "expected 2D or 3D raw YOLO output, got {:?}",
                    output.shape()
                )));
            }
        };
        if batch != views.len() {
            return Err(DetectorError::InferenceFailed(format!(
                "raw YOLO batch size {batch} does not match {} input view(s)",
                views.len()
            )));
        }
        let (features, proposals) = match self.config.layout {
            YoloRawLayout::ChannelsFirst => (dim1, dim2),
            YoloRawLayout::ProposalsFirst => (dim2, dim1),
        };
        let class_offset = if self.config.has_objectness { 5 } else { 4 };
        if features <= class_offset || features - class_offset > usize::from(u16::MAX) + 1 {
            return Err(DetectorError::InferenceFailed(format!(
                "invalid raw YOLO feature count {features} (requires at least {} features)",
                class_offset + 1
            )));
        }
        let data = output.data().as_f32().ok_or_else(|| {
            DetectorError::InferenceFailed(format!(
                "expected f32 raw YOLO output, got {:?}",
                output.dtype()
            ))
        })?;
        let stride = features
            .checked_mul(proposals)
            .ok_or_else(|| DetectorError::InferenceFailed("raw YOLO stride overflow".into()))?;

        let mut results = Vec::with_capacity(batch);
        for (b, &(camera, transform)) in views.iter().enumerate() {
            let slice = &data[b * stride..(b + 1) * stride];
            results.push(self.decode_single(
                slice,
                features,
                proposals,
                class_offset,
                camera,
                &transform,
            ));
        }
        Ok(results)
    }

    fn decode_single(
        &self,
        data: &[f32],
        features: usize,
        proposals: usize,
        class_offset: usize,
        camera: CameraIndex,
        transform: &ImageTransform,
    ) -> Vec<Detection> {
        let read = |feat: usize, prop: usize| -> f32 {
            match self.config.layout {
                YoloRawLayout::ChannelsFirst => data[feat * proposals + prop],
                YoloRawLayout::ProposalsFirst => data[prop * features + feat],
            }
        };
        let num_classes = features - class_offset;
        let mut candidates = Vec::new();
        for p in 0..proposals {
            let obj = if self.config.has_objectness {
                let o = read(4, p);
                if !o.is_finite() || o <= 0.0 || o > 1.0 {
                    continue;
                }
                o
            } else {
                1.0
            };
            let mut best_conf = 0.0f32;
            let mut best_class = 0u16;
            for c in 0..num_classes {
                let s = read(class_offset + c, p);
                if s.is_finite() && (0.0..=1.0).contains(&s) {
                    let conf = obj * s;
                    if conf > best_conf {
                        best_conf = conf;
                        best_class = c as u16;
                    }
                }
            }
            if best_conf < self.config.confidence_threshold || best_conf == 0.0 {
                continue;
            }
            let (b0, b1, b2, b3) = (read(0, p), read(1, p), read(2, p), read(3, p));
            if ![b0, b1, b2, b3].iter().all(|v| v.is_finite()) {
                continue;
            }
            let Some((cx, cy, w, h)) = (match self.config.box_format {
                YoloBoxFormat::CxCyWhPixels => transform.model_cxcywh_to_src_norm(b0, b1, b2, b3),
                YoloBoxFormat::XyXyPixels => {
                    if b2 > b0 && b3 > b1 {
                        Some(transform.model_xyxy_to_src_norm(b0, b1, b2, b3))
                    } else {
                        None
                    }
                }
                YoloBoxFormat::CxCyWhNorm => transform.norm_cxcywh_to_src_norm(b0, b1, b2, b3),
            }) else {
                continue;
            };
            if !(0.0..=1.0).contains(&cx) || !(0.0..=1.0).contains(&cy) || w <= 0.0 || h <= 0.0 {
                continue;
            }
            candidates.push(Detection {
                camera,
                class_id: best_class,
                confidence: best_conf,
                center_x: cx,
                center_y: cy,
                width: w.min(1.0),
                height: h.min(1.0),
            });
        }
        class_aware_nms(
            candidates,
            self.config.iou_threshold,
            self.config.max_detections,
        )
    }
}

/// Deterministic class-aware greedy NMS sorted by descending confidence.
pub(crate) fn class_aware_nms(
    mut candidates: Vec<Detection>,
    iou_threshold: f32,
    max_detections: usize,
) -> Vec<Detection> {
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut keep: Vec<Detection> = Vec::new();
    for candidate in candidates {
        if keep.len() >= max_detections {
            break;
        }
        if keep.iter().all(|other| {
            other.class_id != candidate.class_id || box_iou(other, &candidate) <= iou_threshold
        }) {
            keep.push(candidate);
        }
    }
    keep
}

pub(crate) fn box_iou(a: &Detection, b: &Detection) -> f32 {
    let (ax1, ay1) = (a.center_x - a.width * 0.5, a.center_y - a.height * 0.5);
    let (ax2, ay2) = (a.center_x + a.width * 0.5, a.center_y + a.height * 0.5);
    let (bx1, by1) = (b.center_x - b.width * 0.5, b.center_y - b.height * 0.5);
    let (bx2, by2) = (b.center_x + b.width * 0.5, b.center_y + b.height * 0.5);
    let iw = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
    let ih = (ay2.min(by2) - ay1.max(by1)).max(0.0);
    let inter = iw * ih;
    let union = a.width * a.height + b.width * b.height - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocess::geometry::ResizeMode;

    #[test]
    fn e2e_batch_decodes_independent_camera_transforms_and_rejects_fractional_classes() {
        let xf0 =
            ImageTransform::new((1920, 1080), (640, 640), ResizeMode::YOLO_LETTERBOX).unwrap();
        let xf1 =
            ImageTransform::new((1080, 1920), (640, 640), ResizeMode::YOLO_LETTERBOX).unwrap();
        // Batch of 2, 2 rows each:
        // cam 0: valid centered box + fractional class_id 1.5 (must be rejected)
        // cam 1: valid centered box + conf > 1.0 (must be rejected)
        let data = [
            310.0f32, 310.0, 330.0, 330.0, 0.85, 0.0, // cam 0 valid
            310.0, 310.0, 330.0, 330.0, 0.90, 1.5, // cam 0 fractional class
            310.0, 310.0, 330.0, 330.0, 0.75, 1.0, // cam 1 valid
            310.0, 310.0, 330.0, 330.0, 1.25, 0.0, // cam 1 invalid conf > 1
        ];
        let view = TensorView::f32(&[2, 2, 6], &data).unwrap();
        let dec = YoloEndToEndDecoder::new(0.2).unwrap();
        let out = dec.decode_batch(view, &[(0, xf0), (1, xf1)]).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].len(), 1);
        assert_eq!(out[0][0].camera, 0);
        assert_eq!(out[0][0].class_id, 0);
        assert!((out[0][0].center_x - 0.5).abs() < 0.02);
        assert_eq!(out[1].len(), 1);
        assert_eq!(out[1][0].camera, 1);
        assert_eq!(out[1][0].class_id, 1);
        assert!((out[1][0].center_y - 0.5).abs() < 0.02);
    }

    #[test]
    fn raw_nms_handles_ambiguous_1_n_6_objectness_and_ultralytics_channels_first() {
        let xf = ImageTransform::new((640, 640), (640, 640), ResizeMode::Stretch).unwrap();

        // Ambiguous [1, 2, 6] raw objectness single-class head: two overlapping boxes,
        // NMS suppresses the weaker duplicate.
        let obj_data = [
            320.0f32, 320.0, 40.0, 40.0, 0.9, 0.8, // conf = 0.72
            322.0, 321.0, 40.0, 40.0, 0.8, 0.7, // conf = 0.56, high IoU -> suppressed
        ];
        let obj_dec = YoloRawNmsDecoder::new(YoloRawNmsConfig {
            layout: YoloRawLayout::ProposalsFirst,
            has_objectness: true,
            box_format: YoloBoxFormat::CxCyWhPixels,
            confidence_threshold: 0.2,
            iou_threshold: 0.45,
            max_detections: 10,
        })
        .unwrap();
        let kept = obj_dec
            .decode_batch(TensorView::f32(&[1, 2, 6], &obj_data).unwrap(), &[(0, xf)])
            .unwrap();
        assert_eq!(kept[0].len(), 1);
        assert!((kept[0][0].confidence - 0.72).abs() < 1e-5);

        // Ultralytics [1, 4+2, 2] channels-first: two overlapping boxes of DIFFERENT classes -> both kept.
        let cf_data = [
            320.0f32, 320.0, // cx
            320.0, 320.0, // cy
            64.0, 64.0, // w
            64.0, 64.0, // h
            0.85, 0.05, // class 0
            0.05, 0.80, // class 1
        ];
        let cf_dec = YoloRawNmsDecoder::new(YoloRawNmsConfig::ultralytics_v8(0.25)).unwrap();
        let kept_cf = cf_dec
            .decode_batch(TensorView::f32(&[1, 6, 2], &cf_data).unwrap(), &[(0, xf)])
            .unwrap();
        assert_eq!(kept_cf[0].len(), 2);
    }
}
