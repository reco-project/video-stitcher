//! Fuzz target: pure-Rust detection decoders and inverse image geometry.

#![no_main]

use libfuzzer_sys::fuzz_target;
use reco_core::detect::detector::Detection;
use reco_core::detect::inference::{SessionOutputs, TensorView};
use reco_detect::decode::{
    RfDetrConfig, RfDetrDecoder, YoloBoxFormat, YoloEndToEndDecoder, YoloRawLayout,
    YoloRawNmsConfig, YoloRawNmsDecoder,
};
use reco_detect::preprocess::{ImageTransform, ResizeMode};

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn u8(&mut self) -> u8 {
        if let Some((&b, rest)) = self.0.split_first() {
            self.0 = rest;
            b
        } else {
            0
        }
    }

    fn u32(&mut self) -> u32 {
        let mut buf = [0u8; 4];
        for slot in &mut buf {
            *slot = self.u8();
        }
        u32::from_le_bytes(buf)
    }

    fn f32(&mut self) -> f32 {
        f32::from_bits(self.u32())
    }

    fn f32_vec(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.f32()).collect()
    }
}

fn assert_valid_detections(dets: &[Detection], max_expected: Option<usize>) {
    if let Some(cap) = max_expected {
        assert!(dets.len() <= cap, "exceeded max_detections={cap}");
    }
    for d in dets {
        assert!(
            d.confidence.is_finite() && (0.0..=1.0).contains(&d.confidence),
            "invalid confidence: {}",
            d.confidence
        );
        assert!(
            d.center_x.is_finite() && (0.0..=1.0).contains(&d.center_x),
            "invalid center_x: {}",
            d.center_x
        );
        assert!(
            d.center_y.is_finite() && (0.0..=1.0).contains(&d.center_y),
            "invalid center_y: {}",
            d.center_y
        );
        assert!(
            d.width.is_finite() && (0.0..=1.0).contains(&d.width),
            "invalid width: {}",
            d.width
        );
        assert!(
            d.height.is_finite() && (0.0..=1.0).contains(&d.height),
            "invalid height: {}",
            d.height
        );
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > 8 * 1024 {
        return;
    }
    let mut c = Cursor(data);
    let mode_tag = c.u8();

    let sw = (c.u8() as u32) * 8 + (c.u8() as u32 & 7);
    let sh = (c.u8() as u32) * 8 + (c.u8() as u32 & 7);
    let dw = (c.u8() as u32) * 4 + (c.u8() as u32 & 3);
    let dh = (c.u8() as u32) * 4 + (c.u8() as u32 & 3);
    let resize = if (mode_tag & 1) == 0 {
        ResizeMode::Letterbox { pad_value: c.u8() }
    } else {
        ResizeMode::Stretch
    };
    let Ok(xf) = ImageTransform::new((sw, sh), (dw, dh), resize) else {
        return;
    };

    // Fuzz inverse box projections directly.
    let (a, b, e, f) = (c.f32(), c.f32(), c.f32(), c.f32());
    let _ = xf.model_xyxy_to_src_norm(a, b, e, f);
    if let Some((cx, cy, w, h)) = xf.model_cxcywh_to_src_norm(a, b, e, f) {
        assert!(cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite());
        assert!(w > 0.0 && h > 0.0);
    }
    if let Some((cx, cy, w, h)) = xf.norm_cxcywh_to_src_norm(a, b, e, f) {
        assert!(cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite());
        assert!(w > 0.0 && h > 0.0);
    }

    match mode_tag % 3 {
        0 => {
            let conf = c.f32();
            if let Ok(dec) = YoloEndToEndDecoder::new(conf) {
                let batch = (c.u8() % 3) as usize;
                let rows = (c.u8() % 32) as usize;
                let vals = c.f32_vec(batch * rows * 6);
                let shape = [batch, rows, 6];
                if let Ok(view) = TensorView::f32(&shape, &vals) {
                    let views: Vec<_> = (0..batch).map(|i| (i, xf)).collect();
                    if let Ok(batches) = dec.decode_batch(view, &views) {
                        for dets in &batches {
                            assert_valid_detections(dets, None);
                        }
                    }
                }
            }
        }
        1 => {
            let layout = if (c.u8() & 1) == 0 {
                YoloRawLayout::ChannelsFirst
            } else {
                YoloRawLayout::ProposalsFirst
            };
            let box_format = match c.u8() % 3 {
                0 => YoloBoxFormat::CxCyWhPixels,
                1 => YoloBoxFormat::XyXyPixels,
                _ => YoloBoxFormat::CxCyWhNorm,
            };
            let max_det = (c.u8() % 32) as usize;
            let cfg = YoloRawNmsConfig {
                layout,
                has_objectness: (c.u8() & 1) != 0,
                box_format,
                confidence_threshold: c.f32(),
                iou_threshold: c.f32(),
                max_detections: max_det,
            };
            if let Ok(dec) = YoloRawNmsDecoder::new(cfg) {
                let batch = (c.u8() % 2 + 1) as usize;
                let d1 = (c.u8() % 24) as usize;
                let d2 = (c.u8() % 24) as usize;
                let vals = c.f32_vec(batch * d1 * d2);
                let shape = [batch, d1, d2];
                if let Ok(view) = TensorView::f32(&shape, &vals) {
                    let views: Vec<_> = (0..batch).map(|i| (i, xf)).collect();
                    if let Ok(batches) = dec.decode_batch(view, &views) {
                        for dets in &batches {
                            assert_valid_detections(dets, Some(max_det));
                        }
                    }
                }
            }
        }
        _ => {
            let max_det = (c.u8() % 32) as usize;
            let bg = if (c.u8() & 1) != 0 {
                Some(u16::from(c.u8() % 16))
            } else {
                None
            };
            let cfg = RfDetrConfig {
                confidence_threshold: c.f32(),
                max_detections: max_det,
                background_class: bg,
                boxes_output: "dets".into(),
                logits_output: "labels".into(),
            };
            if let Ok(dec) = RfDetrDecoder::new(cfg) {
                let batch = (c.u8() % 2 + 1) as usize;
                let queries = (c.u8() % 16) as usize;
                let classes = (c.u8() % 12) as usize;
                let boxes = c.f32_vec(batch * queries * 4);
                let logits = c.f32_vec(batch * queries * classes);
                let bshape = [batch, queries, 4];
                let lshape = [batch, queries, classes];
                if let (Ok(bv), Ok(lv)) = (
                    TensorView::f32(&bshape, &boxes),
                    TensorView::f32(&lshape, &logits),
                ) && let Ok(outs) = SessionOutputs::new(vec![("dets", bv), ("labels", lv)])
                {
                    let views: Vec<_> = (0..batch).map(|i| (i, xf)).collect();
                    if let Ok(batches) = dec.decode_batch(&outs, &views) {
                        for dets in &batches {
                            assert_valid_detections(dets, Some(max_det));
                        }
                    }
                }
            }
        }
    }
});
