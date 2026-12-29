//! Rectangular image resize, letterbox/stretch geometry, and inverse coordinate mapping.

use reco_core::detect::detector::DetectorError;

/// How a source image is fitted into a target `(width, height)` model raster.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeMode {
    /// Aspect-preserving resize centered with constant pad bytes (e.g. `114` for YOLO).
    Letterbox {
        /// Constant RGB byte value filled into padding borders.
        pad_value: u8,
    },
    /// Independent per-axis resize filling the full target raster (e.g. RF-DETR, panoramas).
    Stretch,
}

impl ResizeMode {
    /// Standard YOLO letterbox with `rgb(114, 114, 114)` border padding.
    pub const YOLO_LETTERBOX: Self = Self::Letterbox { pad_value: 114 };
}

/// Per-channel RGB normalization applied when producing a float32 tensor.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NormalizeMode {
    /// Linearly scale `[0, 255]` bytes into `[0.0, 1.0]`.
    Scale01,
    /// ImageNet RGB mean/std normalization after `/ 255.0`.
    ImageNet,
    /// Leave `[0.0, 255.0]` values unscaled for models with baked-in normalization.
    Raw255,
}

impl NormalizeMode {
    /// Standard ImageNet RGB channel means.
    pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    /// Standard ImageNet RGB channel standard deviations.
    pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

    /// Normalize an RGB triplet in `[0.0, 1.0]` according to this mode.
    #[inline]
    pub fn apply_unit_rgb(self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Scale01 => rgb,
            Self::ImageNet => [
                (rgb[0] - Self::IMAGENET_MEAN[0]) / Self::IMAGENET_STD[0],
                (rgb[1] - Self::IMAGENET_MEAN[1]) / Self::IMAGENET_STD[1],
                (rgb[2] - Self::IMAGENET_MEAN[2]) / Self::IMAGENET_STD[2],
            ],
            Self::Raw255 => [rgb[0] * 255.0, rgb[1] * 255.0, rgb[2] * 255.0],
        }
    }

    /// Fill value written to letterbox border pixels for a constant `pad_value` byte.
    #[inline]
    pub fn pad_rgb(self, pad_value: u8) -> [f32; 3] {
        let u = f32::from(pad_value) / 255.0;
        self.apply_unit_rgb([u, u, u])
    }
}

/// Exact forward and inverse mapping between source pixels and a rectangular model raster.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageTransform {
    /// Source image dimensions `(width, height)`.
    pub src_size: (u32, u32),
    /// Destination model raster dimensions `(width, height)`.
    pub dst_size: (u32, u32),
    /// Resized content region inside `dst_size`.
    pub content_size: (u32, u32),
    /// Horizontal top-left padding in model pixels (`0` for [`ResizeMode::Stretch`]).
    pub pad_x: u32,
    /// Vertical top-left padding in model pixels (`0` for [`ResizeMode::Stretch`]).
    pub pad_y: u32,
    /// Horizontal scale factor (`dst_content / src`).
    pub scale_x: f32,
    /// Vertical scale factor (`dst_content / src`).
    pub scale_y: f32,
    /// Active resize policy.
    pub mode: ResizeMode,
}

impl ImageTransform {
    /// Compute the exact transform fitting `src_size` into `dst_size` under `mode`.
    pub fn new(
        src_size: (u32, u32),
        dst_size: (u32, u32),
        mode: ResizeMode,
    ) -> Result<Self, DetectorError> {
        let (sw, sh) = src_size;
        let (dw, dh) = dst_size;
        if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
            return Err(DetectorError::InferenceFailed(
                "image transform dimensions must be nonzero".into(),
            ));
        }
        match mode {
            ResizeMode::Letterbox { .. } => {
                let scale = (dw as f32 / sw as f32).min(dh as f32 / sh as f32);
                let cw = (sw as f32 * scale).round() as u32;
                let ch = (sh as f32 * scale).round() as u32;
                if cw == 0 || ch == 0 || cw > dw || ch > dh {
                    return Err(DetectorError::InferenceFailed(
                        "source aspect cannot fit the model raster".into(),
                    ));
                }
                Ok(Self {
                    src_size,
                    dst_size,
                    content_size: (cw, ch),
                    pad_x: (dw - cw) / 2,
                    pad_y: (dh - ch) / 2,
                    scale_x: scale,
                    scale_y: scale,
                    mode,
                })
            }
            ResizeMode::Stretch => Ok(Self {
                src_size,
                dst_size,
                content_size: dst_size,
                pad_x: 0,
                pad_y: 0,
                scale_x: dw as f32 / sw as f32,
                scale_y: dh as f32 / sh as f32,
                mode,
            }),
        }
    }

    /// Map a model-raster pixel box `(x1, y1, x2, y2)` back to normalized `[0, 1]`
    /// source coordinates `(center_x, center_y, width, height)`.
    #[inline]
    pub fn model_xyxy_to_src_norm(
        &self,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
    ) -> (f32, f32, f32, f32) {
        let orig_x1 = (x1 - self.pad_x as f32) / self.scale_x;
        let orig_y1 = (y1 - self.pad_y as f32) / self.scale_y;
        let orig_x2 = (x2 - self.pad_x as f32) / self.scale_x;
        let orig_y2 = (y2 - self.pad_y as f32) / self.scale_y;
        let fw = self.src_size.0 as f32;
        let fh = self.src_size.1 as f32;
        let cx = ((orig_x1 + orig_x2) * 0.5) / fw;
        let cy = ((orig_y1 + orig_y2) * 0.5) / fh;
        let w = (orig_x2 - orig_x1).abs() / fw;
        let h = (orig_y2 - orig_y1).abs() / fh;
        (cx, cy, w, h)
    }

    /// Map a model-raster pixel `(cx, cy, w, h)` box back to normalized `[0, 1]` source coordinates.
    ///
    /// Returns `None` if any coordinate is non-finite or if `w <= 0` or `h <= 0`.
    #[inline]
    pub fn model_cxcywh_to_src_norm(
        &self,
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
    ) -> Option<(f32, f32, f32, f32)> {
        if !cx.is_finite()
            || !cy.is_finite()
            || !w.is_finite()
            || !h.is_finite()
            || w <= 0.0
            || h <= 0.0
        {
            return None;
        }
        let fw = self.src_size.0 as f32;
        let fh = self.src_size.1 as f32;
        let denom_x = self.scale_x * fw;
        let denom_y = self.scale_y * fh;
        let out_cx = (cx - self.pad_x as f32) / denom_x;
        let out_cy = (cy - self.pad_y as f32) / denom_y;
        let out_w = w / denom_x;
        let out_h = h / denom_y;
        if !out_cx.is_finite()
            || !out_cy.is_finite()
            || !out_w.is_finite()
            || !out_h.is_finite()
            || out_w <= 0.0
            || out_h <= 0.0
        {
            return None;
        }
        Some((out_cx, out_cy, out_w, out_h))
    }

    /// Map a normalized `[0, 1]` model-raster `(cx, cy, w, h)` box (such as RF-DETR output)
    /// back to normalized `[0, 1]` source coordinates.
    ///
    /// Returns `None` if any coordinate is non-finite or if `w <= 0` or `h <= 0`.
    #[inline]
    pub fn norm_cxcywh_to_src_norm(
        &self,
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
    ) -> Option<(f32, f32, f32, f32)> {
        if !cx.is_finite()
            || !cy.is_finite()
            || !w.is_finite()
            || !h.is_finite()
            || w <= 0.0
            || h <= 0.0
        {
            return None;
        }
        match self.mode {
            ResizeMode::Stretch => Some((cx, cy, w, h)),
            ResizeMode::Letterbox { .. } => self.model_cxcywh_to_src_norm(
                cx * self.dst_size.0 as f32,
                cy * self.dst_size.1 as f32,
                w * self.dst_size.0 as f32,
                h * self.dst_size.1 as f32,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_letterbox_and_stretch_roundtrip_center() {
        let lb =
            ImageTransform::new((1920, 1080), (1280, 768), ResizeMode::YOLO_LETTERBOX).unwrap();
        assert_eq!(lb.content_size, (1280, 720));
        assert_eq!((lb.pad_x, lb.pad_y), (0, 24));
        let (cx, cy, w, h) = lb.model_xyxy_to_src_norm(630.0, 374.0, 650.0, 394.0);
        assert!((cx - 0.5).abs() < 1e-4);
        assert!((cy - 0.5).abs() < 1e-4);
        assert!(w > 0.0 && h > 0.0);

        let st = ImageTransform::new((1920, 1080), (560, 560), ResizeMode::Stretch).unwrap();
        assert_eq!((st.pad_x, st.pad_y), (0, 0));
        assert_eq!(
            st.norm_cxcywh_to_src_norm(0.25, 0.75, 0.1, 0.2),
            Some((0.25, 0.75, 0.1, 0.2))
        );
        assert!(st.norm_cxcywh_to_src_norm(0.5, 0.5, -0.1, 0.2).is_none());
        assert!(
            lb.model_cxcywh_to_src_norm(640.0, 384.0, 10.0, -5.0)
                .is_none()
        );
        // Single-division scaling avoids intermediate f32::MAX / scale overflow, while
        // subnormal widths that underflow to 0.0 are rejected cleanly.
        let huge = lb
            .model_cxcywh_to_src_norm(f32::MAX, 384.0, 10.0, 10.0)
            .expect("single-division scaling keeps f32::MAX finite");
        assert!(huge.0.is_finite() && huge.1.is_finite() && huge.2 > 0.0 && huge.3 > 0.0);
        assert!(
            lb.model_cxcywh_to_src_norm(640.0, 384.0, f32::from_bits(1), 10.0)
                .is_none()
        );
    }

    #[test]
    fn imagenet_and_raw255_normalization_match_reference() {
        let im = NormalizeMode::ImageNet.apply_unit_rgb([0.485, 0.456, 0.406]);
        assert!(im.iter().all(|v| v.abs() < 1e-6));
        assert_eq!(
            NormalizeMode::Raw255.apply_unit_rgb([0.0, 0.5, 1.0]),
            [0.0, 127.5, 255.0]
        );
    }
}
