//! Deterministic CPU image preprocessor supporting strided NV12, YUV420P, and RGBA.
//!
//! Uses [`reco_core::render::color::YuvToRgb`] as the single source of truth for
//! BT.601, BT.709, and BT.2020 limited/full-range YCbCr conversion.

use reco_core::detect::detector::{DetectorError, YuvPlanes, YuvView};
use reco_core::render::color::YuvToRgb;

use super::geometry::{ImageTransform, NormalizeMode, ResizeMode};

/// Reusable CPU image preprocessor producing contiguous float32 CHW tensors.
pub struct CpuPreprocessor {
    dst_size: (u32, u32),
    resize: ResizeMode,
    normalize: NormalizeMode,
    buf: Vec<f32>,
}

impl CpuPreprocessor {
    /// Allocate reusable CHW float32 storage for `dst_size = (width, height)`.
    pub fn new(
        dst_size: (u32, u32),
        resize: ResizeMode,
        normalize: NormalizeMode,
    ) -> Result<Self, DetectorError> {
        let (dw, dh) = dst_size;
        let len = (dw as usize)
            .checked_mul(dh as usize)
            .and_then(|px| px.checked_mul(3))
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                DetectorError::InferenceFailed("invalid preprocessor destination dimensions".into())
            })?;
        Ok(Self {
            dst_size,
            resize,
            normalize,
            buf: vec![0.0; len],
        })
    }

    /// Destination `(width, height)` produced by this preprocessor.
    pub const fn dst_size(&self) -> (u32, u32) {
        self.dst_size
    }

    /// Active resize policy.
    pub const fn resize_mode(&self) -> ResizeMode {
        self.resize
    }

    /// Active normalization mode.
    pub const fn normalize_mode(&self) -> NormalizeMode {
        self.normalize
    }

    /// Preprocess a CPU [`YuvView`] (YUV420P or strided NV12) into a borrowed CHW f32 slice.
    pub fn preprocess_yuv(
        &mut self,
        frame: &YuvView<'_>,
    ) -> Result<(&[f32], ImageTransform), DetectorError> {
        frame.validate()?;
        let transform =
            ImageTransform::new((frame.width, frame.height), self.dst_size, self.resize)?;
        let converter = YuvToRgb::new(frame.color);
        self.fill_border_if_letterbox();

        let (dw, dh) = (self.dst_size.0 as usize, self.dst_size.1 as usize);
        let plane = dw * dh;
        let w_max = frame.width - 1;
        let h_max = frame.height - 1;
        let cw_plane = (frame.width / 2).max(1);
        let ch_plane = (frame.height / 2).max(1);
        let cw_max = cw_plane - 1;
        let ch_max = ch_plane - 1;
        let (cw, ch) = transform.content_size;

        for dy in 0..ch {
            let src_y = (dy as f32 + 0.5) / transform.scale_y - 0.5;
            let y_pos = src_y.clamp(0.0, h_max as f32);
            let y0 = (y_pos.floor() as u32).min(h_max);
            let y1 = (y0 + 1).min(h_max);
            let fy = y_pos - y0 as f32;

            // Match GPU bilinear texture sampling on the half-res chroma plane (`ClampToEdge`).
            let uv_y = (((src_y + 0.5) / frame.height as f32) * ch_plane as f32 - 0.5)
                .clamp(0.0, ch_max as f32);
            let cy0 = (uv_y.floor() as u32).min(ch_max);
            let cy1 = (cy0 + 1).min(ch_max);
            let cfy = uv_y - cy0 as f32;

            let oy = (transform.pad_y + dy) as usize;
            let row_base = oy * dw + transform.pad_x as usize;

            for dx in 0..cw {
                let src_x = (dx as f32 + 0.5) / transform.scale_x - 0.5;
                let x_pos = src_x.clamp(0.0, w_max as f32);
                let x0 = (x_pos.floor() as u32).min(w_max);
                let x1 = (x0 + 1).min(w_max);
                let fx = x_pos - x0 as f32;

                let uv_x = (((src_x + 0.5) / frame.width as f32) * cw_plane as f32 - 0.5)
                    .clamp(0.0, cw_max as f32);
                let cx0 = (uv_x.floor() as u32).min(cw_max);
                let cx1 = (cx0 + 1).min(cw_max);
                let cfx = uv_x - cx0 as f32;

                let y_norm = bilerp_scalar(
                    sample_y_norm(frame, x0, y0),
                    sample_y_norm(frame, x1, y0),
                    sample_y_norm(frame, x0, y1),
                    sample_y_norm(frame, x1, y1),
                    fx,
                    fy,
                );
                let (u00, v00) = sample_uv_norm(frame, cx0, cy0);
                let (u10, v10) = sample_uv_norm(frame, cx1, cy0);
                let (u01, v01) = sample_uv_norm(frame, cx0, cy1);
                let (u11, v11) = sample_uv_norm(frame, cx1, cy1);
                let u_norm = bilerp_scalar(u00, u10, u01, u11, cfx, cfy);
                let v_norm = bilerp_scalar(v00, v10, v01, v11, cfx, cfy);

                let rgb64 =
                    converter.convert(f64::from(y_norm), f64::from(u_norm), f64::from(v_norm));
                let norm = self.normalize.apply_unit_rgb([
                    rgb64[0] as f32,
                    rgb64[1] as f32,
                    rgb64[2] as f32,
                ]);

                let idx = row_base + dx as usize;
                self.buf[idx] = norm[0];
                self.buf[plane + idx] = norm[1];
                self.buf[2 * plane + idx] = norm[2];
            }
        }

        Ok((&self.buf, transform))
    }

    /// Preprocess a tightly packed RGBA8 CPU frame into a borrowed CHW f32 slice.
    pub fn preprocess_rgba(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(&[f32], ImageTransform), DetectorError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| DetectorError::InferenceFailed("RGBA dimensions overflow".into()))?;
        if data.len() < expected {
            return Err(DetectorError::InferenceFailed(format!(
                "RGBA frame buffer too small: got {}, need {expected}",
                data.len()
            )));
        }
        let transform = ImageTransform::new((width, height), self.dst_size, self.resize)?;
        self.fill_border_if_letterbox();

        let (dw, dh) = (self.dst_size.0 as usize, self.dst_size.1 as usize);
        let plane = dw * dh;
        let w_max = width - 1;
        let h_max = height - 1;
        let (cw, ch) = transform.content_size;
        let stride = width as usize * 4;

        for dy in 0..ch {
            let src_y = ((dy as f32 + 0.5) / transform.scale_y - 0.5).clamp(0.0, h_max as f32);
            let y0 = (src_y.floor() as u32).min(h_max);
            let y1 = (y0 + 1).min(h_max);
            let fy = src_y - y0 as f32;
            let oy = (transform.pad_y + dy) as usize;
            let row_base = oy * dw + transform.pad_x as usize;

            for dx in 0..cw {
                let src_x = ((dx as f32 + 0.5) / transform.scale_x - 0.5).clamp(0.0, w_max as f32);
                let x0 = (src_x.floor() as u32).min(w_max);
                let x1 = (x0 + 1).min(w_max);
                let fx = src_x - x0 as f32;

                let c00 = sample_rgba_unit(data, stride, x0, y0);
                let c10 = sample_rgba_unit(data, stride, x1, y0);
                let c01 = sample_rgba_unit(data, stride, x0, y1);
                let c11 = sample_rgba_unit(data, stride, x1, y1);
                let rgb = bilerp_rgb(c00, c10, c01, c11, fx, fy);
                let norm = self.normalize.apply_unit_rgb(rgb);

                let idx = row_base + dx as usize;
                self.buf[idx] = norm[0];
                self.buf[plane + idx] = norm[1];
                self.buf[2 * plane + idx] = norm[2];
            }
        }

        Ok((&self.buf, transform))
    }

    fn fill_border_if_letterbox(&mut self) {
        if let ResizeMode::Letterbox { pad_value } = self.resize {
            let [r, g, b] = self.normalize.pad_rgb(pad_value);
            let plane = (self.dst_size.0 as usize) * (self.dst_size.1 as usize);
            self.buf[..plane].fill(r);
            self.buf[plane..2 * plane].fill(g);
            self.buf[2 * plane..3 * plane].fill(b);
        }
    }
}

#[inline]
fn sample_y_norm(frame: &YuvView<'_>, x: u32, y: u32) -> f32 {
    let val = match frame.planes {
        YuvPlanes::Yuv420p(p) => p.y[y as usize * frame.width as usize + x as usize],
        YuvPlanes::Nv12(p) => p.y[y as usize * p.y_stride + x as usize],
    };
    f32::from(val) / 255.0
}

#[inline]
fn sample_uv_norm(frame: &YuvView<'_>, cx: u32, cy: u32) -> (f32, f32) {
    let (u, v) = match frame.planes {
        YuvPlanes::Yuv420p(p) => {
            let cw = frame.width as usize / 2;
            let idx = cy as usize * cw + cx as usize;
            (p.u[idx], p.v[idx])
        }
        YuvPlanes::Nv12(p) => {
            let idx = cy as usize * p.uv_stride + cx as usize * 2;
            (p.uv[idx], p.uv[idx + 1])
        }
    };
    (f32::from(u) / 255.0, f32::from(v) / 255.0)
}

#[inline]
fn bilerp_scalar(v00: f32, v10: f32, v01: f32, v11: f32, fx: f32, fy: f32) -> f32 {
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11
}

#[inline]
fn sample_rgba_unit(data: &[u8], stride: usize, x: u32, y: u32) -> [f32; 3] {
    let i = y as usize * stride + x as usize * 4;
    [
        f32::from(data[i]) / 255.0,
        f32::from(data[i + 1]) / 255.0,
        f32::from(data[i + 2]) / 255.0,
    ]
}

#[inline]
fn bilerp_rgb(
    c00: [f32; 3],
    c10: [f32; 3],
    c01: [f32; 3],
    c11: [f32; 3],
    fx: f32,
    fy: f32,
) -> [f32; 3] {
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    [
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::render::color::{YuvColor, YuvMatrix};
    use reco_core::render::planes::Nv12Planes;

    #[test]
    fn strided_and_packed_nv12_produce_bit_identical_tensors() {
        let (w, h) = (6u32, 4u32);
        let packed_y: Vec<u8> = (0..(w * h) as usize).map(|i| 32 + (i as u8 * 7)).collect();
        let packed_uv: Vec<u8> = (0..(w * h / 2) as usize)
            .map(|i| 96 + (i as u8 * 5))
            .collect();

        // Pad Y stride to 10 and UV stride to 12 with non-zero sentinel bytes.
        let (y_stride, uv_stride) = (10usize, 12usize);
        let mut strided_y = vec![0xAAu8; (h as usize - 1) * y_stride + w as usize];
        for row in 0..h as usize {
            strided_y[row * y_stride..row * y_stride + w as usize]
                .copy_from_slice(&packed_y[row * w as usize..(row + 1) * w as usize]);
        }
        let mut strided_uv = vec![0x55u8; (h as usize / 2 - 1) * uv_stride + w as usize];
        for row in 0..(h as usize / 2) {
            strided_uv[row * uv_stride..row * uv_stride + w as usize]
                .copy_from_slice(&packed_uv[row * w as usize..(row + 1) * w as usize]);
        }

        let color = YuvColor {
            matrix: YuvMatrix::Bt709,
            full_range: false,
            ..YuvColor::default()
        };
        let packed = YuvView::packed_nv12(w, h, &packed_y, &packed_uv, color);
        let strided = YuvView::from_nv12(
            w,
            h,
            Nv12Planes {
                y: &strided_y,
                uv: &strided_uv,
                y_stride,
                uv_stride,
            },
            color,
        );

        let mut prep_a =
            CpuPreprocessor::new((8, 8), ResizeMode::YOLO_LETTERBOX, NormalizeMode::Scale01)
                .unwrap();
        let mut prep_b =
            CpuPreprocessor::new((8, 8), ResizeMode::YOLO_LETTERBOX, NormalizeMode::Scale01)
                .unwrap();

        let (ta, xf_a) = prep_a.preprocess_yuv(&packed).unwrap();
        let (tb, xf_b) = prep_b.preprocess_yuv(&strided).unwrap();
        assert_eq!(ta, tb);
        assert_eq!(xf_a, xf_b);
    }

    #[test]
    fn limited_vs_full_range_and_matrices_match_golden_values() {
        // Limited-range neutral black (Y=16, UV=128) must map to RGB=0.0,
        // while full-range Y=16 maps to 16/255 (~0.0627).
        let y = [16u8; 4];
        let uv = [128u8; 2];
        let limited = YuvView::packed_nv12(
            2,
            2,
            &y,
            &uv,
            YuvColor {
                matrix: YuvMatrix::Bt709,
                full_range: false,
                ..YuvColor::default()
            },
        );
        let full = YuvView::packed_nv12(
            2,
            2,
            &y,
            &uv,
            YuvColor {
                matrix: YuvMatrix::Bt709,
                full_range: true,
                ..YuvColor::default()
            },
        );

        let mut prep =
            CpuPreprocessor::new((2, 2), ResizeMode::Stretch, NormalizeMode::Scale01).unwrap();
        let (lim_out, _) = prep.preprocess_yuv(&limited).unwrap();
        assert!(lim_out.iter().all(|&v| v.abs() < 1e-6), "got {lim_out:?}");

        let (full_out, _) = prep.preprocess_yuv(&full).unwrap();
        let expected = 16.0 / 255.0;
        assert!(
            full_out.iter().all(|&v| (v - expected).abs() < 1e-5),
            "got {full_out:?}"
        );

        // BT.601 vs BT.709 vs BT.2020 must match reco_core::render::color::yuv_to_rgb
        // and produce distinct non-clamped RGB outputs on saturated chroma (Y=100, U=80, V=200).
        let y_mid = [100u8; 4];
        let uv_sat = [80u8, 200u8];
        let mut results = Vec::new();
        for matrix in [YuvMatrix::Bt601, YuvMatrix::Bt709, YuvMatrix::Bt2020Ncl] {
            let color = YuvColor {
                matrix,
                full_range: true,
                ..YuvColor::default()
            };
            let v = YuvView::packed_nv12(2, 2, &y_mid, &uv_sat, color);
            let (out, _) = prep.preprocess_yuv(&v).unwrap();
            let actual = [out[0], out[4], out[8]];
            let expected = reco_core::render::color::yuv_to_rgb(
                100.0 / 255.0,
                80.0 / 255.0,
                200.0 / 255.0,
                color,
            );
            for c in 0..3 {
                assert!((actual[c] - expected[c] as f32).abs() < 1e-5);
            }
            results.push(actual);
        }
        assert!((results[0][0] - results[1][0]).abs() > 0.04);
        assert!((results[1][0] - results[2][0]).abs() > 0.02);
    }

    #[test]
    fn rgba_stretch_imagenet_matches_expected_channels() {
        // Pure red pixel (255, 0, 0, 255).
        let rgba = [
            255u8, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255,
        ];
        let mut prep =
            CpuPreprocessor::new((2, 2), ResizeMode::Stretch, NormalizeMode::ImageNet).unwrap();
        let (out, _) = prep.preprocess_rgba(&rgba, 2, 2).unwrap();
        let exp_r = (1.0 - 0.485) / 0.229;
        let exp_g = -0.456 / 0.224;
        let exp_b = -0.406 / 0.225;
        assert!((out[0] - exp_r).abs() < 1e-5);
        assert!((out[4] - exp_g).abs() < 1e-5);
        assert!((out[8] - exp_b).abs() < 1e-5);
    }

    #[test]
    fn letterbox_uses_symmetric_pixel_center_sampling() {
        // 16x4 ramp R(x) = x * 16 letterboxed to 4x4 (scale = 0.25, pad_y = 1, content = 4x1).
        let (w, h) = (16u32, 4u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let v = (x * 16) as u8;
                rgba[i] = v;
                rgba[i + 1] = v;
                rgba[i + 2] = v;
            }
        }
        let mut prep =
            CpuPreprocessor::new((4, 4), ResizeMode::YOLO_LETTERBOX, NormalizeMode::Raw255)
                .unwrap();
        let (out, xf) = prep.preprocess_rgba(&rgba, w, h).unwrap();
        assert_eq!(xf.content_size, (4, 1));
        assert_eq!(xf.pad_y, 1);
        // Pixel centers dx=0..3 map to src_x = 1.5, 5.5, 9.5, 13.5 -> values 24, 88, 152, 216.
        for (dx, expected) in [24.0f32, 88.0, 152.0, 216.0].into_iter().enumerate() {
            let actual = out[4 + dx];
            assert!(
                (actual - expected).abs() < 1e-4,
                "dx={dx}: {actual} != {expected}"
            );
        }
    }
}
