//! Prepared 1D color curves, precomposed RGB color-match matrices, and direct-YUV range LUTs.
//!
//! Replaces per-pixel `powf`/`exp2`/`log2` calls during CPU grading and HDR tone-mapping
//! with L1-resident `f32` curves while sharing `render::color`'s static `OnceLock` BT.709
//! EOTF/OETF LUTs and `PreparedColorGrade` coefficients (`<= 1` LSB accuracy against
//! `render::color::apply_output_color_prepared`).

use crate::render::color::{
    BT709_LUT_LEN, BT2390_E_MAX, BT2390_KS, BT2390_MAX_LUM, ColorGrade, ColorPrimaries,
    ColorTransfer, HDR_PEAK_NITS, OutputColorMode, PreparedColorGrade, SDR_WHITE_NITS,
    ToneMapOperator, YuvColor, YuvMatrix, apply_output_color_prepared, bt709_eotf_lut,
    bt709_eotf_with_lut_f32, bt709_oetf_lut, bt709_oetf_with_lut_f32, bt1886_eotf,
    bt1886_inv_eotf_lut, bt1886_inv_eotf_with_lut_f32, grading_luma_weights, hlg_inv_oetf,
    map_to_bt709_sdr_f32, pq_eotf, pq_oetf,
};
use crate::render::color_match::CameraColorTransform;

const CURVE_LEN: usize = 1025;
const CURVE_MAX: f32 = (CURVE_LEN - 1) as f32;
const LO_DIRECT_LEN: usize = 1024;
const LO_DIRECT_MAX: f32 = (LO_DIRECT_LEN - 1) as f32;
const HI_DIRECT_LEN: usize = 2048;
const HI_DIRECT_MAX: f32 = (HI_DIRECT_LEN - 1) as f32;

/// Linearly interpolate a `CURVE_LEN`-entry `f32` table for `u in [0, 1]`.
#[inline(always)]
fn eval_lut(lut: &[f32; CURVE_LEN], u: f32) -> f32 {
    let t = u.clamp(0.0, 1.0) * CURVE_MAX;
    let idx = (t as usize).min(CURVE_LEN - 2);
    let frac = t - idx as f32;
    lut[idx] + frac * (lut[idx + 1] - lut[idx])
}

/// Evaluate a quadratic-knot curve (`y = (u^2) * max_val`) at `y >= 0`.
#[inline(always)]
fn eval_quad_lut(lut: &[f32; CURVE_LEN], y: f32, inv_max: f32) -> f32 {
    let u = (y * inv_max).clamp(0.0, 1.0).sqrt();
    eval_lut(lut, u)
}

/// Fast `f32` YUV -> nonlinear RGB decoder matching `render::color::YuvToRgb`.
#[derive(Clone, Copy)]
pub(crate) struct FastYuvToRgb {
    black: f32,
    neutral: f32,
    y_scale: f32,
    c_scale: f32,
    r_cr: f32,
    g_cb: f32,
    g_cr: f32,
    b_cb: f32,
}

impl FastYuvToRgb {
    /// Decoder for 8-bit unorm `[0..=255]` samples (input as `f32` in `0.0..=255.0`).
    pub(crate) fn for_u8(color: YuvColor) -> Self {
        let (black, y_scale, c_scale) = if color.full_range {
            (0.0, 1.0 / 255.0, 1.0 / 255.0)
        } else {
            (16.0, 1.0 / 219.0, 1.0 / 224.0)
        };
        let (r_cr, g_cb, g_cr, b_cb) = matrix_coeffs(color.matrix);
        Self {
            black,
            neutral: 128.0,
            y_scale,
            c_scale,
            r_cr,
            g_cb,
            g_cr,
            b_cb,
        }
    }

    /// Decoder for 10-bit P010 codes `0..=1023` (input as `f32` in `0.0..=1023.0`).
    pub(crate) fn for_p010_code(color: YuvColor) -> Self {
        let (black, y_scale, c_scale) = if color.full_range {
            (0.0, 1.0 / 1023.0, 1.0 / 1023.0)
        } else {
            (64.0, 1.0 / 876.0, 1.0 / 896.0)
        };
        let (r_cr, g_cb, g_cr, b_cb) = matrix_coeffs(color.matrix);
        Self {
            black,
            neutral: 512.0,
            y_scale,
            c_scale,
            r_cr,
            g_cb,
            g_cr,
            b_cb,
        }
    }

    #[inline]
    pub(crate) fn convert(self, y: f32, cb: f32, cr: f32) -> [f32; 3] {
        let y = (y - self.black) * self.y_scale;
        let cb = (cb - self.neutral) * self.c_scale;
        let cr = (cr - self.neutral) * self.c_scale;
        [
            (y + self.r_cr * cr).clamp(0.0, 1.0),
            (y - self.g_cb * cb - self.g_cr * cr).clamp(0.0, 1.0),
            (y + self.b_cb * cb).clamp(0.0, 1.0),
        ]
    }
}

#[inline]
const fn matrix_coeffs(matrix: YuvMatrix) -> (f32, f32, f32, f32) {
    match matrix {
        YuvMatrix::Bt709 => (1.5748, 0.1873, 0.4681, 1.8556),
        YuvMatrix::Bt2020Ncl => (1.4746, 0.164_553_13, 0.571_353_1, 1.8814),
        YuvMatrix::Bt601 => (1.402, 0.344_136_3, 0.714_136_3, 1.772),
    }
}

/// Precomposed per-camera RGB affine matrix equivalent to `apply_color_transfer_f64`.
///
/// Exact composition `M_yuv2rgb_709 * diag(scale) * M_rgb2yuv_709` plus `M_yuv2rgb_709 * offset`,
/// valid for any source colour matrix and preserving final `[0, 1]` RGB clamping.
#[derive(Clone, Copy)]
pub(crate) struct ColorMatchRgb {
    pub identity: bool,
    m: [[f32; 3]; 3],
    b: [f32; 3],
}

impl ColorMatchRgb {
    pub(crate) fn from_transform(t: CameraColorTransform) -> Self {
        if t.is_identity() {
            return Self {
                identity: true,
                m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                b: [0.0; 3],
            };
        }
        // Matches `rgb_to_yuv_f64` and `yuv_to_rgb_f64` in `render/color_match.rs`.
        const R2Y: [[f64; 3]; 3] = [
            [0.2126, 0.7152, 0.0722],
            [-0.1146, -0.3854, 0.5],
            [0.5, -0.4542, -0.0458],
        ];
        const Y2R: [[f64; 3]; 3] = [
            [1.0, 0.0, 1.5748],
            [1.0, -0.1873, -0.4681],
            [1.0, 1.8556, 0.0],
        ];
        let s = t.scale.map(f64::from);
        let o = t.offset.map(f64::from);
        let mut m = [[0.0f32; 3]; 3];
        let mut b = [0.0f32; 3];
        for r in 0..3 {
            let mut off = 0.0;
            for k in 0..3 {
                off += Y2R[r][k] * o[k];
            }
            b[r] = off as f32;
            for c in 0..3 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += Y2R[r][k] * s[k] * R2Y[k][c];
                }
                m[r][c] = acc as f32;
            }
        }
        Self {
            identity: false,
            m,
            b,
        }
    }

    #[inline]
    pub(crate) fn apply(self, rgb: [f32; 3]) -> [f32; 3] {
        if self.identity {
            return rgb;
        }
        [
            (self.m[0][0] * rgb[0] + self.m[0][1] * rgb[1] + self.m[0][2] * rgb[2] + self.b[0])
                .clamp(0.0, 1.0),
            (self.m[1][0] * rgb[0] + self.m[1][1] * rgb[1] + self.m[1][2] * rgb[2] + self.b[1])
                .clamp(0.0, 1.0),
            (self.m[2][0] * rgb[0] + self.m[2][1] * rgb[1] + self.m[2][2] * rgb[2] + self.b[2])
                .clamp(0.0, 1.0),
        ]
    }
}

/// Sqrt-free 2-band linearly interpolated tone-gain table for SDR (`peak_lin == 1.0`).
#[derive(Clone)]
struct ToneGainTable {
    split_y: f32,
    lo_scale: f32,
    hi_scale: f32,
    lo: Box<[f32; LO_DIRECT_LEN]>,
    hi: Box<[f32; HI_DIRECT_LEN]>,
}

/// Prepared linear-light SDR grade parameters with 1D tone-gain table,
/// built directly from `render::color::PreparedColorGrade`.
#[derive(Clone)]
pub(crate) struct PreparedGrade {
    pre_gains: [f32; 3],
    luma_w: [f32; 3],
    peak_lin: f32,
    tone_max_y: f32,
    tone_gain: ToneGainTable,
    sat_base: f32,
    vibrance: f32,
    shadows_scaled: f64,
    highlights: f64,
    contrast: f64,
}

impl PreparedGrade {
    fn new(prepared: PreparedColorGrade, luma_w: [f64; 3], peak_lin: f64) -> Self {
        let pre_gains = prepared.gain.map(|g| g as f32);
        let max_pre = pre_gains[0].max(pre_gains[1]).max(pre_gains[2]).max(1.0);
        let tone_max_y = (peak_lin as f32 * max_pre * 1.05).max(1.0);
        let split_y = 0.25_f32.min(tone_max_y * 0.5);
        let mut lo = Box::new([1.0f32; LO_DIRECT_LEN]);
        for (i, slot) in lo.iter_mut().enumerate() {
            let y = if i == 0 {
                1e-8
            } else {
                (i as f64 / f64::from(LO_DIRECT_MAX)) * f64::from(split_y)
            };
            *slot = exact_grade_tone_gain(y, prepared) as f32;
        }
        let mut hi = Box::new([1.0f32; HI_DIRECT_LEN]);
        let hi_span = f64::from(tone_max_y - split_y);
        for (i, slot) in hi.iter_mut().enumerate() {
            let y = f64::from(split_y) + (i as f64 / f64::from(HI_DIRECT_MAX)) * hi_span;
            *slot = exact_grade_tone_gain(y, prepared) as f32;
        }
        let tone_gain = ToneGainTable {
            split_y,
            lo_scale: LO_DIRECT_MAX / split_y,
            hi_scale: HI_DIRECT_MAX / (tone_max_y - split_y),
            lo,
            hi,
        };

        Self {
            pre_gains,
            luma_w: luma_w.map(|v| v as f32),
            peak_lin: peak_lin as f32,
            tone_max_y,
            tone_gain,
            sat_base: prepared.sat_base as f32,
            vibrance: prepared.vibrance as f32,
            shadows_scaled: prepared.shadows_scaled,
            highlights: prepared.highlights,
            contrast: prepared.contrast,
        }
    }

    #[inline(always)]
    fn apply(&self, mut rgb: [f32; 3]) -> [f32; 3] {
        rgb[0] *= self.pre_gains[0];
        rgb[1] *= self.pre_gains[1];
        rgb[2] *= self.pre_gains[2];

        let lw = self.luma_w;
        let y = (rgb[0] * lw[0] + rgb[1] * lw[1] + rgb[2] * lw[2]).max(0.0);
        let mut y_c = y;
        if y > 1e-9 {
            let gain = if y <= self.tone_max_y {
                let tg = &self.tone_gain;
                if y <= tg.split_y {
                    let t = y * tg.lo_scale;
                    let idx = (t as usize).min(LO_DIRECT_LEN - 2);
                    let frac = t - idx as f32;
                    tg.lo[idx] + frac * (tg.lo[idx + 1] - tg.lo[idx])
                } else {
                    let t = (y - tg.split_y) * tg.hi_scale;
                    let idx = (t as usize).min(HI_DIRECT_LEN - 2);
                    let frac = t - idx as f32;
                    tg.hi[idx] + frac * (tg.hi[idx + 1] - tg.hi[idx])
                }
            } else {
                let y64 = f64::from(y);
                let us = y64 / 0.18;
                let w_s = 1.0 / (1.0 + us * us);
                let uh = y64 / 0.65;
                let uh2 = uh * uh;
                let w_h = uh2 / (1.0 + uh2);
                let sh_stops = self.shadows_scaled * w_s + self.highlights * w_h;
                let t = us.log2() + sh_stops;
                let s = t / (1.0 + 0.25 * t * t).sqrt();
                (sh_stops + self.contrast * s).exp2() as f32
            };
            rgb[0] *= gain;
            rgb[1] *= gain;
            rgb[2] *= gain;
            y_c = y * gain;
        }

        if self.sat_base != 1.0 || self.vibrance != 0.0 {
            let chroma_scale = if self.vibrance != 0.0 {
                let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
                let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
                let sat_est = (max_c - min_c) / max_c.max(1e-6);
                (self.sat_base + self.vibrance * (1.0 - sat_est)).max(0.0)
            } else {
                self.sat_base.max(0.0)
            };
            rgb[0] = y_c + (rgb[0] - y_c) * chroma_scale;
            rgb[1] = y_c + (rgb[1] - y_c) * chroma_scale;
            rgb[2] = y_c + (rgb[2] - y_c) * chroma_scale;
        }

        soft_gamut_clip_f32(rgb, lw, self.peak_lin)
    }
}

#[inline]
fn exact_grade_tone_gain(y: f64, prepared: PreparedColorGrade) -> f64 {
    if y <= 1e-9 {
        return 1.0;
    }
    let us = y / 0.18;
    let w_s = 1.0 / (1.0 + us * us);
    let uh = y / 0.65;
    let uh2 = uh * uh;
    let w_h = uh2 / (1.0 + uh2);
    let sh_stops = prepared.shadows_scaled * w_s + prepared.highlights * w_h;
    let t = us.log2() + sh_stops;
    let s = t / (1.0 + 0.25 * t * t).sqrt();
    (sh_stops + prepared.contrast * s).exp2()
}

#[inline]
fn soft_gamut_clip_f32(mut rgb: [f32; 3], luma_w: [f32; 3], peak_lin: f32) -> [f32; 3] {
    let y = (rgb[0] * luma_w[0] + rgb[1] * luma_w[1] + rgb[2] * luma_w[2]).clamp(0.0, peak_lin);
    let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
    if min_c < 0.0 {
        let t = y / (y - min_c).max(1e-7);
        rgb[0] = y + (rgb[0] - y) * t;
        rgb[1] = y + (rgb[1] - y) * t;
        rgb[2] = y + (rgb[2] - y) * t;
    }
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    if max_c > peak_lin {
        let t = (peak_lin - y) / (max_c - y).max(1e-7);
        rgb[0] = y + (rgb[0] - y) * t;
        rgb[1] = y + (rgb[1] - y) * t;
        rgb[2] = y + (rgb[2] - y) * t;
    }
    [
        rgb[0].clamp(0.0, peak_lin),
        rgb[1].clamp(0.0, peak_lin),
        rgb[2].clamp(0.0, peak_lin),
    ]
}

/// Prepared fast 1D-curve evaluator matching `render::color::apply_output_color_prepared`.
#[derive(Clone)]
pub(crate) enum PreparedOutputColor {
    /// Zero-cost bypass (`Passthrough` or SDR + `ColorGrade::IDENTITY`).
    Identity,
    /// Sqrt-free SDR passthrough grading (`ColorTransfer::Sdr`, zero HDR tone-mapping).
    SdrGrade {
        eotf: &'static [f32; BT709_LUT_LEN],
        oetf: &'static [f32; BT709_LUT_LEN],
        grade: PreparedGrade,
    },
    /// Exact `f64` HDR passthrough grading (`PQ` / `HLG`) preserving sub-LSB accuracy across
    /// the full 10,000-nit gamut-clip transition without LUT quantization.
    PassthroughGrade {
        color: YuvColor,
        grade: PreparedColorGrade,
    },
    /// HDR/BT.2020-to-SDR tone-mapping with optional fused linear color grade.
    ToneMapSdr {
        transfer: ColorTransfer,
        bt2020_primaries: bool,
        src_luma_w: [f32; 3],
        eotf_lut: Box<[f32; CURVE_LEN]>,
        /// For HLG: maps scene luminance `ys in [0, 1]` -> `HDR_PEAK_NITS * ys^0.2`.
        hlg_gain_lut: Option<Box<[f32; CURVE_LEN]>>,
        /// Active HDR-to-SDR tone-map operator (`ReinhardExtended` evaluates analytically;
        /// `Bt2390` uses `bt2390_scale_lut` on `[0, HDR_PEAK_NITS]` and exact `1 / y_in` above).
        tm_op: ToneMapOperator,
        /// Maps `y_in` (nits, `[0, HDR_PEAK_NITS]`) -> SDR linear scale factor (quadratic knots).
        bt2390_scale_lut: Option<Box<[f32; CURVE_LEN]>>,
        grade: Option<PreparedGrade>,
        bt1886_inv_eotf: &'static [f32; BT709_LUT_LEN],
    },
}

impl PreparedOutputColor {
    pub(crate) fn new(color: YuvColor, mode: OutputColorMode, grade: ColorGrade) -> Self {
        let tone_map = match mode {
            OutputColorMode::ToneMapSdr(op) if color.is_hdr() => Some(op),
            _ => None,
        };
        let prepared = grade.prepare(color, mode);
        let graded = !prepared.is_identity();
        if tone_map.is_none() && !graded {
            return Self::Identity;
        }

        let src_luma_w64 = if color.primaries == ColorPrimaries::Bt2020 {
            [0.2627, 0.6780, 0.0593]
        } else {
            [0.2126, 0.7152, 0.0722]
        };

        let Some(op) = tone_map else {
            if color.transfer == ColorTransfer::Sdr {
                let grade_luma = grading_luma_weights(color, mode);
                return Self::SdrGrade {
                    eotf: bt709_eotf_lut(),
                    oetf: bt709_oetf_lut(),
                    grade: PreparedGrade::new(prepared, grade_luma, 1.0),
                };
            }
            return Self::PassthroughGrade {
                color,
                grade: prepared,
            };
        };

        let mut eotf_lut = Box::new([0.0f32; CURVE_LEN]);
        for (i, slot) in eotf_lut.iter_mut().enumerate() {
            let u = i as f64 / f64::from(CURVE_MAX);
            *slot = match color.transfer {
                ColorTransfer::Pq => (pq_eotf(u) * 10_000.0) as f32,
                ColorTransfer::Hlg => hlg_inv_oetf(u) as f32,
                ColorTransfer::Sdr => (bt1886_eotf(u) * SDR_WHITE_NITS) as f32,
            };
        }

        let hlg_gain_lut = (color.transfer == ColorTransfer::Hlg).then(|| {
            let mut lut = Box::new([0.0f32; CURVE_LEN]);
            for (i, slot) in lut.iter_mut().enumerate() {
                let u = i as f64 / f64::from(CURVE_MAX);
                let ys = u * u;
                *slot = if ys > 0.0 {
                    (HDR_PEAK_NITS * ys.powf(0.2)) as f32
                } else {
                    0.0
                };
            }
            lut
        });

        let bt2390_scale_lut =
            (color.transfer != ColorTransfer::Sdr && op == ToneMapOperator::Bt2390).then(|| {
                let mut lut = Box::new([0.0f32; CURVE_LEN]);
                for (i, slot) in lut.iter_mut().enumerate() {
                    let u = i as f64 / f64::from(CURVE_MAX);
                    let y_in = u * u * HDR_PEAK_NITS;
                    *slot = exact_bt2390_scale(y_in) as f32;
                }
                lut
            });

        Self::ToneMapSdr {
            transfer: color.transfer,
            bt2020_primaries: color.primaries == ColorPrimaries::Bt2020,
            src_luma_w: src_luma_w64.map(|v| v as f32),
            eotf_lut,
            hlg_gain_lut,
            tm_op: op,
            bt2390_scale_lut,
            grade: graded
                .then(|| PreparedGrade::new(prepared, grading_luma_weights(color, mode), 1.0)),
            bt1886_inv_eotf: bt1886_inv_eotf_lut(),
        }
    }

    #[inline]
    pub(crate) fn is_identity(&self) -> bool {
        matches!(self, Self::Identity)
    }

    #[inline]
    pub(crate) fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Identity => rgb,
            Self::SdrGrade { eotf, oetf, grade } => {
                let lin = [
                    bt709_eotf_with_lut_f32(eotf, rgb[0]),
                    bt709_eotf_with_lut_f32(eotf, rgb[1]),
                    bt709_eotf_with_lut_f32(eotf, rgb[2]),
                ];
                let out = grade.apply(lin);
                [
                    bt709_oetf_with_lut_f32(oetf, out[0]),
                    bt709_oetf_with_lut_f32(oetf, out[1]),
                    bt709_oetf_with_lut_f32(oetf, out[2]),
                ]
            }
            Self::PassthroughGrade { color, grade } => apply_output_color_prepared(
                [f64::from(rgb[0]), f64::from(rgb[1]), f64::from(rgb[2])],
                *color,
                OutputColorMode::Passthrough,
                *grade,
            )
            .map(|v| v as f32),
            Self::ToneMapSdr {
                transfer,
                bt2020_primaries,
                src_luma_w,
                eotf_lut,
                hlg_gain_lut,
                tm_op,
                bt2390_scale_lut,
                grade,
                bt1886_inv_eotf,
            } => {
                let mut rgb_nits = [
                    eval_lut(eotf_lut, rgb[0]),
                    eval_lut(eotf_lut, rgb[1]),
                    eval_lut(eotf_lut, rgb[2]),
                ];
                if let Some(hlg_lut) = hlg_gain_lut {
                    let ys = rgb_nits[0] * src_luma_w[0]
                        + rgb_nits[1] * src_luma_w[1]
                        + rgb_nits[2] * src_luma_w[2];
                    let g = if ys > 0.0 {
                        eval_quad_lut(hlg_lut, ys, 1.0)
                    } else {
                        0.0
                    };
                    rgb_nits[0] *= g;
                    rgb_nits[1] *= g;
                    rgb_nits[2] *= g;
                }

                let rgb_src_sdr = if *transfer == ColorTransfer::Sdr {
                    let inv = (1.0 / SDR_WHITE_NITS) as f32;
                    [rgb_nits[0] * inv, rgb_nits[1] * inv, rgb_nits[2] * inv]
                } else {
                    let y_in = rgb_nits[0] * src_luma_w[0]
                        + rgb_nits[1] * src_luma_w[1]
                        + rgb_nits[2] * src_luma_w[2];
                    if y_in <= 0.0 {
                        [0.0; 3]
                    } else {
                        const HDR_PEAK_F32: f32 = HDR_PEAK_NITS as f32;
                        const INV_HDR_PEAK_F32: f32 = (1.0 / HDR_PEAK_NITS) as f32;
                        const INV_SDR_WHITE_F32: f32 = (1.0 / SDR_WHITE_NITS) as f32;
                        const INV_L_WHITE_SQ_F32: f32 = ((SDR_WHITE_NITS / HDR_PEAK_NITS)
                            * (SDR_WHITE_NITS / HDR_PEAK_NITS))
                            as f32;
                        // Both operators saturate to `1.0` SDR-white above `HDR_PEAK_NITS`, so
                        // evaluating `1.0 / y_in` avoids interpolating across the 1000-nit clamp.
                        let scale = if y_in >= HDR_PEAK_F32 {
                            1.0 / y_in
                        } else {
                            match tm_op {
                                ToneMapOperator::Bt2390 => eval_quad_lut(
                                    bt2390_scale_lut
                                        .as_ref()
                                        .expect("BT.2390 HDR has tone-map table"),
                                    y_in,
                                    INV_HDR_PEAK_F32,
                                ),
                                ToneMapOperator::ReinhardExtended => {
                                    let l_in = y_in * INV_SDR_WHITE_F32;
                                    INV_SDR_WHITE_F32 * (1.0 + l_in * INV_L_WHITE_SQ_F32)
                                        / (1.0 + l_in)
                                }
                            }
                        };
                        [
                            rgb_nits[0] * scale,
                            rgb_nits[1] * scale,
                            rgb_nits[2] * scale,
                        ]
                    }
                };

                let mut rgb_sdr = map_to_bt709_sdr_f32(rgb_src_sdr, *bt2020_primaries);
                if let Some(g) = grade {
                    rgb_sdr = g.apply(rgb_sdr);
                }
                [
                    bt1886_inv_eotf_with_lut_f32(bt1886_inv_eotf, rgb_sdr[0]),
                    bt1886_inv_eotf_with_lut_f32(bt1886_inv_eotf, rgb_sdr[1]),
                    bt1886_inv_eotf_with_lut_f32(bt1886_inv_eotf, rgb_sdr[2]),
                ]
            }
        }
    }
}

fn exact_bt2390_scale(y_in: f64) -> f64 {
    if y_in <= 1e-12 {
        return 1.0 / SDR_WHITE_NITS;
    }
    let e1 = (pq_oetf((y_in / 10_000.0).min(1.0)) / BT2390_E_MAX).clamp(0.0, 1.0);
    if e1 < BT2390_KS {
        return 1.0 / SDR_WHITE_NITS;
    }
    let t = ((e1 - BT2390_KS) / (1.0 - BT2390_KS)).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * BT2390_KS
        + (t3 - 2.0 * t2 + t) * (1.0 - BT2390_KS)
        + (-2.0 * t3 + 3.0 * t2) * BT2390_MAX_LUM;
    let y_out_nits = pq_eotf(e2 * BT2390_E_MAX) * 10_000.0;
    (y_out_nits / y_in) / SDR_WHITE_NITS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::color::{ColorGradePreset, apply_output_color};
    use crate::render::color_match::apply_color_transfer_f64;

    #[test]
    fn prepared_curves_match_exact_output_color_within_one_lsb() {
        let sdr = YuvColor::default();
        let pq = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            primaries: ColorPrimaries::Bt2020,
            transfer: ColorTransfer::Pq,
            ..Default::default()
        };
        let hlg = YuvColor {
            transfer: ColorTransfer::Hlg,
            ..pq
        };
        let sdr_bt2020 = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            primaries: ColorPrimaries::Bt2020,
            transfer: ColorTransfer::Sdr,
            ..Default::default()
        };
        let cases = [
            (
                "sdr-daylight",
                sdr,
                OutputColorMode::Passthrough,
                ColorGradePreset::Daylight.static_grade().unwrap(),
            ),
            (
                "sdr-dramatic",
                sdr,
                OutputColorMode::Passthrough,
                ColorGradePreset::Dramatic.static_grade().unwrap(),
            ),
            (
                "sdr-vivid",
                sdr,
                OutputColorMode::Passthrough,
                ColorGradePreset::Vivid.static_grade().unwrap(),
            ),
            (
                "sdr-bt2020-dramatic",
                sdr_bt2020,
                OutputColorMode::Passthrough,
                ColorGradePreset::Dramatic.static_grade().unwrap(),
            ),
            (
                "pq-bt2390-daylight",
                pq,
                OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
                ColorGradePreset::Daylight.static_grade().unwrap(),
            ),
            (
                "pq-reinhard-none",
                pq,
                OutputColorMode::ToneMapSdr(ToneMapOperator::ReinhardExtended),
                ColorGrade::IDENTITY,
            ),
            (
                "hlg-bt2390-vivid",
                hlg,
                OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
                ColorGradePreset::Vivid.static_grade().unwrap(),
            ),
            (
                "pq-passthrough-grade",
                pq,
                OutputColorMode::Passthrough,
                ColorGradePreset::Dramatic.static_grade().unwrap(),
            ),
        ];

        let mut st = 0x9E37_79B9u32;
        let mut samples = Vec::with_capacity(4096);
        for _ in 0..4096 {
            let mut next = || {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (st >> 8) as f64 / ((1u32 << 24) - 1) as f64
            };
            samples.push([next(), next(), next()]);
        }

        for (label, color, mode, grade) in cases {
            let prep = PreparedOutputColor::new(color, mode, grade);
            let mut max_diff = 0u8;
            for &rgb64 in &samples {
                let exact = apply_output_color(rgb64, color, mode, grade);
                let fast = prep.apply(rgb64.map(|v| v as f32));
                for k in 0..3 {
                    let e = (exact[k] * 255.0).round().clamp(0.0, 255.0) as u8;
                    let f = (fast[k] * 255.0).round().clamp(0.0, 255.0) as u8;
                    max_diff = max_diff.max(e.abs_diff(f));
                }
            }
            assert!(
                max_diff <= 1,
                "{label}: max channel diff {max_diff} exceeded 1 LSB"
            );
        }

        // Near-zero PQ neutral sample with aggressive lift/contrast must also stay within 1 LSB.
        let pq_grade = ColorGrade {
            exposure_ev: 2.0,
            contrast: -0.5,
            shadows: 1.0,
            ..ColorGrade::IDENTITY
        };
        let prep = PreparedOutputColor::new(pq, OutputColorMode::Passthrough, pq_grade);
        let v = 7.0 / 876.0;
        let exact = apply_output_color([v; 3], pq, OutputColorMode::Passthrough, pq_grade);
        let fast = prep.apply([v as f32; 3]);
        for k in 0..3 {
            let e = (exact[k] * 255.0).round().clamp(0.0, 255.0) as u8;
            let f = (fast[k] * 255.0).round().clamp(0.0, 255.0) as u8;
            assert!(
                e.abs_diff(f) <= 1,
                "near-zero PQ channel {k}: exact={e}, fast={f}"
            );
        }

        // Saturated SDR highlight/shadow stress case near gamut clip + BT.709 OETF knee.
        let sdr_stress = ColorGrade {
            exposure_ev: 2.0,
            contrast: 0.5,
            highlights: 1.0,
            shadows: -1.0,
            ..ColorGrade::IDENTITY
        };
        let sdr_conv = crate::render::color::YuvToRgb::new(sdr);
        let stress_rgb64 = sdr_conv.convert(84.0 / 255.0, 80.0 / 255.0, 127.0 / 255.0);
        let prep_sdr = PreparedOutputColor::new(sdr, OutputColorMode::Passthrough, sdr_stress);
        let exact_sdr =
            apply_output_color(stress_rgb64, sdr, OutputColorMode::Passthrough, sdr_stress);
        let fast_sdr = prep_sdr.apply(stress_rgb64.map(|c| c as f32));
        for k in 0..3 {
            let e = (exact_sdr[k] * 255.0).round().clamp(0.0, 255.0) as u8;
            let f = (fast_sdr[k] * 255.0).round().clamp(0.0, 255.0) as u8;
            assert!(
                e.abs_diff(f) <= 1,
                "SDR stress channel {k}: exact={e}, fast={f}"
            );
        }

        // Saturated BT.2020 PQ P010 gamut-clip boundary stress case (codes 328, 716, 384).
        let pq_stress = ColorGrade {
            exposure_ev: 2.0,
            contrast: 0.5,
            shadows: -1.0,
            highlights: 1.0,
            saturation: 1.0,
            vibrance: 1.0,
            ..ColorGrade::IDENTITY
        };
        let pq_p010 = YuvColor {
            samples: crate::render::color::YuvSampleFormat::P010,
            ..pq
        };
        let pq_conv = crate::render::color::YuvToRgb::new(pq_p010);
        let pq_rgb64 = pq_conv.convert(
            f64::from(328u16 << 6) / 65535.0,
            f64::from(716u16 << 6) / 65535.0,
            f64::from(384u16 << 6) / 65535.0,
        );
        for mode in [
            OutputColorMode::Passthrough,
            OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
            OutputColorMode::ToneMapSdr(ToneMapOperator::ReinhardExtended),
        ] {
            let prep_pq = PreparedOutputColor::new(pq_p010, mode, pq_stress);
            let exact_pq = apply_output_color(pq_rgb64, pq_p010, mode, pq_stress);
            let fast_pq = prep_pq.apply(pq_rgb64.map(|c| c as f32));
            for k in 0..3 {
                let e = (exact_pq[k] * 255.0).round().clamp(0.0, 255.0) as u8;
                let f = (fast_pq[k] * 255.0).round().clamp(0.0, 255.0) as u8;
                assert!(
                    e.abs_diff(f) <= 1,
                    "PQ stress ({mode:?}) channel {k}: exact={e}, fast={f}"
                );
            }
        }

        // 1,000-nit PQ clamp boundary stress case (codes 718, 432, 517) across both tone-map operators.
        let clamp_grade = ColorGrade {
            exposure_ev: -0.25,
            saturation: 1.0,
            vibrance: 1.0,
            ..ColorGrade::IDENTITY
        };
        let clamp_rgb64 = pq_conv.convert(
            f64::from(718u16 << 6) / 65535.0,
            f64::from(432u16 << 6) / 65535.0,
            f64::from(517u16 << 6) / 65535.0,
        );
        for op in [ToneMapOperator::ReinhardExtended, ToneMapOperator::Bt2390] {
            let mode = OutputColorMode::ToneMapSdr(op);
            let prep_clamp = PreparedOutputColor::new(pq_p010, mode, clamp_grade);
            let exact_clamp = apply_output_color(clamp_rgb64, pq_p010, mode, clamp_grade);
            let fast_clamp = prep_clamp.apply(clamp_rgb64.map(|c| c as f32));
            for k in 0..3 {
                let e = (exact_clamp[k] * 255.0).round().clamp(0.0, 255.0) as u8;
                let f = (fast_clamp[k] * 255.0).round().clamp(0.0, 255.0) as u8;
                assert!(
                    e.abs_diff(f) <= 1,
                    "PQ 1000-nit clamp ({op:?}) channel {k}: exact={e}, fast={f}"
                );
            }
        }

        // Randomized differential sweep across all (YuvColor x OutputColorMode x extreme/random ColorGrade).
        let colors = [sdr, sdr_bt2020, pq, hlg];
        let modes = [
            OutputColorMode::Passthrough,
            OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
            OutputColorMode::ToneMapSdr(ToneMapOperator::ReinhardExtended),
        ];
        let mut s: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_f = || -> f64 {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        for &color in &colors {
            for &mode in &modes {
                for g_idx in 0..32 {
                    let grade = if g_idx < 8 {
                        // Extreme parameter corners
                        let sign = |bit: usize| if (g_idx & (1 << bit)) != 0 { 1.0 } else { -1.0 };
                        ColorGrade {
                            exposure_ev: 2.0 * sign(0),
                            contrast: 0.5 * sign(1),
                            highlights: sign(2),
                            shadows: -sign(2),
                            saturation: sign(0),
                            vibrance: sign(1),
                            temperature: sign(2),
                            tint: -sign(0),
                        }
                    } else {
                        ColorGrade {
                            exposure_ev: (next_f() * 4.0 - 2.0) as f32,
                            contrast: (next_f() - 0.5) as f32,
                            highlights: (next_f() * 2.0 - 1.0) as f32,
                            shadows: (next_f() * 2.0 - 1.0) as f32,
                            saturation: (next_f() * 2.0 - 1.0) as f32,
                            vibrance: (next_f() * 2.0 - 1.0) as f32,
                            temperature: (next_f() * 2.0 - 1.0) as f32,
                            tint: (next_f() * 2.0 - 1.0) as f32,
                        }
                    };
                    let prep = PreparedOutputColor::new(color, mode, grade);
                    for _ in 0..64 {
                        let rgb64 = [next_f(), next_f(), next_f()];
                        let exact = apply_output_color(rgb64, color, mode, grade);
                        let fast = prep.apply(rgb64.map(|v| v as f32));
                        for k in 0..3 {
                            let e = (exact[k] * 255.0).round().clamp(0.0, 255.0) as u8;
                            let f = (fast[k] * 255.0).round().clamp(0.0, 255.0) as u8;
                            assert!(
                                e.abs_diff(f) <= 1,
                                "fuzz ({color:?}, {mode:?}, {grade:?}, rgb={rgb64:?}) ch {k}: exact={e}, fast={f}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn precomposed_color_match_matrix_matches_reference() {
        let t = CameraColorTransform {
            scale: [1.18, 0.92, 1.11],
            offset: [-0.04, 0.03, -0.02],
        };
        let fast = ColorMatchRgb::from_transform(t);
        for r in [0.0, 0.25, 0.5, 0.75, 1.0] {
            for g in [0.0, 0.3, 0.7, 1.0] {
                for b in [0.0, 0.4, 0.8, 1.0] {
                    let exp = apply_color_transfer_f64([r, g, b], t);
                    let got = fast.apply([r as f32, g as f32, b as f32]);
                    for k in 0..3 {
                        assert!((exp[k] - f64::from(got[k])).abs() < 1e-5);
                    }
                }
            }
        }
    }
}
