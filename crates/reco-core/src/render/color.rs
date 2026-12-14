//! Nonlinear YCbCr matrix/range conversion and single-pass HDR-to-SDR tone-mapping
//! shared by CPU and GPU render and delivery paths.

pub use reco_interop::format::{
    ColorPrimaries, ColorTransfer, YuvColor, YuvMatrix, YuvSampleFormat,
};

/// Luminance tone-mapping operator used when converting HDR to SDR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToneMapOperator {
    /// ITU-R BT.2390-11 Hermite spline roll-off in perceptual luminance.
    #[default]
    Bt2390,
    /// Luminance-preserving extended Reinhard roll-off (`L * (1 + L / L_white^2) / (1 + L)`).
    ReinhardExtended,
}

/// Colour transfer behavior between decoded source frames and the render target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputColorMode {
    /// Preserve source primaries and transfer characteristics unchanged.
    #[default]
    Passthrough,
    /// Convert HDR or BT.2020 wide-gamut sources into SDR BT.709 `[0, 1]` in the stitch pass.
    ///
    /// No-op when the source is already SDR BT.709.
    ToneMapSdr(ToneMapOperator),
}

/// Resolve the YCbCr delivery matrix matching the render target after applying `mode`.
///
/// Tone-mapped HDR outputs are encoded in BT.709; passthrough outputs retain the source matrix.
pub const fn effective_delivery_matrix(source: YuvColor, mode: OutputColorMode) -> YuvMatrix {
    match mode {
        OutputColorMode::ToneMapSdr(_) if source.is_hdr() => YuvMatrix::Bt709,
        _ => source.matrix,
    }
}

pub(crate) fn yuv_matrix_luma(matrix: YuvMatrix) -> [f32; 3] {
    match matrix {
        YuvMatrix::Bt709 => [0.2126, 0.7152, 0.0722],
        YuvMatrix::Bt2020Ncl => [0.2627, 0.6780, 0.0593],
        YuvMatrix::Bt601 => [0.299, 0.587, 0.114],
    }
}

/// Pack source YCbCr decode flags and optional HDR-to-SDR tone-mapping mode into `flags.w`.
///
/// Bit layout (SYNC_WITH `shaders/video_sampling.wgsl`):
/// - bit 0: `full_range`
/// - bits 1..=2: `YuvMatrix` (`0=Bt709`, `1=Bt2020Ncl`, `2=Bt601`)
/// - bit 3: `YuvSampleFormat::P010`
/// - bits 4..=5: `ColorTransfer` (`0=Sdr`, `1=Pq`, `2=Hlg`, set only when tone-mapping is active)
/// - bit 6: `ColorPrimaries::Bt2020` (set only when tone-mapping is active)
/// - bits 7..=8: tone-map operator (`0=Passthrough`, `1=Bt2390`, `2=ReinhardExtended`)
#[cfg(feature = "gpu")]
pub(crate) fn yuv_flags(color: YuvColor, mode: OutputColorMode) -> u32 {
    let base = u32::from(color.full_range)
        | ((color.matrix as u32) << 1)
        | (u32::from(color.samples == YuvSampleFormat::P010) << 3);
    match mode {
        OutputColorMode::ToneMapSdr(op) if color.is_hdr() => {
            let op_code = match op {
                ToneMapOperator::Bt2390 => 1u32,
                ToneMapOperator::ReinhardExtended => 2u32,
            };
            base | ((color.transfer as u32) << 4)
                | (u32::from(color.primaries == ColorPrimaries::Bt2020) << 6)
                | (op_code << 7)
        }
        _ => base,
    }
}

// ---- Single-pass HDR-to-SDR tone-mapping (SYNC_WITH `shaders/video_sampling.wgsl`) ----

const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;

const HLG_A: f64 = 0.17883277;
const HLG_B: f64 = 0.28466892;
const HLG_C: f64 = 0.55991073;

const BT709_ALPHA: f64 = 1.09929682680944;
const BT709_BETA: f64 = 0.018053968510807;
const BT709_BETA_LIN: f64 = 4.5 * BT709_BETA;

const HDR_PEAK_NITS: f64 = 1000.0;
const SDR_WHITE_NITS: f64 = 203.0;
// Precomputed ITU-R BT.2390 constants for HDR_PEAK_NITS = 1000.0, SDR_WHITE_NITS = 203.0:
//   E_MAX   = pq_oetf(1000.0 / 10_000.0)
//   MAX_LUM = pq_oetf(203.0 / 10_000.0) / E_MAX
//   KS      = 1.5 * MAX_LUM - 0.5
const BT2390_E_MAX: f64 = 0.751_827_096_247_041;
const BT2390_MAX_LUM: f64 = 0.772_370_248_346_042_2;
const BT2390_KS: f64 = 0.658_555_372_519_063_4;

#[inline]
fn pq_eotf(e: f64) -> f64 {
    if e <= 0.0 {
        return 0.0;
    }
    let ep = e.powf(1.0 / PQ_M2);
    let num = (ep - PQ_C1).max(0.0);
    if num <= 0.0 {
        return 0.0;
    }
    let den = (PQ_C2 - PQ_C3 * ep).max(1e-12);
    (num / den).powf(1.0 / PQ_M1)
}

#[inline]
fn pq_oetf(l: f64) -> f64 {
    if l <= 0.0 {
        return 0.0;
    }
    let lp = l.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * lp) / (1.0 + PQ_C3 * lp)).powf(PQ_M2)
}

#[inline]
fn hlg_inv_oetf(e: f64) -> f64 {
    if e <= 0.0 {
        0.0
    } else if e <= 0.5 {
        (e * e) / 3.0
    } else {
        (((e - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
    }
}

#[inline]
fn bt709_eotf(e: f64) -> f64 {
    if e <= 0.0 {
        0.0
    } else if e < BT709_BETA_LIN {
        e / 4.5
    } else {
        ((e + (BT709_ALPHA - 1.0)) / BT709_ALPHA).powf(1.0 / 0.45)
    }
}

#[inline]
fn bt709_oetf(l: f64) -> f64 {
    if l <= 0.0 {
        0.0
    } else if l < BT709_BETA {
        4.5 * l
    } else {
        (BT709_ALPHA * l.powf(0.45) - (BT709_ALPHA - 1.0)).clamp(0.0, 1.0)
    }
}

/// Apply optional HDR-to-SDR tone-mapping and BT.2020-to-BT.709 gamut compression
/// to nonlinear R'G'B' in `[0, 1]`.
///
/// Mirrors `apply_output_color` in `shaders/video_sampling.wgsl`. Returns `rgb`
/// unchanged for [`OutputColorMode::Passthrough`] or SDR BT.709 inputs.
#[inline]
pub fn apply_output_color(rgb: [f64; 3], color: YuvColor, mode: OutputColorMode) -> [f64; 3] {
    let OutputColorMode::ToneMapSdr(op) = mode else {
        return rgb;
    };
    if !color.is_hdr() {
        return rgb;
    }

    let luma_w = if color.primaries == ColorPrimaries::Bt2020 {
        [0.2627, 0.6780, 0.0593]
    } else {
        [0.2126, 0.7152, 0.0722]
    };

    // 1. Inverse EOTF into display-referred linear RGB (nits).
    let rgb_nits = match color.transfer {
        ColorTransfer::Pq => rgb.map(|c| pq_eotf(c.clamp(0.0, 1.0)) * 10_000.0),
        ColorTransfer::Hlg => {
            let scene = rgb.map(|c| hlg_inv_oetf(c.clamp(0.0, 1.0)));
            let ys = scene[0] * luma_w[0] + scene[1] * luma_w[1] + scene[2] * luma_w[2];
            let gain = if ys > 0.0 { ys.powf(0.2) } else { 0.0 };
            scene.map(|c| c * (HDR_PEAK_NITS * gain))
        }
        ColorTransfer::Sdr => rgb.map(|c| bt709_eotf(c.clamp(0.0, 1.0)) * SDR_WHITE_NITS),
    };

    // 2. Luminance-preserving tone-mapping into normalized SDR linear light (1.0 = SDR white).
    let mut rgb_sdr = if color.transfer == ColorTransfer::Sdr {
        rgb_nits.map(|c| c / SDR_WHITE_NITS)
    } else {
        let y_in = rgb_nits[0] * luma_w[0] + rgb_nits[1] * luma_w[1] + rgb_nits[2] * luma_w[2];
        if y_in <= 0.0 {
            [0.0; 3]
        } else {
            let scale = match op {
                ToneMapOperator::Bt2390 => {
                    let e1 = (pq_oetf((y_in / 10_000.0).min(1.0)) / BT2390_E_MAX).clamp(0.0, 1.0);
                    let e2 = if e1 < BT2390_KS {
                        e1
                    } else {
                        let t = ((e1 - BT2390_KS) / (1.0 - BT2390_KS)).clamp(0.0, 1.0);
                        let t2 = t * t;
                        let t3 = t2 * t;
                        (2.0 * t3 - 3.0 * t2 + 1.0) * BT2390_KS
                            + (t3 - 2.0 * t2 + t) * (1.0 - BT2390_KS)
                            + (-2.0 * t3 + 3.0 * t2) * BT2390_MAX_LUM
                    };
                    let y_out_nits = pq_eotf(e2 * BT2390_E_MAX) * 10_000.0;
                    (y_out_nits / y_in) / SDR_WHITE_NITS
                }
                ToneMapOperator::ReinhardExtended => {
                    let l_in = y_in / SDR_WHITE_NITS;
                    let l_white = HDR_PEAK_NITS / SDR_WHITE_NITS;
                    let l_out =
                        (l_in * (1.0 + l_in / (l_white * l_white)) / (1.0 + l_in)).clamp(0.0, 1.0);
                    l_out / y_in
                }
            };
            rgb_nits.map(|c| c * scale)
        }
    };

    // 3. BT.2020 -> BT.709 linear matrix (ITU-R BT.2087) + soft luminance-preserving gamut clip.
    if color.primaries == ColorPrimaries::Bt2020 {
        let [r, g, b] = rgb_sdr;
        rgb_sdr = [
            1.6604910 * r - 0.5876411 * g - 0.0728499 * b,
            -0.1245505 * r + 1.1328999 * g - 0.0083494 * b,
            -0.0181508 * r - 0.1005789 * g + 1.1187297 * b,
        ];
    }
    let y709 = (0.2126 * rgb_sdr[0] + 0.7152 * rgb_sdr[1] + 0.0722 * rgb_sdr[2]).clamp(0.0, 1.0);
    let min_c = rgb_sdr[0].min(rgb_sdr[1]).min(rgb_sdr[2]);
    if min_c < 0.0 {
        let t = y709 / (y709 - min_c).max(1e-7);
        rgb_sdr = rgb_sdr.map(|c| y709 + (c - y709) * t);
    }
    let max_c = rgb_sdr[0].max(rgb_sdr[1]).max(rgb_sdr[2]);
    if max_c > 1.0 {
        let t = (1.0 - y709) / (max_c - y709).max(1e-7);
        rgb_sdr = rgb_sdr.map(|c| y709 + (c - y709) * t);
    }

    // 4. BT.709 OETF into nonlinear SDR R'G'B'.
    rgb_sdr.map(|c| bt709_oetf(c.clamp(0.0, 1.0)))
}

/// Downsample an MSB-aligned 10-bit P010 sample (`code << 6`) to an 8-bit sample,
/// matching the limited-range and full-range luma/chroma rounding used by host decoders.
#[inline]
pub fn downsample_p010_to_u8(raw: u16, full_range: bool, chroma: bool) -> u8 {
    let code = i32::from((raw >> 6) & 1023);
    let sample = if !full_range {
        (code + 2) / 4
    } else if chroma {
        128 + ((code - 512) * 255 + 511).div_euclid(1023)
    } else {
        (code * 255 + 511) / 1023
    };
    sample.clamp(0, 255) as u8
}

pub(crate) fn yuv_encode_range(color: YuvColor) -> (f32, f32, f32) {
    if color.full_range {
        (0.0, 255.0, 255.0)
    } else {
        (16.0, 219.0, 224.0)
    }
}

pub(crate) fn yuv_encode_coefficients(color: YuvColor) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let [kr, kg, kb] = yuv_matrix_luma(color.matrix);
    let (cb, cr) = match color.matrix {
        YuvMatrix::Bt709 => ([-0.1146, -0.3854, 0.5], [0.5, -0.4542, -0.0458]),
        _ => (
            [-kr / (2.0 * (1.0 - kb)), -kg / (2.0 * (1.0 - kb)), 0.5],
            [0.5, -kg / (2.0 * (1.0 - kr)), -kb / (2.0 * (1.0 - kr))],
        ),
    };
    ([kr, kg, kb], cb, cr)
}

/// Convert normalized YCbCr samples to clamped nonlinear R'G'B' in `[0, 1]`.
///
/// Applies only matrix coefficients and code-range scaling. P010 samples use
/// `(code << 6) / 65535`, including when interpolated between texels.
#[inline]
pub fn yuv_to_rgb(y: f64, cb: f64, cr: f64, color: YuvColor) -> [f64; 3] {
    YuvToRgb::new(color).convert(y, cb, cr)
}

#[derive(Clone, Copy)]
pub(crate) struct YuvToRgb {
    black: f64,
    neutral: f64,
    y_scale: f64,
    c_scale: f64,
    matrix: [f64; 4],
}

impl YuvToRgb {
    pub(crate) fn new(color: YuvColor) -> Self {
        let (black, neutral, y_scale, c_scale) = match (color.samples, color.full_range) {
            (YuvSampleFormat::Unorm8, false) => {
                (16.0 / 255.0, 128.0 / 255.0, 255.0 / 219.0, 255.0 / 224.0)
            }
            (YuvSampleFormat::Unorm8, true) => (0.0, 128.0 / 255.0, 1.0, 1.0),
            (YuvSampleFormat::P010, full) => {
                // The R16Unorm plane stores 64 times each code.
                let codes_per_unorm = 65535.0 / 64.0;
                let neutral = 512.0 / codes_per_unorm;
                if full {
                    (
                        0.0,
                        neutral,
                        codes_per_unorm / 1023.0,
                        codes_per_unorm / 1023.0,
                    )
                } else {
                    (
                        64.0 / codes_per_unorm,
                        neutral,
                        codes_per_unorm / 876.0,
                        codes_per_unorm / 896.0,
                    )
                }
            }
        };
        let matrix = match color.matrix {
            YuvMatrix::Bt709 => [1.5748, 0.1873, 0.4681, 1.8556],
            YuvMatrix::Bt2020Ncl => [1.4746, 0.1645531268, 0.5713531268, 1.8814],
            YuvMatrix::Bt601 => [1.402, 0.3441362862, 0.7141362862, 1.772],
        };
        Self {
            black,
            neutral,
            y_scale,
            c_scale,
            matrix,
        }
    }

    #[inline]
    pub(crate) fn convert(self, y: f64, cb: f64, cr: f64) -> [f64; 3] {
        let y = (y - self.black) * self.y_scale;
        let cb = (cb - self.neutral) * self.c_scale;
        let cr = (cr - self.neutral) * self.c_scale;
        let [r_cr, g_cb, g_cr, b_cb] = self.matrix;
        [
            (y + r_cr * cr).clamp(0.0, 1.0),
            (y - g_cb * cb - g_cr * cr).clamp(0.0, 1.0),
            (y + b_cb * cb).clamp(0.0, 1.0),
        ]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const RGB_PATCHES: [[u8; 3]; 6] = [
        [0, 0, 0],
        [255, 255, 255],
        [128, 128, 128],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
    ];

    pub(crate) const P010_VECTORS: [(bool, [u16; 3], [u8; 3]); 8] = [
        (false, [64, 512, 512], [0; 3]),
        (false, [940, 512, 512], [255; 3]),
        (false, [502, 512, 512], [128; 3]),
        (false, [385, 221, 920], [255, 41, 0]),
        (true, [0, 512, 512], [0; 3]),
        (true, [1023, 512, 512], [255; 3]),
        (true, [512, 512, 512], [128; 3]),
        (true, [500, 260, 855], [251, 86, 6]),
    ];

    pub(crate) fn vectors() -> impl Iterator<Item = (YuvColor, [[u8; 3]; 6])> {
        [
            (
                YuvMatrix::Bt709,
                false,
                [
                    [16, 128, 128],
                    [235, 128, 128],
                    [126, 128, 128],
                    [63, 102, 240],
                    [173, 42, 26],
                    [32, 240, 118],
                ],
            ),
            (
                YuvMatrix::Bt709,
                true,
                [
                    [0, 128, 128],
                    [255, 128, 128],
                    [128, 128, 128],
                    [54, 99, 255],
                    [182, 30, 12],
                    [18, 255, 116],
                ],
            ),
            (
                YuvMatrix::Bt2020Ncl,
                false,
                [
                    [16, 128, 128],
                    [235, 128, 128],
                    [126, 128, 128],
                    [74, 97, 240],
                    [164, 47, 25],
                    [29, 240, 119],
                ],
            ),
            (
                YuvMatrix::Bt2020Ncl,
                true,
                [
                    [0, 128, 128],
                    [255, 128, 128],
                    [128, 128, 128],
                    [67, 92, 255],
                    [173, 36, 11],
                    [15, 255, 118],
                ],
            ),
            (
                YuvMatrix::Bt601,
                false,
                [
                    [16, 128, 128],
                    [235, 128, 128],
                    [126, 128, 128],
                    [81, 90, 240],
                    [145, 54, 34],
                    [41, 240, 110],
                ],
            ),
            (
                YuvMatrix::Bt601,
                true,
                [
                    [0, 128, 128],
                    [255, 128, 128],
                    [128, 128, 128],
                    [76, 85, 255],
                    [150, 44, 21],
                    [29, 255, 107],
                ],
            ),
        ]
        .into_iter()
        .map(|(matrix, full_range, codes)| {
            (
                YuvColor {
                    matrix,
                    full_range,
                    ..Default::default()
                },
                codes,
            )
        })
    }

    #[test]
    fn color_vectors_p010_and_range_endpoints() {
        for (color, codes) in vectors() {
            for (exp_rgb, exp_yuv) in RGB_PATCHES.into_iter().zip(codes) {
                let [y, cb, cr] = exp_yuv.map(|c| f64::from(c) / 255.0);
                let rgb = yuv_to_rgb(y, cb, cr, color).map(|c| (c * 255.0).round() as u8);
                assert!(
                    rgb.into_iter()
                        .zip(exp_rgb)
                        .all(|(a, e)| a.abs_diff(e) <= 2)
                );
                let mut nv12 = Vec::new();
                crate::render::nv12_cpu::rgba_to_nv12_with_color_into(
                    &[exp_rgb[0], exp_rgb[1], exp_rgb[2], 255].repeat(4),
                    2,
                    2,
                    2,
                    color,
                    &mut nv12,
                )
                .unwrap();
                assert_eq!([nv12[0], nv12[4], nv12[5]], exp_yuv);
            }
        }
        let unorm = |code: u16| f64::from(code << 6) / 65535.0;
        for (full_range, code, exp) in P010_VECTORS {
            let color = YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                full_range,
                samples: YuvSampleFormat::P010,
                ..Default::default()
            };
            let [y, cb, cr] = code.map(unorm);
            assert!(
                yuv_to_rgb(y, cb, cr, color)
                    .into_iter()
                    .zip(exp)
                    .all(|(a, e)| (a * 255.0 - f64::from(e)).abs() <= 0.51)
            );
        }
        assert!(
            yuv_to_rgb(
                unorm(502),
                unorm(512),
                unorm(512),
                YuvColor {
                    samples: YuvSampleFormat::P010,
                    ..Default::default()
                }
            )
            .iter()
            .all(|x| (x - 0.5).abs() < 1e-12)
        );
        for (y, exp) in [(0, 0.0), (16, 0.0), (235, 1.0), (255, 1.0)] {
            assert!(
                yuv_to_rgb(
                    y as f64 / 255.0,
                    128.0 / 255.0,
                    128.0 / 255.0,
                    YuvColor::default()
                )
                .iter()
                .all(|v| (v - exp).abs() < 1e-12)
            );
        }
        for y in [0.0, 0.5, 1.0] {
            assert_eq!(
                yuv_to_rgb(
                    y,
                    128.0 / 255.0,
                    128.0 / 255.0,
                    YuvColor {
                        full_range: true,
                        ..Default::default()
                    }
                ),
                [y; 3]
            );
        }
    }

    #[test]
    fn hdr_tone_mapping_invariants_monotonicity_and_passthrough() {
        let sdr = YuvColor::default();
        let sample = [0.25, 0.55, 0.85];
        for op in [ToneMapOperator::Bt2390, ToneMapOperator::ReinhardExtended] {
            assert_eq!(
                apply_output_color(sample, sdr, OutputColorMode::ToneMapSdr(op)),
                sample
            );
            assert_eq!(
                effective_delivery_matrix(sdr, OutputColorMode::ToneMapSdr(op)),
                YuvMatrix::Bt709
            );
        }

        let hdr_cases = [
            YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                transfer: ColorTransfer::Pq,
                primaries: ColorPrimaries::Bt2020,
                ..Default::default()
            },
            YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                transfer: ColorTransfer::Hlg,
                primaries: ColorPrimaries::Bt2020,
                ..Default::default()
            },
            YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                transfer: ColorTransfer::Sdr,
                primaries: ColorPrimaries::Bt2020,
                ..Default::default()
            },
        ];

        for color in hdr_cases {
            assert_eq!(
                apply_output_color(sample, color, OutputColorMode::Passthrough),
                sample
            );
            assert_eq!(
                effective_delivery_matrix(color, OutputColorMode::Passthrough),
                YuvMatrix::Bt2020Ncl
            );

            for op in [ToneMapOperator::Bt2390, ToneMapOperator::ReinhardExtended] {
                let mode = OutputColorMode::ToneMapSdr(op);
                assert_eq!(effective_delivery_matrix(color, mode), YuvMatrix::Bt709);

                // Black stays exact black and neutral ramp stays strictly bounded and monotonic.
                assert_eq!(apply_output_color([0.0; 3], color, mode), [0.0; 3]);
                let mut prev = -1.0f64;
                for step in 0..=100 {
                    let v = f64::from(step) / 100.0;
                    let out = apply_output_color([v; 3], color, mode);
                    assert!(
                        out.iter()
                            .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c))
                    );
                    assert!(
                        (out[0] - out[1]).abs() < 1e-6 && (out[1] - out[2]).abs() < 1e-6,
                        "neutral color shifted hue: {out:?}"
                    );
                    assert!(
                        out[0] + 1e-9 >= prev,
                        "non-monotonic tone-map at step {step}: {prev} -> {}",
                        out[0]
                    );
                    prev = out[0];
                }
                assert!(
                    prev > 0.95,
                    "peak white compressed too aggressively: {prev}"
                );

                // Out-of-BT.709-gamut BT.2020 primaries stay finite and inside [0, 1].
                for primary in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
                    let out = apply_output_color(primary, color, mode);
                    assert!(
                        out.iter()
                            .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)),
                        "out-of-range primary {primary:?} -> {out:?}"
                    );
                }
            }
        }

        // BT.2390 leaves HLG 50% midtones (~50.7 nits, below KS) untouched relative to BT.709 OETF.
        let hlg = hdr_cases[1];
        let mid = apply_output_color(
            [0.5; 3],
            hlg,
            OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
        );
        let expected_mid = bt709_oetf((1000.0 * (1.0f64 / 12.0).powf(1.2)) / SDR_WHITE_NITS);
        assert!(
            (mid[0] - expected_mid).abs() < 1e-5,
            "{mid:?} vs {expected_mid}"
        );

        // Precomputed BT.2390 constants match pq_oetf evaluation to f64 precision.
        let e_max = pq_oetf(HDR_PEAK_NITS / 10_000.0);
        let max_lum = pq_oetf(SDR_WHITE_NITS / 10_000.0) / e_max;
        let ks = 1.5 * max_lum - 0.5;
        assert!((BT2390_E_MAX - e_max).abs() < 1e-15);
        assert!((BT2390_MAX_LUM - max_lum).abs() < 1e-15);
        assert!((BT2390_KS - ks).abs() < 1e-15);

        // P010 -> 8-bit downsampling matches limited and full-range luma/chroma endpoints.
        assert_eq!(downsample_p010_to_u8(64 << 6, false, false), 16);
        assert_eq!(downsample_p010_to_u8(940 << 6, false, false), 235);
        assert_eq!(downsample_p010_to_u8(512 << 6, false, true), 128);
        assert_eq!(downsample_p010_to_u8(768 << 6, true, false), 191);
        assert_eq!(downsample_p010_to_u8(1023 << 6, true, false), 255);
        assert_eq!(downsample_p010_to_u8(512 << 6, true, true), 128);
        assert_eq!(downsample_p010_to_u8(1023 << 6, true, true), 255);
    }
}
