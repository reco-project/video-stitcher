//! Nonlinear YCbCr matrix/range conversion, single-pass HDR-to-SDR tone-mapping,
//! and linear-light color grading shared by CPU and GPU render and delivery paths.

use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

pub use super::color_match::{ColorMatchError, ColorMatchMode};
pub use reco_interop::format::{
    ColorPrimaries, ColorTransfer, YuvColor, YuvMatrix, YuvSampleFormat,
};

/// Errors returned when validating [`ColorGrade`] parameters or parsing [`ColorGradePreset`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ColorGradeError {
    /// Unknown preset name passed to [`ColorGradePreset::from_str`].
    #[error("unknown color preset {0:?} (expected none, daylight, dramatic, vivid, or auto)")]
    UnknownPreset(String),
    /// A parametric grading field is NaN or infinite.
    #[error("color grade field '{field}' must be finite, got {value}")]
    NonFinite {
        /// Name of the invalid field.
        field: &'static str,
        /// Invalid value.
        value: f32,
    },
    /// A parametric grading field is outside its valid inclusive range.
    #[error("color grade field '{field}' out of range [{min}, {max}], got {value}")]
    OutOfRange {
        /// Name of the invalid field.
        field: &'static str,
        /// Invalid value.
        value: f32,
        /// Inclusive minimum.
        min: f32,
        /// Inclusive maximum.
        max: f32,
    },
}

/// Named single-pass linear-light color grading presets for common sports lighting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ColorGradePreset {
    /// Identity grade (zero-cost bypass).
    #[default]
    None,
    /// Clean everyday look: mild S-curve contrast, subtle vibrance, gentle highlight headroom.
    Daylight,
    /// Deeper HDR-polarizer look: tames midday glare and floodlight haze with strong highlight
    /// compression, crisp contrast, denser midtones, and controlled shadow detail.
    Dramatic,
    /// Broadcast punch: crisp contrast and boosted vibrance/saturation with protected highlights.
    Vivid,
    /// Live scene lighting auto-classification with smooth temporal grade adaptation.
    Auto,
}

impl ColorGradePreset {
    /// All supported presets in canonical order.
    pub const fn all() -> &'static [Self] {
        &[
            Self::None,
            Self::Daylight,
            Self::Dramatic,
            Self::Vivid,
            Self::Auto,
        ]
    }

    /// Canonical kebab-case preset name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Daylight => "daylight",
            Self::Dramatic => "dramatic",
            Self::Vivid => "vivid",
            Self::Auto => "auto",
        }
    }

    /// Fixed parametric [`ColorGrade`] for static presets, or `None` for [`Self::Auto`].
    pub const fn static_grade(self) -> Option<ColorGrade> {
        match self {
            Self::None => Some(ColorGrade::IDENTITY),
            Self::Daylight => Some(ColorGrade {
                exposure_ev: 0.0,
                contrast: 0.10,
                highlights: -0.26,
                shadows: 0.08,
                saturation: 0.05,
                vibrance: 0.14,
                temperature: 0.03,
                tint: 0.0,
            }),
            Self::Dramatic => Some(ColorGrade {
                exposure_ev: -0.18,
                contrast: 0.25,
                highlights: -0.54,
                shadows: 0.14,
                saturation: 0.04,
                vibrance: 0.16,
                temperature: 0.02,
                tint: 0.0,
            }),
            Self::Vivid => Some(ColorGrade {
                exposure_ev: 0.0,
                contrast: 0.15,
                highlights: -0.38,
                shadows: 0.10,
                saturation: 0.12,
                vibrance: 0.20,
                temperature: 0.03,
                tint: 0.0,
            }),
            Self::Auto => None,
        }
    }

    /// Convert this preset into a [`ColorGradeMode`].
    pub const fn mode(self) -> ColorGradeMode {
        match self.static_grade() {
            Some(grade) => ColorGradeMode::Static(grade),
            None => ColorGradeMode::Auto,
        }
    }
}

impl fmt::Display for ColorGradePreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ColorGradePreset {
    type Err = ColorGradeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "none" => Ok(Self::None),
            "daylight" => Ok(Self::Daylight),
            "dramatic" => Ok(Self::Dramatic),
            "vivid" => Ok(Self::Vivid),
            "auto" => Ok(Self::Auto),
            _ => Err(ColorGradeError::UnknownPreset(s.to_owned())),
        }
    }
}

/// Single-pass linear-light color grading mode.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ColorGradeMode {
    /// Fixed parametric linear-light grade (`ColorGrade::IDENTITY` = zero-cost bypass).
    Static(ColorGrade),
    /// Live scene lighting auto-classification with smooth temporal grade adaptation.
    Auto,
}

impl Default for ColorGradeMode {
    fn default() -> Self {
        Self::Static(ColorGrade::IDENTITY)
    }
}

impl From<ColorGrade> for ColorGradeMode {
    fn from(grade: ColorGrade) -> Self {
        Self::Static(grade)
    }
}

impl From<ColorGradePreset> for ColorGradeMode {
    fn from(preset: ColorGradePreset) -> Self {
        preset.mode()
    }
}

impl ColorGradeMode {
    /// Validate any embedded static [`ColorGrade`] parameters.
    pub fn validated(self) -> Result<Self, ColorGradeError> {
        match self {
            Self::Static(grade) => grade.validated().map(Self::Static),
            Self::Auto => Ok(Self::Auto),
        }
    }

    /// Returns `true` when grading is guaranteed to be an exact identity bypass.
    #[inline]
    pub const fn is_identity(self) -> bool {
        matches!(self, Self::Static(g) if g.is_identity())
    }
}

/// Parametric linear-light color grading controls packed into two GPU `vec4<f32>` uniforms.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorGrade {
    /// Exposure shift in stops (`[-2.0, 2.0]`, default `0.0`).
    pub exposure_ev: f32,
    /// Midtone log-S-curve contrast (`[-0.5, 0.5]`, default `0.0`).
    pub contrast: f32,
    /// Highlight recovery/boost (`[-1.0, 1.0]`, negative recovers highlights, default `0.0`).
    pub highlights: f32,
    /// Shadow lift/crush (`[-1.0, 1.0]`, positive lifts shadows, default `0.0`).
    pub shadows: f32,
    /// Uniform linear-light saturation adjustment (`[-1.0, 1.0]`, default `0.0`).
    pub saturation: f32,
    /// Adaptive chroma vibrance (`[-1.0, 1.0]`, boosts muted tones while protecting saturated ones, default `0.0`).
    pub vibrance: f32,
    /// Warm/cool white-balance shift (`[-1.0, 1.0]`, positive = warmer, default `0.0`).
    pub temperature: f32,
    /// Green/magenta white-balance shift (`[-1.0, 1.0]`, positive = magenta, default `0.0`).
    pub tint: f32,
}

impl Default for ColorGrade {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl ColorGrade {
    /// Identity grade: all parameters zero, compiled out on GPU and bypassed on CPU.
    pub const IDENTITY: Self = Self {
        exposure_ev: 0.0,
        contrast: 0.0,
        highlights: 0.0,
        shadows: 0.0,
        saturation: 0.0,
        vibrance: 0.0,
        temperature: 0.0,
        tint: 0.0,
    };

    /// Returns `true` when all parameters are zero (exact no-op bypass).
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.exposure_ev == 0.0
            && self.contrast == 0.0
            && self.highlights == 0.0
            && self.shadows == 0.0
            && self.saturation == 0.0
            && self.vibrance == 0.0
            && self.temperature == 0.0
            && self.tint == 0.0
    }

    /// Validate that all parameters are finite and within their documented bounds.
    pub fn validated(self) -> Result<Self, ColorGradeError> {
        let check = |field: &'static str, value: f32, min: f32, max: f32| {
            if !value.is_finite() {
                return Err(ColorGradeError::NonFinite { field, value });
            }
            if !(min..=max).contains(&value) {
                return Err(ColorGradeError::OutOfRange {
                    field,
                    value,
                    min,
                    max,
                });
            }
            Ok(())
        };
        check("exposure_ev", self.exposure_ev, -2.0, 2.0)?;
        check("contrast", self.contrast, -0.5, 0.5)?;
        check("highlights", self.highlights, -1.0, 1.0)?;
        check("shadows", self.shadows, -1.0, 1.0)?;
        check("saturation", self.saturation, -1.0, 1.0)?;
        check("vibrance", self.vibrance, -1.0, 1.0)?;
        check("temperature", self.temperature, -1.0, 1.0)?;
        check("tint", self.tint, -1.0, 1.0)?;
        Ok(self)
    }

    /// Prepare per-frame linear-light grading gains and pre-scaled tone/chroma controls
    /// for the active source colourimetry and output mode.
    #[inline]
    pub(crate) fn prepare(self, color: YuvColor, mode: OutputColorMode) -> PreparedColorGrade {
        PreparedColorGrade::new(self, color, mode)
    }
}

const BT709_LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];
const BT2020_LUMA: [f64; 3] = [0.2627, 0.6780, 0.0593];

/// Resolve the linear-light luma weights used inside `apply_color_grade_linear`.
///
/// BT.2020 passthrough (including SDR wide gamut) grades in BT.2020; tone-mapped
/// HDR-to-SDR outputs convert to BT.709 before grading.
#[inline]
pub(crate) const fn grading_luma_weights(color: YuvColor, mode: OutputColorMode) -> [f64; 3] {
    let tone_map_sdr = matches!(mode, OutputColorMode::ToneMapSdr(_)) && color.is_hdr();
    if matches!(color.primaries, ColorPrimaries::Bt2020) && !tone_map_sdr {
        BT2020_LUMA
    } else {
        BT709_LUMA
    }
}

/// Precomputed per-frame linear-light color grading coefficients in `f64`.
///
/// Hoists exposure and luminance-normalized white-balance gains plus tone/chroma
/// scale factors out of the per-pixel loop on both CPU and GPU while preserving
/// the exact [`ColorGrade::is_identity`] bypass decision.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedColorGrade {
    pub(crate) is_identity: bool,
    pub(crate) gain: [f64; 3],
    pub(crate) contrast: f64,
    pub(crate) highlights: f64,
    pub(crate) shadows_scaled: f64,
    pub(crate) sat_base: f64,
    pub(crate) vibrance: f64,
}

impl PreparedColorGrade {
    /// Precompute grading gains and scaled controls for `(color, mode)`.
    #[inline]
    pub(crate) fn new(grade: ColorGrade, color: YuvColor, mode: OutputColorMode) -> Self {
        if grade.is_identity() {
            return Self {
                is_identity: true,
                gain: [1.0; 3],
                contrast: 0.0,
                highlights: 0.0,
                shadows_scaled: 0.0,
                sat_base: 1.0,
                vibrance: 0.0,
            };
        }
        let exp_gain = f64::from(grade.exposure_ev).exp2();
        let temp = f64::from(grade.temperature);
        let tint = f64::from(grade.tint);
        let gain = if temp != 0.0 || tint != 0.0 {
            let luma_w = grading_luma_weights(color, mode);
            let wb = [
                (0.25 * temp + 0.08 * tint).exp2(),
                (-0.18 * tint).exp2(),
                (-0.25 * temp + 0.08 * tint).exp2(),
            ];
            let wb_luma = (wb[0] * luma_w[0] + wb[1] * luma_w[1] + wb[2] * luma_w[2]).max(1e-7);
            [
                exp_gain * (wb[0] / wb_luma),
                exp_gain * (wb[1] / wb_luma),
                exp_gain * (wb[2] / wb_luma),
            ]
        } else {
            [exp_gain; 3]
        };
        Self {
            is_identity: false,
            gain,
            contrast: f64::from(grade.contrast),
            highlights: f64::from(grade.highlights),
            shadows_scaled: f64::from(grade.shadows) * 1.2,
            sat_base: 1.0 + f64::from(grade.saturation),
            vibrance: f64::from(grade.vibrance),
        }
    }

    /// Returns `true` when the original [`ColorGrade`] was exact identity.
    #[inline]
    pub(crate) const fn is_identity(self) -> bool {
        self.is_identity
    }

    /// Pack into two `vec4<f32>` uniform vectors:
    /// `(grade_gain_contrast, grade_tone_chroma)`.
    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) fn gpu_params(self) -> ([f32; 4], [f32; 4]) {
        (
            [
                self.gain[0] as f32,
                self.gain[1] as f32,
                self.gain[2] as f32,
                self.contrast as f32,
            ],
            [
                self.highlights as f32,
                self.shadows_scaled as f32,
                self.sat_base as f32,
                self.vibrance as f32,
            ],
        )
    }
}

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

/// Pack source YCbCr decode flags and optional HDR-to-SDR tone-mapping / grading metadata into `flags.w`.
///
/// Bit layout (SYNC_WITH `shaders/video_sampling.wgsl`):
/// - bit 0: `full_range`
/// - bits 1..=2: `YuvMatrix` (`0=Bt709`, `1=Bt2020Ncl`, `2=Bt601`)
/// - bit 3: `YuvSampleFormat::P010`
/// - bits 4..=5: `ColorTransfer` (`0=Sdr`, `1=Pq`, `2=Hlg`, set when tone-mapping or grading HDR/wide-gamut)
/// - bit 6: `ColorPrimaries::Bt2020` (set when tone-mapping or grading HDR/wide-gamut)
/// - bits 7..=8: tone-map operator (`0=Passthrough`, `1=Bt2390`, `2=ReinhardExtended`)
#[cfg(feature = "gpu")]
pub(crate) fn yuv_flags(color: YuvColor, mode: OutputColorMode, graded: bool) -> u32 {
    let base = u32::from(color.full_range)
        | ((color.matrix as u32) << 1)
        | (u32::from(color.samples == YuvSampleFormat::P010) << 3);
    let color_meta = ((color.transfer as u32) << 4)
        | (u32::from(color.primaries == ColorPrimaries::Bt2020) << 6);
    match mode {
        OutputColorMode::ToneMapSdr(op) if color.is_hdr() => {
            let op_code = match op {
                ToneMapOperator::Bt2390 => 1u32,
                ToneMapOperator::ReinhardExtended => 2u32,
            };
            base | color_meta | (op_code << 7)
        }
        _ if graded && color.is_hdr() => base | color_meta,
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

pub(crate) const HDR_PEAK_NITS: f64 = 1000.0;
pub(crate) const SDR_WHITE_NITS: f64 = 203.0;
// Precomputed HLG scene-linear value at ITU-R BT.2408 SDR diffuse white (E = 0.75):
//   HLG_SDR_WHITE = hlg_inv_oetf(0.75)
pub(crate) const HLG_SDR_WHITE: f64 = 0.264_962_559_786_400_15;
pub(crate) const PQ_PEAK_LIN: f64 = 10_000.0 / SDR_WHITE_NITS;
pub(crate) const HLG_PEAK_LIN: f64 = 1.0 / HLG_SDR_WHITE;
// Precomputed ITU-R BT.2390 constants for HDR_PEAK_NITS = 1000.0, SDR_WHITE_NITS = 203.0:
//   E_MAX   = pq_oetf(1000.0 / 10_000.0)
//   MAX_LUM = pq_oetf(203.0 / 10_000.0) / E_MAX
//   KS      = 1.5 * MAX_LUM - 0.5
pub(crate) const BT2390_E_MAX: f64 = 0.751_827_096_247_041;
pub(crate) const BT2390_MAX_LUM: f64 = 0.772_370_248_346_042_2;
pub(crate) const BT2390_KS: f64 = 0.658_555_372_519_063_4;

#[inline]
pub(crate) fn pq_eotf(e: f64) -> f64 {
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

#[cfg(test)]
pub(crate) const SDR_WHITE_NITS_F64: f64 = SDR_WHITE_NITS;
#[cfg(test)]
pub(crate) const HLG_SDR_WHITE_F64: f64 = HLG_SDR_WHITE;

#[inline]
pub(crate) fn pq_oetf(l: f64) -> f64 {
    if l <= 0.0 {
        return 0.0;
    }
    let lp = l.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * lp) / (1.0 + PQ_C3 * lp)).powf(PQ_M2)
}

#[inline]
pub(crate) fn hlg_inv_oetf(e: f64) -> f64 {
    if e <= 0.0 {
        0.0
    } else if e <= 0.5 {
        (e * e) / 3.0
    } else {
        (((e - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
    }
}

#[inline]
pub(crate) fn hlg_oetf(l: f64) -> f64 {
    if l <= 0.0 {
        0.0
    } else if l <= 1.0 / 12.0 {
        (3.0 * l).sqrt()
    } else {
        (HLG_A * (12.0 * l - HLG_B).max(1e-12).ln() + HLG_C).clamp(0.0, 1.0)
    }
}

#[inline]
pub(crate) fn bt709_eotf(e: f64) -> f64 {
    if e <= 0.0 {
        0.0
    } else if e < BT709_BETA_LIN {
        e / 4.5
    } else {
        ((e + (BT709_ALPHA - 1.0)) / BT709_ALPHA).powf(1.0 / 0.45)
    }
}

#[inline]
pub(crate) fn bt709_oetf(l: f64) -> f64 {
    if l <= 0.0 {
        0.0
    } else if l < BT709_BETA {
        4.5 * l
    } else {
        (BT709_ALPHA * l.powf(0.45) - (BT709_ALPHA - 1.0)).clamp(0.0, 1.0)
    }
}

/// Reference zero-black ITU-R BT.1886 EOTF for display-referred SDR luminance.
#[inline]
pub(crate) fn bt1886_eotf(e: f64) -> f64 {
    if e <= 0.0 {
        0.0
    } else {
        e.clamp(0.0, 1.0).powf(2.4)
    }
}

/// Reference zero-black inverse ITU-R BT.1886 EOTF for display-referred SDR encoding.
#[inline]
pub(crate) fn bt1886_inv_eotf(l: f64) -> f64 {
    if l <= 0.0 {
        0.0
    } else {
        l.clamp(0.0, 1.0).powf(1.0 / 2.4).clamp(0.0, 1.0)
    }
}

/// Smooth quadratic highlight desaturation knee for linear channels exceeding SDR white (`1.0`).
///
/// C1-continuous with zero derivative at `peak == 1.0` (SYNC_WITH `shaders/video_sampling.wgsl`).
const HIGHLIGHT_DESAT_KNEE: f64 = 12.0;

/// Common-space BT.709 gamut and highlight mapping from source-primary SDR-white-normalized
/// linear light into BT.709 `[0, 1]^3` (SYNC_WITH `shaders/video_sampling.wgsl`).
///
/// 1. In-gamut pixels (`0 <= rgb709 <= 1`) pass through unchanged.
/// 2. Negative BT.709 excursions (`min < 0`, wide-gamut BT.2020 colors only) project
///    linearly toward the non-negative BT.2020 source vector so warm reds keep `B == 0`
///    instead of shifting toward magenta.
/// 3. Linear channels exceeding `1.0` roll smoothly toward white via `d^2 / (d^2 + K)`,
///    avoiding both hard peak-normalization clipping and steep gamut-corner jumps.
#[inline]
fn map_to_bt709_sdr(rgb_src: [f64; 3], is_bt2020: bool) -> [f64; 3] {
    let rgb709 = if is_bt2020 {
        let [r, g, b] = rgb_src;
        [
            1.6604910 * r - 0.5876411 * g - 0.0728499 * b,
            -0.1245505 * r + 1.1328999 * g - 0.0083494 * b,
            -0.0181508 * r - 0.1005789 * g + 1.1187297 * b,
        ]
    } else {
        rgb_src
    };

    let rgb_pos = if rgb709[0].min(rgb709[1]).min(rgb709[2]) < 0.0 {
        let anchor = rgb_src.map(|c| c.max(0.0));
        let mut alpha = 0.0f64;
        for i in 0..3 {
            let d = anchor[i] - rgb709[i];
            if rgb709[i] < 0.0 && d > 1e-7 {
                alpha = alpha.max(-rgb709[i] / d);
            }
        }
        let alpha = alpha.clamp(0.0, 1.0);
        [
            (rgb709[0] + alpha * (anchor[0] - rgb709[0])).max(0.0),
            (rgb709[1] + alpha * (anchor[1] - rgb709[1])).max(0.0),
            (rgb709[2] + alpha * (anchor[2] - rgb709[2])).max(0.0),
        ]
    } else {
        rgb709
    };

    let peak = rgb_pos[0].max(rgb_pos[1]).max(rgb_pos[2]);
    if peak <= 1.0 {
        return rgb_pos.map(|c| c.clamp(0.0, 1.0));
    }
    let d = peak - 1.0;
    let d2 = d * d;
    let g_desat = d2 / (d2 + HIGHLIGHT_DESAT_KNEE);
    rgb_pos.map(|c| {
        let norm = c / peak;
        (norm + g_desat * (1.0 - norm)).clamp(0.0, 1.0)
    })
}

/// `f32` fast-path mirror of [`map_to_bt709_sdr`] for `stitch::cpu::fast_color`.
#[inline(always)]
pub(crate) fn map_to_bt709_sdr_f32(rgb_src: [f32; 3], is_bt2020: bool) -> [f32; 3] {
    let rgb709 = if is_bt2020 {
        let [r, g, b] = rgb_src;
        [
            1.660_491 * r - 0.587_641_1 * g - 0.072_849_9 * b,
            -0.124_550_5 * r + 1.132_899_9 * g - 0.008_349_4 * b,
            -0.018_150_8 * r - 0.100_578_9 * g + 1.118_729_7 * b,
        ]
    } else {
        rgb_src
    };

    let rgb_pos = if rgb709[0].min(rgb709[1]).min(rgb709[2]) < 0.0 {
        let anchor = [
            rgb_src[0].max(0.0),
            rgb_src[1].max(0.0),
            rgb_src[2].max(0.0),
        ];
        let mut alpha = 0.0f32;
        for i in 0..3 {
            let d = anchor[i] - rgb709[i];
            if rgb709[i] < 0.0 && d > 1e-7 {
                alpha = alpha.max(-rgb709[i] / d);
            }
        }
        let alpha = alpha.clamp(0.0, 1.0);
        [
            (rgb709[0] + alpha * (anchor[0] - rgb709[0])).max(0.0),
            (rgb709[1] + alpha * (anchor[1] - rgb709[1])).max(0.0),
            (rgb709[2] + alpha * (anchor[2] - rgb709[2])).max(0.0),
        ]
    } else {
        rgb709
    };

    let peak = rgb_pos[0].max(rgb_pos[1]).max(rgb_pos[2]);
    if peak <= 1.0 {
        return [
            rgb_pos[0].clamp(0.0, 1.0),
            rgb_pos[1].clamp(0.0, 1.0),
            rgb_pos[2].clamp(0.0, 1.0),
        ];
    }
    let d = peak - 1.0;
    let d2 = d * d;
    let g_desat = d2 / (d2 + HIGHLIGHT_DESAT_KNEE as f32);
    let inv_peak = 1.0 / peak;
    [
        (rgb_pos[0] * inv_peak + g_desat * (1.0 - rgb_pos[0] * inv_peak)).clamp(0.0, 1.0),
        (rgb_pos[1] * inv_peak + g_desat * (1.0 - rgb_pos[1] * inv_peak)).clamp(0.0, 1.0),
        (rgb_pos[2] * inv_peak + g_desat * (1.0 - rgb_pos[2] * inv_peak)).clamp(0.0, 1.0),
    ]
}

static BT1886_INV_EOTF_LUT: OnceLock<[f32; BT709_LUT_LEN]> = OnceLock::new();

/// Static quartic-knot (`u = l^(1/4)`) inverse BT.1886 table: `l^(1/2.4) = u^(5/3)` is C¹ smooth
/// across `[0, 1]` with max interpolation error `< 2e-7` and zero per-frame heap allocation.
#[inline]
pub(crate) fn bt1886_inv_eotf_lut() -> &'static [f32; BT709_LUT_LEN] {
    BT1886_INV_EOTF_LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            if i == BT709_LUT_SEGMENTS {
                1.0
            } else {
                let u = i as f64 / BT709_LUT_SEGMENTS as f64;
                let u2 = u * u;
                bt1886_inv_eotf(u2 * u2) as f32
            }
        })
    })
}

#[inline(always)]
pub(crate) fn bt1886_inv_eotf_with_lut_f32(lut: &[f32; BT709_LUT_LEN], l: f32) -> f32 {
    if l <= 0.0 || !l.is_finite() {
        0.0
    } else if l >= 1.0 {
        1.0
    } else {
        let pos = l.sqrt().sqrt() * (BT709_LUT_SEGMENTS as f32);
        let idx = pos as usize;
        if idx >= BT709_LUT_SEGMENTS {
            lut[BT709_LUT_SEGMENTS]
        } else {
            let frac = pos - idx as f32;
            let y0 = lut[idx];
            y0 + (lut[idx + 1] - y0) * frac
        }
    }
}

const BT709_LUT_SEGMENTS: usize = 1024;
pub(crate) const BT709_LUT_LEN: usize = BT709_LUT_SEGMENTS + 1;
const BT709_EOTF_LUT_SCALE: f64 = BT709_LUT_SEGMENTS as f64 / (1.0 - BT709_BETA_LIN);
const BT709_OETF_LUT_SCALE: f64 = BT709_LUT_SEGMENTS as f64 / (1.0 - BT709_BETA);

static BT709_EOTF_LUT: OnceLock<[f32; BT709_LUT_LEN]> = OnceLock::new();
static BT709_OETF_LUT: OnceLock<[f32; BT709_LUT_LEN]> = OnceLock::new();

#[inline]
pub(crate) fn bt709_eotf_lut() -> &'static [f32; BT709_LUT_LEN] {
    BT709_EOTF_LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            if i == BT709_LUT_SEGMENTS {
                1.0
            } else {
                let e = BT709_BETA_LIN
                    + (i as f64 / BT709_LUT_SEGMENTS as f64) * (1.0 - BT709_BETA_LIN);
                bt709_eotf(e) as f32
            }
        })
    })
}

#[inline]
pub(crate) fn bt709_oetf_lut() -> &'static [f32; BT709_LUT_LEN] {
    BT709_OETF_LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            if i == BT709_LUT_SEGMENTS {
                1.0
            } else {
                let l = BT709_BETA + (i as f64 / BT709_LUT_SEGMENTS as f64) * (1.0 - BT709_BETA);
                bt709_oetf(l) as f32
            }
        })
    })
}

#[inline(always)]
pub(crate) fn bt709_eotf_with_lut_f32(lut: &[f32; BT709_LUT_LEN], e: f32) -> f32 {
    const BETA_LIN_F32: f32 = BT709_BETA_LIN as f32;
    const SCALE_F32: f32 = BT709_EOTF_LUT_SCALE as f32;
    if e <= 0.0 || !e.is_finite() {
        0.0
    } else if e < BETA_LIN_F32 {
        e * (1.0 / 4.5)
    } else if e >= 1.0 {
        1.0
    } else {
        let pos = (e - BETA_LIN_F32) * SCALE_F32;
        let idx = pos as usize;
        if idx >= BT709_LUT_SEGMENTS {
            lut[BT709_LUT_SEGMENTS]
        } else {
            let frac = pos - idx as f32;
            let y0 = lut[idx];
            y0 + (lut[idx + 1] - y0) * frac
        }
    }
}

#[inline(always)]
pub(crate) fn bt709_oetf_with_lut_f32(lut: &[f32; BT709_LUT_LEN], l: f32) -> f32 {
    const BETA_F32: f32 = BT709_BETA as f32;
    const SCALE_F32: f32 = BT709_OETF_LUT_SCALE as f32;
    if l <= 0.0 || !l.is_finite() {
        0.0
    } else if l < BETA_F32 {
        4.5 * l
    } else if l >= 1.0 {
        1.0
    } else {
        let pos = (l - BETA_F32) * SCALE_F32;
        let idx = pos as usize;
        if idx >= BT709_LUT_SEGMENTS {
            lut[BT709_LUT_SEGMENTS]
        } else {
            let frac = pos - idx as f32;
            let y0 = lut[idx];
            y0 + (lut[idx + 1] - y0) * frac
        }
    }
}

#[inline]
fn bt709_eotf_with_lut(lut: &[f32; BT709_LUT_LEN], e: f64) -> f64 {
    if e <= 0.0 {
        0.0
    } else if e < BT709_BETA_LIN {
        e / 4.5
    } else if e >= 1.0 {
        1.0
    } else {
        let pos = (e - BT709_BETA_LIN) * BT709_EOTF_LUT_SCALE;
        let idx = pos as usize;
        if idx >= BT709_LUT_SEGMENTS {
            f64::from(lut[BT709_LUT_SEGMENTS])
        } else {
            let frac = pos - idx as f64;
            let y0 = f64::from(lut[idx]);
            let y1 = f64::from(lut[idx + 1]);
            y0 + (y1 - y0) * frac
        }
    }
}

#[inline]
fn bt709_oetf_with_lut(lut: &[f32; BT709_LUT_LEN], l: f64) -> f64 {
    if l <= 0.0 {
        0.0
    } else if l < BT709_BETA {
        4.5 * l
    } else if l >= 1.0 {
        1.0
    } else {
        let pos = (l - BT709_BETA) * BT709_OETF_LUT_SCALE;
        let idx = pos as usize;
        if idx >= BT709_LUT_SEGMENTS {
            f64::from(lut[BT709_LUT_SEGMENTS])
        } else {
            let frac = pos - idx as f64;
            let y0 = f64::from(lut[idx]);
            let y1 = f64::from(lut[idx + 1]);
            y0 + (y1 - y0) * frac
        }
    }
}

/// Soft luminance-preserving gamut clip into `[0, peak_lin]`.
#[inline]
fn soft_gamut_clip(mut rgb: [f64; 3], luma_w: [f64; 3], peak_lin: f64) -> [f64; 3] {
    let y = (rgb[0] * luma_w[0] + rgb[1] * luma_w[1] + rgb[2] * luma_w[2]).clamp(0.0, peak_lin);
    let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
    if min_c < 0.0 {
        let t = y / (y - min_c).max(1e-7);
        rgb = rgb.map(|c| y + (c - y) * t);
    }
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    if max_c > peak_lin {
        let t = (peak_lin - y) / (max_c - y).max(1e-7);
        rgb = rgb.map(|c| y + (c - y) * t);
    }
    rgb.map(|c| c.clamp(0.0, peak_lin))
}

/// Apply parametric linear-light color grading in normalized linear RGB where `1.0` = SDR white.
///
/// Mirrors `apply_color_grade_linear` in `shaders/video_sampling.wgsl`.
#[inline]
fn apply_color_grade_linear(
    mut rgb: [f64; 3],
    grade: PreparedColorGrade,
    luma_w: [f64; 3],
    peak_lin: f64,
) -> [f64; 3] {
    // 1. Precomputed exposure and luminance-normalized von Kries white-balance diagonal gains.
    rgb = [
        rgb[0] * grade.gain[0],
        rgb[1] * grade.gain[1],
        rgb[2] * grade.gain[2],
    ];

    // 2. Shadows, highlights, and pivoted log-S-curve contrast (strictly monotonic for all valid params).
    let y = (rgb[0] * luma_w[0] + rgb[1] * luma_w[1] + rgb[2] * luma_w[2]).max(0.0);
    let mut y_c = y;
    if y > 1e-9 {
        let us = y / 0.18;
        let w_s = 1.0 / (1.0 + us * us);
        let uh = y / 0.65;
        let uh2 = uh * uh;
        let w_h = uh2 / (1.0 + uh2);
        let sh_stops = grade.shadows_scaled * w_s + grade.highlights * w_h;
        let t = us.log2() + sh_stops;
        let s = t / (1.0 + 0.25 * t * t).sqrt();
        let total_gain = (sh_stops + grade.contrast * s).exp2();
        rgb = rgb.map(|c| c * total_gain);
        y_c = y * total_gain;
    }

    // 3. Saturation and adaptive chroma vibrance.
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
    let sat_est = (max_c - min_c) / max_c.max(1e-6);
    let chroma_scale = (grade.sat_base + grade.vibrance * (1.0 - sat_est)).max(0.0);
    rgb = rgb.map(|c| y_c + (c - y_c) * chroma_scale);

    // 4. Soft luminance-preserving gamut clip into [0, peak_lin].
    soft_gamut_clip(rgb, luma_w, peak_lin)
}

/// Convert nonlinear R'G'B' in `[0, 1]` to SDR-white-normalized BT.709 linear RGB
/// (`1.0` = SDR diffuse white), returning `(rgb_linear, max_nonlinear)`.
///
/// Mirrors `shaders/scene_lighting_gather.wgsl` so CPU and GPU adaptive lighting
/// analysis stay identical across SDR, PQ, HLG, BT.709, and BT.2020 sources.
#[inline]
pub(crate) fn nonlinear_rgb_to_scene_linear(rgb: [f64; 3], color: YuvColor) -> ([f32; 3], f32) {
    let c = rgb.map(|v| v.clamp(0.0, 1.0));
    let max_nl = c[0].max(c[1]).max(c[2]) as f32;
    let mut lin = match color.transfer {
        ColorTransfer::Sdr => c.map(bt709_eotf),
        ColorTransfer::Pq => c.map(|v| pq_eotf(v) * PQ_PEAK_LIN),
        ColorTransfer::Hlg => c.map(|v| hlg_inv_oetf(v) * HLG_PEAK_LIN),
    };
    if color.primaries == ColorPrimaries::Bt2020 {
        let [r, g, b] = lin;
        let y = (0.2627 * r + 0.6780 * g + 0.0593 * b).max(0.0);
        let mut rgb709 = [
            1.6604910 * r - 0.5876411 * g - 0.0728499 * b,
            -0.1245505 * r + 1.1328999 * g - 0.0083494 * b,
            -0.0181508 * r - 0.1005789 * g + 1.1187297 * b,
        ];
        let min_c = rgb709[0].min(rgb709[1]).min(rgb709[2]);
        if min_c < 0.0 {
            let t = y / (y - min_c).max(1e-7);
            rgb709 = rgb709.map(|v| (y + (v - y) * t).max(0.0));
        }
        lin = rgb709;
    }
    ([lin[0] as f32, lin[1] as f32, lin[2] as f32], max_nl)
}

/// Apply optional HDR-to-SDR tone-mapping, BT.2020-to-BT.709 gamut compression,
/// and linear-light color grading to nonlinear R'G'B' in `[0, 1]`.
///
/// Mirrors `apply_output_color` in `shaders/video_sampling.wgsl`. Returns `rgb`
/// unchanged for [`OutputColorMode::Passthrough`] (or SDR inputs) with [`ColorGrade::IDENTITY`].
/// Callers must pass a [`PreparedColorGrade`] built from a validated [`ColorGrade`] for `(color, mode)`.
#[inline]
pub(crate) fn apply_output_color_prepared(
    rgb: [f64; 3],
    color: YuvColor,
    mode: OutputColorMode,
    grade: PreparedColorGrade,
) -> [f64; 3] {
    let tone_map = match mode {
        OutputColorMode::ToneMapSdr(op) if color.is_hdr() => Some(op),
        _ => None,
    };
    let graded = !grade.is_identity();
    if tone_map.is_none() && !graded {
        return rgb;
    }

    let luma_w = if color.primaries == ColorPrimaries::Bt2020 {
        BT2020_LUMA
    } else {
        BT709_LUMA
    };

    let Some(op) = tone_map else {
        let c = rgb.map(|v| v.clamp(0.0, 1.0));
        return match color.transfer {
            ColorTransfer::Sdr => {
                let eotf = bt709_eotf_lut();
                let oetf = bt709_oetf_lut();
                let lin = c.map(|v| bt709_eotf_with_lut(eotf, v));
                let out = apply_color_grade_linear(lin, grade, luma_w, 1.0);
                out.map(|v| bt709_oetf_with_lut(oetf, v.clamp(0.0, 1.0)))
            }
            ColorTransfer::Pq => {
                let lin = c.map(|v| pq_eotf(v) * PQ_PEAK_LIN);
                let out = apply_color_grade_linear(lin, grade, luma_w, PQ_PEAK_LIN);
                out.map(|v| pq_oetf((v / PQ_PEAK_LIN).clamp(0.0, 1.0)))
            }
            ColorTransfer::Hlg => {
                let lin = c.map(|v| hlg_inv_oetf(v) * HLG_PEAK_LIN);
                let out = apply_color_grade_linear(lin, grade, luma_w, HLG_PEAK_LIN);
                out.map(|v| hlg_oetf((v * HLG_SDR_WHITE).clamp(0.0, 1.0)))
            }
        };
    };

    // 1. Inverse EOTF + luminance-based tone-mapping into source-primary SDR linear light.
    let c = rgb.map(|v| v.clamp(0.0, 1.0));
    let rgb_src_sdr = if color.transfer == ColorTransfer::Sdr {
        c.map(bt1886_eotf)
    } else {
        let rgb_nits = match color.transfer {
            ColorTransfer::Pq => c.map(|v| pq_eotf(v) * 10_000.0),
            ColorTransfer::Hlg => {
                let scene = c.map(hlg_inv_oetf);
                let ys = scene[0] * luma_w[0] + scene[1] * luma_w[1] + scene[2] * luma_w[2];
                let gain = if ys > 0.0 { ys.powf(0.2) } else { 0.0 };
                scene.map(|v| v * (HDR_PEAK_NITS * gain))
            }
            ColorTransfer::Sdr => unreachable!(),
        };
        let y_in = rgb_nits[0] * luma_w[0] + rgb_nits[1] * luma_w[1] + rgb_nits[2] * luma_w[2];
        if y_in <= 0.0 {
            [0.0; 3]
        } else {
            let scale = match op {
                ToneMapOperator::Bt2390 => {
                    let e1 = (pq_oetf((y_in / 10_000.0).min(1.0)) / BT2390_E_MAX).clamp(0.0, 1.0);
                    if e1 < BT2390_KS {
                        1.0 / SDR_WHITE_NITS
                    } else {
                        let t = ((e1 - BT2390_KS) / (1.0 - BT2390_KS)).clamp(0.0, 1.0);
                        let t2 = t * t;
                        let t3 = t2 * t;
                        let e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * BT2390_KS
                            + (t3 - 2.0 * t2 + t) * (1.0 - BT2390_KS)
                            + (-2.0 * t3 + 3.0 * t2) * BT2390_MAX_LUM;
                        let y_out_nits = pq_eotf(e2 * BT2390_E_MAX) * 10_000.0;
                        (y_out_nits / y_in) / SDR_WHITE_NITS
                    }
                }
                ToneMapOperator::ReinhardExtended => {
                    let l_in = y_in / SDR_WHITE_NITS;
                    let l_white = HDR_PEAK_NITS / SDR_WHITE_NITS;
                    let l_out =
                        (l_in * (1.0 + l_in / (l_white * l_white)) / (1.0 + l_in)).clamp(0.0, 1.0);
                    l_out / y_in
                }
            };
            rgb_nits.map(|v| v * scale)
        }
    };

    // 2. Common-space BT.709 gamut & smooth C1 highlight mapping into [0, 1]^3.
    let is_bt2020 = color.primaries == ColorPrimaries::Bt2020;
    let mut rgb_sdr = map_to_bt709_sdr(rgb_src_sdr, is_bt2020);

    // 3b. Optional single-pass linear color grade in SDR BT.709 light (no duplicate EOTF/OETF).
    if graded {
        rgb_sdr = apply_color_grade_linear(rgb_sdr, grade, BT709_LUMA, 1.0);
    }

    // 4. Inverse BT.1886 (gamma 1/2.4) into nonlinear display-referred SDR R'G'B'.
    rgb_sdr.map(bt1886_inv_eotf)
}

#[cfg(test)]
#[inline]
pub(crate) fn apply_output_color(
    rgb: [f64; 3],
    color: YuvColor,
    mode: OutputColorMode,
    grade: ColorGrade,
) -> [f64; 3] {
    apply_output_color_prepared(rgb, color, mode, grade.prepare(color, mode))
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

/// Precomputed YCbCr-to-RGB converter for a fixed [`YuvColor`] matrix and range.
#[derive(Clone, Copy, Debug)]
pub struct YuvToRgb {
    black: f64,
    neutral: f64,
    y_scale: f64,
    c_scale: f64,
    matrix: [f64; 4],
}

impl YuvToRgb {
    /// Precompute range scaling and matrix coefficients for `color`.
    pub fn new(color: YuvColor) -> Self {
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

    /// Convert normalized YCbCr samples in `[0, 1]` to clamped R'G'B' in `[0, 1]`.
    #[inline]
    pub fn convert(self, y: f64, cb: f64, cr: f64) -> [f64; 3] {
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

    /// Convert 8-bit YCbCr bytes to clamped float32 R'G'B' in `[0, 1]`.
    #[inline]
    pub fn convert_u8(self, y: u8, cb: u8, cr: u8) -> [f32; 3] {
        let [r, g, b] = self.convert(
            f64::from(y) / 255.0,
            f64::from(cb) / 255.0,
            f64::from(cr) / 255.0,
        );
        [r as f32, g as f32, b as f32]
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
                apply_output_color(
                    sample,
                    sdr,
                    OutputColorMode::ToneMapSdr(op),
                    ColorGrade::IDENTITY
                ),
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
                apply_output_color(
                    sample,
                    color,
                    OutputColorMode::Passthrough,
                    ColorGrade::IDENTITY
                ),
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
                assert_eq!(
                    apply_output_color([0.0; 3], color, mode, ColorGrade::IDENTITY),
                    [0.0; 3]
                );
                let mut prev = -1.0f64;
                for step in 0..=100 {
                    let v = f64::from(step) / 100.0;
                    let out = apply_output_color([v; 3], color, mode, ColorGrade::IDENTITY);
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
                    let out = apply_output_color(primary, color, mode, ColorGrade::IDENTITY);
                    assert!(
                        out.iter()
                            .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)),
                        "out-of-range primary {primary:?} -> {out:?}"
                    );
                }
            }
        }

        // BT.2390 leaves HLG 50% midtones (~50.7 nits, below KS) linear before inverse BT.1886 encoding.
        let hlg = hdr_cases[1];
        let mid = apply_output_color(
            [0.5; 3],
            hlg,
            OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
            ColorGrade::IDENTITY,
        );
        let expected_mid = bt1886_inv_eotf((1000.0 * (1.0f64 / 12.0).powf(1.2)) / SDR_WHITE_NITS);
        assert!(
            (mid[0] - expected_mid).abs() < 1e-5,
            "{mid:?} vs {expected_mid}"
        );

        // External ITU-R BT.1886 / zscale reference vectors below BT.2390 knee (KS ~ 88.2 nits).
        let pq = hdr_cases[0];
        for (rel_lin, expected_sdr) in [
            (0.00_f64, 0.0000_f64),
            (0.01_f64, 0.1468_f64),
            (0.05_f64, 0.2870_f64),
            (0.18_f64, 0.4894_f64),
        ] {
            let pq_code = pq_oetf((rel_lin * SDR_WHITE_NITS) / 10_000.0);
            let out = apply_output_color(
                [pq_code; 3],
                pq,
                OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
                ColorGrade::IDENTITY,
            );
            assert!(
                (out[0] - expected_sdr).abs() < 5e-4,
                "PQ rel_lin={rel_lin} -> {} (expected ~{expected_sdr})",
                out[0]
            );
        }

        // Wide-gamut BT.2020 SDR neutral ramp round-trips cleanly without gamma shift.
        let bt2020_sdr = hdr_cases[2];
        for v in [0.05_f64, 0.18, 0.5, 0.85] {
            let out = apply_output_color(
                [v; 3],
                bt2020_sdr,
                OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
                ColorGrade::IDENTITY,
            );
            assert!(
                (out[0] - v).abs() < 1e-6,
                "BT.2020 SDR neutral {v} shifted to {}",
                out[0]
            );
        }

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

    #[test]
    fn gamut_and_highlight_mapping_invariants_continuity_and_primary_equivalence() {
        let pq_bt2020 = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            samples: YuvSampleFormat::P010,
            transfer: ColorTransfer::Pq,
            primaries: ColorPrimaries::Bt2020,
            ..Default::default()
        };
        let pq_bt709 = YuvColor {
            matrix: YuvMatrix::Bt709,
            primaries: ColorPrimaries::Bt709,
            ..pq_bt2020
        };
        let hlg_bt2020 = YuvColor {
            transfer: ColorTransfer::Hlg,
            ..pq_bt2020
        };
        let sdr_bt2020 = YuvColor {
            transfer: ColorTransfer::Sdr,
            ..pq_bt2020
        };

        // 1. Saturated warm BT.2020 red-orange colors keep R > G > B (never flip B > G into magenta).
        for nits in [[80.0, 3.4, 0.0], [302.4, 13.3, 0.0], [600.0, 25.0, 0.0]] {
            let pq_in = nits.map(|n| pq_oetf(n / 10_000.0));
            for op in [ToneMapOperator::Bt2390, ToneMapOperator::ReinhardExtended] {
                let out = apply_output_color(
                    pq_in,
                    pq_bt2020,
                    OutputColorMode::ToneMapSdr(op),
                    ColorGrade::IDENTITY,
                );
                assert!(
                    out.iter()
                        .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)),
                    "non-finite/oob output for {nits:?} / {op:?}: {out:?}"
                );
                assert!(
                    out[0] > out[1] && out[1] > out[2],
                    "warm BT.2020 red {nits:?} / {op:?} shifted toward magenta (expected R > G > B): {out:?}"
                );
            }
        }
        let sdr_out = apply_output_color(
            [0.85, 0.25, 0.0],
            sdr_bt2020,
            OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
            ColorGrade::IDENTITY,
        );
        assert!(
            sdr_out[0] > sdr_out[1] && sdr_out[1] > sdr_out[2] && sdr_out[2] < 1e-4,
            "BT.2020 SDR warm red shifted toward magenta: {sdr_out:?}"
        );

        // 2. Fixed-chromaticity highlight ramp preserves gradation under both BT.2390 and Reinhard.
        let r300 = apply_output_color(
            [300.0, 30.0, 30.0].map(|n| pq_oetf(n / 10_000.0)),
            pq_bt709,
            OutputColorMode::ToneMapSdr(ToneMapOperator::ReinhardExtended),
            ColorGrade::IDENTITY,
        );
        let r1000 = apply_output_color(
            [1000.0, 100.0, 100.0].map(|n| pq_oetf(n / 10_000.0)),
            pq_bt709,
            OutputColorMode::ToneMapSdr(ToneMapOperator::ReinhardExtended),
            ColorGrade::IDENTITY,
        );
        assert!(
            r1000[1] > r300[1] + 0.05 && r1000[2] > r300[2] + 0.05,
            "Reinhard collapsed highlight detail: 300 nits={r300:?}, 1000 nits={r1000:?}"
        );

        // 3. Equivalent in-gamut colors encoded in BT.709 vs BT.2020 produce matching SDR output.
        let eq709 = apply_output_color(
            [1.0, 200.0, 1.0].map(|n| pq_oetf(n / 10_000.0)),
            pq_bt709,
            OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
            ColorGrade::IDENTITY,
        );
        let eq2020 = apply_output_color(
            [66.5273, 183.9885, 18.5147].map(|n| pq_oetf(n / 10_000.0)),
            pq_bt2020,
            OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
            ColorGrade::IDENTITY,
        );
        for ch in 0..3 {
            assert!(
                (eq709[ch] - eq2020[ch]).abs() < 1e-3,
                "primary-dependent drift on ch {ch}: BT.709={eq709:?}, BT.2020={eq2020:?}"
            );
        }

        // 4. Multi-chroma PQ and HLG luma ramps across limited-range 10-bit P010 stay continuous.
        let chroma_pairs = [(666, 541), (535, 467), (418, 446), (612, 396), (485, 426)];
        for color in [pq_bt2020, hlg_bt2020] {
            for op in [ToneMapOperator::Bt2390, ToneMapOperator::ReinhardExtended] {
                for &(cb_code, cr_code) in &chroma_pairs {
                    let cb = (f64::from(cb_code) - 512.0) / 896.0;
                    let cr = (f64::from(cr_code) - 512.0) / 896.0;
                    let mut prev: Option<[i32; 3]> = None;
                    for y_code in 64..=940 {
                        let y = (f64::from(y_code) - 64.0) / 876.0;
                        let rgb_in = [
                            (y + 1.4746 * cr).clamp(0.0, 1.0),
                            (y - 0.164_553_13 * cb - 0.571_353_13 * cr).clamp(0.0, 1.0),
                            (y + 1.8814 * cb).clamp(0.0, 1.0),
                        ];
                        let out = apply_output_color(
                            rgb_in,
                            color,
                            OutputColorMode::ToneMapSdr(op),
                            ColorGrade::IDENTITY,
                        );
                        let u8_rgb = out.map(|v| (v * 255.0).round() as i32);
                        if let Some(p) = prev {
                            let jump = (0..3).map(|i| (u8_rgb[i] - p[i]).abs()).max().unwrap_or(0);
                            assert!(
                                jump <= 12,
                                "discontinuous ramp jump of {jump} LSB for {:?}/{op:?} Cb={cb_code},Cr={cr_code} at Y={y_code}: {p:?} -> {u8_rgb:?}",
                                color.transfer
                            );
                        }
                        prev = Some(u8_rgb);
                    }
                }
            }
        }

        // 5. Extreme 10,000-nit primaries remain strictly bounded and finite.
        for extreme in [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ] {
            for op in [ToneMapOperator::Bt2390, ToneMapOperator::ReinhardExtended] {
                let out = apply_output_color(
                    extreme,
                    pq_bt2020,
                    OutputColorMode::ToneMapSdr(op),
                    ColorGrade::IDENTITY,
                );
                assert!(
                    out.iter()
                        .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)),
                    "extreme primary {extreme:?} / {op:?} out of bounds: {out:?}"
                );
            }
        }
    }

    #[test]
    fn color_grade_preset_roundtrip_and_validation() {
        assert_eq!(ColorGradePreset::all().len(), 5);
        assert_eq!(ColorGradePreset::default(), ColorGradePreset::None);
        assert_eq!(ColorGrade::default(), ColorGrade::IDENTITY);
        assert_eq!(
            ColorGradeMode::default(),
            ColorGradeMode::Static(ColorGrade::IDENTITY)
        );
        assert!(ColorGrade::IDENTITY.is_identity());
        assert!(ColorGradeMode::default().is_identity());
        assert!(!ColorGradeMode::Auto.is_identity());
        assert_eq!(
            ColorGradeMode::Auto.validated().unwrap(),
            ColorGradeMode::Auto
        );

        for &preset in ColorGradePreset::all() {
            let name = preset.as_str();
            assert_eq!(preset.to_string(), name);
            assert_eq!(name.parse::<ColorGradePreset>().unwrap(), preset);

            let json = serde_json::to_string(&preset).unwrap();
            assert_eq!(json, format!("\"{name}\""));
            assert_eq!(
                serde_json::from_str::<ColorGradePreset>(&json).unwrap(),
                preset
            );

            let mode = preset.mode();
            assert_eq!(ColorGradeMode::from(preset), mode);
            assert_eq!(mode.validated().unwrap(), mode);
            match preset.static_grade() {
                Some(grade) => {
                    assert_ne!(preset, ColorGradePreset::Auto);
                    assert_eq!(mode, ColorGradeMode::Static(grade));
                    assert_eq!(grade.validated().unwrap(), grade);
                    assert_eq!(grade.is_identity(), preset == ColorGradePreset::None);
                }
                None => {
                    assert_eq!(preset, ColorGradePreset::Auto);
                    assert_eq!(mode, ColorGradeMode::Auto);
                }
            }
        }

        for bad in [
            "",
            "sunny",
            "harsh-sun",
            "night",
            "indoor",
            "balanced",
            "Dramatic",
            "Auto",
            "off",
        ] {
            assert!(
                bad.parse::<ColorGradePreset>().is_err(),
                "expected invalid preset {bad:?} to be rejected"
            );
        }

        // Validation rejects NaN, +/-Inf, and out-of-range values on every field.
        type FieldCase = (&'static str, fn(&mut ColorGrade, f32), f32, f32);
        let cases: &[FieldCase] = &[
            ("exposure_ev", |g, v| g.exposure_ev = v, -2.01, 2.01),
            ("contrast", |g, v| g.contrast = v, -0.51, 0.51),
            ("highlights", |g, v| g.highlights = v, -1.01, 1.01),
            ("shadows", |g, v| g.shadows = v, -1.01, 1.01),
            ("saturation", |g, v| g.saturation = v, -1.01, 1.01),
            ("vibrance", |g, v| g.vibrance = v, -1.01, 1.01),
            ("temperature", |g, v| g.temperature = v, -1.01, 1.01),
            ("tint", |g, v| g.tint = v, -1.01, 1.01),
        ];
        for &(field, set, lo, hi) in cases {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut g = ColorGrade::IDENTITY;
                set(&mut g, bad);
                assert!(
                    matches!(g.validated(), Err(ColorGradeError::NonFinite { field: f, .. }) if f == field),
                    "expected NonFinite on {field} for {bad}"
                );
            }
            for bad in [lo, hi] {
                let mut g = ColorGrade::IDENTITY;
                set(&mut g, bad);
                assert!(
                    matches!(g.validated(), Err(ColorGradeError::OutOfRange { field: f, .. }) if f == field),
                    "expected OutOfRange on {field} for {bad}"
                );
            }
        }

        // HLG reference white constant and exact OETF/inv-OETF inverse roundtrip.
        assert!((HLG_SDR_WHITE - hlg_inv_oetf(0.75)).abs() < 1e-12);
        for step in 0..=100 {
            let e = f64::from(step) / 100.0;
            let rt = hlg_oetf(hlg_inv_oetf(e));
            assert!((rt - e).abs() < 1e-12, "HLG roundtrip drift at {e}: {rt}");
        }

        #[cfg(feature = "gpu")]
        {
            let sdr = YuvColor::default();
            assert_eq!(yuv_flags(sdr, OutputColorMode::Passthrough, false), 0);
            assert_eq!(yuv_flags(sdr, OutputColorMode::Passthrough, true), 0);

            let pq = YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                samples: YuvSampleFormat::P010,
                transfer: ColorTransfer::Pq,
                primaries: ColorPrimaries::Bt2020,
                ..Default::default()
            };
            let ungraded = yuv_flags(pq, OutputColorMode::Passthrough, false);
            let graded = yuv_flags(pq, OutputColorMode::Passthrough, true);
            assert_eq!((ungraded >> 4) & 0x1f, 0);
            assert_eq!((graded >> 4) & 3, ColorTransfer::Pq as u32);
            assert_eq!((graded >> 6) & 1, 1);
            assert_eq!((graded >> 7) & 3, 0);
        }
    }

    #[test]
    fn color_grade_identity_exactness_bounds_and_directional_checks() {
        let sdr = YuvColor::default();
        let pq = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            samples: YuvSampleFormat::P010,
            transfer: ColorTransfer::Pq,
            primaries: ColorPrimaries::Bt2020,
            ..Default::default()
        };
        let hlg = YuvColor {
            transfer: ColorTransfer::Hlg,
            ..pq
        };
        let bt2020_sdr = YuvColor {
            transfer: ColorTransfer::Sdr,
            ..pq
        };

        // 1. Identity exactness across SDR, PQ, HLG, and tone-mapped HDR.
        let sample = [0.23, 0.51, 0.87];
        for color in [sdr, pq, hlg, bt2020_sdr] {
            assert_eq!(
                apply_output_color(
                    sample,
                    color,
                    OutputColorMode::Passthrough,
                    ColorGrade::IDENTITY
                ),
                sample
            );
        }

        // 2. Finite [0, 1] bounds, black preservation, and neutral-ramp monotonicity for every preset.
        let modes = [
            (sdr, OutputColorMode::Passthrough),
            (pq, OutputColorMode::Passthrough),
            (hlg, OutputColorMode::Passthrough),
            (pq, OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390)),
            (
                hlg,
                OutputColorMode::ToneMapSdr(ToneMapOperator::ReinhardExtended),
            ),
        ];
        for &preset in ColorGradePreset::all() {
            let Some(grade) = preset.static_grade() else {
                continue;
            };
            for (color, mode) in modes {
                assert_eq!(apply_output_color([0.0; 3], color, mode, grade), [0.0; 3]);
                let luma_w = if matches!(mode, OutputColorMode::Passthrough)
                    && color.primaries == ColorPrimaries::Bt2020
                {
                    [0.2627, 0.6780, 0.0593]
                } else {
                    [0.2126, 0.7152, 0.0722]
                };
                let mut prev_y = -1.0f64;
                for step in 0..=100 {
                    let v = f64::from(step) / 100.0;
                    let out = apply_output_color([v; 3], color, mode, grade);
                    assert!(
                        out.iter()
                            .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)),
                        "out-of-bounds output for {preset:?}/{color:?}/{mode:?} at {v}: {out:?}"
                    );
                    let y = out[0] * luma_w[0] + out[1] * luma_w[1] + out[2] * luma_w[2];
                    assert!(
                        y + 1e-9 >= prev_y,
                        "luminance inversion for {preset:?}/{color:?}/{mode:?} at {v}: {prev_y} -> {y}"
                    );
                    prev_y = y;
                }
                for primary in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
                    let out = apply_output_color(primary, color, mode, grade);
                    assert!(
                        out.iter()
                            .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)),
                        "out-of-bounds primary for {preset:?}/{color:?}/{mode:?}: {out:?}"
                    );
                }
            }
        }

        // 3. HDR passthrough preserves specular headroom above SDR white (never hard-clips at 1.0).
        let pq_sdr_white = pq_oetf(SDR_WHITE_NITS / 10_000.0);
        let pq_1000_nits = pq_oetf(1000.0 / 10_000.0);
        let pq_dramatic = apply_output_color(
            [pq_1000_nits; 3],
            pq,
            OutputColorMode::Passthrough,
            ColorGradePreset::Dramatic.static_grade().unwrap(),
        );
        assert!(
            pq_dramatic[1] > pq_sdr_white && pq_dramatic[1] < pq_1000_nits,
            "PQ Dramatic should recover 1000-nit highlight while preserving HDR headroom above SDR white ({pq_sdr_white}): {pq_dramatic:?}"
        );
        let hlg_dramatic = apply_output_color(
            [0.95; 3],
            hlg,
            OutputColorMode::Passthrough,
            ColorGradePreset::Dramatic.static_grade().unwrap(),
        );
        assert!(
            hlg_dramatic[1] > 0.75 && hlg_dramatic[1] < 0.95,
            "HLG Dramatic should recover 95% highlight while staying above 75% SDR white: {hlg_dramatic:?}"
        );

        // 4. Directional sanity checks on SDR BT.709.
        let sdr_grade = |rgb: [f64; 3], preset: ColorGradePreset| {
            apply_output_color(
                rgb,
                sdr,
                OutputColorMode::Passthrough,
                preset.static_grade().unwrap(),
            )
        };
        let luma709 = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let chroma = |c: [f64; 3]| c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]);

        // Dramatic: pulls bright highlights down strongly, deepens midtones, gently warms neutrals.
        assert!(luma709(sdr_grade([0.92; 3], ColorGradePreset::Dramatic)) < 0.89);
        assert!(luma709(sdr_grade([0.50; 3], ColorGradePreset::Dramatic)) < 0.49);
        let dramatic_mid = sdr_grade([0.5; 3], ColorGradePreset::Dramatic);
        assert!(dramatic_mid[0] > dramatic_mid[2]);

        // Vivid: boosts midtone chroma on muted colors while keeping highlights protected.
        let muted = [0.55, 0.45, 0.35];
        assert!(
            chroma(sdr_grade(muted, ColorGradePreset::Vivid)) > chroma(muted) + 0.03,
            "Vivid should boost midtone chroma"
        );
        assert!(luma709(sdr_grade([0.95; 3], ColorGradePreset::Vivid)) < 0.95);

        // Daylight: boosts muted pitch-green vibrance and preserves highlight headroom.
        let pitch = [0.35, 0.52, 0.34];
        assert!(chroma(sdr_grade(pitch, ColorGradePreset::Daylight)) > chroma(pitch) + 0.02);
        assert!(luma709(sdr_grade([0.95; 3], ColorGradePreset::Daylight)) < 0.95);
    }

    #[test]
    fn nonlinear_rgb_to_scene_linear_preserves_bt2020_luminance_for_wide_gamut() {
        let bt2020_pq = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            samples: YuvSampleFormat::P010,
            transfer: ColorTransfer::Pq,
            primaries: ColorPrimaries::Bt2020,
            ..Default::default()
        };
        // Wide-gamut BT.2020 linear [0, 0, 0.8] (SDR-white-normalized) maps to negative R/G
        // in BT.709; gamut compression must preserve exact BT.2020 luminance (~0.04744)
        // instead of inflating it to ~0.0646 via per-channel clamping.
        let b_pq = pq_oetf(0.8 / PQ_PEAK_LIN);
        let (lin709, _max_nl) = nonlinear_rgb_to_scene_linear([0.0, 0.0, b_pq], bt2020_pq);
        assert!(lin709.iter().all(|&v| v >= 0.0 && v.is_finite()));
        let expected_y = 0.0593 * 0.8;
        let actual_y = 0.2126 * f64::from(lin709[0])
            + 0.7152 * f64::from(lin709[1])
            + 0.0722 * f64::from(lin709[2]);
        assert!(
            (actual_y - expected_y).abs() < 1e-3,
            "expected preserved BT.2020 luma {expected_y:.5}, got {actual_y:.5} (lin709={lin709:?})"
        );
    }

    #[test]
    fn bt709_transfer_luts_and_prepared_sdr_grade_match_analytic_reference() {
        // 1. Identity preservation: tiny non-zero parameters must NOT collapse to identity.
        let tiny = ColorGrade {
            exposure_ev: 1e-7,
            ..ColorGrade::IDENTITY
        };
        assert!(!tiny.is_identity());
        assert!(
            !tiny
                .prepare(YuvColor::default(), OutputColorMode::Passthrough)
                .is_identity()
        );
        assert!(
            ColorGrade::IDENTITY
                .prepare(YuvColor::default(), OutputColorMode::Passthrough)
                .is_identity()
        );

        // 2. Dense sweep accuracy, exact endpoints/toes, and monotonicity for both BT.709 LUTs.
        let eotf_lut = bt709_eotf_lut();
        let oetf_lut = bt709_oetf_lut();
        assert_eq!(bt709_eotf_with_lut(eotf_lut, -0.1), 0.0);
        assert_eq!(bt709_eotf_with_lut(eotf_lut, 0.0), 0.0);
        assert_eq!(bt709_eotf_with_lut(eotf_lut, 1.0), 1.0);
        assert_eq!(bt709_eotf_with_lut(eotf_lut, 1.1), 1.0);
        assert_eq!(bt709_oetf_with_lut(oetf_lut, -0.1), 0.0);
        assert_eq!(bt709_oetf_with_lut(oetf_lut, 0.0), 0.0);
        assert_eq!(bt709_oetf_with_lut(oetf_lut, 1.0), 1.0);
        assert_eq!(bt709_oetf_with_lut(oetf_lut, 1.1), 1.0);

        let steps = 100_000u32;
        let mut max_eotf_err = 0.0f64;
        let mut max_oetf_err = 0.0f64;
        let mut prev_eotf = -1.0f64;
        let mut prev_oetf = -1.0f64;
        for i in 0..=steps {
            let x = f64::from(i) / f64::from(steps);
            let e_lut = bt709_eotf_with_lut(eotf_lut, x);
            let e_ref = bt709_eotf(x);
            assert!(e_lut >= prev_eotf, "EOTF LUT inverted at {x}");
            prev_eotf = e_lut;
            max_eotf_err = max_eotf_err.max((e_lut - e_ref).abs());

            let o_lut = bt709_oetf_with_lut(oetf_lut, x);
            let o_ref = bt709_oetf(x);
            assert!(o_lut >= prev_oetf, "OETF LUT inverted at {x}");
            prev_oetf = o_lut;
            max_oetf_err = max_oetf_err.max((o_lut - o_ref).abs());
        }
        // Check midpoints of every LUT segment explicitly (where linear interpolation error peaks).
        for seg in 0..BT709_LUT_SEGMENTS {
            let frac = (seg as f64 + 0.5) / BT709_LUT_SEGMENTS as f64;
            let e = BT709_BETA_LIN + frac * (1.0 - BT709_BETA_LIN);
            max_eotf_err =
                max_eotf_err.max((bt709_eotf_with_lut(eotf_lut, e) - bt709_eotf(e)).abs());
            let l = BT709_BETA + frac * (1.0 - BT709_BETA);
            max_oetf_err =
                max_oetf_err.max((bt709_oetf_with_lut(oetf_lut, l) - bt709_oetf(l)).abs());
        }
        assert!(
            max_eotf_err <= 2.6e-7,
            "BT.709 EOTF LUT max abs error {max_eotf_err:.3e} exceeded 2.6e-7"
        );
        assert!(
            max_oetf_err <= 1.6e-5,
            "BT.709 OETF LUT max abs error {max_oetf_err:.3e} exceeded 1.6e-5"
        );

        // 3. Full 65^3 RGB grid x all 3 non-identity presets vs exact analytic reference.
        let analytic_sdr_grade = |rgb: [f64; 3], grade: ColorGrade| -> [f64; 3] {
            let mut lin = rgb.map(|v| bt709_eotf(v.clamp(0.0, 1.0)));
            let exp_gain = f64::from(grade.exposure_ev).exp2();
            lin = lin.map(|c| c * exp_gain);
            let temp = f64::from(grade.temperature);
            let tint = f64::from(grade.tint);
            if temp != 0.0 || tint != 0.0 {
                let wb = [
                    (0.25 * temp + 0.08 * tint).exp2(),
                    (-0.18 * tint).exp2(),
                    (-0.25 * temp + 0.08 * tint).exp2(),
                ];
                let wb_luma =
                    (wb[0] * BT709_LUMA[0] + wb[1] * BT709_LUMA[1] + wb[2] * BT709_LUMA[2])
                        .max(1e-7);
                lin = [
                    lin[0] * (wb[0] / wb_luma),
                    lin[1] * (wb[1] / wb_luma),
                    lin[2] * (wb[2] / wb_luma),
                ];
            }
            let y =
                (lin[0] * BT709_LUMA[0] + lin[1] * BT709_LUMA[1] + lin[2] * BT709_LUMA[2]).max(0.0);
            if y > 1e-9 {
                let us = y / 0.18;
                let w_s = 1.0 / (1.0 + us * us);
                let uh = y / 0.65;
                let uh2 = uh * uh;
                let w_h = uh2 / (1.0 + uh2);
                let sh_stops =
                    f64::from(grade.shadows) * 1.2 * w_s + f64::from(grade.highlights) * w_h;
                let y_sh = y * sh_stops.exp2();
                let t = (y_sh / 0.18).log2();
                let s = t / (1.0 + 0.25 * t * t).sqrt();
                let total_gain = (sh_stops + f64::from(grade.contrast) * s).exp2();
                lin = lin.map(|c| c * total_gain);
            }
            let y_c =
                (lin[0] * BT709_LUMA[0] + lin[1] * BT709_LUMA[1] + lin[2] * BT709_LUMA[2]).max(0.0);
            let max_c = lin[0].max(lin[1]).max(lin[2]);
            let min_c = lin[0].min(lin[1]).min(lin[2]);
            let sat_est = (max_c - min_c) / max_c.max(1e-6);
            let chroma_scale =
                (1.0 + f64::from(grade.saturation) + f64::from(grade.vibrance) * (1.0 - sat_est))
                    .max(0.0);
            lin = lin.map(|c| y_c + (c - y_c) * chroma_scale);
            soft_gamut_clip(lin, BT709_LUMA, 1.0).map(|v| bt709_oetf(v.clamp(0.0, 1.0)))
        };

        let sdr = YuvColor::default();
        for preset in [
            ColorGradePreset::Daylight,
            ColorGradePreset::Dramatic,
            ColorGradePreset::Vivid,
        ] {
            let grade = preset.static_grade().unwrap();
            let prepared = grade.prepare(sdr, OutputColorMode::Passthrough);
            let mut max_grid_err = 0.0f64;
            for r in 0..=64u32 {
                let rf = f64::from(r) / 64.0;
                for g in 0..=64u32 {
                    let gf = f64::from(g) / 64.0;
                    for b in 0..=64u32 {
                        let bf = f64::from(b) / 64.0;
                        let fast = apply_output_color_prepared(
                            [rf, gf, bf],
                            sdr,
                            OutputColorMode::Passthrough,
                            prepared,
                        );
                        let exact = analytic_sdr_grade([rf, gf, bf], grade);
                        for ch in 0..3 {
                            max_grid_err = max_grid_err.max((fast[ch] - exact[ch]).abs());
                        }
                    }
                }
            }
            assert!(
                max_grid_err <= 2e-5,
                "65^3 SDR grade max error for {preset:?} was {max_grid_err:.3e} (> 2e-5)"
            );
        }
    }
}
