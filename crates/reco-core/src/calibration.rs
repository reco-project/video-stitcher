//! Canonical, serializable calibration document (source of truth for runtime geometry).

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::projection;

/// Maximum allowed dimension (width or height) in pixels.
pub const MAX_DIM: u32 = 8192;
const SCHEMA_VERSION: u32 = 4;
/// Maximum allowed temporal sync offset in microseconds (±1 hour).
pub const MAX_SYNC_OFFSET_US: i64 = 3_600_000_000;
/// Maximum realistic inter-camera clock drift in parts per million (±1%).
pub const MAX_SYNC_DRIFT_PPM: f64 = 10_000.0;
const VALIDATION_EPSILON: f64 = 1e-6;
/// Maximum prior calibration snapshots retained in [`Calibration::archive`].
pub const MAX_ARCHIVE_ENTRIES: usize = 32;
const MAX_CALIBRATION_FILE_SIZE: u64 = 1_048_576;

fn default_schema_version() -> u32 {
    SCHEMA_VERSION
}
fn default_correction() -> f32 {
    1.0
}

/// Errors produced by [`Calibration::validate`].
#[derive(Debug, Clone, Error)]
pub enum CalibrationError {
    /// Field observations do not define a finite convex region under this calibration.
    #[error("invalid field region: {0}")]
    InvalidFieldRegion(String),
    /// The document declares an unsupported schema version.
    #[error(
        "unsupported calibration schema version {found}; this reco requires version {SCHEMA_VERSION}"
    )]
    UnsupportedSchemaVersion {
        /// Declared document version.
        found: u32,
    },
    /// A value is outside its allowed range.
    #[error("{field} must be in [{min}, {max}], got {value}")]
    OutOfRange {
        /// Dotted field path.
        field: String,
        /// Offending value.
        value: f64,
        /// Inclusive lower bound.
        min: f64,
        /// Inclusive upper bound.
        max: f64,
    },
    /// A required dimension (width or height) is zero.
    #[error("lens[{index}] {field} must be > 0, got {value}")]
    ZeroDimension {
        /// Index of the offending lens.
        index: usize,
        /// Field name (`"width"` or `"height"`).
        field: &'static str,
        /// Offending value.
        value: u32,
    },
    /// A dimension exceeds [`MAX_DIM`].
    #[error("lens[{index}] {field} exceeds the maximum of {max}, got {value}")]
    DimensionTooLarge {
        /// Index of the offending lens.
        index: usize,
        /// Field name.
        field: &'static str,
        /// Offending value.
        value: u32,
        /// Maximum limit.
        max: u32,
    },
    /// A float field is NaN or infinite.
    #[error("field '{field}' must be finite, got {value}")]
    NonFiniteFloat {
        /// Dotted field path.
        field: String,
        /// Offending value as string.
        value: String,
    },
    /// A value is too small for downstream division or normalization.
    #[error("field '{field}' must be > {epsilon}, got {value}")]
    ValueTooSmall {
        /// Dotted field path.
        field: String,
        /// Offending value.
        value: f64,
        /// Minimum threshold.
        epsilon: f64,
    },
    /// The calibration has no lenses.
    #[error("calibration must have at least one lens")]
    NoLenses,
    /// Lens count does not match what the projection consumes.
    #[error("{projection} calibration needs exactly {expected} lens(es), got {found}")]
    LensCountMismatch {
        /// Projection name.
        projection: &'static str,
        /// Expected lens count.
        expected: usize,
        /// Actual lens count.
        found: usize,
    },
    /// A camera frame rate rational is non-positive or the camera list is empty.
    #[error("camera[{camera}] frame rate must be positive, got {num}/{den}")]
    InvalidFrameRate {
        /// Camera index.
        camera: usize,
        /// Numerator.
        num: u32,
        /// Denominator.
        den: u32,
    },
    /// A millisecond sync-offset string could not be parsed as a finite decimal number.
    #[error("invalid sync offset '{value}': expected a finite decimal number in milliseconds")]
    InvalidSyncOffset {
        /// Rejected input string.
        value: String,
    },
}

/// Validated stereo temporal sync model: initial overlap-origin `offset_us` and clock `drift_ppm`.
///
/// Positive `offset_us` skips camera 1 (right) leading media before aligned time 0;
/// negative `offset_us` skips camera 0 (left) leading media. `drift_ppm` measures camera 1's
/// clock relative to camera 0 (positive = camera 1 runs faster than camera 0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSync {
    offset_us: i64,
    drift_ppm: f64,
}

impl Eq for FrameSync {}
impl Default for FrameSync {
    fn default() -> Self {
        Self::ZERO
    }
}

fn validate_sync_offset_us(offset_us: i64) -> Result<(), CalibrationError> {
    if !(-MAX_SYNC_OFFSET_US..=MAX_SYNC_OFFSET_US).contains(&offset_us) {
        return Err(CalibrationError::OutOfRange {
            field: "sync_offset_us".into(),
            value: offset_us as f64,
            min: -MAX_SYNC_OFFSET_US as f64,
            max: MAX_SYNC_OFFSET_US as f64,
        });
    }
    Ok(())
}

impl FrameSync {
    /// Zero offset and zero clock drift (1:1 pairing from time 0).
    pub const ZERO: Self = Self {
        offset_us: 0,
        drift_ppm: 0.0,
    };

    /// Construct a validated constant-offset sync with zero clock drift.
    pub fn with_offset_us(offset_us: i64) -> Result<Self, CalibrationError> {
        Self::new(offset_us, 0.0)
    }

    /// Construct a validated stereo sync schedule with initial `offset_us` and `drift_ppm`.
    pub fn new(offset_us: i64, drift_ppm: f64) -> Result<Self, CalibrationError> {
        validate_sync_offset_us(offset_us)?;
        expect_finite("sync_drift_ppm", drift_ppm)?;
        expect_in_range(
            "sync_drift_ppm",
            drift_ppm,
            -MAX_SYNC_DRIFT_PPM,
            MAX_SYNC_DRIFT_PPM,
        )?;
        Ok(Self {
            offset_us,
            drift_ppm: if drift_ppm == 0.0 { 0.0 } else { drift_ppm },
        })
    }

    /// Construct a validated [`FrameSync`] from an integer frame offset at rational `fps_rational`.
    pub fn from_frames(
        offset_frames: i64,
        fps_rational: (u32, u32),
        drift_ppm: f64,
    ) -> Result<Self, CalibrationError> {
        let (num, den) = fps_rational;
        if num == 0 || den == 0 {
            return Err(CalibrationError::InvalidFrameRate {
                camera: 0,
                num,
                den,
            });
        }
        let mag_num = u128::from(offset_frames.unsigned_abs())
            .saturating_mul(1_000_000)
            .saturating_mul(u128::from(den));
        let mag_us = (mag_num + u128::from(num) / 2) / u128::from(num);
        let mag_i64 = i64::try_from(mag_us).map_err(|_| CalibrationError::OutOfRange {
            field: "sync_offset_us".into(),
            value: if offset_frames < 0 {
                -(mag_us as f64)
            } else {
                mag_us as f64
            },
            min: -MAX_SYNC_OFFSET_US as f64,
            max: MAX_SYNC_OFFSET_US as f64,
        })?;
        let offset_us = if offset_frames < 0 {
            mag_i64.checked_neg().ok_or(CalibrationError::OutOfRange {
                field: "sync_offset_us".into(),
                value: -(mag_us as f64),
                min: -MAX_SYNC_OFFSET_US as f64,
                max: MAX_SYNC_OFFSET_US as f64,
            })?
        } else {
            mag_i64
        };
        Self::new(offset_us, drift_ppm)
    }

    /// Parse a signed decimal millisecond string into validated integer microseconds
    /// using exact decimal arithmetic (half-away-from-zero rounding, no `f64` precision loss).
    pub fn parse_offset_ms(raw: &str) -> Result<i64, CalibrationError> {
        let s = raw.trim();
        let invalid = || CalibrationError::InvalidSyncOffset {
            value: raw.to_owned(),
        };
        if s.is_empty() {
            return Err(invalid());
        }
        let (neg, body) = match s.as_bytes()[0] {
            b'-' => (true, &s[1..]),
            b'+' => (false, &s[1..]),
            _ => (false, s),
        };
        if body.is_empty() {
            return Err(invalid());
        }
        let (int_str, frac_str) = match body.split_once('.') {
            Some((i, f)) => {
                if f.contains('.') {
                    return Err(invalid());
                }
                (i, f)
            }
            None => (body, ""),
        };
        if (int_str.is_empty() && frac_str.is_empty())
            || !int_str.bytes().all(|b| b.is_ascii_digit())
            || !frac_str.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(invalid());
        }

        let max_us = MAX_SYNC_OFFSET_US as u64;
        let max_ms = max_us / 1000;
        let out_of_range = |val: f64| CalibrationError::OutOfRange {
            field: "sync_offset_us".into(),
            value: val,
            min: -(MAX_SYNC_OFFSET_US as f64),
            max: MAX_SYNC_OFFSET_US as f64,
        };
        let int_trimmed = int_str.trim_start_matches('0');
        let int_ms: u64 = if int_trimmed.is_empty() {
            0
        } else if int_trimmed.len() > 12 {
            return Err(out_of_range(if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }));
        } else {
            int_trimmed.parse::<u64>().map_err(|_| invalid())?
        };
        if int_ms > max_ms {
            let signed_us = (int_ms as f64) * 1000.0 * if neg { -1.0 } else { 1.0 };
            return Err(out_of_range(signed_us));
        }

        let fbytes = frac_str.as_bytes();
        let digit = |i: usize| -> u64 { fbytes.get(i).map_or(0, |&b| u64::from(b - b'0')) };
        let frac_us = digit(0) * 100 + digit(1) * 10 + digit(2);
        let round_up = u64::from(digit(3) >= 5);
        let mag_us = int_ms * 1000 + frac_us + round_up;
        if mag_us > max_us {
            let signed_us = (mag_us as f64) * if neg { -1.0 } else { 1.0 };
            return Err(out_of_range(signed_us));
        }
        let offset_us = if neg && mag_us > 0 {
            -(mag_us as i64)
        } else {
            mag_us as i64
        };
        Ok(Self::with_offset_us(offset_us)?.offset_us())
    }

    /// Initial stereo temporal offset in microseconds (positive skips right leading media).
    pub const fn offset_us(&self) -> i64 {
        self.offset_us
    }
    /// Initial stereo temporal offset in milliseconds.
    pub fn offset_ms(&self) -> f64 {
        self.offset_us as f64 / 1_000.0
    }
    /// Relative clock drift in parts per million (camera 1 relative to camera 0).
    pub const fn drift_ppm(&self) -> f64 {
        self.drift_ppm
    }
    const fn left_start_us(&self) -> u64 {
        if self.offset_us < 0 {
            self.offset_us.unsigned_abs()
        } else {
            0
        }
    }
    const fn right_start_us(&self) -> u64 {
        if self.offset_us > 0 {
            self.offset_us.unsigned_abs()
        } else {
            0
        }
    }

    /// Map an aligned output timestamp `aligned_secs` (on camera 0's unslipped clock) onto
    /// `camera`'s native media timeline in seconds.
    pub fn camera_time_secs(&self, camera_count: usize, camera: usize, aligned_secs: f64) -> f64 {
        if camera_count != 2 {
            return aligned_secs;
        }
        match camera {
            0 => self.left_start_us() as f64 / 1_000_000.0 + aligned_secs,
            1 => {
                self.right_start_us() as f64 / 1_000_000.0
                    + aligned_secs * (1.0 + self.drift_ppm * 1e-6)
            }
            _ => aligned_secs,
        }
    }
}

const SLIP_DENOM: u128 = 1_000_000_000_000_000;

#[inline]
const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
const fn reduce_rate(num: u32, den: u32) -> (u32, u32) {
    let g = gcd_u128(num as u128, den as u128) as u32;
    (num / g, den / g)
}

/// Exact 256-bit unsigned product `(hi, lo)` of two `u128` values.
#[inline]
const fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let a_lo = a as u64 as u128;
    let a_hi = a >> 64;
    let b_lo = b as u64 as u128;
    let b_hi = b >> 64;

    let ll = a_lo * b_lo;
    let lh = a_lo * b_hi;
    let hl = a_hi * b_lo;
    let hh = a_hi * b_hi;

    let mid1 = (ll >> 64) + (lh as u64 as u128) + (hl as u64 as u128);
    let lo = (ll as u64 as u128) | ((mid1 as u64 as u128) << 64);
    let hi = hh + (lh >> 64) + (hl >> 64) + (mid1 >> 64);
    (hi, lo)
}

#[inline]
fn frac_meets(a_num: u128, a_den: u128, b_num: u128, b_den: u128, half_up: bool) -> bool {
    match mul_u128_wide(a_num, b_den).cmp(&mul_u128_wide(b_num, a_den)) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Equal => half_up,
        std::cmp::Ordering::Less => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CameraSchedule {
    /// Reduced camera frame rate `(p_c, q_c)`.
    rate: (u32, u32),
    /// Reduced rate ratio `R_c / R_out = rate_num / rate_den` (`rate_num >= rate_den >= 1`).
    rate_num: u128,
    rate_den: u128,
    /// Exact integer part of initial start offset `start_us * p_c / (1_000_000 * q_c)`.
    start_int: u64,
    /// Exact reduced proper fraction `0 <= start_frac_num < start_frac_den` of start offset.
    start_frac_num: u128,
    start_frac_den: u128,
    /// Scaled clock drift magnitude `round(|drift_ppm| * 10^9)` relative to [`SLIP_DENOM`] (`10^15`).
    drift_scaled: u128,
    /// True when `drift_ppm < 0.0` (tie-breaks `.5` down to match signed-slip parity).
    drift_neg: bool,
}

impl CameraSchedule {
    fn identity() -> Self {
        Self {
            rate: (0, 0),
            rate_num: 1,
            rate_den: 1,
            start_int: 0,
            start_frac_num: 0,
            start_frac_den: 1,
            drift_scaled: 0,
            drift_neg: false,
        }
    }

    fn new(rate: (u32, u32), out_rate: (u32, u32), start_us: u64, drift_ppm: f64) -> Self {
        let (pc, qc) = reduce_rate(rate.0, rate.1);
        let (po, qo) = reduce_rate(out_rate.0, out_rate.1);
        let raw_num = u128::from(pc) * u128::from(qo);
        let raw_den = u128::from(qc) * u128::from(po);
        let rg = gcd_u128(raw_num, raw_den);

        let start_num = u128::from(start_us) * u128::from(pc);
        let start_den = 1_000_000_u128 * u128::from(qc);
        let start_int = (start_num / start_den) as u64;
        let rem = start_num % start_den;
        let sg = gcd_u128(rem, start_den);

        let drift_scaled = if drift_ppm == 0.0 {
            0
        } else {
            (drift_ppm.abs() * 1_000_000_000.0).round() as u128
        };
        Self {
            rate: (pc, qc),
            rate_num: raw_num / rg,
            rate_den: raw_den / rg,
            start_int,
            start_frac_num: rem / sg,
            start_frac_den: start_den / sg,
            drift_scaled,
            drift_neg: drift_ppm.is_sign_negative() && drift_scaled > 0,
        }
    }

    /// Exact nearest raw frame ordinal for `aligned_frame` using overflow-free `u128` + 256-bit
    /// rational arithmetic (single combined rounding of start offset, rate ratio, and clock drift).
    fn raw_frame(&self, aligned_frame: u64) -> Option<u64> {
        let half_up = !self.drift_neg;
        if self.rate_num == 1 && self.rate_den == 1 && self.drift_scaled == 0 {
            let carry = u64::from(frac_meets(
                self.start_frac_num,
                self.start_frac_den,
                1,
                2,
                half_up,
            ));
            return self
                .start_int
                .checked_add(aligned_frame)?
                .checked_add(carry);
        }

        // Split `aligned_frame * rate_num / rate_den` into `(base_int, base_rem)` first so
        // multiplying by `drift_scaled` (<= 10^13) never overflows `u128`.
        // Under negative drift (`|drift| <= 1%`), `base_int` can slightly exceed `u64::MAX`
        // (up to `ceil(u64::MAX / 0.99) < 2^65`) and still land back within `u64` after
        // subtracting the drift slip, while `base_int * drift_scaled < 2^109` stays safe.
        const MAX_NEG_DRIFT_BASE_INT: u128 = (u64::MAX as u128 / 99 + 1) * 100 + 2;
        let prod = u128::from(aligned_frame) * self.rate_num;
        let base_int = prod / self.rate_den;
        let base_rem = prod % self.rate_den;
        let base_limit = if self.drift_neg {
            MAX_NEG_DRIFT_BASE_INT
        } else {
            u128::from(u64::MAX)
        };
        if base_int > base_limit {
            return None;
        }

        let (mut int_part, f23, denom): (u128, u128, u128) = if self.drift_scaled == 0 {
            (
                u128::from(self.start_int).checked_add(base_int)?,
                base_rem,
                self.rate_den,
            )
        } else {
            // Exact slip = `(base_int + base_rem / B) * (drift_scaled / SLIP_DENOM)` on
            // denominator `D = B * SLIP_DENOM` (`< 2^114 < u128::MAX`).
            let p_int = base_int * self.drift_scaled;
            let mut slip_int = p_int / SLIP_DENOM;
            let slip_rem_a = p_int % SLIP_DENOM;

            let p_rem = base_rem * self.drift_scaled;
            let cross_q = p_rem / self.rate_den;
            let cross_r = p_rem % self.rate_den;

            let rem_tot = slip_rem_a + cross_q;
            slip_int += rem_tot / SLIP_DENOM;
            let slip_rem = rem_tot % SLIP_DENOM;

            let d = self.rate_den * SLIP_DENOM;
            let slip_frac = slip_rem * self.rate_den + cross_r;
            let base_frac = base_rem * SLIP_DENOM;

            if !self.drift_neg {
                let mut ip = u128::from(self.start_int)
                    .checked_add(base_int)?
                    .checked_add(slip_int)?;
                let mut f = base_frac + slip_frac;
                if f >= d {
                    ip = ip.checked_add(1)?;
                    f -= d;
                }
                (ip, f, d)
            } else {
                // `|drift| <= 1%`, so `slip <= base / 100 <= base` always holds.
                let mut ip = u128::from(self.start_int)
                    .checked_add(base_int)?
                    .checked_sub(slip_int)?;
                let f = if base_frac >= slip_frac {
                    base_frac - slip_frac
                } else {
                    ip = ip.checked_sub(1)?;
                    d + base_frac - slip_frac
                };
                (ip, f, d)
            }
        };

        // Combine `start_frac_num / start_frac_den + f23 / denom` in `[0, 2)` and round once.
        let s_n = self.start_frac_num;
        let s_d = self.start_frac_den;
        let two_sn = s_n * 2;
        let carry: u128 = if two_sn >= s_d {
            if frac_meets(f23, denom, 3 * s_d - two_sn, 2 * s_d, half_up) {
                2
            } else if two_sn == s_d && f23 == 0 {
                u128::from(half_up)
            } else {
                1
            }
        } else {
            u128::from(frac_meets(f23, denom, s_d - two_sn, 2 * s_d, half_up))
        };
        int_part = int_part.checked_add(carry)?;
        u64::try_from(int_part).ok()
    }
}

/// Deterministic multi-camera frame-pairing schedule derived from per-camera rational frame rates
/// and a validated [`FrameSync`].
///
/// Output cadence is the exact rational minimum across cameras (`R_out = min(R_c)`). When all
/// cameras share the same reduced rational rate, pairing stays 1:1 with exact drift slips; when
/// rates differ, faster cameras are decimated to `R_out` while camera 0 remains the unslipped
/// clock master.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairingSchedule {
    output_rate: Option<(u32, u32)>,
    cameras: Vec<CameraSchedule>,
}

impl PairingSchedule {
    /// Build a schedule for concrete per-camera rational rates `(num, den)` and `sync`.
    pub fn new(camera_rates: &[(u32, u32)], sync: FrameSync) -> Result<Self, CalibrationError> {
        if camera_rates.is_empty() {
            return Err(CalibrationError::NoLenses);
        }
        let mut reduced = Vec::with_capacity(camera_rates.len());
        for (camera, &(num, den)) in camera_rates.iter().enumerate() {
            if num == 0 || den == 0 {
                return Err(CalibrationError::InvalidFrameRate { camera, num, den });
            }
            reduced.push(reduce_rate(num, den));
        }
        let mut min_rate = reduced[0];
        for &rate in &reduced[1..] {
            if u64::from(rate.0) * u64::from(min_rate.1) < u64::from(min_rate.0) * u64::from(rate.1)
            {
                min_rate = rate;
            }
        }
        let cam_count = reduced.len();
        let cameras = reduced
            .into_iter()
            .enumerate()
            .map(|(cam, rate)| {
                let (start_us, drift_ppm) = if cam_count == 2 {
                    match cam {
                        0 => (sync.left_start_us(), 0.0),
                        1 => (sync.right_start_us(), sync.drift_ppm()),
                        _ => (0, 0.0),
                    }
                } else {
                    (0, 0.0)
                };
                CameraSchedule::new(rate, min_rate, start_us, drift_ppm)
            })
            .collect();
        Ok(Self {
            output_rate: Some(min_rate),
            cameras,
        })
    }

    /// Construct a 1:1 zero-offset identity schedule for `camera_count` streams whose frame rate
    /// is unknown.
    pub fn identity(camera_count: usize) -> Self {
        Self {
            output_rate: None,
            cameras: vec![CameraSchedule::identity(); camera_count],
        }
    }

    /// Exact reduced rational output cadence `(num, den)`, or `None` for an unknown-rate identity schedule.
    pub const fn output_fps_rational(&self) -> Option<(u32, u32)> {
        self.output_rate
    }

    /// Floating-point output cadence in frames per second, or `None` when unknown.
    pub fn output_fps(&self) -> Option<f64> {
        self.output_rate
            .map(|(num, den)| f64::from(num) / f64::from(den))
    }

    /// Zero-based raw frame ordinal in `camera` paired with `aligned_frame` (`None` on overflow
    /// or out-of-range camera).
    pub fn camera_frame(&self, camera: usize, aligned_frame: u64) -> Option<u64> {
        self.cameras.get(camera)?.raw_frame(aligned_frame)
    }

    /// Exact number of aligned output frames available across all cameras given `camera_totals`.
    pub fn aligned_frame_count(&self, camera_totals: &[u64]) -> u64 {
        if camera_totals.is_empty() || camera_totals.len() != self.cameras.len() {
            return 0;
        }
        let mut fast_1to1 = true;
        let mut fast_min = u64::MAX;
        for (cam, (&total, sched)) in camera_totals.iter().zip(&self.cameras).enumerate() {
            let Some(first) = self.camera_frame(cam, 0) else {
                return 0;
            };
            if first >= total {
                return 0;
            }
            if sched.rate_num != sched.rate_den || sched.drift_scaled != 0 {
                fast_1to1 = false;
            } else {
                fast_min = fast_min.min(total - first);
            }
        }
        if fast_1to1 {
            return fast_min;
        }
        // Pure binary search over `u64` aligned ordinals (`0..u64::MAX`), completely immune
        // to `u128` upper-bound overflow for arbitrary rational rate ratios and `u64::MAX` totals.
        let mut cap = u64::MAX;
        for (cam, &total) in camera_totals.iter().enumerate() {
            if self.camera_frame(cam, cap - 1).is_some_and(|f| f < total) {
                continue;
            }
            let (mut lo, mut hi) = (0u64, cap - 1);
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                if self.camera_frame(cam, mid).is_some_and(|f| f < total) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            cap = hi;
        }
        cap
    }
}

pub(crate) fn expect_finite(field: &str, value: f64) -> Result<(), CalibrationError> {
    if !value.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: field.to_owned(),
            value: format!("{value}"),
        });
    }
    Ok(())
}

pub(crate) fn expect_in_range(
    field: &str,
    value: f64,
    min: f64,
    max: f64,
) -> Result<(), CalibrationError> {
    if !(min..=max).contains(&value) {
        return Err(CalibrationError::OutOfRange {
            field: field.to_owned(),
            value,
            min,
            max,
        });
    }
    Ok(())
}

pub(crate) fn expect_positive(field: &str, value: f64) -> Result<(), CalibrationError> {
    if value <= VALIDATION_EPSILON {
        return Err(CalibrationError::ValueTooSmall {
            field: field.to_owned(),
            value,
            epsilon: VALIDATION_EPSILON,
        });
    }
    Ok(())
}

fn validate_lens(lens: &Lens, index: usize) -> Result<(), CalibrationError> {
    for (field, value) in [("width", lens.width), ("height", lens.height)] {
        if value == 0 {
            return Err(CalibrationError::ZeroDimension {
                index,
                field,
                value,
            });
        }
        if value > MAX_DIM {
            return Err(CalibrationError::DimensionTooLarge {
                index,
                field,
                value,
                max: MAX_DIM,
            });
        }
    }
    for (name, val) in [("fx", lens.fx), ("fy", lens.fy)] {
        let field = format!("lens[{index}].{name}");
        expect_finite(&field, val)?;
        expect_positive(&field, val)?;
    }
    for (name, val) in [("cx", lens.cx), ("cy", lens.cy)] {
        expect_finite(&format!("lens[{index}].{name}"), val)?;
    }
    for (i, &coeff) in lens.distortion.iter().enumerate() {
        expect_finite(&format!("lens[{index}].distortion[{i}]"), coeff)?;
    }
    let corr = format!("lens[{index}].correction");
    expect_finite(&corr, f64::from(lens.correction))?;
    expect_in_range(&corr, f64::from(lens.correction), 0.0, 1.0)
}

/// One source's optical model: intrinsics and Kannala-Brandt 4-coefficient distortion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lens {
    /// Calibration frame width in pixels.
    pub width: u32,
    /// Calibration frame height in pixels.
    pub height: u32,
    /// Focal length along x in pixels.
    pub fx: f64,
    /// Focal length along y in pixels.
    pub fy: f64,
    /// Principal point x in pixels.
    pub cx: f64,
    /// Principal point y in pixels.
    pub cy: f64,
    /// Fisheye KB4 distortion coefficients `[k1, k2, k3, k4]`.
    pub distortion: [f64; 4],
    /// KB4 distortion blend (`1.0` = full KB4, `0.0` = equidistant).
    #[serde(default = "default_correction")]
    pub correction: f32,
}

impl Lens {
    /// Validate a standalone lens's dimensions and optical parameters.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        validate_lens(self, 0)
    }

    /// Rescale intrinsics for a resized image, independently along each axis.
    pub fn rescaled(&self, width: u32, height: u32) -> Result<Self, CalibrationError> {
        for (field, value) in [("width", self.width), ("height", self.height)] {
            if value == 0 {
                return Err(CalibrationError::ZeroDimension {
                    index: 0,
                    field,
                    value,
                });
            }
        }
        let (sx, sy) = (
            f64::from(width) / f64::from(self.width),
            f64::from(height) / f64::from(self.height),
        );
        let lens = Self {
            width,
            height,
            fx: self.fx * sx,
            fy: self.fy * sy,
            cx: self.cx * sx,
            cy: self.cy * sy,
            ..self.clone()
        };
        lens.validate()?;
        Ok(lens)
    }

    /// Fisheye KB4 lens at full correction.
    pub fn fisheye(
        width: u32,
        height: u32,
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        distortion: [f64; 4],
    ) -> Self {
        Self {
            width,
            height,
            fx,
            fy,
            cx,
            cy,
            distortion,
            correction: 1.0,
        }
    }

    /// Distortion-free source for pre-stitched mono panorama inputs.
    pub fn flat(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            fx: width as f64 * 0.5,
            fy: width as f64 * 0.5,
            cx: width as f64 * 0.5,
            cy: height as f64 * 0.5,
            distortion: [0.0; 4],
            correction: 1.0,
        }
    }

    /// Aspect ratio (`width / height`), or `1.0` if height is zero.
    pub fn aspect_ratio(&self) -> f32 {
        if self.height == 0 {
            1.0
        } else {
            self.width as f32 / self.height as f32
        }
    }
}

/// Input surface geometry on `S²`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum Projection {
    /// `N >= 1` concentric calibrated cameras with 3D `SO(3)` rotations and weighted seams.
    CameraRig(projection::CameraRig),
    /// Single pre-stitched Generalized Panini master.
    Panini(projection::Panini),
    /// Single pre-stitched Equirectangular spherical stream.
    Equirectangular(projection::Equirectangular),
    /// Single pre-stitched Cylindrical panoramic stream.
    Cylinder(projection::Cylinder),
}

impl Projection {
    /// `CameraRig` parameters, when this is a camera-rig projection.
    pub fn camera_rig(&self) -> Option<&projection::CameraRig> {
        match self {
            Projection::CameraRig(r) => Some(r),
            _ => None,
        }
    }

    /// Mutable [`Self::camera_rig`].
    pub fn camera_rig_mut(&mut self) -> Option<&mut projection::CameraRig> {
        match self {
            Projection::CameraRig(r) => Some(r),
            _ => None,
        }
    }

    pub(crate) fn mono_map(&self) -> Option<projection::SphericalMap> {
        match self {
            Projection::CameraRig(_) => None,
            Projection::Panini(p) => Some(projection::SphericalMap::Panini(*p)),
            Projection::Equirectangular(e) => Some(projection::SphericalMap::Equirectangular(*e)),
            Projection::Cylinder(c) => Some(projection::SphericalMap::Cylinder(*c)),
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Projection::CameraRig(r) => r.name(),
            Projection::Panini(_) => "panini",
            Projection::Equirectangular(_) => "equirectangular",
            Projection::Cylinder(_) => "cylinder",
        }
    }

    /// Number of logical source cameras this projection consumes.
    pub fn camera_count(&self) -> usize {
        match self {
            Projection::CameraRig(r) => r.cameras.len(),
            Projection::Panini(_) | Projection::Equirectangular(_) | Projection::Cylinder(_) => 1,
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_program(&self) -> Option<crate::render::GpuProgram> {
        match self {
            Projection::CameraRig(r) => r.gpu_program(),
            _ => Some(projection::spherical_map::mono_gpu_program()),
        }
    }

    /// Whether this projection has an inter-camera seam (`CameraRig` with `>= 2` cameras).
    pub fn has_seam(&self) -> bool {
        matches!(self, Projection::CameraRig(r) if r.cameras.len() >= 2)
    }

    /// Angular seam blend width in radians (`0.0` when [`Self::has_seam`] is false).
    pub fn blend_width(&self) -> f32 {
        match self {
            Projection::CameraRig(r) if r.cameras.len() >= 2 => r.blend_width_rad,
            _ => 0.0,
        }
    }

    /// Scalar seam bias offset in radians for a 2-camera rig (`cameras[0] - cameras[1]`).
    pub fn seam_offset(&self) -> f32 {
        match self {
            Projection::CameraRig(r) if r.cameras.len() == 2 => {
                (r.cameras[0].seam_bias_rad - r.cameras[1].seam_bias_rad) as f32
            }
            _ => 0.0,
        }
    }
}

impl From<projection::CameraRig> for Projection {
    fn from(v: projection::CameraRig) -> Self {
        Self::CameraRig(v)
    }
}
impl From<projection::Panini> for Projection {
    fn from(v: projection::Panini) -> Self {
        Self::Panini(v)
    }
}
impl From<projection::Equirectangular> for Projection {
    fn from(v: projection::Equirectangular) -> Self {
        Self::Equirectangular(v)
    }
}
impl From<projection::Cylinder> for Projection {
    fn from(v: projection::Cylinder) -> Self {
        Self::Cylinder(v)
    }
}

/// Gravity-leveling and midfield-centering orientation on `S²`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Framing {
    /// Horizontal recentering around world `+Y` in radians.
    #[serde(default)]
    pub yaw: f64,
    /// Rig pitch/tilt in radians (levels the horizon).
    #[serde(default)]
    pub tilt: f64,
    /// Rig roll in radians (removes lateral lean).
    #[serde(default)]
    pub roll: f64,
}

/// Four canonically ordered field-corner anchors plus optional interior touchline points.
///
/// Corners are ordered `[far_left, far_right, near_right, near_left]` around the
/// field perimeter and may mix in-sensor [`RigPoint::Source`](crate::projection::RigPoint::Source)
/// observations with extrapolated off-texture [`RigPoint::Ray`](crate::projection::RigPoint::Ray)
/// directions in rig space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldCorners {
    /// Four corners ordered `[far_left, far_right, near_right, near_left]`.
    pub corners: [crate::projection::RigPoint; 4],
    /// Optional interior point along the far touchline (`far_left -> far_right`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub far_mid: Option<crate::projection::SourcePoint>,
    /// Optional interior point along the near touchline (`near_left -> near_right`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub near_mid: Option<crate::projection::SourcePoint>,
}

impl FieldCorners {
    /// Create field corners in canonical `[far_left, far_right, near_right, near_left]` order
    /// with no interior touchline midpoints.
    pub const fn new(corners: [crate::projection::RigPoint; 4]) -> Self {
        Self {
            corners,
            far_mid: None,
            near_mid: None,
        }
    }
}

/// Provenance metadata recorded when a [`Calibration`] document is saved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationMetadata {
    /// UTC save timestamp (RFC 3339).
    pub saved_at: String,
    /// Software version that saved the calibration.
    pub software_version: String,
    /// Optional lens profile identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_profile_id: Option<String>,
    /// Source footage filenames or paths.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_footage: Vec<String>,
}

/// A prior calibration snapshot preserved in [`Calibration::archive`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchivedCalibration {
    /// UTC archive timestamp (RFC 3339).
    pub archived_at: String,
    /// Provenance metadata from the prior calibration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<CalibrationMetadata>,
    /// Document schema version.
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Per-source optical models.
    pub lenses: Vec<Lens>,
    /// Source projection model.
    pub projection: Projection,
    /// Virtual-camera framing.
    pub framing: Framing,
    /// Temporal sync offset in microseconds (positive skips right leading media).
    #[serde(default)]
    pub sync_offset_us: i64,
    /// Relative inter-camera clock drift in ppm.
    #[serde(default)]
    pub sync_drift_ppm: f64,
    /// Optional four-corner field perimeter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_corners: Option<FieldCorners>,
}

impl ArchivedCalibration {
    /// Build a flat archive snapshot from `cal` (omitting any nested `archive`).
    pub fn from_calibration(cal: &Calibration, archived_at: String) -> Self {
        Self {
            archived_at,
            metadata: cal.metadata.clone(),
            schema_version: cal.schema_version,
            lenses: cal.lenses.clone(),
            projection: cal.projection.clone(),
            framing: cal.framing,
            sync_offset_us: cal.sync_offset_us,
            sync_drift_ppm: cal.sync_drift_ppm,
            field_corners: cal.field_corners.clone(),
        }
    }
}

/// Canonical, serializable calibration document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// Document schema version (validated against current version `4`).
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Per-source optical models, one per logical camera.
    pub lenses: Vec<Lens>,
    /// Source projection model.
    pub projection: Projection,
    /// Calibrated virtual-camera leveling/centering frame.
    pub framing: Framing,
    /// Temporal sync offset in microseconds (positive skips right leading media).
    #[serde(default)]
    pub sync_offset_us: i64,
    /// Relative inter-camera clock drift in ppm (camera 1 relative to camera 0).
    #[serde(default)]
    pub sync_drift_ppm: f64,
    /// Optional four-corner field perimeter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_corners: Option<FieldCorners>,
    /// Provenance metadata recorded on save.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<CalibrationMetadata>,
    /// Prior calibration snapshots preserved on overwrite (capped at [`MAX_ARCHIVE_ENTRIES`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub archive: Vec<ArchivedCalibration>,
}

impl Calibration {
    /// Assemble a calibration from lenses, projection, and framing.
    pub fn new(lenses: Vec<Lens>, projection: impl Into<Projection>, framing: Framing) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            lenses,
            projection: projection.into(),
            framing,
            sync_offset_us: 0,
            sync_drift_ppm: 0.0,
            field_corners: None,
            metadata: None,
            archive: Vec::new(),
        }
    }

    /// Derive the validated stereo [`FrameSync`] schedule from `sync_offset_us` and `sync_drift_ppm`.
    pub fn frame_sync(&self) -> Result<FrameSync, CalibrationError> {
        FrameSync::new(self.sync_offset_us, self.sync_drift_ppm)
    }

    /// Whether `self` and `other` have identical calibration parameters (ignoring `metadata` and `archive`).
    pub fn same_parameters(&self, other: &Self) -> bool {
        self.schema_version == other.schema_version
            && self.lenses == other.lenses
            && self.projection == other.projection
            && self.framing == other.framing
            && self.sync_offset_us == other.sync_offset_us
            && self.sync_drift_ppm == other.sync_drift_ppm
            && self.field_corners == other.field_corners
    }

    /// Load and validate a calibration from a JSON file.
    pub fn from_file(path: &std::path::Path) -> Result<Self, CalibrationLoadError> {
        use std::io::Read;
        let io_err = |source| CalibrationLoadError::Io {
            path: path.display().to_string(),
            source,
        };
        let file = std::fs::File::open(path).map_err(io_err)?;
        let mut json = String::new();
        file.take(MAX_CALIBRATION_FILE_SIZE + 1)
            .read_to_string(&mut json)
            .map_err(io_err)?;
        if json.len() as u64 > MAX_CALIBRATION_FILE_SIZE {
            return Err(CalibrationLoadError::TooLarge {
                size: json.len() as u64,
                max: MAX_CALIBRATION_FILE_SIZE,
            });
        }
        #[derive(Deserialize)]
        struct SchemaHeader {
            #[serde(default)]
            schema_version: Option<u32>,
        }
        let header: SchemaHeader = serde_json::from_str(&json)?;
        if let Some(found) = header.schema_version
            && found != SCHEMA_VERSION
        {
            return Err(CalibrationLoadError::Invalid(
                CalibrationError::UnsupportedSchemaVersion { found },
            ));
        }
        let cal: Self = serde_json::from_str(&json)?;
        cal.validate()?;
        Ok(cal)
    }

    /// Save the calibration to a JSON file (pretty-printed).
    pub fn to_file(&self, path: &std::path::Path) -> Result<(), std::io::Error> {
        std::fs::write(path, self.to_json_pretty())
    }

    /// Serialize to a pretty-printed JSON string.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("Calibration is always serializable")
    }

    /// Validate all parameters before constructing runtime geometry.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(CalibrationError::UnsupportedSchemaVersion {
                found: self.schema_version,
            });
        }
        if self.lenses.is_empty() {
            return Err(CalibrationError::NoLenses);
        }
        if self.lenses.len() != self.projection.camera_count() {
            return Err(CalibrationError::LensCountMismatch {
                projection: self.projection.name(),
                expected: self.projection.camera_count(),
                found: self.lenses.len(),
            });
        }
        for (i, lens) in self.lenses.iter().enumerate() {
            validate_lens(lens, i)?;
        }
        match &self.projection {
            Projection::CameraRig(r) => r.validate(self.lenses.len())?,
            Projection::Panini(p) => p.validate()?,
            Projection::Equirectangular(e) => e.validate()?,
            Projection::Cylinder(c) => c.validate()?,
        }
        for (name, val) in [
            ("framing.yaw", self.framing.yaw),
            ("framing.tilt", self.framing.tilt),
            ("framing.roll", self.framing.roll),
        ] {
            expect_finite(name, val)?;
        }
        self.field_boundary()?;
        validate_sync_offset_us(self.sync_offset_us)?;
        expect_finite("sync_drift_ppm", self.sync_drift_ppm)?;
        expect_in_range(
            "sync_drift_ppm",
            self.sync_drift_ppm,
            -MAX_SYNC_DRIFT_PPM,
            MAX_SYNC_DRIFT_PPM,
        )
    }
}

/// Errors from loading a calibration file.
#[derive(Debug, Error)]
pub enum CalibrationLoadError {
    /// File I/O error.
    #[error("cannot read calibration file '{path}': {source}")]
    Io {
        /// Path that failed to read.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// File exceeds the maximum allowed size.
    #[error("calibration file too large ({size} bytes, max {max})")]
    TooLarge {
        /// Actual file size in bytes.
        size: u64,
        /// Maximum allowed size.
        max: u64,
    },
    /// JSON parse error.
    #[error("invalid calibration JSON: {0}")]
    Parse(#[from] serde_json::Error),
    /// Calibration values are invalid.
    #[error(transparent)]
    Invalid(#[from] CalibrationError),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_cal() -> Calibration {
        let l = || {
            Lens::fisheye(
                1920,
                1080,
                960.0,
                960.0,
                960.0,
                540.0,
                [-0.02, 0.004, 0.0, 0.0],
            )
        };
        Calibration::new(
            vec![l(), l()],
            projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        )
    }

    #[test]
    fn json_schema_roundtrip_unknown_duplicate_and_version_rejection() {
        let mut full = valid_cal();
        full.lenses[0].correction = 0.0;
        full.projection.camera_rig_mut().unwrap().blend_width_rad = 0.123;
        full.framing = Framing {
            yaw: -0.07,
            tilt: 0.3,
            roll: -0.12,
        };
        full.sync_offset_us = 2_233_333;
        full.sync_drift_ppm = -37.7;
        full.field_corners = Some(FieldCorners {
            corners: [[1.0 / 11.0, 0.3], [0.7, 0.3], [0.7, 0.7], [1.0 / 11.0, 0.7]].map(
                |position| {
                    crate::projection::RigPoint::Source(crate::projection::SourcePoint {
                        camera: 0,
                        position,
                    })
                },
            ),
            far_mid: Some(crate::projection::SourcePoint {
                camera: 0,
                position: [0.4, 0.3],
            }),
            near_mid: None,
        });
        let val = serde_json::to_value(&full).unwrap();
        assert!(
            !val.as_object().unwrap().contains_key("metadata")
                && !val.as_object().unwrap().contains_key("archive")
        );
        assert_eq!(
            serde_json::from_str::<Calibration>(&full.to_json_pretty()).unwrap(),
            full
        );

        for pv in [
            serde_json::json!({"type": "cylinder", "lon_min": -2.0, "lon_max": 2.0, "v_min": -0.8, "v_max": 0.9}),
            serde_json::json!({"type": "panini", "d": 1.0, "axis_pitch": -0.15, "u_min": -1.5, "u_max": 1.5, "v_min": -0.7, "v_max": 0.5}),
            serde_json::json!({"type": "equirectangular", "lon_min": -1.5, "lon_max": 1.5, "lat_min": -0.7, "lat_max": 0.7}),
        ] {
            let p: Projection = serde_json::from_value(pv.clone()).unwrap();
            assert_eq!(serde_json::to_value(p).unwrap(), pv);
        }
        assert_eq!(
            serde_json::from_value::<Projection>(serde_json::json!({"type": "cylinder"})).unwrap(),
            Projection::Cylinder(Default::default())
        );
        for key in ["focal_length", "sweep_deg", "video_height", "radius"] {
            assert!(
                serde_json::from_value::<Projection>(
                    serde_json::json!({"type": "cylinder", key: 1.0})
                )
                .is_err()
            );
        }
        let mut untagged = serde_json::to_value(valid_cal()).unwrap();
        untagged["projection"]
            .as_object_mut()
            .unwrap()
            .remove("type");
        assert!(serde_json::from_value::<Calibration>(untagged).is_err());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cal.json");
        for (obj, field, typo) in [
            ("/lenses/0", "correction", "corection"),
            ("/projection", "blend_width_rad", "blend_wdith"),
            ("/projection/cameras/0", "rotation", "rotaton"),
            ("/framing", "roll", "rol"),
            ("/field_corners", "corners", "coners"),
            ("/field_corners", "far_mid", "far_md"),
            ("/field_corners/corners/0/source", "position", "positon"),
        ] {
            let mut v = serde_json::to_value(&full).unwrap();
            let map = v.pointer_mut(obj).unwrap().as_object_mut().unwrap();
            let prev = map.remove(field).unwrap();
            map.insert(typo.into(), prev);
            std::fs::write(&path, serde_json::to_string(&v).unwrap()).unwrap();
            assert!(
                Calibration::from_file(&path)
                    .unwrap_err()
                    .to_string()
                    .contains(typo)
            );
        }
        let raw = serde_json::to_string(&full).unwrap();
        let corners_json =
            serde_json::to_string(&full.field_corners.as_ref().unwrap().corners).unwrap();
        for (field, first) in [
            ("schema_version", "0"),
            ("correction", "0"),
            ("type", "\"cylinder\""),
            ("roll", "0"),
            ("corners", corners_json.as_str()),
        ] {
            let dup = raw.replacen(
                &format!("\"{field}\":"),
                &format!("\"{field}\":{first},\"{field}\":"),
                1,
            );
            std::fs::write(&path, dup).unwrap();
            let err = Calibration::from_file(&path).unwrap_err().to_string();
            assert!(err.contains("duplicate field") && err.contains(field));
        }
        for (ver, json) in [
            (
                3u32,
                r#"{"schema_version":3,"lenses":[],"projection":{"type":"l-shape"}}"#,
            ),
            (
                5,
                r#"{"schema_version":5,"future":true,"projection":{"type":"future"}}"#,
            ),
        ] {
            std::fs::write(&path, json).unwrap();
            assert!(
                matches!(Calibration::from_file(&path), Err(CalibrationLoadError::Invalid(CalibrationError::UnsupportedSchemaVersion { found })) if found == ver)
            );
        }
        for ver in [0, 3, SCHEMA_VERSION + 1] {
            let mut bad = valid_cal();
            bad.schema_version = ver;
            assert!(
                matches!(bad.validate(), Err(CalibrationError::UnsupportedSchemaVersion { found }) if found == ver)
            );
        }
        std::fs::write(&path, r#"{"left_uniforms":{"width":100}}"#).unwrap();
        assert!(matches!(
            Calibration::from_file(&path),
            Err(CalibrationLoadError::Parse(_))
        ));
    }

    #[test]
    fn validation_table_covers_lenses_projection_framing_seam_sync_and_rescale() {
        use crate::projection::SEAM_BIAS_RANGE_RAD;
        valid_cal().validate().unwrap();
        let bad_cases: [fn(&mut Calibration); 11] = [
            |c| c.lenses[0].width = 0,
            |c| c.lenses[1].height = MAX_DIM + 1,
            |c| c.lenses[0].fx = 0.0,
            |c| c.lenses[0].cx = f64::NAN,
            |c| c.framing.yaw = f64::NAN,
            |c| c.projection.camera_rig_mut().unwrap().blend_width_rad = -0.1,
            |c| c.lenses.clear(),
            |c| {
                c.lenses.pop();
            },
            |c| c.projection = Projection::Cylinder(Default::default()),
            |c| c.sync_offset_us = MAX_SYNC_OFFSET_US + 1,
            |c| c.sync_offset_us = i64::MIN,
        ];
        for mutate in bad_cases {
            let mut c = valid_cal();
            mutate(&mut c);
            assert!(c.validate().is_err());
        }
        for ok in [
            *SEAM_BIAS_RANGE_RAD.start(),
            0.0,
            *SEAM_BIAS_RANGE_RAD.end(),
        ] {
            let mut c = valid_cal();
            c.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = ok;
            c.validate().unwrap();
            assert!((c.projection.seam_offset() - ok as f32).abs() < 1e-6);
        }
        for bad in [
            *SEAM_BIAS_RANGE_RAD.start() - 0.01,
            *SEAM_BIAS_RANGE_RAD.end() + 0.01,
            f64::NAN,
        ] {
            let mut c = valid_cal();
            c.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = bad;
            assert!(
                c.validate()
                    .unwrap_err()
                    .to_string()
                    .contains("seam_bias_rad")
            );
        }
        for bad in [
            -MAX_SYNC_DRIFT_PPM - 0.1,
            MAX_SYNC_DRIFT_PPM + 0.1,
            f64::NAN,
            f64::INFINITY,
        ] {
            let mut c = valid_cal();
            c.sync_drift_ppm = bad;
            assert!(c.validate().is_err() && FrameSync::new(0, bad).is_err());
        }
        let mut a = valid_cal();
        a.sync_drift_ppm = -37.7;
        assert!(!a.same_parameters(&valid_cal()));
        let mut l = Lens::fisheye(3840, 2160, 1800.0, 1820.0, 1910.0, 1070.0, [0.03; 4]);
        l.correction = 0.4;
        let sc = l.rescaled(1920, 540).unwrap();
        assert_eq!(
            (
                (sc.width, sc.height),
                (sc.fx, sc.fy),
                (sc.cx, sc.cy),
                sc.correction
            ),
            ((1920, 540), (900.0, 455.0), (955.0, 267.5), 0.4)
        );
        assert_eq!(sc.rescaled(3840, 2160).unwrap(), l);
        assert_eq!(
            Lens::flat(MAX_DIM * 2, MAX_DIM).rescaled(64, 32).unwrap(),
            Lens::flat(64, 32)
        );
        for (w, h) in [(0, 36), (64, 0), (MAX_DIM + 1, 36)] {
            assert!(Lens::flat(64, 36).rescaled(w, h).is_err());
        }
    }

    #[test]
    fn pairing_schedule_matches_45_minute_slip_cadence_and_signed_ties() {
        const FRAMES_45M: u64 = 45 * 60 * 30;
        for (drift_ppm, offset_frames, step, expected) in [
            (-37.7, 12_i64, 0_u64, vec![13_263_u64, 39_788, 66_313]),
            (37.7, -15_i64, 2_u64, vec![13_263_u64, 39_788, 66_313]),
        ] {
            let sync = FrameSync::from_frames(offset_frames, (30, 1), drift_ppm).unwrap();
            let sched = PairingSchedule::new(&[(30, 1), (30, 1)], sync).unwrap();
            assert_eq!(sched.output_fps_rational(), Some((30, 1)));

            let left_start = if offset_frames < 0 {
                offset_frames.unsigned_abs()
            } else {
                0
            };
            let right_start = if offset_frames > 0 {
                offset_frames.unsigned_abs()
            } else {
                0
            };
            let mut prev_r = sched.camera_frame(1, 0).unwrap();
            assert_eq!(prev_r, right_start);
            let mut slips = Vec::new();
            for n in 1..=FRAMES_45M {
                let (l, r) = (
                    sched.camera_frame(0, n).unwrap(),
                    sched.camera_frame(1, n).unwrap(),
                );
                assert_eq!(l, left_start + n);
                let delta = r - prev_r;
                if delta != 1 {
                    assert_eq!(delta, step);
                    slips.push(n);
                }
                let ideal = right_start as f64 + n as f64 * (1.0 + drift_ppm * 1e-6);
                assert!((r as f64 - ideal).abs() <= 0.5 + 1e-9);
                prev_r = r;
            }
            assert_eq!(slips, expected);
        }

        // Exact half-tie parity for positive and negative clock drift.
        let fast = PairingSchedule::new(&[(30, 1), (30, 1)], FrameSync::new(0, 10_000.0).unwrap())
            .unwrap();
        let slow = PairingSchedule::new(&[(30, 1), (30, 1)], FrameSync::new(0, -10_000.0).unwrap())
            .unwrap();
        assert_eq!(
            (
                fast.camera_frame(1, 50),
                fast.aligned_frame_count(&[1000, 1000])
            ),
            (Some(51), 990)
        );
        assert_eq!(
            (
                slow.camera_frame(1, 50),
                slow.aligned_frame_count(&[1000, 995]),
                slow.aligned_frame_count(&[100, 50])
            ),
            (Some(49), 1000, 51)
        );
        let mono = PairingSchedule::new(&[(30, 1)], FrameSync::new(0, 10_000.0).unwrap()).unwrap();
        let tri = PairingSchedule::new(
            &[(30, 1), (30, 1), (30, 1)],
            FrameSync::new(0, 10_000.0).unwrap(),
        )
        .unwrap();
        assert_eq!(
            (mono.camera_frame(0, 123), tri.camera_frame(1, 123)),
            (Some(123), Some(123))
        );
        assert_eq!(FrameSync::new(0, -0.0).unwrap().drift_ppm().to_bits(), 0);
        assert!(FrameSync::with_offset_us(MAX_SYNC_OFFSET_US + 1).is_err());
        assert!(FrameSync::with_offset_us(-MAX_SYNC_OFFSET_US - 1).is_err());
    }

    #[test]
    fn pairing_schedule_mixed_fps_ratios_phase_drift_overflow_and_counts() {
        // 30 + 60 fps with sub-slow-frame phase (+16_667 us = 1 frame @ 60 fps) locks odd frames.
        let s30_60 = PairingSchedule::new(
            &[(30, 1), (60, 1)],
            FrameSync::with_offset_us(16_667).unwrap(),
        )
        .unwrap();
        assert_eq!(s30_60.output_fps_rational(), Some((30, 1)));
        for n in 0..10 {
            assert_eq!(s30_60.camera_frame(0, n), Some(n));
            assert_eq!(s30_60.camera_frame(1, n), Some(2 * n + 1));
        }

        // Combined single rounding: 7 ms right offset @ 60 fps (0.42 frames) + 1000 ppm at n=50
        // gives 100.52 -> 101 (not 100 from separate rounding).
        let combined =
            PairingSchedule::new(&[(30, 1), (60, 1)], FrameSync::new(7_000, 1_000.0).unwrap())
                .unwrap();
        assert_eq!(combined.camera_frame(1, 50), Some(101));

        // 29.97 + 59.94 fps reduces exactly to 2:1 with zero cumulative drift.
        let ntsc =
            PairingSchedule::new(&[(30_000, 1001), (60_000, 1001)], FrameSync::ZERO).unwrap();
        assert_eq!(ntsc.output_fps_rational(), Some((30_000, 1001)));
        assert_eq!(ntsc.camera_frame(1, 100_000), Some(200_000));

        // 25 + 30 fps periodic nearest-frame sequence [0, 1, 2, 4, 5, 6].
        let pal_ntsc = PairingSchedule::new(&[(25, 1), (30, 1)], FrameSync::ZERO).unwrap();
        let cam1: Vec<_> = (0..6)
            .map(|n| pal_ntsc.camera_frame(1, n).unwrap())
            .collect();
        assert_eq!(cam1, vec![0, 1, 2, 4, 5, 6]);

        // 60 + 30 fps with -1% right drift: 600/299 input frames yield 300 aligned frames.
        let neg_drift =
            PairingSchedule::new(&[(60, 1), (30, 1)], FrameSync::new(0, -10_000.0).unwrap())
                .unwrap();
        assert_eq!(neg_drift.output_fps_rational(), Some((30, 1)));
        assert_eq!(neg_drift.aligned_frame_count(&[600, 299]), 300);

        // 129-bit intermediate stress test: large reduced rationals at 3M frames never overflow.
        let large = PairingSchedule::new(
            &[(30_000_001, 1_000_000), (60_000_003, 1_000_000)],
            FrameSync::new(12_345, 37.7).unwrap(),
        )
        .unwrap();
        let f = large.camera_frame(1, 3_000_000).unwrap();
        let expected =
            ((0.012345_f64 + 3_000_000.0 * (1.0 + 37.7e-6) / 30.000001) * 60.000003).round() as u64;
        assert!(
            (f as i64 - expected as i64).abs() <= 1,
            "f={f}, expected={expected}"
        );

        // 3-camera mixed-FPS (30 + 60 + 30).
        let tri_mixed =
            PairingSchedule::new(&[(30, 1), (60, 1), (30, 1)], FrameSync::ZERO).unwrap();
        assert_eq!(tri_mixed.output_fps_rational(), Some((30, 1)));
        assert_eq!(tri_mixed.aligned_frame_count(&[100, 199, 100]), 100);
        assert_eq!(
            (
                tri_mixed.camera_frame(0, 99),
                tri_mixed.camera_frame(1, 99),
                tri_mixed.camera_frame(2, 99)
            ),
            (Some(99), Some(198), Some(99))
        );

        // Extreme u128 stress: large reduced rates near 2^31 with u64::MAX total never overflow.
        let p = 1u32 << 31;
        let extreme = PairingSchedule::new(&[(p, p + 1), (p + 1, p)], FrameSync::ZERO).unwrap();
        assert_eq!(extreme.aligned_frame_count(&[10, u64::MAX]), 10);

        // Negative drift bringing an overflowing `aligned * rate_num` intermediate back into `u64`.
        let neg_60 =
            PairingSchedule::new(&[(30, 1), (60, 1)], FrameSync::new(0, -10_000.0).unwrap())
                .unwrap();
        assert_eq!(
            neg_60.camera_frame(1, 1u64 << 63),
            Some(18_262_276_632_972_456_100)
        );
        let neg_count = neg_60.aligned_frame_count(&[u64::MAX, u64::MAX]);
        assert!(neg_count > (1u64 << 63));
        assert!(neg_60.camera_frame(1, neg_count - 1).is_some());
        assert!(neg_60.camera_frame(1, neg_count).is_none());

        // Exact decimal millisecond parsing avoids IEEE-754 half-tie drift (e.g. 1024.9995 ms).
        for (raw, expected) in [
            ("0", 0),
            ("-0.0004", 0),
            ("+0.0005", 1),
            ("-0.0005", -1),
            ("1024.9995", 1_025_000),
            ("-1024.9995", -1_025_000),
            ("16.6665", 16_667),
            ("16.666499999", 16_666),
            ("3600000.0004", MAX_SYNC_OFFSET_US),
            ("-3600000.0004", -MAX_SYNC_OFFSET_US),
            ("0000000000000000010.5", 10_500),
        ] {
            assert_eq!(
                FrameSync::parse_offset_ms(raw).unwrap(),
                expected,
                "raw={raw}"
            );
        }
        for bad in [
            "",
            "+",
            "-",
            ".",
            "1.2.3",
            "1e3",
            "NaN",
            "inf",
            "3600000.0005",
            "-3600000.0005",
            "999999999999999",
        ] {
            assert!(FrameSync::parse_offset_ms(bad).is_err(), "bad={bad}");
        }

        // Exact 256-bit wide multiply boundary check: (2^128 - 1)^2 = (2^128 - 2) * 2^128 + 1.
        assert_eq!(mul_u128_wide(u128::MAX, u128::MAX), (u128::MAX - 1, 1));
    }
}
