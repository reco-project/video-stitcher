//! Unified 15-parameter bounded direct-image fitting via `basin::Trf`.
//!
//! All calibration modes (placement-only, blind, mixed, and supplied-profile trim)
//! share a single fixed-size `N = 15` parameterization:
//! - `[0..3]`: SO(3) rig placement `[d_sep, d_pitch1, d_roll1]`
//! - `[3..9]`: camera 0 optics `[ln_f, k1, k2, k3, k4, cy/dim]`
//! - `[9..15]`: camera 1 optics `[ln_f, k1, k2, k3, k4, cy/dim]`
//!
//! Fixed parameters are encoded in [`SolveSpec`] as equal bounds (`lower[i] == upper[i] == 0.0`).
//! Internally, `Model` masks fixed coordinates to `spec.lower[i]`, returns zero Jacobian columns
//! without evaluating them, and passes open interior dummy bounds `(-1.0, 1.0)` to `basin::Trf`
//! so its Coleman-Li scaling always satisfies strict `l < u`. Sensor-domain feasibility is
//! enforced by a smooth $C^1$ interior quadratic cushion (`SENSOR_CUSHION = 0.01`) combined with
//! `NaN` trial-step rejection so `basin::Trf` contracts its trust region rather than leaving the
//! valid optical domain.

use super::kernel::Stage;
use crate::field_corners::{solver_residual_count, solver_residuals};
use basin::{
    BoxConstraints, CostFunction, DenseMatrix, Executor, Jacobian, Residual, RobustLeastSquares,
    SoftL1Loss, TerminationReason, Trf,
};
use rayon::prelude::*;
use reco_core::calibration::{Calibration, FieldCorners};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub(super) const PLACEMENT: usize = 3;
pub(super) const OPTICS_PER_CAM: usize = 6;
pub(super) const N: usize = PLACEMENT + 2 * OPTICS_PER_CAM;

pub(super) const SCALE: [f64; PLACEMENT] = [0.08, 0.06, 0.06];
// [ln_f, k1, k2, k3, k4, cy/dim]
const OPTICS_SCALE: [f64; OPTICS_PER_CAM] = [0.2, 0.1, 0.1, 0.07, 0.028, 0.02];
const SYMMETRY_PRIOR_WEIGHT: f64 = 0.045;
const SENSOR_CUSHION: f64 = 0.01;
const SENSOR_CUSHION_WEIGHT: f64 = 400.0;
const PINCUSHION_ANGLES: [f64; 5] = [0.25, 0.55, 0.85, 1.05, 1.25];
const PINCUSHION_SLACK: f64 = 0.01;
const PINCUSHION_BARRIER_WEIGHT: f64 = 400.0;
const PINCUSHION_TERMS_PER_CAM: usize = PINCUSHION_ANGLES.len();
const FIELD_ORTHO_WEIGHT: f64 = 2.0;
const FIELD_TOUCHLINE_WEIGHT: f64 = 3.0;
const SEPARATION_RAD: [f64; 2] = [0.10, 2.90];

/// Cancellation and deadline handle shared across all calibration stages.
pub(crate) struct Control<'a> {
    pub(crate) interrupted: &'a AtomicBool,
    pub(crate) deadline: Instant,
}

impl Control<'_> {
    pub(crate) fn remaining(&self) -> Result<Duration, String> {
        self.check()?;
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or_else(|| "calibration time limit reached".into())
    }

    pub(crate) fn check(&self) -> Result<(), String> {
        if self.interrupted.load(Ordering::Relaxed) {
            Err("calibration cancelled".into())
        } else if Instant::now() >= self.deadline {
            Err("calibration time limit reached".into())
        } else {
            Ok(())
        }
    }
}

/// Regularization regime for [`SolveSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PriorMode {
    /// Only rig placement `[0..3]` is free; all 12 optical parameters are fixed.
    PlacementOnly,
    /// Full optical estimation (blind or mixed single-supplied-lens) with symmetry prior.
    Blind,
    /// Bounded per-camera `(fx, k1, cy)` trim around supplied profiles with orthogonal
    /// common-mode / differential priors and locked `k2..k4`.
    SuppliedTrim,
}

/// Complete specification for a unified 15-parameter `Trf` solve.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SolveSpec {
    pub(crate) lower: [f64; N],
    pub(crate) upper: [f64; N],
    pub(crate) mode: PriorMode,
    pub(crate) budget: u64,
    pub(crate) tolerance: f64,
    pub(crate) difference_step: f64,
}

impl SolveSpec {
    fn base_bounds(seed: &Calibration) -> Result<([f64; N], [f64; N]), String> {
        let rig = seed
            .projection
            .camera_rig()
            .filter(|r| r.cameras.len() == 2)
            .ok_or("expected two-camera CameraRig calibration")?;
        let sep = rig
            .dual_yaw_separation_rad()
            .ok_or("expected two-camera CameraRig calibration")?;
        let mut lower = [0.0_f64; N];
        let mut upper = [0.0_f64; N];
        for i in 0..PLACEMENT {
            lower[i] = -8.0;
            upper[i] = 8.0;
        }
        lower[0] = lower[0].max((SEPARATION_RAD[0] - sep) / SCALE[0]);
        upper[0] = upper[0].min((SEPARATION_RAD[1] - sep) / SCALE[0]);
        if lower[0] > 0.0 && lower[0] <= 1e-9 {
            lower[0] = 0.0;
        }
        if upper[0] < 0.0 && upper[0] >= -1e-9 {
            upper[0] = 0.0;
        }
        if lower[0] >= upper[0] || lower[0] > 0.0 || upper[0] < 0.0 {
            return Err("empty bounds or infeasible seed".into());
        }
        Ok((lower, upper))
    }

    /// Optimize only the 3 SO(3) rig placement parameters; lock all 12 optical parameters.
    pub(crate) fn placement_only(seed: &Calibration) -> Result<Self, String> {
        let (lower, upper) = Self::base_bounds(seed)?;
        Ok(Self {
            lower,
            upper,
            mode: PriorMode::PlacementOnly,
            budget: 100,
            tolerance: 1e-5,
            difference_step: 0.00002,
        })
    }

    /// Optimize placement plus free optical parameters per camera (`free_optics`).
    pub(crate) fn blind(seed: &Calibration, free_optics: [bool; 2]) -> Result<Self, String> {
        if free_optics == [false, false] {
            return Self::placement_only(seed);
        }
        let (mut lower, mut upper) = Self::base_bounds(seed)?;
        for (cam, free) in free_optics.into_iter().enumerate() {
            if free {
                let base = PLACEMENT + cam * OPTICS_PER_CAM;
                for slot in 0..OPTICS_PER_CAM {
                    lower[base + slot] = -3.0;
                    upper[base + slot] = 3.0;
                }
            }
        }
        Ok(Self {
            lower,
            upper,
            mode: PriorMode::Blind,
            budget: 100,
            tolerance: 1e-5,
            difference_step: 0.00002,
        })
    }

    /// Bounded per-camera trim around supplied profiles: `fx ±5%`, `k1 ±0.05`, `cy ±3%`,
    /// with `k2..k4` locked (`lower == upper == 0.0`).
    pub(crate) fn supplied_trim(seed: &Calibration) -> Result<Self, String> {
        let (mut lower, mut upper) = Self::base_bounds(seed)?;
        // Scaled by OPTICS_SCALE = [0.2, 0.1, 0.1, 0.07, 0.028, 0.02]:
        //   fx ±5%   => [ln(0.95), ln(1.05)] / 0.20 (asymmetric in log space -> exact ±5%)
        //   k1 ±0.05 => ±0.05 / 0.10 = ±0.50
        //   k2..k4   => 0.0 (locked)
        //   cy ±3%   => ±0.03 / 0.02 = ±1.50
        let fx_lo = 0.95_f64.ln() / OPTICS_SCALE[0];
        let fx_hi = 1.05_f64.ln() / OPTICS_SCALE[0];
        let trim_lower: [f64; OPTICS_PER_CAM] = [fx_lo, -0.50, 0.0, 0.0, 0.0, -1.50];
        let trim_upper: [f64; OPTICS_PER_CAM] = [fx_hi, 0.50, 0.0, 0.0, 0.0, 1.50];
        for cam in 0..2 {
            let base = PLACEMENT + cam * OPTICS_PER_CAM;
            lower[base..base + OPTICS_PER_CAM].copy_from_slice(&trim_lower);
            upper[base..base + OPTICS_PER_CAM].copy_from_slice(&trim_upper);
        }
        Ok(Self {
            lower,
            upper,
            mode: PriorMode::SuppliedTrim,
            budget: 200,
            tolerance: 1e-5,
            difference_step: 0.00002,
        })
    }

    #[inline]
    pub(crate) fn is_fixed(&self, i: usize) -> bool {
        self.lower[i] == self.upper[i]
    }

    #[inline]
    pub(crate) fn cam_has_free_optics(&self, cam: usize) -> bool {
        let base = PLACEMENT + cam * OPTICS_PER_CAM;
        (base..base + OPTICS_PER_CAM).any(|i| !self.is_fixed(i))
    }

    #[inline]
    pub(crate) fn has_free_optics(&self) -> bool {
        self.cam_has_free_optics(0) || self.cam_has_free_optics(1)
    }
}

/// Apply a 15-element scaled parameter delta `x` to `seed`.
///
/// Exact zero entries leave the corresponding lens fields bit-for-bit untouched.
pub(crate) fn decode_parameters(seed: &Calibration, x: &[f64]) -> Result<Calibration, String> {
    if x.len() != N || x.iter().any(|v| !v.is_finite()) {
        return Err("invalid parameter vector".into());
    }
    let mut calibration = seed.clone();
    let rig = calibration
        .projection
        .camera_rig_mut()
        .filter(|r| r.cameras.len() == 2)
        .ok_or("expected two-camera CameraRig calibration")?;
    let d_sep = x[0] * SCALE[0];
    rig.cameras[0].apply_so3_delta(0.0, -0.5 * d_sep, 0.0);
    rig.cameras[1].apply_so3_delta(x[1] * SCALE[1], 0.5 * d_sep, x[2] * SCALE[2]);
    for (camera, lens) in calibration.lenses.iter_mut().enumerate() {
        let offset = PLACEMENT + camera * OPTICS_PER_CAM;
        if x[offset] != 0.0 {
            let factor = (x[offset] * OPTICS_SCALE[0]).exp();
            lens.fx *= factor;
            lens.fy *= factor;
        }
        for i in 0..4 {
            if x[offset + 1 + i] != 0.0 {
                lens.distortion[i] += x[offset + 1 + i] * OPTICS_SCALE[1 + i];
            }
        }
        if x[offset + 5] != 0.0 {
            let dim = f64::from(lens.width.max(lens.height));
            lens.cy += x[offset + 5] * OPTICS_SCALE[5] * dim;
        }
    }
    Ok(calibration)
}

pub(crate) fn sensor_margin(calibration: &Calibration) -> Result<f64, String> {
    Ok(sensor_margins(calibration)?
        .into_iter()
        .fold(f64::INFINITY, f64::min))
}

fn sensor_margins(calibration: &Calibration) -> Result<[f64; 2], String> {
    let [left, right] = calibration.lenses.as_slice() else {
        return Err("expected two optical models".into());
    };
    let margins = [left, right].map(reco_core::lens::sensor_domain_margin);
    if margins.iter().all(|m| m.is_finite()) {
        Ok(margins)
    } else {
        Err("nonfinite optical domain".into())
    }
}

fn pincushion_excess(distortion: &[f64; 4], t: f64) -> f64 {
    let [k1, k2, k3, k4] = *distortion;
    let t2 = t * t;
    let td = t * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
    ((td - t.tan()) / (t * t2) - PINCUSHION_SLACK).max(0.0)
}

struct Model<'a> {
    seed: Calibration,
    stage: &'a Stage,
    pool: &'a rayon::ThreadPool,
    control: &'a Control<'a>,
    spec: SolveSpec,
    field_corners: Option<&'a FieldCorners>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    pincushion_baseline: [[f64; PINCUSHION_TERMS_PER_CAM]; 2],
    residuals: AtomicUsize,
    jacobians: AtomicUsize,
    derivative_nanos: AtomicU64,
}

impl<'a> Model<'a> {
    fn new(
        seed: Calibration,
        stage: &'a Stage,
        pool: &'a rayon::ThreadPool,
        spec: SolveSpec,
        field_corners: Option<&'a FieldCorners>,
        control: &'a Control<'a>,
    ) -> Result<Self, String> {
        control.check()?;
        seed.validate().map_err(|e| e.to_string())?;
        if seed.lenses.len() != 2
            || seed
                .projection
                .camera_rig()
                .is_none_or(|r| r.cameras.len() != 2)
        {
            return Err("calibration requires a two-source CameraRig".into());
        }
        if stage.output_len() > 100_000 {
            return Err("excessive native model".into());
        }
        if sensor_margin(&seed)? < 0.0 {
            return Err("seed optics do not cover both sensors".into());
        }
        let mut pincushion_baseline = [[0.0_f64; PINCUSHION_TERMS_PER_CAM]; 2];
        if spec.mode == PriorMode::SuppliedTrim {
            for (cam, lens) in seed.lenses.iter().enumerate() {
                let scaled = lens.distortion.map(|k| k * f64::from(lens.correction));
                for (ai, &t) in PINCUSHION_ANGLES.iter().enumerate() {
                    pincushion_baseline[cam][ai] = pincushion_excess(&scaled, t);
                }
            }
        }
        // `basin::Trf` requires strict `lower[i] < upper[i]` for Coleman-Li interior projection.
        // Give fixed coordinates open interior dummy bounds around `spec.lower[i]` while
        // `decode_masked`, `columns`, and `final_x` keep them strictly fixed at `spec.lower[i]`.
        let mut lower = Vec::with_capacity(N);
        let mut upper = Vec::with_capacity(N);
        for i in 0..N {
            if spec.is_fixed(i) {
                lower.push(spec.lower[i] - 1.0);
                upper.push(spec.lower[i] + 1.0);
            } else {
                lower.push(spec.lower[i]);
                upper.push(spec.upper[i]);
            }
        }
        Ok(Self {
            seed,
            stage,
            pool,
            control,
            spec,
            field_corners,
            lower,
            upper,
            pincushion_baseline,
            residuals: AtomicUsize::new(0),
            jacobians: AtomicUsize::new(0),
            derivative_nanos: AtomicU64::new(0),
        })
    }

    fn has_symmetry_prior(&self) -> bool {
        self.spec.mode == PriorMode::Blind
            && self.spec.cam_has_free_optics(0)
            && self.spec.cam_has_free_optics(1)
            && self.seed.lenses[0].width == self.seed.lenses[1].width
            && self.seed.lenses[0].height == self.seed.lenses[1].height
    }

    fn has_pincushion_barrier(&self) -> bool {
        self.spec.has_free_optics()
    }

    fn has_field_corners(&self) -> bool {
        self.spec.mode == PriorMode::Blind
            && self
                .field_corners
                .is_some_and(|fc| solver_residual_count(fc) > 0)
    }

    fn regularizers_per_frame(&self) -> usize {
        let prior_terms = match self.spec.mode {
            PriorMode::PlacementOnly => PLACEMENT,
            PriorMode::SuppliedTrim => PLACEMENT + 6,
            PriorMode::Blind => N,
        };
        prior_terms
            + if self.has_symmetry_prior() {
                OPTICS_PER_CAM
            } else {
                0
            }
            + if self.has_pincushion_barrier() {
                2 * PINCUSHION_TERMS_PER_CAM
            } else {
                0
            }
            + if self.spec.has_free_optics() { 2 } else { 0 }
            + if self.has_field_corners() {
                self.field_corners.map_or(0, solver_residual_count)
            } else {
                0
            }
    }

    fn residual_len(&self) -> usize {
        self.stage.output_len() + self.stage.frame_count() * self.regularizers_per_frame()
    }

    fn decode_masked(&self, x: &[f64]) -> Result<Calibration, String> {
        if x.len() != N {
            return Err("invalid parameter vector".into());
        }
        let mut masked = [0.0_f64; N];
        for (i, slot) in masked.iter_mut().enumerate() {
            *slot = if self.spec.is_fixed(i) {
                self.spec.lower[i]
            } else {
                x[i]
            };
        }
        decode_parameters(&self.seed, &masked)
    }

    fn values(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        self.control.check()?;
        self.residuals.fetch_add(1, Ordering::Relaxed);
        let cal = self.decode_masked(x)?;
        let free_optics = self.spec.has_free_optics();
        let margins = if free_optics {
            let m = sensor_margins(&cal)?;
            if m[0] < 0.0 || m[1] < 0.0 {
                // Returning NaN signals an infeasible trial step so basin::Trf immediately
                // contracts the trust-region radius instead of leaving the sensor domain.
                return Ok(vec![f64::NAN; self.residual_len()]);
            }
            Some(m)
        } else {
            None
        };

        let field_terms = if self.has_field_corners() {
            let fc = self.field_corners.expect("checked in has_field_corners");
            let Some(terms) = solver_residuals(&cal, fc)? else {
                return Ok(vec![f64::NAN; self.residual_len()]);
            };
            Some(terms)
        } else {
            None
        };

        let mut values = Vec::with_capacity(self.residual_len());
        self.stage
            .residual_checked(&cal, &mut values, || self.control.check())?;
        let frames = self.stage.frame_count();
        let scale = (values.len() as f64 / frames as f64).sqrt();

        let cushion = margins.map(|m| {
            let w = SENSOR_CUSHION_WEIGHT * scale;
            std::array::from_fn::<_, 2, _>(|cam| {
                if self.spec.cam_has_free_optics(cam) {
                    let deficit = (SENSOR_CUSHION - m[cam]).max(0.0);
                    deficit * deficit * w
                } else {
                    0.0
                }
            })
        });

        let sym = self.has_symmetry_prior().then(|| {
            let [l0, l1] = [&cal.lenses[0], &cal.lenses[1]];
            let dim = f64::from(l0.width.max(l0.height));
            let w = SYMMETRY_PRIOR_WEIGHT * scale;
            [
                ((l0.fx / l1.fx).ln() / OPTICS_SCALE[0]) * w,
                ((l0.distortion[0] - l1.distortion[0]) / OPTICS_SCALE[1]) * w,
                ((l0.distortion[1] - l1.distortion[1]) / OPTICS_SCALE[2]) * w,
                ((l0.distortion[2] - l1.distortion[2]) / OPTICS_SCALE[3]) * w,
                ((l0.distortion[3] - l1.distortion[3]) / OPTICS_SCALE[4]) * w,
                (((l0.cy - l1.cy) / dim) / OPTICS_SCALE[5]) * w,
            ]
        });

        let pincushion = self.has_pincushion_barrier().then(|| {
            let mut out = [0.0_f64; 2 * PINCUSHION_TERMS_PER_CAM];
            let w = PINCUSHION_BARRIER_WEIGHT * scale;
            for (cam, lens) in cal.lenses.iter().enumerate() {
                if !self.spec.cam_has_free_optics(cam) {
                    continue;
                }
                let base = cam * PINCUSHION_TERMS_PER_CAM;
                let scaled = lens.distortion.map(|k| k * f64::from(lens.correction));
                for (ai, &t) in PINCUSHION_ANGLES.iter().enumerate() {
                    let excess = (pincushion_excess(&scaled, t)
                        - self.pincushion_baseline[cam][ai])
                        .max(0.0);
                    out[base + ai] = excess * excess * w;
                }
            }
            out
        });

        for _ in 0..frames {
            match self.spec.mode {
                PriorMode::PlacementOnly => {
                    values.extend([
                        x[0] * 0.002 * scale,
                        x[1] * 0.002 * scale,
                        x[2] * 0.002 * scale,
                    ]);
                }
                PriorMode::SuppliedTrim => {
                    let [fx0, k10, cy0] = [x[3], x[4], x[8]];
                    let [fx1, k11, cy1] = [x[9], x[10], x[14]];
                    values.extend([
                        x[0] * 0.002 * scale,
                        x[1] * 0.002 * scale,
                        x[2] * 0.002 * scale,
                        0.5 * (fx0 + fx1) * 0.03 * scale,
                        0.5 * (fx0 - fx1) * 0.015 * scale,
                        0.5 * (k10 + k11) * 0.06 * scale,
                        0.5 * (k10 - k11) * 0.03 * scale,
                        0.5 * (cy0 + cy1) * 0.045 * scale,
                        0.5 * (cy0 - cy1) * 0.004 * scale,
                    ]);
                }
                PriorMode::Blind => {
                    values.extend(x.iter().enumerate().map(|(i, &val)| {
                        if i < PLACEMENT {
                            return val * 0.002 * scale;
                        }
                        if self.spec.is_fixed(i) {
                            return 0.0;
                        }
                        let cam = (i - PLACEMENT) / OPTICS_PER_CAM;
                        let slot = (i - PLACEMENT) % OPTICS_PER_CAM;
                        match slot {
                            4 => (cal.lenses[cam].distortion[3] / OPTICS_SCALE[4]) * 0.012 * scale,
                            5 => val * 0.012 * scale,
                            _ => val * 0.005 * scale,
                        }
                    }));
                }
            }
            if let Some(sym) = sym {
                values.extend(sym);
            }
            if let Some(pincushion) = pincushion {
                values.extend(pincushion);
            }
            if let Some(cushion) = cushion {
                values.extend(cushion);
            }
            if let Some([ortho, far_bow, near_bow]) = field_terms {
                if let Some(o) = ortho {
                    values.push(o * FIELD_ORTHO_WEIGHT * scale);
                }
                if let Some(f) = far_bow {
                    values.push(f * FIELD_TOUCHLINE_WEIGHT * scale);
                }
                if let Some(n) = near_bow {
                    values.push(n * FIELD_TOUCHLINE_WEIGHT * scale);
                }
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite residual".into());
        }
        Ok(values)
    }

    fn columns(&self, x: &[f64]) -> Result<Vec<Vec<f64>>, String> {
        let started = Instant::now();
        self.jacobians.fetch_add(1, Ordering::Relaxed);
        let residual_len = self.residual_len();
        let center = if self.spec.has_free_optics() {
            Some(self.values(x)?)
        } else {
            None
        };
        let result = self.pool.install(|| {
            (0..N)
                .into_par_iter()
                .map(|i| {
                    if self.spec.is_fixed(i) {
                        self.control.check()?;
                        return Ok(vec![0.0; residual_len]);
                    }
                    let mut h = self.spec.difference_step;
                    for _ in 0..5 {
                        let (mut hi, mut lo) = (x.to_vec(), x.to_vec());
                        hi[i] = (x[i] + h).min(self.upper[i]);
                        lo[i] = (x[i] - h).max(self.lower[i]);
                        let a = self.values(&hi)?;
                        let b = self.values(&lo)?;
                        let a_ok = a.iter().all(|v| v.is_finite());
                        let b_ok = b.iter().all(|v| v.is_finite());
                        if a_ok && b_ok {
                            let delta = hi[i] - lo[i];
                            if delta > 0.0 {
                                return Ok(a
                                    .iter()
                                    .zip(&b)
                                    .map(|(a, b)| (a - b) / delta)
                                    .collect());
                            }
                        } else if let Some(ref c) = center {
                            if a_ok && hi[i] > x[i] {
                                let d = hi[i] - x[i];
                                return Ok(a.iter().zip(c).map(|(a, c)| (a - c) / d).collect());
                            }
                            if b_ok && x[i] > lo[i] {
                                let d = x[i] - lo[i];
                                return Ok(c.iter().zip(&b).map(|(c, b)| (c - b) / d).collect());
                            }
                        }
                        h *= 0.25;
                    }
                    Ok(vec![0.0; residual_len])
                })
                .collect()
        });
        self.derivative_nanos
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        result
    }
}

impl CostFunction for &Model<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = String;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, String> {
        Ok(self.values(x)?.iter().map(|v| v * v * 0.5).sum())
    }
}
impl Residual for &Model<'_> {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = String;
    fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, String> {
        self.values(x)
    }
}
impl Jacobian for &Model<'_> {
    type Jacobian = DenseMatrix;
    fn jacobian(&self, x: &Vec<f64>) -> Result<DenseMatrix, String> {
        let columns = self.columns(x)?;
        Ok(DenseMatrix::from_fn(
            columns[0].len(),
            columns.len(),
            |i, j| columns[j][i],
        ))
    }
}
impl BoxConstraints for &Model<'_> {
    fn lower(&self) -> &Vec<f64> {
        &self.lower
    }
    fn upper(&self) -> &Vec<f64> {
        &self.upper
    }
}

#[derive(Debug)]
pub(crate) struct Solution {
    pub(crate) calibration: Calibration,
    pub(crate) x: Vec<f64>,
    pub(crate) cost: f64,
    pub(crate) status: String,
    pub(crate) success: bool,
    pub(crate) iterations: u64,
    pub(crate) elapsed: Duration,
    pub(crate) margin: f64,
    pub(crate) residuals: usize,
    pub(crate) jacobians: usize,
    pub(crate) derivative_elapsed: Duration,
}

/// Solve a prepared photometric stage using unified 15-parameter `basin::Trf`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_native(
    seed: Calibration,
    mut x: Vec<f64>,
    spec: SolveSpec,
    stage: &Stage,
    field_corners: Option<&FieldCorners>,
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
) -> Result<Solution, String> {
    control.check()?;
    if x.len() != N {
        return Err("invalid parameter vector".into());
    }
    if !(1..=1000).contains(&spec.budget) {
        return Err("invalid solver budget".into());
    }
    if !spec.tolerance.is_finite() || !(1e-9..=1e-3).contains(&spec.tolerance) {
        return Err("invalid tolerance".into());
    }
    if !spec.difference_step.is_finite() || !(0.000002..=0.01).contains(&spec.difference_step) {
        return Err("invalid numerical difference step".into());
    }
    let model = Model::new(seed, stage, pool, spec, field_corners, control)?;
    if x.iter()
        .zip(&spec.lower)
        .zip(&spec.upper)
        .any(|((&v, &lo), &hi)| !v.is_finite() || v < lo - 1e-9 || v > hi + 1e-9)
    {
        return Err("initial parameters outside bounds".into());
    }
    for ((v, &lo), &hi) in x.iter_mut().zip(&spec.lower).zip(&spec.upper) {
        *v = v.clamp(lo, hi);
    }
    let init_cal = decode_parameters(&model.seed, &x)?;
    if sensor_margin(&init_cal)? < 0.0 {
        return Err("initial optics do not cover both sensors".into());
    }
    if model.has_field_corners() {
        let fc = model.field_corners.expect("checked in has_field_corners");
        if solver_residuals(&init_cal, fc)?.is_none() {
            return Err(
                "field corners are not valid on the coarse overlap alignment (check corner order [far_left, far_right, near_right, near_left] and camera indices)".into(),
            );
        }
    }
    let started = Instant::now();
    let problem = RobustLeastSquares::new(&model, SoftL1Loss).with_scale(0.3);
    let solver = Trf::new()
        .with_absolute_scaled_gradient_tolerance(spec.tolerance)
        .with_relative_cost_change_tolerance(spec.tolerance)
        .with_relative_step_tolerance(spec.tolerance);
    let result = Executor::from_start(problem, solver, x)
        .max_iter(spec.budget)
        .max_time(control.remaining()?)
        .run()?;
    let success = matches!(
        result.reason,
        TerminationReason::SolverConverged
            | TerminationReason::RelativeCostTolerance
            | TerminationReason::RelativeParamTolerance
            | TerminationReason::GradientTolerance
            | TerminationReason::ProjectedGradientTolerance
    );
    control.check()?;
    let mut final_x = result.param().clone();
    for (i, val) in final_x.iter_mut().enumerate().take(N) {
        if spec.is_fixed(i) {
            *val = spec.lower[i];
        }
    }
    let calibration = decode_parameters(&model.seed, &final_x)?;
    let margin = sensor_margin(&calibration)?;
    let solution = Solution {
        calibration,
        margin,
        x: final_x,
        cost: result.cost(),
        status: format!("{:?}", result.reason),
        success,
        iterations: result.iter(),
        elapsed: started.elapsed(),
        residuals: model.residuals.load(Ordering::Relaxed),
        jacobians: model.jacobians.load(Ordering::Relaxed),
        derivative_elapsed: Duration::from_nanos(model.derivative_nanos.load(Ordering::Relaxed)),
    };
    log::debug!(
        "Direct fit {:?}: {} iterations, {} residuals, {} Jacobians, {:.3}s (derivatives {:.3}s), cost={}, sensor_margin={:.6e}, status={}",
        spec.mode,
        solution.iterations,
        solution.residuals,
        solution.jacobians,
        solution.elapsed.as_secs_f64(),
        solution.derivative_elapsed.as_secs_f64(),
        solution.cost,
        solution.margin,
        solution.status
    );
    Ok(solution)
}

/// Pure photometric Soft-L1 mean cost (excluding priors and penalties)
/// plus count of out-of-bounds patches on `stage`.
pub(crate) fn photometric_soft_l1_cost(
    stage: &Stage,
    cal: &Calibration,
    check: impl Fn() -> Result<(), String>,
) -> Result<(f64, usize), String> {
    let mut values = Vec::new();
    let lost = stage.residual_checked(cal, &mut values, check)?;
    if values.is_empty() {
        return Ok((f64::INFINITY, lost));
    }
    let sum: f64 = values
        .iter()
        .map(|&r| 0.09 * ((1.0 + (r / 0.3).powi(2)).sqrt() - 1.0))
        .sum();
    Ok((sum / values.len() as f64, lost))
}

#[cfg(test)]
#[path = "solver_tests.rs"]
mod tests;
