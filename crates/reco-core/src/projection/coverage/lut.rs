//! Compact, mathematically conservative interior coverage lookup table.
//!
//! Stores per-cell certified safe vertical FOV bounds over a uniform `(yaw, pitch)` grid
//! using exact `SO(3)` frustum inclusion. Every fast-accept guarantees that the entire
//! queried perspective frustum lies strictly inside a previously certified viewport on `S²`,
//! preserving exact zero-black coverage certification while turning interior queries into
//! O(1) lock-free table lookups (~10 ns).

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::{PoseCert, certify_pose_rect_status};
use crate::geometry::RenderPose;
use crate::projection::PreparedInput;

/// Longitude bins covering `[-π, π)` (`2.0°` per cell).
const YAW_BINS: usize = 180;
/// Latitude bins covering `[-π/2, π/2]` (`2.0°` per cell).
const PITCH_BINS: usize = 90;
const CELL_COUNT: usize = YAW_BINS * PITCH_BINS;

const DYAW: f64 = TAU / YAW_BINS as f64;
const DPITCH: f64 = PI / PITCH_BINS as f64;
const HALF_DYAW: f64 = 0.5 * DYAW;
const HALF_DPITCH: f64 = 0.5 * DPITCH;

/// Conservative angular padding added to every cell half-extent to absorb f32/f64 rounding
/// and trig range-reduction noise.
const ANGULAR_PAD_RAD: f64 = 1.0e-3;
/// Multiplicative margin on the required enclosing vertical half-tangent `v0`.
const V0_SAFETY_FACTOR: f64 = 1.002;
/// Maximum `|yaw|` handled by the periodic table; larger values fall back to exact
/// certification so `rem_euclid(TAU)` never diverges from `sin_cos` range reduction.
const MAX_LUT_YAW_RAD: f32 = 1.0e4;

/// Strictly tighter DFS budget used when certifying cell-center enclosures so interior
/// promoted cells stay well clear of `CERTIFY_BUDGET` seam exhaustion.
const LUT_CERT_BUDGET: usize = 256;
/// Extra vertical FOV headroom attempted on lazy cell promotion so gentle zoom-out
/// stays inside the LUT without re-promoting on every frame.
const PROMOTE_HEADROOM_DEG: f32 = 4.0;
/// Upper bound on horizontal half-tangent matching `controller::MAX_HORIZONTAL_HALF_TAN`.
const MAX_HORIZONTAL_HALF_TAN: f64 = 229.181_66;
const MIN_FOV: f32 = 1.0;
const MAX_FOV: f32 = 178.0;
const MAX_PITCH: f32 = std::f32::consts::FRAC_PI_2;
/// Maximum angular radius (radians) over which a single certified seed stamps neighbor cells.
const MAX_STAMP_RADIUS_RAD: f64 = 0.35;

/// Pack `(safe_centideg, fail_centideg)` into one `u32`.
///
/// - Lower 16 bits: `safe_centideg` (`0..=18000`), conservative lower bound in `0.01°` units
///   such that every pose in the cell with `fov_degrees <= safe_centideg * 0.01` is strictly
///   contained in a certified viewport.
/// - Upper 16 bits: `fail_centideg` (`0..=65535`), lowest `0.01°` query at which cell-center
///   promotion failed, avoiding repeated failed promotion attempts near coverage boundaries.
#[inline]
const fn pack_cell(safe: u16, fail: u16) -> u32 {
    (safe as u32) | ((fail as u32) << 16)
}

#[inline]
const fn unpack_cell(packed: u32) -> (u16, u16) {
    ((packed & 0xFFFF) as u16, (packed >> 16) as u16)
}

const EMPTY_CELL: u32 = pack_cell(0, u16::MAX);

/// Exact `SO(3)` rotation chord bound `ε = 2 sin(α / 2)` for zero-roll perspective basis
/// perturbations `|Δyaw| <= dy` and `|Δpitch| <= dp`.
///
/// Because `M(ψ0, φ0)^T M(ψ, φ) = R_x(-φ0) R_y(Δψ) R_x(φ0) R_x(Δφ)` has trace
/// `tr(R_y(Δψ) R_x(Δφ)) = cos(Δψ) + cos(Δφ) + cos(Δψ)cos(Δφ)`, its exact rotation angle
/// satisfies `cos(α / 2) = cos(Δψ / 2) cos(Δφ / 2)` identically for all `φ0`.
#[inline]
fn rotation_chord_bound(dy: f64, dp: f64) -> Option<f64> {
    let dy_pad = dy + ANGULAR_PAD_RAD;
    let dp_pad = dp + ANGULAR_PAD_RAD;
    if dy_pad >= PI || dp_pad >= PI {
        return None;
    }
    let cos_half = (0.5 * dy_pad).cos() * (0.5 * dp_pad).cos();
    let sin_half_sq = (1.0 - cos_half * cos_half).max(0.0);
    Some(2.0 * sin_half_sq.sqrt())
}

/// Minimum certified vertical half-tangent `v0` at a cell center needed to mathematically
/// enclose every ray of any perspective viewport at half-tangent `v` within chord bound `eps`.
#[inline]
fn required_enclosing_v0(v: f64, eps: f64, aspect: f64) -> Option<f64> {
    let l = (1.0 + (1.0 + aspect * aspect) * v * v).sqrt();
    let e = eps * l;
    if !e.is_finite() || e >= 0.92 {
        return None;
    }
    let min_scale = aspect.min(1.0);
    let v0 = ((v + e / min_scale) / (1.0 - e)) * V0_SAFETY_FACTOR;
    v0.is_finite().then_some(v0)
}

/// Largest vertical FOV (degrees) guaranteed to be enclosed by a certified viewport with
/// vertical half-tangent `v0` across all poses within chord bound `eps`.
fn max_safe_fov_deg(v0: f64, eps: f64, aspect: f64) -> f64 {
    if !v0.is_finite() || v0 <= 0.0 || !eps.is_finite() || eps >= 0.92 {
        return 0.0;
    }
    // Check whether even `v = 0` fits inside `v0`.
    let Some(v0_at_zero) = required_enclosing_v0(0.0, eps, aspect) else {
        return 0.0;
    };
    if v0_at_zero >= v0 {
        return 0.0;
    }
    let mut lo = 0.0_f64;
    let mut hi = v0;
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        if required_enclosing_v0(mid, eps, aspect).is_some_and(|req| req <= v0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    2.0 * lo.atan().to_degrees()
}

/// Required certified cell-center vertical FOV (f32 degrees) to enclose every pose in a cell
/// at `target_fov_deg`. Returns `None` if the enclosing frustum exceeds valid perspective bounds.
fn enclosing_center_fov(target_fov_deg: f64, eps_cell: f64, aspect: f64) -> Option<f32> {
    let v = (target_fov_deg * 0.5).to_radians().tan();
    let v0 = required_enclosing_v0(v, eps_cell, aspect)?;
    if v0 * aspect > MAX_HORIZONTAL_HALF_TAN {
        return None;
    }
    let fov0_f64 = 2.0 * v0.atan().to_degrees();
    if !fov0_f64.is_finite() || fov0_f64 > f64::from(MAX_FOV) {
        return None;
    }
    // Round up in f32 so the certified pose's half-tangent is never smaller than `v0`.
    let mut fov0 = fov0_f64 as f32;
    if f64::from(fov0) < fov0_f64 {
        fov0 = fov0.next_up();
    }
    (fov0 <= MAX_FOV
        && (f64::from(fov0) * 0.5).to_radians().tan() * aspect <= MAX_HORIZONTAL_HALF_TAN)
        .then_some(fov0)
}

#[inline]
fn fov_to_safe_centideg(fov_deg: f64) -> u16 {
    if !fov_deg.is_finite() || fov_deg < f64::from(MIN_FOV) {
        return 0;
    }
    (fov_deg.min(f64::from(MAX_FOV)) * 100.0).floor() as u16
}

#[inline]
fn fov_to_query_centideg(fov_deg: f32) -> u16 {
    ((f64::from(fov_deg.clamp(MIN_FOV, MAX_FOV)) * 100.0).ceil() as u16).min(18_000)
}

#[inline]
fn wrap_diff_f64(a: f64, b: f64) -> f64 {
    (a - b + PI).rem_euclid(TAU) - PI
}

/// Lock-free conservative interior coverage lookup table (`~63 KiB`).
pub(crate) struct InteriorCoverageLut {
    aspect: f64,
    eps_cell: f64,
    cells: Box<[AtomicU32]>,
    /// Monotonic counter incremented whenever any cell's `safe_centideg` increases,
    /// allowing downstream caches to detect LUT-driven coverage refinements.
    generation: AtomicU64,
}

impl Clone for InteriorCoverageLut {
    fn clone(&self) -> Self {
        let cells: Vec<AtomicU32> = self
            .cells
            .iter()
            .map(|c| AtomicU32::new(c.load(Ordering::Relaxed)))
            .collect();
        Self {
            aspect: self.aspect,
            eps_cell: self.eps_cell,
            cells: cells.into_boxed_slice(),
            generation: AtomicU64::new(self.generation.load(Ordering::Relaxed)),
        }
    }
}

impl InteriorCoverageLut {
    /// Allocate an empty conservative interior table for `aspect`.
    pub(crate) fn new(aspect: f64) -> Self {
        let eps_cell = rotation_chord_bound(HALF_DYAW, HALF_DPITCH).expect("2° cell bound valid");
        let cells: Vec<AtomicU32> = (0..CELL_COUNT)
            .map(|_| AtomicU32::new(EMPTY_CELL))
            .collect();
        Self {
            aspect,
            eps_cell,
            cells: cells.into_boxed_slice(),
            generation: AtomicU64::new(0),
        }
    }

    /// Monotonic generation incremented whenever any cell's safe FOV bound increases.
    #[inline]
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn memory_bytes(&self) -> usize {
        self.cells.len() * std::mem::size_of::<AtomicU32>()
    }

    #[inline]
    fn cell_coords(yaw: f32, pitch: f32) -> Option<(usize, usize)> {
        if !yaw.is_finite()
            || !pitch.is_finite()
            || yaw.abs() > MAX_LUT_YAW_RAD
            || pitch.abs() > MAX_PITCH
        {
            return None;
        }
        let y_u = (f64::from(yaw) + PI).rem_euclid(TAU) / TAU;
        let iy = ((y_u * YAW_BINS as f64).floor() as usize).min(YAW_BINS - 1);
        let p_u = ((f64::from(pitch) + FRAC_PI_2) / PI).clamp(0.0, 1.0);
        let ip = ((p_u * PITCH_BINS as f64).floor() as usize).min(PITCH_BINS - 1);
        Some((iy, ip))
    }

    #[inline]
    const fn cell_index(iy: usize, ip: usize) -> usize {
        ip * YAW_BINS + iy
    }

    #[inline]
    fn cell_center(iy: usize, ip: usize) -> (f64, f64) {
        (
            -PI + (iy as f64 + 0.5) * DYAW,
            -FRAC_PI_2 + (ip as f64 + 0.5) * DPITCH,
        )
    }

    #[inline]
    fn update_cell_safe(&self, idx: usize, new_safe: u16) {
        if new_safe == 0 {
            return;
        }
        let slot = &self.cells[idx];
        let mut cur = slot.load(Ordering::Relaxed);
        loop {
            let (safe, fail) = unpack_cell(cur);
            if new_safe <= safe {
                return;
            }
            let next = pack_cell(new_safe, fail);
            match slot.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    self.generation.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    fn update_cell_fail(&self, idx: usize, new_fail: u16) {
        let slot = &self.cells[idx];
        let mut cur = slot.load(Ordering::Relaxed);
        loop {
            let (safe, fail) = unpack_cell(cur);
            if new_fail >= fail {
                return;
            }
            let next = pack_cell(safe, new_fail);
            match slot.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    self.generation.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Stamp a certified pose into all grid cells conservatively enclosed within its frustum.
    ///
    /// Uses zero additional `certify_pose_rect_status` calls; safe to call during
    /// `Controller::new` with poses already certified by `compute_cap_and_anchor`.
    pub(crate) fn stamp_certified_pose(&self, pose: RenderPose) {
        if !pose.yaw.is_finite()
            || !pose.pitch.is_finite()
            || !pose.fov_degrees.is_finite()
            || pose.pitch.abs() > MAX_PITCH
            || !(MIN_FOV..=MAX_FOV).contains(&pose.fov_degrees)
            || pose.yaw.abs() > MAX_LUT_YAW_RAD
        {
            return;
        }
        let v0 = (f64::from(pose.fov_degrees) * 0.5).to_radians().tan();
        if !v0.is_finite() || v0 * self.aspect > MAX_HORIZONTAL_HALF_TAN {
            return;
        }
        let Some((cy, cp)) = Self::cell_coords(pose.yaw, pose.pitch) else {
            return;
        };
        let yaw_c = f64::from(pose.yaw);
        let pitch_c = f64::from(pose.pitch);
        // Upper bound on angular radius where even a 1° frustum can stay inside `v0`:
        // `eps / min(1, aspect) < v0 => alpha < 2 asin(min(0.5 * v0 * min(1, aspect), 0.5))`.
        let max_eps = (v0 * self.aspect.min(1.0)).min(0.9);
        let max_radius = (2.0 * (0.5 * max_eps).asin()).min(MAX_STAMP_RADIUS_RAD);
        let ry = ((max_radius / DYAW).ceil() as isize).min((YAW_BINS / 2) as isize);
        let rp = ((max_radius / DPITCH).ceil() as isize).min(PITCH_BINS as isize);

        for dp_i in -rp..=rp {
            let ip_i = cp as isize + dp_i;
            if !(0..PITCH_BINS as isize).contains(&ip_i) {
                continue;
            }
            let ip = ip_i as usize;
            let (_, cell_p) = Self::cell_center(0, ip);
            let max_dp = (cell_p - pitch_c).abs() + HALF_DPITCH;
            if max_dp >= max_radius + DPITCH {
                continue;
            }
            for dy_i in -ry..=ry {
                let iy = (cy as isize + dy_i).rem_euclid(YAW_BINS as isize) as usize;
                let idx = Self::cell_index(iy, ip);
                let (cur_safe, _) = unpack_cell(self.cells[idx].load(Ordering::Relaxed));
                let next_deg = f64::from(cur_safe.saturating_add(1)) * 0.01;
                if cur_safe != 0 && next_deg > f64::from(pose.fov_degrees) {
                    continue;
                }
                let (cell_y, _) = Self::cell_center(iy, ip);
                let max_dy = wrap_diff_f64(cell_y, yaw_c).abs() + HALF_DYAW;
                let Some(eps) = rotation_chord_bound(max_dy, max_dp) else {
                    continue;
                };
                if cur_safe != 0 {
                    let next_v = (next_deg * 0.5).to_radians().tan();
                    if !required_enclosing_v0(next_v, eps, self.aspect).is_some_and(|req| req <= v0)
                    {
                        continue;
                    }
                }
                let safe_deg = max_safe_fov_deg(v0, eps, self.aspect);
                let safe_c = fov_to_safe_centideg(safe_deg);
                if safe_c > cur_safe {
                    self.update_cell_safe(idx, safe_c);
                }
            }
        }
    }

    /// O(1) lock-free conservative interior coverage check.
    ///
    /// Returns `true` only when the entire viewport of `pose` is mathematically guaranteed
    /// to lie strictly inside a previously certified viewport on `S²`. Returns `false` for
    /// near-boundary, high-FOV, or uncached poses (caller falls back to exact certification).
    #[inline]
    pub(crate) fn contains(&self, pose: RenderPose) -> bool {
        if !pose.fov_degrees.is_finite() || !(MIN_FOV..=MAX_FOV).contains(&pose.fov_degrees) {
            return false;
        }
        let Some((iy, ip)) = Self::cell_coords(pose.yaw, pose.pitch) else {
            return false;
        };
        let (safe_c, _) = unpack_cell(self.cells[Self::cell_index(iy, ip)].load(Ordering::Relaxed));
        safe_c != 0 && f64::from(pose.fov_degrees) <= f64::from(safe_c) * 0.01
    }

    /// Promote the cell containing a newly certified interior `pose` by verifying a single
    /// conservative cell-center enclosing viewport at `LUT_CERT_BUDGET`.
    pub(crate) fn try_promote_cell(&self, input: &PreparedInput, cap: f32, pose: RenderPose) {
        if !pose.fov_degrees.is_finite() || !(MIN_FOV..=MAX_FOV).contains(&pose.fov_degrees) {
            return;
        }
        let Some((iy, ip)) = Self::cell_coords(pose.yaw, pose.pitch) else {
            return;
        };
        let idx = Self::cell_index(iy, ip);
        let (safe_c, fail_c) = unpack_cell(self.cells[idx].load(Ordering::Relaxed));
        let query_c = fov_to_query_centideg(pose.fov_degrees);
        if query_c <= safe_c || query_c >= fail_c {
            return;
        }

        let (center_y, center_p) = Self::cell_center(iy, ip);
        let center_yaw = center_y as f32;
        let center_pitch = (center_p as f32).clamp(-MAX_PITCH, MAX_PITCH);

        // Try with modest headroom first so gentle zoom-out remains cached without re-promoting.
        let headroom_fov = (pose.fov_degrees + PROMOTE_HEADROOM_DEG).min(cap);
        let headroom_c = fov_to_safe_centideg(f64::from(headroom_fov));
        if headroom_c > query_c
            && headroom_c < fail_c
            && let Some(fov0) =
                enclosing_center_fov(f64::from(headroom_c) * 0.01, self.eps_cell, self.aspect)
        {
            let center_pose = RenderPose {
                yaw: center_yaw,
                pitch: center_pitch,
                fov_degrees: fov0,
            };
            if certify_pose_rect_status(input, self.aspect, center_pose, LUT_CERT_BUDGET)
                == PoseCert::Covered
            {
                self.update_cell_safe(idx, headroom_c);
                return;
            }
            // Headroom failed; record that ceiling and still try promoting at `pose.fov_degrees`.
            self.update_cell_fail(idx, headroom_c);
        }

        // Fall back to promoting at the queried FOV (rounded up to exact 0.01° so subsequent
        // calls at `pose.fov_degrees` hit immediately).
        if let Some(fov0) =
            enclosing_center_fov(f64::from(query_c) * 0.01, self.eps_cell, self.aspect)
        {
            let center_pose = RenderPose {
                yaw: center_yaw,
                pitch: center_pitch,
                fov_degrees: fov0,
            };
            if certify_pose_rect_status(input, self.aspect, center_pose, LUT_CERT_BUDGET)
                == PoseCert::Covered
            {
                self.update_cell_safe(idx, query_c);
                return;
            }
        }
        self.update_cell_fail(idx, query_c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Calibration, Framing, Lens};
    use crate::projection::coverage::controller::Controller;
    use crate::projection::coverage::{exhaustive, stereo};
    use crate::projection::{
        CameraRig, Cylinder, Equirectangular, Panini, RigCamera, SphericalMap,
    };
    use crate::render::viewport::ViewportSize;

    #[test]
    fn lut_memory_budget_and_so3_chord_bound_hold_everywhere() {
        let lut = InteriorCoverageLut::new(16.0 / 9.0);
        assert!(
            lut.memory_bytes() <= 128 * 1024,
            "LUT footprint {} exceeds 128 KiB",
            lut.memory_bytes()
        );

        let mut seed = 0x5EED_CAFE_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as u32) as f64 / u32::MAX as f64
        };
        for _ in 0..5_000 {
            let yaw0 = (next() - 0.5) * TAU;
            let pitch0 = (next() - 0.5) * (PI - 0.01);
            let dy = (next() - 0.5) * 0.4;
            let dp = (next() - 0.5) * 0.4;
            let eps = rotation_chord_bound(dy.abs(), dp.abs()).unwrap();

            let (r0, u0, f0) = SphericalMap::perspective_basis(yaw0, pitch0);
            let (r1, u1, f1) = SphericalMap::perspective_basis(yaw0 + dy, pitch0 + dp);
            let m0 = nalgebra::Matrix3::from_columns(&[r0, u0, -f0]);
            let m1 = nalgebra::Matrix3::from_columns(&[r1, u1, -f1]);
            let q = m0.transpose() * m1;
            let trace = (q[(0, 0)] + q[(1, 1)] + q[(2, 2)]).clamp(-1.0, 3.0);
            let actual_eps = (3.0 - trace).max(0.0).sqrt();
            assert!(
                actual_eps <= eps,
                "chord bound violated at yaw0={yaw0} pitch0={pitch0} dy={dy} dp={dp}: actual={actual_eps} > bound={eps}"
            );
        }
    }

    #[test]
    fn lut_never_produces_false_positives_across_diverse_calibrations_and_aspects() {
        let mut tilted_kb4 = stereo();
        tilted_kb4.framing.tilt = 20.0_f64.to_radians();
        tilted_kb4.framing.roll = 4.0_f64.to_radians();
        for l in &mut tilted_kb4.lenses {
            l.distortion = [-0.04, 0.008, -0.001, 0.0002];
        }

        let mut neg_roll = stereo();
        neg_roll.framing.tilt = 20.0_f64.to_radians();
        neg_roll.framing.roll = -4.0_f64.to_radians();

        let lens = stereo().lenses[0].clone();
        let wide3 = Calibration::new(
            vec![lens.clone(), lens.clone(), lens],
            CameraRig {
                cameras: vec![
                    RigCamera {
                        rotation: [0.0, -110.0_f64.to_radians(), 0.0],
                        seam_bias_rad: 0.0,
                    },
                    RigCamera {
                        rotation: [0.0, 0.0, 0.0],
                        seam_bias_rad: 0.0,
                    },
                    RigCamera {
                        rotation: [0.0, 110.0_f64.to_radians(), 0.0],
                        seam_bias_rad: 0.0,
                    },
                ],
                blend_width_rad: 0.1,
            },
            Framing::default(),
        );

        let ultra_wide = Calibration::new(
            vec![Lens::fisheye(
                3840, 3840, 400.0, 400.0, 1920.0, 1920.0, [0.0; 4],
            )],
            CameraRig::single(),
            Framing::default(),
        );

        let cyl_270 = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Cylinder::symmetric_deg(270.0, 90.0),
            Framing::default(),
        );
        let cyl_asym = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Cylinder {
                lon_min: -1.5,
                lon_max: 1.5,
                v_min: 0.0,
                v_max: 5.0,
            },
            Framing::default(),
        );
        let equirect = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Equirectangular {
                lon_min: -PI,
                lon_max: PI,
                lat_min: -70.0_f64.to_radians(),
                lat_max: 70.0_f64.to_radians(),
            },
            Framing::default(),
        );
        let panini = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Panini::symmetric(1.0, 140.0, 80.0).unwrap(),
            Framing::default(),
        );

        let cases: &[(&str, Calibration, ViewportSize)] = &[
            (
                "stereo_16x9",
                stereo(),
                ViewportSize {
                    width: 160,
                    height: 90,
                },
            ),
            (
                "stereo_9x16",
                stereo(),
                ViewportSize {
                    width: 90,
                    height: 160,
                },
            ),
            (
                "tilted_kb4_16x9",
                tilted_kb4,
                ViewportSize {
                    width: 160,
                    height: 90,
                },
            ),
            (
                "neg_roll_21x9",
                neg_roll,
                ViewportSize {
                    width: 210,
                    height: 90,
                },
            ),
            (
                "wide3_16x9",
                wide3,
                ViewportSize {
                    width: 160,
                    height: 90,
                },
            ),
            (
                "ultra_wide_1x1",
                ultra_wide,
                ViewportSize {
                    width: 100,
                    height: 100,
                },
            ),
            (
                "cyl_270_16x9",
                cyl_270,
                ViewportSize {
                    width: 160,
                    height: 90,
                },
            ),
            (
                "cyl_asym_16x9",
                cyl_asym,
                ViewportSize {
                    width: 160,
                    height: 90,
                },
            ),
            (
                "equirect_16x9",
                equirect,
                ViewportSize {
                    width: 160,
                    height: 90,
                },
            ),
            (
                "panini_16x9",
                panini,
                ViewportSize {
                    width: 160,
                    height: 90,
                },
            ),
        ];

        let mut seed = 0xC0FE_BABE_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as u32) as f64 / u32::MAX as f64
        };

        let mut total_checked = 0_usize;
        let mut total_lut_hits = 0_usize;

        for (label, cal, size) in cases {
            let ctrl = Controller::new(cal, size).unwrap();
            let cap = ctrl.cap();
            let input = PreparedInput::new(cal);
            let aspect =
                f64::from(size.aspect_ratio()).max(f64::from(size.width) / f64::from(size.height));

            // Warm up lazy cell promotion across random interior + near-boundary poses.
            for _ in 0..200 {
                let pose = RenderPose {
                    yaw: ((next() - 0.5) * TAU) as f32,
                    pitch: ((next() - 0.5) * 2.2) as f32,
                    fov_degrees: (1.0 + next() * f64::from(cap - 1.0)) as f32,
                };
                let _ = ctrl.is_covered_for_test(pose);
            }

            // Exhaustive soundness check over 600 probes (full-sphere + interior/boundary +
            // cell-corner + 2π-wrapped yaw).
            let mut case_hits = 0_usize;
            for i in 0..600 {
                let (yaw, pitch) = if i % 6 == 0 {
                    // Exact cell boundaries & 2π-wrapped yaw.
                    let iy = (next() * YAW_BINS as f64) as usize;
                    let ip = (next() * PITCH_BINS as f64) as usize;
                    (
                        (-PI + iy as f64 * DYAW + if i % 12 == 0 { TAU } else { 0.0 }) as f32,
                        (-FRAC_PI_2 + ip as f64 * DPITCH).clamp(-FRAC_PI_2, FRAC_PI_2) as f32,
                    )
                } else if i % 2 == 0 {
                    // Dense probes around the covered interior & boundary band.
                    (((next() - 0.5) * 2.4) as f32, ((next() - 0.5) * 1.1) as f32)
                } else {
                    (((next() - 0.5) * TAU) as f32, ((next() - 0.5) * 2.4) as f32)
                };
                let fov = (1.0 + next() * f64::from(cap + 5.0)).min(178.0) as f32;
                let pose = RenderPose {
                    yaw,
                    pitch,
                    fov_degrees: fov,
                };
                total_checked += 1;
                if ctrl.lut_contains_for_test(pose) {
                    case_hits += 1;
                    total_lut_hits += 1;
                    assert!(
                        certify_pose_rect_status(&input, aspect, pose, 512) == PoseCert::Covered,
                        "[{label}] LUT false positive vs exact certify_pose_rect_status at {pose:?}"
                    );
                    let maps = cal.surface_maps(size, pose);
                    assert_eq!(
                        exhaustive(&maps, size),
                        0,
                        "[{label}] LUT accepted pose with black pixels: {pose:?}"
                    );
                }
            }
            assert!(
                case_hits > 0,
                "[{label}] LUT recorded zero hits across 600 probes (test vacuous)"
            );
        }

        // Verify antipode & multi-camera interior holes are NEVER accepted by the LUT.
        let lr_lens = Lens::fisheye(1000, 1000, 900.0, 500.0, 500.0, 500.0, [0.0; 4]);
        let tb_lens = Lens::fisheye(1000, 1000, 500.0, 900.0, 500.0, 500.0, [0.0; 4]);
        let ring = Calibration::new(
            vec![lr_lens.clone(), lr_lens, tb_lens.clone(), tb_lens],
            CameraRig {
                cameras: vec![
                    RigCamera {
                        rotation: [0.0, -0.62, 0.0],
                        seam_bias_rad: 0.0,
                    },
                    RigCamera {
                        rotation: [0.0, 0.62, 0.0],
                        seam_bias_rad: 0.0,
                    },
                    RigCamera {
                        rotation: [0.62, 0.0, 0.0],
                        seam_bias_rad: 0.0,
                    },
                    RigCamera {
                        rotation: [-0.62, 0.0, 0.0],
                        seam_bias_rad: 0.0,
                    },
                ],
                blend_width_rad: 0.0,
            },
            Framing::default(),
        );
        let sq = ViewportSize {
            width: 120,
            height: 120,
        };
        if let Ok(ring_ctrl) = Controller::new(&ring, &sq) {
            let hole_pose = RenderPose {
                yaw: 0.12,
                pitch: 0.12,
                fov_degrees: 50.0,
            };
            assert!(
                !ring_ctrl.lut_contains_for_test(hole_pose)
                    && !ring_ctrl.is_covered_for_test(hole_pose),
                "LUT must never accept 4-camera interior hole"
            );
        }

        assert!(
            total_checked == cases.len() * 600 && total_lut_hits >= 400,
            "checked={total_checked}, lut_hits={total_lut_hits}"
        );
    }
}
