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
use crate::projection::{PreparedInput, SphericalMap};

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

/// Exact 4-corner perspective cone inclusion + uncovered witness ray cache for `Controller::advance`.
///
/// - **Certified frustum grid (`1° × 1°`, `2048` slots ≈ `160 KiB`):** stores precomputed
///   max-FOV certified perspective cones `(fwd, r / ((1-ε)h), u / ((1-ε)v))`. Checking a query
///   pose's 4 corner rays against the 3×3 spatial neighborhood proves exact frustum inclusion on
///   `S²` in ~50 ns with zero `SO(3)` chord-bound over-approximation and zero false positives.
/// - **Uncovered witness ring (`64` unit rays ≈ `1.5 KiB`):** stores concrete unit world rays
///   proven uncovered (`!input.covers_ray(w)`). Any query whose frustum strictly contains a
///   witness ray is proven uncovered in ~50 ns with zero DFS work.
const FRUSTUM_YAW_BINS: usize = 360;
const FRUSTUM_PITCH_BINS: usize = 180;
const FRUSTUM_CACHE_SLOTS: usize = 2048;
const FRUSTUM_TAG_OCCUPIED: u32 = 1 << 31;
const WITNESS_RING_CAP: usize = 128;
/// Relative inward shrink applied to cached certified frustums (`1e-6`) to absorb `f64` dot-product
/// rounding while preserving sub-millipixel reach.
const FRUSTUM_INCLUDE_SHRINK: f64 = 1.0 - 1.0e-6;
/// Relative inward shrink applied for exact (non-margin) witness checks (`1e-5`), ensuring a
/// witness ray lies strictly inside the queried viewport before rejecting it.
const WITNESS_STRICT_SHRINK: f64 = 1.0 - 1.0e-5;
/// Relative outward margin applied on fast-path witness checks (`~0.5%`, ~2–3 px at 1080p) so
/// dynamic motion rides slightly inside known black rims while exact fallback still handles
/// recovery when already parked inside the margin.
const WITNESS_MARGIN_SCALE: f64 = 1.0 + 5.0e-3;
/// Conservative additive rounding guard (`1e-12 * ||d||_1`, >100× `f64` dot-product & basis error)
/// preventing catastrophic cancellation at extreme aspect ratios or large yaw values.
const DOT_ABS_PAD_FACTOR: f64 = 1.0e-12;
/// Cosine threshold (`cos(0.5°)`) for deduplicating nearby rim witness rays.
const WITNESS_DEDUP_COS: f64 = 0.999_961_9;

#[derive(Clone, Copy)]
struct CachedFrustum {
    tag: u32,
    fov: f32,
    fwd: [f64; 3],
    right: [f64; 3],
    up: [f64; 3],
    limit_h: f64,
    limit_v: f64,
}

impl Default for CachedFrustum {
    fn default() -> Self {
        Self {
            tag: 0,
            fov: 0.0,
            fwd: [0.0; 3],
            right: [0.0; 3],
            up: [0.0; 3],
            limit_h: 0.0,
            limit_v: 0.0,
        }
    }
}

impl CachedFrustum {
    fn from_pose(tag: u32, pose: RenderPose, aspect: f64) -> Option<Self> {
        let (r, u, f) = SphericalMap::perspective_basis(f64::from(pose.yaw), f64::from(pose.pitch));
        let tan_v = (f64::from(pose.fov_degrees) * 0.5).to_radians().tan();
        let tan_h = tan_v * aspect;
        if !tan_h.is_finite()
            || !tan_v.is_finite()
            || tan_v <= 0.0
            || tan_h <= 0.0
            || tan_h > MAX_HORIZONTAL_HALF_TAN
        {
            return None;
        }
        Some(Self {
            tag,
            fov: pose.fov_degrees,
            fwd: [f.x, f.y, f.z],
            right: [r.x, r.y, r.z],
            up: [u.x, u.y, u.z],
            limit_h: FRUSTUM_INCLUDE_SHRINK * tan_h,
            limit_v: FRUSTUM_INCLUDE_SHRINK * tan_v,
        })
    }

    #[inline]
    fn encloses_corners(&self, corners: &[[f64; 3]; 4]) -> bool {
        let f = self.fwd;
        let r = self.right;
        let u = self.up;
        for d in corners {
            let d_l1 = d[0].abs() + d[1].abs() + d[2].abs();
            let abs_pad = DOT_ABS_PAD_FACTOR * d_l1;
            let z_lo = (d[0] * f[0] + d[1] * f[1] + d[2] * f[2]) - abs_pad;
            if z_lo <= 1e-6 * d_l1 {
                return false;
            }
            let x_hi = (d[0] * r[0] + d[1] * r[1] + d[2] * r[2]).abs() + abs_pad;
            if x_hi > self.limit_h * z_lo {
                return false;
            }
            let y_hi = (d[0] * u[0] + d[1] * u[1] + d[2] * u[2]).abs() + abs_pad;
            if y_hi > self.limit_v * z_lo {
                return false;
            }
        }
        true
    }
}

#[derive(Clone)]
pub(crate) struct FrustumWitnessCache {
    aspect: f64,
    frustums: Box<[CachedFrustum]>,
    witnesses: [[f64; 3]; WITNESS_RING_CAP],
    witness_len: usize,
    witness_cursor: usize,
    generation: u64,
}

impl FrustumWitnessCache {
    pub(crate) fn new(aspect: f64) -> Self {
        Self {
            aspect,
            frustums: vec![CachedFrustum::default(); FRUSTUM_CACHE_SLOTS].into_boxed_slice(),
            witnesses: [[0.0; 3]; WITNESS_RING_CAP],
            witness_len: 0,
            witness_cursor: 0,
            generation: 0,
        }
    }

    #[inline]
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    #[cfg(test)]
    pub(crate) fn memory_bytes(&self) -> usize {
        self.frustums.len() * std::mem::size_of::<CachedFrustum>()
            + std::mem::size_of_val(&self.witnesses)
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
        let iy = ((y_u * FRUSTUM_YAW_BINS as f64).floor() as usize).min(FRUSTUM_YAW_BINS - 1);
        let p_u = ((f64::from(pitch) + FRAC_PI_2) / PI).clamp(0.0, 1.0);
        let ip = ((p_u * FRUSTUM_PITCH_BINS as f64).floor() as usize).min(FRUSTUM_PITCH_BINS - 1);
        Some((iy, ip))
    }

    #[inline]
    const fn cell_tag(iy: usize, ip: usize) -> u32 {
        FRUSTUM_TAG_OCCUPIED | ((iy as u32) << 16) | (ip as u32)
    }

    #[inline]
    const fn slot_index(iy: usize, ip: usize) -> usize {
        // Collision-free across any 64° × 32° local window.
        let sy = ((iy & 0x3F) ^ ((ip >> 5).wrapping_mul(13))) & 0x3F;
        let sp = ((ip & 0x1F) ^ ((iy >> 6).wrapping_mul(17))) & 0x1F;
        (sy << 5) | sp
    }

    /// Query both the 3×3 certified-frustum stencil (`Some(true)`) and the uncovered witness
    /// ring (`Some(false)`). Returns `None` on cache miss.
    ///
    /// When `use_witness_margin` is `true`, rejects poses within `~0.5%` (~2–3 px at 1080p) of a
    /// proven-uncovered witness ray; when `false`, only rejects when the witness ray lies strictly
    /// inside `pose`'s viewport (`WITNESS_STRICT_SHRINK`).
    pub(crate) fn lookup(&self, pose: RenderPose, use_witness_margin: bool) -> Option<bool> {
        if !pose.fov_degrees.is_finite() || !(MIN_FOV..=MAX_FOV).contains(&pose.fov_degrees) {
            return Some(false);
        }
        let (iy, ip) = Self::cell_coords(pose.yaw, pose.pitch)?;
        let (r, u, f) = SphericalMap::perspective_basis(f64::from(pose.yaw), f64::from(pose.pitch));
        let tan_v = (f64::from(pose.fov_degrees) * 0.5).to_radians().tan();
        let tan_h = tan_v * self.aspect;
        if !tan_h.is_finite()
            || !tan_v.is_finite()
            || tan_v <= 0.0
            || tan_h <= 0.0
            || tan_h > MAX_HORIZONTAL_HALF_TAN
        {
            return Some(false);
        }

        // 1. Exact 4-corner cone inclusion against the 3×3 neighborhood of certified frustums.
        let rh = r * tan_h;
        let uv = u * tan_v;
        let c0 = f - rh - uv;
        let c1 = f + rh - uv;
        let c2 = f - rh + uv;
        let c3 = f + rh + uv;
        let corners = [
            [c0.x, c0.y, c0.z],
            [c1.x, c1.y, c1.z],
            [c2.x, c2.y, c2.z],
            [c3.x, c3.y, c3.z],
        ];
        // Probe center first, then orthogonal neighbors (inward from walls), then diagonals.
        for &(dy, dp) in &[
            (0_isize, 0_isize),
            (0, -1),
            (0, 1),
            (-1, 0),
            (1, 0),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ] {
            let np = ip as isize + dp;
            if !(0..FRUSTUM_PITCH_BINS as isize).contains(&np) {
                continue;
            }
            let ny = (iy as isize + dy).rem_euclid(FRUSTUM_YAW_BINS as isize) as usize;
            let np = np as usize;
            let slot = &self.frustums[Self::slot_index(ny, np)];
            if slot.tag == Self::cell_tag(ny, np) && slot.encloses_corners(&corners) {
                return Some(true);
            }
        }

        // 2. Check if any proven-uncovered witness ray triggers rejection.
        if self.witness_len > 0 {
            let scale = if use_witness_margin {
                WITNESS_MARGIN_SCALE
            } else {
                WITNESS_STRICT_SHRINK
            };
            let lim_h = scale * tan_h;
            let lim_v = scale * tan_v;
            let rv = [r.x, r.y, r.z];
            let uv = [u.x, u.y, u.z];
            let fwd = [f.x, f.y, f.z];
            // For strict (non-margin) rejection, add `abs_pad` to `|x|`/`|y|` and subtract from
            // `z` so cancellation can never create a false rejection at extreme aspects.
            let strict_pad = if use_witness_margin { 0.0 } else { 1e-11 };
            for w in &self.witnesses[..self.witness_len] {
                let z = (w[0] * fwd[0] + w[1] * fwd[1] + w[2] * fwd[2]) - strict_pad;
                if z > 1e-6
                    && (w[0] * rv[0] + w[1] * rv[1] + w[2] * rv[2]).abs() + strict_pad <= lim_h * z
                    && (w[0] * uv[0] + w[1] * uv[1] + w[2] * uv[2]).abs() + strict_pad <= lim_v * z
                {
                    return Some(false);
                }
            }
        }
        None
    }

    /// Record a newly certified `Covered` pose, promoting fresh `1° × 1°` cells to their max
    /// certified FOV (up to `cap`) once so neighboring queries across all FOVs hit in O(1).
    /// When a fresh cell sits right on a boundary (`best_fov ≈ pose.fov`), also seeds the
    /// neighboring `1°` cell one step inward toward `anchor` if empty so its wider frustum
    /// encloses the adjacent curved boundary ribbon.
    pub(crate) fn record_covered(
        &mut self,
        input: &PreparedInput,
        cap: f32,
        anchor: [f32; 2],
        pose: RenderPose,
        budget: usize,
    ) {
        let Some((iy, ip)) = Self::cell_coords(pose.yaw, pose.pitch) else {
            return;
        };
        let best_fov = self.store_or_promote_cell(input, cap, iy, ip, pose, budget);
        if let Some(bf) = best_fov
            && bf <= pose.fov_degrees + 0.75
        {
            // Step ~1° inward toward `anchor` so boundary-riding trajectories populate the
            // adjacent interior cell whose wider frustum encloses nearby poses along the wall.
            let dy = (f64::from(anchor[0]) - f64::from(pose.yaw) + PI).rem_euclid(TAU) - PI;
            let dp = f64::from(anchor[1]) - f64::from(pose.pitch);
            let len = dy.hypot(dp);
            if len > 0.02 {
                let step = (1.0_f64.to_radians()).min(len);
                let in_pose = RenderPose {
                    yaw: (f64::from(pose.yaw) + dy / len * step) as f32,
                    pitch: ((f64::from(pose.pitch) + dp / len * step) as f32)
                        .clamp(-MAX_PITCH, MAX_PITCH),
                    fov_degrees: pose.fov_degrees,
                };
                if let Some((iny, inp)) = Self::cell_coords(in_pose.yaw, in_pose.pitch)
                    && (iny != iy || inp != ip)
                    && self.frustums[Self::slot_index(iny, inp)].tag != Self::cell_tag(iny, inp)
                    && certify_pose_rect_status(input, self.aspect, in_pose, budget)
                        == PoseCert::Covered
                {
                    let _ = self.store_or_promote_cell(input, cap, iny, inp, in_pose, budget);
                }
            }
        }
    }

    fn store_or_promote_cell(
        &mut self,
        input: &PreparedInput,
        cap: f32,
        iy: usize,
        ip: usize,
        pose: RenderPose,
        budget: usize,
    ) -> Option<f32> {
        let tag = Self::cell_tag(iy, ip);
        let idx = Self::slot_index(iy, ip);
        let existing = &self.frustums[idx];
        let is_fresh = existing.tag != tag;
        if !is_fresh && pose.fov_degrees <= existing.fov + 0.05 {
            return None;
        }

        let mut best_fov = pose.fov_degrees;
        if is_fresh && cap > pose.fov_degrees + 0.25 {
            let cap_pose = RenderPose {
                fov_degrees: cap,
                ..pose
            };
            if certify_pose_rect_status(input, self.aspect, cap_pose, budget) == PoseCert::Covered {
                best_fov = cap;
            } else {
                let (mut lo, mut hi) = (pose.fov_degrees, cap);
                for _ in 0..4 {
                    let mid = 0.5 * (lo + hi);
                    let cand = RenderPose {
                        fov_degrees: mid,
                        ..pose
                    };
                    if certify_pose_rect_status(input, self.aspect, cand, budget)
                        == PoseCert::Covered
                    {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                best_fov = lo;
            }
        }

        let store_pose = RenderPose {
            fov_degrees: best_fov,
            ..pose
        };
        if let Some(cf) = CachedFrustum::from_pose(tag, store_pose, self.aspect) {
            self.frustums[idx] = cf;
            self.generation = self.generation.wrapping_add(1);
            return Some(best_fov);
        }
        None
    }

    /// Record a concrete unit world ray proven uncovered (`!input.covers_ray(ray)`).
    pub(crate) fn record_witness(&mut self, ray: [f64; 3]) {
        if !ray.iter().all(|c| c.is_finite()) {
            return;
        }
        for existing in &self.witnesses[..self.witness_len] {
            let dot = existing[0] * ray[0] + existing[1] * ray[1] + existing[2] * ray[2];
            if dot >= WITNESS_DEDUP_COS {
                return;
            }
        }
        self.witnesses[self.witness_cursor] = ray;
        self.witness_cursor = (self.witness_cursor + 1) % WITNESS_RING_CAP;
        if self.witness_len < WITNESS_RING_CAP {
            self.witness_len += 1;
        }
        self.generation = self.generation.wrapping_add(1);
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

    #[test]
    fn frustum_witness_cache_soundness_memory_and_witness_invariants() {
        let mut tilted_kb4 = stereo();
        tilted_kb4.framing.tilt = 18.0_f64.to_radians();
        tilted_kb4.framing.roll = 2.0_f64.to_radians();
        for l in &mut tilted_kb4.lenses {
            l.distortion = [-0.04, 0.008, -0.001, 0.0002];
        }
        let cyl = Calibration::new(
            vec![Lens::flat(1920, 1080)],
            Cylinder::symmetric_deg(240.0, 90.0),
            Framing {
                yaw: 0.0,
                tilt: 12.0_f64.to_radians(),
                roll: 0.0,
            },
        );
        let size = ViewportSize {
            width: 96,
            height: 54,
        };
        let aspect = f64::from(size.width) / f64::from(size.height);

        let cache = FrustumWitnessCache::new(aspect);
        assert!(
            cache.memory_bytes() <= 200 * 1024,
            "FrustumWitnessCache footprint {} exceeds 200 KiB",
            cache.memory_bytes()
        );

        let mut seed = 0xCAFE_BABE_1234_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as u32) as f64 / u32::MAX as f64
        };

        for (label, cal) in [("tilted_kb4", &tilted_kb4), ("cyl240", &cyl)] {
            let input = PreparedInput::new(cal);
            let ctrl = Controller::new(cal, &size).unwrap();
            let cap = ctrl.cap();
            let mut fc = FrustumWitnessCache::new(aspect);
            let mut covered_hits = 0_usize;
            let mut witness_hits = 0_usize;

            for _ in 0..800 {
                let pose = RenderPose {
                    yaw: ((next() - 0.5) * 2.4) as f32,
                    pitch: ((next() - 0.5) * 1.1) as f32,
                    fov_degrees: (10.0 + next() * f64::from(cap + 8.0)).min(178.0) as f32,
                };
                match fc.lookup(pose, true) {
                    Some(true) => {
                        covered_hits += 1;
                        assert_eq!(
                            certify_pose_rect_status(&input, aspect, pose, 512),
                            PoseCert::Covered,
                            "[{label}] FrustumWitnessCache false positive at {pose:?}"
                        );
                        let maps = cal.surface_maps(&size, pose);
                        assert_eq!(
                            exhaustive(&maps, &size),
                            0,
                            "[{label}] FrustumWitnessCache accepted pose with black pixels: {pose:?}"
                        );
                    }
                    Some(false) => {
                        witness_hits += 1;
                    }
                    None => {
                        let (cert, witness) =
                            super::super::certify_pose_rect_with_witness(&input, aspect, pose, 64);
                        match cert {
                            PoseCert::Covered => {
                                fc.record_covered(&input, cap, [0.0, 0.0], pose, 64);
                            }
                            PoseCert::Uncovered => {
                                if let Some(ray) = witness {
                                    let v = nalgebra::Vector3::new(ray[0], ray[1], ray[2]);
                                    assert!(
                                        (v.norm() - 1.0).abs() < 1e-6 && !input.covers_ray(v),
                                        "[{label}] witness ray {ray:?} was not an uncovered unit ray"
                                    );
                                    fc.record_witness(ray);
                                }
                            }
                            PoseCert::BudgetExhausted => {}
                        }
                    }
                }
            }
            assert!(
                covered_hits > 0 && witness_hits > 0,
                "[{label}] expected both covered ({covered_hits}) and witness ({witness_hits}) hits"
            );
        }

        // Regression #3: extreme tiny aspect + huge yaw cancellation must never false-accept.
        let tiny_aspect = 1.0 / 134_217_728.0_f64;
        let cached_pose = RenderPose {
            yaw: 0.639_846_026_897_430_4_f64 as f32,
            pitch: 0.0,
            fov_degrees: 1.259_507_417_678_833_f64 as f32,
        };
        let query_pose = RenderPose {
            yaw: 4_719.312_011_718_75_f64 as f32,
            pitch: 0.0,
            fov_degrees: 1.0,
        };
        if let Some(cf) = CachedFrustum::from_pose(1, cached_pose, tiny_aspect) {
            let (r, u, f) = SphericalMap::perspective_basis(
                f64::from(query_pose.yaw),
                f64::from(query_pose.pitch),
            );
            let tan_v = (f64::from(query_pose.fov_degrees) * 0.5).to_radians().tan();
            let rh = r * (tan_v * tiny_aspect);
            let uv = u * tan_v;
            let corners = [
                [f.x - rh.x - uv.x, f.y - rh.y - uv.y, f.z - rh.z - uv.z],
                [f.x + rh.x - uv.x, f.y + rh.y - uv.y, f.z + rh.z - uv.z],
                [f.x - rh.x + uv.x, f.y - rh.y + uv.y, f.z - rh.z + uv.z],
                [f.x + rh.x + uv.x, f.y + rh.y + uv.y, f.z + rh.z + uv.z],
            ];
            assert!(
                !cf.encloses_corners(&corners),
                "extreme aspect cancellation must not produce a false inclusion"
            );
        }

        // Regression #4: returned witnesses must always satisfy `!input.covers_ray(unit)` even on
        // exact ±π longitude seams and camera-edge f64 rounding boundaries.
        let seam_cyl = Calibration::new(
            vec![Lens::flat(1920, 1080)],
            Cylinder {
                lon_min: -PI,
                lon_max: FRAC_PI_2,
                v_min: -1.0,
                v_max: 1.0,
            },
            Framing {
                yaw: 0.94,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let seam_in = PreparedInput::new(&seam_cyl);
        let (_, w_cyl) = super::super::certify_pose_rect_with_witness(
            &seam_in,
            1.0,
            RenderPose {
                yaw: (0.94 - PI) as f32,
                pitch: 0.0,
                fov_degrees: 120.0,
            },
            512,
        );
        if let Some(ray) = w_cyl {
            let v = nalgebra::Vector3::new(ray[0], ray[1], ray[2]);
            assert!(
                !seam_in.covers_ray(v),
                "cylinder witness was actually covered"
            );
        }

        let edge_cam = Calibration::new(
            vec![Lens::fisheye(
                1024,
                1024,
                696.521_662_037_554_8,
                512.0,
                512.0,
                512.0,
                [0.0; 4],
            )],
            CameraRig {
                cameras: vec![RigCamera {
                    rotation: [0.0, 0.38, 0.0],
                    seam_bias_rad: 0.0,
                }],
                blend_width_rad: 0.0,
            },
            Framing::default(),
        );
        let edge_in = PreparedInput::new(&edge_cam);
        let (_, w_cam) = super::super::certify_pose_rect_with_witness(
            &edge_in,
            1.0,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 45.0,
            },
            512,
        );
        if let Some(ray) = w_cam {
            let v = nalgebra::Vector3::new(ray[0], ray[1], ray[2]);
            assert!(
                !edge_in.covers_ray(v),
                "camera witness was actually covered"
            );
        }
    }
}
