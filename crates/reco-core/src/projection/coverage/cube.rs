//! Hierarchical cube-map spherical coverage mask, geodesic SDF, and Jordan-curve hole witnesses.
//!
//! Replaces on-demand 2D interval-arithmetic DFS and lazy `SO(3)` LUTs with an immutable,
//! viewport-independent spherical certificate built once per calibration geometry:
//!
//! 1. **Conservative fine bitmask** (`6 × 384 × 384` bits = 108 KiB) + **coarse skip mask**
//!    (`6 × 48 × 48` 2-bit states = 3.4 KiB), built top-down (`12 → 24 → 48 → 96 → 192 → 384`)
//!    using exact analytic spherical ball tests ([`PreparedInput::classify_ball`]). Every `1` bit
//!    certifies that every unit ray inside that cube cell is covered (zero black pixels).
//! 2. **Jordan-curve hole witnesses**: one uncovered ray per connected component of the uncovered
//!    complement on `S²`. Because perspective viewports are simply connected spherical
//!    quadrilaterals, a pose is provably zero-black iff its 4 straight-line cube-face edges lie
//!    inside covered cells and no hole witness lies inside the frustum.
//! 3. **Compact geodesic SDF** (`6 × 48 × 48` `i16` = 27 KiB, `1e-4` rad units) refined against
//!    exact fine boundary cells in the near-boundary band: provides both O(1) interior/edge
//!    fast-accept (`sdf_lower_bound`) and smooth analytic gradients for wall-sliding, zoom-out,
//!    and CBF-guided braking.

use crate::geometry::RenderPose;
use crate::projection::{BallClass, PreparedInput, SphericalMap};
use nalgebra::Vector3;
use std::f64::consts::PI;

/// Fine cube-face grid resolution (`~0.29°–0.38°` inward border margin, 108 KiB bit-packed).
const N_FINE: usize = 384;
/// Coarse block-skip resolution (`N_FINE / N_COARSE = 8`, 3.4 KiB 2-bit packed).
const N_COARSE: usize = 48;
/// Geodesic SDF resolution (`27 KiB` as `i16`).
const N_SDF: usize = 48;
/// Fine cells per coarse block edge.
const COARSE_RATIO: usize = N_FINE / N_COARSE;
/// Starting level of hierarchical top-down refinement (`12 → 24 → 48 → 96 → 192 → 384`).
const START_LEVEL: usize = 12;

const SDF_SCALE: f64 = 10_000.0;
const SDF_INV_SCALE: f64 = 1.0e-4;

const COARSE_EMPTY: u8 = 0;
const COARSE_MIXED: u8 = 1;
const COARSE_FULL: u8 = 2;

const MIN_FOV: f32 = 1.0;
const MAX_FOV: f32 = 178.0;
const MAX_PITCH: f32 = std::f32::consts::FRAC_PI_2;
/// Maximum horizontal half-tangent (`tan(179.5° / 2)`), rejecting singular near-180° viewports.
const MAX_HORIZONTAL_HALF_TAN: f64 = 229.181_66;

#[cfg(test)]
std::thread_local! {
    static COVER_CHECK_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn take_cover_check_calls() -> usize {
    COVER_CHECK_CALLS.with(|c| c.replace(0))
}

/// `(margin_rad, [∂/∂yaw, ∂/∂pitch, ∂/∂fov_deg])`.
type MarginGrad = (f64, [f64; 3]);

/// Immutable spherical coverage certificate and smooth geodesic SDF on `S²`.
#[derive(Clone)]
pub(crate) struct CubeCoverage {
    fine_bits: Box<[u64]>,
    coarse_2bit: Box<[u8]>,
    sdf_i16: Box<[i16]>,
    sdf_cell_max_rho: f64,
    hole_witnesses: Vec<Vector3<f64>>,
    /// Conservative 360-bin yaw occupancy bitmask derived from all non-empty coarse blocks
    /// (every yaw angle touched by any covered cell has its bit set; zero false negatives).
    yaw_occupied_bins: [u64; 6],
}

impl CubeCoverage {
    /// Build the conservative cube-map mask, hole witnesses, and geodesic SDF from `input`.
    pub(crate) fn build(input: &PreparedInput) -> Result<Self, String> {
        let total_fine = 6 * N_FINE * N_FINE;
        let mut fine_bits = vec![0_u64; total_fine.div_ceil(64)].into_boxed_slice();
        let mut coarse_state = vec![COARSE_EMPTY; 6 * N_COARSE * N_COARSE];

        // Phase 1: Hierarchical top-down conservative ball classification (`12 -> ... -> 384`).
        let mut stack: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(8192);
        for face in 0..6 {
            for iy in 0..START_LEVEL {
                for ix in 0..START_LEVEL {
                    stack.push((face, ix, iy, START_LEVEL));
                }
            }
        }
        while let Some((face, ix, iy, level)) = stack.pop() {
            let (c, rho) = cell_center_and_radius(face, ix, iy, level);
            match input.classify_ball(c, rho) {
                BallClass::Full => {
                    let fill_fine = N_FINE / level;
                    for dy in 0..fill_fine {
                        for dx in 0..fill_fine {
                            set_fine_raw(
                                &mut fine_bits,
                                face,
                                ix * fill_fine + dx,
                                iy * fill_fine + dy,
                            );
                        }
                    }
                    if level <= N_COARSE {
                        let fill_c = N_COARSE / level;
                        for dy in 0..fill_c {
                            for dx in 0..fill_c {
                                let cidx = (face * N_COARSE + iy * fill_c + dy) * N_COARSE
                                    + ix * fill_c
                                    + dx;
                                coarse_state[cidx] = COARSE_FULL;
                            }
                        }
                    }
                }
                cls @ (BallClass::MixedSingle | BallClass::MixedMulti) => {
                    let is_multi = cls == BallClass::MixedMulti;
                    if level == N_COARSE {
                        let cidx = (face * N_COARSE + iy) * N_COARSE + ix;
                        coarse_state[cidx] = COARSE_MIXED;
                    }
                    if level == N_FINE {
                        // 2×2 sub-cell seam rescue only when >= 2 cameras straddle this fine cell.
                        if is_multi && input.covers_ray(c) {
                            let all_sub = (0..2).all(|uy| {
                                (0..2).all(|ux| {
                                    let (sc, srho) = cell_center_and_radius(
                                        face,
                                        ix * 2 + ux,
                                        iy * 2 + uy,
                                        N_FINE * 2,
                                    );
                                    input.covers_ball(sc, srho)
                                })
                            });
                            if all_sub {
                                set_fine_raw(&mut fine_bits, face, ix, iy);
                            }
                        }
                    } else {
                        let next = level * 2;
                        stack.push((face, ix * 2, iy * 2, next));
                        stack.push((face, ix * 2 + 1, iy * 2, next));
                        stack.push((face, ix * 2, iy * 2 + 1, next));
                        stack.push((face, ix * 2 + 1, iy * 2 + 1, next));
                    }
                }
                BallClass::Empty => {}
            }
        }

        // Tighten coarse states after fine subdivision so pure-empty / pure-full blocks skip cleanly.
        for face in 0..6 {
            for cy in 0..N_COARSE {
                for cx in 0..N_COARSE {
                    let c_idx = (face * N_COARSE + cy) * N_COARSE + cx;
                    if coarse_state[c_idx] == COARSE_MIXED {
                        let mut any_on = false;
                        let mut any_off = false;
                        for dy in 0..COARSE_RATIO {
                            for dx in 0..COARSE_RATIO {
                                if get_fine_raw(
                                    &fine_bits,
                                    face,
                                    cx * COARSE_RATIO + dx,
                                    cy * COARSE_RATIO + dy,
                                ) {
                                    any_on = true;
                                } else {
                                    any_off = true;
                                }
                            }
                        }
                        if !any_on {
                            coarse_state[c_idx] = COARSE_EMPTY;
                        } else if !any_off {
                            coarse_state[c_idx] = COARSE_FULL;
                        }
                    }
                }
            }
        }

        // Phase 2: Single-pass connected components of the uncovered complement + boundary sets.
        let TopologyBoundaries {
            hole_witnesses,
            bnd_uncovered,
            bnd_covered,
        } = extract_topology_and_boundaries(&fine_bits, &coarse_state);

        if bnd_covered.is_empty() && !hole_witnesses.is_empty() {
            return Err("no connected coverage at the supported angular precision".into());
        }

        // Phase 3: Exact geodesic SDF on `6 × N_SDF × N_SDF` from exact fine boundary cells.
        let sdf_i16 = compute_geodesic_sdf(
            &fine_bits,
            &bnd_uncovered,
            &bnd_covered,
            hole_witnesses.is_empty(),
        );
        let sdf_cell_max_rho = (std::f64::consts::SQRT_2 / N_SDF as f64).atan() + 2e-4;
        let yaw_occupied_bins = compute_yaw_occupied_bins(&coarse_state);

        Ok(Self {
            fine_bits,
            coarse_2bit: pack_coarse(&coarse_state),
            sdf_i16,
            sdf_cell_max_rho,
            hole_witnesses,
            yaw_occupied_bins,
        })
    }

    /// Conservatively test whether every 1° yaw bin along `[yaw0, yaw0 + dy]` contains at
    /// least one covered coarse block (zero false negatives; O(1) fast-reject for uncovered
    /// long-way arcs on stereo and partial panoramas).
    #[inline]
    pub(crate) fn yaw_arc_has_support(&self, yaw0: f32, dy: f32) -> bool {
        let steps = (f64::from(dy.abs()).to_degrees().ceil() as usize).max(1);
        for k in 0..=steps {
            let y = f64::from(yaw0) + f64::from(dy) * (k as f64 / steps as f64);
            let u = (y + PI).rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU;
            let bin = ((u * 360.0).floor() as usize).min(359);
            if (self.yaw_occupied_bins[bin >> 6] >> (bin & 63)) & 1 == 0 {
                return false;
            }
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn memory_bytes(&self) -> usize {
        self.fine_bits.len() * 8
            + self.coarse_2bit.len()
            + self.sdf_i16.len() * 2
            + self.hole_witnesses.len() * std::mem::size_of::<Vector3<f64>>()
    }

    #[inline(always)]
    fn get_coarse(&self, idx: usize) -> u8 {
        (self.coarse_2bit[idx >> 2] >> ((idx & 3) * 2)) & 3
    }

    #[inline(always)]
    fn get_fine(&self, face: usize, ix: usize, iy: usize) -> bool {
        get_fine_raw(&self.fine_bits, face, ix, iy)
    }

    /// Deepest interior ray on `S²` (maximum SDF value), or `None` if no positive cell exists.
    pub(crate) fn peak_ray(&self) -> Option<Vector3<f64>> {
        let mut best = 0_i16;
        let mut peak = None;
        for face in 0..6 {
            for iy in 0..N_SDF {
                for ix in 0..N_SDF {
                    let v = self.sdf_i16[(face * N_SDF + iy) * N_SDF + ix];
                    if v > best {
                        best = v;
                        peak = Some(cell_center_and_radius(face, ix, iy, N_SDF).0);
                    }
                }
            }
        }
        peak
    }

    /// Check whether all given unit rays lie in the same connected component of covered fine cells.
    ///
    /// Traverses `COARSE_FULL` blocks as single super-nodes and exact fine 4-adjacency inside
    /// `COARSE_MIXED` blocks, so even a 1-fine-cell uncovered gap between cameras is detected.
    pub(crate) fn rays_connected(&self, rays: &[Vector3<f64>]) -> bool {
        if rays.len() < 2 {
            return true;
        }
        let coarse_count = 6 * N_COARSE * N_COARSE;
        let mut mixed_base = vec![usize::MAX; coarse_count];
        let mut next_node = coarse_count;
        for (cidx, base) in mixed_base.iter_mut().enumerate() {
            if self.get_coarse(cidx) == COARSE_MIXED {
                *base = next_node;
                next_node += COARSE_RATIO * COARSE_RATIO;
            }
        }
        let fine_node = |face: usize, ix: usize, iy: usize| -> Option<usize> {
            if !self.get_fine(face, ix, iy) {
                return None;
            }
            let cidx = (face * N_COARSE + iy / COARSE_RATIO) * N_COARSE + ix / COARSE_RATIO;
            match self.get_coarse(cidx) {
                COARSE_FULL => Some(cidx),
                COARSE_MIXED => Some(
                    mixed_base[cidx] + (iy % COARSE_RATIO) * COARSE_RATIO + (ix % COARSE_RATIO),
                ),
                _ => None,
            }
        };
        let ray_to_node = |r: Vector3<f64>| -> Option<(usize, (usize, usize, usize, bool))> {
            let (face, u, v) = ray_to_face_uv(r);
            let ix = (((u + 1.0) * 0.5 * N_FINE as f64).floor() as isize)
                .clamp(0, (N_FINE - 1) as isize) as usize;
            let iy = (((v + 1.0) * 0.5 * N_FINE as f64).floor() as isize)
                .clamp(0, (N_FINE - 1) as isize) as usize;
            let node = fine_node(face, ix, iy)?;
            if node < coarse_count {
                Some((node, (face, ix / COARSE_RATIO, iy / COARSE_RATIO, true)))
            } else {
                Some((node, (face, ix, iy, false)))
            }
        };

        let Some((start_node, start_pos)) = ray_to_node(rays[0]) else {
            return false;
        };
        let mut targets = Vec::with_capacity(rays.len() - 1);
        for &r in &rays[1..] {
            let Some((node, _)) = ray_to_node(r) else {
                return false;
            };
            targets.push(node);
        }

        let mut visited = vec![false; next_node];
        let mut queue = std::collections::VecDeque::with_capacity(512);
        visited[start_node] = true;
        queue.push_back(start_pos);

        let push_fine =
            |face: usize,
             ix: usize,
             iy: usize,
             visited: &mut [bool],
             queue: &mut std::collections::VecDeque<(usize, usize, usize, bool)>| {
                if let Some(n) = fine_node(face, ix, iy)
                    && !visited[n]
                {
                    visited[n] = true;
                    if n < coarse_count {
                        queue.push_back((face, ix / COARSE_RATIO, iy / COARSE_RATIO, true));
                    } else {
                        queue.push_back((face, ix, iy, false));
                    }
                }
            };

        while let Some((face, x, y, is_coarse_full)) = queue.pop_front() {
            if is_coarse_full {
                for (dx, dy) in [(-1_isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let (nf, ncx, ncy) = neighbor_cell(face, x, y, dx, dy, N_COARSE);
                    let nidx = (nf * N_COARSE + ncy) * N_COARSE + ncx;
                    match self.get_coarse(nidx) {
                        COARSE_FULL => {
                            if !visited[nidx] {
                                visited[nidx] = true;
                                queue.push_back((nf, ncx, ncy, true));
                            }
                        }
                        COARSE_MIXED => {
                            // Step from the shared fine edge of this FULL block into the adjacent
                            // MIXED block so cross-face orientation flips stay exact.
                            for k in 0..COARSE_RATIO {
                                let (fx, fy) = match (dx, dy) {
                                    (-1, 0) => (x * COARSE_RATIO, y * COARSE_RATIO + k),
                                    (1, 0) => ((x + 1) * COARSE_RATIO - 1, y * COARSE_RATIO + k),
                                    (0, -1) => (x * COARSE_RATIO + k, y * COARSE_RATIO),
                                    _ => (x * COARSE_RATIO + k, (y + 1) * COARSE_RATIO - 1),
                                };
                                let (fnf, fnx, fny) = neighbor_cell(face, fx, fy, dx, dy, N_FINE);
                                push_fine(fnf, fnx, fny, &mut visited, &mut queue);
                            }
                        }
                        _ => {}
                    }
                }
            } else {
                for (dx, dy) in [(-1_isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let (nf, nx, ny) = neighbor_cell(face, x, y, dx, dy, N_FINE);
                    push_fine(nf, nx, ny, &mut visited, &mut queue);
                }
            }
        }
        targets.into_iter().all(|t| visited[t])
    }

    #[inline(always)]
    fn sdf_bilinear_coords(ray: Vector3<f64>) -> (usize, f64, f64, usize, usize, f64, f64) {
        let (face, u, v) = ray_to_face_uv(ray);
        let nf = N_SDF as f64;
        let gx = (u + 1.0) * 0.5 * nf - 0.5;
        let gy = (v + 1.0) * 0.5 * nf - 0.5;
        let max_i = (N_SDF - 2) as isize;
        let x0 = (gx.floor() as isize).clamp(0, max_i) as usize;
        let y0 = (gy.floor() as isize).clamp(0, max_i) as usize;
        let tx = (gx - x0 as f64).clamp(-0.5, 1.5);
        let ty = (gy - y0 as f64).clamp(-0.5, 1.5);
        (face, u, v, x0, y0, tx, ty)
    }

    /// Bilinearly interpolated signed angular distance on `S²` (positive inside, negative outside).
    #[inline(always)]
    pub(crate) fn sdf_smooth(&self, ray: Vector3<f64>) -> f64 {
        let (face, _, _, x0, y0, tx, ty) = Self::sdf_bilinear_coords(ray);
        let base = face * N_SDF * N_SDF;
        let at = |ix: usize, iy: usize| f64::from(self.sdf_i16[base + iy * N_SDF + ix]);
        let d0 = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * tx;
        let d1 = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * tx;
        (d0 + (d1 - d0) * ty) * SDF_INV_SCALE
    }

    /// Bilinear SDF value and C⁰-continuous tangent-plane gradient on `S²` at unit ray `ray_unit`.
    ///
    /// Interpolates vertex central differences across the bilinear cell so the gradient never
    /// jumps discontinuously when a query crosses an `N_SDF` grid line during wall-sliding.
    #[inline(always)]
    fn sdf_and_grad(&self, ray_unit: Vector3<f64>) -> (f64, Vector3<f64>) {
        let (face, u, v, x0, y0, tx, ty) = Self::sdf_bilinear_coords(ray_unit);
        let (x1, y1) = (x0 + 1, y0 + 1);
        let base = face * N_SDF * N_SDF;
        let at =
            |ix: usize, iy: usize| f64::from(self.sdf_i16[base + iy * N_SDF + ix]) * SDF_INV_SCALE;
        let d = (at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx) * (1.0 - ty)
            + (at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx) * ty;

        let du = |ix, iy| match ix {
            0 => at(1, iy) - at(0, iy),
            k if k + 1 >= N_SDF => at(N_SDF - 1, iy) - at(N_SDF - 2, iy),
            k => 0.5 * (at(k + 1, iy) - at(k - 1, iy)),
        };
        let dv = |ix, iy| match iy {
            0 => at(ix, 1) - at(ix, 0),
            k if k + 1 >= N_SDF => at(ix, N_SDF - 1) - at(ix, N_SDF - 2),
            k => 0.5 * (at(ix, k + 1) - at(ix, k - 1)),
        };

        let (tx_c, ty_c) = (tx.clamp(0.0, 1.0), ty.clamp(0.0, 1.0));
        let inv_h = 0.5 * N_SDF as f64;
        let dd_du = ((du(x0, y0) * (1.0 - tx_c) + du(x1, y0) * tx_c) * (1.0 - ty_c)
            + (du(x0, y1) * (1.0 - tx_c) + du(x1, y1) * tx_c) * ty_c)
            * inv_h;
        let dd_dv = ((dv(x0, y0) * (1.0 - tx_c) + dv(x1, y0) * tx_c) * (1.0 - ty_c)
            + (dv(x0, y1) * (1.0 - tx_c) + dv(x1, y1) * tx_c) * ty_c)
            * inv_h;

        let inv_m = 1.0 / face_coords(face, ray_unit).0.max(1e-6);
        let (e_m, e_u, e_v) = match face {
            0 => (Vector3::x(), Vector3::z(), Vector3::y()),
            1 => (-Vector3::x(), -Vector3::z(), Vector3::y()),
            2 => (Vector3::y(), Vector3::x(), Vector3::z()),
            3 => (-Vector3::y(), Vector3::x(), -Vector3::z()),
            4 => (Vector3::z(), -Vector3::x(), Vector3::y()),
            _ => (-Vector3::z(), Vector3::x(), Vector3::y()),
        };
        let g = ((e_u - e_m * u) * dd_du + (e_v - e_m * v) * dd_dv) * inv_m;
        (d, g - ray_unit * g.dot(&ray_unit))
    }

    /// Provably conservative lower bound on the geodesic distance from `ray` to the nearest
    /// uncovered ray on `S²`. Accepts any non-zero ray vector.
    #[inline(always)]
    pub(crate) fn sdf_lower_bound(&self, ray: Vector3<f64>) -> f64 {
        let (face, u, v) = ray_to_face_uv(ray);
        let nf = N_SDF as f64;
        let ix = (((u + 1.0) * 0.5 * nf).floor() as isize).clamp(0, (N_SDF - 1) as isize) as usize;
        let iy = (((v + 1.0) * 0.5 * nf).floor() as isize).clamp(0, (N_SDF - 1) as isize) as usize;
        let d = f64::from(self.sdf_i16[(face * N_SDF + iy) * N_SDF + ix]) * SDF_INV_SCALE;
        d - self.sdf_cell_max_rho
    }

    /// Provably conservative zero-black perspective frustum certificate.
    #[inline]
    pub(crate) fn is_covered(&self, aspect: f64, pose: RenderPose) -> bool {
        #[cfg(test)]
        COVER_CHECK_CALLS.with(|c| c.set(c.get() + 1));
        if !pose.yaw.is_finite()
            || !pose.pitch.is_finite()
            || !pose.fov_degrees.is_finite()
            || pose.pitch.abs() > MAX_PITCH
            || !(MIN_FOV..=MAX_FOV).contains(&pose.fov_degrees)
            || !aspect.is_finite()
            || aspect <= 0.0
        {
            return false;
        }
        let tan_v = (f64::from(pose.fov_degrees) * 0.5).to_radians().tan();
        let tan_h = tan_v * aspect;
        if !tan_h.is_finite() || tan_h > MAX_HORIZONTAL_HALF_TAN {
            return false;
        }
        let (right, up, forward) =
            SphericalMap::perspective_basis(f64::from(pose.yaw), f64::from(pose.pitch));

        // 1. O(1) interior ball fast-accept.
        let corner_radius = (tan_h * tan_h + tan_v * tan_v).sqrt().atan();
        if self.sdf_lower_bound(forward) >= corner_radius {
            return true;
        }

        // 2. O(1) Jordan-curve interior hole-witness check.
        for &h in &self.hole_witnesses {
            let z = h.dot(&forward);
            if z > 0.0
                && h.dot(&right).abs() <= z * tan_h * (1.0 + 1e-6)
                && h.dot(&up).abs() <= z * tan_v * (1.0 + 1e-6)
            {
                return false;
            }
        }

        // 3. O(1) corner + edge-midpoint fast-reject.
        let (rs, us) = (right * tan_h, up * tan_v);
        let rays = [
            forward - rs - us,
            forward + rs - us,
            forward + rs + us,
            forward - rs + us,
            forward - us,
            forward + rs,
            forward + us,
            forward - rs,
        ];
        let nf = N_FINE as f64;
        let max_fi = (N_FINE - 1) as isize;
        let mut pts = [(0_usize, 0.0_f64, 0.0_f64); 8];
        for (i, &r) in rays.iter().enumerate() {
            let (face, u, v) = ray_to_face_uv(r);
            let ix = (((u + 1.0) * 0.5 * nf).floor() as isize).clamp(0, max_fi) as usize;
            let iy = (((v + 1.0) * 0.5 * nf).floor() as isize).clamp(0, max_fi) as usize;
            if !self.get_fine(face, ix, iy) {
                return false;
            }
            pts[i] = (face, u, v);
        }

        // 4. Per-edge O(1) midpoint & half-edge ball shortcuts -> exact straight-line face walk.
        let inv_corner = 1.0 / (1.0 + tan_h * tan_h + tan_v * tan_v).sqrt();
        let inv_h_mid = 1.0 / (1.0 + tan_v * tan_v).sqrt();
        let inv_v_mid = 1.0 / (1.0 + tan_h * tan_h).sqrt();
        let half_h_edge = (tan_h * inv_h_mid).atan();
        let half_v_edge = (tan_v * inv_v_mid).atan();

        let walk_seg = |a: Vector3<f64>,
                        pa: (usize, f64, f64),
                        b: Vector3<f64>,
                        pb: (usize, f64, f64)|
         -> bool {
            if pa.0 == pb.0 {
                self.check_face_segment(pa.0, pa.1, pa.2, pb.1, pb.2)
            } else {
                (0..6).all(|face| {
                    clip_segment_to_face(face, a, b).is_none_or(|([u0, v0], [u1, v1])| {
                        self.check_face_segment(face, u0, v0, u1, v1)
                    })
                })
            }
        };

        for (e, (inv_mid, half_ang)) in [
            (inv_h_mid, half_h_edge),
            (inv_v_mid, half_v_edge),
            (inv_h_mid, half_h_edge),
            (inv_v_mid, half_v_edge),
        ]
        .into_iter()
        .enumerate()
        {
            let (ia, ib, im) = (e, (e + 1) & 3, 4 + e);
            let (a, pa, b, pb, mid, pmid) =
                (rays[ia], pts[ia], rays[ib], pts[ib], rays[im], pts[im]);
            if self.sdf_lower_bound(mid) >= half_ang {
                continue;
            }
            if half_ang > 0.20 {
                let h_ang = 0.5 * half_ang + 1e-6;
                let (ua, ub, um) = (a * inv_corner, b * inv_corner, mid * inv_mid);
                let (ql, qr) = (ua + um, um + ub);
                let mut left_ok = self.sdf_lower_bound(ql) >= h_ang;
                let mut right_ok = self.sdf_lower_bound(qr) >= h_ang;
                if (!left_ok || !right_ok) && half_ang > 0.38 {
                    let q_ang = 0.25 * half_ang + 1e-6;
                    let inv_q = 1.0 / (2.0 * (0.5 * half_ang).cos()).max(1e-6);
                    if !left_ok {
                        let uql = ql * inv_q;
                        left_ok = self.sdf_lower_bound(ua + uql) >= q_ang
                            && self.sdf_lower_bound(uql + um) >= q_ang;
                    }
                    if !right_ok {
                        let uqr = qr * inv_q;
                        right_ok = self.sdf_lower_bound(um + uqr) >= q_ang
                            && self.sdf_lower_bound(uqr + ub) >= q_ang;
                    }
                }
                if left_ok && right_ok {
                    continue;
                }
                if left_ok {
                    if !walk_seg(mid, pmid, b, pb) {
                        return false;
                    }
                    continue;
                }
                if right_ok {
                    if !walk_seg(a, pa, mid, pmid) {
                        return false;
                    }
                    continue;
                }
            }
            if !walk_seg(a, pa, b, pb) {
                return false;
            }
        }
        true
    }

    /// Hierarchical coarse-to-fine supercover walk of a straight cube-face segment.
    ///
    /// Computes the line slope once in fine-grid coordinates and steps across coarse blocks
    /// (`N_COARSE = 48`), skipping `COARSE_FULL` blocks in O(1) and directly indexing the
    /// intersecting fine sub-cells inside `COARSE_MIXED` blocks without per-block box clipping.
    #[inline]
    fn check_face_segment(&self, face: usize, u0: f64, v0: f64, u1: f64, v1: f64) -> bool {
        const EPS_F: f64 = 1.0e-4;
        let nf = N_FINE as f64;
        let mut x0 = (u0 + 1.0) * 0.5 * nf;
        let mut y0 = (v0 + 1.0) * 0.5 * nf;
        let mut x1 = (u1 + 1.0) * 0.5 * nf;
        let mut y1 = (v1 + 1.0) * 0.5 * nf;

        let steep = (y1 - y0).abs() > (x1 - x0).abs();
        if steep {
            std::mem::swap(&mut x0, &mut y0);
            std::mem::swap(&mut x1, &mut y1);
        }
        if x0 > x1 {
            std::mem::swap(&mut x0, &mut x1);
            std::mem::swap(&mut y0, &mut y1);
        }

        let max_fi = (N_FINE - 1) as isize;
        let max_ci = (N_COARSE - 1) as isize;
        let fx_start = ((x0 - EPS_F).floor() as isize).clamp(0, max_fi) as usize;
        let fx_end = ((x1 + EPS_F).floor() as isize).clamp(0, max_fi) as usize;
        let dx = x1 - x0;
        let slope = if dx > 1e-12 { (y1 - y0) / dx } else { 0.0 };
        let base_c = face * N_COARSE * N_COARSE;

        let cx_start = fx_start / COARSE_RATIO;
        let cx_end = fx_end / COARSE_RATIO;

        for cx in cx_start..=cx_end {
            let block_fx_lo = (cx * COARSE_RATIO).max(fx_start);
            let block_fx_hi = ((cx + 1) * COARSE_RATIO - 1).min(fx_end);
            let (bya, byb) = if dx <= 1e-12 {
                (y0, y1)
            } else {
                let xa = (block_fx_lo as f64).max(x0);
                let xb = ((block_fx_hi + 1) as f64).min(x1);
                (y0 + (xa - x0) * slope, y0 + (xb - x0) * slope)
            };
            let (bylo, byhi) = if bya <= byb { (bya, byb) } else { (byb, bya) };
            let fy_b_lo = ((bylo - EPS_F).floor() as isize).clamp(0, max_fi) as usize;
            let fy_b_hi = ((byhi + EPS_F).floor() as isize).clamp(0, max_fi) as usize;
            let cy_start = (fy_b_lo / COARSE_RATIO).min(max_ci as usize);
            let cy_end = (fy_b_hi / COARSE_RATIO).min(max_ci as usize);

            let mut all_full = true;
            for cy in cy_start..=cy_end {
                let cidx = if steep {
                    base_c + cx * N_COARSE + cy
                } else {
                    base_c + cy * N_COARSE + cx
                };
                if self.get_coarse(cidx) != COARSE_FULL {
                    all_full = false;
                    break;
                }
            }
            if all_full {
                continue;
            }

            // Fast single-row u64 bitmask check (<= 8 contiguous bits, 0 f64 floors/clamps).
            if !steep && fy_b_lo == fy_b_hi {
                let row_bit0 = (face * N_FINE + fy_b_lo) * N_FINE;
                let (bit_lo, bit_hi) = (row_bit0 + block_fx_lo, row_bit0 + block_fx_hi);
                let w = bit_lo >> 6;
                if w == (bit_hi >> 6) {
                    let len = bit_hi - bit_lo + 1;
                    let mask = ((1_u64 << len) - 1) << (bit_lo & 63);
                    if (self.fine_bits[w] & mask) != mask {
                        return false;
                    }
                    continue;
                }
            }

            for fx in block_fx_lo..=block_fx_hi {
                let (ya, yb) = if dx <= 1e-12 {
                    (y0, y1)
                } else {
                    (
                        y0 + ((fx as f64).max(x0) - x0) * slope,
                        y0 + (((fx + 1) as f64).min(x1) - x0) * slope,
                    )
                };
                let (ylo, yhi) = if ya <= yb { (ya, yb) } else { (yb, ya) };
                let fy_lo = ((ylo - EPS_F).floor() as isize).clamp(0, max_fi) as usize;
                let fy_hi = ((yhi + EPS_F).floor() as isize).clamp(0, max_fi) as usize;
                for fy in fy_lo..=fy_hi {
                    if !if steep {
                        self.get_fine(face, fy, fx)
                    } else {
                        self.get_fine(face, fx, fy)
                    } {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// 24-point perimeter stencil (9 along top & bottom, 3 interior along left & right).
    /// Indices `0..9` = top, `9..18` = bottom, `18..21` = left interior, `21..24` = right interior.
    const PERIM_PTS: [[f64; 2]; 24] = [
        [-1.0, 1.0],
        [-0.75, 1.0],
        [-0.5, 1.0],
        [-0.25, 1.0],
        [0.0, 1.0],
        [0.25, 1.0],
        [0.5, 1.0],
        [0.75, 1.0],
        [1.0, 1.0],
        [-1.0, -1.0],
        [-0.75, -1.0],
        [-0.5, -1.0],
        [-0.25, -1.0],
        [0.0, -1.0],
        [0.25, -1.0],
        [0.5, -1.0],
        [0.75, -1.0],
        [1.0, -1.0],
        [-1.0, -0.5],
        [-1.0, 0.0],
        [-1.0, 0.5],
        [1.0, -0.5],
        [1.0, 0.0],
        [1.0, 0.5],
    ];

    /// Shared perimeter evaluator returning `(overall, [top, bottom, left, right])` margins & gradients.
    ///
    /// Evaluates the 24-point stencil once and lazily computes tangent-plane gradients only for
    /// points within `0.045 rad` of an active minimum (`<= active_thresh`).
    fn eval_perimeter(
        &self,
        aspect: f64,
        pose: RenderPose,
        active_thresh: f64,
        want_overall: bool,
    ) -> (MarginGrad, [MarginGrad; 4]) {
        let yaw = f64::from(pose.yaw);
        let pitch = f64::from(pose.pitch);
        let half_fov = 0.5 * f64::from(pose.fov_degrees).to_radians();
        let tan_v = half_fov.tan();
        let tan_h = tan_v * aspect;
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let forward = Vector3::new(-cp * sy, sp, -cp * cy);
        let right = Vector3::new(cy, 0.0, -sy);
        let up = Vector3::new(sp * sy, cp, sp * cy);
        let rs = right * tan_h;
        let us = up * tan_v;

        let mut ds = [0.0_f64; 24];
        let mut overall_min = f64::INFINITY;
        for (i, &[nx, ny]) in Self::PERIM_PTS.iter().enumerate() {
            let d = self.sdf_smooth(forward + rs * nx + us * ny);
            ds[i] = d;
            overall_min = overall_min.min(d);
        }

        let d_tanv = 0.5 * (PI / 180.0) * (1.0 + tan_v * tan_v);
        let d_tanh = d_tanv * aspect;
        let df_dy = Vector3::new(-cp * cy, 0.0, cp * sy);
        let dr_dy = Vector3::new(-sy, 0.0, -cy);
        let du_dy = Vector3::new(sp * cy, 0.0, -sp * sy);

        let mut grad_cache: [Option<[f64; 3]>; 24] = [None; 24];
        let mut grad_at = |i: usize| -> [f64; 3] {
            *grad_cache[i].get_or_insert_with(|| {
                let [nx, ny] = Self::PERIM_PTS[i];
                let sx = nx * tan_h;
                let sy_c = ny * tan_v;
                let r_raw = forward + right * sx + up * sy_c;
                let inv_len = 1.0 / r_raw.norm();
                let (_, g_s2) = self.sdf_and_grad(r_raw * inv_len);
                let gs = g_s2 * inv_len;
                [
                    gs.dot(&(df_dy + dr_dy * sx + du_dy * sy_c)),
                    gs.dot(&(up - forward * sy_c)),
                    gs.dot(&(right * (nx * d_tanh) + up * (ny * d_tanv))),
                ]
            })
        };

        let mut softmin_grad = |indices: &[usize], min_d: f64| -> [f64; 3] {
            let mut w_sum = 0.0_f64;
            let mut g_acc = [0.0_f64; 3];
            for &i in indices {
                let delta = ds[i] - min_d;
                if delta > 0.045 {
                    continue;
                }
                let g = grad_at(i);
                let w = (-delta * (1.0 / 0.008)).exp();
                w_sum += w;
                g_acc[0] += w * g[0];
                g_acc[1] += w * g[1];
                g_acc[2] += w * g[2];
            }
            if w_sum > 0.0 {
                let inv = 1.0 / w_sum;
                [g_acc[0] * inv, g_acc[1] * inv, g_acc[2] * inv]
            } else {
                [0.0; 3]
            }
        };

        if want_overall {
            const ALL: [usize; 24] = [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23,
            ];
            let og = softmin_grad(&ALL, overall_min);
            return ((overall_min, og), [(f64::INFINITY, [0.0; 3]); 4]);
        }

        const SIDES: [&[usize]; 4] = [
            &[0, 1, 2, 3, 4, 5, 6, 7, 8],
            &[9, 10, 11, 12, 13, 14, 15, 16, 17],
            &[0, 18, 19, 20, 9],
            &[8, 21, 22, 23, 17],
        ];
        let mut sides = [(f64::INFINITY, [0.0; 3]); 4];
        for (s_idx, indices) in SIDES.iter().enumerate() {
            let min_d = indices.iter().fold(f64::INFINITY, |m, &i| m.min(ds[i]));
            sides[s_idx].0 = min_d;
            if min_d <= active_thresh {
                sides[s_idx].1 = softmin_grad(indices, min_d);
            }
        }
        ((overall_min, [0.0; 3]), sides)
    }

    /// Per-side `(min_margin, [∂/∂yaw, ∂/∂pitch, ∂/∂fov_deg])` for `[top, bottom, left, right]`.
    pub(crate) fn pose_edge_constraints(
        &self,
        aspect: f64,
        pose: RenderPose,
        active_thresh: f64,
    ) -> [(f64, [f64; 3]); 4] {
        self.eval_perimeter(aspect, pose, active_thresh, false).1
    }

    /// Overall smooth pose margin and analytic gradient `(d_min, [∂/∂yaw, ∂/∂pitch, ∂/∂fov_deg])`.
    pub(crate) fn smooth_pose_margin_and_grad(
        &self,
        aspect: f64,
        pose: RenderPose,
    ) -> (f64, [f64; 3]) {
        self.eval_perimeter(aspect, pose, f64::INFINITY, true).0
    }
}

// ---- Cube-map geometry & rasterization primitives ----

#[inline(always)]
fn set_fine_raw(bits: &mut [u64], face: usize, ix: usize, iy: usize) {
    let idx = (face * N_FINE + iy) * N_FINE + ix;
    bits[idx >> 6] |= 1_u64 << (idx & 63);
}

#[inline(always)]
fn get_fine_raw(bits: &[u64], face: usize, ix: usize, iy: usize) -> bool {
    let idx = (face * N_FINE + iy) * N_FINE + ix;
    (bits[idx >> 6] >> (idx & 63)) & 1 != 0
}

#[inline]
fn pack_coarse(raw: &[u8]) -> Box<[u8]> {
    let mut out = vec![0_u8; raw.len().div_ceil(4)];
    for (i, &v) in raw.iter().enumerate() {
        out[i >> 2] |= (v & 3) << ((i & 3) * 2);
    }
    out.into_boxed_slice()
}

/// Cube-face mapping:
/// - `0 (+X)`: `ray = ( 1,  v,  u)`
/// - `1 (-X)`: `ray = (-1,  v, -u)`
/// - `2 (+Y)`: `ray = ( u,  1,  v)`
/// - `3 (-Y)`: `ray = ( u, -1, -v)`
/// - `4 (+Z)`: `ray = (-u,  v,  1)`
/// - `5 (-Z)`: `ray = ( u,  v, -1)`
#[inline]
fn face_uv_to_ray(face: usize, u: f64, v: f64) -> Vector3<f64> {
    let inv = 1.0 / (1.0 + u * u + v * v).sqrt();
    match face {
        0 => Vector3::new(inv, v * inv, u * inv),
        1 => Vector3::new(-inv, v * inv, -u * inv),
        2 => Vector3::new(u * inv, inv, v * inv),
        3 => Vector3::new(u * inv, -inv, -v * inv),
        4 => Vector3::new(-u * inv, v * inv, inv),
        _ => Vector3::new(u * inv, v * inv, -inv),
    }
}

#[inline]
fn ray_to_face_uv(r: Vector3<f64>) -> (usize, f64, f64) {
    let ax = r.x.abs();
    let ay = r.y.abs();
    let az = r.z.abs();
    if ax >= ay && ax >= az {
        if r.x >= 0.0 {
            let inv = 1.0 / r.x;
            (0, r.z * inv, r.y * inv)
        } else {
            let inv = 1.0 / (-r.x);
            (1, -r.z * inv, r.y * inv)
        }
    } else if ay >= az {
        if r.y >= 0.0 {
            let inv = 1.0 / r.y;
            (2, r.x * inv, r.z * inv)
        } else {
            let inv = 1.0 / (-r.y);
            (3, r.x * inv, -r.z * inv)
        }
    } else if r.z >= 0.0 {
        let inv = 1.0 / r.z;
        (4, -r.x * inv, r.y * inv)
    } else {
        let inv = 1.0 / (-r.z);
        (5, r.x * inv, r.y * inv)
    }
}

/// Center unit ray and provable upper bound on the geodesic circumradius of cube cell `(ix, iy)`
/// at face resolution `n`: `ρ ≤ (h / √2) / √(1 + u_min² + v_min²)`.
#[inline]
fn cell_center_and_radius(face: usize, ix: usize, iy: usize, n: usize) -> (Vector3<f64>, f64) {
    let h = 2.0 / n as f64;
    let uc = -1.0 + (ix as f64 + 0.5) * h;
    let vc = -1.0 + (iy as f64 + 0.5) * h;
    let c = face_uv_to_ray(face, uc, vc);
    let u_min = (uc.abs() - 0.5 * h).max(0.0);
    let v_min = (vc.abs() - 0.5 * h).max(0.0);
    let rho = (std::f64::consts::FRAC_1_SQRT_2 * h) / (1.0 + u_min * u_min + v_min * v_min).sqrt();
    (c, rho)
}

#[inline]
fn face_coords(face: usize, p: Vector3<f64>) -> (f64, f64, f64) {
    match face {
        0 => (p.x, p.z, p.y),
        1 => (-p.x, -p.z, p.y),
        2 => (p.y, p.x, p.z),
        3 => (-p.y, p.x, -p.z),
        4 => (p.z, -p.x, p.y),
        _ => (-p.z, p.x, p.y),
    }
}

/// Exact Cyrus-Beck clip of 3D segment `a -> b` against the exact cube-face planes
/// (`major >= |u_num|`, `major >= |v_num|`, `major > 0`).
///
/// Clipping against exact planes preserves the projected straight line; conservative
/// raster inflation is applied strictly inside [`supercover_walk`].
#[inline]
fn clip_segment_to_face(
    face: usize,
    a: Vector3<f64>,
    b: Vector3<f64>,
) -> Option<([f64; 2], [f64; 2])> {
    let (ma, ua, va) = face_coords(face, a);
    let (mb, ub, vb) = face_coords(face, b);
    if ma <= 1e-12 && mb <= 1e-12 {
        return None;
    }
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let clips = [
        (ma - ua, (mb - ub) - (ma - ua)),
        (ma + ua, (mb + ub) - (ma + ua)),
        (ma - va, (mb - vb) - (ma - va)),
        (ma + va, (mb + vb) - (ma + va)),
        (ma - 1e-12, mb - ma),
    ];
    for (f0, df) in clips {
        if df.abs() <= 1e-15 {
            if f0 < -1e-12 {
                return None;
            }
        } else {
            let t_root = -f0 / df;
            if df > 0.0 {
                t0 = t0.max(t_root);
            } else {
                t1 = t1.min(t_root);
            }
            if t0 > t1 + 1e-12 {
                return None;
            }
        }
    }
    let t0 = t0.clamp(0.0, 1.0);
    let t1 = t1.clamp(t0, 1.0);
    let m0 = ma + t0 * (mb - ma);
    let m1 = ma + t1 * (mb - ma);
    if m0 <= 1e-12 || m1 <= 1e-12 {
        return None;
    }
    let u0 = ((ua + t0 * (ub - ua)) / m0).clamp(-1.0, 1.0);
    let v0 = ((va + t0 * (vb - va)) / m0).clamp(-1.0, 1.0);
    let u1 = ((ua + t1 * (ub - ua)) / m1).clamp(-1.0, 1.0);
    let v1 = ((va + t1 * (vb - va)) / m1).clamp(-1.0, 1.0);
    Some(([u0, v0], [u1, v1]))
}

#[inline]
fn neighbor_cell(
    face: usize,
    ix: usize,
    iy: usize,
    dx: isize,
    dy: isize,
    n: usize,
) -> (usize, usize, usize) {
    let nx = ix as isize + dx;
    let ny = iy as isize + dy;
    let ni = n as isize;
    if nx >= 0 && nx < ni && ny >= 0 && ny < ni {
        return (face, nx as usize, ny as usize);
    }
    let h = 2.0 / n as f64;
    let u = -1.0 + (nx as f64 + 0.5) * h;
    let v = -1.0 + (ny as f64 + 0.5) * h;
    let r = face_uv_to_ray(face, u, v);
    let (nf, nu, nv) = ray_to_face_uv(r);
    let rix = (((nu + 1.0) * 0.5 * n as f64).floor() as isize).clamp(0, ni - 1) as usize;
    let riy = (((nv + 1.0) * 0.5 * n as f64).floor() as isize).clamp(0, ni - 1) as usize;
    (nf, rix, riy)
}

struct TopologyBoundaries {
    hole_witnesses: Vec<Vector3<f64>>,
    bnd_uncovered: Vec<(Vector3<f64>, f64)>,
    bnd_covered: Vec<Vector3<f64>>,
}

/// Single-pass connected components of the uncovered complement + boundary point extraction.
fn extract_topology_and_boundaries(fine_bits: &[u64], coarse_state: &[u8]) -> TopologyBoundaries {
    let mut bnd_uncovered = Vec::with_capacity(2048);
    let mut bnd_covered = Vec::with_capacity(2048);

    let coarse_count = 6 * N_COARSE * N_COARSE;
    let mut mixed_block_base = vec![usize::MAX; coarse_count];
    let mut next_node = coarse_count;
    for idx in 0..coarse_count {
        if coarse_state[idx] == COARSE_MIXED {
            mixed_block_base[idx] = next_node;
            next_node += COARSE_RATIO * COARSE_RATIO;
        }
    }

    let node_of_fine = |face: usize, ix: usize, iy: usize| -> Option<usize> {
        if get_fine_raw(fine_bits, face, ix, iy) {
            return None;
        }
        let cidx = (face * N_COARSE + iy / COARSE_RATIO) * N_COARSE + ix / COARSE_RATIO;
        if coarse_state[cidx] == COARSE_EMPTY {
            Some(cidx)
        } else {
            Some(mixed_block_base[cidx] + (iy % COARSE_RATIO) * COARSE_RATIO + (ix % COARSE_RATIO))
        }
    };

    let mut parent: Vec<usize> = (0..next_node).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut union = |a: usize, b: usize| {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    };

    const OFF8: [(isize, isize); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];

    for face in 0..6 {
        for cy in 0..N_COARSE {
            for cx in 0..N_COARSE {
                let cidx = (face * N_COARSE + cy) * N_COARSE + cx;
                let st = coarse_state[cidx];
                if st == COARSE_MIXED {
                    for ly in 0..COARSE_RATIO {
                        let iy = cy * COARSE_RATIO + ly;
                        for lx in 0..COARSE_RATIO {
                            let ix = cx * COARSE_RATIO + lx;
                            let me = get_fine_raw(fine_bits, face, ix, iy);
                            let u_node = mixed_block_base[cidx] + ly * COARSE_RATIO + lx;
                            let mut touches_other = false;
                            for (dx, dy) in OFF8 {
                                let (nf, nx, ny) = neighbor_cell(face, ix, iy, dx, dy, N_FINE);
                                if get_fine_raw(fine_bits, nf, nx, ny) != me {
                                    touches_other = true;
                                } else if !me && let Some(v_node) = node_of_fine(nf, nx, ny) {
                                    union(u_node, v_node);
                                }
                            }
                            if touches_other {
                                let (c, rho) = cell_center_and_radius(face, ix, iy, N_FINE);
                                if me {
                                    bnd_covered.push(c);
                                } else {
                                    bnd_uncovered.push((c, rho));
                                }
                            }
                        }
                    }
                } else {
                    let mut touches_diff = false;
                    for (dx, dy) in OFF8 {
                        let (nf, nx, ny) = neighbor_cell(face, cx, cy, dx, dy, N_COARSE);
                        let nidx = (nf * N_COARSE + ny) * N_COARSE + nx;
                        let nst = coarse_state[nidx];
                        if st == COARSE_EMPTY && nst == COARSE_EMPTY {
                            union(cidx, nidx);
                        } else if nst != st {
                            touches_diff = true;
                        }
                    }
                    if touches_diff {
                        let me = st == COARSE_FULL;
                        for ly in 0..COARSE_RATIO {
                            let iy = cy * COARSE_RATIO + ly;
                            for lx in 0..COARSE_RATIO {
                                if ly > 0
                                    && ly + 1 < COARSE_RATIO
                                    && lx > 0
                                    && lx + 1 < COARSE_RATIO
                                {
                                    continue;
                                }
                                let ix = cx * COARSE_RATIO + lx;
                                if OFF8.iter().any(|&(dx, dy)| {
                                    let (nf, nx, ny) = neighbor_cell(face, ix, iy, dx, dy, N_FINE);
                                    get_fine_raw(fine_bits, nf, nx, ny) != me
                                }) {
                                    let (c, rho) = cell_center_and_radius(face, ix, iy, N_FINE);
                                    if me {
                                        bnd_covered.push(c);
                                    } else {
                                        bnd_uncovered.push((c, rho));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut seen_root = vec![false; next_node];
    let mut witnesses = Vec::new();
    for face in 0..6 {
        for cy in 0..N_COARSE {
            for cx in 0..N_COARSE {
                let cidx = (face * N_COARSE + cy) * N_COARSE + cx;
                if coarse_state[cidx] == COARSE_EMPTY {
                    let r = find(&mut parent, cidx);
                    if !seen_root[r] {
                        seen_root[r] = true;
                        witnesses.push(cell_center_and_radius(face, cx, cy, N_COARSE).0);
                    }
                } else if coarse_state[cidx] == COARSE_MIXED {
                    for ly in 0..COARSE_RATIO {
                        let iy = cy * COARSE_RATIO + ly;
                        for lx in 0..COARSE_RATIO {
                            let ix = cx * COARSE_RATIO + lx;
                            if let Some(u_node) = node_of_fine(face, ix, iy) {
                                let r = find(&mut parent, u_node);
                                if !seen_root[r] {
                                    seen_root[r] = true;
                                    witnesses.push(cell_center_and_radius(face, ix, iy, N_FINE).0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    TopologyBoundaries {
        hole_witnesses: witnesses,
        bnd_uncovered,
        bnd_covered,
    }
}

/// Build the exact geodesic SDF on `6 × N_SDF × N_SDF` directly against exact fine boundary cells.
fn compute_geodesic_sdf(
    fine_bits: &[u64],
    bnd_uncovered: &[(Vector3<f64>, f64)],
    bnd_covered: &[Vector3<f64>],
    all_covered: bool,
) -> Box<[i16]> {
    let total = 6 * N_SDF * N_SDF;
    if all_covered {
        let v = (PI * SDF_SCALE).floor().min(i16::MAX as f64) as i16;
        return vec![v; total].into_boxed_slice();
    }

    let mut centers = vec![[0.0_f32; 3]; total];
    let mut is_cov = vec![false; total];
    for face in 0..6 {
        for iy in 0..N_SDF {
            for ix in 0..N_SDF {
                let idx = (face * N_SDF + iy) * N_SDF + ix;
                let h = 2.0 / N_SDF as f64;
                let u = -1.0 + (ix as f64 + 0.5) * h;
                let v = -1.0 + (iy as f64 + 0.5) * h;
                let c = face_uv_to_ray(face, u, v);
                centers[idx] = [c.x as f32, c.y as f32, c.z as f32];
                let fix = (((u + 1.0) * 0.5 * N_FINE as f64).floor() as isize)
                    .clamp(0, (N_FINE - 1) as isize) as usize;
                let fiy = (((v + 1.0) * 0.5 * N_FINE as f64).floor() as isize)
                    .clamp(0, (N_FINE - 1) as isize) as usize;
                is_cov[idx] = get_fine_raw(fine_bits, face, fix, fiy);
            }
        }
    }

    const UNSET: [f32; 3] = [0.0, 0.0, 0.0];
    let mut seed_unc = vec![UNSET; total];
    let mut seed_cov = vec![UNSET; total];
    const NB: usize = 8;
    let mut grouped: Vec<Vec<[f32; 3]>> = vec![Vec::new(); 6 * NB * NB];
    let mut max_fine_rho = 0.0_f64;

    let cell_of = |p: Vector3<f64>, n: usize| -> usize {
        let (f, u, v) = ray_to_face_uv(p);
        let ix =
            (((u + 1.0) * 0.5 * n as f64).floor() as isize).clamp(0, (n - 1) as isize) as usize;
        let iy =
            (((v + 1.0) * 0.5 * n as f64).floor() as isize).clamp(0, (n - 1) as isize) as usize;
        (f * n + iy) * n + ix
    };
    for &(p, rho) in bnd_uncovered {
        max_fine_rho = max_fine_rho.max(rho);
        let pf = [p.x as f32, p.y as f32, p.z as f32];
        grouped[cell_of(p, NB)].push(pf);
        let idx = cell_of(p, N_SDF);
        if seed_unc[idx] == UNSET || dot3(centers[idx], pf) > dot3(centers[idx], seed_unc[idx]) {
            seed_unc[idx] = pf;
        }
    }
    for &p in bnd_covered {
        let pf = [p.x as f32, p.y as f32, p.z as f32];
        let idx = cell_of(p, N_SDF);
        if seed_cov[idx] == UNSET || dot3(centers[idx], pf) > dot3(centers[idx], seed_cov[idx]) {
            seed_cov[idx] = pf;
        }
    }

    let mut buckets: Vec<([f32; 3], f32, f32, usize, usize)> = Vec::new();
    let mut pts: Vec<[f32; 3]> = Vec::new();
    for g in grouped {
        if g.is_empty() {
            continue;
        }
        let start = pts.len();
        let (mut sx, mut sy, mut sz) = (0.0_f64, 0.0_f64, 0.0_f64);
        for &p in &g {
            sx += f64::from(p[0]);
            sy += f64::from(p[1]);
            sz += f64::from(p[2]);
            pts.push(p);
        }
        let len = (sx * sx + sy * sy + sz * sz).sqrt().max(1e-12);
        let bc = [(sx / len) as f32, (sy / len) as f32, (sz / len) as f32];
        let min_dot = g.iter().fold(1.0_f32, |m, &p| m.min(dot3(bc, p)));
        let rad = f64::from(min_dot.clamp(-1.0, 1.0)).acos() + 1e-4;
        buckets.push((bc, rad.sin() as f32, rad.cos() as f32, start, pts.len()));
    }

    let sweep = |seeds: &mut [[f32; 3]]| {
        let mut relax = |face: usize, ix: usize, iy: usize, deltas: [(isize, isize); 4]| {
            let idx = (face * N_SDF + iy) * N_SDF + ix;
            let c = centers[idx];
            let mut best_v = seeds[idx];
            let mut best_d = if best_v == UNSET {
                -2.0_f32
            } else {
                dot3(c, best_v)
            };
            for (dx, dy) in deltas {
                let (nf, rix, riy) = neighbor_cell(face, ix, iy, dx, dy, N_SDF);
                let sv = seeds[(nf * N_SDF + riy) * N_SDF + rix];
                if sv != UNSET {
                    let d = dot3(c, sv);
                    if d > best_d {
                        best_d = d;
                        best_v = sv;
                    }
                }
            }
            seeds[idx] = best_v;
        };
        for face in 0..6 {
            for iy in 0..N_SDF {
                for ix in 0..N_SDF {
                    relax(face, ix, iy, [(-1, 0), (0, -1), (-1, -1), (1, -1)]);
                }
            }
        }
        for face in (0..6).rev() {
            for iy in (0..N_SDF).rev() {
                for ix in (0..N_SDF).rev() {
                    relax(face, ix, iy, [(1, 0), (0, 1), (1, 1), (-1, 1)]);
                }
            }
        }
    };
    sweep(&mut seed_unc);
    sweep(&mut seed_cov);

    let mut sdf = vec![0_i16; total].into_boxed_slice();
    for idx in 0..total {
        let c = centers[idx];
        let val = if !is_cov[idx] {
            if seed_cov[idx] != UNSET {
                -f64::from(dot3(c, seed_cov[idx]).clamp(-1.0, 1.0)).acos()
            } else {
                -PI
            }
        } else {
            let mut best_dot = if seed_unc[idx] != UNSET {
                dot3(c, seed_unc[idx]).clamp(-1.0, 1.0)
            } else {
                -1.0_f32
            };
            let mut best_sin = (1.0 - best_dot * best_dot).max(0.0).sqrt();
            for &(bc, b_sin, b_cos, start, end) in &buckets {
                let thresh = if best_dot < -b_cos {
                    -1.0_f32
                } else {
                    best_dot * b_cos - best_sin * b_sin - 1e-4
                };
                if dot3(c, bc) < thresh {
                    continue;
                }
                let mut improved = false;
                for &p in &pts[start..end] {
                    let d = dot3(c, p);
                    if d > best_dot {
                        best_dot = d;
                        improved = true;
                    }
                }
                if improved {
                    best_dot = best_dot.min(1.0);
                    best_sin = (1.0 - best_dot * best_dot).max(0.0).sqrt();
                }
            }
            f64::from(best_dot.clamp(-1.0, 1.0)).acos() - max_fine_rho
        };
        sdf[idx] = (val * SDF_SCALE)
            .floor()
            .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
    }
    sdf
}

#[inline(always)]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Conservatively mark every 1° yaw bin intersected by any non-empty coarse cube block.
///
/// Marks the full yaw interval spanned by each block's 4 corners (or all 360 bins if a block
/// touches a pole), guaranteeing zero false-negative yaw-bin misses.
fn compute_yaw_occupied_bins(coarse_state: &[u8]) -> [u64; 6] {
    let mut bins = [0_u64; 6];
    let h = 2.0 / N_COARSE as f64;
    let mark = |bins: &mut [u64; 6], bin: usize| {
        let b = bin % 360;
        bins[b >> 6] |= 1_u64 << (b & 63);
    };
    for face in 0..6 {
        for cy in 0..N_COARSE {
            let v0 = -1.0 + cy as f64 * h;
            let v1 = v0 + h;
            for cx in 0..N_COARSE {
                if coarse_state[(face * N_COARSE + cy) * N_COARSE + cx] == COARSE_EMPTY {
                    continue;
                }
                let u0 = -1.0 + cx as f64 * h;
                let u1 = u0 + h;
                // A block touching a pole (`+Y` or `-Y` face containing `(0, 0)`) spans all yaws.
                if (face == 2 || face == 3)
                    && u0 <= 1e-6
                    && u1 >= -1e-6
                    && v0 <= 1e-6
                    && v1 >= -1e-6
                {
                    return [u64::MAX; 6];
                }
                let mut yaws = [0.0_f64; 4];
                for (i, &(u, v)) in [(u0, v0), (u1, v0), (u1, v1), (u0, v1)].iter().enumerate() {
                    let r = face_uv_to_ray(face, u, v);
                    yaws[i] = (-r.x).atan2(-r.z);
                }
                let base = yaws[0];
                let mut lo = 0.0_f64;
                let mut hi = 0.0_f64;
                for &y in &yaws[1..] {
                    let d = (y - base + PI).rem_euclid(std::f64::consts::TAU) - PI;
                    lo = lo.min(d);
                    hi = hi.max(d);
                }
                // Pad by 1° on each side for conservative coarse coverage.
                let pad = 1.0_f64.to_radians();
                let start_deg = ((base + lo - pad + PI)
                    .rem_euclid(std::f64::consts::TAU)
                    .to_degrees()
                    .floor() as isize)
                    .rem_euclid(360) as usize;
                let span_deg = ((hi - lo + 2.0 * pad).to_degrees().ceil() as usize).min(360);
                for k in 0..=span_deg {
                    mark(&mut bins, start_deg + k);
                }
            }
        }
    }
    bins
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Calibration, Framing, Lens};
    use crate::projection::coverage::{exhaustive, stereo};
    use crate::projection::{CameraRig, Cylinder, Equirectangular, Panini, RigCamera};
    use crate::render::viewport::ViewportSize;

    fn assert_zero_black(cal: &Calibration, size: &ViewportSize, pose: RenderPose) {
        let maps = cal.surface_maps(size, pose);
        assert_eq!(exhaustive(&maps, size), 0, "black pixels at {pose:?}");
    }

    #[test]
    fn memory_footprint_stays_under_256_kib() {
        let input = PreparedInput::new(&stereo());
        let cube = CubeCoverage::build(&input).unwrap();
        assert!(
            cube.memory_bytes() < 256 * 1024,
            "CubeCoverage memory {} bytes exceeded 256 KiB budget",
            cube.memory_bytes()
        );
    }

    #[test]
    fn panini_axis_pitch_matches_production_sampling() {
        let mut panini = Panini::symmetric(1.5, 140.0, 60.0).unwrap();
        panini.axis_pitch = 20.0_f64.to_radians();
        let cal = Calibration::new(vec![Lens::flat(3840, 2160)], panini, Framing::default());
        let input = PreparedInput::new(&cal);
        let cube = CubeCoverage::build(&input).unwrap();
        let size = ViewportSize {
            width: 160,
            height: 90,
        };
        let aspect = 160.0 / 90.0;

        // Query at opposite pitch (-20°) lies outside the tilted Panini band and must be rejected.
        let outside = RenderPose {
            yaw: 0.0,
            pitch: (-20.0_f32).to_radians(),
            fov_degrees: 10.0,
        };
        assert!(
            !cube.is_covered(aspect, outside),
            "Panini axis_pitch sign mismatch: accepted uncovered opposite-pitch pose"
        );

        // Query centered on the tilted Panini band (+20°) must certify and produce zero black pixels.
        let inside = RenderPose {
            yaw: 0.0,
            pitch: 20.0_f32.to_radians(),
            fov_degrees: 30.0,
        };
        assert!(cube.is_covered(aspect, inside));
        assert_zero_black(&cal, &size, inside);
    }

    #[test]
    fn tight_kb4_polynomial_roots_never_false_accept() {
        // KB4 derivative minus threshold `0.99 - 0.6003 θ² + 0.091 θ⁴` has tight roots near
        // 1.816 rad (~104.03°). CubeCoverage must honor `NormalizedKb4::max_theta` exactly.
        let lens = Lens::fisheye(
            2000,
            2000,
            900.0,
            900.0,
            1000.0,
            1000.0,
            [-0.2001, 0.0182, 0.0, 0.0],
        );
        let cal = Calibration::new(vec![lens], CameraRig::single(), Framing::default());
        cal.validate().unwrap();
        let input = PreparedInput::new(&cal);
        let cube = CubeCoverage::build(&input).unwrap();

        let past_cutoff = RenderPose {
            yaw: 110.0_f32.to_radians(),
            pitch: 0.0,
            fov_degrees: 5.0,
        };
        assert!(
            !cube.is_covered(1.0, past_cutoff),
            "accepted pose beyond exact KB4 max_theta root"
        );
        assert!(cube.is_covered(
            1.0,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 30.0,
            },
        ));
    }

    #[test]
    fn diverse_calibrations_and_random_kb4_lenses_have_zero_black_pixels() {
        let mut tilted_stereo = stereo();
        tilted_stereo.framing.tilt = 20.0_f64.to_radians();
        tilted_stereo.framing.roll = 4.0_f64.to_radians();

        let lens = stereo().lenses[0].clone();
        let three_cam = Calibration::new(
            vec![lens.clone(), lens.clone(), lens],
            CameraRig {
                cameras: vec![
                    RigCamera {
                        rotation: [0.0, -1.0, 0.0],
                        seam_bias_rad: 0.0,
                    },
                    RigCamera {
                        rotation: [0.0, 0.0, 0.0],
                        seam_bias_rad: 0.0,
                    },
                    RigCamera {
                        rotation: [0.0, 1.0, 0.0],
                        seam_bias_rad: 0.0,
                    },
                ],
                blend_width_rad: 0.1,
            },
            Framing::default(),
        );
        let equirect = Calibration::new(
            vec![Lens::flat(3840, 1920)],
            Equirectangular {
                lon_min: -2.4,
                lon_max: 2.4,
                lat_min: -0.9,
                lat_max: 0.9,
            },
            Framing::default(),
        );
        let cyl_359 = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::symmetric_deg(359.0, 90.0),
            Framing::default(),
        );

        let size = ViewportSize {
            width: 128,
            height: 72,
        };
        let aspect = 128.0 / 72.0;

        let mut accepted = 0_usize;
        for cal in [tilted_stereo, three_cam, equirect, cyl_359] {
            let input = PreparedInput::new(&cal);
            let cube = CubeCoverage::build(&input).unwrap();
            for i in 0..48 {
                let pose = RenderPose {
                    yaw: -2.2 + (i * 19 % 48) as f32 * 0.095,
                    pitch: -0.6 + (i * 11 % 48) as f32 * 0.026,
                    fov_degrees: 15.0 + (i % 6) as f32 * 10.0,
                };
                if cube.is_covered(aspect, pose) {
                    assert_zero_black(&cal, &size, pose);
                    accepted += 1;
                }
            }
        }
        assert!(
            accepted > 40,
            "expected substantial accepted poses, got {accepted}"
        );

        // Randomized extreme KB4 lenses (including off-center principal points & strong k1..k4).
        let mut seed = 0x5EED_C0DE_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as u32) as f64 / u32::MAX as f64
        };
        let sq = ViewportSize {
            width: 80,
            height: 80,
        };
        for _ in 0..16 {
            let f = 350.0 + next() * 1400.0;
            let cx = 500.0 + (next() - 0.5) * 200.0;
            let cy = 500.0 + (next() - 0.5) * 200.0;
            let k = [
                (next() - 0.5) * 0.3,
                (next() - 0.5) * 0.1,
                (next() - 0.5) * 0.02,
                (next() - 0.5) * 0.005,
            ];
            let cal = Calibration::new(
                vec![Lens::fisheye(1000, 1000, f, f, cx, cy, k)],
                CameraRig::single(),
                Framing::default(),
            );
            if cal.validate().is_err() {
                continue;
            }
            let input = PreparedInput::new(&cal);
            let Ok(cube) = CubeCoverage::build(&input) else {
                continue;
            };
            for j in 0..24 {
                let pose = RenderPose {
                    yaw: -1.4 + (j * 7 % 24) as f32 * 0.12,
                    pitch: -1.0 + (j * 5 % 24) as f32 * 0.09,
                    fov_degrees: 10.0 + (j % 5) as f32 * 18.0,
                };
                if cube.is_covered(1.0, pose) {
                    assert_zero_black(&cal, &sq, pose);
                }
            }
        }
    }
}
