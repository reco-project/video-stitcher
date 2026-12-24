//! Real-time coverage motion controller backed by [`CubeCoverage`].
//!
//! Separates immutable spherical coverage geometry ([`CubeCoverage`]) from
//! stateful presentation kinematics (`state`, `detour_yaw_sign`, `fixed_point`),
//! providing smooth interactive wall-sliding (`constrain`) and acceleration-limited
//! certified braking (`advance`) with provably zero black pixels.

use super::cube::CubeCoverage;
use crate::{
    calibration::Calibration,
    geometry::{RenderPose, WorldPose},
    projection::{PreparedInput, SphericalMap},
    render::viewport::ViewportSize,
};
use nalgebra::Vector3;
use std::f64::consts::{PI, TAU};

const MIN_FOV: f32 = 1.0;
const MAX_FOV: f32 = 178.0;
const MAX_PITCH: f32 = std::f32::consts::FRAC_PI_2;
const CAP_MARGIN_DEG: f32 = 0.02;
const MAX_FRAME_SECONDS: f32 = 1.0e6;

const RATE: f32 = 0.9;
const ACCEL: f32 = 0.6;
const ZOOM_RATE: f32 = 30.0;

/// Minimum cosine alignment between remaining drag and boundary tangent before sliding begins
/// (`cos(64.5°) = 0.43`, stopping head-on wall pushes while reaching zero continuously).
const SLIDE_DEADZONE_COS: f32 = 0.43;
/// Alignment above which wall-slide runs at full tangential projection (`cos(56.6°) = 0.55`).
const SLIDE_FULL_COS: f32 = 0.55;
/// Maximum orthogonal-to-parallel ratio allowed for curvature-following inward recovery (`tan(45°)`).
const MAX_CURVE_ORTHO_RATIO: f32 = 1.0;
/// Angular clearance (> 2.4 × fine cube-cell circumradius) guaranteeing that every ray inside a
/// sphere-traced ball passes `CubeCoverage::is_covered`'s supercover raster walk, not just ray coverage.
const SUPERCOVER_CLEARANCE: f64 = 0.009;

#[inline]
fn step_brake_vel(v: [f32; 2], max_dv: f32) -> [f32; 2] {
    let spd = v[0].hypot(v[1]);
    if spd > max_dv {
        let s = (spd - max_dv) / spd;
        [v[0] * s, v[1] * s]
    } else {
        [0.0; 2]
    }
}

type FixedPointKey = [u32; 4];

#[inline]
fn fp_key(t: RenderPose, dt: f32) -> FixedPointKey {
    [
        t.yaw.to_bits(),
        t.pitch.to_bits(),
        t.fov_degrees.to_bits(),
        dt.to_bits(),
    ]
}

#[inline]
fn pose(yaw: f32, pitch: f32, fov_degrees: f32) -> RenderPose {
    RenderPose {
        yaw,
        pitch,
        fov_degrees,
    }
}

/// Real-time perspective coverage controller.
#[derive(Clone)]
pub(crate) struct Controller {
    cube: CubeCoverage,
    size: ViewportSize,
    aspect: f64,
    cap: f32,
    anchor: [f32; 2],
    state: Option<(RenderPose, [f32; 2], u64)>,
    /// Committed long-way yaw detour direction (`-1` or `+1`) when the shortest
    /// wrapped arc crosses an uncovered gap; `0` when tracking directly.
    detour_yaw_sign: i8,
    /// Latched `(target, dt)` fixed point when the previous full `advance` step produced
    /// bit-identical `(pose, vel, detour_yaw_sign)`.
    fixed_point: Option<FixedPointKey>,
}

impl Controller {
    /// Build a coverage controller for `calibration` and `size`, computing the
    /// connected vertical FOV cap and an interior certified anchor.
    pub(crate) fn new(calibration: &Calibration, size: &ViewportSize) -> Result<Self, String> {
        let started = std::time::Instant::now();
        calibration
            .validate()
            .map_err(|e| format!("invalid calibration for coverage: {e}"))?;
        size.validate()
            .map_err(|e| format!("invalid viewport size for coverage: {e}"))?;
        // Conservative upper bound of f32 and f64 aspect ratios (~1e-7 apart) so every
        // certified pose stays inside both `surface_maps` (`f32`) and CPU/GPU renderers (`f64`).
        let aspect =
            f64::from(size.aspect_ratio()).max(f64::from(size.width) / f64::from(size.height));
        let input = PreparedInput::new(calibration);
        let cube = CubeCoverage::build(&input)?;
        let (cap, anchor) = compute_cap_and_anchor(calibration, &input, &cube, aspect)?;
        log::info!(
            "Coverage motion: connected FOV cap {cap:.3} degrees, initialized in {:?}",
            started.elapsed()
        );
        Ok(Self {
            cube,
            size: size.clone(),
            aspect,
            cap,
            anchor,
            state: None,
            detour_yaw_sign: 0,
            fixed_point: None,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.state = None;
        self.detour_yaw_sign = 0;
        self.fixed_point = None;
    }

    pub(crate) fn matches_viewport(&self, size: &ViewportSize) -> bool {
        u64::from(self.size.width) * u64::from(size.height)
            == u64::from(size.width) * u64::from(self.size.height)
    }

    pub(crate) fn cap(&self) -> f32 {
        self.cap
    }

    #[cfg(test)]
    pub(crate) fn current(&self) -> Option<RenderPose> {
        self.state.map(|s| s.0)
    }

    #[cfg(test)]
    pub(crate) fn clone_reset(&self) -> Self {
        Self {
            state: None,
            detour_yaw_sign: 0,
            fixed_point: None,
            ..self.clone()
        }
    }

    #[inline]
    fn is_covered(&self, pose: RenderPose) -> bool {
        self.cube.is_covered(self.aspect, pose)
    }

    /// Signed unwrapped yaw delta from `from` to `to` along a coverage-passable arc,
    /// taking the opposite wrap when the shortest arc crosses an uncovered gap.
    pub(crate) fn preferred_yaw_delta(&self, from: RenderPose, to: RenderPose) -> f32 {
        let short_dy = wrap_angle(to.yaw - from.yaw);
        if short_dy.abs() < 1e-4 {
            return short_dy;
        }
        let check_fov = from.fov_degrees.min(to.fov_degrees);
        if self.arc_is_passable(from, short_dy, to.pitch, check_fov) {
            return short_dy;
        }
        let long_dy = if short_dy >= 0.0 {
            short_dy - std::f32::consts::TAU
        } else {
            short_dy + std::f32::consts::TAU
        };
        if self.arc_is_passable(from, long_dy, to.pitch, check_fov) {
            long_dy
        } else {
            short_dy
        }
    }

    /// Constrain direct interactive manipulation with smooth SDF wall-slide
    /// and local inward zoom-out recovery.
    pub(crate) fn constrain(
        &self,
        previous: RenderPose,
        mut requested: RenderPose,
    ) -> Result<RenderPose, String> {
        requested.fov_degrees = requested.fov_degrees.clamp(MIN_FOV, self.cap);
        requested.pitch = requested.pitch.clamp(-MAX_PITCH, MAX_PITCH);
        let prev_covered = self.is_covered(previous);
        if prev_covered {
            requested.yaw = previous.yaw + wrap_angle(requested.yaw - previous.yaw);
            if requested == previous {
                return Ok(requested);
            }
        }
        if self.is_covered(requested) {
            return Ok(requested);
        }

        let anchor = if prev_covered {
            previous
        } else {
            let fitted = self.find_nearest_covered(requested)?;
            if wrap_angle(previous.yaw - requested.yaw).abs() < 1e-6
                && (previous.pitch.clamp(-MAX_PITCH, MAX_PITCH) - requested.pitch).abs() < 1e-6
                && (previous.fov_degrees.clamp(MIN_FOV, self.cap) - requested.fov_degrees).abs()
                    < 1e-4
            {
                return Ok(fitted);
            }
            fitted
        };
        requested.yaw = anchor.yaw + wrap_angle(requested.yaw - anchor.yaw);

        // Case 1: pan, tilt, or zoom-in.
        if requested.fov_degrees <= anchor.fov_degrees + 1e-4 {
            let base = if requested.fov_degrees < anchor.fov_degrees - 1e-5 {
                let narrowed = RenderPose {
                    fov_degrees: requested.fov_degrees,
                    ..anchor
                };
                if self.is_covered(narrowed) {
                    narrowed
                } else {
                    anchor
                }
            } else {
                anchor
            };
            return Ok(self.constrain_pan(base, requested));
        }

        // Case 2: zooming out near a boundary. Resolve pan + wall-slide at the current FOV first
        // so coalesced pan+zoom preserves tangential motion, then nudge inward for the wider FOV.
        let cur = if (requested.yaw - anchor.yaw).abs() < 1e-7
            && (requested.pitch - anchor.pitch).abs() < 1e-7
        {
            anchor
        } else {
            let pan_req = pose(requested.yaw, requested.pitch, anchor.fov_degrees);
            if self.is_covered(pan_req) {
                pan_req
            } else {
                self.constrain_pan(anchor, pan_req)
            }
        };
        let try_full = pose(cur.yaw, cur.pitch, requested.fov_degrees);
        if self.is_covered(try_full) {
            return Ok(try_full);
        }

        let aspect_scale = (0.8 * self.aspect.max(1.0) as f32).clamp(1.0, 2.4);
        let max_shift =
            ((requested.fov_degrees - anchor.fov_degrees).to_radians() * aspect_scale).max(0.04);

        // Pass A: smooth SDF gradient ascent with zig-zag damping across narrow ridges.
        let mut p = try_full;
        let mut best_fov = bisect_max_fov(
            &self.cube,
            self.aspect,
            cur.yaw,
            cur.pitch,
            cur.fov_degrees,
            requested.fov_degrees,
            8,
        );
        let mut best_pose = pose(cur.yaw, cur.pitch, best_fov);
        let mut moved = 0.0_f32;
        let mut prev_dir: Option<[f32; 2]> = None;
        let mut step_cap = (max_shift * 0.25).clamp(0.004, 0.012);
        for _ in 0..14 {
            let remaining = (max_shift - moved).max(0.0);
            if remaining <= 1e-6 {
                break;
            }
            let (m, g) = self.cube.smooth_pose_margin_and_grad(self.aspect, p);
            let gn = g[0].hypot(g[1]);
            let (ux, uy) = if gn > 1e-6 {
                ((g[0] / gn) as f32, (g[1] / gn) as f32)
            } else {
                let (ty, tp) = (wrap_angle(self.anchor[0] - p.yaw), self.anchor[1] - p.pitch);
                let tl = ty.hypot(tp).max(1e-6);
                (ty / tl, tp / tl)
            };
            if let Some([px, py]) = prev_dir
                && ux * px + uy * py < 0.0
            {
                step_cap = (step_cap * 0.5).max(0.0015);
            }
            prev_dir = Some([ux, uy]);
            let need = if m < 0.0 {
                ((-m + 0.002) / gn.max(0.2)) as f32
            } else {
                0.003
            };
            let step = need.clamp(0.0015, step_cap).min(remaining);
            p.yaw += ux * step;
            p.pitch = (p.pitch + uy * step).clamp(-MAX_PITCH, MAX_PITCH);
            moved += step;
            if self.is_covered(p) {
                return Ok(self.bisect_segment(p, try_full, 8));
            }
            let probe = (best_fov + 1e-3).min(requested.fov_degrees);
            if self.is_covered(pose(p.yaw, p.pitch, probe)) {
                let f = bisect_max_fov(
                    &self.cube,
                    self.aspect,
                    p.yaw,
                    p.pitch,
                    probe,
                    requested.fov_degrees,
                    8,
                );
                if f > best_fov {
                    best_fov = f;
                    best_pose = pose(p.yaw, p.pitch, f);
                }
            }
        }

        // Pass B: bounded multi-direction fallback for narrow tilted/rolled corner ridges.
        let to_anchor = [
            wrap_angle(self.anchor[0] - cur.yaw),
            self.anchor[1] - cur.pitch,
        ];
        let to_anchor_len = to_anchor[0].hypot(to_anchor[1]);
        let mut best_full: Option<(f32, RenderPose)> = None;
        if to_anchor_len <= max_shift {
            let cand = pose(
                cur.yaw + to_anchor[0],
                self.anchor[1],
                requested.fov_degrees,
            );
            if self.is_covered(cand) {
                let flushed = self.bisect_segment(cand, try_full, 8);
                best_full = Some((
                    (flushed.yaw - cur.yaw).hypot(flushed.pitch - cur.pitch),
                    flushed,
                ));
            }
        }

        let probe_ring = |count: usize,
                          include_anchor: bool,
                          best_full: &mut Option<(f32, RenderPose)>,
                          best_fov: &mut f32,
                          best_pose: &mut RenderPose| {
            let total = count + usize::from(include_anchor && to_anchor_len > 1e-4);
            for k in 0..total {
                let [dx, dy] = if include_anchor && to_anchor_len > 1e-4 && k == 0 {
                    [to_anchor[0] / to_anchor_len, to_anchor[1] / to_anchor_len]
                } else {
                    let idx = k - usize::from(include_anchor && to_anchor_len > 1e-4);
                    let (s, c) = (idx as f32 * (std::f32::consts::TAU / count as f32)).sin_cos();
                    [c, s]
                };
                for scale in [1.0_f32, 0.5, 0.25, 0.1] {
                    let s = max_shift * scale;
                    let ny = cur.yaw + dx * s;
                    let np = (cur.pitch + dy * s).clamp(-MAX_PITCH, MAX_PITCH);
                    if best_full.is_none_or(|(bd, _)| s < bd)
                        && self.is_covered(pose(ny, np, requested.fov_degrees))
                    {
                        let flushed =
                            self.bisect_segment(pose(ny, np, requested.fov_degrees), try_full, 8);
                        let dist = (flushed.yaw - cur.yaw).hypot(flushed.pitch - cur.pitch);
                        if best_full.is_none_or(|(bd, _)| dist < bd) {
                            *best_full = Some((dist, flushed));
                        }
                        break;
                    }
                    if best_full.is_some() || *best_fov + 1e-3 >= requested.fov_degrees {
                        continue;
                    }
                    let probe = (*best_fov + 1e-3).min(requested.fov_degrees);
                    if self.is_covered(pose(ny, np, probe)) {
                        let f = bisect_max_fov(
                            &self.cube,
                            self.aspect,
                            ny,
                            np,
                            probe,
                            requested.fov_degrees,
                            8,
                        );
                        if f > *best_fov {
                            *best_fov = f;
                            *best_pose = pose(ny, np, f);
                        }
                    }
                }
            }
        };

        probe_ring(16, true, &mut best_full, &mut best_fov, &mut best_pose);
        if let Some((_, p)) = best_full {
            return Ok(p);
        }
        if best_fov <= cur.fov_degrees + 1e-4 {
            probe_ring(64, false, &mut best_full, &mut best_fov, &mut best_pose);
            if let Some((_, p)) = best_full {
                return Ok(p);
            }
        }
        // On a local FOV plateau, glide inward toward `self.anchor` so zoom-out never stalls.
        if best_fov <= cur.fov_degrees + 1e-4 && cur.fov_degrees + 1e-3 < requested.fov_degrees {
            let cur_dist = to_anchor_len;
            let mut best_glide: Option<(f32, RenderPose)> = None;
            for k in 0..17 {
                let [dx, dy] = if k == 0 && to_anchor_len > 1e-4 {
                    [to_anchor[0] / to_anchor_len, to_anchor[1] / to_anchor_len]
                } else {
                    let (s, c) = (k as f32 * (std::f32::consts::TAU / 16.0)).sin_cos();
                    [c, s]
                };
                let far = pose(
                    cur.yaw + dx * max_shift,
                    (cur.pitch + dy * max_shift).clamp(-MAX_PITCH, MAX_PITCH),
                    cur.fov_degrees,
                );
                let reach = if self.is_covered(far) {
                    far
                } else {
                    self.bisect_segment(cur, far, 6)
                };
                let d = wrap_angle(self.anchor[0] - reach.yaw).hypot(self.anchor[1] - reach.pitch);
                if d < cur_dist - 1e-4 && best_glide.is_none_or(|(bd, _)| d < bd) {
                    best_glide = Some((d, reach));
                }
            }
            if let Some((_, p)) = best_glide {
                return Ok(p);
            }
        }
        Ok(best_pose)
    }

    /// Advance smooth presentation motion toward `requested` for monotonic frame `index`.
    pub(crate) fn advance(
        &mut self,
        calibration: &Calibration,
        requested: WorldPose,
        index: u64,
        frame_seconds: f32,
    ) -> Result<RenderPose, String> {
        self.advance_inner::<true>(calibration, requested, index, frame_seconds)
    }

    fn advance_inner<const ALLOW_STATIONARY_FAST_PATH: bool>(
        &mut self,
        calibration: &Calibration,
        requested: WorldPose,
        index: u64,
        frame_seconds: f32,
    ) -> Result<RenderPose, String> {
        if !frame_seconds.is_finite()
            || frame_seconds <= 0.0
            || frame_seconds > MAX_FRAME_SECONDS
            || !requested.yaw.is_finite()
            || !requested.pitch.is_finite()
            || !requested.fov_degrees.is_finite()
            || !(MIN_FOV..=179.0).contains(&requested.fov_degrees)
        {
            return Err("invalid coverage request or frame duration".into());
        }
        if let Some((pose, _, previous_index)) = self.state {
            if index == previous_index {
                return Ok(pose);
            }
            if Some(index) != previous_index.checked_add(1) {
                return Err("coverage presentation clock is discontinuous".into());
            }
        }

        let mut target = calibration.world_to_render_pose(requested);
        target.fov_degrees = target.fov_degrees.clamp(MIN_FOV, self.cap);
        target.pitch = target.pitch.clamp(-MAX_PITCH, MAX_PITCH);

        let (prev, vel) = match self.state {
            None => {
                let init = if self.is_covered(target) {
                    target
                } else {
                    self.find_nearest_covered(target)?
                };
                self.fixed_point = None;
                self.state = Some((init, [0.0; 2], index));
                return Ok(init);
            }
            Some((prev, vel, _)) => (prev, vel),
        };

        let key = fp_key(target, frame_seconds);
        if ALLOW_STATIONARY_FAST_PATH && self.fixed_point == Some(key) {
            self.state = Some((prev, vel, index));
            return Ok(prev);
        }
        self.fixed_point = None;

        if ALLOW_STATIONARY_FAST_PATH && vel == [0.0; 2] && target.fov_degrees == prev.fov_degrees {
            let dy_short = wrap_angle(target.yaw - prev.yaw);
            let dp = target.pitch - prev.pitch;
            if dy_short.hypot(dp) < 1e-6 {
                let next = RenderPose {
                    yaw: prev.yaw + 0.0,
                    pitch: (prev.pitch + 0.0).clamp(-MAX_PITCH, MAX_PITCH),
                    fov_degrees: prev.fov_degrees,
                };
                self.detour_yaw_sign = 0;
                self.state = Some((next, [0.0; 2], index));
                return Ok(next);
            }
        }

        let prev_detour_sign = self.detour_yaw_sign;
        let dt = frame_seconds;
        let max_dfov = ZOOM_RATE * dt;
        let next_fov =
            (target.fov_degrees - prev.fov_degrees).clamp(-max_dfov, max_dfov) + prev.fov_degrees;
        let base_fov = next_fov.min(prev.fov_degrees);

        let dy = self.choose_yaw_delta(prev, target.yaw, target.pitch, base_fov);
        let dp = target.pitch - prev.pitch;
        let dist_target = dy.hypot(dp);
        let goal_dir = if dist_target > 1e-5 {
            [dy / dist_target, dp / dist_target]
        } else {
            [0.0; 2]
        };
        let desired_vel = if dist_target < 1e-6 {
            [0.0; 2]
        } else {
            let v_mag = (2.0 * ACCEL * dist_target)
                .sqrt()
                .min(RATE)
                .min(dist_target / dt);
            [v_mag * goal_dir[0], v_mag * goal_dir[1]]
        };

        let max_dv = ACCEL * dt;
        let cand_raw = clamp_accel_and_rate(vel, desired_vel, max_dv, RATE);

        // O(1) interior fast-path: if the entire braking path stays strictly inside the
        // provably covered geodesic ball around `prev`, accept `cand_raw` without SDF gradients.
        let (chosen_vel, vel_certified) = if self.braking_inside_ball(prev, cand_raw, base_fov, dt)
        {
            (cand_raw, true)
        } else {
            let cur_spd = vel[0].hypot(vel[1]);
            let v_brake = step_brake_vel(vel, max_dv);

            // Multi-constraint discrete-time CBF over all 4 viewport edges + ±MAX_PITCH poles.
            let edges = self.cube.pose_edge_constraints(
                self.aspect,
                pose(prev.yaw, prev.pitch, base_fov),
                0.85,
            );
            let a_eff = 0.80 * ACCEL;
            let adt = a_eff * dt;
            let brake_v_max = |d: f32| -> f32 {
                if d > 1e-4 {
                    (adt * adt + 2.0 * a_eff * d).sqrt() - adt
                } else {
                    0.0
                }
            };

            let des_spd = desired_vel[0].hypot(desired_vel[1]).max(1e-6);
            let mut hs = [(0.0_f32, 0.0_f32, 0.0_f32); 6];
            let mut hs_len = 0_usize;
            for (idx, &(m_i, g_i)) in edges.iter().enumerate() {
                let gn = g_i[0].hypot(g_i[1]);
                if gn > 1e-5 {
                    let (nx, ny) = ((g_i[0] / gn) as f32, (g_i[1] / gn) as f32);
                    let v_into = -(desired_vel[0] * nx + desired_vel[1] * ny);
                    // Ignore edges nearly tangent to desired motion (cos < 0.08, ~4.5°) when
                    // adding the braking cushion so full-cap horizontal panning is never choked.
                    if v_into <= 0.08 * des_spd && m_i > -0.003 {
                        continue;
                    }
                    let edge_cushion = if v_into > 0.08 * des_spd {
                        0.003 + 0.009 * f64::from((cur_spd / RATE).min(1.0))
                    } else {
                        0.0
                    };
                    let d = ((m_i - edge_cushion) / gn) as f32;
                    let vmax = if d > 1e-4 {
                        brake_v_max(d)
                    } else if cur_spd > 0.02 && edges[idx ^ 1].0 > 0.015 {
                        // Gentle inward bend while moving along a curved wall (when the opposite
                        // edge has room) keeps straight braking chords inside the curve at speed.
                        -((2.0 * a_eff * (-d).max(0.0)).sqrt().min(0.22))
                    } else {
                        0.0
                    };
                    hs[hs_len] = (nx, ny, vmax);
                    hs_len += 1;
                }
            }
            hs[hs_len] = (0.0, -1.0, brake_v_max((MAX_PITCH - prev.pitch).max(0.0)));
            hs[hs_len + 1] = (0.0, 1.0, brake_v_max((prev.pitch + MAX_PITCH).max(0.0)));
            hs_len += 2;

            let mut steered = desired_vel;
            for _ in 0..3 {
                for &(nx, ny, vmax) in &hs[..hs_len] {
                    let v_out = -(steered[0] * nx + steered[1] * ny);
                    if v_out > vmax {
                        steered[0] += nx * (v_out - vmax);
                        steered[1] += ny * (v_out - vmax);
                    }
                }
            }

            let cand_cbf = clamp_accel_and_rate(vel, steered, max_dv, RATE);
            let cbf_spd = cand_cbf[0].hypot(cand_cbf[1]);
            let cbf_prog = cand_cbf[0] * goal_dir[0] + cand_cbf[1] * goal_dir[1];
            let cbf_ok = dist_target <= 1e-5 || (cbf_spd > 1e-6 && cbf_prog > 0.035 * cbf_spd);
            // When pinched between opposing walls (e.g. full-cap cylinder panning where top and
            // bottom edges sit on the horizon), prefer direct straight motion if braking-safe so
            // coarse SDF quantization on the opposing walls cannot induce pitch wobble.
            let pinched_corridor = (edges[0].0 < 0.01 && edges[1].0 < 0.01)
                || (edges[2].0 < 0.01 && edges[3].0 < 0.01);

            if pinched_corridor && self.braking_safe(prev, cand_raw, base_fov, dt) {
                (cand_raw, true)
            } else if cbf_ok && self.braking_safe(prev, cand_cbf, base_fov, dt) {
                (cand_cbf, true)
            } else if (!cbf_ok || cand_raw != cand_cbf)
                && !pinched_corridor
                && self.braking_safe(prev, cand_raw, base_fov, dt)
            {
                (cand_raw, true)
            } else {
                let mut rotated = None;
                // Only probe rotated escape angles at low speed (e.g. centering into a narrow
                // stereo V-notch at full cap); at high speed, CBF + braking bisection keeps
                // deceleration strictly within ACCEL.
                if cur_spd <= 2.0 * max_dv {
                    // Search progressively wider escape angles when stopped against a steeply
                    // angled curved wall (e.g. tilted cylinder horizon or stereo V-notch),
                    // picking the braking-safe direction with best forward progress.
                    for abs_deg in [25.0_f32, 45.0, 65.0, 78.0, 86.0] {
                        let mut best_prog = f32::NEG_INFINITY;
                        for deg in [-abs_deg, abs_deg] {
                            let (s, c) = deg.to_radians().sin_cos();
                            let rot = [
                                desired_vel[0] * c - desired_vel[1] * s,
                                desired_vel[0] * s + desired_vel[1] * c,
                            ];
                            let cand = clamp_accel_and_rate(vel, rot, max_dv, RATE);
                            let cspd = cand[0].hypot(cand[1]);
                            let prog = cand[0] * goal_dir[0] + cand[1] * goal_dir[1];
                            if cspd > 1e-6
                                && prog > 0.035 * cspd
                                && prog > best_prog
                                && self.braking_safe(prev, cand, base_fov, dt)
                            {
                                best_prog = prog;
                                rotated = Some(cand);
                            }
                        }
                        if rotated.is_some() {
                            break;
                        }
                    }
                }
                if let Some(v) = rotated {
                    (v, true)
                } else if self.braking_safe(prev, v_brake, base_fov, dt) {
                    let target_v = if cbf_ok { cand_cbf } else { cand_raw };
                    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
                    for _ in 0..3 {
                        let mid = 0.5 * (lo + hi);
                        let vm = [
                            v_brake[0] + (target_v[0] - v_brake[0]) * mid,
                            v_brake[1] + (target_v[1] - v_brake[1]) * mid,
                        ];
                        if self.braking_safe(prev, vm, base_fov, dt) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    (
                        [
                            v_brake[0] + (target_v[0] - v_brake[0]) * lo,
                            v_brake[1] + (target_v[1] - v_brake[1]) * lo,
                        ],
                        true,
                    )
                } else {
                    (v_brake, false)
                }
            }
        };

        let next_yaw = (f64::from(prev.yaw) + f64::from(chosen_vel[0]) * f64::from(dt)) as f32;
        let raw_next_pitch =
            (f64::from(prev.pitch) + f64::from(chosen_vel[1]) * f64::from(dt)) as f32;
        let next_pitch = raw_next_pitch.clamp(-MAX_PITCH, MAX_PITCH);
        let pitch_unclamped = raw_next_pitch.abs() <= MAX_PITCH;

        let (chosen_fov, fov_certified) = if next_fov <= base_fov {
            (base_fov, vel_certified)
        } else if self.braking_safe(prev, chosen_vel, next_fov, dt) {
            (next_fov, true)
        } else {
            let (mut lo, mut hi) = (base_fov, next_fov);
            for _ in 0..3 {
                let mid = 0.5 * (lo + hi);
                if self.braking_safe(prev, chosen_vel, mid, dt) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            (lo, vel_certified)
        };

        let proposed = pose(next_yaw, next_pitch, chosen_fov);
        let actual = if (fov_certified && pitch_unclamped) || self.is_covered(proposed) {
            proposed
        } else {
            self.bisect_segment(prev, proposed, 8)
        };
        let actual_vel = if pose_bits_eq(actual, proposed) && pitch_unclamped {
            chosen_vel
        } else {
            [
                ((f64::from(actual.yaw) - f64::from(prev.yaw)) / f64::from(dt)) as f32,
                ((f64::from(actual.pitch) - f64::from(prev.pitch)) / f64::from(dt)) as f32,
            ]
        };
        if pose_bits_eq(actual, prev)
            && actual_vel[0].to_bits() == vel[0].to_bits()
            && actual_vel[1].to_bits() == vel[1].to_bits()
            && self.detour_yaw_sign == prev_detour_sign
        {
            self.fixed_point = Some(key);
        }
        self.state = Some((actual, actual_vel, index));
        Ok(actual)
    }

    /// Provably conservative lower bound on spherical angular clearance (radians) from every ray
    /// of the perspective frustum to the nearest uncovered fine cell.
    ///
    /// Covers the viewport rectangle with 4 tangent-plane strips along its longer axis; because
    /// `p · c_i` is unimodal in the strip coordinate and decreasing in the orthogonal coordinate,
    /// its minimum over each strip is attained strictly at the strip corners.
    #[inline]
    fn frustum_clearance_lower_bound(&self, pose: RenderPose) -> f64 {
        let tan_v = (f64::from(pose.fov_degrees) * 0.5).to_radians().tan();
        let tan_h = tan_v * self.aspect;
        let (right, up, forward) =
            SphericalMap::perspective_basis(f64::from(pose.yaw), f64::from(pose.pitch));
        let (long_axis, long_half, short_half) = if tan_h >= tan_v {
            (right, tan_h, tan_v)
        } else {
            (up, tan_v, tan_h)
        };
        let w = long_half * 0.25;
        let c_orth = 1.0 + short_half * short_half;
        let mut min_clear = f64::INFINITY;
        for m in [-3.0_f64, -1.0, 1.0, 3.0] {
            let xi = m * w;
            let ci_norm = (xi * xi + 1.0).sqrt();
            let center = (forward + long_axis * xi) / ci_norm;
            let x_lo = xi - w;
            let x_hi = xi + w;
            let cos_lo = (x_lo * xi + 1.0) / ((x_lo * x_lo + c_orth).sqrt() * ci_norm);
            let cos_hi = (x_hi * xi + 1.0) / ((x_hi * x_hi + c_orth).sqrt() * ci_norm);
            let r_i = cos_lo.min(cos_hi).clamp(-1.0, 1.0).acos();
            let clear = self.cube.sdf_lower_bound(center) - r_i;
            if clear < min_clear {
                min_clear = clear;
                if min_clear <= 0.0 {
                    return min_clear;
                }
            }
        }
        min_clear
    }

    /// Provably conservative O(1) interior ball check for an entire braking trajectory.
    #[inline]
    fn braking_inside_ball(&self, prev: RenderPose, cand_v: [f32; 2], fov: f32, dt: f32) -> bool {
        let dt_f = f64::from(dt);
        let vx = f64::from(cand_v[0]);
        let vy = f64::from(cand_v[1]);
        let spd = vx.hypot(vy);
        let total_d = braking_distance(spd, dt_f);
        if spd > 1e-6 {
            let end_pitch = f64::from(prev.pitch) + vy * dt_f + (vy / spd) * total_d;
            if end_pitch.abs() > f64::from(MAX_PITCH) && end_pitch * vy > 0.0 {
                return false;
            }
        }
        // Exact SO(3) rotation upper bound for Euler (yaw, pitch) motion: Δθ <= |Δyaw| + |Δpitch|.
        // Subtract `SUPERCOVER_CLEARANCE` (> 2.4 × fine cell circumradius) so every pose inside
        // the ball is guaranteed to pass `is_covered`'s supercover walk, not merely ray coverage.
        let rot_scale = if spd > 1e-9 {
            (vx.abs() + vy.abs()) / spd
        } else {
            1.0
        };
        let pose = RenderPose {
            fov_degrees: fov,
            ..prev
        };
        self.frustum_clearance_lower_bound(pose) - SUPERCOVER_CLEARANCE
            >= rot_scale * (spd * dt_f + total_d) + 3e-4
    }

    /// Certified braking lookahead verifying `p0` and every discrete deceleration step to rest
    /// stay covered using the exact bit-for-bit `f32` integration of `advance()`.
    ///
    /// Because every fast-reject check evaluates an exact discrete braking frame and sphere
    /// tracing uses the L1 SO(3) rotation bound plus supercover margin, the inductive braking
    /// tail on the next frame is guaranteed to remain covered at any frame rate.
    fn braking_safe(&self, prev: RenderPose, cand_v: [f32; 2], fov: f32, dt: f32) -> bool {
        if self.braking_inside_ball(prev, cand_v, fov, dt) {
            return true;
        }
        let dt_f = f64::from(dt);
        let max_dv_f32 = ACCEL * dt;
        let raw_p0_pitch = (f64::from(prev.pitch) + f64::from(cand_v[1]) * dt_f) as f32;
        if raw_p0_pitch.abs() > MAX_PITCH && raw_p0_pitch * cand_v[1] > 0.0 {
            return false;
        }
        let p0 = RenderPose {
            yaw: (f64::from(prev.yaw) + f64::from(cand_v[0]) * dt_f) as f32,
            pitch: raw_p0_pitch.clamp(-MAX_PITCH, MAX_PITCH),
            fov_degrees: fov,
        };
        let v1 = step_brake_vel(cand_v, max_dv_f32);
        if v1[0] == 0.0 && v1[1] == 0.0 {
            return self.is_covered(p0);
        }

        // Pre-simulate exact discrete f32 braking frames (O(steps) scalar adds, ~0.1 us) to
        // check polar bounds and fast-reject using ONLY exact discrete frames (endpoint + mid).
        let est_mid = (cand_v[0].hypot(cand_v[1]) / max_dv_f32.max(1e-9)).floor() as usize / 2;
        let mut cy = p0.yaw;
        let mut cp = p0.pitch;
        let mut cv = v1;
        let mut steps = 0_usize;
        let mut p_mid = None;
        while cv[0] != 0.0 || cv[1] != 0.0 {
            steps += 1;
            let np_raw = (f64::from(cp) + f64::from(cv[1]) * dt_f) as f32;
            if np_raw.abs() > MAX_PITCH && np_raw * cv[1] > 0.0 {
                return false;
            }
            cy = (f64::from(cy) + f64::from(cv[0]) * dt_f) as f32;
            cp = np_raw.clamp(-MAX_PITCH, MAX_PITCH);
            if steps == est_mid {
                p_mid = Some(RenderPose {
                    yaw: cy,
                    pitch: cp,
                    fov_degrees: fov,
                });
            }
            cv = step_brake_vel(cv, max_dv_f32);
        }
        let p_end = RenderPose {
            yaw: cy,
            pitch: cp,
            fov_degrees: fov,
        };
        if !self.is_covered(p_end) || !self.is_covered(p0) {
            return false;
        }
        if let Some(mid) = p_mid
            && steps > 2
            && !self.is_covered(mid)
        {
            return false;
        }

        // Walk every exact discrete braking frame, skipping provably-interior L1 spans via
        // 4-strip frustum sphere tracing and sub-stepping narrow FOV spans where `step_d > max_step`.
        let max_step = (horizontal_fov_rad(self.aspect, fov) * 0.65).clamp(1e-3, 0.08);
        let r0 = self.frustum_clearance_lower_bound(p0) - SUPERCOVER_CLEARANCE;
        let use_sphere_trace = r0 > -0.02;
        let mut safe_l1 = r0.max(0.0);
        let mut l1_d = 0.0_f64;
        let mut cy = p0.yaw;
        let mut cp = p0.pitch;
        let mut cv = v1;
        let mut step_idx = 0_usize;
        while cv[0] != 0.0 || cv[1] != 0.0 {
            step_idx += 1;
            let ny = (f64::from(cy) + f64::from(cv[0]) * dt_f) as f32;
            let np =
                ((f64::from(cp) + f64::from(cv[1]) * dt_f) as f32).clamp(-MAX_PITCH, MAX_PITCH);
            let step_l1 =
                (f64::from(ny) - f64::from(cy)).abs() + (f64::from(np) - f64::from(cp)).abs();
            let prev_l1 = l1_d;
            l1_d += step_l1;
            if l1_d > safe_l1 {
                let step_d = f64::from(cv[0]).hypot(f64::from(cv[1])) * dt_f;
                if step_d > max_step {
                    let sub = (step_d / max_step).ceil() as usize;
                    for j in 1..sub {
                        let frac = j as f64 / sub as f64;
                        if prev_l1 + step_l1 * frac > safe_l1 {
                            let qj = RenderPose {
                                yaw: (f64::from(cy) + (f64::from(ny) - f64::from(cy)) * frac)
                                    as f32,
                                pitch: ((f64::from(cp) + (f64::from(np) - f64::from(cp)) * frac)
                                    as f32)
                                    .clamp(-MAX_PITCH, MAX_PITCH),
                                fov_degrees: fov,
                            };
                            if !self.is_covered(qj) {
                                return false;
                            }
                        }
                    }
                }
                if step_idx < steps {
                    let q = RenderPose {
                        yaw: ny,
                        pitch: np,
                        fov_degrees: fov,
                    };
                    if !self.is_covered(q) {
                        return false;
                    }
                    if use_sphere_trace {
                        let r_free = self.frustum_clearance_lower_bound(q) - SUPERCOVER_CLEARANCE;
                        if r_free > 0.0 {
                            safe_l1 = safe_l1.max(l1_d + r_free);
                        }
                    }
                }
            }
            cy = ny;
            cp = np;
            cv = step_brake_vel(cv, max_dv_f32);
        }
        true
    }

    fn choose_yaw_delta(
        &mut self,
        prev: RenderPose,
        target_yaw: f32,
        target_pitch: f32,
        fov: f32,
    ) -> f32 {
        let dy_short = wrap_angle(target_yaw - prev.yaw);
        if dy_short.abs() < 1e-5 {
            self.detour_yaw_sign = 0;
            return dy_short;
        }
        let dy_alt = dy_short - dy_short.signum() * std::f32::consts::TAU;
        // O(1) fast-path: if the opposite long-way wrap crosses an uncovered yaw bin (true on
        // all stereo and <=180° rigs), detouring the long way is impossible — skip arc checks!
        if !self.cube.yaw_arc_has_support(prev.yaw, dy_alt) {
            self.detour_yaw_sign = 0;
            return dy_short;
        }
        let short_sign = dy_short.signum() as i8;
        if self.arc_is_passable(prev, dy_short, target_pitch, fov) {
            if self.detour_yaw_sign != 0 && short_sign != self.detour_yaw_sign {
                let margin_fov = (fov * 1.05).min(self.cap);
                let clearly_clear = dy_short.abs() <= std::f32::consts::PI - 0.25
                    && self.arc_is_passable(prev, dy_short, target_pitch, margin_fov);
                if !clearly_clear && self.arc_is_passable(prev, dy_alt, target_pitch, fov) {
                    return dy_alt;
                }
            }
            self.detour_yaw_sign = 0;
            return dy_short;
        }
        if self.arc_is_passable(prev, dy_alt, target_pitch, fov) {
            self.detour_yaw_sign = dy_alt.signum() as i8;
            return dy_alt;
        }
        self.detour_yaw_sign = 0;
        dy_short
    }

    fn arc_is_passable(&self, prev: RenderPose, dy: f32, target_pitch: f32, fov: f32) -> bool {
        let hfov = horizontal_fov_rad(self.aspect, fov);
        if dy.abs() < (hfov * 0.25).min(0.02) as f32 {
            return true;
        }
        if !self.cube.yaw_arc_has_support(prev.yaw, dy) {
            return false;
        }
        let vfov = f64::from(fov).to_radians() as f32;
        let max_step = (hfov * 0.65).clamp(1e-3, 0.14);
        let steps = ((f64::from(dy.abs()) / max_step).ceil() as usize).max(4);
        let step_dy = dy.abs() / steps as f32;

        // Track a continuous pitch corridor from `prev.pitch` to `target_pitch` so tilted
        // horizons (e.g. 25°-tilted 360° cylinders) pass smoothly while adjacent samples can
        // never teleport across a rolled partial-cylinder seam slit.
        let max_dp = (step_dy * 1.2 + vfov * 0.4).min(0.35);
        let mut cur_y = prev.yaw;
        let mut cur_p = prev.pitch;
        for k in 1..=steps {
            let t = k as f32 / steps as f32;
            let yaw = prev.yaw + dy * t;
            let lerp_p =
                (prev.pitch + (target_pitch - prev.pitch) * t).clamp(-MAX_PITCH, MAX_PITCH);
            let pref_p = lerp_p.clamp(cur_p - max_dp, cur_p + max_dp);
            let step_ok = |cand_p: f32| -> bool {
                self.is_covered(RenderPose {
                    yaw,
                    pitch: cand_p,
                    fov_degrees: fov,
                }) && self.is_covered(RenderPose {
                    yaw: 0.5 * (cur_y + yaw),
                    pitch: 0.5 * (cur_p + cand_p),
                    fov_degrees: fov,
                })
            };
            if step_ok(pref_p) {
                cur_y = yaw;
                cur_p = pref_p;
                continue;
            }
            let mut best_p = pref_p;
            let mut best_d = f64::NEG_INFINITY;
            for j in -3..=3 {
                let p = (cur_p + max_dp * (j as f32 / 3.0)).clamp(-MAX_PITCH, MAX_PITCH);
                let (_, _, f) = SphericalMap::perspective_basis(f64::from(yaw), f64::from(p));
                let d = self.cube.sdf_smooth(f);
                if d > best_d {
                    (best_d, best_p) = (d, p);
                }
            }
            if best_d <= 0.0 || !step_ok(best_p) {
                return false;
            }
            cur_y = yaw;
            cur_p = best_p;
        }
        // Verify vertical continuity from the corridor endpoint `cur_p` to `target_pitch`.
        let v_gap = (target_pitch - cur_p).abs();
        let v_step = (vfov * 0.5).max(0.02);
        if v_gap > v_step {
            let v_steps = (v_gap / v_step).ceil() as usize;
            let end_yaw = prev.yaw + dy;
            for j in 1..v_steps {
                let p = cur_p + (target_pitch - cur_p) * (j as f32 / v_steps as f32);
                if !self.is_covered(RenderPose {
                    yaw: end_yaw,
                    pitch: p,
                    fov_degrees: fov,
                }) {
                    return false;
                }
            }
        }
        true
    }

    fn constrain_pan(&self, base: RenderPose, requested: RenderPose) -> RenderPose {
        let step_span = (requested.yaw - base.yaw).hypot(requested.pitch - base.pitch);
        let hfov = horizontal_fov_rad(self.aspect, base.fov_degrees);
        // Scale near-wall probe to ~0.1% of horizontal FOV so tight 1° FOV drags never hit
        // a dead zone, and always refine `[base, near]` when `near` is uncovered.
        let near_tol = (hfov as f32 * 0.001).clamp(1e-5, 1e-3);
        let contact = if step_span > near_tol * 2.0 {
            let t_near = near_tol / step_span;
            let near = RenderPose {
                yaw: base.yaw + (requested.yaw - base.yaw) * t_near,
                pitch: (base.pitch + (requested.pitch - base.pitch) * t_near)
                    .clamp(-MAX_PITCH, MAX_PITCH),
                fov_degrees: base.fov_degrees,
            };
            if self.is_covered(near) {
                self.bisect_segment(near, requested, 12)
            } else {
                self.bisect_segment(base, near, 8)
            }
        } else {
            self.bisect_segment(base, requested, 10)
        };

        let rem_y = requested.yaw - contact.yaw;
        let rem_p = requested.pitch - contact.pitch;
        let rem_norm = rem_y.hypot(rem_p);
        if rem_norm < 1e-5 {
            return contact;
        }

        let (_, g) = self.cube.smooth_pose_margin_and_grad(self.aspect, contact);
        let gn = g[0].hypot(g[1]);
        if gn < 1e-6 {
            return contact;
        }
        let (nx, ny) = ((g[0] / gn) as f32, (g[1] / gn) as f32);
        let mut tx = -ny;
        let mut ty = nx;
        let mut proj = rem_y * tx + rem_p * ty;
        if proj < 0.0 {
            tx = -tx;
            ty = -ty;
            proj = -proj;
        }
        let cos_align = (proj / rem_norm).clamp(0.0, 1.0);
        if cos_align <= SLIDE_DEADZONE_COS {
            return contact;
        }
        let gain = if cos_align >= SLIDE_FULL_COS {
            1.0
        } else {
            let u = (cos_align - SLIDE_DEADZONE_COS) / (SLIDE_FULL_COS - SLIDE_DEADZONE_COS);
            u * u * (3.0 - 2.0 * u)
        };
        let slide_len = proj * gain;
        let cand = RenderPose {
            yaw: contact.yaw + tx * slide_len,
            pitch: (contact.pitch + ty * slide_len).clamp(-MAX_PITCH, MAX_PITCH),
            fov_degrees: contact.fov_degrees,
        };
        if self.is_covered(cand) {
            return cand;
        }
        if let Some(in_pose) = self.project_inward(cand, 6) {
            let flushed = self.bisect_segment(in_pose, cand, 8);
            let dy = flushed.yaw - contact.yaw;
            let dp = flushed.pitch - contact.pitch;
            let forward = dy * rem_y + dp * rem_p;
            let tang_prog = dy * tx + dp * ty;
            let inward_dev = (flushed.yaw - cand.yaw).hypot(flushed.pitch - cand.pitch);
            if forward > 0.0 && tang_prog > 0.0 && inward_dev <= tang_prog * MAX_CURVE_ORTHO_RATIO {
                return flushed;
            }
        }
        self.bisect_segment(contact, cand, 8)
    }

    fn project_inward(&self, mut p: RenderPose, max_steps: usize) -> Option<RenderPose> {
        p.pitch = p.pitch.clamp(-MAX_PITCH, MAX_PITCH);
        p.fov_degrees = p.fov_degrees.clamp(MIN_FOV, self.cap);
        if self.is_covered(p) {
            return Some(p);
        }
        let mut min_step = 0.0025_f64;
        for _ in 0..max_steps {
            let (m, g) = self.cube.smooth_pose_margin_and_grad(self.aspect, p);
            let gn = g[0].hypot(g[1]);
            if gn < 1e-6 {
                break;
            }
            let step = if m < 0.0 {
                ((-m + 0.003) / gn).clamp(min_step, 0.25)
            } else {
                min_step
            };
            p.yaw += (g[0] / gn * step) as f32;
            p.pitch = (p.pitch + (g[1] / gn * step) as f32).clamp(-MAX_PITCH, MAX_PITCH);
            if self.is_covered(p) {
                return Some(p);
            }
            min_step = (min_step * 1.8).min(0.08);
        }
        None
    }

    fn bisect_segment(&self, a: RenderPose, b: RenderPose, iters: usize) -> RenderPose {
        if self.is_covered(b) {
            return b;
        }
        let (ay, ap, af) = (
            f64::from(a.yaw),
            f64::from(a.pitch),
            f64::from(a.fov_degrees),
        );
        let (dy, dp, df) = (
            f64::from(b.yaw) - ay,
            f64::from(b.pitch) - ap,
            f64::from(b.fov_degrees) - af,
        );
        if !dy.is_finite() || !dp.is_finite() || !df.is_finite() {
            return a;
        }
        let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
        for _ in 0..iters {
            let mid = 0.5 * (lo + hi);
            let cand = RenderPose {
                yaw: (ay + dy * mid) as f32,
                pitch: (ap + dp * mid) as f32,
                fov_degrees: (af + df * mid) as f32,
            };
            if self.is_covered(cand) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        RenderPose {
            yaw: (ay + dy * lo) as f32,
            pitch: (ap + dp * lo) as f32,
            fov_degrees: (af + df * lo) as f32,
        }
    }

    fn find_nearest_covered(&self, req: RenderPose) -> Result<RenderPose, String> {
        let fov = req.fov_degrees.clamp(MIN_FOV, self.cap);
        let req_pitch = req.pitch.clamp(-MAX_PITCH, MAX_PITCH);
        let target = RenderPose {
            yaw: req.yaw,
            pitch: req_pitch,
            fov_degrees: fov,
        };
        if let Some(p) = self.project_inward(target, 12) {
            return Ok(self.bisect_segment(p, target, 10));
        }

        let mut best: Option<(f32, RenderPose)> = None;
        let mut consider = |yaw: f32, pitch: f32| {
            let p = RenderPose {
                yaw: req.yaw + wrap_angle(yaw - req.yaw),
                pitch: pitch.clamp(-MAX_PITCH, MAX_PITCH),
                fov_degrees: fov,
            };
            let d = wrap_angle(p.yaw - req.yaw).hypot(p.pitch - req_pitch);
            if best.is_some_and(|(bd, _)| d >= bd) {
                return;
            }
            if self.is_covered(p) {
                best = Some((d, p));
            }
        };
        consider(self.anchor[0], self.anchor[1]);
        for iy in -4..=4 {
            let yaw = req.yaw + iy as f32 * 0.22;
            consider(yaw, req_pitch);
            consider(yaw, self.anchor[1]);
            for ip in -6..=6 {
                consider(yaw, ip as f32 * 0.22);
            }
        }
        for k in 0..12 {
            let yaw = self.anchor[0] + k as f32 * (std::f32::consts::TAU / 12.0);
            consider(yaw, self.anchor[1]);
            consider(yaw, 0.0);
        }
        let (_, seed) = best.ok_or("no supported coverage pose")?;
        let target_from_seed = RenderPose {
            yaw: seed.yaw + wrap_angle(req.yaw - seed.yaw),
            pitch: req_pitch,
            fov_degrees: fov,
        };
        Ok(self.bisect_segment(seed, target_from_seed, 14))
    }
}

// ---- Connected FOV cap & anchor search ----

const NO_COVERAGE_ERR: &str = "no connected coverage at the supported angular precision";

fn compute_cap_and_anchor(
    cal: &Calibration,
    input: &PreparedInput,
    cube: &CubeCoverage,
    aspect: f64,
) -> Result<(f32, [f32; 2]), String> {
    let peak_ray = cube.peak_ray().ok_or(NO_COVERAGE_ERR)?;
    let vcam = cal.virtual_camera();
    let count = input.camera_count();

    if count >= 2 {
        let rays: Vec<_> = (0..count)
            .map(|i| input.uv_to_ray(i, [0.5, 0.5]).map(|r| r.normalize()))
            .collect::<Option<Vec<_>>>()
            .ok_or(NO_COVERAGE_ERR)?;
        if !cube.rays_connected(&rays) {
            return Err(NO_COVERAGE_ERR.into());
        }

        // Minimum spanning tree over camera optical centers on `S²`.
        let mut in_tree = vec![false; count];
        in_tree[0] = true;
        let mut edges = Vec::with_capacity(count - 1);
        let rays_s = rays.as_slice();
        for _ in 1..count {
            let best = (0..count)
                .filter(|&i| in_tree[i])
                .flat_map(|i| {
                    let ri = rays_s[i];
                    (0..count)
                        .filter(|&j| !in_tree[j])
                        .map(move |j| (ri.dot(&rays_s[j]).clamp(-1.0, 1.0).acos(), i, j))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, i, j)) = best {
                in_tree[j] = true;
                edges.push((i, j));
            }
        }

        let mut cap = MAX_FOV;
        let mut best_anchor = (0.0_f32, [0.0_f32; 2]);
        let min_step_rad =
            (0.85 * f64::from(MIN_FOV).to_radians() * aspect.min(1.0)).clamp(0.008, 0.04);

        for (i, j) in edges {
            let yp_i = vcam.direction_to_yaw_pitch(&rays[i].cast::<f32>());
            let yp_j = vcam.direction_to_yaw_pitch(&rays[j].cast::<f32>());
            let vert = (yp_i.pitch - yp_j.pitch).abs() > wrap_angle(yp_i.yaw - yp_j.yaw).abs();
            const KEYFRAMES: usize = 17;
            let mut spine = [(0.0_f32, 0.0_f32); KEYFRAMES];
            let mut prev_p = yp_i.pitch;
            for (k, slot) in spine.iter_mut().enumerate() {
                let ray = slerp_unit(rays[i], rays[j], k as f64 / (KEYFRAMES - 1) as f64);
                let yp = vcam.direction_to_yaw_pitch(&ray.cast::<f32>());
                // Anchor camera endpoints on their true optical-center pitch so disconnected
                // pitch bands cannot collapse onto a single camera.
                let (p, f) = if vert || k == 0 || k + 1 == KEYFRAMES {
                    (
                        yp.pitch,
                        bisect_max_fov(cube, aspect, yp.yaw, yp.pitch, MIN_FOV, MAX_FOV, 11),
                    )
                } else {
                    best_pitch_at_yaw(cube, aspect, yp.yaw, prev_p, MAX_FOV)
                };
                if f < MIN_FOV {
                    return Err(NO_COVERAGE_ERR.into());
                }
                *slot = (yp.yaw, p);
                prev_p = p;
                cap = cap.min(f);
                if f > best_anchor.0 {
                    best_anchor = (f, [yp.yaw, p]);
                }
            }
            for pair in spine.windows(2) {
                let (dy, dp) = (wrap_angle(pair[1].0 - pair[0].0), pair[1].1 - pair[0].1);
                let substeps =
                    ((f64::from(dy.hypot(dp)) / min_step_rad).ceil() as usize).clamp(2, 64);
                for s in 1..substeps {
                    let u = s as f32 / substeps as f32;
                    let (y, p) = (pair[0].0 + dy * u, pair[0].1 + dp * u);
                    if !cube.is_covered(aspect, pose(y, p, cap)) {
                        let sub_f = bisect_max_fov(cube, aspect, y, p, MIN_FOV, cap, 9);
                        if sub_f < MIN_FOV {
                            return Err(NO_COVERAGE_ERR.into());
                        }
                        cap = cap.min(sub_f);
                    }
                }
            }
        }

        let final_cap = (cap - CAP_MARGIN_DEG).max(MIN_FOV);
        if !cube.is_covered(aspect, pose(best_anchor.1[0], best_anchor.1[1], final_cap)) {
            return Err(NO_COVERAGE_ERR.into());
        }
        return Ok((final_cap, best_anchor.1));
    }

    // Mono / single-camera: seed from peak SDF + 8-yaw ring + coordinate-ascent refinement.
    let yp = vcam.direction_to_yaw_pitch(&peak_ray.cast::<f32>());
    let mut seeds = vec![[yp.yaw, yp.pitch.clamp(-1.48, 1.48)], [0.0, 0.0]];
    for k in 0..8 {
        let y = -std::f32::consts::PI + k as f32 * (std::f32::consts::TAU / 8.0);
        let (mut bp, mut bd) = (0.0_f32, f64::NEG_INFINITY);
        for ip in -20..=20 {
            let p = ip as f32 * 0.072;
            let (_, _, f) = SphericalMap::perspective_basis(f64::from(y), f64::from(p));
            let d = cube.sdf_smooth(f);
            if d > bd {
                (bd, bp) = (d, p);
            }
        }
        if bd > 0.0 {
            seeds.push([y, bp]);
        }
    }

    let (mut best_pos, mut best_f) = (seeds[0], 0.0_f32);
    for s in seeds {
        let probe = best_f.max(MIN_FOV);
        if cube.is_covered(aspect, pose(s[0], s[1], probe)) {
            let f = bisect_max_fov(cube, aspect, s[0], s[1], probe, MAX_FOV, 12);
            if f > best_f {
                (best_f, best_pos) = (f, s);
            }
        }
    }
    let mut step = 0.12_f32;
    for _ in 0..7 {
        for [dy, dp] in [[step, 0.0], [-step, 0.0], [0.0, step], [0.0, -step]] {
            let cand = [best_pos[0] + dy, (best_pos[1] + dp).clamp(-1.48, 1.48)];
            let probe = (best_f + 1e-3).min(MAX_FOV);
            if probe > best_f && cube.is_covered(aspect, pose(cand[0], cand[1], probe)) {
                let f = bisect_max_fov(cube, aspect, cand[0], cand[1], probe, MAX_FOV, 10);
                if f > best_f {
                    (best_f, best_pos) = (f, cand);
                }
            }
        }
        step *= 0.5;
    }
    if best_f < MIN_FOV {
        return Err(NO_COVERAGE_ERR.into());
    }
    // Clamp flat-horizon plateaus (both full-360° and partial cylinders like 270°×30° or
    // 359°×90°) to their worst-case cube-grid yaw capacity so full-cap panning never stalls at
    // any angle across cube seams or fine-cell staircases, while leaving unimodal stereo domes
    // untouched.
    const N_YAW: usize = 360;
    let mut plateau_mask = [false; N_YAW];
    let plateau_thresh = (best_f - 1.2).max(MIN_FOV);
    for (k, slot) in plateau_mask.iter_mut().enumerate() {
        let y = -std::f32::consts::PI + k as f32 * (std::f32::consts::TAU / N_YAW as f32);
        *slot = cube.is_covered(aspect, pose(y, best_pos[1], plateau_thresh));
    }
    let mut margin_deg = CAP_MARGIN_DEG;
    let all_plateau = plateau_mask.iter().all(|&p| p);
    let anchor_k = (((wrap_angle(best_pos[0]) + std::f32::consts::PI) / std::f32::consts::TAU)
        * N_YAW as f32)
        .round() as usize
        % N_YAW;
    let clamp_range: Option<(usize, usize)> = if all_plateau {
        Some((0, N_YAW))
    } else if plateau_mask[anchor_k] {
        let peak_thresh = (best_f - 0.20).max(MIN_FOV);
        let is_peak = |idx: usize| {
            let y = -std::f32::consts::PI + idx as f32 * (std::f32::consts::TAU / N_YAW as f32);
            cube.is_covered(aspect, pose(y, best_pos[1], peak_thresh))
        };
        let mut left_len = 0_usize;
        let mut far_left_peak = 0_usize;
        while left_len + 1 < N_YAW {
            let idx = (anchor_k + N_YAW - (left_len + 1)) % N_YAW;
            if !plateau_mask[idx] {
                break;
            }
            left_len += 1;
            if is_peak(idx) {
                far_left_peak = left_len;
            }
        }
        let mut right_len = 0_usize;
        let mut far_right_peak = 0_usize;
        while right_len + 1 < N_YAW - left_len {
            let idx = (anchor_k + right_len + 1) % N_YAW;
            if !plateau_mask[idx] {
                break;
            }
            right_len += 1;
            if is_peak(idx) {
                far_right_peak = right_len;
            }
        }
        let span = far_left_peak + far_right_peak + 1;
        if span >= 6 {
            Some(((anchor_k + N_YAW - far_left_peak) % N_YAW, span))
        } else {
            None
        }
    } else {
        None
    };
    if let Some((start, count)) = clamp_range {
        let mut plateau_f = best_f;
        for step in 0..count {
            let k = (start + step) % N_YAW;
            let y = -std::f32::consts::PI + k as f32 * (std::f32::consts::TAU / N_YAW as f32);
            if cube.is_covered(aspect, pose(y, best_pos[1], plateau_f)) {
                continue;
            }
            let f_y = bisect_max_fov(cube, aspect, y, best_pos[1], MIN_FOV, plateau_f, 10);
            plateau_f = plateau_f.min(f_y);
        }
        best_f = plateau_f;
        margin_deg = CAP_MARGIN_DEG.max(0.08);
    }
    Ok(((best_f - margin_deg).max(MIN_FOV), best_pos))
}

fn best_pitch_at_yaw(
    cube: &CubeCoverage,
    aspect: f64,
    yaw: f32,
    seed_pitch: f32,
    hi_fov: f32,
) -> (f32, f32) {
    let mut best_p = seed_pitch.clamp(-1.48, 1.48);
    let mut best_sdf = f64::NEG_INFINITY;
    for k in -20..=20 {
        let p = (seed_pitch + k as f32 * 0.05).clamp(-1.48, 1.48);
        let (_, _, f) = SphericalMap::perspective_basis(f64::from(yaw), f64::from(p));
        let d = cube.sdf_smooth(f);
        if d > best_sdf {
            (best_sdf, best_p) = (d, p);
        }
    }
    let mut best_f = bisect_max_fov(cube, aspect, yaw, best_p, MIN_FOV, hi_fov, 11);
    let mut step = 0.04_f32;
    for _ in 0..4 {
        for dir in [-1.0_f32, 1.0] {
            let p = (best_p + dir * step).clamp(-1.48, 1.48);
            let probe = (best_f + 1e-3).min(hi_fov);
            if probe > best_f && cube.is_covered(aspect, pose(yaw, p, probe)) {
                let f = bisect_max_fov(cube, aspect, yaw, p, probe, hi_fov, 9);
                if f > best_f {
                    (best_f, best_p) = (f, p);
                }
            }
        }
        step *= 0.5;
    }
    (best_p, best_f)
}

fn bisect_max_fov(
    cube: &CubeCoverage,
    aspect: f64,
    yaw: f32,
    pitch: f32,
    mut lo: f32,
    mut hi: f32,
    iters: usize,
) -> f32 {
    if !cube.is_covered(aspect, pose(yaw, pitch, lo)) {
        return 0.0;
    }
    if cube.is_covered(aspect, pose(yaw, pitch, hi)) {
        return hi;
    }
    for _ in 0..iters {
        let mid = 0.5 * (lo + hi);
        if cube.is_covered(aspect, pose(yaw, pitch, mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

// ---- Kinematics & angular helpers ----

#[inline]
fn horizontal_fov_rad(aspect: f64, vfov_deg: f32) -> f64 {
    let half_v = f64::from(vfov_deg.clamp(MIN_FOV, MAX_FOV)).to_radians() * 0.5;
    2.0 * (half_v.tan() * aspect).atan()
}

#[inline]
fn braking_distance(spd: f64, dt_f: f64) -> f64 {
    if spd < 1e-6 {
        return 0.0;
    }
    let a = f64::from(ACCEL);
    let m = (spd / (a * dt_f)).floor();
    (m * dt_f * (spd - 0.5 * a * dt_f * (m + 1.0))).max(0.0)
}

#[inline]
fn pose_bits_eq(a: RenderPose, b: RenderPose) -> bool {
    a.yaw.to_bits() == b.yaw.to_bits()
        && a.pitch.to_bits() == b.pitch.to_bits()
        && a.fov_degrees.to_bits() == b.fov_degrees.to_bits()
}

fn clamp_accel_and_rate(vel: [f32; 2], desired: [f32; 2], max_dv: f32, rate: f32) -> [f32; 2] {
    let dvx = desired[0] - vel[0];
    let dvy = desired[1] - vel[1];
    let dv_norm = dvx.hypot(dvy);
    let mut out = if dv_norm > max_dv && dv_norm > 1e-12 {
        [
            vel[0] + dvx * (max_dv / dv_norm),
            vel[1] + dvy * (max_dv / dv_norm),
        ]
    } else {
        desired
    };
    let speed = out[0].hypot(out[1]);
    if speed > rate {
        out[0] *= rate / speed;
        out[1] *= rate / speed;
    }
    out
}

#[inline]
fn wrap_angle(a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    let x = (f64::from(a) + PI).rem_euclid(TAU) - PI;
    x as f32
}

fn slerp_unit(a: Vector3<f64>, b: Vector3<f64>, t: f64) -> Vector3<f64> {
    let dot = a.dot(&b).clamp(-1.0, 1.0);
    let omega = dot.acos();
    if omega < 1e-6 {
        return (a * (1.0 - t) + b * t).normalize();
    }
    let sin_o = omega.sin();
    if sin_o.abs() < 1e-6 {
        let ortho = if a.y.abs() < 0.9 {
            Vector3::new(0.0, 1.0, 0.0).cross(&a).normalize()
        } else {
            Vector3::new(1.0, 0.0, 0.0).cross(&a).normalize()
        };
        let ang = PI * t;
        return (a * ang.cos() + ortho * ang.sin()).normalize();
    }
    ((a * ((1.0 - t) * omega).sin() + b * (t * omega).sin()) / sin_o).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Framing, Lens};
    use crate::projection::coverage::cube::take_cover_check_calls;
    use crate::projection::coverage::{exhaustive, stereo};
    use crate::projection::{CameraRig, Cylinder, RigCamera};

    fn hd() -> ViewportSize {
        ViewportSize {
            width: 160,
            height: 90,
        }
    }

    fn assert_zero_black(cal: &Calibration, size: &ViewportSize, pose: RenderPose) {
        let maps = cal.surface_maps(size, pose);
        assert_eq!(exhaustive(&maps, size), 0, "black pixels at {pose:?}");
    }

    #[test]
    fn tilted_stereo_wall_slide_and_edge_zoom_keep_zero_black_and_low_drift() {
        let mut cal = stereo();
        cal.framing.tilt = 20.0_f64.to_radians();
        cal.framing.roll = 2.0_f64.to_radians();
        let size = hd();
        let ctrl = Controller::new(&cal, &size).unwrap();
        assert!(ctrl.cap() > 35.0, "cap={}", ctrl.cap());

        let mut p = ctrl
            .constrain(
                RenderPose {
                    yaw: 0.0,
                    pitch: -0.32,
                    fov_degrees: 35.0,
                },
                RenderPose {
                    yaw: 0.0,
                    pitch: -0.32,
                    fov_degrees: 35.0,
                },
            )
            .unwrap();
        let initial_pitch = p.pitch;
        for _ in 0..80 {
            let req = RenderPose {
                yaw: p.yaw + 0.025,
                pitch: p.pitch,
                fov_degrees: 35.0,
            };
            p = ctrl.constrain(p, req).unwrap();
            assert_zero_black(&cal, &size, p);
            assert_eq!(ctrl.constrain(p, p).unwrap(), p);
        }
        assert!(
            p.yaw > 1.12,
            "curved bottom-right boundary slide stalled early at yaw={:.4}",
            p.yaw
        );
        assert!(
            (p.pitch - initial_pitch).abs() < 0.12,
            "pure-right wall push drifted pitch excessively: {:.3} -> {:.3}",
            initial_pitch,
            p.pitch
        );
        let wall_pitch = p.pitch;
        for _ in 0..30 {
            let req = RenderPose {
                yaw: p.yaw + 0.025,
                pitch: p.pitch,
                fov_degrees: 35.0,
            };
            p = ctrl.constrain(p, req).unwrap();
            assert_zero_black(&cal, &size, p);
        }
        assert!(
            (p.pitch - wall_pitch).abs() < 0.01,
            "head-on side wall push drifted pitch: {:.4} -> {:.4}",
            wall_pitch,
            p.pitch
        );

        let cap = ctrl.cap();
        for _ in 0..40 {
            let req = RenderPose {
                fov_degrees: (p.fov_degrees + 1.0).min(cap),
                ..p
            };
            p = ctrl.constrain(p, req).unwrap();
            assert_zero_black(&cal, &size, p);
        }
        assert!(
            (p.fov_degrees - cap).abs() < 0.5,
            "fov={} cap={cap}",
            p.fov_degrees
        );
    }

    #[test]
    fn steered_braking_traverses_tilted_stereo_and_obeys_kinematics() {
        let mut cal = stereo();
        cal.framing.tilt = 20.0_f64.to_radians();
        cal.framing.roll = 2.0_f64.to_radians();
        let size = hd();
        let mut ctrl = Controller::new(&cal, &size).unwrap();
        let dt = 1.0 / 30.0_f32;
        let fov = ctrl.cap().min(45.0);
        let mut prev = ctrl
            .advance(
                &cal,
                WorldPose {
                    yaw: -0.9,
                    pitch: -0.35,
                    fov_degrees: fov,
                },
                0,
                dt,
            )
            .unwrap();
        assert_zero_black(&cal, &size, prev);
        let mut min_yaw = prev.yaw;
        let mut max_yaw = prev.yaw;
        let mut prev_vel = [0.0_f32; 2];
        let mut peak_accel = 0.0_f32;
        for i in 1..=240_u64 {
            let target_yaw = if i <= 120 { 0.9 } else { -0.9 };
            let next = ctrl
                .advance(
                    &cal,
                    WorldPose {
                        yaw: target_yaw,
                        pitch: -0.35,
                        fov_degrees: fov,
                    },
                    i,
                    dt,
                )
                .unwrap();
            let dy = wrap_angle(next.yaw - prev.yaw);
            let dp = next.pitch - prev.pitch;
            let step = dy.hypot(dp);
            assert!(step <= RATE * dt + 1e-5, "step={step} at frame {i}");
            let vel = [dy / dt, dp / dt];
            let acc = (vel[0] - prev_vel[0]).hypot(vel[1] - prev_vel[1]) / dt;
            peak_accel = peak_accel.max(acc);
            assert_zero_black(&cal, &size, next);
            min_yaw = min_yaw.min(next.yaw);
            max_yaw = max_yaw.max(next.yaw);
            prev = next;
            prev_vel = vel;
        }
        assert!(
            max_yaw > 0.65 && min_yaw < -0.65,
            "range=[{min_yaw}, {max_yaw}]"
        );
        assert!(
            peak_accel <= ACCEL + 0.05,
            "peak acceleration {peak_accel:.3} exceeded ACCEL={ACCEL}"
        );
    }

    #[test]
    fn boundary_pan_inward_with_zoom_out_never_deadlocks() {
        let cal = stereo();
        let size = hd();
        let mut ctrl = Controller::new(&cal, &size).unwrap();
        let dt = 1.0 / 30.0_f32;
        let start = ctrl
            .advance(
                &cal,
                WorldPose {
                    yaw: 1.5,
                    pitch: 0.0,
                    fov_degrees: 40.0,
                },
                0,
                dt,
            )
            .unwrap();
        let target = WorldPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: ctrl.cap(),
        };
        let mut cur = start;
        for i in 1..=90_u64 {
            cur = ctrl.advance(&cal, target, i, dt).unwrap();
            assert_zero_black(&cal, &size, cur);
        }
        assert!(
            cur.yaw.abs() < 0.15 && (cur.fov_degrees - ctrl.cap()).abs() < 0.5,
            "pan+zoom stalled: start={start:?} end={cur:?} cap={}",
            ctrl.cap()
        );
    }

    #[test]
    fn stationary_target_converges_without_limit_cycle() {
        let cal = stereo();
        let size = hd();
        for dt in [1.0 / 30.0_f32, 0.5] {
            let mut ctrl = Controller::new(&cal, &size).unwrap();
            ctrl.advance(
                &cal,
                WorldPose {
                    yaw: -0.2,
                    pitch: 0.0,
                    fov_degrees: 40.0,
                },
                0,
                dt,
            )
            .unwrap();
            let goal = WorldPose {
                yaw: 0.1,
                pitch: 0.05,
                fov_degrees: 40.0,
            };
            let mut cur = RenderPose::default();
            for i in 1..=120_u64 {
                cur = ctrl.advance(&cal, goal, i, dt).unwrap();
            }
            assert!(
                (cur.yaw - goal.yaw).hypot(cur.pitch - goal.pitch) < 1e-4,
                "dt={dt}: failed to settle at {goal:?}, got {cur:?}"
            );
        }
    }

    #[test]
    fn full_360_cylinder_wraps_recovers_locally_and_handles_huge_yaw() {
        let cal = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let size = hd();
        let ctrl = Controller::new(&cal, &size).unwrap();

        let mut p = RenderPose {
            yaw: 3.05,
            pitch: 0.0,
            fov_degrees: 50.0,
        };
        for _ in 0..20 {
            let req = RenderPose {
                yaw: p.yaw + 0.05,
                pitch: 0.0,
                fov_degrees: 50.0,
            };
            let next = ctrl.constrain(p, req).unwrap();
            assert!((next.yaw - req.yaw).abs() < 1e-4, "{p:?} -> {next:?}");
            assert_zero_black(&cal, &size, next);
            p = next;
        }
        assert!(p.yaw > std::f32::consts::PI);

        let far_out = RenderPose {
            yaw: 2.5,
            pitch: 0.9,
            fov_degrees: 50.0,
        };
        let recovered = ctrl.constrain(far_out, far_out).unwrap();
        assert!(
            wrap_angle(recovered.yaw - 2.5).abs() < 0.15,
            "jumped away from requested yaw: {recovered:?}"
        );
        assert_zero_black(&cal, &size, recovered);

        let huge = RenderPose {
            yaw: 1.0e20_f32,
            pitch: 0.0,
            fov_degrees: 50.0,
        };
        let ok = ctrl.constrain(huge, huge).unwrap();
        assert!(ok.yaw.is_finite());
    }

    #[test]
    fn wide_three_cam_rig_and_asymmetric_cylinder_compute_true_cap() {
        let lens = stereo().lenses[0].clone();
        let rig = CameraRig {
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
        };
        let wide3 = Calibration::new(
            vec![lens.clone(), lens.clone(), lens],
            rig,
            Framing::default(),
        );
        let ctrl3 = Controller::new(&wide3, &hd()).unwrap();
        assert!(ctrl3.cap() > 25.0, "3-cam 220° cap={}", ctrl3.cap());

        let asym = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Cylinder {
                lon_min: -1.5,
                lon_max: 1.5,
                v_min: 0.0,
                v_max: 5.0,
            },
            Framing::default(),
        );
        let ctrl_asym = Controller::new(&asym, &hd()).unwrap();
        assert!(
            ctrl_asym.cap() > 70.0,
            "asymmetric cylinder underestimated cap={}",
            ctrl_asym.cap()
        );
    }

    #[test]
    fn disconnected_cameras_and_singular_aspect_are_rejected() {
        let mut disconnected = stereo();
        let rig = disconnected.projection.camera_rig_mut().unwrap();
        rig.cameras[0].rotation = [0.0, -1.4, 0.0];
        rig.cameras[1].rotation = [0.0, 1.4, 0.0];
        assert!(Controller::new(&disconnected, &hd()).is_err());

        let mut v_disconnected = stereo();
        let vrig = v_disconnected.projection.camera_rig_mut().unwrap();
        vrig.cameras[0].rotation = [-1.2, 0.0, 0.0];
        vrig.cameras[1].rotation = [1.2, 0.0, 0.0];
        assert!(Controller::new(&v_disconnected, &hd()).is_err());

        // Diagonally offset cameras leaving an equatorial pitch gap (`yaw ±30°, pitch ±20°`,
        // half-extents `40° × 12°`) must be rejected rather than jumping between branches.
        let narrow_v_lens = Lens::fisheye(
            1000,
            1000,
            500.0 / 40.0_f64.to_radians(),
            500.0 / 12.0_f64.to_radians(),
            500.0,
            500.0,
            [0.0; 4],
        );
        let eq_gap = Calibration::new(
            vec![narrow_v_lens.clone(), narrow_v_lens],
            CameraRig {
                cameras: vec![
                    RigCamera {
                        rotation: [-20.0_f64.to_radians(), -30.0_f64.to_radians(), 0.0],
                        seam_bias_rad: 0.0,
                    },
                    RigCamera {
                        rotation: [20.0_f64.to_radians(), 30.0_f64.to_radians(), 0.0],
                        seam_bias_rad: 0.0,
                    },
                ],
                blend_width_rad: 0.0,
            },
            Framing::default(),
        );
        assert!(
            Controller::new(&eq_gap, &hd()).is_err(),
            "paired diagonal cameras with equatorial pitch gap must be rejected"
        );

        let cyl = Calibration::new(
            vec![Lens::flat(3840, 2000)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        let singular = ViewportSize {
            width: 100_000,
            height: 1,
        };
        assert!(Controller::new(&cyl, &singular).is_err());
    }

    #[test]
    fn partial_270_cylinder_routes_around_gap_while_full_360_wraps_shortest() {
        let vp = hd();
        let dt = 1.0_f32 / 30.0;

        let partial = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::symmetric_deg(270.0, 90.0),
            Framing::default(),
        );
        let mut ctrl = Controller::new(&partial, &vp).unwrap();
        let start = WorldPose {
            yaw: 100.0_f32.to_radians(),
            pitch: 0.0,
            fov_degrees: 20.0,
        };
        let goal = WorldPose {
            yaw: (-100.0_f32).to_radians(),
            pitch: 0.0,
            fov_degrees: 20.0,
        };
        let p0 = ctrl.advance(&partial, start, 0, dt).unwrap();
        assert!((p0.yaw - start.yaw).abs() < 1e-3);
        let mut crossed_zero = false;
        let mut prev_yaw = p0.yaw;
        for frame in 1..=240 {
            let p = ctrl.advance(&partial, goal, frame, dt).unwrap();
            assert!(ctrl.is_covered(p), "frame {frame} uncovered: {p:?}");
            assert!(
                p.yaw <= start.yaw + 1e-4,
                "frame {frame} moved toward gap boundary"
            );
            if prev_yaw > 0.0 && p.yaw <= 0.0 {
                crossed_zero = true;
            }
            prev_yaw = p.yaw;
        }
        assert!(crossed_zero, "270° cylinder must route through 0°");
        assert!(
            wrap_angle(prev_yaw - goal.yaw).abs() < 0.01,
            "270° cylinder stalled before -100°: final yaw={:.3}°",
            prev_yaw.to_degrees()
        );

        let full = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let mut ctrl360 = Controller::new(&full, &vp).unwrap();
        let p0 = ctrl360.advance(&full, start, 0, dt).unwrap();
        let mut prev_yaw = p0.yaw;
        for frame in 1..=200 {
            let p = ctrl360.advance(&full, goal, frame, dt).unwrap();
            assert!(ctrl360.is_covered(p));
            assert!(p.yaw >= start.yaw - 1e-4);
            prev_yaw = p.yaw;
        }
        assert!(prev_yaw > std::f32::consts::PI);
        assert!(wrap_angle(prev_yaw - goal.yaw).abs() < 0.01);
    }

    #[test]
    fn narrow_1deg_gap_359_cylinder_routes_monotonically_without_stall_or_reversal() {
        let vp = hd();
        let dt = 1.0_f32 / 30.0;
        let cyl = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::symmetric_deg(359.0, 90.0),
            Framing::default(),
        );

        for vfov in [1.0_f32, 3.0_f32] {
            let mut ctrl = Controller::new(&cyl, &vp).unwrap();
            let start = WorldPose {
                yaw: 160.0_f32.to_radians(),
                pitch: 0.0,
                fov_degrees: vfov,
            };
            let goal = WorldPose {
                yaw: (-90.0_f32).to_radians(),
                pitch: 0.0,
                fov_degrees: vfov,
            };
            let p0 = ctrl.advance(&cyl, start, 0, dt).unwrap();
            assert!((p0.yaw - start.yaw).abs() < 1e-3);

            let mut prev_yaw = p0.yaw;
            let mut prev_dir = 0i8;
            let mut crossed_zero = false;
            let mut reached_goal_zone = false;
            for frame in 1..=450 {
                let p = ctrl.advance(&cyl, goal, frame, dt).unwrap();
                assert!(ctrl.is_covered(p), "vfov={vfov}° frame {frame} uncovered");
                if wrap_angle(p.yaw - goal.yaw).abs() < 2.0_f32.to_radians() {
                    reached_goal_zone = true;
                }
                let dy = p.yaw - prev_yaw;
                if !reached_goal_zone && dy.abs() > 1e-5 {
                    let dir = if dy > 0.0 { 1 } else { -1 };
                    if prev_dir != 0 {
                        assert_eq!(dir, prev_dir, "vfov={vfov}° reversed at frame {frame}");
                    }
                    prev_dir = dir;
                }
                assert!(p.yaw <= start.yaw + 1e-4);
                if prev_yaw > 0.0 && p.yaw <= 0.0 {
                    crossed_zero = true;
                }
                prev_yaw = p.yaw;
            }
            assert!(crossed_zero);
            assert!(wrap_angle(prev_yaw - goal.yaw).abs() < 0.01);
        }
    }

    #[test]
    fn stationary_fast_path_matches_full_advance_across_all_transitions() {
        let cal = stereo();
        let vp = hd();
        let dt = 1.0_f32 / 30.0;

        let mut fast = Controller::new(&cal, &vp).unwrap();
        let mut full = Controller::new(&cal, &vp).unwrap();
        let mut frame = 0_u64;

        let assert_pose_bits = |a: RenderPose, b: RenderPose, msg: &str| {
            assert_eq!(a.yaw.to_bits(), b.yaw.to_bits(), "yaw bits {msg}");
            assert_eq!(a.pitch.to_bits(), b.pitch.to_bits(), "pitch bits {msg}");
            assert_eq!(
                a.fov_degrees.to_bits(),
                b.fov_degrees.to_bits(),
                "fov bits {msg}"
            );
        };
        let assert_step = |fast: &mut Controller,
                           full: &mut Controller,
                           c: &Calibration,
                           req: WorldPose,
                           idx: u64| {
            let pf = fast.advance(c, req, idx, dt).unwrap();
            let pr = full.advance_inner::<false>(c, req, idx, dt).unwrap();
            assert_pose_bits(pf, pr, &format!("at frame {idx} for {req:?}"));
            assert_eq!(fast.detour_yaw_sign, full.detour_yaw_sign);
            pf
        };

        let neg_zero = WorldPose {
            yaw: -0.0,
            pitch: -0.0,
            fov_degrees: 50.0,
        };
        for _ in 0..3 {
            assert_step(&mut fast, &mut full, &cal, neg_zero, frame);
            frame += 1;
        }
        let center = WorldPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 50.0,
        };
        for _ in 0..5 {
            assert_step(&mut fast, &mut full, &cal, center, frame);
            frame += 1;
        }
        let wrapped = WorldPose {
            yaw: std::f32::consts::TAU,
            ..center
        };
        for _ in 0..5 {
            assert_step(&mut fast, &mut full, &cal, wrapped, frame);
            frame += 1;
        }

        let boundary_req = WorldPose {
            yaw: 1.5,
            pitch: 0.5,
            fov_degrees: 45.0,
        };
        for _ in 0..120 {
            assert_step(&mut fast, &mut full, &cal, boundary_req, frame);
            frame += 1;
        }
        assert!(fast.fixed_point.is_some(), "state={:?}", fast.state);
        for _ in 0..10 {
            let _ = take_cover_check_calls();
            let pf = fast.advance(&cal, boundary_req, frame, dt).unwrap();
            assert_eq!(
                take_cover_check_calls(),
                0,
                "latched fixed point must perform zero coverage checks"
            );
            let pr = full
                .advance_inner::<false>(&cal, boundary_req, frame, dt)
                .unwrap();
            assert_pose_bits(pf, pr, &format!("latched frame {frame}"));
            frame += 1;
        }

        let alt_dt = 1.0_f32 / 60.0;
        let pf = fast.advance(&cal, boundary_req, frame, alt_dt).unwrap();
        let pr = full
            .advance_inner::<false>(&cal, boundary_req, frame, alt_dt)
            .unwrap();
        assert_pose_bits(pf, pr, "after dt change");

        let cloned = fast.clone_reset();
        assert!(cloned.fixed_point.is_none());
        fast.reset();
        assert!(fast.fixed_point.is_none());
    }

    #[test]
    fn tight_corner_zoom_out_and_zoom_budget_edge_case() {
        // 1. Ordinary stereo zoom-out near cap must never panic when remaining shift < 0.003.
        let cal = stereo();
        let ctrl = Controller::new(&cal, &hd()).unwrap();
        let cap = ctrl.cap();
        let start = RenderPose {
            yaw: 0.0,
            pitch: 0.05,
            fov_degrees: 55.0_f32.min(cap),
        };
        let zoomed = ctrl
            .constrain(
                start,
                RenderPose {
                    fov_degrees: cap,
                    ..start
                },
            )
            .unwrap();
        assert_zero_black(&cal, &hd(), zoomed);

        // 2. Tight-corner tilted+rolled stereo zoom-out must converge all the way to cap.
        let mut cal_corner = stereo();
        cal_corner.framing.tilt = 20.0_f64.to_radians();
        cal_corner.framing.roll = 0.25;
        let check_size = hd();
        let corner_ctrl = Controller::new(&cal_corner, &check_size).unwrap();
        let corner_cap = corner_ctrl.cap();
        for (tag, start_fov, step_deg) in [
            ("fine_1deg", 45.0_f32, 1.0_f32),
            ("coarse_5deg", 44.0_f32, 5.0_f32),
        ] {
            let mut corner_pose = corner_ctrl
                .constrain(
                    RenderPose {
                        yaw: 0.98,
                        pitch: 0.03,
                        fov_degrees: start_fov,
                    },
                    RenderPose {
                        yaw: 0.98,
                        pitch: 0.03,
                        fov_degrees: start_fov,
                    },
                )
                .unwrap();
            assert!(corner_cap > corner_pose.fov_degrees + 1.0);
            for _ in 1..=250 {
                let next = corner_ctrl
                    .constrain(
                        corner_pose,
                        RenderPose {
                            fov_degrees: (corner_pose.fov_degrees + step_deg).min(corner_cap),
                            ..corner_pose
                        },
                    )
                    .unwrap();
                let unchanged = next == corner_pose;
                corner_pose = next;
                if unchanged || corner_pose.fov_degrees >= corner_cap - 0.05 {
                    break;
                }
            }
            assert!(
                corner_pose.fov_degrees >= corner_cap - 0.15,
                "tight-corner edge zoom ({tag}) stalled at {} (cap {corner_cap})",
                corner_pose.fov_degrees
            );
            assert_zero_black(&cal_corner, &check_size, corner_pose);
        }
    }

    #[test]
    fn curved_boundary_drag_1deg_contact_and_braking_regressions() {
        let mut cal = stereo();
        cal.framing.tilt = 20.0_f64.to_radians();
        cal.framing.roll = 4.0_f64.to_radians();
        for lens in &mut cal.lenses {
            lens.distortion = [-0.04, 0.008, -0.001, 0.0002];
        }
        let size = hd();
        let ctrl = Controller::new(&cal, &size).unwrap();

        // Curved top-edge drag across seam must glide smoothly without sticking.
        let mut p = ctrl
            .constrain(
                RenderPose {
                    yaw: -0.5,
                    pitch: -0.25,
                    fov_degrees: 35.0,
                },
                RenderPose {
                    yaw: -0.5,
                    pitch: 0.5,
                    fov_degrees: 35.0,
                },
            )
            .unwrap();
        let start_yaw = p.yaw;
        let mut progressed_steps = 0_usize;
        for _ in 0..45 {
            let next = ctrl
                .constrain(
                    p,
                    RenderPose {
                        yaw: p.yaw + 0.025,
                        pitch: p.pitch + 0.015,
                        fov_degrees: 35.0,
                    },
                )
                .unwrap();
            assert_zero_black(&cal, &size, next);
            if next.yaw - p.yaw > 0.005 {
                progressed_steps += 1;
            }
            p = next;
        }
        assert!(p.yaw - start_yaw > 0.8);
        assert!(progressed_steps >= 30);

        // Tight 1° FOV drag near a cylinder edge must advance smoothly for both +0.0019 and +0.0021.
        let cyl180 = Calibration::new(
            vec![Lens::flat(3840, 1920)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        let vp21 = ViewportSize {
            width: 2160,
            height: 1080,
        };
        let cyl180_ctrl = Controller::new(&cyl180, &vp21).unwrap();
        let edge = cyl180_ctrl
            .constrain(
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_degrees: 1.0,
                },
                RenderPose {
                    yaw: 1.6,
                    pitch: 0.0,
                    fov_degrees: 1.0,
                },
            )
            .unwrap();
        let base = RenderPose {
            yaw: edge.yaw - 0.0008,
            ..edge
        };
        assert!(cyl180_ctrl.is_covered(base));
        let s_small = cyl180_ctrl
            .constrain(
                base,
                RenderPose {
                    yaw: base.yaw + 0.0019,
                    ..base
                },
            )
            .unwrap();
        let s_large = cyl180_ctrl
            .constrain(
                base,
                RenderPose {
                    yaw: base.yaw + 0.0021,
                    ..base
                },
            )
            .unwrap();
        assert!(
            s_small.yaw - base.yaw > 0.0005 && s_large.yaw - base.yaw > 0.0005,
            "1 deg FOV wall-contact dead zone: base={} +0.0019->{} +0.0021->{}",
            base.yaw,
            s_small.yaw,
            s_large.yaw
        );
        assert!(
            (s_large.yaw - s_small.yaw).abs() < 2e-4,
            "1 deg FOV wall-contact discontinuity"
        );

        // Coalesced wall pan + zoom-out preserves tangential travel.
        let cyl360 = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let cyl360_ctrl = Controller::new(&cyl360, &vp21).unwrap();
        let top = cyl360_ctrl
            .constrain(
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_degrees: 30.0,
                },
                RenderPose {
                    yaw: 0.0,
                    pitch: 1.0,
                    fov_degrees: 30.0,
                },
            )
            .unwrap();
        let mut seq_ctrl = crate::pose_control::PoseControl::default();
        seq_ctrl.set_pose(top);
        seq_ctrl.apply_drag(-78.0, 1.0, 1080.0);
        let after_pan = cyl360_ctrl.constrain(top, seq_ctrl.target_pose()).unwrap();
        let seq_final = cyl360_ctrl
            .constrain(
                after_pan,
                RenderPose {
                    fov_degrees: 33.0,
                    ..after_pan
                },
            )
            .unwrap();
        let mut coal_ctrl = crate::pose_control::PoseControl::default();
        coal_ctrl.set_pose(top);
        coal_ctrl.apply_drag(-78.0, 1.0, 1080.0);
        coal_ctrl.apply_wheel(-1.0);
        let coal_final = cyl360_ctrl.constrain(top, coal_ctrl.target_pose()).unwrap();
        assert!((coal_final.fov_degrees - 33.0).abs() < 1e-3);
        assert!((coal_final.yaw - seq_final.yaw).abs() < 5e-3);

        // Curved-boundary braking regression on tilted 360° cylinder.
        let cyl_tilt = Calibration::new(
            vec![Lens::flat(1920, 1080)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing {
                yaw: 0.0,
                tilt: 20.0_f64.to_radians(),
                roll: 0.0,
            },
        );
        let cyl_tilt_ctrl = Controller::new(&cyl_tilt, &size).unwrap();
        let prev = RenderPose {
            yaw: -0.066_666_67,
            pitch: 0.3492,
            fov_degrees: 10.0,
        };
        assert!(
            !cyl_tilt_ctrl.braking_safe(prev, [0.5, 0.0], 10.0, 1.0 / 30.0),
            "braking_safe must catch curved-boundary violation between endpoint samples"
        );
    }

    #[test]
    fn high_fps_narrow_gap_polar_braking_disconnected_kb4_and_drag_smoothness() {
        use crate::projection::Equirectangular;

        let size = hd();

        // 1. 60 fps braking deceleration must stay within ACCEL (>64 frames stopping time).
        let cyl180 = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        let mut c60 = Controller::new(&cyl180, &size).unwrap();
        let dt60 = 1.0_f32 / 60.0;
        let mut prev = c60
            .advance(
                &cyl180,
                WorldPose {
                    yaw: -1.0,
                    pitch: 0.0,
                    fov_degrees: 30.0,
                },
                0,
                dt60,
            )
            .unwrap();
        let mut prev_v = [0.0_f32; 2];
        let mut peak_acc = 0.0_f32;
        for f in 1..=300_u64 {
            let next = c60
                .advance(
                    &cyl180,
                    WorldPose {
                        yaw: 1.5,
                        pitch: 0.0,
                        fov_degrees: 30.0,
                    },
                    f,
                    dt60,
                )
                .unwrap();
            let v = [
                wrap_angle(next.yaw - prev.yaw) / dt60,
                (next.pitch - prev.pitch) / dt60,
            ];
            peak_acc = peak_acc.max((v[0] - prev_v[0]).hypot(v[1] - prev_v[1]) / dt60);
            prev = next;
            prev_v = v;
        }
        assert!(
            peak_acc <= ACCEL + 0.05,
            "60fps braking peak accel {peak_acc:.3} exceeded ACCEL={ACCEL}"
        );

        // 2. Narrow 1° gap at 1° VFOV on a 359° cylinder must be caught by braking_safe.
        let cyl359 = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::symmetric_deg(359.0, 90.0),
            Framing::default(),
        );
        let c359 = Controller::new(&cyl359, &size).unwrap();
        assert!(
            !c359.braking_safe(
                RenderPose {
                    yaw: std::f32::consts::PI - 0.36,
                    pitch: 0.0,
                    fov_degrees: 1.0,
                },
                [0.9, 0.0],
                1.0,
                1.0 / 30.0,
            ),
            "braking_safe must catch 1° gap crossed during braking at 1° VFOV"
        );

        // 3. Vertically separated KB4 cameras whose coarse blocks touch across an uncovered equator
        //    must be rejected by fine-level connectivity + optical-center spine anchoring.
        let narrow_kb4 = Lens::fisheye(
            1200,
            400,
            1200.0,
            1600.0,
            600.0,
            200.0,
            [0.45, 0.0, 0.0, 0.0],
        );
        let eq_gap_kb4 = Calibration::new(
            vec![narrow_kb4.clone(), narrow_kb4],
            CameraRig {
                cameras: vec![
                    RigCamera {
                        rotation: RigCamera::rodrigues_from_angles(
                            10.0_f64.to_radians(),
                            -10.0_f64.to_radians(),
                            0.0,
                        ),
                        seam_bias_rad: 0.0,
                    },
                    RigCamera {
                        rotation: RigCamera::rodrigues_from_angles(
                            -8.0_f64.to_radians(),
                            10.0_f64.to_radians(),
                            0.0,
                        ),
                        seam_bias_rad: 0.0,
                    },
                ],
                blend_width_rad: 0.0,
            },
            Framing::default(),
        );
        assert!(
            Controller::new(&eq_gap_kb4, &size).is_err(),
            "vertically disconnected KB4 rig with uncovered equator must fail initialization"
        );

        // 4. Full-cap panning on a 360° × 70° cylinder must never stall at cube-diagonal angles.
        let cyl70 = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::symmetric_deg(360.0, 70.0),
            Framing::default(),
        );
        let mut c70 = Controller::new(&cyl70, &size).unwrap();
        let cap70 = c70.cap();
        let mut p70 = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: cap70,
        };
        for _ in 0..80 {
            let req = RenderPose {
                yaw: p70.yaw + 0.01,
                ..p70
            };
            p70 = c70.constrain(p70, req).unwrap();
        }
        assert!(
            p70.yaw > 0.75,
            "full-cap 360°×70° cylinder drag stalled at yaw={:.4} (cap={cap70:.3})",
            p70.yaw
        );
        let dt30 = 1.0_f32 / 30.0;
        let _ = c70
            .advance(
                &cyl70,
                WorldPose {
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_degrees: cap70,
                },
                0,
                dt30,
            )
            .unwrap();
        let mut p_adv = RenderPose::default();
        for f in 1..=210_u64 {
            p_adv = c70
                .advance(
                    &cyl70,
                    WorldPose {
                        yaw: std::f32::consts::FRAC_PI_2,
                        pitch: 0.0,
                        fov_degrees: cap70,
                    },
                    f,
                    dt30,
                )
                .unwrap();
        }
        assert!(
            (p_adv.yaw - std::f32::consts::FRAC_PI_2).abs() < 0.02,
            "full-cap 360°×70° cylinder advance stalled at yaw={:.4}",
            p_adv.yaw
        );

        // 5. One-pixel drag increments near stereo boundary must stay continuous (no SDF cell jumps).
        let st = stereo();
        let cst = Controller::new(&st, &size).unwrap();
        let start = RenderPose {
            yaw: 0.7,
            pitch: 0.11075269,
            fov_degrees: 50.0,
        };
        let mut prev_drag: Option<RenderPose> = None;
        for dy in 140..=200 {
            let mut pc = crate::pose_control::PoseControl::default();
            pc.set_pose(start);
            pc.apply_drag(100.0, dy as f32, 1080.0);
            let cur = cst.constrain(start, pc.target_pose()).unwrap();
            if let Some(p) = prev_drag {
                let d_yaw = (cur.yaw - p.yaw).abs();
                assert!(
                    d_yaw < 0.008,
                    "1px drag increment dy={}->{} caused yaw jump {:.5} rad ({:.3}°): {p:?} -> {cur:?}",
                    dy - 1,
                    dy,
                    d_yaw,
                    d_yaw.to_degrees()
                );
            }
            prev_drag = Some(cur);
        }

        // 6. Full-sphere pitch advance toward +90° pole must decelerate smoothly within ACCEL.
        let eq_full = Calibration::new(
            vec![Lens::flat(3840, 1920)],
            Equirectangular::full_360(),
            Framing::default(),
        );
        let mut ceq = Controller::new(&eq_full, &size).unwrap();
        let mut prev_eq = ceq
            .advance(
                &eq_full,
                WorldPose {
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_degrees: 30.0,
                },
                0,
                dt30,
            )
            .unwrap();
        let mut prev_veq = [0.0_f32; 2];
        let mut peak_eq_acc = 0.0_f32;
        for f in 1..=180_u64 {
            let next = ceq
                .advance(
                    &eq_full,
                    WorldPose {
                        yaw: 0.0,
                        pitch: std::f32::consts::FRAC_PI_2,
                        fov_degrees: 30.0,
                    },
                    f,
                    dt30,
                )
                .unwrap();
            let v = [
                wrap_angle(next.yaw - prev_eq.yaw) / dt30,
                (next.pitch - prev_eq.pitch) / dt30,
            ];
            peak_eq_acc = peak_eq_acc.max((v[0] - prev_veq[0]).hypot(v[1] - prev_veq[1]) / dt30);
            prev_eq = next;
            prev_veq = v;
        }
        assert!(
            peak_eq_acc <= ACCEL + 0.05,
            "polar pitch deceleration peak {peak_eq_acc:.3} exceeded ACCEL={ACCEL}"
        );

        // 7. Full-cap periodic and partial flat-cylinder panning across low/mid/tall heights.
        for (lon_deg, h_deg) in [
            (360.0_f64, 10.0_f64),
            (360.0, 28.0),
            (360.0, 30.0),
            (360.0, 120.0),
            (270.0, 30.0),
            (359.0, 90.0),
        ] {
            let cyl_h = Calibration::new(
                vec![Lens::flat(3840, 1080)],
                Cylinder::symmetric_deg(lon_deg, h_deg),
                Framing::default(),
            );
            let mut ch = Controller::new(&cyl_h, &size).unwrap();
            let cap_h = ch.cap();
            let mut ph = pose(0.0, 0.0, cap_h);
            for _ in 0..160 {
                ph = ch.constrain(ph, pose(ph.yaw + 0.01, 0.0, cap_h)).unwrap();
            }
            assert!(
                ph.yaw >= std::f32::consts::FRAC_PI_2 - 0.01,
                "{lon_deg}°×{h_deg}° full-cap drag stalled at yaw={:.5} (cap={cap_h:.3})",
                ph.yaw
            );
            let _ = ch
                .advance(
                    &cyl_h,
                    WorldPose {
                        yaw: 0.0,
                        pitch: 0.0,
                        fov_degrees: cap_h,
                    },
                    0,
                    dt30,
                )
                .unwrap();
            let mut pa = RenderPose::default();
            for f in 1..=210_u64 {
                pa = ch
                    .advance(
                        &cyl_h,
                        WorldPose {
                            yaw: std::f32::consts::FRAC_PI_2,
                            pitch: 0.0,
                            fov_degrees: cap_h,
                        },
                        f,
                        dt30,
                    )
                    .unwrap();
            }
            assert!(
                (pa.yaw - std::f32::consts::FRAC_PI_2).abs() < 0.02,
                "{lon_deg}°×{h_deg}° full-cap advance stalled at yaw={:.5} (cap={cap_h:.3})",
                pa.yaw
            );
        }

        // 8. Curved-boundary braking smoothness across tilted stereo, tilted 360° cylinder,
        //    and 60 fps 3-camera fan (must obey ACCEL with zero mid-arc braking misses).
        let mut tilted_st = stereo();
        tilted_st.framing.tilt = 20.0_f64.to_radians();
        tilted_st.framing.roll = 4.0_f64.to_radians();

        let tilted_cyl = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing {
                yaw: 0.0,
                tilt: 20.0_f64.to_radians(),
                roll: 0.0,
            },
        );

        let st_lens = stereo().lenses[0].clone();
        let fan3 = Calibration::new(
            vec![st_lens.clone(), st_lens.clone(), st_lens],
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

        let dt120 = 1.0 / 120.0_f32;
        let braking_cases = [
            (
                "tilted_stereo_30fps",
                tilted_st,
                WorldPose {
                    yaw: -1.0,
                    pitch: -0.09,
                    fov_degrees: 41.0,
                },
                WorldPose {
                    yaw: -0.39,
                    pitch: -0.17,
                    fov_degrees: 41.0,
                },
                dt30,
                120_u64,
            ),
            (
                "tilted_cyl360_30fps",
                tilted_cyl.clone(),
                WorldPose {
                    yaw: 0.15,
                    pitch: -0.22,
                    fov_degrees: 10.0,
                },
                WorldPose {
                    yaw: -1.63,
                    pitch: 0.17,
                    fov_degrees: 61.0,
                },
                dt30,
                160_u64,
            ),
            (
                "tilted_cyl360_120fps",
                tilted_cyl.clone(),
                WorldPose {
                    yaw: 0.54,
                    pitch: 0.07,
                    fov_degrees: 41.0,
                },
                WorldPose {
                    yaw: 2.47,
                    pitch: 0.40,
                    fov_degrees: 66.0,
                },
                dt120,
                600_u64,
            ),
            (
                "fan3_60fps",
                fan3,
                WorldPose {
                    yaw: 1.84,
                    pitch: 0.47,
                    fov_degrees: 1.0,
                },
                WorldPose {
                    yaw: -0.9,
                    pitch: -0.07,
                    fov_degrees: 48.0,
                },
                dt60,
                240_u64,
            ),
        ];
        for (tag, cal, start_w, goal_w, dt_case, frames) in braking_cases {
            let mut c = Controller::new(&cal, &size).unwrap();
            let mut prev_p = c.advance(&cal, start_w, 0, dt_case).unwrap();
            let mut prev_v = [0.0_f32; 2];
            let mut peak = 0.0_f32;
            for f in 1..=frames {
                let next_p = c.advance(&cal, goal_w, f, dt_case).unwrap();
                let v = [
                    wrap_angle(next_p.yaw - prev_p.yaw) / dt_case,
                    (next_p.pitch - prev_p.pitch) / dt_case,
                ];
                peak = peak.max((v[0] - prev_v[0]).hypot(v[1] - prev_v[1]) / dt_case);
                prev_p = next_p;
                prev_v = v;
            }
            assert!(
                peak <= ACCEL + 0.05,
                "{tag} braking peak acceleration {peak:.3} exceeded ACCEL={ACCEL}"
            );
        }

        // 9. Reachable targets across steeply curved tilted horizons must not deadlock.
        let mut c_dead = Controller::new(&tilted_cyl, &size).unwrap();
        let goal_dead = WorldPose {
            yaw: 1.03,
            pitch: 0.18,
            fov_degrees: 38.0,
        };
        let mut p_dead = c_dead
            .advance(
                &tilted_cyl,
                WorldPose {
                    yaw: -1.75,
                    pitch: 0.46,
                    fov_degrees: 15.0,
                },
                0,
                dt30,
            )
            .unwrap();
        for f in 1..=400 {
            p_dead = c_dead.advance(&tilted_cyl, goal_dead, f, dt30).unwrap();
        }
        assert!(
            wrap_angle(p_dead.yaw - goal_dead.yaw).abs() < 0.05
                && (p_dead.pitch - goal_dead.pitch).abs() < 0.05,
            "tilted 360° cylinder deadlocked at ({:.3}, {:.3}, {:.1}°) vs target ({:.3}, {:.3}, {:.1}°)",
            p_dead.yaw,
            p_dead.pitch,
            p_dead.fov_degrees,
            goal_dead.yaw,
            goal_dead.pitch,
            goal_dead.fov_degrees,
        );

        // 10. Strongly tilted 360° cylinder (25° tilt, 55° FOV) must route monotonically along
        //     the short arc without endless yaw detour reversals across 30/60/120 fps.
        let tilted25 = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing {
                yaw: 0.0,
                tilt: 25.0_f64.to_radians(),
                roll: 0.0,
            },
        );
        for (fps_tag, dt_case, frames) in [
            ("30fps", dt30, 240_u64),
            ("60fps", dt60, 480),
            ("120fps", dt120, 960),
        ] {
            let mut c25 = Controller::new(&tilted25, &size).unwrap();
            let goal25 = WorldPose {
                yaw: -0.1,
                pitch: -0.15,
                fov_degrees: 55.0,
            };
            let mut p25 = c25
                .advance(
                    &tilted25,
                    WorldPose {
                        yaw: -2.2,
                        pitch: 0.15,
                        fov_degrees: 55.0,
                    },
                    0,
                    dt_case,
                )
                .unwrap();
            for f in 1..=frames {
                p25 = c25.advance(&tilted25, goal25, f, dt_case).unwrap();
            }
            assert!(
                wrap_angle(p25.yaw - goal25.yaw).abs() < 0.05
                    && (p25.pitch - goal25.pitch).abs() < 0.05,
                "tilted 25° 360° cylinder ({fps_tag}) reversed/stalled at ({:.3}, {:.3}) vs ({:.3}, {:.3})",
                p25.yaw,
                p25.pitch,
                goal25.yaw,
                goal25.pitch
            );
        }

        // 11. Rolled partial 359°×90° cylinders must detect the diagonal seam slit as impassable
        //     and detour cleanly around the long arc without stalling or oscillating.
        for (roll_deg, fov_deg) in [(5.0_f64, 3.0_f32), (8.0, 5.0)] {
            let rolled359 = Calibration::new(
                vec![Lens::flat(3840, 1080)],
                Cylinder::symmetric_deg(359.0, 90.0),
                Framing {
                    yaw: 0.0,
                    tilt: 0.0,
                    roll: roll_deg.to_radians(),
                },
            );
            let mut cr = Controller::new(&rolled359, &size).unwrap();
            let goal_r = WorldPose {
                yaw: (-100.0_f32).to_radians(),
                pitch: 0.0,
                fov_degrees: fov_deg,
            };
            let mut pr = cr
                .advance(
                    &rolled359,
                    WorldPose {
                        yaw: 140.0_f32.to_radians(),
                        pitch: 0.0,
                        fov_degrees: fov_deg,
                    },
                    0,
                    dt30,
                )
                .unwrap();
            for f in 1..=320_u64 {
                pr = cr.advance(&rolled359, goal_r, f, dt30).unwrap();
            }
            assert!(
                wrap_angle(pr.yaw - goal_r.yaw).abs() < 0.05
                    && (pr.pitch - goal_r.pitch).abs() < 0.05,
                "rolled {roll_deg}° 359° cylinder (fov={fov_deg}°) stalled/oscillated at ({:.2}°, {:.2}°) vs (-100°, 0°)",
                pr.yaw.to_degrees(),
                pr.pitch.to_degrees()
            );
        }
    }
}
