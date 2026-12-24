//! Direct real-time coverage controller backed by exact 2D interval certification.

use super::lut::{FrustumWitnessCache, InteriorCoverageLut};
use super::{PoseCert, certify_pose_rect_status, certify_pose_rect_with_witness};
use crate::{
    calibration::Calibration,
    geometry::{RenderPose, WorldPose},
    projection::{PreparedInput, SphericalMap},
    render::viewport::ViewportSize,
};
use nalgebra::Vector3;

const MIN_FOV: f32 = 1.0;
const MAX_FOV: f32 = 178.0;
/// Maximum horizontal half-tangent (`tan(179.5° / 2)`), rejecting singular
/// near-180° perspective viewports (e.g. `100_000 x 1`).
const MAX_HORIZONTAL_HALF_TAN: f64 = 229.181_66;
const CERTIFY_BUDGET: usize = 512;

#[derive(Clone, Copy)]
struct MotionCertMode {
    use_witness_margin: bool,
}

const FAST_MOTION: MotionCertMode = MotionCertMode {
    use_witness_margin: true,
};

const EXACT_MOTION: MotionCertMode = MotionCertMode {
    use_witness_margin: false,
};

const RATE: f32 = 0.9;
const ACCEL: f32 = 0.6;
const ZOOM_RATE: f32 = 30.0;
/// Minimum cosine alignment between remaining drag and the refined boundary tangent before
/// sliding begins (`cos(64.5°) = 0.43`, stopping head-on pushes into tilted/rolled side walls
/// while matching the slide cone cutoff so attenuation reaches zero continuously).
const SLIDE_DEADZONE_COS: f32 = 0.43;
/// Alignment above which curved-boundary tangent slide runs at full tangential projection
/// (`cos(56.6°) = 0.55`, giving smooth unblocked glide across curved edges and diagonal drags).
const SLIDE_FULL_COS: f32 = 0.55;
/// Maximum orthogonal-to-parallel ratio allowed for curvature-following inward recovery
/// (`tan(45°) = 1.0`), preventing corner inward nudges from turning horizontal drags into
/// steep vertical wall climbs.
const MAX_CURVE_ORTHO_RATIO: f32 = 1.0;
const CAP_MARGIN_DEG: f32 = 0.02;
const MAX_FRAME_SECONDS: f32 = 1.0e6;
const MAX_PITCH: f32 = std::f32::consts::FRAC_PI_2;

/// Bit-exact `(target, dt, lut_generation)` key for a settled [`Controller::advance`] fixed point.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FixedPointKey {
    target_yaw_bits: u32,
    target_pitch_bits: u32,
    target_fov_bits: u32,
    dt_bits: u32,
    lut_generation: u64,
}

impl FixedPointKey {
    #[inline]
    fn new(target: RenderPose, dt: f32, lut_generation: u64) -> Self {
        Self {
            target_yaw_bits: target.yaw.to_bits(),
            target_pitch_bits: target.pitch.to_bits(),
            target_fov_bits: target.fov_degrees.to_bits(),
            dt_bits: dt.to_bits(),
            lut_generation,
        }
    }
}

/// Direct real-time coverage controller.
///
/// Certifies perspective viewports on demand using exact 2D interval bounds over a
/// precomputed [`PreparedInput`], accelerated by a conservative interior lookup table
/// and exact settled fixed-point caching.
#[derive(Clone)]
pub(crate) struct Controller {
    input: PreparedInput,
    size: ViewportSize,
    aspect: f64,
    cap: f32,
    anchor: [f32; 2],
    lut: InteriorCoverageLut,
    frustum_cache: FrustumWitnessCache,
    state: Option<(RenderPose, [f32; 2], u64)>,
    /// Committed long-way yaw detour direction (`-1` or `+1`) when the shortest
    /// wrapped arc crosses an uncovered gap; `0` when tracking directly.
    detour_yaw_sign: i8,
    /// Latched `(target, dt)` fixed point when the previous full `advance` step produced
    /// bit-identical `(pose, vel, detour_yaw_sign)` (including boundary-clamped steady states).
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
        // Use the conservative upper bound of f32 and f64 aspect ratios (~1e-7 apart) so
        // every certified pose stays inside both `surface_maps` (`f32`) and CPU/GPU renderers (`f64`).
        let aspect =
            f64::from(size.aspect_ratio()).max(f64::from(size.width) / f64::from(size.height));
        let input = PreparedInput::new(calibration);
        let lut = InteriorCoverageLut::new(aspect);
        let (cap, anchor, certified_seeds) =
            compute_cap_and_anchor(calibration, &input, aspect, &lut)?;
        for seed in certified_seeds {
            lut.stamp_certified_pose(seed);
        }
        let frustum_cache = FrustumWitnessCache::new(aspect);
        log::info!(
            "Coverage motion: connected FOV cap {cap:.3} degrees, initialized in {:?}",
            started.elapsed()
        );
        Ok(Self {
            input,
            size: size.clone(),
            aspect,
            cap,
            anchor,
            lut,
            frustum_cache,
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

    #[cfg(test)]
    pub(crate) fn current(&self) -> Option<RenderPose> {
        self.state.map(|s| s.0)
    }

    #[cfg(test)]
    pub(crate) fn is_covered_for_test(&self, pose: RenderPose) -> bool {
        self.is_covered(pose)
    }

    #[cfg(test)]
    pub(crate) fn lut_contains_for_test(&self, pose: RenderPose) -> bool {
        self.lut.contains(pose)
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

    pub(crate) fn cap(&self) -> f32 {
        self.cap
    }

    #[inline]
    pub(crate) fn lut_generation(&self) -> u64 {
        self.lut
            .generation()
            .wrapping_add(self.frustum_cache.generation())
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

    #[inline]
    fn is_covered(&self, pose: RenderPose) -> bool {
        if self.lut.contains(pose) {
            return true;
        }
        if is_covered_input(&self.input, self.aspect, pose) {
            self.lut.try_promote_cell(&self.input, self.cap, pose);
            true
        } else {
            false
        }
    }

    #[inline]
    fn is_covered_with(&mut self, pose: RenderPose, mode: MotionCertMode) -> bool {
        if self.lut.contains(pose) {
            return true;
        }
        if let Some(cached) = self.frustum_cache.lookup(pose, mode.use_witness_margin) {
            return cached;
        }
        let (cert, witness) =
            certify_pose_rect_with_witness(&self.input, self.aspect, pose, CERTIFY_BUDGET);
        match cert {
            PoseCert::Covered => {
                if pose.fov_degrees <= self.cap - 5.0 {
                    self.lut.try_promote_cell(&self.input, self.cap, pose);
                }
                self.frustum_cache.record_covered(
                    &self.input,
                    self.cap,
                    self.anchor,
                    pose,
                    CERTIFY_BUDGET,
                );
                true
            }
            PoseCert::Uncovered => {
                if let Some(ray) = witness {
                    self.frustum_cache.record_witness(ray);
                }
                false
            }
            PoseCert::BudgetExhausted => false,
        }
    }

    #[inline]
    fn pose_cert_budget(&self, pose: RenderPose, budget: usize) -> PoseCert {
        if budget >= CERTIFY_BUDGET && self.lut.contains(pose) {
            return PoseCert::Covered;
        }
        let cert = pose_cert_input_budget(&self.input, self.aspect, pose, budget);
        if cert == PoseCert::Covered && budget == CERTIFY_BUDGET {
            self.lut.try_promote_cell(&self.input, self.cap, pose);
        }
        cert
    }

    /// Constrain direct interactive manipulation with bounded tangent wall-slide
    /// and local inward zoom-out push.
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
            // Zooming in strictly narrows the viewport inside the already-certified anchor,
            // so preserve the requested narrowing independently before refitting any blocked pan.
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
            return Ok(self.constrain_pan_at_fov(base, requested));
        }

        // Case 2: zooming out near a boundary. Apply pan + wall-slide at the current FOV first
        // so tangential motion is preserved, then nudge inward along the nearest ridge direction.
        let same_orientation = (requested.yaw - anchor.yaw).abs() < 1e-7
            && (requested.pitch - anchor.pitch).abs() < 1e-7;
        let cur = if same_orientation {
            anchor
        } else {
            let pan_req = RenderPose {
                fov_degrees: anchor.fov_degrees,
                ..requested
            };
            if self.is_covered(pan_req) {
                pan_req
            } else {
                self.constrain_pan_at_fov(anchor, pan_req)
            }
        };
        if !same_orientation {
            let try_full = RenderPose {
                fov_degrees: requested.fov_degrees,
                ..cur
            };
            if self.is_covered(try_full) {
                return Ok(try_full);
            }
        }

        let aspect_scale = (0.6 * self.aspect.max(1.0) as f32).clamp(0.85, 2.0);
        let max_shift =
            ((requested.fov_degrees - anchor.fov_degrees).to_radians() * aspect_scale).max(0.025);
        // Probe the vector toward `self.anchor` FIRST so branch-and-bound immediately seeds
        // a tight `best_fit` / `best_gain_fov`, followed by 16 compass directions (22.5° spacing).
        let mut dirs = [[0.0_f32; 2]; 17];
        let mut dir_count = 0_usize;
        let to_anchor = [
            wrap_angle(self.anchor[0] - cur.yaw),
            self.anchor[1] - cur.pitch,
        ];
        let to_anchor_len = to_anchor[0].hypot(to_anchor[1]);
        if to_anchor_len > 1e-4 {
            dirs[0] = [to_anchor[0] / to_anchor_len, to_anchor[1] / to_anchor_len];
            dir_count = 1;
        }
        for k in 0..16 {
            let (s, c) = (k as f32 * (std::f32::consts::TAU / 16.0)).sin_cos();
            dirs[dir_count] = [c, s];
            dir_count += 1;
        }

        // Pass A: try to achieve the full `requested.fov_degrees` with minimal inward shift.
        // Only fall back to partial-FOV gain (`f_here` + Pass B) when no direction fits.
        let mut best_fit: Option<(f32, RenderPose)> = None;
        for &[dir_y, dir_p] in &dirs[..dir_count] {
            let mut fit_hi: Option<f32> = None;
            if let Some((best_d, _)) = best_fit {
                // Only shifts strictly shorter than `best_d` can improve `best_fit`.
                let probe_s = best_d.min(max_shift);
                let cand = RenderPose {
                    yaw: cur.yaw + dir_y * probe_s,
                    pitch: (cur.pitch + dir_p * probe_s).clamp(-MAX_PITCH, MAX_PITCH),
                    fov_degrees: requested.fov_degrees,
                };
                if self.is_covered(cand) {
                    fit_hi = Some(probe_s);
                } else {
                    for scale in [0.35_f32, 0.12] {
                        let s = max_shift * scale;
                        if s >= probe_s {
                            continue;
                        }
                        let cand = RenderPose {
                            yaw: cur.yaw + dir_y * s,
                            pitch: (cur.pitch + dir_p * s).clamp(-MAX_PITCH, MAX_PITCH),
                            fov_degrees: requested.fov_degrees,
                        };
                        if self.is_covered(cand) {
                            fit_hi = Some(s);
                            break;
                        }
                    }
                }
            } else {
                for scale in [1.0_f32, 0.35, 0.12] {
                    let s = max_shift * scale;
                    let cand = RenderPose {
                        yaw: cur.yaw + dir_y * s,
                        pitch: (cur.pitch + dir_p * s).clamp(-MAX_PITCH, MAX_PITCH),
                        fov_degrees: requested.fov_degrees,
                    };
                    if self.is_covered(cand) {
                        fit_hi = Some(s);
                        break;
                    }
                }
            }
            if let Some(mut hi) = fit_hi {
                let mut lo = 0.0_f32;
                for _ in 0..10 {
                    if hi - lo < 5e-5 {
                        break;
                    }
                    let mid = 0.5 * (lo + hi);
                    let cand = RenderPose {
                        yaw: cur.yaw + dir_y * mid,
                        pitch: (cur.pitch + dir_p * mid).clamp(-MAX_PITCH, MAX_PITCH),
                        fov_degrees: requested.fov_degrees,
                    };
                    if self.is_covered(cand) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                if best_fit.is_none_or(|(d, _)| hi < d) {
                    best_fit = Some((
                        hi,
                        RenderPose {
                            yaw: cur.yaw + dir_y * hi,
                            pitch: (cur.pitch + dir_p * hi).clamp(-MAX_PITCH, MAX_PITCH),
                            fov_degrees: requested.fov_degrees,
                        },
                    ));
                }
            }
        }
        if let Some((_, pose)) = best_fit {
            return Ok(pose);
        }

        // Pass B: full `requested.fov_degrees` did not fit within `max_shift`. Maximize
        // achievable FOV locally, seeded by `f_here` (bracketed: `cur` covered, `requested` uncovered).
        let f_here = bisect_max_fov_bracketed(
            &self.input,
            self.aspect,
            cur.yaw,
            cur.pitch,
            cur.fov_degrees,
            requested.fov_degrees,
            10,
        );
        let mut best_gain: Option<(f32, RenderPose)> = None;
        let mut best_gain_fov = f_here;
        for &[dir_y, dir_p] in &dirs[..dir_count] {
            if best_gain_fov + 1e-3 >= requested.fov_degrees {
                break;
            }
            // Fast reject rays pointing straight into an uncovered wall before bisecting.
            let near_s = max_shift * 0.12;
            let near = RenderPose {
                yaw: cur.yaw + dir_y * near_s,
                pitch: (cur.pitch + dir_p * near_s).clamp(-MAX_PITCH, MAX_PITCH),
                fov_degrees: cur.fov_degrees,
            };
            if !self.is_covered(near) {
                continue;
            }
            // Find the furthest covered position along this ray at `cur.fov_degrees` once
            // instead of re-bisecting the same uncovered tail at every scale.
            let far = RenderPose {
                yaw: cur.yaw + dir_y * max_shift,
                pitch: (cur.pitch + dir_p * max_shift).clamp(-MAX_PITCH, MAX_PITCH),
                fov_degrees: cur.fov_degrees,
            };
            let max_stepped = if self.is_covered(far) {
                far
            } else {
                self.bisect_segment(near, far, 6)
            };
            let max_dy = max_stepped.yaw - cur.yaw;
            let max_dp = max_stepped.pitch - cur.pitch;
            if max_dy.hypot(max_dp) < 1e-5 {
                continue;
            }
            for frac in [1.0_f32, 0.45, 0.18] {
                if best_gain_fov + 1e-3 >= requested.fov_degrees {
                    break;
                }
                let stepped = RenderPose {
                    yaw: cur.yaw + max_dy * frac,
                    pitch: (cur.pitch + max_dp * frac).clamp(-MAX_PITCH, MAX_PITCH),
                    fov_degrees: cur.fov_degrees,
                };
                // Branch-and-bound: only bisect FOV when this pose strictly beats
                // `best_gain_fov` by at least `1e-3` degrees.
                let beat_fov = (best_gain_fov + 1e-3).min(requested.fov_degrees);
                if !self.is_covered(RenderPose {
                    fov_degrees: beat_fov,
                    ..stepped
                }) {
                    continue;
                }
                let f_step = bisect_max_fov_bracketed(
                    &self.input,
                    self.aspect,
                    stepped.yaw,
                    stepped.pitch,
                    beat_fov,
                    requested.fov_degrees,
                    8,
                );
                if f_step > best_gain_fov {
                    best_gain_fov = f_step;
                    best_gain = Some((
                        f_step,
                        RenderPose {
                            fov_degrees: f_step,
                            ..stepped
                        },
                    ));
                }
            }
        }
        if let Some((_, pose)) = best_gain {
            return Ok(pose);
        }

        // Stall fallback: only runs when Pass A and Pass B made zero progress below
        // `requested.fov_degrees`. Probes the 16 half-step midpoint angles (11.25° offset,
        // bisecting every 22.5° compass gap) plus sub-`near` bisection along the primary rays
        // so razor-thin diagonal ridges never stagnate below `self.cap`.
        if f_here + 1e-3 < requested.fov_degrees {
            let mut half_dirs = [[0.0_f32; 2]; 16];
            for (k, slot) in half_dirs.iter_mut().enumerate() {
                let (s, c) = ((k as f32 + 0.5) * (std::f32::consts::TAU / 16.0)).sin_cos();
                *slot = [c, s];
            }
            for &[dir_y, dir_p] in &half_dirs {
                let mut fit_hi: Option<f32> = None;
                for scale in [1.0_f32, 0.35, 0.12] {
                    let s = max_shift * scale;
                    if best_fit.is_some_and(|(bd, _)| s >= bd) {
                        continue;
                    }
                    let cand = RenderPose {
                        yaw: cur.yaw + dir_y * s,
                        pitch: (cur.pitch + dir_p * s).clamp(-MAX_PITCH, MAX_PITCH),
                        fov_degrees: requested.fov_degrees,
                    };
                    if self.is_covered(cand) {
                        fit_hi = Some(s);
                        break;
                    }
                }
                if let Some(mut hi) = fit_hi {
                    let mut lo = 0.0_f32;
                    for _ in 0..10 {
                        if hi - lo < 5e-5 {
                            break;
                        }
                        let mid = 0.5 * (lo + hi);
                        let cand = RenderPose {
                            yaw: cur.yaw + dir_y * mid,
                            pitch: (cur.pitch + dir_p * mid).clamp(-MAX_PITCH, MAX_PITCH),
                            fov_degrees: requested.fov_degrees,
                        };
                        if self.is_covered(cand) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    if best_fit.is_none_or(|(d, _)| hi < d) {
                        best_fit = Some((
                            hi,
                            RenderPose {
                                yaw: cur.yaw + dir_y * hi,
                                pitch: (cur.pitch + dir_p * hi).clamp(-MAX_PITCH, MAX_PITCH),
                                fov_degrees: requested.fov_degrees,
                            },
                        ));
                    }
                }
            }
            if let Some((_, pose)) = best_fit {
                return Ok(pose);
            }

            let probe_gain_ray = |dir_y: f32,
                                  dir_p: f32,
                                  span: f32,
                                  best_gain_fov: &mut f32,
                                  best_gain: &mut Option<(f32, RenderPose)>|
             -> f32 {
                let far = RenderPose {
                    yaw: cur.yaw + dir_y * span,
                    pitch: (cur.pitch + dir_p * span).clamp(-MAX_PITCH, MAX_PITCH),
                    fov_degrees: cur.fov_degrees,
                };
                let max_stepped = if self.is_covered(far) {
                    far
                } else {
                    self.bisect_segment(cur, far, 6)
                };
                let max_dy = max_stepped.yaw - cur.yaw;
                let max_dp = max_stepped.pitch - cur.pitch;
                let reach = max_dy.hypot(max_dp);
                if reach < 1e-5 {
                    return 0.0;
                }
                for frac in [1.0_f32, 0.5] {
                    if *best_gain_fov + 1e-3 >= requested.fov_degrees {
                        break;
                    }
                    let stepped = RenderPose {
                        yaw: cur.yaw + max_dy * frac,
                        pitch: (cur.pitch + max_dp * frac).clamp(-MAX_PITCH, MAX_PITCH),
                        fov_degrees: cur.fov_degrees,
                    };
                    let beat_fov = (*best_gain_fov + 1e-3).min(requested.fov_degrees);
                    if !self.is_covered(RenderPose {
                        fov_degrees: beat_fov,
                        ..stepped
                    }) {
                        continue;
                    }
                    let f_step = bisect_max_fov_bracketed(
                        &self.input,
                        self.aspect,
                        stepped.yaw,
                        stepped.pitch,
                        beat_fov,
                        requested.fov_degrees,
                        8,
                    );
                    if f_step > *best_gain_fov {
                        *best_gain_fov = f_step;
                        *best_gain = Some((
                            f_step,
                            RenderPose {
                                fov_degrees: f_step,
                                ..stepped
                            },
                        ));
                    }
                }
                reach
            };

            let mut best_reach: Option<(f32, f32)> = None;
            let record_reach = |best_reach: &mut Option<(f32, f32)>, ang: f32, reach: f32| {
                if reach > 1e-5 && best_reach.is_none_or(|(br, _)| reach > br) {
                    *best_reach = Some((reach, ang));
                }
            };
            for (k, &[dir_y, dir_p]) in half_dirs.iter().enumerate() {
                if best_gain_fov + 1e-3 >= requested.fov_degrees {
                    break;
                }
                let ang = (k as f32 + 0.5) * (std::f32::consts::TAU / 16.0);
                let reach =
                    probe_gain_ray(dir_y, dir_p, max_shift, &mut best_gain_fov, &mut best_gain);
                record_reach(&mut best_reach, ang, reach);
            }
            if best_gain.is_none() {
                // Also record reach along the primary compass rays so narrow ridges near a
                // primary angle seed local angular refinement accurately.
                for k in 0..16 {
                    if best_gain_fov + 1e-3 >= requested.fov_degrees {
                        break;
                    }
                    let ang = k as f32 * (std::f32::consts::TAU / 16.0);
                    let (dir_p, dir_y) = ang.sin_cos();
                    let reach = probe_gain_ray(
                        dir_y,
                        dir_p,
                        max_shift * 0.12,
                        &mut best_gain_fov,
                        &mut best_gain,
                    );
                    record_reach(&mut best_reach, ang, reach);
                }
            }
            // If all 32 coarse rays had zero reach (e.g. a narrow diagonal corridor on a
            // large FOV jump), scan a tight 64-angle ring (`5.625°` spacing) to locate the
            // corridor before local angular refinement.
            if best_gain.is_none() && best_reach.is_none() {
                for probe_r in [max_shift.min(0.003), max_shift.min(0.001)] {
                    for k in 0..64 {
                        if best_gain_fov + 1e-3 >= requested.fov_degrees {
                            break;
                        }
                        let ang = k as f32 * (std::f32::consts::TAU / 64.0);
                        let (dir_p, dir_y) = ang.sin_cos();
                        let cand = RenderPose {
                            yaw: cur.yaw + dir_y * probe_r,
                            pitch: (cur.pitch + dir_p * probe_r).clamp(-MAX_PITCH, MAX_PITCH),
                            fov_degrees: cur.fov_degrees,
                        };
                        if self.is_covered(cand) {
                            let reach = probe_gain_ray(
                                dir_y,
                                dir_p,
                                max_shift,
                                &mut best_gain_fov,
                                &mut best_gain,
                            );
                            record_reach(&mut best_reach, ang, reach.max(probe_r));
                        }
                    }
                    if best_gain.is_some() || best_reach.is_some() {
                        break;
                    }
                }
            }
            // If fixed rays still straddled a razor-thin ridge, refine around the
            // deepest-reach corridor axis down to ±1.4° (only 6 extra probes).
            if best_gain.is_none()
                && let Some((mut best_r, mut center_ang)) = best_reach
            {
                for delta_deg in [5.625_f32, 2.8125, 1.406_25] {
                    let delta = delta_deg.to_radians();
                    let mut next_ang = center_ang;
                    for sign in [-1.0_f32, 1.0] {
                        let ang = center_ang + sign * delta;
                        let (dir_p, dir_y) = ang.sin_cos();
                        let reach = probe_gain_ray(
                            dir_y,
                            dir_p,
                            max_shift,
                            &mut best_gain_fov,
                            &mut best_gain,
                        );
                        if reach > best_r {
                            best_r = reach;
                            next_ang = ang;
                        }
                    }
                    center_ang = next_ang;
                    if best_gain.is_some() {
                        break;
                    }
                }
            }
            if let Some((_, pose)) = best_gain {
                return Ok(pose);
            }
        }

        Ok(RenderPose {
            fov_degrees: f_here,
            ..cur
        })
    }

    /// Advance fixed-timestep autocam motion with rate/acceleration bounds and
    /// boundary-steered inductive kinematic braking.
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

        let lut_gen_before = self.lut_generation();
        let fp_key = FixedPointKey::new(target, frame_seconds, lut_gen_before);
        // Exact fixed-point fast-path: if the prior full step for this identical
        // `(target, dt, lut_generation)` left `(pose, vel, detour_yaw_sign)` bit-identical
        // without mutating the LUT (e.g. settled against a boundary where `prev != target`),
        // repeating the pure step function yields the exact same state without coverage sweeps.
        if ALLOW_STATIONARY_FAST_PATH && self.fixed_point == Some(fp_key) {
            self.state = Some((prev, vel, index));
            return Ok(prev);
        }
        self.fixed_point = None;

        // Stationary fast-path: `prev` was already certified by this immutable `Controller`
        // (calibration/viewport rebuilds and `reset()` clear `self.state` to `None`). When
        // velocity is zero, clamped FOV is unchanged, and wrapped angular error to `target`
        // is below the `< 1e-6` deadband, the full step clears `detour_yaw_sign`, selects
        // zero velocity and `prev.fov_degrees`, and returns `prev` unchanged.
        if ALLOW_STATIONARY_FAST_PATH && vel == [0.0; 2] && target.fov_degrees == prev.fov_degrees {
            let dy_short = wrap_angle(target.yaw - prev.yaw);
            let dp = target.pitch - prev.pitch;
            if dy_short.hypot(dp) < 1e-6 {
                // Match `prev + 0.0 * dt` bit-for-bit (normalizing `-0.0` to `+0.0`).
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
        // Plan translation at `base_fov <= prev.fov_degrees` so a requested zoom-out near a
        // boundary can never deadlock panning or force emergency braking; zoom-out is then
        // resolved independently along the chosen step.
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
            // Single-frame capture cap `dist_target / dt` prevents undamped 4-frame limit cycles.
            let v_mag = (2.0 * ACCEL * dist_target)
                .sqrt()
                .min(RATE)
                .min(dist_target / dt);
            [v_mag * goal_dir[0], v_mag * goal_dir[1]]
        };

        let max_dv = ACCEL * dt;
        let next_vel = clamp_accel_and_rate(vel, desired_vel, max_dv, RATE);

        let cur_spd = vel[0].hypot(vel[1]);
        let v_brake = if cur_spd > max_dv {
            let s = (cur_spd - max_dv) / cur_spd;
            [vel[0] * s, vel[1] * s]
        } else {
            [0.0; 2]
        };

        const STEER_ANGLES_DEG: [f32; 8] = [-75.0, -55.0, -35.0, -18.0, 18.0, 35.0, 55.0, 75.0];
        let mut steer_cands = [(0.0_f32, 0_usize, [0.0_f32; 2]); 8];
        let mut steer_len = 0_usize;
        let mut steer_built = false;

        let mut plan_velocity =
            |ctrl: &mut Self, mode: MotionCertMode| -> Option<([f32; 2], bool)> {
                if ctrl.braking_safe_with(prev, next_vel, base_fov, dt, mode) {
                    return Some((next_vel, true));
                }
                if !steer_built {
                    for (ord, &deg) in STEER_ANGLES_DEG.iter().enumerate() {
                        let (s, c) = deg.to_radians().sin_cos();
                        let rotated = [
                            desired_vel[0] * c - desired_vel[1] * s,
                            desired_vel[0] * s + desired_vel[1] * c,
                        ];
                        let cand = clamp_accel_and_rate(vel, rotated, max_dv, RATE);
                        let progress = cand[0] * goal_dir[0] + cand[1] * goal_dir[1];
                        if progress > 0.0 {
                            steer_cands[steer_len] = (progress, ord, cand);
                            steer_len += 1;
                        }
                    }
                    steer_cands[..steer_len]
                        .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    steer_built = true;
                }
                for &(_, _, cand) in &steer_cands[..steer_len] {
                    if ctrl.braking_safe_with(prev, cand, base_fov, dt, mode) {
                        return Some((cand, true));
                    }
                }
                if ctrl.braking_safe_with(prev, v_brake, base_fov, dt, mode) {
                    let vel_iters = if mode.use_witness_margin { 4 } else { 8 };
                    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
                    for _ in 0..vel_iters {
                        let mid = 0.5 * (lo + hi);
                        let v_mid = [
                            v_brake[0] + (next_vel[0] - v_brake[0]) * mid,
                            v_brake[1] + (next_vel[1] - v_brake[1]) * mid,
                        ];
                        if ctrl.braking_safe_with(prev, v_mid, base_fov, dt, mode) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let chosen_v = [
                        v_brake[0] + (next_vel[0] - v_brake[0]) * lo,
                        v_brake[1] + (next_vel[1] - v_brake[1]) * lo,
                    ];
                    let prop_yaw =
                        (f64::from(prev.yaw) + f64::from(chosen_v[0]) * f64::from(dt)) as f32;
                    let prop_pitch =
                        ((f64::from(prev.pitch) + f64::from(chosen_v[1]) * f64::from(dt)) as f32)
                            .clamp(-MAX_PITCH, MAX_PITCH);
                    if mode.use_witness_margin
                        && v_brake == [0.0; 2]
                        && dist_target >= 1e-6
                        && prop_yaw.to_bits() == prev.yaw.to_bits()
                        && prop_pitch.to_bits() == prev.pitch.to_bits()
                    {
                        return None;
                    }
                    return Some((chosen_v, true));
                }
                if mode.use_witness_margin {
                    None
                } else {
                    Some((v_brake, false))
                }
            };

        let (cert_mode, chosen_vel, vel_certified) =
            if let Some((v, ok)) = plan_velocity(self, FAST_MOTION) {
                (FAST_MOTION, v, ok)
            } else {
                let (v, ok) = plan_velocity(self, EXACT_MOTION).unwrap_or((v_brake, false));
                (EXACT_MOTION, v, ok)
            };

        let (chosen_fov, proposed_certified) = if next_fov <= base_fov {
            (base_fov, vel_certified)
        } else if self.braking_safe_with(prev, chosen_vel, next_fov, dt, cert_mode) {
            (next_fov, true)
        } else {
            let fov_iters = if cert_mode.use_witness_margin { 4 } else { 6 };
            let (mut lo, mut hi) = (base_fov, next_fov);
            for _ in 0..fov_iters {
                let mid = 0.5 * (lo + hi);
                if self.braking_safe_with(prev, chosen_vel, mid, dt, cert_mode) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            if cert_mode.use_witness_margin && chosen_vel == [0.0; 2] && lo == base_fov {
                // Stationary zoom-out made zero progress under the fast witness margin:
                // retry with exact non-margin witnesses so zoom reaches the exact boundary.
                if self.braking_safe_with(prev, chosen_vel, next_fov, dt, EXACT_MOTION) {
                    (next_fov, true)
                } else {
                    let (mut elo, mut ehi) = (base_fov, next_fov);
                    for _ in 0..6 {
                        let mid = 0.5 * (elo + ehi);
                        if self.braking_safe_with(prev, chosen_vel, mid, dt, EXACT_MOTION) {
                            elo = mid;
                        } else {
                            ehi = mid;
                        }
                    }
                    (elo, vel_certified)
                }
            } else {
                (lo, vel_certified)
            }
        };

        let proposed = RenderPose {
            yaw: (f64::from(prev.yaw) + f64::from(chosen_vel[0]) * f64::from(dt)) as f32,
            pitch: ((f64::from(prev.pitch) + f64::from(chosen_vel[1]) * f64::from(dt)) as f32)
                .clamp(-MAX_PITCH, MAX_PITCH),
            fov_degrees: chosen_fov,
        };
        // `braking_safe_with` already certified `(prev.yaw + vx*dt, prev.pitch + vy*dt)` at
        // `chosen_fov` unless pitch was clamped to `±MAX_PITCH` or `v_brake` failed certification.
        let pitch_unclamped =
            ((f64::from(prev.pitch) + f64::from(chosen_vel[1]) * f64::from(dt)) as f32).abs()
                <= MAX_PITCH;
        let actual = if (proposed_certified && pitch_unclamped)
            || self.is_covered_with(proposed, cert_mode)
        {
            proposed
        } else {
            self.bisect_segment_with(prev, proposed, 14, EXACT_MOTION)
        };
        let actual_vel = {
            let vx = (f64::from(actual.yaw) - f64::from(prev.yaw)) / f64::from(dt);
            let vy = (f64::from(actual.pitch) - f64::from(prev.pitch)) / f64::from(dt);
            if vx.is_finite() && vy.is_finite() {
                [vx as f32, vy as f32]
            } else {
                [0.0; 2]
            }
        };
        if ALLOW_STATIONARY_FAST_PATH
            && self.lut_generation() == lut_gen_before
            && actual.yaw.to_bits() == prev.yaw.to_bits()
            && actual.pitch.to_bits() == prev.pitch.to_bits()
            && actual.fov_degrees.to_bits() == prev.fov_degrees.to_bits()
            && actual_vel[0].to_bits() == vel[0].to_bits()
            && actual_vel[1].to_bits() == vel[1].to_bits()
            && self.detour_yaw_sign == prev_detour_sign
        {
            self.fixed_point = Some(fp_key);
        }
        self.state = Some((actual, actual_vel, index));
        Ok(actual)
    }

    #[inline]
    fn horizontal_fov_rad(&self, vfov_deg: f32) -> f64 {
        let half_v = f64::from(vfov_deg.clamp(MIN_FOV, MAX_FOV)).to_radians() * 0.5;
        2.0 * (half_v.tan() * self.aspect).atan()
    }

    /// Choose the reachable angular yaw delta from `prev` toward `target_yaw`.
    ///
    /// Takes the shortest wrapped arc whenever it stays inside covered space (including
    /// full-360° wrap across `±π`). On wide partial panoramas whose shortest arc crosses
    /// an uncovered gap, routes the covered way around and retains that detour direction
    /// until the shortest arc aligns or is safely past the antipode with hysteresis.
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
        let short_sign = dy_short.signum() as i8;
        let short_ok = self.arc_is_passable_motion(prev, dy_short, target_pitch, fov);
        if short_ok {
            if self.detour_yaw_sign != 0 && short_sign != self.detour_yaw_sign {
                // Retain a committed opposite-direction detour unless the direct arc is
                // clearly shorter than the antipode AND stays passable with FOV hysteresis.
                let dy_alt = dy_short - dy_short.signum() * std::f32::consts::TAU;
                let margin_fov = (fov * 1.05).min(self.cap);
                let clearly_clear = dy_short.abs() <= std::f32::consts::PI - 0.25
                    && self.arc_is_passable_motion(prev, dy_short, target_pitch, margin_fov);
                if !clearly_clear && self.arc_is_passable_motion(prev, dy_alt, target_pitch, fov) {
                    return dy_alt;
                }
            }
            self.detour_yaw_sign = 0;
            return dy_short;
        }
        let dy_alt = dy_short - dy_short.signum() * std::f32::consts::TAU;
        if self.arc_is_passable_motion(prev, dy_alt, target_pitch, fov) {
            self.detour_yaw_sign = dy_alt.signum() as i8;
            return dy_alt;
        }
        self.detour_yaw_sign = 0;
        dy_short
    }

    /// Check whether a yaw arc `prev.yaw -> prev.yaw + dy` avoids uncovered longitude gaps.
    ///
    /// Sample spacing is bounded strictly below the viewport's horizontal FOV (`<= 0.65 * hfov`)
    /// so consecutive certified viewports overlap horizontally and cannot step over narrow gaps.
    fn arc_is_passable(&self, prev: RenderPose, dy: f32, target_pitch: f32, fov: f32) -> bool {
        let hfov = self.horizontal_fov_rad(fov);
        arc_is_passable_with(
            prev,
            dy,
            target_pitch,
            fov,
            hfov,
            self.anchor[1],
            &self.lut,
            |p| self.is_covered(p),
        )
    }

    fn arc_is_passable_motion(
        &mut self,
        prev: RenderPose,
        dy: f32,
        target_pitch: f32,
        fov: f32,
    ) -> bool {
        let hfov = self.horizontal_fov_rad(fov);
        let anchor_pitch = self.anchor[1];
        let min_arc = (hfov * 0.25).min(0.02) as f32;
        if dy.abs() < min_arc {
            return true;
        }
        arc_is_passable_steps(dy, hfov, |t| {
            let yaw = prev.yaw + dy * t;
            let pitch = (prev.pitch + (target_pitch - prev.pitch) * t).clamp(-MAX_PITCH, MAX_PITCH);
            let p_req = RenderPose {
                yaw,
                pitch,
                fov_degrees: fov,
            };
            let p_anchor = RenderPose {
                yaw,
                pitch: anchor_pitch,
                fov_degrees: fov,
            };
            let p_zero = RenderPose {
                yaw,
                pitch: 0.0,
                fov_degrees: fov,
            };
            if self.lut.contains(p_anchor) || self.lut.contains(p_req) || self.lut.contains(p_zero)
            {
                return true;
            }
            self.is_covered_with(p_anchor, EXACT_MOTION)
                || self.is_covered_with(p_req, EXACT_MOTION)
                || self.is_covered_with(p_zero, EXACT_MOTION)
        })
    }

    #[cfg(test)]
    fn braking_safe(&mut self, prev: RenderPose, cand_v: [f32; 2], fov: f32, dt: f32) -> bool {
        self.braking_safe_with(prev, cand_v, fov, dt, EXACT_MOTION)
    }

    fn braking_safe_with(
        &mut self,
        prev: RenderPose,
        cand_v: [f32; 2],
        fov: f32,
        dt: f32,
        mode: MotionCertMode,
    ) -> bool {
        let dt_f = f64::from(dt);
        let vx = f64::from(cand_v[0]);
        let vy = f64::from(cand_v[1]);
        let step_len = (vx * dt_f).hypot(vy * dt_f);
        if !step_len.is_finite() {
            return false;
        }
        let max_step = (self.horizontal_fov_rad(fov) * 0.65).clamp(2e-3, 0.04);
        let p = RenderPose {
            yaw: (f64::from(prev.yaw) + vx * dt_f) as f32,
            pitch: (f64::from(prev.pitch) + vy * dt_f) as f32,
            fov_degrees: fov,
        };
        let spd = vx.hypot(vy);
        let brake_ray = if spd >= 1e-6 {
            let (ux, uy) = (vx / spd, vy / spd);
            let a = f64::from(ACCEL);
            // Exact discrete stopping distance: sum_{k=1}^{m} (spd - k*a*dt)*dt where m = floor(spd/(a*dt)).
            // Factored form avoids overflow/cancellation even for tiny `dt`.
            let m = (spd / (a * dt_f)).floor();
            let total_d = (m * dt_f * (spd - 0.5 * a * dt_f * (m + 1.0))).max(0.0);
            if !total_d.is_finite() {
                return false;
            }
            (total_d > 1e-6).then_some((ux, uy, total_d))
        } else {
            None
        };

        // Fail fast on the braking endpoint before paying near-boundary DFS on `p`:
        // invalid steering candidates pointing into a wall usually land deep outside at `total_d`
        // and reject in <1 us with zero DFS boxes.
        if let Some((ux, uy, total_d)) = brake_ray {
            let q_end = RenderPose {
                yaw: (f64::from(p.yaw) + ux * total_d) as f32,
                pitch: (f64::from(p.pitch) + uy * total_d) as f32,
                fov_degrees: fov,
            };
            if !self.is_covered_with(q_end, mode) {
                return false;
            }
        }
        if !self.is_covered_with(p, mode) {
            return false;
        }
        if step_len > max_step {
            let segs = ((step_len / max_step).ceil() as usize).clamp(2, 64);
            for k in 1..segs {
                let t = k as f64 / segs as f64;
                let p_mid = RenderPose {
                    yaw: (f64::from(prev.yaw) + vx * dt_f * t) as f32,
                    pitch: (f64::from(prev.pitch) + vy * dt_f * t) as f32,
                    fov_degrees: fov,
                };
                if !self.is_covered_with(p_mid, mode) {
                    return false;
                }
            }
        }
        if let Some((ux, uy, total_d)) = brake_ray {
            let samples = ((total_d / max_step).ceil() as usize).clamp(4, 128);
            // `k == samples` was already certified above; check midpoint next to reject curved
            // boundaries early, then cover the remaining braking ray at sub-hfov spacing.
            let mid = samples / 2;
            if mid >= 1 && mid < samples {
                let d = total_d * (mid as f64 / samples as f64);
                let q_mid = RenderPose {
                    yaw: (f64::from(p.yaw) + ux * d) as f32,
                    pitch: (f64::from(p.pitch) + uy * d) as f32,
                    fov_degrees: fov,
                };
                if !self.is_covered_with(q_mid, mode) {
                    return false;
                }
            }
            for k in (1..samples).rev() {
                if k == mid {
                    continue;
                }
                let d = total_d * (k as f64 / samples as f64);
                let q = RenderPose {
                    yaw: (f64::from(p.yaw) + ux * d) as f32,
                    pitch: (f64::from(p.pitch) + uy * d) as f32,
                    fov_degrees: fov,
                };
                if !self.is_covered_with(q, mode) {
                    return false;
                }
            }
        }
        true
    }

    fn bisect_segment(&self, a: RenderPose, b: RenderPose, iters: usize) -> RenderPose {
        if self.is_covered(b) {
            return b;
        }
        self.bisect_uncovered_end(a, b, iters, 2e-5)
    }

    fn bisect_segment_with(
        &mut self,
        a: RenderPose,
        b: RenderPose,
        iters: usize,
        mode: MotionCertMode,
    ) -> RenderPose {
        if self.is_covered_with(b, mode) {
            return b;
        }
        bisect_uncovered_end_with(a, b, iters, 2e-5, |p| self.is_covered_with(p, mode))
    }

    /// Bisect `[a, b]` assuming `a` is covered and `b` is already known uncovered.
    fn bisect_uncovered_end(
        &self,
        a: RenderPose,
        b: RenderPose,
        iters: usize,
        tol: f64,
    ) -> RenderPose {
        bisect_uncovered_end_with(a, b, iters, tol, |p| self.is_covered(p))
    }

    /// Bisect `[a, b]` during initial wall-contact search, preserving tri-state `PoseCert`
    /// so an inconclusive `BudgetExhausted` midpoint on a stereo seam does not collapse the
    /// contact bracket into a premature wall stop. Returns `(contact, certified_fallback)`
    /// where `certified_fallback` is always certified at `CERTIFY_BUDGET`.
    fn bisect_contact_uncovered_end(
        &self,
        a: RenderPose,
        b: RenderPose,
        iters: usize,
        tol: f64,
        allow_escalate: bool,
    ) -> (RenderPose, RenderPose) {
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
            return (a, a);
        }
        let pose_at = |t: f64| RenderPose {
            yaw: (ay + dy * t) as f32,
            pitch: (ap + dp * t) as f32,
            fov_degrees: (af + df * t) as f32,
        };
        let span = dy.hypot(dp).max(df.abs().to_radians());
        let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
        let mut cert_lo = 0.0_f64;
        let mut escalations = 0_u8;
        for _ in 0..iters {
            let rem_span = (hi - lo) * span;
            if rem_span < tol {
                break;
            }
            let mid = 0.5 * (lo + hi);
            let cand = pose_at(mid);
            match self.pose_cert_budget(cand, CERTIFY_BUDGET) {
                PoseCert::Covered => {
                    lo = mid;
                    cert_lo = mid;
                }
                PoseCert::Uncovered => hi = mid,
                PoseCert::BudgetExhausted => {
                    // On small single-frame drags (`tol >= 1.9e-5`) only escalate wide
                    // brackets (`> 4e-3`) so work budgets stay tight. On large drags where
                    // sub-milliradian contact error amplifies across the tangent probe
                    // radius on the attenuation ramp, refine down to `tol * 15.0`.
                    let min_escalate_span = if tol >= 1.9e-5 { 4e-3 } else { tol * 15.0 };
                    let max_escalations = if tol >= 1.9e-5 { 4 } else { 8 };
                    if allow_escalate
                        && rem_span > min_escalate_span
                        && escalations < max_escalations
                    {
                        escalations += 1;
                        match self.pose_cert_budget(cand, CERTIFY_BUDGET * 4) {
                            PoseCert::Covered => lo = mid,
                            PoseCert::Uncovered | PoseCert::BudgetExhausted => hi = mid,
                        }
                    } else {
                        hi = mid;
                    }
                }
            }
        }
        (pose_at(lo), pose_at(cert_lo))
    }

    fn constrain_pan_at_fov(&self, base: RenderPose, requested: RenderPose) -> RenderPose {
        let step_span = (requested.yaw - base.yaw)
            .hypot(requested.pitch - base.pitch)
            .max(
                (requested.fov_degrees - base.fov_degrees)
                    .abs()
                    .to_radians(),
            );
        let hfov = self.horizontal_fov_rad(base.fov_degrees);
        // Scale the wall-contact probe to ~0.1% of the viewport's horizontal FOV (~1-2 px)
        // so tight FOVs (e.g. 1 deg) never exhibit a visible dead zone, while already-
        // contacted drags exit in 1 probe without wasting bisections along the wall.
        let near_tol = (hfov as f32 * 0.001).clamp(1e-5, 1e-3);
        // Scale contact precision relative to the tangent probe radius `eps` and drag length
        // so large drags on the attenuation ramp or plateau never suffer contact-amplified
        // angle jumps, while small single-frame drags stay at the low 2e-5 tolerance.
        let eps_est = (f64::from(step_span) * 0.5).clamp(0.002, 0.010);
        let contact_tol =
            (hfov * 0.0005 * eps_est / (10.0 * f64::from(step_span).max(1e-4))).clamp(2e-6, 2e-5);
        let contact_iters = |seg_span: f64, min_iters: usize, max_iters: usize| -> usize {
            if seg_span <= contact_tol {
                return min_iters;
            }
            ((seg_span / contact_tol).log2().ceil() as usize).clamp(min_iters, max_iters)
        };
        let (contact, contact_certified) = if step_span > near_tol * 2.0 {
            let t_near = near_tol / step_span;
            let near = RenderPose {
                yaw: base.yaw + (requested.yaw - base.yaw) * t_near,
                pitch: (base.pitch + (requested.pitch - base.pitch) * t_near)
                    .clamp(-MAX_PITCH, MAX_PITCH),
                fov_degrees: base.fov_degrees + (requested.fov_degrees - base.fov_degrees) * t_near,
            };
            let large_drag = contact_tol < 1.9e-5;
            let near_cert = self.pose_cert_budget(near, CERTIFY_BUDGET);
            let near_passable = near_cert == PoseCert::Covered
                || (large_drag
                    && near_cert == PoseCert::BudgetExhausted
                    && self.pose_cert_budget(near, CERTIFY_BUDGET * 4) == PoseCert::Covered);
            if near_passable {
                let seg_span = f64::from((step_span - near_tol).max(0.0));
                let iters = contact_iters(seg_span, 12, 20);
                let (c, c_cert) =
                    self.bisect_contact_uncovered_end(near, requested, iters, contact_tol, true);
                let safe_cert = if near_cert == PoseCert::Covered || c_cert != near {
                    c_cert
                } else {
                    base
                };
                (c, safe_cert)
            } else {
                // Distinguish already-on-wall drags (exit in 1 bounded probe) from
                // near-wall starts inside `(base, near)` that need contact refinement to
                // avoid stepping discontinuities when `near` crosses the boundary.
                let tiny_frac = (contact_tol * 4.0 / f64::from(near_tol)).clamp(0.01, 0.08) as f32;
                let tiny = RenderPose {
                    yaw: base.yaw + (near.yaw - base.yaw) * tiny_frac,
                    pitch: (base.pitch + (near.pitch - base.pitch) * tiny_frac)
                        .clamp(-MAX_PITCH, MAX_PITCH),
                    fov_degrees: base.fov_degrees
                        + (near.fov_degrees - base.fov_degrees) * tiny_frac,
                };
                let tiny_cert = pose_cert_input_budget(&self.input, self.aspect, tiny, 96);
                let tiny_covered = tiny_cert == PoseCert::Covered
                    || (large_drag
                        && tiny_cert == PoseCert::BudgetExhausted
                        && pose_cert_input_budget(&self.input, self.aspect, tiny, CERTIFY_BUDGET)
                            == PoseCert::Covered);
                if tiny_covered {
                    let seg_span = f64::from(near_tol * (1.0 - tiny_frac));
                    let iters = if large_drag {
                        contact_iters(seg_span, 3, 10)
                    } else {
                        3
                    };
                    self.bisect_contact_uncovered_end(tiny, near, iters, contact_tol, false)
                } else {
                    (base, base)
                }
            }
        } else {
            let iters = contact_iters(f64::from(step_span), 12, 16);
            self.bisect_contact_uncovered_end(base, requested, iters, contact_tol, true)
        };
        let certify_contact_fallback = || -> RenderPose {
            if contact == contact_certified || self.is_covered(contact) {
                return contact;
            }
            // `contact` was certified at higher DFS budget during contact search; find the
            // furthest standard-budget certified point along `contact_certified -> contact`
            // (allowing tiny perpendicular offsets off a stereo seam while keeping forward travel).
            let seg_y = contact.yaw - contact_certified.yaw;
            let seg_p = contact.pitch - contact_certified.pitch;
            let seg_len = seg_y.hypot(seg_p);
            let (px, py) = if seg_len > 1e-4 {
                (-seg_p / seg_len, seg_y / seg_len)
            } else {
                (0.0, 0.0)
            };
            let try_at = |t: f32, offsets: &[f32]| -> Option<RenderPose> {
                let base_y = contact_certified.yaw + seg_y * t;
                let base_p = contact_certified.pitch + seg_p * t;
                let base_f = contact_certified.fov_degrees
                    + (contact.fov_degrees - contact_certified.fov_degrees) * t;
                for &d in offsets {
                    let cand = RenderPose {
                        yaw: base_y + px * d,
                        pitch: (base_p + py * d).clamp(-MAX_PITCH, MAX_PITCH),
                        fov_degrees: base_f,
                    };
                    if self.is_covered(cand) {
                        return Some(cand);
                    }
                }
                None
            };
            if seg_len > 1e-4
                && let Some(c) = try_at(1.0, &[0.001, -0.001, 0.002, -0.002, 0.004, -0.004])
            {
                return c;
            }
            let offsets: &[f32] = if seg_len > 1e-4 {
                &[0.0, 0.002, -0.002, 0.005, -0.005]
            } else {
                &[0.0]
            };
            let mut best = contact_certified;
            let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
            for _ in 0..6 {
                let mid = 0.5 * (lo + hi);
                if let Some(c) = try_at(mid, offsets) {
                    lo = mid;
                    best = c;
                } else {
                    hi = mid;
                }
            }
            best
        };
        let rem_y = requested.yaw - contact.yaw;
        let rem_p = requested.pitch - contact.pitch;
        if rem_y.hypot(rem_p) < 1e-5 {
            return certify_contact_fallback();
        }
        let slid = self.tangent_slide(contact, rem_y, rem_p);
        if slid == contact {
            certify_contact_fallback()
        } else {
            slid
        }
    }

    fn tangent_slide(&self, contact: RenderPose, rem_y: f32, rem_p: f32) -> RenderPose {
        let rem_norm = rem_y.hypot(rem_p);
        if rem_norm < 1e-6 {
            return contact;
        }
        let eps = (rem_norm * 0.5).clamp(0.002, 0.010);
        let probe_status_budget = |ang: f32, budget: usize| -> PoseCert {
            let (s, c) = ang.sin_cos();
            self.pose_cert_budget(
                RenderPose {
                    yaw: contact.yaw + c * eps,
                    pitch: (contact.pitch + s * eps).clamp(-MAX_PITCH, MAX_PITCH),
                    fov_degrees: contact.fov_degrees,
                },
                budget,
            )
        };
        let probe_status = |ang: f32| -> PoseCert { probe_status_budget(ang, CERTIFY_BUDGET) };

        // Rotation-invariant drag-centered slide cone: any tangent that can slide with
        // `cos_align > SLIDE_DEADZONE_COS` lies within `±max_angle` of `req_ang`.
        // Matching `max_angle = SLIDE_DEADZONE_COS.acos()` ensures attenuation hits zero
        // smoothly at the exact cone boundary. On a head-on wall push both cone edges are
        // uncovered -> exits in 2 probes.
        let req_ang = rem_p.atan2(rem_y);
        let max_angle = SLIDE_DEADZONE_COS.acos();
        let probe_side_seed = |sign: f32| -> Option<f32> {
            let edge_ang = req_ang + sign * max_angle;
            match probe_status(edge_ang) {
                PoseCert::Covered => Some(edge_ang),
                PoseCert::Uncovered => None,
                PoseCert::BudgetExhausted => {
                    // An inconclusive cone-edge probe sits near a complex stereo seam rather
                    // than an uncovered wall; probe slightly deeper inside the covered half,
                    // and if both exhaust budget on a larger drag, retry `edge_ang` once at
                    // `CERTIFY_BUDGET * 4` so stereo seams do not drop a valid slide.
                    let interior_ang = edge_ang + sign * 0.08;
                    match probe_status(interior_ang) {
                        PoseCert::Covered => Some(interior_ang),
                        PoseCert::Uncovered => None,
                        PoseCert::BudgetExhausted => (rem_norm > 0.03
                            && probe_status_budget(edge_ang, CERTIFY_BUDGET * 4)
                                == PoseCert::Covered)
                            .then_some(edge_ang),
                    }
                }
            }
        };
        let left_seed = probe_side_seed(1.0);
        let right_seed = probe_side_seed(-1.0);
        if left_seed.is_none() && right_seed.is_none() {
            return contact;
        }

        let full_angle = SLIDE_FULL_COS.acos();
        // Scale angular refinement with displacement length and attenuation-ramp sensitivity
        // (`d(gain)/d(angle) ~ 10 / rad`) so large drags stay smooth (~1-2 px max) on both
        // the ramp and full-gain plateau without extra probes on small per-frame drags.
        let hfov = self.horizontal_fov_rad(contact.fov_degrees) as f32;
        let plateau_tol = ((hfov * 0.0018) / rem_norm.max(1e-4)).clamp(0.0012, 0.08);
        let ramp_tol = ((hfov * 0.0025) / (rem_norm.max(1e-4) * 10.0)).clamp(0.0005, 0.01);
        let refine_side = |sign: f32, seed_ang: f32| -> (f32, f32, f32) {
            let mut ang_in = seed_ang;
            let mut ang_out = req_ang;
            let mut escalations = 0_u8;
            for iter in 0..12 {
                let mid = 0.5 * (ang_in + ang_out);
                match probe_status(mid) {
                    PoseCert::Covered => ang_in = mid,
                    PoseCert::Uncovered => ang_out = mid,
                    PoseCert::BudgetExhausted => {
                        // Do not misclassify an inconclusive seam probe as uncovered and
                        // collapse the covered tangent bracket: probe slightly toward
                        // `ang_out` (0-box fast-reject near a real wall, covered across an
                        // interior seam), then allow bounded higher-budget and covered-side
                        // fractional probes so narrow stereo seams do not leave a wide
                        // bracket that destabilizes attenuation.
                        let probe_out = mid + 0.25 * (ang_out - mid);
                        match probe_status(probe_out) {
                            PoseCert::Covered => ang_in = probe_out,
                            PoseCert::Uncovered => ang_out = probe_out,
                            PoseCert::BudgetExhausted => {
                                let mut resolved = false;
                                if escalations < 4 {
                                    escalations += 1;
                                    match probe_status_budget(mid, CERTIFY_BUDGET * 4) {
                                        PoseCert::Covered => {
                                            ang_in = mid;
                                            resolved = true;
                                        }
                                        PoseCert::Uncovered => {
                                            ang_out = mid;
                                            resolved = true;
                                        }
                                        PoseCert::BudgetExhausted => {}
                                    }
                                }
                                if !resolved {
                                    for frac in [0.5_f32, 0.25] {
                                        let probe_in = ang_in + (mid - ang_in) * frac;
                                        let status = match probe_status(probe_in) {
                                            PoseCert::BudgetExhausted if escalations < 6 => {
                                                escalations += 1;
                                                probe_status_budget(probe_in, CERTIFY_BUDGET * 4)
                                            }
                                            other => other,
                                        };
                                        match status {
                                            PoseCert::Covered => {
                                                ang_in = probe_in;
                                                resolved = true;
                                                break;
                                            }
                                            PoseCert::Uncovered => {
                                                ang_out = probe_in;
                                                resolved = true;
                                                break;
                                            }
                                            PoseCert::BudgetExhausted => {}
                                        }
                                    }
                                    if !resolved {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                let width = (ang_in - ang_out).abs();
                let in_ramp = (ang_in - req_ang).abs() > full_angle - 0.02;
                if iter >= 2 {
                    let tol = if in_ramp { ramp_tol } else { plateau_tol };
                    if width <= tol {
                        break;
                    }
                }
            }
            let est_ang = 0.5 * (ang_in + ang_out);
            let cos_align = (est_ang - req_ang).cos().clamp(0.0, 1.0);
            (cos_align, ang_in, sign)
        };

        let (cos_align, tang_ang, sign) = match (left_seed, right_seed) {
            (Some(ls), None) => refine_side(1.0, ls),
            (None, Some(rs)) => refine_side(-1.0, rs),
            (Some(ls), Some(rs)) => {
                let l = refine_side(1.0, ls);
                let r = refine_side(-1.0, rs);
                if l.0 >= r.0 { l } else { r }
            }
            (None, None) => unreachable!(),
        };

        if cos_align <= SLIDE_DEADZONE_COS {
            return contact;
        }
        let (ty, tx) = tang_ang.sin_cos();
        let (nx, ny) = if sign > 0.0 { (-ty, tx) } else { (ty, -tx) };
        let proj = rem_y * tx + rem_p * ty;
        if proj < 1e-5 {
            return contact;
        }

        // Smoothly attenuate slide magnitude along the tangent near the head-on deadzone
        // instead of rotating the slide vector into the uncovered wall.
        let gain = if cos_align >= SLIDE_FULL_COS {
            1.0
        } else {
            let u = (cos_align - SLIDE_DEADZONE_COS) / (SLIDE_FULL_COS - SLIDE_DEADZONE_COS);
            u * u * (3.0 - 2.0 * u)
        };
        let slide_len = proj * gain;
        if slide_len < 1e-5 {
            return contact;
        }
        let (slide_y, slide_p) = (tx * slide_len, ty * slide_len);

        let base_inward = (slide_len * 0.08).min(1e-3);
        let cand0 = RenderPose {
            yaw: contact.yaw + slide_y + nx * base_inward,
            pitch: (contact.pitch + slide_p + ny * base_inward).clamp(-MAX_PITCH, MAX_PITCH),
            fov_degrees: contact.fov_degrees,
        };
        let cand0_forward =
            (cand0.yaw - contact.yaw) * rem_y + (cand0.pitch - contact.pitch) * rem_p;
        let cand0_cert = self.pose_cert_budget(cand0, CERTIFY_BUDGET);
        if cand0_forward > 0.0 && cand0_cert == PoseCert::Covered {
            return cand0;
        }

        // If the projected tangential endpoint grazed just outside the wall (e.g. slight
        // tangent residual or gentle boundary curvature on large diagonal drags), try
        // proportional perpendicular inward recovery before falling back to shortening travel.
        if cand0_forward > 0.0 {
            let try_nudge = |inward: f32, iters: usize| -> Option<RenderPose> {
                let cand_nudge = RenderPose {
                    yaw: contact.yaw + slide_y + nx * inward,
                    pitch: (contact.pitch + slide_p + ny * inward).clamp(-MAX_PITCH, MAX_PITCH),
                    fov_degrees: contact.fov_degrees,
                };
                let nudge_forward = (cand_nudge.yaw - contact.yaw) * rem_y
                    + (cand_nudge.pitch - contact.pitch) * rem_p;
                if nudge_forward > 0.0 && self.is_covered(cand_nudge) {
                    Some(self.bisect_uncovered_end(cand_nudge, cand0, iters, 2e-5))
                } else {
                    None
                }
            };
            // When `cand0` hit `BudgetExhausted` (e.g. near a narrow stereo cap corridor),
            // try a bounded small inward ladder first so narrow corridors do not overshoot
            // out the opposite wall.
            if cand0_cert == PoseCert::BudgetExhausted {
                for extra in [0.0005_f32, 0.001, 0.0015, 0.0025, 0.003, 0.004, 0.005] {
                    if let Some(recovered) = try_nudge(base_inward + extra, 2) {
                        return recovered;
                    }
                }
            }
            let first_inward = (slide_len * 0.05).max(0.002);
            let refine_iters = if slide_len > 0.1 { 4 } else { 3 };
            if let Some(recovered) = try_nudge(first_inward, refine_iters) {
                return recovered;
            }
            if slide_len > 0.05
                && let Some(recovered) = try_nudge(slide_len * 0.12, 4)
            {
                return recovered;
            }
        }

        // Follow steeper concave curved boundaries by probing inward along the boundary
        // normal at the full tangential step, only accepting candidates whose net motion
        // stays predominantly aligned with the user's drag direction (no vertical climbs).
        let (req_ux, req_uy) = (rem_y / rem_norm, rem_p / rem_norm);
        for inward in [(slide_len * 0.25).min(0.02), (slide_len * 0.55).min(0.04)] {
            let cand_in = RenderPose {
                yaw: contact.yaw + slide_y + nx * inward,
                pitch: (contact.pitch + slide_p + ny * inward).clamp(-MAX_PITCH, MAX_PITCH),
                fov_degrees: contact.fov_degrees,
            };
            let dy = cand_in.yaw - contact.yaw;
            let dp = cand_in.pitch - contact.pitch;
            let para = dy * req_ux + dp * req_uy;
            let perp = (dy - para * req_ux).hypot(dp - para * req_uy);
            if para > 0.0 && perp <= para * MAX_CURVE_ORTHO_RATIO && self.is_covered(cand_in) {
                return self.bisect_uncovered_end(cand_in, cand0, 2, 2e-5);
            }
        }

        if cand0_forward > 0.0 {
            // Preserve tri-state `PoseCert` in the fallback slide bisection so an
            // inconclusive `BudgetExhausted` midpoint along a stereo seam does not discard
            // the entire upper half `[mid, hi]` of a still-reachable wall slide.
            let mut best = contact;
            let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
            for _ in 0..5 {
                let mid = 0.5 * (lo + hi);
                let pose_at = |t: f32, extra_inward: f32| RenderPose {
                    yaw: contact.yaw + (cand0.yaw - contact.yaw) * t + nx * extra_inward,
                    pitch: (contact.pitch + (cand0.pitch - contact.pitch) * t + ny * extra_inward)
                        .clamp(-MAX_PITCH, MAX_PITCH),
                    fov_degrees: contact.fov_degrees,
                };
                let cand = pose_at(mid, 0.0);
                let try_mid_inward = || -> Option<RenderPose> {
                    for extra in [0.0005_f32, 0.001, 0.0015, 0.0025, 0.003, 0.004, 0.005] {
                        let nudged = pose_at(mid, extra);
                        let nudged_forward = (nudged.yaw - contact.yaw) * rem_y
                            + (nudged.pitch - contact.pitch) * rem_p
                            > 0.0;
                        if nudged_forward
                            && self.pose_cert_budget(nudged, CERTIFY_BUDGET) == PoseCert::Covered
                        {
                            return Some(nudged);
                        }
                    }
                    None
                };
                match self.pose_cert_budget(cand, CERTIFY_BUDGET) {
                    PoseCert::Covered => {
                        lo = mid;
                        best = cand;
                    }
                    PoseCert::Uncovered => {
                        if let Some(nudged) = try_mid_inward() {
                            lo = mid;
                            best = nudged;
                        } else {
                            hi = mid;
                        }
                    }
                    PoseCert::BudgetExhausted => {
                        if let Some(nudged) = try_mid_inward() {
                            lo = mid;
                            best = nudged;
                        } else {
                            let alt = mid + 0.25 * (hi - mid);
                            let alt_pose = pose_at(alt, 0.0);
                            match self.pose_cert_budget(alt_pose, CERTIFY_BUDGET) {
                                PoseCert::Covered => {
                                    lo = alt;
                                    best = alt_pose;
                                }
                                PoseCert::Uncovered => hi = alt,
                                PoseCert::BudgetExhausted => hi = mid,
                            }
                        }
                    }
                }
            }
            best
        } else {
            contact
        }
    }

    fn find_nearest_covered(&self, req: RenderPose) -> Result<RenderPose, String> {
        let fov = req.fov_degrees.clamp(MIN_FOV, self.cap);
        let req_pitch = req.pitch.clamp(-MAX_PITCH, MAX_PITCH);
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

        // 1. Always-valid interior anchor.
        consider(self.anchor[0], self.anchor[1]);
        // 2. Local grid centered on the requested yaw so 360° surfaces and outer stereo cameras
        //    snap directly to the nearest boundary without jumping toward `self.anchor`.
        for iy in -4..=4 {
            let yaw = req.yaw + iy as f32 * 0.22;
            consider(yaw, req_pitch);
            consider(yaw, self.anchor[1]);
            for ip in -6..=6 {
                consider(yaw, ip as f32 * 0.22);
            }
        }
        // 3. Full 2π ring plus anchor neighborhood as global fallback.
        for k in 0..12 {
            let yaw = self.anchor[0] + k as f32 * (std::f32::consts::TAU / 12.0);
            consider(yaw, self.anchor[1]);
            consider(yaw, 0.0);
        }

        let (_, seed) = best.ok_or("no supported coverage pose")?;
        let target = RenderPose {
            yaw: seed.yaw + wrap_angle(req.yaw - seed.yaw),
            pitch: req_pitch,
            fov_degrees: fov,
        };
        Ok(self.bisect_segment(seed, target, 16))
    }
}

#[inline]
fn arc_is_passable_steps(
    dy: f32,
    hfov: f64,
    mut longitude_covered: impl FnMut(f32) -> bool,
) -> bool {
    let max_step = (hfov * 0.65).clamp(1e-3, 0.14);
    let steps = ((f64::from(dy.abs()) / max_step).ceil() as usize).max(4);
    // Fast coarse rejection at midpoint / quarters / eighths before dense sweep.
    for denom in [2usize, 4, 8] {
        if denom > steps {
            break;
        }
        for num in (1..denom).step_by(2) {
            if !longitude_covered(num as f32 / denom as f32) {
                return false;
            }
        }
    }
    for k in 1..steps {
        let t = k as f32 / steps as f32;
        if !longitude_covered(t) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn arc_is_passable_with(
    prev: RenderPose,
    dy: f32,
    target_pitch: f32,
    fov: f32,
    hfov: f64,
    anchor_pitch: f32,
    lut: &InteriorCoverageLut,
    mut is_covered: impl FnMut(RenderPose) -> bool,
) -> bool {
    let min_arc = (hfov * 0.25).min(0.02) as f32;
    if dy.abs() < min_arc {
        return true;
    }
    arc_is_passable_steps(dy, hfov, |t| {
        let yaw = prev.yaw + dy * t;
        let pitch = (prev.pitch + (target_pitch - prev.pitch) * t).clamp(-MAX_PITCH, MAX_PITCH);
        let p_req = RenderPose {
            yaw,
            pitch,
            fov_degrees: fov,
        };
        let p_anchor = RenderPose {
            yaw,
            pitch: anchor_pitch,
            fov_degrees: fov,
        };
        let p_zero = RenderPose {
            yaw,
            pitch: 0.0,
            fov_degrees: fov,
        };
        // Check O(1) interior LUT across all 3 candidate latitudes before any exact query
        // so boundary-riding targets whose requested pitch is uncovered still short-circuit.
        if lut.contains(p_anchor) || lut.contains(p_req) || lut.contains(p_zero) {
            return true;
        }
        is_covered(p_anchor) || is_covered(p_req) || is_covered(p_zero)
    })
}

fn bisect_uncovered_end_with(
    a: RenderPose,
    b: RenderPose,
    iters: usize,
    tol: f64,
    mut is_covered: impl FnMut(RenderPose) -> bool,
) -> RenderPose {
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
    let span = dy.hypot(dp).max(df.abs().to_radians());
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..iters {
        if (hi - lo) * span < tol {
            break;
        }
        let mid = 0.5 * (lo + hi);
        let cand = RenderPose {
            yaw: (ay + dy * mid) as f32,
            pitch: (ap + dp * mid) as f32,
            fov_degrees: (af + df * mid) as f32,
        };
        if is_covered(cand) {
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

#[inline]
fn is_covered_input(input: &PreparedInput, aspect: f64, pose: RenderPose) -> bool {
    is_covered_input_budget(input, aspect, pose, CERTIFY_BUDGET)
}

#[inline]
fn is_covered_input_budget(
    input: &PreparedInput,
    aspect: f64,
    pose: RenderPose,
    budget: usize,
) -> bool {
    pose_cert_input_budget(input, aspect, pose, budget) == PoseCert::Covered
}

#[inline]
fn pose_cert_input_budget(
    input: &PreparedInput,
    aspect: f64,
    pose: RenderPose,
    budget: usize,
) -> PoseCert {
    if !pose.fov_degrees.is_finite()
        || !(MIN_FOV..=MAX_FOV).contains(&pose.fov_degrees)
        || !pose.pitch.is_finite()
        || pose.pitch.abs() > MAX_PITCH
    {
        return PoseCert::Uncovered;
    }
    let h_tan = (f64::from(pose.fov_degrees).to_radians() * 0.5).tan() * aspect;
    if !h_tan.is_finite() || h_tan > MAX_HORIZONTAL_HALF_TAN {
        return PoseCert::Uncovered;
    }
    certify_pose_rect_status(input, aspect, pose, budget)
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
    let x = (f64::from(a) + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    x as f32
}

/// Bisect maximum covered FOV when the caller has already established `lo` is covered
/// and `hi` is uncovered.
fn bisect_max_fov_bracketed(
    input: &PreparedInput,
    aspect: f64,
    yaw: f32,
    pitch: f32,
    mut lo: f32,
    mut hi: f32,
    iters: usize,
) -> f32 {
    for _ in 0..iters {
        let mid = 0.5 * (lo + hi);
        if is_covered_input(
            input,
            aspect,
            RenderPose {
                yaw,
                pitch,
                fov_degrees: mid,
            },
        ) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn bisect_max_fov(
    input: &PreparedInput,
    aspect: f64,
    yaw: f32,
    pitch: f32,
    lo: f32,
    hi: f32,
    iters: usize,
) -> f32 {
    if !is_covered_input(
        input,
        aspect,
        RenderPose {
            yaw,
            pitch,
            fov_degrees: lo,
        },
    ) {
        return 0.0;
    }
    if is_covered_input(
        input,
        aspect,
        RenderPose {
            yaw,
            pitch,
            fov_degrees: hi,
        },
    ) {
        return hi;
    }
    bisect_max_fov_bracketed(input, aspect, yaw, pitch, lo, hi, iters)
}

fn best_pitch_at_yaw(
    input: &PreparedInput,
    aspect: f64,
    yaw: f32,
    seed_pitch: f32,
    hi_fov: f32,
    full_sweep: bool,
) -> (f32, f32) {
    // Branch-and-bound helper: skip multi-step FOV bisection unless `p` beats `best_f`.
    let try_pitch = |p: f32, best_f: f32, iters: usize| -> f32 {
        let lo = if best_f >= MIN_FOV {
            let probe = (best_f + 1e-3).min(hi_fov);
            if probe <= best_f
                || !is_covered_input(
                    input,
                    aspect,
                    RenderPose {
                        yaw,
                        pitch: p,
                        fov_degrees: probe,
                    },
                )
            {
                return 0.0;
            }
            probe
        } else if is_covered_input(
            input,
            aspect,
            RenderPose {
                yaw,
                pitch: p,
                fov_degrees: MIN_FOV,
            },
        ) {
            MIN_FOV
        } else {
            return 0.0;
        };
        if is_covered_input(
            input,
            aspect,
            RenderPose {
                yaw,
                pitch: p,
                fov_degrees: hi_fov,
            },
        ) {
            hi_fov
        } else {
            bisect_max_fov_bracketed(input, aspect, yaw, p, lo, hi_fov, iters)
        }
    };

    let mut best_p = seed_pitch.clamp(-1.48, 1.48);
    let mut best_f = bisect_max_fov(input, aspect, yaw, best_p, MIN_FOV, hi_fov, 10);
    let half_span = if full_sweep { 8_i32 } else { 3_i32 };
    for ip in -half_span..=half_span {
        if ip == 0 {
            continue;
        }
        let p = (seed_pitch + ip as f32 * 0.08).clamp(-1.45, 1.45);
        let f = try_pitch(p, best_f, 8);
        if f > best_f {
            best_f = f;
            best_p = p;
        }
    }
    if best_f < MIN_FOV {
        for ip in -6..=6 {
            let p = ip as f32 * 0.22;
            let f = try_pitch(p, best_f, 8);
            if f > best_f {
                best_f = f;
                best_p = p;
            }
        }
    }
    if best_f < MIN_FOV {
        return (best_p, 0.0);
    }
    let mut step = 0.04_f32;
    for _ in 0..5 {
        for dir in [-1.0_f32, 1.0] {
            let p = (best_p + dir * step).clamp(-1.48, 1.48);
            let f = try_pitch(p, best_f, 10);
            if f > best_f {
                best_f = f;
                best_p = p;
            }
        }
        step *= 0.5;
    }
    // `best_f` came from an 8-10 step bisection on `[MIN_FOV, hi_fov]` (within ~0.7 deg),
    // so bracket tightly around `[best_f, best_f + 1.0]` before falling back to `hi_fov`.
    let lo = best_f.max(MIN_FOV);
    let tight_hi = (lo + 1.0).min(hi_fov);
    let refined = if tight_hi <= lo {
        lo
    } else if !is_covered_input(
        input,
        aspect,
        RenderPose {
            yaw,
            pitch: best_p,
            fov_degrees: tight_hi,
        },
    ) {
        bisect_max_fov_bracketed(input, aspect, yaw, best_p, lo, tight_hi, 6)
    } else {
        bisect_max_fov(input, aspect, yaw, best_p, tight_hi, hi_fov, 10)
    };
    (best_p, refined)
}

fn slerp_unit(a: Vector3<f64>, b: Vector3<f64>, t: f64) -> Vector3<f64> {
    let dot = a.dot(&b).clamp(-1.0, 1.0);
    let omega = dot.acos();
    if omega < 1e-6 {
        return (a * (1.0 - t) + b * t).normalize();
    }
    let sin_o = omega.sin();
    if sin_o.abs() < 1e-6 {
        // Antipodal cameras: pick a deterministic orthogonal pole-avoiding axis.
        let ortho = if a.y.abs() < 0.9 {
            Vector3::new(0.0, 1.0, 0.0).cross(&a).normalize()
        } else {
            Vector3::new(1.0, 0.0, 0.0).cross(&a).normalize()
        };
        let ang = std::f64::consts::PI * t;
        return (a * ang.cos() + ortho * ang.sin()).normalize();
    }
    ((a * ((1.0 - t) * omega).sin() + b * (t * omega).sin()) / sin_o).normalize()
}

/// Prim's minimum spanning tree over unit camera-center rays on `S²`,
/// invariant to framing rotations, `> 180°` spans, 360° rings, and vertical stacks.
fn camera_mst_edges(rays: &[Vector3<f64>]) -> Vec<(usize, usize)> {
    let n = rays.len();
    if n < 2 {
        return Vec::new();
    }
    let mut in_tree = vec![false; n];
    in_tree[0] = true;
    let mut edges = Vec::with_capacity(n - 1);
    for _ in 1..n {
        let mut best: Option<(f64, usize, usize)> = None;
        for i in 0..n {
            if !in_tree[i] {
                continue;
            }
            for j in 0..n {
                if in_tree[j] {
                    continue;
                }
                let angle = rays[i].dot(&rays[j]).clamp(-1.0, 1.0).acos();
                if best.is_none_or(|(ba, _, _)| angle < ba) {
                    best = Some((angle, i, j));
                }
            }
        }
        if let Some((_, i, j)) = best {
            in_tree[j] = true;
            edges.push((i, j));
        }
    }
    edges
}

fn compute_cap_and_anchor(
    calibration: &Calibration,
    input: &PreparedInput,
    aspect: f64,
    lut: &InteriorCoverageLut,
) -> Result<(f32, [f32; 2], Vec<RenderPose>), String> {
    let vcam = calibration.virtual_camera();
    let count = calibration.projection.camera_count();
    let mut certified_seeds: Vec<RenderPose> = Vec::with_capacity(32);

    // Multi-camera rigs: enforce connected coverage across the S² minimum spanning tree
    // connecting all camera optical centers.
    if count >= 2 {
        let mut rays: Vec<Vector3<f64>> = Vec::with_capacity(count);
        for index in 0..count {
            let Some(ray) = input.uv_to_ray(index, [0.5, 0.5]) else {
                return Err("no connected coverage at the supported angular precision".into());
            };
            let norm = ray.norm();
            if !norm.is_finite() || norm <= 1e-9 {
                return Err("no connected coverage at the supported angular precision".into());
            }
            rays.push(ray / norm);
        }
        let edges = camera_mst_edges(&rays);
        // Spacing strictly smaller than the narrowest viewport angular width at MIN_FOV
        // so sub-degree disconnected gaps between cameras cannot be straddled.
        let min_step_rad =
            (0.85 * f64::from(MIN_FOV).to_radians() * aspect.min(1.0)).clamp(0.008, 0.04);
        let mut cap = MAX_FOV;
        let mut best_anchor = (0.0_f32, [0.0_f32; 2]);

        for (i, j) in edges {
            let arc = rays[i].dot(&rays[j]).clamp(-1.0, 1.0).acos();
            let yp_i = vcam.direction_to_yaw_pitch(&rays[i].cast::<f32>());
            let yp_j = vcam.direction_to_yaw_pitch(&rays[j].cast::<f32>());
            let predominantly_vertical =
                (yp_i.pitch - yp_j.pitch).abs() > wrap_angle(yp_i.yaw - yp_j.yaw).abs();
            // Optimize pitch/FOV on 17 spine keyframes, then verify dense intermediate steps
            // (<= min_step_rad) in O(1) per step so sub-degree gaps cannot hide.
            const KEYFRAMES: usize = 17;
            let mut spine = [(0.0_f32, 0.0_f32); KEYFRAMES];
            let mut prev_pitch: Option<f32> = None;
            for (k, slot) in spine.iter_mut().enumerate() {
                let t = k as f64 / (KEYFRAMES - 1) as f64;
                let ray = slerp_unit(rays[i], rays[j], t);
                let yp = vcam.direction_to_yaw_pitch(&ray.cast::<f32>());
                if !yp.yaw.is_finite() || !yp.pitch.is_finite() {
                    return Err("no connected coverage at the supported angular precision".into());
                }
                let (pitch, fov) = if predominantly_vertical {
                    // Do not sweep pitch along a vertical camera stack (that would jump back onto
                    // one camera instead of verifying the bridge between them).
                    let f = bisect_max_fov(input, aspect, yp.yaw, yp.pitch, MIN_FOV, MAX_FOV, 12);
                    (yp.pitch, f)
                } else {
                    let seed_p = prev_pitch.unwrap_or(yp.pitch);
                    let full_sweep = k == 0 || k + 1 == KEYFRAMES || k % 4 == 0;
                    best_pitch_at_yaw(input, aspect, yp.yaw, seed_p, MAX_FOV, full_sweep)
                };
                if fov < MIN_FOV {
                    return Err("no connected coverage at the supported angular precision".into());
                }
                *slot = (yp.yaw, pitch);
                prev_pitch = Some(pitch);
                certified_seeds.push(RenderPose {
                    yaw: yp.yaw,
                    pitch,
                    fov_degrees: (fov - CAP_MARGIN_DEG).max(MIN_FOV),
                });
                cap = cap.min(fov);
                if fov > best_anchor.0 {
                    best_anchor = (fov, [yp.yaw, pitch]);
                }
            }
            for seed in &certified_seeds {
                lut.stamp_certified_pose(*seed);
            }
            let total_dense = ((arc / min_step_rad).ceil() as usize).clamp(KEYFRAMES - 1, 128);
            let substeps = total_dense.div_ceil(KEYFRAMES - 1).max(2);
            for pair in spine.windows(2) {
                let dy = wrap_angle(pair[1].0 - pair[0].0);
                let dp = pair[1].1 - pair[0].1;
                for s in 1..substeps {
                    let u = s as f32 / substeps as f32;
                    let y = pair[0].0 + dy * u;
                    let p = pair[0].1 + dp * u;
                    let sub_pose = RenderPose {
                        yaw: y,
                        pitch: p,
                        fov_degrees: cap,
                    };
                    if lut.contains(sub_pose) || is_covered_input(input, aspect, sub_pose) {
                        continue;
                    }
                    let mut sub_f = bisect_max_fov(input, aspect, y, p, MIN_FOV, cap, 10);
                    if sub_f < MIN_FOV && !predominantly_vertical {
                        let (_, f) = best_pitch_at_yaw(input, aspect, y, p, cap, false);
                        sub_f = f;
                    }
                    if sub_f < MIN_FOV {
                        return Err(
                            "no connected coverage at the supported angular precision".into()
                        );
                    }
                    cap = cap.min(sub_f);
                }
            }
        }
        let final_cap = (cap - CAP_MARGIN_DEG).max(MIN_FOV);
        if !is_covered_input(
            input,
            aspect,
            RenderPose {
                yaw: best_anchor.1[0],
                pitch: best_anchor.1[1],
                fov_degrees: final_cap,
            },
        ) {
            return Err("no connected coverage at the supported angular precision".into());
        }
        certified_seeds.push(RenderPose {
            yaw: best_anchor.1[0],
            pitch: best_anchor.1[1],
            fov_degrees: final_cap,
        });
        return Ok((final_cap, best_anchor.1, certified_seeds));
    }

    // Mono surface (or single-camera rig): locate peak interior FOV.
    let mut seeds: Vec<[f32; 2]> = Vec::with_capacity(20);
    let mut v_samples = vec![0.25_f64, 0.5, 0.75];
    if let PreparedInput::Mono {
        raw: SphericalMap::Cylinder(c),
        ..
    } = input
    {
        // Tangent-coordinate cylinders can be strongly asymmetric in `v = tan(lat)`:
        // seed at the true angular midpoint `(atan(v_min) + atan(v_max)) / 2`.
        let lat_mid = 0.5 * (c.v_min.atan() + c.v_max.atan());
        let v_mid = lat_mid.tan();
        let span = c.v_max - c.v_min;
        if span > 1e-9 {
            let norm_v = ((c.v_max - v_mid) / span).clamp(0.05, 0.95);
            v_samples.push(norm_v);
        }
    }
    for &v in &v_samples {
        for i in [1, 3, 5, 7, 9] {
            if let Some(ray) = input.uv_to_ray(0, [i as f64 / 10.0, v]) {
                let yp = vcam.direction_to_yaw_pitch(&ray.cast::<f32>());
                if yp.yaw.is_finite() && yp.pitch.is_finite() {
                    seeds.push([yp.yaw, yp.pitch]);
                }
            }
        }
    }
    seeds.push([0.0, 0.0]);

    let mut best_f = 0.0_f32;
    let mut best_pos = [0.0_f32; 2];
    for [y, p] in seeds {
        let f = bisect_max_fov(input, aspect, y, p, MIN_FOV, MAX_FOV, 10);
        if f >= MIN_FOV {
            certified_seeds.push(RenderPose {
                yaw: y,
                pitch: p,
                fov_degrees: (f - CAP_MARGIN_DEG).max(MIN_FOV),
            });
        }
        if f > best_f {
            best_f = f;
            best_pos = [y, p];
        }
    }
    if best_f < MIN_FOV {
        for iy in -6..=6 {
            let y = iy as f32 * (std::f32::consts::PI / 6.5);
            for ip in -4..=4 {
                let p = ip as f32 * 0.3;
                let f = bisect_max_fov(input, aspect, y, p, MIN_FOV, MAX_FOV, 8);
                if f >= MIN_FOV {
                    certified_seeds.push(RenderPose {
                        yaw: y,
                        pitch: p,
                        fov_degrees: (f - CAP_MARGIN_DEG).max(MIN_FOV),
                    });
                }
                if f > best_f {
                    best_f = f;
                    best_pos = [y, p];
                }
            }
        }
    }
    if best_f < MIN_FOV {
        return Err("no connected coverage at the supported angular precision".into());
    }

    let mut step = 0.16_f32;
    for _ in 0..7 {
        for [dy, dp] in [[step, 0.0], [-step, 0.0], [0.0, step], [0.0, -step]] {
            let cand = [best_pos[0] + dy, (best_pos[1] + dp).clamp(-1.48, 1.48)];
            let f = bisect_max_fov(input, aspect, cand[0], cand[1], MIN_FOV, MAX_FOV, 12);
            if f > best_f {
                best_f = f;
                best_pos = cand;
            }
        }
        step *= 0.5;
    }
    let refined = bisect_max_fov(
        input,
        aspect,
        best_pos[0],
        best_pos[1],
        MIN_FOV,
        MAX_FOV,
        14,
    );
    let final_cap = (refined - CAP_MARGIN_DEG).max(MIN_FOV);
    if !is_covered_input(
        input,
        aspect,
        RenderPose {
            yaw: best_pos[0],
            pitch: best_pos[1],
            fov_degrees: final_cap,
        },
    ) {
        return Err("no connected coverage at the supported angular precision".into());
    }
    certified_seeds.push(RenderPose {
        yaw: best_pos[0],
        pitch: best_pos[1],
        fov_degrees: final_cap,
    });
    Ok((final_cap, best_pos, certified_seeds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Framing, Lens};
    use crate::projection::coverage::{exhaustive, stereo};
    use crate::projection::{CameraRig, RigCamera};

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

        // Start inside the tilted band and push pure-right past the side wall.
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
        // Once settled against the steeper right side wall, continued head-on pushes must
        // stay crisp without vertical drift.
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

        // Zoom out smoothly from the wall up to cap.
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
            let step = wrap_angle(next.yaw - prev.yaw).hypot(next.pitch - prev.pitch);
            assert!(step <= RATE * dt + 1e-5, "step={step} at frame {i}");
            assert_zero_black(&cal, &size, next);
            min_yaw = min_yaw.min(next.yaw);
            max_yaw = max_yaw.max(next.yaw);
            prev = next;
        }
        assert!(
            max_yaw > 0.65 && min_yaw < -0.65,
            "range=[{min_yaw}, {max_yaw}]"
        );
    }

    #[test]
    fn boundary_pan_inward_with_zoom_out_never_deadlocks() {
        let cal = stereo();
        let size = hd();
        let mut ctrl = Controller::new(&cal, &size).unwrap();
        let dt = 1.0 / 30.0_f32;
        // Start parked right against the far-right wall at fov=40°.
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
            crate::projection::Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let size = hd();
        let ctrl = Controller::new(&cal, &size).unwrap();

        // Seamless wrap across +pi.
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

        // Uncovered recovery at yaw=2.5 rad must stay at yaw=2.5 (not jump to anchor=0).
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

        // Huge finite yaw must never hang wrap_angle.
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
        // 3-camera >180° rig spanning [-110°, 0°, +110°] (220° total): must NOT flip to backside.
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

        // Asymmetric tangent-coordinate cylinder: lat in [0°, 78.7°] -> peak vertical FOV ~78°.
        let asym = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            crate::projection::Cylinder {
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

        // Vertically stacked disconnected cameras at same yaw must also be rejected.
        let mut v_disconnected = stereo();
        let vrig = v_disconnected.projection.camera_rig_mut().unwrap();
        vrig.cameras[0].rotation = [-1.2, 0.0, 0.0];
        vrig.cameras[1].rotation = [1.2, 0.0, 0.0];
        assert!(Controller::new(&v_disconnected, &hd()).is_err());

        let cyl = Calibration::new(
            vec![Lens::flat(3840, 2000)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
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
        let vp = hd(); // 1920x1080
        let dt = 1.0_f32 / 30.0;

        // 1. 270° partial cylinder: requesting -100° from +100° at 20° VFOV must route
        //    through 0° (covered arc) rather than stalling against the gap boundary at +117.6°.
        let partial = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            crate::projection::Cylinder::symmetric_deg(270.0, 90.0),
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
                "frame {frame} moved toward gap boundary: {} > {}",
                p.yaw.to_degrees(),
                start.yaw.to_degrees()
            );
            if prev_yaw > 0.0 && p.yaw <= 0.0 {
                crossed_zero = true;
            }
            prev_yaw = p.yaw;
        }
        assert!(crossed_zero, "270° cylinder must route through 0°");
        assert!(
            wrap_angle(prev_yaw - goal.yaw).abs() < 0.01,
            "270° cylinder stalled before reaching -100°: final yaw={:.3}°",
            prev_yaw.to_degrees()
        );

        // 2. Full 360° cylinder: requesting -100° from +100° must still take the shortest
        //    160° wrapped path through +180° (positive yaw progression).
        let full = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            crate::projection::Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let mut ctrl360 = Controller::new(&full, &vp).unwrap();
        let p0 = ctrl360.advance(&full, start, 0, dt).unwrap();
        let mut prev_yaw = p0.yaw;
        for frame in 1..=200 {
            let p = ctrl360.advance(&full, goal, frame, dt).unwrap();
            assert!(ctrl360.is_covered(p), "360° frame {frame} uncovered");
            assert!(
                p.yaw >= start.yaw - 1e-4,
                "360° cylinder moved away from shortest wrap path: {} < {}",
                p.yaw.to_degrees(),
                start.yaw.to_degrees()
            );
            prev_yaw = p.yaw;
        }
        assert!(
            prev_yaw > std::f32::consts::PI,
            "360° cylinder should have wrapped past +180°, final yaw={:.3}°",
            prev_yaw.to_degrees()
        );
        assert!(
            wrap_angle(prev_yaw - goal.yaw).abs() < 0.01,
            "360° cylinder did not reach -100°: final yaw={:.3}°",
            prev_yaw.to_degrees()
        );
    }

    #[test]
    fn narrow_1deg_gap_359_cylinder_routes_monotonically_without_stall_or_reversal() {
        let vp = hd(); // 1920x1080 (16:9)
        let dt = 1.0_f32 / 30.0;
        let cyl = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            crate::projection::Cylinder::symmetric_deg(359.0, 90.0),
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
            let mut reversal_log = Vec::new();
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
                    if prev_dir != 0 && dir != prev_dir {
                        reversal_log.push((frame, prev_yaw.to_degrees(), p.yaw.to_degrees()));
                    }
                    prev_dir = dir;
                }
                assert!(
                    p.yaw <= start.yaw + 1e-4,
                    "vfov={vfov}° frame {frame} moved into 1° gap: {:.3}° > {:.3}°",
                    p.yaw.to_degrees(),
                    start.yaw.to_degrees()
                );
                if prev_yaw > 0.0 && p.yaw <= 0.0 {
                    crossed_zero = true;
                }
                prev_yaw = p.yaw;
            }
            assert!(
                crossed_zero,
                "vfov={vfov}° 359° cylinder must route through 0° (final yaw={:.3}°)",
                prev_yaw.to_degrees()
            );
            assert!(
                reversal_log.is_empty(),
                "vfov={vfov}° 359° cylinder reversed routing direction {} times before reaching goal: {reversal_log:?}",
                reversal_log.len()
            );
            assert!(
                wrap_angle(prev_yaw - goal.yaw).abs() < 0.01,
                "vfov={vfov}° 359° cylinder stalled before -90°: final yaw={:.3}°",
                prev_yaw.to_degrees()
            );
        }
    }

    #[test]
    fn stationary_fast_path_matches_full_advance_across_all_transitions() {
        let cal = stereo();
        let vp = hd();
        let dt = 1.0_f32 / 30.0;

        let mut fast = Controller::new(&cal, &vp).unwrap();
        let mut full = Controller::new(&cal, &vp).unwrap();
        let mut frame = 0u64;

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
            match (fast.state, full.state) {
                (Some((fp, fv, fi)), Some((rp, rv, ri))) => {
                    assert_pose_bits(fp, rp, &format!("state pose at frame {idx}"));
                    assert_eq!(
                        [fv[0].to_bits(), fv[1].to_bits()],
                        [rv[0].to_bits(), rv[1].to_bits()],
                        "state vel bits at frame {idx}"
                    );
                    assert_eq!(fi, ri, "state index at frame {idx}");
                }
                (a, b) => assert_eq!(a, b, "state mismatch at frame {idx}"),
            }
            assert_eq!(
                fast.detour_yaw_sign, full.detour_yaw_sign,
                "detour sign mismatch at frame {idx}"
            );
            pf
        };

        // 1. Signed-zero (`-0.0`) normalization + stationary interior target + 2π-wrapped yaw.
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
        for _ in 0..10 {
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

        // 2. Pan away from stationary -> settle -> zoom in/out from stationary.
        let shifted = WorldPose {
            yaw: 0.25,
            pitch: 0.04,
            fov_degrees: 45.0,
        };
        for _ in 0..90 {
            assert_step(&mut fast, &mut full, &cal, shifted, frame);
            frame += 1;
        }
        let zoomed_out = WorldPose {
            fov_degrees: fast.cap(),
            ..shifted
        };
        for _ in 0..30 {
            assert_step(&mut fast, &mut full, &cal, zoomed_out, frame);
            frame += 1;
        }

        // 3. Out-of-bounds stationary request (boundary-clamped: settles to exact wall
        //    fixed point bit-for-bit, then short-circuits with zero certify calls).
        let boundary_req = WorldPose {
            yaw: 1.5,
            pitch: 0.5,
            fov_degrees: 45.0,
        };
        for _ in 0..120 {
            assert_step(&mut fast, &mut full, &cal, boundary_req, frame);
            frame += 1;
        }
        assert!(
            fast.fixed_point.is_some(),
            "boundary-clamped stationary target should latch exact fixed point"
        );
        for _ in 0..20 {
            let _ = crate::projection::coverage::take_certify_stats();
            let pf = fast.advance(&cal, boundary_req, frame, dt).unwrap();
            let fp_stats = crate::projection::coverage::take_certify_stats();
            assert_eq!(
                fp_stats.calls, 0,
                "latched fixed point must execute zero certify calls, got {fp_stats:?}"
            );
            let pr = full
                .advance_inner::<false>(&cal, boundary_req, frame, dt)
                .unwrap();
            assert_pose_bits(pf, pr, &format!("at latched frame {frame}"));
            frame += 1;
        }

        // Changing dt or requested pose exits the fixed point cleanly and stays bit-identical.
        let alt_dt = 1.0_f32 / 60.0;
        let pf = fast.advance(&cal, boundary_req, frame, alt_dt).unwrap();
        let pr = full
            .advance_inner::<false>(&cal, boundary_req, frame, alt_dt)
            .unwrap();
        assert_pose_bits(pf, pr, "after dt change from boundary fixed point");

        // Default WorldPose (fov=75° > cap, slightly off-center cy) latches cleanly too.
        let mut fast_def = Controller::new(&cal, &vp).unwrap();
        let mut full_def = Controller::new(&cal, &vp).unwrap();
        for idx in 0..10_u64 {
            assert_step(
                &mut fast_def,
                &mut full_def,
                &cal,
                WorldPose::default(),
                idx,
            );
        }
        assert!(fast_def.fixed_point.is_some());
        for idx in 10..25_u64 {
            let _ = crate::projection::coverage::take_certify_stats();
            let pf = fast_def
                .advance(&cal, WorldPose::default(), idx, dt)
                .unwrap();
            let def_stats = crate::projection::coverage::take_certify_stats();
            assert_eq!(
                def_stats.calls, 0,
                "default WorldPose fixed point must execute zero certify calls once settled, got {def_stats:?}"
            );
            let pr = full_def
                .advance_inner::<false>(&cal, WorldPose::default(), idx, dt)
                .unwrap();
            assert_pose_bits(pf, pr, &format!("default WorldPose at frame {idx}"));
        }
        let cloned = fast_def.clone_reset();
        assert!(cloned.fixed_point.is_none());
        fast_def.reset();
        assert!(fast_def.fixed_point.is_none());

        // 4. Deadband-edge yaw/pitch/FOV nudges exit stationary fast-path cleanly.
        let mut fast_edge = Controller::new(&cal, &vp).unwrap();
        let mut full_edge = Controller::new(&cal, &vp).unwrap();
        assert_step(&mut fast_edge, &mut full_edge, &cal, center, 0);
        assert_step(&mut fast_edge, &mut full_edge, &cal, center, 1);
        assert_step(
            &mut fast_edge,
            &mut full_edge,
            &cal,
            WorldPose {
                yaw: 2e-6,
                pitch: -2e-6,
                fov_degrees: 50.0,
            },
            2,
        );
        assert_step(
            &mut fast_edge,
            &mut full_edge,
            &cal,
            WorldPose {
                yaw: 2e-6,
                pitch: -2e-6,
                fov_degrees: 50.01,
            },
            3,
        );

        // 5. Calibration hot-swap rebuild resets state and re-certifies fresh.
        let mut tilted = cal.clone();
        tilted.framing.yaw = 0.15;
        let mut fast_new = Controller::new(&tilted, &vp).unwrap();
        let mut full_new = Controller::new(&tilted, &vp).unwrap();
        for idx in 0..6 {
            assert_step(&mut fast_new, &mut full_new, &tilted, center, idx);
        }

        // 6. Partial-panorama detour settling into stationary clears detour sign identically.
        let partial = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            crate::projection::Cylinder::symmetric_deg(270.0, 90.0),
            Framing::default(),
        );
        let mut fast_p = Controller::new(&partial, &vp).unwrap();
        let mut full_p = Controller::new(&partial, &vp).unwrap();
        assert_step(
            &mut fast_p,
            &mut full_p,
            &partial,
            WorldPose {
                yaw: 100.0_f32.to_radians(),
                pitch: 0.0,
                fov_degrees: 20.0,
            },
            0,
        );
        let opp = WorldPose {
            yaw: (-100.0_f32).to_radians(),
            pitch: 0.0,
            fov_degrees: 20.0,
        };
        for idx in 1..=260 {
            assert_step(&mut fast_p, &mut full_p, &partial, opp, idx);
        }

        // 7. Lazy LUT promotion invalidates a latched fixed point so `advance` never freezes
        // at a stale BudgetExhausted boundary.
        let narrow_lens = Lens::fisheye(
            3840,
            2160,
            1920.0 / (0.65 + 1e-6),
            1650.0,
            1920.0,
            1080.0,
            [0.0; 4],
        );
        let narrow_cal = Calibration::new(
            vec![narrow_lens.clone(), narrow_lens],
            CameraRig::dual_yaw(1.3, 0.0),
            Framing {
                yaw: 1.0_f64.to_radians(),
                ..Framing::default()
            },
        );
        narrow_cal.validate().unwrap();
        let mut fast_lut = Controller::new(&narrow_cal, &vp).unwrap();
        let mut full_lut = Controller::new(&narrow_cal, &vp).unwrap();
        let target_w = WorldPose {
            yaw: 0.003_124_139_5,
            pitch: 7.0_f32.to_radians(),
            fov_degrees: 46.0,
        };
        for idx in 0..4 {
            assert_step(&mut fast_lut, &mut full_lut, &narrow_cal, target_w, idx);
        }
        let promote_pose = RenderPose {
            yaw: 1.0_f32.to_radians(),
            pitch: 7.0_f32.to_radians(),
            fov_degrees: 46.0,
        };
        let _ = fast_lut.constrain(promote_pose, promote_pose).unwrap();
        let _ = full_lut.constrain(promote_pose, promote_pose).unwrap();
        for idx in 4..=32 {
            assert_step(&mut fast_lut, &mut full_lut, &narrow_cal, target_w, idx);
        }
        assert!(
            (fast_lut.current().unwrap().pitch - 7.0_f32.to_radians()).abs() < 1e-3,
            "latched fixed point must invalidate on LUT promotion and reach target pitch"
        );
    }

    #[test]
    fn boundary_drag_and_edge_zoom_stay_within_work_budget_and_zero_black() {
        let mut cal_flat = stereo();
        cal_flat.framing.tilt = 20.0_f64.to_radians();
        cal_flat.framing.roll = 2.0_f64.to_radians();

        let mut cal_kb4 = cal_flat.clone();
        for lens in &mut cal_kb4.lenses {
            lens.distortion = [-0.04, 0.008, -0.001, 0.0002];
        }

        let size = hd();
        let check_size = ViewportSize {
            width: 160,
            height: 90,
        };
        let assert_zero_black = |cal: &Calibration, label: &str, phase: &str, pose: RenderPose| {
            let maps = cal.surface_maps(&check_size, pose);
            assert_eq!(
                exhaustive(&maps, &check_size),
                0,
                "[{label}/{phase}] constrained pose {pose:?} produced black pixels"
            );
        };

        for (label, cal) in [
            ("tilted_flat_stereo", &cal_flat),
            ("tilted_kb4_stereo", &cal_kb4),
        ] {
            let _ = crate::projection::coverage::take_certify_stats();
            let ctrl = Controller::new(cal, &size).unwrap();
            let init_stats = crate::projection::coverage::take_certify_stats();
            assert!(
                init_stats.calls <= 3_500 && init_stats.dfs_boxes <= 300_000,
                "[{label}] init exceeded work budget: {init_stats:?}"
            );

            let start = ctrl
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

            // 1. Interior seam-straddling pan (50 steps)
            let _ = crate::projection::coverage::take_certify_stats();
            let mut p = start;
            for i in 0..50 {
                let yaw = ((i as f32 - 25.0) * 0.015).clamp(-0.35, 0.35);
                p = ctrl
                    .constrain(
                        p,
                        RenderPose {
                            yaw,
                            pitch: start.pitch,
                            fov_degrees: 35.0,
                        },
                    )
                    .unwrap();
            }
            let int_stats = crate::projection::coverage::take_certify_stats();
            assert!(
                int_stats.calls <= 150 && int_stats.dfs_boxes <= 2_500,
                "[{label}] interior pan exceeded work budget: {int_stats:?}"
            );
            assert_zero_black(cal, label, "interior", p);

            // 2. Side wall-slide (80 steps)
            let _ = crate::projection::coverage::take_certify_stats();
            let mut p = start;
            for i in 0..80 {
                p = ctrl
                    .constrain(
                        p,
                        RenderPose {
                            yaw: p.yaw + 0.025,
                            ..p
                        },
                    )
                    .unwrap();
                if i % 20 == 19 {
                    assert_zero_black(cal, label, "side_slide", p);
                }
            }
            let side_stats = crate::projection::coverage::take_certify_stats();
            assert!(
                side_stats.calls <= 2_500 && side_stats.dfs_boxes <= 40_000,
                "[{label}] side wall-slide exceeded work budget: {side_stats:?}"
            );

            // 3. Curved top-edge drag across seam (80 steps)
            let _ = crate::projection::coverage::take_certify_stats();
            let mut pt = start;
            for i in 0..80 {
                pt = ctrl
                    .constrain(
                        pt,
                        RenderPose {
                            yaw: pt.yaw + 0.01,
                            pitch: pt.pitch + 0.04,
                            ..pt
                        },
                    )
                    .unwrap();
                if i % 20 == 19 {
                    assert_zero_black(cal, label, "top_slide", pt);
                }
            }
            let top_stats = crate::projection::coverage::take_certify_stats();
            assert!(
                top_stats.calls <= 3_000 && top_stats.dfs_boxes <= 380_000,
                "[{label}] top-edge drag exceeded work budget: {top_stats:?}"
            );

            // 4. Edge zoom-out at side wall up to cap (40 steps)
            let cap = ctrl.cap();
            let side_start_fov = p.fov_degrees;
            let _ = crate::projection::coverage::take_certify_stats();
            for i in 0..40 {
                p = ctrl
                    .constrain(
                        p,
                        RenderPose {
                            fov_degrees: (p.fov_degrees + 1.0).min(cap),
                            ..p
                        },
                    )
                    .unwrap();
                if i % 10 == 9 {
                    assert_zero_black(cal, label, "side_zoom", p);
                }
            }
            let sz_stats = crate::projection::coverage::take_certify_stats();
            assert!(
                p.fov_degrees >= (side_start_fov + 10.0).min(cap - 0.5),
                "[{label}] side edge zoom-out stalled: start={side_start_fov}, end={}, cap={cap}",
                p.fov_degrees
            );
            assert!(
                sz_stats.calls <= 4_500 && sz_stats.dfs_boxes <= 800_000,
                "[{label}] side edge zoom-out exceeded work budget: {sz_stats:?}"
            );

            // 5. Edge zoom-out at top wall up to cap (40 steps)
            let top_start_fov = pt.fov_degrees;
            let _ = crate::projection::coverage::take_certify_stats();
            for i in 0..40 {
                pt = ctrl
                    .constrain(
                        pt,
                        RenderPose {
                            fov_degrees: (pt.fov_degrees + 1.0).min(cap),
                            ..pt
                        },
                    )
                    .unwrap();
                if i % 10 == 9 {
                    assert_zero_black(cal, label, "top_zoom", pt);
                }
            }
            let tz_stats = crate::projection::coverage::take_certify_stats();
            assert!(
                pt.fov_degrees >= (top_start_fov + 10.0).min(cap - 0.5),
                "[{label}] top edge zoom-out stalled: start={top_start_fov}, end={}, cap={cap}",
                pt.fov_degrees
            );
            assert!(
                tz_stats.calls <= 3_000 && tz_stats.dfs_boxes <= 450_000,
                "[{label}] top edge zoom-out exceeded work budget: {tz_stats:?}"
            );
        }

        // Extended work-budget check: negative-roll lower-pitch 80-step side drag.
        let mut cal_neg_roll = stereo();
        cal_neg_roll.framing.tilt = 20.0_f64.to_radians();
        cal_neg_roll.framing.roll = -4.0_f64.to_radians();
        let neg_ctrl = Controller::new(&cal_neg_roll, &size).unwrap();
        let mut p_neg = neg_ctrl
            .constrain(
                RenderPose {
                    yaw: 0.0,
                    pitch: -0.5,
                    fov_degrees: 35.0,
                },
                RenderPose {
                    yaw: 0.0,
                    pitch: -0.5,
                    fov_degrees: 35.0,
                },
            )
            .unwrap();
        let _ = crate::projection::coverage::take_certify_stats();
        for i in 0..80 {
            p_neg = neg_ctrl
                .constrain(
                    p_neg,
                    RenderPose {
                        yaw: p_neg.yaw + 0.025,
                        ..p_neg
                    },
                )
                .unwrap();
            if i % 20 == 19 {
                assert_zero_black(&cal_neg_roll, "neg_roll_flat_stereo", "side_slide", p_neg);
            }
        }
        let neg_stats = crate::projection::coverage::take_certify_stats();
        assert!(
            neg_stats.calls <= 2_500 && neg_stats.dfs_boxes <= 40_000,
            "[neg_roll_flat_stereo] side wall-slide exceeded work budget: {neg_stats:?}"
        );

        // Tight-corner diagonal-ridge zoom-out convergence regressions (tilted + rolled stereo),
        // covering both fine (+1°) and coarse (+5°) zoom requests through full convergence to cap.
        let mut cal_corner = stereo();
        cal_corner.framing.tilt = 20.0_f64.to_radians();
        cal_corner.framing.roll = 0.25;
        let corner_ctrl = Controller::new(&cal_corner, &check_size).unwrap();
        let corner_cap = corner_ctrl.cap();
        for (tag, start_fov, step_deg) in [
            ("fine_1deg", 45.905_746_f32, 1.0_f32),
            ("coarse_5deg", 44.0_f32, 5.0_f32),
        ] {
            let mut corner_pose = RenderPose {
                yaw: 0.981_305_36,
                pitch: 0.030_894_96,
                fov_degrees: start_fov,
            };
            assert!(corner_cap > start_fov + 1.0);
            let mut corner_steps = 0_usize;
            for step in 1..=250 {
                let next = corner_ctrl
                    .constrain(
                        corner_pose,
                        RenderPose {
                            fov_degrees: (corner_pose.fov_degrees + step_deg).min(corner_cap),
                            ..corner_pose
                        },
                    )
                    .unwrap();
                corner_steps = step;
                let unchanged = next == corner_pose;
                corner_pose = next;
                if unchanged || corner_pose.fov_degrees >= corner_cap - 0.05 {
                    break;
                }
            }
            assert!(
                corner_pose.fov_degrees >= corner_cap - 0.1,
                "tight-corner edge zoom ({tag}) stalled at {} after {corner_steps} steps (initial {start_fov}, cap {corner_cap}, pose {corner_pose:?})",
                corner_pose.fov_degrees
            );
            assert_zero_black(&cal_corner, "tilted_rolled_corner", tag, corner_pose);
        }
    }

    #[test]
    fn curved_boundary_drag_glides_smoothly_without_sticking_and_keeps_zero_black() {
        let mut cal = stereo();
        cal.framing.tilt = 20.0_f64.to_radians();
        cal.framing.roll = 4.0_f64.to_radians();
        for lens in &mut cal.lenses {
            lens.distortion = [-0.04, 0.008, -0.001, 0.0002];
        }
        let size = hd();
        let check_size = ViewportSize {
            width: 160,
            height: 90,
        };
        let ctrl = Controller::new(&cal, &size).unwrap();

        // Push up-right onto the curved top edge, then sweep horizontally along the curve.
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
            let maps = cal.surface_maps(&check_size, next);
            assert_eq!(
                exhaustive(&maps, &check_size),
                0,
                "curved top-edge slide produced black pixels at {next:?}"
            );
            if next.yaw - p.yaw > 0.005 {
                progressed_steps += 1;
            }
            p = next;
        }
        assert!(
            p.yaw - start_yaw > 0.8,
            "curved top-edge drag stalled: yaw moved only {:.3} rad ({start_yaw:.3} -> {:.3})",
            p.yaw - start_yaw,
            p.yaw
        );
        assert!(
            progressed_steps >= 30,
            "curved top-edge drag felt sticky: only {progressed_steps}/45 steps advanced smoothly"
        );

        // Small diagonal drag at a tight FOV wall must never move backward against the drag.
        let cyl = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            crate::projection::Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let cyl_ctrl = Controller::new(&cyl, &size).unwrap();
        let top = cyl_ctrl
            .constrain(
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_degrees: 2.0,
                },
                RenderPose {
                    yaw: 0.0,
                    pitch: 1.2,
                    fov_degrees: 2.0,
                },
            )
            .unwrap();
        let req = RenderPose {
            yaw: top.yaw + 0.0004,
            pitch: top.pitch + 0.0004,
            fov_degrees: 2.0,
        };
        let slid = cyl_ctrl.constrain(top, req).unwrap();
        let dot = (slid.yaw - top.yaw) * 0.0004 + (slid.pitch - top.pitch) * 0.0004;
        assert!(
            dot >= -1e-9,
            "small diagonal wall drag moved backward: top={top:?} slid={slid:?} dot={dot}"
        );
        assert_zero_black(&cyl, &check_size, slid);

        // Tight 1° FOV drag near a cylinder edge must advance smoothly for both
        // +0.0019 and +0.0021 rad requests (no wall-contact dead zone).
        let cyl180 = Calibration::new(
            vec![Lens::flat(3840, 1920)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        let vp21 = ViewportSize {
            width: 2160,
            height: 1080,
        };
        let cyl180_ctrl = Controller::new(&cyl180, &vp21).unwrap();
        let base = RenderPose {
            yaw: 1.552_444_5,
            pitch: 0.0,
            fov_degrees: 1.0,
        };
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
            "1 deg FOV wall-contact discontinuity: +0.0019->{} +0.0021->{}",
            s_small.yaw,
            s_large.yaw
        );
        assert_zero_black(
            &cyl180,
            &ViewportSize {
                width: 160,
                height: 80,
            },
            s_large,
        );

        // Adjacent 1-pixel drags through the wall-slide attenuation ramp must vary smoothly
        // without quantization jumps across multiple horizontal drag magnitudes.
        let cyl360_ctrl = Controller::new(&cyl, &vp21).unwrap();
        let top_start = RenderPose {
            yaw: 0.0,
            pitch: 0.521_598_8,
            fov_degrees: 30.0,
        };
        for (dx, dy_range) in [
            (-79.0_f32, 144..=151),
            (-78.0, 120..=126),
            (-74.0, 118..=125),
        ] {
            let mut prev_yaw: Option<f32> = None;
            for dy in dy_range {
                let mut ctrl = crate::pose_control::PoseControl::default();
                ctrl.set_pose(top_start);
                ctrl.apply_drag(dx, dy as f32, 1080.0);
                let res = cyl360_ctrl
                    .constrain(top_start, ctrl.target_pose())
                    .unwrap();
                assert_zero_black(
                    &cyl,
                    &ViewportSize {
                        width: 160,
                        height: 80,
                    },
                    res,
                );
                if let Some(prev) = prev_yaw {
                    assert!(
                        res.yaw <= prev + 1.5e-3,
                        "wall-slide yaw jumped non-monotonically at dx={dx} dy={dy}: prev={prev} cur={}",
                        res.yaw
                    );
                    assert!(
                        (prev - res.yaw).abs() < 0.006,
                        "1-pixel wall-slide discontinuity at dx={dx} dy={dy}: prev={prev} cur={}",
                        res.yaw
                    );
                }
                prev_yaw = Some(res.yaw);
            }
        }

        // Near-wall starts where `near` flips from covered to uncovered must also vary
        // smoothly across 1-pixel drag steps without jumping when refining `[base, near]`.
        let near_wall_start = RenderPose {
            yaw: 0.0,
            pitch: 0.522_7,
            fov_degrees: 30.0,
        };
        for dx in [-79.0_f32, -78.0, -74.0] {
            let mut prev_yaw: Option<f32> = None;
            for dy in 173..=178 {
                let mut ctrl = crate::pose_control::PoseControl::default();
                ctrl.set_pose(near_wall_start);
                ctrl.apply_drag(dx, dy as f32, 1080.0);
                let res = cyl360_ctrl
                    .constrain(near_wall_start, ctrl.target_pose())
                    .unwrap();
                assert_zero_black(
                    &cyl,
                    &ViewportSize {
                        width: 160,
                        height: 80,
                    },
                    res,
                );
                if let Some(prev) = prev_yaw {
                    assert!(
                        res.yaw <= prev + 1.5e-3,
                        "near-wall yaw jumped non-monotonically at dx={dx} dy={dy}: prev={prev} cur={}",
                        res.yaw
                    );
                    assert!(
                        (prev - res.yaw).abs() < 0.005,
                        "near-wall 1-pixel discontinuity at dx={dx} dy={dy}: prev={prev} cur={}",
                        res.yaw
                    );
                }
                prev_yaw = Some(res.yaw);
            }
        }

        // Full-gain plateau drags must also vary smoothly across 1-pixel steps without
        // multi-pixel tangent quantization jumps (even on large drags like dx = -300).
        for (dx, dy_a, dy_b, max_jump_rad) in [
            (-78.0_f32, 66_i32, 67_i32, 0.0025_f32),
            (-300.0, 255, 256, 0.0035),
        ] {
            let mut ctrl_a = crate::pose_control::PoseControl::default();
            ctrl_a.set_pose(near_wall_start);
            ctrl_a.apply_drag(dx, dy_a as f32, 1080.0);
            let res_a = cyl360_ctrl
                .constrain(near_wall_start, ctrl_a.target_pose())
                .unwrap();

            let mut ctrl_b = crate::pose_control::PoseControl::default();
            ctrl_b.set_pose(near_wall_start);
            ctrl_b.apply_drag(dx, dy_b as f32, 1080.0);
            let res_b = cyl360_ctrl
                .constrain(near_wall_start, ctrl_b.target_pose())
                .unwrap();

            assert_zero_black(
                &cyl,
                &ViewportSize {
                    width: 160,
                    height: 80,
                },
                res_a,
            );
            assert_zero_black(
                &cyl,
                &ViewportSize {
                    width: 160,
                    height: 80,
                },
                res_b,
            );
            let disp_jump = (res_b.yaw - res_a.yaw).hypot(res_b.pitch - res_a.pitch);
            assert!(
                disp_jump <= max_jump_rad,
                "full-gain plateau 1-pixel tangent jump at dx={dx} dy={dy_a}->{dy_b}: a={res_a:?} b={res_b:?} jump={disp_jump:.5}"
            );
        }

        // Large steep diagonal drags must recover slightly grazed wall endpoints inward
        // instead of dropping into severe travel-shortening discontinuities.
        for (start_pose, dx, dy_range, max_jump_rad) in [
            (near_wall_start, -450.0_f32, 555_i32..=558, 0.008_f32),
            (
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.260_899_4,
                    fov_degrees: 60.0,
                },
                -180.0_f32,
                268_i32..=271,
                0.010_f32,
            ),
            (
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.260_899_4,
                    fov_degrees: 60.0,
                },
                -700.0_f32,
                758_i32..=760,
                0.015_f32,
            ),
            // Large drags on the attenuation ramp and full-gain plateau must refine contact
            // and tangent precision tightly enough to avoid 1-pixel gain/projection jumps.
            (
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.259_599_4,
                    fov_degrees: 60.0,
                },
                -480.0_f32,
                848_i32..=851,
                0.008_f32,
            ),
            (
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.521_400_03,
                    fov_degrees: 30.0,
                },
                -460.0_f32,
                847_i32..=850,
                0.006_f32,
            ),
            (
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.260_899_4,
                    fov_degrees: 60.0,
                },
                -748.0_f32,
                744_i32..=747,
                0.006_f32,
            ),
            (
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.522_7,
                    fov_degrees: 30.0,
                },
                -450.0_f32,
                801_i32..=804,
                0.006_f32,
            ),
            // Attenuation must reach zero continuously at the exact slide-cone cutoff
            // (no step drop at cos = 0.43).
            (
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.260_899_4,
                    fov_degrees: 60.0,
                },
                -510.0_f32,
                1069_i32..=1072,
                0.002_f32,
            ),
        ] {
            let mut prev_yaw: Option<f32> = None;
            for dy in dy_range {
                let mut ctrl = crate::pose_control::PoseControl::default();
                ctrl.set_pose(start_pose);
                ctrl.apply_drag(dx, dy as f32, 1080.0);
                let res = cyl360_ctrl
                    .constrain(start_pose, ctrl.target_pose())
                    .unwrap();
                assert_zero_black(
                    &cyl,
                    &ViewportSize {
                        width: 160,
                        height: 80,
                    },
                    res,
                );
                if let Some(prev) = prev_yaw {
                    assert!(
                        (res.yaw - prev).abs() <= max_jump_rad,
                        "large diagonal wall-slide discontinuity at fov={} dx={dx} dy={dy}: prev={prev:.5} cur={:.5}",
                        start_pose.fov_degrees,
                        res.yaw
                    );
                }
                prev_yaw = Some(res.yaw);
            }
        }

        // Coalesced wall pan + zoom-out must preserve tangential travel comparable to
        // resolving pan and zoom-out sequentially.
        let near_top = RenderPose {
            yaw: 0.0,
            pitch: 0.523_58,
            fov_degrees: 30.0,
        };
        let mut seq_ctrl = crate::pose_control::PoseControl::default();
        seq_ctrl.set_pose(near_top);
        seq_ctrl.apply_drag(-78.0, 1.0, 1080.0);
        let after_pan = cyl360_ctrl
            .constrain(near_top, seq_ctrl.target_pose())
            .unwrap();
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
        coal_ctrl.set_pose(near_top);
        coal_ctrl.apply_drag(-78.0, 1.0, 1080.0);
        coal_ctrl.apply_wheel(-1.0);
        let coal_final = cyl360_ctrl
            .constrain(near_top, coal_ctrl.target_pose())
            .unwrap();
        assert!(
            (coal_final.fov_degrees - 33.0).abs() < 1e-3,
            "coalesced pan+zoom-out lost FOV: {coal_final:?}"
        );
        assert!(
            (coal_final.yaw - seq_final.yaw).abs() < 5e-3,
            "coalesced pan+zoom-out lost tangential travel: coalesced={coal_final:?} sequential={seq_final:?}"
        );
        assert_zero_black(
            &cyl,
            &ViewportSize {
                width: 160,
                height: 80,
            },
            coal_final,
        );

        // Stereo KB4 wall-slide must not suffer single-pixel dropouts when tangent probes
        // or fallback bisection midpoints hit `BudgetExhausted` near multi-camera seams.
        let stereo_wall_start = RenderPose {
            yaw: 0.588_670_7,
            pitch: -0.216_918_33,
            fov_degrees: 55.0,
        };
        for dx in [-60.0_f32, -50.0, -40.0] {
            let mut prev_yaw: Option<f32> = None;
            for dy in 96_i32..=102 {
                let mut pose_ctrl = crate::pose_control::PoseControl::default();
                pose_ctrl.set_pose(stereo_wall_start);
                pose_ctrl.apply_drag(dx, dy as f32, 1080.0);
                let res = ctrl
                    .constrain(stereo_wall_start, pose_ctrl.target_pose())
                    .unwrap();
                assert_zero_black(&cal, &check_size, res);
                if dx == -50.0 {
                    assert!(
                        res.yaw > stereo_wall_start.yaw + 0.03,
                        "tilted_kb4_stereo wall-slide stalled at dx={dx} dy={dy}: {res:?}"
                    );
                }
                if let Some(prev) = prev_yaw {
                    assert!(
                        (res.yaw - prev).abs() < 0.012,
                        "tilted_kb4_stereo 1-pixel wall-slide dropout at dx={dx} dy={dy}: prev={prev:.5} cur={:.5}",
                        res.yaw
                    );
                }
                prev_yaw = Some(res.yaw);
            }
        }

        // `refine_side` and fallback `bisect_uncovered_end` must handle `BudgetExhausted`
        // midpoints without collapsing covered brackets onto a 2-4 deg 1-pixel dropout.
        for (start_pose, dx, dy_range, max_jump_rad) in [
            (
                RenderPose {
                    yaw: 0.0,
                    pitch: -0.261_867_14,
                    fov_degrees: 55.0,
                },
                80.0_f32,
                143_i32..=146,
                0.010_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.865_99,
                },
                -80.0_f32,
                173_i32..=176,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.865_99,
                },
                -120.0_f32,
                59_i32..=63,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.865_99,
                },
                -80.0_f32,
                194_i32..=199,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.865_99,
                },
                -100.0_f32,
                135_i32..=137,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.865_99,
                },
                -170.0_f32,
                295_i32..=297,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.865_99,
                },
                -90.0_f32,
                270_i32..=272,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.865_99,
                },
                -90.0_f32,
                305_i32..=308,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.865_99,
                },
                -200.0_f32,
                312_i32..=314,
                0.015_f32,
            ),
            // Initial contact bisection across 58/59/59.5 deg stereo FOVs must escalate
            // `BudgetExhausted` contact midpoints instead of collapsing the contact bracket.
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 58.0,
                },
                -200.0_f32,
                209_i32..=212,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.0,
                },
                -80.0_f32,
                169_i32..=172,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.5,
                },
                -100.0_f32,
                329_i32..=332,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.0,
                },
                -180.0_f32,
                46_i32..=49,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.5,
                },
                -180.0_f32,
                40_i32..=43,
                0.015_f32,
            ),
            // Tri-state `near`/`tiny`, covered-side `refine_side` escalation, and extended
            // inward ladder regressions across 58/59.5/59.75 deg stereo FOVs.
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.75,
                },
                -60.0_f32,
                294_i32..=297,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 58.0,
                },
                -220.0_f32,
                83_i32..=87,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.5,
                },
                -180.0_f32,
                4_i32..=8,
                0.015_f32,
            ),
            // Inconclusive cone-edge + interior probes must escalate once on large drags
            // instead of dropping a valid stereo wall-slide into a 1-pixel dropout.
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.5,
                },
                -100.0_f32,
                -44_i32..=-40,
                0.015_f32,
            ),
            (
                RenderPose {
                    yaw: 0.587_002,
                    pitch: -0.259_724_62,
                    fov_degrees: 59.5,
                },
                -120.0_f32,
                -44_i32..=-40,
                0.015_f32,
            ),
        ] {
            let mut prev_yaw: Option<f32> = None;
            for dy in dy_range {
                let mut pose_ctrl = crate::pose_control::PoseControl::default();
                pose_ctrl.set_pose(start_pose);
                pose_ctrl.apply_drag(dx, dy as f32, 1080.0);
                let res = ctrl.constrain(start_pose, pose_ctrl.target_pose()).unwrap();
                assert_zero_black(&cal, &check_size, res);
                if let Some(prev) = prev_yaw {
                    assert!(
                        (res.yaw - prev).abs() <= max_jump_rad,
                        "tilted_kb4_stereo BudgetExhausted 1-pixel jump at dx={dx} dy={dy}: prev={prev:.5} cur={:.5}",
                        res.yaw
                    );
                }
                prev_yaw = Some(res.yaw);
            }
        }
    }

    #[test]
    fn boundary_riding_sweep_stays_within_work_budget_and_zero_black() {
        let mut cal = stereo();
        cal.framing.tilt = 18.0_f64.to_radians();
        cal.framing.roll = 2.0_f64.to_radians();
        for l in &mut cal.lenses {
            l.width = 3840;
            l.height = 2160;
            l.fx = 1800.0;
            l.fy = 1800.0;
            l.cx = 1920.0;
            l.cy = 1080.0;
            l.distortion = [-0.04, 0.008, -0.001, 0.0002];
        }
        let vp = ViewportSize {
            width: 1920,
            height: 1080,
        };
        let check_size = ViewportSize {
            width: 96,
            height: 54,
        };

        let _ = crate::projection::coverage::take_certify_stats();
        let mut ctrl = Controller::new(&cal, &vp).unwrap();
        let init_stats = crate::projection::coverage::take_certify_stats();
        assert!(
            init_stats.dfs_boxes < 40_000,
            "Controller::new DFS budget regressed: {init_stats:?}"
        );

        let dt = 1.0_f32 / 30.0;
        let frames = 180_u64;
        let mut total_dfs = 0_usize;
        let mut total_exhaust = 0_usize;
        for f in 0..frames {
            let t = f as f32 / 30.0;
            let req = WorldPose {
                yaw: (t * std::f32::consts::TAU / 6.0).sin() * 0.8,
                pitch: 0.0,
                fov_degrees: 48.0,
            };
            let _ = crate::projection::coverage::take_certify_stats();
            let pose = ctrl.advance(&cal, req, f, dt).unwrap();
            let st = crate::projection::coverage::take_certify_stats();
            if f > 0 {
                total_dfs += st.dfs_boxes;
                total_exhaust += st.budget_exhausted;
            }
            assert!(
                is_covered_input(&ctrl.input, ctrl.aspect, pose),
                "frame {f} produced uncertified pose {pose:?}"
            );
            if f % 15 == 0 {
                assert_zero_black(&cal, &check_size, pose);
            }
        }
        let avg_dfs = total_dfs as f64 / (frames - 1) as f64;
        assert!(
            avg_dfs < 500.0,
            "boundary-riding sweep avg DFS boxes/frame regressed: {avg_dfs:.1}"
        );
        assert_eq!(
            total_exhaust, 0,
            "boundary-riding sweep should avoid budget exhaustion"
        );

        // Curved-boundary braking regression: 360° × 90° cylinder at 20° tilt, 10° VFOV must
        // reject a velocity whose intermediate braking step exceeds the upper latitude edge.
        let cyl_cal = Calibration::new(
            vec![Lens::flat(1920, 1080)],
            crate::projection::Cylinder::symmetric_deg(360.0, 90.0),
            Framing {
                yaw: 0.0,
                tilt: 20.0_f64.to_radians(),
                roll: 0.0,
            },
        );
        let mut cyl_ctrl = Controller::new(&cyl_cal, &vp).unwrap();
        let prev = RenderPose {
            yaw: -0.066_666_67,
            pitch: 0.3492,
            fov_degrees: 10.0,
        };
        assert!(
            !cyl_ctrl.braking_safe(prev, [0.5, 0.0], 10.0, 1.0 / 30.0),
            "braking_safe must catch curved-boundary violation between endpoint samples"
        );
    }

    #[test]
    fn noisy_boundary_and_corner_tracking_stay_within_budget_and_zero_black() {
        let mut cal = stereo();
        cal.framing.tilt = 12.0_f64.to_radians();
        cal.framing.roll = 1.5_f64.to_radians();
        for l in &mut cal.lenses {
            l.width = 3840;
            l.height = 2160;
            l.fx = 2350.0;
            l.fy = 2350.0;
            l.cx = 1920.0;
            l.cy = 1080.0;
            l.distortion = [-0.04, 0.008, -0.001, 0.0002];
        }
        let vp = ViewportSize {
            width: 1920,
            height: 1080,
        };
        let check_size = ViewportSize {
            width: 96,
            height: 54,
        };
        let mut ctrl = Controller::new(&cal, &vp).unwrap();
        let dt = 1.0_f32 / 30.0;
        let mut rng = 0xDEAD_BEEF_CAFE_BABE_u64;
        let mut warm_dfs = 0_usize;
        let mut warm_frames = 0_usize;
        for f in 0..900_u64 {
            let mut next = || -> f32 {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                let v = rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
                ((v >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
            };
            let t = f as f32 / 30.0;
            let req = WorldPose {
                yaw: (t * std::f32::consts::TAU / 8.0).sin() * 62.0_f32.to_radians()
                    + next() * 0.06,
                pitch: (10.0 + (t * 1.3).cos() * 15.0).to_radians() + next() * 0.03,
                fov_degrees: 49.0 + (t * 2.1).sin() * 8.0 + next() * 1.5,
            };
            let _ = crate::projection::coverage::take_certify_stats();
            let pose = ctrl.advance(&cal, req, f, dt).unwrap();
            let st = crate::projection::coverage::take_certify_stats();
            if f >= 300 {
                warm_dfs += st.dfs_boxes;
                warm_frames += 1;
            }
            assert!(
                is_covered_input(&ctrl.input, ctrl.aspect, pose),
                "frame {f} produced uncertified pose {pose:?}"
            );
            if f % 20 == 0 {
                assert_zero_black(&cal, &check_size, pose);
            }
        }
        let avg_warm_dfs = warm_dfs as f64 / warm_frames as f64;
        assert!(
            avg_warm_dfs < 200.0,
            "noisy corner tracking warm avg DFS boxes/frame regressed: {avg_warm_dfs:.1}"
        );
    }

    #[test]
    fn witness_margin_and_fast_budget_never_block_inward_recovery_or_high_dfs_motion() {
        // 1a. 120° × 90° cylinder, square viewport, 60° FOV, 30 fps: 29.99° -> 30.01° -> 29° must
        //     not stall against the fast witness margin.
        let sq = ViewportSize {
            width: 512,
            height: 512,
        };
        let cyl120 = Calibration::new(
            vec![Lens::flat(1024, 1024)],
            crate::projection::Cylinder::symmetric_deg(120.0, 90.0),
            Framing::default(),
        );
        let mut c1 = Controller::new(&cyl120, &sq).unwrap();
        let dt30 = 1.0_f32 / 30.0;
        let _ = c1
            .advance(
                &cyl120,
                WorldPose {
                    yaw: 29.99_f32.to_radians(),
                    pitch: 0.0,
                    fov_degrees: 60.0,
                },
                0,
                dt30,
            )
            .unwrap();
        let _ = c1
            .advance(
                &cyl120,
                WorldPose {
                    yaw: 30.01_f32.to_radians(),
                    pitch: 0.0,
                    fov_degrees: 60.0,
                },
                1,
                dt30,
            )
            .unwrap();
        let mut p1 = RenderPose::default();
        for i in 2..=30_u64 {
            p1 = c1
                .advance(
                    &cyl120,
                    WorldPose {
                        yaw: 29.0_f32.to_radians(),
                        pitch: 0.0,
                        fov_degrees: 60.0,
                    },
                    i,
                    dt30,
                )
                .unwrap();
        }
        assert!(
            (p1.yaw.to_degrees() - 29.0).abs() < 0.05,
            "120° cylinder inward recovery stalled at yaw={}°",
            p1.yaw.to_degrees()
        );

        // 1b. 359° cylinder, 16:9, 1° FOV, 120 fps: 178.61066° -> 178.61166° -> 178.51°.
        let cyl359 = Calibration::new(
            vec![Lens::flat(1920, 1080)],
            crate::projection::Cylinder::symmetric_deg(359.0, 90.0),
            Framing::default(),
        );
        let mut c2 = Controller::new(&cyl359, &hd()).unwrap();
        let dt120 = 1.0_f32 / 120.0;
        let _ = c2
            .advance(
                &cyl359,
                WorldPose {
                    yaw: 178.610_66_f32.to_radians(),
                    pitch: 0.0,
                    fov_degrees: 1.0,
                },
                0,
                dt120,
            )
            .unwrap();
        let _ = c2
            .advance(
                &cyl359,
                WorldPose {
                    yaw: 178.611_66_f32.to_radians(),
                    pitch: 0.0,
                    fov_degrees: 1.0,
                },
                1,
                dt120,
            )
            .unwrap();
        let mut p2 = RenderPose::default();
        for i in 2..=60_u64 {
            p2 = c2
                .advance(
                    &cyl359,
                    WorldPose {
                        yaw: 178.51_f32.to_radians(),
                        pitch: 0.0,
                        fov_degrees: 1.0,
                    },
                    i,
                    dt120,
                )
                .unwrap();
        }
        assert!(
            (p2.yaw.to_degrees() - 178.51).abs() < 0.02,
            "359° 1° FOV inward recovery stalled at yaw={}°",
            p2.yaw.to_degrees()
        );

        // 2. 360° × 90° cylinder, square viewport, 89° FOV (needs >64 DFS boxes): 45° -> 46° must
        //    escalate to exact budget instead of freezing.
        let cyl360 = Calibration::new(
            vec![Lens::flat(1024, 1024)],
            crate::projection::Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let mut c3 = Controller::new(&cyl360, &sq).unwrap();
        let _ = c3
            .advance(
                &cyl360,
                WorldPose {
                    yaw: 45.0_f32.to_radians(),
                    pitch: 0.0,
                    fov_degrees: 89.0,
                },
                0,
                dt30,
            )
            .unwrap();
        let mut p3 = RenderPose::default();
        for i in 1..=30_u64 {
            p3 = c3
                .advance(
                    &cyl360,
                    WorldPose {
                        yaw: 46.0_f32.to_radians(),
                        pitch: 0.0,
                        fov_degrees: 89.0,
                    },
                    i,
                    dt30,
                )
                .unwrap();
        }
        assert!(
            (p3.yaw.to_degrees() - 46.0).abs() < 0.05,
            "89° FOV high-DFS cylinder froze at yaw={}°",
            p3.yaw.to_degrees()
        );

        // 1c. Cached cone at v_brake == 0 must not trap stationary inward recovery under the fast
        //     witness margin: (29.99, 60.01) -> (29.99, 60) -> (30.01, 59.999) -> (29, 59.999).
        let mut c4 = Controller::new(&cyl120, &sq).unwrap();
        for (i, (yaw_deg, fov)) in [(29.99_f32, 60.01_f32), (29.99, 60.0), (30.01, 59.999)]
            .into_iter()
            .enumerate()
        {
            let _ = c4
                .advance(
                    &cyl120,
                    WorldPose {
                        yaw: yaw_deg.to_radians(),
                        pitch: 0.0,
                        fov_degrees: fov,
                    },
                    i as u64,
                    dt30,
                )
                .unwrap();
        }
        let mut p4 = RenderPose::default();
        for i in 3..=35_u64 {
            p4 = c4
                .advance(
                    &cyl120,
                    WorldPose {
                        yaw: 29.0_f32.to_radians(),
                        pitch: 0.0,
                        fov_degrees: 59.999,
                    },
                    i,
                    dt30,
                )
                .unwrap();
        }
        assert!(
            (p4.yaw.to_degrees() - 29.0).abs() < 0.05,
            "cached-cone stationary inward recovery stalled at yaw={}°",
            p4.yaw.to_degrees()
        );

        // Same case offset by +200*TAU so f32 ULP rounds small bisected steps to zero.
        let base_wrap = 200.0 * std::f64::consts::TAU;
        let mut c4w = Controller::new(&cyl120, &sq).unwrap();
        for (i, (yaw_deg, fov)) in [(29.99_f64, 60.01_f32), (29.99, 60.0), (30.01, 59.999)]
            .into_iter()
            .enumerate()
        {
            let _ = c4w
                .advance(
                    &cyl120,
                    WorldPose {
                        yaw: (base_wrap + yaw_deg.to_radians()) as f32,
                        pitch: 0.0,
                        fov_degrees: fov,
                    },
                    i as u64,
                    dt30,
                )
                .unwrap();
        }
        let target_wrap = (base_wrap + 29.0_f64.to_radians()) as f32;
        let mut p4w = RenderPose::default();
        for i in 3..=35_u64 {
            p4w = c4w
                .advance(
                    &cyl120,
                    WorldPose {
                        yaw: target_wrap,
                        pitch: 0.0,
                        fov_degrees: 59.999,
                    },
                    i,
                    dt30,
                )
                .unwrap();
        }
        assert!(
            (p4w.yaw - target_wrap).abs() < 0.002,
            "large-yaw f32-ULP stationary inward recovery stalled at yaw={} (target={target_wrap})",
            p4w.yaw
        );

        // 1d. Stationary zoom-out near rim must not stall below exact limit:
        //     fixed yaw 29.51°, FOV 60 -> 61 -> 60.95 (hold).
        let mut c5 = Controller::new(&cyl120, &sq).unwrap();
        for (i, fov) in [60.0_f32, 61.0].into_iter().enumerate() {
            let _ = c5
                .advance(
                    &cyl120,
                    WorldPose {
                        yaw: 29.51_f32.to_radians(),
                        pitch: 0.0,
                        fov_degrees: fov,
                    },
                    i as u64,
                    dt30,
                )
                .unwrap();
        }
        let mut p5 = RenderPose::default();
        for i in 2..=30_u64 {
            p5 = c5
                .advance(
                    &cyl120,
                    WorldPose {
                        yaw: 29.51_f32.to_radians(),
                        pitch: 0.0,
                        fov_degrees: 60.95,
                    },
                    i,
                    dt30,
                )
                .unwrap();
        }
        assert!(
            (p5.fov_degrees - 60.95).abs() < 0.02,
            "stationary zoom-out stalled at fov={}° (expected ~60.95°)",
            p5.fov_degrees
        );
    }
}
