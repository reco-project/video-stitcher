//! Direct render-space viewport pose control shared by interactive consumers.
//!
//! [`PoseControl`] accumulates pointer, wheel, and keyboard input into a pending
//! target pose, reprojects both accepted and pending poses across calibration
//! framing edits, optionally applies frame-rate-independent exponential smoothing,
//! and caches coverage constraint results against [`Session::coverage_revision`].

use crate::calibration::Calibration;
use crate::geometry::RenderPose;
use crate::session::{Session, SessionError};

/// Snap thresholds for exponential smoothing so motion settles in finite time.
const SMOOTH_ANGLE_SNAP_RAD: f32 = 1e-4;
const SMOOTH_FOV_SNAP_DEG: f32 = 1e-2;

/// Viewport control command (pan deltas in radians, FOV values in vertical degrees).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ControlIntent {
    /// Adjust yaw by a signed angle in radians.
    DeltaYawRad(f32),
    /// Adjust pitch by a signed angle in radians.
    DeltaPitchRad(f32),
    /// Set vertical FOV in degrees, bounded by zoom limits.
    SetFovDeg(f32),
    /// Adjust vertical FOV by a signed angle in degrees.
    DeltaFovDeg(f32),
    /// Narrow FOV by the configured keyboard zoom step.
    ZoomIn,
    /// Widen FOV by the configured keyboard zoom step.
    ZoomOut,
    /// Restore the configured render-space resting pose.
    Reset,
}

/// Invalid zoom bounds, sensitivity, smoothing, or resting pose in [`PoseControlConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidControlConfig(&'static str);

impl std::fmt::Display for InvalidControlConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for InvalidControlConfig {}

/// Zoom limits, sensitivities, axis directions, smoothing, and render-space reset pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseControlConfig {
    /// Nonnegative FOV degrees per wheel tick (positive zooms in).
    pub wheel_fov_step_degrees: f32,
    /// Minimum requested vertical FOV in degrees, within `[1, 179]`.
    pub fov_min_degrees: f32,
    /// Maximum requested vertical FOV in degrees, within `[fov_min_degrees, 179]`.
    pub fov_max_degrees: f32,
    /// Reverse horizontal drag direction (`false`: positive dx decreases yaw).
    pub invert_drag_x: bool,
    /// Reverse vertical drag direction (`false`: positive dy increases pitch).
    pub invert_drag_y: bool,
    /// Nonnegative vertical FOV degrees per keyboard zoom command.
    pub hotkey_fov_step_degrees: f32,
    /// Finite render-space resting pose whose FOV lies within zoom limits.
    pub rest_pose: RenderPose,
    /// Exponential smoothing time constant in seconds (`0.0` = immediate direct control).
    pub smoothing_seconds: f32,
}

impl Default for PoseControlConfig {
    fn default() -> Self {
        Self {
            wheel_fov_step_degrees: 3.0,
            fov_min_degrees: 1.0,
            fov_max_degrees: 150.0,
            invert_drag_x: false,
            invert_drag_y: false,
            hotkey_fov_step_degrees: 5.0,
            rest_pose: RenderPose::default(),
            smoothing_seconds: 0.0,
        }
    }
}

/// Result of one per-frame [`PoseControl::resolve`] step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseResolution {
    /// Accepted render-space pose to render this frame.
    pub pose: RenderPose,
    /// `true` when `pose` changed relative to the previously accepted pose.
    pub changed: bool,
    /// `true` when exponential smoothing is still converging and another redraw is needed.
    pub settling: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ResolvedCacheKey {
    session_id: u64,
    coverage_revision: u64,
    constrained_look: bool,
    coverage_ready: bool,
    current: RenderPose,
    target: RenderPose,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CertifiedPoseKey {
    session_id: u64,
    coverage_revision: u64,
    current: RenderPose,
}

#[derive(Debug, Clone, PartialEq)]
struct SmoothedGoal {
    session_id: u64,
    coverage_revision: u64,
    constrained_look: bool,
    coverage_ready: bool,
    /// Certified unwrapped waypoint polyline from start to final reachable destination.
    /// Normal motions have 2 points `[start, goal]`; multi-step corner ridges record the
    /// certified ridge waypoints so one smooth exponential curve follows the ridge without
    /// restarting at each intermediate step.
    waypoints: Vec<RenderPose>,
    /// Cumulative arc-length distances along `waypoints` (same length as `waypoints`).
    cumulative_dist: Vec<f32>,
    /// Normalized progress along `waypoints` in `[0.0, 1.0]` tracked in `f64` so
    /// sub-ULP `f32` steps on tiny `dt` accumulate cleanly without false stagnation.
    progress_u: f64,
    /// Consecutive positive-dt ticks that failed to advance meaningfully toward `goal`.
    stagnant_steps: u8,
    /// Number of bounded curved-boundary re-anchor replans performed for this goal.
    replans: u8,
}

const MAX_SMOOTH_REPLANS: u8 = 24;

impl SmoothedGoal {
    fn final_goal(&self) -> RenderPose {
        *self.waypoints.last().expect("non-empty waypoints")
    }

    fn total_dist(&self) -> f32 {
        *self.cumulative_dist.last().unwrap_or(&0.0)
    }

    fn sample(&self, u: f64) -> RenderPose {
        let u = u.clamp(0.0, 1.0);
        let total = f64::from(self.total_dist());
        if self.waypoints.len() <= 1 || total <= 1e-9 || u >= 1.0 {
            return self.final_goal();
        }
        let target_d = (u * total) as f32;
        let idx = self
            .cumulative_dist
            .partition_point(|&d| d < target_d)
            .clamp(1, self.waypoints.len() - 1);
        let d0 = f64::from(self.cumulative_dist[idx - 1]);
        let d1 = f64::from(self.cumulative_dist[idx]);
        let frac = if d1 > d0 + 1e-12 {
            ((u * total - d0) / (d1 - d0)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let a = self.waypoints[idx - 1];
        let b = self.waypoints[idx];
        RenderPose {
            yaw: (f64::from(a.yaw) + (f64::from(b.yaw) - f64::from(a.yaw)) * frac) as f32,
            pitch: (f64::from(a.pitch) + (f64::from(b.pitch) - f64::from(a.pitch)) * frac) as f32,
            fov_degrees: (f64::from(a.fov_degrees)
                + (f64::from(b.fov_degrees) - f64::from(a.fov_degrees)) * frac)
                .clamp(1.0, 179.0) as f32,
        }
    }
}

/// Pending render-space input, accepted viewport pose, and built-in coverage cache.
#[derive(Debug, Clone)]
pub struct PoseControl {
    target: RenderPose,
    current: RenderPose,
    config: PoseControlConfig,
    resolved_cache: Option<ResolvedCacheKey>,
    certified: Option<CertifiedPoseKey>,
    smoothed_goal: Option<SmoothedGoal>,
    settling: bool,
}

impl Default for PoseControl {
    fn default() -> Self {
        Self::new(PoseControlConfig::default()).expect("valid default pose controls")
    }
}

impl PoseControl {
    /// Validate configuration and initialize both poses to its resting pose.
    pub fn new(c: PoseControlConfig) -> Result<Self, InvalidControlConfig> {
        if !(1.0..=179.0).contains(&c.fov_min_degrees)
            || !(c.fov_min_degrees..=179.0).contains(&c.fov_max_degrees)
        {
            return Err(InvalidControlConfig(
                "zoom bounds must satisfy 1 <= min <= max <= 179",
            ));
        }
        if [c.wheel_fov_step_degrees, c.hotkey_fov_step_degrees]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(InvalidControlConfig(
                "zoom sensitivities must be finite and nonnegative",
            ));
        }
        if !c.smoothing_seconds.is_finite() || c.smoothing_seconds < 0.0 {
            return Err(InvalidControlConfig(
                "smoothing_seconds must be finite and nonnegative",
            ));
        }
        if !finite_pose(c.rest_pose)
            || !(c.fov_min_degrees..=c.fov_max_degrees).contains(&c.rest_pose.fov_degrees)
        {
            return Err(InvalidControlConfig(
                "rest pose must be finite with FOV within zoom bounds",
            ));
        }
        Ok(Self {
            target: c.rest_pose,
            current: c.rest_pose,
            config: c,
            resolved_cache: None,
            certified: None,
            smoothed_goal: None,
            settling: false,
        })
    }

    /// Active control configuration.
    pub fn config(&self) -> &PoseControlConfig {
        &self.config
    }

    /// Update the exponential smoothing time constant in seconds (`0.0` = immediate).
    pub fn set_smoothing_seconds(&mut self, seconds: f32) -> Result<(), InvalidControlConfig> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(InvalidControlConfig(
                "smoothing_seconds must be finite and nonnegative",
            ));
        }
        self.config.smoothing_seconds = seconds;
        if seconds == 0.0 {
            self.smoothed_goal = None;
            self.settling = false;
        }
        Ok(())
    }

    /// Apply pixel deltas using accepted FOV and displayed image height.
    pub fn apply_drag(&mut self, dx: f32, dy: f32, viewport_height: f32) {
        if !viewport_height.is_finite()
            || viewport_height <= 0.0
            || !dx.is_finite()
            || !dy.is_finite()
        {
            return;
        }
        let scale = 2.0 * (self.current.fov_degrees.to_radians() * 0.5).tan() / viewport_height;
        let sx = if self.config.invert_drag_x { dx } else { -dx };
        let sy = if self.config.invert_drag_y { -dy } else { dy };
        self.set_target(RenderPose {
            yaw: self.target.yaw + sx * scale,
            pitch: self.target.pitch + sy * scale,
            ..self.target
        });
    }

    /// Apply wheel ticks (positive values narrow FOV).
    pub fn apply_wheel(&mut self, ticks: f32) {
        self.set_target_fov(self.target.fov_degrees - ticks * self.config.wheel_fov_step_degrees);
    }

    /// Apply a command to pending input without advancing motion or rendering.
    pub fn apply_intent(&mut self, intent: ControlIntent) {
        match intent {
            ControlIntent::DeltaYawRad(d) => self.set_target(RenderPose {
                yaw: self.target.yaw + d,
                ..self.target
            }),
            ControlIntent::DeltaPitchRad(d) => self.set_target(RenderPose {
                pitch: self.target.pitch + d,
                ..self.target
            }),
            ControlIntent::SetFovDeg(fov) => self.set_target_fov(fov),
            ControlIntent::DeltaFovDeg(d) => self.set_target_fov(self.target.fov_degrees + d),
            ControlIntent::ZoomIn => {
                self.set_target_fov(self.target.fov_degrees - self.config.hotkey_fov_step_degrees)
            }
            ControlIntent::ZoomOut => {
                self.set_target_fov(self.target.fov_degrees + self.config.hotkey_fov_step_degrees)
            }
            ControlIntent::Reset => self.set_target(self.config.rest_pose),
        }
    }

    /// Replace pending input, clamping finite FOV to configured limits.
    pub fn set_target(&mut self, mut pose: RenderPose) {
        if finite_pose(pose) {
            pose.fov_degrees = pose
                .fov_degrees
                .clamp(self.config.fov_min_degrees, self.config.fov_max_degrees);
            if self.target != pose {
                self.target = pose;
                self.resolved_cache = None;
                self.smoothed_goal = None;
            }
        }
    }

    fn set_target_fov(&mut self, fov: f32) {
        self.set_target(RenderPose {
            fov_degrees: fov,
            ..self.target
        });
    }

    /// Reproject both accepted (`current`) and pending (`target`) poses across a calibration
    /// framing change (`tilt` or `roll`), preserving pending input independently of `current`.
    pub fn reproject_framing(&mut self, previous: &Calibration, updated: &Calibration) {
        if previous.framing.tilt == updated.framing.tilt
            && previous.framing.roll == updated.framing.roll
        {
            return;
        }
        let world_current = previous.render_to_world_pose(self.current);
        let world_target = previous.render_to_world_pose(self.target);
        let next_current = updated.world_to_render_pose(world_current);
        let next_target = updated.world_to_render_pose(world_target);
        if finite_pose(next_current) && (1.0..=179.0).contains(&next_current.fov_degrees) {
            self.current = next_current;
        }
        if finite_pose(next_target) && (1.0..=179.0).contains(&next_target.fov_degrees) {
            self.target = next_target;
        }
        self.resolved_cache = None;
        self.certified = None;
        self.smoothed_goal = None;
    }

    /// Resolve coalesced pending input through [`Session`] coverage once per frame.
    ///
    /// Pass `dt_seconds = Some(dt)` to apply configured exponential smoothing (`smoothing_seconds > 0`),
    /// or `None` to snap directly to pending input. Redundant calls with unchanged pose, session
    /// coverage revision, and constrained-look policy return immediately from the internal cache.
    pub fn resolve(
        &mut self,
        session: &mut Session,
        dt_seconds: Option<f32>,
    ) -> Result<PoseResolution, SessionError> {
        let session_id = session.id();
        let coverage_revision = session.coverage_revision();
        let constrained_look = session.constrained_look();
        let coverage_ready = session.is_coverage_ready();

        let cache_key = ResolvedCacheKey {
            session_id,
            coverage_revision,
            constrained_look,
            coverage_ready,
            current: self.current,
            target: self.target,
        };
        if self.current == self.target
            && self.smoothed_goal.is_none()
            && self.resolved_cache == Some(cache_key)
        {
            self.settling = false;
            return Ok(PoseResolution {
                pose: self.current,
                changed: false,
                settling: false,
            });
        }

        let tau = self.config.smoothing_seconds;
        let has_pending = self.current != self.target || self.smoothed_goal.is_some();

        // Non-positive or non-finite dt during active smoothing recertifies `current`
        // without discarding pending input so subsequent valid ticks still converge.
        if tau > 0.0
            && has_pending
            && let Some(dt) = dt_seconds
            && (!dt.is_finite() || dt <= 0.0)
        {
            if self.is_certified(session) {
                self.settling = true;
                return Ok(PoseResolution {
                    pose: self.current,
                    changed: false,
                    settling: true,
                });
            }
            let accepted = match session.constrain_render_pose(self.current, self.current) {
                Ok(pose) => pose,
                Err(err) => {
                    self.clear_resolution_state();
                    return Err(err);
                }
            };
            let changed = pose_changed(self.current, accepted);
            self.current = accepted;
            self.settling = self.current != self.target || self.smoothed_goal.is_some();
            self.update_certification_and_cache(session);
            return Ok(PoseResolution {
                pose: self.current,
                changed,
                settling: self.settling,
            });
        }

        // Immediate mode: constrain directly to `self.target` and settle.
        if tau <= 0.0 || !has_pending || dt_seconds.is_none() {
            self.smoothed_goal = None;
            let accepted = match session.constrain_render_pose(self.current, self.target) {
                Ok(pose) => pose,
                Err(err) => {
                    self.clear_resolution_state();
                    return Err(err);
                }
            };
            let changed = pose_changed(self.current, accepted);
            self.current = accepted;
            self.target = accepted;
            self.settling = false;
            self.update_certification_and_cache(session);
            return Ok(PoseResolution {
                pose: self.current,
                changed,
                settling: false,
            });
        }

        // Smoothed mode (`tau > 0`, finite `dt > 0`): resolve the full certified destination
        // (including bounded corner zoom-out ridge waypoints and coverage-passable yaw wrap)
        // once per target/session change, then advance smoothly along a single exponential curve.
        let dt = dt_seconds.expect("checked Some above");
        let mut refitted_start = false;
        let goal_valid = self.smoothed_goal.as_ref().is_some_and(|sg| {
            sg.session_id == session_id
                && sg.coverage_revision == coverage_revision
                && sg.constrained_look == constrained_look
                && sg.coverage_ready == coverage_ready
        });
        if !goal_valid {
            // If coverage changed mid-settle and `self.current` is now outside the new
            // coverage, refit `self.current` into the valid region BEFORE constructing the
            // smoothing polyline while preserving the user's pending `self.target`.
            let start = match session.constrain_render_pose(self.current, self.current) {
                Ok(pose) => pose,
                Err(err) => {
                    self.clear_resolution_state();
                    return Err(err);
                }
            };
            refitted_start = pose_changed(self.current, start);
            self.current = start;

            let raw_target = self.target;
            let first = match session.constrain_render_pose(self.current, raw_target) {
                Ok(pose) => pose,
                Err(err) => {
                    self.clear_resolution_state();
                    return Err(err);
                }
            };

            let mut waypoints = vec![self.current];
            let first_dy = session.preferred_yaw_delta(self.current, first);
            let mut goal = RenderPose {
                yaw: self.current.yaw + first_dy,
                ..first
            };
            waypoints.push(goal);

            // If zooming out at a tight corner advanced partially along the ridge, follow
            // bounded certified ridge steps up front so smoothing traces one continuous
            // curve to the true reachable cap instead of restarting on every waypoint.
            if raw_target.fov_degrees > goal.fov_degrees + SMOOTH_FOV_SNAP_DEG
                && goal.fov_degrees > self.current.fov_degrees + 1e-4
            {
                for _ in 0..64 {
                    let next_req = RenderPose {
                        fov_degrees: raw_target.fov_degrees,
                        ..goal
                    };
                    let next = match session.constrain_render_pose(goal, next_req) {
                        Ok(pose) => pose,
                        Err(err) => {
                            self.clear_resolution_state();
                            return Err(err);
                        }
                    };
                    if next.fov_degrees <= goal.fov_degrees + 1e-4 {
                        break;
                    }
                    let seg_dy = session.preferred_yaw_delta(goal, next);
                    goal = RenderPose {
                        yaw: goal.yaw + seg_dy,
                        ..next
                    };
                    waypoints.push(goal);
                    if goal.fov_degrees >= raw_target.fov_degrees - SMOOTH_FOV_SNAP_DEG {
                        break;
                    }
                }
            }

            let mut cumulative_dist = Vec::with_capacity(waypoints.len());
            cumulative_dist.push(0.0);
            let mut acc = 0.0_f32;
            for pair in waypoints.windows(2) {
                acc += pose_unwrapped_distance(pair[0], pair[1]);
                cumulative_dist.push(acc);
            }

            // Commit the full reachable destination to `self.target` (preserving full corner
            // zoom intent across mid-settle edits while discarding unreachable wall excess).
            self.target = goal;
            if acc <= 1e-7 && !pose_changed(self.current, goal) {
                self.current = goal;
                self.smoothed_goal = None;
                self.settling = false;
                self.update_certification_and_cache(session);
                return Ok(PoseResolution {
                    pose: self.current,
                    changed: refitted_start,
                    settling: false,
                });
            }

            // Capture session coverage keys AFTER `constrain_render_pose` so lazy coverage
            // initialization on a fresh session does not immediately invalidate this goal.
            self.smoothed_goal = Some(SmoothedGoal {
                session_id: session.id(),
                coverage_revision: session.coverage_revision(),
                constrained_look: session.constrained_look(),
                coverage_ready: session.is_coverage_ready(),
                waypoints,
                cumulative_dist,
                progress_u: 0.0,
                stagnant_steps: 0,
                replans: 0,
            });
        }

        let mut sg = self.smoothed_goal.take().expect("initialized above");
        let final_goal = sg.final_goal();
        let remaining_dy = final_goal.yaw - self.current.yaw;
        let remaining_dp = final_goal.pitch - self.current.pitch;
        let remaining_df = final_goal.fov_degrees - self.current.fov_degrees;

        let alpha = 1.0 - (-f64::from(dt) / f64::from(tau)).exp();
        let mut next_u = 1.0 - (1.0 - sg.progress_u) * (1.0 - alpha);

        // Keep each single tick's yaw step strictly below PI so coverage never wraps
        // across an uncovered gap on large-dt ticks along a long-way wrap trajectory.
        let total_dist = f64::from(sg.total_dist()).max(1e-9);
        let max_u_step = (2.5 / total_dist).min(1.0);
        let step_clamped = (next_u - sg.progress_u) > max_u_step;
        if step_clamped {
            next_u = (sg.progress_u + max_u_step).min(1.0);
        }

        let snapping = !step_clamped
            && ((remaining_dy.abs() < SMOOTH_ANGLE_SNAP_RAD
                && remaining_dp.abs() < SMOOTH_ANGLE_SNAP_RAD
                && remaining_df.abs() < SMOOTH_FOV_SNAP_DEG)
                || next_u >= 1.0 - 1e-12);

        let step_target = if snapping {
            next_u = 1.0;
            final_goal
        } else {
            sg.sample(next_u)
        };

        let before = self.current;
        if !snapping && !pose_changed(before, step_target) && next_u > sg.progress_u {
            // `step_target` quantized to `before` purely due to f32 ULP rounding on a
            // tiny `dt` tick (not coverage blocking). Keep advancing `progress_u` in f64
            // so subsequent ticks accumulate past 0.5 ULP and reach the full destination.
            if !self.is_certified(session) {
                match session.constrain_render_pose(before, before) {
                    Ok(pose) => self.current = pose,
                    Err(err) => {
                        self.clear_resolution_state();
                        return Err(err);
                    }
                }
            }
            let changed = refitted_start || pose_changed(before, self.current);
            sg.progress_u = next_u;
            self.smoothed_goal = Some(sg);
            self.settling = true;
            self.update_certification_and_cache(session);
            return Ok(PoseResolution {
                pose: self.current,
                changed,
                settling: true,
            });
        }

        let accepted = match session.constrain_render_pose(before, step_target) {
            Ok(pose) => pose,
            Err(err) => {
                self.clear_resolution_state();
                return Err(err);
            }
        };

        let mut changed = refitted_start || pose_changed(before, accepted);
        self.current = accepted;

        // Keep the unwrapped waypoint frame synchronized if `accepted.yaw` wrapped by 2π.
        let yaw_jump = accepted.yaw - before.yaw;
        if yaw_jump.abs() > std::f32::consts::PI {
            let shift = (yaw_jump / std::f32::consts::TAU).round() * std::f32::consts::TAU;
            for wp in &mut sg.waypoints {
                wp.yaw += shift;
            }
            self.target.yaw += shift;
        }
        let final_goal = sg.final_goal();

        let d_before = pose_unwrapped_distance(before, final_goal);
        let d_after = pose_unwrapped_distance(accepted, final_goal);
        let expected_step = pose_unwrapped_distance(before, step_target);
        let progress = d_before - d_after;
        let reached_goal = snapping
            || (next_u >= 1.0 - 1e-6
                && (final_goal.yaw - accepted.yaw).abs() < SMOOTH_ANGLE_SNAP_RAD
                && (final_goal.pitch - accepted.pitch).abs() < SMOOTH_ANGLE_SNAP_RAD
                && (final_goal.fov_degrees - accepted.fov_degrees).abs() < SMOOTH_FOV_SNAP_DEG);

        if reached_goal {
            self.target = accepted;
            self.smoothed_goal = None;
            self.settling = false;
        } else if pose_changed(before, accepted)
            && ((progress > 0.0 && progress >= expected_step * 0.05)
                || pose_unwrapped_distance(accepted, step_target) <= expected_step * 0.25)
        {
            sg.progress_u = next_u;
            sg.stagnant_steps = 0;
            self.smoothed_goal = Some(sg);
            self.settling = true;
        } else if pose_changed(before, accepted) && sg.stagnant_steps < 2 {
            sg.stagnant_steps = sg.stagnant_steps.saturating_add(1);
            sg.progress_u = next_u;
            self.smoothed_goal = Some(sg);
            self.settling = true;
        } else {
            // The chord step from the old straight-line polyline was blocked or stalled
            // (e.g. `current` deflected off the chord along a curved stereo boundary at
            // high refresh rates). Before abandoning the remaining target, re-anchor the
            // polyline from `accepted` toward `final_goal` up to `MAX_SMOOTH_REPLANS`.
            let mut replanned = false;
            if sg.replans < MAX_SMOOTH_REPLANS && d_after > SMOOTH_ANGLE_SNAP_RAD {
                let full_from_here = match session.constrain_render_pose(accepted, final_goal) {
                    Ok(pose) => pose,
                    Err(err) => {
                        self.clear_resolution_state();
                        return Err(err);
                    }
                };
                let replan_dy = session.preferred_yaw_delta(accepted, full_from_here);
                let mut replan_end = RenderPose {
                    yaw: accepted.yaw + replan_dy,
                    ..full_from_here
                };
                let replan_dist = pose_unwrapped_distance(accepted, replan_end);
                if pose_changed(accepted, replan_end) && replan_dist > SMOOTH_ANGLE_SNAP_RAD * 0.5 {
                    let mut new_sg = SmoothedGoal {
                        session_id: session.id(),
                        coverage_revision: session.coverage_revision(),
                        constrained_look: session.constrained_look(),
                        coverage_ready: session.is_coverage_ready(),
                        waypoints: vec![accepted, replan_end],
                        cumulative_dist: vec![0.0, replan_dist],
                        progress_u: 0.0,
                        stagnant_steps: 0,
                        replans: sg.replans + 1,
                    };
                    let mut stepped_ok = pose_changed(before, accepted);
                    if !stepped_ok {
                        let replan_max_u = (2.5 / f64::from(replan_dist).max(1e-9)).min(1.0);
                        for scale in [1.0_f64, 4.0, 16.0] {
                            let try_u = (alpha * scale).min(replan_max_u).min(1.0);
                            let try_target = new_sg.sample(try_u);
                            let try_pose = match session.constrain_render_pose(accepted, try_target)
                            {
                                Ok(pose) => pose,
                                Err(err) => {
                                    self.clear_resolution_state();
                                    return Err(err);
                                }
                            };
                            let try_jump = try_pose.yaw - accepted.yaw;
                            let try_shift = if try_jump.abs() > std::f32::consts::PI {
                                (try_jump / std::f32::consts::TAU).round() * std::f32::consts::TAU
                            } else {
                                0.0
                            };
                            let shifted_end = RenderPose {
                                yaw: replan_end.yaw + try_shift,
                                ..replan_end
                            };
                            if pose_changed(accepted, try_pose)
                                && pose_unwrapped_distance(try_pose, shifted_end) < replan_dist
                            {
                                if try_shift != 0.0 {
                                    for wp in &mut new_sg.waypoints {
                                        wp.yaw += try_shift;
                                    }
                                    replan_end.yaw += try_shift;
                                }
                                self.current = try_pose;
                                changed = true;
                                new_sg.progress_u = try_u;
                                stepped_ok = true;
                                break;
                            }
                        }
                    }
                    if stepped_ok {
                        self.target = replan_end;
                        let reached_replan = new_sg.progress_u >= 1.0 - 1e-6
                            && (replan_end.yaw - self.current.yaw).abs() < SMOOTH_ANGLE_SNAP_RAD
                            && (replan_end.pitch - self.current.pitch).abs()
                                < SMOOTH_ANGLE_SNAP_RAD
                            && (replan_end.fov_degrees - self.current.fov_degrees).abs()
                                < SMOOTH_FOV_SNAP_DEG;
                        if reached_replan {
                            self.target = self.current;
                            self.smoothed_goal = None;
                            self.settling = false;
                        } else {
                            self.smoothed_goal = Some(new_sg);
                            self.settling = true;
                        }
                        replanned = true;
                    }
                }
            }
            if !replanned {
                self.target = self.current;
                self.smoothed_goal = None;
                self.settling = false;
            }
        }

        self.update_certification_and_cache(session);

        Ok(PoseResolution {
            pose: self.current,
            changed,
            settling: self.settling,
        })
    }

    fn clear_resolution_state(&mut self) {
        self.resolved_cache = None;
        self.certified = None;
        self.smoothed_goal = None;
        self.settling = false;
    }

    fn update_certification_and_cache(&mut self, session: &Session) {
        if session.constrained_look()
            && session.is_coverage_ready()
            && !session.has_output_chart_override()
        {
            self.certified = Some(CertifiedPoseKey {
                session_id: session.id(),
                coverage_revision: session.coverage_revision(),
                current: self.current,
            });
        } else {
            self.certified = None;
        }

        if !self.settling && self.smoothed_goal.is_none() && self.current == self.target {
            self.resolved_cache = Some(ResolvedCacheKey {
                session_id: session.id(),
                coverage_revision: session.coverage_revision(),
                constrained_look: session.constrained_look(),
                coverage_ready: session.is_coverage_ready(),
                current: self.current,
                target: self.target,
            });
        } else {
            self.resolved_cache = None;
        }
    }

    /// Replace current and target directly (FOV in `[1, 179]`), clearing any cached certification.
    pub fn set_pose(&mut self, accepted: RenderPose) {
        if finite_pose(accepted) && (1.0..=179.0).contains(&accepted.fov_degrees) {
            self.target = accepted;
            self.current = accepted;
            self.resolved_cache = None;
            self.certified = None;
            self.smoothed_goal = None;
            self.settling = false;
        }
    }

    /// Whether `current_pose()` is valid for delivery under `session`'s active coverage policy.
    ///
    /// Always returns `false` while a static output chart override is active (since the renderer
    /// ignores dynamic perspective poses). Otherwise returns `true` when constrained look is
    /// disabled, or when coverage is ready and `current_pose()` was accepted at `session`'s
    /// current [`Session::coverage_revision`].
    pub fn is_certified(&self, session: &Session) -> bool {
        if session.has_output_chart_override() {
            return false;
        }
        if !session.constrained_look() {
            return true;
        }
        session.is_coverage_ready()
            && self.certified
                == Some(CertifiedPoseKey {
                    session_id: session.id(),
                    coverage_revision: session.coverage_revision(),
                    current: self.current,
                })
    }

    /// Whether pending input differs from the currently accepted pose.
    pub fn has_pending_input(&self) -> bool {
        self.current != self.target
    }

    /// Whether exponential smoothing is still converging toward pending input.
    pub fn is_settling(&self) -> bool {
        self.settling
    }

    /// Pending render-space input, not yet accepted through coverage.
    pub fn target_pose(&self) -> RenderPose {
        self.target
    }

    /// Accepted render-space pose for rendering.
    pub fn current_pose(&self) -> RenderPose {
        self.current
    }

    /// Accepted vertical FOV in degrees.
    pub fn current_fov_deg(&self) -> f32 {
        self.current.fov_degrees
    }
}

fn finite_pose(p: RenderPose) -> bool {
    p.yaw.is_finite() && p.pitch.is_finite() && p.fov_degrees.is_finite()
}

fn pose_changed(a: RenderPose, b: RenderPose) -> bool {
    a.yaw != b.yaw || a.pitch != b.pitch || a.fov_degrees != b.fov_degrees
}

fn pose_unwrapped_distance(a: RenderPose, b: RenderPose) -> f32 {
    (b.yaw - a.yaw).hypot(b.pitch - a.pitch) + (b.fov_degrees - a.fov_degrees).abs().to_radians()
}

#[cfg(test)]
fn wrap_angle(a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    let x = (f64::from(a) + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    x as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        calibration::{Calibration, Framing, Lens},
        projection::{CameraRig, Cylinder},
        render::viewport::ViewportSize,
        stitch::{CpuExecutor, Executor},
    };

    fn cpu_session(arc_deg: f64) -> Session {
        let cal = Calibration::new(
            vec![Lens::flat(64, 32)],
            Cylinder::symmetric_deg(arc_deg, 90.0),
            Framing::default(),
        );
        Session::with_executor(Executor::Cpu(Box::new(
            CpuExecutor::new(
                cal,
                ViewportSize {
                    width: 64,
                    height: 32,
                },
                vec![(64, 32)],
                false,
            )
            .unwrap(),
        )))
    }

    fn stereo_session() -> Session {
        let lens = Lens::flat(128, 72);
        let rig = CameraRig::dual_yaw(0.8, 0.05);
        let cal = Calibration::new(vec![lens.clone(), lens], rig, Framing::default());
        Session::with_executor(Executor::Cpu(Box::new(
            CpuExecutor::new(
                cal,
                ViewportSize {
                    width: 128,
                    height: 72,
                },
                vec![(128, 72), (128, 72)],
                false,
            )
            .unwrap(),
        )))
    }

    #[test]
    fn pose_control_validation_inputs_and_coverage_constrain() {
        let d = PoseControlConfig::default();
        for bad in [
            PoseControlConfig {
                fov_min_degrees: 0.0,
                ..d
            },
            PoseControlConfig {
                fov_max_degrees: 180.0,
                ..d
            },
            PoseControlConfig {
                fov_min_degrees: 80.0,
                fov_max_degrees: 40.0,
                ..d
            },
            PoseControlConfig {
                wheel_fov_step_degrees: -1.0,
                ..d
            },
            PoseControlConfig {
                hotkey_fov_step_degrees: f32::NAN,
                ..d
            },
            PoseControlConfig {
                smoothing_seconds: -0.05,
                ..d
            },
            PoseControlConfig {
                smoothing_seconds: f32::INFINITY,
                ..d
            },
            PoseControlConfig {
                rest_pose: RenderPose {
                    fov_degrees: 160.0,
                    ..d.rest_pose
                },
                ..d
            },
        ] {
            assert!(PoseControl::new(bad).is_err());
        }
        let mut ctrl = PoseControl::new(PoseControlConfig {
            fov_min_degrees: 20.0,
            fov_max_degrees: 100.0,
            ..d
        })
        .unwrap();
        assert!(ctrl.set_smoothing_seconds(-0.1).is_err());
        assert!(ctrl.set_smoothing_seconds(f32::NAN).is_err());
        ctrl.apply_drag(10.0, -5.0, 200.0);
        assert!(ctrl.target_pose().yaw < 0.0 && ctrl.target_pose().pitch < 0.0);
        let before = ctrl.target_pose();
        ctrl.apply_drag(f32::NAN, 1.0, 200.0);
        ctrl.apply_drag(1.0, 1.0, 0.0);
        ctrl.apply_wheel(f32::INFINITY);
        assert_eq!(ctrl.target_pose(), before);

        ctrl.apply_intent(ControlIntent::SetFovDeg(5.0));
        assert_eq!(ctrl.target_pose().fov_degrees, 20.0);
        ctrl.set_pose(RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 12.0,
        });
        assert_eq!(ctrl.current_fov_deg(), 12.0);

        let mut session = cpu_session(180.0);
        assert!(!ctrl.is_certified(&session));
        ctrl.apply_intent(ControlIntent::Reset);
        ctrl.apply_intent(ControlIntent::DeltaYawRad(5.0));
        let res = ctrl.resolve(&mut session, None).unwrap();
        assert!(res.changed && !res.settling);
        assert!(ctrl.is_certified(&session));
        assert!(ctrl.target_pose() == ctrl.current_pose() && ctrl.current_pose().yaw < 5.0);

        // Cached repeat resolve is an O(1) no-op and stays certified.
        let cached = ctrl.resolve(&mut session, None).unwrap();
        assert!(!cached.changed && !cached.settling);
        assert!(ctrl.is_certified(&session));

        // Switching to a different session misses the cache and reports errors cleanly.
        let mut bad_session = cpu_session(1.0);
        let saved = ctrl.current_pose();
        ctrl.apply_intent(ControlIntent::DeltaYawRad(0.1));
        assert!(ctrl.resolve(&mut bad_session, None).is_err() && ctrl.current_pose() == saved);
        assert!(!ctrl.is_certified(&bad_session));
    }

    #[test]
    fn pose_control_cache_invalidates_on_geometry_change_but_not_blend_edit() {
        let mut session = stereo_session();
        let mut ctrl = PoseControl::default();
        let first = ctrl.resolve(&mut session, None).unwrap();
        assert!(ctrl.is_certified(&session));
        assert_eq!(ctrl.current_pose(), first.pose);

        // Blend width edits leave coverage_revision unchanged and preserve cache + certification.
        let rev_before = session.coverage_revision();
        let mut blend_only = session.calibration().clone();
        blend_only
            .projection
            .camera_rig_mut()
            .unwrap()
            .blend_width_rad = 0.12;
        session.update_calibration_preview(blend_only).unwrap();
        assert_eq!(session.coverage_revision(), rev_before);
        assert!(ctrl.is_certified(&session));
        let cached = ctrl.resolve(&mut session, None).unwrap();
        assert!(!cached.changed);

        // Framing geometry edit bumps coverage_revision and invalidates certification.
        let mut tilted = session.calibration().clone();
        tilted.framing.tilt = 0.15;
        let prev_cal = session.calibration().clone();
        session.update_calibration_preview(tilted).unwrap();
        assert_ne!(session.coverage_revision(), rev_before);
        assert!(!ctrl.is_certified(&session));

        // Reprojecting framing preserves pending input independently of current pose.
        ctrl.apply_intent(ControlIntent::DeltaYawRad(0.08));
        ctrl.apply_intent(ControlIntent::SetFovDeg(42.0));
        let pending_before = ctrl.target_pose();
        let current_before = ctrl.current_pose();
        assert_ne!(pending_before, current_before);
        ctrl.reproject_framing(&prev_cal, session.calibration());
        assert_ne!(ctrl.target_pose(), ctrl.current_pose());
        assert!((ctrl.target_pose().fov_degrees - 42.0).abs() < 1e-4);
        assert!(!ctrl.is_certified(&session));

        // Resolving re-certifies under the new coverage revision.
        let after = ctrl.resolve(&mut session, None).unwrap();
        assert!(after.changed);
        assert!(ctrl.is_certified(&session));
    }

    #[test]
    fn pose_control_exponential_smoothing_converges_and_settles_at_walls() {
        let mut session = cpu_session(180.0);
        let mut ctrl = PoseControl::new(PoseControlConfig {
            smoothing_seconds: 0.05,
            ..PoseControlConfig::default()
        })
        .unwrap();
        // Seed initial pose inside coverage.
        ctrl.resolve(&mut session, None).unwrap();
        assert!(!ctrl.is_settling());

        // Interior pan converges smoothly over multiple frames and settles cleanly.
        ctrl.apply_intent(ControlIntent::DeltaYawRad(0.20));
        let target_yaw = ctrl.target_pose().yaw;
        let mut prev_yaw = ctrl.current_pose().yaw;
        let mut steps = 0;
        loop {
            let res = ctrl.resolve(&mut session, Some(1.0 / 60.0)).unwrap();
            steps += 1;
            assert!(ctrl.is_certified(&session));
            assert!(res.pose.yaw >= prev_yaw - 1e-6);
            prev_yaw = res.pose.yaw;
            if !res.settling {
                break;
            }
            assert!(steps < 60, "smoothing failed to settle in finite frames");
        }
        assert!(
            steps > 3,
            "smoothing must take multiple frames, took {steps}"
        );
        assert!((ctrl.current_pose().yaw - target_yaw).abs() < 1e-3);
        assert!(!ctrl.has_pending_input());

        // Pushing far past a coverage wall settles on the boundary without spinning forever.
        ctrl.apply_intent(ControlIntent::DeltaYawRad(3.0));
        let mut wall_steps = 0;
        loop {
            let res = ctrl.resolve(&mut session, Some(1.0 / 60.0)).unwrap();
            wall_steps += 1;
            assert!(ctrl.is_certified(&session));
            if !res.settling {
                break;
            }
            assert!(
                wall_steps < 60,
                "smoothed wall contact spun without settling"
            );
        }
        assert!(!ctrl.is_settling());
        assert!(!ctrl.has_pending_input());

        // Tiny request slightly above the coverage FOV cap with slow smoothing must settle
        // immediately on zero progress rather than spinning indefinitely below WALL_CLAMP_FOV_EPS.
        let cap = session.coverage_max_fov_degrees().unwrap();
        ctrl.set_smoothing_seconds(1.0).unwrap();
        ctrl.apply_intent(ControlIntent::SetFovDeg(cap));
        ctrl.resolve(&mut session, None).unwrap();
        ctrl.apply_intent(ControlIntent::SetFovDeg(cap + 0.02));
        let cap_step = ctrl.resolve(&mut session, Some(1.0 / 60.0)).unwrap();
        assert!(!cap_step.settling);
        assert!(!ctrl.is_settling());
        assert!(!ctrl.has_pending_input());

        // Installing a static output chart override invalidates perspective certification.
        assert!(ctrl.is_certified(&session));
        session
            .set_output_chart_override(Some(crate::projection::SphericalMap::Cylinder(
                Cylinder::symmetric_deg(360.0, 90.0),
            )))
            .unwrap();
        // Output chart override disables constrained look, yet must STILL report
        // uncertified because the static override bypasses perspective coverage.
        assert!(!session.constrained_look());
        assert!(!ctrl.is_certified(&session));
        ctrl.resolve(&mut session, None).unwrap();
        assert!(!ctrl.is_certified(&session));
        session.set_constrained_look(true);
        assert!(!ctrl.is_certified(&session));
        assert!(ctrl.resolve(&mut session, None).is_err());
        session.set_output_chart_override(None).unwrap();
        ctrl.resolve(&mut session, None).unwrap();
        assert!(ctrl.is_certified(&session));

        // Preconfigured executor with an active output chart override must NEVER certify
        // under constrained look on Session::with_executor.
        let cal = Calibration::new(
            vec![Lens::flat(64, 32)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        let mut pre_exec = CpuExecutor::new(
            cal,
            ViewportSize {
                width: 64,
                height: 32,
            },
            vec![(64, 32)],
            false,
        )
        .unwrap();
        pre_exec
            .set_output_chart_override(Some(crate::projection::SphericalMap::Cylinder(
                Cylinder::symmetric_deg(360.0, 90.0),
            )))
            .unwrap();
        let mut pre_session = Session::with_executor(Executor::Cpu(Box::new(pre_exec)));
        assert!(pre_session.has_output_chart_override());
        let mut pre_ctrl = PoseControl::default();
        assert!(!pre_ctrl.is_certified(&pre_session));
        assert!(pre_ctrl.resolve(&mut pre_session, None).is_err());
        assert!(!pre_ctrl.is_certified(&pre_session));
    }

    #[test]
    fn pose_control_smoothing_preserves_pending_target_on_invalid_or_zero_dt_before_certification()
    {
        for bad_dt in [0.0_f32, -0.016, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut session = cpu_session(180.0);
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.05,
                ..PoseControlConfig::default()
            })
            .unwrap();
            assert!(!ctrl.is_certified(&session));
            ctrl.apply_intent(ControlIntent::DeltaYawRad(0.2));
            let expected_target = ctrl.target_pose().yaw;

            // Uncertified call with invalid/zero dt must recertify `current` while
            // preserving `target` and keeping smoothing active for subsequent valid ticks.
            let res = ctrl.resolve(&mut session, Some(bad_dt)).unwrap();
            assert!(ctrl.is_certified(&session), "dt={bad_dt}");
            assert!(res.settling, "dt={bad_dt}");
            assert!(ctrl.is_settling(), "dt={bad_dt}");
            assert!(
                (ctrl.target_pose().yaw - expected_target).abs() < 1e-6,
                "dt={bad_dt} erased pending target"
            );

            // Subsequent valid tick must advance smoothly toward the preserved target.
            let next = ctrl.resolve(&mut session, Some(1.0 / 60.0)).unwrap();
            assert!(
                next.changed && next.pose.yaw > 0.01,
                "dt={bad_dt}: valid follow-up tick stayed stationary: {next:?}"
            );
        }
    }

    #[test]
    fn pose_control_smoothed_boundary_zoom_reaches_same_fov_across_refresh_rates() {
        let make_session = || {
            let cal = Calibration::new(
                vec![Lens::flat(2160, 1080)],
                Cylinder::symmetric_deg(180.0, 90.0),
                Framing::default(),
            );
            let exec = CpuExecutor::new(
                cal,
                ViewportSize {
                    width: 2160,
                    height: 1080,
                },
                vec![(2160, 1080)],
                false,
            )
            .unwrap();
            Session::with_executor(Executor::Cpu(Box::new(exec)))
        };

        let start = RenderPose {
            yaw: 1.078_401_7,
            pitch: 0.0,
            fov_degrees: 30.0,
        };

        // Baseline immediate zoom-out at the right cylinder wall.
        let mut imm_session = make_session();
        let mut imm = PoseControl::default();
        imm.set_pose(start);
        imm.resolve(&mut imm_session, None).unwrap();
        imm.apply_intent(ControlIntent::SetFovDeg(35.0));
        let imm_final = imm.resolve(&mut imm_session, None).unwrap().pose;
        assert!(
            (imm_final.fov_degrees - 35.0).abs() < 1e-3,
            "immediate boundary zoom should reach 35 deg, got {imm_final:?}"
        );

        // 30 Hz, 60 Hz, and 120 Hz smoothing must all converge to the same 35 deg FOV.
        for hz in [30.0_f32, 60.0, 120.0] {
            let mut session = make_session();
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.05,
                ..PoseControlConfig::default()
            })
            .unwrap();
            ctrl.set_pose(start);
            ctrl.resolve(&mut session, None).unwrap();
            ctrl.apply_intent(ControlIntent::SetFovDeg(35.0));

            let dt = 1.0 / hz;
            let mut steps = 0_usize;
            for _ in 0..400 {
                steps += 1;
                let res = ctrl.resolve(&mut session, Some(dt)).unwrap();
                assert!(ctrl.is_certified(&session), "{hz} Hz step {steps}");
                if !res.settling {
                    break;
                }
            }
            assert!(
                !ctrl.is_settling(),
                "{hz} Hz boundary zoom failed to settle in {steps} steps: {:?}",
                ctrl.current_pose()
            );
            assert!(
                (ctrl.current_pose().fov_degrees - imm_final.fov_degrees).abs() < 2e-2,
                "{hz} Hz boundary zoom stopped early at {:.3} deg vs immediate {:.3} deg",
                ctrl.current_pose().fov_degrees,
                imm_final.fov_degrees
            );
        }
    }

    #[test]
    fn pose_control_coalesced_wall_pan_and_zoom_in_preserves_narrowing() {
        let make_session = || {
            let cal = Calibration::new(
                vec![Lens::flat(2160, 1080)],
                Cylinder::symmetric_deg(180.0, 90.0),
                Framing::default(),
            );
            let exec = CpuExecutor::new(
                cal,
                ViewportSize {
                    width: 2160,
                    height: 1080,
                },
                vec![(2160, 1080)],
                false,
            )
            .unwrap();
            Session::with_executor(Executor::Cpu(Box::new(exec)))
        };

        let start = RenderPose {
            yaw: 1.078_401_7,
            pitch: 0.0,
            fov_degrees: 30.0,
        };

        // Immediate coalesced pan-into-wall + zoom-in must still reach 27 deg.
        let mut imm_session = make_session();
        let mut imm = PoseControl::default();
        imm.set_pose(start);
        imm.resolve(&mut imm_session, None).unwrap();
        imm.apply_intent(ControlIntent::DeltaYawRad(0.05));
        imm.apply_wheel(1.0);
        let imm_res = imm.resolve(&mut imm_session, None).unwrap();
        assert!(
            (imm_res.pose.fov_degrees - 27.0).abs() < 1e-3,
            "immediate coalesced wall pan + zoom-in lost narrowing: {:?}",
            imm_res.pose
        );
        assert!(imm.is_certified(&imm_session));

        // 30/60/120 Hz smoothing must also converge to 27 deg.
        for hz in [30.0_f32, 60.0, 120.0] {
            let mut session = make_session();
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.05,
                ..PoseControlConfig::default()
            })
            .unwrap();
            ctrl.set_pose(start);
            ctrl.resolve(&mut session, None).unwrap();
            ctrl.apply_intent(ControlIntent::DeltaYawRad(0.05));
            ctrl.apply_wheel(1.0);
            for _ in 0..400 {
                let res = ctrl.resolve(&mut session, Some(1.0 / hz)).unwrap();
                assert!(ctrl.is_certified(&session));
                if !res.settling {
                    break;
                }
            }
            assert!(!ctrl.is_settling(), "{hz} Hz failed to settle");
            assert!(
                (ctrl.current_pose().fov_degrees - 27.0).abs() < 2e-2,
                "{hz} Hz coalesced wall pan + zoom-in lost narrowing: {:?}",
                ctrl.current_pose()
            );
        }
    }

    #[test]
    fn pose_control_slow_smoothed_boundary_zoom_is_refresh_rate_invariant() {
        let make_session = || {
            let cal = Calibration::new(
                vec![Lens::flat(2160, 1080)],
                Cylinder::symmetric_deg(180.0, 90.0),
                Framing::default(),
            );
            let exec = CpuExecutor::new(
                cal,
                ViewportSize {
                    width: 2160,
                    height: 1080,
                },
                vec![(2160, 1080)],
                false,
            )
            .unwrap();
            Session::with_executor(Executor::Cpu(Box::new(exec)))
        };

        let start = RenderPose {
            yaw: 1.553_3,
            pitch: 0.0,
            fov_degrees: 1.0,
        };
        for hz in [30.0_f32, 60.0, 120.0] {
            let mut session = make_session();
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.5,
                ..PoseControlConfig::default()
            })
            .unwrap();
            ctrl.set_pose(start);
            ctrl.resolve(&mut session, None).unwrap();
            ctrl.apply_intent(ControlIntent::SetFovDeg(2.0));

            let dt = 1.0 / hz;
            for _ in 0..1_200 {
                let res = ctrl.resolve(&mut session, Some(dt)).unwrap();
                assert!(ctrl.is_certified(&session));
                if !res.settling {
                    break;
                }
            }
            assert!(!ctrl.is_settling(), "{hz} Hz slow zoom failed to settle");
            assert!(
                (ctrl.current_pose().fov_degrees - 2.0).abs() < 2e-2,
                "{hz} Hz slow boundary zoom stopped early at {:.4} deg",
                ctrl.current_pose().fov_degrees
            );
        }
    }

    #[test]
    fn pose_control_smoothed_tangential_pan_survives_boundary_zoom_out() {
        use crate::projection::CameraRig;

        let make_session = || {
            let cal = Calibration::new(
                vec![Lens::flat(128, 72), Lens::flat(128, 72)],
                CameraRig::dual_yaw(0.8, 0.05),
                Framing {
                    yaw: 0.0,
                    tilt: 20.0_f64.to_radians(),
                    roll: 4.0_f64.to_radians(),
                },
            );
            let exec = CpuExecutor::new(
                cal,
                ViewportSize {
                    width: 128,
                    height: 72,
                },
                vec![(128, 72), (128, 72)],
                false,
            )
            .unwrap();
            Session::with_executor(Executor::Cpu(Box::new(exec)))
        };

        let start = RenderPose {
            yaw: 0.0,
            pitch: -0.062_804_92,
            fov_degrees: 30.0,
        };

        let mut imm_session = make_session();
        let mut imm = PoseControl::default();
        imm.set_pose(start);
        imm.resolve(&mut imm_session, None).unwrap();
        imm.apply_intent(ControlIntent::DeltaYawRad(-0.15));
        imm.apply_intent(ControlIntent::SetFovDeg(31.0));
        let imm_final = imm.resolve(&mut imm_session, None).unwrap().pose;
        assert!((imm_final.yaw - (-0.15)).abs() < 1e-3);
        assert!((imm_final.fov_degrees - 31.0).abs() < 1e-3);

        for hz in [30.0_f32, 60.0, 120.0] {
            let mut session = make_session();
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.05,
                ..PoseControlConfig::default()
            })
            .unwrap();
            ctrl.set_pose(start);
            ctrl.resolve(&mut session, None).unwrap();
            ctrl.apply_intent(ControlIntent::DeltaYawRad(-0.15));
            ctrl.apply_intent(ControlIntent::SetFovDeg(31.0));

            for _ in 0..500 {
                let res = ctrl.resolve(&mut session, Some(1.0 / hz)).unwrap();
                assert!(ctrl.is_certified(&session));
                if !res.settling {
                    break;
                }
            }
            assert!(!ctrl.is_settling(), "{hz} Hz pan+zoom failed to settle");
            let final_pose = ctrl.current_pose();
            assert!(
                (final_pose.yaw - imm_final.yaw).abs() < 1e-2,
                "{hz} Hz lost tangential pan during zoom-out: yaw={:.5} vs immediate {:.5}",
                final_pose.yaw,
                imm_final.yaw
            );
            assert!(
                (final_pose.fov_degrees - imm_final.fov_degrees).abs() < 2e-2,
                "{hz} Hz lost zoom-out: fov={:.4} vs immediate {:.4}",
                final_pose.fov_degrees,
                imm_final.fov_degrees
            );
        }
    }

    #[test]
    fn pose_control_smoothed_diagonal_wall_drag_matches_immediate_without_overshoot_or_spin() {
        let make_session = || {
            let cal = Calibration::new(
                vec![Lens::flat(2160, 1080)],
                Cylinder::symmetric_deg(360.0, 90.0),
                Framing::default(),
            );
            let exec = CpuExecutor::new(
                cal,
                ViewportSize {
                    width: 2160,
                    height: 1080,
                },
                vec![(2160, 1080)],
                false,
            )
            .unwrap();
            Session::with_executor(Executor::Cpu(Box::new(exec)))
        };

        let start = RenderPose {
            yaw: 0.0,
            pitch: 0.521_598_8,
            fov_degrees: 30.0,
        };

        for (dp, tau, max_ticks) in [(0.15_f32, 0.05_f32, 200_usize), (0.19_f32, 0.5_f32, 900)] {
            let mut imm_session = make_session();
            let mut imm = PoseControl::default();
            imm.set_pose(start);
            imm.resolve(&mut imm_session, None).unwrap();
            imm.apply_intent(ControlIntent::DeltaYawRad(0.1));
            imm.apply_intent(ControlIntent::DeltaPitchRad(dp));
            let imm_final = imm.resolve(&mut imm_session, None).unwrap().pose;

            for hz in [30.0_f32, 60.0, 120.0] {
                let mut session = make_session();
                let mut ctrl = PoseControl::new(PoseControlConfig {
                    smoothing_seconds: tau,
                    ..PoseControlConfig::default()
                })
                .unwrap();
                ctrl.set_pose(start);
                ctrl.resolve(&mut session, None).unwrap();
                ctrl.apply_intent(ControlIntent::DeltaYawRad(0.1));
                ctrl.apply_intent(ControlIntent::DeltaPitchRad(dp));

                let mut ticks = 0_usize;
                for _ in 0..max_ticks {
                    ticks += 1;
                    let res = ctrl.resolve(&mut session, Some(1.0 / hz)).unwrap();
                    assert!(ctrl.is_certified(&session));
                    if !res.settling {
                        break;
                    }
                }
                assert!(
                    !ctrl.is_settling(),
                    "dp={dp} tau={tau} {hz} Hz did not settle within {max_ticks} ticks: {:?}",
                    ctrl.current_pose()
                );
                assert!(
                    (ctrl.current_pose().yaw - imm_final.yaw).abs() < 2e-3,
                    "dp={dp} tau={tau} {hz} Hz overshot/diverged: yaw={:.5} vs immediate {:.5} in {ticks} ticks",
                    ctrl.current_pose().yaw,
                    imm_final.yaw
                );
            }
        }
    }

    #[test]
    fn pose_control_smoothed_tilted_corner_zoom_reaches_cap_across_refresh_rates() {
        let make_session = || {
            let lens = Lens::fisheye(
                3840,
                2160,
                1796.32,
                1797.22,
                1919.37,
                1063.17,
                [0.0342, 0.0677, -0.0741, 0.0299],
            );
            let cal = Calibration::new(
                vec![lens.clone(), lens],
                CameraRig::dual_yaw(75.0_f64.to_radians(), 0.0),
                Framing {
                    yaw: 0.0,
                    tilt: 20.0_f64.to_radians(),
                    roll: 0.25,
                },
            );
            let exec = CpuExecutor::new(
                cal,
                ViewportSize {
                    width: 160,
                    height: 90,
                },
                vec![(3840, 2160), (3840, 2160)],
                false,
            )
            .unwrap();
            Session::with_executor(Executor::Cpu(Box::new(exec)))
        };

        let start = RenderPose {
            yaw: 0.981_305_36,
            pitch: 0.030_894_96,
            fov_degrees: 45.905_746,
        };
        let mut probe = make_session();
        let mut init = PoseControl::default();
        init.set_pose(start);
        init.resolve(&mut probe, None).unwrap();
        let cap = probe.coverage_max_fov_degrees().unwrap();
        assert!(cap > start.fov_degrees + 1.0);

        for hz in [30.0_f32, 60.0, 120.0] {
            let mut session = make_session();
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.05,
                ..PoseControlConfig::default()
            })
            .unwrap();
            ctrl.set_pose(start);
            ctrl.resolve(&mut session, None).unwrap();
            ctrl.apply_intent(ControlIntent::SetFovDeg(cap));

            let dt = 1.0 / hz;
            let mut elapsed = 0.0_f32;
            for _ in 0..2_000 {
                elapsed += dt;
                let res = ctrl.resolve(&mut session, Some(dt)).unwrap();
                assert!(ctrl.is_certified(&session));
                if !res.settling {
                    break;
                }
            }
            assert!(
                !ctrl.is_settling(),
                "{hz} Hz tilted-corner zoom failed to settle: {:?}",
                ctrl.current_pose()
            );
            assert!(
                elapsed <= 1.0,
                "{hz} Hz tilted-corner zoom took too long ({elapsed:.2} s; expected single curve <= 1.0 s)"
            );
            assert!(
                ctrl.current_pose().fov_degrees >= cap - 0.1,
                "{hz} Hz tilted-corner zoom stalled at {:.4} deg vs cap {:.4} deg",
                ctrl.current_pose().fov_degrees,
                cap
            );
        }

        // Fresh session without initial `resolve(None)` must still reach the full corner cap.
        {
            let mut session = make_session();
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.05,
                ..PoseControlConfig::default()
            })
            .unwrap();
            ctrl.set_pose(start);
            ctrl.apply_intent(ControlIntent::SetFovDeg(cap));
            for _ in 0..200 {
                let res = ctrl.resolve(&mut session, Some(1.0 / 60.0)).unwrap();
                assert!(ctrl.is_certified(&session));
                if !res.settling {
                    break;
                }
            }
            assert!(!ctrl.is_settling());
            assert!(
                ctrl.current_pose().fov_degrees >= cap - 0.1,
                "fresh session lost corner zoom: {:.4} vs {cap:.4}",
                ctrl.current_pose().fov_degrees
            );
        }

        // Mid-settle interruptions (1-px drag, opposite drags, resize to 162x90, and -0.1 deg
        // zoom) must preserve remaining zoom intent instead of collapsing to an intermediate step.
        for case in [
            "drag_1px",
            "opposite_drags",
            "resize_162x90",
            "zoom_minus_0_1",
        ] {
            let mut session = make_session();
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.05,
                ..PoseControlConfig::default()
            })
            .unwrap();
            ctrl.set_pose(start);
            ctrl.resolve(&mut session, None).unwrap();
            ctrl.apply_intent(ControlIntent::SetFovDeg(cap));
            let first = ctrl.resolve(&mut session, Some(1.0 / 60.0)).unwrap();
            assert!(first.settling, "{case}: expected mid-settle state");

            let expected_fov = match case {
                "drag_1px" => {
                    ctrl.apply_drag(1.0, 0.0, 90.0);
                    cap
                }
                "opposite_drags" => {
                    ctrl.apply_drag(10.0, 0.0, 90.0);
                    ctrl.apply_drag(-10.0, 0.0, 90.0);
                    cap
                }
                "resize_162x90" => {
                    session.resize_preview(162, 90).unwrap();
                    session.prepare_coverage().unwrap().min(cap)
                }
                "zoom_minus_0_1" => {
                    ctrl.apply_intent(ControlIntent::DeltaFovDeg(-0.1));
                    cap - 0.1
                }
                _ => unreachable!(),
            };

            for _ in 0..300 {
                let res = ctrl.resolve(&mut session, Some(1.0 / 60.0)).unwrap();
                assert!(ctrl.is_certified(&session), "{case}");
                if !res.settling {
                    break;
                }
            }
            assert!(!ctrl.is_settling(), "{case}: failed to settle");
            assert!(
                (ctrl.current_pose().fov_degrees - expected_fov).abs() < 0.15,
                "{case}: lost remaining zoom intent ({:.4} vs expected {expected_fov:.4})",
                ctrl.current_pose().fov_degrees
            );
        }
    }

    #[test]
    fn pose_control_smoothed_yaw_routes_around_cylinder_gaps_and_handles_tiny_dt() {
        // 359 deg (1 deg gap at ±180 deg) and 270 deg cylinders: smoothed yaw interpolation
        // must route along the coverage-passable arc across 30/60/120 Hz.
        for (arc_deg, start_deg, target_deg) in [
            (359.0_f64, 160.0_f32, -90.0_f32),
            (270.0_f64, 110.0_f32, -110.0_f32),
        ] {
            for hz in [30.0_f32, 60.0, 120.0] {
                let cal = Calibration::new(
                    vec![Lens::flat(2160, 1080)],
                    Cylinder::symmetric_deg(arc_deg, 90.0),
                    Framing::default(),
                );
                let exec = CpuExecutor::new(
                    cal,
                    ViewportSize {
                        width: 2160,
                        height: 1080,
                    },
                    vec![(2160, 1080)],
                    false,
                )
                .unwrap();
                let mut session = Session::with_executor(Executor::Cpu(Box::new(exec)));
                let mut ctrl = PoseControl::new(PoseControlConfig {
                    smoothing_seconds: 0.05,
                    ..PoseControlConfig::default()
                })
                .unwrap();
                let start = RenderPose {
                    yaw: start_deg.to_radians(),
                    pitch: 0.0,
                    fov_degrees: 10.0,
                };
                ctrl.set_pose(start);
                ctrl.resolve(&mut session, None).unwrap();
                ctrl.set_target(RenderPose {
                    yaw: target_deg.to_radians(),
                    ..start
                });

                for _ in 0..400 {
                    let res = ctrl.resolve(&mut session, Some(1.0 / hz)).unwrap();
                    assert!(ctrl.is_certified(&session));
                    if !res.settling {
                        break;
                    }
                }
                assert!(
                    !ctrl.is_settling(),
                    "arc={arc_deg} {hz} Hz did not settle: {:?}",
                    ctrl.current_pose()
                );
                let err = wrap_angle(ctrl.current_pose().yaw - target_deg.to_radians()).abs();
                assert!(
                    err < 5e-3,
                    "arc={arc_deg} {hz} Hz stalled at gap: yaw={:.2} deg vs target {target_deg} deg",
                    ctrl.current_pose().yaw.to_degrees()
                );
            }
        }

        // Very small positive dt steps must not trigger false stagnation, including at
        // larger yaw magnitudes where a single tick is < 0.5 f32 ULP (e.g. yaw = 1.0 / 2.0).
        for (arc_deg, start_yaw) in [(180.0_f64, 0.0_f32), (180.0, 1.0), (360.0, 2.0)] {
            let mut session = cpu_session(arc_deg);
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.5,
                ..PoseControlConfig::default()
            })
            .unwrap();
            let start = RenderPose {
                yaw: start_yaw,
                pitch: 0.0,
                fov_degrees: 1.0,
            };
            ctrl.set_pose(start);
            ctrl.resolve(&mut session, None).unwrap();
            ctrl.apply_intent(ControlIntent::DeltaYawRad(0.0005));
            let expected_yaw = start_yaw + 0.0005;

            for tick in 0..20 {
                let res = ctrl.resolve(&mut session, Some(0.0001)).unwrap();
                assert!(
                    res.settling,
                    "arc={arc_deg} yaw={start_yaw} tick {tick} falsely settled early: {res:?}"
                );
                assert!(ctrl.is_certified(&session));
            }
            assert!(
                ctrl.current_pose().yaw > start_yaw + 1e-6,
                "arc={arc_deg} yaw={start_yaw} failed to accumulate past f32 ULP: {:?}",
                ctrl.current_pose()
            );

            // Continue at tiny dt until settled and verify full intended destination is reached.
            for _ in 0..20_000 {
                let res = ctrl.resolve(&mut session, Some(0.0001)).unwrap();
                if !res.settling {
                    break;
                }
            }
            assert!(
                !ctrl.is_settling(),
                "arc={arc_deg} yaw={start_yaw} did not settle"
            );
            assert!(
                (ctrl.current_pose().yaw - expected_yaw).abs() < 1e-4,
                "arc={arc_deg} yaw={start_yaw} stopped short: {:.6} vs {expected_yaw:.6}",
                ctrl.current_pose().yaw
            );
        }

        // Near-wall 1-pixel drag steps at (0, 0.5227, 30 deg) stay smooth across 30/60/120 Hz.
        let cal = Calibration::new(
            vec![Lens::flat(2160, 1080)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let start_wall = RenderPose {
            yaw: 0.0,
            pitch: 0.522_7,
            fov_degrees: 30.0,
        };
        for hz in [30.0_f32, 60.0, 120.0] {
            let mut prev_yaw: Option<f32> = None;
            for dy in 173..=178 {
                let exec = CpuExecutor::new(
                    cal.clone(),
                    ViewportSize {
                        width: 2160,
                        height: 1080,
                    },
                    vec![(2160, 1080)],
                    false,
                )
                .unwrap();
                let mut session = Session::with_executor(Executor::Cpu(Box::new(exec)));
                let mut ctrl = PoseControl::new(PoseControlConfig {
                    smoothing_seconds: 0.05,
                    ..PoseControlConfig::default()
                })
                .unwrap();
                ctrl.set_pose(start_wall);
                ctrl.resolve(&mut session, None).unwrap();
                ctrl.apply_drag(-78.0, dy as f32, 1080.0);
                for _ in 0..300 {
                    let res = ctrl.resolve(&mut session, Some(1.0 / hz)).unwrap();
                    if !res.settling {
                        break;
                    }
                }
                assert!(!ctrl.is_settling());
                let cur_yaw = ctrl.current_pose().yaw;
                if let Some(prev) = prev_yaw {
                    assert!(
                        (prev - cur_yaw).abs() < 0.005,
                        "smoothed {hz} Hz near-wall discontinuity at dy={dy}: prev={prev} cur={cur_yaw}"
                    );
                }
                prev_yaw = Some(cur_yaw);
            }
        }

        // Calibration/coverage shrink mid-settle while `current` is outside the new coverage
        // must refit `current` and still converge to the reachable target across all Hz.
        let shrunk_cal = Calibration::new(
            vec![Lens::flat(64, 32)],
            Cylinder::symmetric_deg(100.0, 90.0),
            Framing::default(),
        );
        for dt_opt in [
            None,
            Some(1.0 / 30.0_f32),
            Some(1.0 / 60.0),
            Some(1.0 / 120.0),
        ] {
            let mut session = cpu_session(180.0);
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.05,
                ..PoseControlConfig::default()
            })
            .unwrap();
            let start = RenderPose {
                yaw: 1.1,
                pitch: 0.0,
                fov_degrees: 20.0,
            };
            ctrl.set_pose(start);
            ctrl.resolve(&mut session, None).unwrap();
            ctrl.set_target(RenderPose { yaw: 0.0, ..start });
            if let Some(dt) = dt_opt {
                let tick1 = ctrl.resolve(&mut session, Some(dt)).unwrap();
                assert!(tick1.settling);
            }
            session
                .update_calibration_preview(shrunk_cal.clone())
                .unwrap();
            for _ in 0..400 {
                let res = ctrl.resolve(&mut session, dt_opt).unwrap();
                assert!(ctrl.is_certified(&session));
                if !res.settling {
                    break;
                }
            }
            assert!(!ctrl.is_settling(), "dt={dt_opt:?} failed to settle");
            assert!(
                ctrl.current_pose().yaw.abs() < 1e-3,
                "dt={dt_opt:?} lost reachable yaw=0 after coverage shrink: {:?}",
                ctrl.current_pose()
            );
        }

        // Large steep diagonal drag triplet (-700, 758..=760) at (0, 0.2608994, 60 deg)
        // stays continuous across Immediate and 30/60/120 Hz without collapsing yaw.
        let start_60 = RenderPose {
            yaw: 0.0,
            pitch: 0.260_899_4,
            fov_degrees: 60.0,
        };
        for dt_opt in [
            None,
            Some(1.0 / 30.0_f32),
            Some(1.0 / 60.0),
            Some(1.0 / 120.0),
        ] {
            let mut prev_yaw: Option<f32> = None;
            for dy in 758..=760 {
                let exec = CpuExecutor::new(
                    cal.clone(),
                    ViewportSize {
                        width: 2160,
                        height: 1080,
                    },
                    vec![(2160, 1080)],
                    false,
                )
                .unwrap();
                let mut session = Session::with_executor(Executor::Cpu(Box::new(exec)));
                let mut ctrl = PoseControl::new(PoseControlConfig {
                    smoothing_seconds: 0.05,
                    ..PoseControlConfig::default()
                })
                .unwrap();
                ctrl.set_pose(start_60);
                ctrl.resolve(&mut session, None).unwrap();
                ctrl.apply_drag(-700.0, dy as f32, 1080.0);
                for _ in 0..400 {
                    let res = ctrl.resolve(&mut session, dt_opt).unwrap();
                    assert!(ctrl.is_certified(&session));
                    if !res.settling {
                        break;
                    }
                }
                assert!(!ctrl.is_settling(), "dt={dt_opt:?} dy={dy} did not settle");
                let cur_yaw = ctrl.current_pose().yaw;
                assert!(
                    cur_yaw > 0.5,
                    "dt={dt_opt:?} dy={dy} collapsed tangential yaw: {cur_yaw:.5}"
                );
                if let Some(prev) = prev_yaw {
                    assert!(
                        (prev - cur_yaw).abs() < 0.02,
                        "dt={dt_opt:?} dy={dy} jumped from {prev:.5} to {cur_yaw:.5}"
                    );
                }
                prev_yaw = Some(cur_yaw);
            }
        }

        // Curved KB4 stereo boundary drag at 120 Hz with long smoothing (tau = 0.5 s)
        // must re-anchor off-chord deflections instead of abandoning ~11 deg of travel
        // on a single blocked chord tick (using the exact `tilted_kb4_stereo` KB4 fisheye rig).
        let kb4_lens = Lens::fisheye(
            3840,
            2160,
            1796.32,
            1797.22,
            1919.37,
            1063.17,
            [-0.04, 0.008, -0.001, 0.0002],
        );
        let kb4_cal = Calibration::new(
            vec![kb4_lens.clone(), kb4_lens],
            CameraRig::dual_yaw(75.0_f64.to_radians(), 0.0),
            Framing {
                tilt: 20.0_f64.to_radians(),
                roll: 4.0_f64.to_radians(),
                ..Framing::default()
            },
        );
        let kb4_start = RenderPose {
            yaw: -0.3,
            pitch: -0.255,
            fov_degrees: 55.0,
        };
        let imm_exec = CpuExecutor::new(
            kb4_cal.clone(),
            ViewportSize {
                width: 1920,
                height: 1080,
            },
            vec![(3840, 2160), (3840, 2160)],
            false,
        )
        .unwrap();
        let mut imm_session = Session::with_executor(Executor::Cpu(Box::new(imm_exec)));
        let mut imm_ctrl = PoseControl::default();
        imm_ctrl.set_pose(kb4_start);
        imm_ctrl.resolve(&mut imm_session, None).unwrap();
        imm_ctrl.apply_drag(-600.0, 0.0, 1080.0);
        let imm_yaw = imm_ctrl.resolve(&mut imm_session, None).unwrap().pose.yaw;
        assert!(
            imm_yaw > 0.25,
            "expected immediate curved stereo drag near ~0.278 rad, got {imm_yaw:.5}"
        );
        for hz in [30.0_f32, 60.0, 120.0] {
            let exec = CpuExecutor::new(
                kb4_cal.clone(),
                ViewportSize {
                    width: 1920,
                    height: 1080,
                },
                vec![(3840, 2160), (3840, 2160)],
                false,
            )
            .unwrap();
            let mut session = Session::with_executor(Executor::Cpu(Box::new(exec)));
            let mut ctrl = PoseControl::new(PoseControlConfig {
                smoothing_seconds: 0.5,
                ..PoseControlConfig::default()
            })
            .unwrap();
            ctrl.set_pose(kb4_start);
            ctrl.resolve(&mut session, None).unwrap();
            ctrl.apply_drag(-600.0, 0.0, 1080.0);
            for _ in 0..2_000 {
                let res = ctrl.resolve(&mut session, Some(1.0 / hz)).unwrap();
                assert!(ctrl.is_certified(&session));
                if !res.settling {
                    break;
                }
            }
            assert!(
                !ctrl.is_settling(),
                "{hz} Hz curved stereo drag did not settle"
            );
            let cur_yaw = ctrl.current_pose().yaw;
            assert!(
                (cur_yaw - imm_yaw).abs() < 0.015,
                "{hz} Hz curved stereo drag abandoned reachable destination: got {cur_yaw:.5}, expected ~{imm_yaw:.5}"
            );
        }
    }
}
