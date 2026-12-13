//! Direct render-space viewport pose control shared by interactive consumers.

use crate::geometry::RenderPose;
use crate::session::{Session, SessionError};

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

/// Invalid zoom bounds, sensitivity, or resting pose in [`PoseControlConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidControlConfig(&'static str);

impl std::fmt::Display for InvalidControlConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for InvalidControlConfig {}

/// Zoom limits, sensitivities, axis directions, and render-space reset pose.
#[derive(Debug, Clone, Copy)]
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
        }
    }
}

/// Pending render-space input and the last accepted viewport pose.
#[derive(Debug, Clone)]
pub struct PoseControl {
    target: RenderPose,
    current: RenderPose,
    config: PoseControlConfig,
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
        })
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
            ControlIntent::Reset => self.target = self.config.rest_pose,
        }
    }

    /// Replace pending input, clamping finite FOV to configured limits.
    pub fn set_target(&mut self, mut pose: RenderPose) {
        if finite_pose(pose) {
            pose.fov_degrees = pose
                .fov_degrees
                .clamp(self.config.fov_min_degrees, self.config.fov_max_degrees);
            self.target = pose;
        }
    }

    fn set_target_fov(&mut self, fov: f32) {
        self.set_target(RenderPose {
            fov_degrees: fov,
            ..self.target
        });
    }

    /// Fit pending input through [`Session`] coverage and accept the result.
    pub fn constrain(&mut self, session: &mut Session) -> Result<(), SessionError> {
        let accepted = session.constrain_render_pose(self.current, self.target)?;
        self.set_pose(accepted);
        Ok(())
    }

    /// Replace current and target after a coordinate-frame change (FOV in `[1, 179]`).
    pub fn set_pose(&mut self, accepted: RenderPose) {
        if finite_pose(accepted) && (1.0..=179.0).contains(&accepted.fov_degrees) {
            self.target = accepted;
            self.current = accepted;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        calibration::{Calibration, Framing, Lens},
        projection::Cylinder,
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
        ctrl.apply_intent(ControlIntent::Reset);
        ctrl.apply_intent(ControlIntent::DeltaYawRad(5.0));
        ctrl.constrain(&mut session).unwrap();
        assert!(ctrl.target_pose() == ctrl.current_pose() && ctrl.current_pose().yaw < 5.0);

        let mut bad_session = cpu_session(1.0);
        let saved = ctrl.current_pose();
        ctrl.apply_intent(ControlIntent::DeltaYawRad(0.1));
        assert!(ctrl.constrain(&mut bad_session).is_err() && ctrl.current_pose() == saved);
    }
}
