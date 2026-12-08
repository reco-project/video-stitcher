//! Direct render-space viewport pose control shared by interactive consumers.
//!
//! Consumers supply pixel drags, wheel ticks, or [`ControlIntent`] commands to
//! update a pending render-space target. Call [`PoseControl::constrain`] (or
//! [`PoseControl::constrain_preview`] for non-blocking preview) before
//! rendering to accept the target through [`StitchCore`] coverage. Successful
//! acceptance replaces both pending and accepted poses so blocked motion does
//! not accumulate when releasing or reversing a drag. Automatic tracking and
//! its timing belong to [`StitchCore`].

use crate::core::{StitchCore, types::StitchCoreError};
use crate::geometry::RenderPose;

/// A viewport control command.
///
/// Pan deltas are render-space radians; FOV values are vertical degrees.
/// Native key bindings and directional conventions belong to consumers.
/// Serialization uses a flat `action` tag and `value` payload for numeric
/// commands.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "action", content = "value", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ControlIntent {
    /// Adjust yaw by a signed angle in radians.
    DeltaYawRad(f32),
    /// Adjust pitch by a signed angle in radians.
    DeltaPitchRad(f32),
    /// Set vertical FOV in degrees, bounded by the control's zoom limits.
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
    /// Nonnegative FOV degrees per wheel tick. Positive ticks zoom in;
    /// fractional ticks are supported.
    pub wheel_fov_step_degrees: f32,
    /// Minimum requested vertical FOV in degrees, within `[1, 179]`.
    pub fov_min_degrees: f32,
    /// Maximum requested vertical FOV in degrees, within `[fov_min_degrees, 179]`.
    /// Coverage may impose a lower limit without changing this setting.
    pub fov_max_degrees: f32,
    /// Reverse horizontal drag direction. When `false`, positive pixel deltas
    /// decrease yaw.
    pub invert_drag_x: bool,
    /// Reverse vertical drag direction. When `false`, positive pixel deltas
    /// increase pitch.
    pub invert_drag_y: bool,
    /// Nonnegative vertical FOV degrees per keyboard zoom command.
    pub hotkey_fov_step_degrees: f32,
    /// Finite render-space resting pose whose FOV is within the configured
    /// zoom limits. Recreate controls when the calibrated rest direction
    /// changes.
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
///
/// Input methods ignore non-finite values and overflowing results without
/// partial mutation. Successful coverage acceptance replaces both poses;
/// failure preserves both for inspection or replacement.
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
    pub fn new(config: PoseControlConfig) -> Result<Self, InvalidControlConfig> {
        if !config.fov_min_degrees.is_finite()
            || !config.fov_max_degrees.is_finite()
            || !(1.0..=179.0).contains(&config.fov_min_degrees)
            || !(config.fov_min_degrees..=179.0).contains(&config.fov_max_degrees)
        {
            return Err(InvalidControlConfig(
                "zoom bounds must satisfy 1 <= min <= max <= 179",
            ));
        }
        if [
            config.wheel_fov_step_degrees,
            config.hotkey_fov_step_degrees,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(InvalidControlConfig(
                "zoom sensitivities must be finite and nonnegative",
            ));
        }
        if !finite_pose(config.rest_pose)
            || !(config.fov_min_degrees..=config.fov_max_degrees)
                .contains(&config.rest_pose.fov_degrees)
        {
            return Err(InvalidControlConfig(
                "rest pose must be finite with FOV within zoom bounds",
            ));
        }
        Ok(Self {
            target: config.rest_pose,
            current: config.rest_pose,
            config,
        })
    }

    /// Apply pixel deltas using accepted FOV and displayed image height (not
    /// source dimensions). Invalid dimensions or deltas leave the target
    /// unchanged.
    pub fn apply_drag(&mut self, dx_pixels: f32, dy_pixels: f32, viewport_height: f32) {
        if !viewport_height.is_finite()
            || viewport_height <= 0.0
            || !dx_pixels.is_finite()
            || !dy_pixels.is_finite()
        {
            return;
        }
        let scale = 2.0 * (self.current.fov_degrees.to_radians() * 0.5).tan() / viewport_height;
        let dx = if self.config.invert_drag_x {
            dx_pixels
        } else {
            -dx_pixels
        };
        let dy = if self.config.invert_drag_y {
            -dy_pixels
        } else {
            dy_pixels
        };
        self.set_target(RenderPose {
            yaw: self.target.yaw + dx * scale,
            pitch: self.target.pitch + dy * scale,
            ..self.target
        });
    }

    /// Apply wheel ticks; positive values narrow FOV.
    pub fn apply_wheel(&mut self, ticks: f32) {
        self.set_target_fov(self.target.fov_degrees - ticks * self.config.wheel_fov_step_degrees);
    }

    /// Apply a command to pending input without advancing motion or rendering.
    pub fn apply_intent(&mut self, intent: ControlIntent) {
        match intent {
            ControlIntent::DeltaYawRad(delta) => self.set_target(RenderPose {
                yaw: self.target.yaw + delta,
                ..self.target
            }),
            ControlIntent::DeltaPitchRad(delta) => self.set_target(RenderPose {
                pitch: self.target.pitch + delta,
                ..self.target
            }),
            ControlIntent::SetFovDeg(fov) => self.set_target_fov(fov),
            ControlIntent::DeltaFovDeg(delta) => {
                self.set_target_fov(self.target.fov_degrees + delta)
            }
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
    /// Non-finite components reject the entire update.
    pub fn set_target(&mut self, mut pose: RenderPose) {
        if finite_pose(pose) {
            pose.fov_degrees = pose
                .fov_degrees
                .clamp(self.config.fov_min_degrees, self.config.fov_max_degrees);
            self.target = pose;
        }
    }

    /// Set a finite requested FOV in degrees, bounded by configured zoom limits.
    pub fn set_target_fov(&mut self, fov: f32) {
        self.set_target(RenderPose {
            fov_degrees: fov,
            ..self.target
        });
    }

    /// Fit pending input through coverage and accept the result.
    ///
    /// Errors preserve both poses. Call before rendering and after geometry
    /// changes; do not orient the result again.
    pub fn constrain(&mut self, core: &mut StitchCore) -> Result<(), StitchCoreError> {
        let accepted = core.constrain_render_pose(self.current, self.target)?;
        self.set_pose(accepted);
        Ok(())
    }

    /// Accept interactive input, including preview recording, allowing black
    /// edges while core prepares coverage. Offline export and automatic
    /// tracking require strict coverage resolution via [`Self::constrain`].
    pub fn constrain_preview(&mut self, core: &mut StitchCore) -> Result<(), StitchCoreError> {
        let accepted = core.constrain_preview_pose(self.current, self.target)?;
        self.set_pose(accepted);
        Ok(())
    }

    /// Replace current and target after a coordinate-frame change.
    ///
    /// Accepts finite poses with FOV in `[1, 179]`, including coverage results
    /// below the requested zoom minimum. Does not validate coverage or change
    /// the reset pose; constrain before rendering.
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

fn finite_pose(pose: RenderPose) -> bool {
    pose.yaw.is_finite() && pose.pitch.is_finite() && pose.fov_degrees.is_finite()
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

    fn cpu_core(arc_deg: f64) -> StitchCore {
        let cal = Calibration::new(
            vec![Lens::flat(64, 32)],
            Cylinder {
                radius: 20.0,
                arc_deg,
                surface_height: None,
            },
            Framing {
                axis_offset: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let source_sizes = vec![(64, 32); cal.projection.camera_count()];
        let executor = CpuExecutor::new(
            cal,
            ViewportSize {
                width: 64,
                height: 32,
            },
            source_sizes,
            false,
        )
        .unwrap();
        StitchCore::new(Executor::Cpu(Box::new(executor))).unwrap()
    }

    #[test]
    fn config_validation_rejects_invalid_bounds_and_accepts_extremes() {
        let default = PoseControlConfig::default();
        let invalid = [
            PoseControlConfig {
                fov_min_degrees: 0.0,
                ..default
            },
            PoseControlConfig {
                fov_max_degrees: 180.0,
                ..default
            },
            PoseControlConfig {
                fov_min_degrees: 100.0,
                fov_max_degrees: 99.0,
                ..default
            },
            PoseControlConfig {
                fov_min_degrees: 80.0, // default rest_pose.fov_degrees is 75
                ..default
            },
            PoseControlConfig {
                wheel_fov_step_degrees: -1.0,
                ..default
            },
            PoseControlConfig {
                hotkey_fov_step_degrees: f32::NAN,
                ..default
            },
            PoseControlConfig {
                rest_pose: RenderPose {
                    yaw: f32::INFINITY,
                    ..default.rest_pose
                },
                ..default
            },
        ];
        for cfg in invalid {
            assert!(PoseControl::new(cfg).is_err());
        }

        for fov in [1.0, 179.0] {
            let cfg = PoseControlConfig {
                fov_min_degrees: fov,
                fov_max_degrees: fov,
                wheel_fov_step_degrees: 0.0,
                hotkey_fov_step_degrees: 0.0,
                rest_pose: RenderPose {
                    fov_degrees: fov,
                    ..default.rest_pose
                },
                ..default
            };
            assert!(PoseControl::new(cfg).is_ok());
        }
    }

    #[test]
    fn inputs_accumulate_on_target_and_respect_drag_scale_and_inversions() {
        let mut control = PoseControl::default();
        let rest = control.current_pose();

        control.apply_intent(ControlIntent::DeltaYawRad(0.05));
        control.apply_intent(ControlIntent::DeltaPitchRad(-0.02));
        control.apply_wheel(0.5);
        assert_eq!(control.current_pose(), rest);
        assert_eq!(control.target_pose().yaw, 0.05);
        assert_eq!(control.target_pose().pitch, -0.02);
        assert_eq!(control.target_pose().fov_degrees, rest.fov_degrees - 1.5);

        control.apply_intent(ControlIntent::ZoomIn);
        assert_eq!(control.target_pose().fov_degrees, rest.fov_degrees - 6.5);
        control.apply_intent(ControlIntent::ZoomOut);
        assert_eq!(control.target_pose().fov_degrees, rest.fov_degrees - 1.5);
        control.apply_intent(ControlIntent::DeltaFovDeg(-4.0));
        assert_eq!(control.target_pose().fov_degrees, rest.fov_degrees - 5.5);
        control.apply_intent(ControlIntent::SetFovDeg(-10.0));
        assert_eq!(control.target_pose().fov_degrees, 1.0);
        control.apply_intent(ControlIntent::SetFovDeg(250.0));
        assert_eq!(control.target_pose().fov_degrees, 150.0);
        control.apply_intent(ControlIntent::Reset);
        assert_eq!(control.target_pose(), rest);

        // Drag uses accepted (not pending) FOV and exact perspective tangent scale.
        control.set_target_fov(30.0);
        let accepted_fov = control.current_fov_deg();
        assert_ne!(accepted_fov, control.target_pose().fov_degrees);
        control.apply_drag(100.0, 0.0, 600.0);
        let expected_yaw = -2.0 * (accepted_fov.to_radians() * 0.5).tan() * 100.0 / 600.0;
        assert!((control.target_pose().yaw - expected_yaw).abs() < 1e-5);

        // Perspective drag scale invariance across all axis-inversion combinations.
        for (invert_x, invert_y) in [(false, false), (true, false), (false, true), (true, true)] {
            let cfg = PoseControlConfig {
                invert_drag_x: invert_x,
                invert_drag_y: invert_y,
                ..Default::default()
            };
            let mut small = PoseControl::new(cfg).unwrap();
            let mut large = PoseControl::new(cfg).unwrap();
            small.apply_drag(30.0, 20.0, 300.0);
            large.apply_drag(60.0, 40.0, 600.0);
            assert_eq!(small.target_pose(), large.target_pose());
            assert_eq!(small.target_pose().yaw > 0.0, invert_x);
            assert_eq!(small.target_pose().pitch < 0.0, invert_y);
        }
    }

    #[test]
    fn non_finite_and_overflowing_inputs_leave_poses_unchanged() {
        let mut control = PoseControl::default();
        let initial = control.current_pose();

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            control.apply_wheel(bad);
            control.apply_drag(bad, 1.0, 600.0);
            control.apply_drag(1.0, 1.0, bad);
            control.apply_intent(ControlIntent::DeltaYawRad(bad));
            control.apply_intent(ControlIntent::DeltaPitchRad(bad));
            control.apply_intent(ControlIntent::DeltaFovDeg(bad));
            control.apply_intent(ControlIntent::SetFovDeg(bad));
            control.set_pose(RenderPose {
                fov_degrees: bad,
                ..initial
            });
            assert_eq!(control.target_pose(), initial);
            assert_eq!(control.current_pose(), initial);
        }

        // Invalid viewport height and overflowing finite deltas.
        control.apply_drag(10.0, 10.0, 0.0);
        control.apply_drag(10.0, 10.0, -5.0);
        control.apply_wheel(f32::MAX);
        control.apply_drag(f32::MAX, 1.0, f32::MIN_POSITIVE);
        assert_eq!(control.target_pose(), initial);

        let extreme = RenderPose {
            yaw: f32::MAX,
            pitch: f32::MAX,
            ..initial
        };
        control.set_target(extreme);
        control.apply_intent(ControlIntent::DeltaYawRad(f32::MAX));
        control.apply_intent(ControlIntent::DeltaPitchRad(f32::MAX));
        assert_eq!(control.target_pose(), extreme);
    }

    #[test]
    fn set_pose_allows_coverage_fitted_fov_below_requested_minimum() {
        let mut control = PoseControl::new(PoseControlConfig {
            fov_min_degrees: 30.0,
            ..Default::default()
        })
        .unwrap();
        let fitted = RenderPose {
            fov_degrees: 12.0,
            ..RenderPose::default()
        };
        control.set_pose(fitted);
        assert_eq!(control.current_pose(), fitted);
        assert_eq!(control.target_pose(), fitted);

        for out_of_range in [0.0, 180.0] {
            control.set_pose(RenderPose {
                fov_degrees: out_of_range,
                ..fitted
            });
            assert_eq!(control.current_pose(), fitted);
        }
    }

    #[test]
    fn constrain_accepts_coverage_discards_blocked_delta_and_preserves_on_error() {
        // Unconstrained acceptance preserves large reversals without inertia.
        let mut unconstrained = cpu_core(180.0);
        unconstrained.set_constrained_look(false);
        let mut control = PoseControl::default();
        let target = RenderPose {
            yaw: -2.9,
            pitch: 0.25,
            fov_degrees: 37.5,
        };
        control.set_target(target);
        control.constrain(&mut unconstrained).unwrap();
        assert_eq!(control.current_pose(), target);
        assert_eq!(control.target_pose(), target);

        // Constrained acceptance clamps blocked motion and clears excess delta.
        let mut constrained = cpu_core(180.0);
        let mut control = PoseControl::default();
        control.set_target(RenderPose {
            yaw: 2.0,
            pitch: 0.0,
            fov_degrees: 40.0,
        });
        control.constrain(&mut constrained).unwrap();
        let accepted = control.current_pose();
        assert!(accepted.yaw < 2.0);
        assert_eq!(accepted, control.target_pose());
        control.constrain(&mut constrained).unwrap();
        assert_eq!(control.current_pose(), accepted);
        control.apply_intent(ControlIntent::DeltaYawRad(-0.05));
        control.constrain(&mut constrained).unwrap();
        assert!(control.current_pose().yaw < accepted.yaw);

        // Preview acceptance updates both current and target poses.
        let preview_target = RenderPose {
            yaw: 0.1,
            pitch: -0.05,
            fov_degrees: 50.0,
        };
        control.set_target(preview_target);
        control.constrain_preview(&mut unconstrained).unwrap();
        assert_eq!(control.current_pose(), preview_target);
        assert_eq!(control.target_pose(), preview_target);

        // Failed coverage preserves both current and target poses.
        let mut degenerate = cpu_core(0.001);
        let mut control = PoseControl::default();
        control.apply_intent(ControlIntent::DeltaYawRad(0.1));
        let before = (control.current_pose(), control.target_pose());
        assert!(control.constrain(&mut degenerate).is_err());
        assert_eq!((control.current_pose(), control.target_pose()), before);
    }

    #[test]
    fn control_intent_serializes_with_flat_action_tag() {
        let variants = [
            ControlIntent::DeltaYawRad(0.5),
            ControlIntent::DeltaPitchRad(-0.2),
            ControlIntent::DeltaFovDeg(-3.0),
            ControlIntent::SetFovDeg(60.0),
            ControlIntent::ZoomIn,
            ControlIntent::ZoomOut,
            ControlIntent::Reset,
        ];
        for intent in variants {
            let value = serde_json::to_value(intent).unwrap();
            assert!(value.get("action").is_some());
            assert_eq!(
                serde_json::from_value::<ControlIntent>(value).unwrap(),
                intent
            );
        }
        assert_eq!(
            serde_json::to_value(ControlIntent::DeltaYawRad(0.5)).unwrap(),
            serde_json::json!({"action": "delta_yaw_rad", "value": 0.5})
        );
        assert!(
            serde_json::from_str::<ControlIntent>(r#"{"kind":"pose","data":{"action":"reset"}}"#)
                .is_err()
        );
        fn assert_send_clone<T: Send + Clone>() {}
        assert_send_clone::<PoseControl>();
        assert_send_clone::<ControlIntent>();
    }
}
