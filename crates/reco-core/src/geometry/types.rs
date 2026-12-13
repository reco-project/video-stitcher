//! World-reference and render-space view poses, angular directions, and camera indices.

/// Requested view in the virtual camera's world-reference frame (before rig tilt/roll).
///
/// ```compile_fail
/// use reco_core::{Session, geometry::RenderPose};
/// fn advance(session: &mut Session) {
///     let _ = session.advance_pose(RenderPose::default(), 0, 1.0 / 30.0);
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WorldPose {
    /// Horizontal angle in radians relative to reference forward.
    pub yaw: f32,
    /// Elevation in radians above the world-reference horizontal plane.
    pub pitch: f32,
    /// Vertical field of view in degrees.
    pub fov_degrees: f32,
}

impl Default for WorldPose {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 75.0,
        }
    }
}

/// View expressed in rig-adjusted render-space yaw/pitch coordinates.
///
/// ```compile_fail
/// use reco_core::{Session, geometry::WorldPose};
/// fn constrain(session: &mut Session) {
///     let _ = session.constrain_render_pose(WorldPose::default(), WorldPose::default());
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RenderPose {
    /// Yaw in radians around the rig-adjusted yaw axis.
    pub yaw: f32,
    /// Pitch in radians around the pitch axis after yaw.
    pub pitch: f32,
    /// Vertical field of view in degrees (clamped to `[1, 179]` on render).
    pub fov_degrees: f32,
}

impl RenderPose {
    /// Vertical FOV clamped to `[1, 179]` degrees for matrix/frustum construction.
    pub fn render_fov(&self) -> f32 {
        self.fov_degrees.clamp(1.0, 179.0)
    }
}

impl Default for RenderPose {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 75.0,
        }
    }
}

/// World-reference angular direction without zoom (before rig tilt/roll).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct YawPitch {
    /// Horizontal angle in radians.
    pub yaw: f32,
    /// Vertical angle in radians; positive looks up.
    pub pitch: f32,
}

/// Index into `calibration.lenses` in projection order.
pub type CameraIndex = usize;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_coordinate_types_preserve_serialized_fields() {
        let v = serde_json::json!({"yaw": 0.25, "pitch": -0.5, "fov_degrees": 60.0});
        let (w, r): (WorldPose, RenderPose) = (
            serde_json::from_value(v.clone()).unwrap(),
            serde_json::from_value(v.clone()).unwrap(),
        );
        assert_eq!(
            (
                serde_json::to_value(w).unwrap(),
                serde_json::to_value(r).unwrap()
            ),
            (v.clone(), v)
        );
    }
}
