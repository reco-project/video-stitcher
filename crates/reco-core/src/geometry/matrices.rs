//! Virtual-camera matrices and clip constants (wgpu-free).
//!
//! The rasterization-side half of the geometry leaf: the view matrix the
//! render pose feeds, the projection-space correction, and the clip
//! planes - shared verbatim by the GPU pipeline and the CPU inverse maps
//! so the two executors agree by construction.

use nalgebra::{Matrix4, UnitQuaternion};

use super::VirtualCamera;

/// Near clipping plane for the perspective projection.
pub const NEAR_PLANE: f32 = 0.01;
/// Far clipping plane for the perspective projection.
pub const FAR_PLANE: f32 = 5.0;

/// Build the view matrix for the virtual camera.
///
/// Uses the camera's explicit position and reference orientation. Rig tilt/roll orient the pan frame; yaw rotates around its up axis and pitch around the yaw-rotated reference right axis.
pub fn view_matrix(
    cam: &VirtualCamera,
    yaw: f32,
    pitch: f32,
    rig_tilt: f32,
    rig_roll: f32,
) -> Matrix4<f32> {
    // One basis for the whole crate: the tilted+rolled reference frame
    // comes from the same rig_frame the pose inverse and the viewport-roll
    // margin computation use, so the three can never drift. The
    // world_to_render_angles round-trip test locks the pair together.
    let eye = cam.eye;
    let (up_frame, rest_forward) = super::rig_correction::rig_frame(cam, rig_tilt, rig_roll);

    // Yaw rotates around the (tilted+rolled) up axis; pitch around the
    // yaw-rotated right axis.
    let yaw_q = UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(up_frame), yaw);
    let right = yaw_q * cam.base_right;
    let pitch_q = UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(right), pitch);
    let rotation = pitch_q * yaw_q;
    let forward = rotation * rest_forward;
    let up = rotation * up_frame;
    let target = eye + forward;
    nalgebra::Isometry3::look_at_rh(&eye, &target, &up).to_homogeneous()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::VirtualCamera;

    #[test]
    fn view_matrix_self_consistent_with_direction_to_yaw_pitch() {
        for (pos, fwd) in [
            ([0.24, 0.0, 0.24], [-0.24, 0.0, -0.24]),
            ([0.0; 3], [0.0, 0.0, -1.0]),
            ([2.0, 3.0, 4.0], [1.0, 0.0, 0.0]),
        ] {
            let camera = VirtualCamera::new(&pos, &fwd);
            for yaw in [-1.0_f32, -0.1, 0.0, 0.5, 1.0] {
                for pitch in [-0.6_f32, 0.0, 0.6] {
                    let dir = camera.yaw_pitch_to_direction(yaw, pitch);
                    let yp = camera.direction_to_yaw_pitch(&dir);
                    let c = view_matrix(&camera, yp.yaw, yp.pitch, 0.0, 0.0)
                        * nalgebra::Vector4::new(
                            pos[0] + dir.x,
                            pos[1] + dir.y,
                            pos[2] + dir.z,
                            1.0,
                        );
                    assert!(c.x.abs() < 1e-4 && c.y.abs() < 1e-4 && (c.z + 1.0).abs() < 1e-4);
                }
            }
        }
    }
}
