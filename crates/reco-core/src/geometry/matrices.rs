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
        // Cover both projection conventions and a camera that does not face the origin.
        for (camera_position, forward) in [
            ([0.24, 0.0, 0.24], [-0.24, 0.0, -0.24]),
            ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
            ([2.0, 3.0, 4.0], [1.0, 0.0, 0.0]),
        ] {
            let camera = VirtualCamera::new(&camera_position, &forward);
            let yaw_steps = [-1.0_f32, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0];
            let pitch_steps = [-0.6_f32, -0.2, 0.0, 0.2, 0.6];

            for &yaw in &yaw_steps {
                for &pitch in &pitch_steps {
                    let dir = camera.yaw_pitch_to_direction(yaw, pitch);
                    let pos = camera.direction_to_yaw_pitch(&dir);

                    let view = view_matrix(&camera, pos.yaw, pos.pitch, 0.0, 0.0);

                    // A point at eye + dir (unit step along the direction)
                    // must land on camera-space -Z at distance 1.
                    let target = nalgebra::Vector4::new(
                        camera_position[0] + dir.x,
                        camera_position[1] + dir.y,
                        camera_position[2] + dir.z,
                        1.0,
                    );
                    let cam = view * target;

                    assert!(
                        cam.x.abs() < 1e-4,
                        "x should be zero (on camera forward axis), got {} at yaw={yaw} pitch={pitch}",
                        cam.x
                    );
                    assert!(
                        cam.y.abs() < 1e-4,
                        "y should be zero (on camera forward axis), got {} at yaw={yaw} pitch={pitch}",
                        cam.y
                    );
                    assert!(
                        (cam.z + 1.0).abs() < 1e-4,
                        "z should be -1 (camera looks down -Z), got {} at yaw={yaw} pitch={pitch}",
                        cam.z
                    );
                }
            }
        }
    }
}
