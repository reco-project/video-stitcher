//! Exact world-to-render rig tilt + roll correction (inverse of `view_matrix`).

use super::virtual_camera::VirtualCamera;
use nalgebra::{Unit, UnitQuaternion, Vector3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub(crate) fn rig_frame(
    cam: &VirtualCamera,
    rig_tilt: f32,
    rig_roll: f32,
) -> (Vector3<f32>, Vector3<f32>) {
    let (mut f0, mut u) = (cam.base_forward, VirtualCamera::world_up());
    if rig_tilt.abs() > 1e-6 {
        let q = UnitQuaternion::from_axis_angle(&Unit::new_normalize(cam.base_right), rig_tilt);
        f0 = q * f0;
        u = q * u;
    }
    if rig_roll.abs() > 1e-6 {
        u = UnitQuaternion::from_axis_angle(&Unit::new_normalize(f0), -rig_roll) * u;
    }
    (u, f0)
}

/// Map world-space `(yaw, pitch)` into the `(render_yaw, render_pitch)` that aims `view_matrix`
/// at that world direction on a tilted and rolled rig.
pub fn world_to_render_angles(
    cam: &VirtualCamera,
    world_yaw: f32,
    world_pitch: f32,
    rig_tilt: f32,
    rig_roll: f32,
) -> (f32, f32) {
    if rig_tilt.abs() < 1e-6 && rig_roll.abs() < 1e-6 {
        return (world_yaw, world_pitch);
    }
    let d = cam.yaw_pitch_to_direction(world_yaw, world_pitch);
    let (u, f0) = rig_frame(cam, rig_tilt, rig_roll);
    let br = cam.base_right;
    let a = d.dot(&br) - u.dot(&br) * d.dot(&u);
    let b = d.dot(&u.cross(&br));
    let c = u.dot(&br) * d.dot(&u);
    let r = (a * a + b * b).sqrt();
    if r < 1e-9 {
        return (
            world_yaw,
            if d.dot(&u) >= 0.0 {
                FRAC_PI_2
            } else {
                -FRAC_PI_2
            },
        );
    }
    let (phi, delta) = (b.atan2(a), (-c / r).clamp(-1.0, 1.0).acos());
    let mut best = (f32::NEG_INFINITY, 0.0_f32, 0.0_f32);
    for yaw in [phi + delta, phi - delta] {
        let q = UnitQuaternion::from_axis_angle(&Unit::new_normalize(u), yaw);
        let g = q * f0;
        let along = g.dot(&d);
        if along > best.0 {
            best = (along, yaw, g.cross(&d).dot(&(q * br)).atan2(along));
        }
    }
    ((best.1 + PI).rem_euclid(TAU) - PI, best.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_to_render_inverts_view_matrix_and_handles_tilt_roll_identities() {
        use crate::geometry::matrices::view_matrix;
        let cam = VirtualCamera::new(&[1.0, 0.0, 1.0], &[-1.0, 0.0, -1.0]);
        let (ry, rp) = world_to_render_angles(&cam, 0.3, -0.1, 0.0, 0.0);
        assert!((ry - 0.3).abs() < 1e-6 && (rp + 0.1).abs() < 1e-6);
        let (ry0, rp0) = world_to_render_angles(&cam, 0.0, 0.0, 0.2, 0.0);
        assert!(ry0.abs() < 1e-5 && (rp0 + 0.2).abs() < 1e-4);
        for (pos, fwd) in [
            ([1.0_f32, 0.0, 1.0], [-1.0, 0.0, -1.0]),
            ([0.0; 3], [0.0, 0.0, -1.0]),
        ] {
            let cam = VirtualCamera::new(&pos, &fwd);
            for (tilt, roll) in [
                (0.0_f32, 0.0_f32),
                (0.33, 0.0),
                (0.0, 0.12),
                (0.33, 0.12),
                (0.26, -0.1),
            ] {
                for wy in [-0.88_f32, 0.0, 0.88] {
                    for wp in [-0.33_f32, 0.0, 0.33] {
                        let (ry, rp) = world_to_render_angles(&cam, wy, wp, tilt, roll);
                        let dir = cam.yaw_pitch_to_direction(wy, wp);
                        let c = view_matrix(&cam, ry, rp, tilt, roll)
                            * nalgebra::Vector4::new(
                                pos[0] + dir.x,
                                pos[1] + dir.y,
                                pos[2] + dir.z,
                                1.0,
                            );
                        assert!((c.x * c.x + c.y * c.y).sqrt().atan2(-c.z).abs() < 5e-4);
                    }
                }
            }
        }
    }
}
