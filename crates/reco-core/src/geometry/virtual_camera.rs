//! Virtual camera basis for yaw/pitch decomposition.

use crate::geometry::YawPitch;
use nalgebra::{Point3, Vector3};

/// Virtual camera position and horizontal reference orientation (before rig tilt/roll).
#[derive(Debug, Clone, Copy)]
pub struct VirtualCamera {
    pub(crate) eye: Point3<f32>,
    pub(crate) base_forward: Vector3<f32>,
    pub(crate) base_right: Vector3<f32>,
}

impl VirtualCamera {
    /// Constant world up axis (`+Y`).
    pub fn world_up() -> Vector3<f32> {
        Vector3::new(0.0, 1.0, 0.0)
    }

    pub(crate) fn new(pos: &[f32; 3], forward: &[f32; 3]) -> Self {
        let base_forward = Vector3::new(forward[0], forward[1], forward[2]).normalize();
        let base_right = base_forward.cross(&Self::world_up()).normalize();
        Self {
            eye: Point3::new(pos[0], pos[1], pos[2]),
            base_forward,
            base_right,
        }
    }

    /// Decompose a world-space direction into yaw/pitch relative to `base_forward`.
    pub fn direction_to_yaw_pitch(&self, dir: &Vector3<f32>) -> YawPitch {
        let pitch = dir.y.clamp(-1.0, 1.0).asin();
        let horiz = Vector3::new(dir.x, 0.0, dir.z);
        let len = horiz.norm();
        let yaw = if len > 1e-6 {
            let h = horiz / len;
            (-h.dot(&self.base_right)).atan2(h.dot(&self.base_forward).clamp(-1.0, 1.0))
        } else {
            0.0
        };
        YawPitch { yaw, pitch }
    }

    /// Exact inverse of [`Self::direction_to_yaw_pitch`] for `pitch` in `(-pi/2, pi/2)`.
    pub fn yaw_pitch_to_direction(&self, yaw: f32, pitch: f32) -> Vector3<f32> {
        let cp = pitch.cos();
        let h = self.base_forward * (cp * yaw.cos()) - self.base_right * (cp * yaw.sin());
        Vector3::new(h.x, pitch.sin(), h.z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basis_uses_explicit_forward_independent_of_position() {
        let a = VirtualCamera::new(&[0.0; 3], &[0.0, 0.0, -2.0]);
        let b = VirtualCamera::new(&[2.0, 3.0, 4.0], &[0.0, 0.0, -2.0]);
        assert!(a.base_forward == b.base_forward && a.base_right == b.base_right && a.eye != b.eye);
        for d in [0.01, 0.5, 2.0] {
            let cam = VirtualCamera::new(&[d, 0.0, d], &[-d, 0.0, -d]);
            let fwd = (Point3::origin() - cam.eye).normalize();
            assert_eq!(
                (cam.base_forward, cam.base_right),
                (fwd, fwd.cross(&VirtualCamera::world_up()).normalize())
            );
        }
    }
}
