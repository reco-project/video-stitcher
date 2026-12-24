//! `CameraRig` (`SO(3)`): arbitrary `N >= 1` concentric camera rig on `S²`.
//!
//! Replaces the legacy locked-90° `LShape` two-plane proxy with pure 3D
//! rotations (`R_rig2cam[i] ∈ SO(3)`). Every camera's sensor plane stays
//! strictly perpendicular to its optical axis at any rig angle (`55°`, `75°`,
//! `90°`, `3-cam` fans, `4-cam` rings, or `2×2` vertically stacked grids), and
//! `N = 1` unifies single-camera lenses under the exact same code path.
//!
//! ## Coordinate Convention
//!
//! - Rig & World frames: `+X` right, `+Y` up, `-Z` forward.
//! - Camera `i` optical frame: `+X` right (`+u`), `+Y` up (`-v`), `-Z` forward
//!   (optical axis). A camera with `rotation = [0, 0, 0]` looks straight ahead.
//! - Per-frame composition:
//!   `R_world2cam[i](t) = R_rig2cam[i] * R_world2rig(t)`
//!   where `R_world2rig(t)` folds static [`Framing`] (`yaw, tilt, roll`) plus
//!   optional per-frame stabilization (`R_stab(t)`).

use nalgebra::{Matrix3, Vector3};
use serde::{Deserialize, Serialize};

use crate::calibration::{CalibrationError, Framing, Lens, expect_finite, expect_in_range};
use crate::lens::kb4;
use crate::projection::spherical_map::{matrix_to_rodrigues, rodrigues_matrix};

/// Maximum cameras supported natively in the single-pass GPU shader uniform array.
/// Covers 1-cam, 2-cam dual, 3-cam wide fan, 4-cam ring, and 2×2 stacked grids.
/// CPU evaluation supports any `N >= 1`.
pub const MAX_GPU_CAMERAS: usize = 4;

/// Default angular smoothstep feather half-band (radians, ~1.7°) around Voronoi seams.
pub const DEFAULT_RIG_BLEND_WIDTH_RAD: f32 = 0.03;

/// Valid range for per-camera angular Voronoi bias (`±SEAM_OFFSET_RANGE`).
pub const SEAM_BIAS_RANGE_RAD: std::ops::RangeInclusive<f64> =
    -(super::SEAM_OFFSET_RANGE as f64)..=(super::SEAM_OFFSET_RANGE as f64);

/// One camera's placement inside a [`CameraRig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RigCamera {
    /// Axis-angle Rodrigues vector `R_rig2cam` (radians) mapping rig-frame rays
    /// into this camera's optical frame (`+X` right, `+Y` up, `-Z` forward).
    pub rotation: [f64; 3],
    /// Weighted angular Voronoi seam bias in radians (`0.0` = centered midpoint;
    /// positive expands this camera's angular ownership toward its neighbors).
    #[serde(default)]
    pub seam_bias_rad: f64,
}

impl Default for RigCamera {
    fn default() -> Self {
        Self {
            rotation: [0.0; 3],
            seam_bias_rad: 0.0,
        }
    }
}

impl RigCamera {
    /// Construct a Rodrigues vector `R_rig2cam = Rz(roll) * Rx(-pitch) * Ry(yaw)` in SO(3).
    ///
    /// Because `Rz(roll)` fixes the optical axis `(0, 0, -1)`, `optical_axis_rig()`
    /// equals `Ry(-yaw) * Rx(pitch) * (0, 0, -1)`, so `axis_yaw_rad() == yaw` and
    /// `axis_pitch_rad() == pitch` cleanly for both upright (`roll ≈ 0`) and
    /// inverted (`roll ≈ π`) mounts.
    pub fn rodrigues_from_angles(pitch: f64, yaw: f64, roll: f64) -> [f64; 3] {
        let r = rodrigues_matrix([0.0, 0.0, roll])
            * rodrigues_matrix([-pitch, 0.0, 0.0])
            * rodrigues_matrix([0.0, yaw, 0.0]);
        matrix_to_rodrigues(&r)
    }

    /// Rotation matrix `R_rig2cam` mapping rig-space rays to this camera's optical frame.
    #[inline]
    pub fn r_rig_to_cam(&self) -> Matrix3<f64> {
        rodrigues_matrix(self.rotation)
    }

    /// Unit optical axis of this camera expressed in rig space (`R_rig2cam^T * (0, 0, -1)`).
    #[inline]
    pub(crate) fn optical_axis_rig(&self) -> Vector3<f64> {
        self.r_rig_to_cam().transpose() * Vector3::new(0.0, 0.0, -1.0)
    }

    /// Unit sensor up-vector (`+Y_cam`) expressed in rig space (`R_rig2cam^T * (0, 1, 0)`).
    #[inline]
    pub(crate) fn up_vector_rig(&self) -> Vector3<f64> {
        self.r_rig_to_cam().transpose() * Vector3::new(0.0, 1.0, 0.0)
    }

    /// True when the camera sensor is mounted upside-down in rig space (`up_vector_rig().y < 0`).
    #[inline]
    pub fn is_inverted(&self) -> bool {
        self.up_vector_rig().y < 0.0
    }

    /// Horizontal azimuth (radians, `+` right) of this camera's optical axis in rig space.
    #[inline]
    pub(crate) fn axis_yaw_rad(&self) -> f64 {
        let a = self.optical_axis_rig();
        a.x.atan2(-a.z)
    }

    /// Vertical elevation (radians, `+` up) of this camera's optical axis in rig space.
    #[inline]
    pub fn axis_pitch_rad(&self) -> f64 {
        self.optical_axis_rig().y.clamp(-1.0, 1.0).asin()
    }

    /// Compose an incremental SO(3) perturbation that shifts azimuth by `+d_yaw`,
    /// elevation along the camera's current meridian by `+d_pitch`, and optical-axis
    /// roll by `+d_roll`:
    /// `R_new = Rz(d_roll) * R_old * Ry(-yaw) * Rx(-d_pitch) * Ry(yaw + d_yaw)`.
    ///
    /// Exact at `(0, 0, 0)` (no-op) and completely free of yaw-pitch or roll cross-coupling
    /// even when the camera is mounted inverted (`flip = π`) or at wide yaw angles.
    pub fn apply_so3_delta(&mut self, d_pitch: f64, d_yaw: f64, d_roll: f64) {
        if d_pitch == 0.0 && d_yaw == 0.0 && d_roll == 0.0 {
            return;
        }
        let r_old = self.r_rig_to_cam();
        let yaw = self.axis_yaw_rad();
        let r_new = rodrigues_matrix([0.0, 0.0, d_roll])
            * r_old
            * rodrigues_matrix([0.0, -yaw, 0.0])
            * rodrigues_matrix([-d_pitch, 0.0, 0.0])
            * rodrigues_matrix([0.0, yaw + d_yaw, 0.0]);
        self.rotation = matrix_to_rodrigues(&r_new);
    }
}

fn default_rig_blend_width() -> f32 {
    DEFAULT_RIG_BLEND_WIDTH_RAD
}

/// Arbitrary `N >= 1` concentric camera rig on `S²` (`SO(3)` rotations + weighted Voronoi).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraRig {
    /// Per-camera placements in lens order (`cameras.len() == lenses.len() >= 1`).
    pub cameras: Vec<RigCamera>,
    /// Angular smoothstep feather width at Voronoi overlap seams in radians
    /// (`0.0` = hard cut; default `0.03` ≈ `1.7°`).
    #[serde(default = "default_rig_blend_width")]
    pub blend_width_rad: f32,
}

impl CameraRig {
    /// Single-camera rig (`N = 1`, identity rotation).
    pub fn single() -> Self {
        Self {
            cameras: vec![RigCamera::default()],
            blend_width_rad: 0.0,
        }
    }

    /// Symmetric dual-camera rig separated horizontally by `separation_rad` radians
    /// (Cam 0 looks left by `sep/2`, Cam 1 looks right by `sep/2`).
    pub fn dual_yaw(separation_rad: f64, blend_width_rad: f32) -> Self {
        let half = 0.5 * separation_rad;
        Self {
            cameras: vec![
                RigCamera {
                    rotation: [0.0, -half, 0.0],
                    ..RigCamera::default()
                },
                RigCamera {
                    rotation: [0.0, half, 0.0],
                    ..RigCamera::default()
                },
            ],
            blend_width_rad,
        }
    }

    /// Signed horizontal separation (radians) between camera 0 and camera 1 optical axes in rig space.
    pub fn dual_yaw_separation_rad(&self) -> Option<f64> {
        if self.cameras.len() < 2 {
            return None;
        }
        let a0 = self.cameras[0].optical_axis_rig();
        let a1 = self.cameras[1].optical_axis_rig();
        let y0 = a0.x.atan2(-a0.z);
        let y1 = a1.x.atan2(-a1.z);
        let mut sep = y1 - y0;
        while sep <= -std::f64::consts::PI {
            sep += std::f64::consts::TAU;
        }
        while sep > std::f64::consts::PI {
            sep -= std::f64::consts::TAU;
        }
        Some(sep)
    }

    /// Validate all rig cameras and parameters.
    pub(crate) fn validate(&self, lens_count: usize) -> Result<(), CalibrationError> {
        if self.cameras.is_empty() {
            return Err(CalibrationError::NoLenses);
        }
        if self.cameras.len() != lens_count {
            return Err(CalibrationError::LensCountMismatch {
                projection: "camera_rig",
                expected: self.cameras.len(),
                found: lens_count,
            });
        }
        expect_finite(
            "projection.blend_width_rad",
            f64::from(self.blend_width_rad),
        )?;
        expect_in_range(
            "projection.blend_width_rad",
            f64::from(self.blend_width_rad),
            0.0,
            0.5,
        )?;
        for (i, cam) in self.cameras.iter().enumerate() {
            for (a, &v) in cam.rotation.iter().enumerate() {
                expect_finite(&format!("projection.cameras[{i}].rotation[{a}]"), v)?;
            }
            expect_finite(
                &format!("projection.cameras[{i}].seam_bias_rad"),
                cam.seam_bias_rad,
            )?;
            expect_in_range(
                &format!("projection.cameras[{i}].seam_bias_rad"),
                cam.seam_bias_rad,
                *SEAM_BIAS_RANGE_RAD.start(),
                *SEAM_BIAS_RANGE_RAD.end(),
            )?;
        }
        Ok(())
    }

    /// Prepare fast per-frame camera matrices combining `Framing` (`yaw, tilt, roll`).
    pub(crate) fn prepare(&self, lenses: &[Lens], framing: &Framing) -> PreparedRig {
        let r_world_to_rig = framing_world_to_rig(framing);
        let cameras = self
            .cameras
            .iter()
            .zip(lenses)
            .enumerate()
            .map(|(i, (cam, lens))| {
                let r_world_to_cam = cam.r_rig_to_cam() * r_world_to_rig;
                let axis_world = r_world_to_cam.transpose() * Vector3::new(0.0, 0.0, -1.0);
                let optics = NormalizedKb4::from_lens(lens);
                PreparedCamera {
                    index: i,
                    r_world_to_cam,
                    axis_world,
                    seam_bias_rad: cam.seam_bias_rad,
                    optics,
                }
            })
            .collect();
        PreparedRig {
            cameras,
            blend_width_rad: f64::from(self.blend_width_rad),
        }
    }
}

/// Build orthonormal `R_world2rig` from world-centering angles (`yaw`, `tilt`, `roll`).
///
/// Order: `Framing` aligns the rig to the gravity-leveled, midfield-centered world:
/// - `yaw` rotates horizontally around world `+Y` (centering midfield on `-Z`),
/// - `tilt > 0` means the physical rig is pitched **downward** toward the field
///   (matching `rig_correction::rig_frame` and `telemetry::rig_tilt`),
///   so the world horizon `(0, 0, -1)` maps upward in rig space to `(0, +sin(tilt), -cos(tilt))`,
/// - `roll` rolls around the tilted forward axis to make verticals plumb.
#[inline]
pub(crate) fn framing_world_to_rig_angles(yaw: f64, tilt: f64, roll: f64) -> Matrix3<f64> {
    let r_yaw = rodrigues_matrix([0.0, yaw, 0.0]);
    let r_tilt = rodrigues_matrix([-tilt, 0.0, 0.0]);
    let r_roll = rodrigues_matrix([0.0, 0.0, -roll]);
    // R_rig2world = R_yaw * R_roll * R_tilt  =>  R_world2rig = R_x(+tilt) * R_z(+roll) * R_y(-yaw)
    (r_yaw * r_roll * r_tilt).transpose()
}

/// Build orthonormal `R_world2rig` from a [`Framing`] document.
#[inline]
pub(crate) fn framing_world_to_rig(framing: &Framing) -> Matrix3<f64> {
    framing_world_to_rig_angles(framing.yaw, framing.tilt, framing.roll)
}

/// Maximum off-axis angle ceiling for `CameraRig` fisheye projections (`π - 0.02` rad).
pub(crate) const RIG_MAX_THETA_LIMIT: f64 = std::f64::consts::PI - 0.02;

/// Minimum KB4 radial derivative `dθ_d / dθ` accepted on the central branch.
const RIG_MIN_KB4_DERIV: f64 = 0.01;

/// Pre-normalized KB4 intrinsics for allocation-free ray ↔ UV evaluation.
#[derive(Debug, Clone, Copy)]
pub struct NormalizedKb4 {
    pub(crate) fx: f64,
    pub(crate) fy: f64,
    pub(crate) cx: f64,
    pub(crate) cy: f64,
    #[cfg(feature = "gpu")]
    pub(crate) distortion: [f64; 4],
    #[cfg(feature = "gpu")]
    pub(crate) correction: f64,
    pub(crate) max_theta: f64,
    pub(crate) cos_max_theta: f64,
    pub(crate) scaled_distortion: [f64; 4],
    inverse: Option<crate::lens::inverse::Inverse>,
}

impl NormalizedKb4 {
    /// Construct from a [`Lens`] using the exact algebraic `max_theta` and cached central inverse.
    pub fn from_lens(lens: &Lens) -> Self {
        let correction = f64::from(lens.correction);
        let inverse = crate::lens::inverse::Inverse::with_bounds(
            &lens.distortion,
            correction,
            RIG_MIN_KB4_DERIV,
            RIG_MAX_THETA_LIMIT,
        );
        let max_theta = inverse.map_or(0.0, |inv| inv.upper());
        let w = f64::from(lens.width);
        let h = f64::from(lens.height);
        Self {
            fx: lens.fx / w,
            fy: lens.fy / h,
            cx: lens.cx / w,
            cy: lens.cy / h,
            #[cfg(feature = "gpu")]
            distortion: lens.distortion,
            #[cfg(feature = "gpu")]
            correction,
            max_theta,
            cos_max_theta: max_theta.cos(),
            scaled_distortion: lens.distortion.map(|k| k * correction),
            inverse,
        }
    }

    /// Singularity-free forward projection returning `(uv, theta)` where `theta` is the
    /// off-axis incident angle in radians (`atan2(r_xy, -z)`), avoiding redundant `acos(dot(...))`
    /// in Voronoi scoring.
    ///
    /// SYNC_WITH: `shaders/camera_rig.wgsl` `kb4_project_cam`.
    #[inline]
    pub(crate) fn project_ray_with_theta(&self, ray_cam: Vector3<f64>) -> Option<([f64; 2], f64)> {
        if !ray_cam.x.is_finite()
            || !ray_cam.y.is_finite()
            || !ray_cam.z.is_finite()
            || ray_cam.norm_squared() <= 1e-24
        {
            return None;
        }
        let forward = -ray_cam.z;
        let r_xy = ray_cam.x.hypot(ray_cam.y);
        let theta = r_xy.atan2(forward);
        if !theta.is_finite() || theta > self.max_theta {
            return None;
        }
        let scale = if r_xy < 1e-12 {
            0.0
        } else {
            let theta_d = kb4::theta_d(theta, &self.scaled_distortion);
            theta_d / r_xy
        };
        let u = self.cx + self.fx * ray_cam.x * scale;
        let v = self.cy - self.fy * ray_cam.y * scale;
        if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
            Some(([u, v], theta))
        } else {
            None
        }
    }

    /// Singularity-free forward projection: camera-frame unit ray `(x, y, z)`
    /// (`+X` right, `+Y` up, `-Z` forward) → normalized distorted UV `[u, v] ∈ [0, 1]²`.
    ///
    /// Uses `θ = atan2(hypot(x, y), -z)` (no division by `z`, valid up to and
    /// past `90°`) and enforces `θ <= max_theta` before polynomial evaluation to
    /// prevent KB4 fold-back ghosting.
    ///
    /// SYNC_WITH: `shaders/camera_rig.wgsl` `kb4_project_cam`.
    #[inline]
    pub fn project_ray(&self, ray_cam: Vector3<f64>) -> Option<[f64; 2]> {
        self.project_ray_with_theta(ray_cam).map(|(uv, _)| uv)
    }

    /// Singularity-free inverse unprojection: normalized distorted UV `[u, v] ∈ [0, 1]²`
    /// → unit camera-frame ray `(x, y, z)` (`+X` right, `+Y` up, `-Z` forward).
    ///
    /// Uses `sin(θ)` and `-cos(θ)` — no `tan(θ)` pole at `90°`!
    #[inline]
    pub fn unproject_uv(&self, uv: [f64; 2]) -> Option<Vector3<f64>> {
        if !(0.0..=1.0).contains(&uv[0]) || !(0.0..=1.0).contains(&uv[1]) {
            return None;
        }
        let dx = (uv[0] - self.cx) / self.fx;
        let dy = (self.cy - uv[1]) / self.fy; // +Y is up, -v is up
        let theta_d = dx.hypot(dy);
        let theta = self.inverse?.theta(theta_d)?;
        if !theta.is_finite() || theta > self.max_theta {
            return None;
        }
        if theta_d < 1e-12 {
            return Some(Vector3::new(0.0, 0.0, -1.0));
        }
        let s = theta.sin() / theta_d;
        Some(Vector3::new(dx * s, dy * s, -theta.cos()))
    }
}

/// Per-camera precomputed frame state for fast evaluation.
#[derive(Debug, Clone)]
pub(crate) struct PreparedCamera {
    pub index: usize,
    pub r_world_to_cam: Matrix3<f64>,
    #[allow(dead_code)]
    pub axis_world: Vector3<f64>,
    pub seam_bias_rad: f64,
    pub optics: NormalizedKb4,
}

/// One camera sample returned by weighted Voronoi evaluation on `S²`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RigSample {
    /// Logical camera index (`0..N`).
    pub camera: usize,
    /// Camera-local normalized source UV `[u, v] ∈ [0, 1]²`.
    pub uv: [f64; 2],
    /// Blending weight in `(0, 1]` (all returned samples sum to `1.0`).
    pub weight: f64,
}

impl RigSample {
    /// Placeholder empty sample for fixed-capacity stack arrays.
    pub const EMPTY: Self = Self {
        camera: 0,
        uv: [0.0, 0.0],
        weight: 0.0,
    };
}

/// Output of evaluating a [`PreparedRig`] at one unit world ray.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RigEval {
    /// Ray is outside every camera's valid optical/sensor domain.
    Uncovered,
    /// Covered by one dominant camera (only 1 texture fetch needed!).
    Single(RigSample),
    /// Inside the smoothstep Voronoi overlap zone across `2..=count` cameras
    /// (`samples[..count]` weights sum to `1.0`).
    Blend {
        /// Active camera samples in the first `count` slots.
        samples: [RigSample; MAX_GPU_CAMERAS],
        /// Number of active samples (`2..=MAX_GPU_CAMERAS`).
        count: usize,
    },
}

/// Per-frame prepared [`CameraRig`] ready for allocation-free CPU ray evaluation.
#[derive(Debug, Clone)]
pub(crate) struct PreparedRig {
    pub cameras: Vec<PreparedCamera>,
    pub blend_width_rad: f64,
}

impl PreparedRig {
    /// Unproject a normalized source UV on camera `camera` to a unit world ray on `S²`.
    #[inline]
    pub(crate) fn unproject_to_world(&self, camera: usize, uv: [f64; 2]) -> Option<Vector3<f64>> {
        let cam = self.cameras.get(camera)?;
        let ray_cam = cam.optics.unproject_uv(uv)?;
        Some(cam.r_world_to_cam.transpose() * ray_cam)
    }

    /// Project a unit world ray onto a specific camera's normalized UV `[0, 1]²`.
    #[inline]
    pub(crate) fn project_camera(
        &self,
        camera: usize,
        ray_world: Vector3<f64>,
    ) -> Option<[f64; 2]> {
        let cam = self.cameras.get(camera)?;
        cam.optics.project_ray(cam.r_world_to_cam * ray_world)
    }

    /// Source-to-source correspondence along the shared spherical ray (`from -> to`).
    #[inline]
    pub(crate) fn correspond(&self, from: usize, to: usize, uv: [f64; 2]) -> Option<[f64; 2]> {
        let ray_w = self.unproject_to_world(from, uv)?;
        self.project_camera(to, ray_w)
    }

    /// Evaluate weighted angular Voronoi ownership & smoothstep blend at `ray_world`.
    ///
    /// Guarantees:
    /// - Only cameras whose projected UV lies inside valid sensor bounds & `max_theta`
    ///   participate (zero black-border bleed at seam edges).
    /// - Outside the narrow overlap strip (`score_1 - score_0 >= blend_width_rad`),
    ///   returns [`RigEval::Single`] so callers perform only 1 texture fetch.
    /// - Smoothly normalizes across up to [`MAX_GPU_CAMERAS`] (4) lowest-score
    ///   cameras within `blend_width_rad` of `best_score`, avoiding step
    ///   discontinuities at 3- and 4-way camera junctions.
    ///
    /// SYNC_WITH: `shaders/camera_rig.wgsl` `fs_main`.
    #[inline]
    pub(crate) fn eval_ray(&self, ray_world: Vector3<f64>) -> RigEval {
        if !ray_world.x.is_finite() || !ray_world.y.is_finite() || !ray_world.z.is_finite() {
            return RigEval::Uncovered;
        }
        let Some(ray_world) = ray_world.try_normalize(1e-12) else {
            return RigEval::Uncovered;
        };

        // Keep the lowest-score up to MAX_GPU_CAMERAS valid cameras in sorted score order.
        let mut best_scores = [f64::INFINITY; MAX_GPU_CAMERAS];
        let mut best_samples = [RigSample::EMPTY; MAX_GPU_CAMERAS];
        let mut valid_count = 0usize;

        for cam in &self.cameras {
            let ray_cam = cam.r_world_to_cam * ray_world;
            let Some((uv, theta)) = cam.optics.project_ray_with_theta(ray_cam) else {
                continue;
            };
            let score = theta - cam.seam_bias_rad;
            let sample = RigSample {
                camera: cam.index,
                uv,
                weight: 1.0,
            };
            // Insertion sort into the fixed-size top-K buffer (K = MAX_GPU_CAMERAS = 4).
            let mut pos = valid_count.min(MAX_GPU_CAMERAS);
            while pos > 0 && score < best_scores[pos - 1] {
                if pos < MAX_GPU_CAMERAS {
                    best_scores[pos] = best_scores[pos - 1];
                    best_samples[pos] = best_samples[pos - 1];
                }
                pos -= 1;
            }
            if pos < MAX_GPU_CAMERAS {
                best_scores[pos] = score;
                best_samples[pos] = sample;
                if valid_count < MAX_GPU_CAMERAS {
                    valid_count += 1;
                }
            }
        }

        if valid_count == 0 {
            return RigEval::Uncovered;
        }
        if valid_count == 1 {
            return RigEval::Single(best_samples[0]);
        }

        let s0 = best_scores[0];
        let delta1 = (best_scores[1] - s0).max(0.0);
        if self.blend_width_rad <= 1e-6 || delta1 >= self.blend_width_rad {
            return RigEval::Single(best_samples[0]);
        }

        let mut samples = [RigSample::EMPTY; MAX_GPU_CAMERAS];
        let mut count = 0usize;
        let mut raw_sum = 0.0_f64;
        for i in 0..valid_count {
            let d = (best_scores[i] - s0).max(0.0);
            if d < self.blend_width_rad {
                let t = (1.0 - d / self.blend_width_rad).clamp(0.0, 1.0);
                let raw = t * t * (3.0 - 2.0 * t);
                if raw > 0.0 {
                    let mut s = best_samples[i];
                    s.weight = raw;
                    samples[count] = s;
                    count += 1;
                    raw_sum += raw;
                }
            }
        }
        if count <= 1 || raw_sum <= 0.0 {
            return RigEval::Single(best_samples[0]);
        }
        let inv = 1.0 / raw_sum;
        for s in &mut samples[..count] {
            s.weight *= inv;
        }
        RigEval::Blend { samples, count }
    }

    /// Return the dominant (lowest Voronoi score) camera index covering `ray_world`, if any.
    ///
    /// Ties within `1e-12` rad (unproject/project roundtrip noise on an exact
    /// bisector) break deterministically to the lowest camera index, matching
    /// sequential compositing tie-breaking.
    #[inline]
    pub(crate) fn dominant_camera(&self, ray_world: Vector3<f64>) -> Option<usize> {
        let ray_world = ray_world.try_normalize(1e-12)?;
        const TIE_EPS: f64 = 1e-12;
        let mut best: Option<(f64, usize)> = None;
        for cam in &self.cameras {
            let ray_cam = cam.r_world_to_cam * ray_world;
            let Some((_, theta)) = cam.optics.project_ray_with_theta(ray_cam) else {
                continue;
            };
            let score = theta - cam.seam_bias_rad;
            match best {
                None => best = Some((score, cam.index)),
                Some((best_score, _)) if score < best_score - TIE_EPS => {
                    best = Some((score, cam.index));
                }
                _ => {}
            }
        }
        best.map(|(_, idx)| idx)
    }

    /// Check whether any camera covers `ray_world`.
    #[inline]
    pub(crate) fn covers_ray(&self, ray_world: Vector3<f64>) -> bool {
        self.cameras.iter().any(|cam| {
            cam.optics
                .project_ray(cam.r_world_to_cam * ray_world)
                .is_some()
        })
    }

    /// Build `Vec<(Box<dyn SurfaceMap>, BlendRule)>` for any [`SphericalMap`](super::spherical_map::SphericalMap).
    ///
    /// Each surface `i` returns `SurfaceUv { u, v, edge: seq_alpha_i }` where
    /// `seq_alpha_i = w_i / sum_{j <= i} w_j`, so sequential compositing
    /// (`value += (src - value) * alpha`) reproduces the exact symmetric Voronoi
    /// blend `sum_j w_j * src_j` identically for any `N >= 1`.
    pub(crate) fn chart_surface_maps(
        &self,
        chart: super::spherical_map::SphericalMap,
        aspect: f64,
    ) -> Vec<(Box<dyn crate::stitch::SurfaceMap>, crate::stitch::BlendRule)> {
        let shared = std::sync::Arc::new(self.clone());
        let prepared_chart = chart.prepare(aspect);
        let single = self.cameras.len() == 1;
        (0..self.cameras.len())
            .map(|cam_idx| {
                let map: Box<dyn crate::stitch::SurfaceMap> = Box::new(CameraRigSurfaceMap {
                    rig: std::sync::Arc::clone(&shared),
                    cam_idx,
                    chart,
                    prepared_chart,
                    aspect,
                });
                let rule = if single {
                    crate::stitch::BlendRule::Opaque
                } else {
                    crate::stitch::BlendRule::Weight
                };
                (map, rule)
            })
            .collect()
    }
}

/// Per-camera [`SurfaceMap`](crate::stitch::SurfaceMap) backed by a [`PreparedRig`] and any [`SphericalMap`](super::spherical_map::SphericalMap).
struct CameraRigSurfaceMap {
    rig: std::sync::Arc<PreparedRig>,
    cam_idx: usize,
    chart: super::spherical_map::SphericalMap,
    prepared_chart: Option<super::spherical_map::PreparedMap>,
    aspect: f64,
}

impl crate::stitch::SurfaceMap for CameraRigSurfaceMap {
    fn sample_uv(&self, ndc: [f64; 2]) -> Option<crate::stitch::SurfaceUv> {
        let ray_w = self.prepared_chart?.ndc_to_ray(ndc)?;
        let cam = &self.rig.cameras[self.cam_idx];
        let uv = cam.optics.project_ray(cam.r_world_to_cam * ray_w)?;
        // Compute sequential alpha = w_i / sum_{j <= i} w_j so sequential
        // alpha compositing reproduces exact symmetric Voronoi weights!
        let edge = if self.rig.cameras.len() == 1 {
            1.0
        } else {
            match self.rig.eval_ray(ray_w) {
                RigEval::Uncovered => 0.0,
                RigEval::Single(s) => {
                    if s.camera == self.cam_idx {
                        1.0
                    } else {
                        0.0
                    }
                }
                RigEval::Blend { samples, count } => {
                    let mut cum = 0.0;
                    let mut mine = 0.0;
                    for s in &samples[..count] {
                        if s.camera <= self.cam_idx {
                            cum += s.weight;
                        }
                        if s.camera == self.cam_idx {
                            mine = s.weight;
                        }
                    }
                    if cum > 0.0 { mine / cum } else { 0.0 }
                }
            }
        };
        Some(crate::stitch::SurfaceUv {
            u: uv[0],
            v: uv[1],
            edge,
        })
    }

    fn covers_ndc(&self, min: [f64; 2], max: [f64; 2], _rotation_bound: f64) -> bool {
        let Some(ray_box) = self.chart.ndc_rect_ray_interval(min, max, self.aspect) else {
            return false;
        };
        self.rig.cameras[self.cam_idx].covers_ray_interval(ray_box)
    }
}

impl PreparedCamera {
    /// Whether a camera-frame ray projects strictly inside `[0, 1]²` and `max_theta`.
    ///
    /// Normalizes `ray_cam` first so `project_ray`'s `r_xy < 1e-12` branch matches
    /// [`PreparedRig::eval_ray`] and [`CameraRigSurfaceMap::sample_uv`] identically.
    #[inline]
    pub(crate) fn covers_cam_ray(&self, ray_cam: Vector3<f64>) -> bool {
        // Fast-reject back-hemisphere rays when the lens domain stays within `< π/2`.
        if self.optics.cos_max_theta > 1e-9 && ray_cam.z >= 0.0 {
            return false;
        }
        let Some(unit) = ray_cam.try_normalize(1e-12) else {
            return false;
        };
        if -unit.z < self.optics.cos_max_theta - 1e-9 {
            return false;
        }
        self.optics.project_ray(unit).is_some()
    }

    /// Certify that every ray on the 1D camera-frame segment `(1 - t) * a + t * b` (`t ∈ [0, 1]`)
    /// projects strictly inside `[0, 1]²` and within `self.optics.max_theta`.
    ///
    /// When both endpoints lie in the forward hemisphere (`-a_z > 0` and `-b_z > 0`), pinhole
    /// coordinates `(px(t), py(t)) = (x(t)/(-z(t)), y(t)/(-z(t)))` are a convex combination
    /// `(1 - w(t)) * P_a + w(t) * P_b` with `w(t) ∈ [0, 1]`. Their exact extrema lie at the two
    /// endpoints (eliminating `-z` dependency bloat) and `tan²(θ(t)) = ||P(t)||²` is bounded
    /// above by `max(||P_a||², ||P_b||²)` by convexity.
    #[inline]
    pub(crate) fn covers_cam_segment(
        &self,
        a: [crate::projection::interval::Interval; 3],
        b: [crate::projection::interval::Interval; 3],
    ) -> bool {
        use crate::projection::interval::Interval;
        let hull = |u: Interval, v: Interval| Interval {
            lo: u.lo.min(v.lo),
            hi: u.hi.max(v.hi),
        };
        let fwd_a = a[2].scale(-1.0);
        let fwd_b = b[2].scale(-1.0);
        if !fwd_a.finite() || !fwd_b.finite() {
            return false;
        }
        if fwd_a.lo <= 1e-6 || fwd_b.lo <= 1e-6 {
            return self.covers_cam_ray_interval([
                hull(a[0], b[0]),
                hull(a[1], b[1]),
                hull(a[2], b[2]),
            ]);
        }
        let px_a = a[0] / fwd_a;
        let py_a = a[1] / fwd_a;
        let px_b = b[0] / fwd_b;
        let py_b = b[1] / fwd_b;
        if !px_a.finite() || !py_a.finite() || !px_b.finite() || !py_b.finite() {
            return false;
        }
        let px = hull(px_a, px_b);
        let py = hull(py_a, py_b);
        let r2_a = px_a.square() + py_a.square();
        let r2_b = px_b.square() + py_b.square();
        let r2_lo = (px.square() + py.square()).lo;
        let r2_hi = r2_a.hi.max(r2_b.hi);
        if !r2_lo.is_finite() || !r2_hi.is_finite() || r2_lo > r2_hi {
            return false;
        }
        let tan_theta = Interval::new(r2_lo.max(0.0).sqrt(), r2_hi.sqrt());
        if !tan_theta.finite() {
            return false;
        }
        let r_lo = tan_theta.lo.max(0.0);
        let r_hi = tan_theta.hi;
        let a_lo = r_lo.atan();
        let a_hi = r_hi.atan();
        let theta = Interval::new(a_lo, a_hi);
        if !theta.finite() || theta.hi > self.optics.max_theta {
            return false;
        }
        let theta_lo = theta.lo.max(0.0);
        let theta_hi = theta.hi;
        // Both CPU (`r_xy < 1e-12`) and GPU (`camera_rig.wgsl`: `r_xy <= 1e-7` in f32) zero the
        // radial scale near the optical axis and evaluate `(cx, cy)` directly. Reject conservatively
        // whenever any ray in the segment can enter that zone (with f32 rounding margin) and the
        // principal point lies outside `[0, 1]²`.
        const AXIS_SINGULARITY_THETA_GUARD: f64 = 1e-5;
        if theta_lo <= AXIS_SINGULARITY_THETA_GUARD
            && (!(0.0..=1.0).contains(&self.optics.cx) || !(0.0..=1.0).contains(&self.optics.cy))
        {
            return false;
        }
        if theta_hi >= std::f64::consts::FRAC_PI_2 - 1e-4 {
            return self.covers_cam_ray_interval([
                hull(a[0], b[0]),
                hull(a[1], b[1]),
                hull(a[2], b[2]),
            ]);
        }
        let d = &self.optics.scaled_distortion;
        let has_dist = d != &[0.0; 4];
        let eval_q = |t_lo: f64,
                      t_hi: f64,
                      a_lo: f64,
                      a_hi: f64,
                      r_lo: f64,
                      r_hi: f64|
         -> (Interval, [Interval; 4]) {
            // `theta / tan(theta) == atan(r) / r` is strictly decreasing on `[0, ∞)`:
            // reuse `r = tan(theta)` and `atan(r)` directly without calling libm `tan()`.
            let k_lo = if r_hi <= 1e-8 {
                1.0
            } else {
                a_hi.next_down() / r_hi
            };
            let k_hi = if r_lo <= 1e-8 {
                1.0
            } else {
                a_lo.next_up() / r_lo
            };
            let k = Interval::new(k_lo.next_down(), k_hi.next_up());
            if !has_dist {
                let z = Interval::point(0.0);
                return (k, [z; 4]);
            }
            let t2 = Interval::new(t_lo * t_lo, t_hi * t_hi);
            let t4 = t2.square();
            let t6 = t4 * t2;
            let t8 = t4.square();
            let q = k
                * (Interval::point(1.0)
                    + t2.scale(d[0])
                    + t4.scale(d[1])
                    + t6.scale(d[2])
                    + t8.scale(d[3]));
            (q, [t2, t4, t6, t8])
        };
        let (q, [t2, t4, t6, t8]) = eval_q(theta_lo, theta_hi, a_lo, a_hi, r_lo, r_hi);
        let ux_naive = px * q;
        let vy_naive = py * q;
        let u = ux_naive.scale(self.optics.fx).shift(self.optics.cx);
        let v = vy_naive.scale(-self.optics.fy).shift(self.optics.cy);
        let u_ok = u.inside(0.0, 1.0);
        let v_ok = v.inside(0.0, 1.0);
        if u_ok && v_ok {
            return true;
        }
        // Centered-form + monotonicity refinement along the 1D pinhole segment
        // `P(s) = P_m + s * ΔP` (`s ∈ [-0.5, 0.5]`): eliminates linear `px * q` / `py * q`
        // dependency bloat near curved fisheye boundaries (exact endpoint hull whenever
        // `du/ds` or `dv/ds` is sign-definite, quadratic `O(L²)` MVT convergence otherwise).
        // Only refine axes that failed the naive interval check.
        if r2_lo <= 1e-4 {
            return false;
        }
        let dpx = px_b - px_a;
        let dpy = py_b - py_a;
        // `cos²(theta) == 1 / (1 + tan²(theta)) == 1 / (1 + r²)` (zero libm `cos()` calls).
        let cos2_t = Interval::new(
            1.0 / (1.0 + r2_hi).next_up(),
            1.0 / (1.0 + r2_lo).next_down().max(1.0),
        );
        let f_prime = if !has_dist {
            Interval::point(1.0)
        } else {
            Interval::point(1.0)
                + t2.scale(3.0 * d[0])
                + t4.scale(5.0 * d[1])
                + t6.scale(7.0 * d[2])
                + t8.scale(9.0 * d[3])
        };
        let two_dq_dr2 = (f_prime * cos2_t - q) / Interval::new(r2_lo, r2_hi);
        let dot = px * dpx + py * dpy;
        let dot_dq = dot * two_dq_dr2;

        // Evaluate `q` over a tiny point-like `r2` interval using a single `atan()` call
        // bounded conservatively by `d/dr atan(r) <= 1 / (1 + r_lo²)`.
        let eval_point_q = |r2_e: Interval| -> Option<Interval> {
            if !r2_e.finite() {
                return None;
            }
            let r_e = r2_e.sqrt();
            let re_lo = r_e.lo.max(0.0);
            let re_hi = r_e.hi;
            let (ae_lo, ae_hi) = if re_hi - re_lo <= 1e-6 {
                let r_mid = 0.5 * (re_lo + re_hi);
                let a_mid = r_mid.atan();
                let half_dr = (re_hi - r_mid).max(r_mid - re_lo).next_up();
                let denom_lo = (1.0 + (re_lo * re_lo).next_down().max(0.0))
                    .next_down()
                    .max(1.0);
                let deriv_hi = (1.0 / denom_lo).next_up();
                let delta = (half_dr * deriv_hi).next_up();
                (
                    (a_mid.next_down() - delta).max(0.0).next_down(),
                    (a_mid.next_up() + delta).next_up(),
                )
            } else {
                (re_lo.atan(), re_hi.atan())
            };
            let theta_e = Interval::new(ae_lo, ae_hi);
            if !theta_e.finite() {
                return None;
            }
            Some(eval_q(theta_e.lo.max(0.0), theta_e.hi, ae_lo, ae_hi, re_lo, re_hi).0)
        };

        let du_ds = if u_ok {
            Interval::point(0.0)
        } else {
            dpx * q + px * dot_dq
        };
        let dv_ds = if v_ok {
            Interval::point(0.0)
        } else {
            dpy * q + py * dot_dq
        };
        let u_mono = !u_ok && du_ds.finite() && (du_ds.lo >= 0.0 || du_ds.hi <= 0.0);
        let v_mono = !v_ok && dv_ds.finite() && (dv_ds.lo >= 0.0 || dv_ds.hi <= 0.0);
        let (q_a_opt, q_b_opt) = if u_mono || v_mono {
            (eval_point_q(r2_a), eval_point_q(r2_b))
        } else {
            (None, None)
        };
        let need_mid_u = !u_ok && !u_mono;
        let need_mid_v = !v_ok && !v_mono;
        let (pmx, pmy, q_m_opt) = if need_mid_u || need_mid_v {
            let pmx = (px_a + px_b).scale(0.5);
            let pmy = (py_a + py_b).scale(0.5);
            let Some(q_m) = eval_point_q(pmx.square() + pmy.square()) else {
                return false;
            };
            (pmx, pmy, Some(q_m))
        } else {
            (Interval::point(0.0), Interval::point(0.0), None)
        };
        let half = Interval::new(-0.5, 0.5);
        if !u_ok {
            let ux_mv = if u_mono {
                let (Some(qa), Some(qb)) = (q_a_opt, q_b_opt) else {
                    return false;
                };
                hull(px_a * qa, px_b * qb)
            } else {
                let Some(q_m) = q_m_opt else {
                    return false;
                };
                pmx * q_m + du_ds * half
            };
            if !ux_mv.finite() {
                return false;
            }
            let ux = Interval {
                lo: ux_naive.lo.max(ux_mv.lo),
                hi: ux_naive.hi.min(ux_mv.hi),
            };
            if ux.lo > ux.hi
                || !ux
                    .scale(self.optics.fx)
                    .shift(self.optics.cx)
                    .inside(0.0, 1.0)
            {
                return false;
            }
        }
        if !v_ok {
            let vy_mv = if v_mono {
                let (Some(qa), Some(qb)) = (q_a_opt, q_b_opt) else {
                    return false;
                };
                hull(py_a * qa, py_b * qb)
            } else {
                let Some(q_m) = q_m_opt else {
                    return false;
                };
                pmy * q_m + dv_ds * half
            };
            if !vy_mv.finite() {
                return false;
            }
            let vy = Interval {
                lo: vy_naive.lo.max(vy_mv.lo),
                hi: vy_naive.hi.min(vy_mv.hi),
            };
            if vy.lo > vy.hi
                || !vy
                    .scale(-self.optics.fy)
                    .shift(self.optics.cy)
                    .inside(0.0, 1.0)
            {
                return false;
            }
        }
        true
    }

    /// Certify that every camera-frame ray in `[cx, cy, cz]` projects strictly inside
    /// `[0, 1]²` and within `self.optics.max_theta`.
    #[inline]
    pub(crate) fn covers_cam_ray_interval(
        &self,
        [cx, cy, cz]: [crate::projection::interval::Interval; 3],
    ) -> bool {
        use crate::projection::interval::Interval;
        let fwd = cz.scale(-1.0);
        if !fwd.finite() {
            return false;
        }
        let r_xy = (cx.square() + cy.square()).sqrt();
        if !r_xy.finite() {
            return false;
        }
        let (tan_fwd, theta) = if fwd.lo > 1e-6 {
            let tan_t = r_xy / fwd;
            let a_lo = tan_t.lo.max(0.0).atan();
            let a_hi = tan_t.hi.atan();
            (Some((tan_t, a_lo, a_hi)), Interval::new(a_lo, a_hi))
        } else if r_xy.lo > 1e-6 {
            let Some(t) = Interval::atan2(r_xy, fwd) else {
                return false;
            };
            (None, t)
        } else {
            return false;
        };
        if !theta.finite() || theta.hi > self.optics.max_theta {
            return false;
        }
        let theta_lo = theta.lo.max(0.0);
        let theta_hi = theta.hi;
        // Match both CPU (`1e-12`) and GPU (`camera_rig.wgsl`: `1e-7` in f32) axis cutoffs with
        // rounding margin when the principal point lies outside `[0, 1]²`.
        const AXIS_SINGULARITY_THETA_GUARD: f64 = 1e-5;
        if theta_lo <= AXIS_SINGULARITY_THETA_GUARD
            && (!(0.0..=1.0).contains(&self.optics.cx) || !(0.0..=1.0).contains(&self.optics.cy))
        {
            return false;
        }
        let (u, v) = if let Some((tan_t, a_lo, a_hi)) = tan_fwd
            && theta_hi < std::f64::consts::FRAC_PI_2 - 1e-4
        {
            // Exact dependency-reduced form for forward-hemisphere boxes:
            //   theta_d(theta) / r_xy = ((atan(r) / r) * poly(theta^2)) / fwd.
            // Reusing `tan_t = r_xy / fwd` eliminates libm `tan()` calls.
            let r_lo = tan_t.lo.max(0.0);
            let r_hi = tan_t.hi;
            let k_lo = if r_hi <= 1e-8 {
                1.0
            } else {
                a_hi.next_down() / r_hi
            };
            let k_hi = if r_lo <= 1e-8 {
                1.0
            } else {
                a_lo.next_up() / r_lo
            };
            let a = Interval::new(k_lo.next_down(), k_hi.next_up());
            let d = &self.optics.scaled_distortion;
            let poly = if d == &[0.0; 4] {
                Interval::point(1.0)
            } else {
                let t2 = Interval::new(theta_lo * theta_lo, theta_hi * theta_hi);
                let t4 = t2.square();
                let t6 = t4 * t2;
                let t8 = t4.square();
                Interval::point(1.0)
                    + t2.scale(d[0])
                    + t4.scale(d[1])
                    + t6.scale(d[2])
                    + t8.scale(d[3])
            };
            let scale = (a * poly) / fwd;
            let u = (cx * scale).scale(self.optics.fx).shift(self.optics.cx);
            let v = (cy * scale).scale(-self.optics.fy).shift(self.optics.cy);
            (u, v)
        } else {
            let d = &self.optics.scaled_distortion;
            let t = Interval::new(theta_lo, theta_hi);
            let td = if d == &[0.0; 4] {
                t
            } else {
                let t2 = t.square();
                let t4 = t2.square();
                let t6 = t4 * t2;
                let t8 = t4.square();
                t * (Interval::point(1.0)
                    + t2.scale(d[0])
                    + t4.scale(d[1])
                    + t6.scale(d[2])
                    + t8.scale(d[3]))
            };
            if !td.finite() {
                return false;
            }
            if r_xy.lo > 1e-5 {
                let scale = td / r_xy;
                let u = (cx * scale).scale(self.optics.fx).shift(self.optics.cx);
                let v = (cy * scale).scale(-self.optics.fy).shift(self.optics.cy);
                (u, v)
            } else {
                // Near optical center: |x / r_xy| <= 1 => |x * theta_d / r_xy| <= td.hi.
                let du = td.scale(self.optics.fx).hi;
                let dv = td.scale(self.optics.fy).hi;
                (
                    Interval::new(self.optics.cx - du, self.optics.cx + du),
                    Interval::new(self.optics.cy - dv, self.optics.cy + dv),
                )
            }
        };
        u.inside(0.0, 1.0) && v.inside(0.0, 1.0)
    }

    /// Certify that every world ray in `ray_box` projects strictly inside `[0, 1]²`
    /// and within `self.optics.max_theta`.
    pub(crate) fn covers_ray_interval(
        &self,
        [rx, ry, rz]: [crate::projection::interval::Interval; 3],
    ) -> bool {
        let r = &self.r_world_to_cam;
        let cx = rx.scale(r[(0, 0)]) + ry.scale(r[(0, 1)]) + rz.scale(r[(0, 2)]);
        let cy = rx.scale(r[(1, 0)]) + ry.scale(r[(1, 1)]) + rz.scale(r[(1, 2)]);
        let cz = rx.scale(r[(2, 0)]) + ry.scale(r[(2, 1)]) + rz.scale(r[(2, 2)]);
        self.covers_cam_ray_interval([cx, cy, cz])
    }
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct RigCamGpu {
    pub r0: [f32; 4],
    pub r1: [f32; 4],
    pub r2: [f32; 4],
    pub axis_bias: [f32; 4],
    pub intrinsics: [f32; 4],
    pub dist: [f32; 4],
    pub optics: [f32; 4],
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct CameraRigUniforms {
    pub out_map: super::spherical_map::GpuSphericalMap,
    pub rig_meta: [u32; 4],
    pub seam: [f32; 4],
    pub color_scale: [f32; 4],
    pub color_offset: [f32; 4],
    pub grade_gain_contrast: [f32; 4],
    pub grade_tone_chroma: [f32; 4],
    pub flags: [u32; 4],
    pub uv_xform: [f32; 4],
    pub uv_clamp: [f32; 4],
    pub cams: [RigCamGpu; MAX_GPU_CAMERAS],
}

#[cfg(feature = "gpu")]
impl CameraRig {
    /// Precompute GPU camera descriptors `[RigCamGpu; MAX_GPU_CAMERAS]` once per calibration
    /// change so the per-frame render loop avoids re-running `prepare()` and KB4 root isolation.
    pub(crate) fn build_rig_cams_gpu(
        &self,
        lenses: &[Lens],
        framing: &Framing,
    ) -> (usize, [RigCamGpu; MAX_GPU_CAMERAS]) {
        let prep = self.prepare(lenses, framing);
        let cam_count = prep.cameras.len().min(MAX_GPU_CAMERAS);
        let mut cams_gpu = [RigCamGpu {
            r0: [1.0, 0.0, 0.0, 0.0],
            r1: [0.0, 1.0, 0.0, 0.0],
            r2: [0.0, 0.0, 1.0, 0.0],
            axis_bias: [0.0, 0.0, -1.0, 0.0],
            intrinsics: [0.5, 0.5, 0.5, 0.5],
            dist: [0.0; 4],
            optics: [1.0, 1.5, 0.0, 0.0],
        }; MAX_GPU_CAMERAS];

        for (i, cam) in prep.cameras.iter().take(cam_count).enumerate() {
            let r = &cam.r_world_to_cam;
            cams_gpu[i] = RigCamGpu {
                r0: [r[(0, 0)] as f32, r[(0, 1)] as f32, r[(0, 2)] as f32, 0.0],
                r1: [r[(1, 0)] as f32, r[(1, 1)] as f32, r[(1, 2)] as f32, 0.0],
                r2: [r[(2, 0)] as f32, r[(2, 1)] as f32, r[(2, 2)] as f32, 0.0],
                axis_bias: [
                    cam.axis_world.x as f32,
                    cam.axis_world.y as f32,
                    cam.axis_world.z as f32,
                    cam.seam_bias_rad as f32,
                ],
                intrinsics: [
                    cam.optics.fx as f32,
                    cam.optics.fy as f32,
                    cam.optics.cx as f32,
                    cam.optics.cy as f32,
                ],
                dist: cam.optics.distortion.map(|v| v as f32),
                optics: [
                    cam.optics.correction as f32,
                    cam.optics.max_theta as f32,
                    0.0,
                    0.0,
                ],
            };
        }
        (cam_count, cams_gpu)
    }
}

#[cfg(feature = "gpu")]
impl CameraRigUniforms {
    /// Assemble one camera's stack-allocated uniform block from cached rig descriptors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_camera(
        out_map: super::spherical_map::GpuSphericalMap,
        cam_idx: usize,
        cam_count: usize,
        blend_width_rad: f32,
        show_seam_line: bool,
        color_scale: [f32; 4],
        color_offset: [f32; 4],
        grade_gain_contrast: [f32; 4],
        grade_tone_chroma: [f32; 4],
        flags: [u32; 4],
        uv_xform: [f32; 4],
        uv_clamp: [f32; 4],
        cams: [RigCamGpu; MAX_GPU_CAMERAS],
    ) -> Self {
        Self {
            out_map,
            rig_meta: [cam_idx as u32, cam_count as u32, 0, 0],
            seam: [
                blend_width_rad,
                if show_seam_line { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
            color_scale,
            color_offset,
            grade_gain_contrast,
            grade_tone_chroma,
            flags,
            uv_xform,
            uv_clamp,
            cams,
        }
    }
}

impl CameraRig {
    /// Stack-only, zero-allocation unprojection of a single camera's normalized UV to a unit world ray.
    #[inline]
    pub(crate) fn unproject_single(
        &self,
        camera: usize,
        uv: [f64; 2],
        lenses: &[Lens],
        framing: &Framing,
    ) -> Option<Vector3<f64>> {
        let cam = self.cameras.get(camera)?;
        let lens = lenses.get(camera)?;
        let ray_cam = NormalizedKb4::from_lens(lens).unproject_uv(uv)?;
        let r_world_to_cam = cam.r_rig_to_cam() * framing_world_to_rig(framing);
        let ray_w = r_world_to_cam.transpose() * ray_cam;
        ray_w.iter().all(|v| v.is_finite()).then_some(ray_w)
    }

    /// Human-readable projection name for logs and error reports.
    pub(crate) fn name(&self) -> &'static str {
        match self.cameras.len() {
            1 => "camera-rig-1camera",
            2 => "camera-rig-2camera",
            3 => "camera-rig-3camera",
            4 => "camera-rig-4camera",
            _ => "camera-rig-multicam",
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_program(&self) -> Option<crate::render::GpuProgram> {
        if self.cameras.len() > MAX_GPU_CAMERAS {
            return None;
        }
        Some(crate::render::GpuProgram {
            wgsl: concat!(
                include_str!("../shaders/video_sampling.wgsl"),
                include_str!("../shaders/lens_mapping.wgsl"),
                include_str!("../shaders/spherical_map.wgsl"),
                include_str!("../shaders/camera_rig.wgsl")
            ),
            vs_entry: "vs_main",
            fs_entry: "fs_main",
            blend: if self.cameras.len() == 1 {
                wgpu::BlendState::REPLACE
            } else {
                wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Zero,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                }
            },
            pass: crate::render::GpuPass::CameraRig,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn action_lens() -> Lens {
        Lens::fisheye(
            3840,
            2160,
            1796.32,
            1797.22,
            1919.37,
            1063.17,
            [0.0342, 0.0677, -0.0741, 0.0299],
        )
    }

    fn zero_framing() -> Framing {
        Framing::default()
    }

    #[test]
    fn kb4_ray_roundtrip_is_singularity_free_and_sub_millipixel() {
        let lens = action_lens();
        let norm = NormalizedKb4::from_lens(&lens);
        for ix in 1..20 {
            for iy in 1..20 {
                let uv = [ix as f64 / 20.0, iy as f64 / 20.0];
                let ray = norm.unproject_uv(uv).expect("valid ray");
                assert!((ray.norm() - 1.0).abs() < 1e-12);
                let back = norm.project_ray(ray).expect("valid back-project");
                let err_px = ((back[0] - uv[0]) * lens.width as f64)
                    .hypot((back[1] - uv[1]) * lens.height as f64);
                assert!(err_px < 1e-4, "uv={uv:?} err_px={err_px}");
            }
        }
        // Rays directly behind the camera must be rejected (zero fold-back ghosting).
        assert!(norm.project_ray(Vector3::new(0.0, 0.0, 1.0)).is_none());
        assert!(
            norm.project_ray(Vector3::new(0.2, -0.1, 0.95).normalize())
                .is_none()
        );
    }

    #[test]
    fn dual_rig_exact_at_55_75_and_90_degrees() {
        let lens = action_lens();
        for sep_deg in [55.0_f64, 75.0, 90.0] {
            let rig = CameraRig::dual_yaw(sep_deg.to_radians(), 0.03);
            let prep = rig.prepare(&[lens.clone(), lens.clone()], &zero_framing());
            // Center optical ray of each camera maps to its exact principal point!
            let half = (sep_deg * 0.5).to_radians();
            let ray_left = Vector3::new(-half.sin(), 0.0, -half.cos());
            let ray_right = Vector3::new(half.sin(), 0.0, -half.cos());
            let uv_l = prep.project_camera(0, ray_left).unwrap();
            let uv_r = prep.project_camera(1, ray_right).unwrap();
            assert!((uv_l[0] - lens.cx / lens.width as f64).abs() < 1e-9);
            assert!((uv_r[0] - lens.cx / lens.width as f64).abs() < 1e-9);
            // Midpoint ray (0, 0, -1) blends 50/50 at zero seam bias!
            match prep.eval_ray(Vector3::new(0.0, 0.0, -1.0)) {
                RigEval::Blend { samples, count } => {
                    assert_eq!(count, 2);
                    assert!((samples[0].weight - 0.5).abs() < 1e-9);
                    assert!((samples[1].weight - 0.5).abs() < 1e-9);
                }
                other => panic!("expected 50/50 blend at midpoint for {sep_deg}°, got {other:?}"),
            }
        }
    }

    #[test]
    fn seam_bias_shifts_seam_without_pulling_black() {
        let lens = action_lens();
        let mut rig = CameraRig::dual_yaw(80.0_f64.to_radians(), 0.03);
        rig.cameras[0].seam_bias_rad = 0.10; // Expand Cam 0 right by ~5.7 deg
        let prep = rig.prepare(&[lens.clone(), lens.clone()], &zero_framing());
        // Straight ahead (0,0,-1) is now solidly owned by Cam 0!
        match prep.eval_ray(Vector3::new(0.0, 0.0, -1.0)) {
            RigEval::Single(s) => assert_eq!(s.camera, 0),
            other => panic!("expected Cam 0 ownership after +0.10 bias, got {other:?}"),
        }
        // Far right (60° right) is outside Cam 0's sensor -> valid fallback cleanly selects Cam 1!
        let far_r = Vector3::new(
            60.0_f64.to_radians().sin(),
            0.0,
            -60.0_f64.to_radians().cos(),
        );
        match prep.eval_ray(far_r) {
            RigEval::Single(s) => assert_eq!(s.camera, 1),
            other => panic!("expected Cam 1 fallback at far right, got {other:?}"),
        }
    }

    #[test]
    fn supports_single_3cam_fan_4cam_ring_and_2x2_stacked_rigs() {
        let lens = action_lens();
        // 1-cam
        let r1 = CameraRig::single();
        assert_eq!(r1.cameras.len(), 1);
        assert!(
            r1.prepare(std::slice::from_ref(&lens), &zero_framing())
                .covers_ray(Vector3::new(0.0, 0.0, -1.0))
        );

        // 3-cam wide fan (-60°, 0°, +60°)
        let r3 = CameraRig {
            cameras: [-60.0_f64, 0.0, 60.0]
                .into_iter()
                .map(|deg| RigCamera {
                    rotation: [0.0, deg.to_radians(), 0.0],
                    ..RigCamera::default()
                })
                .collect(),
            blend_width_rad: 0.03,
        };
        let p3 = r3.prepare(&vec![lens.clone(); 3], &zero_framing());
        assert!(p3.covers_ray(Vector3::new(
            -90.0_f64.to_radians().sin(),
            0.0,
            -90.0_f64.to_radians().cos()
        )));
        assert!(p3.covers_ray(Vector3::new(0.0, 0.0, -1.0)));
        assert!(p3.covers_ray(Vector3::new(
            90.0_f64.to_radians().sin(),
            0.0,
            -90.0_f64.to_radians().cos()
        )));

        // 4-cam 360° ring
        let r4 = CameraRig {
            cameras: [-135.0_f64, -45.0, 45.0, 135.0]
                .into_iter()
                .map(|deg| RigCamera {
                    rotation: [0.0, deg.to_radians(), 0.0],
                    ..RigCamera::default()
                })
                .collect(),
            blend_width_rad: 0.03,
        };
        let p4 = r4.prepare(&vec![lens.clone(); 4], &zero_framing());
        // Full 360° equator covered!
        for deg in (0..360).step_by(15) {
            let a = (deg as f64).to_radians();
            assert!(
                p4.covers_ray(Vector3::new(a.sin(), 0.0, -a.cos())),
                "gap at {deg}°"
            );
        }

        // 2×2 stacked grid (yaw ±25°, pitch ±20°)
        let r2x2 = CameraRig {
            cameras: [
                (-25.0_f64, 20.0_f64),
                (25.0, 20.0),
                (-25.0, -20.0),
                (25.0, -20.0),
            ]
            .into_iter()
            .map(|(y, p)| RigCamera {
                rotation: [p.to_radians(), y.to_radians(), 0.0],
                ..RigCamera::default()
            })
            .collect(),
            blend_width_rad: 0.03,
        };
        let p2x2 = r2x2.prepare(&vec![lens.clone(); 4], &zero_framing());
        assert!(p2x2.covers_ray(Vector3::new(0.0, 0.0, -1.0)));
    }

    #[test]
    fn three_way_junction_blends_continuously_without_step_jump() {
        let lens = action_lens();
        // 3 cameras arranged symmetrically around -Z at 20° radius (triple junction at (0, 0, -1)).
        let r = 20.0_f64.to_radians();
        let cameras = [0.0_f64, 120.0, 240.0]
            .into_iter()
            .map(|az_deg| {
                let az = az_deg.to_radians();
                let ax = Vector3::new(r.sin() * az.cos(), r.sin() * az.sin(), -r.cos());
                // Rotate -Z to ax: axis = (-Z) x ax = (ax.y, -ax.x, 0)
                let rot = Vector3::new(ax.y, -ax.x, 0.0)
                    .try_normalize(1e-12)
                    .map(|u| u * r)
                    .unwrap_or_else(Vector3::zeros);
                // R_rig2cam maps ax -> -Z, so negate the axis-angle.
                RigCamera {
                    rotation: [-rot.x, -rot.y, -rot.z],
                    ..RigCamera::default()
                }
            })
            .collect();
        let rig = CameraRig {
            cameras,
            blend_width_rad: 0.08,
        };
        let prep = rig.prepare(&vec![lens; 3], &zero_framing());

        // At the exact triple junction, all 3 cameras blend equally (1/3 each).
        match prep.eval_ray(Vector3::new(0.0, 0.0, -1.0)) {
            RigEval::Blend { samples, count } => {
                assert_eq!(count, 3, "triple junction must blend all 3 cameras");
                for s in &samples[..count] {
                    assert!(
                        (s.weight - 1.0 / 3.0).abs() < 1e-6,
                        "expected 1/3 weight, got {}",
                        s.weight
                    );
                }
            }
            other => panic!("expected 3-way Blend at triple junction, got {other:?}"),
        }

        // Sweep smoothly across the triple junction and verify max per-camera weight jump is tiny.
        let mut prev = [0.0_f64; 3];
        for step in 0..=80 {
            let x = -0.10 + 0.20 * (step as f64 / 80.0);
            let ray = Vector3::new(x, 0.005, -1.0).normalize();
            let mut cur = [0.0_f64; 3];
            match prep.eval_ray(ray) {
                RigEval::Single(s) => cur[s.camera] = s.weight,
                RigEval::Blend { samples, count } => {
                    for s in &samples[..count] {
                        cur[s.camera] = s.weight;
                    }
                }
                RigEval::Uncovered => panic!("unexpected uncovered ray"),
            }
            let sum: f64 = cur.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9, "weights must sum to 1: {cur:?}");
            if step > 0 {
                for c in 0..3 {
                    assert!(
                        (cur[c] - prev[c]).abs() < 0.08,
                        "discontinuous weight jump on cam {c} at step {step}: {:?} -> {:?}",
                        prev,
                        cur
                    );
                }
            }
            prev = cur;
        }
    }

    #[test]
    fn so3_inverted_rig_composition_and_delta_avoid_euler_coupling() {
        let sep = 60.0_f64.to_radians();
        let left = RigCamera {
            rotation: RigCamera::rodrigues_from_angles(0.0, -0.5 * sep, std::f64::consts::PI),
            ..RigCamera::default()
        };
        let right = RigCamera {
            rotation: RigCamera::rodrigues_from_angles(0.0, 0.5 * sep, 0.0),
            ..RigCamera::default()
        };
        assert!(
            left.is_inverted(),
            "left camera rolled by π must be inverted"
        );
        assert!(
            !right.is_inverted(),
            "upright right camera must not be inverted"
        );
        assert!(
            (left.axis_yaw_rad() + 0.5 * sep).abs() < 1e-10,
            "inverted left camera must point -30° yaw, got {}°",
            left.axis_yaw_rad().to_degrees()
        );
        assert!(
            left.axis_pitch_rad().abs() < 1e-10,
            "inverted left camera must have ~0° pitch, got {}°",
            left.axis_pitch_rad().to_degrees()
        );
        assert!((right.axis_yaw_rad() - 0.5 * sep).abs() < 1e-10);
        assert!(right.axis_pitch_rad().abs() < 1e-10);

        let rig = CameraRig {
            cameras: vec![left.clone(), right.clone()],
            blend_width_rad: 0.05,
        };
        assert!((rig.dual_yaw_separation_rad().unwrap() - sep).abs() < 1e-10);

        // Apply pure yaw + pitch delta in SO(3) to the inverted camera and verify exact angle change.
        let mut moved = left;
        let dyaw = 5.0_f64.to_radians();
        let dpitch = -3.0_f64.to_radians();
        moved.apply_so3_delta(dpitch, dyaw, 0.0);
        assert!(moved.is_inverted());
        assert!((moved.axis_yaw_rad() - (-0.5 * sep + dyaw)).abs() < 1e-9);
        assert!((moved.axis_pitch_rad() - dpitch).abs() < 1e-9);
    }

    #[test]
    fn compute_max_theta_never_clamps_upward_past_kb4_foldback() {
        // Strong negative k1 causes theta_d'(theta) = 1 + 3*k1*theta^2 to reach 0 at theta = 1/sqrt(60) ≈ 0.129 rad < 0.175.
        let severe = Lens::fisheye(
            1920,
            1080,
            900.0,
            900.0,
            960.0,
            540.0,
            [-20.0, 0.0, 0.0, 0.0],
        );
        let max_t = NormalizedKb4::from_lens(&severe).max_theta;
        let foldback = (1.0_f64 / 60.0).sqrt();
        assert!(
            max_t < foldback,
            "max_theta ({max_t}) must stay strictly below KB4 fold-back ({foldback})"
        );
        let t2 = max_t * max_t;
        let deriv = 1.0 + 3.0 * severe.distortion[0] * t2;
        assert!(
            deriv > 0.0,
            "derivative at max_theta must stay positive: {deriv}"
        );

        // Mid-range foldback (1 + 3*(-1.0)*t^2 = 0 at t = 1/sqrt(3) ≈ 0.577 rad).
        let mid = Lens::fisheye(
            1920,
            1080,
            900.0,
            900.0,
            960.0,
            540.0,
            [-1.0, 0.0, 0.0, 0.0],
        );
        let mid_max = NormalizedKb4::from_lens(&mid).max_theta;
        let mid_fold = (1.0_f64 / 3.0).sqrt();
        assert!(
            mid_max < mid_fold && mid_max > 0.50,
            "mid_max={mid_max}, fold={mid_fold}"
        );
    }

    #[test]
    fn framing_world_to_rig_matches_view_matrix_tilt_roll() {
        let cam = crate::geometry::VirtualCamera::new(&[0.0, 0.0, 0.0], &[0.0, 0.0, -1.0]);
        for &(tilt_deg, roll_deg) in &[
            (0.0_f64, 0.0_f64),
            (17.5, 0.0),
            (-12.0, 0.0),
            (0.0, 6.5),
            (18.0, -4.5),
            (-14.0, 7.2),
        ] {
            let tilt = tilt_deg.to_radians();
            let roll = roll_deg.to_radians();
            let r_w2r = framing_world_to_rig_angles(0.0, tilt, roll);
            let v = crate::geometry::view_matrix(&cam, 0.0, 0.0, tilt as f32, roll as f32);
            let r_ref = v.fixed_view::<3, 3>(0, 0).transpose();

            for r in 0..3 {
                for c in 0..3 {
                    assert!(
                        (r_w2r[(r, c)] - f64::from(r_ref[(r, c)])).abs() < 1e-6,
                        "mismatch at ({r},{c}) for tilt={tilt_deg}°, roll={roll_deg}°: got {}, expected {}",
                        r_w2r[(r, c)],
                        r_ref[(r, c)]
                    );
                }
            }
        }
    }

    #[test]
    fn covers_cam_segment_centered_form_has_zero_false_positives() {
        use crate::projection::interval::Interval;

        let lenses = [
            Lens::fisheye(3840, 2160, 1800.0, 1800.0, 1920.0, 1080.0, [0.0; 4]),
            Lens::fisheye(
                3840,
                2160,
                1800.0,
                1800.0,
                1920.0,
                1080.0,
                [-0.04, 0.008, -0.001, 0.0002],
            ),
            Lens::fisheye(
                1920,
                1080,
                900.0,
                900.0,
                980.0,
                520.0,
                [0.05, -0.02, 0.004, -0.0005],
            ),
            Lens::fisheye(
                1920,
                1080,
                650.0,
                650.0,
                960.0,
                540.0,
                [-0.12, 0.03, -0.005, 0.0005],
            ),
        ];

        let mut seed = 0xC0FE_BABE_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as u32) as f64 / u32::MAX as f64
        };

        let mut accepted = 0_usize;
        for lens in &lenses {
            let rig = CameraRig::single().prepare(std::slice::from_ref(lens), &Framing::default());
            let cam = &rig.cameras[0];
            for _ in 0..4_000 {
                let ax = (next() - 0.5) * 3.0;
                let ay = (next() - 0.5) * 2.2;
                let az = -0.2 - next() * 1.5;
                let bx = (next() - 0.5) * 3.0;
                let by = (next() - 0.5) * 2.2;
                let bz = -0.2 - next() * 1.5;
                let a = [
                    Interval::point(ax),
                    Interval::point(ay),
                    Interval::point(az),
                ];
                let b = [
                    Interval::point(bx),
                    Interval::point(by),
                    Interval::point(bz),
                ];
                if cam.covers_cam_segment(a, b) {
                    accepted += 1;
                    for k in 0..=64 {
                        let t = k as f64 / 64.0;
                        let ray = Vector3::new(
                            ax + (bx - ax) * t,
                            ay + (by - ay) * t,
                            az + (bz - az) * t,
                        );
                        assert!(
                            cam.covers_cam_ray(ray),
                            "covers_cam_segment false positive at t={t} for ray={ray:?}"
                        );
                    }
                }
            }
        }
        assert!(
            accepted > 1_000,
            "expected substantial accepted segments, got {accepted}"
        );

        // Near-pi/2 fallback must evaluate the KB4 polynomial in interval arithmetic so
        // 1-ULP rounding at the sensor edge cannot produce a false positive.
        let edge_lens = Lens::fisheye(
            1000,
            1000,
            111.195_066_392_617_4,
            111.195_066_392_617_4,
            500.0,
            500.0,
            [
                0.0,
                3.745_914_056_761_719,
                -2.807_361_691_708_411,
                0.572_746_580_056_902_9,
            ],
        );
        let edge_rig =
            CameraRig::single().prepare(std::slice::from_ref(&edge_lens), &Framing::default());
        let edge_cam = &edge_rig.cameras[0];
        let ray = Vector3::new(1.0, 0.0, 0.0);
        if !edge_cam.covers_cam_ray(ray) {
            assert!(
                !edge_cam.covers_cam_ray_interval([
                    Interval::point(1.0),
                    Interval::point(0.0),
                    Interval::point(0.0),
                ]),
                "near-pi/2 fallback accepted a ray rejected by covers_cam_ray"
            );
        }
    }
}
