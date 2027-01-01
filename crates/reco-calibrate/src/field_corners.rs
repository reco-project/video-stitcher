//! Optional field-corner geometry for closed-form rig leveling and blind optical refinement.
//!
//! Operates directly on `S²` unit rays so corners remain valid past 180° horizontal
//! bearing (near corners behind the camera) and under inverted camera mounts.
//! Any visible axis-aligned rectangle on the field plane (full pitch, half-pitch,
//! penalty box, etc.) yields the same vanishing directions without assuming field
//! dimensions or aspect ratio.

use nalgebra::Vector3;
use reco_core::calibration::{Calibration, FieldCorners, Framing};
use reco_core::projection::{RigPoint, SourcePoint, spherical_map::rodrigues_matrix};
use serde::{Deserialize, Serialize};

use crate::CalibrateError;

/// Maximum angular deviation from 90° between touchline and goal-line vanishing
/// directions accepted for standalone closed-form leveling.
const MAX_LEVELING_ORTHO_ERROR_DEG: f64 = 35.0;

fn default_true() -> bool {
    true
}

/// Optional field-corner constraints for rig leveling and blind optical refinement.
///
/// Wraps canonical [`FieldCorners`] (`[far_left, far_right, near_right, near_left]`
/// plus optional `far_mid` / `near_mid`) with a persistence flag indicating whether
/// the rectangle covers the full field perimeter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldCornerConstraints {
    /// Four canonically ordered field corners and optional touchline midpoints.
    pub corners: FieldCorners,
    /// Whether `corners` represent the full field perimeter (default `true`).
    ///
    /// Set to `false` when supplying an interior rectangle (e.g. half-pitch or
    /// penalty box) so calibration levels the rig without persisting a partial
    /// rectangle onto [`Calibration::field_corners`].
    #[serde(default = "default_true")]
    pub is_full_field: bool,
}

/// Convert a full-resolution pixel coordinate `(camera, [x, y])` into a normalized
/// [`SourcePoint`] using pixel-center convention `[(x + 0.5) / w, (y + 0.5) / h]`.
pub(crate) fn pixel_to_source_point(
    label: &str,
    camera: usize,
    [x, y]: [f64; 2],
    source_dims: &[[u32; 2]],
) -> Result<SourcePoint, CalibrateError> {
    let &[w, h] = source_dims.get(camera).ok_or_else(|| {
        CalibrateError::InvalidConfig(format!(
            "{label}: camera index {camera} out of range (have {})",
            source_dims.len()
        ))
    })?;
    if w == 0 || h == 0 {
        return Err(CalibrateError::InvalidConfig(format!(
            "{label}: camera {camera} has zero dimensions"
        )));
    }
    let (wf, hf) = (f64::from(w), f64::from(h));
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 || x > wf - 0.5 || y > hf - 0.5 {
        return Err(CalibrateError::InvalidConfig(format!(
            "{label}: pixel ({x}, {y}) outside camera {camera} bounds {w}x{h}"
        )));
    }
    Ok(SourcePoint {
        camera,
        position: [(x + 0.5) / wf, (y + 0.5) / hf],
    })
}

/// Validate a single normalized [`SourcePoint`].
pub(crate) fn validate_source_point(
    label: &str,
    p: SourcePoint,
    camera_count: usize,
) -> Result<(), CalibrateError> {
    if p.camera >= camera_count {
        return Err(CalibrateError::InvalidConfig(format!(
            "{label}: camera index {} out of range (expected < {camera_count})",
            p.camera
        )));
    }
    if !p
        .position
        .iter()
        .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    {
        return Err(CalibrateError::InvalidConfig(format!(
            "{label}: normalized coordinates {:?} must be finite and in [0, 1]",
            p.position
        )));
    }
    Ok(())
}

/// Validate a single [`RigPoint`] (on-sensor [`SourcePoint`] or finite non-zero rig ray).
pub(crate) fn validate_rig_point(
    label: &str,
    p: RigPoint,
    camera_count: usize,
) -> Result<(), CalibrateError> {
    match p {
        RigPoint::Source(sp) => validate_source_point(label, sp, camera_count),
        RigPoint::Ray(dir) => {
            if !dir.iter().all(|v| v.is_finite())
                || Vector3::from(dir).try_normalize(1e-9).is_none()
            {
                return Err(CalibrateError::InvalidConfig(format!(
                    "{label}: rig ray {dir:?} must be finite and non-zero"
                )));
            }
            Ok(())
        }
    }
}

impl FieldCornerConstraints {
    /// Create full-field constraints from canonical [`FieldCorners`].
    pub fn new(corners: FieldCorners) -> Self {
        Self {
            corners,
            is_full_field: true,
        }
    }

    /// Mark whether these corners represent the full field perimeter (`true`) or an
    /// interior rectangle used only for leveling/optical refinement (`false`).
    pub fn with_full_field(mut self, is_full_field: bool) -> Self {
        self.is_full_field = is_full_field;
        self
    }

    /// Convert full-resolution source pixel coordinates `(camera, [x, y])` into normalized
    /// [`FieldCornerConstraints`] using pixel-center convention `[(x + 0.5) / w, (y + 0.5) / h]`.
    pub fn from_pixels(
        corners: [(usize, [f64; 2]); 4],
        far_mid: Option<(usize, [f64; 2])>,
        near_mid: Option<(usize, [f64; 2])>,
        source_dims: &[[u32; 2]],
    ) -> Result<Self, CalibrateError> {
        let names = ["far_left", "far_right", "near_right", "near_left"];
        let normalized = [
            pixel_to_source_point(names[0], corners[0].0, corners[0].1, source_dims)?,
            pixel_to_source_point(names[1], corners[1].0, corners[1].1, source_dims)?,
            pixel_to_source_point(names[2], corners[2].0, corners[2].1, source_dims)?,
            pixel_to_source_point(names[3], corners[3].0, corners[3].1, source_dims)?,
        ];
        Ok(Self {
            corners: FieldCorners {
                corners: normalized.map(RigPoint::Source),
                far_mid: far_mid
                    .map(|(cam, xy)| pixel_to_source_point("far_mid", cam, xy, source_dims))
                    .transpose()?,
                near_mid: near_mid
                    .map(|(cam, xy)| pixel_to_source_point("near_mid", cam, xy, source_dims))
                    .transpose()?,
            },
            is_full_field: true,
        })
    }

    /// Validate corner anchors (camera indices, normalized `[0, 1]` coordinates, or finite
    /// non-zero rays) and optional on-sensor touchline midpoints.
    pub fn validate(&self, camera_count: usize) -> Result<(), CalibrateError> {
        validate_field_corners(&self.corners, camera_count)
    }
}

pub(crate) fn validate_field_corners(
    field: &FieldCorners,
    camera_count: usize,
) -> Result<(), CalibrateError> {
    let names = ["far_left", "far_right", "near_right", "near_left"];
    for (name, &pt) in names.iter().zip(&field.corners) {
        validate_rig_point(name, pt, camera_count)?;
    }
    if let Some(pt) = field.far_mid {
        validate_source_point("far_mid", pt, camera_count)?;
        reject_duplicate_midpoint("far_mid", pt, field.corners[0], field.corners[1])?;
    }
    if let Some(pt) = field.near_mid {
        validate_source_point("near_mid", pt, camera_count)?;
        reject_duplicate_midpoint("near_mid", pt, field.corners[3], field.corners[2])?;
    }
    Ok(())
}

fn reject_duplicate_midpoint(
    name: &str,
    mid: SourcePoint,
    endpoint_a: RigPoint,
    endpoint_b: RigPoint,
) -> Result<(), CalibrateError> {
    const MIN_ENDPOINT_SEP: f64 = 1e-4;
    let close = |p: SourcePoint, q: RigPoint| {
        q.as_source().is_some_and(|q| {
            p.camera == q.camera
                && ((p.position[0] - q.position[0]).hypot(p.position[1] - q.position[1])
                    < MIN_ENDPOINT_SEP)
        })
    };
    if close(mid, endpoint_a) || close(mid, endpoint_b) {
        return Err(CalibrateError::InvalidConfig(format!(
            "{name} must be distinct from the touchline corner endpoints"
        )));
    }
    Ok(())
}

/// Optional manual overrides for calibrated [`Framing`] angles (radians).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FramingOverride {
    /// Override `framing.yaw` in radians.
    pub yaw: Option<f64>,
    /// Override `framing.tilt` in radians (positive tilts down toward the field).
    pub tilt: Option<f64>,
    /// Override `framing.roll` in radians.
    pub roll: Option<f64>,
}

impl FramingOverride {
    /// Validate that every supplied override angle is finite.
    pub fn validate(&self) -> Result<(), CalibrateError> {
        for (name, value) in [
            ("rig_yaw", self.yaw),
            ("rig_tilt", self.tilt),
            ("rig_roll", self.roll),
        ] {
            if let Some(v) = value
                && !v.is_finite()
            {
                return Err(CalibrateError::InvalidConfig(format!(
                    "{name} override must be finite"
                )));
            }
        }
        Ok(())
    }

    /// Apply any present overrides onto `framing`.
    pub fn apply(&self, framing: &mut Framing) {
        if let Some(yaw) = self.yaw {
            framing.yaw = yaw;
        }
        if let Some(tilt) = self.tilt {
            framing.tilt = tilt;
        }
        if let Some(roll) = self.roll {
            framing.roll = roll;
        }
    }
}

/// Closed-form rig framing and geometric diagnostics derived from field corners on `S²`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldLeveling {
    /// Gravity-leveled and touchline-aligned framing (`yaw`, `tilt`, `roll` in radians).
    pub framing: Framing,
    /// Signed angular deviation from 90° between touchline and goal-line vanishing directions (radians).
    pub orthogonality_error_rad: f64,
    /// Signed out-of-plane great-circle bow of `far_mid` relative to the far touchline (radians).
    pub far_mid_bow_rad: Option<f64>,
    /// Signed out-of-plane great-circle bow of `near_mid` relative to the near touchline (radians).
    pub near_mid_bow_rad: Option<f64>,
}

/// Evaluated vanishing directions and touchline planes in rig space.
pub(crate) struct RayGeometry {
    pub(crate) vx: Vector3<f64>,
    pub(crate) vy: Vector3<f64>,
    pub(crate) n_far: Vector3<f64>,
    pub(crate) n_near: Vector3<f64>,
    pub(crate) u_rig: Vector3<f64>,
}

/// Compute vanishing directions and pitch normal from 4 ordered rig-space rays
/// `[far_left, far_right, near_right, near_left]`.
///
/// Works for arbitrary horizontal bearing (including `> 180°` near corners behind
/// the camera) and inverted mounts because all orientation checks use monotonic
/// `S²` dot products rather than perspective `z < 0` assumptions.
pub(crate) fn evaluate_rays(rays: [Vector3<f64>; 4]) -> Result<RayGeometry, String> {
    let mut p = [Vector3::zeros(); 4];
    for (dst, src) in p.iter_mut().zip(rays) {
        if !src.iter().all(|v| v.is_finite()) {
            return Err("field corner ray is non-finite".into());
        }
        *dst = src
            .try_normalize(1e-9)
            .ok_or("field corner ray has zero length")?;
    }

    // Strict spherical convexity for ordered cycle [FL, FR, NR, NL] seen from above the pitch.
    // Every cyclic edge plane `p[i] x p[(i+1)%4]` puts both opposite vertices strictly positive,
    // even when near corners sit behind the camera (> 180 deg span).
    for i in 0..4 {
        let edge_normal = p[i]
            .cross(&p[(i + 1) % 4])
            .try_normalize(1e-9)
            .ok_or("field corners are collinear or duplicated")?;
        if edge_normal.dot(&p[(i + 2) % 4]) <= 1e-6 || edge_normal.dot(&p[(i + 3) % 4]) <= 1e-6 {
            return Err(
                "field corners must form a convex rectangle ordered [far_left, far_right, near_right, near_left]".into(),
            );
        }
    }

    let [p_fl, p_fr, p_nr, p_nl] = p;
    let n_far = p_fl
        .cross(&p_fr)
        .try_normalize(1e-9)
        .ok_or("far touchline corners are collinear")?;
    let n_near = p_nl
        .cross(&p_nr)
        .try_normalize(1e-9)
        .ok_or("near touchline corners are collinear")?;
    let n_left = p_nl
        .cross(&p_fl)
        .try_normalize(1e-9)
        .ok_or("left goal-line corners are collinear")?;
    let n_right = p_nr
        .cross(&p_fr)
        .try_normalize(1e-9)
        .ok_or("right goal-line corners are collinear")?;

    let mut vx = n_far
        .cross(&n_near)
        .try_normalize(1e-9)
        .ok_or("touchlines do not define a vanishing direction")?;
    let sx_far = vx.dot(&(p_fr - p_fl));
    let sx_near = vx.dot(&(p_nr - p_nl));
    if sx_far.abs() <= 1e-6 || sx_near.abs() <= 1e-6 || sx_far.signum() != sx_near.signum() {
        return Err("touchline corners have inconsistent left-to-right ordering".into());
    }
    if sx_far < 0.0 {
        vx = -vx;
    }

    let mut vy = n_left
        .cross(&n_right)
        .try_normalize(1e-9)
        .ok_or("goal lines do not define a vanishing direction")?;
    let sy_left = vy.dot(&(p_fl - p_nl));
    let sy_right = vy.dot(&(p_fr - p_nr));
    if sy_left.abs() <= 1e-6 || sy_right.abs() <= 1e-6 || sy_left.signum() != sy_right.signum() {
        return Err("goal-line corners have inconsistent near-to-far ordering".into());
    }
    if sy_left < 0.0 {
        vy = -vy;
    }

    // +X_world (vx) x (-Z_world) (vy) = +Y_world (upward normal to field plane).
    let u_rig = vx
        .cross(&vy)
        .try_normalize(1e-9)
        .ok_or("vanishing directions are collinear")?;
    if !p.iter().all(|ray| u_rig.dot(ray) < -1e-4) {
        return Err("all four field corners must lie below the camera horizon plane".into());
    }

    Ok(RayGeometry {
        vx,
        vy,
        n_far,
        n_near,
        u_rig,
    })
}

fn level_from_geometry(geom: &RayGeometry) -> Result<FieldLeveling, CalibrateError> {
    let orthogonality_error_rad = geom.vx.dot(&geom.vy).clamp(-1.0, 1.0).asin();
    if orthogonality_error_rad.abs() > MAX_LEVELING_ORTHO_ERROR_DEG.to_radians() {
        return Err(CalibrateError::Alignment(format!(
            "field corners are not rectangular (vanishing directions deviate by {:.1} deg from 90 deg)",
            orthogonality_error_rad.to_degrees().abs()
        )));
    }
    let cos_roll = geom.u_rig.y.hypot(geom.u_rig.z);
    if cos_roll <= 1e-4 {
        return Err(CalibrateError::Alignment(
            "field normal hits the 90 deg roll singularity".into(),
        ));
    }
    // Matches `R_world2rig = Rx(+tilt) * Rz(+roll) * Ry(-yaw)` in `reco-core::projection::camera_rig`:
    //   R_world2rig * (0, 1, 0)^T = (-sin(roll), cos(roll)*cos(tilt), cos(roll)*sin(tilt))^T.
    let tilt = geom.u_rig.z.atan2(geom.u_rig.y);
    let roll = (-geom.u_rig.x).clamp(-1.0, 1.0).asin();

    // Anchor yaw on `vx` (touchlines, well-conditioned) rather than `vy` (goal lines,
    // which amplify yaw noise by ~L/(4H) at low mast heights).
    let vx_leveled =
        rodrigues_matrix([0.0, 0.0, -roll]) * rodrigues_matrix([-tilt, 0.0, 0.0]) * geom.vx;
    let yaw = vx_leveled.z.atan2(vx_leveled.x);
    if !yaw.is_finite() || !tilt.is_finite() || !roll.is_finite() {
        return Err(CalibrateError::Alignment(
            "non-finite framing angles from field corners".into(),
        ));
    }
    Ok(FieldLeveling {
        framing: Framing { yaw, tilt, roll },
        orthogonality_error_rad,
        far_mid_bow_rad: None,
        near_mid_bow_rad: None,
    })
}

/// Derive closed-form [`Framing`] (`yaw`, `tilt`, `roll`) directly from four rig-space rays
/// ordered `[far_left, far_right, near_right, near_left]`.
///
/// Suitable for GUI or external consumers that pick rays on an uncropped panoramic
/// canvas (including when a corner lies outside sensor bounds or > 180° behind the camera).
pub fn level_framing_from_rays(rays: [Vector3<f64>; 4]) -> Result<FieldLeveling, CalibrateError> {
    let geom = evaluate_rays(rays).map_err(CalibrateError::Alignment)?;
    level_from_geometry(&geom)
}

/// Derive closed-form [`Framing`] (`yaw`, `tilt`, `roll`) and touchline-bow diagnostics
/// from canonical [`FieldCorners`] (supporting mixed [`RigPoint::Source`] and off-texture
/// [`RigPoint::Ray`] corners) on any validated [`Calibration`].
pub fn level_framing_from_field_corners(
    cal: &Calibration,
    field_corners: &FieldCorners,
) -> Result<FieldLeveling, CalibrateError> {
    cal.validate()
        .map_err(|e| CalibrateError::InvalidConfig(e.to_string()))?;
    validate_field_corners(field_corners, cal.projection.camera_count())?;

    let unproject_corner = |label: &str, pt: RigPoint| -> Result<Vector3<f64>, CalibrateError> {
        cal.unproject_rig_point_rig(pt)
            .map_err(|e| CalibrateError::Alignment(format!("{label}: {e}")))
    };
    let unproject_mid = |label: &str, pt: SourcePoint| -> Result<Vector3<f64>, CalibrateError> {
        cal.unproject_source_ray_rig(pt)
            .map_err(|e| CalibrateError::Alignment(format!("{label}: {e}")))
    };
    let names = ["far_left", "far_right", "near_right", "near_left"];
    let rays = [
        unproject_corner(names[0], field_corners.corners[0])?,
        unproject_corner(names[1], field_corners.corners[1])?,
        unproject_corner(names[2], field_corners.corners[2])?,
        unproject_corner(names[3], field_corners.corners[3])?,
    ];
    let geom = evaluate_rays(rays).map_err(CalibrateError::Alignment)?;
    let mut leveling = level_from_geometry(&geom)?;
    if let Some(pt) = field_corners.far_mid {
        let p_fm = unproject_mid("far_mid", pt)?;
        if (p_fm - rays[0]).norm() < 1e-3 || (p_fm - rays[1]).norm() < 1e-3 {
            return Err(CalibrateError::InvalidConfig(
                "far_mid coincides with a far touchline corner".into(),
            ));
        }
        leveling.far_mid_bow_rad = Some(geom.n_far.dot(&p_fm).clamp(-1.0, 1.0).asin());
    }
    if let Some(pt) = field_corners.near_mid {
        let p_nm = unproject_mid("near_mid", pt)?;
        if (p_nm - rays[3]).norm() < 1e-3 || (p_nm - rays[2]).norm() < 1e-3 {
            return Err(CalibrateError::InvalidConfig(
                "near_mid coincides with a near touchline corner".into(),
            ));
        }
        leveling.near_mid_bow_rad = Some(geom.n_near.dot(&p_nm).clamp(-1.0, 1.0).asin());
    }
    Ok(leveling)
}

/// Evaluate off-texture-safe smooth unitless geometric residuals for the direct blind solver:
/// - `[vx . vy]` orthogonality residual **only when all 4 corners are `RigPoint::Source`**
///   (never allowing an extrapolated `RigPoint::Ray` to bias lens intrinsics),
/// - `[n_far . p_fm]` bow residual whenever `far_mid` is present and `far_left`/`far_right`
///   are both `RigPoint::Source` (even if near corners are off-texture rays),
/// - `[n_near . p_nm]` bow residual whenever `near_mid` is present and `near_left`/`near_right`
///   are both `RigPoint::Source`.
///
/// Returns `Ok(None)` when a trial lens step pushes any active on-sensor point outside the
/// optical domain or makes the active geometry degenerate (signaling `Trf` to contract its
/// trust region).
pub(crate) fn solver_residuals(
    cal: &Calibration,
    field: &FieldCorners,
) -> Result<Option<[Option<f64>; 3]>, String> {
    let sources = field.corners.map(RigPoint::as_source);
    let ortho = if let [Some(fl), Some(fr), Some(nr), Some(nl)] = sources {
        let mut rays = [Vector3::zeros(); 4];
        for (slot, pt) in rays.iter_mut().zip([fl, fr, nr, nl]) {
            let Ok(ray) = cal.unproject_source_ray_rig(pt) else {
                return Ok(None);
            };
            *slot = ray;
        }
        let Ok(geom) = evaluate_rays(rays) else {
            return Ok(None);
        };
        Some(geom.vx.dot(&geom.vy))
    } else {
        None
    };

    let touchline_bow = |mid: Option<SourcePoint>,
                         left: Option<SourcePoint>,
                         right: Option<SourcePoint>|
     -> Option<Option<f64>> {
        let (Some(mid_pt), Some(left_pt), Some(right_pt)) = (mid, left, right) else {
            return Some(None);
        };
        let p_left = cal.unproject_source_ray_rig(left_pt).ok()?;
        let p_right = cal.unproject_source_ray_rig(right_pt).ok()?;
        let p_mid = cal.unproject_source_ray_rig(mid_pt).ok()?;
        if (p_mid - p_left).norm() < 1e-3 || (p_mid - p_right).norm() < 1e-3 {
            return None;
        }
        let normal = p_left.cross(&p_right).try_normalize(1e-9)?;
        Some(Some(normal.dot(&p_mid)))
    };

    let Some(far_bow) = touchline_bow(field.far_mid, sources[0], sources[1]) else {
        return Ok(None);
    };
    let Some(near_bow) = touchline_bow(field.near_mid, sources[3], sources[2]) else {
        return Ok(None);
    };

    Ok(Some([ortho, far_bow, near_bow]))
}

/// Number of active on-sensor scalar geometric residual terms emitted by [`solver_residuals`].
pub(crate) fn solver_residual_count(field: &FieldCorners) -> usize {
    let all_source = field.corners.iter().all(|c| c.as_source().is_some());
    let far_bow = field.far_mid.is_some()
        && field.corners[0].as_source().is_some()
        && field.corners[1].as_source().is_some();
    let near_bow = field.near_mid.is_some()
        && field.corners[3].as_source().is_some()
        && field.corners[2].as_source().is_some();
    usize::from(all_source) + usize::from(far_bow) + usize::from(near_bow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::Lens;
    use reco_core::projection::{CameraRig, Cylinder, RigCamera, camera_rig::NormalizedKb4};

    fn framing_world_to_rig(f: Framing) -> nalgebra::Matrix3<f64> {
        let r_yaw = rodrigues_matrix([0.0, f.yaw, 0.0]);
        let r_tilt = rodrigues_matrix([-f.tilt, 0.0, 0.0]);
        let r_roll = rodrigues_matrix([0.0, 0.0, -f.roll]);
        (r_yaw * r_roll * r_tilt).transpose()
    }

    /// Project a 3D world point on the field plane (`y = -height`) into rig rays for a given framing.
    fn world_rect_to_rig_rays(
        rect_xz: [(f64, f64); 4],
        height: f64,
        framing: Framing,
    ) -> [Vector3<f64>; 4] {
        let r_w2r = framing_world_to_rig(framing);
        rect_xz.map(|(x, z)| r_w2r * Vector3::new(x, -height, z).normalize())
    }

    #[test]
    fn closed_form_recovers_arbitrary_yaw_tilt_roll_and_wide_behind_camera_corners() {
        let rects = [
            // Centered full pitch
            [(-52.5, -73.0), (52.5, -73.0), (52.5, -5.0), (-52.5, -5.0)],
            // Off-center interior rectangle (e.g. half-pitch / penalty box)
            [(-20.0, -73.0), (20.0, -73.0), (20.0, -56.5), (-20.0, -56.5)],
            // Near corners behind camera (> 180 deg horizontal span)
            [(-52.5, -67.0), (52.5, -67.0), (52.5, 2.0), (-52.5, 2.0)],
        ];
        let framings = [
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
            Framing {
                yaw: 0.18,
                tilt: 0.35,
                roll: -0.09,
            },
            Framing {
                yaw: -0.42,
                tilt: 0.72, // ~41 deg steep balcony/mast
                roll: 0.21,
            },
            Framing {
                yaw: 1.1,
                tilt: -0.12,
                roll: -0.30,
            },
        ];
        for rect in rects {
            for truth in framings {
                let rays = world_rect_to_rig_rays(rect, 6.0, truth);
                let res = level_framing_from_rays(rays).unwrap();
                assert!(
                    (res.framing.yaw - truth.yaw).abs() < 1e-10,
                    "yaw mismatch: got {}, expected {} for {truth:?}",
                    res.framing.yaw,
                    truth.yaw
                );
                assert!(
                    (res.framing.tilt - truth.tilt).abs() < 1e-10,
                    "tilt mismatch: got {}, expected {} for {truth:?}",
                    res.framing.tilt,
                    truth.tilt
                );
                assert!(
                    (res.framing.roll - truth.roll).abs() < 1e-10,
                    "roll mismatch: got {}, expected {} for {truth:?}",
                    res.framing.roll,
                    truth.roll
                );
                assert!(res.orthogonality_error_rad.abs() < 1e-10);
            }
        }
    }

    #[test]
    fn source_point_leveling_works_with_inverted_dual_rig_and_mono_cylinder() {
        let lens = Lens::fisheye(
            3840,
            2160,
            1650.0,
            1650.0,
            1920.0,
            1080.0,
            [-0.04, 0.01, 0.0, 0.0],
        );
        // Dual camera rig with camera 0 inverted (roll = PI) and camera 1 upright.
        let rig = CameraRig {
            cameras: vec![
                RigCamera {
                    rotation: RigCamera::rodrigues_from_angles(
                        0.0,
                        -32.0_f64.to_radians(),
                        std::f64::consts::PI,
                    ),
                    seam_bias_rad: 0.0,
                },
                RigCamera {
                    rotation: RigCamera::rodrigues_from_angles(0.02, 32.0_f64.to_radians(), -0.03),
                    seam_bias_rad: 0.0,
                },
            ],
            blend_width_rad: 0.05,
        };
        let truth = Framing {
            yaw: -0.14,
            tilt: 0.31,
            roll: 0.07,
        };
        let cal = Calibration::new(
            vec![lens.clone(), lens.clone()],
            rig.clone(),
            Framing::default(),
        );
        let optics = NormalizedKb4::from_lens(&lens);
        let r_w2r = framing_world_to_rig(truth);
        let project_cam = |cam: usize, x: f64, z: f64| -> SourcePoint {
            let ray_rig = r_w2r * Vector3::new(x, -8.0, z).normalize();
            let ray_cam = rig.cameras[cam].r_rig_to_cam() * ray_rig;
            let uv = optics
                .project_ray(ray_cam)
                .expect("corner inside camera FOV");
            SourcePoint {
                camera: cam,
                position: uv,
            }
        };
        let field = FieldCorners {
            corners: [
                project_cam(0, -40.0, -70.0),
                project_cam(1, 40.0, -70.0),
                project_cam(1, 40.0, -14.0),
                project_cam(0, -40.0, -14.0),
            ]
            .map(RigPoint::Source),
            // Put far_mid strictly inside camera 1 (not in overlap) to confirm no overlap assumption.
            far_mid: Some(project_cam(1, 15.0, -70.0)),
            near_mid: Some(project_cam(0, -10.0, -14.0)),
        };
        let res = level_framing_from_field_corners(&cal, &field).unwrap();
        assert!((res.framing.yaw - truth.yaw).abs() < 1e-8);
        assert!((res.framing.tilt - truth.tilt).abs() < 1e-8);
        assert!((res.framing.roll - truth.roll).abs() < 1e-8);
        assert!(res.far_mid_bow_rad.unwrap().abs() < 1e-8);
        assert!(res.near_mid_bow_rad.unwrap().abs() < 1e-8);

        // Mixed Source (far touchline) + off-texture Ray (near touchline) levels cleanly and
        // activates only the far_mid bow residual (never ortho or near_mid bow).
        let ray_nr = cal.unproject_rig_point_rig(field.corners[2]).unwrap();
        let ray_nl = cal.unproject_rig_point_rig(field.corners[3]).unwrap();
        let mixed = FieldCorners {
            corners: [
                field.corners[0],
                field.corners[1],
                RigPoint::Ray([ray_nr.x, ray_nr.y, ray_nr.z]),
                RigPoint::Ray([ray_nl.x, ray_nl.y, ray_nl.z]),
            ],
            far_mid: field.far_mid,
            near_mid: field.near_mid,
        };
        let mixed_res = level_framing_from_field_corners(&cal, &mixed).unwrap();
        assert!((mixed_res.framing.yaw - truth.yaw).abs() < 1e-8);
        assert!((mixed_res.framing.tilt - truth.tilt).abs() < 1e-8);
        assert!((mixed_res.framing.roll - truth.roll).abs() < 1e-8);
        assert!(mixed_res.far_mid_bow_rad.unwrap().abs() < 1e-8);
        assert!(mixed_res.near_mid_bow_rad.unwrap().abs() < 1e-8);
        assert_eq!(solver_residual_count(&mixed), 1);
        let [ortho, far_bow, near_bow] = solver_residuals(&cal, &mixed).unwrap().unwrap();
        assert!(ortho.is_none());
        assert!(far_bow.unwrap().abs() < 1e-8);
        assert!(near_bow.is_none());

        // Off-texture corners with no eligible on-sensor midpoint emit zero residuals.
        let no_res = FieldCorners {
            far_mid: None,
            ..mixed.clone()
        };
        assert_eq!(solver_residual_count(&no_res), 0);
        assert_eq!(
            solver_residuals(&cal, &no_res).unwrap().unwrap(),
            [None, None, None]
        );

        // Mono cylindrical panorama with > 180 deg behind-camera near corners.
        let cyl = Calibration::new(
            vec![Lens::flat(4096, 2048)],
            Cylinder {
                lon_min: -std::f64::consts::PI,
                lon_max: std::f64::consts::PI,
                v_min: -4.0,
                v_max: 4.0,
            },
            Framing::default(),
        );
        let cyl_truth = Framing {
            yaw: 0.22,
            tilt: 0.18,
            roll: -0.06,
        };
        let r_cyl = framing_world_to_rig(cyl_truth);
        let cyl_pt = |x: f64, z: f64| -> SourcePoint {
            let ray = r_cyl * Vector3::new(x, -3.0, z).normalize();
            let lon = ray.x.atan2(-ray.z);
            let v = ray.y / ray.x.hypot(ray.z);
            SourcePoint {
                camera: 0,
                position: [
                    (lon + std::f64::consts::PI) / std::f64::consts::TAU,
                    (4.0 - v) / 8.0,
                ],
            }
        };
        let cyl_field = FieldCorners::new(
            [
                cyl_pt(-50.0, -68.0),
                cyl_pt(50.0, -68.0),
                cyl_pt(50.0, 2.0),
                cyl_pt(-50.0, 2.0),
            ]
            .map(RigPoint::Source),
        );
        let cyl_res = level_framing_from_field_corners(&cyl, &cyl_field).unwrap();
        assert!((cyl_res.framing.yaw - cyl_truth.yaw).abs() < 1e-8);
        assert!((cyl_res.framing.tilt - cyl_truth.tilt).abs() < 1e-8);
        assert!((cyl_res.framing.roll - cyl_truth.roll).abs() < 1e-8);
    }

    #[test]
    fn rejects_reversed_bowtie_horizon_and_out_of_bounds_inputs() {
        let valid = world_rect_to_rig_rays(
            [(-52.5, -73.0), (52.5, -73.0), (52.5, -5.0), (-52.5, -5.0)],
            6.0,
            Framing::default(),
        );
        // Reversed (counter-clockwise) order is rejected.
        let reversed = [valid[0], valid[3], valid[2], valid[1]];
        assert!(level_framing_from_rays(reversed).is_err());

        // Bowtie / crossed diagonal order is rejected.
        let bowtie = [valid[0], valid[2], valid[1], valid[3]];
        assert!(level_framing_from_rays(bowtie).is_err());

        // Duplicate corners are rejected.
        assert!(level_framing_from_rays([valid[0], valid[0], valid[2], valid[3]]).is_err());

        // Corners above the horizon (mirrored ceiling) are rejected.
        let above = valid.map(|v| Vector3::new(v.x, -v.y, v.z));
        assert!(level_framing_from_rays(above).is_err());

        // Out-of-bounds pixel conversion is rejected.
        assert!(
            FieldCornerConstraints::from_pixels(
                [
                    (0, [100.0, 100.0]),
                    (1, [3840.0, 100.0]),
                    (1, [100.0, 200.0]),
                    (0, [100.0, 200.0])
                ],
                None,
                None,
                &[[3840, 2160], [3840, 2160]],
            )
            .is_err()
        );

        // Duplicate touchline midpoints (equal to a corner endpoint) are rejected.
        let mut dup_mid = FieldCornerConstraints::from_pixels(
            [
                (0, [100.0, 100.0]),
                (1, [300.0, 100.0]),
                (1, [300.0, 200.0]),
                (0, [100.0, 200.0]),
            ],
            Some((0, [100.0, 100.0])),
            None,
            &[[3840, 2160], [3840, 2160]],
        )
        .unwrap();
        assert!(dup_mid.validate(2).is_err());
        dup_mid.corners.far_mid = None;
        dup_mid.corners.near_mid = dup_mid.corners.corners[2].as_source();
        assert!(dup_mid.validate(2).is_err());
    }

    #[test]
    fn canonicalized_off_center_wide_pitch_recovers_zero_yaw_under_identity_and_tilted_rolled_framing()
     {
        let ground = [(-80.0, -67.0), (25.0, -67.0), (25.0, 1.0), (-80.0, 1.0)];
        for truth in [
            Framing::default(),
            Framing {
                yaw: 0.0,
                tilt: 0.28,
                roll: -0.14,
            },
        ] {
            let cal = Calibration::new(
                vec![Lens::flat(4096, 2048)],
                Cylinder {
                    lon_min: -std::f64::consts::PI,
                    lon_max: std::f64::consts::PI,
                    v_min: -4.0,
                    v_max: 4.0,
                },
                Framing::default(),
            );
            let rays = world_rect_to_rig_rays(ground, 2.0, truth);
            let rig_pts = rays.map(|r| RigPoint::Ray([r.x, r.y, r.z]));
            // Permute out of order (starting from near_left, the exact failure mode)
            let canonical = cal
                .canonicalize_field_corners([rig_pts[3], rig_pts[0], rig_pts[1], rig_pts[2]])
                .unwrap();
            assert_eq!(canonical, rig_pts);
            let leveled =
                level_framing_from_field_corners(&cal, &FieldCorners::new(canonical)).unwrap();
            assert!(
                leveled.framing.yaw.abs() < 1e-8,
                "expected 0 yaw, got {} deg",
                leveled.framing.yaw.to_degrees()
            );
            assert!((leveled.framing.tilt - truth.tilt).abs() < 1e-8);
            assert!((leveled.framing.roll - truth.roll).abs() < 1e-8);
        }
    }
}
