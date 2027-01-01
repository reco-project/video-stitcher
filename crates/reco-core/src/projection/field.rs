//! Calibrated four-corner image support, shared by editors and detection consumers.
//!
//! Edges are the minor great-circle arcs between observed virtual-camera rays. They appear straight in a perspective view and generally curved in raw lens images. This defines image support, not a physical field pose or scale.

use nalgebra::{Matrix4, Perspective3, Vector3, Vector4};

use super::{PreparedInput, RigPoint, SourceMapError, SourcePoint};
use crate::calibration::{Calibration, CalibrationError};
use crate::geometry::{FAR_PLANE, NEAR_PLANE, RenderPose, view_matrix};
use crate::render::viewport::ViewportSize;

fn valid_point(point: [f64; 2]) -> bool {
    point
        .iter()
        .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
}

fn projection(cal: &Calibration, size: &ViewportSize, pose: RenderPose) -> Option<Matrix4<f64>> {
    if size.width == 0
        || size.height == 0
        || ![pose.yaw, pose.pitch, pose.fov_degrees]
            .iter()
            .all(|v| v.is_finite())
        || !(1.0..=179.0).contains(&pose.fov_degrees)
    {
        return None;
    }
    let view = view_matrix(&cal.virtual_camera(), pose.yaw, pose.pitch, 0.0, 0.0);
    let perspective = Perspective3::new(
        size.width as f32 / size.height as f32,
        pose.render_fov().to_radians(),
        NEAR_PLANE,
        FAR_PLANE,
    );
    Some((perspective.to_homogeneous() * view).cast())
}

fn project_ray(matrix: &Matrix4<f64>, ray: &Vector3<f64>) -> Option<[f64; 2]> {
    let clip = matrix * ray.push(0.0);
    (clip.w > 1e-9).then(|| [0.5 * (clip.x / clip.w + 1.0), 0.5 * (1.0 - clip.y / clip.w)])
}

impl Calibration {
    /// Pick the strongest visible source contributor at a normalized top-left-origin viewport point.
    ///
    /// Uses the renderer's surface maps and compositing weights. Unsupported/black points return `None`, never a clamped source coordinate. The calibration must be validated.
    pub fn pick_source_point(
        &self,
        size: &ViewportSize,
        pose: RenderPose,
        point: [f64; 2],
    ) -> Option<SourcePoint> {
        if !valid_point(point) || projection(self, size, pose).is_none() {
            return None;
        }
        let ndc = [2.0 * point[0] - 1.0, 1.0 - 2.0 * point[1]];
        let aspect = f64::from(size.aspect_ratio());
        let ray_w = crate::projection::SphericalMap::Perspective(pose).ndc_to_ray(ndc, aspect)?;
        PreparedInput::new(self).pick_source(ray_w)
    }

    /// Pick a rig-space anchor at a normalized top-left-origin viewport point.
    ///
    /// Returns [`RigPoint::Source`] when hitting visible camera texture, or
    /// [`RigPoint::Ray`] in rig space (invariant to [`crate::calibration::Framing`])
    /// when clicking uncovered canvas area. Invalid viewport coordinates or poses
    /// return `None`. The calibration must be validated.
    pub fn pick_rig_point(
        &self,
        size: &ViewportSize,
        pose: RenderPose,
        point: [f64; 2],
    ) -> Option<RigPoint> {
        if !valid_point(point) || projection(self, size, pose).is_none() {
            return None;
        }
        let ndc = [2.0 * point[0] - 1.0, 1.0 - 2.0 * point[1]];
        let aspect = f64::from(size.aspect_ratio());
        let ray_w = crate::projection::SphericalMap::Perspective(pose).ndc_to_ray(ndc, aspect)?;
        if let Some(source) = PreparedInput::new(self).pick_source(ray_w) {
            return Some(RigPoint::Source(source));
        }
        let ray_rig = super::camera_rig::framing_world_to_rig(&self.framing) * ray_w;
        if !ray_rig.iter().all(|v| v.is_finite()) {
            return None;
        }
        let unit = ray_rig.try_normalize(1e-12)?;
        Some(RigPoint::Ray([unit.x, unit.y, unit.z]))
    }

    /// Project a raw-source observation into a perspective viewport, independently of the field editor.
    ///
    /// Returns `None` behind the viewer; finite coordinates outside `[0,1]` remain outside rather than snapping to an edge. This locates an observation, not a guarantee it wins the seam blend. The calibration must be validated.
    pub fn project_source_point(
        &self,
        point: SourcePoint,
        size: &ViewportSize,
        pose: RenderPose,
    ) -> Result<Option<[f64; 2]>, SourceMapError> {
        self.project_rig_point(RigPoint::Source(point), size, pose)
    }

    /// Project a [`RigPoint`] (in-sensor observation or off-texture rig ray) into a perspective viewport.
    ///
    /// Returns `None` behind the viewer; finite coordinates outside `[0, 1]` remain outside rather
    /// than snapping to an edge. The calibration must be validated.
    pub fn project_rig_point(
        &self,
        point: RigPoint,
        size: &ViewportSize,
        pose: RenderPose,
    ) -> Result<Option<[f64; 2]>, SourceMapError> {
        let ray_rig = self.unproject_rig_point_rig(point)?;
        let ray_world =
            super::camera_rig::framing_world_to_rig(&self.framing).transpose() * ray_rig;
        if !ray_world.iter().all(|v| v.is_finite()) {
            return Err(SourceMapError::NoDirection);
        }
        Ok(projection(self, size, pose).and_then(|matrix| project_ray(&matrix, &ray_world)))
    }

    /// Prepare the document's tracking boundary for allocation-free source-point tests.
    ///
    /// Rebuild after changing corners, optics, projection, framing or blending. `None` means no
    /// region. Corners must be in canonical `[far_left, far_right, near_right, near_left]` cyclic
    /// order and form a strictly convex spherical quadrilateral on `S²` (supporting `> 180°`
    /// horizontal spans, inverted mounts, and mixed in-sensor / off-texture [`RigPoint`] anchors).
    /// Any optional `far_mid` / `near_mid` points must unproject inside the lens domain and stay
    /// distinct from their touchline endpoints.
    pub fn field_boundary(&self) -> Result<Option<FieldBoundary>, CalibrationError> {
        let Some(field) = &self.field_corners else {
            return Ok(None);
        };
        let invalid = |reason: &str| CalibrationError::InvalidFieldRegion(reason.into());
        if self.lenses.len() != self.projection.camera_count() {
            return Err(invalid("lens count does not match the projection"));
        }
        let r_rig_to_world = super::camera_rig::framing_world_to_rig(&self.framing).transpose();
        if !r_rig_to_world.iter().all(|v| v.is_finite()) {
            return Err(invalid("framing must be finite"));
        }
        let mut rig_rays = [Vector3::zeros(); 4];
        for (ray, corner) in rig_rays.iter_mut().zip(field.corners) {
            *ray = self
                .unproject_rig_point_rig(corner)
                .map_err(|e| invalid(&format!("corner has no supported ray: {e}")))?;
        }
        let world_rays = rig_rays.map(|r| r_rig_to_world * r);
        // Canonical [far_left, far_right, near_right, near_left] cyclic order: every directed
        // edge normal `r[i] x r[(i+1)%4]` points strictly inward on `S²` for both opposite
        // vertices, working past 180° behind the camera and on inverted mounts.
        let mut normals = [Vector3::zeros(); 4];
        for i in 0..4 {
            let edge_normal = world_rays[i]
                .cross(&world_rays[(i + 1) % 4])
                .try_normalize(1e-9)
                .ok_or_else(|| invalid("field corners are collinear or duplicated"))?;
            if edge_normal.dot(&world_rays[(i + 2) % 4]) <= 1e-6
                || edge_normal.dot(&world_rays[(i + 3) % 4]) <= 1e-6
            {
                return Err(invalid(
                    "corners must form a convex region ordered [far_left, far_right, near_right, near_left]",
                ));
            }
            normals[i] = edge_normal;
        }
        const MIN_MIDPOINT_RAY_SEP: f64 = 1e-3;
        if let Some(far_mid) = field.far_mid {
            let p_fm = self
                .unproject_source_ray_rig(far_mid)
                .map_err(|e| invalid(&format!("far_mid: {e}")))?;
            if (p_fm - rig_rays[0]).norm() < MIN_MIDPOINT_RAY_SEP
                || (p_fm - rig_rays[1]).norm() < MIN_MIDPOINT_RAY_SEP
            {
                return Err(invalid(
                    "far_mid must be distinct from the far touchline corners",
                ));
            }
        }
        if let Some(near_mid) = field.near_mid {
            let p_nm = self
                .unproject_source_ray_rig(near_mid)
                .map_err(|e| invalid(&format!("near_mid: {e}")))?;
            if (p_nm - rig_rays[3]).norm() < MIN_MIDPOINT_RAY_SEP
                || (p_nm - rig_rays[2]).norm() < MIN_MIDPOINT_RAY_SEP
            {
                return Err(invalid(
                    "near_mid must be distinct from the near touchline corners",
                ));
            }
        }
        Ok(Some(FieldBoundary {
            input: PreparedInput::new(self),
            rays: world_rays,
            normals,
        }))
    }

    /// Order four [`RigPoint`] anchors into canonical `[far_left, far_right, near_right, near_left]`
    /// cyclic order when they form a strictly convex spherical quadrilateral on `S²`.
    ///
    /// Returns `None` if any point fails to unproject or the four rays do not enclose a
    /// non-degenerate convex region.
    pub fn canonicalize_field_corners(&self, corners: [RigPoint; 4]) -> Option<[RigPoint; 4]> {
        if self.lenses.len() != self.projection.camera_count() {
            return None;
        }
        let r_rig_to_world = super::camera_rig::framing_world_to_rig(&self.framing).transpose();
        if !r_rig_to_world.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut world_rays = [Vector3::zeros(); 4];
        for (dst, corner) in world_rays.iter_mut().zip(corners) {
            *dst = r_rig_to_world * self.unproject_rig_point_rig(corner).ok()?;
        }
        // Exactly one of the 6 directed 4-cycles has strictly inward edge normals.
        let (cycle, normals) = [
            [0, 1, 2, 3],
            [0, 3, 2, 1],
            [0, 1, 3, 2],
            [0, 2, 3, 1],
            [0, 2, 1, 3],
            [0, 3, 1, 2],
        ]
        .into_iter()
        .find_map(|order| {
            let ordered = order.map(|i| world_rays[i]);
            let mut normals = [Vector3::zeros(); 4];
            for i in 0..4 {
                let n = ordered[i]
                    .cross(&ordered[(i + 1) % 4])
                    .try_normalize(1e-9)?;
                if n.dot(&ordered[(i + 2) % 4]) <= 1e-6 || n.dot(&ordered[(i + 3) % 4]) <= 1e-6 {
                    return None;
                }
                normals[i] = n;
            }
            Some((order, normals))
        })?;
        let ordered_rays = cycle.map(|i| world_rays[i]);
        // Select the far touchline (`far_left -> far_right`) directly from the field plane:
        // project each inward edge normal into the field plane and maximize `in_plane.z`
        // (`e_i · +Z_world`, inward from the far touchline toward the camera). This avoids
        // Euler/Rodrigues branch cuts and works under 0°/90°/180° roll, arbitrary downward
        // tilt, behind-camera near corners, and off-center wide pitches.
        let far_edge_from_plane = || -> Option<usize> {
            let v02 = normals[0].cross(&normals[2]).try_normalize(1e-9)?;
            let v13 = normals[1].cross(&normals[3]).try_normalize(1e-9)?;
            let mut u = v02.cross(&v13).try_normalize(1e-9)?;
            if ordered_rays.iter().all(|q| u.dot(q) > 1e-4) {
                u = -u;
            } else if !ordered_rays.iter().all(|q| u.dot(q) < -1e-4) {
                return None;
            }
            // Guard against near-nadir / fronto-parallel vertical billboards (where `+Z_world`
            // is nearly parallel to `u` and has no meaningful far-vs-near depth foreshortening);
            // real ground planes up to ~70° tilt have `u.x.hypot(u.y) = cos(tilt) > 0.34`.
            let center = ordered_rays
                .iter()
                .copied()
                .sum::<Vector3<f64>>()
                .try_normalize(1e-9);
            if u.x.hypot(u.y) <= 0.34 || center.is_some_and(|c| u.dot(&c).abs() >= 0.985) {
                return None;
            }
            let mut best = (0usize, f64::NEG_INFINITY);
            for (i, n) in normals.iter().enumerate() {
                let in_plane = (*n - u * n.dot(&u)).try_normalize(1e-9)?;
                if in_plane.z > best.1 {
                    best = (i, in_plane.z);
                }
            }
            Some(best.0)
        };
        // Fall back to highest world-space elevation edge only when vanishing directions are
        // degenerate/non-rectangular, straddle the horizon, or point straight nadir.
        let best_start = far_edge_from_plane().unwrap_or_else(|| {
            (0..4)
                .max_by(|&a, &b| {
                    let ya = ordered_rays[a].y + ordered_rays[(a + 1) % 4].y;
                    let yb = ordered_rays[b].y + ordered_rays[(b + 1) % 4].y;
                    ya.total_cmp(&yb)
                })
                .unwrap_or(0)
        });
        Some(std::array::from_fn(|k| {
            corners[cycle[(best_start + k) % 4]]
        }))
    }
}

/// Derived common field boundary; no per-camera polygon approximations or image masks.
pub struct FieldBoundary {
    input: PreparedInput,
    rays: [Vector3<f64>; 4],
    normals: [Vector3<f64>; 4],
}

impl FieldBoundary {
    /// Whether this camera is the strongest contributor at the observation's calibrated ray.
    ///
    /// Evaluates spherical Voronoi ownership directly on `S²` (supporting arbitrary FOVs
    /// including >180° and 360° rigs without tangent-plane hemisphere clipping). Test a
    /// detection's primary anchor once, independently of its other field-containment anchors,
    /// so boxes crossing the seam are not dropped by both cameras.
    pub fn owns(&self, point: SourcePoint) -> bool {
        if !valid_point(point.position) {
            return false;
        }
        let Some(ray) = self.input.uv_to_ray(point.camera, point.position) else {
            return false;
        };
        self.input
            .dominant_camera(ray)
            .is_some_and(|owner| owner == point.camera)
    }

    /// Test a source observation against all four calibrated edges, including the boundary itself.
    ///
    /// Invalid, unsupported and unknown-camera points are outside. This operates on coordinates only, identically for CPU and GPU inference results, without allocations per query.
    pub fn contains(&self, point: SourcePoint) -> bool {
        valid_point(point.position)
            && self
                .input
                .uv_to_ray(point.camera, point.position)
                .is_some_and(|ray| self.normals.iter().all(|normal| normal.dot(&ray) >= -1e-9))
    }

    /// Clip the outline to the current perspective view using the calibration that prepared this boundary.
    ///
    /// Coordinates are normalized with a top-left origin. This display-only result must not be saved as a new ROI. Empty means the region is outside the view. Pan, zoom, aspect and framing affect only this projection.
    pub fn outline(
        &self,
        calibration: &Calibration,
        size: &ViewportSize,
        pose: RenderPose,
    ) -> Vec<[f64; 2]> {
        let Some(matrix) = projection(calibration, size, pose) else {
            return vec![];
        };
        let mut vertices = self.rays.map(|ray| matrix * ray.push(0.0)).to_vec();
        // Homogeneous side-plane clipping also rejects rays behind the view without projecting through infinity.
        for plane in [
            Vector4::new(1.0, 0.0, 0.0, 1.0),
            Vector4::new(-1.0, 0.0, 0.0, 1.0),
            Vector4::new(0.0, 1.0, 0.0, 1.0),
            Vector4::new(0.0, -1.0, 0.0, 1.0),
        ] {
            let mut clipped = Vec::with_capacity(vertices.len() + 1);
            for i in 0..vertices.len() {
                let a = vertices[i];
                let b = vertices[(i + 1) % vertices.len()];
                let da = plane.dot(&a);
                let db = plane.dot(&b);
                if da >= 0.0 {
                    clipped.push(a);
                }
                if (da >= 0.0) != (db >= 0.0) {
                    clipped.push(a + (b - a) * (da / (da - db)));
                }
            }
            vertices = clipped;
        }
        vertices
            .into_iter()
            .filter(|p| p.w > 1e-9)
            .map(|p| [0.5 * (p.x / p.w + 1.0), 0.5 * (1.0 - p.y / p.w)])
            .collect()
    }
}

#[cfg(test)]
mod tests;
