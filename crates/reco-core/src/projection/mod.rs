//! Panoramic projection geometry and coordinate mapping on `S²`.
//!
//! Every input surface (`CameraRig` or mono `SphericalMap`) and every output
//! chart (`SphericalMap`: `Perspective`, `Panini`, `Equirectangular`, `Cylinder`)
//! meet on the canonical gravity-leveled unit sphere `S²` (`+X` right, `+Y` up,
//! `-Z` forward).

pub mod camera_rig;
pub(crate) mod coverage;
pub mod field;
pub mod spherical_map;

pub(crate) use camera_rig::PreparedRig;
pub use camera_rig::{
    CameraRig, DEFAULT_RIG_BLEND_WIDTH_RAD, MAX_GPU_CAMERAS, RigCamera, SEAM_BIAS_RANGE_RAD,
};
pub use coverage::native::{FitMapRequest, FittedMap, NativePanoramaError};
pub use spherical_map::{
    Cylinder, DEFAULT_PANINI_D, Equirectangular, MAX_PANINI_D, Panini, SphericalMap,
};

/// Symmetric range (radians) for per-camera Voronoi seam bias controls in CLI/GUI (`±π/4`).
pub const SEAM_OFFSET_RANGE: f32 = std::f32::consts::FRAC_PI_4;

use crate::calibration::{Calibration, Projection};
use crate::geometry::{CameraIndex, RenderPose, VirtualCamera, WorldPose, YawPitch};
use crate::stitch::{BlendRule, SurfaceMap};
use nalgebra::{Matrix3, Vector3};
use thiserror::Error;

/// A normalized observation in one complete source image, independent of output pan, zoom and framing.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourcePoint {
    /// Index in the calibration's lens/source order.
    pub camera: CameraIndex,
    /// Texture coordinates in `[0, 1]`; pixel `(x, y)` has centre `[(x+.5)/width, (y+.5)/height]`.
    pub position: [f64; 2],
}

/// A point on the rig's unit sphere `S²`: either an in-sensor camera observation
/// or an extrapolated rig-space ray outside any camera texture.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum RigPoint {
    /// Anchored to an actual in-sensor camera pixel (moves with lens optics during calibration).
    Source(SourcePoint),
    /// Extrapolated unit direction in rig space (outside any camera texture, invariant to framing).
    Ray([f64; 3]),
}

impl RigPoint {
    /// Return the underlying in-sensor [`SourcePoint`], or `None` for an off-texture ray.
    #[inline]
    pub const fn as_source(self) -> Option<SourcePoint> {
        match self {
            Self::Source(pt) => Some(pt),
            Self::Ray(_) => None,
        }
    }
}

impl From<SourcePoint> for RigPoint {
    #[inline]
    fn from(point: SourcePoint) -> Self {
        Self::Source(point)
    }
}

/// Why a calibrated source-image or rig point could not be mapped to an angle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SourceMapError {
    /// The camera index is not present in this calibration.
    #[error("camera index is outside the calibration")]
    InvalidCamera,
    /// The point is outside the normalized image, non-finite, or a zero-length ray.
    #[error(
        "point must be finite and valid (normalized [0, 1] source coordinates or non-zero ray)"
    )]
    InvalidPoint,
    /// The inverse lens/geometry calculation has no finite solution.
    #[error("source point has no finite mapped direction")]
    NoDirection,
}

/// Prepared correspondence between two calibrated source images.
///
/// Maps normalized texture coordinates along the same modeled spherical ray.
/// This is not depth reconstruction and does not imply visibility at a particular
/// output pose or after blending. Rebuild after changing the calibration.
pub struct SourceCorrespondence {
    map: Box<dyn Fn([f64; 2]) -> Option<[f64; 2]> + Send + Sync>,
}

impl SourceCorrespondence {
    pub(crate) fn new(map: impl Fn([f64; 2]) -> Option<[f64; 2]> + Send + Sync + 'static) -> Self {
        Self { map: Box::new(map) }
    }

    /// Map one source point, or return `None` outside either modeled source surface.
    pub fn map(&self, point: [f64; 2]) -> Option<[f64; 2]> {
        if point
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return None;
        }
        (self.map)(point)
    }
}

/// Conservative classification of a geodesic ball `B(ray, rho)` on `S²` against
/// an input surface or multi-camera rig.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BallClass {
    /// Provably no unit ray in `B(ray, rho)` is covered.
    Empty,
    /// Exactly one camera/surface straddles `B(ray, rho)`.
    MixedSingle,
    /// Provably every unit ray in `B(ray, rho)` is covered by one camera/surface.
    Full,
    /// Two or more cameras straddle `B(ray, rho)` (seam cell eligible for sub-cell rescue).
    MixedMulti,
}

/// Precomputed `S²` input evaluator collapsing `CameraRig` and mono [`SphericalMap`]
/// surfaces behind one allocation-free interface.
#[derive(Debug, Clone)]
pub(crate) enum PreparedInput {
    CameraRig(PreparedRig),
    Mono {
        map: spherical_map::PreparedMap,
        r_world_to_surface: Matrix3<f64>,
    },
}

impl PreparedInput {
    /// Prepare any validated [`Calibration`] for repeated spherical ray/UV queries.
    pub(crate) fn new(cal: &Calibration) -> Self {
        match &cal.projection {
            Projection::CameraRig(rig) => Self::CameraRig(rig.prepare(&cal.lenses, &cal.framing)),
            _ => {
                let raw = cal
                    .projection
                    .mono_map()
                    .expect("non-rig projection is mono");
                Self::Mono {
                    map: raw.prepare(1.0).expect("mono map prepares"),
                    r_world_to_surface: camera_rig::framing_world_to_rig(&cal.framing),
                }
            }
        }
    }

    /// Whether any calibrated camera/surface covers `ray_world`.
    #[inline]
    pub(crate) fn covers_ray(&self, ray_world: Vector3<f64>) -> bool {
        match self {
            Self::CameraRig(rig) => rig.covers_ray(ray_world),
            Self::Mono {
                map,
                r_world_to_surface,
            } => map.ray_to_uv(r_world_to_surface * ray_world).is_some(),
        }
    }

    /// Number of underlying source cameras (`1` for mono spherical inputs).
    #[inline]
    pub(crate) fn camera_count(&self) -> usize {
        match self {
            Self::CameraRig(rig) => rig.cameras.len(),
            Self::Mono { .. } => 1,
        }
    }

    /// Conservatively classify the closed geodesic ball `B(ray_world, rho)` on `S²`.
    #[inline]
    pub(crate) fn classify_ball(&self, ray_world: Vector3<f64>, rho: f64) -> BallClass {
        match self {
            Self::CameraRig(rig) => rig.classify_ball(ray_world, rho),
            Self::Mono {
                map,
                r_world_to_surface,
                ..
            } => map.classify_ball(r_world_to_surface * ray_world, rho),
        }
    }

    /// Whether a single camera/surface provably covers every unit ray in `B(ray_world, rho)`.
    #[inline]
    pub(crate) fn covers_ball(&self, ray_world: Vector3<f64>, rho: f64) -> bool {
        self.classify_ball(ray_world, rho) == BallClass::Full
    }

    /// Unproject a normalized source UV `[u, v] ∈ [0, 1]²` from `camera` to a unit world ray.
    #[inline]
    pub(crate) fn uv_to_ray(&self, camera: CameraIndex, uv: [f64; 2]) -> Option<Vector3<f64>> {
        let ray = match self {
            Self::CameraRig(rig) => rig.unproject_to_world(camera, uv)?,
            Self::Mono {
                map,
                r_world_to_surface,
                ..
            } => {
                if camera != 0 {
                    return None;
                }
                let ray_s = map.uv_to_ray(uv)?;
                r_world_to_surface.transpose() * ray_s
            }
        };
        ray.iter().all(|v| v.is_finite()).then_some(ray)
    }

    /// Dominant camera index covering `ray_world` on `S²`.
    #[inline]
    pub(crate) fn dominant_camera(&self, ray_world: Vector3<f64>) -> Option<CameraIndex> {
        match self {
            Self::CameraRig(rig) => rig.dominant_camera(ray_world),
            Self::Mono {
                map,
                r_world_to_surface,
                ..
            } => map.ray_to_uv(r_world_to_surface * ray_world).map(|_| 0),
        }
    }

    /// Strongest visible source point `(camera, uv)` at `ray_world`.
    #[inline]
    pub(crate) fn pick_source(&self, ray_world: Vector3<f64>) -> Option<SourcePoint> {
        match self {
            Self::CameraRig(rig) => {
                let camera = rig.dominant_camera(ray_world)?;
                let position = rig.project_camera(camera, ray_world)?;
                Some(SourcePoint { camera, position })
            }
            Self::Mono {
                map,
                r_world_to_surface,
                ..
            } => {
                let position = map.ray_to_uv(r_world_to_surface * ray_world)?;
                Some(SourcePoint {
                    camera: 0,
                    position,
                })
            }
        }
    }
}

impl Calibration {
    /// Prepare a source-to-source mapping without an output viewport or GPU.
    pub fn source_correspondence(
        &self,
        from: CameraIndex,
        to: CameraIndex,
    ) -> Result<SourceCorrespondence, SourceMapError> {
        if [from, to]
            .iter()
            .any(|&i| i >= self.lenses.len() || i >= self.projection.camera_count())
        {
            return Err(SourceMapError::InvalidCamera);
        }
        match &self.projection {
            Projection::CameraRig(rig) => {
                let prep = rig.prepare(&self.lenses, &self.framing);
                Ok(SourceCorrespondence::new(move |uv| {
                    prep.correspond(from, to, uv)
                }))
            }
            _ => Ok(SourceCorrespondence::new(Some)),
        }
    }

    /// Convert a world-reference request into a [`RenderPose`].
    pub fn world_to_render_pose(&self, world: WorldPose) -> RenderPose {
        RenderPose {
            yaw: world.yaw,
            pitch: world.pitch,
            fov_degrees: world.fov_degrees,
        }
    }

    /// Recover the world-reference pose corresponding to a render-space pose.
    pub fn render_to_world_pose(&self, render: RenderPose) -> WorldPose {
        WorldPose {
            yaw: render.yaw,
            pitch: render.pitch,
            fov_degrees: render.fov_degrees,
        }
    }

    /// Unproject a normalized source observation into a unit rig-space ray on `S²`
    /// (independent of [`crate::calibration::Framing`]).
    pub fn unproject_source_ray_rig(
        &self,
        point: SourcePoint,
    ) -> Result<Vector3<f64>, SourceMapError> {
        if point.camera >= self.lenses.len() || point.camera >= self.projection.camera_count() {
            return Err(SourceMapError::InvalidCamera);
        }
        if point
            .position
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(SourceMapError::InvalidPoint);
        }
        let ray = match &self.projection {
            Projection::CameraRig(rig) => {
                let cam = &rig.cameras[point.camera];
                let ray_cam = camera_rig::NormalizedKb4::from_lens(&self.lenses[point.camera])
                    .unproject_uv(point.position)
                    .ok_or(SourceMapError::NoDirection)?;
                cam.r_rig_to_cam().transpose() * ray_cam
            }
            _ => {
                let raw = self
                    .projection
                    .mono_map()
                    .expect("non-rig projection is mono");
                raw.prepare(1.0)
                    .and_then(|m| m.uv_to_ray(point.position))
                    .ok_or(SourceMapError::NoDirection)?
            }
        };
        if !ray.iter().all(|v| v.is_finite()) {
            return Err(SourceMapError::NoDirection);
        }
        ray.try_normalize(1e-12).ok_or(SourceMapError::NoDirection)
    }

    /// Unproject a [`RigPoint`] into a unit rig-space ray on `S²`
    /// (independent of [`crate::calibration::Framing`]).
    pub fn unproject_rig_point_rig(&self, point: RigPoint) -> Result<Vector3<f64>, SourceMapError> {
        match point {
            RigPoint::Source(pt) => self.unproject_source_ray_rig(pt),
            RigPoint::Ray(dir) => {
                if !dir.iter().all(|v| v.is_finite()) {
                    return Err(SourceMapError::InvalidPoint);
                }
                Vector3::from(dir)
                    .try_normalize(1e-9)
                    .ok_or(SourceMapError::InvalidPoint)
            }
        }
    }

    /// Map a normalized source-image point to world-reference yaw/pitch on `S²`.
    ///
    /// Stack-only (zero heap allocations) for high-frequency detection mapping.
    pub fn map_source_point(
        &self,
        camera: CameraIndex,
        point: [f32; 2],
    ) -> Result<YawPitch, SourceMapError> {
        if camera >= self.lenses.len() || camera >= self.projection.camera_count() {
            return Err(SourceMapError::InvalidCamera);
        }
        if point
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(SourceMapError::InvalidPoint);
        }
        let uv = [f64::from(point[0]), f64::from(point[1])];
        let ray_w = match &self.projection {
            Projection::CameraRig(rig) => rig
                .unproject_single(camera, uv, &self.lenses, &self.framing)
                .ok_or(SourceMapError::NoDirection)?,
            _ => {
                let raw = self
                    .projection
                    .mono_map()
                    .expect("non-rig projection is mono");
                let ray_s = raw
                    .prepare(1.0)
                    .and_then(|m| m.uv_to_ray(uv))
                    .ok_or(SourceMapError::NoDirection)?;
                let r_s2w = camera_rig::framing_world_to_rig(&self.framing).transpose();
                let ray = r_s2w * ray_s;
                if !ray.iter().all(|v| v.is_finite()) {
                    return Err(SourceMapError::NoDirection);
                }
                ray
            }
        };
        Ok(self
            .virtual_camera()
            .direction_to_yaw_pitch(&ray_w.cast::<f32>()))
    }

    /// The canonical virtual-camera basis on `S²` (`eye = 0`, `forward = -Z`, `up = +Y`).
    pub fn virtual_camera(&self) -> VirtualCamera {
        VirtualCamera::new(&[0.0, 0.0, 0.0], &[0.0, 0.0, -1.0])
    }

    /// Build ordered output-to-source maps for a [`RenderPose`] (`SphericalMap::Perspective`).
    pub fn surface_maps(
        &self,
        viewport_size: &crate::render::viewport::ViewportSize,
        pose: RenderPose,
    ) -> Vec<(Box<dyn SurfaceMap>, BlendRule)> {
        self.chart_surface_maps(viewport_size, SphericalMap::Perspective(pose))
    }

    /// Build ordered output-to-source maps for any output [`SphericalMap`].
    pub(crate) fn chart_surface_maps(
        &self,
        viewport_size: &crate::render::viewport::ViewportSize,
        out_map: SphericalMap,
    ) -> Vec<(Box<dyn SurfaceMap>, BlendRule)> {
        let aspect = f64::from(viewport_size.aspect_ratio());
        match &self.projection {
            Projection::CameraRig(rig) => rig
                .prepare(&self.lenses, &self.framing)
                .chart_surface_maps(out_map, aspect),
            _ => {
                let in_map = self
                    .projection
                    .mono_map()
                    .expect("non-rig projection is mono");
                vec![(
                    in_map.mono_surface_map(&self.framing, out_map, aspect),
                    BlendRule::Opaque,
                )]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Calibration, Framing, Lens};
    use crate::render::viewport::ViewportSize;

    fn test_calibration() -> Calibration {
        let cam = || {
            Lens::fisheye(
                3840,
                2160,
                1796.32,
                1797.22,
                1919.37,
                1063.17,
                [0.0342, 0.0677, -0.0741, 0.0299],
            )
        };
        Calibration::new(
            vec![cam(), cam()],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        )
    }

    fn relocation_calibration() -> Calibration {
        let mut cal = test_calibration();
        cal.framing.tilt = 0.21;
        cal.framing.roll = -0.08;
        let rig = cal.projection.camera_rig_mut().unwrap();
        rig.cameras[0].rotation[0] = 0.025;
        rig.cameras[1].rotation[2] = -0.019;
        cal
    }

    #[test]
    fn mapped_source_points_round_trip_through_render_surface() {
        let viewport_size = ViewportSize {
            width: 1,
            height: 1,
        };
        for mut cal in [test_calibration(), relocation_calibration()] {
            for correction in [0.0, 0.4, 1.0] {
                for lens in &mut cal.lenses {
                    lens.correction = correction;
                }
                for camera in 0..2 {
                    for ix in 0..=20 {
                        for iy in 0..=20 {
                            let x = 0.02 + 0.96 * ix as f32 / 20.0;
                            let y = 0.02 + 0.96 * iy as f32 / 20.0;
                            let angles = cal.map_source_point(camera, [x, y]).unwrap();
                            let pose = cal.world_to_render_pose(WorldPose {
                                yaw: angles.yaw,
                                pitch: angles.pitch,
                                fov_degrees: RenderPose::default().fov_degrees,
                            });
                            let surfaces = cal.surface_maps(&viewport_size, pose);
                            let uv = surfaces[camera].0.sample_uv([0.0, 0.0]).unwrap_or_else(|| {
                                panic!("missing surface: camera={camera}, correction={correction}, source=({x}, {y})")
                            });
                            let lens = &cal.lenses[camera];
                            let error = ((uv.u - x as f64) * lens.width as f64)
                                .hypot((uv.v - y as f64) * lens.height as f64);
                            assert!(
                                error < 0.01,
                                "camera={camera}, correction={correction}, source=({x}, {y}), error={error}px"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn camera_mapping_round_trips_and_rejects_invalid_camera() {
        let cal = relocation_calibration();
        for (camera, x, y) in [
            (0, 0.23_f32, 0.41_f32),
            (0, 0.68, 0.77),
            (1, 0.31, 0.28),
            (1, 0.74, 0.62),
        ] {
            let pose = cal.map_source_point(camera, [x, y]).unwrap();
            assert!(pose.yaw.is_finite() && pose.pitch.is_finite());
        }
        assert_eq!(
            cal.map_source_point(2, [0.5, 0.5]),
            Err(SourceMapError::InvalidCamera)
        );
    }

    #[test]
    fn yaw_pitch_to_direction_roundtrips_with_direction_to_yaw_pitch() {
        let cameras = [
            ([0.24, 0.0, 0.24], [-0.24, 0.0, -0.24]),
            ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
            ([2.0, 3.0, 4.0], [1.0, 0.0, 0.0]),
        ];
        for (position, forward) in &cameras {
            let camera = VirtualCamera::new(position, forward);
            for yaw in [-1.2_f32, -0.4, 0.0, 0.4, 1.2] {
                for pitch in [-0.9_f32, -0.2, 0.0, 0.2, 0.9] {
                    let dir = camera.yaw_pitch_to_direction(yaw, pitch);
                    assert!((dir.norm() - 1.0).abs() < 1e-5);
                    let pos = camera.direction_to_yaw_pitch(&dir);
                    assert!((pos.yaw - yaw).abs() < 1e-4 && (pos.pitch - pitch).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn surface_maps_dispatch_camera_rig_and_mono_surfaces() {
        let config = ViewportSize {
            width: 1920,
            height: 1080,
        };
        let cal = test_calibration();
        let surfaces = cal.surface_maps(&config, RenderPose::default());
        assert_eq!(surfaces.len(), 2);
        assert_eq!(surfaces[0].1, BlendRule::Weight);
        assert_eq!(surfaces[1].1, BlendRule::Weight);

        let cyl_cal = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::default(),
            Framing::default(),
        );
        let cyl_surfaces = cyl_cal.surface_maps(&config, RenderPose::default());
        assert_eq!(cyl_surfaces.len(), 1);
        assert_eq!(cyl_surfaces[0].1, BlendRule::Opaque);
    }
}
