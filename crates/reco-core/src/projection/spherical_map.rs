//! Unified spherical maps on the gravity-leveled unit sphere `S²`.
//!
//! Every map converts bidirectionally between 2D normalized coordinates and unit
//! rays in Reco's canonical `S²` frame (`+X` right, `+Y` up, `-Z` forward):
//!
//! - **Output charts** (`ndc ∈ [-1, 1]²`, `+Y` up): `Perspective`, `Panini`,
//!   `Equirectangular`, `Cylinder`.
//! - **Mono input surfaces** (`uv ∈ [0, 1]²`, `v = 0` top, `v = 1` bottom):
//!   `Panini`, `Equirectangular`, `Cylinder`.
//!
//! Because `uv_to_ray([u, v]) == ndc_to_ray([2u - 1, 1 - 2v])`, input surfaces
//! and output charts share one parameter representation, one CPU implementation,
//! and one GPU shader (`shaders/spherical_map.wgsl`).

use nalgebra::{Matrix3, Vector3};
use serde::{Deserialize, Serialize};

use crate::calibration::{CalibrationError, Framing, expect_finite, expect_in_range};
use crate::geometry::RenderPose;
use crate::projection::interval::Interval;

/// Upper bound on Generalized Panini compression `d`.
pub const MAX_PANINI_D: f64 = 2.0;

/// Default Generalized Panini compression (`d = 1.0`, classic Panini).
pub const DEFAULT_PANINI_D: f64 = 1.0;

/// Generalized Panini map on `S²` (both output chart and `#554` mono input surface).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Panini {
    /// Compression parameter `d ∈ [0.0, 2.0]` (default `1.0`).
    pub d: f64,
    /// Pitch of the Panini cylinder axis in radians (`0.0` = strictly upright).
    #[serde(default)]
    pub axis_pitch: f64,
    /// Left horizontal Panini coordinate (`u_min < u_max`).
    pub u_min: f64,
    /// Right horizontal Panini coordinate.
    pub u_max: f64,
    /// Bottom vertical Panini coordinate (`v_min < v_max`).
    pub v_min: f64,
    /// Top vertical Panini coordinate.
    pub v_max: f64,
}

impl Default for Panini {
    fn default() -> Self {
        let u_max = panini_u(75.0_f64.to_radians(), DEFAULT_PANINI_D).expect("default panini u");
        let v_max = 32.0_f64.to_radians().tan();
        Self {
            d: DEFAULT_PANINI_D,
            axis_pitch: 0.0,
            u_min: -u_max,
            u_max,
            v_min: -v_max,
            v_max,
        }
    }
}

impl Panini {
    /// Construct an upright (`axis_pitch = 0`) symmetric Panini map from horizontal
    /// and vertical fields of view in degrees.
    pub fn symmetric(d: f64, hfov_deg: f64, vfov_deg: f64) -> Result<Self, CalibrationError> {
        expect_finite("panini.d", d)?;
        expect_in_range("panini.d", d, 0.0, MAX_PANINI_D)?;
        let max_hfov = max_panini_hfov_deg(d);
        expect_finite("panini.hfov_deg", hfov_deg)?;
        expect_in_range("panini.hfov_deg", hfov_deg, 1.0, max_hfov)?;
        expect_finite("panini.vfov_deg", vfov_deg)?;
        expect_in_range("panini.vfov_deg", vfov_deg, 1.0, 179.0)?;
        let half_lon = (hfov_deg * 0.5).to_radians();
        let u_max = panini_u(half_lon, d).ok_or(CalibrationError::OutOfRange {
            field: "panini.hfov_deg".into(),
            value: hfov_deg,
            min: 1.0,
            max: max_hfov,
        })?;
        let v_max = (vfov_deg * 0.5).to_radians().tan();
        let map = Self {
            d,
            axis_pitch: 0.0,
            u_min: -u_max,
            u_max,
            v_min: -v_max,
            v_max,
        };
        map.validate()?;
        Ok(map)
    }

    /// Isotropic (1:1 center-scale) aspect ratio `width / height`.
    pub(crate) fn natural_aspect(&self) -> f64 {
        (self.u_max - self.u_min) / (self.v_max - self.v_min)
    }

    /// Validate Panini parameters and bounds.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        expect_finite("panini.d", self.d)?;
        expect_in_range("panini.d", self.d, 0.0, MAX_PANINI_D)?;
        expect_finite("panini.axis_pitch", self.axis_pitch)?;
        expect_in_range(
            "panini.axis_pitch",
            self.axis_pitch,
            -std::f64::consts::FRAC_PI_2 + 1e-3,
            std::f64::consts::FRAC_PI_2 - 1e-3,
        )?;
        for (name, val) in [
            ("panini.u_min", self.u_min),
            ("panini.u_max", self.u_max),
            ("panini.v_min", self.v_min),
            ("panini.v_max", self.v_max),
        ] {
            expect_finite(name, val)?;
        }
        if self.u_max <= self.u_min + 1e-6 {
            return Err(CalibrationError::OutOfRange {
                field: "panini.u_max".into(),
                value: self.u_max,
                min: self.u_min + 1e-6,
                max: f64::INFINITY,
            });
        }
        if self.v_max <= self.v_min + 1e-6 {
            return Err(CalibrationError::OutOfRange {
                field: "panini.v_max".into(),
                value: self.v_max,
                min: self.v_min + 1e-6,
                max: f64::INFINITY,
            });
        }
        if let Some(u_lim) = max_panini_u(self.d) {
            expect_in_range("panini.u_min", self.u_min, -u_lim, u_lim)?;
            expect_in_range("panini.u_max", self.u_max, -u_lim, u_lim)?;
        }
        Ok(())
    }
}

/// Equirectangular (lat-long) map on `S²` for 180°/360° input and `sv3d` export.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Equirectangular {
    /// Left longitude in radians (`-π ≤ lon_min < lon_max ≤ π`).
    pub lon_min: f64,
    /// Right longitude in radians.
    pub lon_max: f64,
    /// Bottom latitude in radians (`-π/2 ≤ lat_min < lat_max ≤ π/2`).
    pub lat_min: f64,
    /// Top latitude in radians.
    pub lat_max: f64,
}

impl Default for Equirectangular {
    fn default() -> Self {
        Self::full_360()
    }
}

impl Equirectangular {
    /// Full 360° × 180° equirectangular sphere.
    pub(crate) fn full_360() -> Self {
        Self {
            lon_min: -std::f64::consts::PI,
            lon_max: std::f64::consts::PI,
            lat_min: -std::f64::consts::FRAC_PI_2,
            lat_max: std::f64::consts::FRAC_PI_2,
        }
    }

    /// Isotropic aspect ratio `(lon_span / lat_span)`.
    pub(crate) fn natural_aspect(&self) -> f64 {
        (self.lon_max - self.lon_min) / (self.lat_max - self.lat_min)
    }

    /// Whether horizontal coverage spans a full 360° seam.
    #[inline]
    pub(crate) fn wraps_360(&self) -> bool {
        (self.lon_max - self.lon_min) >= std::f64::consts::TAU - 1e-4
    }

    /// Validate angular bounds.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        let pi = std::f64::consts::PI;
        let half_pi = std::f64::consts::FRAC_PI_2;
        for (k, v, lo, hi) in [
            ("equirect.lon_min", self.lon_min, -pi, pi),
            ("equirect.lon_max", self.lon_max, -pi, pi),
            ("equirect.lat_min", self.lat_min, -half_pi, half_pi),
            ("equirect.lat_max", self.lat_max, -half_pi, half_pi),
        ] {
            expect_finite(k, v)?;
            expect_in_range(k, v, lo, hi)?;
        }
        if self.lon_max <= self.lon_min + 1e-6 {
            return Err(CalibrationError::OutOfRange {
                field: "equirect.lon_max".into(),
                value: self.lon_max,
                min: self.lon_min + 1e-6,
                max: pi,
            });
        }
        if self.lat_max <= self.lat_min + 1e-6 {
            return Err(CalibrationError::OutOfRange {
                field: "equirect.lat_max".into(),
                value: self.lat_max,
                min: self.lat_min + 1e-6,
                max: half_pi,
            });
        }
        Ok(())
    }

    /// Map surface-space unit ray → normalized video UV `[u, v] ∈ [0, 1]²`.
    #[inline]
    pub(crate) fn ray_to_uv(&self, ray: Vector3<f64>) -> Option<[f64; 2]> {
        let len = ray.norm();
        if !len.is_finite() || len <= 1e-12 {
            return None;
        }
        let r = ray / len;
        let r_h = r.x.hypot(-r.z);
        let lon = if r_h < 1e-12 { 0.0 } else { r.x.atan2(-r.z) };
        let lat = r.y.clamp(-1.0, 1.0).asin();
        let u = (lon - self.lon_min) / (self.lon_max - self.lon_min);
        let v = (self.lat_max - lat) / (self.lat_max - self.lat_min);
        ((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)).then_some([u, v])
    }

    /// Map NDC `[nx, ny] ∈ [-1, 1]²` (`+Y` up) → unit world ray.
    #[inline]
    pub(crate) fn ndc_to_ray(&self, ndc: [f64; 2]) -> Option<Vector3<f64>> {
        if !ndc[0].is_finite() || !ndc[1].is_finite() {
            return None;
        }
        let lon = 0.5 * ((1.0 - ndc[0]) * self.lon_min + (1.0 + ndc[0]) * self.lon_max);
        let lat = 0.5 * ((1.0 - ndc[1]) * self.lat_min + (1.0 + ndc[1]) * self.lat_max);
        if !lon.is_finite() || !lat.is_finite() {
            return None;
        }
        let (slon, clon) = lon.sin_cos();
        let (slat, clat) = lat.sin_cos();
        Some(Vector3::new(clat * slon, slat, -clat * clon))
    }
}

/// Cylindrical map on `S²` (both untagged panoramic input and cylindrical output).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Cylinder {
    /// Left horizontal longitude in radians (`-π ≤ lon_min < lon_max ≤ π`).
    pub lon_min: f64,
    /// Right horizontal longitude in radians.
    pub lon_max: f64,
    /// Bottom cylinder tangent coordinate `tan(φ_min)` (`v_min < v_max`).
    pub v_min: f64,
    /// Top cylinder tangent coordinate `tan(φ_max)`.
    pub v_max: f64,
}

impl Default for Cylinder {
    fn default() -> Self {
        // Canonical 180° panoramic camera at 3840×1080 (~3.556:1 isotropic).
        let half_lon = std::f64::consts::FRAC_PI_2;
        let half_v = half_lon * (1080.0 / 3840.0);
        Self {
            lon_min: -half_lon,
            lon_max: half_lon,
            v_min: -half_v,
            v_max: half_v,
        }
    }
}

impl Cylinder {
    /// Construct a symmetric cylinder with horizontal & vertical FOV in degrees.
    pub fn symmetric_deg(hfov_deg: f64, vfov_deg: f64) -> Self {
        let half_lon = (hfov_deg * 0.5).to_radians();
        let half_v = (vfov_deg * 0.5).to_radians().tan();
        Self {
            lon_min: -half_lon,
            lon_max: half_lon,
            v_min: -half_v,
            v_max: half_v,
        }
    }

    /// Isotropic aspect ratio `lon_span / v_span`.
    pub(crate) fn natural_aspect(&self) -> f64 {
        (self.lon_max - self.lon_min) / (self.v_max - self.v_min)
    }

    /// Whether horizontal coverage spans a full 360° seam.
    #[inline]
    pub(crate) fn wraps_360(&self) -> bool {
        (self.lon_max - self.lon_min) >= std::f64::consts::TAU - 1e-4
    }

    /// Validate angular and vertical tangent bounds.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        let pi = std::f64::consts::PI;
        expect_finite("cylinder.lon_min", self.lon_min)?;
        expect_finite("cylinder.lon_max", self.lon_max)?;
        expect_in_range("cylinder.lon_min", self.lon_min, -pi, pi)?;
        expect_in_range("cylinder.lon_max", self.lon_max, -pi, pi)?;
        expect_finite("cylinder.v_min", self.v_min)?;
        expect_finite("cylinder.v_max", self.v_max)?;
        if self.lon_max <= self.lon_min + 1e-6 {
            return Err(CalibrationError::OutOfRange {
                field: "cylinder.lon_max".into(),
                value: self.lon_max,
                min: self.lon_min + 1e-6,
                max: pi,
            });
        }
        if self.v_max <= self.v_min + 1e-6 {
            return Err(CalibrationError::OutOfRange {
                field: "cylinder.v_max".into(),
                value: self.v_max,
                min: self.v_min + 1e-6,
                max: f64::INFINITY,
            });
        }
        Ok(())
    }

    /// Map surface-space unit ray → normalized video UV `[u, v] ∈ [0, 1]²`.
    #[inline]
    pub(crate) fn ray_to_uv(&self, ray: Vector3<f64>) -> Option<[f64; 2]> {
        let r_h = ray.x.hypot(-ray.z);
        if !r_h.is_finite() || r_h <= 1e-12 {
            return None;
        }
        let lon = ray.x.atan2(-ray.z);
        let vp = ray.y / r_h;
        let u = (lon - self.lon_min) / (self.lon_max - self.lon_min);
        let v = (self.v_max - vp) / (self.v_max - self.v_min);
        ((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)).then_some([u, v])
    }

    /// Map NDC `[nx, ny] ∈ [-1, 1]²` (`+Y` up) → unit world ray.
    #[inline]
    pub(crate) fn ndc_to_ray(&self, ndc: [f64; 2]) -> Option<Vector3<f64>> {
        if !ndc[0].is_finite() || !ndc[1].is_finite() {
            return None;
        }
        let lon = 0.5 * ((1.0 - ndc[0]) * self.lon_min + (1.0 + ndc[0]) * self.lon_max);
        let vp = 0.5 * ((1.0 - ndc[1]) * self.v_min + (1.0 + ndc[1]) * self.v_max);
        let (slon, clon) = lon.sin_cos();
        Vector3::new(slon, vp, -clon).try_normalize(1e-12)
    }
}

/// Unified spherical projection map on `S²`.
///
/// Serves as both the runtime output projection chart (any variant) and the
/// mono input surface geometry (`Panini`, `Equirectangular`, `Cylinder`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SphericalMap {
    /// Zero-roll orthonormal rectilinear broadcast view.
    Perspective(RenderPose),
    /// Generalized Panini projection (`d ∈ [0, 2]`, default `1.0`).
    Panini(Panini),
    /// Equirectangular lat-long projection (`sv3d` compatible).
    Equirectangular(Equirectangular),
    /// Cylindrical panoramic projection (`lon × tan(lat)`).
    Cylinder(Cylinder),
}

/// Precomputed per-frame evaluator for any [`SphericalMap`], hoisting trig out of pixel loops.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PreparedMap {
    Perspective {
        forward: Vector3<f64>,
        right_scaled: Vector3<f64>,
        up_scaled: Vector3<f64>,
    },
    Panini {
        d: f64,
        sin_pitch: f64,
        cos_pitch: f64,
        u_min: f64,
        u_max: f64,
        v_min: f64,
        v_max: f64,
        lon_min: f64,
        lon_max: f64,
        lip_min: f64,
        lip_max: f64,
    },
    Equirectangular(Equirectangular),
    Cylinder(Cylinder),
}

impl PreparedMap {
    /// Map output NDC `[nx, ny] ∈ [-1, 1]²` (`+Y` up) → unit ray on `S²`.
    #[inline]
    pub(crate) fn ndc_to_ray(&self, ndc: [f64; 2]) -> Option<Vector3<f64>> {
        if !ndc[0].is_finite() || !ndc[1].is_finite() {
            return None;
        }
        match *self {
            Self::Perspective {
                forward,
                right_scaled,
                up_scaled,
            } => (forward + right_scaled * ndc[0] + up_scaled * ndc[1]).try_normalize(1e-12),
            Self::Panini {
                d,
                sin_pitch,
                cos_pitch,
                u_min,
                u_max,
                v_min,
                v_max,
                ..
            } => {
                let u = 0.5 * ((1.0 - ndc[0]) * u_min + (1.0 + ndc[0]) * u_max);
                let v = 0.5 * ((1.0 - ndc[1]) * v_min + (1.0 + ndc[1]) * v_max);
                let p = panini_unproject(u, v, d)?;
                Some(Vector3::new(
                    p.x,
                    cos_pitch * p.y - sin_pitch * p.z,
                    sin_pitch * p.y + cos_pitch * p.z,
                ))
            }
            Self::Equirectangular(e) => e.ndc_to_ray(ndc),
            Self::Cylinder(c) => c.ndc_to_ray(ndc),
        }
    }

    /// Map normalized input UV `[u, v] ∈ [0, 1]²` (`v = 0` top) → unit ray on `S²`.
    #[inline]
    pub(crate) fn uv_to_ray(&self, uv: [f64; 2]) -> Option<Vector3<f64>> {
        if !(0.0..=1.0).contains(&uv[0]) || !(0.0..=1.0).contains(&uv[1]) {
            return None;
        }
        self.ndc_to_ray([2.0 * uv[0] - 1.0, 1.0 - 2.0 * uv[1]])
    }

    /// Map unit surface ray → normalized input UV `[u, v] ∈ [0, 1]²` (`v = 0` top).
    #[inline]
    pub(crate) fn ray_to_uv(&self, ray: Vector3<f64>) -> Option<[f64; 2]> {
        match *self {
            Self::Perspective { .. } => None,
            Self::Panini {
                d,
                sin_pitch,
                cos_pitch,
                u_min,
                u_max,
                v_min,
                v_max,
                ..
            } => {
                let ray_p = Vector3::new(
                    ray.x,
                    cos_pitch * ray.y + sin_pitch * ray.z,
                    -sin_pitch * ray.y + cos_pitch * ray.z,
                );
                let [up, vp] = panini_project(ray_p, d)?;
                let u = (up - u_min) / (u_max - u_min);
                let v = (v_max - vp) / (v_max - v_min);
                ((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)).then_some([u, v])
            }
            Self::Equirectangular(e) => e.ray_to_uv(ray),
            Self::Cylinder(c) => c.ray_to_uv(ray),
        }
    }

    /// Conservatively classify the closed geodesic ball `B(ray, rho)` on `S²` against
    /// this mono surface (`Perspective` output charts always return `Empty`).
    #[inline]
    pub(crate) fn classify_ball(&self, ray: Vector3<f64>, rho: f64) -> super::BallClass {
        use super::BallClass;
        use std::f64::consts::{FRAC_PI_2, PI};
        const SAFETY_RAD: f64 = 2.0e-5;

        let delta = rho + SAFETY_RAD;
        match *self {
            Self::Perspective { .. } => BallClass::Empty,
            Self::Cylinder(c) => {
                let full_360 = c.lon_min <= -PI + 1e-12 && c.lon_max >= PI - 1e-12;
                classify_lat_lon_ball(
                    ray,
                    delta,
                    c.lon_min,
                    c.lon_max,
                    c.v_min.atan(),
                    c.v_max.atan(),
                    full_360,
                    false,
                    false,
                )
            }
            Self::Equirectangular(e) => {
                let full_360 = e.lon_min <= -PI + 1e-12 && e.lon_max >= PI - 1e-12;
                classify_lat_lon_ball(
                    ray,
                    delta,
                    e.lon_min,
                    e.lon_max,
                    e.lat_min,
                    e.lat_max,
                    full_360,
                    full_360 && e.lat_max >= FRAC_PI_2 - 1e-9,
                    full_360 && e.lat_min <= -FRAC_PI_2 + 1e-9,
                )
            }
            Self::Panini {
                d,
                sin_pitch,
                cos_pitch,
                v_min,
                v_max,
                lon_min,
                lon_max,
                lip_min,
                lip_max,
                ..
            } => {
                // Reuse the exact `Rx(-axis_pitch)` transform from `ray_to_uv`.
                let r = Vector3::new(
                    ray.x,
                    cos_pitch * ray.y + sin_pitch * ray.z,
                    -sin_pitch * ray.y + cos_pitch * ray.z,
                );
                let lat = r.y.clamp(-1.0, 1.0).asin();
                let pole_dist = FRAC_PI_2 - lat.abs();
                let lon = r.x.atan2(-r.z);
                let d_lon_min = dist_to_meridian(r, lon_min);
                let d_lon_max = dist_to_meridian(r, lon_max);
                if pole_dist > delta
                    && (lon < lon_min || lon > lon_max)
                    && d_lon_min > delta
                    && d_lon_max > delta
                {
                    return BallClass::Empty;
                }
                let r_h = r.x.hypot(-r.z);
                let denom = d * r_h - r.z;
                let chord = 2.0 * (0.5 * delta).sin();
                let g_hi = v_max * denom - (d + 1.0) * r.y;
                let g_lo = (d + 1.0) * r.y - v_min * denom;
                if denom > 0.0 && (g_hi < -lip_max * chord || g_lo < -lip_min * chord) {
                    return BallClass::Empty;
                }
                if pole_dist > delta
                    && lon >= lon_min
                    && lon <= lon_max
                    && d_lon_min >= delta
                    && d_lon_max >= delta
                    && denom > 1e-6
                    && g_hi >= lip_max * chord
                    && g_lo >= lip_min * chord
                {
                    BallClass::Full
                } else {
                    BallClass::MixedSingle
                }
            }
        }
    }

    /// Whether horizontal UV wraps smoothly across 360°.
    #[inline]
    pub(crate) fn wraps_360(&self) -> bool {
        match *self {
            Self::Equirectangular(e) => e.wraps_360(),
            Self::Cylinder(c) => c.wraps_360(),
            Self::Perspective { .. } | Self::Panini { .. } => false,
        }
    }
}

impl SphericalMap {
    /// Precompute per-frame constants (`aspect` is only required for `Perspective`).
    pub(crate) fn prepare(&self, aspect: f64) -> Option<PreparedMap> {
        match *self {
            Self::Perspective(pose) => {
                if !aspect.is_finite()
                    || aspect <= 0.0
                    || !(1.0..=179.0).contains(&pose.fov_degrees)
                {
                    return None;
                }
                let tan_v = (f64::from(pose.fov_degrees) * 0.5).to_radians().tan();
                let (right, up, forward) =
                    Self::perspective_basis(f64::from(pose.yaw), f64::from(pose.pitch));
                Some(PreparedMap::Perspective {
                    forward,
                    right_scaled: right * (tan_v * aspect),
                    up_scaled: up * tan_v,
                })
            }
            Self::Panini(p) => {
                let (sin_pitch, cos_pitch) = p.axis_pitch.sin_cos();
                let r_lo = panini_unproject(p.u_min, 0.0, p.d)?;
                let r_hi = panini_unproject(p.u_max, 0.0, p.d)?;
                Some(PreparedMap::Panini {
                    d: p.d,
                    sin_pitch,
                    cos_pitch,
                    u_min: p.u_min,
                    u_max: p.u_max,
                    v_min: p.v_min,
                    v_max: p.v_max,
                    lon_min: r_lo.x.atan2(-r_lo.z),
                    lon_max: r_hi.x.atan2(-r_hi.z),
                    lip_min: (p.d + 1.0) * (p.v_min * p.v_min + 1.0).sqrt(),
                    lip_max: (p.d + 1.0) * (p.v_max * p.v_max + 1.0).sqrt(),
                })
            }
            Self::Equirectangular(e) => Some(PreparedMap::Equirectangular(e)),
            Self::Cylinder(c) => Some(PreparedMap::Cylinder(c)),
        }
    }

    /// Zero-roll orthonormal basis `(right, up, forward)` in `S²` (`+yaw` left, `+pitch` up).
    #[inline]
    pub(crate) fn perspective_basis(
        yaw: f64,
        pitch: f64,
    ) -> (Vector3<f64>, Vector3<f64>, Vector3<f64>) {
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let forward = Vector3::new(-cp * sy, sp, -cp * cy);
        let right = Vector3::new(cy, 0.0, -sy);
        let up = Vector3::new(sp * sy, cp, sp * cy);
        (right, up, forward)
    }

    /// Map NDC `[nx, ny] ∈ [-1, 1]²` → unit world ray on `S²`.
    #[inline]
    pub(crate) fn ndc_to_ray(&self, ndc: [f64; 2], aspect: f64) -> Option<Vector3<f64>> {
        self.prepare(aspect)?.ndc_to_ray(ndc)
    }

    /// Natural isotropic aspect ratio for non-perspective maps, or `16/9` for perspective.
    pub fn natural_aspect(&self) -> f64 {
        match self {
            Self::Perspective(_) => 16.0 / 9.0,
            Self::Panini(p) => p.natural_aspect(),
            Self::Equirectangular(e) => e.natural_aspect(),
            Self::Cylinder(c) => c.natural_aspect(),
        }
    }

    /// Validate map parameters.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        match self {
            Self::Perspective(pose) => {
                expect_finite("perspective.yaw", f64::from(pose.yaw))?;
                expect_finite("perspective.pitch", f64::from(pose.pitch))?;
                expect_finite("perspective.fov_degrees", f64::from(pose.fov_degrees))?;
                expect_in_range(
                    "perspective.fov_degrees",
                    f64::from(pose.fov_degrees),
                    1.0,
                    179.0,
                )
            }
            Self::Panini(p) => p.validate(),
            Self::Equirectangular(e) => e.validate(),
            Self::Cylinder(c) => c.validate(),
        }
    }

    /// Conservative interval box of unnormalized world rays covering NDC rectangle
    /// `[min[0]..max[0]] × [min[1]..max[1]]`.
    pub(crate) fn ndc_rect_ray_interval(
        &self,
        min: [f64; 2],
        max: [f64; 2],
        aspect: f64,
    ) -> Option<[Interval; 3]> {
        let ix = Interval::new(min[0], max[0]);
        let iy = Interval::new(min[1], max[1]);
        if !ix.finite() || !iy.finite() || self.validate().is_err() {
            return None;
        }
        match *self {
            Self::Perspective(pose) => {
                if !aspect.is_finite()
                    || aspect <= 0.0
                    || !(1.0..=179.0).contains(&pose.fov_degrees)
                {
                    return None;
                }
                let tan_v = (f64::from(pose.fov_degrees) * 0.5).to_radians().tan();
                let (right, up, forward) =
                    Self::perspective_basis(f64::from(pose.yaw), f64::from(pose.pitch));
                let sx = ix.scale(tan_v * aspect);
                let sy = iy.scale(tan_v);
                Some([
                    sx.scale(right.x) + sy.scale(up.x) + Interval::point(forward.x),
                    sx.scale(right.y) + sy.scale(up.y) + Interval::point(forward.y),
                    sx.scale(right.z) + sy.scale(up.z) + Interval::point(forward.z),
                ])
            }
            Self::Panini(p) => {
                let u_lo = 0.5 * ((1.0 - min[0]) * p.u_min + (1.0 + min[0]) * p.u_max);
                let u_hi = 0.5 * ((1.0 - max[0]) * p.u_min + (1.0 + max[0]) * p.u_max);
                let v_lo = 0.5 * ((1.0 - min[1]) * p.v_min + (1.0 + min[1]) * p.v_max);
                let v_hi = 0.5 * ((1.0 - max[1]) * p.v_min + (1.0 + max[1]) * p.v_max);
                let r_lo = panini_unproject(u_lo, 0.0, p.d)?;
                let r_hi = panini_unproject(u_hi, 0.0, p.d)?;
                let eps = 8.0 * f64::EPSILON * std::f64::consts::PI;
                let lon_lo = (r_lo.x.atan2(-r_lo.z) - eps).max(-std::f64::consts::PI);
                let lon_hi = (r_hi.x.atan2(-r_hi.z) + eps).min(std::f64::consts::PI);
                let (sin_lon, cos_lon) = trig_intervals(lon_lo, lon_hi);
                let iv = Interval::new(v_lo, v_hi);
                let tan_lat = iv * (cos_lon.shift(p.d)).scale(1.0 / (p.d + 1.0));
                let rz = cos_lon.scale(-1.0);
                let (s, c) = p.axis_pitch.sin_cos();
                Some([
                    sin_lon,
                    tan_lat.scale(c) - rz.scale(s),
                    tan_lat.scale(s) + rz.scale(c),
                ])
            }
            Self::Equirectangular(e) => {
                let lon_lo = 0.5 * ((1.0 - min[0]) * e.lon_min + (1.0 + min[0]) * e.lon_max);
                let lon_hi = 0.5 * ((1.0 - max[0]) * e.lon_min + (1.0 + max[0]) * e.lon_max);
                let lat_lo = 0.5 * ((1.0 - min[1]) * e.lat_min + (1.0 + min[1]) * e.lat_max);
                let lat_hi = 0.5 * ((1.0 - max[1]) * e.lat_min + (1.0 + max[1]) * e.lat_max);
                let (sin_lon, cos_lon) = trig_intervals(lon_lo, lon_hi);
                let (sin_lat, cos_lat) = trig_intervals(lat_lo, lat_hi);
                Some([cos_lat * sin_lon, sin_lat, (cos_lat * cos_lon).scale(-1.0)])
            }
            Self::Cylinder(c) => {
                let lon_lo = 0.5 * ((1.0 - min[0]) * c.lon_min + (1.0 + min[0]) * c.lon_max);
                let lon_hi = 0.5 * ((1.0 - max[0]) * c.lon_min + (1.0 + max[0]) * c.lon_max);
                let v_lo = 0.5 * ((1.0 - min[1]) * c.v_min + (1.0 + min[1]) * c.v_max);
                let v_hi = 0.5 * ((1.0 - max[1]) * c.v_min + (1.0 + max[1]) * c.v_max);
                let (sin_lon, cos_lon) = trig_intervals(lon_lo, lon_hi);
                Some([sin_lon, Interval::new(v_lo, v_hi), cos_lon.scale(-1.0)])
            }
        }
    }

    /// Certify that every world ray in `ray_box` projects strictly inside this mono surface.
    pub(crate) fn covers_ray_interval(
        &self,
        r_world_to_surface: &Matrix3<f64>,
        [rx, ry, rz]: [Interval; 3],
    ) -> bool {
        let r = r_world_to_surface;
        let sx = rx.scale(r[(0, 0)]) + ry.scale(r[(0, 1)]) + rz.scale(r[(0, 2)]);
        let sy = rx.scale(r[(1, 0)]) + ry.scale(r[(1, 1)]) + rz.scale(r[(1, 2)]);
        let sz = rx.scale(r[(2, 0)]) + ry.scale(r[(2, 1)]) + rz.scale(r[(2, 2)]);
        let neg_sz = sz.scale(-1.0);

        match *self {
            Self::Perspective(_) => false,
            Self::Panini(p) => {
                let (s, c) = (-p.axis_pitch).sin_cos();
                let px = sx;
                let py = sy.scale(c) - sz.scale(s);
                let pz = sy.scale(s) + sz.scale(c);
                let neg_pz = pz.scale(-1.0);
                let r_h = (px.square() + neg_pz.square()).sqrt();
                if !r_h.finite() || r_h.lo <= 1e-6 {
                    return false;
                }
                let cos_lon = neg_pz / r_h;
                let sin_lon = px / r_h;
                if p.d > 1.0 {
                    let front = cos_lon.scale(p.d).shift(1.0);
                    if !front.finite() || front.lo < 0.0 {
                        return false;
                    }
                }
                let denom = cos_lon.shift(p.d);
                if !denom.finite() || denom.lo <= 1e-5 {
                    return false;
                }
                let sc = Interval::point(p.d + 1.0) / denom;
                let up = sc * sin_lon;
                let vp = sc * (py / r_h);
                up.inside(p.u_min, p.u_max) && vp.inside(p.v_min, p.v_max)
            }
            Self::Equirectangular(e) => {
                let full_360 =
                    e.lon_min <= -std::f64::consts::PI && e.lon_max >= std::f64::consts::PI;
                let lon_ok = full_360
                    || Interval::atan2(sx, neg_sz)
                        .is_some_and(|lon| lon.inside(e.lon_min, e.lon_max));
                if !lon_ok {
                    return false;
                }
                let r_norm = (sx.square() + sy.square() + sz.square()).sqrt();
                if !r_norm.finite() || r_norm.lo <= 1e-6 {
                    return false;
                }
                (sy / r_norm).asin().inside(e.lat_min, e.lat_max)
            }
            Self::Cylinder(c) => {
                let r_h = (sx.square() + neg_sz.square()).sqrt();
                if !r_h.finite() || r_h.lo <= 1e-6 {
                    return false;
                }
                let full_360 =
                    c.lon_min <= -std::f64::consts::PI && c.lon_max >= std::f64::consts::PI;
                let lon_ok = full_360
                    || Interval::atan2(sx, neg_sz)
                        .is_some_and(|lon| lon.inside(c.lon_min, c.lon_max));
                lon_ok && (sy / r_h).inside(c.v_min, c.v_max)
            }
        }
    }

    /// Build a [`SurfaceMap`](crate::stitch::SurfaceMap) pairing this mono input surface
    /// with any output [`SphericalMap`].
    pub(crate) fn mono_surface_map(
        self,
        framing: &Framing,
        out_map: SphericalMap,
        aspect: f64,
    ) -> Box<dyn crate::stitch::SurfaceMap> {
        Box::new(MonoSurfaceMap {
            in_map: self,
            prepared_in: self.prepare(1.0),
            r_world_to_surface: super::camera_rig::framing_world_to_rig(framing),
            out_map,
            prepared_out: out_map.prepare(aspect),
            aspect,
        })
    }

    /// Pack into `SphericalMapUniforms` matching `shaders/spherical_map.wgsl`.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_uniforms(&self, aspect: f64) -> GpuSphericalMap {
        match *self {
            Self::Perspective(pose) => {
                let tan_v = (f64::from(pose.fov_degrees) * 0.5).to_radians().tan();
                let (r, u, f) = Self::perspective_basis(f64::from(pose.yaw), f64::from(pose.pitch));
                let scale_v = |v: Vector3<f64>, s: f64| {
                    [(v.x * s) as f32, (v.y * s) as f32, (v.z * s) as f32, 0.0]
                };
                GpuSphericalMap {
                    mode: [0, 0, 0, 0],
                    forward: scale_v(f, 1.0),
                    right: scale_v(r, tan_v * aspect),
                    up: scale_v(u, tan_v),
                    bounds: [0.0; 4],
                    params: [0.0; 4],
                }
            }
            Self::Panini(p) => {
                let (s, c) = p.axis_pitch.sin_cos();
                GpuSphericalMap {
                    mode: [1, 0, 0, 0],
                    forward: [0.0; 4],
                    right: [0.0; 4],
                    up: [0.0; 4],
                    bounds: [
                        p.u_min as f32,
                        p.u_max as f32,
                        p.v_min as f32,
                        p.v_max as f32,
                    ],
                    params: [p.d as f32, s as f32, c as f32, 0.0],
                }
            }
            Self::Equirectangular(e) => GpuSphericalMap {
                mode: [2, u32::from(e.wraps_360()), 0, 0],
                forward: [0.0; 4],
                right: [0.0; 4],
                up: [0.0; 4],
                bounds: [
                    e.lon_min as f32,
                    e.lon_max as f32,
                    e.lat_min as f32,
                    e.lat_max as f32,
                ],
                params: [0.0; 4],
            },
            Self::Cylinder(c) => GpuSphericalMap {
                mode: [3, u32::from(c.wraps_360()), 0, 0],
                forward: [0.0; 4],
                right: [0.0; 4],
                up: [0.0; 4],
                bounds: [
                    c.lon_min as f32,
                    c.lon_max as f32,
                    c.v_min as f32,
                    c.v_max as f32,
                ],
                params: [0.0; 4],
            },
        }
    }

    /// Pack uniforms for the unified `mono_surface.wgsl` fullscreen pass.
    #[cfg(feature = "gpu")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mono_gpu_uniforms(
        self,
        framing: &Framing,
        out_map: SphericalMap,
        aspect: f64,
        color_scale: [f32; 4],
        color_offset: [f32; 4],
        grade_gain_contrast: [f32; 4],
        grade_tone_chroma: [f32; 4],
        flags: [u32; 4],
        uv_xform: [f32; 4],
        uv_clamp: [f32; 4],
    ) -> MonoSurfaceUniforms {
        let r = super::camera_rig::framing_world_to_rig(framing);
        MonoSurfaceUniforms {
            out_map: out_map.gpu_uniforms(aspect),
            in_map: self.gpu_uniforms(1.0),
            r0: [r[(0, 0)] as f32, r[(0, 1)] as f32, r[(0, 2)] as f32, 0.0],
            r1: [r[(1, 0)] as f32, r[(1, 1)] as f32, r[(1, 2)] as f32, 0.0],
            r2: [r[(2, 0)] as f32, r[(2, 1)] as f32, r[(2, 2)] as f32, 0.0],
            color_scale,
            color_offset,
            grade_gain_contrast,
            grade_tone_chroma,
            flags,
            uv_xform,
            uv_clamp,
        }
    }
}

/// GPU uniform block matching `SphericalMapUniforms` in `shaders/spherical_map.wgsl`.
#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuSphericalMap {
    pub mode: [u32; 4],
    pub forward: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub bounds: [f32; 4],
    pub params: [f32; 4],
}

/// GPU uniform block matching `MonoSurfaceUniforms` in `shaders/mono_surface.wgsl`.
#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MonoSurfaceUniforms {
    pub out_map: GpuSphericalMap,
    pub in_map: GpuSphericalMap,
    pub r0: [f32; 4],
    pub r1: [f32; 4],
    pub r2: [f32; 4],
    pub color_scale: [f32; 4],
    pub color_offset: [f32; 4],
    pub grade_gain_contrast: [f32; 4],
    pub grade_tone_chroma: [f32; 4],
    pub flags: [u32; 4],
    pub uv_xform: [f32; 4],
    pub uv_clamp: [f32; 4],
}

/// Shared GPU program for all mono [`SphericalMap`] inputs (`Panini`, `Equirectangular`, `Cylinder`).
#[cfg(feature = "gpu")]
pub(crate) fn mono_gpu_program() -> crate::render::GpuProgram {
    crate::render::GpuProgram {
        wgsl: concat!(
            include_str!("../shaders/video_sampling.wgsl"),
            include_str!("../shaders/spherical_map.wgsl"),
            include_str!("../shaders/mono_surface.wgsl")
        ),
        vs_entry: "vs_main",
        fs_entry: "fs_main",
        blend: wgpu::BlendState::REPLACE,
        pass: crate::render::GpuPass::MonoSurface,
    }
}

struct MonoSurfaceMap {
    in_map: SphericalMap,
    prepared_in: Option<PreparedMap>,
    r_world_to_surface: Matrix3<f64>,
    out_map: SphericalMap,
    prepared_out: Option<PreparedMap>,
    aspect: f64,
}

impl crate::stitch::SurfaceMap for MonoSurfaceMap {
    fn sample_uv(&self, ndc: [f64; 2]) -> Option<crate::stitch::SurfaceUv> {
        let ray_w = self.prepared_out?.ndc_to_ray(ndc)?;
        let ray_s = self.r_world_to_surface * ray_w;
        let uv = self.prepared_in?.ray_to_uv(ray_s)?;
        Some(crate::stitch::SurfaceUv {
            u: uv[0],
            v: uv[1],
            edge: 1.0,
        })
    }

    fn covers_ndc(&self, min: [f64; 2], max: [f64; 2], _rotation_bound: f64) -> bool {
        let Some(ray_box) = self.out_map.ndc_rect_ray_interval(min, max, self.aspect) else {
            return false;
        };
        self.in_map
            .covers_ray_interval(&self.r_world_to_surface, ray_box)
    }
}

// ---- Math Primitives ----

/// Exact geodesic distance on `S²` from unit ray `r` to the closed meridian half-circle
/// `{lon = lon0, lat ∈ [-π/2, π/2]}`.
#[inline]
fn dist_to_meridian(r: Vector3<f64>, lon0: f64) -> f64 {
    let (s0, c0) = lon0.sin_cos();
    let a = r.x * s0 - r.z * c0;
    if a >= 0.0 {
        (r.x * c0 + r.z * s0).abs().min(1.0).asin()
    } else {
        std::f64::consts::FRAC_PI_2 - r.y.abs().min(1.0).asin()
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn classify_lat_lon_ball(
    r: Vector3<f64>,
    delta: f64,
    lon_min: f64,
    lon_max: f64,
    lat_min: f64,
    lat_max: f64,
    full_360: bool,
    covers_north_pole: bool,
    covers_south_pole: bool,
) -> super::BallClass {
    use super::BallClass;
    let lat = r.y.clamp(-1.0, 1.0).asin();
    if lat + delta < lat_min || lat - delta > lat_max {
        return BallClass::Empty;
    }
    let pole_dist = std::f64::consts::FRAC_PI_2 - lat.abs();
    if !full_360 && pole_dist > delta {
        let lon = r.x.atan2(-r.z);
        if (lon < lon_min || lon > lon_max)
            && dist_to_meridian(r, lon_min) > delta
            && dist_to_meridian(r, lon_max) > delta
        {
            return BallClass::Empty;
        }
    }
    if (!covers_south_pole && lat - delta < lat_min)
        || (!covers_north_pole && lat + delta > lat_max)
    {
        return BallClass::MixedSingle;
    }
    if full_360 {
        return BallClass::Full;
    }
    if pole_dist <= delta {
        return BallClass::MixedSingle;
    }
    let lon = r.x.atan2(-r.z);
    if lon >= lon_min
        && lon <= lon_max
        && dist_to_meridian(r, lon_min) >= delta
        && dist_to_meridian(r, lon_max) >= delta
    {
        BallClass::Full
    } else {
        BallClass::MixedSingle
    }
}

fn trig_intervals(lo: f64, hi: f64) -> (Interval, Interval) {
    use std::f64::consts::{FRAC_PI_2, PI};
    let (s0, s1) = (lo.sin(), hi.sin());
    let mut s_lo = s0.min(s1);
    let mut s_hi = s0.max(s1);
    if lo <= FRAC_PI_2 && FRAC_PI_2 <= hi {
        s_hi = 1.0;
    }
    if lo <= -FRAC_PI_2 && -FRAC_PI_2 <= hi {
        s_lo = -1.0;
    }
    let (c0, c1) = (lo.cos(), hi.cos());
    let mut c_lo = c0.min(c1);
    let mut c_hi = c0.max(c1);
    if lo <= 0.0 && 0.0 <= hi {
        c_hi = 1.0;
    }
    if lo <= -PI || hi >= PI {
        c_lo = -1.0;
    }
    (Interval::new(s_lo, s_hi), Interval::new(c_lo, c_hi))
}

/// Forward Generalized Panini horizontal coordinate `u_p(λ, d)`.
#[inline]
pub(crate) fn panini_u(lon: f64, d: f64) -> Option<f64> {
    if !lon.is_finite()
        || !d.is_finite()
        || !(0.0..=MAX_PANINI_D).contains(&d)
        || lon.abs() > std::f64::consts::PI
    {
        return None;
    }
    let cos_lon = lon.cos();
    if d > 1.0 && d * cos_lon + 1.0 < 0.0 {
        return None;
    }
    let denom = d + cos_lon;
    (denom > 1e-9).then(|| (d + 1.0) * lon.sin() / denom)
}

/// Maximum safe horizontal FOV (degrees) for Generalized Panini at compression `d`.
pub(crate) fn max_panini_hfov_deg(d: f64) -> f64 {
    if d < 1.0 {
        (2.0 * (-d).acos().to_degrees() - 2.0).clamp(1.0, 358.0)
    } else if let Some(u_lim) = max_panini_u(d) {
        let lon_lim = panini_unproject(u_lim, 0.0, d)
            .map(|r| r.x.atan2(-r.z))
            .unwrap_or(0.0);
        (2.0 * lon_lim.to_degrees() - 1e-3).clamp(1.0, 358.0)
    } else {
        358.0
    }
}

/// Maximum valid `|u_p|` for `d > 1.0`; unbounded (`None`) for `d ∈ [0, 1]`.
#[inline]
pub(crate) fn max_panini_u(d: f64) -> Option<f64> {
    (d > 1.0).then(|| (d + 1.0) / (d * d - 1.0).sqrt() * 0.9999)
}

/// Forward Generalized Panini projection: unit ray `(x, y, z)` (`-z` forward) → `[u_p, v_p]`.
/// SYNC_WITH: `shaders/spherical_map.wgsl` `panini_project`.
#[inline]
pub(crate) fn panini_project(ray: Vector3<f64>, d: f64) -> Option<[f64; 2]> {
    let r_h = ray.x.hypot(-ray.z);
    if r_h <= 1e-12 {
        return None;
    }
    let cos_lon = -ray.z / r_h;
    if d > 1.0 && d * cos_lon + 1.0 < 0.0 {
        return None;
    }
    let denom = d + cos_lon;
    if denom <= 1e-9 {
        return None;
    }
    let s = (d + 1.0) / denom;
    let u = s * (ray.x / r_h);
    let v = s * (ray.y / r_h);
    (u.is_finite() && v.is_finite()).then_some([u, v])
}

/// Closed-form, **trig-free** inverse Generalized Panini: `(u_p, v_p)` → unit ray.
/// SYNC_WITH: `shaders/spherical_map.wgsl` `panini_unproject`.
#[inline]
pub(crate) fn panini_unproject(u: f64, v: f64, d: f64) -> Option<Vector3<f64>> {
    let dp1 = d + 1.0;
    let k = u / dp1;
    let k2 = k * k;
    let disc = 1.0 + k2 * (1.0 - d * d);
    if disc < 0.0 {
        return None;
    }
    let cos_lon = (-k2 * d + disc.sqrt()) / (1.0 + k2);
    let sin_lon = k * (d + cos_lon);
    let tan_lat = v * (d + cos_lon) / dp1;
    Vector3::new(sin_lon, tan_lat, -cos_lon).try_normalize(1e-12)
}

/// Rotate a vector around `+X` (right) by `angle` radians.
#[inline]
pub(crate) fn rotate_x(v: Vector3<f64>, angle: f64) -> Vector3<f64> {
    if angle.abs() < 1e-15 {
        return v;
    }
    let (s, c) = angle.sin_cos();
    Vector3::new(v.x, c * v.y - s * v.z, s * v.y + c * v.z)
}

/// Build an orthonormal 3×3 rotation matrix from an axis-angle Rodrigues vector.
#[inline]
pub fn rodrigues_matrix(rotvec: [f64; 3]) -> Matrix3<f64> {
    let v = Vector3::new(rotvec[0], rotvec[1], rotvec[2]);
    let theta = v.norm();
    if theta < 1e-12 {
        return Matrix3::new(1.0, -v.z, v.y, v.z, 1.0, -v.x, -v.y, v.x, 1.0);
    }
    let k = v / theta;
    let (s, c) = theta.sin_cos();
    let k_skew = Matrix3::new(0.0, -k.z, k.y, k.z, 0.0, -k.x, -k.y, k.x, 0.0);
    Matrix3::identity() * c + k_skew * s + (k * k.transpose()) * (1.0 - c)
}

/// Extract canonical axis-angle Rodrigues vector (`‖r‖ ∈ [0, π]`) from `R ∈ SO(3)` via Shepperd's method.
pub(crate) fn matrix_to_rodrigues(r: &Matrix3<f64>) -> [f64; 3] {
    let (r00, r11, r22) = (r[(0, 0)], r[(1, 1)], r[(2, 2)]);
    let trace = r00 + r11 + r22;
    let (mut w, mut x, mut y, mut z) = if trace >= r00 && trace >= r11 && trace >= r22 {
        let s = 2.0 * (1.0 + trace).max(0.0).sqrt();
        if s == 0.0 {
            return [0.0; 3];
        }
        (
            0.25 * s,
            (r[(2, 1)] - r[(1, 2)]) / s,
            (r[(0, 2)] - r[(2, 0)]) / s,
            (r[(1, 0)] - r[(0, 1)]) / s,
        )
    } else if r00 >= r11 && r00 >= r22 {
        let s = 2.0 * (1.0 + r00 - r11 - r22).max(0.0).sqrt();
        if s == 0.0 {
            return [0.0; 3];
        }
        (
            (r[(2, 1)] - r[(1, 2)]) / s,
            0.25 * s,
            (r[(0, 1)] + r[(1, 0)]) / s,
            (r[(0, 2)] + r[(2, 0)]) / s,
        )
    } else if r11 >= r22 {
        let s = 2.0 * (1.0 + r11 - r00 - r22).max(0.0).sqrt();
        if s == 0.0 {
            return [0.0; 3];
        }
        (
            (r[(0, 2)] - r[(2, 0)]) / s,
            (r[(0, 1)] + r[(1, 0)]) / s,
            0.25 * s,
            (r[(1, 2)] + r[(2, 1)]) / s,
        )
    } else {
        let s = 2.0 * (1.0 + r22 - r00 - r11).max(0.0).sqrt();
        if s == 0.0 {
            return [0.0; 3];
        }
        (
            (r[(1, 0)] - r[(0, 1)]) / s,
            (r[(0, 2)] + r[(2, 0)]) / s,
            (r[(1, 2)] + r[(2, 1)]) / s,
            0.25 * s,
        )
    };
    if w < 0.0 {
        w = -w;
        x = -x;
        y = -y;
        z = -z;
    }
    let v_norm = (x * x + y * y + z * z).sqrt();
    let scale = if v_norm < 1e-12 {
        if w > 0.0 { 2.0 / w } else { 0.0 }
    } else {
        2.0 * v_norm.atan2(w) / v_norm
    };
    [x * scale, y * scale, z * scale]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::VirtualCamera;

    #[test]
    fn spherical_maps_roundtrip_input_and_output_across_all_types() {
        let maps = [
            SphericalMap::Panini(Panini::symmetric(0.0, 120.0, 60.0).unwrap()),
            SphericalMap::Panini(Panini::symmetric(1.0, 160.0, 70.0).unwrap()),
            SphericalMap::Panini(Panini {
                d: 1.5,
                axis_pitch: -0.2,
                u_min: -1.4,
                u_max: 1.1,
                v_min: -0.5,
                v_max: 0.7,
            }),
            SphericalMap::Equirectangular(Equirectangular::full_360()),
            SphericalMap::Equirectangular(Equirectangular {
                lon_min: -1.4,
                lon_max: 1.2,
                lat_min: -0.7,
                lat_max: 0.6,
            }),
            SphericalMap::Cylinder(Cylinder::symmetric_deg(180.0, 90.0)),
            SphericalMap::Cylinder(Cylinder::symmetric_deg(360.0, 80.0)),
        ];
        for m in maps {
            m.validate().unwrap();
            let prep = m.prepare(1.0).unwrap();
            for iu in 1..10 {
                for iv in 1..10 {
                    let uv = [iu as f64 / 10.0, iv as f64 / 10.0];
                    let ray = prep.uv_to_ray(uv).expect("uv_to_ray");
                    let back = prep.ray_to_uv(ray).expect("ray_to_uv");
                    assert!(
                        (back[0] - uv[0]).abs() < 1e-10 && (back[1] - uv[1]).abs() < 1e-10,
                        "map={m:?} uv={uv:?} back={back:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn panini_d0_matches_perspective_and_max_hfov_validates() {
        for d in [0.0, 0.5, 1.0, 1.5, 2.0] {
            let max_hfov = max_panini_hfov_deg(d);
            Panini::symmetric(d, max_hfov, 60.0).unwrap();
        }
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 60.0,
        };
        let aspect = 16.0 / 9.0;
        let hfov_deg = 2.0 * ((30.0_f64.to_radians().tan() * aspect).atan()).to_degrees();
        let panini = SphericalMap::Panini(Panini::symmetric(0.0, hfov_deg, 60.0).unwrap());
        let persp = SphericalMap::Perspective(pose);
        for nx in [-0.8, 0.0, 0.8] {
            for ny in [-0.8, 0.0, 0.8] {
                let rp = panini.ndc_to_ray([nx, ny], aspect).unwrap();
                let rr = persp.ndc_to_ray([nx, ny], aspect).unwrap();
                assert!((rp - rr).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn perspective_basis_matches_virtual_camera_and_rodrigues_roundtrips() {
        let vc = VirtualCamera::new(&[0.0; 3], &[0.0, 0.0, -1.0]);
        for yaw in [-1.1, 0.0, 0.8] {
            for pitch in [-0.6, 0.0, 0.5] {
                let (r, u, f) = SphericalMap::perspective_basis(yaw, pitch);
                assert!(
                    (f - vc
                        .yaw_pitch_to_direction(yaw as f32, pitch as f32)
                        .cast::<f64>())
                    .norm()
                        < 1e-6
                );
                assert!(r.y.abs() < 1e-12);
                assert!(r.dot(&u).abs() < 1e-12 && r.dot(&f).abs() < 1e-12);
            }
        }
        for rv in [
            [0.0, 0.0, 0.0],
            [0.2, -0.5, 0.3],
            [0.0, 0.0, std::f64::consts::PI],
        ] {
            let m = rodrigues_matrix(rv);
            let m2 = rodrigues_matrix(matrix_to_rodrigues(&m));
            assert!((m - m2).norm() < 1e-10);
        }
    }
}
