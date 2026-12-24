//! Unified output-map fitting solver on `S²`.
//!
//! Derives encoder-aligned output dimensions and fitted [`SphericalMap`]
//! parameters directly from any validated [`Calibration`] (`CameraRig`,
//! `Panini`, `Equirectangular`, or `Cylinder`):
//!
//! - [`FitMapRequest::Perspective`] — largest certified zero-black rectilinear
//!   perspective frame (`≤ 120°` HFOV, `≤ 3.5×` edge stretch, mod-4 × even).
//! - [`FitMapRequest::Panini`] — largest certified zero-black asymmetric
//!   Generalized Panini frame (mod-8 × mod-8).
//! - [`FitMapRequest::Cylinder`] — largest certified zero-black asymmetric
//!   Cylindrical frame (mod-8 × mod-8).
//! - [`FitMapRequest::Equirectangular`] — tight spherical bounding box sized
//!   to 1:1 source pixel density (mod-8 × mod-8).

use nalgebra::Vector3;
use thiserror::Error;

use super::certify_chart;
use crate::calibration::{Calibration, CalibrationError, Projection};
use crate::geometry::RenderPose;
use crate::projection::PreparedInput;
use crate::projection::spherical_map::{
    Cylinder, Equirectangular, MAX_PANINI_D, Panini, SphericalMap, max_panini_u, panini_project,
    panini_unproject, rotate_x,
};
use crate::render::viewport::ViewportSize;
use crate::stitch::{BlendRule, SurfaceMap};

const MAX_PERSP_HFOV_DEG: f64 = 120.0;
const MAX_PERSP_STRETCH: f64 = 3.5;
const MAX_VERTICAL_TANGENT: f64 = 5.671_281_819_617_709; // tan(80°)
const JACOBIAN_EPS: f64 = 1e-5;
const CERTIFY_RECT_BUDGET: usize = 32_768;

/// Output projection family requested from [`Calibration::fit_map`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FitMapRequest {
    /// Certified zero-black rectilinear perspective panorama (mod-4 × even).
    Perspective,
    /// Certified zero-black Generalized Panini panorama (`d ∈ [0, 2]`, mod-8 × mod-8).
    Panini {
        /// Panini compression parameter (`0.0` = perspective, `1.0` = classic Panini).
        d: f64,
        /// Cylinder axis pitch in radians (`0.0` = strictly upright).
        axis_pitch: f64,
    },
    /// Tight spherical bounding Equirectangular export (mod-8 × mod-8).
    Equirectangular,
    /// Certified zero-black Cylindrical panorama (mod-8 × mod-8).
    Cylinder,
}

/// Solved output dimensions and fitted [`SphericalMap`] from [`Calibration::fit_map`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FittedMap {
    /// Resolved output width in pixels (positive, encoder-aligned).
    pub width: u32,
    /// Resolved output height in pixels (positive, encoder-aligned).
    pub height: u32,
    /// Fitted output [`SphericalMap`].
    pub map: SphericalMap,
}

impl FittedMap {
    /// Convert resolved dimensions into a [`ViewportSize`].
    #[cfg(test)]
    fn viewport_size(&self) -> ViewportSize {
        ViewportSize {
            width: self.width,
            height: self.height,
        }
    }

    /// Return the resolved [`RenderPose`] when `self.map` is [`SphericalMap::Perspective`].
    pub fn perspective_pose(&self) -> Option<RenderPose> {
        match self.map {
            SphericalMap::Perspective(pose) => Some(pose),
            _ => None,
        }
    }
}

/// Errors returned by [`Calibration::fit_map`].
#[derive(Debug, Error)]
pub enum NativePanoramaError {
    /// The calibration failed validation.
    #[error(transparent)]
    InvalidCalibration(#[from] CalibrationError),
    /// `max_width` was smaller than the minimum encoder-aligned width.
    #[error("max_width is too small for aligned output dimensions, got {0}")]
    InvalidMaxWidth(u32),
    /// The calibration did not produce a valid covered region.
    #[error("calibration does not produce a valid covered native panorama: {0}")]
    NoValidRegion(&'static str),
}

impl Calibration {
    /// Fit output dimensions and projection parameters to this calibration's covered
    /// spherical footprint (`1:1` center source pixel density unless capped by `max_width`).
    pub fn fit_map(
        &self,
        request: FitMapRequest,
        max_width: Option<u32>,
    ) -> Result<FittedMap, NativePanoramaError> {
        self.validate()?;
        let input = PreparedInput::new(self);
        match request {
            FitMapRequest::Perspective => fit_perspective(self, &input, max_width),
            FitMapRequest::Panini { d, axis_pitch } => {
                fit_panini(self, &input, d, axis_pitch, max_width)
            }
            FitMapRequest::Equirectangular => fit_equirectangular(self, &input, max_width),
            FitMapRequest::Cylinder => fit_cylinder(self, &input, max_width),
        }
    }
}

// ---- Perspective Fitter ----

fn fit_perspective(
    cal: &Calibration,
    input: &PreparedInput,
    max_width: Option<u32>,
) -> Result<FittedMap, NativePanoramaError> {
    if let Some(limit) = max_width
        && limit < 4
    {
        return Err(NativePanoramaError::InvalidMaxWidth(limit));
    }
    let (mut yaw, mut pitch) = find_covered_anchor(cal, input).ok_or(
        NativePanoramaError::NoValidRegion("no covered view direction found"),
    )?;
    let ux_cap = (MAX_PERSP_HFOV_DEG * 0.5).to_radians().tan();
    let cam_sizes: Vec<(u32, u32)> = cal.lenses.iter().map(|l| (l.width, l.height)).collect();
    let wraps_360 = input_wraps_360(cal);

    for _ in 0..5 {
        let maps = tangent_maps(cal, yaw, pitch);
        let Some((_, sx_center)) = tangent_center_scale(&maps, &cam_sizes, wraps_360) else {
            break;
        };
        let min_sx = sx_center / MAX_PERSP_STRETCH;
        let ux_pos = bisect_horizontal_limit(&maps, &cam_sizes, 1.0, ux_cap, min_sx, wraps_360);
        let ux_neg = bisect_horizontal_limit(&maps, &cam_sizes, -1.0, ux_cap, min_sx, wraps_360);
        if ux_pos <= 0.0 || ux_neg <= 0.0 {
            break;
        }
        let Some((uy_lo, uy_hi)) = vertical_bounds_across(&maps, -ux_neg, ux_pos) else {
            break;
        };
        if uy_hi <= uy_lo {
            break;
        }
        let dyaw = -0.5 * ((-ux_neg).atan() + ux_pos.atan());
        let dpitch = 0.5 * (uy_lo.atan() + uy_hi.atan());
        let next_yaw = yaw + dyaw as f32;
        let next_pitch = (pitch + dpitch as f32).clamp(-1.45, 1.45);
        let next_ray = cal
            .virtual_camera()
            .yaw_pitch_to_direction(next_yaw, next_pitch)
            .cast::<f64>();
        if input.covers_ray(next_ray) {
            yaw = next_yaw;
            pitch = next_pitch;
        } else {
            break;
        }
        if dyaw.abs().max(dpitch.abs()) < 1e-4 {
            break;
        }
    }

    let maps = tangent_maps(cal, yaw, pitch);
    let (f_center, sx_center) = tangent_center_scale(&maps, &cam_sizes, wraps_360).ok_or(
        NativePanoramaError::NoValidRegion("could not evaluate source pixel scale at center"),
    )?;
    let min_sx = sx_center / MAX_PERSP_STRETCH;
    let t_h_max = bisect_horizontal_limit(&maps, &cam_sizes, 1.0, ux_cap, min_sx, wraps_360).min(
        bisect_horizontal_limit(&maps, &cam_sizes, -1.0, ux_cap, min_sx, wraps_360),
    );
    if !t_h_max.is_finite() || t_h_max <= 1e-4 {
        return Err(NativePanoramaError::NoValidRegion(
            "horizontal coverage around center is empty",
        ));
    }

    // Maximize symmetric rectangle [-t_h, t_h] × [-t_v, t_v].
    let mut running_tv = vertical_span_at(&maps, 0.0)
        .map(|(lo, hi)| hi.min(-lo))
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or(NativePanoramaError::NoValidRegion(
            "vertical coverage around center is empty",
        ))?;
    let mut best = None;
    let mut best_area = 0.0;
    for step in 1..=32 {
        let th = t_h_max * (step as f64 / 32.0);
        let (Some((lo_r, hi_r)), Some((lo_l, hi_l))) =
            (vertical_span_at(&maps, th), vertical_span_at(&maps, -th))
        else {
            break;
        };
        running_tv = running_tv.min(hi_r).min(-lo_r).min(hi_l).min(-lo_l);
        if running_tv <= 0.0 {
            break;
        }
        let area = th * running_tv;
        if area >= best_area {
            best_area = area;
            best = Some((th, running_tv));
        }
    }
    let (t_h, t_v) = best.ok_or(NativePanoramaError::NoValidRegion(
        "vertical coverage around center is empty",
    ))?;

    let native_w = 2.0 * t_h * f_center;
    let native_h = 2.0 * t_v * f_center;
    if !native_w.is_finite() || !native_h.is_finite() || native_w < 4.0 || native_h < 2.0 {
        return Err(NativePanoramaError::NoValidRegion(
            "resolved dimensions are smaller than minimum encoder size",
        ));
    }
    let (width, height) = align_dims(native_w, t_h / t_v, max_width, 4, 2)?;
    let aspect = f64::from(width) / f64::from(height);
    let fov_initial = (2.0 * t_v.min(t_h / aspect).atan().to_degrees()) as f32;
    if !fov_initial.is_finite() || !(1.0..=179.0).contains(&fov_initial) {
        return Err(NativePanoramaError::NoValidRegion(
            "resolved vertical FOV is outside supported [1, 179] degree range",
        ));
    }
    let pose = certify_or_shrink_fov(
        input,
        aspect,
        RenderPose {
            yaw,
            pitch,
            fov_degrees: fov_initial,
        },
    )
    .ok_or(NativePanoramaError::NoValidRegion(
        "could not certify zero-border coverage for resolved frame",
    ))?;
    Ok(FittedMap {
        width,
        height,
        map: SphericalMap::Perspective(pose),
    })
}

// ---- Inscribed Map Fitters (Panini & Cylinder) ----

fn fit_panini(
    cal: &Calibration,
    input: &PreparedInput,
    d: f64,
    axis_pitch: f64,
    max_width: Option<u32>,
) -> Result<FittedMap, NativePanoramaError> {
    if !d.is_finite() || !(0.0..=MAX_PANINI_D).contains(&d) {
        return Err(NativePanoramaError::InvalidCalibration(
            CalibrationError::OutOfRange {
                field: "panini.d".into(),
                value: d,
                min: 0.0,
                max: MAX_PANINI_D,
            },
        ));
    }
    if !axis_pitch.is_finite() || axis_pitch.abs() >= std::f64::consts::FRAC_PI_2 - 1e-3 {
        return Err(NativePanoramaError::InvalidCalibration(
            CalibrationError::OutOfRange {
                field: "panini.axis_pitch".into(),
                value: axis_pitch,
                min: -std::f64::consts::FRAC_PI_2 + 1e-3,
                max: std::f64::consts::FRAC_PI_2 - 1e-3,
            },
        ));
    }
    if let Some(limit) = max_width
        && limit < 8
    {
        return Err(NativePanoramaError::InvalidMaxWidth(limit));
    }
    let (ay, ap) = find_covered_anchor(cal, input).ok_or(NativePanoramaError::NoValidRegion(
        "no covered direction on sphere",
    ))?;
    let anchor_ray = cal
        .virtual_camera()
        .yaw_pitch_to_direction(ay, ap)
        .cast::<f64>();
    let [u0, v0] = panini_project(rotate_x(anchor_ray, -axis_pitch), d).ok_or(
        NativePanoramaError::NoValidRegion("anchor outside Panini domain"),
    )?;
    let u_cap = max_panini_u(d)
        .map(|lim| (lim - 1e-3).min(4.0))
        .unwrap_or(4.0);
    let covered = |u: f64, v: f64| {
        panini_unproject(u, v, d).is_some_and(|rp| input.covers_ray(rotate_x(rp, axis_pitch)))
    };
    let (u_min, u_max, v_min, v_max) =
        inscribed_rect_2d(&covered, (-u_cap, u_cap), MAX_VERTICAL_TANGENT, (u0, v0)).ok_or(
            NativePanoramaError::NoValidRegion("no inscribed Panini rectangle found"),
        )?;

    let probe = SphericalMap::Panini(Panini {
        d,
        axis_pitch,
        u_min,
        u_max,
        v_min,
        v_max,
    });
    let px_per_unit =
        center_px_per_unit(cal, probe).unwrap_or_else(|| f64::from(cal.lenses[0].width) * 0.5);
    let (width, height) = align_dims(
        (u_max - u_min) * px_per_unit,
        (u_max - u_min) / (v_max - v_min),
        max_width,
        8,
        8,
    )?;
    let map = certify_inscribed_bounds(input, u_min, u_max, v_min, v_max, |a, b, c, e| {
        SphericalMap::Panini(Panini {
            d,
            axis_pitch,
            u_min: a,
            u_max: b,
            v_min: c,
            v_max: e,
        })
    })
    .ok_or(NativePanoramaError::NoValidRegion(
        "could not certify zero-border Panini coverage",
    ))?;
    Ok(FittedMap { width, height, map })
}

fn fit_cylinder(
    cal: &Calibration,
    input: &PreparedInput,
    max_width: Option<u32>,
) -> Result<FittedMap, NativePanoramaError> {
    if let Some(limit) = max_width
        && limit < 8
    {
        return Err(NativePanoramaError::InvalidMaxWidth(limit));
    }
    let (ay, ap) = find_covered_anchor(cal, input).ok_or(NativePanoramaError::NoValidRegion(
        "no covered direction on sphere",
    ))?;
    let anchor_ray = cal
        .virtual_camera()
        .yaw_pitch_to_direction(ay, ap)
        .cast::<f64>();
    let r_h = anchor_ray.x.hypot(-anchor_ray.z).max(1e-6);
    let seed = (anchor_ray.x.atan2(-anchor_ray.z), anchor_ray.y / r_h);
    let covered = |lon: f64, vp: f64| {
        let (s, c) = lon.sin_cos();
        Vector3::new(s, vp, -c)
            .try_normalize(1e-12)
            .is_some_and(|r| input.covers_ray(r))
    };
    let pi = std::f64::consts::PI;
    let (lon_min, lon_max, v_min, v_max) =
        inscribed_rect_2d(&covered, (-pi, pi), MAX_VERTICAL_TANGENT, seed).ok_or(
            NativePanoramaError::NoValidRegion("no inscribed Cylinder rectangle found"),
        )?;
    let probe = SphericalMap::Cylinder(Cylinder {
        lon_min,
        lon_max,
        v_min,
        v_max,
    });
    let px_per_unit = center_px_per_unit(cal, probe)
        .unwrap_or_else(|| f64::from(cal.lenses[0].width) / (lon_max - lon_min).max(1e-3));
    let (width, height) = align_dims(
        (lon_max - lon_min) * px_per_unit,
        (lon_max - lon_min) / (v_max - v_min),
        max_width,
        8,
        8,
    )?;
    let map = if (lon_max - lon_min) >= std::f64::consts::TAU - 1e-4 {
        certify_periodic_cylinder_v(input, -pi, pi, v_min, v_max).or_else(|| {
            certify_inscribed_bounds(input, lon_min, lon_max, v_min, v_max, |a, b, c, e| {
                SphericalMap::Cylinder(Cylinder {
                    lon_min: a,
                    lon_max: b,
                    v_min: c,
                    v_max: e,
                })
            })
        })
    } else {
        certify_inscribed_bounds(input, lon_min, lon_max, v_min, v_max, |a, b, c, e| {
            SphericalMap::Cylinder(Cylinder {
                lon_min: a,
                lon_max: b,
                v_min: c,
                v_max: e,
            })
        })
    }
    .ok_or(NativePanoramaError::NoValidRegion(
        "could not certify zero-border Cylinder coverage",
    ))?;
    Ok(FittedMap { width, height, map })
}

// ---- Bounding Fitter (Equirectangular) ----

fn fit_equirectangular(
    cal: &Calibration,
    input: &PreparedInput,
    max_width: Option<u32>,
) -> Result<FittedMap, NativePanoramaError> {
    if let Some(limit) = max_width
        && limit < 8
    {
        return Err(NativePanoramaError::InvalidMaxWidth(limit));
    }
    let pi = std::f64::consts::PI;
    let half_pi = std::f64::consts::FRAC_PI_2;
    let lon_step = std::f64::consts::TAU / 180.0;
    let lat_step = pi / 90.0;
    let ray_at = |lon: f64, lat: f64| {
        let (slon, clon) = lon.sin_cos();
        let (slat, clat) = lat.sin_cos();
        Vector3::new(clat * slon, slat, -clat * clon)
    };
    let (mut lon_min, mut lon_max) = (pi, -pi);
    let (mut lat_min, mut lat_max) = (half_pi, -half_pi);
    let (mut lon_min_lat, mut lon_max_lat, mut lat_min_lon, mut lat_max_lon) = (0.0, 0.0, 0.0, 0.0);
    let mut found = false;
    let mut record_hit = |lon: f64, lat: f64| {
        found = true;
        if lat.cos() > 1e-6 {
            if lon < lon_min {
                lon_min = lon;
                lon_min_lat = lat;
            }
            if lon > lon_max {
                lon_max = lon;
                lon_max_lat = lat;
            }
        }
        if lat < lat_min {
            lat_min = lat;
            lat_min_lon = lon;
        }
        if lat > lat_max {
            lat_max = lat;
            lat_max_lon = lon;
        }
    };
    if let Some((ay, ap)) = find_covered_anchor(cal, input) {
        let anchor_ray = cal
            .virtual_camera()
            .yaw_pitch_to_direction(ay, ap)
            .cast::<f64>();
        let anchor_lon = anchor_ray.x.atan2(-anchor_ray.z);
        let anchor_lat = anchor_ray.y.clamp(-1.0, 1.0).asin();
        if input.covers_ray(ray_at(anchor_lon, anchor_lat)) {
            record_hit(anchor_lon, anchor_lat);
        }
        // Sweep across the full longitude/latitude axes through the anchor so narrow
        // off-grid strips that fall between coarse spherical grid lines are discovered.
        for ilon in 0..=180 {
            let lon = -pi + (ilon as f64) * lon_step;
            if input.covers_ray(ray_at(lon, anchor_lat)) {
                record_hit(lon, anchor_lat);
            }
        }
        for ilat in 0..=90 {
            let lat = -half_pi + (ilat as f64) * lat_step;
            if input.covers_ray(ray_at(anchor_lon, lat)) {
                record_hit(anchor_lon, lat);
            }
        }
    }
    // Sample each camera's UV interior directly so narrow or tilted footprints that fall
    // between coarse spherical grid lines contribute their true angular extent.
    for cam in 0..cal.lenses.len() {
        for iv in 0..=16 {
            let v = (iv as f64 / 16.0).clamp(1e-4, 1.0 - 1e-4);
            for iu in 0..=16 {
                let u = (iu as f64 / 16.0).clamp(1e-4, 1.0 - 1e-4);
                if let Some(ray) = input.uv_to_ray(cam, [u, v])
                    && input.covers_ray(ray)
                {
                    let lon = ray.x.atan2(-ray.z);
                    let lat = ray.y.clamp(-1.0, 1.0).asin();
                    record_hit(lon, lat);
                }
            }
        }
    }
    for ilon in 0..=180 {
        let lon = -pi + (ilon as f64) * lon_step;
        for ilat in 0..=90 {
            let lat = -half_pi + (ilat as f64) * lat_step;
            if input.covers_ray(ray_at(lon, lat)) {
                record_hit(lon, lat);
            }
        }
    }
    if !found || !lon_min.is_finite() || !lon_max.is_finite() || lon_min > lon_max {
        return Err(NativePanoramaError::NoValidRegion(
            "no spherical coverage for equirectangular export",
        ));
    }
    let expand_edge =
        |start: f64, step: f64, limit: f64, outward_low: bool, test: &dyn Fn(f64) -> bool| {
            let mut inside = start;
            let mut probe = if outward_low {
                (inside - step).max(limit)
            } else {
                (inside + step).min(limit)
            };
            while (probe - inside).abs() > 1e-12 && test(probe) {
                inside = probe;
                if (inside - limit).abs() <= 1e-12 {
                    return limit;
                }
                probe = if outward_low {
                    (inside - step).max(limit)
                } else {
                    (inside + step).min(limit)
                };
            }
            if (probe - inside).abs() <= 1e-12 {
                return inside;
            }
            let (mut lo, mut hi) = if outward_low {
                (probe, inside)
            } else {
                (inside, probe)
            };
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                if test(mid) == outward_low {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            if outward_low { hi } else { lo }
        };
    lon_min = expand_edge(lon_min, lon_step, -pi, true, &|x| {
        input.covers_ray(ray_at(x, lon_min_lat))
    });
    lon_max = expand_edge(lon_max, lon_step, pi, false, &|x| {
        input.covers_ray(ray_at(x, lon_max_lat))
    });
    lat_min = expand_edge(lat_min, lat_step, -half_pi, true, &|y| {
        input.covers_ray(ray_at(lat_min_lon, y))
    });
    lat_max = expand_edge(lat_max, lat_step, half_pi, false, &|y| {
        input.covers_ray(ray_at(lat_max_lon, y))
    });
    if lon_max <= lon_min + 1e-4 || lat_max <= lat_min + 1e-4 {
        return Err(NativePanoramaError::NoValidRegion(
            "no spherical coverage for equirectangular export",
        ));
    }

    let eq = Equirectangular {
        lon_min,
        lon_max,
        lat_min,
        lat_max,
    };
    let px_per_rad = match &cal.projection {
        Projection::CameraRig(_) => cal.lenses[0].fx,
        Projection::Equirectangular(e) => {
            f64::from(cal.lenses[0].width) / (e.lon_max - e.lon_min).max(1e-6)
        }
        Projection::Cylinder(c) => {
            f64::from(cal.lenses[0].width) / (c.lon_max - c.lon_min).max(1e-6)
        }
        Projection::Panini(p) => f64::from(cal.lenses[0].width) / (p.u_max - p.u_min).max(1e-6),
    }
    .max(64.0);
    let (width, height) = align_dims(
        (lon_max - lon_min) * px_per_rad,
        eq.natural_aspect(),
        max_width,
        8,
        8,
    )?;
    Ok(FittedMap {
        width,
        height,
        map: SphericalMap::Equirectangular(eq),
    })
}

// ---- Shared Geometry & Certification Helpers ----

/// Exact `O(COLS²)` largest-area inscribed axis-aligned rectangle inside a 2D covered domain.
fn inscribed_rect_2d(
    covered: &dyn Fn(f64, f64) -> bool,
    (u_lo_cap, u_hi_cap): (f64, f64),
    v_cap: f64,
    (u0, v0): (f64, f64),
) -> Option<(f64, f64, f64, f64)> {
    const COLS: usize = 160;
    let u_step = (u_hi_cap - u_lo_cap) / 240.0;
    let mut u_left = f64::INFINITY;
    let mut u_right = f64::NEG_INFINITY;
    let mut v_left = v0;
    let mut v_right = v0;
    let mut record_u = |u: f64, v: f64| {
        if u < u_left {
            u_left = u;
            v_left = v;
        }
        if u > u_right {
            u_right = u;
            v_right = v;
        }
    };
    let clamped_u0 = u0.clamp(u_lo_cap, u_hi_cap);
    if covered(clamped_u0, v0) {
        record_u(clamped_u0, v0);
    }
    for step in 0..=240 {
        let u = u_lo_cap + u_step * (step as f64);
        let hit_v = if covered(u, v0) {
            Some(v0)
        } else {
            (0..=48)
                .map(|iv| -v_cap + (2.0 * v_cap) * (iv as f64 / 48.0))
                .find(|&v| covered(u, v))
        };
        if let Some(v) = hit_v {
            record_u(u, v);
        }
    }
    if !u_left.is_finite() || !u_right.is_finite() {
        return None;
    }
    // Expand horizontal limits outward from the outermost covered hits until an
    // actual uncovered boundary or domain cap is bracketed, then bisect cleanly.
    {
        let mut inside = u_left;
        let mut probe = (inside - u_step).max(u_lo_cap);
        while (inside - probe).abs() > 1e-12 && covered(probe, v_left) {
            inside = probe;
            if (inside - u_lo_cap).abs() <= 1e-12 {
                break;
            }
            probe = (inside - u_step).max(u_lo_cap);
        }
        if (inside - probe).abs() <= 1e-12 {
            u_left = inside;
        } else {
            let (mut lo, mut hi) = (probe, inside);
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                if covered(mid, v_left) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            u_left = hi;
        }
    }
    {
        let mut inside = u_right;
        let mut probe = (inside + u_step).min(u_hi_cap);
        while (probe - inside).abs() > 1e-12 && covered(probe, v_right) {
            inside = probe;
            if (inside - u_hi_cap).abs() <= 1e-12 {
                break;
            }
            probe = (inside + u_step).min(u_hi_cap);
        }
        if (probe - inside).abs() <= 1e-12 {
            u_right = inside;
        } else {
            let (mut lo, mut hi) = (inside, probe);
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                if covered(mid, v_right) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            u_right = lo;
        }
    }
    if u_right <= u_left + 1e-4 {
        return None;
    }
    let mut col_u = Vec::with_capacity(COLS);
    let mut col_vlo = Vec::with_capacity(COLS);
    let mut col_vhi = Vec::with_capacity(COLS);
    for i in 0..COLS {
        let u = u_left + (u_right - u_left) * (i as f64 / (COLS - 1) as f64);
        let seed_v = if covered(u, v0) {
            Some(v0)
        } else {
            (1..=32)
                .flat_map(|iv| {
                    [-1.0, 1.0]
                        .into_iter()
                        .map(move |s| v0 + s * (iv as f64) * 0.06)
                })
                .find(|&v| covered(u, v))
                .or_else(|| {
                    (0..=48)
                        .map(|iv| -v_cap + (2.0 * v_cap) * (iv as f64 / 48.0))
                        .find(|&v| covered(u, v))
                })
        };
        let Some(sv) = seed_v else {
            col_u.push(u);
            col_vlo.push(1.0);
            col_vhi.push(-1.0);
            continue;
        };
        let (mut lo, mut hi) = (sv, v_cap);
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            if covered(u, mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let v_hi = lo;
        let (mut lo, mut hi) = (-v_cap, sv);
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            if covered(u, mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        col_u.push(u);
        col_vlo.push(hi);
        col_vhi.push(v_hi);
    }

    let mut best_area = 0.0;
    let mut best = None;
    for i in 0..COLS {
        if col_vhi[i] <= col_vlo[i] {
            continue;
        }
        let (mut max_vlo, mut min_vhi) = (col_vlo[i], col_vhi[i]);
        for j in (i + 1)..COLS {
            if col_vhi[j] <= col_vlo[j] {
                break;
            }
            max_vlo = max_vlo.max(col_vlo[j]);
            min_vhi = min_vhi.min(col_vhi[j]);
            if min_vhi <= max_vlo + 1e-4 {
                break;
            }
            let area = (col_u[j] - col_u[i]) * (min_vhi - max_vlo);
            if area > best_area {
                best_area = area;
                best = Some((col_u[i], col_u[j], max_vlo, min_vhi));
            }
        }
    }
    best
}

/// Certify a full-360° periodic cylindrical output while holding `[lon_min, lon_max]`
/// fixed and refining only the vertical limits `[v_min, v_max]`.
fn certify_periodic_cylinder_v(
    input: &PreparedInput,
    lon_min: f64,
    lon_max: f64,
    v_min: f64,
    v_max: f64,
) -> Option<SphericalMap> {
    let v_c = 0.5 * (v_min + v_max);
    let v_h = 0.5 * (v_max - v_min);
    let try_shrink = |sv: f64| -> Option<SphericalMap> {
        let map = SphericalMap::Cylinder(Cylinder {
            lon_min,
            lon_max,
            v_min: v_c - v_h * sv,
            v_max: v_c + v_h * sv,
        });
        certify_chart(input, map, 1.0, CERTIFY_RECT_BUDGET).then_some(map)
    };
    if let Some(exact) = try_shrink(1.0) {
        return Some(exact);
    }
    // Find the largest passing vertical scale by coarse shrink down to ~0.01 then bisection,
    // preserving full 360° periodicity even on ultra-thin cylindrical strips.
    let mut hi_fail = 1.0_f64;
    let mut sv = 0.999_f64;
    let mut best: Option<(f64, SphericalMap)> = None;
    for _ in 0..28 {
        if let Some(map) = try_shrink(sv) {
            best = Some((sv, map));
            break;
        }
        hi_fail = sv;
        sv *= 0.85;
    }
    let (mut lo_ok, mut best_map) = best?;
    for _ in 0..14 {
        let mid = 0.5 * (lo_ok + hi_fail);
        if let Some(map) = try_shrink(mid) {
            lo_ok = mid;
            best_map = map;
        } else {
            hi_fail = mid;
        }
    }
    Some(best_map)
}

fn certify_inscribed_bounds(
    input: &PreparedInput,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
    build: impl Fn(f64, f64, f64, f64) -> SphericalMap,
) -> Option<SphericalMap> {
    let (u_c, v_c) = (0.5 * (u_min + u_max), 0.5 * (v_min + v_max));
    let (u_h, v_h) = (0.5 * (u_max - u_min), 0.5 * (v_max - v_min));
    let try_scales = |su: f64, sv: f64| -> Option<SphericalMap> {
        let map = build(
            u_c - u_h * su,
            u_c + u_h * su,
            v_c - v_h * sv,
            v_c + v_h * sv,
        );
        certify_chart(input, map, 1.0, CERTIFY_RECT_BUDGET).then_some(map)
    };
    if let Some(exact) = try_scales(1.0, 1.0) {
        return Some(exact);
    }
    let mut best: Option<(f64, SphericalMap)> = None;
    let mut shrink = 0.985_f64;
    for _ in 0..23 {
        if let Some(map) = try_scales(shrink, shrink) {
            best = Some((shrink * shrink, map));
            break;
        }
        shrink *= 0.985;
    }
    // On extreme-aspect strips, shrinking both axes equally discards the long axis to gain
    // tiny clearance on the thin axis. Try shrinking only the thin axis and keep the larger area.
    if best.as_ref().is_none_or(|(area, _)| *area < 0.90) && (u_h > 4.0 * v_h || v_h > 4.0 * u_h) {
        let thin_v = u_h > 4.0 * v_h;
        let try_thin = |s: f64| {
            if thin_v {
                try_scales(0.998, s)
            } else {
                try_scales(s, 0.998)
            }
        };
        let mut hi_fail = 1.0_f64;
        let mut s = 0.999_f64;
        let mut thin_ok: Option<(f64, SphericalMap)> = None;
        for _ in 0..28 {
            if let Some(map) = try_thin(s) {
                thin_ok = Some((s, map));
                break;
            }
            hi_fail = s;
            s *= 0.85;
        }
        if let Some((mut lo_ok, mut best_thin)) = thin_ok {
            for _ in 0..12 {
                let mid = 0.5 * (lo_ok + hi_fail);
                if let Some(map) = try_thin(mid) {
                    lo_ok = mid;
                    best_thin = map;
                } else {
                    hi_fail = mid;
                }
            }
            let thin_area = 0.998 * lo_ok;
            if best.as_ref().is_none_or(|(area, _)| thin_area > *area) {
                best = Some((thin_area, best_thin));
            }
        }
    }
    best.map(|(_, map)| map)
}

#[inline]
fn input_wraps_360(cal: &Calibration) -> bool {
    cal.projection
        .mono_map()
        .and_then(|m| m.prepare(1.0))
        .is_some_and(|p| p.wraps_360())
}

#[inline]
fn unwrap_du(du: f64, wraps_360: bool) -> f64 {
    if wraps_360 && du.abs() > 0.5 {
        du - du.round()
    } else {
        du
    }
}

fn center_px_per_unit(cal: &Calibration, probe_map: SphericalMap) -> Option<f64> {
    let unit_vp = ViewportSize {
        width: 100,
        height: 100,
    };
    let maps = cal.chart_surface_maps(&unit_vp, probe_map);
    let wraps_360 = input_wraps_360(cal);
    let span = match probe_map {
        SphericalMap::Panini(p) => p.u_max - p.u_min,
        SphericalMap::Cylinder(c) => c.lon_max - c.lon_min,
        SphericalMap::Equirectangular(e) => e.lon_max - e.lon_min,
        SphericalMap::Perspective(_) => 2.0,
    };
    let eps = 2.0 * JACOBIAN_EPS / span.max(1e-6);
    for ((map, _), lens) in maps.iter().zip(&cal.lenses) {
        let (Some(a), Some(b)) = (map.sample_uv([-eps, 0.0]), map.sample_uv([eps, 0.0])) else {
            continue;
        };
        let du_px = unwrap_du(b.u - a.u, wraps_360) * f64::from(lens.width);
        let dv_px = (b.v - a.v) * f64::from(lens.height);
        let density = du_px.hypot(dv_px) / (2.0 * JACOBIAN_EPS);
        if density.is_finite() && density > 1.0 {
            return Some(density);
        }
    }
    None
}

fn align_dims(
    native_w: f64,
    aspect: f64,
    max_width: Option<u32>,
    align_w: u32,
    align_h: u32,
) -> Result<(u32, u32), NativePanoramaError> {
    let target_w = match max_width {
        Some(limit) if native_w > f64::from(limit) => f64::from(limit),
        _ => native_w,
    };
    let mask_w = !(align_w - 1);
    let mut width = (target_w.floor().clamp(0.0, f64::from(u32::MAX)) as u32) & mask_w;
    if let Some(limit) = max_width {
        width = width.min(limit & mask_w);
    }
    if width < align_w {
        if align_w >= 8 {
            width = align_w;
        } else {
            return Err(NativePanoramaError::NoValidRegion(
                "resolved width is smaller than minimum encoder width",
            ));
        }
    }
    let raw_h = (f64::from(width) / aspect).max(f64::from(align_h));
    let height = ((raw_h / f64::from(align_h))
        .round()
        .clamp(1.0, f64::from(u32::MAX / align_h)) as u32)
        .saturating_mul(align_h)
        .max(align_h);
    Ok((width, height))
}

fn find_covered_anchor(cal: &Calibration, input: &PreparedInput) -> Option<(f32, f32)> {
    let vc = cal.virtual_camera();
    let test = |yaw: f32, pitch: f32| {
        yaw.is_finite()
            && pitch.is_finite()
            && input.covers_ray(vc.yaw_pitch_to_direction(yaw, pitch).cast::<f64>())
    };
    if test(0.0, 0.0) {
        return Some((0.0, 0.0));
    }
    if let Some(ray_w) = input.uv_to_ray(0, [0.5, 0.5]) {
        let yp = vc.direction_to_yaw_pitch(&ray_w.cast::<f32>());
        if test(yp.yaw, yp.pitch) {
            return Some((yp.yaw, yp.pitch));
        }
    }
    if let Projection::CameraRig(rig) = &cal.projection {
        let r_r2w = crate::projection::camera_rig::framing_world_to_rig(&cal.framing).transpose();
        for cam in &rig.cameras {
            let axis = r_r2w * cam.optical_axis_rig();
            let yaw = (-axis.x).atan2(-axis.z) as f32;
            let pitch = axis.y.clamp(-1.0, 1.0).asin() as f32;
            if test(yaw, pitch) {
                return Some((yaw, pitch));
            }
        }
    }
    for iy in -5..=5 {
        let pitch = (iy as f32 * 0.28).clamp(-1.45, 1.45);
        for ix in -12..=12 {
            let yaw = ix as f32 * (std::f32::consts::PI / 12.0);
            if test(yaw, pitch) {
                return Some((yaw, pitch));
            }
        }
    }
    None
}

fn tangent_maps(cal: &Calibration, yaw: f32, pitch: f32) -> Vec<(Box<dyn SurfaceMap>, BlendRule)> {
    cal.surface_maps(
        &ViewportSize {
            width: 1,
            height: 1,
        },
        RenderPose {
            yaw,
            pitch,
            fov_degrees: 90.0,
        },
    )
}

#[inline]
fn is_covered(maps: &[(Box<dyn SurfaceMap>, BlendRule)], ux: f64, uy: f64) -> bool {
    maps.iter().any(|(m, _)| m.sample_uv([ux, uy]).is_some())
}

fn finite_diff_axis(
    map: &dyn SurfaceMap,
    size: (u32, u32),
    p: [f64; 2],
    axis: usize,
    wraps_360: bool,
) -> Option<(f64, f64)> {
    let (mut plus, mut minus) = (p, p);
    plus[axis] += JACOBIAN_EPS;
    minus[axis] -= JACOBIAN_EPS;
    let (w, h) = (f64::from(size.0), f64::from(size.1));
    match (map.sample_uv(minus), map.sample_uv(plus)) {
        (Some(a), Some(b)) => Some((
            unwrap_du(b.u - a.u, wraps_360) * w / (2.0 * JACOBIAN_EPS),
            (b.v - a.v) * h / (2.0 * JACOBIAN_EPS),
        )),
        (None, Some(b)) => {
            let c = map.sample_uv(p)?;
            Some((
                unwrap_du(b.u - c.u, wraps_360) * w / JACOBIAN_EPS,
                (b.v - c.v) * h / JACOBIAN_EPS,
            ))
        }
        (Some(a), None) => {
            let c = map.sample_uv(p)?;
            Some((
                unwrap_du(c.u - a.u, wraps_360) * w / JACOBIAN_EPS,
                (c.v - a.v) * h / JACOBIAN_EPS,
            ))
        }
        (None, None) => None,
    }
}

fn tangent_center_scale(
    maps: &[(Box<dyn SurfaceMap>, BlendRule)],
    cam_sizes: &[(u32, u32)],
    wraps_360: bool,
) -> Option<(f64, f64)> {
    let (mut f_acc, mut sx_acc, mut has_base) = (0.0, 0.0, false);
    for (index, (map, blend)) in maps.iter().enumerate() {
        let Some(c) = map.sample_uv([0.0, 0.0]) else {
            continue;
        };
        let &size = cam_sizes.get(index)?;
        let (du_dx, dv_dx) = finite_diff_axis(map.as_ref(), size, [0.0, 0.0], 0, wraps_360)?;
        let (du_dy, dv_dy) = finite_diff_axis(map.as_ref(), size, [0.0, 0.0], 1, wraps_360)?;
        let f_geo = (du_dx * dv_dy - dv_dx * du_dy).abs().sqrt();
        let sx = du_dx.hypot(dv_dx);
        if !f_geo.is_finite() || f_geo <= 0.0 || !sx.is_finite() || sx <= 0.0 {
            continue;
        }
        let alpha = blend.composite_alpha(c.edge, has_base);
        if alpha <= 0.0 {
            continue;
        }
        if !has_base {
            f_acc = f_geo;
            sx_acc = sx;
            has_base = true;
        } else {
            f_acc = f_acc * (1.0 - alpha) + f_geo * alpha;
            sx_acc = sx_acc * (1.0 - alpha) + sx * alpha;
        }
    }
    (has_base && f_acc.is_finite() && f_acc > 0.0 && sx_acc.is_finite() && sx_acc > 0.0)
        .then_some((f_acc, sx_acc))
}

fn horizontal_rate_at(
    maps: &[(Box<dyn SurfaceMap>, BlendRule)],
    cam_sizes: &[(u32, u32)],
    ux: f64,
    wraps_360: bool,
) -> Option<f64> {
    let (mut best_sx, mut has_base, mut best_weight) = (None, false, 0.0);
    for (index, (map, blend)) in maps.iter().enumerate() {
        let Some(c) = map.sample_uv([ux, 0.0]) else {
            continue;
        };
        let &size = cam_sizes.get(index)?;
        let Some((du_dx, dv_dx)) = finite_diff_axis(map.as_ref(), size, [ux, 0.0], 0, wraps_360)
        else {
            continue;
        };
        let sx = du_dx.hypot(dv_dx);
        if !sx.is_finite() || sx <= 0.0 {
            continue;
        }
        let alpha = blend.composite_alpha(c.edge, has_base);
        if alpha <= 0.0 {
            continue;
        }
        best_weight *= 1.0 - alpha;
        if !has_base || alpha >= best_weight {
            best_weight = alpha;
            best_sx = Some(sx);
        }
        has_base = true;
    }
    best_sx
}

fn bisect_horizontal_limit(
    maps: &[(Box<dyn SurfaceMap>, BlendRule)],
    cam_sizes: &[(u32, u32)],
    sign: f64,
    ux_cap: f64,
    min_sx: f64,
    wraps_360: bool,
) -> f64 {
    let ok = |d: f64| {
        let ux = sign * d;
        is_covered(maps, ux, 0.0)
            && horizontal_rate_at(maps, cam_sizes, ux, wraps_360).is_some_and(|sx| sx >= min_sx)
    };
    if ok(ux_cap) {
        return ux_cap;
    }
    let (mut lo, mut hi) = (0.0, ux_cap);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if ok(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn vertical_span_at(maps: &[(Box<dyn SurfaceMap>, BlendRule)], ux: f64) -> Option<(f64, f64)> {
    if !is_covered(maps, ux, 0.0) {
        return None;
    }
    let bisect_y = |sign: f64| {
        let (mut lo, mut hi) = (0.0, MAX_VERTICAL_TANGENT);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if is_covered(maps, ux, sign * mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    Some((-bisect_y(-1.0), bisect_y(1.0)))
}

fn vertical_bounds_across(
    maps: &[(Box<dyn SurfaceMap>, BlendRule)],
    ux_left: f64,
    ux_right: f64,
) -> Option<(f64, f64)> {
    let (mut uy_lo, mut uy_hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for i in 0..=64 {
        let ux = ux_left + (ux_right - ux_left) * (i as f64 / 64.0);
        let (lo, hi) = vertical_span_at(maps, ux)?;
        uy_lo = uy_lo.max(lo);
        uy_hi = uy_hi.min(hi);
    }
    let (lo0, hi0) = vertical_span_at(maps, 0.0)?;
    Some((uy_lo.max(lo0), uy_hi.min(hi0)))
}

fn certify_or_shrink_fov(
    input: &PreparedInput,
    aspect: f64,
    requested: RenderPose,
) -> Option<RenderPose> {
    if !aspect.is_finite()
        || aspect <= 0.0
        || !requested.yaw.is_finite()
        || !requested.pitch.is_finite()
        || !(1.0..=179.0).contains(&requested.fov_degrees)
    {
        return None;
    }
    let check = |fov: f32| {
        certify_chart(
            input,
            SphericalMap::Perspective(RenderPose {
                fov_degrees: fov,
                ..requested
            }),
            aspect,
            CERTIFY_RECT_BUDGET,
        )
    };
    if check(requested.fov_degrees) {
        return Some(requested);
    }
    if !check(1.0) {
        return None;
    }
    let (mut lo, mut hi) = (1.0_f32, requested.fov_degrees);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if check(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(RenderPose {
        fov_degrees: lo,
        ..requested
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Framing, Lens};
    use crate::projection::{CameraRig, Cylinder, Equirectangular};
    use crate::render::planes::Nv12Planes;
    use crate::stitch::CpuExecutor;

    fn stereo_4k() -> Calibration {
        let lens = || {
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
            vec![lens(), lens()],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        )
    }

    #[test]
    fn fit_map_perspective_panini_cylinder_and_equirectangular_certify_zero_border() {
        let cal = stereo_4k();
        let persp = cal.fit_map(FitMapRequest::Perspective, None).unwrap();
        assert_eq!(persp.width % 4, 0);
        assert_eq!(persp.height % 2, 0);
        assert!(persp.width > 3840 && persp.width < 8192);
        let input = PreparedInput::new(&cal);
        let pose = persp.perspective_pose().unwrap();
        assert!(certify_chart(
            &input,
            SphericalMap::Perspective(pose),
            f64::from(persp.width) / f64::from(persp.height),
            CERTIFY_RECT_BUDGET,
        ));

        let capped = cal.fit_map(FitMapRequest::Perspective, Some(4095)).unwrap();
        assert!(capped.width <= 4092 && capped.width.is_multiple_of(4));
        assert!(matches!(
            cal.fit_map(FitMapRequest::Perspective, Some(3)),
            Err(NativePanoramaError::InvalidMaxWidth(3))
        ));

        let panini = cal
            .fit_map(
                FitMapRequest::Panini {
                    d: 1.0,
                    axis_pitch: 0.0,
                },
                Some(1280),
            )
            .unwrap();
        assert!(
            panini.width <= 1280
                && panini.width.is_multiple_of(8)
                && panini.height.is_multiple_of(8)
        );
        assert!(certify_chart(&input, panini.map, 1.0, CERTIFY_RECT_BUDGET));

        let cyl = cal.fit_map(FitMapRequest::Cylinder, Some(1280)).unwrap();
        assert!(cyl.width <= 1280 && cyl.width.is_multiple_of(8) && cyl.height.is_multiple_of(8));
        assert!(certify_chart(&input, cyl.map, 1.0, CERTIFY_RECT_BUDGET));

        let eq = cal
            .fit_map(FitMapRequest::Equirectangular, Some(1024))
            .unwrap();
        assert!(eq.width <= 1024 && eq.width.is_multiple_of(8) && eq.height.is_multiple_of(8));
    }

    #[test]
    fn cpu_rendered_fitted_perspective_has_zero_black_pixels() {
        let cal = stereo_4k();
        let fit = cal.fit_map(FitMapRequest::Perspective, Some(640)).unwrap();
        let pose = fit.perspective_pose().unwrap();
        let exec = CpuExecutor::new(cal, fit.viewport_size(), vec![(64, 36); 2], false).unwrap();
        let y = vec![200u8; 64 * 36];
        let uv = vec![128u8; 64 * 18];
        let p = Nv12Planes::packed(64, &y, &uv);
        let rgba = exec.stitch_nv12(&[p, p], pose).unwrap();
        assert!(
            rgba.chunks_exact(4)
                .all(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
        );
    }

    #[test]
    fn fit_equirectangular_respects_pole_bounds_and_max_width() {
        let hemi = Calibration::new(
            vec![Lens::flat(1920, 1920)],
            Equirectangular {
                lon_min: -std::f64::consts::FRAC_PI_2,
                lon_max: std::f64::consts::FRAC_PI_2,
                lat_min: -std::f64::consts::FRAC_PI_2,
                lat_max: std::f64::consts::FRAC_PI_2,
            },
            Framing::default(),
        );
        assert!(
            hemi.fit_map(FitMapRequest::Equirectangular, Some(4))
                .is_err()
        );
        let fit = hemi
            .fit_map(FitMapRequest::Equirectangular, Some(1024))
            .unwrap();
        let SphericalMap::Equirectangular(eq) = fit.map else {
            panic!("expected Equirectangular");
        };
        assert!((eq.lon_max - eq.lon_min - std::f64::consts::PI).abs() < 0.05);
        assert!(fit.width <= 1024 && fit.width.is_multiple_of(8));

        let wide = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        let wp = wide.fit_map(FitMapRequest::Perspective, None).unwrap();
        assert!(wp.width >= 4 && wp.height >= 2);

        // Regression: full-360° mono rotated by yaw = π puts the u=0/1 seam directly on -Z;
        // finite-difference probes must unwrap across the seam instead of exploding width or failing.
        let seam_360 = Calibration::new(
            vec![Lens::flat(3840, 1920)],
            Equirectangular::full_360(),
            Framing {
                yaw: std::f64::consts::PI,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let p360 = seam_360.fit_map(FitMapRequest::Perspective, None).unwrap();
        assert!(p360.width > 500 && p360.width < 10_000, "p360={p360:?}");
        let c360 = seam_360.fit_map(FitMapRequest::Cylinder, None).unwrap();
        assert!(c360.width > 1000 && c360.width < 10_000, "c360={c360:?}");

        // Regression: narrow vertical strip falling between coarse scan lines must still be discovered.
        let narrow_strip = Calibration::new(
            vec![Lens::flat(2000, 300)],
            Cylinder {
                lon_min: -1.0,
                lon_max: 1.0,
                v_min: 0.05,
                v_max: 0.20,
            },
            Framing::default(),
        );
        let ns = narrow_strip
            .fit_map(FitMapRequest::Cylinder, Some(1024))
            .unwrap();
        assert!(ns.width >= 8 && ns.height >= 8);
    }

    #[test]
    fn narrow_valid_regions_refine_for_equirectangular_and_cylinder() {
        // 160° × 1.6° cylinder must succeed equirectangular native fit instead of
        // being discarded when only one coarse latitude scan line hits.
        let thin_horiz = Calibration::new(
            vec![Lens::flat(3200, 128)],
            Cylinder::symmetric_deg(160.0, 1.6),
            Framing::default(),
        );
        let eq_fit = thin_horiz
            .fit_map(FitMapRequest::Equirectangular, Some(2048))
            .expect("160°×1.6° cylinder must fit equirectangular natively");
        let SphericalMap::Equirectangular(eq) = eq_fit.map else {
            panic!("expected Equirectangular");
        };
        assert!((eq.lon_max - eq.lon_min - 160.0_f64.to_radians()).abs() < 0.02);
        assert!((eq.lat_max - eq.lat_min - 1.6_f64.to_radians()).abs() < 0.005);

        // 1.4° × 20° cylinder must succeed cylindrical native fit instead of being
        // rejected when only a single coarse longitude column hits.
        let thin_vert = Calibration::new(
            vec![Lens::flat(128, 1200)],
            Cylinder::symmetric_deg(1.4, 20.0),
            Framing::default(),
        );
        let cyl_fit = thin_vert
            .fit_map(FitMapRequest::Cylinder, Some(1024))
            .expect("1.4°×20° cylinder must fit cylinder natively");
        let SphericalMap::Cylinder(cyl) = cyl_fit.map else {
            panic!("expected Cylinder");
        };
        assert!(
            cyl.lon_max - cyl.lon_min > 1.0_f64.to_radians(),
            "fitted horizontal span too narrow: {:.3}°",
            (cyl.lon_max - cyl.lon_min).to_degrees()
        );
        assert!(
            cyl.v_max - cyl.v_min > 0.25,
            "fitted vertical span too narrow: {:.3}",
            cyl.v_max - cyl.v_min
        );
    }

    #[test]
    fn aligned_360_cylinder_native_fit_preserves_full_360_coverage() {
        let cal = Calibration::new(
            vec![Lens::flat(3840, 960)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let fit = cal
            .fit_map(FitMapRequest::Cylinder, Some(2048))
            .expect("aligned 360°×90° cylinder must fit natively");
        let SphericalMap::Cylinder(cyl) = fit.map else {
            panic!("expected Cylinder");
        };
        let lon_span_deg = (cyl.lon_max - cyl.lon_min).to_degrees();
        assert!(
            (lon_span_deg - 360.0).abs() < 1e-4,
            "360° cylinder lost periodic wrap coverage: got {lon_span_deg:.4}°"
        );
        assert!(
            cyl.wraps_360(),
            "fitted 360° cylinder must preserve wraps_360()"
        );
        let v_span_deg = (cyl.v_max.atan() - cyl.v_min.atan()).to_degrees();
        assert!(
            v_span_deg > 88.0,
            "vertical extent over-shrunk: got {v_span_deg:.3}°"
        );
        // Verify zero-border certification holds on the returned map.
        let input = PreparedInput::new(&cal);
        assert!(certify_chart(&input, fit.map, 1.0, CERTIFY_RECT_BUDGET));
    }

    #[test]
    fn off_grid_narrow_latitude_cylinder_preserves_full_longitude_extent() {
        // lon ±80°, lat 0.2°..1.8° falls strictly between the 2° coarse latitude scanlines (0° and 2°).
        let cal = Calibration::new(
            vec![Lens::flat(3200, 128)],
            Cylinder {
                lon_min: -80.0_f64.to_radians(),
                lon_max: 80.0_f64.to_radians(),
                v_min: 0.2_f64.to_radians().tan(),
                v_max: 1.8_f64.to_radians().tan(),
            },
            Framing::default(),
        );

        let eq_fit = cal
            .fit_map(FitMapRequest::Equirectangular, Some(2048))
            .expect("off-grid narrow cylinder must fit equirectangular");
        let SphericalMap::Equirectangular(eq) = eq_fit.map else {
            panic!("expected Equirectangular");
        };
        let eq_lon_span = (eq.lon_max - eq.lon_min).to_degrees();
        assert!(
            (eq_lon_span - 160.0).abs() < 0.5,
            "off-grid narrow cylinder longitude truncated: got {eq_lon_span:.2}° (expected ~160°)"
        );
        assert!(
            (eq.lat_min.to_degrees() - 0.2).abs() < 0.05
                && (eq.lat_max.to_degrees() - 1.8).abs() < 0.05,
            "off-grid narrow cylinder latitude wrong: [{:.3}°, {:.3}°]",
            eq.lat_min.to_degrees(),
            eq.lat_max.to_degrees()
        );

        let cyl_fit = cal
            .fit_map(FitMapRequest::Cylinder, Some(2048))
            .expect("off-grid narrow cylinder must fit cylinder");
        let SphericalMap::Cylinder(cyl) = cyl_fit.map else {
            panic!("expected Cylinder");
        };
        let cyl_lon_span = (cyl.lon_max - cyl.lon_min).to_degrees();
        assert!(
            cyl_lon_span > 155.0,
            "off-grid cylinder fit truncated longitude: got {cyl_lon_span:.2}°"
        );
    }

    #[test]
    fn near_360_seam_gap_wide_panini_identity_and_thin_360_cylinder_regressions() {
        // 1. Near-360° cylinder with a sub-picoradian seam gap (lon ±3.141592653589) rotated
        //    0.5° in yaw must not be treated as periodic; fitted output must have zero black pixels.
        let near_pi = std::f64::consts::PI - 7.9e-13;
        let near_360 = Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder {
                lon_min: -near_pi,
                lon_max: near_pi,
                v_min: -1.0,
                v_max: 1.0,
            },
            Framing {
                yaw: 0.5_f64.to_radians(),
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let fit_near = near_360
            .fit_map(FitMapRequest::Cylinder, Some(1080))
            .expect("near-360 cylinder must fit");
        let maps = near_360.chart_surface_maps(&fit_near.viewport_size(), fit_near.map);
        let size = fit_near.viewport_size();
        assert_eq!(
            super::super::exhaustive(&maps, &size),
            0,
            "near-360° cylinder with sub-picoradian seam gap leaked black pixels"
        );

        // 2. Wide high-latitude Panini (d=0, 150°×140°) identity fit must not starve horizontal
        //    subdivision when latitude variation is induced by `cos(lon)`.
        let wide_panini = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Panini::symmetric(0.0, 150.0, 140.0).unwrap(),
            Framing::default(),
        );
        let pfit = wide_panini
            .fit_map(
                FitMapRequest::Panini {
                    d: 0.0,
                    axis_pitch: 0.0,
                },
                Some(1280),
            )
            .expect("wide Panini d=0 150°×140° identity fit must succeed");
        assert!(pfit.width >= 1000 && pfit.height >= 700, "pfit={pfit:?}");

        // 3. Ultra-thin aligned 360°×0.065° and 360°×0.025° cylinders must preserve full 360°
        //    periodicity and >95% vertical extent, and non-periodic 359°×0.065° must keep >355°
        //    longitude and >95% vertical extent (zero black pixels).
        for height_deg in [0.065_f64, 0.025] {
            let thin_360 = Calibration::new(
                vec![Lens::flat(3840, 64)],
                Cylinder::symmetric_deg(360.0, height_deg),
                Framing::default(),
            );
            let tfit = thin_360
                .fit_map(FitMapRequest::Cylinder, Some(1024))
                .unwrap_or_else(|e| panic!("thin 360°×{height_deg}° cylinder must fit: {e}"));
            let SphericalMap::Cylinder(tcyl) = tfit.map else {
                panic!("expected Cylinder");
            };
            assert!(
                tcyl.wraps_360(),
                "thin 360°×{height_deg}° cylinder lost periodicity: lon span = {:.3}°",
                (tcyl.lon_max - tcyl.lon_min).to_degrees()
            );
            let h_out = (tcyl.v_max.atan() - tcyl.v_min.atan()).to_degrees();
            assert!(
                h_out > 0.95 * height_deg,
                "thin 360°×{height_deg}° lost vertical extent: got {h_out:.6}°"
            );
            let tmaps = thin_360.chart_surface_maps(&tfit.viewport_size(), tfit.map);
            assert_eq!(super::super::exhaustive(&tmaps, &tfit.viewport_size()), 0);
        }

        let thin_359 = Calibration::new(
            vec![Lens::flat(3840, 64)],
            Cylinder::symmetric_deg(359.0, 0.065),
            Framing::default(),
        );
        let p359 = thin_359
            .fit_map(FitMapRequest::Cylinder, Some(1024))
            .expect("thin 359°×0.065° cylinder must fit");
        let SphericalMap::Cylinder(cyl359) = p359.map else {
            panic!("expected Cylinder");
        };
        let lon359 = (cyl359.lon_max - cyl359.lon_min).to_degrees();
        let h359 = (cyl359.v_max.atan() - cyl359.v_min.atan()).to_degrees();
        assert!(
            lon359 > 353.0 && h359 > 0.95 * 0.065,
            "thin 359°×0.065° over-cropped: got {lon359:.3}° × {h359:.6}°"
        );
        let maps359 = thin_359.chart_surface_maps(&p359.viewport_size(), p359.map);
        assert_eq!(super::super::exhaustive(&maps359, &p359.viewport_size()), 0);
    }
}
