//! Continuous source support, chart-ball certification, and constrained presentation motion.

pub(crate) mod controller;
pub(crate) mod cube;
pub(crate) mod native;
#[cfg(test)]
mod rendering;

#[cfg(test)]
use super::CameraRig;
use super::{
    BallClass, PreparedInput, SphericalMap,
    spherical_map::{PreparedMap, panini_unproject, rotate_x},
};
#[cfg(test)]
use crate::calibration::{Calibration, Framing, Lens};
#[cfg(test)]
use crate::geometry::RenderPose;
#[cfg(test)]
use crate::render::viewport::ViewportSize;
#[cfg(test)]
use crate::stitch::{BlendRule, SurfaceMap};
use nalgebra::Vector3;
use std::f64::consts::PI;

/// Maximum horizontal half-tangent (`tan(179.5° / 2)`), rejecting singular near-180° viewports.
const MAX_HORIZONTAL_HALF_TAN: f64 = 229.181_66;

/// Provably conservative geodesic bounding ball `(center, rho, split_x)` on `S²` for a
/// normalized NDC sub-rectangle `[lo, hi] ⊆ [-1, 1]²` of `map`.
///
/// Returns `None` if any point in `[lo, hi]` lies outside `map`'s valid domain.
fn chart_ndc_ball(
    map: SphericalMap,
    aspect: f64,
    lo: [f64; 2],
    hi: [f64; 2],
) -> Option<(Vector3<f64>, f64, bool)> {
    let haversine_ball = |lon_lo: f64, lon_hi: f64, lat_lo: f64, lat_hi: f64| {
        let lon_m = 0.5 * (lon_lo + lon_hi);
        let d_lon = (0.5 * (lon_hi - lon_lo)).max(0.0);
        let lat_m = 0.5 * (lat_lo + lat_hi);
        let d_lat = (0.5 * (lat_hi - lat_lo)).max(0.0);
        let (slon, clon) = lon_m.sin_cos();
        let (slat, clat) = lat_m.sin_cos();
        let center = Vector3::new(clat * slon, slat, -clat * clon);
        let cos_lat_max = if lat_lo <= 0.0 && lat_hi >= 0.0 {
            1.0
        } else {
            lat_lo.cos().max(lat_hi.cos())
        };
        let s_lat = (0.5 * d_lat).min(std::f64::consts::FRAC_PI_2).sin();
        let s_lon = (0.5 * d_lon).min(std::f64::consts::FRAC_PI_2).sin();
        let h = (s_lat * s_lat + cos_lat_max * clat.max(0.0) * s_lon * s_lon)
            .sqrt()
            .min(1.0);
        let rho = (2.0 * h.asin() + 1e-7).min(PI);
        let split_x = d_lon * clat.max(0.05) >= d_lat;
        (center, rho, split_x)
    };

    match map {
        SphericalMap::Perspective(pose) => {
            if !aspect.is_finite()
                || aspect <= 0.0
                || !pose.yaw.is_finite()
                || !pose.pitch.is_finite()
                || !(1.0..=179.0).contains(&pose.fov_degrees)
            {
                return None;
            }
            let tan_v = (f64::from(pose.fov_degrees) * 0.5).to_radians().tan();
            let tan_h = tan_v * aspect;
            if !tan_h.is_finite() || tan_h > MAX_HORIZONTAL_HALF_TAN {
                return None;
            }
            let (right, up, forward) =
                SphericalMap::perspective_basis(f64::from(pose.yaw), f64::from(pose.pitch));
            let ray = |nx: f64, ny: f64| {
                (forward + right * (nx * tan_h) + up * (ny * tan_v)).try_normalize(1e-12)
            };
            let mx = 0.5 * (lo[0] + hi[0]);
            let my = 0.5 * (lo[1] + hi[1]);
            let center = ray(mx, my)?;
            let corners = [
                ray(lo[0], lo[1])?,
                ray(hi[0], lo[1])?,
                ray(hi[0], hi[1])?,
                ray(lo[0], hi[1])?,
            ];
            let min_dot = corners.iter().fold(1.0_f64, |m, r| m.min(r.dot(&center)));
            // A gnomonic rectangle is strictly contained in the geodesic ball of radius
            // `acos(min_dot)` around `center` whenever all 4 corners lie in its open hemisphere.
            let rho = if min_dot <= 1e-6 {
                PI
            } else {
                (min_dot.clamp(-1.0, 1.0).acos() + 1e-7).min(PI)
            };
            let split_x = (hi[0] - lo[0]) * tan_h >= (hi[1] - lo[1]) * tan_v;
            Some((center, rho, split_x))
        }
        SphericalMap::Cylinder(c) => {
            let lon_lo = 0.5 * ((1.0 - lo[0]) * c.lon_min + (1.0 + lo[0]) * c.lon_max);
            let lon_hi = 0.5 * ((1.0 - hi[0]) * c.lon_min + (1.0 + hi[0]) * c.lon_max);
            let v_lo = 0.5 * ((1.0 - lo[1]) * c.v_min + (1.0 + lo[1]) * c.v_max);
            let v_hi = 0.5 * ((1.0 - hi[1]) * c.v_min + (1.0 + hi[1]) * c.v_max);
            Some(haversine_ball(lon_lo, lon_hi, v_lo.atan(), v_hi.atan()))
        }
        SphericalMap::Equirectangular(e) => {
            let lon_lo = 0.5 * ((1.0 - lo[0]) * e.lon_min + (1.0 + lo[0]) * e.lon_max);
            let lon_hi = 0.5 * ((1.0 - hi[0]) * e.lon_min + (1.0 + hi[0]) * e.lon_max);
            let lat_lo = 0.5 * ((1.0 - lo[1]) * e.lat_min + (1.0 + lo[1]) * e.lat_max);
            let lat_hi = 0.5 * ((1.0 - hi[1]) * e.lat_min + (1.0 + hi[1]) * e.lat_max);
            Some(haversine_ball(lon_lo, lon_hi, lat_lo, lat_hi))
        }
        SphericalMap::Panini(p) => {
            let u_lo = 0.5 * ((1.0 - lo[0]) * p.u_min + (1.0 + lo[0]) * p.u_max);
            let u_hi = 0.5 * ((1.0 - hi[0]) * p.u_min + (1.0 + hi[0]) * p.u_max);
            let v_lo = 0.5 * ((1.0 - lo[1]) * p.v_min + (1.0 + lo[1]) * p.v_max);
            let v_hi = 0.5 * ((1.0 - hi[1]) * p.v_min + (1.0 + hi[1]) * p.v_max);
            let r_lo = panini_unproject(u_lo, 0.0, p.d)?;
            let r_hi = panini_unproject(u_hi, 0.0, p.d)?;
            let eps = 1e-11;
            let lon_lo = (r_lo.x.atan2(-r_lo.z) - eps).max(-PI);
            let lon_hi = (r_hi.x.atan2(-r_hi.z) + eps).min(PI);
            let cos_min = lon_lo.cos().min(lon_hi.cos());
            let cos_max = if lon_lo <= 0.0 && lon_hi >= 0.0 {
                1.0
            } else {
                lon_lo.cos().max(lon_hi.cos())
            };
            let inv_dp1 = 1.0 / (p.d + 1.0);
            let s_lo = ((p.d + cos_min) * inv_dp1).max(0.0);
            let s_hi = (p.d + cos_max) * inv_dp1;
            let tan_lo = (v_lo * s_lo).min(v_lo * s_hi);
            let tan_hi = (v_hi * s_lo).max(v_hi * s_hi);
            let lat_lo = tan_lo.atan();
            let lat_hi = tan_hi.atan();
            let (c_unrot, rho, _) = haversine_ball(lon_lo, lon_hi, lat_lo, lat_hi);
            // Attribute `s(lon)`-induced latitude spread to the horizontal `u` axis so repeated
            // vertical splits can never starve `u` on wide high-latitude Panini charts.
            let s_mid = 0.5 * (s_lo + s_hi);
            let d_lat_v = ((v_hi * s_mid).atan() - (v_lo * s_mid).atan()).max(0.0);
            let d_lat_u = ((lat_hi - lat_lo) - d_lat_v).max(0.0);
            let clat = (0.5 * (lat_lo + lat_hi)).cos().max(0.05);
            let split_x = (lon_hi - lon_lo) * clat + d_lat_u >= d_lat_v;
            Some((rotate_x(c_unrot, p.axis_pitch), rho, split_x))
        }
    }
}

/// Exact O(1) inclusion check for axis-aligned (`tilt = roll = 0`) mono `Cylinder` /
/// `Equirectangular` inputs mapped to `Cylinder` / `Equirectangular` outputs.
///
/// Returns `None` when the fast path is inapplicable (camera rigs, Panini, or tilted/rolled
/// framing), and `Some(bool)` as a definitive verdict when applicable so rejected WGSL margins
/// never fall through to the looser spherical-ball certifier.
fn certify_aligned_lat_lon(input: &PreparedInput, map: SphericalMap) -> Option<bool> {
    use std::f64::consts::{FRAC_PI_2, TAU};
    // Conservative WGSL `atan2` accuracy margin for non-periodic longitude bounds (~0.029°).
    const EPS_LON: f64 = 5.0e-4;

    let PreparedInput::Mono {
        map: in_map,
        r_world_to_surface: r,
        ..
    } = input
    else {
        return None;
    };
    // Require an exact proper Y-axis rotation (`tilt == 0 && roll == 0`) so latitude is invariant.
    if r[(1, 1)] < 1.0 - 1e-12
        || r[(0, 1)].abs() > 1e-12
        || r[(2, 1)].abs() > 1e-12
        || r[(1, 0)].abs() > 1e-12
        || r[(1, 2)].abs() > 1e-12
        || r.determinant() <= 0.0
    {
        return None;
    }
    let (out_lon_min, out_lon_max, out_lat_min, out_lat_max, out_v_bounds) = match map {
        SphericalMap::Cylinder(c) => (
            c.lon_min,
            c.lon_max,
            c.v_min.atan(),
            c.v_max.atan(),
            Some((c.v_min, c.v_max)),
        ),
        SphericalMap::Equirectangular(e) => {
            let v_bounds = (e.lat_min > -FRAC_PI_2 + 1e-4 && e.lat_max < FRAC_PI_2 - 1e-4)
                .then(|| (e.lat_min.tan(), e.lat_max.tan()));
            (e.lon_min, e.lon_max, e.lat_min, e.lat_max, v_bounds)
        }
        _ => return None,
    };

    let (in_lon_min, in_lon_max, in_full_360, vert_ok) = match *in_map {
        PreparedMap::Cylinder(c) => {
            let Some((out_v_min, out_v_max)) = out_v_bounds else {
                return Some(false);
            };
            // Shader computes `vp = rs.y / length(vec2(rs.x, -rs.z))` without `asin`: error is
            // proportional to `|v|` from `sin`/`cos`/`normalize` plus a small floor near `v = 0`.
            let eps_lo = 2.0e-6 + 5.0e-4 * c.v_min.abs();
            let eps_hi = 2.0e-6 + 5.0e-4 * c.v_max.abs();
            (
                c.lon_min,
                c.lon_max,
                c.lon_min <= -PI && c.lon_max >= PI,
                out_v_min >= c.v_min + eps_lo && out_v_max <= c.v_max - eps_hi,
            )
        }
        PreparedMap::Equirectangular(e) => {
            let full_360 = e.lon_min <= -PI && e.lon_max >= PI;
            let top_pole_full = full_360 && e.lat_max >= FRAC_PI_2;
            let bot_pole_full = full_360 && e.lat_min <= -FRAC_PI_2;
            // Shader computes `lat = asin(clamp(rs.y, -1, 1))`: WGSL allows up to ~6.78e-5 rad
            // polynomial error on `asin` plus `rs.y` normalization drift amplified by `1 / cos(lat)`.
            let eps_lat = |lat: f64| 3.0e-4 + 2.0e-4 * lat.abs() + 2.0e-5 / lat.cos().max(0.05);
            let lo_ok = (bot_pole_full && out_lat_min >= -FRAC_PI_2)
                || out_lat_min >= e.lat_min + eps_lat(e.lat_min);
            let hi_ok = (top_pole_full && out_lat_max <= FRAC_PI_2)
                || out_lat_max <= e.lat_max - eps_lat(e.lat_max);
            (e.lon_min, e.lon_max, full_360, lo_ok && hi_ok)
        }
        _ => return None,
    };

    if !vert_ok {
        return Some(false);
    }
    if in_full_360 {
        return Some(true);
    }
    let e_fwd = r * Vector3::new(0.0, 0.0, -1.0);
    let lon0 = e_fwd.x.atan2(-e_fwd.z);
    let a = out_lon_min + lon0;
    let b = out_lon_max + lon0;
    let shift = (0.5 * (a + b) / TAU).round() * TAU;
    Some((a - shift) >= in_lon_min + EPS_LON && (b - shift) <= in_lon_max - EPS_LON)
}

/// Provably conservative zero-black certifier for any output [`SphericalMap`] (`Perspective`,
/// `Cylinder`, `Panini`, or `Equirectangular`) over `NDC ∈ [-1, 1]²`.
///
/// Subdivides the 2D chart domain adaptively using exact geodesic ball bounds and
/// [`PreparedInput::classify_ball`], handling curved edges, multi-camera seams, interior holes,
/// full-360° annuli, and arbitrarily thin strips without interval arithmetic.
pub(crate) fn certify_chart(
    input: &PreparedInput,
    map: SphericalMap,
    aspect: f64,
    budget: usize,
) -> bool {
    if budget == 0 || map.validate().is_err() {
        return false;
    }
    if let Some(aligned_ok) = certify_aligned_lat_lon(input, map) {
        return aligned_ok;
    }
    let Some(prepared_out) = map.prepare(aspect) else {
        return false;
    };
    let mut stack = [([0.0; 2], [0.0; 2], 0_u32); 96];
    stack[0] = ([-1.0; 2], [1.0; 2], 0);
    let mut len = 1_usize;
    let mut work = 0_usize;

    while len > 0 {
        len -= 1;
        let (lo, hi, depth) = stack[len];
        if work == budget {
            return false;
        }
        work += 1;

        let Some((center, rho, split_x)) = chart_ndc_ball(map, aspect, lo, hi) else {
            return false;
        };
        match input.classify_ball(center, rho) {
            BallClass::Full => continue,
            BallClass::Empty => return false,
            BallClass::MixedSingle | BallClass::MixedMulti => {}
        }

        let mid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
        for p in [lo, hi, [lo[0], hi[1]], [hi[0], lo[1]], mid] {
            let Some(ray) = prepared_out.ndc_to_ray(p) else {
                return false;
            };
            if !input.covers_ray(ray) {
                return false;
            }
        }
        if depth >= 40 {
            return false;
        }
        let axis = usize::from(!split_x);
        let middle = 0.5 * (lo[axis] + hi[axis]);
        let mut end = hi;
        end[axis] = middle;
        let mut start = lo;
        start[axis] = middle;
        stack[len] = (start, hi, depth + 1);
        stack[len + 1] = (lo, end, depth + 1);
        len += 2;
    }
    true
}

#[cfg(test)]
fn exhaustive(surfaces: &[(Box<dyn SurfaceMap>, BlendRule)], size: &ViewportSize) -> usize {
    (0..size.height)
        .flat_map(|y| (0..size.width).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            surfaces
                .iter()
                .all(|(s, _)| s.sample_uv(size.pixel_ndc(x, y)).is_none())
        })
        .count()
}

#[cfg(test)]
fn fit_fov(cal: &Calibration, size: &ViewportSize, requested: RenderPose) -> Option<RenderPose> {
    if cal.validate().is_err()
        || size.validate().is_err()
        || !requested.yaw.is_finite()
        || !requested.pitch.is_finite()
        || !(1.0..=179.0).contains(&requested.fov_degrees)
    {
        return None;
    }
    let input = PreparedInput::new(cal);
    let aspect = f64::from(size.width) / f64::from(size.height);
    if certify_chart(&input, SphericalMap::Perspective(requested), aspect, 4096) {
        return Some(requested);
    }
    let mut fitted = RenderPose {
        fov_degrees: 1.0,
        ..requested
    };
    if !certify_chart(&input, SphericalMap::Perspective(fitted), aspect, 4096) {
        return None;
    }
    let mut high = requested.fov_degrees;
    for _ in 0..16 {
        let candidate = RenderPose {
            fov_degrees: (fitted.fov_degrees + high) * 0.5,
            ..requested
        };
        if certify_chart(&input, SphericalMap::Perspective(candidate), aspect, 4096) {
            fitted = candidate;
        } else {
            high = candidate.fov_degrees;
        }
    }
    Some(fitted)
}

#[cfg(test)]
fn stereo() -> Calibration {
    let l = Lens::fisheye(
        3840,
        2160,
        1796.32,
        1797.22,
        1919.37,
        1063.17,
        [0.0342, 0.0677, -0.0741, 0.0299],
    );
    Calibration::new(
        vec![l.clone(), l],
        CameraRig::dual_yaw(75.0_f64.to_radians(), 0.0),
        Framing::default(),
    )
}

#[cfg(test)]
mod tests;
