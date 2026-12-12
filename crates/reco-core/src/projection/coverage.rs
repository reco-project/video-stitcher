//! Continuous source support and constrained presentation motion.

pub(crate) mod controller;
pub(crate) mod native;
#[cfg(test)]
mod rendering;

#[cfg(test)]
use super::CameraRig;
use super::{PreparedInput, SphericalMap};
#[cfg(test)]
use crate::calibration::{Framing, Lens};
use crate::{
    calibration::Calibration,
    geometry::RenderPose,
    render::viewport::ViewportSize,
    stitch::{BlendRule, SurfaceMap},
};

#[cfg(test)]
fn covered(surfaces: &[(Box<dyn SurfaceMap>, BlendRule)], size: &ViewportSize) -> (bool, usize) {
    let mut stack = vec![([0, 0], [size.width - 1, size.height - 1])];
    let mut work = 0;
    while let Some((lo, hi)) = stack.pop() {
        work += 1;
        let (x, y) = super::interval::ndc_rect(lo, hi, size.width as f64, size.height as f64);
        if surfaces
            .iter()
            .any(|(s, _)| s.covers_ndc([x.lo, y.lo], [x.hi, y.hi], 0.0))
        {
            continue;
        }
        for point in [
            lo,
            hi,
            [lo[0], hi[1]],
            [hi[0], lo[1]],
            [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2],
        ] {
            if !surfaces
                .iter()
                .any(|(s, _)| s.sample_uv(size.pixel_ndc(point[0], point[1])).is_some())
            {
                return (false, work);
            }
        }
        if lo == hi {
            continue;
        }
        let axis = usize::from(hi[1] - lo[1] > hi[0] - lo[0]);
        let middle = lo[axis] + (hi[axis] - lo[axis]) / 2;
        let mut end = hi;
        end[axis] = middle;
        let mut start = lo;
        start[axis] = middle + 1;
        stack.push((start, hi));
        stack.push((lo, end));
    }
    (true, work)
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

#[derive(Debug, Clone, Copy, PartialEq)]
enum Certificate {
    /// Bounds establish support at every point of the queried rectangle.
    Covered,
    /// At least one point has no supporting source.
    Uncovered,
    /// The numerical domain or work limit prevented a conclusion.
    Unknown,
}

#[cfg(test)]
fn certify(surfaces: &[(Box<dyn SurfaceMap>, BlendRule)], rotation: f64) -> Certificate {
    certify_rect(surfaces, [-1.0; 2], [1.0; 2], rotation, 2048)
}

fn certify_rect(
    surfaces: &[(Box<dyn SurfaceMap>, BlendRule)],
    min: [f64; 2],
    max: [f64; 2],
    rotation: f64,
    budget: usize,
) -> Certificate {
    if budget == 0
        || !rotation.is_finite()
        || !(0.0..=std::f64::consts::PI).contains(&rotation)
        || (0..2).any(|i| !min[i].is_finite() || !max[i].is_finite() || min[i] > max[i])
    {
        return Certificate::Unknown;
    }
    let is_uncovered = |p: [f64; 2]| surfaces.iter().all(|(s, _)| s.sample_uv(p).is_none());
    let mut stack = [([0.0; 2], [0.0; 2], 0_u32); 96];
    stack[0] = (min, max, 0);
    let mut len = 1_usize;
    let mut work = 0;
    while len > 0 {
        len -= 1;
        let (lo, hi, depth) = stack[len];
        if work == budget {
            return Certificate::Unknown;
        }
        work += 1;
        if surfaces.iter().any(|(s, _)| s.covers_ndc(lo, hi, rotation)) {
            continue;
        }
        let mid = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5];
        for p in [lo, hi, [lo[0], hi[1]], [hi[0], lo[1]], mid] {
            if is_uncovered(p) {
                return Certificate::Uncovered;
            }
        }
        if depth >= 40 {
            return Certificate::Unknown;
        }
        let axis = usize::from(hi[1] - lo[1] > hi[0] - lo[0]);
        let middle = (lo[axis] + hi[axis]) * 0.5;
        let mut end = hi;
        end[axis] = middle;
        let mut start = lo;
        start[axis] = middle;
        stack[len] = (start, hi, depth + 1);
        stack[len + 1] = (lo, end, depth + 1);
        len += 2;
    }
    Certificate::Covered
}

/// Certify whether the 4-segment rectangular outline `[lo, hi]` is covered.
///
/// Checks the 4 unique corners once up front, then runs a stack-allocated DFS over
/// the 4 boundary segments calling `covers_ndc(a, b, rotation)` on each segment and
/// probing each subdivision midpoint to fail fast on uncovered regions.
fn certify_outline_covered(
    surfaces: &[(Box<dyn SurfaceMap>, BlendRule)],
    lo: [f64; 2],
    hi: [f64; 2],
    rotation: f64,
    budget: usize,
) -> bool {
    if budget == 0
        || !rotation.is_finite()
        || !(0.0..=std::f64::consts::PI).contains(&rotation)
        || (0..2).any(|i| !lo[i].is_finite() || !hi[i].is_finite() || lo[i] > hi[i])
    {
        return false;
    }
    let is_uncovered = |p: [f64; 2]| surfaces.iter().all(|(s, _)| s.sample_uv(p).is_none());
    for c in [lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]] {
        if is_uncovered(c) {
            return false;
        }
    }
    let mut stack = [([0.0; 2], [0.0; 2], 0_u32); 64];
    stack[0] = (lo, [hi[0], lo[1]], 0);
    stack[1] = ([hi[0], lo[1]], hi, 0);
    stack[2] = ([lo[0], hi[1]], hi, 0);
    stack[3] = (lo, [lo[0], hi[1]], 0);
    let mut len = 4_usize;
    let mut work = 0;
    while len > 0 {
        len -= 1;
        let (a, b, depth) = stack[len];
        if work == budget {
            return false;
        }
        work += 1;
        if surfaces.iter().any(|(s, _)| s.covers_ndc(a, b, rotation)) {
            continue;
        }
        let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        if is_uncovered(mid) || depth >= 40 {
            return false;
        }
        let axis = usize::from(b[1] - a[1] > b[0] - a[0]);
        let middle = (a[axis] + b[axis]) * 0.5;
        let mut end = b;
        end[axis] = middle;
        let mut start = a;
        start[axis] = middle;
        stack[len] = (start, b, depth + 1);
        stack[len + 1] = (a, end, depth + 1);
        len += 2;
    }
    true
}

/// Zero-allocation exact 2D certification of a perspective viewport `[-1, 1]^2`
/// against a precomputed [`PreparedInput`].
///
/// - For `CameraRig`, runs exact 2D interval DFS over `[-1, 1]^2`, catching both
///   exterior boundaries and multi-camera interior junction gaps.
/// - For mono [`SphericalMap`] surfaces (`Cylinder`, `Equirectangular`, `Panini`),
///   every uncovered complement component contains a surface pole `(0, ±1, 0)` or
///   antipode `(0, 0, +1)`. By the Jordan curve theorem on `S²`, exact 1D interval
///   certification of all 4 viewport edges plus O(1) checks of viewport center and
///   those 3 singular surface rays is both mathematically exact (zero interior-hole
///   false positives) and O(N) instead of O(N²) along wide cylinder horizons.
fn certify_pose_rect(input: &PreparedInput, aspect: f64, pose: RenderPose, budget: usize) -> bool {
    if budget == 0
        || !aspect.is_finite()
        || aspect <= 0.0
        || !pose.yaw.is_finite()
        || !pose.pitch.is_finite()
        || pose.pitch.abs() > std::f32::consts::FRAC_PI_2
        || !pose.fov_degrees.is_finite()
        || !(1.0..=178.0).contains(&pose.fov_degrees)
    {
        return false;
    }
    let chart = SphericalMap::Perspective(pose);
    let Some(prepared) = chart.prepare(aspect) else {
        return false;
    };
    let sample_any = |ndc: [f64; 2]| -> bool {
        prepared
            .ndc_to_ray(ndc)
            .is_some_and(|ray_w| input.covers_ray(ray_w))
    };

    if let PreparedInput::Mono {
        r_world_to_surface, ..
    } = input
    {
        // Fast O(1) full-rectangle certificate when the entire viewport fits in one box.
        if let Some(ray_box) = chart.ndc_rect_ray_interval([-1.0, -1.0], [1.0, 1.0], aspect)
            && input.covers_ray_interval(ray_box)
        {
            return true;
        }
        // Reject enclosed interior polar/antipodal holes (e.g. 360° cylinder north pole).
        let (right, up, forward) =
            SphericalMap::perspective_basis(f64::from(pose.yaw), f64::from(pose.pitch));
        let tan_v = (f64::from(pose.fov_degrees) * 0.5).to_radians().tan();
        let tan_h = tan_v * aspect;
        let r_s2w = r_world_to_surface.transpose();
        for s_ray in [
            nalgebra::Vector3::new(0.0, 1.0, 0.0),
            nalgebra::Vector3::new(0.0, -1.0, 0.0),
            nalgebra::Vector3::new(0.0, 0.0, 1.0),
        ] {
            let ray_w = r_s2w * s_ray;
            let z = ray_w.dot(&forward);
            let inside = z > 1e-9
                && ray_w.dot(&right).abs() <= z * tan_h
                && ray_w.dot(&up).abs() <= z * tan_v;
            if inside && !input.covers_ray(ray_w) {
                return false;
            }
        }
        for pt in [
            [0.0, 0.0],
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
        ] {
            if !sample_any(pt) {
                return false;
            }
        }
        let mut stack = [([0.0; 2], [0.0; 2], 0_u32); 64];
        stack[0] = ([-1.0, -1.0], [1.0, -1.0], 0);
        stack[1] = ([1.0, -1.0], [1.0, 1.0], 0);
        stack[2] = ([-1.0, 1.0], [1.0, 1.0], 0);
        stack[3] = ([-1.0, -1.0], [-1.0, 1.0], 0);
        let mut len = 4_usize;
        let mut work = 0_usize;
        while len > 0 {
            len -= 1;
            let (a, b, depth) = stack[len];
            if work == budget {
                return false;
            }
            work += 1;
            if let Some(ray_box) = chart.ndc_rect_ray_interval(a, b, aspect)
                && input.covers_ray_interval(ray_box)
            {
                continue;
            }
            let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
            if !sample_any(mid) || depth >= 40 {
                return false;
            }
            let axis = usize::from(b[1] - a[1] > b[0] - a[0]);
            let middle = (a[axis] + b[axis]) * 0.5;
            let mut end = b;
            end[axis] = middle;
            let mut start = a;
            start[axis] = middle;
            stack[len] = (start, b, depth + 1);
            stack[len + 1] = (a, end, depth + 1);
            len += 2;
        }
        return true;
    }

    let mut stack = [([0.0; 2], [0.0; 2], 0_u32); 96];
    stack[0] = ([-1.0, -1.0], [1.0, 1.0], 0);
    let mut len = 1_usize;
    let mut work = 0_usize;
    while len > 0 {
        len -= 1;
        let (lo, hi, depth) = stack[len];
        if work == budget {
            return false;
        }
        work += 1;
        if let Some(ray_box) = chart.ndc_rect_ray_interval(lo, hi, aspect)
            && input.covers_ray_interval(ray_box)
        {
            continue;
        }
        let mid = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5];
        for p in [lo, hi, [lo[0], hi[1]], [hi[0], lo[1]], mid] {
            if !sample_any(p) {
                return false;
            }
        }
        if depth >= 40 {
            return false;
        }
        let axis = usize::from(hi[1] - lo[1] > hi[0] - lo[0]);
        let middle = (lo[axis] + hi[axis]) * 0.5;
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
fn certify_pose(cal: &Calibration, size: &ViewportSize, pose: RenderPose) -> Certificate {
    if !valid_query(cal, size, pose) {
        return Certificate::Unknown;
    }
    let maps = cal.surface_maps(size, pose);
    certify(&maps, 0.0)
}

fn valid_query(cal: &Calibration, size: &ViewportSize, pose: RenderPose) -> bool {
    cal.validate().is_ok()
        && size.validate().is_ok()
        && pose.yaw.is_finite()
        && pose.pitch.is_finite()
        && (1.0..=179.0).contains(&pose.fov_degrees)
}

#[cfg(test)]
fn interpolate(a: RenderPose, b: RenderPose, t: f32) -> RenderPose {
    RenderPose {
        yaw: a.yaw + (b.yaw - a.yaw) * t,
        pitch: a.pitch + (b.pitch - a.pitch) * t,
        fov_degrees: a.fov_degrees + (b.fov_degrees - a.fov_degrees) * t,
    }
}

#[cfg(test)]
fn certify_sweep_enclosure(
    cal: &Calibration,
    size: &ViewportSize,
    a: RenderPose,
    b: RenderPose,
    rectangles: usize,
) -> Certificate {
    let rotation = f64::from((b.yaw - a.yaw).abs() + (b.pitch - a.pitch).abs()) * 0.5;
    let mid = RenderPose {
        fov_degrees: a.fov_degrees.max(b.fov_degrees),
        ..interpolate(a, b, 0.5)
    };
    certify_orientation_enclosure(cal, size, mid, rotation, rectangles)
}

#[cfg(test)]
fn certify_orientation_enclosure(
    cal: &Calibration,
    size: &ViewportSize,
    mid: RenderPose,
    rotation: f64,
    rectangles: usize,
) -> Certificate {
    let rotation = rotation + 2e-6;
    let aspect = f64::from(size.width) / f64::from(size.height);
    let v = (f64::from(mid.fov_degrees).to_radians() * 0.5).tan();
    let h = v * aspect;
    let e = 2.0 * (rotation * 0.5).sin() * (1.0 + h * h + v * v).sqrt();
    if e >= 1.0 || rotation > 0.5 {
        return Certificate::Unknown;
    }
    let x = (h + e) / (h * (1.0 - e)) * (1.0 + 1e-6);
    let y = (v + e) / (v * (1.0 - e)) * (1.0 + 1e-6);
    let maps = cal.surface_maps(size, mid);
    certify_rect(&maps, [-x, -y], [x, y], rotation, rectangles)
}

#[cfg(test)]
fn fit_fov(cal: &Calibration, size: &ViewportSize, requested: RenderPose) -> Option<RenderPose> {
    if !valid_query(cal, size, requested) {
        return None;
    }
    if certify_pose(cal, size, requested) == Certificate::Covered {
        return Some(requested);
    }
    let mut fitted = RenderPose {
        fov_degrees: 1.0,
        ..requested
    };
    if certify_pose(cal, size, fitted) != Certificate::Covered {
        return None;
    }
    let mut high = requested.fov_degrees;
    for _ in 0..16 {
        let candidate = RenderPose {
            fov_degrees: (fitted.fov_degrees + high) * 0.5,
            ..requested
        };
        if certify_pose(cal, size, candidate) == Certificate::Covered {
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
