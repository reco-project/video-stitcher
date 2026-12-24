//! Continuous source support and constrained presentation motion.

pub(crate) mod controller;
mod lut;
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

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct CertifyStats {
    pub calls: usize,
    pub fast_rejects: usize,
    pub dfs_boxes: usize,
    pub budget_exhausted: usize,
}

#[cfg(test)]
std::thread_local! {
    static CERTIFY_STATS: std::cell::Cell<CertifyStats> = const { std::cell::Cell::new(CertifyStats {
        calls: 0,
        fast_rejects: 0,
        dfs_boxes: 0,
        budget_exhausted: 0,
    }) };
}

#[cfg(test)]
pub(crate) fn take_certify_stats() -> CertifyStats {
    CERTIFY_STATS.with(|c| c.replace(CertifyStats::default()))
}

#[cfg(test)]
#[inline]
fn record_certify_call(fast_reject: bool, dfs_boxes: usize, budget_exhausted: bool) {
    CERTIFY_STATS.with(|c| {
        let mut s = c.get();
        s.calls += 1;
        s.fast_rejects += usize::from(fast_reject);
        s.dfs_boxes += dfs_boxes;
        s.budget_exhausted += usize::from(budget_exhausted);
        c.set(s);
    });
}

/// Outcome of exact 2D interval coverage certification for a pose rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoseCert {
    /// Every pixel in the viewport is certified covered.
    Covered,
    /// At least one pixel in the viewport is proven uncovered (or invalid input).
    Uncovered,
    /// All sampled rays were covered, but interval subdivision reached the work or depth cap.
    BudgetExhausted,
}

#[cfg(test)]
fn certify_pose_rect(input: &PreparedInput, aspect: f64, pose: RenderPose, budget: usize) -> bool {
    certify_pose_rect_status(input, aspect, pose, budget) == PoseCert::Covered
}

/// Zero-allocation exact 2D certification of a perspective viewport `[-1, 1]^2`
/// against a precomputed [`PreparedInput`].
///
/// - For `CameraRig`, pre-composes the perspective basis into each camera's local frame
///   using outward-rounded intervals (avoiding per-box trig and double-rotation wrapping
///   bloat), runs a fast perimeter/center reject probe, and executes exact 2D interval DFS
///   guided by per-corner camera coverage bitmasks.
/// - For mono [`SphericalMap`] surfaces (`Cylinder`, `Equirectangular`, `Panini`),
///   every uncovered complement component contains a surface pole `(0, ±1, 0)` or
///   antipode `(0, 0, +1)`. By the Jordan curve theorem on `S²`, exact 1D interval
///   certification of all 4 viewport edges plus O(1) checks of viewport center and
///   those 3 singular surface rays is both mathematically exact (zero interior-hole
///   false positives) and O(N) instead of O(N²) along wide cylinder horizons.
fn certify_pose_rect_status(
    input: &PreparedInput,
    aspect: f64,
    pose: RenderPose,
    budget: usize,
) -> PoseCert {
    certify_pose_rect_with_witness(input, aspect, pose, budget).0
}

/// Same as [`certify_pose_rect_status`], additionally returning a concrete unit world ray proven
/// uncovered (`!input.covers_ray(ray)`) whenever the result is [`PoseCert::Uncovered`].
fn certify_pose_rect_with_witness(
    input: &PreparedInput,
    aspect: f64,
    pose: RenderPose,
    budget: usize,
) -> (PoseCert, Option<[f64; 3]>) {
    use super::interval::Interval;
    use super::spherical_map::PreparedMap;

    if budget == 0
        || !aspect.is_finite()
        || aspect <= 0.0
        || !pose.yaw.is_finite()
        || !pose.pitch.is_finite()
        || pose.pitch.abs() > std::f32::consts::FRAC_PI_2
        || !pose.fov_degrees.is_finite()
        || !(1.0..=178.0).contains(&pose.fov_degrees)
    {
        return (PoseCert::Uncovered, None);
    }
    let chart = SphericalMap::Perspective(pose);
    let Some(prepared) = chart.prepare(aspect) else {
        return (PoseCert::Uncovered, None);
    };
    let PreparedMap::Perspective {
        forward,
        right_scaled,
        up_scaled,
    } = prepared
    else {
        return (PoseCert::Uncovered, None);
    };

    let verified_witness = |v: nalgebra::Vector3<f64>| -> Option<[f64; 3]> {
        let n = v.norm();
        if !n.is_finite() || n <= 1e-12 {
            return None;
        }
        let unit = v / n;
        (!input.covers_ray(unit)).then_some([unit.x, unit.y, unit.z])
    };
    let ndc_unit_ray = |pt: [f64; 2]| -> Option<[f64; 3]> {
        verified_witness(forward + right_scaled * pt[0] + up_scaled * pt[1])
    };

    // Outward-rounded world ray interval over `[lo, hi]` using the precomputed basis.
    let world_ray_interval = |lo: [f64; 2], hi: [f64; 2]| -> [Interval; 3] {
        let ix = Interval::new(lo[0], hi[0]);
        let iy = Interval::new(lo[1], hi[1]);
        [
            ix.scale(right_scaled.x) + iy.scale(up_scaled.x) + Interval::point(forward.x),
            ix.scale(right_scaled.y) + iy.scale(up_scaled.y) + Interval::point(forward.y),
            ix.scale(right_scaled.z) + iy.scale(up_scaled.z) + Interval::point(forward.z),
        ]
    };

    if let PreparedInput::Mono {
        r_world_to_surface, ..
    } = input
    {
        let sample_any = |ndc: [f64; 2]| -> bool {
            prepared
                .ndc_to_ray(ndc)
                .is_some_and(|ray_w| input.covers_ray(ray_w))
        };
        // Fast O(1) full-rectangle certificate when the entire viewport fits in one box.
        if input.covers_ray_interval(world_ray_interval([-1.0, -1.0], [1.0, 1.0])) {
            return (PoseCert::Covered, None);
        }
        // Reject enclosed interior polar/antipodal holes (e.g. 360° cylinder north pole).
        let (right, up, forward_unit) =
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
            let z = ray_w.dot(&forward_unit);
            let inside = z > 1e-9
                && ray_w.dot(&right).abs() <= z * tan_h
                && ray_w.dot(&up).abs() <= z * tan_v;
            if inside && !input.covers_ray(ray_w) {
                return (PoseCert::Uncovered, verified_witness(ray_w));
            }
        }
        for pt in [
            [0.0, 0.0],
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [0.0, -1.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [1.0, 0.0],
        ] {
            if !sample_any(pt) {
                return (PoseCert::Uncovered, ndc_unit_ray(pt));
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
                return (PoseCert::BudgetExhausted, None);
            }
            work += 1;
            if input.covers_ray_interval(world_ray_interval(a, b)) {
                continue;
            }
            let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
            if !sample_any(mid) {
                return (PoseCert::Uncovered, ndc_unit_ray(mid));
            }
            if depth >= 40 {
                return (PoseCert::BudgetExhausted, None);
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
        return (PoseCert::Covered, None);
    }

    let PreparedInput::CameraRig(rig) = input else {
        return (PoseCert::Uncovered, None);
    };
    let cam_count = rig.cameras.len();
    if cam_count == 0 {
        return (PoseCert::Uncovered, None);
    }

    // Fast path for rigs up to 64 cameras (all practical rigs): pre-compose each camera's
    // local basis once using outward-rounded intervals and guide 2D splits with bitmasks.
    if cam_count <= 64 {
        #[derive(Clone, Copy)]
        struct CamBasis {
            fwd: nalgebra::Vector3<f64>,
            right: nalgebra::Vector3<f64>,
            up: nalgebra::Vector3<f64>,
            fwd_i: [Interval; 3],
            right_i: [Interval; 3],
            up_i: [Interval; 3],
            /// Projected NDC coordinates of camera's antipode `-axis_world` if it lies in the
            /// perspective viewport's forward hemisphere above `min_viewport_z`.
            anti_ndc: Option<[f64; 2]>,
        }

        let right_norm2 = right_scaled.norm_squared();
        let up_norm2 = up_scaled.norm_squared();
        let min_viewport_z = 0.5 / (1.0 + right_norm2 + up_norm2).sqrt();

        let mat_vec_interval =
            |r: &nalgebra::Matrix3<f64>, v: nalgebra::Vector3<f64>| -> [Interval; 3] {
                let vx = Interval::point(v.x);
                let vy = Interval::point(v.y);
                let vz = Interval::point(v.z);
                [
                    vx.scale(r[(0, 0)]) + vy.scale(r[(0, 1)]) + vz.scale(r[(0, 2)]),
                    vx.scale(r[(1, 0)]) + vy.scale(r[(1, 1)]) + vz.scale(r[(1, 2)]),
                    vx.scale(r[(2, 0)]) + vy.scale(r[(2, 1)]) + vz.scale(r[(2, 2)]),
                ]
            };

        let build_basis = |c: &super::camera_rig::PreparedCamera| -> CamBasis {
            let r = &c.r_world_to_cam;
            let antipode_w = -c.axis_world;
            let anti_z = antipode_w.dot(&forward);
            let anti_ndc = if anti_z > min_viewport_z {
                Some([
                    antipode_w.dot(&right_scaled) / (anti_z * right_norm2),
                    antipode_w.dot(&up_scaled) / (anti_z * up_norm2),
                ])
            } else {
                None
            };
            CamBasis {
                fwd: r * forward,
                right: r * right_scaled,
                up: r * up_scaled,
                fwd_i: mat_vec_interval(r, forward),
                right_i: mat_vec_interval(r, right_scaled),
                up_i: mat_vec_interval(r, up_scaled),
                anti_ndc,
            }
        };

        let mut stack_bases = [CamBasis {
            fwd: nalgebra::Vector3::zeros(),
            right: nalgebra::Vector3::zeros(),
            up: nalgebra::Vector3::zeros(),
            fwd_i: [Interval::point(0.0); 3],
            right_i: [Interval::point(0.0); 3],
            up_i: [Interval::point(0.0); 3],
            anti_ndc: None,
        }; 8];
        let mut heap_bases = Vec::new();
        let bases: &[CamBasis] = if cam_count <= stack_bases.len() {
            for (slot, cam) in stack_bases.iter_mut().zip(&rig.cameras) {
                *slot = build_basis(cam);
            }
            &stack_bases[..cam_count]
        } else {
            heap_bases.extend(rig.cameras.iter().map(build_basis));
            &heap_bases
        };

        let cam_mask = |ndc: [f64; 2]| -> u64 {
            let mut mask = 0_u64;
            for (idx, (cam, basis)) in rig.cameras.iter().zip(bases).enumerate() {
                let ray_cam = basis.fwd + basis.right * ndc[0] + basis.up * ndc[1];
                if cam.covers_cam_ray(ray_cam) {
                    mask |= 1_u64 << idx;
                }
            }
            mask
        };

        let cam_point_interval = |idx: usize, p: [f64; 2]| -> [Interval; 3] {
            let b = &bases[idx];
            [
                b.right_i[0].scale(p[0]) + b.up_i[0].scale(p[1]) + b.fwd_i[0],
                b.right_i[1].scale(p[0]) + b.up_i[1].scale(p[1]) + b.fwd_i[1],
                b.right_i[2].scale(p[0]) + b.up_i[2].scale(p[1]) + b.fwd_i[2],
            ]
        };

        let covers_box_with_mask = |lo: [f64; 2], hi: [f64; 2], mut mask: u64| -> bool {
            let ix = Interval::new(lo[0], hi[0]);
            let iy = Interval::new(lo[1], hi[1]);
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let b = &bases[idx];
                let cx = ix * b.right_i[0] + iy * b.up_i[0] + b.fwd_i[0];
                let cy = ix * b.right_i[1] + iy * b.up_i[1] + b.fwd_i[1];
                let cz = ix * b.right_i[2] + iy * b.up_i[2] + b.fwd_i[2];
                if rig.cameras[idx].covers_cam_ray_interval([cx, cy, cz]) {
                    return true;
                }
            }
            false
        };

        // Single-camera Jordan-curve 1D edge certificate for a sub-box `[lo, hi]` whose
        // 4 corners are all covered by camera `idx`:
        //
        // A single camera's valid domain `Ω_idx ⊂ S²` is homeomorphic to the compact convex
        // set `[0, 1]² ∩ { r_d <= theta_d(max_theta) }`, so its complement `S² \ Ω_idx` is
        // connected and contains `-axis_world` (since `max_theta < π`). When `-axis_world`
        // lies strictly outside `[lo, hi]` and all 4 1D boundary segments certify under camera
        // `idx` via exact 2-endpoint `covers_cam_segment`, `[lo, hi] ⊂ Ω_idx` is mathematically
        // exact — turning O(N²) 2D horizon subdivision into O(N) 1D edge certification while
        // preserving exact multi-camera interior-hole rejection.
        enum EdgeCert {
            Covered,
            SeamCrosses,
            BudgetCap,
            UncoveredPose([f64; 2]),
        }
        let certify_single_cam_edges =
            |idx: usize, lo: [f64; 2], hi: [f64; 2], work: &mut usize| -> EdgeCert {
                let b = &bases[idx];
                if let Some([ax, ay]) = b.anti_ndc
                    && ax >= lo[0] - 1e-6
                    && ax <= hi[0] + 1e-6
                    && ay >= lo[1] - 1e-6
                    && ay <= hi[1] + 1e-6
                {
                    return EdgeCert::BudgetCap;
                }
                let cam = &rig.cameras[idx];
                // Cheap 4-midpoint precheck rejects seam-crossing edges with zero interval work
                // and immediately terminates if any edge midpoint is uncovered by all cameras.
                let mx = (lo[0] + hi[0]) * 0.5;
                let my = (lo[1] + hi[1]) * 0.5;
                for pt in [[mx, lo[1]], [mx, hi[1]], [lo[0], my], [hi[0], my]] {
                    let ray_cam = b.fwd + b.right * pt[0] + b.up * pt[1];
                    if !cam.covers_cam_ray(ray_cam) {
                        return if cam_mask(pt) == 0 {
                            EdgeCert::UncoveredPose(pt)
                        } else {
                            EdgeCert::SeamCrosses
                        };
                    }
                }
                let edge_limit = (*work + 96).min(budget);
                let mut estack = [([0.0; 2], [0.0; 2], 0_u32); 64];
                estack[0] = (lo, [hi[0], lo[1]], 0);
                estack[1] = ([hi[0], lo[1]], hi, 0);
                estack[2] = ([lo[0], hi[1]], hi, 0);
                estack[3] = (lo, [lo[0], hi[1]], 0);
                let mut elen = 4_usize;
                while elen > 0 {
                    elen -= 1;
                    let (a, c, edepth) = estack[elen];
                    if *work >= edge_limit {
                        return EdgeCert::BudgetCap;
                    }
                    *work += 1;
                    if cam
                        .covers_cam_segment(cam_point_interval(idx, a), cam_point_interval(idx, c))
                    {
                        continue;
                    }
                    if edepth >= 32 {
                        return EdgeCert::BudgetCap;
                    }
                    let mid = [(a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5];
                    let ray_cam = b.fwd + b.right * mid[0] + b.up * mid[1];
                    if !cam.covers_cam_ray(ray_cam) {
                        return if cam_mask(mid) == 0 {
                            EdgeCert::UncoveredPose(mid)
                        } else {
                            EdgeCert::SeamCrosses
                        };
                    }
                    let axis = usize::from(c[1] - a[1] > c[0] - a[0]);
                    let middle = (a[axis] + c[axis]) * 0.5;
                    let mut end = c;
                    end[axis] = middle;
                    let mut start = a;
                    start[axis] = middle;
                    estack[elen] = (start, c, edepth + 1);
                    estack[elen + 1] = (a, end, edepth + 1);
                    elen += 2;
                }
                EdgeCert::Covered
            };

        // Fast corner + perimeter + center probe rejects uncovered queries in <1 µs
        // before entering 2D interval subdivision.
        let m00 = cam_mask([-1.0, -1.0]);
        if m00 == 0 {
            #[cfg(test)]
            record_certify_call(true, 0, false);
            return (PoseCert::Uncovered, ndc_unit_ray([-1.0, -1.0]));
        }
        let m10 = cam_mask([1.0, -1.0]);
        if m10 == 0 {
            #[cfg(test)]
            record_certify_call(true, 0, false);
            return (PoseCert::Uncovered, ndc_unit_ray([1.0, -1.0]));
        }
        let m01 = cam_mask([-1.0, 1.0]);
        if m01 == 0 {
            #[cfg(test)]
            record_certify_call(true, 0, false);
            return (PoseCert::Uncovered, ndc_unit_ray([-1.0, 1.0]));
        }
        let m11 = cam_mask([1.0, 1.0]);
        if m11 == 0 {
            #[cfg(test)]
            record_certify_call(true, 0, false);
            return (PoseCert::Uncovered, ndc_unit_ray([1.0, 1.0]));
        }

        // O(1) fast path when a single camera certifies the entire viewport.
        let root_common = m00 & m10 & m01 & m11;
        if root_common != 0 && covers_box_with_mask([-1.0, -1.0], [1.0, 1.0], root_common) {
            #[cfg(test)]
            record_certify_call(false, 1, false);
            return (PoseCert::Covered, None);
        }

        // Probe center + perimeter points to fail fast on curved horizons and stereo V-notches.
        for pt in [
            [0.0, 0.0],
            [0.0, -1.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [-0.5, -1.0],
            [0.5, -1.0],
            [-0.5, 1.0],
            [0.5, 1.0],
            [-0.25, 1.0],
            [0.25, 1.0],
            [-0.75, 1.0],
            [0.75, 1.0],
            [-0.25, -1.0],
            [0.25, -1.0],
            [-0.75, -1.0],
            [0.75, -1.0],
            [-1.0, -0.5],
            [-1.0, 0.5],
            [1.0, -0.5],
            [1.0, 0.5],
        ] {
            if cam_mask(pt) == 0 {
                #[cfg(test)]
                record_certify_call(true, 0, false);
                return (PoseCert::Uncovered, ndc_unit_ray(pt));
            }
        }

        let mut stack = [([0.0; 2], [0.0; 2], 0_u32, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64); 96];
        stack[0] = ([-1.0, -1.0], [1.0, 1.0], 0, m00, m10, m01, m11, 0);
        let mut len = 1_usize;
        let mut work = 0_usize;
        while len > 0 {
            len -= 1;
            let (lo, hi, depth, c00, c10, c01, c11, mut skip_1d) = stack[len];
            if work == budget {
                #[cfg(test)]
                record_certify_call(false, work, true);
                return (PoseCert::BudgetExhausted, None);
            }
            work += 1;

            let common = c00 & c10 & c01 & c11;
            // Root box (`depth == 0`) was already tested against `root_common` above.
            if depth > 0 && common != 0 && covers_box_with_mask(lo, hi, common) {
                continue;
            }
            let edge_candidates = common & !skip_1d;
            if edge_candidates != 0 {
                let mut mask = edge_candidates;
                let mut certified = false;
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    match certify_single_cam_edges(idx, lo, hi, &mut work) {
                        EdgeCert::Covered => {
                            certified = true;
                            break;
                        }
                        EdgeCert::UncoveredPose(pt) => {
                            #[cfg(test)]
                            record_certify_call(false, work, false);
                            return (PoseCert::Uncovered, ndc_unit_ray(pt));
                        }
                        EdgeCert::BudgetCap => {
                            skip_1d |= 1_u64 << idx;
                        }
                        EdgeCert::SeamCrosses => {}
                    }
                }
                if certified {
                    continue;
                }
            }
            if depth >= 40 {
                #[cfg(test)]
                record_certify_call(false, work, true);
                return (PoseCert::BudgetExhausted, None);
            }

            // Prefer splitting across a multi-camera seam axis before subdividing along it.
            let dx = hi[0] - lo[0];
            let dy = hi[1] - lo[1];
            let axis = if common == 0 {
                let left = c00 & c01;
                let right = c10 & c11;
                let bot = c00 & c10;
                let top = c01 & c11;
                let x_sep = left != 0 && right != 0 && (left & right) == 0 && dx > 1e-6;
                let y_sep = bot != 0 && top != 0 && (bot & top) == 0 && dy > 1e-6;
                if x_sep && !y_sep {
                    0
                } else if y_sep && !x_sep {
                    1
                } else {
                    usize::from(dy > dx)
                }
            } else {
                usize::from(dy > dx)
            };

            if axis == 0 {
                let mx = (lo[0] + hi[0]) * 0.5;
                let mb = cam_mask([mx, lo[1]]);
                if mb == 0 {
                    #[cfg(test)]
                    record_certify_call(false, work, false);
                    return (PoseCert::Uncovered, ndc_unit_ray([mx, lo[1]]));
                }
                let mt = cam_mask([mx, hi[1]]);
                if mt == 0 {
                    #[cfg(test)]
                    record_certify_call(false, work, false);
                    return (PoseCert::Uncovered, ndc_unit_ray([mx, hi[1]]));
                }
                stack[len] = ([mx, lo[1]], hi, depth + 1, mb, c10, mt, c11, skip_1d);
                stack[len + 1] = (lo, [mx, hi[1]], depth + 1, c00, mb, c01, mt, skip_1d);
            } else {
                let my = (lo[1] + hi[1]) * 0.5;
                let ml = cam_mask([lo[0], my]);
                if ml == 0 {
                    #[cfg(test)]
                    record_certify_call(false, work, false);
                    return (PoseCert::Uncovered, ndc_unit_ray([lo[0], my]));
                }
                let mr = cam_mask([hi[0], my]);
                if mr == 0 {
                    #[cfg(test)]
                    record_certify_call(false, work, false);
                    return (PoseCert::Uncovered, ndc_unit_ray([hi[0], my]));
                }
                stack[len] = ([lo[0], my], hi, depth + 1, ml, mr, c01, c11, skip_1d);
                stack[len + 1] = (lo, [hi[0], my], depth + 1, c00, c10, ml, mr, skip_1d);
            }
            len += 2;
        }
        #[cfg(test)]
        record_certify_call(false, work, false);
        return (PoseCert::Covered, None);
    }

    // General fallback for synthetic rigs with >64 cameras.
    let sample_any = |ndc: [f64; 2]| -> bool {
        prepared
            .ndc_to_ray(ndc)
            .is_some_and(|ray_w| input.covers_ray(ray_w))
    };
    let mut stack = [([0.0; 2], [0.0; 2], 0_u32); 96];
    stack[0] = ([-1.0, -1.0], [1.0, 1.0], 0);
    let mut len = 1_usize;
    let mut work = 0_usize;
    while len > 0 {
        len -= 1;
        let (lo, hi, depth) = stack[len];
        if work == budget {
            return (PoseCert::BudgetExhausted, None);
        }
        work += 1;
        if input.covers_ray_interval(world_ray_interval(lo, hi)) {
            continue;
        }
        let mid = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5];
        for p in [lo, hi, [lo[0], hi[1]], [hi[0], lo[1]], mid] {
            if !sample_any(p) {
                return (PoseCert::Uncovered, ndc_unit_ray(p));
            }
        }
        if depth >= 40 {
            return (PoseCert::BudgetExhausted, None);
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
    (PoseCert::Covered, None)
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
