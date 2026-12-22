//! Adaptive 16×16 quadratic-stencil geometry planner and compact static-pose cache.
//!
//! Evaluates `S²` projections on a shared 3×3 stencil per 16×16 tile (8 px knot spacing,
//! reusing shared boundary columns across a 16-row stripe), classifies each tile into
//! `Uncovered`, `SingleCam`, `Seam2`, or `ExactPixel` with conservative angular/KB4
//! validity proofs, and subdivides uncertain or high-curvature tiles `16 -> 8 -> 4 -> exact`.

use std::sync::OnceLock;

use nalgebra::Vector3;

use crate::calibration::{Calibration, Framing, Lens, Projection};
use crate::lens::kb4;
use crate::projection::SphericalMap;
use crate::projection::camera_rig::{
    CameraRig, MAX_GPU_CAMERAS, NormalizedKb4, PreparedCamera, PreparedRig, RigEval, RigSample,
    framing_world_to_rig,
};
use crate::projection::spherical_map::PreparedMap;
use crate::render::displayed_stream_size;
use crate::render::viewport::ViewportSize;
use crate::source::{CameraBinding, StreamLayout};

/// Base tile dimension (width and height in output pixels). Must be even for 4:2:0 chroma.
pub(crate) const TILE_SIZE: u32 = 16;

/// Coarse horizontal pre-classification width (4 × `TILE_SIZE`) for smooth `SingleCam` and
/// `Uncovered` regions. Accepted `SingleCam` super-tiles are algebraically split into exact
/// `<= TILE_SIZE`-wide sub-stencils without re-evaluating camera rays.
const SUPER_TILE_W: u32 = TILE_SIZE * 4;

/// Squared minification threshold below which a tile is guaranteed single-tap (small margin under `1.8225`).
const TILE_RGSS_THRESHOLD_SQ: f64 = 1.78;

const ATAN_LUT_LEN: usize = 1025;
const ATAN_LUT_SCALE: f64 = (ATAN_LUT_LEN - 1) as f64;
const LIPSCHITZ_BINS: usize = 32;

static ATAN_LUT: OnceLock<Box<[f32; ATAN_LUT_LEN]>> = OnceLock::new();

#[inline]
fn atan_lut() -> &'static [f32; ATAN_LUT_LEN] {
    ATAN_LUT.get_or_init(|| {
        let mut lut = Box::new([0.0f32; ATAN_LUT_LEN]);
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = (i as f64 / ATAN_LUT_SCALE).atan() as f32;
        }
        lut
    })
}

/// Fast octant-reduced `atan2(y, x)` for `y >= 0.0` (max error `~1.02e-7` rad across `[0, pi]`).
#[inline]
pub(crate) fn fast_atan2_pos(y: f64, x: f64) -> f64 {
    let lut = atan_lut();
    let ax = x.abs();
    let base = if y <= ax {
        if ax <= 1e-30 {
            return 0.0;
        }
        let t = (y / ax) * ATAN_LUT_SCALE;
        let idx = (t as usize).min(ATAN_LUT_LEN - 2);
        let frac = t - idx as f64;
        f64::from(lut[idx]) + frac * f64::from(lut[idx + 1] - lut[idx])
    } else {
        let t = (ax / y) * ATAN_LUT_SCALE;
        let idx = (t as usize).min(ATAN_LUT_LEN - 2);
        let frac = t - idx as f64;
        std::f64::consts::FRAC_PI_2
            - (f64::from(lut[idx]) + frac * f64::from(lut[idx + 1] - lut[idx]))
    };
    if x >= 0.0 {
        base
    } else {
        std::f64::consts::PI - base
    }
}

/// Stored-plane mapping and clamp metadata for one logical camera.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraPlaneMap {
    pub stream: usize,
    pub binding: CameraBinding,
    pub ori: u32,
    pub stored_w: u32,
    pub stored_h: u32,
    pub disp_size: (u32, u32),
    /// Safe Q16 interior bounds `[min_x_fp, min_y_fp, max_x_fp_excl, max_y_fp_excl]` for luma.
    pub interior_luma_fp: [i32; 4],
    /// Exact Q16 RGSS tap-acceptance bounds `[min_x_fp, min_y_fp, max_x_fp, max_y_fp]` matching
    /// `CameraBinding::uv_clamp_f64` (including the outer half-texel on full-stream edges).
    pub tap_luma_fp: [i32; 4],
    /// Safe Q16 interior bounds for chroma (`cx = (x >> 1) - 16384`).
    pub interior_chroma_fp: [i32; 4],
    /// Full-width 360° mono input: bypass horizontal tile inset while preserving vertical isolation.
    pub full_width_wrap: bool,
}

impl CameraPlaneMap {
    pub(crate) fn new(
        binding: CameraBinding,
        stored_size: (u32, u32),
        ori: u32,
        full_width_wrap: bool,
    ) -> Self {
        let disp_size = displayed_stream_size(stored_size, ori);
        let [mut u0, v0, mut u1, v1] = binding.uv_clamp_f64(disp_size);
        if full_width_wrap {
            u0 = 0.0;
            u1 = 1.0;
        }
        let corners = [
            orient_uv(u0, v0, ori),
            orient_uv(u1, v0, ori),
            orient_uv(u0, v1, ori),
            orient_uv(u1, v1, ori),
        ];
        let (sw, sh) = (f64::from(stored_size.0), f64::from(stored_size.1));
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut raw_min_x = f64::INFINITY;
        let mut raw_min_y = f64::INFINITY;
        let mut raw_max_x = f64::NEG_INFINITY;
        let mut raw_max_y = f64::NEG_INFINITY;
        for (su, sv) in corners {
            let rx = su * sw - 0.5;
            let ry = sv * sh - 0.5;
            raw_min_x = raw_min_x.min(rx);
            raw_min_y = raw_min_y.min(ry);
            raw_max_x = raw_max_x.max(rx);
            raw_max_y = raw_max_y.max(ry);
            let sx = rx.clamp(0.0, sw - 1.0);
            let sy = ry.clamp(0.0, sh - 1.0);
            min_x = min_x.min(sx);
            min_y = min_y.min(sy);
            max_x = max_x.max(sx);
            max_y = max_y.max(sy);
        }
        let max_w_fp = i64::from(stored_size.0 - 1) * 65536;
        let max_h_fp = i64::from(stored_size.1 - 1) * 65536;
        let ordered_fp = |lo: f64, hi: f64, lim: i64| -> (i32, i32) {
            let a = ((lo * 65536.0).ceil() as i64).clamp(0, lim);
            let b = ((hi * 65536.0).floor() as i64).clamp(0, lim);
            if a <= b {
                (
                    a.min(i64::from(i32::MAX)) as i32,
                    b.min(i64::from(i32::MAX)) as i32,
                )
            } else {
                let mid = (((lo + hi) * 32768.0).round() as i64)
                    .clamp(0, lim)
                    .min(i64::from(i32::MAX)) as i32;
                (mid, mid)
            }
        };
        let (min_x_fp, max_x_fp) = ordered_fp(min_x, max_x, max_w_fp);
        let (min_y_fp, max_y_fp) = ordered_fp(min_y, max_y, max_h_fp);

        let tap_fp = |lo: f64, hi: f64| -> (i32, i32) {
            let a = ((lo * 65536.0).floor() as i64).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                as i32;
            let b = ((hi * 65536.0).ceil() as i64).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                as i32;
            (a.min(b), a.max(b))
        };
        let (tap_min_x, tap_max_x) = tap_fp(raw_min_x, raw_max_x);
        let (tap_min_y, tap_max_y) = tap_fp(raw_min_y, raw_max_y);

        // Chroma coordinate is `cx = (x >> 1) - 16384`.
        let cw_max = i64::from(stored_size.0 / 2 - 1) * 65536;
        let ch_max = i64::from(stored_size.1 / 2 - 1) * 65536;
        let ordered_chroma_fp = |lo_fp: i32, hi_fp: i32, lim: i64| -> (i32, i32) {
            let a = ((i64::from(lo_fp) >> 1) - 16384).clamp(0, lim);
            let b = ((i64::from(hi_fp) >> 1) - 16384).clamp(0, lim);
            let (lo, hi) = if a <= b { (a, b) } else { (b, b) };
            (
                lo.min(i64::from(i32::MAX)) as i32,
                hi.min(i64::from(i32::MAX)) as i32,
            )
        };
        let (cmin_x, cmax_x) = ordered_chroma_fp(min_x_fp, max_x_fp, cw_max);
        let (cmin_y, cmax_y) = ordered_chroma_fp(min_y_fp, max_y_fp, ch_max);

        Self {
            stream: binding.stream,
            binding,
            ori,
            stored_w: stored_size.0,
            stored_h: stored_size.1,
            disp_size,
            interior_luma_fp: [min_x_fp, min_y_fp, max_x_fp, max_y_fp],
            tap_luma_fp: [tap_min_x, tap_min_y, tap_max_x, tap_max_y],
            interior_chroma_fp: [cmin_x, cmin_y, cmax_x, cmax_y],
            full_width_wrap,
        }
    }

    /// Map camera-local normalized UV `[u, v] in [0, 1]^2` to stored luma pixel coords `(sx, sy)`.
    #[inline]
    pub(crate) fn local_uv_to_stored_px(&self, u: f64, v: f64) -> [f64; 2] {
        let mapped = self.binding.map_uv(u, v, self.disp_size);
        let mu = if self.full_width_wrap { u } else { mapped[0] };
        let (su, sv) = orient_uv(mu, mapped[1], self.ori);
        [
            su * f64::from(self.stored_w) - 0.5,
            sv * f64::from(self.stored_h) - 0.5,
        ]
    }
}

/// Map displayed stream UVs back to stored texture UVs.
#[inline]
pub(crate) fn orient_uv(u: f64, v: f64, ori: u32) -> (f64, f64) {
    match ori {
        1 => (1.0 - u, 1.0 - v),
        2 => (v, 1.0 - u),
        3 => (1.0 - v, u),
        _ => (u, v),
    }
}

/// Precomputed per-lens KB4 Lipschitz radial bound table for sound tile validity proofs.
///
/// Couples directly to `PreparedCamera.optics` (`NormalizedKb4`, SYNC_WITH `lens::kb4` and
/// `shaders/lens_mapping.wgsl`): adding another lens model requires updating `from_prepared`,
/// `kb4_cubic_err_px`, and `project_ray_with_theta` alongside `PreparedCamera`.
#[derive(Clone, Debug)]
pub(crate) struct FastCamera {
    pub cam: PreparedCamera,
    /// Conservative upper bound on `max(|D'(theta)|, |D(theta)/sin(theta)|)` per theta bin.
    lip_bins: [f64; LIPSCHITZ_BINS],
    inv_bin_step: f64,
}

impl FastCamera {
    fn from_prepared(cam: PreparedCamera) -> Self {
        let max_theta = cam.optics.max_theta;
        let mut lip_bins = [1.0f64; LIPSCHITZ_BINS];
        let step = if max_theta > 1e-6 {
            max_theta / LIPSCHITZ_BINS as f64
        } else {
            1.0
        };
        if max_theta > 1e-6 {
            for (b, slot) in lip_bins.iter_mut().enumerate() {
                let t0 = b as f64 * step;
                let mut max_l = 1.0_f64;
                for sub in 0..=16 {
                    let th = (t0 + step * (sub as f64 / 16.0)).min(max_theta);
                    let deriv = kb4::theta_d_prime(th, &cam.optics.scaled_distortion).abs();
                    let radial = if th < 1e-6 {
                        1.0
                    } else {
                        let s = th.sin();
                        if s.abs() < 1e-6 {
                            1e6
                        } else {
                            (kb4::theta_d(th, &cam.optics.scaled_distortion) / s).abs()
                        }
                    };
                    max_l = max_l.max(deriv).max(radial);
                }
                *slot = max_l * 1.05;
            }
        }
        Self {
            cam,
            lip_bins,
            inv_bin_step: if max_theta > 1e-6 {
                LIPSCHITZ_BINS as f64 / max_theta
            } else {
                0.0
            },
        }
    }

    #[inline]
    fn max_lipschitz(&self, theta_lo: f64, theta_hi: f64) -> f64 {
        if self.inv_bin_step == 0.0 {
            return 1e6;
        }
        let b0 = ((theta_lo.max(0.0) * self.inv_bin_step) as usize).min(LIPSCHITZ_BINS - 1);
        let b1 = ((theta_hi.max(0.0) * self.inv_bin_step) as usize).min(LIPSCHITZ_BINS - 1);
        let mut m = 0.0_f64;
        for &v in &self.lip_bins[b0..=b1] {
            m = m.max(v);
        }
        m
    }

    /// Conservative upper bound (in stored pixels) on the quadratic interpolation remainder
    /// induced by the KB4 distortion polynomial (`k1*theta^3 + ... + k4*theta^9`) over a
    /// geodesic disk of radius `delta_rad` around `center_th`.
    #[inline]
    fn kb4_cubic_err_px(&self, pm: &CameraPlaneMap, center_th: f64, delta_rad: f64) -> f64 {
        let optics = &self.cam.optics;
        let th_hi = (center_th + delta_rad).min(optics.max_theta).max(0.0);
        let t2 = th_hi * th_hi;
        let d = &optics.scaled_distortion;
        let d3_poly = (((504.0 * d[3].abs() * t2 + 210.0 * d[2].abs()) * t2 + 60.0 * d[1].abs())
            * t2)
            + 6.0 * d[0].abs();
        // `optics.fx`/`fy` are normalized to the displayed (post-orientation) dimensions.
        let f_px =
            (optics.fx * f64::from(pm.disp_size.0)).max(optics.fy * f64::from(pm.disp_size.1));
        0.25 * f_px * d3_poly * delta_rad * delta_rad * delta_rad
    }

    /// Fast forward projection using octant-reduced `atan` LUT + Horner KB4.
    #[inline]
    pub(crate) fn project_ray_with_theta(&self, ray_cam: Vector3<f64>) -> Option<([f64; 2], f64)> {
        let r2 = ray_cam.x * ray_cam.x + ray_cam.y * ray_cam.y;
        let n2 = r2 + ray_cam.z * ray_cam.z;
        if !n2.is_finite() || n2 <= 1e-24 {
            return None;
        }
        let r_xy = r2.sqrt();
        let theta = fast_atan2_pos(r_xy, -ray_cam.z);
        let optics: &NormalizedKb4 = &self.cam.optics;
        if theta > optics.max_theta {
            return None;
        }
        let scale = if r_xy < 1e-12 {
            0.0
        } else {
            let t2 = theta * theta;
            let d = &optics.scaled_distortion;
            let poly = (((d[3] * t2 + d[2]) * t2 + d[1]) * t2 + d[0]) * t2 + 1.0;
            (theta * poly) / r_xy
        };
        let u = optics.cx + optics.fx * ray_cam.x * scale;
        let v = optics.cy - optics.fy * ray_cam.y * scale;
        if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
            Some(([u, v], theta))
        } else {
            None
        }
    }

    /// Unconstrained off-axis angle `theta` for Voronoi competitor exclusion.
    #[inline]
    pub(crate) fn unconstrained_theta(&self, ray_world: Vector3<f64>) -> f64 {
        let rc = self.cam.r_world_to_cam * ray_world;
        let r_xy = (rc.x * rc.x + rc.y * rc.y).sqrt();
        fast_atan2_pos(r_xy, -rc.z)
    }
}

/// Prepared fast camera rig with octant-LUT projection, Lipschitz bounds, and exact fallback rig.
#[derive(Clone, Debug)]
pub(crate) struct FastRig {
    pub cameras: Vec<FastCamera>,
    pub blend_width_rad: f64,
    /// Exact `PreparedRig` used by `ExactPixel` fallback so ownership and projection match the oracle.
    pub exact: PreparedRig,
}

impl FastRig {
    pub(crate) fn from_rig(rig: &CameraRig, lenses: &[Lens], framing: &Framing) -> Self {
        let prep: PreparedRig = rig.prepare(lenses, framing);
        Self {
            cameras: prep
                .cameras
                .iter()
                .cloned()
                .map(FastCamera::from_prepared)
                .collect(),
            blend_width_rad: prep.blend_width_rad,
            exact: prep,
        }
    }

    /// Evaluate weighted angular Voronoi ownership using the fast octant-reduced `atan` LUT.
    #[inline]
    pub(crate) fn eval_ray(&self, ray_world: Vector3<f64>) -> RigEval {
        let n2 = ray_world.norm_squared();
        if !n2.is_finite() || n2 <= 1e-24 {
            return RigEval::Uncovered;
        }
        let ray_world = ray_world / n2.sqrt();

        let mut best_scores = [f64::INFINITY; MAX_GPU_CAMERAS];
        let mut best_samples = [RigSample::EMPTY; MAX_GPU_CAMERAS];
        let mut valid_count = 0usize;

        for fcam in &self.cameras {
            let ray_cam = fcam.cam.r_world_to_cam * ray_world;
            let Some((uv, theta)) = fcam.project_ray_with_theta(ray_cam) else {
                continue;
            };
            let score = theta - fcam.cam.seam_bias_rad;
            let sample = RigSample {
                camera: fcam.cam.index,
                uv,
                weight: 1.0,
            };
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

    #[inline]
    pub(crate) fn project_camera_with_theta(
        &self,
        camera: usize,
        ray_world: Vector3<f64>,
    ) -> Option<([f64; 2], f64)> {
        let fcam = self.cameras.get(camera)?;
        fcam.project_ray_with_theta(fcam.cam.r_world_to_cam * ray_world)
    }

    /// Evaluate smoothstep weight for `cam1` given signed score difference `delta = score1 - score0`.
    ///
    /// Matches `PreparedRig::eval_ray`'s 2-camera normalized smoothstep identically.
    #[inline]
    pub(crate) fn smoothstep_weight1(&self, delta: f64) -> f64 {
        let bw = self.blend_width_rad;
        if bw <= 1e-6 {
            return if delta < 0.0 { 1.0 } else { 0.0 };
        }
        if delta >= bw {
            return 0.0;
        }
        if delta <= -bw {
            return 1.0;
        }
        let d = delta.abs();
        let t = (1.0 - d / bw).clamp(0.0, 1.0);
        let raw_loser = t * t * (3.0 - 2.0 * t);
        let w_loser = raw_loser / (1.0 + raw_loser);
        if delta >= 0.0 { w_loser } else { 1.0 - w_loser }
    }
}

/// Boxed payload for 2-camera Voronoi seam tiles so `TileLeaf` stays compact (`<= 168` bytes).
#[derive(Clone, Debug)]
pub(crate) struct Seam2Tile {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
    pub cam0: u16,
    pub cam1: u16,
    pub rgss: bool,
    pub stencil_px0: [[f64; 2]; 9],
    pub stencil_px1: [[f64; 2]; 9],
    /// `score(cam1) - score(cam0)` at the 9 stencil knots.
    pub stencil_delta: [f64; 9],
}

/// Classification and pre-mapped 3×3 quadratic stencil of one output leaf tile (`<= 16×16`).
#[derive(Clone, Debug)]
pub(crate) enum TileLeaf {
    /// Completely outside all cameras; fill with black (`Y = black_y, U = 128, V = 128`).
    Uncovered { x0: u32, y0: u32, w: u32, h: u32 },
    /// Proven single camera across the entire tile; `stencil_px` holds 9 stored-pixel `(sx, sy)`.
    SingleCam {
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        camera: u16,
        rgss: bool,
        stencil_px: [[f64; 2]; 9],
    },
    /// Proven 2-camera Voronoi seam (`blend_width > 1e-6`, all other cameras excluded).
    Seam2(Box<Seam2Tile>),
    /// Uncertain, hard-cut, 3/4-way junction, boundary, pole, or 360° wrap tile: exact per-pixel.
    ExactPixel { x0: u32, y0: u32, w: u32, h: u32 },
}

/// Prepared geometry context shared across all worker stripes for one frame.
pub(crate) struct FrameGeometry<'a> {
    pub viewport: ViewportSize,
    pub delivery_w: u32,
    pub delivery_h: u32,
    pub prep_chart: PreparedMap,
    pub is_perspective: bool,
    pub fast_realtime: bool,
    pub plane_maps: Vec<CameraPlaneMap>,
    pub kind: GeometryKind<'a>,
}

pub(crate) enum GeometryKind<'a> {
    Rig(&'a FastRig),
    Mono {
        prep_in: PreparedMap,
        r_w2s: nalgebra::Matrix3<f64>,
        wraps_360: bool,
        full_width_wrap: bool,
    },
}

impl<'a> FrameGeometry<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        calib: &Calibration,
        fast_rig: Option<&'a FastRig>,
        viewport: ViewportSize,
        delivery_dims: (u32, u32),
        chart: SphericalMap,
        layout: &StreamLayout,
        orientations: &[u32],
        fast_realtime: bool,
    ) -> Option<Self> {
        let prep_chart = chart.prepare(f64::from(viewport.width) / f64::from(viewport.height))?;
        let mut plane_maps: Vec<CameraPlaneMap> = layout
            .cameras
            .iter()
            .map(|&binding| {
                let ori = orientations.get(binding.stream).copied().unwrap_or(0);
                CameraPlaneMap::new(binding, layout.stream_sizes[binding.stream], ori, false)
            })
            .collect();
        let kind = match &calib.projection {
            Projection::CameraRig(_) => GeometryKind::Rig(fast_rig?),
            _ => {
                let in_map = calib.projection.mono_map()?;
                let prep_in = in_map.prepare(1.0)?;
                let r_w2s = framing_world_to_rig(&calib.framing);
                let pm = plane_maps[0];
                let (u_scale, _) = pm.binding.uv_scale_f64(pm.disp_size);
                let wraps_360 = prep_in.wraps_360();
                let full_width_wrap = wraps_360 && u_scale >= 1.0 - 1e-6;
                if full_width_wrap {
                    plane_maps[0] = CameraPlaneMap::new(
                        pm.binding,
                        layout.stream_sizes[pm.binding.stream],
                        pm.ori,
                        true,
                    );
                }
                GeometryKind::Mono {
                    prep_in,
                    r_w2s,
                    wraps_360,
                    full_width_wrap,
                }
            }
        };
        Some(Self {
            viewport,
            delivery_w: delivery_dims.0,
            delivery_h: delivery_dims.1,
            prep_chart,
            is_perspective: matches!(chart, SphericalMap::Perspective(_)),
            fast_realtime,
            plane_maps,
            kind,
        })
    }

    /// Map floating-point pixel coordinates `(fx, fy)` to NDC (`pixel_ndc` generalized to knots).
    #[inline]
    pub(crate) fn ndc_at(&self, fx: f64, fy: f64) -> [f64; 2] {
        [
            2.0 * (fx + 0.5) / f64::from(self.viewport.width) - 1.0,
            1.0 - 2.0 * (fy + 0.5) / f64::from(self.viewport.height),
        ]
    }

    #[inline]
    pub(crate) fn ray_at(&self, fx: f64, fy: f64) -> Option<Vector3<f64>> {
        self.prep_chart.ndc_to_ray(self.ndc_at(fx, fy))
    }

    /// Plan all leaf tiles covering one horizontal stripe `[y0..y0+sh]` (height `<= 16`).
    pub(crate) fn plan_stripe(&self, y0: u32, sh: u32, out: &mut Vec<TileLeaf>) {
        out.clear();
        if self.delivery_w == 0 || sh == 0 {
            return;
        }
        if sh <= 2 {
            let mut x0 = 0u32;
            while x0 < self.delivery_w {
                let w = (self.delivery_w - x0).min(TILE_SIZE);
                out.push(TileLeaf::ExactPixel { x0, y0, w, h: sh });
                x0 += w;
            }
            return;
        }

        let y_end = y0 + sh;
        let fy0 = f64::from(y0);
        let fy1 = f64::from(y_end - 1);
        let fym = 0.5 * (fy0 + fy1);

        // Coarse-to-fine pre-classification on `64×sh` super-tiles: smooth `Uncovered` and
        // `SingleCam` regions pass with 4× fewer `eval_knot` calls, while seams, borders, and
        // high-curvature regions fall back to `16×sh` tiles reusing the coarse knots already evaluated.
        // Streaming `left -> right` carries shared boundary columns with zero heap allocations.
        let eval_col = |fx: f64| {
            (
                self.eval_knot(fx, fy0),
                self.eval_knot(fx, fym),
                self.eval_knot(fx, fy1),
            )
        };
        let n_super = self.delivery_w.div_ceil(SUPER_TILE_W) as usize;
        let mut left = eval_col(0.0);

        for st in 0..n_super {
            let sx0 = (st as u32) * SUPER_TILE_W;
            let sw = (self.delivery_w - sx0).min(SUPER_TILE_W);
            let fx1 = f64::from(sx0 + sw);
            let fxm = 0.5 * (f64::from(sx0) + fx1);
            let mid = eval_col(fxm);
            let right = eval_col(fx1);
            let super_stencil = [
                left.0, mid.0, right.0, left.1, mid.1, right.1, left.2, mid.2, right.2,
            ];
            let prev_left = left;
            left = right;

            if sw <= TILE_SIZE {
                self.classify_or_subdivide(sx0, y0, sw, sh, Some(super_stencil), out);
                continue;
            }

            if let Some(leaf) = self.try_classify_tile(sx0, y0, sw, sh, &super_stencil) {
                match leaf {
                    TileLeaf::Uncovered { .. } => {
                        out.push(leaf);
                        continue;
                    }
                    TileLeaf::SingleCam {
                        camera, stencil_px, ..
                    } => {
                        // Algebraically split the accepted `sw×sh` quadratic stencil into exact
                        // `<= TILE_SIZE`-wide sub-tiles without re-evaluating any camera rays.
                        let pm = &self.plane_maps[camera as usize];
                        let inv_sw = 1.0 / f64::from(sw);
                        let mut sub_leaves = [const { None }; 4];
                        let mut n_sub = 0usize;
                        let mut ok = true;
                        let mut dx = 0u32;
                        while dx < sw {
                            let tw = (sw - dx).min(TILE_SIZE);
                            let t0 = f64::from(dx) * inv_sw;
                            let t1 = f64::from(dx + tw) * inv_sw;
                            let sub_stencil = subdivide_quad_stencil_x(&stencil_px, t0, t1);
                            // Evaluate each child independently: a biquadratic's vertical derivative
                            // is quadratic in `t`, so an interior child boundary can exceed the
                            // RGSS threshold even when parent knots stay below it.
                            let sub_rgss =
                                !self.fast_realtime && stencil_needs_rgss(&sub_stencil, tw, sh);
                            if sub_rgss && !rgss_taps_stay_strictly_inside(pm, &sub_stencil, tw, sh)
                            {
                                ok = false;
                                break;
                            }
                            sub_leaves[n_sub] = Some(TileLeaf::SingleCam {
                                x0: sx0 + dx,
                                y0,
                                w: tw,
                                h: sh,
                                camera,
                                rgss: sub_rgss,
                                stencil_px: sub_stencil,
                            });
                            n_sub += 1;
                            dx += tw;
                        }
                        if ok {
                            for sub in sub_leaves.into_iter().take(n_sub).flatten() {
                                out.push(sub);
                            }
                            continue;
                        }
                    }
                    TileLeaf::Seam2(_) | TileLeaf::ExactPixel { .. } => {}
                }
            }

            // Coarse classification did not certify the full super-tile: fall back to `TILE_SIZE`
            // tiles while reusing the left, midpoint (if aligned), and right coarse knots.
            let n_sub_tiles = sw.div_ceil(TILE_SIZE) as usize;
            let klen = n_sub_tiles * 2 + 1;
            let mut row0 = [KnotEval::Invalid; 9];
            let mut rowm = [KnotEval::Invalid; 9];
            let mut row1 = [KnotEval::Invalid; 9];
            let mut kxs = [0.0_f64; 9];
            kxs[0] = f64::from(sx0);
            for t in 0..n_sub_tiles {
                let tx0 = sx0 + (t as u32) * TILE_SIZE;
                let tw = (sx0 + sw - tx0).min(TILE_SIZE);
                let x0 = f64::from(tx0);
                let x1 = f64::from(tx0 + tw);
                kxs[t * 2 + 1] = 0.5 * (x0 + x1);
                kxs[t * 2 + 2] = x1;
            }
            for k in 0..klen {
                let col = if k == 0 {
                    prev_left
                } else if k == klen - 1 {
                    right
                } else if kxs[k] == fxm {
                    mid
                } else {
                    eval_col(kxs[k])
                };
                row0[k] = col.0;
                rowm[k] = col.1;
                row1[k] = col.2;
            }
            for t in 0..n_sub_tiles {
                let tx0 = sx0 + (t as u32) * TILE_SIZE;
                let tw = (sx0 + sw - tx0).min(TILE_SIZE);
                let b = t * 2;
                let stencil = [
                    row0[b],
                    row0[b + 1],
                    row0[b + 2],
                    rowm[b],
                    rowm[b + 1],
                    rowm[b + 2],
                    row1[b],
                    row1[b + 1],
                    row1[b + 2],
                ];
                self.classify_or_subdivide(tx0, y0, tw, sh, Some(stencil), out);
            }
        }
    }

    #[inline]
    fn eval_knot(&self, fx: f64, fy: f64) -> KnotEval {
        let Some(ray) = self.ray_at(fx, fy) else {
            return KnotEval::Invalid;
        };
        match &self.kind {
            GeometryKind::Rig(rig) => KnotEval::Rig {
                ray,
                eval: rig.eval_ray(ray),
            },
            GeometryKind::Mono { prep_in, r_w2s, .. } => {
                let ray_s = *r_w2s * ray;
                KnotEval::Mono {
                    ray,
                    ray_s_y: ray_s.y,
                    uv: prep_in.ray_to_uv(ray_s),
                }
            }
        }
    }

    fn classify_or_subdivide(
        &self,
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        precomputed: Option<[KnotEval; 9]>,
        out: &mut Vec<TileLeaf>,
    ) {
        if w == 0 || h == 0 {
            return;
        }
        // Very small tiles go straight to exact per-pixel (cheaper than 9 stencil knots!).
        if w <= 2 || h <= 2 {
            out.push(TileLeaf::ExactPixel { x0, y0, w, h });
            return;
        }

        let fx0 = f64::from(x0);
        let fx1 = f64::from(x0 + w);
        let fxm = 0.5 * (fx0 + fx1);
        let fy0 = f64::from(y0);
        let fy1 = f64::from(y0 + h - 1);
        let fym = 0.5 * (fy0 + fy1);

        let stencil = precomputed.unwrap_or_else(|| {
            [
                self.eval_knot(fx0, fy0),
                self.eval_knot(fxm, fy0),
                self.eval_knot(fx1, fy0),
                self.eval_knot(fx0, fym),
                self.eval_knot(fxm, fym),
                self.eval_knot(fx1, fym),
                self.eval_knot(fx0, fy1),
                self.eval_knot(fxm, fy1),
                self.eval_knot(fx1, fy1),
            ]
        });

        if let Some(leaf) = self.try_classify_tile(x0, y0, w, h, &stencil) {
            out.push(leaf);
            return;
        }

        // Subdivide uncertain or high-curvature tiles down to 4×4, then fall back to exact pixel.
        if w > 4 || h > 4 {
            let hw = if w > 4 { (w / 2) & !1 } else { w };
            let hh = if h > 4 { (h / 2) & !1 } else { h };
            let hw = hw.max(2).min(w);
            let hh = hh.max(2).min(h);
            self.classify_or_subdivide(x0, y0, hw, hh, None, out);
            if hw < w {
                self.classify_or_subdivide(x0 + hw, y0, w - hw, hh, None, out);
            }
            if hh < h {
                self.classify_or_subdivide(x0, y0 + hh, hw, h - hh, None, out);
                if hw < w {
                    self.classify_or_subdivide(x0 + hw, y0 + hh, w - hw, h - hh, None, out);
                }
            }
        } else {
            out.push(TileLeaf::ExactPixel { x0, y0, w, h });
        }
    }

    fn try_classify_tile(
        &self,
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        stencil: &[KnotEval; 9],
    ) -> Option<TileLeaf> {
        match &self.kind {
            GeometryKind::Rig(rig) => self.try_classify_rig_tile(rig, x0, y0, w, h, stencil),
            GeometryKind::Mono {
                prep_in,
                r_w2s,
                wraps_360,
                ..
            } => self.try_classify_mono_tile(prep_in, r_w2s, *wraps_360, x0, y0, w, h, stencil),
        }
    }

    fn conservative_angular_radius(&self, rays: &[Vector3<f64>; 9]) -> Option<f64> {
        let center = rays[4];
        let mut min_dot = 1.0_f64;
        for (i, r) in rays.iter().enumerate() {
            if i != 4 {
                min_dot = min_dot.min(center.dot(r));
            }
        }
        if !min_dot.is_finite() || min_dot < 0.96 {
            // > ~16 deg half-radius: too wide for a single quadratic tile, force subdivision.
            return None;
        }
        let max_angle = min_dot.clamp(-1.0, 1.0).acos();
        let safety = if self.is_perspective { 1.02 } else { 1.25 };
        Some(max_angle * safety + 1e-4)
    }

    fn try_classify_rig_tile(
        &self,
        rig: &FastRig,
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        stencil: &[KnotEval; 9],
    ) -> Option<TileLeaf> {
        let mut rays = [Vector3::zeros(); 9];
        let mut evals = [RigEval::Uncovered; 9];
        for i in 0..9 {
            match stencil[i] {
                KnotEval::Rig { ray, eval } => {
                    rays[i] = ray;
                    evals[i] = eval;
                }
                _ => return None,
            }
        }
        let delta_rad = self.conservative_angular_radius(&rays)?;
        let center_ray = rays[4];

        // 1. Check Uncovered: all 9 knots uncovered AND every camera stays outside valid domain.
        if evals.iter().all(|e| matches!(e, RigEval::Uncovered)) {
            let mut all_proven_outside = true;
            for fcam in &rig.cameras {
                let rc = fcam.cam.r_world_to_cam * center_ray;
                let r_xy = (rc.x * rc.x + rc.y * rc.y).sqrt();
                let th = fast_atan2_pos(r_xy, -rc.z);
                if th <= fcam.cam.optics.max_theta + delta_rad {
                    // Check if projected UV (even if outside [0,1]) is far enough outside.
                    if let Some((uv, _)) = fcam.project_ray_with_theta(rc) {
                        let _ = uv;
                        all_proven_outside = false;
                        break;
                    }
                    // If `th <= max_theta`, compute unconstrained UV distance to [0, 1]^2.
                    if th <= fcam.cam.optics.max_theta {
                        let lip = fcam.max_lipschitz(th - delta_rad, th + delta_rad);
                        let margin_u = fcam.cam.optics.fx * lip * delta_rad + 0.01;
                        let margin_v = fcam.cam.optics.fy * lip * delta_rad + 0.01;
                        let t2 = th * th;
                        let d = &fcam.cam.optics.scaled_distortion;
                        let poly = (((d[3] * t2 + d[2]) * t2 + d[1]) * t2 + d[0]) * t2 + 1.0;
                        let scale = if r_xy < 1e-12 {
                            0.0
                        } else {
                            (th * poly) / r_xy
                        };
                        let u = fcam.cam.optics.cx + fcam.cam.optics.fx * rc.x * scale;
                        let v = fcam.cam.optics.cy - fcam.cam.optics.fy * rc.y * scale;
                        let outside = u < -margin_u
                            || u > 1.0 + margin_u
                            || v < -margin_v
                            || v > 1.0 + margin_v;
                        if !outside {
                            all_proven_outside = false;
                            break;
                        }
                    } else {
                        all_proven_outside = false;
                        break;
                    }
                }
            }
            if all_proven_outside {
                return Some(TileLeaf::Uncovered { x0, y0, w, h });
            }
            return None;
        }

        // 2. Check SingleCam: all 9 knots are `Single(c)` for the same camera `c`.
        if let RigEval::Single(first) = evals[0] {
            let cam_idx = first.camera;
            let all_same = evals
                .iter()
                .all(|e| matches!(e, RigEval::Single(s) if s.camera == cam_idx));
            if all_same {
                let fcam = &rig.cameras[cam_idx];
                let (center_uv, center_th) = rig.project_camera_with_theta(cam_idx, center_ray)?;
                if center_th + delta_rad > fcam.cam.optics.max_theta {
                    return None;
                }
                let lip = fcam.max_lipschitz(center_th - delta_rad, center_th + delta_rad);
                let du = fcam.cam.optics.fx * lip * delta_rad + 1e-4;
                let dv = fcam.cam.optics.fy * lip * delta_rad + 1e-4;
                if center_uv[0] < du
                    || center_uv[0] > 1.0 - du
                    || center_uv[1] < dv
                    || center_uv[1] > 1.0 - dv
                {
                    return None;
                }
                // Unconstrained competitor Voronoi exclusion across ALL other cameras.
                let score_c = center_th - fcam.cam.seam_bias_rad;
                let required_gap = rig.blend_width_rad + 2.0 * delta_rad + 1e-5;
                for other in &rig.cameras {
                    if other.cam.index == cam_idx {
                        continue;
                    }
                    let score_j = other.unconstrained_theta(center_ray) - other.cam.seam_bias_rad;
                    if score_j - score_c <= required_gap {
                        return None;
                    }
                }

                let pm = &self.plane_maps[cam_idx];
                let mut stencil_px = [[0.0; 2]; 9];
                for i in 0..9 {
                    let RigEval::Single(s) = evals[i] else {
                        unreachable!()
                    };
                    stencil_px[i] = pm.local_uv_to_stored_px(s.uv[0], s.uv[1]);
                }
                let force_probe = fcam.kb4_cubic_err_px(pm, center_th, delta_rad) > 0.005;
                if !self.check_quadratic_accuracy(
                    &stencil_px,
                    x0,
                    y0,
                    w,
                    h,
                    delta_rad,
                    force_probe,
                    |fx, fy| {
                        let r = self.ray_at(fx, fy)?;
                        let (uv, _) = rig.project_camera_with_theta(cam_idx, r)?;
                        Some(pm.local_uv_to_stored_px(uv[0], uv[1]))
                    },
                ) {
                    return None;
                }
                let rgss = !self.fast_realtime && stencil_needs_rgss(&stencil_px, w, h);
                if rgss && !rgss_taps_stay_strictly_inside(pm, &stencil_px, w, h) {
                    return None;
                }
                return Some(TileLeaf::SingleCam {
                    x0,
                    y0,
                    w,
                    h,
                    camera: cam_idx as u16,
                    rgss,
                    stencil_px,
                });
            }
        }

        // 3. Check Seam2: smooth Voronoi overlap (`blend_width > 1e-6`) with at most 2 cameras
        //    participating across the tile, both valid everywhere, and all other cameras excluded.
        //    Keep seams `<= TILE_SIZE` wide so coarse super-tiles always refine around seams.
        if w <= TILE_SIZE && rig.blend_width_rad > 1e-6 {
            let mut pair: Option<(usize, usize)> = None;
            for e in &evals {
                match *e {
                    RigEval::Blend { samples, count: 2 } => {
                        let (a, b) = (
                            samples[0].camera.min(samples[1].camera),
                            samples[0].camera.max(samples[1].camera),
                        );
                        match pair {
                            None => pair = Some((a, b)),
                            Some(p) if p != (a, b) => return None,
                            _ => {}
                        }
                    }
                    RigEval::Single(s) => {
                        if let Some((a, b)) = pair
                            && s.camera != a
                            && s.camera != b
                        {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            if let Some((c0, c1)) = pair {
                // Verify both cameras are strictly valid across the tile and all others are excluded.
                let (uv0_c, th0_c) = rig.project_camera_with_theta(c0, center_ray)?;
                let (uv1_c, th1_c) = rig.project_camera_with_theta(c1, center_ray)?;
                for (cid, uvc, thc) in [(c0, uv0_c, th0_c), (c1, uv1_c, th1_c)] {
                    let fcam = &rig.cameras[cid];
                    if thc + delta_rad > fcam.cam.optics.max_theta {
                        return None;
                    }
                    let lip = fcam.max_lipschitz(thc - delta_rad, thc + delta_rad);
                    let du = fcam.cam.optics.fx * lip * delta_rad + 1e-4;
                    let dv = fcam.cam.optics.fy * lip * delta_rad + 1e-4;
                    if uvc[0] < du || uvc[0] > 1.0 - du || uvc[1] < dv || uvc[1] > 1.0 - dv {
                        return None;
                    }
                }
                let score0_c = th0_c - rig.cameras[c0].cam.seam_bias_rad;
                let score1_c = th1_c - rig.cameras[c1].cam.seam_bias_rad;
                let min_pair_score = score0_c.min(score1_c);
                let required_gap = rig.blend_width_rad + 2.0 * delta_rad + 1e-5;
                for other in &rig.cameras {
                    if other.cam.index == c0 || other.cam.index == c1 {
                        continue;
                    }
                    let score_j = other.unconstrained_theta(center_ray) - other.cam.seam_bias_rad;
                    if score_j - min_pair_score <= required_gap {
                        return None;
                    }
                }

                // Guard against cone singularities near either camera's optical axis where
                // `theta` has a non-smooth kink and quadratic score interpolation loses accuracy.
                if th0_c < 2.0 * delta_rad || th1_c < 2.0 * delta_rad {
                    return None;
                }

                let pm0 = &self.plane_maps[c0];
                let pm1 = &self.plane_maps[c1];
                let mut spx0 = [[0.0; 2]; 9];
                let mut spx1 = [[0.0; 2]; 9];
                let mut sdelta = [0.0; 9];
                for i in 0..9 {
                    let (u0, t0) = rig.project_camera_with_theta(c0, rays[i])?;
                    let (u1, t1) = rig.project_camera_with_theta(c1, rays[i])?;
                    spx0[i] = pm0.local_uv_to_stored_px(u0[0], u0[1]);
                    spx1[i] = pm1.local_uv_to_stored_px(u1[0], u1[1]);
                    sdelta[i] = (t1 - rig.cameras[c1].cam.seam_bias_rad)
                        - (t0 - rig.cameras[c0].cam.seam_bias_rad);
                }
                // Very narrow or hard seams (< 1e-4 rad) are only ~1 px wide; use exact evaluation.
                if rig.blend_width_rad < 1e-4 {
                    return None;
                }
                // Verify horizontal and vertical quarter-point residuals of `sdelta` relative to
                // `blend_width_rad` so narrow biased seams keep accurate blend weights.
                let tol_delta = 0.01 * rig.blend_width_rad;
                let bias0 = rig.cameras[c0].cam.seam_bias_rad;
                let bias1 = rig.cameras[c1].cam.seam_bias_rad;
                let exact_delta = |fx: f64, fy: f64| -> Option<f64> {
                    let r = self.ray_at(fx, fy)?;
                    let (_, t0) = rig.project_camera_with_theta(c0, r)?;
                    let (_, t1) = rig.project_camera_with_theta(c1, r)?;
                    Some((t1 - bias1) - (t0 - bias0))
                };
                let hd_exact = exact_delta(
                    f64::from(x0) + 0.25 * f64::from(w),
                    f64::from(y0) + 0.5 * f64::from(h - 1),
                )?;
                let hd_quad = 0.375 * sdelta[3] + 0.75 * sdelta[4] - 0.125 * sdelta[5];
                if (hd_quad - hd_exact).abs() > tol_delta {
                    return None;
                }
                let vd_exact = exact_delta(
                    f64::from(x0) + 0.5 * f64::from(w),
                    f64::from(y0) + 0.25 * f64::from(h - 1),
                )?;
                let vd_quad = 0.375 * sdelta[1] + 0.75 * sdelta[4] - 0.125 * sdelta[7];
                if (vd_quad - vd_exact).abs() > tol_delta {
                    return None;
                }
                let force_probe0 = rig.cameras[c0].kb4_cubic_err_px(pm0, th0_c, delta_rad) > 0.005;
                let force_probe1 = rig.cameras[c1].kb4_cubic_err_px(pm1, th1_c, delta_rad) > 0.005;
                if !self.check_quadratic_accuracy(
                    &spx0,
                    x0,
                    y0,
                    w,
                    h,
                    delta_rad,
                    force_probe0,
                    |fx, fy| {
                        let r = self.ray_at(fx, fy)?;
                        let (uv, _) = rig.project_camera_with_theta(c0, r)?;
                        Some(pm0.local_uv_to_stored_px(uv[0], uv[1]))
                    },
                ) || !self.check_quadratic_accuracy(
                    &spx1,
                    x0,
                    y0,
                    w,
                    h,
                    delta_rad,
                    force_probe1,
                    |fx, fy| {
                        let r = self.ray_at(fx, fy)?;
                        let (uv, _) = rig.project_camera_with_theta(c1, r)?;
                        Some(pm1.local_uv_to_stored_px(uv[0], uv[1]))
                    },
                ) {
                    return None;
                }
                let rgss = !self.fast_realtime
                    && (stencil_needs_rgss(&spx0, w, h) || stencil_needs_rgss(&spx1, w, h));
                if rgss
                    && (!rgss_taps_stay_strictly_inside(pm0, &spx0, w, h)
                        || !rgss_taps_stay_strictly_inside(pm1, &spx1, w, h))
                {
                    return None;
                }
                return Some(TileLeaf::Seam2(Box::new(Seam2Tile {
                    x0,
                    y0,
                    w,
                    h,
                    cam0: c0 as u16,
                    cam1: c1 as u16,
                    rgss,
                    stencil_px0: spx0,
                    stencil_px1: spx1,
                    stencil_delta: sdelta,
                })));
            }
        }

        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_classify_mono_tile(
        &self,
        prep_in: &PreparedMap,
        r_w2s: &nalgebra::Matrix3<f64>,
        wraps_360: bool,
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        stencil: &[KnotEval; 9],
    ) -> Option<TileLeaf> {
        let mut rays = [Vector3::zeros(); 9];
        let mut uvs = [None; 9];
        let mut max_abs_y = 0.0_f64;
        for i in 0..9 {
            match stencil[i] {
                KnotEval::Mono { ray, ray_s_y, uv } => {
                    rays[i] = ray;
                    uvs[i] = uv;
                    max_abs_y = max_abs_y.max(ray_s_y.abs());
                }
                _ => return None,
            }
        }
        let delta_rad = self.conservative_angular_radius(&rays)?;

        // Guard poles where longitude varies rapidly.
        if max_abs_y > 0.92 {
            return None;
        }

        if uvs.iter().all(Option::is_none) {
            let center_s = *r_w2s * rays[4];
            return mono_tile_proven_uncovered(prep_in, center_s, delta_rad)
                .then_some(TileLeaf::Uncovered { x0, y0, w, h });
        }

        let mut local_uvs = [[0.0; 2]; 9];
        for i in 0..9 {
            local_uvs[i] = uvs[i]?;
        }

        // Guard 360° antimeridian wrap and tile UV boundaries.
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for [u, v] in local_uvs {
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
        if wraps_360 && (u_max - u_min > 0.25 || u_min < 0.02 || u_max > 0.98) {
            return None;
        }
        // Keep a safe interior margin from mono surface edges so boundary cuts stay exact.
        let edge_margin = (delta_rad * 0.5).max(0.01);
        if (!wraps_360 && (u_min < edge_margin || u_max > 1.0 - edge_margin))
            || v_min < edge_margin
            || v_max > 1.0 - edge_margin
        {
            return None;
        }

        let pm = &self.plane_maps[0];
        let mut stencil_px = [[0.0; 2]; 9];
        for i in 0..9 {
            stencil_px[i] = pm.local_uv_to_stored_px(local_uvs[i][0], local_uvs[i][1]);
        }
        if !self.check_quadratic_accuracy(&stencil_px, x0, y0, w, h, delta_rad, false, |fx, fy| {
            let r = self.ray_at(fx, fy)?;
            let uv = prep_in.ray_to_uv(*r_w2s * r)?;
            Some(pm.local_uv_to_stored_px(uv[0], uv[1]))
        }) {
            return None;
        }
        let rgss = !self.fast_realtime && stencil_needs_rgss(&stencil_px, w, h);
        if rgss && !rgss_taps_stay_strictly_inside(pm, &stencil_px, w, h) {
            return None;
        }
        Some(TileLeaf::SingleCam {
            x0,
            y0,
            w,
            h,
            camera: 0,
            rgss,
            stencil_px,
        })
    }

    /// Check quadratic sagitta and (for wide angular spans) a quarter-point residual probe.
    ///
    /// Catches high curvature AND symmetric inflection counterexamples (like central
    /// Perspective->Cylinder `atan(kx)` where midpoint residual vanishes).
    #[allow(clippy::too_many_arguments)]
    fn check_quadratic_accuracy(
        &self,
        s: &[[f64; 2]; 9],
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        delta_rad: f64,
        force_probe: bool,
        exact_px: impl Fn(f64, f64) -> Option<[f64; 2]>,
    ) -> bool {
        // Compute approximate source-pixels-per-output-pixel scale so tolerances are scale-invariant
        // (e.g. 5.3K -> 1440p minification has ~2.5x larger stored-pixel deltas than 1080p -> 1440p).
        let inv_w = 1.0 / f64::from(w.max(1));
        let inv_h = 1.0 / f64::from((h - 1).max(1));
        let dx_m = (s[5][0] - s[3][0]).hypot(s[5][1] - s[3][1]) * inv_w;
        let dy_m = (s[7][0] - s[1][0]).hypot(s[7][1] - s[1][1]) * inv_h;
        let src_scale = dx_m.max(dy_m).max(1.0);

        // Check horizontal and vertical second-difference sagitta across all 3 rows and 3 cols.
        // Note: a quadratic fits any second derivative exactly; error comes from the 3rd derivative
        // verified by the quarter-point residual below.
        let mut max_sagitta = 0.0_f64;
        for r in 0..3 {
            let i = r * 3;
            max_sagitta = max_sagitta
                .max((s[i][0] - 2.0 * s[i + 1][0] + s[i + 2][0]).abs())
                .max((s[i][1] - 2.0 * s[i + 1][1] + s[i + 2][1]).abs());
        }
        for c in 0..3 {
            max_sagitta = max_sagitta
                .max((s[c][0] - 2.0 * s[c + 3][0] + s[c + 6][0]).abs())
                .max((s[c][1] - 2.0 * s[c + 3][1] + s[c + 6][1]).abs());
        }
        if max_sagitta > 16.0 * src_scale {
            return false;
        }

        // Quarter- and eighth-point residual check when the tile is wider than a base tile,
        // KB4 distortion cubic remainder exceeds sub-pixel threshold, angular span is wide,
        // or curvature is noticeable (catching horizontal, vertical, and diagonal error,
        // including narrow distorted KB4 tiles with zero sagitta and higher-order odd terms).
        if force_probe
            || w > TILE_SIZE
            || delta_rad > 0.02
            || max_sagitta > 0.25 * src_scale
            || src_scale * f64::from(w.max(h)) * delta_rad * delta_rad > 0.005
        {
            // Strict 0.005 stored-pixel residual ceiling keeps single-axis full-contrast
            // bilinear error within ~1.28 codes at probed sample points.
            let tol = 0.005_f64;
            let fw = f64::from(w);
            let fh = f64::from(h - 1);
            let probe_ok = |tx: f64, ty: f64| -> bool {
                let Some(exact) = exact_px(f64::from(x0) + tx * fw, f64::from(y0) + ty * fh) else {
                    return false;
                };
                let r0x = eval_quad_1d(s[0][0], s[3][0], s[6][0], ty);
                let rmx = eval_quad_1d(s[1][0], s[4][0], s[7][0], ty);
                let r1x = eval_quad_1d(s[2][0], s[5][0], s[8][0], ty);
                let r0y = eval_quad_1d(s[0][1], s[3][1], s[6][1], ty);
                let rmy = eval_quad_1d(s[1][1], s[4][1], s[7][1], ty);
                let r1y = eval_quad_1d(s[2][1], s[5][1], s[8][1], ty);
                let qx = eval_quad_1d(r0x, rmx, r1x, tx);
                let qy = eval_quad_1d(r0y, rmy, r1y, tx);
                (qx - exact[0]).abs() <= tol && (qy - exact[1]).abs() <= tol
            };
            for (tx, ty) in [
                (0.25, 0.5),
                (0.5, 0.25),
                (0.25, 0.25),
                (0.75, 0.25),
                (0.25, 0.75),
                (0.75, 0.75),
                (0.125, 0.5),
                (0.375, 0.5),
                (0.625, 0.5),
                (0.875, 0.5),
                (0.5, 0.125),
                (0.5, 0.375),
                (0.5, 0.625),
                (0.5, 0.875),
            ] {
                if !probe_ok(tx, ty) {
                    return false;
                }
            }
        }
        true
    }
}

/// Conservative angular exclusion proof for mono surface inputs: returns `true` only if the
/// entire geodesic disk of radius `delta_rad` around `center_s` lies strictly outside `prep_in`.
#[inline]
fn mono_tile_proven_uncovered(
    prep_in: &PreparedMap,
    center_s: Vector3<f64>,
    delta_rad: f64,
) -> bool {
    let lat_c = center_s.y.clamp(-1.0, 1.0).asin();
    let (lon_min, lon_max, lat_min, lat_max, wraps) = match *prep_in {
        PreparedMap::Equirectangular(eq) => (
            eq.lon_min,
            eq.lon_max,
            eq.lat_min,
            eq.lat_max,
            eq.wraps_360(),
        ),
        PreparedMap::Cylinder(cyl) => (
            cyl.lon_min,
            cyl.lon_max,
            cyl.v_min.atan(),
            cyl.v_max.atan(),
            cyl.wraps_360(),
        ),
        PreparedMap::Panini { .. } | PreparedMap::Perspective { .. } => return false,
    };
    let eps = 1e-4;
    if lat_c + delta_rad < lat_min - eps || lat_c - delta_rad > lat_max + eps {
        return true;
    }
    if wraps {
        return false;
    }
    let max_abs_lat = lat_c.abs() + delta_rad;
    if max_abs_lat >= std::f64::consts::FRAC_PI_2 - 0.05 {
        return false;
    }
    let cos_min = max_abs_lat.cos();
    let delta_lon = delta_rad / cos_min + eps;
    let lon_c = center_s.x.atan2(-center_s.z);
    // Distance on S^1 from `lon_c` to the closed interval `[lon_min, lon_max]`.
    if lon_c >= lon_min && lon_c <= lon_max {
        return false;
    }
    let wrap_dist = |a: f64, b: f64| {
        let mut d = (a - b).abs();
        if d > std::f64::consts::PI {
            d = std::f64::consts::TAU - d;
        }
        d
    };
    wrap_dist(lon_c, lon_min).min(wrap_dist(lon_c, lon_max)) > delta_lon
}

#[derive(Clone, Copy)]
enum KnotEval {
    Invalid,
    Rig {
        ray: Vector3<f64>,
        eval: RigEval,
    },
    Mono {
        ray: Vector3<f64>,
        ray_s_y: f64,
        uv: Option<[f64; 2]>,
    },
}

/// Conservative squared Jacobian footprint test from the 9-knot stored-pixel stencil.
/// Evaluates the exact quadratic endpoint derivatives along all 3 rows and 3 columns so a
/// ramping scale cannot slip below the threshold on half-tile averages.
#[inline]
fn stencil_needs_rgss(s: &[[f64; 2]; 9], w: u32, h: u32) -> bool {
    let inv_w = 1.0 / f64::from(w.max(1));
    let inv_h = 1.0 / f64::from((h - 1).max(1));
    let mut max_sq = 0.0_f64;
    for r in 0..3 {
        let i = r * 3;
        let (p0, pm, p1) = (s[i], s[i + 1], s[i + 2]);
        let dx0 = (4.0 * pm[0] - 3.0 * p0[0] - p1[0]) * inv_w;
        let dy0 = (4.0 * pm[1] - 3.0 * p0[1] - p1[1]) * inv_w;
        let dx1 = (3.0 * p1[0] + p0[0] - 4.0 * pm[0]) * inv_w;
        let dy1 = (3.0 * p1[1] + p0[1] - 4.0 * pm[1]) * inv_w;
        max_sq = max_sq.max(dx0 * dx0 + dy0 * dy0).max(dx1 * dx1 + dy1 * dy1);
    }
    for c in 0..3 {
        let (p0, pm, p1) = (s[c], s[c + 3], s[c + 6]);
        let dx0 = (4.0 * pm[0] - 3.0 * p0[0] - p1[0]) * inv_h;
        let dy0 = (4.0 * pm[1] - 3.0 * p0[1] - p1[1]) * inv_h;
        let dx1 = (3.0 * p1[0] + p0[0] - 4.0 * pm[0]) * inv_h;
        let dy1 = (3.0 * p1[1] + p0[1] - 4.0 * pm[1]) * inv_h;
        max_sq = max_sq.max(dx0 * dx0 + dy0 * dy0).max(dx1 * dx1 + dy1 * dy1);
    }
    max_sq > TILE_RGSS_THRESHOLD_SQ
}

/// Conservative proof that every 4-tap RGSS sample in the tile stays strictly inside `tap_luma_fp`
/// (with margin for quadratic sagitta and Q16 quantization). Tiles whose RGSS footprint can reach
/// the source boundary fall back to `ExactPixel`, where `sample_exact_rgss_rgb_f64` checks bounds
/// in unrounded `f64`.
#[inline]
fn rgss_taps_stay_strictly_inside(pm: &CameraPlaneMap, s: &[[f64; 2]; 9], w: u32, h: u32) -> bool {
    let inv_w = 1.0 / f64::from(w.max(1));
    let inv_h = 1.0 / f64::from((h - 1).max(1));
    let mut max_dx = 0.0_f64;
    let mut max_dy = 0.0_f64;
    for r in 0..3 {
        let i = r * 3;
        let (p0, pm_k, p1) = (s[i], s[i + 1], s[i + 2]);
        max_dx = max_dx
            .max(((4.0 * pm_k[0] - 3.0 * p0[0] - p1[0]) * inv_w).abs())
            .max(((3.0 * p1[0] + p0[0] - 4.0 * pm_k[0]) * inv_w).abs());
        max_dy = max_dy
            .max(((4.0 * pm_k[1] - 3.0 * p0[1] - p1[1]) * inv_w).abs())
            .max(((3.0 * p1[1] + p0[1] - 4.0 * pm_k[1]) * inv_w).abs());
    }
    for c in 0..3 {
        let (p0, pm_k, p1) = (s[c], s[c + 3], s[c + 6]);
        max_dx = max_dx
            .max(((4.0 * pm_k[0] - 3.0 * p0[0] - p1[0]) * inv_h).abs())
            .max(((3.0 * p1[0] + p0[0] - 4.0 * pm_k[0]) * inv_h).abs());
        max_dy = max_dy
            .max(((4.0 * pm_k[1] - 3.0 * p0[1] - p1[1]) * inv_h).abs())
            .max(((3.0 * p1[1] + p0[1] - 4.0 * pm_k[1]) * inv_h).abs());
    }
    let pad = 0.65 * (max_dx + max_dy) + 1.0;
    let min_x = f64::from(pm.tap_luma_fp[0]) / 65536.0 + pad;
    let max_x = f64::from(pm.tap_luma_fp[2]) / 65536.0 - pad;
    let min_y = f64::from(pm.tap_luma_fp[1]) / 65536.0 + pad;
    let max_y = f64::from(pm.tap_luma_fp[3]) / 65536.0 - pad;
    if min_x > max_x || min_y > max_y {
        return false;
    }
    s.iter()
        .all(|p| p[0] >= min_x && p[0] <= max_x && p[1] >= min_y && p[1] <= max_y)
}

/// Exact bitwise cache key for the compact single-entry static-pose geometry plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GeometryKey {
    pub calib_gen: u64,
    pub chart_bits: [u64; 7],
    pub viewport: (u32, u32),
    pub delivery: (u32, u32),
    pub orientations: Vec<u32>,
    pub layout: StreamLayout,
    pub fast_realtime: bool,
}

impl GeometryKey {
    pub(crate) fn new(
        calib_gen: u64,
        chart: SphericalMap,
        viewport: &ViewportSize,
        delivery: (u32, u32),
        orientations: &[u32],
        layout: &StreamLayout,
        fast_realtime: bool,
    ) -> Self {
        let chart_bits = match chart {
            SphericalMap::Perspective(p) => [
                0,
                u64::from(p.yaw.to_bits()),
                u64::from(p.pitch.to_bits()),
                u64::from(p.fov_degrees.to_bits()),
                0,
                0,
                0,
            ],
            SphericalMap::Panini(p) => [
                1,
                p.d.to_bits(),
                p.axis_pitch.to_bits(),
                p.u_min.to_bits(),
                p.u_max.to_bits(),
                p.v_min.to_bits(),
                p.v_max.to_bits(),
            ],
            SphericalMap::Equirectangular(e) => [
                2,
                e.lon_min.to_bits(),
                e.lon_max.to_bits(),
                e.lat_min.to_bits(),
                e.lat_max.to_bits(),
                0,
                0,
            ],
            SphericalMap::Cylinder(c) => [
                3,
                c.lon_min.to_bits(),
                c.lon_max.to_bits(),
                c.v_min.to_bits(),
                c.v_max.to_bits(),
                0,
                0,
            ],
        };
        Self {
            calib_gen,
            chart_bits,
            viewport: (viewport.width, viewport.height),
            delivery,
            orientations: orientations.to_vec(),
            layout: layout.clone(),
            fast_realtime,
        }
    }
}

/// Compact per-stripe cached tile plan for static poses / static panoramas.
#[derive(Clone)]
pub(crate) struct CachedFramePlan {
    pub key: GeometryKey,
    pub stripes: Vec<Vec<TileLeaf>>,
}

/// Quadratic row evaluation helper: given 3 knots `(p0, pm, p1)` at `t = 0, 0.5, 1`,
/// evaluate at normalized `t in [0, 1]`.
#[inline]
pub(crate) fn eval_quad_1d(p0: f64, pm: f64, p1: f64, t: f64) -> f64 {
    let a = 2.0 * (p0 - 2.0 * pm + p1);
    let b = p1 - p0 - a;
    p0 + t * (b + t * a)
}

/// Exact algebraic horizontal restriction of a 3×3 quadratic stencil from `t in [0, 1]` to
/// `[t0, t1]`. Because each row is a degree-2 polynomial in `t`, sampling it at `t0`,
/// `(t0 + t1) / 2`, and `t1` reproduces the exact same tensor-product polynomial on `[t0, t1]`.
#[inline]
fn subdivide_quad_stencil_x(s: &[[f64; 2]; 9], t0: f64, t1: f64) -> [[f64; 2]; 9] {
    let tm = 0.5 * (t0 + t1);
    let mut out = [[0.0; 2]; 9];
    for r in 0..3 {
        let i = r * 3;
        for c in 0..2 {
            let (p0, pm, p1) = (s[i][c], s[i + 1][c], s[i + 2][c]);
            out[i][c] = eval_quad_1d(p0, pm, p1, t0);
            out[i + 1][c] = eval_quad_1d(p0, pm, p1, tm);
            out[i + 2][c] = eval_quad_1d(p0, pm, p1, t1);
        }
    }
    out
}

/// Fill `xs[..w]` and `ys[..w]` with Q16 fixed-point coordinates stepped quadratically across
/// `i = 0..w` using knots `(p0, pm, p1)` placed at `(0, w/2, w)` (shared right boundary).
/// Returns `(min_x, max_x, min_y, max_y)` across the actual integer-stepped coordinates so
/// callers have an airtight memory-safety interior proof.
#[inline]
pub(crate) fn step_quad_row_q16(
    p0: [f64; 2],
    pm: [f64; 2],
    p1: [f64; 2],
    w: usize,
    xs: &mut [i32; 16],
    ys: &mut [i32; 16],
) -> (i32, i32, i32, i32) {
    debug_assert!(w > 0 && w <= 16);
    if w == 1 {
        let x = (p0[0] * 65536.0).round() as i32;
        let y = (p0[1] * 65536.0).round() as i32;
        xs[0] = x;
        ys[0] = y;
        return (x, x, y, y);
    }
    let span = w as f64;
    let inv_span = 1.0 / span;
    let inv_span2 = inv_span * inv_span;

    let cx = 2.0 * (p0[0] - 2.0 * pm[0] + p1[0]) * inv_span2;
    let bx = (p1[0] - p0[0]) * inv_span - cx * span;
    let cy = 2.0 * (p0[1] - 2.0 * pm[1] + p1[1]) * inv_span2;
    let by = (p1[1] - p0[1]) * inv_span - cy * span;

    // Step in Q24 (`i64`) so zero quadratic rounding drift accumulates across 16 pixels,
    // then shift down to Q16 (`i32`) for tight 32-bit bilinear gather arithmetic.
    let mut x_q24 = (p0[0] * 16_777_216.0).round() as i64;
    let mut dx_q24 = ((bx + cx) * 16_777_216.0).round() as i64;
    let ddx_q24 = (2.0 * cx * 16_777_216.0).round() as i64;

    let mut y_q24 = (p0[1] * 16_777_216.0).round() as i64;
    let mut dy_q24 = ((by + cy) * 16_777_216.0).round() as i64;
    let ddy_q24 = (2.0 * cy * 16_777_216.0).round() as i64;

    let mut min_x = i32::MAX;
    let mut max_x = i32::MIN;
    let mut min_y = i32::MAX;
    let mut max_y = i32::MIN;

    for i in 0..w {
        let x = ((x_q24 + 128) >> 8) as i32;
        let y = ((y_q24 + 128) >> 8) as i32;
        xs[i] = x;
        ys[i] = y;
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
        x_q24 += dx_q24;
        dx_q24 += ddx_q24;
        y_q24 += dy_q24;
        dy_q24 += ddy_q24;
    }
    (min_x, max_x, min_y, max_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_atan2_pos_matches_std_across_full_pi_range() {
        let mut max_err = 0.0_f64;
        for i in 0..=10_000 {
            let theta = (i as f64 / 10_000.0) * std::f64::consts::PI;
            let (y, x) = (theta.sin(), theta.cos());
            let got = fast_atan2_pos(y, x);
            max_err = max_err.max((got - theta).abs());
        }
        assert!(max_err < 2e-7, "fast_atan2_pos max_err={max_err:.3e}");
    }

    #[test]
    fn step_quad_row_q16_matches_exact_quadratic_polynomial() {
        let p0 = [100.25, 200.5];
        let pm = [115.8, 198.1];
        let p1 = [132.9, 194.2];
        let mut xs = [0i32; 16];
        let mut ys = [0i32; 16];
        let (min_x, max_x, min_y, max_y) = step_quad_row_q16(p0, pm, p1, 16, &mut xs, &mut ys);
        for i in 0..16 {
            let t = i as f64 / 16.0;
            let ex = eval_quad_1d(p0[0], pm[0], p1[0], t);
            let ey = eval_quad_1d(p0[1], pm[1], p1[1], t);
            assert!((xs[i] as f64 / 65536.0 - ex).abs() < 1e-4);
            assert!((ys[i] as f64 / 65536.0 - ey).abs() < 1e-4);
            assert!(xs[i] >= min_x && xs[i] <= max_x);
            assert!(ys[i] >= min_y && ys[i] <= max_y);
        }
    }

    #[test]
    fn subdivide_quad_stencil_x_is_algebraically_exact() {
        let stencil = [
            [10.0, 20.0],
            [45.5, 22.3],
            [86.2, 27.9],
            [11.4, 36.1],
            [47.1, 38.0],
            [88.8, 43.4],
            [13.2, 53.7],
            [49.4, 55.2],
            [91.9, 60.1],
        ];
        for quarter in 0..4 {
            let t0 = f64::from(quarter) * 0.25;
            let t1 = t0 + 0.25;
            let sub = subdivide_quad_stencil_x(&stencil, t0, t1);
            for iy in 0..=4 {
                let ty = f64::from(iy) * 0.25;
                for ix in 0..=4 {
                    let s = f64::from(ix) * 0.25;
                    let tx = t0 + s * (t1 - t0);
                    let eval_full = |c: usize| {
                        let r0 = eval_quad_1d(stencil[0][c], stencil[3][c], stencil[6][c], ty);
                        let rm = eval_quad_1d(stencil[1][c], stencil[4][c], stencil[7][c], ty);
                        let r1 = eval_quad_1d(stencil[2][c], stencil[5][c], stencil[8][c], ty);
                        eval_quad_1d(r0, rm, r1, tx)
                    };
                    let eval_sub = |c: usize| {
                        let r0 = eval_quad_1d(sub[0][c], sub[3][c], sub[6][c], ty);
                        let rm = eval_quad_1d(sub[1][c], sub[4][c], sub[7][c], ty);
                        let r1 = eval_quad_1d(sub[2][c], sub[5][c], sub[8][c], ty);
                        eval_quad_1d(r0, rm, r1, s)
                    };
                    assert!((eval_full(0) - eval_sub(0)).abs() < 1e-11);
                    assert!((eval_full(1) - eval_sub(1)).abs() < 1e-11);
                }
            }
        }
    }

    #[test]
    fn biquadratic_child_rgss_detects_interior_vertical_scale_peak() {
        // Vertical scale `dy(t) = 1.36 - 0.48 * (t - 0.25)^2` stays below sqrt(1.78) at parent
        // knots t = 0, 0.5, 1.0 (1.33, 1.33, 1.09) yet peaks at 1.36 at child boundary t = 0.25.
        let dy_at = |t: f64| 1.36 - 0.48 * (t - 0.25) * (t - 0.25);
        let ts = [0.0, 0.5, 1.0];
        let mut parent = [[0.0; 2]; 9];
        for (r, fy) in [0.0, 7.5, 15.0].into_iter().enumerate() {
            for (c, &t) in ts.iter().enumerate() {
                parent[r * 3 + c] = [t * 64.0, fy * dy_at(t)];
            }
        }
        assert!(
            !stencil_needs_rgss(&parent, 64, 16),
            "parent knots stay below RGSS threshold"
        );
        let child0 = subdivide_quad_stencil_x(&parent, 0.0, 0.25);
        let child1 = subdivide_quad_stencil_x(&parent, 0.25, 0.5);
        assert!(
            stencil_needs_rgss(&child0, 16, 16),
            "first child must independently detect peak vertical scale at t=0.25"
        );
        assert!(
            stencil_needs_rgss(&child1, 16, 16),
            "second child must independently detect peak vertical scale at t=0.25"
        );
    }

    #[test]
    fn fast_realtime_suppresses_rgss_and_keys_geometry_plan() {
        let (cw, ch) = (768u32, 432u32);
        let lens = Lens::fisheye(
            cw,
            ch,
            cw as f64 * 0.5,
            cw as f64 * 0.5,
            cw as f64 * 0.5,
            ch as f64 * 0.5,
            [-0.02, 0.004, 0.0, 0.0],
        );
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.08),
            Framing::default(),
        );
        let rig = match &cal.projection {
            Projection::CameraRig(r) => FastRig::from_rig(r, &cal.lenses, &cal.framing),
            _ => unreachable!(),
        };
        let vp = ViewportSize {
            width: 192,
            height: 108,
        };
        let layout = StreamLayout::from(vec![(cw, ch); 2]);
        let orientations = [0u32, 0];
        let chart = SphericalMap::Perspective(crate::geometry::RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 65.0,
        });

        let key_ref = GeometryKey::new(1, chart, &vp, (192, 108), &orientations, &layout, false);
        let key_fast = GeometryKey::new(1, chart, &vp, (192, 108), &orientations, &layout, true);
        assert_ne!(key_ref, key_fast);

        let geom_ref = FrameGeometry::new(
            &cal,
            Some(&rig),
            vp.clone(),
            (192, 108),
            chart,
            &layout,
            &orientations,
            false,
        )
        .unwrap();
        let geom_fast = FrameGeometry::new(
            &cal,
            Some(&rig),
            vp,
            (192, 108),
            chart,
            &layout,
            &orientations,
            true,
        )
        .unwrap();

        let (mut ref_rgss, mut fast_rgss, mut fast_single, mut fast_seam) = (0usize, 0, 0, 0);
        let mut tiles = Vec::new();
        let mut y0 = 0u32;
        while y0 < 108 {
            let sh = (108 - y0).min(TILE_SIZE);
            geom_ref.plan_stripe(y0, sh, &mut tiles);
            for t in &tiles {
                match t {
                    TileLeaf::SingleCam { rgss: true, .. } => ref_rgss += 1,
                    TileLeaf::Seam2(s) if s.rgss => ref_rgss += 1,
                    _ => {}
                }
            }
            geom_fast.plan_stripe(y0, sh, &mut tiles);
            for t in &tiles {
                match t {
                    TileLeaf::SingleCam { rgss, .. } => {
                        fast_single += 1;
                        if *rgss {
                            fast_rgss += 1;
                        }
                    }
                    TileLeaf::Seam2(s) => {
                        fast_seam += 1;
                        if s.rgss {
                            fast_rgss += 1;
                        }
                    }
                    _ => {}
                }
            }
            y0 += sh;
        }
        assert!(
            ref_rgss > 0,
            "reference mode should activate RGSS under minification"
        );
        assert_eq!(fast_rgss, 0, "fast_realtime must never enable RGSS");
        assert!(fast_single > 0 && fast_seam > 0);
    }
}
