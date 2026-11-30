//! Native planar panorama geometry solver.
//!
//! Derives a fixed render-space pose and encoder-aligned output dimensions
//! directly from a validated [`Calibration`], keeping the planar perspective
//! projection (`LShape` or `Cylinder`) so straight court lines stay straight:
//!
//! - **1:1 center pixel scale**: virtual focal length matches the local
//!   source-pixel Jacobian density at the output center so center pixels are
//!   never downscaled.
//! - **Largest valid interior rectangle**: maximizes the valid zero-border
//!   rectangle inside the covered tangent-plane region, bounded in horizontal
//!   perspective stretch so wide-angle (>180°) rigs stay distortion-controlled.
//! - **Certified zero black borders**: verifies the final even `(width, height)`
//!   and fixed `RenderPose` against [`certify_rect`] over the entire `[-1, 1]^2`
//!   viewport.

use thiserror::Error;

use super::{Certificate, certify_outline_covered, certify_rect, valid_query};
use crate::calibration::{Calibration, CalibrationError, Projection};
use crate::geometry::{RenderPose, WorldPose};
use crate::render::viewport::ViewportSize;
use crate::stitch::{BlendRule, SurfaceMap};

/// Hard rectilinear horizontal FOV ceiling (degrees). Beyond 120 degrees,
/// planar perspective edge stretch grows rapidly without recovering useful
/// peripheral resolution.
const MAX_HORIZONTAL_FOV_DEG: f64 = 120.0;

/// Maximum horizontal perspective magnification at the left/right frame edge
/// relative to the center (`sx_center / sx_edge <= MAX_HORIZONTAL_STRETCH`).
///
/// For wide-angle L-shape or cylindrical rigs whose raw source coverage
/// extends past the virtual camera's 180-degree planar horizon, this stops
/// the rectilinear frame where 1 source pixel stretches across 3.5 output
/// pixels horizontally. Narrower rigs hit their true source edge first.
const MAX_HORIZONTAL_STRETCH: f64 = 3.5;

/// Upper bound on vertical tangent search (`tan(80 deg)`).
const MAX_VERTICAL_TANGENT: f64 = 5.671_281_819_617_709;

/// Finite-difference step in tangent-plane coordinates for Jacobian estimation.
const JACOBIAN_EPS: f64 = 1e-5;

/// Number of horizontal columns sampled across `[-t_h, +t_h]` to find the
/// inscribed vertical bounds of the valid interior rectangle.
const VERTICAL_SAMPLE_COLUMNS: usize = 64;

/// Number of bisection iterations for tangent-plane boundary searches.
const BOUNDARY_BISECT_ITERS: usize = 40;

/// Number of iterations for centering `(yaw, pitch)` on the covered region.
const POSE_CENTER_ITERS: usize = 5;

/// Interval-arithmetic subdivision budget for certifying the final frame.
const CERTIFY_RECT_BUDGET: usize = 8192;

/// Solved native planar panorama dimensions and fixed pose derived from a
/// [`Calibration`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NativePanorama {
    /// Resolved output width in pixels (positive, multiple of 4 for NV12 alignment).
    pub width: u32,
    /// Resolved output height in pixels (positive, even).
    pub height: u32,
    /// Fixed render-space pose (yaw/pitch in radians, vertical FOV in degrees).
    pub pose: RenderPose,
}

impl NativePanorama {
    /// Convert the resolved dimensions into a [`ViewportSize`].
    pub fn viewport_size(&self) -> ViewportSize {
        ViewportSize {
            width: self.width,
            height: self.height,
        }
    }
}

/// Errors returned when deriving a [`NativePanorama`] from a [`Calibration`].
#[derive(Debug, Error)]
pub enum NativePanoramaError {
    /// The calibration failed validation.
    #[error(transparent)]
    InvalidCalibration(#[from] CalibrationError),
    /// The projection does not support planar perspective native panorama solving.
    #[error("native panorama export is not supported for {projection} projection")]
    UnsupportedProjection {
        /// Human-readable projection name.
        projection: &'static str,
    },
    /// `max_width` was smaller than the minimum NV12 encoder width (4 px).
    #[error("max_width must be at least 4 pixels, got {0}")]
    InvalidMaxWidth(u32),
    /// The calibration did not produce a valid covered planar rectangle.
    #[error("calibration does not produce a valid covered native panorama: {0}")]
    NoValidRegion(&'static str),
}

impl Calibration {
    /// Derive native planar panorama output dimensions and fixed pose from this calibration.
    ///
    /// Preserves the calibration's planar perspective projection (`LShape` or `Cylinder`)
    /// so straight lines stay straight. Produces:
    /// - 1:1 source-pixel scale at the image center (when not capped by `max_width`),
    /// - the largest certified zero-border interior rectangle (bounded in horizontal
    ///   perspective stretch for wide-angle rigs),
    /// - NV12-aligned `(width, height)` dimensions (width divisible by 4, even height),
    /// - proportional downscaling when `max_width` is `Some(limit)` and native width
    ///   exceeds `limit`.
    ///
    /// Returns [`NativePanoramaError::UnsupportedProjection`] for [`Projection::Panorama`].
    pub fn native_panorama(
        &self,
        max_width: Option<u32>,
    ) -> Result<NativePanorama, NativePanoramaError> {
        self.validate()?;
        if matches!(self.projection, Projection::Panorama(_)) {
            return Err(NativePanoramaError::UnsupportedProjection {
                projection: "panorama",
            });
        }
        if let Some(limit) = max_width
            && limit < 4
        {
            return Err(NativePanoramaError::InvalidMaxWidth(limit));
        }

        let (mut yaw, mut pitch) = find_covered_anchor(self).ok_or(
            NativePanoramaError::NoValidRegion("no covered view direction found"),
        )?;

        let ux_cap = (MAX_HORIZONTAL_FOV_DEG * 0.5).to_radians().tan();

        // Iteratively center `(yaw, pitch)` on the covered horizontal and vertical
        // spans so tilted or misaligned rigs recover the full valid rectangle.
        for _ in 0..POSE_CENTER_ITERS {
            let maps = tangent_maps(self, yaw, pitch);
            let Some((_, sx_center)) = center_scale(&maps, &self.lenses) else {
                break;
            };
            let min_sx = sx_center / MAX_HORIZONTAL_STRETCH;
            let ux_pos = find_horizontal_limit(&maps, &self.lenses, 1.0, ux_cap, min_sx);
            let ux_neg = find_horizontal_limit(&maps, &self.lenses, -1.0, ux_cap, min_sx);
            if ux_pos <= 0.0 || ux_neg <= 0.0 {
                break;
            }
            let Some((uy_lo, uy_hi)) = vertical_bounds_across(&maps, -ux_neg, ux_pos) else {
                break;
            };
            if uy_hi <= uy_lo {
                break;
            }
            // In VirtualCamera / view_matrix, +yaw rotates left (-right) and +pitch rotates up (+up).
            let delta_yaw = -0.5 * ((-ux_neg).atan() + ux_pos.atan());
            let delta_pitch = 0.5 * (uy_lo.atan() + uy_hi.atan());
            let next_yaw = yaw + delta_yaw as f32;
            let next_pitch = (pitch + delta_pitch as f32).clamp(-1.45, 1.45);
            let next_maps = tangent_maps(self, next_yaw, next_pitch);
            if is_covered(&next_maps, 0.0, 0.0) {
                yaw = next_yaw;
                pitch = next_pitch;
            } else {
                break;
            }
            if delta_yaw.abs().max(delta_pitch.abs()) < 1e-4 {
                break;
            }
        }

        let maps = tangent_maps(self, yaw, pitch);
        let (f_center, sx_center) = center_scale(&maps, &self.lenses).ok_or(
            NativePanoramaError::NoValidRegion("could not evaluate source pixel scale at center"),
        )?;
        let min_sx = sx_center / MAX_HORIZONTAL_STRETCH;
        let ux_pos = find_horizontal_limit(&maps, &self.lenses, 1.0, ux_cap, min_sx);
        let ux_neg = find_horizontal_limit(&maps, &self.lenses, -1.0, ux_cap, min_sx);
        let t_h_max = ux_pos.min(ux_neg);
        if !t_h_max.is_finite() || t_h_max <= 1e-4 {
            return Err(NativePanoramaError::NoValidRegion(
                "horizontal coverage around center is empty",
            ));
        }

        // Sample the symmetric vertical envelope and pick the `(t_h, t_v)`
        // pair that maximizes the inscribed valid rectangle area `t_h * t_v`.
        // On unrolled bowtie regions (LShape/Cylinder), `t_v(t_h)` is constant
        // so this selects `t_h = t_h_max`; on rolled or corner-clipped rigs, it
        // trades extreme corners for a larger total valid rectangle.
        let (t_h, t_v) = maximize_symmetric_rectangle(&maps, t_h_max).ok_or(
            NativePanoramaError::NoValidRegion("vertical coverage around center is empty"),
        )?;

        let native_w_f = 2.0 * t_h * f_center;
        let native_h_f = 2.0 * t_v * f_center;
        if !native_w_f.is_finite()
            || !native_h_f.is_finite()
            || native_w_f < 4.0
            || native_h_f < 2.0
        {
            return Err(NativePanoramaError::NoValidRegion(
                "resolved dimensions are smaller than minimum encoder size",
            ));
        }

        let (target_w_f, _target_h_f) = match max_width {
            Some(limit) if native_w_f > f64::from(limit) => {
                let scale = f64::from(limit) / native_w_f;
                (f64::from(limit), native_h_f * scale)
            }
            _ => (native_w_f, native_h_f),
        };

        let mut width = floor_multiple_of_4(target_w_f);
        if let Some(limit) = max_width {
            width = width.min(limit & !3);
        }
        if width < 4 {
            return Err(NativePanoramaError::NoValidRegion(
                "resolved width is smaller than minimum NV12 encoder width",
            ));
        }
        let height = round_even(f64::from(width) * (t_v / t_h)).max(2);

        let size = ViewportSize { width, height };
        let aspect = f64::from(width) / f64::from(height);
        // Clamp both axes inside `[-t_h, t_h] x [-t_v, t_v]` so rounding to even
        // dimensions never pushes either edge outside the covered region.
        let t_v_fit = t_v.min(t_h / aspect);
        let fov_initial = (2.0 * t_v_fit.atan().to_degrees()) as f32;
        if !fov_initial.is_finite() || !(1.0..=179.0).contains(&fov_initial) {
            return Err(NativePanoramaError::NoValidRegion(
                "resolved vertical FOV is outside supported [1, 179] degree range",
            ));
        }

        let pose = certify_or_shrink_fov(
            self,
            &size,
            RenderPose {
                yaw,
                pitch,
                fov_degrees: fov_initial,
            },
        )
        .ok_or(NativePanoramaError::NoValidRegion(
            "could not certify zero-border coverage for resolved frame",
        ))?;

        Ok(NativePanorama {
            width,
            height,
            pose,
        })
    }
}

/// Surface maps parameterized directly in tangent-plane coordinates `(u_x, u_y)`
/// because `ViewportSize { 1, 1 }` with `fov_degrees = 90` sets `tan_half_h = tan_half_v = 1`.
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

/// Find a covered `(yaw, pitch)` starting point, preferring `(0, 0)`, then the
/// world-forward direction (which handles large `framing.tilt`), then a coarse scan.
fn find_covered_anchor(cal: &Calibration) -> Option<(f32, f32)> {
    let world_zero = cal.world_to_render_pose(WorldPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 60.0,
    });
    for (yaw, pitch) in [(0.0_f32, 0.0_f32), (world_zero.yaw, world_zero.pitch)] {
        if yaw.is_finite() && pitch.is_finite() {
            let maps = tangent_maps(cal, yaw, pitch);
            if is_covered(&maps, 0.0, 0.0) {
                return Some((yaw, pitch));
            }
        }
    }
    for iy in -4..=4 {
        let pitch = iy as f32 * 0.25;
        for ix in -6..=6 {
            let yaw = ix as f32 * 0.25;
            let maps = tangent_maps(cal, yaw, pitch);
            if is_covered(&maps, 0.0, 0.0) {
                return Some((yaw, pitch));
            }
        }
    }
    None
}

/// Compute `(f_center, sx_center)` at `(u_x, u_y) = (0, 0)` in source pixels per
/// unit tangent-plane coordinate, compositing covering surfaces with their blend rule.
fn center_scale(
    maps: &[(Box<dyn SurfaceMap>, BlendRule)],
    lenses: &[crate::calibration::Lens],
) -> Option<(f64, f64)> {
    let mut f_acc = 0.0;
    let mut sx_acc = 0.0;
    let mut has_base = false;

    for (index, (map, blend)) in maps.iter().enumerate() {
        let Some(c) = map.sample_uv([0.0, 0.0]) else {
            continue;
        };
        let lens = lenses.get(index)?;
        let (du_dx, dv_dx) = finite_diff_axis(map.as_ref(), lens, [0.0, 0.0], 0)?;
        let (du_dy, dv_dy) = finite_diff_axis(map.as_ref(), lens, [0.0, 0.0], 1)?;
        let det = (du_dx * dv_dy - dv_dx * du_dy).abs();
        let f_geo = det.sqrt();
        let sx = du_dx.hypot(dv_dx);
        if !f_geo.is_finite() || f_geo <= 0.0 || !sx.is_finite() || sx <= 0.0 {
            continue;
        }
        let alpha = blend.composite_alpha(c.edge, has_base);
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

/// Source-pixel partial derivative `(dp_x/du_axis, dp_y/du_axis)` at `p` for one surface.
fn finite_diff_axis(
    map: &dyn SurfaceMap,
    lens: &crate::calibration::Lens,
    p: [f64; 2],
    axis: usize,
) -> Option<(f64, f64)> {
    let mut plus = p;
    let mut minus = p;
    plus[axis] += JACOBIAN_EPS;
    minus[axis] -= JACOBIAN_EPS;
    let w = f64::from(lens.width);
    let h = f64::from(lens.height);

    match (map.sample_uv(minus), map.sample_uv(plus)) {
        (Some(a), Some(b)) => Some((
            (b.u - a.u) * w / (2.0 * JACOBIAN_EPS),
            (b.v - a.v) * h / (2.0 * JACOBIAN_EPS),
        )),
        (None, Some(b)) => {
            let c = map.sample_uv(p)?;
            Some((
                (b.u - c.u) * w / JACOBIAN_EPS,
                (b.v - c.v) * h / JACOBIAN_EPS,
            ))
        }
        (Some(a), None) => {
            let c = map.sample_uv(p)?;
            Some((
                (c.u - a.u) * w / JACOBIAN_EPS,
                (c.v - a.v) * h / JACOBIAN_EPS,
            ))
        }
        (None, None) => None,
    }
}

/// Evaluate the dominant surface's horizontal source-pixel rate `||dp/du_x||` at `(ux, 0)`.
fn horizontal_rate_at(
    maps: &[(Box<dyn SurfaceMap>, BlendRule)],
    lenses: &[crate::calibration::Lens],
    ux: f64,
) -> Option<f64> {
    let mut best_sx = None;
    let mut has_base = false;
    let mut best_weight = 0.0;

    for (index, (map, blend)) in maps.iter().enumerate() {
        let Some(c) = map.sample_uv([ux, 0.0]) else {
            continue;
        };
        let lens = lenses.get(index)?;
        let Some((du_dx, dv_dx)) = finite_diff_axis(map.as_ref(), lens, [ux, 0.0], 0) else {
            continue;
        };
        let sx = du_dx.hypot(dv_dx);
        if !sx.is_finite() || sx <= 0.0 {
            continue;
        }
        let alpha = blend.composite_alpha(c.edge, has_base);
        best_weight *= 1.0 - alpha;
        if !has_base || alpha >= best_weight {
            best_weight = alpha;
            best_sx = Some(sx);
        }
        has_base = true;
    }

    best_sx
}

/// Bisect along `u_y = 0` in direction `sign` (`+1.0` or `-1.0`) for the furthest
/// covered `u_x` within `[0, ux_cap]` whose horizontal source-pixel rate stays
/// at or above `min_sx`.
fn find_horizontal_limit(
    maps: &[(Box<dyn SurfaceMap>, BlendRule)],
    lenses: &[crate::calibration::Lens],
    sign: f64,
    ux_cap: f64,
    min_sx: f64,
) -> f64 {
    let admissible = |d: f64| {
        let ux = sign * d;
        is_covered(maps, ux, 0.0)
            && horizontal_rate_at(maps, lenses, ux).is_some_and(|sx| sx >= min_sx)
    };
    let mut lo = 0.0;
    let mut hi = ux_cap;
    if admissible(hi) {
        return hi;
    }
    for _ in 0..BOUNDARY_BISECT_ITERS {
        let mid = 0.5 * (lo + hi);
        if admissible(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Bisect upward and downward from `(ux, 0)` to find the covered vertical span
/// `[y_lo, y_hi]` at column `ux`.
fn vertical_span_at(maps: &[(Box<dyn SurfaceMap>, BlendRule)], ux: f64) -> Option<(f64, f64)> {
    if !is_covered(maps, ux, 0.0) {
        return None;
    }
    let bisect_y = |sign: f64| {
        let mut lo = 0.0;
        let mut hi = MAX_VERTICAL_TANGENT;
        for _ in 0..BOUNDARY_BISECT_ITERS {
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

/// Sample vertical bounds across `[ux_left, ux_right]` and return the common
/// inscribed vertical interval `[max y_lo, min y_hi]`.
fn vertical_bounds_across(
    maps: &[(Box<dyn SurfaceMap>, BlendRule)],
    ux_left: f64,
    ux_right: f64,
) -> Option<(f64, f64)> {
    let mut uy_lo = f64::NEG_INFINITY;
    let mut uy_hi = f64::INFINITY;
    for i in 0..=VERTICAL_SAMPLE_COLUMNS {
        let t = i as f64 / VERTICAL_SAMPLE_COLUMNS as f64;
        let ux = ux_left + (ux_right - ux_left) * t;
        let (lo, hi) = vertical_span_at(maps, ux)?;
        uy_lo = uy_lo.max(lo);
        uy_hi = uy_hi.min(hi);
    }
    let (lo0, hi0) = vertical_span_at(maps, 0.0)?;
    uy_lo = uy_lo.max(lo0);
    uy_hi = uy_hi.min(hi0);
    Some((uy_lo, uy_hi))
}

/// Choose the symmetric rectangle `[-t_h, t_h] x [-t_v, t_v]` with `0 < t_h <= t_h_max`
/// that maximizes inscribed valid area `t_h * t_v`.
fn maximize_symmetric_rectangle(
    maps: &[(Box<dyn SurfaceMap>, BlendRule)],
    t_h_max: f64,
) -> Option<(f64, f64)> {
    let half_steps = VERTICAL_SAMPLE_COLUMNS / 2;
    let mut running_tv = {
        let (lo, hi) = vertical_span_at(maps, 0.0)?;
        hi.min(-lo)
    };
    if !running_tv.is_finite() || running_tv <= 0.0 {
        return None;
    }

    let mut best_area = 0.0;
    let mut best = None;

    for step in 1..=half_steps {
        let th = t_h_max * (step as f64 / half_steps as f64);
        let (lo_r, hi_r) = vertical_span_at(maps, th)?;
        let (lo_l, hi_l) = vertical_span_at(maps, -th)?;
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

    best
}

/// Certify that `[-1, 1]^2` is completely covered at `pose`; if rounding or boundary
/// tangency clips or prevents certification, bisect `fov_degrees` inward until certified.
fn certify_or_shrink_fov(
    cal: &Calibration,
    size: &ViewportSize,
    requested: RenderPose,
) -> Option<RenderPose> {
    if !valid_query(cal, size, requested) {
        return None;
    }
    let strict_covered = |fov_degrees: f32| -> bool {
        let pose = RenderPose {
            fov_degrees,
            ..requested
        };
        if !valid_query(cal, size, pose) {
            return false;
        }
        let maps = cal.surface_maps(size, pose);
        certify_rect(&maps, [-1.0; 2], [1.0; 2], 0.0, CERTIFY_RECT_BUDGET) == Certificate::Covered
    };

    if strict_covered(requested.fov_degrees) {
        return Some(requested);
    }

    if strict_covered(1.0) {
        let mut lo = 1.0_f32;
        let mut hi = requested.fov_degrees;
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if strict_covered(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return Some(RenderPose {
            fov_degrees: lo,
            ..requested
        });
    }

    // Zero-overlap seams can exhaust the 2D interior budget even at 1 degree;
    // fall back to certifying all four boundary edges plus a dense interior grid.
    let outline_covered = |fov_degrees: f32| -> bool {
        let pose = RenderPose {
            fov_degrees,
            ..requested
        };
        if !valid_query(cal, size, pose) {
            return false;
        }
        let maps = cal.surface_maps(size, pose);
        certify_outline_covered(&maps, [-1.0; 2], [1.0; 2], 0.0, 4096)
            && interior_grid_covered(&maps, 32)
    };
    if !outline_covered(1.0) {
        return None;
    }
    let mut lo = 1.0_f32;
    let mut hi = requested.fov_degrees;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if outline_covered(mid) {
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

fn interior_grid_covered(maps: &[(Box<dyn SurfaceMap>, BlendRule)], steps: usize) -> bool {
    for iy in 0..=steps {
        let y = -1.0 + 2.0 * (iy as f64 / steps as f64);
        for ix in 0..=steps {
            let x = -1.0 + 2.0 * (ix as f64 / steps as f64);
            if !is_covered(maps, x, y) {
                return false;
            }
        }
    }
    true
}

#[inline]
fn floor_multiple_of_4(v: f64) -> u32 {
    let n = v.floor().max(0.0).min(f64::from(u32::MAX)) as u32;
    n & !3
}

#[inline]
fn round_even(v: f64) -> u32 {
    let n = (v * 0.5).round().max(0.0).min(f64::from(u32::MAX / 2)) as u32;
    n.saturating_mul(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Framing, Lens};
    use crate::projection::{Cylinder, Panorama};
    use crate::render::planes::Nv12Planes;
    use crate::stitch::CpuExecutor;

    #[test]
    fn stereo_4k_native_panorama_is_wider_than_4k_narrower_than_8k_even_and_zero_border() {
        let cal = super::super::stereo();
        let pan = cal.native_panorama(None).expect("solve stereo 4K");

        assert!(
            pan.width > 3840 && pan.width < 7680,
            "expected two-4K native width in (3840, 7680), got {}x{}",
            pan.width,
            pan.height
        );
        assert_eq!(pan.width % 4, 0);
        assert_eq!(pan.height % 2, 0);

        let size = pan.viewport_size();
        let maps = cal.surface_maps(&size, pan.pose);
        assert_eq!(
            certify_rect(&maps, [-1.0; 2], [1.0; 2], 0.0, CERTIFY_RECT_BUDGET),
            Certificate::Covered,
            "resolved frame must be continuously certified covered"
        );

        // Verify 1:1 source-pixel scale at the image center (within 1.5% of 1.0).
        let center_ndc_step_x = 2.0 / f64::from(pan.width);
        let center_ndc_step_y = 2.0 / f64::from(pan.height);
        let lens = &cal.lenses[0];
        let mut measured_area_ratio = None;
        for (map, _) in &maps {
            if let (Some(px_m), Some(px_p), Some(py_m), Some(py_p)) = (
                map.sample_uv([-center_ndc_step_x, 0.0]),
                map.sample_uv([center_ndc_step_x, 0.0]),
                map.sample_uv([0.0, -center_ndc_step_y]),
                map.sample_uv([0.0, center_ndc_step_y]),
            ) {
                let du_x = (px_p.u - px_m.u) * f64::from(lens.width) * 0.5;
                let dv_x = (px_p.v - px_m.v) * f64::from(lens.height) * 0.5;
                let du_y = (py_p.u - py_m.u) * f64::from(lens.width) * 0.5;
                let dv_y = (py_p.v - py_m.v) * f64::from(lens.height) * 0.5;
                measured_area_ratio = Some((du_x * dv_y - dv_x * du_y).abs().sqrt());
                break;
            }
        }
        let ratio = measured_area_ratio.expect("center pixel covered");
        assert!(
            (ratio - 1.0).abs() < 0.015,
            "expected ~1:1 source-pixel scale at center, got {ratio:.4}"
        );
    }

    #[test]
    fn max_width_scales_proportionally_without_upscaling_or_borders() {
        let cal = super::super::stereo();
        let full = cal.native_panorama(None).expect("full");
        let capped = cal.native_panorama(Some(4096)).expect("capped");

        assert!(capped.width <= 4096);
        assert_eq!(capped.width % 4, 0);
        assert_eq!(capped.height % 2, 0);

        let full_aspect = f64::from(full.width) / f64::from(full.height);
        let capped_aspect = f64::from(capped.width) / f64::from(capped.height);
        assert!(
            (full_aspect - capped_aspect).abs() / full_aspect < 0.01,
            "aspect ratio drifted: full={full_aspect:.4} vs capped={capped_aspect:.4}"
        );

        // Non-multiple-of-4 max_width rounds down to a multiple of 4 and stays <= limit.
        let odd_capped = cal.native_panorama(Some(4095)).expect("odd cap");
        assert!(odd_capped.width <= 4092);
        assert_eq!(odd_capped.width % 4, 0);
        let mod2_capped = cal.native_panorama(Some(4094)).expect("mod2 cap");
        assert!(mod2_capped.width <= 4092);
        assert_eq!(mod2_capped.width % 4, 0);

        // max_width larger than native width keeps native size (no upscaling).
        let generous = cal
            .native_panorama(Some(full.width + 1000))
            .expect("no upscale");
        assert_eq!(generous.width, full.width);
        assert_eq!(generous.height, full.height);

        // Certified zero borders on capped frame.
        let maps = cal.surface_maps(&capped.viewport_size(), capped.pose);
        assert_eq!(
            certify_rect(&maps, [-1.0; 2], [1.0; 2], 0.0, CERTIFY_RECT_BUDGET),
            Certificate::Covered
        );
    }

    #[test]
    fn tilted_and_rolled_l_shape_recovers_full_certified_frame() {
        for (tilt, roll) in [(-0.25, 0.0), (0.2, 0.0), (0.0, 0.08), (-0.15, -0.06)] {
            let mut cal = super::super::stereo();
            cal.framing.tilt = tilt;
            cal.framing.roll = roll;
            let pan = cal
                .native_panorama(Some(1280))
                .unwrap_or_else(|e| panic!("tilt={tilt} roll={roll}: {e}"));
            assert_eq!(pan.width % 4, 0);
            assert_eq!(pan.height % 2, 0);
            let maps = cal.surface_maps(&pan.viewport_size(), pan.pose);
            assert_eq!(
                certify_rect(&maps, [-1.0; 2], [1.0; 2], 0.0, CERTIFY_RECT_BUDGET),
                Certificate::Covered,
                "tilt={tilt} roll={roll} must certify full-frame coverage"
            );
        }
    }

    #[test]
    fn cylinder_projection_is_supported_and_narrow_cylinder_uses_full_arc() {
        let narrow = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Cylinder {
                arc_deg: 90.0,
                ..Default::default()
            },
            Framing {
                axis_offset: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let pan = narrow.native_panorama(None).expect("narrow cylinder");
        assert_eq!(pan.width % 4, 0);
        assert_eq!(pan.height % 2, 0);
        let maps = narrow.surface_maps(&pan.viewport_size(), pan.pose);
        assert_eq!(
            certify_rect(&maps, [-1.0; 2], [1.0; 2], 0.0, CERTIFY_RECT_BUDGET),
            Certificate::Covered
        );

        let wide = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Cylinder::default(),
            Framing {
                axis_offset: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let pan_wide = wide.native_panorama(None).expect("wide cylinder");
        assert_eq!(pan_wide.width % 4, 0);
        let maps_wide = wide.surface_maps(&pan_wide.viewport_size(), pan_wide.pose);
        assert_eq!(
            certify_rect(&maps_wide, [-1.0; 2], [1.0; 2], 0.0, CERTIFY_RECT_BUDGET),
            Certificate::Covered
        );
    }

    #[test]
    fn panorama_projection_and_invalid_max_width_return_typed_errors() {
        let stereo = super::super::stereo();
        for invalid in 0..=3 {
            assert!(matches!(
                stereo.native_panorama(Some(invalid)),
                Err(NativePanoramaError::InvalidMaxWidth(v)) if v == invalid
            ));
        }

        let rig = stereo.projection.l_shape().unwrap().clone();
        let panorama_cal = Calibration::new(
            stereo.lenses.clone(),
            Panorama {
                rig,
                arc_deg: 160.0,
                vertical_fov_deg: 60.0,
            },
            stereo.framing.clone(),
        );
        assert!(matches!(
            panorama_cal.native_panorama(None),
            Err(NativePanoramaError::UnsupportedProjection {
                projection: "panorama"
            })
        ));
    }

    #[test]
    fn cpu_rendered_native_panorama_has_zero_black_pixels() {
        let cal = super::super::stereo();
        // Scale down to a fast test size while keeping the exact native aspect ratio & pose.
        let pan = cal.native_panorama(Some(640)).expect("native panorama");
        let src_w = 320_u32;
        let src_h = 180_u32;
        let y_plane = vec![235_u8; (src_w * src_h) as usize];
        let uv_plane = vec![128_u8; (src_w * (src_h / 2)) as usize];

        let exec = CpuExecutor::new(
            cal,
            pan.viewport_size(),
            vec![(src_w, src_h), (src_w, src_h)],
            false,
        )
        .expect("cpu executor");

        let frames = [
            Nv12Planes {
                y: &y_plane,
                uv: &uv_plane,
            },
            Nv12Planes {
                y: &y_plane,
                uv: &uv_plane,
            },
        ];

        let out_rgba = exec.stitch_nv12(&frames, pan.pose).expect("cpu render");

        let black_pixels = out_rgba
            .chunks_exact(4)
            .filter(|px| px[0] < 16 && px[1] < 16 && px[2] < 16)
            .count();
        assert_eq!(
            black_pixels, 0,
            "CPU native panorama {}x{} had {black_pixels} black pixels",
            pan.width, pan.height
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_rendered_native_panorama_has_zero_black_pixels() {
        use crate::render::renderer::InputFormat;
        use crate::stitch::{
            GpuExecutor, GpuExecutorConfig, StitchExecutor, test_support::gpu_or_skip,
        };

        let Some(gpu) = gpu_or_skip() else {
            return;
        };
        let cal = super::super::stereo();
        let src_w = 320_u32;
        let src_h = 180_u32;
        let y_plane = vec![235_u8; (src_w * src_h) as usize];
        let uv_plane = vec![128_u8; (src_w * (src_h / 2)) as usize];
        let frames = [
            Nv12Planes {
                y: &y_plane,
                uv: &uv_plane,
            },
            Nv12Planes {
                y: &y_plane,
                uv: &uv_plane,
            },
        ];

        // Verify both full native resolution (two-4K >3840 wide) and max-width capped resolution.
        for max_width in [None, Some(1024)] {
            let pan = cal.native_panorama(max_width).expect("native panorama");
            if pan.width > gpu.max_texture_dimension_2d()
                || pan.height > gpu.max_texture_dimension_2d()
            {
                continue;
            }
            let mut exec = GpuExecutor::new(
                gpu.clone(),
                GpuExecutorConfig {
                    viewport_size: pan.viewport_size(),
                    ..GpuExecutorConfig::new(
                        cal.clone(),
                        vec![(src_w, src_h), (src_w, src_h)],
                        InputFormat::Nv12,
                    )
                },
            )
            .expect("gpu executor");

            let out_rgba = exec.stitch(&frames, pan.pose).expect("gpu render");

            let black_pixels = out_rgba
                .chunks_exact(4)
                .filter(|px| px[0] < 16 && px[1] < 16 && px[2] < 16)
                .count();
            assert_eq!(
                black_pixels, 0,
                "GPU native panorama {}x{} (max_width={max_width:?}) had {black_pixels} black pixels",
                pan.width, pan.height
            );
        }
    }

    #[test]
    fn stitch_core_fixed_pose_bypasses_coverage_clamping_and_world_conversion() {
        let mut cal = super::super::stereo();
        cal.framing.tilt = -0.2;
        let pan = cal.native_panorama(Some(640)).expect("native panorama");
        let exec = CpuExecutor::new(cal, pan.viewport_size(), vec![(320, 180); 2], false)
            .expect("cpu executor");
        let mut core = crate::core::StitchCore::new(crate::stitch::Executor::Cpu(Box::new(exec)))
            .expect("core");
        assert!(core.constrained_look());
        core.set_fixed_pose(Some(pan.pose));
        assert!(!core.constrained_look());
        assert_eq!(core.fixed_pose(), Some(pan.pose));

        let resolved = core
            .advance_pose(
                WorldPose {
                    yaw: 0.7,
                    pitch: -0.4,
                    fov_degrees: 35.0,
                },
                0,
                1.0 / 30.0,
            )
            .expect("advance_pose");
        assert_eq!(resolved, pan.pose);
    }
}
