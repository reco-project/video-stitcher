//! The L-shape projection: two fisheye cameras on perpendicular planes.
//!
//! This module owns everything L-shape: the calibration parameters
//! (serialized inside the document's `projection` object), their
//! validation, plane scene derivation, detection mapping, and CPU
//! surface maps ([`PlaneMap`]).

use nalgebra::{Matrix3, Matrix4, Perspective3, Point3, Translation3, UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};

use crate::calibration::{
    CalibrationError, Framing, Lens, expect_finite, expect_in_range, expect_positive,
};
use crate::geometry::{
    CameraIndex, FAR_PLANE, NEAR_PLANE, RenderPose, VirtualCamera, opengl_to_wgpu_matrix,
    view_matrix,
};
use crate::lens::{inverse_fisheye, kb4};
use crate::projection::{ProjectionContext, ProjectionGeometry, SourceMapError};
use crate::render::viewport::ViewportSize;
use crate::stitch::{BlendRule, SurfaceMap, SurfaceUv};

/// Default seam blend width for calibrations that do not specify one.
/// The single source for every constructor and serde default.
pub const DEFAULT_BLEND_WIDTH: f32 = 0.05;

/// Maximum absolute value of [`LShape::seam_offset`] in extended plane UV units.
pub const SEAM_OFFSET_RANGE: f32 = 0.3;

// Functions, not constants: serde's `default = "..."` attribute takes
// a function path, never a value expression.
fn default_blend_width() -> f32 {
    DEFAULT_BLEND_WIDTH
}

/// 3D placement of the two L-shape source planes plus the overlap seam.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LShape {
    /// Plane placement parameter in `[0, 1]`. Each plane is translated by `(plane_width / 2) × (1 - intersect)` along its placement axis. This is not a measured fraction of rendered overlap.
    pub intersect: f64,
    /// Y-axis translation of the right plane (vertical misalignment).
    #[serde(default)]
    pub x_ty: f64,
    /// Z-axis rotation of the right plane, radians (roll).
    #[serde(default)]
    pub x_rz: f64,
    /// X-axis post-rotation of the left plane, in radians. Composed after its base Y/Z rotation.
    #[serde(default)]
    pub z_rx: f64,
    /// X-axis rotation of the right plane, radians (pitch).
    #[serde(default)]
    pub x_rx: f64,
    /// Z-axis rotation within the left plane's base Y/Z rotation, in radians.
    #[serde(default)]
    pub z_rz: f64,
    /// Seam blend width as a fraction of the plane overlap. `0.0` = hard seam.
    #[serde(default = "default_blend_width")]
    pub blend_width: f32,
    /// Manual nudge of the seam position in extended plane UV units (same space
    /// as `blend_width`), bounded to `[-SEAM_OFFSET_RANGE, SEAM_OFFSET_RANGE]`.
    /// `0.0` (default) keeps the seam at the plane geometry's natural edge.
    /// Shifts only the alpha-crossfade threshold, never the plane geometry
    /// itself, so it cannot open a coverage gap.
    #[serde(default)]
    pub seam_offset: f32,
}

impl LShape {
    /// Validate the L-shape's own parameters and its requirements on
    /// the framing it renders through.
    pub(crate) fn validate(&self, framing: &Framing) -> Result<(), CalibrationError> {
        expect_finite("projection.intersect", self.intersect)?;
        expect_in_range("projection.intersect", self.intersect, 0.0, 1.0)?;

        for (name, val) in [
            ("projection.x_ty", self.x_ty),
            ("projection.x_rz", self.x_rz),
            ("projection.x_rx", self.x_rx),
            ("projection.z_rx", self.z_rx),
            ("projection.z_rz", self.z_rz),
        ] {
            expect_finite(name, val)?;
        }

        expect_finite("projection.blend_width", f64::from(self.blend_width))?;
        // The seam smoothstep needs ordered edges; outside [0, 1] the blend
        // is meaningless (the old ViewportSize::validate enforced this).
        expect_in_range(
            "projection.blend_width",
            f64::from(self.blend_width),
            0.0,
            1.0,
        )?;

        expect_finite("projection.seam_offset", f64::from(self.seam_offset))?;
        expect_in_range(
            "projection.seam_offset",
            f64::from(self.seam_offset),
            f64::from(-SEAM_OFFSET_RANGE),
            f64::from(SEAM_OFFSET_RANGE),
        )?;

        // The off-axis camera placement is an L-shape concept: the two
        // planes are viewed from `[axis_offset, 0, axis_offset]`, and a
        // zero offset would normalize a zero vector in the view basis.
        expect_positive("framing.axis_offset", framing.axis_offset)?;
        let axis = framing.axis_offset as f32;
        // The reference basis is normalized in the renderer's f32 precision.
        expect_finite(
            "framing.axis_offset camera distance",
            f64::from(Vector3::new(axis, 0.0, axis).norm()),
        )?;

        Ok(())
    }
}

impl LShape {
    /// Derive unit-square transforms from plane placement and each calibrated image's aspect.
    ///
    /// `aspects` are calibration image `width / height`, not decoded raster sizes. Plane placement:
    /// - Left plane: `position = [0, 0, (w/2)(1 - intersect)]`, `rotation = [z_rx, π/2, z_rz]`
    /// - Right plane: `position = [(w/2)(1 - intersect), x_ty, 0]`, `rotation = [x_rx, 0, x_rz]`
    /// - Virtual camera at `[axis_offset, 0, axis_offset]`.
    pub(crate) fn scene(&self, framing: &Framing, aspects: [f32; 2]) -> PlaneScene {
        PlaneScene {
            models: self
                .plane_models(aspects.map(f64::from))
                .map(|model| model.cast()),
            camera: self.virtual_camera(framing),
        }
    }

    pub(crate) fn plane_models(&self, aspects: [f64; 2]) -> [Matrix4<f64>; 2] {
        // Unit plane width: each plane is a 1.0-wide quad, so the
        // intersect offset is half of what the overlap leaves.
        let half_offset = 0.5 * (1.0 - self.intersect);
        // z_rx rolls around the final plane normal, after the base Y rotation and z_rz tilt.
        let base = UnitQuaternion::from_euler_angles(0.0, std::f64::consts::FRAC_PI_2, self.z_rz);
        let roll = UnitQuaternion::from_euler_angles(self.z_rx, 0.0, 0.0);
        let right_rotation = UnitQuaternion::from_euler_angles(self.x_rx, 0.0, self.x_rz);
        let scale = |aspect| Matrix4::new_nonuniform_scaling(&Vector3::new(1.0, 1.0 / aspect, 1.0));
        [
            Translation3::new(0.0, 0.0, half_offset).to_homogeneous()
                * (roll * base).to_homogeneous()
                * scale(aspects[0]),
            Translation3::new(half_offset, self.x_ty, 0.0).to_homogeneous()
                * right_rotation.to_homogeneous()
                * scale(aspects[1]),
        ]
    }
}

/// L-shape geometry shared by rendering, coverage and source-point mapping.
#[derive(Debug, Clone)]
pub(crate) struct PlaneScene {
    /// Unit-square to world transforms, including each plane's calibrated size.
    pub(crate) models: [Matrix4<f32>; 2],
    /// Virtual camera position and reference orientation.
    pub(crate) camera: VirtualCamera,
}

/// Lens operations shared by raster sampling and source correspondence.
#[derive(Clone, Copy)]
pub(crate) struct NormalizedLens {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    d: [f64; 4],
    correction: f64,
}

impl NormalizedLens {
    pub(crate) fn new(lens: &Lens) -> Self {
        Self {
            fx: lens.fx / lens.width as f64,
            fy: lens.fy / lens.height as f64,
            cx: lens.cx / lens.width as f64,
            cy: lens.cy / lens.height as f64,
            d: lens.distortion,
            correction: lens.correction as f64,
        }
    }

    fn unproject(
        &self,
        point: [f64; 2],
        inverse: &crate::lens::inverse::Inverse,
    ) -> Option<[f64; 2]> {
        let dx = (point[0] - self.cx) / self.fx;
        let dy = (point[1] - self.cy) / self.fy;
        let radius = dx.hypot(dy);
        let theta = inverse.theta(radius)?;
        let scale = if radius < 1e-12 {
            1.0
        } else {
            theta.tan() / radius
        };
        let u = self.fx * dx * scale + self.cx;
        let v = self.fy * dy * scale + self.cy;
        (u.is_finite() && v.is_finite()).then_some([(u - 0.5) / 2.0, (0.5 - v) / 2.0])
    }

    pub(crate) fn sample_plane(&self, [x, y]: [f64; 2]) -> Option<SurfaceUv> {
        let uv_x = x + 0.5;
        let uv_y = 0.5 - y;
        if !(0.0..=1.0).contains(&uv_x) || !(0.0..=1.0).contains(&uv_y) {
            return None;
        }
        let euv_x = uv_x * 2.0 - 0.5;
        let euv_y = uv_y * 2.0 - 0.5;
        let xn = (euv_x - self.cx) / self.fx;
        let yn = (euv_y - self.cy) / self.fy;
        let r = (xn * xn + yn * yn).sqrt();
        let scale = kb4::kb4_forward_scale_with_correction(r, &self.d, self.correction);
        let u = self.fx * xn * scale + self.cx;
        let v = self.fy * yn * scale + self.cy;
        ((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)).then_some(SurfaceUv {
            u,
            v,
            edge: euv_x,
        })
    }
}

/// Convert extended plane UV to a point on the selected L-shape plane.
fn plane_uv_to_world(uv: (f64, f64), camera: CameraIndex, scene: &PlaneScene) -> Point3<f32> {
    let tex_u = ((uv.0 + 0.5) / 2.0) as f32;
    let tex_v = ((uv.1 + 0.5) / 2.0) as f32;
    let local_x = tex_u - 0.5;
    let local_y = 0.5 - tex_v;
    let local_point = nalgebra::Vector4::new(local_x, local_y, 0.0, 1.0);

    // A validated L-shape calibration has exactly two lenses, so resolving
    // `lenses[camera]` before this makes the index a binary choice.
    debug_assert!(camera < 2, "the L-shape mapping is two-camera");
    let world = scene.models[camera] * local_point;
    Point3::new(world.x, world.y, world.z)
}

/// Inverse map for one camera plane of the L-shape projection:
/// output pixel -> source-camera UV.
///
/// The GPU rasterizes each camera plane (a textured quad) through the
/// model-view-projection matrix and the fragment shader applies the
/// forward KB4 distortion. For a planar quad that forward transform is
/// a homography, so the CPU dual is the *inverse* of the MVP's drop-z
/// 3x3, built once per frame per plane (reusing [`crate::render`]'s
/// exact view/projection and `crate::lens::kb4`).
///
/// Holds the per-frame inverse rasterization (output NDC -> plane-local)
/// plus the camera's normalised intrinsics and KB4 coefficients, so
/// [`sample_uv`] is a closed-form per-pixel evaluation with no allocation.
///
/// [`sample_uv`]: SurfaceMap::sample_uv
pub(crate) struct PlaneMap {
    /// Inverse of the MVP's drop-z 3x3: maps `[ndc_x, ndc_y, 1]` (up to scale)
    /// to plane-local `[x, y, 1]`. `None` if the MVP is singular (e.g. an
    /// edge-on plane), in which case the plane covers nothing - like the GPU's
    /// zero-area quad.
    m3_inv: Option<Matrix3<f64>>,
    /// The MVP's z-row restricted to the model-z=0 quad: `[m20, m21, m23]`, so
    /// `clip_z = z_row . [local_x, local_y, 1]`. The 3x3 inverse drops z, but the
    /// GPU rasterizer still depth-clips, so the z-row is kept to reconstruct it.
    z_row: (f64, f64, f64),
    /// Precomputed `z_row . m3_inv` columns for linear depth evaluation in NDC.
    depth_coeff: [f64; 3],
    clip_depth: bool,
    /// Normalised intrinsics: `fx/w`, `fy/h`, `cx/w`, `cy/h` (by calibration
    /// resolution, so they are independent of the actual frame size).
    optics: NormalizedLens,
    /// Precomputed `d[k] * correction` polynomial coefficients.
    scaled_d: [f64; 4],
    tan_half_h: f64,
    tan_half_v: f64,
}

impl PlaneMap {
    /// Build a plane map from its model matrix and the shared view-projection.
    fn new(
        model: Matrix4<f32>,
        view_projection: &Matrix4<f32>,
        cam: &Lens,
        correction: f64,
    ) -> Self {
        let mut optics = NormalizedLens::new(cam);
        optics.correction = correction;
        let scaled_d = optics.d.map(|k| k * correction);
        Self::from_view_projection(model, view_projection, optics, scaled_d)
    }

    /// Build a plane map from pre-normalized optics and the renderer's exact
    /// `f32` view-projection matrix.
    fn from_view_projection(
        model: Matrix4<f32>,
        view_projection: &Matrix4<f32>,
        optics: NormalizedLens,
        scaled_d: [f64; 4],
    ) -> Self {
        let mvp = view_projection * model;
        // For a quad at z = 0 in model space, `clip = M3 * [x, y, 1]` where M3
        // takes the x, y and translation columns of the MVP (z dropped).
        let m3 = Matrix3::new(
            mvp[(0, 0)] as f64,
            mvp[(0, 1)] as f64,
            mvp[(0, 3)] as f64,
            mvp[(1, 0)] as f64,
            mvp[(1, 1)] as f64,
            mvp[(1, 3)] as f64,
            mvp[(3, 0)] as f64,
            mvp[(3, 1)] as f64,
            mvp[(3, 3)] as f64,
        );
        let m3_inv = m3.try_inverse();
        // z-row of the MVP for the model-z=0 quad (x, y, translation columns).
        let z_row = (mvp[(2, 0)] as f64, mvp[(2, 1)] as f64, mvp[(2, 3)] as f64);
        let depth_coeff = match m3_inv {
            Some(m) => std::array::from_fn(|i| {
                z_row.0 * m[(0, i)] + z_row.1 * m[(1, i)] + z_row.2 * m[(2, i)]
            }),
            None => [0.0; 3],
        };
        Self {
            m3_inv,
            z_row,
            depth_coeff,
            clip_depth: true,
            optics,
            scaled_d,
            tan_half_h: 1.0
                / (view_projection[(0, 0)] as f64)
                    .hypot(view_projection[(0, 1)] as f64)
                    .hypot(view_projection[(0, 2)] as f64),
            tan_half_v: 1.0
                / (view_projection[(1, 0)] as f64)
                    .hypot(view_projection[(1, 1)] as f64)
                    .hypot(view_projection[(1, 2)] as f64),
        }
    }
}

impl SurfaceMap for PlaneMap {
    fn covers_ndc(&self, min: [f64; 2], max: [f64; 2], rotation_bound: f64) -> bool {
        use super::interval::Interval as I;
        if !rotation_bound.is_finite() || !(0.0..=std::f64::consts::PI).contains(&rotation_bound) {
            return false;
        }
        let Some(m) = self.m3_inv else {
            return false;
        };
        let (x, y) = (I::new(min[0], max[0]), I::new(min[1], max[1]));
        let w = (x.scale(m[(2, 0)]) + y.scale(m[(2, 1)])).shift(m[(2, 2)]);
        if w.lo <= 1e-12 {
            return false;
        }
        let depth = (x.scale(self.depth_coeff[0]) + y.scale(self.depth_coeff[1]))
            .shift(self.depth_coeff[2]);
        if !depth.inside(1e-7, 1.0 - 1e-7) {
            return false;
        }
        if rotation_bound > 0.0 {
            let clip_w = I::point(1.0) / w;
            let distance = clip_w.hi
                * (1.0
                    + (x.abs_max() * self.tan_half_h).powi(2)
                    + (y.abs_max() * self.tan_half_v).powi(2))
                .sqrt();
            let margin = 2.0 * (rotation_bound * 0.5).sin() * distance;
            if clip_w.lo - margin < f64::from(NEAR_PLANE) + 1e-6
                || clip_w.hi + margin > f64::from(FAR_PLANE) - 1e-6
            {
                return false;
            }
        }
        // With positive homogeneous denominator `w > 0` across the whole
        // rectangle, each rational coordinate `N(x, y) / W(x, y)` is a convex
        // combination of its corner values (eliminating division wrapping while
        // still enclosing rounding at every corner via point intervals).
        let corner_local = |cx: f64, cy: f64| -> Option<(I, I)> {
            let (px, py) = (I::point(cx), I::point(cy));
            let wc = (px.scale(m[(2, 0)]) + py.scale(m[(2, 1)])).shift(m[(2, 2)]);
            if wc.lo <= 1e-12 {
                return None;
            }
            let lxc = (px.scale(m[(0, 0)]) + py.scale(m[(0, 1)])).shift(m[(0, 2)]) / wc;
            let lyc = (px.scale(m[(1, 0)]) + py.scale(m[(1, 1)])).shift(m[(1, 2)]) / wc;
            Some((lxc, lyc))
        };
        let corners: &[[f64; 2]] = if min[0] == max[0] {
            &[min, [min[0], max[1]]]
        } else if min[1] == max[1] {
            &[min, [max[0], min[1]]]
        } else {
            &[min, [max[0], min[1]], [min[0], max[1]], max]
        };
        let mut lx_lo = f64::INFINITY;
        let mut lx_hi = f64::NEG_INFINITY;
        let mut ly_lo = f64::INFINITY;
        let mut ly_hi = f64::NEG_INFINITY;
        for &[cx, cy] in corners {
            let Some((lxc, lyc)) = corner_local(cx, cy) else {
                return false;
            };
            lx_lo = lx_lo.min(lxc.lo);
            lx_hi = lx_hi.max(lxc.hi);
            ly_lo = ly_lo.min(lyc.lo);
            ly_hi = ly_hi.max(lyc.hi);
        }
        let lx = I {
            lo: lx_lo,
            hi: lx_hi,
        };
        let ly = I {
            lo: ly_lo,
            hi: ly_hi,
        };
        let u = lx.shift(0.5);
        let v = I::point(0.5) - ly;
        if !u.inside(1e-7, 1.0 - 1e-7) || !v.inside(1e-7, 1.0 - 1e-7) {
            return false;
        }
        let xn_num = u.scale(2.0).shift(-(0.5 + self.optics.cx));
        let yn_num = v.scale(2.0).shift(-(0.5 + self.optics.cy));
        let xn = if self.optics.fx > 0.0 {
            I::new(xn_num.lo / self.optics.fx, xn_num.hi / self.optics.fx)
        } else {
            xn_num / I::point(self.optics.fx)
        };
        let yn = if self.optics.fy > 0.0 {
            I::new(yn_num.lo / self.optics.fy, yn_num.hi / self.optics.fy)
        } else {
            yn_num / I::point(self.optics.fy)
        };
        if !xn.finite() || !yn.finite() {
            return false;
        }
        // g(x, y) = x * atan(r)/r has dg/dx = y^2*atan(r)/r^3 + x^2/(r^2*(1+r^2)) > 0
        // everywhere, and for x >= 0 (resp. x <= 0) is decreasing (resp. increasing) in |y|.
        // Evaluating g at the exact extremal corners eliminates the xn * (atan(r)/r)
        // interval dependency wrapping while preserving outward-rounded soundness.
        let ratio = |radius: f64| {
            if radius < 1e-10 {
                1.0
            } else {
                radius.atan() / radius
            }
        };
        let abs_min = |i: I| {
            if i.lo <= 0.0 && i.hi >= 0.0 {
                0.0
            } else {
                i.lo.abs().min(i.hi.abs())
            }
        };
        let equi_lo = |a: f64, b_abs: f64| -> f64 {
            let rad = (I::point(a).square() + I::point(b_abs).square()).sqrt();
            let bound = if a >= 0.0 {
                ratio(rad.hi) - 1e-12
            } else {
                ratio(rad.lo.max(0.0)) + 1e-12
            };
            I::point(bound).scale(a).lo
        };
        let equi_hi = |a: f64, b_abs: f64| -> f64 {
            let rad = (I::point(a).square() + I::point(b_abs).square()).sqrt();
            let bound = if a >= 0.0 {
                ratio(rad.lo.max(0.0)) + 1e-12
            } else {
                ratio(rad.hi) - 1e-12
            };
            I::point(bound).scale(a).hi
        };
        let (x_abs_min, x_abs_max) = (abs_min(xn), xn.abs_max());
        let (y_abs_min, y_abs_max) = (abs_min(yn), yn.abs_max());
        let ex = I {
            lo: equi_lo(xn.lo, if xn.lo <= 0.0 { y_abs_min } else { y_abs_max }),
            hi: equi_hi(xn.hi, if xn.hi >= 0.0 { y_abs_min } else { y_abs_max }),
        };
        let ey = I {
            lo: equi_lo(yn.lo, if yn.lo <= 0.0 { x_abs_min } else { x_abs_max }),
            hi: equi_hi(yn.hi, if yn.hi >= 0.0 { x_abs_min } else { x_abs_max }),
        };
        let (du, dv) = if self.optics.d == [0.0; 4] {
            (
                ex.scale(self.optics.fx).shift(self.optics.cx),
                ey.scale(self.optics.fy).shift(self.optics.cy),
            )
        } else {
            let r = (xn.square() + yn.square()).sqrt();
            if !r.finite() {
                return false;
            }
            let theta_hi = r.hi.atan() + 1e-12;
            if r.hi >= 1e-10 {
                // `kb4_forward_scale_with_correction` evaluates the unscaled
                // KB4 polynomial before blending by `correction`, so an
                // overflowing `d` produces `NaN` even when `correction == 0`.
                let t2_hi = theta_hi * theta_hi;
                let t4_hi = t2_hi * t2_hi;
                let t6_hi = t4_hi * t2_hi;
                let t8_hi = t4_hi * t4_hi;
                let raw_mag = 1.0
                    + self.optics.d[0].abs() * t2_hi
                    + self.optics.d[1].abs() * t4_hi
                    + self.optics.d[2].abs() * t6_hi
                    + self.optics.d[3].abs() * t8_hi;
                let max_theta_d = raw_mag * theta_hi;
                let max_full = max_theta_d / r.lo.max(1e-10);
                if !(2.0 * max_full + 2.0).is_finite() {
                    return false;
                }
            }
            if self.scaled_d == [0.0; 4] {
                (
                    ex.scale(self.optics.fx).shift(self.optics.cx),
                    ey.scale(self.optics.fy).shift(self.optics.cy),
                )
            } else {
                let t2 = I::new(r.lo.max(0.0).atan() - 1e-12, theta_hi).square();
                let mut polynomial = I::point(self.scaled_d[3]);
                for &k in self.scaled_d[..3].iter().rev() {
                    polynomial = (polynomial * t2).shift(k);
                }
                polynomial = (polynomial * t2).shift(1.0);
                if r.lo < 1e-10 {
                    // `kb4_forward_scale_with_correction` returns `1.0` for `r < 1e-10`.
                    polynomial = I {
                        lo: polynomial.lo.min(1.0),
                        hi: polynomial.hi.max(1.0),
                    };
                }
                (
                    (ex * polynomial)
                        .scale(self.optics.fx)
                        .shift(self.optics.cx),
                    (ey * polynomial)
                        .scale(self.optics.fy)
                        .shift(self.optics.cy),
                )
            }
        };
        du.inside(1e-7, 1.0 - 1e-7) && dv.inside(1e-7, 1.0 - 1e-7)
    }

    fn sample_uv(&self, [ndc_x, ndc_y]: [f64; 2]) -> Option<SurfaceUv> {
        // A singular MVP (edge-on plane) covers nothing.
        let m3_inv = self.m3_inv?;
        // Inverse rasterize to plane-local coordinates (homogeneous divide).
        let p = m3_inv * Vector3::new(ndc_x, ndc_y, 1.0);
        // p.z = 1 / clip_w: reject points at or behind the virtual camera
        // (clip_w <= 0), matching the GPU rasterizer's near/w clip. A plain
        // `p.z.abs()` guard would wrongly admit behind-camera geometry.
        if p.z <= 1e-12 {
            return None;
        }
        let local_x = p.x / p.z;
        let local_y = p.y / p.z;

        // Depth clip: the GPU rasterizer keeps only fragments with
        // `0 <= clip_z <= clip_w` (wgpu NDC z in [0, 1]); geometry within
        // NEAR_PLANE of the virtual camera is clipped. The 3x3 inverse dropped
        // z, so reconstruct `clip_z` from the z-row and `clip_w = 1 / p.z`.
        // Without this, a plane closer than NEAR_PLANE (tiny camera_axis_offset
        // or an extreme FOV) is gathered by the CPU but clipped by the GPU.
        let clip_w = 1.0 / p.z;
        let clip_z = self.z_row.0 * local_x + self.z_row.1 * local_y + self.z_row.2;
        if self.clip_depth && (clip_z < 0.0 || clip_z > clip_w) {
            return None;
        }

        self.optics.sample_plane([local_x, local_y])
    }
}

/// Calibration-constant scene and lens state for allocation-free L-shape map sweeps.
pub(crate) struct PreparedLShape {
    scene: PlaneScene,
    opengl_to_wgpu: Matrix4<f32>,
    optics: [NormalizedLens; 2],
    scaled_d: [[f64; 4]; 2],
    tilt: f32,
    roll: f32,
    out_aspect: f32,
}

/// Cell-constant `(yaw, pitch)` view transform for FOV bisection.
pub(crate) struct PreparedLShapeCell {
    view: Matrix4<f32>,
}

impl PreparedLShape {
    pub(crate) fn new(
        projection: &LShape,
        lenses: &[Lens],
        framing: &Framing,
        viewport_size: &ViewportSize,
    ) -> Self {
        let scene = projection.scene(
            framing,
            [lenses[0].aspect_ratio(), lenses[1].aspect_ratio()],
        );
        let optics = [
            NormalizedLens::new(&lenses[0]),
            NormalizedLens::new(&lenses[1]),
        ];
        let scaled_d = [
            optics[0].d.map(|k| k * optics[0].correction),
            optics[1].d.map(|k| k * optics[1].correction),
        ];
        Self {
            scene,
            opengl_to_wgpu: opengl_to_wgpu_matrix(),
            optics,
            scaled_d,
            tilt: framing.tilt as f32,
            roll: framing.roll as f32,
            out_aspect: viewport_size.aspect_ratio(),
        }
    }

    pub(crate) fn prepare_cell(&self, yaw: f32, pitch: f32) -> PreparedLShapeCell {
        PreparedLShapeCell {
            view: view_matrix(&self.scene.camera, yaw, pitch, self.tilt, self.roll),
        }
    }

    pub(crate) fn plane_maps(&self, cell: &PreparedLShapeCell, fov_degrees: f32) -> [PlaneMap; 2] {
        // Compute the exact same f32 projection * view * model product and 3x3
        // inverse as `l_shape_plane_maps` so nearly edge-on planes cannot
        // diverge from the fresh renderer's floating-point rounding.
        let fov = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees,
        }
        .render_fov();
        let projection = self.opengl_to_wgpu
            * Perspective3::new(self.out_aspect, fov.to_radians(), NEAR_PLANE, FAR_PLANE)
                .to_homogeneous();
        let view_projection = projection * cell.view;
        [
            PlaneMap::from_view_projection(
                self.scene.models[0],
                &view_projection,
                self.optics[0],
                self.scaled_d[0],
            ),
            PlaneMap::from_view_projection(
                self.scene.models[1],
                &view_projection,
                self.optics[1],
                self.scaled_d[1],
            ),
        ]
    }
}

/// Build the two L-shape plane maps `(left, right)` for one frame.
///
/// Reuses the same scene geometry, view matrix, and perspective projection as
/// the GPU stitch pass, so the CPU and GPU sample the identical source UV for
/// every output pixel (up to f32/f64 precision).
fn l_shape_plane_maps(
    projection: &LShape,
    lenses: &[Lens],
    framing: &Framing,
    viewport_size: &ViewportSize,
    pose: RenderPose,
) -> (PlaneMap, PlaneMap) {
    let scene = projection.scene(
        framing,
        [lenses[0].aspect_ratio(), lenses[1].aspect_ratio()],
    );

    let out_aspect = viewport_size.aspect_ratio();
    let projection = opengl_to_wgpu_matrix()
        * Perspective3::new(
            out_aspect,
            pose.render_fov().to_radians(),
            NEAR_PLANE,
            FAR_PLANE,
        )
        .to_homogeneous();
    let view = view_matrix(
        &scene.camera,
        pose.yaw,
        pose.pitch,
        framing.tilt as f32,
        framing.roll as f32,
    );
    let view_projection = projection * view;

    let left = PlaneMap::new(
        scene.models[0],
        &view_projection,
        &lenses[0],
        lenses[0].correction as f64,
    );
    let right = PlaneMap::new(
        scene.models[1],
        &view_projection,
        &lenses[1],
        lenses[1].correction as f64,
    );
    (left, right)
}

impl ProjectionGeometry for LShape {
    fn source_rays(
        &self,
        camera: CameraIndex,
        lenses: &[Lens],
        framing: &Framing,
    ) -> Result<super::SourceRays, SourceMapError> {
        let lens = NormalizedLens::new(lenses.get(camera).ok_or(SourceMapError::InvalidCamera)?);
        let inverse = crate::lens::inverse::Inverse::new(&lens.d, lens.correction)
            .ok_or(SourceMapError::NoDirection)?;
        let models = self.plane_models([
            lenses[0].width as f64 / lenses[0].height as f64,
            lenses[1].width as f64 / lenses[1].height as f64,
        ]);
        let model = models[camera];
        let eye = Vector3::new(framing.axis_offset, 0.0, framing.axis_offset);
        Ok(Box::new(move |point| {
            let [x, y] = lens.unproject(point, &inverse)?;
            lens.sample_plane([x, y])?;
            let p = model * nalgebra::Vector4::new(x, y, 0.0, 1.0);
            (p.xyz() - eye).try_normalize(1e-12)
        }))
    }

    fn source_correspondence(
        &self,
        from: CameraIndex,
        to: CameraIndex,
        lenses: &[Lens],
        framing: &Framing,
    ) -> Result<super::SourceCorrespondence, SourceMapError> {
        let models = self.plane_models([
            f64::from(lenses[0].width) / f64::from(lenses[0].height),
            f64::from(lenses[1].width) / f64::from(lenses[1].height),
        ]);
        let target_inverse = models[to]
            .try_inverse()
            .ok_or(SourceMapError::NoDirection)?;
        let transfer = target_inverse * models[from];
        let axis = framing.axis_offset;
        let eye = target_inverse * nalgebra::Vector4::new(axis, 0.0, axis, 1.0);
        if !eye.z.is_finite() || eye.z.abs() < 1e-12 {
            return Err(SourceMapError::NoDirection);
        }
        let source = NormalizedLens::new(&lenses[from]);
        let target = NormalizedLens::new(&lenses[to]);
        let inverse = crate::lens::inverse::Inverse::new(&source.d, source.correction)
            .ok_or(SourceMapError::NoDirection)?;
        Ok(super::SourceCorrespondence::new(move |point| {
            let local = source.unproject(point, &inverse)?;
            source.sample_plane(local)?;
            let p = transfer * nalgebra::Vector4::new(local[0], local[1], 0.0, 1.0);
            let ray = p - eye;
            let distance = -eye.z / ray.z;
            if !distance.is_finite() || distance <= 0.0 {
                return None;
            }
            let uv = target.sample_plane([eye.x + distance * ray.x, eye.y + distance * ray.y])?;
            Some([uv.u, uv.v])
        }))
    }

    fn name(&self) -> &'static str {
        "l-shape-stereo-2camera"
    }

    fn camera_count(&self) -> usize {
        2
    }

    fn virtual_camera(&self, framing: &Framing) -> VirtualCamera {
        let axis = framing.axis_offset as f32;
        VirtualCamera::new(&[axis, 0.0, axis], &[-axis, 0.0, -axis])
    }

    fn map_source_point(
        &self,
        camera: CameraIndex,
        point: [f32; 2],
        lenses: &[Lens],
        framing: &Framing,
    ) -> Result<crate::geometry::YawPitch, SourceMapError> {
        let lens = lenses.get(camera).ok_or(SourceMapError::InvalidCamera)?;
        let scene = self.scene(
            framing,
            [lenses[0].aspect_ratio(), lenses[1].aspect_ratio()],
        );
        let plane_uv = inverse_fisheye(f64::from(point[0]), f64::from(point[1]), lens)
            .ok_or(SourceMapError::NoDirection)?;
        let world_point = plane_uv_to_world(plane_uv, camera, &scene);
        let direction = (world_point - scene.camera.eye).normalize();
        if !direction.iter().all(|v| v.is_finite()) {
            return Err(SourceMapError::NoDirection);
        }
        Ok(scene.camera.direction_to_yaw_pitch(&direction))
    }

    fn surface_maps(&self, ctx: &ProjectionContext) -> Vec<(Box<dyn SurfaceMap>, BlendRule)> {
        let (mut left, mut right) =
            l_shape_plane_maps(self, ctx.lenses, ctx.framing, ctx.viewport_size, ctx.pose);
        left.clip_depth = ctx.clip_depth;
        right.clip_depth = ctx.clip_depth;
        vec![
            (Box::new(left), BlendRule::Opaque),
            (
                Box::new(right),
                BlendRule::Smoothstep {
                    width: self.blend_width as f64,
                    offset: self.seam_offset as f64,
                },
            ),
        ]
    }

    #[cfg(feature = "gpu")]
    fn gpu_program(&self) -> Option<crate::render::GpuProgram> {
        Some(crate::render::GpuProgram {
            wgsl: concat!(
                include_str!("../shaders/video_sampling.wgsl"),
                include_str!("../shaders/lens_mapping.wgsl"),
                include_str!("../shaders/fisheye.wgsl")
            ),
            vs_entry: "vs_main",
            fs_entry: "fs_main",
            // Seam transition: the right plane's smoothstep alpha blends
            // over the opaque left base (matches BlendRule ordering).
            blend: wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            },
            pass: crate::render::GpuPass::Planes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn topo(intersect: f64) -> LShape {
        LShape {
            intersect,
            x_ty: 0.0,
            x_rz: 0.0,
            z_rx: 0.0,
            x_rx: 0.0,
            z_rz: 0.0,
            blend_width: 0.05,
            seam_offset: 0.0,
        }
    }

    fn framing(axis_offset: f64) -> Framing {
        Framing {
            axis_offset,
            tilt: 0.0,
            roll: 0.0,
        }
    }

    #[test]
    fn correspondence_matches_rendered_overlap_in_both_directions() {
        let mut lenses = vec![
            Lens::fisheye(
                3840,
                2160,
                1796.32,
                1650.0,
                1919.37,
                1063.17,
                [0.0342, 0.0677, -0.0741, 0.0299],
            ),
            Lens::fisheye(
                3840,
                2880,
                1801.0,
                1740.0,
                1900.0,
                1450.0,
                [0.031, 0.061, -0.07, 0.028],
            ),
        ];
        lenses[1].correction = 0.65;
        let mut shape = topo(0.54);
        shape.x_ty = 0.007;
        shape.x_rz = 0.01;
        shape.z_rx = -0.012;
        shape.x_rx = 0.009;
        shape.z_rz = -0.007;
        let mut framing = framing(0.28);
        let viewport = ViewportSize {
            width: 640,
            height: 480,
        };
        let maps = [
            shape
                .source_correspondence(0, 1, &lenses, &framing)
                .unwrap(),
            shape
                .source_correspondence(1, 0, &lenses, &framing)
                .unwrap(),
        ];
        let mut samples = 0;
        for (tilt, roll) in [(0.0, 0.0), (0.17, -0.23)] {
            framing.tilt = tilt;
            framing.roll = roll;
            for (yaw, pitch, fov_degrees) in
                [(-0.3, -0.12, 100.0), (0.0, 0.0, 75.0), (0.3, 0.15, 110.0)]
            {
                let (left, right) = l_shape_plane_maps(
                    &shape,
                    &lenses,
                    &framing,
                    &viewport,
                    RenderPose {
                        yaw,
                        pitch,
                        fov_degrees,
                    },
                );
                for y in (0..viewport.height).step_by(7) {
                    for x in (0..viewport.width).step_by(7) {
                        let ndc = viewport.pixel_ndc(x, y);
                        if let (Some(a), Some(b)) = (left.sample_uv(ndc), right.sample_uv(ndc)) {
                            for (map, source, target) in [(&maps[0], a, b), (&maps[1], b, a)] {
                                let result = map.map([source.u, source.v]).unwrap();
                                let error = (result[0] - target.u).hypot(result[1] - target.v);
                                assert!(
                                    error < 2e-6,
                                    "source={source:?}, target={target:?}, error={error}"
                                );
                                samples += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(samples > 5000, "only {samples} comparisons");
    }

    #[test]
    fn correspondence_preserves_small_placement_changes() {
        let lenses = [
            Lens::fisheye(1920, 1080, 1000.0, 1000.0, 960.0, 540.0, [0.0; 4]),
            Lens::fisheye(1920, 1080, 1000.0, 1000.0, 960.0, 540.0, [0.0; 4]),
        ];
        let shape = topo(0.54);
        let frame = framing(0.28);
        let mut checked = 0;
        for parameter in 0..7 {
            for point in [[0.75, 0.4], [0.75, 0.6], [0.85, 0.5]] {
                let derivative = |step: f64| -> Option<[f64; 2]> {
                    let mut mapped = Vec::new();
                    for sign in [-1.0, 1.0] {
                        let mut shape = shape.clone();
                        let mut frame = frame.clone();
                        let value = match parameter {
                            0 => &mut shape.intersect,
                            1 => &mut shape.x_ty,
                            2 => &mut shape.x_rz,
                            3 => &mut shape.x_rx,
                            4 => &mut shape.z_rx,
                            5 => &mut shape.z_rz,
                            _ => &mut frame.axis_offset,
                        };
                        *value += sign * step;
                        mapped.push(
                            shape
                                .source_correspondence(0, 1, &lenses, &frame)
                                .ok()?
                                .map(point)?,
                        );
                    }
                    Some(std::array::from_fn(|i| {
                        (mapped[1][i] - mapped[0][i]) / (2.0 * step)
                    }))
                };
                let coarse = derivative(1e-5).expect("interior overlap point");
                let fine = derivative(1e-7).expect("interior overlap point");
                for (a, b) in coarse.into_iter().zip(fine) {
                    assert!(
                        (a - b).abs() < 1e-5 * a.abs().max(1.0),
                        "parameter={parameter}, coarse={a}, fine={b}"
                    );
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 21);
    }

    #[test]
    fn correspondence_rejects_invalid_points_and_camera_indices() {
        let cal = crate::stitch::test_support::calib(1920, 1080);
        for (from, to) in [(2, 0), (0, 2), (usize::MAX, 0)] {
            assert!(matches!(
                cal.source_correspondence(from, to),
                Err(SourceMapError::InvalidCamera)
            ));
        }
        let map = cal.source_correspondence(0, 0).unwrap();
        for point in [
            [f64::NAN, 0.5],
            [0.5, f64::INFINITY],
            [-0.01, 0.5],
            [0.5, 1.01],
        ] {
            assert!(map.map(point).is_none());
        }
        let source = [0.5, 0.5];
        let result = map.map(source).unwrap();
        assert!((result[0] - source[0]).hypot(result[1] - source[1]) < 1e-9);
    }

    #[test]
    fn correspondence_rejects_geometry_behind_source_ray() {
        let lens = Lens::fisheye(1920, 1080, 1000.0, 1000.0, 960.0, 540.0, [0.0; 4]);
        let shape = topo(0.5);
        let lenses = [lens.clone(), lens];
        // From the left plane centre (z=.25), this ray from (.1,0,.1)
        // travels toward increasing z. The right plane lies behind it at z=0.
        let map = shape
            .source_correspondence(0, 1, &lenses, &framing(0.1))
            .unwrap();
        assert!(map.map([0.5, 0.5]).is_none());
    }

    #[test]
    fn geometry_from_default_layout() {
        let geom = topo(0.5).scene(&framing(0.25), [16.0 / 9.0; 2]);

        // Half offset = 0.5 * (1 - 0.5) = 0.25
        assert!((geom.models[0][(2, 3)] - 0.25).abs() < 1e-5);
        assert!((geom.models[1][(0, 3)] - 0.25).abs() < 1e-5);
        assert!((geom.camera.eye.x - 0.25).abs() < 1e-5);
        assert!((geom.camera.eye.z - 0.25).abs() < 1e-5);
        for model in geom.models {
            assert!((model.column(1).norm() - 9.0 / 16.0).abs() < 1e-5);
        }
    }

    #[test]
    fn geometry_with_corrections() {
        let projection = LShape {
            intersect: 0.55,
            x_ty: 0.005,
            x_rz: 0.008,
            z_rx: -0.004,
            x_rx: 0.0,
            z_rz: 0.0,
            blend_width: 0.05,
            seam_offset: 0.0,
        };

        let geom = projection.scene(&framing(0.24), [16.0 / 9.0; 2]);

        // Right plane should have the x_ty correction
        assert!((geom.models[1][(1, 3)] - 0.005).abs() < 1e-5);
        // Rotations should be applied
        assert!((geom.models[1][(1, 0)] - 0.008_f32.sin()).abs() < 1e-5);
        assert!((geom.models[0][(2, 1)] - (-0.004_f32).sin() * 9.0 / 16.0).abs() < 1e-5);
    }

    #[test]
    fn rejects_axis_offsets_that_overflow_the_camera_length() {
        for offset in [1e20, f64::MAX] {
            assert!(matches!(
                topo(0.5).validate(&framing(offset)),
                Err(CalibrationError::NonFiniteFloat { .. })
            ));
        }
    }

    #[test]
    fn geometry_with_independent_aspects() {
        for aspects in [[4.0 / 3.0, 16.0 / 9.0], [16.0 / 9.0, 4.0 / 3.0]] {
            let geom = topo(0.5).scene(&framing(0.25), aspects);
            for (model, aspect) in geom.models.iter().zip(aspects) {
                assert!((model.column(0).norm() - 1.0).abs() < 1e-5);
                assert!((model.column(1).norm() - 1.0 / aspect).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn inverse_fisheye_keeps_optical_center_fixed() {
        let lens = Lens::fisheye(
            3840,
            2160,
            1796.32,
            1797.22,
            1919.37,
            1063.17,
            [0.0342, 0.0677, -0.0741, 0.0299],
        );
        let cx = lens.cx / lens.width as f64;
        let cy = lens.cy / lens.height as f64;
        let actual = inverse_fisheye(cx, cy, &lens).unwrap();
        assert!((actual.0 - cx).abs() < 1e-6);
        assert!((actual.1 - cy).abs() < 1e-6);
    }

    #[test]
    fn inverse_fisheye_is_identity_at_zero_distortion_center() {
        let lens = Lens::fisheye(1920, 1080, 960.0, 540.0, 960.0, 540.0, [0.0; 4]);
        let actual = inverse_fisheye(0.5, 0.5, &lens).unwrap();
        assert!((actual.0 - 0.5).abs() < 1e-6);
        assert!((actual.1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn inverse_fisheye_round_trips_render_correction() {
        let mut lens = Lens::fisheye(
            3840,
            2160,
            1796.32,
            1650.0,
            1919.37,
            1063.17,
            [0.0342, 0.0677, -0.0741, 0.0299],
        );
        let fx = lens.fx / lens.width as f64;
        let fy = lens.fy / lens.height as f64;
        let cx = lens.cx / lens.width as f64;
        let cy = lens.cy / lens.height as f64;
        for correction in [0.0, 0.4, 1.0] {
            lens.correction = correction;
            for ix in 0..=20 {
                for iy in 0..=20 {
                    let source = (ix as f64 / 20.0, iy as f64 / 20.0);
                    let (u, v) = inverse_fisheye(source.0, source.1, &lens).unwrap();
                    let x = (u - cx) / fx;
                    let y = (v - cy) / fy;
                    let scale = kb4::kb4_forward_scale_with_correction(
                        x.hypot(y),
                        &lens.distortion,
                        correction as f64,
                    );
                    let error = ((fx * x * scale + cx - source.0) * lens.width as f64)
                        .hypot((fy * y * scale + cy - source.1) * lens.height as f64);
                    assert!(
                        error < 1e-6,
                        "correction={correction}, source={source:?}, error={error}px"
                    );
                }
            }
        }
    }

    #[test]
    fn inverse_fisheye_rejects_unsolved_and_invalid_points() {
        let mut lens = Lens::fisheye(
            3840,
            2160,
            1796.32,
            1797.22,
            1919.37,
            1063.17,
            [-0.3, 0.0, 0.0, 0.0],
        );
        // This source radius exceeds the polynomial's maximum on [0, pi/2).
        assert!(inverse_fisheye(0.02, 0.308, &lens).is_none());
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(inverse_fisheye(invalid, 0.5, &lens).is_none());
            assert!(inverse_fisheye(0.5, invalid, &lens).is_none());
        }
        lens.correction = 0.0;
        // Zero-polynomial inversion still requires an angle below pi/2.
        assert!(inverse_fisheye(2.0, 0.5, &lens).is_none());
    }

    #[test]
    fn covered_pixels_return_uv_in_range() {
        let cfg = ViewportSize::default();
        let cal = crate::stitch::test_support::calib(1920, 1080);
        let projection = cal.projection.l_shape().unwrap();
        let (left, right) = l_shape_plane_maps(
            projection,
            &cal.lenses,
            &cal.framing,
            &cfg,
            RenderPose::default(),
        );
        // Across the output, every covered pixel must report a UV inside [0,1],
        // and at least one plane must cover a healthy fraction of the frame.
        let mut covered = 0usize;
        for y in (0..cfg.height).step_by(17) {
            for x in (0..cfg.width).step_by(17) {
                for m in [&left, &right] {
                    if let Some(s) = m.sample_uv(cfg.pixel_ndc(x, y)) {
                        assert!((0.0..=1.0).contains(&s.u) && (0.0..=1.0).contains(&s.v));
                        covered += 1;
                    }
                }
            }
        }
        assert!(
            covered > 0,
            "expected the planes to cover part of the output"
        );
    }

    #[test]
    fn plane_map_covers_ndc_is_sound_across_random_boxes() {
        let cfg = ViewportSize::default();
        let mut cal = crate::stitch::test_support::calib(1920, 1080);
        cal.framing.tilt = 0.27;
        cal.framing.roll = -0.19;

        let mut seed = 0x51a7_9b3c_2f10_4e81u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };

        for correction in [0.0f32, 0.5, 1.0] {
            for lens in &mut cal.lenses {
                lens.correction = correction;
            }
            let projection = cal.projection.l_shape().unwrap();
            let (left, right) = l_shape_plane_maps(
                projection,
                &cal.lenses,
                &cal.framing,
                &cfg,
                RenderPose {
                    yaw: 0.12,
                    pitch: -0.08,
                    fov_degrees: 75.0,
                },
            );
            let mut certified = 0usize;
            for m in [&left, &right] {
                for _ in 0..300 {
                    let x0 = next() * 2.0 - 1.0;
                    let y0 = next() * 2.0 - 1.0;
                    let dx = next() * 0.6;
                    let dy = next() * 0.6;
                    let min = [(x0 - dx).max(-1.0), (y0 - dy).max(-1.0)];
                    let max = [(x0 + dx).min(1.0), (y0 + dy).min(1.0)];
                    if m.covers_ndc(min, max, 0.0) {
                        certified += 1;
                        for ix in 0..=4 {
                            let fx = ix as f64 / 4.0;
                            let x = min[0] + (max[0] - min[0]) * fx;
                            for iy in 0..=4 {
                                let fy = iy as f64 / 4.0;
                                let y = min[1] + (max[1] - min[1]) * fy;
                                assert!(
                                    m.sample_uv([x, y]).is_some(),
                                    "covers_ndc certified uncovered point ({x}, {y}) in ({min:?}, {max:?}) (correction={correction})"
                                );
                            }
                        }
                    }
                }
            }
            assert!(
                certified > 0,
                "expected some random boxes to certify for correction={correction}"
            );
        }
    }

    #[test]
    fn prepared_l_shape_matches_fresh_maps_on_edge_on_plane() {
        let cfg = ViewportSize {
            width: 1920,
            height: 1080,
        };
        let lens = Lens {
            width: 1920,
            height: 1080,
            fx: 480.0,
            fy: 270.0,
            cx: 960.0,
            cy: 540.0,
            distortion: [0.0; 4],
            correction: 0.0,
        };
        let lenses = [lens.clone(), lens];
        let framing = Framing {
            axis_offset: 0.24,
            tilt: 0.0,
            roll: 0.0,
        };
        let projection = LShape {
            intersect: 0.8,
            x_ty: -0.7758546371620935,
            x_rz: 0.0,
            z_rx: 0.0,
            x_rx: 0.3,
            z_rz: 0.0,
            blend_width: DEFAULT_BLEND_WIDTH,
            seam_offset: 0.0,
        };
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 150.0,
        };

        let (fresh_left, fresh_right) =
            l_shape_plane_maps(&projection, &lenses, &framing, &cfg, pose);
        let prepared = PreparedLShape::new(&projection, &lenses, &framing, &cfg);
        let cell = prepared.prepare_cell(pose.yaw, pose.pitch);
        let [prep_left, prep_right] = prepared.plane_maps(&cell, pose.fov_degrees);

        for (fresh, prep) in [(&fresh_left, &prep_left), (&fresh_right, &prep_right)] {
            assert_eq!(fresh.m3_inv, prep.m3_inv);
            assert_eq!(fresh.z_row, prep.z_row);
            assert_eq!(fresh.depth_coeff, prep.depth_coeff);
            assert_eq!(fresh.tan_half_h.to_bits(), prep.tan_half_h.to_bits());
            assert_eq!(fresh.tan_half_v.to_bits(), prep.tan_half_v.to_bits());
        }

        // Regression counterexample: scaling a unit-FOV f64 inverse diverged on
        // this nearly edge-on right plane and certified an uncovered NDC point.
        let point = [-0.06251415950976259, -0.35845615419670246];
        assert!(fresh_left.sample_uv(point).is_none());
        assert!(fresh_right.sample_uv(point).is_none());
        assert!(!prep_left.covers_ndc(point, point, 0.0123));
        assert!(!prep_right.covers_ndc(point, point, 0.0123));
    }

    #[test]
    fn covers_ndc_rejects_unscaled_kb4_overflow_at_zero_correction() {
        let cfg = ViewportSize {
            width: 1920,
            height: 1080,
        };
        let make_lens = |cx| Lens {
            width: 1920,
            height: 1080,
            fx: 384.0,
            fy: 216.0,
            cx,
            cy: 540.0,
            distortion: [0.0, 0.0, 0.0, f64::MAX],
            correction: 0.0,
        };
        let lenses = [make_lens(550.0), make_lens(1100.0)];
        let framing = Framing {
            axis_offset: 0.24,
            tilt: 0.0,
            roll: 0.0,
        };
        let projection = LShape {
            intersect: 1.0,
            x_ty: 0.0,
            x_rz: 0.0,
            z_rx: 0.0,
            x_rx: 0.0,
            z_rz: 0.0,
            blend_width: DEFAULT_BLEND_WIDTH,
            seam_offset: 0.0,
        };
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 75.0,
        };

        let (left, right) = l_shape_plane_maps(&projection, &lenses, &framing, &cfg, pose);
        let a = [-0.3, 0.35];
        let b = [0.3, 0.35];
        let mid = [0.0, 0.35];

        assert!(left.sample_uv(a).is_some() || right.sample_uv(a).is_some());
        assert!(left.sample_uv(b).is_some() || right.sample_uv(b).is_some());
        assert!(left.sample_uv(mid).is_none());
        assert!(right.sample_uv(mid).is_none());
        assert!(!left.covers_ndc(a, b, 0.0123));
        assert!(!right.covers_ndc(a, b, 0.0123));
    }
}
