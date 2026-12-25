//! Fast dynamic-viewport CPU tile renderer: direct 4:2:0 YUV output and fused stripe-local RGB.
//!
//! Renders `16×16` quadratic-stencil tiles (plus adaptive `8×8`/`4×4`/`ExactPixel` leaves)
//! directly into pooled `NV12` or planar `YUV420P` buffers via:
//! - **Direct YUV path** (ungraded, no active tone-map/color-match, matching matrix):
//!   Q16 integer bilinear luma + row-pair vertical-midpoint bilinear chroma, with optional
//!   4-tap YUV RGSS under minification and SIMD-batched interior luma sampling (`AVX2`/`NEON`).
//! - **Fused stripe-local RGB path** (graded, HDR tone-mapped, color-matched, or matrix-converting):
//!   renders into a thread-local L2-resident `width × 16 × 3` RGB scratch buffer using prepared
//!   1D color curves and packs immediately with cosited-left `[1,2,1]/4 × [1,1]/2` chroma.

use std::cell::RefCell;

use crate::projection::camera_rig::RigEval;
use crate::render::color::{YuvColor, YuvSampleFormat};
use crate::render::nv12_cpu::{pack_rgb_stripe_to_nv12, pack_rgb_stripe_to_yuv420p};
use crate::render::planes::{Nv12Planes, P010Planes, Yuv420pPlanes};
use crate::sink::HostOutputPlanesMut;

use super::CpuRenderQuality;
use super::fast_color::{ColorMatchRgb, FastYuvToRgb, PreparedOutputColor};
use super::pool::CpuWorkerPool;
use super::tile_plan::{
    CameraPlaneMap, FrameGeometry, GeometryKind, TILE_SIZE, TileLeaf, eval_quad_1d,
    step_quad_row_q16,
};

/// Squared minification thresholds matching `shaders/video_sampling.wgsl`.
const RGSS_MIN_SQ: f64 = 1.8225;
const RGSS_FULL_SQ: f64 = 4.0;
const RGSS_INV_SPAN: f64 = 1.0 / (RGSS_FULL_SQ - RGSS_MIN_SQ);

/// Canonical 4-tap rotated-grid supersampling sub-pixel offsets.
const RGSS_OFFSETS: [(f64, f64); 4] = [
    (-0.375, -0.125),
    (0.125, -0.375),
    (-0.125, 0.375),
    (0.375, 0.125),
];

/// Borrowed host source planes across all physical streams for one frame.
#[derive(Clone, Copy)]
pub(crate) enum FastSourcePlanes<'a> {
    Nv12(&'a [Nv12Planes<'a>]),
    Yuv420p(&'a [Yuv420pPlanes<'a>]),
    P010(&'a [P010Planes<'a>]),
}

impl<'a> FastSourcePlanes<'a> {
    #[inline]
    pub(crate) fn sample_format(&self) -> YuvSampleFormat {
        match self {
            Self::Nv12(_) | Self::Yuv420p(_) => YuvSampleFormat::Unorm8,
            Self::P010(_) => YuvSampleFormat::P010,
        }
    }

    #[inline]
    fn y_slice_and_stride_u8(&self, stream: usize, sw: usize) -> (&'a [u8], usize) {
        match self {
            Self::Nv12(p) => (p[stream].y, p[stream].y_stride),
            Self::Yuv420p(p) => (p[stream].y, sw),
            Self::P010(_) => unreachable!("P010 uses 16-bit slices"),
        }
    }

    /// Sample interior luma (`0..=255` for 8-bit, `0..=1023` for P010) at Q16 coords.
    #[inline]
    fn sample_y_interior(&self, stream: usize, sw: usize, x_fp: i32, y_fp: i32) -> i32 {
        let ix = (x_fp >> 16) as usize;
        let iy = (y_fp >> 16) as usize;
        let fx = (x_fp >> 8) & 255;
        let fy = (y_fp >> 8) & 255;
        match self {
            Self::Nv12(p) => {
                let y = p[stream].y;
                let stride = p[stream].y_stride;
                let base = iy * stride + ix;
                bilerp_i32(
                    i32::from(y[base]),
                    i32::from(y[base + 1]),
                    i32::from(y[base + stride]),
                    i32::from(y[base + stride + 1]),
                    fx,
                    fy,
                )
            }
            Self::Yuv420p(p) => {
                let y = p[stream].y;
                let base = iy * sw + ix;
                bilerp_i32(
                    i32::from(y[base]),
                    i32::from(y[base + 1]),
                    i32::from(y[base + sw]),
                    i32::from(y[base + sw + 1]),
                    fx,
                    fy,
                )
            }
            Self::P010(p) => {
                let y = p[stream].y;
                let base = iy * sw + ix;
                bilerp_i32(
                    i32::from(y[base] >> 6),
                    i32::from(y[base + 1] >> 6),
                    i32::from(y[base + sw] >> 6),
                    i32::from(y[base + sw + 1] >> 6),
                    fx,
                    fy,
                )
            }
        }
    }

    /// Sample clamped luma at Q16 coords respecting tile clamp box `[min_x, min_y, max_x, max_y]`.
    #[inline]
    fn sample_y_clamped(
        &self,
        stream: usize,
        sw: usize,
        sh: usize,
        clamp_fp: [i32; 4],
        x_fp: i32,
        y_fp: i32,
    ) -> i32 {
        let x = x_fp.clamp(clamp_fp[0], clamp_fp[2]);
        let y = y_fp.clamp(clamp_fp[1], clamp_fp[3]);
        let ix = ((x >> 16) as usize).min(sw - 1);
        let iy = ((y >> 16) as usize).min(sh - 1);
        let jx = (ix + 1).min(sw - 1);
        let jy = (iy + 1).min(sh - 1);
        let fx = (x >> 8) & 255;
        let fy = (y >> 8) & 255;
        match self {
            Self::Nv12(p) => {
                let src = p[stream].y;
                let stride = p[stream].y_stride;
                let r0 = iy * stride;
                let r1 = jy * stride;
                bilerp_i32(
                    i32::from(src[r0 + ix]),
                    i32::from(src[r0 + jx]),
                    i32::from(src[r1 + ix]),
                    i32::from(src[r1 + jx]),
                    fx,
                    fy,
                )
            }
            Self::Yuv420p(p) => {
                let src = p[stream].y;
                let r0 = iy * sw;
                let r1 = jy * sw;
                bilerp_i32(
                    i32::from(src[r0 + ix]),
                    i32::from(src[r0 + jx]),
                    i32::from(src[r1 + ix]),
                    i32::from(src[r1 + jx]),
                    fx,
                    fy,
                )
            }
            Self::P010(p) => {
                let src = p[stream].y;
                let r0 = iy * sw;
                let r1 = jy * sw;
                bilerp_i32(
                    i32::from(src[r0 + ix] >> 6),
                    i32::from(src[r0 + jx] >> 6),
                    i32::from(src[r1 + ix] >> 6),
                    i32::from(src[r1 + jx] >> 6),
                    fx,
                    fy,
                )
            }
        }
    }

    /// Sample interior bilinear `(cb, cr)` at chroma Q16 coords `(cx_fp, cy_fp)`.
    #[inline]
    fn sample_uv_interior(&self, stream: usize, sw: usize, cx_fp: i32, cy_fp: i32) -> (i32, i32) {
        let cw = sw / 2;
        let ix = (cx_fp >> 16) as usize;
        let iy = (cy_fp >> 16) as usize;
        let fx = (cx_fp >> 8) & 255;
        let fy = (cy_fp >> 8) & 255;
        match self {
            Self::Nv12(p) => {
                let uv = p[stream].uv;
                let stride = p[stream].uv_stride;
                let b0 = iy * stride + ix * 2;
                let b1 = b0 + stride;
                let cb = bilerp_i32(
                    i32::from(uv[b0]),
                    i32::from(uv[b0 + 2]),
                    i32::from(uv[b1]),
                    i32::from(uv[b1 + 2]),
                    fx,
                    fy,
                );
                let cr = bilerp_i32(
                    i32::from(uv[b0 + 1]),
                    i32::from(uv[b0 + 3]),
                    i32::from(uv[b1 + 1]),
                    i32::from(uv[b1 + 3]),
                    fx,
                    fy,
                );
                (cb, cr)
            }
            Self::Yuv420p(p) => {
                let u = p[stream].u;
                let v = p[stream].v;
                let b0 = iy * cw + ix;
                let b1 = b0 + cw;
                let cb = bilerp_i32(
                    i32::from(u[b0]),
                    i32::from(u[b0 + 1]),
                    i32::from(u[b1]),
                    i32::from(u[b1 + 1]),
                    fx,
                    fy,
                );
                let cr = bilerp_i32(
                    i32::from(v[b0]),
                    i32::from(v[b0 + 1]),
                    i32::from(v[b1]),
                    i32::from(v[b1 + 1]),
                    fx,
                    fy,
                );
                (cb, cr)
            }
            Self::P010(p) => {
                let uv = p[stream].uv;
                let b0 = iy * sw + ix * 2;
                let b1 = b0 + sw;
                let cb = bilerp_i32(
                    i32::from(uv[b0] >> 6),
                    i32::from(uv[b0 + 2] >> 6),
                    i32::from(uv[b1] >> 6),
                    i32::from(uv[b1 + 2] >> 6),
                    fx,
                    fy,
                );
                let cr = bilerp_i32(
                    i32::from(uv[b0 + 1] >> 6),
                    i32::from(uv[b0 + 3] >> 6),
                    i32::from(uv[b1 + 1] >> 6),
                    i32::from(uv[b1 + 3] >> 6),
                    fx,
                    fy,
                );
                (cb, cr)
            }
        }
    }

    /// Sample clamped bilinear `(cb, cr)` at chroma Q16 coords respecting tile chroma clamp box.
    #[inline]
    fn sample_uv_clamped(
        &self,
        stream: usize,
        sw: usize,
        sh: usize,
        clamp_c_fp: [i32; 4],
        cx_fp: i32,
        cy_fp: i32,
    ) -> (i32, i32) {
        let (cw, ch) = (sw / 2, sh / 2);
        let cx = cx_fp.clamp(clamp_c_fp[0], clamp_c_fp[2]);
        let cy = cy_fp.clamp(clamp_c_fp[1], clamp_c_fp[3]);
        let ix = ((cx >> 16) as usize).min(cw - 1);
        let iy = ((cy >> 16) as usize).min(ch - 1);
        let jx = (ix + 1).min(cw - 1);
        let jy = (iy + 1).min(ch - 1);
        let fx = (cx >> 8) & 255;
        let fy = (cy >> 8) & 255;
        match self {
            Self::Nv12(p) => {
                let uv = p[stream].uv;
                let stride = p[stream].uv_stride;
                let r0 = iy * stride;
                let r1 = jy * stride;
                let cb = bilerp_i32(
                    i32::from(uv[r0 + ix * 2]),
                    i32::from(uv[r0 + jx * 2]),
                    i32::from(uv[r1 + ix * 2]),
                    i32::from(uv[r1 + jx * 2]),
                    fx,
                    fy,
                );
                let cr = bilerp_i32(
                    i32::from(uv[r0 + ix * 2 + 1]),
                    i32::from(uv[r0 + jx * 2 + 1]),
                    i32::from(uv[r1 + ix * 2 + 1]),
                    i32::from(uv[r1 + jx * 2 + 1]),
                    fx,
                    fy,
                );
                (cb, cr)
            }
            Self::Yuv420p(p) => {
                let u = p[stream].u;
                let v = p[stream].v;
                let r0 = iy * cw;
                let r1 = jy * cw;
                let cb = bilerp_i32(
                    i32::from(u[r0 + ix]),
                    i32::from(u[r0 + jx]),
                    i32::from(u[r1 + ix]),
                    i32::from(u[r1 + jx]),
                    fx,
                    fy,
                );
                let cr = bilerp_i32(
                    i32::from(v[r0 + ix]),
                    i32::from(v[r0 + jx]),
                    i32::from(v[r1 + ix]),
                    i32::from(v[r1 + jx]),
                    fx,
                    fy,
                );
                (cb, cr)
            }
            Self::P010(p) => {
                let uv = p[stream].uv;
                let r0 = iy * sw;
                let r1 = jy * sw;
                let cb = bilerp_i32(
                    i32::from(uv[r0 + ix * 2] >> 6),
                    i32::from(uv[r0 + jx * 2] >> 6),
                    i32::from(uv[r1 + ix * 2] >> 6),
                    i32::from(uv[r1 + jx * 2] >> 6),
                    fx,
                    fy,
                );
                let cr = bilerp_i32(
                    i32::from(uv[r0 + ix * 2 + 1] >> 6),
                    i32::from(uv[r0 + jx * 2 + 1] >> 6),
                    i32::from(uv[r1 + ix * 2 + 1] >> 6),
                    i32::from(uv[r1 + jx * 2 + 1] >> 6),
                    fx,
                    fy,
                );
                (cb, cr)
            }
        }
    }

    /// Sample interior bilinear `(cb, cr)` plus worst-case 2×2 texel excursion `(max_du, max_dv)`
    /// from neutral `128` for sound 8-bit gamut certification.
    #[inline]
    fn sample_uv_interior_with_dev(
        &self,
        stream: usize,
        sw: usize,
        cx_fp: i32,
        cy_fp: i32,
    ) -> (i32, i32, i32, i32) {
        let cw = sw / 2;
        let ix = (cx_fp >> 16) as usize;
        let iy = (cy_fp >> 16) as usize;
        let fx = (cx_fp >> 8) & 255;
        let fy = (cy_fp >> 8) & 255;
        match self {
            Self::Nv12(p) => {
                let uv = p[stream].uv;
                let stride = p[stream].uv_stride;
                let b0 = iy * stride + ix * 2;
                let b1 = b0 + stride;
                let (ua, ub, uc, ud) = (
                    i32::from(uv[b0]),
                    i32::from(uv[b0 + 2]),
                    i32::from(uv[b1]),
                    i32::from(uv[b1 + 2]),
                );
                let (va, vb, vc, vd) = (
                    i32::from(uv[b0 + 1]),
                    i32::from(uv[b0 + 3]),
                    i32::from(uv[b1 + 1]),
                    i32::from(uv[b1 + 3]),
                );
                (
                    bilerp_i32(ua, ub, uc, ud, fx, fy),
                    bilerp_i32(va, vb, vc, vd, fx, fy),
                    max_dev4_128(ua, ub, uc, ud),
                    max_dev4_128(va, vb, vc, vd),
                )
            }
            Self::Yuv420p(p) => {
                let u = p[stream].u;
                let v = p[stream].v;
                let b0 = iy * cw + ix;
                let b1 = b0 + cw;
                let (ua, ub, uc, ud) = (
                    i32::from(u[b0]),
                    i32::from(u[b0 + 1]),
                    i32::from(u[b1]),
                    i32::from(u[b1 + 1]),
                );
                let (va, vb, vc, vd) = (
                    i32::from(v[b0]),
                    i32::from(v[b0 + 1]),
                    i32::from(v[b1]),
                    i32::from(v[b1 + 1]),
                );
                (
                    bilerp_i32(ua, ub, uc, ud, fx, fy),
                    bilerp_i32(va, vb, vc, vd, fx, fy),
                    max_dev4_128(ua, ub, uc, ud),
                    max_dev4_128(va, vb, vc, vd),
                )
            }
            Self::P010(_) => {
                let (cb, cr) = self.sample_uv_interior(stream, sw, cx_fp, cy_fp);
                (cb, cr, 128, 128)
            }
        }
    }

    /// Sample clamped bilinear `(cb, cr)` plus worst-case 2×2 texel excursion `(max_du, max_dv)`.
    #[inline]
    fn sample_uv_clamped_with_dev(
        &self,
        stream: usize,
        sw: usize,
        sh: usize,
        clamp_c_fp: [i32; 4],
        cx_fp: i32,
        cy_fp: i32,
    ) -> (i32, i32, i32, i32) {
        let (cw, ch) = (sw / 2, sh / 2);
        let cx = cx_fp.clamp(clamp_c_fp[0], clamp_c_fp[2]);
        let cy = cy_fp.clamp(clamp_c_fp[1], clamp_c_fp[3]);
        let ix = ((cx >> 16) as usize).min(cw - 1);
        let iy = ((cy >> 16) as usize).min(ch - 1);
        let jx = (ix + 1).min(cw - 1);
        let jy = (iy + 1).min(ch - 1);
        let fx = (cx >> 8) & 255;
        let fy = (cy >> 8) & 255;
        match self {
            Self::Nv12(p) => {
                let uv = p[stream].uv;
                let stride = p[stream].uv_stride;
                let r0 = iy * stride;
                let r1 = jy * stride;
                let (ua, ub, uc, ud) = (
                    i32::from(uv[r0 + ix * 2]),
                    i32::from(uv[r0 + jx * 2]),
                    i32::from(uv[r1 + ix * 2]),
                    i32::from(uv[r1 + jx * 2]),
                );
                let (va, vb, vc, vd) = (
                    i32::from(uv[r0 + ix * 2 + 1]),
                    i32::from(uv[r0 + jx * 2 + 1]),
                    i32::from(uv[r1 + ix * 2 + 1]),
                    i32::from(uv[r1 + jx * 2 + 1]),
                );
                (
                    bilerp_i32(ua, ub, uc, ud, fx, fy),
                    bilerp_i32(va, vb, vc, vd, fx, fy),
                    max_dev4_128(ua, ub, uc, ud),
                    max_dev4_128(va, vb, vc, vd),
                )
            }
            Self::Yuv420p(p) => {
                let u = p[stream].u;
                let v = p[stream].v;
                let r0 = iy * cw;
                let r1 = jy * cw;
                let (ua, ub, uc, ud) = (
                    i32::from(u[r0 + ix]),
                    i32::from(u[r0 + jx]),
                    i32::from(u[r1 + ix]),
                    i32::from(u[r1 + jx]),
                );
                let (va, vb, vc, vd) = (
                    i32::from(v[r0 + ix]),
                    i32::from(v[r0 + jx]),
                    i32::from(v[r1 + ix]),
                    i32::from(v[r1 + jx]),
                );
                (
                    bilerp_i32(ua, ub, uc, ud, fx, fy),
                    bilerp_i32(va, vb, vc, vd, fx, fy),
                    max_dev4_128(ua, ub, uc, ud),
                    max_dev4_128(va, vb, vc, vd),
                )
            }
            Self::P010(_) => {
                let (cb, cr) = self.sample_uv_clamped(stream, sw, sh, clamp_c_fp, cx_fp, cy_fp);
                (cb, cr, 128, 128)
            }
        }
    }

    /// Exact `f32` bilinear luma sample at Q16 coords `(x_fp, y_fp)` preserving sub-code precision
    /// for nonlinear color grading and tone-mapping.
    #[inline]
    fn sample_y_clamped_f32(
        &self,
        stream: usize,
        sw: usize,
        sh: usize,
        clamp_fp: [i32; 4],
        x_fp: i32,
        y_fp: i32,
    ) -> f32 {
        let x = x_fp.clamp(clamp_fp[0], clamp_fp[2]);
        let y = y_fp.clamp(clamp_fp[1], clamp_fp[3]);
        let ix = ((x >> 16) as usize).min(sw - 1);
        let iy = ((y >> 16) as usize).min(sh - 1);
        let jx = (ix + 1).min(sw - 1);
        let jy = (iy + 1).min(sh - 1);
        let fx = (x & 0xFFFF) as f32 * (1.0 / 65536.0);
        let fy = (y & 0xFFFF) as f32 * (1.0 / 65536.0);
        match self {
            Self::Nv12(p) => {
                let src = p[stream].y;
                let stride = p[stream].y_stride;
                let r0 = iy * stride;
                let r1 = jy * stride;
                bilerp_f32(
                    f32::from(src[r0 + ix]),
                    f32::from(src[r0 + jx]),
                    f32::from(src[r1 + ix]),
                    f32::from(src[r1 + jx]),
                    fx,
                    fy,
                )
            }
            Self::Yuv420p(p) => {
                let src = p[stream].y;
                let r0 = iy * sw;
                let r1 = jy * sw;
                bilerp_f32(
                    f32::from(src[r0 + ix]),
                    f32::from(src[r0 + jx]),
                    f32::from(src[r1 + ix]),
                    f32::from(src[r1 + jx]),
                    fx,
                    fy,
                )
            }
            Self::P010(p) => {
                let src = p[stream].y;
                let r0 = iy * sw;
                let r1 = jy * sw;
                bilerp_f32(
                    f32::from(src[r0 + ix] >> 6),
                    f32::from(src[r0 + jx] >> 6),
                    f32::from(src[r1 + ix] >> 6),
                    f32::from(src[r1 + jx] >> 6),
                    fx,
                    fy,
                )
            }
        }
    }

    #[inline]
    fn sample_y_interior_f32(&self, stream: usize, sw: usize, x_fp: i32, y_fp: i32) -> f32 {
        let ix = (x_fp >> 16) as usize;
        let iy = (y_fp >> 16) as usize;
        let fx = (x_fp & 0xFFFF) as f32 * (1.0 / 65536.0);
        let fy = (y_fp & 0xFFFF) as f32 * (1.0 / 65536.0);
        match self {
            Self::Nv12(p) => {
                let src = p[stream].y;
                let stride = p[stream].y_stride;
                let base = iy * stride + ix;
                bilerp_f32(
                    f32::from(src[base]),
                    f32::from(src[base + 1]),
                    f32::from(src[base + stride]),
                    f32::from(src[base + stride + 1]),
                    fx,
                    fy,
                )
            }
            Self::Yuv420p(p) => {
                let src = p[stream].y;
                let base = iy * sw + ix;
                bilerp_f32(
                    f32::from(src[base]),
                    f32::from(src[base + 1]),
                    f32::from(src[base + sw]),
                    f32::from(src[base + sw + 1]),
                    fx,
                    fy,
                )
            }
            Self::P010(p) => {
                let src = p[stream].y;
                let base = iy * sw + ix;
                bilerp_f32(
                    f32::from(src[base] >> 6),
                    f32::from(src[base + 1] >> 6),
                    f32::from(src[base + sw] >> 6),
                    f32::from(src[base + sw + 1] >> 6),
                    fx,
                    fy,
                )
            }
        }
    }

    #[inline]
    fn sample_uv_clamped_f32(
        &self,
        stream: usize,
        sw: usize,
        sh: usize,
        clamp_c_fp: [i32; 4],
        cx_fp: i32,
        cy_fp: i32,
    ) -> (f32, f32) {
        let (cw, ch) = (sw / 2, sh / 2);
        let cx = cx_fp.clamp(clamp_c_fp[0], clamp_c_fp[2]);
        let cy = cy_fp.clamp(clamp_c_fp[1], clamp_c_fp[3]);
        let ix = ((cx >> 16) as usize).min(cw - 1);
        let iy = ((cy >> 16) as usize).min(ch - 1);
        let jx = (ix + 1).min(cw - 1);
        let jy = (iy + 1).min(ch - 1);
        let fx = (cx & 0xFFFF) as f32 * (1.0 / 65536.0);
        let fy = (cy & 0xFFFF) as f32 * (1.0 / 65536.0);
        match self {
            Self::Nv12(p) => {
                let uv = p[stream].uv;
                let stride = p[stream].uv_stride;
                let r0 = iy * stride;
                let r1 = jy * stride;
                (
                    bilerp_f32(
                        f32::from(uv[r0 + ix * 2]),
                        f32::from(uv[r0 + jx * 2]),
                        f32::from(uv[r1 + ix * 2]),
                        f32::from(uv[r1 + jx * 2]),
                        fx,
                        fy,
                    ),
                    bilerp_f32(
                        f32::from(uv[r0 + ix * 2 + 1]),
                        f32::from(uv[r0 + jx * 2 + 1]),
                        f32::from(uv[r1 + ix * 2 + 1]),
                        f32::from(uv[r1 + jx * 2 + 1]),
                        fx,
                        fy,
                    ),
                )
            }
            Self::Yuv420p(p) => {
                let u = p[stream].u;
                let v = p[stream].v;
                let r0 = iy * cw;
                let r1 = jy * cw;
                (
                    bilerp_f32(
                        f32::from(u[r0 + ix]),
                        f32::from(u[r0 + jx]),
                        f32::from(u[r1 + ix]),
                        f32::from(u[r1 + jx]),
                        fx,
                        fy,
                    ),
                    bilerp_f32(
                        f32::from(v[r0 + ix]),
                        f32::from(v[r0 + jx]),
                        f32::from(v[r1 + ix]),
                        f32::from(v[r1 + jx]),
                        fx,
                        fy,
                    ),
                )
            }
            Self::P010(p) => {
                let uv = p[stream].uv;
                let r0 = iy * sw;
                let r1 = jy * sw;
                (
                    bilerp_f32(
                        f32::from(uv[r0 + ix * 2] >> 6),
                        f32::from(uv[r0 + jx * 2] >> 6),
                        f32::from(uv[r1 + ix * 2] >> 6),
                        f32::from(uv[r1 + jx * 2] >> 6),
                        fx,
                        fy,
                    ),
                    bilerp_f32(
                        f32::from(uv[r0 + ix * 2 + 1] >> 6),
                        f32::from(uv[r0 + jx * 2 + 1] >> 6),
                        f32::from(uv[r1 + ix * 2 + 1] >> 6),
                        f32::from(uv[r1 + jx * 2 + 1] >> 6),
                        fx,
                        fy,
                    ),
                )
            }
        }
    }

    #[inline]
    fn sample_uv_interior_f32(
        &self,
        stream: usize,
        sw: usize,
        cx_fp: i32,
        cy_fp: i32,
    ) -> (f32, f32) {
        let cw = sw / 2;
        let ix = (cx_fp >> 16) as usize;
        let iy = (cy_fp >> 16) as usize;
        let fx = (cx_fp & 0xFFFF) as f32 * (1.0 / 65536.0);
        let fy = (cy_fp & 0xFFFF) as f32 * (1.0 / 65536.0);
        match self {
            Self::Nv12(p) => {
                let uv = p[stream].uv;
                let stride = p[stream].uv_stride;
                let b0 = iy * stride + ix * 2;
                let b1 = b0 + stride;
                (
                    bilerp_f32(
                        f32::from(uv[b0]),
                        f32::from(uv[b0 + 2]),
                        f32::from(uv[b1]),
                        f32::from(uv[b1 + 2]),
                        fx,
                        fy,
                    ),
                    bilerp_f32(
                        f32::from(uv[b0 + 1]),
                        f32::from(uv[b0 + 3]),
                        f32::from(uv[b1 + 1]),
                        f32::from(uv[b1 + 3]),
                        fx,
                        fy,
                    ),
                )
            }
            Self::Yuv420p(p) => {
                let u = p[stream].u;
                let v = p[stream].v;
                let b0 = iy * cw + ix;
                let b1 = b0 + cw;
                (
                    bilerp_f32(
                        f32::from(u[b0]),
                        f32::from(u[b0 + 1]),
                        f32::from(u[b1]),
                        f32::from(u[b1 + 1]),
                        fx,
                        fy,
                    ),
                    bilerp_f32(
                        f32::from(v[b0]),
                        f32::from(v[b0 + 1]),
                        f32::from(v[b1]),
                        f32::from(v[b1 + 1]),
                        fx,
                        fy,
                    ),
                )
            }
            Self::P010(p) => {
                let uv = p[stream].uv;
                let b0 = iy * sw + ix * 2;
                let b1 = b0 + sw;
                (
                    bilerp_f32(
                        f32::from(uv[b0] >> 6),
                        f32::from(uv[b0 + 2] >> 6),
                        f32::from(uv[b1] >> 6),
                        f32::from(uv[b1 + 2] >> 6),
                        fx,
                        fy,
                    ),
                    bilerp_f32(
                        f32::from(uv[b0 + 1] >> 6),
                        f32::from(uv[b0 + 3] >> 6),
                        f32::from(uv[b1 + 1] >> 6),
                        f32::from(uv[b1 + 3] >> 6),
                        fx,
                        fy,
                    ),
                )
            }
        }
    }

    #[inline]
    fn sample_rgb(
        &self,
        pm: &CameraPlaneMap,
        x_fp: i32,
        y_fp: i32,
        conv: FastYuvToRgb,
    ) -> [f32; 3] {
        let (sw, sh) = (pm.stored_w as usize, pm.stored_h as usize);
        let y = self.sample_y_clamped_f32(pm.stream, sw, sh, pm.interior_luma_fp, x_fp, y_fp);
        let cx_fp = (x_fp >> 1) - 16384;
        let cy_fp = (y_fp >> 1) - 16384;
        let (cb, cr) =
            self.sample_uv_clamped_f32(pm.stream, sw, sh, pm.interior_chroma_fp, cx_fp, cy_fp);
        conv.convert(y, cb, cr)
    }

    #[inline]
    fn sample_rgb_interior(
        &self,
        pm: &CameraPlaneMap,
        x_fp: i32,
        y_fp: i32,
        conv: FastYuvToRgb,
    ) -> [f32; 3] {
        let sw = pm.stored_w as usize;
        let y = self.sample_y_interior_f32(pm.stream, sw, x_fp, y_fp);
        let cx_fp = (x_fp >> 1) - 16384;
        let cy_fp = (y_fp >> 1) - 16384;
        let (cb, cr) = self.sample_uv_interior_f32(pm.stream, sw, cx_fp, cy_fp);
        conv.convert(y, cb, cr)
    }
}

/// Exact factored bilinear interpolation with 8-bit fractional weights (`fx, fy in 0..=255`).
#[inline]
fn bilerp_i32(a: i32, b: i32, c: i32, d: i32, fx: i32, fy: i32) -> i32 {
    let top = (a << 8) + (b - a) * fx;
    let bot = (c << 8) + (d - c) * fx;
    ((top << 8) + (bot - top) * fy + 32768) >> 16
}

/// Unrounded `f32` bilinear interpolation with 16-bit fractional weights.
#[inline]
fn bilerp_f32(a: f32, b: f32, c: f32, d: f32, fx: f32, fy: f32) -> f32 {
    let top = a + (b - a) * fx;
    let bot = c + (d - c) * fx;
    top + (bot - top) * fy
}

/// Maximum absolute deviation of 4 chroma texels from neutral `128`.
#[inline]
fn max_dev4_128(a: i32, b: i32, c: i32, d: i32) -> i32 {
    (a - 128)
        .abs()
        .max((b - 128).abs())
        .max((c - 128).abs())
        .max((d - 128).abs())
}

/// Sample `w <= 16` interior 8-bit luma pixels with architecture-tuned SIMD when available,
/// returning `(row_ymin, row_ymax)` across `0..w` for row-wide gamut fast-skipping.
#[inline]
fn sample_y_interior_batch_u8(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    w: usize,
    out: &mut [u8],
    use_avx2: bool,
) -> (i32, i32) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && w >= 8 {
        // SAFETY: `use_avx2` is set via runtime `is_x86_feature_detected!("avx2")`, and
        // caller proved every `(xs[k] >> 16, ys[k] >> 16)` has `(ix + 1 < sw, iy + 1 < sh)`
        // with `src.len() >= (sh - 1) * stride + sw`.
        return unsafe { sample_y_interior_avx2(src, stride, xs, ys, w, out) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;

    #[cfg(target_arch = "aarch64")]
    if w >= 4 {
        // SAFETY: NEON is mandatory on aarch64 and caller proved interior bounds for `xs[..w], ys[..w]`
        // with `src.len() >= (sh - 1) * stride + sw`.
        return unsafe { sample_y_interior_neon(src, stride, xs, ys, w, out) };
    }

    let mut row_ymin = 255i32;
    let mut row_ymax = 0i32;
    for i in 0..w {
        let ix = (xs[i] >> 16) as usize;
        let iy = (ys[i] >> 16) as usize;
        let fx = (xs[i] >> 8) & 255;
        let fy = (ys[i] >> 8) & 255;
        let base = iy * stride + ix;
        let v = bilerp_i32(
            i32::from(src[base]),
            i32::from(src[base + 1]),
            i32::from(src[base + stride]),
            i32::from(src[base + stride + 1]),
            fx,
            fy,
        );
        out[i] = v as u8;
        row_ymin = row_ymin.min(v);
        row_ymax = row_ymax.max(v);
    }
    (row_ymin, row_ymax)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmin_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let m1 = _mm_min_epi32(lo, hi);
    let m2 = _mm_min_epi32(m1, _mm_shuffle_epi32(m1, 0x4E));
    let m3 = _mm_min_epi32(m2, _mm_shuffle_epi32(m2, 0xB1));
    _mm_cvtsi128_si32(m3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let m1 = _mm_max_epi32(lo, hi);
    let m2 = _mm_max_epi32(m1, _mm_shuffle_epi32(m1, 0x4E));
    let m3 = _mm_max_epi32(m2, _mm_shuffle_epi32(m2, 0xB1));
    _mm_cvtsi128_si32(m3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sample_y_interior_avx2(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    w: usize,
    out: &mut [u8],
) -> (i32, i32) {
    use std::arch::x86_64::*;

    let src_ptr = src.as_ptr();
    let mask_ff = _mm256_set1_epi32(255);
    let round_half = _mm256_set1_epi32(32768);
    let mut vmin = _mm256_set1_epi32(255);
    let mut vmax = _mm256_setzero_si256();

    let mut offset = 0usize;
    while offset + 8 <= w {
        let mut top_pairs = [0i32; 8];
        let mut bot_pairs = [0i32; 8];
        for k in 0..8 {
            let ix = (xs[offset + k] >> 16) as usize;
            let iy = (ys[offset + k] >> 16) as usize;
            let base = iy * stride + ix;
            // SAFETY: interior proof guarantees `base + 1 < src.len()` and `base + stride + 1 < src.len()`.
            unsafe {
                top_pairs[k] = i32::from(std::ptr::read_unaligned(src_ptr.add(base) as *const u16));
                bot_pairs[k] = i32::from(std::ptr::read_unaligned(
                    src_ptr.add(base + stride) as *const u16
                ));
            }
        }
        unsafe {
            let xv = _mm256_loadu_si256(xs.as_ptr().add(offset) as *const __m256i);
            let yv = _mm256_loadu_si256(ys.as_ptr().add(offset) as *const __m256i);
            let fx = _mm256_and_si256(_mm256_srli_epi32(xv, 8), mask_ff);
            let fy = _mm256_and_si256(_mm256_srli_epi32(yv, 8), mask_ff);

            let tp = _mm256_loadu_si256(top_pairs.as_ptr() as *const __m256i);
            let bp = _mm256_loadu_si256(bot_pairs.as_ptr() as *const __m256i);
            let a = _mm256_and_si256(tp, mask_ff);
            let b = _mm256_srli_epi32(tp, 8);
            let c = _mm256_and_si256(bp, mask_ff);
            let d = _mm256_srli_epi32(bp, 8);

            let top = _mm256_add_epi32(
                _mm256_slli_epi32(a, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(b, a), fx),
            );
            let bot = _mm256_add_epi32(
                _mm256_slli_epi32(c, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(d, c), fx),
            );
            let sum = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_slli_epi32(top, 8),
                    _mm256_mullo_epi32(_mm256_sub_epi32(bot, top), fy),
                ),
                round_half,
            );
            let vals = _mm256_srli_epi32(sum, 16);
            vmin = _mm256_min_epi32(vmin, vals);
            vmax = _mm256_max_epi32(vmax, vals);
            let p16 = _mm256_packus_epi32(vals, vals);
            let p16 = _mm256_permute4x64_epi64(p16, 0xD8);
            let p8 = _mm256_packus_epi16(p16, p16);
            _mm_storel_epi64(
                out.as_mut_ptr().add(offset) as *mut __m128i,
                _mm256_castsi256_si128(p8),
            );
        }
        offset += 8;
    }

    let (mut row_ymin, mut row_ymax) = unsafe { (hmin_i32_avx2(vmin), hmax_i32_avx2(vmax)) };
    for i in offset..w {
        let ix = (xs[i] >> 16) as usize;
        let iy = (ys[i] >> 16) as usize;
        let fx = (xs[i] >> 8) & 255;
        let fy = (ys[i] >> 8) & 255;
        let base = iy * stride + ix;
        let v = bilerp_i32(
            i32::from(src[base]),
            i32::from(src[base + 1]),
            i32::from(src[base + stride]),
            i32::from(src[base + stride + 1]),
            fx,
            fy,
        );
        out[i] = v as u8;
        row_ymin = row_ymin.min(v);
        row_ymax = row_ymax.max(v);
    }
    (row_ymin, row_ymax)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sample_y_interior_neon(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    w: usize,
    out: &mut [u8],
) -> (i32, i32) {
    use std::arch::aarch64::*;

    let src_ptr = src.as_ptr();
    let round_half = vdupq_n_s32(32768);
    let mask_ff = vdupq_n_s32(255);
    let mut vmin = vdupq_n_s32(255);
    let mut vmax = vdupq_n_s32(0);
    let mut offset = 0usize;
    while offset + 4 <= w {
        let mut tp_arr = [0i32; 4];
        let mut bp_arr = [0i32; 4];
        for k in 0..4 {
            let base = (ys[offset + k] >> 16) as usize * stride + (xs[offset + k] >> 16) as usize;
            // SAFETY: interior proof guarantees `base + 1 < src.len()` and `base + stride + 1 < src.len()`.
            unsafe {
                tp_arr[k] = i32::from(std::ptr::read_unaligned(src_ptr.add(base) as *const u16));
                bp_arr[k] = i32::from(std::ptr::read_unaligned(
                    src_ptr.add(base + stride) as *const u16
                ));
            }
        }
        unsafe {
            let xv = vld1q_s32(xs.as_ptr().add(offset));
            let yv = vld1q_s32(ys.as_ptr().add(offset));
            let fx = vandq_s32(vshrq_n_s32(xv, 8), mask_ff);
            let fy = vandq_s32(vshrq_n_s32(yv, 8), mask_ff);

            let tp = vld1q_s32(tp_arr.as_ptr());
            let bp = vld1q_s32(bp_arr.as_ptr());
            let a = vandq_s32(tp, mask_ff);
            let b = vshrq_n_s32(tp, 8);
            let c = vandq_s32(bp, mask_ff);
            let d = vshrq_n_s32(bp, 8);

            let top = vmlaq_s32(vshlq_n_s32(a, 8), vsubq_s32(b, a), fx);
            let bot = vmlaq_s32(vshlq_n_s32(c, 8), vsubq_s32(d, c), fx);
            let sum = vaddq_s32(
                vmlaq_s32(vshlq_n_s32(top, 8), vsubq_s32(bot, top), fy),
                round_half,
            );
            let vals = vshrq_n_s32(sum, 16);
            vmin = vminq_s32(vmin, vals);
            vmax = vmaxq_s32(vmax, vals);
            let half = vreinterpret_u16_s16(vmovn_s32(vals));
            let bytes = vmovn_u16(vcombine_u16(half, vdup_n_u16(0)));
            let packed = vget_lane_u32(vreinterpret_u32_u8(bytes), 0);
            std::ptr::write_unaligned(out.as_mut_ptr().add(offset) as *mut u32, packed);
        }
        offset += 4;
    }

    let (mut row_ymin, mut row_ymax) = (vminvq_s32(vmin), vmaxvq_s32(vmax));
    for i in offset..w {
        let ix = (xs[i] >> 16) as usize;
        let iy = (ys[i] >> 16) as usize;
        let fx = (xs[i] >> 8) & 255;
        let fy = (ys[i] >> 8) & 255;
        let base = iy * stride + ix;
        let v = bilerp_i32(
            i32::from(src[base]),
            i32::from(src[base + 1]),
            i32::from(src[base + stride]),
            i32::from(src[base + stride + 1]),
            fx,
            fy,
        );
        out[i] = v as u8;
        row_ymin = row_ymin.min(v);
        row_ymax = row_ymax.max(v);
    }
    (row_ymin, row_ymax)
}

/// Sample `w <= 16` interior 4-tap RGSS 8-bit luma pixels with SIMD when available,
/// returning row-wide `(row_ymin, row_ymax)` across all 4 taps for sound row-level gamut checks.
#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_y_rgss4_interior_batch_u8(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    w: usize,
    taps: [(i32, i32); 4],
    out: &mut [u8],
    use_avx2: bool,
) -> (i32, i32) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && w >= 8 {
        // SAFETY: `use_avx2` verified via `is_x86_feature_detected!("avx2")` and caller
        // proved every `(xs[i] + ox, ys[i] + oy)` is strictly interior (`ix + 1 < sw`, `iy + 1 < sh`)
        // with `src.len() >= (sh - 1) * stride + sw`.
        return unsafe { sample_y_rgss4_interior_avx2(src, stride, xs, ys, w, taps, out) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;

    #[cfg(target_arch = "aarch64")]
    if w >= 4 {
        // SAFETY: NEON is mandatory on aarch64 and caller proved interior bounds for all 4 taps
        // with `src.len() >= (sh - 1) * stride + sw`.
        return unsafe { sample_y_rgss4_interior_neon(src, stride, xs, ys, w, taps, out) };
    }

    let mut row_ymin = 255i32;
    let mut row_ymax = 0i32;
    for i in 0..w {
        let mut acc = 2i32;
        for (ox, oy) in taps {
            let tx = xs[i] + ox;
            let ty = ys[i] + oy;
            let ix = (tx >> 16) as usize;
            let iy = (ty >> 16) as usize;
            let fx = (tx >> 8) & 255;
            let fy = (ty >> 8) & 255;
            let base = iy * stride + ix;
            let v = bilerp_i32(
                i32::from(src[base]),
                i32::from(src[base + 1]),
                i32::from(src[base + stride]),
                i32::from(src[base + stride + 1]),
                fx,
                fy,
            );
            acc += v;
            row_ymin = row_ymin.min(v);
            row_ymax = row_ymax.max(v);
        }
        out[i] = (acc >> 2) as u8;
    }
    (row_ymin, row_ymax)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_y_rgss4_interior_avx2(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    w: usize,
    taps: [(i32, i32); 4],
    out: &mut [u8],
) -> (i32, i32) {
    use std::arch::x86_64::*;

    let src_ptr = src.as_ptr();
    let mask_ff = _mm256_set1_epi32(255);
    let round_half = _mm256_set1_epi32(32768);
    let round_avg = _mm256_set1_epi32(2);
    let mut vmin = _mm256_set1_epi32(255);
    let mut vmax = _mm256_setzero_si256();

    let mut offset = 0usize;
    while offset + 8 <= w {
        unsafe {
            let xbase = _mm256_loadu_si256(xs.as_ptr().add(offset) as *const __m256i);
            let ybase = _mm256_loadu_si256(ys.as_ptr().add(offset) as *const __m256i);
            let mut acc = round_avg;

            for (ox, oy) in taps {
                let mut top_pairs = [0i32; 8];
                let mut bot_pairs = [0i32; 8];
                for k in 0..8 {
                    let tx = xs[offset + k] + ox;
                    let ty = ys[offset + k] + oy;
                    let base = (ty >> 16) as usize * stride + (tx >> 16) as usize;
                    top_pairs[k] =
                        i32::from(std::ptr::read_unaligned(src_ptr.add(base) as *const u16));
                    bot_pairs[k] = i32::from(std::ptr::read_unaligned(
                        src_ptr.add(base + stride) as *const u16
                    ));
                }
                let xv = _mm256_add_epi32(xbase, _mm256_set1_epi32(ox));
                let yv = _mm256_add_epi32(ybase, _mm256_set1_epi32(oy));
                let fx = _mm256_and_si256(_mm256_srli_epi32(xv, 8), mask_ff);
                let fy = _mm256_and_si256(_mm256_srli_epi32(yv, 8), mask_ff);

                let tp = _mm256_loadu_si256(top_pairs.as_ptr() as *const __m256i);
                let bp = _mm256_loadu_si256(bot_pairs.as_ptr() as *const __m256i);
                let a = _mm256_and_si256(tp, mask_ff);
                let b = _mm256_srli_epi32(tp, 8);
                let c = _mm256_and_si256(bp, mask_ff);
                let d = _mm256_srli_epi32(bp, 8);

                let top = _mm256_add_epi32(
                    _mm256_slli_epi32(a, 8),
                    _mm256_mullo_epi32(_mm256_sub_epi32(b, a), fx),
                );
                let bot = _mm256_add_epi32(
                    _mm256_slli_epi32(c, 8),
                    _mm256_mullo_epi32(_mm256_sub_epi32(d, c), fx),
                );
                let sum = _mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_slli_epi32(top, 8),
                        _mm256_mullo_epi32(_mm256_sub_epi32(bot, top), fy),
                    ),
                    round_half,
                );
                let tap = _mm256_srli_epi32(sum, 16);
                acc = _mm256_add_epi32(acc, tap);
                vmin = _mm256_min_epi32(vmin, tap);
                vmax = _mm256_max_epi32(vmax, tap);
            }

            let vals = _mm256_srli_epi32(acc, 2);
            let p16 = _mm256_packus_epi32(vals, vals);
            let p16 = _mm256_permute4x64_epi64(p16, 0xD8);
            let p8 = _mm256_packus_epi16(p16, p16);
            _mm_storel_epi64(
                out.as_mut_ptr().add(offset) as *mut __m128i,
                _mm256_castsi256_si128(p8),
            );
        }
        offset += 8;
    }

    let (mut row_ymin, mut row_ymax) = unsafe { (hmin_i32_avx2(vmin), hmax_i32_avx2(vmax)) };
    for i in offset..w {
        let mut acc = 2i32;
        for (ox, oy) in taps {
            let tx = xs[i] + ox;
            let ty = ys[i] + oy;
            let base = (ty >> 16) as usize * stride + (tx >> 16) as usize;
            let v = bilerp_i32(
                i32::from(src[base]),
                i32::from(src[base + 1]),
                i32::from(src[base + stride]),
                i32::from(src[base + stride + 1]),
                (tx >> 8) & 255,
                (ty >> 8) & 255,
            );
            acc += v;
            row_ymin = row_ymin.min(v);
            row_ymax = row_ymax.max(v);
        }
        out[i] = (acc >> 2) as u8;
    }
    (row_ymin, row_ymax)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_y_rgss4_interior_neon(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    w: usize,
    taps: [(i32, i32); 4],
    out: &mut [u8],
) -> (i32, i32) {
    use std::arch::aarch64::*;

    let src_ptr = src.as_ptr();
    let round_half = vdupq_n_s32(32768);
    let round_avg = vdupq_n_s32(2);
    let mask_ff = vdupq_n_s32(255);
    let mut vmin = vdupq_n_s32(255);
    let mut vmax = vdupq_n_s32(0);
    let mut offset = 0usize;
    while offset + 4 <= w {
        unsafe {
            let xbase = vld1q_s32(xs.as_ptr().add(offset));
            let ybase = vld1q_s32(ys.as_ptr().add(offset));
            let mut acc = round_avg;
            for (ox, oy) in taps {
                let mut tp_arr = [0i32; 4];
                let mut bp_arr = [0i32; 4];
                for k in 0..4 {
                    let tx = xs[offset + k] + ox;
                    let ty = ys[offset + k] + oy;
                    let base = (ty >> 16) as usize * stride + (tx >> 16) as usize;
                    tp_arr[k] =
                        i32::from(std::ptr::read_unaligned(src_ptr.add(base) as *const u16));
                    bp_arr[k] = i32::from(std::ptr::read_unaligned(
                        src_ptr.add(base + stride) as *const u16
                    ));
                }
                let xv = vaddq_s32(xbase, vdupq_n_s32(ox));
                let yv = vaddq_s32(ybase, vdupq_n_s32(oy));
                let fx = vandq_s32(vshrq_n_s32(xv, 8), mask_ff);
                let fy = vandq_s32(vshrq_n_s32(yv, 8), mask_ff);

                let tp = vld1q_s32(tp_arr.as_ptr());
                let bp = vld1q_s32(bp_arr.as_ptr());
                let a = vandq_s32(tp, mask_ff);
                let b = vshrq_n_s32(tp, 8);
                let c = vandq_s32(bp, mask_ff);
                let d = vshrq_n_s32(bp, 8);
                let top = vmlaq_s32(vshlq_n_s32(a, 8), vsubq_s32(b, a), fx);
                let bot = vmlaq_s32(vshlq_n_s32(c, 8), vsubq_s32(d, c), fx);
                let sum = vaddq_s32(
                    vmlaq_s32(vshlq_n_s32(top, 8), vsubq_s32(bot, top), fy),
                    round_half,
                );
                let tap = vshrq_n_s32(sum, 16);
                acc = vaddq_s32(acc, tap);
                vmin = vminq_s32(vmin, tap);
                vmax = vmaxq_s32(vmax, tap);
            }
            let vals = vshrq_n_s32(acc, 2);
            let half = vreinterpret_u16_s16(vmovn_s32(vals));
            let bytes = vmovn_u16(vcombine_u16(half, vdup_n_u16(0)));
            let packed = vget_lane_u32(vreinterpret_u32_u8(bytes), 0);
            std::ptr::write_unaligned(out.as_mut_ptr().add(offset) as *mut u32, packed);
        }
        offset += 4;
    }

    let (mut row_ymin, mut row_ymax) = (vminvq_s32(vmin), vmaxvq_s32(vmax));
    for i in offset..w {
        let mut acc = 2i32;
        for (ox, oy) in taps {
            let tx = xs[i] + ox;
            let ty = ys[i] + oy;
            let base = (ty >> 16) as usize * stride + (tx >> 16) as usize;
            let v = bilerp_i32(
                i32::from(src[base]),
                i32::from(src[base + 1]),
                i32::from(src[base + stride]),
                i32::from(src[base + stride + 1]),
                (tx >> 8) & 255,
                (ty >> 8) & 255,
            );
            acc += v;
            row_ymin = row_ymin.min(v);
            row_ymax = row_ymax.max(v);
        }
        out[i] = (acc >> 2) as u8;
    }
    (row_ymin, row_ymax)
}

/// Sample `w <= 16` interior 4-tap RGSS 8-bit `(cb, cr)` pixels directly from luma Q16
/// coordinates, returning row-wide `(max_du, max_dv)` across all 4 taps.
#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_uv_rgss4_row16_interior_u8(
    sources: FastSourcePlanes<'_>,
    stream: usize,
    sw: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    w: usize,
    taps: RgssTaps,
    cb_out: &mut [i32; 16],
    cr_out: &mut [i32; 16],
    use_avx2: bool,
) -> (i32, i32) {
    let mut acc_u = [2i32; 16];
    let mut acc_v = [2i32; 16];
    let mut tmp_u = [0i32; 16];
    let mut tmp_v = [0i32; 16];
    let mut row_max_du = 0i32;
    let mut row_max_dv = 0i32;
    for (ox, oy) in taps {
        let (du, dv) = sample_uv_row16_interior_u8(
            sources, stream, sw, xs, ys, ox, oy, w, &mut tmp_u, &mut tmp_v, use_avx2,
        );
        row_max_du = row_max_du.max(du);
        row_max_dv = row_max_dv.max(dv);
        for k in 0..w {
            acc_u[k] += tmp_u[k];
            acc_v[k] += tmp_v[k];
        }
    }
    for k in 0..w {
        cb_out[k] = acc_u[k] >> 2;
        cr_out[k] = acc_v[k] >> 2;
    }
    (row_max_du, row_max_dv)
}

/// Sample `w <= 16` interior 8-bit `(cb, cr)` pixels directly from luma Q16 coordinates
/// `(xs + ox, ys + oy)` (computing `((coord + offset) >> 1) - 16384` in SIMD with zero
/// intermediate stack copies), returning row-wide `(max_du, max_dv)` from neutral `128`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_uv_row16_interior_u8(
    sources: FastSourcePlanes<'_>,
    stream: usize,
    sw: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    ox: i32,
    oy: i32,
    w: usize,
    cb_out: &mut [i32; 16],
    cr_out: &mut [i32; 16],
    use_avx2: bool,
) -> (i32, i32) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && w >= 8 {
        match sources {
            FastSourcePlanes::Yuv420p(p) => {
                // SAFETY: `use_avx2` verified and caller proved interior chroma bounds for `0..w`.
                return unsafe {
                    let du =
                        sample_plane_row16_avx2(p[stream].u, sw / 2, xs, ys, ox, oy, w, cb_out);
                    let dv =
                        sample_plane_row16_avx2(p[stream].v, sw / 2, xs, ys, ox, oy, w, cr_out);
                    (du, dv)
                };
            }
            FastSourcePlanes::Nv12(p) => {
                // SAFETY: `use_avx2` verified and caller proved interior chroma bounds for `0..w`.
                return unsafe {
                    sample_nv12_uv_row16_avx2(
                        p[stream].uv,
                        p[stream].uv_stride,
                        xs,
                        ys,
                        ox,
                        oy,
                        w,
                        cb_out,
                        cr_out,
                    )
                };
            }
            FastSourcePlanes::P010(_) => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;

    #[cfg(target_arch = "aarch64")]
    if w >= 4 {
        match sources {
            FastSourcePlanes::Yuv420p(p) => {
                // SAFETY: NEON is mandatory on aarch64 and caller proved interior chroma bounds.
                return unsafe {
                    let du =
                        sample_plane_row16_neon(p[stream].u, sw / 2, xs, ys, ox, oy, w, cb_out);
                    let dv =
                        sample_plane_row16_neon(p[stream].v, sw / 2, xs, ys, ox, oy, w, cr_out);
                    (du, dv)
                };
            }
            FastSourcePlanes::Nv12(p) => {
                // SAFETY: NEON is mandatory on aarch64 and caller proved interior chroma bounds.
                return unsafe {
                    sample_nv12_uv_row16_neon(
                        p[stream].uv,
                        p[stream].uv_stride,
                        xs,
                        ys,
                        ox,
                        oy,
                        w,
                        cb_out,
                        cr_out,
                    )
                };
            }
            FastSourcePlanes::P010(_) => {}
        }
    }

    let mut max_du = 0i32;
    let mut max_dv = 0i32;
    for k in 0..w {
        let cx = ((xs[k] + ox) >> 1) - 16384;
        let cy = ((ys[k] + oy) >> 1) - 16384;
        let (cb, cr, du, dv) = sources.sample_uv_interior_with_dev(stream, sw, cx, cy);
        cb_out[k] = cb;
        cr_out[k] = cr;
        max_du = max_du.max(du);
        max_dv = max_dv.max(dv);
    }
    (max_du, max_dv)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_plane_row16_neon(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    ox: i32,
    oy: i32,
    w: usize,
    out: &mut [i32; 16],
) -> i32 {
    use std::arch::aarch64::*;

    let src_ptr = src.as_ptr();
    let round_half = vdupq_n_s32(32768);
    let mask_ff = vdupq_n_s32(255);
    let c128 = vdupq_n_s32(128);
    let c16384 = vdupq_n_s32(16384);
    let ox_v = vdupq_n_s32(ox);
    let oy_v = vdupq_n_s32(oy);
    let mut max_dev_v = vdupq_n_s32(0);
    let mut offset = 0usize;
    while offset + 4 <= w {
        let mut tp_arr = [0i32; 4];
        let mut bp_arr = [0i32; 4];
        for k in 0..4 {
            let cx = ((xs[offset + k] + ox) >> 1) - 16384;
            let cy = ((ys[offset + k] + oy) >> 1) - 16384;
            let base = (cy >> 16) as usize * stride + (cx >> 16) as usize;
            unsafe {
                tp_arr[k] = i32::from(std::ptr::read_unaligned(src_ptr.add(base) as *const u16));
                bp_arr[k] = i32::from(std::ptr::read_unaligned(
                    src_ptr.add(base + stride) as *const u16
                ));
            }
        }
        unsafe {
            let xv = vaddq_s32(vld1q_s32(xs.as_ptr().add(offset)), ox_v);
            let yv = vaddq_s32(vld1q_s32(ys.as_ptr().add(offset)), oy_v);
            let cxv = vsubq_s32(vshrq_n_s32(xv, 1), c16384);
            let cyv = vsubq_s32(vshrq_n_s32(yv, 1), c16384);
            let fx = vandq_s32(vshrq_n_s32(cxv, 8), mask_ff);
            let fy = vandq_s32(vshrq_n_s32(cyv, 8), mask_ff);
            let tp = vld1q_s32(tp_arr.as_ptr());
            let bp = vld1q_s32(bp_arr.as_ptr());
            let a = vandq_s32(tp, mask_ff);
            let b = vshrq_n_s32(tp, 8);
            let c = vandq_s32(bp, mask_ff);
            let d = vshrq_n_s32(bp, 8);
            let top = vmlaq_s32(vshlq_n_s32(a, 8), vsubq_s32(b, a), fx);
            let bot = vmlaq_s32(vshlq_n_s32(c, 8), vsubq_s32(d, c), fx);
            let sum = vaddq_s32(
                vmlaq_s32(vshlq_n_s32(top, 8), vsubq_s32(bot, top), fy),
                round_half,
            );
            vst1q_s32(out.as_mut_ptr().add(offset), vshrq_n_s32(sum, 16));
            let dev = vmaxq_s32(
                vmaxq_s32(vabdq_s32(a, c128), vabdq_s32(b, c128)),
                vmaxq_s32(vabdq_s32(c, c128), vabdq_s32(d, c128)),
            );
            max_dev_v = vmaxq_s32(max_dev_v, dev);
        }
        offset += 4;
    }
    let mut max_dev = vmaxvq_s32(max_dev_v);
    for k in offset..w {
        let cx = ((xs[k] + ox) >> 1) - 16384;
        let cy = ((ys[k] + oy) >> 1) - 16384;
        let base = (cy >> 16) as usize * stride + (cx >> 16) as usize;
        let (a, b, c, d) = (
            i32::from(src[base]),
            i32::from(src[base + 1]),
            i32::from(src[base + stride]),
            i32::from(src[base + stride + 1]),
        );
        out[k] = bilerp_i32(a, b, c, d, (cx >> 8) & 255, (cy >> 8) & 255);
        max_dev = max_dev.max(max_dev4_128(a, b, c, d));
    }
    max_dev
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_nv12_uv_row16_neon(
    uv: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    ox: i32,
    oy: i32,
    w: usize,
    cb_out: &mut [i32; 16],
    cr_out: &mut [i32; 16],
) -> (i32, i32) {
    use std::arch::aarch64::*;

    let ptr = uv.as_ptr();
    let round_half = vdupq_n_s32(32768);
    let mask_ff = vdupq_n_s32(255);
    let c128 = vdupq_n_s32(128);
    let c16384 = vdupq_n_s32(16384);
    let ox_v = vdupq_n_s32(ox);
    let oy_v = vdupq_n_s32(oy);
    let mut max_udev_v = vdupq_n_s32(0);
    let mut max_vdev_v = vdupq_n_s32(0);
    let mut offset = 0usize;
    while offset + 4 <= w {
        let mut tq_arr = [0u32; 4];
        let mut bq_arr = [0u32; 4];
        for k in 0..4 {
            let cx = ((xs[offset + k] + ox) >> 1) - 16384;
            let cy = ((ys[offset + k] + oy) >> 1) - 16384;
            let base = (cy >> 16) as usize * stride + (cx >> 16) as usize * 2;
            unsafe {
                tq_arr[k] = std::ptr::read_unaligned(ptr.add(base) as *const u32);
                bq_arr[k] = std::ptr::read_unaligned(ptr.add(base + stride) as *const u32);
            }
        }
        unsafe {
            let xv = vaddq_s32(vld1q_s32(xs.as_ptr().add(offset)), ox_v);
            let yv = vaddq_s32(vld1q_s32(ys.as_ptr().add(offset)), oy_v);
            let cxv = vsubq_s32(vshrq_n_s32(xv, 1), c16384);
            let cyv = vsubq_s32(vshrq_n_s32(yv, 1), c16384);
            let fx = vandq_s32(vshrq_n_s32(cxv, 8), mask_ff);
            let fy = vandq_s32(vshrq_n_s32(cyv, 8), mask_ff);
            let tq = vld1q_u32(tq_arr.as_ptr());
            let bq = vld1q_u32(bq_arr.as_ptr());

            let ua = vandq_s32(vreinterpretq_s32_u32(tq), mask_ff);
            let ub = vandq_s32(vreinterpretq_s32_u32(vshrq_n_u32(tq, 16)), mask_ff);
            let uc = vandq_s32(vreinterpretq_s32_u32(bq), mask_ff);
            let ud = vandq_s32(vreinterpretq_s32_u32(vshrq_n_u32(bq, 16)), mask_ff);
            let utop = vmlaq_s32(vshlq_n_s32(ua, 8), vsubq_s32(ub, ua), fx);
            let ubot = vmlaq_s32(vshlq_n_s32(uc, 8), vsubq_s32(ud, uc), fx);
            let usum = vaddq_s32(
                vmlaq_s32(vshlq_n_s32(utop, 8), vsubq_s32(ubot, utop), fy),
                round_half,
            );
            vst1q_s32(cb_out.as_mut_ptr().add(offset), vshrq_n_s32(usum, 16));
            let udev = vmaxq_s32(
                vmaxq_s32(vabdq_s32(ua, c128), vabdq_s32(ub, c128)),
                vmaxq_s32(vabdq_s32(uc, c128), vabdq_s32(ud, c128)),
            );
            max_udev_v = vmaxq_s32(max_udev_v, udev);

            let va = vandq_s32(vreinterpretq_s32_u32(vshrq_n_u32(tq, 8)), mask_ff);
            let vb = vreinterpretq_s32_u32(vshrq_n_u32(tq, 24));
            let vc = vandq_s32(vreinterpretq_s32_u32(vshrq_n_u32(bq, 8)), mask_ff);
            let vd = vreinterpretq_s32_u32(vshrq_n_u32(bq, 24));
            let vtop = vmlaq_s32(vshlq_n_s32(va, 8), vsubq_s32(vb, va), fx);
            let vbot = vmlaq_s32(vshlq_n_s32(vc, 8), vsubq_s32(vd, vc), fx);
            let vsum = vaddq_s32(
                vmlaq_s32(vshlq_n_s32(vtop, 8), vsubq_s32(vbot, vtop), fy),
                round_half,
            );
            vst1q_s32(cr_out.as_mut_ptr().add(offset), vshrq_n_s32(vsum, 16));
            let vdev = vmaxq_s32(
                vmaxq_s32(vabdq_s32(va, c128), vabdq_s32(vb, c128)),
                vmaxq_s32(vabdq_s32(vc, c128), vabdq_s32(vd, c128)),
            );
            max_vdev_v = vmaxq_s32(max_vdev_v, vdev);
        }
        offset += 4;
    }
    let (mut max_du, mut max_dv) = (vmaxvq_s32(max_udev_v), vmaxvq_s32(max_vdev_v));
    for k in offset..w {
        let cx = ((xs[k] + ox) >> 1) - 16384;
        let cy = ((ys[k] + oy) >> 1) - 16384;
        let base = (cy >> 16) as usize * stride + (cx >> 16) as usize * 2;
        let fx = (cx >> 8) & 255;
        let fy = (cy >> 8) & 255;
        let (ua, ub, uc, ud) = (
            i32::from(uv[base]),
            i32::from(uv[base + 2]),
            i32::from(uv[base + stride]),
            i32::from(uv[base + stride + 2]),
        );
        let (va, vb, vc, vd) = (
            i32::from(uv[base + 1]),
            i32::from(uv[base + 3]),
            i32::from(uv[base + stride + 1]),
            i32::from(uv[base + stride + 3]),
        );
        cb_out[k] = bilerp_i32(ua, ub, uc, ud, fx, fy);
        cr_out[k] = bilerp_i32(va, vb, vc, vd, fx, fy);
        max_du = max_du.max(max_dev4_128(ua, ub, uc, ud));
        max_dv = max_dv.max(max_dev4_128(va, vb, vc, vd));
    }
    (max_du, max_dv)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_plane_row16_avx2(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    ox: i32,
    oy: i32,
    w: usize,
    out: &mut [i32; 16],
) -> i32 {
    use std::arch::x86_64::*;

    let src_ptr = src.as_ptr();
    let mask_ff = _mm256_set1_epi32(255);
    let round_half = _mm256_set1_epi32(32768);
    let c128 = _mm256_set1_epi32(128);
    let c16384 = _mm256_set1_epi32(16384);
    let ox_v = _mm256_set1_epi32(ox);
    let oy_v = _mm256_set1_epi32(oy);
    let mut max_dev_v = _mm256_setzero_si256();
    let mut offset = 0usize;
    while offset + 8 <= w {
        let mut top_pairs = [0i32; 8];
        let mut bot_pairs = [0i32; 8];
        for k in 0..8 {
            let cx = ((xs[offset + k] + ox) >> 1) - 16384;
            let cy = ((ys[offset + k] + oy) >> 1) - 16384;
            let base = (cy >> 16) as usize * stride + (cx >> 16) as usize;
            unsafe {
                top_pairs[k] = i32::from(std::ptr::read_unaligned(src_ptr.add(base) as *const u16));
                bot_pairs[k] = i32::from(std::ptr::read_unaligned(
                    src_ptr.add(base + stride) as *const u16
                ));
            }
        }
        unsafe {
            let xv = _mm256_add_epi32(
                _mm256_loadu_si256(xs.as_ptr().add(offset) as *const __m256i),
                ox_v,
            );
            let yv = _mm256_add_epi32(
                _mm256_loadu_si256(ys.as_ptr().add(offset) as *const __m256i),
                oy_v,
            );
            let cxv = _mm256_sub_epi32(_mm256_srai_epi32(xv, 1), c16384);
            let cyv = _mm256_sub_epi32(_mm256_srai_epi32(yv, 1), c16384);
            let fx = _mm256_and_si256(_mm256_srli_epi32(cxv, 8), mask_ff);
            let fy = _mm256_and_si256(_mm256_srli_epi32(cyv, 8), mask_ff);
            let tp = _mm256_loadu_si256(top_pairs.as_ptr() as *const __m256i);
            let bp = _mm256_loadu_si256(bot_pairs.as_ptr() as *const __m256i);
            let a = _mm256_and_si256(tp, mask_ff);
            let b = _mm256_srli_epi32(tp, 8);
            let c = _mm256_and_si256(bp, mask_ff);
            let d = _mm256_srli_epi32(bp, 8);
            let top = _mm256_add_epi32(
                _mm256_slli_epi32(a, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(b, a), fx),
            );
            let bot = _mm256_add_epi32(
                _mm256_slli_epi32(c, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(d, c), fx),
            );
            let sum = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_slli_epi32(top, 8),
                    _mm256_mullo_epi32(_mm256_sub_epi32(bot, top), fy),
                ),
                round_half,
            );
            _mm256_storeu_si256(
                out.as_mut_ptr().add(offset) as *mut __m256i,
                _mm256_srli_epi32(sum, 16),
            );
            let dev = _mm256_max_epi32(
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(a, c128)),
                    _mm256_abs_epi32(_mm256_sub_epi32(b, c128)),
                ),
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(c, c128)),
                    _mm256_abs_epi32(_mm256_sub_epi32(d, c128)),
                ),
            );
            max_dev_v = _mm256_max_epi32(max_dev_v, dev);
        }
        offset += 8;
    }
    let mut max_dev = unsafe { hmax_i32_avx2(max_dev_v) };
    for k in offset..w {
        let cx = ((xs[k] + ox) >> 1) - 16384;
        let cy = ((ys[k] + oy) >> 1) - 16384;
        let base = (cy >> 16) as usize * stride + (cx >> 16) as usize;
        let (a, b, c, d) = (
            i32::from(src[base]),
            i32::from(src[base + 1]),
            i32::from(src[base + stride]),
            i32::from(src[base + stride + 1]),
        );
        out[k] = bilerp_i32(a, b, c, d, (cx >> 8) & 255, (cy >> 8) & 255);
        max_dev = max_dev.max(max_dev4_128(a, b, c, d));
    }
    max_dev
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_nv12_uv_row16_avx2(
    uv: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    ox: i32,
    oy: i32,
    w: usize,
    cb_out: &mut [i32; 16],
    cr_out: &mut [i32; 16],
) -> (i32, i32) {
    use std::arch::x86_64::*;

    let ptr = uv.as_ptr();
    let mask_ff = _mm256_set1_epi32(255);
    let round_half = _mm256_set1_epi32(32768);
    let c128 = _mm256_set1_epi32(128);
    let c16384 = _mm256_set1_epi32(16384);
    let ox_v = _mm256_set1_epi32(ox);
    let oy_v = _mm256_set1_epi32(oy);
    let mut max_udev_v = _mm256_setzero_si256();
    let mut max_vdev_v = _mm256_setzero_si256();
    let mut offset = 0usize;
    while offset + 8 <= w {
        let mut t_quads = [0i32; 8];
        let mut b_quads = [0i32; 8];
        for k in 0..8 {
            let cx = ((xs[offset + k] + ox) >> 1) - 16384;
            let cy = ((ys[offset + k] + oy) >> 1) - 16384;
            let base = (cy >> 16) as usize * stride + (cx >> 16) as usize * 2;
            unsafe {
                // Each 32-bit word holds `[cb0, cr0, cb1, cr1]`.
                t_quads[k] = std::ptr::read_unaligned(ptr.add(base) as *const i32);
                b_quads[k] = std::ptr::read_unaligned(ptr.add(base + stride) as *const i32);
            }
        }
        unsafe {
            let xv = _mm256_add_epi32(
                _mm256_loadu_si256(xs.as_ptr().add(offset) as *const __m256i),
                ox_v,
            );
            let yv = _mm256_add_epi32(
                _mm256_loadu_si256(ys.as_ptr().add(offset) as *const __m256i),
                oy_v,
            );
            let cxv = _mm256_sub_epi32(_mm256_srai_epi32(xv, 1), c16384);
            let cyv = _mm256_sub_epi32(_mm256_srai_epi32(yv, 1), c16384);
            let fx = _mm256_and_si256(_mm256_srli_epi32(cxv, 8), mask_ff);
            let fy = _mm256_and_si256(_mm256_srli_epi32(cyv, 8), mask_ff);
            let tq = _mm256_loadu_si256(t_quads.as_ptr() as *const __m256i);
            let bq = _mm256_loadu_si256(b_quads.as_ptr() as *const __m256i);

            // Cb channel (bytes 0 and 2)
            let ua = _mm256_and_si256(tq, mask_ff);
            let ub = _mm256_and_si256(_mm256_srli_epi32(tq, 16), mask_ff);
            let uc = _mm256_and_si256(bq, mask_ff);
            let ud = _mm256_and_si256(_mm256_srli_epi32(bq, 16), mask_ff);
            let utop = _mm256_add_epi32(
                _mm256_slli_epi32(ua, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(ub, ua), fx),
            );
            let ubot = _mm256_add_epi32(
                _mm256_slli_epi32(uc, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(ud, uc), fx),
            );
            let usum = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_slli_epi32(utop, 8),
                    _mm256_mullo_epi32(_mm256_sub_epi32(ubot, utop), fy),
                ),
                round_half,
            );
            _mm256_storeu_si256(
                cb_out.as_mut_ptr().add(offset) as *mut __m256i,
                _mm256_srli_epi32(usum, 16),
            );
            let udev = _mm256_max_epi32(
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(ua, c128)),
                    _mm256_abs_epi32(_mm256_sub_epi32(ub, c128)),
                ),
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(uc, c128)),
                    _mm256_abs_epi32(_mm256_sub_epi32(ud, c128)),
                ),
            );
            max_udev_v = _mm256_max_epi32(max_udev_v, udev);

            // Cr channel (bytes 1 and 3)
            let va = _mm256_and_si256(_mm256_srli_epi32(tq, 8), mask_ff);
            let vb = _mm256_srli_epi32(tq, 24);
            let vc = _mm256_and_si256(_mm256_srli_epi32(bq, 8), mask_ff);
            let vd = _mm256_srli_epi32(bq, 24);
            let vtop = _mm256_add_epi32(
                _mm256_slli_epi32(va, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(vb, va), fx),
            );
            let vbot = _mm256_add_epi32(
                _mm256_slli_epi32(vc, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(vd, vc), fx),
            );
            let vsum = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_slli_epi32(vtop, 8),
                    _mm256_mullo_epi32(_mm256_sub_epi32(vbot, vtop), fy),
                ),
                round_half,
            );
            _mm256_storeu_si256(
                cr_out.as_mut_ptr().add(offset) as *mut __m256i,
                _mm256_srli_epi32(vsum, 16),
            );
            let vdev = _mm256_max_epi32(
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(va, c128)),
                    _mm256_abs_epi32(_mm256_sub_epi32(vb, c128)),
                ),
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(vc, c128)),
                    _mm256_abs_epi32(_mm256_sub_epi32(vd, c128)),
                ),
            );
            max_vdev_v = _mm256_max_epi32(max_vdev_v, vdev);
        }
        offset += 8;
    }
    let (mut max_du, mut max_dv) =
        unsafe { (hmax_i32_avx2(max_udev_v), hmax_i32_avx2(max_vdev_v)) };
    for k in offset..w {
        let cx = ((xs[k] + ox) >> 1) - 16384;
        let cy = ((ys[k] + oy) >> 1) - 16384;
        let base = (cy >> 16) as usize * stride + (cx >> 16) as usize * 2;
        let fx = (cx >> 8) & 255;
        let fy = (cy >> 8) & 255;
        let (ua, ub, uc, ud) = (
            i32::from(uv[base]),
            i32::from(uv[base + 2]),
            i32::from(uv[base + stride]),
            i32::from(uv[base + stride + 2]),
        );
        let (va, vb, vc, vd) = (
            i32::from(uv[base + 1]),
            i32::from(uv[base + 3]),
            i32::from(uv[base + stride + 1]),
            i32::from(uv[base + stride + 3]),
        );
        cb_out[k] = bilerp_i32(ua, ub, uc, ud, fx, fy);
        cr_out[k] = bilerp_i32(va, vb, vc, vd, fx, fy);
        max_du = max_du.max(max_dev4_128(ua, ub, uc, ud));
        max_dv = max_dv.max(max_dev4_128(va, vb, vc, vd));
    }
    (max_du, max_dv)
}

enum ChromaStripe<'a> {
    Nv12 {
        uv: &'a mut [u8],
        uv_stride: usize,
    },
    Yuv420p {
        u: &'a mut [u8],
        u_stride: usize,
        v: &'a mut [u8],
        v_stride: usize,
    },
}

impl ChromaStripe<'_> {
    #[inline]
    fn write_uv(&mut self, cy: usize, cx: usize, u_val: u8, v_val: u8) {
        match self {
            Self::Nv12 { uv, uv_stride } => {
                let off = cy * *uv_stride + cx * 2;
                uv[off] = u_val;
                uv[off + 1] = v_val;
            }
            Self::Yuv420p {
                u,
                u_stride,
                v,
                v_stride,
            } => {
                u[cy * *u_stride + cx] = u_val;
                v[cy * *v_stride + cx] = v_val;
            }
        }
    }

    #[inline]
    fn write_uv_row(
        &mut self,
        cy: usize,
        cx0: usize,
        cw: usize,
        u_vals: &[u8; 8],
        v_vals: &[u8; 8],
    ) {
        match self {
            Self::Nv12 { uv, uv_stride } => {
                let off = cy * *uv_stride + cx0 * 2;
                let dst = &mut uv[off..off + cw * 2];
                for c in 0..cw {
                    dst[c * 2] = u_vals[c];
                    dst[c * 2 + 1] = v_vals[c];
                }
            }
            Self::Yuv420p {
                u,
                u_stride,
                v,
                v_stride,
            } => {
                let u_off = cy * *u_stride + cx0;
                let v_off = cy * *v_stride + cx0;
                u[u_off..u_off + cw].copy_from_slice(&u_vals[..cw]);
                v[v_off..v_off + cw].copy_from_slice(&v_vals[..cw]);
            }
        }
    }

    #[inline]
    fn fill_rect_neutral(&mut self, cy0: usize, cx0: usize, cw: usize, ch: usize) {
        match self {
            Self::Nv12 { uv, uv_stride } => {
                for r in 0..ch {
                    let off = (cy0 + r) * *uv_stride + cx0 * 2;
                    uv[off..off + cw * 2].fill(128);
                }
            }
            Self::Yuv420p {
                u,
                u_stride,
                v,
                v_stride,
            } => {
                for r in 0..ch {
                    let u_off = (cy0 + r) * *u_stride + cx0;
                    let v_off = (cy0 + r) * *v_stride + cx0;
                    u[u_off..u_off + cw].fill(128);
                    v[v_off..v_off + cw].fill(128);
                }
            }
        }
    }
}

struct StripeOut<'a> {
    y0: u32,
    sh: u32,
    y_stride: usize,
    y_plane: &'a mut [u8],
    chroma: ChromaStripe<'a>,
}

struct RenderContext<'a> {
    geom: &'a FrameGeometry<'a>,
    sources: FastSourcePlanes<'a>,
    delivery_color: YuvColor,
    output_color: &'a PreparedOutputColor,
    color_matches: Option<&'a [ColorMatchRgb]>,
    yuv_to_rgb: FastYuvToRgb,
    /// Present when rendering directly to 8-bit 4:2:0 YUV (value is black luma code: `0` or `16`).
    direct_black_y: Option<u8>,
    quality: CpuRenderQuality,
    use_avx2: bool,
    cached_stripes: Option<&'a [Vec<TileLeaf>]>,
}

thread_local! {
    static STRIPE_TILES: RefCell<Vec<TileLeaf>> = const { RefCell::new(Vec::new()) };
    static STRIPE_RGB: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Render one frame directly into strided `NV12` or planar `YUV420P` output planes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_frame_delivery(
    geom: &FrameGeometry<'_>,
    sources: FastSourcePlanes<'_>,
    source_color: YuvColor,
    delivery_color: YuvColor,
    output_color: &PreparedOutputColor,
    color_matches: Option<&[ColorMatchRgb]>,
    quality: CpuRenderQuality,
    cached_stripes: Option<&[Vec<TileLeaf>]>,
    pool: Option<&mut CpuWorkerPool>,
    out: HostOutputPlanesMut<'_>,
) {
    let (out_w, out_h) = (geom.delivery_w as usize, geom.delivery_h as usize);
    if out_w == 0 || out_h == 0 {
        return;
    }

    let all_fit_q16 = geom
        .plane_maps
        .iter()
        .all(|pm| pm.stored_w <= 32767 && pm.stored_h <= 32767);
    let can_direct_yuv = all_fit_q16
        && output_color.is_identity()
        && color_matches.is_none()
        && sources.sample_format() == YuvSampleFormat::Unorm8
        && source_color.matrix == delivery_color.matrix
        && source_color.full_range == delivery_color.full_range;

    let direct_black_y = can_direct_yuv.then_some(if delivery_color.full_range { 0 } else { 16 });

    let yuv_to_rgb = match sources.sample_format() {
        YuvSampleFormat::Unorm8 => FastYuvToRgb::for_u8(source_color),
        YuvSampleFormat::P010 => FastYuvToRgb::for_p010_code(source_color),
    };

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let ctx = RenderContext {
        geom,
        sources,
        delivery_color,
        output_color,
        color_matches,
        yuv_to_rgb,
        direct_black_y,
        quality,
        use_avx2,
        cached_stripes,
    };

    let stripe_h = TILE_SIZE as usize;
    let stripe_count_total = out_h.div_ceil(stripe_h);
    let mut stripes: Vec<StripeOut<'_>> = Vec::with_capacity(stripe_count_total);

    match out {
        HostOutputPlanesMut::Nv12 {
            y,
            y_stride,
            uv,
            uv_stride,
        } => {
            for (idx, (yb, uvb)) in y
                .chunks_mut(stripe_h.saturating_mul(y_stride))
                .zip(uv.chunks_mut((stripe_h / 2).saturating_mul(uv_stride)))
                .take(stripe_count_total)
                .enumerate()
            {
                let y0 = (idx * stripe_h) as u32;
                let sh = (out_h - idx * stripe_h).min(stripe_h) as u32;
                stripes.push(StripeOut {
                    y0,
                    sh,
                    y_stride,
                    y_plane: yb,
                    chroma: ChromaStripe::Nv12 { uv: uvb, uv_stride },
                });
            }
        }
        HostOutputPlanesMut::Yuv420p {
            y,
            y_stride,
            u,
            u_stride,
            v,
            v_stride,
        } => {
            for (idx, ((yb, ub), vb)) in y
                .chunks_mut(stripe_h.saturating_mul(y_stride))
                .zip(u.chunks_mut((stripe_h / 2).saturating_mul(u_stride)))
                .zip(v.chunks_mut((stripe_h / 2).saturating_mul(v_stride)))
                .take(stripe_count_total)
                .enumerate()
            {
                let y0 = (idx * stripe_h) as u32;
                let sh = (out_h - idx * stripe_h).min(stripe_h) as u32;
                stripes.push(StripeOut {
                    y0,
                    sh,
                    y_stride,
                    y_plane: yb,
                    chroma: ChromaStripe::Yuv420p {
                        u: ub,
                        u_stride,
                        v: vb,
                        v_stride,
                    },
                });
            }
        }
        _ => unreachable!("CPU delivery validated as Nv12 or Yuv420p"),
    }

    let stripe_count = stripes.len();
    if let Some(pool) = pool
        && stripe_count > 1
    {
        let queue = std::sync::Mutex::new(stripes.into_iter().enumerate());
        pool.for_each_task(stripe_count, |_| {
            let next = {
                let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
                g.next()
            };
            if let Some((stripe_idx, mut stripe)) = next {
                render_one_stripe(&ctx, stripe_idx, &mut stripe);
            }
        });
    } else {
        for (stripe_idx, mut stripe) in stripes.into_iter().enumerate() {
            render_one_stripe(&ctx, stripe_idx, &mut stripe);
        }
    }
}

fn render_one_stripe(ctx: &RenderContext<'_>, stripe_idx: usize, stripe: &mut StripeOut<'_>) {
    if let Some(cached) = ctx.cached_stripes {
        render_stripe_tiles(ctx, &cached[stripe_idx], stripe);
    } else {
        STRIPE_TILES.with(|cell| {
            let mut tiles = cell.borrow_mut();
            ctx.geom.plan_stripe(stripe.y0, stripe.sh, &mut tiles);
            render_stripe_tiles(ctx, &tiles, stripe);
        });
    }
}

fn render_stripe_tiles(ctx: &RenderContext<'_>, tiles: &[TileLeaf], stripe: &mut StripeOut<'_>) {
    if let Some(black_y) = ctx.direct_black_y {
        if ctx.quality == CpuRenderQuality::FastRealtime {
            for tile in tiles {
                render_tile_fast_realtime(ctx, black_y, tile, stripe);
            }
            return;
        }
        let mut prev: Option<&TileLeaf> = None;
        // Double-buffered halo slots avoid copying/zeroing boundary caches on every tile.
        let mut halo_slots = [PrevRightHalo::EMPTY; 2];
        let mut active_slot: Option<usize> = None;
        let mut seam_halo_slots = [PrevSeamRightHalo::EMPTY; 2];
        let mut active_seam_slot: Option<usize> = None;
        for tile in tiles {
            let same_left = prev.is_some_and(|p| tile_left_matches(p, tile));
            render_tile_direct_yuv(
                ctx,
                black_y,
                tile,
                same_left,
                &mut halo_slots,
                &mut active_slot,
                &mut seam_halo_slots,
                &mut active_seam_slot,
                stripe,
            );
            prev = Some(tile);
        }
        return;
    }

    // Fused stripe-local RGB -> cosited-left 4:2:0 packing (stays L2-hot, zero full-frame RGBA).
    let out_w = ctx.geom.delivery_w as usize;
    let sh = stripe.sh as usize;
    STRIPE_RGB.with(|cell| {
        let mut rgb = cell.borrow_mut();
        let needed = out_w * sh * 3;
        if rgb.len() < needed {
            rgb.resize(needed, 0);
        }
        let rgb_slice = &mut rgb[..needed];
        for tile in tiles {
            render_tile_rgb(ctx, tile, stripe.y0, out_w, rgb_slice);
        }
        match &mut stripe.chroma {
            ChromaStripe::Nv12 { uv, uv_stride } => {
                pack_rgb_stripe_to_nv12(
                    rgb_slice,
                    out_w,
                    sh,
                    ctx.delivery_color,
                    stripe.y_plane,
                    stripe.y_stride,
                    uv,
                    *uv_stride,
                );
            }
            ChromaStripe::Yuv420p {
                u,
                u_stride,
                v,
                v_stride,
            } => {
                pack_rgb_stripe_to_yuv420p(
                    rgb_slice,
                    out_w,
                    sh,
                    ctx.delivery_color,
                    stripe.y_plane,
                    stripe.y_stride,
                    u,
                    *u_stride,
                    v,
                    *v_stride,
                );
            }
        }
    });
}

// ============================================================================
// Direct YUV tile rendering (zero RGB conversion, zero intermediate buffer)
// ============================================================================

/// Returns `true` when `prev` is guaranteed to cover the entire left neighbor column `x0 - 1`
/// of `tile` with the exact same surface (so extrapolating `col = -1` into `tile` is exact).
#[inline]
fn tile_left_matches(prev: &TileLeaf, tile: &TileLeaf) -> bool {
    match (prev, tile) {
        (
            TileLeaf::Uncovered {
                x0: px0,
                y0: py0,
                w: pw,
                h: ph,
            },
            TileLeaf::Uncovered { x0, y0, h, .. },
        ) => *px0 + *pw == *x0 && *py0 <= *y0 && *py0 + *ph >= *y0 + *h,
        (
            TileLeaf::SingleCam {
                x0: px0,
                y0: py0,
                w: pw,
                h: ph,
                camera: pcam,
                rgss: prgss,
                ..
            },
            TileLeaf::SingleCam {
                x0,
                y0,
                h,
                camera,
                rgss,
                ..
            },
        ) => {
            *pcam == *camera
                && *prgss == *rgss
                && *px0 + *pw == *x0
                && *py0 <= *y0
                && *py0 + *ph >= *y0 + *h
        }
        (TileLeaf::Seam2(p), TileLeaf::Seam2(t)) => {
            p.cam0 == t.cam0
                && p.cam1 == t.cam1
                && p.rgss == t.rgss
                && p.x0 + p.w == t.x0
                && p.y0 <= t.y0
                && p.y0 + p.h >= t.y0 + t.h
        }
        _ => false,
    }
}

/// Recompute the single leftmost cosited-left chroma column (`cx = x0 / 2`) of a tile whose left
/// neighbor `x0 - 1` may cross a coverage, seam, or camera boundary.
fn fixup_tile_left_chroma_col(
    ctx: &RenderContext<'_>,
    x0: u32,
    y0: u32,
    h: u32,
    tile_is_uncovered: bool,
    stripe: &mut StripeOut<'_>,
) {
    let local_y0 = (y0 - stripe.y0) as usize;
    let cx = (x0 as usize) / 2;
    let (dx_ndc, dy_ndc) = (
        0.5 / f64::from(ctx.geom.viewport.width),
        -0.5 / f64::from(ctx.geom.viewport.height),
    );
    let (_, [cb_r, cb_g, cb_b], [cr_r, cr_g, cr_b]) =
        crate::render::color::yuv_encode_coefficients(ctx.delivery_color);
    let (_, _, c_sc) = crate::render::color::yuv_encode_range(ctx.delivery_color);
    let x_left = x0 - 1;
    let x_next = (x0 + 1).min(ctx.geom.delivery_w - 1);

    for pair in 0..(h as usize / 2) {
        let r0 = pair * 2;
        let py0 = y0 + r0 as u32;
        let py1 = py0 + 1;
        let t0 = eval_exact_pixel_rgb(ctx, x_left, py0, dx_ndc, dy_ndc);
        let b0 = eval_exact_pixel_rgb(ctx, x_left, py1, dx_ndc, dy_ndc);
        let avg = if tile_is_uncovered {
            if t0 == [0.0; 3] && b0 == [0.0; 3] {
                continue;
            }
            [
                (t0[0] + b0[0]) * 0.125,
                (t0[1] + b0[1]) * 0.125,
                (t0[2] + b0[2]) * 0.125,
            ]
        } else {
            let t1 = eval_exact_pixel_rgb(ctx, x0, py0, dx_ndc, dy_ndc);
            let t2 = eval_exact_pixel_rgb(ctx, x_next, py0, dx_ndc, dy_ndc);
            let b1 = eval_exact_pixel_rgb(ctx, x0, py1, dx_ndc, dy_ndc);
            let b2 = eval_exact_pixel_rgb(ctx, x_next, py1, dx_ndc, dy_ndc);
            [
                ((t0[0] + 2.0 * t1[0] + t2[0]) + (b0[0] + 2.0 * b1[0] + b2[0])) * 0.125,
                ((t0[1] + 2.0 * t1[1] + t2[1]) + (b0[1] + 2.0 * b1[1] + b2[1])) * 0.125,
                ((t0[2] + 2.0 * t1[2] + t2[2]) + (b0[2] + 2.0 * b1[2] + b2[2])) * 0.125,
            ]
        };
        let cu = (128.5 + c_sc * (cb_r * avg[0] + cb_g * avg[1] + cb_b * avg[2])).clamp(0.0, 255.0)
            as u8;
        let cv = (128.5 + c_sc * (cr_r * avg[0] + cr_g * avg[1] + cr_b * avg[2])).clamp(0.0, 255.0)
            as u8;
        stripe.chroma.write_uv((local_y0 + r0) / 2, cx, cu, cv);
    }
}

/// Exact rightmost-column coordinates cached across adjacent same-camera tiles so cold
/// fallbacks match the fast path's boundary geometry identically.
#[derive(Clone, Copy)]
struct HaloColCoords {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

/// Cached rightmost-column (`col = w - 1`) chroma, raw gamut bounds, and exact sampling geometry
/// from the immediately preceding `SingleCam` tile in a stripe. Double-buffered in-place so
/// 1-tap tiles never touch `last_rgss_taps` and no per-tile struct copy or zero-fill occurs.
#[derive(Clone, Copy)]
struct PrevRightHalo {
    x_end: u32,
    y0: u32,
    h: u32,
    camera: u16,
    rgss: bool,
    /// Per row-pair `(cb_sum, cr_sum, max_du, max_dv, raw_ymin, raw_ymax)`.
    pairs: [(i32, i32, i32, i32, i32, i32); 8],
    /// Per row-pair rightmost column Q16 coordinates for exact cold fallback reuse.
    last_coords: [HaloColCoords; 8],
    /// Per row-pair rightmost column RGSS taps (written/read only when `rgss == true`).
    last_rgss_taps: [(Option<RgssTaps>, Option<RgssTaps>); 8],
}

impl PrevRightHalo {
    const EMPTY: Self = Self {
        x_end: 0,
        y0: 0,
        h: 0,
        camera: 0,
        rgss: false,
        pairs: [(256, 256, 0, 0, 128, 128); 8],
        last_coords: [HaloColCoords {
            x0: 0,
            y0: 0,
            x1: 0,
            y1: 0,
        }; 8],
        last_rgss_taps: [(None, None); 8],
    };
}

/// Cached rightmost-column (`col = w - 1`) samples, coordinates, weights, and RGSS taps for
/// one row-pair of a `Seam2` tile so adjacent seam tiles share exact boundary geometry without
/// linear extrapolation or redundant exact-ray fixups.
#[derive(Clone, Copy)]
struct SeamHaloCol {
    x0a: i32,
    y0a: i32,
    x0b: i32,
    y0b: i32,
    x1a: i32,
    y1a: i32,
    x1b: i32,
    y1b: i32,
    t0a: Option<RgssTaps>,
    t0b: Option<RgssTaps>,
    t1a: Option<RgssTaps>,
    t1b: Option<RgssTaps>,
    w0: i32,
    w1: i32,
    cb: i32,
    cr: i32,
    du0: i32,
    dv0: i32,
    du1: i32,
    dv1: i32,
    l0_min: i32,
    l0_max: i32,
    l1_min: i32,
    l1_max: i32,
}

impl SeamHaloCol {
    const EMPTY: Self = Self {
        x0a: 0,
        y0a: 0,
        x0b: 0,
        y0b: 0,
        x1a: 0,
        y1a: 0,
        x1b: 0,
        y1b: 0,
        t0a: None,
        t0b: None,
        t1a: None,
        t1b: None,
        w0: 0,
        w1: 0,
        cb: 256,
        cr: 256,
        du0: 0,
        dv0: 0,
        du1: 0,
        dv1: 0,
        l0_min: 128,
        l0_max: 128,
        l1_min: 128,
        l1_max: 128,
    };
}

/// Double-buffered rightmost-column cache for adjacent `Seam2` tiles.
#[derive(Clone, Copy)]
struct PrevSeamRightHalo {
    x_end: u32,
    y0: u32,
    h: u32,
    cam0: u16,
    cam1: u16,
    pairs: [SeamHaloCol; 8],
}

impl PrevSeamRightHalo {
    const EMPTY: Self = Self {
        x_end: 0,
        y0: 0,
        h: 0,
        cam0: 0,
        cam1: 0,
        pairs: [SeamHaloCol::EMPTY; 8],
    };
}

#[allow(clippy::too_many_arguments)]
fn render_tile_direct_yuv(
    ctx: &RenderContext<'_>,
    black_y: u8,
    tile: &TileLeaf,
    same_left: bool,
    halo_slots: &mut [PrevRightHalo; 2],
    active_slot: &mut Option<usize>,
    seam_halo_slots: &mut [PrevSeamRightHalo; 2],
    active_seam_slot: &mut Option<usize>,
    stripe: &mut StripeOut<'_>,
) {
    let out_y_stride = stripe.y_stride;
    match tile {
        TileLeaf::Uncovered { x0, y0, w, h } => {
            *active_slot = None;
            *active_seam_slot = None;
            let (x0_u, y0_u, w_u, h_u) = (*x0, *y0, *w, *h);
            let local_y0 = (y0_u - stripe.y0) as usize;
            let x0_idx = x0_u as usize;
            let (w_idx, h_idx) = (w_u as usize, h_u as usize);
            for r in 0..h_idx {
                let off = (local_y0 + r) * out_y_stride + x0_idx;
                stripe.y_plane[off..off + w_idx].fill(black_y);
            }
            stripe
                .chroma
                .fill_rect_neutral(local_y0 / 2, x0_idx / 2, w_idx / 2, h_idx / 2);
            if x0_u > 0 && !same_left {
                fixup_tile_left_chroma_col(ctx, x0_u, y0_u, h_u, true, stripe);
            }
        }
        TileLeaf::SingleCam {
            x0,
            y0,
            w,
            h,
            camera,
            rgss,
            stencil_px,
        } => {
            *active_seam_slot = None;
            let pm = &ctx.geom.plane_maps[*camera as usize];
            let (read_idx, write_idx) = match *active_slot {
                Some(0) => (Some(0), 1),
                Some(1) => (Some(1), 0),
                _ => (None, 0),
            };
            let (s0, s1) = halo_slots.split_at_mut(1);
            let (halo_in_ref, halo_out_ref): (Option<&PrevRightHalo>, &mut PrevRightHalo) =
                if write_idx == 1 {
                    let prev_ref = read_idx.map(|_| &s0[0]);
                    (prev_ref, &mut s1[0])
                } else {
                    let prev_ref = read_idx.map(|_| &s1[0]);
                    (prev_ref, &mut s0[0])
                };
            let halo_in = halo_in_ref.filter(|p| {
                same_left
                    && p.x_end == *x0
                    && p.y0 == *y0
                    && p.h == *h
                    && p.camera == *camera
                    && p.rgss == *rgss
            });
            halo_out_ref.x_end = *x0 + *w;
            halo_out_ref.y0 = *y0;
            halo_out_ref.h = *h;
            halo_out_ref.camera = *camera;
            halo_out_ref.rgss = *rgss;
            let had_halo = halo_in.is_some();
            if !*rgss {
                render_single_direct_1tap(
                    ctx,
                    pm,
                    *x0,
                    *y0,
                    *w,
                    *h,
                    stencil_px,
                    halo_in,
                    halo_out_ref,
                    stripe,
                );
            } else {
                render_single_direct_rgss(
                    ctx,
                    pm,
                    *x0,
                    *y0,
                    *w,
                    *h,
                    stencil_px,
                    halo_in,
                    halo_out_ref,
                    stripe,
                );
            }
            *active_slot = (*w > 0 && *h >= 2 && *h <= 16).then_some(write_idx);
            if *x0 > 0 && !had_halo {
                fixup_tile_left_chroma_col(ctx, *x0, *y0, *h, false, stripe);
            }
        }
        TileLeaf::Seam2(seam) => {
            *active_slot = None;
            let (read_idx, write_idx) = match *active_seam_slot {
                Some(0) => (Some(0), 1),
                Some(1) => (Some(1), 0),
                _ => (None, 0),
            };
            let (s0, s1) = seam_halo_slots.split_at_mut(1);
            let (seam_in_ref, seam_out_ref): (Option<&PrevSeamRightHalo>, &mut PrevSeamRightHalo) =
                if write_idx == 1 {
                    let prev_ref = read_idx.map(|_| &s0[0]);
                    (prev_ref, &mut s1[0])
                } else {
                    let prev_ref = read_idx.map(|_| &s1[0]);
                    (prev_ref, &mut s0[0])
                };
            let seam_in = seam_in_ref.filter(|p| {
                p.x_end == seam.x0
                    && p.y0 == seam.y0
                    && p.h == seam.h
                    && p.cam0 == seam.cam0
                    && p.cam1 == seam.cam1
            });
            seam_out_ref.x_end = seam.x0 + seam.w;
            seam_out_ref.y0 = seam.y0;
            seam_out_ref.h = seam.h;
            seam_out_ref.cam0 = seam.cam0;
            seam_out_ref.cam1 = seam.cam1;
            let had_seam_halo = seam_in.is_some();
            render_seam2_direct(
                ctx,
                seam.x0,
                seam.y0,
                seam.w,
                seam.h,
                seam.cam0 as usize,
                seam.cam1 as usize,
                seam.rgss,
                &seam.stencil_px0,
                &seam.stencil_px1,
                &seam.stencil_delta,
                seam_in,
                seam_out_ref,
                stripe,
            );
            *active_seam_slot = (seam.w > 0 && seam.h >= 2 && seam.h <= 16).then_some(write_idx);
            if seam.x0 > 0 && !had_seam_halo {
                fixup_tile_left_chroma_col(ctx, seam.x0, seam.y0, seam.h, false, stripe);
            }
        }
        TileLeaf::ExactPixel { x0, y0, w, h } => {
            *active_slot = None;
            *active_seam_slot = None;
            render_exact_direct(ctx, *x0, *y0, *w, *h, stripe);
        }
    }
}

/// Evaluate the 3 horizontal knots `[p0, pm, p1]` of a 3×3 stencil at vertical fraction `ty`.
#[inline]
fn eval_row_knots(s: &[[f64; 2]; 9], ty: f64) -> ([f64; 2], [f64; 2], [f64; 2]) {
    (
        [
            eval_quad_1d(s[0][0], s[3][0], s[6][0], ty),
            eval_quad_1d(s[0][1], s[3][1], s[6][1], ty),
        ],
        [
            eval_quad_1d(s[1][0], s[4][0], s[7][0], ty),
            eval_quad_1d(s[1][1], s[4][1], s[7][1], ty),
        ],
        [
            eval_quad_1d(s[2][0], s[5][0], s[8][0], ty),
            eval_quad_1d(s[2][1], s[5][1], s[8][1], ty),
        ],
    )
}

/// Conservative in-gamut check for a 2×2 luma block using worst-case chroma excursions
/// `(max_du, max_dv)` from neutral `128` across the contributing chroma texel neighborhood.
///
/// When true, `YuvToRgb -> clamp([0, 1]) -> YuvEncode` is an exact identity on all 4 pixels
/// and every contributing chroma tap.
#[inline]
fn quad_in_gamut_exc_u8(
    y00: i32,
    y01: i32,
    y10: i32,
    y11: i32,
    max_du: i32,
    max_dv: i32,
    full_range: bool,
) -> bool {
    let y_min = y00.min(y01).min(y10).min(y11);
    let y_max = y00.max(y01).max(y10).max(y11);
    // Conservative upper bound covering BT.709 (1.8556), BT.2020 (1.8814), BT.601 (1.772):
    // `122/64 = 1.90625`, `102/64 = 1.59375`.
    let exc = ((max_du * 122).max(max_dv * 102) + 63) >> 6;
    if full_range {
        y_min >= exc && y_max + exc <= 255
    } else {
        y_min >= 16 + exc && y_max + exc <= 235
    }
}

#[allow(clippy::too_many_arguments)]
fn render_single_direct_1tap(
    ctx: &RenderContext<'_>,
    pm: &CameraPlaneMap,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    stencil: &[[f64; 2]; 9],
    halo_in: Option<&PrevRightHalo>,
    halo_out: &mut PrevRightHalo,
    stripe: &mut StripeOut<'_>,
) {
    let out_y_stride = stripe.y_stride;
    let local_y0 = (y0 - stripe.y0) as usize;
    let x0_u = x0 as usize;
    let (w_u, h_u) = (w as usize, h as usize);
    let (sw, sh) = (pm.stored_w as usize, pm.stored_h as usize);
    let inv_hm1 = if h_u > 1 { 1.0 / (h_u - 1) as f64 } else { 0.0 };
    let luma_box = pm.interior_luma_fp;
    let chroma_box = pm.interior_chroma_fp;
    let (y_src, y_stride) = ctx.sources.y_slice_and_stride_u8(pm.stream, sw);
    let src_full = ctx.delivery_color.full_range;
    let cx0 = x0_u / 2;
    let cw = w_u / 2;

    let mut xs0 = [0i32; 16];
    let mut ys0 = [0i32; 16];
    let mut xs1 = [0i32; 16];
    let mut ys1 = [0i32; 16];
    let mut cb0 = [0i32; 16];
    let mut cr0 = [0i32; 16];
    let mut cb1 = [0i32; 16];
    let mut cr1 = [0i32; 16];

    for pair in 0..(h_u / 2) {
        let r0 = pair * 2;
        let r1 = r0 + 1;
        let (p0a, pma, p1a) = eval_row_knots(stencil, r0 as f64 * inv_hm1);
        let (p0b, pmb, p1b) = eval_row_knots(stencil, r1 as f64 * inv_hm1);
        let (min_x0, max_x0, min_y0, max_y0) =
            step_quad_row_q16(p0a, pma, p1a, w_u, &mut xs0, &mut ys0);
        let (min_x1, max_x1, min_y1, max_y1) =
            step_quad_row_q16(p0b, pmb, p1b, w_u, &mut xs1, &mut ys1);

        let interior0 = min_x0 >= luma_box[0]
            && max_x0 < luma_box[2]
            && min_y0 >= luma_box[1]
            && max_y0 < luma_box[3];
        let interior1 = min_x1 >= luma_box[0]
            && max_x1 < luma_box[2]
            && min_y1 >= luma_box[1]
            && max_y1 < luma_box[3];

        // Emit row r0 luma and collect SIMD row-wide `(ymin, ymax)`.
        let y_row0_off = (local_y0 + r0) * out_y_stride + x0_u;
        let (y0_min, y0_max) = {
            let y_row0 = &mut stripe.y_plane[y_row0_off..y_row0_off + w_u];
            if interior0 {
                sample_y_interior_batch_u8(y_src, y_stride, &xs0, &ys0, w_u, y_row0, ctx.use_avx2)
            } else {
                let (mut mn, mut mx) = (255i32, 0i32);
                for i in 0..w_u {
                    let v = ctx
                        .sources
                        .sample_y_clamped(pm.stream, sw, sh, luma_box, xs0[i], ys0[i]);
                    y_row0[i] = v as u8;
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                (mn, mx)
            }
        };

        // Emit row r1 luma and collect SIMD row-wide `(ymin, ymax)`.
        let y_row1_off = (local_y0 + r1) * out_y_stride + x0_u;
        let (y1_min, y1_max) = {
            let y_row1 = &mut stripe.y_plane[y_row1_off..y_row1_off + w_u];
            if interior1 {
                sample_y_interior_batch_u8(y_src, y_stride, &xs1, &ys1, w_u, y_row1, ctx.use_avx2)
            } else {
                let (mut mn, mut mx) = (255i32, 0i32);
                for i in 0..w_u {
                    let v = ctx
                        .sources
                        .sample_y_clamped(pm.stream, sw, sh, luma_box, xs1[i], ys1[i]);
                    y_row1[i] = v as u8;
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                (mn, mx)
            }
        };

        // Sample all `w_u` chroma columns directly in SIMD (zero intermediate stack copies),
        // returning row-wide `(max_du, max_dv)` from neutral `128`.
        let cy = (local_y0 + r0) / 2;
        let chroma_interior0 = ((min_x0 >> 1) - 16384) >= chroma_box[0]
            && ((max_x0 >> 1) - 16384) < chroma_box[2]
            && ((min_y0 >> 1) - 16384) >= chroma_box[1]
            && ((max_y0 >> 1) - 16384) < chroma_box[3];
        let chroma_interior1 = ((min_x1 >> 1) - 16384) >= chroma_box[0]
            && ((max_x1 >> 1) - 16384) < chroma_box[2]
            && ((min_y1 >> 1) - 16384) >= chroma_box[1]
            && ((max_y1 >> 1) - 16384) < chroma_box[3];

        let (du0_max, dv0_max) = if chroma_interior0 {
            sample_uv_row16_interior_u8(
                ctx.sources,
                pm.stream,
                sw,
                &xs0,
                &ys0,
                0,
                0,
                w_u,
                &mut cb0,
                &mut cr0,
                ctx.use_avx2,
            )
        } else {
            let (mut mdu, mut mdv) = (0i32, 0i32);
            for i in 0..w_u {
                let (cb, cr, du, dv) = ctx.sources.sample_uv_clamped_with_dev(
                    pm.stream,
                    sw,
                    sh,
                    chroma_box,
                    (xs0[i] >> 1) - 16384,
                    (ys0[i] >> 1) - 16384,
                );
                cb0[i] = cb;
                cr0[i] = cr;
                mdu = mdu.max(du);
                mdv = mdv.max(dv);
            }
            (mdu, mdv)
        };

        let (du1_max, dv1_max) = if chroma_interior1 {
            sample_uv_row16_interior_u8(
                ctx.sources,
                pm.stream,
                sw,
                &xs1,
                &ys1,
                0,
                0,
                w_u,
                &mut cb1,
                &mut cr1,
                ctx.use_avx2,
            )
        } else {
            let (mut mdu, mut mdv) = (0i32, 0i32);
            for i in 0..w_u {
                let (cb, cr, du, dv) = ctx.sources.sample_uv_clamped_with_dev(
                    pm.stream,
                    sw,
                    sh,
                    chroma_box,
                    (xs1[i] >> 1) - 16384,
                    (ys1[i] >> 1) - 16384,
                );
                cb1[i] = cb;
                cr1[i] = cr;
                mdu = mdu.max(du);
                mdv = mdv.max(dv);
            }
            (mdu, mdv)
        };

        let tile_max_du = du0_max.max(du1_max);
        let tile_max_dv = dv0_max.max(dv1_max);

        // Save rightmost column's raw unclamped chroma, luma bounds, and exact coordinates BEFORE
        // any out-of-gamut fallback so the next same-camera tile can reuse them identically.
        if w_u > 0 && pair < 8 {
            let last = w_u - 1;
            let ly0 = i32::from(stripe.y_plane[y_row0_off + last]);
            let ly1 = i32::from(stripe.y_plane[y_row1_off + last]);
            halo_out.pairs[pair] = (
                cb0[last] + cb1[last],
                cr0[last] + cr1[last],
                tile_max_du,
                tile_max_dv,
                ly0.min(ly1),
                ly0.max(ly1),
            );
            halo_out.last_coords[pair] = HaloColCoords {
                x0: xs0[last],
                y0: ys0[last],
                x1: xs1[last],
                y1: ys1[last],
            };
        }

        if cw == 0 {
            continue;
        }

        // Reuse the previous adjacent same-camera tile's rightmost column when available;
        // otherwise sample the 1-pixel left halo (`col = -1`) once per row pair.
        let (left_cb, left_cr, left_du, left_dv, left_ymin, left_ymax) = if let Some(h_in) = halo_in
        {
            h_in.pairs[pair]
        } else if x0_u > 0 && w_u >= 2 {
            let lx0 = (i64::from(xs0[0]) * 2 - i64::from(xs0[1])) as i32;
            let ly0 = (i64::from(ys0[0]) * 2 - i64::from(ys0[1])) as i32;
            let lx1 = (i64::from(xs1[0]) * 2 - i64::from(xs1[1])) as i32;
            let ly1 = (i64::from(ys1[0]) * 2 - i64::from(ys1[1])) as i32;
            let (u0, v0, du_a, dv_a) = ctx.sources.sample_uv_clamped_with_dev(
                pm.stream,
                sw,
                sh,
                chroma_box,
                (lx0 >> 1) - 16384,
                (ly0 >> 1) - 16384,
            );
            let (u1, v1, du_b, dv_b) = ctx.sources.sample_uv_clamped_with_dev(
                pm.stream,
                sw,
                sh,
                chroma_box,
                (lx1 >> 1) - 16384,
                (ly1 >> 1) - 16384,
            );
            let ly_0 = ctx
                .sources
                .sample_y_clamped(pm.stream, sw, sh, luma_box, lx0, ly0);
            let ly_1 = ctx
                .sources
                .sample_y_clamped(pm.stream, sw, sh, luma_box, lx1, ly1);
            (
                u0 + u1,
                v0 + v1,
                du_a.max(du_b),
                dv_a.max(dv_b),
                ly_0.min(ly_1),
                ly_0.max(ly_1),
            )
        } else {
            let y0_0 = i32::from(stripe.y_plane[y_row0_off]);
            let y1_0 = i32::from(stripe.y_plane[y_row1_off]);
            (
                cb0[0] + cb1[0],
                cr0[0] + cr1[0],
                tile_max_du,
                tile_max_dv,
                y0_0.min(y1_0),
                y0_0.max(y1_0),
            )
        };

        let row_ymin = y0_min.min(y1_min).min(left_ymin);
        let row_ymax = y0_max.max(y1_max).max(left_ymax);
        let row_max_du = tile_max_du.max(left_du);
        let row_max_dv = tile_max_dv.max(left_dv);

        // Single row-pair-wide gamut check: when true (almost all natural video tiles), every
        // quad in this row pair is mathematically proven in-gamut, so emit all `cw <= 8`
        // cosited-left 6-tap chroma samples directly with zero per-quad checks.
        if quad_in_gamut_exc_u8(
            row_ymin, row_ymax, row_ymin, row_ymax, row_max_du, row_max_dv, src_full,
        ) {
            let mut u_row = [0u8; 8];
            let mut v_row = [0u8; 8];
            let mut prev_cb = left_cb;
            let mut prev_cr = left_cr;
            for c in 0..cw {
                let col = c * 2;
                let c_cb = cb0[col] + cb1[col];
                let c_cr = cr0[col] + cr1[col];
                let r_cb = cb0[col + 1] + cb1[col + 1];
                let r_cr = cr0[col + 1] + cr1[col + 1];
                u_row[c] = ((prev_cb + 2 * c_cb + r_cb + 4) >> 3) as u8;
                v_row[c] = ((prev_cr + 2 * c_cr + r_cr + 4) >> 3) as u8;
                prev_cb = r_cb;
                prev_cr = r_cr;
            }
            stripe.chroma.write_uv_row(cy, cx0, cw, &u_row, &v_row);
            continue;
        }

        // Cold fallback: at least one pixel in the row pair may clamp in RGB [0, 1]^3.
        let ([kr, kg, kb], [cb_r, cb_g, cb_b], [cr_r, cr_g, cr_b]) =
            crate::render::color::yuv_encode_coefficients(ctx.delivery_color);
        let (y_off, y_sc, c_sc) = crate::render::color::yuv_encode_range(ctx.delivery_color);
        let enc_y = |rgb: [f32; 3]| {
            (y_off + y_sc * (kr * rgb[0] + kg * rgb[1] + kb * rgb[2]) + 0.5).clamp(0.0, 255.0) as u8
        };
        let mut prev_cb = left_cb;
        let mut prev_cr = left_cr;
        // Carry raw (pre-clamp) left-neighbor luma bounds across quads so an RGB-clamped overwrite
        // of column `col - 1` never masks a raw gamut excursion in the next quad.
        let mut prev_ly_min = left_ymin;
        let mut prev_ly_max = left_ymax;
        for c in 0..cw {
            let col = c * 2;
            let c_cb = cb0[col] + cb1[col];
            let c_cr = cr0[col] + cr1[col];
            let r_cb = cb0[col + 1] + cb1[col + 1];
            let r_cr = cr0[col + 1] + cr1[col + 1];

            let y00 = i32::from(stripe.y_plane[y_row0_off + col]);
            let y01 = i32::from(stripe.y_plane[y_row0_off + col + 1]);
            let y10 = i32::from(stripe.y_plane[y_row1_off + col]);
            let y11 = i32::from(stripe.y_plane[y_row1_off + col + 1]);
            let q_ymin = y00.min(y01).min(y10).min(y11).min(prev_ly_min);
            let q_ymax = y00.max(y01).max(y10).max(y11).max(prev_ly_max);

            if !quad_in_gamut_exc_u8(
                q_ymin, q_ymax, q_ymin, q_ymax, row_max_du, row_max_dv, src_full,
            ) {
                let (lp_x0, lp_y0, lp_x1, lp_y1) = if col > 0 {
                    (xs0[col - 1], ys0[col - 1], xs1[col - 1], ys1[col - 1])
                } else if let Some(h_in) = halo_in {
                    let hc = h_in.last_coords[pair];
                    (hc.x0, hc.y0, hc.x1, hc.y1)
                } else if x0_u > 0 && w_u >= 2 {
                    (
                        (i64::from(xs0[0]) * 2 - i64::from(xs0[1])) as i32,
                        (i64::from(ys0[0]) * 2 - i64::from(ys0[1])) as i32,
                        (i64::from(xs1[0]) * 2 - i64::from(xs1[1])) as i32,
                        (i64::from(ys1[0]) * 2 - i64::from(ys1[1])) as i32,
                    )
                } else {
                    (xs0[0], ys0[0], xs1[0], ys1[0])
                };
                let t0 = ctx.sources.sample_rgb(pm, lp_x0, lp_y0, ctx.yuv_to_rgb);
                let t1 = ctx
                    .sources
                    .sample_rgb(pm, xs0[col], ys0[col], ctx.yuv_to_rgb);
                let t2 = ctx
                    .sources
                    .sample_rgb(pm, xs0[col + 1], ys0[col + 1], ctx.yuv_to_rgb);
                let b0 = ctx.sources.sample_rgb(pm, lp_x1, lp_y1, ctx.yuv_to_rgb);
                let b1 = ctx
                    .sources
                    .sample_rgb(pm, xs1[col], ys1[col], ctx.yuv_to_rgb);
                let b2 = ctx
                    .sources
                    .sample_rgb(pm, xs1[col + 1], ys1[col + 1], ctx.yuv_to_rgb);

                stripe.y_plane[y_row0_off + col] = enc_y(t1);
                stripe.y_plane[y_row0_off + col + 1] = enc_y(t2);
                stripe.y_plane[y_row1_off + col] = enc_y(b1);
                stripe.y_plane[y_row1_off + col + 1] = enc_y(b2);
                let avg = [
                    ((t0[0] + 2.0 * t1[0] + t2[0]) + (b0[0] + 2.0 * b1[0] + b2[0])) * 0.125,
                    ((t0[1] + 2.0 * t1[1] + t2[1]) + (b0[1] + 2.0 * b1[1] + b2[1])) * 0.125,
                    ((t0[2] + 2.0 * t1[2] + t2[2]) + (b0[2] + 2.0 * b1[2] + b2[2])) * 0.125,
                ];
                let cu = (128.5 + c_sc * (cb_r * avg[0] + cb_g * avg[1] + cb_b * avg[2]))
                    .clamp(0.0, 255.0) as u8;
                let cv = (128.5 + c_sc * (cr_r * avg[0] + cr_g * avg[1] + cr_b * avg[2]))
                    .clamp(0.0, 255.0) as u8;
                stripe.chroma.write_uv(cy, cx0 + c, cu, cv);
            } else {
                let out_cb = ((prev_cb + 2 * c_cb + r_cb + 4) >> 3) as u8;
                let out_cr = ((prev_cr + 2 * c_cr + r_cr + 4) >> 3) as u8;
                stripe.chroma.write_uv(cy, cx0 + c, out_cb, out_cr);
            }
            prev_cb = r_cb;
            prev_cr = r_cr;
            prev_ly_min = y01.min(y11);
            prev_ly_max = y01.max(y11);
        }
    }
}

/// Compute 4-tap RGSS stored-pixel Q16 offsets from local stored-pixel derivatives.
/// Returns `None` when the pixel is un-minified (`footprint_sq <= RGSS_MIN_SQ`).
#[inline]
fn rgss_tap_offsets_q16(dx: [f64; 2], dy: [f64; 2]) -> Option<[(i32, i32); 4]> {
    let dx_sq = dx[0] * dx[0] + dx[1] * dx[1];
    let dy_sq = dy[0] * dy[0] + dy[1] * dy[1];
    let fp = dx_sq.max(dy_sq);
    if !fp.is_finite() || fp <= RGSS_MIN_SQ {
        return None;
    }
    let sx = ((dx_sq - RGSS_MIN_SQ) * RGSS_INV_SPAN).clamp(0.0, 1.0);
    let sy = ((dy_sq - RGSS_MIN_SQ) * RGSS_INV_SPAN).clamp(0.0, 1.0);
    let (sdx0, sdx1) = (dx[0] * sx, dx[1] * sx);
    let (sdy0, sdy1) = (dy[0] * sy, dy[1] * sy);
    let mut taps = [(0i32, 0i32); 4];
    for (k, &(ox, oy)) in RGSS_OFFSETS.iter().enumerate() {
        taps[k] = (
            ((ox * sdx0 + oy * sdy0) * 65536.0).round() as i32,
            ((ox * sdx1 + oy * sdy1) * 65536.0).round() as i32,
        );
    }
    Some(taps)
}

type RgssTaps = [(i32, i32); 4];

/// Per-row RGSS tap offsets: uniform across the tile row on normal FOVs (enabling SIMD),
/// falling back to exact per-pixel Jacobian offsets when the scale varies across wide-FOV tiles.
enum RowRgssTaps {
    Uniform(Option<RgssTaps>),
    PerPixel(Box<[Option<RgssTaps>; 16]>),
}

impl RowRgssTaps {
    #[inline]
    fn at(&self, i: usize) -> Option<RgssTaps> {
        match self {
            Self::Uniform(t) => *t,
            Self::PerPixel(arr) => arr[i],
        }
    }
}

#[inline]
fn stencil_row_rgss_taps(s: &[[f64; 2]; 9], w: usize, h: usize, r: usize) -> RowRgssTaps {
    let inv_w = 1.0 / (w.max(1) as f64);
    let inv_h = 1.0 / (h.saturating_sub(1).max(1) as f64);
    let ty = r as f64 * inv_h;
    let (p0, pm, p1) = eval_row_knots(s, ty);
    let dx_l = [
        (4.0 * pm[0] - 3.0 * p0[0] - p1[0]) * inv_w,
        (4.0 * pm[1] - 3.0 * p0[1] - p1[1]) * inv_w,
    ];
    let dx_r = [
        (3.0 * p1[0] + p0[0] - 4.0 * pm[0]) * inv_w,
        (3.0 * p1[1] + p0[1] - 4.0 * pm[1]) * inv_w,
    ];
    let col_dy = |c: usize| -> [f64; 2] {
        let ay0 = 2.0 * (s[c][0] - 2.0 * s[c + 3][0] + s[c + 6][0]);
        let by0 = s[c + 6][0] - s[c][0] - ay0;
        let ay1 = 2.0 * (s[c][1] - 2.0 * s[c + 3][1] + s[c + 6][1]);
        let by1 = s[c + 6][1] - s[c][1] - ay1;
        [
            (by0 + 2.0 * ay0 * ty) * inv_h,
            (by1 + 2.0 * ay1 * ty) * inv_h,
        ]
    };
    let dy_l = col_dy(0);
    let dy_m = col_dy(1);
    let dy_r = col_dy(2);

    let tl = rgss_tap_offsets_q16(dx_l, dy_l);
    let tr = rgss_tap_offsets_q16(dx_r, dy_r);
    match (tl, tr) {
        (None, None) => {
            let dx_m = [(p1[0] - p0[0]) * inv_w, (p1[1] - p0[1]) * inv_w];
            if rgss_tap_offsets_q16(dx_m, dy_m).is_none() {
                return RowRgssTaps::Uniform(None);
            }
        }
        (Some(a), Some(b)) => {
            let mut max_diff = 0i32;
            for k in 0..4 {
                max_diff = max_diff
                    .max((a[k].0 - b[k].0).abs())
                    .max((a[k].1 - b[k].1).abs());
            }
            // Within 0.08 px across the entire tile row -> use uniform SIMD taps.
            if max_diff <= 5243 {
                let dx_m = [(p1[0] - p0[0]) * inv_w, (p1[1] - p0[1]) * inv_w];
                return RowRgssTaps::Uniform(rgss_tap_offsets_q16(dx_m, dy_m));
            }
        }
        _ => {}
    }

    let mut arr = [None; 16];
    for (i, slot) in arr.iter_mut().enumerate().take(w) {
        let tx = i as f64 * inv_w;
        let dx = [
            dx_l[0] + (dx_r[0] - dx_l[0]) * tx,
            dx_l[1] + (dx_r[1] - dx_l[1]) * tx,
        ];
        let dy = [
            eval_quad_1d(dy_l[0], dy_m[0], dy_r[0], tx),
            eval_quad_1d(dy_l[1], dy_m[1], dy_r[1], tx),
        ];
        *slot = rgss_tap_offsets_q16(dx, dy);
    }
    RowRgssTaps::PerPixel(Box::new(arr))
}

#[inline]
fn sample_rgss_y_with_minmax(
    sources: FastSourcePlanes<'_>,
    pm: &CameraPlaneMap,
    x_fp: i32,
    y_fp: i32,
    taps: Option<[(i32, i32); 4]>,
) -> (i32, i32, i32) {
    let (sw, sh) = (pm.stored_w as usize, pm.stored_h as usize);
    let lb = pm.interior_luma_fp;
    let tb = pm.tap_luma_fp;
    let Some(taps) = taps else {
        let v = if x_fp >= lb[0] && x_fp < lb[2] && y_fp >= lb[1] && y_fp < lb[3] {
            sources.sample_y_interior(pm.stream, sw, x_fp, y_fp)
        } else {
            sources.sample_y_clamped(pm.stream, sw, sh, lb, x_fp, y_fp)
        };
        return (v, v, v);
    };
    let (mut acc, mut tmin, mut tmax, mut cnt) = (0i32, 255i32, 0i32, 0i32);
    for (ox, oy) in taps {
        let tx = x_fp + ox;
        let ty = y_fp + oy;
        if tx >= tb[0] && tx <= tb[2] && ty >= tb[1] && ty <= tb[3] {
            let v = if tx >= lb[0] && tx < lb[2] && ty >= lb[1] && ty < lb[3] {
                sources.sample_y_interior(pm.stream, sw, tx, ty)
            } else {
                sources.sample_y_clamped(pm.stream, sw, sh, lb, tx, ty)
            };
            acc += v;
            tmin = tmin.min(v);
            tmax = tmax.max(v);
            cnt += 1;
        }
    }
    if cnt == 4 {
        ((acc + 2) >> 2, tmin, tmax)
    } else if cnt > 0 {
        ((acc + cnt / 2) / cnt, tmin, tmax)
    } else {
        let v = sources.sample_y_clamped(pm.stream, sw, sh, lb, x_fp, y_fp);
        (v, v, v)
    }
}

#[inline]
fn sample_rgss_uv_with_dev(
    sources: FastSourcePlanes<'_>,
    pm: &CameraPlaneMap,
    x_fp: i32,
    y_fp: i32,
    taps: Option<[(i32, i32); 4]>,
) -> (i32, i32, i32, i32) {
    let (sw, sh) = (pm.stored_w as usize, pm.stored_h as usize);
    let tb = pm.tap_luma_fp;
    let cb = pm.interior_chroma_fp;
    let Some(taps) = taps else {
        let cx = (x_fp >> 1) - 16384;
        let cy = (y_fp >> 1) - 16384;
        return if cx >= cb[0] && cx < cb[2] && cy >= cb[1] && cy < cb[3] {
            sources.sample_uv_interior_with_dev(pm.stream, sw, cx, cy)
        } else {
            sources.sample_uv_clamped_with_dev(pm.stream, sw, sh, cb, cx, cy)
        };
    };
    let (mut au, mut av, mut max_du, mut max_dv, mut cnt) = (0i32, 0i32, 0i32, 0i32, 0i32);
    for (ox, oy) in taps {
        let tx = x_fp + ox;
        let ty = y_fp + oy;
        if tx >= tb[0] && tx <= tb[2] && ty >= tb[1] && ty <= tb[3] {
            let cx = (tx >> 1) - 16384;
            let cy = (ty >> 1) - 16384;
            let (u, v, du, dv) = if cx >= cb[0] && cx < cb[2] && cy >= cb[1] && cy < cb[3] {
                sources.sample_uv_interior_with_dev(pm.stream, sw, cx, cy)
            } else {
                sources.sample_uv_clamped_with_dev(pm.stream, sw, sh, cb, cx, cy)
            };
            au += u;
            av += v;
            max_du = max_du.max(du);
            max_dv = max_dv.max(dv);
            cnt += 1;
        }
    }
    if cnt == 4 {
        ((au + 2) >> 2, (av + 2) >> 2, max_du, max_dv)
    } else if cnt > 0 {
        ((au + cnt / 2) / cnt, (av + cnt / 2) / cnt, max_du, max_dv)
    } else {
        let cx = (x_fp >> 1) - 16384;
        let cy = (y_fp >> 1) - 16384;
        sources.sample_uv_clamped_with_dev(pm.stream, sw, sh, cb, cx, cy)
    }
}

#[allow(clippy::too_many_arguments)]
fn render_single_direct_rgss(
    ctx: &RenderContext<'_>,
    pm: &CameraPlaneMap,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    stencil: &[[f64; 2]; 9],
    halo_in: Option<&PrevRightHalo>,
    halo_out: &mut PrevRightHalo,
    stripe: &mut StripeOut<'_>,
) {
    let out_y_stride = stripe.y_stride;
    let local_y0 = (y0 - stripe.y0) as usize;
    let x0_u = x0 as usize;
    let (w_u, h_u) = (w as usize, h as usize);
    let sw = pm.stored_w as usize;
    let lb = pm.interior_luma_fp;
    let cb_box = pm.interior_chroma_fp;
    let inv_hm1 = if h_u > 1 { 1.0 / (h_u - 1) as f64 } else { 0.0 };
    let (y_src, y_stride) = ctx.sources.y_slice_and_stride_u8(pm.stream, sw);
    let src_full = ctx.delivery_color.full_range;
    let cx0 = x0_u / 2;
    let cw = w_u / 2;

    let mut xs0 = [0i32; 16];
    let mut ys0 = [0i32; 16];
    let mut xs1 = [0i32; 16];
    let mut ys1 = [0i32; 16];
    let mut cb0 = [0i32; 16];
    let mut cr0 = [0i32; 16];
    let mut cb1 = [0i32; 16];
    let mut cr1 = [0i32; 16];

    let row_taps_interior =
        |min_x: i32, max_x: i32, min_y: i32, max_y: i32, taps: [(i32, i32); 4]| {
            let mut min_ox = i64::MAX;
            let mut max_ox = i64::MIN;
            let mut min_oy = i64::MAX;
            let mut max_oy = i64::MIN;
            for (ox, oy) in taps {
                min_ox = min_ox.min(i64::from(ox));
                max_ox = max_ox.max(i64::from(ox));
                min_oy = min_oy.min(i64::from(oy));
                max_oy = max_oy.max(i64::from(oy));
            }
            i64::from(min_x) + min_ox >= i64::from(lb[0])
                && i64::from(max_x) + max_ox < i64::from(lb[2])
                && i64::from(min_y) + min_oy >= i64::from(lb[1])
                && i64::from(max_y) + max_oy < i64::from(lb[3])
        };

    let row_chroma_taps_interior =
        |min_x: i32, max_x: i32, min_y: i32, max_y: i32, rtaps: &RowRgssTaps| {
            let RowRgssTaps::Uniform(Some(t)) = *rtaps else {
                return false;
            };
            let mut min_ox = i64::MAX;
            let mut max_ox = i64::MIN;
            let mut min_oy = i64::MAX;
            let mut max_oy = i64::MIN;
            for (ox, oy) in t {
                min_ox = min_ox.min(i64::from(ox));
                max_ox = max_ox.max(i64::from(ox));
                min_oy = min_oy.min(i64::from(oy));
                max_oy = max_oy.max(i64::from(oy));
            }
            let min_mx = i64::from(min_x) + min_ox;
            let max_mx = i64::from(max_x) + max_ox;
            let min_my = i64::from(min_y) + min_oy;
            let max_my = i64::from(max_y) + max_oy;
            min_mx >= i64::from(lb[0])
                && max_mx <= i64::from(lb[2])
                && min_my >= i64::from(lb[1])
                && max_my <= i64::from(lb[3])
                && (min_mx >> 1) - 16384 >= i64::from(cb_box[0])
                && (max_mx >> 1) - 16384 < i64::from(cb_box[2])
                && (min_my >> 1) - 16384 >= i64::from(cb_box[1])
                && (max_my >> 1) - 16384 < i64::from(cb_box[3])
        };

    for pair in 0..(h_u / 2) {
        let r0 = pair * 2;
        let r1 = r0 + 1;
        let (p0a, pma, p1a) = eval_row_knots(stencil, r0 as f64 * inv_hm1);
        let (p0b, pmb, p1b) = eval_row_knots(stencil, r1 as f64 * inv_hm1);
        let (min_x0, max_x0, min_y0, max_y0) =
            step_quad_row_q16(p0a, pma, p1a, w_u, &mut xs0, &mut ys0);
        let (min_x1, max_x1, min_y1, max_y1) =
            step_quad_row_q16(p0b, pmb, p1b, w_u, &mut xs1, &mut ys1);

        let rtaps0 = stencil_row_rgss_taps(stencil, w_u, h_u, r0);
        let rtaps1 = stencil_row_rgss_taps(stencil, w_u, h_u, r1);

        let y_row0_off = (local_y0 + r0) * out_y_stride + x0_u;
        let (y0_min, y0_max) = {
            let y_row0 = &mut stripe.y_plane[y_row0_off..y_row0_off + w_u];
            match rtaps0 {
                RowRgssTaps::Uniform(Some(t))
                    if row_taps_interior(min_x0, max_x0, min_y0, max_y0, t) =>
                {
                    sample_y_rgss4_interior_batch_u8(
                        y_src,
                        y_stride,
                        &xs0,
                        &ys0,
                        w_u,
                        t,
                        y_row0,
                        ctx.use_avx2,
                    )
                }
                RowRgssTaps::Uniform(None)
                    if min_x0 >= lb[0] && max_x0 < lb[2] && min_y0 >= lb[1] && max_y0 < lb[3] =>
                {
                    sample_y_interior_batch_u8(
                        y_src,
                        y_stride,
                        &xs0,
                        &ys0,
                        w_u,
                        y_row0,
                        ctx.use_avx2,
                    )
                }
                _ => {
                    let (mut mn, mut mx) = (255i32, 0i32);
                    for i in 0..w_u {
                        let (v, tmin, tmax) = sample_rgss_y_with_minmax(
                            ctx.sources,
                            pm,
                            xs0[i],
                            ys0[i],
                            rtaps0.at(i),
                        );
                        y_row0[i] = v as u8;
                        mn = mn.min(tmin);
                        mx = mx.max(tmax);
                    }
                    (mn, mx)
                }
            }
        };

        let y_row1_off = (local_y0 + r1) * out_y_stride + x0_u;
        let (y1_min, y1_max) = {
            let y_row1 = &mut stripe.y_plane[y_row1_off..y_row1_off + w_u];
            match rtaps1 {
                RowRgssTaps::Uniform(Some(t))
                    if row_taps_interior(min_x1, max_x1, min_y1, max_y1, t) =>
                {
                    sample_y_rgss4_interior_batch_u8(
                        y_src,
                        y_stride,
                        &xs1,
                        &ys1,
                        w_u,
                        t,
                        y_row1,
                        ctx.use_avx2,
                    )
                }
                RowRgssTaps::Uniform(None)
                    if min_x1 >= lb[0] && max_x1 < lb[2] && min_y1 >= lb[1] && max_y1 < lb[3] =>
                {
                    sample_y_interior_batch_u8(
                        y_src,
                        y_stride,
                        &xs1,
                        &ys1,
                        w_u,
                        y_row1,
                        ctx.use_avx2,
                    )
                }
                _ => {
                    let (mut mn, mut mx) = (255i32, 0i32);
                    for i in 0..w_u {
                        let (v, tmin, tmax) = sample_rgss_y_with_minmax(
                            ctx.sources,
                            pm,
                            xs1[i],
                            ys1[i],
                            rtaps1.at(i),
                        );
                        y_row1[i] = v as u8;
                        mn = mn.min(tmin);
                        mx = mx.max(tmax);
                    }
                    (mn, mx)
                }
            }
        };

        let cy = (local_y0 + r0) / 2;
        let chroma_taps_int0 = row_chroma_taps_interior(min_x0, max_x0, min_y0, max_y0, &rtaps0);
        let chroma_taps_int1 = row_chroma_taps_interior(min_x1, max_x1, min_y1, max_y1, &rtaps1);

        let (du0_max, dv0_max) = match rtaps0 {
            RowRgssTaps::Uniform(Some(t)) if chroma_taps_int0 => sample_uv_rgss4_row16_interior_u8(
                ctx.sources,
                pm.stream,
                sw,
                &xs0,
                &ys0,
                w_u,
                t,
                &mut cb0,
                &mut cr0,
                ctx.use_avx2,
            ),
            RowRgssTaps::Uniform(None)
                if ((min_x0 >> 1) - 16384) >= cb_box[0]
                    && ((max_x0 >> 1) - 16384) < cb_box[2]
                    && ((min_y0 >> 1) - 16384) >= cb_box[1]
                    && ((max_y0 >> 1) - 16384) < cb_box[3] =>
            {
                sample_uv_row16_interior_u8(
                    ctx.sources,
                    pm.stream,
                    sw,
                    &xs0,
                    &ys0,
                    0,
                    0,
                    w_u,
                    &mut cb0,
                    &mut cr0,
                    ctx.use_avx2,
                )
            }
            _ => {
                let (mut mdu, mut mdv) = (0i32, 0i32);
                for i in 0..w_u {
                    let (u, v, du, dv) =
                        sample_rgss_uv_with_dev(ctx.sources, pm, xs0[i], ys0[i], rtaps0.at(i));
                    cb0[i] = u;
                    cr0[i] = v;
                    mdu = mdu.max(du);
                    mdv = mdv.max(dv);
                }
                (mdu, mdv)
            }
        };

        let (du1_max, dv1_max) = match rtaps1 {
            RowRgssTaps::Uniform(Some(t)) if chroma_taps_int1 => sample_uv_rgss4_row16_interior_u8(
                ctx.sources,
                pm.stream,
                sw,
                &xs1,
                &ys1,
                w_u,
                t,
                &mut cb1,
                &mut cr1,
                ctx.use_avx2,
            ),
            RowRgssTaps::Uniform(None)
                if ((min_x1 >> 1) - 16384) >= cb_box[0]
                    && ((max_x1 >> 1) - 16384) < cb_box[2]
                    && ((min_y1 >> 1) - 16384) >= cb_box[1]
                    && ((max_y1 >> 1) - 16384) < cb_box[3] =>
            {
                sample_uv_row16_interior_u8(
                    ctx.sources,
                    pm.stream,
                    sw,
                    &xs1,
                    &ys1,
                    0,
                    0,
                    w_u,
                    &mut cb1,
                    &mut cr1,
                    ctx.use_avx2,
                )
            }
            _ => {
                let (mut mdu, mut mdv) = (0i32, 0i32);
                for i in 0..w_u {
                    let (u, v, du, dv) =
                        sample_rgss_uv_with_dev(ctx.sources, pm, xs1[i], ys1[i], rtaps1.at(i));
                    cb1[i] = u;
                    cr1[i] = v;
                    mdu = mdu.max(du);
                    mdv = mdv.max(dv);
                }
                (mdu, mdv)
            }
        };

        let tile_ymin = y0_min.min(y1_min);
        let tile_ymax = y0_max.max(y1_max);
        let tile_max_du = du0_max.max(du1_max);
        let tile_max_dv = dv0_max.max(dv1_max);

        if w_u > 0 && pair < 8 {
            let last = w_u - 1;
            halo_out.pairs[pair] = (
                cb0[last] + cb1[last],
                cr0[last] + cr1[last],
                tile_max_du,
                tile_max_dv,
                tile_ymin,
                tile_ymax,
            );
            halo_out.last_coords[pair] = HaloColCoords {
                x0: xs0[last],
                y0: ys0[last],
                x1: xs1[last],
                y1: ys1[last],
            };
            halo_out.last_rgss_taps[pair] = (rtaps0.at(last), rtaps1.at(last));
        }

        if cw == 0 {
            continue;
        }

        // Reuse the previous adjacent same-camera RGSS tile's rightmost column when available;
        // otherwise sample the 1-pixel left halo (`col = -1`) once per row pair.
        let (left_cb, left_cr, left_du, left_dv, left_ymin, left_ymax) = if let Some(h_in) = halo_in
        {
            h_in.pairs[pair]
        } else if x0_u > 0 && w_u >= 2 {
            let lx0 = (i64::from(xs0[0]) * 2 - i64::from(xs0[1])) as i32;
            let ly0 = (i64::from(ys0[0]) * 2 - i64::from(ys0[1])) as i32;
            let lx1 = (i64::from(xs1[0]) * 2 - i64::from(xs1[1])) as i32;
            let ly1 = (i64::from(ys1[0]) * 2 - i64::from(ys1[1])) as i32;
            let (_, mn0, mx0) = sample_rgss_y_with_minmax(ctx.sources, pm, lx0, ly0, rtaps0.at(0));
            let (_, mn1, mx1) = sample_rgss_y_with_minmax(ctx.sources, pm, lx1, ly1, rtaps1.at(0));
            let (u0, v0, du_a, dv_a) =
                sample_rgss_uv_with_dev(ctx.sources, pm, lx0, ly0, rtaps0.at(0));
            let (u1, v1, du_b, dv_b) =
                sample_rgss_uv_with_dev(ctx.sources, pm, lx1, ly1, rtaps1.at(0));
            (
                u0 + u1,
                v0 + v1,
                du_a.max(du_b),
                dv_a.max(dv_b),
                mn0.min(mn1),
                mx0.max(mx1),
            )
        } else {
            (
                cb0[0] + cb1[0],
                cr0[0] + cr1[0],
                tile_max_du,
                tile_max_dv,
                tile_ymin,
                tile_ymax,
            )
        };

        let row_ymin = tile_ymin.min(left_ymin);
        let row_ymax = tile_ymax.max(left_ymax);
        let row_max_du = tile_max_du.max(left_du);
        let row_max_dv = tile_max_dv.max(left_dv);

        if quad_in_gamut_exc_u8(
            row_ymin, row_ymax, row_ymin, row_ymax, row_max_du, row_max_dv, src_full,
        ) {
            let mut u_row = [0u8; 8];
            let mut v_row = [0u8; 8];
            let mut prev_cb = left_cb;
            let mut prev_cr = left_cr;
            for c in 0..cw {
                let col = c * 2;
                let c_cb = cb0[col] + cb1[col];
                let c_cr = cr0[col] + cr1[col];
                let r_cb = cb0[col + 1] + cb1[col + 1];
                let r_cr = cr0[col + 1] + cr1[col + 1];
                u_row[c] = ((prev_cb + 2 * c_cb + r_cb + 4) >> 3) as u8;
                v_row[c] = ((prev_cr + 2 * c_cr + r_cr + 4) >> 3) as u8;
                prev_cb = r_cb;
                prev_cr = r_cr;
            }
            stripe.chroma.write_uv_row(cy, cx0, cw, &u_row, &v_row);
            continue;
        }

        // Cold fallback: clamp through RGB [0, 1]^3 with exact 4-tap RGSS + 6-tap cosited chroma.
        let ([kr, kg, kb], [cb_r, cb_g, cb_b], [cr_r, cr_g, cr_b]) =
            crate::render::color::yuv_encode_coefficients(ctx.delivery_color);
        let (y_off, y_sc, c_sc) = crate::render::color::yuv_encode_range(ctx.delivery_color);
        let enc_y = |rgb: [f32; 3]| {
            (y_off + y_sc * (kr * rgb[0] + kg * rgb[1] + kb * rgb[2]) + 0.5).clamp(0.0, 255.0) as u8
        };
        for c in 0..cw {
            let col = c * 2;
            let (lp_x0, lp_y0, lp_x1, lp_y1, lt0, lt1) = if col > 0 {
                (
                    xs0[col - 1],
                    ys0[col - 1],
                    xs1[col - 1],
                    ys1[col - 1],
                    rtaps0.at(col - 1),
                    rtaps1.at(col - 1),
                )
            } else if let Some(h_in) = halo_in {
                let hc = h_in.last_coords[pair];
                let (t0, t1) = h_in.last_rgss_taps[pair];
                (hc.x0, hc.y0, hc.x1, hc.y1, t0, t1)
            } else if x0_u > 0 && w_u >= 2 {
                (
                    (i64::from(xs0[0]) * 2 - i64::from(xs0[1])) as i32,
                    (i64::from(ys0[0]) * 2 - i64::from(ys0[1])) as i32,
                    (i64::from(xs1[0]) * 2 - i64::from(xs1[1])) as i32,
                    (i64::from(ys1[0]) * 2 - i64::from(ys1[1])) as i32,
                    rtaps0.at(0),
                    rtaps1.at(0),
                )
            } else {
                (xs0[0], ys0[0], xs1[0], ys1[0], rtaps0.at(0), rtaps1.at(0))
            };
            let t0 = sample_rgss_rgb(ctx, pm, lp_x0, lp_y0, lt0);
            let t1 = sample_rgss_rgb(ctx, pm, xs0[col], ys0[col], rtaps0.at(col));
            let t2 = sample_rgss_rgb(ctx, pm, xs0[col + 1], ys0[col + 1], rtaps0.at(col + 1));
            let b0 = sample_rgss_rgb(ctx, pm, lp_x1, lp_y1, lt1);
            let b1 = sample_rgss_rgb(ctx, pm, xs1[col], ys1[col], rtaps1.at(col));
            let b2 = sample_rgss_rgb(ctx, pm, xs1[col + 1], ys1[col + 1], rtaps1.at(col + 1));
            stripe.y_plane[y_row0_off + col] = enc_y(t1);
            stripe.y_plane[y_row0_off + col + 1] = enc_y(t2);
            stripe.y_plane[y_row1_off + col] = enc_y(b1);
            stripe.y_plane[y_row1_off + col + 1] = enc_y(b2);
            let avg = [
                ((t0[0] + 2.0 * t1[0] + t2[0]) + (b0[0] + 2.0 * b1[0] + b2[0])) * 0.125,
                ((t0[1] + 2.0 * t1[1] + t2[1]) + (b0[1] + 2.0 * b1[1] + b2[1])) * 0.125,
                ((t0[2] + 2.0 * t1[2] + t2[2]) + (b0[2] + 2.0 * b1[2] + b2[2])) * 0.125,
            ];
            let cu = (128.5 + c_sc * (cb_r * avg[0] + cb_g * avg[1] + cb_b * avg[2]))
                .clamp(0.0, 255.0) as u8;
            let cv = (128.5 + c_sc * (cr_r * avg[0] + cr_g * avg[1] + cr_b * avg[2]))
                .clamp(0.0, 255.0) as u8;
            stripe.chroma.write_uv(cy, cx0 + c, cu, cv);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_seam2_direct(
    ctx: &RenderContext<'_>,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    cam0: usize,
    cam1: usize,
    rgss: bool,
    s0: &[[f64; 2]; 9],
    s1: &[[f64; 2]; 9],
    sdelta: &[f64; 9],
    seam_halo_in: Option<&PrevSeamRightHalo>,
    seam_halo_out: &mut PrevSeamRightHalo,
    stripe: &mut StripeOut<'_>,
) {
    let GeometryKind::Rig(rig) = &ctx.geom.kind else {
        unreachable!("Seam2 only emitted for CameraRig");
    };
    let out_y_stride = stripe.y_stride;
    let local_y0 = (y0 - stripe.y0) as usize;
    let x0_u = x0 as usize;
    let (w_u, h_u) = (w as usize, h as usize);
    let inv_wm1 = 1.0 / (w_u.max(1) as f64);
    let inv_hm1 = if h_u > 1 { 1.0 / (h_u - 1) as f64 } else { 0.0 };
    let pm0 = &ctx.geom.plane_maps[cam0];
    let pm1 = &ctx.geom.plane_maps[cam1];

    let mut x0a = [0i32; 16];
    let mut y0a = [0i32; 16];
    let mut x0b = [0i32; 16];
    let mut y0b = [0i32; 16];
    let mut x1a = [0i32; 16];
    let mut y1a = [0i32; 16];
    let mut x1b = [0i32; 16];
    let mut y1b = [0i32; 16];

    for pair in 0..(h_u / 2) {
        let r0 = pair * 2;
        let r1 = r0 + 1;
        let ty0 = r0 as f64 * inv_hm1;
        let ty1 = r1 as f64 * inv_hm1;

        let (a0, am, a1) = eval_row_knots(s0, ty0);
        let (b0, bm, b1) = eval_row_knots(s0, ty1);
        step_quad_row_q16(a0, am, a1, w_u, &mut x0a, &mut y0a);
        step_quad_row_q16(b0, bm, b1, w_u, &mut x0b, &mut y0b);

        let (c0, cm, c1) = eval_row_knots(s1, ty0);
        let (d0, dm, d1) = eval_row_knots(s1, ty1);
        step_quad_row_q16(c0, cm, c1, w_u, &mut x1a, &mut y1a);
        step_quad_row_q16(d0, dm, d1, w_u, &mut x1b, &mut y1b);

        let d0_row0 = eval_quad_1d(sdelta[0], sdelta[3], sdelta[6], ty0);
        let dm_row0 = eval_quad_1d(sdelta[1], sdelta[4], sdelta[7], ty0);
        let d1_row0 = eval_quad_1d(sdelta[2], sdelta[5], sdelta[8], ty0);

        let d0_row1 = eval_quad_1d(sdelta[0], sdelta[3], sdelta[6], ty1);
        let dm_row1 = eval_quad_1d(sdelta[1], sdelta[4], sdelta[7], ty1);
        let d1_row1 = eval_quad_1d(sdelta[2], sdelta[5], sdelta[8], ty1);

        let (rt0a, rt0b, rt1a, rt1b) = if rgss {
            (
                stencil_row_rgss_taps(s0, w_u, h_u, r0),
                stencil_row_rgss_taps(s0, w_u, h_u, r1),
                stencil_row_rgss_taps(s1, w_u, h_u, r0),
                stencil_row_rgss_taps(s1, w_u, h_u, r1),
            )
        } else {
            (
                RowRgssTaps::Uniform(None),
                RowRgssTaps::Uniform(None),
                RowRgssTaps::Uniform(None),
                RowRgssTaps::Uniform(None),
            )
        };

        let mut l0_min_r0 = [255i32; 16];
        let mut l0_max_r0 = [0i32; 16];
        let mut l1_min_r0 = [255i32; 16];
        let mut l1_max_r0 = [0i32; 16];
        let mut w1_r0 = [0i32; 16];
        let y_row0 = &mut stripe.y_plane
            [(local_y0 + r0) * out_y_stride + x0_u..(local_y0 + r0) * out_y_stride + x0_u + w_u];
        for i in 0..w_u {
            let delta = eval_quad_1d(d0_row0, dm_row0, d1_row0, i as f64 * inv_wm1);
            let w1 = (rig.smoothstep_weight1(delta) * 256.0 + 0.5) as i32;
            w1_r0[i] = w1;
            let y_val = if w1 <= 0 {
                let (l0, mn0, mx0) =
                    sample_rgss_y_with_minmax(ctx.sources, pm0, x0a[i], y0a[i], rt0a.at(i));
                l0_min_r0[i] = mn0;
                l0_max_r0[i] = mx0;
                l0
            } else if w1 >= 256 {
                let (l1, mn1, mx1) =
                    sample_rgss_y_with_minmax(ctx.sources, pm1, x1a[i], y1a[i], rt1a.at(i));
                l1_min_r0[i] = mn1;
                l1_max_r0[i] = mx1;
                l1
            } else {
                let (l0, mn0, mx0) =
                    sample_rgss_y_with_minmax(ctx.sources, pm0, x0a[i], y0a[i], rt0a.at(i));
                let (l1, mn1, mx1) =
                    sample_rgss_y_with_minmax(ctx.sources, pm1, x1a[i], y1a[i], rt1a.at(i));
                l0_min_r0[i] = mn0;
                l0_max_r0[i] = mx0;
                l1_min_r0[i] = mn1;
                l1_max_r0[i] = mx1;
                (l0 * (256 - w1) + l1 * w1 + 128) >> 8
            };
            y_row0[i] = y_val as u8;
        }

        let mut l0_min_r1 = [255i32; 16];
        let mut l0_max_r1 = [0i32; 16];
        let mut l1_min_r1 = [255i32; 16];
        let mut l1_max_r1 = [0i32; 16];
        let mut w1_r1 = [0i32; 16];
        let y_row1 = &mut stripe.y_plane
            [(local_y0 + r1) * out_y_stride + x0_u..(local_y0 + r1) * out_y_stride + x0_u + w_u];
        for i in 0..w_u {
            let delta = eval_quad_1d(d0_row1, dm_row1, d1_row1, i as f64 * inv_wm1);
            let w1 = (rig.smoothstep_weight1(delta) * 256.0 + 0.5) as i32;
            w1_r1[i] = w1;
            let y_val = if w1 <= 0 {
                let (l0, mn0, mx0) =
                    sample_rgss_y_with_minmax(ctx.sources, pm0, x0b[i], y0b[i], rt0b.at(i));
                l0_min_r1[i] = mn0;
                l0_max_r1[i] = mx0;
                l0
            } else if w1 >= 256 {
                let (l1, mn1, mx1) =
                    sample_rgss_y_with_minmax(ctx.sources, pm1, x1b[i], y1b[i], rt1b.at(i));
                l1_min_r1[i] = mn1;
                l1_max_r1[i] = mx1;
                l1
            } else {
                let (l0, mn0, mx0) =
                    sample_rgss_y_with_minmax(ctx.sources, pm0, x0b[i], y0b[i], rt0b.at(i));
                let (l1, mn1, mx1) =
                    sample_rgss_y_with_minmax(ctx.sources, pm1, x1b[i], y1b[i], rt1b.at(i));
                l0_min_r1[i] = mn0;
                l0_max_r1[i] = mx0;
                l1_min_r1[i] = mn1;
                l1_max_r1[i] = mx1;
                (l0 * (256 - w1) + l1 * w1 + 128) >> 8
            };
            y_row1[i] = y_val as u8;
        }

        let cy = (local_y0 + r0) / 2;
        let cx0 = x0_u / 2;
        let src_full = ctx.delivery_color.full_range;
        let y_row0_off = (local_y0 + r0) * out_y_stride + x0_u;
        let y_row1_off = (local_y0 + r1) * out_y_stride + x0_u;

        // Compute blended chroma and per-camera chroma excursions for EVERY column `0..w_u`
        // (both even and odd) across both rows `r0` and `r1` so direct seam output applies the
        // exact 6-tap `[1, 2, 1]/4 x [1, 1]/2` cosited-left filter.
        let sample_seam_px_uv = |x0_a: i32,
                                 y0_a: i32,
                                 t0_a: Option<RgssTaps>,
                                 x0_b: i32,
                                 y0_b: i32,
                                 t0_b: Option<RgssTaps>,
                                 x1_a: i32,
                                 y1_a: i32,
                                 t1_a: Option<RgssTaps>,
                                 x1_b: i32,
                                 y1_b: i32,
                                 t1_b: Option<RgssTaps>,
                                 w_a: i32,
                                 w_b: i32|
         -> (i32, i32, i32, i32, i32, i32) {
            let (u0a, v0a, du0a, dv0a) = if w_a < 256 {
                sample_rgss_uv_with_dev(ctx.sources, pm0, x0_a, y0_a, t0_a)
            } else {
                (128, 128, 0, 0)
            };
            let (u1a, v1a, du1a, dv1a) = if w_a > 0 {
                sample_rgss_uv_with_dev(ctx.sources, pm1, x1_a, y1_a, t1_a)
            } else {
                (128, 128, 0, 0)
            };
            let (ua, va) = if w_a <= 0 {
                (u0a, v0a)
            } else if w_a >= 256 {
                (u1a, v1a)
            } else {
                (
                    (u0a * (256 - w_a) + u1a * w_a + 128) >> 8,
                    (v0a * (256 - w_a) + v1a * w_a + 128) >> 8,
                )
            };

            let (u0b, v0b, du0b, dv0b) = if w_b < 256 {
                sample_rgss_uv_with_dev(ctx.sources, pm0, x0_b, y0_b, t0_b)
            } else {
                (128, 128, 0, 0)
            };
            let (u1b, v1b, du1b, dv1b) = if w_b > 0 {
                sample_rgss_uv_with_dev(ctx.sources, pm1, x1_b, y1_b, t1_b)
            } else {
                (128, 128, 0, 0)
            };
            let (ub, vb) = if w_b <= 0 {
                (u0b, v0b)
            } else if w_b >= 256 {
                (u1b, v1b)
            } else {
                (
                    (u0b * (256 - w_b) + u1b * w_b + 128) >> 8,
                    (v0b * (256 - w_b) + v1b * w_b + 128) >> 8,
                )
            };
            (
                ua + ub,
                va + vb,
                du0a.max(du0b),
                dv0a.max(dv0b),
                du1a.max(du1b),
                dv1a.max(dv1b),
            )
        };

        let mut cb_px = [0i32; 16];
        let mut cr_px = [0i32; 16];
        let mut du0_px = [0i32; 16];
        let mut dv0_px = [0i32; 16];
        let mut du1_px = [0i32; 16];
        let mut dv1_px = [0i32; 16];
        for i in 0..w_u {
            let (cb, cr, du0, dv0, du1, dv1) = sample_seam_px_uv(
                x0a[i],
                y0a[i],
                rt0a.at(i),
                x0b[i],
                y0b[i],
                rt0b.at(i),
                x1a[i],
                y1a[i],
                rt1a.at(i),
                x1b[i],
                y1b[i],
                rt1b.at(i),
                w1_r0[i],
                w1_r1[i],
            );
            cb_px[i] = cb;
            cr_px[i] = cr;
            du0_px[i] = du0;
            dv0_px[i] = dv0;
            du1_px[i] = du1;
            dv1_px[i] = dv1;
        }

        // Save rightmost column's raw unclamped chroma, luma bounds, coordinates, weights, and
        // RGSS taps BEFORE any out-of-gamut fallback so the next adjacent seam tile reuses exact
        // boundary geometry (even across curved or mixed-RGSS seam boundaries).
        if w_u > 0 && pair < 8 {
            let last = w_u - 1;
            seam_halo_out.pairs[pair] = SeamHaloCol {
                x0a: x0a[last],
                y0a: y0a[last],
                x0b: x0b[last],
                y0b: y0b[last],
                x1a: x1a[last],
                y1a: y1a[last],
                x1b: x1b[last],
                y1b: y1b[last],
                t0a: rt0a.at(last),
                t0b: rt0b.at(last),
                t1a: rt1a.at(last),
                t1b: rt1b.at(last),
                w0: w1_r0[last],
                w1: w1_r1[last],
                cb: cb_px[last],
                cr: cr_px[last],
                du0: du0_px[last],
                dv0: dv0_px[last],
                du1: du1_px[last],
                dv1: dv1_px[last],
                l0_min: l0_min_r0[last].min(l0_min_r1[last]),
                l0_max: l0_max_r0[last].max(l0_max_r1[last]),
                l1_min: l1_min_r0[last].min(l1_min_r1[last]),
                l1_max: l1_max_r0[last].max(l1_max_r1[last]),
            };
        }

        // Reuse the preceding adjacent seam tile's actual rightmost column when available;
        // otherwise extrapolate (column 0 will be replaced by `fixup_tile_left_chroma_col`
        // whenever `x0_u > 0 && seam_halo_in.is_none()`).
        let halo = if let Some(prev_s) = seam_halo_in {
            prev_s.pairs[pair]
        } else if x0_u > 0 && w_u >= 2 {
            let lx0a = (i64::from(x0a[0]) * 2 - i64::from(x0a[1])) as i32;
            let ly0a = (i64::from(y0a[0]) * 2 - i64::from(y0a[1])) as i32;
            let lx0b = (i64::from(x0b[0]) * 2 - i64::from(x0b[1])) as i32;
            let ly0b = (i64::from(y0b[0]) * 2 - i64::from(y0b[1])) as i32;
            let lx1a = (i64::from(x1a[0]) * 2 - i64::from(x1a[1])) as i32;
            let ly1a = (i64::from(y1a[0]) * 2 - i64::from(y1a[1])) as i32;
            let lx1b = (i64::from(x1b[0]) * 2 - i64::from(x1b[1])) as i32;
            let ly1b = (i64::from(y1b[0]) * 2 - i64::from(y1b[1])) as i32;
            let lw0 = (rig.smoothstep_weight1(eval_quad_1d(d0_row0, dm_row0, d1_row0, -inv_wm1))
                * 256.0
                + 0.5) as i32;
            let lw1 = (rig.smoothstep_weight1(eval_quad_1d(d0_row1, dm_row1, d1_row1, -inv_wm1))
                * 256.0
                + 0.5) as i32;
            let (cb, cr, du0, dv0, du1, dv1) = sample_seam_px_uv(
                lx0a,
                ly0a,
                rt0a.at(0),
                lx0b,
                ly0b,
                rt0b.at(0),
                lx1a,
                ly1a,
                rt1a.at(0),
                lx1b,
                ly1b,
                rt1b.at(0),
                lw0,
                lw1,
            );
            let mut l0_min = 255i32;
            let mut l0_max = 0i32;
            let mut l1_min = 255i32;
            let mut l1_max = 0i32;
            if lw0 < 256 {
                let (_, mn, mx) =
                    sample_rgss_y_with_minmax(ctx.sources, pm0, lx0a, ly0a, rt0a.at(0));
                l0_min = l0_min.min(mn);
                l0_max = l0_max.max(mx);
            }
            if lw1 < 256 {
                let (_, mn, mx) =
                    sample_rgss_y_with_minmax(ctx.sources, pm0, lx0b, ly0b, rt0b.at(0));
                l0_min = l0_min.min(mn);
                l0_max = l0_max.max(mx);
            }
            if lw0 > 0 {
                let (_, mn, mx) =
                    sample_rgss_y_with_minmax(ctx.sources, pm1, lx1a, ly1a, rt1a.at(0));
                l1_min = l1_min.min(mn);
                l1_max = l1_max.max(mx);
            }
            if lw1 > 0 {
                let (_, mn, mx) =
                    sample_rgss_y_with_minmax(ctx.sources, pm1, lx1b, ly1b, rt1b.at(0));
                l1_min = l1_min.min(mn);
                l1_max = l1_max.max(mx);
            }
            SeamHaloCol {
                x0a: lx0a,
                y0a: ly0a,
                x0b: lx0b,
                y0b: ly0b,
                x1a: lx1a,
                y1a: ly1a,
                x1b: lx1b,
                y1b: ly1b,
                t0a: rt0a.at(0),
                t0b: rt0b.at(0),
                t1a: rt1a.at(0),
                t1b: rt1b.at(0),
                w0: lw0,
                w1: lw1,
                cb,
                cr,
                du0,
                dv0,
                du1,
                dv1,
                l0_min,
                l0_max,
                l1_min,
                l1_max,
            }
        } else {
            SeamHaloCol {
                x0a: x0a[0],
                y0a: y0a[0],
                x0b: x0b[0],
                y0b: y0b[0],
                x1a: x1a[0],
                y1a: y1a[0],
                x1b: x1b[0],
                y1b: y1b[0],
                t0a: rt0a.at(0),
                t0b: rt0b.at(0),
                t1a: rt1a.at(0),
                t1b: rt1b.at(0),
                w0: w1_r0[0],
                w1: w1_r1[0],
                cb: cb_px[0],
                cr: cr_px[0],
                du0: du0_px[0],
                dv0: dv0_px[0],
                du1: du1_px[0],
                dv1: dv1_px[0],
                l0_min: l0_min_r0[0].min(l0_min_r1[0]),
                l0_max: l0_max_r0[0].max(l0_max_r1[0]),
                l1_min: l1_min_r0[0].min(l1_min_r1[0]),
                l1_max: l1_max_r0[0].max(l1_max_r1[0]),
            }
        };

        for c in 0..(w_u / 2) {
            let col = c * 2;
            let (
                l_cb,
                l_cr,
                l_du0,
                l_dv0,
                l_du1,
                l_dv1,
                l_c0_min,
                l_c0_max,
                l_c1_min,
                l_c1_max,
                lw0,
                lw1,
            ) = if col > 0 {
                (
                    cb_px[col - 1],
                    cr_px[col - 1],
                    du0_px[col - 1],
                    dv0_px[col - 1],
                    du1_px[col - 1],
                    dv1_px[col - 1],
                    l0_min_r0[col - 1].min(l0_min_r1[col - 1]),
                    l0_max_r0[col - 1].max(l0_max_r1[col - 1]),
                    l1_min_r0[col - 1].min(l1_min_r1[col - 1]),
                    l1_max_r0[col - 1].max(l1_max_r1[col - 1]),
                    w1_r0[col - 1],
                    w1_r1[col - 1],
                )
            } else {
                (
                    halo.cb,
                    halo.cr,
                    halo.du0,
                    halo.dv0,
                    halo.du1,
                    halo.dv1,
                    halo.l0_min,
                    halo.l0_max,
                    halo.l1_min,
                    halo.l1_max,
                    halo.w0,
                    halo.w1,
                )
            };
            let cam0_used = lw0 < 256
                || lw1 < 256
                || w1_r0[col] < 256
                || w1_r0[col + 1] < 256
                || w1_r1[col] < 256
                || w1_r1[col + 1] < 256;
            let cam1_used = lw0 > 0
                || lw1 > 0
                || w1_r0[col] > 0
                || w1_r0[col + 1] > 0
                || w1_r1[col] > 0
                || w1_r1[col + 1] > 0;

            let du0 = l_du0.max(du0_px[col]).max(du0_px[col + 1]);
            let dv0 = l_dv0.max(dv0_px[col]).max(dv0_px[col + 1]);
            let du1 = l_du1.max(du1_px[col]).max(du1_px[col + 1]);
            let dv1 = l_dv1.max(dv1_px[col]).max(dv1_px[col + 1]);

            // Verify EACH active camera independently using per-tap `[min, max]` luma and
            // per-row chroma excursions across all 6 cosited-filter pixels before blending.
            let c0_min = l_c0_min
                .min(l0_min_r0[col])
                .min(l0_min_r0[col + 1])
                .min(l0_min_r1[col])
                .min(l0_min_r1[col + 1]);
            let c0_max = l_c0_max
                .max(l0_max_r0[col])
                .max(l0_max_r0[col + 1])
                .max(l0_max_r1[col])
                .max(l0_max_r1[col + 1]);
            let c1_min = l_c1_min
                .min(l1_min_r0[col])
                .min(l1_min_r0[col + 1])
                .min(l1_min_r1[col])
                .min(l1_min_r1[col + 1]);
            let c1_max = l_c1_max
                .max(l1_max_r0[col])
                .max(l1_max_r0[col + 1])
                .max(l1_max_r1[col])
                .max(l1_max_r1[col + 1]);
            let cam0_ok = !cam0_used
                || (c0_min <= c0_max
                    && quad_in_gamut_exc_u8(c0_min, c0_max, c0_min, c0_max, du0, dv0, src_full));
            let cam1_ok = !cam1_used
                || (c1_min <= c1_max
                    && quad_in_gamut_exc_u8(c1_min, c1_max, c1_min, c1_max, du1, dv1, src_full));

            if !cam0_ok || !cam1_ok {
                let blend_px = |x0_p: i32,
                                y0_p: i32,
                                t0: Option<RgssTaps>,
                                x1_p: i32,
                                y1_p: i32,
                                t1: Option<RgssTaps>,
                                w_px: f32| {
                    if w_px <= 0.0 {
                        sample_rgss_rgb(ctx, pm0, x0_p, y0_p, t0)
                    } else if w_px >= 1.0 {
                        sample_rgss_rgb(ctx, pm1, x1_p, y1_p, t1)
                    } else {
                        let c0 = sample_rgss_rgb(ctx, pm0, x0_p, y0_p, t0);
                        let c1 = sample_rgss_rgb(ctx, pm1, x1_p, y1_p, t1);
                        let w0 = 1.0 - w_px;
                        [
                            c0[0] * w0 + c1[0] * w_px,
                            c0[1] * w0 + c1[1] * w_px,
                            c0[2] * w0 + c1[2] * w_px,
                        ]
                    }
                };
                let (
                    lp_x0a,
                    lp_y0a,
                    lp_x0b,
                    lp_y0b,
                    lp_x1a,
                    lp_y1a,
                    lp_x1b,
                    lp_y1b,
                    lt0a,
                    lt0b,
                    lt1a,
                    lt1b,
                ) = if col > 0 {
                    let l = col - 1;
                    (
                        x0a[l],
                        y0a[l],
                        x0b[l],
                        y0b[l],
                        x1a[l],
                        y1a[l],
                        x1b[l],
                        y1b[l],
                        rt0a.at(l),
                        rt0b.at(l),
                        rt1a.at(l),
                        rt1b.at(l),
                    )
                } else {
                    (
                        halo.x0a, halo.y0a, halo.x0b, halo.y0b, halo.x1a, halo.y1a, halo.x1b,
                        halo.y1b, halo.t0a, halo.t0b, halo.t1a, halo.t1b,
                    )
                };
                let t0 = blend_px(
                    lp_x0a,
                    lp_y0a,
                    lt0a,
                    lp_x1a,
                    lp_y1a,
                    lt1a,
                    lw0 as f32 / 256.0,
                );
                let t1 = blend_px(
                    x0a[col],
                    y0a[col],
                    rt0a.at(col),
                    x1a[col],
                    y1a[col],
                    rt1a.at(col),
                    w1_r0[col] as f32 / 256.0,
                );
                let t2 = blend_px(
                    x0a[col + 1],
                    y0a[col + 1],
                    rt0a.at(col + 1),
                    x1a[col + 1],
                    y1a[col + 1],
                    rt1a.at(col + 1),
                    w1_r0[col + 1] as f32 / 256.0,
                );
                let b0 = blend_px(
                    lp_x0b,
                    lp_y0b,
                    lt0b,
                    lp_x1b,
                    lp_y1b,
                    lt1b,
                    lw1 as f32 / 256.0,
                );
                let b1 = blend_px(
                    x0b[col],
                    y0b[col],
                    rt0b.at(col),
                    x1b[col],
                    y1b[col],
                    rt1b.at(col),
                    w1_r1[col] as f32 / 256.0,
                );
                let b2 = blend_px(
                    x0b[col + 1],
                    y0b[col + 1],
                    rt0b.at(col + 1),
                    x1b[col + 1],
                    y1b[col + 1],
                    rt1b.at(col + 1),
                    w1_r1[col + 1] as f32 / 256.0,
                );
                let ([kr, kg, kb], [cb_r, cb_g, cb_b], [cr_r, cr_g, cr_b]) =
                    crate::render::color::yuv_encode_coefficients(ctx.delivery_color);
                let (y_off, y_sc, c_sc) =
                    crate::render::color::yuv_encode_range(ctx.delivery_color);
                let enc_y = |rgb: [f32; 3]| {
                    (y_off + y_sc * (kr * rgb[0] + kg * rgb[1] + kb * rgb[2]) + 0.5)
                        .clamp(0.0, 255.0) as u8
                };
                stripe.y_plane[y_row0_off + col] = enc_y(t1);
                stripe.y_plane[y_row0_off + col + 1] = enc_y(t2);
                stripe.y_plane[y_row1_off + col] = enc_y(b1);
                stripe.y_plane[y_row1_off + col + 1] = enc_y(b2);
                let avg = [
                    ((t0[0] + 2.0 * t1[0] + t2[0]) + (b0[0] + 2.0 * b1[0] + b2[0])) * 0.125,
                    ((t0[1] + 2.0 * t1[1] + t2[1]) + (b0[1] + 2.0 * b1[1] + b2[1])) * 0.125,
                    ((t0[2] + 2.0 * t1[2] + t2[2]) + (b0[2] + 2.0 * b1[2] + b2[2])) * 0.125,
                ];
                let cu = (128.5 + c_sc * (cb_r * avg[0] + cb_g * avg[1] + cb_b * avg[2]))
                    .clamp(0.0, 255.0) as u8;
                let cv = (128.5 + c_sc * (cr_r * avg[0] + cr_g * avg[1] + cr_b * avg[2]))
                    .clamp(0.0, 255.0) as u8;
                stripe.chroma.write_uv(cy, cx0 + c, cu, cv);
                continue;
            }

            let out_cb = ((l_cb + 2 * cb_px[col] + cb_px[col + 1] + 4) >> 3) as u8;
            let out_cr = ((l_cr + 2 * cr_px[col] + cr_px[col + 1] + 4) >> 3) as u8;
            stripe.chroma.write_uv(cy, cx0 + c, out_cb, out_cr);
        }
    }
}

fn render_exact_direct(
    ctx: &RenderContext<'_>,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    stripe: &mut StripeOut<'_>,
) {
    let out_y_stride = stripe.y_stride;
    let local_y0 = (y0 - stripe.y0) as usize;
    let (dx_ndc, dy_ndc) = (
        0.5 / f64::from(ctx.geom.viewport.width),
        -0.5 / f64::from(ctx.geom.viewport.height),
    );
    let ([kr, kg, kb], [cb_r, cb_g, cb_b], [cr_r, cr_g, cr_b]) =
        crate::render::color::yuv_encode_coefficients(ctx.delivery_color);
    let (y_off, y_sc, c_sc) = crate::render::color::yuv_encode_range(ctx.delivery_color);
    let w_u = w as usize;
    let h_u = h as usize;
    // Evaluate exact RGB for rows `0..h_u` with 1-pixel left halo so cosited-left `[1,2,1]/4`
    // matches full-frame RGB->NV12 conversion across tile boundaries.
    let mut row0_rgb = [[0.0f32; 3]; 17];
    let mut row1_rgb = [[0.0f32; 3]; 17];

    for pair in 0..(h_u / 2) {
        let r0 = pair * 2;
        let r1 = r0 + 1;
        let py0 = y0 + r0 as u32;
        let py1 = y0 + r1 as u32;
        let x_left = x0.saturating_sub(1);
        row0_rgb[0] = eval_exact_pixel_rgb(ctx, x_left, py0, dx_ndc, dy_ndc);
        row1_rgb[0] = eval_exact_pixel_rgb(ctx, x_left, py1, dx_ndc, dy_ndc);
        let y_row0_off = (local_y0 + r0) * out_y_stride + (x0 as usize);
        let y_row1_off = (local_y0 + r1) * out_y_stride + (x0 as usize);
        for i in 0..w_u {
            let px = x0 + i as u32;
            let c0 = eval_exact_pixel_rgb(ctx, px, py0, dx_ndc, dy_ndc);
            let c1 = eval_exact_pixel_rgb(ctx, px, py1, dx_ndc, dy_ndc);
            row0_rgb[i + 1] = c0;
            row1_rgb[i + 1] = c1;
            stripe.y_plane[y_row0_off + i] =
                (y_off + y_sc * (kr * c0[0] + kg * c0[1] + kb * c0[2]) + 0.5).clamp(0.0, 255.0)
                    as u8;
            stripe.y_plane[y_row1_off + i] =
                (y_off + y_sc * (kr * c1[0] + kg * c1[1] + kb * c1[2]) + 0.5).clamp(0.0, 255.0)
                    as u8;
        }
        let cy = (local_y0 + r0) / 2;
        let cx0 = (x0 as usize) / 2;
        for c in 0..(w_u / 2) {
            let ic = c * 2 + 1; // index in `row*_rgb` (shifted by +1 for left halo)
            let ip = ic - 1;
            let in_ = (ic + 1).min(w_u);
            let mut avg = [0.0f32; 3];
            for k in 0..3 {
                avg[k] = ((row0_rgb[ip][k] + 2.0 * row0_rgb[ic][k] + row0_rgb[in_][k])
                    + (row1_rgb[ip][k] + 2.0 * row1_rgb[ic][k] + row1_rgb[in_][k]))
                    * 0.125;
            }
            let u = (128.5 + c_sc * (cb_r * avg[0] + cb_g * avg[1] + cb_b * avg[2]))
                .clamp(0.0, 255.0) as u8;
            let v = (128.5 + c_sc * (cr_r * avg[0] + cr_g * avg[1] + cr_b * avg[2]))
                .clamp(0.0, 255.0) as u8;
            stripe.chroma.write_uv(cy, cx0 + c, u, v);
        }
    }
}

#[inline]
fn finite_diff_uv(
    ndc: [f64; 2],
    step: [f64; 2],
    project: impl Fn([f64; 2]) -> Option<[f64; 2]>,
    center: [f64; 2],
) -> [f64; 2] {
    if let Some(p) = project([ndc[0] + step[0], ndc[1] + step[1]]) {
        [(p[0] - center[0]) * 4.0, (p[1] - center[1]) * 4.0]
    } else if let Some(m) = project([ndc[0] - step[0], ndc[1] - step[1]]) {
        [(center[0] - m[0]) * 4.0, (center[1] - m[1]) * 4.0]
    } else {
        [0.0, 0.0]
    }
}

// ============================================================================
// Fused stripe-local RGB tile rendering (color-grade, HDR tone-map, color-match)
// ============================================================================

#[inline]
fn finish_cam_rgb(ctx: &RenderContext<'_>, camera: usize, mut rgb: [f32; 3]) -> [f32; 3] {
    if let Some(matches) = ctx.color_matches {
        rgb = matches[camera].apply(rgb);
    }
    ctx.output_color.apply(rgb)
}

#[inline]
fn write_rgb_u8(dst: &mut [u8], off: usize, rgb: [f32; 3]) {
    dst[off] = (rgb[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    dst[off + 1] = (rgb[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    dst[off + 2] = (rgb[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
}

#[inline]
fn sample_rgss_rgb(
    ctx: &RenderContext<'_>,
    pm: &CameraPlaneMap,
    x_fp: i32,
    y_fp: i32,
    taps: Option<[(i32, i32); 4]>,
) -> [f32; 3] {
    let lb = pm.interior_luma_fp;
    let tb = pm.tap_luma_fp;
    let cb = pm.interior_chroma_fp;
    let Some(taps) = taps else {
        let cx = (x_fp >> 1) - 16384;
        let cy = (y_fp >> 1) - 16384;
        return if x_fp >= lb[0]
            && x_fp < lb[2]
            && y_fp >= lb[1]
            && y_fp < lb[3]
            && cx >= cb[0]
            && cx < cb[2]
            && cy >= cb[1]
            && cy < cb[3]
        {
            ctx.sources
                .sample_rgb_interior(pm, x_fp, y_fp, ctx.yuv_to_rgb)
        } else {
            ctx.sources.sample_rgb(pm, x_fp, y_fp, ctx.yuv_to_rgb)
        };
    };
    let (mut acc, mut cnt) = ([0.0f32; 3], 0.0f32);
    for (ox, oy) in taps {
        let tx = x_fp + ox;
        let ty = y_fp + oy;
        if tx >= tb[0] && tx <= tb[2] && ty >= tb[1] && ty <= tb[3] {
            let c = ctx.sources.sample_rgb(pm, tx, ty, ctx.yuv_to_rgb);
            acc[0] += c[0];
            acc[1] += c[1];
            acc[2] += c[2];
            cnt += 1.0;
        }
    }
    if cnt > 0.0 {
        let inv = 1.0 / cnt;
        [acc[0] * inv, acc[1] * inv, acc[2] * inv]
    } else {
        ctx.sources.sample_rgb(pm, x_fp, y_fp, ctx.yuv_to_rgb)
    }
}

fn render_tile_rgb(
    ctx: &RenderContext<'_>,
    tile: &TileLeaf,
    stripe_y0: u32,
    out_w: usize,
    rgb_buf: &mut [u8],
) {
    match tile {
        TileLeaf::Uncovered { x0, y0, w, h } => {
            let local_y0 = (*y0 - stripe_y0) as usize;
            let x0 = *x0 as usize;
            let (w, h) = (*w as usize, *h as usize);
            for r in 0..h {
                let off = ((local_y0 + r) * out_w + x0) * 3;
                rgb_buf[off..off + w * 3].fill(0);
            }
        }
        TileLeaf::SingleCam {
            x0,
            y0,
            w,
            h,
            camera,
            rgss,
            stencil_px,
        } => {
            let (x0, y0, w, h, camera, rgss) = (*x0, *y0, *w, *h, *camera, *rgss);
            let cam = camera as usize;
            let pm = &ctx.geom.plane_maps[cam];
            let local_y0 = (y0 - stripe_y0) as usize;
            let x0_u = x0 as usize;
            let (w_u, h_u) = (w as usize, h as usize);
            let inv_hm1 = if h_u > 1 { 1.0 / (h_u - 1) as f64 } else { 0.0 };
            let mut xs = [0i32; 16];
            let mut ys = [0i32; 16];
            let lb = pm.interior_luma_fp;
            let cb = pm.interior_chroma_fp;

            for r in 0..h_u {
                let (p0, pm_k, p1) = eval_row_knots(stencil_px, r as f64 * inv_hm1);
                let (min_x, max_x, min_y, max_y) =
                    step_quad_row_q16(p0, pm_k, p1, w_u, &mut xs, &mut ys);
                let row_off = ((local_y0 + r) * out_w + x0_u) * 3;
                let rtaps = if rgss {
                    stencil_row_rgss_taps(stencil_px, w_u, h_u, r)
                } else {
                    RowRgssTaps::Uniform(None)
                };
                let interior = matches!(rtaps, RowRgssTaps::Uniform(None))
                    && min_x >= lb[0]
                    && max_x < lb[2]
                    && min_y >= lb[1]
                    && max_y < lb[3]
                    && ((min_x >> 1) - 16384) >= cb[0]
                    && ((max_x >> 1) - 16384) < cb[2]
                    && ((min_y >> 1) - 16384) >= cb[1]
                    && ((max_y >> 1) - 16384) < cb[3];

                if interior {
                    // Only use 8-bit quantized SIMD sampling when output_color is identity;
                    // high-gain/contrast grading needs sub-LSB bilinear precision before the curve.
                    if ctx.output_color.is_identity()
                        && matches!(
                            ctx.sources,
                            FastSourcePlanes::Nv12(_) | FastSourcePlanes::Yuv420p(_)
                        )
                    {
                        let sw = pm.stored_w as usize;
                        let (y_src, y_stride) = ctx.sources.y_slice_and_stride_u8(pm.stream, sw);
                        let mut y_buf = [0u8; 16];
                        sample_y_interior_batch_u8(
                            y_src,
                            y_stride,
                            &xs,
                            &ys,
                            w_u,
                            &mut y_buf[..w_u],
                            ctx.use_avx2,
                        );
                        let mut cb_buf = [0i32; 16];
                        let mut cr_buf = [0i32; 16];
                        sample_uv_row16_interior_u8(
                            ctx.sources,
                            pm.stream,
                            sw,
                            &xs,
                            &ys,
                            0,
                            0,
                            w_u,
                            &mut cb_buf,
                            &mut cr_buf,
                            ctx.use_avx2,
                        );
                        let conv = ctx.yuv_to_rgb;
                        let cm = ctx.color_matches.map(|m| m[cam]);
                        for i in 0..w_u {
                            let mut raw = conv.convert(
                                f32::from(y_buf[i]),
                                cb_buf[i] as f32,
                                cr_buf[i] as f32,
                            );
                            if let Some(m) = cm {
                                raw = m.apply(raw);
                            }
                            write_rgb_u8(rgb_buf, row_off + i * 3, raw);
                        }
                    } else {
                        for i in 0..w_u {
                            let raw =
                                ctx.sources
                                    .sample_rgb_interior(pm, xs[i], ys[i], ctx.yuv_to_rgb);
                            write_rgb_u8(rgb_buf, row_off + i * 3, finish_cam_rgb(ctx, cam, raw));
                        }
                    }
                } else {
                    for i in 0..w_u {
                        let raw = sample_rgss_rgb(ctx, pm, xs[i], ys[i], rtaps.at(i));
                        write_rgb_u8(rgb_buf, row_off + i * 3, finish_cam_rgb(ctx, cam, raw));
                    }
                }
            }
        }
        TileLeaf::Seam2(seam) => {
            let GeometryKind::Rig(rig) = &ctx.geom.kind else {
                unreachable!("Seam2 only emitted for CameraRig");
            };
            let (c0, c1) = (seam.cam0 as usize, seam.cam1 as usize);
            let pm0 = &ctx.geom.plane_maps[c0];
            let pm1 = &ctx.geom.plane_maps[c1];
            let local_y0 = (seam.y0 - stripe_y0) as usize;
            let x0_u = seam.x0 as usize;
            let (w_u, h_u) = (seam.w as usize, seam.h as usize);
            let inv_wm1 = 1.0 / (w_u.max(1) as f64);
            let inv_hm1 = if h_u > 1 { 1.0 / (h_u - 1) as f64 } else { 0.0 };
            let mut xs0 = [0i32; 16];
            let mut ys0 = [0i32; 16];
            let mut xs1 = [0i32; 16];
            let mut ys1 = [0i32; 16];

            for r in 0..h_u {
                let ty = r as f64 * inv_hm1;
                let (a0, am, a1) = eval_row_knots(&seam.stencil_px0, ty);
                step_quad_row_q16(a0, am, a1, w_u, &mut xs0, &mut ys0);
                let (b0, bm, b1) = eval_row_knots(&seam.stencil_px1, ty);
                step_quad_row_q16(b0, bm, b1, w_u, &mut xs1, &mut ys1);

                let d0 = eval_quad_1d(
                    seam.stencil_delta[0],
                    seam.stencil_delta[3],
                    seam.stencil_delta[6],
                    ty,
                );
                let dm = eval_quad_1d(
                    seam.stencil_delta[1],
                    seam.stencil_delta[4],
                    seam.stencil_delta[7],
                    ty,
                );
                let d1 = eval_quad_1d(
                    seam.stencil_delta[2],
                    seam.stencil_delta[5],
                    seam.stencil_delta[8],
                    ty,
                );

                let (rt0, rt1) = if seam.rgss {
                    (
                        stencil_row_rgss_taps(&seam.stencil_px0, w_u, h_u, r),
                        stencil_row_rgss_taps(&seam.stencil_px1, w_u, h_u, r),
                    )
                } else {
                    (RowRgssTaps::Uniform(None), RowRgssTaps::Uniform(None))
                };

                let row_off = ((local_y0 + r) * out_w + x0_u) * 3;
                for i in 0..w_u {
                    let delta = eval_quad_1d(d0, dm, d1, i as f64 * inv_wm1);
                    let w1 = rig.smoothstep_weight1(delta) as f32;
                    let out_rgb = if w1 <= 0.0 {
                        finish_cam_rgb(
                            ctx,
                            c0,
                            sample_rgss_rgb(ctx, pm0, xs0[i], ys0[i], rt0.at(i)),
                        )
                    } else if w1 >= 1.0 {
                        finish_cam_rgb(
                            ctx,
                            c1,
                            sample_rgss_rgb(ctx, pm1, xs1[i], ys1[i], rt1.at(i)),
                        )
                    } else {
                        let rgb0 = finish_cam_rgb(
                            ctx,
                            c0,
                            sample_rgss_rgb(ctx, pm0, xs0[i], ys0[i], rt0.at(i)),
                        );
                        let rgb1 = finish_cam_rgb(
                            ctx,
                            c1,
                            sample_rgss_rgb(ctx, pm1, xs1[i], ys1[i], rt1.at(i)),
                        );
                        let w0 = 1.0 - w1;
                        [
                            rgb0[0] * w0 + rgb1[0] * w1,
                            rgb0[1] * w0 + rgb1[1] * w1,
                            rgb0[2] * w0 + rgb1[2] * w1,
                        ]
                    };
                    write_rgb_u8(rgb_buf, row_off + i * 3, out_rgb);
                }
            }
        }
        TileLeaf::ExactPixel { x0, y0, w, h } => {
            let (x0, y0, w, h) = (*x0, *y0, *w, *h);
            let local_y0 = (y0 - stripe_y0) as usize;
            let (dx_ndc, dy_ndc) = (
                0.5 / f64::from(ctx.geom.viewport.width),
                -0.5 / f64::from(ctx.geom.viewport.height),
            );
            for ry in 0..h {
                let py = y0 + ry;
                let row_off = (local_y0 + ry as usize) * out_w * 3;
                for rx in 0..w {
                    let px = x0 + rx;
                    let rgb = eval_exact_pixel_rgb(ctx, px, py, dx_ndc, dy_ndc);
                    write_rgb_u8(rgb_buf, row_off + (px as usize) * 3, rgb);
                }
            }
        }
    }
}

/// Exact floating-point RGSS tap-acceptance sampler for `ExactPixel` boundary pixels.
/// Evaluates `uv_clamp` bounds in unrounded `f64` before orienting and sampling so taps just
/// outside `[uv_clamp[0..4]]` cannot be rounded onto the boundary by Q16 quantization.
#[inline]
fn sample_exact_rgss_rgb_f64(
    ctx: &RenderContext<'_>,
    pm: &CameraPlaneMap,
    uv0: [f64; 2],
    dx: [f64; 2],
    dy: [f64; 2],
    uv_clamp: [f64; 4],
) -> [f32; 3] {
    let sample_uv = |tu: f64, tv: f64| -> [f32; 3] {
        let (su, sv) = super::tile_plan::orient_uv(tu, tv, pm.ori);
        let px = ((su * f64::from(pm.stored_w) - 0.5) * 65536.0).round() as i32;
        let py = ((sv * f64::from(pm.stored_h) - 0.5) * 65536.0).round() as i32;
        ctx.sources.sample_rgb(pm, px, py, ctx.yuv_to_rgb)
    };
    let (sx, sy) = (f64::from(pm.disp_size.0), f64::from(pm.disp_size.1));
    let dx_sq = (dx[0] * sx).powi(2) + (dx[1] * sy).powi(2);
    let dy_sq = (dy[0] * sx).powi(2) + (dy[1] * sy).powi(2);
    let fp = dx_sq.max(dy_sq);
    if !fp.is_finite() || fp <= RGSS_MIN_SQ {
        return sample_uv(uv0[0], uv0[1]);
    }
    let spread_x = ((dx_sq - RGSS_MIN_SQ) * RGSS_INV_SPAN).clamp(0.0, 1.0);
    let spread_y = ((dy_sq - RGSS_MIN_SQ) * RGSS_INV_SPAN).clamp(0.0, 1.0);
    let (sdu_dx, sdv_dx) = (dx[0] * spread_x, dx[1] * spread_x);
    let (sdu_dy, sdv_dy) = (dy[0] * spread_y, dy[1] * spread_y);
    let (mut acc, mut cnt) = ([0.0f32; 3], 0.0f32);
    for (ox, oy) in RGSS_OFFSETS {
        let tu = uv0[0] + (ox * sdu_dx + oy * sdu_dy);
        let tv = uv0[1] + (ox * sdv_dx + oy * sdv_dy);
        if tu >= uv_clamp[0] && tu <= uv_clamp[2] && tv >= uv_clamp[1] && tv <= uv_clamp[3] {
            let c = sample_uv(tu, tv);
            acc[0] += c[0];
            acc[1] += c[1];
            acc[2] += c[2];
            cnt += 1.0;
        }
    }
    if cnt > 0.0 {
        let inv = 1.0 / cnt;
        [acc[0] * inv, acc[1] * inv, acc[2] * inv]
    } else {
        sample_uv(uv0[0], uv0[1])
    }
}

fn eval_exact_pixel_rgb(
    ctx: &RenderContext<'_>,
    px: u32,
    py: u32,
    dx_ndc: f64,
    dy_ndc: f64,
) -> [f32; 3] {
    let ndc = ctx.geom.viewport.pixel_ndc(px, py);
    let Some(ray) = ctx.geom.prep_chart.ndc_to_ray(ndc) else {
        return [0.0; 3];
    };
    match &ctx.geom.kind {
        GeometryKind::Rig(rig) => match rig.exact.eval_ray(ray) {
            RigEval::Uncovered => [0.0; 3],
            RigEval::Single(s) => {
                let pm = &ctx.geom.plane_maps[s.camera];
                let uv0 = pm.binding.map_uv(s.uv[0], s.uv[1], pm.disp_size);
                let uv_clamp = pm.binding.uv_clamp_f64(pm.disp_size);
                let project = |p: [f64; 2]| {
                    ctx.geom
                        .prep_chart
                        .ndc_to_ray(p)
                        .and_then(|r| rig.exact.project_camera(s.camera, r))
                        .map(|uv| pm.binding.map_uv(uv[0], uv[1], pm.disp_size))
                };
                let dx = finite_diff_uv(ndc, [dx_ndc, 0.0], project, uv0);
                let dy = finite_diff_uv(ndc, [0.0, dy_ndc], project, uv0);
                let raw = sample_exact_rgss_rgb_f64(ctx, pm, uv0, dx, dy, uv_clamp);
                finish_cam_rgb(ctx, s.camera, raw)
            }
            RigEval::Blend { samples, count } => {
                let mut acc = [0.0f32; 3];
                for &s in &samples[..count] {
                    let pm = &ctx.geom.plane_maps[s.camera];
                    let uv0 = pm.binding.map_uv(s.uv[0], s.uv[1], pm.disp_size);
                    let uv_clamp = pm.binding.uv_clamp_f64(pm.disp_size);
                    let project = |p: [f64; 2]| {
                        ctx.geom
                            .prep_chart
                            .ndc_to_ray(p)
                            .and_then(|r| rig.exact.project_camera(s.camera, r))
                            .map(|uv| pm.binding.map_uv(uv[0], uv[1], pm.disp_size))
                    };
                    let dx = finite_diff_uv(ndc, [dx_ndc, 0.0], project, uv0);
                    let dy = finite_diff_uv(ndc, [0.0, dy_ndc], project, uv0);
                    let raw = sample_exact_rgss_rgb_f64(ctx, pm, uv0, dx, dy, uv_clamp);
                    let c = finish_cam_rgb(ctx, s.camera, raw);
                    let w = s.weight as f32;
                    acc[0] += c[0] * w;
                    acc[1] += c[1] * w;
                    acc[2] += c[2] * w;
                }
                acc
            }
        },
        GeometryKind::Mono {
            prep_in,
            r_w2s,
            wraps_360,
            full_width_wrap,
        } => {
            let eval_local = |p: [f64; 2]| {
                ctx.geom
                    .prep_chart
                    .ndc_to_ray(p)
                    .and_then(|r| prep_in.ray_to_uv(*r_w2s * r))
            };
            let Some(center) = prep_in.ray_to_uv(*r_w2s * ray) else {
                return [0.0; 3];
            };
            let pm = &ctx.geom.plane_maps[0];
            let uv_clamp = pm.binding.uv_clamp_f64(pm.disp_size);
            let raw = if *wraps_360 {
                // 360° mono wrap (both full-width and tiled streams): wrap each RGSS tap in
                // camera-local UV before mapping into the tile (matching `stitch_mono_rgba`).
                let (us, vs) = pm.binding.uv_scale_f64(pm.disp_size);
                let local_u = center[0].rem_euclid(1.0);
                let mapped_c = pm.binding.map_uv(local_u, center[1], pm.disp_size);
                let p0 = if *full_width_wrap {
                    let (su, sv) = super::tile_plan::orient_uv(local_u, mapped_c[1], pm.ori);
                    [
                        su * f64::from(pm.stored_w) - 0.5,
                        sv * f64::from(pm.stored_h) - 0.5,
                    ]
                } else {
                    pm.local_uv_to_stored_px(local_u, center[1])
                };
                let diff_local_uv = |step: [f64; 2]| -> (f64, f64) {
                    let (du, dv) = if let Some(q) = eval_local([ndc[0] + step[0], ndc[1] + step[1]])
                    {
                        let mut du = q[0] - center[0];
                        if du.abs() > 0.5 {
                            du -= du.round();
                        }
                        (du, q[1] - center[1])
                    } else if let Some(m) = eval_local([ndc[0] - step[0], ndc[1] - step[1]]) {
                        let mut du = center[0] - m[0];
                        if du.abs() > 0.5 {
                            du -= du.round();
                        }
                        (du, center[1] - m[1])
                    } else {
                        return (0.0, 0.0);
                    };
                    (du * 4.0, dv * 4.0)
                };
                let (du_dx, dv_dx) = diff_local_uv([dx_ndc, 0.0]);
                let (du_dy, dv_dy) = diff_local_uv([0.0, dy_ndc]);
                let (sx, sy) = (
                    us * f64::from(pm.disp_size.0),
                    vs * f64::from(pm.disp_size.1),
                );
                let dx_sq = (du_dx * sx).powi(2) + (dv_dx * sy).powi(2);
                let dy_sq = (du_dy * sx).powi(2) + (dv_dy * sy).powi(2);
                let fp = dx_sq.max(dy_sq);
                if !fp.is_finite() || fp <= RGSS_MIN_SQ {
                    ctx.sources.sample_rgb(
                        pm,
                        (p0[0] * 65536.0).round() as i32,
                        (p0[1] * 65536.0).round() as i32,
                        ctx.yuv_to_rgb,
                    )
                } else {
                    let spread_x = ((dx_sq - RGSS_MIN_SQ) * RGSS_INV_SPAN).clamp(0.0, 1.0);
                    let spread_y = ((dy_sq - RGSS_MIN_SQ) * RGSS_INV_SPAN).clamp(0.0, 1.0);
                    let (sdu_dx, sdv_dx) = (du_dx * spread_x, dv_dx * spread_x);
                    let (sdu_dy, sdv_dy) = (du_dy * spread_y, dv_dy * spread_y);
                    let (mut acc, mut cnt) = ([0.0f32; 3], 0.0f32);
                    for (ox, oy) in RGSS_OFFSETS {
                        let tv = mapped_c[1] + (ox * sdv_dx + oy * sdv_dy) * vs;
                        if tv >= uv_clamp[1] && tv <= uv_clamp[3] {
                            let lu = (local_u + (ox * sdu_dx + oy * sdu_dy)).rem_euclid(1.0);
                            let tu = if *full_width_wrap {
                                lu
                            } else {
                                pm.binding.map_uv(lu, center[1], pm.disp_size)[0]
                            };
                            let (su, sv) = super::tile_plan::orient_uv(tu, tv, pm.ori);
                            let px = ((su * f64::from(pm.stored_w) - 0.5) * 65536.0).round() as i32;
                            let py = ((sv * f64::from(pm.stored_h) - 0.5) * 65536.0).round() as i32;
                            let c = ctx.sources.sample_rgb(pm, px, py, ctx.yuv_to_rgb);
                            acc[0] += c[0];
                            acc[1] += c[1];
                            acc[2] += c[2];
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        let inv = 1.0 / cnt;
                        [acc[0] * inv, acc[1] * inv, acc[2] * inv]
                    } else {
                        ctx.sources.sample_rgb(
                            pm,
                            (p0[0] * 65536.0).round() as i32,
                            (p0[1] * 65536.0).round() as i32,
                            ctx.yuv_to_rgb,
                        )
                    }
                }
            } else {
                let mapped = pm.binding.map_uv(center[0], center[1], pm.disp_size);
                let project = |p: [f64; 2]| {
                    eval_local(p).map(|uv| pm.binding.map_uv(uv[0], uv[1], pm.disp_size))
                };
                let dx = finite_diff_uv(ndc, [dx_ndc, 0.0], project, mapped);
                let dy = finite_diff_uv(ndc, [0.0, dy_ndc], project, mapped);
                sample_exact_rgss_rgb_f64(ctx, pm, mapped, dx, dy, uv_clamp)
            };
            ctx.output_color.apply(raw)
        }
    }
}

// ============================================================================
// FastRealtime direct YUV tile rendering (1-tap luma + half-res chroma)
// ============================================================================

#[inline]
fn sample_y_1tap(sources: FastSourcePlanes<'_>, pm: &CameraPlaneMap, x_fp: i32, y_fp: i32) -> i32 {
    let (sw, sh) = (pm.stored_w as usize, pm.stored_h as usize);
    let lb = pm.interior_luma_fp;
    if x_fp >= lb[0] && x_fp < lb[2] && y_fp >= lb[1] && y_fp < lb[3] {
        sources.sample_y_interior(pm.stream, sw, x_fp, y_fp)
    } else {
        sources.sample_y_clamped(pm.stream, sw, sh, lb, x_fp, y_fp)
    }
}

#[inline]
fn sample_uv_1tap(
    sources: FastSourcePlanes<'_>,
    pm: &CameraPlaneMap,
    x_fp: i32,
    y_fp: i32,
) -> (i32, i32) {
    let (sw, sh) = (pm.stored_w as usize, pm.stored_h as usize);
    let cb = pm.interior_chroma_fp;
    let cx = (x_fp >> 1) - 16384;
    let cy = (y_fp >> 1) - 16384;
    if cx >= cb[0] && cx < cb[2] && cy >= cb[1] && cy < cb[3] {
        sources.sample_uv_interior(pm.stream, sw, cx, cy)
    } else {
        sources.sample_uv_clamped(pm.stream, sw, sh, cb, cx, cy)
    }
}

fn render_tile_fast_realtime(
    ctx: &RenderContext<'_>,
    black_y: u8,
    tile: &TileLeaf,
    stripe: &mut StripeOut<'_>,
) {
    let out_y_stride = stripe.y_stride;
    match tile {
        TileLeaf::Uncovered { x0, y0, w, h } => {
            let local_y0 = (*y0 - stripe.y0) as usize;
            let x0_idx = *x0 as usize;
            let (w_idx, h_idx) = (*w as usize, *h as usize);
            for r in 0..h_idx {
                let off = (local_y0 + r) * out_y_stride + x0_idx;
                stripe.y_plane[off..off + w_idx].fill(black_y);
            }
            stripe
                .chroma
                .fill_rect_neutral(local_y0 / 2, x0_idx / 2, w_idx / 2, h_idx / 2);
        }
        TileLeaf::SingleCam {
            x0,
            y0,
            w,
            h,
            camera,
            stencil_px,
            ..
        } => {
            let pm = &ctx.geom.plane_maps[*camera as usize];
            render_single_fast_realtime(ctx, pm, *x0, *y0, *w, *h, stencil_px, stripe);
        }
        TileLeaf::Seam2(seam) => {
            render_seam2_fast_realtime(
                ctx,
                seam.x0,
                seam.y0,
                seam.w,
                seam.h,
                seam.cam0 as usize,
                seam.cam1 as usize,
                &seam.stencil_px0,
                &seam.stencil_px1,
                &seam.stencil_delta,
                stripe,
            );
        }
        TileLeaf::ExactPixel { x0, y0, w, h } => {
            render_exact_fast_realtime(ctx, black_y, *x0, *y0, *w, *h, stripe);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_single_fast_realtime(
    ctx: &RenderContext<'_>,
    pm: &CameraPlaneMap,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    stencil: &[[f64; 2]; 9],
    stripe: &mut StripeOut<'_>,
) {
    let out_y_stride = stripe.y_stride;
    let local_y0 = (y0 - stripe.y0) as usize;
    let x0_u = x0 as usize;
    let (w_u, h_u) = (w as usize, h as usize);
    let (sw, sh) = (pm.stored_w as usize, pm.stored_h as usize);
    let inv_hm1 = if h_u > 1 { 1.0 / (h_u - 1) as f64 } else { 0.0 };
    let luma_box = pm.interior_luma_fp;
    let chroma_box = pm.interior_chroma_fp;
    let (y_src, y_stride) = ctx.sources.y_slice_and_stride_u8(pm.stream, sw);
    let cx0 = x0_u / 2;
    let cw = w_u / 2;

    let mut xs0 = [0i32; 16];
    let mut ys0 = [0i32; 16];
    let mut xs1 = [0i32; 16];
    let mut ys1 = [0i32; 16];
    let mut mx = [0i32; 8];
    let mut my = [0i32; 8];
    let mut u_row = [0u8; 8];
    let mut v_row = [0u8; 8];

    for pair in 0..(h_u / 2) {
        let r0 = pair * 2;
        let r1 = r0 + 1;
        let (p0a, pma, p1a) = eval_row_knots(stencil, r0 as f64 * inv_hm1);
        let (p0b, pmb, p1b) = eval_row_knots(stencil, r1 as f64 * inv_hm1);
        let (min_x0, max_x0, min_y0, max_y0) =
            step_quad_row_q16(p0a, pma, p1a, w_u, &mut xs0, &mut ys0);
        let (min_x1, max_x1, min_y1, max_y1) =
            step_quad_row_q16(p0b, pmb, p1b, w_u, &mut xs1, &mut ys1);

        let interior0 = min_x0 >= luma_box[0]
            && max_x0 < luma_box[2]
            && min_y0 >= luma_box[1]
            && max_y0 < luma_box[3];
        let interior1 = min_x1 >= luma_box[0]
            && max_x1 < luma_box[2]
            && min_y1 >= luma_box[1]
            && max_y1 < luma_box[3];

        let y_row0_off = (local_y0 + r0) * out_y_stride + x0_u;
        let y_row0 = &mut stripe.y_plane[y_row0_off..y_row0_off + w_u];
        if interior0 {
            sample_y_interior_fast_batch_u8(y_src, y_stride, &xs0, &ys0, w_u, y_row0, ctx.use_avx2);
        } else {
            for i in 0..w_u {
                y_row0[i] = ctx
                    .sources
                    .sample_y_clamped(pm.stream, sw, sh, luma_box, xs0[i], ys0[i])
                    as u8;
            }
        }

        let y_row1_off = (local_y0 + r1) * out_y_stride + x0_u;
        let y_row1 = &mut stripe.y_plane[y_row1_off..y_row1_off + w_u];
        if interior1 {
            sample_y_interior_fast_batch_u8(y_src, y_stride, &xs1, &ys1, w_u, y_row1, ctx.use_avx2);
        } else {
            for i in 0..w_u {
                y_row1[i] = ctx
                    .sources
                    .sample_y_clamped(pm.stream, sw, sh, luma_box, xs1[i], ys1[i])
                    as u8;
            }
        }

        if cw == 0 {
            continue;
        }

        // Half-resolution cosited-left vertical-midpoint chroma `(col = 2*c, row = 2*pair + 0.5)`:
        // every midpoint `avg_i32(xs0[col], xs1[col])` lies within `[min(min_x0, min_x1), max(max_x0, max_x1)]`.
        for c in 0..cw {
            let col = c * 2;
            mx[c] = avg_i32(xs0[col], xs1[col]);
            my[c] = avg_i32(ys0[col], ys1[col]);
        }

        let c_min_x = min_x0.min(min_x1);
        let c_max_x = max_x0.max(max_x1);
        let c_min_y = min_y0.min(min_y1);
        let c_max_y = max_y0.max(max_y1);
        let chroma_interior = ((c_min_x >> 1) - 16384) >= chroma_box[0]
            && ((c_max_x >> 1) - 16384) < chroma_box[2]
            && ((c_min_y >> 1) - 16384) >= chroma_box[1]
            && ((c_max_y >> 1) - 16384) < chroma_box[3];

        if chroma_interior {
            sample_uv_halfres_interior_u8(
                ctx.sources,
                pm.stream,
                sw,
                &mx,
                &my,
                cw,
                &mut u_row,
                &mut v_row,
                ctx.use_avx2,
            );
        } else {
            for c in 0..cw {
                let (cb, cr) = ctx.sources.sample_uv_clamped(
                    pm.stream,
                    sw,
                    sh,
                    chroma_box,
                    (mx[c] >> 1) - 16384,
                    (my[c] >> 1) - 16384,
                );
                u_row[c] = cb as u8;
                v_row[c] = cr as u8;
            }
        }

        let cy = (local_y0 + r0) / 2;
        stripe.chroma.write_uv_row(cy, cx0, cw, &u_row, &v_row);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_seam2_fast_realtime(
    ctx: &RenderContext<'_>,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    cam0: usize,
    cam1: usize,
    s0: &[[f64; 2]; 9],
    s1: &[[f64; 2]; 9],
    sdelta: &[f64; 9],
    stripe: &mut StripeOut<'_>,
) {
    let GeometryKind::Rig(rig) = &ctx.geom.kind else {
        unreachable!("Seam2 only emitted for CameraRig");
    };
    let out_y_stride = stripe.y_stride;
    let local_y0 = (y0 - stripe.y0) as usize;
    let x0_u = x0 as usize;
    let (w_u, h_u) = (w as usize, h as usize);
    let inv_wm1 = 1.0 / (w_u.max(1) as f64);
    let inv_hm1 = if h_u > 1 { 1.0 / (h_u - 1) as f64 } else { 0.0 };
    let pm0 = &ctx.geom.plane_maps[cam0];
    let pm1 = &ctx.geom.plane_maps[cam1];
    let cx0 = x0_u / 2;
    let cw = w_u / 2;

    let mut x0a = [0i32; 16];
    let mut y0a = [0i32; 16];
    let mut x0b = [0i32; 16];
    let mut y0b = [0i32; 16];
    let mut x1a = [0i32; 16];
    let mut y1a = [0i32; 16];
    let mut x1b = [0i32; 16];
    let mut y1b = [0i32; 16];
    let mut w1_r0 = [0i32; 16];
    let mut w1_r1 = [0i32; 16];
    let mut u_row = [0u8; 8];
    let mut v_row = [0u8; 8];

    for pair in 0..(h_u / 2) {
        let r0 = pair * 2;
        let r1 = r0 + 1;
        let ty0 = r0 as f64 * inv_hm1;
        let ty1 = r1 as f64 * inv_hm1;

        let (a0, am, a1) = eval_row_knots(s0, ty0);
        let (b0, bm, b1) = eval_row_knots(s0, ty1);
        step_quad_row_q16(a0, am, a1, w_u, &mut x0a, &mut y0a);
        step_quad_row_q16(b0, bm, b1, w_u, &mut x0b, &mut y0b);

        let (c0, cm, c1) = eval_row_knots(s1, ty0);
        let (d0, dm, d1) = eval_row_knots(s1, ty1);
        step_quad_row_q16(c0, cm, c1, w_u, &mut x1a, &mut y1a);
        step_quad_row_q16(d0, dm, d1, w_u, &mut x1b, &mut y1b);

        let d0_row0 = eval_quad_1d(sdelta[0], sdelta[3], sdelta[6], ty0);
        let dm_row0 = eval_quad_1d(sdelta[1], sdelta[4], sdelta[7], ty0);
        let d1_row0 = eval_quad_1d(sdelta[2], sdelta[5], sdelta[8], ty0);

        let d0_row1 = eval_quad_1d(sdelta[0], sdelta[3], sdelta[6], ty1);
        let dm_row1 = eval_quad_1d(sdelta[1], sdelta[4], sdelta[7], ty1);
        let d1_row1 = eval_quad_1d(sdelta[2], sdelta[5], sdelta[8], ty1);

        let y_row0_off = (local_y0 + r0) * out_y_stride + x0_u;
        let y_row0 = &mut stripe.y_plane[y_row0_off..y_row0_off + w_u];
        for i in 0..w_u {
            let delta = eval_quad_1d(d0_row0, dm_row0, d1_row0, i as f64 * inv_wm1);
            let w1 = (rig.smoothstep_weight1(delta) * 256.0 + 0.5) as i32;
            w1_r0[i] = w1;
            let y_val = if w1 <= 0 {
                sample_y_1tap(ctx.sources, pm0, x0a[i], y0a[i])
            } else if w1 >= 256 {
                sample_y_1tap(ctx.sources, pm1, x1a[i], y1a[i])
            } else {
                let l0 = sample_y_1tap(ctx.sources, pm0, x0a[i], y0a[i]);
                let l1 = sample_y_1tap(ctx.sources, pm1, x1a[i], y1a[i]);
                (l0 * (256 - w1) + l1 * w1 + 128) >> 8
            };
            y_row0[i] = y_val as u8;
        }

        let y_row1_off = (local_y0 + r1) * out_y_stride + x0_u;
        let y_row1 = &mut stripe.y_plane[y_row1_off..y_row1_off + w_u];
        for i in 0..w_u {
            let delta = eval_quad_1d(d0_row1, dm_row1, d1_row1, i as f64 * inv_wm1);
            let w1 = (rig.smoothstep_weight1(delta) * 256.0 + 0.5) as i32;
            w1_r1[i] = w1;
            let y_val = if w1 <= 0 {
                sample_y_1tap(ctx.sources, pm0, x0b[i], y0b[i])
            } else if w1 >= 256 {
                sample_y_1tap(ctx.sources, pm1, x1b[i], y1b[i])
            } else {
                let l0 = sample_y_1tap(ctx.sources, pm0, x0b[i], y0b[i]);
                let l1 = sample_y_1tap(ctx.sources, pm1, x1b[i], y1b[i]);
                (l0 * (256 - w1) + l1 * w1 + 128) >> 8
            };
            y_row1[i] = y_val as u8;
        }

        if cw == 0 {
            continue;
        }

        for c in 0..cw {
            let col = c * 2;
            let w1 = (w1_r0[col] + w1_r1[col] + 1) >> 1;
            let (cb, cr) = if w1 <= 0 {
                sample_uv_1tap(
                    ctx.sources,
                    pm0,
                    avg_i32(x0a[col], x0b[col]),
                    avg_i32(y0a[col], y0b[col]),
                )
            } else if w1 >= 256 {
                sample_uv_1tap(
                    ctx.sources,
                    pm1,
                    avg_i32(x1a[col], x1b[col]),
                    avg_i32(y1a[col], y1b[col]),
                )
            } else {
                let (u0, v0) = sample_uv_1tap(
                    ctx.sources,
                    pm0,
                    avg_i32(x0a[col], x0b[col]),
                    avg_i32(y0a[col], y0b[col]),
                );
                let (u1, v1) = sample_uv_1tap(
                    ctx.sources,
                    pm1,
                    avg_i32(x1a[col], x1b[col]),
                    avg_i32(y1a[col], y1b[col]),
                );
                (
                    (u0 * (256 - w1) + u1 * w1 + 128) >> 8,
                    (v0 * (256 - w1) + v1 * w1 + 128) >> 8,
                )
            };
            u_row[c] = cb as u8;
            v_row[c] = cr as u8;
        }

        let cy = (local_y0 + r0) / 2;
        stripe.chroma.write_uv_row(cy, cx0, cw, &u_row, &v_row);
    }
}

#[inline]
fn eval_exact_point_y_1tap(ctx: &RenderContext<'_>, black_y: u8, fx: f64, fy: f64) -> u8 {
    let Some(ray) = ctx.geom.ray_at(fx, fy) else {
        return black_y;
    };
    match &ctx.geom.kind {
        GeometryKind::Rig(rig) => match rig.exact.eval_ray(ray) {
            RigEval::Uncovered => black_y,
            RigEval::Single(s) => {
                let pm = &ctx.geom.plane_maps[s.camera];
                let p = pm.local_uv_to_stored_px(s.uv[0], s.uv[1]);
                sample_y_1tap(
                    ctx.sources,
                    pm,
                    (p[0] * 65536.0).round() as i32,
                    (p[1] * 65536.0).round() as i32,
                ) as u8
            }
            RigEval::Blend { samples, count } => {
                let mut acc = 0.0_f64;
                for &s in &samples[..count] {
                    let pm = &ctx.geom.plane_maps[s.camera];
                    let p = pm.local_uv_to_stored_px(s.uv[0], s.uv[1]);
                    let y = sample_y_1tap(
                        ctx.sources,
                        pm,
                        (p[0] * 65536.0).round() as i32,
                        (p[1] * 65536.0).round() as i32,
                    );
                    acc += f64::from(y) * s.weight;
                }
                (acc + 0.5).clamp(0.0, 255.0) as u8
            }
        },
        GeometryKind::Mono {
            prep_in,
            r_w2s,
            wraps_360,
            ..
        } => {
            let Some(center) = prep_in.ray_to_uv(*r_w2s * ray) else {
                return black_y;
            };
            let pm = &ctx.geom.plane_maps[0];
            let u = if *wraps_360 {
                center[0].rem_euclid(1.0)
            } else {
                center[0]
            };
            let p = pm.local_uv_to_stored_px(u, center[1]);
            sample_y_1tap(
                ctx.sources,
                pm,
                (p[0] * 65536.0).round() as i32,
                (p[1] * 65536.0).round() as i32,
            ) as u8
        }
    }
}

#[inline]
fn eval_exact_point_uv_1tap(ctx: &RenderContext<'_>, fx: f64, fy: f64) -> (u8, u8) {
    let Some(ray) = ctx.geom.ray_at(fx, fy) else {
        return (128, 128);
    };
    match &ctx.geom.kind {
        GeometryKind::Rig(rig) => match rig.exact.eval_ray(ray) {
            RigEval::Uncovered => (128, 128),
            RigEval::Single(s) => {
                let pm = &ctx.geom.plane_maps[s.camera];
                let p = pm.local_uv_to_stored_px(s.uv[0], s.uv[1]);
                let (u, v) = sample_uv_1tap(
                    ctx.sources,
                    pm,
                    (p[0] * 65536.0).round() as i32,
                    (p[1] * 65536.0).round() as i32,
                );
                (u as u8, v as u8)
            }
            RigEval::Blend { samples, count } => {
                let (mut acc_u, mut acc_v) = (0.0_f64, 0.0_f64);
                for &s in &samples[..count] {
                    let pm = &ctx.geom.plane_maps[s.camera];
                    let p = pm.local_uv_to_stored_px(s.uv[0], s.uv[1]);
                    let (u, v) = sample_uv_1tap(
                        ctx.sources,
                        pm,
                        (p[0] * 65536.0).round() as i32,
                        (p[1] * 65536.0).round() as i32,
                    );
                    acc_u += f64::from(u) * s.weight;
                    acc_v += f64::from(v) * s.weight;
                }
                (
                    (acc_u + 0.5).clamp(0.0, 255.0) as u8,
                    (acc_v + 0.5).clamp(0.0, 255.0) as u8,
                )
            }
        },
        GeometryKind::Mono {
            prep_in,
            r_w2s,
            wraps_360,
            ..
        } => {
            let Some(center) = prep_in.ray_to_uv(*r_w2s * ray) else {
                return (128, 128);
            };
            let pm = &ctx.geom.plane_maps[0];
            let u_coord = if *wraps_360 {
                center[0].rem_euclid(1.0)
            } else {
                center[0]
            };
            let p = pm.local_uv_to_stored_px(u_coord, center[1]);
            let (u, v) = sample_uv_1tap(
                ctx.sources,
                pm,
                (p[0] * 65536.0).round() as i32,
                (p[1] * 65536.0).round() as i32,
            );
            (u as u8, v as u8)
        }
    }
}

fn render_exact_fast_realtime(
    ctx: &RenderContext<'_>,
    black_y: u8,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    stripe: &mut StripeOut<'_>,
) {
    let out_y_stride = stripe.y_stride;
    let local_y0 = (y0 - stripe.y0) as usize;
    let w_u = w as usize;
    let h_u = h as usize;
    let cx0 = (x0 as usize) / 2;

    for pair in 0..(h_u / 2) {
        let r0 = pair * 2;
        let r1 = r0 + 1;
        let py0 = y0 + r0 as u32;
        let py1 = y0 + r1 as u32;
        let fy0 = f64::from(py0);
        let fy1 = f64::from(py1);
        let y_row0_off = (local_y0 + r0) * out_y_stride + (x0 as usize);
        let y_row1_off = (local_y0 + r1) * out_y_stride + (x0 as usize);
        for i in 0..w_u {
            let fx = f64::from(x0 + i as u32);
            stripe.y_plane[y_row0_off + i] = eval_exact_point_y_1tap(ctx, black_y, fx, fy0);
            stripe.y_plane[y_row1_off + i] = eval_exact_point_y_1tap(ctx, black_y, fx, fy1);
        }
        let cy = (local_y0 + r0) / 2;
        let fy_mid = fy0 + 0.5;
        for c in 0..(w_u / 2) {
            let fx = f64::from(x0 + (c as u32) * 2);
            let (u, v) = eval_exact_point_uv_1tap(ctx, fx, fy_mid);
            stripe.chroma.write_uv(cy, cx0 + c, u, v);
        }
    }
}

/// Overflow-free exact floor midpoint `floor((a + b) / 2)` for two `i32` coordinates.
#[inline]
fn avg_i32(a: i32, b: i32) -> i32 {
    (a & b) + ((a ^ b) >> 1)
}

/// Sample `w <= 16` interior 8-bit luma pixels with architecture-tuned SIMD (without
/// min/max gamut tracking), used by [`CpuRenderQuality::FastRealtime`].
#[inline]
fn sample_y_interior_fast_batch_u8(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    w: usize,
    out: &mut [u8],
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && w >= 8 {
        // SAFETY: `use_avx2` is verified via runtime `is_x86_feature_detected!("avx2")`, and
        // caller proved every `(xs[k] >> 16, ys[k] >> 16)` has `(ix + 1 < sw, iy + 1 < sh)`
        // with `src.len() >= (sh - 1) * stride + sw`, `w <= 16`, and `out.len() >= w`.
        unsafe {
            sample_y_interior_fast_avx2(src, stride, xs, ys, w, out);
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;

    #[cfg(target_arch = "aarch64")]
    if w >= 4 {
        // SAFETY: NEON is mandatory on aarch64 and caller proved interior bounds for `xs[..w], ys[..w]`
        // with `src.len() >= (sh - 1) * stride + sw`, `w <= 16`, and `out.len() >= w`.
        unsafe {
            sample_y_interior_fast_neon(src, stride, xs, ys, w, out);
        }
        return;
    }

    for i in 0..w {
        let ix = (xs[i] >> 16) as usize;
        let iy = (ys[i] >> 16) as usize;
        let fx = (xs[i] >> 8) & 255;
        let fy = (ys[i] >> 8) & 255;
        let base = iy * stride + ix;
        out[i] = bilerp_i32(
            i32::from(src[base]),
            i32::from(src[base + 1]),
            i32::from(src[base + stride]),
            i32::from(src[base + stride + 1]),
            fx,
            fy,
        ) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sample_y_interior_fast_avx2(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    w: usize,
    out: &mut [u8],
) {
    use std::arch::x86_64::*;

    let src_ptr = src.as_ptr();
    let mask_ff = _mm256_set1_epi32(255);
    let round_half = _mm256_set1_epi32(32768);

    let mut offset = 0usize;
    while offset + 8 <= w {
        let mut top_pairs = [0i32; 8];
        let mut bot_pairs = [0i32; 8];
        for k in 0..8 {
            let ix = (xs[offset + k] >> 16) as usize;
            let iy = (ys[offset + k] >> 16) as usize;
            let base = iy * stride + ix;
            // SAFETY: interior proof guarantees `base + 1 < src.len()` and `base + stride + 1 < src.len()`.
            unsafe {
                top_pairs[k] = i32::from(std::ptr::read_unaligned(src_ptr.add(base) as *const u16));
                bot_pairs[k] = i32::from(std::ptr::read_unaligned(
                    src_ptr.add(base + stride) as *const u16
                ));
            }
        }
        unsafe {
            let xv = _mm256_loadu_si256(xs.as_ptr().add(offset) as *const __m256i);
            let yv = _mm256_loadu_si256(ys.as_ptr().add(offset) as *const __m256i);
            let fx = _mm256_and_si256(_mm256_srli_epi32(xv, 8), mask_ff);
            let fy = _mm256_and_si256(_mm256_srli_epi32(yv, 8), mask_ff);

            let tp = _mm256_loadu_si256(top_pairs.as_ptr() as *const __m256i);
            let bp = _mm256_loadu_si256(bot_pairs.as_ptr() as *const __m256i);
            let a = _mm256_and_si256(tp, mask_ff);
            let b = _mm256_srli_epi32(tp, 8);
            let c = _mm256_and_si256(bp, mask_ff);
            let d = _mm256_srli_epi32(bp, 8);

            let top = _mm256_add_epi32(
                _mm256_slli_epi32(a, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(b, a), fx),
            );
            let bot = _mm256_add_epi32(
                _mm256_slli_epi32(c, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(d, c), fx),
            );
            let sum = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_slli_epi32(top, 8),
                    _mm256_mullo_epi32(_mm256_sub_epi32(bot, top), fy),
                ),
                round_half,
            );
            let vals = _mm256_srli_epi32(sum, 16);
            let p16 = _mm256_packus_epi32(vals, vals);
            let p16 = _mm256_permute4x64_epi64(p16, 0xD8);
            let p8 = _mm256_packus_epi16(p16, p16);
            _mm_storel_epi64(
                out.as_mut_ptr().add(offset) as *mut __m128i,
                _mm256_castsi256_si128(p8),
            );
        }
        offset += 8;
    }

    for i in offset..w {
        let ix = (xs[i] >> 16) as usize;
        let iy = (ys[i] >> 16) as usize;
        let fx = (xs[i] >> 8) & 255;
        let fy = (ys[i] >> 8) & 255;
        let base = iy * stride + ix;
        out[i] = bilerp_i32(
            i32::from(src[base]),
            i32::from(src[base + 1]),
            i32::from(src[base + stride]),
            i32::from(src[base + stride + 1]),
            fx,
            fy,
        ) as u8;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sample_y_interior_fast_neon(
    src: &[u8],
    stride: usize,
    xs: &[i32; 16],
    ys: &[i32; 16],
    w: usize,
    out: &mut [u8],
) {
    use std::arch::aarch64::*;

    let src_ptr = src.as_ptr();
    let round_half = vdupq_n_s32(32768);
    let mask_ff = vdupq_n_s32(255);
    let mut offset = 0usize;
    while offset + 4 <= w {
        let mut tp_arr = [0i32; 4];
        let mut bp_arr = [0i32; 4];
        for k in 0..4 {
            let base = (ys[offset + k] >> 16) as usize * stride + (xs[offset + k] >> 16) as usize;
            // SAFETY: interior proof guarantees `base + 1 < src.len()` and `base + stride + 1 < src.len()`.
            unsafe {
                tp_arr[k] = i32::from(std::ptr::read_unaligned(src_ptr.add(base) as *const u16));
                bp_arr[k] = i32::from(std::ptr::read_unaligned(
                    src_ptr.add(base + stride) as *const u16
                ));
            }
        }
        unsafe {
            let xv = vld1q_s32(xs.as_ptr().add(offset));
            let yv = vld1q_s32(ys.as_ptr().add(offset));
            let fx = vandq_s32(vshrq_n_s32(xv, 8), mask_ff);
            let fy = vandq_s32(vshrq_n_s32(yv, 8), mask_ff);

            let tp = vld1q_s32(tp_arr.as_ptr());
            let bp = vld1q_s32(bp_arr.as_ptr());
            let a = vandq_s32(tp, mask_ff);
            let b = vshrq_n_s32(tp, 8);
            let c = vandq_s32(bp, mask_ff);
            let d = vshrq_n_s32(bp, 8);

            let top = vmlaq_s32(vshlq_n_s32(a, 8), vsubq_s32(b, a), fx);
            let bot = vmlaq_s32(vshlq_n_s32(c, 8), vsubq_s32(d, c), fx);
            let sum = vaddq_s32(
                vmlaq_s32(vshlq_n_s32(top, 8), vsubq_s32(bot, top), fy),
                round_half,
            );
            let vals = vshrq_n_s32(sum, 16);
            let half = vreinterpret_u16_s16(vmovn_s32(vals));
            let bytes = vmovn_u16(vcombine_u16(half, vdup_n_u16(0)));
            let packed = vget_lane_u32(vreinterpret_u32_u8(bytes), 0);
            std::ptr::write_unaligned(out.as_mut_ptr().add(offset) as *mut u32, packed);
        }
        offset += 4;
    }

    for i in offset..w {
        let ix = (xs[i] >> 16) as usize;
        let iy = (ys[i] >> 16) as usize;
        let fx = (xs[i] >> 8) & 255;
        let fy = (ys[i] >> 8) & 255;
        let base = iy * stride + ix;
        out[i] = bilerp_i32(
            i32::from(src[base]),
            i32::from(src[base + 1]),
            i32::from(src[base + stride]),
            i32::from(src[base + stride + 1]),
            fx,
            fy,
        ) as u8;
    }
}

/// Sample `cw <= 8` half-resolution interior 8-bit `(cb, cr)` pairs directly from luma Q16
/// midpoint coordinates `(mx, my)` into packed `u8` arrays (`FastRealtime` path).
#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_uv_halfres_interior_u8(
    sources: FastSourcePlanes<'_>,
    stream: usize,
    sw: usize,
    mx: &[i32; 8],
    my: &[i32; 8],
    cw: usize,
    u_out: &mut [u8; 8],
    v_out: &mut [u8; 8],
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && cw == 8 {
        match sources {
            FastSourcePlanes::Nv12(p) => {
                // SAFETY: `use_avx2` verified, `cw == 8`, and caller proved interior chroma bounds.
                unsafe {
                    sample_nv12_uv_halfres_avx2(
                        p[stream].uv,
                        p[stream].uv_stride,
                        mx,
                        my,
                        u_out,
                        v_out,
                    );
                }
                return;
            }
            FastSourcePlanes::Yuv420p(p) => {
                // SAFETY: `use_avx2` verified, `cw == 8`, and caller proved interior chroma bounds.
                unsafe {
                    sample_plane_halfres_avx2(p[stream].u, sw / 2, mx, my, u_out);
                    sample_plane_halfres_avx2(p[stream].v, sw / 2, mx, my, v_out);
                }
                return;
            }
            FastSourcePlanes::P010(_) => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;

    #[cfg(target_arch = "aarch64")]
    if cw >= 4 {
        match sources {
            FastSourcePlanes::Nv12(p) => {
                // SAFETY: NEON is mandatory on aarch64 and caller proved interior chroma bounds
                // for `0..cw` (`cw <= 8`).
                unsafe {
                    sample_nv12_uv_halfres_neon(
                        p[stream].uv,
                        p[stream].uv_stride,
                        mx,
                        my,
                        cw,
                        u_out,
                        v_out,
                    );
                }
                return;
            }
            FastSourcePlanes::Yuv420p(p) => {
                // SAFETY: NEON is mandatory on aarch64 and caller proved interior chroma bounds
                // for `0..cw` (`cw <= 8`).
                unsafe {
                    sample_plane_halfres_neon(p[stream].u, sw / 2, mx, my, cw, u_out);
                    sample_plane_halfres_neon(p[stream].v, sw / 2, mx, my, cw, v_out);
                }
                return;
            }
            FastSourcePlanes::P010(_) => {}
        }
    }

    for k in 0..cw {
        let cx = (mx[k] >> 1) - 16384;
        let cy = (my[k] >> 1) - 16384;
        let (cb, cr) = sources.sample_uv_interior(stream, sw, cx, cy);
        u_out[k] = cb as u8;
        v_out[k] = cr as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sample_plane_halfres_avx2(
    src: &[u8],
    stride: usize,
    mx: &[i32; 8],
    my: &[i32; 8],
    out: &mut [u8; 8],
) {
    use std::arch::x86_64::*;

    let src_ptr = src.as_ptr();
    let mask_ff = _mm256_set1_epi32(255);
    let round_half = _mm256_set1_epi32(32768);
    let c16384 = _mm256_set1_epi32(16384);

    let mut top_pairs = [0i32; 8];
    let mut bot_pairs = [0i32; 8];
    for k in 0..8 {
        let cx = (mx[k] >> 1) - 16384;
        let cy = (my[k] >> 1) - 16384;
        let base = (cy >> 16) as usize * stride + (cx >> 16) as usize;
        // SAFETY: interior chroma proof guarantees `base + 1 < src.len()` and `base + stride + 1 < src.len()`.
        unsafe {
            top_pairs[k] = i32::from(std::ptr::read_unaligned(src_ptr.add(base) as *const u16));
            bot_pairs[k] = i32::from(std::ptr::read_unaligned(
                src_ptr.add(base + stride) as *const u16
            ));
        }
    }
    unsafe {
        let xv = _mm256_loadu_si256(mx.as_ptr() as *const __m256i);
        let yv = _mm256_loadu_si256(my.as_ptr() as *const __m256i);
        let cxv = _mm256_sub_epi32(_mm256_srai_epi32(xv, 1), c16384);
        let cyv = _mm256_sub_epi32(_mm256_srai_epi32(yv, 1), c16384);
        let fx = _mm256_and_si256(_mm256_srli_epi32(cxv, 8), mask_ff);
        let fy = _mm256_and_si256(_mm256_srli_epi32(cyv, 8), mask_ff);

        let tp = _mm256_loadu_si256(top_pairs.as_ptr() as *const __m256i);
        let bp = _mm256_loadu_si256(bot_pairs.as_ptr() as *const __m256i);
        let a = _mm256_and_si256(tp, mask_ff);
        let b = _mm256_srli_epi32(tp, 8);
        let c = _mm256_and_si256(bp, mask_ff);
        let d = _mm256_srli_epi32(bp, 8);

        let top = _mm256_add_epi32(
            _mm256_slli_epi32(a, 8),
            _mm256_mullo_epi32(_mm256_sub_epi32(b, a), fx),
        );
        let bot = _mm256_add_epi32(
            _mm256_slli_epi32(c, 8),
            _mm256_mullo_epi32(_mm256_sub_epi32(d, c), fx),
        );
        let sum = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_slli_epi32(top, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(bot, top), fy),
            ),
            round_half,
        );
        let vals = _mm256_srli_epi32(sum, 16);
        let p16 = _mm256_packus_epi32(vals, vals);
        let p16 = _mm256_permute4x64_epi64(p16, 0xD8);
        let p8 = _mm256_packus_epi16(p16, p16);
        _mm_storel_epi64(out.as_mut_ptr() as *mut __m128i, _mm256_castsi256_si128(p8));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sample_nv12_uv_halfres_avx2(
    uv: &[u8],
    stride: usize,
    mx: &[i32; 8],
    my: &[i32; 8],
    u_out: &mut [u8; 8],
    v_out: &mut [u8; 8],
) {
    use std::arch::x86_64::*;

    let ptr = uv.as_ptr();
    let mask_ff = _mm256_set1_epi32(255);
    let round_half = _mm256_set1_epi32(32768);
    let c16384 = _mm256_set1_epi32(16384);

    let mut t_quads = [0i32; 8];
    let mut b_quads = [0i32; 8];
    for k in 0..8 {
        let cx = (mx[k] >> 1) - 16384;
        let cy = (my[k] >> 1) - 16384;
        let base = (cy >> 16) as usize * stride + (cx >> 16) as usize * 2;
        // SAFETY: interior chroma proof guarantees `base + 3 < uv.len()` and `base + stride + 3 < uv.len()`.
        unsafe {
            t_quads[k] = std::ptr::read_unaligned(ptr.add(base) as *const i32);
            b_quads[k] = std::ptr::read_unaligned(ptr.add(base + stride) as *const i32);
        }
    }
    unsafe {
        let xv = _mm256_loadu_si256(mx.as_ptr() as *const __m256i);
        let yv = _mm256_loadu_si256(my.as_ptr() as *const __m256i);
        let cxv = _mm256_sub_epi32(_mm256_srai_epi32(xv, 1), c16384);
        let cyv = _mm256_sub_epi32(_mm256_srai_epi32(yv, 1), c16384);
        let fx = _mm256_and_si256(_mm256_srli_epi32(cxv, 8), mask_ff);
        let fy = _mm256_and_si256(_mm256_srli_epi32(cyv, 8), mask_ff);
        let tq = _mm256_loadu_si256(t_quads.as_ptr() as *const __m256i);
        let bq = _mm256_loadu_si256(b_quads.as_ptr() as *const __m256i);

        // Cb channel (bytes 0 and 2)
        let ua = _mm256_and_si256(tq, mask_ff);
        let ub = _mm256_and_si256(_mm256_srli_epi32(tq, 16), mask_ff);
        let uc = _mm256_and_si256(bq, mask_ff);
        let ud = _mm256_and_si256(_mm256_srli_epi32(bq, 16), mask_ff);
        let utop = _mm256_add_epi32(
            _mm256_slli_epi32(ua, 8),
            _mm256_mullo_epi32(_mm256_sub_epi32(ub, ua), fx),
        );
        let ubot = _mm256_add_epi32(
            _mm256_slli_epi32(uc, 8),
            _mm256_mullo_epi32(_mm256_sub_epi32(ud, uc), fx),
        );
        let usum = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_slli_epi32(utop, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(ubot, utop), fy),
            ),
            round_half,
        );
        let uvals = _mm256_srli_epi32(usum, 16);
        let up16 = _mm256_packus_epi32(uvals, uvals);
        let up16 = _mm256_permute4x64_epi64(up16, 0xD8);
        let up8 = _mm256_packus_epi16(up16, up16);
        _mm_storel_epi64(
            u_out.as_mut_ptr() as *mut __m128i,
            _mm256_castsi256_si128(up8),
        );

        // Cr channel (bytes 1 and 3)
        let va = _mm256_and_si256(_mm256_srli_epi32(tq, 8), mask_ff);
        let vb = _mm256_srli_epi32(tq, 24);
        let vc = _mm256_and_si256(_mm256_srli_epi32(bq, 8), mask_ff);
        let vd = _mm256_srli_epi32(bq, 24);
        let vtop = _mm256_add_epi32(
            _mm256_slli_epi32(va, 8),
            _mm256_mullo_epi32(_mm256_sub_epi32(vb, va), fx),
        );
        let vbot = _mm256_add_epi32(
            _mm256_slli_epi32(vc, 8),
            _mm256_mullo_epi32(_mm256_sub_epi32(vd, vc), fx),
        );
        let vsum = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_slli_epi32(vtop, 8),
                _mm256_mullo_epi32(_mm256_sub_epi32(vbot, vtop), fy),
            ),
            round_half,
        );
        let vvals = _mm256_srli_epi32(vsum, 16);
        let vp16 = _mm256_packus_epi32(vvals, vvals);
        let vp16 = _mm256_permute4x64_epi64(vp16, 0xD8);
        let vp8 = _mm256_packus_epi16(vp16, vp16);
        _mm_storel_epi64(
            v_out.as_mut_ptr() as *mut __m128i,
            _mm256_castsi256_si128(vp8),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sample_plane_halfres_neon(
    src: &[u8],
    stride: usize,
    mx: &[i32; 8],
    my: &[i32; 8],
    cw: usize,
    out: &mut [u8; 8],
) {
    use std::arch::aarch64::*;

    let src_ptr = src.as_ptr();
    let round_half = vdupq_n_s32(32768);
    let mask_ff = vdupq_n_s32(255);
    let c16384 = vdupq_n_s32(16384);
    let mut offset = 0usize;
    while offset + 4 <= cw {
        let mut tp_arr = [0i32; 4];
        let mut bp_arr = [0i32; 4];
        for k in 0..4 {
            let cx = (mx[offset + k] >> 1) - 16384;
            let cy = (my[offset + k] >> 1) - 16384;
            let base = (cy >> 16) as usize * stride + (cx >> 16) as usize;
            // SAFETY: interior chroma proof guarantees `base + 1 < src.len()` and `base + stride + 1 < src.len()`.
            unsafe {
                tp_arr[k] = i32::from(std::ptr::read_unaligned(src_ptr.add(base) as *const u16));
                bp_arr[k] = i32::from(std::ptr::read_unaligned(
                    src_ptr.add(base + stride) as *const u16
                ));
            }
        }
        unsafe {
            let xv = vld1q_s32(mx.as_ptr().add(offset));
            let yv = vld1q_s32(my.as_ptr().add(offset));
            let cxv = vsubq_s32(vshrq_n_s32(xv, 1), c16384);
            let cyv = vsubq_s32(vshrq_n_s32(yv, 1), c16384);
            let fx = vandq_s32(vshrq_n_s32(cxv, 8), mask_ff);
            let fy = vandq_s32(vshrq_n_s32(cyv, 8), mask_ff);

            let tp = vld1q_s32(tp_arr.as_ptr());
            let bp = vld1q_s32(bp_arr.as_ptr());
            let a = vandq_s32(tp, mask_ff);
            let b = vshrq_n_s32(tp, 8);
            let c = vandq_s32(bp, mask_ff);
            let d = vshrq_n_s32(bp, 8);

            let top = vmlaq_s32(vshlq_n_s32(a, 8), vsubq_s32(b, a), fx);
            let bot = vmlaq_s32(vshlq_n_s32(c, 8), vsubq_s32(d, c), fx);
            let sum = vaddq_s32(
                vmlaq_s32(vshlq_n_s32(top, 8), vsubq_s32(bot, top), fy),
                round_half,
            );
            let vals = vshrq_n_s32(sum, 16);
            let half = vreinterpret_u16_s16(vmovn_s32(vals));
            let bytes = vmovn_u16(vcombine_u16(half, vdup_n_u16(0)));
            let packed = vget_lane_u32(vreinterpret_u32_u8(bytes), 0);
            std::ptr::write_unaligned(out.as_mut_ptr().add(offset) as *mut u32, packed);
        }
        offset += 4;
    }
    for k in offset..cw {
        let cx = (mx[k] >> 1) - 16384;
        let cy = (my[k] >> 1) - 16384;
        let base = (cy >> 16) as usize * stride + (cx >> 16) as usize;
        out[k] = bilerp_i32(
            i32::from(src[base]),
            i32::from(src[base + 1]),
            i32::from(src[base + stride]),
            i32::from(src[base + stride + 1]),
            (cx >> 8) & 255,
            (cy >> 8) & 255,
        ) as u8;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sample_nv12_uv_halfres_neon(
    uv: &[u8],
    stride: usize,
    mx: &[i32; 8],
    my: &[i32; 8],
    cw: usize,
    u_out: &mut [u8; 8],
    v_out: &mut [u8; 8],
) {
    use std::arch::aarch64::*;

    let ptr = uv.as_ptr();
    let round_half = vdupq_n_s32(32768);
    let mask_ff = vdupq_n_s32(255);
    let c16384 = vdupq_n_s32(16384);
    let mut offset = 0usize;
    while offset + 4 <= cw {
        let mut tq_arr = [0u32; 4];
        let mut bq_arr = [0u32; 4];
        for k in 0..4 {
            let cx = (mx[offset + k] >> 1) - 16384;
            let cy = (my[offset + k] >> 1) - 16384;
            let base = (cy >> 16) as usize * stride + (cx >> 16) as usize * 2;
            // SAFETY: interior chroma proof guarantees `base + 3 < uv.len()` and `base + stride + 3 < uv.len()`.
            unsafe {
                tq_arr[k] = std::ptr::read_unaligned(ptr.add(base) as *const u32);
                bq_arr[k] = std::ptr::read_unaligned(ptr.add(base + stride) as *const u32);
            }
        }
        unsafe {
            let xv = vld1q_s32(mx.as_ptr().add(offset));
            let yv = vld1q_s32(my.as_ptr().add(offset));
            let cxv = vsubq_s32(vshrq_n_s32(xv, 1), c16384);
            let cyv = vsubq_s32(vshrq_n_s32(yv, 1), c16384);
            let fx = vandq_s32(vshrq_n_s32(cxv, 8), mask_ff);
            let fy = vandq_s32(vshrq_n_s32(cyv, 8), mask_ff);
            let tq = vld1q_u32(tq_arr.as_ptr());
            let bq = vld1q_u32(bq_arr.as_ptr());

            let ua = vandq_s32(vreinterpretq_s32_u32(tq), mask_ff);
            let ub = vandq_s32(vreinterpretq_s32_u32(vshrq_n_u32(tq, 16)), mask_ff);
            let uc = vandq_s32(vreinterpretq_s32_u32(bq), mask_ff);
            let ud = vandq_s32(vreinterpretq_s32_u32(vshrq_n_u32(bq, 16)), mask_ff);
            let utop = vmlaq_s32(vshlq_n_s32(ua, 8), vsubq_s32(ub, ua), fx);
            let ubot = vmlaq_s32(vshlq_n_s32(uc, 8), vsubq_s32(ud, uc), fx);
            let usum = vaddq_s32(
                vmlaq_s32(vshlq_n_s32(utop, 8), vsubq_s32(ubot, utop), fy),
                round_half,
            );
            let uvals = vshrq_n_s32(usum, 16);
            let uhalf = vreinterpret_u16_s16(vmovn_s32(uvals));
            let ubytes = vmovn_u16(vcombine_u16(uhalf, vdup_n_u16(0)));
            let upacked = vget_lane_u32(vreinterpret_u32_u8(ubytes), 0);
            std::ptr::write_unaligned(u_out.as_mut_ptr().add(offset) as *mut u32, upacked);

            let va = vandq_s32(vreinterpretq_s32_u32(vshrq_n_u32(tq, 8)), mask_ff);
            let vb = vreinterpretq_s32_u32(vshrq_n_u32(tq, 24));
            let vc = vandq_s32(vreinterpretq_s32_u32(vshrq_n_u32(bq, 8)), mask_ff);
            let vd = vreinterpretq_s32_u32(vshrq_n_u32(bq, 24));
            let vtop = vmlaq_s32(vshlq_n_s32(va, 8), vsubq_s32(vb, va), fx);
            let vbot = vmlaq_s32(vshlq_n_s32(vc, 8), vsubq_s32(vd, vc), fx);
            let vsum = vaddq_s32(
                vmlaq_s32(vshlq_n_s32(vtop, 8), vsubq_s32(vbot, vtop), fy),
                round_half,
            );
            let vvals = vshrq_n_s32(vsum, 16);
            let vhalf = vreinterpret_u16_s16(vmovn_s32(vvals));
            let vbytes = vmovn_u16(vcombine_u16(vhalf, vdup_n_u16(0)));
            let vpacked = vget_lane_u32(vreinterpret_u32_u8(vbytes), 0);
            std::ptr::write_unaligned(v_out.as_mut_ptr().add(offset) as *mut u32, vpacked);
        }
        offset += 4;
    }
    for k in offset..cw {
        let cx = (mx[k] >> 1) - 16384;
        let cy = (my[k] >> 1) - 16384;
        let base = (cy >> 16) as usize * stride + (cx >> 16) as usize * 2;
        let fx = (cx >> 8) & 255;
        let fy = (cy >> 8) & 255;
        u_out[k] = bilerp_i32(
            i32::from(uv[base]),
            i32::from(uv[base + 2]),
            i32::from(uv[base + stride]),
            i32::from(uv[base + stride + 2]),
            fx,
            fy,
        ) as u8;
        v_out[k] = bilerp_i32(
            i32::from(uv[base + 1]),
            i32::from(uv[base + 3]),
            i32::from(uv[base + stride + 1]),
            i32::from(uv[base + stride + 3]),
            fx,
            fy,
        ) as u8;
    }
}
