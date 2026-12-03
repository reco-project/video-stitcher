//! Float CPU gather and composite.
//!
//! The gather loop ([`stitch_with`]) uses calibrated [`SurfaceMap`](super::SurfaceMap)s and pixel-format sampling closures. Geometry and compositing are shared by L-shape and cylinder inputs; only plane validation and sampling differ between NV12 and YUV420P.
//! CPU/GPU agreement is exercised in the executor tests, and `tests/calibrated_mapping.rs` compares external compositing with this path for both projections.

use crate::calibration::Calibration;
use crate::geometry::RenderPose;
use crate::render::color::{YuvColor, YuvToRgb};
use crate::render::planes::{Nv12Planes, Yuv420pPlanes};
use crate::render::viewport::ViewportSize;

use super::executor::StitchError;
use super::{BlendRule, SurfaceMap};

/// Reject degenerate source dimensions that would underflow chroma indexing.
fn check_source_dims(cw: u32, ch: u32) -> Result<(), StitchError> {
    if cw < 2 || ch < 2 || !cw.is_multiple_of(2) || !ch.is_multiple_of(2) {
        return Err(StitchError::InvalidConfig(format!(
            "source dimensions must be positive and even, got {cw}x{ch}"
        )));
    }
    Ok(())
}

/// Reject a plane whose length differs from the configured tightly packed image.
fn check_plane(plane: &[u8], expected: usize) -> Result<(), StitchError> {
    if plane.len() != expected {
        return Err(StitchError::FrameSizeMismatch {
            expected,
            actual: plane.len(),
        });
    }
    Ok(())
}

/// Render one tightly packed NV12 frame per calibrated camera into opaque RGBA on the CPU.
///
/// Inputs use their own `sizes` and the same 8-bit YCbCr interpretation. Output dimensions come from `viewport_size`; `pose` supplies render-space yaw/pitch in radians and vertical FOV in degrees.
/// Returns an error for invalid dimensions, a camera-count mismatch or incorrectly sized planes.
pub(crate) fn stitch_rgba(
    planes: &[Nv12Planes<'_>],
    sizes: &[(u32, u32)],
    calib: &Calibration,
    viewport_size: &ViewportSize,
    pose: RenderPose,
    color: YuvColor,
) -> Result<Vec<u8>, StitchError> {
    check_camera_count(calib, planes.len())?;
    check_camera_count(calib, sizes.len())?;
    for (p, &(cw, ch)) in planes.iter().zip(sizes) {
        check_source_dims(cw, ch)?;
        let (w, h) = (cw as usize, ch as usize);
        check_plane(p.y, w * h)?;
        check_plane(p.uv, w * (h / 2))?;
    }
    let conversion = YuvToRgb::new(YuvColor {
        samples: Default::default(),
        ..color
    });
    let samplers: Vec<_> = planes
        .iter()
        .zip(sizes)
        .map(|(p, &(cw, ch))| move |u, v| sample_nv12(p, cw, ch, u, v, conversion))
        .collect();
    Ok(stitch_with(calib, viewport_size, pose, sizes, &samplers))
}

/// Render one tightly packed YUV420P frame per calibrated camera into opaque RGBA on the CPU.
///
/// Identical to [`stitch_rgba`] except for separate Y, U and V planes.
pub(crate) fn stitch_rgba_yuv420p(
    planes: &[Yuv420pPlanes<'_>],
    sizes: &[(u32, u32)],
    calib: &Calibration,
    viewport_size: &ViewportSize,
    pose: RenderPose,
    color: YuvColor,
) -> Result<Vec<u8>, StitchError> {
    check_camera_count(calib, planes.len())?;
    check_camera_count(calib, sizes.len())?;
    for (p, &(cw, ch)) in planes.iter().zip(sizes) {
        check_source_dims(cw, ch)?;
        let (w, h) = (cw as usize, ch as usize);
        let chroma = (w / 2) * (h / 2);
        check_plane(p.y, w * h)?;
        check_plane(p.u, chroma)?;
        check_plane(p.v, chroma)?;
    }
    let conversion = YuvToRgb::new(YuvColor {
        samples: Default::default(),
        ..color
    });
    let samplers: Vec<_> = planes
        .iter()
        .zip(sizes)
        .map(|(p, &(cw, ch))| move |u, v| sample_yuv420p(p, cw, ch, u, v, conversion))
        .collect();
    Ok(stitch_with(calib, viewport_size, pose, sizes, &samplers))
}

/// The supplied frame count must match the camera count the
/// projection consumes; a mismatch would silently sample the wrong camera.
fn check_camera_count(calib: &Calibration, planes: usize) -> Result<(), StitchError> {
    let projection = calib.projection.geometry();
    if planes != projection.camera_count() {
        return Err(StitchError::InvalidConfig(format!(
            "projection '{}' consumes {} camera(s) but {planes} frame(s) were supplied",
            projection.name(),
            projection.camera_count(),
        )));
    }
    Ok(())
}

/// Format-agnostic gather and composite driven by the projection.
///
/// The surface list comes from [`Calibration::surface_maps`] - this is the
/// L1 dispatch made real. `samplers[i]` maps a normalised camera UV to
/// sRGB-domain RGB for source frame `i`; the loop itself knows nothing
/// about the pixel format.
fn stitch_with(
    calib: &Calibration,
    viewport_size: &ViewportSize,
    pose: RenderPose,
    sizes: &[(u32, u32)],
    samplers: &[impl Fn(f64, f64) -> [f64; 3]],
) -> Vec<u8> {
    let surfaces = calib.surface_maps(viewport_size, pose);
    let sampler_refs: Vec<&dyn Fn(f64, f64) -> [f64; 3]> = samplers
        .iter()
        .map(|s| s as &dyn Fn(f64, f64) -> [f64; 3])
        .collect();
    composite_rgba(
        &surfaces,
        sizes,
        &sampler_refs,
        viewport_size.width,
        viewport_size.height,
    )
}

/// Squared minification range in source texels per output pixel (`1.35^2..2.0^2`).
/// SYNC_WITH: `shaders/video_sampling.wgsl` `RGSS_MIN_SQ` / `RGSS_FULL_SQ`.
const RGSS_MIN_SQ: f64 = 1.8225;
const RGSS_FULL_SQ: f64 = 4.0;

/// Canonical 4-tap rotated-grid supersampling sub-pixel offsets.
/// SYNC_WITH: `shaders/video_sampling.wgsl` `sample_video_aa`.
const RGSS_OFFSETS: [(f64, f64); 4] = [
    (-0.375, -0.125),
    (0.125, -0.375),
    (-0.125, 0.375),
    (0.375, 0.125),
];

/// Adaptive anisotropic 4-tap RGSS matching `video_sampling.wgsl`'s `sample_video_aa`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_surface_aa(
    map: &dyn SurfaceMap,
    sample: &dyn Fn(f64, f64) -> [f64; 3],
    center: crate::stitch::SurfaceUv,
    ndc: [f64; 2],
    dx_ndc: f64,
    dy_ndc: f64,
    (cam_w, cam_h): (u32, u32),
) -> [f64; 3] {
    // Quarter-pixel probes stay strictly inside the pixel cell [px, px+1] x [py, py+1].
    let deriv = |step: [f64; 2]| -> (f64, f64) {
        let (du, dv) = if let Some(p) = map.sample_uv([ndc[0] + step[0], ndc[1] + step[1]]) {
            (p.u - center.u, p.v - center.v)
        } else if let Some(m) = map.sample_uv([ndc[0] - step[0], ndc[1] - step[1]]) {
            (center.u - m.u, center.v - m.v)
        } else {
            return (0.0, 0.0);
        };
        // Unwrap 360-degree cylinder seam jumps across 0/1.
        let du = if du.abs() > 0.5 { du - du.round() } else { du };
        (du * 4.0, dv * 4.0)
    };
    let (du_dx, dv_dx) = deriv([0.25 * dx_ndc, 0.0]);
    let (du_dy, dv_dy) = deriv([0.0, 0.25 * dy_ndc]);
    let (w, h) = (f64::from(cam_w), f64::from(cam_h));
    let dx_sq = (du_dx * w).powi(2) + (dv_dx * h).powi(2);
    let dy_sq = (du_dy * w).powi(2) + (dv_dy * h).powi(2);
    let footprint_sq = dx_sq.max(dy_sq);
    if !footprint_sq.is_finite() || footprint_sq <= RGSS_MIN_SQ {
        return sample(center.u, center.v);
    }

    let inv_span = 1.0 / (RGSS_FULL_SQ - RGSS_MIN_SQ);
    let spread_x = ((dx_sq - RGSS_MIN_SQ) * inv_span).clamp(0.0, 1.0);
    let spread_y = ((dy_sq - RGSS_MIN_SQ) * inv_span).clamp(0.0, 1.0);
    let (sdu_dx, sdv_dx) = (du_dx * spread_x, dv_dx * spread_x);
    let (sdu_dy, sdv_dy) = (du_dy * spread_y, dv_dy * spread_y);

    let mut accum = [0.0f64; 3];
    let mut weight = 0.0f64;
    for (ox, oy) in RGSS_OFFSETS {
        let tu = center.u + ox * sdu_dx + oy * sdu_dy;
        let tv = center.v + ox * sdv_dx + oy * sdv_dy;
        if (0.0..=1.0).contains(&tu) && (0.0..=1.0).contains(&tv) {
            let c = sample(tu, tv);
            accum[0] += c[0];
            accum[1] += c[1];
            accum[2] += c[2];
            weight += 1.0;
        }
    }
    if weight > 0.0 {
        let inv = 1.0 / weight;
        [accum[0] * inv, accum[1] * inv, accum[2] * inv]
    } else {
        sample(center.u, center.v)
    }
}

/// Composite an ordered surface list into an opaque RGBA buffer.
///
/// Surface `i` samples source `i` through `samplers[i]`. Surfaces apply in
/// order: the first covered surface lays the base, later ones blend over it
/// per their [`BlendRule`]. This is the projection-agnostic core the
/// N-surface projections (mono cylinder next) drive.
fn composite_rgba(
    surfaces: &[(Box<dyn SurfaceMap>, BlendRule)],
    sizes: &[(u32, u32)],
    samplers: &[&dyn Fn(f64, f64) -> [f64; 3]],
    out_w: u32,
    out_h: u32,
) -> Vec<u8> {
    // A real assert (not debug): a length mismatch would make the zip
    // silently truncate in release and composite a wrong image with no
    // error. Once per frame, so the check is free next to the per-pixel
    // work.
    assert_eq!(
        surfaces.len(),
        samplers.len(),
        "projection emitted {} surfaces but the kernel supplied {} samplers",
        surfaces.len(),
        samplers.len()
    );
    assert_eq!(
        surfaces.len(),
        sizes.len(),
        "projection emitted {} surfaces but the kernel supplied {} sizes",
        surfaces.len(),
        sizes.len()
    );
    let mut out = vec![0u8; (out_w * out_h * 4) as usize];
    let viewport_size = ViewportSize {
        width: out_w,
        height: out_h,
    };
    let dx_ndc = 2.0 / f64::from(out_w);
    let dy_ndc = -2.0 / f64::from(out_h);
    for py in 0..out_h {
        for px in 0..out_w {
            let mut rgb = [0.0f64; 3];
            let mut covered = false;
            let ndc = viewport_size.pixel_ndc(px, py);
            for (((map, rule), &size), &sample) in surfaces.iter().zip(sizes).zip(samplers) {
                if let Some(s) = map.sample_uv(ndc) {
                    if !covered {
                        rgb = sample_surface_aa(map.as_ref(), sample, s, ndc, dx_ndc, dy_ndc, size);
                        covered = true;
                    } else {
                        let alpha = rule.alpha(s.edge);
                        if alpha > 0.0 {
                            let src = sample_surface_aa(
                                map.as_ref(),
                                sample,
                                s,
                                ndc,
                                dx_ndc,
                                dy_ndc,
                                size,
                            );
                            rgb = [
                                rgb[0] + (src[0] - rgb[0]) * alpha,
                                rgb[1] + (src[1] - rgb[1]) * alpha,
                                rgb[2] + (src[2] - rgb[2]) * alpha,
                            ];
                        }
                    }
                }
            }
            let i = ((py * out_w + px) * 4) as usize;
            out[i] = to_u8(rgb[0]);
            out[i + 1] = to_u8(rgb[1]);
            out[i + 2] = to_u8(rgb[2]);
            out[i + 3] = 255;
        }
    }
    out
}

/// Sample an NV12 frame at normalised UV (bilinear Y + interleaved chroma).
#[inline]
fn sample_nv12(
    planes: &Nv12Planes,
    cam_w: u32,
    cam_h: u32,
    u: f64,
    v: f64,
    conversion: YuvToRgb,
) -> [f64; 3] {
    let (w, h) = (cam_w as usize, cam_h as usize);
    let (cw, ch) = (w / 2, h / 2);
    let y_raw = bilinear_u8(planes.y, w, h, u * w as f64 - 0.5, v * h as f64 - 0.5) / 255.0;
    let (u_raw, v_raw) = bilinear_chroma(
        planes.uv,
        w,
        cw,
        ch,
        u * cw as f64 - 0.5,
        v * ch as f64 - 0.5,
    );
    conversion.convert(y_raw, u_raw / 255.0, v_raw / 255.0)
}

/// Sample a YUV420p frame at normalised UV (bilinear Y + separate U, V planes).
#[inline]
fn sample_yuv420p(
    planes: &Yuv420pPlanes,
    cam_w: u32,
    cam_h: u32,
    u: f64,
    v: f64,
    conversion: YuvToRgb,
) -> [f64; 3] {
    let (w, h) = (cam_w as usize, cam_h as usize);
    let (cw, ch) = (w / 2, h / 2);
    let y_raw = bilinear_u8(planes.y, w, h, u * w as f64 - 0.5, v * h as f64 - 0.5) / 255.0;
    let u_raw = bilinear_u8(planes.u, cw, ch, u * cw as f64 - 0.5, v * ch as f64 - 0.5) / 255.0;
    let v_raw = bilinear_u8(planes.v, cw, ch, u * cw as f64 - 0.5, v * ch as f64 - 0.5) / 255.0;
    conversion.convert(y_raw, u_raw, v_raw)
}

/// Bilinear sample of a tightly-packed single-byte plane (row stride = `w`),
/// with clamp-to-edge addressing.
#[inline]
fn bilinear_u8(data: &[u8], w: usize, h: usize, fx: f64, fy: f64) -> f64 {
    let fx = fx.clamp(0.0, (w - 1) as f64);
    let fy = fy.clamp(0.0, (h - 1) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let dx = fx - x0 as f64;
    let dy = fy - y0 as f64;
    let p = |x: usize, y: usize| data[y * w + x] as f64;
    let top = p(x0, y0) * (1.0 - dx) + p(x1, y0) * dx;
    let bot = p(x0, y1) * (1.0 - dx) + p(x1, y1) * dx;
    top * (1.0 - dy) + bot * dy
}

/// Bilinear sample of an interleaved NV12 chroma plane (2 bytes per texel),
/// returning `(U, V)` in raw `[0, 255]` units. Clamp-to-edge addressing.
#[inline]
fn bilinear_chroma(uv: &[u8], stride: usize, cw: usize, ch: usize, fx: f64, fy: f64) -> (f64, f64) {
    let fx = fx.clamp(0.0, (cw - 1) as f64);
    let fy = fy.clamp(0.0, (ch - 1) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(cw - 1);
    let y1 = (y0 + 1).min(ch - 1);
    let dx = fx - x0 as f64;
    let dy = fy - y0 as f64;
    let p = |x: usize, y: usize, off: usize| uv[y * stride + x * 2 + off] as f64;
    let lerp = |off: usize| {
        let top = p(x0, y0, off) * (1.0 - dx) + p(x1, y0, off) * dx;
        let bot = p(x0, y1, off) * (1.0 - dx) + p(x1, y1, off) * dx;
        top * (1.0 - dy) + bot * dy
    };
    (lerp(0), lerp(1))
}

/// Quantise an sRGB-domain channel in `[0, 1]` to a `u8` (round-to-nearest).
/// The GPU's `Rgba8Unorm` unorm rounding is implementation-defined, so this
/// agrees to ~1 LSB rather than bit-exactly.
#[inline]
fn to_u8(v: f64) -> u8 {
    (v * 255.0).round().clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothstep_endpoints_and_midpoint() {
        use crate::stitch::smoothstep;
        assert_eq!(smoothstep(0.0, 1.0, -1.0), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 2.0), 1.0);
        assert!((smoothstep(0.0, 1.0, 0.5) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn to_u8_rounds_and_clamps() {
        assert_eq!(to_u8(0.0), 0);
        assert_eq!(to_u8(1.0), 255);
        assert_eq!(to_u8(0.5), 128); // 127.5 rounds to 128
        assert_eq!(to_u8(2.0), 255);
    }

    #[test]
    fn bilinear_flat_plane_is_constant() {
        let data = vec![200u8; 16 * 16];
        let s = bilinear_u8(&data, 16, 16, 3.3, 7.8);
        assert!((s - 200.0).abs() < 1e-9);
    }

    #[test]
    fn nv12_and_yuv420p_agree_on_coloured_gradients() {
        let y: Vec<u8> = (0..8 * 8).map(|i| 16 + i * 3).collect();
        let u: Vec<u8> = (0..4 * 4).map(|i| 20 + i * 10).collect();
        let v: Vec<u8> = (0..4 * 4).map(|i| 230 - i * 9).collect();
        let nv12_uv: Vec<u8> = u.iter().zip(&v).flat_map(|(&u, &v)| [u, v]).collect();
        let nv = Nv12Planes {
            y: &y,
            uv: &nv12_uv,
        };
        let yuv = Yuv420pPlanes {
            y: &y,
            u: &u,
            v: &v,
        };
        for full_range in [false, true] {
            let conversion = YuvToRgb::new(YuvColor {
                full_range,
                ..Default::default()
            });
            for x in [0.0, 0.13, 0.5, 0.81, 1.0] {
                for y in [0.0, 0.19, 0.5, 0.93, 1.0] {
                    let a = sample_nv12(&nv, 8, 8, x, y, conversion);
                    let b = sample_yuv420p(&yuv, 8, 8, x, y, conversion);
                    for k in 0..3 {
                        assert!(
                            (a[k] - b[k]).abs() < 1e-9,
                            "full_range={full_range} ({x}, {y}) channel {k}: {} vs {}",
                            a[k],
                            b[k]
                        );
                    }
                }
            }
        }
    }

    struct FixedSurface {
        samples: Vec<Option<crate::stitch::SurfaceUv>>,
        width: u32,
    }

    impl SurfaceMap for FixedSurface {
        fn sample_uv(&self, [ndc_x, _]: [f64; 2]) -> Option<crate::stitch::SurfaceUv> {
            let px = (((ndc_x + 1.0) * 0.5) * f64::from(self.width)).floor() as usize;
            self.samples[px]
        }

        fn covers_ndc(&self, _min: [f64; 2], _max: [f64; 2], _rotation_bound: f64) -> bool {
            false
        }
    }

    #[test]
    fn composite_rgba_preserves_single_source_and_blends_overlap() {
        use crate::stitch::SurfaceUv;

        let uv = |edge| {
            Some(SurfaceUv {
                u: 0.5,
                v: 0.5,
                edge,
            })
        };
        // 8 pixels covering every state:
        // 0: neither valid -> uncovered black
        // 1: left-only -> full left
        // 2: right-only, edge < 0 (nominal alpha = 0) -> full right
        // 3: right-only, edge = 0 (nominal alpha = 0) -> full right
        // 4: right-only, edge = 0.1 (nominal alpha = 0.5) -> full right
        // 5: both valid, edge = 0.0 (alpha = 0) -> full left
        // 6: both valid, edge = 0.1 (alpha = 0.5) -> 50/50 blend
        // 7: both valid, edge = 0.2 (alpha = 1.0) -> full right
        let left = FixedSurface {
            width: 8,
            samples: vec![None, uv(0.5), None, None, None, uv(0.5), uv(0.5), uv(0.5)],
        };
        let right = FixedSurface {
            width: 8,
            samples: vec![
                None,
                None,
                uv(-0.1),
                uv(0.0),
                uv(0.1),
                uv(0.0),
                uv(0.1),
                uv(0.2),
            ],
        };
        let surfaces: Vec<(Box<dyn SurfaceMap>, BlendRule)> = vec![
            (Box::new(left), BlendRule::Opaque),
            (
                Box::new(right),
                BlendRule::Smoothstep {
                    width: 0.2,
                    offset: 0.0,
                },
            ),
        ];
        let left_sampler = |_: f64, _: f64| [0.2, 0.4, 0.8];
        let right_sampler = |_: f64, _: f64| [1.0, 0.6, 0.0];
        let samplers: Vec<&dyn Fn(f64, f64) -> [f64; 3]> = vec![&left_sampler, &right_sampler];

        let out = composite_rgba(&surfaces, &[(8, 8); 2], &samplers, 8, 1);
        let px = |i: usize| [out[i * 4], out[i * 4 + 1], out[i * 4 + 2], out[i * 4 + 3]];

        let left_rgb = [to_u8(0.2), to_u8(0.4), to_u8(0.8), 255];
        let right_rgb = [to_u8(1.0), to_u8(0.6), to_u8(0.0), 255];
        let mid_rgb = [to_u8(0.6), to_u8(0.5), to_u8(0.4), 255];

        assert_eq!(px(0), [0, 0, 0, 255], "neither valid must stay uncovered");
        assert_eq!(px(1), left_rgb, "left-only must be opaque left");
        assert_eq!(
            px(2),
            right_rgb,
            "right-only with edge < 0 must be opaque right"
        );
        assert_eq!(
            px(3),
            right_rgb,
            "right-only with edge = 0 must be opaque right"
        );
        assert_eq!(
            px(4),
            right_rgb,
            "right-only with fractional weight must be opaque right"
        );
        assert_eq!(px(5), left_rgb, "both valid at alpha=0 must stay left");
        assert_eq!(px(6), mid_rgb, "both valid at alpha=0.5 must blend 50/50");
        assert_eq!(px(7), right_rgb, "both valid at alpha=1 must be right");
    }
}
