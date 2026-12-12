//! Float CPU gather and composite.
//!
//! Direct per-pixel spherical gather for both [`CameraRig`](crate::projection::CameraRig)
//! and mono [`SphericalMap`](crate::projection::SphericalMap) inputs against any output
//! `SphericalMap` (`Perspective`, `Panini`, `Equirectangular`, `Cylinder`).

use crate::calibration::Calibration;
use crate::geometry::RenderPose;
use crate::projection::SphericalMap;
use crate::render::color::{YuvColor, YuvToRgb};
use crate::render::planes::{Nv12Planes, Yuv420pPlanes};
use crate::render::viewport::ViewportSize;

use super::executor::StitchError;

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
    layout: &crate::source::StreamLayout,
    calib: &Calibration,
    viewport_size: &ViewportSize,
    pose: RenderPose,
    color: YuvColor,
) -> Result<Vec<u8>, StitchError> {
    stitch_chart_rgba(
        planes,
        layout,
        calib,
        viewport_size,
        SphericalMap::Perspective(pose),
        color,
    )
}

/// Render one tightly packed NV12 frame per physical stream through any [`SphericalMap`].
pub(crate) fn stitch_chart_rgba(
    planes: &[Nv12Planes<'_>],
    layout: &crate::source::StreamLayout,
    calib: &Calibration,
    viewport_size: &ViewportSize,
    chart: SphericalMap,
    color: YuvColor,
) -> Result<Vec<u8>, StitchError> {
    chart
        .validate()
        .map_err(|e| StitchError::InvalidConfig(e.to_string()))?;
    layout
        .validate(calib.projection.camera_count(), true)
        .map_err(StitchError::InvalidConfig)?;
    check_stream_count(layout, planes.len())?;
    for (p, &(cw, ch)) in planes.iter().zip(&layout.stream_sizes) {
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
        .zip(&layout.stream_sizes)
        .map(|(p, &(cw, ch))| move |u, v| sample_nv12(p, cw, ch, u, v, conversion))
        .collect();
    Ok(stitch_with_chart(
        calib,
        viewport_size,
        chart,
        layout,
        &samplers,
    ))
}

/// Render one tightly packed YUV420P frame per physical stream into opaque RGBA on the CPU.
///
/// Identical to [`stitch_rgba`] except for separate Y, U and V planes.
pub(crate) fn stitch_rgba_yuv420p(
    planes: &[Yuv420pPlanes<'_>],
    layout: &crate::source::StreamLayout,
    calib: &Calibration,
    viewport_size: &ViewportSize,
    pose: RenderPose,
    color: YuvColor,
) -> Result<Vec<u8>, StitchError> {
    stitch_chart_rgba_yuv420p(
        planes,
        layout,
        calib,
        viewport_size,
        SphericalMap::Perspective(pose),
        color,
    )
}

/// Render one tightly packed YUV420P frame per physical stream through any [`SphericalMap`].
pub(crate) fn stitch_chart_rgba_yuv420p(
    planes: &[Yuv420pPlanes<'_>],
    layout: &crate::source::StreamLayout,
    calib: &Calibration,
    viewport_size: &ViewportSize,
    chart: SphericalMap,
    color: YuvColor,
) -> Result<Vec<u8>, StitchError> {
    chart
        .validate()
        .map_err(|e| StitchError::InvalidConfig(e.to_string()))?;
    layout
        .validate(calib.projection.camera_count(), true)
        .map_err(StitchError::InvalidConfig)?;
    check_stream_count(layout, planes.len())?;
    for (p, &(cw, ch)) in planes.iter().zip(&layout.stream_sizes) {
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
        .zip(&layout.stream_sizes)
        .map(|(p, &(cw, ch))| move |u, v| sample_yuv420p(p, cw, ch, u, v, conversion))
        .collect();
    Ok(stitch_with_chart(
        calib,
        viewport_size,
        chart,
        layout,
        &samplers,
    ))
}

/// The supplied frame count must match the physical stream count declared by `layout`.
fn check_stream_count(
    layout: &crate::source::StreamLayout,
    planes: usize,
) -> Result<(), StitchError> {
    let expected = layout.stream_count();
    if planes != expected {
        return Err(StitchError::InvalidConfig(format!(
            "stream layout expects {expected} physical stream(s) but {planes} frame(s) were supplied",
        )));
    }
    Ok(())
}

/// Format-agnostic gather driven by any output [`SphericalMap`].
fn stitch_with_chart(
    calib: &Calibration,
    viewport_size: &ViewportSize,
    chart: SphericalMap,
    layout: &crate::source::StreamLayout,
    samplers: &[impl Fn(f64, f64) -> [f64; 3]],
) -> Vec<u8> {
    if let crate::calibration::Projection::CameraRig(rig) = &calib.projection {
        return stitch_camera_rig_rgba(rig, calib, viewport_size, chart, layout, samplers);
    }
    let in_map = calib
        .projection
        .mono_map()
        .expect("non-rig projection is mono");
    stitch_mono_rgba(in_map, calib, viewport_size, chart, layout, samplers)
}

/// Direct `PreparedMap` + `PreparedRig` gather path for `CameraRig` calibrations.
///
/// Evaluates `ndc_to_ray` and `PreparedRig::eval_ray` once per output pixel (instead of
/// per-camera × 3 derivative probes) and projects only the active camera(s) for RGSS
/// footprint derivatives.
fn stitch_camera_rig_rgba(
    rig: &crate::projection::CameraRig,
    calib: &Calibration,
    viewport_size: &ViewportSize,
    chart: SphericalMap,
    layout: &crate::source::StreamLayout,
    samplers: &[impl Fn(f64, f64) -> [f64; 3]],
) -> Vec<u8> {
    let out_w = viewport_size.width;
    let out_h = viewport_size.height;
    let mut out = vec![0u8; (out_w * out_h * 4) as usize];
    let Some(prep_chart) = chart.prepare(f64::from(out_w) / f64::from(out_h)) else {
        for chunk in out.chunks_exact_mut(4) {
            chunk[3] = 255;
        }
        return out;
    };
    let prep_rig = rig.prepare(&calib.lenses, &calib.framing);
    let cam_clamps: Vec<[f64; 4]> = layout
        .cameras
        .iter()
        .map(|binding| binding.uv_clamp_f64(layout.stream_sizes[binding.stream]))
        .collect();

    let dx_ndc = 2.0 / f64::from(out_w);
    let dy_ndc = -2.0 / f64::from(out_h);

    let sample_cam = |s: crate::projection::camera_rig::RigSample, ndc: [f64; 2]| -> [f64; 3] {
        let binding = layout.cameras[s.camera];
        let disp_size = layout.stream_sizes[binding.stream];
        let uv0 = binding.map_uv(s.uv[0], s.uv[1], disp_size);
        let probe = |step: [f64; 2]| -> (f64, f64) {
            let uv_p = prep_chart
                .ndc_to_ray([ndc[0] + step[0], ndc[1] + step[1]])
                .and_then(|r| prep_rig.project_camera(s.camera, r))
                .map(|uv| binding.map_uv(uv[0], uv[1], disp_size));
            let (du, dv) = if let Some(p) = uv_p {
                (p[0] - uv0[0], p[1] - uv0[1])
            } else if let Some(m) = prep_chart
                .ndc_to_ray([ndc[0] - step[0], ndc[1] - step[1]])
                .and_then(|r| prep_rig.project_camera(s.camera, r))
                .map(|uv| binding.map_uv(uv[0], uv[1], disp_size))
            {
                (uv0[0] - m[0], uv0[1] - m[1])
            } else {
                return (0.0, 0.0);
            };
            (du * 4.0, dv * 4.0)
        };
        let (du_dx, dv_dx) = probe([0.25 * dx_ndc, 0.0]);
        let (du_dy, dv_dy) = probe([0.0, 0.25 * dy_ndc]);
        let (cam_w, cam_h) = disp_size;
        let (w, h) = (f64::from(cam_w), f64::from(cam_h));
        let dx_sq = (du_dx * w).powi(2) + (dv_dx * h).powi(2);
        let dy_sq = (du_dy * w).powi(2) + (dv_dy * h).powi(2);
        let footprint_sq = dx_sq.max(dy_sq);
        let sampler = &samplers[binding.stream];
        if !footprint_sq.is_finite() || footprint_sq <= RGSS_MIN_SQ {
            return sampler(uv0[0], uv0[1]);
        }
        let inv_span = 1.0 / (RGSS_FULL_SQ - RGSS_MIN_SQ);
        let spread_x = ((dx_sq - RGSS_MIN_SQ) * inv_span).clamp(0.0, 1.0);
        let spread_y = ((dy_sq - RGSS_MIN_SQ) * inv_span).clamp(0.0, 1.0);
        let (sdu_dx, sdv_dx) = (du_dx * spread_x, dv_dx * spread_x);
        let (sdu_dy, sdv_dy) = (du_dy * spread_y, dv_dy * spread_y);
        let uv_clamp = cam_clamps[s.camera];
        let mut accum = [0.0f64; 3];
        let mut weight = 0.0f64;
        for (ox, oy) in RGSS_OFFSETS {
            let tu = uv0[0] + ox * sdu_dx + oy * sdu_dy;
            let tv = uv0[1] + ox * sdv_dx + oy * sdv_dy;
            if tu >= uv_clamp[0] && tu <= uv_clamp[2] && tv >= uv_clamp[1] && tv <= uv_clamp[3] {
                let c = sampler(tu, tv);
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
            sampler(uv0[0], uv0[1])
        }
    };

    for py in 0..out_h {
        for px in 0..out_w {
            let ndc = viewport_size.pixel_ndc(px, py);
            let rgb = match prep_chart.ndc_to_ray(ndc).map(|ray| prep_rig.eval_ray(ray)) {
                Some(crate::projection::camera_rig::RigEval::Single(s)) => sample_cam(s, ndc),
                Some(crate::projection::camera_rig::RigEval::Blend { samples, count }) => {
                    let mut acc = [0.0; 3];
                    for &s in &samples[..count] {
                        let c = sample_cam(s, ndc);
                        acc[0] += c[0] * s.weight;
                        acc[1] += c[1] * s.weight;
                        acc[2] += c[2] * s.weight;
                    }
                    acc
                }
                _ => [0.0; 3],
            };
            let i = ((py * out_w + px) * 4) as usize;
            out[i] = to_u8(rgb[0]);
            out[i + 1] = to_u8(rgb[1]);
            out[i + 2] = to_u8(rgb[2]);
            out[i + 3] = 255;
        }
    }
    out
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

/// Direct `PreparedMap` gather path for mono [`SphericalMap`] calibrations
/// (`Panini`, `Equirectangular`, `Cylinder`), matching `mono_surface.wgsl`.
fn stitch_mono_rgba(
    in_map: SphericalMap,
    calib: &Calibration,
    viewport_size: &ViewportSize,
    out_map: SphericalMap,
    layout: &crate::source::StreamLayout,
    samplers: &[impl Fn(f64, f64) -> [f64; 3]],
) -> Vec<u8> {
    let out_w = viewport_size.width;
    let out_h = viewport_size.height;
    let mut out = vec![0u8; (out_w * out_h * 4) as usize];
    let (Some(prep_out), Some(prep_in)) = (
        out_map.prepare(f64::from(out_w) / f64::from(out_h)),
        in_map.prepare(1.0),
    ) else {
        for chunk in out.chunks_exact_mut(4) {
            chunk[3] = 255;
        }
        return out;
    };
    let r_w2s = crate::projection::camera_rig::framing_world_to_rig(&calib.framing);
    let binding = layout.cameras[0];
    let disp_size = layout.stream_sizes[binding.stream];
    let sampler = &samplers[binding.stream];
    let (u_scale, v_scale) = binding.uv_scale_f64(disp_size);
    let uv_clamp = binding.uv_clamp_f64(disp_size);
    let wraps_360 = prep_in.wraps_360();
    let full_width_wrap = wraps_360 && u_scale >= 1.0 - 1e-6;
    let (w, h) = (f64::from(disp_size.0), f64::from(disp_size.1));
    let dx_ndc = 2.0 / f64::from(out_w);
    let dy_ndc = -2.0 / f64::from(out_h);
    let eval_local = |ndc: [f64; 2]| -> Option<[f64; 2]> {
        let ray_w = prep_out.ndc_to_ray(ndc)?;
        prep_in.ray_to_uv(r_w2s * ray_w)
    };

    for py in 0..out_h {
        for px in 0..out_w {
            let ndc = viewport_size.pixel_ndc(px, py);
            let rgb = if let Some(center) = eval_local(ndc) {
                let local_center = [
                    if wraps_360 {
                        center[0].rem_euclid(1.0)
                    } else {
                        center[0]
                    },
                    center[1],
                ];
                let mapped_clamped = binding.map_uv(local_center[0], local_center[1], disp_size);
                let mapped_center = if full_width_wrap {
                    [local_center[0], mapped_clamped[1]]
                } else {
                    mapped_clamped
                };
                // Compute derivatives in tile-local coordinates when `wraps_360` is true so
                // sub-width packed 360° tiles unwrap cleanly across longitude ±π, then scale
                // by `uv_scale` for footprint measurement.
                let deriv = |step: [f64; 2]| -> (f64, f64) {
                    let (du, dv) = if let Some(p) = eval_local([ndc[0] + step[0], ndc[1] + step[1]])
                    {
                        if wraps_360 {
                            let mut du = p[0] - center[0];
                            if du.abs() > 0.5 {
                                du -= du.round();
                            }
                            (du, p[1] - center[1])
                        } else {
                            let mp = binding.map_uv(p[0], p[1], disp_size);
                            (mp[0] - mapped_center[0], mp[1] - mapped_center[1])
                        }
                    } else if let Some(m) = eval_local([ndc[0] - step[0], ndc[1] - step[1]]) {
                        if wraps_360 {
                            let mut du = center[0] - m[0];
                            if du.abs() > 0.5 {
                                du -= du.round();
                            }
                            (du, center[1] - m[1])
                        } else {
                            let mm = binding.map_uv(m[0], m[1], disp_size);
                            (mapped_center[0] - mm[0], mapped_center[1] - mm[1])
                        }
                    } else {
                        return (0.0, 0.0);
                    };
                    (du * 4.0, dv * 4.0)
                };
                let (du_dx, dv_dx) = deriv([0.25 * dx_ndc, 0.0]);
                let (du_dy, dv_dy) = deriv([0.0, 0.25 * dy_ndc]);
                let (du_dx_stream, dv_dx_stream) = if wraps_360 {
                    (du_dx * u_scale, dv_dx * v_scale)
                } else {
                    (du_dx, dv_dx)
                };
                let (du_dy_stream, dv_dy_stream) = if wraps_360 {
                    (du_dy * u_scale, dv_dy * v_scale)
                } else {
                    (du_dy, dv_dy)
                };
                let dx_sq = (du_dx_stream * w).powi(2) + (dv_dx_stream * h).powi(2);
                let dy_sq = (du_dy_stream * w).powi(2) + (dv_dy_stream * h).powi(2);
                let footprint_sq = dx_sq.max(dy_sq);
                if !footprint_sq.is_finite() || footprint_sq <= RGSS_MIN_SQ {
                    sampler(mapped_center[0], mapped_center[1])
                } else {
                    let inv_span = 1.0 / (RGSS_FULL_SQ - RGSS_MIN_SQ);
                    let spread_x = ((dx_sq - RGSS_MIN_SQ) * inv_span).clamp(0.0, 1.0);
                    let spread_y = ((dy_sq - RGSS_MIN_SQ) * inv_span).clamp(0.0, 1.0);
                    let (sdu_dx, sdv_dx) = (du_dx * spread_x, dv_dx * spread_x);
                    let (sdu_dy, sdv_dy) = (du_dy * spread_y, dv_dy * spread_y);
                    let (mut accum, mut weight) = ([0.0f64; 3], 0.0f64);
                    for (ox, oy) in RGSS_OFFSETS {
                        if wraps_360 {
                            let local_u =
                                (local_center[0] + ox * sdu_dx + oy * sdu_dy).rem_euclid(1.0);
                            let tv = mapped_center[1] + (ox * sdv_dx + oy * sdv_dy) * v_scale;
                            if tv >= uv_clamp[1] && tv <= uv_clamp[3] {
                                let tu = if full_width_wrap {
                                    local_u
                                } else {
                                    binding.map_uv(local_u, local_center[1], disp_size)[0]
                                };
                                let c = sampler(tu, tv);
                                accum[0] += c[0];
                                accum[1] += c[1];
                                accum[2] += c[2];
                                weight += 1.0;
                            }
                        } else {
                            let raw_u = mapped_center[0] + ox * sdu_dx + oy * sdu_dy;
                            let tv = mapped_center[1] + ox * sdv_dx + oy * sdv_dy;
                            if raw_u >= uv_clamp[0]
                                && raw_u <= uv_clamp[2]
                                && tv >= uv_clamp[1]
                                && tv <= uv_clamp[3]
                            {
                                let c = sampler(raw_u, tv);
                                accum[0] += c[0];
                                accum[1] += c[1];
                                accum[2] += c[2];
                                weight += 1.0;
                            }
                        }
                    }
                    if weight > 0.0 {
                        let inv = 1.0 / weight;
                        [accum[0] * inv, accum[1] * inv, accum[2] * inv]
                    } else {
                        sampler(mapped_center[0], mapped_center[1])
                    }
                }
            } else {
                [0.0; 3]
            };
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

    #[test]
    fn stacked_frame_packed_camera_rig_renders_both_tiles_without_bleed() {
        use crate::calibration::{Calibration, Framing, Lens};
        use crate::geometry::RenderPose;
        use crate::projection::{CameraRig, SphericalMap};
        use crate::render::viewport::ViewportSize;
        use crate::source::StreamLayout;

        let lens = Lens::fisheye(64, 64, 40.0, 40.0, 32.0, 32.0, [0.0; 4]);
        let rig = CameraRig::dual_yaw(70.0_f64.to_radians(), 0.02);
        let cal = Calibration::new(vec![lens.clone(), lens], rig, Framing::default());
        cal.validate().unwrap();
        let layout = StreamLayout::stacked_grid(64, 64, 2, 1, 2).unwrap();

        // Single 64x128 NV12 stream: top half (Cam 0) bright red-ish luma/chroma, bottom half (Cam 1) dark blue-ish.
        let mut y = vec![0u8; 64 * 128];
        for row in 0..64 {
            for col in 0..64 {
                y[row * 64 + col] = 220;
            }
        }
        for row in 64..128 {
            for col in 0..64 {
                y[row * 64 + col] = 40;
            }
        }
        let mut uv = vec![128u8; 64 * 64];
        for row in 0..32 {
            for col in 0..32 {
                uv[row * 64 + col * 2] = 90;
                uv[row * 64 + col * 2 + 1] = 220;
            }
        }
        for row in 32..64 {
            for col in 0..32 {
                uv[row * 64 + col * 2] = 220;
                uv[row * 64 + col * 2 + 1] = 90;
            }
        }

        let frames = [Nv12Planes { y: &y, uv: &uv }];
        let viewport = ViewportSize {
            width: 64,
            height: 32,
        };
        let rgba = stitch_chart_rgba(
            &frames,
            &layout,
            &cal,
            &viewport,
            SphericalMap::Perspective(RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 50.0,
            }),
            YuvColor::default(),
        )
        .expect("stacked 1-stream 2-cam stitch must succeed");

        let px = |x: usize, row: usize| {
            let i = (row * 64 + x) * 4;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        };
        let left_px = px(8, 16);
        let right_px = px(55, 16);
        // Left side samples top tile (bright red-ish: high R, lower B).
        assert!(left_px[0] > 200 && left_px[2] < 180, "left={left_px:?}");
        // Right side samples bottom tile (dark blue-ish: low R, higher B).
        assert!(right_px[2] > 120 && right_px[0] < 60, "right={right_px:?}");
    }
}
