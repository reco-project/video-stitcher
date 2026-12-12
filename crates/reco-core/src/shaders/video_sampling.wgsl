// ---- YUV-space color transfer ----
//
// BT.709 RGB<->YUV conversion uses only multiply-add operations (no pow/sqrt).
// The CPU computes per-channel scale+offset from source/target statistics once;
// the shader applies them every pixel with ~18 arithmetic ops total.

fn rgb_to_yuv(rgb: vec3<f32>) -> vec3<f32> {
    // BT.709 full-range RGB [0,1] -> YUV (Y [0,1], U/V [-0.5, 0.5])
    let y = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
    let u = -0.1146 * rgb.r - 0.3854 * rgb.g + 0.5 * rgb.b;
    let v = 0.5 * rgb.r - 0.4542 * rgb.g - 0.0458 * rgb.b;
    return vec3<f32>(y, u, v);
}

fn yuv_to_rgb(yuv: vec3<f32>) -> vec3<f32> {
    // BT.709 YUV -> full-range RGB [0,1]
    let r = yuv.x + 1.5748 * yuv.z;
    let g = yuv.x - 0.1873 * yuv.y - 0.4681 * yuv.z;
    let b = yuv.x + 1.8556 * yuv.y;
    return vec3<f32>(r, g, b);
}

fn apply_color_transfer(rgb: vec3<f32>, scale: vec3<f32>, offset: vec3<f32>) -> vec3<f32> {
    // Skip if identity transform (scale=1, offset=0)
    if all(scale == vec3<f32>(1.0)) && all(offset == vec3<f32>(0.0)) {
        return rgb;
    }
    var yuv = rgb_to_yuv(rgb);
    yuv = yuv * scale + offset;
    return clamp(yuv_to_rgb(yuv), vec3<f32>(0.0), vec3<f32>(1.0));
}

// ---- YUV → RGB conversion ----

// The common SDR pipeline compiles out matrix, range and P010 selection.
override extended_video_color: bool = false;

/// Sample the input planes and return nonlinear R'G'B'.
///
/// Supports three input layouts (selected by `flags.y`):
///   0 = YUV420P: separate R8 textures for Y, U, V (software decode).
///   1 = NV12: R8 Y texture + Rg8 UV texture with interleaved U,V (NVDEC).
///   2 = RGBA: t_y is an `Rgba8Unorm` texture holding packed RGB
///       (source already sRGB-domain, skip YUV conversion).
///
fn orient_uv(uv: vec2<f32>, rot_flag: u32) -> vec2<f32> {
    switch rot_flag {
        case 1u: { return vec2<f32>(1.0 - uv.x, 1.0 - uv.y); }
        case 2u: { return vec2<f32>(uv.y, 1.0 - uv.x); }
        case 3u: { return vec2<f32>(1.0 - uv.y, uv.x); }
        default: { return uv; }
    }
}

fn sample_video(uv: vec2<f32>, flags: vec4<u32>) -> vec4<f32> {
    // Native display rotation, mapped back from displayed to stored UVs.
    let sample_uv = orient_uv(uv, flags.z);

    // RGBA packed path: sample the full RGB triple in one fetch
    // and return without YUV conversion. The upload side is responsible
    // for delivering the triple in (R, G, B) order - swizzling BGRA is
    // handled at upload time so the shader only sees R-in-red.
    if flags.y == 2u {
        let rgba = textureSampleLevel(t_y, s_video, sample_uv, 0.0);
        return vec4<f32>(rgba.rgb, 1.0);
    }

    let y_raw = textureSampleLevel(t_y, s_video, sample_uv, 0.0).r;

    var u_raw: f32;
    var v_raw: f32;

    if flags.y == 1u {
        // NV12: t_u is Rg8Unorm (or Rg16Unorm for 10-bit) with interleaved (U, V)
        let uv_sample = textureSampleLevel(t_u, s_video, sample_uv, 0.0);
        u_raw = uv_sample.r;
        v_raw = uv_sample.g;
    } else {
        // YUV420P: separate R8 textures
        u_raw = textureSampleLevel(t_u, s_video, sample_uv, 0.0).r;
        v_raw = textureSampleLevel(t_v, s_video, sample_uv, 0.0).r;
    }

    if extended_video_color {
        return vec4<f32>(clamp(extended_yuv_to_rgb(vec3(y_raw, u_raw, v_raw), flags.w),
            vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let y = (y_raw - 16.0 / 255.0) * (255.0 / 219.0);
    let cb = (u_raw - 128.0 / 255.0) * (255.0 / 224.0);
    let cr = (v_raw - 128.0 / 255.0) * (255.0 / 224.0);
    let r = y + 1.5748 * cr;
    let g = y - 0.1873 * cb - 0.4681 * cr;
    let b = y + 1.8556 * cb;
    let rgb = clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb, 1.0);
}

// Squared minification range in source texels per output pixel.
// Below RGSS_MIN_SQ (1.35^2): exact single-tap bilinear (preserves crispness
// through mild perspective warps with zero overhead).
// Across [1.35, 2.0]: per-axis tap spread ramps continuously from 0 to 1 so
// anisotropic perspective warps only antialias along the minified axis.
// Above RGSS_FULL_SQ (2.0^2): full canonical 4-tap RGSS.
// SYNC_WITH: stitch/cpu.rs `RGSS_MIN_SQ` / `RGSS_FULL_SQ`.
const RGSS_MIN_SQ: f32 = 1.8225;
const RGSS_FULL_SQ: f32 = 4.0;

/// Sample the input planes with adaptive anisotropic 4-tap rotated-grid
/// supersampling (RGSS), strictly clipping taps to `uv_clamp = [u_min, v_min, u_max, v_max]`
/// so frame-packed tiles and sensor borders never bleed across boundaries.
fn sample_video_aa_clamped(
    uv: vec2<f32>,
    ddx: vec2<f32>,
    ddy: vec2<f32>,
    flags: vec4<u32>,
    uv_clamp: vec4<f32>,
) -> vec4<f32> {
    let raw_dims = vec2<f32>(textureDimensions(t_y));
    let tex_size = select(raw_dims, raw_dims.yx, flags.z == 2u || flags.z == 3u);
    let dx_tex = ddx * tex_size;
    let dy_tex = ddy * tex_size;
    let dx_sq = dot(dx_tex, dx_tex);
    let dy_sq = dot(dy_tex, dy_tex);
    let footprint_sq = max(dx_sq, dy_sq);
    if !(footprint_sq > RGSS_MIN_SQ) {
        return sample_video(uv, flags);
    }

    let inv_span = 1.0 / (RGSS_FULL_SQ - RGSS_MIN_SQ);
    let spread_x = clamp((dx_sq - RGSS_MIN_SQ) * inv_span, 0.0, 1.0);
    let spread_y = clamp((dy_sq - RGSS_MIN_SQ) * inv_span, 0.0, 1.0);
    let sddx = ddx * spread_x;
    let sddy = ddy * spread_y;

    var accum = vec3<f32>(0.0);
    var weight = 0.0;

    let t0 = uv + (-0.375) * sddx + (-0.125) * sddy;
    if all(t0 >= uv_clamp.xy) && all(t0 <= uv_clamp.zw) {
        accum += sample_video(t0, flags).rgb;
        weight += 1.0;
    }
    let t1 = uv + 0.125 * sddx + (-0.375) * sddy;
    if all(t1 >= uv_clamp.xy) && all(t1 <= uv_clamp.zw) {
        accum += sample_video(t1, flags).rgb;
        weight += 1.0;
    }
    let t2 = uv + (-0.125) * sddx + 0.375 * sddy;
    if all(t2 >= uv_clamp.xy) && all(t2 <= uv_clamp.zw) {
        accum += sample_video(t2, flags).rgb;
        weight += 1.0;
    }
    let t3 = uv + 0.375 * sddx + 0.125 * sddy;
    if all(t3 >= uv_clamp.xy) && all(t3 <= uv_clamp.zw) {
        accum += sample_video(t3, flags).rgb;
        weight += 1.0;
    }

    if weight > 0.0 {
        return vec4<f32>(accum / weight, 1.0);
    }
    return sample_video(uv, flags);
}

/// Sample a horizontally 360-degree wrapping spherical tile with adaptive RGSS.
///
/// Unwraps derivatives and wraps horizontal RGSS taps in tile-local `[0, 1)` BEFORE
/// applying `uv_xform` and clamping to `uv_clamp`, so packed/side-by-side 360° tiles
/// wrap seamlessly across longitude ±π without bleeding into neighboring tiles.
fn sample_video_aa_wrapped(
    local_uv: vec2<f32>,
    ddx_local: vec2<f32>,
    ddy_local: vec2<f32>,
    flags: vec4<u32>,
    uv_xform: vec4<f32>,
    uv_clamp: vec4<f32>,
    full_width_wrap: bool,
) -> vec4<f32> {
    let raw_dims = vec2<f32>(textureDimensions(t_y));
    let tex_size = select(raw_dims, raw_dims.yx, flags.z == 2u || flags.z == 3u);
    let dx_px = (ddx_local * uv_xform.xy) * tex_size;
    let dy_px = (ddy_local * uv_xform.xy) * tex_size;
    let dx_sq = dot(dx_px, dx_px);
    let dy_sq = dot(dy_px, dy_px);
    let footprint_sq = max(dx_sq, dy_sq);
    let center_u_loc = fract(local_uv.x);
    let center_clamped = clamp(
        vec2<f32>(center_u_loc, local_uv.y) * uv_xform.xy + uv_xform.zw,
        uv_clamp.xy,
        uv_clamp.zw,
    );
    let center_uv = select(
        center_clamped,
        vec2<f32>(center_u_loc, center_clamped.y),
        full_width_wrap,
    );
    if !(footprint_sq > RGSS_MIN_SQ) {
        return sample_video(center_uv, flags);
    }

    let inv_span = 1.0 / (RGSS_FULL_SQ - RGSS_MIN_SQ);
    let spread_x = clamp((dx_sq - RGSS_MIN_SQ) * inv_span, 0.0, 1.0);
    let spread_y = clamp((dy_sq - RGSS_MIN_SQ) * inv_span, 0.0, 1.0);
    let sddx = ddx_local * spread_x;
    let sddy = ddy_local * spread_y;

    var accum = vec3<f32>(0.0);
    var weight = 0.0;

    let offsets = array<vec2<f32>, 4>(
        vec2<f32>(-0.375, -0.125),
        vec2<f32>(0.125, -0.375),
        vec2<f32>(-0.125, 0.375),
        vec2<f32>(0.375, 0.125),
    );
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let t_loc = vec2<f32>(center_u_loc, local_uv.y) + offsets[k].x * sddx + offsets[k].y * sddy;
        let tv = t_loc.y * uv_xform.y + uv_xform.w;
        if tv >= uv_clamp.y && tv <= uv_clamp.w {
            let u_loc = fract(t_loc.x);
            let tu = select(
                clamp(u_loc * uv_xform.x + uv_xform.z, uv_clamp.x, uv_clamp.z),
                u_loc,
                full_width_wrap,
            );
            accum += sample_video(vec2<f32>(tu, tv), flags).rgb;
            weight += 1.0;
        }
    }

    if weight > 0.0 {
        return vec4<f32>(accum / weight, 1.0);
    }
    return sample_video(center_uv, flags);
}

fn sample_video_aa(
    uv: vec2<f32>,
    ddx: vec2<f32>,
    ddy: vec2<f32>,
    flags: vec4<u32>,
) -> vec4<f32> {
    return sample_video_aa_clamped(uv, ddx, ddy, flags, vec4<f32>(0.0, 0.0, 1.0, 1.0));
}

// flags.w: full range in bit 0, matrix in bits 1-2, P010 in bit 3.
fn extended_yuv_to_rgb(raw: vec3<f32>, color: u32) -> vec3<f32> {
    let full_range = (color & 1u) != 0u;
    var yuv: vec3<f32>;
    if (color & 8u) != 0u {
        // R16Unorm stores (code << 6) / 65535, including interpolated samples.
        let code = raw * (65535.0 / 64.0);
        if full_range {
            yuv = (code - vec3(0.0, 512.0, 512.0)) / 1023.0;
        } else {
            yuv = (code - vec3(64.0, 512.0, 512.0)) / vec3(876.0, 896.0, 896.0);
        }
    } else if full_range {
        yuv = raw - vec3(0.0, 128.0 / 255.0, 128.0 / 255.0);
    } else {
        yuv = (raw - vec3(16.0, 128.0, 128.0) / 255.0)
            * (255.0 / vec3(219.0, 224.0, 224.0));
    }

    let y = yuv.x;
    let cb = yuv.y;
    let cr = yuv.z;
    switch (color >> 1u) & 3u {
        case 1u: {
            return vec3(y + 1.4746 * cr, y - 0.16455313 * cb - 0.57135313 * cr, y + 1.8814 * cb);
        }
        case 2u: {
            return vec3(y + 1.402 * cr, y - 0.34413629 * cb - 0.71413629 * cr, y + 1.772 * cb);
        }
        default: { return yuv_to_rgb(yuv); }
    }
}
