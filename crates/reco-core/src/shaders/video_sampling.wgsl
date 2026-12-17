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

// The common SDR ungraded pipeline compiles out extended YUV conversion,
// HDR tone-mapping, and linear color grading completely.
override extended_video_color: bool = false;
override color_grading: bool = false;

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

// ---- Single-pass HDR-to-SDR tone-mapping (SYNC_WITH `render/color.rs`) ----

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

const HLG_A: f32 = 0.17883277;
const HLG_B: f32 = 0.28466892;
const HLG_C: f32 = 0.55991073;

const BT709_ALPHA: f32 = 1.0992968;
const BT709_BETA: f32 = 0.018053969;
const BT709_BETA_LIN: f32 = 0.08124286;

const HDR_PEAK_NITS: f32 = 1000.0;
const SDR_WHITE_NITS: f32 = 203.0;
const HLG_SDR_WHITE: f32 = 0.26496256;
const PQ_PEAK_LIN: f32 = 10000.0 / SDR_WHITE_NITS;
const HLG_PEAK_LIN: f32 = 1.0 / HLG_SDR_WHITE;
const BT2390_E_MAX: f32 = 0.7518271;
const BT2390_MAX_LUM: f32 = 0.77237025;
const BT2390_KS: f32 = 0.6585554;

fn safe_pow(base: f32, exp: f32) -> f32 {
    return select(0.0, pow(max(base, 1e-12), exp), base > 0.0);
}

fn pq_eotf(e: f32) -> f32 {
    if e <= 0.0 {
        return 0.0;
    }
    let ep = safe_pow(e, 1.0 / PQ_M2);
    let num = max(ep - PQ_C1, 0.0);
    if num <= 0.0 {
        return 0.0;
    }
    let den = max(PQ_C2 - PQ_C3 * ep, 1e-12);
    return safe_pow(num / den, 1.0 / PQ_M1);
}

fn pq_oetf(l: f32) -> f32 {
    if l <= 0.0 {
        return 0.0;
    }
    let lp = safe_pow(l, PQ_M1);
    return safe_pow((PQ_C1 + PQ_C2 * lp) / (1.0 + PQ_C3 * lp), PQ_M2);
}

fn hlg_inv_oetf(e: f32) -> f32 {
    if e <= 0.0 {
        return 0.0;
    }
    if e <= 0.5 {
        return (e * e) / 3.0;
    }
    return (exp((e - HLG_C) / HLG_A) + HLG_B) / 12.0;
}

fn hlg_oetf(l: f32) -> f32 {
    if l <= 0.0 {
        return 0.0;
    }
    if l <= 1.0 / 12.0 {
        return sqrt(3.0 * l);
    }
    return clamp(HLG_A * log(max(12.0 * l - HLG_B, 1e-12)) + HLG_C, 0.0, 1.0);
}

fn bt709_eotf(e: f32) -> f32 {
    if e <= 0.0 {
        return 0.0;
    }
    if e < BT709_BETA_LIN {
        return e / 4.5;
    }
    return safe_pow((e + (BT709_ALPHA - 1.0)) / BT709_ALPHA, 1.0 / 0.45);
}

fn bt709_oetf(l: f32) -> f32 {
    if l <= 0.0 {
        return 0.0;
    }
    if l < BT709_BETA {
        return 4.5 * l;
    }
    return clamp(BT709_ALPHA * safe_pow(l, 0.45) - (BT709_ALPHA - 1.0), 0.0, 1.0);
}

// Reference zero-black ITU-R BT.1886 EOTF / inverse EOTF for display-referred SDR output.
fn bt1886_eotf(e: f32) -> f32 {
    return safe_pow(clamp(e, 0.0, 1.0), 2.4);
}

fn bt1886_inv_eotf(l: f32) -> f32 {
    return clamp(safe_pow(clamp(l, 0.0, 1.0), 1.0 / 2.4), 0.0, 1.0);
}

// Smooth quadratic highlight desaturation knee for linear channels exceeding SDR white (1.0).
// C1-continuous with zero derivative at `peak == 1.0` (SYNC_WITH `render/color.rs`).
const HIGHLIGHT_DESAT_KNEE: f32 = 12.0;

// Common-space BT.709 gamut & highlight mapping from source-primary SDR-white-normalized
// linear light into BT.709 `[0, 1]^3` (SYNC_WITH `render/color.rs`).
//
// 1. In-gamut pixels (`0 <= rgb709 <= 1`) pass through unchanged.
// 2. Negative BT.709 excursions (`min < 0`, wide-gamut BT.2020 colors only) project
//    linearly toward the non-negative BT.2020 source vector so warm reds keep `B == 0`
//    instead of shifting toward magenta.
// 3. Linear channels exceeding `1.0` roll smoothly toward white via `d^2 / (d^2 + K)`,
//    avoiding both hard peak-normalization clipping and steep gamut-corner jumps.
fn map_to_bt709_sdr(rgb_src: vec3<f32>, is_bt2020: bool) -> vec3<f32> {
    var rgb709 = rgb_src;
    if is_bt2020 {
        rgb709 = vec3<f32>(
            1.6604910 * rgb_src.r - 0.5876411 * rgb_src.g - 0.0728499 * rgb_src.b,
            -0.1245505 * rgb_src.r + 1.1328999 * rgb_src.g - 0.0083494 * rgb_src.b,
            -0.0181508 * rgb_src.r - 0.1005789 * rgb_src.g + 1.1187297 * rgb_src.b,
        );
    }

    var rgb_pos = rgb709;
    if min(rgb709.r, min(rgb709.g, rgb709.b)) < 0.0 {
        let anchor = max(rgb_src, vec3<f32>(0.0));
        var alpha = 0.0;
        let dr = anchor.r - rgb709.r;
        if rgb709.r < 0.0 && dr > 1e-7 {
            alpha = max(alpha, -rgb709.r / dr);
        }
        let dg = anchor.g - rgb709.g;
        if rgb709.g < 0.0 && dg > 1e-7 {
            alpha = max(alpha, -rgb709.g / dg);
        }
        let db = anchor.b - rgb709.b;
        if rgb709.b < 0.0 && db > 1e-7 {
            alpha = max(alpha, -rgb709.b / db);
        }
        alpha = clamp(alpha, 0.0, 1.0);
        rgb_pos = max(rgb709 + alpha * (anchor - rgb709), vec3<f32>(0.0));
    }

    let peak = max(rgb_pos.r, max(rgb_pos.g, rgb_pos.b));
    if peak <= 1.0 {
        return clamp(rgb_pos, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let d = peak - 1.0;
    let d2 = d * d;
    let g_desat = d2 / (d2 + HIGHLIGHT_DESAT_KNEE);
    let rgb_norm = rgb_pos / peak;
    return clamp(rgb_norm + g_desat * (vec3<f32>(1.0) - rgb_norm), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn soft_gamut_clip(rgb_in: vec3<f32>, luma_w: vec3<f32>, peak_lin: f32) -> vec3<f32> {
    var rgb = rgb_in;
    let y = clamp(dot(rgb, luma_w), 0.0, peak_lin);
    let min_c = min(rgb.r, min(rgb.g, rgb.b));
    if min_c < 0.0 {
        let t = y / max(y - min_c, 1e-7);
        rgb = vec3<f32>(y) + (rgb - vec3<f32>(y)) * t;
    }
    let max_c = max(rgb.r, max(rgb.g, rgb.b));
    if max_c > peak_lin {
        let t = (peak_lin - y) / max(max_c - y, 1e-7);
        rgb = vec3<f32>(y) + (rgb - vec3<f32>(y)) * t;
    }
    return clamp(rgb, vec3<f32>(0.0), vec3<f32>(peak_lin));
}

// Single-pass linear-light color grading (SYNC_WITH `render/color.rs`).
// grade_gain_contrast = [gain_r, gain_g, gain_b, contrast]
// grade_tone_chroma   = [highlights, 1.2 * shadows, 1.0 + saturation, vibrance]
fn apply_color_grade_linear(
    rgb_in: vec3<f32>,
    grade_gain_contrast: vec4<f32>,
    grade_tone_chroma: vec4<f32>,
    luma_w: vec3<f32>,
    peak_lin: f32,
) -> vec3<f32> {
    var rgb = rgb_in * grade_gain_contrast.xyz;

    let y = max(dot(rgb, luma_w), 0.0);
    var y_c = y;
    if y > 1e-9 {
        let us = y / 0.18;
        let w_s = 1.0 / (1.0 + us * us);
        let uh = y / 0.65;
        let uh2 = uh * uh;
        let w_h = uh2 / (1.0 + uh2);
        let sh_stops = grade_tone_chroma.y * w_s + grade_tone_chroma.x * w_h;
        let t = log2(us) + sh_stops;
        let s = t / sqrt(1.0 + 0.25 * t * t);
        let total_gain = exp2(sh_stops + grade_gain_contrast.w * s);
        rgb = rgb * total_gain;
        y_c = y * total_gain;
    }

    let max_c = max(rgb.r, max(rgb.g, rgb.b));
    let min_c = min(rgb.r, min(rgb.g, rgb.b));
    let sat_est = (max_c - min_c) / max(max_c, 1e-6);
    let chroma_scale = max(0.0, grade_tone_chroma.z + grade_tone_chroma.w * (1.0 - sat_est));
    rgb = vec3<f32>(y_c) + (rgb - vec3<f32>(y_c)) * chroma_scale;

    return soft_gamut_clip(rgb, luma_w, peak_lin);
}

/// Apply optional single-pass HDR-to-SDR tone-mapping, BT.2020-to-BT.709 gamut compression,
/// and linear-light color grading.
///
/// Compiled out when both `extended_video_color` and `color_grading` are false.
fn apply_output_color(
    rgb: vec3<f32>,
    color: u32,
    grade_gain_contrast: vec4<f32>,
    grade_tone_chroma: vec4<f32>,
) -> vec3<f32> {
    if !extended_video_color && !color_grading {
        return rgb;
    }
    let op = select(0u, (color >> 7u) & 3u, extended_video_color);
    if op == 0u && !color_grading {
        return rgb;
    }

    let transfer = (color >> 4u) & 3u;
    let is_bt2020 = ((color >> 6u) & 1u) != 0u;
    let luma_w = select(vec3<f32>(0.2126, 0.7152, 0.0722), vec3<f32>(0.2627, 0.6780, 0.0593), is_bt2020);
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    if op == 0u {
        if transfer == 1u {
            let lin = vec3<f32>(pq_eotf(c.r), pq_eotf(c.g), pq_eotf(c.b)) * PQ_PEAK_LIN;
            let out_lin = apply_color_grade_linear(lin, grade_gain_contrast, grade_tone_chroma, luma_w, PQ_PEAK_LIN);
            let norm = clamp(out_lin / PQ_PEAK_LIN, vec3<f32>(0.0), vec3<f32>(1.0));
            return vec3<f32>(pq_oetf(norm.r), pq_oetf(norm.g), pq_oetf(norm.b));
        } else if transfer == 2u {
            let lin = vec3<f32>(hlg_inv_oetf(c.r), hlg_inv_oetf(c.g), hlg_inv_oetf(c.b)) * HLG_PEAK_LIN;
            let out_lin = apply_color_grade_linear(lin, grade_gain_contrast, grade_tone_chroma, luma_w, HLG_PEAK_LIN);
            let norm = clamp(out_lin * HLG_SDR_WHITE, vec3<f32>(0.0), vec3<f32>(1.0));
            return vec3<f32>(hlg_oetf(norm.r), hlg_oetf(norm.g), hlg_oetf(norm.b));
        } else {
            let lin = vec3<f32>(bt709_eotf(c.r), bt709_eotf(c.g), bt709_eotf(c.b));
            let out_lin = apply_color_grade_linear(lin, grade_gain_contrast, grade_tone_chroma, luma_w, 1.0);
            let norm = clamp(out_lin, vec3<f32>(0.0), vec3<f32>(1.0));
            return vec3<f32>(bt709_oetf(norm.r), bt709_oetf(norm.g), bt709_oetf(norm.b));
        }
    }

    var rgb_src_sdr: vec3<f32>;
    if transfer == 0u {
        rgb_src_sdr = vec3<f32>(bt1886_eotf(c.r), bt1886_eotf(c.g), bt1886_eotf(c.b));
    } else {
        var rgb_nits: vec3<f32>;
        if transfer == 1u {
            rgb_nits = vec3<f32>(pq_eotf(c.r), pq_eotf(c.g), pq_eotf(c.b)) * 10000.0;
        } else {
            let scene = vec3<f32>(hlg_inv_oetf(c.r), hlg_inv_oetf(c.g), hlg_inv_oetf(c.b));
            let ys = dot(scene, luma_w);
            let gain = safe_pow(ys, 0.2);
            rgb_nits = scene * (HDR_PEAK_NITS * gain);
        }
        let y_in = dot(rgb_nits, luma_w);
        if y_in <= 0.0 {
            rgb_src_sdr = vec3<f32>(0.0);
        } else {
            var scale: f32;
            if op == 1u {
                let e1 = clamp(pq_oetf(min(y_in / 10000.0, 1.0)) / BT2390_E_MAX, 0.0, 1.0);
                if e1 < BT2390_KS {
                    scale = 1.0 / SDR_WHITE_NITS;
                } else {
                    let t = clamp((e1 - BT2390_KS) / (1.0 - BT2390_KS), 0.0, 1.0);
                    let t2 = t * t;
                    let t3 = t2 * t;
                    let e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * BT2390_KS
                        + (t3 - 2.0 * t2 + t) * (1.0 - BT2390_KS)
                        + (-2.0 * t3 + 3.0 * t2) * BT2390_MAX_LUM;
                    let y_out_nits = pq_eotf(e2 * BT2390_E_MAX) * 10000.0;
                    scale = (y_out_nits / y_in) / SDR_WHITE_NITS;
                }
            } else {
                let l_in = y_in / SDR_WHITE_NITS;
                let l_white = HDR_PEAK_NITS / SDR_WHITE_NITS;
                let l_out = clamp(l_in * (1.0 + l_in / (l_white * l_white)) / (1.0 + l_in), 0.0, 1.0);
                scale = l_out / y_in;
            }
            rgb_src_sdr = rgb_nits * scale;
        }
    }

    var rgb_sdr = map_to_bt709_sdr(rgb_src_sdr, is_bt2020);
    let bt709_luma = vec3<f32>(0.2126, 0.7152, 0.0722);

    if color_grading {
        rgb_sdr = apply_color_grade_linear(rgb_sdr, grade_gain_contrast, grade_tone_chroma, bt709_luma, 1.0);
    }

    // Encode display-referred linear SDR via inverse BT.1886 (gamma 1/2.4) per ITU-R BT.2390.
    let clamped = clamp(rgb_sdr, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec3<f32>(
        bt1886_inv_eotf(clamped.r),
        bt1886_inv_eotf(clamped.g),
        bt1886_inv_eotf(clamped.b),
    );
}
