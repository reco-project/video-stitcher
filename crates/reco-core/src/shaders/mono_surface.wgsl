// ---- Unified Mono Spherical Input Fragment Shader ----
//
// Evaluates any mono SphericalMap input (Panini, Equirectangular, Cylinder)
// against any SphericalMap output (Perspective, Panini, Equirectangular, Cylinder).
//
// Concatenated after `video_sampling.wgsl` + `spherical_map.wgsl`.
// SYNC_WITH: crates/reco-core/src/projection/spherical_map.rs

struct MonoSurfaceUniforms {
    out_map: SphericalMapUniforms,
    in_map: SphericalMapUniforms,
    // Rows of R_world2surface (3x3 stored in .xyz of 3 vec4s)
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    // Color transfer, linear grading & sampling flags
    color_scale: vec4<f32>,
    color_offset: vec4<f32>,
    grade_gain_contrast: vec4<f32>,
    grade_tone_chroma: vec4<f32>,
    flags: vec4<u32>,
    // StreamLayout UV transform: [u_scale, v_scale, u_off, v_off]
    uv_xform: vec4<f32>,
    // Displayed stream UV clamp: [u_min, v_min, u_max, v_max]
    uv_clamp: vec4<f32>,
};

@group(0) @binding(0) var t_y: texture_2d<f32>;
@group(0) @binding(1) var t_u: texture_2d<f32>;
@group(0) @binding(2) var t_v: texture_2d<f32>;
@group(0) @binding(3) var s_video: sampler;
@group(1) @binding(0) var<uniform> u: MonoSurfaceUniforms;

@fragment
fn fs_main(in: FsVertexOut) -> @location(0) vec4<f32> {
    let ray_v = spherical_ndc_to_ray(in.ndc, u.out_map);
    let rs = vec3<f32>(
        dot(u.r0.xyz, ray_v.xyz),
        dot(u.r1.xyz, ray_v.xyz),
        dot(u.r2.xyz, ray_v.xyz),
    );
    let res = spherical_ray_to_uv(rs, u.in_map);
    let valid = ray_v.w * res.z;
    // Unwrap horizontal 360-degree derivatives and RGSS taps in tile-local [0, 1)
    // before applying the tile UV transform, even when packed into a sub-width tile.
    let wraps_360 = u.in_map.mode.y != 0u;
    let full_width_wrap = wraps_360 && u.uv_xform.x >= 1.0 - 1e-6;
    let mapped_clamped = clamp(res.xy * u.uv_xform.xy + u.uv_xform.zw, u.uv_clamp.xy, u.uv_clamp.zw);
    var dx_local = dpdx(res.xy);
    var dy_local = dpdy(res.xy);
    var ddx_clamped = dpdx(mapped_clamped);
    var ddy_clamped = dpdy(mapped_clamped);
    if wraps_360 {
        if abs(dx_local.x) > 0.5 { dx_local.x -= round(dx_local.x); }
        if abs(dy_local.x) > 0.5 { dy_local.x -= round(dy_local.x); }
    }
    // Zero screen-space gradients when any 2x2 quad neighbor is invalid.
    let valid_dx = abs(dpdx(valid)) < 0.25;
    let valid_dy = abs(dpdy(valid)) < 0.25;
    dx_local = select(vec2<f32>(0.0), dx_local, valid_dx);
    dy_local = select(vec2<f32>(0.0), dy_local, valid_dy);
    ddx_clamped = select(vec2<f32>(0.0), ddx_clamped, valid_dx);
    ddy_clamped = select(vec2<f32>(0.0), ddy_clamped, valid_dy);

    if valid < 0.5 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    var rgb: vec3<f32>;
    if wraps_360 {
        rgb = sample_video_aa_wrapped(
            res.xy,
            dx_local,
            dy_local,
            u.flags,
            u.uv_xform,
            u.uv_clamp,
            full_width_wrap,
        ).rgb;
    } else {
        rgb = sample_video_aa_clamped(mapped_clamped, ddx_clamped, ddy_clamped, u.flags, u.uv_clamp).rgb;
    }
    rgb = apply_color_transfer(rgb, u.color_scale.xyz, u.color_offset.xyz);
    rgb = apply_output_color(rgb, u.flags.w, u.grade_gain_contrast, u.grade_tone_chroma);
    return vec4<f32>(rgb, 1.0);
}
