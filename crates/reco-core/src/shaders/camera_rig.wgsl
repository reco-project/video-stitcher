// ---- Unified SO(3) CameraRig Fragment Shader ----
//
// Evaluates N in [1..4] concentric cameras on S² against ANY SphericalMap
// (Perspective, Panini, Equirectangular, Cylinder) using singularity-free atan2 KB4 +
// max_theta guard, weighted angular Voronoi seams, valid-sensor fallback,
// optional StreamLayout TileRect UV remapping, and per-camera color transfer.
//
// Uses pure additive premultiplied blending (One + One) over a (0,0,0,1) clear:
//   - Outside the narrow seam strip, non-owning cameras discard immediately
//     (zero texture fetches, zero DstAlpha or opaque-alpha fixup passes!).
//   - Inside the seam strip, weights sum identically to 1.0.
//
// Concatenated after `video_sampling.wgsl` + `spherical_map.wgsl`.
// SYNC_WITH: crates/reco-core/src/projection/camera_rig.rs

struct RigCamGpu {
    // Rows of R_world2cam (3x3 stored in .xyz of 3 vec4s)
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    // xyz = unit optical axis in world space, w = seam_bias_rad
    axis_bias: vec4<f32>,
    // [fx_n, fy_n, cx_n, cy_n]
    intrinsics: vec4<f32>,
    // [k1, k2, k3, k4]
    dist: vec4<f32>,
    // [correction, max_theta, 0, 0]
    optics: vec4<f32>,
};

struct CameraRigUniforms {
    out_map: SphericalMapUniforms,
    // x = current camera index (0..cam_count-1), y = cam_count (1..4), z/w = flags
    rig_meta: vec4<u32>,
    // [blend_width_rad, show_seam_line, 0, 0]
    seam: vec4<f32>,
    // Current camera's YUV color transfer, linear grading & sampling flags
    color_scale: vec4<f32>,
    color_offset: vec4<f32>,
    grade_gain_contrast: vec4<f32>,
    grade_tone_chroma: vec4<f32>,
    flags: vec4<u32>,
    // StreamLayout UV transform for current camera: [u_scale, v_scale, u_off, v_off]
    uv_xform: vec4<f32>,
    // Displayed stream UV clamp for current camera (1.0 luma px = 0.5 NV12 chroma texel inset when tiled)
    uv_clamp: vec4<f32>,
    cams: array<RigCamGpu, 4>,
};

@group(0) @binding(0) var t_y: texture_2d<f32>;
@group(0) @binding(1) var t_u: texture_2d<f32>;
@group(0) @binding(2) var t_v: texture_2d<f32>;
@group(0) @binding(3) var s_video: sampler;
@group(1) @binding(0) var<uniform> u: CameraRigUniforms;

// Singularity-free KB4 projection: returns vec4(local_u, local_v, valid_flag, theta).
// `theta = atan2(r_xy, -rc.z)` equals `acos(dot(ray_world, axis_world))`, reusing the
// incident angle directly for Voronoi scoring without a redundant `acos(dot(...))`.
fn kb4_project_cam(ray_world: vec3<f32>, cam: RigCamGpu) -> vec4<f32> {
    let rc = vec3<f32>(
        dot(cam.r0.xyz, ray_world),
        dot(cam.r1.xyz, ray_world),
        dot(cam.r2.xyz, ray_world),
    );
    let forward = -rc.z;
    let r_xy = length(rc.xy);
    let theta = atan2(r_xy, forward);
    if theta > cam.optics.y {
        return vec4<f32>(0.5, 0.5, 0.0, theta);
    }
    var scale = 0.0;
    if r_xy > 1e-7 {
        let theta_d = kb4_theta_d(theta, cam.dist, cam.optics.x);
        scale = theta_d / r_xy;
    }
    let uv = vec2<f32>(
        cam.intrinsics.z + cam.intrinsics.x * rc.x * scale,
        cam.intrinsics.w - cam.intrinsics.y * rc.y * scale,
    );
    let ok = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
    return vec4<f32>(select(vec2<f32>(0.5, 0.5), uv, ok), select(0.0, 1.0, ok), theta);
}

@fragment
fn fs_main(in: FsVertexOut) -> @location(0) vec4<f32> {
    let ray_v = spherical_ndc_to_ray(in.ndc, u.out_map);
    let my_idx = u.rig_meta.x;
    let cam_count = u.rig_meta.y;

    // Project current camera FIRST in uniform control flow so dpdx/dpdy stay legal.
    let my_cam = u.cams[my_idx];
    let my_proj = kb4_project_cam(ray_v.xyz, my_cam);
    let valid = ray_v.w * my_proj.z;
    // Map camera-local [0, 1]^2 UV through the per-draw StreamLayout transform in
    // displayed stream space so `sample_video_aa_clamped` applies native orientation
    // (`u.flags.z`) uniformly on the full displayed stream.
    let mapped_uv = clamp(my_proj.xy * u.uv_xform.xy + u.uv_xform.zw, u.uv_clamp.xy, u.uv_clamp.zw);
    let ddx_raw = dpdx(mapped_uv);
    let ddy_raw = dpdy(mapped_uv);
    // Zero screen-space gradients when any 2x2 quad neighbor is invalid so
    // sentinel UV discontinuities never fire wide RGSS taps across boundaries.
    let ddx = select(vec2<f32>(0.0), ddx_raw, abs(dpdx(valid)) < 0.25);
    let ddy = select(vec2<f32>(0.0), ddy_raw, abs(dpdy(valid)) < 0.25);

    if valid < 0.5 {
        discard;
    }

    var weight: f32 = 1.0;
    var has_second = false;
    var delta: f32 = 1e9;

    if cam_count > 1u {
        // Weighted angular Voronoi across all valid cameras, normalized smoothly
        // across all cameras within `blend_width_rad` of `best_score` so 3- and 4-way
        // camera junctions blend continuously with zero step discontinuity.
        var scores: array<f32, 4> = array<f32, 4>(1e9, 1e9, 1e9, 1e9);
        var best_idx: u32 = 99u;
        var second_idx: u32 = 99u;
        var best_score: f32 = 1e9;
        var second_score: f32 = 1e9;

        for (var i: u32 = 0u; i < cam_count; i = i + 1u) {
            var proj_valid: f32;
            var theta: f32;
            if i == my_idx {
                proj_valid = my_proj.z;
                theta = my_proj.w;
            } else {
                let p = kb4_project_cam(ray_v.xyz, u.cams[i]);
                proj_valid = p.z;
                theta = p.w;
            }
            if proj_valid < 0.5 {
                continue;
            }
            let score = theta - u.cams[i].axis_bias.w;
            scores[i] = score;
            if score < best_score {
                second_score = best_score;
                second_idx = best_idx;
                best_score = score;
                best_idx = i;
            } else if score < second_score {
                second_score = score;
                second_idx = i;
            }
        }

        let bw = u.seam.x;
        has_second = second_idx < cam_count;
        delta = max(second_score - best_score, 0.0);

        if bw <= 1e-6 || !has_second || delta >= bw {
            weight = select(0.0, 1.0, my_idx == best_idx);
        } else {
            var my_raw: f32 = 0.0;
            var raw_sum: f32 = 0.0;
            for (var i: u32 = 0u; i < cam_count; i = i + 1u) {
                let s = scores[i];
                if s >= 1e8 {
                    continue;
                }
                let d = max(s - best_score, 0.0);
                if d < bw {
                    let t = clamp(1.0 - d / bw, 0.0, 1.0);
                    let raw = t * t * (3.0 - 2.0 * t);
                    raw_sum += raw;
                    if i == my_idx {
                        my_raw = raw;
                    }
                }
            }
            weight = select(0.0, my_raw / raw_sum, raw_sum > 0.0);
        }

        if weight <= 0.0 {
            discard;
        }
    }

    // Sample in displayed stream space, preserving `u.flags.z` so `sample_video`
    // maps displayed stream UVs (and RGSS footprints) into raw stored texture space.
    var rgb = sample_video_aa_clamped(mapped_uv, ddx, ddy, u.flags, u.uv_clamp).rgb;
    rgb = apply_color_transfer(rgb, u.color_scale.xyz, u.color_offset.xyz);
    rgb = apply_output_color(rgb, u.flags.w, u.grade_gain_contrast, u.grade_tone_chroma);

    // Optional debug seam indicator right on the Voronoi bisector (delta ~ 0).
    if u.seam.y > 0.5 && has_second && delta < 0.012 {
        rgb = vec3<f32>(1.0, 0.08, 0.08);
    }

    return vec4<f32>(rgb * weight, 1.0);
}
