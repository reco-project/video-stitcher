// ---- Adaptive Color Scene Lighting Gather Compute Shader ----
//
// Samples precomputed camera-local sky and field UVs via `sample_video` from
// `video_sampling.wgsl`, linearizes into SDR-white-normalized BT.709 linear RGB
// (respecting SDR / PQ / HLG transfer and BT.709 / BT.2020 primaries), and writes
// `vec4<f32>(r_lin, g_lin, b_lin, max_nl)` to a flat storage buffer for CPU-side
// robust scene statistics and temporal grade adaptation.
//
// Concatenated after `video_sampling.wgsl`.
// SYNC_WITH: crates/reco-core/src/render/adaptive_color.rs

struct GatherUniforms {
    // [cam_idx, layout, orientation, yuv_flags]
    flags: vec4<u32>,
    // StreamLayout UV transform for current camera: [u_scale, v_scale, u_off, v_off]
    uv_xform: vec4<f32>,
    // Displayed stream UV clamp for current camera
    uv_clamp: vec4<f32>,
    // [base_slot, sample_count, 0, 0]
    range: vec4<u32>,
};

@group(0) @binding(0) var t_y: texture_2d<f32>;
@group(0) @binding(1) var t_u: texture_2d<f32>;
@group(0) @binding(2) var t_v: texture_2d<f32>;
@group(0) @binding(3) var s_video: sampler;

@group(1) @binding(0) var<uniform> u: GatherUniforms;
@group(1) @binding(1) var<storage, read> sample_uvs: array<vec2<f32>>;
@group(1) @binding(2) var<storage, read_write> out_samples: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if local_idx >= u.range.y {
        return;
    }
    let slot = u.range.x + local_idx;
    let local_uv = sample_uvs[slot];
    let mapped_uv = clamp(local_uv * u.uv_xform.xy + u.uv_xform.zw, u.uv_clamp.xy, u.uv_clamp.zw);
    let c = clamp(sample_video(mapped_uv, u.flags).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let max_nl = max(c.r, max(c.g, c.b));

    let transfer = (u.flags.w >> 4u) & 3u;
    let is_bt2020 = ((u.flags.w >> 6u) & 1u) != 0u;
    var lin: vec3<f32>;
    if transfer == 1u {
        lin = vec3<f32>(pq_eotf(c.r), pq_eotf(c.g), pq_eotf(c.b)) * PQ_PEAK_LIN;
    } else if transfer == 2u {
        lin = vec3<f32>(hlg_inv_oetf(c.r), hlg_inv_oetf(c.g), hlg_inv_oetf(c.b)) * HLG_PEAK_LIN;
    } else {
        lin = vec3<f32>(bt709_eotf(c.r), bt709_eotf(c.g), bt709_eotf(c.b));
    }
    if is_bt2020 {
        let y = max(0.2627 * lin.r + 0.6780 * lin.g + 0.0593 * lin.b, 0.0);
        var rgb709 = vec3<f32>(
            1.6604910 * lin.r - 0.5876411 * lin.g - 0.0728499 * lin.b,
            -0.1245505 * lin.r + 1.1328999 * lin.g - 0.0083494 * lin.b,
            -0.0181508 * lin.r - 0.1005789 * lin.g + 1.1187297 * lin.b,
        );
        let min_c = min(rgb709.r, min(rgb709.g, rgb709.b));
        if min_c < 0.0 {
            let t = y / max(y - min_c, 1e-7);
            rgb709 = max(vec3<f32>(y) + (rgb709 - vec3<f32>(y)) * t, vec3<f32>(0.0));
        }
        lin = rgb709;
    }
    out_samples[slot] = vec4<f32>(lin, max_nl);
}
