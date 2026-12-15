// ---- Dynamic Inter-Camera Color Match Overlap Gather Compute Shader ----
//
// Samples precomputed camera-local overlap UVs via `sample_video` from
// `video_sampling.wgsl`, converts RGB to BT.709 YUV, marks unclipped samples
// (`0.04 <= y <= 0.96`), and writes `vec4<f32>(y, u, v, valid)` to a flat
// storage buffer for CPU-side robust outlier rejection and midpoint solving.
//
// Concatenated after `video_sampling.wgsl`.
// SYNC_WITH: crates/reco-core/src/render/color_match.rs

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
    let rgb = sample_video(mapped_uv, u.flags).rgb;
    let yuv = rgb_to_yuv(rgb);
    let valid = yuv.x >= 0.04 && yuv.x <= 0.96;
    out_samples[slot] = vec4<f32>(yuv, select(0.0, 1.0, valid));
}
