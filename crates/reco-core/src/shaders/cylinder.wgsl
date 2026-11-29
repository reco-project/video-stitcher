// Ray basis includes the viewport FOV, aspect and rig rotation.
struct Uniforms {
    forward: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    // radius / painted height, horizontal arc in radians
    shape: vec4<f32>,
    flags: vec4<u32>,
};
@group(0) @binding(0) var t_y: texture_2d<f32>;
@group(0) @binding(1) var t_u: texture_2d<f32>;
@group(0) @binding(2) var t_v: texture_2d<f32>;
@group(0) @binding(3) var s_video: sampler;
@group(1) @binding(0) var<uniform> u: Uniforms;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let positions = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var out: VertexOutput;
    out.position = vec4(positions[index], 0.0, 1.0);
    out.ndc = positions[index];
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let dndc_dx = dpdx(in.ndc);
    let dndc_dy = dpdy(in.ndc);
    let ray = u.forward.xyz + in.ndc.x * u.right.xyz + in.ndc.y * u.up.xyz;
    let horizontal = length(ray.xz);
    if horizontal < 1e-9 {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    let uv = vec2(0.5 + atan2(ray.x, -ray.z) / u.shape.y,
                  0.5 - ray.y / horizontal * u.shape.x);
    if any(uv < vec2(0.0)) || any(uv > vec2(1.0)) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    // Analytic Jacobian avoids atan2 wrap spikes on 360-degree seams.
    let inv_h = 1.0 / horizontal;
    let inv_h2 = inv_h * inv_h;
    let dray_dx = dndc_dx.x * u.right.xyz + dndc_dx.y * u.up.xyz;
    let dray_dy = dndc_dy.x * u.right.xyz + dndc_dy.y * u.up.xyz;
    let ddx = vec2(
        (ray.x * dray_dx.z - ray.z * dray_dx.x) * inv_h2 / u.shape.y,
        -(dray_dx.y - ray.y * dot(ray.xz, dray_dx.xz) * inv_h2) * inv_h * u.shape.x,
    );
    let ddy = vec2(
        (ray.x * dray_dy.z - ray.z * dray_dy.x) * inv_h2 / u.shape.y,
        -(dray_dy.y - ray.y * dot(ray.xz, dray_dy.xz) * inv_h2) * inv_h * u.shape.x,
    );
    return sample_video_aa(uv, ddx, ddy, u.flags);
}
