// ---- Unified S² Spherical Map & Fullscreen Triangle Vertex Shader ----
//
// Single shared WGSL implementation for BOTH output charts (NDC -> unit ray)
// and mono input surfaces (unit ray -> video UV) on the gravity-leveled unit
// sphere S² (+X right, +Y up, -Z forward):
//   0u = Perspective (output only: orthonormal basis pre-scaled by tan_v * aspect, tan_v)
//   1u = Generalized Panini (d in [0, 2], optional axis_pitch, trig-free inverse)
//   2u = Equirectangular (asymmetric longitude/latitude bounds)
//   3u = Cylinder (asymmetric longitude and tan(lat) vertical bounds)
//
// SYNC_WITH: crates/reco-core/src/projection/spherical_map.rs

struct SphericalMapUniforms {
    // x = mode (0=Perspective, 1=Panini, 2=Equirectangular, 3=Cylinder), y = wraps_360 (0 or 1)
    mode: vec4<u32>,
    // Perspective: unit forward; others: unused
    forward: vec4<f32>,
    // Perspective: right * tan(vfov/2) * aspect
    right: vec4<f32>,
    // Perspective: up * tan(vfov/2)
    up: vec4<f32>,
    // Panini: [u_min, u_max, v_min, v_max]
    // Equirect: [lon_min, lon_max, lat_min, lat_max]
    // Cylinder: [lon_min, lon_max, v_min, v_max]
    bounds: vec4<f32>,
    // Panini: [d, sin(axis_pitch), cos(axis_pitch), 0]
    params: vec4<f32>,
};

struct FsVertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> FsVertexOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: FsVertexOut;
    out.clip_position = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

// Closed-form, trig-free inverse Generalized Panini: (u_p, v_p) -> vec4(unit_ray, valid).
fn panini_unproject(u: f32, v: f32, d: f32) -> vec4<f32> {
    let dp1 = d + 1.0;
    let k = u / dp1;
    let k2 = k * k;
    let disc = 1.0 + k2 * (1.0 - d * d);
    if disc < 0.0 {
        return vec4<f32>(0.0, 0.0, -1.0, 0.0);
    }
    let cos_lon = (-k2 * d + sqrt(disc)) / (1.0 + k2);
    let sin_lon = k * (d + cos_lon);
    let tan_lat = v * (d + cos_lon) / dp1;
    return vec4<f32>(normalize(vec3<f32>(sin_lon, tan_lat, -cos_lon)), 1.0);
}

// Forward Generalized Panini: unit ray -> vec3(u_p, v_p, valid).
fn panini_project(rp: vec3<f32>, d: f32) -> vec3<f32> {
    let r_h = length(vec2<f32>(rp.x, -rp.z));
    if r_h <= 1e-6 {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let cos_lon = -rp.z / r_h;
    if d > 1.0 && d * cos_lon + 1.0 < 0.0 {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let denom = d + cos_lon;
    if denom <= 1e-5 {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let s = (d + 1.0) / denom;
    return vec3<f32>(s * (rp.x / r_h), s * (rp.y / r_h), 1.0);
}

// Output map: NDC (x in [-1, 1] left..right, y in [-1, 1] bottom..top) -> vec4(unit_ray, valid).
fn spherical_ndc_to_ray(ndc: vec2<f32>, map: SphericalMapUniforms) -> vec4<f32> {
    let m = map.mode.x;
    if m == 0u {
        let dir = map.forward.xyz + ndc.x * map.right.xyz + ndc.y * map.up.xyz;
        return vec4<f32>(normalize(dir), 1.0);
    }
    if m == 1u {
        let u = mix(map.bounds.x, map.bounds.y, 0.5 * (ndc.x + 1.0));
        let v = mix(map.bounds.z, map.bounds.w, 0.5 * (ndc.y + 1.0));
        let rp = panini_unproject(u, v, map.params.x);
        if rp.w < 0.5 {
            return rp;
        }
        let s = map.params.y;
        let c = map.params.z;
        return vec4<f32>(vec3<f32>(rp.x, c * rp.y - s * rp.z, s * rp.y + c * rp.z), 1.0);
    }
    if m == 2u {
        let lon = mix(map.bounds.x, map.bounds.y, 0.5 * (ndc.x + 1.0));
        let lat = mix(map.bounds.z, map.bounds.w, 0.5 * (ndc.y + 1.0));
        let slon = sin(lon);
        let clon = cos(lon);
        let slat = sin(lat);
        let clat = cos(lat);
        return vec4<f32>(vec3<f32>(clat * slon, slat, -clat * clon), 1.0);
    }
    // Cylinder (m == 3u)
    let lon = mix(map.bounds.x, map.bounds.y, 0.5 * (ndc.x + 1.0));
    let vp = mix(map.bounds.z, map.bounds.w, 0.5 * (ndc.y + 1.0));
    let slon = sin(lon);
    let clon = cos(lon);
    return vec4<f32>(normalize(vec3<f32>(slon, vp, -clon)), 1.0);
}

// Input map: unit surface ray -> vec3(uv.x, uv.y, valid) with v=0 top, v=1 bottom.
fn spherical_ray_to_uv(rs: vec3<f32>, map: SphericalMapUniforms) -> vec3<f32> {
    let m = map.mode.x;
    var uv = vec2<f32>(0.5, 0.5);
    var ok = false;

    if m == 1u {
        let s = map.params.y;
        let c = map.params.z;
        let rp = vec3<f32>(rs.x, c * rs.y + s * rs.z, -s * rs.y + c * rs.z);
        let proj = panini_project(rp, map.params.x);
        if proj.z > 0.5 {
            uv = vec2<f32>(
                (proj.x - map.bounds.x) / (map.bounds.y - map.bounds.x),
                (map.bounds.w - proj.y) / (map.bounds.w - map.bounds.z),
            );
            ok = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
        }
    } else if m == 2u {
        let r_h = length(vec2<f32>(rs.x, -rs.z));
        let lon = select(0.0, atan2(rs.x, -rs.z), r_h > 1e-6);
        let lat = asin(clamp(rs.y, -1.0, 1.0));
        uv = vec2<f32>(
            (lon - map.bounds.x) / (map.bounds.y - map.bounds.x),
            (map.bounds.w - lat) / (map.bounds.w - map.bounds.z),
        );
        ok = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
    } else if m == 3u {
        let r_h = length(vec2<f32>(rs.x, -rs.z));
        if r_h > 1e-6 {
            let lon = atan2(rs.x, -rs.z);
            let vp = rs.y / r_h;
            uv = vec2<f32>(
                (lon - map.bounds.x) / (map.bounds.y - map.bounds.x),
                (map.bounds.w - vp) / (map.bounds.w - map.bounds.z),
            );
            ok = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
        }
    }

    return vec3<f32>(select(vec2<f32>(0.5, 0.5), uv, ok), select(0.0, 1.0, ok));
}
