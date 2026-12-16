//! KB4 fisheye lens model: CPU distortion, undistortion, and WGSL parity.

use crate::calibration::Lens;

pub(crate) mod inverse;

/// Radial capacity remaining beyond the farthest sensor corner on the central KB4 branch.
pub fn sensor_domain_margin(lens: &Lens) -> f64 {
    inverse::sensor_margin(lens).unwrap_or(f64::NEG_INFINITY)
}

#[cfg(test)]
pub(crate) use kb4::kb4_forward_scale;

pub(crate) mod kb4 {
    /// Evaluate `θ_d = θ * (1 + k₁θ² + k₂θ⁴ + k₃θ⁶ + k₄θ⁸)`.
    /// SYNC_WITH `shaders/lens_mapping.wgsl` and `stitch/cpu/tile_plan.rs` (`FastCamera`).
    #[inline]
    pub fn theta_d(theta: f64, d: &[f64; 4]) -> f64 {
        let t2 = theta * theta;
        let t4 = t2 * t2;
        theta * (1.0 + d[0] * t2 + d[1] * t4 + d[2] * t4 * t2 + d[3] * t4 * t4)
    }

    #[inline]
    pub(crate) fn theta_d_prime(theta: f64, d: &[f64; 4]) -> f64 {
        let t2 = theta * theta;
        let t4 = t2 * t2;
        1.0 + 3.0 * d[0] * t2 + 5.0 * d[1] * t4 + 7.0 * d[2] * t4 * t2 + 9.0 * d[3] * t4 * t4
    }

    #[cfg(test)]
    #[inline]
    pub fn kb4_forward_scale(r: f64, d: &[f64; 4]) -> f64 {
        if r < 1e-10 {
            1.0
        } else {
            theta_d(r.atan(), d) / r
        }
    }

    #[cfg(test)]
    #[inline]
    pub fn kb4_forward_scale_with_correction(r: f64, d: &[f64; 4], correction: f64) -> f64 {
        if r < 1e-10 {
            return 1.0;
        }
        let eq = r.atan() / r;
        eq + (kb4_forward_scale(r, d) - eq) * correction
    }
}

#[cfg(all(test, feature = "gpu"))]
pub(crate) fn inverse_fisheye(dist_x: f64, dist_y: f64, p: &Lens) -> Option<(f64, f64)> {
    let (w, h) = (p.width as f64, p.height as f64);
    let (fx, fy, cx, cy) = (p.fx / w, p.fy / h, p.cx / w, p.cy / h);
    let (dx, dy) = ((dist_x - cx) / fx, (dist_y - cy) / fy);
    let theta_d = dx.hypot(dy);
    let theta = inverse::theta(theta_d, &p.distortion, p.correction as f64)?;
    if theta_d < 1e-12 {
        return Some((cx, cy));
    }
    let s = theta.tan() / theta_d;
    let (u, v) = (fx * dx * s + cx, fy * dy * s + cy);
    (u.is_finite() && v.is_finite()).then_some((u, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kb4_forward_and_inverse_theta_contracts() {
        assert!((kb4_forward_scale(0.0, &[0.034, 0.068, -0.074, 0.030]) - 1.0).abs() < 1e-10);
        assert!(kb4_forward_scale(0.5, &[0.1, 0.0, 0.0, 0.0]) < 1.0);
        for d in [
            [0.0; 4],
            [0.0342, 0.0677, -0.0741, 0.0299],
            [0.4, 0.0, 0.0, 0.0],
            [-0.1, 0.0, 0.0, 0.0],
        ] {
            for corr in [0.0, 0.4, 1.0] {
                for i in 0..=40 {
                    let th = i as f64 * 1.5 / 40.0;
                    let r = th.tan();
                    let rad = r * kb4::kb4_forward_scale_with_correction(r, &d, corr);
                    assert!((inverse::theta(rad, &d, corr).unwrap() - th).abs() < 1e-9);
                }
            }
        }
        let wide = [-0.25, -0.03, 0.074, -0.011];
        assert!((inverse::theta(kb4::theta_d(1.5, &wide), &wide, 1.0).unwrap() - 1.5).abs() < 1e-9);
        assert!(inverse::theta(2.0, &[0.0; 4], 1.0).is_none());
        let (mut solved, mut rejected) = (0, 0);
        for k1 in [-0.3, -0.5, -1.0] {
            let d = [k1, 0.0, 0.0, 0.0];
            for i in 0..=50 {
                let rad = i as f64 * 1.5 / 50.0;
                match inverse::theta(rad, &d, 1.0) {
                    Some(th) => {
                        assert!(
                            (0.0..std::f64::consts::FRAC_PI_2).contains(&th)
                                && (kb4::theta_d(th, &d) - rad).abs() <= 1e-10
                        );
                        solved += 1;
                    }
                    None => rejected += 1,
                }
            }
        }
        assert!(solved > 0 && rejected > 0);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn wgsl_kb4_matches_rust_kb4_on_theta_grid() {
        use wgpu::util::DeviceExt;
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let (dev, queue) = (gpu.device(), gpu.queue());
        let d: [f32; 4] = [0.0342, 0.0677, -0.0741, 0.0299];
        let thetas: Vec<f32> = (0..=100).map(|i| i as f32 / 100.0 * 1.5).collect();
        let count = thetas.len() as u32;
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct U {
            k: [f32; 4],
            count: u32,
            _pad: [u32; 3],
        }
        let wgsl = format!(
            "{}\nstruct U {{ k: vec4<f32>, count: u32, _p0: u32, _p1: u32, _p2: u32 }}
            @group(0) @binding(0) var<uniform> u: U; @group(0) @binding(1) var<storage, read> ti: array<f32>; @group(0) @binding(2) var<storage, read_write> to: array<f32>;
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{ if (g.x < u.count) {{ to[g.x] = lens_uv(vec2(tan(ti[g.x]), 0.0), vec4(1.0, 1.0, 0.0, 0.0), u.k, 1.0).x; }} }}",
            include_str!("../shaders/lens_mapping.wgsl")
        );
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let u_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&U {
                k: d,
                count,
                _pad: [0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let i_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&thetas),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_sz = u64::from(count) * 4;
        let mk = |usage| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: out_sz,
                usage,
                mapped_at_creation: false,
            })
        };
        let (o_buf, stg) = (
            mk(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC),
            mk(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
        );
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: i_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: o_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(&pipe);
            p.set_bind_group(0, &bg, &[]);
            p.dispatch_workgroups(count.div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&o_buf, 0, &stg, 0, out_sz);
        queue.submit([enc.finish()]);
        let (slice, (tx, rx)) = (stg.slice(..), std::sync::mpsc::channel());
        slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let gpu_out: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        stg.unmap();
        let d64 = d.map(f64::from);
        // HLSL/DX12 `atan` uses a minimax polynomial approximation (~1.2e-5 ripple on [0, 1],
        // scaling with d(theta_d)/d(theta) to ~3.7e-5 at theta = 1.47 on AMD DX12, <0.05 px at 4K).
        let mut max_diff = 0.0_f64;
        let mut worst = (0.0_f32, 0.0_f32, 0.0_f64);
        for (&th, &got) in thetas.iter().zip(&gpu_out) {
            let exp = kb4::theta_d(f64::from(th), &d64);
            assert!(
                got.is_finite(),
                "WGSL KB4 produced non-finite output at theta={th}: got={got} (expected={exp})"
            );
            let diff = (f64::from(got) - exp).abs();
            if diff > max_diff {
                max_diff = diff;
                worst = (th, got, exp);
            }
        }
        assert!(
            max_diff < 1e-4,
            "WGSL KB4 diverged from Rust f64 reference: max_diff={max_diff:.3e} at theta={} (got={}, expected={})",
            worst.0,
            worst.1,
            worst.2
        );
    }
}
