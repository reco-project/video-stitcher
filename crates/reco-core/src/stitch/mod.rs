//! Stitch executors (L2): the CPU software path and the GPU pipeline owner.
//!
//! `GpuExecutor` (with the `gpu` feature) owns the wgpu render pipeline;
//! [`StitchCore`](crate::core::StitchCore) embeds one as its render
//! substrate. The rest of this module is the pure-Rust, no-wgpu software
//! stitcher that mirrors the GPU fisheye shader (`shaders/fisheye.wgsl`,
//! the fragment stage in [`crate::render`]) per output pixel. The CPU
//! path serves two roles:
//!
//! 1. **Correctness oracle** for the GPU path. The geometry reuses
//!    `crate::lens::kb4` and the same view/projection matrices as
//!    [`crate::render`]. CPU/GPU agreement is checked by the stitch oracle tests.
//! 2. **Rendering path for GPU-less targets** (edge SoCs, cloud CPU workers)
//!    where wgpu is unavailable or uneconomical.
//!
//! ## Projection geometry
//!
//! `SurfaceMap` is the only projection-specific piece: it maps an output
//! pixel to a source-camera UV. `CameraRig` provides one map per camera;
//! mono spherical surfaces (`Panini`, `Equirectangular`, `Cylinder`) provide one map. The CPU gather loop composites the ordered surface list returned by calibration. External compositors can use the same maps and blend weights; `tests/calibrated_mapping.rs` checks that public path against CPU rendering for both shapes.

mod cpu;
#[cfg(all(feature = "gpu", target_os = "linux"))]
pub(crate) mod dmabuf_completion;
mod executor;

pub use executor::{CpuExecutor, Executor, StitchError, StitchExecutor};
#[cfg(feature = "gpu")]
pub use executor::{GpuExecutor, GpuExecutorConfig};

/// How one projection surface composites over earlier covered surfaces.
///
/// Paired with a [`SurfaceMap`] in the ordered surface list a projection
/// emits: the first valid surface at a pixel is opaque, and later valid
/// surfaces blend over it per their [`BlendRule`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BlendRule {
    /// Fully replaces whatever is underneath wherever this surface covers.
    Opaque,
    /// Direct sequential blend factor carried in [`SurfaceUv::edge`] (`[0, 1]`),
    /// used by `CameraRig` weighted angular Voronoi compositing so any `N >= 1`
    /// cameras blend symmetrically in surface order.
    Weight,
}

impl BlendRule {
    /// Nominal blend factor for a covered pixel composited over an earlier
    /// covered surface, using the finite [`SurfaceUv::edge`] coordinate
    /// returned by its map.
    pub fn alpha(&self, edge: f64) -> f64 {
        match *self {
            BlendRule::Opaque => 1.0,
            BlendRule::Weight => edge.clamp(0.0, 1.0),
        }
    }

    /// Effective blend factor in surface order.
    ///
    /// For [`BlendRule::Weight`], the surface already encodes the exact
    /// sequential alpha (`w_i / sum_{j <= i} w_j`), returning `0.0` outside its
    /// Voronoi ownership so non-owning surfaces are skipped without sampling.
    pub fn composite_alpha(&self, edge: f64, _has_base: bool) -> f64 {
        self.alpha(edge)
    }
}

/// A source-camera sample location produced by a [`SurfaceMap`].
#[derive(Debug, Clone, Copy)]
pub struct SurfaceUv {
    /// Normalised camera UV in `[0, 1]`. Multiply by the frame dimensions for
    /// pixel coordinates.
    pub u: f64,
    /// Normalised camera UV in `[0, 1]`.
    pub v: f64,
    /// Seam coordinate used by the compositor's blend rule when blending over
    /// an earlier covered surface (normally extended plane UV x).
    pub edge: f64,
}

/// The projection seam: a per-output-pixel inverse map for one source surface.
///
/// Implemented once per projection. `CameraRig` supplies one map per camera
/// and mono surfaces supply one; the CPU gather loop queries each surface and composites the ones
/// that cover a pixel. Maps are obtained through [`Calibration::surface_maps`](crate::calibration::Calibration::surface_maps). It is the CPU dual
/// of the GPU fullscreen spherical shader.
pub trait SurfaceMap: Send + Sync {
    /// Map a view-plane point in normalized device coordinates to source-camera UV, or `None` outside this surface. The viewport is `[-1, 1]` on each axis, with positive Y pointing up. Positions between pixel centres and beyond the viewport follow the same mapping.
    fn sample_uv(&self, ndc: [f64; 2]) -> Option<SurfaceUv>;

    /// Conservatively certify source support throughout a continuous NDC rectangle. `rotation_bound` additionally reserves depth-clipping room for rotations up to that angle in radians about the same eye. Returning `false` means unknown; blending is excluded.
    fn covers_ndc(&self, min: [f64; 2], max: [f64; 2], rotation_bound: f64) -> bool;
}

/// Shared test fixtures + GPU acquisition for the stitch test modules.
#[cfg(test)]
pub(crate) mod test_support {
    // The agreement types + pattern generators only run under the gpu
    // feature (they gate GPU-vs-CPU comparisons); keep them compiled
    // either way so the fixtures stay in sync.
    #![cfg_attr(not(feature = "gpu"), allow(dead_code))]

    use crate::calibration::{Calibration, Framing, Lens};
    #[cfg(feature = "gpu")]
    use crate::gpu::{GpuContext, GpuError};
    use crate::projection::CameraRig;

    /// Two-camera calibration (shared dims, mild fisheye, 60° yaw separation) for tests.
    pub fn calib(w: u32, h: u32) -> Calibration {
        let cam = || {
            Lens::fisheye(
                w,
                h,
                w as f64 * 0.5,
                w as f64 * 0.5,
                w as f64 * 0.5,
                h as f64 * 0.5,
                [-0.02, 0.004, 0.0, 0.0],
            )
        };
        Calibration::new(
            vec![cam(), cam()],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        )
    }

    /// Synthetic NV12 frame: a horizontal luma gradient + flat mid-grey chroma.
    pub fn nv12(w: u32, h: u32, bias: u8) -> (Vec<u8>, Vec<u8>) {
        let y: Vec<u8> = (0..w * h)
            .map(|i| ((i % w) as usize * 255 / w as usize) as u8)
            .map(|val| val.saturating_add(bias))
            .collect();
        let uv = vec![128u8; (w * (h / 2)) as usize];
        (y, uv)
    }

    /// Acquire a shared GPU context, or `None` to skip the test - unless
    /// `RECO_REQUIRE_GPU` is set, in which case a missing adapter is a hard
    /// failure (so CI with a software adapter cannot silently skip the
    /// agreement tests).
    ///
    /// One context is initialized per test binary and cloned across tests so
    /// parallel test threads share a single `wgpu::Instance`/`wgpu::Device`
    /// instead of racing driver teardown across concurrent contexts.
    #[cfg(feature = "gpu")]
    pub fn gpu_or_skip() -> Option<GpuContext> {
        static SHARED_GPU: std::sync::OnceLock<Result<GpuContext, GpuError>> =
            std::sync::OnceLock::new();
        let result = SHARED_GPU.get_or_init(GpuContext::new_blocking).clone();
        gpu_result_or_skip(result)
    }

    /// Acquire a GPU context with custom device limits, reusing the shared
    /// `wgpu::Instance` and `wgpu::Adapter` to avoid concurrent instance
    /// teardown across parallel tests.
    #[cfg(feature = "gpu")]
    pub fn gpu_with_test_limits(limits: wgpu::Limits) -> Option<GpuContext> {
        let shared = gpu_or_skip()?;
        gpu_result_or_skip(pollster::block_on(shared.with_test_limits(limits)))
    }

    /// Acquire a dedicated `wgpu::Device` on the shared `wgpu::Instance` and
    /// `wgpu::Adapter`, for tests that assert independent background polling
    /// or `on_submitted_work_done` callback ordering without interference from
    /// parallel tests sharing the default device.
    #[cfg(feature = "gpu")]
    #[allow(dead_code)]
    pub fn gpu_dedicated_device() -> Option<GpuContext> {
        let shared = gpu_or_skip()?;
        let limits = shared.device.limits();
        gpu_result_or_skip(pollster::block_on(shared.with_test_limits(limits)))
    }

    /// Apply the same adapter availability rule to custom test contexts.
    #[cfg(feature = "gpu")]
    pub fn gpu_result_or_skip(result: Result<GpuContext, GpuError>) -> Option<GpuContext> {
        match result {
            Ok(g) => Some(g),
            Err(GpuError::NoAdapter | GpuError::AdapterRequest(_)) => {
                assert!(
                    std::env::var("RECO_REQUIRE_GPU").is_err(),
                    "RECO_REQUIRE_GPU is set but no GPU adapter was found"
                );
                None
            }
            Err(e) => panic!("gpu init: {e}"),
        }
    }

    /// Per-channel RGB agreement between a reference (GPU) and a candidate (CPU)
    /// RGBA buffer (alpha ignored). The trustworthy gate is `mean` + `pct_over`
    /// (the fraction of channels diverging past [`DIVERGENCE_LSB`]); `max` is
    /// informational only. A *correct* stitch legitimately produces `max = 255`
    /// at a couple of seam coverage-boundary pixels on some rasterizers (RADV),
    /// so a global-max bound is unsound. Measured floor across llvmpipe / NVIDIA
    /// / RADV: `mean <= 0.31`, `pct_over <= 0.003%`. A real geometry or sampler
    /// divergence gives `mean` in the tens and `pct_over` in the tens of percent.
    pub struct Agreement {
        pub mean: f64,
        /// Percent of RGB channels differing by more than [`DIVERGENCE_LSB`].
        pub pct_over: f64,
        /// Largest single-channel difference (informational; not gated).
        pub max: u32,
    }

    /// Differences larger than this many LSB are structural (coverage / geometry
    /// divergence), never f32-vs-f64 or cross-GPU bilinear rounding: the floor
    /// keeps rounding noise at `<= 3` LSB, and the only larger diffs are full
    /// coverage-XOR flips at individual seam pixels.
    pub const DIVERGENCE_LSB: i32 = 16;

    impl Agreement {
        /// Compare two equal-length RGBA buffers.
        pub fn compare(reference: &[u8], candidate: &[u8]) -> Self {
            assert_eq!(
                reference.len(),
                candidate.len(),
                "agreement buffers differ in length"
            );
            let (mut sum, mut n, mut over, mut max) = (0i64, 0i64, 0i64, 0i32);
            for (r, c) in reference.chunks_exact(4).zip(candidate.chunks_exact(4)) {
                for k in 0..3 {
                    let d = (r[k] as i32 - c[k] as i32).abs();
                    sum += d as i64;
                    n += 1;
                    if d > DIVERGENCE_LSB {
                        over += 1;
                    }
                    max = max.max(d);
                }
            }
            Agreement {
                mean: sum as f64 / n as f64,
                pct_over: 100.0 * over as f64 / n as f64,
                max: max as u32,
            }
        }

        /// Assert the agreement is within `bounds`, printing the stats with
        /// `label` either way. A real divergence blows `mean` and `pct_over`
        /// orders of magnitude past these bounds.
        pub fn assert_within(&self, bounds: AgreementBounds, label: &str) {
            eprintln!(
                "[{label}] mean={:.3} >{DIVERGENCE_LSB}:{:.4}% max={}",
                self.mean, self.pct_over, self.max
            );
            assert!(
                self.mean < bounds.max_mean,
                "{label}: mean RGB diff {:.3} exceeds {:.3} (geometry/sampler divergence?)",
                self.mean,
                bounds.max_mean
            );
            assert!(
                self.pct_over < bounds.max_pct_over,
                "{label}: {:.4}% of channels off by >{DIVERGENCE_LSB} exceeds {:.4}% (coverage divergence?)",
                self.pct_over,
                bounds.max_pct_over
            );
        }
    }

    /// Tolerance for a GPU-vs-CPU agreement assertion. One
    /// [`AgreementBounds::DEFAULT`] covers every scene (smooth ramps and the
    /// high-frequency checker alike): the measured floor across three
    /// rasterizers is `mean <= 0.31` / `pct_over <= 0.003%`, so DEFAULT leaves
    /// ~2.6x / ~16x headroom for cross-GPU rounding while staying ~50-100x below
    /// any real divergence.
    #[derive(Clone, Copy)]
    pub struct AgreementBounds {
        pub max_mean: f64,
        pub max_pct_over: f64,
    }

    impl AgreementBounds {
        pub const DEFAULT: Self = Self {
            max_mean: 0.8,
            max_pct_over: 0.05,
        };
    }
}

#[cfg(test)]
mod tests {
    #![cfg_attr(not(feature = "gpu"), allow(dead_code))]

    use super::cpu::stitch_rgba;
    #[cfg(feature = "gpu")]
    use super::cpu::stitch_rgba_yuv420p;
    #[cfg(feature = "gpu")]
    use super::test_support::gpu_or_skip;
    #[cfg(feature = "gpu")]
    use super::test_support::{Agreement, AgreementBounds};
    use super::test_support::{calib, nv12};
    use crate::calibration::Calibration;
    use crate::geometry::RenderPose;
    use crate::render::planes::Nv12Planes;
    use crate::render::viewport::ViewportSize;

    #[test]
    fn output_dimensions_and_opaque_alpha() {
        let (w, h) = (96u32, 54u32);
        let calib = calib(w, h);
        let cfg = ViewportSize {
            width: w,
            height: h,
        };
        let (ly, luv) = nv12(w, h, 0);
        let (ry, ruv) = nv12(w, h, 40);
        let left = Nv12Planes { y: &ly, uv: &luv };
        let right = Nv12Planes { y: &ry, uv: &ruv };

        let out = stitch_rgba(
            &[left, right],
            &crate::source::StreamLayout::separate(vec![(w, h); 2]),
            &calib,
            &cfg,
            RenderPose::default(),
            Default::default(),
        )
        .unwrap();
        assert_eq!(out.len(), (w * h * 4) as usize);
        // Alpha channel is fully opaque.
        assert!(out.iter().skip(3).step_by(4).all(|&a| a == 255));
    }

    #[test]
    fn produces_covered_pixels_and_is_deterministic() {
        let (w, h) = (96u32, 54u32);
        let calib = calib(w, h);
        let cfg = ViewportSize {
            width: w,
            height: h,
        };
        let (ly, luv) = nv12(w, h, 0);
        let (ry, ruv) = nv12(w, h, 40);
        let left = Nv12Planes { y: &ly, uv: &luv };
        let right = Nv12Planes { y: &ry, uv: &ruv };

        let a = stitch_rgba(
            &[left, right],
            &crate::source::StreamLayout::separate(vec![(w, h); 2]),
            &calib,
            &cfg,
            RenderPose::default(),
            Default::default(),
        )
        .unwrap();
        let b = stitch_rgba(
            &[left, right],
            &crate::source::StreamLayout::separate(vec![(w, h); 2]),
            &calib,
            &cfg,
            RenderPose::default(),
            Default::default(),
        )
        .unwrap();
        assert_eq!(a, b, "stitch must be deterministic");

        // Some pixels are covered (non-black) - the planes are in view.
        let non_black = a
            .chunks_exact(4)
            .filter(|p| p[0] != 0 || p[1] != 0 || p[2] != 0)
            .count();
        assert!(
            non_black > 0,
            "expected some covered (non-black) output pixels"
        );
    }

    /// The CPU float reference must agree with the GPU shader on
    /// the same scene. Because both share `view_matrix`, the projection, and
    /// `lens::kb4`, the only differences are f32-vs-f64 and hardware-vs-software
    /// bilinear - so the RGB match should be tight. Skips when no GPU adapter.
    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_matches_gpu_within_tolerance() {
        use crate::render::renderer::InputFormat;

        let Some(gpu) = gpu_or_skip() else {
            return;
        };

        let (cam_w, cam_h) = (256u32, 144u32);
        let (out_w, out_h) = (192u32, 108u32);
        let calib = calib(cam_w, cam_h);
        let viewport_size = ViewportSize {
            width: out_w,
            height: out_h,
        };
        let (ly, luv) = nv12(cam_w, cam_h, 0);
        let (ry, ruv) = nv12(cam_w, cam_h, 30);
        let left = Nv12Planes { y: &ly, uv: &luv };
        let right = Nv12Planes { y: &ry, uv: &ruv };
        let pose = RenderPose {
            yaw: 0.10,
            pitch: -0.05,
            ..Default::default()
        };

        // GPU render -> RGBA. The readback is triple-buffered (N-2 latency), so
        // render the same frame three times to drain one result.
        let mut pipeline = crate::render::pipeline::StitchPipeline::with_gpu(
            gpu,
            &calib
                .projection
                .gpu_program()
                .expect("L-shape supplies a GPU program"),
            calib.clone(),
            viewport_size.clone(),
            vec![(cam_w, cam_h); 2],
            wgpu::TextureFormat::Rgba8Unorm,
            InputFormat::Nv12,
        )
        .expect("pipeline");
        let mut readback =
            crate::gpu::rgba_readback::RgbaReadback::new(pipeline.gpu(), out_w, out_h)
                .expect("readback");
        let mut gpu_rgba: Option<Vec<u8>> = None;
        for _ in 0..3 {
            let cmd = pipeline
                .render_chart_nv12(
                    &[left, right],
                    crate::projection::SphericalMap::Perspective(pose),
                )
                .expect("render");
            let tex = pipeline.render_target();
            if let Some(bytes) = readback
                .readback(pipeline.gpu(), tex, cmd)
                .expect("readback")
            {
                gpu_rgba = Some(bytes.to_vec());
            }
        }
        let gpu_rgba = gpu_rgba.expect("gpu should produce a frame after 3 renders");

        // CPU reference on the same inputs (limited range, matching the GPU default).
        let cpu_rgba = stitch_rgba(
            &[left, right],
            &crate::source::StreamLayout::separate(vec![(cam_w, cam_h); 2]),
            &calib,
            &viewport_size,
            pose,
            Default::default(),
        )
        .expect("cpu stitch");
        Agreement::compare(&gpu_rgba, &cpu_rgba).assert_within(AgreementBounds::DEFAULT, "nv12");
    }

    /// Synthetic YUV420p: horizontal luma gradient + mild chroma gradients, so
    /// the separate-plane U/V sampler is exercised (not just flat chroma).
    fn yuv420(w: u32, h: u32, bias: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y: Vec<u8> = (0..w * h)
            .map(|i| ((i % w) as usize * 255 / w as usize) as u8)
            .map(|val| val.saturating_add(bias))
            .collect();
        let (cw, ch2) = (w / 2, h / 2);
        let u: Vec<u8> = (0..cw * ch2)
            .map(|i| ((i % cw) as usize * 255 / cw as usize) as u8)
            .collect();
        let v: Vec<u8> = (0..cw * ch2)
            .map(|i| ((i / cw) as usize * 255 / ch2 as usize) as u8)
            .collect();
        (y, u, v)
    }

    /// YUV420p planar input must agree with the GPU's YUV420p path too,
    /// validating the separate-plane chroma sampler against the shader.
    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_yuv420p_matches_gpu_within_tolerance() {
        use crate::render::planes::Yuv420pPlanes;
        use crate::render::renderer::InputFormat;

        let Some(gpu) = gpu_or_skip() else {
            return;
        };

        let (cam_w, cam_h) = (256u32, 144u32);
        let (out_w, out_h) = (192u32, 108u32);
        let calib = calib(cam_w, cam_h);
        let viewport_size = ViewportSize {
            width: out_w,
            height: out_h,
        };
        let (ly, lu, lv) = yuv420(cam_w, cam_h, 0);
        let (ry, ru, rv) = yuv420(cam_w, cam_h, 30);
        let left = Yuv420pPlanes {
            y: &ly,
            u: &lu,
            v: &lv,
        };
        let right = Yuv420pPlanes {
            y: &ry,
            u: &ru,
            v: &rv,
        };
        let pose = RenderPose {
            yaw: 0.10,
            pitch: -0.05,
            ..Default::default()
        };

        let mut pipeline = crate::render::pipeline::StitchPipeline::with_gpu(
            gpu,
            &calib
                .projection
                .gpu_program()
                .expect("L-shape supplies a GPU program"),
            calib.clone(),
            viewport_size.clone(),
            vec![(cam_w, cam_h); 2],
            wgpu::TextureFormat::Rgba8Unorm,
            InputFormat::Yuv420p,
        )
        .expect("pipeline");
        let mut readback =
            crate::gpu::rgba_readback::RgbaReadback::new(pipeline.gpu(), out_w, out_h)
                .expect("readback");
        let frames = crate::source::FrameSet::Yuv420p(
            [left, right]
                .iter()
                .map(|plane| {
                    crate::source::Yuv420pData {
                        size: (cam_w, cam_h),
                        y: plane.y.to_vec(),
                        u: plane.u.to_vec(),
                        v: plane.v.to_vec(),
                    }
                    .into()
                })
                .collect(),
        );
        let mut gpu_rgba: Option<Vec<u8>> = None;
        for _ in 0..3 {
            let cmd = pipeline.render_frame_set(&frames, pose).expect("render");
            let tex = pipeline.render_target();
            if let Some(bytes) = readback
                .readback(pipeline.gpu(), tex, cmd)
                .expect("readback")
            {
                gpu_rgba = Some(bytes.to_vec());
            }
        }
        let gpu_rgba = gpu_rgba.expect("gpu should produce a frame after 3 renders");

        let cpu_rgba = stitch_rgba_yuv420p(
            &[left, right],
            &crate::source::StreamLayout::separate(vec![(cam_w, cam_h); 2]),
            &calib,
            &viewport_size,
            pose,
            Default::default(),
        )
        .expect("cpu stitch yuv420p");
        Agreement::compare(&gpu_rgba, &cpu_rgba).assert_within(AgreementBounds::DEFAULT, "yuv420p");
    }

    /// Textured NV12 (rippled luma + gradient interleaved chroma) - non-flat so
    /// geometry divergences surface as large diffs, not LSB noise.
    fn textured_nv12(w: u32, h: u32, phase: f64) -> (Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; (w * h) as usize];
        for j in 0..h {
            for i in 0..w {
                let g = 128.0
                    + 80.0 * ((i as f64) * 0.05 + phase).sin()
                    + 40.0 * ((j as f64) * 0.04).cos();
                y[(j * w + i) as usize] = g.clamp(0.0, 255.0) as u8;
            }
        }
        let mut uv = vec![128u8; (w * (h / 2)) as usize];
        for j in 0..h / 2 {
            for i in (0..w).step_by(2) {
                uv[(j * w + i) as usize] = (i * 255 / w) as u8;
                uv[(j * w + i + 1) as usize] = (j * 255 / (h / 2)) as u8;
            }
        }
        (y, uv)
    }

    /// High-frequency NV12 (fine luma + chroma checker) - "locks" the sampler:
    /// a half-texel / coordinate-convention error is invisible on smooth content
    /// (bilinear reproduces a gradient near-exactly) but shows as a large diff
    /// on a checker.
    fn checker_nv12(w: u32, h: u32) -> (Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; (w * h) as usize];
        for j in 0..h {
            for i in 0..w {
                let on = ((i / 3) + (j / 3)) % 2 == 0;
                y[(j * w + i) as usize] = if on { 220 } else { 30 };
            }
        }
        let mut uv = vec![128u8; (w * (h / 2)) as usize];
        for j in 0..h / 2 {
            for i in (0..w).step_by(2) {
                let on = ((i / 4) + (j / 4)) % 2 == 0;
                uv[(j * w + i) as usize] = if on { 200 } else { 60 };
                uv[(j * w + i + 1) as usize] = if on { 60 } else { 200 };
            }
        }
        (y, uv)
    }

    /// Render a scene on both the GPU and the CPU and return `(gpu_rgba,
    /// cpu_rgba)`, or `None` if there is no GPU adapter. The shared agreement
    /// primitive: callers diff the buffers however they need (aggregate stats,
    /// coverage/black-region masks).
    #[cfg(feature = "gpu")]
    fn gpu_cpu_rgba(
        calib: &Calibration,
        viewport_size: &ViewportSize,
        cam: (u32, u32),
        left: &Nv12Planes,
        right: &Nv12Planes,
        pose: RenderPose,
        full_range: bool,
    ) -> Option<(Vec<u8>, Vec<u8>)> {
        use crate::render::renderer::InputFormat;
        let gpu = gpu_or_skip()?;
        let (cam_w, cam_h) = cam;
        let mut pipeline = crate::render::pipeline::StitchPipeline::with_gpu(
            gpu,
            &calib
                .projection
                .gpu_program()
                .expect("L-shape supplies a GPU program"),
            calib.clone(),
            viewport_size.clone(),
            vec![(cam_w, cam_h); 2],
            wgpu::TextureFormat::Rgba8Unorm,
            InputFormat::Nv12,
        )
        .expect("pipeline");
        pipeline.set_full_range(full_range);
        let mut readback = crate::gpu::rgba_readback::RgbaReadback::new(
            pipeline.gpu(),
            viewport_size.width,
            viewport_size.height,
        )
        .expect("readback");
        let mut gpu_rgba = None;
        for _ in 0..3 {
            let cmd = pipeline
                .render_chart_nv12(
                    &[*left, *right],
                    crate::projection::SphericalMap::Perspective(pose),
                )
                .expect("render");
            let tex = pipeline.render_target();
            if let Some(b) = readback
                .readback(pipeline.gpu(), tex, cmd)
                .expect("readback")
            {
                gpu_rgba = Some(b.to_vec());
            }
        }
        let gpu_rgba = gpu_rgba.expect("gpu frame");
        let cpu_rgba = stitch_rgba(
            &[*left, *right],
            &crate::source::StreamLayout::separate(vec![cam; 2]),
            calib,
            viewport_size,
            pose,
            crate::render::color::YuvColor {
                full_range,
                ..Default::default()
            },
        )
        .unwrap();
        Some((gpu_rgba, cpu_rgba))
    }

    /// Regression guard for the regimes that masked the original behind-camera
    /// and quad-footprint divergences: wide pan, wide FOV, off-center principal
    /// point, full-range, and partial lens correction. Each must agree with the
    /// GPU (a geometry divergence blows mean and the >16 fraction far past these
    /// bounds - the original bugs gave 35-68% wrong pixels here).
    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_matches_gpu_across_regimes() {
        let (cam_w, cam_h) = (256u32, 144u32);
        let cfg = |w: u32, h: u32| ViewportSize {
            width: w,
            height: h,
        };
        let pose = |yaw: f32, pitch: f32, fov: f32| RenderPose {
            yaw,
            pitch,
            fov_degrees: fov,
        };
        // Lens correction is now per-lens on the calibration.
        let calib_corr = |c: f32| {
            let mut cal = calib(cam_w, cam_h);
            for lens in &mut cal.lenses {
                lens.correction = c;
            }
            cal
        };
        let calib_cx = |cx_off: f64| {
            let mut c = calib(cam_w, cam_h);
            c.lenses[0].cx = cam_w as f64 * (0.5 + cx_off);
            c.lenses[1].cx = cam_w as f64 * (0.5 + cx_off);
            c
        };
        // Non-zero rig tilt+roll: exercises the view_matrix basis rotation
        // both executors apply - the headline roll-aware render path, which
        // the other regimes (all tilt=roll=0) never touch.
        let calib_tilt_roll = |tilt: f64, roll: f64| {
            let mut c = calib(cam_w, cam_h);
            c.framing.tilt = tilt;
            c.framing.roll = roll;
            c
        };
        let mixed_aspect = |camera: usize| {
            let mut c = calib_tilt_roll(0.26, -0.12);
            c.lenses[camera] = c.lenses[camera].rescaled(cam_w, 192).unwrap();
            c.lenses[camera].cx *= 0.9;
            c.lenses[camera].correction = 0.4;
            c
        };
        let mixed_rotated = |camera: usize, sign: f64| {
            let mut c = mixed_aspect(camera);
            let rig = c.projection.camera_rig_mut().unwrap();
            rig.cameras[0].rotation[0] = sign * 0.12;
            rig.cameras[0].rotation[2] = sign * 0.10;
            rig.cameras[1].rotation[0] = -sign * 0.06;
            rig.cameras[1].rotation[2] = sign * 0.08;
            c
        };
        let base = calib(cam_w, cam_h);
        let (ly, luv) = textured_nv12(cam_w, cam_h, 0.0);
        let (ry, ruv) = textured_nv12(cam_w, cam_h, 1.3);
        let left = Nv12Planes { y: &ly, uv: &luv };
        let right = Nv12Planes { y: &ry, uv: &ruv };
        let cases: [(&str, Calibration, ViewportSize, RenderPose, bool); 12] = [
            (
                "wide-pan",
                base.clone(),
                cfg(192, 108),
                pose(0.9, 0.0, 75.0),
                false,
            ),
            (
                "wide-fov",
                base.clone(),
                cfg(192, 108),
                pose(0.0, 0.0, 130.0),
                false,
            ),
            (
                "off-center-cx",
                calib_cx(0.12),
                cfg(192, 108),
                pose(0.2, 0.0, 75.0),
                false,
            ),
            (
                "full-range",
                base.clone(),
                cfg(192, 108),
                pose(0.1, -0.05, 75.0),
                true,
            ),
            (
                "lens-corr-0",
                calib_corr(0.0),
                cfg(192, 108),
                pose(0.1, -0.05, 75.0),
                false,
            ),
            (
                "lens-corr-0.5",
                calib_corr(0.5),
                cfg(192, 108),
                pose(0.1, -0.05, 75.0),
                false,
            ),
            (
                "non-16:9 (4:3 out)",
                base.clone(),
                cfg(144, 108),
                pose(0.1, -0.05, 75.0),
                false,
            ),
            (
                "tilt+roll-at-yaw",
                calib_tilt_roll(0.26, 0.12),
                cfg(192, 108),
                pose(0.6, 0.0, 75.0),
                false,
            ),
            (
                "mixed-aspect-camera-0",
                mixed_aspect(0),
                cfg(192, 108),
                pose(-0.6, 0.12, 95.0),
                false,
            ),
            (
                "mixed-aspect-camera-1",
                mixed_aspect(1),
                cfg(144, 108),
                pose(0.6, -0.12, 95.0),
                false,
            ),
            (
                "mixed-aspect-rotated-positive",
                mixed_rotated(0, 1.0),
                cfg(192, 108),
                pose(-0.6, 0.12, 95.0),
                false,
            ),
            (
                "mixed-aspect-rotated-negative",
                mixed_rotated(1, -1.0),
                cfg(144, 108),
                pose(0.6, -0.12, 95.0),
                false,
            ),
        ];
        let mut ran = false;
        for (label, calib, viewport_size, case_pose, fr) in cases {
            let Some((g, c)) = gpu_cpu_rgba(
                &calib,
                &viewport_size,
                (cam_w, cam_h),
                &left,
                &right,
                case_pose,
                fr,
            ) else {
                eprintln!("skipping regimes: no GPU adapter");
                return;
            };
            ran = true;
            Agreement::compare(&g, &c).assert_within(AgreementBounds::DEFAULT, label);
        }
        assert!(ran, "regimes test did not run");
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_matches_gpu_extreme_fov_and_yaw_framing() {
        let (cam_w, cam_h) = (256u32, 144u32);
        let (ly, luv) = textured_nv12(cam_w, cam_h, 0.0);
        let (ry, ruv) = textured_nv12(cam_w, cam_h, 1.3);
        let left = Nv12Planes { y: &ly, uv: &luv };
        let right = Nv12Planes { y: &ry, uv: &ruv };
        let with_yaw = |yaw: f64| {
            let mut c = calib(cam_w, cam_h);
            c.framing.yaw = yaw;
            c
        };
        let cfg = |fov: f32| {
            (
                ViewportSize {
                    width: 192,
                    height: 108,
                },
                RenderPose {
                    fov_degrees: fov,
                    ..Default::default()
                },
            )
        };
        let cases: [(&str, Calibration, (ViewportSize, RenderPose)); 3] = [
            ("framing-yaw -0.4", with_yaw(-0.4), cfg(75.0)),
            ("framing-yaw +0.4", with_yaw(0.4), cfg(75.0)),
            ("fov 160", calib(cam_w, cam_h), cfg(160.0)),
        ];
        let mut ran = false;
        for (label, cal, (viewport_size, case_pose)) in cases {
            let Some((g, c)) = gpu_cpu_rgba(
                &cal,
                &viewport_size,
                (cam_w, cam_h),
                &left,
                &right,
                case_pose,
                false,
            ) else {
                eprintln!("skipping near-plane: no GPU adapter");
                return;
            };
            ran = true;
            Agreement::compare(&g, &c).assert_within(AgreementBounds::DEFAULT, label);
        }
        assert!(ran, "near-plane test did not run");
    }

    /// High-frequency content locks the sampler: smooth gradients hide a
    /// half-texel / coordinate-convention error (bilinear of a ramp is
    /// near-exact), a checker exposes it. Looser bounds than the smooth regimes
    /// because sharp edges produce isolated f32/f64 + texture-filter-precision
    /// spikes; a real convention bug would blow the mean into the tens.
    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_matches_gpu_high_frequency() {
        let (cam_w, cam_h) = (256u32, 144u32);
        let cal = calib(cam_w, cam_h);
        let viewport_size = ViewportSize {
            width: 192,
            height: 108,
        };
        let (cy, cuv) = checker_nv12(cam_w, cam_h);
        let left = Nv12Planes { y: &cy, uv: &cuv };
        let right = Nv12Planes { y: &cy, uv: &cuv };
        let Some((g, c)) = gpu_cpu_rgba(
            &cal,
            &viewport_size,
            (cam_w, cam_h),
            &left,
            &right,
            RenderPose {
                yaw: 0.05,
                pitch: -0.03,
                ..Default::default()
            },
            false,
        ) else {
            return;
        };
        Agreement::compare(&g, &c).assert_within(AgreementBounds::DEFAULT, "high-freq");
    }

    /// Consistency: where the GPU leaves the cleared-black background (no plane
    /// covers the pixel), the CPU must also be black - it must NOT "fill in" the
    /// uncovered region with extended plane content. A wide FOV leaves a real
    /// black margin around the L-shape planes. (Edge-extend past the plane is a
    /// deliberate future opt-in for *both* backends, not an accidental CPU-only
    /// divergence.)
    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_black_region_matches_gpu() {
        let (cam_w, cam_h) = (256u32, 144u32);
        let cal = calib(cam_w, cam_h);
        let viewport_size = ViewportSize {
            width: 192,
            height: 108,
        };
        let pose = RenderPose {
            fov_degrees: 140.0,
            ..Default::default()
        };
        let (ly, luv) = textured_nv12(cam_w, cam_h, 0.0);
        let (ry, ruv) = textured_nv12(cam_w, cam_h, 1.3);
        let left = Nv12Planes { y: &ly, uv: &luv };
        let right = Nv12Planes { y: &ry, uv: &ruv };
        let Some((g, c)) = gpu_cpu_rgba(
            &cal,
            &viewport_size,
            (cam_w, cam_h),
            &left,
            &right,
            pose,
            false,
        ) else {
            return;
        };
        let (mut gpu_black, mut leak) = (0u32, 0u32);
        for (gp, cp) in g.chunks_exact(4).zip(c.chunks_exact(4)) {
            if gp[0] == 0 && gp[1] == 0 && gp[2] == 0 {
                gpu_black += 1;
                // > 8 ignores 1-LSB near-black blend noise at the boundary.
                if cp[0] > 8 || cp[1] > 8 || cp[2] > 8 {
                    leak += 1;
                }
            }
        }
        eprintln!("black-region: gpu_black={gpu_black} cpu-leak={leak}");
        assert!(gpu_black > 0, "expected a black margin at fov=140");
        let leak_pct = 100.0 * leak as f64 / gpu_black as f64;
        assert!(
            leak_pct < 1.0,
            "{leak_pct}% of GPU-black pixels are non-black on CPU (coverage divergence?)"
        );
    }

    /// Trustworthiness self-test for the agreement oracle: it must FAIL on a
    /// real geometry error, not merely pass on a correct one. The correct CPU
    /// stitch agrees with the GPU within [`AgreementBounds::DEFAULT`]; the same
    /// stitch with the virtual pan nudged by ~1px of output must NOT - its mean
    /// blows well past the bound. Without this guard a too-loose tolerance could
    /// silently accept a sub-pixel geometry regression (the class of bug the
    /// near-plane clip divergence was). Uses the offset-sensitive ramp scene; a
    /// flat scene would hide the misregistration.
    #[test]
    #[cfg(feature = "gpu")]
    fn agreement_oracle_detects_subpixel_offset() {
        let (cam_w, cam_h) = (256u32, 144u32);
        let cal = calib(cam_w, cam_h);
        let viewport_size = ViewportSize {
            width: 192,
            height: 108,
        };
        let (ly, luv) = textured_nv12(cam_w, cam_h, 0.0);
        let (ry, ruv) = textured_nv12(cam_w, cam_h, 1.3);
        let left = Nv12Planes { y: &ly, uv: &luv };
        let right = Nv12Planes { y: &ry, uv: &ruv };
        let pose = RenderPose {
            yaw: 0.10,
            pitch: -0.05,
            ..Default::default()
        };
        let Some((gpu_rgba, cpu_rgba)) = gpu_cpu_rgba(
            &cal,
            &viewport_size,
            (cam_w, cam_h),
            &left,
            &right,
            pose,
            false,
        ) else {
            return;
        };

        // The correct CPU stitch must pass the tightened bound.
        let good = Agreement::compare(&gpu_rgba, &cpu_rgba);
        good.assert_within(AgreementBounds::DEFAULT, "probe-correct");

        // ~1px of output (fov 75 over 192px ~= 0.007 rad/px); 0.01 rad is decisive.
        let perturbed = stitch_rgba(
            &[left, right],
            &crate::source::StreamLayout::separate(vec![(cam_w, cam_h); 2]),
            &cal,
            &viewport_size,
            RenderPose {
                yaw: pose.yaw + 0.01,
                ..pose
            },
            Default::default(),
        )
        .expect("cpu stitch");
        let bad = Agreement::compare(&gpu_rgba, &perturbed);
        eprintln!(
            "injection probe: correct mean={:.3}, +1px mean={:.3}",
            good.mean, bad.mean
        );
        assert!(
            bad.mean > AgreementBounds::DEFAULT.max_mean,
            "oracle not trustworthy: a ~1px geometry offset gave mean {:.3}, still within the {:.3} bound",
            bad.mean,
            AgreementBounds::DEFAULT.max_mean
        );
    }

    fn mixed_aspect_tilted_blend_calib() -> (Calibration, [(u32, u32); 2], RenderPose) {
        use crate::calibration::{Framing, Lens};

        let left_lens = Lens::fisheye(
            256,
            144,
            120.0,
            120.0,
            128.0,
            72.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        let mut right_lens = Lens::fisheye(
            256,
            192,
            120.0,
            120.0,
            125.0,
            93.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        right_lens.correction = 0.85;
        let cal = Calibration::new(
            vec![left_lens, right_lens],
            crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.15),
            Framing {
                yaw: 0.0,
                tilt: 0.12,
                roll: -0.08,
            },
        );
        cal.validate().unwrap();
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 112.0,
        };
        (cal, [(256, 144), (256, 192)], pose)
    }

    fn lens_boundary_blend_calib() -> (Calibration, [(u32, u32); 2], RenderPose) {
        use crate::calibration::{Framing, Lens};

        let left_lens = Lens::fisheye(256, 144, 240.0, 240.0, 80.0, 72.0, [0.15, 0.05, 0.0, 0.0]);
        let right_lens = Lens::fisheye(
            256,
            144,
            120.0,
            120.0,
            128.0,
            72.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        let cal = Calibration::new(
            vec![left_lens, right_lens],
            crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.15),
            Framing::default(),
        );
        cal.validate().unwrap();
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 95.0,
        };
        (cal, [(256, 144), (256, 144)], pose)
    }

    fn depth_clip_blend_calib() -> (Calibration, [(u32, u32); 2], RenderPose) {
        use crate::calibration::{Framing, Lens};

        let left_lens = Lens::fisheye(
            256,
            144,
            120.0,
            120.0,
            128.0,
            72.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        let right_lens = left_lens.clone();
        let cal = Calibration::new(
            vec![left_lens, right_lens],
            crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.2),
            Framing::default(),
        );
        cal.validate().unwrap();
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 110.0,
        };
        (cal, [(256, 144), (256, 144)], pose)
    }

    fn solid_nv12(w: u32, h: u32, y_val: u8) -> (Vec<u8>, Vec<u8>) {
        (
            vec![y_val; (w * h) as usize],
            vec![128u8; (w * (h / 2)) as usize],
        )
    }

    #[cfg(feature = "gpu")]
    fn render_gpu_nv12(
        cal: &Calibration,
        viewport_size: &ViewportSize,
        source_sizes: [(u32, u32); 2],
        planes: &[Nv12Planes<'_>; 2],
        pose: RenderPose,
        full_range: bool,
    ) -> Option<Vec<u8>> {
        use crate::render::renderer::InputFormat;
        use crate::stitch::{GpuExecutor, GpuExecutorConfig, StitchExecutor};

        let gpu = gpu_or_skip()?;
        let mut config =
            GpuExecutorConfig::new(cal.clone(), source_sizes.to_vec(), InputFormat::Nv12);
        config.viewport_size = viewport_size.clone();
        config.full_range = full_range;
        let mut exec = GpuExecutor::new(gpu, config).expect("GPU executor");
        Some(exec.stitch(planes, pose).expect("GPU stitch"))
    }

    /// With two white sources, any pixel covered by at least one camera must stay
    /// pure white (no dark Voronoi dip or alpha hole), under both feathered & hard seams
    /// and shifted `seam_bias_rad`, on BOTH CPU and GPU.
    #[test]
    fn white_sources_have_no_dark_pixels_where_any_source_is_valid() {
        let viewport = ViewportSize {
            width: 240,
            height: 135,
        };
        let base = mixed_aspect_tilted_blend_calib();
        let mut hard = base.clone();
        hard.0.projection.camera_rig_mut().unwrap().blend_width_rad = 0.0;
        let mut shifted = base.clone();
        shifted.0.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = 0.12;
        let cases = [
            ("feathered", base),
            ("hard-cut", hard),
            ("shifted-bias", shifted),
            ("lens-boundary", lens_boundary_blend_calib()),
        ];

        for (label, (cal, sizes, pose)) in cases {
            let (ly, luv) = solid_nv12(sizes[0].0, sizes[0].1, 255);
            let (ry, ruv) = solid_nv12(sizes[1].0, sizes[1].1, 255);
            let planes = [
                Nv12Planes { y: &ly, uv: &luv },
                Nv12Planes { y: &ry, uv: &ruv },
            ];
            let cpu = stitch_rgba(
                &planes,
                &crate::source::StreamLayout::separate(sizes.to_vec()),
                &cal,
                &viewport,
                pose,
                crate::render::color::YuvColor {
                    full_range: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let maps = cal.surface_maps(&viewport, pose);
            for py in 0..viewport.height {
                for px in 0..viewport.width {
                    let ndc = viewport.pixel_ndc(px, py);
                    let covered = maps.iter().any(|(m, _)| m.sample_uv(ndc).is_some());
                    let off = ((py * viewport.width + px) * 4) as usize;
                    if covered {
                        assert!(
                            cpu[off] >= 253 && cpu[off + 1] >= 253 && cpu[off + 2] >= 253,
                            "{label} CPU dark seam at ({px},{py}): {:?}",
                            &cpu[off..off + 4]
                        );
                    }
                }
            }
            #[cfg(feature = "gpu")]
            if let Some(gpu) = render_gpu_nv12(&cal, &viewport, sizes, &planes, pose, true) {
                Agreement::compare(&gpu, &cpu).assert_within(AgreementBounds::DEFAULT, label);
            }
        }
    }

    /// Verify CPU <-> GPU pixel parity across ALL 4 `S²` input surfaces
    /// (`CameraRig` N=1,2,3,4, `Panini`, `Equirectangular`, `Cylinder`)
    /// x ALL 3 output charts (`Perspective`, `Panini`, `Equirectangular`) — 28 combinations!
    #[test]
    #[cfg(feature = "gpu")]
    fn s2_all_inputs_x_all_outputs_cpu_matches_gpu() {
        use crate::calibration::{Framing, Lens};
        use crate::projection::{
            CameraRig, Cylinder, Equirectangular, Panini, RigCamera, SphericalMap,
        };
        use crate::render::renderer::InputFormat;
        use crate::stitch::{CpuExecutor, GpuExecutor, GpuExecutorConfig};

        let Some(gpu) = gpu_or_skip() else {
            return;
        };
        let (cw, ch) = (192u32, 108u32);
        let vp = ViewportSize {
            width: 160,
            height: 90,
        };
        let lens = || {
            Lens::fisheye(
                cw,
                ch,
                cw as f64 * 0.5,
                cw as f64 * 0.5,
                cw as f64 * 0.5,
                ch as f64 * 0.5,
                [-0.02, 0.004, 0.0, 0.0],
            )
        };
        let charts: [(&str, SphericalMap); 5] = [
            (
                "perspective",
                SphericalMap::Perspective(RenderPose {
                    yaw: 0.08,
                    pitch: -0.05,
                    fov_degrees: 75.0,
                }),
            ),
            (
                "panini-d1",
                SphericalMap::Panini(Panini {
                    d: 1.0,
                    axis_pitch: 0.0,
                    u_min: -1.1,
                    u_max: 1.1,
                    v_min: -0.6,
                    v_max: 0.6,
                }),
            ),
            (
                "panini-tilted-d0.7",
                SphericalMap::Panini(Panini {
                    d: 0.7,
                    axis_pitch: -0.2,
                    u_min: -1.0,
                    u_max: 1.2,
                    v_min: -0.7,
                    v_max: 0.4,
                }),
            ),
            (
                "equirect",
                SphericalMap::Equirectangular(Equirectangular {
                    lon_min: -1.2,
                    lon_max: 1.2,
                    lat_min: -0.6,
                    lat_max: 0.6,
                }),
            ),
            (
                "cylinder",
                SphericalMap::Cylinder(Cylinder::symmetric_deg(150.0, 70.0)),
            ),
        ];

        let rig_1 = Calibration::new(vec![lens()], CameraRig::single(), Framing::default());
        let rig_2 = Calibration::new(
            vec![lens(), lens()],
            CameraRig::dual_yaw(55.0_f64.to_radians(), 0.06),
            Framing {
                yaw: 0.04,
                tilt: -0.06,
                roll: 0.03,
            },
        );
        let rig_3 = Calibration::new(
            vec![lens(), lens(), lens()],
            CameraRig {
                cameras: vec![
                    RigCamera {
                        rotation: [0.0, -0.7, 0.0],
                        ..Default::default()
                    },
                    RigCamera::default(),
                    RigCamera {
                        rotation: [0.0, 0.7, 0.0],
                        ..Default::default()
                    },
                ],
                blend_width_rad: 0.05,
            },
            Framing::default(),
        );
        let rig_4 = Calibration::new(
            vec![lens(), lens(), lens(), lens()],
            CameraRig {
                cameras: vec![
                    RigCamera {
                        rotation: [0.22, -0.35, 0.0],
                        ..Default::default()
                    },
                    RigCamera {
                        rotation: [0.22, 0.35, 0.0],
                        ..Default::default()
                    },
                    RigCamera {
                        rotation: [-0.22, -0.35, 0.0],
                        ..Default::default()
                    },
                    RigCamera {
                        rotation: [-0.22, 0.35, 0.0],
                        ..Default::default()
                    },
                ],
                blend_width_rad: 0.05,
            },
            Framing::default(),
        );
        let mono_panini = Calibration::new(
            vec![Lens::flat(cw, ch)],
            Panini::default(),
            Framing::default(),
        );
        let mono_equirect = Calibration::new(
            vec![Lens::flat(cw, ch)],
            Equirectangular::full_360(),
            Framing::default(),
        );
        let mono_cylinder = Calibration::new(
            vec![Lens::flat(cw, ch)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );

        let inputs: [(&str, Calibration); 7] = [
            ("rig-1cam", rig_1),
            ("rig-2cam", rig_2),
            ("rig-3cam", rig_3),
            ("rig-4cam", rig_4),
            ("mono-panini", mono_panini),
            ("mono-equirect", mono_equirect),
            ("mono-cylinder", mono_cylinder),
        ];

        let sources: Vec<(Vec<u8>, Vec<u8>)> = (0..4)
            .map(|i| textured_nv12(cw, ch, i as f64 * 0.9))
            .collect();

        for (in_name, cal) in inputs {
            let n = cal.projection.camera_count();
            let sizes = vec![(cw, ch); n];
            let planes: Vec<Nv12Planes<'_>> = (0..n)
                .map(|i| Nv12Planes {
                    y: &sources[i].0,
                    uv: &sources[i].1,
                })
                .collect();
            let cpu_exec = CpuExecutor::new(cal.clone(), vp.clone(), sizes.clone(), false).unwrap();
            let mut cfg = GpuExecutorConfig::new(cal.clone(), sizes, InputFormat::Nv12);
            cfg.viewport_size = vp.clone();
            let mut gpu_exec = GpuExecutor::new(gpu.clone(), cfg).unwrap();

            for (out_name, chart) in charts {
                let cpu_rgba = cpu_exec.stitch_chart_nv12(&planes, chart).unwrap();
                let gpu_rgba = gpu_exec.stitch_chart_nv12(&planes, chart).unwrap();
                let tag = format!("{in_name} -> {out_name}");
                Agreement::compare(&gpu_rgba, &cpu_rgba)
                    .assert_within(AgreementBounds::DEFAULT, &tag);
            }
            if in_name == "mono-equirect" {
                // Directly straddle the 360° antimeridian seam (yaw = π) with wide FOV
                // to exercise wrapped RGSS sampling on both CPU and GPU.
                let seam_chart = SphericalMap::Perspective(RenderPose {
                    yaw: std::f32::consts::PI,
                    pitch: 0.0,
                    fov_degrees: 110.0,
                });
                let cpu_rgba = cpu_exec.stitch_chart_nv12(&planes, seam_chart).unwrap();
                let gpu_rgba = gpu_exec.stitch_chart_nv12(&planes, seam_chart).unwrap();
                Agreement::compare(&gpu_rgba, &cpu_rgba).assert_within(
                    AgreementBounds::DEFAULT,
                    "mono-equirect -> antimeridian-360",
                );
            }
        }
    }

    #[test]
    fn blend_rule_alpha_clamps_weights() {
        use super::BlendRule;
        assert_eq!(BlendRule::Opaque.alpha(-1.0), 1.0);
        assert_eq!(BlendRule::Opaque.composite_alpha(0.0, false), 1.0);
        assert_eq!(BlendRule::Weight.alpha(-0.2), 0.0);
        assert_eq!(BlendRule::Weight.alpha(0.4), 0.4);
        assert_eq!(BlendRule::Weight.alpha(1.5), 1.0);
        assert_eq!(BlendRule::Weight.composite_alpha(0.0, false), 0.0);
        assert_eq!(BlendRule::Weight.composite_alpha(0.4, true), 0.4);
        assert_eq!(BlendRule::Weight.composite_alpha(1.0, false), 1.0);
    }

    /// Verify that overlap seam blending remains unchanged and CPU/GPU agree
    /// with distinct left/right source intensities across mixed-aspect, lens,
    /// and depth-clip boundaries.
    #[test]
    fn overlap_blending_unchanged_and_agrees_across_boundaries() {
        let viewport = ViewportSize {
            width: 240,
            height: 135,
        };
        let cases = [
            ("overlap-mixed-aspect", mixed_aspect_tilted_blend_calib()),
            ("overlap-lens-boundary", lens_boundary_blend_calib()),
            ("overlap-depth-clip", depth_clip_blend_calib()),
        ];

        for (label, (cal, sizes, pose)) in cases {
            let (ly, luv) = solid_nv12(sizes[0].0, sizes[0].1, 40);
            let (ry, ruv) = solid_nv12(sizes[1].0, sizes[1].1, 240);
            let planes = [
                Nv12Planes { y: &ly, uv: &luv },
                Nv12Planes { y: &ry, uv: &ruv },
            ];
            let cpu = stitch_rgba(
                &planes,
                &crate::source::StreamLayout::separate(sizes.to_vec()),
                &cal,
                &viewport,
                pose,
                crate::render::color::YuvColor {
                    full_range: true,
                    ..Default::default()
                },
            )
            .unwrap();
            #[cfg(feature = "gpu")]
            let gpu = render_gpu_nv12(&cal, &viewport, sizes, &planes, pose, true);

            let maps = cal.surface_maps(&viewport, pose);
            let mut checked_overlap = 0usize;
            let mut checked_right_only_fade = 0usize;

            for py in 0..viewport.height {
                for px in 0..viewport.width {
                    let ndc = viewport.pixel_ndc(px, py);
                    let off = ((py * viewport.width + px) * 4) as usize;
                    match (maps[0].0.sample_uv(ndc), maps[1].0.sample_uv(ndc)) {
                        (Some(_), Some(rs)) => {
                            let alpha = maps[1].1.alpha(rs.edge);
                            if alpha > 0.0 && alpha < 1.0 {
                                let expected = (40.0 + (240.0 - 40.0) * alpha).round() as u8;
                                assert!(
                                    cpu[off].abs_diff(expected) <= 1,
                                    "{label} ({px},{py}) CPU overlap={}, expected={expected}, alpha={alpha}",
                                    cpu[off]
                                );
                                #[cfg(feature = "gpu")]
                                if let Some(ref g) = gpu {
                                    assert!(
                                        g[off].abs_diff(expected) <= 2,
                                        "{label} ({px},{py}) GPU overlap={}, expected={expected}, alpha={alpha}",
                                        g[off]
                                    );
                                }
                                checked_overlap += 1;
                            }
                        }
                        (None, Some(_)) => {
                            assert!(
                                cpu[off].abs_diff(240) <= 1,
                                "{label} ({px},{py}) CPU right-only={}, expected=240",
                                cpu[off]
                            );
                            checked_right_only_fade += 1;
                        }
                        _ => {}
                    }
                }
            }
            assert!(
                checked_right_only_fade > 0,
                "{label}: expected right-only pixels"
            );
            if label == "overlap-mixed-aspect" {
                assert!(
                    checked_overlap > 0,
                    "{label}: expected blended overlap pixels"
                );
            }
            #[cfg(feature = "gpu")]
            if let Some(ref g) = gpu {
                Agreement::compare(g, &cpu).assert_within(AgreementBounds::DEFAULT, label);
            }
        }
    }

    /// High-frequency grid/line NV12 pattern with crisp 2-texel lines that
    /// strongly aliases under single-tap minification.
    fn line_grid_nv12(w: u32, h: u32, floor: u8) -> (Vec<u8>, Vec<u8>) {
        let mut y = vec![floor; (w * h) as usize];
        for py in 0..h {
            for px in 0..w {
                let v_line = (px % 11) < 2;
                let h_line = (py % 13) < 2;
                let diag = ((px + py) % 17) < 2;
                y[(py * w + px) as usize] = if v_line || h_line {
                    245
                } else if diag {
                    205
                } else {
                    floor
                };
            }
        }
        let uv = vec![128u8; (w * (h / 2)) as usize];
        (y, uv)
    }

    /// Analytic full-range single-tap bilinear luma lookup for a neutral-chroma
    /// (`U = V = 128`) NV12 plane, matching GPU half-texel-center convention.
    fn sample_full_range_luma(y: &[u8], w: u32, h: u32, u: f64, v: f64) -> f64 {
        let fx = (u * f64::from(w) - 0.5).clamp(0.0, f64::from(w - 1));
        let fy = (v * f64::from(h) - 0.5).clamp(0.0, f64::from(h - 1));
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(w as usize - 1);
        let y1 = (y0 + 1).min(h as usize - 1);
        let dx = fx - x0 as f64;
        let dy = fy - y0 as f64;
        let at = |x: usize, row: usize| f64::from(y[row * w as usize + x]);
        let top = at(x0, y0) * (1.0 - dx) + at(x1, y0) * dx;
        let bot = at(x0, y1) * (1.0 - dx) + at(x1, y1) * dx;
        top * (1.0 - dy) + bot * dy
    }

    /// Evaluate both the 4x4 area-averaged ground-truth luma and the single-tap
    /// bilinear luma at every fully covered pixel of `viewport`.
    fn eval_area_ref_and_single_tap(
        cal: &Calibration,
        viewport: &ViewportSize,
        pose: RenderPose,
        y_planes: &[&[u8]],
        sizes: &[(u32, u32)],
    ) -> Vec<Option<(f64, f64)>> {
        let maps = cal.surface_maps(viewport, pose);
        let dx_ndc = 2.0 / f64::from(viewport.width);
        let dy_ndc = -2.0 / f64::from(viewport.height);
        let eval_point = |ndc: [f64; 2]| -> Option<f64> {
            let mut val = 0.0;
            let mut cov = false;
            for (idx, (map, rule)) in maps.iter().enumerate() {
                if let Some(s) = map.sample_uv(ndc) {
                    let (sw, sh) = sizes[idx];
                    let c = sample_full_range_luma(y_planes[idx], sw, sh, s.u, s.v);
                    if !cov {
                        val = c;
                        cov = true;
                    } else {
                        val += (c - val) * rule.alpha(s.edge);
                    }
                }
            }
            cov.then_some(val)
        };

        let mut out = Vec::with_capacity((viewport.width * viewport.height) as usize);
        for py in 0..viewport.height {
            for px in 0..viewport.width {
                let ndc = viewport.pixel_ndc(px, py);
                let Some(single) = eval_point(ndc) else {
                    out.push(None);
                    continue;
                };
                let mut sum = 0.0;
                let mut n = 0u32;
                for sj in 0..4 {
                    for si in 0..4 {
                        let ox = (f64::from(si) + 0.5) / 4.0 - 0.5;
                        let oy = (f64::from(sj) + 0.5) / 4.0 - 0.5;
                        if let Some(v) = eval_point([ndc[0] + ox * dx_ndc, ndc[1] + oy * dy_ndc]) {
                            sum += v;
                            n += 1;
                        }
                    }
                }
                if n == 16 {
                    out.push(Some((sum / 16.0, single)));
                } else {
                    out.push(None);
                }
            }
        }
        out
    }

    /// Issue #453: under minification, adaptive 4-tap RGSS substantially lowers
    /// both area-averaged reference error and quarter-pixel phase-shift aliasing
    /// shimmer relative to single-tap bilinear on both stereo L-shape and mono
    /// cylinder projections (CPU and GPU).
    #[test]
    fn rgss_reduces_minification_aliasing_and_quarter_pixel_shimmer() {
        use crate::calibration::{Framing, Lens};
        use crate::render::color::YuvColor;

        let (cam_w, cam_h) = (768u32, 432u32);
        let viewport = ViewportSize {
            width: 240,
            height: 135,
        };
        let (grid_y, grid_uv) = line_grid_nv12(cam_w, cam_h, 45);
        let plane = Nv12Planes {
            y: &grid_y,
            uv: &grid_uv,
        };
        let color = YuvColor {
            full_range: true,
            ..Default::default()
        };

        let mono_cal = Calibration::new(
            vec![Lens::flat(cam_w, cam_h)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let cases: [(&str, Calibration, usize); 2] = [
            ("l-shape-minified", calib(cam_w, cam_h), 2),
            ("cylinder-minified", mono_cal, 1),
        ];

        for (label, cal, cam_count) in cases {
            let base_pose = RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 110.0,
            };
            let rad_per_px = (110.0_f64.to_radians() / f64::from(viewport.height)) as f32;
            let shifted_pose = RenderPose {
                yaw: base_pose.yaw + 0.25 * rad_per_px,
                ..base_pose
            };

            let y_slices = vec![grid_y.as_slice(); cam_count];
            let planes = vec![plane; cam_count];
            let sizes = vec![(cam_w, cam_h); cam_count];

            let ref0 = eval_area_ref_and_single_tap(&cal, &viewport, base_pose, &y_slices, &sizes);
            let refq =
                eval_area_ref_and_single_tap(&cal, &viewport, shifted_pose, &y_slices, &sizes);

            let cpu0 = stitch_rgba(
                &planes,
                &crate::source::StreamLayout::separate(sizes.clone()),
                &cal,
                &viewport,
                base_pose,
                color,
            )
            .unwrap();
            let cpuq = stitch_rgba(
                &planes,
                &crate::source::StreamLayout::separate(sizes.clone()),
                &cal,
                &viewport,
                shifted_pose,
                color,
            )
            .unwrap();

            let metrics = |out0: &[u8], outq: &[u8]| -> (f64, f64, f64, f64, usize) {
                let (mut s_err, mut r_err, mut s_shim, mut r_shim, mut n) =
                    (0.0, 0.0, 0.0, 0.0, 0usize);
                for (i, (p0, pq)) in ref0.iter().zip(refq.iter()).enumerate() {
                    let (Some((gt0, bil0)), Some((gtq, bilq))) = (p0, pq) else {
                        continue;
                    };
                    let got0 = f64::from(out0[i * 4]);
                    let gotq = f64::from(outq[i * 4]);
                    s_err += (bil0 - gt0).powi(2);
                    r_err += (got0 - gt0).powi(2);
                    // Phase-shift aliasing shimmer: change in error from the
                    // true area-averaged image across a 0.25px camera shift.
                    s_shim += ((bilq - gtq) - (bil0 - gt0)).powi(2);
                    r_shim += ((gotq - gtq) - (got0 - gt0)).powi(2);
                    n += 1;
                }
                let nf = n as f64;
                (
                    (s_err / nf).sqrt(),
                    (r_err / nf).sqrt(),
                    (s_shim / nf).sqrt(),
                    (r_shim / nf).sqrt(),
                    n,
                )
            };

            let (bil_rms, cpu_rms, bil_shim, cpu_shim, n) = metrics(&cpu0, &cpuq);
            eprintln!(
                "[{label} cpu] n={n} ref_rms: single={bil_rms:.2} rgss={cpu_rms:.2}; shimmer_rms: single={bil_shim:.2} rgss={cpu_shim:.2}"
            );
            assert!(n > 10_000, "{label}: expected >10k covered pixels, got {n}");
            assert!(
                bil_rms > 20.0 && bil_shim > 25.0,
                "{label}: test scene did not alias strongly under single-tap (rms={bil_rms:.2}, shimmer={bil_shim:.2})"
            );
            assert!(
                cpu_rms < bil_rms * 0.4,
                "{label} CPU RGSS ref RMS {cpu_rms:.2} should be <40% of single-tap {bil_rms:.2}"
            );
            assert!(
                cpu_shim < bil_shim * 0.4,
                "{label} CPU RGSS shimmer RMS {cpu_shim:.2} should be <40% of single-tap {bil_shim:.2}"
            );

            #[cfg(feature = "gpu")]
            if let Some(gpu) = gpu_or_skip() {
                use crate::render::renderer::InputFormat;
                use crate::stitch::{GpuExecutor, GpuExecutorConfig, StitchExecutor};

                let mut config =
                    GpuExecutorConfig::new(cal.clone(), sizes.clone(), InputFormat::Nv12);
                config.viewport_size = viewport.clone();
                config.full_range = true;
                let mut exec = GpuExecutor::new(gpu, config).unwrap();
                let gpu0 = exec.stitch(&planes, base_pose).unwrap();
                let gpuq = exec.stitch(&planes, shifted_pose).unwrap();
                let (_, gpu_rms, _, gpu_shim, _) = metrics(&gpu0, &gpuq);
                eprintln!(
                    "[{label} gpu] n={n} ref_rms: single={bil_rms:.2} rgss={gpu_rms:.2}; shimmer_rms: single={bil_shim:.2} rgss={gpu_shim:.2}"
                );
                assert!(
                    gpu_rms < bil_rms * 0.4,
                    "{label} GPU RGSS ref RMS {gpu_rms:.2} should be <40% of single-tap {bil_rms:.2}"
                );
                assert!(
                    gpu_shim < bil_shim * 0.4,
                    "{label} GPU RGSS shimmer RMS {gpu_shim:.2} should be <40% of single-tap {bil_shim:.2}"
                );
            }
        }
    }

    /// Issue #453: at 1:1 or magnified sampling (footprint <= 1.05 texels/px),
    /// adaptive RGSS takes the single-tap bilinear path with no blurring.
    #[test]
    fn rgss_preserves_single_tap_sharpness_when_unminified() {
        use crate::render::color::YuvColor;

        let (cam_w, cam_h) = (256u32, 144u32);
        let cal = calib(cam_w, cam_h);
        let viewport = ViewportSize {
            width: 256,
            height: 144,
        };
        let pose = RenderPose {
            yaw: 0.05,
            pitch: -0.02,
            fov_degrees: 25.0,
        };
        let mut cy = vec![0u8; (cam_w * cam_h) as usize];
        for py in 0..cam_h {
            for px in 0..cam_w {
                let on = ((px / 2) + (py / 2)) % 2 == 0;
                cy[(py * cam_w + px) as usize] = if on { 235 } else { 20 };
            }
        }
        let cuv = vec![128u8; (cam_w * (cam_h / 2)) as usize];
        let planes = [
            Nv12Planes { y: &cy, uv: &cuv },
            Nv12Planes { y: &cy, uv: &cuv },
        ];
        let color = YuvColor {
            full_range: true,
            ..Default::default()
        };

        let cpu = stitch_rgba(
            &planes,
            &crate::source::StreamLayout::separate(vec![(cam_w, cam_h); 2]),
            &cal,
            &viewport,
            pose,
            color,
        )
        .unwrap();
        let maps = cal.surface_maps(&viewport, pose);
        let mut expected_single = vec![0u8; cpu.len()];
        let mut covered = 0usize;
        let mut max_cpu_diff = 0u8;
        for py in 0..viewport.height {
            for px in 0..viewport.width {
                let ndc = viewport.pixel_ndc(px, py);
                let off = ((py * viewport.width + px) * 4) as usize;
                let mut val = 0.0;
                let mut cov = false;
                for (map, rule) in &maps {
                    if let Some(s) = map.sample_uv(ndc) {
                        let c = sample_full_range_luma(&cy, cam_w, cam_h, s.u, s.v);
                        if !cov {
                            val = c;
                            cov = true;
                        } else {
                            val += (c - val) * rule.alpha(s.edge);
                        }
                    }
                }
                if cov {
                    let b = val.round().clamp(0.0, 255.0) as u8;
                    expected_single[off..off + 4].copy_from_slice(&[b, b, b, 255]);
                    max_cpu_diff = max_cpu_diff.max(cpu[off].abs_diff(b));
                    covered += 1;
                } else {
                    expected_single[off + 3] = 255;
                }
            }
        }
        assert!(covered > 30_000, "expected mostly covered zoomed viewport");
        assert!(
            max_cpu_diff <= 1,
            "CPU unminified output diverged from single-tap bilinear by {max_cpu_diff} LSB"
        );

        #[cfg(feature = "gpu")]
        if let Some(gpu) =
            render_gpu_nv12(&cal, &viewport, [(cam_w, cam_h); 2], &planes, pose, true)
        {
            Agreement::compare(&gpu, &expected_single)
                .assert_within(AgreementBounds::DEFAULT, "unminified-single-tap");
        }
    }

    /// Issue #453 + PR #532: under heavy minification with high-frequency
    /// textured sources, valid-tap RGSS preserves blend-boundary ownership and
    /// coverage, never bleeding black border samples into covered lens/plane edges.
    #[test]
    fn rgss_preserves_blend_boundaries_and_coverage_under_minification() {
        use crate::render::color::YuvColor;

        let viewport = ViewportSize {
            width: 240,
            height: 135,
        };
        let scale_calib =
            |mut cal: Calibration, sizes: [(u32, u32); 2]| -> (Calibration, [(u32, u32); 2]) {
                let mut scaled_sizes = sizes;
                for (lens, sz) in cal.lenses.iter_mut().zip(scaled_sizes.iter_mut()) {
                    lens.width *= 4;
                    lens.height *= 4;
                    lens.fx *= 4.0;
                    lens.fy *= 4.0;
                    lens.cx *= 4.0;
                    lens.cy *= 4.0;
                    *sz = (sz.0 * 4, sz.1 * 4);
                }
                (cal, scaled_sizes)
            };

        let (cal_m, sizes_m, pose_m) = mixed_aspect_tilted_blend_calib();
        let (cal_m, sizes_m) = scale_calib(cal_m, sizes_m);
        let (cal_l, sizes_l, pose_l) = lens_boundary_blend_calib();
        let (cal_l, sizes_l) = scale_calib(cal_l, sizes_l);

        for (label, cal, sizes, pose) in [
            ("minified-mixed-aspect", cal_m, sizes_m, pose_m),
            ("minified-lens-boundary", cal_l, sizes_l, pose_l),
        ] {
            // Bright high-frequency pattern (Y in [170, 245]): any black/border
            // bleed from out-of-bounds RGSS taps would darken edge pixels below 165.
            let (ly, luv) = line_grid_nv12(sizes[0].0, sizes[0].1, 170);
            let (ry, ruv) = line_grid_nv12(sizes[1].0, sizes[1].1, 195);
            let planes = [
                Nv12Planes { y: &ly, uv: &luv },
                Nv12Planes { y: &ry, uv: &ruv },
            ];
            let cpu = stitch_rgba(
                &planes,
                &crate::source::StreamLayout::separate(sizes.to_vec()),
                &cal,
                &viewport,
                pose,
                YuvColor {
                    full_range: true,
                    ..Default::default()
                },
            )
            .unwrap();

            let maps = cal.surface_maps(&viewport, pose);
            for py in 0..viewport.height {
                for px in 0..viewport.width {
                    let ndc = viewport.pixel_ndc(px, py);
                    let off = ((py * viewport.width + px) * 4) as usize;
                    let covered =
                        maps[0].0.sample_uv(ndc).is_some() || maps[1].0.sample_uv(ndc).is_some();
                    if covered {
                        assert!(
                            cpu[off] >= 165,
                            "{label} ({px},{py}) CPU edge pixel darkened to {} (border bleed?)",
                            cpu[off]
                        );
                    }
                }
            }

            #[cfg(feature = "gpu")]
            if let Some(combined) = render_gpu_nv12(&cal, &viewport, sizes, &planes, pose, true) {
                // WGSL / SPIR-V `atan2` inherits `atan`'s error bound (up to 4096 ULP;
                // Mesa lavapipe's polynomial `atan2` differs from `f64` by ~1.5e-6 rad,
                // shifting normalized UV by ~2.4e-6 on steep lenses). Pixels within
                // `GPU_UV_BOUNDARY_EPS` (~0.005 output px, ~80x narrower than the RGSS
                // tap reach) of `[0, 1]^2` are not guaranteed to classify identically
                // between CPU `f64` and GPU `f32`, so they may discard cleanly to 0 or
                // render bright (>= 165), but must never partially darken (1..165).
                const GPU_UV_BOUNDARY_EPS: f64 = 1e-4;
                let uv_margin = |s: super::SurfaceUv| s.u.min(1.0 - s.u).min(s.v).min(1.0 - s.v);
                let mut checked_gpu_edges = 0usize;
                let mut gpu_uncovered_black = 0usize;
                let mut gpu_only_boundary = 0usize;

                for py in 0..viewport.height {
                    for px in 0..viewport.width {
                        let ndc = viewport.pixel_ndc(px, py);
                        let off = ((py * viewport.width + px) * 4) as usize;
                        let px_r = combined[off];
                        assert!(
                            px_r == 0 || px_r >= 165,
                            "{label} ({px},{py}) GPU pixel partially darkened to {px_r} (border bleed or weight sum < 1?)"
                        );
                        let m0 = maps[0].0.sample_uv(ndc);
                        let m1 = maps[1].0.sample_uv(ndc);
                        let best_margin = [m0, m1]
                            .into_iter()
                            .flatten()
                            .map(uv_margin)
                            .fold(f64::NEG_INFINITY, f64::max);
                        if best_margin >= GPU_UV_BOUNDARY_EPS {
                            assert!(
                                px_r >= 165,
                                "{label} ({px},{py}) GPU edge pixel darkened to {px_r} (margin={best_margin:.3e})"
                            );
                            if best_margin < 0.01 {
                                checked_gpu_edges += 1;
                            }
                        } else if m0.is_none() && m1.is_none() {
                            if px_r == 0 {
                                gpu_uncovered_black += 1;
                            } else {
                                gpu_only_boundary += 1;
                            }
                        }
                    }
                }
                assert!(
                    checked_gpu_edges > 100,
                    "{label}: expected >100 covered GPU edge pixels within RGSS tap reach, got {checked_gpu_edges}"
                );
                assert!(
                    gpu_uncovered_black > 1000 && gpu_only_boundary <= 16,
                    "{label}: unexpected GPU background coverage (black={gpu_uncovered_black}, gpu_only={gpu_only_boundary})"
                );
            }
        }
    }

    /// Issue #558: under mild minification (~1.2x texels/px, below the 1.35x
    /// RGSS floor), adaptive RGSS keeps exact single-tap bilinear sharpness.
    /// Under anisotropic minification (minified horizontally > 2.0x, unminified
    /// vertically <= 1.0x), per-axis spread antialiases X without blurring
    /// horizontal stripes along Y.
    #[test]
    fn rgss_keeps_mild_minification_sharp_and_anisotropic_y_unblurred() {
        use crate::render::color::YuvColor;

        let color = YuvColor {
            full_range: true,
            ..Default::default()
        };

        // 1. Mild minification (~1.20x at center): fx=220, cam=256x144, out=200x112,
        //    FOV=42 deg -> ~1.20 texels/px in the center (< 1.35 threshold).
        let (cam_w, cam_h) = (256u32, 144u32);
        let cal = calib(cam_w, cam_h);
        let viewport = ViewportSize {
            width: 200,
            height: 112,
        };
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 42.0,
        };
        let mut cy = vec![0u8; (cam_w * cam_h) as usize];
        for py in 0..cam_h {
            for px in 0..cam_w {
                let on = ((px / 2) + (py / 2)) % 2 == 0;
                cy[(py * cam_w + px) as usize] = if on { 235 } else { 20 };
            }
        }
        let cuv = vec![128u8; (cam_w * (cam_h / 2)) as usize];
        let planes = [
            Nv12Planes { y: &cy, uv: &cuv },
            Nv12Planes { y: &cy, uv: &cuv },
        ];
        let cpu = stitch_rgba(
            &planes,
            &crate::source::StreamLayout::separate(vec![(cam_w, cam_h); 2]),
            &cal,
            &viewport,
            pose,
            color,
        )
        .unwrap();
        let maps = cal.surface_maps(&viewport, pose);
        // Check central region where footprint is strictly between 1.05 and 1.35 texels/px.
        let mut mild_checked = 0usize;
        for py in 32..80 {
            for px in 64..136 {
                let ndc = viewport.pixel_ndc(px, py);
                let off = ((py * viewport.width + px) * 4) as usize;
                let mut val = 0.0;
                let mut cov = false;
                for (map, rule) in &maps {
                    if let Some(s) = map.sample_uv(ndc) {
                        let c = sample_full_range_luma(&cy, cam_w, cam_h, s.u, s.v);
                        if !cov {
                            val = c;
                            cov = true;
                        } else {
                            val += (c - val) * rule.alpha(s.edge);
                        }
                    }
                }
                if cov {
                    let expected = val.round().clamp(0.0, 255.0) as u8;
                    assert!(
                        cpu[off].abs_diff(expected) <= 1,
                        "mild-minification pixel ({px},{py}) blurred: got {} vs single-tap {expected}",
                        cpu[off]
                    );
                    mild_checked += 1;
                }
            }
        }
        assert!(
            mild_checked > 2_000,
            "expected >2k mild-minification pixels"
        );

        // 2. Anisotropic minification: narrow viewport width forces >2x horizontal
        //    minification while keeping ~1.0x vertical sampling on horizontal stripes.
        let (stripe_w, stripe_h) = (512u32, 144u32);
        let mut aniso_cal = calib(stripe_w, stripe_h);
        for lens in &mut aniso_cal.lenses {
            lens.fy = 200.0;
        }
        let aniso_vp = ViewportSize {
            width: 128,
            height: 144,
        };
        let aniso_pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 38.0,
        };
        // Purely horizontal stripes (constant in X, alternating every 2 rows in Y):
        // horizontal RGSS taps must NOT blur vertically when dy_sq <= RGSS_MIN_SQ.
        let mut hy = vec![0u8; (stripe_w * stripe_h) as usize];
        for py in 0..stripe_h {
            let v = if (py / 2) % 2 == 0 { 230 } else { 25 };
            for px in 0..stripe_w {
                hy[(py * stripe_w + px) as usize] = v;
            }
        }
        let huv = vec![128u8; (stripe_w * (stripe_h / 2)) as usize];
        let aniso_planes = [
            Nv12Planes { y: &hy, uv: &huv },
            Nv12Planes { y: &hy, uv: &huv },
        ];
        let aniso_cpu = stitch_rgba(
            &aniso_planes,
            &crate::source::StreamLayout::separate(vec![(stripe_w, stripe_h); 2]),
            &aniso_cal,
            &aniso_vp,
            aniso_pose,
            color,
        )
        .unwrap();
        let aniso_maps = aniso_cal.surface_maps(&aniso_vp, aniso_pose);
        let mut aniso_checked = 0usize;
        for py in 48..96 {
            for px in 44..84 {
                let ndc = aniso_vp.pixel_ndc(px, py);
                let off = ((py * aniso_vp.width + px) * 4) as usize;
                let mut val = 0.0;
                let mut cov = false;
                for (map, rule) in &aniso_maps {
                    if let Some(s) = map.sample_uv(ndc) {
                        let c = sample_full_range_luma(&hy, stripe_w, stripe_h, s.u, s.v);
                        if !cov {
                            val = c;
                            cov = true;
                        } else {
                            val += (c - val) * rule.alpha(s.edge);
                        }
                    }
                }
                if cov {
                    let expected = val.round().clamp(0.0, 255.0) as u8;
                    assert!(
                        aniso_cpu[off].abs_diff(expected) <= 2,
                        "anisotropic pixel ({px},{py}) blurred vertically: got {} vs {expected}",
                        aniso_cpu[off]
                    );
                    aniso_checked += 1;
                }
            }
        }
        assert!(aniso_checked > 1_000, "expected >1k anisotropic pixels");
    }

    /// Regression test: 180°-rotated stacked CameraRig on GPU zero-copy path must match
    /// host-rotated CPU decode without swapping cameras 0 and 1.
    #[test]
    #[cfg(feature = "gpu")]
    fn stacked_camera_rig_180_rotation_cpu_matches_gpu() {
        use crate::calibration::{Framing, Lens};
        use crate::projection::{CameraRig, RigCamera};
        use crate::render::renderer::InputFormat;
        use crate::source::StreamLayout;
        use crate::stitch::{CpuExecutor, GpuExecutor, GpuExecutorConfig};

        let Some(gpu) = gpu_or_skip() else {
            return;
        };
        let (sw, sh) = (192u32, 216u32);
        let tile_h = sh / 2;
        let lens = Lens::fisheye(
            sw,
            tile_h,
            110.0,
            110.0,
            96.0,
            54.0,
            [-0.05, 0.01, 0.0, 0.0],
        );
        let cam0 = RigCamera {
            rotation: RigCamera::rodrigues_from_angles(0.0, -0.45, 0.0),
            ..Default::default()
        };
        let cam1 = RigCamera {
            rotation: RigCamera::rodrigues_from_angles(0.0, 0.45, 0.0),
            ..Default::default()
        };
        let rig = CameraRig {
            cameras: vec![cam0, cam1],
            blend_width_rad: 0.03,
        };
        let cal = Calibration::new(vec![lens.clone(), lens], rig, Framing::default());
        cal.validate().unwrap();
        let layout = StreamLayout::stacked_grid(sw, tile_h, 2, 1, 2).unwrap();

        // Upright displayed stacked stream: top half (cam 0) bright warm, bottom half (cam 1) dark cool.
        let mut upright_y = vec![0u8; (sw * sh) as usize];
        for y in 0..sh {
            for x in 0..sw {
                let val = if y < tile_h {
                    180 + ((x * 40 / sw) as u8)
                } else {
                    40 + ((x * 40 / sw) as u8)
                };
                upright_y[(y * sw + x) as usize] = val;
            }
        }
        let uv_w = sw / 2;
        let uv_h = sh / 2;
        let mut upright_uv = vec![128u8; (sw * uv_h) as usize];
        for y in 0..uv_h {
            for x in 0..uv_w {
                let off = (y * sw + x * 2) as usize;
                if y < uv_h / 2 {
                    upright_uv[off] = 90;
                    upright_uv[off + 1] = 190;
                } else {
                    upright_uv[off] = 185;
                    upright_uv[off + 1] = 85;
                }
            }
        }
        // Raw 180°-rotated buffer (what GPU zero-copy receives before display orientation).
        let mut raw_y = vec![0u8; upright_y.len()];
        for y in 0..sh {
            for x in 0..sw {
                raw_y[((sh - 1 - y) * sw + (sw - 1 - x)) as usize] =
                    upright_y[(y * sw + x) as usize];
            }
        }
        let mut raw_uv = vec![0u8; upright_uv.len()];
        for y in 0..uv_h {
            for x in 0..uv_w {
                let src = (y * sw + x * 2) as usize;
                let dst = ((uv_h - 1 - y) * sw + (uv_w - 1 - x) * 2) as usize;
                raw_uv[dst] = upright_uv[src];
                raw_uv[dst + 1] = upright_uv[src + 1];
            }
        }

        let vp = ViewportSize {
            width: 160,
            height: 90,
        };
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 65.0,
        };

        let cpu = CpuExecutor::new(cal.clone(), vp.clone(), layout.clone(), false).unwrap();
        let cpu_rgba = cpu
            .stitch_nv12(
                &[Nv12Planes {
                    y: &upright_y,
                    uv: &upright_uv,
                }],
                pose,
            )
            .unwrap();

        let mut cfg = GpuExecutorConfig::new(cal, layout, InputFormat::Nv12);
        cfg.viewport_size = vp;
        let mut gpu_exec = GpuExecutor::new(gpu, cfg).unwrap();
        gpu_exec.pipeline.set_camera_rotations(&[180]).unwrap();
        let gpu_rgba = gpu_exec
            .stitch_chart_nv12(
                &[Nv12Planes {
                    y: &raw_y,
                    uv: &raw_uv,
                }],
                crate::projection::SphericalMap::Perspective(pose),
            )
            .unwrap();

        assert_eq!(cpu_rgba.len(), gpu_rgba.len());
        let mut max_diff = 0u8;
        let mut mean_diff = 0u64;
        for (c, g) in cpu_rgba.chunks_exact(4).zip(gpu_rgba.chunks_exact(4)) {
            for ch in 0..3 {
                let d = c[ch].abs_diff(g[ch]);
                max_diff = max_diff.max(d);
                mean_diff += u64::from(d);
            }
        }
        let mean = mean_diff as f64 / ((cpu_rgba.len() / 4 * 3) as f64);
        assert!(
            mean < 3.0 && max_diff <= 15,
            "180°-rotated stacked CameraRig CPU vs GPU mismatch (possible camera swap): mean={mean:.2}, max={max_diff}"
        );

        // 90° rotation on a non-square packed stream whose tile exceeds swapped dims must fail.
        assert!(
            gpu_exec.pipeline.set_camera_rotations(&[90]).is_err(),
            "90° rotation on non-square tiled stream must be rejected"
        );
    }

    /// CPU-vs-GPU parity test for mono projections (`Panini` and full-360 `Equirectangular`)
    /// sampling a sub-rectangle tile via `StreamLayout` (e.g. top/bottom stacked mono stream).
    #[test]
    #[cfg(feature = "gpu")]
    fn tiled_mono_panini_and_equirect_match_cpu_and_gpu() {
        use crate::calibration::{Calibration, Framing};
        use crate::projection::{Equirectangular, Panini};
        use crate::render::renderer::InputFormat;
        use crate::source::{CameraBinding, StreamLayout, TileRect};
        use crate::stitch::{CpuExecutor, GpuExecutor, GpuExecutorConfig};

        let Some(gpu) = gpu_or_skip() else {
            return;
        };

        let (sw, sh) = (256u32, 256u32);
        let tile = TileRect::new(0, 128, 256, 128);
        let layout = StreamLayout {
            stream_sizes: vec![(sw, sh)],
            cameras: vec![CameraBinding {
                stream: 0,
                rect: Some(tile),
            }],
        };

        // Top half (unused) = bright green; bottom half (bound tile) = horizontal/vertical gradient.
        let mut y_plane = vec![0u8; (sw * sh) as usize];
        let (uv_w, uv_h) = (sw / 2, sh / 2);
        let mut uv_plane = vec![128u8; (sw * uv_h) as usize];
        for y in 0..sh {
            for x in 0..sw {
                y_plane[(y * sw + x) as usize] = if y < 128 {
                    235
                } else {
                    40 + (((x * 160) / sw) as u8)
                };
            }
        }
        for y in 0..uv_h {
            for x in 0..uv_w {
                let idx = (y * sw + x * 2) as usize;
                if y < uv_h / 2 {
                    uv_plane[idx] = 40;
                    uv_plane[idx + 1] = 40;
                } else {
                    uv_plane[idx] = 80 + (((x * 120) / uv_w) as u8);
                    uv_plane[idx + 1] = 200 - (((y - uv_h / 2) * 120 / (uv_h / 2)) as u8);
                }
            }
        }

        let vp = ViewportSize {
            width: 120,
            height: 80,
        };
        let mono_lens =
            crate::calibration::Lens::fisheye(256, 128, 128.0, 128.0, 128.0, 64.0, [0.0; 4]);
        let cases: Vec<(&str, Calibration, RenderPose)> = vec![
            (
                "panini",
                Calibration::new(
                    vec![mono_lens.clone()],
                    Panini {
                        d: 1.0,
                        axis_pitch: 0.0,
                        u_min: -1.2,
                        u_max: 1.2,
                        v_min: -0.6,
                        v_max: 0.6,
                    },
                    Framing::default(),
                ),
                RenderPose {
                    yaw: 0.1,
                    pitch: 0.0,
                    fov_degrees: 60.0,
                },
            ),
            (
                "equirect360",
                Calibration::new(
                    vec![mono_lens],
                    Equirectangular {
                        lon_min: -std::f64::consts::PI,
                        lon_max: std::f64::consts::PI,
                        lat_min: -0.8,
                        lat_max: 0.8,
                    },
                    Framing::default(),
                ),
                RenderPose {
                    yaw: std::f32::consts::PI - 0.1,
                    pitch: 0.0,
                    fov_degrees: 70.0,
                },
            ),
        ];

        for (label, cal, pose) in cases {
            let cpu = CpuExecutor::new(cal.clone(), vp.clone(), layout.clone(), false).unwrap();
            let cpu_rgba = cpu
                .stitch_nv12(
                    &[Nv12Planes {
                        y: &y_plane,
                        uv: &uv_plane,
                    }],
                    pose,
                )
                .unwrap();

            let mut cfg = GpuExecutorConfig::new(cal, layout.clone(), InputFormat::Nv12);
            cfg.viewport_size = vp.clone();
            let mut gpu_exec = GpuExecutor::new(gpu.clone(), cfg).unwrap();
            let gpu_rgba = gpu_exec
                .stitch_chart_nv12(
                    &[Nv12Planes {
                        y: &y_plane,
                        uv: &uv_plane,
                    }],
                    crate::projection::SphericalMap::Perspective(pose),
                )
                .unwrap();

            let mut max_diff = 0u8;
            let mut sum_diff = 0u64;
            for (c, g) in cpu_rgba.chunks_exact(4).zip(gpu_rgba.chunks_exact(4)) {
                for ch in 0..3 {
                    let d = c[ch].abs_diff(g[ch]);
                    max_diff = max_diff.max(d);
                    sum_diff += u64::from(d);
                }
            }
            let mean = sum_diff as f64 / ((cpu_rgba.len() / 4 * 3) as f64);
            assert!(
                mean < 2.0 && max_diff <= 12,
                "tiled mono {label} CPU vs GPU mismatch: mean={mean:.2}, max={max_diff}"
            );
        }
    }

    /// Regression test: PreviewStorage::prepare must not OOB-panic on 3- and 4-camera rigs.
    #[test]
    #[cfg(feature = "gpu")]
    fn preview_frame_supports_three_and_four_camera_rigs() {
        use crate::render::preview::PreviewStorage;
        use crate::source::{FrameSet, Nv12Data};
        use std::sync::Arc;

        let Some(gpu) = gpu_or_skip() else {
            return;
        };
        let mut storage = PreviewStorage::default();
        let mut importer = crate::interop::importer::NativeImporter::default();
        for n in [3usize, 4usize] {
            let sizes = vec![(16u32, 16u32); n];
            let frames = FrameSet::Nv12(
                (0..n)
                    .map(|i| {
                        Arc::new(Nv12Data {
                            size: (16, 16),
                            y: vec![(40 + i * 30) as u8; 16 * 16],
                            uv: vec![128; 16 * 8],
                        })
                    })
                    .collect(),
            );
            let frame = storage
                .prepare(
                    &gpu,
                    &sizes,
                    &mut importer,
                    frames,
                    Default::default(),
                    &vec![0; n],
                )
                .unwrap();
            for cam in 0..n {
                let _ = frame.camera(cam);
            }
        }
    }

    /// Regression test: side-by-side 360° cylindrical tile (tile width < 1.0) must unwrap
    /// derivatives and wrap RGSS taps in tile-local [0, 1) without producing black seam pixels
    /// or bleeding from the adjacent packed tile on either CPU or GPU.
    #[test]
    fn side_by_side_360_cylinder_tile_wraps_seam_without_black_pixels_cpu_and_gpu() {
        use crate::calibration::{Calibration, Framing, Lens};
        use crate::projection::Cylinder;
        #[cfg(feature = "gpu")]
        use crate::render::renderer::InputFormat;
        use crate::source::StreamLayout;
        use crate::stitch::CpuExecutor;
        #[cfg(feature = "gpu")]
        use crate::stitch::{GpuExecutor, GpuExecutorConfig};

        let (stream_w, stream_h) = (256u32, 128u32);
        let (tile_w, tile_h) = (128u32, 128u32);
        let layout = StreamLayout::stacked_grid(tile_w, tile_h, 1, 2, 1).unwrap();
        let cal = Calibration::new(
            vec![Lens::flat(tile_w, tile_h)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );

        // Left tile [0..128): bright white (235) along both seam edges [0..24) and [104..128),
        // black (0) in the interior [24..104). Right neighbor tile [128..256): black (0).
        let mut y_plane = vec![0u8; (stream_w * stream_h) as usize];
        for py in 0..stream_h {
            for px in 0..tile_w {
                if !(24..104).contains(&px) {
                    y_plane[(py * stream_w + px) as usize] = 235;
                }
            }
        }
        let uv_plane = vec![128u8; (stream_w * (stream_h / 2)) as usize];

        // Look straight at the ±180° seam (all rays fall within ±25° of ±180°, well inside
        // the white seam strips [0..24) and [104..128)). Test both unminified and minified viewports.
        let pose = RenderPose {
            yaw: std::f32::consts::PI,
            pitch: 0.0,
            fov_degrees: 45.0,
        };
        for vp in [
            ViewportSize {
                width: 64,
                height: 64,
            },
            ViewportSize {
                width: 24,
                height: 24,
            },
        ] {
            let cpu = CpuExecutor::new(cal.clone(), vp.clone(), layout.clone(), true).unwrap();
            let cpu_rgba = cpu
                .stitch_nv12(
                    &[Nv12Planes {
                        y: &y_plane,
                        uv: &uv_plane,
                    }],
                    pose,
                )
                .unwrap();
            for (idx, px) in cpu_rgba.chunks_exact(4).enumerate() {
                assert!(
                    px[0] >= 220 && px[1] >= 220 && px[2] >= 220,
                    "CPU {}x{} seam pixel {idx} darkened/blackened: {:?}",
                    vp.width,
                    vp.height,
                    px
                );
            }

            #[cfg(feature = "gpu")]
            if let Some(gpu) = gpu_or_skip() {
                let mut cfg =
                    GpuExecutorConfig::new(cal.clone(), layout.clone(), InputFormat::Nv12);
                cfg.viewport_size = vp.clone();
                cfg.full_range = true;
                let mut gpu_exec = GpuExecutor::new(gpu, cfg).unwrap();
                let gpu_rgba = gpu_exec
                    .stitch_chart_nv12(
                        &[Nv12Planes {
                            y: &y_plane,
                            uv: &uv_plane,
                        }],
                        crate::projection::SphericalMap::Perspective(pose),
                    )
                    .unwrap();
                for (idx, (c, g)) in cpu_rgba
                    .chunks_exact(4)
                    .zip(gpu_rgba.chunks_exact(4))
                    .enumerate()
                {
                    assert!(
                        g[0] >= 220 && g[1] >= 220 && g[2] >= 220,
                        "GPU {}x{} seam pixel {idx} darkened/blackened: {:?}",
                        vp.width,
                        vp.height,
                        g
                    );
                    assert!(
                        c[0].abs_diff(g[0]) <= 8,
                        "CPU vs GPU {}x{} seam pixel {idx} mismatch: cpu={:?} gpu={:?}",
                        vp.width,
                        vp.height,
                        c,
                        g
                    );
                }
            }
        }
    }
}
