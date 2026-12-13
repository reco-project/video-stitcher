//! Stitch backends: CPU software gather and unified GPU wgpu pipeline.
//!
//! [`Executor`] selects directly between [`CpuExecutor`] (always available,
//! wgpu-free) and `GpuExecutor` (behind the `gpu` feature). [`SurfaceMap`]
//! and [`BlendRule`] remain the minimal geometry seam exported to `projection/`.

mod cpu;
#[cfg(feature = "gpu")]
mod gpu;

pub use cpu::CpuExecutor;
#[cfg(feature = "gpu")]
pub use gpu::{GpuExecutor, GpuExecutorConfig};

use crate::calibration::{Calibration, Projection};
use crate::geometry::RenderPose;
#[cfg(feature = "gpu")]
use crate::gpu::GpuError;
use crate::projection::SphericalMap;
#[cfg(feature = "gpu")]
use crate::render::PipelineError;
use crate::render::color::YuvColor;
use crate::render::planes::Nv12Planes;
use crate::render::viewport::ViewportSize;
use crate::source::StreamLayout;

/// Errors a stitch backend can return.
#[derive(Debug, Clone, thiserror::Error)]
pub enum StitchError {
    /// The GPU pipeline failed to record or upload a frame.
    #[cfg(feature = "gpu")]
    #[error("gpu pipeline: {0}")]
    Pipeline(#[from] PipelineError),
    /// The GPU readback failed.
    #[cfg(feature = "gpu")]
    #[error("gpu readback: {0}")]
    Readback(#[from] GpuError),
    /// The projection is CPU-only: it has no GPU program to bind.
    #[cfg(feature = "gpu")]
    #[error("projection '{projection}' has no GPU program yet; construct the CPU executor instead")]
    NoGpuProgram {
        /// Name of the CPU-only projection.
        projection: &'static str,
    },
    /// Backend configuration is invalid (e.g. degenerate dimensions).
    #[error("invalid stitch config: {0}")]
    InvalidConfig(String),
    /// A source plane is smaller than the configured frame size.
    #[error("frame size mismatch: plane has {actual} bytes, need at least {expected}")]
    FrameSizeMismatch {
        /// Minimum bytes the plane must contain for the configured dimensions.
        expected: usize,
        /// Bytes the supplied plane actually contains.
        actual: usize,
    },
}

/// Closed stitch backend dispatch: CPU software gather or unified GPU pipeline.
pub enum Executor {
    /// Pure-Rust software stitch (always available, wgpu-free).
    Cpu(Box<CpuExecutor>),
    /// Unified wgpu backend (pipelines, uploads, native staging, delivery, preview).
    #[cfg(feature = "gpu")]
    Gpu(Box<GpuExecutor>),
}

impl Executor {
    /// Stitch one NV12 frame set to tightly packed RGBA at the configured output size.
    pub fn stitch(
        &mut self,
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        match self {
            Executor::Cpu(c) => c.stitch(planes, pose),
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.stitch(planes, pose),
        }
    }

    /// Output dimensions `(width, height)` in pixels.
    pub fn output_dims(&self) -> (u32, u32) {
        match self {
            Executor::Cpu(c) => c.output_dims(),
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.output_dims(),
        }
    }

    /// Short backend name for logs and diagnostics.
    pub fn name(&self) -> &'static str {
        match self {
            Executor::Cpu(c) => c.name(),
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.name(),
        }
    }

    /// The GPU backend when active.
    #[cfg(feature = "gpu")]
    pub fn gpu(&self) -> Option<&GpuExecutor> {
        match self {
            Executor::Gpu(g) => Some(g),
            Executor::Cpu(_) => None,
        }
    }

    /// Mutable [`Self::gpu`].
    #[cfg(feature = "gpu")]
    pub fn gpu_mut(&mut self) -> Option<&mut GpuExecutor> {
        match self {
            Executor::Gpu(g) => Some(g),
            Executor::Cpu(_) => None,
        }
    }

    /// The active calibration document.
    pub fn calibration(&self) -> &Calibration {
        match self {
            Executor::Cpu(c) => &c.calib,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.calibration(),
        }
    }

    /// The output viewport dimensions.
    pub fn viewport_size(&self) -> &ViewportSize {
        match self {
            Executor::Cpu(c) => &c.viewport_size,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.viewport_size(),
        }
    }

    /// The projection in effect on either backend.
    pub(crate) fn projection(&self) -> &Projection {
        match self {
            Executor::Cpu(c) => &c.calib.projection,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.projection(),
        }
    }

    /// Physical-stream-to-logical-camera layout configured on this backend.
    pub fn stream_layout(&self) -> &StreamLayout {
        match self {
            Executor::Cpu(c) => &c.stream_layout,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.stream_layout(),
        }
    }

    /// Physical stream frame dimensions `(width, height)`.
    pub fn source_sizes(&self) -> &[(u32, u32)] {
        &self.stream_layout().stream_sizes
    }

    /// Resize the output viewport. Returns the accepted `(width, height)`, or
    /// `None` when the request was rejected.
    pub fn resize(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        match self {
            Executor::Cpu(c) => {
                if width == 0 || height == 0 {
                    log::warn!("resize({width}, {height}) ignored: dimensions must be non-zero");
                    return None;
                }
                c.viewport_size.width = width;
                c.viewport_size.height = height;
                Some((width, height))
            }
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.resize(width, height),
        }
    }

    /// Whether source YUV uses full-range (0-255) quantization rather than limited range.
    pub fn set_full_range(&mut self, full_range: bool) {
        match self {
            Executor::Cpu(c) => c.color.full_range = full_range,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.set_full_range(full_range),
        }
    }

    pub(crate) fn set_source_color(&mut self, color: YuvColor) {
        match self {
            Executor::Cpu(c) => c.color = color,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.set_source_color(color),
        }
    }

    /// Configure clockwise camera rotations in degrees (`0`, `90`, `180`, `270`)
    /// at GPU sample time (no-op after validation on CPU).
    pub fn set_camera_rotations(&mut self, rotations: &[i32]) -> Result<(), StitchError> {
        match self {
            Executor::Cpu(_) => {
                for &deg in rotations {
                    if !matches!(deg.rem_euclid(360), 0 | 90 | 180 | 270) {
                        return Err(StitchError::InvalidConfig(format!(
                            "unsupported camera rotation {deg}°"
                        )));
                    }
                }
                if rotations.iter().any(|&deg| deg.rem_euclid(360) != 0) {
                    log::warn!(
                        "set_camera_rotations({rotations:?}) ignored on the CPU executor - \
                         host sources rotate frames at decode"
                    );
                }
                Ok(())
            }
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.set_camera_rotations(rotations).map_err(StitchError::from),
        }
    }

    /// Toggle the seam debug overlay line (GPU-only visualization aid).
    pub fn set_show_seam_line(&mut self, show: bool) {
        match self {
            Executor::Cpu(_) => {
                let _ = show;
            }
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.set_show_seam_line(show),
        }
    }

    /// Override the output projection chart (`Panini` / `Equirectangular` / `Cylinder`).
    pub fn set_output_chart_override(
        &mut self,
        chart: Option<SphericalMap>,
    ) -> Result<(), StitchError> {
        match self {
            Executor::Cpu(c) => c.set_output_chart_override(chart),
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g
                .set_output_chart_override(chart)
                .map_err(StitchError::from),
        }
    }

    /// Install a calibration already validated against the active engine's input layout.
    pub(crate) fn apply_calibration(&mut self, calibration: Calibration) {
        match self {
            Executor::Cpu(c) => c.calib = calibration,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.apply_calibration(calibration),
        }
    }
}

/// How one projection surface composites over earlier covered surfaces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BlendRule {
    /// Fully replaces whatever is underneath wherever this surface covers.
    Opaque,
    /// Direct sequential blend factor carried in [`SurfaceUv::edge`] (`[0, 1]`).
    Weight,
}

impl BlendRule {
    /// Nominal blend factor for a covered pixel composited over an earlier surface.
    pub fn alpha(&self, edge: f64) -> f64 {
        match *self {
            BlendRule::Opaque => 1.0,
            BlendRule::Weight => edge.clamp(0.0, 1.0),
        }
    }

    /// Effective blend factor in surface order.
    pub fn composite_alpha(&self, edge: f64, _has_base: bool) -> f64 {
        self.alpha(edge)
    }
}

/// A source-camera sample location produced by a [`SurfaceMap`].
#[derive(Debug, Clone, Copy)]
pub struct SurfaceUv {
    /// Normalised camera UV in `[0, 1]`.
    pub u: f64,
    /// Normalised camera UV in `[0, 1]`.
    pub v: f64,
    /// Seam coordinate used by the compositor's blend rule.
    pub edge: f64,
}

/// The projection seam: a per-output-pixel inverse map for one source surface.
pub trait SurfaceMap: Send + Sync {
    /// Map a view-plane point in normalized device coordinates to source-camera UV.
    fn sample_uv(&self, ndc: [f64; 2]) -> Option<SurfaceUv>;

    /// Conservatively certify source support throughout a continuous NDC rectangle.
    fn covers_ndc(&self, min: [f64; 2], max: [f64; 2], rotation_bound: f64) -> bool;
}

/// Shared test fixtures and GPU acquisition for stitch tests.
#[cfg(test)]
pub(crate) mod test_support {
    #![cfg_attr(not(feature = "gpu"), allow(dead_code))]

    use crate::calibration::{Calibration, Framing, Lens};
    #[cfg(feature = "gpu")]
    use crate::gpu::{GpuContext, GpuError};
    use crate::projection::CameraRig;

    /// Two-camera calibration (shared dims, mild fisheye, 60° yaw separation).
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

    /// Synthetic NV12 frame: horizontal luma gradient + flat mid-grey chroma.
    pub fn nv12(w: u32, h: u32, bias: u8) -> (Vec<u8>, Vec<u8>) {
        let y: Vec<u8> = (0..w * h)
            .map(|i| ((i % w) as usize * 255 / w as usize) as u8)
            .map(|val| val.saturating_add(bias))
            .collect();
        let uv = vec![128u8; (w * (h / 2)) as usize];
        (y, uv)
    }

    /// Acquire a shared GPU context, or `None` to skip unless `RECO_REQUIRE_GPU` is set.
    #[cfg(feature = "gpu")]
    pub fn gpu_or_skip() -> Option<GpuContext> {
        static SHARED_GPU: std::sync::OnceLock<Result<GpuContext, GpuError>> =
            std::sync::OnceLock::new();
        let result = SHARED_GPU.get_or_init(GpuContext::new_blocking).clone();
        gpu_result_or_skip(result)
    }

    /// Acquire a GPU context with custom device limits on the shared instance/adapter.
    #[cfg(feature = "gpu")]
    pub fn gpu_with_test_limits(limits: wgpu::Limits) -> Option<GpuContext> {
        let shared = gpu_or_skip()?;
        gpu_result_or_skip(shared.with_limits_blocking(limits))
    }

    /// Acquire a dedicated `wgpu::Device` on the shared instance/adapter.
    #[cfg(feature = "gpu")]
    #[allow(dead_code)]
    pub fn gpu_dedicated_device() -> Option<GpuContext> {
        let shared = gpu_or_skip()?;
        let limits = shared.device().limits();
        gpu_result_or_skip(shared.with_limits_blocking(limits))
    }

    /// Apply the adapter availability rule to custom test contexts.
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

    /// Per-channel RGB agreement between GPU reference and CPU candidate RGBA buffers.
    pub struct Agreement {
        pub mean: f64,
        pub pct_over: f64,
        pub max: u32,
    }

    /// Threshold separating rounding noise from structural geometry/coverage divergence.
    pub const DIVERGENCE_LSB: i32 = 16;

    impl Agreement {
        pub fn compare(reference: &[u8], candidate: &[u8]) -> Self {
            assert_eq!(reference.len(), candidate.len());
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

        pub fn assert_within(&self, bounds: AgreementBounds, label: &str) {
            eprintln!(
                "[{label}] mean={:.3} >{DIVERGENCE_LSB}:{:.4}% max={}",
                self.mean, self.pct_over, self.max
            );
            assert!(
                self.mean < bounds.max_mean,
                "{label}: mean RGB diff {:.3} exceeds {:.3}",
                self.mean,
                bounds.max_mean
            );
            assert!(
                self.pct_over < bounds.max_pct_over,
                "{label}: {:.4}% of channels off by >{DIVERGENCE_LSB} exceeds {:.4}%",
                self.pct_over,
                bounds.max_pct_over
            );
        }
    }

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

    #[cfg(feature = "gpu")]
    use super::test_support::{Agreement, AgreementBounds, gpu_or_skip};
    use super::test_support::{calib, nv12};
    use super::*;
    use crate::calibration::{Framing, Lens};
    use crate::projection::{CameraRig, Cylinder};
    #[cfg(feature = "gpu")]
    use crate::projection::{Equirectangular, Panini, RigCamera};
    #[cfg(feature = "gpu")]
    use crate::render::renderer::InputFormat;

    fn vp(width: u32, height: u32) -> ViewportSize {
        ViewportSize { width, height }
    }

    fn pose(yaw: f32, pitch: f32, fov_degrees: f32) -> RenderPose {
        RenderPose {
            yaw,
            pitch,
            fov_degrees,
        }
    }

    fn eval_single_tap(
        maps: &[(Box<dyn SurfaceMap>, BlendRule)],
        y_planes: &[&[u8]],
        sizes: &[(u32, u32)],
        ndc: [f64; 2],
    ) -> Option<f64> {
        let (mut val, mut cov) = (0.0, false);
        for (idx, (map, rule)) in maps.iter().enumerate() {
            if let Some(s) = map.sample_uv(ndc) {
                let c = sample_full_range_luma(y_planes[idx], sizes[idx].0, sizes[idx].1, s.u, s.v);
                val = if !cov {
                    cov = true;
                    c
                } else {
                    val + (c - val) * rule.alpha(s.edge)
                };
            }
        }
        cov.then_some(val)
    }

    fn solid_nv12(w: u32, h: u32, y_val: u8) -> (Vec<u8>, Vec<u8>) {
        (
            vec![y_val; (w * h) as usize],
            vec![128u8; (w * (h / 2)) as usize],
        )
    }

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

    fn checker_nv12(w: u32, h: u32) -> (Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; (w * h) as usize];
        for j in 0..h {
            for i in 0..w {
                y[(j * w + i) as usize] = if ((i / 3) + (j / 3)) % 2 == 0 {
                    220
                } else {
                    30
                };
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

    fn line_grid_nv12(w: u32, h: u32, floor: u8) -> (Vec<u8>, Vec<u8>) {
        let mut y = vec![floor; (w * h) as usize];
        for py in 0..h {
            for px in 0..w {
                y[(py * w + px) as usize] = if (px % 11) < 2 || (py % 13) < 2 {
                    245
                } else if ((px + py) % 17) < 2 {
                    205
                } else {
                    floor
                };
            }
        }
        (y, vec![128u8; (w * (h / 2)) as usize])
    }

    fn sample_full_range_luma(y: &[u8], w: u32, h: u32, u: f64, v: f64) -> f64 {
        let fx = (u * f64::from(w) - 0.5).clamp(0.0, f64::from(w - 1));
        let fy = (v * f64::from(h) - 0.5).clamp(0.0, f64::from(h - 1));
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w as usize - 1), (y0 + 1).min(h as usize - 1));
        let (dx, dy) = (fx - x0 as f64, fy - y0 as f64);
        let at = |x: usize, row: usize| f64::from(y[row * w as usize + x]);
        let top = at(x0, y0) * (1.0 - dx) + at(x1, y0) * dx;
        let bot = at(x0, y1) * (1.0 - dx) + at(x1, y1) * dx;
        top * (1.0 - dy) + bot * dy
    }

    fn mixed_aspect_tilted_blend_calib() -> (Calibration, [(u32, u32); 2], RenderPose) {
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
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.15),
            Framing {
                yaw: 0.0,
                tilt: 0.12,
                roll: -0.08,
            },
        );
        (
            cal,
            [(256, 144), (256, 192)],
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 112.0,
            },
        )
    }

    fn lens_boundary_blend_calib() -> (Calibration, [(u32, u32); 2], RenderPose) {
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
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.15),
            Framing::default(),
        );
        (
            cal,
            [(256, 144), (256, 144)],
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 95.0,
            },
        )
    }

    fn depth_clip_blend_calib() -> (Calibration, [(u32, u32); 2], RenderPose) {
        let lens = Lens::fisheye(
            256,
            144,
            120.0,
            120.0,
            128.0,
            72.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.2),
            Framing::default(),
        );
        (
            cal,
            [(256, 144), (256, 144)],
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 110.0,
            },
        )
    }

    #[cfg(feature = "gpu")]
    fn render_gpu_nv12(
        cal: &Calibration,
        viewport_size: &ViewportSize,
        source_sizes: &[(u32, u32)],
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
        full_range: bool,
    ) -> Option<Vec<u8>> {
        let gpu = gpu_or_skip()?;
        let mut config =
            GpuExecutorConfig::new(cal.clone(), source_sizes.to_vec(), InputFormat::Nv12);
        config.viewport_size = viewport_size.clone();
        config.full_range = full_range;
        let mut exec = GpuExecutor::new(gpu, config).expect("GPU executor");
        Some(exec.stitch(planes, pose).expect("GPU stitch"))
    }

    #[cfg(feature = "gpu")]
    fn gpu_cpu_rgba(
        cal: &Calibration,
        viewport_size: &ViewportSize,
        cam: (u32, u32),
        left: Nv12Planes<'_>,
        right: Nv12Planes<'_>,
        pose: RenderPose,
        full_range: bool,
    ) -> Option<(Vec<u8>, Vec<u8>)> {
        let sizes = [cam; 2];
        let gpu_rgba =
            render_gpu_nv12(cal, viewport_size, &sizes, &[left, right], pose, full_range)?;
        let cpu = CpuExecutor::new(
            cal.clone(),
            viewport_size.clone(),
            sizes.to_vec(),
            full_range,
        )
        .unwrap();
        let cpu_rgba = cpu.stitch_nv12(&[left, right], pose).unwrap();
        Some((gpu_rgba, cpu_rgba))
    }

    #[test]
    fn cpu_backend_contract_determinism_and_blend_rule() {
        assert_eq!(BlendRule::Opaque.alpha(-1.0), 1.0);
        assert_eq!(BlendRule::Opaque.composite_alpha(0.0, false), 1.0);
        assert_eq!(BlendRule::Weight.alpha(-0.2), 0.0);
        assert_eq!(BlendRule::Weight.alpha(0.4), 0.4);
        assert_eq!(BlendRule::Weight.alpha(1.5), 1.0);
        assert_eq!(BlendRule::Weight.composite_alpha(0.4, true), 0.4);

        let (w, h) = (96u32, 54u32);
        let mut backend = CpuExecutor::new(
            calib(w, h),
            ViewportSize {
                width: w,
                height: h,
            },
            vec![(w, h); 2],
            false,
        )
        .unwrap();
        assert_eq!(backend.output_dims(), (w, h));
        assert_eq!(backend.name(), "cpu");

        let (ly, luv) = nv12(w, h, 0);
        let (ry, ruv) = nv12(w, h, 40);
        let frames = [
            Nv12Planes { y: &ly, uv: &luv },
            Nv12Planes { y: &ry, uv: &ruv },
        ];
        let a = backend.stitch(&frames, RenderPose::default()).unwrap();
        let b = backend.stitch(&frames, RenderPose::default()).unwrap();
        assert_eq!(a.len(), (w * h * 4) as usize);
        assert_eq!(a, b);
        assert!(a.iter().skip(3).step_by(4).all(|&alpha| alpha == 255));
        assert!(
            a.chunks_exact(4)
                .any(|p| p[0] != 0 || p[1] != 0 || p[2] != 0)
        );

        let short = [0u8; 10];
        let bad = Nv12Planes {
            y: &short,
            uv: &short,
        };
        assert!(matches!(
            backend.stitch(&[bad, bad], RenderPose::default()),
            Err(StitchError::FrameSizeMismatch { .. })
        ));
    }

    #[test]
    fn clamped_poses_render_no_black_edges() {
        use crate::core::StitchCore;

        let (cam_w, cam_h) = (256u32, 144u32);
        let (out_w, out_h) = (192u32, 108u32);
        let (gray_y, gray_uv) = solid_nv12(cam_w, cam_h, 128);
        let planes = Nv12Planes {
            y: &gray_y,
            uv: &gray_uv,
        };
        for &(tilt, roll, fov_factors) in &[
            (0.0f64, 0.0f64, &[0.9f32][..]),
            (0.15, 0.0, &[0.9]),
            (0.33, 0.0, &[0.9]),
            (0.33, 0.12, &[0.9, 0.5]),
        ] {
            let mut cal = calib(cam_w, cam_h);
            cal.framing.tilt = tilt;
            cal.framing.roll = roll;
            let vp = ViewportSize {
                width: out_w,
                height: out_h,
            };
            let sizes = vec![(cam_w, cam_h); cal.projection.camera_count()];
            let mut backend =
                CpuExecutor::new(cal.clone(), vp.clone(), sizes.clone(), false).unwrap();
            let mut core = StitchCore::new(Executor::Cpu(Box::new(
                CpuExecutor::new(cal, vp, sizes, false).unwrap(),
            )))
            .unwrap();
            let cap = core.prepare_coverage().unwrap();
            for &fov_factor in fov_factors {
                let fov = (cap * fov_factor).min(60.0);
                for &(wy, wp) in &[
                    (0.0f32, 0.0f32),
                    (-3.0, -1.5),
                    (-3.0, 1.5),
                    (3.0, -1.5),
                    (3.0, 1.5),
                    (0.0, -1.5),
                    (0.0, 1.5),
                    (-3.0, 0.0),
                    (3.0, 0.0),
                ] {
                    let requested =
                        core.calibration()
                            .world_to_render_pose(crate::geometry::WorldPose {
                                yaw: wy,
                                pitch: wp,
                                fov_degrees: fov,
                            });
                    let pose = core.constrain_render_pose(requested, requested).unwrap();
                    let rgba = backend.stitch(&[planes, planes], pose).unwrap();
                    let black = rgba
                        .chunks_exact(4)
                        .filter(|p| p[0] < 2 && p[1] < 2 && p[2] < 2)
                        .count();
                    assert_eq!(
                        black, 0,
                        "black pixels at tilt={tilt} roll={roll} fov={fov:.1} target=({wy},{wp})"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_matches_gpu_across_regimes_formats_checker_and_oracle_self_test() {
        let Some(gpu) = gpu_or_skip() else { return };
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
        let base = calib(cam_w, cam_h);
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
        let calib_framing = |yaw: f64, tilt: f64, roll: f64| {
            let mut c = calib(cam_w, cam_h);
            c.framing = Framing { yaw, tilt, roll };
            c
        };
        let mixed_aspect = |camera: usize| {
            let mut c = calib_framing(0.0, 0.26, -0.12);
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

        let (ly, luv) = textured_nv12(cam_w, cam_h, 0.0);
        let (ry, ruv) = textured_nv12(cam_w, cam_h, 1.3);
        let left = Nv12Planes { y: &ly, uv: &luv };
        let right = Nv12Planes { y: &ry, uv: &ruv };

        for (label, cal, vp, case_pose, fr) in [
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
                "non-16:9",
                base.clone(),
                cfg(144, 108),
                pose(0.1, -0.05, 75.0),
                false,
            ),
            (
                "tilt+roll",
                calib_framing(0.0, 0.26, 0.12),
                cfg(192, 108),
                pose(0.6, 0.0, 75.0),
                false,
            ),
            (
                "mixed-cam0",
                mixed_aspect(0),
                cfg(192, 108),
                pose(-0.6, 0.12, 95.0),
                false,
            ),
            (
                "mixed-cam1",
                mixed_aspect(1),
                cfg(144, 108),
                pose(0.6, -0.12, 95.0),
                false,
            ),
            (
                "mixed-rot+",
                mixed_rotated(0, 1.0),
                cfg(192, 108),
                pose(-0.6, 0.12, 95.0),
                false,
            ),
            (
                "mixed-rot-",
                mixed_rotated(1, -1.0),
                cfg(144, 108),
                pose(0.6, -0.12, 95.0),
                false,
            ),
            (
                "framing-yaw-",
                calib_framing(-0.4, 0.0, 0.0),
                cfg(192, 108),
                pose(0.0, 0.0, 75.0),
                false,
            ),
            (
                "framing-yaw+",
                calib_framing(0.4, 0.0, 0.0),
                cfg(192, 108),
                pose(0.0, 0.0, 75.0),
                false,
            ),
            (
                "fov-160",
                base.clone(),
                cfg(192, 108),
                pose(0.0, 0.0, 160.0),
                false,
            ),
        ] {
            let (g, c) =
                gpu_cpu_rgba(&cal, &vp, (cam_w, cam_h), left, right, case_pose, fr).unwrap();
            Agreement::compare(&g, &c).assert_within(AgreementBounds::DEFAULT, label);
        }

        // High-frequency checker locks sampler coordinate conventions.
        let (cy, cuv) = checker_nv12(cam_w, cam_h);
        let checker = Nv12Planes { y: &cy, uv: &cuv };
        let (g, c) = gpu_cpu_rgba(
            &base,
            &cfg(192, 108),
            (cam_w, cam_h),
            checker,
            checker,
            pose(0.05, -0.03, 75.0),
            false,
        )
        .unwrap();
        Agreement::compare(&g, &c).assert_within(AgreementBounds::DEFAULT, "high-freq");

        // Black uncovered margin must agree on CPU and GPU.
        let (g, c) = gpu_cpu_rgba(
            &base,
            &cfg(192, 108),
            (cam_w, cam_h),
            left,
            right,
            pose(0.0, 0.0, 140.0),
            false,
        )
        .unwrap();
        let (mut gpu_black, mut leak) = (0u32, 0u32);
        for (gp, cp) in g.chunks_exact(4).zip(c.chunks_exact(4)) {
            if gp[0] == 0 && gp[1] == 0 && gp[2] == 0 {
                gpu_black += 1;
                if cp[0] > 8 || cp[1] > 8 || cp[2] > 8 {
                    leak += 1;
                }
            }
        }
        assert!(gpu_black > 0);
        assert!((100.0 * leak as f64 / gpu_black as f64) < 1.0);

        // Oracle self-test: ~1px yaw offset must blow past AgreementBounds::DEFAULT.
        let probe_pose = pose(0.10, -0.05, 75.0);
        let (g, c) = gpu_cpu_rgba(
            &base,
            &cfg(192, 108),
            (cam_w, cam_h),
            left,
            right,
            probe_pose,
            false,
        )
        .unwrap();
        Agreement::compare(&g, &c).assert_within(AgreementBounds::DEFAULT, "probe-correct");
        let cpu =
            CpuExecutor::new(base.clone(), cfg(192, 108), vec![(cam_w, cam_h); 2], false).unwrap();
        let perturbed = cpu
            .stitch_nv12(
                &[left, right],
                RenderPose {
                    yaw: probe_pose.yaw + 0.01,
                    ..probe_pose
                },
            )
            .unwrap();
        assert!(Agreement::compare(&g, &perturbed).mean > AgreementBounds::DEFAULT.max_mean);

        // YUV420P separate-plane chroma sampler agreement.
        let yuv_frames: Vec<_> = [(&ly, &luv), (&ry, &ruv)]
            .into_iter()
            .map(|(y, uv)| {
                std::sync::Arc::new(crate::source::Yuv420pData {
                    size: (cam_w, cam_h),
                    y: y.clone(),
                    u: uv.iter().step_by(2).copied().collect(),
                    v: uv.iter().skip(1).step_by(2).copied().collect(),
                })
            })
            .collect();
        let yuv_planes: Vec<_> = yuv_frames.iter().map(|f| f.as_planes()).collect();
        let cpu_rgba = cpu.stitch_yuv(&yuv_planes, probe_pose).unwrap();
        let mut gpu_exec = GpuExecutor::new(
            gpu,
            GpuExecutorConfig {
                viewport_size: cfg(192, 108),
                ..GpuExecutorConfig::new(
                    base.clone(),
                    vec![(cam_w, cam_h); 2],
                    InputFormat::Yuv420p,
                )
            },
        )
        .unwrap();
        let cmd = gpu_exec
            .render_frame_set(&crate::source::FrameSet::Yuv420p(yuv_frames), probe_pose)
            .unwrap();
        let gpu_rgba =
            crate::gpu::readback_rgba_sync(gpu_exec.gpu(), gpu_exec.render_target(), Some(cmd))
                .unwrap();
        Agreement::compare(&gpu_rgba, &cpu_rgba).assert_within(AgreementBounds::DEFAULT, "yuv420p");
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_and_gpu_backends_agree_with_seam_offset() {
        let Some(gpu) = gpu_or_skip() else { return };
        let (cam_w, cam_h) = (192u32, 108u32);
        let vp = ViewportSize {
            width: 160,
            height: 90,
        };
        let base_calib = calib(cam_w, cam_h);
        let (ly, luv) = nv12(cam_w, cam_h, 0);
        let (ry, ruv) = nv12(cam_w, cam_h, 80);
        let frames = [
            Nv12Planes { y: &ly, uv: &luv },
            Nv12Planes { y: &ry, uv: &ruv },
        ];
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 65.0,
        };
        let sizes = vec![(cam_w, cam_h); 2];
        let mut cpu = Executor::Cpu(Box::new(
            CpuExecutor::new(base_calib.clone(), vp.clone(), sizes.clone(), false).unwrap(),
        ));
        let mut gpu_exec = Executor::Gpu(Box::new(
            GpuExecutor::new(
                gpu,
                GpuExecutorConfig {
                    viewport_size: vp,
                    ..GpuExecutorConfig::new(base_calib.clone(), sizes, InputFormat::Nv12)
                },
            )
            .unwrap(),
        ));

        let zero_cpu = cpu.stitch(&frames, pose).unwrap();
        let zero_gpu = gpu_exec.stitch(&frames, pose).unwrap();
        Agreement::compare(&zero_gpu, &zero_cpu)
            .assert_within(AgreementBounds::DEFAULT, "seam_offset 0.0");

        for (blend_width, offset) in [
            (0.08_f32, -0.18_f32),
            (0.08, -0.08),
            (0.08, 0.08),
            (0.08, 0.18),
            (0.0, -0.15),
            (0.0, 0.0),
            (0.0, 0.15),
        ] {
            let mut shifted = base_calib.clone();
            let rig = shifted.projection.camera_rig_mut().unwrap();
            rig.blend_width_rad = blend_width;
            rig.cameras[0].seam_bias_rad = f64::from(offset);
            shifted.validate().unwrap();
            cpu.apply_calibration(shifted.clone());
            gpu_exec.apply_calibration(shifted);
            let c = cpu.stitch(&frames, pose).unwrap();
            let g = gpu_exec.stitch(&frames, pose).unwrap();
            Agreement::compare(&g, &c).assert_within(
                AgreementBounds::DEFAULT,
                &format!("blend={blend_width:.2} seam_bias={offset:+.2}"),
            );
            assert_ne!(g, zero_gpu);
        }

        // Hard-seam continuity at 0.
        let mut hard_zero = base_calib.clone();
        {
            let rig = hard_zero.projection.camera_rig_mut().unwrap();
            rig.blend_width_rad = 0.0;
            rig.cameras[0].seam_bias_rad = 0.0;
        }
        let mut hard_eps = hard_zero.clone();
        hard_eps.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = 1e-4;
        cpu.apply_calibration(hard_zero.clone());
        gpu_exec.apply_calibration(hard_zero);
        let (hz_c, hz_g) = (
            cpu.stitch(&frames, pose).unwrap(),
            gpu_exec.stitch(&frames, pose).unwrap(),
        );
        cpu.apply_calibration(hard_eps.clone());
        gpu_exec.apply_calibration(hard_eps);
        let (he_c, he_g) = (
            cpu.stitch(&frames, pose).unwrap(),
            gpu_exec.stitch(&frames, pose).unwrap(),
        );
        Agreement::compare(&hz_c, &he_c).assert_within(AgreementBounds::DEFAULT, "cpu hard-seam 0");
        Agreement::compare(&hz_g, &he_g).assert_within(AgreementBounds::DEFAULT, "gpu hard-seam 0");

        // Seam debug overlay toggle.
        let mut cal = base_calib;
        cal.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = 0.05;
        cpu.apply_calibration(cal.clone());
        gpu_exec.apply_calibration(cal);
        let cpu_rgba = cpu.stitch(&frames, pose).unwrap();
        gpu_exec.set_show_seam_line(true);
        let debug_gpu = gpu_exec.stitch(&frames, pose).unwrap();
        assert!(
            debug_gpu
                .chunks_exact(4)
                .any(|px| px[0] >= 240 && px[1] <= 55 && px[2] <= 55)
        );
        gpu_exec.set_show_seam_line(false);
        let restored = gpu_exec.stitch(&frames, pose).unwrap();
        Agreement::compare(&restored, &cpu_rgba)
            .assert_within(AgreementBounds::DEFAULT, "show_seam_line disabled");
    }

    #[test]
    fn white_sources_and_overlap_blending_agree_across_boundaries() {
        let viewport = ViewportSize {
            width: 240,
            height: 135,
        };
        let base = mixed_aspect_tilted_blend_calib();
        let mut hard = base.clone();
        hard.0.projection.camera_rig_mut().unwrap().blend_width_rad = 0.0;
        let mut shifted = base.clone();
        shifted.0.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = 0.12;

        // 1. White sources must never dip at covered pixels.
        for (label, (cal, sizes, pose)) in [
            ("feathered", base.clone()),
            ("hard-cut", hard),
            ("shifted-bias", shifted),
            ("lens-boundary", lens_boundary_blend_calib()),
        ] {
            let (ly, luv) = solid_nv12(sizes[0].0, sizes[0].1, 255);
            let (ry, ruv) = solid_nv12(sizes[1].0, sizes[1].1, 255);
            let planes = [
                Nv12Planes { y: &ly, uv: &luv },
                Nv12Planes { y: &ry, uv: &ruv },
            ];
            let cpu = CpuExecutor::new(cal.clone(), viewport.clone(), sizes.to_vec(), true)
                .unwrap()
                .stitch_nv12(&planes, pose)
                .unwrap();
            let maps = cal.surface_maps(&viewport, pose);
            for py in 0..viewport.height {
                for px in 0..viewport.width {
                    let ndc = viewport.pixel_ndc(px, py);
                    if maps.iter().any(|(m, _)| m.sample_uv(ndc).is_some()) {
                        let off = ((py * viewport.width + px) * 4) as usize;
                        assert!(
                            cpu[off] >= 253 && cpu[off + 1] >= 253 && cpu[off + 2] >= 253,
                            "{label} CPU dark seam at ({px},{py})"
                        );
                    }
                }
            }
            #[cfg(feature = "gpu")]
            if let Some(gpu) = render_gpu_nv12(&cal, &viewport, &sizes, &planes, pose, true) {
                Agreement::compare(&gpu, &cpu).assert_within(AgreementBounds::DEFAULT, label);
            }
        }

        // 2. Distinct left/right intensities verify exact overlap blending weights.
        for (label, (cal, sizes, pose)) in [
            ("overlap-mixed-aspect", base),
            ("overlap-lens-boundary", lens_boundary_blend_calib()),
            ("overlap-depth-clip", depth_clip_blend_calib()),
        ] {
            let (ly, luv) = solid_nv12(sizes[0].0, sizes[0].1, 40);
            let (ry, ruv) = solid_nv12(sizes[1].0, sizes[1].1, 240);
            let planes = [
                Nv12Planes { y: &ly, uv: &luv },
                Nv12Planes { y: &ry, uv: &ruv },
            ];
            let cpu = CpuExecutor::new(cal.clone(), viewport.clone(), sizes.to_vec(), true)
                .unwrap()
                .stitch_nv12(&planes, pose)
                .unwrap();
            #[cfg(feature = "gpu")]
            let gpu = render_gpu_nv12(&cal, &viewport, &sizes, &planes, pose, true);

            let maps = cal.surface_maps(&viewport, pose);
            let (mut checked_overlap, mut checked_right) = (0usize, 0usize);
            for py in 0..viewport.height {
                for px in 0..viewport.width {
                    let ndc = viewport.pixel_ndc(px, py);
                    let off = ((py * viewport.width + px) * 4) as usize;
                    match (maps[0].0.sample_uv(ndc), maps[1].0.sample_uv(ndc)) {
                        (Some(_), Some(rs)) => {
                            let alpha = maps[1].1.alpha(rs.edge);
                            if alpha > 0.0 && alpha < 1.0 {
                                let expected = (40.0 + 200.0 * alpha).round() as u8;
                                assert!(cpu[off].abs_diff(expected) <= 1);
                                #[cfg(feature = "gpu")]
                                if let Some(ref g) = gpu {
                                    assert!(g[off].abs_diff(expected) <= 2);
                                }
                                checked_overlap += 1;
                            }
                        }
                        (None, Some(_)) => {
                            assert!(cpu[off].abs_diff(240) <= 1);
                            checked_right += 1;
                        }
                        _ => {}
                    }
                }
            }
            assert!(checked_right > 0);
            if label == "overlap-mixed-aspect" {
                assert!(checked_overlap > 0);
            }
            #[cfg(feature = "gpu")]
            if let Some(ref g) = gpu {
                Agreement::compare(g, &cpu).assert_within(AgreementBounds::DEFAULT, label);
            }
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn s2_all_inputs_x_all_outputs_cpu_matches_gpu() {
        let Some(gpu) = gpu_or_skip() else { return };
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

        let inputs: [(&str, Calibration); 7] = [
            (
                "rig-1cam",
                Calibration::new(vec![lens()], CameraRig::single(), Framing::default()),
            ),
            (
                "rig-2cam",
                Calibration::new(
                    vec![lens(), lens()],
                    CameraRig::dual_yaw(55.0_f64.to_radians(), 0.06),
                    Framing {
                        yaw: 0.04,
                        tilt: -0.06,
                        roll: 0.03,
                    },
                ),
            ),
            (
                "rig-3cam",
                Calibration::new(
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
                ),
            ),
            (
                "rig-4cam",
                Calibration::new(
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
                ),
            ),
            (
                "mono-panini",
                Calibration::new(
                    vec![Lens::flat(cw, ch)],
                    Panini::default(),
                    Framing::default(),
                ),
            ),
            (
                "mono-equirect",
                Calibration::new(
                    vec![Lens::flat(cw, ch)],
                    Equirectangular::full_360(),
                    Framing::default(),
                ),
            ),
            (
                "mono-cylinder",
                Calibration::new(
                    vec![Lens::flat(cw, ch)],
                    Cylinder::symmetric_deg(180.0, 90.0),
                    Framing::default(),
                ),
            ),
        ];

        let sources: Vec<_> = (0..4)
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
            let mut gpu_exec = GpuExecutor::new(
                gpu.clone(),
                GpuExecutorConfig {
                    viewport_size: vp.clone(),
                    ..GpuExecutorConfig::new(cal, sizes, InputFormat::Nv12)
                },
            )
            .unwrap();
            for (out_name, chart) in charts {
                let cpu_rgba = cpu_exec.stitch_chart_nv12(&planes, chart).unwrap();
                let gpu_rgba = gpu_exec.stitch_chart_nv12(&planes, chart).unwrap();
                Agreement::compare(&gpu_rgba, &cpu_rgba).assert_within(
                    AgreementBounds::DEFAULT,
                    &format!("{in_name} -> {out_name}"),
                );
            }
            if in_name == "mono-equirect" {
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
    #[cfg(feature = "gpu")]
    fn cylinder_gpu_matches_cpu_mapping_and_rejects_invalid_frames() {
        let Some(gpu) = gpu_or_skip() else { return };
        let (w, h) = (192, 108);
        let (y, uv) = nv12(w, h, 0);
        let frame = Nv12Planes { y: &y, uv: &uv };
        let (white_y, white_uv) = solid_nv12(w, h, 200);
        let white = Nv12Planes {
            y: &white_y,
            uv: &white_uv,
        };
        for (out_w, out_h, vfov_deg, arc, full_range) in [
            (80, 48, 90.0, 90.0, false),
            (80, 48, 90.0, 180.0, true),
            (48, 80, 70.0, 270.0, false),
            (48, 80, 70.0, 360.0, true),
        ] {
            let cal = Calibration::new(
                vec![Lens::flat(w, h)],
                Cylinder::symmetric_deg(arc, vfov_deg),
                Framing {
                    yaw: 0.0,
                    tilt: 0.21,
                    roll: -0.15,
                },
            );
            let viewport = vp(out_w, out_h);
            let mut cpu =
                CpuExecutor::new(cal.clone(), viewport.clone(), vec![(w, h)], full_range).unwrap();
            let mut render = GpuExecutor::new(
                gpu.clone(),
                GpuExecutorConfig {
                    viewport_size: viewport,
                    full_range,
                    ..GpuExecutorConfig::new(cal, vec![(w, h)], InputFormat::Nv12)
                },
            )
            .unwrap();
            for yaw in [0.0, -0.6, 0.7, 3.1] {
                let p = pose(yaw, 0.15, 65.0);
                let actual = render.stitch(&[frame], p).unwrap();
                let expected = cpu.stitch(&[frame], p).unwrap();
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.abs_diff(*b) <= 2)
                );
                Agreement::compare(&actual, &expected).assert_within(
                    AgreementBounds::DEFAULT,
                    &format!("cylinder arc={arc} yaw={yaw} full={full_range}"),
                );
                let actual_mask = render.stitch(&[white], p).unwrap();
                let expected_mask = cpu.stitch(&[white], p).unwrap();
                assert!(
                    actual_mask
                        .chunks_exact(4)
                        .zip(expected_mask.chunks_exact(4))
                        .all(|(a, b)| (a[0] == 0) == (b[0] == 0))
                );
            }
            assert!(render.stitch(&[], RenderPose::default()).is_err());
            assert!(
                render
                    .stitch(&[frame, frame], RenderPose::default())
                    .is_err()
            );
            assert!(
                render
                    .stitch(&[Nv12Planes { y: &[0], uv: &[0] }], RenderPose::default())
                    .is_err()
            );
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn preview_view_matches_batch_target_for_each_projection_and_format() {
        use crate::source::{FrameSet, Nv12Data, Yuv420pData};

        let Some(gpu) = gpu_or_skip() else { return };
        let (w, h) = (192, 108);
        let cylinder = Calibration::new(
            vec![Lens::flat(w, h)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing {
                yaw: 0.0,
                tilt: 0.2,
                roll: -0.15,
            },
        );
        for cal in [calib(w, h), cylinder] {
            for format in [InputFormat::Nv12, InputFormat::Yuv420p] {
                let count = cal.projection.camera_count();
                let frames = if format == InputFormat::Nv12 {
                    FrameSet::Nv12(
                        (0..count)
                            .map(|c| {
                                let (y, uv) = nv12(w, h, c as u8 * 30);
                                Nv12Data {
                                    size: (w, h),
                                    y,
                                    uv,
                                }
                                .into()
                            })
                            .collect(),
                    )
                } else {
                    FrameSet::Yuv420p(
                        (0..count)
                            .map(|c| {
                                let (y, uv) = nv12(w, h, c as u8 * 30);
                                Yuv420pData {
                                    size: (w, h),
                                    y,
                                    u: uv.iter().step_by(2).copied().collect(),
                                    v: uv.iter().skip(1).step_by(2).copied().collect(),
                                }
                                .into()
                            })
                            .collect(),
                    )
                };
                let preview_inputs = match &frames {
                    FrameSet::Yuv420p(cams) => FrameSet::Yuv420p(cams.clone()),
                    FrameSet::Nv12(cams) => FrameSet::Nv12(cams.clone()),
                    _ => unreachable!(),
                };
                let mut exec = GpuExecutor::new(
                    gpu.clone(),
                    GpuExecutorConfig::new(cal.clone(), vec![(w, h); count], format),
                )
                .unwrap();
                let prepared = exec
                    .prepare_preview_frame(preview_inputs, Default::default(), &[0; 2])
                    .unwrap();
                for (width, height) in [(80, 48), (48, 80)] {
                    exec.resize(width, height).unwrap();
                    for (bad_w, bad_h) in [(0, height), (width, 0), (u32::MAX, height)] {
                        assert!(exec.resize(bad_w, bad_h).is_none());
                        assert_eq!(exec.output_dims(), (width, height));
                    }
                    let mut batch_exec = GpuExecutor::new(
                        gpu.clone(),
                        GpuExecutorConfig {
                            viewport_size: ViewportSize { width, height },
                            ..GpuExecutorConfig::new(cal.clone(), vec![(w, h); count], format)
                        },
                    )
                    .unwrap();
                    let target = gpu.device().create_texture(&wgpu::TextureDescriptor {
                        label: Some("preview oracle"),
                        size: wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    });
                    let view = target.create_view(&Default::default());
                    for yaw in [-0.4, 0.0, 0.5] {
                        let pose = RenderPose {
                            yaw,
                            pitch: 0.1,
                            fov_degrees: 55.0,
                        };
                        let draw = exec.draw_preview(&prepared, pose, Some(&view)).unwrap();
                        let preview =
                            crate::gpu::readback_rgba_sync(&gpu, &target, Some(draw)).unwrap();
                        let cmd = batch_exec.render_frame_set(&frames, pose).unwrap();
                        let batch = crate::gpu::readback_rgba_sync(
                            &gpu,
                            batch_exec.render_target(),
                            Some(cmd),
                        )
                        .unwrap();
                        assert_eq!(preview, batch);
                        assert!(preview.chunks_exact(4).any(|p| p[0] > 32));
                        let cmd = exec.draw_preview(&prepared, pose, None).unwrap();
                        let resized =
                            crate::gpu::readback_rgba_sync(&gpu, exec.render_target(), Some(cmd))
                                .unwrap();
                        assert_eq!(preview, resized);
                    }
                    assert!(
                        exec.prepare_preview_frame(
                            FrameSet::Nv12(vec![]),
                            Default::default(),
                            &[0; 2]
                        )
                        .is_err()
                    );
                }
            }
        }
    }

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
        let mut out = Vec::with_capacity((viewport.width * viewport.height) as usize);
        for py in 0..viewport.height {
            for px in 0..viewport.width {
                let ndc = viewport.pixel_ndc(px, py);
                let Some(single) = eval_single_tap(&maps, y_planes, sizes, ndc) else {
                    out.push(None);
                    continue;
                };
                let (mut sum, mut n) = (0.0, 0u32);
                for sj in 0..4 {
                    for si in 0..4 {
                        let ox = (f64::from(si) + 0.5) / 4.0 - 0.5;
                        let oy = (f64::from(sj) + 0.5) / 4.0 - 0.5;
                        if let Some(v) = eval_single_tap(
                            &maps,
                            y_planes,
                            sizes,
                            [ndc[0] + ox * dx_ndc, ndc[1] + oy * dy_ndc],
                        ) {
                            sum += v;
                            n += 1;
                        }
                    }
                }
                out.push((n == 16).then_some((sum / 16.0, single)));
            }
        }
        out
    }

    #[test]
    fn rgss_reduces_minification_aliasing_and_quarter_pixel_shimmer() {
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
        let mono_cal = Calibration::new(
            vec![Lens::flat(cam_w, cam_h)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        for (label, cal, cam_count) in [
            ("l-shape-minified", calib(cam_w, cam_h), 2usize),
            ("cylinder-minified", mono_cal, 1usize),
        ] {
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

            let cpu = CpuExecutor::new(cal.clone(), viewport.clone(), sizes.clone(), true).unwrap();
            let cpu0 = cpu.stitch_nv12(&planes, base_pose).unwrap();
            let cpuq = cpu.stitch_nv12(&planes, shifted_pose).unwrap();

            let metrics = |out0: &[u8], outq: &[u8]| -> (f64, f64, f64, f64, usize) {
                let (mut s_err, mut r_err, mut s_shim, mut r_shim, mut n) =
                    (0.0, 0.0, 0.0, 0.0, 0usize);
                for (i, (p0, pq)) in ref0.iter().zip(refq.iter()).enumerate() {
                    let (Some((gt0, bil0)), Some((gtq, bilq))) = (p0, pq) else {
                        continue;
                    };
                    let (got0, gotq) = (f64::from(out0[i * 4]), f64::from(outq[i * 4]));
                    s_err += (bil0 - gt0).powi(2);
                    r_err += (got0 - gt0).powi(2);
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
            assert!(n > 10_000 && bil_rms > 20.0 && bil_shim > 25.0);
            assert!(cpu_rms < bil_rms * 0.4, "{label} CPU RMS");
            assert!(cpu_shim < bil_shim * 0.4, "{label} CPU shimmer");

            #[cfg(feature = "gpu")]
            if let Some(gpu) = gpu_or_skip() {
                let mut exec = GpuExecutor::new(
                    gpu,
                    GpuExecutorConfig {
                        viewport_size: viewport.clone(),
                        full_range: true,
                        ..GpuExecutorConfig::new(cal, sizes, InputFormat::Nv12)
                    },
                )
                .unwrap();
                let gpu0 = exec.stitch(&planes, base_pose).unwrap();
                let gpuq = exec.stitch(&planes, shifted_pose).unwrap();
                let (_, gpu_rms, _, gpu_shim, _) = metrics(&gpu0, &gpuq);
                assert!(gpu_rms < bil_rms * 0.4, "{label} GPU RMS");
                assert!(gpu_shim < bil_shim * 0.4, "{label} GPU shimmer");
            }
        }
    }

    #[test]
    fn rgss_preserves_single_tap_sharpness_when_unminified_mild_and_anisotropic() {
        let check_single_tap = |cal: &Calibration,
                                viewport: &ViewportSize,
                                p: RenderPose,
                                y: &[u8],
                                sz: (u32, u32),
                                xs: std::ops::Range<u32>,
                                ys: std::ops::Range<u32>,
                                tol: u8|
         -> (Vec<u8>, usize) {
            let uv = vec![128u8; (sz.0 * (sz.1 / 2)) as usize];
            let planes = [Nv12Planes { y, uv: &uv }; 2];
            let cpu = CpuExecutor::new(cal.clone(), viewport.clone(), vec![sz; 2], true)
                .unwrap()
                .stitch_nv12(&planes, p)
                .unwrap();
            let maps = cal.surface_maps(viewport, p);
            let (mut expected, mut checked) = (vec![0u8; cpu.len()], 0usize);
            for py in ys {
                for px in xs.clone() {
                    let off = ((py * viewport.width + px) * 4) as usize;
                    if let Some(val) =
                        eval_single_tap(&maps, &[y, y], &[sz, sz], viewport.pixel_ndc(px, py))
                    {
                        let b = val.round().clamp(0.0, 255.0) as u8;
                        expected[off..off + 4].copy_from_slice(&[b, b, b, 255]);
                        assert!(cpu[off].abs_diff(b) <= tol, "diff at ({px},{py})");
                        checked += 1;
                    } else {
                        expected[off + 3] = 255;
                    }
                }
            }
            (expected, checked)
        };

        // 1. Zoomed / unminified single-tap exactness on CPU & GPU.
        let (cam_w, cam_h) = (256u32, 144u32);
        let cal = calib(cam_w, cam_h);
        let cy: Vec<u8> = (0..cam_h)
            .flat_map(|py| {
                (0..cam_w).map(move |px| {
                    if ((px / 2) + (py / 2)) % 2 == 0 {
                        235
                    } else {
                        20
                    }
                })
            })
            .collect();
        let unmin_vp = vp(256, 144);
        let unmin_pose = pose(0.05, -0.02, 25.0);
        let (_expected_single, covered) = check_single_tap(
            &cal,
            &unmin_vp,
            unmin_pose,
            &cy,
            (cam_w, cam_h),
            0..256,
            0..144,
            1,
        );
        assert!(covered > 30_000);
        #[cfg(feature = "gpu")]
        {
            let cuv = vec![128u8; (cam_w * (cam_h / 2)) as usize];
            let planes = [Nv12Planes { y: &cy, uv: &cuv }; 2];
            if let Some(gpu) = render_gpu_nv12(
                &cal,
                &unmin_vp,
                &[(cam_w, cam_h); 2],
                &planes,
                unmin_pose,
                true,
            ) {
                Agreement::compare(&gpu, &_expected_single)
                    .assert_within(AgreementBounds::DEFAULT, "unminified-single-tap");
            }
        }

        // 2. Mild minification (~1.20x < 1.35x threshold) stays single-tap sharp.
        let (_, mild_checked) = check_single_tap(
            &cal,
            &vp(200, 112),
            pose(0.0, 0.0, 42.0),
            &cy,
            (cam_w, cam_h),
            64..136,
            32..80,
            1,
        );
        assert!(mild_checked > 2_000);

        // 3. Anisotropic minification: >2x X minification leaves horizontal stripes sharp in Y.
        let (sw, sh) = (512u32, 144u32);
        let mut aniso_cal = calib(sw, sh);
        for lens in &mut aniso_cal.lenses {
            lens.fy = 200.0;
        }
        let hy: Vec<u8> = (0..sh)
            .flat_map(|py| {
                std::iter::repeat_n(if (py / 2) % 2 == 0 { 230 } else { 25 }, sw as usize)
            })
            .collect();
        let (_, aniso_checked) = check_single_tap(
            &aniso_cal,
            &vp(128, 144),
            pose(0.0, 0.0, 38.0),
            &hy,
            (sw, sh),
            44..84,
            48..96,
            2,
        );
        assert!(aniso_checked > 1_000);
    }

    /// Issue #453 + PR #532 + PR #628 (lavapipe f32 atan2 boundary precision).
    #[test]
    fn rgss_preserves_blend_boundaries_and_coverage_under_minification() {
        let viewport = ViewportSize {
            width: 240,
            height: 135,
        };
        let scale_calib = |mut cal: Calibration, mut sizes: [(u32, u32); 2]| {
            for (lens, sz) in cal.lenses.iter_mut().zip(sizes.iter_mut()) {
                lens.width *= 4;
                lens.height *= 4;
                lens.fx *= 4.0;
                lens.fy *= 4.0;
                lens.cx *= 4.0;
                lens.cy *= 4.0;
                *sz = (sz.0 * 4, sz.1 * 4);
            }
            (cal, sizes)
        };
        let (cal_m, sizes_m, pose_m) = mixed_aspect_tilted_blend_calib();
        let (cal_m, sizes_m) = scale_calib(cal_m, sizes_m);
        let (cal_l, sizes_l, pose_l) = lens_boundary_blend_calib();
        let (cal_l, sizes_l) = scale_calib(cal_l, sizes_l);

        for (label, cal, sizes, pose) in [
            ("minified-mixed-aspect", cal_m, sizes_m, pose_m),
            ("minified-lens-boundary", cal_l, sizes_l, pose_l),
        ] {
            let (ly, luv) = line_grid_nv12(sizes[0].0, sizes[0].1, 170);
            let (ry, ruv) = line_grid_nv12(sizes[1].0, sizes[1].1, 195);
            let planes = [
                Nv12Planes { y: &ly, uv: &luv },
                Nv12Planes { y: &ry, uv: &ruv },
            ];
            let cpu = CpuExecutor::new(cal.clone(), viewport.clone(), sizes.to_vec(), true)
                .unwrap()
                .stitch_nv12(&planes, pose)
                .unwrap();
            let maps = cal.surface_maps(&viewport, pose);
            for py in 0..viewport.height {
                for px in 0..viewport.width {
                    let ndc = viewport.pixel_ndc(px, py);
                    let off = ((py * viewport.width + px) * 4) as usize;
                    if maps[0].0.sample_uv(ndc).is_some() || maps[1].0.sample_uv(ndc).is_some() {
                        assert!(cpu[off] >= 165, "{label} ({px},{py}) CPU border bleed");
                    }
                }
            }

            #[cfg(feature = "gpu")]
            if let Some(combined) = render_gpu_nv12(&cal, &viewport, &sizes, &planes, pose, true) {
                const GPU_UV_BOUNDARY_EPS: f64 = 1e-4;
                let uv_margin = |s: SurfaceUv| s.u.min(1.0 - s.u).min(s.v).min(1.0 - s.v);
                let (mut checked_edges, mut uncovered_black, mut gpu_only) =
                    (0usize, 0usize, 0usize);
                for py in 0..viewport.height {
                    for px in 0..viewport.width {
                        let ndc = viewport.pixel_ndc(px, py);
                        let off = ((py * viewport.width + px) * 4) as usize;
                        let px_r = combined[off];
                        assert!(
                            px_r == 0 || px_r >= 165,
                            "{label} ({px},{py}) GPU partial darken {px_r}"
                        );
                        let (m0, m1) = (maps[0].0.sample_uv(ndc), maps[1].0.sample_uv(ndc));
                        let best_margin = [m0, m1]
                            .into_iter()
                            .flatten()
                            .map(uv_margin)
                            .fold(f64::NEG_INFINITY, f64::max);
                        if best_margin >= GPU_UV_BOUNDARY_EPS {
                            assert!(px_r >= 165, "{label} ({px},{py}) GPU edge darkened {px_r}");
                            if best_margin < 0.01 {
                                checked_edges += 1;
                            }
                        } else if m0.is_none() && m1.is_none() {
                            if px_r == 0 {
                                uncovered_black += 1;
                            } else {
                                gpu_only += 1;
                            }
                        }
                    }
                }
                assert!(checked_edges > 100);
                assert!(uncovered_black > 1000 && gpu_only <= 16);
            }
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn stacked_camera_rig_180_rotation_and_tiled_mono_match_cpu_and_gpu() {
        let Some(gpu) = gpu_or_skip() else { return };

        // 1. 180°-rotated stacked CameraRig must match host-rotated CPU decode without camera swap.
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
        let rig = CameraRig {
            cameras: vec![
                RigCamera {
                    rotation: RigCamera::rodrigues_from_angles(0.0, -0.45, 0.0),
                    ..Default::default()
                },
                RigCamera {
                    rotation: RigCamera::rodrigues_from_angles(0.0, 0.45, 0.0),
                    ..Default::default()
                },
            ],
            blend_width_rad: 0.03,
        };
        let cal = Calibration::new(vec![lens.clone(), lens], rig, Framing::default());
        let layout = StreamLayout::stacked_grid(sw, tile_h, 2, 1, 2).unwrap();
        let mut upright_y = vec![0u8; (sw * sh) as usize];
        for y in 0..sh {
            for x in 0..sw {
                upright_y[(y * sw + x) as usize] =
                    if y < tile_h { 180 } else { 40 } + ((x * 40 / sw) as u8);
            }
        }
        let (uv_w, uv_h) = (sw / 2, sh / 2);
        let mut upright_uv = vec![128u8; (sw * uv_h) as usize];
        for y in 0..uv_h {
            for x in 0..uv_w {
                let off = (y * sw + x * 2) as usize;
                let (u, v) = if y < uv_h / 2 { (90, 190) } else { (185, 85) };
                upright_uv[off] = u;
                upright_uv[off + 1] = v;
            }
        }
        let raw_y: Vec<u8> = upright_y.iter().rev().copied().collect();
        let raw_uv: Vec<u8> = upright_uv
            .chunks_exact(2)
            .rev()
            .flatten()
            .copied()
            .collect();
        let vp = ViewportSize {
            width: 160,
            height: 90,
        };
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 65.0,
        };
        let cpu_rgba = CpuExecutor::new(cal.clone(), vp.clone(), layout.clone(), false)
            .unwrap()
            .stitch_nv12(
                &[Nv12Planes {
                    y: &upright_y,
                    uv: &upright_uv,
                }],
                pose,
            )
            .unwrap();
        let mut gpu_exec = GpuExecutor::new(
            gpu.clone(),
            GpuExecutorConfig {
                viewport_size: vp,
                ..GpuExecutorConfig::new(cal, layout, InputFormat::Nv12)
            },
        )
        .unwrap();
        gpu_exec.set_camera_rotations(&[180]).unwrap();
        let gpu_rgba = gpu_exec
            .stitch_chart_nv12(
                &[Nv12Planes {
                    y: &raw_y,
                    uv: &raw_uv,
                }],
                SphericalMap::Perspective(pose),
            )
            .unwrap();
        let diff = Agreement::compare(&gpu_rgba, &cpu_rgba);
        assert!(diff.mean < 3.0 && diff.max <= 15);
        assert!(gpu_exec.set_camera_rotations(&[90]).is_err());

        // 2. Tiled mono Panini & full-360 Equirectangular sub-rectangle parity.
        let (sw, sh) = (256u32, 256u32);
        let tile_layout = StreamLayout {
            stream_sizes: vec![(sw, sh)],
            cameras: vec![crate::source::CameraBinding {
                stream: 0,
                rect: Some(crate::source::TileRect::new(0, 128, 256, 128)),
            }],
        };
        let mut y_plane = vec![235u8; (sw * sh) as usize];
        for y in 128..sh {
            for x in 0..sw {
                y_plane[(y * sw + x) as usize] = 40 + (((x * 160) / sw) as u8);
            }
        }
        let mut uv_plane = vec![40u8; (sw * (sh / 2)) as usize];
        for y in 64..128 {
            for x in 0..128 {
                let idx = (y * sw + x * 2) as usize;
                uv_plane[idx] = 80 + (((x * 120) / 128) as u8);
                uv_plane[idx + 1] = 200 - (((y - 64) * 120 / 64) as u8);
            }
        }
        let mono_vp = ViewportSize {
            width: 120,
            height: 80,
        };
        let mono_lens = Lens::fisheye(256, 128, 128.0, 128.0, 128.0, 64.0, [0.0; 4]);
        for (cal, pose) in [
            (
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
        ] {
            let planes = [Nv12Planes {
                y: &y_plane,
                uv: &uv_plane,
            }];
            let c = CpuExecutor::new(cal.clone(), mono_vp.clone(), tile_layout.clone(), false)
                .unwrap()
                .stitch_nv12(&planes, pose)
                .unwrap();
            let g = GpuExecutor::new(
                gpu.clone(),
                GpuExecutorConfig {
                    viewport_size: mono_vp.clone(),
                    ..GpuExecutorConfig::new(cal, tile_layout.clone(), InputFormat::Nv12)
                },
            )
            .unwrap()
            .stitch_chart_nv12(&planes, SphericalMap::Perspective(pose))
            .unwrap();
            let diff = Agreement::compare(&g, &c);
            assert!(diff.mean < 2.0 && diff.max <= 12);
        }
    }

    #[test]
    fn side_by_side_360_cylinder_tile_wraps_seam_without_black_pixels_cpu_and_gpu() {
        let (stream_w, stream_h) = (256u32, 128u32);
        let (tile_w, tile_h) = (128u32, 128u32);
        let layout = StreamLayout::stacked_grid(tile_w, tile_h, 1, 2, 1).unwrap();
        let cal = Calibration::new(
            vec![Lens::flat(tile_w, tile_h)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let mut y_plane = vec![0u8; (stream_w * stream_h) as usize];
        for py in 0..stream_h {
            for px in 0..tile_w {
                if !(24..104).contains(&px) {
                    y_plane[(py * stream_w + px) as usize] = 235;
                }
            }
        }
        let uv_plane = vec![128u8; (stream_w * (stream_h / 2)) as usize];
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
            let planes = [Nv12Planes {
                y: &y_plane,
                uv: &uv_plane,
            }];
            let cpu_rgba = CpuExecutor::new(cal.clone(), vp.clone(), layout.clone(), true)
                .unwrap()
                .stitch_nv12(&planes, pose)
                .unwrap();
            for px in cpu_rgba.chunks_exact(4) {
                assert!(px[0] >= 220 && px[1] >= 220 && px[2] >= 220);
            }
            #[cfg(feature = "gpu")]
            if let Some(gpu) = gpu_or_skip() {
                let gpu_rgba = GpuExecutor::new(
                    gpu,
                    GpuExecutorConfig {
                        viewport_size: vp,
                        full_range: true,
                        ..GpuExecutorConfig::new(cal.clone(), layout.clone(), InputFormat::Nv12)
                    },
                )
                .unwrap()
                .stitch_chart_nv12(&planes, SphericalMap::Perspective(pose))
                .unwrap();
                for (c, g) in cpu_rgba.chunks_exact(4).zip(gpu_rgba.chunks_exact(4)) {
                    assert!(g[0] >= 220 && g[1] >= 220 && g[2] >= 220);
                    assert!(c[0].abs_diff(g[0]) <= 8);
                }
            }
        }
    }
}
