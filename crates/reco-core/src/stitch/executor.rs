//! Executor selection: one interface to stitch a frame on the GPU or the CPU.
//!
//! [`StitchExecutor`] is a deliberately narrow, synchronous contract -
//! "NV12 planes + pan -> RGBA bytes" - the common denominator both backends
//! produce naturally. It does NOT try to unify the GPU pipeline's specialised
//! paths (zero-copy import, triple-buffered streaming readback, GUI texture
//! handoff); those are GPU-only by nature and stay inherent to
//! [`GpuExecutor`], reached through [`crate::core::StitchCore`], which owns
//! one executor as its render substrate.
//!
//! - [`CpuExecutor`] reads the document's projection and drives the pure-Rust gather.
//! - [`GpuExecutor`] owns the wgpu `StitchPipeline` (there is no other
//!   owner) plus a private blocking-readback ring for the synchronous
//!   contract.
//!
//! [`GpuExecutor`] lives behind the `gpu` feature (default-on);
//! [`CpuExecutor`] is unconditional - it is the render path for
//! wgpu-free builds.

use crate::calibration::{Calibration, Projection};
use crate::geometry::RenderPose;
use crate::projection::SphericalMap;
use crate::render::planes::Nv12Planes;
use crate::render::viewport::ViewportSize;

// The GPU arm's imports, gated as one block with the code they serve.
#[cfg(feature = "gpu")]
use crate::gpu::rgba_readback::RgbaReadbackError;
#[cfg(feature = "gpu")]
use crate::render::pipeline::PipelineError;
#[cfg(all(test, feature = "gpu"))]
use crate::render::renderer::InputFormat;

/// Errors a stitch executor can return.
///
/// `Clone` so the engine's error type (which wraps this) can stay
/// `Clone + Send + Sync` for worker-thread channels.
#[derive(Debug, Clone, thiserror::Error)]
pub enum StitchError {
    /// The GPU pipeline failed to record or upload a frame.
    #[cfg(feature = "gpu")]
    #[error("gpu pipeline: {0}")]
    Pipeline(#[from] PipelineError),
    /// The GPU readback failed.
    #[cfg(feature = "gpu")]
    #[error("gpu readback: {0}")]
    Readback(#[from] RgbaReadbackError),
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

/// One frame's stitch, GPU or CPU, behind a single interface.
///
/// Backends are configured for a fixed source size and output viewport at
/// construction; [`stitch`](Self::stitch) takes only the per-frame planes and
/// pan. Output is `width * height * 4` sRGB-domain RGBA, identical in layout
/// across backends (the GPU and CPU agree to ~1 LSB).
pub trait StitchExecutor {
    /// Stitch one frame set (one NV12 plane pair per camera, in
    /// projection order) to RGBA at the configured output size.
    fn stitch(
        &mut self,
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError>;

    /// Output dimensions `(width, height)` in pixels.
    fn output_dims(&self) -> (u32, u32);

    /// Short backend name for logs and diagnostics.
    fn name(&self) -> &'static str;
}

mod cpu;
#[cfg(feature = "gpu")]
mod gpu;

pub use cpu::CpuExecutor;
#[cfg(feature = "gpu")]
pub use gpu::{GpuExecutor, GpuExecutorConfig};

/// The closed executor set the engine dispatches over (L2): one CPU
/// software path, one GPU pipeline owner.
///
/// [`StitchCore`](crate::core::StitchCore) holds exactly one and
/// resolves every render + live-config operation through it. The
/// GPU-only streaming surface (command-buffer renders, resident-frame
/// imports, readback rings) is reached via `Executor::gpu` /
/// `Executor::gpu_mut` with the `gpu` feature - typed accessors, no downcasting.
///
/// Calibration edits are accepted by [`StitchCore`](crate::core::StitchCore). The GPU arm caches derived scene geometry; the CPU stitch kernel reads the accepted document per call.
pub enum Executor {
    /// Pure-Rust software stitch - the GPU-less path. Boxed (like the
    /// GPU arm) so the enum itself stays pointer-sized inside the
    /// engine.
    Cpu(Box<CpuExecutor>),
    /// wgpu pipeline owner - the streaming path. Boxed: the pipeline
    /// state dwarfs the CPU variant and the enum lives inside every
    /// engine.
    #[cfg(feature = "gpu")]
    Gpu(Box<GpuExecutor>),
}

impl Executor {
    /// The GPU executor, when this is the GPU strategy - the typed
    /// accessor to the streaming/zero-copy surface.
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
            Executor::Gpu(g) => g.pipeline.calibration(),
        }
    }

    /// The output viewport dimensions.
    pub fn viewport_size(&self) -> &ViewportSize {
        match self {
            Executor::Cpu(c) => &c.viewport_size,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.pipeline.viewport_size(),
        }
    }

    /// The projection in effect on either arm.
    pub(crate) fn projection(&self) -> &Projection {
        match self {
            Executor::Cpu(c) => &c.calib.projection,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.pipeline.projection(),
        }
    }

    /// Physical-stream-to-logical-camera layout configured on this executor.
    pub fn stream_layout(&self) -> &crate::source::StreamLayout {
        match self {
            Executor::Cpu(c) => &c.stream_layout,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.pipeline.stream_layout(),
        }
    }

    /// Physical stream frame dimensions `(width, height)`.
    pub fn source_sizes(&self) -> &[(u32, u32)] {
        &self.stream_layout().stream_sizes
    }

    /// Resize the output viewport. Returns the accepted `(width,
    /// height)`, or `None` when the request was rejected (zero dim).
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

    /// Whether source YUV uses full-range (0-255) quantization rather
    /// than limited range (16-235).
    pub fn set_full_range(&mut self, full_range: bool) {
        match self {
            Executor::Cpu(c) => c.color.full_range = full_range,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.pipeline.set_full_range(full_range),
        }
    }

    pub(crate) fn set_source_color(&mut self, color: crate::render::color::YuvColor) {
        match self {
            Executor::Cpu(c) => c.color = color,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.set_source_color(color),
        }
    }

    /// Configure clockwise camera rotations in degrees (`0`, `90`, `180`, `270`)
    /// at GPU sample time (rotated mounts whose streams carry rotation metadata).
    ///
    /// GPU sampling only: host decoders apply rotation before CPU extraction,
    /// so the CPU executor validates the angles and ignores non-zero values.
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
            Executor::Gpu(g) => g
                .pipeline
                .set_camera_rotations(rotations)
                .map_err(StitchError::from),
        }
    }

    /// Toggle the seam debug overlay line. GPU-only visualization aid; no-op on
    /// the CPU executor.
    pub fn set_show_seam_line(&mut self, show: bool) {
        match self {
            Executor::Cpu(_) => {
                let _ = show;
            }
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.pipeline.set_show_seam_line(show),
        }
    }

    /// Override the output projection chart (`Panini` / `Equirectangular`) across
    /// both CPU and GPU executors, or pass `None` to render `Perspective(pose)`.
    pub fn set_output_chart_override(
        &mut self,
        chart: Option<SphericalMap>,
    ) -> Result<(), StitchError> {
        match self {
            Executor::Cpu(c) => c.set_output_chart_override(chart),
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g
                .pipeline
                .set_output_chart_override(chart)
                .map_err(StitchError::from),
        }
    }

    /// Install a calibration already validated against the active engine's input layout.
    pub(crate) fn apply_calibration(&mut self, calibration: Calibration) {
        match self {
            Executor::Cpu(c) => c.calib = calibration,
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.pipeline.apply_calibration(calibration),
        }
    }
}

impl StitchExecutor for Executor {
    fn stitch(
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

    fn output_dims(&self) -> (u32, u32) {
        match self {
            Executor::Cpu(c) => c.output_dims(),
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.output_dims(),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Executor::Cpu(c) => c.name(),
            #[cfg(feature = "gpu")]
            Executor::Gpu(g) => g.name(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "gpu")]
    use crate::calibration::{Framing, Lens};
    use crate::stitch::test_support::calib;
    #[cfg(feature = "gpu")]
    use crate::stitch::test_support::{Agreement, AgreementBounds, gpu_or_skip, nv12};

    /// Flat input rendered through the shared coverage constraint has no missing pixels, including extreme targets with tilt and roll.
    #[test]
    fn clamped_poses_render_no_black_edges() {
        use crate::core::StitchCore;

        let (cam_w, cam_h) = (256u32, 144u32);
        let (out_w, out_h) = (192u32, 108u32);
        let gray_y = vec![128u8; (cam_w * cam_h) as usize];
        let gray_uv = vec![128u8; (cam_w * (cam_h / 2)) as usize];
        let planes = Nv12Planes {
            y: &gray_y,
            uv: &gray_uv,
        };
        let black_frac = |rgba: &[u8]| {
            let black = rgba
                .chunks_exact(4)
                .filter(|p| p[0] < 2 && p[1] < 2 && p[2] < 2)
                .count();
            black as f64 / (out_w * out_h) as f64
        };

        // (tilt, roll, fov fractions of the coverage max): level rig,
        // moderate and gameday tilt, tilt+roll, and the zoomed-in regime
        // where the rotated-corner overhang is proportionally largest.
        for &(tilt, roll, fov_factors) in &[
            (0.0f64, 0.0f64, &[0.9f32][..]),
            (0.15, 0.0, &[0.9]),
            (0.33, 0.0, &[0.9]),
            (0.33, 0.12, &[0.9, 0.5]),
        ] {
            let mut cal = calib(cam_w, cam_h);
            cal.framing.tilt = tilt;
            cal.framing.roll = roll;
            let config = ViewportSize {
                width: out_w,
                height: out_h,
            };
            let mut backend = {
                let source_sizes = vec![(cam_w, cam_h); cal.projection.camera_count()];
                CpuExecutor::new(cal.clone(), config.clone(), source_sizes, false)
            }
            .expect("cpu");
            let mut core = StitchCore::new(Executor::Cpu(Box::new(
                {
                    let source_sizes = vec![(cam_w, cam_h); cal.projection.camera_count()];
                    CpuExecutor::new(cal.clone(), config, source_sizes, false)
                }
                .unwrap(),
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
                    let frac = black_frac(&backend.stitch(&[planes, planes], pose).unwrap());
                    assert!(
                        frac == 0.0,
                        "black fraction {frac:.4} at tilt={tilt} roll={roll} fov={fov:.1} target=({wy},{wp})"
                    );
                }
            }
        }
    }

    #[test]
    fn cpu_backend_reports_dims_and_name() {
        let (w, h) = (64u32, 36u32);
        let backend = CpuExecutor::new(
            calib(w, h),
            ViewportSize {
                width: w,
                height: h,
            },
            vec![(w, h); 2],
            false,
        )
        .expect("cpu backend");
        assert_eq!(backend.output_dims(), (w, h));
        assert_eq!(backend.name(), "cpu");
    }

    #[test]
    fn cpu_backend_rejects_undersized_planes() {
        let (w, h) = (64u32, 36u32);
        let mut backend = CpuExecutor::new(
            calib(w, h),
            ViewportSize {
                width: w,
                height: h,
            },
            vec![(w, h); 2],
            false,
        )
        .expect("cpu backend");
        let short = vec![0u8; 10];
        let planes = Nv12Planes {
            y: &short,
            uv: &short,
        };
        // Must return a typed error, not panic (matches the GPU backend).
        let err = backend
            .stitch(&[planes, planes], RenderPose::default())
            .unwrap_err();
        assert!(matches!(err, StitchError::FrameSizeMismatch { .. }));
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_and_gpu_backends_agree() {
        let Some(gpu) = gpu_or_skip() else {
            return;
        };

        let (cam_w, cam_h) = (192u32, 108u32);
        let (out_w, out_h) = (160u32, 90u32);
        let calib = calib(cam_w, cam_h);
        let config = ViewportSize {
            width: out_w,
            height: out_h,
        };
        let (ly, luv) = nv12(cam_w, cam_h, 0);
        let (ry, ruv) = nv12(cam_w, cam_h, 30);
        let left = Nv12Planes { y: &ly, uv: &luv };
        let right = Nv12Planes { y: &ry, uv: &ruv };
        let pose = RenderPose {
            yaw: 0.08,
            pitch: -0.04,
            ..Default::default()
        };

        let mut cpu = {
            let source_sizes = vec![(cam_w, cam_h); calib.projection.camera_count()];
            CpuExecutor::new(calib.clone(), config.clone(), source_sizes, false)
        }
        .expect("cpu backend");
        let mut gpu = GpuExecutor::new(
            gpu,
            GpuExecutorConfig {
                viewport_size: config,
                ..{
                    let source_sizes = vec![(cam_w, cam_h); calib.projection.camera_count()];
                    GpuExecutorConfig::new(calib, source_sizes, InputFormat::Nv12)
                }
            },
        )
        .expect("gpu backend");

        // Drive both through the trait object to prove selection works.
        let backends: [&mut dyn StitchExecutor; 2] = [&mut cpu, &mut gpu];
        let mut outputs = Vec::new();
        for b in backends {
            assert_eq!(b.output_dims(), (out_w, out_h));
            outputs.push(b.stitch(&[left, right], pose).expect("stitch"));
        }
        let (cpu_rgba, gpu_rgba) = (&outputs[0], &outputs[1]);
        assert_eq!(cpu_rgba.len(), (out_w * out_h * 4) as usize);
        Agreement::compare(gpu_rgba, cpu_rgba)
            .assert_within(AgreementBounds::DEFAULT, "backend cpu-vs-gpu");
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_and_gpu_backends_agree_with_seam_offset() {
        let Some(gpu) = gpu_or_skip() else {
            return;
        };

        let (cam_w, cam_h) = (192u32, 108u32);
        let (out_w, out_h) = (160u32, 90u32);
        let base_calib = calib(cam_w, cam_h);
        let config = ViewportSize {
            width: out_w,
            height: out_h,
        };
        let (ly, luv) = nv12(cam_w, cam_h, 0);
        let (ry, ruv) = nv12(cam_w, cam_h, 80);
        let left = Nv12Planes { y: &ly, uv: &luv };
        let right = Nv12Planes { y: &ry, uv: &ruv };
        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 65.0,
        };

        let source_sizes = vec![(cam_w, cam_h); base_calib.projection.camera_count()];
        let mut cpu = Executor::Cpu(Box::new(
            CpuExecutor::new(
                base_calib.clone(),
                config.clone(),
                source_sizes.clone(),
                false,
            )
            .expect("cpu backend"),
        ));
        let mut gpu = Executor::Gpu(Box::new(
            GpuExecutor::new(
                gpu,
                GpuExecutorConfig {
                    viewport_size: config,
                    ..GpuExecutorConfig::new(base_calib.clone(), source_sizes, InputFormat::Nv12)
                },
            )
            .expect("gpu backend"),
        ));

        let zero_cpu = cpu.stitch(&[left, right], pose).expect("cpu zero");
        let zero_gpu = gpu.stitch(&[left, right], pose).expect("gpu zero");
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
            gpu.apply_calibration(shifted);

            let cpu_rgba = cpu.stitch(&[left, right], pose).expect("cpu stitch");
            let gpu_rgba = gpu.stitch(&[left, right], pose).expect("gpu stitch");

            Agreement::compare(&gpu_rgba, &cpu_rgba).assert_within(
                AgreementBounds::DEFAULT,
                &format!("blend={blend_width:.2} seam_bias={offset:+.2} cpu-vs-gpu"),
            );
            assert_ne!(
                gpu_rgba, zero_gpu,
                "expected blend={blend_width:.2} seam_bias={offset:+.2} to shift the seam"
            );
        }

        let mut hard_zero = base_calib.clone();
        {
            let rig = hard_zero.projection.camera_rig_mut().unwrap();
            rig.blend_width_rad = 0.0;
            rig.cameras[0].seam_bias_rad = 0.0;
        }
        let mut hard_eps = hard_zero.clone();
        hard_eps.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = 1e-4;
        cpu.apply_calibration(hard_zero.clone());
        gpu.apply_calibration(hard_zero);
        let hard_zero_cpu = cpu.stitch(&[left, right], pose).expect("cpu hard 0");
        let hard_zero_gpu = gpu.stitch(&[left, right], pose).expect("gpu hard 0");
        cpu.apply_calibration(hard_eps.clone());
        gpu.apply_calibration(hard_eps);
        let hard_eps_cpu = cpu.stitch(&[left, right], pose).expect("cpu hard eps");
        let hard_eps_gpu = gpu.stitch(&[left, right], pose).expect("gpu hard eps");
        Agreement::compare(&hard_zero_cpu, &hard_eps_cpu)
            .assert_within(AgreementBounds::DEFAULT, "cpu hard-seam continuity at 0");
        Agreement::compare(&hard_zero_gpu, &hard_eps_gpu)
            .assert_within(AgreementBounds::DEFAULT, "gpu hard-seam continuity at 0");

        let mut cal = base_calib;
        cal.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = 0.05;
        cpu.apply_calibration(cal.clone());
        gpu.apply_calibration(cal);
        let cpu_rgba = cpu.stitch(&[left, right], pose).expect("cpu stitch");

        gpu.set_show_seam_line(true);
        let debug_gpu = gpu.stitch(&[left, right], pose).expect("gpu debug line");
        let red_pixels = debug_gpu
            .chunks_exact(4)
            .filter(|px| px[0] >= 240 && px[1] <= 55 && px[2] <= 55)
            .count();
        assert!(
            red_pixels > 0,
            "expected show_seam_line overlay to draw red seam pixels"
        );

        gpu.set_show_seam_line(false);
        let restored_gpu = gpu.stitch(&[left, right], pose).expect("gpu restored");
        Agreement::compare(&restored_gpu, &cpu_rgba)
            .assert_within(AgreementBounds::DEFAULT, "show_seam_line disabled");
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn preview_view_matches_batch_target_for_each_projection_and_format() {
        use crate::gpu::rgba_readback::RgbaReadback;
        use crate::source::{FrameSet, Nv12Data, Yuv420pData};

        let Some(gpu) = gpu_or_skip() else { return };
        let (w, h) = (192, 108);
        let cylinder = Calibration::new(
            vec![Lens::flat(w, h)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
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
                            .map(|camera| {
                                let (y, uv) = nv12(w, h, camera as u8 * 30);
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
                            .map(|camera| {
                                let (y, uv) = nv12(w, h, camera as u8 * 30);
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
                    FrameSet::Yuv420p(cameras) => FrameSet::Yuv420p(cameras.clone()),
                    FrameSet::Nv12(cameras) => FrameSet::Nv12(cameras.clone()),
                    _ => unreachable!(),
                };
                let mut executor = GpuExecutor::new(gpu.clone(), {
                    let source_sizes = vec![(w, h); cal.projection.camera_count()];
                    GpuExecutorConfig::new(cal.clone(), source_sizes, format)
                })
                .unwrap();
                let prepared = executor
                    .prepare_preview_frame(preview_inputs, Default::default(), &[0; 2])
                    .unwrap();
                for (width, height) in [(80, 48), (48, 80)] {
                    executor.pipeline.resize(width, height).unwrap();
                    for (invalid_width, invalid_height) in
                        [(0, height), (width, 0), (u32::MAX, height)]
                    {
                        assert!(
                            executor
                                .pipeline
                                .resize(invalid_width, invalid_height)
                                .is_none()
                        );
                        assert_eq!(
                            (
                                executor.pipeline.viewport_size.width,
                                executor.pipeline.viewport_size.height
                            ),
                            (width, height)
                        );
                    }
                    let mut batch_executor = GpuExecutor::new(
                        gpu.clone(),
                        GpuExecutorConfig {
                            viewport_size: ViewportSize { width, height },
                            ..{
                                let source_sizes = vec![(w, h); cal.projection.camera_count()];
                                GpuExecutorConfig::new(cal.clone(), source_sizes, format)
                            }
                        },
                    )
                    .unwrap();
                    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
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
                    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
                    for yaw in [-0.4, 0.0, 0.5] {
                        let pose = RenderPose {
                            yaw,
                            pitch: 0.1,
                            fov_degrees: 55.0,
                        };
                        let draw = executor
                            .pipeline
                            .draw_preview(&prepared, pose, Some(&view))
                            .unwrap();
                        gpu.queue().submit(Some(draw));
                        let empty = gpu
                            .device
                            .create_command_encoder(&Default::default())
                            .finish();
                        let mut readback = RgbaReadback::new(&gpu, width, height).unwrap();
                        readback.readback(&gpu, &target, empty).unwrap();
                        let preview = readback.flush_pending(&gpu).unwrap().unwrap().to_vec();
                        let cmd = batch_executor
                            .pipeline
                            .render_frame_set(&frames, pose)
                            .unwrap();
                        readback
                            .readback(&gpu, batch_executor.pipeline.render_target(), cmd)
                            .unwrap();
                        let batch = readback.flush_pending(&gpu).unwrap().unwrap();
                        assert!(
                            preview == batch,
                            "cameras={count}, format={format:?}, {width}x{height}, yaw={yaw}"
                        );
                        assert!(preview.chunks_exact(4).any(|pixel| pixel[0] > 32));
                        let cmd = executor
                            .pipeline
                            .draw_preview(&prepared, pose, None)
                            .unwrap();
                        readback
                            .readback(&gpu, executor.pipeline.render_target(), cmd)
                            .unwrap();
                        let resized = readback.flush_pending(&gpu).unwrap().unwrap();
                        assert_eq!(
                            preview, resized,
                            "resized internal target must match caller output"
                        );
                    }
                    assert!(
                        executor
                            .prepare_preview_frame(
                                FrameSet::Nv12(vec![]),
                                Default::default(),
                                &[0; 2]
                            )
                            .is_err()
                    );
                    let short = FrameSet::Nv12(
                        (0..count)
                            .map(|_| {
                                Nv12Data {
                                    size: (w, h),
                                    y: vec![0],
                                    uv: vec![0],
                                }
                                .into()
                            })
                            .collect(),
                    );
                    assert!(
                        executor
                            .prepare_preview_frame(short, Default::default(), &[0; 2])
                            .is_err()
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn camera_dimensions_respect_the_consumers_device_limits() {
        use crate::render::renderer::InputFormat;

        let limits = wgpu::Limits {
            max_texture_dimension_2d: 128,
            ..wgpu::Limits::downlevel_defaults()
        };
        let Some(gpu) = crate::stitch::test_support::gpu_with_test_limits(limits) else {
            return;
        };
        let config = |sizes, format| GpuExecutorConfig {
            viewport_size: ViewportSize {
                width: 64,
                height: 32,
            },
            ..GpuExecutorConfig::new(calib(64, 32), sizes, format)
        };
        for format in [InputFormat::Nv12, InputFormat::Yuv420p, InputFormat::Rgba] {
            for camera in 0..2 {
                for oversized in [(130, 32), (64, 130)] {
                    let mut sizes = vec![(64, 32); 2];
                    sizes[camera] = oversized;
                    let Err(error) = GpuExecutor::new(gpu.clone(), config(sizes, format)) else {
                        panic!("oversized camera accepted")
                    };
                    assert!(
                        error.to_string().contains("device texture dimension limit"),
                        "{error}"
                    );
                }
            }
            assert!(
                GpuExecutor::new(gpu.clone(), config(vec![(128, 32), (64, 128)], format)).is_ok(),
                "dimensions at the device limit must remain usable"
            );
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn cylinder_gpu_matches_cpu_mapping_and_rejects_invalid_frames() {
        let Some(gpu) = gpu_or_skip() else {
            return;
        };
        eprintln!("cylinder oracle adapter: {}", gpu.gpu_name());
        let (w, h) = (192, 108);
        let (y, uv) = nv12(w, h, 0);
        let frame = Nv12Planes { y: &y, uv: &uv };
        let white_y = vec![200; (w * h) as usize];
        let white_uv = vec![128; (w * h / 2) as usize];
        let white = Nv12Planes {
            y: &white_y,
            uv: &white_uv,
        };
        for (out_w, out_h, vfov_deg) in [(80, 48, 90.0), (48, 80, 70.0)] {
            for arc in [90.0, 180.0, 270.0, 360.0] {
                for full_range in [false, true] {
                    let cal = Calibration::new(
                        vec![Lens::flat(w, h)],
                        crate::projection::Cylinder::symmetric_deg(arc, vfov_deg),
                        Framing {
                            yaw: 0.0,
                            tilt: 0.21,
                            roll: -0.15,
                        },
                    );
                    let viewport = ViewportSize {
                        width: out_w,
                        height: out_h,
                    };
                    let mut cpu = {
                        let source_sizes = vec![(w, h); cal.projection.camera_count()];
                        CpuExecutor::new(cal.clone(), viewport.clone(), source_sizes, full_range)
                    }
                    .unwrap();
                    let mut render = GpuExecutor::new(
                        gpu.clone(),
                        GpuExecutorConfig {
                            viewport_size: viewport,
                            full_range,
                            ..{
                                let source_sizes = vec![(w, h); cal.projection.camera_count()];
                                GpuExecutorConfig::new(cal, source_sizes, InputFormat::Nv12)
                            }
                        },
                    )
                    .unwrap();
                    for yaw in [0.0, -0.6, 0.7, 3.1] {
                        let pose = RenderPose {
                            yaw,
                            pitch: 0.15,
                            fov_degrees: 65.0,
                        };
                        let actual = render.stitch(&[frame], pose).unwrap();
                        let expected = cpu.stitch(&[frame], pose).unwrap();
                        assert!(
                            actual
                                .iter()
                                .zip(&expected)
                                .all(|(a, b)| a.abs_diff(*b) <= 2),
                            "cylinder pixel mismatch: arc={arc} yaw={yaw} full={full_range}"
                        );
                        Agreement::compare(&actual, &expected).assert_within(
                            AgreementBounds::DEFAULT,
                            &format!("cylinder arc={arc} yaw={yaw} full={full_range}"),
                        );
                        let actual_mask = render.stitch(&[white], pose).unwrap();
                        let expected_mask = cpu.stitch(&[white], pose).unwrap();
                        assert!(
                            actual_mask
                                .chunks_exact(4)
                                .zip(expected_mask.chunks_exact(4))
                                .all(|(a, b)| (a[0] == 0) == (b[0] == 0)),
                            "cylinder validity mask: arc={arc} yaw={yaw}"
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
        }
    }
}
