//! Independent decoded extents preserve calibrated geometry and camera identity.

use std::sync::{Arc, Mutex, atomic::AtomicBool};

use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
use reco_core::geometry::RenderPose;
use reco_core::render::viewport::ViewportSize;
use reco_core::session::Session;
use reco_core::source::{
    FrameSet, FrameSource, Nv12Data, SourceError, SourceFrame, SourceInfo, StreamLayout,
    Yuv420pData,
};
use reco_core::stitch::{CpuExecutor, Executor};

fn cal() -> Calibration {
    Calibration::new(
        vec![Lens::flat(64, 32); 2],
        reco_core::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
        Framing::default(),
    )
}

fn vp() -> ViewportSize {
    ViewportSize {
        width: 128,
        height: 72,
    }
}

fn image((w, h): (u32, u32)) -> Nv12Data {
    Nv12Data::new(
        (w, h),
        (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    (30.0
                        + 100.0 * (x as f64 + 0.5) / w as f64
                        + 90.0 * (y as f64 + 0.5) / h as f64) as u8
                })
            })
            .collect(),
        vec![128; (w * h / 2) as usize],
    )
    .unwrap()
}

fn frames(sizes: &[(u32, u32)], planar: bool) -> FrameSet {
    if planar {
        FrameSet::Yuv420p(
            sizes
                .iter()
                .map(|&size| {
                    Arc::new(Yuv420pData {
                        size,
                        y: image(size).y_plane().to_vec(),
                        u: vec![128; (size.0 * size.1 / 4) as usize],
                        v: vec![128; (size.0 * size.1 / 4) as usize],
                    })
                })
                .collect(),
        )
    } else {
        FrameSet::Nv12(sizes.iter().map(|&s| Arc::new(image(s))).collect())
    }
}

fn cpu(sizes: Vec<(u32, u32)>) -> CpuExecutor {
    CpuExecutor::new(cal(), vp(), sizes, false).unwrap()
}

fn diff(a: &[u8], b: &[u8]) -> (f64, u8) {
    assert_eq!(a.len(), b.len());
    let (sum, max) = a.iter().zip(b).fold((0usize, 0u8), |(s, m), (&x, &y)| {
        let d = x.abs_diff(y);
        (s + usize::from(d), m.max(d))
    });
    (sum as f64 / a.len() as f64, max)
}

type Calls = Arc<Mutex<Vec<(usize, (u32, u32))>>>;
struct ShapeDetector(Calls);
impl Detector for ShapeDetector {
    fn name(&self) -> &'static str {
        "shape-detector"
    }
    fn detect(
        &mut self,
        cam: usize,
        f: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let DetectorFrame::Yuv(v) = f else {
            panic!("expected host image")
        };
        assert_eq!(v.y_plane().len(), (v.width * v.height) as usize);
        self.0.lock().unwrap().push((cam, (v.width, v.height)));
        Ok(vec![])
    }
}

struct Source(Vec<(u32, u32)>, bool, usize);
impl FrameSource for Source {
    fn info(&self) -> SourceInfo {
        SourceInfo {
            layout: StreamLayout::separate(self.0.clone()),
            fps: 30.0,
            fps_rational: Some((30, 1)),
            total_frames: Some(4),
        }
    }
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        if self.2 == 0 {
            return Ok(None);
        }
        self.2 -= 1;
        Ok(Some(SourceFrame::untimed(frames(&self.0, self.1))))
    }
}

#[test]
fn independent_sizes_preserve_sampling_geometry_detection_and_validation() {
    let (ref_imgs, ref_cpu) = ([(256, 128); 2].map(image), cpu(vec![(256, 128); 2]));
    let ref_planes: Vec<_> = ref_imgs.iter().map(Nv12Data::as_planes).collect();
    let mut ref_s = Session::with_executor(Executor::Cpu(Box::new(cpu(vec![(64, 32); 2]))));
    let ref_fov = ref_s.prepare_coverage().unwrap();

    for sizes in [
        vec![(64, 32), (128, 64)],
        vec![(128, 64), (64, 32)],
        vec![(64, 32), (128, 16)],
    ] {
        let exec = cpu(sizes.clone());
        let data: Vec<_> = sizes.iter().copied().map(image).collect();
        let planes: Vec<_> = data.iter().map(Nv12Data::as_planes).collect();
        for yaw in [-0.7, 0.0, 0.7] {
            let p = RenderPose {
                yaw,
                pitch: 0.0,
                fov_degrees: 80.0,
            };
            let (mean, max) = diff(
                &exec.stitch_nv12(&planes, p).unwrap(),
                &ref_cpu.stitch_nv12(&ref_planes, p).unwrap(),
            );
            assert!(mean < 0.6 && max <= 5);
        }
        let mut mixed = Session::with_executor(Executor::Cpu(Box::new(exec)));
        assert_eq!(mixed.prepare_coverage().unwrap(), ref_fov);
        assert_eq!(
            mixed.calibration().map_source_point(0, [0.3, 0.4]),
            ref_s.calibration().map_source_point(0, [0.3, 0.4])
        );
        for (planar, depth) in [(false, 0), (true, 3)] {
            let mut s = Session::with_executor(Executor::Cpu(Box::new(cpu(sizes.clone()))));
            s.set_constrained_look(false);
            let calls = Calls::default();
            s.set_detector(Box::new(ShapeDetector(calls.clone())));
            s.set_lookahead(depth, 1_000_000);
            assert_eq!(
                s.run(
                    &mut Source(sizes.clone(), planar, 4),
                    4,
                    &AtomicBool::new(false),
                    None
                )
                .unwrap()
                .frames_processed,
                4
            );
            assert_eq!(
                *calls.lock().unwrap(),
                (0..4)
                    .flat_map(|_| sizes.iter().copied().enumerate())
                    .collect::<Vec<_>>()
            );
        }
    }

    for bad in [
        vec![],
        vec![(64, 32)],
        vec![(64, 32), (0, 32)],
        vec![(64, 32), (63, 32)],
    ] {
        assert!(CpuExecutor::new(cal(), vp(), bad, false).is_err());
    }
    let mut s = Session::with_executor(Executor::Cpu(Box::new(cpu(vec![(64, 32); 2]))));
    s.set_constrained_look(false);
    let calls = Calls::default();
    s.set_detector(Box::new(ShapeDetector(calls.clone())));
    for planar in [false, true] {
        let bad = frames(&[(64, 32), (128, 16)], planar);
        assert!(
            s.submit_frame(&bad, 1.0 / 30.0).is_err()
                && s.render_frame(&bad, RenderPose::default(), None).is_err()
        );
    }
    let mut src = Source(vec![(64, 32), (128, 16)], true, 4);
    assert!(
        s.run(&mut src, 4, &AtomicBool::new(false), None).is_err()
            && src.2 == 4
            && calls.lock().unwrap().is_empty()
    );
}

#[test]
#[cfg(feature = "gpu")]
fn gpu_upload_matches_independent_cpu_sampling() {
    use reco_core::gpu::GpuContext;
    use reco_core::render::renderer::InputFormat;
    use reco_core::stitch::{GpuExecutor, GpuExecutorConfig};
    let Ok(gpu) = GpuContext::new_blocking() else {
        return;
    };
    for sizes in [vec![(64, 32), (128, 64)], vec![(64, 32), (128, 16)]] {
        let cpu = cpu(sizes.clone());
        let mut g = GpuExecutor::new(
            gpu.clone(),
            GpuExecutorConfig {
                viewport_size: vp(),
                ..GpuExecutorConfig::new(cal(), sizes.clone(), InputFormat::Nv12)
            },
        )
        .unwrap();
        let data: Vec<_> = sizes.iter().copied().map(image).collect();
        let planes: Vec<_> = data.iter().map(Nv12Data::as_planes).collect();
        for yaw in [-0.7, 0.0, 0.7] {
            let p = RenderPose {
                yaw,
                pitch: 0.0,
                fov_degrees: 80.0,
            };
            let (mean, max) = diff(
                &g.stitch(&planes, p).unwrap(),
                &cpu.stitch_nv12(&planes, p).unwrap(),
            );
            assert!(mean < 0.5 && max <= 2);
        }
    }
}
