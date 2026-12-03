//! Finite-input integrity across extraction and worker boundaries.

#![cfg(feature = "ffmpeg")]

use ffmpeg_next as ffmpeg;
use reco_core::source::{FrameSet, FrameSource};
use reco_io::FileSource;
use reco_io::InputPath;
use reco_io::ffmpeg::decoder::{DecodeBackend, DecodeError, VideoDecoder};

const FRAMES: usize = 48;
const WIDTH: u32 = 128;
const HEIGHT: u32 = 96;

#[test]
fn recording_rotation_changes_follow_the_camera_baseline_not_the_other_camera() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.mp4");
    fixture(&first);
    for (angle, expected) in [(90, 270), (180, 180), (270, 90), (360, 0), (-180, 180)] {
        let later = dir.path().join(format!("rotation-{angle}.mp4"));
        let output = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-nostdin",
                "-display_rotation",
                &angle.to_string(),
                "-i",
            ])
            .arg(&first)
            .args(["-map", "0:v:0", "-c", "copy"])
            .arg(&later)
            .output()
            .expect("ffmpeg fixture remuxer");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            VideoDecoder::open_software(&later).unwrap().rotation(),
            expected
        );
        let reports = reco_io::adapters::inspect_recordings(&[InputPath::Chained(vec![
            first.clone(),
            later.clone(),
        ])]);
        assert_eq!(reports[0].different, [false, expected != 0]);
        assert_eq!(reports[0].recording_warnings.len(), 2);
        assert!(reports[0].recording_warnings[0].is_empty());
        assert_eq!(reports[0].recording_warnings[1].is_empty(), expected == 0);
        if expected == 0 {
            assert!(reports[0].warnings.is_empty());
        } else {
            assert_eq!(
                reports[0].warnings,
                [format!(
                    "rotation-{angle}.mp4: rotation {expected}° (expected 0°)."
                )]
            );
            let reordered = reco_io::adapters::inspect_recordings(&[InputPath::Chained(vec![
                later.clone(),
                first.clone(),
            ])]);
            assert_eq!(reordered[0].different, [false, true]);
            assert!(reordered[0].recording_warnings[0].is_empty());
            assert_eq!(reordered[0].recording_warnings[1], reordered[0].warnings[0]);
            assert_eq!(
                reordered[0].warnings,
                [format!("first.mp4: rotation 0° (expected {expected}°).")]
            );
        }
        let cameras = reco_io::adapters::inspect_recordings(&[
            InputPath::Single(first.clone()),
            InputPath::Single(later),
        ]);
        assert!(
            cameras
                .iter()
                .all(|report| report.warnings.is_empty() && report.different == [false])
        );
    }
}

#[test]
fn chained_recordings_warn_on_later_settings_before_playback_reaches_them() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.mp4");
    let resized = dir.path().join("resized.mp4");
    let faster = dir.path().join("faster.mp4");
    fixture_size(&first, "libx264", 128, 96);
    fixture_size(&resized, "libx264", 256, 192);
    fixture_rate(&faster, "libx264", 128, 96, (60, 1));
    for later in [&resized, &faster] {
        let warnings = reco_io::adapters::inspect_recordings(&[InputPath::Chained(vec![
            first.clone(),
            later.clone(),
        ])]);
        assert_eq!(warnings[0].warnings.len(), 1);
        assert_eq!(warnings[0].different, vec![false, true]);
        assert!(warnings[0].recording_warnings[0].is_empty());
        assert_eq!(warnings[0].recording_warnings[1], warnings[0].warnings[0]);
        assert_eq!(warnings[0].first_size, Some((128, 96)));
        assert_eq!(warnings[0].first_rate, Some((30, 1)));
        assert!(warnings[0].warnings[0].contains(later.file_name().unwrap().to_str().unwrap()));
        let reordered = reco_io::adapters::inspect_recordings(&[InputPath::Chained(vec![
            later.clone(),
            first.clone(),
        ])]);
        assert_eq!(
            reordered[0].first_size,
            Some(if later == &resized {
                (256, 192)
            } else {
                (128, 96)
            })
        );
        assert_eq!(
            reordered[0].first_rate,
            Some(if later == &faster { (60, 1) } else { (30, 1) })
        );
        assert_eq!(reordered[0].different, vec![false, true]);
        assert!(reordered[0].warnings[0].contains("first.mp4"));
    }
    let matching = reco_io::adapters::inspect_recordings(&[InputPath::Chained(vec![
        first.clone(),
        first.clone(),
    ])]);
    assert!(matching[0].warnings.is_empty());
    assert_eq!(matching[0].different, vec![false, false]);
    let differences = reco_io::adapters::inspect_recordings(&[
        InputPath::Single(first.clone()),
        InputPath::Single(resized),
    ]);
    assert_eq!(differences[0].different, vec![false]);
    assert_eq!(differences[1].different, vec![true]);
    assert!(differences[0].recording_warnings[0].is_empty());
    assert!(differences[1].recording_warnings[0].contains("resolutions differ"));
    assert!(
        differences.iter().all(|report| report.warnings.len() == 1
            && report.warnings[0].contains("resolutions differ"))
    );
    let differences = reco_io::adapters::inspect_recordings(&[
        InputPath::Single(first.clone()),
        InputPath::Single(faster),
    ]);
    assert!(
        differences.iter().all(|report| report.warnings.len() == 1
            && report.warnings[0].contains("without resampling"))
    );
    let unreadable = reco_io::adapters::inspect_recordings(&[InputPath::Chained(vec![
        dir.path().join("missing.mp4"),
        first,
    ])]);
    assert!(unreadable[0].warnings[0].contains("could not be checked"));
    assert_eq!(
        unreadable[0].recording_warnings[0],
        unreadable[0].warnings[0]
    );
    assert!(unreadable[0].recording_warnings[1].is_empty());
}

#[test]
fn independent_input_dimensions_survive_decode_and_cpu_render() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::geometry::RenderPose;
    use reco_core::projection::LShape;
    use reco_core::render::viewport::ViewportSize;
    use reco_core::stitch::CpuExecutor;
    let dir = tempfile::tempdir().unwrap();
    let sizes = [(128, 96), (256, 192), (192, 64)];
    let paths = sizes.map(|(w, h)| {
        let path = dir.path().join(format!("{w}x{h}.mp4"));
        fixture_size(&path, "libx264", w, h);
        path
    });
    for order in [[0, 1], [1, 0], [0, 2], [2, 0]] {
        let inputs = order.map(|i| InputPath::Single(paths[i].clone()));
        let expected = order.map(|i| sizes[i]);
        let mut source = FileSource::open_host(&inputs, 0, true).unwrap();
        assert_eq!(source.info().camera_sizes, expected);
        let cal = Calibration::new(
            vec![Lens::flat(128, 96); 2],
            LShape {
                intersect: 0.5,
                x_ty: 0.0,
                x_rz: 0.0,
                z_rx: 0.0,
                x_rx: 0.0,
                z_rz: 0.0,
                blend_width: 0.05,
                seam_offset: 0.0,
            },
            Framing {
                axis_offset: 0.25,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let cpu = CpuExecutor::new(
            cal,
            ViewportSize {
                width: 64,
                height: 36,
            },
            expected.to_vec(),
            false,
        )
        .unwrap();
        for _ in 0..FRAMES {
            let FrameSet::Yuv420p(images) = source.next_frame().unwrap().unwrap().images else {
                panic!("expected host frames")
            };
            assert_eq!(images.iter().map(|i| i.size).collect::<Vec<_>>(), expected);
            let rendered = cpu
                .stitch_yuv(
                    &images.iter().map(|i| i.as_planes()).collect::<Vec<_>>(),
                    RenderPose::default(),
                )
                .unwrap();
            assert_eq!(rendered.len(), 64 * 36 * 4);
        }
        assert!(source.next_frame().unwrap().is_none());
    }
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan external-memory interop"]
fn mixed_native_inputs_preserve_pixels_detection_order_and_lookahead() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
    use reco_core::projection::LShape;
    use reco_core::render::{renderer::InputFormat, viewport::ViewportSize};
    use reco_core::session::{SinkOptions, StitchSession};
    use reco_core::sink::{OutputFrame, OutputSink, SinkError, SinkInput};
    use reco_core::stitch::{Executor, GpuExecutor, GpuExecutorConfig};
    use std::sync::{Arc, Mutex, atomic::AtomicBool};

    struct Capture(Arc<Mutex<Vec<Vec<u8>>>>);
    impl OutputSink for Capture {
        fn name(&self) -> &str {
            "capture"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(reco_core::sink::PixelFormat::Nv12)
        }
        fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.0.lock().unwrap().push(frame.data.to_vec());
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }
    struct CheckInputs {
        sizes: Vec<(u32, u32)>,
        counts: Arc<Mutex<[usize; 2]>>,
    }
    impl Detector for CheckInputs {
        fn name(&self) -> &'static str {
            "native-pixel-oracle"
        }
        fn prefers_cuda_nv12(&self) -> bool {
            true
        }
        fn detect(
            &mut self,
            camera: usize,
            frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            let DetectorFrame::CudaNv12(frame) = frame else {
                panic!("native delivery required")
            };
            assert_eq!((frame.width, frame.height), self.sizes[camera]);
            let mut counts = self.counts.lock().unwrap();
            let mut sample = [0u8; 1];
            let offset = frame.y_pitch * (frame.height as usize - 1) + frame.width as usize - 1;
            // SAFETY: this is one byte inside the live decoded Y allocation.
            unsafe {
                reco_core::interop::cuda::cuda_memcpy_dtoh(
                    sample.as_mut_ptr().cast(),
                    frame.y_ptr + offset as u64,
                    1,
                )
                .unwrap();
            }
            assert!(sample[0].abs_diff(32 + counts[camera] as u8 * 4) <= 2);
            counts[camera] += 1;
            Ok(Vec::new())
        }
    }
    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    assert!(
        gpu.supports_zero_copy(),
        "NVIDIA renderer required: {}",
        gpu.gpu_name()
    );
    let dir = tempfile::tempdir().unwrap();
    let sizes = [(128, 96), (256, 192), (192, 64)];
    let paths = sizes.map(|(w, h)| {
        let path = dir.path().join(format!("{w}x{h}.mp4"));
        fixture_size(&path, "libx264", w, h);
        path
    });
    for order in [[0, 1], [1, 0], [0, 2], [2, 0]] {
        let inputs = order.map(|i| InputPath::Single(paths[i].clone()));
        let source_sizes: Vec<_> = order.iter().map(|&i| sizes[i]).collect();
        let run = |native: bool, depth: usize| {
            let mut source = if native {
                reco_io::FileSource::open(&inputs, &gpu, 0).unwrap()
            } else {
                reco_io::FileSource::open_host(&inputs, 0, true).unwrap()
            };
            assert_eq!(source.is_gpu_resident(), native);
            assert_eq!(source.info().camera_sizes, source_sizes);
            let cal = Calibration::new(
                vec![Lens::flat(128, 96); 2],
                LShape {
                    intersect: 0.5,
                    x_ty: 0.0,
                    x_rz: 0.0,
                    z_rx: 0.0,
                    x_rx: 0.0,
                    z_rz: 0.0,
                    blend_width: 0.05,
                    seam_offset: 0.0,
                },
                Framing {
                    axis_offset: 0.25,
                    tilt: 0.0,
                    roll: 0.0,
                },
            );
            let mut config = GpuExecutorConfig::new(
                cal,
                source_sizes.clone(),
                if native {
                    InputFormat::Nv12
                } else {
                    InputFormat::Yuv420p
                },
            );
            config.viewport_size = ViewportSize {
                width: 64,
                height: 36,
            };
            let executor = GpuExecutor::new(gpu.clone(), config).unwrap();
            let mut session =
                StitchSession::with_executor(Executor::Gpu(Box::new(executor))).unwrap();
            session.core_mut().set_constrained_look(false);
            session.set_lookahead(depth, usize::MAX);
            let counts = Arc::new(Mutex::new([0; 2]));
            if native {
                session.set_detector(Box::new(CheckInputs {
                    sizes: source_sizes.clone(),
                    counts: counts.clone(),
                }));
                session.set_detection_interval(1);
            }
            let output = Arc::new(Mutex::new(Vec::new()));
            session
                .add_sink(
                    Box::new(Capture(output.clone())),
                    SinkOptions::inline_lossy(),
                )
                .unwrap();
            assert_eq!(
                session
                    .run(&mut source, u64::MAX, &AtomicBool::new(false), None)
                    .unwrap()
                    .frames_processed,
                FRAMES as u64
            );
            session.finish().unwrap();
            if native {
                assert_eq!(*counts.lock().unwrap(), [FRAMES; 2]);
            }
            let frames = output.lock().unwrap().clone();
            assert_eq!(frames.len(), FRAMES);
            frames
        };
        let reference = run(false, 0);
        for depth in [0, 3] {
            let actual = run(true, depth);
            for (expected, actual) in reference.iter().zip(actual) {
                assert_eq!(expected.len(), actual.len());
                assert!(
                    expected
                        .iter()
                        .zip(actual)
                        .all(|(&a, b)| a.abs_diff(b) <= 2)
                );
            }
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn file_source_falls_back_at_open_when_hwaccel_is_disabled() {
    // Run with a process-local override so other decoder tests keep their backend.
    const CHILD: &str = "RECO_TEST_FILE_SOURCE_SOFTWARE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "file_source_falls_back_at_open_when_hwaccel_is_disabled",
            ])
            .env(CHILD, "1")
            .env("RECO_NO_HWACCEL", "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{output:?}"
        );
        return;
    }

    let gpu =
        match reco_core::gpu::GpuContext::new_blocking() {
            Ok(gpu) => gpu,
            Err(
                reco_core::gpu::GpuError::NoAdapter | reco_core::gpu::GpuError::AdapterRequest(_),
            ) if std::env::var_os("RECO_REQUIRE_GPU").is_none() => return,
            Err(error) => panic!("GPU init: {error}"),
        };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("host.mp4");
    fixture(&path);
    let mut source = FileSource::open(&[InputPath::Single(path)], &gpu, 0).unwrap();
    assert_eq!(source.decode_backend(), DecodeBackend::Software);
    assert_eq!(source.decode_mode(), "Host YUV420P");
    assert!(!source.is_gpu_resident());
    let FrameSet::Yuv420p(cameras) = source.next_frame().unwrap().unwrap().images else {
        panic!("expected host planes");
    };
    assert_pixels(&cameras[0].y, &cameras[0].u, &cameras[0].v, 0);
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVDEC and a non-matching Vulkan adapter"]
fn cuda_decode_uses_host_transfer_for_an_incompatible_renderer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reordered.mp4");
    fixture(&path);
    assert_eq!(
        VideoDecoder::open(&path).unwrap().backend(),
        DecodeBackend::Cuda
    );
    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    assert!(!gpu.supports_cuda_zero_copy());
    let input = InputPath::Single(path);
    for count in [1, 2] {
        let mut source = reco_io::FileSource::open(&vec![input.clone(); count], &gpu, 0).unwrap();
        assert!(!source.is_gpu_resident());
        for index in 0..FRAMES {
            let FrameSet::Yuv420p(cameras) = source.next_frame().unwrap().unwrap().images else {
                panic!("expected host-backed frames");
            };
            assert_eq!(cameras.len(), count);
            for frame in cameras {
                assert_pixels(&frame.y, &frame.u, &frame.v, index);
            }
        }
        assert!(source.next_frame().unwrap().is_none());
        assert!(source.is_exhausted());
    }
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan external-memory interop"]
fn cuda_mono_session_preserves_pixels_order_and_buffered_tail() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::projection::Cylinder;
    use reco_core::render::renderer::InputFormat;
    use reco_core::session::{SinkOptions, StitchSession};
    use reco_core::sink::{OutputFrame, OutputSink, SinkError, SinkInput};
    use reco_core::stitch::{Executor, GpuExecutor, GpuExecutorConfig};
    use std::sync::{Arc, Mutex, atomic::AtomicBool};

    struct Capture(Arc<Mutex<Vec<Vec<u8>>>>);
    impl OutputSink for Capture {
        fn name(&self) -> &str {
            "capture"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(reco_core::sink::PixelFormat::Nv12)
        }
        fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.0.lock().unwrap().push(frame.data.to_vec());
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }
    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    for (width, height) in [(WIDTH, HEIGHT), (7500, 2500)] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("reordered.mp4");
        fixture_size(&path, "libx264", width, height);
        let input = InputPath::Single(path);
        let run = |native: bool, depth: usize, limit: u64, budget: usize| {
            let mut source = if native {
                reco_io::FileSource::open(std::slice::from_ref(&input), &gpu, 0).unwrap()
            } else {
                reco_io::FileSource::open_host(std::slice::from_ref(&input), 0, true).unwrap()
            };
            assert_eq!(
                source.is_gpu_resident(),
                native,
                "adapter={}, zero_copy={}, mode={}, size={width}x{height}",
                gpu.gpu_name(),
                gpu.supports_zero_copy(),
                source.decode_mode()
            );
            let cal = Calibration::new(
                vec![Lens::flat(width, height)],
                Cylinder {
                    radius: f64::from(width),
                    ..Default::default()
                },
                Framing {
                    axis_offset: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                },
            );
            let mut config = {
                let source_sizes = vec![(width, height); cal.projection.camera_count()];
                GpuExecutorConfig::new(
                    cal,
                    source_sizes,
                    if native {
                        InputFormat::Nv12
                    } else {
                        InputFormat::Yuv420p
                    },
                )
            };
            config.viewport_size = reco_core::render::viewport::ViewportSize {
                width: 64,
                height: 48,
            };
            let executor = GpuExecutor::new(gpu.clone(), config).unwrap();
            let mut session =
                StitchSession::with_executor(Executor::Gpu(Box::new(executor))).unwrap();
            session.core_mut().set_constrained_look(false);
            session.set_lookahead(depth, budget);
            let frames = Arc::new(Mutex::new(Vec::new()));
            session
                .add_sink(
                    Box::new(Capture(frames.clone())),
                    SinkOptions::inline_lossy(),
                )
                .unwrap();
            let result = session
                .run(&mut source, limit, &AtomicBool::new(false), None)
                .map_err(|error| error.to_string())?;
            let reuse = native && depth <= 5 && limit == u64::MAX && budget == usize::MAX;
            if reuse {
                struct HostFrame {
                    info: reco_core::source::SourceInfo,
                    frame: Option<FrameSet>,
                }
                impl FrameSource for HostFrame {
                    fn info(&self) -> reco_core::source::SourceInfo {
                        self.info.clone()
                    }
                    fn next_frame(
                        &mut self,
                    ) -> Result<
                        Option<reco_core::source::SourceFrame>,
                        reco_core::source::SourceError,
                    > {
                        Ok(self
                            .frame
                            .take()
                            .map(reco_core::source::SourceFrame::untimed))
                    }
                }
                // Switch ownership after real decoded frames have been staged
                // and rendered. The one-frame host allowance is smaller than
                // the native pool; rendering must sample the new upload.
                let image = reco_core::source::Nv12Data {
                    size: (width, height),
                    y: vec![128; width as usize * height as usize],
                    uv: vec![128; width as usize * height as usize / 2],
                };
                session.set_lookahead(5, image.y.capacity() + image.uv.capacity());
                let mut host = HostFrame {
                    info: source.info(),
                    frame: Some(FrameSet::Nv12(vec![image.into()])),
                };
                assert_eq!(
                    session
                        .run(&mut host, u64::MAX, &AtomicBool::new(false), None)
                        .unwrap()
                        .frames_processed,
                    result.frames_processed + 1
                );
            }
            session.finish().unwrap();
            let mut frames = frames.lock().unwrap().clone();
            assert_eq!(
                result.frames_processed as usize + usize::from(reuse),
                frames.len()
            );
            if reuse {
                let center = frames.last().unwrap()[24 * 64 + 32];
                assert!(
                    center.abs_diff(128) <= 2,
                    "host frame center={center}, input={width}x{height}"
                );
                frames.pop();
            }
            Ok::<_, String>(frames)
        };
        let reference = run(false, 0, u64::MAX, usize::MAX).unwrap();
        assert_eq!(reference.len(), FRAMES);
        assert!(reference.windows(2).all(|pair| pair[0] != pair[1]));
        for depth in [0, 5, FRAMES + 3] {
            for limit in [1, 2, 7, u64::MAX] {
                let actual = run(true, depth, limit, usize::MAX).unwrap();
                assert_eq!(actual.len(), FRAMES.min(limit as usize));
                for (index, (expected, actual)) in reference.iter().zip(&actual).enumerate() {
                    assert_eq!(expected.len(), actual.len());
                    let max_error = expected
                        .iter()
                        .zip(actual)
                        .map(|(&a, &b)| a.abs_diff(b))
                        .max()
                        .unwrap();
                    assert!(
                        max_error <= 2,
                        "{width}x{height} frame {index}, depth {depth}, limit {limit}: error {max_error}"
                    );
                }
            }
        }
        // Depth five stages the current frame plus five future frames.
        let exact_budget = width as usize * height as usize * 3 / 2 * 6;
        assert_eq!(run(true, 5, u64::MAX, exact_budget).unwrap().len(), FRAMES);
        let Err(error) = run(true, 5, u64::MAX, exact_budget - 1) else {
            panic!("one byte below the required budget must fail");
        };
        assert!(error.contains("image storage"), "{error}");
    }
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires Linux VA-API hardware decode and Vulkan DMA-BUF modifier import"]
fn vaapi_zero_copy_preserves_pixels_immediate_and_lookahead() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::projection::{Cylinder, LShape};
    use reco_core::render::renderer::InputFormat;
    use reco_core::session::{SinkOptions, StitchSession};
    use reco_core::sink::{OutputFrame, OutputSink, SinkError, SinkInput};
    use reco_core::stitch::{Executor, GpuExecutor, GpuExecutorConfig};
    use std::sync::{Arc, Mutex, atomic::AtomicBool};

    struct Capture(Arc<Mutex<Vec<Vec<u8>>>>);
    impl OutputSink for Capture {
        fn name(&self) -> &str {
            "capture"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(reco_core::sink::PixelFormat::Nv12)
        }
        fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.0.lock().unwrap().push(frame.data.to_vec());
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    assert!(
        gpu.supports_dmabuf_zero_copy(),
        "adapter {} does not support Vulkan DMA-BUF modifier import",
        gpu.gpu_name()
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vaapi_reordered.mp4");
    fixture(&path);
    assert_eq!(
        VideoDecoder::open(&path).unwrap().backend(),
        DecodeBackend::Vaapi,
        "expected VA-API decode backend (hint: set CUDA_VISIBLE_DEVICES=\"\" on hybrid hosts)"
    );
    let input = InputPath::Single(path);

    for cameras in [1usize, 2usize] {
        let inputs = vec![input.clone(); cameras];
        let run = |native: bool, depth: usize| {
            let mut source = if native {
                reco_io::FileSource::open(&inputs, &gpu, 0).unwrap()
            } else {
                reco_io::FileSource::open_host(&inputs, 0, true).unwrap()
            };
            assert_eq!(
                source.is_gpu_resident(),
                native,
                "adapter={}, mode={}, cameras={cameras}",
                gpu.gpu_name(),
                source.decode_mode()
            );
            if native {
                assert_eq!(source.decode_mode(), "VAAPI zero-copy (DRM/Vulkan)");
            }
            let framing = Framing {
                axis_offset: if cameras == 1 { 0.0 } else { 1.0 },
                tilt: 0.0,
                roll: 0.0,
            };
            let cal = if cameras == 1 {
                Calibration::new(
                    vec![Lens::flat(WIDTH, HEIGHT)],
                    Cylinder {
                        radius: f64::from(WIDTH),
                        ..Default::default()
                    },
                    framing,
                )
            } else {
                Calibration::new(
                    vec![Lens::flat(WIDTH, HEIGHT); 2],
                    LShape {
                        intersect: 0.5,
                        x_ty: 0.0,
                        x_rx: 0.0,
                        x_rz: 0.0,
                        z_rx: 0.0,
                        z_rz: 0.0,
                        blend_width: 0.05,
                        seam_offset: 0.0,
                    },
                    framing,
                )
            };
            let source_sizes = vec![(WIDTH, HEIGHT); cameras];
            let mut config = GpuExecutorConfig::new(
                cal,
                source_sizes,
                if native {
                    InputFormat::Nv12
                } else {
                    InputFormat::Yuv420p
                },
            );
            config.viewport_size = reco_core::render::viewport::ViewportSize {
                width: 64,
                height: 48,
            };
            let executor = GpuExecutor::new(gpu.clone(), config).unwrap();
            let mut session =
                StitchSession::with_executor(Executor::Gpu(Box::new(executor))).unwrap();
            session.core_mut().set_constrained_look(false);
            session.set_lookahead(depth, usize::MAX);
            let frames = Arc::new(Mutex::new(Vec::new()));
            session
                .add_sink(
                    Box::new(Capture(frames.clone())),
                    SinkOptions::inline_lossy(),
                )
                .unwrap();
            let result = session
                .run(&mut source, u64::MAX, &AtomicBool::new(false), None)
                .unwrap();
            session.finish().unwrap();
            let captured = frames.lock().unwrap().clone();
            assert_eq!(result.frames_processed as usize, captured.len());
            captured
        };

        let reference = run(false, 0);
        assert_eq!(reference.len(), FRAMES);
        assert!(reference.windows(2).all(|pair| pair[0] != pair[1]));

        for depth in [0usize, 5usize] {
            let actual = run(true, depth);
            assert_eq!(actual.len(), FRAMES);
            for (index, (expected, actual)) in reference.iter().zip(&actual).enumerate() {
                assert_eq!(expected.len(), actual.len());
                let max_error = expected
                    .iter()
                    .zip(actual)
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap();
                assert!(
                    max_error <= 2,
                    "cameras={cameras} frame {index} depth {depth}: max pixel error {max_error}"
                );
            }
        }
    }
}

fn fixture(path: &std::path::Path) {
    fixture_encoding(path, "libx264");
}

#[test]
fn file_counts_follow_chains_and_alignment_without_limiting_decode() {
    assert_file_counts(false);
}

#[test]
fn unusable_rate_is_unknown_not_thirty_fps() {
    assert_source_rates(false);
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan external-memory interop"]
fn native_sources_preserve_unknown_rates_and_reject_mismatches() {
    assert_source_rates(true);
}

fn assert_source_rates(native: bool) {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::projection::{Cylinder, LShape};
    use std::sync::{Arc, atomic::AtomicBool};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unusable-rate.mp4");
    fixture_rate(&path, "libx264", WIDTH, HEIGHT, (2000, 1));
    let normal = dir.path().join("normal.mp4");
    fixture(&normal);
    #[cfg(feature = "gpu")]
    let gpu = native.then(|| reco_core::gpu::GpuContext::new_blocking().unwrap());
    let open = |inputs: &[InputPath]| {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &gpu {
            return reco_io::FileSource::open(inputs, gpu, 0);
        }
        reco_io::FileSource::open_host(inputs, 0, true)
    };
    for paths in [
        vec![path.clone()],
        vec![path.clone(), normal.clone()],
        vec![normal.clone(), path.clone()],
    ] {
        let inputs: Vec<_> = paths.into_iter().map(InputPath::Single).collect();
        let mut source = open(&inputs).unwrap();
        assert_eq!(source.is_gpu_resident(), native);
        assert_eq!(source.info().fps_rational, None);
        assert_eq!(source.info().fps, 0.0);
        source.seek(1).unwrap();
        source.start_decoding();
        assert!(
            source.next_frame().unwrap().is_some(),
            "missing timing must not prevent raw decoding"
        );
        drop(source);

        let lenses = vec![Lens::flat(WIDTH, HEIGHT); inputs.len()];
        let framing = Framing {
            axis_offset: 0.25,
            tilt: 0.0,
            roll: 0.0,
        };
        let cal = if inputs.len() == 1 {
            Calibration::new(lenses, Cylinder::default(), framing)
        } else {
            Calibration::new(
                lenses,
                LShape {
                    intersect: 0.5,
                    x_ty: 0.0,
                    x_rz: 0.0,
                    z_rx: 0.0,
                    x_rx: 0.0,
                    z_rz: 0.0,
                    blend_width: 0.05,
                    seam_offset: 0.0,
                },
                framing,
            )
        };
        let output = dir.path().join("output.mp4");
        let job = || {
            let job = reco_io::StitchJob::with_calibration(inputs.clone(), cal.clone(), &output)
                .on_session(|_, _| panic!("invalid timing must fail before session setup"));
            if native { job } else { job.cpu() }
        };
        for existing in [false, true] {
            if existing {
                std::fs::write(&output, b"existing output").unwrap();
            }
            let error = job().run(&Arc::new(AtomicBool::new(false))).unwrap_err();
            assert!(
                error.to_string().contains("frame rate is unknown"),
                "{error}"
            );
            if existing {
                assert_eq!(std::fs::read(&output).unwrap(), b"existing output");
                std::fs::remove_file(&output).unwrap();
            } else {
                assert!(!output.exists());
            }
        }
    }
    assert!(matches!(
        reco_io::ffmpeg::calibration_io::probe_video(&path),
        Err(reco_io::ffmpeg::calibration_io::CalibrationIoError::UnknownFrameRate)
    ));
    assert!(matches!(
        reco_io::ffmpeg::calibration_io::extract_frames(&path, &[0]),
        Err(reco_io::ffmpeg::calibration_io::CalibrationIoError::UnknownFrameRate)
    ));
    {
        let layout = reco_io::stacked_video::GridLayout::vstack(WIDTH, HEIGHT / 2, 2).unwrap();
        let mut source =
            reco_io::stacked_video::source::StackedSource::open(layout, &path).unwrap();
        assert_eq!(source.info().fps_rational, None);
        assert_eq!(source.info().fps, 0.0);
        assert!(source.next_tuple().unwrap().is_some());
    }

    let different = dir.path().join("different.mp4");
    fixture_rate(&different, "libx264", WIDTH, HEIGHT, (60, 1));
    for paths in [
        [normal.clone(), different.clone()],
        [different, normal.clone()],
    ] {
        let error = open(&paths.map(InputPath::Single))
            .err()
            .expect("mismatched input rates must fail at source setup");
        assert!(error.to_string().contains("frame rate mismatch"), "{error}");
    }
    let fractional = dir.path().join("fractional.mp4");
    fixture_rate(&fractional, "libx264", WIDTH, HEIGHT, (30000, 1001));
    let inputs = [InputPath::Single(fractional), InputPath::Single(normal)];
    let source = open(&inputs).unwrap();
    assert_eq!(source.info().fps_rational, Some((30000, 1001)));
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan external-memory interop"]
fn native_file_counts_match_host_sources() {
    assert_file_counts(true);
}

fn assert_file_counts(native: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("input.mp4");
    fixture(&path);
    let single = InputPath::Single(path.clone());
    let chain = InputPath::Chained(vec![path.clone(), path]);
    #[cfg(feature = "gpu")]
    let gpu = native.then(|| reco_core::gpu::GpuContext::new_blocking().unwrap());
    let open = |inputs: &[InputPath], offset| {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &gpu {
            return reco_io::FileSource::open(inputs, gpu, offset);
        }
        reco_io::FileSource::open_host(inputs, offset, true)
    };
    for (inputs, offset, expected) in [
        (vec![single.clone()], 7, FRAMES),
        (vec![chain.clone()], 0, 2 * FRAMES),
        (vec![single.clone(), chain.clone()], 7, FRAMES),
        (vec![single.clone(), chain.clone()], -7, FRAMES - 7),
        (vec![chain.clone(), single.clone()], 7, FRAMES - 7),
        (vec![chain, single.clone()], -7, FRAMES),
        (vec![single.clone(), single.clone()], i64::MIN, 0),
    ] {
        let mut source = open(&inputs, offset).unwrap();
        assert_eq!(source.is_gpu_resident(), native);
        assert_eq!(source.info().total_frames, Some(expected as u64));
        assert_eq!(source.total_frames(), Some(expected as u64));
        source.start_decoding();
        let mut decoded = 0;
        while source.next_frame().unwrap().is_some() {
            decoded += 1;
        }
        assert_eq!(decoded, expected);
    }

    let source = reco_io::FileSource::open_host(&vec![single; 3], 7, true).unwrap();
    assert_eq!(source.total_frames(), Some(FRAMES as u64));
}

#[test]
fn job_setup_and_completion_are_explicit() {
    use reco_core::session::types::RunCompletion;
    use reco_io::stitch_job::StitchError;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.mp4");
    fixture(&input);
    let output = dir.path().join("output.mp4");
    let job = || {
        let lens =
            reco_core::calibration::Lens::fisheye(WIDTH, HEIGHT, 64.0, 64.0, 64.0, 48.0, [0.0; 4]);
        let cal = reco_core::calibration::Calibration::new(
            vec![lens.clone(), lens],
            reco_core::projection::LShape {
                intersect: 0.5,
                x_ty: 0.0,
                x_rz: 0.0,
                z_rx: 0.0,
                x_rx: 0.0,
                z_rz: 0.0,
                blend_width: 0.05,
                seam_offset: 0.0,
            },
            reco_core::calibration::Framing {
                axis_offset: 0.25,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        reco_io::StitchJob::with_calibration([input.clone(), input.clone()], cal, &output)
            .cpu()
            .resolution(64, 64)
            .audio(reco_io::output::AudioMode::Disabled)
            .encoder_name("libx264")
            .on_session(|session, _| {
                session.core_mut().set_constrained_look(false);
                Ok(())
            })
    };
    let error = job()
        .on_session(|_, _| Err(StitchError::Other("setup failure".into())))
        .on_session(|_, _| panic!("must not run after failure"))
        .run(&std::sync::Arc::new(AtomicBool::new(false)))
        .unwrap_err();
    assert_eq!(error.to_string(), "setup failure");
    assert!(!output.exists(), "failed setup must not create an output");

    let flag = Arc::new(AtomicBool::new(false));
    let result = job()
        .window(reco_io::ProcessingWindow::new(0.051, Some(0.149)).unwrap())
        .on_session(|_, source| {
            assert_eq!(source.info().total_frames, Some(FRAMES as u64));
            Ok(())
        })
        .run(&flag)
        .unwrap();
    assert_eq!(result.frames_processed, 3);
    for start in [2.0, 20.0] {
        let error = job()
            .window(reco_io::ProcessingWindow::from_start(start).unwrap())
            .run(&flag)
            .unwrap_err();
        assert!(
            error.to_string().contains("no video frames remain"),
            "{error}"
        );
    }

    for cancel_during_frames in [true, false] {
        let flag = Arc::new(AtomicBool::new(false));
        let progress_flag = flag.clone();
        let finish_flag = flag.clone();
        let result = job()
            .max_frames(6)
            .on_progress(move |p| {
                if cancel_during_frames && p.frames_completed == 3 {
                    progress_flag.store(true, Ordering::Relaxed);
                }
            })
            .on_finalizing(move || finish_flag.store(true, Ordering::Relaxed))
            .run(&flag)
            .unwrap();
        let expected = if cancel_during_frames { 3 } else { 6 };
        assert_eq!(result.frames_processed, expected);
        assert_eq!(
            result.completion,
            if cancel_during_frames {
                RunCompletion::Cancelled
            } else {
                RunCompletion::Completed
            }
        );
        let mut decoded = VideoDecoder::open_software(&output).unwrap();
        let mut count = 0;
        while decoded.next_frame().unwrap().is_some() {
            count += 1;
        }
        assert_eq!(
            count, expected,
            "partial output must be finalized and decodable"
        );
    }

    struct FailingFinish;
    impl reco_core::sink::OutputSink for FailingFinish {
        fn name(&self) -> &str {
            "failing-finish"
        }
        fn wants(&self) -> reco_core::sink::SinkInput {
            reco_core::sink::SinkInput::CpuBytes(reco_core::sink::PixelFormat::Nv12)
        }
        fn consume(
            &mut self,
            _: reco_core::sink::OutputFrame<'_>,
        ) -> Result<(), reco_core::sink::SinkError> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), reco_core::sink::SinkError> {
            Err(reco_core::sink::SinkError::Finish {
                reason: "finalization failure".into(),
            })
        }
    }
    let flag = Arc::new(AtomicBool::new(false));
    let signal = flag.clone();
    let result = job()
        .on_session(|session, _| {
            session.add_sink(
                Box::new(FailingFinish),
                reco_core::session::SinkOptions::threaded(1),
            )?;
            Ok(())
        })
        .on_progress(move |_| signal.store(true, Ordering::Relaxed))
        .run(&flag);
    assert!(flag.load(Ordering::Relaxed));
    assert!(matches!(result, Err(StitchError::Session(_))), "{result:?}");
}

#[test]
fn host_file_job_preserves_pixels_timing_and_lookahead_tail() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::projection::Cylinder;
    use std::sync::{Arc, atomic::AtomicBool};

    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.mp4");
    fixture(&input);
    let modes: &[bool] = if cfg!(feature = "gpu") {
        &[true]
    } else {
        &[true, false]
    };
    for &software in modes {
        let output = dir.path().join(format!("output-{software}.mp4"));
        let calibration = Calibration::new(
            vec![Lens::flat(WIDTH, HEIGHT)],
            Cylinder {
                radius: 32.0,
                ..Default::default()
            },
            Framing {
                axis_offset: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let mut job = reco_io::StitchJob::with_calibration([input.clone()], calibration, &output)
            .resolution(64, 32)
            .audio(reco_io::output::AudioMode::Disabled)
            .encoder_name("libx264")
            .lookahead(0.1)
            .lookahead_memory_limit(1024 * 1024)
            .on_session(|session, source| {
                assert!(!source.is_gpu_resident());
                session.core_mut().set_constrained_look(false);
                Ok(())
            });
        if software {
            job = job.cpu();
        }
        let result = job.run(&Arc::new(AtomicBool::new(false))).unwrap();
        assert_eq!(result.frames_processed, FRAMES as u64);
        assert_eq!(result.gpu_name, "software (CPU)");
        let mut decoder = VideoDecoder::open_software(&output).unwrap();
        assert_eq!(decoder.frame_rate(), Some((30, 1).into()));
        for index in 0..FRAMES {
            let frame = decoder
                .next_frame()
                .unwrap()
                .expect("missing rendered frame");
            assert_eq!((frame.width, frame.height), (64, 32));
            assert!((frame.timestamp_us - index as i64 * 1_000_000 / 30).abs() <= 1);
            // These source colors remain inside RGB gamut during stitching.
            if (16..32).contains(&index) {
                for (plane, expected) in [
                    (&frame.y, 32 + index as u8 * 4),
                    (&frame.u, 96),
                    (&frame.v, 160),
                ] {
                    assert!(
                        plane.iter().all(|value| value.abs_diff(expected) <= 4),
                        "frame {index}: expected {expected}"
                    );
                }
            }
        }
        assert!(decoder.next_frame().unwrap().is_none());
    }
}

#[test]
fn failed_job_releases_output_before_teardown() {
    for (case, expected) in [
        ("lookahead", "no lookahead image-memory allowance"),
        ("replay", "stacked replay requires two cameras"),
        ("run", "scripted source read failure"),
    ] {
        check_failed_job_teardown(case, expected);
    }
}

#[test]
fn session_hook_error_finishes_attached_sinks_before_source_drop() {
    check_failed_job_teardown("hook", "scripted session hook failure");
}

#[test]
fn source_read_panic_releases_output_before_source_drop() {
    check_failed_job_teardown("panic", "scripted source read panic");
}

fn check_failed_job_teardown(case: &'static str, expected: &'static str) {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::detect::pipeline_event::{PipelineEvent, PipelineEventSink};
    use reco_core::projection::Cylinder;
    use reco_core::session::SinkOptions;
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use reco_core::source::{SourceError, SourceFrame, SourceInfo};
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex, atomic::AtomicBool};

    type Events = Arc<Mutex<Vec<&'static str>>>;

    struct TeardownProbe {
        output: Option<PathBuf>,
        events: Events,
        stage: &'static str,
        panic_on_read: bool,
    }
    impl Drop for TeardownProbe {
        fn drop(&mut self) {
            let mut stage = self.stage;
            if let Some(output) = &self.output {
                let mut open = std::fs::OpenOptions::new();
                open.write(true);
                #[cfg(windows)]
                {
                    use std::os::windows::fs::OpenOptionsExt;
                    open.share_mode(0);
                }
                if let Err(error) = open.open(output) {
                    eprintln!("{stage} could not reopen the output: {error}");
                    stage = "output unavailable during teardown";
                }
                #[cfg(target_os = "linux")]
                if std::fs::read_dir("/proc/self/fd").is_ok_and(|fds| {
                    fds.flatten()
                        .any(|fd| std::fs::read_link(fd.path()).is_ok_and(|path| path == *output))
                }) {
                    stage = "output still open during teardown";
                }
            }
            self.events.lock().unwrap().push(stage);
        }
    }
    impl FrameSource for TeardownProbe {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                camera_sizes: vec![(WIDTH, HEIGHT)],
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: None,
            }
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            assert!(!self.panic_on_read, "scripted source read panic");
            Err(SourceError::Read {
                reason: "scripted source read failure".into(),
            })
        }
    }
    impl PipelineEventSink for TeardownProbe {
        fn emit(&mut self, _: PipelineEvent) {}
    }

    struct FailingFinish(Events);
    impl OutputSink for FailingFinish {
        fn name(&self) -> &str {
            "failing-finish"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _: OutputFrame<'_>) -> Result<(), SinkError> {
            panic!("no frames should reach the sink")
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            self.0.lock().unwrap().push("finish");
            Err(SinkError::Finish {
                reason: "scripted secondary finalization failure".into(),
            })
        }
    }
    impl Drop for FailingFinish {
        fn drop(&mut self) {
            self.0.lock().unwrap().push("sink");
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let output = dir
        .path()
        .canonicalize()
        .unwrap()
        .join(format!("{case}.mp4"));
    let events = Events::default();
    let probe = |stage| TeardownProbe {
        output: (case != "hook").then(|| output.clone()),
        events: events.clone(),
        stage,
        panic_on_read: case == "panic",
    };
    let core = probe("core");
    let sink = FailingFinish(events.clone());
    let calibration = Calibration::new(
        vec![Lens::flat(WIDTH, HEIGHT)],
        Cylinder {
            radius: 32.0,
            ..Default::default()
        },
        Framing {
            axis_offset: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    let job = reco_io::StitchJob::from_source(probe("source"), calibration, &output)
        .cpu()
        .resolution(64, 32)
        .encoder_name("libx264")
        .on_session(move |session, _| {
            session.core_mut().set_constrained_look(false);
            session.set_event_sink(Box::new(core));
            let options = if case == "hook" {
                // Inline sinks require explicit finish on a hook error.
                SinkOptions::inline_lossy()
            } else {
                SinkOptions::threaded(1)
            };
            session.add_sink(Box::new(sink), options)?;
            Ok(())
        });
    let job = match case {
        "hook" => job
            .on_session(move |_, _| Err(reco_io::stitch_job::StitchError::Other(expected.into()))),
        "lookahead" => job.lookahead(0.1).lookahead_memory_limit(0),
        "replay" => job.with_replay_recording(dir.path().join("replay.mkv")),
        _ => job,
    };
    let run = || job.run(&Arc::new(AtomicBool::new(false)));
    if case == "panic" {
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&expected));
    } else {
        let error = run().unwrap_err();
        assert!(error.to_string().contains(expected), "{case}: {error}");
    }
    assert_eq!(
        *events.lock().unwrap(),
        ["finish", "sink", "core", "source"],
        "{case}"
    );
}

fn failed_job_finalizes_its_rendered_prefix(software: bool) {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
    use reco_core::projection::Cylinder;
    use reco_core::session::{SinkDelivery, SinkErrorPolicy, SinkOptions};
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    };

    struct FailAfter(usize);
    impl Detector for FailAfter {
        fn name(&self) -> &'static str {
            "injected-midstream-failure"
        }
        fn detect(
            &mut self,
            _: usize,
            _: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            if self.0 == 0 {
                return Err(DetectorError::UnsupportedFrameKind);
            }
            self.0 -= 1;
            Ok(vec![])
        }
    }
    struct Prefix {
        pts: Arc<Mutex<Vec<Option<i64>>>>,
        finishes: Arc<AtomicU64>,
        fail_finish: bool,
    }
    impl OutputSink for Prefix {
        fn name(&self) -> &'static str {
            "prefix"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.pts.lock().unwrap().push(frame.pts_us);
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            self.finishes.fetch_add(1, Ordering::Relaxed);
            if self.fail_finish {
                return Err(SinkError::Finish {
                    reason: "secondary finish failure".into(),
                });
            }
            Ok(())
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.mp4");
    fixture(&input);
    for lookahead in [0.0, 0.1] {
        for fail_finish in [false, true] {
            let output = dir
                .path()
                .join(format!("prefix-{lookahead}-{fail_finish}.mp4"));
            let calibration = Calibration::new(
                vec![Lens::flat(WIDTH, HEIGHT)],
                Cylinder {
                    radius: 32.0,
                    ..Default::default()
                },
                Framing {
                    axis_offset: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                },
            );
            let processed = Arc::new(AtomicU64::new(0));
            let progress = processed.clone();
            let finalized = Arc::new(AtomicBool::new(false));
            let notify = finalized.clone();
            let pts = Arc::new(Mutex::new(vec![]));
            let finishes = Arc::new(AtomicU64::new(0));
            let observer = Prefix {
                pts: pts.clone(),
                finishes: finishes.clone(),
                fail_finish,
            };
            let mut job =
                reco_io::StitchJob::with_calibration([input.clone()], calibration, &output)
                    .resolution(64, 32)
                    .audio(reco_io::output::AudioMode::Disabled)
                    .encoder_name("libx264")
                    .lookahead(lookahead)
                    .on_session(move |session, _| {
                        session.core_mut().set_constrained_look(false);
                        session.set_detector(Box::new(FailAfter(12)));
                        session.add_sink(
                            Box::new(observer),
                            SinkOptions {
                                delivery: SinkDelivery::Inline,
                                on_error: SinkErrorPolicy::Abort,
                            },
                        )?;
                        Ok(())
                    })
                    .on_progress(move |frame| {
                        progress.store(frame.frames_completed, Ordering::Relaxed);
                    })
                    .on_finalizing(move || {
                        notify.store(true, Ordering::Relaxed);
                    });
            if software {
                job = job.cpu();
            }
            let error = job.run(&Arc::new(AtomicBool::new(false))).unwrap_err();
            assert!(
                error.to_string().contains("injected-midstream-failure"),
                "{error}"
            );
            let expected = processed.load(Ordering::Relaxed) as usize;
            assert!(expected > 0);
            assert_eq!(
                pts.lock().unwrap().len(),
                expected,
                "submitted images were lost on failure"
            );
            assert_eq!(finishes.load(Ordering::Relaxed), 1);
            assert!(finalized.load(Ordering::Relaxed));
            let mut decoded = VideoDecoder::open_software(&output).unwrap();
            let mut count = 0;
            while let Some(frame) = decoded.next_frame().unwrap() {
                let expected_pts =
                    pts.lock().unwrap()[count].unwrap_or(count as i64 * 1_000_000 / 30);
                assert!(frame.timestamp_us.abs_diff(expected_pts) <= 1);
                count += 1;
            }
            assert_eq!(count, expected, "recording must retain the rendered prefix");
        }
    }
}

#[test]
fn failed_cpu_job_finalizes_its_rendered_prefix() {
    failed_job_finalizes_its_rendered_prefix(true);
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a Vulkan adapter and runtime encoding support"]
fn failed_gpu_job_finalizes_its_rendered_prefix() {
    failed_job_finalizes_its_rendered_prefix(false);
}

fn fixture_encoding(path: &std::path::Path, codec_name: &str) {
    fixture_size(path, codec_name, WIDTH, HEIGHT);
}

fn fixture_size(path: &std::path::Path, codec_name: &str, width: u32, height: u32) {
    fixture_rate(path, codec_name, width, height, (30, 1));
}

fn fixture_rate(
    path: &std::path::Path,
    codec_name: &str,
    width: u32,
    height: u32,
    rate: (i32, i32),
) {
    fixture_color(
        path,
        codec_name,
        width,
        height,
        rate,
        ffmpeg::color::Range::Unspecified,
    );
}

fn fixture_color(
    path: &std::path::Path,
    codec_name: &str,
    width: u32,
    height: u32,
    rate: (i32, i32),
    range: ffmpeg::color::Range,
) {
    fixture_with_timestamps(path, codec_name, (width, height), rate, range, 48, |i| i);
}

fn fixture_with_timestamps(
    path: &std::path::Path,
    codec_name: &str,
    (width, height): (u32, u32),
    rate: (i32, i32),
    range: ffmpeg::color::Range,
    gop: u32,
    timestamp: impl Fn(i64) -> i64,
) {
    ffmpeg::init().unwrap();
    let codec = ffmpeg::encoder::find_by_name(codec_name).expect("test encoder");
    let mut output = ffmpeg::format::output(path).unwrap();
    let mut stream = output.add_stream(codec).unwrap();
    let mut encoder = ffmpeg::codec::context::Context::new_with_codec(codec)
        .encoder()
        .video()
        .unwrap();
    encoder.set_width(width);
    encoder.set_height(height);
    encoder.set_format(ffmpeg::format::Pixel::YUV420P);
    encoder.set_color_range(range);
    if range != ffmpeg::color::Range::Unspecified {
        // Require an explicit VUI range flag even for the default limited range.
        encoder.set_colorspace(ffmpeg::color::Space::BT709);
    }
    encoder.set_time_base((rate.1, rate.0));
    encoder.set_frame_rate(Some(rate));
    encoder.set_gop(gop);
    encoder.set_max_b_frames(if codec_name == "libx264" { 3 } else { 0 });
    encoder.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
    stream.set_parameters(&encoder);
    let mut options = ffmpeg::Dictionary::new();
    if codec_name == "libx264" {
        options.set("crf", "10");
        options.set("x264-params", "b-adapt=0:scenecut=0");
    }
    let mut encoder = encoder.open_with(options).unwrap();
    stream.set_parameters(&encoder);
    output.write_header().unwrap();
    let time_base = output.stream(0).unwrap().time_base();

    let drain = |encoder: &mut ffmpeg::encoder::video::Encoder,
                 output: &mut ffmpeg::format::context::Output| {
        loop {
            let mut packet = ffmpeg::Packet::empty();
            match encoder.receive_packet(&mut packet) {
                Ok(()) => {
                    packet.set_stream(0);
                    packet.set_duration(1);
                    packet.rescale_ts((rate.1, rate.0), time_base);
                    packet.write_interleaved(output).unwrap();
                }
                Err(ffmpeg::Error::Eof) => break,
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
                Err(error) => panic!("encode: {error}"),
            }
        }
    };
    for i in 0..FRAMES {
        let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, width, height);
        frame.data_mut(0).fill(32 + i as u8 * 4);
        frame.data_mut(1).fill(96);
        frame.data_mut(2).fill(160);
        frame.set_pts(Some(timestamp(i as i64)));
        encoder.send_frame(&frame).unwrap();
        drain(&mut encoder, &mut output);
    }
    encoder.send_eof().unwrap();
    drain(&mut encoder, &mut output);
    output.write_trailer().unwrap();
}

fn assert_pixels(y: &[u8], u: &[u8], v: &[u8], index: usize) {
    for (plane, expected) in [(y, 32 + (index % FRAMES) as u8 * 4), (u, 96), (v, 160)] {
        assert!(
            plane.iter().all(|value| value.abs_diff(expected) <= 2),
            "frame {index}: expected plane value {expected}"
        );
    }
}

fn drain_cpu(decoder: &mut VideoDecoder, count: usize) {
    for index in 0..count {
        let frame = decoder.next_frame().unwrap().expect("missing frame");
        assert_eq!((frame.width, frame.height), (WIDTH, HEIGHT));
        assert_eq!(frame.timestamp_us, index as i64 * 1_000_000 / 30);
        assert_pixels(&frame.y, &frame.u, &frame.v, index);
    }
    for _ in 0..3 {
        assert!(decoder.next_frame().unwrap().is_none());
    }
}

#[test]
fn reordered_frames_drain_and_seek_without_loss() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reordered.mp4");
    fixture(&path);
    for input in [
        InputPath::Single(path.clone()),
        InputPath::Chained(vec![path.clone(), path.clone()]),
    ] {
        let count = if matches!(input, InputPath::Chained(_)) {
            FRAMES * 2
        } else {
            FRAMES
        };
        let mut decoder = VideoDecoder::open_input_software(&input).unwrap();
        drain_cpu(&mut decoder, count);
        decoder.seek_to_secs(0.0).unwrap();
        drain_cpu(&mut decoder, count);
    }
}

#[test]
#[cfg(feature = "gpu")]
fn wrong_backend_is_error_without_consuming_a_frame() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reordered.mp4");
    fixture(&path);
    let mut decoder = VideoDecoder::open_software(&path).unwrap();
    assert!(matches!(
        decoder.next_hw_frame(),
        Err(DecodeError::BackendMismatch { .. })
    ));
    drain_cpu(&mut decoder, FRAMES);
}

#[test]
fn missing_segment_fails_color_preflight() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reordered.mp4");
    fixture(&path);
    let input = InputPath::Chained(vec![path, dir.path().join("missing.mp4")]);
    let error = VideoDecoder::open_input_software(&input)
        .err()
        .expect("missing segment must fail preflight");
    assert!(matches!(error, DecodeError::Ffmpeg(_)));
    assert!(error.to_string().contains("missing.mp4"), "{error}");
    let error = FileSource::open_host(std::slice::from_ref(&input), 0, true)
        .err()
        .expect("missing segment must fail source initialization");
    assert!(error.to_string().contains("missing.mp4"), "{error}");

    let lens =
        reco_core::calibration::Lens::fisheye(WIDTH, HEIGHT, 64.0, 64.0, 64.0, 48.0, [0.0; 4]);
    let calibration = reco_core::calibration::Calibration::new(
        vec![lens.clone(), lens],
        reco_core::projection::LShape {
            intersect: 0.5,
            x_ty: 0.0,
            x_rz: 0.0,
            z_rx: 0.0,
            x_rx: 0.0,
            z_rz: 0.0,
            blend_width: 0.05,
            seam_offset: 0.0,
        },
        reco_core::calibration::Framing {
            axis_offset: 0.25,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    let output = dir.path().join("out.mp4");
    let result = reco_io::StitchJob::with_calibration([input.clone(), input], calibration, &output)
        .cpu()
        .resolution(64, 64)
        .audio(reco_io::output::AudioMode::Disabled)
        .encoder_name("libx264")
        .run(&std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            false,
        )));
    assert!(
        matches!(result, Err(reco_io::stitch_job::StitchError::Source(_))),
        "{result:?}"
    );
    assert!(!output.exists());
}

#[test]
fn segment_lost_after_open_is_a_read_error() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.mp4");
    let second = dir.path().join("second.mp4");
    fixture(&first);
    std::fs::copy(&first, &second).unwrap();
    let input = InputPath::Chained(vec![first, second.clone()]);
    let mut decoder = VideoDecoder::open_input_software(&input).unwrap();
    std::fs::remove_file(second).unwrap();
    assert!(decoder.next_frame().unwrap().is_some());
    loop {
        match decoder.next_frame() {
            Ok(Some(_)) => {}
            Ok(None) => panic!("missing segment reported as EOF"),
            Err(DecodeError::Ffmpeg(_)) => break,
            Err(error) => panic!("unexpected error: {error}"),
        }
    }
    assert!(decoder.seek_to_secs(1000.0 / 30.0).is_err());
}

#[test]
fn file_source_delivers_every_frame_and_persists_eof() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reordered.mp4");
    fixture(&path);
    let input = InputPath::Single(path);
    for inputs in [vec![input.clone()], vec![input.clone(); 2], vec![input; 3]] {
        let mut source = FileSource::open_host(&inputs, 0, true).unwrap();
        assert_eq!(source.decode_backend(), DecodeBackend::Software);
        for index in 0..FRAMES {
            let FrameSet::Yuv420p(cameras) = source.next_frame().unwrap().unwrap().images else {
                panic!("expected CPU frames");
            };
            assert_eq!(cameras.len(), inputs.len());
            for frame in cameras {
                assert_pixels(&frame.y, &frame.u, &frame.v, index);
            }
        }
        assert!(source.next_frame().unwrap().is_none());
        assert!(source.is_exhausted());
        assert!(source.next_frame().unwrap().is_none());
        assert!(source.try_next_frame().unwrap().is_none());
        source.seek(0).unwrap();
        assert!(source.next_frame().unwrap().is_some());
        source.seek(FRAMES as u64 + 1).unwrap();
        assert!(source.next_frame().unwrap().is_none());
        assert!(source.is_exhausted());
    }
}

#[test]
fn repeated_seek_replacements_deliver_only_the_requested_generation() {
    assert_seek_replacements(true);
}

#[test]
fn seek_frame_respects_container_timestamp_precision() {
    let dir = tempfile::tempdir().unwrap();
    for (extension, codec) in [("mkv", "ffv1"), ("mp4", "libx264")] {
        for rate in [(30, 1), (30000, 1001)] {
            let path = dir.path().join(format!("seek-{}.{}", rate.1, extension));
            fixture_rate(&path, codec, WIDTH, HEIGHT, rate);
            let input = InputPath::Single(path);
            for offset in [-3_i64, 0, 3] {
                let mut source =
                    FileSource::open_host(&[input.clone(), input.clone()], offset, true).unwrap();
                // Cross the backward-seek worker replacement and forward-discard paths.
                for target in [24, 1, 2, 4, 31, 7, 0, 13, 11] {
                    source.seek(target).unwrap();
                    let FrameSet::Yuv420p(images) = source.next_frame().unwrap().unwrap().images
                    else {
                        panic!("expected host frames");
                    };
                    for (camera, image) in images.iter().enumerate() {
                        let skipped = if (camera == 0 && offset < 0) || (camera == 1 && offset > 0)
                        {
                            offset.unsigned_abs()
                        } else {
                            0
                        };
                        assert_pixels(&image.y, &image.u, &image.v, (target + skipped) as usize);
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC"]
fn cuda_file_source_seek_replacements_deliver_requested_pixels() {
    assert_seek_replacements(false);
}

fn assert_seek_replacements(software_decode: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seek.mp4");
    fixture(&path);
    let input = InputPath::Single(path);
    for (count, offset) in [(1, 0_i64), (2, 0), (2, -3), (2, 3), (3, 0)] {
        let mut source =
            FileSource::open_host(&vec![input.clone(); count], offset, software_decode).unwrap();
        assert_eq!(
            source.decode_backend(),
            if software_decode {
                DecodeBackend::Software
            } else {
                DecodeBackend::Cuda
            }
        );
        for cycle in 0..6 {
            source.seek(43).unwrap();
            assert!(source.next_frame().unwrap().is_some());
            // All targets lie inside the input and its GOP. Queue backward
            // replacements while workers may be decoding/discarding frames.
            for frame in [42, 36, 30, 24, 18] {
                source.seek(frame).unwrap();
            }
            let target = cycle % 3 * 6;
            source.seek(target as u64).unwrap();
            let FrameSet::Yuv420p(cameras) = source.next_frame().unwrap().unwrap().images else {
                panic!("expected CPU frames");
            };
            assert_eq!(cameras.len(), count);
            for (camera, frame) in cameras.into_iter().enumerate() {
                let skipped =
                    if count == 2 && ((offset > 0 && camera == 1) || (offset < 0 && camera == 0)) {
                        offset.unsigned_abs() as usize
                    } else {
                        0
                    };
                assert_pixels(&frame.y, &frame.u, &frame.v, target + skipped);
            }
        }
    }
}

/// Opt-in hardware gate: fails rather than silently skipping when CUDA is absent.
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC"]
#[cfg(feature = "gpu")]
fn cuda_drains_reordered_frames_and_seeks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reordered.mp4");
    fixture(&path);
    for input in [
        InputPath::Single(path.clone()),
        InputPath::Chained(vec![path.clone(), path.clone()]),
    ] {
        let count = if matches!(input, InputPath::Chained(_)) {
            FRAMES * 2
        } else {
            FRAMES
        };
        let mut decoder = VideoDecoder::open_input(&input).unwrap();
        assert_eq!(decoder.backend(), DecodeBackend::Cuda);
        for _ in 0..2 {
            for index in 0..count {
                let frame = decoder.next_hw_frame().unwrap().expect("missing GPU frame");
                assert_eq!((frame.width(), frame.height()), (WIDTH, HEIGHT));
                assert_eq!(frame.timestamp_us(), index as i64 * 1_000_000 / 30);
            }
            for _ in 0..3 {
                assert!(decoder.next_hw_frame().unwrap().is_none());
            }
            assert!(
                decoder.next_frame().unwrap().is_none(),
                "stranded frames after GPU EOF"
            );
            decoder.seek_to_secs(0.0).unwrap();
        }
        // Validate this hardware decoder's decoded pixel identities as well.
        drain_cpu(&mut decoder, count);
    }
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan external-memory interop"]
fn incompatible_detector_releases_native_decode_workers() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
    use reco_core::projection::Cylinder;
    use reco_core::render::{renderer::InputFormat, viewport::ViewportSize};
    use reco_core::session::StitchSession;
    use std::sync::atomic::AtomicBool;

    struct RejectInput(bool);
    impl Detector for RejectInput {
        fn name(&self) -> &'static str {
            "incompatible"
        }
        fn prefers_cuda_nv12(&self) -> bool {
            self.0
        }
        fn detect(
            &mut self,
            _: usize,
            frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            assert_eq!(
                frame.variant_name(),
                if self.0 { "CudaNv12" } else { "WgpuNv12" }
            );
            Err(DetectorError::UnsupportedFrameKind)
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reordered.mp4");
    fixture(&path);
    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    let input = InputPath::Single(path);
    for depth in [0, 3] {
        for cuda in [false, true] {
            let mut source =
                reco_io::FileSource::open(std::slice::from_ref(&input), &gpu, 0).unwrap();
            assert!(source.is_gpu_resident());
            let calibration = Calibration::new(
                vec![Lens::flat(WIDTH, HEIGHT)],
                Cylinder {
                    radius: 1.0,
                    arc_deg: 180.0,
                    surface_height: Some(1.5),
                },
                Framing {
                    axis_offset: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                },
            );
            let mut session = StitchSession::builder()
                .gpu(gpu.clone())
                .calibration(calibration)
                .source_sizes(vec![(WIDTH, HEIGHT)])
                .input_format(InputFormat::Nv12)
                .viewport_size(ViewportSize {
                    width: 64,
                    height: 36,
                })
                .detector(Box::new(RejectInput(cuda)))
                .build()
                .unwrap();
            session.core_mut().set_constrained_look(false);
            session.set_lookahead(depth, usize::MAX);
            let error = session
                .run(&mut source, u64::MAX, &AtomicBool::new(false), None)
                .unwrap_err();
            assert!(
                error.to_string().contains("detector 'incompatible'"),
                "{error}"
            );
            assert_eq!(session.telemetry_snapshot().frames_processed, 0);
            // The session remains alive while the producer joins its decode worker.
            drop(source);
            session.finish().unwrap();
        }
    }
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan external-memory interop"]
fn cuda_file_source_seeks_like_host_decode_and_reuses_leases() {
    use reco_core::interop::cuda::{cuda_ensure_context, cuda_memcpy_dtoh};
    use reco_core::source::SourceFrame;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fractional.mp4");
    fixture_rate(&path, "libx264", WIDTH, HEIGHT, (30000, 1001));
    let input = InputPath::Single(path.clone());
    let chain = InputPath::Chained(vec![path.clone(), path]);
    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    let native_samples = |frame: &SourceFrame| {
        let FrameSet::Native(reco_core::source::NativeFrameSet::Cuda(cameras)) = &frame.images
        else {
            panic!("expected CUDA leases");
        };
        cuda_ensure_context().unwrap();
        cameras
            .iter()
            .map(|lease| {
                let address = lease.cuda_frame().y_ptr;
                let mut sample = 0u8;
                // SAFETY: The live lease owns the completed CUDA staging write.
                unsafe { cuda_memcpy_dtoh((&mut sample as *mut u8).cast(), address, 1) }.unwrap();
                (address, sample)
            })
            .collect::<Vec<_>>()
    };

    for inputs in [
        vec![input.clone()],
        vec![chain.clone(), input.clone()],
        vec![input.clone(), chain.clone()],
        vec![chain.clone(), chain.clone()],
    ] {
        for offset in [-3, 3] {
            let mut host = FileSource::open_host(&inputs, offset, true).unwrap();
            let expected: Vec<Vec<u8>> = std::iter::from_fn(|| host.next_frame().unwrap())
                .map(|frame| {
                    let FrameSet::Yuv420p(cameras) = frame.images else {
                        panic!("expected host frames");
                    };
                    cameras.iter().map(|frame| frame.y[0]).collect()
                })
                .collect();
            let mut source = FileSource::open(&inputs, &gpu, offset).unwrap();
            assert!(source.is_gpu_resident(), "{}", source.decode_mode());
            for target in [22, 3, 18, 46, 49, 1, expected.len(), 6] {
                source.seek(target as u64).unwrap();
                match (source.next_frame().unwrap(), expected.get(target)) {
                    (Some(frame), Some(host)) => {
                        for ((_, native), &host) in native_samples(&frame).iter().zip(host) {
                            assert!(
                                native.abs_diff(host) <= 2,
                                "frame {target}: {native} vs {host}"
                            );
                        }
                    }
                    (None, None) => assert!(source.is_exhausted()),
                    _ => panic!("host and CUDA EOF disagree at {target}"),
                }
            }
        }
    }

    // Exhaust both slots, then seek with one still held by the simulated GPU read.
    let mut source = FileSource::open(&[input.clone(), input], &gpu, 0).unwrap();
    assert!(source.is_gpu_resident());
    let held = source.next_frame().unwrap().unwrap();
    let released = source.next_frame().unwrap().unwrap();
    let old_slots = native_samples(&held);
    let released_slots = native_samples(&released);
    source.seek(14).unwrap();
    drop(released);
    let (done, complete) = channel();
    let join = std::thread::spawn(move || {
        let new = source.next_frame().unwrap().unwrap();
        drop(source); // Both generations still own leases.
        done.send(new).unwrap();
    });
    let new = complete.recv_timeout(Duration::from_secs(10)).unwrap();
    join.join().unwrap();
    for ((address, sample), (released_address, _)) in
        native_samples(&new).iter().zip(released_slots)
    {
        assert_eq!(*address, released_address);
        assert!(sample.abs_diff(32 + 14 * 4) <= 2);
    }
    assert_eq!(native_samples(&held), old_slots);
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan external-memory interop"]
fn cuda_file_source_falls_back_at_open_and_preserves_decode_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reordered.mp4");
    fixture(&path);
    let software_path = dir.path().join("software.mkv");
    fixture_encoding(&software_path, "ffv1");
    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    let input = InputPath::Single(path.clone());
    let software_input = InputPath::Single(software_path);
    for inputs in [
        [input.clone(), software_input.clone()],
        [software_input, input],
    ] {
        let mut source = FileSource::open(&inputs, &gpu, 0).unwrap();
        assert!(!source.is_gpu_resident());
        assert!(matches!(
            source.next_frame().unwrap().unwrap().images,
            FrameSet::Yuv420p(_)
        ));
    }

    // NVDEC requires at least 144x144 for HEVC. FFmpeg can attach CUDA
    // during open and then select software when it sees the first picture.
    let small_hevc = dir.path().join("small-hevc.mp4");
    fixture_size(&small_hevc, "libx265", WIDTH, HEIGHT);
    assert_eq!(
        VideoDecoder::open(&small_hevc).unwrap().backend(),
        DecodeBackend::Cuda
    );
    let mut source = FileSource::open(&[InputPath::Single(small_hevc)], &gpu, 0).unwrap();
    assert!(!source.is_gpu_resident());
    assert!(matches!(
        source.next_frame().unwrap().unwrap().images,
        FrameSet::Yuv420p(_)
    ));

    let smaller = dir.path().join("smaller.mp4");
    fixture_size(&smaller, "libx264", 64, 64);
    let resized = InputPath::Chained(vec![path, smaller]);
    let mut source = FileSource::open(&[resized.clone(), resized], &gpu, 0).unwrap();
    assert!(source.is_gpu_resident());
    source.seek((FRAMES * 2) as u64).unwrap();
    let error = source
        .next_frame()
        .err()
        .expect("dimension change must fail");
    assert!(!source.is_exhausted());
    assert_eq!(
        source.try_next_frame().err().unwrap().to_string(),
        error.to_string()
    );
    source.seek(0).unwrap();
    assert!(source.next_frame().unwrap().is_some());
}

#[test]
fn dimensions_cannot_change_under_a_fixed_frame_layout() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.mp4");
    let second = dir.path().join("smaller.mp4");
    fixture(&first);
    fixture_size(&second, "libx264", 64, 64);
    let input = InputPath::Chained(vec![first, second]);
    let mut decoder = VideoDecoder::open_input_software(&input).unwrap();
    let mut count = 0;
    loop {
        match decoder.next_frame() {
            Ok(Some(_)) => count += 1,
            Ok(None) => panic!("changed dimensions must be rejected"),
            Err(error) => {
                assert!(
                    error.to_string().contains("decoded dimensions changed"),
                    "{error}"
                );
                break;
            }
        }
    }
    assert_eq!(count, FRAMES);
}

#[test]
fn explicit_color_range_cannot_change_under_a_fixed_source_description() {
    check_segment_color_ranges(false);
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC"]
fn cuda_explicit_color_range_cannot_change_under_a_fixed_source_description() {
    check_segment_color_ranges(true);
}

fn check_segment_color_ranges(hardware: bool) {
    let dir = tempfile::tempdir().unwrap();
    let paths = [dir.path().join("limited.mp4"), dir.path().join("full.mp4")];
    for (path, range) in paths
        .iter()
        .zip([ffmpeg::color::Range::MPEG, ffmpeg::color::Range::JPEG])
    {
        fixture_color(path, "libx264", WIDTH, HEIGHT, (30, 1), range);
    }
    for order in [[0, 1], [1, 0], [0, 0], [1, 1]] {
        let input = InputPath::Chained(order.map(|index| paths[index].clone()).to_vec());
        let result = if hardware {
            VideoDecoder::open_input(&input)
        } else {
            VideoDecoder::open_input_software(&input)
        };
        if order[0] != order[1] {
            let error = result
                .err()
                .expect("incompatible segment ranges must fail preflight");
            assert!(
                error.to_string().contains("segment color ranges differ"),
                "{error}"
            );
            continue;
        }
        let mut decoder = result.unwrap();
        if hardware {
            assert_eq!(decoder.backend(), DecodeBackend::Cuda);
        }
        assert_eq!(decoder.is_full_range(), order[0] == 1);
        let mut count = 0;
        loop {
            #[cfg(feature = "gpu")]
            let received = if hardware {
                decoder.next_hw_frame().map(|frame| frame.is_some())
            } else {
                decoder.next_frame().map(|frame| frame.is_some())
            };
            #[cfg(not(feature = "gpu"))]
            let received = decoder.next_frame().map(|frame| frame.is_some());
            if !received.unwrap() {
                break;
            }
            count += 1;
        }
        assert_eq!(count, FRAMES * 2);
    }
}

#[test]
fn aligned_seek_crosses_concat_boundaries_and_recovers_from_eof() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fractional.mp4");
    fixture_rate(&path, "libx264", WIDTH, HEIGHT, (30000, 1001));
    let inputs = [
        InputPath::Chained(vec![path.clone(); 9]),
        InputPath::Chained(vec![path; 8]),
    ];
    let read = |source: &mut reco_io::FileSource| {
        source.next_frame().unwrap().map(|frame| {
            let FrameSet::Yuv420p(cameras) = frame.images else {
                panic!("expected host frames");
            };
            cameras.iter().map(|f| f.y[0]).collect::<Vec<_>>()
        })
    };
    for offset in [-5, 5] {
        let mut sequential = reco_io::FileSource::open_host(&inputs, offset, true).unwrap();
        let expected: Vec<_> = std::iter::from_fn(|| read(&mut sequential)).collect();
        let mut seekable = reco_io::FileSource::open_host(&inputs, offset, true).unwrap();
        for target in [0, 46, 49, 3, 359, 48, expected.len(), 47, 61] {
            seekable.seek(target as u64).unwrap();
            assert_eq!(read(&mut seekable), expected.get(target).cloned());
            assert_eq!(seekable.is_exhausted(), target >= expected.len());
        }
    }
}

#[test]
fn file_source_seek_clears_a_sticky_decoder_open_failure() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixture.mp4");
    let saved = dir.path().join("saved.mp4");
    fixture(&path);
    let mut source =
        reco_io::FileSource::open_host(&[InputPath::Single(path.clone())], 0, true).unwrap();
    std::fs::rename(&path, &saved).unwrap();
    let error = source.next_frame().err().unwrap().to_string();
    assert!(!source.is_exhausted());
    assert_eq!(source.try_next_frame().err().unwrap().to_string(), error);
    std::fs::rename(saved, path).unwrap();
    source.seek(1).unwrap();
    let FrameSet::Yuv420p(cameras) = source.next_frame().unwrap().unwrap().images else {
        panic!("expected host frames");
    };
    assert_pixels(&cameras[0].y, &cameras[0].u, &cameras[0].v, 1);
}

#[test]
fn seeking_matches_ordinals_across_keyframes_and_timestamp_discontinuities() {
    let dir = tempfile::tempdir().unwrap();
    for (name, origin, gap) in [("cfr", 0, 0), ("vfr", 0, 19), ("nonzero-origin", 12, 0)] {
        let path = dir.path().join(format!("{name}.mp4"));
        fixture_with_timestamps(
            &path,
            "libx264",
            (WIDTH, HEIGHT),
            (30000, 1001),
            ffmpeg::color::Range::Unspecified,
            12,
            |i| origin + i + if i >= 10 { gap } else { 0 },
        );
        let input = InputPath::Single(path);
        let mut source = FileSource::open_host(&[input], 0, true).unwrap();
        for target in [34, 11, 2, 20, 10, 31, 0] {
            source.seek(target).unwrap();
            let FrameSet::Yuv420p(cameras) = source.next_frame().unwrap().unwrap().images else {
                panic!("expected host frames");
            };
            assert_pixels(&cameras[0].y, &cameras[0].u, &cameras[0].v, target as usize);
        }
    }
}

fn fixture_segment(
    path: &std::path::Path,
    codec_name: &str,
    (width, height): (u32, u32),
    frames: usize,
    max_b_frames: usize,
    extra_opts: &[(&str, &str)],
    luma: impl Fn(usize) -> u8,
) {
    ffmpeg::init().unwrap();
    let codec = ffmpeg::encoder::find_by_name(codec_name).expect("test encoder");
    let mut output = ffmpeg::format::output(path).unwrap();
    let mut stream = output.add_stream(codec).unwrap();
    let mut encoder = ffmpeg::codec::context::Context::new_with_codec(codec)
        .encoder()
        .video()
        .unwrap();
    let rate = (30, 1);
    encoder.set_width(width);
    encoder.set_height(height);
    encoder.set_format(ffmpeg::format::Pixel::YUV420P);
    encoder.set_time_base((rate.1, rate.0));
    encoder.set_frame_rate(Some(rate));
    encoder.set_gop(12);
    encoder.set_max_b_frames(max_b_frames);
    encoder.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
    stream.set_parameters(&encoder);
    let mut options = ffmpeg::Dictionary::new();
    for &(key, value) in extra_opts {
        options.set(key, value);
    }
    let mut encoder = encoder.open_with(options).unwrap();
    stream.set_parameters(&encoder);
    output.write_header().unwrap();
    let time_base = output.stream(0).unwrap().time_base();

    let drain = |encoder: &mut ffmpeg::encoder::video::Encoder,
                 output: &mut ffmpeg::format::context::Output| {
        loop {
            let mut packet = ffmpeg::Packet::empty();
            match encoder.receive_packet(&mut packet) {
                Ok(()) => {
                    packet.set_stream(0);
                    packet.set_duration(1);
                    packet.rescale_ts((rate.1, rate.0), time_base);
                    packet.write_interleaved(output).unwrap();
                }
                Err(ffmpeg::Error::Eof) => break,
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
                Err(error) => panic!("encode: {error}"),
            }
        }
    };
    for i in 0..frames {
        let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, width, height);
        frame.data_mut(0).fill(luma(i));
        frame.data_mut(1).fill(96);
        frame.data_mut(2).fill(160);
        frame.set_pts(Some(i as i64));
        encoder.send_frame(&frame).unwrap();
        drain(&mut encoder, &mut output);
    }
    encoder.send_eof().unwrap();
    drain(&mut encoder, &mut output);
    output.write_trailer().unwrap();
}

#[test]
fn chained_segments_survive_parameter_changes_apostrophes_and_direct_seeks() {
    let dir = tempfile::tempdir().unwrap();
    let seg0 = dir.path().join("part0.mp4");
    // Apostrophe in filename broke FFmpeg's ffconcat manifest parser.
    let seg1 = dir.path().join("match's_part1.mp4");
    let seg2 = dir.path().join("part2_hevc.mp4");
    let (w, h) = (256, 192);
    let (n0, n1, n2) = (30usize, 24usize, 18usize);
    let total = n0 + n1 + n2;

    fixture_segment(
        &seg0,
        "libx264",
        (w, h),
        n0,
        0,
        &[("crf", "10"), ("x264-params", "ref=1:bframes=0:scenecut=0")],
        |i| 24 + i as u8 * 2,
    );
    fixture_segment(
        &seg1,
        "libx264",
        (w, h),
        n1,
        3,
        &[
            ("crf", "10"),
            ("x264-params", "ref=12:bframes=3:b-adapt=0:scenecut=0"),
        ],
        |i| 96 + i as u8 * 2,
    );
    fixture_segment(
        &seg2,
        "libx265",
        (w, h),
        n2,
        0,
        &[("crf", "14"), ("x265-params", "log-level=error")],
        |i| 160 + i as u8 * 2,
    );

    let expected_luma = |index: usize| -> u8 {
        if index < n0 {
            24 + index as u8 * 2
        } else if index < n0 + n1 {
            96 + (index - n0) as u8 * 2
        } else {
            160 + (index - n0 - n1) as u8 * 2
        }
    };

    let chain = InputPath::Chained(vec![seg0.clone(), seg1.clone(), seg2.clone()]);
    let mut decoder = VideoDecoder::open_input_software(&chain).unwrap();
    let duration = decoder.duration_secs().expect("known chain duration");
    assert!((duration - total as f64 / 30.0).abs() < 0.002, "{duration}");

    // Sequential drain across all 3 heterogeneous segments.
    let mut last_ts = None;
    for index in 0..total {
        let frame = decoder
            .next_frame()
            .unwrap()
            .expect("missing chained frame");
        assert_eq!((frame.width, frame.height), (w, h));
        assert_eq!(frame.timestamp_us, index as i64 * 1_000_000 / 30);
        if let Some(prev) = last_ts {
            assert!(frame.timestamp_us > prev);
        }
        last_ts = Some(frame.timestamp_us);
        assert!(
            frame.y[0].abs_diff(expected_luma(index)) <= 2,
            "frame {index}: got {}, expected {}",
            frame.y[0],
            expected_luma(index)
        );
    }
    assert!(decoder.next_frame().unwrap().is_none());

    // Direct seek into segment 2, then back to segment 1, then segment 0.
    for (start_index, expected_tail) in [(n0 + n1, n2), (n0, n1 + n2), (0, total)] {
        decoder.seek_to_secs(start_index as f64 / 30.0).unwrap();
        let mut count = 0usize;
        while let Some(frame) = decoder.next_frame().unwrap() {
            let global = start_index + count;
            assert_eq!(frame.timestamp_us, global as i64 * 1_000_000 / 30);
            assert!(
                frame.y[0].abs_diff(expected_luma(global)) <= 2,
                "seek start={start_index} frame {global}: got {}, expected {}",
                frame.y[0],
                expected_luma(global)
            );
            count += 1;
        }
        assert_eq!(count, expected_tail);
    }

    // FileSource verified cross-segment seek (jumping directly into segment 2).
    let mut source = FileSource::open_host(&[chain.clone(), chain], 3, true).unwrap();
    let aligned_total = total - 3;
    let mut drained = 0usize;
    while let Some(frame) = source.next_frame().unwrap() {
        let FrameSet::Yuv420p(cameras) = frame.images else {
            panic!("expected host frames");
        };
        assert!(cameras[0].y[0].abs_diff(expected_luma(drained)) <= 2);
        assert!(cameras[1].y[0].abs_diff(expected_luma(drained + 3)) <= 2);
        drained += 1;
    }
    assert_eq!(drained, aligned_total);

    for target in [n0 + n1 + 5, n0 + 7, 2, n0 + n1, n0, aligned_total - 1] {
        source.seek(target as u64).unwrap();
        let FrameSet::Yuv420p(cameras) = source.next_frame().unwrap().unwrap().images else {
            panic!("expected host frames");
        };
        assert!(
            cameras[0].y[0].abs_diff(expected_luma(target)) <= 2,
            "target {target} cam0: got {}, expected {}",
            cameras[0].y[0],
            expected_luma(target)
        );
        assert!(
            cameras[1].y[0].abs_diff(expected_luma(target + 3)) <= 2,
            "target {target} cam1: got {}, expected {}",
            cameras[1].y[0],
            expected_luma(target + 3)
        );
    }
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan external-memory interop"]
fn cuda_chained_zero_copy_survives_dpb_growth_parameter_changes_and_seeks() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::interop::cuda::{cuda_ensure_context, cuda_memcpy_dtoh};
    use reco_core::projection::LShape;
    use std::sync::{Arc, atomic::AtomicBool};

    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    assert!(
        gpu.supports_zero_copy(),
        "NVIDIA zero-copy renderer required: {}",
        gpu.gpu_name()
    );

    let dir = tempfile::tempdir().unwrap();
    let seg0 = dir.path().join("dpb_small.mp4");
    let seg1 = dir.path().join("match's_dpb_large.mp4");
    let seg2 = dir.path().join("hevc_tail.mp4");
    let (w, h) = (256, 192);
    let (n0, n1, n2) = (30usize, 30usize, 24usize);
    let total = n0 + n1 + n2;

    // Issue #379 reproduction: DPB / ref count growth (refs=1 -> refs=12, bf=0 -> bf=3)
    // followed by a codec transition (H.264 -> HEVC) and an apostrophe in the path.
    fixture_segment(
        &seg0,
        "libx264",
        (w, h),
        n0,
        0,
        &[("crf", "10"), ("x264-params", "ref=1:bframes=0:scenecut=0")],
        |i| 24 + i as u8 * 2,
    );
    fixture_segment(
        &seg1,
        "libx264",
        (w, h),
        n1,
        3,
        &[
            ("crf", "10"),
            ("x264-params", "ref=12:bframes=3:b-adapt=0:scenecut=0"),
        ],
        |i| 96 + i as u8 * 2,
    );
    fixture_segment(
        &seg2,
        "libx265",
        (w, h),
        n2,
        0,
        &[("crf", "14"), ("x265-params", "log-level=error")],
        |i| 164 + i as u8 * 2,
    );

    let expected_luma = |index: usize| -> u8 {
        if index < n0 {
            24 + index as u8 * 2
        } else if index < n0 + n1 {
            96 + (index - n0) as u8 * 2
        } else {
            164 + (index - n0 - n1) as u8 * 2
        }
    };

    let sample_cuda_y = |y_ptr: u64| -> u8 {
        cuda_ensure_context().unwrap();
        let mut byte = 0u8;
        // SAFETY: `y_ptr` points to the live decoded CUDA Y plane.
        unsafe { cuda_memcpy_dtoh((&mut byte as *mut u8).cast(), y_ptr, 1) }.unwrap();
        byte
    };

    let chain = InputPath::Chained(vec![seg0, seg1, seg2]);

    // 1. Direct VideoDecoder CUDA zero-copy path across all 3 segments + direct seeks.
    let mut decoder = VideoDecoder::open_input(&chain).unwrap();
    assert_eq!(decoder.backend(), DecodeBackend::Cuda);
    for index in 0..total {
        let frame = decoder
            .next_hw_frame()
            .unwrap()
            .expect("missing CUDA chained frame")
            .into_cuda()
            .expect("expected CUDA frame");
        assert_eq!((frame.width, frame.height), (w, h));
        assert_eq!(frame.timestamp_us, index as i64 * 1_000_000 / 30);
        let y = sample_cuda_y(frame.y_ptr);
        assert!(
            y.abs_diff(expected_luma(index)) <= 2,
            "CUDA frame {index}: got {y}, expected {}",
            expected_luma(index)
        );
    }
    assert!(decoder.next_hw_frame().unwrap().is_none());

    for start_index in [n0 + n1, n0, 0] {
        decoder.seek_to_secs(start_index as f64 / 30.0).unwrap();
        let frame = decoder
            .next_hw_frame()
            .unwrap()
            .expect("missing CUDA frame after seek")
            .into_cuda()
            .expect("expected CUDA frame after seek");
        assert_eq!(frame.timestamp_us, start_index as i64 * 1_000_000 / 30);
        let y = sample_cuda_y(frame.y_ptr);
        assert!(
            y.abs_diff(expected_luma(start_index)) <= 2,
            "CUDA seek {start_index}: got {y}, expected {}",
            expected_luma(start_index)
        );
    }
    drop(decoder);

    // 2. Stereo FileSource CUDA/Vulkan zero-copy path + verified cross-segment seeks.
    let mut source = FileSource::open(&[chain.clone(), chain.clone()], &gpu, 3).unwrap();
    assert!(source.is_gpu_resident(), "{}", source.decode_mode());
    let aligned_total = total - 3;
    let mut drained = 0usize;
    while let Some(frame) = source.next_frame().unwrap() {
        let FrameSet::Native(reco_core::source::NativeFrameSet::Cuda(leases)) = frame.images else {
            panic!("expected CUDA leases");
        };
        let y0 = sample_cuda_y(leases[0].cuda_frame().y_ptr);
        let y1 = sample_cuda_y(leases[1].cuda_frame().y_ptr);
        assert!(y0.abs_diff(expected_luma(drained)) <= 2);
        assert!(y1.abs_diff(expected_luma(drained + 3)) <= 2);
        drained += 1;
    }
    assert_eq!(drained, aligned_total);

    for target in [n0 + n1 + 4, n0 + 5, 1, n0 + n1, aligned_total - 1] {
        source.seek(target as u64).unwrap();
        let FrameSet::Native(reco_core::source::NativeFrameSet::Cuda(leases)) =
            source.next_frame().unwrap().unwrap().images
        else {
            panic!("expected CUDA leases");
        };
        let y0 = sample_cuda_y(leases[0].cuda_frame().y_ptr);
        let y1 = sample_cuda_y(leases[1].cuda_frame().y_ptr);
        assert!(y0.abs_diff(expected_luma(target)) <= 2);
        assert!(y1.abs_diff(expected_luma(target + 3)) <= 2);
    }
    drop(source);

    // 3. Full StitchJob GPU zero-copy chained export produces every frame across all segments.
    let calibration = Calibration::new(
        vec![Lens::flat(w, h); 2],
        LShape {
            intersect: 0.5,
            x_ty: 0.0,
            x_rz: 0.0,
            z_rx: 0.0,
            x_rx: 0.0,
            z_rz: 0.0,
            blend_width: 0.05,
            seam_offset: 0.0,
        },
        Framing {
            axis_offset: 0.25,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    let output = dir.path().join("chained_gpu_export.mp4");
    let result = reco_io::StitchJob::with_calibration([chain.clone(), chain], calibration, &output)
        .resolution(128, 64)
        .audio(reco_io::output::AudioMode::Disabled)
        .encoder_name("libx264")
        .run(&Arc::new(AtomicBool::new(false)))
        .unwrap();
    assert_eq!(result.frames_processed, total as u64);

    let mut exported = VideoDecoder::open_software(&output).unwrap();
    let mut exported_frames = 0usize;
    while exported.next_frame().unwrap().is_some() {
        exported_frames += 1;
    }
    assert_eq!(exported_frames, total);
}
