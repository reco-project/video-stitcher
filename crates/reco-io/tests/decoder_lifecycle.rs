//! Finite-input integrity across decoder, `FileSource`, and `run_stitch_job` lifecycle boundaries.

#![cfg(feature = "ffmpeg")]

mod common;

use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use common::fixtures::{mono_calibration, stereo_calibration, write_video_fixture};
use ffmpeg_next as ffmpeg;
use reco_core::calibration::FrameSync;
use reco_core::source::{FrameSet, FrameSource};
#[cfg(feature = "gpu")]
use reco_io::ffmpeg::decoder::DecodeError;
use reco_io::ffmpeg::decoder::{DecodeBackend, VideoDecoder};
use reco_io::{FileInput, FileSource, StackedGrid};

const FRAMES: usize = 48;
const WIDTH: u32 = 128;
const HEIGHT: u32 = 96;

fn chained(paths: Vec<PathBuf>) -> FileInput {
    FileInput::from_segments(paths).unwrap()
}

fn luma_for(i: usize) -> u8 {
    32 + (i as u8) * 4
}

fn fixture_with(
    path: &Path,
    codec: &str,
    size: (u32, u32),
    rate: (i32, i32),
    range: ffmpeg::color::Range,
) {
    let opts: &[(&str, &str)] = match codec {
        "libx264" => &[("crf", "10"), ("x264-params", "b-adapt=0:scenecut=0")],
        _ => &[],
    };
    let b_frames = if codec == "libx264" { 2 } else { 0 };
    write_video_fixture(
        path,
        codec,
        size,
        rate,
        FRAMES,
        12,
        b_frames,
        range,
        opts,
        luma_for,
        |i| i as i64,
    );
}

fn fixture(path: &Path) {
    fixture_with(
        path,
        "libx264",
        (WIDTH, HEIGHT),
        (30, 1),
        ffmpeg::color::Range::Unspecified,
    );
}

fn assert_pixels(y: &[u8], u: &[u8], v: &[u8], index: usize) {
    let expected = luma_for(index);
    assert!(
        y.iter().all(|&p| p.abs_diff(expected) <= 2),
        "frame {index}: y[0]={} != {expected}",
        y[0]
    );
    assert!(u.iter().all(|&p| p.abs_diff(96) <= 2));
    assert!(v.iter().all(|&p| p.abs_diff(160) <= 2));
}

#[test]
fn recording_inspection_rotations_dimensions_rates_and_missing_files() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.mp4");
    let resized = dir.path().join("resized.mp4");
    let faster = dir.path().join("faster.mp4");
    fixture(&first);
    fixture_with(
        &resized,
        "libx264",
        (256, 192),
        (30, 1),
        ffmpeg::color::Range::Unspecified,
    );
    fixture_with(
        &faster,
        "libx264",
        (128, 96),
        (60, 1),
        ffmpeg::color::Range::Unspecified,
    );

    for (angle, expected) in [(90, 270), (180, 180), (270, 90), (360, 0), (-180, 180)] {
        let later = dir.path().join(format!("rot-{angle}.mp4"));
        let out = std::process::Command::new("ffmpeg")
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
            .expect("ffmpeg remuxer");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            VideoDecoder::open_software(&later).unwrap().rotation(),
            expected
        );

        let rep = reco_io::inspect_recordings(&[chained(vec![first.clone(), later.clone()])]);
        assert_eq!(rep[0].different, [false, expected != 0]);
        assert_eq!(rep[0].warnings.is_empty(), expected == 0);
        if expected != 0 {
            let rev = reco_io::inspect_recordings(&[chained(vec![later.clone(), first.clone()])]);
            assert_eq!(rev[0].different, [false, true]);
            assert!(rev[0].warnings[0].contains("first.mp4"));
        }
        // Independent cameras may have distinct rotations without warning.
        let cams = reco_io::inspect_recordings(&[
            FileInput::single(first.clone()),
            FileInput::single(later),
        ]);
        assert!(
            cams.iter()
                .all(|r| r.warnings.is_empty() && r.different == [false])
        );
    }

    for later in [&resized, &faster] {
        let rep = reco_io::inspect_recordings(&[chained(vec![first.clone(), later.clone()])]);
        assert_eq!(
            (rep[0].warnings.len(), &rep[0].different),
            (1, &vec![false, true])
        );
        assert_eq!(
            (rep[0].first_size, rep[0].first_rate),
            (Some((128, 96)), Some((30, 1)))
        );
    }
    let matching = reco_io::inspect_recordings(&[chained(vec![first.clone(), first.clone()])]);
    assert!(matching[0].warnings.is_empty() && matching[0].different == [false, false]);

    let diff_res = reco_io::inspect_recordings(&[
        FileInput::single(first.clone()),
        FileInput::single(resized),
    ]);
    assert!(
        diff_res
            .iter()
            .all(|r| r.warnings[0].contains("resolutions differ"))
    );
    let diff_fps =
        reco_io::inspect_recordings(&[FileInput::single(first.clone()), FileInput::single(faster)]);
    assert!(
        diff_fps
            .iter()
            .all(|r| r.warnings[0].contains("frame rates differ"))
    );
    let missing =
        reco_io::inspect_recordings(&[chained(vec![dir.path().join("missing.mp4"), first])]);
    assert!(missing[0].warnings[0].contains("could not be checked"));
}

#[test]
fn independent_input_dimensions_survive_decode_and_cpu_render() {
    use reco_core::{geometry::RenderPose, render::viewport::ViewportSize, stitch::CpuExecutor};

    let dir = tempfile::tempdir().unwrap();
    let sizes = [(128, 96), (256, 192), (192, 64)];
    let paths = sizes.map(|(w, h)| {
        let p = dir.path().join(format!("{w}x{h}.mp4"));
        fixture_with(
            &p,
            "libx264",
            (w, h),
            (30, 1),
            ffmpeg::color::Range::Unspecified,
        );
        p
    });
    for order in [[0, 1], [1, 0], [0, 2], [2, 0]] {
        let inputs = order.map(|i| FileInput::single(paths[i].clone()));
        let expected = order.map(|i| sizes[i]);
        let mut src = FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        assert_eq!(src.info().stream_sizes(), expected);
        let cpu = CpuExecutor::new(
            stereo_calibration(128, 96),
            ViewportSize {
                width: 64,
                height: 36,
            },
            expected.to_vec(),
            false,
        )
        .unwrap();
        for _ in 0..FRAMES {
            let FrameSet::Yuv420p(imgs) = src.next_frame().unwrap().unwrap().images else {
                panic!("host")
            };
            assert_eq!(imgs.iter().map(|i| i.size).collect::<Vec<_>>(), expected);
            let out = cpu
                .stitch_yuv(
                    &imgs.iter().map(|i| i.as_planes()).collect::<Vec<_>>(),
                    RenderPose::default(),
                )
                .unwrap();
            assert_eq!(out.len(), 64 * 36 * 4);
        }
        assert!(src.next_frame().unwrap().is_none());
    }
}

#[test]
fn file_counts_unknown_rates_and_rate_mismatch_guards() {
    let dir = tempfile::tempdir().unwrap();
    let normal = dir.path().join("normal.mp4");
    let unusable = dir.path().join("unusable.mp4");
    let faster = dir.path().join("faster.mp4");
    let frac = dir.path().join("frac.mp4");
    fixture(&normal);
    fixture_with(
        &unusable,
        "libx264",
        (WIDTH, HEIGHT),
        (2000, 1),
        ffmpeg::color::Range::Unspecified,
    );
    fixture_with(
        &faster,
        "libx264",
        (WIDTH, HEIGHT),
        (60, 1),
        ffmpeg::color::Range::Unspecified,
    );
    fixture_with(
        &frac,
        "libx264",
        (WIDTH, HEIGHT),
        (30000, 1001),
        ffmpeg::color::Range::Unspecified,
    );

    // Chained & aligned counts without limiting raw decode.
    let single = FileInput::single(normal.clone());
    let chain = chained(vec![normal.clone(), normal.clone()]);
    for (inputs, sync, expected) in [
        (
            vec![single.clone()],
            FrameSync::from_frames(7, (30, 1), 0.0).unwrap(),
            FRAMES,
        ),
        (vec![chain.clone()], FrameSync::ZERO, 2 * FRAMES),
        (
            vec![single.clone(), chain.clone()],
            FrameSync::from_frames(7, (30, 1), 0.0).unwrap(),
            FRAMES,
        ),
        (
            vec![single.clone(), chain.clone()],
            FrameSync::from_frames(-7, (30, 1), 0.0).unwrap(),
            FRAMES - 7,
        ),
        (
            vec![chain.clone(), single.clone()],
            FrameSync::from_frames(7, (30, 1), 0.0).unwrap(),
            FRAMES - 7,
        ),
        (
            vec![single.clone(), single.clone()],
            FrameSync::with_offset_us(-reco_core::calibration::MAX_SYNC_OFFSET_US).unwrap(),
            0,
        ),
    ] {
        let mut src = FileSource::open_host(&inputs, sync, true).unwrap();
        assert_eq!(src.total_frames(), Some(expected as u64));
        let mut n = 0;
        while src.next_frame().unwrap().is_some() {
            n += 1;
        }
        assert_eq!(n, expected);
    }

    // Unusable rate stays unknown (never fabricated 30 fps) across FileSource, stacked, calibration_io, run_stitch_job.
    let unknown = FileInput::single(&unusable);
    let fast = FileInput::single(&faster);
    for inputs in [
        vec![unknown.clone()],
        vec![unknown.clone(), single.clone()],
        vec![single.clone(), unknown.clone()],
        vec![fast.clone(), unknown.clone()],
        vec![chained(vec![faster.clone(), unusable.clone()])],
        vec![chained(vec![unusable.clone(), faster.clone()])],
    ] {
        let mut src = FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        assert_eq!((src.info().fps_rational, src.info().fps), (None, 0.0));
        src.seek(1).unwrap();
        assert!(src.next_frame().unwrap().is_some());

        let cal = if inputs.len() == 1 {
            mono_calibration(WIDTH, HEIGHT)
        } else {
            stereo_calibration(WIDTH, HEIGHT)
        };
        let output = dir.path().join("unknown-out.mp4");
        let err = reco_io::run_stitch_job(
            reco_io::SourceSpec::files(inputs).unwrap().into(),
            cal.into(),
            &output,
            reco_io::StitchConfig {
                cpu_stitch: true,
                ..Default::default()
            },
            reco_io::StitchHooks {
                on_session: Some(Box::new(|_, _| panic!("must fail before session"))),
                ..Default::default()
            },
            &Arc::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("frame rate is unknown") && !output.exists());
    }
    assert!(matches!(
        reco_io::ffmpeg::calibration_io::probe_video(&FileInput::single(&unusable)),
        Err(reco_io::ffmpeg::calibration_io::CalibrationIoError::UnknownFrameRate)
    ));
    let mut stacked = FileSource::open_host(&[FileInput::single(&unusable)], FrameSync::ZERO, true)
        .unwrap()
        .with_stacked_grid(StackedGrid {
            rows: 2,
            cols: 1,
            cameras: 2,
        })
        .unwrap();
    assert_eq!(stacked.info().fps_rational, None);
    assert!(stacked.next_frame().unwrap().is_some());

    // Mixed-FPS multi-camera inputs with known CFR rates open at min(fps) in either camera order.
    for inputs in [
        vec![single.clone(), fast.clone()],
        vec![fast.clone(), single.clone()],
    ] {
        let src = FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        assert_eq!(src.info().fps_rational, Some((30, 1)));
    }

    // An unknown first rate must not hide a later 60 vs 30 fps mismatch within a chain or across cameras.
    for inputs in [
        vec![unknown, fast, single.clone()],
        vec![chained(vec![
            unusable.clone(),
            faster.clone(),
            normal.clone(),
        ])],
        vec![chained(vec![unusable, faster]), single],
    ] {
        let err = FileSource::open_host(&inputs, FrameSync::ZERO, true)
            .err()
            .unwrap();
        assert!(err.to_string().contains("frame rate mismatch"));
    }
    let frac_src = FileSource::open_host(
        &[FileInput::single(frac), FileInput::single(normal)],
        FrameSync::ZERO,
        true,
    )
    .unwrap();
    assert_eq!(frac_src.info().fps_rational, Some((30000, 1001)));
}

#[test]
fn job_setup_completion_lookahead_and_failed_teardown_order() {
    use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
    use reco_core::detect::pipeline_event::{PipelineEvent, PipelineEventSink};
    use reco_core::session::{RunCompletion, SinkDelivery, SinkErrorPolicy, SinkOptions};
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use reco_core::source::{SourceError, SourceFrame, SourceInfo, StreamLayout};
    use reco_io::stitch_job::StitchError;

    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.mp4");
    fixture(&input);

    // 1. Window bounds, cancellation, and host lookahead tail parity.
    let output = dir.path().join("out.mp4");
    let base_cfg = || reco_io::StitchConfig {
        cpu_stitch: true,
        geometry: reco_io::OutputGeometry::Fixed {
            width: 64,
            height: 64,
            fixed_pose: None,
        },
        audio: Some(reco_io::output::AudioMode::Disabled),
        encoder_name: Some("libx264".into()),
        ..Default::default()
    };
    let run_pair =
        |cfg: reco_io::StitchConfig, hooks: reco_io::StitchHooks, flag: &Arc<AtomicBool>| {
            reco_io::run_stitch_job(
                reco_io::SourceSpec::files([input.clone(), input.clone()])
                    .unwrap()
                    .into(),
                stereo_calibration(WIDTH, HEIGHT).into(),
                &output,
                cfg,
                hooks,
                flag,
            )
        };
    let unconstrained = || reco_io::StitchHooks {
        on_session: Some(Box::new(|s, _| {
            s.set_constrained_look(false);
            Ok(())
        })),
        ..Default::default()
    };
    let err = run_pair(
        base_cfg(),
        reco_io::StitchHooks {
            on_session: Some(Box::new(|_, _| {
                Err(StitchError::Other("setup failure".into()))
            })),
            ..Default::default()
        },
        &Arc::default(),
    )
    .unwrap_err();
    assert_eq!(err.to_string(), "setup failure");
    assert!(!output.exists());

    let res = run_pair(
        reco_io::StitchConfig {
            window: reco_io::ProcessingWindow::new(0.051, Some(0.149)).unwrap(),
            ..base_cfg()
        },
        unconstrained(),
        &Arc::default(),
    )
    .unwrap();
    assert_eq!(res.frames_processed, 2);
    assert!(
        run_pair(
            reco_io::StitchConfig {
                window: reco_io::ProcessingWindow::from_start(20.0).unwrap(),
                ..base_cfg()
            },
            unconstrained(),
            &Arc::default(),
        )
        .unwrap_err()
        .to_string()
        .contains("no video frames remain")
    );

    for cancel in [true, false] {
        let flag = Arc::new(AtomicBool::new(false));
        let pf = flag.clone();
        let res = run_pair(
            reco_io::StitchConfig {
                max_frames: Some(6),
                ..base_cfg()
            },
            reco_io::StitchHooks {
                on_session: Some(Box::new(|s, _| {
                    s.set_constrained_look(false);
                    Ok(())
                })),
                on_progress: Some(Box::new(move |p| {
                    if cancel && p.frames_completed == 3 {
                        pf.store(true, Ordering::Relaxed);
                    }
                })),
                ..Default::default()
            },
            &flag,
        )
        .unwrap();
        let expected = if cancel { 3 } else { 6 };
        assert_eq!(res.frames_processed, expected);
        assert_eq!(
            res.completion,
            if cancel {
                RunCompletion::Cancelled
            } else {
                RunCompletion::Completed
            }
        );
        let mut dec = VideoDecoder::open_software(&output).unwrap();
        let mut n = 0;
        while dec.next_frame().unwrap().is_some() {
            n += 1;
        }
        assert_eq!(n, expected);
    }

    // Host lookahead tail preserves frame count, timing, and gamut pixels.
    let la_out = dir.path().join("la.mp4");
    let res = reco_io::run_stitch_job(
        reco_io::SourceSpec::files([input.clone()]).unwrap().into(),
        mono_calibration(WIDTH, HEIGHT).into(),
        &la_out,
        reco_io::StitchConfig {
            cpu_stitch: true,
            geometry: reco_io::OutputGeometry::Fixed {
                width: 64,
                height: 32,
                fixed_pose: None,
            },
            audio: Some(reco_io::output::AudioMode::Disabled),
            encoder_name: Some("libx264".into()),
            lookahead_secs: 0.1,
            lookahead_memory_bytes: Some(1024 * 1024),
            ..Default::default()
        },
        reco_io::StitchHooks {
            on_session: Some(Box::new(|s, src| {
                assert!(!src.is_gpu_resident());
                s.set_constrained_look(false);
                Ok(())
            })),
            ..Default::default()
        },
        &Arc::default(),
    )
    .unwrap();
    assert_eq!(
        (res.frames_processed, res.gpu_name.as_str()),
        (FRAMES as u64, "software (CPU)")
    );
    let mut dec = VideoDecoder::open_software(&la_out).unwrap();
    for i in 0..FRAMES {
        let f = dec.next_frame().unwrap().unwrap();
        assert!((f.timestamp_us - i as i64 * 1_000_000 / 30).abs() <= 1);
        if (16..32).contains(&i) {
            assert!(f.y.iter().all(|v| v.abs_diff(luma_for(i)) <= 4));
        }
    }
    assert!(dec.next_frame().unwrap().is_none());

    // 2. Failed-job teardown order: finish -> sink -> core -> source (output closed before drop).
    type Events = Arc<Mutex<Vec<&'static str>>>;
    struct Probe {
        #[cfg(target_os = "linux")]
        output: Option<PathBuf>,
        events: Events,
        stage: &'static str,
        panic_on_read: bool,
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            #[cfg(target_os = "linux")]
            let stage = if let Some(p) = &self.output
                && std::fs::read_dir("/proc/self/fd").is_ok_and(|fds| {
                    fds.flatten()
                        .any(|fd| std::fs::read_link(fd.path()).is_ok_and(|l| l == *p))
                }) {
                "output still open"
            } else {
                self.stage
            };
            #[cfg(not(target_os = "linux"))]
            let stage = self.stage;
            self.events.lock().unwrap().push(stage);
        }
    }
    impl FrameSource for Probe {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                layout: StreamLayout::separate(vec![(WIDTH, HEIGHT)]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: None,
            }
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            assert!(!self.panic_on_read, "scripted panic");
            Err(SourceError::Read {
                reason: "scripted read failure".into(),
            })
        }
    }
    impl PipelineEventSink for Probe {
        fn emit(&mut self, _: PipelineEvent) {}
    }
    struct FailSink(Events);
    impl OutputSink for FailSink {
        fn name(&self) -> &str {
            "fail-finish"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _: OutputFrame<'_>) -> Result<(), SinkError> {
            panic!("unexpected frame")
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            self.0.lock().unwrap().push("finish");
            Err(SinkError::Finish {
                reason: "secondary finish".into(),
            })
        }
    }
    impl Drop for FailSink {
        fn drop(&mut self) {
            self.0.lock().unwrap().push("sink");
        }
    }

    for (case, expected) in [
        ("lookahead", "no lookahead image-memory allowance"),
        ("replay", "stacked replay requires two cameras"),
        ("run", "scripted read failure"),
        ("hook", "scripted hook failure"),
        ("panic", "scripted panic"),
    ] {
        let out = dir
            .path()
            .canonicalize()
            .unwrap()
            .join(format!("{case}.mp4"));
        let events = Events::default();
        let mk = |stage| Probe {
            #[cfg(target_os = "linux")]
            output: (case != "hook").then(|| out.clone()),
            events: events.clone(),
            stage,
            panic_on_read: case == "panic",
        };
        let (core, sink) = (mk("core"), FailSink(events.clone()));
        let mut cfg = reco_io::StitchConfig {
            cpu_stitch: true,
            geometry: reco_io::OutputGeometry::Fixed {
                width: 64,
                height: 32,
                fixed_pose: None,
            },
            encoder_name: Some("libx264".into()),
            ..Default::default()
        };
        if case == "lookahead" {
            cfg.lookahead_secs = 0.1;
            cfg.lookahead_memory_bytes = Some(0);
        } else if case == "replay" {
            cfg.replay = Some(reco_io::ReplayConfig::new(dir.path().join("r.mkv")));
        }
        let hooks = reco_io::StitchHooks {
            on_session: Some(Box::new(move |s, _| {
                s.set_constrained_look(false);
                s.set_event_sink(Box::new(core));
                s.add_sink(
                    Box::new(sink),
                    if case == "hook" {
                        SinkOptions::inline_lossy()
                    } else {
                        SinkOptions::threaded(1)
                    },
                )?;
                if case == "hook" {
                    return Err(StitchError::Other(expected.into()));
                }
                Ok(())
            })),
            ..Default::default()
        };
        let src_in = reco_io::StitchInput::supplied(mk("source"));
        let cal = mono_calibration(WIDTH, HEIGHT).into();
        if case == "panic" {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    reco_io::run_stitch_job(src_in, cal, &out, cfg, hooks, &Arc::default())
                }))
                .is_err()
            );
        } else {
            assert!(
                reco_io::run_stitch_job(src_in, cal, &out, cfg, hooks, &Arc::default())
                    .unwrap_err()
                    .to_string()
                    .contains(expected),
                "{case}"
            );
        }
        assert_eq!(
            *events.lock().unwrap(),
            ["finish", "sink", "core", "source"],
            "{case}"
        );
    }

    // 3. Midstream detector failure finalizes already-rendered prefix (with & without lookahead).
    struct FailAfter(usize);
    impl Detector for FailAfter {
        fn name(&self) -> &'static str {
            "injected-fail"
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
    struct PrefixSink(Arc<AtomicU64>);
    impl OutputSink for PrefixSink {
        fn name(&self) -> &str {
            "prefix"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _: OutputFrame<'_>) -> Result<(), SinkError> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }
    for lookahead in [0.0, 0.1] {
        let prefix_out = dir.path().join(format!("prefix-{lookahead}.mp4"));
        let done = Arc::new(AtomicU64::new(0));
        let done_cb = done.clone();
        let finishes = Arc::new(AtomicU64::new(0));
        let finishes_cb = finishes.clone();
        let err = reco_io::run_stitch_job(
            reco_io::SourceSpec::files([input.clone()]).unwrap().into(),
            mono_calibration(WIDTH, HEIGHT).into(),
            &prefix_out,
            reco_io::StitchConfig {
                cpu_stitch: true,
                geometry: reco_io::OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                audio: Some(reco_io::output::AudioMode::Disabled),
                encoder_name: Some("libx264".into()),
                lookahead_secs: lookahead,
                ..Default::default()
            },
            reco_io::StitchHooks {
                on_session: Some(Box::new(move |s, _| {
                    s.set_constrained_look(false);
                    s.set_detector(Box::new(FailAfter(12)));
                    s.add_sink(
                        Box::new(PrefixSink(finishes_cb)),
                        SinkOptions {
                            delivery: SinkDelivery::Inline,
                            on_error: SinkErrorPolicy::Abort,
                        },
                    )?;
                    Ok(())
                })),
                on_progress: Some(Box::new(move |p| {
                    done_cb.store(p.frames_completed, Ordering::Relaxed);
                })),
                ..Default::default()
            },
            &Arc::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("injected-fail"), "{err}");
        assert_eq!(finishes.load(Ordering::Relaxed), 1);
        let mut dec = VideoDecoder::open_software(&prefix_out).unwrap();
        let mut count = 0;
        while dec.next_frame().unwrap().is_some() {
            count += 1;
        }
        assert_eq!(count, done.load(Ordering::Relaxed));
        assert!(count > 0);
    }
}

#[test]
fn reordered_bframes_wrong_backend_missing_and_mismatched_segments() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reordered.mp4");
    let smaller = dir.path().join("smaller.mp4");
    fixture(&path);
    fixture_with(
        &smaller,
        "libx264",
        (64, 64),
        (30, 1),
        ffmpeg::color::Range::Unspecified,
    );

    // Single-segment B-frame drain + seek_pts(0) + wrong-backend guard without frame loss.
    let mut dec = VideoDecoder::open_software(&path).unwrap();
    #[cfg(feature = "gpu")]
    assert!(matches!(
        dec.next_hw_frame(),
        Err(DecodeError::BackendMismatch { .. })
    ));
    for pass in 0..2 {
        for i in 0..FRAMES {
            let f = dec.next_frame().unwrap().unwrap();
            assert_pixels(&f.y, &f.u, &f.v, i);
        }
        assert!(dec.next_frame().unwrap().is_none());
        if pass == 0 {
            dec.seek_pts(0).unwrap();
        }
    }
    drop(dec);

    // Missing segment fails preflight at FileSource & run_stitch_job without creating output.
    let missing_chain = chained(vec![path.clone(), dir.path().join("missing.mp4")]);
    assert!(
        FileSource::open_host(std::slice::from_ref(&missing_chain), FrameSync::ZERO, true)
            .err()
            .unwrap()
            .to_string()
            .contains("missing.mp4")
    );
    let out = dir.path().join("no-out.mp4");
    assert!(matches!(
        reco_io::run_stitch_job(
            reco_io::SourceSpec::files([missing_chain.clone(), missing_chain])
                .unwrap()
                .into(),
            stereo_calibration(WIDTH, HEIGHT).into(),
            &out,
            reco_io::StitchConfig {
                cpu_stitch: true,
                ..Default::default()
            },
            reco_io::StitchHooks::default(),
            &Arc::default(),
        ),
        Err(reco_io::StitchError::Source(_))
    ));
    assert!(!out.exists());

    // Segment lost after open becomes a read error (never EOF), and dimension change fails mid-chain.
    let temp = dir.path().join("second.mp4");
    std::fs::copy(&path, &temp).unwrap();
    let mut lost = FileSource::open_host(
        &[chained(vec![path.clone(), temp.clone()])],
        FrameSync::ZERO,
        true,
    )
    .unwrap();
    assert!(lost.next_frame().unwrap().is_some());
    std::fs::remove_file(&temp).unwrap();
    loop {
        match lost.next_frame() {
            Ok(Some(_)) => {}
            Ok(None) => panic!("lost segment reported as EOF"),
            Err(_) => {
                assert!(!lost.is_exhausted());
                break;
            }
        }
    }
    drop(lost);

    let mut dim_mismatch = FileSource::open_host(
        &[chained(vec![path.clone(), smaller])],
        FrameSync::ZERO,
        true,
    )
    .unwrap();
    let mut n = 0;
    loop {
        match dim_mismatch.next_frame() {
            Ok(Some(_)) => n += 1,
            Ok(None) => panic!("dimension change must fail"),
            Err(e) => {
                assert!(e.to_string().contains("decoded dimensions changed"), "{e}");
                break;
            }
        }
    }
    assert_eq!(n, FRAMES);
    drop(dim_mismatch);

    // Sticky decoder open failure clears on seek once the file returns.
    let saved = dir.path().join("saved.mp4");
    let mut recov =
        FileSource::open_host(&[FileInput::single(path.clone())], FrameSync::ZERO, true).unwrap();
    std::fs::rename(&path, &saved).unwrap();
    let err = recov.next_frame().err().unwrap().to_string();
    assert!(!recov.is_exhausted() && recov.try_next_frame().err().unwrap().to_string() == err);
    std::fs::rename(saved, &path).unwrap();
    recov.seek(1).unwrap();
    let FrameSet::Yuv420p(cams) = recov.next_frame().unwrap().unwrap().images else {
        panic!("host")
    };
    assert_pixels(&cams[0].y, &cams[0].u, &cams[0].v, 1);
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
    for (p, r) in paths
        .iter()
        .zip([ffmpeg::color::Range::MPEG, ffmpeg::color::Range::JPEG])
    {
        fixture_with(p, "libx264", (WIDTH, HEIGHT), (30, 1), r);
    }

    // 1. Midstream explicit color range change in one stream is rejected before publishing the frame.
    let (ts_limited, ts_full, ts_combined) = (
        dir.path().join("limited.ts"),
        dir.path().join("full.ts"),
        dir.path().join("transition.ts"),
    );
    fixture_with(
        &ts_limited,
        "libx264",
        (WIDTH, HEIGHT),
        (30, 1),
        ffmpeg::color::Range::MPEG,
    );
    fixture_with(
        &ts_full,
        "libx264",
        (WIDTH, HEIGHT),
        (30, 1),
        ffmpeg::color::Range::JPEG,
    );
    let mut joined = std::fs::read(&ts_limited).unwrap();
    joined.extend(std::fs::read(&ts_full).unwrap());
    std::fs::write(&ts_combined, joined).unwrap();
    let mut dec = if hardware {
        VideoDecoder::open(&ts_combined).unwrap()
    } else {
        VideoDecoder::open_software(&ts_combined).unwrap()
    };
    if hardware {
        assert_eq!(dec.backend(), DecodeBackend::Cuda);
    }
    let mut saw_error = None;
    loop {
        #[cfg(feature = "gpu")]
        let step = if hardware {
            dec.next_hw_frame().map(|f| f.is_some())
        } else {
            dec.next_frame().map(|f| f.is_some())
        };
        #[cfg(not(feature = "gpu"))]
        let step = dec.next_frame().map(|f| f.is_some());
        match step {
            Ok(true) => {}
            Ok(false) => break,
            Err(e) => {
                saw_error = Some(e.to_string());
                break;
            }
        }
    }
    assert!(
        saw_error
            .as_deref()
            .is_some_and(|e| e.contains("color range changed")),
        "expected midstream range rejection, got {saw_error:?}"
    );

    // 2. Chained FileSource rejects mixed ranges in both orders and drains matching chains cleanly.
    for order in [[0, 1], [1, 0], [0, 0], [1, 1]] {
        let input = chained(order.map(|i| paths[i].clone()).to_vec());
        let opened = FileSource::open_host(&[input], FrameSync::ZERO, !hardware);
        if order[0] != order[1] {
            assert!(
                opened
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("segment color ranges differ")
            );
            continue;
        }
        let mut src = opened.unwrap();
        assert_eq!(src.is_full_range(), order[0] == 1);
        let mut count = 0;
        while src.next_frame().unwrap().is_some() {
            count += 1;
        }
        assert_eq!(count, FRAMES * 2);
    }
}

#[test]
fn file_source_eof_seek_generations_precision_discontinuities_and_heterogeneous_chains() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.mp4");
    fixture(&base);

    // 1. Mono/stereo/3-cam drain, persistent EOF, and rapid backward seek replacements.
    let single = FileInput::single(base.clone());
    for (count, offset) in [(1, 0i64), (2, -3), (2, 3), (3, 0)] {
        let mut src = FileSource::open_host(
            &vec![single.clone(); count],
            FrameSync::from_frames(offset, (30, 1), 0.0).unwrap(),
            true,
        )
        .unwrap();
        assert_eq!(src.decode_backend(), DecodeBackend::Software);
        for cycle in 0..4 {
            src.seek(43).unwrap();
            assert!(src.next_frame().unwrap().is_some());
            for f in [42, 36, 30, 18] {
                src.seek(f).unwrap();
            }
            let target = (cycle % 3 * 6) as u64;
            src.seek(target).unwrap();
            let FrameSet::Yuv420p(cams) = src.next_frame().unwrap().unwrap().images else {
                panic!("host")
            };
            assert_eq!(cams.len(), count);
            for (cam, img) in cams.iter().enumerate() {
                let skip = if count == 2 && ((offset > 0 && cam == 1) || (offset < 0 && cam == 0)) {
                    offset.unsigned_abs() as usize
                } else {
                    0
                };
                assert_pixels(&img.y, &img.u, &img.v, target as usize + skip);
            }
        }
        src.seek(FRAMES as u64 + 1).unwrap();
        assert!(src.next_frame().unwrap().is_none() && src.is_exhausted());
        assert!(src.try_next_frame().unwrap().is_none());
    }

    // 2. Container timestamp precision (MKV/MP4 x 30/29.97fps) + VFR/nonzero-origin discontinuities.
    for (name, origin, gap) in [("cfr", 0i64, 0i64), ("vfr", 0, 19), ("nonzero", 12, 0)] {
        let p = dir.path().join(format!("{name}.mp4"));
        write_video_fixture(
            &p,
            "libx264",
            (WIDTH, HEIGHT),
            (30000, 1001),
            FRAMES,
            12,
            2,
            ffmpeg::color::Range::Unspecified,
            &[("crf", "10"), ("x264-params", "b-adapt=0:scenecut=0")],
            luma_for,
            |i| origin + i as i64 + if i >= 10 { gap } else { 0 },
        );
        let mut src =
            FileSource::open_host(&[FileInput::single(p)], FrameSync::ZERO, true).unwrap();
        for target in [34u64, 11, 2, 20, 10, 31, 0] {
            src.seek(target).unwrap();
            let FrameSet::Yuv420p(cams) = src.next_frame().unwrap().unwrap().images else {
                panic!("host")
            };
            assert_pixels(&cams[0].y, &cams[0].u, &cams[0].v, target as usize);
        }
    }

    // 3. Heterogeneous 3-segment chain (H.264 ref=1 -> apostrophe H.264 ref=12+B -> HEVC) + direct seeks.
    let seg0 = dir.path().join("part0.mp4");
    let seg1 = dir.path().join("match's_part1.mp4");
    let seg2 = dir.path().join("part2_hevc.mp4");
    let (n0, n1, n2) = (30usize, 24usize, 18usize);
    let total = n0 + n1 + n2;
    write_video_fixture(
        &seg0,
        "libx264",
        (256, 192),
        (30, 1),
        n0,
        12,
        0,
        ffmpeg::color::Range::Unspecified,
        &[("crf", "10"), ("x264-params", "ref=1:bframes=0:scenecut=0")],
        |i| 24 + i as u8 * 2,
        |i| i as i64,
    );
    write_video_fixture(
        &seg1,
        "libx264",
        (256, 192),
        (30, 1),
        n1,
        12,
        3,
        ffmpeg::color::Range::Unspecified,
        &[
            ("crf", "10"),
            ("x264-params", "ref=12:bframes=3:b-adapt=0:scenecut=0"),
        ],
        |i| 96 + i as u8 * 2,
        |i| i as i64,
    );
    write_video_fixture(
        &seg2,
        "libx265",
        (256, 192),
        (30, 1),
        n2,
        12,
        0,
        ffmpeg::color::Range::Unspecified,
        &[("crf", "14"), ("x265-params", "log-level=error")],
        |i| 160 + i as u8 * 2,
        |i| i as i64,
    );
    let exp = |idx: usize| {
        if idx < n0 {
            24 + idx as u8 * 2
        } else if idx < n0 + n1 {
            96 + (idx - n0) as u8 * 2
        } else {
            160 + (idx - n0 - n1) as u8 * 2
        }
    };
    let chain = chained(vec![seg0, seg1, seg2]);
    let mut src = FileSource::open_host(
        &[chain.clone(), chain],
        FrameSync::from_frames(3, (30, 1), 0.0).unwrap(),
        true,
    )
    .unwrap();
    let aligned = total - 3;
    let mut drained = 0;
    while let Some(f) = src.next_frame().unwrap() {
        let FrameSet::Yuv420p(c) = f.images else {
            panic!("host")
        };
        assert!(c[0].y[0].abs_diff(exp(drained)) <= 2 && c[1].y[0].abs_diff(exp(drained + 3)) <= 2);
        drained += 1;
    }
    assert_eq!(drained, aligned);
    for target in [n0 + n1 + 5, n0 + 7, 2, n0 + n1, n0, aligned - 1] {
        src.seek(target as u64).unwrap();
        let FrameSet::Yuv420p(c) = src.next_frame().unwrap().unwrap().images else {
            panic!("host")
        };
        assert!(c[0].y[0].abs_diff(exp(target)) <= 2 && c[1].y[0].abs_diff(exp(target + 3)) <= 2);
    }
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan external-memory interop"]
fn cuda_decode_lookahead_chained_and_seek_smoke() {
    use reco_interop::cuda::{cuda_ensure_context, cuda_memcpy_dtoh};

    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    assert!(gpu.supports_cuda_zero_copy(), "NVIDIA CUDA/Vulkan required");

    let dir = tempfile::tempdir().unwrap();
    let seg0 = dir.path().join("cuda0.mp4");
    let seg1 = dir.path().join("cuda's_1.mp4");
    write_video_fixture(
        &seg0,
        "libx264",
        (256, 192),
        (30, 1),
        30,
        12,
        0,
        ffmpeg::color::Range::Unspecified,
        &[("crf", "10"), ("x264-params", "ref=1:bframes=0:scenecut=0")],
        |i| 24 + i as u8 * 2,
        |i| i as i64,
    );
    write_video_fixture(
        &seg1,
        "libx264",
        (256, 192),
        (30, 1),
        24,
        12,
        3,
        ffmpeg::color::Range::Unspecified,
        &[
            ("crf", "10"),
            ("x264-params", "ref=12:bframes=3:b-adapt=0:scenecut=0"),
        ],
        |i| 96 + i as u8 * 2,
        |i| i as i64,
    );
    let chain = chained(vec![seg0, seg1]);

    // 1. Native CUDA zero-copy chained FileSource seek & lease pixel verification.
    let mut src = FileSource::open(
        &[chain.clone(), chain.clone()],
        &gpu,
        FrameSync::from_frames(2, (30, 1), 0.0).unwrap(),
    )
    .unwrap();
    assert!(src.is_gpu_resident());
    for target in [35u64, 5, 45, 0] {
        src.seek(target).unwrap();
        let FrameSet::Native(reco_core::source::NativeFrameSet::Cuda(leases)) =
            src.next_frame().unwrap().unwrap().images
        else {
            panic!("expected CUDA frames");
        };
        cuda_ensure_context().unwrap();
        for (cam, lease) in leases.iter().enumerate() {
            let f = lease.cuda_frame();
            let mut px = [0u8; 1];
            // SAFETY: `f.y_ptr` is a live CUDA allocation pinned by `lease`.
            unsafe { cuda_memcpy_dtoh(px.as_mut_ptr().cast(), f.y_ptr, 1) }.unwrap();
            let idx = target as usize + if cam == 1 { 2 } else { 0 };
            let exp = if idx < 30 {
                24 + idx as u8 * 2
            } else {
                96 + (idx - 30) as u8 * 2
            };
            assert!(
                px[0].abs_diff(exp) <= 2,
                "target={target} cam={cam}: got {} != {exp}",
                px[0]
            );
        }
    }
    drop(src);

    // 2. End-to-end CUDA stitch job with lookahead.
    let out = dir.path().join("cuda_job.mp4");
    let res = reco_io::run_stitch_job(
        reco_io::SourceSpec::files([chain.clone(), chain])
            .unwrap()
            .into(),
        stereo_calibration(256, 192).into(),
        &out,
        reco_io::StitchConfig {
            geometry: reco_io::OutputGeometry::Fixed {
                width: 64,
                height: 32,
                fixed_pose: None,
            },
            encoder_name: Some("libx264".into()),
            audio: Some(reco_io::output::AudioMode::Disabled),
            lookahead_secs: 0.2,
            lookahead_memory_bytes: Some(16 * 1024 * 1024),
            ..Default::default()
        },
        reco_io::StitchHooks {
            on_session: Some(Box::new(|s, src| {
                assert!(src.is_gpu_resident());
                s.set_constrained_look(false);
                Ok(())
            })),
            ..Default::default()
        },
        &Arc::default(),
    )
    .unwrap();
    assert_eq!(res.frames_processed, 54);
}

#[test]
fn four_way_display_rotation_matches_across_host_gpu_and_cpu_stitch() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::geometry::RenderPose;
    use reco_core::projection::Cylinder;
    use reco_core::render::viewport::ViewportSize;
    use reco_core::session::{Session, SinkOptions};
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use reco_core::stitch::{CpuExecutor, Executor};
    use std::sync::{Arc, Mutex, atomic::AtomicBool};

    struct CaptureSink(Arc<Mutex<Vec<Vec<u8>>>>);
    impl OutputSink for CaptureSink {
        fn name(&self) -> &str {
            "capture"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.0.lock().unwrap().push(frame.data.to_vec());
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("quad_base.mp4");
    // Generate a non-square (160x96) asymmetric 4-quadrant video:
    // TL=Red, TR=Green, BL=Blue, BR=Yellow.
    let gen_out = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=80x48:r=30:d=0.1",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=80x48:r=30:d=0.1",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=80x48:r=30:d=0.1",
            "-f",
            "lavfi",
            "-i",
            "color=c=yellow:s=80x48:r=30:d=0.1",
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2[top];[2:v][3:v]hstack=inputs=2[bot];[top][bot]vstack=inputs=2",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "12",
        ])
        .arg(&base)
        .output()
        .expect("ffmpeg generator");
    assert!(
        gen_out.status.success(),
        "{}",
        String::from_utf8_lossy(&gen_out.stderr)
    );

    // Clockwise display rotation -> expected dominant RGB channel per quadrant (TL, TR, BL, BR):
    // 0=Red, 1=Green, 2=Blue, 3=Yellow (R&G high, B low).
    let classify = |px: &[u8]| -> usize {
        let (r, g, b) = (px[0], px[1], px[2]);
        if r > 180 && g > 180 && b < 80 {
            3 // Yellow
        } else if r > 180 && g < 80 && b < 80 {
            0 // Red
        } else if g > 100 && r < 80 && b < 80 {
            1 // Green
        } else if b > 180 && r < 80 && g < 80 {
            2 // Blue
        } else {
            99
        }
    };
    let (ow, oh) = (80u32, 60u32);
    let sample_quads = |nv12: &[u8]| -> [usize; 4] {
        let y_len = (ow * oh) as usize;
        [
            (ow / 4, oh / 4),
            (3 * ow / 4, oh / 4),
            (ow / 4, 3 * oh / 4),
            (3 * ow / 4, 3 * oh / 4),
        ]
        .map(|(x, y)| {
            let yv = (f64::from(nv12[(y * ow + x) as usize]) - 16.0) / 219.0;
            let uv_idx = y_len + ((y / 2) * ow + (x / 2) * 2) as usize;
            let cb = (f64::from(nv12[uv_idx]) - 128.0) / 224.0;
            let cr = (f64::from(nv12[uv_idx + 1]) - 128.0) / 224.0;
            let rgb = [
                yv + 1.5748 * cr,
                yv - 0.1873 * cb - 0.4681 * cr,
                yv + 1.8556 * cb,
            ]
            .map(|c| (c * 255.0).round().clamp(0.0, 255.0) as u8);
            classify(&rgb)
        })
    };

    #[cfg(feature = "gpu")]
    let gpu = reco_core::gpu::GpuContext::new_blocking().ok();
    let cal = Calibration::new(
        vec![Lens::flat(160, 96)],
        Cylinder::symmetric_deg(120.0, 90.0),
        Framing::default(),
    );
    let vp = ViewportSize {
        width: ow,
        height: oh,
    };

    for (disp_rot, cw_rot, exp_quads) in [
        (0i32, 0i32, [0, 1, 2, 3]),
        (-90, 90, [2, 0, 3, 1]),
        (180, 180, [3, 2, 1, 0]),
        (90, 270, [1, 3, 0, 2]),
    ] {
        let path = dir.path().join(format!("rot_{cw_rot}.mp4"));
        let remux = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-display_rotation",
                &disp_rot.to_string(),
                "-i",
            ])
            .arg(&base)
            .args(["-map", "0:v:0", "-c", "copy"])
            .arg(&path)
            .output()
            .expect("ffmpeg remux");
        assert!(
            remux.status.success(),
            "{}",
            String::from_utf8_lossy(&remux.stderr)
        );
        let input = [FileInput::single(path.clone())];

        // 1. CPU stitcher + software FileSource.
        let mut cpu_src = FileSource::open_host(&input, FrameSync::ZERO, true).unwrap();
        assert_eq!(cpu_src.camera_rotations(), vec![cw_rot]);
        let mut cpu_session = Session::with_executor(Executor::Cpu(Box::new(
            CpuExecutor::new(
                cal.clone(),
                vp.clone(),
                cpu_src.info().layout,
                cpu_src.is_full_range(),
            )
            .unwrap(),
        )));
        cpu_session.set_fixed_pose(Some(RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 60.0,
        }));
        let cpu_cap = Arc::new(Mutex::new(Vec::new()));
        cpu_session
            .add_sink(
                Box::new(CaptureSink(cpu_cap.clone())),
                SinkOptions::inline_lossy(),
            )
            .unwrap();
        cpu_session
            .run(&mut cpu_src, 1, &AtomicBool::new(false), None)
            .unwrap();
        cpu_session.finish().unwrap();
        let cpu_rgba = cpu_cap.lock().unwrap()[0].clone();
        assert_eq!(
            sample_quads(&cpu_rgba),
            exp_quads,
            "CPU stitch wrong quadrants for rotate={cw_rot}"
        );

        // 2. GPU host-upload (--no-zero-copy) AND GPU default (zero-copy when available).
        #[cfg(feature = "gpu")]
        if let Some(ref gpu) = gpu {
            use reco_core::session::SessionConfig;
            let mut host_src = FileSource::open_host(&input, FrameSync::ZERO, true).unwrap();
            assert!(!host_src.is_gpu_resident());
            let mut host_session = Session::with_gpu(
                gpu.clone(),
                SessionConfig {
                    calibration: cal.clone(),
                    viewport_size: vp.clone(),
                    stream_layout: host_src.info().layout,
                    input_format: host_src.input_format(),
                    output_format: reco_core::gpu::OutputFormat::Rgba8Unorm,
                },
            )
            .unwrap();
            host_session.set_fixed_pose(Some(RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 60.0,
            }));
            let host_cap = Arc::new(Mutex::new(Vec::new()));
            host_session
                .add_sink(
                    Box::new(CaptureSink(host_cap.clone())),
                    SinkOptions::inline_lossy(),
                )
                .unwrap();
            host_session
                .run(&mut host_src, 1, &AtomicBool::new(false), None)
                .unwrap();
            host_session.finish().unwrap();
            let host_rgba = host_cap.lock().unwrap()[0].clone();
            assert_eq!(
                sample_quads(&host_rgba),
                exp_quads,
                "GPU host-upload wrong quadrants for rotate={cw_rot}"
            );
            let max_diff = cpu_rgba
                .iter()
                .zip(&host_rgba)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            assert!(
                max_diff <= 10,
                "GPU host vs CPU pixel mismatch at rotate={cw_rot}: max_diff={max_diff}"
            );

            let mut default_src = FileSource::open(&input, gpu, FrameSync::ZERO).unwrap();
            let mut default_session = Session::with_gpu(
                gpu.clone(),
                SessionConfig {
                    calibration: cal.clone(),
                    viewport_size: vp.clone(),
                    stream_layout: default_src.info().layout,
                    input_format: default_src.input_format(),
                    output_format: reco_core::gpu::OutputFormat::Rgba8Unorm,
                },
            )
            .unwrap();
            default_session.set_fixed_pose(Some(RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 60.0,
            }));
            let default_cap = Arc::new(Mutex::new(Vec::new()));
            default_session
                .add_sink(
                    Box::new(CaptureSink(default_cap.clone())),
                    SinkOptions::inline_lossy(),
                )
                .unwrap();
            default_session
                .run(&mut default_src, 1, &AtomicBool::new(false), None)
                .unwrap();
            default_session.finish().unwrap();
            let default_rgba = default_cap.lock().unwrap()[0].clone();
            assert_eq!(
                sample_quads(&default_rgba),
                exp_quads,
                "GPU default (zero-copy={}) wrong quadrants for rotate={cw_rot}",
                default_src.is_gpu_resident()
            );
            let max_zc_diff = host_rgba
                .iter()
                .zip(&default_rgba)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            assert!(
                max_zc_diff <= 10,
                "GPU default vs GPU host mismatch at rotate={cw_rot}: max_diff={max_zc_diff}"
            );
        }
    }
}
