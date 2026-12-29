//! RTSP source through session detection, lookahead, rendering, and encoded delivery.

use super::*;
use crate::ffmpeg::{
    decoder::VideoDecoder,
    encoder::{EncoderConfig, VideoEncoder},
};
use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
use reco_core::geometry::CameraIndex;
use reco_core::projection::CameraRig;
use reco_core::render::viewport::ViewportSize;
use reco_core::session::{Session, SinkOptions};
use reco_core::sink::{OutputFrame, OutputSink, SinkError, SinkInput};
use reco_core::stitch::{CpuExecutor, Executor};

struct Observed {
    source: RtspSource,
    captures: Vec<Vec<i64>>,
}

impl FrameSource for Observed {
    fn info(&self) -> SourceInfo {
        self.source.info()
    }
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        let frame = self.source.next_frame()?;
        if let Some(f) = &frame {
            self.captures
                .push(f.capture.as_ref().unwrap().times_us.clone());
        }
        Ok(frame)
    }
}

struct Counter(Arc<Mutex<[usize; 2]>>);
impl Detector for Counter {
    fn name(&self) -> &'static str {
        "capture-count"
    }
    fn detect(
        &mut self,
        camera: CameraIndex,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let DetectorFrame::Yuv(image) = frame else {
            panic!("host image expected")
        };
        assert!(image.y_plane().iter().any(|&v| v > 32));
        self.0.lock().unwrap()[camera] += 1;
        Ok(Vec::new())
    }
}

type Frames = Arc<Mutex<Vec<(i64, Vec<u8>)>>>;
struct Recording {
    encoder: VideoEncoder,
    frames: Frames,
}
impl OutputSink for Recording {
    fn name(&self) -> &str {
        "verified recording"
    }
    fn wants(&self) -> SinkInput {
        self.encoder.wants()
    }
    fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
        self.frames
            .lock()
            .unwrap()
            .push((frame.pts_us.unwrap(), frame.data.to_vec()));
        self.encoder.consume(frame)
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        OutputSink::finish(&mut self.encoder)
    }
}

pub(super) fn calibration() -> Calibration {
    let lens = Lens::fisheye(64, 32, 32.0, 32.0, 32.0, 16.0, [0.0; 4]);
    Calibration::new(
        vec![lens.clone(), lens],
        CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    )
}

#[test]
fn mapped_rtsp_images_survive_detection_lookahead_and_encoding() {
    for depth in [0, 3] {
        let exec = CpuExecutor::new(
            calibration(),
            ViewportSize {
                width: 64,
                height: 32,
            },
            vec![(64, 32); 2],
            false,
        )
        .unwrap();
        let mut session = Session::with_executor(Executor::Cpu(Box::new(exec)));
        session.set_constrained_look(false);
        session.set_lookahead(depth, 1024 * 1024);
        session.set_detection_interval(1);
        let calls = Arc::new(Mutex::new([0; 2]));
        session.set_detector(Box::new(Counter(calls.clone())));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rtsp.mp4");
        let encoder = VideoEncoder::open_rendered(
            &path,
            64,
            32,
            (10, 1),
            &EncoderConfig {
                encoder_name: Some("libx264".into()),
                quality: crate::output::Quality::Value(100),
                ..Default::default()
            },
        )
        .unwrap();
        let frames = Frames::default();
        session
            .add_sink(
                Box::new(Recording {
                    encoder,
                    frames: frames.clone(),
                }),
                SinkOptions::threaded(1),
            )
            .unwrap();
        let peers = [
            Peer::mapped(30, 0, None),
            Peer::mapped(30, 7_000_000, Some(6)),
        ];
        let stop = Arc::new(AtomicBool::new(false));
        let source = RtspSource::open(
            vec![
                input(&peers[0]),
                RtspInput {
                    timestamp_offset_us: -7_000_000,
                    ..input(&peers[1])
                },
            ],
            config(),
            stop.clone(),
        )
        .unwrap();
        let mut source = Observed {
            source,
            captures: Vec::new(),
        };
        assert_eq!(
            session
                .run(&mut source, 12, &stop, None)
                .unwrap()
                .frames_processed,
            12
        );
        session.finish().unwrap();
        for cam in 0..2 {
            let distinct = source
                .captures
                .iter()
                .map(|t| t[cam])
                .collect::<std::collections::BTreeSet<_>>()
                .len();
            assert_eq!(calls.lock().unwrap()[cam], distinct);
        }
        drop((source, session));
        let mut decoder = VideoDecoder::open_software(&path).unwrap();
        let frames = frames.lock().unwrap();
        assert_eq!(frames.len(), 12);
        for (time, expected) in frames.iter() {
            let d = decoder.next_frame().unwrap().unwrap();
            assert!(d.timestamp_us.abs_diff(*time) <= 1 && d.y.iter().any(|&v| v > 32));
            let err: u64 =
                d.y.iter()
                    .zip(expected)
                    .map(|(&a, &b)| u64::from(a.abs_diff(b)))
                    .sum();
            assert!(err <= d.y.len() as u64 * 2);
        }
        assert!(decoder.next_frame().unwrap().is_none());
    }
}

#[test]
fn job_lookahead_file_only_guards_and_stall_finalization() {
    // Shared lookahead + live output finalization.
    for lookahead in [0.0, 0.3] {
        let peers = [Peer::video(30, None), Peer::video(30, None)];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("job.mp4");
        let calls = Arc::new(Mutex::new([0; 2]));
        let obs = calls.clone();
        let result = crate::run_stitch_job(
            crate::SourceSpec::rtsp(peers.iter().map(input).collect(), config())
                .unwrap()
                .into(),
            calibration().into(),
            &path,
            crate::StitchConfig {
                cpu_stitch: true,
                geometry: crate::OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                encoder_name: Some("libx264".into()),
                lookahead_secs: lookahead,
                lookahead_memory_bytes: Some(1024 * 1024),
                max_frames: Some(12),
                ..Default::default()
            },
            crate::StitchHooks {
                on_session: Some(Box::new(move |s, src| {
                    assert_eq!(src.info().stream_sizes(), [(64, 32); 2]);
                    assert!(!src.is_gpu_resident());
                    s.set_constrained_look(false);
                    s.set_detector(Box::new(Counter(obs)));
                    s.set_detection_interval(1);
                    Ok(())
                })),
                ..Default::default()
            },
            &Arc::default(),
        )
        .unwrap();
        assert_eq!(
            (result.frames_processed, result.decode_mode.as_str()),
            (12, "RTSP host YUV420P")
        );
        assert!(calls.lock().unwrap().iter().all(|&c| c >= 10));
        let mut dec = VideoDecoder::open_software(&path).unwrap();
        let mut prev = None;
        for _ in 0..12 {
            let f = dec.next_frame().unwrap().unwrap();
            assert!(prev.is_none_or(|p| f.timestamp_us > p) && f.y.iter().any(|&v| v > 32));
            prev = Some(f.timestamp_us);
        }
        assert!(dec.next_frame().unwrap().is_none());
    }

    // File-only controls rejected before open without clobbering destination.
    let dir = tempfile::tempdir().unwrap();
    let keep = dir.path().join("keep.mp4");
    std::fs::write(&keep, b"existing").unwrap();
    for cfg in [
        crate::StitchConfig {
            cpu_stitch: true,
            window: crate::ProcessingWindow::from_start(1.0).unwrap(),
            ..Default::default()
        },
        crate::StitchConfig {
            cpu_stitch: true,
            window: crate::ProcessingWindow::until(1.0).unwrap(),
            ..Default::default()
        },
        crate::StitchConfig {
            cpu_stitch: true,
            sync_offset_us: Some(0),
            ..Default::default()
        },
        crate::StitchConfig {
            cpu_stitch: true,
            audio: Some(crate::output::AudioMode::CopyFrom(2)),
            ..Default::default()
        },
    ] {
        let res = crate::run_stitch_job(
            crate::SourceSpec::rtsp(
                vec![RtspInput::new("rtsp://127.0.0.1:1/unopened", 0); 2],
                config(),
            )
            .unwrap()
            .into(),
            calibration().into(),
            &keep,
            cfg,
            crate::StitchHooks::default(),
            &Arc::default(),
        );
        assert!(matches!(res, Err(crate::StitchError::Other(_))));
        assert_eq!(std::fs::read(&keep).unwrap(), b"existing");
    }

    // Stalled input errors while finalizing already-rendered prefix.
    let peers = [Peer::video(8, None), Peer::video(8, None)];
    let stalled = dir.path().join("stalled.mp4");
    let res = crate::run_stitch_job(
        crate::SourceSpec::rtsp(peers.iter().map(input).collect(), config())
            .unwrap()
            .into(),
        calibration().into(),
        &stalled,
        crate::StitchConfig {
            cpu_stitch: true,
            geometry: crate::OutputGeometry::Fixed {
                width: 64,
                height: 32,
                fixed_pose: None,
            },
            encoder_name: Some("libx264".into()),
            ..Default::default()
        },
        crate::StitchHooks {
            on_session: Some(Box::new(|s, _| {
                s.set_constrained_look(false);
                Ok(())
            })),
            ..Default::default()
        },
        &Arc::default(),
    );
    assert!(res.is_err());
    let mut dec = VideoDecoder::open_software(&stalled).unwrap();
    let mut count = 0;
    while dec.next_frame().unwrap().is_some() {
        count += 1;
    }
    assert!(count > 0);
}
