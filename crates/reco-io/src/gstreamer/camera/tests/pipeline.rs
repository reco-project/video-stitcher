//! Camera/image identity through GStreamer capture, inference, lookahead, and encoding.

use super::super::*;
use crate::ffmpeg::{
    decoder::VideoDecoder,
    encoder::{EncoderConfig, VideoEncoder},
};
use gstreamer_app::AppSrc;
use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
use reco_core::geometry::CameraIndex;
use reco_core::projection::CameraRig;
use reco_core::render::viewport::ViewportSize;
use reco_core::session::{Session, SinkOptions};
use reco_core::source::FrameSource;
use reco_core::stitch::{CpuExecutor, Executor};
use std::path::Path;
use std::sync::Mutex;

const TIMES: [u64; 4] = [1_000_000, 1_033_333, 1_133_333, 1_141_667];
const MARKERS: [[u8; 2]; 4] = [[48, 144], [80, 176], [112, 208], [64, 160]];
const W: u32 = 64;
const H: u32 = 32;
const PIXELS: usize = (W * H) as usize;

fn test_source(
    nv12: bool,
    policy: Option<(crate::frame_sync::Config, u32)>,
) -> (GstreamerSource, [AppSrc; 2]) {
    let fmt = if nv12 { "NV12" } else { "I420" };
    let desc = format!(
        "appsrc name=source is-live=true format=time caps=video/x-raw,format={fmt},width={W},height={H},framerate=30/1 ! appsink name=sink sync=false"
    );
    let fps = policy.map_or(30, |(_, f)| f);
    let info = SourceInfo {
        layout: StreamLayout::separate(vec![(W, H); 2]),
        fps: f64::from(fps),
        fps_rational: Some((fps as i32, 1)),
        total_frames: None,
    };
    let (kind, inputs) = if nv12 {
        let pair = CapturePair::start(
            [&desc, &desc],
            |s| extract_nv12_sample(s, W, H).map(Arc::new),
            policy,
        )
        .unwrap();
        let inputs = pair.test_app_sources();
        (CaptureKind::Nv12(pair), inputs)
    } else {
        let pair = CapturePair::start(
            [&desc, &desc],
            |s| extract_i420_sample(s, W, H).map(Arc::new),
            policy,
        )
        .unwrap();
        let inputs = pair.test_app_sources();
        (CaptureKind::I420(pair), inputs)
    };
    (
        GstreamerSource {
            kind,
            info,
            live: true,
            interrupted: Arc::new(AtomicBool::new(false)),
        },
        inputs,
    )
}

fn push_marker(src: &AppSrc, y: u8, pts_us: u64) {
    let mut bytes = vec![128; PIXELS * 3 / 2];
    bytes[..PIXELS].fill(y);
    let mut buf = gst::Buffer::from_mut_slice(bytes);
    buf.get_mut()
        .unwrap()
        .set_pts(gst::ClockTime::from_useconds(pts_us));
    src.push_buffer(buf).unwrap();
}

struct ScriptedCapture {
    source: GstreamerSource,
    inputs: [AppSrc; 2],
    index: usize,
}

impl FrameSource for ScriptedCapture {
    fn info(&self) -> SourceInfo {
        self.source.info()
    }
    #[cfg(feature = "gpu")]
    fn input_format(&self) -> reco_core::render::renderer::InputFormat {
        self.source.input_format()
    }
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        if self.index == TIMES.len() {
            for input in &self.inputs {
                input.end_of_stream().unwrap();
            }
        } else if self.index < TIMES.len() {
            for cam in [self.index % 2, 1 - self.index % 2] {
                push_marker(
                    &self.inputs[cam],
                    MARKERS[self.index][cam],
                    TIMES[self.index],
                );
            }
        }
        let result = self.source.next_frame()?;
        if self.index < TIMES.len() {
            let frame = result.as_ref().expect("capture ended early");
            assert_eq!(frame.pts_us, Some((TIMES[self.index] - TIMES[0]) as i64));
            assert_eq!(
                frame.capture.as_ref().unwrap().times_us,
                [TIMES[self.index] as i64; 2]
            );
            let planes: Vec<&[u8]> = match &frame.images {
                FrameSet::Yuv420p(c) => c.iter().map(|f| f.y.as_slice()).collect(),
                FrameSet::Nv12(c) => c.iter().map(|f| f.y_plane()).collect(),
                _ => panic!("expected host capture"),
            };
            for (cam, plane) in planes.iter().enumerate() {
                assert!(plane.iter().all(|&y| y == MARKERS[self.index][cam]));
            }
        } else {
            assert!(result.is_none() && self.source.is_exhausted());
        }
        self.index += 1;
        Ok(result)
    }
}

type Measurements = Arc<Mutex<Vec<(CameraIndex, u8)>>>;
struct RecordingDetector(Measurements);

impl Detector for RecordingDetector {
    fn name(&self) -> &'static str {
        "image-identity"
    }
    fn detect(
        &mut self,
        camera: CameraIndex,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let DetectorFrame::Yuv(image) = frame else {
            panic!("expected host detector input");
        };
        self.0.lock().unwrap().push((camera, image.y_plane()[0]));
        Ok(Vec::new())
    }
}

fn calibration() -> Calibration {
    let lens = Lens::fisheye(W, H, 32.0, 32.0, 32.0, 16.0, [0.0; 4]);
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

fn check_encoded(path: &Path) {
    let mut decoder = VideoDecoder::open_software(path).unwrap();
    for index in 0..TIMES.len() {
        let frame = decoder
            .next_frame()
            .unwrap()
            .expect("missing encoded image");
        assert!(
            frame
                .timestamp_us
                .abs_diff((TIMES[index] - TIMES[0]) as i64)
                <= 1
        );
        for (cam, x) in [W / 4, W * 3 / 4].into_iter().enumerate() {
            assert!(frame.y[(H / 2 * W + x) as usize].abs_diff(MARKERS[index][cam]) <= 3);
        }
    }
    assert!(decoder.next_frame().unwrap().is_none());
}

#[test]
fn supplied_capture_uses_job_detection_lookahead_and_output() {
    for nv12 in [false, true] {
        for lookahead in [0.0, 0.1] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("job.mp4");
            let measurements = Measurements::default();
            let detected = measurements.clone();
            let (source, inputs) = test_source(nv12, None);
            let result = crate::run_stitch_job(
                crate::StitchInput::supplied(ScriptedCapture {
                    source,
                    inputs,
                    index: 0,
                }),
                calibration().into(),
                &path,
                crate::StitchConfig {
                    cpu_stitch: true,
                    geometry: crate::OutputGeometry::Fixed {
                        width: W,
                        height: H,
                        fixed_pose: None,
                    },
                    encoder_name: Some("libx264".into()),
                    quality: crate::output::Quality::Value(100),
                    lookahead_secs: lookahead,
                    lookahead_memory_bytes: Some(1024 * 1024),
                    ..Default::default()
                },
                crate::StitchHooks {
                    on_session: Some(Box::new(move |session, _| {
                        session.set_constrained_look(false);
                        session.set_detector(Box::new(RecordingDetector(detected)));
                        session.set_detection_interval(1);
                        Ok(())
                    })),
                    ..Default::default()
                },
                &Arc::new(AtomicBool::new(false)),
            )
            .unwrap();
            assert_eq!(result.frames_processed, TIMES.len() as u64);
            check_encoded(&path);
            let expected: Vec<_> = MARKERS
                .iter()
                .flat_map(|p| p.iter().enumerate().map(|(c, &y)| (c, y)))
                .collect();
            assert_eq!(*measurements.lock().unwrap(), expected);
        }
    }
}

struct DroppedCapture {
    source: GstreamerSource,
    inputs: [AppSrc; 2],
    start: i64,
    index: usize,
    missing: usize,
}

impl FrameSource for DroppedCapture {
    fn info(&self) -> SourceInfo {
        self.source.info()
    }
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        use gstreamer::prelude::*;
        if self.index == 3 {
            for input in &self.inputs {
                input.end_of_stream().unwrap();
            }
            return self.source.next_frame();
        }
        let time = self.start + self.index as i64 * 100_000;
        loop {
            let now = self.inputs[0].current_running_time().unwrap().useconds() as i64;
            if now >= time {
                break;
            }
            std::thread::sleep(std::time::Duration::from_micros((time - now) as u64));
        }
        for (cam, &marker) in MARKERS[self.index].iter().enumerate() {
            if !(self.index == 1 && cam == self.missing) {
                push_marker(&self.inputs[cam], marker, time as u64);
            }
        }
        let frame = self.source.next_frame()?.unwrap();
        assert_eq!(frame.pts_us, Some(self.index as i64 * 100_000));
        let timing = frame.capture.as_ref().unwrap();
        assert_eq!((timing.at_us, timing.max_age_us), (time, Some(250_000)));
        for cam in 0..2 {
            assert_eq!(
                timing.times_us[cam],
                if self.index == 1 && cam == self.missing {
                    self.start
                } else {
                    time
                }
            );
        }
        self.index += 1;
        Ok(Some(frame))
    }
}

#[test]
fn bounded_live_reuse_survives_inference_lookahead_and_encoding() {
    use gstreamer::prelude::*;
    let policy = Some((
        crate::frame_sync::Config {
            wait_us: 80_000,
            skew_us: 20_000,
            max_age_us: 250_000,
            capacity: 2,
        },
        10,
    ));
    for nv12 in [false, true] {
        for depth in [0, 4] {
            for missing in 0..2 {
                let (source, inputs) = test_source(nv12, policy);
                let exec = CpuExecutor::new(
                    calibration(),
                    ViewportSize {
                        width: W,
                        height: H,
                    },
                    vec![(W, H); 2],
                    false,
                )
                .unwrap();
                let mut session = Session::with_executor(Executor::Cpu(Box::new(exec)));
                session.set_constrained_look(false);
                let measurements = Measurements::default();
                session.set_detector(Box::new(RecordingDetector(measurements.clone())));
                session.set_lookahead(depth, usize::MAX);
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("reuse.mp4");
                let encoder = VideoEncoder::open_rendered(
                    &path,
                    W,
                    H,
                    (10, 1),
                    &EncoderConfig {
                        encoder_name: Some("libx264".into()),
                        quality: crate::output::Quality::Value(100),
                        ..Default::default()
                    },
                )
                .unwrap();
                session
                    .add_sink(Box::new(encoder), SinkOptions::threaded(1))
                    .unwrap();
                let start = inputs[0].current_running_time().unwrap().useconds() as i64;
                let mut source = DroppedCapture {
                    source,
                    inputs,
                    start,
                    index: 0,
                    missing,
                };
                assert_eq!(
                    session
                        .run(&mut source, u64::MAX, &AtomicBool::new(false), None)
                        .unwrap()
                        .frames_processed,
                    3
                );
                session.finish().unwrap();
                let expected: Vec<_> = MARKERS[..3]
                    .iter()
                    .enumerate()
                    .flat_map(|(i, m)| {
                        m.iter().enumerate().filter_map(move |(c, &y)| {
                            (!(i == 1 && c == missing)).then_some((c, y))
                        })
                    })
                    .collect();
                assert_eq!(*measurements.lock().unwrap(), expected);
                let mut decoder = VideoDecoder::open_software(&path).unwrap();
                for i in 0..3 {
                    let f = decoder.next_frame().unwrap().unwrap();
                    assert!(f.timestamp_us.abs_diff(i as i64 * 100_000) <= 1);
                    for (cam, x) in [W / 4, W * 3 / 4].into_iter().enumerate() {
                        let m = MARKERS[if i == 1 && cam == missing { 0 } else { i }][cam];
                        assert!(f.y[(H / 2 * W + x) as usize].abs_diff(m) <= 3);
                    }
                }
                assert!(decoder.next_frame().unwrap().is_none());
            }
        }
    }
}
