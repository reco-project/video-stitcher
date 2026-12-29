//! Consolidated high-signal behavioral and oracle tests for unified [`Session`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
#[cfg(all(feature = "gpu", target_os = "linux"))]
use std::time::Instant;

use super::*;
use crate::calibration::{Calibration, Framing, Lens};
use crate::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
use crate::detect::mapped_detection::MappedDetection;
use crate::detect::panner::{PanContext, Panner};
use crate::detect::tracker::{TrackState, TrackedEntity, Tracker, WorldState};
use crate::geometry::{CameraIndex, RenderPose, WorldPose};
use crate::projection::{CameraRig, Cylinder};
use crate::render::viewport::ViewportSize;
use crate::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
use crate::source::{
    CaptureTiming, FrameSet, FrameSource, Nv12Data, SourceError, SourceFrame, SourceInfo,
    StreamLayout, Yuv420pData,
};
#[cfg(feature = "gpu")]
use crate::stitch::test_support::{gpu_or_skip, tex2d};
use crate::stitch::test_support::{rp, vp};
use crate::stitch::{CpuExecutor, Executor};
use crate::telemetry::{SessionHealthStatus, SinkHealth, TelemetrySink, TelemetrySnapshot};

const W: u32 = 32;
const H: u32 = 16;

type Captured = Arc<Mutex<Vec<(Vec<u8>, (u32, u32), Option<i64>)>>>;
type ObservedTicks = Arc<Mutex<Vec<(Vec<usize>, Vec<usize>)>>>;
type DetCalls = Arc<Mutex<Vec<(usize, u8)>>>;

fn stereo_cal() -> Calibration {
    Calibration::new(
        vec![Lens::flat(W, H); 2],
        CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
        Framing::default(),
    )
}

fn cpu_session(cal: Calibration) -> Session {
    let n = cal.projection.camera_count();
    Session::with_executor(Executor::Cpu(Box::new(
        CpuExecutor::new(cal, vp(W, H), vec![(W, H); n], false).unwrap(),
    )))
}

fn stereo_session() -> Session {
    let mut s = cpu_session(stereo_cal());
    s.set_constrained_look(false);
    s
}

#[cfg(feature = "gpu")]
fn gpu_session(
    gpu: &crate::gpu::GpuContext,
    input: crate::render::renderer::InputFormat,
    output: crate::gpu::OutputFormat,
) -> Session {
    let mut s = Session::with_gpu(
        gpu.clone(),
        SessionConfig {
            calibration: stereo_cal(),
            viewport_size: vp(W, H),
            stream_layout: StreamLayout::separate(vec![(W, H); 2]),
            input_format: input,
            output_format: output,
        },
    )
    .unwrap();
    s.set_constrained_look(false);
    s
}

fn nv12_img(size: (u32, u32), v: u8) -> Nv12Data {
    let n = (size.0 * size.1) as usize;
    Nv12Data::new(size, vec![v; n], vec![128; n / 2]).unwrap()
}

fn yuv_img(size: (u32, u32), v: u8) -> Yuv420pData {
    let n = (size.0 * size.1) as usize;
    Yuv420pData {
        size,
        y: vec![v; n],
        u: vec![128; n / 4],
        v: vec![128; n / 4],
    }
}

fn yuv_frame(markers: &[u8], nv12: bool) -> FrameSet {
    if nv12 {
        FrameSet::Nv12(
            markers
                .iter()
                .map(|&v| Arc::new(nv12_img((W, H), v)))
                .collect(),
        )
    } else {
        FrameSet::Yuv420p(
            markers
                .iter()
                .map(|&v| Arc::new(yuv_img((W, H), v)))
                .collect(),
        )
    }
}

fn sf(images: FrameSet, pts_us: Option<i64>, capture: Option<CaptureTiming>) -> SourceFrame {
    SourceFrame {
        images,
        pts_us,
        capture,
    }
}

fn ct(times_us: Vec<i64>, at_us: i64, max_age_us: Option<u64>) -> CaptureTiming {
    CaptureTiming {
        times_us,
        at_us,
        max_age_us,
    }
}

fn run_all(s: &mut Session, frames: Vec<SourceFrame>) -> Result<RunResult, SessionError> {
    s.run(
        &mut TestSource::from_frames(frames),
        u64::MAX,
        &AtomicBool::new(false),
        None,
    )
}

fn attach_sink(
    s: &mut Session,
    name: &'static str,
    opts: SinkOptions,
) -> (Captured, Arc<AtomicUsize>) {
    let (sink, cap, fin) = TestSink::new(name);
    s.add_sink(Box::new(sink), opts).unwrap();
    (cap, fin)
}

fn setup_ai_probe(s: &mut Session, interval: u64, depth: usize) -> (DetCalls, ObservedTicks) {
    let (calls, obs) = (DetCalls::default(), ObservedTicks::default());
    let (panner, _) = TestPanner::new(WorldPose::default());
    s.set_detector(Box::new(TestDetector::new(calls.clone())));
    s.set_player_tracker(Box::new(ObservationProbe {
        seen: obs.clone(),
        resets: Arc::default(),
        calls: 0,
    }));
    s.set_panner(Box::new(panner));
    s.set_detection_interval(interval);
    s.set_lookahead(depth, usize::MAX);
    (calls, obs)
}

fn assert_run_completion(
    mut make: impl FnMut() -> Session,
    limit: u64,
    cancel_mid: u64,
    check_pan: bool,
) {
    for depth in [0, 4] {
        for cancel_after in [None, Some(0), Some(cancel_mid)] {
            let mut s = make();
            let pan = if check_pan {
                let (p, stats) = TestPanner::new(WorldPose::default());
                s.set_panner(Box::new(p));
                Some(stats)
            } else {
                None
            };
            s.set_lookahead(depth, usize::MAX);
            let flag = Arc::new(AtomicBool::new(cancel_after == Some(0)));
            let sig = flag.clone();
            let cb: ProgressCallback = Box::new(move |p| {
                if cancel_after == Some(p.frames_completed) {
                    sig.store(true, Ordering::Relaxed);
                }
            });
            let res = s
                .run(&mut TestSource::stereo(10), limit, &flag, Some(cb))
                .unwrap();
            let exp_c = if cancel_after.is_some() {
                RunCompletion::Cancelled
            } else {
                RunCompletion::Completed
            };
            assert_eq!(
                (res.completion, res.frames_processed),
                (exp_c, cancel_after.unwrap_or(limit))
            );
            if let Some(pan) = pan
                && cancel_after.is_none()
            {
                assert_eq!(pan.updates.load(Ordering::Relaxed), limit as usize);
                if depth > 0 {
                    assert_eq!(pan.futures.lock().unwrap()[0], depth);
                }
            }
            s.finish().unwrap();
        }
    }
}

struct TestSource {
    frames: VecDeque<SourceFrame>,
    fps: f64,
    eof_hit: Option<Arc<AtomicBool>>,
    gpu_resident: bool,
}

impl TestSource {
    fn stereo(count: usize) -> Self {
        let frames = (0..count)
            .map(|i| {
                let v = (32 + (i * 17) % 180) as u8;
                SourceFrame::untimed(yuv_frame(&[v, v.wrapping_add(30)], false))
            })
            .collect();
        Self {
            frames,
            fps: 30.0,
            eof_hit: None,
            gpu_resident: false,
        }
    }
    fn from_frames(frames: Vec<SourceFrame>) -> Self {
        Self {
            frames: frames.into(),
            fps: 30.0,
            eof_hit: None,
            gpu_resident: false,
        }
    }
}

impl FrameSource for TestSource {
    fn info(&self) -> SourceInfo {
        SourceInfo {
            layout: StreamLayout::separate(vec![(W, H); 2]),
            fps: self.fps,
            fps_rational: Some((self.fps.round().max(1.0) as i32, 1)),
            total_frames: Some(self.frames.len() as u64),
        }
    }
    fn is_gpu_resident(&self) -> bool {
        self.gpu_resident
    }
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        let next = self.frames.pop_front();
        if next.is_none()
            && let Some(flag) = &self.eof_hit
        {
            flag.store(true, Ordering::Relaxed);
        }
        Ok(next)
    }
}

struct TestSink {
    name: &'static str,
    format: PixelFormat,
    expected_dims: Option<(u32, u32)>,
    captured: Captured,
    fail_on: Option<usize>,
    cancel_on: Option<usize>,
    fail_finish: bool,
    delay: Duration,
    seen: usize,
    finish_calls: Arc<AtomicUsize>,
}

impl TestSink {
    fn new(name: &'static str) -> (Self, Captured, Arc<AtomicUsize>) {
        let (captured, finish_calls) = (Captured::default(), Arc::new(AtomicUsize::new(0)));
        let s = Self {
            name,
            format: PixelFormat::Nv12,
            expected_dims: None,
            captured: captured.clone(),
            fail_on: None,
            cancel_on: None,
            fail_finish: false,
            delay: Duration::ZERO,
            seen: 0,
            finish_calls: finish_calls.clone(),
        };
        (s, captured, finish_calls)
    }
}

impl OutputSink for TestSink {
    fn name(&self) -> &str {
        self.name
    }
    fn wants(&self) -> SinkInput {
        SinkInput::CpuBytes(self.format)
    }
    fn expected_dims(&self) -> Option<(u32, u32)> {
        self.expected_dims
    }
    fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
        assert_eq!(frame.format, self.format);
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let idx = self.seen;
        self.seen += 1;
        if self.cancel_on == Some(idx) {
            return Err(SinkError::Cancelled);
        }
        if self.fail_on == Some(idx) {
            return Err(SinkError::Consume {
                frame_index: Some(idx as u64),
                reason: "injected consume error".into(),
            });
        }
        self.captured.lock().unwrap().push((
            frame.data.to_vec(),
            (frame.width, frame.height),
            frame.pts_us,
        ));
        Ok(())
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        self.finish_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_finish {
            return Err(SinkError::Finish {
                reason: "injected finish error".into(),
            });
        }
        Ok(())
    }
}

struct TestDetector {
    calls: DetCalls,
    fail_call: Option<(usize, usize)>,
    unsupported_call: Option<(usize, usize)>,
    empty_call: Option<usize>,
    count: usize,
}

impl TestDetector {
    fn new(calls: DetCalls) -> Self {
        Self {
            calls,
            fail_call: None,
            unsupported_call: None,
            empty_call: None,
            count: 0,
        }
    }
}

impl Detector for TestDetector {
    fn name(&self) -> &'static str {
        "test-detector"
    }
    fn detect(
        &mut self,
        camera: usize,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let marker = match frame {
            DetectorFrame::Yuv(v) => v.y_plane()[0],
            _ => 255,
        };
        let call = self.count;
        self.count += 1;
        self.calls.lock().unwrap().push((camera, marker));
        if self.unsupported_call == Some((call, camera)) {
            return Err(DetectorError::UnsupportedFrameKind);
        }
        if self.fail_call == Some((call, camera)) {
            return Err(DetectorError::InferenceFailed("transient".into()));
        }
        if self.empty_call == Some(call) {
            return Ok(vec![]);
        }
        Ok(vec![Detection {
            camera,
            class_id: 0,
            confidence: 0.9,
            center_x: 0.5,
            center_y: 0.5,
            width: 0.05,
            height: 0.05,
        }])
    }
}

struct ObservationProbe {
    seen: ObservedTicks,
    resets: Arc<AtomicUsize>,
    calls: u64,
}
impl Tracker for ObservationProbe {
    fn update(
        &mut self,
        dets: &[MappedDetection],
        fresh: &[CameraIndex],
        _: f64,
    ) -> Vec<TrackedEntity> {
        self.seen
            .lock()
            .unwrap()
            .push((dets.iter().map(|d| d.camera).collect(), fresh.to_vec()));
        self.calls += 1;
        vec![TrackedEntity {
            id: 1,
            class_id: 0,
            yaw: 0.1 * self.calls as f32,
            pitch: 0.0,
            confidence: 0.9,
            state: TrackState::Tracking,
            age_frames: self.calls,
            origin: 0,
        }]
    }
    fn reset(&mut self) {
        self.resets.fetch_add(1, Ordering::Relaxed);
    }
    fn class_id(&self) -> u16 {
        0
    }
}

#[derive(Clone, Default)]
struct PannerStats {
    updates: Arc<AtomicUsize>,
    resets: Arc<AtomicUsize>,
    futures: Arc<Mutex<Vec<usize>>>,
}
struct TestPanner(WorldPose, PannerStats);
impl TestPanner {
    fn new(pose: WorldPose) -> (Self, PannerStats) {
        let stats = PannerStats::default();
        (Self(pose, stats.clone()), stats)
    }
}
impl Panner for TestPanner {
    fn decide(&mut self, _: &WorldState, _: &PanContext<'_>) -> WorldPose {
        self.1.updates.fetch_add(1, Ordering::Relaxed);
        self.1.futures.lock().unwrap().push(0);
        self.0
    }
    fn decide_with_lookahead(
        &mut self,
        _: &WorldState,
        future: &[WorldState],
        _: &PanContext<'_>,
    ) -> WorldPose {
        self.1.updates.fetch_add(1, Ordering::Relaxed);
        self.1.futures.lock().unwrap().push(future.len());
        self.0
    }
    fn reset(&mut self) {
        self.1.resets.fetch_add(1, Ordering::Relaxed);
    }
}

struct SnapshotRecorder(Arc<Mutex<Vec<TelemetrySnapshot>>>);
impl TelemetrySink for SnapshotRecorder {
    fn on_snapshot(&mut self, s: &TelemetrySnapshot) {
        self.0.lock().unwrap().push(s.clone());
    }
}

struct FilterProbe {
    resets: Arc<AtomicUsize>,
    retains: Arc<AtomicUsize>,
}
impl crate::detect::DetectionFilter for FilterProbe {
    fn retain(
        &mut self,
        _: &Calibration,
        _: &mut Vec<Detection>,
    ) -> Result<(), crate::calibration::CalibrationError> {
        self.retains.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn reset(&mut self) {
        self.resets.fetch_add(1, Ordering::Relaxed);
    }
}

struct EventRecorder {
    events: Arc<Mutex<Vec<crate::detect::pipeline_event::PipelineEvent>>>,
    fail_flush: bool,
}
impl crate::detect::pipeline_event::PipelineEventSink for EventRecorder {
    fn emit(&mut self, event: crate::detect::pipeline_event::PipelineEvent) {
        self.events.lock().unwrap().push(event);
    }
    fn flush(&mut self) -> std::io::Result<()> {
        if self.fail_flush {
            Err(std::io::Error::other("injected event flush failure"))
        } else {
            Ok(())
        }
    }
}

#[test]
fn sink_runner_fanout_error_policies_backpressure_and_validation() {
    let mut s = stereo_session();
    for (fmt, dims) in [
        (PixelFormat::Rgba8, None),
        (PixelFormat::P010, None),
        (PixelFormat::Nv12, Some((W + 16, H))),
    ] {
        let (mut bad, _, _) = TestSink::new("bad");
        (bad.format, bad.expected_dims) = (fmt, dims);
        assert!(
            s.add_sink(Box::new(bad), SinkOptions::inline_lossy())
                .is_err()
        );
    }

    let (inline_ok, inline_cap, inline_fin) = TestSink::new("inline");
    let (mut threaded_ok, threaded_cap, threaded_fin) = TestSink::new("threaded");
    threaded_ok.delay = Duration::from_millis(15);
    let (mut flaky, _, flaky_fin) = TestSink::new("flaky");
    flaky.fail_on = Some(1);
    s.set_telemetry_sink(Box::new(SnapshotRecorder(Arc::default())), 1);
    let inline_abort = SinkOptions {
        delivery: SinkDelivery::Inline,
        on_error: SinkErrorPolicy::Abort,
    };
    s.add_sink(Box::new(inline_ok), inline_abort).unwrap();
    s.add_sink(Box::new(threaded_ok), SinkOptions::threaded(1))
        .unwrap();
    s.add_sink(Box::new(flaky), SinkOptions::inline_lossy())
        .unwrap();
    for i in 0..4i64 {
        let f = yuv_frame(&[(40 + i * 20) as u8, 120], false);
        s.render_frame(&f, RenderPose::default(), Some(i * 33_333))
            .unwrap();
    }
    s.finish().unwrap();
    assert_eq!(*inline_cap.lock().unwrap(), *threaded_cap.lock().unwrap());
    assert_eq!(inline_cap.lock().unwrap().len(), 4);
    assert_eq!(
        [&inline_fin, &threaded_fin, &flaky_fin].map(|c| c.load(Ordering::Relaxed)),
        [1, 1, 1]
    );
    let snap = s.telemetry_snapshot();
    assert!(
        snap.health.status == SessionHealthStatus::Degraded && snap.health.recording_unaffected
    );
    assert!(
        snap.sinks
            .iter()
            .any(|k| k.name == "flaky" && k.health == SinkHealth::Detached)
    );
    let threaded_snap = snap
        .sinks
        .iter()
        .find(|k| k.name == "threaded")
        .expect("threaded sink telemetry");
    assert!(threaded_snap.backpressure_stalls > 0 && threaded_snap.backpressure_ms > 0.0);

    // Pre-enqueue malformed frames must be rejected without poisoning threaded delivery.
    {
        let (sink, cap, fin) = TestSink::new("strict");
        let mut runner = sinks::SinkRunner::new(Box::new(sink), SinkOptions::threaded(2), 0);
        let valid_len = (W * H * 3 / 2) as usize;
        let valid_buf = vec![77u8; valid_len];
        for bad in [
            OutputFrame {
                data: &valid_buf,
                width: W,
                height: H,
                format: PixelFormat::Rgba8,
                pts_us: Some(0),
            },
            OutputFrame {
                data: &valid_buf,
                width: W + 1,
                height: H,
                format: PixelFormat::Nv12,
                pts_us: Some(1),
            },
            OutputFrame {
                data: &valid_buf[..valid_len - 1],
                width: W,
                height: H,
                format: PixelFormat::Nv12,
                pts_us: Some(2),
            },
        ] {
            assert!(runner.deliver(bad).is_err());
        }
        assert_eq!(runner.telemetry().health, SinkHealth::Healthy);
        runner
            .deliver(OutputFrame {
                data: &valid_buf,
                width: W,
                height: H,
                format: PixelFormat::Nv12,
                pts_us: Some(99),
            })
            .unwrap();
        runner.finish().unwrap();
        let t = runner.telemetry();
        assert_eq!(
            (
                t.health,
                t.frames_consumed,
                t.frames_dropped,
                fin.load(Ordering::Relaxed)
            ),
            (SinkHealth::Finished, 1, 0, 1)
        );
        assert_eq!(cap.lock().unwrap().len(), 1);
    }

    // Inline + Abort consume error must not fabricate a failure during subsequent finish().
    {
        let mut s = stereo_session();
        let (mut failing, _, fin_fail) = TestSink::new("inline-fail");
        failing.fail_on = Some(0);
        s.add_sink(Box::new(failing), inline_abort).unwrap();
        assert!(
            s.render_frame(&yuv_frame(&[40, 80], false), RenderPose::default(), Some(0))
                .is_err()
        );
        s.finish().unwrap();
        assert_eq!(fin_fail.load(Ordering::Relaxed), 1);
        assert!(
            s.telemetry_snapshot()
                .sinks
                .iter()
                .any(|k| k.name == "inline-fail" && k.health == SinkHealth::Failed)
        );
    }

    for cancel in [false, true] {
        let mut s = stereo_session();
        let (mut failing, _, fin_fail) = TestSink::new("fail");
        if cancel {
            failing.cancel_on = Some(0);
        } else {
            failing.fail_on = Some(0);
        }
        let (second, _, fin_second) = TestSink::new("second");
        s.add_sink(Box::new(failing), SinkOptions::threaded(1))
            .unwrap();
        s.add_sink(Box::new(second), SinkOptions::inline_lossy())
            .unwrap();
        let mut err = None;
        for i in 0..8 {
            if let Err(e) = s.render_frame(
                &yuv_frame(&[80, 140], false),
                RenderPose::default(),
                Some(i * 1000),
            ) {
                err = Some(e);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let err = err.unwrap_or_else(|| s.finish().unwrap_err());
        let _ = s.finish();
        assert!(if cancel {
            matches!(err, SessionError::Sink(SinkError::Cancelled))
        } else {
            err.to_string().contains("injected consume error")
        });
        assert_eq!(
            (
                fin_fail.load(Ordering::Relaxed),
                fin_second.load(Ordering::Relaxed)
            ),
            (1, 1)
        );
    }

    let mut s = stereo_session();
    let (mut f1, _, c1) = TestSink::new("f1");
    f1.fail_finish = true;
    let (f2, _, c2) = TestSink::new("f2");
    s.add_sink(Box::new(f1), inline_abort).unwrap();
    s.add_sink(Box::new(f2), inline_abort).unwrap();
    assert!(s.finish_sinks().is_err());
    assert_eq!(
        (c1.load(Ordering::Relaxed), c2.load(Ordering::Relaxed)),
        (1, 1)
    );
}

#[test]
fn live_calibration_hotswap_rollback_reset_and_coverage_motion() {
    let mono = Calibration::new(
        vec![Lens::flat(W, H)],
        Cylinder::symmetric_deg(180.0, 90.0),
        Framing::default(),
    );
    for cal in [stereo_cal(), mono] {
        let mut s = cpu_session(cal);
        let trk_resets = Arc::new(AtomicUsize::new(0));
        let (panner, pan) = TestPanner::new(WorldPose::default());
        s.set_player_tracker(Box::new(ObservationProbe {
            seen: Arc::default(),
            resets: trk_resets.clone(),
            calls: 0,
        }));
        s.set_panner(Box::new(panner));
        let max_fov = s.prepare_coverage().unwrap();
        let before = s.calibration().clone();
        let mut invalid = before.clone();
        invalid.framing.yaw = f64::NAN;
        assert!(
            s.update_calibration(invalid.clone()).is_err()
                && s.update_calibration_preview(invalid).is_err()
        );
        assert_eq!(
            (
                s.calibration(),
                s.coverage_max_fov_degrees(),
                trk_resets.load(Ordering::Relaxed)
            ),
            (&before, Some(max_fov), 0)
        );

        let mut blend = before.clone();
        blend.metadata = Some(crate::calibration::CalibrationMetadata {
            saved_at: "2026-01-01T00:00:00Z".into(),
            software_version: "test".into(),
            lens_profile_id: None,
            source_footage: vec![],
        });
        if let Some(rig) = blend.projection.camera_rig_mut() {
            rig.blend_width_rad = 0.08;
        }
        s.update_calibration(blend).unwrap();
        assert_eq!(
            (
                trk_resets.load(Ordering::Relaxed),
                pan.resets.load(Ordering::Relaxed)
            ),
            (0, 0)
        );

        let mut geom = s.calibration().clone();
        geom.framing.yaw += 0.1;
        s.update_calibration(geom).unwrap();
        assert_eq!(
            (
                trk_resets.load(Ordering::Relaxed),
                pan.resets.load(Ordering::Relaxed)
            ),
            (1, 1)
        );
    }

    // With a DetectionFilter attached, metadata-only edits preserve tracking while blend edits reset it.
    {
        let mut s = stereo_session();
        let trk_resets = Arc::new(AtomicUsize::new(0));
        let filter_resets = Arc::new(AtomicUsize::new(0));
        let filter_retains = Arc::new(AtomicUsize::new(0));
        s.set_detector(Box::new(TestDetector::new(Arc::default())));
        s.set_player_tracker(Box::new(ObservationProbe {
            seen: Arc::default(),
            resets: trk_resets.clone(),
            calls: 0,
        }));
        s.set_detection_filter(Some(Box::new(FilterProbe {
            resets: filter_resets.clone(),
            retains: filter_retains.clone(),
        })));
        s.run_cpu_detection(&yuv_frame(&[10, 20], false), &[])
            .unwrap();
        assert_eq!(filter_retains.load(Ordering::Relaxed), 1);

        let mut meta_only = s.calibration().clone();
        meta_only.metadata = Some(crate::calibration::CalibrationMetadata {
            saved_at: "2026-01-01T00:00:00Z".into(),
            software_version: "test".into(),
            lens_profile_id: None,
            source_footage: vec![],
        });
        s.update_calibration(meta_only).unwrap();
        assert_eq!(
            (
                trk_resets.load(Ordering::Relaxed),
                filter_resets.load(Ordering::Relaxed)
            ),
            (0, 0)
        );

        let mut blend_edit = s.calibration().clone();
        blend_edit
            .projection
            .camera_rig_mut()
            .unwrap()
            .blend_width_rad = 0.09;
        s.update_calibration(blend_edit).unwrap();
        assert_eq!(
            (
                trk_resets.load(Ordering::Relaxed),
                filter_resets.load(Ordering::Relaxed)
            ),
            (1, 1)
        );
    }

    let mut s = cpu_session(stereo_cal());
    let clamped = s
        .constrain_render_pose(RenderPose::default(), rp(2.5, 1.5, 160.0))
        .unwrap();
    assert!(clamped.fov_degrees <= s.coverage_max_fov_degrees().unwrap() + 1e-3);
    assert!(s.advance_render_pose(0.0).is_err());
    assert!(
        s.constrain_render_pose(RenderPose::default(), rp(f32::NAN, 0.0, 60.0))
            .is_err()
    );
    assert!(s.coverage_motion.as_ref().unwrap().current().is_none());
    let _ = s.advance_render_pose(1.0 / 30.0).unwrap();
    assert!(s.coverage_motion.as_ref().unwrap().current().is_some());
    assert!(
        s.coverage_motion
            .as_ref()
            .unwrap()
            .clone_reset()
            .current()
            .is_none()
    );

    let before_cap = s.coverage_max_fov_degrees().unwrap();
    s.resize(W * 2, H * 2).unwrap();
    assert_eq!(s.coverage_max_fov_degrees(), Some(before_cap));
    s.resize_preview(W * 2, H * 4).unwrap();
    assert!(s.coverage_max_fov_degrees().is_none() && s.prepare_coverage().unwrap() > 0.0);
    s.resize(W * 2, H * 2).unwrap();
    assert!(s.coverage_max_fov_degrees().is_some());

    // Mixed automatic + explicit renders must keep coverage clock continuous without
    // an intervening advance_render_pose, and direct advance_pose must continue cleanly.
    let mut mix = cpu_session(stereo_cal());
    let frame = yuv_frame(&[100, 140], false);
    mix.submit_frame(&frame, 1.0 / 30.0).unwrap();
    mix.render_frame(&frame, RenderPose::default(), Some(100))
        .unwrap();
    mix.submit_frame(&frame, 1.0 / 30.0).unwrap();
    assert_eq!(mix.frame_count(), 3);
    let direct_3 = mix
        .advance_pose(WorldPose::default(), 3, 1.0 / 30.0)
        .unwrap();
    assert_eq!(
        mix.advance_pose(WorldPose::default(), 3, 1.0 / 30.0)
            .unwrap(),
        direct_3
    );
    assert!(
        mix.advance_pose(WorldPose::default(), 99, 1.0 / 30.0)
            .is_err()
    );

    // Same-frame advance_render_pose remains idempotent.
    let mut idem = cpu_session(stereo_cal());
    let p0 = idem.advance_render_pose(1.0 / 30.0).unwrap();
    assert_eq!(idem.advance_render_pose(1.0 / 30.0).unwrap(), p0);

    // Fixed-dimension sinks must reject incompatible Session::resize calls.
    let mut fixed = cpu_session(stereo_cal());
    let (mut fixed_sink, _, _) = TestSink::new("fixed");
    fixed_sink.expected_dims = Some(fixed.delivery_dims());
    fixed
        .add_sink(Box::new(fixed_sink), SinkOptions::inline_lossy())
        .unwrap();
    assert!(fixed.resize(W * 2, H * 2).is_none());
    assert!(fixed.resize(H, W).is_none());
    assert_eq!(fixed.output_dims(), (W, H));
    fixed.finish_sinks().unwrap();
    assert_eq!(fixed.resize(W * 2, H * 2), Some((W * 2, H * 2)));

    let mut broken = s.calibration().clone();
    broken.lenses.iter_mut().for_each(|l| l.cx = 1e9);
    s.update_calibration_preview(broken).unwrap();
    assert!(s.prepare_coverage().is_err() && s.prepare_coverage().is_err());
    s.update_calibration_preview(stereo_cal()).unwrap();
    assert!(s.prepare_coverage().is_ok());

    let (sink, _, _) = TestSink::new("rec");
    s.add_sink(Box::new(sink), SinkOptions::inline_lossy())
        .unwrap();
    assert!(s.resize_preview(64, 32).is_err());
    s.finish_sinks().unwrap();
    s.resize_preview(64, 32).unwrap();
    assert_eq!(s.output_dims(), (64, 32));
}

#[test]
fn unified_batch_loop_lookahead_budget_completion_and_validation() {
    assert_eq!(
        (
            compute_frame_limit(Some(10.0), Some(5), 30.0),
            compute_frame_limit(Some(2.0), None, 30.0),
            compute_frame_limit(None, None, 30.0),
        ),
        (5, 60, u64::MAX),
    );
    assert_run_completion(stereo_session, 7, 3, true);

    let (eof, flag) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let mut src = TestSource::stereo(5);
    src.eof_hit = Some(eof.clone());
    let mut s = stereo_session();
    s.set_lookahead(4, usize::MAX);
    let (sig, eof_chk) = (flag.clone(), eof.clone());
    let res = s
        .run(
            &mut src,
            u64::MAX,
            &flag,
            Some(Box::new(move |p| {
                if p.frames_completed == 4 {
                    assert!(eof_chk.load(Ordering::Relaxed));
                    sig.store(true, Ordering::Relaxed);
                }
            })),
        )
        .unwrap();
    assert_eq!(
        (res.completion, res.frames_processed),
        (RunCompletion::Cancelled, 4)
    );

    let mut s = stereo_session();
    s.set_lookahead(4, 1);
    assert!(matches!(
        s.run(&mut TestSource::stereo(4), 4, &AtomicBool::new(false), None),
        Err(SessionError::Config(_))
    ));
    s.set_lookahead(4, usize::MAX);
    assert_eq!(
        s.run(&mut TestSource::stereo(4), 4, &AtomicBool::new(false), None)
            .unwrap()
            .frames_processed,
        4
    );
    assert!(
        s.set_camera_rotations(&[0, 90]).is_ok() && s.set_camera_rotations(&[180, 270]).is_ok()
    );
    assert!(
        s.set_camera_rotations(&[45, 0]).is_err() && s.set_camera_rotations(&[0, 135]).is_err()
    );

    let mut bad_fps = TestSource::stereo(2);
    bad_fps.fps = 0.0;
    assert!(
        s.run(&mut bad_fps, 2, &AtomicBool::new(false), None)
            .is_err()
    );
    let bad_pts = vec![
        sf(yuv_frame(&[50, 50], false), Some(100), None),
        sf(yuv_frame(&[60, 60], false), Some(100), None),
    ];
    assert!(matches!(
        run_all(&mut s, bad_pts),
        Err(SessionError::Source(_))
    ));

    let packed = StreamLayout::stacked_grid(W, H, 2, 1, 2).unwrap();
    let mut stacked = Session::with_executor(Executor::Cpu(Box::new(
        CpuExecutor::new(stereo_cal(), vp(W, H), packed, false).unwrap(),
    )));
    stacked.set_detector(Box::new(TestDetector::new(Arc::default())));
    let pf = FrameSet::Yuv420p(vec![Arc::new(yuv_img((W, H * 2), 100))]);
    assert!(matches!(
        stacked.run_cpu_detection(&pf, &[]),
        Err(SessionError::Config(_))
    ));

    // CPU executor rejects GPU-resident sources.
    let mut gpu_src = TestSource::stereo(1);
    gpu_src.gpu_resident = true;
    assert!(matches!(
        stereo_session().run(&mut gpu_src, 1, &AtomicBool::new(false), None),
        Err(SessionError::Config(_))
    ));

    // Immediate-mode FrameStart timestamp precedes or equals WorldState timestamp,
    // and Session::finish() propagates event_sink.flush() failures.
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut es = stereo_session();
    setup_ai_probe(&mut es, 1, 0);
    es.set_event_sink(Box::new(EventRecorder {
        events: events.clone(),
        fail_flush: true,
    }));
    run_all(
        &mut es,
        vec![SourceFrame::untimed(yuv_frame(&[40, 80], false))],
    )
    .unwrap();
    let evs = events.lock().unwrap().clone();
    let frame_start_ts = evs.iter().find_map(|e| match e {
        crate::detect::pipeline_event::PipelineEvent::FrameStart { timestamp_ms, .. } => {
            Some(*timestamp_ms)
        }
        _ => None,
    });
    let world_ts = evs.iter().find_map(|e| match e {
        crate::detect::pipeline_event::PipelineEvent::WorldState { timestamp_ms, .. } => {
            Some(*timestamp_ms)
        }
        _ => None,
    });
    assert!(frame_start_ts.unwrap() <= world_ts.unwrap());
    let flush_err = es.finish().unwrap_err();
    assert!(matches!(
        flush_err,
        SessionError::Sink(SinkError::Finish { .. })
    ));
    assert!(flush_err.to_string().contains("event output"));
}

#[test]
fn push_and_pull_share_ai_and_explicit_pose_skips_ai() {
    let mut s = stereo_session();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let (panner, pan) = TestPanner::new(WorldPose {
        yaw: 0.25,
        pitch: 0.0,
        fov_degrees: 65.0,
    });
    s.set_detector(Box::new(TestDetector::new(calls.clone())));
    s.set_panner(Box::new(panner));
    let frame = yuv_frame(&[90, 150], false);
    s.submit_frame_at_pose(&frame, RenderPose::default())
        .unwrap();
    s.render_frame(&frame, RenderPose::default(), Some(0))
        .unwrap();
    assert!(calls.lock().unwrap().is_empty() && pan.updates.load(Ordering::Relaxed) == 0);
    let wrong = FrameSet::Nv12(vec![
        Arc::new(nv12_img((W, H), 90)),
        Arc::new(nv12_img((W * 2, H / 2), 90)),
    ]);
    assert!(
        s.submit_frame(&yuv_frame(&[90], false), 1.0 / 30.0)
            .is_err()
            && s.submit_frame(&wrong, 1.0 / 30.0).is_err()
    );
    assert!(calls.lock().unwrap().is_empty() && pan.updates.load(Ordering::Relaxed) == 0);
    s.submit_frame(&frame, 1.0 / 30.0).unwrap();
    assert_eq!(
        (
            calls.lock().unwrap().len(),
            pan.updates.load(Ordering::Relaxed)
        ),
        (2, 1)
    );
    s.clear_panner();
    assert!((s.advance_render_pose(1.0 / 30.0).unwrap().yaw - 0.25).abs() < 1e-4);
}

fn verify_reused_images(build: impl Fn(bool) -> Session) {
    let schedule = [
        ([10, 20], [100, 100]),
        ([10, 21], [100, 200]),
        ([10, 21], [100, 200]),
        ([10, 21], [100, 200]),
        ([12, 21], [300, 200]),
        ([12, 21], [300, 200]),
        ([12, 21], [300, 200]),
        ([12, 21], [300, 200]),
        ([12, 21], [300, 200]),
    ];
    for nv12 in [false, true] {
        for depth in [0, 4] {
            let mut s = build(nv12);
            let (calls, obs) = setup_ai_probe(&mut s, 3, depth);
            let frames = schedule
                .iter()
                .enumerate()
                .map(|(i, &(m, t))| {
                    sf(
                        yuv_frame(&m, nv12),
                        Some(i as i64 * 33_333),
                        Some(ct(t.to_vec(), t[0].max(t[1]), None)),
                    )
                })
                .collect();
            let res = run_all(&mut s, frames).unwrap();
            let snap = s.telemetry_snapshot();
            assert_eq!(
                (
                    res.frames_processed,
                    snap.frames_processed,
                    snap.total_detections
                ),
                (9, 9, 18)
            );
            assert_eq!(
                *calls.lock().unwrap(),
                vec![(0, 10), (1, 20), (1, 21), (0, 12)]
            );
            {
                let g = obs.lock().unwrap();
                assert_eq!(
                    (&g[0].1, &g[3].1, &g[6].1),
                    (&vec![0, 1], &vec![1], &vec![0])
                );
            }
            run_all(
                &mut s,
                vec![sf(
                    yuv_frame(&[12, 21], nv12),
                    Some(0),
                    Some(ct(vec![300, 200], 300, None)),
                )],
            )
            .unwrap();
            assert_eq!(calls.lock().unwrap().len(), 6);
        }
    }
}

#[test]
fn reused_camera_images_are_inferred_once_in_immediate_and_lookahead_sessions() {
    verify_reused_images(|_| stereo_session());
    #[cfg(feature = "gpu")]
    if let Some(gpu) = gpu_or_skip() {
        verify_reused_images(|nv12| {
            let fmt = if nv12 {
                crate::render::renderer::InputFormat::Nv12
            } else {
                crate::render::renderer::InputFormat::Yuv420p
            };
            gpu_session(&gpu, fmt, crate::gpu::OutputFormat::Rgba8Unorm)
        });
    }
}

#[test]
fn capture_identity_handles_retry_empty_results_and_invalidation() {
    let mut s = stereo_session();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut det = TestDetector::new(calls.clone());
    (det.fail_call, det.empty_call) = (Some((0, 0)), Some(2));
    s.set_detector(Box::new(det));
    let frame = yuv_frame(&[10, 20], false);
    s.run_cpu_detection(&frame, &[100, 100]).unwrap();
    assert_eq!(
        (&s.detected_capture_times, s.last_detections.len()),
        (&vec![None, Some(100)], 1)
    );
    s.fresh_cameras.clear();
    s.run_cpu_detection(&frame, &[100, 100]).unwrap();
    assert_eq!(
        (
            calls.lock().unwrap().len(),
            &s.detected_capture_times,
            &s.fresh_cameras,
            s.last_detections.len()
        ),
        (3, &vec![Some(100), Some(100)], &vec![0], 1)
    );
    s.fresh_cameras.clear();
    s.run_cpu_detection(&frame, &[100, 100]).unwrap();
    assert!(calls.lock().unwrap().len() == 3 && s.fresh_cameras.is_empty());
    s.run_cpu_detection(&frame, &[]).unwrap();
    assert_eq!(calls.lock().unwrap().len(), 5);
    assert!(s.run_cpu_detection(&frame, &[100]).is_err() && calls.lock().unwrap().len() == 5);

    let valid = ct(vec![100, 100], 100, Some(50));
    for depth in [0, 4] {
        for invalid in [
            ct(vec![100, 100], 99, Some(50)),
            ct(vec![100, 100], 151, Some(50)),
            valid.clone(),
            ct(vec![100, 100], 101, None),
            ct(vec![101], 101, Some(50)),
        ] {
            let mut s = stereo_session();
            s.set_lookahead(depth, usize::MAX);
            s.set_detection_interval(10);
            let c = Arc::new(Mutex::new(Vec::new()));
            s.set_detector(Box::new(TestDetector::new(c.clone())));
            let fs = vec![
                sf(yuv_frame(&[10, 20], false), Some(0), Some(valid.clone())),
                sf(yuv_frame(&[10, 20], false), Some(1), Some(invalid)),
            ];
            assert!(
                matches!(run_all(&mut s, fs), Err(SessionError::Source(_)))
                    && c.lock().unwrap().len() == 2
            );
        }
    }

    // UnsupportedFrameKind propagates in both immediate and lookahead runs, and retains peer camera measurements.
    for depth in [0, 4] {
        let mut s = stereo_session();
        s.set_lookahead(depth, usize::MAX);
        let mut det = TestDetector::new(Arc::default());
        det.unsupported_call = Some((0, 0));
        s.set_detector(Box::new(det));
        let err = run_all(
            &mut s,
            vec![SourceFrame::untimed(yuv_frame(&[10, 20], false))],
        )
        .unwrap_err();
        assert!(matches!(err, SessionError::Config(ref msg) if msg.contains("does not support")));
    }
    let mut s = stereo_session();
    let mut det = TestDetector::new(Arc::default());
    det.unsupported_call = Some((0, 0));
    s.set_detector(Box::new(det));
    let err = s
        .run_cpu_detection(&yuv_frame(&[10, 20], false), &[500, 500])
        .unwrap_err();
    assert!(matches!(err, SessionError::Config(ref msg) if msg.contains("does not support")));
    assert_eq!(
        (&s.detected_capture_times, s.last_detections.len()),
        (&vec![None, Some(500)], 1)
    );
}

#[test]
fn observation_expiry_uses_source_age_before_immediate_and_lookahead_tracking() {
    for depth in [0, 4] {
        for rev in [false, true] {
            let mut s = stereo_session();
            let (calls, obs) = setup_ai_probe(&mut s, 4, depth);
            let frames = [100_000, 133_333, 166_666, 233_335, 266_668]
                .into_iter()
                .enumerate()
                .map(|(i, at)| {
                    let mut t = vec![at - 100_000, at];
                    if rev {
                        t.reverse();
                    }
                    sf(
                        yuv_frame(&[10 + i as u8, 20 + i as u8], false),
                        Some(at - 100_000),
                        Some(ct(t, at, Some(100_000))),
                    )
                })
                .collect();
            run_all(&mut s, frames).unwrap();
            assert_eq!(
                *obs.lock().unwrap(),
                vec![
                    (vec![0, 1], vec![0, 1]),
                    (vec![0, 1], vec![]),
                    (vec![0, 1], vec![]),
                    (vec![usize::from(!rev)], vec![]),
                    (vec![0, 1], vec![0, 1]),
                ]
            );
            assert_eq!(calls.lock().unwrap().len(), 4);
        }
    }
}

#[test]
fn expiry_preserves_identity_and_cannot_revive_an_old_measurement() {
    let mut s = stereo_session();
    let calls = Arc::new(Mutex::new(Vec::new()));
    s.set_detector(Box::new(TestDetector::new(calls.clone())));
    let frame = yuv_frame(&[10, 20], false);
    s.run_cpu_detection(&frame, &[0, 0]).unwrap();
    let cap = ct(vec![1_000_000; 2], 1_000_000, Some(0));
    s.expire_observations(Some(&cap), 1.0 / 30.0).unwrap();
    assert!(
        s.last_detections.is_empty()
            && s.fresh_cameras.is_empty()
            && s.detected_capture_times == [Some(0), Some(0)]
    );
    s.run_cpu_detection(&frame, &[0, 0]).unwrap();
    assert!(calls.lock().unwrap().len() == 2 && s.last_detections.is_empty());
    assert!(s.expire_observations(Some(&cap), f32::NAN).is_err());
    assert!(
        s.expire_observations(
            Some(&ct(vec![1_000_000; 2], 1_000_000, Some(u64::MAX))),
            1.0
        )
        .is_err()
    );
}

#[test]
fn shared_host_images_survive_source_release_and_match_owned_delivery() {
    fn verify<T: Send + Sync + 'static>(make: impl Fn(u8) -> T, wrap: fn(Vec<Arc<T>>) -> FrameSet) {
        let [left, right] = [64, 192].map(|v| Arc::new(make(v)));
        let weak = [Arc::downgrade(&left), Arc::downgrade(&right)];
        let mut baseline = None;
        for shared in [false, true] {
            for depth in [0, 1, 8] {
                let frames: Vec<_> = (0..4)
                    .map(|_| {
                        let cams = if shared {
                            vec![left.clone(), right.clone()]
                        } else {
                            vec![Arc::new(make(64)), Arc::new(make(192))]
                        };
                        SourceFrame::untimed(wrap(cams))
                    })
                    .collect();
                let mut src = TestSource::from_frames(frames);
                let mut s = stereo_session();
                s.set_lookahead(depth, usize::MAX);
                let (cap, _) = attach_sink(&mut s, "cap", SinkOptions::threaded(1));
                assert_eq!(
                    s.run(&mut src, u64::MAX, &AtomicBool::new(false), None)
                        .unwrap()
                        .frames_processed,
                    4
                );
                drop(src);
                s.finish().unwrap();
                assert_eq!(
                    (Arc::strong_count(&left), Arc::strong_count(&right)),
                    (1, 1)
                );
                let out = cap.lock().unwrap().clone();
                if let Some(exp) = &baseline {
                    assert_eq!(&out, exp);
                } else {
                    baseline = Some(out);
                }
            }
        }
        let f = wrap(vec![left, right]);
        assert!(weak.iter().all(|w| w.upgrade().is_some()));
        drop(f);
        assert!(weak.iter().all(|w| w.upgrade().is_none()));
    }
    verify(|v| nv12_img((W, H), v), FrameSet::Nv12);
    verify(|v| yuv_img((W, H), v), FrameSet::Yuv420p);
}

fn verify_source_times(mut s: Session, count: usize, depth: usize, threaded: bool) {
    let opts = if threaded {
        SinkOptions::threaded(2)
    } else {
        SinkOptions::inline_lossy()
    };
    let (cap, _) = attach_sink(&mut s, "times", opts);
    s.set_lookahead(depth, usize::MAX);
    let pts: Vec<Option<i64>> = (0..count).map(|i| Some(i as i64 * 33_333 + 100)).collect();
    let frames = pts
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            sf(
                yuv_frame(&[(40 + i * 25) as u8, (180 - i * 20) as u8], true),
                p,
                None,
            )
        })
        .collect();
    assert_eq!(
        run_all(&mut s, frames).unwrap().frames_processed,
        count as u64
    );
    s.finish().unwrap();
    let got = cap.lock().unwrap();
    assert!(
        got.iter().map(|f| f.2).collect::<Vec<_>>() == pts
            && got.windows(2).all(|w| w[0].0 != w[1].0)
    );
}

#[test]
fn cpu_output_times_stay_with_images_across_delivery_lookahead_and_resize() {
    for threaded in [false, true] {
        for (count, depth) in [(5, 0), (5, 3), (2, 5)] {
            verify_source_times(stereo_session(), count, depth, threaded);
        }
        let mut s = stereo_session();
        let opts = if threaded {
            SinkOptions::threaded(2)
        } else {
            SinkOptions::inline_lossy()
        };
        let (c1, _) = attach_sink(&mut s, "r1", opts);
        s.render_frame(
            &yuv_frame(&[50, 100], true),
            RenderPose::default(),
            Some(10),
        )
        .unwrap();
        s.finish_sinks().unwrap();
        s.resize(W * 2, H * 2).unwrap();
        let (c2, _) = attach_sink(&mut s, "r2", opts);
        s.render_frame(
            &yuv_frame(&[120, 200], true),
            RenderPose::default(),
            Some(20),
        )
        .unwrap();
        s.finish().unwrap();
        let g2 = c2.lock().unwrap();
        assert_eq!(
            (c1.lock().unwrap()[0].1, g2[0].1, g2[0].2),
            ((W, H), (W * 2, H * 2), Some(20))
        );
    }
}

#[test]
#[cfg(all(feature = "gpu", target_os = "linux"))]
fn native_detection_dispatch_preserves_ownership_camera_order_and_capture_retries() {
    struct Probe(Arc<Mutex<Vec<usize>>>, [std::sync::Weak<()>; 2]);
    impl Detector for Probe {
        fn name(&self) -> &'static str {
            "nvmm-probe"
        }
        fn detect(
            &mut self,
            cam: usize,
            frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            let DetectorFrame::Nvmm(img) = frame else {
                panic!("expected native")
            };
            assert!(
                (img.info().width, img.info().height) == (4, 2) && self.1[cam].upgrade().is_some()
            );
            let mut g = self.0.lock().unwrap();
            g.push(cam);
            if g.len() == 1 {
                Err(DetectorError::InferenceFailed("transient".into()))
            } else {
                Ok(vec![])
            }
        }
    }
    let owners = [Arc::new(()), Arc::new(())];
    let weak = owners.each_ref().map(Arc::downgrade);
    let native = crate::source::NativeFrameSet::DmaBuf(
        owners.map(crate::source::lifetime_test_dmabuf_frame).into(),
    );
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut s = stereo_session();
    s.set_detector(Box::new(Probe(calls.clone(), weak.clone())));
    for (idx, times) in [[10, 10], [10, 10], [10, 10], [20, 20]]
        .into_iter()
        .enumerate()
    {
        // Iteration 2 has both cameras cached at capture time 10, so detector.detect() does not run.
        assert_eq!(
            s.detect_native(&native, idx as u64, true, &times).unwrap(),
            idx != 2
        );
    }
    assert_eq!(*calls.lock().unwrap(), [0, 1, 0, 0, 1]);
    assert!(weak.iter().all(|o| o.upgrade().is_some()));
    drop(native);
    assert!(weak.iter().all(|o| o.upgrade().is_none()));
}

#[test]
#[cfg(feature = "gpu")]
fn present_preview_frame_copy_and_blit_match_render_to_view_and_preserve_pts() {
    let Some(gpu) = gpu_or_skip() else { return };
    for usage in [
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    ] {
        let mut s = gpu_session(
            &gpu,
            crate::render::renderer::InputFormat::Yuv420p,
            crate::gpu::OutputFormat::Rgba8Unorm,
        );
        let (t_ref, t_pres) = (
            tex2d(&gpu, W, H, wgpu::TextureFormat::Rgba8Unorm, usage),
            tex2d(&gpu, W, H, wgpu::TextureFormat::Rgba8Unorm, usage),
        );
        let frame = s
            .prepare_preview_frame(yuv_frame(&[90, 170], false), Default::default(), &[0, 0])
            .unwrap();
        let pose = rp(0.1, -0.05, 65.0);
        s.render_to_view(&frame, pose, &t_ref.create_view(&Default::default()))
            .unwrap();
        let expected = crate::gpu::readback_rgba_sync(&gpu, &t_ref, None).unwrap();
        let (sink, cap, _) = TestSink::new("rec");
        s.add_sink(Box::new(sink), SinkOptions::inline_lossy())
            .unwrap();
        s.present_preview_frame(
            &frame,
            pose,
            &t_pres.create_view(&Default::default()),
            Some(11_111),
        )
        .unwrap();
        s.render_prepared_frame(&frame, pose, Some(22_222)).unwrap();
        s.finish_sinks().unwrap();
        assert_eq!(
            crate::gpu::readback_rgba_sync(&gpu, &t_pres, None).unwrap(),
            expected
        );
        let got = cap.lock().unwrap();
        assert_eq!(
            (got.len(), got[0].2, got[1].2),
            (2, Some(11_111), Some(22_222))
        );
        assert_eq!(got[0].0, got[1].0);
    }
}

#[test]
#[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
fn gpu_four_way_rotations_and_wgpu_nv12_quarter_turn_rejection() {
    let Some(gpu) = gpu_or_skip() else { return };
    let y: Vec<u8> = (0..H)
        .flat_map(|y| (0..W).map(move |x| (20 + x * 4 + y * 6) as u8))
        .collect();
    let plane = Arc::new(Nv12Data::new((W, H), y, vec![128; (W * H / 2) as usize]).unwrap());
    let frame = FrameSet::Nv12(vec![plane.clone(), plane]);
    let mut outputs = Vec::new();
    for rot in [0i32, 90, 180, 270] {
        let mut s = gpu_session(
            &gpu,
            crate::render::renderer::InputFormat::Nv12,
            crate::gpu::OutputFormat::Rgba8Unorm,
        );
        s.set_camera_rotations(&[rot, rot]).unwrap();
        let (sink, cap, _) = TestSink::new("rot");
        s.add_sink(Box::new(sink), SinkOptions::inline_lossy())
            .unwrap();
        s.render_frame(&frame, RenderPose::default(), None).unwrap();
        s.finish().unwrap();
        outputs.push(cap.lock().unwrap()[0].0.clone());
    }
    for i in 0..outputs.len() {
        for j in (i + 1)..outputs.len() {
            assert_ne!(outputs[i], outputs[j]);
        }
    }
    let mut s = gpu_session(
        &gpu,
        crate::render::renderer::InputFormat::Nv12,
        crate::gpu::OutputFormat::Rgba8Unorm,
    );
    s.set_detector(Box::new(TestDetector::new(Arc::default())));
    s.set_camera_rotations(&[90, 0]).unwrap();
    let mk = |w, h, fmt| {
        tex2d(&gpu, w, h, fmt, wgpu::TextureUsages::TEXTURE_BINDING)
            .create_view(&Default::default())
    };
    let views = vec![
        (
            mk(W, H, wgpu::TextureFormat::R8Unorm),
            mk(W / 2, H / 2, wgpu::TextureFormat::Rg8Unorm),
        ),
        (
            mk(W, H, wgpu::TextureFormat::R8Unorm),
            mk(W / 2, H / 2, wgpu::TextureFormat::Rg8Unorm),
        ),
    ];
    assert!(s.run_wgpu_nv12_detection(&views, &[]).is_err());
}

#[test]
fn host_session_run_preview_and_cpu_detection_apply_four_way_rotations() {
    // Non-square asymmetric 4-quadrant source (W=64, H=48): TL=Red, TR=Green, BL=Blue, BR=Yellow.
    const SW: u32 = 64;
    const SH: u32 = 48;
    const QUAD_YUV: [[u8; 3]; 4] = [[82, 90, 240], [145, 54, 34], [41, 240, 110], [210, 16, 146]];
    let quad_idx = |x: u32, y: u32| usize::from(x >= SW / 2) + 2 * usize::from(y >= SH / 2);
    let mut y = vec![0u8; (SW * SH) as usize];
    let mut uv = vec![0u8; (SW * (SH / 2)) as usize];
    for py in 0..SH {
        for px in 0..SW {
            y[(py * SW + px) as usize] = QUAD_YUV[quad_idx(px, py)][0];
        }
    }
    for cy in 0..SH / 2 {
        for cx in 0..SW / 2 {
            let q = QUAD_YUV[quad_idx(cx * 2, cy * 2)];
            uv[(cy * SW + cx * 2) as usize] = q[1];
            uv[(cy * SW + cx * 2 + 1) as usize] = q[2];
        }
    }
    let plane = Arc::new(Nv12Data::new((SW, SH), y, uv).unwrap());

    struct RotatedHostSource {
        frame: Option<FrameSet>,
        rotation: i32,
    }
    impl FrameSource for RotatedHostSource {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                layout: StreamLayout::separate(vec![(SW, SH)]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: Some(1),
            }
        }
        fn camera_rotations(&self) -> Vec<i32> {
            vec![self.rotation]
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            Ok(self.frame.take().map(|images| SourceFrame {
                images,
                pts_us: Some(0),
                capture: None,
            }))
        }
    }

    type ObservedDetections = Arc<Mutex<Vec<(u32, u32, [u8; 4])>>>;
    struct InspectDetector(ObservedDetections);
    impl Detector for InspectDetector {
        fn name(&self) -> &'static str {
            "inspect"
        }
        fn detect(
            &mut self,
            _camera: CameraIndex,
            frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            let DetectorFrame::Yuv(v) = frame else {
                return Err(DetectorError::UnsupportedFrameKind);
            };
            let (w, h) = (v.width as usize, v.height as usize);
            let y = v.y_plane();
            let ys = v.y_stride();
            let corners = [
                y[(h / 4) * ys + (w / 4)],
                y[(h / 4) * ys + (3 * w / 4)],
                y[(3 * h / 4) * ys + (w / 4)],
                y[(3 * h / 4) * ys + (3 * w / 4)],
            ];
            self.0.lock().unwrap().push((v.width, v.height, corners));
            Ok(Vec::new())
        }
    }

    let cal = Calibration::new(
        vec![Lens::flat(SW, SH)],
        crate::projection::Cylinder::symmetric_deg(120.0, 90.0),
        Framing::default(),
    );
    let layout = StreamLayout::separate(vec![(SW, SH)]);
    let vp = crate::render::viewport::ViewportSize {
        width: 64,
        height: 48,
    };
    let expected = [
        (0i32, (SW, SH), [82u8, 145, 41, 210]),
        (90, (SH, SW), [41, 82, 210, 145]),
        (180, (SW, SH), [210, 41, 145, 82]),
        (270, (SH, SW), [145, 210, 82, 41]),
    ];

    let mut cpu_runs = Vec::new();
    for (rot, exp_dims, exp_luma) in expected {
        // 1. CPU Session::run (host source with camera_rotations() = [rot]) + CPU detection.
        let mut s = Session::with_executor(Executor::Cpu(Box::new(
            CpuExecutor::new(cal.clone(), vp.clone(), layout.clone(), false).unwrap(),
        )));
        let seen = Arc::new(Mutex::new(Vec::new()));
        s.set_detector(Box::new(InspectDetector(seen.clone())));
        let (sink, cap, _) = TestSink::new("cpu");
        s.add_sink(Box::new(sink), SinkOptions::inline_lossy())
            .unwrap();
        let mut src = RotatedHostSource {
            frame: Some(FrameSet::Nv12(vec![plane.clone()])),
            rotation: rot,
        };
        s.run(&mut src, 1, &AtomicBool::new(false), None).unwrap();
        s.finish().unwrap();
        let got_det = seen.lock().unwrap().clone();
        assert_eq!(
            got_det,
            vec![(exp_dims.0, exp_dims.1, exp_luma)],
            "CPU detect at {rot}°"
        );
        let cpu_nv12 = cap.lock().unwrap()[0].0.clone();

        // Preconfigured executor passed to Session::with_executor + direct submit_frame().
        let mut pre_exec =
            CpuExecutor::new(cal.clone(), vp.clone(), layout.clone(), false).unwrap();
        pre_exec.set_camera_rotations(&[rot]).unwrap();
        let mut pre_s = Session::with_executor(Executor::Cpu(Box::new(pre_exec)));
        let pre_seen = Arc::new(Mutex::new(Vec::new()));
        pre_s.set_detector(Box::new(InspectDetector(pre_seen.clone())));
        pre_s
            .submit_frame(&FrameSet::Nv12(vec![plane.clone()]), 1.0 / 30.0)
            .unwrap();
        assert_eq!(
            pre_seen.lock().unwrap().clone(),
            vec![(exp_dims.0, exp_dims.1, exp_luma)],
            "preconfigured executor detect at {rot}°"
        );

        // 2. GPU host-upload Session::run AND host prepare_preview_frame must match CPU.
        #[cfg(feature = "gpu")]
        if let Some(gpu) = gpu_or_skip() {
            let mut gs = Session::with_gpu(
                gpu.clone(),
                SessionConfig {
                    calibration: cal.clone(),
                    viewport_size: vp.clone(),
                    stream_layout: layout.clone(),
                    input_format: crate::render::renderer::InputFormat::Nv12,
                    output_format: crate::gpu::OutputFormat::Rgba8Unorm,
                },
            )
            .unwrap();
            let (gsink, gcap, _) = TestSink::new("gpu-host");
            gs.add_sink(Box::new(gsink), SinkOptions::inline_lossy())
                .unwrap();
            let mut gsrc = RotatedHostSource {
                frame: Some(FrameSet::Nv12(vec![plane.clone()])),
                rotation: rot,
            };
            gs.run(&mut gsrc, 1, &AtomicBool::new(false), None).unwrap();
            gs.finish().unwrap();
            let gpu_nv12 = gcap.lock().unwrap()[0].0.clone();
            let max_diff = cpu_nv12
                .iter()
                .zip(&gpu_nv12)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            assert!(
                max_diff <= 10,
                "GPU host Session::run vs CPU Session::run mismatch at {rot}° (max_diff={max_diff})"
            );

            let prev = gs
                .prepare_preview_frame(
                    FrameSet::Nv12(vec![plane.clone()]),
                    crate::render::color::YuvColor::default(),
                    &[rot],
                )
                .unwrap();
            let target = tex2d(
                &gpu,
                vp.width,
                vp.height,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            );
            let view = target.create_view(&Default::default());
            gs.render_to_view(&prev, RenderPose::default(), &view)
                .unwrap();
            let prev_rgba = crate::gpu::readback_rgba_sync(&gpu, &target, None).unwrap();
            let prev_luma: [u8; 4] = [
                (vp.width / 4, vp.height / 4),
                (3 * vp.width / 4, vp.height / 4),
                (vp.width / 4, 3 * vp.height / 4),
                (3 * vp.width / 4, 3 * vp.height / 4),
            ]
            .map(|(px, py)| {
                let i = ((py * vp.width + px) * 4) as usize;
                let (r, g, b) = (
                    f64::from(prev_rgba[i]),
                    f64::from(prev_rgba[i + 1]),
                    f64::from(prev_rgba[i + 2]),
                );
                // Limited-range BT.709 Y from RGB matches source quadrant luma.
                (16.0 + (219.0 / 255.0) * (0.2126 * r + 0.7152 * g + 0.0722 * b))
                    .round()
                    .clamp(0.0, 255.0) as u8
            });
            for (q, (&actual_y, &exp_y)) in prev_luma.iter().zip(&exp_luma).enumerate() {
                assert!(
                    actual_y.abs_diff(exp_y) <= 6,
                    "host prepare_preview_frame quadrant {q} at {rot}°: got Y={actual_y}, expected {exp_y}"
                );
            }
        }

        cpu_runs.push(cpu_nv12);
    }
    for i in 0..cpu_runs.len() {
        for j in (i + 1)..cpu_runs.len() {
            assert_ne!(cpu_runs[i], cpu_runs[j]);
        }
    }
}

#[test]
#[cfg(feature = "gpu")]
fn gpu_p010_session_preserves_format_and_timestamps_through_resize_and_finish() {
    let Some(gpu) = gpu_or_skip() else { return };
    if !gpu
        .device()
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        return;
    }
    let mut s = gpu_session(
        &gpu,
        crate::render::renderer::InputFormat::Nv12,
        crate::gpu::OutputFormat::Rgb10a2Unorm,
    );
    let (mut s1, c1, _) = TestSink::new("p010");
    s1.format = PixelFormat::P010;
    s.add_sink(Box::new(s1), SinkOptions::inline_lossy())
        .unwrap();
    for (m, t) in [([70, 150], 100), ([110, 190], 200)] {
        s.render_frame(&yuv_frame(&m, true), RenderPose::default(), Some(t))
            .unwrap();
    }
    // Rejected and unchanged resizes must preserve in-flight pending timestamps/frames.
    assert!(s.resize(0, 0).is_none());
    s.resize(W, H).unwrap();
    s.finish_sinks().unwrap();
    assert_eq!(
        c1.lock().unwrap().iter().map(|f| f.2).collect::<Vec<_>>(),
        [Some(100), Some(200)]
    );

    // An actual dimension change must discard stale in-flight timestamps from the prior ring.
    let (mut s_stale, c_stale, _) = TestSink::new("p010-stale");
    s_stale.format = PixelFormat::P010;
    s.add_sink(Box::new(s_stale), SinkOptions::inline_lossy())
        .unwrap();
    for (m, t) in [([50, 120], 250), ([60, 130], 260)] {
        s.render_frame(&yuv_frame(&m, true), RenderPose::default(), Some(t))
            .unwrap();
    }
    // Note: 2 frames stay in-flight in StagingRing<3> warmup; resizing discards them instead of flushing.
    assert!(c_stale.lock().unwrap().is_empty());
    s.resize(W * 2, H * 2).unwrap();
    s.finish_sinks().unwrap();
    assert!(c_stale.lock().unwrap().is_empty());

    let (mut s2, c2, _) = TestSink::new("p010-2");
    s2.format = PixelFormat::P010;
    s.add_sink(Box::new(s2), SinkOptions::inline_lossy())
        .unwrap();
    s.render_frame(
        &yuv_frame(&[90, 130], true),
        RenderPose::default(),
        Some(300),
    )
    .unwrap();
    s.finish().unwrap();
    let g2 = c2.lock().unwrap();
    assert_eq!(g2.len(), 1);
    assert_eq!((g2[0].1, g2[0].2), ((W * 2, H * 2), Some(300)));
}

#[test]
#[cfg(feature = "gpu")]
fn first_recorded_preview_frame_uses_frame_color_matrix() {
    let Some(gpu) = gpu_or_skip() else { return };
    use crate::render::color::{YuvColor, YuvMatrix};

    let mut s = gpu_session(
        &gpu,
        crate::render::renderer::InputFormat::Yuv420p,
        crate::gpu::OutputFormat::Rgba8Unorm,
    );
    let (sink, captured, _) = TestSink::new("preview-color");
    s.add_sink(Box::new(sink), SinkOptions::inline_lossy())
        .unwrap();
    let color = YuvColor {
        matrix: YuvMatrix::Bt601,
        ..Default::default()
    };
    // In-gamut BT.601 limited-range color whose Y/U shift by ~6 code values if encoded with BT.709.
    let (in_y, in_u, in_v) = (140u8, 80u8, 185u8);
    let make_frame = || {
        FrameSet::Yuv420p(vec![
            Arc::new(crate::source::Yuv420pData {
                size: (W, H),
                y: vec![in_y; (W * H) as usize],
                u: vec![in_u; ((W / 2) * (H / 2)) as usize],
                v: vec![in_v; ((W / 2) * (H / 2)) as usize],
            }),
            Arc::new(crate::source::Yuv420pData {
                size: (W, H),
                y: vec![in_y; (W * H) as usize],
                u: vec![in_u; ((W / 2) * (H / 2)) as usize],
                v: vec![in_v; ((W / 2) * (H / 2)) as usize],
            }),
        ])
    };
    let prepared = s
        .prepare_preview_frame(make_frame(), color, &[0, 0])
        .unwrap();
    s.render_prepared_frame(&prepared, RenderPose::default(), Some(10))
        .unwrap();
    // The first frame must initialize delivery with BT.601 immediately (no mismatch left behind).
    assert!(
        !s.try_gpu()
            .unwrap()
            .delivery_matrix_differs(YuvMatrix::Bt601)
    );
    // A subsequent ordinary BT.709 render must flush BT.601 and restore BT.709 delivery
    // instead of leaking the preview matrix.
    s.render_frame(&make_frame(), RenderPose::default(), Some(20))
        .unwrap();
    assert!(
        !s.try_gpu()
            .unwrap()
            .delivery_matrix_differs(YuvMatrix::Bt709)
    );
    s.finish_sinks().unwrap();
    let frames = captured.lock().unwrap();
    assert_eq!(frames.len(), 2);
    let (dw, dh) = s.delivery_dims();
    for (idx, expected_pts) in [(0, Some(10)), (1, Some(20))] {
        assert_eq!(frames[idx].2, expected_pts);
        let nv12 = &frames[idx].0;
        let center_y = nv12[((dh / 2) * dw + dw / 2) as usize];
        let uv_base = (dw * dh) as usize + ((dh / 4) * dw + ((dw / 2) & !1)) as usize;
        let (center_u, center_v) = (nv12[uv_base], nv12[uv_base + 1]);
        assert!(
            center_y.abs_diff(in_y) <= 2
                && center_u.abs_diff(in_u) <= 2
                && center_v.abs_diff(in_v) <= 2,
            "frame {idx} color round-trip drifted: got ({center_y}, {center_u}, {center_v}), expected ({in_y}, {in_u}, {in_v})"
        );
    }
}

#[test]
#[ignore = "requires GPU; exercised by CI gpu_run_completion filter"]
#[cfg(feature = "gpu")]
fn gpu_run_completion_with_and_without_lookahead() {
    let Some(gpu) = gpu_or_skip() else { return };
    assert_run_completion(
        || {
            gpu_session(
                &gpu,
                crate::render::renderer::InputFormat::Yuv420p,
                crate::gpu::OutputFormat::Rgba8Unorm,
            )
        },
        6,
        2,
        false,
    );
}

#[test]
#[ignore = "requires GPU; exercised by CI gpu_output_times_stay_with_images filter"]
#[cfg(feature = "gpu")]
fn gpu_output_times_stay_with_images() {
    let Some(gpu) = gpu_or_skip() else { return };
    for (count, depth) in [(5, 0), (5, 3), (2, 5)] {
        verify_source_times(
            gpu_session(
                &gpu,
                crate::render::renderer::InputFormat::Nv12,
                crate::gpu::OutputFormat::Rgba8Unorm,
            ),
            count,
            depth,
            true,
        );
    }
}

#[test]
#[ignore = "requires GPU staging and readback; exercised by CI nvmm_ filter"]
#[cfg(all(feature = "gpu", target_os = "linux"))]
fn nvmm_staged_pixels_survive_capture_reuse() {
    use crate::gpu::yuv_stack_packer::{OutputTileSize, StackGridLayout, StackedAtlas};
    struct Recorder(Arc<Mutex<Vec<(u8, u8)>>>);
    impl StackedReplayGpuRecorder for Recorder {
        fn record_atlas(&mut self, a: &StackedAtlas<'_>) {
            self.0.lock().unwrap().push((a.y[0], a.y[(W * H) as usize]));
        }
    }
    let Some(gpu) = gpu_or_skip() else { return };
    let mut s = gpu_session(
        &gpu,
        crate::render::renderer::InputFormat::Nv12,
        crate::gpu::OutputFormat::Rgba8Unorm,
    );
    let usage = wgpu::TextureUsages::COPY_SRC
        | wgpu::TextureUsages::COPY_DST
        | wgpu::TextureUsages::TEXTURE_BINDING;
    let textures: [wgpu::Texture; 4] = std::array::from_fn(|i| {
        if i % 2 == 1 {
            tex2d(&gpu, W / 2, H / 2, wgpu::TextureFormat::Rg8Unorm, usage)
        } else {
            tex2d(&gpu, W, H, wgpu::TextureFormat::R8Unorm, usage)
        }
    });
    let upload = |vals: [u8; 4]| {
        for (t, v) in textures.iter().zip(vals) {
            gpu.queue().write_texture(
                t.as_image_copy(),
                &vec![v; (W * t.height()) as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(W),
                    rows_per_image: None,
                },
                t.size(),
            );
        }
    };
    s.gpu_exec()
        .create_lookahead_pool(1, &[crate::render::renderer::GpuPixelFormat::Nv12; 2])
        .unwrap();
    let mut all = Vec::new();
    for staged in [false, true] {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let (sink, cap, _) = TestSink::new("pixels");
        s.enable_gpu_stacked_replay(
            StackGridLayout::vstack(W, H, 2).unwrap(),
            OutputTileSize::unscaled(W, H),
        )
        .unwrap();
        s.set_stacked_gpu_recorder(Box::new(Recorder(recorded.clone())));
        s.add_sink(Box::new(sink), SinkOptions::inline_lossy())
            .unwrap();
        for i in 0..4u8 {
            let pts = Some([0, 33_333, 133_333, 141_667][i as usize]);
            upload([64 + i * 20, 100, 180 - i * 10, 150]);
            if staged {
                let exec = s.gpu_exec();
                let slot = exec
                    .importer
                    .stage_textures_to_pool(
                        &exec.gpu,
                        &[(&textures[0], &textures[1]), (&textures[2], &textures[3])],
                    )
                    .unwrap()
                    .unwrap();
                upload([0; 4]);
                s.current_vram_slot = Some(slot);
                s.finish_step_render(
                    None,
                    pts,
                    1.0 / 30.0,
                    Default::default(),
                    Instant::now(),
                    Instant::now(),
                    0,
                    RunPhase::Standard,
                    &mut None,
                    None,
                )
                .unwrap();
                s.gpu_exec().importer.release_staged_slot(slot);
                s.current_vram_slot = None;
            } else {
                let pose = s.advance_render_pose(1.0 / 30.0).unwrap();
                let [ly, lu, ry, ru] = textures
                    .each_ref()
                    .map(|t| t.create_view(&Default::default()));
                s.render_frame_imported_nv12(&[(&ly, &lu), (&ry, &ru)], pose, pts)
                    .unwrap();
            }
        }
        s.clear_stacked_gpu_recorder();
        s.finish().unwrap();
        assert_eq!(
            *recorded.lock().unwrap(),
            [(64, 180), (84, 170), (104, 160), (124, 150)]
        );
        all.extend(cap.lock().unwrap().iter().cloned());
    }
    assert!(all.len() == 8 && all[0].0 != all[1].0 && all[..4] == all[4..]);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_stacked_replay_applies_per_stream_orientations() {
    use crate::gpu::yuv_stack_packer::{OutputTileSize, StackGridLayout, StackedAtlas};
    let Some(gpu) = gpu_or_skip() else {
        return;
    };

    // Asymmetric quadrants on WxH (32x16): TL=40, TR=100, BL=160, BR=220.
    let mut y = vec![0u8; (W * H) as usize];
    for r in 0..H as usize {
        for c in 0..W as usize {
            y[r * W as usize + c] = match (r < (H / 2) as usize, c < (W / 2) as usize) {
                (true, true) => 40,
                (true, false) => 100,
                (false, true) => 160,
                (false, false) => 220,
            };
        }
    }
    let plane = Arc::new(
        crate::source::Nv12Data::new((W, H), y, vec![128u8; (W * H / 2) as usize]).unwrap(),
    );

    type CapturedAtlases = Arc<Mutex<Vec<(u32, u32, Vec<u8>)>>>;
    struct AtlasCapture(CapturedAtlases);
    impl StackedReplayGpuRecorder for AtlasCapture {
        fn record_atlas(&mut self, atlas: &StackedAtlas<'_>) {
            self.0
                .lock()
                .unwrap()
                .push((atlas.width, atlas.height, atlas.y.to_vec()));
        }
        fn flush(&mut self) {}
        fn finish(&mut self) {}
    }

    for (rot, (tw, th), expected) in [
        (180i32, (W, H), [220u8, 160, 100, 40]),
        (90, (H, W), [160, 40, 220, 100]),
        (270, (H, W), [100, 220, 40, 160]),
    ] {
        let mut s = gpu_session(
            &gpu,
            crate::render::renderer::InputFormat::Nv12,
            crate::gpu::OutputFormat::Rgba8Unorm,
        );
        s.set_camera_rotations(&[rot, rot]).unwrap();
        s.enable_gpu_stacked_replay(
            StackGridLayout::vstack(tw, th, 2).unwrap(),
            OutputTileSize::unscaled(tw, th),
        )
        .unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        s.set_stacked_gpu_recorder(Box::new(AtlasCapture(captured.clone())));
        s.submit_frame(
            &FrameSet::Nv12(vec![plane.clone(), plane.clone()]),
            1.0 / 30.0,
        )
        .unwrap();
        s.clear_stacked_gpu_recorder();
        s.finish().unwrap();

        let frames = captured.lock().unwrap();
        assert_eq!(frames.len(), 1, "expected 1 replay atlas at {rot}°");
        let (aw, ah, ref ay) = frames[0];
        assert_eq!((aw, ah), (tw, th * 2));
        let (w, h) = (tw as usize, th as usize);
        for tile in 0..2 {
            let y0 = tile * h;
            let sample = |r: usize, c: usize| ay[(y0 + r) * w + c];
            let got = [
                sample(h / 4, w / 4),
                sample(h / 4, 3 * w / 4),
                sample(3 * h / 4, w / 4),
                sample(3 * h / 4, 3 * w / 4),
            ];
            assert_eq!(got, expected, "GPU replay tile {tile} mismatch at {rot}°");
        }
    }
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
#[test]
fn mixed_p010_and_nv12_vram_lookahead_replay_and_wgpu_detection() {
    use crate::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
    use crate::gpu::yuv_stack_packer::{OutputTileSize, StackGridLayout, StackedAtlas};
    use crate::render::renderer::GpuPixelFormat;
    use crate::stitch::test_support::{gpu_or_skip, tex2d};

    let Some(gpu) = gpu_or_skip() else { return };
    if !gpu
        .device()
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        return;
    }

    struct AtlasRecorder(Arc<Mutex<Vec<(u8, u8)>>>);
    impl StackedReplayGpuRecorder for AtlasRecorder {
        fn record_atlas(&mut self, a: &StackedAtlas<'_>) {
            self.0.lock().unwrap().push((a.y[0], a.y[(W * H) as usize]));
        }
        fn flush(&mut self) {}
        fn finish(&mut self) {}
    }

    struct FormatInspectingDetector(
        Arc<Mutex<Vec<(usize, wgpu::TextureFormat, wgpu::TextureFormat)>>>,
    );
    impl Detector for FormatInspectingDetector {
        fn name(&self) -> &'static str {
            "format-inspector"
        }
        fn detect(
            &mut self,
            camera: usize,
            frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            let DetectorFrame::WgpuNv12 {
                y_view,
                uv_view,
                width,
                height,
                ..
            } = frame
            else {
                panic!("expected WgpuNv12 detector frame");
            };
            assert_eq!((*width, *height), (W, H));
            self.0.lock().unwrap().push((
                camera,
                y_view.texture().format(),
                uv_view.texture().format(),
            ));
            Ok(Vec::new())
        }
    }

    let usage = wgpu::TextureUsages::COPY_SRC
        | wgpu::TextureUsages::COPY_DST
        | wgpu::TextureUsages::TEXTURE_BINDING;

    for formats in [
        [GpuPixelFormat::P010, GpuPixelFormat::Nv12],
        [GpuPixelFormat::Nv12, GpuPixelFormat::P010],
    ] {
        let mut s = gpu_session(
            &gpu,
            crate::render::renderer::InputFormat::Nv12,
            crate::gpu::OutputFormat::Rgba8Unorm,
        );
        let textures: Vec<[wgpu::Texture; 2]> = formats
            .iter()
            .map(|&fmt| {
                [
                    tex2d(&gpu, W, H, fmt.y_format(), usage),
                    tex2d(&gpu, W / 2, H / 2, fmt.uv_format(), usage),
                ]
            })
            .collect();

        let upload = |cam_vals: [(u8, u8, u8); 2]| {
            for ((pair, &fmt), (y, u, v)) in textures.iter().zip(&formats).zip(cam_vals) {
                let bps = fmt.bytes_per_sample() as u32;
                let y_bytes: Vec<u8> = if fmt == GpuPixelFormat::P010 {
                    // Exact limited-range 8-bit -> 10-bit code scaling (4x << 6 = << 8).
                    (u16::from(y) << 8).to_le_bytes().repeat((W * H) as usize)
                } else {
                    vec![y; (W * H) as usize]
                };
                let uv_bytes: Vec<u8> = if fmt == GpuPixelFormat::P010 {
                    let mut pair_b = Vec::with_capacity(4);
                    pair_b.extend_from_slice(&(u16::from(u) << 8).to_le_bytes());
                    pair_b.extend_from_slice(&(u16::from(v) << 8).to_le_bytes());
                    pair_b.repeat((W * H / 4) as usize)
                } else {
                    [u, v].repeat((W * H / 4) as usize)
                };
                gpu.queue().write_texture(
                    pair[0].as_image_copy(),
                    &y_bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(W * bps),
                        rows_per_image: None,
                    },
                    pair[0].size(),
                );
                gpu.queue().write_texture(
                    pair[1].as_image_copy(),
                    &uv_bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(W * bps),
                        rows_per_image: None,
                    },
                    pair[1].size(),
                );
            }
        };

        s.gpu_exec().create_lookahead_pool(1, &formats).unwrap();
        let swapped = [formats[1], formats[0]];
        assert!(
            s.gpu_exec_ref()
                .importer
                .validate_lookahead_pool(&[(W, H); 2], 1, &swapped)
                .is_err()
        );
        // Staging textures in the wrong camera format order must error cleanly without leaking slots.
        assert!(
            s.gpu_exec()
                .importer
                .stage_textures_to_pool(
                    &gpu,
                    &[
                        (&textures[1][0], &textures[1][1]),
                        (&textures[0][0], &textures[0][1]),
                    ],
                )
                .is_err()
        );

        let detected = Arc::new(Mutex::new(Vec::new()));
        s.set_detector(Box::new(FormatInspectingDetector(detected.clone())));

        let mut outputs = Vec::new();
        for staged in [false, true] {
            let recorded = Arc::new(Mutex::new(Vec::new()));
            let (sink, cap, _) = TestSink::new("mixed_vram");
            s.enable_gpu_stacked_replay(
                StackGridLayout::vstack(W, H, 2).unwrap(),
                OutputTileSize::unscaled(W, H),
            )
            .unwrap();
            s.set_stacked_gpu_recorder(Box::new(AtlasRecorder(recorded.clone())));
            s.add_sink(Box::new(sink), SinkOptions::inline_lossy())
                .unwrap();

            for i in 0..3u8 {
                let pts = Some(i64::from(i) * 33_333);
                let cam0 = (64 + i * 24, 96, 176);
                let cam1 = (180 - i * 16, 168, 104);
                upload([cam0, cam1]);
                if staged {
                    let exec = s.gpu_exec();
                    let slot = exec
                        .importer
                        .stage_textures_to_pool(
                            &exec.gpu,
                            &[
                                (&textures[0][0], &textures[0][1]),
                                (&textures[1][0], &textures[1][1]),
                            ],
                        )
                        .unwrap()
                        .unwrap();
                    // Overwrite source textures to verify staged isolation.
                    upload([(16, 128, 128), (16, 128, 128)]);
                    let [[ly, lu], [ry, ru]] =
                        s.gpu_exec_ref().importer.staged_stereo_views(slot).unwrap();
                    s.run_wgpu_nv12_detection(&[(ly, lu), (ry, ru)], &[])
                        .unwrap();
                    s.current_vram_slot = Some(slot);
                    s.finish_step_render(
                        None,
                        pts,
                        1.0 / 30.0,
                        Default::default(),
                        Instant::now(),
                        Instant::now(),
                        0,
                        RunPhase::Standard,
                        &mut None,
                        None,
                    )
                    .unwrap();
                    s.gpu_exec().importer.release_staged_slot(slot);
                    s.current_vram_slot = None;
                } else {
                    let pose = s.advance_render_pose(1.0 / 30.0).unwrap();
                    let ly = textures[0][0].create_view(&Default::default());
                    let lu = textures[0][1].create_view(&Default::default());
                    let ry = textures[1][0].create_view(&Default::default());
                    let ru = textures[1][1].create_view(&Default::default());
                    s.render_frame_imported_nv12(&[(&ly, &lu), (&ry, &ru)], pose, pts)
                        .unwrap();
                }
            }
            s.clear_stacked_gpu_recorder();
            s.finish().unwrap();
            assert_eq!(
                *recorded.lock().unwrap(),
                [(64, 180), (88, 164), (112, 148)]
            );
            outputs.push(cap.lock().unwrap().clone());
        }
        assert_eq!(outputs[0].len(), 3);
        assert_eq!(outputs[0], outputs[1]);
        let seen = detected.lock().unwrap();
        assert_eq!(seen.len(), 6);
        for pair in seen.chunks_exact(2) {
            assert_eq!(pair[0], (0, formats[0].y_format(), formats[0].uv_format()));
            assert_eq!(pair[1], (1, formats[1].y_format(), formats[1].uv_format()));
        }
    }
}

#[test]
fn preconfigured_cpu_color_and_gpu_mid_recording_tonemap_switch_preserve_delivery() {
    use crate::render::color::{YuvColor, YuvMatrix};

    let bt601 = YuvColor {
        matrix: YuvMatrix::Bt601,
        ..Default::default()
    };
    let img = Arc::new(Yuv420pData {
        size: (W, H),
        y: vec![150; (W * H) as usize],
        u: vec![64; (W * H / 4) as usize],
        v: vec![200; (W * H / 4) as usize],
    });
    let colored = FrameSet::Yuv420p(vec![img.clone(), img]);

    // Preconfigured CPU executor preserves its delivery matrix when wrapped in Session.
    let mut cpu_pre = CpuExecutor::new(stereo_cal(), vp(W, H), vec![(W, H); 2], false).unwrap();
    cpu_pre.set_source_color(bt601);
    let mut s_pre = Session::with_executor(Executor::Cpu(Box::new(cpu_pre)));
    s_pre.set_constrained_look(false);
    let (sink_pre, cap_pre, _) = TestSink::new("pre");
    s_pre
        .add_sink(Box::new(sink_pre), SinkOptions::inline_lossy())
        .unwrap();
    s_pre
        .render_frame(&colored, RenderPose::default(), Some(0))
        .unwrap();
    s_pre.finish().unwrap();

    let mut s_post = stereo_session();
    s_post.set_source_color(bt601);
    let (sink_post, cap_post, _) = TestSink::new("post");
    s_post
        .add_sink(Box::new(sink_post), SinkOptions::inline_lossy())
        .unwrap();
    s_post
        .render_frame(&colored, RenderPose::default(), Some(0))
        .unwrap();
    s_post.finish().unwrap();
    assert_eq!(cap_pre.lock().unwrap()[0].0, cap_post.lock().unwrap()[0].0);

    // Switching tone-map mode mid-recording on GPU must flush queued frames, not drop them.
    #[cfg(feature = "gpu")]
    if let Some(gpu) = gpu_or_skip() {
        use crate::render::color::{
            ColorPrimaries, ColorTransfer, OutputColorMode, ToneMapOperator,
        };
        let mut s = gpu_session(
            &gpu,
            crate::render::renderer::InputFormat::Yuv420p,
            crate::gpu::OutputFormat::Rgba8Unorm,
        );
        let hlg = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            transfer: ColorTransfer::Hlg,
            primaries: ColorPrimaries::Bt2020,
            ..Default::default()
        };
        s.set_source_color(hlg);
        let (sink, cap, _) = TestSink::new("gpu_switch");
        s.add_sink(Box::new(sink), SinkOptions::inline_lossy())
            .unwrap();
        s.render_frame(&colored, RenderPose::default(), Some(0))
            .unwrap();
        s.render_frame(&colored, RenderPose::default(), Some(1))
            .unwrap();
        s.set_output_color_mode(OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390));
        s.render_frame(&colored, RenderPose::default(), Some(2))
            .unwrap();
        s.render_frame(&colored, RenderPose::default(), Some(3))
            .unwrap();
        s.finish().unwrap();
        let pts: Vec<Option<i64>> = cap.lock().unwrap().iter().map(|f| f.2).collect();
        assert_eq!(pts, vec![Some(0), Some(1), Some(2), Some(3)]);
    }
}

#[test]
fn cpu_render_frame_reuses_full_sized_nv12_pool_buffer() {
    struct PtrSink(Arc<Mutex<Vec<(usize, usize)>>>);
    impl OutputSink for PtrSink {
        fn name(&self) -> &str {
            "ptr-sink"
        }
        fn wants(&self) -> crate::sink::SinkInput {
            crate::sink::SinkInput::CpuBytes(crate::sink::PixelFormat::Nv12)
        }
        fn consume(&mut self, frame: crate::sink::OutputFrame<'_>) -> Result<(), SinkError> {
            self.0
                .lock()
                .unwrap()
                .push((frame.data.as_ptr() as usize, frame.data.len()));
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let mut session = stereo_session();
    let (dw, dh) = session.delivery_dims();
    let expected_len = crate::sink::DeliveryFormat::Nv12
        .frame_bytes(dw, dh)
        .unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    session
        .add_sink(
            Box::new(PtrSink(Arc::clone(&seen))),
            SinkOptions::inline_lossy(),
        )
        .unwrap();
    let img = Arc::new(Yuv420pData {
        size: (W, H),
        y: vec![120; (W * H) as usize],
        u: vec![128; (W * H / 4) as usize],
        v: vec![128; (W * H / 4) as usize],
    });
    let frame = FrameSet::Yuv420p(vec![img.clone(), img]);
    session
        .render_frame(&frame, RenderPose::default(), Some(0))
        .unwrap();
    session
        .render_frame(&frame, RenderPose::default(), Some(1))
        .unwrap();
    session.finish().unwrap();

    let recorded = seen.lock().unwrap();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0], (recorded[1].0, expected_len));
    let mut recycled = session.delivery_pool.checkout(expected_len);
    assert_eq!(recycled.as_ptr() as usize, recorded[0].0);
    assert_eq!(recycled.len(), expected_len);
    // Matching-size checkout preserves the recycled payload without truncating or re-zeroing.
    assert!(recycled.iter().any(|&b| b != 0));
    recycled.fill(0xA5);
    session.delivery_pool.recycle(recycled);

    let reused = session.delivery_pool.checkout(expected_len);
    assert_eq!(reused.as_ptr() as usize, recorded[0].0);
    assert_eq!(reused.len(), expected_len);
    assert!(reused.iter().all(|&b| b == 0xA5));

    // Contrast with `checkout(0)`, which truncates the buffer and forces a full re-zero on resize.
    session.delivery_pool.recycle(reused);
    let truncated = session.delivery_pool.checkout(0);
    assert!(truncated.is_empty());
}

#[test]
fn lookahead_borrows_future_world_states_in_order_without_cloning() {
    use crate::detect::tracker::{TrackState, TrackedEntity, Tracker};

    struct SeqTracker {
        next_id: u64,
        ptrs: Arc<Mutex<Vec<usize>>>,
    }
    impl Tracker for SeqTracker {
        fn update(
            &mut self,
            _: &[crate::detect::mapped_detection::MappedDetection],
            _: &[crate::geometry::CameraIndex],
            _: f64,
        ) -> Vec<TrackedEntity> {
            let id = self.next_id;
            self.next_id += 1;
            let players = vec![TrackedEntity {
                id,
                class_id: 0,
                yaw: id as f32 * 0.01,
                pitch: 0.0,
                confidence: 0.9,
                state: TrackState::Tracking,
                age_frames: 1,
                origin: 0,
            }];
            self.ptrs.lock().unwrap().push(players.as_ptr() as usize);
            players
        }
        fn reset(&mut self) {}
        fn class_id(&self) -> u16 {
            0
        }
    }

    type ObservedWindows = Arc<Mutex<Vec<(u64, Vec<u64>)>>>;

    struct InspectPanner {
        expected_ptrs: Arc<Mutex<Vec<usize>>>,
        seen: ObservedWindows,
    }
    impl Panner for InspectPanner {
        fn decide(&mut self, world: &WorldState, _: &PanContext<'_>) -> WorldPose {
            self.seen
                .lock()
                .unwrap()
                .push((world.players[0].id, Vec::new()));
            WorldPose::default()
        }
        fn decide_with_lookahead(
            &mut self,
            world: &WorldState,
            future: &[WorldState],
            _: &PanContext<'_>,
        ) -> WorldPose {
            let ptrs = self.expected_ptrs.lock().unwrap();
            let cur_id = world.players[0].id;
            assert_eq!(
                world.players.as_ptr() as usize,
                ptrs[cur_id as usize],
                "current WorldState players Vec must not be cloned"
            );
            let mut fut_ids = Vec::with_capacity(future.len());
            for f in future {
                let fid = f.players[0].id;
                assert_eq!(
                    f.players.as_ptr() as usize,
                    ptrs[fid as usize],
                    "future WorldState players Vec for frame {fid} was cloned instead of borrowed"
                );
                fut_ids.push(fid);
            }
            self.seen.lock().unwrap().push((cur_id, fut_ids));
            WorldPose::default()
        }
        fn reset(&mut self) {}
    }

    const LOOKAHEAD: usize = 4;
    const TOTAL: usize = 25; // Exceeds 2*(LOOKAHEAD+1) to force multiple VecDeque wraparounds.
    let ptrs = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut s = stereo_session();
    s.set_player_tracker(Box::new(SeqTracker {
        next_id: 0,
        ptrs: Arc::clone(&ptrs),
    }));
    s.set_panner(Box::new(InspectPanner {
        expected_ptrs: Arc::clone(&ptrs),
        seen: Arc::clone(&seen),
    }));
    s.set_lookahead(LOOKAHEAD, 64 * 1024 * 1024);

    let frames = (0..TOTAL)
        .map(|i| sf(yuv_frame(&[40 + i as u8, 120], false), None, None))
        .collect();
    let res = run_all(&mut s, frames).unwrap();
    assert_eq!(res.frames_processed, TOTAL as u64);

    let observed = seen.lock().unwrap();
    assert_eq!(observed.len(), TOTAL);
    for (idx, (cur, futs)) in observed.iter().enumerate() {
        assert_eq!(*cur, idx as u64);
        let expected_end = (idx + 1 + LOOKAHEAD).min(TOTAL);
        let expected_futs: Vec<u64> = ((idx + 1) as u64..expected_end as u64).collect();
        assert_eq!(*futs, expected_futs, "frame {idx} future window mismatch");
    }
}

#[test]
fn session_reuse_resets_source_liveness_and_paced_sink_excludes_sleep_from_worker_ms() {
    struct LiveToggleSource {
        inner: TestSource,
        live: bool,
    }
    impl FrameSource for LiveToggleSource {
        fn info(&self) -> SourceInfo {
            self.inner.info()
        }
        fn is_live(&self) -> bool {
            self.live
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            self.inner.next_frame()
        }
        fn is_exhausted(&self) -> bool {
            self.inner.is_exhausted()
        }
    }

    struct PacedSink {
        sleep: Duration,
        pacing: crate::sink::PacingTracker,
    }
    impl OutputSink for PacedSink {
        fn name(&self) -> &str {
            "paced"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn pacing_tracker(&self) -> Option<crate::sink::PacingTracker> {
            Some(self.pacing.clone())
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            let _sleep = self.pacing.begin_sleep();
            std::thread::sleep(self.sleep);
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let mut s = stereo_session();
    let stop = AtomicBool::new(false);

    // Run 1: live source enables per-run real-time deadline enforcement.
    let mut live_src = LiveToggleSource {
        inner: TestSource::from_frames(vec![sf(yuv_frame(&[80, 120], false), None, None)]),
        live: true,
    };
    s.run(&mut live_src, u64::MAX, &stop, None).unwrap();
    assert!(s.telemetry_snapshot().realtime_deadline);

    // Run 2: reusing the same session with an offline source clears source_live.
    let mut offline_src = LiveToggleSource {
        inner: TestSource::from_frames(vec![sf(yuv_frame(&[80, 120], false), None, None)]),
        live: false,
    };
    s.run(&mut offline_src, u64::MAX, &stop, None).unwrap();
    assert!(!s.telemetry_snapshot().realtime_deadline);

    // Run 3: explicit streaming deadline + paced sink subtracts intentional sleep from worker ms
    // so a 25 ms pacing sleep at 60 Hz (16.67 ms period) does NOT trigger Degraded + Sink.
    let mut s2 = stereo_session();
    s2.telemetry_mut().set_realtime_deadline(true);
    s2.add_sink(
        Box::new(PacedSink {
            sleep: Duration::from_millis(25),
            pacing: crate::sink::PacingTracker::new(),
        }),
        SinkOptions::threaded(2),
    )
    .unwrap();
    let mut paced_src = TestSource::from_frames(
        (0..4)
            .map(|_| sf(yuv_frame(&[80, 120], false), None, None))
            .collect(),
    );
    paced_src.fps = 60.0;
    s2.run(&mut paced_src, u64::MAX, &stop, None).unwrap();
    let snap = s2.telemetry_snapshot();
    assert!(snap.realtime_deadline);
    assert!(
        snap.avg_encode_worker_ms < 5.0,
        "intentional pacing sleep leaked into avg_encode_worker_ms: {}",
        snap.avg_encode_worker_ms
    );
    assert_eq!(snap.health.status, SessionHealthStatus::Healthy);
    assert_eq!(snap.health.deadline_misses, 0);

    // Run 4: inline paced sink sleeping 35 ms to pace a 30 fps stream (33.3 ms period)
    // records pacing_wait separately so total active time has 0 false misses and stays Healthy.
    let mut s_inline = stereo_session();
    s_inline.telemetry_mut().set_realtime_deadline(true);
    s_inline
        .add_sink(
            Box::new(PacedSink {
                sleep: Duration::from_millis(35),
                pacing: crate::sink::PacingTracker::new(),
            }),
            SinkOptions::inline_lossy(),
        )
        .unwrap();
    let mut inline_src = TestSource::from_frames(
        (0..3)
            .map(|_| sf(yuv_frame(&[80, 120], false), None, None))
            .collect(),
    );
    inline_src.fps = 30.0;
    s_inline
        .run(&mut inline_src, u64::MAX, &stop, None)
        .unwrap();
    let inline_snap = s_inline.telemetry_snapshot();
    assert_eq!(inline_snap.health.status, SessionHealthStatus::Healthy);
    assert_eq!(inline_snap.health.deadline_misses, 0);
    assert_eq!(inline_snap.deadline_miss_pct, 0.0);

    // Run 5: paced sink alongside a stalled unpaced threaded sink must NOT hide the unpaced
    // sink's backpressure or Sink bottleneck.
    struct SlowUnpacedSink {
        sleep: Duration,
    }
    impl OutputSink for SlowUnpacedSink {
        fn name(&self) -> &str {
            "slow_unpaced"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            std::thread::sleep(self.sleep);
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }
    let mut s_mixed = stereo_session();
    s_mixed.telemetry_mut().set_realtime_deadline(true);
    s_mixed
        .add_sink(
            Box::new(PacedSink {
                sleep: Duration::from_millis(5),
                pacing: crate::sink::PacingTracker::new(),
            }),
            SinkOptions::threaded(1),
        )
        .unwrap();
    s_mixed
        .add_sink(
            Box::new(SlowUnpacedSink {
                sleep: Duration::from_millis(30),
            }),
            SinkOptions::threaded(1),
        )
        .unwrap();
    let mut mixed_src = TestSource::from_frames(
        (0..5)
            .map(|_| sf(yuv_frame(&[80, 120], false), None, None))
            .collect(),
    );
    mixed_src.fps = 60.0;
    s_mixed.run(&mut mixed_src, u64::MAX, &stop, None).unwrap();
    let mixed_snap = s_mixed.telemetry_snapshot();
    assert_eq!(mixed_snap.health.status, SessionHealthStatus::Degraded);
    assert_eq!(
        mixed_snap.bottleneck,
        crate::telemetry::PipelineBottleneck::Sink
    );
    assert!(
        mixed_snap.backpressure_stalls > 0,
        "expected unpaced threaded sink backpressure stalls to remain visible"
    );
    assert!(
        mixed_snap.avg_sink_wait_ms > 0.0,
        "expected unpaced sink_wait to remain visible alongside a paced sink"
    );

    // Run 6: switching 30 -> 60 fps with an active threaded sink resets rolling sink encode
    // windows so prior 20 ms samples do not degrade the 60 fps run (immediately or on new frames).
    struct AdjustableUnpacedSink {
        sleep_ms: Arc<std::sync::atomic::AtomicU64>,
    }
    impl OutputSink for AdjustableUnpacedSink {
        fn name(&self) -> &str {
            "adjustable"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            let ms = self.sleep_ms.load(Ordering::Relaxed);
            if ms > 0 {
                std::thread::sleep(Duration::from_millis(ms));
            }
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }
    let sink_sleep_ms = Arc::new(std::sync::atomic::AtomicU64::new(20));
    let mut s_reuse = stereo_session();
    s_reuse
        .add_sink(
            Box::new(AdjustableUnpacedSink {
                sleep_ms: Arc::clone(&sink_sleep_ms),
            }),
            SinkOptions::threaded(2),
        )
        .unwrap();
    let mut slow_live_30 = LiveToggleSource {
        inner: {
            let mut ts = TestSource::from_frames(
                (0..3)
                    .map(|_| sf(yuv_frame(&[80, 120], false), None, None))
                    .collect(),
            );
            ts.fps = 30.0;
            ts
        },
        live: true,
    };
    s_reuse
        .run(&mut slow_live_30, u64::MAX, &stop, None)
        .unwrap();
    // Wait briefly so the threaded worker completes its 3rd 20 ms frame before sampling.
    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while s_reuse.telemetry_snapshot().sinks[0].frames_consumed < 3 {
        assert!(Instant::now() < wait_deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    let snap_30 = s_reuse.telemetry_snapshot();
    assert_eq!(snap_30.health.status, SessionHealthStatus::Healthy);
    assert!(
        snap_30.avg_encode_worker_ms >= 15.0,
        "expected ~20 ms rolling encode worker average, got {}",
        snap_30.avg_encode_worker_ms
    );
    // Switching nominal FPS 30 -> 60 clears rolling encode averages on the still-active sink
    // instead of immediately degrading on the previous 20 ms window.
    s_reuse.set_nominal_fps(60.0);
    let snap_after_60 = s_reuse.telemetry_snapshot();
    assert_eq!(snap_after_60.health.status, SessionHealthStatus::Healthy);
    assert_eq!(snap_after_60.avg_encode_worker_ms, 0.0);
    assert_eq!(snap_after_60.frames_processed, 3);
    // Subsequent fast frames at 60 fps stay Healthy (prior 20 ms samples did not leak into average).
    sink_sleep_ms.store(0, Ordering::Relaxed);
    let mut fast_live_60_reuse = LiveToggleSource {
        inner: {
            let mut ts = TestSource::from_frames(
                (0..3)
                    .map(|_| sf(yuv_frame(&[80, 120], false), None, None))
                    .collect(),
            );
            ts.fps = 60.0;
            ts
        },
        live: true,
    };
    s_reuse
        .run(&mut fast_live_60_reuse, u64::MAX, &stop, None)
        .unwrap();
    s_reuse.finish_sinks().unwrap();
    let snap_60_done = s_reuse.telemetry_snapshot();
    assert_eq!(snap_60_done.health.status, SessionHealthStatus::Healthy);
    assert!(
        snap_60_done.avg_encode_worker_ms < 5.0,
        "stale 20 ms samples leaked into 60 fps encode average: {}",
        snap_60_done.avg_encode_worker_ms
    );
    assert_eq!(snap_60_done.frames_processed, 6);

    // Reusing a session from an offline run with deadline misses into a clean live run starts
    // with a fresh live rolling health window while preserving cumulative deadline_misses.
    let mut s_off_live = stereo_session();
    s_off_live
        .add_sink(
            Box::new(SlowUnpacedSink {
                sleep: Duration::from_millis(25),
            }),
            SinkOptions::inline_lossy(),
        )
        .unwrap();
    let mut off_60 = LiveToggleSource {
        inner: {
            let mut ts = TestSource::from_frames(
                (0..2)
                    .map(|_| sf(yuv_frame(&[80, 120], false), None, None))
                    .collect(),
            );
            ts.fps = 60.0;
            ts
        },
        live: false,
    };
    s_off_live.run(&mut off_60, u64::MAX, &stop, None).unwrap();
    s_off_live.finish_sinks().unwrap();
    let off_snap = s_off_live.telemetry_snapshot();
    assert_eq!(off_snap.health.status, SessionHealthStatus::Healthy);
    assert_eq!(off_snap.health.deadline_misses, 2);

    let mut fast_live_60 = LiveToggleSource {
        inner: {
            let mut ts = TestSource::from_frames(
                (0..2)
                    .map(|_| sf(yuv_frame(&[80, 120], false), None, None))
                    .collect(),
            );
            ts.fps = 60.0;
            ts
        },
        live: true,
    };
    s_off_live
        .run(&mut fast_live_60, u64::MAX, &stop, None)
        .unwrap();
    let live_snap = s_off_live.telemetry_snapshot();
    assert!(live_snap.realtime_deadline);
    assert_eq!(live_snap.health.status, SessionHealthStatus::Healthy);
    assert_eq!(live_snap.deadline_miss_pct, 0.0);
    assert_eq!(live_snap.health.deadline_misses, 2);
}

#[test]
fn paced_threaded_sink_reports_real_stall_without_masking_backpressure() {
    use std::sync::mpsc;

    struct ConfigurablePacingSink {
        encode_sleep: Duration,
        pacing_sleep: Duration,
        pacing: crate::sink::PacingTracker,
        pacing_entered_tx: Option<mpsc::Sender<()>>,
    }
    impl OutputSink for ConfigurablePacingSink {
        fn name(&self) -> &str {
            "paced_net"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn pacing_tracker(&self) -> Option<crate::sink::PacingTracker> {
            Some(self.pacing.clone())
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            if !self.encode_sleep.is_zero() {
                std::thread::sleep(self.encode_sleep);
            }
            if !self.pacing_sleep.is_zero() {
                let _sleep = self.pacing.begin_sleep();
                if let Some(tx) = self.pacing_entered_tx.take() {
                    let _ = tx.send(());
                }
                std::thread::sleep(self.pacing_sleep);
            }
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let stop = AtomicBool::new(false);

    // (a) A paced network sink that actually stalls 100 ms in encoding with zero pacing sleep
    //     must record real sink_wait, backpressure_stalls, Degraded health, and Sink bottleneck.
    let mut stalled = stereo_session();
    stalled.telemetry_mut().set_realtime_deadline(true);
    stalled
        .add_sink(
            Box::new(ConfigurablePacingSink {
                encode_sleep: Duration::from_millis(100),
                pacing_sleep: Duration::ZERO,
                pacing: crate::sink::PacingTracker::new(),
                pacing_entered_tx: None,
            }),
            SinkOptions::threaded(1),
        )
        .unwrap();
    let mut src_a = TestSource::from_frames(
        (0..4)
            .map(|_| sf(yuv_frame(&[80, 120], false), None, None))
            .collect(),
    );
    src_a.fps = 60.0;
    stalled.run(&mut src_a, u64::MAX, &stop, None).unwrap();
    stalled.finish_sinks().unwrap();
    let snap_a = stalled.telemetry_snapshot();
    assert_eq!(snap_a.health.status, SessionHealthStatus::Degraded);
    assert_eq!(
        snap_a.bottleneck,
        crate::telemetry::PipelineBottleneck::Sink
    );
    assert!(
        snap_a.backpressure_stalls > 0,
        "100 ms encoder stall with zero pacing sleep must record backpressure_stalls"
    );
    assert!(
        snap_a.avg_sink_wait_ms > 20.0,
        "100 ms encoder stall must record real avg_sink_wait_ms, got {}",
        snap_a.avg_sink_wait_ms
    );

    // (b) Deterministically wait until the worker has popped frame 0 and entered its 25 ms
    //     pacing sleep before filling the depth-1 queue with frames 1 and 2, so frame 2 is
    //     guaranteed to block strictly during actual pacing sleep.
    let (entered_tx, entered_rx) = mpsc::channel();
    let mut paced = stereo_session();
    paced.set_nominal_fps(60.0);
    paced.telemetry_mut().set_realtime_deadline(true);
    paced
        .add_sink(
            Box::new(ConfigurablePacingSink {
                encode_sleep: Duration::ZERO,
                pacing_sleep: Duration::from_millis(25),
                pacing: crate::sink::PacingTracker::new(),
                pacing_entered_tx: Some(entered_tx),
            }),
            SinkOptions::threaded(1),
        )
        .unwrap();
    let frame = yuv_frame(&[80, 120], false);
    paced
        .render_frame(&frame, RenderPose::default(), Some(0))
        .unwrap();
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("worker should enter frame 0 pacing sleep");
    // Frame 1 fills the depth-1 channel; frame 2 blocks until frame 0's 25 ms pacing sleep ends.
    paced
        .render_frame(&frame, RenderPose::default(), Some(16_667))
        .unwrap();
    paced
        .render_frame(&frame, RenderPose::default(), Some(33_333))
        .unwrap();
    paced.finish_sinks().unwrap();
    let snap_b = paced.telemetry_snapshot();
    assert_eq!(snap_b.health.status, SessionHealthStatus::Healthy);
    assert_eq!(snap_b.health.deadline_misses, 0);
    assert_ne!(
        snap_b.bottleneck,
        crate::telemetry::PipelineBottleneck::Sink
    );
    assert!(
        snap_b.backpressure_ms < 5.0,
        "25 ms pacing sleep must be excluded from backpressure_ms (only tiny return/mutex glue remains), got {}",
        snap_b.backpressure_ms
    );
    assert!(
        snap_b.avg_sink_wait_ms < 2.0,
        "25 ms pacing sleep must be excluded from avg_sink_wait_ms, got {}",
        snap_b.avg_sink_wait_ms
    );
    assert!(snap_b.avg_encode_worker_ms < 5.0);
}

#[test]
fn post_pacing_real_work_stall_records_backpressure_without_crediting_prior_sleep() {
    use std::sync::mpsc;

    // Reproduces the exact B2 pacing-credit erasure scenario:
    // Worker finishes a 20 ms pacing sleep first, then stalls 25 ms on real post-pacing work
    // (e.g. slow local mux write). Producer blocks strictly during the 25 ms real work and
    // must record genuine backpressure rather than crediting the already-completed pacing sleep.
    struct PaceThenStallSink {
        pacing: crate::sink::PacingTracker,
        pacing_sleep: Duration,
        post_pacing_work: Duration,
        spin_post_work: bool,
        on_pacing_entered: Option<mpsc::Sender<()>>,
        on_pacing_finished: Option<mpsc::Sender<()>>,
    }
    impl OutputSink for PaceThenStallSink {
        fn name(&self) -> &str {
            "pace_then_mux"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn pacing_tracker(&self) -> Option<crate::sink::PacingTracker> {
            Some(self.pacing.clone())
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            {
                let _sleep = self.pacing.begin_sleep();
                if let Some(tx) = self.on_pacing_entered.take() {
                    let _ = tx.send(());
                }
                std::thread::sleep(self.pacing_sleep);
            }
            if let Some(tx) = self.on_pacing_finished.take() {
                let _ = tx.send(());
            }
            if !self.post_pacing_work.is_zero() {
                if self.spin_post_work {
                    let until = Instant::now() + self.post_pacing_work;
                    while Instant::now() < until {
                        std::hint::spin_loop();
                    }
                } else {
                    std::thread::sleep(self.post_pacing_work);
                }
            }
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let frame = yuv_frame(&[80, 120], false);

    // (a) Non-overlapping post-pacing stall: pacing ends BEFORE producer blocks.
    let (done_tx, done_rx) = mpsc::channel();
    let mut s = stereo_session();
    s.set_nominal_fps(60.0);
    s.telemetry_mut().set_realtime_deadline(true);
    s.add_sink(
        Box::new(PaceThenStallSink {
            pacing: crate::sink::PacingTracker::new(),
            pacing_sleep: Duration::from_millis(20),
            post_pacing_work: Duration::from_millis(25),
            spin_post_work: false,
            on_pacing_entered: None,
            on_pacing_finished: Some(done_tx),
        }),
        SinkOptions::threaded(1),
    )
    .unwrap();
    s.render_frame(&frame, RenderPose::default(), Some(0))
        .unwrap();
    // Wait until frame 0's pacing sleep has finished and real post-pacing work has begun.
    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("worker should finish pacing sleep before starting real work");
    // Frame 1 fills the depth-1 queue; frame 2 blocks strictly during frame 0's 25 ms real work.
    s.render_frame(&frame, RenderPose::default(), Some(16_667))
        .unwrap();
    s.render_frame(&frame, RenderPose::default(), Some(33_333))
        .unwrap();
    s.finish_sinks().unwrap();
    let snap = s.telemetry_snapshot();
    assert!(
        snap.backpressure_stalls >= 1,
        "post-pacing real work stall must record backpressure_stalls, got 0"
    );
    assert!(
        snap.backpressure_ms >= 10.0,
        "post-pacing real work stall must record non-zero backpressure_ms, got {}",
        snap.backpressure_ms
    );
    assert!(
        snap.avg_sink_wait_ms > 0.0,
        "post-pacing real work stall must record non-zero avg_sink_wait_ms, got {}",
        snap.avg_sink_wait_ms
    );
    assert_eq!(snap.health.status, SessionHealthStatus::Degraded);
    assert_eq!(snap.bottleneck, crate::telemetry::PipelineBottleneck::Sink);

    // (b) Overlapping pacing + genuine sub-millisecond (0.5 ms) post-pacing work:
    //     producer blocks mid-pacing and stays blocked through 0.5 ms of real work.
    //     Must NOT silently swallow the < 1 ms residual real wait.
    let (entered_tx, entered_rx) = mpsc::channel();
    let mut s_sub = stereo_session();
    s_sub.set_nominal_fps(60.0);
    s_sub.telemetry_mut().set_realtime_deadline(true);
    s_sub
        .add_sink(
            Box::new(PaceThenStallSink {
                pacing: crate::sink::PacingTracker::new(),
                pacing_sleep: Duration::from_millis(20),
                post_pacing_work: Duration::from_micros(500),
                spin_post_work: true,
                on_pacing_entered: Some(entered_tx),
                on_pacing_finished: None,
            }),
            SinkOptions::threaded(1),
        )
        .unwrap();
    s_sub
        .render_frame(&frame, RenderPose::default(), Some(0))
        .unwrap();
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("worker should enter frame 0 pacing sleep");
    s_sub
        .render_frame(&frame, RenderPose::default(), Some(16_667))
        .unwrap();
    s_sub
        .render_frame(&frame, RenderPose::default(), Some(33_333))
        .unwrap();
    s_sub.finish_sinks().unwrap();
    let snap_sub = s_sub.telemetry_snapshot();
    assert!(
        snap_sub.backpressure_stalls >= 1,
        "genuine 0.5 ms post-pacing work must not be swallowed when pacing overlapped"
    );
    assert!(
        snap_sub.backpressure_ms >= 0.4 && snap_sub.backpressure_ms < 12.0,
        "expected ~0.5 ms residual backpressure (excluding 20 ms pacing sleep), got {} ms",
        snap_sub.backpressure_ms
    );
    assert!(snap_sub.avg_sink_wait_ms > 0.0);
}

#[test]
fn inflight_threaded_sink_job_from_prior_epoch_does_not_pollute_new_fps_window() {
    use std::sync::mpsc;

    struct BarrierSink {
        entered_tx: Option<mpsc::Sender<()>>,
        release_rx: Option<mpsc::Receiver<()>>,
        call_index: usize,
    }
    impl OutputSink for BarrierSink {
        fn name(&self) -> &str {
            "barrier"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            let idx = self.call_index;
            self.call_index += 1;
            if idx == 0 {
                // Pre-switch 30-fps job takes >25 ms and blocks until released AFTER 30->60 switch.
                std::thread::sleep(Duration::from_millis(25));
                if let Some(tx) = self.entered_tx.take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.release_rx.take() {
                    let _ = rx.recv();
                }
            } else {
                // Post-switch 60-fps job is healthy (<16.67 ms), e.g. 5 ms.
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let mut s = stereo_session();
    s.set_nominal_fps(30.0);
    s.telemetry_mut().set_realtime_deadline(true);
    s.add_sink(
        Box::new(BarrierSink {
            entered_tx: Some(entered_tx),
            release_rx: Some(release_rx),
            call_index: 0,
        }),
        SinkOptions::threaded(2),
    )
    .unwrap();

    // Submit frame 0 under 30 fps epoch and wait until the worker is deterministically mid-consume.
    let frame = yuv_frame(&[80, 120], false);
    s.render_frame(&frame, RenderPose::default(), Some(0))
        .unwrap();
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("pre-switch job should enter consume");

    // Switch 30 -> 60 fps while frame 0 is still in-flight, then allow frame 0 to complete.
    s.set_nominal_fps(60.0);
    release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while s.telemetry_snapshot().sinks[0].frames_consumed < 1 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    // Frame 0 belonged to the prior epoch, so it must NOT populate the new 60 fps encode window.
    let snap_after_inflight = s.telemetry_snapshot();
    assert_eq!(snap_after_inflight.avg_encode_worker_ms, 0.0);
    assert_eq!(
        snap_after_inflight.health.status,
        SessionHealthStatus::Healthy
    );

    // Submit frame 1 under the new 60 fps epoch (5 ms encode) and confirm no pollution.
    s.render_frame(&frame, RenderPose::default(), Some(16_667))
        .unwrap();
    s.finish_sinks().unwrap();
    let snap_final = s.telemetry_snapshot();
    assert_eq!(snap_final.sinks[0].frames_consumed, 2);
    assert!(
        snap_final.avg_encode_worker_ms < 14.0,
        "pre-switch 25+ ms in-flight job polluted 60 fps encode average: {}",
        snap_final.avg_encode_worker_ms
    );
    assert_eq!(snap_final.health.status, SessionHealthStatus::Healthy);
}

#[cfg(feature = "gpu")]
#[test]
fn prepared_preview_render_syncs_sink_window_epochs() {
    struct SleepToggleSink {
        sleep_ms: Arc<std::sync::atomic::AtomicU64>,
    }
    impl OutputSink for SleepToggleSink {
        fn name(&self) -> &str {
            "rec"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            let ms = self.sleep_ms.load(Ordering::Relaxed);
            if ms > 0 {
                std::thread::sleep(Duration::from_millis(ms));
            }
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
        return;
    };
    let mut s = gpu_session(
        &gpu,
        crate::render::renderer::InputFormat::Yuv420p,
        crate::gpu::OutputFormat::Rgba8Unorm,
    );
    let sleep_ms = Arc::new(std::sync::atomic::AtomicU64::new(25));
    s.set_nominal_fps(30.0);
    s.add_sink(
        Box::new(SleepToggleSink {
            sleep_ms: Arc::clone(&sleep_ms),
        }),
        SinkOptions::threaded(2),
    )
    .unwrap();

    let prepared = s
        .prepare_preview_frame(
            yuv_frame(&[80, 120], false),
            crate::render::color::YuvColor::default(),
            &[0, 0],
        )
        .unwrap();
    // Pump 3 prepared renders at 30 fps so the 2-frame delivery ring emits a 25 ms sample.
    for i in 0..3i64 {
        s.render_prepared_frame(&prepared, RenderPose::default(), Some(i * 33_333))
            .unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while s.telemetry_snapshot().sinks[0].frames_consumed < 1 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        s.telemetry_snapshot().avg_encode_worker_ms >= 20.0,
        "expected ~25 ms pre-switch encode average"
    );

    // Mutate telemetry directly via telemetry_mut() to create an unsynced epoch before rendering.
    s.telemetry_mut().set_nominal_fps(60.0);
    s.telemetry_mut().set_realtime_deadline(true);
    assert_ne!(s.synced_sink_epoch, s.telemetry.window_epoch());

    // Switch sink to fast post-sync work and verify render_prepared_frame syncs epochs and
    // clears stale 25 ms pre-switch samples without assuming hardware GPU draw latency.
    sleep_ms.store(0, Ordering::Relaxed);
    for i in 3..6i64 {
        s.render_prepared_frame(&prepared, RenderPose::default(), Some(i * 16_667))
            .unwrap();
    }
    assert_eq!(
        s.synced_sink_epoch,
        s.telemetry.window_epoch(),
        "render_prepared_frame must synchronize sink window epochs"
    );
    s.finish_sinks().unwrap();
    let snap = s.telemetry_snapshot();
    assert!(snap.sinks[0].frames_consumed >= 4);
    assert!(
        snap.avg_encode_worker_ms < 10.0,
        "stale 25 ms pre-switch encode samples leaked past prepared-render epoch sync: {}",
        snap.avg_encode_worker_ms
    );
}

#[test]
fn finished_encoder_rolling_metrics_preserve_final_snapshot_and_expire_on_resumed_render() {
    use crate::telemetry::{PipelineBottleneck, SinkHealth, TelemetrySink, TelemetrySnapshot};

    struct SlowEncoderSink {
        sleep: Duration,
    }
    impl OutputSink for SlowEncoderSink {
        fn name(&self) -> &str {
            "slow_rec"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            std::thread::sleep(self.sleep);
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    struct CaptureTelemetry(Arc<Mutex<Vec<TelemetrySnapshot>>>);
    impl TelemetrySink for CaptureTelemetry {
        fn on_snapshot(&mut self, snapshot: &TelemetrySnapshot) {
            self.0.lock().unwrap().push(snapshot.clone());
        }
    }

    let captured = Arc::new(Mutex::new(Vec::new()));
    let mut s = stereo_session();
    s.set_nominal_fps(60.0);
    s.telemetry_mut().set_realtime_deadline(true);
    s.set_telemetry_sink(Box::new(CaptureTelemetry(Arc::clone(&captured))), 100);
    // Depth-1 queue with 4 frames @ 25 ms each forces genuine render-thread queue
    // backpressure (`sink_wait > 0`) AND deadline misses (`> 16.67 ms` at 60 fps).
    s.add_sink(
        Box::new(SlowEncoderSink {
            sleep: Duration::from_millis(25),
        }),
        SinkOptions::threaded(1),
    )
    .unwrap();

    let frame = yuv_frame(&[80, 120], false);
    for i in 0..4i64 {
        s.render_frame(&frame, RenderPose::default(), Some(i * 16_667))
            .unwrap();
    }
    s.finish_sinks().unwrap();

    // (a) Immediately after finish_sinks(), both the emitted final TelemetrySink snapshot
    //     and telemetry_snapshot() preserve the finished encoder's metrics, backpressure,
    //     deadline misses, and Degraded/Sink state.
    let emitted_final = captured
        .lock()
        .unwrap()
        .last()
        .expect("finish_sinks must emit final snapshot")
        .clone();
    let snap_after_finish = s.telemetry_snapshot();
    for (label, snap) in [
        ("emitted final", &emitted_final),
        ("immediate snapshot", &snap_after_finish),
    ] {
        assert_eq!(snap.sinks.len(), 1, "{label}");
        assert_eq!(snap.sinks[0].health, SinkHealth::Finished, "{label}");
        assert_eq!(snap.sinks[0].frames_consumed, 4, "{label}");
        assert!(
            snap.backpressure_stalls >= 1,
            "{label}: expected genuine queue backpressure stalls, got {}",
            snap.backpressure_stalls
        );
        assert!(
            snap.backpressure_ms > 0.0,
            "{label}: expected genuine queue backpressure_ms > 0, got {}",
            snap.backpressure_ms
        );
        assert!(
            snap.avg_sink_wait_ms > 0.0,
            "{label}: expected rolling avg_sink_wait_ms > 0, got {}",
            snap.avg_sink_wait_ms
        );
        assert!(
            snap.deadline_miss_pct > 0.0,
            "{label}: expected rolling deadline_miss_pct > 0, got {}",
            snap.deadline_miss_pct
        );
        assert!(
            snap.sinks[0].avg_consume_ms >= 18.0,
            "{label}: expected preserved ~25 ms avg_consume_ms, got {}",
            snap.sinks[0].avg_consume_ms
        );
        assert!(
            snap.avg_encode_worker_ms >= 18.0,
            "{label}: expected preserved ~25 ms avg_encode_worker_ms, got {}",
            snap.avg_encode_worker_ms
        );
        assert_eq!(snap.health.status, SessionHealthStatus::Degraded, "{label}");
        assert_eq!(snap.bottleneck, PipelineBottleneck::Sink, "{label}");
    }
    let expected_stalls = snap_after_finish.backpressure_stalls;
    let expected_bp_ms = snap_after_finish.backpressure_ms;

    // (b) Resuming sink-free rendering via submit_frame() (which does not record a new
    //     FrameTiming sample) resets the stale rolling window while keeping lifetime counters.
    s.submit_frame(&frame, 1.0 / 60.0).unwrap();
    let snap_after_submit = s.telemetry_snapshot();
    assert!(snap_after_submit.realtime_deadline);
    assert_eq!(snap_after_submit.frames_processed, 4);
    assert_eq!(snap_after_submit.backpressure_stalls, expected_stalls);
    assert_eq!(snap_after_submit.backpressure_ms, expected_bp_ms);
    assert_eq!(snap_after_submit.sinks[0].frames_consumed, 4);
    assert_eq!(snap_after_submit.sinks[0].avg_consume_ms, 0.0);
    assert!(!snap_after_submit.sinks[0].backpressure_recent);
    assert_eq!(snap_after_submit.avg_sink_wait_ms, 0.0);
    assert_eq!(snap_after_submit.deadline_miss_pct, 0.0);
    assert_eq!(snap_after_submit.avg_encode_worker_ms, 0.0);
    assert_eq!(
        snap_after_submit.health.status,
        SessionHealthStatus::Healthy
    );
    assert_ne!(snap_after_submit.bottleneck, PipelineBottleneck::Sink);

    // (c) Continued direct render_frame() calls stay Healthy and preserve lifetime counters.
    for i in 4..7i64 {
        s.render_frame(&frame, RenderPose::default(), Some(i * 16_667))
            .unwrap();
    }
    let snap_resumed = s.telemetry_snapshot();
    assert!(snap_resumed.realtime_deadline);
    assert_eq!(snap_resumed.frames_processed, 7);
    assert_eq!(snap_resumed.backpressure_stalls, expected_stalls);
    assert_eq!(snap_resumed.backpressure_ms, expected_bp_ms);
    assert_eq!(snap_resumed.sinks.len(), 1);
    assert_eq!(snap_resumed.sinks[0].health, SinkHealth::Finished);
    assert_eq!(snap_resumed.sinks[0].frames_consumed, 4);
    assert_eq!(snap_resumed.sinks[0].avg_consume_ms, 0.0);
    assert!(!snap_resumed.sinks[0].backpressure_recent);
    assert_eq!(snap_resumed.avg_sink_wait_ms, 0.0);
    assert_eq!(snap_resumed.avg_encode_worker_ms, 0.0);
    assert_eq!(snap_resumed.health.status, SessionHealthStatus::Healthy);
    assert_ne!(snap_resumed.bottleneck, PipelineBottleneck::Sink);
}

#[test]
#[cfg(feature = "gpu")]
fn present_preview_frame_after_stalled_recording_expires_rolling_history_and_preserves_lifetimes() {
    use crate::telemetry::{PipelineBottleneck, SinkHealth, TelemetrySink, TelemetrySnapshot};

    let Some(gpu) = gpu_or_skip() else { return };

    struct SlowEncoderSink {
        sleep: Duration,
    }
    impl OutputSink for SlowEncoderSink {
        fn name(&self) -> &str {
            "slow_gpu_rec"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            std::thread::sleep(self.sleep);
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    struct CaptureTelemetry(Arc<Mutex<Vec<TelemetrySnapshot>>>);
    impl TelemetrySink for CaptureTelemetry {
        fn on_snapshot(&mut self, snapshot: &TelemetrySnapshot) {
            self.0.lock().unwrap().push(snapshot.clone());
        }
    }

    let captured = Arc::new(Mutex::new(Vec::new()));
    let mut s = gpu_session(
        &gpu,
        crate::render::renderer::InputFormat::Yuv420p,
        crate::gpu::OutputFormat::Rgba8Unorm,
    );
    s.set_nominal_fps(60.0);
    s.telemetry_mut().set_realtime_deadline(true);
    s.set_telemetry_sink(Box::new(CaptureTelemetry(Arc::clone(&captured))), 100);
    s.add_sink(
        Box::new(SlowEncoderSink {
            sleep: Duration::from_millis(25),
        }),
        SinkOptions::threaded(1),
    )
    .unwrap();

    let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
        | wgpu::TextureUsages::COPY_SRC
        | wgpu::TextureUsages::COPY_DST;
    let target = tex2d(&gpu, W, H, wgpu::TextureFormat::Rgba8Unorm, usage);
    let view = target.create_view(&Default::default());
    let frame = s
        .prepare_preview_frame(yuv_frame(&[90, 170], false), Default::default(), &[0, 0])
        .unwrap();
    let pose = rp(0.05, -0.02, 65.0);

    // 6 frames saturate the 2-frame GPU staging ring + depth-1 threaded sink queue,
    // incurring genuine queue backpressure and deadline misses during recording.
    for i in 0..6i64 {
        s.present_preview_frame(&frame, pose, &view, Some(i * 16_667))
            .unwrap();
    }
    s.finish_sinks().unwrap();

    let emitted_final = captured
        .lock()
        .unwrap()
        .last()
        .expect("finish_sinks must emit final snapshot")
        .clone();
    let snap_after_finish = s.telemetry_snapshot();
    for (label, snap) in [
        ("emitted final", &emitted_final),
        ("immediate snapshot", &snap_after_finish),
    ] {
        assert_eq!(snap.sinks.len(), 1, "{label}");
        assert_eq!(snap.sinks[0].health, SinkHealth::Finished, "{label}");
        assert_eq!(snap.sinks[0].frames_consumed, 6, "{label}");
        assert!(
            snap.backpressure_stalls >= 1,
            "{label}: expected genuine queue backpressure stalls, got {}",
            snap.backpressure_stalls
        );
        assert!(
            snap.backpressure_ms > 0.0,
            "{label}: expected genuine queue backpressure_ms > 0, got {}",
            snap.backpressure_ms
        );
        assert!(
            snap.avg_sink_wait_ms > 0.0,
            "{label}: expected rolling avg_sink_wait_ms > 0, got {}",
            snap.avg_sink_wait_ms
        );
        assert!(
            snap.deadline_miss_pct > 0.0,
            "{label}: expected rolling deadline_miss_pct > 0, got {}",
            snap.deadline_miss_pct
        );
        assert!(
            snap.avg_encode_worker_ms >= 18.0,
            "{label}: expected preserved ~25 ms avg_encode_worker_ms, got {}",
            snap.avg_encode_worker_ms
        );
        assert_eq!(snap.health.status, SessionHealthStatus::Degraded, "{label}");
        assert_eq!(snap.bottleneck, PipelineBottleneck::Sink, "{label}");
    }
    let expected_stalls = snap_after_finish.backpressure_stalls;
    let expected_bp_ms = snap_after_finish.backpressure_ms;
    let expected_frames = snap_after_finish.frames_processed;

    // Sink-free present_preview_frame() calls must expire stale rolling backpressure
    // and deadline misses while preserving all lifetime counters.
    for i in 6..9i64 {
        s.present_preview_frame(&frame, pose, &view, Some(i * 16_667))
            .unwrap();
    }
    let snap_preview = s.telemetry_snapshot();
    assert!(snap_preview.realtime_deadline);
    assert_eq!(snap_preview.frames_processed, expected_frames);
    assert_eq!(snap_preview.backpressure_stalls, expected_stalls);
    assert_eq!(snap_preview.backpressure_ms, expected_bp_ms);
    assert_eq!(snap_preview.sinks.len(), 1);
    assert_eq!(snap_preview.sinks[0].health, SinkHealth::Finished);
    assert_eq!(snap_preview.sinks[0].frames_consumed, 6);
    assert_eq!(snap_preview.sinks[0].avg_consume_ms, 0.0);
    assert!(!snap_preview.sinks[0].backpressure_recent);
    assert_eq!(snap_preview.avg_sink_wait_ms, 0.0);
    assert_eq!(snap_preview.deadline_miss_pct, 0.0);
    assert_eq!(snap_preview.avg_encode_worker_ms, 0.0);
    assert_eq!(snap_preview.health.status, SessionHealthStatus::Healthy);
    assert_ne!(snap_preview.bottleneck, PipelineBottleneck::Sink);
}

#[test]
fn direct_sink_reattachment_after_stalled_finish_expires_rolling_window_and_preserves_lifetimes() {
    use crate::telemetry::{PipelineBottleneck, SinkHealth};

    struct SleepSink {
        name: &'static str,
        sleep: Duration,
    }
    impl OutputSink for SleepSink {
        fn name(&self) -> &str {
            self.name
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            if !self.sleep.is_zero() {
                std::thread::sleep(self.sleep);
            }
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let mut s = stereo_session();
    s.set_nominal_fps(60.0);
    s.telemetry_mut().set_realtime_deadline(true);
    s.add_sink(
        Box::new(SleepSink {
            name: "stalled_rec1",
            sleep: Duration::from_millis(25),
        }),
        SinkOptions::threaded(1),
    )
    .unwrap();

    let frame = yuv_frame(&[80, 120], false);
    for i in 0..4i64 {
        s.render_frame(&frame, RenderPose::default(), Some(i * 16_667))
            .unwrap();
    }
    s.finish_sinks().unwrap();

    let snap_after_finish = s.telemetry_snapshot();
    assert_eq!(
        snap_after_finish.health.status,
        SessionHealthStatus::Degraded
    );
    assert_eq!(snap_after_finish.bottleneck, PipelineBottleneck::Sink);
    assert!(snap_after_finish.backpressure_stalls >= 1);
    assert!(snap_after_finish.backpressure_ms > 0.0);
    assert!(snap_after_finish.avg_sink_wait_ms > 0.0);
    assert!(snap_after_finish.deadline_miss_pct > 0.0);
    let expected_stalls = snap_after_finish.backpressure_stalls;
    let expected_bp_ms = snap_after_finish.backpressure_ms;

    // Directly attach a new fast recording sink at unchanged FPS and realtime deadline
    // mode with NO intervening preview frame.
    s.add_sink(
        Box::new(SleepSink {
            name: "fast_rec2",
            sleep: Duration::from_millis(2),
        }),
        SinkOptions::threaded(2),
    )
    .unwrap();
    s.render_frame(&frame, RenderPose::default(), Some(4 * 16_667))
        .unwrap();

    // Wait briefly so fast_rec2's worker records its first frame's consume duration.
    let deadline = Instant::now() + Duration::from_secs(2);
    let snap_reattached = loop {
        let snap = s.telemetry_snapshot();
        if snap.sinks.len() == 1 && snap.sinks[0].frames_consumed == 1 {
            break snap;
        }
        assert!(Instant::now() < deadline, "timed out waiting for fast_rec2");
        std::thread::sleep(Duration::from_millis(2));
    };

    assert_eq!(snap_reattached.frames_processed, 5);
    assert_eq!(snap_reattached.sinks.len(), 1);
    assert_eq!(snap_reattached.sinks[0].name, "fast_rec2");
    assert_eq!(snap_reattached.sinks[0].health, SinkHealth::Healthy);
    assert_eq!(snap_reattached.sinks[0].frames_consumed, 1);
    assert!(
        snap_reattached.sinks[0].avg_consume_ms >= 1.0
            && snap_reattached.sinks[0].avg_consume_ms < 15.0,
        "new sink's first frame metrics must be recorded cleanly, got {} ms",
        snap_reattached.sinks[0].avg_consume_ms
    );
    assert_eq!(snap_reattached.avg_sink_wait_ms, 0.0);
    assert_eq!(snap_reattached.deadline_miss_pct, 0.0);
    assert_eq!(snap_reattached.health.status, SessionHealthStatus::Healthy);
    assert_ne!(snap_reattached.bottleneck, PipelineBottleneck::Sink);
    assert_eq!(snap_reattached.backpressure_stalls, expected_stalls);
    assert!(
        (snap_reattached.backpressure_ms - expected_bp_ms).abs() < 0.01,
        "lifetime backpressure_ms must be preserved across reattachment: {} vs {}",
        snap_reattached.backpressure_ms,
        expected_bp_ms
    );
    s.finish_sinks().unwrap();
}

#[test]
fn prior_sink_drops_and_abort_failures_stay_in_lifetime_fields_without_poisoning_reattached_health()
{
    struct DropOrFailSink {
        name: &'static str,
        drops: u64,
        fail_on_finish: bool,
    }
    impl OutputSink for DropOrFailSink {
        fn name(&self) -> &str {
            self.name
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn dropped_frames(&self) -> u64 {
            self.drops
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            if self.fail_on_finish {
                Err(SinkError::Finish {
                    reason: "simulated flush failure".into(),
                })
            } else {
                Ok(())
            }
        }
    }

    let frame = yuv_frame(&[80, 120], false);

    // Case 1: previous optional (Detach) sink dropped 1 frame -> Degraded on finish,
    // then reattached healthy recording is Healthy while lifetime sink_frames_dropped == 1
    // and recording_unaffected stays true.
    let mut s = stereo_session();
    s.set_nominal_fps(60.0);
    s.add_sink(
        Box::new(DropOrFailSink {
            name: "optional_dropper",
            drops: 1,
            fail_on_finish: false,
        }),
        SinkOptions {
            delivery: SinkDelivery::Inline,
            on_error: SinkErrorPolicy::Detach,
        },
    )
    .unwrap();
    s.render_frame(&frame, RenderPose::default(), Some(0))
        .unwrap();
    s.finish_sinks().unwrap();
    let snap1 = s.telemetry_snapshot();
    assert_eq!(snap1.health.status, SessionHealthStatus::Degraded);
    assert_eq!(snap1.health.sink_frames_dropped, 1);
    assert!(snap1.health.recording_unaffected);

    s.add_sink(
        Box::new(DropOrFailSink {
            name: "healthy_rec",
            drops: 0,
            fail_on_finish: false,
        }),
        SinkOptions {
            delivery: SinkDelivery::Inline,
            on_error: SinkErrorPolicy::Abort,
        },
    )
    .unwrap();
    s.render_frame(&frame, RenderPose::default(), Some(16_667))
        .unwrap();
    let snap2 = s.telemetry_snapshot();
    assert_eq!(snap2.health.status, SessionHealthStatus::Healthy);
    assert_eq!(snap2.health.sink_frames_dropped, 1);
    assert!(snap2.health.recording_unaffected);
    s.finish_sinks().unwrap();

    // Case 2: previous critical (Abort) sink failed on finish -> Failed immediately,
    // then reattached healthy recording reports Healthy current status while lifetime
    // recording_unaffected stays false.
    let mut s2 = stereo_session();
    s2.set_nominal_fps(60.0);
    s2.add_sink(
        Box::new(DropOrFailSink {
            name: "failing_abort_rec",
            drops: 0,
            fail_on_finish: true,
        }),
        SinkOptions {
            delivery: SinkDelivery::Inline,
            on_error: SinkErrorPolicy::Abort,
        },
    )
    .unwrap();
    s2.render_frame(&frame, RenderPose::default(), Some(0))
        .unwrap();
    assert!(s2.finish_sinks().is_err());
    let fail_snap = s2.telemetry_snapshot();
    assert_eq!(fail_snap.health.status, SessionHealthStatus::Failed);
    assert!(!fail_snap.health.recording_unaffected);

    s2.add_sink(
        Box::new(DropOrFailSink {
            name: "recovered_rec",
            drops: 0,
            fail_on_finish: false,
        }),
        SinkOptions {
            delivery: SinkDelivery::Inline,
            on_error: SinkErrorPolicy::Abort,
        },
    )
    .unwrap();
    s2.render_frame(&frame, RenderPose::default(), Some(16_667))
        .unwrap();
    let rec_snap = s2.telemetry_snapshot();
    assert_eq!(rec_snap.health.status, SessionHealthStatus::Healthy);
    assert!(!rec_snap.health.recording_unaffected);
    s2.finish_sinks().unwrap();
}

#[test]
fn prepared_coverage_install_rejects_stale_geometry_and_aspect() {
    let mut s = stereo_session();
    assert!(!s.is_coverage_ready());

    let mut rolled = s.calibration().clone();
    rolled.framing.roll = 0.12;
    let stale_geom = super::PreparedCoverage::build(&rolled, &vp(W, H));
    assert!(!s.install_coverage(stale_geom));
    assert!(!s.is_coverage_ready());

    // Wrong aspect ratio is rejected.
    let stale_aspect = super::PreparedCoverage::build(s.calibration(), &vp(W, W));
    assert!(!s.install_coverage(stale_aspect));
    assert!(!s.is_coverage_ready());

    // Matching geometry and equivalent aspect (2x scaled) installs cleanly.
    let mut blend_only = s.calibration().clone();
    blend_only
        .projection
        .camera_rig_mut()
        .unwrap()
        .blend_width_rad = 0.15;
    let matching = super::PreparedCoverage::build(&blend_only, &vp(W * 2, H * 2));
    assert!(s.install_coverage(matching));
    assert!(s.is_coverage_ready());
    assert!(s.coverage_max_fov_degrees().is_some());

    // Seam-only preview edits retain installed coverage.
    s.update_calibration_preview(blend_only).unwrap();
    assert!(s.is_coverage_ready());

    // Geometry preview edits invalidate coverage; degenerate coverage installs its cached error.
    let mut broken = s.calibration().clone();
    for lens in &mut broken.lenses {
        lens.cx = 1e9;
    }
    s.update_calibration_preview(broken.clone()).unwrap();
    assert!(!s.is_coverage_ready());
    let prepared_err = super::PreparedCoverage::build(&broken, &vp(W, H));
    assert!(s.install_coverage(prepared_err));
    assert!(!s.is_coverage_ready());
    assert!(s.has_coverage_error());
    assert!(s.coverage_max_fov_degrees().is_none());
    s.set_constrained_look(true);
    assert!(
        s.constrain_render_pose(RenderPose::default(), RenderPose::default())
            .is_err()
    );
}

#[test]
fn lookahead_preflight_matches_runtime_accounting_for_overcapacity_host_frames() {
    let lookahead = 3usize;
    let sizes = [(W, H), (W, H)];
    let exact_per_slot = crate::lookahead::image_bytes(&sizes, 1).unwrap();
    let exact_budget = crate::lookahead::pool_slots(lookahead).unwrap() * exact_per_slot;

    // Build valid YUV420P frames with 4x spare Vec capacity (simulating pooled/padded buffers).
    let padded_yuv = || {
        let mut frames = Vec::with_capacity(2);
        for _ in 0..2 {
            let y_len = (W * H) as usize;
            let uv_len = y_len / 4;
            let mut y = Vec::with_capacity(y_len * 4);
            y.resize(y_len, 128u8);
            let mut u = Vec::with_capacity(uv_len * 4);
            u.resize(uv_len, 128u8);
            let mut v = Vec::with_capacity(uv_len * 4);
            v.resize(uv_len, 128u8);
            assert!(y.capacity() > y.len());
            frames.push(Arc::new(Yuv420pData {
                y,
                u,
                v,
                size: (W, H),
            }));
        }
        FrameSet::Yuv420p(frames)
    };

    let frames: Vec<SourceFrame> = (0..6)
        .map(|i| sf(padded_yuv(), Some(i * 33_333), None))
        .collect();
    let mut src = TestSource::from_frames(frames);
    let mut s = stereo_session();

    // 1 byte below exact budget must fail upfront in prepare_lookahead before sinks open.
    s.set_lookahead(lookahead, exact_budget - 1);
    assert!(matches!(
        s.prepare_lookahead(&src),
        Err(SessionError::Config(_))
    ));

    // Exact budget must pass BOTH prepare_lookahead and Session::run even with padded Vec capacities.
    s.set_lookahead(lookahead, exact_budget);
    s.prepare_lookahead(&src).unwrap();
    let res = s
        .run(&mut src, u64::MAX, &AtomicBool::new(false), None)
        .unwrap();
    assert_eq!(res.frames_processed, 6);
}

struct DelayedFinishSink(Duration);
impl OutputSink for DelayedFinishSink {
    fn name(&self) -> &str {
        "delayed_finish"
    }
    fn wants(&self) -> SinkInput {
        SinkInput::CpuBytes(PixelFormat::Nv12)
    }
    fn consume(&mut self, _: OutputFrame<'_>) -> Result<(), SinkError> {
        Ok(())
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        std::thread::sleep(self.0);
        Ok(())
    }
}

fn run_stereo_n(s: &mut Session, frames: usize, max_frames: u64) -> u64 {
    s.run(
        &mut TestSource::stereo(frames),
        max_frames,
        &AtomicBool::new(false),
        None,
    )
    .unwrap()
    .frames_processed
}

#[test]
fn export_report_counts_clocks_reattached_sinks_and_native_sync() {
    let run_la = |src_n, max_n| {
        let mut s = stereo_session();
        s.set_detector(Box::new(TestDetector::new(DetCalls::default())));
        s.set_detection_interval(2);
        s.set_lookahead(4, usize::MAX);
        let _ = attach_sink(&mut s, "count", SinkOptions::threaded(2));
        assert_eq!(
            run_stereo_n(&mut s, src_n, max_n),
            src_n.min(max_n as usize) as u64
        );
        s.finish().unwrap();
        s
    };

    // 1. Lookahead discard on frame limit + subsequent manual render + full EOF drain.
    let mut s = run_la(12, 5);
    let r = s.export_report();
    assert!(r.frames_acquired == 9 && r.frames_rendered == 5 && r.frames_discarded_lookahead == 4);
    assert!(r.frames_submitted == 5 && r.frames_consumed == 5 && r.detection_invocations == 3);
    assert_eq!(r.stages.detection_per_invocation.samples, 3);
    let frame = yuv_frame(&[90, 110], false);
    s.render_frame(&frame, rp(0.0, 0.0, 60.0), Some(5 * 33_333))
        .unwrap();
    let r = s.export_report();
    assert!(r.frames_acquired == 10 && r.frames_rendered == 6 && r.frames_discarded_lookahead == 4);

    let eof = run_la(10, u64::MAX).export_report();
    assert!(
        eof.frames_acquired == 10
            && eof.frames_rendered == 10
            && eof.frames_discarded_lookahead == 0
    );
    assert!(eof.detection_invocations == 5 && eof.stages.stitch.mean_ms > 0.0);
    assert!(eof.stages.total.mean_ms >= eof.stages.stitch.mean_ms);

    // 2. Deduplicated capture timestamps do not inflate detection_invocations.
    let calls = DetCalls::default();
    let mut d = stereo_session();
    d.set_detector(Box::new(TestDetector::new(calls.clone())));
    d.set_detection_interval(1);
    let caps = [
        (0, 1_000, 1_000),
        (33_333, 1_000, 34_333),
        (66_666, 67_666, 67_666),
        (99_999, 67_666, 100_999),
    ];
    let f = caps.map(|(p, c, a)| {
        sf(
            yuv_frame(&[80, 120], false),
            Some(p),
            Some(ct(vec![c, c], a, None)),
        )
    });
    run_all(&mut d, f.into()).unwrap();
    d.finish().unwrap();
    let dr = d.export_report();
    assert!(
        calls.lock().unwrap().len() == 4
            && dr.frames_rendered == 4
            && dr.detection_invocations == 2
    );

    // 3. Delayed sink finalization is captured in finalize_ms outside run_ms.
    let mut fin = stereo_session();
    fin.add_sink(
        Box::new(DelayedFinishSink(Duration::from_millis(45))),
        SinkOptions::threaded(2),
    )
    .unwrap();
    run_stereo_n(&mut fin, 4, u64::MAX);
    let pre = fin.export_report();
    assert_eq!(pre.finalize_ms, 0.0);
    fin.finish().unwrap();
    let post = fin.export_report();
    assert!(post.finalize_ms >= 35.0 && (post.run_ms - pre.run_ms).abs() < 0.01);
    assert!(post.frames_rendered == 4 && post.frames_consumed == 4);

    // 4. native_sync remains separate from readback in finish_step_render.
    let mut ns = stereo_session();
    let mut prog = None;
    let ft = crate::telemetry::FrameTiming {
        native_sync: Duration::from_millis(7),
        ..Default::default()
    };
    ns.finish_step_render(
        Some(&frame),
        Some(0),
        1.0 / 30.0,
        ft,
        Instant::now(),
        Instant::now(),
        0,
        RunPhase::Standard,
        &mut prog,
        #[cfg(feature = "gpu")]
        None,
    )
    .unwrap();
    let nr = ns.export_report();
    assert!((nr.stages.native_sync.mean_ms - 7.0).abs() < 0.01 && nr.stages.readback.mean_ms < 7.0);

    // 5. Reattached sinks accumulate counts, freeze manual run_ms, and reused run() accumulates run_ms.
    let mut man = stereo_session();
    man.set_nominal_fps(30.0);
    let inline = SinkOptions {
        delivery: SinkDelivery::Inline,
        on_error: SinkErrorPolicy::Abort,
    };
    let _ = attach_sink(&mut man, "rec1", inline);
    for i in 0..4i64 {
        man.render_frame(&frame, RenderPose::default(), Some(i * 33_333))
            .unwrap();
    }
    man.finish_sinks().unwrap();
    let at_fin = man.export_report();
    assert!(at_fin.first_output_ms.is_some_and(|ms| ms > 0.0) && at_fin.run_ms > 0.0);
    std::thread::sleep(Duration::from_millis(20));
    assert!((man.export_report().run_ms - at_fin.run_ms).abs() < 0.001);
    let _ = attach_sink(&mut man, "rec2", inline);
    man.render_frame(&frame, RenderPose::default(), Some(4 * 33_333))
        .unwrap();
    man.finish_sinks().unwrap();
    let mr = man.export_report();
    assert!(
        mr.frames_rendered == 5
            && mr.frames_submitted == 5
            && mr.frames_consumed == 5
            && mr.sinks.len() == 2
    );

    let mut reused = stereo_session();
    let slow = |s: &mut Session| {
        s.run(
            &mut TestSource::stereo(2),
            u64::MAX,
            &AtomicBool::new(false),
            Some(Box::new(|_| std::thread::sleep(Duration::from_millis(10)))),
        )
        .unwrap();
    };
    slow(&mut reused);
    let r1 = reused.export_report().run_ms;
    assert!(r1 >= 15.0);
    slow(&mut reused);
    assert!(reused.export_report().run_ms >= r1 + 15.0);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_delivery_drain_finalize_ms_and_single_frame_first_output() {
    let Some(gpu) = gpu_or_skip() else {
        return;
    };
    let new_gpu = || {
        gpu_session(
            &gpu,
            crate::render::renderer::InputFormat::Yuv420p,
            crate::gpu::OutputFormat::Rgba8Unorm,
        )
    };
    let mut s = new_gpu();
    s.add_sink(
        Box::new(DelayedFinishSink(Duration::from_millis(40))),
        SinkOptions::threaded(2),
    )
    .unwrap();
    run_stereo_n(&mut s, 5, u64::MAX);
    let pre = s.export_report();
    assert!(pre.frames_submitted < 5);
    s.finish().unwrap();
    let post = s.export_report();
    assert!(post.frames_rendered == 5 && post.frames_submitted == 5 && post.frames_consumed == 5);
    assert!(post.finalize_ms >= 30.0 && (post.run_ms - pre.run_ms).abs() < 0.01);

    let mut one = new_gpu();
    let _ = attach_sink(&mut one, "single_gpu", SinkOptions::threaded(2));
    run_stereo_n(&mut one, 1, u64::MAX);
    let pre1 = one.export_report();
    assert!(
        pre1.frames_rendered == 1 && pre1.frames_submitted == 0 && pre1.first_output_ms.is_none()
    );
    one.finish().unwrap();
    let post1 = one.export_report();
    assert!(
        post1.frames_rendered == 1 && post1.frames_submitted == 1 && post1.frames_consumed == 1
    );
    assert!(post1.first_output_ms.is_some());
}

#[test]
fn run_loop_subtracts_source_replay_from_source_wait_and_propagates_upstream_stats() {
    struct ReplayAndUpstreamSource {
        remaining: usize,
        last_replay: Duration,
        upstream: crate::telemetry::UpstreamDecodeStats,
        emit_upstream: bool,
    }
    impl FrameSource for ReplayAndUpstreamSource {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                layout: StreamLayout::separate(vec![(W, H), (W, H)]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: Some(self.remaining as u64),
            }
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            if self.remaining == 0 {
                return Ok(None);
            }
            self.remaining -= 1;
            std::thread::sleep(Duration::from_millis(8));
            self.last_replay = Duration::from_millis(6);
            self.upstream.frames_decoded += 2;
            self.upstream.decode_ms += 3.0;
            self.upstream.convert_ms += 0.5;
            Ok(Some(SourceFrame::untimed(yuv_frame(&[100, 140], false))))
        }
        fn take_last_replay_duration(&mut self) -> Duration {
            std::mem::take(&mut self.last_replay)
        }
        fn upstream_stats(&self) -> Option<crate::telemetry::UpstreamDecodeStats> {
            self.emit_upstream.then_some(self.upstream)
        }
    }

    let mut source = ReplayAndUpstreamSource {
        remaining: 3,
        last_replay: Duration::ZERO,
        upstream: crate::telemetry::UpstreamDecodeStats::default(),
        emit_upstream: true,
    };
    let mut s = stereo_session();
    s.run(&mut source, u64::MAX, &AtomicBool::new(false), None)
        .unwrap();
    let rep = s.export_report();
    assert_eq!(rep.frames_rendered, 3);
    assert_eq!(rep.stages.replay.samples, 3);
    assert!(
        (rep.stages.replay.mean_ms - 6.0).abs() < 0.05,
        "expected ~6ms replay, got {}",
        rep.stages.replay.mean_ms
    );
    assert!(
        rep.stages.source_wait.mean_ms < rep.stages.replay.mean_ms,
        "replay should be subtracted from source_wait (src={} ms, replay={} ms)",
        rep.stages.source_wait.mean_ms,
        rep.stages.replay.mean_ms
    );
    assert_eq!(
        rep.upstream,
        Some(crate::telemetry::UpstreamDecodeStats {
            frames_decoded: 6,
            decode_ms: 9.0,
            hw_transfer_ms: 0.0,
            convert_ms: 1.5,
        })
    );

    // Reusing the same cumulative source accumulates only the per-run delta (no double-counting).
    source.remaining = 2;
    s.run(&mut source, u64::MAX, &AtomicBool::new(false), None)
        .unwrap();
    assert_eq!(
        s.export_report().upstream,
        Some(crate::telemetry::UpstreamDecodeStats {
            frames_decoded: 10,
            decode_ms: 15.0,
            hw_transfer_ms: 0.0,
            convert_ms: 2.5,
        })
    );

    // Running a second separate source accumulates onto prior session totals.
    let mut second = ReplayAndUpstreamSource {
        remaining: 3,
        last_replay: Duration::ZERO,
        upstream: crate::telemetry::UpstreamDecodeStats::default(),
        emit_upstream: true,
    };
    s.run(&mut second, u64::MAX, &AtomicBool::new(false), None)
        .unwrap();
    assert_eq!(
        s.export_report().upstream,
        Some(crate::telemetry::UpstreamDecodeStats {
            frames_decoded: 16,
            decode_ms: 24.0,
            hw_transfer_ms: 0.0,
            convert_ms: 4.0,
        })
    );

    // A subsequent source without upstream stats preserves previously accumulated totals.
    let mut plain = ReplayAndUpstreamSource {
        remaining: 1,
        last_replay: Duration::ZERO,
        upstream: crate::telemetry::UpstreamDecodeStats::default(),
        emit_upstream: false,
    };
    s.run(&mut plain, u64::MAX, &AtomicBool::new(false), None)
        .unwrap();
    assert_eq!(
        s.export_report().upstream,
        Some(crate::telemetry::UpstreamDecodeStats {
            frames_decoded: 16,
            decode_ms: 24.0,
            hw_transfer_ms: 0.0,
            convert_ms: 4.0,
        })
    );
}

#[test]
fn detector_error_throttles_track_cameras_independently_and_reset_on_recovery() {
    use crate::detect::detector::{YuvColor, YuvView};
    use crate::log_throttle::{LogThrottle, ThrottleEmission};

    struct ScriptedDetector {
        next_err: Arc<Mutex<[Option<&'static str>; 2]>>,
    }

    impl Detector for ScriptedDetector {
        fn name(&self) -> &'static str {
            "scripted"
        }

        fn detect(
            &mut self,
            camera: CameraIndex,
            _frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            match self.next_err.lock().unwrap()[camera] {
                Some(msg) => Err(DetectorError::InferenceFailed(msg.into())),
                None => Ok(Vec::new()),
            }
        }
    }

    let mut s = stereo_session();
    let next_err = Arc::new(Mutex::new([Some("oom"), None]));
    s.set_detector(Box::new(ScriptedDetector {
        next_err: next_err.clone(),
    }));

    let img = nv12_img((W, H), 16);
    let make_view = || {
        DetectorFrame::Yuv(YuvView::packed_nv12(
            W,
            H,
            img.y_plane(),
            img.uv_plane(),
            YuvColor::default(),
        ))
    };

    // Camera 0 fails 3 times while camera 1 succeeds each frame.
    for tick in 1_i64..=3 {
        let frames = [(0, make_view()), (1, make_view())];
        s.run_detection_frames(&frames, &[tick * 10, tick * 10])
            .unwrap();
    }
    assert_eq!(s.detector_error_throttles.len(), 2);
    assert_eq!(s.detector_error_throttles[1], LogThrottle::new());

    // 4th identical failure on camera 0 would emit occurrence=4, suppressed=1.
    let mut probe_cam0 = s.detector_error_throttles[0];
    assert_eq!(
        probe_cam0.record_args(format_args!(
            "scripted: {}",
            DetectorError::InferenceFailed("oom".into())
        )),
        Some(ThrottleEmission {
            occurrence: 4,
            suppressed: 1,
        })
    );

    // Camera 0 succeeds -> its throttle resets.
    next_err.lock().unwrap()[0] = None;
    let frames = [(0, make_view()), (1, make_view())];
    s.run_detection_frames(&frames, &[40, 40]).unwrap();
    assert_eq!(s.detector_error_throttles[0], LogThrottle::new());

    // Failing again starts fresh at occurrence 1 (so a second identical failure emits occurrence 2).
    next_err.lock().unwrap()[0] = Some("oom");
    let frames = [(0, make_view()), (1, make_view())];
    s.run_detection_frames(&frames, &[50, 50]).unwrap();
    let mut after_reentry = s.detector_error_throttles[0];
    assert_eq!(
        after_reentry.record_args(format_args!(
            "scripted: {}",
            DetectorError::InferenceFailed("oom".into())
        )),
        Some(ThrottleEmission {
            occurrence: 2,
            suppressed: 0,
        })
    );

    // Message change resets immediately to occurrence 1 for the new message.
    next_err.lock().unwrap()[0] = Some("timeout");
    let frames = [(0, make_view()), (1, make_view())];
    s.run_detection_frames(&frames, &[60, 60]).unwrap();
    let mut after_change = s.detector_error_throttles[0];
    assert_eq!(
        after_change.record_args(format_args!(
            "scripted: {}",
            DetectorError::InferenceFailed("timeout".into())
        )),
        Some(ThrottleEmission {
            occurrence: 2,
            suppressed: 0,
        })
    );
}

#[test]
fn cpu_session_negotiates_planar_yuv420p_and_falls_back_to_nv12_for_mixed_sinks() {
    type CapturedFmt = Arc<Mutex<Vec<(PixelFormat, Vec<u8>)>>>;
    struct CaptureSink {
        name: &'static str,
        prefer_yuv420p: bool,
        frames: CapturedFmt,
    }
    impl OutputSink for CaptureSink {
        fn name(&self) -> &str {
            self.name
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn prefers_yuv420p(&self) -> bool {
            self.prefer_yuv420p
        }
        fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.frames
                .lock()
                .unwrap()
                .push((frame.format, frame.data.to_vec()));
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let mut s = stereo_session();
    let planar_out = Arc::new(Mutex::new(Vec::new()));
    let nv12_out = Arc::new(Mutex::new(Vec::new()));
    let mut y = vec![0u8; (W * H) as usize];
    for (i, b) in y.iter_mut().enumerate() {
        *b = 32 + ((i * 13) % 180) as u8;
    }
    let u = vec![96u8; ((W / 2) * (H / 2)) as usize];
    let v = vec![164u8; ((W / 2) * (H / 2)) as usize];
    let img = Arc::new(Yuv420pData {
        size: (W, H),
        y,
        u,
        v,
    });
    let frame = FrameSet::Yuv420p(vec![img.clone(), img]);

    // 1. Only a planar-preferring sink attached -> receives PixelFormat::Yuv420p.
    s.add_sink(
        Box::new(CaptureSink {
            name: "planar",
            prefer_yuv420p: true,
            frames: planar_out.clone(),
        }),
        SinkOptions::threaded(4),
    )
    .unwrap();
    s.render_frame(&frame, RenderPose::default(), Some(0))
        .unwrap();

    // 2. Attach an Nv12-only sink alongside -> both receive PixelFormat::Nv12.
    s.add_sink(
        Box::new(CaptureSink {
            name: "nv12",
            prefer_yuv420p: false,
            frames: nv12_out.clone(),
        }),
        SinkOptions::threaded(4),
    )
    .unwrap();
    s.render_frame(&frame, RenderPose::default(), Some(33_333))
        .unwrap();
    s.finish_sinks().unwrap();

    let p_frames = planar_out.lock().unwrap();
    let n_frames = nv12_out.lock().unwrap();
    assert_eq!(p_frames.len(), 2);
    assert_eq!(n_frames.len(), 1);
    assert_eq!(p_frames[0].0, PixelFormat::Yuv420p);
    assert_eq!(p_frames[1].0, PixelFormat::Nv12);
    assert_eq!(n_frames[0].0, PixelFormat::Nv12);

    // Verify planar Y/U/V bytes match NV12 Y and interleaved UV byte-for-byte.
    let y_len = (W * H) as usize;
    let uv_len = y_len / 4;
    let planar_bytes = &p_frames[0].1;
    let nv12_bytes = &p_frames[1].1;
    assert_eq!(&planar_bytes[..y_len], &nv12_bytes[..y_len]);
    let u_plane = &planar_bytes[y_len..y_len + uv_len];
    let v_plane = &planar_bytes[y_len + uv_len..];
    for i in 0..uv_len {
        assert_eq!(u_plane[i], nv12_bytes[y_len + i * 2]);
        assert_eq!(v_plane[i], nv12_bytes[y_len + i * 2 + 1]);
    }
}

#[test]
fn two_pass_lookahead_matches_in_memory_and_enforces_modes() {
    use crate::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
    use crate::detect::mapped_detection::MappedDetection;
    use crate::detect::panner::{PanContext, Panner};
    use crate::detect::pipeline_event::{PipelineEvent, PipelineEventSink};
    use crate::detect::tracker::{TrackState, TrackedEntity, Tracker, WorldState};
    use crate::geometry::WorldPose;

    struct SeekableSource {
        total: u64,
        cursor: u64,
        live: bool,
        seeks: Arc<Mutex<Vec<u64>>>,
        stride: usize,
        stride_origin: u64,
        skipped_in_analysis: Arc<Mutex<u64>>,
    }

    impl SeekableSource {
        fn new(total: u64, live: bool) -> (Self, Arc<Mutex<Vec<u64>>>) {
            let seeks = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    total,
                    cursor: 0,
                    live,
                    seeks: seeks.clone(),
                    stride: 1,
                    stride_origin: 0,
                    skipped_in_analysis: Arc::new(Mutex::new(0)),
                },
                seeks,
            )
        }
    }

    impl FrameSource for SeekableSource {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                layout: StreamLayout::separate(vec![(W, H); 2]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: Some(self.total),
            }
        }
        fn is_live(&self) -> bool {
            self.live
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            if self.cursor >= self.total {
                return Ok(None);
            }
            let i = self.cursor as usize;
            self.cursor += 1;
            let l = (40 + (i * 11) % 160) as u8;
            let r = (70 + (i * 19) % 150) as u8;
            Ok(Some(SourceFrame::untimed(yuv_frame(&[l, r], false))))
        }
        fn seek(&mut self, frame: u64) -> Result<(), SourceError> {
            self.seeks.lock().unwrap().push(frame);
            self.cursor = frame;
            self.stride_origin = frame;
            Ok(())
        }
        fn seek_position(&self) -> Option<u64> {
            (!self.live).then_some(self.cursor)
        }
        fn set_analysis_stride(&mut self, stride: usize) {
            self.stride = stride.max(1);
        }
        fn next_analysis_frame(
            &mut self,
        ) -> Result<Option<crate::source::AnalysisFrame>, SourceError> {
            if self.cursor >= self.total {
                return Ok(None);
            }
            let offset = self.cursor.saturating_sub(self.stride_origin);
            if self.stride > 1 && !offset.is_multiple_of(self.stride as u64) {
                self.cursor += 1;
                *self.skipped_in_analysis.lock().unwrap() += 1;
                return Ok(Some(crate::source::AnalysisFrame::Skipped {
                    pts_us: None,
                    capture: None,
                }));
            }
            Ok(self.next_frame()?.map(crate::source::AnalysisFrame::Frame))
        }
    }

    struct LumaDetector;
    impl Detector for LumaDetector {
        fn name(&self) -> &'static str {
            "luma-test"
        }
        fn detect(
            &mut self,
            camera: usize,
            frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            let luma = match frame {
                DetectorFrame::Yuv(y) => y.y_plane()[0],
                _ => return Err(DetectorError::UnsupportedFrameKind),
            };
            Ok(vec![Detection {
                camera,
                class_id: 0,
                confidence: 0.9,
                center_x: 0.25 + (f32::from(luma) / 512.0),
                center_y: 0.5,
                width: 0.05,
                height: 0.05,
            }])
        }
    }

    struct EchoTracker;
    impl Tracker for EchoTracker {
        fn update(
            &mut self,
            detections: &[MappedDetection],
            fresh_cameras: &[usize],
            _timestamp_ms: f64,
        ) -> Vec<TrackedEntity> {
            detections
                .iter()
                .filter_map(|d| {
                    let pos = d.position?;
                    Some(TrackedEntity {
                        id: d.camera as u64,
                        class_id: d.class_id,
                        yaw: pos.yaw,
                        pitch: pos.pitch,
                        confidence: d.confidence,
                        state: if fresh_cameras.contains(&d.camera) {
                            TrackState::Tracking
                        } else {
                            TrackState::Coasting
                        },
                        age_frames: 1,
                        origin: d.camera,
                    })
                })
                .collect()
        }
        fn reset(&mut self) {}
        fn class_id(&self) -> u16 {
            0
        }
    }

    struct FutureMeanPanner {
        future_lens: Arc<Mutex<Vec<usize>>>,
    }
    impl Panner for FutureMeanPanner {
        fn decide(&mut self, world: &WorldState, ctx: &PanContext<'_>) -> WorldPose {
            self.decide_with_lookahead(world, &[], ctx)
        }
        fn decide_with_lookahead(
            &mut self,
            world: &WorldState,
            future: &[WorldState],
            _ctx: &PanContext<'_>,
        ) -> WorldPose {
            self.future_lens.lock().unwrap().push(future.len());
            let mut sum = 0.0f32;
            let mut count = 0usize;
            for w in std::iter::once(world).chain(future.iter()) {
                for p in &w.players {
                    sum += p.yaw;
                    count += 1;
                }
            }
            WorldPose {
                yaw: if count > 0 { sum / count as f32 } else { 0.0 },
                pitch: 0.0,
                fov_degrees: 60.0,
            }
        }
        fn reset(&mut self) {}
    }

    struct EventCap(Arc<Mutex<Vec<(u64, WorldPose)>>>);
    impl PipelineEventSink for EventCap {
        fn emit(&mut self, event: PipelineEvent) {
            if let PipelineEvent::PanDecision { frame_index, pose } = event {
                self.0.lock().unwrap().push((frame_index, pose));
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let run_case = |policy: LookaheadPolicy, budget: usize, start_frame: u64, limit: u64| {
        let mut s = stereo_session();
        s.set_detector(Box::new(LumaDetector));
        s.set_detection_interval(2);
        s.set_player_tracker(Box::new(EchoTracker));
        let future_lens = Arc::new(Mutex::new(Vec::new()));
        s.set_panner(Box::new(FutureMeanPanner {
            future_lens: future_lens.clone(),
        }));
        let events = Arc::new(Mutex::new(Vec::new()));
        s.set_event_sink(Box::new(EventCap(events.clone())));
        s.set_lookahead(4, budget);
        s.set_lookahead_policy(policy);

        let (sink, captured, _) = TestSink::new("out");
        s.add_sink(Box::new(sink), SinkOptions::inline_lossy())
            .unwrap();

        let (mut src, seeks) = SeekableSource::new(20, false);
        if start_frame > 0 {
            src.seek(start_frame).unwrap();
            seeks.lock().unwrap().clear();
        }
        s.prepare_lookahead(&src).unwrap();
        let phases = Arc::new(Mutex::new(Vec::new()));
        let phases_cb = phases.clone();
        let cb: ProgressCallback = Box::new(move |p| {
            phases_cb
                .lock()
                .unwrap()
                .push((p.phase, p.frames_completed));
        });
        let res = s
            .run(&mut src, limit, &AtomicBool::new(false), Some(cb))
            .unwrap();
        assert_eq!(src.stride, 1, "analysis stride must be restored after run");
        if s.lookahead_mode() == LookaheadMode::TwoPass {
            assert!(
                *src.skipped_in_analysis.lock().unwrap() > 0,
                "Pass 1 with detection_interval=2 must skip non-due pixel delivery"
            );
        }
        s.finish().unwrap();
        let report = s.export_report();
        let snap = s.telemetry_snapshot();
        (
            res,
            s.lookahead_mode(),
            report,
            snap,
            captured.lock().unwrap().clone(),
            events.lock().unwrap().clone(),
            future_lens.lock().unwrap().clone(),
            phases.lock().unwrap().clone(),
            seeks.lock().unwrap().clone(),
        )
    };

    // Compare InMemory vs Auto (tiny budget -> TwoPass) vs explicit TwoPass with start_frame=3, limit=10.
    let (res_mem, strat_mem, rep_mem, snap_mem, px_mem, ev_mem, fl_mem, ph_mem, sk_mem) =
        run_case(LookaheadPolicy::InMemory, 64 * 1024 * 1024, 3, 10);
    let (res_auto, strat_auto, rep_auto, snap_auto, px_auto, ev_auto, fl_auto, ph_auto, sk_auto) =
        run_case(LookaheadPolicy::Auto, 1, 3, 10);
    let (res_tp, strat_tp, rep_tp, snap_tp, px_tp, ev_tp, fl_tp, ph_tp, sk_tp) =
        run_case(LookaheadPolicy::TwoPass, 64 * 1024 * 1024, 3, 10);

    assert_eq!(res_mem.frames_processed, 10);
    assert_eq!(res_mem.completion, RunCompletion::Completed);
    assert_eq!(strat_mem, LookaheadMode::InMemory);
    assert_eq!(rep_mem.lookahead_mode, LookaheadMode::InMemory);
    assert_eq!(snap_mem.lookahead_mode, LookaheadMode::InMemory);
    assert_eq!(
        sk_mem,
        vec![13],
        "in-memory frame_limit with discarded lookahead must rewind to start_frame + rendered"
    );
    assert!(ph_mem.iter().all(|(p, _)| *p == RunPhase::Standard));

    for (res, strat, rep, snap, px, ev, fl, ph, sk) in [
        (
            res_auto, strat_auto, rep_auto, snap_auto, px_auto, ev_auto, fl_auto, ph_auto, sk_auto,
        ),
        (
            res_tp, strat_tp, rep_tp, snap_tp, px_tp, ev_tp, fl_tp, ph_tp, sk_tp,
        ),
    ] {
        assert_eq!(res.frames_processed, 10);
        assert_eq!(res.completion, RunCompletion::Completed);
        assert_eq!(strat, LookaheadMode::TwoPass);
        assert_eq!(rep.lookahead_mode, LookaheadMode::TwoPass);
        assert_eq!(snap.lookahead_mode, LookaheadMode::TwoPass);
        assert_eq!(
            rep.frames_discarded_lookahead,
            rep_mem.frames_discarded_lookahead
        );
        assert_eq!(rep.detection_invocations, rep_mem.detection_invocations);
        assert_eq!(sk, vec![3, 3], "must seek_exact before Pass 1 and Pass 2");
        assert_eq!(fl, fl_mem, "lookahead window sizes must match in-memory");
        assert_eq!(ev.len(), ev_mem.len());
        for ((ai, ap), (bi, bp)) in ev.iter().zip(&ev_mem) {
            assert_eq!(ai, bi);
            assert!((ap.yaw - bp.yaw).abs() < 1e-6);
            assert!((ap.pitch - bp.pitch).abs() < 1e-6);
        }
        assert_eq!(
            px, px_mem,
            "rendered output pixels must match byte-for-byte"
        );
        assert_eq!(
            ph.iter().filter(|(p, _)| *p == RunPhase::Analyze).count(),
            10
        );
        assert_eq!(
            ph.iter().filter(|(p, _)| *p == RunPhase::Render).count(),
            10
        );
    }

    // Strict InMemory fails upfront on tiny budget even with a seekable source.
    let mut strict = stereo_session();
    strict.set_lookahead(4, 1);
    strict.set_lookahead_policy(LookaheadPolicy::InMemory);
    let (src_seek, _) = SeekableSource::new(10, false);
    assert!(strict.prepare_lookahead(&src_seek).is_err());

    // Explicit TwoPass fails upfront on a live or non-seekable source.
    let mut tp_live = stereo_session();
    tp_live.set_lookahead(4, 64 * 1024 * 1024);
    tp_live.set_lookahead_policy(LookaheadPolicy::TwoPass);
    let (src_live, _) = SeekableSource::new(10, true);
    assert!(tp_live.prepare_lookahead(&src_live).is_err());
    assert!(tp_live.prepare_lookahead(&TestSource::stereo(10)).is_err());

    // Cancellation during Pass 1 renders zero frames and rewinds back to rewind_position.
    let mut cancel_s = stereo_session();
    cancel_s.set_lookahead(4, 1);
    cancel_s.set_lookahead_policy(LookaheadPolicy::Auto);
    let (mut cancel_src, cancel_seeks) = SeekableSource::new(20, false);
    let flag = Arc::new(AtomicBool::new(false));
    let flag_cb = flag.clone();
    let cb: ProgressCallback = Box::new(move |p| {
        if p.phase == RunPhase::Analyze && p.frames_completed >= 2 {
            flag_cb.store(true, Ordering::Relaxed);
        }
    });
    let cancel_res = cancel_s.run(&mut cancel_src, 20, &flag, Some(cb)).unwrap();
    assert_eq!(cancel_res.completion, RunCompletion::Cancelled);
    assert_eq!(cancel_res.frames_processed, 0);
    assert_eq!(*cancel_seeks.lock().unwrap(), vec![0, 0]);
    assert_eq!(cancel_src.seek_position(), Some(0));
    assert_eq!(
        cancel_src.stride, 1,
        "analysis stride must reset to 1 after Pass 1 cancellation"
    );

    // Cumulative frame_limit parity: a session already at frame 3 with limit 8 renders 5 more.
    let mut cum_s = stereo_session();
    cum_s
        .run(&mut TestSource::stereo(3), 3, &AtomicBool::new(false), None)
        .unwrap();
    assert_eq!(cum_s.frame_count(), 3);
    cum_s.set_lookahead(3, 1);
    cum_s.set_lookahead_policy(LookaheadPolicy::Auto);
    let (mut cum_src, _) = SeekableSource::new(20, false);
    let cum_res = cum_s
        .run(&mut cum_src, 8, &AtomicBool::new(false), None)
        .unwrap();
    assert_eq!(cum_res.frames_processed, 8);
    assert_eq!(cum_s.frame_count(), 8);
}

#[test]
fn packet_ring_lookahead_matches_in_memory_and_handles_vbr_burst_and_cancel() {
    use crate::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
    use crate::detect::mapped_detection::MappedDetection;
    use crate::detect::panner::{PanContext, Panner};
    use crate::detect::pipeline_event::{PipelineEvent, PipelineEventSink};
    use crate::detect::tracker::{TrackState, TrackedEntity, Tracker, WorldState};
    use crate::geometry::WorldPose;

    struct RingSource {
        total: u64,
        start: u64,
        analysis_cursor: u64,
        render_cursor: u64,
        ring_enabled: bool,
        max_ring_lead: Option<u64>,
        stride: usize,
        skipped_in_analysis: Arc<Mutex<u64>>,
        disable_count: Arc<Mutex<usize>>,
        cancel_on_render_frame: Option<(u64, Arc<AtomicBool>)>,
    }

    impl RingSource {
        fn new(total: u64, start: u64, max_ring_lead: Option<u64>) -> Self {
            Self {
                total,
                start,
                analysis_cursor: start,
                render_cursor: start,
                ring_enabled: false,
                max_ring_lead,
                stride: 1,
                skipped_in_analysis: Arc::new(Mutex::new(0)),
                disable_count: Arc::new(Mutex::new(0)),
                cancel_on_render_frame: None,
            }
        }

        fn make_frame(idx: u64) -> SourceFrame {
            let i = idx as usize;
            let l = (36 + (i * 13) % 170) as u8;
            let r = (64 + (i * 17) % 155) as u8;
            SourceFrame::untimed(yuv_frame(&[l, r], false))
        }
    }

    impl FrameSource for RingSource {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                layout: StreamLayout::separate(vec![(W, H); 2]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: Some(self.total),
            }
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            if let Some((frame_no, ref flag)) = self.cancel_on_render_frame
                && self.render_cursor == frame_no
            {
                flag.store(true, Ordering::Relaxed);
                return Ok(None);
            }
            if self.render_cursor >= self.total {
                return Ok(None);
            }
            let idx = self.render_cursor;
            self.render_cursor += 1;
            Ok(Some(Self::make_frame(idx)))
        }
        fn seek(&mut self, frame: u64) -> Result<(), SourceError> {
            self.start = frame;
            self.analysis_cursor = frame;
            self.render_cursor = frame;
            Ok(())
        }
        fn seek_position(&self) -> Option<u64> {
            Some(self.render_cursor)
        }
        fn set_analysis_stride(&mut self, stride: usize) {
            self.stride = stride.max(1);
        }
        fn next_analysis_frame(
            &mut self,
        ) -> Result<Option<crate::source::AnalysisFrame>, SourceError> {
            let cursor = if self.ring_enabled {
                &mut self.analysis_cursor
            } else {
                &mut self.render_cursor
            };
            if *cursor >= self.total {
                return Ok(None);
            }
            let idx = *cursor;
            *cursor += 1;
            let offset = idx.saturating_sub(self.start);
            if self.stride > 1 && !offset.is_multiple_of(self.stride as u64) {
                *self.skipped_in_analysis.lock().unwrap() += 1;
                return Ok(Some(crate::source::AnalysisFrame::Skipped {
                    pts_us: None,
                    capture: None,
                }));
            }
            Ok(Some(crate::source::AnalysisFrame::Frame(Self::make_frame(
                idx,
            ))))
        }
        fn supports_packet_ring(&self) -> bool {
            true
        }
        fn enable_packet_ring(&mut self, _max_compressed_bytes: usize) -> Result<(), SourceError> {
            self.ring_enabled = true;
            self.start = self.render_cursor;
            self.analysis_cursor = self.render_cursor;
            Ok(())
        }
        fn disable_packet_ring(&mut self) {
            if self.ring_enabled {
                self.ring_enabled = false;
                *self.disable_count.lock().unwrap() += 1;
            }
        }
        fn packet_ring_budget_full(&self) -> bool {
            self.max_ring_lead
                .is_some_and(|lead| self.analysis_cursor.saturating_sub(self.render_cursor) >= lead)
        }
    }

    struct LumaDetector;
    impl Detector for LumaDetector {
        fn name(&self) -> &'static str {
            "luma-ring-test"
        }
        fn detect(
            &mut self,
            camera: usize,
            frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            let luma = match frame {
                DetectorFrame::Yuv(y) => y.y_plane()[0],
                _ => return Err(DetectorError::UnsupportedFrameKind),
            };
            Ok(vec![Detection {
                camera,
                class_id: 0,
                confidence: 0.9,
                center_x: 0.25 + (f32::from(luma) / 512.0),
                center_y: 0.5,
                width: 0.05,
                height: 0.05,
            }])
        }
    }

    struct EchoTracker;
    impl Tracker for EchoTracker {
        fn update(
            &mut self,
            detections: &[MappedDetection],
            fresh_cameras: &[usize],
            _timestamp_ms: f64,
        ) -> Vec<TrackedEntity> {
            detections
                .iter()
                .filter_map(|d| {
                    let pos = d.position?;
                    Some(TrackedEntity {
                        id: d.camera as u64,
                        class_id: d.class_id,
                        yaw: pos.yaw,
                        pitch: pos.pitch,
                        confidence: d.confidence,
                        state: if fresh_cameras.contains(&d.camera) {
                            TrackState::Tracking
                        } else {
                            TrackState::Coasting
                        },
                        age_frames: 1,
                        origin: d.camera,
                    })
                })
                .collect()
        }
        fn reset(&mut self) {}
        fn class_id(&self) -> u16 {
            0
        }
    }

    struct RecordingPanner {
        future_lens: Arc<Mutex<Vec<usize>>>,
        pan_indices: Arc<Mutex<Vec<u64>>>,
    }
    impl Panner for RecordingPanner {
        fn decide(&mut self, world: &WorldState, ctx: &PanContext<'_>) -> WorldPose {
            self.decide_with_lookahead(world, &[], ctx)
        }
        fn decide_with_lookahead(
            &mut self,
            world: &WorldState,
            future: &[WorldState],
            ctx: &PanContext<'_>,
        ) -> WorldPose {
            self.future_lens.lock().unwrap().push(future.len());
            self.pan_indices.lock().unwrap().push(ctx.frame_index);
            let mut sum = 0.0f32;
            let mut count = 0usize;
            for w in std::iter::once(world).chain(future.iter()) {
                for p in &w.players {
                    sum += p.yaw;
                    count += 1;
                }
            }
            WorldPose {
                yaw: if count > 0 { sum / count as f32 } else { 0.0 },
                pitch: 0.0,
                fov_degrees: 60.0,
            }
        }
        fn reset(&mut self) {}
    }

    struct EventCap(Arc<Mutex<Vec<(u64, WorldPose)>>>);
    impl PipelineEventSink for EventCap {
        fn emit(&mut self, event: PipelineEvent) {
            if let PipelineEvent::PanDecision { frame_index, pose } = event {
                self.0.lock().unwrap().push((frame_index, pose));
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let run_case =
        |policy: LookaheadPolicy, img_budget: usize, ring_budget: usize, max_lead: Option<u64>| {
            let mut s = stereo_session();
            s.set_detector(Box::new(LumaDetector));
            s.set_detection_interval(2);
            s.set_player_tracker(Box::new(EchoTracker));
            let future_lens = Arc::new(Mutex::new(Vec::new()));
            let pan_indices = Arc::new(Mutex::new(Vec::new()));
            s.set_panner(Box::new(RecordingPanner {
                future_lens: future_lens.clone(),
                pan_indices: pan_indices.clone(),
            }));
            let events = Arc::new(Mutex::new(Vec::new()));
            s.set_event_sink(Box::new(EventCap(events.clone())));
            s.set_lookahead(4, img_budget);
            s.set_packet_ring_budget(ring_budget);
            s.set_lookahead_policy(policy);

            let (sink, captured, _) = TestSink::new("ring_out");
            s.add_sink(Box::new(sink), SinkOptions::inline_lossy())
                .unwrap();

            let mut src = RingSource::new(20, 3, max_lead);
            s.prepare_lookahead(&src).unwrap();
            let res = s.run(&mut src, 10, &AtomicBool::new(false), None).unwrap();
            assert_eq!(src.stride, 1, "analysis stride must reset after run");
            assert!(!src.ring_enabled, "packet ring must disable via RAII guard");
            if s.lookahead_mode() == LookaheadMode::PacketRing {
                assert_eq!(*src.disable_count.lock().unwrap(), 1);
                assert!(*src.skipped_in_analysis.lock().unwrap() > 0);
            }
            s.finish().unwrap();
            let report = s.export_report();
            (
                res,
                s.lookahead_mode(),
                report,
                captured.lock().unwrap().clone(),
                events.lock().unwrap().clone(),
                future_lens.lock().unwrap().clone(),
            )
        };

    let (res_mem, mode_mem, rep_mem, px_mem, ev_mem, fl_mem) = run_case(
        LookaheadPolicy::InMemory,
        64 * 1024 * 1024,
        64 * 1024 * 1024,
        None,
    );
    // Explicit PacketRing
    let (res_pr, mode_pr, rep_pr, px_pr, ev_pr, fl_pr) =
        run_case(LookaheadPolicy::PacketRing, 1, 64 * 1024 * 1024, None);
    // 3-tier Auto: InMemory fails (1 B) -> admits PacketRing (64 MiB)
    let (res_auto_pr, mode_auto_pr, rep_auto_pr, px_auto_pr, ev_auto_pr, fl_auto_pr) =
        run_case(LookaheadPolicy::Auto, 1, 64 * 1024 * 1024, None);
    // 3-tier Auto: both InMemory (1 B) and PacketRing (1 B < MIN) fail -> falls through to TwoPass
    let (res_auto_tp, mode_auto_tp, rep_auto_tp, px_auto_tp, ev_auto_tp, fl_auto_tp) =
        run_case(LookaheadPolicy::Auto, 1, 1, None);

    assert_eq!(mode_mem, LookaheadMode::InMemory);
    assert_eq!(mode_pr, LookaheadMode::PacketRing);
    assert_eq!(mode_auto_pr, LookaheadMode::PacketRing);
    assert_eq!(mode_auto_tp, LookaheadMode::TwoPass);
    assert_eq!(res_mem.frames_processed, 10);

    for (res, rep, px, ev, fl) in [
        (res_pr, rep_pr, px_pr, ev_pr, fl_pr),
        (res_auto_pr, rep_auto_pr, px_auto_pr, ev_auto_pr, fl_auto_pr),
        (res_auto_tp, rep_auto_tp, px_auto_tp, ev_auto_tp, fl_auto_tp),
    ] {
        assert_eq!(res.frames_processed, 10);
        assert_eq!(res.completion, RunCompletion::Completed);
        assert_eq!(
            rep.frames_discarded_lookahead,
            rep_mem.frames_discarded_lookahead
        );
        assert_eq!(rep.detection_invocations, rep_mem.detection_invocations);
        assert_eq!(fl, fl_mem);
        assert_eq!(ev.len(), ev_mem.len());
        for ((ai, ap), (bi, bp)) in ev.iter().zip(&ev_mem) {
            assert_eq!(ai, bi);
            assert!((ap.yaw - bp.yaw).abs() < 1e-6);
        }
        assert_eq!(px, px_mem);
    }

    // VBR burst backpressure: cap lead to 2 frames (< lookahead 4); run still drains all 10 frames.
    let (res_vbr, mode_vbr, _rep_vbr, px_vbr, _ev_vbr, fl_vbr) =
        run_case(LookaheadPolicy::PacketRing, 1, 64 * 1024 * 1024, Some(2));
    assert_eq!(mode_vbr, LookaheadMode::PacketRing);
    assert_eq!(res_vbr.frames_processed, 10);
    assert_eq!(res_vbr.completion, RunCompletion::Completed);
    assert_eq!(px_vbr.len(), 10);
    assert!(
        fl_vbr.iter().all(|&len| len <= 2),
        "VBR burst caps future depth cleanly"
    );

    // Explicit PacketRing fails upfront when unsupported or below minimum budget.
    let mut unsupported = stereo_session();
    unsupported.set_lookahead(4, 1);
    unsupported.set_lookahead_policy(LookaheadPolicy::PacketRing);
    assert!(
        unsupported
            .prepare_lookahead(&TestSource::stereo(10))
            .is_err()
    );

    let mut tiny_ring = stereo_session();
    tiny_ring.set_lookahead(4, 1);
    tiny_ring.set_packet_ring_budget(1);
    tiny_ring.set_lookahead_policy(LookaheadPolicy::PacketRing);
    assert!(
        tiny_ring
            .prepare_lookahead(&RingSource::new(10, 0, None))
            .is_err()
    );

    // Cancellation during render cursor acquisition must not advance panner,
    // leave speculative tracker updates applied, or desync source position.
    struct StatefulAgeTracker {
        age: u64,
        resets: Arc<Mutex<usize>>,
        observed_ages: Arc<Mutex<Vec<u64>>>,
    }
    impl Tracker for StatefulAgeTracker {
        fn update(
            &mut self,
            _detections: &[MappedDetection],
            _fresh_cameras: &[usize],
            _timestamp_ms: f64,
        ) -> Vec<TrackedEntity> {
            self.age += 1;
            self.observed_ages.lock().unwrap().push(self.age);
            vec![TrackedEntity {
                id: 0,
                class_id: 0,
                yaw: 0.0,
                pitch: 0.0,
                confidence: 0.9,
                state: TrackState::Tracking,
                age_frames: self.age,
                origin: 0,
            }]
        }
        fn reset(&mut self) {
            self.age = 0;
            *self.resets.lock().unwrap() += 1;
        }
        fn class_id(&self) -> u16 {
            0
        }
    }

    let mut cancel_s = stereo_session();
    let pan_indices = Arc::new(Mutex::new(Vec::new()));
    let tracker_resets = Arc::new(Mutex::new(0));
    let tracker_ages = Arc::new(Mutex::new(Vec::new()));
    cancel_s.set_player_tracker(Box::new(StatefulAgeTracker {
        age: 0,
        resets: tracker_resets.clone(),
        observed_ages: tracker_ages.clone(),
    }));
    cancel_s.set_panner(Box::new(RecordingPanner {
        future_lens: Arc::new(Mutex::new(Vec::new())),
        pan_indices: pan_indices.clone(),
    }));
    cancel_s.set_lookahead(3, 1);
    cancel_s.set_packet_ring_budget(64 * 1024 * 1024);
    cancel_s.set_lookahead_policy(LookaheadPolicy::PacketRing);
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let mut cancel_src = RingSource::new(15, 0, None);
    cancel_src.cancel_on_render_frame = Some((2, cancel_flag.clone()));
    let r1 = cancel_s
        .run(&mut cancel_src, 15, &cancel_flag, None)
        .unwrap();
    assert_eq!(r1.completion, RunCompletion::Cancelled);
    assert_eq!(r1.frames_processed, 2);
    assert_eq!(cancel_src.render_cursor, 2);
    assert_eq!(*pan_indices.lock().unwrap(), vec![0, 1]);
    assert_eq!(
        *tracker_resets.lock().unwrap(),
        1,
        "discarded speculative analysis frames must reset tracker state"
    );
    assert!(!cancel_src.ring_enabled);
    assert_eq!(cancel_src.stride, 1);

    // Reusing the session after cancellation continues cleanly from frame 2 with reset tracker age.
    tracker_ages.lock().unwrap().clear();
    cancel_flag.store(false, Ordering::Relaxed);
    cancel_src.cancel_on_render_frame = None;
    let r2 = cancel_s
        .run(&mut cancel_src, 5, &cancel_flag, None)
        .unwrap();
    assert_eq!(r2.completion, RunCompletion::Completed);
    assert_eq!(r2.frames_processed, 5);
    assert_eq!(*pan_indices.lock().unwrap(), vec![0, 1, 2, 3, 4]);
    assert_eq!(
        tracker_ages.lock().unwrap()[0],
        1,
        "resumed run must start cleanly without stale speculative tracker age"
    );
}

#[test]
fn in_memory_and_two_pass_cancel_and_limit_rewind_source_and_reset_trackers() {
    struct CountingTracker {
        resets: Arc<Mutex<u32>>,
        age: u64,
    }
    impl Tracker for CountingTracker {
        fn update(
            &mut self,
            _detections: &[MappedDetection],
            _fresh_cameras: &[usize],
            _timestamp_ms: f64,
        ) -> Vec<TrackedEntity> {
            self.age += 1;
            vec![TrackedEntity {
                id: 0,
                class_id: 0,
                yaw: 0.0,
                pitch: 0.0,
                confidence: 0.9,
                state: TrackState::Tracking,
                age_frames: self.age,
                origin: 0,
            }]
        }
        fn reset(&mut self) {
            self.age = 0;
            *self.resets.lock().unwrap() += 1;
        }
        fn class_id(&self) -> u16 {
            0
        }
    }

    struct PassThroughPanner;
    impl Panner for PassThroughPanner {
        fn decide(&mut self, _world: &WorldState, _ctx: &PanContext<'_>) -> WorldPose {
            WorldPose::default()
        }
        fn reset(&mut self) {}
    }

    struct SeekableTestSource {
        info: SourceInfo,
        total: u64,
        pos: u64,
        seek_exact_calls: u32,
    }
    impl SeekableTestSource {
        fn new(total: u64) -> Self {
            Self {
                info: SourceInfo {
                    layout: StreamLayout::separate(vec![(W, H), (W, H)]),
                    fps: 30.0,
                    fps_rational: Some((30, 1)),
                    total_frames: Some(total),
                },
                total,
                pos: 0,
                seek_exact_calls: 0,
            }
        }
    }
    impl FrameSource for SeekableTestSource {
        fn info(&self) -> SourceInfo {
            self.info.clone()
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            if self.pos >= self.total {
                return Ok(None);
            }
            let idx = self.pos;
            self.pos += 1;
            let frame = |bias: u8| Yuv420pData {
                size: (W, H),
                y: vec![bias.wrapping_add(idx as u8); (W * H) as usize],
                u: vec![128; ((W / 2) * (H / 2)) as usize],
                v: vec![128; ((W / 2) * (H / 2)) as usize],
            };
            Ok(Some(SourceFrame {
                images: FrameSet::Yuv420p(vec![Arc::new(frame(10)), Arc::new(frame(100))]),
                pts_us: Some((idx as i64) * 33_333),
                capture: None,
            }))
        }
        fn seek_position(&self) -> Option<u64> {
            Some(self.pos)
        }
        fn seek_exact(&mut self, frame: u64) -> Result<(), SourceError> {
            self.seek_exact_calls += 1;
            self.pos = frame.min(self.total);
            Ok(())
        }
    }

    // 1. InMemory frame_limit discards prefetched frames -> resets tracker and rewinds source.
    let mut mem_s = stereo_session();
    let resets = Arc::new(Mutex::new(0u32));
    mem_s.set_player_tracker(Box::new(CountingTracker {
        resets: resets.clone(),
        age: 0,
    }));
    mem_s.set_panner(Box::new(PassThroughPanner));
    mem_s.set_lookahead(10, 64 * 1024 * 1024);
    mem_s.set_lookahead_policy(LookaheadPolicy::InMemory);
    let mut src = SeekableTestSource::new(40);
    let no_cancel = AtomicBool::new(false);
    let r1 = mem_s.run(&mut src, 10, &no_cancel, None).unwrap();
    assert_eq!(r1.frames_processed, 10);
    assert_eq!(src.seek_position(), Some(10));
    assert_eq!(*resets.lock().unwrap(), 1);
    let r2 = mem_s.run(&mut src, 40, &no_cancel, None).unwrap();
    assert_eq!(r2.frames_processed, 40);
    assert_eq!(src.seek_position(), Some(40));

    // 2. TwoPass Pass-1 cancel rewinds source back to start_pos (5) so resume covers 5..40 cleanly.
    let mut tp_s = stereo_session();
    let tp_resets = Arc::new(Mutex::new(0u32));
    tp_s.set_player_tracker(Box::new(CountingTracker {
        resets: tp_resets.clone(),
        age: 0,
    }));
    tp_s.set_panner(Box::new(PassThroughPanner));
    tp_s.set_lookahead(10, 64 * 1024 * 1024);
    tp_s.set_lookahead_policy(LookaheadPolicy::TwoPass);
    let mut tp_src = SeekableTestSource::new(40);
    tp_src.seek_exact(5).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_cb = cancel.clone();
    let c1 = tp_s
        .run(
            &mut tp_src,
            35,
            &cancel,
            Some(Box::new(move |p| {
                if p.phase == RunPhase::Analyze && p.frames_completed >= 5 {
                    cancel_cb.store(true, Ordering::Relaxed);
                }
            })),
        )
        .unwrap();
    assert_eq!(c1.completion, RunCompletion::Cancelled);
    assert_eq!(c1.frames_processed, 0);
    assert_eq!(
        tp_src.seek_position(),
        Some(5),
        "Pass-1 cancel must rewind source back to rewind_position"
    );
    cancel.store(false, Ordering::Relaxed);
    let c2 = tp_s.run(&mut tp_src, 35, &cancel, None).unwrap();
    assert_eq!(c2.completion, RunCompletion::Completed);
    assert_eq!(c2.frames_processed, 35);

    // 3. lookahead == 0 cancel in on_progress (seek_position == expected_pos, discarded == 0)
    //    must still call seek_exact so background decode workers observing `interrupted` are
    //    torn down cleanly before the next resumed run.
    let mut zero_s = stereo_session();
    zero_s.set_lookahead(0, 64 * 1024 * 1024);
    zero_s.set_lookahead_policy(LookaheadPolicy::InMemory);
    let mut zero_src = SeekableTestSource::new(20);
    let zero_cancel = Arc::new(AtomicBool::new(false));
    let zero_cb = zero_cancel.clone();
    let z1 = zero_s
        .run(
            &mut zero_src,
            20,
            &zero_cancel,
            Some(Box::new(move |p| {
                if p.frames_completed >= 3 {
                    zero_cb.store(true, Ordering::Relaxed);
                }
            })),
        )
        .unwrap();
    assert_eq!(z1.completion, RunCompletion::Cancelled);
    assert_eq!(z1.frames_processed, 3);
    assert_eq!(zero_src.seek_position(), Some(3));
    assert_eq!(
        zero_src.seek_exact_calls, 1,
        "lookahead=0 cancel must still call seek_exact to tear down interrupted workers"
    );
    zero_cancel.store(false, Ordering::Relaxed);
    let z2 = zero_s.run(&mut zero_src, 20, &zero_cancel, None).unwrap();
    assert_eq!(z2.completion, RunCompletion::Completed);
    assert_eq!(z2.frames_processed, 20);
}

#[test]
#[cfg(feature = "gpu")]
fn gpu_session_reuse_across_nv12_to_p010_rebuilds_lookahead_pool() {
    use crate::render::renderer::GpuPixelFormat;

    let Some(gpu) = gpu_or_skip() else { return };
    if !gpu
        .device()
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        return;
    }

    struct NativeFormatSource {
        formats: Vec<GpuPixelFormat>,
    }
    impl FrameSource for NativeFormatSource {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                layout: StreamLayout::separate(vec![(W, H); self.formats.len()]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: Some(5),
            }
        }
        fn is_gpu_resident(&self) -> bool {
            true
        }
        fn gpu_pixel_formats(&self) -> Vec<GpuPixelFormat> {
            self.formats.clone()
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            Ok(None)
        }
    }

    let mut s = gpu_session(
        &gpu,
        crate::render::renderer::InputFormat::Nv12,
        crate::gpu::OutputFormat::Rgba8Unorm,
    );
    s.set_lookahead_policy(LookaheadPolicy::Auto);
    s.set_lookahead(3, 64 * 1024 * 1024);

    let src_nv12 = NativeFormatSource {
        formats: vec![GpuPixelFormat::Nv12, GpuPixelFormat::Nv12],
    };
    s.prepare_lookahead(&src_nv12).unwrap();
    assert_eq!(s.lookahead_mode(), LookaheadMode::InMemory);

    // Reusing the same Session with P010 without calling set_lookahead must drain and rebuild
    // the lookahead pool cleanly rather than failing with a stale-format Config error.
    let src_p010 = NativeFormatSource {
        formats: vec![GpuPixelFormat::P010, GpuPixelFormat::P010],
    };
    s.prepare_lookahead(&src_p010).unwrap();
    assert_eq!(s.lookahead_mode(), LookaheadMode::InMemory);

    // Mixed [Nv12, P010] after [P010, P010] must also rebuild cleanly.
    let src_mixed = NativeFormatSource {
        formats: vec![GpuPixelFormat::Nv12, GpuPixelFormat::P010],
    };
    s.prepare_lookahead(&src_mixed).unwrap();
    assert_eq!(s.lookahead_mode(), LookaheadMode::InMemory);
}

#[test]
fn pipeline_delay_frames_and_ms_single_source_of_truth() {
    let mut s = stereo_session();
    assert_eq!(s.pipeline_delay_frames(), 0);
    assert_eq!(s.pipeline_delay_ms(30.0), 0.0);

    // Active lookahead via set_lookahead + prepare_lookahead.
    s.set_lookahead(45, 64 * 1024 * 1024);
    let src = TestSource::stereo(60);
    s.prepare_lookahead(&src).unwrap();
    assert_eq!(s.pipeline_delay_frames(), 45);
    assert!((s.pipeline_delay_ms(30.0) - 1500.0).abs() < 1e-9);
    assert!((s.pipeline_delay_ms(60.0) - 750.0).abs() < 1e-9);

    // Delivery delay adds directly on top of active lookahead and matches telemetry/export_report.
    s.delivery_delay_frames = 2;
    s.set_nominal_fps(30.0);
    assert_eq!(s.pipeline_delay_frames(), 47);
    let expected_ms = 47.0 * 1000.0 / 30.0;
    assert!((s.pipeline_delay_ms(30.0) - expected_ms).abs() < 1e-9);
    assert_eq!(s.telemetry_snapshot().pipeline_delay_frames, 47);
    assert_eq!(s.export_report().pipeline_delay_frames, 47);
    assert!((s.export_report().pipeline_delay_ms - expected_ms).abs() < 1e-9);

    // Invalid / non-positive FPS edge cases return 0.0 rather than NaN or Inf.
    for bad_fps in [0.0, -30.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(s.pipeline_delay_ms(bad_fps), 0.0, "bad fps={bad_fps}");
    }

    // Disabling lookahead drops back to delivery delay only.
    s.set_lookahead(0, 0);
    s.prepare_lookahead(&src).unwrap();
    assert_eq!(s.pipeline_delay_frames(), 2);
    assert!((s.pipeline_delay_ms(50.0) - 40.0).abs() < 1e-9);
}

#[test]
#[cfg(feature = "gpu")]
fn gpu_pipeline_delay_includes_delivery_latency_before_and_after_sink_attach() {
    let Some(gpu) = gpu_or_skip() else { return };
    let expected_delivery = crate::gpu::yuv_converter::YuvConverter::LATENCY_FRAMES;
    assert_eq!(expected_delivery, 2);

    let mut s = gpu_session(
        &gpu,
        crate::render::renderer::InputFormat::Rgba,
        crate::gpu::OutputFormat::Rgba8Unorm,
    );
    // Before sink attach and without lookahead, GPU delivery latency is already reflected.
    assert_eq!(s.pipeline_delay_frames(), expected_delivery);
    assert!(
        (s.pipeline_delay_ms(30.0) - f64::from(expected_delivery) * 1000.0 / 30.0).abs() < 1e-9
    );

    // After prepare_lookahead (still before add_sink), lookahead + GPU delivery latency = 5 frames.
    s.set_lookahead(3, 64 * 1024 * 1024);
    let src = TestSource::stereo(20);
    s.prepare_lookahead(&src).unwrap();
    assert_eq!(s.pipeline_delay_frames(), expected_delivery + 3);
    let expected_ms = f64::from(expected_delivery + 3) * 1000.0 / 30.0;
    assert!((s.pipeline_delay_ms(30.0) - expected_ms).abs() < 1e-9);

    // Attaching a sink preserves the exact same resolved pipeline delay.
    let (sink, _, _) = TestSink::new("gpu-delay");
    s.add_sink(Box::new(sink), SinkOptions::threaded(2))
        .unwrap();
    assert_eq!(s.pipeline_delay_frames(), expected_delivery + 3);

    // After finish_sinks resets delivery_delay_frames, prepare_lookahead restores it for the next run.
    s.finish_sinks().unwrap();
    s.prepare_lookahead(&src).unwrap();
    assert_eq!(s.pipeline_delay_frames(), expected_delivery + 3);

    // Disabling lookahead returns GPU delivery delay (2) identically before and after add_sink.
    s.set_lookahead(0, 0);
    s.prepare_lookahead(&src).unwrap();
    assert_eq!(s.pipeline_delay_frames(), expected_delivery);
    let (sink2, _, _) = TestSink::new("gpu-delay-no-la");
    s.add_sink(Box::new(sink2), SinkOptions::threaded(2))
        .unwrap();
    assert_eq!(s.pipeline_delay_frames(), expected_delivery);
}

#[test]
fn session_pose_caching_invalidates_across_calibration_resize_and_mode_edits() {
    let dt = 1.0_f32 / 30.0;
    let mut cal = stereo_cal();
    cal.framing.tilt = 15.0_f64.to_radians();
    let mut s = cpu_session(cal.clone());

    // 1. Boundary-clamped default WorldPose settles and stays bit-identical across frames.
    let mut settled = s.advance_pose(WorldPose::default(), 0, dt).unwrap();
    for idx in 1..=20_u64 {
        settled = s.advance_pose(WorldPose::default(), idx, dt).unwrap();
    }
    let after_settle = s.advance_pose(WorldPose::default(), 21, dt).unwrap();
    assert_eq!(after_settle, settled);

    // 2. constrain_render_pose cache hits identically, then invalidates on geometry edit.
    let prev = RenderPose {
        yaw: 0.0,
        pitch: settled.pitch,
        fov_degrees: 35.0,
    };
    let req = RenderPose {
        yaw: 1.8,
        pitch: 0.6,
        fov_degrees: 35.0,
    };
    let c1 = s.constrain_render_pose(prev, req).unwrap();
    let c2 = s.constrain_render_pose(prev, req).unwrap();
    assert_eq!(c1, c2);

    // Tilting framing further shifts coverage geometry and must invalidate cached pose.
    let mut tilted = cal.clone();
    tilted.framing.tilt = -15.0_f64.to_radians();
    s.update_calibration(tilted.clone()).unwrap();
    let c_tilted = s.constrain_render_pose(prev, req).unwrap();
    assert_ne!(
        c_tilted, c1,
        "calibration geometry edit must invalidate constrained cache"
    );
    let p_tilted = s.advance_pose(WorldPose::default(), 0, dt).unwrap();
    assert_ne!(
        p_tilted.pitch, settled.pitch,
        "calibration geometry edit must rebuild coverage and re-settle pose"
    );

    // 3. update_calibration_preview invalidates cached pose cleanly.
    s.update_calibration_preview(cal.clone()).unwrap();
    let c_restored = s.constrain_render_pose(prev, req).unwrap();
    assert_eq!(c_restored, c1);

    // 4. Aspect-changing resize and resize_preview invalidate cached coverage & pose.
    let before_resize = s.constrain_render_pose(prev, req).unwrap();
    s.resize(W, H * 2).unwrap();
    let after_resize = s.constrain_render_pose(prev, req).unwrap();
    assert_ne!(
        after_resize, before_resize,
        "aspect resize must invalidate coverage cache"
    );
    s.resize_preview(W, H).unwrap();
    assert_eq!(s.constrain_render_pose(prev, req).unwrap(), before_resize);

    // 5. set_fixed_pose / set_constrained_look / set_output_chart_override invalidate cleanly.
    let fixed = RenderPose {
        yaw: 0.42,
        pitch: -0.1,
        fov_degrees: 50.0,
    };
    s.set_fixed_pose(Some(fixed));
    assert_eq!(s.advance_render_pose(dt).unwrap(), fixed);
    s.set_fixed_pose(None);
    s.set_constrained_look(true);
    let after_reenable = s.advance_render_pose(dt).unwrap();
    assert_ne!(after_reenable, fixed);

    s.set_output_chart_override(Some(crate::projection::SphericalMap::Cylinder(
        crate::projection::Cylinder::default(),
    )))
    .unwrap();
    assert!(!s.constrained_look());
    s.set_output_chart_override(None).unwrap();
    s.set_constrained_look(true);
    assert_eq!(s.constrain_render_pose(prev, req).unwrap(), before_resize);
}

#[test]
fn session_external_strided_nv12_source_matches_packed_and_releases_buffers() {
    use crate::detect::detector::{DetectorFrame, YuvPlanes};
    use crate::source::Nv12PlaneBuffer;

    struct ExternalBuf {
        size: (u32, u32),
        y: Vec<u8>,
        uv: Vec<u8>,
        y_stride: usize,
        uv_stride: usize,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for ExternalBuf {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::AcqRel);
        }
    }

    impl Nv12PlaneBuffer for ExternalBuf {
        fn size(&self) -> (u32, u32) {
            self.size
        }
        fn y_plane(&self) -> &[u8] {
            &self.y
        }
        fn uv_plane(&self) -> &[u8] {
            &self.uv
        }
        fn y_stride(&self) -> usize {
            self.y_stride
        }
        fn uv_stride(&self) -> usize {
            self.uv_stride
        }
    }

    type CapturedDetectorFrames = Arc<Mutex<Vec<(usize, Vec<u8>, Vec<u8>)>>>;
    struct DetectorCapture(CapturedDetectorFrames);
    impl Detector for DetectorCapture {
        fn name(&self) -> &'static str {
            "capture"
        }
        fn detect(
            &mut self,
            camera: CameraIndex,
            frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            let DetectorFrame::Yuv(view) = frame else {
                panic!("expected Yuv detector frame");
            };
            let YuvPlanes::Nv12(nv12) = view.planes else {
                panic!("expected Nv12 planes");
            };
            let (w, h) = (view.width as usize, view.height as usize);
            let mut y_rows = Vec::with_capacity(w * h);
            for r in 0..h {
                y_rows.extend_from_slice(&nv12.y[r * nv12.y_stride..r * nv12.y_stride + w]);
            }
            let mut uv_rows = Vec::with_capacity(w * (h / 2));
            for r in 0..(h / 2) {
                uv_rows.extend_from_slice(&nv12.uv[r * nv12.uv_stride..r * nv12.uv_stride + w]);
            }
            self.0.lock().unwrap().push((camera, y_rows, uv_rows));
            Ok(Vec::new())
        }
    }

    let pad = |src: &[u8], row_bytes: usize, rows: usize, stride: usize| {
        let mut dst = vec![0xDE; (rows - 1) * stride + row_bytes];
        for r in 0..rows {
            dst[r * stride..r * stride + row_bytes]
                .copy_from_slice(&src[r * row_bytes..(r + 1) * row_bytes]);
        }
        dst
    };

    let (w, h) = (W as usize, H as usize);
    let make_packed_planes = |seed: u8| {
        let y: Vec<u8> = (0..w * h)
            .map(|i| 20 + ((i * 7 + usize::from(seed) * 19) % 200) as u8)
            .collect();
        let uv: Vec<u8> = (0..w * (h / 2))
            .map(|i| 40 + ((i * 5 + usize::from(seed) * 23) % 170) as u8)
            .collect();
        (y, uv)
    };

    for rot in [0, 180] {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut packed_frames = Vec::new();
        let mut ext_frames = Vec::new();
        for f in 0..3u8 {
            let (y0, uv0) = make_packed_planes(f * 2);
            let (y1, uv1) = make_packed_planes(f * 2 + 1);
            packed_frames.push(SourceFrame::untimed(FrameSet::Nv12(vec![
                Arc::new(Nv12Data::new((W, H), y0.clone(), uv0.clone()).unwrap()),
                Arc::new(Nv12Data::new((W, H), y1.clone(), uv1.clone()).unwrap()),
            ])));
            ext_frames.push(SourceFrame::untimed(FrameSet::Nv12(vec![
                Arc::new(
                    Nv12Data::from_external(ExternalBuf {
                        size: (W, H),
                        y: pad(&y0, w, h, w + 32),
                        uv: pad(&uv0, w, h / 2, w + 64),
                        y_stride: w + 32,
                        uv_stride: w + 64,
                        drops: Arc::clone(&drops),
                    })
                    .unwrap(),
                ),
                Arc::new(
                    Nv12Data::from_external(ExternalBuf {
                        size: (W, H),
                        y: pad(&y1, w, h, w + 32),
                        uv: pad(&uv1, w, h / 2, w + 64),
                        y_stride: w + 32,
                        uv_stride: w + 64,
                        drops: Arc::clone(&drops),
                    })
                    .unwrap(),
                ),
            ])));
        }

        let run_case = |frames: Vec<SourceFrame>| {
            let mut s = stereo_session();
            s.set_camera_rotations(&[rot, rot]).unwrap();
            let det_cap = Arc::new(Mutex::new(Vec::new()));
            s.set_detector(Box::new(DetectorCapture(det_cap.clone())));
            let (out_cap, _) = attach_sink(&mut s, "nv12", SinkOptions::threaded(1));
            let mut src = TestSource::from_frames(frames);
            let r = s
                .run(&mut src, u64::MAX, &AtomicBool::new(false), None)
                .unwrap();
            s.finish().unwrap();
            assert_eq!(r.frames_processed, 3);
            let out = out_cap.lock().unwrap().clone();
            let det = det_cap.lock().unwrap().clone();
            (out, det)
        };

        let (ref_out, ref_det) = run_case(packed_frames);
        let (ext_out, ext_det) = run_case(ext_frames);
        assert_eq!(ref_out, ext_out, "rot={rot} rendered output mismatch");
        assert_eq!(ref_det, ext_det, "rot={rot} detector view mismatch");
        assert_eq!(
            drops.load(Ordering::Acquire),
            6,
            "rot={rot} every external Nv12PlaneBuffer must drop on frame release"
        );
    }
}

type MockRenderRecord = (RenderPose, (u32, u32), YuvColor, PixelFormat, bool);

#[derive(Default)]
struct MockCustomLog {
    rendered: Vec<MockRenderRecord>,
    resizes: Vec<(u32, u32)>,
    calibrations_applied: usize,
    stitches: usize,
}

struct MockCustomExecutor {
    calib: Calibration,
    viewport: ViewportSize,
    layout: StreamLayout,
    accepts_native: bool,
    #[cfg(target_os = "linux")]
    accepts_dmabuf: bool,
    fail_render: bool,
    on_render_gate: Option<(
        usize,
        std::sync::mpsc::Sender<()>,
        std::sync::mpsc::Receiver<()>,
    )>,
    delivery: DeliveryFormat,
    support_rgba_stitch: bool,
    log: Arc<Mutex<MockCustomLog>>,
}

impl MockCustomExecutor {
    fn new(accepts_native: bool) -> (Self, Arc<Mutex<MockCustomLog>>) {
        let log = Arc::new(Mutex::new(MockCustomLog::default()));
        let exec = Self {
            calib: stereo_cal(),
            viewport: vp(W, H),
            layout: StreamLayout::separate(vec![(W, H); 2]),
            accepts_native,
            #[cfg(target_os = "linux")]
            accepts_dmabuf: false,
            fail_render: false,
            on_render_gate: None,
            delivery: DeliveryFormat::Nv12,
            support_rgba_stitch: false,
            log: Arc::clone(&log),
        };
        (exec, log)
    }
}

impl crate::stitch::CustomExecutor for MockCustomExecutor {
    fn name(&self) -> &'static str {
        "mock-custom"
    }

    fn calibration(&self) -> &Calibration {
        &self.calib
    }

    fn viewport_size(&self) -> &ViewportSize {
        &self.viewport
    }

    fn stream_layout(&self) -> &StreamLayout {
        &self.layout
    }

    fn resize(&mut self, width: u32, height: u32) -> bool {
        if width == 0 || height == 0 {
            return false;
        }
        self.viewport = ViewportSize { width, height };
        self.log.lock().unwrap().resizes.push((width, height));
        true
    }

    fn apply_calibration(&mut self, calibration: Calibration) {
        self.calib = calibration;
        self.log.lock().unwrap().calibrations_applied += 1;
    }

    fn render_delivery_into(
        &mut self,
        frames: &FrameSet,
        pose: RenderPose,
        dims: (u32, u32),
        color: YuvColor,
        target: crate::sink::DeliveryTarget<'_>,
    ) -> Result<(), StitchError> {
        if self.fail_render {
            return Err(StitchError::InvalidConfig("simulated render error".into()));
        }
        let format = target.pixel_format();
        let is_native = !frames.is_host();
        let idx = {
            let mut log = self.log.lock().unwrap();
            let idx = log.rendered.len();
            log.rendered.push((pose, dims, color, format, is_native));
            idx
        };
        if let Some((target_idx, _, _)) = &self.on_render_gate
            && *target_idx == idx
            && let Some((_, entered, release)) = self.on_render_gate.take()
        {
            let _ = entered.send(());
            let _ = release.recv();
        }
        let fill = 0x40u8.wrapping_add(idx as u8);
        let (w, h) = (dims.0 as usize, dims.1 as usize);
        match target {
            crate::sink::DeliveryTarget::Host(planes) => match planes {
                crate::sink::HostOutputPlanesMut::Nv12 {
                    y,
                    y_stride,
                    uv,
                    uv_stride,
                } => {
                    for r in 0..h {
                        y[r * y_stride..r * y_stride + w].fill(fill);
                    }
                    for r in 0..(h / 2) {
                        uv[r * uv_stride..r * uv_stride + w].fill(fill);
                    }
                }
                crate::sink::HostOutputPlanesMut::Yuv420p {
                    y,
                    y_stride,
                    u,
                    u_stride,
                    v,
                    v_stride,
                } => {
                    for r in 0..h {
                        y[r * y_stride..r * y_stride + w].fill(fill);
                    }
                    for r in 0..(h / 2) {
                        u[r * u_stride..r * u_stride + w / 2].fill(fill);
                        v[r * v_stride..r * v_stride + w / 2].fill(fill);
                    }
                }
                crate::sink::HostOutputPlanesMut::P010 {
                    y,
                    y_stride,
                    uv,
                    uv_stride,
                } => {
                    for r in 0..h {
                        y[r * y_stride..r * y_stride + w * 2].fill(fill);
                    }
                    for r in 0..(h / 2) {
                        uv[r * uv_stride..r * uv_stride + w * 2].fill(fill);
                    }
                }
            },
            #[cfg(target_os = "linux")]
            crate::sink::DeliveryTarget::DmaBuf { info, buffer } => {
                assert_eq!((info.width, info.height), dims);
                if let Some(slot) = buffer.downcast_mut::<TestDmaSlot>() {
                    slot.filled_tag = 0xCAFE;
                }
            }
        }
        Ok(())
    }

    fn stitch(
        &mut self,
        planes: &[crate::render::planes::Nv12Planes<'_>],
        _pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        if !self.support_rgba_stitch {
            return Err(StitchError::InvalidConfig(
                "mock RGBA stitch disabled".into(),
            ));
        }
        self.log.lock().unwrap().stitches += 1;
        let fill = planes
            .first()
            .and_then(|p| p.y.first().copied())
            .unwrap_or(0);
        let len = (self.viewport.width * self.viewport.height * 4) as usize;
        Ok(vec![fill; len])
    }

    fn accepts_native_frames(&self) -> bool {
        self.accepts_native
    }

    #[cfg(target_os = "linux")]
    fn accepts_dmabuf_output(&self) -> bool {
        self.accepts_dmabuf
    }

    fn delivery_format(&self) -> DeliveryFormat {
        self.delivery
    }
}

#[test]
fn custom_executor_run_end_to_end_with_panner_sink_and_telemetry() {
    let (mock, log) = MockCustomExecutor::new(false);
    let mut exec = Executor::Custom(Box::new(mock));
    assert_eq!(exec.name(), "mock-custom");
    assert!(exec.cpu().is_none());
    assert!(exec.custom().is_some());
    assert!(
        exec.custom()
            .unwrap()
            .downcast_ref::<MockCustomExecutor>()
            .is_some()
    );
    assert!(
        exec.custom_mut()
            .unwrap()
            .downcast_mut::<MockCustomExecutor>()
            .is_some()
    );

    let mut session = Session::with_executor(exec);
    session.set_constrained_look(false);
    let target_pose = WorldPose {
        yaw: 0.25,
        pitch: -0.05,
        fov_degrees: 65.0,
    };
    let (panner, pan_stats) = TestPanner::new(target_pose);
    session.set_panner(Box::new(panner));
    session.set_lookahead(2, usize::MAX);

    let (cap, fin) = attach_sink(&mut session, "custom-sink", SinkOptions::inline_lossy());
    let snapshots = Arc::new(Mutex::new(Vec::<TelemetrySnapshot>::new()));
    struct CaptureTelemetry(Arc<Mutex<Vec<TelemetrySnapshot>>>);
    impl TelemetrySink for CaptureTelemetry {
        fn on_snapshot(&mut self, snapshot: &TelemetrySnapshot) {
            self.0.lock().unwrap().push(snapshot.clone());
        }
    }
    session.set_telemetry_sink(Box::new(CaptureTelemetry(Arc::clone(&snapshots))), 2);

    let frames: Vec<SourceFrame> = (0..5)
        .map(|i| {
            sf(
                yuv_frame(&[40 + i, 80 + i], false),
                Some(i as i64 * 33_333),
                None,
            )
        })
        .collect();
    let res = run_all(&mut session, frames).unwrap();
    session.finish().unwrap();

    assert_eq!(res.completion, RunCompletion::Completed);
    assert_eq!(res.frames_processed, 5);
    assert_eq!(fin.load(Ordering::Relaxed), 1);
    assert_eq!(pan_stats.updates.load(Ordering::Relaxed), 5);
    assert_eq!(pan_stats.futures.lock().unwrap()[0], 2);

    let delivered = cap.lock().unwrap();
    assert_eq!(delivered.len(), 5);
    let expected_len = DeliveryFormat::Nv12.frame_bytes(W, H).unwrap();
    for (i, (bytes, dims, pts)) in delivered.iter().enumerate() {
        assert_eq!(*dims, (W, H));
        assert_eq!(*pts, Some(i as i64 * 33_333));
        assert_eq!(bytes.len(), expected_len);
        assert!(bytes.iter().all(|&b| b == 0x40 + i as u8));
    }

    let rendered = &log.lock().unwrap().rendered;
    assert_eq!(rendered.len(), 5);
    let expected_render_pose = stereo_cal().world_to_render_pose(target_pose);
    for &(pose, dims, color, fmt, is_native) in rendered {
        assert!((pose.yaw - expected_render_pose.yaw).abs() < 1e-5);
        assert!((pose.pitch - expected_render_pose.pitch).abs() < 1e-5);
        assert!((pose.fov_degrees - expected_render_pose.fov_degrees).abs() < 1e-5);
        assert_eq!(dims, (W, H));
        assert_eq!(color.samples, crate::render::color::YuvSampleFormat::Unorm8);
        assert_eq!(fmt, PixelFormat::Nv12);
        assert!(!is_native);
    }

    let report = session.export_report();
    assert_eq!(report.frames_rendered, 5);
    assert!(!snapshots.lock().unwrap().is_empty());
}

#[test]
fn custom_executor_render_frame_submit_frame_and_defaults() {
    let (mut mock, log) = MockCustomExecutor::new(false);
    mock.support_rgba_stitch = true;
    let mut session = Session::with_executor(Executor::Custom(Box::new(mock)));
    session.set_constrained_look(false);

    // Default optional capability checks.
    assert!(session.set_color_grade(ColorGrade::IDENTITY).is_ok());
    assert!(
        session
            .set_color_grade(ColorGrade {
                exposure_ev: 0.5,
                ..ColorGrade::IDENTITY
            })
            .is_err()
    );
    assert!(
        session
            .set_color_grade_mode(ColorGradeMode::Static(ColorGrade::IDENTITY))
            .is_ok()
    );
    assert!(session.set_color_grade_mode(ColorGradeMode::Auto).is_err());
    assert!(session.set_camera_rotations(&[0, 0]).is_ok());
    assert!(session.set_camera_rotations(&[90, 0]).is_err());
    assert!(session.set_camera_rotations(&[0]).is_err());
    assert!(session.set_output_chart_override(None).is_ok());
    assert!(
        session
            .set_output_chart_override(Some(crate::projection::SphericalMap::Equirectangular(
                crate::projection::Equirectangular::default(),
            )))
            .is_err()
    );

    // render_frame delivers through CustomExecutor::render_delivery_into.
    let (cap, fin) = attach_sink(&mut session, "direct", SinkOptions::inline_lossy());
    let pose = rp(0.15, -0.04, 72.0);
    let frame_nv12 = yuv_frame(&[99, 120], true);
    session.render_frame(&frame_nv12, pose, Some(1000)).unwrap();
    assert_eq!(cap.lock().unwrap().len(), 1);
    assert_eq!(cap.lock().unwrap()[0].2, Some(1000));

    // submit_frame routes NV12 via default stitch_frame_set -> stitch, rejects Yuv420p by default.
    let rgba = session.submit_frame(&frame_nv12, 1.0 / 30.0).unwrap();
    assert_eq!(rgba.len(), (W * H * 4) as usize);
    assert!(rgba.iter().all(|&b| b == 99));
    assert_eq!(log.lock().unwrap().stitches, 1);

    let frame_yuv = yuv_frame(&[50, 60], false);
    assert!(matches!(
        session.submit_frame(&frame_yuv, 1.0 / 30.0),
        Err(SessionError::Executor(StitchError::InvalidConfig(_)))
    ));

    session.finish().unwrap();
    assert_eq!(fin.load(Ordering::Relaxed), 1);

    // P010 custom executor negotiates P010 delivery dimensions and pixel format.
    let (mut p010_mock, p010_log) = MockCustomExecutor::new(false);
    p010_mock.delivery = DeliveryFormat::P010;
    let mut p010_session = Session::with_executor(Executor::Custom(Box::new(p010_mock)));
    p010_session.set_constrained_look(false);
    assert_eq!(p010_session.delivery_format(), DeliveryFormat::P010);
    let (mut p010_sink, p010_cap, _) = TestSink::new("p010");
    p010_sink.format = PixelFormat::P010;
    p010_session
        .add_sink(Box::new(p010_sink), SinkOptions::inline_lossy())
        .unwrap();
    p010_session
        .render_frame(&frame_nv12, RenderPose::default(), Some(0))
        .unwrap();
    p010_session.finish().unwrap();
    assert_eq!(
        p010_cap.lock().unwrap()[0].0.len(),
        DeliveryFormat::P010.frame_bytes(W, H).unwrap()
    );
    assert_eq!(
        p010_log.lock().unwrap().rendered[0].2.samples,
        crate::render::color::YuvSampleFormat::P010
    );
    assert_eq!(p010_log.lock().unwrap().rendered[0].3, PixelFormat::P010);
}

#[test]
fn custom_executor_resize_and_update_calibration_propagate() {
    let (mock, log) = MockCustomExecutor::new(false);
    let mut session = Session::with_executor(Executor::Custom(Box::new(mock)));

    // Zero dimensions rejected without mutating backend.
    assert_eq!(session.resize(0, 32), None);
    assert_eq!(session.resize(64, 0), None);
    assert_eq!(session.output_dims(), (W, H));
    assert!(log.lock().unwrap().resizes.is_empty());

    // Valid resize propagates to backend and updates session output/delivery dims.
    assert_eq!(session.resize(64, 32), Some((64, 32)));
    assert_eq!(session.output_dims(), (64, 32));
    assert_eq!(session.delivery_dims(), (64, 32));
    assert_eq!(log.lock().unwrap().resizes, vec![(64, 32)]);

    // Live calibration update propagates to backend.
    let mut updated = stereo_cal();
    updated.framing.yaw = 0.35;
    session.update_calibration(updated.clone()).unwrap();
    assert_eq!(session.calibration().framing.yaw, 0.35);
    assert_eq!(log.lock().unwrap().calibrations_applied, 1);

    // Incompatible calibration (changed lens dimensions) is rejected without calling apply_calibration.
    let mut incompatible = updated;
    incompatible.lenses[0] = Lens::flat(W * 2, H * 2);
    assert!(matches!(
        session.update_calibration(incompatible),
        Err(SessionError::CalibrationRequiresRebuild(_))
    ));
    assert_eq!(log.lock().unwrap().calibrations_applied, 1);
}

#[test]
fn custom_executor_native_frame_acceptance_and_rejection() {
    // accepts_native_frames() == false rejects gpu_resident sources.
    let (mock_host, _) = MockCustomExecutor::new(false);
    let mut host_session = Session::with_executor(Executor::Custom(Box::new(mock_host)));
    host_session.set_constrained_look(false);
    let mut gpu_src = TestSource::stereo(1);
    gpu_src.gpu_resident = true;
    assert!(matches!(
        host_session.run(&mut gpu_src, 1, &AtomicBool::new(false), None),
        Err(SessionError::Config(_))
    ));

    // accepts_native_frames() == true accepts gpu_resident sources.
    let (mock_native, native_log) = MockCustomExecutor::new(true);
    let mut native_session = Session::with_executor(Executor::Custom(Box::new(mock_native)));
    native_session.set_constrained_look(false);
    let mut gpu_src_ok = TestSource::stereo(2);
    gpu_src_ok.gpu_resident = true;
    let res = native_session
        .run(&mut gpu_src_ok, 2, &AtomicBool::new(false), None)
        .unwrap();
    assert_eq!(res.frames_processed, 2);
    assert_eq!(native_log.lock().unwrap().rendered.len(), 2);

    // On Linux, FrameSet::Native(DmaBuf) is available even without the `gpu` feature;
    // verify both rejection (accepts_native_frames == false) and end-to-end delivery
    // through render_frame and run (accepts_native_frames == true).
    #[cfg(target_os = "linux")]
    {
        use crate::source::{
            DmaBufFrame, DmaBufFrameInfo, DmaBufOrigin, DmaBufPlane, DmaBufTiling, NativeFrameSet,
        };

        let make_dmabuf_set = || {
            let make_cam = || {
                let plane = |offset| DmaBufPlane {
                    fd: -1,
                    offset,
                    pitch: u64::from(W),
                    object_size: u64::from(W * H * 3 / 2),
                    tiling: DmaBufTiling::Linear,
                };
                // SAFETY: synthetic mock descriptor never dereferenced or imported by MockCustomExecutor.
                unsafe {
                    DmaBufFrame::new(
                        DmaBufFrameInfo {
                            width: W,
                            height: H,
                            sample_format: crate::render::color::YuvSampleFormat::Unorm8,
                            y: plane(0),
                            uv: plane(u64::from(W * H)),
                            origin: DmaBufOrigin::Vaapi,
                        },
                        (),
                    )
                }
            };
            FrameSet::Native(NativeFrameSet::DmaBuf(vec![make_cam(), make_cam()]))
        };

        // Non-native custom executor rejects FrameSet::Native in render_frame and run.
        let native_frame = make_dmabuf_set();
        assert!(matches!(
            host_session.render_frame(&native_frame, RenderPose::default(), Some(0)),
            Err(SessionError::Config(_))
        ));
        let mut native_src_rejected =
            TestSource::from_frames(vec![sf(make_dmabuf_set(), Some(0), None)]);
        assert!(matches!(
            host_session.run(&mut native_src_rejected, 1, &AtomicBool::new(false), None),
            Err(SessionError::Config(_))
        ));

        // Native-capable custom executor accepts FrameSet::Native in render_frame and run (including lookahead).
        let (mock_dmabuf, dmabuf_log) = MockCustomExecutor::new(true);
        let mut dmabuf_session = Session::with_executor(Executor::Custom(Box::new(mock_dmabuf)));
        dmabuf_session.set_constrained_look(false);
        let (cap, _) = attach_sink(
            &mut dmabuf_session,
            "native-out",
            SinkOptions::inline_lossy(),
        );

        dmabuf_session
            .render_frame(&make_dmabuf_set(), RenderPose::default(), Some(100))
            .unwrap();

        dmabuf_session.set_lookahead(1, usize::MAX);
        let mut native_src = TestSource::from_frames(vec![
            sf(make_dmabuf_set(), Some(200), None),
            sf(make_dmabuf_set(), Some(300), None),
        ]);
        native_src.gpu_resident = true;
        let run_res = dmabuf_session
            .run(&mut native_src, 10, &AtomicBool::new(false), None)
            .unwrap();
        dmabuf_session.finish().unwrap();

        assert_eq!(run_res.frames_processed, 3);
        assert_eq!(cap.lock().unwrap().len(), 3);
        let log = dmabuf_log.lock().unwrap();
        assert_eq!(log.rendered.len(), 3);
        assert!(log.rendered.iter().all(|r| r.4));

        // Attaching a detector to a custom executor over non-NVMM DMA-BUF frames must
        // fail explicitly rather than silently skipping detection.
        let (mock_det, _) = MockCustomExecutor::new(true);
        let mut det_session = Session::with_executor(Executor::Custom(Box::new(mock_det)));
        det_session.set_constrained_look(false);
        let det = TestDetector::new(Arc::new(Mutex::new(Vec::new())));
        det_session.set_detector(Box::new(det));
        let mut det_src = TestSource::from_frames(vec![sf(make_dmabuf_set(), Some(0), None)]);
        det_src.gpu_resident = true;
        assert!(matches!(
            det_session.run(&mut det_src, 1, &AtomicBool::new(false), None),
            Err(SessionError::Config(_))
        ));
    }
}

#[test]
fn session_run_prewarms_coverage_before_first_frame_is_pulled() {
    // Dynamic constrained-look run warms coverage before pulling frame 0 (even if source is EOF).
    let mut s = cpu_session(stereo_cal());
    assert!(!s.is_coverage_ready());
    let mut empty_src = TestSource::from_frames(Vec::new());
    let res = s
        .run(&mut empty_src, 10, &AtomicBool::new(false), None)
        .unwrap();
    assert_eq!(res.frames_processed, 0);
    assert!(s.is_coverage_ready());

    // Zero frame_limit, fixed render pose, or unconstrained look skip eager coverage build.
    let mut s_zero = cpu_session(stereo_cal());
    let mut empty_src2 = TestSource::from_frames(Vec::new());
    s_zero
        .run(&mut empty_src2, 0, &AtomicBool::new(false), None)
        .unwrap();
    assert!(!s_zero.is_coverage_ready());

    let mut s_fixed = cpu_session(stereo_cal());
    s_fixed.set_fixed_pose(Some(RenderPose::default()));
    let mut empty_src3 = TestSource::from_frames(Vec::new());
    s_fixed
        .run(&mut empty_src3, 10, &AtomicBool::new(false), None)
        .unwrap();
    assert!(!s_fixed.is_coverage_ready());

    let mut s_unconstrained = cpu_session(stereo_cal());
    s_unconstrained.set_constrained_look(false);
    let mut empty_src4 = TestSource::from_frames(Vec::new());
    s_unconstrained
        .run(&mut empty_src4, 10, &AtomicBool::new(false), None)
        .unwrap();
    assert!(!s_unconstrained.is_coverage_ready());

    // Unavailable coverage must not fail an empty or pre-cancelled run, while caching the
    // error for the first frame that actually requests a dynamic pose.
    let mut broken = stereo_cal();
    broken.lenses[0] = Lens::fisheye(W, H, 200.0, 200.0, 16.0, 8.0, [0.0; 4]);
    broken.lenses[1] = Lens::fisheye(W, H, 200.0, 200.0, 16.0, 8.0, [0.0; 4]);
    let mut s_broken = cpu_session(broken.clone());
    let mut empty_src5 = TestSource::from_frames(Vec::new());
    let empty_res = s_broken
        .run(&mut empty_src5, 10, &AtomicBool::new(false), None)
        .unwrap();
    assert_eq!(empty_res.frames_processed, 0);
    assert!(s_broken.has_coverage_error());

    let mut s_cancelled = cpu_session(broken);
    let mut one_frame_src = TestSource::stereo(1);
    let cancel_res = s_cancelled
        .run(&mut one_frame_src, 10, &AtomicBool::new(true), None)
        .unwrap();
    assert_eq!(cancel_res.completion, RunCompletion::Cancelled);
    assert!(!s_cancelled.has_coverage_error());
}

#[cfg(target_os = "linux")]
struct TestDmaSlot {
    slot_id: usize,
    filled_tag: u32,
    width: u32,
    height: u32,
    sample_format: crate::render::color::YuvSampleFormat,
    y: crate::source::DmaBufPlane,
    uv: crate::source::DmaBufPlane,
    dropped: Arc<AtomicUsize>,
}

#[cfg(target_os = "linux")]
impl Drop for TestDmaSlot {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(target_os = "linux")]
impl crate::sink::DmaBufOutputBuffer for TestDmaSlot {
    fn info(&self) -> crate::source::DmaBufFrameInfo {
        crate::source::DmaBufFrameInfo {
            width: self.width,
            height: self.height,
            sample_format: self.sample_format,
            y: self.y,
            uv: self.uv,
            origin: crate::source::DmaBufOrigin::External,
        }
    }
}

#[derive(Clone, Copy)]
enum AcquireMode {
    Valid,
    Decline,
    Error,
    WrongDims,
    WrongFormat,
    ShortPlane,
    #[cfg(target_os = "linux")]
    WrongVariantDmaBuf,
}

struct StridedBuf {
    dims: (u32, u32),
    format: PixelFormat,
    y: Vec<u8>,
    y_stride: usize,
    c1: Vec<u8>,
    c1_stride: usize,
    c2: Vec<u8>,
    c2_stride: usize,
    y_ptr: usize,
    dropped: Arc<AtomicUsize>,
}

impl Drop for StridedBuf {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }
}

impl StridedBuf {
    fn pack_active(&self) -> Vec<u8> {
        let (w, h) = (self.dims.0 as usize, self.dims.1 as usize);
        let mut out = Vec::new();
        for r in 0..h {
            out.extend_from_slice(&self.y[r * self.y_stride..r * self.y_stride + w]);
            if r + 1 < h {
                assert!(
                    self.y[r * self.y_stride + w..(r + 1) * self.y_stride]
                        .iter()
                        .all(|&b| b == 0xA5)
                );
            }
        }
        match self.format {
            PixelFormat::Nv12 => {
                for r in 0..(h / 2) {
                    out.extend_from_slice(&self.c1[r * self.c1_stride..r * self.c1_stride + w]);
                    if r + 1 < h / 2 {
                        assert!(
                            self.c1[r * self.c1_stride + w..(r + 1) * self.c1_stride]
                                .iter()
                                .all(|&b| b == 0x5A)
                        );
                    }
                }
            }
            PixelFormat::Yuv420p => {
                for r in 0..(h / 2) {
                    out.extend_from_slice(&self.c1[r * self.c1_stride..r * self.c1_stride + w / 2]);
                }
                for r in 0..(h / 2) {
                    out.extend_from_slice(&self.c2[r * self.c2_stride..r * self.c2_stride + w / 2]);
                }
            }
            _ => unreachable!(),
        }
        out
    }
}

impl crate::sink::HostOutputBuffer for StridedBuf {
    fn dims(&self) -> (u32, u32) {
        self.dims
    }
    fn format(&self) -> PixelFormat {
        self.format
    }
    fn planes_mut(&mut self) -> crate::sink::HostOutputPlanesMut<'_> {
        match self.format {
            PixelFormat::Nv12 => crate::sink::HostOutputPlanesMut::Nv12 {
                y: &mut self.y,
                y_stride: self.y_stride,
                uv: &mut self.c1,
                uv_stride: self.c1_stride,
            },
            PixelFormat::Yuv420p => crate::sink::HostOutputPlanesMut::Yuv420p {
                y: &mut self.y,
                y_stride: self.y_stride,
                u: &mut self.c1,
                u_stride: self.c1_stride,
                v: &mut self.c2,
                v_stride: self.c2_stride,
            },
            PixelFormat::P010 => crate::sink::HostOutputPlanesMut::P010 {
                y: &mut self.y,
                y_stride: self.y_stride,
                uv: &mut self.c1,
                uv_stride: self.c1_stride,
            },
            PixelFormat::Rgba8 => unreachable!(),
        }
    }
}

type SyncGate = (std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>);

struct StridedPool {
    mode: AcquireMode,
    ptrs: Mutex<Vec<usize>>,
    dropped: Arc<AtomicUsize>,
    closed: Mutex<bool>,
    cv: std::sync::Condvar,
    on_close: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    late_block_gate: Mutex<Option<SyncGate>>,
}

impl StridedPool {
    fn new(mode: AcquireMode) -> Arc<Self> {
        Arc::new(Self {
            mode,
            ptrs: Mutex::new(Vec::new()),
            dropped: Arc::new(AtomicUsize::new(0)),
            closed: Mutex::new(false),
            cv: std::sync::Condvar::new(),
            on_close: Mutex::new(None),
            late_block_gate: Mutex::new(None),
        })
    }
}

impl crate::sink::OutputBufferPool for StridedPool {
    fn acquire(
        &self,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<Option<crate::sink::SinkBuffer>, SinkError> {
        if !self.ptrs.lock().unwrap().is_empty()
            && let Some((tx, rx)) = self.late_block_gate.lock().unwrap().take()
        {
            let _ = tx.send(());
            let _ = rx.recv();
            let mut closed = self.closed.lock().unwrap();
            while !*closed {
                closed = self.cv.wait(closed).unwrap();
            }
            return Err(SinkError::Consume {
                frame_index: None,
                reason: "pool closed".into(),
            });
        }
        match self.mode {
            AcquireMode::Decline => return Ok(None),
            AcquireMode::Error => {
                return Err(SinkError::Consume {
                    frame_index: None,
                    reason: "acquire failed".into(),
                });
            }
            #[cfg(target_os = "linux")]
            AcquireMode::WrongVariantDmaBuf => {
                let plane = crate::source::DmaBufPlane {
                    fd: -1,
                    offset: 0,
                    pitch: u64::from(width),
                    object_size: 0,
                    tiling: crate::source::DmaBufTiling::Linear,
                };
                return Ok(Some(crate::sink::SinkBuffer::DmaBuf(Box::new(
                    TestDmaSlot {
                        slot_id: 0,
                        filled_tag: 0,
                        width,
                        height,
                        sample_format: crate::render::color::YuvSampleFormat::Unorm8,
                        y: plane,
                        uv: plane,
                        dropped: Arc::clone(&self.dropped),
                    },
                ))));
            }
            _ => {}
        }
        let (w, h) = (width as usize, height as usize);
        let dims = if matches!(self.mode, AcquireMode::WrongDims) {
            (width + 4, height)
        } else {
            (width, height)
        };
        let fmt = if matches!(self.mode, AcquireMode::WrongFormat) {
            if format == PixelFormat::Nv12 {
                PixelFormat::Yuv420p
            } else {
                PixelFormat::Nv12
            }
        } else {
            format
        };
        let (ys, c1s, c2s) = match fmt {
            PixelFormat::Yuv420p => (w + 16, w / 2 + 8, w / 2 + 12),
            _ => (w + 16, w + 16, 0),
        };
        let y_len = (h - 1) * ys + w - usize::from(matches!(self.mode, AcquireMode::ShortPlane));
        let mut y = vec![0xA5u8; y_len];
        let y_ptr = y.as_mut_ptr() as usize;
        let (c1, c2) = match fmt {
            PixelFormat::Yuv420p => (
                vec![0x5Au8; (h / 2 - 1) * c1s + w / 2],
                vec![0x3Cu8; (h / 2 - 1) * c2s + w / 2],
            ),
            _ => (vec![0x5Au8; (h / 2 - 1) * c1s + w], Vec::new()),
        };
        self.ptrs.lock().unwrap().push(y_ptr);
        Ok(Some(crate::sink::SinkBuffer::Host(Box::new(StridedBuf {
            dims,
            format: fmt,
            y,
            y_stride: ys,
            c1,
            c1_stride: c1s,
            c2,
            c2_stride: c2s,
            y_ptr,
            dropped: Arc::clone(&self.dropped),
        }))))
    }

    fn close(&self) {
        *self.closed.lock().unwrap() = true;
        self.cv.notify_all();
        if let Some(tx) = self.on_close.lock().unwrap().take() {
            let _ = tx.send(());
        }
    }
}

type BufLog = Arc<Mutex<Vec<(usize, (u32, u32), PixelFormat, Vec<u8>, Option<i64>)>>>;

struct PooledHostSink {
    prefer_yuv420p: bool,
    pool: Arc<StridedPool>,
    direct: BufLog,
    fallback: Arc<Mutex<Vec<Vec<u8>>>>,
    fail_direct: bool,
    on_fail_gate: Option<SyncGate>,
    assert_drained_on_finish: bool,
    on_finish: Option<std::sync::mpsc::Sender<()>>,
}

impl PooledHostSink {
    fn new(
        pool: Arc<StridedPool>,
        prefer_yuv420p: bool,
    ) -> (Self, BufLog, Arc<Mutex<Vec<Vec<u8>>>>) {
        let (direct, fallback) = (BufLog::default(), Arc::new(Mutex::new(Vec::new())));
        let sink = Self {
            prefer_yuv420p,
            pool,
            direct: Arc::clone(&direct),
            fallback: Arc::clone(&fallback),
            fail_direct: false,
            on_fail_gate: None,
            assert_drained_on_finish: false,
            on_finish: None,
        };
        (sink, direct, fallback)
    }
}

impl OutputSink for PooledHostSink {
    fn name(&self) -> &str {
        "pooled-host"
    }
    fn wants(&self) -> SinkInput {
        SinkInput::CpuBytes(PixelFormat::Nv12)
    }
    fn prefers_yuv420p(&self) -> bool {
        self.prefer_yuv420p
    }
    fn buffer_pool(&self) -> Option<Arc<dyn crate::sink::OutputBufferPool>> {
        Some(Arc::clone(&self.pool) as Arc<dyn crate::sink::OutputBufferPool>)
    }
    fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
        self.fallback.lock().unwrap().push(frame.data.to_vec());
        Ok(())
    }
    fn consume_buffer(&mut self, frame: crate::sink::OutputBufferFrame) -> Result<(), SinkError> {
        if self.fail_direct {
            if let Some((entered, release)) = self.on_fail_gate.take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            return Err(SinkError::Consume {
                frame_index: Some(0),
                reason: "consume_buffer failed".into(),
            });
        }
        let buf = frame
            .buffer
            .into_host::<StridedBuf>()
            .ok()
            .expect("StridedBuf");
        let packed = buf.pack_active();
        self.direct.lock().unwrap().push((
            buf.y_ptr,
            (frame.width, frame.height),
            frame.format,
            packed,
            frame.pts_us,
        ));
        Ok(())
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        if self.assert_drained_on_finish {
            let acquired = self.pool.ptrs.lock().unwrap().len();
            assert_eq!(
                self.pool.dropped.load(Ordering::Relaxed),
                acquired,
                "all queued SinkBuffers must be dropped before finish() runs"
            );
        }
        if let Some(tx) = self.on_finish.take() {
            let _ = tx.send(());
        }
        Ok(())
    }
}

#[test]
fn sink_owned_host_buffer_zero_copy_inline_threaded_and_resize() {
    let frame = yuv_frame(&[72, 164], true);
    let pose = rp(0.05, -0.02, 70.0);

    for (prefer_yuv420p, options) in [
        (false, SinkOptions::inline_lossy()),
        (true, SinkOptions::inline_lossy()),
        (false, SinkOptions::threaded(2)),
        (true, SinkOptions::threaded(2)),
    ] {
        // Reference packed bytes via fallback path (`AcquireMode::Decline`).
        let mut ref_s = cpu_session(stereo_cal());
        ref_s.set_constrained_look(false);
        let (ref_sink, _, ref_fb) =
            PooledHostSink::new(StridedPool::new(AcquireMode::Decline), prefer_yuv420p);
        ref_s
            .add_sink(Box::new(ref_sink), SinkOptions::inline_lossy())
            .unwrap();
        ref_s.render_frame(&frame, pose, Some(100)).unwrap();
        ref_s.finish().unwrap();
        let ref_bytes = ref_fb.lock().unwrap()[0].clone();

        // Zero-copy strided path + live resize.
        let mut s = cpu_session(stereo_cal());
        s.set_constrained_look(false);
        let pool = StridedPool::new(AcquireMode::Valid);
        let (sink, direct, fb) = PooledHostSink::new(Arc::clone(&pool), prefer_yuv420p);
        s.add_sink(Box::new(sink), options).unwrap();
        s.render_frame(&frame, pose, Some(100)).unwrap();
        assert_eq!(s.resize(64, 32), Some((64, 32)));
        s.render_frame(&frame, pose, Some(200)).unwrap();
        s.finish().unwrap();

        assert!(fb.lock().unwrap().is_empty());
        let got = direct.lock().unwrap();
        let ptrs = pool.ptrs.lock().unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!((got[0].0, got[0].1, got[0].4), (ptrs[0], (W, H), Some(100)));
        assert_eq!(got[0].3, ref_bytes);
        assert_eq!(
            (got[1].0, got[1].1, got[1].4),
            (ptrs[1], (64, 32), Some(200))
        );
        assert_eq!(pool.dropped.load(Ordering::Relaxed), 2);
    }
}

#[test]
fn sink_owned_host_buffer_multisink_promotion_and_error_cleanup() {
    let frame = yuv_frame(&[80, 140], true);
    let pose = RenderPose::default();

    // 1. Multi-sink fan-out renders once via shared delivery_pool; detaching the 2nd sink
    //    promotes the sole remaining sink automatically to zero-copy consume_buffer().
    let (mock, log) = MockCustomExecutor::new(false);
    let mut s = Session::with_executor(Executor::Custom(Box::new(mock)));
    s.set_constrained_look(false);
    let (pooled, direct, fb) = PooledHostSink::new(StridedPool::new(AcquireMode::Valid), false);
    s.add_sink(Box::new(pooled), SinkOptions::inline_lossy())
        .unwrap();
    let (mut second, _, _) = TestSink::new("second");
    second.fail_on = Some(1);
    s.add_sink(Box::new(second), SinkOptions::inline_lossy())
        .unwrap();

    for i in 0..3 {
        s.render_frame(&frame, pose, Some(i)).unwrap();
    }
    s.finish().unwrap();
    assert_eq!(log.lock().unwrap().rendered.len(), 3);
    assert_eq!(fb.lock().unwrap().len(), 2);
    assert_eq!(direct.lock().unwrap().len(), 1);

    // 2. Render error drops the acquired SinkBuffer immediately without calling consume_buffer.
    let (mut fail_exec, _) = MockCustomExecutor::new(false);
    fail_exec.fail_render = true;
    let mut s_err = Session::with_executor(Executor::Custom(Box::new(fail_exec)));
    s_err.set_constrained_look(false);
    let err_pool = StridedPool::new(AcquireMode::Valid);
    let (err_sink, err_direct, _) = PooledHostSink::new(Arc::clone(&err_pool), false);
    s_err
        .add_sink(Box::new(err_sink), SinkOptions::inline_lossy())
        .unwrap();
    assert!(matches!(
        s_err.render_frame(&frame, pose, Some(0)),
        Err(SessionError::Executor(_))
    ));
    assert_eq!(err_pool.dropped.load(Ordering::Relaxed), 1);
    assert!(err_direct.lock().unwrap().is_empty());

    // 3. Invalid buffers and acquire errors drop the buffer and obey Abort / Detach policies.
    let bad_modes = [
        AcquireMode::Error,
        AcquireMode::WrongDims,
        AcquireMode::WrongFormat,
        AcquireMode::ShortPlane,
        #[cfg(target_os = "linux")]
        AcquireMode::WrongVariantDmaBuf,
    ];
    for mode in bad_modes {
        for policy in [SinkErrorPolicy::Abort, SinkErrorPolicy::Detach] {
            let mut s = cpu_session(stereo_cal());
            s.set_constrained_look(false);
            let pool = StridedPool::new(mode);
            let (sink, direct, _) = PooledHostSink::new(Arc::clone(&pool), false);
            s.add_sink(
                Box::new(sink),
                SinkOptions {
                    delivery: SinkDelivery::Inline,
                    on_error: policy,
                },
            )
            .unwrap();
            let res = s.render_frame(&frame, pose, Some(0));
            assert_eq!(res.is_err(), policy == SinkErrorPolicy::Abort);
            assert!(direct.lock().unwrap().is_empty());
            if !matches!(mode, AcquireMode::Error) {
                assert_eq!(pool.dropped.load(Ordering::Relaxed), 1);
            }
            if policy == SinkErrorPolicy::Detach {
                assert!(!s.has_sinks());
                let snap = s.telemetry_snapshot();
                assert_eq!(snap.sinks[0].frames_submitted, 0);
                assert_eq!(snap.sinks[0].frames_dropped, 1);
                let report = s.export_report();
                assert_eq!(report.frames_rendered, 0);
                assert_eq!(report.first_output_ms, None);
            }
        }
    }

    let assert_consume_failed = |err: SessionError| {
        assert!(
            matches!(
                err,
                SessionError::Sink(SinkError::Consume {
                    frame_index: Some(0),
                    ref reason,
                }) if reason == "consume_buffer failed"
            ),
            "expected exact SinkError::Consume, got {err:?}"
        );
    };
    let make_failing_sink = |pool: &Arc<StridedPool>| {
        let (mut sink, _, _) = PooledHostSink::new(Arc::clone(pool), false);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (finish_tx, finish_rx) = std::sync::mpsc::channel();
        sink.fail_direct = true;
        sink.on_fail_gate = Some((entered_tx, release_rx));
        sink.assert_drained_on_finish = true;
        sink.on_finish = Some(finish_tx);
        (sink, entered_rx, release_tx, finish_rx)
    };

    // 4. Threaded consume_buffer failure releases all queued SinkBuffers BEFORE finish() runs,
    //    and dead threaded worker short-circuits acquire_buffer cleanly without panic.
    let mut s_dead = cpu_session(stereo_cal());
    s_dead.set_constrained_look(false);
    let dead_pool = StridedPool::new(AcquireMode::Valid);
    let (dead_sink, entered_rx, release_tx, finish_rx) = make_failing_sink(&dead_pool);
    s_dead
        .add_sink(Box::new(dead_sink), SinkOptions::threaded(2))
        .unwrap();
    s_dead.render_frame(&frame, pose, Some(0)).unwrap();
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    s_dead.render_frame(&frame, pose, Some(1)).unwrap();
    release_tx.send(()).unwrap();
    finish_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_consume_failed(s_dead.render_frame(&frame, pose, Some(2)).unwrap_err());
    let _ = s_dead.finish();
    assert_eq!(dead_pool.ptrs.lock().unwrap().len(), 2);
    assert_eq!(dead_pool.dropped.load(Ordering::Relaxed), 2);

    // 5. Worker failure while a producer render holds an acquired SinkBuffer must wait for
    //    that in-flight buffer to drop BEFORE `sink.finish()` runs (no race or deadlock).
    let (mut gate_exec, _) = MockCustomExecutor::new(false);
    let (render_entered_tx, render_entered_rx) = std::sync::mpsc::channel();
    let (render_release_tx, render_release_rx) = std::sync::mpsc::channel();
    gate_exec.on_render_gate = Some((2, render_entered_tx, render_release_rx));
    let mut s_inflight = Session::with_executor(Executor::Custom(Box::new(gate_exec)));
    s_inflight.set_constrained_look(false);
    let inflight_pool = StridedPool::new(AcquireMode::Valid);
    let (pool_closed_tx, pool_closed_rx) = std::sync::mpsc::channel();
    *inflight_pool.on_close.lock().unwrap() = Some(pool_closed_tx);
    let inflight_dropped = Arc::clone(&inflight_pool.dropped);
    let (inflight_sink, fail_entered_rx, fail_release_tx, inflight_finish_rx) =
        make_failing_sink(&inflight_pool);
    s_inflight
        .add_sink(Box::new(inflight_sink), SinkOptions::threaded(2))
        .unwrap();
    s_inflight.render_frame(&frame, pose, Some(0)).unwrap();
    fail_entered_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap();
    s_inflight.render_frame(&frame, pose, Some(1)).unwrap();
    let coord = std::thread::spawn(move || {
        render_entered_rx
            .recv_timeout(Duration::from_secs(2))
            .unwrap();
        fail_release_tx.send(()).unwrap();
        pool_closed_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(inflight_dropped.load(Ordering::Acquire), 2);
        assert!(
            inflight_finish_rx.try_recv().is_err(),
            "sink.finish() must not run while producer still owns an acquired buffer"
        );
        render_release_tx.send(()).unwrap();
        inflight_finish_rx
            .recv_timeout(Duration::from_secs(2))
            .unwrap();
    });
    assert_consume_failed(s_inflight.render_frame(&frame, pose, Some(2)).unwrap_err());
    coord.join().unwrap();
    let _ = s_inflight.finish();
    assert_eq!(inflight_pool.ptrs.lock().unwrap().len(), 3);
    assert_eq!(inflight_pool.dropped.load(Ordering::Relaxed), 3);

    // 6. Late/blocked acquire() racing worker shutdown: pool.close() latches closed state so
    //    acquire() returns Err(cancelled) without deadlocking, and Session surfaces the original
    //    worker SinkError::Consume instead of the secondary cancellation error.
    let (acq_entered_tx, acq_entered_rx) = std::sync::mpsc::channel();
    let (acq_release_tx, acq_release_rx) = std::sync::mpsc::channel();
    let (late_closed_tx, late_closed_rx) = std::sync::mpsc::channel();
    let late_pool = StridedPool::new(AcquireMode::Valid);
    *late_pool.late_block_gate.lock().unwrap() = Some((acq_entered_tx, acq_release_rx));
    *late_pool.on_close.lock().unwrap() = Some(late_closed_tx);
    let (late_sink, w_entered_rx, w_release_tx, _) = make_failing_sink(&late_pool);
    let mut s_late = cpu_session(stereo_cal());
    s_late.set_constrained_look(false);
    s_late
        .add_sink(Box::new(late_sink), SinkOptions::threaded(2))
        .unwrap();
    s_late.render_frame(&frame, pose, Some(0)).unwrap();
    w_entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let late_coord = std::thread::spawn(move || {
        acq_entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        w_release_tx.send(()).unwrap();
        late_closed_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        acq_release_tx.send(()).unwrap();
    });
    assert_consume_failed(s_late.render_frame(&frame, pose, Some(1)).unwrap_err());
    late_coord.join().unwrap();
    let _ = s_late.finish();
}

#[cfg(target_os = "linux")]
#[test]
fn sink_owned_dmabuf_output_validation_handoff_and_mixed_fanout() {
    use crate::render::color::YuvSampleFormat;
    use crate::sink::{OutputBufferFrame, OutputBufferPool, SinkBuffer};
    use crate::source::{DmaBufPlane, DmaBufTiling};

    struct TestDmaPool {
        next_slot: AtomicUsize,
        dropped: Arc<AtomicUsize>,
        return_none: bool,
    }
    impl OutputBufferPool for TestDmaPool {
        fn acquire(
            &self,
            width: u32,
            height: u32,
            format: PixelFormat,
        ) -> Result<Option<SinkBuffer>, SinkError> {
            if self.return_none {
                return Ok(None);
            }
            let slot_id = self.next_slot.fetch_add(1, Ordering::Relaxed);
            let sample_format = if format == PixelFormat::P010 {
                YuvSampleFormat::P010
            } else {
                YuvSampleFormat::Unorm8
            };
            let bps = if sample_format == YuvSampleFormat::P010 {
                2u64
            } else {
                1u64
            };
            let pitch = u64::from(width) * bps + 16;
            let plane = |fd, rows| DmaBufPlane {
                fd,
                offset: 0,
                pitch,
                object_size: (u64::from(rows) - 1) * pitch + u64::from(width) * bps,
                tiling: DmaBufTiling::Linear,
            };
            Ok(Some(SinkBuffer::DmaBuf(Box::new(TestDmaSlot {
                slot_id,
                filled_tag: 0,
                width,
                height,
                sample_format,
                y: plane(100 + slot_id as i32, height),
                uv: plane(200 + slot_id as i32, height / 2),
                dropped: Arc::clone(&self.dropped),
            }))))
        }
    }

    type DmaReceived = Arc<Mutex<Vec<(usize, u32, Option<i64>)>>>;
    struct TestDmaSink {
        delivery: DeliveryFormat,
        expected: Option<(u32, u32)>,
        pool: Option<Arc<TestDmaPool>>,
        received: DmaReceived,
    }
    impl OutputSink for TestDmaSink {
        fn name(&self) -> &str {
            "dma-sink"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::DmaBuf(self.delivery)
        }
        fn expected_dims(&self) -> Option<(u32, u32)> {
            self.expected
        }
        fn buffer_pool(&self) -> Option<Arc<dyn OutputBufferPool>> {
            self.pool
                .as_ref()
                .map(|p| Arc::clone(p) as Arc<dyn OutputBufferPool>)
        }
        fn consume_buffer(&mut self, frame: OutputBufferFrame) -> Result<(), SinkError> {
            let slot = frame
                .buffer
                .into_dmabuf::<TestDmaSlot>()
                .ok()
                .expect("TestDmaSlot");
            self.received
                .lock()
                .unwrap()
                .push((slot.slot_id, slot.filled_tag, frame.pts_us));
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let make_pool = |return_none| {
        Arc::new(TestDmaPool {
            next_slot: AtomicUsize::new(0),
            dropped: Arc::new(AtomicUsize::new(0)),
            return_none,
        })
    };
    let make_sink = |delivery, expected, pool| {
        Box::new(TestDmaSink {
            delivery,
            expected,
            pool,
            received: DmaReceived::default(),
        })
    };

    // 1. add_sink rejections: CpuExecutor, non-DMA-BUF CustomExecutor, missing pool, format/dims mismatch.
    assert!(matches!(
        cpu_session(stereo_cal()).add_sink(
            make_sink(DeliveryFormat::Nv12, None, Some(make_pool(false))),
            SinkOptions::inline_lossy()
        ),
        Err(SessionError::Config(_))
    ));
    let (mock_no, _) = MockCustomExecutor::new(false);
    assert!(matches!(
        Session::with_executor(Executor::Custom(Box::new(mock_no))).add_sink(
            make_sink(DeliveryFormat::Nv12, None, Some(make_pool(false))),
            SinkOptions::inline_lossy()
        ),
        Err(SessionError::Config(_))
    ));
    let (mut mock_yes, _) = MockCustomExecutor::new(false);
    mock_yes.accepts_dmabuf = true;
    let mut s_check = Session::with_executor(Executor::Custom(Box::new(mock_yes)));
    assert!(matches!(
        s_check.add_sink(
            make_sink(DeliveryFormat::Nv12, None, None),
            SinkOptions::inline_lossy()
        ),
        Err(SessionError::Config(_))
    ));
    assert!(matches!(
        s_check.add_sink(
            make_sink(DeliveryFormat::P010, None, Some(make_pool(false))),
            SinkOptions::inline_lossy()
        ),
        Err(SessionError::Config(_))
    ));
    assert!(matches!(
        s_check.add_sink(
            make_sink(
                DeliveryFormat::Nv12,
                Some((W * 2, H)),
                Some(make_pool(false))
            ),
            SinkOptions::inline_lossy()
        ),
        Err(SessionError::Config(_))
    ));

    // 2. Inline/Threaded DMA-BUF handoff (Nv12 & P010) + downcast tag verification.
    for (delivery, options) in [
        (DeliveryFormat::Nv12, SinkOptions::inline_lossy()),
        (DeliveryFormat::Nv12, SinkOptions::threaded(2)),
        (DeliveryFormat::P010, SinkOptions::threaded(2)),
    ] {
        let (mut mock, _) = MockCustomExecutor::new(false);
        mock.accepts_dmabuf = true;
        mock.delivery = delivery;
        let mut s = Session::with_executor(Executor::Custom(Box::new(mock)));
        s.set_constrained_look(false);
        let pool = make_pool(false);
        let recv = DmaReceived::default();
        s.add_sink(
            Box::new(TestDmaSink {
                delivery,
                expected: Some((W, H)),
                pool: Some(Arc::clone(&pool)),
                received: Arc::clone(&recv),
            }),
            options,
        )
        .unwrap();
        run_all(
            &mut s,
            vec![
                sf(yuv_frame(&[40, 80], true), Some(0), None),
                sf(yuv_frame(&[50, 90], true), Some(33_333), None),
            ],
        )
        .unwrap();
        s.finish().unwrap();
        assert_eq!(
            recv.lock().unwrap().as_slice(),
            &[(0, 0xCAFE, Some(0)), (1, 0xCAFE, Some(33_333))]
        );
        assert_eq!(pool.dropped.load(Ordering::Relaxed), 2);
    }

    // 3. Mixed DMA-BUF + CpuBytes fan-out and Ok(None) DMA-BUF rejection.
    let (mut mock_mix, log_mix) = MockCustomExecutor::new(false);
    mock_mix.accepts_dmabuf = true;
    let mut s_mix = Session::with_executor(Executor::Custom(Box::new(mock_mix)));
    s_mix.set_constrained_look(false);
    let dma_recv = DmaReceived::default();
    s_mix
        .add_sink(
            Box::new(TestDmaSink {
                delivery: DeliveryFormat::Nv12,
                expected: None,
                pool: Some(make_pool(false)),
                received: Arc::clone(&dma_recv),
            }),
            SinkOptions::inline_lossy(),
        )
        .unwrap();
    let (cpu_cap, _) = attach_sink(&mut s_mix, "snapshot", SinkOptions::inline_lossy());
    s_mix
        .render_frame(&yuv_frame(&[60, 70], true), RenderPose::default(), Some(55))
        .unwrap();
    s_mix.finish().unwrap();
    assert_eq!(log_mix.lock().unwrap().rendered.len(), 2);
    assert_eq!(
        (
            dma_recv.lock().unwrap().len(),
            cpu_cap.lock().unwrap().len()
        ),
        (1, 1)
    );

    let (mut mock_none, _) = MockCustomExecutor::new(false);
    mock_none.accepts_dmabuf = true;
    let mut s_none = Session::with_executor(Executor::Custom(Box::new(mock_none)));
    s_none.set_constrained_look(false);
    s_none
        .add_sink(
            make_sink(DeliveryFormat::Nv12, None, Some(make_pool(true))),
            SinkOptions {
                delivery: SinkDelivery::Inline,
                on_error: SinkErrorPolicy::Abort,
            },
        )
        .unwrap();
    assert!(matches!(
        s_none.render_frame(&yuv_frame(&[60, 70], true), RenderPose::default(), Some(0)),
        Err(SessionError::Sink(_))
    ));
}
