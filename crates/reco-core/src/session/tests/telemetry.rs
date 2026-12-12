//! Host timing, parallel overlap accounting, fixed pipeline delay, and sink health invariants.

use super::*;
use crate::source::{CaptureTiming, SourceFrame};
use crate::telemetry::{
    FrameTiming, PipelineBottleneck, SessionHealthStatus, SinkHealth, SinkPolicyKind,
    TelemetrySink, TelemetrySnapshot,
};
use std::time::{Duration, Instant};

struct MeasuredDetector(Arc<Mutex<Duration>>);
impl Detector for MeasuredDetector {
    fn name(&self) -> &'static str {
        "measured"
    }
    fn detect(
        &mut self,
        camera: usize,
        _: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let start = Instant::now();
        std::thread::sleep(Duration::from_millis(2));
        *self.0.lock().unwrap() += start.elapsed();
        Ok(vec![Detection {
            camera,
            class_id: 1,
            confidence: 0.9,
            center_x: 0.5,
            center_y: 0.5,
            width: 0.1,
            height: 0.1,
        }])
    }
}

struct Ball(Arc<Mutex<Duration>>);
impl Tracker for Ball {
    fn class_id(&self) -> u16 {
        1
    }
    fn reset(&mut self) {}
    fn update(&mut self, _: &[MappedDetection], _: &[usize], _: f64) -> Vec<TrackedEntity> {
        let start = Instant::now();
        std::thread::sleep(Duration::from_millis(1));
        *self.0.lock().unwrap() += start.elapsed();
        vec![TrackedEntity {
            id: 0,
            class_id: 1,
            yaw: 0.0,
            pitch: 0.0,
            confidence: 1.0,
            state: TrackState::Tracking,
            age_frames: 1,
            origin: 0,
        }]
    }
}

struct Hold(Arc<Mutex<Duration>>);
impl Panner for Hold {
    fn decide(&mut self, _: &WorldState, ctx: &PanContext<'_>) -> WorldPose {
        let start = Instant::now();
        std::thread::sleep(Duration::from_millis(1));
        *self.0.lock().unwrap() += start.elapsed();
        ctx.previous_pose
    }
    fn reset(&mut self) {}
}

struct Snapshots(Arc<Mutex<Vec<TelemetrySnapshot>>>);
impl TelemetrySink for Snapshots {
    fn on_snapshot(&mut self, snapshot: &TelemetrySnapshot) {
        self.0.lock().unwrap().push(snapshot.clone());
    }
}

struct SlowOutput {
    inner: Nv12CheckingSink,
    delay: Duration,
}
impl OutputSink for SlowOutput {
    fn name(&self) -> &str {
        "slow-encoder"
    }
    fn wants(&self) -> SinkInput {
        self.inner.wants()
    }
    fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
        std::thread::sleep(self.delay);
        self.inner.consume(frame)
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        self.inner.finish()
    }
}

struct FailingOptionalSink {
    fail_on: u64,
    seen: u64,
    drops: u64,
}
impl OutputSink for FailingOptionalSink {
    fn name(&self) -> &str {
        "optional-stream"
    }
    fn wants(&self) -> SinkInput {
        SinkInput::CpuBytes(crate::sink::PixelFormat::Nv12)
    }
    fn dropped_frames(&self) -> u64 {
        self.drops
    }
    fn consume(&mut self, _: OutputFrame<'_>) -> Result<(), SinkError> {
        if self.seen == 1 {
            self.drops += 1;
        }
        if self.seen >= self.fail_on {
            return Err(SinkError::Consume {
                frame_index: Some(self.seen),
                reason: "peer disconnected".into(),
            });
        }
        self.seen += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        Ok(())
    }
}

struct FreshnessSource {
    captures: std::vec::IntoIter<CaptureTiming>,
    fps: f64,
}
impl FrameSource for FreshnessSource {
    fn info(&self) -> SourceInfo {
        let mut info = MockSource::new(0).info();
        info.fps = self.fps;
        info
    }
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        Ok(self.captures.next().map(|capture| SourceFrame {
            images: solid_frame(),
            pts_us: None,
            capture: Some(capture),
        }))
    }
}

#[test]
fn immediate_and_buffered_count_sparse_work_and_observations_once() {
    for depth in [0, 1, 12] {
        let mut session = build_cpu_session();
        session.core_mut().set_constrained_look(false);
        session.set_lookahead(depth, usize::MAX);
        let measured = Arc::new(Mutex::new(Duration::ZERO));
        session.set_detector(Box::new(MeasuredDetector(measured.clone())));
        session.set_detection_interval(2);
        let tracking = Arc::new(Mutex::new(Duration::ZERO));
        session.set_ball_tracker(Box::new(Ball(tracking.clone())));
        session.set_panner(Box::new(Hold(tracking.clone())));
        let snapshots = Arc::new(Mutex::new(Vec::new()));
        session.set_telemetry_sink(Box::new(Snapshots(snapshots.clone())), 1);
        session
            .run(
                &mut MockSource::new(6),
                u64::MAX,
                &AtomicBool::new(false),
                None,
            )
            .unwrap();
        let snapshot = session.telemetry_snapshot();
        let observed_ms = measured.lock().unwrap().as_secs_f32() * 1000.0;
        assert_eq!(snapshot.frames_processed, 6);
        assert_eq!(snapshot.total_detections, 12);
        assert_eq!(snapshot.ball_presence_pct, 100.0);
        assert!(snapshot.avg_detection_ms * 6.0 >= observed_ms - 0.001);
        assert!(snapshot.avg_tracking_ms > 0.0);
        assert!(
            snapshot.avg_tracking_ms * 6.0
                >= tracking.lock().unwrap().as_secs_f32() * 1000.0 - 0.001
        );
        // Disjoint pipeline segments must never exceed avg_total_ms.
        let disjoint_sum =
            snapshot.avg_host_work_ms + snapshot.avg_source_wait_ms + snapshot.avg_sink_wait_ms;
        assert!(
            disjoint_sum <= snapshot.avg_total_ms + 0.05,
            "depth={depth}: disjoint_sum={disjoint_sum} > avg_total_ms={}",
            snapshot.avg_total_ms
        );
        // Fixed pipeline_delay_ms equals lookahead_frames * (1000 / 30) on CPU.
        assert_eq!(snapshot.pipeline_delay_frames, depth as u32);
        let expected_delay_ms = (depth as f64 * 1000.0 / 30.0) as f32;
        assert!(
            (snapshot.pipeline_delay_ms - expected_delay_ms).abs() < 0.01,
            "depth={depth}: delay={} expected={expected_delay_ms}",
            snapshot.pipeline_delay_ms
        );
        let snapshots = snapshots.lock().unwrap();
        assert_eq!(snapshots.len(), 6);
        assert_eq!(snapshots.last().unwrap().total_detections, 12);
        // Known skipped work contributes zero rather than disappearing from the average.
        assert!(snapshots[1].avg_detection_ms < snapshots[0].avg_detection_ms);
    }
}

#[test]
fn buffered_frame_retains_injected_producer_timing() {
    let mut session = build_cpu_session();
    session.core_mut().set_constrained_look(false);
    let frame = super::super::frame_buffer::BufferedFrame {
        frame: Some(solid_frame()),
        pts_us: None,
        world_state: WorldState::default(),
        detections: Vec::new(),
        elapsed_ms: 0.0,
        retained_bytes: 0,
        timing: FrameTiming {
            source_wait: Some(Duration::from_millis(3)),
            upload: Some(Duration::from_millis(5)),
            detection: Some(Duration::from_millis(12)),
            tracking: Some(Duration::from_millis(7)),
            total: Some(Duration::from_millis(40)),
            ..Default::default()
        },
        capture_age_ms: Some(14.5),
        repeated_source: true,
        #[cfg(feature = "gpu")]
        vram_slot: None,
    };
    session
        .process_frame_any(
            frame.frame.as_ref(),
            Duration::ZERO,
            frame.pts_us,
            frame.timing,
            Instant::now(),
            &FrameLoopContext {
                tracking_complete: true,
                frame_seconds: 1.0 / 30.0,
                capture_age_ms: frame.capture_age_ms,
                repeated_source: frame.repeated_source,
                ..Default::default()
            },
        )
        .unwrap();
    let snapshot = session.telemetry_snapshot();
    assert_eq!(snapshot.avg_source_wait_ms, 3.0);
    assert_eq!(snapshot.avg_upload_ms, 5.0);
    assert_eq!(snapshot.avg_detection_ms, 12.0);
    assert!(snapshot.avg_tracking_ms >= 7.0);
    assert!(snapshot.avg_total_ms >= 40.0);
    assert_eq!(snapshot.health.repeated_source_frames, 1);
    assert_eq!(snapshot.health.latest_capture_age_ms, Some(14.5));
    assert_eq!(snapshot.health.avg_capture_age_ms, Some(14.5));
}

#[test]
fn slow_threaded_sink_separates_submit_work_from_sink_wait_and_identifies_bottleneck() {
    let mut session = build_cpu_session();
    session.core_mut().set_constrained_look(false);
    session
        .add_sink(
            Box::new(SlowOutput {
                inner: Nv12CheckingSink {
                    frames: Arc::new(AtomicU64::new(0)),
                },
                delay: Duration::from_millis(25),
            }),
            crate::session::SinkOptions::threaded(1),
        )
        .unwrap();
    let received = Arc::new(Mutex::new(Vec::new()));
    session.set_telemetry_sink(Box::new(Snapshots(received.clone())), 1);
    session
        .run(
            &mut MockSource::new(6),
            u64::MAX,
            &AtomicBool::new(false),
            None,
        )
        .unwrap();
    session.finish().unwrap();

    let polled = session.telemetry_snapshot();
    let snapshots = received.lock().unwrap();
    let pushed = snapshots.last().unwrap();
    assert_eq!(pushed.frames_processed, polled.frames_processed);
    assert_eq!(pushed.avg_encode_worker_ms, polled.avg_encode_worker_ms);
    assert_eq!(pushed.backpressure_stalls, polled.backpressure_stalls);
    assert_eq!(pushed.backpressure_ms, polled.backpressure_ms);
    assert!(polled.avg_encode_worker_ms >= 20.0);
    assert!(polled.backpressure_stalls > 0);
    assert!(polled.avg_sink_wait_ms > 0.0);
    // Backpressure wait is accounted in avg_sink_wait_ms, not double-counted in avg_submit_ms.
    assert!(polled.avg_submit_ms < polled.avg_sink_wait_ms);
    assert!(
        polled.avg_host_work_ms + polled.avg_source_wait_ms + polled.avg_sink_wait_ms
            <= polled.avg_total_ms + 0.05
    );
    assert_eq!(polled.bottleneck, PipelineBottleneck::Sink);
    assert_eq!(polled.sinks.len(), 1);
    assert_eq!(polled.sinks[0].name, "slow-encoder");
    assert_eq!(polled.sinks[0].health, SinkHealth::Finished);
    assert!(polled.sinks[0].backpressure_recent);
    assert_eq!(polled.sinks[0].frames_consumed, 6);
    assert_eq!(polled.sinks[0].frames_submitted, 6);
    assert_eq!(polled.health.status, SessionHealthStatus::Healthy);
    assert!(polled.health.recording_unaffected);
    // Normal backpressure pacing with zero drops keeps mid-run health healthy too.
    assert!(
        snapshots[..6]
            .iter()
            .all(|s| s.health.status == SessionHealthStatus::Healthy)
    );
    assert!(snapshots[..6].iter().any(|s| s.avg_encode_worker_ms > 0.0));
    drop(snapshots);

    // Repeated finish preserves finalized sink telemetry without duplicating counters.
    session.finish().unwrap();
    let repeated = session.telemetry_snapshot();
    assert_eq!(repeated.backpressure_stalls, polled.backpressure_stalls);
    assert_eq!(repeated.backpressure_ms, polled.backpressure_ms);
    assert_eq!(repeated.sinks.len(), 1);
}

#[test]
fn detached_optional_sink_preserves_stats_and_keeps_recording_unaffected() {
    let mut session = build_cpu_session();
    session.core_mut().set_constrained_look(false);
    let rec_frames = Arc::new(AtomicU64::new(0));
    session
        .add_sink(
            Box::new(Nv12CheckingSink {
                frames: rec_frames.clone(),
            }),
            crate::session::SinkOptions::threaded(2),
        )
        .unwrap();
    session
        .add_sink(
            Box::new(FailingOptionalSink {
                fail_on: 3,
                seen: 0,
                drops: 0,
            }),
            crate::session::SinkOptions::inline_lossy(),
        )
        .unwrap();

    session
        .run(
            &mut MockSource::new(6),
            u64::MAX,
            &AtomicBool::new(false),
            None,
        )
        .unwrap();
    session.finish().unwrap();

    assert_eq!(rec_frames.load(Ordering::Relaxed), 6);
    let snap = session.telemetry_snapshot();
    assert_eq!(snap.health.status, SessionHealthStatus::Degraded);
    assert!(snap.health.recording_unaffected);
    assert_eq!(snap.health.sink_frames_dropped, 1);
    assert_eq!(snap.sinks.len(), 2);

    let detached = snap
        .sinks
        .iter()
        .find(|s| s.name == "optional-stream")
        .expect("detached sink preserved in telemetry");
    assert_eq!(detached.error_policy, SinkPolicyKind::Detach);
    assert_eq!(detached.health, SinkHealth::Detached);
    assert_eq!(detached.frames_consumed, 3);
    assert_eq!(detached.frames_dropped, 1);
    assert!(
        detached
            .last_error
            .as_deref()
            .is_some_and(|e| e.contains("peer disconnected"))
    );

    let recording = snap
        .sinks
        .iter()
        .find(|s| s.error_policy == SinkPolicyKind::Abort)
        .expect("recording sink present");
    assert_eq!(recording.health, SinkHealth::Finished);
    assert_eq!(recording.frames_consumed, 6);
    assert_eq!(recording.frames_dropped, 0);

    // Starting a new recording cycle clears retired sinks from the previous finished cycle.
    session
        .add_sink(
            Box::new(Nv12CheckingSink {
                frames: Arc::new(AtomicU64::new(0)),
            }),
            crate::session::SinkOptions::threaded(2),
        )
        .unwrap();
    let fresh = session.telemetry_snapshot();
    assert_eq!(fresh.sinks.len(), 1);
    assert_eq!(fresh.health.status, SessionHealthStatus::Healthy);
    assert!(fresh.health.recording_unaffected);
    session.finish_sinks().unwrap();
}

#[test]
fn cancellation_and_output_limits_record_discarded_lookahead_and_keep_output_count_exact() {
    for cancelled in [false, true] {
        let mut session = build_cpu_session();
        session.core_mut().set_constrained_look(false);
        session.set_lookahead(12, usize::MAX);
        let result = session
            .run(
                &mut MockSource::new(6),
                2,
                &AtomicBool::new(cancelled),
                None,
            )
            .unwrap();
        let snap = session.telemetry_snapshot();
        assert_eq!(snap.frames_processed, result.frames_processed);
        assert_eq!(result.frames_processed, if cancelled { 0 } else { 2 });
        assert_eq!(
            snap.health.lookahead_frames_discarded,
            if cancelled { 0 } else { 4 }
        );
    }
}

#[test]
fn capture_freshness_and_direct_render_keep_counts_consistent() {
    let mut session = build_cpu_session();
    session.core_mut().set_constrained_look(false);
    let mut source = FreshnessSource {
        fps: 30.0,
        captures: vec![
            CaptureTiming {
                times_us: vec![10_000, 12_000],
                at_us: 20_000, // max age = 10 ms
                max_age_us: Some(50_000),
            },
            CaptureTiming {
                times_us: vec![10_000, 45_000], // camera 0 repeated! max age = 40 ms
                at_us: 50_000,
                max_age_us: Some(50_000),
            },
        ]
        .into_iter(),
    };
    session
        .run(&mut source, u64::MAX, &AtomicBool::new(false), None)
        .unwrap();
    let snap = session.telemetry_snapshot();
    assert_eq!(snap.health.repeated_source_frames, 1);
    assert_eq!(snap.health.latest_capture_age_ms, Some(40.0));
    assert_eq!(snap.health.avg_capture_age_ms, Some(25.0));

    // Direct render_frame stays in lockstep with session.frame_count() and
    // bypasses configured lookahead in reported pipeline_delay_ms.
    session.set_lookahead(10, usize::MAX);
    session
        .render_frame(&solid_frame(), crate::geometry::RenderPose::default(), None)
        .unwrap();
    assert_eq!(session.frame_count(), 3);
    let after_direct = session.telemetry_snapshot();
    assert_eq!(after_direct.frames_processed, 3);
    assert_eq!(after_direct.pipeline_delay_frames, 0);
    assert_eq!(after_direct.pipeline_delay_ms, 0.0);
}
