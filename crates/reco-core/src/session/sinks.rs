//! Sink attachment and delivery fan-out for
//! [`StitchSession`](crate::session::StitchSession).
//!
//! The session owns a list of attached
//! [`OutputSink`](crate::sink::OutputSink)s and fans every rendered
//! frame out to all of them. Attach-time
//! [`SinkOptions`](crate::session::SinkOptions) decide two things the
//! sink itself cannot know:
//!
//! - **Delivery**: lossless sinks (encoders) run on a dedicated
//!   thread with a bounded queue that blocks the render loop when
//!   full (backpressure); lossy sinks (snapshot taps, previews) are
//!   called inline on the render thread and must never block -
//!   threading them would cost a full-frame memcpy per frame even
//!   when the sink keeps one frame in thirty.
//! - **Error policy**: whether a failing sink aborts the session
//!   (a batch export losing its only encoder) or is detached with a
//!   warning while the others continue (a live stream dropping while
//!   the recording carries on).

use std::time::{Duration, Instant};

use crate::sink::{DeliveryFormat, OutputFrame, OutputSink, SinkError, SinkInput};
use crate::sink_thread::{SinkThread, SubmitTiming};
use crate::telemetry::{
    DurationRing, SinkDeliveryKind, SinkHealth, SinkPolicyKind, SinkTelemetry, TELEMETRY_WINDOW,
};

/// How the session hands frames to a sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinkDelivery {
    /// The sink runs on a dedicated thread behind a bounded queue of
    /// `queue_depth` frames. Each frame is copied into a pooled
    /// buffer; a full queue blocks the render loop (backpressure).
    /// For lossless consumers: encoders, file writers.
    Threaded {
        /// Frames in flight between the render thread and the sink
        /// thread (typically 2).
        queue_depth: usize,
    },
    /// The sink is called on the render thread with the frame
    /// borrowed straight from the readback buffer - zero copies from
    /// the session's side. `consume` must not block; a sink that
    /// needs real work off-loads internally (channel + own thread)
    /// and drops frames when it falls behind.
    Inline,
}

/// What happens when a sink returns an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinkErrorPolicy {
    /// Propagate the error; the session run fails.
    Abort,
    /// Log a warning, detach the sink, and keep delivering to the
    /// rest. The failure surfaces once; the run continues.
    Detach,
}

/// Attach-time configuration for a sink.
///
/// Delivery and error policy are deployment decisions, not sink
/// properties: the same RTMP sink can be fatal in a stream-only run
/// and disposable next to a recording.
#[derive(Debug, Clone, Copy)]
pub struct SinkOptions {
    /// How frames reach the sink.
    pub delivery: SinkDelivery,
    /// What a sink error does to the session.
    pub on_error: SinkErrorPolicy,
}

impl SinkOptions {
    /// Lossless sink on its own thread, aborting the session on
    /// failure. The encoder archetype.
    pub fn threaded(queue_depth: usize) -> Self {
        Self {
            delivery: SinkDelivery::Threaded { queue_depth },
            on_error: SinkErrorPolicy::Abort,
        }
    }

    /// Non-blocking sink called on the render thread, detached on
    /// failure. The snapshot/preview-tap archetype.
    pub fn inline_lossy() -> Self {
        Self {
            delivery: SinkDelivery::Inline,
            on_error: SinkErrorPolicy::Detach,
        }
    }
}

/// A sink attached to the session, wrapped per its delivery mode.
pub(crate) struct AttachedSink {
    runner: SinkRunner,
    on_error: SinkErrorPolicy,
    /// Captured at attach time; threaded sinks move to their thread.
    name: String,
    /// Last error observed on this sink (preserve failure across finish/telemetry).
    last_error: Option<String>,
}

struct InlineSinkState {
    sink: Box<dyn OutputSink>,
    frames_submitted: u64,
    frames_consumed: u64,
    consume_window: DurationRing<TELEMETRY_WINDOW>,
    finished: bool,
}

enum SinkRunner {
    Threaded(SinkThread),
    Inline(Box<InlineSinkState>),
}

impl SinkErrorPolicy {
    fn as_telemetry_kind(self) -> SinkPolicyKind {
        match self {
            Self::Abort => SinkPolicyKind::Abort,
            Self::Detach => SinkPolicyKind::Detach,
        }
    }
}

impl AttachedSink {
    pub(crate) fn new(
        sink: Box<dyn OutputSink>,
        options: SinkOptions,
        width: u32,
        height: u32,
    ) -> Self {
        let name = sink.name().to_string();
        let runner = match options.delivery {
            SinkDelivery::Threaded { queue_depth } => {
                log::info!("Sink '{name}': threaded delivery, queue depth {queue_depth}");
                SinkRunner::Threaded(SinkThread::new(sink, width, height, queue_depth))
            }
            SinkDelivery::Inline => {
                log::info!("Sink '{name}': inline delivery on the render thread");
                SinkRunner::Inline(Box::new(InlineSinkState {
                    sink,
                    frames_submitted: 0,
                    frames_consumed: 0,
                    consume_window: DurationRing::new(),
                    finished: false,
                }))
            }
        };
        Self {
            runner,
            on_error: options.on_error,
            name,
            last_error: None,
        }
    }

    /// Snapshot of this sink's telemetry and health.
    pub(crate) fn telemetry(&self) -> SinkTelemetry {
        let policy = self.on_error.as_telemetry_kind();
        match &self.runner {
            SinkRunner::Threaded(t) => {
                let mut snap = t.telemetry(&self.name, policy);
                if snap.last_error.is_none()
                    && let Some(err) = &self.last_error
                {
                    snap.last_error = Some(err.clone());
                    snap.health = if policy == SinkPolicyKind::Detach {
                        SinkHealth::Detached
                    } else {
                        SinkHealth::Failed
                    };
                }
                snap
            }
            SinkRunner::Inline(state) => {
                let frames_dropped = state.sink.dropped_frames();
                let health = if self.last_error.is_some() {
                    if policy == SinkPolicyKind::Detach {
                        SinkHealth::Detached
                    } else {
                        SinkHealth::Failed
                    }
                } else if state.finished {
                    SinkHealth::Finished
                } else if frames_dropped > 0 {
                    SinkHealth::Degraded
                } else {
                    SinkHealth::Healthy
                };
                SinkTelemetry {
                    name: self.name.clone(),
                    delivery: SinkDeliveryKind::Inline,
                    error_policy: policy,
                    health,
                    frames_submitted: state.frames_submitted,
                    frames_consumed: state.frames_consumed,
                    frames_dropped,
                    queue_depth: 0,
                    queue_capacity: 0,
                    avg_consume_ms: state.consume_window.avg_ms(),
                    backpressure_stalls: 0,
                    backpressure_ms: 0.0,
                    backpressure_recent: false,
                    last_error: self.last_error.clone(),
                }
            }
        }
    }

    fn deliver(&mut self, frame: OutputFrame<'_>) -> Result<SubmitTiming, SinkError> {
        let result = match &mut self.runner {
            SinkRunner::Threaded(t) => t.submit(frame),
            SinkRunner::Inline(state) => {
                state.frames_submitted += 1;
                let t0 = Instant::now();
                let res = state.sink.consume(frame);
                let elapsed = t0.elapsed();
                if res.is_ok() {
                    state.frames_consumed += 1;
                    state.consume_window.push(elapsed);
                }
                res.map(|()| SubmitTiming {
                    work: elapsed,
                    wait: Duration::ZERO,
                })
            }
        };
        if let Err(err) = &result
            && self.last_error.is_none()
        {
            self.last_error = Some(err.to_string());
        }
        result
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        let result = match &mut self.runner {
            SinkRunner::Threaded(t) => t.finish(),
            SinkRunner::Inline(state) => {
                state.finished = true;
                state.sink.finish()
            }
        };
        if let Err(err) = &result
            && self.last_error.is_none()
        {
            self.last_error = Some(err.to_string());
        }
        result
    }
}

pub(crate) fn validate_sink_input(
    delivery: DeliveryFormat,
    wants: SinkInput,
    name: &str,
) -> Result<(), String> {
    let provided = SinkInput::CpuBytes(delivery.pixel_format());
    if wants == provided {
        Ok(())
    } else {
        Err(format!(
            "sink '{name}' wants {wants:?}, but the session delivers {provided:?}"
        ))
    }
}

pub(crate) fn validate_sink_dims(
    expected: Option<(u32, u32)>,
    delivered: (u32, u32),
    name: &str,
) -> Result<(), String> {
    match expected {
        Some(exp) if exp != delivered => Err(format!(
            "sink '{name}' expects {}x{} frames, but the session delivers {}x{} \
             (query StitchSession::delivery_dims before opening the sink)",
            exp.0, exp.1, delivered.0, delivered.1
        )),
        _ => Ok(()),
    }
}

/// Fan one packed frame out to every attached sink, in attach order.
///
/// Returns disjoint active submit work and blocking backpressure wait summed across sinks.
/// `pts_us` belongs to this image, not the current render submission.
/// A sink error either propagates (Abort) or detaches that sink with a warning,
/// preserving its final telemetry in `retired_sinks`, and keeps going (Detach).
pub(crate) fn deliver_frame(
    sinks: &mut Vec<AttachedSink>,
    retired_sinks: &mut Vec<SinkTelemetry>,
    frame: OutputFrame<'_>,
) -> Result<SubmitTiming, SinkError> {
    let mut total = SubmitTiming::default();
    let mut i = 0;
    while i < sinks.len() {
        match sinks[i].deliver(frame) {
            Ok(timing) => {
                total.work += timing.work;
                total.wait += timing.wait;
                i += 1;
            }
            Err(e) => match sinks[i].on_error {
                SinkErrorPolicy::Abort => return Err(e),
                SinkErrorPolicy::Detach => {
                    log::warn!(
                        "Sink '{}' failed ({e}); detaching, {} sink(s) continue",
                        sinks[i].name,
                        sinks.len() - 1
                    );
                    let mut detached = sinks.remove(i);
                    if let Err(error) = detached.finish() {
                        log::warn!(
                            "Detached sink '{}' failed to finish: {error}",
                            detached.name
                        );
                    }
                    let mut snap = detached.telemetry();
                    snap.health = SinkHealth::Detached;
                    if snap.last_error.is_none() {
                        snap.last_error = Some(e.to_string());
                    }
                    retired_sinks.push(snap);
                }
            },
        }
    }
    Ok(total)
}

/// Finish every sink in attach order, capturing final telemetry in `retired_sinks`.
///
/// All sinks get their `finish` call even when an earlier one fails,
/// so every output file is finalized; the first Abort-policy error is
/// returned afterwards, Detach-policy errors are logged.
pub(crate) fn finish_all(
    sinks: &mut Vec<AttachedSink>,
    retired_sinks: &mut Vec<SinkTelemetry>,
) -> Result<(), SinkError> {
    let mut first_abort: Option<SinkError> = None;
    for sink in sinks.iter_mut() {
        if let Err(e) = sink.finish() {
            match sink.on_error {
                SinkErrorPolicy::Abort => {
                    if first_abort.is_none() {
                        first_abort = Some(e);
                    } else {
                        log::warn!("Sink '{}' also failed to finish: {e}", sink.name);
                    }
                }
                SinkErrorPolicy::Detach => {
                    log::warn!("Sink '{}' failed to finish: {e}", sink.name);
                }
            }
        }
        retired_sinks.push(sink.telemetry());
    }
    sinks.clear();
    match first_abort {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sink::PixelFormat;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    /// Records every frame it consumes and its finish call.
    struct RecordingSink {
        label: &'static str,
        frames: Arc<Mutex<Vec<Vec<u8>>>>,
        finished: Arc<AtomicU64>,
        /// Fail consume from this frame count on (u64::MAX = never).
        fail_after: u64,
        fail_finish: bool,
        seen: u64,
    }

    impl RecordingSink {
        fn new(
            label: &'static str,
            frames: Arc<Mutex<Vec<Vec<u8>>>>,
            finished: Arc<AtomicU64>,
        ) -> Self {
            Self {
                label,
                frames,
                finished,
                fail_after: u64::MAX,
                fail_finish: false,
                seen: 0,
            }
        }
    }

    impl OutputSink for RecordingSink {
        fn name(&self) -> &str {
            self.label
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
            if self.seen >= self.fail_after {
                return Err(SinkError::Consume {
                    frame_index: Some(self.seen),
                    reason: "scripted failure".into(),
                });
            }
            self.seen += 1;
            self.frames.lock().unwrap().push(frame.data.to_vec());
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            self.finished.fetch_add(1, Ordering::SeqCst);
            if self.fail_finish {
                return Err(SinkError::Finish {
                    reason: "scripted finalization failure".into(),
                });
            }
            Ok(())
        }
    }

    fn attach(sink: RecordingSink, options: SinkOptions) -> AttachedSink {
        AttachedSink::new(Box::new(sink), options, 16, 16)
    }

    fn frame(data: &[u8], pts_us: i64) -> OutputFrame<'_> {
        OutputFrame {
            data,
            width: 16,
            height: 16,
            format: PixelFormat::Nv12,
            pts_us: Some(pts_us),
        }
    }

    #[test]
    fn all_sinks_see_identical_frames() {
        let (f1, f2) = (
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(Mutex::new(Vec::new())),
        );
        let done = Arc::new(AtomicU64::new(0));
        let mut sinks = vec![
            attach(
                RecordingSink::new("threaded", f1.clone(), done.clone()),
                SinkOptions::threaded(2),
            ),
            attach(
                RecordingSink::new("inline", f2.clone(), done.clone()),
                SinkOptions::inline_lossy(),
            ),
        ];

        let mut retired = Vec::new();
        for i in 0..5u8 {
            deliver_frame(
                &mut sinks,
                &mut retired,
                frame(&[i; 16 * 16 * 3 / 2], i64::from(i)),
            )
            .unwrap();
        }
        finish_all(&mut sinks, &mut retired).unwrap();
        assert_eq!(retired.len(), 2);
        assert!(retired.iter().all(|s| s.health == SinkHealth::Finished));

        let (f1, f2) = (f1.lock().unwrap(), f2.lock().unwrap());
        assert_eq!(f1.len(), 5);
        assert_eq!(*f1, *f2, "threaded and inline sinks saw different frames");
        assert_eq!(done.load(Ordering::SeqCst), 2, "both sinks finished");
    }

    #[test]
    fn detach_sink_failure_is_isolated() {
        let (f1, f2) = (
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(Mutex::new(Vec::new())),
        );
        let done = Arc::new(AtomicU64::new(0));
        let mut failing = RecordingSink::new("flaky", f1.clone(), done.clone());
        failing.fail_after = 2;
        failing.fail_finish = true;
        let mut sinks = vec![
            attach(failing, SinkOptions::inline_lossy()),
            attach(
                RecordingSink::new("stable", f2.clone(), done.clone()),
                SinkOptions::inline_lossy(),
            ),
        ];

        let mut retired = Vec::new();
        for i in 0..5u8 {
            deliver_frame(
                &mut sinks,
                &mut retired,
                frame(&[i; 16 * 16 * 3 / 2], i64::from(i)),
            )
            .unwrap();
        }

        assert_eq!(sinks.len(), 1, "failing sink was detached");
        assert_eq!(retired.len(), 1, "detached sink telemetry was preserved");
        assert_eq!(retired[0].name, "flaky");
        assert_eq!(retired[0].health, SinkHealth::Detached);
        assert!(retired[0].last_error.is_some());
        assert_eq!(f1.lock().unwrap().len(), 2, "flaky sink kept its 2 frames");
        assert_eq!(f2.lock().unwrap().len(), 5, "stable sink saw every frame");
        assert_eq!(
            done.load(Ordering::SeqCst),
            1,
            "detached sink was finalized"
        );
        finish_all(&mut sinks, &mut retired).unwrap();
        assert_eq!(done.load(Ordering::SeqCst), 2, "both sinks finished once");
    }

    #[test]
    fn abort_sink_failure_propagates() {
        let frames = Arc::new(Mutex::new(Vec::new()));
        let done = Arc::new(AtomicU64::new(0));
        let mut failing = RecordingSink::new("critical", frames.clone(), done.clone());
        failing.fail_after = 0;
        let mut sinks = vec![attach(
            failing,
            SinkOptions {
                delivery: SinkDelivery::Inline,
                on_error: SinkErrorPolicy::Abort,
            },
        )];

        let mut retired = Vec::new();
        let err = deliver_frame(&mut sinks, &mut retired, frame(&[0; 16 * 16 * 3 / 2], 0));
        assert!(err.is_err(), "abort-policy sink error must propagate");
        assert_eq!(sinks[0].telemetry().health, SinkHealth::Failed);
    }

    #[test]
    fn finish_reaches_every_sink_despite_failure() {
        struct FailingFinish;
        impl OutputSink for FailingFinish {
            fn name(&self) -> &str {
                "bad-finish"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn consume(&mut self, _f: OutputFrame<'_>) -> Result<(), SinkError> {
                Ok(())
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Err(SinkError::Finish {
                    reason: "scripted".into(),
                })
            }
        }

        let frames = Arc::new(Mutex::new(Vec::new()));
        let done = Arc::new(AtomicU64::new(0));
        let mut sinks = vec![
            AttachedSink::new(
                Box::new(FailingFinish),
                SinkOptions {
                    delivery: SinkDelivery::Inline,
                    on_error: SinkErrorPolicy::Abort,
                },
                16,
                16,
            ),
            attach(
                RecordingSink::new("after", frames, done.clone()),
                SinkOptions::inline_lossy(),
            ),
        ];

        let mut retired = Vec::new();
        let result = finish_all(&mut sinks, &mut retired);
        assert!(result.is_err(), "abort-policy finish error propagates");
        assert_eq!(retired.len(), 2);
        assert_eq!(retired[0].health, SinkHealth::Failed);
        assert_eq!(retired[1].health, SinkHealth::Finished);
        assert_eq!(
            done.load(Ordering::SeqCst),
            1,
            "the sink after the failing one was still finished"
        );
    }

    #[test]
    fn rgba_sink_is_rejected() {
        struct RgbaSink;
        impl OutputSink for RgbaSink {
            fn name(&self) -> &str {
                "rgba"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Rgba8)
            }
            fn consume(&mut self, _f: OutputFrame<'_>) -> Result<(), SinkError> {
                Ok(())
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Ok(())
            }
        }
        assert!(
            validate_sink_input(DeliveryFormat::Nv12, RgbaSink.wants(), RgbaSink.name()).is_err()
        );
    }

    #[test]
    fn mismatched_expected_dims_is_rejected_while_none_and_matching_pass() {
        assert!(validate_sink_dims(None, (640, 360), "snapshot").is_ok());
        assert!(validate_sink_dims(Some((640, 360)), (640, 360), "libx264").is_ok());

        let err = validate_sink_dims(Some((642, 360)), (640, 360), "libx264")
            .expect_err("mismatched dimensions must be rejected");
        assert!(err.contains("642x360"), "{err}");
        assert!(err.contains("640x360"), "{err}");
        assert!(err.contains("delivery_dims"), "{err}");
    }

    #[test]
    fn session_add_sink_rejects_mismatched_expected_dims_at_attach_time() {
        use crate::calibration::{Calibration, Framing, Lens};
        use crate::projection::Cylinder;
        use crate::render::viewport::ViewportSize;
        use crate::session::{SessionError, StitchSession};
        use crate::stitch::{CpuExecutor, Executor};

        struct FixedSizeSink((u32, u32));
        impl OutputSink for FixedSizeSink {
            fn name(&self) -> &str {
                "fixed-encoder"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn expected_dims(&self) -> Option<(u32, u32)> {
                Some(self.0)
            }
            fn consume(&mut self, _f: OutputFrame<'_>) -> Result<(), SinkError> {
                Ok(())
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Ok(())
            }
        }

        let cal = Calibration::new(
            vec![Lens::flat(320, 180)],
            Cylinder::default(),
            Framing {
                axis_offset: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        // Viewport width 642 rounds down to 640 for NV12 delivery.
        let exec = CpuExecutor::new(
            cal,
            ViewportSize {
                width: 642,
                height: 360,
            },
            vec![(320, 180)],
            false,
        )
        .expect("cpu executor");
        let mut session = StitchSession::with_executor(Executor::Cpu(Box::new(exec))).unwrap();
        assert_eq!(session.delivery_dims(), (640, 360));

        let err = session
            .add_sink(
                Box::new(FixedSizeSink((642, 360))),
                SinkOptions::inline_lossy(),
            )
            .expect_err("raw viewport width 642 must be rejected when session delivers 640");
        assert!(
            matches!(err, SessionError::Config(ref msg) if msg.contains("642x360") && msg.contains("640x360")),
            "unexpected error: {err:?}"
        );

        session
            .add_sink(
                Box::new(FixedSizeSink((640, 360))),
                SinkOptions::inline_lossy(),
            )
            .expect("matching delivery_dims must attach cleanly");
    }
}
