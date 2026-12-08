//! Dedicated delivery thread for lossless output sinks.
//!
//! Wraps any [`OutputSink`] and runs it on a dedicated thread,
//! decoupling the render loop from sink latency. The caller submits
//! packed NV12 or P010 frames via a bounded channel; the thread consumes frames in the
//! background. Encoding remains independent of the rendering backend.
//!
//! ## Buffer pool
//!
//! The thread keeps a pool of pre-allocated frame buffers for channel
//! sends. After
//! the sink consumes a frame, each buffer is returned to the pool for
//! reuse.

use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::sink::{DeliveryFormat, OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
use crate::telemetry::{
    DurationRing, SinkDeliveryKind, SinkHealth, SinkPolicyKind, SinkTelemetry, TELEMETRY_WINDOW,
};

/// A frame payload sent to the sink thread.
struct SinkJob {
    /// Packed pixel data (borrowed from the buffer pool).
    data: Vec<u8>,
    width: u32,
    height: u32,
    /// Presentation timestamp in microseconds.
    pts_us: Option<i64>,
}

/// Disjoint pipeline-thread cost of submitting one frame to a sink.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SubmitTiming {
    /// Active copy + enqueue (or inline consume) work, excluding queue wait.
    pub work: Duration,
    /// Time spent blocked waiting for space in a full bounded queue.
    pub wait: Duration,
}

/// Worker-owned counters shared with the session thread for tear-free snapshots.
struct WorkerMetrics {
    consume_window: DurationRing<TELEMETRY_WINDOW>,
    frames_consumed: u64,
    frames_dropped: u64,
    worker_error: Option<String>,
}

impl WorkerMetrics {
    fn new() -> Self {
        Self {
            consume_window: DurationRing::new(),
            frames_consumed: 0,
            frames_dropped: 0,
            worker_error: None,
        }
    }
}

/// A sink running on a dedicated thread.
///
/// Created via [`new`](Self::new), which moves the sink to a
/// background thread. Call [`submit`](Self::submit) to queue frames,
/// then [`finish`](Self::finish) to flush and join.
pub struct SinkThread {
    /// Channel to send frames to the sink thread.
    /// Wrapped in Option so `finish()` can take ownership to drop it.
    tx: Option<SyncSender<SinkJob>>,
    /// Channel to receive recycled buffers back from the sink thread.
    pool_rx: Option<Receiver<Vec<u8>>>,
    /// The sink thread handle.
    handle: Option<JoinHandle<Result<(), SinkError>>>,
    /// Preserve failure after joining so later shutdown cannot report success.
    error: Option<SinkError>,
    /// Worker counters (shared with the worker thread).
    worker: Arc<Mutex<WorkerMetrics>>,
    /// Configured bounded channel capacity.
    queue_capacity: usize,
    /// Submit-side frame and backpressure counters (session thread only).
    frames_submitted: u64,
    backpressure_stalls: u64,
    backpressure_ns: u64,
    last_stall_frame: Option<u64>,
    finished: bool,
    delivery_format: Option<DeliveryFormat>,
}

impl SinkThread {
    /// Create a sink thread.
    ///
    /// Moves `sink` to a background thread and pre-allocates
    /// `queue_depth + 1` buffers in the sink's declared delivery format for zero-allocation submits.
    /// The `queue_depth` parameter controls how many frames can be
    /// in-flight between the render thread and the sink thread
    /// (typically 2).
    /// Dimensions determine the initial buffer allocation, not later frame geometry.
    pub fn new(sink: Box<dyn OutputSink>, width: u32, height: u32, queue_depth: usize) -> Self {
        let SinkInput::CpuBytes(pixel_format) = sink.wants();
        let delivery_format = match pixel_format {
            PixelFormat::Nv12 => Some(DeliveryFormat::Nv12),
            PixelFormat::P010 => Some(DeliveryFormat::P010),
            PixelFormat::Rgba8 => None,
        };
        let frame_size = delivery_format
            .and_then(|format| format.frame_bytes(width, height))
            .unwrap_or(0);
        let (tx, rx) = mpsc::sync_channel::<SinkJob>(queue_depth);
        let (pool_tx, pool_rx) = mpsc::sync_channel::<Vec<u8>>(queue_depth + 1);

        // Pre-allocate buffer pool. queue_depth go into the pool channel,
        // +1 stays in reserve (the caller might hold one while sending).
        for _ in 0..queue_depth + 1 {
            let _ = pool_tx.try_send(vec![0u8; frame_size]);
        }

        let worker = Arc::new(Mutex::new(WorkerMetrics::new()));
        let worker_metrics = Arc::clone(&worker);
        let handle = thread::Builder::new()
            .name("sink".into())
            .spawn(move || Self::consume_loop(rx, pool_tx, sink, pixel_format, worker_metrics))
            .expect("spawn sink thread");

        Self {
            tx: Some(tx),
            pool_rx: Some(pool_rx),
            handle: Some(handle),
            error: None,
            worker,
            queue_capacity: queue_depth,
            frames_submitted: 0,
            backpressure_stalls: 0,
            backpressure_ns: 0,
            last_stall_frame: None,
            finished: false,
            delivery_format,
        }
    }

    /// Submit a frame in the sink's declared delivery format.
    ///
    /// Copies the frame into a pooled buffer and sends it to the
    /// sink thread. Blocks if the channel is full (backpressure),
    /// returning active copy/enqueue work separately from queue wait.
    pub(crate) fn submit(&mut self, frame: OutputFrame<'_>) -> Result<SubmitTiming, SinkError> {
        profile_scope!("sink_thread_submit");
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        let tx = self.tx.as_ref().ok_or_else(|| SinkError::Consume {
            frame_index: None,
            reason: "sink already finished".into(),
        })?;
        if !self.delivery_format.is_some_and(|format| {
            frame.format == format.pixel_format()
                && format.frame_bytes(frame.width, frame.height) == Some(frame.data.len())
        }) {
            return Err(SinkError::Consume {
                frame_index: None,
                reason: "threaded delivery requires tightly packed, even-sized frames in the sink's declared NV12 or P010 format".into(),
            });
        }
        let work_t0 = Instant::now();
        let pool_rx = self.pool_rx.as_ref();

        // Try to get a recycled buffer from the pool, or allocate if empty.
        let mut buf = pool_rx
            .and_then(|rx| rx.try_recv().ok())
            .unwrap_or_default();

        buf.resize(frame.data.len(), 0);
        buf.copy_from_slice(frame.data);

        // Try non-blocking first; only a full channel means the sink is
        // applying backpressure. Measure that stall separately from copy work.
        match tx.try_send(SinkJob {
            data: buf,
            width: frame.width,
            height: frame.height,
            pts_us: frame.pts_us,
        }) {
            Ok(()) => {
                self.frames_submitted += 1;
                Ok(SubmitTiming {
                    work: work_t0.elapsed(),
                    wait: Duration::ZERO,
                })
            }
            Err(TrySendError::Full(job)) => {
                let work = work_t0.elapsed();
                let wait_t0 = Instant::now();
                let sent = {
                    profile_scope!("sink_backpressure_wait");
                    tx.send(job).is_ok()
                };
                let wait = wait_t0.elapsed();
                self.backpressure_ns = self
                    .backpressure_ns
                    .saturating_add(wait.as_nanos().min(u64::MAX as u128) as u64);
                self.backpressure_stalls += 1;
                self.last_stall_frame = Some(self.frames_submitted);
                if sent {
                    self.frames_submitted += 1;
                    Ok(SubmitTiming { work, wait })
                } else {
                    Err(self.worker_error())
                }
            }
            Err(TrySendError::Disconnected(_)) => Err(self.worker_error()),
        }
    }

    /// The worker exited while frames were still being submitted: join
    /// it and surface the sink's real error (e.g. the codec rejecting a
    /// frame) instead of a generic "thread died". Without the join, the
    /// underlying error only lives in the JoinHandle and is discarded
    /// on Drop when the caller aborts before `finish()`.
    fn worker_error(&mut self) -> SinkError {
        let generic = || SinkError::Consume {
            frame_index: None,
            reason: "sink thread died".into(),
        };
        let error = match self.handle.take() {
            Some(handle) => match handle.join() {
                Ok(Err(e)) => e,
                Ok(Ok(())) => generic(),
                Err(_) => SinkError::Finish {
                    reason: "sink thread panicked".into(),
                },
            },
            None => generic(),
        };
        self.error = Some(error.clone());
        error
    }

    /// Snapshot of this threaded sink's telemetry and health.
    pub(crate) fn telemetry(&self, name: &str, policy: SinkPolicyKind) -> SinkTelemetry {
        let (frames_consumed, sink_dropped, avg_consume_ms, worker_error) = {
            let guard = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard.frames_consumed,
                guard.frames_dropped,
                guard.consume_window.avg_ms(),
                guard.worker_error.clone(),
            )
        };
        let last_error = self
            .error
            .as_ref()
            .map(ToString::to_string)
            .or(worker_error);
        let failed = last_error.is_some();
        // Frames accepted by `submit()` that the worker never consumed before failing.
        let abandoned = if failed {
            self.frames_submitted.saturating_sub(frames_consumed)
        } else {
            0
        };
        let frames_dropped = sink_dropped.saturating_add(abandoned);
        let queue_depth = if self.finished || failed {
            0
        } else {
            self.frames_submitted.saturating_sub(frames_consumed) as usize
        };
        let backpressure_recent = self.last_stall_frame.is_some_and(|stall_frame| {
            self.frames_submitted.saturating_sub(stall_frame) <= TELEMETRY_WINDOW as u64
        });
        let health = if failed {
            if policy == SinkPolicyKind::Detach {
                SinkHealth::Detached
            } else {
                SinkHealth::Failed
            }
        } else if self.finished {
            SinkHealth::Finished
        } else if frames_dropped > 0 {
            SinkHealth::Degraded
        } else {
            SinkHealth::Healthy
        };
        SinkTelemetry {
            name: name.to_string(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: policy,
            health,
            frames_submitted: self.frames_submitted,
            frames_consumed,
            frames_dropped,
            queue_depth,
            queue_capacity: self.queue_capacity,
            avg_consume_ms,
            backpressure_stalls: self.backpressure_stalls,
            backpressure_ms: (self.backpressure_ns as f64 / 1e6) as f32,
            backpressure_recent,
            last_error,
        }
    }

    /// Flush all pending frames and shut down the sink thread.
    ///
    /// Drops the send channel (the sink thread sees disconnect and
    /// calls `sink.finish()`), then joins the thread and propagates
    /// any sink error.
    pub fn finish(&mut self) -> Result<(), SinkError> {
        // Drop sender so the sink thread's recv() returns Err and it finishes.
        self.tx.take();
        // Drop pool_rx so the sink thread's pool_tx sends don't block.
        self.pool_rx.take();

        if let Some(handle) = self.handle.take() {
            self.error = match handle.join() {
                Ok(result) => result.err(),
                Err(_) => Some(SinkError::Finish {
                    reason: "sink thread panicked".into(),
                }),
            };
        }
        self.finished = true;

        let snap = self.telemetry("sink", SinkPolicyKind::Abort);
        if snap.frames_consumed > 0 {
            log::info!(
                "Sink thread: {} frames, avg consume {:.2}ms (overlapped); \
                 backpressure {} stalls totaling {:.1}ms",
                snap.frames_consumed,
                snap.avg_consume_ms,
                snap.backpressure_stalls,
                snap.backpressure_ms
            );
        }
        self.error.clone().map_or(Ok(()), Err)
    }

    /// The sink thread's main loop.
    fn consume_loop(
        rx: Receiver<SinkJob>,
        pool_tx: SyncSender<Vec<u8>>,
        mut sink: Box<dyn OutputSink>,
        format: PixelFormat,
        worker: Arc<Mutex<WorkerMetrics>>,
    ) -> Result<(), SinkError> {
        while let Ok(job) = rx.recv() {
            profile_scope!("sink_consume");
            let t0 = Instant::now();
            if let Err(error) = sink.consume(OutputFrame {
                data: &job.data,
                width: job.width,
                height: job.height,
                format,
                pts_us: job.pts_us,
            }) {
                // Finalize the recoverable prefix, preserving the original failure.
                if let Err(finish_error) = sink.finish() {
                    log::warn!("Sink finalization after consume failure: {finish_error}");
                }
                let dropped = sink.dropped_frames();
                let mut guard = worker.lock().unwrap_or_else(|e| e.into_inner());
                guard.frames_dropped = dropped;
                guard.worker_error = Some(error.to_string());
                return Err(error);
            }
            let elapsed = t0.elapsed();
            let dropped = sink.dropped_frames();
            {
                let mut guard = worker.lock().unwrap_or_else(|e| e.into_inner());
                guard.consume_window.push(elapsed);
                guard.frames_consumed += 1;
                guard.frames_dropped = dropped;
            }

            // Return the buffer to the pool for reuse.
            // If the pool channel is full or disconnected, just drop it.
            let _ = pool_tx.try_send(job.data);
        }

        let result = sink.finish();
        let dropped = sink.dropped_frames();
        let mut guard = worker.lock().unwrap_or_else(|e| e.into_inner());
        guard.frames_dropped = dropped;
        if let Err(ref error) = result {
            guard.worker_error = Some(error.to_string());
        }
        result
    }
}

impl Drop for SinkThread {
    fn drop(&mut self) {
        // Drop the sender (and pool receiver) BEFORE joining. Struct
        // fields are dropped AFTER this body runs, so `self.tx` is still
        // alive here; if we joined first, the sink thread's `rx.recv()`
        // would never see a disconnect and the join would block forever.
        // This matters on early-error paths (e.g. a pre-flight VRAM budget
        // failure) where `finish()` was never called.
        self.tx.take();
        self.pool_rx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sink::SinkInput;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn frame(data: &[u8], pts_us: Option<i64>) -> OutputFrame<'_> {
        OutputFrame {
            data,
            width: 16,
            height: 16,
            format: PixelFormat::Nv12,
            pts_us,
        }
    }

    struct NoopSink;
    impl OutputSink for NoopSink {
        fn name(&self) -> &str {
            "noop"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _f: OutputFrame<'_>) -> Result<(), SinkError> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    #[test]
    fn counts_consumed_frames() {
        let mut t = SinkThread::new(Box::new(NoopSink), 16, 16, 2);
        let data = vec![0u8; 16 * 16 * 3 / 2];
        for i in 0..8 {
            t.submit(frame(&data, Some(i))).unwrap();
        }
        t.finish().unwrap();
        let snap = t.telemetry("noop", SinkPolicyKind::Abort);
        assert_eq!(snap.frames_consumed, 8);
        assert_eq!(snap.frames_submitted, 8);
        assert_eq!(snap.health, SinkHealth::Finished);
        assert!(snap.avg_consume_ms.is_finite() && snap.avg_consume_ms >= 0.0);
    }

    #[test]
    fn malformed_frames_do_not_enter_the_queue_or_poison_delivery() {
        let mut sink = SinkThread::new(Box::new(NoopSink), 16, 16, 1);
        let pixels = [128; 16 * 16 * 3 / 2];
        for case in 0..5 {
            let mut invalid = frame(&pixels, None);
            match case {
                0 => invalid.width = 0,
                1 => invalid.width = 15,
                2 => invalid.height = 15,
                3 => invalid.format = PixelFormat::Rgba8,
                _ => invalid.data = &pixels[..pixels.len() - 1],
            }
            assert!(sink.submit(invalid).is_err());
        }
        sink.submit(frame(&pixels, None)).unwrap();
        sink.finish().unwrap();
        assert_eq!(
            sink.telemetry("noop", SinkPolicyKind::Abort)
                .frames_consumed,
            1
        );
    }

    /// A dying worker must surface the sink's real error to the
    /// submitting thread, not a generic "thread died".
    #[test]
    fn dead_worker_surfaces_the_real_error() {
        struct FailingSink;
        impl OutputSink for FailingSink {
            fn name(&self) -> &str {
                "failing"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn consume(&mut self, _f: OutputFrame<'_>) -> Result<(), SinkError> {
                Err(SinkError::Consume {
                    frame_index: Some(0),
                    reason: "codec rejected the frame".into(),
                })
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Ok(())
            }
        }

        let mut t = SinkThread::new(Box::new(FailingSink), 16, 16, 1);
        let data = vec![0u8; 16 * 16 * 3 / 2];
        // The first submits may succeed (queued before the worker
        // errors); keep going until the disconnect is observed.
        let err = (0..100)
            .find_map(|i| t.submit(frame(&data, Some(i))).err())
            .expect("worker death must surface as a submit error");
        assert!(
            err.to_string().contains("codec rejected the frame"),
            "generic error masked the sink's real failure: {err}"
        );
        let snap = t.telemetry("failing", SinkPolicyKind::Abort);
        assert_eq!(snap.health, SinkHealth::Failed);
        assert!(snap.frames_dropped >= 1);
        assert!(
            snap.last_error
                .as_deref()
                .is_some_and(|e| e.contains("codec rejected the frame"))
        );
        assert_eq!(t.finish().unwrap_err().to_string(), err.to_string());
        assert_eq!(t.finish().unwrap_err().to_string(), err.to_string());
        assert_eq!(
            t.submit(frame(&data, Some(100))).unwrap_err().to_string(),
            err.to_string()
        );
    }

    #[test]
    fn cancelled_sink_releases_a_full_submit_queue_and_retains_its_error() {
        struct BlockedSink {
            entered: mpsc::Sender<()>,
            release: mpsc::Receiver<()>,
            finishes: Arc<AtomicU64>,
        }
        impl OutputSink for BlockedSink {
            fn name(&self) -> &str {
                "blocked"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn consume(&mut self, _: OutputFrame<'_>) -> Result<(), SinkError> {
                self.entered.send(()).unwrap();
                self.release.recv().unwrap();
                Err(SinkError::Cancelled)
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                self.finishes.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let finishes = Arc::new(AtomicU64::new(0));
        let mut sink = SinkThread::new(
            Box::new(BlockedSink {
                entered: entered_tx,
                release: release_rx,
                finishes: finishes.clone(),
            }),
            16,
            16,
            1,
        );
        let pixels = [128; 16 * 16 * 3 / 2];
        sink.submit(frame(&pixels, None)).unwrap();
        entered_rx.recv().unwrap();
        sink.submit(frame(&pixels, None)).unwrap();
        // The worker holds frame one and frame two fills the only queue slot.
        let (done_tx, done_rx) = mpsc::channel();
        let submitter = thread::spawn(move || {
            let result = sink.submit(frame(&pixels, None));
            assert!(done_tx.send((sink, result)).is_ok());
        });
        assert!(matches!(
            done_rx.recv_timeout(std::time::Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        release_tx.send(()).unwrap();
        let (mut sink, result) = done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        assert!(matches!(result, Err(SinkError::Cancelled)));
        assert!(matches!(sink.finish(), Err(SinkError::Cancelled)));
        assert!(matches!(sink.finish(), Err(SinkError::Cancelled)));
        assert!(matches!(
            sink.submit(frame(&pixels, None)),
            Err(SinkError::Cancelled)
        ));
        submitter.join().unwrap();
        assert_eq!(finishes.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn failures_finalize_once_and_remain_visible_on_repeated_finish() {
        struct ProbeSink {
            fail_consume: bool,
            finishes: Arc<AtomicU64>,
        }
        impl OutputSink for ProbeSink {
            fn name(&self) -> &str {
                "probe"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn consume(&mut self, _: OutputFrame<'_>) -> Result<(), SinkError> {
                if self.fail_consume {
                    Err(SinkError::Consume {
                        frame_index: Some(0),
                        reason: "consume failure".into(),
                    })
                } else {
                    Ok(())
                }
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                self.finishes.fetch_add(1, Ordering::Relaxed);
                Err(SinkError::Finish {
                    reason: "finish failure".into(),
                })
            }
        }
        for fail_consume in [false, true] {
            let finishes = Arc::new(AtomicU64::new(0));
            let mut thread = SinkThread::new(
                Box::new(ProbeSink {
                    fail_consume,
                    finishes: finishes.clone(),
                }),
                16,
                16,
                1,
            );
            thread
                .submit(frame(&[0; 16 * 16 * 3 / 2], Some(0)))
                .unwrap();
            let error = thread.finish().unwrap_err().to_string();
            assert!(error.contains(if fail_consume {
                "consume failure"
            } else {
                "finish failure"
            }));
            assert_eq!(thread.finish().unwrap_err().to_string(), error);
            drop(thread);
            assert_eq!(finishes.load(Ordering::Relaxed), 1);
        }
    }
}
