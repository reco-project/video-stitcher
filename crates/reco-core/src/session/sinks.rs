//! Output sink delivery options, unified threaded/inline runner, and fan-out.

use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::sink::{DeliveryFormat, OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
use crate::telemetry::{
    DurationRing, SinkDeliveryKind, SinkHealth, SinkPolicyKind, SinkTelemetry, TELEMETRY_WINDOW,
};

/// How a session delivers frames to an attached [`OutputSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinkDelivery {
    /// Dedicated worker thread behind a bounded queue with pooled buffer reuse.
    Threaded {
        /// Frames allowed in flight between render and worker threads (typically 2).
        queue_depth: usize,
    },
    /// Synchronous zero-copy delivery on the pipeline thread.
    Inline,
}

/// What happens when an attached sink returns an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinkErrorPolicy {
    /// Propagate the error and abort the session.
    Abort,
    /// Log a warning, finalize and detach only this sink, and continue delivering to others.
    Detach,
}

/// Attach-time configuration for an [`OutputSink`].
#[derive(Debug, Clone, Copy)]
pub struct SinkOptions {
    /// How frames reach the sink.
    pub delivery: SinkDelivery,
    /// What a sink error does to the session.
    pub on_error: SinkErrorPolicy,
}

impl SinkOptions {
    /// Lossless sink on its own thread, aborting the session on failure.
    pub fn threaded(queue_depth: usize) -> Self {
        Self {
            delivery: SinkDelivery::Threaded { queue_depth },
            on_error: SinkErrorPolicy::Abort,
        }
    }

    /// Non-blocking sink called inline on the render thread, detached on failure.
    pub fn inline_lossy() -> Self {
        Self {
            delivery: SinkDelivery::Inline,
            on_error: SinkErrorPolicy::Detach,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SubmitTiming {
    pub work: Duration,
    pub wait: Duration,
}

struct SinkJob {
    data: Vec<u8>,
    width: u32,
    height: u32,
    pts_us: Option<i64>,
}

struct WorkerMetrics {
    consume_window: DurationRing<TELEMETRY_WINDOW>,
    frames_consumed: u64,
    frames_dropped: u64,
    error: Option<String>,
}

enum SubmitError {
    Rejected(SinkError),
    Fatal(SinkError),
}

struct ThreadedSink {
    tx: Option<SyncSender<SinkJob>>,
    pool_rx: Option<Receiver<Vec<u8>>>,
    handle: Option<JoinHandle<Result<(), SinkError>>>,
    worker: Arc<Mutex<WorkerMetrics>>,
    queue_capacity: usize,
    backpressure_stalls: u64,
    backpressure_ns: u64,
    last_stall_frame: Option<u64>,
    delivery_format: Option<DeliveryFormat>,
}

impl Drop for ThreadedSink {
    fn drop(&mut self) {
        // Close channels BEFORE joining so the worker exits rx.recv() instead of deadlocking.
        let _ = self.join_worker();
    }
}

impl ThreadedSink {
    fn spawn(sink: Box<dyn OutputSink>, queue_depth: usize, width: u32, height: u32) -> Self {
        let SinkInput::CpuBytes(fmt) = sink.wants();
        let delivery_format = match fmt {
            PixelFormat::Nv12 => Some(DeliveryFormat::Nv12),
            PixelFormat::P010 => Some(DeliveryFormat::P010),
            PixelFormat::Rgba8 => None,
        };
        let frame_size = delivery_format
            .and_then(|f| f.frame_bytes(width, height))
            .unwrap_or(0);
        let (tx, rx) = mpsc::sync_channel::<SinkJob>(queue_depth);
        let (pool_tx, pool_rx) = mpsc::sync_channel::<Vec<u8>>(queue_depth + 1);
        for _ in 0..=queue_depth {
            let _ = pool_tx.try_send(vec![0u8; frame_size]);
        }
        let worker = Arc::new(Mutex::new(WorkerMetrics {
            consume_window: DurationRing::new(),
            frames_consumed: 0,
            frames_dropped: 0,
            error: None,
        }));
        let m = Arc::clone(&worker);
        let handle = thread::Builder::new()
            .name("sink".into())
            .spawn(move || consume_loop(rx, pool_tx, sink, fmt, m))
            .expect("spawn sink thread");
        Self {
            tx: Some(tx),
            pool_rx: Some(pool_rx),
            handle: Some(handle),
            worker,
            queue_capacity: queue_depth,
            backpressure_stalls: 0,
            backpressure_ns: 0,
            last_stall_frame: None,
            delivery_format,
        }
    }

    fn join_worker(&mut self) -> Option<Result<(), SinkError>> {
        self.tx.take();
        self.pool_rx.take();
        self.handle.take().map(|h| {
            h.join().unwrap_or_else(|_| {
                Err(SinkError::Finish {
                    reason: "sink thread panicked".into(),
                })
            })
        })
    }

    fn join_error(&mut self) -> SinkError {
        match self.join_worker() {
            Some(Err(e)) => e,
            _ => SinkError::Consume {
                frame_index: None,
                reason: "sink thread died".into(),
            },
        }
    }

    fn submit(
        &mut self,
        frame: OutputFrame<'_>,
        submitted: &mut u64,
    ) -> Result<SubmitTiming, SubmitError> {
        crate::profile_scope!("sink_thread_submit");
        let tx = self.tx.as_ref().ok_or_else(|| {
            SubmitError::Rejected(SinkError::Consume {
                frame_index: None,
                reason: "sink already finished".into(),
            })
        })?;
        if !self.delivery_format.is_some_and(|f| {
            frame.format == f.pixel_format()
                && f.frame_bytes(frame.width, frame.height) == Some(frame.data.len())
        }) {
            return Err(SubmitError::Rejected(SinkError::Consume {
                frame_index: None,
                reason: "threaded delivery requires tightly packed, even-sized NV12 or P010 frames"
                    .into(),
            }));
        }
        let t0 = Instant::now();
        let mut data = self
            .pool_rx
            .as_ref()
            .and_then(|rx| rx.try_recv().ok())
            .unwrap_or_default();
        data.resize(frame.data.len(), 0);
        data.copy_from_slice(frame.data);
        let job = SinkJob {
            data,
            width: frame.width,
            height: frame.height,
            pts_us: frame.pts_us,
        };
        match tx.try_send(job) {
            Ok(()) => {
                *submitted += 1;
                Ok(SubmitTiming {
                    work: t0.elapsed(),
                    wait: Duration::ZERO,
                })
            }
            Err(TrySendError::Full(job)) => {
                let (work, wt0) = (t0.elapsed(), Instant::now());
                let sent = {
                    crate::profile_scope!("sink_backpressure_wait");
                    tx.send(job).is_ok()
                };
                let wait = wt0.elapsed();
                self.backpressure_ns = self
                    .backpressure_ns
                    .saturating_add(wait.as_nanos().min(u64::MAX as u128) as u64);
                self.backpressure_stalls += 1;
                self.last_stall_frame = Some(*submitted);
                if sent {
                    *submitted += 1;
                    Ok(SubmitTiming { work, wait })
                } else {
                    Err(SubmitError::Fatal(self.join_error()))
                }
            }
            Err(TrySendError::Disconnected(_)) => Err(SubmitError::Fatal(self.join_error())),
        }
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        self.join_worker().unwrap_or(Ok(()))
    }

    fn fill_telemetry(&self, snap: &mut SinkTelemetry, submitted: u64, finished: bool) {
        let g = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        let (consumed, sink_dropped, avg_ms, werr) = (
            g.frames_consumed,
            g.frames_dropped,
            g.consume_window.avg_ms(),
            g.error.clone(),
        );
        drop(g);
        snap.delivery = SinkDeliveryKind::Threaded;
        snap.last_error = snap.last_error.take().or(werr);
        let failed = snap.last_error.is_some();
        snap.frames_consumed = consumed;
        snap.frames_dropped = sink_dropped.saturating_add(if failed {
            submitted.saturating_sub(consumed)
        } else {
            0
        });
        snap.queue_depth = if finished || failed {
            0
        } else {
            submitted.saturating_sub(consumed) as usize
        };
        snap.queue_capacity = self.queue_capacity;
        snap.avg_consume_ms = avg_ms;
        snap.backpressure_stalls = self.backpressure_stalls;
        snap.backpressure_ms = (self.backpressure_ns as f64 / 1e6) as f32;
        snap.backpressure_recent = self
            .last_stall_frame
            .is_some_and(|f| submitted.saturating_sub(f) <= TELEMETRY_WINDOW as u64);
    }
}

enum DeliveryMode {
    Threaded(Box<ThreadedSink>),
    Inline(
        Box<dyn OutputSink>,
        u64,
        Box<DurationRing<TELEMETRY_WINDOW>>,
    ),
}

/// Unified inline or threaded runner for one attached [`OutputSink`].
pub(crate) struct SinkRunner {
    mode: DeliveryMode,
    on_error: SinkErrorPolicy,
    name: String,
    expected_dims: Option<(u32, u32)>,
    frames_submitted: u64,
    finished: bool,
    error: Option<SinkError>,
}

impl SinkRunner {
    pub(crate) fn new(
        sink: Box<dyn OutputSink>,
        options: SinkOptions,
        width: u32,
        height: u32,
    ) -> Self {
        let name = sink.name().to_string();
        let expected_dims = sink.expected_dims();
        let mode = match options.delivery {
            SinkDelivery::Threaded { queue_depth } => {
                log::info!("Sink '{name}': threaded delivery, queue depth {queue_depth}");
                DeliveryMode::Threaded(Box::new(ThreadedSink::spawn(
                    sink,
                    queue_depth,
                    width,
                    height,
                )))
            }
            SinkDelivery::Inline => {
                log::info!("Sink '{name}': inline delivery on the render thread");
                DeliveryMode::Inline(sink, 0, Box::new(DurationRing::new()))
            }
        };
        Self {
            mode,
            on_error: options.on_error,
            name,
            expected_dims,
            frames_submitted: 0,
            finished: false,
            error: None,
        }
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn expected_dims(&self) -> Option<(u32, u32)> {
        self.expected_dims
    }

    pub(crate) fn deliver(&mut self, frame: OutputFrame<'_>) -> Result<SubmitTiming, SinkError> {
        if let Some(err) = &self.error {
            return Err(err.clone());
        }
        match &mut self.mode {
            DeliveryMode::Threaded(t) => match t.submit(frame, &mut self.frames_submitted) {
                Ok(timing) => Ok(timing),
                Err(SubmitError::Rejected(err)) => Err(err),
                Err(SubmitError::Fatal(err)) => {
                    self.error.get_or_insert_with(|| err.clone());
                    Err(err)
                }
            },
            DeliveryMode::Inline(sink, consumed, win) => {
                self.frames_submitted += 1;
                let t0 = Instant::now();
                let res = sink.consume(frame);
                let work = t0.elapsed();
                match res {
                    Ok(()) => {
                        *consumed += 1;
                        win.push(work);
                        Ok(SubmitTiming {
                            work,
                            wait: Duration::ZERO,
                        })
                    }
                    Err(err) => {
                        self.error.get_or_insert_with(|| err.clone());
                        Err(err)
                    }
                }
            }
        }
    }

    pub(crate) fn finish(&mut self) -> Result<(), SinkError> {
        let result = match &mut self.mode {
            DeliveryMode::Threaded(t) => t.finish(),
            DeliveryMode::Inline(sink, ..) => sink.finish(),
        };
        self.finished = true;
        if let Err(err) = &result {
            self.error.get_or_insert_with(|| err.clone());
        }
        result
    }

    pub(crate) fn telemetry(&self) -> SinkTelemetry {
        let policy = match self.on_error {
            SinkErrorPolicy::Abort => SinkPolicyKind::Abort,
            SinkErrorPolicy::Detach => SinkPolicyKind::Detach,
        };
        let mut snap = SinkTelemetry {
            name: self.name.clone(),
            delivery: SinkDeliveryKind::Inline,
            error_policy: policy,
            health: SinkHealth::Healthy,
            frames_submitted: self.frames_submitted,
            frames_consumed: 0,
            frames_dropped: 0,
            queue_depth: 0,
            queue_capacity: 0,
            avg_consume_ms: 0.0,
            backpressure_stalls: 0,
            backpressure_ms: 0.0,
            backpressure_recent: false,
            last_error: self.error.as_ref().map(ToString::to_string),
        };
        match &self.mode {
            DeliveryMode::Threaded(t) => {
                t.fill_telemetry(&mut snap, self.frames_submitted, self.finished)
            }
            DeliveryMode::Inline(sink, consumed, win) => {
                (
                    snap.frames_consumed,
                    snap.frames_dropped,
                    snap.avg_consume_ms,
                ) = (*consumed, sink.dropped_frames(), win.avg_ms());
            }
        }
        snap.health = if snap.last_error.is_some() {
            if policy == SinkPolicyKind::Detach {
                SinkHealth::Detached
            } else {
                SinkHealth::Failed
            }
        } else if self.finished {
            SinkHealth::Finished
        } else if snap.frames_dropped > 0 {
            SinkHealth::Degraded
        } else {
            SinkHealth::Healthy
        };
        snap
    }
}

fn consume_loop(
    rx: Receiver<SinkJob>,
    pool_tx: SyncSender<Vec<u8>>,
    mut sink: Box<dyn OutputSink>,
    format: PixelFormat,
    worker: Arc<Mutex<WorkerMetrics>>,
) -> Result<(), SinkError> {
    let mut err = None;
    while let Ok(job) = rx.recv() {
        crate::profile_scope!("sink_consume");
        let t0 = Instant::now();
        let frame = OutputFrame {
            data: &job.data,
            width: job.width,
            height: job.height,
            format,
            pts_us: job.pts_us,
        };
        if let Err(e) = sink.consume(frame) {
            err = Some(e);
            break;
        }
        let elapsed = t0.elapsed();
        {
            let mut g = worker.lock().unwrap_or_else(|e| e.into_inner());
            g.consume_window.push(elapsed);
            g.frames_consumed += 1;
            g.frames_dropped = sink.dropped_frames();
        }
        let _ = pool_tx.try_send(job.data);
    }
    let finish_res = sink.finish();
    let result = match err {
        Some(e) => {
            if let Err(fe) = finish_res {
                log::warn!("Sink finalization after consume failure: {fe}");
            }
            Err(e)
        }
        None => finish_res,
    };
    let mut g = worker.lock().unwrap_or_else(|e| e.into_inner());
    g.frames_dropped = sink.dropped_frames();
    if let Err(ref e) = result {
        g.error = Some(e.to_string());
    }
    result
}

pub(crate) fn validate_sink(
    delivery: DeliveryFormat,
    delivered: (u32, u32),
    sink: &dyn OutputSink,
) -> Result<(), String> {
    let provided = SinkInput::CpuBytes(delivery.pixel_format());
    if sink.wants() != provided {
        return Err(format!(
            "sink '{}' wants {:?}, but the session delivers {provided:?}",
            sink.name(),
            sink.wants()
        ));
    }
    if let Some(exp) = sink.expected_dims()
        && exp != delivered
    {
        return Err(format!(
            "sink '{}' expects {}x{} frames, but the session delivers {}x{} (query Session::delivery_dims before opening the sink)",
            sink.name(),
            exp.0,
            exp.1,
            delivered.0,
            delivered.1
        ));
    }
    Ok(())
}

pub(crate) fn deliver_frame(
    sinks: &mut Vec<SinkRunner>,
    retired: &mut Vec<SinkTelemetry>,
    frame: OutputFrame<'_>,
) -> Result<SubmitTiming, SinkError> {
    let mut total = SubmitTiming::default();
    let mut i = 0;
    while i < sinks.len() {
        match sinks[i].deliver(frame) {
            Ok(t) => {
                total.work += t.work;
                total.wait += t.wait;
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
                    if let Err(err) = detached.finish() {
                        log::warn!("Detached sink '{}' failed to finish: {err}", detached.name);
                    }
                    let mut snap = detached.telemetry();
                    snap.health = SinkHealth::Detached;
                    snap.last_error.get_or_insert_with(|| e.to_string());
                    retired.push(snap);
                }
            },
        }
    }
    Ok(total)
}

pub(crate) fn finish_all(
    sinks: &mut Vec<SinkRunner>,
    retired: &mut Vec<SinkTelemetry>,
) -> Result<(), SinkError> {
    let mut first_abort: Option<SinkError> = None;
    for sink in sinks.iter_mut() {
        if let Err(e) = sink.finish() {
            if sink.on_error == SinkErrorPolicy::Abort && first_abort.is_none() {
                first_abort = Some(e);
            } else {
                log::warn!("Sink '{}' failed to finish: {e}", sink.name);
            }
        }
        retired.push(sink.telemetry());
    }
    sinks.clear();
    first_abort.map_or(Ok(()), Err)
}
