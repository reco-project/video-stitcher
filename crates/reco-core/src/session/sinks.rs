//! Output sink delivery options, unified threaded/inline runner, and fan-out.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::sink::{DeliveryFormat, OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
use crate::telemetry::{
    DurationRing, SinkDeliveryKind, SinkHealth, SinkPolicyKind, SinkTelemetry, TELEMETRY_WINDOW,
};

const DEFAULT_POOL_CAPACITY: usize = 6;

/// Pool of reusable frame byte buffers shared between GPU/CPU readback and threaded sinks.
///
/// Checking out a buffer and wrapping it via [`Self::share`] transfers the readback
/// payload directly into one or more [`OutputSink`] workers without an intermediate
/// host-to-host `memcpy`. When the last holder drops its [`SharedFrameBuf`], the
/// backing `Vec<u8>` is returned to this pool automatically.
pub(crate) struct FrameBufferPool {
    free: Arc<Mutex<Vec<Vec<u8>>>>,
    max_cached: usize,
}

impl FrameBufferPool {
    pub(crate) fn new() -> Self {
        Self {
            free: Arc::new(Mutex::new(Vec::new())),
            max_cached: DEFAULT_POOL_CAPACITY,
        }
    }

    pub(crate) fn ensure_capacity(&mut self, min_cached: usize) {
        self.max_cached = self.max_cached.max(min_cached);
    }

    /// Take a recycled buffer resized to `len`, or allocate one if the pool is empty.
    pub(crate) fn checkout(&self, len: usize) -> Vec<u8> {
        let mut buf = self
            .free
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default();
        buf.resize(len, 0);
        buf
    }

    /// Return a buffer directly to the pool when no sinks need it.
    pub(crate) fn recycle(&self, data: Vec<u8>) {
        let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() < self.max_cached {
            g.push(data);
        }
    }

    /// Wrap a populated frame buffer in a cheaply cloneable handle that recycles
    /// back into this pool once all consumers drop it.
    pub(crate) fn share(&self, data: Vec<u8>) -> SharedFrameBuf {
        SharedFrameBuf {
            inner: Arc::new(PooledVec {
                data: Some(data),
                pool: Arc::downgrade(&self.free),
                max_cached: self.max_cached,
            }),
        }
    }
}

struct PooledVec {
    data: Option<Vec<u8>>,
    pool: Weak<Mutex<Vec<Vec<u8>>>>,
    max_cached: usize,
}

impl Drop for PooledVec {
    fn drop(&mut self) {
        if let Some(data) = self.data.take()
            && let Some(pool) = self.pool.upgrade()
        {
            let mut g = pool.lock().unwrap_or_else(|e| e.into_inner());
            if g.len() < self.max_cached {
                g.push(data);
            }
        }
    }
}

/// Shared immutable frame payload transferred across sink threads without copying.
#[derive(Clone)]
pub(crate) struct SharedFrameBuf {
    inner: Arc<PooledVec>,
}

impl SharedFrameBuf {
    #[cfg(test)]
    pub(crate) fn owned(data: Vec<u8>) -> Self {
        Self {
            inner: Arc::new(PooledVec {
                data: Some(data),
                pool: Weak::new(),
                max_cached: 0,
            }),
        }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        self.inner
            .data
            .as_deref()
            .expect("PooledVec live until Drop")
    }
}

/// Owned, cheaply shareable frame delivered to inline and threaded sinks without copying.
pub(crate) struct OwnedOutputFrame {
    pub data: SharedFrameBuf,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub pts_us: Option<i64>,
}

impl OwnedOutputFrame {
    pub(crate) fn as_output_frame(&self) -> OutputFrame<'_> {
        OutputFrame {
            data: self.data.as_slice(),
            width: self.width,
            height: self.height,
            format: self.format,
            pts_us: self.pts_us,
        }
    }
}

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
    /// Genuine queue backpressure wait on threaded sinks (excluding worker pacing sleep).
    pub wait: Duration,
    /// Intentional media-clock pacing sleep (inline) or worker pacing sleep overlapped by submit.
    pub pacing_wait: Duration,
}

struct SinkJob {
    data: SharedFrameBuf,
    width: u32,
    height: u32,
    pts_us: Option<i64>,
    window_epoch: u64,
}

struct WorkerMetrics {
    consume_window: DurationRing<TELEMETRY_WINDOW>,
    window_epoch: u64,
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
    handle: Option<JoinHandle<Result<(), SinkError>>>,
    worker: Arc<Mutex<WorkerMetrics>>,
    total_pacing_ns: Arc<AtomicU64>,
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
    fn spawn(sink: Box<dyn OutputSink>, queue_depth: usize, window_epoch: u64) -> Self {
        let SinkInput::CpuBytes(fmt) = sink.wants();
        let delivery_format = match fmt {
            PixelFormat::Nv12 => Some(DeliveryFormat::Nv12),
            PixelFormat::P010 => Some(DeliveryFormat::P010),
            PixelFormat::Rgba8 => None,
        };
        let (tx, rx) = mpsc::sync_channel::<SinkJob>(queue_depth);
        let worker = Arc::new(Mutex::new(WorkerMetrics {
            consume_window: DurationRing::new(),
            window_epoch,
            frames_consumed: 0,
            frames_dropped: 0,
            error: None,
        }));
        let total_pacing_ns = Arc::new(AtomicU64::new(0));
        let m = Arc::clone(&worker);
        let p = Arc::clone(&total_pacing_ns);
        let handle = thread::Builder::new()
            .name("sink".into())
            .spawn(move || consume_loop(rx, sink, fmt, m, p))
            .expect("spawn sink thread");
        Self {
            tx: Some(tx),
            handle: Some(handle),
            worker,
            total_pacing_ns,
            queue_capacity: queue_depth,
            backpressure_stalls: 0,
            backpressure_ns: 0,
            last_stall_frame: None,
            delivery_format,
        }
    }

    fn join_worker(&mut self) -> Option<Result<(), SinkError>> {
        self.tx.take();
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

    fn submit_owned(
        &mut self,
        frame: &OwnedOutputFrame,
        submitted: &mut u64,
        window_epoch: u64,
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
                && f.frame_bytes(frame.width, frame.height) == Some(frame.data.as_slice().len())
        }) {
            return Err(SubmitError::Rejected(SinkError::Consume {
                frame_index: None,
                reason: "threaded delivery requires tightly packed, even-sized NV12 or P010 frames"
                    .into(),
            }));
        }
        let t0 = Instant::now();
        let job = SinkJob {
            data: frame.data.clone(),
            width: frame.width,
            height: frame.height,
            pts_us: frame.pts_us,
            window_epoch,
        };
        match tx.try_send(job) {
            Ok(()) => {
                *submitted += 1;
                Ok(SubmitTiming {
                    work: t0.elapsed(),
                    wait: Duration::ZERO,
                    pacing_wait: Duration::ZERO,
                })
            }
            Err(TrySendError::Full(job)) => {
                let work = t0.elapsed();
                let pacing_before = self.total_pacing_ns.load(Ordering::Acquire);
                let wt0 = Instant::now();
                let sent = {
                    crate::profile_scope!("sink_backpressure_wait");
                    tx.send(job).is_ok()
                };
                let wait = wt0.elapsed();
                // Credit only actual deliberate worker pacing sleep that completed while
                // blocked in `tx.send`; any excess wait is genuine encoder/sink backpressure.
                let pacing_after = self.total_pacing_ns.load(Ordering::Acquire);
                let pacing_credit = Duration::from_nanos(pacing_after.wrapping_sub(pacing_before));
                let pacing_wait = wait.min(pacing_credit);
                let real_wait = wait.saturating_sub(pacing_wait);
                // Ignore sub-millisecond wakeup jitter when the wait was covered by worker pacing.
                let is_backpressure = !real_wait.is_zero()
                    && (pacing_wait.is_zero() || real_wait >= Duration::from_millis(1));
                if is_backpressure {
                    self.backpressure_ns = self
                        .backpressure_ns
                        .saturating_add(real_wait.as_nanos().min(u64::MAX as u128) as u64);
                    self.backpressure_stalls += 1;
                    self.last_stall_frame = Some(*submitted);
                }
                let reported_wait = if is_backpressure {
                    real_wait
                } else {
                    Duration::ZERO
                };
                if sent {
                    *submitted += 1;
                    Ok(SubmitTiming {
                        work,
                        wait: reported_wait,
                        pacing_wait: wait.saturating_sub(reported_wait),
                    })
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
    window_epoch: u64,
    frames_submitted: u64,
    finished: bool,
    error: Option<SinkError>,
}

impl SinkRunner {
    pub(crate) fn new(sink: Box<dyn OutputSink>, options: SinkOptions, window_epoch: u64) -> Self {
        let name = sink.name().to_string();
        let expected_dims = sink.expected_dims();
        let mode = match options.delivery {
            SinkDelivery::Threaded { queue_depth } => {
                log::info!("Sink '{name}': threaded delivery, queue depth {queue_depth}");
                DeliveryMode::Threaded(Box::new(ThreadedSink::spawn(
                    sink,
                    queue_depth,
                    window_epoch,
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
            window_epoch,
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

    pub(crate) fn reset_rolling_window(&mut self, epoch: u64) {
        self.window_epoch = epoch;
        match &mut self.mode {
            DeliveryMode::Threaded(t) => {
                let mut g = t.worker.lock().unwrap_or_else(|e| e.into_inner());
                g.window_epoch = epoch;
                g.consume_window.clear();
                drop(g);
                t.last_stall_frame = None;
            }
            DeliveryMode::Inline(_, _, win) => win.clear(),
        }
    }

    #[cfg(test)]
    pub(crate) fn deliver(&mut self, frame: OutputFrame<'_>) -> Result<SubmitTiming, SinkError> {
        let owned = OwnedOutputFrame {
            data: SharedFrameBuf::owned(frame.data.to_vec()),
            width: frame.width,
            height: frame.height,
            format: frame.format,
            pts_us: frame.pts_us,
        };
        self.deliver_owned(&owned)
    }

    pub(crate) fn deliver_owned(
        &mut self,
        frame: &OwnedOutputFrame,
    ) -> Result<SubmitTiming, SinkError> {
        if let Some(err) = &self.error {
            return Err(err.clone());
        }
        match &mut self.mode {
            DeliveryMode::Threaded(t) => {
                match t.submit_owned(frame, &mut self.frames_submitted, self.window_epoch) {
                    Ok(timing) => Ok(timing),
                    Err(SubmitError::Rejected(err)) => Err(err),
                    Err(SubmitError::Fatal(err)) => {
                        self.error.get_or_insert_with(|| err.clone());
                        Err(err)
                    }
                }
            }
            DeliveryMode::Inline(sink, consumed, win) => {
                self.frames_submitted += 1;
                let t0 = Instant::now();
                let res = sink.consume(frame.as_output_frame());
                let elapsed = t0.elapsed();
                let pacing_wait = sink.last_pacing_wait().min(elapsed);
                let work = elapsed.saturating_sub(pacing_wait);
                match res {
                    Ok(()) => {
                        *consumed += 1;
                        win.push(work);
                        Ok(SubmitTiming {
                            work,
                            wait: Duration::ZERO,
                            pacing_wait,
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
    mut sink: Box<dyn OutputSink>,
    format: PixelFormat,
    worker: Arc<Mutex<WorkerMetrics>>,
    total_pacing_ns: Arc<AtomicU64>,
) -> Result<(), SinkError> {
    let mut err = None;
    while let Ok(job) = rx.recv() {
        crate::profile_scope!("sink_consume");
        let t0 = Instant::now();
        let frame = OutputFrame {
            data: job.data.as_slice(),
            width: job.width,
            height: job.height,
            format,
            pts_us: job.pts_us,
        };
        if let Err(e) = sink.consume(frame) {
            err = Some(e);
            break;
        }
        let raw_elapsed = t0.elapsed();
        let pacing = sink.last_pacing_wait().min(raw_elapsed);
        let elapsed = raw_elapsed.saturating_sub(pacing);
        let pacing_ns = pacing.as_nanos().min(u64::MAX as u128) as u64;
        if pacing_ns > 0 {
            total_pacing_ns.fetch_add(pacing_ns, Ordering::Release);
        }
        {
            let mut g = worker.lock().unwrap_or_else(|e| e.into_inner());
            if job.window_epoch == g.window_epoch {
                g.consume_window.push(elapsed);
            }
            g.frames_consumed += 1;
            g.frames_dropped = sink.dropped_frames();
        }
        // Dropping `job` returns the backing `Vec<u8>` to the session's `FrameBufferPool`
        // once every sink holding this `SharedFrameBuf` finishes consuming it.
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

pub(crate) fn deliver_owned_frame(
    sinks: &mut Vec<SinkRunner>,
    retired: &mut Vec<SinkTelemetry>,
    frame: &OwnedOutputFrame,
) -> Result<SubmitTiming, SinkError> {
    let mut total = SubmitTiming::default();
    let mut i = 0;
    while i < sinks.len() {
        match sinks[i].deliver_owned(frame) {
            Ok(t) => {
                total.work += t.work;
                total.wait += t.wait;
                total.pacing_wait += t.pacing_wait;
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

#[cfg(test)]
mod tests {
    use super::*;

    struct PtrCaptureSink {
        name: &'static str,
        seen: Arc<Mutex<Vec<(usize, u8)>>>,
    }

    impl OutputSink for PtrCaptureSink {
        fn name(&self) -> &str {
            self.name
        }

        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }

        fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.seen
                .lock()
                .unwrap()
                .push((frame.data.as_ptr() as usize, frame.data[0]));
            Ok(())
        }

        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    #[test]
    fn shared_frame_buf_zero_copy_handoff_and_pool_recycling() {
        let mut pool = FrameBufferPool::new();
        pool.ensure_capacity(4);
        let len = DeliveryFormat::Nv12.frame_bytes(16, 8).unwrap();

        let seen_t1 = Arc::new(Mutex::new(Vec::new()));
        let seen_t2 = Arc::new(Mutex::new(Vec::new()));
        let seen_in = Arc::new(Mutex::new(Vec::new()));
        let mut sinks = vec![
            SinkRunner::new(
                Box::new(PtrCaptureSink {
                    name: "threaded-1",
                    seen: Arc::clone(&seen_t1),
                }),
                SinkOptions::threaded(2),
                0,
            ),
            SinkRunner::new(
                Box::new(PtrCaptureSink {
                    name: "threaded-2",
                    seen: Arc::clone(&seen_t2),
                }),
                SinkOptions::threaded(2),
                0,
            ),
            SinkRunner::new(
                Box::new(PtrCaptureSink {
                    name: "inline",
                    seen: Arc::clone(&seen_in),
                }),
                SinkOptions::inline_lossy(),
                0,
            ),
        ];
        let mut retired = Vec::new();

        let mut buf = pool.checkout(len);
        buf.fill(42);
        let orig_ptr = buf.as_ptr() as usize;
        let frame = OwnedOutputFrame {
            data: pool.share(buf),
            width: 16,
            height: 8,
            format: PixelFormat::Nv12,
            pts_us: Some(0),
        };
        deliver_owned_frame(&mut sinks, &mut retired, &frame).unwrap();
        drop(frame);
        finish_all(&mut sinks, &mut retired).unwrap();

        for cap in [&seen_t1, &seen_t2, &seen_in] {
            let entries = cap.lock().unwrap();
            assert_eq!(entries.as_slice(), &[(orig_ptr, 42)]);
        }

        // After every sink drops its handle, the exact same backing buffer is back in the pool
        // with its length preserved when checked out at matching frame size (no truncate/re-zero).
        let recycled = pool.checkout(len);
        assert_eq!(recycled.as_ptr() as usize, orig_ptr);
        assert_eq!(recycled.len(), len);
        assert_eq!(recycled[0], 42);
    }
}
