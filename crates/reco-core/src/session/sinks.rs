//! Output sink delivery options, unified threaded/inline runner, and fan-out.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::sink::{
    DeliveryFormat, OutputFrame, OutputSink, PacingTracker, PixelFormat, SinkError, SinkInput,
};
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

/// Sub-50 µs return/enqueue glue between `PacingSleepGuard::drop` and `OutputSink::consume`
/// returning (e.g. non-blocking `LiveEgress::try_push_video` + `avcodec_receive_packet(EAGAIN)`).
///
/// Genuine output work (local mux writes, encoder stalls, sub-millisecond stalls >= 50 µs,
/// and *all* blocked waits with zero overlapping pacing sleep) is never suppressed.
const PACING_RETURN_NOISE_FLOOR: Duration = Duration::from_micros(50);

struct SinkQueueState {
    items: VecDeque<SinkJob>,
    capacity: usize,
    sender_closed: bool,
    receiver_closed: bool,
    waiting_producers: usize,
    /// `sink.consume()` completion instant of the job whose completion freed a slot
    /// for a blocked producer.
    last_unblock_consume_end: Option<Instant>,
}

struct SinkQueue {
    state: Mutex<SinkQueueState>,
    not_empty: Condvar,
    not_full: Condvar,
}

enum QueueTrySend {
    Sent,
    Full(SinkJob),
    Disconnected,
}

impl SinkQueue {
    fn new(capacity: usize) -> Arc<Self> {
        let capacity = capacity.max(1);
        Arc::new(Self {
            state: Mutex::new(SinkQueueState {
                items: VecDeque::with_capacity(capacity),
                capacity,
                sender_closed: false,
                receiver_closed: false,
                waiting_producers: 0,
                last_unblock_consume_end: None,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        })
    }

    fn try_send(&self, job: SinkJob) -> QueueTrySend {
        let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if q.receiver_closed {
            return QueueTrySend::Disconnected;
        }
        if q.items.len() >= q.capacity {
            return QueueTrySend::Full(job);
        }
        q.items.push_back(job);
        self.not_empty.notify_one();
        QueueTrySend::Sent
    }

    fn send_blocking(&self, job: SinkJob) -> (bool, Option<Instant>) {
        let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
        q.waiting_producers += 1;
        while !q.receiver_closed && q.items.len() >= q.capacity {
            q = self.not_full.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        q.waiting_producers -= 1;
        let unblock_consume_end = q.last_unblock_consume_end.take();
        if q.receiver_closed {
            return (false, None);
        }
        q.items.push_back(job);
        self.not_empty.notify_one();
        (true, unblock_consume_end)
    }

    fn recv(&self, mut prev_consume_end: Option<Instant>) -> Option<SinkJob> {
        let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(job) = q.items.pop_front() {
                if q.waiting_producers > 0 && q.last_unblock_consume_end.is_none() {
                    q.last_unblock_consume_end = prev_consume_end;
                }
                self.not_full.notify_one();
                return Some(job);
            }
            if q.sender_closed {
                return None;
            }
            // Queue drained completely; prior frame completion cannot be what unblocks a future wait.
            prev_consume_end = None;
            if q.waiting_producers == 0 {
                q.last_unblock_consume_end = None;
            }
            q = self.not_empty.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn close_sender(&self) {
        let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
        q.sender_closed = true;
        self.not_empty.notify_all();
    }

    fn close_receiver(&self) {
        let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
        q.receiver_closed = true;
        q.items.clear();
        self.not_full.notify_all();
    }
}

/// Partition a producer queue wait `[wait_start, wait_end]` into `(real_wait, pacing_wait)`
/// via exact temporal intersection against recorded/active pacing sleep intervals.
fn attribute_blocked_wait(
    wait_start: Instant,
    wait_end: Instant,
    unblock_consume_end: Option<Instant>,
    pacing: Option<&PacingTracker>,
) -> (Duration, Duration) {
    let raw_wait = wait_end.saturating_duration_since(wait_start);
    let effective_end = match unblock_consume_end {
        Some(c_end) if c_end > wait_start => c_end.min(wait_end),
        _ => wait_end,
    };
    let effective_wait = effective_end.saturating_duration_since(wait_start);
    let pacing_wait = pacing
        .map_or(Duration::ZERO, |p| p.overlap(wait_start, effective_end))
        .min(effective_wait);
    if pacing_wait.is_zero() {
        return (raw_wait, Duration::ZERO);
    }
    let work_wait = effective_wait.saturating_sub(pacing_wait);
    if work_wait >= PACING_RETURN_NOISE_FLOOR {
        (work_wait, pacing_wait)
    } else {
        (Duration::ZERO, pacing_wait)
    }
}

struct ThreadedSink {
    queue: Option<Arc<SinkQueue>>,
    handle: Option<JoinHandle<Result<(), SinkError>>>,
    worker: Arc<Mutex<WorkerMetrics>>,
    pacing: Option<PacingTracker>,
    queue_capacity: usize,
    backpressure_stalls: u64,
    backpressure_ns: u64,
    last_stall_frame: Option<u64>,
    delivery_format: Option<DeliveryFormat>,
}

impl Drop for ThreadedSink {
    fn drop(&mut self) {
        // Close sender BEFORE joining so the worker exits queue.recv() instead of deadlocking.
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
        let queue_capacity = queue_depth.max(1);
        let queue = SinkQueue::new(queue_capacity);
        let worker = Arc::new(Mutex::new(WorkerMetrics {
            consume_window: DurationRing::new(),
            window_epoch,
            frames_consumed: 0,
            frames_dropped: 0,
            error: None,
        }));
        let pacing = sink.pacing_tracker();
        let rx_queue = Arc::clone(&queue);
        let m = Arc::clone(&worker);
        let worker_pacing = pacing.clone();
        let handle = thread::Builder::new()
            .name("sink".into())
            .spawn(move || consume_loop(rx_queue, sink, fmt, m, worker_pacing))
            .expect("spawn sink thread");
        Self {
            queue: Some(queue),
            handle: Some(handle),
            worker,
            pacing,
            queue_capacity,
            backpressure_stalls: 0,
            backpressure_ns: 0,
            last_stall_frame: None,
            delivery_format,
        }
    }

    fn join_worker(&mut self) -> Option<Result<(), SinkError>> {
        if let Some(queue) = self.queue.take() {
            queue.close_sender();
        }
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
        let queue = self.queue.as_ref().ok_or_else(|| {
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
        match queue.try_send(job) {
            QueueTrySend::Sent => {
                *submitted += 1;
                Ok(SubmitTiming {
                    work: t0.elapsed(),
                    wait: Duration::ZERO,
                    pacing_wait: Duration::ZERO,
                })
            }
            QueueTrySend::Full(job) => {
                let work = t0.elapsed();
                let wait_start = Instant::now();
                let (sent, unblock_consume_end) = {
                    crate::profile_scope!("sink_backpressure_wait");
                    queue.send_blocking(job)
                };
                let wait_end = Instant::now();
                let (real_wait, pacing_wait) = attribute_blocked_wait(
                    wait_start,
                    wait_end,
                    unblock_consume_end,
                    self.pacing.as_ref(),
                );
                if !real_wait.is_zero() {
                    self.backpressure_ns = self
                        .backpressure_ns
                        .saturating_add(real_wait.as_nanos().min(u64::MAX as u128) as u64);
                    self.backpressure_stalls += 1;
                    self.last_stall_frame = Some(*submitted);
                }
                if sent {
                    *submitted += 1;
                    Ok(SubmitTiming {
                        work,
                        wait: real_wait,
                        pacing_wait,
                    })
                } else {
                    Err(SubmitError::Fatal(self.join_error()))
                }
            }
            QueueTrySend::Disconnected => Err(SubmitError::Fatal(self.join_error())),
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
    Inline {
        sink: Box<dyn OutputSink>,
        pacing: Option<PacingTracker>,
        consumed: u64,
        win: Box<DurationRing<TELEMETRY_WINDOW>>,
    },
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
                let pacing = sink.pacing_tracker();
                DeliveryMode::Inline {
                    sink,
                    pacing,
                    consumed: 0,
                    win: Box::new(DurationRing::new()),
                }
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
            DeliveryMode::Inline { win, .. } => win.clear(),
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
            DeliveryMode::Inline {
                sink,
                pacing,
                consumed,
                win,
            } => {
                self.frames_submitted += 1;
                let seq_before = pacing.as_ref().map_or(0, PacingTracker::sequence);
                let t0 = Instant::now();
                let res = sink.consume(frame.as_output_frame());
                let t1 = Instant::now();
                let elapsed = t1.saturating_duration_since(t0);
                let pacing_wait = pacing
                    .as_ref()
                    .filter(|p| {
                        let seq_after = p.sequence();
                        seq_after != seq_before || !seq_after.is_multiple_of(2)
                    })
                    .map_or(Duration::ZERO, |p| p.overlap(t0, t1))
                    .min(elapsed);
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
            DeliveryMode::Inline { sink, .. } => sink.finish(),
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
            DeliveryMode::Inline {
                sink,
                consumed,
                win,
                ..
            } => {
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
    queue: Arc<SinkQueue>,
    mut sink: Box<dyn OutputSink>,
    format: PixelFormat,
    worker: Arc<Mutex<WorkerMetrics>>,
    pacing: Option<PacingTracker>,
) -> Result<(), SinkError> {
    struct ReceiverCloseGuard<'a>(&'a SinkQueue);
    impl Drop for ReceiverCloseGuard<'_> {
        fn drop(&mut self) {
            self.0.close_receiver();
        }
    }
    let _close_guard = ReceiverCloseGuard(&queue);
    let mut err = None;
    let mut prev_consume_end = None;
    while let Some(job) = queue.recv(prev_consume_end) {
        crate::profile_scope!("sink_consume");
        let seq_before = pacing.as_ref().map_or(0, PacingTracker::sequence);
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
        let t1 = Instant::now();
        prev_consume_end = Some(t1);
        let raw_elapsed = t1.saturating_duration_since(t0);
        let pacing_wait = pacing
            .as_ref()
            .filter(|p| {
                let seq_after = p.sequence();
                seq_after != seq_before || !seq_after.is_multiple_of(2)
            })
            .map_or(Duration::ZERO, |p| p.overlap(t0, t1))
            .min(raw_elapsed);
        let elapsed = raw_elapsed.saturating_sub(pacing_wait);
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

    #[test]
    fn blocked_wait_attribution_uses_exact_temporal_overlap_and_preserves_sub_ms_stalls() {
        let tracker = PacingTracker::new();
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);
        let us = |n: u64| t0 + Duration::from_micros(n);

        // Worker paced [0ms, 16ms], then blocked [16ms, 24ms] writing local mux.
        tracker.record_interval(t0, ms(16));

        // B2 bug scenario: producer blocks [16ms, 24ms] strictly after pacing ended.
        // Zero temporal overlap => full 8 ms attributed to real backpressure, 0 to pacing.
        let (real, pacing) = attribute_blocked_wait(ms(16), ms(24), Some(ms(24)), Some(&tracker));
        assert_eq!(real, Duration::from_millis(8));
        assert_eq!(pacing, Duration::ZERO);

        // Sub-millisecond stall (500 µs) after pacing ended [16.0ms, 16.5ms]: never swallowed.
        let (real, pacing) =
            attribute_blocked_wait(ms(16), us(16_500), Some(us(16_500)), Some(&tracker));
        assert_eq!(real, Duration::from_micros(500));
        assert_eq!(pacing, Duration::ZERO);

        // Partial overlap [10ms, 16.5ms]: 6 ms overlapped pacing, 500 µs (< 1 ms!) was real work.
        // Genuine sub-millisecond residual work must be preserved, not swallowed.
        let (real, pacing) =
            attribute_blocked_wait(ms(10), us(16_500), Some(us(16_500)), Some(&tracker));
        assert_eq!(real, Duration::from_micros(500));
        assert_eq!(pacing, Duration::from_millis(6));

        // Producer blocks strictly during pacing [2ms, 16.05ms] with consume ending at 16.001ms
        // (1 µs return glue + 49 µs OS futex wakeup): 14 ms pacing, 0 false backpressure.
        let (real, pacing) =
            attribute_blocked_wait(ms(2), us(16_050), Some(us(16_001)), Some(&tracker));
        assert_eq!(real, Duration::ZERO);
        assert_eq!(pacing, Duration::from_millis(14));

        // Producer blocks strictly inside an active sleep [20ms, ∞): 0 false backpressure.
        tracker.set_active_sleep(Some(ms(20)));
        let (real, pacing) = attribute_blocked_wait(ms(22), ms(30), None, Some(&tracker));
        assert_eq!(real, Duration::ZERO);
        assert_eq!(pacing, Duration::from_millis(8));
    }
}
