//! Output sink delivery options, unified threaded/inline runner, and fan-out.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, TrySendError};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::sink::{
    DeliveryFormat, OutputBufferFrame, OutputBufferPool, OutputFrame, OutputSink, PacingTracker,
    PixelFormat, SinkBuffer, SinkError, SinkInput,
};
use crate::telemetry::{
    DurationRing, SinkDeliveryKind, SinkExportReport, SinkHealth, SinkPolicyKind, SinkTelemetry,
    StageAccumulator, TELEMETRY_WINDOW,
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

enum SinkPayload {
    SharedBytes(SharedFrameBuf),
    OwnedBuffer(SinkBuffer),
}

struct SinkJob {
    payload: SinkPayload,
    width: u32,
    height: u32,
    format: PixelFormat,
    pts_us: Option<i64>,
    window_epoch: u64,
}

struct WorkerMetrics {
    consume_window: DurationRing<TELEMETRY_WINDOW>,
    consume_total: StageAccumulator,
    window_epoch: u64,
    frames_consumed: u64,
    frames_dropped: u64,
    error: Option<String>,
}

#[derive(Debug)]
enum SubmitError {
    Rejected(SinkError),
    Fatal(SinkError),
}

enum RendezvousSlot {
    Empty,
    /// Producer placed a job into the zero-buffer slot and is waiting for the worker to take it.
    Pending(SinkJob),
    /// Worker took the job; the waiting producer may complete and clear the slot back to `Empty`.
    Accepted,
}

struct SinkQueueState {
    items: VecDeque<SinkJob>,
    capacity: usize,
    rendezvous: RendezvousSlot,
    receiver_waiting: bool,
    sender_closed: bool,
    receiver_closed: bool,
    waiting_producers: usize,
    /// Wall-clock instant recorded inside [`SinkQueue::recv`] when the worker actually
    /// released a queue slot (or accepted a rendezvous item) after finishing the previous
    /// frame's `consume()`, metrics update, and buffer drop.
    last_slot_released_at: Option<Instant>,
}

struct SinkQueue {
    state: Mutex<SinkQueueState>,
    not_empty: Condvar,
    not_full: Condvar,
}

enum QueueSend {
    SentImmediate,
    SentBlocked {
        work: Duration,
        real_wait: Duration,
        pacing_wait: Duration,
        raw_wait: Duration,
    },
    Disconnected,
    DisconnectedAfterWait {
        real_wait: Duration,
        pacing_wait: Duration,
        raw_wait: Duration,
    },
}

fn finish_blocked<T>(
    wait_start: Instant,
    slot_released_at: Option<Instant>,
    pacing: Option<&PacingTracker>,
    obs: T,
    work: Option<Duration>,
) -> QueueSend {
    let wait_end = Instant::now();
    let raw_wait = wait_end.saturating_duration_since(wait_start);
    let (real_wait, pacing_wait) =
        attribute_blocked_wait(wait_start, wait_end, slot_released_at, pacing);
    drop(obs);
    match work {
        Some(work) => QueueSend::SentBlocked {
            work,
            real_wait,
            pacing_wait,
            raw_wait,
        },
        None => QueueSend::DisconnectedAfterWait {
            real_wait,
            pacing_wait,
            raw_wait,
        },
    }
}

impl SinkQueue {
    fn new(capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(SinkQueueState {
                items: VecDeque::with_capacity(capacity),
                capacity,
                rendezvous: RendezvousSlot::Empty,
                receiver_waiting: false,
                sender_closed: false,
                receiver_closed: false,
                waiting_producers: 0,
                last_slot_released_at: None,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        })
    }

    /// Atomically enqueue `job` or register a blocked wait under the queue lock so a
    /// concurrent worker dequeue cannot create a phantom stall between check and wait.
    fn send(&self, job: SinkJob, pacing: Option<&PacingTracker>, submit_t0: Instant) -> QueueSend {
        let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if q.receiver_closed {
            return QueueSend::Disconnected;
        }
        if q.capacity == 0 {
            if q.receiver_waiting && matches!(q.rendezvous, RendezvousSlot::Empty) {
                q.rendezvous = RendezvousSlot::Pending(job);
                self.not_empty.notify_one();
                while !q.receiver_closed && matches!(q.rendezvous, RendezvousSlot::Pending(_)) {
                    q = self.not_full.wait(q).unwrap_or_else(|e| e.into_inner());
                }
                let accepted = matches!(q.rendezvous, RendezvousSlot::Accepted);
                q.rendezvous = RendezvousSlot::Empty;
                self.not_full.notify_one();
                return if accepted {
                    QueueSend::SentImmediate
                } else {
                    QueueSend::Disconnected
                };
            }
            crate::profile_scope!("sink_backpressure_wait");
            let wait_start = Instant::now();
            let work = wait_start.saturating_duration_since(submit_t0);
            let obs = pacing.map(|p| p.begin_observation(wait_start));
            if q.waiting_producers == 0 {
                q.last_slot_released_at = None;
            }
            q.waiting_producers += 1;
            while !q.receiver_closed && !matches!(q.rendezvous, RendezvousSlot::Empty) {
                q = self.not_full.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            if q.receiver_closed {
                q.waiting_producers -= 1;
                drop(q);
                return finish_blocked(wait_start, None, pacing, obs, None);
            }
            q.rendezvous = RendezvousSlot::Pending(job);
            self.not_empty.notify_one();
            while !q.receiver_closed && matches!(q.rendezvous, RendezvousSlot::Pending(_)) {
                q = self.not_full.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            q.waiting_producers -= 1;
            let slot_released_at = q.last_slot_released_at.take();
            let accepted = matches!(q.rendezvous, RendezvousSlot::Accepted);
            q.rendezvous = RendezvousSlot::Empty;
            self.not_full.notify_one();
            drop(q);
            return finish_blocked(
                wait_start,
                slot_released_at,
                pacing,
                obs,
                accepted.then_some(work),
            );
        }

        if q.items.len() < q.capacity {
            q.items.push_back(job);
            self.not_empty.notify_one();
            return QueueSend::SentImmediate;
        }

        crate::profile_scope!("sink_backpressure_wait");
        let wait_start = Instant::now();
        let work = wait_start.saturating_duration_since(submit_t0);
        let obs = pacing.map(|p| p.begin_observation(wait_start));
        if q.waiting_producers == 0 {
            q.last_slot_released_at = None;
        }
        q.waiting_producers += 1;
        while !q.receiver_closed && q.items.len() >= q.capacity {
            q = self.not_full.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        q.waiting_producers -= 1;
        let slot_released_at = q.last_slot_released_at.take();
        let sent = !q.receiver_closed;
        if sent {
            q.items.push_back(job);
            self.not_empty.notify_one();
        }
        drop(q);
        finish_blocked(
            wait_start,
            slot_released_at,
            pacing,
            obs,
            sent.then_some(work),
        )
    }

    fn recv(&self) -> Option<SinkJob> {
        let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if q.capacity == 0 {
            loop {
                if matches!(q.rendezvous, RendezvousSlot::Pending(_)) {
                    let RendezvousSlot::Pending(job) =
                        std::mem::replace(&mut q.rendezvous, RendezvousSlot::Accepted)
                    else {
                        unreachable!()
                    };
                    if q.waiting_producers > 0 && q.last_slot_released_at.is_none() {
                        q.last_slot_released_at = Some(Instant::now());
                    }
                    self.not_full.notify_all();
                    return Some(job);
                }
                if q.sender_closed {
                    return None;
                }
                q.receiver_waiting = true;
                q = self.not_empty.wait(q).unwrap_or_else(|e| e.into_inner());
                q.receiver_waiting = false;
            }
        }
        loop {
            if let Some(job) = q.items.pop_front() {
                if q.waiting_producers > 0 && q.last_slot_released_at.is_none() {
                    q.last_slot_released_at = Some(Instant::now());
                }
                self.not_full.notify_one();
                return Some(job);
            }
            if q.sender_closed {
                return None;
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
        let (drained_items, drained_rendezvous) = {
            let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
            q.receiver_closed = true;
            let items = std::mem::take(&mut q.items);
            let rendezvous = if matches!(q.rendezvous, RendezvousSlot::Pending(_)) {
                std::mem::replace(&mut q.rendezvous, RendezvousSlot::Empty)
            } else {
                RendezvousSlot::Empty
            };
            self.not_full.notify_all();
            (items, rendezvous)
        };
        // Drop abandoned jobs outside the lock so sink-defined buffer destructors
        // cannot deadlock or suppress wakeup notifications if one panics.
        drop((drained_items, drained_rendezvous));
    }

    #[cfg(test)]
    fn has_waiting_producer(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .waiting_producers
            > 0
    }
}

/// Partition a producer queue wait `[wait_start, wait_end]` into `(real_wait, pacing_wait)`
/// via exact temporal intersection against recorded/active pacing sleep intervals.
fn attribute_blocked_wait(
    wait_start: Instant,
    wait_end: Instant,
    slot_released_at: Option<Instant>,
    pacing: Option<&PacingTracker>,
) -> (Duration, Duration) {
    let raw_wait = wait_end.saturating_duration_since(wait_start);
    let effective_end = match slot_released_at {
        Some(rel) if rel > wait_start => rel.min(wait_end),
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
    (work_wait, pacing_wait)
}

enum SinkSender {
    Unpaced(mpsc::SyncSender<SinkJob>),
    Paced {
        queue: Arc<SinkQueue>,
        pacing: Option<PacingTracker>,
    },
}

enum SinkReceiver {
    Unpaced(mpsc::Receiver<SinkJob>),
    Paced(Arc<SinkQueue>),
}

impl SinkReceiver {
    fn recv(&self) -> Option<SinkJob> {
        match self {
            Self::Unpaced(rx) => rx.recv().ok(),
            Self::Paced(queue) => queue.recv(),
        }
    }
}

struct LeaseState {
    closed: bool,
    active: usize,
}

/// Coordinates producer-held [`SinkBuffer`] leases with threaded worker shutdown so
/// `sink.finish()` never runs while a producer still owns a writable hardware slot.
struct ProducerLeaseGate {
    state: Mutex<LeaseState>,
    drained: Condvar,
}

impl ProducerLeaseGate {
    fn new() -> Self {
        Self {
            state: Mutex::new(LeaseState {
                closed: false,
                active: 0,
            }),
            drained: Condvar::new(),
        }
    }

    fn try_begin(self: &Arc<Self>) -> Option<ProducerLease> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return None;
        }
        g.active += 1;
        Some(ProducerLease(Arc::clone(self)))
    }

    fn is_closed(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed
    }

    fn close(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
    }

    fn wait_drained(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while g.active > 0 {
            g = self.drained.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

pub(crate) struct ProducerLease(Arc<ProducerLeaseGate>);

impl Drop for ProducerLease {
    fn drop(&mut self) {
        let mut g = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        g.active -= 1;
        if g.active == 0 {
            self.0.drained.notify_all();
        }
    }
}

/// Acquired sink-owned buffer paired with its threaded producer lease.
///
/// Field declaration order is load-bearing: `buffer` drops strictly BEFORE `lease`
/// so hardware slots are returned to the sink's pool before the worker can enter `finish()`.
pub(crate) struct AcquiredBuffer {
    pub(crate) buffer: SinkBuffer,
    pub(crate) lease: Option<ProducerLease>,
}

struct ThreadedSink {
    sender: Option<SinkSender>,
    handle: Option<JoinHandle<Result<(), SinkError>>>,
    worker: Arc<Mutex<WorkerMetrics>>,
    lease_gate: Arc<ProducerLeaseGate>,
    /// Count of jobs dequeued by the worker (incremented before `consume()` starts)
    /// so `submitted - frames_dequeued` reflects frames actually queued waiting.
    frames_dequeued: Arc<AtomicU64>,
    queue_capacity: usize,
    max_queue_depth: usize,
    backpressure_stalls: u64,
    backpressure_ns: u128,
    pacing_wait_ns: u128,
    raw_blocked_stalls: u64,
    raw_blocked_ns: u128,
    last_stall_frame: Option<u64>,
    wants: SinkInput,
    prefers_yuv420p: bool,
}

impl Drop for ThreadedSink {
    fn drop(&mut self) {
        // Close sender BEFORE joining so the worker exits recv() instead of deadlocking.
        let _ = self.join_worker();
    }
}

impl ThreadedSink {
    fn spawn(
        sink: Box<dyn OutputSink>,
        wants: SinkInput,
        prefers_yuv420p: bool,
        pool: Option<Arc<dyn OutputBufferPool>>,
        queue_depth: usize,
        window_epoch: u64,
    ) -> Self {
        let worker = Arc::new(Mutex::new(WorkerMetrics {
            consume_window: DurationRing::new(),
            consume_total: StageAccumulator::new(),
            window_epoch,
            frames_consumed: 0,
            frames_dropped: 0,
            error: None,
        }));
        let lease_gate = Arc::new(ProducerLeaseGate::new());
        let frames_dequeued = Arc::new(AtomicU64::new(0));
        let pacing = sink.pacing_tracker();
        let (sender, receiver) = if pacing.is_some() || pool.is_some() {
            // Use `SinkQueue` for paced sinks (temporal wait attribution) AND pool-backed
            // sinks (panic-safe `VecDeque` draining on shutdown, unlike `mpsc::Receiver::drop`).
            let queue = SinkQueue::new(queue_depth);
            (
                SinkSender::Paced {
                    queue: Arc::clone(&queue),
                    pacing: pacing.clone(),
                },
                SinkReceiver::Paced(queue),
            )
        } else {
            let (tx, rx) = mpsc::sync_channel::<SinkJob>(queue_depth);
            (SinkSender::Unpaced(tx), SinkReceiver::Unpaced(rx))
        };
        let m = Arc::clone(&worker);
        let gate = Arc::clone(&lease_gate);
        let dequeued = Arc::clone(&frames_dequeued);
        let handle = thread::Builder::new()
            .name("sink".into())
            .spawn(move || consume_loop(receiver, sink, pool, m, gate, dequeued, pacing))
            .expect("spawn sink thread");
        Self {
            sender: Some(sender),
            handle: Some(handle),
            worker,
            lease_gate,
            frames_dequeued,
            queue_capacity: queue_depth,
            max_queue_depth: 0,
            backpressure_stalls: 0,
            backpressure_ns: 0,
            pacing_wait_ns: 0,
            raw_blocked_stalls: 0,
            raw_blocked_ns: 0,
            last_stall_frame: None,
            wants,
            prefers_yuv420p,
        }
    }

    fn delivery_format(&self) -> Option<DeliveryFormat> {
        match self.wants {
            SinkInput::CpuBytes(PixelFormat::Nv12 | PixelFormat::Yuv420p) => {
                Some(DeliveryFormat::Nv12)
            }
            SinkInput::CpuBytes(PixelFormat::P010) => Some(DeliveryFormat::P010),
            SinkInput::CpuBytes(PixelFormat::Rgba8) => None,
            #[cfg(target_os = "linux")]
            SinkInput::DmaBuf(fmt) => Some(fmt),
        }
    }

    fn accepts_format(&self, format: PixelFormat) -> bool {
        let Some(df) = self.delivery_format() else {
            return false;
        };
        format == df.pixel_format()
            || (matches!(self.wants, SinkInput::CpuBytes(_))
                && self.prefers_yuv420p
                && df == DeliveryFormat::Nv12
                && format == PixelFormat::Yuv420p)
    }

    fn join_worker(&mut self) -> Option<Result<(), SinkError>> {
        match self.sender.take() {
            Some(SinkSender::Unpaced(tx)) => drop(tx),
            Some(SinkSender::Paced { queue, .. }) => queue.close_sender(),
            None => {}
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

    fn record_blocked(
        &mut self,
        real_wait: Duration,
        pacing_wait: Duration,
        raw_wait: Duration,
        submitted: u64,
    ) {
        if !raw_wait.is_zero() {
            self.raw_blocked_stalls += 1;
            self.raw_blocked_ns = self.raw_blocked_ns.saturating_add(raw_wait.as_nanos());
        }
        if !pacing_wait.is_zero() {
            self.pacing_wait_ns = self.pacing_wait_ns.saturating_add(pacing_wait.as_nanos());
        }
        if !real_wait.is_zero() {
            self.backpressure_ns = self.backpressure_ns.saturating_add(real_wait.as_nanos());
            self.backpressure_stalls += 1;
            self.last_stall_frame = Some(submitted);
        }
    }

    fn current_queued_depth(&self, submitted: u64) -> usize {
        let dequeued = self.frames_dequeued.load(Ordering::Acquire);
        (submitted.saturating_sub(dequeued) as usize).min(self.queue_capacity)
    }

    #[cfg(test)]
    fn submit_owned(
        &mut self,
        frame: &OwnedOutputFrame,
        submitted: &mut u64,
        window_epoch: u64,
    ) -> Result<SubmitTiming, SubmitError> {
        self.submit_payload(
            SinkPayload::SharedBytes(frame.data.clone()),
            frame.width,
            frame.height,
            frame.format,
            frame.pts_us,
            submitted,
            window_epoch,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_payload(
        &mut self,
        payload: SinkPayload,
        width: u32,
        height: u32,
        format: PixelFormat,
        pts_us: Option<i64>,
        submitted: &mut u64,
        window_epoch: u64,
        lease: Option<ProducerLease>,
    ) -> Result<SubmitTiming, SubmitError> {
        crate::profile_scope!("sink_thread_submit");
        if self.sender.is_none() {
            drop(payload);
            drop(lease);
            return Err(SubmitError::Rejected(SinkError::Consume {
                frame_index: None,
                reason: "sink already finished".into(),
            }));
        }
        let expected_len = self
            .delivery_format()
            .and_then(|f| f.frame_bytes(width, height));
        let payload_ok = match &payload {
            SinkPayload::SharedBytes(buf) => expected_len == Some(buf.as_slice().len()),
            SinkPayload::OwnedBuffer(_) => expected_len.is_some(),
        };
        if !self.accepts_format(format) || !payload_ok {
            drop(payload);
            drop(lease);
            return Err(SubmitError::Rejected(SinkError::Consume {
                frame_index: None,
                reason: "threaded delivery requires valid even-sized NV12, YUV420P, or P010 frames"
                    .into(),
            }));
        }
        let job = SinkJob {
            payload,
            width,
            height,
            format,
            pts_us,
            window_epoch,
        };
        let t0 = Instant::now();
        let (sent_work, real_wait, pacing_wait, raw_wait) =
            match self.sender.as_ref().expect("checked above") {
                SinkSender::Unpaced(tx) => match tx.try_send(job) {
                    Ok(()) => (
                        Some(t0.elapsed()),
                        Duration::ZERO,
                        Duration::ZERO,
                        Duration::ZERO,
                    ),
                    Err(TrySendError::Full(job)) => {
                        let (work, wt0) = (t0.elapsed(), Instant::now());
                        let sent = {
                            crate::profile_scope!("sink_backpressure_wait");
                            tx.send(job).is_ok()
                        };
                        let wait = wt0.elapsed();
                        (sent.then_some(work), wait, Duration::ZERO, wait)
                    }
                    Err(TrySendError::Disconnected(_)) => {
                        (None, Duration::ZERO, Duration::ZERO, Duration::ZERO)
                    }
                },
                SinkSender::Paced { queue, pacing } => match queue.send(job, pacing.as_ref(), t0) {
                    QueueSend::SentImmediate => (
                        Some(t0.elapsed()),
                        Duration::ZERO,
                        Duration::ZERO,
                        Duration::ZERO,
                    ),
                    QueueSend::SentBlocked {
                        work,
                        real_wait,
                        pacing_wait,
                        raw_wait,
                    } => (Some(work), real_wait, pacing_wait, raw_wait),
                    QueueSend::Disconnected => {
                        (None, Duration::ZERO, Duration::ZERO, Duration::ZERO)
                    }
                    QueueSend::DisconnectedAfterWait {
                        real_wait,
                        pacing_wait,
                        raw_wait,
                    } => (None, real_wait, pacing_wait, raw_wait),
                },
            };
        // `job` has either been accepted into the queue OR dropped inside the `Err(...)` arm above.
        // Release the producer lease BEFORE `join_error()` joins the worker thread so a worker
        // waiting in `lease_gate.wait_drained()` cannot deadlock with `handle.join()`.
        drop(lease);
        self.record_blocked(real_wait, pacing_wait, raw_wait, *submitted);
        if let Some(work) = sent_work {
            *submitted += 1;
            let depth = self.current_queued_depth(*submitted);
            self.max_queue_depth = self.max_queue_depth.max(depth);
            Ok(SubmitTiming {
                work,
                wait: real_wait,
                pacing_wait,
            })
        } else {
            Err(SubmitError::Fatal(self.join_error()))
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
            self.current_queued_depth(submitted)
        };
        snap.queue_capacity = self.queue_capacity;
        snap.avg_consume_ms = avg_ms;
        snap.backpressure_stalls = self.backpressure_stalls;
        snap.backpressure_ms = (self.backpressure_ns as f64 / 1e6) as f32;
        snap.backpressure_recent = self
            .last_stall_frame
            .is_some_and(|f| submitted.saturating_sub(f) <= TELEMETRY_WINDOW as u64);
    }

    fn export_report(
        &self,
        name: String,
        policy: SinkPolicyKind,
        submitted: u64,
        finished: bool,
        runner_error: bool,
    ) -> SinkExportReport {
        let g = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        let (consumed, sink_dropped, consume, worker_failed) = (
            g.frames_consumed,
            g.frames_dropped,
            g.consume_total.to_stats(),
            g.error.is_some(),
        );
        drop(g);
        let failed = runner_error || worker_failed;
        let frames_dropped = sink_dropped.saturating_add(if failed {
            submitted.saturating_sub(consumed)
        } else {
            0
        });
        SinkExportReport {
            name,
            delivery: SinkDeliveryKind::Threaded,
            error_policy: policy,
            health: classify_sink_health(failed, policy, finished, frames_dropped),
            frames_submitted: submitted,
            frames_consumed: consumed,
            frames_dropped,
            queue_capacity: self.queue_capacity,
            max_queue_depth: self.max_queue_depth,
            consume,
            backpressure_stalls: self.backpressure_stalls,
            backpressure_ms: self.backpressure_ns as f64 / 1e6,
            pacing_wait_ms: self.pacing_wait_ns as f64 / 1e6,
            raw_blocked_stalls: self.raw_blocked_stalls,
            raw_blocked_ms: self.raw_blocked_ns as f64 / 1e6,
        }
    }
}

fn classify_sink_health(
    failed: bool,
    policy: SinkPolicyKind,
    finished: bool,
    dropped: u64,
) -> SinkHealth {
    if failed {
        if policy == SinkPolicyKind::Detach {
            SinkHealth::Detached
        } else {
            SinkHealth::Failed
        }
    } else if finished {
        SinkHealth::Finished
    } else if dropped > 0 {
        SinkHealth::Degraded
    } else {
        SinkHealth::Healthy
    }
}

enum DeliveryMode {
    Threaded(Box<ThreadedSink>),
    Inline {
        sink: Box<dyn OutputSink>,
        pacing: Option<PacingTracker>,
        consumed: u64,
        win: Box<DurationRing<TELEMETRY_WINDOW>>,
        consume_total: StageAccumulator,
        pacing_wait_ns: u128,
    },
}

/// Unified inline or threaded runner for one attached [`OutputSink`].
pub(crate) struct SinkRunner {
    mode: DeliveryMode,
    on_error: SinkErrorPolicy,
    name: String,
    wants: SinkInput,
    expected_dims: Option<(u32, u32)>,
    prefers_yuv420p: bool,
    buffer_pool: Option<Arc<dyn OutputBufferPool>>,
    window_epoch: u64,
    frames_submitted: u64,
    acquire_failures: u64,
    finished: bool,
    error: Option<SinkError>,
}

/// Single attachment-time snapshot of [`OutputSink`] metadata validated before creating a [`SinkRunner`].
pub(crate) struct SinkDescriptor {
    pub(crate) name: String,
    pub(crate) wants: SinkInput,
    pub(crate) expected_dims: Option<(u32, u32)>,
    pub(crate) prefers_yuv420p: bool,
    pub(crate) buffer_pool: Option<Arc<dyn OutputBufferPool>>,
}

impl SinkDescriptor {
    fn capture(sink: &dyn OutputSink) -> Self {
        Self {
            name: sink.name().to_string(),
            wants: sink.wants(),
            expected_dims: sink.expected_dims(),
            prefers_yuv420p: sink.prefers_yuv420p(),
            buffer_pool: sink.buffer_pool(),
        }
    }
}

impl SinkRunner {
    pub(crate) fn from_validated(
        sink: Box<dyn OutputSink>,
        desc: SinkDescriptor,
        options: SinkOptions,
        window_epoch: u64,
    ) -> Self {
        let SinkDescriptor {
            name,
            wants,
            expected_dims,
            prefers_yuv420p,
            buffer_pool,
        } = desc;
        let mode = match options.delivery {
            SinkDelivery::Threaded { queue_depth } => {
                log::info!("Sink '{name}': threaded delivery, queue depth {queue_depth}");
                DeliveryMode::Threaded(Box::new(ThreadedSink::spawn(
                    sink,
                    wants,
                    prefers_yuv420p,
                    buffer_pool.clone(),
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
                    consume_total: StageAccumulator::new(),
                    pacing_wait_ns: 0,
                }
            }
        };
        Self {
            mode,
            on_error: options.on_error,
            name,
            wants,
            expected_dims,
            prefers_yuv420p,
            buffer_pool,
            window_epoch,
            frames_submitted: 0,
            acquire_failures: 0,
            finished: false,
            error: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn new(sink: Box<dyn OutputSink>, options: SinkOptions, window_epoch: u64) -> Self {
        let desc = SinkDescriptor::capture(sink.as_ref());
        Self::from_validated(sink, desc, options, window_epoch)
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn expected_dims(&self) -> Option<(u32, u32)> {
        self.expected_dims
    }

    pub(crate) fn prefers_yuv420p(&self) -> bool {
        self.prefers_yuv420p
    }

    pub(crate) fn has_buffer_pool(&self) -> bool {
        self.buffer_pool.is_some()
    }

    pub(crate) fn is_dmabuf(&self) -> bool {
        match self.wants {
            SinkInput::CpuBytes(_) => false,
            #[cfg(target_os = "linux")]
            SinkInput::DmaBuf(_) => true,
        }
    }

    pub(crate) fn acquire_buffer(
        &mut self,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<(Option<AcquiredBuffer>, SubmitTiming), SinkError> {
        if let Some(err) = &self.error {
            return Err(err.clone());
        }
        let lease = if let DeliveryMode::Threaded(t) = &mut self.mode {
            if t.sender.is_none() {
                return Err(SinkError::Consume {
                    frame_index: None,
                    reason: "sink already finished".into(),
                });
            }
            match t.lease_gate.try_begin() {
                Some(lease) => Some(lease),
                None => {
                    let err = t.join_error();
                    self.error.get_or_insert_with(|| err.clone());
                    return Err(err);
                }
            }
        } else {
            None
        };
        let Some(pool) = self.buffer_pool.as_ref() else {
            return Ok((None, SubmitTiming::default()));
        };
        // Only apply inline pacing overlap on the calling thread; on threaded sinks the
        // worker may pace concurrently while the render thread does non-blocking allocation.
        let (res, work, pacing_wait) = match &mut self.mode {
            DeliveryMode::Inline {
                pacing,
                pacing_wait_ns,
                ..
            } => {
                let (res, work, pw) =
                    run_timed_with_pacing(|| pool.acquire(width, height, format), pacing.as_ref());
                *pacing_wait_ns = pacing_wait_ns.saturating_add(pw.as_nanos());
                (res, work, pw)
            }
            DeliveryMode::Threaded(_) => {
                let t0 = Instant::now();
                let res = pool.acquire(width, height, format);
                (res, t0.elapsed(), Duration::ZERO)
            }
        };
        // Re-check after `pool.acquire()` on EVERY outcome (`Ok(Some)`, `Ok(None)`, `Err`)
        // so a worker failure that closed the pool during acquisition is never masked by a
        // secondary `Ok(None)` or cancellation error. Drop `res` then `lease` before joining.
        if let DeliveryMode::Threaded(t) = &mut self.mode
            && t.lease_gate.is_closed()
        {
            drop(res);
            drop(lease);
            let err = t.join_error();
            self.error.get_or_insert_with(|| err.clone());
            return Err(err);
        }
        match res {
            Ok(Some(buffer)) => Ok((
                Some(AcquiredBuffer { buffer, lease }),
                SubmitTiming {
                    work,
                    wait: Duration::ZERO,
                    pacing_wait,
                },
            )),
            Ok(None) => Ok((
                None,
                SubmitTiming {
                    work,
                    wait: Duration::ZERO,
                    pacing_wait,
                },
            )),
            Err(err) => {
                drop(lease);
                self.acquire_failures += 1;
                self.error.get_or_insert_with(|| err.clone());
                Err(err)
            }
        }
    }

    pub(crate) fn record_invalid_buffer(&mut self, reason: String) -> SinkError {
        let err = SinkError::Consume {
            frame_index: None,
            reason,
        };
        self.acquire_failures += 1;
        self.error.get_or_insert_with(|| err.clone());
        err
    }

    pub(crate) fn deliver_buffer(
        &mut self,
        frame: OutputBufferFrame,
        lease: Option<ProducerLease>,
    ) -> Result<SubmitTiming, SinkError> {
        self.deliver_payload(
            SinkPayload::OwnedBuffer(frame.buffer),
            frame.width,
            frame.height,
            frame.format,
            frame.pts_us,
            lease,
        )
    }

    pub(crate) fn deliver_owned(
        &mut self,
        frame: &OwnedOutputFrame,
    ) -> Result<SubmitTiming, SinkError> {
        self.deliver_payload(
            SinkPayload::SharedBytes(frame.data.clone()),
            frame.width,
            frame.height,
            frame.format,
            frame.pts_us,
            None,
        )
    }

    fn deliver_payload(
        &mut self,
        payload: SinkPayload,
        width: u32,
        height: u32,
        format: PixelFormat,
        pts_us: Option<i64>,
        lease: Option<ProducerLease>,
    ) -> Result<SubmitTiming, SinkError> {
        if let Some(err) = &self.error {
            drop(payload);
            drop(lease);
            return Err(err.clone());
        }
        match &mut self.mode {
            DeliveryMode::Threaded(t) => match t.submit_payload(
                payload,
                width,
                height,
                format,
                pts_us,
                &mut self.frames_submitted,
                self.window_epoch,
                lease,
            ) {
                Ok(timing) => Ok(timing),
                Err(SubmitError::Rejected(err)) => Err(err),
                Err(SubmitError::Fatal(err)) => {
                    self.error.get_or_insert_with(|| err.clone());
                    Err(err)
                }
            },
            DeliveryMode::Inline {
                sink,
                pacing,
                consumed,
                win,
                consume_total,
                pacing_wait_ns,
            } => {
                self.frames_submitted += 1;
                let (res, work, pacing_wait) = run_timed_with_pacing(
                    || match payload {
                        SinkPayload::SharedBytes(data) => sink.consume(OutputFrame {
                            data: data.as_slice(),
                            width,
                            height,
                            format,
                            pts_us,
                        }),
                        SinkPayload::OwnedBuffer(buffer) => {
                            sink.consume_buffer(OutputBufferFrame {
                                buffer,
                                width,
                                height,
                                format,
                                pts_us,
                            })
                        }
                    },
                    pacing.as_ref(),
                );
                *pacing_wait_ns = pacing_wait_ns.saturating_add(pacing_wait.as_nanos());
                match res {
                    Ok(()) => {
                        *consumed += 1;
                        win.push(work);
                        consume_total.push(work);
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
                t.fill_telemetry(&mut snap, self.frames_submitted, self.finished);
                snap.frames_dropped = snap.frames_dropped.saturating_add(self.acquire_failures);
            }
            DeliveryMode::Inline {
                sink,
                consumed,
                win,
                ..
            } => {
                let failed_unconsumed = if self.error.is_some() {
                    self.frames_submitted.saturating_sub(*consumed)
                } else {
                    0
                };
                (
                    snap.frames_consumed,
                    snap.frames_dropped,
                    snap.avg_consume_ms,
                ) = (
                    *consumed,
                    sink.dropped_frames()
                        .saturating_add(failed_unconsumed)
                        .saturating_add(self.acquire_failures),
                    win.avg_ms(),
                );
            }
        }
        snap.health = classify_sink_health(
            snap.last_error.is_some(),
            policy,
            self.finished,
            snap.frames_dropped,
        );
        snap
    }

    pub(crate) fn export_report(&self) -> SinkExportReport {
        let policy = match self.on_error {
            SinkErrorPolicy::Abort => SinkPolicyKind::Abort,
            SinkErrorPolicy::Detach => SinkPolicyKind::Detach,
        };
        match &self.mode {
            DeliveryMode::Threaded(t) => {
                let mut report = t.export_report(
                    self.name.clone(),
                    policy,
                    self.frames_submitted,
                    self.finished,
                    self.error.is_some(),
                );
                report.frames_dropped = report.frames_dropped.saturating_add(self.acquire_failures);
                report
            }
            DeliveryMode::Inline {
                sink,
                consumed,
                consume_total,
                pacing_wait_ns,
                ..
            } => {
                let failed = self.error.is_some();
                let frames_dropped = sink
                    .dropped_frames()
                    .saturating_add(if failed {
                        self.frames_submitted.saturating_sub(*consumed)
                    } else {
                        0
                    })
                    .saturating_add(self.acquire_failures);
                SinkExportReport {
                    name: self.name.clone(),
                    delivery: SinkDeliveryKind::Inline,
                    error_policy: policy,
                    health: classify_sink_health(failed, policy, self.finished, frames_dropped),
                    frames_submitted: self.frames_submitted,
                    frames_consumed: *consumed,
                    frames_dropped,
                    queue_capacity: 0,
                    max_queue_depth: 0,
                    consume: consume_total.to_stats(),
                    backpressure_stalls: 0,
                    backpressure_ms: 0.0,
                    pacing_wait_ms: *pacing_wait_ns as f64 / 1e6,
                    raw_blocked_stalls: 0,
                    raw_blocked_ms: 0.0,
                }
            }
        }
    }
}

fn run_timed_with_pacing<T>(
    f: impl FnOnce() -> Result<T, SinkError>,
    pacing: Option<&PacingTracker>,
) -> (Result<T, SinkError>, Duration, Duration) {
    let seq_before = pacing.map_or(0, PacingTracker::sequence);
    let t0 = Instant::now();
    let obs = pacing.map(|p| p.begin_observation(t0));
    let res = f();
    let t1 = Instant::now();
    let raw = t1.saturating_duration_since(t0);
    let pacing_wait = pacing
        .filter(|p| {
            let s = p.sequence();
            s != seq_before || !s.is_multiple_of(2)
        })
        .map_or(Duration::ZERO, |p| p.overlap(t0, t1))
        .min(raw);
    drop(obs);
    (res, raw.saturating_sub(pacing_wait), pacing_wait)
}

fn consume_timed(
    sink: &mut dyn OutputSink,
    frame: OutputFrame<'_>,
    pacing: Option<&PacingTracker>,
) -> (Result<(), SinkError>, Duration, Duration) {
    run_timed_with_pacing(|| sink.consume(frame), pacing)
}

fn consume_loop(
    rx: SinkReceiver,
    mut sink: Box<dyn OutputSink>,
    pool: Option<Arc<dyn OutputBufferPool>>,
    worker: Arc<Mutex<WorkerMetrics>>,
    lease_gate: Arc<ProducerLeaseGate>,
    frames_dequeued: Arc<AtomicU64>,
    pacing: Option<PacingTracker>,
) -> Result<(), SinkError> {
    struct ReceiverCloseGuard<'a> {
        rx: Option<SinkReceiver>,
        pool: Option<Arc<dyn OutputBufferPool>>,
        lease_gate: &'a ProducerLeaseGate,
        drained: bool,
    }
    impl ReceiverCloseGuard<'_> {
        fn close_and_drain(&mut self) {
            if self.drained {
                return;
            }
            // 1. Block any new producer buffer acquisitions.
            self.lease_gate.close();
            // 2. Close the channel and drop all queued jobs (unblocking waiting producers
            //    and returning queued slots to the sink's pool). Leaving `drained == false`
            //    until step 4 finishes ensures `Drop` still runs steps 3–4 if a buffer drops panics.
            if let Some(rx) = self.rx.take() {
                if let SinkReceiver::Paced(ref queue) = rx {
                    queue.close_receiver();
                }
                drop(rx);
            }
            // 3. Signal the sink's pool to wake any producer blocked inside `acquire()`.
            if let Some(pool) = self.pool.take() {
                pool.close();
            }
            // 4. Wait for any in-flight producer acquisition/render lease to drop its buffer
            //    before `sink.finish()` or `Drop for sink` runs.
            self.lease_gate.wait_drained();
            self.drained = true;
        }
    }
    impl Drop for ReceiverCloseGuard<'_> {
        fn drop(&mut self) {
            // Runs BEFORE `sink` drops on panic unwind so hardware resources are never
            // torn down while the producer still owns a writable buffer.
            self.close_and_drain();
        }
    }
    let mut rx_guard = ReceiverCloseGuard {
        rx: Some(rx),
        pool,
        lease_gate: &lease_gate,
        drained: false,
    };
    let mut err = None;
    while let Some(job) = rx_guard.rx.as_ref().expect("live during loop").recv() {
        frames_dequeued.fetch_add(1, Ordering::Release);
        crate::profile_scope!("sink_consume");
        let SinkJob {
            payload,
            width,
            height,
            format,
            pts_us,
            window_epoch,
        } = job;
        let (res, elapsed, _) = match payload {
            SinkPayload::SharedBytes(data) => {
                let frame = OutputFrame {
                    data: data.as_slice(),
                    width,
                    height,
                    format,
                    pts_us,
                };
                let outcome = consume_timed(sink.as_mut(), frame, pacing.as_ref());
                // Drop `data` before the next `rx.recv()` so buffer recycling completes before
                // `SinkQueue::recv()` records slot release for any blocked producer.
                drop(data);
                outcome
            }
            SinkPayload::OwnedBuffer(buffer) => {
                let frame = OutputBufferFrame {
                    buffer,
                    width,
                    height,
                    format,
                    pts_us,
                };
                run_timed_with_pacing(|| sink.consume_buffer(frame), pacing.as_ref())
            }
        };
        if let Err(e) = res {
            err = Some(e);
            break;
        }
        {
            let mut g = worker.lock().unwrap_or_else(|e| e.into_inner());
            if window_epoch == g.window_epoch {
                g.consume_window.push(elapsed);
            }
            g.consume_total.push(elapsed);
            g.frames_consumed += 1;
            g.frames_dropped = sink.dropped_frames();
        }
    }
    // Release any abandoned queued buffers, wake blocked producers, and wait for any
    // in-flight producer buffer lease to drain BEFORE `sink.finish()` runs.
    rx_guard.close_and_drain();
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
    accepts_dmabuf_output: bool,
    sink: &dyn OutputSink,
) -> Result<SinkDescriptor, String> {
    let _ = accepts_dmabuf_output;
    let desc = SinkDescriptor::capture(sink);
    match desc.wants {
        SinkInput::CpuBytes(fmt) => {
            let expected = delivery.pixel_format();
            if fmt != expected {
                return Err(format!(
                    "sink '{}' wants {:?}, but the session delivers {:?}",
                    desc.name,
                    SinkInput::CpuBytes(fmt),
                    SinkInput::CpuBytes(expected)
                ));
            }
        }
        #[cfg(target_os = "linux")]
        SinkInput::DmaBuf(fmt) => {
            if !accepts_dmabuf_output {
                return Err(format!(
                    "sink '{}' wants DMA-BUF output ({fmt:?}), but the active executor does not support direct DMA-BUF delivery",
                    desc.name
                ));
            }
            if fmt != delivery {
                return Err(format!(
                    "sink '{}' wants DMA-BUF format {fmt:?}, but the session delivers {delivery:?}",
                    desc.name
                ));
            }
            if desc.buffer_pool.is_none() {
                return Err(format!(
                    "DMA-BUF sink '{}' must return Some(...) from OutputSink::buffer_pool()",
                    desc.name
                ));
            }
        }
    }
    if let Some(exp) = desc.expected_dims
        && exp != delivered
    {
        return Err(format!(
            "sink '{}' expects {}x{} frames, but the session delivers {}x{} (query Session::delivery_dims before opening the sink)",
            desc.name, exp.0, exp.1, delivered.0, delivered.1
        ));
    }
    Ok(desc)
}

/// Retired sink snapshot paired with its rolling-expiration state and full-session
/// cumulative report so final rolling metrics remain visible immediately after
/// `finish_sinks()` and expire once rendering resumes without losing full-run totals.
pub(crate) struct RetiredSink {
    pub(crate) telemetry: SinkTelemetry,
    pub(crate) export_report: SinkExportReport,
    pub(crate) rolling_expired: bool,
    pub(crate) realtime_over_budget: bool,
}

pub(crate) fn handle_sink_error(
    sinks: &mut Vec<SinkRunner>,
    retired: &mut Vec<RetiredSink>,
    idx: usize,
    err: SinkError,
) -> Result<(), SinkError> {
    match sinks[idx].on_error {
        SinkErrorPolicy::Abort => Err(err),
        SinkErrorPolicy::Detach => {
            log::warn!(
                "Sink '{}' failed ({err}); detaching, {} sink(s) continue",
                sinks[idx].name,
                sinks.len() - 1
            );
            let mut detached = sinks.remove(idx);
            if let Err(fin_err) = detached.finish() {
                log::warn!(
                    "Detached sink '{}' failed to finish: {fin_err}",
                    detached.name
                );
            }
            let mut snap = detached.telemetry();
            snap.health = SinkHealth::Detached;
            snap.last_error.get_or_insert_with(|| err.to_string());
            let mut report = detached.export_report();
            report.health = SinkHealth::Detached;
            retired.push(RetiredSink {
                telemetry: snap,
                export_report: report,
                rolling_expired: false,
                realtime_over_budget: false,
            });
            Ok(())
        }
    }
}

pub(crate) fn deliver_owned_frame(
    sinks: &mut Vec<SinkRunner>,
    retired: &mut Vec<RetiredSink>,
    frame: &OwnedOutputFrame,
) -> Result<SubmitTiming, SinkError> {
    let mut total = SubmitTiming::default();
    let mut i = 0;
    while i < sinks.len() {
        if sinks[i].is_dmabuf() {
            i += 1;
            continue;
        }
        match sinks[i].deliver_owned(frame) {
            Ok(t) => {
                total.work += t.work;
                total.wait += t.wait;
                total.pacing_wait += t.pacing_wait;
                i += 1;
            }
            Err(e) => handle_sink_error(sinks, retired, i, e)?,
        }
    }
    Ok(total)
}

pub(crate) fn finish_all(
    sinks: &mut Vec<SinkRunner>,
    retired: &mut Vec<RetiredSink>,
    realtime_deadline_period_ms: Option<f64>,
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
        let report = sink.export_report();
        let realtime_over_budget = realtime_deadline_period_ms.is_some_and(|period_ms| {
            report.delivery == crate::telemetry::SinkDeliveryKind::Threaded
                && report.consume.samples > 0
                && !matches!(report.health, SinkHealth::Detached | SinkHealth::Failed)
                && report.consume.mean_ms > period_ms
        });
        retired.push(RetiredSink {
            telemetry: sink.telemetry(),
            export_report: report,
            rolling_expired: false,
            realtime_over_budget,
        });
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
        finish_all(&mut sinks, &mut retired, None).unwrap();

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

        // Producer blocks strictly during pacing [2ms, 16.05ms] with slot released exactly at
        // pacing end 16.000ms (50 µs OS futex wakeup): 14 ms pacing, 0 false backpressure.
        let (real, pacing) =
            attribute_blocked_wait(ms(2), us(16_050), Some(ms(16)), Some(&tracker));
        assert_eq!(real, Duration::ZERO);
        assert_eq!(pacing, Duration::from_millis(14));

        // Sub-50 µs residuals (1 µs, 49 µs, 50 µs) after pacing ends are NEVER discarded —
        // both when pacing overlapped earlier and when blocking started after pacing ended.
        for residual_us in [1u64, 49, 50] {
            let rel = us(16_000 + residual_us);
            let wake = us(16_200);
            let (real_ov, pacing_ov) =
                attribute_blocked_wait(ms(10), wake, Some(rel), Some(&tracker));
            assert_eq!(
                real_ov,
                Duration::from_micros(residual_us),
                "overlapping residual {residual_us} µs must be reported exactly"
            );
            assert_eq!(pacing_ov, Duration::from_millis(6));

            let (real_after, pacing_after) =
                attribute_blocked_wait(ms(16), rel, Some(rel), Some(&tracker));
            assert_eq!(
                real_after,
                Duration::from_micros(residual_us),
                "post-pacing residual {residual_us} µs must be reported exactly"
            );
            assert_eq!(pacing_after, Duration::ZERO);
        }

        // Producer blocks strictly inside an active sleep [20ms, ∞): 0 false backpressure.
        tracker.set_active_sleep(Some(ms(20)));
        let (real, pacing) = attribute_blocked_wait(ms(22), ms(30), None, Some(&tracker));
        assert_eq!(real, Duration::ZERO);
        assert_eq!(pacing, Duration::from_millis(8));
    }

    #[test]
    fn post_consume_delay_before_slot_release_is_not_erased_after_pacing() {
        struct GatedPacedSink {
            pacing: PacingTracker,
            entered_tx: Option<mpsc::Sender<()>>,
            release_rx: Option<mpsc::Receiver<()>>,
            exiting_tx: Option<mpsc::Sender<()>>,
        }
        impl OutputSink for GatedPacedSink {
            fn name(&self) -> &str {
                "gated_paced"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn pacing_tracker(&self) -> Option<PacingTracker> {
                Some(self.pacing.clone())
            }
            fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
                if let (Some(entered), Some(release)) =
                    (self.entered_tx.take(), self.release_rx.take())
                {
                    {
                        let _sleep = self.pacing.begin_sleep();
                        let _ = entered.send(());
                        let _ = release.recv();
                    }
                    if let Some(exiting) = self.exiting_tx.take() {
                        let _ = exiting.send(());
                    }
                }
                Ok(())
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Ok(())
            }
        }

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (exiting_tx, exiting_rx) = mpsc::channel();
        let (lock_ready_tx, lock_ready_rx) = mpsc::channel();

        let mut sink = ThreadedSink::spawn(
            Box::new(GatedPacedSink {
                pacing: PacingTracker::new(),
                entered_tx: Some(entered_tx),
                release_rx: Some(release_rx),
                exiting_tx: Some(exiting_tx),
            }),
            SinkInput::CpuBytes(PixelFormat::Nv12),
            false,
            None,
            1,
            0,
        );
        let nv12_len = DeliveryFormat::Nv12.frame_bytes(16, 8).unwrap();
        let frame = OwnedOutputFrame {
            data: SharedFrameBuf::owned(vec![0u8; nv12_len]),
            width: 16,
            height: 8,
            format: PixelFormat::Nv12,
            pts_us: Some(0),
        };
        let mut submitted = 0;

        // Frame 0 enters pacing sleep on worker.
        sink.submit_owned(&frame, &mut submitted, 0).unwrap();
        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("worker should enter frame 0 pacing sleep");

        // Frame 1 fills the depth-1 queue without blocking.
        let t1 = sink.submit_owned(&frame, &mut submitted, 0).unwrap();
        assert_eq!(t1.wait, Duration::ZERO);

        // Hold `worker` metrics lock across `consume()` return so the worker stalls for 20 ms
        // AFTER `sink.consume()` returns and BEFORE `SinkQueue::recv()` releases the slot.
        let worker_lock = Arc::clone(&sink.worker);
        let queue = match sink.sender.as_ref().unwrap() {
            SinkSender::Paced { queue, .. } => Arc::clone(queue),
            SinkSender::Unpaced(_) => panic!("expected paced queue"),
        };
        let delayer = thread::spawn(move || {
            let _guard = worker_lock.lock().unwrap();
            let _ = lock_ready_tx.send(());
            let wait_deadline = Instant::now() + Duration::from_secs(2);
            while !queue.has_waiting_producer() {
                assert!(Instant::now() < wait_deadline);
                thread::sleep(Duration::from_millis(1));
            }
            // Let producer overlap active pacing for 15 ms, then end pacing sleep.
            thread::sleep(Duration::from_millis(15));
            let _ = release_tx.send(());
            exiting_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("worker should finish consume() after pacing ends");
            // Delay post-consume metrics update + buffer drop + recv() slot release by 20 ms.
            thread::sleep(Duration::from_millis(20));
        });
        lock_ready_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("delayer should hold worker metrics lock");

        // Frame 2 blocks during pacing (~15 ms) AND through the 20 ms post-consume stall.
        let t2 = sink.submit_owned(&frame, &mut submitted, 0).unwrap();
        delayer.join().unwrap();
        sink.finish().unwrap();

        assert!(
            t2.pacing_wait >= Duration::from_millis(8),
            "expected overlapping pacing wait, got {:?}",
            t2.pacing_wait
        );
        assert!(
            t2.wait >= Duration::from_millis(12),
            "post-consume delay before slot release must not be erased when pacing overlapped earlier, got {:?}",
            t2.wait
        );
    }

    #[test]
    fn threaded_zero_preserves_rendezvous_semantics_for_unpaced_and_paced_sinks() {
        struct RendezvousSink {
            pacing: Option<PacingTracker>,
            entered_tx: Option<mpsc::Sender<()>>,
            release_rx: Option<mpsc::Receiver<()>>,
            fail_first: bool,
        }
        impl OutputSink for RendezvousSink {
            fn name(&self) -> &str {
                if self.pacing.is_some() {
                    "rv_paced"
                } else {
                    "rv_unpaced"
                }
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn pacing_tracker(&self) -> Option<PacingTracker> {
                self.pacing.clone()
            }
            fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
                if let (Some(entered), Some(release)) =
                    (self.entered_tx.take(), self.release_rx.take())
                {
                    let _sleep = self.pacing.as_ref().map(PacingTracker::begin_sleep);
                    let _ = entered.send(());
                    let _ = release.recv();
                    if self.fail_first {
                        return Err(SinkError::Consume {
                            frame_index: Some(0),
                            reason: "rendezvous failure".into(),
                        });
                    }
                }
                Ok(())
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Ok(())
            }
        }

        let nv12_len = DeliveryFormat::Nv12.frame_bytes(16, 8).unwrap();
        let make_frame = || OwnedOutputFrame {
            data: SharedFrameBuf::owned(vec![0u8; nv12_len]),
            width: 16,
            height: 8,
            format: PixelFormat::Nv12,
            pts_us: Some(0),
        };

        for paced in [false, true] {
            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let (second_done_tx, second_done_rx) = mpsc::channel();

            let mut sink = ThreadedSink::spawn(
                Box::new(RendezvousSink {
                    pacing: paced.then(PacingTracker::new),
                    entered_tx: Some(entered_tx),
                    release_rx: Some(release_rx),
                    fail_first: false,
                }),
                SinkInput::CpuBytes(PixelFormat::Nv12),
                false,
                None,
                0,
                0,
            );
            assert_eq!(sink.queue_capacity, 0);
            assert_eq!(
                matches!(sink.sender, Some(SinkSender::Paced { .. })),
                paced,
                "unpaced sinks must use sync_channel directly; paced sinks use SinkQueue"
            );

            let frame = make_frame();
            let mut submitted = 0;
            // Frame 0 hands off directly to the worker.
            sink.submit_owned(&frame, &mut submitted, 0).unwrap();
            entered_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("worker should take frame 0");

            // Frame 1 MUST block because queue_depth == 0 has zero buffer slots.
            let sender_thread = thread::spawn(move || {
                let res = sink.submit_owned(&frame, &mut submitted, 0);
                let _ = second_done_tx.send(res.is_ok());
                (sink, res, submitted)
            });

            assert!(
                second_done_rx
                    .recv_timeout(Duration::from_millis(40))
                    .is_err(),
                "threaded(0) second send must block while worker holds frame 0 (paced={paced})"
            );

            // Releasing frame 0 allows the worker to enter recv() and accept frame 1.
            release_tx.send(()).unwrap();
            assert_eq!(
                second_done_rx.recv_timeout(Duration::from_secs(2)),
                Ok(true),
                "threaded(0) second send must unblock once worker takes it (paced={paced})"
            );

            let (mut sink, res, submitted) = sender_thread.join().unwrap();
            let timing = res.unwrap();
            assert_eq!(submitted, 2);
            if paced {
                assert!(
                    timing.pacing_wait >= Duration::from_millis(20),
                    "paced threaded(0) rendezvous wait should credit active pacing sleep, got {:?}",
                    timing.pacing_wait
                );
            } else {
                assert!(timing.wait >= Duration::from_millis(20));
                assert_eq!(timing.pacing_wait, Duration::ZERO);
            }
            sink.finish().unwrap();
        }

        // Verify paced threaded(0) cleanly unblocks with Fatal when worker errors on frame 0.
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let mut failing = ThreadedSink::spawn(
            Box::new(RendezvousSink {
                pacing: Some(PacingTracker::new()),
                entered_tx: Some(entered_tx),
                release_rx: Some(release_rx),
                fail_first: true,
            }),
            SinkInput::CpuBytes(PixelFormat::Nv12),
            false,
            None,
            0,
            0,
        );
        let frame = make_frame();
        let mut submitted = 0;
        failing.submit_owned(&frame, &mut submitted, 0).unwrap();
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            let _ = release_tx.send(());
        });
        let err = failing.submit_owned(&frame, &mut submitted, 0);
        releaser.join().unwrap();
        assert!(matches!(err, Err(SubmitError::Fatal(_))));
    }

    #[test]
    fn queue_depth_excludes_active_worker_frame_and_inline_failure_counts_drop() {
        struct MockSink {
            gate: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
            fail: bool,
        }
        impl OutputSink for MockSink {
            fn name(&self) -> &str {
                "mock"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn consume(&mut self, _: OutputFrame<'_>) -> Result<(), SinkError> {
                if let Some((etx, rrx)) = self.gate.take() {
                    let _ = etx.send(());
                    let _ = rrx.recv();
                }
                if self.fail {
                    return Err(SinkError::Consume {
                        frame_index: Some(0),
                        reason: "full".into(),
                    });
                }
                Ok(())
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Ok(())
            }
        }
        let frame = OwnedOutputFrame {
            data: SharedFrameBuf::owned(vec![
                0u8;
                DeliveryFormat::Nv12.frame_bytes(16, 8).unwrap()
            ]),
            width: 16,
            height: 8,
            format: PixelFormat::Nv12,
            pts_us: Some(0),
        };
        for cap in [0usize, 1, 2] {
            let ((etx, erx), (rtx, rrx)) = (mpsc::channel(), mpsc::channel());
            let mock = MockSink {
                gate: Some((etx, rrx)),
                fail: false,
            };
            let mut r = SinkRunner::new(Box::new(mock), SinkOptions::threaded(cap), 0);
            r.deliver_owned(&frame).unwrap();
            erx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(r.telemetry().queue_depth == 0 && r.telemetry().queue_capacity == cap);
            for slot in 1..=cap {
                r.deliver_owned(&frame).unwrap();
                assert_eq!(r.telemetry().queue_depth, slot);
            }
            rtx.send(()).unwrap();
            r.finish().unwrap();
            let (s, rep) = (r.telemetry(), r.export_report());
            let exp = (cap + 1) as u64;
            assert!(s.queue_depth == 0 && s.frames_consumed == exp && rep.consume.samples == exp);
            assert!(rep.max_queue_depth <= cap);
        }
        let inline_opts = SinkOptions {
            delivery: SinkDelivery::Inline,
            on_error: SinkErrorPolicy::Abort,
        };
        let mut inline = SinkRunner::new(
            Box::new(MockSink {
                gate: None,
                fail: true,
            }),
            inline_opts,
            0,
        );
        assert!(inline.deliver_owned(&frame).is_err());
        let (s, rep) = (inline.telemetry(), inline.export_report());
        assert!(s.frames_submitted == 1 && s.frames_consumed == 0 && s.frames_dropped == 1);
        assert!(
            s.health == SinkHealth::Failed
                && rep.frames_dropped == 1
                && rep.health == SinkHealth::Failed
        );
    }
}
