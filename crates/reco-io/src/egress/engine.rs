//! Transport-agnostic asynchronous live egress engine, producer handle, and retry loop.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::control::{EgressControl, EgressError, MonitorWriter, StreamMonitor, StreamStatus};
use super::queue::{PacketKind, PacketMeta, QueueState, QueuedPacket, WriteContext};

const DEFAULT_MAX_QUEUE_PACKETS: usize = 60;
const DEFAULT_MAX_QUEUE_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_MAX_QUEUE_AGE: Duration = Duration::from_secs(5);
const DEFAULT_MAX_RECONNECT_ATTEMPTS: u32 = 3;
const DEFAULT_INITIAL_RECONNECT_BACKOFF: Duration = Duration::from_millis(500);
const DEFAULT_MAX_RECONNECT_BACKOFF: Duration = Duration::from_secs(30);
const DEFAULT_SUSTAINED_LIVE_RESET: Duration = Duration::from_secs(15);
pub(crate) const DEFAULT_NETWORK_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_FINISH_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(500);
const DEFAULT_IDLE_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Pluggable packet consumer executed on an isolated [`LiveEgress`] worker thread.
///
/// The associated [`Self::Packet`] type is completely transport- and application-owned:
/// no FFmpeg types, timebases, or dummy audio hooks are required.
///
/// Implementations should observe `control` ([`EgressControl::is_cancelled`],
/// [`EgressControl::remaining_operation_timeout`], [`EgressControl::wait_timeout`])
/// so cancellation, reconnect backoff, and [`LiveEgress::finish`] stay responsive.
pub trait PacketSink: Send + 'static {
    /// Application-owned packet transferred from producer to sink.
    type Packet: Send + 'static;

    /// Open or reopen the remote transport session.
    fn connect(&mut self, control: &EgressControl) -> Result<(), EgressError>;

    /// Write one packet to the active transport session.
    fn write(
        &mut self,
        packet: Self::Packet,
        ctx: WriteContext,
        control: &EgressControl,
    ) -> Result<(), EgressError>;

    /// Flush buffered transport data without finalizing the stream.
    fn flush(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
        Ok(())
    }

    /// Service full-duplex transport housekeeping (pings, control frames, peer close
    /// detection) periodically while the packet queue is idle.
    fn poll_idle(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
        Ok(())
    }

    /// Finalize the stream cleanly and release transport state.
    fn finish(&mut self, control: &EgressControl) -> Result<(), EgressError>;
}

/// Configuration for [`LiveEgress`] queue sizing, reconnect policy, timeouts, and cancellation.
#[derive(Debug, Clone)]
pub struct EgressOptions {
    /// Maximum packets buffered in the egress queue (clamped to `>= 1`).
    pub max_queue_packets: usize,
    /// Maximum aggregate payload bytes (`PacketMeta::byte_len`) buffered in the queue (clamped to `>= 1`).
    pub max_queue_bytes: usize,
    /// Optional latency/age budget for queued packets.
    ///
    /// A packet expires when either its wall-clock time in the queue exceeds `max_queue_age`
    /// or its media timestamp (`pts_us`) lags the highest observed timestamp by more than
    /// `max_queue_age`. Expired packets are evicted along GOP boundaries.
    pub max_queue_age: Option<Duration>,
    /// When `true`, gate initial delivery (including pre-keyframe audio) until the first
    /// independently decodable video keyframe arrives.
    pub require_initial_keyframe: bool,
    /// Maximum consecutive reconnect attempts after transient transport failures.
    ///
    /// - `Some(0)`: fail fast without reconnecting.
    /// - `Some(n)`: retry up to `n` consecutive times before failing.
    /// - `None`: retry indefinitely until cancelled, fatal error, or EOF.
    pub max_reconnect_attempts: Option<u32>,
    /// Base delay before the first reconnect attempt; doubles on each consecutive attempt.
    pub initial_reconnect_backoff: Duration,
    /// Upper bound on exponential reconnect backoff (including jitter).
    pub max_reconnect_backoff: Duration,
    /// Continuous healthy publishing duration required before resetting the consecutive
    /// reconnect attempt counter back to zero.
    pub sustained_live_reset: Duration,
    /// Per-operation transport I/O timeout exposed through [`EgressControl::network_timeout`].
    pub network_timeout: Duration,
    /// Total deadline armed by [`LiveEgress::finish`] for draining and finalizing the sink.
    pub finish_timeout: Duration,
    /// Maximum time [`LiveEgress::cancel`] and [`Drop`] wait for cooperative worker exit
    /// before detaching a non-responsive worker thread.
    pub shutdown_timeout: Duration,
    /// Interval between [`PacketSink::poll_idle`] calls while the queue is empty (`None` disables).
    pub idle_poll_interval: Option<Duration>,
    /// Optional external caller cancellation flag observed cooperatively by worker and sink.
    pub interrupted: Option<Arc<AtomicBool>>,
}

impl Default for EgressOptions {
    fn default() -> Self {
        Self {
            max_queue_packets: DEFAULT_MAX_QUEUE_PACKETS,
            max_queue_bytes: DEFAULT_MAX_QUEUE_BYTES,
            max_queue_age: Some(DEFAULT_MAX_QUEUE_AGE),
            require_initial_keyframe: true,
            max_reconnect_attempts: Some(DEFAULT_MAX_RECONNECT_ATTEMPTS),
            initial_reconnect_backoff: DEFAULT_INITIAL_RECONNECT_BACKOFF,
            max_reconnect_backoff: DEFAULT_MAX_RECONNECT_BACKOFF,
            sustained_live_reset: DEFAULT_SUSTAINED_LIVE_RESET,
            network_timeout: DEFAULT_NETWORK_TIMEOUT,
            finish_timeout: DEFAULT_FINISH_TIMEOUT,
            shutdown_timeout: DEFAULT_SHUTDOWN_TIMEOUT,
            idle_poll_interval: Some(DEFAULT_IDLE_POLL_INTERVAL),
            interrupted: None,
        }
    }
}

struct SharedQueue<P> {
    state: Mutex<QueueState<P>>,
    cvar: Condvar,
    exit_cvar: Condvar,
    closed: AtomicBool,
    terminal_set: AtomicBool,
    final_status: Mutex<Option<StreamStatus>>,
    monitor: MonitorWriter,
    control: EgressControl,
}

impl<P> SharedQueue<P> {
    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn is_terminal(&self) -> bool {
        self.terminal_set.load(Ordering::Acquire)
    }

    fn try_push(&self, packet: P, meta: PacketMeta) -> bool {
        if self.is_closed() {
            drop(packet);
            return false;
        }
        let now = Instant::now();
        // Serialize queue state mutation and monitor telemetry under `self.state`
        // (lock order: QueueState -> MonitorInner::status), while dropping evicted
        // packets strictly outside the lock.
        let (accepted, evicted) = {
            let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let report = q.try_push(packet, meta, now);
            self.monitor.set_queue_depth(q.len());
            if report.dropped_count > 0 {
                self.monitor.record_drops(report.dropped_count);
            }
            if report.accepted {
                self.cvar.notify_one();
            }
            (report.accepted, report.evicted)
        };
        drop(evicted);
        accepted
    }

    fn record_producer_drop(&self, kind: PacketKind) {
        if self.is_closed() {
            return;
        }
        let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if q.record_producer_drop(kind) {
            self.monitor.record_drops(1);
        }
    }

    fn request_flush(&self) {
        if self.is_closed() {
            return;
        }
        let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !q.closed {
            q.flush_requested = true;
            self.cvar.notify_one();
        }
    }

    /// Mark the queue closed and wake waiters WITHOUT taking or dropping queued packets on
    /// the calling thread (so controller `cancel()`/`Drop`/timeout stays strictly bounded even
    /// if `Drop for P` blocks; the worker drains and drops remaining packets on exit).
    fn mark_closed(&self) {
        {
            let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
            q.closed = true;
            self.closed.store(true, Ordering::Release);
            self.monitor.set_queue_depth(0);
        }
        self.cvar.notify_all();
    }

    fn close_and_drain(&self) -> Vec<P> {
        let drained = {
            let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.closed.store(true, Ordering::Release);
            let drained = q.close_and_take();
            self.monitor.set_queue_depth(0);
            drained
        };
        self.cvar.notify_all();
        drained
    }

    fn finish_with_terminal_status(&self, status: StreamStatus) {
        let mut final_status = self.final_status.lock().unwrap_or_else(|e| e.into_inner());
        if final_status.is_some() {
            return;
        }
        *final_status = Some(status.clone());
        self.terminal_set.store(true, Ordering::Release);
        self.monitor.set_status(status);
    }

    fn terminal_status_or_current(&self) -> StreamStatus {
        self.final_status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| self.monitor.monitor().status())
    }
}

/// Non-blocking, cloneable producer handle for pushing packets into a [`LiveEgress`] worker.
///
/// Decoupled from worker lifecycle so producers (such as an encoder or capture thread)
/// can dynamically attach, swap, or detach live sessions without blocking on or joining
/// the background egress thread.
pub struct EgressSender<P> {
    shared: Arc<SharedQueue<P>>,
}

impl<P> Clone for EgressSender<P> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<P> EgressSender<P> {
    /// Enqueue a packet without blocking.
    ///
    /// Returns `true` if admitted into the queue, or `false` if the session is closed/finishing
    /// or the packet was dropped due to keyframe gating or queue budget limits. Evicted packets
    /// are always dropped outside the queue mutex.
    pub fn try_push(&self, packet: P, meta: PacketMeta) -> bool {
        self.shared.try_push(packet, meta)
    }

    /// Record that a producer dropped a packet before it could be pushed (for example,
    /// due to an allocation or packet-sharing failure).
    ///
    /// For [`PacketKind::Video`], arms keyframe gating and discontinuity signaling so
    /// subsequent dependent delta frames never form a torn GOP.
    pub fn record_producer_drop(&self, kind: PacketKind) {
        self.shared.record_producer_drop(kind);
    }

    /// Signal a non-blocking transport flush to the worker thread.
    pub fn request_flush(&self) {
        self.shared.request_flush();
    }

    /// Lock-free check whether the worker has terminated, been cancelled, or closed its queue.
    pub fn is_closed(&self) -> bool {
        self.shared.is_closed()
    }

    /// Observe egress status and telemetry for this session.
    pub fn monitor(&self) -> StreamMonitor {
        self.shared.monitor.monitor()
    }

    /// Read-only control handle for observing cancellation and finish deadlines.
    pub fn control(&self) -> EgressControl {
        self.shared.control.clone()
    }
}

/// Controller owning an isolated background [`PacketSink`] worker thread, cancellation,
/// bounded shutdown, and [`StreamMonitor`] session binding.
pub struct LiveEgress<P: Send + 'static> {
    shared: Arc<SharedQueue<P>>,
    worker: Option<JoinHandle<()>>,
    finish_timeout: Duration,
    shutdown_timeout: Duration,
}

impl<P: Send + 'static> LiveEgress<P> {
    /// Spawn a background egress worker with a fresh [`StreamMonitor`] that connects
    /// asynchronously and drains packets.
    pub fn spawn<S>(sink: S, options: EgressOptions) -> Result<Self, EgressError>
    where
        S: PacketSink<Packet = P>,
    {
        Self::spawn_with_monitor(sink, options, StreamMonitor::new())
    }

    /// Spawn a background egress worker bound to an existing [`StreamMonitor`].
    ///
    /// Claims a fresh session generation on `monitor` so any retiring worker from a previous
    /// session can no longer overwrite `monitor`'s status or counters.
    pub fn spawn_with_monitor<S>(
        sink: S,
        options: EgressOptions,
        monitor: StreamMonitor,
    ) -> Result<Self, EgressError>
    where
        S: PacketSink<Packet = P>,
    {
        let control = EgressControl::new(options.network_timeout, options.interrupted.clone());
        Self::spawn_inner(sink, options, monitor, control, false)
    }

    /// Connect `sink` synchronously on the calling thread, then spawn the background worker.
    ///
    /// Returns the connect error immediately without spawning a worker if initial connection fails.
    pub fn connect_and_spawn<S>(sink: S, options: EgressOptions) -> Result<Self, EgressError>
    where
        S: PacketSink<Packet = P>,
    {
        Self::connect_and_spawn_with_monitor(sink, options, StreamMonitor::new())
    }

    /// Connect `sink` synchronously on the calling thread, then spawn the background worker
    /// bound to `monitor`.
    pub fn connect_and_spawn_with_monitor<S>(
        mut sink: S,
        options: EgressOptions,
        monitor: StreamMonitor,
    ) -> Result<Self, EgressError>
    where
        S: PacketSink<Packet = P>,
    {
        let control = EgressControl::new(options.network_timeout, options.interrupted.clone());
        sink.connect(&control)?;
        Self::spawn_inner(sink, options, monitor, control, true)
    }

    fn spawn_inner<S>(
        sink: S,
        options: EgressOptions,
        monitor: StreamMonitor,
        control: EgressControl,
        already_connected: bool,
    ) -> Result<Self, EgressError>
    where
        S: PacketSink<Packet = P>,
    {
        // Stay honestly in `Connecting` until initial media delivery succeeds.
        let writer = monitor.begin_session(StreamStatus::Connecting);
        let shared = Arc::new(SharedQueue {
            state: Mutex::new(QueueState::new(
                options.max_queue_packets,
                options.max_queue_bytes,
                options.max_queue_age,
                options.require_initial_keyframe,
            )),
            cvar: Condvar::new(),
            exit_cvar: Condvar::new(),
            closed: AtomicBool::new(false),
            terminal_set: AtomicBool::new(false),
            final_status: Mutex::new(None),
            monitor: writer,
            control,
        });

        let worker_shared = Arc::clone(&shared);
        let worker_cfg = WorkerConfig {
            already_connected,
            max_reconnect_attempts: options.max_reconnect_attempts,
            initial_reconnect_backoff: options.initial_reconnect_backoff,
            max_reconnect_backoff: options.max_reconnect_backoff,
            sustained_live_reset: options.sustained_live_reset,
            idle_poll_interval: options
                .idle_poll_interval
                .map(|d| d.max(Duration::from_millis(1))),
        };

        let worker = thread::Builder::new()
            .name("reco-egress".into())
            .spawn(move || {
                struct WorkerExitGuard<'a, P> {
                    shared: &'a SharedQueue<P>,
                    panicked: bool,
                }
                impl<P> Drop for WorkerExitGuard<'_, P> {
                    fn drop(&mut self) {
                        if self.panicked {
                            self.shared
                                .finish_with_terminal_status(StreamStatus::Failed(
                                    "egress worker panicked".into(),
                                ));
                        }
                        // Drain remaining packets and drop them OUTSIDE the lock BEFORE
                        // signaling `worker_exited`, so a slow packet `Drop` never stalls `join()`.
                        let drained = self.shared.close_and_drain();
                        drop(drained);
                        {
                            let mut q = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                            q.worker_exited = true;
                        }
                        self.shared.exit_cvar.notify_all();
                    }
                }
                // Declared FIRST => dropped LAST on both normal return and panic unwind.
                let mut guard = WorkerExitGuard {
                    shared: &worker_shared,
                    panicked: true,
                };
                // `run_egress_worker` takes `sink` by value so `Drop for S` runs strictly
                // BEFORE `guard` drains remaining packets and signals `worker_exited`.
                run_egress_worker(sink, &worker_shared, worker_cfg);
                guard.panicked = false;
            })
            .map_err(|err| {
                let msg = err.to_string();
                shared.finish_with_terminal_status(StreamStatus::Failed(format!(
                    "failed to spawn egress worker thread: {msg}"
                )));
                EgressError::Spawn(msg)
            })?;

        Ok(Self {
            shared,
            worker: Some(worker),
            finish_timeout: options.finish_timeout,
            shutdown_timeout: options.shutdown_timeout,
        })
    }

    /// Create a lightweight, cloneable producer handle decoupled from worker lifecycle.
    pub fn sender(&self) -> EgressSender<P> {
        EgressSender {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Observe egress state and lock-free telemetry without blocking packet delivery.
    pub fn monitor(&self) -> StreamMonitor {
        self.shared.monitor.monitor()
    }

    /// Read-only cooperative control handle for this session.
    pub fn control(&self) -> EgressControl {
        self.shared.control.clone()
    }

    /// Lock-free check whether the worker has terminated (failed, cancelled, or finished).
    pub fn is_closed(&self) -> bool {
        self.shared.is_closed()
    }

    /// Enqueue a packet without blocking.
    pub fn try_push(&self, packet: P, meta: PacketMeta) -> bool {
        self.shared.try_push(packet, meta)
    }

    /// Request a non-blocking transport flush on the worker thread.
    pub fn request_flush(&self) {
        self.shared.request_flush();
    }

    /// Cancel live egress cooperatively and wait up to `shutdown_timeout` for worker exit.
    ///
    /// If a non-cooperative sink ignores [`EgressControl`] (or blocks in `Drop`) past
    /// `shutdown_timeout`, the worker thread is safely detached instead of hanging indefinitely.
    pub fn cancel(&mut self) -> StreamStatus {
        self.shared.control.cancel();
        self.shared.mark_closed();

        if self.worker.is_none() {
            return self.shared.terminal_status_or_current();
        }

        let deadline = Instant::now() + self.shutdown_timeout;
        if self.wait_for_worker_exit(deadline) {
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            return self.shared.terminal_status_or_current();
        }

        self.shared
            .finish_with_terminal_status(StreamStatus::Cancelled);
        // Detach hung worker thread rather than blocking indefinitely.
        let _ = self.worker.take();
        self.shared.terminal_status_or_current()
    }

    /// Signal EOF, drain queued packets, and finalize the sink within [`EgressOptions::finish_timeout`].
    ///
    /// If a non-cooperative sink hangs past the deadline, the timeout failure status is
    /// committed deterministically before signaling cancellation and detaching the worker.
    pub fn finish(&mut self) -> StreamStatus {
        self.finish_with_timeout(self.finish_timeout)
    }

    /// Signal EOF, drain queued packets, and finalize the sink within an explicit `timeout`.
    pub fn finish_with_timeout(&mut self, timeout: Duration) -> StreamStatus {
        if self.worker.is_none() {
            return self.shared.terminal_status_or_current();
        }

        self.shared.control.arm_finish(timeout);
        {
            let mut q = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            q.eof = true;
        }
        self.shared.cvar.notify_all();

        let deadline = Instant::now() + timeout;
        if self.wait_for_worker_exit(deadline) {
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            return self.shared.terminal_status_or_current();
        }

        // Deadline elapsed while worker is still running: commit deterministic timeout failure
        // FIRST so a racing cancel/finish on the worker cannot overwrite the timeout outcome,
        // then cancel and mark queue closed (leaving packet drops to the worker thread so
        // controller shutdown remains bounded even if `Drop for P` blocks).
        self.shared
            .finish_with_terminal_status(StreamStatus::Failed("egress drain timed out".into()));
        self.shared.control.cancel();
        self.shared.mark_closed();

        let grace = timeout.min(Duration::from_millis(25));
        if self.wait_for_worker_exit(Instant::now() + grace) {
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        } else {
            // Detach hung worker thread rather than blocking indefinitely.
            let _ = self.worker.take();
        }
        self.shared.terminal_status_or_current()
    }

    fn wait_for_worker_exit(&self, deadline: Instant) -> bool {
        let mut q = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if q.worker_exited {
                return true;
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            if remaining.is_zero() {
                return false;
            }
            let (guard, _) = self
                .shared
                .exit_cvar
                .wait_timeout(q, remaining)
                .unwrap_or_else(|e| e.into_inner());
            q = guard;
        }
    }
}

impl<P: Send + 'static> Drop for LiveEgress<P> {
    fn drop(&mut self) {
        if self.worker.is_some() {
            let _ = self.cancel();
        }
    }
}

#[derive(Clone, Copy)]
struct WorkerConfig {
    already_connected: bool,
    max_reconnect_attempts: Option<u32>,
    initial_reconnect_backoff: Duration,
    max_reconnect_backoff: Duration,
    sustained_live_reset: Duration,
    idle_poll_interval: Option<Duration>,
}

struct RetryTracker {
    consecutive_attempts: u32,
    healthy_live_since: Option<Instant>,
    last_write_completed: Option<Instant>,
    healthy_gen: Option<u64>,
    sustained_live_reset: Duration,
    max_attempts: Option<u32>,
    initial_backoff: Duration,
    max_backoff: Duration,
    rng_state: u64,
}

impl RetryTracker {
    fn new(cfg: WorkerConfig) -> Self {
        static SEED_SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEED_SEQ.fetch_add(1, Ordering::Relaxed);
        let time_bits = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0x517c_c1b7_2722_0a95, |d| d.as_nanos() as u64);
        let seed = time_bits ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self {
            consecutive_attempts: 0,
            healthy_live_since: None,
            last_write_completed: None,
            healthy_gen: None,
            sustained_live_reset: cfg.sustained_live_reset,
            max_attempts: cfg.max_reconnect_attempts,
            initial_backoff: cfg.initial_reconnect_backoff,
            max_backoff: cfg.max_reconnect_backoff,
            rng_state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
        }
    }

    /// Record a completed packet write spanning `[write_started, write_completed]`.
    ///
    /// Resets `consecutive_attempts` to zero ONLY after continuous healthy active publishing
    /// spans `sustained_live_reset` without unresolved gaps, idle stretches
    /// `>= sustained_live_reset`, or single writes blocked for `>= sustained_live_reset`.
    fn note_packet_write(
        &mut self,
        write_started: Instant,
        write_completed: Instant,
        has_unresolved_gap: bool,
        current_gen: u64,
    ) {
        if has_unresolved_gap {
            self.healthy_live_since = None;
            self.last_write_completed = None;
            self.healthy_gen = None;
            return;
        }
        let write_duration = write_completed.saturating_duration_since(write_started);
        let idle_gap = self
            .last_write_completed
            .map(|prev| write_started.saturating_duration_since(prev));
        let stretch_broken = self.healthy_gen != Some(current_gen)
            || write_duration >= self.sustained_live_reset
            || idle_gap.is_some_and(|gap| gap >= self.sustained_live_reset);

        self.last_write_completed = Some(write_completed);
        self.healthy_gen = Some(current_gen);

        if stretch_broken {
            self.healthy_live_since = Some(write_completed);
            return;
        }
        if let Some(since) = self.healthy_live_since {
            if self.consecutive_attempts > 0
                && write_completed.saturating_duration_since(since) >= self.sustained_live_reset
            {
                self.consecutive_attempts = 0;
            }
        } else {
            self.healthy_live_since = Some(write_completed);
        }
    }

    /// Clear any in-progress healthy publishing window on transport failure without
    /// crediting idle or blocked time since the last write.
    fn on_transport_error(&mut self) {
        self.healthy_live_since = None;
        self.last_write_completed = None;
        self.healthy_gen = None;
    }

    fn next_attempt(&mut self) -> Option<(u32, Duration)> {
        if self
            .max_attempts
            .is_some_and(|max| self.consecutive_attempts >= max)
        {
            return None;
        }
        self.consecutive_attempts = self.consecutive_attempts.saturating_add(1);
        let delay = compute_reconnect_backoff(
            self.initial_backoff,
            self.max_backoff,
            self.consecutive_attempts,
            &mut self.rng_state,
        );
        Some((self.consecutive_attempts, delay))
    }
}

/// Compute capped exponential backoff for 1-based `attempt` with lightweight zero-dep
/// decorrelation jitter in `[0.75 * base, 1.0 * base]`, strictly capped at `max`.
pub(crate) fn compute_reconnect_backoff(
    initial: Duration,
    max: Duration,
    attempt: u32,
    rng_state: &mut u64,
) -> Duration {
    if initial.is_zero() || max.is_zero() {
        return Duration::ZERO;
    }
    let exp = attempt.saturating_sub(1).min(31);
    let factor = 1u32.checked_shl(exp).unwrap_or(u32::MAX);
    let base = initial.saturating_mul(factor).min(max);

    // xorshift64* step producing permille in [750, 1000].
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let mixed = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
    let permille = 750 + (mixed % 251);
    let nanos = (base.as_nanos() * u128::from(permille)) / 1000;
    Duration::from_nanos(nanos.min(u64::MAX as u128) as u64).min(max)
}

fn connect_with_retries<S: PacketSink>(
    sink: &mut S,
    shared: &SharedQueue<S::Packet>,
    retry: &mut RetryTracker,
    initial_error: Option<EgressError>,
    is_reconnect: bool,
) -> bool {
    let mut pending_err = initial_error;
    let mut reconnecting = is_reconnect;

    loop {
        if let Some(err) = pending_err.take() {
            match err {
                EgressError::Cancelled => {
                    shared.finish_with_terminal_status(StreamStatus::Cancelled);
                    return false;
                }
                other if !other.is_retryable() => {
                    shared.finish_with_terminal_status(StreamStatus::Failed(other.to_string()));
                    return false;
                }
                other => {
                    if shared.control.is_cancelled() {
                        shared.finish_with_terminal_status(StreamStatus::Cancelled);
                        return false;
                    }
                    if shared.control.is_finish_expired() {
                        shared.finish_with_terminal_status(StreamStatus::Failed(
                            "egress drain timed out".into(),
                        ));
                        return false;
                    }
                    retry.on_transport_error();
                    let eof = shared.state.lock().unwrap_or_else(|e| e.into_inner()).eof;
                    if eof {
                        shared.finish_with_terminal_status(StreamStatus::Failed(other.to_string()));
                        return false;
                    }
                    let Some((attempt, backoff)) = retry.next_attempt() else {
                        shared.finish_with_terminal_status(StreamStatus::Failed(other.to_string()));
                        return false;
                    };
                    reconnecting = true;
                    shared.monitor.inc_reconnect_attempts();
                    shared.monitor.set_status(StreamStatus::Reconnecting {
                        attempt,
                        reason: other.to_string(),
                    });
                    if !wait_backoff(shared, backoff) {
                        if shared.control.is_cancelled() {
                            shared.finish_with_terminal_status(StreamStatus::Cancelled);
                        } else if shared.control.is_finish_expired() {
                            shared.finish_with_terminal_status(StreamStatus::Failed(
                                "egress drain timed out".into(),
                            ));
                        } else {
                            shared.finish_with_terminal_status(StreamStatus::Failed(
                                other.to_string(),
                            ));
                        }
                        return false;
                    }
                }
            }
        }

        if shared.control.is_cancelled() {
            shared.finish_with_terminal_status(StreamStatus::Cancelled);
            return false;
        }
        if shared.control.is_finish_expired() {
            shared
                .finish_with_terminal_status(StreamStatus::Failed("egress drain timed out".into()));
            return false;
        }

        match sink.connect(&shared.control) {
            Ok(()) => {
                if shared.control.is_cancelled() {
                    shared.finish_with_terminal_status(StreamStatus::Cancelled);
                    return false;
                }
                if shared.is_terminal() {
                    return false;
                }
                if reconnecting {
                    shared.monitor.inc_successful_reconnects();
                    // Re-align queue after connect completes so any stale backlog accumulated
                    // during backoff/handshake is trimmed to the newest complete GOP before sending.
                    align_queue_after_reconnect(shared);
                }
                // Stay in `Connecting` until post-connect media is accepted/delivered.
                shared.monitor.set_status(StreamStatus::Connecting);
                return true;
            }
            Err(err) => pending_err = Some(err),
        }
    }
}

fn wait_backoff<P>(shared: &SharedQueue<P>, backoff: Duration) -> bool {
    if backoff.is_zero() {
        let q = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        return !(shared.control.is_cancelled()
            || shared.control.is_finish_expired()
            || q.closed
            || q.eof);
    }
    let deadline = Instant::now() + backoff;
    let mut q = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if shared.control.is_cancelled() || shared.control.is_finish_expired() || q.closed || q.eof
        {
            return false;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return true;
        };
        if remaining.is_zero() {
            return true;
        }
        let mut step = remaining;
        if let Some(rem_finish) = shared.control.remaining_finish_time() {
            step = step.min(rem_finish);
        }
        if shared.control.has_external_interrupt() {
            step = step.min(Duration::from_millis(10));
        }
        if step.is_zero() {
            return !shared.control.is_finish_expired();
        }
        let (guard, _) = shared
            .cvar
            .wait_timeout(q, step)
            .unwrap_or_else(|e| e.into_inner());
        q = guard;
    }
}

fn align_queue_after_reconnect<P>(shared: &SharedQueue<P>) {
    let now = Instant::now();
    let evicted = {
        let mut q = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let report = q.align_after_reconnect(now);
        shared.monitor.set_queue_depth(q.len());
        if report.dropped_count > 0 {
            shared.monitor.record_drops(report.dropped_count);
        }
        report.evicted
    };
    drop(evicted);
}

fn recover_after_error<S: PacketSink>(
    sink: &mut S,
    shared: &SharedQueue<S::Packet>,
    retry: &mut RetryTracker,
    err: EgressError,
) -> bool {
    if matches!(err, EgressError::Cancelled) {
        shared.finish_with_terminal_status(StreamStatus::Cancelled);
        return false;
    }
    if !err.is_retryable() {
        shared.finish_with_terminal_status(StreamStatus::Failed(err.to_string()));
        return false;
    }
    align_queue_after_reconnect(shared);
    connect_with_retries(sink, shared, retry, Some(err), true)
}

fn run_egress_worker<S: PacketSink>(
    mut sink: S,
    shared: &SharedQueue<S::Packet>,
    cfg: WorkerConfig,
) {
    let mut retry = RetryTracker::new(cfg);

    if !cfg.already_connected && !connect_with_retries(&mut sink, shared, &mut retry, None, false) {
        let drained = shared.close_and_drain();
        drop(drained);
        return;
    }

    let mut last_activity = Instant::now();

    loop {
        enum Action<P> {
            Packet(QueuedPacket<P>),
            EvictedOnly,
            Flush,
            PollIdle,
            Finish,
            DrainTimeout,
            Cancel,
        }

        let (action, expired_evicted) = {
            let mut q = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut evicted_acc = Vec::new();
            let action = loop {
                if shared.control.is_cancelled() || q.closed {
                    break Action::Cancel;
                }
                if shared.control.is_finish_expired() {
                    break Action::DrainTimeout;
                }
                let now = Instant::now();
                let (maybe_pkt, exp) = q.pop_next(now);
                if exp.dropped_count > 0 {
                    shared.monitor.set_queue_depth(q.len());
                    shared.monitor.record_drops(exp.dropped_count);
                    evicted_acc.extend(exp.evicted);
                } else if maybe_pkt.is_some() {
                    shared.monitor.set_queue_depth(q.len());
                }
                if let Some(pkt) = maybe_pkt {
                    break Action::Packet(pkt);
                }
                // Drop expired packets outside the lock immediately rather than holding them
                // across subsequent condvar waits.
                if !evicted_acc.is_empty() {
                    break Action::EvictedOnly;
                }
                if q.flush_requested {
                    q.flush_requested = false;
                    break Action::Flush;
                }
                if q.eof {
                    break Action::Finish;
                }

                // Compute next wakeup bound: idle poll deadline, finish deadline, or interrupt step.
                let mut wait_step = if let Some(interval) = cfg.idle_poll_interval {
                    let next_poll = last_activity + interval;
                    match next_poll.checked_duration_since(now) {
                        None | Some(Duration::ZERO) => break Action::PollIdle,
                        Some(rem) => rem,
                    }
                } else {
                    Duration::from_millis(50)
                };
                if let Some(rem_finish) = shared.control.remaining_finish_time() {
                    if rem_finish.is_zero() {
                        break Action::DrainTimeout;
                    }
                    wait_step = wait_step.min(rem_finish);
                }
                if shared.control.has_external_interrupt() {
                    wait_step = wait_step.min(Duration::from_millis(10));
                }

                let (guard, _) = shared
                    .cvar
                    .wait_timeout(q, wait_step)
                    .unwrap_or_else(|e| e.into_inner());
                q = guard;
            };
            (action, evicted_acc)
        };

        // Drop any expired packets strictly outside the queue mutex.
        drop(expired_evicted);

        match action {
            Action::EvictedOnly => continue,
            Action::Cancel => {
                shared.finish_with_terminal_status(StreamStatus::Cancelled);
                let drained = shared.close_and_drain();
                drop(drained);
                return;
            }
            Action::DrainTimeout => {
                shared.finish_with_terminal_status(StreamStatus::Failed(
                    "egress drain timed out".into(),
                ));
                let drained = shared.close_and_drain();
                drop(drained);
                return;
            }
            Action::Flush => {
                let res = sink.flush(&shared.control);
                last_activity = Instant::now();
                if let Err(err) = res
                    && !recover_after_error(&mut sink, shared, &mut retry, err)
                {
                    let drained = shared.close_and_drain();
                    drop(drained);
                    return;
                }
            }
            Action::PollIdle => {
                let res = sink.poll_idle(&shared.control);
                last_activity = Instant::now();
                if let Err(err) = res
                    && !recover_after_error(&mut sink, shared, &mut retry, err)
                {
                    let drained = shared.close_and_drain();
                    drop(drained);
                    return;
                }
            }
            Action::Finish => {
                let res = sink.finish(&shared.control);
                // Drop `sink` BEFORE checking deadline and committing `Finished` so a slow
                // or hanging `Drop for S` past `finish_timeout` cannot race ahead with `Finished`.
                drop(sink);
                if shared.control.is_finish_expired() {
                    shared.finish_with_terminal_status(StreamStatus::Failed(
                        "egress drain timed out".into(),
                    ));
                } else {
                    match res {
                        Ok(()) => shared.finish_with_terminal_status(StreamStatus::Finished),
                        Err(EgressError::Cancelled) => {
                            shared.finish_with_terminal_status(StreamStatus::Cancelled);
                        }
                        Err(err) => shared
                            .finish_with_terminal_status(StreamStatus::Failed(err.to_string())),
                    }
                }
                let drained = shared.close_and_drain();
                drop(drained);
                return;
            }
            Action::Packet(item) => {
                let is_video_key = item.meta.is_video_keyframe();
                let is_independently_decodable = item.meta.independently_decodable;
                let pkt_generation = item.generation;
                let write_started = Instant::now();
                let ctx = WriteContext {
                    meta: item.meta,
                    discontinuity: item.discontinuity,
                    queue_age: write_started.saturating_duration_since(item.enqueued_at),
                };
                let result = sink.write(item.packet, ctx, &shared.control);
                let write_completed = Instant::now();
                last_activity = write_completed;
                match result {
                    Ok(()) => {
                        // Atomically inspect recovery generation and update monitor telemetry
                        // under `QueueState` lock (order: QueueState -> MonitorInner::status)
                        // so a concurrent overflow cannot race with `Degraded -> Live`.
                        let (is_live_now, current_gen) = {
                            let q = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                            let has_unresolved_gap =
                                q.awaiting_keyframe || pkt_generation != q.recovery_generation;
                            let is_recovery_point = if q.video_stream {
                                is_video_key
                            } else {
                                is_independently_decodable
                            };
                            let is_clean_recovery = is_recovery_point && !has_unresolved_gap;
                            let is_live_now = shared
                                .monitor
                                .record_packet_delivered(is_clean_recovery, has_unresolved_gap);
                            (is_live_now, q.recovery_generation)
                        };
                        retry.note_packet_write(
                            write_started,
                            write_completed,
                            !is_live_now,
                            current_gen,
                        );
                    }
                    Err(err) => {
                        if !recover_after_error(&mut sink, shared, &mut retry, err) {
                            let drained = shared.close_and_drain();
                            drop(drained);
                            return;
                        }
                    }
                }
            }
        }
    }
}
