//! Transport-agnostic egress error classification, status telemetry, and cooperative control.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Errors returned by a [`PacketSink`](super::PacketSink) implementation or egress startup.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EgressError {
    /// Caller cancelled live egress.
    #[error("egress cancelled")]
    Cancelled,
    /// Invalid stream or protocol configuration (non-retryable).
    #[error("invalid egress configuration: {0}")]
    InvalidConfig(String),
    /// Unrecoverable transport or protocol rejection such as authentication or
    /// publish rejection (non-retryable).
    #[error("fatal egress failure: {0}")]
    Fatal(String),
    /// Transient network, timeout, or transport failure eligible for reconnect.
    #[error("egress transport failed: {0}")]
    Transport(String),
    /// Failed to spawn the background egress worker thread.
    #[error("failed to spawn egress worker thread: {0}")]
    Spawn(String),
}

impl EgressError {
    /// Returns `true` when this error is transient and eligible for automatic reconnect.
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::Transport(_))
    }
}

/// Live egress transport state, observable independently of local recording.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamStatus {
    /// Establishing connection to the remote ingest endpoint or awaiting initial media delivery.
    Connecting,
    /// Connected and publishing packets normally.
    Live,
    /// Connected, but packets were dropped due to backpressure or reconnect resync;
    /// recovering on the next post-gap keyframe.
    Degraded {
        /// Cumulative packets dropped due to bounded queue overflow, age eviction, or resync.
        dropped_packets: u64,
    },
    /// Transport connection lost; attempting to reconnect before resuming at a fresh keyframe.
    Reconnecting {
        /// 1-based consecutive reconnect attempt number.
        attempt: u32,
        /// Sanitized transport error reason (never contains stream URLs or keys).
        reason: String,
    },
    /// Egress finalized cleanly after draining queued packets.
    Finished,
    /// Egress stopped via caller cancellation.
    Cancelled,
    /// Terminal configuration or transport failure (local recording unaffected when tee'd).
    Failed(String),
}

impl StreamStatus {
    /// Returns `true` when this status is terminal (`Finished`, `Cancelled`, or `Failed`).
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Finished | Self::Cancelled | Self::Failed(_))
    }
}

struct MonitorInner {
    active_generation: AtomicU64,
    status: Mutex<StreamStatus>,
    sent_packets: AtomicU64,
    dropped_packets: AtomicU64,
    reconnect_attempts: AtomicU64,
    successful_reconnects: AtomicU64,
    queue_depth: AtomicUsize,
}

/// Read-only live egress telemetry handle usable across threads and across dynamic session restarts.
///
/// Counter reads (`sent_packets`, `dropped_packets`, `reconnect_attempts`,
/// `successful_reconnects`, `queue_depth`) are lock-free atomics. When a new
/// [`LiveEgress`](super::LiveEgress) session attaches via
/// [`LiveEgress::spawn_with_monitor`](super::LiveEgress::spawn_with_monitor), the monitor
/// advances its session generation so retiring workers from earlier sessions can never
/// overwrite the active session's status or counters.
#[derive(Clone)]
pub struct StreamMonitor {
    inner: Arc<MonitorInner>,
}

impl Default for StreamMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamMonitor {
    /// Create a fresh monitor initialized to [`StreamStatus::Connecting`].
    pub fn new() -> Self {
        Self::with_status(StreamStatus::Connecting)
    }

    /// Create a monitor already in a terminal [`StreamStatus::Failed`] state.
    pub fn failed(reason: impl Into<String>) -> Self {
        Self::with_status(StreamStatus::Failed(reason.into()))
    }

    pub(crate) fn with_status(initial: StreamStatus) -> Self {
        Self {
            inner: Arc::new(MonitorInner {
                active_generation: AtomicU64::new(0),
                status: Mutex::new(initial),
                sent_packets: AtomicU64::new(0),
                dropped_packets: AtomicU64::new(0),
                reconnect_attempts: AtomicU64::new(0),
                successful_reconnects: AtomicU64::new(0),
                queue_depth: AtomicUsize::new(0),
            }),
        }
    }

    /// Monotonic session generation currently owning this monitor.
    pub fn generation(&self) -> u64 {
        self.inner.active_generation.load(Ordering::Acquire)
    }

    /// Read the current live egress status.
    pub fn status(&self) -> StreamStatus {
        self.inner
            .status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Cumulative packets successfully written to the sink in the current session.
    pub fn sent_packets(&self) -> u64 {
        self.inner.sent_packets.load(Ordering::Relaxed)
    }

    /// Cumulative packets dropped due to overflow, age eviction, or reconnect keyframe alignment.
    pub fn dropped_packets(&self) -> u64 {
        self.inner.dropped_packets.load(Ordering::Relaxed)
    }

    /// Cumulative reconnect attempts started in the current session.
    pub fn reconnect_attempts(&self) -> u64 {
        self.inner.reconnect_attempts.load(Ordering::Relaxed)
    }

    /// Cumulative reconnects whose `connect()` succeeded in the current session.
    pub fn successful_reconnects(&self) -> u64 {
        self.inner.successful_reconnects.load(Ordering::Relaxed)
    }

    /// Current number of packets buffered in the egress queue.
    pub fn queue_depth(&self) -> usize {
        self.inner.queue_depth.load(Ordering::Relaxed)
    }

    /// Bind a new session generation to this monitor, resetting counters and initial status
    /// atomically under the status mutex before publishing the new generation so retiring
    /// earlier generations become no-ops and lock-free readers never observe the new
    /// generation alongside stale counters.
    pub(crate) fn begin_session(&self, initial: StreamStatus) -> MonitorWriter {
        let mut status = self.inner.status.lock().unwrap_or_else(|e| e.into_inner());
        *status = initial;
        self.inner.sent_packets.store(0, Ordering::Relaxed);
        self.inner.dropped_packets.store(0, Ordering::Relaxed);
        self.inner.reconnect_attempts.store(0, Ordering::Relaxed);
        self.inner.successful_reconnects.store(0, Ordering::Relaxed);
        self.inner.queue_depth.store(0, Ordering::Relaxed);
        let generation = self.inner.active_generation.fetch_add(1, Ordering::AcqRel) + 1;
        drop(status);
        MonitorWriter {
            inner: Arc::clone(&self.inner),
            generation,
        }
    }
}

impl std::fmt::Debug for StreamMonitor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.status().fmt(f)
    }
}

/// Generation-guarded writer bound to one [`LiveEgress`](super::LiveEgress) session.
///
/// All mutations synchronize on `MonitorInner::status` (checking `active_generation == self.generation`
/// and absorbing terminal states) so retiring or detached workers can never race with
/// [`StreamMonitor::begin_session`] or overwrite a committed terminal status, while reader
/// counter queries on [`StreamMonitor`] remain 100% lock-free.
///
/// Lock order invariant: callers holding `QueueState` may acquire `MonitorInner::status`,
/// never the reverse.
#[derive(Clone)]
pub(crate) struct MonitorWriter {
    inner: Arc<MonitorInner>,
    generation: u64,
}

impl MonitorWriter {
    fn is_active(&self) -> bool {
        self.inner.active_generation.load(Ordering::Acquire) == self.generation
    }

    pub(crate) fn monitor(&self) -> StreamMonitor {
        StreamMonitor {
            inner: Arc::clone(&self.inner),
        }
    }

    pub(crate) fn set_status(&self, new_status: StreamStatus) {
        let mut status = self.inner.status.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_active() && !status.is_terminal() {
            *status = new_status;
        }
    }

    pub(crate) fn set_queue_depth(&self, depth: usize) {
        let _status = self.inner.status.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_active() {
            self.inner.queue_depth.store(depth, Ordering::Relaxed);
        }
    }

    pub(crate) fn inc_reconnect_attempts(&self) {
        let status = self.inner.status.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_active() && !status.is_terminal() {
            self.inner
                .reconnect_attempts
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn inc_successful_reconnects(&self) {
        let status = self.inner.status.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_active() && !status.is_terminal() {
            self.inner
                .successful_reconnects
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record `count` dropped packets and transition `Live`/`Degraded` to `Degraded`.
    pub(crate) fn record_drops(&self, count: u64) -> u64 {
        if count == 0 {
            return self.inner.dropped_packets.load(Ordering::Relaxed);
        }
        let mut status = self.inner.status.lock().unwrap_or_else(|e| e.into_inner());
        if !self.is_active() || status.is_terminal() {
            return 0;
        }
        let dropped = self
            .inner
            .dropped_packets
            .fetch_add(count, Ordering::Relaxed)
            + count;
        if matches!(*status, StreamStatus::Live | StreamStatus::Degraded { .. }) {
            *status = StreamStatus::Degraded {
                dropped_packets: dropped,
            };
        }
        dropped
    }

    /// Atomically increment `sent_packets`, update status to `Live` (or `Degraded` if
    /// drops remain unresolved) when a packet write completes cleanly, and return `true`
    /// iff the session is in clean [`StreamStatus::Live`] after the update.
    pub(crate) fn record_packet_delivered(
        &self,
        is_clean_recovery: bool,
        has_unresolved_gap: bool,
    ) -> bool {
        let mut status = self.inner.status.lock().unwrap_or_else(|e| e.into_inner());
        if !self.is_active() || status.is_terminal() {
            return false;
        }
        self.inner.sent_packets.fetch_add(1, Ordering::Relaxed);
        match *status {
            StreamStatus::Connecting => {
                if has_unresolved_gap {
                    let dropped = self.inner.dropped_packets.load(Ordering::Relaxed);
                    *status = StreamStatus::Degraded {
                        dropped_packets: dropped,
                    };
                } else {
                    *status = StreamStatus::Live;
                }
            }
            StreamStatus::Degraded { .. } if is_clean_recovery && !has_unresolved_gap => {
                *status = StreamStatus::Live;
            }
            _ => {}
        }
        matches!(*status, StreamStatus::Live)
    }
}

/// Outcome returned by [`EgressControl::wait_timeout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitResult {
    /// The requested wait duration elapsed normally.
    Elapsed,
    /// Woken early because live egress was cancelled or shut down.
    Cancelled,
    /// Woken early because the total finish deadline expired.
    FinishExpired,
}

struct ControlInner {
    start: Instant,
    stop: AtomicBool,
    interrupted: Option<Arc<AtomicBool>>,
    /// Microseconds since `start` at which the armed finish deadline expires (`u64::MAX` = unarmed).
    finish_deadline_us: AtomicU64,
    network_timeout: Duration,
    wait_mu: Mutex<()>,
    wait_cvar: Condvar,
}

/// Read-only cooperative cancellation, wakeup, and deadline handle passed into
/// [`PacketSink`](super::PacketSink) callbacks.
///
/// Transport implementations observe:
/// - [`Self::is_cancelled`] for immediate cooperative stop/interrupt checks,
/// - [`Self::network_timeout`] for the per-operation I/O budget,
/// - [`Self::remaining_finish_time`] / [`Self::is_finish_expired`] for the total
///   drain-and-finalize deadline armed on [`LiveEgress::finish`](super::LiveEgress::finish),
/// - [`Self::effective_timeout`] / [`Self::remaining_operation_timeout`] for the
///   clamped `min(op_timeout, remaining_finish)` budget, and
/// - [`Self::wait_timeout`] for wakeable sleeps that interrupt immediately on cancel
///   or finish expiration.
#[derive(Clone)]
pub struct EgressControl {
    inner: Arc<ControlInner>,
}

impl EgressControl {
    /// Create a standalone control handle (useful for direct sink testing outside [`LiveEgress`](super::LiveEgress)).
    pub fn new(network_timeout: Duration, interrupted: Option<Arc<AtomicBool>>) -> Self {
        Self {
            inner: Arc::new(ControlInner {
                start: Instant::now(),
                stop: AtomicBool::new(false),
                interrupted,
                finish_deadline_us: AtomicU64::new(u64::MAX),
                network_timeout,
                wait_mu: Mutex::new(()),
                wait_cvar: Condvar::new(),
            }),
        }
    }

    /// Monotonic microseconds elapsed since this control handle was created.
    pub(crate) fn elapsed_us(&self) -> u64 {
        self.inner.start.elapsed().as_micros().min(u64::MAX as u128) as u64
    }

    pub(crate) fn has_external_interrupt(&self) -> bool {
        self.inner.interrupted.is_some()
    }

    /// Returns `true` if live egress has been cancelled via controller shutdown or external interrupt.
    pub fn is_cancelled(&self) -> bool {
        self.inner.stop.load(Ordering::Acquire)
            || self
                .inner
                .interrupted
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Configured per-operation network I/O timeout.
    pub fn network_timeout(&self) -> Duration {
        self.inner.network_timeout
    }

    /// Returns `true` once [`LiveEgress::finish`](super::LiveEgress::finish) has armed a finish deadline.
    pub fn is_finish_armed(&self) -> bool {
        self.inner.finish_deadline_us.load(Ordering::Acquire) != u64::MAX
    }

    /// Remaining time before the armed finish deadline expires, or `None` if finish is not armed.
    pub fn remaining_finish_time(&self) -> Option<Duration> {
        let deadline = self.inner.finish_deadline_us.load(Ordering::Acquire);
        if deadline == u64::MAX {
            return None;
        }
        let elapsed = self.elapsed_us();
        Some(Duration::from_micros(deadline.saturating_sub(elapsed)))
    }

    /// Returns `true` when finish is armed and its total deadline has elapsed.
    pub fn is_finish_expired(&self) -> bool {
        let deadline = self.inner.finish_deadline_us.load(Ordering::Acquire);
        deadline != u64::MAX && self.elapsed_us() >= deadline
    }

    /// Effective timeout for a single transport operation: `min(op_timeout, remaining_finish_time)`.
    pub fn effective_timeout(&self, op_timeout: Duration) -> Duration {
        match self.remaining_finish_time() {
            Some(rem) => op_timeout.min(rem),
            None => op_timeout,
        }
    }

    /// Shorthand for `self.effective_timeout(self.network_timeout())`.
    pub fn remaining_operation_timeout(&self) -> Duration {
        self.effective_timeout(self.inner.network_timeout)
    }

    /// Sleep up to `duration`, waking immediately on cancellation or finish-deadline expiration.
    pub fn wait_timeout(&self, duration: Duration) -> WaitResult {
        let target = Instant::now() + duration;
        let mut guard = self.inner.wait_mu.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if self.is_cancelled() {
                return WaitResult::Cancelled;
            }
            let rem_finish = self.remaining_finish_time();
            if let Some(rem) = rem_finish
                && rem.is_zero()
            {
                return WaitResult::FinishExpired;
            }
            let Some(rem_wait) = target.checked_duration_since(Instant::now()) else {
                return WaitResult::Elapsed;
            };
            if rem_wait.is_zero() {
                return WaitResult::Elapsed;
            }
            let mut step = match rem_finish {
                Some(rem) => rem_wait.min(rem),
                None => rem_wait,
            };
            if self.inner.interrupted.is_some() {
                step = step.min(Duration::from_millis(10));
            }
            if step.is_zero() {
                return if rem_finish.is_some_and(|rem| rem < rem_wait) {
                    WaitResult::FinishExpired
                } else {
                    WaitResult::Elapsed
                };
            }
            let (next_guard, _) = self
                .inner
                .wait_cvar
                .wait_timeout(guard, step)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
        }
    }

    /// Signal cancellation and wake any blocked [`Self::wait_timeout`] callers.
    pub(crate) fn cancel(&self) {
        let _guard = self.inner.wait_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.inner.stop.store(true, Ordering::Release);
        self.inner.wait_cvar.notify_all();
    }

    /// Arm (or tighten) the absolute finish deadline and wake [`Self::wait_timeout`] callers.
    pub(crate) fn arm_finish(&self, timeout: Duration) {
        let _guard = self.inner.wait_mu.lock().unwrap_or_else(|e| e.into_inner());
        let target = self
            .inner
            .start
            .elapsed()
            .saturating_add(timeout)
            .as_micros()
            .min(u64::MAX as u128) as u64;
        self.inner
            .finish_deadline_us
            .fetch_min(target, Ordering::AcqRel);
        self.inner.wait_cvar.notify_all();
    }
}

impl std::fmt::Debug for EgressControl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EgressControl")
            .field("cancelled", &self.is_cancelled())
            .field("network_timeout", &self.inner.network_timeout)
            .field("remaining_finish", &self.remaining_finish_time())
            .finish()
    }
}
