//! Output sink trait and packed delivery formats for consuming stitched frames.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use thiserror::Error;

/// Errors returned by an [`OutputSink`].
#[derive(Debug, Clone, Error)]
pub enum SinkError {
    /// Output I/O was interrupted by the caller.
    #[error("output cancelled")]
    Cancelled,
    /// Sink failed to initialize.
    #[error("sink initialization failed: {reason}")]
    Init {
        /// Human-readable explanation.
        reason: String,
    },
    /// Failed to consume a frame.
    #[error("sink rejected frame {frame_index:?}: {reason}")]
    Consume {
        /// Frame index, if known.
        frame_index: Option<u64>,
        /// Human-readable explanation.
        reason: String,
    },
    /// Failed to finalize output.
    #[error("sink finalization failed: {reason}")]
    Finish {
        /// Human-readable explanation.
        reason: String,
    },
}

/// Packed 4:2:0 delivery format produced by a stitching session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DeliveryFormat {
    /// 8-bit Y followed by interleaved Cb/Cr bytes.
    #[default]
    Nv12,
    /// 10-bit Y followed by interleaved Cb/Cr in high 10 bits of little-endian `u16`.
    P010,
}

impl DeliveryFormat {
    /// Pixel format advertised to output sinks.
    pub const fn pixel_format(self) -> PixelFormat {
        match self {
            Self::Nv12 => PixelFormat::Nv12,
            Self::P010 => PixelFormat::P010,
        }
    }

    /// Packed frame dimensions for a rendered `(width, height)` viewport.
    pub const fn viewport_dims(self, width: u32, height: u32) -> (u32, u32) {
        match self {
            Self::Nv12 => crate::render::nv12_cpu::nv12_dims(width, height),
            Self::P010 => (width, height),
        }
    }

    /// Tightly packed frame size in bytes, or `None` on zero/odd dimensions or overflow.
    pub fn frame_bytes(self, width: u32, height: u32) -> Option<usize> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return None;
        }
        let pixels = (width as usize).checked_mul(height as usize)?;
        match self {
            Self::Nv12 => (pixels / 2).checked_mul(3),
            Self::P010 => pixels.checked_mul(3),
        }
    }
}

/// Pixel format of frame data delivered to an [`OutputSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Packed 8-bit RGBA (4 bytes/pixel).
    Rgba8,
    /// NV12: Y plane followed by interleaved UV plane.
    Nv12,
    /// Planar 8-bit 4:2:0: tightly packed Y, then U, then V planes.
    Yuv420p,
    /// Tightly packed P010LE.
    P010,
}

/// Frame residency and pixel format requested by an [`OutputSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SinkInput {
    /// Borrowed CPU bytes in the declared pixel format.
    CpuBytes(PixelFormat),
}

/// Borrowed stitched frame delivered to [`OutputSink::consume`].
#[derive(Debug, Clone, Copy)]
pub struct OutputFrame<'a> {
    /// Tightly packed pixel bytes.
    pub data: &'a [u8],
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Pixel format of `data`.
    pub format: PixelFormat,
    /// Presentation timestamp in microseconds, or `None` for fixed-rate cadence.
    pub pts_us: Option<i64>,
}

/// Steady-state cap on completed pacing sleep intervals retained when no active
/// observation window requires older intervals.
const MAX_PACING_INTERVALS: usize = 64;

#[derive(Default)]
struct PacingState {
    active_sleep_start: Option<Instant>,
    active_depth: usize,
    completed: VecDeque<(Instant, Instant)>,
    next_observer_id: u64,
    active_observers: Vec<(u64, Instant)>,
}

impl PacingState {
    fn trim_completed(&mut self) {
        let min_observer_start = self.active_observers.iter().map(|&(_, s)| s).min();
        while self.completed.len() > MAX_PACING_INTERVALS {
            let can_evict = match min_observer_start {
                None => true,
                Some(min_start) => self
                    .completed
                    .front()
                    .is_some_and(|&(_, end)| end <= min_start),
            };
            if can_evict {
                self.completed.pop_front();
            } else {
                break;
            }
        }
    }
}

/// Shared tracker recording exact wall-clock intervals of intentional pacing sleeps.
///
/// Sinks that deliberately sleep to match a media clock (for example live RTMP/SRT
/// egress) construct a `PacingTracker`, return a clone from [`OutputSink::pacing_tracker`],
/// and bracket each pacing sleep with [`PacingTracker::begin_sleep`]. Unpaced sinks
/// and unblocked submissions never acquire the internal lock.
#[derive(Clone, Default)]
pub struct PacingTracker {
    state: Arc<Mutex<PacingState>>,
    /// Incremented whenever an outer pacing sleep starts (odd) or ends (even),
    /// letting non-sleeping frames skip locking the mutex.
    seq: Arc<AtomicU64>,
}

impl std::fmt::Debug for PacingTracker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PacingTracker")
            .field("seq", &self.seq.load(Ordering::Relaxed))
            .finish()
    }
}

impl PacingTracker {
    /// Create a new empty pacing sleep tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Begin recording an intentional pacing sleep interval starting now.
    ///
    /// Dropping the returned [`PacingSleepGuard`] records the completed `(start, end)`
    /// interval and clears the active sleep marker even on early return or panic.
    pub fn begin_sleep(&self) -> PacingSleepGuard<'_> {
        let start = Instant::now();
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.active_depth == 0 {
                state.active_sleep_start = Some(start);
                self.seq.fetch_add(1, Ordering::Release);
            }
            state.active_depth += 1;
        }
        PacingSleepGuard { tracker: self }
    }

    /// Exact wall-clock duration within `[window_start, window_end]` that overlapped
    /// recorded or currently active pacing sleeps, clamped to `window_end - window_start`.
    pub fn overlap(&self, window_start: Instant, window_end: Instant) -> Duration {
        if window_end <= window_start || self.seq.load(Ordering::Acquire) == 0 {
            return Duration::ZERO;
        }
        let max_dur = window_end.saturating_duration_since(window_start);
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut total = Duration::ZERO;
        for &(s, e) in &state.completed {
            let ov_start = s.max(window_start);
            let ov_end = e.min(window_end);
            if ov_end > ov_start {
                total = total.saturating_add(ov_end.saturating_duration_since(ov_start));
            }
        }
        if let Some(active_start) = state.active_sleep_start {
            let ov_start = active_start.max(window_start);
            if window_end > ov_start {
                total = total.saturating_add(window_end.saturating_duration_since(ov_start));
            }
        }
        total.min(max_dur)
    }

    /// Register an active observation window starting at `start` so completed pacing
    /// intervals ending after `start` are not evicted before [`Self::overlap`] runs.
    pub(crate) fn begin_observation(&self, start: Instant) -> PacingObservationGuard<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let id = state.next_observer_id;
        state.next_observer_id = state.next_observer_id.wrapping_add(1);
        state.active_observers.push((id, start));
        PacingObservationGuard { tracker: self, id }
    }

    pub(crate) fn sequence(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn completed_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .completed
            .len()
    }

    #[cfg(test)]
    pub(crate) fn record_interval(&self, start: Instant, end: Instant) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.completed.push_back((start, end.max(start)));
        state.trim_completed();
        self.seq.fetch_add(2, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn set_active_sleep(&self, start: Option<Instant>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active_sleep_start = start;
        state.active_depth = usize::from(start.is_some());
        self.seq.fetch_add(1, Ordering::Release);
    }
}

/// RAII guard recording one intentional pacing sleep interval in a [`PacingTracker`].
pub struct PacingSleepGuard<'a> {
    tracker: &'a PacingTracker,
}

impl Drop for PacingSleepGuard<'_> {
    fn drop(&mut self) {
        let end = Instant::now();
        let mut state = self.tracker.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active_depth = state.active_depth.saturating_sub(1);
        if state.active_depth == 0
            && let Some(start) = state.active_sleep_start.take()
        {
            state.completed.push_back((start, end.max(start)));
            state.trim_completed();
            self.tracker.seq.fetch_add(1, Ordering::Release);
        }
    }
}

/// RAII guard pinning completed pacing intervals needed by an active overlap observation window.
pub(crate) struct PacingObservationGuard<'a> {
    tracker: &'a PacingTracker,
    id: u64,
}

impl Drop for PacingObservationGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.tracker.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = state
            .active_observers
            .iter()
            .position(|&(id, _)| id == self.id)
        {
            state.active_observers.swap_remove(pos);
        }
        state.trim_completed();
    }
}

/// Stitched-output consumer (encoders, snapshots, live streams).
pub trait OutputSink: Send {
    /// Short human-readable name for logs and telemetry.
    fn name(&self) -> &str;
    /// Declared input residency and pixel format.
    fn wants(&self) -> SinkInput;
    /// Whether this sink also accepts tightly packed planar [`PixelFormat::Yuv420p`]
    /// (`Y`, then `U`, then `V`) in addition to its baseline [`Self::wants`] format.
    ///
    /// Sessions on the CPU backend may deliver planar `Yuv420p` when every attached sink
    /// opts in, avoiding unnecessary UV interleaving and deinterleaving before software encoding.
    fn prefers_yuv420p(&self) -> bool {
        false
    }
    /// Fixed `(width, height)` expected by this sink, or `None` if size-agnostic.
    fn expected_dims(&self) -> Option<(u32, u32)> {
        None
    }
    /// Cumulative frames dropped internally by this sink (lossless sinks return `0`).
    fn dropped_frames(&self) -> u64 {
        0
    }
    /// Optional tracker reporting exact wall-clock intervals of intentional pacing sleeps.
    ///
    /// Sinks that deliberately sleep to pace output (such as live RTMP/SRT egress) return
    /// a shared [`PacingTracker`] so telemetry excludes only pacing sleeps that actually
    /// overlapped sink execution or queue waits, without erasing genuine stalls.
    fn pacing_tracker(&self) -> Option<PacingTracker> {
        None
    }
    /// Consume one rendered frame in presentation order.
    fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError>;
    /// Flush buffered frames and finalize the output.
    fn finish(&mut self) -> Result<(), SinkError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pacing_tracker_computes_exact_temporal_overlap() {
        let tracker = PacingTracker::new();
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);

        // No recorded sleeps -> zero overlap.
        assert_eq!(tracker.overlap(t0, ms(10)), Duration::ZERO);

        // Completed sleep [0ms, 16ms].
        tracker.record_interval(t0, ms(16));
        // Strictly after sleep [16ms, 24ms]: zero overlap (must NOT credit prior sleep!).
        assert_eq!(tracker.overlap(ms(16), ms(24)), Duration::ZERO);
        // Strictly before sleep: zero overlap.
        assert_eq!(tracker.overlap(t0, t0), Duration::ZERO);
        // Strictly inside sleep [2ms, 14ms]: full 12ms overlap.
        assert_eq!(tracker.overlap(ms(2), ms(14)), Duration::from_millis(12));
        // Partial overlap [10ms, 24ms]: only [10ms, 16ms] = 6ms overlaps.
        assert_eq!(tracker.overlap(ms(10), ms(24)), Duration::from_millis(6));
        // Spanning entire sleep plus real work [0ms, 24ms]: only 16ms overlaps.
        assert_eq!(tracker.overlap(t0, ms(24)), Duration::from_millis(16));

        // Second completed sleep [30ms, 40ms] + currently active sleep starting at 50ms.
        tracker.record_interval(ms(30), ms(40));
        tracker.set_active_sleep(Some(ms(50)));
        // Window [10ms, 55ms] intersects [10..16]=6ms + [30..40]=10ms + [50..55]=5ms = 21ms.
        assert_eq!(tracker.overlap(ms(10), ms(55)), Duration::from_millis(21));
        // Window ending before active sleep [42ms, 48ms]: zero overlap.
        assert_eq!(tracker.overlap(ms(42), ms(48)), Duration::ZERO);
    }

    #[test]
    fn pacing_sleep_guard_records_active_then_completed_interval() {
        let tracker = PacingTracker::new();
        let before = Instant::now();
        {
            let _guard = tracker.begin_sleep();
            std::thread::sleep(Duration::from_millis(10));
            let mid = Instant::now();
            let active_ov = tracker.overlap(before, mid);
            assert!(
                active_ov >= Duration::from_millis(5),
                "in-progress sleep must overlap active query, got {active_ov:?}"
            );
        }
        let after = Instant::now();
        let completed_ov = tracker.overlap(before, after);
        assert!(
            completed_ov >= Duration::from_millis(8),
            "completed sleep interval must overlap [before, after], got {completed_ov:?}"
        );
        // A window strictly after the guard dropped has zero overlap.
        let later = after + Duration::from_millis(5);
        assert_eq!(tracker.overlap(after, later), Duration::ZERO);
    }

    #[test]
    fn observation_guard_prevents_interval_eviction_across_many_sleep_chunks() {
        // (a) Deterministic 70 consecutive 1 ms intervals (> MAX_PACING_INTERVALS = 64) spanning
        //     an active observation window preserve exact 70 ms overlap (0 false backpressure)
        //     and trim back to MAX_PACING_INTERVALS once the observer drops.
        let synthetic = PacingTracker::new();
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);

        // Pre-observer intervals ending <= obs_start may still be evicted once cap is exceeded.
        for i in 0..10u64 {
            synthetic.record_interval(ms(i), ms(i + 1));
        }
        let obs_start = ms(10);
        let obs = synthetic.begin_observation(obs_start);
        for i in 10..80u64 {
            synthetic.record_interval(ms(i), ms(i + 1));
        }
        // All 70 post-observer intervals survive (> 64), while the 10 older ones were evicted.
        assert_eq!(synthetic.completed_len(), 70);
        let obs_end = ms(80);
        let exact_overlap = synthetic.overlap(obs_start, obs_end);
        assert_eq!(exact_overlap, Duration::from_millis(70));
        assert_eq!(
            obs_end
                .saturating_duration_since(obs_start)
                .saturating_sub(exact_overlap),
            Duration::ZERO,
            "zero unattributed backpressure when all 70 intervals are preserved"
        );
        drop(obs);
        assert_eq!(
            synthetic.completed_len(),
            MAX_PACING_INTERVALS,
            "steady-state cap must be restored once all observation guards drop"
        );

        // (b) Real 70 consecutive 1 ms sleeps under an active observation guard retain every
        //     interval without eviction and report >= 65 ms overlap.
        let live = PacingTracker::new();
        let start = Instant::now();
        let live_obs = live.begin_observation(start);
        for _ in 0..70 {
            let _sleep = live.begin_sleep();
            std::thread::sleep(Duration::from_millis(1));
        }
        let end = Instant::now();
        assert_eq!(live.completed_len(), 70);
        let live_overlap = live.overlap(start, end);
        assert!(
            live_overlap >= Duration::from_millis(65),
            "expected >= 65 ms overlap across 70 consecutive 1 ms sleeps, got {live_overlap:?}"
        );
        drop(live_obs);
        assert_eq!(live.completed_len(), MAX_PACING_INTERVALS);
    }
}
