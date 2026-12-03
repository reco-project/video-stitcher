//! Presentation-time validation and fixed-rate timestamp generation.

use super::encoder::EncodeError;
use ffmpeg_next::Rational;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use super::encoder::{StreamMonitor, StreamStatus};

pub(super) const TIME_BASE: Rational = Rational(1, 1_000_000);

/// One wall clock for shared encoded packets, never for ordinary offline output.
pub(super) struct BroadcastClock {
    origin: Option<(i64, Instant)>,
    primary: bool,
    stream: Option<StreamMonitor>,
    interrupted: Option<Arc<AtomicBool>>,
}

impl BroadcastClock {
    pub(super) fn new(
        primary: bool,
        stream: Option<StreamMonitor>,
        interrupted: Option<Arc<AtomicBool>>,
    ) -> Option<Self> {
        (primary || stream.is_some()).then_some(Self {
            origin: None,
            primary,
            stream,
            interrupted,
        })
    }

    fn remaining(&mut self, time_us: i64, now: Instant) -> Duration {
        let (first_time, first_wall) = *self.origin.get_or_insert((time_us, now));
        let media = Duration::from_micros(time_us.saturating_sub(first_time).max(0) as u64);
        media.saturating_sub(now.duration_since(first_wall))
    }

    pub(super) fn wait(&mut self, time_us: i64) -> bool {
        reco_core::profile_scope!("broadcast_wait");
        loop {
            if self
                .interrupted
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                return false;
            }
            if !self.primary
                && !self.stream.as_ref().is_some_and(|stream| {
                    matches!(
                        stream.status(),
                        StreamStatus::Connecting | StreamStatus::Connected
                    )
                })
            {
                return false;
            }
            let remaining = self.remaining(time_us, Instant::now());
            if remaining.is_zero() {
                return true;
            }
            std::thread::sleep(remaining.min(Duration::from_millis(10)));
        }
    }
}

pub(super) struct Timeline {
    frame_duration: Rational,
    pub frames: i64,
    last: Option<(i64, bool)>,
}

impl Timeline {
    pub fn new(fps: Rational) -> Self {
        Self {
            frame_duration: Rational(fps.1, fps.0),
            frames: 0,
            last: None,
        }
    }

    pub fn next(&self, supplied: Option<i64>) -> Result<i64, EncodeError> {
        let timed = supplied.is_some();
        if self.last.is_some_and(|(_, previous)| previous != timed) {
            return Err(EncodeError::InvalidConfig(
                "cannot mix explicit timestamps and fixed-rate frames in one output".into(),
            ));
        }
        let pts = supplied.unwrap_or_else(|| self.fixed_timestamp(self.frames));
        if pts < 0 || self.last.is_some_and(|(last, _)| pts <= last) {
            return Err(EncodeError::InvalidConfig(
                "presentation timestamps must be nonnegative and strictly increasing".into(),
            ));
        }
        pts.checked_add(self.duration_us())
            .ok_or_else(|| EncodeError::InvalidConfig("presentation time overflow".into()))?;
        Ok(pts)
    }

    pub fn accept(&mut self, pts: i64, timed: bool) {
        self.last = Some((pts, timed));
        self.frames += 1;
    }

    pub fn duration_us(&self) -> i64 {
        self.fixed_timestamp(1).max(1)
    }

    pub fn end_us(&self) -> i64 {
        match self.last {
            Some((last, true)) => last + self.duration_us(),
            _ => self.fixed_timestamp(self.frames),
        }
    }

    fn fixed_timestamp(&self, frame: i64) -> i64 {
        // SAFETY: pure rational rescaling; the encoder validates positive FPS.
        unsafe {
            ffmpeg_next::sys::av_rescale_q(frame, self.frame_duration.into(), TIME_BASE.into())
        }
    }
}

/// Reconstructs strictly monotonic, `dts <= pts` decode timestamps for B-frame
/// hardware encoders (NVENC, QSV) whose FFmpeg wrappers subtract reorder delay
/// in raw `avctx->time_base` ticks rather than frame intervals (which breaks
/// under our microsecond [`TIME_BASE`]).
pub(super) struct ReorderDts {
    delay: usize,
    frame_duration_us: i64,
    queue: std::collections::VecDeque<i64>,
    seeded: bool,
}

impl ReorderDts {
    pub(super) fn new(delay: usize, frame_duration_us: i64) -> Option<Self> {
        (delay > 0).then(|| Self {
            delay,
            frame_duration_us: frame_duration_us.max(1),
            queue: std::collections::VecDeque::with_capacity(delay + 8),
            seeded: false,
        })
    }

    /// Record the presentation timestamp of a frame accepted by the encoder.
    pub(super) fn push_frame_pts(&mut self, pts: i64) {
        self.queue.push_back(pts);
    }

    /// Pop the decode timestamp for the next packet emitted in decode order.
    pub(super) fn pop_packet_dts(&mut self) -> Option<i64> {
        if !self.seeded && !self.queue.is_empty() {
            self.seed_prefix();
            self.seeded = true;
        }
        self.queue.pop_front()
    }

    /// Prepend `delay` strictly increasing decode timestamps strictly before
    /// `queue[0]`, matching x264/x265's VFR-safe `dts_shift = P_delay - P_0`
    /// rule so container `mdhd`/`elst` track durations preserve VFR gaps.
    fn seed_prefix(&mut self) {
        let first = self.queue[0];
        let mut prefix = Vec::with_capacity(self.delay);
        if self.queue.len() > self.delay {
            let shift = self.queue[self.delay].saturating_sub(first);
            for i in 0..self.delay {
                prefix.push(self.queue[i].saturating_sub(shift));
            }
        } else {
            let available = self.queue.len();
            let last = self.queue[available - 1];
            let shift = last
                .saturating_sub(first)
                .saturating_add(self.frame_duration_us);
            let first_shifted = first.saturating_sub(shift);
            let missing = self.delay - available;
            for step in (1..=missing).rev() {
                prefix.push(first_shifted.saturating_sub(step as i64 * self.frame_duration_us));
            }
            for i in 0..available {
                prefix.push(self.queue[i].saturating_sub(shift));
            }
        }
        for dts in prefix.into_iter().rev() {
            self.queue.push_front(dts);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_clock_preserves_gaps_without_restarting_after_lateness() {
        let mut clock = BroadcastClock::new(true, None, None).unwrap();
        let start = Instant::now();
        assert_eq!(clock.remaining(-66_667, start), Duration::ZERO);
        assert_eq!(
            clock.remaining(33_333, start + Duration::from_millis(20)),
            Duration::from_millis(80)
        );
        assert_eq!(
            clock.remaining(66_666, start + Duration::from_secs(1)),
            Duration::ZERO
        );
        assert_eq!(
            clock.remaining(1_433_333, start + Duration::from_secs(1)),
            Duration::from_millis(500)
        );
        assert!(BroadcastClock::new(false, None, None).is_none());
    }

    #[test]
    fn cancellation_interrupts_a_large_presentation_gap() {
        let flag = Arc::new(AtomicBool::new(false));
        let mut clock = BroadcastClock::new(true, None, Some(flag.clone())).unwrap();
        clock.wait(0);
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            flag.store(true, Ordering::Relaxed);
        });
        let start = Instant::now();
        clock.wait(3_600_000_000);
        assert!(start.elapsed() < Duration::from_secs(1));
        worker.join().unwrap();
    }

    #[test]
    fn explicit_times_preserve_gaps_and_origin() {
        let mut timeline = Timeline::new(Rational(30, 1));
        for pts in [1_000_000, 1_033_333, 1_133_333] {
            assert_eq!(timeline.next(Some(pts)).unwrap(), pts);
            timeline.accept(pts, true);
        }
        assert_eq!(timeline.end_us(), 1_166_666);
    }

    #[test]
    fn rational_cadence_does_not_accumulate_rounding() {
        let mut timeline = Timeline::new(Rational(30000, 1001));
        for frame in 0..30000 {
            let pts = timeline.next(None).unwrap();
            let expected = ((frame * 1_001_000i64) + 15) / 30;
            assert_eq!(pts, expected);
            timeline.accept(pts, false);
        }
        assert_eq!(timeline.end_us(), 1_001_000_000);
    }

    #[test]
    fn rejects_invalid_times_without_advancing() {
        let mut timeline = Timeline::new(Rational(30, 1));
        assert!(timeline.next(Some(-1)).is_err());
        let pts = timeline.next(Some(100)).unwrap();
        timeline.accept(pts, true);
        for pts in [0, 99, 100, i64::MAX] {
            assert!(timeline.next(Some(pts)).is_err());
        }
        assert!(timeline.next(None).is_err());
        assert_eq!(timeline.frames, 1);
        assert_eq!(timeline.next(Some(101)).unwrap(), 101);

        let mut fixed = Timeline::new(Rational(30, 1));
        fixed.accept(fixed.next(None).unwrap(), false);
        assert!(fixed.next(Some(33_333)).is_err());
    }

    #[test]
    fn reorder_dts_is_monotonic_and_never_exceeds_pts_under_b_frame_reordering() {
        assert!(ReorderDts::new(0, 33_333).is_none());

        let mut reorder = ReorderDts::new(2, 33_333).unwrap();
        // VFR timeline with an irregular gap (e.g., dropped frames).
        let input_pts = [0, 33_333, 66_667, 200_000, 233_333, 266_667, 300_000];
        for &pts in &input_pts {
            reorder.push_frame_pts(pts);
        }

        // Decode order with B-pyramid (bf=2): I0, P3, B2, B1, P6, B5, B4.
        let emitted_pts = [0, 200_000, 66_667, 33_333, 300_000, 266_667, 233_333];
        let mut prev_dts = i64::MIN;
        for pts in emitted_pts {
            let dts = reorder.pop_packet_dts().expect("queued dts");
            assert!(
                dts > prev_dts,
                "DTS must be strictly monotonic: {dts} <= {prev_dts}"
            );
            assert!(
                dts <= pts,
                "DTS must never exceed PTS under B-frame reordering: dts={dts} > pts={pts}"
            );
            prev_dts = dts;
        }
    }
}
