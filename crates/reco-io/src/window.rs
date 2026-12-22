//! Source timeline processing window for synchronized video and audio trim.
//!
//! [`ProcessingWindow`] represents a validated half-open time range `[start, end)`
//! on the source timeline, in seconds. Resolving it at a concrete frame rate via
//! [`ProcessingWindow::resolve`] yields a [`ResolvedWindow`] from which both video
//! frame selection and audio passthrough derive their origin and bounds.

use std::fmt;

/// Largest integer exactly representable in IEEE 754 `f64` (`2^53`).
const MAX_EXACT_FRAME_INDEX: u64 = 1u64 << 53;

/// Errors returned when constructing or resolving a [`ProcessingWindow`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ProcessingWindowError {
    /// Start time is negative, NaN, or infinite.
    #[error("invalid processing window start time ({start}): must be finite and >= 0")]
    InvalidStart {
        /// The rejected start time, in seconds.
        start: f64,
    },
    /// End time is NaN or infinite.
    #[error("invalid processing window end time ({end}): must be finite")]
    InvalidEnd {
        /// The rejected end time, in seconds.
        end: f64,
    },
    /// End time is less than or equal to start time.
    #[error(
        "invalid processing window: end time ({end:.2}s) must be greater than start time ({start:.2}s)"
    )]
    EndNotAfterStart {
        /// The window start time, in seconds.
        start: f64,
        /// The rejected end time, in seconds.
        end: f64,
    },
    /// Frame rate is non-positive, NaN, or infinite.
    #[error("invalid frame rate ({fps}) for processing window: must be finite and > 0")]
    InvalidFps {
        /// The rejected frame rate, in frames per second.
        fps: f64,
    },
    /// The window is shorter than half a frame at the given frame rate and resolves to zero frames.
    #[error("processing window [{start:.3}s, {end:.3}s) resolves to zero frames at {fps:.3} fps")]
    EmptyFrameRange {
        /// The window start time, in seconds.
        start: f64,
        /// The window end time, in seconds.
        end: f64,
        /// The frame rate used for resolution.
        fps: f64,
    },
    /// Converting the window bounds to frame indices exceeds exact representable range.
    #[error("processing window frame index overflows representable range at {fps:.3} fps")]
    FrameOverflow {
        /// The frame rate used for resolution.
        fps: f64,
    },
}

/// Validated half-open time range `[start, end)` on the source timeline, in seconds.
///
/// Guarantees `start` is finite and `>= 0.0` (`-0.0` normalized to `0.0`) and
/// `end`, when present, is finite and `> start`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProcessingWindow {
    start: f64,
    end: Option<f64>,
}

impl Default for ProcessingWindow {
    fn default() -> Self {
        Self::full()
    }
}

impl fmt::Display for ProcessingWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.end {
            Some(end) => write!(f, "[{:.3}s, {:.3}s)", self.start, end),
            None => write!(f, "[{:.3}s, end)", self.start),
        }
    }
}

impl ProcessingWindow {
    /// Unbounded window covering the entire source timeline `[0.0, ∞)`.
    pub const fn full() -> Self {
        Self {
            start: 0.0,
            end: None,
        }
    }

    /// Construct a validated half-open window `[start, end)` in seconds.
    pub fn new(start: f64, end: Option<f64>) -> Result<Self, ProcessingWindowError> {
        if !start.is_finite() || start < 0.0 {
            return Err(ProcessingWindowError::InvalidStart { start });
        }
        let start = if start == 0.0 { 0.0 } else { start };
        if let Some(end) = end {
            if !end.is_finite() {
                return Err(ProcessingWindowError::InvalidEnd { end });
            }
            if end <= start {
                return Err(ProcessingWindowError::EndNotAfterStart { start, end });
            }
        }
        Ok(Self { start, end })
    }

    /// Construct a window starting at `start` seconds through the end of the source.
    pub fn from_start(start: f64) -> Result<Self, ProcessingWindowError> {
        Self::new(start, None)
    }

    /// Construct a window from the beginning of the source up to `end` seconds.
    pub fn until(end: f64) -> Result<Self, ProcessingWindowError> {
        Self::new(0.0, Some(end))
    }

    /// Construct a window from optional start and end bounds (`None` start defaults to `0.0`).
    pub fn from_bounds(
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<Self, ProcessingWindowError> {
        Self::new(start.unwrap_or(0.0), end)
    }

    /// Start of the window on the source timeline, in seconds.
    pub const fn start(&self) -> f64 {
        self.start
    }

    /// Exclusive end of the window on the source timeline, in seconds, or `None` if unbounded.
    pub const fn end(&self) -> Option<f64> {
        self.end
    }

    /// Duration of the window in seconds (`end - start`), or `None` if unbounded.
    pub fn duration(&self) -> Option<f64> {
        self.end.map(|end| end - self.start)
    }

    /// Whether the window covers the entire source timeline (`start == 0.0 && end.is_none()`).
    pub const fn is_full(&self) -> bool {
        self.start == 0.0 && self.end.is_none()
    }

    /// Resolve this time window at `fps` into a frame-aligned [`ResolvedWindow`].
    pub fn resolve(&self, fps: f64) -> Result<ResolvedWindow, ProcessingWindowError> {
        if !fps.is_finite() || fps <= 0.0 {
            return Err(ProcessingWindowError::InvalidFps { fps });
        }
        let to_frames = |secs: f64| -> Result<u64, ProcessingWindowError> {
            let f = (secs * fps).round();
            if !f.is_finite() || f > MAX_EXACT_FRAME_INDEX as f64 {
                return Err(ProcessingWindowError::FrameOverflow { fps });
            }
            Ok(f as u64)
        };
        let start_frame = to_frames(self.start)?;
        if !(start_frame as f64 / fps).is_finite() {
            return Err(ProcessingWindowError::FrameOverflow { fps });
        }
        let frame_count = match self.end {
            Some(end) => {
                let end_frame = to_frames(end)?;
                if !(end_frame as f64 / fps).is_finite() {
                    return Err(ProcessingWindowError::FrameOverflow { fps });
                }
                let count = end_frame.saturating_sub(start_frame);
                if count == 0 {
                    return Err(ProcessingWindowError::EmptyFrameRange {
                        start: self.start,
                        end,
                        fps,
                    });
                }
                Some(count)
            }
            None => None,
        };
        Ok(ResolvedWindow {
            fps,
            start_frame,
            frame_count,
        })
    }
}

/// Frame-aligned video and audio trim resolved from a [`ProcessingWindow`] at a concrete frame rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedWindow {
    fps: f64,
    start_frame: u64,
    frame_count: Option<u64>,
}

impl ResolvedWindow {
    /// Source frame rate used to resolve this window.
    pub const fn fps(&self) -> f64 {
        self.fps
    }

    /// Zero-based index of the first video frame in the window.
    pub const fn start_frame(&self) -> u64 {
        self.start_frame
    }

    /// Number of video frames in the window, or `None` if unbounded.
    pub const fn frame_count(&self) -> Option<u64> {
        self.frame_count
    }

    /// Exclusive end video frame index (`start_frame + frame_count`), or `None` if unbounded.
    pub fn end_frame(&self) -> Option<u64> {
        self.frame_count.map(|count| self.start_frame + count)
    }

    /// Frame-aligned start timestamp on the source timeline, in seconds.
    pub fn audio_start_secs(&self) -> f64 {
        self.start_frame as f64 / self.fps
    }

    /// Frame-aligned window duration on the source timeline, in seconds, or `None` if unbounded.
    pub fn audio_duration_secs(&self) -> Option<f64> {
        self.frame_count.map(|count| count as f64 / self.fps)
    }

    /// Frame-aligned exclusive end timestamp on the source timeline, in seconds, or `None` if unbounded.
    pub fn audio_end_secs(&self) -> Option<f64> {
        self.end_frame().map(|f| f as f64 / self.fps)
    }

    /// Frame-aligned [`ProcessingWindow`] for passthrough audio starting at
    /// `start_frame` on `camera_fps`, with duration matching this window's frame
    /// count on the output clock (`self.fps`).
    pub fn audio_window_from_frame(
        &self,
        start_frame: u64,
        camera_fps: f64,
    ) -> Result<ProcessingWindow, ProcessingWindowError> {
        if !camera_fps.is_finite() || camera_fps <= 0.0 {
            return Err(ProcessingWindowError::InvalidFps { fps: camera_fps });
        }
        if start_frame > MAX_EXACT_FRAME_INDEX {
            return Err(ProcessingWindowError::FrameOverflow { fps: camera_fps });
        }
        let start = start_frame as f64 / camera_fps;
        if !start.is_finite() {
            return Err(ProcessingWindowError::FrameOverflow { fps: camera_fps });
        }
        let end = match self.frame_count {
            Some(count) if camera_fps == self.fps => {
                let end_frame = start_frame
                    .checked_add(count)
                    .filter(|&f| f <= MAX_EXACT_FRAME_INDEX)
                    .ok_or(ProcessingWindowError::FrameOverflow { fps: self.fps })?;
                let end = end_frame as f64 / self.fps;
                if !end.is_finite() {
                    return Err(ProcessingWindowError::FrameOverflow { fps: self.fps });
                }
                Some(end)
            }
            Some(count) => {
                let end = start + count as f64 / self.fps;
                if !end.is_finite() {
                    return Err(ProcessingWindowError::FrameOverflow { fps: self.fps });
                }
                Some(end)
            }
            None => None,
        };
        ProcessingWindow::new(start, end)
    }

    /// Effective frame limit combining [`Self::frame_count`] with an optional `max_frames` cap.
    pub fn frame_limit(&self, max_frames: Option<u64>) -> Option<u64> {
        match (self.frame_count, max_frames) {
            (Some(w), Some(c)) => Some(w.min(c)),
            (w, c) => w.or(c),
        }
    }

    /// Estimate the number of frames produced from a source with `total_frames` aligned frames.
    pub fn estimated_frames(&self, total_frames: u64) -> u64 {
        let remaining = total_frames.saturating_sub(self.start_frame);
        self.frame_count
            .map_or(remaining, |count| remaining.min(count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_validation_and_normalization() {
        let full = ProcessingWindow::full();
        assert_eq!(full, ProcessingWindow::default());
        assert_eq!(full, ProcessingWindow::from_bounds(None, None).unwrap());
        assert_eq!(full, ProcessingWindow::from_start(-0.0).unwrap());
        assert!(
            ProcessingWindow::from_start(-0.0)
                .unwrap()
                .start()
                .is_sign_positive()
        );
        assert!(full.is_full() && full.duration().is_none());
        assert_eq!(full.to_string(), "[0.000s, end)");
        assert_eq!(
            ProcessingWindow::new(1.0, Some(4.0)).unwrap().to_string(),
            "[1.000s, 4.000s)"
        );

        for s in [-0.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                ProcessingWindow::new(s, None),
                Err(ProcessingWindowError::InvalidStart { .. })
            ));
        }
        for e in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                ProcessingWindow::new(0.0, Some(e)),
                Err(ProcessingWindowError::InvalidEnd { .. })
            ));
        }
        for (s, e) in [(0.0, 0.0), (0.0, -1.0), (2.5, 1.0)] {
            assert!(matches!(
                ProcessingWindow::new(s, Some(e)),
                Err(ProcessingWindowError::EndNotAfterStart { .. })
            ));
        }
        assert!(ProcessingWindow::until(0.0).is_err());
    }

    #[test]
    fn resolution_av_alignment_and_error_cases() {
        for fps in [30.0, 30_000.0 / 1001.0, 60_000.0 / 1001.0, 25.0] {
            for (start, end) in [
                (0.0, None),
                (0.051, Some(0.149)),
                (1.5, Some(4.5)),
                (12.345, None),
            ] {
                let r = ProcessingWindow::new(start, end)
                    .unwrap()
                    .resolve(fps)
                    .unwrap();
                let v0 = r.start_frame() as f64 / fps;
                assert_eq!(r.audio_start_secs(), v0);
                let a = r.audio_window_from_frame(r.start_frame(), fps).unwrap();
                assert_eq!(a.start(), v0);
                assert_eq!(a.end(), r.audio_end_secs());
                assert_eq!(
                    r.audio_duration_secs(),
                    r.frame_count().map(|c| c as f64 / fps)
                );
                // Sync skip shifts audio origin and end by exact frame periods.
                let shifted = r
                    .audio_window_from_frame(r.start_frame() + 17, fps)
                    .unwrap();
                assert_eq!(shifted.start(), (r.start_frame() + 17) as f64 / fps);
                assert_eq!(
                    shifted.end(),
                    r.frame_count()
                        .map(|c| (r.start_frame() + 17 + c) as f64 / fps)
                );
            }
        }

        // Different camera_fps uses camera's clock for start and output clock for duration.
        let one_hr = ProcessingWindow::new(3600.0, Some(3610.0))
            .unwrap()
            .resolve(30.0)
            .unwrap();
        let cam1_fps = 30_000.0 / 1001.0;
        let cam1 = one_hr.audio_window_from_frame(107_892, cam1_fps).unwrap();
        assert!((cam1.start() - 107_892.0 / cam1_fps).abs() < 1e-9);
        assert!((cam1.duration().unwrap() - 10.0).abs() < 1e-9);

        // Limits, estimates, and rejection cases.
        let bounded = ProcessingWindow::new(0.051, Some(0.149))
            .unwrap()
            .resolve(30_000.0 / 1001.0)
            .unwrap();
        assert_eq!((bounded.start_frame(), bounded.frame_count()), (2, Some(2)));
        assert_eq!(bounded.frame_limit(Some(1)), Some(1));
        assert_eq!(bounded.estimated_frames(4), 2);
        assert_eq!(bounded.estimated_frames(1), 0);

        // Adjacent half-open windows partition frames with zero duplicates or gaps.
        let slices = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)];
        let mut cursor = 0u64;
        for (s, e) in slices {
            let r = ProcessingWindow::new(s, Some(e))
                .unwrap()
                .resolve(25.0)
                .unwrap();
            assert_eq!(r.start_frame(), cursor);
            cursor = r.end_frame().unwrap();
        }
        assert_eq!(cursor, 50);

        for bad_fps in [0.0, -30.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                ProcessingWindow::until(1.0).unwrap().resolve(bad_fps),
                Err(ProcessingWindowError::InvalidFps { .. })
            ));
        }
        assert!(matches!(
            ProcessingWindow::new(1.0, Some(1.005))
                .unwrap()
                .resolve(30.0),
            Err(ProcessingWindowError::EmptyFrameRange { .. })
        ));
        assert!(matches!(
            ProcessingWindow::from_start(1e20).unwrap().resolve(30.0),
            Err(ProcessingWindowError::FrameOverflow { .. })
        ));
        assert!(matches!(
            bounded.audio_window_from_frame(u64::MAX, 30.0),
            Err(ProcessingWindowError::FrameOverflow { .. })
        ));
        assert!(matches!(
            bounded.audio_window_from_frame(0, 0.0),
            Err(ProcessingWindowError::InvalidFps { .. })
        ));
    }

    #[test]
    fn resolve_rejects_tiny_fps_where_audio_timestamps_overflow_to_inf() {
        // `1.79e308 * f64::MIN_POSITIVE ≈ 3.98` rounds to frame 4, whose `4.0 / fps` is `+Inf`.
        let tiny_fps = f64::MIN_POSITIVE;
        assert!(matches!(
            ProcessingWindow::until(1.79e308).unwrap().resolve(tiny_fps),
            Err(ProcessingWindowError::FrameOverflow { .. })
        ));
        assert!(matches!(
            ProcessingWindow::from_start(1.79e308)
                .unwrap()
                .resolve(tiny_fps),
            Err(ProcessingWindowError::FrameOverflow { .. })
        ));

        let normal = ProcessingWindow::until(1.0).unwrap().resolve(30.0).unwrap();
        assert!(matches!(
            normal.audio_window_from_frame(1, 1e-320),
            Err(ProcessingWindowError::FrameOverflow { .. })
        ));
    }
}
