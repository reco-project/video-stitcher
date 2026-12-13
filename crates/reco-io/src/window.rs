//! Source timeline processing window for synchronized video and audio trim.
//!
//! [`ProcessingWindow`] represents a validated half-open time range `[start, end)`
//! on the source timeline, in seconds. Resolving it at a concrete frame rate via
//! [`ProcessingWindow::resolve`] yields a [`ResolvedWindow`] from which both video
//! frame selection and audio passthrough derive their origin and bounds, making
//! A/V alignment a structural guarantee rather than a coincidence.

use std::fmt;

/// Largest integer exactly representable in IEEE 754 `f64` (`2^53`).
///
/// Rejecting frame indices above this ceiling guarantees exact `u64 <-> f64`
/// conversions when deriving frame-aligned audio timestamps.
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

/// A validated half-open time range `[start, end)` into the source timeline, in seconds.
///
/// Guaranteed invariants:
/// - `start` is finite and `>= 0.0` (with `-0.0` normalized to `0.0`).
/// - `end`, when `Some`, is finite and strictly greater than `start`.
///
/// Call [`Self::resolve`] with the source frame rate to obtain a [`ResolvedWindow`]
/// that drives both video frame selection and frame-aligned audio trim from one
/// shared calculation.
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

    /// Construct a window from optional start and end bounds.
    ///
    /// A `None` start defaults to `0.0`. Both `None` produces [`Self::full()`].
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

    /// Returns `true` when the window covers the entire source timeline (`start == 0.0` and `end.is_none()`).
    pub const fn is_full(&self) -> bool {
        self.start == 0.0 && self.end.is_none()
    }

    /// Resolve this time window at a concrete source frame rate `fps` into a
    /// frame-aligned [`ResolvedWindow`] shared by video and audio streams.
    pub fn resolve(&self, fps: f64) -> Result<ResolvedWindow, ProcessingWindowError> {
        if !fps.is_finite() || fps <= 0.0 {
            return Err(ProcessingWindowError::InvalidFps { fps });
        }
        let max_exact = MAX_EXACT_FRAME_INDEX as f64;
        let start_frames_f = (self.start * fps).round();
        if !start_frames_f.is_finite() || start_frames_f > max_exact {
            return Err(ProcessingWindowError::FrameOverflow { fps });
        }
        let start_frame = start_frames_f as u64;

        let frame_count = match self.end {
            Some(end) => {
                let count_f = ((end - self.start) * fps).round();
                if !count_f.is_finite() || count_f > max_exact {
                    return Err(ProcessingWindowError::FrameOverflow { fps });
                }
                let count = count_f as u64;
                if count == 0 {
                    return Err(ProcessingWindowError::EmptyFrameRange {
                        start: self.start,
                        end,
                        fps,
                    });
                }
                if start_frame
                    .checked_add(count)
                    .is_none_or(|end_frame| end_frame > MAX_EXACT_FRAME_INDEX)
                {
                    return Err(ProcessingWindowError::FrameOverflow { fps });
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
///
/// Video seeks or skips to [`Self::start_frame`] and produces at most
/// [`Self::frame_count`] frames. Audio resolves its origin and end from the
/// exact same rounded `start_frame` and `frame_count` via
/// [`Self::audio_start_secs`], [`Self::audio_duration_secs`], and
/// [`Self::audio_window_from_frame`], guaranteeing zero sub-frame A/V drift even at
/// fractional frame rates (such as 29.97 or 59.94 fps) or fractional start times.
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

    /// Number of video frames in the window, or `None` if the window has no end bound.
    pub const fn frame_count(&self) -> Option<u64> {
        self.frame_count
    }

    /// Exclusive end video frame index (`start_frame + frame_count`), or `None` if unbounded.
    pub fn end_frame(&self) -> Option<u64> {
        self.frame_count.map(|count| self.start_frame + count)
    }

    /// Frame-aligned start timestamp on the source timeline, in seconds.
    ///
    /// Derived directly from [`Self::start_frame`] (`start_frame / fps`) so
    /// audio time zero matches video frame zero exactly.
    pub fn audio_start_secs(&self) -> f64 {
        self.start_frame as f64 / self.fps
    }

    /// Frame-aligned window duration on the source timeline, in seconds, or `None` if unbounded.
    pub fn audio_duration_secs(&self) -> Option<f64> {
        self.frame_count.map(|count| count as f64 / self.fps)
    }

    /// Frame-aligned exclusive end timestamp on the source timeline, in seconds, or `None` if unbounded.
    pub fn audio_end_secs(&self) -> Option<f64> {
        self.end_frame()
            .map(|end_frame| end_frame as f64 / self.fps)
    }

    /// Frame-aligned [`ProcessingWindow`] for passthrough audio starting at
    /// `start_frame` on the selected camera's raw timeline (`camera_fps`), with
    /// duration matching this window's frame count on the output clock (`self.fps`).
    ///
    /// Converting the start frame using `camera_fps` keeps the audio origin locked
    /// to the selected camera's stream clock even when stereo cameras differ slightly
    /// in nominal rate (e.g. `30` vs `30000/1001`).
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
        let end = match self.frame_count {
            Some(count) => {
                if camera_fps == self.fps {
                    let end_frame = start_frame
                        .checked_add(count)
                        .filter(|&f| f <= MAX_EXACT_FRAME_INDEX)
                        .ok_or(ProcessingWindowError::FrameOverflow { fps: self.fps })?;
                    Some(end_frame as f64 / self.fps)
                } else {
                    let end = start + count as f64 / self.fps;
                    if !end.is_finite() {
                        return Err(ProcessingWindowError::FrameOverflow { fps: self.fps });
                    }
                    Some(end)
                }
            }
            None => None,
        };
        ProcessingWindow::new(start, end)
    }

    /// Effective frame limit combining this window's [`Self::frame_count`] with
    /// an optional hard cap (`max_frames`).
    pub fn frame_limit(&self, max_frames: Option<u64>) -> Option<u64> {
        match (self.frame_count, max_frames) {
            (Some(window_frames), Some(cap)) => Some(window_frames.min(cap)),
            (Some(window_frames), None) => Some(window_frames),
            (None, Some(cap)) => Some(cap),
            (None, None) => None,
        }
    }

    /// Estimate the number of frames that will be produced from a source with
    /// `total_frames` aligned frames.
    pub fn estimated_frames(&self, total_frames: u64) -> u64 {
        let remaining = total_frames.saturating_sub(self.start_frame);
        match self.frame_count {
            Some(count) => remaining.min(count),
            None => remaining,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_and_default_are_identical() {
        let full = ProcessingWindow::full();
        assert_eq!(full, ProcessingWindow::default());
        assert_eq!(full, ProcessingWindow::from_bounds(None, None).unwrap());
        assert_eq!(full.start(), 0.0);
        assert_eq!(full.end(), None);
        assert_eq!(full.duration(), None);
        assert!(full.is_full());
        assert_eq!(full.to_string(), "[0.000s, end)");
    }

    #[test]
    fn negative_zero_start_is_normalized() {
        let window = ProcessingWindow::from_start(-0.0).unwrap();
        assert!(window.start().is_sign_positive());
        assert!(window.is_full());
        assert_eq!(window, ProcessingWindow::full());
    }

    #[test]
    fn rejects_invalid_start_and_end_bounds() {
        for bad_start in [-0.001, -10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = ProcessingWindow::new(bad_start, None).unwrap_err();
            assert!(
                matches!(err, ProcessingWindowError::InvalidStart { .. }),
                "start={bad_start}: {err}"
            );
            assert!(err.to_string().contains("window"), "{err}");
            assert!(ProcessingWindow::from_start(bad_start).is_err());
        }

        for bad_end in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = ProcessingWindow::new(0.0, Some(bad_end)).unwrap_err();
            assert!(
                matches!(err, ProcessingWindowError::InvalidEnd { .. }),
                "end={bad_end}: {err}"
            );
            assert!(err.to_string().contains("window"), "{err}");
        }

        for (start, end) in [(0.0, 0.0), (0.0, -1.0), (1.0, 1.0), (2.5, 1.0)] {
            let err = ProcessingWindow::new(start, Some(end)).unwrap_err();
            assert!(
                matches!(err, ProcessingWindowError::EndNotAfterStart { .. }),
                "start={start} end={end}: {err}"
            );
            assert!(err.to_string().contains("window"), "{err}");
        }

        assert!(ProcessingWindow::until(0.0).is_err());
        assert!(ProcessingWindow::until(-5.0).is_err());
        assert!(ProcessingWindow::from_bounds(Some(5.0), Some(5.0)).is_err());
        assert!(ProcessingWindow::from_bounds(None, Some(0.0)).is_err());
    }

    #[test]
    fn resolves_full_start_only_end_only_and_bounded_windows() {
        let fps = 30.0;

        let full = ProcessingWindow::full().resolve(fps).unwrap();
        assert_eq!(full.start_frame(), 0);
        assert_eq!(full.frame_count(), None);
        assert_eq!(full.end_frame(), None);
        assert_eq!(full.audio_start_secs(), 0.0);
        assert_eq!(full.audio_duration_secs(), None);
        assert_eq!(full.audio_end_secs(), None);
        assert_eq!(
            full.audio_window_from_frame(full.start_frame(), fps)
                .unwrap(),
            ProcessingWindow::full()
        );

        let start_only = ProcessingWindow::from_start(2.0)
            .unwrap()
            .resolve(fps)
            .unwrap();
        assert_eq!(start_only.start_frame(), 60);
        assert_eq!(start_only.frame_count(), None);
        assert_eq!(start_only.end_frame(), None);
        assert_eq!(start_only.audio_start_secs(), 2.0);
        assert_eq!(
            start_only
                .audio_window_from_frame(start_only.start_frame(), fps)
                .unwrap(),
            ProcessingWindow::from_start(2.0).unwrap()
        );

        let end_only = ProcessingWindow::until(3.0).unwrap().resolve(fps).unwrap();
        assert_eq!(end_only.start_frame(), 0);
        assert_eq!(end_only.frame_count(), Some(90));
        assert_eq!(end_only.end_frame(), Some(90));
        assert_eq!(end_only.audio_start_secs(), 0.0);
        assert_eq!(end_only.audio_duration_secs(), Some(3.0));
        assert_eq!(end_only.audio_end_secs(), Some(3.0));
        assert_eq!(
            end_only
                .audio_window_from_frame(end_only.start_frame(), fps)
                .unwrap(),
            ProcessingWindow::until(3.0).unwrap()
        );

        let bounded = ProcessingWindow::new(1.0, Some(4.0))
            .unwrap()
            .resolve(fps)
            .unwrap();
        assert_eq!(bounded.start_frame(), 30);
        assert_eq!(bounded.frame_count(), Some(90));
        assert_eq!(bounded.end_frame(), Some(120));
        assert_eq!(bounded.audio_start_secs(), 1.0);
        assert_eq!(bounded.audio_duration_secs(), Some(3.0));
        assert_eq!(bounded.audio_end_secs(), Some(4.0));
        assert_eq!(
            bounded
                .audio_window_from_frame(bounded.start_frame(), fps)
                .unwrap(),
            ProcessingWindow::new(1.0, Some(4.0)).unwrap()
        );
        assert_eq!(
            ProcessingWindow::new(1.0, Some(4.0)).unwrap().to_string(),
            "[1.000s, 4.000s)"
        );
    }

    #[test]
    fn fractional_fps_and_fractional_start_keep_video_and_audio_locked() {
        for fps in [
            30_000.0 / 1001.0,
            60_000.0 / 1001.0,
            24_000.0 / 1001.0,
            25.0,
        ] {
            for (start, end) in [(0.051, Some(0.149)), (1.5, Some(4.5)), (12.345, None)] {
                let window = ProcessingWindow::new(start, end).unwrap();
                let resolved = window.resolve(fps).unwrap();

                // Audio origin must equal the exact presentation time of video's rounded start_frame.
                let video_start_secs = resolved.start_frame() as f64 / fps;
                assert_eq!(resolved.audio_start_secs(), video_start_secs);

                let audio = resolved
                    .audio_window_from_frame(resolved.start_frame(), fps)
                    .unwrap();
                assert_eq!(audio.start(), video_start_secs);

                if let Some(count) = resolved.frame_count() {
                    let expected_end_secs = (resolved.start_frame() + count) as f64 / fps;
                    assert_eq!(resolved.audio_end_secs(), Some(expected_end_secs));
                    assert_eq!(audio.end(), Some(expected_end_secs));
                    assert_eq!(resolved.audio_duration_secs(), Some(count as f64 / fps));
                } else {
                    assert_eq!(resolved.audio_end_secs(), None);
                    assert_eq!(audio.end(), None);
                }

                // Multi-camera sync skip shifts both audio start and end by exact frame periods.
                let sync_skip = 17u64;
                let shifted_audio = resolved
                    .audio_window_from_frame(resolved.start_frame() + sync_skip, fps)
                    .unwrap();
                assert_eq!(
                    shifted_audio.start(),
                    (resolved.start_frame() + sync_skip) as f64 / fps
                );
                if let Some(count) = resolved.frame_count() {
                    assert_eq!(
                        shifted_audio.end(),
                        Some((resolved.start_frame() + sync_skip + count) as f64 / fps)
                    );
                }
            }
        }
    }

    #[test]
    fn resolve_rejects_invalid_fps_empty_range_and_overflow() {
        let window = ProcessingWindow::new(1.0, Some(2.0)).unwrap();
        for bad_fps in [0.0, -30.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                window.resolve(bad_fps),
                Err(ProcessingWindowError::InvalidFps { .. })
            ));
        }

        // Shorter than half a frame at 30 fps (< 1/60 s = 0.0167 s) rounds to 0 frames.
        let tiny = ProcessingWindow::new(1.0, Some(1.005)).unwrap();
        assert!(matches!(
            tiny.resolve(30.0),
            Err(ProcessingWindowError::EmptyFrameRange { .. })
        ));

        let huge = ProcessingWindow::from_start(1e20).unwrap();
        assert!(matches!(
            huge.resolve(30.0),
            Err(ProcessingWindowError::FrameOverflow { .. })
        ));

        let valid = ProcessingWindow::new(0.0, Some(1.0))
            .unwrap()
            .resolve(30.0)
            .unwrap();
        assert!(matches!(
            valid.audio_window_from_frame(u64::MAX, 30.0),
            Err(ProcessingWindowError::FrameOverflow { .. })
        ));
        assert!(matches!(
            valid.audio_window_from_frame(0, 0.0),
            Err(ProcessingWindowError::InvalidFps { .. })
        ));

        // When camera 1 has a slightly different nominal fps (e.g. 30000/1001 vs 30.0),
        // the audio start uses camera 1's stream clock while duration uses the output clock.
        let one_hour = ProcessingWindow::new(3600.0, Some(3610.0))
            .unwrap()
            .resolve(30.0)
            .unwrap();
        let cam1_fps = 30_000.0 / 1001.0;
        let cam1_window = one_hour.audio_window_from_frame(107_892, cam1_fps).unwrap();
        assert!((cam1_window.start() - 107_892.0 / cam1_fps).abs() < 1e-9);
        assert!((cam1_window.duration().unwrap() - 10.0).abs() < 1e-9);
    }

    #[test]
    fn frame_limit_and_estimated_frames() {
        let fps = 30_000.0 / 1001.0;
        let bounded = ProcessingWindow::new(0.051, Some(0.149))
            .unwrap()
            .resolve(fps)
            .unwrap();
        assert_eq!(bounded.start_frame(), 2);
        assert_eq!(bounded.frame_count(), Some(3));
        assert_eq!(bounded.frame_limit(None), Some(3));
        assert_eq!(bounded.frame_limit(Some(10)), Some(3));
        assert_eq!(bounded.frame_limit(Some(2)), Some(2));
        assert_eq!(bounded.frame_limit(Some(0)), Some(0));
        assert_eq!(bounded.estimated_frames(48), 3);
        assert_eq!(bounded.estimated_frames(4), 2);
        assert_eq!(bounded.estimated_frames(1), 0);

        let open = ProcessingWindow::from_start(0.051)
            .unwrap()
            .resolve(fps)
            .unwrap();
        assert_eq!(open.frame_limit(None), None);
        assert_eq!(open.frame_limit(Some(5)), Some(5));
        assert_eq!(open.estimated_frames(48), 46);
    }
}
