//! One-call calibration from video files.
//!
//! Available when the `io` feature is enabled. Wraps the full
//! calibration pipeline with reco-io's FFmpeg-based I/O into a
//! single function call.
//!
//! For live/in-memory calibration (Jetson cameras, mobile streams),
//! use [`calibrate()`](crate::calibrate) directly with pre-extracted
//! frame pairs instead.
//!
//! ```ignore
//! use std::sync::atomic::AtomicBool;
//! use reco_calibrate::video::{calibrate_videos, CalibrateVideosOptions, FileInput};
//!
//! let interrupted = AtomicBool::new(false);
//! let result = calibrate_videos(
//!     &FileInput::single("left.mp4"),
//!     &FileInput::single("right.mp4"),
//!     CalibrateVideosOptions::default(),
//!     &mut |p| eprintln!("{}: {}", p.step, p.detail),
//!     &interrupted,
//! )?;
//! println!("Assessment: {:?}", result.assessment);
//! ```

use std::sync::atomic::{AtomicBool, Ordering};

use reco_core::calibration::{Calibration, FieldCorners, Lens};
use reco_core::projection::{RigPoint, SourcePoint};
pub use reco_io::FileInput;
use reco_io::ffmpeg::calibration_io::{self, CalibrationIoError, VideoProbe};

use crate::audio_sync::{self, DriftProbe};
use crate::error::CalibrateError;
use crate::field_corners::{FieldCornerConstraints, FramingOverride};
use crate::pipeline::{CalibrationPipeline, VideoInfo};
use crate::types::{CalibrationConfig, CalibrationProgress, CalibrationResult, CalibrationStep};

/// Sample rate for GCC-PHAT-β audio sync (Nyquist 8 kHz comfortably covers the 300–5000 Hz passband).
const AUDIO_SYNC_SAMPLE_RATE: u32 = 16_000;
const INITIAL_LOCK_WINDOW_SECS: f64 = 60.0;
const DRIFT_PROBE_WINDOW_SECS: f64 = 15.0;
const SHORT_WINDOW: f64 = 6.0;
const END_MARGIN_FRACTION: f64 = 0.05;

/// One source-camera coordinate supplied to [`calibrate_videos`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SourceCoord {
    /// Normalized `[0, 1]` texture coordinate.
    Normalized(SourcePoint),
    /// Full-resolution source pixel `(camera, [x, y])` converted via `[(x + 0.5) / w, (y + 0.5) / h]`.
    Pixel {
        /// Camera index (`0` = left, `1` = right).
        camera: usize,
        /// Pixel coordinates `[x, y]` in `[0, width) x [0, height)`.
        pixel: [f64; 2],
    },
}

impl SourceCoord {
    fn resolve(self, label: &str, source_dims: &[[u32; 2]]) -> Result<SourcePoint, CalibrateError> {
        match self {
            Self::Normalized(pt) => {
                crate::field_corners::validate_source_point(label, pt, source_dims.len())?;
                Ok(pt)
            }
            Self::Pixel { camera, pixel } => {
                crate::field_corners::pixel_to_source_point(label, camera, pixel, source_dims)
            }
        }
    }
}

/// One corner anchor supplied to [`calibrate_videos`] or [`refine_video_with_field_corners`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CornerCoord {
    /// Rig-space anchor ([`RigPoint::Source`] or off-texture [`RigPoint::Ray`]).
    Rig(RigPoint),
    /// Full-resolution source pixel `(camera, [x, y])` converted via `[(x + 0.5) / w, (y + 0.5) / h]`.
    Pixel {
        /// Camera index (`0` = left, `1` = right).
        camera: usize,
        /// Pixel coordinates `[x, y]` in `[0, width) x [0, height)`.
        pixel: [f64; 2],
    },
}

impl CornerCoord {
    fn resolve(self, label: &str, source_dims: &[[u32; 2]]) -> Result<RigPoint, CalibrateError> {
        match self {
            Self::Rig(pt) => {
                crate::field_corners::validate_rig_point(label, pt, source_dims.len())?;
                Ok(pt)
            }
            Self::Pixel { camera, pixel } => {
                crate::field_corners::pixel_to_source_point(label, camera, pixel, source_dims)
                    .map(RigPoint::Source)
            }
        }
    }
}

/// Optional field-corner coordinates for [`calibrate_videos`] and [`refine_video_with_field_corners`].
///
/// Corners are ordered `[far_left, far_right, near_right, near_left]` around any
/// visible axis-aligned rectangle on the field plane.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoFieldCorners {
    /// Four corners ordered `[far_left, far_right, near_right, near_left]`.
    pub corners: [CornerCoord; 4],
    /// Optional interior point along the far touchline (`far_left -> far_right`).
    pub far_mid: Option<SourceCoord>,
    /// Optional interior point along the near touchline (`near_left -> near_right`).
    pub near_mid: Option<SourceCoord>,
    /// Whether `corners` represent the full field perimeter (saved to `Calibration::field_corners`).
    pub is_full_field: bool,
}

impl VideoFieldCorners {
    fn resolve(&self, source_dims: &[[u32; 2]]) -> Result<FieldCornerConstraints, CalibrateError> {
        let names = ["far_left", "far_right", "near_right", "near_left"];
        let corners = [
            self.corners[0].resolve(names[0], source_dims)?,
            self.corners[1].resolve(names[1], source_dims)?,
            self.corners[2].resolve(names[2], source_dims)?,
            self.corners[3].resolve(names[3], source_dims)?,
        ];
        Ok(FieldCornerConstraints {
            corners: FieldCorners {
                corners,
                far_mid: self
                    .far_mid
                    .map(|c| c.resolve("far_mid", source_dims))
                    .transpose()?,
                near_mid: self
                    .near_mid
                    .map(|c| c.resolve("near_mid", source_dims))
                    .transpose()?,
            },
            is_full_field: self.is_full_field,
        })
    }
}

impl From<FieldCorners> for VideoFieldCorners {
    fn from(fc: FieldCorners) -> Self {
        Self {
            corners: fc.corners.map(CornerCoord::Rig),
            far_mid: fc.far_mid.map(SourceCoord::Normalized),
            near_mid: fc.near_mid.map(SourceCoord::Normalized),
            is_full_field: true,
        }
    }
}

impl From<FieldCornerConstraints> for VideoFieldCorners {
    fn from(fc: FieldCornerConstraints) -> Self {
        let mut v = Self::from(fc.corners);
        v.is_full_field = fc.is_full_field;
        v
    }
}

/// Options for [`refine_video_with_field_corners`].
#[derive(Debug, Clone, Default)]
pub struct RefineVideoOptions {
    /// Sampling config for extracting synchronized stereo verification/refinement frames.
    pub config: Option<CalibrationConfig>,
    /// Per-camera opt-in for seam-locked optical refinement alongside field-corner residuals.
    ///
    /// Optical refinement runs only when at least one camera is enabled and `field_corners`
    /// has at least one eligible on-sensor geometric residual; otherwise lenses and rig
    /// rotations stay untouched while extracted frames verify alignment against the leveled rig.
    pub refine_optics: [bool; 2],
    /// Optional manual framing overrides applied after field-corner leveling.
    pub framing_override: FramingOverride,
}

/// Options for [`calibrate_videos`]. Missing optics are estimated from footage.
/// A single supplied lens is preserved strictly; when both profiles are supplied,
/// a bounded per-camera `(fx, k1, cy)` trim pass may absorb unit-to-unit tolerance
/// when frame-0 photometric fit improves.
#[derive(Debug, Clone, Default)]
pub struct CalibrateVideosOptions {
    /// Sampling config. Uses [`CalibrationConfig::default()`] if `None`.
    pub config: Option<CalibrationConfig>,
    /// Supplied left camera optics; `None` estimates them from image overlap.
    pub left_params: Option<Lens>,
    /// Supplied right camera optics; `None` estimates them from image overlap.
    pub right_params: Option<Lens>,
    /// Manual sync offset in microseconds. Auto-detects via audio (or native gyro fallback) if `None`.
    pub sync_offset_us: Option<i64>,
    /// Optional field-corner constraints for automatic rig leveling and blind optical refinement.
    pub field_corners: Option<VideoFieldCorners>,
    /// Optional manual framing overrides applied after field-corner / IMU leveling.
    pub framing_override: FramingOverride,
}

/// Errors from [`calibrate_videos`]. `Clone + Send + Sync` so a
/// calibration worker can post the typed result back to the UI
/// thread through an mpsc channel without stringifying.
#[derive(Debug, Clone, thiserror::Error)]
pub enum CalibrateVideosError {
    /// Video I/O error (probe, decode, audio extraction).
    #[error("I/O: {0}")]
    Io(#[from] CalibrationIoError),

    /// Calibration error.
    #[error("calibration: {0}")]
    Calibrate(#[from] CalibrateError),

    /// No calibration frame pairs could be selected after synchronizing the clips.
    #[error("no overlapping calibration frames could be selected from the videos")]
    NoFrames,

    /// Neither audio nor IMU established an offset. Supply a matched pair to resume.
    #[error("Timing needs a check. Match an event in both cameras, then continue.")]
    TimingRequired,

    /// Operation was cancelled via the interrupted flag.
    #[error("calibration cancelled")]
    Cancelled,
}

const _: fn() = || {
    fn assert_clone_send_sync<T: Clone + Send + Sync + 'static>() {}
    assert_clone_send_sync::<CalibrateVideosError>();
    assert_clone_send_sync::<crate::error::CalibrateError>();
};

fn check_interrupted(interrupted: &AtomicBool) -> Result<(), CalibrateVideosError> {
    if interrupted.load(Ordering::Relaxed) {
        Err(CalibrateVideosError::Cancelled)
    } else {
        Ok(())
    }
}

enum AudioProbeError {
    Cancelled,
    Failed(String),
}

/// Probe one audio window pair (`left_start`, `right_start`, `duration_secs`) via GCC-PHAT-β.
///
/// Uses each extracted [`calibration_io::AudioWindow::start_secs`] (video-relative PTS of
/// sample 0) so nonzero audio-track start PTS, nonzero video-track start PTS, and seek
/// packet boundaries are accounted for exactly in the video timeline.
#[allow(clippy::too_many_arguments)]
fn probe_audio_window(
    left_probe: &VideoProbe,
    right_probe: &VideoProbe,
    left_start: f64,
    right_start: f64,
    duration_secs: f64,
    label: &str,
    interrupted: &AtomicBool,
    on_progress: &mut dyn FnMut(&CalibrationProgress),
) -> Result<DriftProbe, AudioProbeError> {
    let l0 = left_start.round().max(0.0);
    let r0 = right_start.round().max(0.0);
    if interrupted.load(Ordering::Relaxed) {
        return Err(AudioProbeError::Cancelled);
    }
    CalibrationProgress::emit(
        on_progress,
        CalibrationStep::AudioSync,
        format!("Extracting left audio ({label})"),
    );
    if interrupted.load(Ordering::Relaxed) {
        return Err(AudioProbeError::Cancelled);
    }
    let left = left_probe
        .extract_audio_window(l0, duration_secs, AUDIO_SYNC_SAMPLE_RATE)
        .map_err(|e| AudioProbeError::Failed(format!("left audio window @{l0:.0}s: {e}")))?;

    if interrupted.load(Ordering::Relaxed) {
        return Err(AudioProbeError::Cancelled);
    }
    CalibrationProgress::emit(
        on_progress,
        CalibrationStep::AudioSync,
        format!("Extracting right audio ({label})"),
    );
    if interrupted.load(Ordering::Relaxed) {
        return Err(AudioProbeError::Cancelled);
    }
    let right = right_probe
        .extract_audio_window(r0, duration_secs, AUDIO_SYNC_SAMPLE_RATE)
        .map_err(|e| AudioProbeError::Failed(format!("right audio window @{r0:.0}s: {e}")))?;

    if interrupted.load(Ordering::Relaxed) {
        return Err(AudioProbeError::Cancelled);
    }
    CalibrationProgress::emit(
        on_progress,
        CalibrationStep::AudioSync,
        format!("Correlating audio ({label})"),
    );
    if interrupted.load(Ordering::Relaxed) {
        return Err(AudioProbeError::Cancelled);
    }
    let res = audio_sync::estimate_audio_offset_i16(
        &left.samples,
        &right.samples,
        AUDIO_SYNC_SAMPLE_RATE,
    )
    .map_err(|e| AudioProbeError::Failed(format!("GCC-PHAT @{l0:.0}s/{r0:.0}s: {e}")))?;
    let sr = f64::from(AUDIO_SYNC_SAMPLE_RATE);
    let left_dur_s = left.samples.len() as f64 / sr;
    let right_dur_s = right.samples.len() as f64 / sr;
    let ov_left_start = left.start_secs + (-res.offset_secs).max(0.0);
    let ov_left_end =
        (left.start_secs + left_dur_s).min(left.start_secs + right_dur_s - res.offset_secs);
    Ok(DriftProbe {
        // Exact midpoint of the overlapping region in the left recording's video timeline.
        time_secs: 0.5 * (ov_left_start + ov_left_end),
        offset_secs: (right.start_secs - left.start_secs) + res.offset_secs,
        confidence: res.confidence,
    })
}

/// Primary audio sync:
/// 1. Locks the global offset on a wide window (up to 60 s, detecting offsets up to ±58 s
///    without being fooled by unaligned 15 s windows or camera electrical combs).
/// 2. On longer shared overlaps, check the end and midpoint with pre-aligned
///    15 s windows. Use the quarter points to fill gaps or resolve conflicts,
///    or a shorter independent window when a full probe will not fit.
fn sync_from_audio(
    pipeline: &mut CalibrationPipeline,
    left_probe: &VideoProbe,
    right_probe: &VideoProbe,
    interrupted: &AtomicBool,
    on_progress: &mut dyn FnMut(&CalibrationProgress),
) -> Result<(), CalibrateVideosError> {
    let left_dur = pipeline.left_duration_secs();
    let right_dur = pipeline.right_duration_secs();
    let dur = left_dur.min(right_dur);
    let rates = [left_probe.fps_rational, right_probe.fps_rational];

    // Step 1: Wide initial lock (up to 60 s).
    check_interrupted(interrupted)?;
    let init_win = dur.clamp(1.0, INITIAL_LOCK_WINDOW_SECS);
    let first_probe = match probe_audio_window(
        left_probe,
        right_probe,
        0.0,
        0.0,
        init_win,
        "initial sync",
        interrupted,
        on_progress,
    ) {
        Ok(p) => p,
        Err(AudioProbeError::Cancelled) => return Err(CalibrateVideosError::Cancelled),
        Err(AudioProbeError::Failed(first_err))
            if dur > INITIAL_LOCK_WINDOW_SECS + DRIFT_PROBE_WINDOW_SECS =>
        {
            log::debug!("Initial 0..{init_win:.0}s audio probe skipped: {first_err}");
            check_interrupted(interrupted)?;
            let retry_start = (0.25 * dur).min(dur - INITIAL_LOCK_WINDOW_SECS).max(0.0);
            match probe_audio_window(
                left_probe,
                right_probe,
                retry_start,
                retry_start,
                INITIAL_LOCK_WINDOW_SECS,
                "retry sync",
                interrupted,
                on_progress,
            ) {
                Ok(p) => p,
                Err(AudioProbeError::Cancelled) => return Err(CalibrateVideosError::Cancelled),
                Err(AudioProbeError::Failed(e)) => {
                    log::warn!("Audio sync failed: {e}");
                    return Err(CalibrateVideosError::TimingRequired);
                }
            }
        }
        Err(AudioProbeError::Failed(e)) => {
            log::warn!("Audio sync failed: {e}");
            return Err(CalibrateVideosError::TimingRequired);
        }
    };

    // Step 2: Pre-align each drift window using the initial offset.
    let coarse_offset = first_probe.offset_secs;
    let ov_start = (-coarse_offset).max(0.0);
    let ov_end = left_dur.min(right_dur - coarse_offset);
    let common_dur = ov_end - ov_start;
    let late_l = (ov_end - DRIFT_PROBE_WINDOW_SECS - END_MARGIN_FRACTION * common_dur).floor();
    let drift_probe = |left: f64, duration: f64, label: &str| {
        let right = (left + coarse_offset).round();
        if left < 0.0 || right < 0.0 || left + duration > left_dur || right + duration > right_dur {
            return Ok(None);
        }
        match probe_audio_window(
            left_probe,
            right_probe,
            left,
            right,
            duration,
            label,
            interrupted,
            on_progress,
        ) {
            Ok(probe) => Ok(Some(probe)),
            Err(AudioProbeError::Cancelled) => Err(CalibrateVideosError::Cancelled),
            Err(AudioProbeError::Failed(e)) => {
                log::debug!("Skipping {label}: {e}");
                Ok(None)
            }
        }
    };

    let est = resolve_audio_clock_for_rates(first_probe, late_l, rates, drift_probe)?;
    pipeline.apply_audio_sync(est);
    Ok(())
}

type ProbeResult = Result<Option<DriftProbe>, CalibrateVideosError>;

fn initial_drift_probe(
    first: DriftProbe,
    read: &mut impl FnMut(f64, f64, &str) -> ProbeResult,
) -> ProbeResult {
    let left = (-first.offset_secs).max(0.0).round();
    read(left, DRIFT_PROBE_WINDOW_SECS, "initial drift check")
}

// A single packet step leaves at least one flat interval.
fn progressing(probes: &[DriftProbe]) -> bool {
    let direction = (probes[1].offset_secs - probes[0].offset_secs).signum();
    probes.windows(2).all(|pair| {
        (pair[1].offset_secs - pair[0].offset_secs) * direction > audio_sync::INTERVAL_JITTER_SECS
    })
}

// Replace the interior windows as a group. The short check can overlap
// either one, so only the endpoints may corroborate it.
fn retry_short_clock(
    first: DriftProbe,
    mid_l: f64,
    end_l: f64,
    end: DriftProbe,
    read: &mut impl FnMut(f64, f64, &str) -> ProbeResult,
) -> Result<Option<audio_sync::ClockSyncEstimate>, CalibrateVideosError> {
    // Undo the overlap midpoint adjustment to clear the wide lock on both timelines.
    let left =
        (first.time_secs + (INITIAL_LOCK_WINDOW_SECS + first.offset_secs.abs()) / 2.0).round();
    if left + SHORT_WINDOW <= end_l
        && let Some(check) = read(left, SHORT_WINDOW, "short drift check")?
    {
        if let Ok(est) = audio_sync::fit_clock_drift(&[first, end, check])
            && est.drift_ppm != 0.0
        {
            return Ok(Some(est));
        }
        // On the shortest clips the late peak can smear too. Use two
        // disjoint short checks and a narrower start to clear the midpoint.
        if mid_l + SHORT_WINDOW <= left
            && let Some(mid) = read(mid_l, SHORT_WINDOW, "short midpoint drift check")?
            && let Some(start) = initial_drift_probe(first, read)?
            && let Ok(est) = audio_sync::confirm_later_clock(&[start, mid, check])
            && est.drift_ppm != 0.0
        {
            return Ok(Some(est));
        }
    }
    Ok(None)
}

fn scheduled_start_pair(
    est: &audio_sync::ClockSyncEstimate,
    rates: [(u32, u32); 2],
) -> Option<(u64, u64)> {
    let sync = reco_core::calibration::FrameSync::with_offset_us(est.aligned_offset_us()).ok()?;
    let sched = reco_core::calibration::PairingSchedule::new(&rates, sync).ok()?;
    Some((sched.camera_frame(0, 0)?, sched.camera_frame(1, 0)?))
}

#[cfg(test)]
fn resolve_audio_clock(
    first_probe: DriftProbe,
    late_l: f64,
    fps: f64,
    drift_probe: impl FnMut(f64, f64, &str) -> ProbeResult,
) -> Result<audio_sync::ClockSyncEstimate, CalibrateVideosError> {
    let rate = if (fps - 30_000.0 / 1001.0).abs() < 1e-9 {
        (30_000, 1001)
    } else if (fps - 60_000.0 / 1001.0).abs() < 1e-9 {
        (60_000, 1001)
    } else {
        ((fps * 1000.0).round().max(1.0) as u32, 1000)
    };
    resolve_audio_clock_for_rates(first_probe, late_l, [rate, rate], drift_probe)
}

fn resolve_audio_clock_for_rates(
    first_probe: DriftProbe,
    late_l: f64,
    rates: [(u32, u32); 2],
    mut drift_probe: impl FnMut(f64, f64, &str) -> ProbeResult,
) -> Result<audio_sync::ClockSyncEstimate, CalibrateVideosError> {
    let fps = (f64::from(rates[0].0) / f64::from(rates[0].1))
        .max(f64::from(rates[1].0) / f64::from(rates[1].1));
    let mid_l = (0.5 * (first_probe.time_secs + late_l)).round();
    let mut probes = Vec::with_capacity(5);
    probes.push(first_probe);
    let fit = |probes: &[DriftProbe]| {
        let est = audio_sync::fit_clock_drift(probes)?;
        // A retry well into the recording measures offset(t), not offset(0).
        // Two probes define a line but cannot verify it. Require a third if
        // extrapolating that line to the end would move sync by half a frame.
        if (probes.len() == 1 && first_probe.time_secs > INITIAL_LOCK_WINDOW_SECS)
            || (probes.len() == 2 && est.drift_ppm.abs() * 1e-6 * late_l > 0.5 / fps)
        {
            return Err(audio_sync::SyncError::Ambiguous);
        }
        Ok(est)
    };

    let first_end = first_probe.time_secs + INITIAL_LOCK_WINDOW_SECS / 2.0;
    if late_l < first_probe.time_secs + 40.0 {
        // A retry can leave room for independent confirmation but not a
        // full midpoint. The overlap midpoint shifts with camera order.
        if first_probe.time_secs > INITIAL_LOCK_WINDOW_SECS && late_l >= first_end {
            probes.extend(drift_probe(
                late_l,
                DRIFT_PROBE_WINDOW_SECS,
                "late drift check",
            )?);
            if first_end.ceil() + SHORT_WINDOW <= late_l {
                probes.extend(drift_probe(
                    first_end.ceil(),
                    SHORT_WINDOW,
                    "short drift check",
                )?);
            }
        }
    } else {
        // A displaced endpoint can cancel real drift even at high confidence.
        let late = drift_probe(late_l, DRIFT_PROBE_WINDOW_SECS, "late drift check")?;
        probes.extend(late);
        let mid = drift_probe(mid_l, DRIFT_PROBE_WINDOW_SECS, "midpoint drift check")?;
        probes.extend(mid);

        // Replace a missing probe before breaking a tie. If the end is
        // muted, prefer the earlier gap. Never count the same audio twice.
        let early = (0.5 * (first_probe.time_secs + mid_l - DRIFT_PROBE_WINDOW_SECS / 2.0)).round();
        let last = (0.5 * (mid_l + late_l)).round();
        let gaps = if late.is_none() {
            [early, last]
        } else {
            [last, early]
        };
        let primary_count = probes.len();
        let mut early_attempted = false;
        for left in gaps {
            if probes.len() == 4 {
                break;
            }
            // A displaced midpoint can suppress a slope even when the measured
            // endpoints move less than half a frame. Check the remaining gap.
            if probes.len() >= 3
                && let Ok(est) = fit(&probes)
                && est.drift_ppm != 0.0
            {
                // An overlapping midpoint and wide lock can bias the extrapolated
                // intercept. Prefer a separate lock at the start of shared audio.
                if mid_l < first_end
                    && let Some(start) = initial_drift_probe(first_probe, &mut drift_probe)?
                    && let Ok(refined) = fit(&[start, probes[1], probes[2]])
                    && refined.drift_ppm != 0.0
                {
                    return Ok(refined);
                }
                return Ok(est);
            }
            if left >= first_end
                && (left - mid_l).abs() >= DRIFT_PROBE_WINDOW_SECS
                && late_l - left >= DRIFT_PROBE_WINDOW_SECS
            {
                early_attempted |= left == early;
                probes.extend(drift_probe(
                    left,
                    DRIFT_PROBE_WINDOW_SECS,
                    "drift tie-breaker",
                )?);
            }
        }
        // Project the measured changes before a two-probe fit can suppress
        // the slope. Either primary window can supply the second measurement.
        let gap_start = mid_l + DRIFT_PROBE_WINDOW_SECS;
        let full_replacement = probes.len() > primary_count;
        let change = |p: DriftProbe| (p.offset_secs - first_probe.offset_secs).abs();
        // Bound the overlap including the end margin and whole-second seek rounding.
        let span = (late_l + DRIFT_PROBE_WINDOW_SECS + 1.0) / (1.0 - END_MARGIN_FRACTION);
        let consequential =
            |p: DriftProbe| change(p) * span > (p.time_secs - first_probe.time_secs) * 0.5 / fps;
        if !full_replacement
            && (primary_count == 3 || gap_start + SHORT_WINDOW <= late_l)
            && probes[1..].iter().copied().any(consequential)
        {
            // Leave a second of margin for whole-second seek rounding when possible.
            let left = (late_l - SHORT_WINDOW - 1.0).max(gap_start);
            let check = if left + SHORT_WINDOW <= late_l {
                drift_probe(left, SHORT_WINDOW, "short drift check")?
            } else {
                None
            };
            let Some(check) = check else {
                if let Some(end) = late {
                    return retry_short_clock(first_probe, mid_l, late_l, end, &mut drift_probe)?
                        .ok_or(CalibrateVideosError::TimingRequired);
                }
                return fit(&probes).map_err(|_| CalibrateVideosError::TimingRequired);
            };
            // A step can land on either side of the short window.
            // A flat first interval alone cannot distinguish it from drift.
            if let (Some(mid), Some(late)) = (mid, late)
                && change(mid) <= audio_sync::INTERVAL_JITTER_SECS
                && change(check).min((check.offset_secs - late.offset_secs).abs())
                    <= audio_sync::INTERVAL_JITTER_SECS
                && let Ok(est) = fit(&probes)
            {
                return Ok(est);
            }
            probes.push(check);
        }
        if probes.len() >= 3 {
            // Any missing window can put the first quarter in the fit.
            // Bisect the remaining gap instead of sampling it twice.
            let next = if early_attempted { early } else { mid_l };
            let left = if early_attempted || early < first_end {
                ((first_end + next - DRIFT_PROBE_WINDOW_SECS) * 0.5).round()
            } else {
                early
            };
            let early_fits = left >= first_end && next - left >= DRIFT_PROBE_WINDOW_SECS;
            let result = fit(&probes);
            let later = match result {
                Ok(est) if early_fits || est.drift_ppm != 0.0 => return Ok(est),
                Err(audio_sync::SyncError::UnconfirmedStart(est)) => Some(est),
                _ => None,
            };
            if !early_fits {
                if let Some(tail) = later {
                    // A stationary tail can independently confirm the same scheduled starting frames.
                    if tail.drift_ppm == 0.0 {
                        return fit(&probes[..1])
                            .ok()
                            .filter(|start| {
                                scheduled_start_pair(&tail, rates)
                                    .zip(scheduled_start_pair(start, rates))
                                    .is_some_and(|(t, s)| t == s)
                            })
                            .ok_or(CalibrateVideosError::TimingRequired);
                    }
                    if let Some(start) = initial_drift_probe(first_probe, &mut drift_probe)? {
                        probes[0] = start;
                        if let Ok(est) = audio_sync::confirm_later_clock(&probes) {
                            return Ok(est);
                        }
                    }
                }
                // A smeared midpoint can flatten a moving clock. Only override
                // a constant if both interior probes progress toward the end.
                let endpoint = match (late, probes.as_slice()) {
                    (Some(end), _) => Some((late_l, end)),
                    (None, [_, _, end]) if full_replacement && !early_attempted => {
                        Some((last, *end))
                    }
                    _ => None,
                };
                if let Some((end_l, end)) = endpoint
                    && consequential(end)
                {
                    let retry = match probes.as_slice() {
                        [_, _, _] if mid.is_none() && full_replacement && !early_attempted => {
                            Some(gap_start + 1.0)
                        }
                        &[first, end, mid, quarter] if progressing(&[first, mid, quarter, end]) => {
                            Some(mid_l)
                        }
                        _ => None,
                    };
                    if let Some(left) = retry
                        && left >= first_end
                        && left + SHORT_WINDOW <= end_l
                        && let Some(check) = drift_probe(left, SHORT_WINDOW, "short drift check")?
                        && let Ok(est) = fit(&[first_probe, end, check])
                        && (est.drift_ppm != 0.0 || (result.is_err() && mid.is_none()))
                    {
                        return Ok(est);
                    }
                    if (result.is_err() || (mid.is_none() && !full_replacement))
                        && let Some(est) =
                            retry_short_clock(first_probe, mid_l, end_l, end, &mut drift_probe)?
                    {
                        return Ok(est);
                    }
                }
                return result.map_err(|_| CalibrateVideosError::TimingRequired);
            }
            let probe = match drift_probe(left, DRIFT_PROBE_WINDOW_SECS, "early drift check")? {
                Some(probe) => Some(probe),
                None => drift_probe(left, SHORT_WINDOW, "short early drift check")?,
            }
            .filter(|check| probes.iter().all(|p| p.time_secs != check.time_secs))
            .ok_or(CalibrateVideosError::TimingRequired)?;
            probes.push(probe);
            let change = probe.offset_secs - first_probe.offset_secs;
            let confirm = |probes: &[DriftProbe]| {
                let result = fit(probes);
                if later.is_none() {
                    return result;
                }
                // A drifting clock can cross a displaced initial offset at
                // the early window. Check the later probes independently.
                audio_sync::confirm_later_clock(&probes[1..]).or_else(|_| match result {
                    Ok(est)
                        if change.abs() > audio_sync::INTERVAL_JITTER_SECS
                            && change * est.drift_ppm > 0.0 =>
                    {
                        Ok(est)
                    }
                    _ => Err(audio_sync::SyncError::Ambiguous),
                })
            };
            // The early check can expose a displaced start for the first time.
            // Prefer a measured start to extrapolating from the later probes.
            let tail = match confirm(&probes) {
                Ok(est) => return Ok(est),
                Err(audio_sync::SyncError::UnconfirmedStart(_)) => {
                    audio_sync::confirm_later_clock(&probes[1..]).ok()
                }
                Err(_) => None,
            };
            if tail.is_none()
                && full_replacement
                && !early_attempted
                && change.abs() > audio_sync::INTERVAL_JITTER_SECS
                && let Some(short) = drift_probe(last, SHORT_WINDOW, "short drift tie-breaker")?
            {
                let quarter = std::mem::replace(&mut probes[primary_count], short);
                if let Ok(est) = confirm(&probes) {
                    return Ok(est);
                }
                probes[primary_count] = quarter;
            }
            // Only replace the start and midpoint if every interval moves in
            // the same direction. Never count overlapping replacements twice.
            if primary_count == 3
                && let &[first, end, mid, quarter, early] = probes.as_slice()
                && progressing(&[first, early, mid, quarter, end])
                && let Some(start) = initial_drift_probe(first, &mut drift_probe)?
                && let Some(short) = drift_probe(mid_l, SHORT_WINDOW, "short midpoint drift check")?
                && let Ok(est) =
                    audio_sync::confirm_later_clock(&[start, end, short, quarter, early])
                        .or_else(|_| audio_sync::confirm_later_clock(&[start, end, short]))
                && est.drift_ppm != 0.0
            {
                return Ok(est);
            }
            if let Some(est) = tail {
                return Ok(est);
            }
            if later.is_none() || change.abs() > 0.5 / fps {
                return Err(CalibrateVideosError::TimingRequired);
            }
            probes.truncate(1);
        }
    }
    fit(&probes).map_err(|e| {
        log::warn!(
            "Audio sync failed across {} valid probe(s): {e}",
            probes.len()
        );
        CalibrateVideosError::TimingRequired
    })
}

fn probe_video_pair(
    left_video: &FileInput,
    right_video: &FileInput,
    on_progress: &mut dyn FnMut(&CalibrationProgress),
    interrupted: &AtomicBool,
) -> Result<(VideoProbe, VideoProbe), CalibrateVideosError> {
    check_interrupted(interrupted)?;
    CalibrationProgress::emit(
        on_progress,
        CalibrationStep::Probing,
        "Probing left video metadata",
    );
    check_interrupted(interrupted)?;
    let left_probe = calibration_io::probe_video(left_video)?;

    check_interrupted(interrupted)?;
    CalibrationProgress::emit(
        on_progress,
        CalibrationStep::Probing,
        "Probing right video metadata",
    );
    check_interrupted(interrupted)?;
    let right_probe = calibration_io::probe_video(right_video)?;
    Ok((left_probe, right_probe))
}

fn extract_luma_pairs(
    left_probe: &VideoProbe,
    right_probe: &VideoProbe,
    left_indices: &[u64],
    right_indices: &[u64],
    on_progress: &mut dyn FnMut(&CalibrationProgress),
    interrupted: &AtomicBool,
) -> Result<Vec<(crate::LumaFrame, crate::LumaFrame)>, CalibrateVideosError> {
    let left_frames = left_probe.extract_luma_frames(
        left_indices,
        crate::direct::ANALYSIS_SIDE,
        |done, total| {
            CalibrationProgress::emit(
                on_progress,
                CalibrationStep::ExtractingFrames,
                format!("Extracting left camera frames ({done}/{total})"),
            );
        },
    )?;
    check_interrupted(interrupted)?;
    let right_frames = right_probe.extract_luma_frames(
        right_indices,
        crate::direct::ANALYSIS_SIDE,
        |done, total| {
            CalibrationProgress::emit(
                on_progress,
                CalibrationStep::ExtractingFrames,
                format!("Extracting right camera frames ({done}/{total})"),
            );
        },
    )?;
    let luma_from_image = |img: calibration_io::LumaImage| crate::LumaFrame {
        y: img.y,
        width: img.width,
        height: img.height,
        timestamp_us: img.timestamp_us,
    };
    Ok(left_frames
        .into_iter()
        .map(luma_from_image)
        .zip(right_frames.into_iter().map(luma_from_image))
        .collect())
}

/// Calibrate two single-file or multi-segment video inputs with a single function call.
///
/// Handles the full workflow: per-segment video probing, optional supplied optics,
/// decoupled chapter-aware IMU gravity extraction, temporal sync across chapter chains
/// (audio GCC-PHAT-β primary, native gyro fallback), frame extraction, and native alignment.
pub fn calibrate_videos(
    left_video: &FileInput,
    right_video: &FileInput,
    options: CalibrateVideosOptions,
    on_progress: &mut dyn FnMut(&CalibrationProgress),
    interrupted: &AtomicBool,
) -> Result<CalibrationResult, CalibrateVideosError> {
    reco_io::init();

    let config = options.config.unwrap_or_default();
    config.validate()?;
    options.framing_override.validate()?;
    if let Some(offset_us) = options.sync_offset_us {
        reco_core::calibration::FrameSync::with_offset_us(offset_us)
            .map_err(|e| CalibrateError::InvalidConfig(e.to_string()))?;
    }

    let (left_probe, right_probe) =
        probe_video_pair(left_video, right_video, on_progress, interrupted)?;
    let left_info = VideoInfo::from_probe(&left_probe);
    let right_info = VideoInfo::from_probe(&right_probe);

    let source_dims = [
        [left_probe.width, left_probe.height],
        [right_probe.width, right_probe.height],
    ];
    let resolved_field_corners = options
        .field_corners
        .as_ref()
        .map(|fc| fc.resolve(&source_dims))
        .transpose()?;

    let mut pipeline = CalibrationPipeline::new(left_info, right_info, config)?;
    pipeline.set_profiles(options.left_params, options.right_params);
    pipeline.set_field_corners(resolved_field_corners);
    pipeline.set_framing_override(options.framing_override);

    // Always extract IMU gravity (accel/quaternions) regardless of whether sync_offset_us
    // is manually supplied or audio sync succeeds.
    check_interrupted(interrupted)?;
    pipeline.extract_imu(interrupted, on_progress);
    check_interrupted(interrupted)?;

    if let Some(offset_us) = options.sync_offset_us {
        CalibrationProgress::emit(
            on_progress,
            CalibrationStep::AudioSync,
            format!(
                "Using manual sync offset ({:+.3} ms)",
                offset_us as f64 / 1000.0
            ),
        );
        check_interrupted(interrupted)?;
        pipeline.set_sync_offset_us(offset_us);
    } else {
        match sync_from_audio(
            &mut pipeline,
            &left_probe,
            &right_probe,
            interrupted,
            on_progress,
        ) {
            Ok(()) => {}
            Err(CalibrateVideosError::Cancelled) => return Err(CalibrateVideosError::Cancelled),
            Err(audio_err) => {
                check_interrupted(interrupted)?;
                if let Some(offset_us) = pipeline.apply_gyro_sync_fallback(interrupted, on_progress)
                {
                    let offset_ms = offset_us as f64 / 1000.0;
                    log::info!(
                        "Audio sync unavailable; fell back to native IMU gyro sync ({offset_ms:+.3} ms)"
                    );
                    CalibrationProgress::emit(
                        on_progress,
                        CalibrationStep::AudioSync,
                        format!("Synchronized via IMU gyro fallback ({offset_ms:+.3} ms)"),
                    );
                } else {
                    check_interrupted(interrupted)?;
                    return Err(audio_err);
                }
            }
        }
    }

    check_interrupted(interrupted)?;
    let (left_indices, right_indices) = pipeline.frame_indices();
    if left_indices.is_empty() {
        return Err(CalibrateVideosError::NoFrames);
    }
    CalibrationProgress::emit(
        on_progress,
        CalibrationStep::ExtractingFrames,
        format!("Extracting {} frame pairs", left_indices.len()),
    );
    check_interrupted(interrupted)?;
    let offset_us = pipeline
        .sync_offset_us()
        .ok_or(CalibrateVideosError::TimingRequired)?;
    log::info!(
        "extracting {} frames (left: {:.3} fps, right: {:.3} fps, output: {:.3} fps, sync_offset_us: {offset_us} ({:+.3} ms), sync_drift_ppm: {:+.2})",
        left_indices.len(),
        left_probe.fps,
        right_probe.fps,
        pipeline.output_fps(),
        offset_us as f64 / 1000.0,
        pipeline.sync_drift_ppm(),
    );

    let frame_pairs = extract_luma_pairs(
        &left_probe,
        &right_probe,
        &left_indices,
        &right_indices,
        on_progress,
        interrupted,
    )?;

    check_interrupted(interrupted)?;
    CalibrationProgress::emit(
        on_progress,
        CalibrationStep::Optimizing,
        "Fitting and verifying image alignment",
    );
    check_interrupted(interrupted)?;
    let mut result = match pipeline.calibrate(interrupted, &frame_pairs, on_progress) {
        Ok(result) => result,
        Err(_) if interrupted.load(Ordering::Relaxed) => {
            return Err(CalibrateVideosError::Cancelled);
        }
        Err(err) => return Err(CalibrateVideosError::Calibrate(err)),
    };
    let analysis_dims = [
        [frame_pairs[0].0.width, frame_pairs[0].0.height],
        [frame_pairs[0].1.width, frame_pairs[0].1.height],
    ];
    rescale_calibration_to_sources(&mut result.calibration, analysis_dims, source_dims)
        .map_err(|e| CalibrateVideosError::Calibrate(CalibrateError::Alignment(e)))?;
    Ok(result)
}

/// Refine an existing validated two-camera [`Calibration`] with field-corner constraints on stereo videos.
///
/// Reuses the existing calibration's `sync_offset_us` and `sync_drift_ppm` (skipping audio/IMU
/// synchronization, coarse overlap discovery, and coarse TRF fitting). Extracts synchronized
/// frame pairs both to refine optics when `options.refine_optics` is enabled with active
/// on-sensor residuals and to produce real independent overlap verification evidence in the
/// returned [`CalibrationResult`].
pub fn refine_video_with_field_corners(
    existing: &Calibration,
    left_video: &FileInput,
    right_video: &FileInput,
    field_corners: &VideoFieldCorners,
    options: RefineVideoOptions,
    on_progress: &mut dyn FnMut(&CalibrationProgress),
    interrupted: &AtomicBool,
) -> Result<CalibrationResult, CalibrateVideosError> {
    reco_io::init();

    let config = options.config.unwrap_or_default();
    config.validate()?;
    options.framing_override.validate()?;
    existing
        .validate()
        .map_err(|e| CalibrateError::InvalidConfig(e.to_string()))?;
    if existing.lenses.len() != 2
        || existing
            .projection
            .camera_rig()
            .is_none_or(|r| r.cameras.len() != 2)
    {
        return Err(CalibrateVideosError::Calibrate(
            CalibrateError::InvalidConfig(
                "field-corner refinement requires a two-camera CameraRig calibration; \
                 use level_framing_from_field_corners for framing-only or non-stereo updates"
                    .into(),
            ),
        ));
    }
    let (left_probe, right_probe) =
        probe_video_pair(left_video, right_video, on_progress, interrupted)?;

    let source_dims = [
        [left_probe.width, left_probe.height],
        [right_probe.width, right_probe.height],
    ];
    let resolved = field_corners.resolve(&source_dims)?;

    let sync = existing
        .frame_sync()
        .map_err(|e| CalibrateError::InvalidConfig(e.to_string()))?;
    let schedule = reco_core::calibration::PairingSchedule::new(
        &[left_probe.fps_rational, right_probe.fps_rational],
        sync,
    )
    .map_err(|e| CalibrateError::InvalidConfig(e.to_string()))?;
    let total = schedule.aligned_frame_count(&[left_probe.total_frames, right_probe.total_frames]);
    let output_fps = schedule.output_fps().unwrap_or(left_probe.fps);
    let base_indices = crate::sampling::select_frame_indices(
        total,
        output_fps,
        config.num_frames,
        config.skip_start_secs,
        config.skip_end_secs,
    );
    let (left_indices, right_indices): (Vec<u64>, Vec<u64>) = base_indices
        .into_iter()
        .filter_map(|index| {
            Some((
                schedule.camera_frame(0, index)?,
                schedule.camera_frame(1, index)?,
            ))
        })
        .unzip();
    if left_indices.is_empty() {
        return Err(CalibrateVideosError::NoFrames);
    }

    CalibrationProgress::emit(
        on_progress,
        CalibrationStep::ExtractingFrames,
        format!("Extracting {} frame pairs", left_indices.len()),
    );
    check_interrupted(interrupted)?;
    let frame_pairs = extract_luma_pairs(
        &left_probe,
        &right_probe,
        &left_indices,
        &right_indices,
        on_progress,
        interrupted,
    )?;

    check_interrupted(interrupted)?;
    CalibrationProgress::emit(
        on_progress,
        CalibrationStep::Optimizing,
        "Refining calibration with field-corner constraints",
    );
    match crate::direct::refine_with_field_corners_with_progress(
        existing,
        &frame_pairs,
        &resolved,
        options.refine_optics,
        options.framing_override,
        interrupted,
        &mut |detail| CalibrationProgress::emit(on_progress, CalibrationStep::Optimizing, detail),
    ) {
        Ok(result) => Ok(result),
        Err(_) if interrupted.load(Ordering::Relaxed) => Err(CalibrateVideosError::Cancelled),
        Err(err) => Err(CalibrateVideosError::Calibrate(err)),
    }
}

/// Target calibration lens dimensions for a probed video stream.
///
/// Preserves exact source dimensions up to [`reco_core::calibration::MAX_DIM`]
/// and scales proportionally to fit within `MAX_DIM` for ultra-high-resolution
/// (>8K) sources so the saved calibration remains valid and aspect-preserving.
fn target_lens_dimensions(width: u32, height: u32) -> [u32; 2] {
    let max_dim = reco_core::calibration::MAX_DIM;
    let largest = width.max(height);
    if largest <= max_dim {
        return [width, height];
    }
    let largest64 = u64::from(largest);
    let max64 = u64::from(max_dim);
    [
        ((u64::from(width) * max64 + largest64 / 2) / largest64).max(1) as u32,
        ((u64::from(height) * max64 + largest64 / 2) / largest64).max(1) as u32,
    ]
}

fn rescale_calibration_to_sources(
    calibration: &mut reco_core::calibration::Calibration,
    analysis_dims: [[u32; 2]; 2],
    source_dims: [[u32; 2]; 2],
) -> Result<(), String> {
    let mut changed = false;
    for (idx, lens) in calibration.lenses.iter_mut().enumerate().take(2) {
        let [aw, ah] = analysis_dims[idx];
        let [tw, th] = target_lens_dimensions(source_dims[idx][0], source_dims[idx][1]);
        if lens.width == aw && lens.height == ah && [tw, th] != [aw, ah] {
            *lens = lens.rescaled(tw, th).map_err(|e| e.to_string())?;
            changed = true;
        }
    }
    if changed {
        calibration.validate().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    struct TestDir(std::path::PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "reco-cal-video-{label}-{}-{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_prng_wav(path: &Path, sample_rate: u32, duration_secs: usize, mut seed: u32) {
        let num_samples = sample_rate as usize * duration_secs;
        let data_bytes = (num_samples * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&1u16.to_le_bytes()); // mono
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for _ in 0..num_samples {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let s = ((seed >> 16) as i16) / 2;
            buf.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(path, buf).expect("write wav");
    }

    fn clock_probe(time_secs: f64, ppm: f64) -> DriftProbe {
        DriftProbe {
            time_secs,
            offset_secs: -1.0 + time_secs * ppm * 1e-6,
            confidence: 20.0,
        }
    }

    #[test]
    fn early_window_distinguishes_a_persistent_step_from_a_displaced_start() {
        let start = DriftProbe {
            time_secs: 29.0,
            offset_secs: 2.225,
            confidence: 100.0,
        };
        for step_at in [75.0, 250.0] {
            let mut starts = Vec::new();
            let est = resolve_audio_clock(start, 489.0, 30.0, |left, _, _| {
                starts.push(left);
                Ok(Some(DriftProbe {
                    time_secs: left + 7.5,
                    offset_secs: start.offset_secs + if left >= step_at { 0.120 } else { 0.0 },
                    ..start
                }))
            })
            .unwrap();
            assert_eq!(starts, [489.0, 259.0, 374.0, 140.0]);
            assert_eq!(
                est.offset_frames_rounded(30.0),
                if step_at == 250.0 { 67 } else { 70 }
            );
            assert_eq!(est.drift_ppm, 0.0);
        }
    }

    #[test]
    fn step_after_120_seconds_needs_a_distinct_check_before_the_first_quarter() {
        let start = DriftProbe {
            time_secs: 29.0,
            offset_secs: 2.225,
            confidence: 20.0,
        };
        for muted in [259.0, 374.0] {
            let mut starts = Vec::new();
            let est = resolve_audio_clock(start, 489.0, 30.0, |left, _, _| {
                assert!(!starts.contains(&left), "repeated {left} after {starts:?}");
                starts.push(left);
                Ok((left != muted).then_some(DriftProbe {
                    time_secs: left + 7.5,
                    offset_secs: start.offset_secs + if left >= 120.0 { 0.5 } else { 0.0 },
                    ..start
                }))
            })
            .unwrap();
            assert_eq!(starts, [489.0, 259.0, 374.0, 140.0, 92.0]);
            assert_eq!(est.offset_frames_rounded(30.0), 67);
            assert_eq!(est.drift_ppm, 0.0);
        }
    }

    #[test]
    fn early_confirmation_preserves_the_start_across_a_20_ms_step() {
        let start = DriftProbe {
            time_secs: 28.888,
            offset_secs: 2.224882,
            confidence: 20.0,
        };
        let fps = 30_000.0 / 1001.0;
        for duration in [108.0, 120.0, 200.0, 205.0, 220.0, 240.0] {
            let late = (0.95 * (duration - start.offset_secs) - DRIFT_PROBE_WINDOW_SECS).floor();
            let est = resolve_audio_clock(start, late, fps, |left, window, _| {
                // At 120 s the tie-breaker straddles the step and fails to lock.
                if window == DRIFT_PROBE_WINDOW_SECS
                    && left != late
                    && left < 90.0
                    && left + window > 90.0
                {
                    return Ok(None);
                }
                let time = left + window / 2.0;
                Ok(Some(probe(
                    time,
                    if time < 90.0 { 2.225067 } else { 2.2055 },
                )))
            })
            .unwrap();
            assert_eq!(est.offset_frames_rounded(fps), 67, "{duration}: {est:?}");
            assert_eq!(est.offset_0_secs, start.offset_secs);
            assert_eq!(est.drift_ppm, 0.0);
        }
    }

    #[test]
    fn persistent_step_on_a_slow_clock_keeps_the_original_lock() {
        let start = DriftProbe {
            time_secs: 29.0,
            offset_secs: 2.224132,
            confidence: 20.0,
        };
        let fps = 30_000.0 / 1001.0;
        let est = resolve_audio_clock(start, 489.0, fps, |left, _, _| {
            let time_secs = left + 7.5;
            Ok(Some(DriftProbe {
                time_secs,
                offset_secs: start.offset_secs - 80e-6 * (time_secs - start.time_secs)
                    + if left >= 250.0 { 0.120 } else { 0.0 },
                confidence: 15.0,
            }))
        })
        .unwrap();
        assert_eq!(est.offset_frames_rounded(fps), 67);
        assert_eq!(est.offset_0_secs, start.offset_secs);
        assert_eq!(est.confidence, start.confidence);
        assert_eq!(est.drift_ppm, 0.0);
    }

    #[test]
    fn drift_can_cross_the_displaced_initial_offset_at_the_early_check() {
        let probe = |time_secs| DriftProbe {
            time_secs,
            offset_secs: 2.225 + time_secs * 300e-6,
            confidence: 20.0,
        };
        let mut start = probe(29.0);
        start.offset_secs += 0.040;
        let est = resolve_audio_clock(start, 489.0, 30.0, |left, _, _| Ok(Some(probe(left + 7.5))))
            .unwrap();
        assert_eq!(est.offset_frames_rounded(30.0), 67);
        assert!((est.drift_ppm - 300.0).abs() < 1e-6, "{est:?}");
    }

    #[test]
    fn muted_ending_needs_an_earlier_check_to_displace_the_start() {
        for step in [false, true] {
            let ppm = if step { 0.0 } else { 300.0 };
            let mut start = clock_probe(29.0, ppm);
            start.offset_secs += 0.040;
            let mut starts = Vec::new();
            let est = resolve_audio_clock(start, 489.0, 30.0, |left, _, _| {
                starts.push(left);
                let mut p = clock_probe(left + 7.5, ppm);
                if step && left < 120.0 {
                    p.offset_secs = start.offset_secs;
                }
                Ok((left < 480.0).then_some(p))
            })
            .unwrap();
            assert!((est.drift_ppm - ppm).abs() < 1e-6, "{est:?}");
            let offset = if step { start.offset_secs } else { -1.0 };
            assert!((est.offset_0_secs - offset).abs() < 1e-6, "{est:?}");
            assert_eq!(starts.len(), 5);
            assert!((60.0..=125.0).contains(&starts[4]));
        }
    }

    #[test]
    fn missing_or_inconsistent_early_window_cannot_displace_the_initial_lock() {
        for (end, boundary) in [(500.0, 200.0), (480.0, 120.0)] {
            for early in [None, Some(0.060)] {
                let result =
                    resolve_audio_clock(clock_probe(29.0, 0.0), 489.0, 30.0, |left, _, _| {
                        if left >= end {
                            return Ok(None);
                        }
                        let step = if left < boundary { early } else { Some(0.120) };
                        Ok(step.map(|shift| DriftProbe {
                            offset_secs: -1.0 + shift,
                            ..clock_probe(left + 7.5, 0.0)
                        }))
                    });
                assert!(
                    matches!(result, Err(CalibrateVideosError::TimingRequired)),
                    "{result:?}"
                );
            }
        }
    }

    #[test]
    fn displaced_endpoint_cannot_hide_clock_drift() {
        // Over 2,400 s the late window's 120 ms step nearly cancels -54 ppm.
        let probe = |time_secs| clock_probe(time_secs, -54.0);
        let mut starts = Vec::new();
        let est = resolve_audio_clock(probe(30.5), 2265.0, 60.0, |left, _, _| {
            starts.push(left);
            let mut p = probe(left + 7.5);
            if left > 2200.0 {
                p.offset_secs += 0.120;
            }
            Ok(Some(p))
        })
        .unwrap();
        assert!((est.drift_ppm + 54.0).abs() < 1.0, "{est:?}");
        assert_eq!(est.offset_frames_rounded(60.0), -60);
        assert_eq!(starts, [2265.0, 1148.0, 1707.0]);
    }

    #[test]
    fn muted_ending_and_midpoint_use_both_remaining_windows() {
        let probe = |time_secs| clock_probe(time_secs, -120.0);
        let mut starts = Vec::new();
        let est = resolve_audio_clock(probe(30.5), 2265.0, 60.0, |left, _, _| {
            starts.push(left);
            Ok((left < 2200.0 && (left - 1148.0).abs() > 15.0).then(|| probe(left + 7.5)))
        })
        .unwrap();
        assert!((est.drift_ppm + 120.0).abs() < 1.0, "{est:?}");
        assert_eq!(est.offset_frames_rounded(60.0), -60);
        assert_eq!(starts, [2265.0, 1148.0, 586.0, 1707.0]);
    }

    #[test]
    fn muted_ending_needs_independent_support_for_midpoint_drift() {
        // At -120 ppm a 135 ms displacement makes the midpoint look stationary.
        for (ppm, displacement) in [
            (0.0, 0.020),
            (40.0, 0.5),
            (-120.0, 0.5),
            (40.0, 0.0),
            (-120.0, 0.135),
        ] {
            let probe = |time_secs| DriftProbe {
                time_secs,
                offset_secs: 1.0 + time_secs * ppm * 1e-6,
                confidence: 20.0,
            };
            let mut starts = Vec::new();
            let est = resolve_audio_clock(probe(30.0), 2265.0, 30.0, |left, _, _| {
                starts.push(left);
                if left >= 2200.0 {
                    return Ok(None);
                }
                let mut p = probe(left + 7.5);
                if (left - 1148.0).abs() < 15.0 {
                    p.offset_secs += displacement;
                }
                Ok(Some(p))
            })
            .unwrap();
            assert!((est.drift_ppm - ppm).abs() < 1.0, "{est:?}");
            assert!((est.offset_0_secs - 1.0).abs() < 0.001, "{est:?}");
            assert!(
                starts.iter().any(|&t| (60.0..1133.0).contains(&t)),
                "{starts:?}"
            );
        }
    }

    fn probe(time_secs: f64, offset_secs: f64) -> DriftProbe {
        DriftProbe {
            time_secs,
            offset_secs,
            confidence: 20.0,
        }
    }

    #[test]
    fn two_muted_windows_need_a_distinct_early_drift_check() {
        for (muted, order, ppm) in [
            (489.0, [489.0, 259.0, 140.0, 374.0, 92.0], -444.33),
            (259.0, [489.0, 259.0, 374.0, 140.0, 92.0], -437.99),
        ] {
            for early in [Some(probe(99.409, 2.181396)), None] {
                let mut starts = Vec::new();
                let fps = 30_000.0 / 1001.0;
                let result =
                    resolve_audio_clock(probe(28.894, 2.211934), 489.0, fps, |left, _, _| {
                        starts.push(left);
                        Ok(match left {
                            _ if left == 140.0 || left == muted => None,
                            489.0 => Some(probe(496.496, 2.008912)),
                            259.0 => Some(probe(266.445, 2.109273)),
                            374.0 => Some(probe(381.473, 2.054558)),
                            92.0 => early,
                            _ => panic!("unexpected probe {left}"),
                        })
                    });
                let mut expected = order.to_vec();
                if early.is_none() {
                    expected.push(92.0);
                }
                assert_eq!(starts, expected);
                if early.is_some() {
                    let est = result.unwrap();
                    assert_eq!(est.offset_frames_rounded(fps), 67);
                    assert!((est.drift_ppm - ppm).abs() < 0.1, "{est:?}");
                } else {
                    assert!(matches!(result, Err(CalibrateVideosError::TimingRequired)));
                }
            }
        }
    }

    #[test]
    fn unresolved_midpoint_step_with_a_muted_ending_does_not_extrapolate() {
        let mut starts = Vec::new();
        let est = resolve_audio_clock(clock_probe(30.5, 0.0), 2265.0, 60.0, |left, _, _| {
            starts.push(left);
            let mut p = clock_probe(left + 7.5, 0.0);
            if left == 1148.0 {
                p.offset_secs += 0.020;
            }
            Ok((left < 1500.0).then_some(p))
        })
        .unwrap();
        assert_eq!(starts, [2265.0, 1148.0, 586.0, 1707.0, 316.0]);
        assert_eq!(est.drift_ppm, 0.0);
        assert_eq!(est.offset_0_secs, -1.0);
    }

    #[test]
    fn muted_last_quarter_does_not_hide_a_fast_clock() {
        // 533 s at -450 ppm, with the right channel silent from 376 to 391 s.
        let fps = 30_000.0 / 1001.0;
        let est = resolve_audio_clock(probe(28.894033, 2.211934), 489.0, fps, |left, _, _| {
            Ok(match left {
                489.0 => Some(probe(496.495606, 2.008912)),
                259.0 => Some(probe(266.445426, 2.109273)),
                374.0 => None,
                _ => panic!("unexpected probe {left}"),
            })
        })
        .unwrap();
        assert_eq!(est.offset_frames_rounded(fps), 67);
        assert!((est.drift_ppm + 434.17).abs() < 0.01, "{est:?}");
    }

    #[test]
    fn early_probe_can_isolate_a_displaced_midpoint() {
        // 220 s at +120 ppm, shifting seconds 110..131 by ±128 samples.
        let fps = 30_000.0 / 1001.0;
        for mid in [
            probe(117.376308, 2.247384147),
            probe(117.384308, 2.231384108),
        ] {
            let est =
                resolve_audio_clock(probe(28.885878, 2.228243609), 191.0, fps, |left, _, _| {
                    Ok(Some(match left {
                        191.0 => probe(198.376034, 2.248056270),
                        110.0 => mid,
                        151.0 => probe(158.377322, 2.245481251),
                        66.0 => probe(73.383215, 2.233570673),
                        _ => panic!("unexpected probe {left}"),
                    }))
                })
                .unwrap();
            assert_eq!(est.offset_frames_rounded(fps), 67);
            assert!((est.drift_ppm - 121.70).abs() < 0.01, "{est:?}");
        }
    }

    #[test]
    fn overlapping_quarter_probe_moves_into_the_gap_before_the_midpoint() {
        let fps = 30_000.0 / 1001.0;
        let est = resolve_audio_clock(probe(28.882058, 2.235884660), 158.0, fps, |left, _, _| {
            Ok(Some(match left {
                158.0 => probe(165.389599, 2.220801698),
                93.0 => probe(100.390305, 2.219389847),
                126.0 => probe(133.389030, 2.221939436),
                68.0 => probe(75.385457, 2.229085569),
                _ => panic!("unexpected probe {left}"),
            }))
        })
        .unwrap();
        assert_eq!(est.offset_frames_rounded(fps), 67);
        assert!((est.drift_ppm + 113.76).abs() < 0.01, "{est:?}");
    }

    #[test]
    fn stationary_tail_can_confirm_the_same_start_frame_across_a_packet_step() {
        // 104 s with a 20 ms delay in the first 53 s. No earlier window fits.
        let fps = 30_000.0 / 1001.0;
        let resolve = |start, ppm: f64| {
            resolve_audio_clock(probe(28.877561, start), 81.0, fps, |left, _, _| {
                let mut p = match left {
                    60.0 => return Ok(None),
                    81.0 => probe(88.387389, 2.225222248),
                    55.0 => probe(62.387465, 2.225070413),
                    74.0 => probe(76.887345, 2.225310870),
                    0.0 => probe(7.38, start),
                    _ => panic!("unexpected probe {left}"),
                };
                p.offset_secs += p.time_secs * ppm * 1e-6;
                Ok(Some(p))
            })
        };
        let est = resolve(2.244878893, 0.0).unwrap();
        assert_eq!(est.offset_frames_rounded(fps), 67);
        assert_eq!(est.drift_ppm, 0.0);
        // A different frame or a nonstationary tail still requires confirmation.
        for result in [resolve(2.265, 0.0), resolve(2.244878893, -250.0)] {
            assert!(
                matches!(result, Err(CalibrateVideosError::TimingRequired)),
                "{result:?}"
            );
        }

        // Mixed-FPS regression: 2.244879s and ~2.2252s both round to 67 at 30000/1001,
        // but select different right starting ordinals (54 vs 53) at 24 fps and must reject.
        let mixed = resolve_audio_clock_for_rates(
            probe(28.877561, 2.244878893),
            81.0,
            [(30_000, 1001), (24, 1)],
            |left, _, _| {
                Ok(match left {
                    60.0 => None,
                    81.0 => Some(probe(88.387389, 2.225222248)),
                    55.0 => Some(probe(62.387465, 2.225070413)),
                    74.0 => Some(probe(76.887345, 2.225310870)),
                    0.0 => Some(probe(7.38, 2.244878893)),
                    _ => panic!("unexpected probe {left}"),
                })
            },
        );
        assert!(
            matches!(mixed, Err(CalibrateVideosError::TimingRequired)),
            "expected mixed-FPS differing start ordinals to reject: {mixed:?}"
        );
    }

    #[test]
    fn muted_ending_can_confirm_short_drift_after_the_midpoint() {
        let fps = 30_000.0 / 1001.0;
        let est = resolve_audio_clock(
            probe(28.890171, 2.219658638),
            85.0,
            fps,
            |left, duration, _| {
                Ok(match (left, duration) {
                    (85.0, 15.0) => None,
                    (57.0, 15.0) => Some(probe(64.393185, 2.213630288)),
                    (78.0, 6.0) => Some(probe(80.894916, 2.210168208)),
                    _ => panic!("unexpected probe {left} for {duration} s"),
                })
            },
        )
        .unwrap();
        assert_eq!(est.offset_frames_rounded(fps), 67);
        assert!((est.drift_ppm + 180.47).abs() < 0.01, "{est:?}");
    }

    #[test]
    fn disputed_short_clock_replaces_the_wide_lock_at_the_start() {
        let fps = 30_000.0 / 1001.0;
        let est = resolve_audio_clock(
            probe(28.888106, 2.223787757),
            85.0,
            fps,
            |left, duration, _| {
                Ok(Some(match (left, duration) {
                    (85.0, 15.0) => probe(92.396368, 2.207263303),
                    (57.0, 15.0) => probe(64.394577, 2.210845487),
                    (78.0, 6.0) => probe(80.895747, 2.208505675),
                    (0.0, 15.0) => probe(7.388617, 2.222765749),
                    _ => panic!("unexpected probe {left} for {duration} s"),
                }))
            },
        )
        .unwrap();
        assert_eq!(est.offset_frames_rounded(fps), 67);
        assert!((est.drift_ppm + 187.41).abs() < 0.01, "{est:?}");
    }

    #[test]
    fn inconsistent_midpoint_replacement_is_retried_without_double_counting() {
        let fps = 30_000.0 / 1001.0;
        for (start, late, replacement, short, ppm) in [
            (
                probe(28.891145, 2.217709772),
                probe(103.401389, 2.197222826),
                probe(86.396980, 2.206039897),
                probe(80.897824, 2.204352516),
                -271.78,
            ),
            (
                probe(28.892306, 2.215388414),
                probe(103.404107, 2.191785301),
                probe(86.399926, 2.200148706),
                probe(80.899918, 2.200164321),
                -312.56,
            ),
        ] {
            let mut attempted = false;
            let est = resolve_audio_clock(start, 96.0, fps, |left, duration, _| {
                Ok(match (left, duration) {
                    (96.0, 15.0) => Some(late),
                    (62.0, 15.0) => None,
                    (79.0, 15.0) => {
                        attempted = true;
                        Some(replacement)
                    }
                    (78.0, 6.0) => Some(short),
                    _ => panic!("unexpected probe {left} for {duration} s"),
                })
            })
            .unwrap();
            assert!(attempted);
            assert_eq!(est.offset_frames_rounded(fps), 67);
            assert!((est.drift_ppm - ppm).abs() < 0.01, "{est:?}");
        }
    }

    #[test]
    fn constant_replacement_rechecks_a_consequential_endpoint() {
        let fps = 30_000.0 / 1001.0;
        let start = probe(28.883997, 2.232006907);
        let end = probe(99.374931, 2.250138651);
        let replacement = probe(83.375035, 2.249930646);
        for (short, ppm) in [
            (Some(probe(78.877044, 2.245912051)), 261.13),
            (Some(probe(78.877044, end.offset_secs)), 0.0),
            (None, 0.0),
        ] {
            let est = resolve_audio_clock(start, 92.0, fps, |left, duration, _| {
                Ok(match (left, duration) {
                    (92.0, 15.0) => Some(end),
                    (60.0, 15.0) => None,
                    (76.0, 15.0) => Some(replacement),
                    (76.0, 6.0) => short,
                    _ => panic!("unexpected probe {left} for {duration} s"),
                })
            })
            .unwrap();
            assert_eq!(est.offset_frames_rounded(fps), 67);
            assert!((est.drift_ppm - ppm).abs() < 0.01, "{est:?}");
        }
    }

    // Replay measured windows without decoding audio in each regression test.
    fn check_clock(first: DriftProbe, windows: &[(u32, u32, Option<DriftProbe>)], ppm: f64) {
        let fps = 30_000.0 / 1001.0;
        let late = f64::from(windows[0].0);
        let est = resolve_audio_clock(first, late, fps, |left, duration, _| {
            let window = windows
                .iter()
                .find(|&&(l, d, _)| f64::from(l) == left && f64::from(d) == duration)
                .unwrap_or_else(|| panic!("unexpected probe {left} for {duration} s"));
            Ok(window.2)
        })
        .unwrap();
        assert_eq!(
            est.offset_frames_rounded(fps),
            67 * first.offset_secs.signum() as i64
        );
        assert!((est.drift_ppm - ppm).abs() < 0.01, "{est:?}");
    }

    #[test]
    fn reversed_constant_fit_rechecks_a_short_replacement_or_moving_interiors() {
        check_clock(
            probe(31.108855, -2.217709772),
            &[
                (90, 15, Some(probe(97.601170, -2.202339325))),
                (61, 15, None),
                (83, 6, Some(probe(86.100624, -2.201248108))),
                (62, 6, Some(probe(65.104717, -2.209433339))),
            ],
            231.26,
        );
        check_clock(
            probe(31.106963, -2.213925124),
            &[
                (100, 15, Some(probe(107.600161, -2.200322107))),
                (66, 15, Some(probe(73.605071, -2.210142058))),
                (83, 15, Some(probe(90.604278, -2.208556521))),
                (66, 6, Some(probe(69.105069, -2.210138987))),
            ],
            178.00,
        );
    }

    #[test]
    fn overlapping_midpoint_refines_the_initial_frame_in_both_orders() {
        check_clock(
            probe(28.887465, 2.225069775),
            &[
                (74, 15, Some(probe(81.381100, 2.237800738))),
                (51, 15, Some(probe(58.382771, 2.234458037))),
                (0, 15, Some(probe(7.386866, 2.226268107))),
            ],
            156.65,
        );
        check_clock(
            probe(31.112535, -2.225069775),
            &[
                (76, 15, Some(probe(83.618900, -2.237800738))),
                (54, 15, Some(probe(61.617241, -2.234482614))),
                (2, 15, Some(probe(9.613134, -2.226268107))),
            ],
            -156.22,
        );
    }

    #[test]
    fn independent_short_check_replaces_missing_or_ambiguous_windows() {
        check_clock(
            probe(28.882626, 2.234748277),
            &[
                (74, 15, Some(probe(81.373570, 2.252859420))),
                (51, 15, Some(probe(58.375676, 2.248648128))),
                (67, 6, None),
                (60, 6, Some(probe(62.875999, 2.248002953))),
            ],
            350.59,
        );
        check_clock(
            probe(28.893305, 2.213389520),
            &[
                (89, 15, Some(probe(96.406818, 2.186363941))),
                (59, 15, None),
                (74, 15, Some(probe(81.405232, 2.189535444))),
                (75, 6, Some(probe(77.905245, 2.189510169))),
                (60, 6, Some(probe(62.900024, 2.199952567))),
            ],
            -400.29,
        );
        // Only five seconds separate the original midpoint and late windows.
        check_clock(
            probe(28.893305, 2.213389520),
            &[
                (69, 15, Some(probe(76.405231, 2.189538109))),
                (49, 15, Some(probe(56.397949, 2.204101072))),
                (60, 6, Some(probe(62.900024, 2.199952567))),
                (49, 6, Some(probe(51.897957, 2.204085168))),
                (0, 15, Some(probe(7.389604, 2.220791838))),
            ],
            -375.40,
        );
    }

    #[test]
    fn fifth_probe_can_identify_a_displaced_start_or_a_smeared_midpoint() {
        let first = probe(28.893037, 2.213925124);
        check_clock(
            first,
            &[
                (124, 15, Some(probe(131.402080, 2.195839404))),
                (76, 15, Some(probe(83.395739, 2.208521893))),
                (100, 15, Some(probe(107.400058, 2.199884997))),
                (60, 15, Some(probe(67.394473, 2.211054941))),
                (0, 15, Some(probe(7.388719, 2.222562014))),
                (76, 6, Some(probe(78.896556, 2.206888041))),
            ],
            -220.98,
        );
        check_clock(
            first,
            &[
                (127, 15, Some(probe(134.401804, 2.196391999))),
                (78, 15, Some(probe(85.395732, 2.208536204))),
                (103, 15, Some(probe(110.400138, 2.199723389))),
                (61, 15, Some(probe(68.394522, 2.210956829))),
                (103, 6, Some(probe(105.899386, 2.201228529))),
                (0, 15, Some(probe(7.388719, 2.222562014))),
                (78, 6, Some(probe(80.896577, 2.206845172))),
            ],
            -212.54,
        );
    }

    #[test]
    fn muted_start_retry_can_confirm_either_camera_order() {
        let fps = 30_000.0 / 1001.0;
        for sign in [-1.0, 1.0] {
            let start = probe(60.0 - sign * 1.1125, sign * 2.225);
            let late = if sign < 0.0 { 99.0 } else { 96.0 };
            let mut windows = Vec::new();
            let est = resolve_audio_clock(start, late, fps, |left, duration, _| {
                windows.push((left, duration));
                Ok(Some(probe(left + duration / 2.0, start.offset_secs)))
            })
            .unwrap();
            assert_eq!(est.offset_frames_rounded(fps), 67 * sign as i64);
            assert_eq!(est.drift_ppm, 0.0);
            if sign < 0.0 {
                assert_eq!(windows, [(99.0, 15.0), (92.0, 6.0)]);
            }
        }
    }

    #[test]
    fn shorter_windows_resolve_a_missing_early_check_or_disputed_quarter() {
        let fps = 30_000.0 / 1001.0;
        for (start, end, mid, quarter, early, retry, short, ppm) in [
            (
                probe(28.883997, 2.232006907),
                probe(132.371069, 2.257862597),
                probe(84.375034, 2.249931503),
                probe(108.372932, 2.254136234),
                None,
                60.0,
                probe(62.879646, 2.240707594),
                258.12,
            ),
            (
                probe(28.891145, 2.217709772),
                probe(132.403109, 2.193781471),
                probe(84.399786, 2.200428646),
                probe(108.401878, 2.196244463),
                Some(probe(67.395286, 2.209427298)),
                101.0,
                probe(103.900729, 2.198541403),
                -239.05,
            ),
        ] {
            let est = resolve_audio_clock(start, 125.0, fps, |left, duration, _| {
                Ok(match (left, duration) {
                    (125.0, 15.0) => Some(end),
                    (77.0, 15.0) => Some(mid),
                    (101.0, 15.0) => Some(quarter),
                    (60.0, 15.0) => early,
                    (_, 6.0) if left == retry => Some(short),
                    _ => panic!("unexpected probe {left} for {duration} s"),
                })
            })
            .unwrap();
            assert_eq!(est.offset_frames_rounded(fps), 67);
            assert!((est.drift_ppm - ppm).abs() < 0.01, "{est:?}");
        }
    }

    #[test]
    fn subframe_endpoint_change_can_hide_consequential_drift() {
        let fps = 30_000.0 / 1001.0;
        for mid in [
            Some(probe(64.391265, 2.217470550)),
            Some(probe(64.399265, 2.201469273)),
            None,
        ] {
            let est =
                resolve_audio_clock(probe(28.891145, 2.217709772), 85.0, fps, |left, _, _| {
                    Ok(match left {
                        85.0 => Some(probe(92.398814, 2.202371681)),
                        57.0 => mid,
                        78.0 => Some(probe(80.897824, 2.204352516)),
                        _ => panic!("unexpected probe {left}"),
                    })
                })
                .unwrap();
            assert_eq!(est.offset_frames_rounded(fps), 67);
            assert!((est.drift_ppm + 246.21).abs() < 0.01, "{est:?}");
        }
    }

    #[test]
    fn short_gap_confirms_drift_despite_a_displaced_midpoint() {
        // 108 s at -300 ppm, shifting seconds 60..78 by ±128 or +170 samples.
        let fps = 30_000.0 / 1001.0;
        let start = probe(28.892306, 2.215388414);
        for mid in [
            probe(64.393642, 2.212716012),
            probe(64.401642, 2.196715446),
            probe(64.392331, 2.215337748),
        ] {
            for (check, confirmed) in [
                (Some(probe(80.899918, 2.200164314)), true),
                (None, false),
                (Some(probe(80.899918, 2.3)), false),
            ] {
                let result = resolve_audio_clock(start, 85.0, fps, |left, duration, _| {
                    Ok(match (left, duration) {
                        (85.0, 15.0) => Some(probe(92.401939, 2.196121567)),
                        (57.0, 15.0) => Some(mid),
                        (78.0, 6.0) => check,
                        (60.0, 6.0) => None,
                        _ => panic!("unexpected probe {left} for {duration} s"),
                    })
                });
                if confirmed {
                    let est = result.unwrap();
                    assert_eq!(est.offset_frames_rounded(fps), 67);
                    assert!((est.drift_ppm + 300.11).abs() < 0.01, "{est:?}");
                } else {
                    assert!(
                        matches!(result, Err(CalibrateVideosError::TimingRequired)),
                        "{result:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn conflicting_short_clock_without_an_independent_match_fails_closed() {
        let result = resolve_audio_clock(probe(28.89, 2.215), 69.0, 30.0, |left, _, _| {
            Ok(Some(match left {
                69.0 => probe(76.4, 2.196),
                49.0 => probe(56.4, 2.213),
                60.0 => return Ok(None),
                _ => panic!("unexpected probe {left}"),
            }))
        });
        assert!(matches!(result, Err(CalibrateVideosError::TimingRequired)));
    }

    #[test]
    fn midpoint_confirms_drift_on_a_short_recording() {
        let probe = |time_secs| clock_probe(time_secs, -120.0);
        // On a 210 s recording the late window is less than 180 s from the lock.
        let mut starts = Vec::new();
        let est = resolve_audio_clock(probe(30.5), 184.0, 60.0, |left, _, _| {
            starts.push(left);
            Ok(Some(probe(left + 7.5)))
        })
        .unwrap();
        assert_eq!(starts, [184.0, 107.0]);
        assert!((est.drift_ppm + 120.0).abs() < 1.0, "{est:?}");
        assert_eq!(est.offset_frames_rounded(60.0), -60);
    }

    #[test]
    fn displaced_midpoint_needs_a_fourth_probe_before_accepting_zero_drift() {
        let fps = 30_000.0 / 1001.0;
        for (ppm, padding) in [(170.0, 128.0), (-180.0, 0.0), (-120.0, 0.0)] {
            let probe = |time_secs| DriftProbe {
                time_secs,
                offset_secs: 2.225
                    + padding / 16_000.0
                    + ppm * 1e-6 * time_secs
                    + if (89.0..110.0).contains(&time_secs) {
                        0.012
                    } else {
                        0.0
                    },
                confidence: 20.0,
            };
            let mut starts = Vec::new();
            let est = resolve_audio_clock(probe(28.9), 158.0, fps, |left, _, _| {
                starts.push(left);
                Ok(Some(probe(left + 7.5)))
            })
            .unwrap();
            assert_eq!(starts, [158.0, 93.0, 126.0]);
            assert!((est.drift_ppm - ppm).abs() < 1e-6, "{est:?}");
            assert_eq!(est.offset_frames_rounded(fps), 67);
        }
    }

    #[test]
    fn unconfirmed_packet_delay_on_short_recordings_does_not_become_drift() {
        let first = DriftProbe {
            time_secs: 30.0,
            offset_secs: 0.0,
            confidence: 20.0,
        };
        // A 20 ms delay at the only other usable window implies over 300 ppm.
        for (duration, usable) in [(91.0_f64, 71.0), (158.0, 83.0)] {
            let late = (0.95 * duration - DRIFT_PROBE_WINDOW_SECS).floor();
            let est = resolve_audio_clock(first, late, 60.0, |left, _, _| {
                Ok((left == usable).then_some(DriftProbe {
                    time_secs: left + DRIFT_PROBE_WINDOW_SECS / 2.0,
                    offset_secs: 0.020,
                    ..first
                }))
            })
            .unwrap();
            assert_eq!(est.drift_ppm, 0.0, "{est:?}");
            assert!((est.offset_0_secs - 0.010).abs() < 1e-6, "{est:?}");
        }
    }

    #[test]
    fn consequential_pair_without_corroboration_fails_closed() {
        let start = DriftProbe {
            time_secs: 30.0,
            offset_secs: 0.0,
            confidence: 20.0,
        };
        for only_match in [1148.0, 2265.0] {
            let result = resolve_audio_clock(start, 2265.0, 30.0, |left, _, _| {
                Ok((left == only_match).then_some(DriftProbe {
                    time_secs: left + 7.5,
                    offset_secs: 0.5,
                    confidence: 20.0,
                }))
            });
            assert!(
                matches!(result, Err(CalibrateVideosError::TimingRequired)),
                "{result:?}"
            );
        }
    }

    #[test]
    fn distant_retry_alone_cannot_establish_the_initial_offset() {
        let retry = DriftProbe {
            time_secs: 630.54,
            offset_secs: -1.07377,
            confidence: 20.0,
        };
        let mut attempts = 0;
        let result = resolve_audio_clock(retry, 2265.0, 30.0, |_, _, _| {
            attempts += 1;
            Ok(None)
        });
        assert!(
            matches!(result, Err(CalibrateVideosError::TimingRequired)),
            "{result:?}"
        );
        assert!(attempts > 2);
    }

    #[test]
    fn audio_sync_recovers_drift_when_the_ending_is_muted() {
        let dir = TestDir::new("muted-ending");
        let left = dir.0.join("left.wav");
        let right = dir.0.join("right.wav");
        write_prng_wav(&left, AUDIO_SYNC_SAMPLE_RATE, 240, 42);
        let mut wav = std::fs::read(&left).unwrap();
        let pcm = &mut wav[44..];
        let bytes_per_sec = AUDIO_SYNC_SAMPLE_RATE as usize * 2;
        // The midpoint is about 100 s after the initial lock. A 4 ms delay there
        // corresponds to 40 ppm. The late probe has no usable signal.
        let middle = 90 * bytes_per_sec;
        pcm.copy_within(
            middle..160 * bytes_per_sec,
            middle + 4 * bytes_per_sec / 1000,
        );
        pcm[190 * bytes_per_sec..].fill(0);
        std::fs::write(&right, wav).unwrap();

        let probe = |path: &Path| VideoProbe {
            width: 64,
            height: 64,
            fps: 60.0,
            fps_rational: (60, 1),
            total_frames: 240 * 60,
            segments: vec![calibration_io::SegmentProbe {
                path: path.into(),
                start_frame: 0,
                frames: 240 * 60,
                start_secs: 0.0,
                duration_secs: 240.0,
            }],
        };
        let left_probe = probe(&left);
        let right_probe = probe(&right);
        let mut pipeline = CalibrationPipeline::new(
            VideoInfo::from_probe(&left_probe),
            VideoInfo::from_probe(&right_probe),
            CalibrationConfig::default(),
        )
        .unwrap();
        sync_from_audio(
            &mut pipeline,
            &left_probe,
            &right_probe,
            &AtomicBool::new(false),
            &mut |_| {},
        )
        .unwrap();
        assert!(
            pipeline.sync_offset_us().unwrap().abs() < 2_500,
            "got {:?} us",
            pipeline.sync_offset_us()
        );
        let ppm = pipeline.sync_drift_ppm();
        assert!((ppm - 40.0).abs() < 1.0, "got {ppm} ppm");
    }

    #[test]
    fn audio_sync_recovers_exact_offset_with_nonzero_audio_start_pts() {
        // Requires ffmpeg CLI only to mux the synthetic container with -itsoffset; skip if absent.
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_err()
        {
            return;
        }
        let dir = TestDir::new("nonzero-apts");
        let wav = dir.0.join("noise.wav");
        let left = dir.0.join("left.mkv");
        let right = dir.0.join("right.mkv");
        write_prng_wav(&wav, 16_000, 12, 777);

        // Left: 12s 30fps video starting at 0.0s, audio starting at 0.0s.
        let status_l = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=64x64:r=30:d=12",
                "-i",
                wav.to_str().unwrap(),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "pcm_s16le",
                "-shortest",
                left.to_str().unwrap(),
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("run ffmpeg for left");
        assert!(status_l.success());

        // Right: 12s 30fps video starting at 0.0s, identical audio track delayed by +0.500s
        // via container audio-track start PTS (-itsoffset 0.5). True video offset = +15 frames.
        let status_r = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=64x64:r=30:d=12",
                "-itsoffset",
                "0.5",
                "-i",
                wav.to_str().unwrap(),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "pcm_s16le",
                "-t",
                "12",
                right.to_str().unwrap(),
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("run ffmpeg for right");
        assert!(status_r.success());

        let left_probe = calibration_io::probe_video(&FileInput::single(&left)).unwrap();
        let right_probe = calibration_io::probe_video(&FileInput::single(&right)).unwrap();
        let probe = match probe_audio_window(
            &left_probe,
            &right_probe,
            0.0,
            0.0,
            12.0,
            "test",
            &AtomicBool::new(false),
            &mut |_| {},
        ) {
            Ok(p) => p,
            Err(AudioProbeError::Failed(e)) => panic!("probe failed: {e}"),
            Err(AudioProbeError::Cancelled) => panic!("unexpected cancel"),
        };
        assert!(
            (probe.offset_secs - 0.5).abs() < 0.01,
            "expected +0.500s offset with nonzero audio start PTS, got {:.4}s",
            probe.offset_secs
        );

        let mut pipeline = CalibrationPipeline::new(
            VideoInfo::from_probe(&left_probe),
            VideoInfo::from_probe(&right_probe),
            CalibrationConfig::default(),
        )
        .unwrap();
        let interrupted = AtomicBool::new(false);
        let mut sync_events = Vec::new();
        sync_from_audio(
            &mut pipeline,
            &left_probe,
            &right_probe,
            &interrupted,
            &mut |p| {
                sync_events.push((p.step, p.detail.clone()));
            },
        )
        .unwrap();
        assert!(
            sync_events.len() >= 3
                && sync_events
                    .iter()
                    .all(|(s, d)| *s == CalibrationStep::AudioSync && !d.is_empty()),
            "expected AudioSync heartbeats, got {sync_events:?}"
        );
        let offset_us = pipeline.sync_offset_us().unwrap();
        assert!(
            (offset_us - 500_000).abs() < 10_000,
            "expected ~+500_000 us for 500 ms nonzero audio-track start PTS, got {offset_us}"
        );
    }

    #[test]
    fn audio_sync_recovers_zero_offset_despite_512ms_internal_packet_gap() {
        use std::sync::atomic::AtomicBool;

        let dir = TestDir::new("internal-audio-gap");
        let wav = dir.0.join("src.wav");
        let left = dir.0.join("left.mkv");
        let right = dir.0.join("right_gapped.mkv");
        write_prng_wav(&wav, 16_000, 12, 919);

        // Left: clean 12s 30fps video + 16 kHz PCM audio.
        let status_l = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=64x64:r=30:d=12",
                "-i",
                wav.to_str().unwrap(),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "pcm_s16le",
                "-shortest",
                left.to_str().unwrap(),
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("run ffmpeg for left");
        assert!(status_l.success());

        // Right: identical 12s clip with a 512 ms internal audio packet gap [4.0s, 4.512s)
        // dropped while preserving post-gap packet PTS.
        let status_r = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=64x64:r=30:d=12",
                "-i",
                wav.to_str().unwrap(),
                "-filter_complex",
                "[1:a]asetnsamples=n=512:p=0,aselect='not(between(t,4.0,4.512))'[aout]",
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "pcm_s16le",
                "-t",
                "12",
                right.to_str().unwrap(),
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("run ffmpeg for gapped right");
        assert!(status_r.success());

        let left_probe = calibration_io::probe_video(&FileInput::single(&left)).unwrap();
        let right_probe = calibration_io::probe_video(&FileInput::single(&right)).unwrap();
        let probe = match probe_audio_window(
            &left_probe,
            &right_probe,
            0.0,
            0.0,
            12.0,
            "test",
            &AtomicBool::new(false),
            &mut |_| {},
        ) {
            Ok(p) => p,
            Err(AudioProbeError::Failed(e)) => panic!("probe failed: {e}"),
            Err(AudioProbeError::Cancelled) => panic!("unexpected cancel"),
        };
        assert!(
            probe.offset_secs.abs() < 0.01,
            "512 ms internal packet gap became false offset {:.4}s",
            probe.offset_secs
        );

        let mut pipeline = CalibrationPipeline::new(
            VideoInfo::from_probe(&left_probe),
            VideoInfo::from_probe(&right_probe),
            CalibrationConfig::default(),
        )
        .unwrap();
        sync_from_audio(
            &mut pipeline,
            &left_probe,
            &right_probe,
            &AtomicBool::new(false),
            &mut |_| {},
        )
        .unwrap();
        let offset_us = pipeline.sync_offset_us().unwrap();
        assert!(
            offset_us.abs() < 10_000,
            "512 ms internal audio gap must not produce a large sync offset, got {offset_us} us"
        );
    }

    #[test]
    fn rescale_calibration_to_sources_restores_full_and_ultra_high_res_lenses() {
        use reco_core::calibration::{Calibration, Framing, Lens, MAX_DIM};
        use reco_core::projection::CameraRig;

        // 8K UHD (7680x4320) and 12K (12288x6480) target dimensions.
        assert_eq!(target_lens_dimensions(7680, 4320), [7680, 4320]);
        assert_eq!(target_lens_dimensions(8192, 8192), [8192, 8192]);
        assert_eq!(target_lens_dimensions(12288, 6480), [MAX_DIM, 4320]);

        let dist = [0.16, 0.08, -0.04, -0.01];
        let mut cal = Calibration::new(
            vec![
                Lens::fisheye(960, 540, 372.5, 372.5, 480.0, 264.0, dist),
                Lens::fisheye(960, 506, 360.0, 360.0, 480.0, 253.0, dist),
            ],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        rescale_calibration_to_sources(
            &mut cal,
            [[960, 540], [960, 506]],
            [[7680, 4320], [12288, 6480]],
        )
        .unwrap();

        assert_eq!((cal.lenses[0].width, cal.lenses[0].height), (7680, 4320));
        assert!((cal.lenses[0].fx - 2980.0).abs() < 1e-9);
        assert!((cal.lenses[0].fy - 2980.0).abs() < 1e-9);
        assert!((cal.lenses[0].cx - 3840.0).abs() < 1e-9);
        assert!((cal.lenses[0].cy - 2112.0).abs() < 1e-9);
        assert_eq!(cal.lenses[0].distortion, dist);

        assert_eq!((cal.lenses[1].width, cal.lenses[1].height), (MAX_DIM, 4320));
        assert_eq!(cal.lenses[1].distortion, dist);
        cal.validate().unwrap();
    }

    #[test]
    fn calibrate_videos_emits_monotonic_intra_step_heartbeats_and_honors_cancel() {
        use reco_core::calibration::{Calibration, Framing, Lens};
        use reco_core::projection::CameraRig;
        use reco_core::sink::{OutputFrame, OutputSink, PixelFormat};
        use reco_io::ffmpeg::encoder::{EncoderConfig, VideoEncoder};

        reco_io::init();
        let dir = TestDir::new("progress-heartbeats");
        let left_path = dir.0.join("left.mkv");
        let right_path = dir.0.join("right.mkv");

        let (w, h) = (160u32, 120u32);
        let sep = 60.0_f64.to_radians();
        let lens = Lens::fisheye(w, h, 100.0, 100.0, 80.0, 60.0, [0.0; 4]);
        let truth = Calibration::new(
            vec![lens.clone(), lens.clone()],
            CameraRig::dual_yaw(sep, 0.05),
            Framing::default(),
        );
        let rev = truth.source_correspondence(1, 0).unwrap();
        let texture = |[u, v]: [f64; 2]| -> u8 {
            let val = 0.5
                + 0.22 * (23.0 * u + 19.0 * v).sin()
                + 0.18 * (41.0 * u - 31.0 * v).cos()
                + 0.10 * (13.0 * u * v + 53.0 * v).sin();
            (val.clamp(0.0, 1.0) * 255.0).round() as u8
        };
        let mut left_nv12 = vec![128u8; (w * h * 3 / 2) as usize];
        let mut right_nv12 = vec![128u8; (w * h * 3 / 2) as usize];
        for i in 0..(w * h) as usize {
            let uv = [
                ((i as u32 % w) as f64 + 0.5) / f64::from(w),
                ((i as u32 / w) as f64 + 0.5) / f64::from(h),
            ];
            left_nv12[i] = texture(uv);
            right_nv12[i] = rev.map(uv).map_or(128, texture);
        }

        let enc_cfg = EncoderConfig {
            encoder_name: Some("ffv1".into()),
            container: reco_io::output::Container::Mkv,
            gop_size: Some(1),
            ..Default::default()
        };
        for (path, pixels) in [(&left_path, &left_nv12), (&right_path, &right_nv12)] {
            let mut enc = VideoEncoder::open_rendered(path, w, h, (30, 1), &enc_cfg).unwrap();
            for _ in 0..30 {
                enc.consume(OutputFrame {
                    data: pixels,
                    width: w,
                    height: h,
                    format: PixelFormat::Nv12,
                    pts_us: None,
                })
                .unwrap();
            }
            enc.finish().unwrap();
        }

        let left_input = FileInput::single(&left_path);
        let right_input = FileInput::single(&right_path);

        // Full run: verify strictly monotonic step transitions and intra-step heartbeats.
        let mut events: Vec<(CalibrationStep, String)> = Vec::new();
        let interrupted = AtomicBool::new(false);
        let result = calibrate_videos(
            &left_input,
            &right_input,
            CalibrateVideosOptions {
                config: Some(CalibrationConfig {
                    num_frames: 3,
                    skip_start_secs: 0.0,
                    skip_end_secs: 0.0,
                }),
                left_params: Some(lens.clone()),
                right_params: Some(lens.clone()),
                sync_offset_us: Some(0),
                ..Default::default()
            },
            &mut |p| events.push((p.step, p.detail.clone())),
            &interrupted,
        )
        .expect("synthetic stereo calibration should succeed");
        assert_eq!(result.frames_used, 1);
        assert_eq!(result.overlap_checks.len(), 2);

        assert!(
            events.iter().all(|(_, d)| !d.is_empty()),
            "all progress details must be non-empty"
        );
        assert!(
            events.windows(2).all(|w| w[0].0 <= w[1].0),
            "progress steps must be monotonically non-decreasing: {events:?}"
        );
        let mut unique_steps: Vec<CalibrationStep> = events.iter().map(|(s, _)| *s).collect();
        unique_steps.dedup();
        assert_eq!(
            unique_steps,
            vec![
                CalibrationStep::Probing,
                CalibrationStep::AudioSync,
                CalibrationStep::ExtractingFrames,
                CalibrationStep::Optimizing,
            ]
        );

        let count_step = |step: CalibrationStep| events.iter().filter(|(s, _)| *s == step).count();
        assert!(
            count_step(CalibrationStep::Probing) >= 4,
            "expected per-camera probing + telemetry heartbeats, got {events:?}"
        );
        assert!(
            count_step(CalibrationStep::ExtractingFrames) >= 7,
            "expected initial + 3 left + 3 right frame extraction heartbeats, got {events:?}"
        );
        assert!(
            count_step(CalibrationStep::Optimizing) >= 5,
            "expected discovery + refinement + 2 verification heartbeats, got {events:?}"
        );

        // Cancellation inside ExtractingFrames callback stops cleanly before Optimizing.
        let cancel_flag = AtomicBool::new(false);
        let mut cancel_steps = Vec::new();
        let err = calibrate_videos(
            &left_input,
            &right_input,
            CalibrateVideosOptions {
                config: Some(CalibrationConfig {
                    num_frames: 3,
                    skip_start_secs: 0.0,
                    skip_end_secs: 0.0,
                }),
                left_params: Some(lens.clone()),
                right_params: Some(lens.clone()),
                sync_offset_us: Some(0),
                ..Default::default()
            },
            &mut |p| {
                cancel_steps.push(p.step);
                if p.step == CalibrationStep::ExtractingFrames {
                    cancel_flag.store(true, Ordering::Relaxed);
                }
            },
            &cancel_flag,
        )
        .unwrap_err();
        assert!(
            matches!(err, CalibrateVideosError::Cancelled),
            "expected Cancelled, got {err:?}"
        );
        assert!(cancel_steps.windows(2).all(|w| w[0] <= w[1]));
        cancel_steps.dedup();
        assert_eq!(
            cancel_steps,
            vec![
                CalibrationStep::Probing,
                CalibrationStep::AudioSync,
                CalibrationStep::ExtractingFrames,
            ]
        );

        // Cancellation inside an Optimizing heartbeat also yields CalibrateVideosError::Cancelled.
        let opt_cancel = AtomicBool::new(false);
        let mut opt_steps = Vec::new();
        let opt_err = calibrate_videos(
            &left_input,
            &right_input,
            CalibrateVideosOptions {
                config: Some(CalibrationConfig {
                    num_frames: 3,
                    skip_start_secs: 0.0,
                    skip_end_secs: 0.0,
                }),
                left_params: Some(lens.clone()),
                right_params: Some(lens),
                sync_offset_us: Some(0),
                ..Default::default()
            },
            &mut |p| {
                opt_steps.push(p.step);
                if p.step == CalibrationStep::Optimizing
                    && opt_steps
                        .iter()
                        .filter(|&&s| s == CalibrationStep::Optimizing)
                        .count()
                        >= 2
                {
                    opt_cancel.store(true, Ordering::Relaxed);
                }
            },
            &opt_cancel,
        )
        .unwrap_err();
        assert!(
            matches!(opt_err, CalibrateVideosError::Cancelled),
            "expected Cancelled during Optimizing, got {opt_err:?}"
        );
        assert!(opt_steps.contains(&CalibrationStep::Optimizing));
    }

    #[test]
    fn calibrate_videos_succeeds_across_asymmetric_multi_chapter_inputs() {
        use reco_core::calibration::{Calibration, Framing, Lens};
        use reco_core::projection::CameraRig;
        use reco_core::sink::{OutputFrame, OutputSink, PixelFormat};
        use reco_io::ffmpeg::encoder::{EncoderConfig, VideoEncoder};

        reco_io::init();
        let dir = TestDir::new("multi-chapter-cal");
        let (w, h) = (160u32, 120u32);
        let sep = 60.0_f64.to_radians();
        let lens = Lens::fisheye(w, h, 100.0, 100.0, 80.0, 60.0, [0.0; 4]);
        let truth = Calibration::new(
            vec![lens.clone(), lens.clone()],
            CameraRig::dual_yaw(sep, 0.05),
            Framing::default(),
        );
        let rev = truth.source_correspondence(1, 0).unwrap();
        let texture = |[u, v]: [f64; 2]| -> u8 {
            let val = 0.5
                + 0.22 * (23.0 * u + 19.0 * v).sin()
                + 0.18 * (41.0 * u - 31.0 * v).cos()
                + 0.10 * (13.0 * u * v + 53.0 * v).sin();
            (val.clamp(0.0, 1.0) * 255.0).round() as u8
        };
        let mut left_nv12 = vec![128u8; (w * h * 3 / 2) as usize];
        let mut right_nv12 = vec![128u8; (w * h * 3 / 2) as usize];
        for i in 0..(w * h) as usize {
            let uv = [
                ((i as u32 % w) as f64 + 0.5) / f64::from(w),
                ((i as u32 / w) as f64 + 0.5) / f64::from(h),
            ];
            left_nv12[i] = texture(uv);
            right_nv12[i] = rev.map(uv).map_or(128, texture);
        }

        let enc_cfg = EncoderConfig {
            encoder_name: Some("ffv1".into()),
            container: reco_io::output::Container::Mkv,
            gop_size: Some(1),
            ..Default::default()
        };
        let write_chapter = |path: &Path, pixels: &[u8], frames: usize| {
            let mut enc = VideoEncoder::open_rendered(path, w, h, (30, 1), &enc_cfg).unwrap();
            for _ in 0..frames {
                enc.consume(OutputFrame {
                    data: pixels,
                    width: w,
                    height: h,
                    format: PixelFormat::Nv12,
                    pts_us: None,
                })
                .unwrap();
            }
            enc.finish().unwrap();
        };

        // Left: 2 chapters (15 + 15 = 30 frames); Right: 3 chapters (10 + 10 + 10 = 30 frames).
        let left_paths = [dir.0.join("L1.mkv"), dir.0.join("L2.mkv")];
        let right_paths = [
            dir.0.join("R1.mkv"),
            dir.0.join("R2.mkv"),
            dir.0.join("R3.mkv"),
        ];
        for p in &left_paths {
            write_chapter(p, &left_nv12, 15);
        }
        for p in &right_paths {
            write_chapter(p, &right_nv12, 10);
        }

        let left_input = FileInput::from_segments(left_paths.to_vec()).unwrap();
        let right_input = FileInput::from_segments(right_paths.to_vec()).unwrap();
        let mut steps = Vec::new();
        let result = calibrate_videos(
            &left_input,
            &right_input,
            CalibrateVideosOptions {
                config: Some(CalibrationConfig {
                    num_frames: 4,
                    skip_start_secs: 0.0,
                    skip_end_secs: 0.0,
                }),
                left_params: Some(lens.clone()),
                right_params: Some(lens),
                sync_offset_us: Some(0),
                ..Default::default()
            },
            &mut |p| steps.push(p.step),
            &AtomicBool::new(false),
        )
        .expect("multi-chapter calibration should succeed");

        result.calibration.validate().unwrap();
        assert_eq!(result.frames_used, 1);
        assert_eq!(result.overlap_checks.len(), 3);
        assert!(steps.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn multi_chapter_audio_sync_recovers_offset_and_drift_across_asymmetric_chapters() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_err()
        {
            return;
        }
        let dir = TestDir::new("multi-chapter-drift");
        let sr = 16_000usize;
        // 120s total so the pre-aligned late drift probe (~106s) exceeds the 60s
        // minimum drift baseline relative to the initial 0..60s lock (~30s).
        let total_secs = 120usize;
        let base_samples = (total_secs + 4) * sr;
        let mut seed = 42_424_242_u32;
        let raw_pcm: Vec<i32> = (0..base_samples)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                i32::from(((seed >> 16) as i16) / 2)
            })
            .collect();
        // Light moving average keeps energy centered in the 300-1500 Hz passband
        // (like real ambient audio) so realistic crystal drift stays coherent over 60s.
        let left_pcm: Vec<i16> = (0..base_samples)
            .map(|i| {
                let lo = i.saturating_sub(7);
                let sum: i32 = raw_pcm[lo..=i].iter().sum();
                (sum / (i - lo + 1) as i32) as i16
            })
            .collect();

        // Synthesize right audio with +0.500s offset at t = 0 and +40 ppm crystal drift:
        // event at left time `t_l` appears at right time `t_r = t_l + 0.500 + 40e-6 * t_l`.
        let offset_0 = 0.500_f64;
        let drift_ppm = 40.0_f64;
        let rate_ratio = 1.0 + drift_ppm * 1e-6;
        let right_pcm: Vec<i16> = (0..(total_secs * sr))
            .map(|i| {
                let t_r = i as f64 / sr as f64;
                let t_l = (t_r - offset_0) / rate_ratio;
                if t_l < 0.0 {
                    return 0;
                }
                let pos = t_l * sr as f64;
                let idx = pos as usize;
                let frac = pos - idx as f64;
                let a = f64::from(*left_pcm.get(idx).unwrap_or(&0));
                let b = f64::from(*left_pcm.get(idx + 1).unwrap_or(&0));
                (a + (b - a) * frac)
                    .round()
                    .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
            })
            .collect();

        let write_wav = |path: &Path, samples: &[i16]| {
            let data_bytes = (samples.len() * 2) as u32;
            let mut buf = Vec::with_capacity(44 + data_bytes as usize);
            buf.extend_from_slice(b"RIFF");
            buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
            buf.extend_from_slice(b"WAVEfmt ");
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&(sr as u32).to_le_bytes());
            buf.extend_from_slice(&((sr * 2) as u32).to_le_bytes());
            buf.extend_from_slice(&2u16.to_le_bytes());
            buf.extend_from_slice(&16u16.to_le_bytes());
            buf.extend_from_slice(b"data");
            buf.extend_from_slice(&data_bytes.to_le_bytes());
            for &s in samples {
                buf.extend_from_slice(&s.to_le_bytes());
            }
            std::fs::write(path, buf).expect("write wav");
        };

        let mux_chapter = |mkv: &Path, wav: &Path, dur_secs: usize| {
            let status = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("color=c=gray:s=64x64:r=30:d={dur_secs}"),
                    "-i",
                    wav.to_str().unwrap(),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-c:a",
                    "pcm_s16le",
                    "-shortest",
                    mkv.to_str().unwrap(),
                ])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .expect("run ffmpeg");
            assert!(status.success());
        };

        // Left: 3 chapters (40s + 40s + 40s). Right: 2 chapters (60s + 60s).
        // Initial 60s lock straddles Left ch0->ch1; late drift probe lands in Left ch2 & Right ch1.
        let mut left_chapters = Vec::new();
        for ch in 0..3 {
            let wav = dir.0.join(format!("l{ch}.wav"));
            let mkv = dir.0.join(format!("l{ch}.mkv"));
            write_wav(&wav, &left_pcm[(ch * 40 * sr)..((ch + 1) * 40 * sr)]);
            mux_chapter(&mkv, &wav, 40);
            left_chapters.push(mkv);
        }
        let mut right_chapters = Vec::new();
        for ch in 0..2 {
            let wav = dir.0.join(format!("r{ch}.wav"));
            let mkv = dir.0.join(format!("r{ch}.mkv"));
            write_wav(&wav, &right_pcm[(ch * 60 * sr)..((ch + 1) * 60 * sr)]);
            mux_chapter(&mkv, &wav, 60);
            right_chapters.push(mkv);
        }

        let left_probe =
            calibration_io::probe_video(&FileInput::from_segments(left_chapters).unwrap()).unwrap();
        let right_probe =
            calibration_io::probe_video(&FileInput::from_segments(right_chapters).unwrap())
                .unwrap();
        assert_eq!(left_probe.total_frames, 120 * 30);
        assert_eq!(right_probe.total_frames, 120 * 30);

        // Direct late 15s probe inside Left ch2 & Right ch1 verifies sub-millisecond
        // chapter-timeline accuracy against the analytical drift model.
        let late = match probe_audio_window(
            &left_probe,
            &right_probe,
            98.0,
            98.5,
            15.0,
            "late check",
            &AtomicBool::new(false),
            &mut |_| {},
        ) {
            Ok(p) => p,
            Err(AudioProbeError::Failed(e)) => panic!("late probe failed: {e}"),
            Err(AudioProbeError::Cancelled) => panic!("unexpected cancel"),
        };
        let expected_late_offset = offset_0 + drift_ppm * 1e-6 * late.time_secs;
        assert!(
            (late.offset_secs - expected_late_offset).abs() < 0.001,
            "late chapter probe offset {:.6}s diverged from analytical {:.6}s at t={:.2}s",
            late.offset_secs,
            expected_late_offset,
            late.time_secs
        );

        let mut pipeline = CalibrationPipeline::new(
            VideoInfo::from_probe(&left_probe),
            VideoInfo::from_probe(&right_probe),
            CalibrationConfig::default(),
        )
        .unwrap();
        sync_from_audio(
            &mut pipeline,
            &left_probe,
            &right_probe,
            &AtomicBool::new(false),
            &mut |_| {},
        )
        .unwrap();

        let offset_us = pipeline.sync_offset_us().unwrap();
        assert!(
            (offset_us - 500_000).abs() < 10_000,
            "expected ~+500_000 us (+0.500s) across asymmetric chapters, got {offset_us}"
        );
        // The 60s initial GCC-PHAT window smears +/-0.5*drift*60s = +/-1.2 ms (~+/-16 ppm over ~75s).
        assert!(
            (pipeline.sync_drift_ppm() - drift_ppm).abs() < 18.0 && pipeline.sync_drift_ppm() > 0.0,
            "expected ~{drift_ppm:+.1} ppm drift across multi-chapter chain, got {:+.2} ppm",
            pipeline.sync_drift_ppm()
        );
    }

    #[test]
    fn mixed_fps_audio_sync_and_frame_extraction_pair_exact_timestamps() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_err()
        {
            return;
        }
        reco_io::init();
        let dir = TestDir::new("mixed_fps_audio_extract");
        let sr = 16_000usize;
        let dur_secs = 12usize;
        let total_samples = dur_secs * sr;

        // Deterministic broadband audio signal with +0.500s right lag.
        let mut seed = 0x51a7_9b23_u64;
        let left_pcm: Vec<i16> = (0..total_samples)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 48) as i16) / 3
            })
            .collect();
        let offset_secs = 0.500_f64;
        let shift = (offset_secs * sr as f64).round() as usize;
        let right_pcm: Vec<i16> = (0..total_samples)
            .map(|i| if i < shift { 0 } else { left_pcm[i - shift] })
            .collect();

        let write_wav = |path: &Path, samples: &[i16]| {
            let data_bytes = (samples.len() * 2) as u32;
            let mut buf = Vec::with_capacity(44 + data_bytes as usize);
            buf.extend_from_slice(b"RIFF");
            buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
            buf.extend_from_slice(b"WAVEfmt ");
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&(sr as u32).to_le_bytes());
            buf.extend_from_slice(&((sr * 2) as u32).to_le_bytes());
            buf.extend_from_slice(&2u16.to_le_bytes());
            buf.extend_from_slice(&16u16.to_le_bytes());
            buf.extend_from_slice(b"data");
            buf.extend_from_slice(&data_bytes.to_le_bytes());
            for &s in samples {
                buf.extend_from_slice(&s.to_le_bytes());
            }
            std::fs::write(path, buf).expect("write wav");
        };

        let l_wav = dir.0.join("l.wav");
        let r_wav = dir.0.join("r.wav");
        write_wav(&l_wav, &left_pcm);
        write_wav(&r_wav, &right_pcm);

        let mux = |mp4: &Path, wav: &Path, fps: u32| {
            let status = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("color=c=gray:s=128x96:r={fps}:d={dur_secs}"),
                    "-i",
                    wav.to_str().unwrap(),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-bf",
                    "2",
                    "-c:a",
                    "aac",
                    "-shortest",
                    mp4.to_str().unwrap(),
                ])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .expect("run ffmpeg");
            assert!(status.success());
        };

        for (tag, l_fps, r_fps) in [("30_60", 30_u32, 60_u32), ("60_30", 60_u32, 30_u32)] {
            let l_mp4 = dir.0.join(format!("l_{tag}.mp4"));
            let r_mp4 = dir.0.join(format!("r_{tag}.mp4"));
            mux(&l_mp4, &l_wav, l_fps);
            mux(&r_mp4, &r_wav, r_fps);

            let lp = calibration_io::probe_video(&FileInput::single(&l_mp4)).unwrap();
            let rp = calibration_io::probe_video(&FileInput::single(&r_mp4)).unwrap();
            assert_eq!(lp.fps_rational, (l_fps, 1));
            assert_eq!(rp.fps_rational, (r_fps, 1));

            let mut pipeline = CalibrationPipeline::new(
                VideoInfo::from_probe(&lp),
                VideoInfo::from_probe(&rp),
                CalibrationConfig {
                    num_frames: 5,
                    skip_start_secs: 1.0,
                    skip_end_secs: 1.0,
                },
            )
            .unwrap();
            assert_eq!(pipeline.output_fps(), 30.0);

            sync_from_audio(
                &mut pipeline,
                &lp,
                &rp,
                &AtomicBool::new(false),
                &mut |_| {},
            )
            .unwrap();
            let offset_us = pipeline.sync_offset_us().unwrap();
            assert!(
                (offset_us - 500_000).abs() < 5_000,
                "{tag}: expected ~+500_000 us, got {offset_us}"
            );

            let (l_idx, r_idx) = pipeline.frame_indices();
            assert_eq!(l_idx.len(), 5);
            assert_eq!(r_idx.len(), 5);
            let l_frames = lp.extract_luma_frames(&l_idx, 128, |_, _| {}).unwrap();
            let r_frames = rp.extract_luma_frames(&r_idx, 128, |_, _| {}).unwrap();
            assert_eq!(l_frames.len(), 5);
            assert_eq!(r_frames.len(), 5);

            // Every extracted pair's presentation timestamps must agree within half the faster
            // camera's frame period (~8.33 ms + container rounding) after removing sync_offset_us.
            for (lf, rf) in l_frames.iter().zip(&r_frames) {
                let skew_us = (rf.timestamp_us - lf.timestamp_us - offset_us).abs();
                assert!(
                    skew_us <= 10_000,
                    "{tag}: extracted pair skew {skew_us} us (l={} us, r={} us, off={offset_us} us)",
                    lf.timestamp_us,
                    rf.timestamp_us
                );
            }
        }
    }
}
