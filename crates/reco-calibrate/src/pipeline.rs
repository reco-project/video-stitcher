//! High-level calibration pipeline orchestrator.
//!
//! [`CalibrationPipeline`] handles the video calibration workflow:
//! explicit optics, audio/gyro sync estimation, decoupled IMU gravity extraction,
//! frame selection, and optimization.

#[cfg(feature = "io")]
use nalgebra::Vector3;
#[cfg(feature = "io")]
use reco_core::calibration::Lens;
#[cfg(feature = "io")]
use std::sync::atomic::AtomicBool;

#[cfg(any(feature = "io", test))]
use crate::audio_sync::ClockSyncEstimate;
use crate::error::CalibrateError;
#[cfg(feature = "io")]
use crate::field_corners::{FieldCornerConstraints, FramingOverride};
use crate::sampling;

#[cfg(any(feature = "io", test))]
const MAX_IMU_TILT_DEG: f64 = 80.0;
/// Maximum rig roll accepted from raw IMU accelerometer gravity.
#[cfg(any(feature = "io", test))]
const MAX_IMU_ROLL_DEG: f64 = 60.0;
/// Diagnostic threshold for logging IMU vs. field-corner framing disagreement.
#[cfg(any(feature = "io", test))]
const MAX_IMU_FIELD_DISAGREEMENT_DEG: f64 = 10.0;
/// Shortest angular difference in degrees between two angles in radians.
#[cfg(any(feature = "io", test))]
fn angle_diff_deg(a: f64, b: f64) -> f64 {
    let d =
        ((a - b) + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
    d.abs().to_degrees()
}

/// Decide whether a capped telemetry scan needs a follow-up scan and at what file fraction.
///
/// Avoids wasting full-file scans on positively identified EIS-quaternion-only streams
/// (e.g., DJI `djmd` or Xtra tracks that emit `GroupId::Quaternion` with zero raw accel/gyro)
/// once enough metadata groups have been inspected, while expanding VBR-truncated accel
/// streams or delayed-IMU streams monotonically against observed coverage.
#[cfg(any(feature = "io", test))]
fn telemetry_rescan_fraction(
    frac: f64,
    skip_secs: f64,
    truncated_by_cap: bool,
    parsed_samples: usize,
    parsed_duration_secs: f64,
    has_quaternion: bool,
    last_accel_secs: Option<f64>,
) -> Option<f64> {
    if frac >= 1.0 || !truncated_by_cap {
        return None;
    }
    match last_accel_secs {
        Some(t_last) if t_last >= skip_secs + 2.0 => None,
        Some(t_last) => {
            let target_secs = skip_secs + 4.0;
            let scaled = if t_last > 0.25 {
                frac * (target_secs / t_last) * 1.4
            } else {
                frac * 4.0
            };
            let next = scaled.max(frac * 2.0).min(1.0);
            Some(if next >= 0.85 {
                1.0
            } else {
                next.clamp(frac, 1.0)
            })
        }
        None => {
            // Positively identified EIS-quaternion-only stream (e.g. DJI djmd / Xtra):
            // once real metadata groups have been decoded without accel, do not rescan.
            if has_quaternion && (parsed_samples >= 30 || parsed_duration_secs >= 2.0) {
                None
            } else {
                Some(1.0)
            }
        }
    }
}

/// Decide the next monotonic file fraction when expanding native gyro for audio-absent sync.
#[cfg(any(feature = "io", test))]
fn gyro_expansion_fraction(
    current_frac: f64,
    dur_secs: f64,
    skip_secs: f64,
    truncated_by_cap: bool,
    gyro_span_secs: f64,
) -> Option<f64> {
    if current_frac >= 1.0 || !truncated_by_cap || gyro_span_secs >= 30.0 {
        return None;
    }
    let avg_est = if dur_secs > 35.0 {
        ((skip_secs + 35.0) * 1.5 / dur_secs).clamp(0.02, 1.0)
    } else {
        1.0
    };
    let observed_est = if gyro_span_secs > 0.5 {
        current_frac * (32.0 / gyro_span_secs) * 1.4
    } else {
        current_frac * 4.0
    };
    let next = avg_est.max(observed_est).max(current_frac * 2.0).min(1.0);
    Some(if next >= 0.85 { 1.0 } else { next })
}

/// Select the chapter index, chapter duration, and chapter-local skip offset for IMU
/// gravity extraction on a (possibly multi-segment) recording given `(start_secs, duration_secs)`.
///
/// When `skip_secs` lands within 2 seconds of an intermediate chapter's end, advances to
/// the start of the next chapter (`local_skip = 0.0`) so gravity averaging sees a full
/// stationary window instead of running past chapter EOF.
#[cfg(any(feature = "io", test))]
fn select_imu_segment(segments: &[(f64, f64)], skip_secs: f64) -> Option<(usize, f64, f64)> {
    if segments.is_empty() {
        return None;
    }
    let skip = if skip_secs.is_finite() && skip_secs > 0.0 {
        skip_secs
    } else {
        0.0
    };
    for (idx, &(seg_start, seg_dur)) in segments.iter().enumerate() {
        if !seg_start.is_finite() || !seg_dur.is_finite() || seg_dur <= 0.0 {
            continue;
        }
        if skip < seg_start + seg_dur {
            let local_skip = (skip - seg_start).max(0.0);
            if local_skip + 2.0 > seg_dur
                && let Some(&(_, next_dur)) = segments.get(idx + 1)
                && next_dur.is_finite()
                && next_dur > 0.0
            {
                return Some((idx + 1, next_dur, 0.0));
            }
            return Some((idx, seg_dur, local_skip));
        }
    }
    let last_idx = segments.len() - 1;
    let (seg_start, seg_dur) = segments[last_idx];
    (seg_start.is_finite() && seg_dur.is_finite() && seg_dur > 0.0)
        .then(|| (last_idx, seg_dur, (skip - seg_start).max(0.0)))
}

/// Apply IMU gravity framing (when no field corners were provided) and final manual overrides.
#[cfg(any(feature = "io", test))]
fn apply_framing_resolution(
    framing: &mut reco_core::calibration::Framing,
    has_field_corners: bool,
    imu_tilt_roll: Option<(f64, f64)>,
    override_angles: crate::field_corners::FramingOverride,
) {
    if let Some((tilt, roll)) = imu_tilt_roll {
        if has_field_corners {
            let dt = angle_diff_deg(tilt, framing.tilt);
            let dr = angle_diff_deg(roll, framing.roll);
            if dt > MAX_IMU_FIELD_DISAGREEMENT_DEG || dr > MAX_IMU_FIELD_DISAGREEMENT_DEG {
                log::warn!(
                    "IMU gravity (tilt={:.1} deg, roll={:.1} deg) disagrees with field-corner framing \
                     (tilt={:.1} deg, roll={:.1} deg) by ({dt:.1} deg, {dr:.1} deg); keeping field-corner framing",
                    tilt.to_degrees(),
                    roll.to_degrees(),
                    framing.tilt.to_degrees(),
                    framing.roll.to_degrees(),
                );
            } else {
                log::info!(
                    "IMU gravity confirms field-corner framing (delta tilt={dt:.1} deg, roll={dr:.1} deg)"
                );
            }
        } else {
            log::info!(
                "IMU rig framing: tilt={:.1} deg, roll={:.1} deg",
                tilt.to_degrees(),
                roll.to_degrees()
            );
            if tilt.abs() < MAX_IMU_TILT_DEG.to_radians() {
                framing.tilt = tilt;
            } else {
                log::warn!(
                    "rig tilt {:.1} deg exceeds {MAX_IMU_TILT_DEG:.0} deg threshold, ignoring",
                    tilt.to_degrees()
                );
            }
            if roll.abs() < MAX_IMU_ROLL_DEG.to_radians() {
                framing.roll = roll;
            } else {
                log::warn!(
                    "rig roll {:.1} deg exceeds {MAX_IMU_ROLL_DEG:.0} deg threshold, ignoring",
                    roll.to_degrees()
                );
            }
        }
    }
    override_angles.apply(framing);
}
#[cfg(feature = "io")]
use crate::telemetry;
use crate::types::CalibrationConfig;
#[cfg(feature = "io")]
use crate::types::{CalibrationProgress, CalibrationResult, CalibrationStep, LumaFrame};

/// Video metadata provided by the decoder for frame selection and sync.
#[derive(Debug, Clone)]
pub(crate) struct VideoInfo {
    /// Ordered segment metadata (used for chapter-aware IMU telemetry extraction).
    #[cfg(feature = "io")]
    pub(crate) segments: Vec<reco_io::ffmpeg::calibration_io::SegmentProbe>,
    /// Frames per second.
    pub(crate) fps: f64,
    /// Exact rational frame rate `(num, den)`.
    pub(crate) fps_rational: (u32, u32),
    /// Total frame count across all segments.
    pub(crate) total_frames: u64,
}

#[cfg(feature = "io")]
impl VideoInfo {
    pub(crate) fn from_probe(probe: &reco_io::ffmpeg::calibration_io::VideoProbe) -> Self {
        Self {
            segments: probe.segments.clone(),
            fps: probe.fps,
            fps_rational: probe.fps_rational,
            total_frames: probe.total_frames,
        }
    }
}

#[cfg(feature = "io")]
enum GyroFallbackSide {
    /// Segment 0 was already scanned during `extract_imu` and carries native gyro.
    ScannedSeg0 {
        telem: telemetry::TelemetryData,
        scanned_frac: f64,
        local_skip: f64,
    },
    /// `extract_imu` scanned a later segment (`seg_idx > 0`) that carried native gyro;
    /// scan segment 0 lazily only if audio sync fails and gyro sync fallback runs.
    DeferredSeg0,
}

/// Orchestrates the video calibration workflow.
pub(crate) struct CalibrationPipeline {
    left_info: VideoInfo,
    right_info: VideoInfo,
    config: CalibrationConfig,
    #[cfg(feature = "io")]
    left_params: Option<Lens>,
    #[cfg(feature = "io")]
    right_params: Option<Lens>,
    sync_offset_us: Option<i64>,
    sync_drift_ppm: f64,
    /// Initial telemetry state retained only when both cameras expose native hardware gyro,
    /// so audio-absent runs can expand monotonically to a 30s gyro window on segment 0 lazily
    /// without paying that scan cost on normal audio-synced runs.
    #[cfg(feature = "io")]
    gyro_fallback: Option<(GyroFallbackSide, GyroFallbackSide)>,
    /// Measured unit gravity vectors in each camera's optical frame (`+X` right, `+Y` up, `-Z` forward),
    /// rotated into rig space after `direct::calibrate()` resolves `R_rig2cam[0..2]`.
    #[cfg(feature = "io")]
    left_gravity_cam: Option<Vector3<f64>>,
    #[cfg(feature = "io")]
    right_gravity_cam: Option<Vector3<f64>>,
    /// Optional field-corner constraints for rig leveling and blind optical refinement.
    #[cfg(feature = "io")]
    field_corners: Option<FieldCornerConstraints>,
    /// Optional manual framing angle overrides applied last.
    #[cfg(feature = "io")]
    framing_override: FramingOverride,
}

impl CalibrationPipeline {
    /// Create a new pipeline from video metadata and configuration.
    pub(crate) fn new(
        left_info: VideoInfo,
        right_info: VideoInfo,
        config: CalibrationConfig,
    ) -> Result<Self, CalibrateError> {
        let left_fps = left_info.fps;
        let right_fps = right_info.fps;
        if !left_fps.is_finite()
            || left_fps <= 0.0
            || !right_fps.is_finite()
            || right_fps <= 0.0
            || left_info.fps_rational.0 == 0
            || left_info.fps_rational.1 == 0
            || right_info.fps_rational.0 == 0
            || right_info.fps_rational.1 == 0
        {
            return Err(CalibrateError::InvalidConfig(
                "calibration requires positive finite frame rates".into(),
            ));
        }
        Ok(Self {
            left_info,
            right_info,
            config,
            #[cfg(feature = "io")]
            left_params: None,
            #[cfg(feature = "io")]
            right_params: None,
            sync_offset_us: None,
            sync_drift_ppm: 0.0,
            #[cfg(feature = "io")]
            gyro_fallback: None,
            #[cfg(feature = "io")]
            left_gravity_cam: None,
            #[cfg(feature = "io")]
            right_gravity_cam: None,
            #[cfg(feature = "io")]
            field_corners: None,
            #[cfg(feature = "io")]
            framing_override: FramingOverride::default(),
        })
    }

    /// Set lens profiles manually (loaded by the app from files, UI, etc.).
    #[cfg(feature = "io")]
    pub(crate) fn set_profiles(&mut self, left: Option<Lens>, right: Option<Lens>) {
        self.left_params = left;
        self.right_params = right;
    }

    /// Set optional field-corner constraints for leveling and blind optical refinement.
    #[cfg(feature = "io")]
    pub(crate) fn set_field_corners(&mut self, field_corners: Option<FieldCornerConstraints>) {
        self.field_corners = field_corners;
    }

    /// Set optional manual framing overrides (applied last, over field corners and IMU).
    #[cfg(feature = "io")]
    pub(crate) fn set_framing_override(&mut self, framing_override: FramingOverride) {
        self.framing_override = framing_override;
    }

    /// Set sync offset manually (in microseconds), clearing any measured clock drift.
    pub(crate) fn set_sync_offset_us(&mut self, offset_us: i64) {
        self.sync_offset_us = Some(offset_us);
        self.sync_drift_ppm = 0.0;
        #[cfg(feature = "io")]
        {
            self.gyro_fallback = None;
        }
    }

    /// Current sync offset in microseconds.
    #[cfg(feature = "io")]
    pub(crate) fn sync_offset_us(&self) -> Option<i64> {
        self.sync_offset_us
    }

    /// Current measured relative clock drift in parts per million.
    #[cfg(feature = "io")]
    pub(crate) fn sync_drift_ppm(&self) -> f64 {
        self.sync_drift_ppm
    }

    /// Duration of the left recording in seconds.
    #[cfg(feature = "io")]
    pub(crate) fn left_duration_secs(&self) -> f64 {
        self.left_info.segments.last().map_or(
            self.left_info.total_frames as f64 / self.left_info.fps,
            |s| s.start_secs + s.duration_secs,
        )
    }

    /// Duration of the right recording in seconds.
    #[cfg(feature = "io")]
    pub(crate) fn right_duration_secs(&self) -> f64 {
        self.right_info.segments.last().map_or(
            self.right_info.total_frames as f64 / self.right_info.fps,
            |s| s.start_secs + s.duration_secs,
        )
    }

    /// Output pairing cadence in FPS (`min(left_fps, right_fps)`).
    #[cfg(feature = "io")]
    pub(crate) fn output_fps(&self) -> f64 {
        self.left_info.fps.min(self.right_info.fps)
    }

    /// Extract per-camera IMU gravity vectors and optional native-gyro sync fallback.
    /// Always decoupled from `--sync-offset-ms` so manual-offset runs still receive gravity leveling.
    #[cfg(feature = "io")]
    pub(crate) fn extract_imu(
        &mut self,
        interrupted: &AtomicBool,
        on_progress: &mut dyn FnMut(&CalibrationProgress),
    ) {
        struct ImuScanResult {
            seg_idx: usize,
            data: Option<(f64, telemetry::TelemetryData, f64)>,
        }
        let skip = self.config.skip_start_secs;
        let extract_one = |info: &VideoInfo,
                           side: &str,
                           on_progress: &mut dyn FnMut(&CalibrationProgress)|
         -> Option<ImuScanResult> {
            if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            let seg_bounds: Vec<(f64, f64)> = info
                .segments
                .iter()
                .map(|s| (s.start_secs, s.duration_secs))
                .collect();
            let (seg_idx, seg_dur, local_skip) = select_imu_segment(&seg_bounds, skip)?;
            let path = &info.segments[seg_idx].path;
            CalibrationProgress::emit(
                on_progress,
                CalibrationStep::Probing,
                format!("Reading {side} camera telemetry"),
            );
            if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            let mut current_frac = if seg_dur > 30.0 {
                // Initial scan covers only the gravity window (`local_skip..local_skip+4s` with
                // 1.5x VBR headroom). If audio sync later fails and both cameras expose native
                // gyro, `apply_gyro_sync_fallback` expands monotonically to a 30s gyro window.
                ((local_skip + 4.0) * 1.5 / seg_dur).clamp(0.002, 1.0)
            } else {
                1.0
            };
            let mut current =
                match telemetry::extract(path, current_frac, interrupted, &mut |pct| {
                    CalibrationProgress::emit(
                        on_progress,
                        CalibrationStep::Probing,
                        format!("Reading {side} camera telemetry ({pct}%)"),
                    );
                }) {
                    Ok(t) => t,
                    Err(telemetry::TelemetryError::Cancelled) => return None,
                    Err(e) => {
                        log::debug!("{side} IMU extraction skipped for {}: {e}", path.display());
                        return Some(ImuScanResult {
                            seg_idx,
                            data: None,
                        });
                    }
                };
            for _ in 0..4 {
                if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                let Some(next_frac) = telemetry_rescan_fraction(
                    current_frac,
                    local_skip,
                    current.truncated_by_cap,
                    current.parsed_samples,
                    current.parsed_duration_secs,
                    current.has_quaternion,
                    current.accel.last().map(|s| s.t),
                ) else {
                    break;
                };
                if next_frac <= current_frac {
                    break;
                }
                CalibrationProgress::emit(
                    on_progress,
                    CalibrationStep::Probing,
                    format!("Expanding {side} camera telemetry scan"),
                );
                if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                match telemetry::extract(path, next_frac, interrupted, &mut |pct| {
                    CalibrationProgress::emit(
                        on_progress,
                        CalibrationStep::Probing,
                        format!("Expanding {side} camera telemetry scan ({pct}%)"),
                    );
                }) {
                    Ok(expanded) => {
                        current = expanded;
                        current_frac = next_frac;
                    }
                    Err(telemetry::TelemetryError::Cancelled) => return None,
                    Err(_) => break,
                }
            }
            Some(ImuScanResult {
                seg_idx,
                data: Some((local_skip, current, current_frac)),
            })
        };
        let left_telem = extract_one(&self.left_info, "left", on_progress);
        let right_telem = extract_one(&self.right_info, "right", on_progress);
        self.left_gravity_cam = left_telem
            .as_ref()
            .and_then(|res| res.data.as_ref())
            .and_then(|(local_skip, t, _)| telemetry::camera_gravity_cam_frame(t, *local_skip));
        self.right_gravity_cam = right_telem
            .as_ref()
            .and_then(|res| res.data.as_ref())
            .and_then(|(local_skip, t, _)| telemetry::camera_gravity_cam_frame(t, *local_skip));
        let to_fallback = |res: Option<ImuScanResult>| {
            let ImuScanResult { seg_idx, data } = res?;
            if seg_idx > 0 {
                // Segment 0 has not been inspected yet; do not gate gyro fallback on a later
                // chapter's telemetry availability.
                return Some(GyroFallbackSide::DeferredSeg0);
            }
            let (local_skip, telem, scanned_frac) = data?;
            telem
                .has_native_gyro
                .then_some(GyroFallbackSide::ScannedSeg0 {
                    telem,
                    scanned_frac,
                    local_skip,
                })
        };
        if let (Some(left_side), Some(right_side)) =
            (to_fallback(left_telem), to_fallback(right_telem))
        {
            self.gyro_fallback = Some((left_side, right_side));
        }
    }

    /// Estimate and apply a native-gyro sync offset as an audio-absent fallback.
    ///
    /// Lazily scans/expands segment 0's telemetry monotonically against observed gyro coverage
    /// until 30s of native gyro or EOF is reached so both cameras correlate from `t = 0`.
    #[cfg(feature = "io")]
    pub(crate) fn apply_gyro_sync_fallback(
        &mut self,
        interrupted: &AtomicBool,
        on_progress: &mut dyn FnMut(&CalibrationProgress),
    ) -> Option<i64> {
        let (left_state, right_state) = self.gyro_fallback.take()?;
        let load_and_expand = |info: &VideoInfo,
                               side: &str,
                               state: GyroFallbackSide,
                               on_progress: &mut dyn FnMut(&CalibrationProgress)|
         -> Option<telemetry::TelemetryData> {
            let seg0 = info.segments.first()?;
            let seg0_dur = seg0.duration_secs;
            let (mut telem, mut current_frac, local_skip) = match state {
                GyroFallbackSide::ScannedSeg0 {
                    telem,
                    scanned_frac,
                    local_skip,
                } => (telem, scanned_frac, local_skip),
                GyroFallbackSide::DeferredSeg0 => {
                    if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                        return None;
                    }
                    CalibrationProgress::emit(
                        on_progress,
                        CalibrationStep::AudioSync,
                        format!("Reading {side} camera gyroscope for sync fallback"),
                    );
                    if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                        return None;
                    }
                    let init_frac = if seg0_dur > 35.0 {
                        (35.0 * 1.5 / seg0_dur).clamp(0.02, 1.0)
                    } else {
                        1.0
                    };
                    let initial =
                        telemetry::extract(&seg0.path, init_frac, interrupted, &mut |pct| {
                            CalibrationProgress::emit(
                                on_progress,
                                CalibrationStep::AudioSync,
                                format!(
                                    "Reading {side} camera gyroscope for sync fallback ({pct}%)"
                                ),
                            );
                        })
                        .ok()?;
                    if !initial.has_native_gyro {
                        return None;
                    }
                    (initial, init_frac, 0.0)
                }
            };
            for _ in 0..4 {
                if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                let gyro_span = telem
                    .gyro
                    .first()
                    .zip(telem.gyro.last())
                    .map_or(0.0, |(a, b)| b.t - a.t);
                let Some(next_frac) = gyro_expansion_fraction(
                    current_frac,
                    seg0_dur,
                    local_skip,
                    telem.truncated_by_cap,
                    gyro_span,
                ) else {
                    break;
                };
                if next_frac <= current_frac {
                    break;
                }
                CalibrationProgress::emit(
                    on_progress,
                    CalibrationStep::AudioSync,
                    format!("Reading {side} camera gyroscope for sync fallback"),
                );
                if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                match telemetry::extract(&seg0.path, next_frac, interrupted, &mut |pct| {
                    CalibrationProgress::emit(
                        on_progress,
                        CalibrationStep::AudioSync,
                        format!("Reading {side} camera gyroscope for sync fallback ({pct}%)"),
                    );
                }) {
                    Ok(expanded) => {
                        telem = expanded;
                        current_frac = next_frac;
                    }
                    Err(_) => break,
                }
            }
            Some(telem)
        };
        let lt = load_and_expand(&self.left_info, "left", left_state, on_progress)?;
        let rt = load_and_expand(&self.right_info, "right", right_state, on_progress)?;
        if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let off = telemetry::estimate_sync_offset(&lt, &rt)?;
        let offset_us = (-off * 1_000_000.0).round() as i64;
        let sync = reco_core::calibration::FrameSync::with_offset_us(offset_us).ok()?;
        log::info!(
            "IMU native gyro sync fallback: {off:.3}s -> {:+.3} ms",
            sync.offset_ms()
        );
        self.sync_offset_us = Some(sync.offset_us());
        self.sync_drift_ppm = 0.0;
        Some(sync.offset_us())
    }

    /// Record a multi-probe audio clock-sync estimate.
    #[cfg(any(feature = "io", test))]
    pub(crate) fn apply_audio_sync(&mut self, est: ClockSyncEstimate) -> i64 {
        let offset_us = est.aligned_offset_us();
        let drift_ppm = if est.drift_ppm == 0.0 {
            0.0
        } else {
            est.drift_ppm
        };
        log::info!(
            "audio sync: offset_0={:.4}s ({:+.3} ms at overlap start), drift={:+.2} ppm, confidence={:.1}σ",
            est.offset_0_secs,
            offset_us as f64 / 1000.0,
            drift_ppm,
            est.confidence,
        );
        if drift_ppm.abs() > 50.0 {
            log::info!(
                "audio sync measured significant clock drift ({:+.1} ppm, ~{:.1} right frames/hour); saved to calibration for drift-compensated stitching",
                drift_ppm,
                drift_ppm.abs() * 1e-6 * 3600.0 * self.right_info.fps
            );
        }
        self.sync_offset_us = Some(offset_us);
        self.sync_drift_ppm = drift_ppm;
        #[cfg(feature = "io")]
        {
            self.gyro_fallback = None;
        }
        offset_us
    }

    /// Compute frame indices for both cameras with sync offset and clock-drift slip applied.
    pub(crate) fn frame_indices(&self) -> (Vec<u64>, Vec<u64>) {
        let Some(offset_us) = self.sync_offset_us else {
            return (vec![], vec![]);
        };
        let Ok(sync) = reco_core::calibration::FrameSync::new(offset_us, self.sync_drift_ppm)
        else {
            return (vec![], vec![]);
        };
        let Ok(schedule) = reco_core::calibration::PairingSchedule::new(
            &[self.left_info.fps_rational, self.right_info.fps_rational],
            sync,
        ) else {
            return (vec![], vec![]);
        };
        let total = schedule
            .aligned_frame_count(&[self.left_info.total_frames, self.right_info.total_frames]);
        let output_fps = schedule.output_fps().unwrap_or(self.left_info.fps);
        let base_indices = sampling::select_frame_indices(
            total,
            output_fps,
            self.config.num_frames,
            self.config.skip_start_secs,
            self.config.skip_end_secs,
        );

        base_indices
            .into_iter()
            .filter_map(|index| {
                let left = schedule.camera_frame(0, index)?;
                let right = schedule.camera_frame(1, index)?;
                Some((left, right))
            })
            .unzip()
    }

    /// Run the calibration pipeline on extracted frame pairs.
    #[cfg(feature = "io")]
    pub(crate) fn calibrate(
        &self,
        interrupted: &std::sync::atomic::AtomicBool,
        frames: &[(LumaFrame, LumaFrame)],
        on_progress: &mut dyn FnMut(&CalibrationProgress),
    ) -> Result<CalibrationResult, CalibrateError> {
        self.config.validate()?;

        let offset_us = self.sync_offset_us.ok_or_else(|| {
            CalibrateError::InvalidConfig("video sync offset is unresolved".into())
        })?;
        let mut result = crate::direct::calibrate_with_progress(
            frames,
            [self.left_params.as_ref(), self.right_params.as_ref()],
            self.field_corners.as_ref(),
            interrupted,
            &mut |detail| {
                CalibrationProgress::emit(on_progress, CalibrationStep::Optimizing, detail)
            },
        )?;
        if let Some(rig) = result.calibration.projection.camera_rig()
            && rig.cameras.len() >= 2
        {
            if rig.cameras[0].is_inverted()
                && rig.cameras[1].is_inverted()
                && (self.left_gravity_cam.is_some_and(|g| g.y < -0.5)
                    || self.right_gravity_cam.is_some_and(|g| g.y < -0.5))
            {
                return Err(CalibrateError::Alignment(
                    "left and right videos appear swapped (IMU gravity shows upright cameras, \
                     but their overlap matched in reverse order); swap the input videos and retry"
                        .into(),
                ));
            }
            let rots = [rig.cameras[0].r_rig_to_cam(), rig.cameras[1].r_rig_to_cam()];
            let imu_tilt_roll = telemetry::rig_framing_from_gravity(
                &rots,
                &[self.left_gravity_cam, self.right_gravity_cam],
            );
            apply_framing_resolution(
                &mut result.calibration.framing,
                self.field_corners.is_some(),
                imu_tilt_roll,
                self.framing_override,
            );
        } else {
            self.framing_override.apply(&mut result.calibration.framing);
        }
        result.calibration.sync_offset_us = offset_us;
        result.calibration.sync_drift_ppm = self.sync_drift_ppm;
        result
            .calibration
            .validate()
            .map_err(|e| CalibrateError::Alignment(e.to_string()))?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampled_indices(
        left_count: u64,
        right_count: u64,
        offset_frames: i64,
    ) -> (Vec<u64>, Vec<u64>) {
        let info = |total_frames| VideoInfo {
            #[cfg(feature = "io")]
            segments: vec![reco_io::ffmpeg::calibration_io::SegmentProbe {
                path: "unused.mp4".into(),
                start_frame: 0,
                frames: total_frames,
                start_secs: 0.0,
                duration_secs: total_frames as f64 / 30.0,
            }],
            fps: 30.0,
            fps_rational: (30, 1),
            total_frames,
        };
        let mut pipeline = CalibrationPipeline::new(
            info(left_count),
            info(right_count),
            CalibrationConfig::default(),
        )
        .unwrap();
        let offset_us = reco_core::calibration::FrameSync::from_frames(offset_frames, (30, 1), 0.0)
            .map_or(offset_frames, |s| s.offset_us());
        pipeline.set_sync_offset_us(offset_us);
        pipeline.frame_indices()
    }

    #[test]
    fn synchronized_sampling_overlap_edges_and_zero_offset() {
        for (left_count, right_count, offset) in [
            (100, 100, 70),
            (100, 100, -70),
            (60, 100, 70),
            (100, 60, -70),
        ] {
            let (left, right) = sampled_indices(left_count, right_count, offset);
            assert!(!left.is_empty());
            assert_eq!(left.len(), right.len());
            for (l, r) in left.into_iter().zip(right) {
                assert!(l < left_count && r < right_count);
                assert_eq!(r as i128 - l as i128, offset as i128);
            }
        }
        for offset in [100, -100, 101, -101, i64::MAX, i64::MIN] {
            let (left, right) = sampled_indices(100, 100, offset);
            assert!(left.is_empty() && right.is_empty(), "offset {offset}");
        }
        assert_eq!(sampled_indices(100, 100, 99), (vec![0], vec![99]));
        assert_eq!(sampled_indices(100, 100, -99), (vec![99], vec![0]));
        let config = CalibrationConfig::default();
        let expected = sampling::select_frame_indices(
            100,
            30.0,
            config.num_frames,
            config.skip_start_secs,
            config.skip_end_secs,
        );
        assert_eq!(sampled_indices(100, 150, 0), (expected.clone(), expected));
    }

    #[test]
    fn varied_clip_lengths_keep_pairs_in_bounds_and_order() {
        for left_count in [0, 1, 2, 17, 63, 100, 1000, u64::MAX] {
            for right_count in [0, 1, 2, 17, 63, 100, 1000, u64::MAX] {
                for offset in [
                    -1001,
                    -100,
                    -63,
                    -1,
                    0,
                    1,
                    63,
                    100,
                    1001,
                    i64::MIN,
                    i64::MAX,
                ] {
                    let (left, right) = sampled_indices(left_count, right_count, offset);
                    assert_eq!(left.len(), right.len());
                    assert!(left.windows(2).all(|p| p[0] < p[1]));
                    assert!(right.windows(2).all(|p| p[0] < p[1]));
                    for (l, r) in left.into_iter().zip(right) {
                        assert!(l < left_count && r < right_count);
                        assert_eq!(r as i128 - l as i128, offset as i128);
                    }
                }
            }
        }
    }

    #[test]
    fn drift_compensated_sampling_applies_audio_drift_slip() {
        let info = |total_frames| VideoInfo {
            #[cfg(feature = "io")]
            segments: vec![reco_io::ffmpeg::calibration_io::SegmentProbe {
                path: "unused.mp4".into(),
                start_frame: 0,
                frames: total_frames,
                start_secs: 0.0,
                duration_secs: total_frames as f64 / 30.0,
            }],
            fps: 30.0,
            fps_rational: (30, 1),
            total_frames,
        };
        let mut pipeline = CalibrationPipeline::new(
            info(90_000),
            info(90_000),
            CalibrationConfig {
                num_frames: 4,
                skip_start_secs: 0.0,
                skip_end_secs: 0.0,
            },
        )
        .unwrap();
        let est = ClockSyncEstimate {
            offset_0_secs: 0.5,
            drift_ppm: -37.7,
            confidence: 35.0,
        };
        let offset_us = pipeline.apply_audio_sync(est);
        assert_eq!(offset_us, 500_000);
        assert!((pipeline.sync_drift_ppm + 37.7).abs() < 1e-12);

        let sync = reco_core::calibration::FrameSync::new(offset_us, est.drift_ppm).unwrap();
        let schedule =
            reco_core::calibration::PairingSchedule::new(&[(30, 1), (30, 1)], sync).unwrap();
        let (left, right) = pipeline.frame_indices();
        assert_eq!(left.len(), 4);
        assert_eq!(right.len(), 4);
        // Every sampled pair must match PairingSchedule's drift-slipped right frame, and later
        // confirmation frames slip further from the initial +15 offset.
        for (&l, &r) in left.iter().zip(&right) {
            assert_eq!(
                r,
                schedule.camera_frame(1, l).unwrap(),
                "calibration pair at l={l} must match drift-compensated PairingSchedule"
            );
        }
        assert!(
            (right[3] as i64 - left[3] as i64) < (right[0] as i64 - left[0] as i64),
            "late confirmation pair must accumulate more negative drift slip than early pair"
        );

        // Manual offset override clears measured drift.
        let manual_us = reco_core::calibration::FrameSync::from_frames(7, (30, 1), 0.0)
            .unwrap()
            .offset_us();
        pipeline.set_sync_offset_us(manual_us);
        assert_eq!(pipeline.sync_drift_ppm, 0.0);
        let (left, right) = pipeline.frame_indices();
        for (l, r) in left.into_iter().zip(right) {
            assert_eq!(r as i64 - l as i64, 7);
        }
    }

    #[test]
    fn framing_resolution_enforces_raised_imu_gates_and_override_precedence() {
        use crate::field_corners::FramingOverride;
        use reco_core::calibration::Framing;

        // Steep 45 deg mast tilt and 35 deg roll are accepted from IMU (above legacy 25 deg cap).
        let mut f = Framing::default();
        apply_framing_resolution(
            &mut f,
            false,
            Some((45.0_f64.to_radians(), -35.0_f64.to_radians())),
            FramingOverride::default(),
        );
        assert!((f.tilt - 45.0_f64.to_radians()).abs() < 1e-12);
        assert!((f.roll - (-35.0_f64).to_radians()).abs() < 1e-12);

        // Extreme gimbal-adjacent tilt (>= 80 deg) or roll (>= 60 deg) is ignored.
        let mut f_extreme = Framing::default();
        apply_framing_resolution(
            &mut f_extreme,
            false,
            Some((85.0_f64.to_radians(), 65.0_f64.to_radians())),
            FramingOverride::default(),
        );
        assert_eq!(f_extreme, Framing::default());

        // Field corners take precedence over IMU, while manual overrides win over both.
        let mut f_fc = Framing {
            yaw: 0.12,
            tilt: 0.30,
            roll: -0.05,
        };
        apply_framing_resolution(
            &mut f_fc,
            true,
            Some((0.50, 0.20)),
            FramingOverride {
                yaw: None,
                tilt: Some(0.22),
                roll: None,
            },
        );
        assert!((f_fc.yaw - 0.12).abs() < 1e-12);
        assert!((f_fc.tilt - 0.22).abs() < 1e-12);
        assert!((f_fc.roll - (-0.05)).abs() < 1e-12);
    }

    #[test]
    fn telemetry_rescan_skips_eis_quaternion_only_and_expands_vbr_and_delayed_imu() {
        // Positively identified EIS-quaternion-only stream (e.g. DJI djmd): do NOT rescan.
        assert_eq!(
            telemetry_rescan_fraction(0.05, 5.0, true, 1200, 60.0, true, None),
            None
        );
        assert_eq!(
            telemetry_rescan_fraction(0.05, 5.0, true, 50, 0.0, true, None),
            None
        );
        // Non-quaternion metadata groups (e.g. delayed hardware IMU starting after cap) MUST rescan.
        assert_eq!(
            telemetry_rescan_fraction(0.05, 5.0, true, 180, 6.0, false, None),
            Some(1.0)
        );
        // Uncapped pass (e.g. trailer format or short clip) never rescans.
        assert_eq!(
            telemetry_rescan_fraction(0.05, 5.0, false, 0, 0.0, false, None),
            None
        );
        // Capped pass that found zero metadata groups falls back to full scan once.
        assert_eq!(
            telemetry_rescan_fraction(0.05, 5.0, true, 0, 0.0, false, None),
            Some(1.0)
        );
        // Accel present and past `skip + 2.0s` needs no rescan.
        assert_eq!(
            telemetry_rescan_fraction(0.05, 10.0, true, 200, 15.0, false, Some(12.5)),
            None
        );
        // Front-loaded VBR clip whose accel stopped short of `skip + 2.0s` expands proportionally.
        let next =
            telemetry_rescan_fraction(0.05, 30.0, true, 200, 25.0, false, Some(25.0)).unwrap();
        assert!(
            next > 0.09 && next < 0.20,
            "expected targeted rescan fraction, got {next}"
        );
        // Lazy gyro expansion on a 2.2x front-loaded VBR clip expands monotonically past 30s.
        let g1 = gyro_expansion_fraction(0.005, 1800.0, 2.0, true, 4.0).unwrap();
        assert!(g1 > 0.04, "expected observed-rate gyro expansion, got {g1}");
        let g2 = gyro_expansion_fraction(g1, 1800.0, 2.0, true, 24.0).unwrap();
        assert!(g2 > g1, "expected monotonic expansion past 24s, got {g2}");
        assert_eq!(gyro_expansion_fraction(g2, 1800.0, 2.0, true, 31.0), None);
    }

    #[test]
    fn select_imu_segment_handles_chapter_boundaries_and_end_margin() {
        // Three chapters: [0..600s), [600..1200s), [1200..1500s).
        let segs = [(0.0, 600.0), (600.0, 600.0), (1200.0, 300.0)];
        assert_eq!(select_imu_segment(&[], 0.0), None);
        assert_eq!(select_imu_segment(&[(0.0, 0.0)], 0.0), None);

        // Normal skips inside chapter 0 and chapter 1.
        assert_eq!(select_imu_segment(&segs, 0.0), Some((0, 600.0, 0.0)));
        assert_eq!(select_imu_segment(&segs, -5.0), Some((0, 600.0, 0.0)));
        assert_eq!(select_imu_segment(&segs, f64::NAN), Some((0, 600.0, 0.0)));
        assert_eq!(select_imu_segment(&segs, 725.0), Some((1, 600.0, 125.0)));

        // Within 2s of an intermediate chapter's end advances cleanly to the next chapter.
        assert_eq!(select_imu_segment(&segs, 599.0), Some((1, 600.0, 0.0)));

        // Within 2s of the final chapter stays in the final chapter.
        assert_eq!(select_imu_segment(&segs, 1499.0), Some((2, 300.0, 299.0)));

        // Past EOF stays on the final chapter with local offset past duration.
        assert_eq!(select_imu_segment(&segs, 1600.0), Some((2, 300.0, 400.0)));
    }

    #[cfg(feature = "io")]
    #[test]
    fn extract_imu_defers_seg0_gyro_fallback_when_later_chapter_has_no_telemetry() {
        let info = |prefix: &str| VideoInfo {
            segments: vec![
                reco_io::ffmpeg::calibration_io::SegmentProbe {
                    path: format!("/nonexistent/{prefix}_ch0.mp4").into(),
                    start_frame: 0,
                    frames: 18_000,
                    start_secs: 0.0,
                    duration_secs: 600.0,
                },
                reco_io::ffmpeg::calibration_io::SegmentProbe {
                    path: format!("/nonexistent/{prefix}_ch1.mp4").into(),
                    start_frame: 18_000,
                    frames: 18_000,
                    start_secs: 600.0,
                    duration_secs: 600.0,
                },
            ],
            fps: 30.0,
            fps_rational: (30, 1),
            total_frames: 36_000,
        };
        let mut pipeline = CalibrationPipeline::new(
            info("left"),
            info("right"),
            CalibrationConfig {
                num_frames: 4,
                skip_start_secs: 700.0,
                skip_end_secs: 0.0,
            },
        )
        .unwrap();
        pipeline.extract_imu(&AtomicBool::new(false), &mut |_| {});
        assert!(
            matches!(
                pipeline.gyro_fallback,
                Some((
                    GyroFallbackSide::DeferredSeg0,
                    GyroFallbackSide::DeferredSeg0
                ))
            ),
            "unreadable later chapter must still defer segment-0 gyro fallback"
        );
    }

    #[test]
    fn pipeline_accepts_mixed_fps_and_rejects_invalid_rates() {
        let info = |fps: f64, fps_rational: (u32, u32), total_frames: u64| VideoInfo {
            #[cfg(feature = "io")]
            segments: vec![reco_io::ffmpeg::calibration_io::SegmentProbe {
                path: "unused.mp4".into(),
                start_frame: 0,
                frames: total_frames,
                start_secs: 0.0,
                duration_secs: total_frames as f64 / fps,
            }],
            fps,
            fps_rational,
            total_frames,
        };
        let from_rat =
            |r: (u32, u32), frames: u64| info(f64::from(r.0) / f64::from(r.1), r, frames);

        // Matching, equivalent NTSC/container, and arbitrary mixed-FPS pairs succeed in both orders.
        for (a, b) in [
            ((60_000, 1001), (19_001, 317)),
            ((30_000, 1001), (2997, 100)),
            ((30, 1), (60, 1)),
            ((24, 1), (60, 1)),
            ((30_000, 1001), (60_000, 1001)),
            ((30_000, 1001), (30, 1)),
        ] {
            assert!(
                CalibrationPipeline::new(
                    from_rat(a, 120),
                    from_rat(b, 240),
                    CalibrationConfig::default()
                )
                .is_ok()
            );
            assert!(
                CalibrationPipeline::new(
                    from_rat(b, 240),
                    from_rat(a, 120),
                    CalibrationConfig::default()
                )
                .is_ok()
            );
        }

        // Mixed-FPS frame_indices() matches PairingSchedule in both camera orders with offset + drift.
        for (l_rat, r_rat, l_tot, r_tot, offset_us, drift_ppm) in [
            ((30, 1), (60, 1), 300_u64, 600_u64, 250_000_i64, 500.0_f64),
            ((60, 1), (30, 1), 600_u64, 300_u64, -250_000_i64, -500.0_f64),
            ((24, 1), (60, 1), 240_u64, 600_u64, 12_500_i64, 0.0_f64),
        ] {
            let mut pipe = CalibrationPipeline::new(
                from_rat(l_rat, l_tot),
                from_rat(r_rat, r_tot),
                CalibrationConfig {
                    num_frames: 6,
                    skip_start_secs: 1.0,
                    skip_end_secs: 1.0,
                },
            )
            .unwrap();
            pipe.apply_audio_sync(ClockSyncEstimate {
                offset_0_secs: if offset_us < 0 {
                    (offset_us as f64 / 1e6) * (1.0 + drift_ppm * 1e-6)
                } else {
                    offset_us as f64 / 1e6
                },
                drift_ppm,
                confidence: 20.0,
            });
            let (l_idx, r_idx) = pipe.frame_indices();
            assert_eq!(l_idx.len(), 6);
            assert_eq!(r_idx.len(), 6);
            let sync = reco_core::calibration::FrameSync::new(
                pipe.sync_offset_us.unwrap(),
                pipe.sync_drift_ppm,
            )
            .unwrap();
            let sched =
                reco_core::calibration::PairingSchedule::new(&[l_rat, r_rat], sync).unwrap();
            let out_fps = sched.output_fps().unwrap();
            let total = sched.aligned_frame_count(&[l_tot, r_tot]);
            let expected_base = sampling::select_frame_indices(total, out_fps, 6, 1.0, 1.0);
            for (i, &n) in expected_base.iter().enumerate() {
                assert_eq!(l_idx[i], sched.camera_frame(0, n).unwrap());
                assert_eq!(r_idx[i], sched.camera_frame(1, n).unwrap());
                assert!(l_idx[i] < l_tot && r_idx[i] < r_tot);
            }
        }

        // Non-positive, zero-rational, or non-finite frame rates remain rejected.
        for (l, r) in [
            (info(0.0, (0, 1), 120), info(0.0, (0, 1), 120)),
            (info(30.0, (30, 0), 120), from_rat((30, 1), 120)),
            (info(-30.0, (30, 1), 120), info(-30.0, (30, 1), 120)),
            (info(f64::NAN, (30, 1), 120), from_rat((30, 1), 120)),
            (from_rat((30, 1), 120), info(f64::INFINITY, (30, 1), 120)),
        ] {
            let (lf, rf) = (l.fps, r.fps);
            assert!(
                matches!(
                    CalibrationPipeline::new(l, r, CalibrationConfig::default()),
                    Err(CalibrateError::InvalidConfig(_))
                ),
                "expected InvalidConfig for ({lf}, {rf})"
            );
        }
    }

    #[cfg(feature = "io")]
    #[test]
    fn asymmetric_ntsc_mp4_mkv_chains_calibrate_in_both_chapter_orders() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_err()
        {
            return;
        }
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = TempDirGuard(
            std::env::temp_dir().join(format!("reco-pipeline-ntsc-asym-{}", std::process::id())),
        );
        std::fs::create_dir_all(&dir.0).unwrap();
        let mp4 = dir.0.join("ntsc.mp4");
        let mkv = dir.0.join("ntsc.mkv");
        for out in [&mp4, &mkv] {
            let status = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=gray:s=64x64:r=60000/1001:d=2",
                    "-frames:v",
                    "120",
                    "-c:v",
                    "libx264",
                    "-g",
                    "30",
                    "-bf",
                    "0",
                    out.to_str().unwrap(),
                ])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .expect("run ffmpeg");
            assert!(status.success());
        }

        let mp4_first = reco_io::ffmpeg::calibration_io::probe_video(
            &reco_io::FileInput::from_segments(vec![mp4.clone(), mkv.clone()]).unwrap(),
        )
        .unwrap();
        let mkv_first = reco_io::ffmpeg::calibration_io::probe_video(
            &reco_io::FileInput::from_segments(vec![mkv, mp4]).unwrap(),
        )
        .unwrap();
        assert_eq!(mp4_first.total_frames, 240);
        assert_eq!(mkv_first.total_frames, 240);
        assert_ne!(
            mp4_first.fps, mkv_first.fps,
            "MP4 and MKV 60000/1001 fixtures should expose distinct quantized rates"
        );

        assert!(
            CalibrationPipeline::new(
                VideoInfo::from_probe(&mp4_first),
                VideoInfo::from_probe(&mkv_first),
                CalibrationConfig::default(),
            )
            .is_ok()
        );
        assert!(
            CalibrationPipeline::new(
                VideoInfo::from_probe(&mkv_first),
                VideoInfo::from_probe(&mp4_first),
                CalibrationConfig::default(),
            )
            .is_ok()
        );
    }
}
