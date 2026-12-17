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
    /// Path to the video file (used for IMU telemetry extraction only).
    #[cfg(feature = "io")]
    pub(crate) path: std::path::PathBuf,
    /// Frames per second.
    pub(crate) fps: f64,
    /// Total frame count (estimated from duration * fps).
    pub(crate) total_frames: u64,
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
    sync_offset_frames: Option<i64>,
    sync_drift_ppm: f64,
    /// Initial telemetry (plus scanned file fraction) retained only when both cameras expose
    /// native hardware gyro, so audio-absent runs can expand monotonically to a 30s gyro
    /// window lazily without paying that scan cost on normal audio-synced runs.
    #[cfg(feature = "io")]
    gyro_fallback: Option<(
        (telemetry::TelemetryData, f64),
        (telemetry::TelemetryData, f64),
    )>,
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
        let fps = left_info.fps;
        if !fps.is_finite() || fps <= 0.0 || fps != right_info.fps {
            return Err(CalibrateError::InvalidConfig(
                "frame-index synchronization requires matching frame rates".into(),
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
            sync_offset_frames: None,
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

    /// Set sync offset manually (in frames), clearing any measured clock drift.
    pub(crate) fn set_sync_offset(&mut self, frames: i64) {
        self.sync_offset_frames = Some(frames);
        self.sync_drift_ppm = 0.0;
        #[cfg(feature = "io")]
        {
            self.gyro_fallback = None;
        }
    }

    /// Current sync offset in frames.
    #[cfg(feature = "io")]
    pub(crate) fn sync_offset(&self) -> Option<i64> {
        self.sync_offset_frames
    }

    /// Current measured relative clock drift in parts per million.
    #[cfg(feature = "io")]
    pub(crate) fn sync_drift_ppm(&self) -> f64 {
        self.sync_drift_ppm
    }

    /// Duration of the left recording in seconds.
    #[cfg(feature = "io")]
    pub(crate) fn left_duration_secs(&self) -> f64 {
        self.left_info.total_frames as f64 / self.left_info.fps
    }

    /// Duration of the right recording in seconds.
    #[cfg(feature = "io")]
    pub(crate) fn right_duration_secs(&self) -> f64 {
        self.right_info.total_frames as f64 / self.right_info.fps
    }

    /// Video frame rate in FPS.
    #[cfg(feature = "io")]
    pub(crate) fn fps(&self) -> f64 {
        self.left_info.fps
    }

    /// Extract per-camera IMU gravity vectors and optional native-gyro sync fallback.
    /// Always decoupled from `--sync-offset` so manual-offset runs still receive gravity leveling.
    #[cfg(feature = "io")]
    pub(crate) fn extract_imu(
        &mut self,
        interrupted: &AtomicBool,
        on_progress: &mut dyn FnMut(&CalibrationProgress),
    ) {
        let skip = self.config.skip_start_secs;
        let extract_one = |info: &VideoInfo,
                           side: &str,
                           on_progress: &mut dyn FnMut(&CalibrationProgress)|
         -> Option<(telemetry::TelemetryData, f64)> {
            if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            CalibrationProgress::emit(
                on_progress,
                CalibrationStep::Probing,
                format!("Reading {side} camera telemetry"),
            );
            if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            let dur = info.total_frames as f64 / info.fps;
            let mut current_frac = if dur > 30.0 {
                // Initial scan covers only the gravity window (`skip..skip+4s` with 1.5x VBR
                // headroom). If audio sync later fails and both cameras expose native gyro,
                // `apply_gyro_sync_fallback` expands monotonically to a 30s gyro window.
                ((skip + 4.0) * 1.5 / dur).clamp(0.002, 1.0)
            } else {
                1.0
            };
            let mut current =
                match telemetry::extract(&info.path, current_frac, interrupted, &mut |pct| {
                    CalibrationProgress::emit(
                        on_progress,
                        CalibrationStep::Probing,
                        format!("Reading {side} camera telemetry ({pct}%)"),
                    );
                }) {
                    Ok(t) => t,
                    Err(e) => {
                        log::debug!(
                            "{side} IMU extraction skipped for {}: {e}",
                            info.path.display()
                        );
                        return None;
                    }
                };
            for _ in 0..4 {
                if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                let Some(next_frac) = telemetry_rescan_fraction(
                    current_frac,
                    skip,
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
                match telemetry::extract(&info.path, next_frac, interrupted, &mut |pct| {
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
            Some((current, current_frac))
        };
        let left_telem = extract_one(&self.left_info, "left", on_progress);
        let right_telem = extract_one(&self.right_info, "right", on_progress);
        self.left_gravity_cam = left_telem
            .as_ref()
            .and_then(|(t, _)| telemetry::camera_gravity_cam_frame(t, skip));
        self.right_gravity_cam = right_telem
            .as_ref()
            .and_then(|(t, _)| telemetry::camera_gravity_cam_frame(t, skip));
        if let (Some((lt, lf)), Some((rt, rf))) = (left_telem, right_telem)
            && lt.has_native_gyro
            && rt.has_native_gyro
        {
            self.gyro_fallback = Some(((lt, lf), (rt, rf)));
        }
    }

    /// Estimate and apply a native-gyro sync offset as an audio-absent fallback.
    ///
    /// Lazily expands the telemetry scan monotonically against observed gyro coverage
    /// until 30s of native gyro or EOF is reached.
    #[cfg(feature = "io")]
    pub(crate) fn apply_gyro_sync_fallback(
        &mut self,
        interrupted: &AtomicBool,
        on_progress: &mut dyn FnMut(&CalibrationProgress),
    ) -> Option<i64> {
        let ((mut lt, mut lf), (mut rt, mut rf)) = self.gyro_fallback.take()?;
        let skip = self.config.skip_start_secs;
        let maybe_expand =
            |info: &VideoInfo,
             side: &str,
             telem: &mut telemetry::TelemetryData,
             current_frac: &mut f64,
             on_progress: &mut dyn FnMut(&CalibrationProgress)| {
                let dur = info.total_frames as f64 / info.fps;
                for _ in 0..4 {
                    if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let gyro_span = telem
                        .gyro
                        .first()
                        .zip(telem.gyro.last())
                        .map_or(0.0, |(a, b)| b.t - a.t);
                    let Some(next_frac) = gyro_expansion_fraction(
                        *current_frac,
                        dur,
                        skip,
                        telem.truncated_by_cap,
                        gyro_span,
                    ) else {
                        return;
                    };
                    if next_frac <= *current_frac {
                        return;
                    }
                    CalibrationProgress::emit(
                        on_progress,
                        CalibrationStep::AudioSync,
                        format!("Reading {side} camera gyroscope for sync fallback"),
                    );
                    if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    match telemetry::extract(&info.path, next_frac, interrupted, &mut |pct| {
                        CalibrationProgress::emit(
                            on_progress,
                            CalibrationStep::AudioSync,
                            format!("Reading {side} camera gyroscope for sync fallback ({pct}%)"),
                        );
                    }) {
                        Ok(expanded) => {
                            *telem = expanded;
                            *current_frac = next_frac;
                        }
                        Err(_) => return,
                    }
                }
            };
        maybe_expand(&self.left_info, "left", &mut lt, &mut lf, on_progress);
        maybe_expand(&self.right_info, "right", &mut rt, &mut rf, on_progress);
        if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let off = telemetry::estimate_sync_offset(&lt, &rt)?;
        let frames = (-off * self.left_info.fps).round() as i64;
        log::info!("IMU native gyro sync fallback: {off:.3}s = {frames} frames");
        self.sync_offset_frames = Some(frames);
        self.sync_drift_ppm = 0.0;
        Some(frames)
    }

    /// Record a multi-probe audio clock-sync estimate.
    #[cfg(any(feature = "io", test))]
    pub(crate) fn apply_audio_sync(&mut self, est: ClockSyncEstimate) -> i64 {
        let frames = est.offset_frames_rounded(self.left_info.fps);
        let drift_ppm = if est.drift_ppm == 0.0 {
            0.0
        } else {
            est.drift_ppm
        };
        log::info!(
            "audio sync: offset_0={:.4}s ({frames} frames at overlap start), drift={:+.2} ppm, confidence={:.1}σ",
            est.offset_0_secs,
            drift_ppm,
            est.confidence,
        );
        if drift_ppm.abs() > 50.0 {
            log::info!(
                "audio sync measured significant clock drift ({:+.1} ppm, ~{:.1} frames/hour); saved to calibration for drift-compensated stitching",
                drift_ppm,
                drift_ppm.abs() * 1e-6 * 3600.0 * self.left_info.fps
            );
        }
        self.sync_offset_frames = Some(frames);
        self.sync_drift_ppm = drift_ppm;
        #[cfg(feature = "io")]
        {
            self.gyro_fallback = None;
        }
        frames
    }

    /// Compute frame indices for both cameras with sync offset and clock-drift slip applied.
    pub(crate) fn frame_indices(&self) -> (Vec<u64>, Vec<u64>) {
        let Some(frames) = self.sync_offset_frames else {
            return (vec![], vec![]);
        };
        let Ok(sync) = reco_core::calibration::FrameSync::new(frames, self.sync_drift_ppm) else {
            return (vec![], vec![]);
        };
        let total =
            sync.aligned_frame_count(self.left_info.total_frames, self.right_info.total_frames);
        let base_indices = sampling::select_frame_indices(
            total,
            self.left_info.fps,
            self.config.num_frames,
            self.config.skip_start_secs,
            self.config.skip_end_secs,
        );

        base_indices
            .into_iter()
            .filter_map(|index| {
                let left = sync.camera_frame(2, 0, index)?;
                let right = sync.camera_frame(2, 1, index)?;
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

        let offset = self.sync_offset_frames.ok_or_else(|| {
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
        result.calibration.sync_offset = offset;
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

    fn sampled_indices(left_count: u64, right_count: u64, offset: i64) -> (Vec<u64>, Vec<u64>) {
        let info = |total_frames| VideoInfo {
            #[cfg(feature = "io")]
            path: "unused.mp4".into(),
            fps: 30.0,
            total_frames,
        };
        let mut pipeline = CalibrationPipeline::new(
            info(left_count),
            info(right_count),
            CalibrationConfig::default(),
        )
        .unwrap();
        pipeline.set_sync_offset(offset);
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
            path: "unused.mp4".into(),
            fps: 30.0,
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
        let frames = pipeline.apply_audio_sync(est);
        assert_eq!(frames, 15);
        assert!((pipeline.sync_drift_ppm + 37.7).abs() < 1e-12);

        let sync = reco_core::calibration::FrameSync::new(frames, est.drift_ppm).unwrap();
        let (left, right) = pipeline.frame_indices();
        assert_eq!(left.len(), 4);
        assert_eq!(right.len(), 4);
        // Every sampled pair must match FrameSync's drift-slipped right frame, and later
        // confirmation frames slip further from the initial +15 offset.
        for (&l, &r) in left.iter().zip(&right) {
            assert_eq!(
                r as i64 - l as i64,
                15 + sync.slip_at(l),
                "calibration pair at l={l} must match drift-compensated FrameSync"
            );
        }
        assert!(
            (right[3] as i64 - left[3] as i64) < (right[0] as i64 - left[0] as i64),
            "late confirmation pair must accumulate more negative drift slip than early pair"
        );

        // Manual offset override clears measured drift.
        pipeline.set_sync_offset(7);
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
}
