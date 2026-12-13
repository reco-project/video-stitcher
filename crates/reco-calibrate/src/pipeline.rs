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
use crate::sampling;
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
    /// Optional native-gyro offset computed during IMU extraction (audio-absent fallback).
    #[cfg(feature = "io")]
    gyro_sync_frames: Option<i64>,
    /// Measured unit gravity vectors in each camera's optical frame (`+X` right, `+Y` up, `-Z` forward),
    /// rotated into rig space after `direct::calibrate()` resolves `R_rig2cam[0..2]`.
    #[cfg(feature = "io")]
    left_gravity_cam: Option<Vector3<f64>>,
    #[cfg(feature = "io")]
    right_gravity_cam: Option<Vector3<f64>>,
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
            gyro_sync_frames: None,
            #[cfg(feature = "io")]
            left_gravity_cam: None,
            #[cfg(feature = "io")]
            right_gravity_cam: None,
        })
    }

    /// Set lens profiles manually (loaded by the app from files, UI, etc.).
    #[cfg(feature = "io")]
    pub(crate) fn set_profiles(&mut self, left: Option<Lens>, right: Option<Lens>) {
        self.left_params = left;
        self.right_params = right;
    }

    /// Set sync offset manually (in frames), clearing any measured clock drift.
    pub(crate) fn set_sync_offset(&mut self, frames: i64) {
        self.sync_offset_frames = Some(frames);
        self.sync_drift_ppm = 0.0;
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
         -> Option<telemetry::TelemetryData> {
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
            let frac = if dur > 45.0 {
                // Include 1.5x VBR headroom so front-loaded bitrate never truncates before `skip`.
                ((skip + 40.0) * 1.5 / dur).clamp(0.05, 1.0)
            } else {
                1.0
            };
            let first = match telemetry::extract(&info.path, frac, interrupted, &mut |pct| {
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
            // If a capped VBR scan stopped before `skip + 2.0s` or missed trailer samples,
            // fall back once to a full scan so gravity/gyro are never silently truncated.
            let need_full = frac < 1.0
                && !interrupted.load(std::sync::atomic::Ordering::Relaxed)
                && (first.accel.is_empty() || first.accel.last().is_some_and(|s| s.t < skip + 2.0));
            if need_full {
                CalibrationProgress::emit(
                    on_progress,
                    CalibrationStep::Probing,
                    format!("Scanning full {side} camera telemetry"),
                );
                if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                match telemetry::extract(&info.path, 1.0, interrupted, &mut |pct| {
                    CalibrationProgress::emit(
                        on_progress,
                        CalibrationStep::Probing,
                        format!("Scanning full {side} camera telemetry ({pct}%)"),
                    );
                }) {
                    Ok(full) => Some(full),
                    Err(telemetry::TelemetryError::Cancelled) => None,
                    Err(_) => Some(first),
                }
            } else {
                Some(first)
            }
        };
        let left_telem = extract_one(&self.left_info, "left", on_progress);
        let right_telem = extract_one(&self.right_info, "right", on_progress);
        self.left_gravity_cam = left_telem
            .as_ref()
            .and_then(|t| telemetry::camera_gravity_cam_frame(t, skip));
        self.right_gravity_cam = right_telem
            .as_ref()
            .and_then(|t| telemetry::camera_gravity_cam_frame(t, skip));
        if let (Some(lt), Some(rt)) = (left_telem.as_ref(), right_telem.as_ref())
            && lt.has_native_gyro
            && rt.has_native_gyro
        {
            self.gyro_sync_frames = telemetry::estimate_sync_offset(lt, rt).map(|off| {
                let frames = (-off * self.left_info.fps).round() as i64;
                log::info!("IMU native gyro sync fallback ready: {off:.3}s = {frames} frames");
                frames
            });
        }
    }

    /// Apply the previously extracted native-gyro sync offset as an audio-absent fallback.
    #[cfg(feature = "io")]
    pub(crate) fn apply_gyro_sync_fallback(&mut self) -> Option<i64> {
        let frames = self.gyro_sync_frames?;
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
            if let Some((tilt, roll)) = telemetry::rig_framing_from_gravity(
                &rots,
                &[self.left_gravity_cam, self.right_gravity_cam],
            ) {
                log::info!(
                    "IMU rig framing: tilt={:.1} deg, roll={:.1} deg",
                    tilt.to_degrees(),
                    roll.to_degrees()
                );
                if tilt.abs() < 25.0_f64.to_radians() {
                    result.calibration.framing.tilt = tilt;
                } else {
                    log::warn!(
                        "rig tilt {:.1} deg exceeds 25 deg threshold, ignoring",
                        tilt.to_degrees()
                    );
                }
                if roll.abs() < 25.0_f64.to_radians() {
                    result.calibration.framing.roll = roll;
                } else {
                    log::warn!(
                        "rig roll {:.1} deg exceeds 25 deg threshold, ignoring",
                        roll.to_degrees()
                    );
                }
            }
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
}
