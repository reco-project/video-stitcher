//! High-level calibration pipeline orchestrator.
//!
//! [`CalibrationPipeline`] handles the video calibration workflow:
//! explicit optics, sync estimation, frame selection, and optimization.

use reco_core::calibration::Lens;

#[cfg(feature = "io")]
use crate::audio_sync;
use crate::error::CalibrateError;
use crate::types::CalibrationConfig;
#[cfg(feature = "io")]
use crate::types::{CalibrationResult, Yuv420pFrame};
use crate::{sampling, telemetry};

/// Video metadata provided by the decoder for frame selection and sync.
#[derive(Debug, Clone)]
pub(crate) struct VideoInfo {
    /// Path to the video file (used for IMU telemetry extraction only).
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
    left_params: Option<Lens>,
    right_params: Option<Lens>,
    sync_offset_frames: Option<i64>,
    /// Rig tilt in radians (forward lean from vertical).
    rig_tilt: f64,
    /// Rig roll in radians (lateral lean).
    rig_roll: f64,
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
            left_params: None,
            right_params: None,
            sync_offset_frames: None,
            rig_tilt: 0.0,
            rig_roll: 0.0,
        })
    }

    /// Set lens profiles manually (loaded by the app from files, UI, etc.).
    pub(crate) fn set_profiles(&mut self, left: Option<Lens>, right: Option<Lens>) {
        self.left_params = left;
        self.right_params = right;
    }

    /// Set sync offset manually (in frames).
    pub(crate) fn set_sync_offset(&mut self, frames: i64) {
        self.sync_offset_frames = Some(frames);
    }

    /// Current sync offset in frames.
    #[cfg(feature = "io")]
    pub(crate) fn sync_offset(&self) -> Option<i64> {
        self.sync_offset_frames
    }

    /// Estimate sync offset and rig framing from IMU telemetry.
    pub(crate) fn imu_sync(&mut self) -> Result<Option<i64>, CalibrateError> {
        if !telemetry::has_native_gyro(&self.left_info.path) {
            log::info!(
                "IMU sync skipped: camera has no native gyroscope (quaternion-derived \
                 gyro produces unreliable sync). Falling back to audio sync."
            );
            return Ok(None);
        }

        let left_telem = telemetry::extract(&self.left_info.path).map_err(|e| {
            log::warn!(
                "left telemetry extraction failed for {}: {e}",
                self.left_info.path.display()
            );
            CalibrateError::InvalidConfig("left IMU extraction failed".into())
        })?;
        let right_telem = telemetry::extract(&self.right_info.path).map_err(|e| {
            log::warn!(
                "right telemetry extraction failed for {}: {e}",
                self.right_info.path.display()
            );
            CalibrateError::InvalidConfig("right IMU extraction failed".into())
        })?;

        let skip = self.config.skip_start_secs;
        let fps = self.left_info.fps;

        let sync_computed = telemetry::estimate_sync_offset(&left_telem, &right_telem).map(|off| {
            let frames = (-off * fps).round() as i64;
            log::info!("IMU sync offset: {off:.3}s = {frames} frames");
            frames
        });
        let rig_tilt_new = telemetry::rig_tilt(&left_telem, skip);
        let left_roll = telemetry::gravity_vector(&left_telem, skip).map(|g| g[2].atan2(g[0]));
        let right_roll = telemetry::gravity_vector(&right_telem, skip).map(|g| g[2].atan2(g[0]));

        if let Some(frames) = sync_computed {
            self.sync_offset_frames = Some(frames);
        }

        if let Some(tilt) = rig_tilt_new {
            log::info!("rig tilt: {:.1} deg", tilt.to_degrees());
            if tilt.abs() < 25.0_f64.to_radians() {
                self.rig_tilt = tilt;
            } else {
                log::warn!(
                    "rig tilt {:.1} deg exceeds 25 deg threshold, ignoring",
                    tilt.to_degrees()
                );
            }
        }

        if let (Some(lr), Some(rr)) = (left_roll, right_roll) {
            let avg = (lr - rr) / 2.0;
            log::info!(
                "rig roll: left={:.1} deg, right={:.1} deg, avg={:.1} deg",
                lr.to_degrees(),
                rr.to_degrees(),
                avg.to_degrees()
            );
            if avg.abs() < 25.0_f64.to_radians() {
                self.rig_roll = avg;
            } else {
                log::warn!(
                    "rig roll {:.1} deg exceeds 25 deg threshold, ignoring",
                    avg.to_degrees()
                );
            }
        }

        Ok(sync_computed)
    }

    /// Estimate sync offset from audio cross-correlation.
    #[cfg(feature = "io")]
    pub(crate) fn audio_sync(
        &mut self,
        left_samples: &[i16],
        right_samples: &[i16],
        sample_rate: u32,
    ) -> Result<i64, CalibrateError> {
        let result = audio_sync::correlate(left_samples, right_samples, sample_rate, 30.0)
            .map_err(|e| CalibrateError::InvalidConfig(format!("audio sync failed: {e}")))?;

        let frames = result.offset_frames_rounded(self.left_info.fps);
        log::info!(
            "audio sync: {:.4}s = {} frames (confidence={:.0})",
            result.offset_secs,
            frames,
            result.confidence,
        );
        self.sync_offset_frames = Some(frames);
        Ok(frames)
    }

    /// Compute frame indices for both cameras with sync offset applied.
    pub(crate) fn frame_indices(&self) -> (Vec<u64>, Vec<u64>) {
        let Some(frames) = self.sync_offset_frames else {
            return (vec![], vec![]);
        };
        let offset = frames.unsigned_abs();
        let (left_start, right_start) = if frames < 0 { (offset, 0) } else { (0, offset) };
        let total = self
            .left_info
            .total_frames
            .saturating_sub(left_start)
            .min(self.right_info.total_frames.saturating_sub(right_start));
        let base_indices = sampling::select_frame_indices(
            total,
            self.left_info.fps,
            self.config.num_frames,
            self.config.skip_start_secs,
            self.config.skip_end_secs,
        );

        base_indices
            .into_iter()
            .map(|index| (index + left_start, index + right_start))
            .unzip()
    }

    /// Run the calibration pipeline on extracted frame pairs.
    #[cfg(feature = "io")]
    pub(crate) fn calibrate(
        &self,
        interrupted: &std::sync::atomic::AtomicBool,
        frames: &[(Yuv420pFrame, Yuv420pFrame)],
    ) -> Result<CalibrationResult, CalibrateError> {
        self.config.validate()?;

        let offset = self.sync_offset_frames.ok_or_else(|| {
            CalibrateError::InvalidConfig("video sync offset is unresolved".into())
        })?;
        let mut result = crate::direct::calibrate(
            frames,
            [self.left_params.as_ref(), self.right_params.as_ref()],
            interrupted,
        )?;
        result.calibration.framing.tilt = self.rig_tilt;
        result.calibration.framing.roll = self.rig_roll;
        result.calibration.sync_offset = offset;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampled_indices(left_count: u64, right_count: u64, offset: i64) -> (Vec<u64>, Vec<u64>) {
        let info = |total_frames| VideoInfo {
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
    #[ignore = "requires RECO_TEST_FOOTAGE with GoPro HERO10 source videos"]
    fn manually_supplied_optics_do_not_disable_native_imu_sync() {
        let footage = std::env::var_os("RECO_TEST_FOOTAGE").expect("set RECO_TEST_FOOTAGE");
        let video = |side: &str| VideoInfo {
            path: std::path::Path::new(&footage)
                .join("gopro-hero10")
                .join(format!("{side}_4k.mp4")),
            fps: 30.0,
            total_frames: 7500,
        };
        let mut pipeline =
            CalibrationPipeline::new(video("left"), video("right"), CalibrationConfig::default())
                .unwrap();
        assert!(pipeline.left_info.path.is_file() && pipeline.right_info.path.is_file());
        let lens = Lens::fisheye(5312, 2988, 2500.0, 2500.0, 2656.0, 1494.0, [0.0; 4]);
        pipeline.set_profiles(Some(lens.clone()), Some(lens));
        let offset = pipeline.imu_sync().unwrap();
        assert_eq!(pipeline.sync_offset_frames, offset);
        assert!(
            offset.is_some() || pipeline.rig_tilt != 0.0 || pipeline.rig_roll != 0.0,
            "native IMU sync must populate offset or rig orientation even with manual lenses"
        );
    }

    #[test]
    fn synchronized_sampling_overlap_edges_and_zero_offset() {
        // Both offset directions sample only overlapping frames.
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

        // Non-overlapping clips and signed extremes return no samples.
        for offset in [100, -100, 101, -101, i64::MAX, i64::MIN] {
            let (left, right) = sampled_indices(100, 100, offset);
            assert!(left.is_empty() && right.is_empty(), "offset {offset}");
        }

        // One shared frame is a valid pair.
        assert_eq!(sampled_indices(100, 100, 99), (vec![0], vec![99]));
        assert_eq!(sampled_indices(100, 100, -99), (vec![99], vec![0]));

        // Zero offset matches select_frame_indices on the shorter clip.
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
}
