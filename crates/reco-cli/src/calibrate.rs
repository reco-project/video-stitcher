//! CLI arguments and publication policy for the shared video-calibration workflow.

use reco_calibrate::{
    CalibrationConfig,
    video::{CalibrateVideosOptions, calibrate_videos},
};
use std::{path::Path, sync::atomic::AtomicBool};

/// File-calibration inputs and explicit overrides.
#[derive(clap::Args)]
pub(crate) struct Args {
    /// Path to the left camera video file.
    left: String,

    /// Path to the right camera video file.
    right: String,

    /// Path to the left camera lens profile JSON.
    /// Missing profiles are estimated from footage; supplied profiles lock the lens
    /// distortion tail (k2..k4) while trimming per-camera tolerances (fx, k1, cy).
    /// With only one supplied, estimates the other camera's optics.
    #[arg(long)]
    left_profile: Option<String>,

    /// Path to the right camera lens profile JSON.
    /// Independent of --left-profile; a missing side is estimated.
    #[arg(long)]
    right_profile: Option<String>,

    /// Number of frame pairs (1..=16). The first fits; the rest verify alignment.
    #[arg(long, default_value_t = 4)]
    frames: usize,

    /// Frame offset for temporal sync between cameras.
    /// Right frame index minus left frame index for the same event.
    /// Omit to measure timing automatically. Use 0 for synchronized videos.
    #[arg(long, allow_hyphen_values = true)]
    sync_offset: Option<i64>,

    /// Seconds to skip from the start of the recording.
    #[arg(long, default_value_t = 0.0)]
    skip_start: f64,

    /// Seconds to skip from the end of the video (e.g. teardown).
    #[arg(long, default_value_t = 0.0)]
    skip_end: f64,

    /// Save a candidate even when independent checks require visual review. Invalid fits still fail.
    #[arg(long)]
    accept_unconfirmed: bool,

    /// Output calibration JSON file path.
    #[arg(short, long, default_value = "match.json")]
    output: String,
}

#[cfg(feature = "profiling")]
impl Args {
    /// Register all inputs, outputs, and derived files referenced by `reco calibrate`.
    pub(crate) fn collect_protected_paths(&self, protected: &mut crate::profiling::ProtectedPaths) {
        protected.push_ffmpeg_path(&self.left);
        protected.push_ffmpeg_path(&self.right);
        let output = Path::new(&self.output);
        protected.push_atomic_save_target(output);
        protected.push_literal(review_report_path(output));
        if let Some(ref p) = self.left_profile {
            protected.push_literal(p);
        }
        if let Some(ref p) = self.right_profile {
            protected.push_literal(p);
        }
    }
}

/// Derived review report path written when calibration requires visual verification.
pub(crate) fn review_report_path(output: &Path) -> std::path::PathBuf {
    let mut report = output.as_os_str().to_os_string();
    report.push(".review.json");
    std::path::PathBuf::from(report)
}

/// Fit through the same workflow as the desktop consumer.
pub(crate) fn run_calibrate(args: Args, interrupted: &AtomicBool) -> anyhow::Result<()> {
    let load = |path: Option<&str>| -> anyhow::Result<_> {
        path.map(|path| reco_calibrate::lens_database::load_from_file(Path::new(path)))
            .transpose()
            .map_err(Into::into)
    };
    let result = calibrate_videos(
        Path::new(&args.left),
        Path::new(&args.right),
        CalibrateVideosOptions {
            left_params: load(args.left_profile.as_deref())?,
            right_params: load(args.right_profile.as_deref())?,
            config: Some(CalibrationConfig {
                num_frames: args.frames,
                skip_start_secs: args.skip_start,
                skip_end_secs: args.skip_end,
            }),
            sync_offset: args.sync_offset,
        },
        &mut |progress| eprintln!("[{}] {}", progress.step, progress.detail),
        interrupted,
    )
    .map_err(|error| match error {
        reco_calibrate::video::CalibrateVideosError::TimingRequired => anyhow::anyhow!(
            "Could not determine synchronization from IMU or audio. Rerun with --sync-offset <frames> (right frame minus left frame for the same event). Use 0 if the videos are synchronized."
        ),
        other => other.into(),
    })?;
    let metadata = reco_io::calibration_archive::metadata_now(
        lens_profile_id(args.left_profile.as_deref(), args.right_profile.as_deref()),
        vec![path_basename(&args.left), path_basename(&args.right)],
    );
    publish_result(
        &result,
        Path::new(&args.output),
        args.accept_unconfirmed,
        metadata,
    )?;
    print_results(&result, &args.output, args.frames);
    Ok(())
}

/// Normalize a path string to its portable file basename (falling back to the raw string).
fn path_basename(raw: &str) -> String {
    Path::new(raw)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| raw.to_owned())
}

/// Derive a single metadata lens profile identifier from optional left/right CLI profile paths.
pub(crate) fn lens_profile_id(left: Option<&str>, right: Option<&str>) -> Option<String> {
    let left = left.map(path_basename);
    let right = right.map(path_basename);
    match (left, right) {
        (Some(l), Some(r)) if l == r => Some(l),
        (Some(l), Some(r)) => Some(format!("left:{l}, right:{r}")),
        (Some(l), None) => Some(format!("left:{l}")),
        (None, Some(r)) => Some(format!("right:{r}")),
        (None, None) => None,
    }
}

fn publish_result(
    result: &reco_calibrate::CalibrationResult,
    output: &Path,
    accept_unconfirmed: bool,
    metadata: reco_core::calibration::CalibrationMetadata,
) -> anyhow::Result<()> {
    if let reco_calibrate::CalibrationAssessment::NeedsReview { reason, .. } = &result.assessment
        && !accept_unconfirmed
    {
        // A report retains the candidate without publishing it as an active calibration.
        let report = review_report_path(output);
        std::fs::write(&report, serde_json::to_string_pretty(&result)?)?;
        anyhow::bail!(
            "{reason} Candidate and measurements: {}. Requested output was not modified.",
            report.display()
        );
    }

    reco_io::calibration_archive::save_with_archive(&result.calibration, output, metadata)?;
    Ok(())
}

fn print_results(result: &reco_calibrate::CalibrationResult, output: &str, total_pairs: usize) {
    eprintln!("\nCalibration results:");
    eprintln!("  Output:          {output}");
    eprintln!("  Frames used:     {}/{total_pairs}", result.frames_used);
    eprintln!("  Total matches:   {}", result.total_matches);
    eprintln!("  Assessment:      {:?}", result.assessment);
    eprintln!("\nPlacement parameters (S² CameraRig):");
    let rig = result
        .calibration
        .projection
        .camera_rig()
        .expect("stereo calibration produces a CameraRig projection");
    eprintln!(
        "  framing: yaw={:.4}, tilt={:.4}, roll={:.4} rad",
        result.calibration.framing.yaw,
        result.calibration.framing.tilt,
        result.calibration.framing.roll,
    );
    for (idx, cam) in rig.cameras.iter().enumerate() {
        eprintln!(
            "  camera[{idx}]: rot=[{:.5}, {:.5}, {:.5}] rad, seam_bias={:.4} rad",
            cam.rotation[0], cam.rotation[1], cam.rotation[2], cam.seam_bias_rad,
        );
    }
    eprintln!("  blend_width_rad: {:.4}", rig.blend_width_rad);

    for (i, check) in result.overlap_checks.iter().enumerate() {
        eprintln!(
            "  Independent pair {}: {} matches, median {:?}px, p95 {:?}px",
            i + 1,
            check.matches,
            check.median_pixels,
            check.p95_pixels
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_calibrate::{CalibrationAssessment, CalibrationResult};
    use reco_core::calibration::{Calibration, CalibrationMetadata, Framing, Lens};
    use reco_core::projection::CameraRig;

    #[test]
    fn explicit_zero_is_distinct_from_automatic_timing() {
        use clap::Parser;
        #[derive(Parser)]
        struct Command {
            #[command(flatten)]
            args: Args,
        }
        let defaults = Command::try_parse_from(["calibrate", "left.mp4", "right.mp4"])
            .unwrap()
            .args;
        assert_eq!(defaults.sync_offset, None);
        let explicit =
            Command::try_parse_from(["calibrate", "left.mp4", "right.mp4", "--sync-offset", "0"])
                .unwrap()
                .args;
        assert_eq!(explicit.sync_offset, Some(0));
        for obsolete in ["--estimate-optics", "--no-auto-imu"] {
            assert!(
                Command::try_parse_from(["calibrate", "left.mp4", "right.mp4", obsolete]).is_err()
            );
        }
    }

    #[test]
    fn review_report_preserves_active_file_until_explicit_acceptance() {
        let directory = std::env::temp_dir().join(format!(
            "reco-calibration-publication-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&directory).unwrap();
        let output = directory.join("calibration.json");
        std::fs::write(&output, "original document").unwrap();
        let mut result = CalibrationResult {
            calibration: Calibration::new(
                vec![Lens::fisheye(64, 64, 40.0, 40.0, 32.0, 32.0, [0.0; 4]); 2],
                CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
                Framing {
                    yaw: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                },
            ),
            total_matches: 24,
            frames_used: 1,
            assessment: CalibrationAssessment::NeedsReview {
                reason: "insufficient evidence".into(),
                diagnostics: reco_calibrate::ReviewDiagnostics {
                    passing_pairs: 0,
                    total_pairs: 0,
                    failing_gates: vec![reco_calibrate::ReviewGate::NoVerificationPairs],
                },
            },
            overlap_checks: vec![],
            left_lens_profile: None,
            right_lens_profile: None,
        };
        let meta1 = CalibrationMetadata {
            saved_at: "2026-05-01T10:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: lens_profile_id(Some("lens.json"), Some("lens.json")),
            source_footage: vec!["left.mp4".into(), "right.mp4".into()],
        };
        let error = publish_result(&result, &output, false, meta1.clone()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Requested output was not modified")
        );
        assert_eq!(
            std::fs::read_to_string(&output).unwrap(),
            "original document"
        );
        let report = directory.join("calibration.json.review.json");
        let candidate: CalibrationResult =
            serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
        assert_eq!(candidate.calibration, result.calibration);
        assert_eq!(candidate.assessment, result.assessment);

        // First accepted publication writes metadata and omits empty archive.
        publish_result(&result, &output, true, meta1.clone()).unwrap();
        let first_saved = Calibration::from_file(&output).unwrap();
        assert!(first_saved.same_parameters(&result.calibration));
        assert_eq!(first_saved.metadata, Some(meta1.clone()));
        assert!(first_saved.archive.is_empty());

        // Second publication replaces the file and archives the first run.
        let prior_roll = result.calibration.framing.roll;
        result.assessment = CalibrationAssessment::Confirmed;
        result.calibration.framing.roll = 0.1;
        let meta2 = CalibrationMetadata {
            saved_at: "2026-05-02T12:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: lens_profile_id(Some("left.json"), Some("right.json")),
            source_footage: vec!["left2.mp4".into(), "right2.mp4".into()],
        };
        publish_result(&result, &output, false, meta2.clone()).unwrap();
        let second_saved = Calibration::from_file(&output).unwrap();
        assert!(second_saved.same_parameters(&result.calibration));
        assert_eq!(second_saved.metadata, Some(meta2));
        assert_eq!(second_saved.archive.len(), 1);
        assert_eq!(second_saved.archive[0].archived_at, "2026-05-02T12:00:00Z");
        assert_eq!(second_saved.archive[0].metadata, Some(meta1));
        assert_eq!(second_saved.archive[0].framing.roll, prior_roll);

        std::fs::remove_file(output).unwrap();
        std::fs::remove_file(report).unwrap();
        std::fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn metadata_helpers_normalize_file_paths_to_basenames() {
        assert_eq!(path_basename("/home/alice/footage/left.mp4"), "left.mp4");
        assert_eq!(path_basename("right.mp4"), "right.mp4");
        assert_eq!(
            lens_profile_id(
                Some("/home/alice/profiles/gopro.json"),
                Some("/tmp/other/gopro.json"),
            ),
            Some("gopro.json".into())
        );
        assert_eq!(
            lens_profile_id(Some("/a/left.json"), Some("/b/right.json")),
            Some("left:left.json, right:right.json".into())
        );
        assert_eq!(
            lens_profile_id(Some("/a/left.json"), None),
            Some("left:left.json".into())
        );
        assert_eq!(
            lens_profile_id(None, Some("/b/right.json")),
            Some("right:right.json".into())
        );
        assert_eq!(lens_profile_id(None, None), None);
    }
}
