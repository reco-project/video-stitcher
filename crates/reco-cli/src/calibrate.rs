//! CLI arguments and publication policy for the shared video-calibration workflow.

use anyhow::Context;
use reco_calibrate::{
    CalibrationConfig, FramingOverride,
    video::{
        CalibrateVideosOptions, CornerCoord, FileInput, RefineVideoOptions, SourceCoord,
        VideoFieldCorners, calibrate_videos, refine_video_with_field_corners,
    },
};
use std::{path::Path, str::FromStr, sync::atomic::AtomicBool};

/// File-calibration inputs and explicit overrides.
#[derive(clap::Args)]
pub(crate) struct Args {
    /// Path to the left camera video file (chain segments with `;`, as for `stitch`).
    left: String,

    /// Path to the right camera video file (chain segments with `;`, as for `stitch`).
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

    /// Temporal offset in milliseconds for syncing cameras.
    /// Positive: right started earlier (skip right leading media).
    /// Negative: left started earlier (skip left leading media).
    /// Omit to measure timing automatically. Use 0 for synchronized videos.
    #[arg(
        id = "sync_offset_ms",
        long = "sync-offset-ms",
        value_name = "MS",
        allow_hyphen_values = true,
        value_parser = crate::parse_sync_offset_ms
    )]
    sync_offset_us: Option<i64>,

    /// Seconds to skip from the start of the recording.
    #[arg(long, default_value_t = 0.0)]
    skip_start: f64,

    /// Seconds to skip from the end of the video (e.g. teardown).
    #[arg(long, default_value_t = 0.0)]
    skip_end: f64,

    /// Optional field corners for automatic rig leveling and blind optical refinement.
    /// Accepts either a JSON file path (`FieldCorners`) or four inline source-pixel
    /// coordinates ordered far_left;far_right;near_right;near_left (`cam:x,y;cam:x,y;cam:x,y;cam:x,y`).
    #[arg(long)]
    field_corners: Option<String>,

    /// Refine an existing calibration JSON using field corners, skipping audio/IMU sync
    /// and coarse overlap discovery. Uses `--field-corners` when supplied or the existing
    /// document's `field_corners`. Levels framing only unless `--refine-optics` is also set.
    #[arg(
        long,
        value_name = "PATH",
        conflicts_with_all = ["left_profile", "right_profile", "sync_offset_ms"]
    )]
    refine: Option<String>,

    /// Opt into seam-locked optical refinement during `--refine` whenever on-sensor
    /// field-corner residuals are active. Requires `--refine`.
    #[arg(long, requires = "refine")]
    refine_optics: bool,

    /// Optional interior point on the far touchline (`cam:x,y` in source pixels) to tighten
    /// blind outer-wing focal length and radial distortion. Requires `--field-corners`.
    #[arg(long, requires = "field_corners")]
    field_far_mid: Option<String>,

    /// Optional interior point on the near touchline (`cam:x,y` in source pixels) to tighten
    /// blind outer-wing focal length and radial distortion. Requires `--field-corners`.
    #[arg(long, requires = "field_corners")]
    field_near_mid: Option<String>,

    /// Treat `--field-corners` as an interior field rectangle (e.g. half-pitch or penalty box)
    /// used only for leveling and optical refinement, without saving it as `field_corners` in the
    /// output document. Requires `--field-corners`.
    #[arg(long, requires = "field_corners")]
    partial_field: bool,

    /// Manual rig tilt override in degrees (positive tilts down toward the field).
    /// Overrides field-corner and IMU leveling when supplied.
    #[arg(long, allow_hyphen_values = true)]
    rig_tilt: Option<f64>,

    /// Manual rig roll override in degrees.
    /// Overrides field-corner and IMU leveling when supplied.
    #[arg(long, allow_hyphen_values = true)]
    rig_roll: Option<f64>,

    /// Manual rig yaw override in degrees (rotates azimuth 0 horizontally).
    /// Overrides field-corner yaw when supplied.
    #[arg(long, allow_hyphen_values = true)]
    rig_yaw: Option<f64>,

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
        protected.push_source_inputs(&[self.left.clone(), self.right.clone()]);
        let output = Path::new(&self.output);
        protected.push_atomic_save_target(output);
        protected.push_literal(review_report_path(output));
        if let Some(ref p) = self.left_profile {
            protected.push_literal(p);
        }
        if let Some(ref p) = self.right_profile {
            protected.push_literal(p);
        }
        if let Some(ref p) = self.refine {
            protected.push_literal(p);
        }
        if let Some(ref spec) = self.field_corners
            && !is_inline_field_corners(spec)
        {
            protected.push_literal(spec);
        }
    }
}

/// Derived review report path written when calibration requires visual verification.
pub(crate) fn review_report_path(output: &Path) -> std::path::PathBuf {
    let mut report = output.as_os_str().to_os_string();
    report.push(".review.json");
    std::path::PathBuf::from(report)
}

/// Parse a single `cam:x,y` source-pixel coordinate (e.g. `0:120.5,400`).
fn parse_pixel_parts(raw: &str) -> anyhow::Result<(usize, [f64; 2])> {
    let trimmed = raw.trim();
    let (cam_str, xy_str) = trimmed.split_once(':').ok_or_else(|| {
        anyhow::anyhow!(
            "invalid pixel coordinate '{trimmed}'; expected 'cam:x,y' (e.g. '0:120,400')"
        )
    })?;
    let camera: usize = cam_str.trim().parse().map_err(|_| {
        anyhow::anyhow!("invalid camera index '{cam_str}' in '{trimmed}'; expected 0 or 1")
    })?;
    let (x_str, y_str) = xy_str.split_once(',').ok_or_else(|| {
        anyhow::anyhow!("invalid pixel coordinate '{trimmed}'; expected 'cam:x,y'")
    })?;
    let x: f64 = x_str
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid x coordinate '{x_str}' in '{trimmed}'"))?;
    let y: f64 = y_str
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid y coordinate '{y_str}' in '{trimmed}'"))?;
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
        anyhow::bail!("pixel coordinates in '{trimmed}' must be finite and non-negative");
    }
    Ok((camera, [x, y]))
}

fn parse_pixel_coord(raw: &str) -> anyhow::Result<SourceCoord> {
    let (camera, pixel) = parse_pixel_parts(raw)?;
    Ok(SourceCoord::Pixel { camera, pixel })
}

fn parse_corner_pixel_coord(raw: &str) -> anyhow::Result<CornerCoord> {
    let (camera, pixel) = parse_pixel_parts(raw)?;
    Ok(CornerCoord::Pixel { camera, pixel })
}

/// Classify `--field-corners` as inline coordinates vs. a JSON file path.
/// Existing file paths (even if they contain `;`) are always treated as files.
fn is_inline_field_corners(spec: &str) -> bool {
    !Path::new(spec).exists() && spec.contains(';')
}

/// Parse `--field-corners` (JSON file or inline `cam:x,y;...`) plus optional touchline midpoints.
fn parse_field_corners(
    spec: Option<&str>,
    far_mid: Option<&str>,
    near_mid: Option<&str>,
    partial_field: bool,
) -> anyhow::Result<Option<VideoFieldCorners>> {
    let Some(spec) = spec else {
        return Ok(None);
    };
    let mut corners = if is_inline_field_corners(spec) {
        let parts: Vec<&str> = spec.split(';').collect();
        if parts.len() != 4 {
            anyhow::bail!(
                "--field-corners inline format requires exactly 4 semicolon-separated 'cam:x,y' points \
                 (ordered far_left;far_right;near_right;near_left), got {}",
                parts.len()
            );
        }
        VideoFieldCorners {
            corners: [
                parse_corner_pixel_coord(parts[0])?,
                parse_corner_pixel_coord(parts[1])?,
                parse_corner_pixel_coord(parts[2])?,
                parse_corner_pixel_coord(parts[3])?,
            ],
            far_mid: None,
            near_mid: None,
            is_full_field: !partial_field,
        }
    } else {
        let json = std::fs::read_to_string(Path::new(spec))
            .map_err(|e| anyhow::anyhow!("cannot read --field-corners file '{spec}': {e}"))?;
        let parsed: reco_core::calibration::FieldCorners = serde_json::from_str(&json)
            .map_err(|e| anyhow::anyhow!("invalid --field-corners JSON '{spec}': {e}"))?;
        let mut v = VideoFieldCorners::from(parsed);
        if partial_field {
            v.is_full_field = false;
        }
        v
    };
    if let Some(raw) = far_mid {
        corners.far_mid = Some(parse_pixel_coord(raw)?);
    }
    if let Some(raw) = near_mid {
        corners.near_mid = Some(parse_pixel_coord(raw)?);
    }
    Ok(Some(corners))
}

fn parse_framing_override(args: &Args) -> anyhow::Result<FramingOverride> {
    let to_rad = |flag: &str, deg: Option<f64>| -> anyhow::Result<Option<f64>> {
        match deg {
            Some(v) if v.is_finite() => Ok(Some(v.to_radians())),
            Some(v) => anyhow::bail!("{flag} must be finite, got {v}"),
            None => Ok(None),
        }
    };
    Ok(FramingOverride {
        yaw: to_rad("--rig-yaw", args.rig_yaw)?,
        tilt: to_rad("--rig-tilt", args.rig_tilt)?,
        roll: to_rad("--rig-roll", args.rig_roll)?,
    })
}

/// Resolve a path to a comparable absolute key (canonicalizing existing parents even if the
/// target file has not been created yet) so input/output aliasing checks catch relative paths.
fn normalized_path_key(path: &Path) -> std::path::PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        let base = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(canon_parent) = std::fs::canonicalize(base) {
            return canon_parent.join(name);
        }
    }
    path.to_path_buf()
}

/// Reject `--field-corners <file>` when it aliases the calibration output or review report path
/// so hand-authored corner constraints are never overwritten during publication.
fn check_field_corners_output_collision(spec: Option<&str>, output: &Path) -> anyhow::Result<()> {
    let Some(spec) = spec else {
        return Ok(());
    };
    if is_inline_field_corners(spec) {
        return Ok(());
    }
    let input_key = normalized_path_key(Path::new(spec));
    let output_key = normalized_path_key(output);
    let report = review_report_path(output);
    let report_key = normalized_path_key(&report);
    if input_key == output_key || input_key == report_key {
        anyhow::bail!(
            "--field-corners input file '{spec}' collides with calibration output '{}' or review report '{}'; \
             choose a distinct --output path",
            output.display(),
            report.display()
        );
    }
    Ok(())
}

/// Fit through the same workflow as the desktop consumer.
pub(crate) fn run_calibrate(args: Args, interrupted: &AtomicBool) -> anyhow::Result<()> {
    check_field_corners_output_collision(args.field_corners.as_deref(), Path::new(&args.output))?;
    let left = FileInput::from_str(&args.left).context("invalid left video input")?;
    let right = FileInput::from_str(&args.right).context("invalid right video input")?;
    let load = |path: Option<&str>| -> anyhow::Result<_> {
        path.map(|path| reco_calibrate::lens_database::load_from_file(Path::new(path)))
            .transpose()
            .map_err(Into::into)
    };
    let field_corners = parse_field_corners(
        args.field_corners.as_deref(),
        args.field_far_mid.as_deref(),
        args.field_near_mid.as_deref(),
        args.partial_field,
    )?;
    let framing_override = parse_framing_override(&args)?;
    let config = CalibrationConfig {
        num_frames: args.frames,
        skip_start_secs: args.skip_start,
        skip_end_secs: args.skip_end,
    };
    let (result, profile_id) = if let Some(refine_path) = args.refine.as_deref() {
        let existing = reco_core::calibration::Calibration::from_file(Path::new(refine_path))
            .with_context(|| format!("failed to load --refine calibration '{refine_path}'"))?;
        let fc = field_corners
            .or_else(|| existing.field_corners.clone().map(VideoFieldCorners::from))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "--refine requires --field-corners or an existing calibration with field_corners"
                )
            })?;
        let result = refine_video_with_field_corners(
            &existing,
            &left,
            &right,
            &fc,
            RefineVideoOptions {
                config: Some(config),
                refine_optics: [args.refine_optics; 2],
                framing_override,
            },
            &mut |progress| eprintln!("[{}] {}", progress.step, progress.detail),
            interrupted,
        )?;
        let profile_id = refined_lens_profile_id(&existing, &result.calibration);
        (result, profile_id)
    } else {
        let result = calibrate_videos(
            &left,
            &right,
            CalibrateVideosOptions {
                left_params: load(args.left_profile.as_deref())?,
                right_params: load(args.right_profile.as_deref())?,
                config: Some(config),
                sync_offset_us: args.sync_offset_us,
                field_corners,
                framing_override,
            },
            &mut |progress| eprintln!("[{}] {}", progress.step, progress.detail),
            interrupted,
        )
        .map_err(|error| match error {
            reco_calibrate::video::CalibrateVideosError::TimingRequired => anyhow::anyhow!(
                "Could not determine synchronization from IMU or audio. Rerun with --sync-offset-ms <ms> (positive skips right leading media, negative skips left). Use 0 if the videos are synchronized."
            ),
            other => other.into(),
        })?;
        (
            result,
            lens_profile_id(args.left_profile.as_deref(), args.right_profile.as_deref()),
        )
    };
    let metadata =
        reco_io::calibration_archive::metadata_now(profile_id, source_footage_names(&left, &right));
    publish_result(
        &result,
        Path::new(&args.output),
        args.accept_unconfirmed,
        metadata,
    )?;
    print_results(&result, &args.output, args.frames);
    Ok(())
}

/// Collect portable file basenames across every segment of both camera inputs.
fn source_footage_names(left: &FileInput, right: &FileInput) -> Vec<String> {
    left.segments()
        .iter()
        .chain(right.segments())
        .map(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.to_string_lossy().into_owned())
        })
        .collect()
}

/// Normalize a path string to its portable file basename (falling back to the raw string).
fn path_basename(raw: &str) -> String {
    Path::new(raw)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| raw.to_owned())
}

/// Preserve the prior calibration's `lens_profile_id` when refinement left lenses unchanged
/// (including `--refine-optics` when off-texture-only corners skip optical fitting).
fn refined_lens_profile_id(
    existing: &reco_core::calibration::Calibration,
    refined: &reco_core::calibration::Calibration,
) -> Option<String> {
    if refined.lenses == existing.lenses {
        existing
            .metadata
            .as_ref()
            .and_then(|m| m.lens_profile_id.clone())
    } else {
        None
    }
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
    eprintln!("\nPlacement parameters:");
    eprintln!(
        "  framing: yaw={:.4} ({:.2} deg), tilt={:.4} ({:.2} deg), roll={:.4} ({:.2} deg)",
        result.calibration.framing.yaw,
        result.calibration.framing.yaw.to_degrees(),
        result.calibration.framing.tilt,
        result.calibration.framing.tilt.to_degrees(),
        result.calibration.framing.roll,
        result.calibration.framing.roll.to_degrees(),
    );
    if let Some(fc) = &result.calibration.field_corners {
        let on_sensor = fc
            .corners
            .iter()
            .filter(|c| c.as_source().is_some())
            .count();
        eprintln!(
            "  field_corners: set (4 corners, {on_sensor} on-sensor, far_mid={}, near_mid={})",
            fc.far_mid.is_some(),
            fc.near_mid.is_some(),
        );
    }
    if let Some(rig) = result.calibration.projection.camera_rig() {
        for (idx, cam) in rig.cameras.iter().enumerate() {
            eprintln!(
                "  camera[{idx}]: rot=[{:.5}, {:.5}, {:.5}] rad, seam_bias={:.4} rad",
                cam.rotation[0], cam.rotation[1], cam.rotation[2], cam.seam_bias_rad,
            );
        }
        eprintln!("  blend_width_rad: {:.4}", rig.blend_width_rad);
    }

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
        assert_eq!(defaults.sync_offset_us, None);
        let explicit = Command::try_parse_from([
            "calibrate",
            "left.mp4",
            "right.mp4",
            "--sync-offset-ms",
            "0",
        ])
        .unwrap()
        .args;
        assert_eq!(explicit.sync_offset_us, Some(0));
        let fractional = Command::try_parse_from([
            "calibrate",
            "left.mp4",
            "right.mp4",
            "--sync-offset-ms",
            "-16.667",
        ])
        .unwrap()
        .args;
        assert_eq!(fractional.sync_offset_us, Some(-16_667));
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

        let backup = directory.join("calibration.json.bak");
        assert_eq!(
            std::fs::read_to_string(&backup).unwrap(),
            "original document"
        );

        std::fs::remove_file(backup).unwrap();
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

        // --refine-optics preserves lens_profile_id when off-texture corners skip optical fitting
        // (lenses unchanged), and clears it once lenses actually change.
        let mut existing = Calibration::new(
            vec![Lens::fisheye(64, 64, 40.0, 40.0, 32.0, 32.0, [0.0; 4]); 2],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        existing.metadata = Some(CalibrationMetadata {
            saved_at: "2026-05-01T10:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: Some("gopro.json".into()),
            source_footage: vec!["left.mp4".into(), "right.mp4".into()],
        });
        let make_frame = |ts| reco_calibrate::LumaFrame {
            width: 64,
            height: 64,
            y: (0..64 * 64).map(|i| ((i * 37) % 251) as u8).collect(),
            timestamp_us: ts,
        };
        let frames = vec![(make_frame(0), make_frame(0))];
        let ray_corners = reco_calibrate::FieldCornerConstraints::new(
            reco_core::calibration::FieldCorners::new([
                reco_core::projection::RigPoint::Ray([-0.5, -0.2, -0.8]),
                reco_core::projection::RigPoint::Ray([0.5, -0.2, -0.8]),
                reco_core::projection::RigPoint::Ray([0.7, -0.3, -0.6]),
                reco_core::projection::RigPoint::Ray([-0.7, -0.3, -0.6]),
            ]),
        );
        let skipped = reco_calibrate::refine_with_field_corners(
            &existing,
            &frames,
            &ray_corners,
            [true, true],
            FramingOverride::default(),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(
            refined_lens_profile_id(&existing, &skipped.calibration),
            Some("gopro.json".into())
        );

        let mut modified = existing.clone();
        modified.lenses[0].fx *= 1.02;
        assert_eq!(refined_lens_profile_id(&existing, &modified), None);
    }

    #[test]
    fn field_corners_and_rig_override_flags_parse_and_reject_bad_inputs() {
        use clap::Parser;
        #[derive(Parser)]
        struct Command {
            #[command(flatten)]
            args: Args,
        }
        let parsed = Command::try_parse_from([
            "calibrate",
            "left.mp4",
            "right.mp4",
            "--field-corners",
            "0:120.5,400;1:3700,410;1:3500,1900;0:250,1880",
            "--field-far-mid",
            "1:1920,405",
            "--field-near-mid",
            "0:1800,1890",
            "--rig-tilt",
            "18.5",
            "--rig-roll",
            "-2.25",
            "--rig-yaw",
            "-4.0",
        ])
        .unwrap()
        .args;
        let fc = parse_field_corners(
            parsed.field_corners.as_deref(),
            parsed.field_far_mid.as_deref(),
            parsed.field_near_mid.as_deref(),
            parsed.partial_field,
        )
        .unwrap()
        .unwrap();
        assert!(fc.is_full_field);
        let partial = parse_field_corners(parsed.field_corners.as_deref(), None, None, true)
            .unwrap()
            .unwrap();
        assert!(!partial.is_full_field);
        assert_eq!(
            fc.corners[0],
            CornerCoord::Pixel {
                camera: 0,
                pixel: [120.5, 400.0]
            }
        );
        assert_eq!(
            fc.far_mid,
            Some(SourceCoord::Pixel {
                camera: 1,
                pixel: [1920.0, 405.0]
            })
        );
        assert_eq!(
            fc.near_mid,
            Some(SourceCoord::Pixel {
                camera: 0,
                pixel: [1800.0, 1890.0]
            })
        );
        let ov = parse_framing_override(&parsed).unwrap();
        assert!((ov.tilt.unwrap() - 18.5_f64.to_radians()).abs() < 1e-12);
        assert!((ov.roll.unwrap() - (-2.25_f64).to_radians()).abs() < 1e-12);
        assert!((ov.yaw.unwrap() - (-4.0_f64).to_radians()).abs() < 1e-12);

        // --field-far-mid requires --field-corners.
        assert!(
            Command::try_parse_from([
                "calibrate",
                "left.mp4",
                "right.mp4",
                "--field-far-mid",
                "0:100,100"
            ])
            .is_err()
        );
        // Inline specs with != 4 corners or bad syntax fail cleanly.
        assert!(parse_field_corners(Some("0:10,20;1:30,40"), None, None, false).is_err());
        assert!(parse_pixel_coord("0:-1,20").is_err());
        assert!(parse_pixel_coord("bad").is_err());

        // --field-corners file colliding with --output or its review report is rejected.
        let dir = std::env::temp_dir().join(format!(
            "reco-calibrate-collision-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("match.json");
        std::fs::write(&out, "{}").unwrap();
        assert!(check_field_corners_output_collision(Some(out.to_str().unwrap()), &out).is_err());
        let report = review_report_path(&out);
        std::fs::write(&report, "{}").unwrap();
        assert!(
            check_field_corners_output_collision(Some(report.to_str().unwrap()), &out).is_err()
        );
        let separate = dir.join("corners.json");
        std::fs::write(&separate, "{}").unwrap();
        assert!(
            check_field_corners_output_collision(Some(separate.to_str().unwrap()), &out).is_ok()
        );

        // JSON file parsing supports mixed RigPoint::Source + RigPoint::Ray + far_mid.
        let mixed = reco_core::calibration::FieldCorners {
            corners: [
                reco_core::projection::RigPoint::Source(reco_core::projection::SourcePoint {
                    camera: 0,
                    position: [0.1, 0.2],
                }),
                reco_core::projection::RigPoint::Source(reco_core::projection::SourcePoint {
                    camera: 1,
                    position: [0.9, 0.2],
                }),
                reco_core::projection::RigPoint::Ray([0.6, -0.4, -0.69]),
                reco_core::projection::RigPoint::Ray([-0.6, -0.4, -0.69]),
            ],
            far_mid: Some(reco_core::projection::SourcePoint {
                camera: 1,
                position: [0.5, 0.2],
            }),
            near_mid: None,
        };
        std::fs::write(&separate, serde_json::to_string_pretty(&mixed).unwrap()).unwrap();
        let loaded = parse_field_corners(Some(separate.to_str().unwrap()), None, None, false)
            .unwrap()
            .unwrap();
        assert_eq!(loaded, VideoFieldCorners::from(mixed));

        // --refine and --refine-optics parsing and mutual-exclusion gates.
        let refine_only = Command::try_parse_from([
            "calibrate",
            "left.mp4",
            "right.mp4",
            "--refine",
            "existing.json",
            "--refine-optics",
        ])
        .unwrap()
        .args;
        assert_eq!(refine_only.refine.as_deref(), Some("existing.json"));
        assert!(refine_only.refine_optics);
        assert!(
            Command::try_parse_from(["calibrate", "left.mp4", "right.mp4", "--refine-optics"])
                .is_err()
        );
        for conflicting in [
            ["--left-profile", "l.json"],
            ["--right-profile", "r.json"],
            ["--sync-offset-ms", "0"],
        ] {
            assert!(
                Command::try_parse_from([
                    "calibrate",
                    "left.mp4",
                    "right.mp4",
                    "--refine",
                    "existing.json",
                    conflicting[0],
                    conflicting[1],
                ])
                .is_err()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chained_inputs_collect_all_segment_basenames_and_protected_paths() {
        let left = FileInput::from_str("/mnt/match/L1.mp4;/mnt/match/L2.mp4").unwrap();
        let right =
            FileInput::from_str("/mnt/match/R1.mp4;/mnt/match/R2.mp4;/mnt/match/R3.mp4").unwrap();
        assert_eq!(
            source_footage_names(&left, &right),
            vec!["L1.mp4", "L2.mp4", "R1.mp4", "R2.mp4", "R3.mp4"]
        );

        // Rejected camera URLs must not leak credentials through CLI context formatting.
        let err = FileInput::from_str("rtsp://user:topsecret@10.0.0.1/live")
            .context("invalid left video input")
            .unwrap_err();
        let rendered = format!("{err:#}");
        assert!(
            !rendered.contains("topsecret"),
            "error leaked URL credentials: {rendered}"
        );

        #[cfg(feature = "profiling")]
        {
            use clap::Parser;
            #[derive(Parser)]
            struct Command {
                #[command(flatten)]
                args: Args,
            }
            let parsed = Command::try_parse_from([
                "calibrate",
                "/mnt/match/L1.mp4;/mnt/match/L2.mp4",
                "/mnt/match/R1.mp4;/mnt/match/R2.mp4",
                "-o",
                "/tmp/match.json",
            ])
            .unwrap()
            .args;
            let mut protected = crate::profiling::ProtectedPaths::default();
            parsed.collect_protected_paths(&mut protected);
            for seg in [
                "/mnt/match/L1.mp4",
                "/mnt/match/L2.mp4",
                "/mnt/match/R1.mp4",
                "/mnt/match/R2.mp4",
            ] {
                assert!(
                    protected.files.contains(&std::path::PathBuf::from(seg)),
                    "missing protected segment {seg}: {:?}",
                    protected.files
                );
            }
        }
    }
}
