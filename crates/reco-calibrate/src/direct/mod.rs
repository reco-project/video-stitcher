//! Direct alignment of decoded luma, with independent-frame overlap verification.

mod confirmation;
mod intake;
mod kernel;
mod matching;
mod overlap;
mod preparation;
mod solver;
mod support;
mod workflow;

use crate::{
    CalibrateError, CalibrationAssessment, CalibrationResult, FieldCornerConstraints,
    FramingOverride, LumaFrame, OverlapCheck,
};
use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::projection::CameraRig;
use solver::Control;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[cfg(feature = "io")]
pub(crate) use intake::ANALYSIS_SIDE;

pub(crate) fn calibrate(
    frames: &[(LumaFrame, LumaFrame)],
    profiles: [Option<&Lens>; 2],
    field_corners: Option<&FieldCornerConstraints>,
    interrupted: &AtomicBool,
) -> Result<CalibrationResult, CalibrateError> {
    calibrate_with_progress(frames, profiles, field_corners, interrupted, &mut |_| {})
}

pub(crate) fn calibrate_with_progress(
    frames: &[(LumaFrame, LumaFrame)],
    profiles: [Option<&Lens>; 2],
    field_corners: Option<&FieldCornerConstraints>,
    interrupted: &AtomicBool,
    on_status: &mut dyn FnMut(String),
) -> Result<CalibrationResult, CalibrateError> {
    if let Some(fc) = field_corners {
        fc.validate(2)?;
    }
    run(frames, profiles, field_corners, interrupted, on_status).map_err(CalibrateError::Alignment)
}

pub(crate) fn refine_with_field_corners(
    existing: &Calibration,
    frames: &[(LumaFrame, LumaFrame)],
    field_corners: &FieldCornerConstraints,
    refine_optics: [bool; 2],
    framing_override: FramingOverride,
    interrupted: &AtomicBool,
) -> Result<CalibrationResult, CalibrateError> {
    refine_with_field_corners_with_progress(
        existing,
        frames,
        field_corners,
        refine_optics,
        framing_override,
        interrupted,
        &mut |_| {},
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_with_field_corners_with_progress(
    existing: &Calibration,
    frames: &[(LumaFrame, LumaFrame)],
    field_corners: &FieldCornerConstraints,
    refine_optics: [bool; 2],
    framing_override: FramingOverride,
    interrupted: &AtomicBool,
    on_status: &mut dyn FnMut(String),
) -> Result<CalibrationResult, CalibrateError> {
    if interrupted.load(Ordering::Relaxed) {
        return Err(CalibrateError::Alignment("calibration cancelled".into()));
    }
    existing
        .validate()
        .map_err(|e| CalibrateError::InvalidConfig(e.to_string()))?;
    framing_override.validate()?;
    field_corners.validate(existing.projection.camera_count())?;

    if existing.lenses.len() != 2
        || existing
            .projection
            .camera_rig()
            .is_none_or(|r| r.cameras.len() != 2)
    {
        return Err(CalibrateError::InvalidConfig(
            "field-corner refinement requires a two-camera CameraRig calibration; \
             use level_framing_from_field_corners for framing-only or non-stereo updates"
                .into(),
        ));
    }
    if frames.is_empty() {
        return Err(CalibrateError::InvalidConfig(
            "field-corner refinement requires 1 to 16 synchronized frame pairs for overlap verification; \
             use level_framing_from_field_corners for framing-only updates without frames"
                .into(),
        ));
    }

    run_refine(
        existing,
        frames,
        field_corners,
        refine_optics,
        framing_override,
        interrupted,
        on_status,
    )
    .map_err(CalibrateError::Alignment)
}

fn build_pool() -> Result<rayon::ThreadPool, String> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(std::thread::available_parallelism().map_or(1, |n| n.get().min(8)))
        .build()
        .map_err(|e| e.to_string())
}

fn prepare_pair(
    pair: &(LumaFrame, LumaFrame),
    control: &Control<'_>,
) -> Result<[matching::Image; 2], String> {
    Ok([
        intake::prepare(&pair.0.y, pair.0.width, pair.0.height, control)?,
        intake::prepare(&pair.1.y, pair.1.width, pair.1.height, control)?,
    ])
}

/// Fit on `frames[0]` and retry once on `frames[1]` when `>= 3` pairs exist (e.g. dark,
/// occluded, or motion-blurred first pair), never leaking the fitting frame into confirmation.
fn run_with_retry(
    frame_count: usize,
    control: &Control<'_>,
    retry_log: &str,
    retry_status: &str,
    on_status: &mut dyn FnMut(String),
    mut attempt: impl FnMut(usize, &mut dyn FnMut(String)) -> Result<CalibrationResult, String>,
) -> Result<CalibrationResult, String> {
    match attempt(0, on_status) {
        Ok(result) => Ok(result),
        Err(first_err) => {
            control.check()?;
            if frame_count >= 3 {
                log::warn!("{retry_log} ({first_err}); retrying on frame pair 1");
                on_status(retry_status.into());
                control.check()?;
                attempt(1, on_status)
            } else {
                Err(first_err)
            }
        }
    }
}

fn apply_field_leveling(
    calibration: &mut Calibration,
    field_corners: &FieldCornerConstraints,
    framing_override: FramingOverride,
    prior_field_corners: Option<&reco_core::calibration::FieldCorners>,
) -> Result<(), CalibrateError> {
    let leveling = crate::field_corners::level_framing_from_field_corners(
        calibration,
        &field_corners.corners,
    )?;
    log::info!(
        "Field-corner rig framing: yaw={:.2} deg, tilt={:.2} deg, roll={:.2} deg (ortho_err={:.2} deg, far_bow={:?}, near_bow={:?})",
        leveling.framing.yaw.to_degrees(),
        leveling.framing.tilt.to_degrees(),
        leveling.framing.roll.to_degrees(),
        leveling.orthogonality_error_rad.to_degrees(),
        leveling.far_mid_bow_rad.map(f64::to_degrees),
        leveling.near_mid_bow_rad.map(f64::to_degrees),
    );
    calibration.framing = leveling.framing;
    framing_override.apply(&mut calibration.framing);
    if field_corners.is_full_field {
        calibration.field_corners = Some(field_corners.corners.clone());
    } else if calibration.field_corners.is_none() {
        calibration.field_corners = prior_field_corners.cloned();
    }
    calibration
        .validate()
        .map_err(|e| CalibrateError::Alignment(e.to_string()))
}

fn validate_frame_pairs(
    frames: &[(LumaFrame, LumaFrame)],
    control: &Control<'_>,
) -> Result<[[u32; 2]; 2], String> {
    if frames.is_empty() || frames.len() > 16 {
        return Err("calibration requires 1 to 16 synchronized frame pairs".into());
    }
    let dimensions = [
        [frames[0].0.width, frames[0].0.height],
        [frames[0].1.width, frames[0].1.height],
    ];
    for pair in frames {
        for (side, frame) in [&pair.0, &pair.1].into_iter().enumerate() {
            control.check()?;
            frame.validate().map_err(|e| e.to_string())?;
            if [frame.width, frame.height] != dimensions[side] {
                return Err(format!(
                    "camera {side} dimensions changed during calibration"
                ));
            }
            if !intake::valid_dimensions(frame.width, frame.height) {
                return Err("unsupported calibration image dimensions".into());
            }
        }
    }
    Ok(dimensions)
}

#[allow(clippy::too_many_arguments)]
fn run_refine(
    existing: &Calibration,
    frames: &[(LumaFrame, LumaFrame)],
    field_corners: &FieldCornerConstraints,
    refine_optics: [bool; 2],
    framing_override: FramingOverride,
    interrupted: &AtomicBool,
    on_status: &mut dyn FnMut(String),
) -> Result<CalibrationResult, String> {
    let started = Instant::now();
    let control = Control {
        interrupted,
        deadline: started + Duration::from_secs(60),
    };
    control.check()?;
    let _dimensions = validate_frame_pairs(frames, &control)?;
    let pool = build_pool()?;

    let wants_optics = refine_optics.iter().any(|&b| b);
    let active_residuals = crate::field_corners::solver_residual_count(&field_corners.corners);
    if !wants_optics || active_residuals == 0 {
        if wants_optics && active_residuals == 0 {
            log::info!(
                "Skipping optical refinement: no eligible on-sensor field-corner residual (off-texture corners only)"
            );
        }
        let mut calibration = existing.clone();
        apply_field_leveling(
            &mut calibration,
            field_corners,
            framing_override,
            existing.field_corners.as_ref(),
        )
        .map_err(|e| e.to_string())?;
        let (checks, assessment) =
            confirm_held_out(frames, None, &calibration, &pool, &control, on_status)?;
        return Ok(CalibrationResult {
            calibration,
            total_matches: 0,
            frames_used: 0,
            assessment,
            overlap_checks: checks,
            left_lens_profile: None,
            right_lens_profile: None,
        });
    }

    let mut seed = existing.clone();
    // Clear any prior ROI while TRF refines optics against the supplied constraints;
    // `apply_field_leveling` restores or updates `field_corners` after fitting.
    seed.field_corners = None;
    run_with_retry(
        frames.len(),
        &control,
        "Field-corner refinement on frame pair 0 failed",
        "Retrying refinement on frame pair 2",
        on_status,
        |fit_idx, status| {
            let images = prepare_pair(&frames[fit_idx], &control)?;
            status("Refining optics with field-corner constraints".into());
            let mut cache = preparation::BlurCache::new(&images);
            let proposal = workflow::refine_from_seed(
                seed.clone(),
                &images,
                &mut cache,
                refine_optics,
                Some(&field_corners.corners),
                &pool,
                &control,
                started,
            )?;
            drop(cache);
            drop(images);
            let solution = proposal
                .refinement
                .last()
                .ok_or("missing refined calibration")?;
            let mut calibration = solution.calibration.clone();
            if calibration.lenses != seed.lenses
                && let Some(meta) = calibration.metadata.as_mut()
            {
                meta.lens_profile_id = None;
            }
            calibration.validate().map_err(|e| e.to_string())?;
            apply_field_leveling(
                &mut calibration,
                field_corners,
                framing_override,
                existing.field_corners.as_ref(),
            )
            .map_err(|e| e.to_string())?;
            let (checks, assessment) =
                confirm_held_out(frames, Some(fit_idx), &calibration, &pool, &control, status)?;
            Ok(CalibrationResult {
                calibration,
                total_matches: proposal.matched_training_patches,
                frames_used: 1,
                assessment,
                overlap_checks: checks,
                left_lens_profile: Some(optical_provenance(refine_optics[0], false)),
                right_lens_profile: Some(optical_provenance(refine_optics[1], false)),
            })
        },
    )
}

fn confirm_held_out(
    frames: &[(LumaFrame, LumaFrame)],
    skip_idx: Option<usize>,
    calibration: &Calibration,
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
    on_status: &mut dyn FnMut(String),
) -> Result<(Vec<OverlapCheck>, CalibrationAssessment), String> {
    let mut seen_left = Vec::with_capacity(frames.len());
    let mut seen_right = Vec::with_capacity(frames.len());
    if let Some(fit_idx) = skip_idx {
        seen_left.push(frames[fit_idx].0.timestamp_us);
        seen_right.push(frames[fit_idx].1.timestamp_us);
    }
    let mut pairs_to_check = Vec::new();
    for (idx, pair) in frames.iter().enumerate() {
        if skip_idx == Some(idx) {
            continue;
        }
        if seen_left.contains(&pair.0.timestamp_us) || seen_right.contains(&pair.1.timestamp_us) {
            continue;
        }
        seen_left.push(pair.0.timestamp_us);
        seen_right.push(pair.1.timestamp_us);
        pairs_to_check.push(pair);
    }

    let total_checks = pairs_to_check.len();
    let mut checked_frames = Vec::with_capacity(total_checks);
    for (check_idx, pair) in pairs_to_check.into_iter().enumerate() {
        control.check()?;
        on_status(format!(
            "Verifying alignment (pair {}/{total_checks})",
            check_idx + 1
        ));
        control.check()?;
        let prepared = prepare_pair(pair, control)?;
        checked_frames.push(confirmation::check_frame(
            calibration,
            &prepared,
            pool,
            control,
        )?);
    }
    let checks: Vec<_> = checked_frames.iter().map(|f| f.summary.clone()).collect();
    log::debug!("Independent overlap checks (skip_idx={skip_idx:?}): {checks:?}");
    let assessment = confirmation::assess_frames(&checked_frames)?;
    control.check()?;
    Ok((checks, assessment))
}

fn run(
    frames: &[(LumaFrame, LumaFrame)],
    profiles: [Option<&Lens>; 2],
    field_corners: Option<&FieldCornerConstraints>,
    interrupted: &AtomicBool,
    on_status: &mut dyn FnMut(String),
) -> Result<CalibrationResult, String> {
    let started = Instant::now();
    let control = Control {
        interrupted,
        deadline: started + Duration::from_secs(60),
    };
    control.check()?;
    let dimensions = validate_frame_pairs(frames, &control)?;
    let mut lenses = Vec::with_capacity(2);
    for (&[w, h], supplied) in dimensions.iter().zip(profiles) {
        let lens = match supplied {
            Some(lens) => {
                let exceeds_max = lens.width > reco_core::calibration::MAX_DIM
                    || lens.height > reco_core::calibration::MAX_DIM;
                let aspect_matches = lens.width > 0
                    && lens.height > 0
                    && ((f64::from(lens.width) / f64::from(lens.height))
                        / (f64::from(w) / f64::from(h))
                        - 1.0)
                        .abs()
                        < 0.02;
                if (lens.width != w || lens.height != h) && (exceeds_max || aspect_matches) {
                    lens.rescaled(w, h).map_err(|e| e.to_string())?
                } else {
                    lens.clone()
                }
            }
            None => Lens::fisheye(
                w,
                h,
                0.65 * f64::from(w),
                0.65 * f64::from(w),
                f64::from(w) / 2.0,
                f64::from(h) / 2.0,
                [0.0; 4],
            ),
        };
        lenses.push(lens);
    }
    let mut seed = Calibration::new(
        lenses,
        CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
        Framing::default(),
    );
    seed.validate().map_err(|e| e.to_string())?;
    let pool = build_pool()?;
    let optics = profiles.map(|p| p.is_none());
    if optics[0] != optics[1] {
        let fixed = usize::from(optics[0]);
        let free = 1 - fixed;
        let [w, h] = dimensions[free];
        seed.lenses[free] = seed.lenses[fixed]
            .rescaled(w, h)
            .map_err(|e| e.to_string())?;
    }

    run_with_retry(
        frames.len(),
        &control,
        "Calibration fit on frame pair 0 failed",
        "Retrying alignment on frame pair 2",
        on_status,
        |fit_idx, status| {
            run_with_fit_index(
                frames,
                fit_idx,
                &seed,
                optics,
                field_corners,
                &pool,
                &control,
                started,
                status,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn run_with_fit_index(
    frames: &[(LumaFrame, LumaFrame)],
    fit_idx: usize,
    seed: &Calibration,
    optics: [bool; 2],
    field_corners: Option<&FieldCornerConstraints>,
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
    started: Instant,
    on_status: &mut dyn FnMut(String),
) -> Result<CalibrationResult, String> {
    let images = prepare_pair(&frames[fit_idx], control)?;
    let prepared_at = started.elapsed();
    let initial_lenses = seed.lenses.clone();
    let proposal = workflow::fit(
        seed.clone(),
        &images,
        optics,
        field_corners.map(|fc| &fc.corners),
        pool,
        control,
        on_status,
    )?;
    drop(images);
    let solution = proposal
        .refinement
        .last()
        .ok_or("missing final calibration")?;
    let mut calibration = solution.calibration.clone();
    calibration.validate().map_err(|e| e.to_string())?;
    if let Some(fc) = field_corners {
        apply_field_leveling(&mut calibration, fc, FramingOverride::default(), None)
            .map_err(|e| e.to_string())?;
    }
    let fitting_at = started.elapsed();

    let (checks, assessment) = confirm_held_out(
        frames,
        Some(fit_idx),
        &calibration,
        pool,
        control,
        on_status,
    )?;
    log::info!(
        "Calibration (fit_idx={fit_idx}): preparation={:.3}s, fitting={:.3}s, confirmation={:.3}s; {:?}",
        prepared_at.as_secs_f64(),
        (fitting_at - prepared_at).as_secs_f64(),
        (started.elapsed() - fitting_at).as_secs_f64(),
        assessment
    );
    log::debug!(
        "Alignment diagnostics: support={}/{}/{}, proposal={:?}, stages={:?}",
        proposal.initial_patches,
        proposal.matched_training_patches,
        proposal.fitting_patches,
        proposal.elapsed,
        proposal.refinement
    );
    let trimmed = std::array::from_fn::<_, 2, _>(|i| {
        optics == [false, false] && calibration.lenses[i] != initial_lenses[i]
    });
    Ok(CalibrationResult {
        calibration,
        total_matches: proposal.matched_training_patches,
        frames_used: 1,
        assessment,
        overlap_checks: checks,
        left_lens_profile: Some(optical_provenance(optics[0], trimmed[0])),
        right_lens_profile: Some(optical_provenance(optics[1], trimmed[1])),
    })
}

fn optical_provenance(estimated: bool, trimmed: bool) -> crate::LensProfileInfo {
    crate::LensProfileInfo {
        camera: "".into(),
        lens: if estimated {
            "Estimated from overlap"
        } else if trimmed {
            "Supplied optics (trimmed)"
        } else {
            "Supplied optics"
        }
        .into(),
        source: if estimated {
            crate::ProfileSource::Estimated
        } else {
            crate::ProfileSource::Supplied
        },
        path: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optical_provenance_labels_estimated_supplied_and_trimmed_distinctly() {
        let est = optical_provenance(true, false);
        assert!(matches!(est.source, crate::ProfileSource::Estimated));
        assert_eq!(est.lens, "Estimated from overlap");

        let sup = optical_provenance(false, false);
        assert!(matches!(sup.source, crate::ProfileSource::Supplied));
        assert_eq!(sup.lens, "Supplied optics");

        let trim = optical_provenance(false, true);
        assert!(matches!(trim.source, crate::ProfileSource::Supplied));
        assert_eq!(trim.lens, "Supplied optics (trimmed)");
    }

    #[test]
    fn cancellation_and_malformed_input_never_produce_a_calibration() {
        let mut noop = |_| {};
        assert_eq!(
            run(&[], [None, None], None, &AtomicBool::new(true), &mut noop).unwrap_err(),
            "calibration cancelled"
        );
        assert!(run(&[], [None, None], None, &AtomicBool::new(false), &mut noop).is_err());
        let frame = LumaFrame {
            width: 64,
            height: 64,
            y: vec![0; 4096],
            timestamp_us: 0,
        };
        let mut malformed = frame.clone();
        malformed.y.pop();
        assert!(
            run(
                &[(malformed, frame.clone())],
                [None, None],
                None,
                &AtomicBool::new(false),
                &mut noop,
            )
            .is_err()
        );
        assert!(
            run(
                &vec![(frame.clone(), frame.clone()); 17],
                [None, None],
                None,
                &AtomicBool::new(false),
                &mut noop,
            )
            .is_err()
        );
        let larger = LumaFrame {
            width: 128,
            y: vec![0; 8192],
            ..frame.clone()
        };
        assert!(
            run(
                &[(frame.clone(), frame.clone()), (larger, frame.clone())],
                [None, None],
                None,
                &AtomicBool::new(false),
                &mut noop,
            )
            .unwrap_err()
            .contains("dimensions changed")
        );
        assert!(
            run(
                &[(frame.clone(), frame)],
                [None, None],
                None,
                &AtomicBool::new(false),
                &mut noop,
            )
            .is_err()
        );
    }

    #[test]
    fn blank_first_frame_falls_back_to_second_frame_without_leaking_confirmation() {
        let (w, h) = (160u32, 120u32);
        let sep = 60.0_f64.to_radians();
        let lens = Lens::fisheye(w, h, 100.0, 100.0, 80.0, 60.0, [0.0; 4]);
        let truth = Calibration::new(
            vec![lens.clone(), lens.clone()],
            CameraRig::dual_yaw(sep, 0.05),
            Framing::default(),
        );
        let rev = truth.source_correspondence(1, 0).unwrap();
        let make_pair = |ts: i64, blank: bool| {
            if blank {
                let f = LumaFrame {
                    width: w,
                    height: h,
                    y: vec![128; (w * h) as usize],
                    timestamp_us: ts,
                };
                return (f.clone(), f);
            }
            let texture = |[u, v]: [f64; 2]| -> u8 {
                let val = 0.5
                    + 0.22 * (23.0 * u + 19.0 * v).sin()
                    + 0.18 * (41.0 * u - 31.0 * v).cos()
                    + 0.10 * (13.0 * u * v + 53.0 * v).sin();
                (val.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            let left_y: Vec<u8> = (0..w * h)
                .map(|i| {
                    let uv = [
                        ((i % w) as f64 + 0.5) / f64::from(w),
                        ((i / w) as f64 + 0.5) / f64::from(h),
                    ];
                    texture(uv)
                })
                .collect();
            let right_y: Vec<u8> = (0..w * h)
                .map(|i| {
                    let uv = [
                        ((i % w) as f64 + 0.5) / f64::from(w),
                        ((i / w) as f64 + 0.5) / f64::from(h),
                    ];
                    rev.map(uv).map_or(128, texture)
                })
                .collect();
            (
                LumaFrame {
                    width: w,
                    height: h,
                    y: left_y,
                    timestamp_us: ts,
                },
                LumaFrame {
                    width: w,
                    height: h,
                    y: right_y,
                    timestamp_us: ts,
                },
            )
        };
        let frames = vec![
            make_pair(0, true),
            make_pair(1_000_000, false),
            make_pair(2_000_000, false),
        ];
        let mut statuses = Vec::new();
        let res = run(
            &frames,
            [Some(&lens), Some(&lens)],
            None,
            &AtomicBool::new(false),
            &mut |msg| statuses.push(msg),
        )
        .unwrap();
        // Frame 1 was used for fitting; frames 0 (blank -> 0 matches) and 2 (clean) were checked.
        assert_eq!(res.frames_used, 1);
        assert_eq!(res.overlap_checks.len(), 2);
        assert_eq!(res.overlap_checks[0].matches, 0);
        assert!(res.overlap_checks[1].matches >= 15);
        assert!(
            statuses.iter().any(|s| s.contains("Retrying alignment")),
            "expected retry heartbeat in {statuses:?}"
        );
        assert!(
            statuses
                .iter()
                .any(|s| s.starts_with("Discovering image overlap")),
            "expected discovery heartbeat in {statuses:?}"
        );
        assert!(
            statuses
                .iter()
                .any(|s| s.starts_with("Refining overlap candidate")),
            "expected candidate refinement heartbeat in {statuses:?}"
        );
        assert!(
            statuses
                .iter()
                .any(|s| s == "Verifying alignment (pair 1/2)"),
            "expected pair 1/2 verification heartbeat in {statuses:?}"
        );
        assert!(
            statuses
                .iter()
                .any(|s| s == "Verifying alignment (pair 2/2)"),
            "expected pair 2/2 verification heartbeat in {statuses:?}"
        );
    }

    #[test]
    fn refine_with_field_corners_levels_and_refines_optics_without_coarse_discovery() {
        use nalgebra::Vector3;
        use reco_core::calibration::FieldCorners;
        use reco_core::projection::{
            RigPoint, SourcePoint, camera_rig::NormalizedKb4, spherical_map::rodrigues_matrix,
        };

        let (w, h) = (320u32, 240u32);
        let true_lens = Lens::fisheye(w, h, 140.0, 140.0, 160.0, 120.0, [-0.10, 0.01, 0.0, 0.0]);
        let true_rig = CameraRig::dual_yaw(56.0_f64.to_radians(), 0.05);
        let mut truth = Calibration::new(
            vec![true_lens.clone(), true_lens.clone()],
            true_rig.clone(),
            Framing::default(),
        );
        truth.sync_offset_us = -125_000;
        truth.sync_drift_ppm = 14.5;
        truth.metadata = Some(reco_core::calibration::CalibrationMetadata {
            saved_at: "2026-05-01T10:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: Some("factory-lens.json".into()),
            source_footage: vec!["left.mp4".into(), "right.mp4".into()],
        });

        let rev = truth.source_correspondence(1, 0).unwrap();
        let make_pair = |ts: i64| {
            let texture = |[u, v]: [f64; 2]| -> u8 {
                let val = 0.5
                    + 0.18 * (73.0 * u + 59.0 * v).sin()
                    + 0.16 * (113.0 * u - 97.0 * v).cos()
                    + 0.12 * (149.0 * u * v + 131.0 * v).sin()
                    + 0.08 * (29.0 * u - 23.0 * v).cos();
                (val.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            let left_y: Vec<u8> = (0..w * h)
                .map(|i| {
                    texture([
                        ((i % w) as f64 + 0.5) / f64::from(w),
                        ((i / w) as f64 + 0.5) / f64::from(h),
                    ])
                })
                .collect();
            let right_y: Vec<u8> = (0..w * h)
                .map(|i| {
                    let uv = [
                        ((i % w) as f64 + 0.5) / f64::from(w),
                        ((i / w) as f64 + 0.5) / f64::from(h),
                    ];
                    rev.map(uv).map_or(128, texture)
                })
                .collect();
            (
                LumaFrame {
                    width: w,
                    height: h,
                    y: left_y,
                    timestamp_us: ts,
                },
                LumaFrame {
                    width: w,
                    height: h,
                    y: right_y,
                    timestamp_us: ts,
                },
            )
        };
        let frames = vec![make_pair(0), make_pair(1_000_000)];

        let tilt = 0.38_f64;
        let roll = -0.07_f64;
        let yaw = 0.11_f64;
        let r_w2r = (rodrigues_matrix([0.0, yaw, 0.0])
            * rodrigues_matrix([0.0, 0.0, -roll])
            * rodrigues_matrix([-tilt, 0.0, 0.0]))
        .transpose();
        let optics = NormalizedKb4::from_lens(&true_lens);
        let project = |cam: usize, x: f64, z: f64| -> SourcePoint {
            let ray_rig = r_w2r * Vector3::new(x, -12.0, z).normalize();
            let ray_cam = true_rig.cameras[cam].r_rig_to_cam() * ray_rig;
            SourcePoint {
                camera: cam,
                position: optics.project_ray(ray_cam).expect("inside sensor"),
            }
        };
        let ray_of = |x: f64, z: f64| -> RigPoint {
            let ray_rig = r_w2r * Vector3::new(x, -12.0, z).normalize();
            RigPoint::Ray([ray_rig.x, ray_rig.y, ray_rig.z])
        };

        // Case 1: Leveling-only (`refine_optics = [false, false]`) requires frames, verifies all
        // supplied pairs, preserves lenses/rig bit-for-bit, recovers framing, applies
        // FramingOverride, and respects `is_full_field`.
        let mixed = FieldCorners {
            corners: [
                RigPoint::Source(project(0, -60.0, -45.0)),
                RigPoint::Source(project(1, 60.0, -45.0)),
                ray_of(60.0, -12.0),
                ray_of(-60.0, -12.0),
            ],
            far_mid: Some(project(1, 6.0, -45.0)),
            near_mid: None,
        };
        let fc_full = FieldCornerConstraints::new(mixed.clone());
        // Empty frames or mono calibrations are rejected (direct callers to level_framing_from_field_corners).
        assert!(
            refine_with_field_corners(
                &truth,
                &[],
                &fc_full,
                [false, false],
                FramingOverride::default(),
                &AtomicBool::new(false),
            )
            .is_err()
        );
        let leveled = refine_with_field_corners(
            &truth,
            &frames,
            &fc_full,
            [false, false],
            FramingOverride {
                yaw: Some(0.25),
                tilt: None,
                roll: None,
            },
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(leveled.assessment, CalibrationAssessment::Confirmed);
        assert_eq!(leveled.frames_used, 0);
        assert_eq!(leveled.overlap_checks.len(), frames.len());
        assert!(leveled.overlap_checks.iter().all(|c| c.matches >= 20));
        assert_eq!(leveled.calibration.lenses, truth.lenses);
        assert_eq!(leveled.calibration.projection, truth.projection);
        assert!((leveled.calibration.framing.yaw - 0.25).abs() < 1e-12);
        assert!((leveled.calibration.framing.tilt - tilt).abs() < 1e-8);
        assert!((leveled.calibration.framing.roll - roll).abs() < 1e-8);
        assert_eq!(leveled.calibration.field_corners, Some(mixed.clone()));
        assert_eq!(leveled.calibration.sync_offset_us, truth.sync_offset_us);
        assert_eq!(leveled.calibration.sync_drift_ppm, truth.sync_drift_ppm);

        // Leveling a slightly misaligned calibration must never fabricate Confirmed:
        // independent overlap verification reports NeedsReview with populated checks.
        let mut misaligned = truth.clone();
        misaligned.projection.camera_rig_mut().unwrap().cameras[1].apply_so3_delta(0.005, 0.0, 0.0);
        let unconfirmed = refine_with_field_corners(
            &misaligned,
            &frames,
            &fc_full,
            [false, false],
            FramingOverride::default(),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(
            matches!(
                unconfirmed.assessment,
                CalibrationAssessment::NeedsReview { .. }
            ),
            "expected NeedsReview for misaligned calibration, got {:?}",
            unconfirmed.assessment
        );
        assert_eq!(unconfirmed.overlap_checks.len(), frames.len());

        // Case 2: `refine_optics = [true, true]` with zero eligible on-sensor residuals (all Ray)
        // skips optical fitting cleanly (leaving lenses untouched) while verifying supplied frames.
        let rays_only = FieldCornerConstraints::new(FieldCorners {
            corners: [
                ray_of(-60.0, -45.0),
                ray_of(60.0, -45.0),
                ray_of(60.0, -12.0),
                ray_of(-60.0, -12.0),
            ],
            far_mid: None,
            near_mid: None,
        })
        .with_full_field(false);
        let skipped = refine_with_field_corners(
            &truth,
            &frames,
            &rays_only,
            [true, true],
            FramingOverride::default(),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(skipped.frames_used, 0);
        assert_eq!(skipped.assessment, CalibrationAssessment::Confirmed);
        assert_eq!(skipped.overlap_checks.len(), frames.len());
        assert_eq!(skipped.calibration.lenses, truth.lenses);
        assert_eq!(
            skipped
                .calibration
                .metadata
                .as_ref()
                .and_then(|m| m.lens_profile_id.as_deref()),
            Some("factory-lens.json")
        );
        assert_eq!(skipped.calibration.field_corners, None);
        assert!((skipped.calibration.framing.tilt - tilt).abs() < 1e-8);

        // Case 3: `refine_optics = [true, true]` starting from an overlap-aligned calibration with
        // outer-wing fx/k1 trade-off + mixed far-Source/near-Ray + far_mid skips coarse discovery
        // and tightens far-touchline bow while keeping overlap verified.
        let mut perturbed = truth.clone();
        for lens in &mut perturbed.lenses {
            lens.distortion = [-0.02, 0.0, 0.0, 0.0];
        }
        let bow_before = crate::field_corners::level_framing_from_field_corners(&perturbed, &mixed)
            .unwrap()
            .far_mid_bow_rad
            .unwrap()
            .abs();
        assert!(
            bow_before > 0.0015,
            "expected noticeable initial far-touchline bow, got {bow_before}"
        );

        let mut statuses = Vec::new();
        let refined = refine_with_field_corners_with_progress(
            &perturbed,
            &frames,
            &fc_full,
            [true, true],
            FramingOverride::default(),
            &AtomicBool::new(false),
            &mut |s| statuses.push(s),
        )
        .unwrap();
        assert!(
            statuses.iter().all(|s| !s.contains("Discovering")),
            "refine must skip overlap discovery: {statuses:?}"
        );
        assert_eq!(refined.frames_used, 1);
        assert_eq!(refined.overlap_checks.len(), 1);
        assert_eq!(refined.assessment, CalibrationAssessment::Confirmed);
        let leveling_after =
            crate::field_corners::level_framing_from_field_corners(&refined.calibration, &mixed)
                .unwrap();
        let bow_after = leveling_after.far_mid_bow_rad.unwrap().abs();
        assert!(
            bow_after < bow_before * 0.35,
            "expected far_mid bow reduction: {bow_before:.5} -> {bow_after:.5}"
        );
        assert_eq!(refined.calibration.field_corners, Some(mixed));
        assert_eq!(refined.calibration.sync_offset_us, truth.sync_offset_us);
        assert_eq!(refined.calibration.sync_drift_ppm, truth.sync_drift_ppm);
        assert_ne!(refined.calibration.lenses, perturbed.lenses);
        assert_eq!(
            refined
                .calibration
                .metadata
                .as_ref()
                .and_then(|m| m.lens_profile_id.as_deref()),
            None,
            "optical refinement that changes lenses must clear stale lens_profile_id"
        );

        // Even when single-frame optical refinement yields NeedsReview (for .review.json),
        // stale lens_profile_id is cleared once lenses change.
        let single_review = refine_with_field_corners(
            &perturbed,
            &frames[..1],
            &fc_full,
            [true, true],
            FramingOverride::default(),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(matches!(
            single_review.assessment,
            CalibrationAssessment::NeedsReview { .. }
        ));
        assert_ne!(single_review.calibration.lenses, perturbed.lenses);
        assert_eq!(
            single_review
                .calibration
                .metadata
                .as_ref()
                .and_then(|m| m.lens_profile_id.as_deref()),
            None
        );
    }
}
