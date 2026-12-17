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

use crate::{CalibrateError, CalibrationResult, FieldCornerConstraints, LumaFrame};
use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::projection::CameraRig;
use solver::Control;
use std::sync::atomic::AtomicBool;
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
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(std::thread::available_parallelism().map_or(1, |n| n.get().min(8)))
        .build()
        .map_err(|e| e.to_string())?;
    let optics = profiles.map(|p| p.is_none());
    if optics[0] != optics[1] {
        let fixed = usize::from(optics[0]);
        let free = 1 - fixed;
        let [w, h] = dimensions[free];
        seed.lenses[free] = seed.lenses[fixed]
            .rescaled(w, h)
            .map_err(|e| e.to_string())?;
    }

    // Fit on frames[0] and verify on all remaining unused frames. If fitting or confirmation
    // fails (e.g. dark, occluded, or motion-blurred first pair) and >= 3 pairs exist, retry
    // once using frames[1] and verify strictly against the remaining unused frames (never
    // leaking the fitting frame into confirmation).
    match run_with_fit_index(
        frames,
        0,
        &seed,
        optics,
        field_corners,
        &pool,
        &control,
        started,
        on_status,
    ) {
        Ok(result) => Ok(result),
        Err(first_err) => {
            control.check()?;
            if frames.len() >= 3 {
                log::warn!(
                    "Calibration fit on frame pair 0 failed ({first_err}); retrying on frame pair 1"
                );
                on_status("Retrying alignment on frame pair 2".into());
                control.check()?;
                run_with_fit_index(
                    frames,
                    1,
                    &seed,
                    optics,
                    field_corners,
                    &pool,
                    &control,
                    started,
                    on_status,
                )
            } else {
                Err(first_err)
            }
        }
    }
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
    let prepare = |pair: &(LumaFrame, LumaFrame)| -> Result<_, String> {
        Ok([
            intake::prepare(&pair.0.y, pair.0.width, pair.0.height, control)?,
            intake::prepare(&pair.1.y, pair.1.width, pair.1.height, control)?,
        ])
    };
    let images = prepare(&frames[fit_idx])?;
    let prepared_at = started.elapsed();
    let initial_lenses = seed.lenses.clone();
    let proposal = workflow::fit(
        seed.clone(),
        &images,
        optics,
        field_corners,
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
        let leveling = crate::field_corners::level_framing_from_field_corners(&calibration, fc)
            .map_err(|e| e.to_string())?;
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
        if fc.is_full_field {
            calibration.field_corners = Some(fc.corners.clone());
        }
        calibration.validate().map_err(|e| e.to_string())?;
    }
    let fitting_at = started.elapsed();

    let mut seen_left = vec![frames[fit_idx].0.timestamp_us];
    let mut seen_right = vec![frames[fit_idx].1.timestamp_us];
    let mut pairs_to_check = Vec::new();
    for (idx, pair) in frames.iter().enumerate() {
        if idx == fit_idx {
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
        checked_frames.push(confirmation::check_frame(
            &calibration,
            &prepare(pair)?,
            pool,
            control,
        )?);
    }
    let checks: Vec<_> = checked_frames.iter().map(|f| f.summary.clone()).collect();
    log::debug!("Independent overlap checks (fit_idx={fit_idx}): {checks:?}");
    let assessment = confirmation::assess_frames(&checked_frames)?;
    control.check()?;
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
}
