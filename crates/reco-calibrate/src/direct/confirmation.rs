//! Verify unused images against the fitted mapping, without feeding observations back to fitting.

use super::{
    matching::{Image, measure},
    preparation::blur,
    solver::Control,
    support,
};
use crate::{CalibrationAssessment, OverlapBand, OverlapCheck, ReviewDiagnostics, ReviewGate};
use reco_core::calibration::Calibration;

const MIN_PASSING_MATCHES: usize = 20;
const MIN_BAND_MATCHES: usize = 4;
const MIN_POPULATED_BANDS: usize = 2;
const MAX_PASSING_MEDIAN_PX: f64 = 1.25;
const MAX_PASSING_P95_PX: f64 = 4.0;
const MIN_CHECKED_MATCHES: usize = 5;
const MIN_INFORMATIVE_MATCHES: usize = 15;
const MAX_CHECKED_MEDIAN_PX: f64 = 2.0;
const MAX_CHECKED_P95_PX: f64 = 12.0;
const MAX_AGGREGATE_MEDIAN_PX: f64 = 1.25;
const MAX_AGGREGATE_P95_PX: f64 = 3.5;
const MAX_BAND_MEDIAN_PX: f64 = 4.5;
const MAX_BAND_P95_PX: f64 = 12.0;
const FAIL_CHECKED_MEDIAN_PX: f64 = 4.5;
const FAIL_AGGREGATE_MEDIAN_PX: f64 = 3.0;
const FAIL_AGGREGATE_P95_WITH_MEDIAN_PX: f64 = 6.0;
const FAIL_AGGREGATE_P95_PX: f64 = 10.0;
const FAIL_BAND_MEDIAN_PX: f64 = 8.0;

const OVERLAP_BANDS: [OverlapBand; 3] =
    [OverlapBand::Upper, OverlapBand::Middle, OverlapBand::Lower];

pub(super) struct CheckedFrame {
    pub(super) summary: OverlapCheck,
    pub(super) band_medians: [Option<f64>; 3],
    pub(super) band_p95s: [Option<f64>; 3],
}

pub(super) fn check_frame(
    cal: &Calibration,
    images: &[Image; 2],
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
) -> Result<CheckedFrame, String> {
    let prepared = [
        blur(&images[0], 1.2, || control.check())?,
        blur(&images[1], 1.2, || control.check())?,
    ];
    // Use overlap-bounded grid discovery without pre-capping sparse vertical bands.
    let patches = support::select_patches(cal, &images[0], 0.005, false, || control.check())?;
    let observations = measure(cal, &prepared, &patches, pool, &|| control.check())?;
    let dims = images[0].dimensions().map(|v| v as f64);
    let target_dims = images[1].dimensions().map(|v| v as f64);
    let mapping = cal.source_correspondence(0, 1).map_err(|e| e.to_string())?;
    let mut bands = [0; 3];
    let mut band_errors: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut errors = Vec::new();
    for (patch, observation) in patches.iter().zip(observations) {
        control.check()?;
        if !observation.accepted {
            continue;
        }
        let point = patch[patch.len() / 2];
        let uv = [(point[0] + 0.5) / dims[0], (point[1] + 0.5) / dims[1]];
        if let (Some(target), Some(mapped)) = (observation.target, mapping.map(uv)) {
            let error = (mapped[0] * target_dims[0] - 0.5 - target[0])
                .hypot(mapped[1] * target_dims[1] - 0.5 - target[1]);
            let scaled = error * 960.0 / target_dims[0].max(target_dims[1]);
            errors.push(scaled);
            let band = if uv[1] < 0.4 {
                0
            } else if uv[1] < 0.65 {
                1
            } else {
                2
            };
            bands[band] += 1;
            band_errors[band].push(scaled);
        }
    }
    let percentile_of = |slice: &mut [f64], p: f64| -> Option<f64> {
        if slice.is_empty() {
            return None;
        }
        slice.sort_by(f64::total_cmp);
        Some(slice[((slice.len() - 1) as f64 * p).ceil() as usize])
    };
    let median_pixels = percentile_of(&mut errors, 0.5);
    let p95_pixels = percentile_of(&mut errors, 0.95);
    let mut band_medians = [None; 3];
    let mut band_p95s = [None; 3];
    for b in 0..3 {
        if band_errors[b].len() >= 4 {
            band_medians[b] = percentile_of(&mut band_errors[b], 0.5);
        }
        if band_errors[b].len() >= 10 {
            band_p95s[b] = percentile_of(&mut band_errors[b], 0.95);
        }
    }
    Ok(CheckedFrame {
        summary: OverlapCheck {
            matches: errors.len(),
            bands,
            median_pixels,
            p95_pixels,
        },
        band_medians,
        band_p95s,
    })
}

#[cfg(test)]
pub(super) fn check(
    cal: &Calibration,
    images: &[Image; 2],
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
) -> Result<OverlapCheck, String> {
    Ok(check_frame(cal, images, pool, control)?.summary)
}

fn median_of(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    })
}

fn populated_bands(check: &OverlapCheck) -> usize {
    check
        .bands
        .iter()
        .filter(|&&n| n >= MIN_BAND_MATCHES)
        .count()
}

fn has_vertical_spread(check: &OverlapCheck) -> bool {
    check.matches >= MIN_PASSING_MATCHES && populated_bands(check) >= MIN_POPULATED_BANDS
}

fn pair_passes(check: &OverlapCheck) -> bool {
    has_vertical_spread(check)
        && check
            .median_pixels
            .is_some_and(|x| x <= MAX_PASSING_MEDIAN_PX)
        && check.p95_pixels.is_some_and(|x| x <= MAX_PASSING_P95_PX)
}

pub(super) fn assess_frames(frames: &[CheckedFrame]) -> Result<CalibrationAssessment, String> {
    let summaries: Vec<OverlapCheck> = frames.iter().map(|f| f.summary.clone()).collect();
    let base = assess(&summaries)?;
    // Guard per-band median/tail on persistently populated bands (>= 4 matches, and at
    // least 2 frames when multiple confirmation frames exist) so systemic drift in an
    // upper/lower band cannot be hidden by a dense middle/horizon band, while a single
    // frame's transient foreground/player parallax cannot veto a clean fit.
    let min_band_frames = frames.len().min(2);
    for band in 0..3 {
        let vals: Vec<f64> = frames.iter().filter_map(|f| f.band_medians[band]).collect();
        if vals.len() >= min_band_frames && median_of(vals).is_some_and(|m| m > FAIL_BAND_MEDIAN_PX)
        {
            return Err("independent images contradict the fitted alignment".into());
        }
    }
    if matches!(base, CalibrationAssessment::Confirmed) {
        let mut band_gates = Vec::new();
        for (band_idx, band) in OVERLAP_BANDS.into_iter().enumerate() {
            let meds: Vec<f64> = frames
                .iter()
                .filter_map(|f| f.band_medians[band_idx])
                .collect();
            let med_count = meds.len();
            if med_count >= min_band_frames
                && let Some(median_pixels) = median_of(meds)
                && median_pixels > MAX_BAND_MEDIAN_PX
            {
                band_gates.push(ReviewGate::BandMedianExceeded {
                    band,
                    median_pixels,
                    max_median_pixels: MAX_BAND_MEDIAN_PX,
                    contributing_pairs: med_count,
                    total_pairs: frames.len(),
                });
            }
            let p95s: Vec<f64> = frames
                .iter()
                .filter_map(|f| f.band_p95s[band_idx])
                .collect();
            let p95_count = p95s.len();
            if p95_count >= min_band_frames
                && let Some(p95_pixels) = median_of(p95s)
                && p95_pixels > MAX_BAND_P95_PX
            {
                band_gates.push(ReviewGate::BandP95Exceeded {
                    band,
                    p95_pixels,
                    max_p95_pixels: MAX_BAND_P95_PX,
                    contributing_pairs: p95_count,
                    total_pairs: frames.len(),
                });
            }
        }
        if !band_gates.is_empty() {
            let passing_pairs = summaries.iter().filter(|c| pair_passes(c)).count();
            let diagnostics = ReviewDiagnostics {
                passing_pairs,
                total_pairs: frames.len(),
                failing_gates: band_gates,
            };
            return Ok(CalibrationAssessment::NeedsReview {
                reason: diagnostics.format_reason(),
                diagnostics,
            });
        }
    }
    Ok(base)
}

pub(super) fn assess(checks: &[OverlapCheck]) -> Result<CalibrationAssessment, String> {
    // Apply contradiction and worst-frame checks down to sparse frames (>= 5 matches).
    let checked: Vec<(usize, &OverlapCheck)> = checks
        .iter()
        .enumerate()
        .filter(|(_, c)| c.matches >= MIN_CHECKED_MATCHES)
        .collect();
    if checked
        .iter()
        .any(|(_, c)| c.median_pixels.is_some_and(|x| x > FAIL_CHECKED_MEDIAN_PX))
    {
        return Err("independent images contradict the fitted alignment".into());
    }
    let informative: Vec<(usize, &OverlapCheck)> = checks
        .iter()
        .enumerate()
        .filter(|(_, c)| c.matches >= MIN_INFORMATIVE_MATCHES)
        .collect();
    let stats_pool = if informative.is_empty() {
        &checked
    } else {
        &informative
    };
    let med_of_medians = median_of(
        stats_pool
            .iter()
            .filter_map(|(_, c)| c.median_pixels)
            .collect(),
    );
    let med_of_p95 = median_of(
        stats_pool
            .iter()
            .filter_map(|(_, c)| c.p95_pixels)
            .collect(),
    );
    if med_of_medians.is_some_and(|m| m > FAIL_AGGREGATE_MEDIAN_PX)
        || (med_of_p95.is_some_and(|p| p > FAIL_AGGREGATE_P95_WITH_MEDIAN_PX)
            && (med_of_medians.is_some_and(|m| m > MAX_AGGREGATE_MEDIAN_PX)
                || med_of_p95.is_some_and(|p| p > FAIL_AGGREGATE_P95_PX)))
    {
        return Err("independent images contradict the fitted alignment".into());
    }

    let passing = checks.iter().filter(|c| pair_passes(c)).count();

    if !checks.is_empty()
        && checked.iter().all(|(_, c)| {
            c.median_pixels.is_some_and(|x| x <= MAX_CHECKED_MEDIAN_PX)
                && c.p95_pixels.is_some_and(|p| p <= MAX_CHECKED_P95_PX)
        })
        && med_of_medians.is_some_and(|m| m <= MAX_AGGREGATE_MEDIAN_PX)
        && med_of_p95.is_some_and(|p| p <= MAX_AGGREGATE_P95_PX)
        && passing * 2 > checks.len()
    {
        Ok(CalibrationAssessment::Confirmed)
    } else {
        let mut failing_gates = Vec::new();
        if checks.is_empty() {
            failing_gates.push(ReviewGate::NoVerificationPairs);
        } else {
            let majority_passed = passing * 2 > checks.len();
            if !majority_passed {
                failing_gates.push(ReviewGate::MajorityNotPassing {
                    passing_pairs: passing,
                    total_pairs: checks.len(),
                });
                for (idx, c) in checks.iter().enumerate() {
                    if pair_passes(c) {
                        continue;
                    }
                    let pair = idx + 1;
                    if c.matches < MIN_PASSING_MATCHES {
                        failing_gates.push(ReviewGate::InsufficientMatches {
                            pair,
                            matches: c.matches,
                            min_matches: MIN_PASSING_MATCHES,
                        });
                    } else {
                        let bands_ok = populated_bands(c);
                        if bands_ok < MIN_POPULATED_BANDS {
                            failing_gates.push(ReviewGate::InsufficientBandCoverage {
                                pair,
                                bands: c.bands,
                                populated_bands: bands_ok,
                                min_bands: MIN_POPULATED_BANDS,
                                min_matches_per_band: MIN_BAND_MATCHES,
                            });
                        }
                    }
                    if let Some(m) = c.median_pixels
                        && m > MAX_PASSING_MEDIAN_PX
                    {
                        let limit = if c.matches >= MIN_CHECKED_MATCHES && m > MAX_CHECKED_MEDIAN_PX
                        {
                            MAX_CHECKED_MEDIAN_PX
                        } else {
                            MAX_PASSING_MEDIAN_PX
                        };
                        failing_gates.push(ReviewGate::PairMedianExceeded {
                            pair,
                            matches: c.matches,
                            median_pixels: m,
                            max_median_pixels: limit,
                        });
                    }
                    if let Some(p) = c.p95_pixels
                        && p > MAX_PASSING_P95_PX
                    {
                        let limit = if c.matches >= MIN_CHECKED_MATCHES && p > MAX_CHECKED_P95_PX {
                            MAX_CHECKED_P95_PX
                        } else {
                            MAX_PASSING_P95_PX
                        };
                        failing_gates.push(ReviewGate::PairP95Exceeded {
                            pair,
                            matches: c.matches,
                            p95_pixels: p,
                            max_p95_pixels: limit,
                        });
                    }
                }
            } else {
                // Majority passed, so inspect any checked-pair veto (>2.0 px median or >12.0 px p95).
                for &(idx, c) in &checked {
                    let pair = idx + 1;
                    if let Some(m) = c.median_pixels
                        && m > MAX_CHECKED_MEDIAN_PX
                    {
                        failing_gates.push(ReviewGate::PairMedianExceeded {
                            pair,
                            matches: c.matches,
                            median_pixels: m,
                            max_median_pixels: MAX_CHECKED_MEDIAN_PX,
                        });
                    }
                    if let Some(p) = c.p95_pixels
                        && p > MAX_CHECKED_P95_PX
                    {
                        failing_gates.push(ReviewGate::PairP95Exceeded {
                            pair,
                            matches: c.matches,
                            p95_pixels: p,
                            max_p95_pixels: MAX_CHECKED_P95_PX,
                        });
                    }
                }
            }
            if let Some(m) = med_of_medians
                && m > MAX_AGGREGATE_MEDIAN_PX
            {
                failing_gates.push(ReviewGate::AggregateMedianExceeded {
                    median_pixels: m,
                    max_median_pixels: MAX_AGGREGATE_MEDIAN_PX,
                    pool_pairs: stats_pool.len(),
                });
            }
            if let Some(p) = med_of_p95
                && p > MAX_AGGREGATE_P95_PX
            {
                failing_gates.push(ReviewGate::AggregateP95Exceeded {
                    p95_pixels: p,
                    max_p95_pixels: MAX_AGGREGATE_P95_PX,
                    pool_pairs: stats_pool.len(),
                });
            }
        }
        let diagnostics = ReviewDiagnostics {
            passing_pairs: passing,
            total_pairs: checks.len(),
            failing_gates,
        };
        Ok(CalibrationAssessment::NeedsReview {
            reason: diagnostics.format_reason(),
            diagnostics,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires RECO_CALIBRATION_FIXTURES containing align_luma reports and Y planes"]
    fn real_unused_frames_confirm_alignment_and_reject_displaced_geometry() {
        let root = std::path::PathBuf::from(
            std::env::var_os("RECO_CALIBRATION_FIXTURES").expect("fixture directory"),
        );
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("gopro-0.json")).unwrap()).unwrap();
        let cal: Calibration =
            serde_json::from_value(report["result"]["calibration"].clone()).unwrap();
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let control = Control {
            interrupted: &cancelled,
            deadline: std::time::Instant::now() + std::time::Duration::from_secs(30),
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let read = |side: usize| {
            let name = if side == 0 { "left" } else { "right" };
            let data = std::fs::read(root.join(format!("gopro-{name}-1.y"))).unwrap();
            super::super::intake::prepare(
                &data,
                cal.lenses[side].width,
                cal.lenses[side].height,
                &control,
            )
            .unwrap()
        };
        let images = [read(0), read(1)];
        let baseline = check(&cal, &images, &pool, &control).unwrap();
        assert_eq!(
            assess(&[baseline]).unwrap(),
            CalibrationAssessment::Confirmed
        );
        let mut rejected = 0;
        for delta in [-0.04, -0.02, 0.02, 0.04] {
            let mut displaced = cal.clone();
            displaced.projection.camera_rig_mut().unwrap().cameras[1].rotation[0] += delta;
            let evidence = check(&displaced, &images, &pool, &control).unwrap();
            eprintln!("displacement={delta}: {evidence:?}");
            let verdict = assess(&[evidence]);
            assert!(!matches!(verdict, Ok(CalibrationAssessment::Confirmed)));
            rejected += usize::from(verdict.is_err());
        }
        assert!(
            rejected >= 2,
            "displaced geometry should contradict measured correspondences"
        );
    }

    #[test]
    fn confirmation_requires_spread_precision_and_unused_evidence() {
        let good = OverlapCheck {
            matches: 24,
            bands: [8; 3],
            median_pixels: Some(0.4),
            p95_pixels: Some(0.9),
        };
        assert_eq!(
            assess(std::slice::from_ref(&good)).unwrap(),
            CalibrationAssessment::Confirmed
        );
        assert!(matches!(
            assess(&[]).unwrap(),
            CalibrationAssessment::NeedsReview { .. }
        ));
        // Single-band coverage cannot confirm vertical geometry.
        let mut single_band = good.clone();
        single_band.bands = [0, 24, 0];
        assert!(matches!(
            assess(&[single_band]).unwrap(),
            CalibrationAssessment::NeedsReview { .. }
        ));
        // Sparse sky band or turf-heavy pitch distribution with >=2 bands confirms.
        let sparse_sky_band = OverlapCheck {
            matches: 23,
            bands: [4, 9, 10],
            median_pixels: Some(0.29),
            p95_pixels: Some(0.79),
        };
        assert_eq!(
            assess(&[sparse_sky_band]).unwrap(),
            CalibrationAssessment::Confirmed
        );
        let turf_heavy_band = OverlapCheck {
            matches: 63,
            bands: [51, 5, 7],
            median_pixels: Some(0.45),
            p95_pixels: Some(2.5),
        };
        assert_eq!(
            assess(&[turf_heavy_band]).unwrap(),
            CalibrationAssessment::Confirmed
        );
        // Gross median error contradicts.
        let mut bad_median = good.clone();
        bad_median.median_pixels = Some(4.0);
        assert!(assess(&[bad_median]).is_err());
        // Static edge distortion error (elevated median + high p95) contradicts.
        let mut bad_edge = good.clone();
        bad_edge.median_pixels = Some(1.5);
        bad_edge.p95_pixels = Some(7.5);
        assert!(assess(&[bad_edge]).is_err());
        // Single moving-player frame among 3 clean frames still confirms instead of rejecting.
        let mut player_outlier = good.clone();
        player_outlier.p95_pixels = Some(9.5);
        assert_eq!(
            assess(&[good.clone(), good.clone(), player_outlier.clone()]).unwrap(),
            CalibrationAssessment::Confirmed
        );
        // Gross single-frame p95 spike (>12 px) cannot auto-confirm even if 2 other frames pass;
        // 12.0 px stays permitted as a single-frame moving-player tail while 12.1 px lands in NeedsReview.
        let mut border_outlier = good.clone();
        border_outlier.p95_pixels = Some(12.0);
        assert_eq!(
            assess(&[good.clone(), good.clone(), border_outlier]).unwrap(),
            CalibrationAssessment::Confirmed
        );
        let mut gross_outlier = good.clone();
        gross_outlier.p95_pixels = Some(12.1);
        assert!(matches!(
            assess(&[good.clone(), good.clone(), gross_outlier]).unwrap(),
            CalibrationAssessment::NeedsReview { .. }
        ));
        // Same moving-player tail on a lone frame with tight background lands in NeedsReview.
        assert!(matches!(
            assess(&[player_outlier]).unwrap(),
            CalibrationAssessment::NeedsReview { .. }
        ));
        // Elevated p95 on half of checks (1/2) lands in NeedsReview.
        let mut uncertain = good.clone();
        uncertain.p95_pixels = Some(4.5);
        assert!(matches!(
            assess(&[good, uncertain]).unwrap(),
            CalibrationAssessment::NeedsReview { .. }
        ));
    }

    #[test]
    fn sparse_contradiction_and_per_band_drift_guards() {
        // Sparse frame (>= 5 matches) with gross median error contradicts.
        let sparse_bad = OverlapCheck {
            matches: 6,
            bands: [4, 2, 0],
            median_pixels: Some(5.0),
            p95_pixels: Some(7.0),
        };
        assert!(assess(&[sparse_bad]).is_err());

        let base_summary = OverlapCheck {
            matches: 80,
            bands: [70, 6, 4],
            median_pixels: Some(0.3),
            p95_pixels: Some(1.5),
        };
        let frame = |b2_med: Option<f64>| CheckedFrame {
            summary: base_summary.clone(),
            band_medians: [Some(0.25), Some(0.6), b2_med],
            band_p95s: [Some(0.8), None, None],
        };
        // Persistent band-2 drift across 2 of 3 frames downgrades Confirmed to NeedsReview.
        assert!(matches!(
            assess_frames(&[frame(None), frame(Some(5.0)), frame(Some(5.2))]).unwrap(),
            CalibrationAssessment::NeedsReview { .. }
        ));
        // Severe persistent band-2 contradiction (> 8 px) rejects.
        assert!(assess_frames(&[frame(None), frame(Some(9.0)), frame(Some(8.5))]).is_err());
        // Transient single-frame foreground parallax in band 2 does not veto a clean 3-frame fit.
        assert_eq!(
            assess_frames(&[frame(None), frame(None), frame(Some(5.2))]).unwrap(),
            CalibrationAssessment::Confirmed
        );
    }

    #[test]
    fn needs_review_diagnostics_identify_exact_failing_gate_and_thresholds() {
        let good = OverlapCheck {
            matches: 24,
            bands: [8, 8, 8],
            median_pixels: Some(0.4),
            p95_pixels: Some(0.9),
        };

        // 1. No verification pairs.
        match assess(&[]).unwrap() {
            CalibrationAssessment::NeedsReview {
                reason,
                diagnostics,
            } => {
                assert_eq!(diagnostics.passing_pairs, 0);
                assert_eq!(diagnostics.total_pairs, 0);
                assert_eq!(
                    diagnostics.failing_gates,
                    vec![ReviewGate::NoVerificationPairs]
                );
                assert!(reason.contains("0 available"), "{reason}");
            }
            other => panic!("expected NeedsReview, got {other:?}"),
        }

        // 2. Insufficient matches (19 < 20 required) on 2 of 3 pairs -> majority fails.
        let low_matches = OverlapCheck {
            matches: 19,
            bands: [6, 7, 6],
            median_pixels: Some(0.2),
            p95_pixels: Some(0.5),
        };
        match assess(&[good.clone(), low_matches.clone(), low_matches]).unwrap() {
            CalibrationAssessment::NeedsReview {
                reason,
                diagnostics,
            } => {
                assert_eq!((diagnostics.passing_pairs, diagnostics.total_pairs), (1, 3));
                assert!(
                    diagnostics
                        .failing_gates
                        .contains(&ReviewGate::MajorityNotPassing {
                            passing_pairs: 1,
                            total_pairs: 3,
                        })
                );
                assert!(
                    diagnostics
                        .failing_gates
                        .contains(&ReviewGate::InsufficientMatches {
                            pair: 2,
                            matches: 19,
                            min_matches: 20,
                        })
                );
                assert!(
                    diagnostics
                        .failing_gates
                        .contains(&ReviewGate::InsufficientMatches {
                            pair: 3,
                            matches: 19,
                            min_matches: 20,
                        })
                );
                assert!(
                    reason.contains("1 of 3 verification pairs passed")
                        && reason.contains("pair 2 had 19 matches (20 required)")
                        && reason.contains("pair 3 had 19 matches (20 required)"),
                    "{reason}"
                );
            }
            other => panic!("expected NeedsReview, got {other:?}"),
        }

        // 3. Insufficient vertical band coverage ([3, 18, 3] has only 1 band >= 4 matches).
        let concentrated = OverlapCheck {
            matches: 24,
            bands: [3, 18, 3],
            median_pixels: Some(0.2),
            p95_pixels: Some(0.5),
        };
        match assess(&[good.clone(), concentrated.clone(), concentrated]).unwrap() {
            CalibrationAssessment::NeedsReview {
                reason,
                diagnostics,
            } => {
                assert_eq!((diagnostics.passing_pairs, diagnostics.total_pairs), (1, 3));
                assert!(diagnostics.failing_gates.contains(
                    &ReviewGate::InsufficientBandCoverage {
                        pair: 2,
                        bands: [3, 18, 3],
                        populated_bands: 1,
                        min_bands: 2,
                        min_matches_per_band: 4,
                    }
                ));
                assert!(
                    reason.contains("1/2 vertical bands")
                        && reason.contains("upper 3, middle 18, lower 3"),
                    "{reason}"
                );
            }
            other => panic!("expected NeedsReview, got {other:?}"),
        }

        // 4. Sparse high p95 tail veto: 2 good checks + 1 sparse 5-match check with p95 13.0 > 12.0.
        let sparse_tail = OverlapCheck {
            matches: 5,
            bands: [2, 3, 0],
            median_pixels: Some(0.6),
            p95_pixels: Some(13.0),
        };
        match assess(&[good.clone(), good.clone(), sparse_tail]).unwrap() {
            CalibrationAssessment::NeedsReview {
                reason,
                diagnostics,
            } => {
                assert_eq!((diagnostics.passing_pairs, diagnostics.total_pairs), (2, 3));
                assert_eq!(
                    diagnostics.failing_gates,
                    vec![ReviewGate::PairP95Exceeded {
                        pair: 3,
                        matches: 5,
                        p95_pixels: 13.0,
                        max_p95_pixels: 12.0,
                    }]
                );
                assert!(
                    reason.contains("2 of 3 verification pairs passed")
                        && reason.contains(
                            "pair 3 (5 matches) had p95 error 13.00 px (limit <= 12.00 px)"
                        ),
                    "{reason}"
                );
            }
            other => panic!("expected NeedsReview, got {other:?}"),
        }

        // 5. Aggregate p95 exceeded when individual pairs pass (3.51 <= 4.0, > 3.50 aggregate).
        let border_p95 = OverlapCheck {
            matches: 24,
            bands: [8, 8, 8],
            median_pixels: Some(0.4),
            p95_pixels: Some(3.51),
        };
        match assess(&[border_p95.clone(), border_p95]).unwrap() {
            CalibrationAssessment::NeedsReview {
                reason,
                diagnostics,
            } => {
                assert_eq!((diagnostics.passing_pairs, diagnostics.total_pairs), (2, 2));
                assert_eq!(
                    diagnostics.failing_gates,
                    vec![ReviewGate::AggregateP95Exceeded {
                        p95_pixels: 3.51,
                        max_p95_pixels: 3.5,
                        pool_pairs: 2,
                    }]
                );
                assert!(
                    reason.contains("aggregate p95 error was 3.51 px (limit <= 3.50 px"),
                    "{reason}"
                );
            }
            other => panic!("expected NeedsReview, got {other:?}"),
        }

        // 6. Majority fail due to elevated per-pair p95 (1 of 2 passed).
        let elevated_p95 = OverlapCheck {
            matches: 24,
            bands: [8, 8, 8],
            median_pixels: Some(0.4),
            p95_pixels: Some(4.5),
        };
        match assess(&[good.clone(), elevated_p95]).unwrap() {
            CalibrationAssessment::NeedsReview {
                reason,
                diagnostics,
            } => {
                assert_eq!((diagnostics.passing_pairs, diagnostics.total_pairs), (1, 2));
                assert!(
                    diagnostics
                        .failing_gates
                        .contains(&ReviewGate::MajorityNotPassing {
                            passing_pairs: 1,
                            total_pairs: 2,
                        })
                );
                assert!(
                    diagnostics
                        .failing_gates
                        .contains(&ReviewGate::PairP95Exceeded {
                            pair: 2,
                            matches: 24,
                            p95_pixels: 4.5,
                            max_p95_pixels: 4.0,
                        })
                );
                assert!(
                    reason.contains("1 of 2 verification pairs passed")
                        && reason.contains(
                            "pair 2 (24 matches) had p95 error 4.50 px (limit <= 4.00 px)"
                        ),
                    "{reason}"
                );
            }
            other => panic!("expected NeedsReview, got {other:?}"),
        }

        // 7. Band override (both median on lower band and p95 on upper band).
        let base_summary = OverlapCheck {
            matches: 80,
            bands: [70, 6, 4],
            median_pixels: Some(0.3),
            p95_pixels: Some(1.5),
        };
        let lower_frames = [
            CheckedFrame {
                summary: base_summary.clone(),
                band_medians: [Some(0.25), Some(0.6), None],
                band_p95s: [Some(0.8), None, None],
            },
            CheckedFrame {
                summary: base_summary.clone(),
                band_medians: [Some(0.25), Some(0.6), Some(5.0)],
                band_p95s: [Some(0.8), None, None],
            },
            CheckedFrame {
                summary: base_summary.clone(),
                band_medians: [Some(0.25), Some(0.6), Some(5.2)],
                band_p95s: [Some(0.8), None, None],
            },
        ];
        match assess_frames(&lower_frames).unwrap() {
            CalibrationAssessment::NeedsReview {
                reason,
                diagnostics,
            } => {
                assert_eq!((diagnostics.passing_pairs, diagnostics.total_pairs), (3, 3));
                assert_eq!(
                    diagnostics.failing_gates,
                    vec![ReviewGate::BandMedianExceeded {
                        band: OverlapBand::Lower,
                        median_pixels: 5.1,
                        max_median_pixels: 4.5,
                        contributing_pairs: 2,
                        total_pairs: 3,
                    }]
                );
                assert!(
                    reason.contains(
                        "lower band had median error 5.10 px (limit <= 4.50 px across 2/3 pairs)"
                    ),
                    "{reason}"
                );
            }
            other => panic!("expected NeedsReview, got {other:?}"),
        }

        let upper_tail_frames = [
            CheckedFrame {
                summary: base_summary.clone(),
                band_medians: [Some(0.4), Some(0.5), Some(0.5)],
                band_p95s: [Some(13.25), None, None],
            },
            CheckedFrame {
                summary: base_summary,
                band_medians: [Some(0.4), Some(0.5), Some(0.5)],
                band_p95s: [Some(13.75), None, None],
            },
        ];
        match assess_frames(&upper_tail_frames).unwrap() {
            CalibrationAssessment::NeedsReview {
                reason,
                diagnostics,
            } => {
                assert_eq!((diagnostics.passing_pairs, diagnostics.total_pairs), (2, 2));
                assert_eq!(
                    diagnostics.failing_gates,
                    vec![ReviewGate::BandP95Exceeded {
                        band: OverlapBand::Upper,
                        p95_pixels: 13.5,
                        max_p95_pixels: 12.0,
                        contributing_pairs: 2,
                        total_pairs: 2,
                    }]
                );
                assert!(
                    reason.contains(
                        "upper band had p95 error 13.50 px (limit <= 12.00 px across 2/2 pairs)"
                    ),
                    "{reason}"
                );
            }
            other => panic!("expected NeedsReview, got {other:?}"),
        }
    }
}
