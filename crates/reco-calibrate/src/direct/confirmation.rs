//! Verify unused images against the fitted mapping, without feeding observations back to fitting.

use super::{
    matching::{Image, measure},
    preparation::blur,
    solver::Control,
    support,
};
use crate::{CalibrationAssessment, OverlapCheck};
use reco_core::calibration::Calibration;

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

fn has_vertical_spread(check: &OverlapCheck) -> bool {
    check.matches >= 20 && check.bands.iter().filter(|&&n| n >= 4).count() >= 2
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
        if vals.len() >= min_band_frames && median_of(vals).is_some_and(|m| m > 8.0) {
            return Err("independent images contradict the fitted alignment".into());
        }
    }
    if matches!(base, CalibrationAssessment::Confirmed) {
        let bad_band = (0..3).any(|band| {
            let meds: Vec<f64> = frames.iter().filter_map(|f| f.band_medians[band]).collect();
            let p95s: Vec<f64> = frames.iter().filter_map(|f| f.band_p95s[band]).collect();
            (meds.len() >= min_band_frames && median_of(meds).is_some_and(|m| m > 4.5))
                || (p95s.len() >= min_band_frames && median_of(p95s).is_some_and(|p| p > 12.0))
        });
        if bad_band {
            return Ok(CalibrationAssessment::NeedsReview {
                reason: "Independent overlap checks show elevated error in one vertical band; inspect the seam before applying.".into(),
            });
        }
    }
    Ok(base)
}

pub(super) fn assess(checks: &[OverlapCheck]) -> Result<CalibrationAssessment, String> {
    // Apply contradiction and worst-frame checks down to sparse frames (>= 5 matches).
    let checked: Vec<&OverlapCheck> = checks.iter().filter(|c| c.matches >= 5).collect();
    if checked
        .iter()
        .any(|c| c.median_pixels.is_some_and(|x| x > 4.5))
    {
        return Err("independent images contradict the fitted alignment".into());
    }
    let informative: Vec<&OverlapCheck> = checks.iter().filter(|c| c.matches >= 15).collect();
    let stats_pool = if informative.is_empty() {
        &checked
    } else {
        &informative
    };
    let med_of_medians = median_of(stats_pool.iter().filter_map(|c| c.median_pixels).collect());
    let med_of_p95 = median_of(stats_pool.iter().filter_map(|c| c.p95_pixels).collect());
    if med_of_medians.is_some_and(|m| m > 3.0)
        || (med_of_p95.is_some_and(|p| p > 6.0)
            && (med_of_medians.is_some_and(|m| m > 1.25) || med_of_p95.is_some_and(|p| p > 10.0)))
    {
        return Err("independent images contradict the fitted alignment".into());
    }

    let passing = checks
        .iter()
        .filter(|c| {
            has_vertical_spread(c)
                && c.median_pixels.is_some_and(|x| x <= 1.25)
                && c.p95_pixels.is_some_and(|x| x <= 4.0)
        })
        .count();

    if !checks.is_empty()
        && checked.iter().all(|c| {
            c.median_pixels.is_some_and(|x| x <= 2.0) && c.p95_pixels.is_some_and(|p| p <= 12.0)
        })
        && med_of_medians.is_some_and(|m| m <= 1.25)
        && med_of_p95.is_some_and(|p| p <= 3.5)
        && passing * 2 > checks.len()
    {
        Ok(CalibrationAssessment::Confirmed)
    } else {
        Ok(CalibrationAssessment::NeedsReview {
            reason: "Independent overlap checks lack sufficient coverage or precision; inspect the seam before applying.".into()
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
}
