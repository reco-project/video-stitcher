//! Unified single-pair alignment workflow: coarse overlap discovery -> multi-scale TRF -> verified refinement.

use super::matching::{Image, measure};
use super::preparation::{BlurCache, coarse_cached, refine_cached};
use super::solver::{Control, Solution};
use super::support::{balance_vertical_bands, select_patches};
use reco_core::calibration::{Calibration, FieldCorners};
use std::time::{Duration, Instant};

pub(crate) struct Proposal {
    pub(crate) refinement: Vec<Solution>,
    pub(crate) training_rmse: f64,
    pub(crate) initial_patches: usize,
    pub(crate) matched_training_patches: usize,
    pub(crate) fitting_patches: usize,
    pub(crate) elapsed: Duration,
}

/// Align an image pair using direct pixel overlap discovery and multi-scale TRF refinement.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit(
    seed: Calibration,
    images: &[Image; 2],
    optics: [bool; 2],
    field_corners: Option<&FieldCorners>,
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
    on_status: &mut dyn FnMut(String),
) -> Result<Proposal, String> {
    let mut cache = BlurCache::new(images);
    let starts = super::overlap::discover(&seed, images, optics, pool, control, on_status)?;
    const TIGHT_TRAINING_RMSE: f64 = 0.30;
    const MAX_EXTRA_STARTS_AFTER_CONVERGED: usize = 2;
    let total_starts = starts.len();
    let mut best: Option<Proposal> = None;
    let mut extra_after_converged = 0usize;
    let mut last_error = String::from("overlap discovery produced no converged alignment");

    for (idx, start) in starts.into_iter().enumerate() {
        control.check()?;
        if best.is_some() {
            if extra_after_converged >= MAX_EXTRA_STARTS_AFTER_CONVERGED {
                break;
            }
            extra_after_converged += 1;
        }
        on_status(format!(
            "Refining overlap candidate {}/{total_starts}",
            idx + 1
        ));
        control.check()?;
        match evaluate_start(
            start,
            images,
            &mut cache,
            optics,
            field_corners,
            pool,
            control,
        ) {
            Ok(proposal) => {
                let rmse = proposal.training_rmse;
                let is_better = best.as_ref().is_none_or(|prev| rmse < prev.training_rmse);
                if is_better {
                    best = Some(proposal);
                }
                if rmse <= TIGHT_TRAINING_RMSE {
                    break;
                }
            }
            Err(reason) => {
                log::debug!("Overlap candidate rejected: {reason}");
                last_error = reason;
            }
        }
    }
    control.check()?;
    best.ok_or(last_error)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_start(
    start: Calibration,
    images: &[Image; 2],
    cache: &mut BlurCache<'_>,
    optics: [bool; 2],
    field_corners: Option<&FieldCorners>,
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
) -> Result<Proposal, String> {
    let started = Instant::now();
    control.check()?;
    let coarse_patches = select_patches(&start, &images[0], 0.005, true, || control.check())?;
    if coarse_patches.len() < 15 {
        return Err("insufficient textured overlap".into());
    }
    let coarse_cal =
        coarse_cached(start, cache, &coarse_patches, optics, pool, control)?.into_calibration()?;
    refine_from_seed(
        coarse_cal,
        images,
        cache,
        optics,
        field_corners,
        pool,
        control,
        started,
    )
}

/// Fine overlap patch selection, bidirectional outlier filtering, and TRF refinement
/// starting from an already aligned calibration (skipping overlap discovery and coarse fit).
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_from_seed(
    seed: Calibration,
    images: &[Image; 2],
    cache: &mut BlurCache<'_>,
    optics: [bool; 2],
    field_corners: Option<&FieldCorners>,
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
    started: Instant,
) -> Result<Proposal, String> {
    control.check()?;
    // Select clean interior patches on the aligned seed and filter out foreground/moving
    // outliers via bidirectional patch matching before fine TRF refinement.
    let support = select_patches(&seed, &images[0], 0.02, true, || control.check())?;
    let initial_patches = support.len();
    if initial_patches < 15 {
        return Err("insufficient textured overlap after coarse fit".into());
    }
    let measured = {
        let prepared = cache.get(1.2, || control.check())?;
        measure(&seed, prepared, &support, pool, &|| control.check())?
    };
    let accepted: Vec<Vec<[f64; 2]>> = measured
        .into_iter()
        .zip(support)
        .filter_map(|(m, patch)| (m.accepted && m.target.is_some()).then_some(patch))
        .collect();
    let matched_training_patches = accepted.len();
    if matched_training_patches < 15 {
        return Err("insufficient image-measured initialization".into());
    }
    let balanced =
        balance_vertical_bands(accepted, images[0].dimensions()[1], |p| p[p.len() / 2][1]);
    let fitting_patches = balanced.len();
    let refined = refine_cached(seed, cache, &balanced, optics, field_corners, pool, control)?;
    control.check()?;
    Ok(Proposal {
        refinement: refined.stages,
        training_rmse: refined.training_rmse,
        initial_patches,
        matched_training_patches,
        fitting_patches,
        elapsed: started.elapsed(),
    })
}
