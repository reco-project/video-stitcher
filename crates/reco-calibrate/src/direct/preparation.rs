//! Bounded Gaussian image preparation and multi-scale `Trf` fitting stages.

use super::kernel::{Pair, Stage, normalize, sample, validate_layout};
use super::matching::Image;
use super::solver::{Control, N, Solution, SolveSpec, photometric_soft_l1_cost, solve_native};
use super::support::{balance_vertical_bands, select_patches};
use crate::field_corners::FieldCornerConstraints;
use reco_core::calibration::Calibration;

pub(crate) struct FitStages {
    pub(crate) stages: Vec<Solution>,
    pub(crate) training_rmse: f64,
}

impl FitStages {
    pub(super) fn into_calibration(mut self) -> Result<Calibration, String> {
        self.stages
            .pop()
            .map(|s| s.calibration)
            .ok_or("missing fitted calibration".into())
    }
}

/// Caches blurred `[left, right]` pairs by Gaussian sigma so repeated coarse/matching/refine
/// stages reuse identical convolutions instead of recomputing them.
pub(crate) struct BlurCache<'a> {
    pub(crate) images: &'a [Image; 2],
    entries: Vec<(u64, [Image; 2])>,
}

impl<'a> BlurCache<'a> {
    pub(crate) fn new(images: &'a [Image; 2]) -> Self {
        Self {
            images,
            entries: Vec::new(),
        }
    }

    pub(crate) fn get(
        &mut self,
        sigma: f64,
        check: impl Fn() -> Result<(), String>,
    ) -> Result<&[Image; 2], String> {
        let key = sigma.to_bits();
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            return Ok(&self.entries[pos].1);
        }
        let pair = [
            blur(&self.images[0], sigma, &check)?,
            blur(&self.images[1], sigma, &check)?,
        ];
        self.entries.push((key, pair));
        Ok(&self.entries.last().expect("just pushed").1)
    }
}

/// Multi-scale coarse alignment (`sigma = [8.0, 4.0, 2.0, 0.7]`) using a shared [`BlurCache`].
pub(crate) fn coarse_cached(
    seed: Calibration,
    cache: &mut BlurCache<'_>,
    patches: &[Vec<[f64; 2]>],
    estimate_optics: [bool; 2],
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
) -> Result<FitStages, String> {
    fit_pass(
        seed,
        cache,
        patches,
        estimate_optics,
        &[8.0, 4.0, 2.0, 0.7],
        true,
        None,
        pool,
        control,
    )
}

/// Fine alignment (`sigma = [2.0, 0.7]`) with optional blind field-corner constraints
/// and optional bounded supplied-profile trim.
pub(crate) fn refine_cached(
    seed: Calibration,
    cache: &mut BlurCache<'_>,
    patches: &[Vec<[f64; 2]>],
    estimate_optics: [bool; 2],
    field_corners: Option<&FieldCornerConstraints>,
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
) -> Result<FitStages, String> {
    let mut fit = fit_pass(
        seed,
        cache,
        patches,
        estimate_optics,
        &[2.0, 0.7],
        false,
        field_corners,
        pool,
        control,
    )?;
    control.check()?;
    if fit.stages.last().is_none_or(|result| result.margin < 0.0) {
        return Err("refined optics do not cover both sensors".into());
    }
    if let Some(fixed) = fit.stages.last()
        && estimate_optics == [false, false]
        && let Some((trimmed, trimmed_rmse)) =
            maybe_refine_supplied_optics(&fixed.calibration, cache, patches, pool, control)?
    {
        fit.training_rmse = trimmed_rmse;
        fit.stages.push(trimmed);
    }
    Ok(fit)
}

/// Trim per-camera intrinsics `(fx ±5%, k1 ±0.05, cy ±3%)` around supplied profiles while
/// keeping `k2..k4` locked, accepting only when frame-0 photometric Soft-L1 cost drops by
/// at least 1% with zero lost patches and non-worsening on the initial patch set.
fn maybe_refine_supplied_optics(
    fixed_cal: &Calibration,
    cache: &mut BlurCache<'_>,
    patches: &[Vec<[f64; 2]>],
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
) -> Result<Option<(Solution, f64)>, String> {
    control.check()?;
    let verify_patches =
        |cal: &Calibration, cache: &mut BlurCache<'_>| -> Result<Vec<Vec<[f64; 2]>>, String> {
            const INTERIOR_MARGIN: f64 = 0.04;
            let interior = select_patches(cal, &cache.images[0], INTERIOR_MARGIN, true, || {
                control.check()
            })?;
            let full_patches = if interior.len() >= 30 {
                interior
            } else {
                patches.to_vec()
            };
            let measured = {
                let prepared = cache.get(1.2, || control.check())?;
                super::matching::measure(cal, prepared, &full_patches, pool, &|| control.check())?
            };
            let mut verified: Vec<Vec<[f64; 2]>> = measured
                .into_iter()
                .zip(full_patches)
                .filter_map(|(m, patch)| m.accepted.then_some(patch))
                .collect();
            let map01 = cal.source_correspondence(0, 1).map_err(|e| e.to_string())?;
            let [sw, sh] = cache.images[0].dimensions();
            for anchor in patches {
                let in_interior = anchor.iter().all(|p| {
                    map01
                        .map([(p[0] + 0.5) / sw as f64, (p[1] + 0.5) / sh as f64])
                        .is_some_and(|q| {
                            q.iter()
                                .all(|&v| v > INTERIOR_MARGIN && v < 1.0 - INTERIOR_MARGIN)
                        })
                });
                if !in_interior {
                    continue;
                }
                let ac = anchor[anchor.len() / 2];
                let dup = verified.iter().any(|p| {
                    let pc = p[p.len() / 2];
                    (pc[0] - ac[0]).hypot(pc[1] - ac[1]) < 4.0
                });
                if !dup {
                    verified.push(anchor.clone());
                }
            }
            Ok(balance_vertical_bands(
                verified,
                cache.images[0].dimensions()[1],
                |p| p[p.len() / 2][1],
            ))
        };

    let verified1 = verify_patches(fixed_cal, cache)?;
    if verified1.len() < 15 {
        return Ok(None);
    }
    let spec = SolveSpec::supplied_trim(fixed_cal)?;
    let stage1_fine = prepare_cached(cache, &verified1, 0.7, || control.check())?;
    let mut x = vec![0.0; N];
    let mut pass1: Option<Solution> = None;
    for &sigma in &[2.0, 0.7] {
        control.check()?;
        let stage = if sigma == 0.7 {
            None
        } else {
            Some(prepare_cached(cache, &verified1, sigma, || {
                control.check()
            })?)
        };
        let stage_ref = stage.as_ref().unwrap_or(&stage1_fine);
        let result = match solve_native(fixed_cal.clone(), x, spec, stage_ref, None, pool, control)
        {
            Ok(solution) if solution.success => solution,
            Err(_) => {
                control.check()?;
                return Ok(None);
            }
            _ => return Ok(None),
        };
        x = result.x.clone();
        pass1 = Some(result);
    }
    let pass1 = match pass1 {
        Some(solution) if solution.margin >= 0.0 => solution,
        _ => return Ok(None),
    };

    let verified2 = verify_patches(&pass1.calibration, cache)?;
    let verified = if verified2.len() >= 15 {
        verified2
    } else {
        verified1
    };
    let stage_fine = prepare_cached(cache, &verified, 0.7, || control.check())?;
    let (fixed_photo1, _) = photometric_soft_l1_cost(&stage1_fine, fixed_cal, || control.check())?;
    let (fixed_photo, fixed_lost) =
        photometric_soft_l1_cost(&stage_fine, fixed_cal, || control.check())?;
    if !fixed_photo.is_finite() || fixed_photo <= 0.0 || !fixed_photo1.is_finite() {
        return Ok(None);
    }

    let candidate = match solve_native(fixed_cal.clone(), x, spec, &stage_fine, None, pool, control)
    {
        Ok(solution) if solution.success => solution,
        Err(_) => {
            control.check()?;
            pass1
        }
        _ => pass1,
    };
    if candidate.margin < 0.0 {
        return Ok(None);
    }
    let (trimmed_photo1, trimmed_lost1) =
        photometric_soft_l1_cost(&stage1_fine, &candidate.calibration, || control.check())?;
    let (trimmed_photo, trimmed_lost) =
        photometric_soft_l1_cost(&stage_fine, &candidate.calibration, || control.check())?;
    const MIN_IMPROVEMENT_FACTOR: f64 = 0.99;
    if trimmed_lost > 0
        || trimmed_lost1 > 0
        || !trimmed_photo.is_finite()
        || !trimmed_photo1.is_finite()
        || trimmed_photo >= fixed_photo * MIN_IMPROVEMENT_FACTOR
        || trimmed_photo1 > fixed_photo1
    {
        log::debug!(
            "Supplied-profile per-camera trim rejected: photo {fixed_photo:.6} -> {trimmed_photo:.6} (base {fixed_photo1:.6} -> {trimmed_photo1:.6}), lost {fixed_lost} -> {trimmed_lost}"
        );
        return Ok(None);
    }
    let mut values = Vec::new();
    let _ = stage_fine.residual_checked(&candidate.calibration, &mut values, || control.check())?;
    let trimmed_rmse = if values.is_empty() {
        f64::INFINITY
    } else {
        (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
    };
    let drop = (fixed_photo - trimmed_photo) / fixed_photo;
    log::info!(
        "Supplied-profile per-camera trim accepted: verified_patches={}, photo {fixed_photo:.6} -> {trimmed_photo:.6} ({:+.2}%) | L0 fx {:.1}->{:.1} cy {:.1}->{:.1} k1 {:.4}->{:.4} | L1 fx {:.1}->{:.1} cy {:.1}->{:.1} k1 {:.4}->{:.4}",
        verified.len(),
        -drop * 100.0,
        fixed_cal.lenses[0].fx,
        candidate.calibration.lenses[0].fx,
        fixed_cal.lenses[0].cy,
        candidate.calibration.lenses[0].cy,
        fixed_cal.lenses[0].distortion[0],
        candidate.calibration.lenses[0].distortion[0],
        fixed_cal.lenses[1].fx,
        candidate.calibration.lenses[1].fx,
        fixed_cal.lenses[1].cy,
        candidate.calibration.lenses[1].cy,
        fixed_cal.lenses[1].distortion[0],
        candidate.calibration.lenses[1].distortion[0],
    );
    Ok(Some((candidate, trimmed_rmse)))
}

#[allow(clippy::too_many_arguments)]
fn fit_pass(
    seed: Calibration,
    cache: &mut BlurCache<'_>,
    patches: &[Vec<[f64; 2]>],
    estimate_optics: [bool; 2],
    sigmas: &[f64],
    is_coarse: bool,
    field_corners: Option<&FieldCornerConstraints>,
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
) -> Result<FitStages, String> {
    control.check()?;
    seed.validate().map_err(|e| e.to_string())?;
    if patches.len() < 15 {
        return Err("insufficient fitting patches".into());
    }
    let spec = SolveSpec::blind(&seed, estimate_optics)?;
    let mut solutions: Vec<Solution> = Vec::new();
    let mut x = vec![0.0; N];
    let mut training_rmse = f64::INFINITY;
    for &sigma in sigmas {
        control.check()?;
        let stage = prepare_cached(cache, patches, sigma, || control.check())?;
        if solutions.is_empty() {
            let images = cache.images;
            let [width, height] = images[0].dimensions();
            let mut informative = 0;
            for patch in patches {
                control.check()?;
                let mut values: Vec<_> = patch
                    .iter()
                    .map(|&p| sample(images[0].values(), width, height, p))
                    .collect();
                if normalize(&mut values) > 0.012 {
                    informative += 1;
                }
            }
            if informative < 15 {
                return Err("insufficient textured fitting patches".into());
            }
        }
        let result = solve_native(seed.clone(), x, spec, &stage, field_corners, pool, control)?;
        if !result.success && !is_coarse {
            return Err(format!(
                "direct refinement at blur {sigma} did not converge after {} iterations: {}",
                result.iterations, result.status
            ));
        }
        if sigma == 0.7 {
            let mut values = Vec::new();
            let lost_patches =
                stage.residual_checked(&result.calibration, &mut values, || control.check())?;
            training_rmse =
                (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt();
            if !is_coarse && result.margin >= 0.0 && lost_patches != 0 {
                return Err("refined mapping lost fitting support".into());
            }
        }
        x = result.x.clone();
        solutions.push(result);
    }
    control.check()?;
    Ok(FitStages {
        stages: solutions,
        training_rmse,
    })
}

fn reflected(index: isize, length: usize) -> usize {
    let period = 2 * (length as isize - 1);
    let index = index.rem_euclid(period);
    index.min(period - index) as usize
}

/// Separable Gaussian with four-sigma support and reflected image boundaries.
pub(crate) fn blur(
    image: &Image,
    sigma: f64,
    check: impl Fn() -> Result<(), String>,
) -> Result<Image, String> {
    check()?;
    if !sigma.is_finite() || !(0.1..=8.0).contains(&sigma) {
        return Err("invalid preparation blur scale".into());
    }
    let [width, height] = image.dimensions();
    if width * height > 4_000_000 {
        return Err("excessive preparation image".into());
    }
    let length = ((8.0 * sigma + 1.0).round_ties_even() as usize) | 1;
    let radius = (length / 2) as isize;
    let mut kernel: Vec<f64> = (-radius..=radius)
        .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp())
        .collect();
    let sum: f64 = kernel.iter().sum();
    for weight in &mut kernel {
        *weight /= sum;
    }
    let mut horizontal = vec![0.0; width * height];
    let r_u = radius as usize;
    let interior_start = r_u.min(width);
    let interior_end = width.saturating_sub(r_u).max(interior_start);
    for (y, row) in horizontal.chunks_exact_mut(width).enumerate() {
        check()?;
        let input = &image.values()[y * width..(y + 1) * width];
        for (x, value) in row[..interior_start].iter_mut().enumerate() {
            *value = kernel
                .iter()
                .enumerate()
                .map(|(k, weight)| {
                    weight * input[reflected(x as isize + k as isize - radius, width)]
                })
                .sum();
        }
        for (idx, value) in row[interior_start..interior_end].iter_mut().enumerate() {
            let x0 = idx;
            let mut acc = 0.0;
            for (&w, &v) in kernel.iter().zip(&input[x0..x0 + length]) {
                acc += w * v;
            }
            *value = acc;
        }
        for (offset, value) in row[interior_end..].iter_mut().enumerate() {
            let x = interior_end + offset;
            *value = kernel
                .iter()
                .enumerate()
                .map(|(k, weight)| {
                    weight * input[reflected(x as isize + k as isize - radius, width)]
                })
                .sum();
        }
    }
    let mut values = vec![0.0; width * height];
    for (y, row) in values.chunks_exact_mut(width).enumerate() {
        check()?;
        for (k, weight) in kernel.iter().enumerate() {
            let source_y = reflected(y as isize + k as isize - radius, height);
            for (output, input) in row
                .iter_mut()
                .zip(&horizontal[source_y * width..(source_y + 1) * width])
            {
                *output += weight * input;
            }
        }
        for value in row {
            *value = value.clamp(0.0, 1.0);
        }
    }
    check()?;
    Image::new(width, height, values)
}

fn prepare_cached(
    cache: &mut BlurCache<'_>,
    patches: &[Vec<[f64; 2]>],
    sigma: f64,
    check: impl Fn() -> Result<(), String>,
) -> Result<Stage, String> {
    check()?;
    let samples = patches.first().ok_or("missing fitting patches")?.len();
    let count = patches
        .len()
        .checked_mul(samples)
        .ok_or("excessive fitting patches")?;
    let [width, height] = cache.images[1].dimensions();
    validate_layout(width, height, count, samples, 1)?;
    let [source_width, source_height] = cache.images[0].dimensions();
    if patches.iter().any(|p| {
        p.len() != samples
            || p.iter().any(|point| {
                !point.iter().all(|v| v.is_finite())
                    || point[0] < 0.0
                    || point[1] < 0.0
                    || point[0] >= (source_width - 1) as f64
                    || point[1] >= (source_height - 1) as f64
            })
    }) {
        return Err("invalid fitting patch coordinates".into());
    }
    let blurred = cache.get(sigma, &check)?;
    let left = &blurred[0];
    let mut target = Vec::with_capacity(count);
    let mut points = Vec::with_capacity(count);
    for patch in patches {
        check()?;
        let start = target.len();
        for &point in patch {
            target.push(sample(left.values(), source_width, source_height, point));
            points.push([
                (point[0] + 0.5) / source_width as f64,
                (point[1] + 0.5) / source_height as f64,
            ]);
        }
        normalize(&mut target[start..]);
    }
    let right = blurred[1].values_arc();
    check()?;
    Stage::new(width, height, samples, points, vec![Pair { target, right }])
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::{Framing, Lens};
    use reco_core::projection::CameraRig;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    #[test]
    fn reflection_and_blur_preserve_constants_and_cancel_cleanly() {
        assert_eq!(
            (-5..=8).map(|i| reflected(i, 4)).collect::<Vec<_>>(),
            [1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2]
        );
        let image = Image::new(4, 4, vec![0.7; 16]).unwrap();
        for sigma in [0.7, 1.2, 2.0, 4.0, 8.0] {
            let result = blur(&image, sigma, || Ok(())).unwrap();
            assert!(result.values().iter().all(|v| (v - 0.7).abs() < 1e-14));
        }
        let big = Image::new(128, 128, vec![0.5; 128 * 128]).unwrap();
        let calls = Cell::new(0);
        let err = blur(&big, 8.0, || {
            calls.set(calls.get() + 1);
            if calls.get() == 4 {
                Err("cancelled".into())
            } else {
                Ok(())
            }
        });
        assert!(matches!(err, Err(m) if m == "cancelled"));
    }

    #[test]
    fn refinement_rejects_cancelled_expired_or_untextured_input() {
        let lens = Lens::fisheye(640, 480, 384.0, 384.0, 320.0, 240.0, [0.0; 4]);
        let seed = Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        let images = [
            Image::new(32, 32, vec![0.5; 1024]).unwrap(),
            Image::new(32, 32, vec![0.5; 1024]).unwrap(),
        ];
        let patches = vec![vec![[12.0, 12.0]; 49]; 15];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let interrupted = AtomicBool::new(true);
        let mut control = Control {
            interrupted: &interrupted,
            deadline: Instant::now() + Duration::from_secs(1),
        };
        let run = |control: &Control<'_>| {
            let mut cache = BlurCache::new(&images);
            refine_cached(
                seed.clone(),
                &mut cache,
                &patches,
                [false; 2],
                None,
                &pool,
                control,
            )
        };
        assert_eq!(run(&control).err().unwrap(), "calibration cancelled");
        interrupted.store(false, Ordering::Relaxed);
        assert_eq!(
            run(&control).err().unwrap(),
            "insufficient textured fitting patches"
        );
        control.deadline = Instant::now();
        assert_eq!(
            run(&control).err().unwrap(),
            "calibration time limit reached"
        );
    }
}
