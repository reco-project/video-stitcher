//! Coarse placement discovery from normalized luminance across the predicted overlap.

use super::kernel::sample;
use super::matching::Image;
use super::preparation::blur;
use super::solver::{Control, N, PLACEMENT, decode_parameters};
use image::{ImageBuffer, Luma, imageops};
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use reco_core::calibration::{Calibration, Framing};
use reco_core::projection::RigCamera;
use reco_core::projection::camera_rig::NormalizedKb4;
use reco_core::projection::spherical_map::rodrigues_matrix;
use std::f64::consts::PI;
use std::sync::OnceLock;

const FOCALS: [f64; 3] = [0.4, 0.65, 1.0];

struct GridPose {
    flip_id: usize,
    rot0: [f64; 3],
    rot1: [f64; 3],
    r01: Matrix3<f64>,
}

fn coarse_grid_poses() -> &'static [GridPose] {
    static GRID: OnceLock<Vec<GridPose>> = OnceLock::new();
    GRID.get_or_init(|| {
        // Sweeps roll, horizontal separation (up to ~2.30 rad), relative pitch (±0.20 rad),
        // and all 4 upright/inverted mounting combinations on S²:
        // (0, 0), (π, 0), (0, π), and dual-inverted (π, π).
        const FLIPS: [(f64, f64); 4] = [(0.0, 0.0), (PI, 0.0), (0.0, PI), (PI, PI)];
        let mut poses = Vec::with_capacity(FLIPS.len() * 9 * 27 * 9);
        for (flip_id, (flip0, flip1)) in FLIPS.into_iter().enumerate() {
            for roll in -4..=4 {
                let roll_rad = 0.125 * f64::from(roll);
                for sep_idx in 0..27 {
                    let sep = 0.35 + 0.075 * f64::from(sep_idx);
                    let rot0 = RigCamera::rodrigues_from_angles(0.0, -0.5 * sep, flip0 - roll_rad);
                    let r0_t = rodrigues_matrix(rot0).transpose();
                    for pitch in -4..=4 {
                        let rot1 = RigCamera::rodrigues_from_angles(
                            0.05 * f64::from(pitch),
                            0.5 * sep,
                            flip1 + roll_rad,
                        );
                        let r01 = rodrigues_matrix(rot1) * r0_t;
                        poses.push(GridPose {
                            flip_id,
                            rot0,
                            rot1,
                            r01,
                        });
                    }
                }
            }
        }
        poses
    })
}

fn guess_lens(
    template: &Calibration,
    focal: f64,
    distortion: [f64; 4],
    optics: [bool; 2],
) -> Result<Calibration, String> {
    let mut seed = template.clone();
    if seed.lenses.len() != 2 {
        return Err("overlap discovery requires two source sensors".into());
    }
    for (lens, free) in seed.lenses.iter_mut().zip(optics) {
        if !free {
            continue;
        }
        lens.fx = f64::from(lens.width) * focal;
        lens.fy = lens.fx;
        lens.cx = f64::from(lens.width) * 0.5;
        lens.cy = f64::from(lens.height) * 0.5;
        lens.distortion = distortion;
        lens.correction = 1.0;
    }
    let mean_fx_norm = 0.5
        * seed
            .lenses
            .iter()
            .map(|lens| lens.fx / f64::from(lens.width))
            .sum::<f64>();
    let sep = (0.45 / mean_fx_norm.max(0.25)).clamp(0.35, 1.35);
    let rig = seed
        .projection
        .camera_rig_mut()
        .filter(|r| r.cameras.len() == 2)
        .ok_or("overlap discovery requires two-camera CameraRig geometry")?;
    rig.cameras[0].rotation = [0.0, -0.5 * sep, 0.0];
    rig.cameras[1].rotation = [0.0, 0.5 * sep, 0.0];
    seed.framing = Framing::default();
    seed.validate().map_err(|e| e.to_string())?;
    Ok(seed)
}

struct Raster {
    values: Vec<f64>,
    size: [usize; 2],
}

impl Raster {
    fn new(image: &Image, side: usize, control: &Control<'_>) -> Result<Self, String> {
        let [w, h] = image.dimensions();
        let longest = w.max(h);
        let [width, height] = [w, h].map(|n| ((n * side + longest / 2) / longest).max(4));
        let input = ImageBuffer::from_fn(w as u32, h as u32, |x, y| {
            Luma([image.values()[y as usize * w + x as usize] as f32])
        });
        let small = imageops::resize(
            &input,
            width as u32,
            height as u32,
            imageops::FilterType::Triangle,
        );
        let values: Vec<_> = small.as_raw().iter().copied().map(f64::from).collect();
        let square = Image::new(width, height, values.iter().map(|x| x * x).collect())?;
        let image = Image::new(width, height, values)?;
        let mean = blur(&image, 1.7, || control.check())?;
        let moment = blur(&square, 1.7, || control.check())?;
        let values = image
            .values()
            .iter()
            .zip(mean.values())
            .zip(moment.values())
            .map(|((&v, &m), &s)| {
                ((v - m) / (s - m * m).max(0.0).sqrt().max(3.0 / 255.0)).clamp(-2.0, 2.0)
            })
            .collect();
        Ok(Self {
            values,
            size: [width, height],
        })
    }
}

/// Left-camera rays and right-camera intrinsics precomputed once per lens pair.
struct PrecomputedPair {
    left_samples: Vec<(f64, [f64; 3])>,
    total_left_pixels: usize,
    right_optics: NormalizedKb4,
}

impl PrecomputedPair {
    fn new(seed: &Calibration, left: &Raster) -> Result<Self, String> {
        if seed.lenses.len() != 2 {
            return Err("expected two lenses for overlap scoring".into());
        }
        let left_optics = NormalizedKb4::from_lens(&seed.lenses[0]);
        let right_optics = NormalizedKb4::from_lens(&seed.lenses[1]);
        let [w, h] = left.size;
        let inv_w = 1.0 / w as f64;
        let inv_h = 1.0 / h as f64;
        let mut left_samples = Vec::with_capacity(left.values.len());
        for (i, &a) in left.values.iter().enumerate() {
            let uv = [
                ((i % w) as f64 + 0.5) * inv_w,
                ((i / w) as f64 + 0.5) * inv_h,
            ];
            if let Some(ray) = left_optics.unproject_uv(uv) {
                left_samples.push((a, [ray.x, ray.y, ray.z]));
            }
        }
        Ok(Self {
            left_samples,
            total_left_pixels: w * h,
            right_optics,
        })
    }

    #[inline]
    fn score(&self, r_cam0_to_cam1: &Matrix3<f64>, right: &Raster) -> f64 {
        let [tw, th] = right.size;
        let tw_f = tw as f64;
        let th_f = th as f64;
        let m = r_cam0_to_cam1.as_slice();
        let (m00, m10, m20) = (m[0], m[1], m[2]);
        let (m01, m11, m21) = (m[3], m[4], m[5]);
        let (m02, m12, m22) = (m[6], m[7], m[8]);
        let (mut cross, mut aa, mut bb, mut count) = (0.0, 0.0, 0.0, 0usize);
        for &(a, [rx, ry, rz]) in &self.left_samples {
            let ray1 = Vector3::new(
                m00 * rx + m01 * ry + m02 * rz,
                m10 * rx + m11 * ry + m12 * rz,
                m20 * rx + m21 * ry + m22 * rz,
            );
            if let Some([x, y]) = self.right_optics.project_ray(ray1) {
                let b = sample(&right.values, tw, th, [x * tw_f - 0.5, y * th_f - 0.5]);
                cross += a * b;
                aa += a * a;
                bb += b * b;
                count += 1;
            }
        }
        if count < 20 || count * 12 < self.total_left_pixels {
            return -1.0;
        }
        cross / ((aa * bb).sqrt() + 0.017 * self.total_left_pixels as f64)
    }
}

#[inline]
fn relative_cam_rotation(seed: &Calibration) -> Result<Matrix3<f64>, String> {
    let rig = seed
        .projection
        .camera_rig()
        .filter(|r| r.cameras.len() == 2)
        .ok_or("expected two-camera CameraRig projection")?;
    Ok(rig.cameras[1].r_rig_to_cam() * rig.cameras[0].r_rig_to_cam().transpose())
}

#[cfg(test)]
fn score(seed: &Calibration, [left, right]: &[Raster; 2]) -> Result<f64, String> {
    let pre = PrecomputedPair::new(seed, left)?;
    Ok(pre.score(&relative_cam_rotation(seed)?, right))
}

fn coarse_starts(
    seed: &Calibration,
    pre: &PrecomputedPair,
    right: &Raster,
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
) -> Result<Vec<(usize, Calibration)>, String> {
    let grid = coarse_grid_poses();
    let ranked = pool.install(|| {
        grid.par_iter()
            .map(|pose| {
                control.check()?;
                let tie_bias = if pose.flip_id == 0 { 1e-4 } else { 0.0 };
                Ok::<_, String>((
                    pre.score(&pose.r01, right) + tie_bias,
                    pose.flip_id,
                    pose.rot0,
                    pose.rot1,
                ))
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    let mut buckets = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for entry in ranked {
        buckets[entry.1].push(entry);
    }
    for bucket in &mut buckets {
        bucket.sort_by(|a, b| b.0.total_cmp(&a.0));
    }

    let mut combined: Vec<_> = buckets
        .iter()
        .flat_map(|b| b.iter().take(4).copied())
        .collect();
    combined.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut chosen: Vec<_> = combined.into_iter().take(4).collect();
    for best_side in buckets.iter().filter_map(|b| b.first().copied()) {
        if best_side.0 >= 0.25 && !chosen.iter().any(|c| c.1 == best_side.1) {
            chosen.push(best_side);
        }
    }

    chosen
        .into_iter()
        .map(|(_, flip_id, rot0, rot1)| {
            let mut c = seed.clone();
            let rig = c
                .projection
                .camera_rig_mut()
                .filter(|r| r.cameras.len() == 2)
                .ok_or("expected two-camera CameraRig projection")?;
            rig.cameras[0].rotation = rot0;
            rig.cameras[1].rotation = rot1;
            Ok((flip_id, c))
        })
        .collect()
}

/// Fast 3-axis placement coordinate polish at 80 px (precomputes left rays once).
fn polish_placement(
    mut seed: Calibration,
    fine: &[Raster; 2],
    control: &Control<'_>,
) -> Result<(f64, Calibration), String> {
    let pre = PrecomputedPair::new(&seed, &fine[0])?;
    let mut best = pre.score(&relative_cam_rotation(&seed)?, &fine[1]);
    for step in [0.5, 0.25, 0.125] {
        for axis in 0..PLACEMENT {
            control.check()?;
            let start = seed.clone();
            for signed_step in [-step, step] {
                let mut delta = [0.0; N];
                delta[axis] = signed_step;
                let candidate = decode_parameters(&start, &delta)?;
                let sep = candidate
                    .projection
                    .camera_rig()
                    .and_then(|r| r.dual_yaw_separation_rad())
                    .unwrap_or(0.0);
                if !(0.10..2.90).contains(&sep) {
                    continue;
                }
                let value = pre.score(&relative_cam_rotation(&candidate)?, &fine[1]);
                if value > best {
                    best = value;
                    seed = candidate;
                }
            }
        }
    }
    Ok((best, seed))
}

/// Discover ranked coarse overlap poses across focal/distortion seeds and all 4 mounting flips.
pub(super) fn discover(
    template: &Calibration,
    images: &[Image; 2],
    optics: [bool; 2],
    pool: &rayon::ThreadPool,
    control: &Control<'_>,
    on_status: &mut dyn FnMut(String),
) -> Result<Vec<Calibration>, String> {
    let pair = |side| {
        Ok::<_, String>([
            Raster::new(&images[0], side, control)?,
            Raster::new(&images[1], side, control)?,
        ])
    };
    let coarse = pair(40)?;
    if coarse
        .iter()
        .any(|r| r.values.iter().all(|v| v.abs() < 1e-6))
    {
        return Err("insufficient textured overlap".into());
    }
    let fine = pair(80)?;
    let mut seeds = Vec::new();
    if optics != [true; 2] {
        seeds.push(template.clone());
    }
    if optics != [false; 2] {
        for focal in FOCALS {
            seeds.push(guess_lens(template, focal, [0.0; 4], optics)?);
            if focal < 0.9 {
                seeds.push(guess_lens(template, focal, [0.18, 0.08, 0.0, 0.0], optics)?);
            }
        }
    }
    let total_seeds = seeds.len();
    let single_seed = total_seeds == 1;
    let mut tagged_starts = Vec::new();
    for (seed_idx, seed) in seeds.into_iter().enumerate() {
        control.check()?;
        if single_seed {
            on_status("Discovering image overlap".into());
        } else {
            on_status(format!(
                "Discovering image overlap ({}/{total_seeds})",
                seed_idx + 1
            ));
        }
        control.check()?;
        let pre = PrecomputedPair::new(&seed, &coarse[0])?;
        for (flip_id, start) in coarse_starts(&seed, &pre, &coarse[1], pool, control)? {
            tagged_starts.push((seed_idx, flip_id, start));
        }
    }
    let seed_count = tagged_starts
        .iter()
        .map(|(idx, _, _)| *idx + 1)
        .max()
        .unwrap_or(0);
    let refined = pool.install(|| {
        tagged_starts
            .into_par_iter()
            .map(|(seed_idx, flip_id, start)| {
                polish_placement(start, &fine, control).map(|res| (seed_idx, flip_id, res))
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    let mut candidates: Vec<(f64, Calibration)> = if single_seed {
        let mut all: Vec<(f64, usize, Calibration)> = refined
            .into_iter()
            .map(|(_, flip_id, (score, cal))| (score, flip_id, cal))
            .collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut kept: Vec<(f64, usize, Calibration)> = Vec::new();
        for (score, flip_id, cal) in all {
            let distinct = kept.iter().all(|(_, kf, kc)| {
                if *kf != flip_id {
                    return true;
                }
                match (
                    relative_cam_rotation(&cal).ok(),
                    relative_cam_rotation(kc).ok(),
                ) {
                    (Some(ra), Some(rb)) => {
                        let tr = (ra.transpose() * rb).trace();
                        let angle = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
                        angle > 0.05
                    }
                    _ => true,
                }
            });
            if distinct {
                kept.push((score, flip_id, cal));
                if kept.len() >= 3 {
                    break;
                }
            }
        }
        kept.into_iter().map(|(s, _, c)| (s, c)).collect()
    } else {
        let mut best_per_slot: Vec<Option<(f64, Calibration)>> = vec![None; seed_count * 4];
        for (seed_idx, flip_id, (score, cal)) in refined {
            let slot = &mut best_per_slot[seed_idx * 4 + flip_id];
            if slot.as_ref().is_none_or(|(best, _)| score > *best) {
                *slot = Some((score, cal));
            }
        }
        best_per_slot.into_iter().flatten().collect()
    };
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    Ok(candidates.into_iter().map(|(_, seed)| seed).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::{
        calibration::{Framing, Lens},
        projection::{CameraRig, RigCamera},
    };
    use std::{
        sync::atomic::AtomicBool,
        time::{Duration, Instant},
    };

    fn synthetic_pair(
        truth: &Calibration,
        w: usize,
        h: usize,
        texture: impl Fn([f64; 2]) -> f64,
    ) -> [Image; 2] {
        let reverse = truth.source_correspondence(1, 0).unwrap();
        [true, false].map(|left| {
            Image::new(
                w,
                h,
                (0..w * h)
                    .map(|i| {
                        let uv = [
                            ((i % w) as f64 + 0.5) / w as f64,
                            ((i / w) as f64 + 0.5) / h as f64,
                        ];
                        if left {
                            texture(uv)
                        } else {
                            reverse.map(uv).map_or(0.5, &texture)
                        }
                    })
                    .collect(),
            )
            .unwrap()
        })
    }

    #[test]
    fn pixel_score_locates_the_overlap_on_an_inverted_sensor() {
        let lens = Lens::fisheye(256, 144, 150.0, 150.0, 128.0, 72.0, [0.0; 4]);
        let mut rig = Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        rig.projection.camera_rig_mut().unwrap().cameras[0].rotation[2] = PI;
        let images = synthetic_pair(&rig, 256, 144, |[u, v]| {
            0.5 + 0.20 * (31.0 * u + 43.0 * v).sin() + 0.15 * (62.0 * u - 21.0 * v).cos()
        });
        let control = Control {
            interrupted: &AtomicBool::new(false),
            deadline: Instant::now() + Duration::from_secs(10),
        };
        let pair = [0, 1].map(|i| Raster::new(&images[i], 80, &control).unwrap());
        let inverted = score(&rig, &pair).unwrap();
        rig.projection.camera_rig_mut().unwrap().cameras[0].rotation[2] = 0.0;
        assert!(inverted > 0.5 && inverted > score(&rig, &pair).unwrap() + 0.3);
    }

    #[test]
    fn overlap_discover_recovers_dual_inverted_and_right_inverted_rigs() {
        let (w, h) = (256usize, 144usize);
        let sep = 62.0_f64.to_radians();
        let lens = Lens::fisheye(w as u32, h as u32, 150.0, 150.0, 128.0, 72.0, [0.0; 4]);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let control = Control {
            interrupted: &AtomicBool::new(false),
            deadline: Instant::now() + Duration::from_secs(120),
        };

        for (r0, r1, inv0, inv1, cx) in [
            (
                RigCamera::rodrigues_from_angles(0.0, -0.5 * sep, PI),
                RigCamera::rodrigues_from_angles(0.02, 0.5 * sep, PI),
                true,
                true,
                0.18,
            ),
            (
                RigCamera::rodrigues_from_angles(0.0, -0.5 * sep, -0.20),
                RigCamera::rodrigues_from_angles(0.0, 0.5 * sep, PI + 0.20),
                false,
                true,
                0.80,
            ),
        ] {
            let mut truth = Calibration::new(
                vec![lens.clone(), lens.clone()],
                CameraRig::dual_yaw(sep, 0.05),
                Framing::default(),
            );
            let rig_mut = truth.projection.camera_rig_mut().unwrap();
            rig_mut.cameras[0].rotation = r0;
            rig_mut.cameras[1].rotation = r1;
            let images = synthetic_pair(&truth, w, h, |[u, v]| {
                let b1 = (-((u - cx).powi(2) + (v - 0.30).powi(2)) / 0.012).exp();
                let b2 = (-((u - (cx + 0.06)).powi(2) + (v - 0.72).powi(2)) / 0.008).exp();
                let b3 = (-((u - (cx - 0.06)).powi(2) + (v - 0.56).powi(2)) / 0.015).exp();
                (0.45
                    + 0.16 * (9.0 * u + 13.0 * v).sin()
                    + 0.12 * (19.0 * u - 7.0 * v).cos()
                    + 0.28 * b1
                    - 0.25 * b2
                    + 0.20 * b3)
                    .clamp(0.05, 0.95)
            });
            let template = Calibration::new(
                vec![lens.clone(), lens.clone()],
                CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
                Framing::default(),
            );
            let starts = discover(
                &template,
                &images,
                [false, false],
                &pool,
                &control,
                &mut |_| {},
            )
            .unwrap();
            let rig = starts[0].projection.camera_rig().unwrap();
            assert_eq!(rig.cameras[0].is_inverted(), inv0);
            assert_eq!(rig.cameras[1].is_inverted(), inv1);
        }
    }

    #[test]
    fn overlap_discover_recovers_wide_positive_k1_rig() {
        let (w, h) = (256usize, 192usize);
        let true_sep = 84.0_f64.to_radians();
        let true_lens = Lens::fisheye(
            w as u32,
            h as u32,
            w as f64 * 0.39,
            w as f64 * 0.39,
            w as f64 * 0.5,
            h as f64 * 0.5,
            [0.20, 0.08, 0.0, 0.0],
        );
        let truth = Calibration::new(
            vec![true_lens.clone(), true_lens],
            CameraRig {
                cameras: vec![
                    RigCamera {
                        rotation: RigCamera::rodrigues_from_angles(0.0, -0.5 * true_sep, -0.20),
                        ..RigCamera::default()
                    },
                    RigCamera {
                        rotation: RigCamera::rodrigues_from_angles(0.0, 0.5 * true_sep, 0.20),
                        ..RigCamera::default()
                    },
                ],
                blend_width_rad: 0.05,
            },
            Framing::default(),
        );
        let images = synthetic_pair(&truth, w, h, |[u, v]| {
            (0.5 + 0.18 * (23.0 * u + 19.0 * v).sin()
                + 0.14 * (41.0 * u - 31.0 * v).cos()
                + 0.10 * (13.0 * u * v + 53.0 * v).sin())
            .clamp(0.0, 1.0)
        });
        let template_lens = Lens::fisheye(
            w as u32,
            h as u32,
            w as f64 * 0.65,
            w as f64 * 0.65,
            w as f64 * 0.5,
            h as f64 * 0.5,
            [0.0; 4],
        );
        let template = Calibration::new(
            vec![template_lens.clone(), template_lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let interrupted = AtomicBool::new(false);
        let control = Control {
            interrupted: &interrupted,
            deadline: Instant::now() + Duration::from_secs(120),
        };
        let candidates =
            discover(&template, &images, [true; 2], &pool, &control, &mut |_| {}).unwrap();
        let top = &candidates[0];
        let found_sep = top
            .projection
            .camera_rig()
            .unwrap()
            .dual_yaw_separation_rad()
            .unwrap();
        assert!(top.lenses[0].distortion[0] > 0.05);
        assert!((found_sep - true_sep).abs() < 15.0_f64.to_radians());
    }
}
