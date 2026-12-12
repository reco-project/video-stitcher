//! Spatially fixed textured source patches for direct calibration and verification.

use super::kernel::{normalize, sample};
use super::matching::Image;
use reco_core::calibration::Calibration;

/// Discover the normalized `[lo, hi]` bounding box of `cal`'s source-0 -> source-1 overlap.
fn overlap_bounds(
    cal: &Calibration,
    check: &impl Fn() -> Result<(), String>,
) -> Result<Option<[[f64; 2]; 2]>, String> {
    check()?;
    cal.validate().map_err(|e| e.to_string())?;
    let map = cal.source_correspondence(0, 1).map_err(|e| e.to_string())?;
    let mut lo = [1.0_f64; 2];
    let mut hi = [0.0_f64; 2];
    for row in 0..24 {
        check()?;
        for col in 0..32 {
            let uv = [(f64::from(col) + 0.5) / 32.0, (f64::from(row) + 0.5) / 24.0];
            if map.map(uv).is_some() {
                for i in 0..2 {
                    lo[i] = lo[i].min(uv[i]);
                    hi[i] = hi[i].max(uv[i]);
                }
            }
        }
    }
    if hi[0] <= lo[0] || hi[1] <= lo[1] {
        return Ok(None);
    }
    Ok(Some([lo, hi]))
}

/// Select textured 7×7 (`step = 4 px`) patches across `cal`'s source-0 -> source-1 overlap
/// whose complete footprints map inside target sensor margin `margin`.
///
/// When `balance` is true (fitting), samples a dense `[24, 48]` grid and balances across
/// upper/middle/lower vertical bands so dense grandstands cannot overwhelm sparse pitch bands.
/// When `balance` is false (independent confirmation), samples an un-capped `0.028`-step grid.
pub(crate) fn select_patches(
    cal: &Calibration,
    source: &Image,
    margin: f64,
    balance: bool,
    check: impl Fn() -> Result<(), String>,
) -> Result<Vec<Vec<[f64; 2]>>, String> {
    check()?;
    cal.validate().map_err(|e| e.to_string())?;
    if cal.lenses.len() != 2
        || cal
            .projection
            .camera_rig()
            .is_none_or(|r| r.cameras.len() != 2)
    {
        return Err("source support requires a two-source CameraRig".into());
    }
    let Some([lo, hi]) = overlap_bounds(cal, &check)? else {
        return Ok(Vec::new());
    };
    let count = if balance {
        [24, 48]
    } else {
        const STEP: f64 = 0.028;
        std::array::from_fn(|i| (((hi[i] - lo[i]) / STEP).ceil() as usize + 1).clamp(2, 36))
    };
    let step: [f64; 2] = std::array::from_fn(|i| (hi[i] - lo[i]) / (count[i] - 1) as f64);
    let mapping = cal.source_correspondence(0, 1).map_err(|e| e.to_string())?;
    let [width, height] = source.dimensions();
    let mut selected = Vec::new();
    for row in 0..count[1] {
        for column in 0..count[0] {
            check()?;
            let centre = [
                (lo[0] + column as f64 * step[0]) * width as f64 - 0.5,
                (lo[1] + row as f64 * step[1]) * height as f64 - 0.5,
            ];
            let pixels: Vec<_> = (-12..=12)
                .step_by(4)
                .flat_map(|y| {
                    (-12..=12)
                        .step_by(4)
                        .map(move |x| [centre[0] + x as f64, centre[1] + y as f64])
                })
                .collect();
            if !pixels.iter().all(|p| {
                p[0] >= 0.0
                    && p[1] >= 0.0
                    && p[0] < (width - 1) as f64
                    && p[1] < (height - 1) as f64
                    && mapping
                        .map([(p[0] + 0.5) / width as f64, (p[1] + 0.5) / height as f64])
                        .is_some_and(|q| q.iter().all(|&v| v > margin && v < 1.0 - margin))
            }) {
                continue;
            }
            let mut values: Vec<_> = pixels
                .iter()
                .map(|&p| sample(source.values(), width, height, p))
                .collect();
            if has_patch_texture(&mut values) {
                selected.push(pixels);
            }
        }
    }
    check()?;
    if balance {
        Ok(balance_vertical_bands(selected, height, |p| {
            p[p.len() / 2][1]
        }))
    } else {
        Ok(selected)
    }
}

/// Balance items across the three vertical bands (`v < 0.40`, `0.40..0.65`, `>= 0.65`)
/// so a dense grandstand or foreground band cannot overwhelm sparse pitch bands.
pub(crate) fn balance_vertical_bands<T>(
    items: Vec<T>,
    height: usize,
    center_y: impl Fn(&T) -> f64,
) -> Vec<T> {
    if height == 0 || items.len() < 32 {
        return items;
    }
    let mut bands: [Vec<T>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let inv_h = 1.0 / height as f64;
    for item in items {
        let v = (center_y(&item) + 0.5) * inv_h;
        let idx = if v < 0.40 {
            0
        } else if v < 0.65 {
            1
        } else {
            2
        };
        bands[idx].push(item);
    }
    let active_min = bands.iter().map(Vec::len).filter(|&n| n >= 8).min();
    let active_count = bands.iter().filter(|b| b.len() >= 8).count();
    let cap = if active_count >= 2 {
        (active_min.unwrap_or(24) * 2).clamp(24, 56)
    } else {
        usize::MAX
    };
    let mut out = Vec::new();
    for mut band in bands {
        let len = band.len();
        if len <= cap {
            out.append(&mut band);
        } else {
            let mut keep = vec![false; len];
            for k in 0..cap {
                keep[(k * len + len / 2) / cap] = true;
            }
            for (item, take) in band.into_iter().zip(keep) {
                if take {
                    out.push(item);
                }
            }
        }
    }
    out
}

/// Reject flat patches and smooth linear/vignette gradients (such as clear sky)
/// whose standard deviation exceeds the floor only from a low-frequency ramp.
fn has_patch_texture(values: &mut [f64]) -> bool {
    let lap_rms = if values.len() == 49 {
        let mut sum_sq = 0.0;
        for r in 1..6 {
            for c in 1..6 {
                let i = r * 7 + c;
                let lap = 0.25 * (values[i - 7] + values[i + 7] + values[i - 1] + values[i + 1])
                    - values[i];
                sum_sq += lap * lap;
            }
        }
        (sum_sq / 25.0).sqrt()
    } else {
        f64::INFINITY
    };
    let std = normalize(values);
    std > 0.012 && lap_rms >= 0.0012 && lap_rms >= 0.10 * std
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::{Framing, Lens};
    use reco_core::projection::CameraRig;
    use std::cell::Cell;

    fn seed() -> Calibration {
        let lens = Lens::fisheye(640, 480, 384.0, 384.0, 320.0, 240.0, [0.0; 4]);
        Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        )
    }

    fn textured(width: usize, height: usize) -> Image {
        Image::new(
            width,
            height,
            (0..width * height)
                .map(|i| 0.5 + (i as f64 * 0.73).sin() * 0.25)
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn selection_is_reproducible_and_respects_sensor_margin() {
        let seed = seed();
        let image = textured(640, 480);
        let a = select_patches(&seed, &image, 0.005, true, || Ok(())).unwrap();
        let b = select_patches(&seed, &image, 0.005, true, || Ok(())).unwrap();
        assert!(a.len() >= 15);
        assert_eq!(a, b);
        let map = seed.source_correspondence(0, 1).unwrap();
        for patch in &a {
            assert_eq!(patch.len(), 49);
            for p in patch {
                assert!(p[0] >= 0.0 && p[0] < 639.0 && p[1] >= 0.0 && p[1] < 479.0);
                assert!(
                    map.map([(p[0] + 0.5) / 640.0, (p[1] + 0.5) / 480.0])
                        .unwrap()
                        .iter()
                        .all(|&v| v > 0.005 && v < 0.995)
                );
            }
        }
    }

    #[test]
    fn selection_rejects_blank_small_and_smooth_sky_gradients() {
        assert!(
            select_patches(
                &seed(),
                &Image::new(640, 480, vec![0.5; 640 * 480]).unwrap(),
                0.005,
                false,
                || Ok(())
            )
            .unwrap()
            .is_empty()
        );
        assert!(
            select_patches(&seed(), &textured(16, 16), 0.005, false, || Ok(()))
                .unwrap()
                .is_empty()
        );
        let (w, h) = (640usize, 480usize);
        let ramp: Vec<f64> = (0..w * h)
            .map(|i| {
                let x = (i % w) as f64 / w as f64;
                let y = (i / w) as f64 / h as f64;
                0.2 + 0.55 * y + 0.15 * x
            })
            .collect();
        let sky = Image::new(w, h, ramp).unwrap();
        assert!(
            select_patches(&seed(), &sky, 0.005, false, || Ok(()))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn cancellation_does_not_publish_partial_support() {
        let image = textured(640, 480);
        let calls = Cell::new(0);
        let result = select_patches(&seed(), &image, 0.005, false, || {
            calls.set(calls.get() + 1);
            if calls.get() == 12 {
                Err("cancelled".into())
            } else {
                Ok(())
            }
        });
        assert!(matches!(result, Err(e) if e == "cancelled"));
        assert_eq!(calls.get(), 12);
    }

    #[test]
    fn vertical_band_balancing_caps_dominant_band() {
        let mut items = Vec::new();
        for i in 0..120 {
            items.push(10.0 + (i as f64) * 1.0);
        }
        for i in 0..16 {
            items.push(210.0 + (i as f64) * 4.0);
        }
        for i in 0..40 {
            items.push(340.0 + (i as f64) * 3.0);
        }
        let balanced = balance_vertical_bands(items, 480, |&y| y);
        let top = balanced
            .iter()
            .filter(|&&y| (y + 0.5) / 480.0 < 0.40)
            .count();
        let mid = balanced
            .iter()
            .filter(|&&y| (0.40..0.65).contains(&((y + 0.5) / 480.0)))
            .count();
        let bot = balanced
            .iter()
            .filter(|&&y| (y + 0.5) / 480.0 >= 0.65)
            .count();
        assert_eq!(mid, 16);
        assert_eq!(top, 32);
        assert_eq!(bot, 32);
    }
}
