//! Live scene lighting auto-classification and smooth temporal color adaptation.
//!
//! Precomputes deterministic sky and field/turf camera-local UV samples for both
//! multi-camera [`crate::projection::CameraRig`] and mono projections, extracts
//! HDR-aware SDR-white-normalized linear scene statistics, blends continuously
//! across bright daylight, overcast/dusk, and floodlit night anchor grades via
//! `smoothstep`, and smooths updates with a slow feature EMA, deadband
//! hysteresis, and per-update slew-rate clamps to prevent exposure pumping.

use crate::calibration::{Calibration, Projection};
use crate::projection::PreparedInput;
use crate::render::color::ColorGrade;

/// Maximum sky-zone samples retained across the rig.
pub(crate) const MAX_SKY_SAMPLES: usize = 128;

/// Maximum field/turf-zone samples retained across the rig.
pub(crate) const MAX_FIELD_SAMPLES: usize = 256;

/// Maximum total scene samples (`<= 384` slots -> `<= 6 KB` GPU readback buffer).
#[cfg(test)]
pub(crate) const MAX_TOTAL_SAMPLES: usize = MAX_SKY_SAMPLES + MAX_FIELD_SAMPLES;

/// Default frame cadence between periodic GPU/CPU scene lighting gathers.
pub(crate) const DEFAULT_UPDATE_INTERVAL: u32 = 15;

/// Default feature EMA smoothing factor applied per 15-frame tick (~6-8 s time constant at 30 fps).
pub(crate) const DEFAULT_EMA_ALPHA: f32 = 0.08;

/// Interior sensor UV bounds avoiding lens border vignetting and edge bleed.
const UV_MARGIN_MIN: f64 = 0.04;
const UV_MARGIN_MAX: f64 = 0.96;

/// Sky zone covers the upper 18% of vertical world view.
const SKY_V_MAX: f64 = 0.18;

/// Field/turf zone covers mid-lower 45%..85% vertical and central 20%..80% horizontal view.
const FIELD_V_MIN: f64 = 0.45;
const FIELD_V_MAX: f64 = 0.85;
const FIELD_H_MIN: f64 = 0.20;
const FIELD_H_MAX: f64 = 0.80;

/// Minimum linear luminance accepted as non-black scene content.
const NEAR_BLACK_LUMA: f32 = 0.002;

/// Upper nonlinear channel bound above which a pixel is treated as sensor-clipped.
const CLIPPED_NL_THRESHOLD: f32 = 0.99;

/// Minimum linear green component before computing `B / G` turf color balance.
const MIN_GREEN_FOR_RATIO: f32 = 0.005;

/// Bright daylight anchor grade: clean punch + highlight headroom.
pub(crate) const ANCHOR_DAYLIGHT: ColorGrade = ColorGrade {
    exposure_ev: -0.04,
    contrast: 0.12,
    highlights: -0.32,
    shadows: 0.08,
    saturation: 0.06,
    vibrance: 0.15,
    temperature: 0.02,
    tint: 0.0,
};

/// Overcast / dusk anchor grade: gentle exposure lift, crisp contrast, subtle warmth.
pub(crate) const ANCHOR_OVERCAST_DUSK: ColorGrade = ColorGrade {
    exposure_ev: 0.14,
    contrast: 0.16,
    highlights: -0.18,
    shadows: 0.12,
    saturation: 0.07,
    vibrance: 0.16,
    temperature: 0.10,
    tint: 0.0,
};

/// Night / floodlit anchor grade: highlight compression for floodlight glare,
/// controlled shadow lift without amplifying dark noise, restrained saturation.
pub(crate) const ANCHOR_NIGHT_FLOODLIT: ColorGrade = ColorGrade {
    exposure_ev: -0.08,
    contrast: 0.14,
    highlights: -0.52,
    shadows: 0.04,
    saturation: 0.02,
    vibrance: 0.08,
    temperature: -0.02,
    tint: 0.0,
};

/// Per-field deadband hysteresis and maximum slew per 15-frame tick.
const DEADBAND_EXPOSURE: f32 = 0.004;
const DEADBAND_CONTRAST: f32 = 0.003;
const DEADBAND_HIGHLIGHTS: f32 = 0.005;
const DEADBAND_SHADOWS: f32 = 0.003;
const DEADBAND_SATURATION: f32 = 0.003;
const DEADBAND_VIBRANCE: f32 = 0.003;
const DEADBAND_TEMPERATURE: f32 = 0.003;
const DEADBAND_TINT: f32 = 0.003;

const SLEW_EXPOSURE: f32 = 0.015;
const SLEW_CONTRAST: f32 = 0.010;
const SLEW_HIGHLIGHTS: f32 = 0.025;
const SLEW_SHADOWS: f32 = 0.010;
const SLEW_SATURATION: f32 = 0.010;
const SLEW_VIBRANCE: f32 = 0.012;
const SLEW_TEMPERATURE: f32 = 0.010;
const SLEW_TINT: f32 = 0.010;

/// Scene zone assigned to a precomputed sample slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SceneZone {
    Sky,
    Field,
}

/// Precomputed camera-local sky and field sample coordinates shared by GPU and CPU gather.
#[derive(Clone, Debug)]
pub(crate) struct SceneSampleTable {
    cam_count: usize,
    /// Per-camera contiguous `(base_slot, count)` slice into `sample_uvs` / `sample_zones`.
    camera_ranges: Vec<(usize, usize)>,
    /// Flat camera-local `[u, v]` coordinates ordered contiguously per camera.
    sample_uvs: Vec<[f32; 2]>,
    /// Zone tag (`Sky` or `Field`) for each slot in `sample_uvs`.
    sample_zones: Vec<SceneZone>,
    sky_count: usize,
    field_count: usize,
}

#[derive(Clone, Copy)]
struct RayCandidate {
    cam: usize,
    uv: [f32; 2],
    yaw: f64,
    pitch: f64,
}

impl SceneSampleTable {
    /// Empty sample table (no valid samples).
    pub(crate) fn empty(cam_count: usize) -> Self {
        Self {
            cam_count,
            camera_ranges: vec![(0, 0); cam_count],
            sample_uvs: Vec::new(),
            sample_zones: Vec::new(),
            sky_count: 0,
            field_count: 0,
        }
    }

    /// Deterministically precompute sky and field sample coordinates for any calibration
    /// (multi-camera `CameraRig` or mono `Cylinder`/`Equirectangular`/`Panini`/`Perspective`).
    pub(crate) fn from_calibration(calibration: &Calibration) -> Self {
        let cam_count = calibration.projection.camera_count();
        if cam_count == 0 {
            return Self::empty(0);
        }
        if let Projection::CameraRig(rig) = &calibration.projection
            && calibration.lenses.len() != rig.cameras.len()
        {
            return Self::empty(cam_count);
        }

        let input = PreparedInput::new(calibration);
        let (scan_u, scan_v) = if cam_count == 1 { (36, 36) } else { (28, 28) };

        let mut candidates = Vec::with_capacity(cam_count * scan_u * scan_v);
        for cam in 0..cam_count {
            for iv in 0..scan_v {
                let v = UV_MARGIN_MIN
                    + ((iv as f64 + 0.5) / scan_v as f64) * (UV_MARGIN_MAX - UV_MARGIN_MIN);
                for iu in 0..scan_u {
                    let u = UV_MARGIN_MIN
                        + ((iu as f64 + 0.5) / scan_u as f64) * (UV_MARGIN_MAX - UV_MARGIN_MIN);
                    let Some(ray) = input.uv_to_ray(cam, [u, v]) else {
                        continue;
                    };
                    if cam_count > 1 && input.dominant_camera(ray) != Some(cam) {
                        continue;
                    }
                    let pitch = ray.y.clamp(-1.0, 1.0).asin();
                    let yaw = ray.x.atan2(-ray.z);
                    if pitch.is_finite() && yaw.is_finite() {
                        candidates.push(RayCandidate {
                            cam,
                            uv: [u as f32, v as f32],
                            yaw,
                            pitch,
                        });
                    }
                }
            }
        }

        if candidates.is_empty() {
            return Self::empty(cam_count);
        }

        let mut pitch_min = f64::INFINITY;
        let mut pitch_max = f64::NEG_INFINITY;
        let mut sorted_yaws = Vec::with_capacity(candidates.len());
        for c in &candidates {
            pitch_min = pitch_min.min(c.pitch);
            pitch_max = pitch_max.max(c.pitch);
            sorted_yaws.push(c.yaw);
        }
        sorted_yaws.sort_by(f64::total_cmp);

        // Unwrap longitudes across the largest uncovered circular gap so horizontal
        // normalization stays continuous even when a rig spans the +/-pi seam.
        let tau = std::f64::consts::TAU;
        let mut max_gap = (sorted_yaws[0] + tau) - sorted_yaws[sorted_yaws.len() - 1];
        let mut yaw_origin = sorted_yaws[0];
        for i in 0..sorted_yaws.len().saturating_sub(1) {
            let gap = sorted_yaws[i + 1] - sorted_yaws[i];
            if gap > max_gap {
                max_gap = gap;
                yaw_origin = sorted_yaws[i + 1];
            }
        }
        let pitch_span = (pitch_max - pitch_min).max(1e-6);
        let yaw_span = (tau - max_gap).max(1e-6);

        let v_norm = |c: &RayCandidate| (pitch_max - c.pitch) / pitch_span;
        let h_norm =
            |c: &RayCandidate| ((c.yaw - yaw_origin).rem_euclid(tau) / yaw_span).clamp(0.0, 1.0);

        let mut sky_pool: Vec<RayCandidate> = candidates
            .iter()
            .copied()
            .filter(|c| v_norm(c) <= SKY_V_MAX)
            .collect();
        if sky_pool.len() < 16 {
            let mut by_pitch = candidates.clone();
            by_pitch.sort_by(|a, b| {
                b.pitch
                    .total_cmp(&a.pitch)
                    .then_with(|| a.cam.cmp(&b.cam))
                    .then_with(|| a.uv[0].total_cmp(&b.uv[0]))
                    .then_with(|| a.uv[1].total_cmp(&b.uv[1]))
            });
            let take = ((candidates.len() * 18) / 100).clamp(16, MAX_SKY_SAMPLES);
            sky_pool = by_pitch.into_iter().take(take).collect();
        }

        let mut field_pool: Vec<RayCandidate> = candidates
            .iter()
            .copied()
            .filter(|c| {
                let vn = v_norm(c);
                let hn = h_norm(c);
                (FIELD_V_MIN..=FIELD_V_MAX).contains(&vn)
                    && (FIELD_H_MIN..=FIELD_H_MAX).contains(&hn)
            })
            .collect();
        if field_pool.len() < 16 {
            field_pool = candidates
                .iter()
                .copied()
                .filter(|c| (0.40..=0.90).contains(&v_norm(c)))
                .collect();
        }
        if field_pool.len() < 16 {
            let mut by_pitch = candidates;
            by_pitch.sort_by(|a, b| {
                a.pitch
                    .total_cmp(&b.pitch)
                    .then_with(|| a.cam.cmp(&b.cam))
                    .then_with(|| a.uv[0].total_cmp(&b.uv[0]))
                    .then_with(|| a.uv[1].total_cmp(&b.uv[1]))
            });
            let take = ((by_pitch.len() * 40) / 100).clamp(16, MAX_FIELD_SAMPLES);
            field_pool = by_pitch.into_iter().take(take).collect();
        }

        let sky_selected = stride_select(&sky_pool, MAX_SKY_SAMPLES);
        let field_selected = stride_select(&field_pool, MAX_FIELD_SAMPLES);

        let mut per_cam: Vec<Vec<([f32; 2], SceneZone)>> = vec![Vec::new(); cam_count];
        for c in &sky_selected {
            per_cam[c.cam].push((c.uv, SceneZone::Sky));
        }
        for c in &field_selected {
            per_cam[c.cam].push((c.uv, SceneZone::Field));
        }

        let mut camera_ranges = Vec::with_capacity(cam_count);
        let mut sample_uvs = Vec::with_capacity(sky_selected.len() + field_selected.len());
        let mut sample_zones = Vec::with_capacity(sky_selected.len() + field_selected.len());
        for cam_pts in per_cam {
            let base = sample_uvs.len();
            let count = cam_pts.len();
            for (uv, zone) in cam_pts {
                sample_uvs.push(uv);
                sample_zones.push(zone);
            }
            camera_ranges.push((base, count));
        }

        Self {
            cam_count,
            camera_ranges,
            sample_uvs,
            sample_zones,
            sky_count: sky_selected.len(),
            field_count: field_selected.len(),
        }
    }

    /// Number of logical cameras represented in this table.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn cam_count(&self) -> usize {
        self.cam_count
    }

    /// Per-camera contiguous `(base_slot, count)` ranges.
    #[inline]
    pub(crate) fn camera_ranges(&self) -> &[(usize, usize)] {
        &self.camera_ranges
    }

    /// Flat camera-local UV array (`len() == total_slots()`).
    #[inline]
    pub(crate) fn sample_uvs(&self) -> &[[f32; 2]] {
        &self.sample_uvs
    }

    /// Zone tag per slot (`len() == total_slots()`).
    #[inline]
    pub(crate) fn sample_zones(&self) -> &[SceneZone] {
        &self.sample_zones
    }

    /// Total number of sample slots (`<= 384`).
    #[inline]
    pub(crate) fn total_slots(&self) -> usize {
        self.sample_uvs.len()
    }

    /// Number of sky-zone sample slots.
    #[inline]
    #[cfg(test)]
    pub(crate) fn sky_count(&self) -> usize {
        self.sky_count
    }

    /// Number of field-zone sample slots.
    #[inline]
    pub(crate) fn field_count(&self) -> usize {
        self.field_count
    }

    /// True when either zone is empty.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.sky_count == 0 || self.field_count == 0 || self.sample_uvs.is_empty()
    }
}

fn stride_select<T: Copy>(src: &[T], max_len: usize) -> Vec<T> {
    if src.len() <= max_len {
        return src.to_vec();
    }
    let len = src.len();
    (0..max_len)
        .map(|k| src[(k * len + len / 2) / max_len])
        .collect()
}

/// Robust HDR-aware linear scene lighting statistics extracted from sky and field zones.
///
/// All luminance values are in SDR-white-normalized BT.709 linear light (`1.0` = SDR white).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SceneLightingStats {
    /// Median linear luminance in the sky zone.
    pub sky_luma: f32,
    /// Median linear luminance in the field/turf zone.
    pub field_luma: f32,
    /// 90th-percentile linear luminance in the field/turf zone.
    pub field_luma_p90: f32,
    /// Median `B / G` ratio over green-ish/neutral field samples.
    pub field_b_over_g: f32,
    /// Field dynamic contrast ratio `field_luma_p90 / max(field_luma, 0.01)`.
    pub dynamic_ratio: f32,
}

impl SceneLightingStats {
    /// Extract robust scene lighting features from gathered `[r_lin, g_lin, b_lin, max_nl]` samples.
    ///
    /// Returns `None` on degenerate frames (all-black, all-white, NaN/Inf, or insufficient
    /// valid field samples) so the controller holds its previous grade without pumping.
    pub(crate) fn from_samples(table: &SceneSampleTable, samples: &[[f32; 4]]) -> Option<Self> {
        if table.is_empty() || samples.len() < table.total_slots() {
            return None;
        }

        let mut sky_valid = Vec::with_capacity(table.sky_count);
        let mut sky_non_clipped = Vec::with_capacity(table.sky_count);
        let mut sky_non_dark = Vec::with_capacity(table.sky_count);
        let mut sky_finite = 0usize;
        let mut sky_dark = 0usize;
        let mut sky_clipped = 0usize;

        let mut field_lumas = Vec::with_capacity(table.field_count);
        let mut field_bg_green = Vec::with_capacity(table.field_count);
        let mut field_bg_all = Vec::with_capacity(table.field_count);

        for (&zone, &[r, g, b, max_nl]) in table.sample_zones().iter().zip(samples) {
            if !(r.is_finite()
                && g.is_finite()
                && b.is_finite()
                && max_nl.is_finite()
                && r >= 0.0
                && g >= 0.0
                && b >= 0.0
                && max_nl >= 0.0)
            {
                continue;
            }
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let is_dark = luma < NEAR_BLACK_LUMA;
            let is_clipped = max_nl >= CLIPPED_NL_THRESHOLD;

            match zone {
                SceneZone::Sky => {
                    sky_finite += 1;
                    if is_dark {
                        sky_dark += 1;
                    } else {
                        sky_non_dark.push(luma);
                    }
                    if is_clipped {
                        sky_clipped += 1;
                    } else {
                        sky_non_clipped.push(luma);
                    }
                    if !is_dark && !is_clipped {
                        sky_valid.push(luma);
                    }
                }
                SceneZone::Field => {
                    if is_dark || is_clipped {
                        continue;
                    }
                    field_lumas.push(luma);
                    if g >= MIN_GREEN_FOR_RATIO {
                        let ratio = (b / g).clamp(0.0, 4.0);
                        field_bg_all.push(ratio);
                        // Prefer green-ish/neutral turf samples over red/orange banners or jerseys.
                        if g >= r * 0.70 && b <= g * 1.50 {
                            field_bg_green.push(ratio);
                        }
                    }
                }
            }
        }

        // Require sufficient valid unclipped, non-black field samples to reject fades/flashes.
        let min_field = (table.field_count() / 2).clamp(1, 16);
        if field_lumas.len() < min_field || sky_finite == 0 {
            return None;
        }

        // When the field is validly lit, majority pitch-black sky indicates night and
        // majority clipped sky indicates bright daylight rather than missing data.
        let sky_luma = if sky_dark * 2 > sky_finite {
            if sky_non_clipped.is_empty() {
                0.0
            } else {
                median_in_place(&mut sky_non_clipped)
            }
        } else if sky_clipped * 2 > sky_finite {
            if sky_non_dark.is_empty() {
                1.0
            } else {
                median_in_place(&mut sky_non_dark)
            }
        } else if !sky_valid.is_empty() {
            median_in_place(&mut sky_valid)
        } else {
            return None;
        };

        field_lumas.sort_by(f32::total_cmp);
        let field_luma = quantile_sorted(&field_lumas, 0.50);
        let field_luma_p90 = quantile_sorted(&field_lumas, 0.90);
        let dynamic_ratio = field_luma_p90 / field_luma.max(0.01);
        let field_b_over_g = if !field_bg_green.is_empty() {
            median_in_place(&mut field_bg_green)
        } else if !field_bg_all.is_empty() {
            median_in_place(&mut field_bg_all)
        } else {
            0.85
        };

        let stats = Self {
            sky_luma,
            field_luma,
            field_luma_p90,
            field_b_over_g,
            dynamic_ratio,
        };
        stats.is_valid().then_some(stats)
    }

    #[inline]
    fn is_valid(self) -> bool {
        self.sky_luma.is_finite()
            && self.field_luma.is_finite()
            && self.field_luma_p90.is_finite()
            && self.field_b_over_g.is_finite()
            && self.dynamic_ratio.is_finite()
            && self.sky_luma >= 0.0
            && self.field_luma >= 0.0
            && self.field_luma_p90 >= 0.0
            && self.field_b_over_g >= 0.0
            && self.dynamic_ratio >= 0.0
    }

    /// Clamp feature magnitudes before EMA so HDR specular spikes cannot break temporal inertia.
    #[inline]
    fn clamped_for_ema(self) -> Self {
        Self {
            sky_luma: self.sky_luma.clamp(0.0, 1.5),
            field_luma: self.field_luma.clamp(0.0, 1.5),
            field_luma_p90: self.field_luma_p90.clamp(0.0, 3.0),
            field_b_over_g: self.field_b_over_g.clamp(0.0, 2.0),
            dynamic_ratio: self.dynamic_ratio.clamp(0.5, 4.0),
        }
    }
}

/// Continuous lighting regime weights summing to `1.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SceneRegimeWeights {
    pub daylight: f32,
    pub overcast_dusk: f32,
    pub night_floodlit: f32,
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Classify [`SceneLightingStats`] into continuous `smoothstep`-blended regime weights.
pub(crate) fn classify_weights(stats: SceneLightingStats) -> SceneRegimeWeights {
    let dark_sky = 1.0 - smoothstep(0.025, 0.085, stats.sky_luma);
    let sky_to_field = stats.sky_luma / stats.field_luma.max(0.02);
    let floodlit_ratio = 1.0 - smoothstep(0.55, 1.35, sky_to_field);
    let night_floodlit = (dark_sky * (0.45 + 0.55 * floodlit_ratio)).clamp(0.0, 1.0);

    let contrast_cue = smoothstep(1.15, 1.85, stats.dynamic_ratio);
    let cool_cue = smoothstep(0.72, 1.05, stats.field_b_over_g);
    let day_score = (stats.sky_luma + 0.08 * (contrast_cue - 0.5) - 0.08 * cool_cue).max(0.0);
    let day_frac = smoothstep(0.22, 0.48, day_score);

    let non_night = 1.0 - night_floodlit;
    let daylight = non_night * day_frac;
    let overcast_dusk = non_night * (1.0 - day_frac);

    SceneRegimeWeights {
        daylight,
        overcast_dusk,
        night_floodlit,
    }
}

/// Blend the three lighting anchor grades continuously using [`classify_weights`].
pub(crate) fn classify_grade(stats: SceneLightingStats) -> ColorGrade {
    let w = classify_weights(stats);
    let blend =
        |d: f32, o: f32, n: f32| w.daylight * d + w.overcast_dusk * o + w.night_floodlit * n;
    clamp_grade(ColorGrade {
        exposure_ev: blend(
            ANCHOR_DAYLIGHT.exposure_ev,
            ANCHOR_OVERCAST_DUSK.exposure_ev,
            ANCHOR_NIGHT_FLOODLIT.exposure_ev,
        ),
        contrast: blend(
            ANCHOR_DAYLIGHT.contrast,
            ANCHOR_OVERCAST_DUSK.contrast,
            ANCHOR_NIGHT_FLOODLIT.contrast,
        ),
        highlights: blend(
            ANCHOR_DAYLIGHT.highlights,
            ANCHOR_OVERCAST_DUSK.highlights,
            ANCHOR_NIGHT_FLOODLIT.highlights,
        ),
        shadows: blend(
            ANCHOR_DAYLIGHT.shadows,
            ANCHOR_OVERCAST_DUSK.shadows,
            ANCHOR_NIGHT_FLOODLIT.shadows,
        ),
        saturation: blend(
            ANCHOR_DAYLIGHT.saturation,
            ANCHOR_OVERCAST_DUSK.saturation,
            ANCHOR_NIGHT_FLOODLIT.saturation,
        ),
        vibrance: blend(
            ANCHOR_DAYLIGHT.vibrance,
            ANCHOR_OVERCAST_DUSK.vibrance,
            ANCHOR_NIGHT_FLOODLIT.vibrance,
        ),
        temperature: blend(
            ANCHOR_DAYLIGHT.temperature,
            ANCHOR_OVERCAST_DUSK.temperature,
            ANCHOR_NIGHT_FLOODLIT.temperature,
        ),
        tint: blend(
            ANCHOR_DAYLIGHT.tint,
            ANCHOR_OVERCAST_DUSK.tint,
            ANCHOR_NIGHT_FLOODLIT.tint,
        ),
    })
}

/// Stateful smooth temporal color grading controller with frame-0 warm-start,
/// feature EMA, deadband hysteresis, and per-update slew-rate clamps.
#[derive(Clone, Debug)]
pub(crate) struct AdaptiveColorController {
    ema_alpha: f32,
    has_estimate: bool,
    smoothed_stats: Option<SceneLightingStats>,
    grade: ColorGrade,
}

impl AdaptiveColorController {
    /// Create a controller initialized to identity with default EMA smoothing (`0.08`).
    pub(crate) fn new() -> Self {
        Self::with_alpha(DEFAULT_EMA_ALPHA)
    }

    /// Create a controller with an explicit EMA smoothing factor in `(0, 1]`.
    pub(crate) fn with_alpha(ema_alpha: f32) -> Self {
        Self {
            ema_alpha: ema_alpha.clamp(0.01, 1.0),
            has_estimate: false,
            smoothed_stats: None,
            grade: ColorGrade::IDENTITY,
        }
    }

    /// Clear temporal history and re-arm frame-0 warm-start.
    pub(crate) fn reset(&mut self) {
        self.has_estimate = false;
        self.smoothed_stats = None;
        self.grade = ColorGrade::IDENTITY;
    }

    /// True once at least one valid scene observation has been incorporated.
    #[inline]
    pub(crate) fn has_estimate(&self) -> bool {
        self.has_estimate
    }

    /// Currently active validated [`ColorGrade`].
    #[inline]
    pub(crate) fn grade(&self) -> ColorGrade {
        self.grade
    }

    /// Update from a flat gathered `[r_lin, g_lin, b_lin, max_nl]` sample buffer matching `table`.
    ///
    /// Returns `true` when valid scene statistics were extracted and applied, or `false`
    /// if the observation was degenerate and the previous grade was held unchanged.
    pub(crate) fn update_from_samples(
        &mut self,
        table: &SceneSampleTable,
        samples: &[[f32; 4]],
    ) -> bool {
        let Some(stats) = SceneLightingStats::from_samples(table, samples) else {
            return false;
        };
        self.update_from_stats(stats)
    }

    /// Update smoothed scene statistics and active [`ColorGrade`] from one observation.
    pub(crate) fn update_from_stats(&mut self, raw_stats: SceneLightingStats) -> bool {
        if !raw_stats.is_valid() {
            return false;
        }
        let obs = raw_stats.clamped_for_ema();
        if !self.has_estimate {
            self.smoothed_stats = Some(obs);
            self.grade = classify_grade(obs);
            self.has_estimate = true;
            return true;
        }

        let prev = self.smoothed_stats.unwrap_or(obs);
        let a = self.ema_alpha;
        let smoothed = SceneLightingStats {
            sky_luma: prev.sky_luma + a * (obs.sky_luma - prev.sky_luma),
            field_luma: prev.field_luma + a * (obs.field_luma - prev.field_luma),
            field_luma_p90: prev.field_luma_p90 + a * (obs.field_luma_p90 - prev.field_luma_p90),
            field_b_over_g: prev.field_b_over_g + a * (obs.field_b_over_g - prev.field_b_over_g),
            dynamic_ratio: prev.dynamic_ratio + a * (obs.dynamic_ratio - prev.dynamic_ratio),
        };
        self.smoothed_stats = Some(smoothed);

        let target = classify_grade(smoothed);
        let cur = self.grade;
        self.grade = clamp_grade(ColorGrade {
            exposure_ev: step_field(
                cur.exposure_ev,
                target.exposure_ev,
                DEADBAND_EXPOSURE,
                SLEW_EXPOSURE,
            ),
            contrast: step_field(
                cur.contrast,
                target.contrast,
                DEADBAND_CONTRAST,
                SLEW_CONTRAST,
            ),
            highlights: step_field(
                cur.highlights,
                target.highlights,
                DEADBAND_HIGHLIGHTS,
                SLEW_HIGHLIGHTS,
            ),
            shadows: step_field(cur.shadows, target.shadows, DEADBAND_SHADOWS, SLEW_SHADOWS),
            saturation: step_field(
                cur.saturation,
                target.saturation,
                DEADBAND_SATURATION,
                SLEW_SATURATION,
            ),
            vibrance: step_field(
                cur.vibrance,
                target.vibrance,
                DEADBAND_VIBRANCE,
                SLEW_VIBRANCE,
            ),
            temperature: step_field(
                cur.temperature,
                target.temperature,
                DEADBAND_TEMPERATURE,
                SLEW_TEMPERATURE,
            ),
            tint: step_field(cur.tint, target.tint, DEADBAND_TINT, SLEW_TINT),
        });
        true
    }
}

#[inline]
fn step_field(cur: f32, target: f32, deadband: f32, max_slew: f32) -> f32 {
    let delta = target - cur;
    if delta.abs() <= deadband {
        return cur;
    }
    let excess = delta - delta.signum() * deadband;
    cur + excess.clamp(-max_slew, max_slew)
}

#[inline]
fn clamp_finite(v: f32, min: f32, max: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        0.0
    }
}

#[inline]
fn clamp_grade(g: ColorGrade) -> ColorGrade {
    ColorGrade {
        exposure_ev: clamp_finite(g.exposure_ev, -2.0, 2.0),
        contrast: clamp_finite(g.contrast, -0.5, 0.5),
        highlights: clamp_finite(g.highlights, -1.0, 1.0),
        shadows: clamp_finite(g.shadows, -1.0, 1.0),
        saturation: clamp_finite(g.saturation, -1.0, 1.0),
        vibrance: clamp_finite(g.vibrance, -1.0, 1.0),
        temperature: clamp_finite(g.temperature, -1.0, 1.0),
        tint: clamp_finite(g.tint, -1.0, 1.0),
    }
}

fn median_in_place(values: &mut [f32]) -> f32 {
    values.sort_by(f32::total_cmp);
    quantile_sorted(values, 0.50)
}

fn quantile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - lo as f32;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Framing, Lens};
    use crate::projection::{CameraRig, Cylinder, Equirectangular};
    use crate::render::color::{
        ColorPrimaries, ColorTransfer, HLG_SDR_WHITE_F64, SDR_WHITE_NITS_F64, YuvColor, YuvMatrix,
        YuvSampleFormat, bt709_oetf, hlg_oetf, nonlinear_rgb_to_scene_linear, pq_oetf,
    };

    fn stereo_calibration() -> Calibration {
        let lens = Lens::fisheye(
            1920,
            1080,
            960.0,
            960.0,
            960.0,
            540.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        )
    }

    fn mono_cylinder_calibration() -> Calibration {
        Calibration::new(
            vec![Lens::flat(3840, 1080)],
            Cylinder::default(),
            Framing::default(),
        )
    }

    fn mono_equirect_calibration() -> Calibration {
        Calibration::new(
            vec![Lens::flat(3840, 1920)],
            Equirectangular::default(),
            Framing::default(),
        )
    }

    /// Encode SDR-white-normalized BT.709 linear RGB into nonlinear RGB for `color`.
    fn encode_scene_linear(lin_709: [f64; 3], color: YuvColor) -> [f64; 3] {
        let rgb_prim = if color.primaries == ColorPrimaries::Bt2020 {
            // ITU-R BT.2087 BT.709 -> BT.2020 linear matrix.
            let [r, g, b] = lin_709;
            [
                0.6274039 * r + 0.3292830 * g + 0.0433131 * b,
                0.0690973 * r + 0.9195404 * g + 0.0113623 * b,
                0.0163914 * r + 0.0880133 * g + 0.8955953 * b,
            ]
        } else {
            lin_709
        };
        match color.transfer {
            ColorTransfer::Sdr => rgb_prim.map(|v| bt709_oetf(v.clamp(0.0, 1.0))),
            ColorTransfer::Pq => {
                rgb_prim.map(|v| pq_oetf((v * SDR_WHITE_NITS_F64 / 10_000.0).clamp(0.0, 1.0)))
            }
            ColorTransfer::Hlg => {
                rgb_prim.map(|v| hlg_oetf((v * HLG_SDR_WHITE_F64).clamp(0.0, 1.0)))
            }
        }
    }

    fn synth_samples(
        table: &SceneSampleTable,
        color: YuvColor,
        sky_lin: [f64; 3],
        field_lin_base: [f64; 3],
        field_lin_bright: [f64; 3],
    ) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity(table.total_slots());
        let mut field_idx = 0usize;
        for &zone in table.sample_zones() {
            let lin = match zone {
                SceneZone::Sky => sky_lin,
                SceneZone::Field => {
                    field_idx += 1;
                    // ~15% bright field highlights (white pitch lines / sun patches).
                    if field_idx.is_multiple_of(7) {
                        field_lin_bright
                    } else {
                        field_lin_base
                    }
                }
            };
            let nl = encode_scene_linear(lin, color);
            let (g_lin, max_nl) = nonlinear_rgb_to_scene_linear(nl, color);
            out.push([g_lin[0], g_lin[1], g_lin[2], max_nl]);
        }
        out
    }

    #[test]
    fn sample_table_covers_stereo_and_mono_rigs_within_budget() {
        let cases = [
            ("stereo_rig", stereo_calibration(), 2),
            ("mono_cylinder", mono_cylinder_calibration(), 1),
            ("mono_equirect", mono_equirect_calibration(), 1),
        ];

        for (name, cal, expected_cams) in cases {
            let table = SceneSampleTable::from_calibration(&cal);
            assert!(!table.is_empty(), "{name}: table must not be empty");
            assert_eq!(table.cam_count(), expected_cams, "{name}: cam count");
            assert!(
                table.total_slots() <= MAX_TOTAL_SAMPLES,
                "{name}: total slots {} exceeds {MAX_TOTAL_SAMPLES}",
                table.total_slots()
            );
            assert!(
                table.sky_count() >= 16 && table.sky_count() <= MAX_SKY_SAMPLES,
                "{name}: sky count {}",
                table.sky_count()
            );
            assert!(
                table.field_count() >= 16 && table.field_count() <= MAX_FIELD_SAMPLES,
                "{name}: field count {}",
                table.field_count()
            );
            assert_eq!(table.sample_uvs().len(), table.total_slots());
            assert_eq!(table.sample_zones().len(), table.total_slots());
            assert_eq!(table.camera_ranges().len(), expected_cams);

            let input = PreparedInput::new(&cal);
            let mut sky_y_sum = 0.0f64;
            let mut field_y_sum = 0.0f64;
            let mut total_covered = 0usize;
            for (cam, &(base, count)) in table.camera_ranges().iter().enumerate() {
                total_covered += count;
                for slot in base..base + count {
                    let uv = table.sample_uvs()[slot];
                    assert!(
                        (0.04..=0.96).contains(&f64::from(uv[0]))
                            && (0.04..=0.96).contains(&f64::from(uv[1])),
                        "{name}: UV {uv:?} out of interior margin"
                    );
                    let ray = input
                        .uv_to_ray(cam, [f64::from(uv[0]), f64::from(uv[1])])
                        .expect("table sample ray must unproject");
                    match table.sample_zones()[slot] {
                        SceneZone::Sky => sky_y_sum += ray.y,
                        SceneZone::Field => field_y_sum += ray.y,
                    }
                }
            }
            assert_eq!(total_covered, table.total_slots());
            let sky_y_avg = sky_y_sum / table.sky_count() as f64;
            let field_y_avg = field_y_sum / table.field_count() as f64;
            assert!(
                sky_y_avg > field_y_avg + 0.1,
                "{name}: sky avg ray.y ({sky_y_avg:.3}) must be well above field avg ray.y ({field_y_avg:.3})"
            );
        }

        // Wrapped-yaw 180-degree cylinder straddling +/-pi (framing yaw = 160 deg):
        // unwrapped field samples must center near u = 0.5 rather than collapsing to one edge.
        let mut wrapped_cal = mono_cylinder_calibration();
        wrapped_cal.framing.yaw = 160.0;
        let wrapped = SceneSampleTable::from_calibration(&wrapped_cal);
        let field_us: Vec<f32> = wrapped
            .sample_uvs()
            .iter()
            .zip(wrapped.sample_zones())
            .filter_map(|(uv, z)| (*z == SceneZone::Field).then_some(uv[0]))
            .collect();
        assert!(field_us.len() >= 16);
        let mean_u = field_us.iter().copied().sum::<f32>() / field_us.len() as f32;
        assert!(
            (mean_u - 0.5).abs() < 0.08,
            "wrapped-yaw cylinder field samples must center near u=0.5, got mean_u={mean_u:.3}"
        );
    }

    #[test]
    fn regime_classification_matches_across_sdr_pq_and_hlg() {
        let cal = stereo_calibration();
        let table = SceneSampleTable::from_calibration(&cal);

        let sdr = YuvColor::default();
        let pq = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            samples: YuvSampleFormat::P010,
            transfer: ColorTransfer::Pq,
            primaries: ColorPrimaries::Bt2020,
            ..Default::default()
        };
        let hlg = YuvColor {
            transfer: ColorTransfer::Hlg,
            ..pq
        };

        for color in [sdr, pq, hlg] {
            // 1. Bright daylight: bright sky, sunlit green turf + bright pitch markings.
            let day_samples = synth_samples(
                &table,
                color,
                [0.52, 0.62, 0.78],
                [0.14, 0.24, 0.10],
                [0.45, 0.48, 0.42],
            );
            let day_stats = SceneLightingStats::from_samples(&table, &day_samples).unwrap();
            let day_w = classify_weights(day_stats);
            assert!(
                day_w.daylight > 0.90 && day_w.night_floodlit < 0.05,
                "{color:?} daylight weights unexpected: {day_w:?} from {day_stats:?}"
            );

            // 2. Overcast / dusk: moderate sky, flatter cooler turf.
            let dusk_samples = synth_samples(
                &table,
                color,
                [0.16, 0.18, 0.22],
                [0.08, 0.11, 0.10],
                [0.11, 0.14, 0.13],
            );
            let dusk_stats = SceneLightingStats::from_samples(&table, &dusk_samples).unwrap();
            let dusk_w = classify_weights(dusk_stats);
            assert!(
                dusk_w.overcast_dusk > 0.85 && dusk_w.daylight < 0.10,
                "{color:?} overcast/dusk weights unexpected: {dusk_w:?} from {dusk_stats:?}"
            );

            // 3. Night / floodlit: dark sky, brightly lit stadium field.
            let night_samples = synth_samples(
                &table,
                color,
                [0.006, 0.008, 0.012],
                [0.11, 0.18, 0.10],
                [0.36, 0.38, 0.35],
            );
            let night_stats = SceneLightingStats::from_samples(&table, &night_samples).unwrap();
            let night_w = classify_weights(night_stats);
            assert!(
                night_w.night_floodlit > 0.90 && night_w.daylight < 0.05,
                "{color:?} night weights unexpected: {night_w:?} from {night_stats:?}"
            );

            // Check that SDR, PQ, and HLG warm-start to nearly identical grades per regime.
            let mut ctrl = AdaptiveColorController::new();
            assert!(ctrl.update_from_samples(&table, &day_samples));
            let day_grade = ctrl.grade();
            assert!(day_grade.validated().is_ok());

            ctrl.reset();
            assert!(ctrl.update_from_samples(&table, &dusk_samples));
            let dusk_grade = ctrl.grade();
            assert!(dusk_grade.validated().is_ok());
            assert!(
                dusk_grade.exposure_ev > day_grade.exposure_ev + 0.10,
                "overcast/dusk should lift exposure relative to bright daylight"
            );
            assert!(
                dusk_grade.temperature > day_grade.temperature + 0.04,
                "overcast/dusk should warm slightly relative to daylight"
            );

            ctrl.reset();
            assert!(ctrl.update_from_samples(&table, &night_samples));
            let night_grade = ctrl.grade();
            assert!(night_grade.validated().is_ok());
            assert!(
                night_grade.highlights < day_grade.highlights - 0.10,
                "night floodlit should compress highlights more strongly than daylight"
            );
            assert!(
                night_grade.shadows < dusk_grade.shadows - 0.04,
                "night floodlit should keep shadow lift restrained to avoid dark noise"
            );
            assert!(
                night_grade.vibrance < day_grade.vibrance - 0.04,
                "night floodlit should restrain saturation/vibrance"
            );
        }
    }

    #[test]
    fn temporal_anti_pumping_smooth_ramp_and_reset() {
        let day = SceneLightingStats {
            sky_luma: 0.62,
            field_luma: 0.22,
            field_luma_p90: 0.44,
            field_b_over_g: 0.45,
            dynamic_ratio: 2.0,
        };
        let dusk = SceneLightingStats {
            sky_luma: 0.16,
            field_luma: 0.10,
            field_luma_p90: 0.13,
            field_b_over_g: 0.92,
            dynamic_ratio: 1.3,
        };
        let night = SceneLightingStats {
            sky_luma: 0.008,
            field_luma: 0.16,
            field_luma_p90: 0.36,
            field_b_over_g: 0.68,
            dynamic_ratio: 2.25,
        };

        // 1. Frame-0 warm-start snaps immediately to the right regime.
        let mut ctrl = AdaptiveColorController::new();
        assert!(!ctrl.has_estimate());
        assert_eq!(ctrl.grade(), ColorGrade::IDENTITY);
        assert!(ctrl.update_from_stats(day));
        assert!(ctrl.has_estimate());
        let settled_day = ctrl.grade();
        assert!((settled_day.highlights - ANCHOR_DAYLIGHT.highlights).abs() < 1e-4);

        // 2. Sudden 1-tick transient glitch causes negligible grade shift (no pumping).
        assert!(ctrl.update_from_stats(night));
        let after_glitch = ctrl.grade();
        assert!(
            (after_glitch.exposure_ev - settled_day.exposure_ev).abs() < 0.01,
            "1-tick transient must not pump exposure: {settled_day:?} -> {after_glitch:?}"
        );
        assert!(
            (after_glitch.highlights - settled_day.highlights).abs() < 0.01,
            "1-tick transient must not pump highlights: {settled_day:?} -> {after_glitch:?}"
        );

        // 3. Gradual dusk-to-night ramp transitions smoothly, monotonically, with bounded slew.
        ctrl.reset();
        assert!(!ctrl.has_estimate());
        assert_eq!(ctrl.grade(), ColorGrade::IDENTITY);
        assert!(ctrl.update_from_stats(dusk));
        let mut prev = ctrl.grade();
        assert!((prev.exposure_ev - ANCHOR_OVERCAST_DUSK.exposure_ev).abs() < 1e-4);

        for step in 1..=80 {
            let t = (step as f32 / 40.0).min(1.0);
            let ramp = SceneLightingStats {
                sky_luma: dusk.sky_luma + t * (night.sky_luma - dusk.sky_luma),
                field_luma: dusk.field_luma + t * (night.field_luma - dusk.field_luma),
                field_luma_p90: dusk.field_luma_p90
                    + t * (night.field_luma_p90 - dusk.field_luma_p90),
                field_b_over_g: dusk.field_b_over_g
                    + t * (night.field_b_over_g - dusk.field_b_over_g),
                dynamic_ratio: dusk.dynamic_ratio + t * (night.dynamic_ratio - dusk.dynamic_ratio),
            };
            assert!(ctrl.update_from_stats(ramp));
            let cur = ctrl.grade();
            assert!(cur.validated().is_ok());

            // Exposure and highlights must move monotonically downward from dusk toward night,
            // bounded by per-tick slew limits.
            let d_exp = cur.exposure_ev - prev.exposure_ev;
            let d_hl = cur.highlights - prev.highlights;
            assert!(
                (-(SLEW_EXPOSURE + 1e-5)..=1e-6).contains(&d_exp),
                "step {step}: exposure jump {d_exp} out of monotonic slew bounds"
            );
            assert!(
                (-(SLEW_HIGHLIGHTS + 1e-5)..=1e-6).contains(&d_hl),
                "step {step}: highlight jump {d_hl} out of monotonic slew bounds"
            );
            prev = cur;
        }
        assert!(
            (prev.highlights - ANCHOR_NIGHT_FLOODLIT.highlights).abs() < 0.02,
            "ramp should converge close to night anchor: {prev:?}"
        );
        assert!(
            (prev.exposure_ev - ANCHOR_NIGHT_FLOODLIT.exposure_ev).abs() < 0.02,
            "ramp should converge close to night exposure: {prev:?}"
        );

        // 4. reset() cleanly re-arms frame-0 warm-start (immediately jumps to daylight on next tick).
        ctrl.reset();
        assert!(!ctrl.has_estimate());
        assert_eq!(ctrl.grade(), ColorGrade::IDENTITY);
        assert!(ctrl.update_from_stats(day));
        assert!(
            (ctrl.grade().highlights - ANCHOR_DAYLIGHT.highlights).abs() < 1e-4,
            "reset() must re-arm frame-0 warm-start"
        );
    }

    #[test]
    fn validated_output_guaranteed_on_degenerate_and_extreme_inputs() {
        let cal = stereo_calibration();
        let table = SceneSampleTable::from_calibration(&cal);

        for anchor in [ANCHOR_DAYLIGHT, ANCHOR_OVERCAST_DUSK, ANCHOR_NIGHT_FLOODLIT] {
            assert!(anchor.validated().is_ok());
        }

        let mut ctrl = AdaptiveColorController::new();
        let n = table.total_slots();

        // All-black, all-white, NaN, and Inf buffers must be rejected cleanly and hold identity.
        for bad_buf in [
            vec![[0.0, 0.0, 0.0, 0.0]; n],
            vec![[1.0, 1.0, 1.0, 1.0]; n],
            vec![[f32::NAN, f32::NAN, f32::NAN, f32::NAN]; n],
            vec![[f32::INFINITY, 0.5, 0.5, 0.5]; n],
            vec![[-1.0, -1.0, -1.0, 0.5]; n],
        ] {
            assert!(!ctrl.update_from_samples(&table, &bad_buf));
            assert_eq!(ctrl.grade(), ColorGrade::IDENTITY);
            assert!(ctrl.grade().validated().is_ok());
        }

        // Pitch-black night sky with validly lit field IS accepted as night floodlit.
        let mut pitch_black_night = vec![[0.0; 4]; n];
        for (slot, &zone) in table.sample_zones().iter().enumerate() {
            pitch_black_night[slot] = match zone {
                SceneZone::Sky => [0.0005, 0.0005, 0.0005, 0.002],
                SceneZone::Field => [0.10, 0.16, 0.09, 0.42],
            };
        }
        assert!(ctrl.update_from_samples(&table, &pitch_black_night));
        assert!(ctrl.grade().validated().is_ok());
        assert!((ctrl.grade().highlights - ANCHOR_NIGHT_FLOODLIT.highlights).abs() < 0.02);

        // Extreme HDR / invalid direct stats never produce an invalid ColorGrade.
        for bad_stats in [
            SceneLightingStats {
                sky_luma: f32::NAN,
                field_luma: 0.2,
                field_luma_p90: 0.4,
                field_b_over_g: 0.7,
                dynamic_ratio: 2.0,
            },
            SceneLightingStats {
                sky_luma: f32::INFINITY,
                field_luma: 0.2,
                field_luma_p90: 0.4,
                field_b_over_g: 0.7,
                dynamic_ratio: 2.0,
            },
            SceneLightingStats {
                sky_luma: -0.5,
                field_luma: 0.2,
                field_luma_p90: 0.4,
                field_b_over_g: 0.7,
                dynamic_ratio: 2.0,
            },
        ] {
            let before = ctrl.grade();
            assert!(!ctrl.update_from_stats(bad_stats));
            assert_eq!(ctrl.grade(), before);
            assert!(ctrl.grade().validated().is_ok());
        }

        // Extreme valid finite HDR values (e.g. 50x SDR white) still produce a validated grade.
        let extreme = SceneLightingStats {
            sky_luma: 49.0,
            field_luma: 10.0,
            field_luma_p90: 45.0,
            field_b_over_g: 100.0,
            dynamic_ratio: 100.0,
        };
        assert!(ctrl.update_from_stats(extreme));
        assert!(ctrl.grade().validated().is_ok());
    }
}
