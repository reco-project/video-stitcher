//! Dynamic inter-camera exposure and color matching over calibrated overlap strips.
//!
//! Precomputes deterministic paired camera-local UV coordinates along each
//! adjacent Voronoi seam in a multi-camera [`crate::projection::CameraRig`],
//! rejects clipped/saturated pixels and parallax outliers via MAD filtering,
//! solves symmetric zero-drift YUV scale+offset targets across `2..=N` cameras,
//! and smooths updates with an exponential moving average (EMA).

use std::fmt;
use std::str::FromStr;

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::calibration::{Calibration, Projection};

/// Maximum overlap sample rays retained per adjacent camera pair.
pub(crate) const MAX_PAIR_SAMPLES: usize = 256;

/// Minimum paired inlier samples required before updating a camera pair.
pub(crate) const MIN_VALID_SAMPLES: usize = 16;

/// Default frame cadence between periodic GPU/CPU overlap gathers.
pub(crate) const DEFAULT_UPDATE_INTERVAL: u32 = 15;

/// Default EMA smoothing factor applied on each periodic update after warm-start.
pub(crate) const DEFAULT_EMA_ALPHA: f32 = 0.2;

/// Inclusive unclipped BT.709 luma bounds accepted into overlap statistics.
/// SYNC_WITH: `shaders/color_match_gather.wgsl`.
pub(crate) const VALID_Y_MIN: f32 = 0.04;
/// Upper inclusive unclipped BT.709 luma bound.
/// SYNC_WITH: `shaders/color_match_gather.wgsl`.
pub(crate) const VALID_Y_MAX: f32 = 0.96;

/// Interior sensor UV margin avoiding edge vignetting and border bleed.
const UV_MARGIN_MIN: f64 = 0.02;
const UV_MARGIN_MAX: f64 = 0.98;

/// Deterministic UV scan resolution per camera when building [`OverlapTable`].
const SCAN_GRID_U: usize = 48;
const SCAN_GRID_V: usize = 48;

/// Minimum standard deviation required to solve a multiplicative gain on each channel.
/// Below this floor (flat/uniform overlap), gain stays `1.0` and pure offset solves cleanly.
const MIN_STD_Y: f64 = 0.02;
const MIN_STD_UV: f64 = 0.015;

/// Robust MAD outlier rejection parameters (`|diff - median| <= 3 * max(1.4826 * mad, 0.02)`).
const MAD_NORMAL_SCALE: f64 = 1.4826;
const MAD_SIGMA_FLOOR: f64 = 0.02;
const MAD_SIGMA_MULT: f64 = 3.0;

/// Safe per-channel correction bounds.
const SCALE_Y_MIN: f32 = 0.75;
const SCALE_Y_MAX: f32 = 1.35;
const SCALE_UV_MIN: f32 = 0.80;
const SCALE_UV_MAX: f32 = 1.25;
const OFFSET_Y_MIN: f32 = -0.15;
const OFFSET_Y_MAX: f32 = 0.15;
const OFFSET_UV_MIN: f32 = -0.10;
const OFFSET_UV_MAX: f32 = 0.10;

/// Errors returned when parsing [`ColorMatchMode`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ColorMatchError {
    /// Unknown mode name passed to [`ColorMatchMode::from_str`].
    #[error("unknown color match mode {0:?} (expected off or auto)")]
    UnknownMode(String),
}

/// Dynamic inter-camera exposure and color matching mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ColorMatchMode {
    /// Disabled: per-camera identity color transfer (zero runtime overhead).
    #[default]
    Off,
    /// Dynamically match exposure and white balance across adjacent cameras over time.
    Auto,
}

impl ColorMatchMode {
    /// All supported modes in canonical order.
    pub const fn all() -> &'static [Self] {
        &[Self::Off, Self::Auto]
    }

    /// Canonical kebab-case mode name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
        }
    }
}

impl fmt::Display for ColorMatchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ColorMatchMode {
    type Err = ColorMatchError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            _ => Err(ColorMatchError::UnknownMode(s.to_owned())),
        }
    }
}

/// Per-camera affine YUV color transfer (`yuv' = yuv * scale + offset`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraColorTransform {
    /// Per-channel BT.709 `[Y, U, V]` scale factors.
    pub scale: [f32; 3],
    /// Per-channel BT.709 `[Y, U, V]` additive offsets.
    pub offset: [f32; 3],
}

impl CameraColorTransform {
    /// Exact no-op identity transform.
    pub const IDENTITY: Self = Self {
        scale: [1.0, 1.0, 1.0],
        offset: [0.0, 0.0, 0.0],
    };

    /// Returns `true` when this transform is exact identity.
    #[inline]
    pub const fn is_identity(self) -> bool {
        self.scale[0] == 1.0
            && self.scale[1] == 1.0
            && self.scale[2] == 1.0
            && self.offset[0] == 0.0
            && self.offset[1] == 0.0
            && self.offset[2] == 0.0
    }

    /// Pack scale into a `vec4<f32>` uniform vector.
    #[cfg(feature = "gpu")]
    #[inline]
    pub const fn scale_vec4(self) -> [f32; 4] {
        [self.scale[0], self.scale[1], self.scale[2], 0.0]
    }

    /// Pack offset into a `vec4<f32>` uniform vector.
    #[cfg(feature = "gpu")]
    #[inline]
    pub const fn offset_vec4(self) -> [f32; 4] {
        [self.offset[0], self.offset[1], self.offset[2], 0.0]
    }

    fn clamped(self) -> Option<Self> {
        if !self.scale.iter().all(|v| v.is_finite()) || !self.offset.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self {
            scale: [
                self.scale[0].clamp(SCALE_Y_MIN, SCALE_Y_MAX),
                self.scale[1].clamp(SCALE_UV_MIN, SCALE_UV_MAX),
                self.scale[2].clamp(SCALE_UV_MIN, SCALE_UV_MAX),
            ],
            offset: [
                self.offset[0].clamp(OFFSET_Y_MIN, OFFSET_Y_MAX),
                self.offset[1].clamp(OFFSET_UV_MIN, OFFSET_UV_MAX),
                self.offset[2].clamp(OFFSET_UV_MIN, OFFSET_UV_MAX),
            ],
        })
    }
}

impl Default for CameraColorTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Convert full-range BT.709 RGB `[0, 1]` to YUV (`Y in [0, 1]`, `U/V in [-0.5, 0.5]`).
/// SYNC_WITH: `shaders/video_sampling.wgsl` `rgb_to_yuv`.
#[inline]
pub(crate) fn rgb_to_yuv_f64(rgb: [f64; 3]) -> [f64; 3] {
    let y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    let u = -0.1146 * rgb[0] - 0.3854 * rgb[1] + 0.5 * rgb[2];
    let v = 0.5 * rgb[0] - 0.4542 * rgb[1] - 0.0458 * rgb[2];
    [y, u, v]
}

/// Convert BT.709 YUV to full-range RGB.
/// SYNC_WITH: `shaders/video_sampling.wgsl` `yuv_to_rgb`.
#[inline]
pub(crate) fn yuv_to_rgb_f64(yuv: [f64; 3]) -> [f64; 3] {
    let r = yuv[0] + 1.5748 * yuv[2];
    let g = yuv[0] - 0.1873 * yuv[1] - 0.4681 * yuv[2];
    let b = yuv[0] + 1.8556 * yuv[1];
    [r, g, b]
}

/// Apply per-camera BT.709 YUV affine color transfer matching `video_sampling.wgsl`.
///
/// Exact zero-cost identity when `transform.is_identity()`.
/// SYNC_WITH: `shaders/video_sampling.wgsl` `apply_color_transfer`.
#[inline]
pub(crate) fn apply_color_transfer_f64(rgb: [f64; 3], transform: CameraColorTransform) -> [f64; 3] {
    if transform.is_identity() {
        return rgb;
    }
    let yuv = rgb_to_yuv_f64(rgb);
    let adj = [
        yuv[0] * f64::from(transform.scale[0]) + f64::from(transform.offset[0]),
        yuv[1] * f64::from(transform.scale[1]) + f64::from(transform.offset[1]),
        yuv[2] * f64::from(transform.scale[2]) + f64::from(transform.offset[2]),
    ];
    let out = yuv_to_rgb_f64(adj);
    [
        out[0].clamp(0.0, 1.0),
        out[1].clamp(0.0, 1.0),
        out[2].clamp(0.0, 1.0),
    ]
}

/// One paired camera-local UV coordinate (`(uv_a, uv_b)`).
type UvPair = ([f32; 2], [f32; 2]);
/// Out-of-band fallback candidate `(delta_rad, uv_a, uv_b)`.
type FallbackCandidate = (f64, [f32; 2], [f32; 2]);
/// Selected overlap rays for one adjacent camera pair `(cam_a, cam_b, pairs)`.
type ChosenPair = (usize, usize, Vec<UvPair>);
#[cfg(test)]
type PairSampleSlice<'a> = (usize, usize, &'a [[f32; 4]], &'a [[f32; 4]]);

/// One adjacent camera pair's paired sample ranges inside an [`OverlapTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OverlapPair {
    /// Lower camera index.
    pub cam_a: usize,
    /// Higher camera index.
    pub cam_b: usize,
    /// Starting slot in the flat sample array for camera `cam_a`.
    pub base_a: usize,
    /// Starting slot in the flat sample array for camera `cam_b`.
    pub base_b: usize,
    /// Number of paired overlap rays (`1..=MAX_PAIR_SAMPLES`).
    pub count: usize,
}

/// Precomputed camera-local overlap sample rays shared by GPU compute gather and CPU stitch.
#[derive(Clone, Debug)]
pub(crate) struct OverlapTable {
    cam_count: usize,
    pairs: Vec<OverlapPair>,
    /// Per-camera contiguous `(base_slot, count)` slice into `sample_uvs` / output buffer.
    camera_ranges: Vec<(usize, usize)>,
    /// Flat camera-local `[u, v]` coordinates ordered contiguously per camera.
    sample_uvs: Vec<[f32; 2]>,
}

impl OverlapTable {
    /// Empty table (no overlap pairs, e.g., mono projections).
    pub(crate) fn empty(cam_count: usize) -> Self {
        Self {
            cam_count,
            pairs: Vec::new(),
            camera_ranges: vec![(0, 0); cam_count],
            sample_uvs: Vec::new(),
        }
    }

    /// Deterministically sample paired overlap rays across every adjacent seam of `calibration`.
    ///
    /// Mono projections (`MonoSurface` or `CameraRig` with `< 2` cameras) return an empty table.
    pub(crate) fn from_calibration(calibration: &Calibration) -> Self {
        let Projection::CameraRig(rig) = &calibration.projection else {
            return Self::empty(calibration.projection.camera_count());
        };
        let cam_count = rig.cameras.len();
        if cam_count < 2 || calibration.lenses.len() != cam_count {
            return Self::empty(cam_count);
        }

        let prep = rig.prepare(&calibration.lenses, &calibration.framing);
        let seam_band = (prep.blend_width_rad * 2.5).max(0.15);

        // Candidate buckets keyed by canonical pair (a < b).
        let pair_index = |a: usize, b: usize| -> usize { a * cam_count + b };
        let mut in_band: Vec<Vec<UvPair>> = vec![Vec::new(); cam_count * cam_count];
        let mut out_of_band: Vec<Vec<FallbackCandidate>> = vec![Vec::new(); cam_count * cam_count];

        let uv_inside_margin = |uv: [f64; 2]| {
            (UV_MARGIN_MIN..=UV_MARGIN_MAX).contains(&uv[0])
                && (UV_MARGIN_MIN..=UV_MARGIN_MAX).contains(&uv[1])
        };

        for src_cam in 0..cam_count {
            for iv in 0..SCAN_GRID_V {
                let v = UV_MARGIN_MIN
                    + ((iv as f64 + 0.5) / SCAN_GRID_V as f64) * (UV_MARGIN_MAX - UV_MARGIN_MIN);
                for iu in 0..SCAN_GRID_U {
                    let u = UV_MARGIN_MIN
                        + ((iu as f64 + 0.5) / SCAN_GRID_U as f64)
                            * (UV_MARGIN_MAX - UV_MARGIN_MIN);
                    let Some(ray_w) = prep.unproject_to_world(src_cam, [u, v]) else {
                        continue;
                    };

                    // Evaluate Voronoi top-2 cameras covering `ray_w` over full sensor `[0, 1]^2`.
                    let mut best: Option<(f64, usize, [f64; 2])> = None;
                    let mut second: Option<(f64, usize, [f64; 2])> = None;
                    for cam in &prep.cameras {
                        let Some((uv_c, theta)) = cam
                            .optics
                            .project_ray_with_theta(cam.r_world_to_cam * ray_w)
                        else {
                            continue;
                        };
                        let score = theta - cam.seam_bias_rad;
                        match best {
                            None => best = Some((score, cam.index, uv_c)),
                            Some((bs, _, _)) if score < bs => {
                                second = best;
                                best = Some((score, cam.index, uv_c));
                            }
                            _ => match second {
                                None => second = Some((score, cam.index, uv_c)),
                                Some((ss, _, _)) if score < ss => {
                                    second = Some((score, cam.index, uv_c));
                                }
                                _ => {}
                            },
                        }
                    }

                    let (Some((s0, c0, uv0)), Some((s1, c1, uv1))) = (best, second) else {
                        continue;
                    };
                    if !uv_inside_margin(uv0) || !uv_inside_margin(uv1) {
                        continue;
                    }
                    let (a, uv_a, b, uv_b) = if c0 < c1 {
                        (c0, uv0, c1, uv1)
                    } else {
                        (c1, uv1, c0, uv0)
                    };
                    // Deduplicate across camera scans by accepting only when scanned from `a`.
                    if src_cam != a {
                        continue;
                    }
                    let delta = (s1 - s0).abs();
                    let p_uv_a = [uv_a[0] as f32, uv_a[1] as f32];
                    let p_uv_b = [uv_b[0] as f32, uv_b[1] as f32];
                    let idx = pair_index(a, b);
                    if delta <= seam_band {
                        in_band[idx].push((p_uv_a, p_uv_b));
                    } else {
                        out_of_band[idx].push((delta, p_uv_a, p_uv_b));
                    }
                }
            }
        }

        // Select up to MAX_PAIR_SAMPLES per pair.
        let mut chosen_pairs: Vec<ChosenPair> = Vec::new();
        for a in 0..cam_count {
            for b in (a + 1)..cam_count {
                let idx = pair_index(a, b);
                let mut pts = std::mem::take(&mut in_band[idx]);
                if pts.len() < 32 && !out_of_band[idx].is_empty() {
                    let extra = &mut out_of_band[idx];
                    extra.sort_by(|x, y| x.0.total_cmp(&y.0));
                    let need = 64usize.saturating_sub(pts.len());
                    pts.extend(extra.iter().take(need).map(|&(_, ua, ub)| (ua, ub)));
                }
                if pts.is_empty() {
                    continue;
                }
                let selected = if pts.len() > MAX_PAIR_SAMPLES {
                    let len = pts.len();
                    (0..MAX_PAIR_SAMPLES)
                        .map(|k| pts[(k * len + len / 2) / MAX_PAIR_SAMPLES])
                        .collect()
                } else {
                    pts
                };
                chosen_pairs.push((a, b, selected));
            }
        }

        Self::pack_pairs(cam_count, chosen_pairs)
    }

    /// Pack `(cam_a, cam_b, [(uv_a, uv_b)])` pairs into flat per-camera contiguous storage.
    fn pack_pairs(cam_count: usize, chosen_pairs: Vec<ChosenPair>) -> Self {
        let mut per_cam_uvs: Vec<Vec<[f32; 2]>> = vec![Vec::new(); cam_count];
        let mut pair_local_offsets: Vec<(usize, usize, usize, usize, usize)> =
            Vec::with_capacity(chosen_pairs.len());

        for (a, b, pts) in chosen_pairs {
            if pts.is_empty() || a >= cam_count || b >= cam_count || a == b {
                continue;
            }
            let local_a = per_cam_uvs[a].len();
            let local_b = per_cam_uvs[b].len();
            let count = pts.len();
            per_cam_uvs[a].reserve(count);
            per_cam_uvs[b].reserve(count);
            for (ua, ub) in pts {
                per_cam_uvs[a].push(ua);
                per_cam_uvs[b].push(ub);
            }
            pair_local_offsets.push((a, b, local_a, local_b, count));
        }

        let mut camera_ranges = Vec::with_capacity(cam_count);
        let mut sample_uvs = Vec::new();
        for uvs in per_cam_uvs {
            let base = sample_uvs.len();
            let count = uvs.len();
            sample_uvs.extend(uvs);
            camera_ranges.push((base, count));
        }

        let pairs = pair_local_offsets
            .into_iter()
            .map(|(a, b, local_a, local_b, count)| OverlapPair {
                cam_a: a,
                cam_b: b,
                base_a: camera_ranges[a].0 + local_a,
                base_b: camera_ranges[b].0 + local_b,
                count,
            })
            .collect();

        Self {
            cam_count,
            pairs,
            camera_ranges,
            sample_uvs,
        }
    }

    /// Number of cameras in the rig.
    #[inline]
    pub(crate) fn cam_count(&self) -> usize {
        self.cam_count
    }

    /// Active adjacent camera pairs.
    #[inline]
    pub(crate) fn pairs(&self) -> &[OverlapPair] {
        &self.pairs
    }

    /// Per-camera `(base_slot, count)` ranges inside `sample_uvs()` and the gathered output buffer.
    #[inline]
    pub(crate) fn camera_ranges(&self) -> &[(usize, usize)] {
        &self.camera_ranges
    }

    /// Flat camera-local UV array (`len() == total_slots()`).
    #[inline]
    pub(crate) fn sample_uvs(&self) -> &[[f32; 2]] {
        &self.sample_uvs
    }

    /// Total number of per-camera sample slots across all pairs.
    #[inline]
    pub(crate) fn total_slots(&self) -> usize {
        self.sample_uvs.len()
    }

    /// True when no overlap pairs exist (mono or non-overlapping rig).
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.pairs.is_empty() || self.sample_uvs.is_empty()
    }
}

/// Pairwise inlier statistics for one adjacent camera pair across `[Y, U, V]`.
#[derive(Clone, Copy, Debug)]
struct PairStats {
    cam_a: usize,
    cam_b: usize,
    count: usize,
    mean_a: [f64; 3],
    std_a: [f64; 3],
    mean_b: [f64; 3],
    std_b: [f64; 3],
    cov: [f64; 3],
}

/// Stateful symmetric midpoint solver with bounded EMA temporal smoothing.
#[derive(Clone, Debug)]
pub(crate) struct ColorMatchSolver {
    cam_count: usize,
    ema_alpha: f32,
    has_estimate: bool,
    transforms: Vec<CameraColorTransform>,
}

impl ColorMatchSolver {
    /// Create a solver initialized to exact identity transforms with default EMA smoothing.
    pub(crate) fn new(cam_count: usize) -> Self {
        Self::with_alpha(cam_count, DEFAULT_EMA_ALPHA)
    }

    /// Create a solver with an explicit EMA smoothing factor in `(0, 1]`.
    pub(crate) fn with_alpha(cam_count: usize, ema_alpha: f32) -> Self {
        Self {
            cam_count,
            ema_alpha: ema_alpha.clamp(0.01, 1.0),
            has_estimate: false,
            transforms: vec![CameraColorTransform::IDENTITY; cam_count],
        }
    }

    /// Reset solver state to exact identity and clear temporal history.
    pub(crate) fn reset(&mut self) {
        self.has_estimate = false;
        self.transforms.fill(CameraColorTransform::IDENTITY);
    }

    /// True once at least one valid overlap observation has been incorporated.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn has_estimate(&self) -> bool {
        self.has_estimate
    }

    /// Active per-camera color transforms.
    #[inline]
    pub(crate) fn transforms(&self) -> &[CameraColorTransform] {
        &self.transforms
    }

    /// Active color transform for `camera` (or identity if out of range).
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn transform(&self, camera: usize) -> CameraColorTransform {
        self.transforms
            .get(camera)
            .copied()
            .unwrap_or(CameraColorTransform::IDENTITY)
    }

    /// Update smoothed transforms from a flat `[y, u, v, valid]` sample buffer matching `table`.
    ///
    /// Returns `true` if at least one pair had enough valid inliers to update transforms, or
    /// `false` if previous transforms were held unchanged.
    pub(crate) fn update_from_samples(
        &mut self,
        table: &OverlapTable,
        samples: &[[f32; 4]],
    ) -> bool {
        if self.cam_count < 2 || table.is_empty() || samples.len() < table.total_slots() {
            return false;
        }
        let mut pair_stats = Vec::with_capacity(table.pairs().len());
        for pair in table.pairs() {
            let Some(sa) = samples.get(pair.base_a..pair.base_a + pair.count) else {
                continue;
            };
            let Some(sb) = samples.get(pair.base_b..pair.base_b + pair.count) else {
                continue;
            };
            if let Some(stats) = compute_pair_stats(pair.cam_a, pair.cam_b, sa, sb) {
                pair_stats.push(stats);
            }
        }
        self.update_from_pair_stats(&pair_stats)
    }

    /// Update smoothed transforms from explicit `(cam_a, cam_b, samples_a, samples_b)` pairs.
    #[cfg(test)]
    pub(crate) fn update_from_pairs(&mut self, pairs: &[PairSampleSlice<'_>]) -> bool {
        if self.cam_count < 2 {
            return false;
        }
        let mut pair_stats = Vec::with_capacity(pairs.len());
        for &(cam_a, cam_b, sa, sb) in pairs {
            if let Some(stats) = compute_pair_stats(cam_a, cam_b, sa, sb) {
                pair_stats.push(stats);
            }
        }
        self.update_from_pair_stats(&pair_stats)
    }

    fn update_from_pair_stats(&mut self, pair_stats: &[PairStats]) -> bool {
        if pair_stats.is_empty() {
            return false;
        }

        let n = self.cam_count;
        let mut active_cam = vec![false; n];
        for ps in pair_stats {
            if ps.cam_a < n && ps.cam_b < n {
                active_cam[ps.cam_a] = true;
                active_cam[ps.cam_b] = true;
            }
        }

        let min_stds = [MIN_STD_Y, MIN_STD_UV, MIN_STD_UV];
        let scale_bounds = [
            (SCALE_Y_MIN, SCALE_Y_MAX),
            (SCALE_UV_MIN, SCALE_UV_MAX),
            (SCALE_UV_MIN, SCALE_UV_MAX),
        ];

        let mut solved_scale = vec![[1.0f32; 3]; n];
        let mut solved_offset = vec![[0.0f32; 3]; n];

        for ch in 0..3 {
            // 1. Solve zero-mean log-gain via symmetric paired-OLS onto the midpoint `m = 0.5 * (a + b)`:
            //      g_a = Cov(a, m) / Var(a) = 0.5 * (1 + cov / var_a)
            //      g_b = Cov(b, m) / Var(b) = 0.5 * (1 + cov / var_b)
            //    `g_a / g_b` recovers exact affine gain (`b = k*a + d => g_a / g_b = k`), is strictly
            //    antisymmetric in log space under `a <-> b`, and shrinks toward 1.0 weighted by `r^2`
            //    when parallax or glare noise weakens sample correlation.
            let mut gain_edges: Vec<(usize, usize, f64, f64)> = Vec::new();
            for ps in pair_stats {
                if ps.std_a[ch] >= min_stds[ch] && ps.std_b[ch] >= min_stds[ch] {
                    // Keep the edge present even when `cov <= 0` (`log_ratio = 0`, minimal weight)
                    // so multi-camera graph connectivity does not jump discontinuously across
                    // zero covariance.
                    let (r2, log_ratio) = if ps.cov[ch] > 0.0 {
                        let var_a = ps.std_a[ch] * ps.std_a[ch];
                        let var_b = ps.std_b[ch] * ps.std_b[ch];
                        let g_a = 0.5 * (1.0 + ps.cov[ch] / var_a);
                        let g_b = 0.5 * (1.0 + ps.cov[ch] / var_b);
                        let r = (ps.cov[ch] / (ps.std_a[ch] * ps.std_b[ch])).clamp(0.0, 1.0);
                        let r2 = r * r;
                        (r2, r2 * (g_a / g_b).ln())
                    } else {
                        (0.0, 0.0)
                    };
                    if log_ratio.is_finite() {
                        gain_edges.push((
                            ps.cam_a,
                            ps.cam_b,
                            ps.count as f64 * r2.max(1e-3),
                            log_ratio,
                        ));
                    }
                }
            }
            let zero_targets = vec![0.0; n];
            let log_gains = solve_laplacian_components(n, &gain_edges, &zero_targets);
            let (s_min, s_max) = scale_bounds[ch];
            let mut ch_scale = vec![1.0f64; n];
            for i in 0..n {
                let s = log_gains[i]
                    .map(f64::exp)
                    .filter(|v| v.is_finite())
                    .unwrap_or(1.0);
                let clamped = (s as f32).clamp(s_min, s_max);
                ch_scale[i] = f64::from(clamped);
                solved_scale[i][ch] = clamped;
            }

            // 2. Solve additive offset given clamped scales, preserving average scene level
            //    (`sum_{i in C} (scale_i * avg_mu_i + offset_i) == sum_{i in C} avg_mu_i`).
            //    If any offset exceeds `o_max`, shrink gains uniformly toward 1.0 (`s(t) = 1 + t*(s-1)`)
            //    so independent offset clamping cannot introduce a seam mismatch.
            let o_max = f64::from(if ch == 0 { OFFSET_Y_MAX } else { OFFSET_UV_MAX });
            let solve_offsets = |scales: &[f64]| -> Vec<Option<f64>> {
                let mut offset_edges: Vec<(usize, usize, f64, f64)> =
                    Vec::with_capacity(pair_stats.len());
                let mut mu_sum = vec![0.0f64; n];
                let mut mu_w = vec![0.0f64; n];
                for ps in pair_stats {
                    let w = ps.count as f64;
                    let diff = scales[ps.cam_b] * ps.mean_b[ch] - scales[ps.cam_a] * ps.mean_a[ch];
                    if diff.is_finite() {
                        offset_edges.push((ps.cam_a, ps.cam_b, w, diff));
                        mu_sum[ps.cam_a] += w * ps.mean_a[ch];
                        mu_w[ps.cam_a] += w;
                        mu_sum[ps.cam_b] += w * ps.mean_b[ch];
                        mu_w[ps.cam_b] += w;
                    }
                }
                let offset_sum_targets: Vec<f64> = (0..n)
                    .map(|i| {
                        if mu_w[i] > 0.0 {
                            (1.0 - scales[i]) * (mu_sum[i] / mu_w[i])
                        } else {
                            0.0
                        }
                    })
                    .collect();
                solve_laplacian_components(n, &offset_edges, &offset_sum_targets)
            };
            let offsets_within_bounds = |offs: &[Option<f64>]| -> bool {
                offs.iter()
                    .filter_map(|&v| v)
                    .all(|v| v.is_finite() && v.abs() <= o_max + 1e-6)
            };

            let mut offsets = solve_offsets(&ch_scale);
            if !offsets_within_bounds(&offsets) {
                // `offsets(t) = o0 + t * (o1 - o0)` is affine in `t` along `s(t) = 1 + t*(s - 1)`.
                // Intersect `-o_max <= o0[i] + t*(o1[i] - o0[i]) <= o_max` across all cameras to
                // find the largest feasible `t in [0, 1]` even when both endpoints violate bounds.
                let unit = vec![1.0f64; n];
                let o0 = solve_offsets(&unit);
                let mut t_lo = 0.0f64;
                let mut t_hi = 1.0f64;
                for i in 0..n {
                    let (Some(a), Some(b)) = (o0[i], offsets[i]) else {
                        continue;
                    };
                    if !a.is_finite() || !b.is_finite() {
                        t_lo = 2.0;
                        break;
                    }
                    let d = b - a;
                    if d.abs() <= 1e-12 {
                        if a.abs() > o_max + 1e-6 {
                            t_lo = 2.0;
                            break;
                        }
                    } else {
                        let lo_i = (-o_max - a) / d;
                        let hi_i = (o_max - a) / d;
                        let (seg_lo, seg_hi) = if lo_i <= hi_i {
                            (lo_i, hi_i)
                        } else {
                            (hi_i, lo_i)
                        };
                        t_lo = t_lo.max(seg_lo);
                        t_hi = t_hi.min(seg_hi);
                    }
                }
                let t = if t_lo <= t_hi + 1e-9 {
                    t_hi.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                ch_scale = ch_scale.iter().map(|&s| 1.0 + t * (s - 1.0)).collect();
                offsets = solve_offsets(&ch_scale);
            }
            for i in 0..n {
                solved_scale[i][ch] = (ch_scale[i] as f32).clamp(s_min, s_max);
                if let Some(o) = offsets[i].filter(|v| v.is_finite()) {
                    solved_offset[i][ch] = o as f32;
                }
            }
        }

        // Validate/clamp all targets before mutating solver state.
        let mut targets = self.transforms.clone();
        let mut any_updated = false;
        for i in 0..n {
            if !active_cam[i] {
                continue;
            }
            let Some(clamped) = (CameraColorTransform {
                scale: solved_scale[i],
                offset: solved_offset[i],
            })
            .clamped() else {
                continue;
            };
            targets[i] = clamped;
            any_updated = true;
        }
        if !any_updated {
            return false;
        }

        if !self.has_estimate {
            self.transforms = targets;
            self.has_estimate = true;
        } else {
            let alpha = self.ema_alpha;
            for i in 0..n {
                if !active_cam[i] {
                    continue;
                }
                let prev = self.transforms[i];
                let tgt = targets[i];
                let blended = CameraColorTransform {
                    scale: [
                        prev.scale[0] + alpha * (tgt.scale[0] - prev.scale[0]),
                        prev.scale[1] + alpha * (tgt.scale[1] - prev.scale[1]),
                        prev.scale[2] + alpha * (tgt.scale[2] - prev.scale[2]),
                    ],
                    offset: [
                        prev.offset[0] + alpha * (tgt.offset[0] - prev.offset[0]),
                        prev.offset[1] + alpha * (tgt.offset[1] - prev.offset[1]),
                        prev.offset[2] + alpha * (tgt.offset[2] - prev.offset[2]),
                    ],
                };
                if let Some(valid) = blended.clamped() {
                    self.transforms[i] = valid;
                }
            }
        }
        true
    }
}

/// Filter clipped/invalid rays and MAD parallax outliers, then compute paired channel stats.
fn compute_pair_stats(
    cam_a: usize,
    cam_b: usize,
    samples_a: &[[f32; 4]],
    samples_b: &[[f32; 4]],
) -> Option<PairStats> {
    let len = samples_a.len().min(samples_b.len());
    if len < MIN_VALID_SAMPLES {
        return None;
    }

    let mut valid_pairs: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(len);
    for k in 0..len {
        let a = samples_a[k];
        let b = samples_b[k];
        if a[3] <= 0.5 || b[3] <= 0.5 {
            continue;
        }
        if !a[..3].iter().all(|v| v.is_finite()) || !b[..3].iter().all(|v| v.is_finite()) {
            continue;
        }
        if !(VALID_Y_MIN..=VALID_Y_MAX).contains(&a[0])
            || !(VALID_Y_MIN..=VALID_Y_MAX).contains(&b[0])
        {
            continue;
        }
        valid_pairs.push((
            [f64::from(a[0]), f64::from(a[1]), f64::from(a[2])],
            [f64::from(b[0]), f64::from(b[1]), f64::from(b[2])],
        ));
    }

    if valid_pairs.len() < MIN_VALID_SAMPLES {
        return None;
    }

    // Paired MAD outlier rejection across Y, U, and V residuals (`a - b`).
    let mut med = [0.0f64; 3];
    let mut thresh = [0.0f64; 3];
    let mut scratch = Vec::with_capacity(valid_pairs.len());
    for ch in 0..3 {
        scratch.clear();
        scratch.extend(valid_pairs.iter().map(|(a, b)| a[ch] - b[ch]));
        let m = median_in_place(&mut scratch);
        for v in &mut scratch {
            *v = (*v - m).abs();
        }
        let mad = median_in_place(&mut scratch);
        med[ch] = m;
        thresh[ch] = MAD_SIGMA_MULT * (MAD_NORMAL_SCALE * mad).max(MAD_SIGMA_FLOOR);
    }

    let mut sum_a = [0.0f64; 3];
    let mut sum_b = [0.0f64; 3];
    let mut sum_a2 = [0.0f64; 3];
    let mut sum_b2 = [0.0f64; 3];
    let mut sum_ab = [0.0f64; 3];
    let mut count = 0usize;

    for &(a, b) in &valid_pairs {
        let inlier = (0..3).all(|ch| ((a[ch] - b[ch]) - med[ch]).abs() <= thresh[ch]);
        if !inlier {
            continue;
        }
        count += 1;
        for ch in 0..3 {
            sum_a[ch] += a[ch];
            sum_b[ch] += b[ch];
            sum_a2[ch] += a[ch] * a[ch];
            sum_b2[ch] += b[ch] * b[ch];
            sum_ab[ch] += a[ch] * b[ch];
        }
    }

    if count < MIN_VALID_SAMPLES {
        return None;
    }

    let inv = 1.0 / count as f64;
    let mut mean_a = [0.0f64; 3];
    let mut mean_b = [0.0f64; 3];
    let mut std_a = [0.0f64; 3];
    let mut std_b = [0.0f64; 3];
    let mut cov = [0.0f64; 3];
    for ch in 0..3 {
        mean_a[ch] = sum_a[ch] * inv;
        mean_b[ch] = sum_b[ch] * inv;
        let var_a = (sum_a2[ch] * inv - mean_a[ch] * mean_a[ch]).max(0.0);
        let var_b = (sum_b2[ch] * inv - mean_b[ch] * mean_b[ch]).max(0.0);
        std_a[ch] = var_a.sqrt();
        std_b[ch] = var_b.sqrt();
        cov[ch] = sum_ab[ch] * inv - mean_a[ch] * mean_b[ch];
    }

    Some(PairStats {
        cam_a,
        cam_b,
        count,
        mean_a,
        std_a,
        mean_b,
        std_b,
        cov,
    })
}

fn median_in_place(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

/// Solve weighted least-squares `min sum w_e * (x_a - x_b - d_e)^2` per connected component,
/// subject to `sum_{i in C} x_i = sum_{i in C} sum_targets[i]`.
///
/// Adding `(1 / |C|) * 1_C 1_C^T` to the component graph Laplacian `L_C` makes the system
/// strictly positive definite and enforces the exact component sum constraint in closed form.
fn solve_laplacian_components(
    cam_count: usize,
    edges: &[(usize, usize, f64, f64)],
    sum_targets: &[f64],
) -> Vec<Option<f64>> {
    let mut result = vec![None; cam_count];
    if edges.is_empty() || cam_count < 2 {
        return result;
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); cam_count];
    for &(a, b, w, _) in edges {
        if a < cam_count && b < cam_count && a != b && w > 0.0 && w.is_finite() {
            adj[a].push(b);
            adj[b].push(a);
        }
    }

    let mut visited = vec![false; cam_count];
    for start in 0..cam_count {
        if visited[start] || adj[start].is_empty() {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        comp.sort_unstable();
        let m = comp.len();
        if m < 2 {
            continue;
        }
        let mut local_idx = vec![usize::MAX; cam_count];
        for (li, &node) in comp.iter().enumerate() {
            local_idx[node] = li;
        }

        let inv_m = 1.0 / m as f64;
        let comp_sum: f64 = comp.iter().map(|&i| sum_targets[i]).sum();
        let mut mat = DMatrix::from_element(m, m, inv_m);
        let mut rhs = DVector::from_element(m, comp_sum * inv_m);

        for &(a, b, w, d) in edges {
            if a >= cam_count || b >= cam_count || w <= 0.0 || !w.is_finite() || !d.is_finite() {
                continue;
            }
            let (ia, ib) = (local_idx[a], local_idx[b]);
            if ia == usize::MAX || ib == usize::MAX {
                continue;
            }
            mat[(ia, ia)] += w;
            mat[(ib, ib)] += w;
            mat[(ia, ib)] -= w;
            mat[(ib, ia)] -= w;
            rhs[ia] += w * d;
            rhs[ib] -= w * d;
        }

        if let Some(sol) = mat.lu().solve(&rhs)
            && sol.iter().all(|v| v.is_finite())
        {
            for (li, &node) in comp.iter().enumerate() {
                result[node] = Some(sol[li]);
            }
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Framing, Lens};
    use crate::projection::{CameraRig, Cylinder, RigCamera};

    fn synthetic_yuv_series(count: usize, seed: usize) -> Vec<[f32; 3]> {
        (0..count)
            .map(|k| {
                let t = ((k * 37 + seed * 13) % 100) as f32 / 100.0;
                let y = 0.25 + 0.45 * t;
                let u = -0.08 + 0.16 * (((k * 19 + seed) % 64) as f32 / 64.0);
                let v = -0.06 + 0.12 * (((k * 23 + seed) % 64) as f32 / 64.0);
                [y, u, v]
            })
            .collect()
    }

    fn shift_samples(base: &[[f32; 3]], scale: [f32; 3], offset: [f32; 3]) -> Vec<[f32; 4]> {
        base.iter()
            .map(|&[y, u, v]| {
                let yy = y * scale[0] + offset[0];
                let uu = u * scale[1] + offset[1];
                let vv = v * scale[2] + offset[2];
                let valid = if (VALID_Y_MIN..=VALID_Y_MAX).contains(&yy) {
                    1.0
                } else {
                    0.0
                };
                [yy, uu, vv, valid]
            })
            .collect()
    }

    fn apply_yuv(sample: [f32; 4], t: CameraColorTransform) -> [f32; 3] {
        [
            sample[0] * t.scale[0] + t.offset[0],
            sample[1] * t.scale[1] + t.offset[1],
            sample[2] * t.scale[2] + t.offset[2],
        ]
    }

    #[test]
    fn mode_parsing_display_and_off_identity() {
        assert_eq!(ColorMatchMode::default(), ColorMatchMode::Off);
        assert_eq!(
            ColorMatchMode::all(),
            &[ColorMatchMode::Off, ColorMatchMode::Auto]
        );
        for &mode in ColorMatchMode::all() {
            assert_eq!(mode.to_string().parse::<ColorMatchMode>().unwrap(), mode);
        }
        assert!("bogus".parse::<ColorMatchMode>().is_err());

        let solver = ColorMatchSolver::new(2);
        assert_eq!(solver.transform(0), CameraColorTransform::IDENTITY);
        assert_eq!(solver.transform(1), CameraColorTransform::IDENTITY);
        let rgb = [0.31, 0.57, 0.22];
        assert_eq!(
            apply_color_transfer_f64(rgb, CameraColorTransform::IDENTITY),
            rgb
        );
    }

    #[test]
    fn overlap_table_handles_mono_stereo_and_multicam() {
        let mono_cyl = Calibration::new(
            vec![Lens::flat(64, 32)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        assert!(OverlapTable::from_calibration(&mono_cyl).is_empty());

        let mono_rig = Calibration::new(
            vec![Lens::flat(64, 32)],
            CameraRig::single(),
            Framing::default(),
        );
        assert!(OverlapTable::from_calibration(&mono_rig).is_empty());

        let stereo = Calibration::new(
            vec![Lens::flat(64, 32); 2],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        let table = OverlapTable::from_calibration(&stereo);
        assert_eq!(table.pairs().len(), 1);
        assert!(table.pairs()[0].count >= 64 && table.pairs()[0].count <= MAX_PAIR_SAMPLES);
        assert_eq!(table.total_slots(), table.pairs()[0].count * 2);
        for &uv in table.sample_uvs() {
            assert!((0.02..=0.98).contains(&uv[0]) && (0.02..=0.98).contains(&uv[1]));
        }

        // 3-camera fan (-50°, 0°, +50°) has two adjacent overlap pairs: (0, 1) and (1, 2).
        let tri = Calibration::new(
            vec![Lens::flat(64, 32); 3],
            CameraRig {
                cameras: vec![
                    RigCamera {
                        rotation: [0.0, -50.0_f64.to_radians(), 0.0],
                        ..Default::default()
                    },
                    RigCamera {
                        rotation: [0.0, 0.0, 0.0],
                        ..Default::default()
                    },
                    RigCamera {
                        rotation: [0.0, 50.0_f64.to_radians(), 0.0],
                        ..Default::default()
                    },
                ],
                blend_width_rad: 0.05,
            },
            Framing::default(),
        );
        let tri_table = OverlapTable::from_calibration(&tri);
        let pair_ids: Vec<(usize, usize)> = tri_table
            .pairs()
            .iter()
            .map(|p| (p.cam_a, p.cam_b))
            .collect();
        assert!(pair_ids.contains(&(0, 1)) && pair_ids.contains(&(1, 2)));
    }

    #[test]
    fn two_camera_exposure_and_wb_mismatch_converges_symmetrically() {
        let base = synthetic_yuv_series(128, 1);
        let sa = shift_samples(&base, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]);
        let sb = shift_samples(&base, [1.0, 1.0, 1.0], [0.15, -0.04, 0.06]);

        let mut solver = ColorMatchSolver::new(2);
        assert!(solver.update_from_pairs(&[(0, 1, &sa, &sb)]));

        let t0 = solver.transform(0);
        let t1 = solver.transform(1);
        // Symmetric midpoint: offset_0 == -offset_1 and scale stays ~1.0.
        assert!((t0.offset[0] - 0.075).abs() < 1e-3, "t0={t0:?}");
        assert!((t1.offset[0] + 0.075).abs() < 1e-3, "t1={t1:?}");
        assert!((t0.offset[1] + 0.02).abs() < 1e-3, "t0={t0:?}");
        assert!((t1.offset[1] - 0.02).abs() < 1e-3, "t1={t1:?}");
        assert!((t0.offset[2] - 0.03).abs() < 1e-3, "t0={t0:?}");
        assert!((t1.offset[2] + 0.03).abs() < 1e-3, "t1={t1:?}");

        let before: f32 = sa
            .iter()
            .zip(&sb)
            .map(|(a, b)| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs())
            .sum::<f32>()
            / sa.len() as f32;
        let after: f32 = sa
            .iter()
            .zip(&sb)
            .map(|(&a, &b)| {
                let ca = apply_yuv(a, t0);
                let cb = apply_yuv(b, t1);
                (ca[0] - cb[0]).abs() + (ca[1] - cb[1]).abs() + (ca[2] - cb[2]).abs()
            })
            .sum::<f32>()
            / sa.len() as f32;
        assert!(
            after < before * 0.02,
            "expected >98% seam delta reduction, before={before:.4}, after={after:.4}"
        );
    }

    #[test]
    fn three_and_four_camera_chains_balance_without_global_drift() {
        // 3-camera chain: exposures -0.10, 0.00, +0.10 around base.
        let base01 = synthetic_yuv_series(96, 2);
        let base12 = synthetic_yuv_series(96, 3);
        let s0_01 = shift_samples(&base01, [1.0; 3], [-0.10, 0.0, 0.0]);
        let s1_01 = shift_samples(&base01, [1.0; 3], [0.00, 0.0, 0.0]);
        let s1_12 = shift_samples(&base12, [1.0; 3], [0.00, 0.0, 0.0]);
        let s2_12 = shift_samples(&base12, [1.0; 3], [0.10, 0.0, 0.0]);

        let mut solver3 = ColorMatchSolver::new(3);
        assert!(solver3.update_from_pairs(&[(0, 1, &s0_01, &s1_01), (1, 2, &s1_12, &s2_12)]));
        let off3: Vec<f32> = (0..3).map(|i| solver3.transform(i).offset[0]).collect();
        assert!((off3[0] - 0.10).abs() < 1e-3, "off3={off3:?}");
        assert!(off3[1].abs() < 1e-3, "off3={off3:?}");
        assert!((off3[2] + 0.10).abs() < 1e-3, "off3={off3:?}");
        assert!(
            off3.iter().sum::<f32>().abs() < 1e-3,
            "global drift: {off3:?}"
        );

        // 4-camera chain with both gain and offset shifts: zero mean exposure drift.
        let base23 = synthetic_yuv_series(96, 4);
        let c0 = shift_samples(&base01, [0.85, 1.0, 1.0], [-0.04, 0.0, 0.0]);
        let c1a = shift_samples(&base01, [0.95, 1.0, 1.0], [0.00, 0.0, 0.0]);
        let c1b = shift_samples(&base12, [0.95, 1.0, 1.0], [0.00, 0.0, 0.0]);
        let c2a = shift_samples(&base12, [1.05, 1.0, 1.0], [0.02, 0.0, 0.0]);
        let c2b = shift_samples(&base23, [1.05, 1.0, 1.0], [0.02, 0.0, 0.0]);
        let c3 = shift_samples(&base23, [1.15, 1.0, 1.0], [0.06, 0.0, 0.0]);

        let mut solver4 = ColorMatchSolver::new(4);
        assert!(solver4.update_from_pairs(&[
            (0, 1, &c0, &c1a),
            (1, 2, &c1b, &c2a),
            (2, 3, &c2b, &c3),
        ]));
        // Log-gain sum is ~0 (product of scales ~1.0), and every seam matches closely.
        let scale_prod: f32 = (0..4).map(|i| solver4.transform(i).scale[0]).product();
        assert!((scale_prod - 1.0).abs() < 1e-2, "scale_prod={scale_prod}");
        for &(a, b, sa, sb) in &[(0, 1, &c0, &c1a), (1, 2, &c1b, &c2a), (2, 3, &c2b, &c3)] {
            let seam_err: f32 = sa
                .iter()
                .zip(sb.iter())
                .map(|(&xa, &xb)| {
                    (apply_yuv(xa, solver4.transform(a))[0]
                        - apply_yuv(xb, solver4.transform(b))[0])
                        .abs()
                })
                .sum::<f32>()
                / sa.len() as f32;
            assert!(seam_err < 0.005, "pair ({a},{b}) seam_err={seam_err}");
        }
    }

    #[test]
    fn flat_overlap_keeps_unit_scale_and_solves_offset_cleanly() {
        let sa = vec![[0.40, -0.03, 0.02, 1.0]; 64];
        let sb = vec![[0.52, 0.03, -0.02, 1.0]; 64];

        let mut solver = ColorMatchSolver::new(2);
        assert!(solver.update_from_pairs(&[(0, 1, &sa, &sb)]));
        let t0 = solver.transform(0);
        let t1 = solver.transform(1);
        assert_eq!(t0.scale, [1.0, 1.0, 1.0]);
        assert_eq!(t1.scale, [1.0, 1.0, 1.0]);
        assert!((t0.offset[0] - 0.06).abs() < 1e-4);
        assert!((t1.offset[0] + 0.06).abs() < 1e-4);
        assert!((t0.offset[1] - 0.03).abs() < 1e-4);
        assert!((t1.offset[1] + 0.03).abs() < 1e-4);
        assert!((t0.offset[2] + 0.02).abs() < 1e-4);
        assert!((t1.offset[2] - 0.02).abs() < 1e-4);
    }

    #[test]
    fn rejects_clipped_pixels_and_parallax_outliers() {
        let base = synthetic_yuv_series(100, 7);
        let mut sa = shift_samples(&base, [1.0; 3], [0.0; 3]);
        let mut sb = shift_samples(&base, [1.0; 3], [0.10, 0.0, 0.0]);

        // Inject clipped black/white samples (indices 0..10).
        for sample in sa.iter_mut().take(5) {
            *sample = [0.01, 0.0, 0.0, 1.0]; // black clip even if valid bit was set
        }
        for sample in &mut sb[5..10] {
            *sample = [0.99, 0.0, 0.0, 1.0]; // highlight clip
        }
        // Inject 10% rogue parallax/occlusion outliers on camera B (bright white jersey on seam).
        for sample in &mut sb[10..20] {
            *sample = [0.92, -0.25, 0.25, 1.0];
        }

        let mut solver = ColorMatchSolver::new(2);
        assert!(solver.update_from_pairs(&[(0, 1, &sa, &sb)]));
        let t0 = solver.transform(0);
        let t1 = solver.transform(1);
        // Should still recover the true +0.05 / -0.05 midpoint cleanly despite clipped + 10% rogue rays.
        assert!((t0.offset[0] - 0.05).abs() < 0.005, "t0={t0:?}");
        assert!((t1.offset[0] + 0.05).abs() < 0.005, "t1={t1:?}");
        assert!(t0.offset[1].abs() < 0.005 && t0.offset[2].abs() < 0.005);
    }

    #[test]
    fn low_sample_count_holds_previous_correction_without_jump() {
        let base = synthetic_yuv_series(64, 5);
        let sa = shift_samples(&base, [1.0; 3], [0.0; 3]);
        let sb = shift_samples(&base, [1.0; 3], [0.12, 0.0, 0.0]);

        let mut solver = ColorMatchSolver::new(2);
        assert!(solver.update_from_pairs(&[(0, 1, &sa, &sb)]));
        let locked = solver.transforms().to_vec();

        // Feed only 10 valid samples (< MIN_VALID_SAMPLES = 16) with wild mismatch and NaNs.
        let mut tiny_a = vec![[0.50, 0.0, 0.0, 1.0]; 10];
        let mut tiny_b = vec![[0.90, 0.2, -0.2, 1.0]; 10];
        tiny_a.push([f32::NAN, 0.0, 0.0, 1.0]);
        tiny_b.push([0.5, f32::INFINITY, 0.0, 1.0]);

        assert!(!solver.update_from_pairs(&[(0, 1, &tiny_a, &tiny_b)]));
        assert_eq!(solver.transforms(), locked.as_slice());
    }

    #[test]
    fn ema_converges_monotonically_without_overshoot() {
        let base = synthetic_yuv_series(64, 9);
        let sa = shift_samples(&base, [1.0; 3], [0.0; 3]);
        let sb_init = shift_samples(&base, [1.0; 3], [0.0; 3]);
        let sb_step = shift_samples(&base, [1.0; 3], [0.16, 0.0, 0.0]);

        let mut solver = ColorMatchSolver::with_alpha(2, 0.2);
        // Frame 0 warm-start at matched lighting (offset 0).
        assert!(solver.update_from_pairs(&[(0, 1, &sa, &sb_init)]));
        assert!(solver.transform(0).offset[0].abs() < 1e-4);

        // Step change to +0.16 (midpoint target = +0.08 on cam 0).
        let mut prev = solver.transform(0).offset[0];
        for _ in 0..25 {
            assert!(solver.update_from_pairs(&[(0, 1, &sa, &sb_step)]));
            let cur = solver.transform(0).offset[0];
            assert!(
                cur >= prev - 1e-6 && cur <= 0.08 + 1e-4,
                "non-monotonic or overshoot: prev={prev}, cur={cur}"
            );
            prev = cur;
        }
        assert!((prev - 0.08).abs() < 1e-3, "did not converge: {prev}");
    }

    #[test]
    fn gain_shrinks_before_offset_clamping_to_preserve_midpoint_mean() {
        // Equal bright luma means (0.80) with 2x stddev difference (0.03 vs 0.06):
        // unconstrained gain clamping would require offsets of -0.28 / +0.20, and
        // independent offset clamping at +-0.15 would introduce an artificial seam.
        let n = 64usize;
        let sa: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let d = if i % 2 == 0 { 0.03 } else { -0.03 };
                [0.80 + d, 0.0, 0.0, 1.0]
            })
            .collect();
        let sb: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let d = if i % 2 == 0 { 0.06 } else { -0.06 };
                [0.80 + d, 0.0, 0.0, 1.0]
            })
            .collect();

        let mut solver = ColorMatchSolver::new(2);
        assert!(solver.update_from_pairs(&[(0, 1, &sa, &sb)]));
        let t0 = solver.transform(0);
        let t1 = solver.transform(1);
        assert!(t0.offset[0].abs() <= OFFSET_Y_MAX + 1e-5, "t0={t0:?}");
        assert!(t1.offset[0].abs() <= OFFSET_Y_MAX + 1e-5, "t1={t1:?}");
        let corr_mean_a = t0.scale[0] * 0.80 + t0.offset[0];
        let corr_mean_b = t1.scale[0] * 0.80 + t1.offset[0];
        assert!(
            (corr_mean_a - 0.80).abs() < 1e-3 && (corr_mean_b - 0.80).abs() < 1e-3,
            "means diverged: a={corr_mean_a}, b={corr_mean_b}, t0={t0:?}, t1={t1:?}"
        );

        // Three-camera case where both t=0 (pure offset) and t=1 (full gain) violate
        // +-0.15 offset bounds, while an intermediate t in (0, 1) matches all 3 means
        // at 0.56 cleanly within bounds.
        let make_cam = |mu: f32, sd: f32| -> Vec<[f32; 4]> {
            (0..n)
                .map(|i| {
                    let d = if i % 2 == 0 { sd } else { -sd };
                    [mu + d, 0.0, 0.0, 1.0]
                })
                .collect()
        };
        let c0 = make_cam(0.35, 0.03);
        let c1 = make_cam(0.68, 0.075);
        let c2 = make_cam(0.65, 0.0405);
        let mut solver3 = ColorMatchSolver::new(3);
        assert!(solver3.update_from_pairs(&[(0, 1, &c0, &c1), (1, 2, &c1, &c2)]));
        let mus = [0.35f32, 0.68, 0.65];
        for (i, &mu) in mus.iter().enumerate() {
            let ti = solver3.transform(i);
            assert!(ti.offset[0].abs() <= OFFSET_Y_MAX + 1e-5, "cam {i}: {ti:?}");
            let corr = ti.scale[0] * mu + ti.offset[0];
            assert!(
                (corr - 0.56).abs() < 5e-3,
                "cam {i} corrected mean {corr} diverged from 0.56: {ti:?}"
            );
        }
    }

    #[test]
    fn uncorrelated_variance_mismatch_keeps_unit_scale() {
        // Equal mean luma (0.50), different per-camera standard deviations (0.04 vs 0.08),
        // and orthogonal/uncorrelated fluctuations (`cov == 0`): std-ratio would invent a
        // 2x contrast swing and clip bright highlights; paired OLS keeps scale at 1.0 with
        // zero offset.
        let n = 64usize;
        let sa: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let d = if (i / 2) % 2 == 0 { 0.04 } else { -0.04 };
                [0.50 + d, 0.0, 0.0, 1.0]
            })
            .collect();
        let sb: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let d = if i % 2 == 0 { 0.08 } else { -0.08 };
                [0.50 + d, 0.0, 0.0, 1.0]
            })
            .collect();

        let mut solver = ColorMatchSolver::new(2);
        assert!(solver.update_from_pairs(&[(0, 1, &sa, &sb)]));
        let t0 = solver.transform(0);
        let t1 = solver.transform(1);
        assert!(
            (t0.scale[0] - 1.0).abs() < 1e-4 && (t1.scale[0] - 1.0).abs() < 1e-4,
            "uncorrelated variance should not drive gain: t0={t0:?}, t1={t1:?}"
        );
        assert!(
            t0.offset[0].abs() < 1e-4 && t1.offset[0].abs() < 1e-4,
            "equal means should keep zero offset: t0={t0:?}, t1={t1:?}"
        );
    }

    #[test]
    fn three_camera_chain_continuous_across_zero_covariance() {
        // 3-camera chain A-B-C where A-B has a clean 1.5x gain ratio and B-C crosses
        // zero covariance (`r` from -0.01 to 0.0 to +0.01). Graph connectivity must stay
        // invariant so camera scales do not jump discontinuously across `cov == 0`.
        let n = 64usize;
        let ab_a: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let t = (i as f32 / (n - 1) as f32) - 0.5;
                [0.45 + 0.16 * t, 0.0, 0.0, 1.0]
            })
            .collect();
        let ab_b: Vec<[f32; 4]> = ab_a
            .iter()
            .map(|p| [0.45 + 1.5 * (p[0] - 0.45), 0.0, 0.0, 1.0])
            .collect();

        let solve_for_bc_corr = |corr_mix: f32| -> [f32; 3] {
            let bc_b: Vec<[f32; 4]> = (0..n)
                .map(|i| {
                    let u = if (i / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    [0.50 + 0.04 * u, 0.0, 0.0, 1.0]
                })
                .collect();
            let bc_c: Vec<[f32; 4]> = (0..n)
                .map(|i| {
                    let u = if (i / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    let v = if i % 2 == 0 { 1.0 } else { -1.0 };
                    [0.50 + 0.08 * (corr_mix * u + v), 0.0, 0.0, 1.0]
                })
                .collect();
            let mut solver = ColorMatchSolver::new(3);
            assert!(solver.update_from_pairs(&[(0, 1, &ab_a, &ab_b), (1, 2, &bc_b, &bc_c)]));
            [
                solver.transform(0).scale[0],
                solver.transform(1).scale[0],
                solver.transform(2).scale[0],
            ]
        };

        let s_neg = solve_for_bc_corr(-0.01);
        let s_zero = solve_for_bc_corr(0.0);
        let s_pos = solve_for_bc_corr(0.01);
        for cam in 0..3 {
            assert!(
                (s_neg[cam] - s_zero[cam]).abs() < 1e-4,
                "cam {cam} jumped between neg and zero cov: {s_neg:?} vs {s_zero:?}"
            );
            assert!(
                (s_pos[cam] - s_zero[cam]).abs() < 1e-3,
                "cam {cam} jumped across zero cov: {s_zero:?} vs {s_pos:?}"
            );
        }
        // A-B still preserves the 1.5x ratio while B and C agree when B-C is uncorrelated.
        assert!(
            ((s_zero[0] / s_zero[1]) - 1.5).abs() < 1e-3,
            "A/B scale ratio should recover 1.5: {s_zero:?}"
        );
        assert!(
            (s_zero[1] - s_zero[2]).abs() < 1e-4,
            "uncorrelated B-C should keep matching scale: {s_zero:?}"
        );
    }
}
