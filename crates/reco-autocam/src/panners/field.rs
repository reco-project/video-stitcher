//! Field-aware panner. Two framing modes share one motion pipeline:
//! [`FramingMode::Action`] follows the densest player cluster (broadcast
//! style), [`FramingMode::FrameAll`] keeps every player in frame.
//!
//! # Pipeline (per `decide` call)
//!
//! 1. Take the current-frame players from `world.players` (the provider
//!    self-filters by class; `Lost` entities are dropped before
//!    clustering).
//! 2. Resolve the look-at center per [`FramingMode`]:
//!    - **Action** - select the cluster per [`ClusterMode`] (density
//!      peak by default, trimmed mean as fallback), then a (optionally
//!      confidence-weighted) mean + EMA. Edge-push and pitch-bias lean
//!      the aim into the direction of play; an optional ball blend pulls
//!      toward `world.ball`.
//!    - **FrameAll** - the EMA-smoothed geometric midpoint of every
//!      player's bounding box; no trim, no weighting, no biases.
//! 3. Lookahead lead, velocity-clamped chase, and soft dead-zone move
//!    the aim toward that center (mode-agnostic).
//! 4. Dynamic FOV: Action sizes from cluster spread + distance/edge/
//!    velocity biases (widened to keep the ball framed); FrameAll sizes
//!    to the bounding-box extent plus a margin. Both EMA-smoothed.
//!
//! # Logging
//!
//! Following reco's explicit-decision principle: every behavior
//! branch (ball blend vs cluster-only, cluster lost, NaN rejection)
//! emits a log line so an operator can reconstruct the camera's
//! decisions from the log alone.

#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
use reco_core::detect::panner::{PanContext, Panner};
#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
use reco_core::detect::tracker::{TrackState, TrackedEntity, WorldState};
#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
use reco_core::geometry::WorldPose;
use serde::{Deserialize, Serialize};

#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
const LOG_INTERVAL: u64 = 30;

/// How the panner chooses what to frame each frame.
///
/// The two modes share all of the motion machinery (velocity-clamped
/// chase, dead-zone, lookahead lead, pose smoothing); they differ only
/// in *where* the camera aims and *how wide* it zooms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FramingMode {
    /// Follow the action: the trimmed, (optionally) confidence-weighted
    /// player cluster, with edge-push, pitch-bias, ball blending, and
    /// the dynamic FOV biases. The broadcast-style default.
    #[default]
    Action,
    /// Keep every player in frame: aim at the geometric midpoint of the
    /// players' bounding box and size the FOV to the box extent plus a
    /// margin. No trim, no confidence weighting, no FOV biases, no ball
    /// blend - the "show the whole team" mode (frisbee, training, etc.).
    FrameAll,
}

/// How [`FramingMode::Action`] selects the player cluster to aim at.
///
/// Both feed the same downstream `mean(core)` aim and `spread(core)`
/// FOV; they differ only in *which* players form `core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClusterMode {
    /// Keep the `keep_fraction` of players closest to the *global* mean.
    /// Simple, but the mean is dragged by a far group, so this can drop
    /// near players and keep a distant block - biased toward the far
    /// side. Kept for comparison / fallback.
    TrimmedMean,
    /// Center on the densest concentration of players (the point with the
    /// most neighbors within `cluster_bandwidth_rad`), then keep that
    /// group. A far group cannot drag the selection, so the aim sits on a
    /// real cluster and the FOV tightens onto it. Collapses to the same
    /// result as `TrimmedMean` for a single tight group.
    #[default]
    Density,
}

/// All tunable parameters for the field panner.
///
/// Safe defaults are tuned for football (soccer) at 30fps. Override
/// individual fields for other sports or frame rates. `#[serde(default)]`
/// means a config file may specify only the knobs it wants to change;
/// the rest fall back to [`Default`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FieldPannerConfig {
    /// How the action cluster is selected - see [`ClusterMode`]. Default
    /// [`ClusterMode::Density`]; set `trimmed_mean` to fall back.
    pub cluster_mode: ClusterMode,
    /// Neighborhood radius (radians) for [`ClusterMode::Density`]: the
    /// densest player wins, and every player within this radius of it
    /// forms the cluster. Larger pulls in more of a spread formation;
    /// smaller isolates a tighter core. Ignored by `TrimmedMean`.
    pub cluster_bandwidth_rad: f32,
    /// Fraction of players to keep when computing the cluster centroid
    /// under [`ClusterMode::TrimmedMean`], in `(0, 1]`. The farthest
    /// `1 - keep_fraction` are trimmed as outliers; `0.8` follows the
    /// densest 80%. Ignored by `Density`.
    pub keep_fraction: f32,
    /// Minimum players for a valid cluster. Below this the panner has no
    /// cluster and holds (or follows the ball alone).
    pub min_cluster: usize,
    /// Pushes the aim outward from the cluster centroid by this fraction of
    /// its yaw, biasing toward the touchline the action sits on. `0.0` = aim
    /// dead-center on the cluster.
    pub edge_push: f32,
    /// EMA factor in `(0, 1]` for the dynamic FOV: the zoom eases toward its
    /// target by this fraction per frame. Smaller = smoother (laggier) zoom.
    pub fov_alpha: f32,
    /// Pitch (radians) treated as "near" for the distance→FOV bias ramp.
    pub pitch_near: f32,
    /// Pitch (radians) treated as "far" for the distance→FOV bias ramp;
    /// play higher in frame (farther up the pitch) interpolates toward
    /// [`distance_bias_max`](Self::distance_bias_max).
    pub pitch_far: f32,
    /// Max FOV bias (degrees) applied at the far pitch. Negative tightens
    /// the zoom on distant play (so far players stay large enough).
    pub distance_bias_max: f32,
    /// Max FOV bias (degrees) from how far off-center (in yaw) the aim is;
    /// widens slightly near the panorama edges.
    pub edge_bias_max: f32,
    /// Tightest allowed FOV (degrees) - the zoomed-in bound.
    pub fov_tight: f32,
    /// Widest allowed FOV (degrees) - the zoomed-out bound. Set
    /// `fov_tight == fov_wide` to pin the zoom to a constant.
    pub fov_wide: f32,
    /// FOV (degrees) the panner starts at before it has a cluster to size.
    pub fov_default: f32,
    /// EMA factor in `(0, 1]` for the cluster centroid - smooths the aim
    /// target frame-to-frame. Smaller = steadier (laggier) follow.
    pub cluster_alpha: f32,
    /// Max pan/tilt speed (radians per second), converted to a per-frame
    /// clamp using the source fps. The hard ceiling on how fast the camera
    /// can swing.
    pub max_velocity_rad_per_sec: f32,
    /// EMA factor in `(0, 1]` for the chase velocity - smooths acceleration
    /// so the camera eases into and out of moves.
    pub velocity_alpha: f32,
    /// Constant pitch offset (radians) added to the cluster centroid, e.g.
    /// to frame slightly above the players' feet.
    pub pitch_bias: f32,
    /// Per-frame multiplier that bleeds off ball presence when the ball
    /// is not near the cluster. Closer to `1.0` holds the ball's pull
    /// longer after it disappears; smaller releases faster. Too slow and
    /// the camera lingers on an empty goal after a stray ball detection.
    pub ball_presence_decay: f32,
    /// Per-frame ramp-up of ball presence while the ball is near the
    /// cluster, the counterpart to [`ball_presence_decay`](Self::ball_presence_decay).
    /// Larger snaps the ball blend in faster.
    pub ball_presence_attack: f32,
    /// Max FOV widening (degrees) driven by camera velocity, so fast pans
    /// zoom out to give the action room.
    pub velocity_fov_bias_max: f32,
    /// Extra margin (degrees) kept around the ball when widening the FOV to
    /// hold it in frame.
    pub ball_frame_margin_deg: f32,
    /// Max panorama distance (radians) the ball may be from the player
    /// cluster centroid and still blend into the aim. Beyond this the
    /// ball is treated as off-the-action (a stray detection or the far
    /// goal) and ignored, so it cannot drag the camera off the play.
    pub ball_max_dist_from_cluster: f32,
    /// Blend weight of the ball vs the player cluster in
    /// [`FramingMode::Action`], in `[0, 1]`. The effective pull is
    /// `ball_weight * ball_presence`, so the ball only tugs the aim while
    /// present and near. Forced to `1.0` in ball-only tracking mode.
    pub ball_weight: f32,
    /// When lookahead is active, the base chase runs this many times
    /// more reactive (looser velocity clamp and faster velocity EMA). A value of 1.0 preserves the base response.
    pub lookahead_reactivity: f32,
    /// Lookahead lead gain: the fraction of the predicted action
    /// displacement (mean of the future window minus the current
    /// target) added to the aim, so the camera moves *ahead* of the
    /// play. `0.0` = no lead. Only applies when future frames exist.
    pub lead_gain: f32,
    /// EMA factor for the lead, in `(0, 1]`. The lead is a *trend*, so
    /// it must be smoothed - otherwise per-frame centroid noise makes
    /// the aim wobble left-right. Smaller = smoother (and laggier) lead.
    pub lead_alpha: f32,
    /// Soft radial dead-zone (radians): the camera holds when the target
    /// is within this distance of the current aim, and larger errors are
    /// shrunk by it - removes residual micro-wobble on near-static play.
    /// Viable because lookahead absorbs the latency a dead-zone adds.
    /// `0.0` = off.
    pub dead_zone_rad: f32,
    /// Framing mode: follow the action ([`FramingMode::Action`], default)
    /// or keep every player in frame ([`FramingMode::FrameAll`]).
    pub framing: FramingMode,
    /// Whether the [`FramingMode::Action`] centroid weights players by
    /// detection confidence. `true` (default) lets high-confidence
    /// players anchor the aim; `false` is a pure geometric mean of the
    /// kept players. Ignored in [`FramingMode::FrameAll`], whose midpoint
    /// is geometric by construction.
    pub confidence_weighted: bool,
    /// Extra padding (degrees, each side) added to the player bounding
    /// box in [`FramingMode::FrameAll`] so players near the edge are not
    /// clipped at the viewport boundary.
    pub frame_all_margin_deg: f32,
    /// Horizontal-only panning: hold the tilt at [`locked_pitch_rad`] and
    /// pan in yaw alone, keeping a fixed height. Composes with either
    /// framing mode. `false` (default) lets pitch track the action.
    ///
    /// (Zoom-range lock needs no flag: set `fov_tight == fov_wide` to pin
    /// the FOV to a constant.)
    ///
    /// [`locked_pitch_rad`]: Self::locked_pitch_rad
    pub lock_pitch: bool,
    /// Tilt held when [`lock_pitch`](Self::lock_pitch) is set, in radians
    /// (panorama frame; `0.0` = level). Ignored otherwise.
    pub locked_pitch_rad: f32,
}

impl Default for FieldPannerConfig {
    fn default() -> Self {
        Self {
            cluster_mode: ClusterMode::Density,
            cluster_bandwidth_rad: 0.30,
            keep_fraction: 0.8,
            min_cluster: 2,
            edge_push: 0.15,
            fov_alpha: 0.01,
            pitch_near: -0.05,
            pitch_far: 0.20,
            distance_bias_max: -12.0,
            edge_bias_max: 4.0,
            fov_tight: 22.0,
            fov_wide: 58.0,
            fov_default: 40.0,
            cluster_alpha: 0.012,
            max_velocity_rad_per_sec: 0.18,
            velocity_alpha: 0.06,
            pitch_bias: 0.05,
            ball_presence_decay: 0.90,
            ball_presence_attack: 0.15,
            velocity_fov_bias_max: 10.0,
            ball_frame_margin_deg: 3.0,
            ball_max_dist_from_cluster: 0.5,
            ball_weight: 0.5,
            lookahead_reactivity: 2.5,
            lead_gain: 1.3,
            lead_alpha: 0.1,
            dead_zone_rad: 0.20,
            framing: FramingMode::Action,
            confidence_weighted: true,
            frame_all_margin_deg: 8.0,
            lock_pitch: false,
            locked_pitch_rad: 0.0,
        }
    }
}

/// Names accepted by [`FieldPannerConfig::from_preset_name`].
pub const PRESET_NAMES: &[&str] = &["broadcast", "action", "frame_all"];

impl FieldPannerConfig {
    /// Calm, anticipatory broadcast framing - the validated default.
    pub(crate) fn broadcast() -> Self {
        Self {
            ball_weight: 0.20,
            ..Self::default()
        }
    }

    /// Tighter, more reactive follow for highlight-style energy.
    fn action() -> Self {
        Self {
            dead_zone_rad: 0.12,
            fov_tight: 20.0,
            fov_wide: 48.0,
            fov_default: 34.0,
            lookahead_reactivity: 3.0,
            ball_weight: 0.35,
            edge_push: 0.20,
            ..Self::default()
        }
    }

    /// Keep every player in frame (team framing).
    fn frame_all() -> Self {
        Self {
            framing: FramingMode::FrameAll,
            confidence_weighted: false,
            frame_all_margin_deg: 10.0,
            fov_wide: 70.0,
            ball_weight: 0.0,
            ..Self::default()
        }
    }

    /// Resolve a [`PRESET_NAMES`] entry to its config (case-insensitive).
    pub fn from_preset_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "broadcast" => Some(Self::broadcast()),
            "action" => Some(Self::action()),
            "frame_all" => Some(Self::frame_all()),
            _ => None,
        }
    }

    /// Clamp every field to its valid range, returning a corrected copy.
    #[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
    #[must_use]
    fn sanitized(mut self) -> Self {
        let before = self.clone();
        let defaults = Self::default();
        let finite_or = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };

        // FOV range: ordered and strictly positive.
        let raw_tight = finite_or(self.fov_tight, defaults.fov_tight);
        let raw_wide = finite_or(self.fov_wide, defaults.fov_wide);
        let lo = raw_tight.min(raw_wide).max(1.0);
        let hi = raw_tight.max(raw_wide).max(lo);
        self.fov_tight = lo;
        self.fov_wide = hi;
        self.fov_default = finite_or(self.fov_default, defaults.fov_default).clamp(lo, hi);
        // Weights / fractions.
        self.ball_weight = finite_or(self.ball_weight, defaults.ball_weight).clamp(0.0, 1.0);
        self.keep_fraction = finite_or(self.keep_fraction, defaults.keep_fraction).clamp(0.01, 1.0);
        self.min_cluster = self.min_cluster.max(1);
        // Non-negative radii/speeds; EMA factors in (0, 1]; reactivity is >= 1x.
        self.cluster_bandwidth_rad =
            finite_or(self.cluster_bandwidth_rad, defaults.cluster_bandwidth_rad).max(1e-3);
        self.dead_zone_rad = finite_or(self.dead_zone_rad, defaults.dead_zone_rad).max(0.0);
        self.ball_max_dist_from_cluster = finite_or(
            self.ball_max_dist_from_cluster,
            defaults.ball_max_dist_from_cluster,
        )
        .max(0.0);
        self.max_velocity_rad_per_sec = finite_or(
            self.max_velocity_rad_per_sec,
            defaults.max_velocity_rad_per_sec,
        )
        .max(0.0);
        self.lead_gain = finite_or(self.lead_gain, defaults.lead_gain).max(0.0);
        self.lead_alpha = finite_or(self.lead_alpha, defaults.lead_alpha).clamp(1e-3, 1.0);
        self.cluster_alpha = finite_or(self.cluster_alpha, defaults.cluster_alpha).clamp(1e-3, 1.0);
        self.fov_alpha = finite_or(self.fov_alpha, defaults.fov_alpha).clamp(1e-3, 1.0);
        self.velocity_alpha =
            finite_or(self.velocity_alpha, defaults.velocity_alpha).clamp(1e-3, 1.0);
        self.lookahead_reactivity =
            finite_or(self.lookahead_reactivity, defaults.lookahead_reactivity).clamp(1.0, 10.0);
        self.ball_presence_decay =
            finite_or(self.ball_presence_decay, defaults.ball_presence_decay).clamp(0.0, 1.0);
        self.ball_presence_attack =
            finite_or(self.ball_presence_attack, defaults.ball_presence_attack).clamp(0.0, 1.0);
        // Remaining float biases/margins: reject NaN/Inf back to defaults.
        self.edge_push = finite_or(self.edge_push, defaults.edge_push);
        self.pitch_near = finite_or(self.pitch_near, defaults.pitch_near);
        self.pitch_far = finite_or(self.pitch_far, defaults.pitch_far);
        self.distance_bias_max = finite_or(self.distance_bias_max, defaults.distance_bias_max);
        self.edge_bias_max = finite_or(self.edge_bias_max, defaults.edge_bias_max);
        self.pitch_bias = finite_or(self.pitch_bias, defaults.pitch_bias);
        self.velocity_fov_bias_max =
            finite_or(self.velocity_fov_bias_max, defaults.velocity_fov_bias_max);
        self.ball_frame_margin_deg =
            finite_or(self.ball_frame_margin_deg, defaults.ball_frame_margin_deg);
        self.frame_all_margin_deg =
            finite_or(self.frame_all_margin_deg, defaults.frame_all_margin_deg);
        self.locked_pitch_rad = finite_or(self.locked_pitch_rad, defaults.locked_pitch_rad);
        if self != before {
            log::warn!(
                "FieldPannerConfig: clamped out-of-range values to valid ranges \
                 (e.g. fov_tight<=fov_wide, weights in [0,1], reactivity in [1,10])"
            );
        }
        self
    }
}

/// Intermediate cluster descriptor produced by the pipeline.
#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
struct Cluster {
    yaw: f32,
    pitch: f32,
    spread: f32,
    count: usize,
}

/// Field-aware panner that follows the densest group of tracked
/// players, with optional ball blending and dynamic FOV.
#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
pub(crate) struct FieldPanner {
    config: FieldPannerConfig,
    yaw: f32,
    pitch: f32,
    current_fov: f32,
    ema_yaw: f32,
    ema_pitch: f32,
    ema_initialized: bool,
    velocity_yaw: f32,
    velocity_pitch: f32,
    max_velocity: f32,
    ball_presence: f32,
    last_ball_yaw: f32,
    last_ball_pitch: f32,
    /// EMA-smoothed lookahead lead offset (rad), kept across frames so
    /// the lead tracks the action's trend rather than per-frame noise.
    lead_yaw: f32,
    lead_pitch: f32,
    frame_index: u64,
    /// Latched true the first frame a non-empty lookahead buffer is
    /// seen, so the reactive damping profile stays stable through the
    /// drain tail (where the future window shrinks back to empty).
    lookahead_active: bool,
    last_debug: Option<FieldPannerDebug>,
}

#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
struct FieldPannerDebug {
    cluster_yaw: f32,
    cluster_pitch: f32,
    cluster_spread: f32,
    n_players: u32,
    ball_near_cluster: bool,
    ball_presence: f32,
    effective_ball_weight: f32,
    target_yaw: f32,
    target_pitch: f32,
    fov_target: f32,
}

#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
impl FieldPanner {
    pub(crate) fn with_config(fps: f32, config: FieldPannerConfig) -> Self {
        let fps = if fps.is_finite() {
            fps.clamp(1.0, 1000.0)
        } else {
            30.0
        };
        let config = config.sanitized();
        let current_fov = config.fov_default;
        let max_velocity = (config.max_velocity_rad_per_sec / fps).max(0.0);
        Self {
            config,
            yaw: 0.0,
            pitch: 0.0,
            current_fov,
            ema_yaw: 0.0,
            ema_pitch: 0.0,
            ema_initialized: false,
            velocity_yaw: 0.0,
            velocity_pitch: 0.0,
            max_velocity,
            ball_presence: 0.0,
            last_ball_yaw: 0.0,
            last_ball_pitch: 0.0,
            lead_yaw: 0.0,
            lead_pitch: 0.0,
            frame_index: 0,
            lookahead_active: false,
            last_debug: None,
        }
    }

    /// Confidence-weighted (or geometric when `confidence_weighted` is off) mean.
    fn weighted_mean(&self, points: &[(f32, f32, f32)]) -> Option<(f32, f32)> {
        let mut sum_yaw = 0.0_f32;
        let mut sum_pitch = 0.0_f32;
        let mut total_w = 0.0_f32;
        for &(yaw, pitch, conf) in points {
            let w = if self.config.confidence_weighted {
                conf
            } else {
                1.0
            };
            sum_yaw += yaw * w;
            sum_pitch += pitch * w;
            total_w += w;
        }
        if total_w <= 0.0 {
            return None;
        }
        let cy = sum_yaw / total_w;
        let cp = sum_pitch / total_w;
        (cy.is_finite() && cp.is_finite()).then_some((cy, cp))
    }

    /// Convert live tracked players to `(yaw, pitch, confidence)`
    /// tuples for the clustering pipeline.
    fn to_points(&self, players: &[TrackedEntity]) -> Vec<(f32, f32, f32)> {
        players
            .iter()
            .filter(|p| !matches!(p.state, TrackState::Lost))
            .map(|p| (p.yaw, p.pitch, p.confidence))
            .collect()
    }

    /// Trimmed robust centroid: keep the densest `keep_fraction` of
    /// the players, drop the rest as outliers (goalkeeper, subs).
    fn cluster_and_trim(&self, points: &[(f32, f32, f32)]) -> Vec<(f32, f32, f32)> {
        if points.len() < self.config.min_cluster {
            return Vec::new();
        }
        let Some((cy, cp)) = self.weighted_mean(points) else {
            return Vec::new();
        };

        // Keep the closest `keep_fraction` of players, but never fewer
        // than `min_cluster`.
        let keep_count = ((points.len() as f32 * self.config.keep_fraction).round() as usize)
            .clamp(self.config.min_cluster, points.len());

        let dist_sq = |&(y, p, _): &(f32, f32, f32)| (y - cy).powi(2) + (p - cp).powi(2);
        let mut sorted = points.to_vec();
        sorted.sort_by(|a, b| {
            dist_sq(a)
                .partial_cmp(&dist_sq(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        sorted.truncate(keep_count);
        sorted
    }

    /// Density-based cluster selection: pick the densest concentration of
    /// players - the one with the most neighbors within
    /// `cluster_bandwidth_rad` - and return that group.
    ///
    /// Unlike [`cluster_and_trim`](Self::cluster_and_trim), the reference
    /// is a local density peak, not the global mean, so a distant group
    /// cannot drag the selection (and cannot make nearer players look
    /// like the outliers). For a single tight group every player is its
    /// own neighbor and the result matches the trimmed mean.
    fn densest_cluster(&self, points: &[(f32, f32, f32)]) -> Vec<(f32, f32, f32)> {
        if points.len() < self.config.min_cluster {
            return Vec::new();
        }
        let bw = self.config.cluster_bandwidth_rad.max(1e-3);
        let bw_sq = bw * bw;
        let within = |a: &(f32, f32, f32), b: &(f32, f32, f32)| {
            (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2) <= bw_sq
        };
        // Greedy density peak: O(n^2) over the ~tens of players per frame.
        let center = points
            .iter()
            .filter(|c| c.0.is_finite() && c.1.is_finite())
            .max_by_key(|c| points.iter().filter(|p| within(c, p)).count());
        let Some(center) = center.copied() else {
            return Vec::new();
        };
        let core: Vec<(f32, f32, f32)> = points
            .iter()
            .filter(|p| within(&center, p))
            .copied()
            .collect();
        if core.len() < self.config.min_cluster {
            return Vec::new();
        }
        core
    }

    /// Select the player cluster `core` per the configured
    /// [`ClusterMode`]. Shared by the aim path and the lookahead-lead
    /// estimator so they never disagree on which players are the cluster.
    fn select_core(&self, points: &[(f32, f32, f32)]) -> Vec<(f32, f32, f32)> {
        match self.config.cluster_mode {
            ClusterMode::TrimmedMean => self.cluster_and_trim(points),
            ClusterMode::Density => self.densest_cluster(points),
        }
    }

    /// Cluster centroid (confidence-weighted unless the config opts out)
    /// followed by EMA smoothing.
    fn smooth_centroid(&mut self, core: &[(f32, f32, f32)]) -> (f32, f32) {
        let Some((raw_yaw, raw_pitch)) = self.weighted_mean(core) else {
            return (self.ema_yaw, self.ema_pitch);
        };
        self.ema_step(raw_yaw, raw_pitch)
    }

    /// Advance the centroid EMA toward a raw `(yaw, pitch)` and return
    /// the smoothed value. Shared by the action centroid and the
    /// frame-all bounding-box midpoint.
    ///
    /// First-stage EMA: smooths step changes in the raw center into
    /// ramps. The output pose EMA in the run loop then smooths the ramps
    /// further, naturally bounding acceleration - two cascaded EMAs give
    /// a second-order filter with smooth accel/decel.
    fn ema_step(&mut self, raw_yaw: f32, raw_pitch: f32) -> (f32, f32) {
        if !raw_yaw.is_finite() || !raw_pitch.is_finite() {
            return (self.ema_yaw, self.ema_pitch);
        }
        if !self.ema_initialized {
            self.ema_yaw = raw_yaw;
            self.ema_pitch = raw_pitch;
            self.ema_initialized = true;
        } else {
            let alpha = f64::from(self.config.cluster_alpha);
            let next_yaw = (f64::from(self.ema_yaw)
                + alpha * (f64::from(raw_yaw) - f64::from(self.ema_yaw)))
                as f32;
            let next_pitch = (f64::from(self.ema_pitch)
                + alpha * (f64::from(raw_pitch) - f64::from(self.ema_pitch)))
                as f32;
            if next_yaw.is_finite() && next_pitch.is_finite() {
                self.ema_yaw = next_yaw;
                self.ema_pitch = next_pitch;
            }
        }
        (self.ema_yaw, self.ema_pitch)
    }

    fn compute_cluster(&mut self, players: &[TrackedEntity]) -> Option<Cluster> {
        let points = self.to_points(players);
        match self.config.framing {
            FramingMode::Action => self.cluster_action(&points),
            FramingMode::FrameAll => self.cluster_frame_all(&points),
        }
    }

    /// Action framing: trimmed, (optionally) confidence-weighted cluster
    /// centroid; `spread` is the max radial distance of a kept player, so
    /// the FOV path frames the cluster tightly.
    fn cluster_action(&mut self, points: &[(f32, f32, f32)]) -> Option<Cluster> {
        let core = self.select_core(points);
        if core.is_empty() {
            return None;
        }
        let (centroid_yaw, centroid_pitch) = self.smooth_centroid(&core);
        let spread = core
            .iter()
            .map(|&(y, p, _)| (y - centroid_yaw).hypot(p - centroid_pitch))
            .fold(0.0_f32, f32::max);
        Some(Cluster {
            yaw: centroid_yaw,
            pitch: centroid_pitch,
            spread,
            count: core.len(),
        })
    }

    /// Frame-all framing: aim at the geometric midpoint of every player's
    /// bounding box (EMA-smoothed so a new extreme player does not snap
    /// the camera), and report `spread` as the larger half-extent so the
    /// FOV path widens to contain the whole box. No trim, no confidence
    /// weighting - every player counts equally.
    fn cluster_frame_all(&mut self, points: &[(f32, f32, f32)]) -> Option<Cluster> {
        if points.len() < self.config.min_cluster {
            return None;
        }
        let (cy, cp, half_yaw, half_pitch) = bbox(points)?;
        let (yaw, pitch) = self.ema_step(cy, cp);
        // The viewport FOV is the horizontal angle, so the yaw extent
        // usually dominates; keep the larger half-extent so a tall, narrow
        // formation is not clipped vertically either.
        let spread = half_yaw.max(half_pitch);
        Some(Cluster {
            yaw,
            pitch,
            spread,
            count: points.len(),
        })
    }

    /// Instantaneous look-at target from a world state, with no
    /// smoothing or internal state, else the live ball, else None. Used
    /// to estimate where the action is heading for the lookahead lead, so
    /// it must mirror the framing the real target uses: the action
    /// centroid (edge-pushed, pitch-biased) or the frame-all bbox
    /// midpoint.
    fn raw_target(&self, world: &WorldState) -> Option<(f32, f32)> {
        let points = self.to_points(&world.players);
        match self.config.framing {
            FramingMode::Action => {
                let core = self.select_core(&points);
                if let Some((cy, cp)) = self.weighted_mean(&core) {
                    return Some((
                        cy * (1.0 + self.config.edge_push),
                        cp + self.config.pitch_bias,
                    ));
                }
            }
            FramingMode::FrameAll => {
                if points.len() >= self.config.min_cluster
                    && let Some((cy, cp, _, _)) = bbox(&points)
                {
                    return Some((cy, cp));
                }
            }
        }
        world
            .ball
            .as_ref()
            .filter(|b| !matches!(b.state, TrackState::Lost))
            .map(|b| (b.yaw, b.pitch))
    }
}

/// Axis-aligned bounding box of the finite points: returns
/// `(center_yaw, center_pitch, half_yaw_extent, half_pitch_extent)`,
/// or `None` if no point has finite coordinates.
#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
fn bbox(points: &[(f32, f32, f32)]) -> Option<(f32, f32, f32, f32)> {
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_p, mut max_p) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(y, p, _) in points {
        if !y.is_finite() || !p.is_finite() {
            continue;
        }
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    if min_y.is_finite() && max_y.is_finite() {
        Some((
            0.5 * (min_y + max_y),
            0.5 * (min_p + max_p),
            0.5 * (max_y - min_y),
            0.5 * (max_p - min_p),
        ))
    } else {
        None
    }
}

#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
impl FieldPanner {
    /// Dynamic FOV: player spread + distance + edge + velocity biases,
    /// then widened if needed to keep the ball in frame.
    ///
    /// In [`FramingMode::FrameAll`] the biases are bypassed entirely: the
    /// FOV is just the player bounding-box extent (`2 * spread`) plus the
    /// configured margin, so every player stays framed regardless of
    /// distance or velocity.
    fn target_fov(&self, spread: f32, pitch: f32, velocity_mag: f32) -> f32 {
        if self.config.framing == FramingMode::FrameAll {
            let extent_deg = (2.0 * spread).to_degrees();
            return (extent_deg + 2.0 * self.config.frame_all_margin_deg)
                .clamp(self.config.fov_tight, self.config.fov_wide);
        }

        let spread_deg = spread.to_degrees();
        let fov_from_spread = (2.0 * spread_deg).max(self.config.fov_tight);

        let pitch_span = self.config.pitch_far - self.config.pitch_near;
        let t_dist = if pitch_span.abs() > 1e-6 {
            ((pitch - self.config.pitch_near) / pitch_span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let distance_bias = t_dist * self.config.distance_bias_max;

        let edge_bias = (self.yaw.abs() * 5.0).min(self.config.edge_bias_max);

        let vel_ratio = if self.max_velocity > 0.0 {
            (velocity_mag / self.max_velocity).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let velocity_bias = vel_ratio * self.config.velocity_fov_bias_max;

        let mut fov = fov_from_spread + distance_bias + edge_bias + velocity_bias;

        if self.ball_presence > 0.01 {
            let ball_offset = (self.last_ball_yaw - self.yaw)
                .hypot(self.last_ball_pitch - self.pitch)
                .to_degrees();
            let needed = (ball_offset + self.config.ball_frame_margin_deg) * 2.0;
            fov = fov.max(needed);
        }

        fov.clamp(self.config.fov_tight, self.config.fov_wide)
    }
}

#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
impl Panner for FieldPanner {
    fn decide(&mut self, world: &WorldState, ctx: &PanContext<'_>) -> WorldPose {
        // No buffer: empty future, so the reactive (non-lookahead)
        // damping profile and no lead.
        self.decide_with_lookahead(world, &[], ctx)
    }

    fn decide_with_lookahead(
        &mut self,
        world: &WorldState,
        future: &[WorldState],
        _ctx: &PanContext<'_>,
    ) -> WorldPose {
        reco_core::profile_scope!("field_panner_decide");

        // Once a non-empty lookahead buffer is seen, stay in the
        // reactive damping profile (latched, so the drain tail does not
        // snap back to over-damped).
        self.lookahead_active |= !future.is_empty();
        let reactivity = if self.lookahead_active {
            self.config.lookahead_reactivity.max(1.0)
        } else {
            1.0
        };

        self.frame_index = self.frame_index.wrapping_add(1);
        let cluster = self.compute_cluster(&world.players);

        let ball_detected = self.config.ball_weight > 0.0
            && world.ball.as_ref().is_some_and(|b| {
                !matches!(b.state, TrackState::Lost) && b.yaw.is_finite() && b.pitch.is_finite()
            });

        let ball_near_cluster = ball_detected
            && cluster.as_ref().is_some_and(|c| {
                let b = world.ball.as_ref().unwrap();
                let dist = (b.yaw - c.yaw).hypot(b.pitch - c.pitch);
                dist < self.config.ball_max_dist_from_cluster
            });

        if ball_near_cluster {
            let b = world.ball.as_ref().unwrap();
            self.last_ball_yaw = b.yaw;
            self.last_ball_pitch = b.pitch;
            self.ball_presence += self.config.ball_presence_attack * (1.0 - self.ball_presence);
        } else {
            self.ball_presence *= self.config.ball_presence_decay;
        }
        self.ball_presence = self.ball_presence.clamp(0.0, 1.0);

        // Resolve where to look: the player cluster (optionally
        // ball-blended) when we have one, else the ball alone, else
        // hold. Ball-only follow lets FieldPanner serve ball-centric
        // sports and ball-only detectors without a separate panner -
        // the player cluster simply isn't available to size the FOV.
        let mut cluster_target: Option<(f32, f32, f32)> = None; // (target_yaw, target_pitch, effective_ball_weight)
        let mut target = if let Some(ref c) = cluster {
            match self.config.framing {
                FramingMode::Action => {
                    let mut target_yaw = c.yaw * (1.0 + self.config.edge_push);
                    let mut target_pitch = c.pitch + self.config.pitch_bias;

                    let effective_w = self.config.ball_weight * self.ball_presence;
                    if effective_w > 0.001 {
                        target_yaw =
                            target_yaw * (1.0 - effective_w) + self.last_ball_yaw * effective_w;
                        target_pitch =
                            target_pitch * (1.0 - effective_w) + self.last_ball_pitch * effective_w;
                    }
                    cluster_target = Some((target_yaw, target_pitch, effective_w));
                    Some((target_yaw, target_pitch))
                }
                // Frame-all aims at the raw bbox midpoint: no edge-push,
                // no pitch-bias, no ball blend - just frame the team.
                FramingMode::FrameAll => {
                    cluster_target = Some((c.yaw, c.pitch, 0.0));
                    Some((c.yaw, c.pitch))
                }
            }
        } else if ball_detected {
            // No player cluster: follow the ball directly.
            let b = world.ball.as_ref().unwrap();
            Some((b.yaw, b.pitch))
        } else {
            None
        };

        // Lookahead lead: aim toward where the action is heading. The
        // lead is the displacement from the current target to the MEAN
        // of the future window (averaging kills per-frame centroid
        // noise), then EMA-smoothed across frames so it tracks the
        // trend rather than jitter - a noisy lead makes the camera
        // wobble left-right. This is the only consumer of the future
        // world-states, and the reason the camera moves ahead of play.
        if !future.is_empty()
            && let Some((ty, tp)) = target
            && let Some((cur_y, cur_p)) = self.raw_target(world)
            && cur_y.is_finite()
            && cur_p.is_finite()
        {
            let mut sum_y = 0.0_f64;
            let mut sum_p = 0.0_f64;
            let mut n = 0u32;
            for w in future {
                if let Some((y, p)) = self.raw_target(w)
                    && y.is_finite()
                    && p.is_finite()
                {
                    sum_y += f64::from(y);
                    sum_p += f64::from(p);
                    n += 1;
                }
            }
            if n > 0 {
                let g = f64::from(self.config.lead_gain);
                let raw_lead_y = (sum_y / f64::from(n) - f64::from(cur_y)) * g;
                let raw_lead_p = (sum_p / f64::from(n) - f64::from(cur_p)) * g;
                let a = f64::from(self.config.lead_alpha);
                let next_lead_y =
                    (f64::from(self.lead_yaw) + a * (raw_lead_y - f64::from(self.lead_yaw))) as f32;
                let next_lead_p = (f64::from(self.lead_pitch)
                    + a * (raw_lead_p - f64::from(self.lead_pitch)))
                    as f32;
                if next_lead_y.is_finite() && next_lead_p.is_finite() {
                    self.lead_yaw = next_lead_y;
                    self.lead_pitch = next_lead_p;
                    let led_y = ty + self.lead_yaw;
                    let led_p = tp + self.lead_pitch;
                    if led_y.is_finite() && led_p.is_finite() {
                        target = Some((led_y, led_p));
                    }
                }
            }
        }

        // Horizontal-only: pin the tilt so the camera pans in yaw alone.
        // Applied after the lead/blend so nothing can reintroduce pitch
        // motion downstream.
        if self.config.lock_pitch
            && let Some((ty, _)) = target
        {
            target = Some((ty, self.config.locked_pitch_rad));
        }

        // Velocity-clamped chase toward the resolved target (shared by
        // the cluster and ball-only paths). When lookahead is active the
        // clamp and EMA use the configured lookahead reactivity.
        if let Some((target_yaw, target_pitch)) = target
            && target_yaw.is_finite()
            && target_pitch.is_finite()
        {
            let max_v = (self.max_velocity * reactivity).max(0.0);
            let v_alpha = (self.config.velocity_alpha * reactivity).clamp(0.0, 1.0);
            let mut err_yaw = (f64::from(target_yaw) - f64::from(self.yaw))
                .clamp(f64::from(f32::MIN), f64::from(f32::MAX))
                as f32;
            let mut err_pitch = (f64::from(target_pitch) - f64::from(self.pitch))
                .clamp(f64::from(f32::MIN), f64::from(f32::MAX))
                as f32;

            // Soft radial dead-zone: hold for sub-threshold moves, and
            // shrink larger errors by the threshold so the camera eases
            // in/out instead of a hard hold-then-jump.
            let dz = self.config.dead_zone_rad;
            if dz > 0.0 {
                let mag = err_yaw.hypot(err_pitch);
                if mag.is_finite() && mag > 1e-6 {
                    let scale = (mag - dz).max(0.0) / mag;
                    err_yaw *= scale;
                    err_pitch *= scale;
                }
            }

            if max_v.is_finite() && err_yaw.is_finite() && err_pitch.is_finite() {
                let desired_yaw = err_yaw.clamp(-max_v, max_v);
                let desired_pitch = err_pitch.clamp(-max_v, max_v);

                let next_vy = self.velocity_yaw + v_alpha * (desired_yaw - self.velocity_yaw);
                let next_vp = self.velocity_pitch + v_alpha * (desired_pitch - self.velocity_pitch);
                let next_yaw = self.yaw + next_vy;
                let next_pitch = self.pitch + next_vp;
                if next_vy.is_finite()
                    && next_vp.is_finite()
                    && next_yaw.is_finite()
                    && next_pitch.is_finite()
                {
                    self.velocity_yaw = next_vy;
                    self.velocity_pitch = next_vp;
                    self.yaw = next_yaw;
                    self.pitch = next_pitch;
                }
            }
        }

        // Dynamic FOV needs the cluster spread; a ball-only target has
        // none, so the FOV holds at its current value.
        if let Some(ref c) = cluster {
            let vel_mag = self.velocity_yaw.hypot(self.velocity_pitch);
            let target_fov = self.target_fov(c.spread, c.pitch, vel_mag);
            if target_fov.is_finite() {
                self.current_fov += self.config.fov_alpha * (target_fov - self.current_fov);
            } else {
                log::warn!(
                    "FieldPanner: non-finite FOV target ({target_fov}) from \
                     spread={} pitch={}; keeping current_fov={}",
                    c.spread,
                    c.pitch,
                    self.current_fov,
                );
            }

            let (target_yaw, target_pitch, effective_w) =
                cluster_target.unwrap_or((c.yaw, c.pitch, 0.0));
            self.last_debug = Some(FieldPannerDebug {
                cluster_yaw: c.yaw,
                cluster_pitch: c.pitch,
                cluster_spread: c.spread,
                n_players: c.count as u32,
                ball_near_cluster,
                ball_presence: self.ball_presence,
                effective_ball_weight: effective_w,
                target_yaw,
                target_pitch,
                fov_target: target_fov,
            });
        } else {
            self.last_debug = None;
            if target.is_none() {
                log::trace!(
                    "FieldPanner: no cluster and no ball this frame (players={}, min={})",
                    world.players.len(),
                    self.config.min_cluster
                );
            }
        }

        if self.frame_index.is_multiple_of(LOG_INTERVAL) {
            // mode makes the cluster->ball-only fallback visible (the camera
            // abandons player framing to chase the ball alone); lead/lock
            // surface the otherwise-invisible lookahead and pitch-lock state.
            let mode = if cluster.is_some() {
                "cluster"
            } else if ball_detected {
                "ball-only"
            } else {
                "hold"
            };
            log::debug!(
                "FieldPanner frame {}: mode={mode} yaw={:.4} pitch={:.4} fov={:.1} \
                 players={} spread={:.3} world_players={} ball_blend={} \
                 lead=({:.4},{:.4}) lock_pitch={}",
                self.frame_index,
                self.yaw,
                self.pitch,
                self.current_fov,
                cluster.as_ref().map_or(0, |c| c.count),
                cluster.as_ref().map_or(0.0, |c| c.spread),
                world.players.len(),
                self.ball_presence > 0.001,
                self.lead_yaw,
                self.lead_pitch,
                self.config.lock_pitch,
            );
        }

        WorldPose {
            yaw: self.yaw,
            pitch: self.pitch,
            fov_degrees: self.current_fov,
        }
    }

    fn reset(&mut self) {
        let Self {
            config,
            yaw,
            pitch,
            current_fov,
            ema_yaw,
            ema_pitch,
            ema_initialized,
            velocity_yaw,
            velocity_pitch,
            max_velocity: _,
            ball_presence,
            last_ball_yaw,
            last_ball_pitch,
            lead_yaw,
            lead_pitch,
            frame_index,
            lookahead_active,
            last_debug,
        } = self;
        *yaw = 0.0;
        *pitch = 0.0;
        *current_fov = config.fov_default;
        *ema_yaw = 0.0;
        *ema_pitch = 0.0;
        *ema_initialized = false;
        *velocity_yaw = 0.0;
        *velocity_pitch = 0.0;
        *ball_presence = 0.0;
        *last_ball_yaw = 0.0;
        *last_ball_pitch = 0.0;
        *lead_yaw = 0.0;
        *lead_pitch = 0.0;
        *frame_index = 0;
        *lookahead_active = false;
        *last_debug = None;
    }

    fn debug_event(
        &self,
        frame_index: u64,
    ) -> Option<reco_core::detect::pipeline_event::PipelineEvent> {
        let d = self.last_debug.as_ref()?;
        Some(
            reco_core::detect::pipeline_event::PipelineEvent::PannerDebug {
                frame_index,
                cluster_yaw: d.cluster_yaw,
                cluster_pitch: d.cluster_pitch,
                cluster_spread: d.cluster_spread,
                n_players: d.n_players,
                ball_near_cluster: d.ball_near_cluster,
                ball_presence: d.ball_presence,
                effective_ball_weight: d.effective_ball_weight,
                target_yaw: d.target_yaw,
                target_pitch: d.target_pitch,
                fov_target: d.fov_target,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_camera_observations_stop_influencing_field_targets() {
        use reco_core::Session;
        use reco_core::detect::detector::{
            ChromaPlanes, Detection, Detector, DetectorError, DetectorFrame, YuvView,
        };
        use reco_core::render::viewport::ViewportSize;
        use reco_core::stitch::{CpuExecutor, Executor};

        struct Scripted;
        impl Detector for Scripted {
            fn name(&self) -> &'static str {
                "scripted"
            }
            fn detect(
                &mut self,
                camera: usize,
                frame: &DetectorFrame<'_>,
            ) -> Result<Vec<Detection>, DetectorError> {
                let DetectorFrame::Yuv(frame) = frame else {
                    unreachable!()
                };
                match frame.y[0] {
                    0 => Ok(vec![]),
                    1 => Ok(vec![Detection {
                        camera,
                        class_id: 1,
                        confidence: 0.9,
                        center_x: 0.5,
                        center_y: 0.5,
                        width: 0.1,
                        height: 0.1,
                    }]),
                    2 => Err(DetectorError::InferenceFailed("injected".into())),
                    _ => Err(DetectorError::UnsupportedFrameKind),
                }
            }
        }
        let submit = |core: &mut Session, values: [u8; 2]| {
            let frames: Vec<_> = values
                .iter()
                .enumerate()
                .map(|(camera, value)| {
                    (
                        camera,
                        DetectorFrame::Yuv(YuvView {
                            y: std::slice::from_ref(value),
                            chroma: ChromaPlanes::Yuv420p {
                                u: &[128],
                                v: &[128],
                            },
                            width: 1,
                            height: 1,
                        }),
                    )
                })
                .collect();
            let result = core.run_detection_frames(&frames, &[]);
            if values.contains(&3) {
                assert!(matches!(
                    result,
                    Err(reco_core::session::SessionError::Config(_))
                ));
            } else {
                result.unwrap();
            }
        };
        let panner = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                framing: FramingMode::FrameAll,
                min_cluster: 1,
                ..Default::default()
            },
        );
        for failed in [0, 1] {
            for failure in [2, 3] {
                let executor = CpuExecutor::new(
                    cal(),
                    ViewportSize {
                        width: 16,
                        height: 16,
                    },
                    vec![(64, 64); 2],
                    false,
                )
                .unwrap();
                let mut core = Session::with_executor(Executor::Cpu(Box::new(executor)));
                core.set_detector(Box::new(Scripted));
                core.set_player_tracker(Box::new(crate::trackers::ClassProvider::new(1)));
                submit(&mut core, [1, 1]);
                let measured = core.update_trackers(0, 0.0);
                assert_eq!(measured.players.len(), 2);
                let target = panner.raw_target(&measured);
                assert!(target.is_some());
                // No inference is not a failed inference: scheduled gaps retain context.
                for tick in 1..=5 {
                    let held = core.update_trackers(tick, tick as f64 * 33.3);
                    assert!(held.players.iter().all(|p| p.state == TrackState::Coasting));
                    assert_eq!(panner.raw_target(&held), target);
                }
                let mut values = [1, 1];
                values[failed] = failure;
                submit(&mut core, values);
                let partial = core.update_trackers(6, 200.0);
                assert_eq!(partial.players.len(), 1);
                assert_eq!(partial.players[0].origin, 1 - failed);
                assert_eq!(
                    panner.raw_target(&partial),
                    Some((partial.players[0].yaw, partial.players[0].pitch))
                );
                values[1 - failed] = 0;
                for tick in 7..10_007 {
                    submit(&mut core, values);
                    let world = core.update_trackers(tick, tick as f64 * 33.3);
                    assert!(world.players.is_empty());
                    assert_eq!(panner.raw_target(&world), None);
                }
                submit(&mut core, [1, 1]);
                let recovered = core.update_trackers(10_007, 333_566.0);
                assert_eq!(recovered.players.len(), 2);
                assert!(
                    recovered
                        .players
                        .iter()
                        .all(|p| p.state == TrackState::Tracking)
                );
                assert_eq!(panner.raw_target(&recovered), target);
            }
        }
    }

    #[test]
    fn sanitized_orders_inverted_fov_and_no_panic() {
        // An inverted FOV range used to panic f32::clamp in target_fov.
        let cfg = FieldPannerConfig {
            fov_tight: 60.0,
            fov_wide: 30.0,
            ball_weight: 1.5,
            lookahead_reactivity: 100.0,
            keep_fraction: -0.2,
            ..Default::default()
        }
        .sanitized();
        assert!(cfg.fov_tight <= cfg.fov_wide, "FOV range must be ordered");
        assert_eq!(cfg.fov_tight, 30.0);
        assert_eq!(cfg.fov_wide, 60.0);
        assert!((0.0..=1.0).contains(&cfg.ball_weight));
        assert!((1.0..=10.0).contains(&cfg.lookahead_reactivity));
        assert!(cfg.keep_fraction > 0.0);

        // The panner must build and decide without panicking on what was
        // an inverted range (drives target_fov via a non-empty world).
        let cal = cal();
        let mut panner = FieldPanner::with_config(30.0, cfg);
        let w = WorldState {
            ball: None,
            players: vec![player(0.30, 0.0, 1), player(0.36, 0.0, 2)],
        };
        let _ = panner.decide(&w, &ctx(0, &cal));
    }

    #[test]
    fn presets_resolve_and_differ() {
        assert!(FieldPannerConfig::from_preset_name("broadcast").is_some());
        assert!(FieldPannerConfig::from_preset_name("ACTION").is_some());
        assert!(FieldPannerConfig::from_preset_name("nope").is_none());

        let b = FieldPannerConfig::broadcast();
        let a = FieldPannerConfig::action();
        let f = FieldPannerConfig::frame_all();

        assert_eq!(f.framing, FramingMode::FrameAll);
        assert!(!f.confidence_weighted);
        assert!(a.dead_zone_rad < b.dead_zone_rad);
        assert!(a.fov_wide < b.fov_wide);
        assert!(a.lookahead_reactivity > b.lookahead_reactivity);

        // Every preset must already be in valid ranges.
        for name in PRESET_NAMES {
            let c = FieldPannerConfig::from_preset_name(name).unwrap();
            assert_eq!(c.clone(), c.sanitized());
        }
    }

    fn player(yaw: f32, pitch: f32, id: u64) -> TrackedEntity {
        player_conf(yaw, pitch, id, 0.9)
    }

    fn player_conf(yaw: f32, pitch: f32, id: u64, confidence: f32) -> TrackedEntity {
        TrackedEntity {
            id,
            class_id: 0,
            yaw,
            pitch,
            confidence,
            state: TrackState::Tracking,
            age_frames: 5,
            origin: 0,
        }
    }

    fn ball(yaw: f32, pitch: f32) -> TrackedEntity {
        TrackedEntity {
            id: 0,
            class_id: 32,
            yaw,
            pitch,
            confidence: 0.8,
            state: TrackState::Tracking,
            age_frames: 1,
            origin: 0,
        }
    }

    fn cal() -> reco_core::calibration::Calibration {
        use reco_core::calibration::{Calibration, Framing, Lens};
        use reco_core::projection::CameraRig;
        let cam = || Lens::fisheye(1920, 1080, 900.0, 900.0, 960.0, 540.0, [0.0; 4]);
        Calibration::new(
            vec![cam(), cam()],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        )
    }

    fn ctx<'a>(frame_index: u64, cal: &'a reco_core::calibration::Calibration) -> PanContext<'a> {
        PanContext {
            frame_index,
            timestamp_ms: frame_index as f64 * (1000.0 / 30.0),
            previous_pose: WorldPose::default(),
            calibration: cal,
        }
    }

    fn run(
        p: &mut FieldPanner,
        w: &WorldState,
        cal: &reco_core::calibration::Calibration,
        frames: u64,
    ) -> WorldPose {
        let mut out = p.decide(w, &ctx(0, cal));
        for i in 1..frames {
            out = p.decide(w, &ctx(i, cal));
        }
        out
    }

    fn tight_world() -> WorldState {
        WorldState {
            ball: None,
            players: vec![
                player(0.28, 0.0, 1),
                player(0.32, 0.0, 2),
                player(0.36, 0.0, 3),
                player(0.40, 0.0, 4),
                player(0.44, 0.0, 5),
            ],
        }
    }

    #[test]
    fn follows_player_centroid() {
        let mut p = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                dead_zone_rad: 0.0,
                ..Default::default()
            },
        );
        let out = run(&mut p, &tight_world(), &cal(), 200);
        // Mean 0.36 with 15% edge push -> ~0.414.
        assert!(
            (out.yaw - 0.414).abs() < 0.03,
            "expected ~0.414, got {}",
            out.yaw
        );
    }

    #[test]
    fn no_cluster_holds_position() {
        let mut p = FieldPanner::with_config(30.0, FieldPannerConfig::default());
        let cal = cal();
        p.yaw = 0.3;
        p.pitch = 0.05;
        let out = p.decide(&WorldState::default(), &ctx(0, &cal));
        assert!((out.yaw - 0.3).abs() < 1e-6);
        assert!((out.pitch - 0.05).abs() < 1e-6);
    }

    #[test]
    fn trimmed_mean_trims_outliers_and_respects_min_cluster() {
        let p = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                keep_fraction: 0.6,
                ..Default::default()
            },
        );
        let kept = p.cluster_and_trim(&[
            (0.30, 0.0, 1.0),
            (0.32, 0.0, 1.0),
            (0.34, 0.0, 1.0),
            (1.50, 0.0, 1.0),
            (1.60, 0.0, 1.0),
        ]);
        assert_eq!(kept.len(), 3, "keep 0.6 of 5 = 3");
        assert!(
            kept.iter().all(|&(y, _, _)| y < 0.5),
            "outliers dropped: {kept:?}"
        );

        let floored = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                keep_fraction: 0.01,
                min_cluster: 2,
                ..Default::default()
            },
        );
        let kept = floored.cluster_and_trim(&[
            (0.00, 0.0, 1.0),
            (0.10, 0.0, 1.0),
            (0.20, 0.0, 1.0),
            (5.00, 0.0, 1.0),
        ]);
        assert_eq!(kept.len(), 2, "min_cluster floors the keep count");
    }

    #[test]
    fn ball_only_follows_ball_without_cluster() {
        let mut p = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                dead_zone_rad: 0.0,
                ..Default::default()
            },
        );
        let w = WorldState {
            ball: Some(ball(0.5, 0.1)),
            players: vec![],
        };
        let out = run(&mut p, &w, &cal(), 300);
        assert!((out.yaw - 0.5).abs() < 0.05, "got {}", out.yaw);
        assert!((out.pitch - 0.1).abs() < 0.05, "got {}", out.pitch);
    }

    #[test]
    fn lookahead_lead_aims_ahead_of_current() {
        let cal = cal();
        let cur = WorldState {
            ball: None,
            players: vec![
                player(-0.02, 0.0, 1),
                player(0.02, 0.0, 2),
                player(0.0, 0.0, 3),
            ],
        };
        let fut = WorldState {
            ball: None,
            players: vec![
                player(0.48, 0.0, 1),
                player(0.52, 0.0, 2),
                player(0.50, 0.0, 3),
            ],
        };
        let cfg = FieldPannerConfig {
            lookahead_reactivity: 1.0,
            lead_gain: 1.0,
            dead_zone_rad: 0.0,
            ..Default::default()
        };
        let mut no_lead = FieldPanner::with_config(30.0, cfg.clone());
        let mut with_lead = FieldPanner::with_config(30.0, cfg);
        let mut out_no = no_lead.decide(&cur, &ctx(0, &cal));
        let mut out_la =
            with_lead.decide_with_lookahead(&cur, std::slice::from_ref(&fut), &ctx(0, &cal));
        for i in 1..20 {
            out_no = no_lead.decide(&cur, &ctx(i, &cal));
            out_la =
                with_lead.decide_with_lookahead(&cur, std::slice::from_ref(&fut), &ctx(i, &cal));
        }
        assert!(
            out_la.yaw > out_no.yaw,
            "lead should push aim toward future cluster: no-lead {} vs lead {}",
            out_no.yaw,
            out_la.yaw
        );
    }

    #[test]
    fn ball_blend_pulls_toward_ball() {
        let mut p = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                ball_weight: 0.3,
                ..Default::default()
            },
        );
        let mut w = tight_world();
        w.ball = Some(ball(0.80, 0.0));
        let out = run(&mut p, &w, &cal(), 200);
        assert!(out.yaw > 0.414, "ball should pull yaw up, got {}", out.yaw);
        assert!(out.yaw < 0.80, "ball should not dominate, got {}", out.yaw);
    }

    #[test]
    fn ball_lost_ignored_in_blend() {
        let mut p = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                dead_zone_rad: 0.0,
                ball_weight: 0.3,
                ..Default::default()
            },
        );
        let mut w = tight_world();
        let mut lost = ball(0.80, 0.0);
        lost.state = TrackState::Lost;
        w.ball = Some(lost);
        let out = run(&mut p, &w, &cal(), 200);
        assert!(
            (out.yaw - 0.414).abs() < 0.03,
            "lost ball must not pull, got {}",
            out.yaw
        );
    }

    #[test]
    fn lost_players_excluded() {
        let p = FieldPanner::with_config(30.0, FieldPannerConfig::default());
        let mut lost_a = player(2.0, 0.0, 98);
        lost_a.state = TrackState::Lost;
        let mut lost_b = player(2.0, 0.0, 99);
        lost_b.state = TrackState::Lost;
        let live_and_lost = vec![player(0.30, 0.0, 1), lost_a, lost_b];
        assert_eq!(p.to_points(&live_and_lost).len(), 1);
        assert_eq!(
            p.raw_target(&WorldState {
                ball: None,
                players: vec![lost_a, lost_b],
            }),
            None
        );
    }

    #[test]
    fn action_fov_responds_to_spread_and_distance() {
        let defaults = FieldPannerConfig::default();
        let p = FieldPanner::with_config(30.0, defaults.clone());
        assert!(p.target_fov(0.05, 0.0, 0.0) < p.target_fov(0.40, 0.0, 0.0));
        assert!(
            p.target_fov(0.20, defaults.pitch_far, 0.0)
                < p.target_fov(0.20, defaults.pitch_near, 0.0)
        );
    }

    #[test]
    fn nan_players_do_not_latch_pose_or_fov() {
        let mut p = FieldPanner::with_config(30.0, FieldPannerConfig::default());
        let cal = cal();
        p.yaw = 0.3;
        p.pitch = 0.05;
        let baseline_fov = p.current_fov;
        let w = WorldState {
            ball: None,
            players: (0..5).map(|i| player(f32::NAN, f32::NAN, i)).collect(),
        };
        p.decide(&w, &ctx(0, &cal));
        assert!(p.yaw.is_finite() && (p.yaw - 0.3).abs() < 1e-6);
        assert!(p.pitch.is_finite() && (p.pitch - 0.05).abs() < 1e-6);
        assert!(p.current_fov.is_finite() && (p.current_fov - baseline_fov).abs() < 1e-6);
    }

    fn frame_all_config() -> FieldPannerConfig {
        FieldPannerConfig {
            framing: FramingMode::FrameAll,
            dead_zone_rad: 0.0,
            ..Default::default()
        }
    }

    #[test]
    fn frame_all_aims_at_bbox_midpoint_not_mean() {
        let mut p = FieldPanner::with_config(30.0, frame_all_config());
        let w = WorldState {
            ball: None,
            players: vec![
                player(0.0, 0.0, 1),
                player(0.1, 0.0, 2),
                player(0.5, 0.0, 3),
            ],
        };
        let out = run(&mut p, &w, &cal(), 400);
        assert!(
            (out.yaw - 0.25).abs() < 0.02,
            "frame-all should aim at bbox midpoint 0.25, got {}",
            out.yaw
        );
    }

    #[test]
    fn frame_all_fov_grows_with_player_extent() {
        let p = FieldPanner::with_config(30.0, frame_all_config());
        assert!(p.target_fov(0.05, 0.0, 0.0) < p.target_fov(0.30, 0.0, 0.0));
        let half: f32 = 0.20;
        let got = p.target_fov(half, 0.0, 0.0);
        let needed = (2.0 * half).to_degrees() + 2.0 * p.config.frame_all_margin_deg;
        assert!(
            got >= needed - 1e-3 || (got - p.config.fov_wide).abs() < 1e-3,
            "frame-all FOV {got} must cover extent+margin {needed} (or clamp to fov_wide)"
        );
    }

    #[test]
    fn confidence_weighting_can_be_disabled() {
        let cal = cal();
        let w = WorldState {
            ball: None,
            players: vec![
                player_conf(0.0, 0.0, 1, 0.2),
                player_conf(0.4, 0.0, 2, 0.95),
            ],
        };
        let base = FieldPannerConfig {
            cluster_mode: ClusterMode::TrimmedMean,
            keep_fraction: 1.0,
            dead_zone_rad: 0.0,
            ball_weight: 0.0,
            ..Default::default()
        };
        let mut weighted = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                confidence_weighted: true,
                ..base.clone()
            },
        );
        let mut unweighted = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                confidence_weighted: false,
                ..base
            },
        );
        let ow = run(&mut weighted, &w, &cal, 400);
        let ou = run(&mut unweighted, &w, &cal, 400);
        assert!(
            ow.yaw > ou.yaw,
            "confidence weighting should pull toward confident player: weighted {} vs unweighted {}",
            ow.yaw,
            ou.yaw
        );
    }

    #[test]
    fn lock_pitch_holds_tilt_but_pans_yaw() {
        let mut p = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                lock_pitch: true,
                locked_pitch_rad: 0.0,
                dead_zone_rad: 0.0,
                ball_weight: 0.0,
                ..Default::default()
            },
        );
        let w = WorldState {
            ball: None,
            players: vec![
                player(0.30, 0.2, 1),
                player(0.34, 0.2, 2),
                player(0.38, 0.2, 3),
            ],
        };
        let out = run(&mut p, &w, &cal(), 400);
        assert!(out.pitch.abs() < 1e-3, "got {}", out.pitch);
        assert!(out.yaw > 0.2, "got {}", out.yaw);
    }

    fn bimodal_points() -> Vec<(f32, f32, f32)> {
        vec![
            (-0.05, 0.0, 1.0),
            (-0.02, 0.0, 1.0),
            (0.00, 0.0, 1.0),
            (0.03, 0.0, 1.0),
            (0.05, 0.0, 1.0),
            (0.02, 0.0, 1.0),
            (1.35, 0.0, 1.0),
            (1.40, 0.0, 1.0),
            (1.45, 0.0, 1.0),
        ]
    }

    #[test]
    fn density_selects_dominant_group_and_keeps_tight_group_whole() {
        let p = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                cluster_mode: ClusterMode::Density,
                cluster_bandwidth_rad: 0.35,
                ..Default::default()
            },
        );
        let core = p.densest_cluster(&bimodal_points());
        assert_eq!(core.len(), 6, "keeps the 6-player near group, got {core:?}");
        assert!(
            core.iter().all(|&(y, _, _)| y < 0.5),
            "far block excluded: {core:?}"
        );

        let tight: Vec<(f32, f32, f32)> =
            (0..5).map(|i| (0.28 + 0.04 * i as f32, 0.0, 1.0)).collect();
        assert_eq!(p.densest_cluster(&tight).len(), 5);
    }

    #[test]
    fn density_default_aims_at_dominant_group() {
        let w = WorldState {
            ball: None,
            players: bimodal_points()
                .iter()
                .enumerate()
                .map(|(i, &(y, pt, _))| player(y, pt, i as u64))
                .collect(),
        };
        let mut p = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                ball_weight: 0.0,
                dead_zone_rad: 0.0,
                ..Default::default()
            },
        );
        let out = run(&mut p, &w, &cal(), 300);
        assert!(
            out.yaw.abs() < 0.15,
            "density should aim at dominant near group (~0.0), got {}",
            out.yaw
        );
    }

    #[test]
    fn reset_restores_initial_state_and_preserves_config() {
        let cfg = FieldPannerConfig {
            dead_zone_rad: 0.0,
            ball_weight: 0.5,
            fov_default: 42.0,
            ..Default::default()
        };
        let cal = cal();
        let mut p = FieldPanner::with_config(30.0, cfg.clone());
        let active_world = WorldState {
            ball: Some(ball(0.45, 0.12)),
            players: vec![player(0.40, 0.10, 1), player(0.48, 0.10, 2)],
        };
        let future_world = WorldState {
            ball: Some(ball(0.75, 0.15)),
            players: vec![player(0.70, 0.15, 1), player(0.78, 0.15, 2)],
        };
        for i in 0..40 {
            let _ = p.decide_with_lookahead(
                &active_world,
                std::slice::from_ref(&future_world),
                &ctx(i, &cal),
            );
        }
        assert!(p.debug_event(40).is_some());
        assert!(p.yaw.abs() > 0.05);
        assert!(p.ball_presence > 0.5);
        assert!(p.lookahead_active);

        p.reset();
        assert!(p.debug_event(0).is_none());

        // Post-reset output must match a freshly constructed panner with the same config.
        let mut fresh = FieldPanner::with_config(30.0, cfg);
        let empty = WorldState::default();
        assert_eq!(
            p.decide(&empty, &ctx(0, &cal)),
            fresh.decide(&empty, &ctx(0, &cal))
        );

        let new_world = WorldState {
            ball: None,
            players: vec![player(-0.5, -0.05, 1), player(-0.46, -0.05, 2)],
        };
        for i in 1..10 {
            assert_eq!(
                p.decide(&new_world, &ctx(i, &cal)),
                fresh.decide(&new_world, &ctx(i, &cal)),
                "mismatch at frame {i}"
            );
        }
    }

    #[test]
    fn mid_game_calibration_hotswap_resets_autocam_and_reacquires_under_new_geometry() {
        use crate::roi_filter::{RoiAnchor, RoiFilter};
        use crate::trackers::{BallTracker, ClassProvider};
        use reco_core::Session;
        use reco_core::calibration::FieldCorners;
        use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
        use reco_core::detect::pipeline_event::{PipelineEvent, PipelineEventSink};
        use reco_core::projection::SourcePoint;
        use reco_core::render::viewport::ViewportSize;
        use reco_core::source::{FrameSet, Yuv420pData};
        use reco_core::stitch::{CpuExecutor, Executor};
        use std::sync::{Arc, Mutex};

        struct BothCameraDetector;
        impl Detector for BothCameraDetector {
            fn name(&self) -> &'static str {
                "both-camera"
            }
            fn detect(
                &mut self,
                camera: usize,
                _: &DetectorFrame<'_>,
            ) -> Result<Vec<Detection>, DetectorError> {
                Ok(vec![
                    // Player (class 0) and ball (class 32) at each camera center.
                    Detection {
                        camera,
                        class_id: 0,
                        confidence: 0.9,
                        center_x: 0.5,
                        center_y: 0.5,
                        width: 0.08,
                        height: 0.12,
                    },
                    Detection {
                        camera,
                        class_id: 32,
                        confidence: 0.9,
                        center_x: 0.5,
                        center_y: 0.5,
                        width: 0.04,
                        height: 0.04,
                    },
                ])
            }
        }

        #[derive(Default)]
        struct RecordedEvents {
            worlds: Vec<WorldState>,
            poses: Vec<WorldPose>,
        }
        struct EventRecorder(Arc<Mutex<RecordedEvents>>);
        impl PipelineEventSink for EventRecorder {
            fn emit(&mut self, event: PipelineEvent) {
                let mut rec = self.0.lock().unwrap();
                match event {
                    PipelineEvent::WorldState { players, ball, .. } => {
                        rec.worlds.push(WorldState { ball, players });
                    }
                    PipelineEvent::PanDecision { pose, .. } => rec.poses.push(pose),
                    _ => {}
                }
            }
        }

        let roi_on_camera = |camera: usize| FieldCorners {
            corners: [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
                .map(|position| SourcePoint { camera, position }),
        };
        let mut cal1 = cal();
        cal1.field_corners = Some(roi_on_camera(0));
        cal1.validate().unwrap();

        let (w, h) = (64, 36);
        let executor = CpuExecutor::new(
            cal1.clone(),
            ViewportSize {
                width: w,
                height: h,
            },
            vec![(w, h); 2],
            false,
        )
        .unwrap();
        let mut core = Session::with_executor(Executor::Cpu(Box::new(executor)));
        let events = Arc::new(Mutex::new(RecordedEvents::default()));
        core.set_event_sink(Box::new(EventRecorder(events.clone())));
        core.set_detector(Box::new(BothCameraDetector));
        core.set_detection_filter(Some(Box::new(
            RoiFilter::default().with_class_anchor(0, RoiAnchor::Bottom),
        )));
        // Tight max_jump_rad so an un-reset ball tracker would reject the post-swap target.
        core.set_ball_tracker(Box::new(BallTracker::new(32).with_max_jump_rad(0.1)));
        core.set_player_tracker(Box::new(ClassProvider::new(0)));
        core.set_panner(Box::new(FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                min_cluster: 1,
                dead_zone_rad: 0.0,
                ball_weight: 0.5,
                fov_default: 40.0,
                ..Default::default()
            },
        )));

        let plane = Yuv420pData {
            size: (w, h),
            y: vec![128; (w * h) as usize],
            u: vec![128; (w * h / 4) as usize],
            v: vec![128; (w * h / 4) as usize],
        };
        let frames = FrameSet::Yuv420p(vec![plane.clone().into(), plane.into()]);

        // Phase 1: track camera 0 under cal1 so trackers, panner, ROI cache, and coverage are warm.
        for _ in 0..10 {
            core.submit_frame(&frames, 1.0 / 30.0).unwrap();
        }
        assert!(
            core.last_detections().iter().all(|d| d.camera == 0),
            "cal1 ROI must keep only camera 0 detections"
        );
        let cam0_yaw_before = core.last_detections()[0].position.unwrap().yaw;
        {
            let rec = events.lock().unwrap();
            let last_world = rec.worlds.last().unwrap();
            let last_ball = last_world.ball.expect("ball tracked under cal1");
            assert_eq!(last_ball.origin, 0);
            assert_eq!(last_ball.age_frames, 10);
            assert!(
                rec.poses.last().unwrap().yaw.signum() == cam0_yaw_before.signum(),
                "panner should have moved toward camera 0 before swap"
            );
        }

        // Phase 2: hot-swap mid-game to cal2 with shifted framing and ROI moved to camera 1.
        let mut cal2 = cal1.clone();
        cal2.framing.yaw += 0.35;
        cal2.field_corners = Some(roi_on_camera(1));
        core.update_calibration(cal2).unwrap();
        assert!(core.last_detections().is_empty());

        // On a skipped-detection tick right after swap, trackers emit nothing (no stale coasting)
        // and the panner returns its reset default pose.
        core.set_detection_interval(100);
        core.submit_frame(&frames, 1.0 / 30.0).unwrap();
        {
            let rec = events.lock().unwrap();
            let world = rec.worlds.last().unwrap();
            assert!(world.ball.is_none());
            assert!(world.players.is_empty());
            assert_eq!(
                *rec.poses.last().unwrap(),
                WorldPose {
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_degrees: 40.0,
                }
            );
        }

        // Phase 3: run detection + tracking + panning under cal2.
        core.set_detection_interval(1);
        core.submit_frame(&frames, 1.0 / 30.0).unwrap();
        assert!(
            !core.last_detections().is_empty()
                && core.last_detections().iter().all(|d| d.camera == 1),
            "cal2 ROI must reject camera 0 and accept camera 1 detections"
        );
        let cam1_yaw_after = core.last_detections()[0].position.unwrap().yaw;
        assert!(
            (cam1_yaw_after - cam0_yaw_before).abs() > 0.2,
            "fixture must jump beyond ball tracker's max_jump_rad"
        );
        let rec = events.lock().unwrap();
        let world = rec.worlds.last().unwrap();
        let reacquired_ball = world.ball.expect("ball reacquired immediately after reset");
        assert_eq!(reacquired_ball.origin, 1);
        assert_eq!(reacquired_ball.state, TrackState::Tracking);
        assert_eq!(reacquired_ball.age_frames, 1);
        assert!((reacquired_ball.yaw - cam1_yaw_after).abs() < 1e-6);
        assert_eq!(world.players.len(), 1);
        assert_eq!(world.players[0].origin, 1);
        let pose_after = *rec.poses.last().unwrap();
        assert!(
            pose_after.yaw.abs() > 0.0 && pose_after.yaw.signum() == cam1_yaw_after.signum(),
            "reset panner should chase cal2 target immediately (target={cam1_yaw_after}, got={})",
            pose_after.yaw
        );
    }

    #[test]
    fn field_panner_sanitizes_bad_config_and_survives_extreme_coordinates_without_nan() {
        let cal = cal();

        // Negative, NaN, and Inf config fields plus NaN fps must never panic or produce NaN.
        for (fps, max_vel) in [
            (30.0, -1.0),
            (30.0, f32::NAN),
            (30.0, f32::INFINITY),
            (30.0, 0.0),
            (f32::NAN, 0.18),
            (f32::INFINITY, 0.18),
        ] {
            let cfg = FieldPannerConfig {
                max_velocity_rad_per_sec: max_vel,
                fov_tight: f32::NAN,
                fov_wide: f32::INFINITY,
                fov_default: f32::NAN,
                ball_weight: f32::NAN,
                dead_zone_rad: f32::NAN,
                lead_gain: f32::NAN,
                lead_alpha: f32::NAN,
                cluster_alpha: f32::NAN,
                fov_alpha: f32::NAN,
                velocity_alpha: f32::NAN,
                lookahead_reactivity: f32::NAN,
                pitch_near: 0.1,
                pitch_far: 0.1,
                ..Default::default()
            };
            let mut p = FieldPanner::with_config(fps, cfg);
            let world = WorldState {
                ball: Some(ball(0.4, 0.1)),
                players: vec![player(0.3, 0.05, 1), player(0.35, 0.05, 2)],
            };
            let pose = p.decide_with_lookahead(&world, std::slice::from_ref(&world), &ctx(0, &cal));
            assert!(
                pose.yaw.is_finite() && pose.pitch.is_finite() && pose.fov_degrees.is_finite(),
                "fps={fps}, max_vel={max_vel}: non-finite pose {pose:?}"
            );
        }

        // Extreme finite coordinates with dead-zone and lookahead must not poison pose with NaN.
        let mut p = FieldPanner::with_config(
            30.0,
            FieldPannerConfig {
                min_cluster: 1,
                dead_zone_rad: 0.2,
                ..Default::default()
            },
        );
        let extreme = WorldState {
            ball: Some(ball(f32::MAX, f32::MAX)),
            players: vec![player(0.0, f32::MAX, 1)],
        };
        let pose_extreme =
            p.decide_with_lookahead(&extreme, std::slice::from_ref(&extreme), &ctx(0, &cal));
        assert!(
            pose_extreme.yaw.is_finite()
                && pose_extreme.pitch.is_finite()
                && pose_extreme.fov_degrees.is_finite(),
            "extreme coordinates poisoned pose: {pose_extreme:?}"
        );

        // Subsequent normal frames must stay finite and chase normally.
        let normal = WorldState {
            ball: None,
            players: vec![player(0.5, 0.1, 1)],
        };
        let mut last = pose_extreme;
        for f in 1..20 {
            last = p.decide(&normal, &ctx(f, &cal));
            assert!(
                last.yaw.is_finite() && last.pitch.is_finite() && last.fov_degrees.is_finite(),
                "frame {f} remained poisoned: {last:?}"
            );
        }
        assert!(
            last.yaw > 0.0,
            "panner should chase normal target after extreme input"
        );
    }
}
