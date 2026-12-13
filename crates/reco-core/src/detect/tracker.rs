//! Tracker trait and world-state primitives for AI camera control.

use super::mapped_detection::MappedDetection;
use crate::geometry::CameraIndex;

/// Lifecycle state of a [`TrackedEntity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum TrackState {
    /// Fresh detection accepted this frame.
    Tracking,
    /// No fresh detection; holding the previous estimate.
    Coasting,
    /// Track ended; omitted from [`WorldState`] on subsequent frames.
    Lost,
}

/// A single entity tracked in world-reference yaw/pitch coordinates.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct TrackedEntity {
    /// Persistent tracklet ID (`0` for singleton classes such as the ball).
    pub id: u64,
    /// Model class index.
    pub class_id: u16,
    /// World-reference yaw in radians.
    pub yaw: f32,
    /// World-reference pitch in radians (`0` = level, positive = up).
    pub pitch: f32,
    /// Last-measurement confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Track lifecycle state.
    pub state: TrackState,
    /// Number of active frames for this tracklet.
    pub age_frames: u64,
    /// Last-reporting camera index (diagnostics only).
    pub origin: CameraIndex,
}

/// Merged per-frame output of all attached trackers.
#[derive(Debug, Clone, Default)]
pub struct WorldState {
    /// Current tracked ball, or `None` when lost/untracked.
    pub ball: Option<TrackedEntity>,
    /// Currently tracked players (keyed by [`TrackedEntity::id`]).
    pub players: Vec<TrackedEntity>,
}

/// Per-class entity tracker (`ball`, `player`, etc.) fed mapped detections each frame.
pub trait Tracker: Send {
    /// Optional pre-update hook receiving earlier trackers' [`WorldState`] (e.g. players before ball).
    fn observe_world(&mut self, _world: &WorldState) {}

    /// Advance one frame and return this class's entities; `fresh_cameras` lists cameras measured this tick.
    fn update(
        &mut self,
        detections: &[MappedDetection],
        fresh_cameras: &[CameraIndex],
        timestamp_ms: f64,
    ) -> Vec<TrackedEntity>;

    /// Clear calibration-dependent state while preserving configuration.
    fn reset(&mut self);

    /// Detection class index handled by this tracker.
    fn class_id(&self) -> u16;
}
