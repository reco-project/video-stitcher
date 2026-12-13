//! Panner trait and shared tracker execution.

use super::mapped_detection::MappedDetection;
use super::pipeline_event::PipelineEvent;
use super::tracker::{Tracker, WorldState};
use crate::calibration::Calibration;
use crate::geometry::WorldPose;

/// Per-frame context supplied to [`Panner::decide`].
#[derive(Debug)]
pub struct PanContext<'a> {
    /// Current 0-based monotonic frame index.
    pub frame_index: u64,
    /// Elapsed milliseconds since session start.
    pub timestamp_ms: f64,
    /// Previous world-space pose request before coverage clamping.
    pub previous_pose: WorldPose,
    /// Active calibration for source-to-world mapping and coverage queries.
    pub calibration: &'a Calibration,
}

/// Camera-motion policy turning [`WorldState`] into an unconstrained [`WorldPose`].
pub trait Panner: Send {
    /// Decide where the virtual camera should look this frame.
    fn decide(&mut self, world: &WorldState, ctx: &PanContext<'_>) -> WorldPose;

    /// Decide with access to nearest-to-farthest future [`WorldState`]s from lookahead.
    fn decide_with_lookahead(
        &mut self,
        world: &WorldState,
        future: &[WorldState],
        ctx: &PanContext<'_>,
    ) -> WorldPose {
        let _ = future;
        self.decide(world, ctx)
    }

    /// Clear calibration-dependent motion state while preserving configuration.
    fn reset(&mut self);

    /// Optional debug snapshot from the last `decide()` call.
    fn debug_event(&self, _frame_index: u64) -> Option<PipelineEvent> {
        None
    }
}

pub(crate) fn run_trackers(
    player_tracker: Option<&mut Box<dyn Tracker>>,
    ball_tracker: Option<&mut Box<dyn Tracker>>,
    detections: &[MappedDetection],
    fresh_cameras: &[crate::geometry::CameraIndex],
    timestamp_ms: f64,
) -> WorldState {
    let mut world = WorldState::default();
    if let Some(t) = player_tracker {
        world.players = t.update(detections, fresh_cameras, timestamp_ms);
    }
    if let Some(t) = ball_tracker {
        t.observe_world(&world);
        let ents = t.update(detections, fresh_cameras, timestamp_ms);
        if ents.len() > 1 {
            log::warn!(
                "ball_tracker returned {} entities (expected <=1); taking first",
                ents.len()
            );
        }
        world.ball = ents.into_iter().next();
    }
    world
}
