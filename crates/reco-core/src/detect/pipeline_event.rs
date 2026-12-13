//! Structured pipeline event sink and non-blocking bounded-channel wrapper.

use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::{self, JoinHandle};

use super::mapped_detection::MappedDetection;
use super::tracker::TrackedEntity;
use crate::geometry::{RenderPose, WorldPose};

/// A single observable event from the stitch pipeline.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PipelineEvent {
    /// Frame loop picked up a new frame before detection or pose work.
    FrameStart {
        /// Monotonic frame counter, starting at 0.
        frame_index: u64,
        /// Milliseconds since session start.
        timestamp_ms: f64,
    },
    /// Mapped detections visible to this frame's tracking step.
    MappedDetections {
        /// Monotonic frame counter.
        frame_index: u64,
        /// Source detections enriched with world-reference angular positions.
        detections: Vec<MappedDetection>,
    },
    /// Trackers produced the per-frame world state.
    WorldState {
        /// Monotonic frame counter.
        frame_index: u64,
        /// Milliseconds since session start.
        timestamp_ms: f64,
        /// Tracked players for this frame.
        players: Vec<TrackedEntity>,
        /// Tracked ball for this frame, if any.
        ball: Option<TrackedEntity>,
    },
    /// World-space pose requested by the panner before rig/coverage constraints.
    PanDecision {
        /// Monotonic frame counter.
        frame_index: u64,
        /// Requested world-space pose.
        pose: WorldPose,
    },
    /// Panner internal diagnostics for camera movement decisions.
    PannerDebug {
        /// Monotonic frame counter.
        frame_index: u64,
        /// Player cluster yaw in radians.
        cluster_yaw: f32,
        /// Player cluster pitch in radians.
        cluster_pitch: f32,
        /// Angular player cluster spread in radians.
        cluster_spread: f32,
        /// Active player count.
        n_players: u32,
        /// Whether the ball is near the player cluster.
        ball_near_cluster: bool,
        /// Smoothed ball presence factor.
        ball_presence: f32,
        /// Effective ball-vs-cluster blend weight.
        effective_ball_weight: f32,
        /// Target yaw in radians.
        target_yaw: f32,
        /// Target pitch in radians.
        target_pitch: f32,
        /// Target vertical FOV in degrees.
        fov_target: f32,
    },
    /// Render-space pose resolved before rendering.
    RenderPoseResolved {
        /// Monotonic frame counter.
        frame_index: u64,
        /// Resolved render-space pose.
        pose: RenderPose,
    },
}

impl PipelineEvent {
    /// Frame index the event belongs to.
    pub fn frame_index(&self) -> u64 {
        match self {
            Self::FrameStart { frame_index, .. }
            | Self::MappedDetections { frame_index, .. }
            | Self::WorldState { frame_index, .. }
            | Self::PanDecision { frame_index, .. }
            | Self::PannerDebug { frame_index, .. }
            | Self::RenderPoseResolved { frame_index, .. } => *frame_index,
        }
    }
}

/// Sink that receives [`PipelineEvent`]s from [`Session::set_event_sink`](crate::session::Session::set_event_sink).
pub trait PipelineEventSink: Send {
    /// Record one event.
    fn emit(&mut self, event: PipelineEvent);
    /// Finish writing accepted events and report delivery errors.
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

enum SinkMessage {
    Event(PipelineEvent),
    Flush(mpsc::Sender<std::io::Result<()>>),
}

/// Non-blocking bounded-channel wrapper around a [`PipelineEventSink`], dropping overflow off-thread.
pub struct BackpressuredSink {
    tx: Option<SyncSender<SinkMessage>>,
    thread: Option<JoinHandle<()>>,
    dropped: u64,
    every_n_frames: Option<u32>,
}

impl BackpressuredSink {
    /// Wrap `inner` with a bounded channel of `capacity` and optional `every_n_frames` sampling.
    pub fn new(
        mut inner: Box<dyn PipelineEventSink>,
        capacity: usize,
        every_n_frames: Option<u32>,
    ) -> Self {
        let (tx, rx) = mpsc::sync_channel::<SinkMessage>(capacity);
        let thread = thread::Builder::new()
            .name("pipeline-event-sink".into())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        SinkMessage::Event(ev) => inner.emit(ev),
                        SinkMessage::Flush(reply) => {
                            let _ = reply.send(inner.flush());
                        }
                    }
                }
            })
            .expect("spawn background event-sink thread");
        Self {
            tx: Some(tx),
            thread: Some(thread),
            dropped: 0,
            every_n_frames,
        }
    }
}

impl PipelineEventSink for BackpressuredSink {
    fn emit(&mut self, event: PipelineEvent) {
        if self
            .every_n_frames
            .is_some_and(|n| n > 1 && !event.frame_index().is_multiple_of(u64::from(n)))
        {
            return;
        }
        let Some(tx) = self.tx.as_ref() else { return };
        if let Err(TrySendError::Full(_)) = tx.try_send(SinkMessage::Event(event)) {
            self.dropped += 1;
            if self.dropped.is_power_of_two() {
                log::warn!(
                    "PipelineEventSink lagging: dropped {} events total",
                    self.dropped
                );
            }
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let stopped = || std::io::Error::other("event writer stopped");
        let (reply, result) = mpsc::channel();
        self.tx
            .as_ref()
            .ok_or_else(stopped)?
            .send(SinkMessage::Flush(reply))
            .map_err(|_| stopped())?;
        result.recv().map_err(|_| stopped())?
    }
}

impl Drop for BackpressuredSink {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Default, Clone)]
    struct SharedSink(Arc<Mutex<Vec<u64>>>);
    impl PipelineEventSink for SharedSink {
        fn emit(&mut self, event: PipelineEvent) {
            self.0.lock().unwrap().push(event.frame_index());
        }
    }

    #[test]
    fn event_serialization_sampling_and_nonblocking_backpressure() {
        let ev = PipelineEvent::RenderPoseResolved {
            frame_index: 7,
            pose: RenderPose {
                yaw: 0.2,
                pitch: -0.1,
                fov_degrees: 53.0,
            },
        };
        let json = serde_json::to_value(&ev).unwrap();
        assert_eq!(
            (ev.frame_index(), &json["kind"], &json["frame_index"]),
            (
                7,
                &serde_json::json!("render_pose_resolved"),
                &serde_json::json!(7)
            )
        );

        let cap = SharedSink::default();
        {
            let mut s = BackpressuredSink::new(Box::new(cap.clone()), 64, Some(5));
            for i in 0..20 {
                s.emit(PipelineEvent::FrameStart {
                    frame_index: i,
                    timestamp_ms: i as f64,
                });
            }
        }
        assert_eq!(*cap.0.lock().unwrap(), [0, 5, 10, 15]);

        struct Slow;
        impl PipelineEventSink for Slow {
            fn emit(&mut self, _: PipelineEvent) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        let mut s = BackpressuredSink::new(Box::new(Slow), 2, None);
        let t0 = std::time::Instant::now();
        for i in 0..80 {
            s.emit(PipelineEvent::FrameStart {
                frame_index: i,
                timestamp_ms: i as f64,
            });
        }
        assert!(t0.elapsed().as_millis() < 500 && s.dropped > 0);
    }
}
