//! Singleton ball tracker composing player-anchor
//! + nearest-to-last selection + [`Coaster`].
//!
//! Port of the Python POC at `/tmp/reco-ai-eval/build_tracker_video.py`
//! (see `build_trajectory`) into the `Tracker` contract from
//! [`reco_core::detect::tracker`].
//!
//! # Filter chain
//!
//! Each frame's detections pass through:
//!
//! 1. **Class filter** — only the tracker's `class_id` survives.
//! 2. **Position required** — detections whose
//!    [`MappedDetection::position`] is `None` (failed panorama
//!    projection) are dropped.
//! 3. **Player anchor** (optional) — if player anchors have been
//!    supplied via [`observe_world`](Tracker::observe_world) and non-empty, a
//!    detection must be within `player_anchor_max_rad` of at least
//!    one player in panorama yaw/pitch space to survive. When no
//!    players have been supplied (no player provider attached, or a
//!    ball-only model), the filter is a no-op.
//! 4. **Nearest-to-last with max-jump** — among survivors, pick the
//!    one whose panorama position is closest to the last accepted
//!    tracked position, provided the jump is below `max_jump_rad`.
//!    Cross-camera yaw/pitch is meaningful because the
//!    projection already unifies the coordinate frame, so same-cam
//!    vs cross-cam are scored identically (unlike the Python POC
//!    which worked in pixels and had to special-case cross-cam).
//! 5. **Coaster** — if no candidate survived this frame, hold the
//!    last known position for up to `max_coast_frames` frames, then
//!    transition to `Lost`.
//!
//! # Logging
//!
//! Following reco's explicit-decision principle, every state change
//! emits a log line at `info!` (acquisitions, losses) or `debug!`
//! (per-frame transitions). Rejection reasons for individual
//! detections log at `trace!` to keep the normal path quiet.
//!
//! [`MappedDetection::position`]: reco_core::detect::mapped_detection::MappedDetection::position

use reco_core::detect::mapped_detection::MappedDetection;
use reco_core::detect::tracker::{TrackState, TrackedEntity, Tracker};
use reco_core::geometry::CameraIndex;

use super::coaster::{CoastStatus, Coaster};

/// Default angular gate on jumps between frames (radians).
const DEFAULT_MAX_JUMP_RAD: f32 = 0.35;

/// Default coast budget in video frames, independent of the detection interval.
const DEFAULT_COAST_FRAMES: u32 = 20;

/// Default player-anchor radius in radians (~11°).
const DEFAULT_PLAYER_ANCHOR_RAD: f32 = 0.20;

/// Singleton ball tracker emitting at most one
/// [`TrackedEntity`] per frame.
pub(crate) struct BallTracker {
    class_id: u16,
    coaster: Coaster,
    last: Option<LastKnown>,
    max_jump_rad: f32,
    player_anchor_max_rad: f32,
    /// Current-frame player anchors in panorama yaw/pitch. Populated each
    /// frame by [`observe_world`](Tracker::observe_world) (the session
    /// calls it after the player tracker runs). Empty when no player
    /// tracker is registered → the player-anchor filter is a no-op.
    current_players: Vec<(f32, f32)>,
    /// Persistent age counter; singleton ball so `id` is always 0
    /// but `age_frames` ticks every frame we're actively tracking.
    age_frames: u64,
}

#[derive(Debug, Clone, Copy)]
struct LastKnown {
    yaw: f32,
    pitch: f32,
    origin: CameraIndex,
}

impl BallTracker {
    /// Build a new ball tracker tracking the given `class_id` with
    /// default parameters.
    pub(crate) fn new(class_id: u16) -> Self {
        Self {
            class_id,
            coaster: Coaster::new(DEFAULT_COAST_FRAMES),
            last: None,
            max_jump_rad: DEFAULT_MAX_JUMP_RAD,
            player_anchor_max_rad: DEFAULT_PLAYER_ANCHOR_RAD,
            current_players: Vec::new(),
            age_frames: 0,
        }
    }

    /// Override the per-frame max jump gate (radians).
    pub(crate) fn with_max_jump_rad(mut self, rad: f32) -> Self {
        self.max_jump_rad = rad.max(0.0);
        self
    }

    /// Score a candidate detection against the last known position.
    ///
    /// Lower = better. Returns `None` when the jump exceeds
    /// `max_jump_rad`. With no prior position, scoring is pure
    /// negative-confidence (highest-confidence detection wins).
    fn score(&self, det: &MappedDetection) -> Option<f32> {
        let pos = det.position?;
        match self.last {
            None => Some(-det.confidence),
            Some(last) => {
                let dy = pos.yaw - last.yaw;
                let dp = pos.pitch - last.pitch;
                let dist = (dy * dy + dp * dp).sqrt();
                if dist > self.max_jump_rad {
                    None
                } else {
                    // Balance proximity and confidence; the 0.1-rad
                    // weight on confidence picks the sharper detection
                    // when two candidates are within a pixel or two.
                    Some(dist - 0.1 * det.confidence)
                }
            }
        }
    }

    /// Decide whether this detection survives the player-anchor gate.
    fn passes_player_anchor(&self, pos_yaw: f32, pos_pitch: f32) -> bool {
        if self.current_players.is_empty() {
            return true;
        }
        self.current_players.iter().any(|(py, pp)| {
            let dy = pos_yaw - *py;
            let dp = pos_pitch - *pp;
            (dy * dy + dp * dp).sqrt() <= self.player_anchor_max_rad
        })
    }
}

impl Tracker for BallTracker {
    fn update(
        &mut self,
        detections: &[MappedDetection],
        fresh_cameras: &[reco_core::geometry::CameraIndex],
        _timestamp_ms: f64,
    ) -> Vec<TrackedEntity> {
        // Step 1-4: filter candidates down to survivors.
        let mut survivors: Vec<&MappedDetection> = Vec::with_capacity(detections.len());
        for det in detections {
            if det.class_id != self.class_id || !fresh_cameras.contains(&det.camera) {
                continue;
            }
            let Some(pos) = det.position else {
                log::trace!(
                    "BallTracker: drop — projection failed (class={} conf={:.2})",
                    det.class_id,
                    det.confidence
                );
                continue;
            };
            if !self.passes_player_anchor(pos.yaw, pos.pitch) {
                log::trace!(
                    "BallTracker: drop off-player — yaw={:.3} pitch={:.3} nearest player > {:.3}rad",
                    pos.yaw,
                    pos.pitch,
                    self.player_anchor_max_rad
                );
                continue;
            }
            survivors.push(det);
        }

        // Step 5: nearest-to-last selection.
        let best: Option<&MappedDetection> = survivors
            .iter()
            .filter_map(|d| self.score(d).map(|s| (s, *d)))
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(_, d)| d);

        // Step 6: lifecycle.
        if let Some(det) = best {
            let pos = det.position.expect("score() guarantees Some");
            let was_coasting = self.coaster.frames_coasting() > 0;
            let was_new_track = self.last.is_none();
            self.coaster.accept_fresh();
            self.last = Some(LastKnown {
                yaw: pos.yaw,
                pitch: pos.pitch,
                origin: det.camera,
            });
            self.age_frames = self.age_frames.saturating_add(1);

            if was_new_track {
                log::info!(
                    "BallTracker: acquired yaw={:.3} pitch={:.3} cam={:?} conf={:.2}",
                    pos.yaw,
                    pos.pitch,
                    det.camera,
                    det.confidence
                );
            } else if was_coasting {
                log::debug!(
                    "BallTracker: reacquired after coast — yaw={:.3} pitch={:.3} cam={:?} conf={:.2}",
                    pos.yaw,
                    pos.pitch,
                    det.camera,
                    det.confidence
                );
            }

            return vec![TrackedEntity {
                id: 0,
                class_id: self.class_id,
                yaw: pos.yaw,
                pitch: pos.pitch,
                confidence: det.confidence,
                state: TrackState::Tracking,
                age_frames: self.age_frames,
                origin: det.camera,
            }];
        }

        // No fresh detection accepted this frame.
        match self.coaster.step_without_fresh() {
            CoastStatus::Coasting => {
                if let Some(last) = self.last {
                    log::trace!(
                        "BallTracker: coasting — held yaw={:.3} pitch={:.3} ({} frames)",
                        last.yaw,
                        last.pitch,
                        self.coaster.frames_coasting()
                    );
                    self.age_frames = self.age_frames.saturating_add(1);
                    vec![TrackedEntity {
                        id: 0,
                        class_id: self.class_id,
                        yaw: last.yaw,
                        pitch: last.pitch,
                        confidence: 0.0,
                        state: TrackState::Coasting,
                        age_frames: self.age_frames,
                        origin: last.origin,
                    }]
                } else {
                    // Coaster said Coasting but we have no last — only
                    // possible with a concurrent bug. Fail-soft to Lost.
                    log::warn!(
                        "BallTracker: coaster returned Coasting with no last — emitting Lost"
                    );
                    vec![]
                }
            }
            CoastStatus::Lost => {
                if let Some(last) = self.last.take() {
                    log::info!(
                        "BallTracker: track lost after {} coast frames (last yaw={:.3} pitch={:.3})",
                        self.coaster.frames_coasting(),
                        last.yaw,
                        last.pitch
                    );
                    // Age resets on full loss so the next acquisition
                    // starts a fresh count.
                    self.age_frames = 0;
                    vec![TrackedEntity {
                        id: 0,
                        class_id: self.class_id,
                        yaw: last.yaw,
                        pitch: last.pitch,
                        confidence: 0.0,
                        state: TrackState::Lost,
                        age_frames: 0,
                        origin: last.origin,
                    }]
                } else {
                    vec![]
                }
            }
        }
    }

    fn reset(&mut self) {
        let Self {
            class_id: _,
            coaster,
            last,
            max_jump_rad: _,
            player_anchor_max_rad: _,
            current_players,
            age_frames,
        } = self;
        coaster.reset();
        *last = None;
        current_players.clear();
        *age_frames = 0;
    }

    fn class_id(&self) -> u16 {
        self.class_id
    }

    fn observe_world(&mut self, world: &reco_core::detect::tracker::WorldState) {
        self.current_players.clear();
        self.current_players
            .extend(world.players.iter().map(|p| (p.yaw, p.pitch)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::detect::tracker::WorldState;
    use reco_core::geometry::YawPitch;

    fn tracker_with_coast(coast_frames: u32) -> BallTracker {
        let mut t = BallTracker::new(0);
        t.coaster = Coaster::new(coast_frames);
        t
    }

    fn det(
        camera: CameraIndex,
        yaw: f32,
        pitch: f32,
        conf: f32,
        cx: f32,
        cy: f32,
    ) -> MappedDetection {
        MappedDetection {
            camera,
            class_id: 0,
            confidence: conf,
            camera_center: (cx, cy),
            camera_size: (0.05, 0.05),
            position: Some(YawPitch { yaw, pitch }),
        }
    }

    #[test]
    fn another_cameras_updates_cannot_renew_or_reacquire_a_held_ball() {
        for camera in [0, 1] {
            let mut tracker = tracker_with_coast(2);
            let held = [det(camera, 0.2, 0.1, 0.8, 0.5, 0.5)];
            assert_eq!(
                tracker.update(&held, &[camera], 0.0)[0].state,
                TrackState::Tracking
            );
            for tick in 1..=2 {
                assert_eq!(
                    tracker.update(&held, &[1 - camera], tick as f64 * 33.3)[0].state,
                    TrackState::Coasting
                );
            }
            assert_eq!(
                tracker.update(&held, &[1 - camera], 99.9)[0].state,
                TrackState::Lost
            );
            assert!(tracker.update(&held, &[1 - camera], 133.2).is_empty());
            let mut both = held.to_vec();
            both.push(det(1 - camera, -0.2, 0.1, 0.8, 0.5, 0.5));
            let acquired = tracker.update(&both, &[1 - camera], 166.5);
            assert_eq!(acquired[0].state, TrackState::Tracking);
            assert_eq!(acquired[0].origin, 1 - camera);
        }
    }

    #[test]
    fn retained_measurements_do_not_reset_or_reacquire_a_track() {
        let mut tracker = tracker_with_coast(2);
        let detections = [det(0, 0.2, 0.1, 0.8, 0.5, 0.5)];
        assert_eq!(
            tracker.update(&detections, &[0, 1], 0.0)[0].state,
            TrackState::Tracking
        );
        for frame in 1..=2 {
            let held = tracker.update(&detections, &[], frame as f64 * 33.3);
            assert_eq!(held[0].state, TrackState::Coasting);
            assert_eq!(held[0].yaw, 0.2);
        }
        assert_eq!(
            tracker.update(&detections, &[], 99.9)[0].state,
            TrackState::Lost
        );
        assert!(tracker.update(&detections, &[], 133.2).is_empty());
        assert_eq!(
            tracker.update(&detections, &[0, 1], 166.5)[0].state,
            TrackState::Tracking
        );
    }

    #[test]
    fn loss_budget_is_independent_of_detection_interval() {
        for interval in [1, 3, 5, 30] {
            let mut tracker = tracker_with_coast(4);
            let detections = [det(0, 0.2, 0.1, 0.8, 0.5, 0.5)];
            tracker.update(&detections, &[0, 1], 0.0);
            let mut cached = detections.as_slice();
            for frame in 1..=5 {
                let fresh = frame % interval == 0;
                if fresh {
                    cached = &[];
                }
                let out = tracker.update(
                    cached,
                    if fresh { &[0, 1] } else { &[] },
                    frame as f64 * 33.3,
                );
                assert_eq!(
                    out[0].state,
                    if frame <= 4 {
                        TrackState::Coasting
                    } else {
                        TrackState::Lost
                    },
                    "interval={interval}, frame={frame}"
                );
            }
        }
    }

    #[test]
    fn input_filtering_and_initial_acquisition() {
        let mut t = BallTracker::new(32);
        // Empty input produces nothing.
        assert!(t.update(&[], &[0, 1], 0.0).is_empty());

        // Missing position and wrong class are ignored.
        let mut no_pos = det(0, 0.2, 0.1, 0.8, 0.5, 0.5);
        no_pos.class_id = 32;
        no_pos.position = None;
        let wrong_class = det(0, 0.2, 0.1, 0.8, 0.5, 0.5);
        assert!(t.update(&[no_pos, wrong_class], &[0, 1], 0.0).is_empty());

        // Valid detection of the configured class acquires tracking state with exact fields.
        let mut valid = det(0, 0.2, 0.1, 0.8, 0.5, 0.5);
        valid.class_id = 32;
        let out = t.update(&[valid], &[0, 1], 16.6);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].state, TrackState::Tracking);
        assert_eq!(out[0].yaw, 0.2);
        assert_eq!(out[0].pitch, 0.1);
        assert_eq!(out[0].origin, 0);
    }

    #[test]
    fn coast_then_reacquire() {
        let mut t = tracker_with_coast(3);
        let d1 = det(0, 0.2, 0.1, 0.8, 0.5, 0.5);
        assert_eq!(t.update(&[d1], &[0, 1], 0.0)[0].state, TrackState::Tracking);
        assert_eq!(t.update(&[], &[0, 1], 16.6)[0].state, TrackState::Coasting);
        assert_eq!(t.update(&[], &[0, 1], 33.3)[0].state, TrackState::Coasting);
        let d4 = det(0, 0.21, 0.11, 0.7, 0.51, 0.51);
        assert_eq!(
            t.update(&[d4], &[0, 1], 50.0)[0].state,
            TrackState::Tracking
        );
    }

    #[test]
    fn max_jump_rejects_implausible_detection() {
        let mut t = BallTracker::new(0).with_max_jump_rad(0.1);
        t.update(&[det(0, 0.0, 0.0, 0.9, 0.5, 0.5)], &[0, 1], 0.0);
        let out = t.update(&[det(0, 1.0, 0.0, 0.9, 0.5, 0.5)], &[0, 1], 16.6);
        assert_eq!(out[0].state, TrackState::Coasting);
        assert_eq!(out[0].yaw, 0.0);
    }

    #[test]
    fn cross_camera_handoff_tracks() {
        let mut t = BallTracker::new(0).with_max_jump_rad(0.3);
        let out1 = t.update(&[det(0, 0.15, 0.0, 0.8, 0.9, 0.5)], &[0, 1], 0.0);
        assert_eq!(out1[0].origin, 0);
        let out2 = t.update(&[det(1, 0.20, 0.0, 0.75, 0.05, 0.5)], &[0, 1], 16.6);
        assert_eq!(out2[0].state, TrackState::Tracking);
        assert_eq!(out2[0].origin, 1);
    }

    #[test]
    fn observe_world_player_anchors_gate_and_reset() {
        let mut t = BallTracker::new(0);
        let far_ball = det(0, 0.2, 0.0, 0.9, 0.5, 0.5);
        let near_ball = det(0, 0.95, 0.0, 0.9, 0.5, 0.5);
        let player = TrackedEntity {
            id: 7,
            class_id: 0,
            yaw: 1.0,
            pitch: 0.0,
            confidence: 0.9,
            state: TrackState::Tracking,
            age_frames: 3,
            origin: 1,
        };

        // With players present, far ball (> 0.20 rad) is rejected while near ball passes.
        t.observe_world(&WorldState {
            ball: None,
            players: vec![player],
        });
        assert!(t.update(&[far_ball], &[0, 1], 0.0).is_empty());
        let accepted = t.update(&[near_ball], &[0, 1], 16.6);
        assert_eq!(accepted.len(), 1);
        assert_eq!(accepted[0].state, TrackState::Tracking);

        // Observing an empty world replaces anchors so the filter becomes a no-op again.
        let mut fresh = BallTracker::new(0);
        fresh.observe_world(&WorldState {
            ball: None,
            players: vec![TrackedEntity {
                id: 1,
                class_id: 0,
                yaw: 1.0,
                pitch: 0.0,
                confidence: 0.9,
                state: TrackState::Tracking,
                age_frames: 1,
                origin: 1,
            }],
        });
        fresh.observe_world(&WorldState::default());
        let out = fresh.update(&[far_ball], &[0, 1], 0.0);
        assert_eq!(out.len(), 1, "empty world should reset anchors");
        assert_eq!(out[0].state, TrackState::Tracking);
    }

    #[test]
    fn prefers_closer_candidate_over_higher_confidence() {
        let mut t = BallTracker::new(0).with_max_jump_rad(1.0);
        t.update(&[det(0, 0.0, 0.0, 0.9, 0.5, 0.5)], &[0, 1], 0.0);
        let far = det(0, 0.40, 0.0, 0.95, 0.5, 0.5);
        let near = det(0, 0.05, 0.0, 0.55, 0.5, 0.5);
        let out = t.update(&[far, near], &[0, 1], 16.6);
        assert_eq!(out.len(), 1);
        assert!(
            (out[0].yaw - 0.05).abs() < 1e-6,
            "expected near, got {}",
            out[0].yaw
        );
    }

    #[test]
    fn reset_clears_track_coast_and_anchors_while_preserving_config() {
        let mut t = BallTracker::new(32).with_max_jump_rad(0.1);
        t.coaster = Coaster::new(3);
        let mut d0 = det(0, 0.0, 0.0, 0.9, 0.5, 0.5);
        d0.class_id = 32;
        let player = TrackedEntity {
            id: 1,
            class_id: 0,
            yaw: 0.0,
            pitch: 0.0,
            confidence: 0.9,
            state: TrackState::Tracking,
            age_frames: 1,
            origin: 0,
        };
        t.observe_world(&WorldState {
            ball: None,
            players: vec![player],
        });
        assert_eq!(t.update(&[d0], &[0], 0.0)[0].age_frames, 1);
        assert_eq!(t.update(&[], &[0], 33.3)[0].state, TrackState::Coasting);

        t.reset();
        // Reset clears held state and coasting without emitting stale Coasting/Lost.
        assert!(t.update(&[], &[0], 66.6).is_empty());

        // Far detection (> max_jump_rad and far from old player anchor) reacquires immediately.
        let mut shifted = det(1, 1.0, 0.2, 0.85, 0.5, 0.5);
        shifted.class_id = 32;
        let reacquired = t.update(&[shifted], &[1], 100.0);
        assert_eq!(reacquired.len(), 1);
        assert_eq!(reacquired[0].state, TrackState::Tracking);
        assert_eq!(reacquired[0].age_frames, 1);
        assert_eq!(reacquired[0].origin, 1);
        assert_eq!(t.class_id(), 32);

        // Configured max_jump_rad still applies after reset.
        let mut jump = det(1, 1.5, 0.2, 0.9, 0.5, 0.5);
        jump.class_id = 32;
        let gated = t.update(&[jump], &[1], 133.3);
        assert_eq!(gated[0].state, TrackState::Coasting);
        assert!((gated[0].yaw - 1.0).abs() < 1e-6);
    }
}
