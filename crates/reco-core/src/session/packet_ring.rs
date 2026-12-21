//! Single-pass dual-cursor compressed packet-ring lookahead execution for [`Session`].
//!
//! Advances the source's leading analysis cursor up to `lookahead` frames ahead
//! (dropping decoded analysis pixels immediately after detection and skipping
//! non-due pixel delivery via `set_analysis_stride`), then renders each frame
//! from the delayed render cursor in the same compressed packet ring without
//! rewinding or retaining a full-recording plan.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::Session;
use super::two_pass::{PendingAnalysis, PlannedTiming};
use super::types::{ProgressCallback, RunCompletion, RunPhase, RunResult, SessionError};
use crate::detect::tracker::{TrackState, WorldState};
use crate::source::{FrameSource, SourceError, SourceFrame};

/// RAII guard activating dual-cursor compressed packet-ring mode and restoring
/// normal single-cursor delivery (`stride = 1`) on every exit path.
struct PacketRingGuard<'a> {
    source: &'a mut dyn FrameSource,
}

impl<'a> PacketRingGuard<'a> {
    fn enter(
        source: &'a mut dyn FrameSource,
        max_bytes: usize,
        stride: usize,
    ) -> Result<Self, SessionError> {
        source.set_analysis_stride(stride);
        if let Err(err) = source.enable_packet_ring(max_bytes) {
            source.set_analysis_stride(1);
            return Err(SessionError::Source(err));
        }
        Ok(Self { source })
    }
}

impl Drop for PacketRingGuard<'_> {
    fn drop(&mut self) {
        self.source.disable_packet_ring();
        self.source.set_analysis_stride(1);
    }
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_packet_ring(
        &mut self,
        source: &mut dyn FrameSource,
        max_bytes: usize,
        lookahead: usize,
        frame_limit: u64,
        frame_secs: f32,
        start: Instant,
        interrupted: &AtomicBool,
        on_progress: &mut Option<ProgressCallback>,
    ) -> Result<RunResult, SessionError> {
        if interrupted.load(Ordering::Relaxed) {
            return Ok(RunResult {
                frames_processed: self.frame_count,
                completion: RunCompletion::Cancelled,
            });
        }
        let capacity = lookahead
            .checked_add(1)
            .ok_or_else(|| SessionError::Config("lookahead capacity overflow".into()))?;
        let stride = self.analysis_delivery_stride();
        let guard = PacketRingGuard::enter(source, max_bytes, stride)?;
        let source = &mut *guard.source;

        let base_frame_index = self.frame_count;
        let phase_start = Instant::now();
        let (mut completion, mut prev_a_pts, mut prev_a_cap) =
            (RunCompletion::Completed, None, None);
        let (mut prev_r_pts, mut prev_r_cap) = (None, None);
        let (mut pending, mut produce_count, mut eof) =
            (VecDeque::<PendingAnalysis>::new(), 0u64, false);
        let initial_world_cap = capacity.min(256).saturating_mul(2);
        let mut worlds = VecDeque::<WorldState>::with_capacity(initial_world_cap);

        let result = (|| -> Result<RunResult, SessionError> {
            while (!eof || !pending.is_empty())
                && self.frame_count < frame_limit
                && completion != RunCompletion::Cancelled
            {
                if interrupted.load(Ordering::Relaxed) {
                    completion = RunCompletion::Cancelled;
                    break;
                }
                // Advance the leading analysis cursor until the lookahead window is full,
                // pausing early if the compressed packet ring hit its byte budget during a
                // VBR burst so the delayed render cursor drains a frame and frees memory.
                if !eof
                    && pending.len() < capacity
                    && (pending.is_empty() || !source.packet_ring_budget_full())
                {
                    let Some((analysis, world)) = self.analyze_one_frame(
                        source,
                        produce_count,
                        frame_secs,
                        start,
                        &mut prev_a_pts,
                        &mut prev_a_cap,
                    )?
                    else {
                        if interrupted.load(Ordering::Relaxed) {
                            completion = RunCompletion::Cancelled;
                        } else if !pending.is_empty() && source.packet_ring_budget_full() {
                            // Analysis paused mid-frame (e.g. a chained segment join with
                            // leading discard packets filled the ring cap); drain render
                            // frames to free compressed bytes and retry analysis.
                        } else {
                            eof = true;
                        }
                        continue;
                    };
                    pending.push_back(analysis);
                    worlds.push_back(world);
                    produce_count += 1;
                    continue;
                }

                if pending.is_empty() {
                    break;
                }

                // Fetch the delayed render frame before mutating panner state so
                // cancellation or unexpected render EOF leaves panner/pose untouched.
                let frame_t0 = Instant::now();
                let next = {
                    crate::profile_scope!("wait_decode_ring_render");
                    self.acquire_validated_frame(
                        source,
                        frame_t0,
                        &mut prev_r_pts,
                        &mut prev_r_cap,
                    )?
                };
                let Some((SourceFrame { images, pts_us, .. }, source_wait, replay)) = next else {
                    if interrupted.load(Ordering::Relaxed) {
                        completion = RunCompletion::Cancelled;
                        break;
                    }
                    return Err(SessionError::Source(SourceError::Read {
                        reason: "packet-ring render cursor ended earlier than analysis cursor"
                            .into(),
                    }));
                };

                let mut oldest = pending
                    .pop_front()
                    .expect("non-empty pending analysis queue checked above");
                let oldest_world = worlds
                    .pop_front()
                    .expect("lookahead world queue stays in lockstep with analysis queue");
                let futures = worlds.make_contiguous();
                let pan_idx = self.frame_count;
                let pan_t0 = Instant::now();
                let world_pose = self.decide_pose_with_lookahead(
                    &oldest_world,
                    futures,
                    pan_idx,
                    oldest.elapsed_ms,
                );
                let pan_elapsed_us = PlannedTiming::from_duration(pan_t0.elapsed());
                oldest.timing.tracking_us =
                    oldest.timing.tracking_us.saturating_add(pan_elapsed_us);
                oldest.timing.total_us = oldest.timing.total_us.saturating_add(pan_elapsed_us);

                let active_tracks = oldest_world.players.len() as u32;
                let ball_present = oldest_world
                    .ball
                    .as_ref()
                    .is_some_and(|b| b.state != TrackState::Lost);
                let panner_debug = self
                    .event_sink
                    .is_some()
                    .then(|| self.panner.as_ref().and_then(|p| p.debug_event(pan_idx)))
                    .flatten();

                #[cfg(feature = "gpu")]
                let native_reads = match self.executor.gpu() {
                    Some(e) => crate::gpu::importer::NativeImporter::begin_reads(&e.gpu, &images)
                        .map_err(SessionError::ZeroCopy)?,
                    None => None,
                };
                let upload = self.prepare_immediate_native(&images, self.frame_count)?;

                self.requested_world_pose = world_pose;
                self.telemetry.record_detections(
                    oldest.detection_count,
                    active_tracks,
                    ball_present,
                );
                if self.event_sink.is_some() {
                    self.emit_ai_events_with_debug(
                        Some(start.elapsed().as_secs_f64() * 1000.0),
                        oldest.elapsed_ms,
                        oldest.detections,
                        Some((oldest_world, world_pose)),
                        panner_debug,
                    );
                }
                let mut timing = oldest.timing.into_frame_timing();
                timing.source_wait += source_wait;
                timing.upload += upload;
                timing.replay += replay;
                self.finish_step_render(
                    Some(&images),
                    pts_us,
                    frame_secs,
                    timing,
                    frame_t0,
                    phase_start,
                    base_frame_index,
                    RunPhase::Standard,
                    on_progress,
                    #[cfg(feature = "gpu")]
                    native_reads,
                )?;
            }
            Ok(RunResult {
                frames_processed: self.frame_count,
                completion,
            })
        })();

        worlds.clear();
        let discarded = pending.len() as u64;
        if discarded > 0 {
            self.telemetry.record_lookahead_discarded(discarded);
            // Discarding speculative leading analysis frames leaves trackers ahead
            // of the rendered cursor; reset tracking/filter state so a resumed run
            // starting at the render cursor never double-feeds discarded frames.
            self.reset_speculative_tracking();
        }
        pending.clear();
        self.finish_gpu_importer_run(result)
    }
}
