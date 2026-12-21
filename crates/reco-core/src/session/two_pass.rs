//! Two-pass lookahead execution for [`Session`]: O(1)-pixel analysis followed by planned render.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::Session;
use super::types::{
    FrameProgress, ProgressCallback, RunCompletion, RunPhase, RunResult, SessionError,
};
use crate::detect::mapped_detection::MappedDetection;
use crate::detect::pipeline_event::PipelineEvent;
use crate::detect::tracker::{TrackState, WorldState};
use crate::geometry::WorldPose;
use crate::source::{AnalysisFrame, CaptureTiming, FrameSource, SourceError, SourceFrame};
use crate::telemetry::FrameTiming;

struct PlannedEventData {
    detections: Vec<MappedDetection>,
    world: WorldState,
    panner_debug: Option<PipelineEvent>,
}

/// Compact per-frame Pass 1 timing (`u32` microseconds, saturating at ~71.5 min/frame)
/// and boolean flags avoiding retention of a full 200-byte `FrameTiming` for every frame
/// in a long match.
#[derive(Clone, Copy, Default)]
pub(super) struct PlannedTiming {
    pub(super) source_wait_us: u32,
    pub(super) upload_us: u32,
    pub(super) detection_us: u32,
    pub(super) tracking_us: u32,
    pub(super) native_sync_us: u32,
    pub(super) replay_us: u32,
    pub(super) total_us: u32,
    pub(super) detection_ran: bool,
    pub(super) ball_present: bool,
}

impl PlannedTiming {
    pub(super) fn from_duration(d: Duration) -> u32 {
        u32::try_from(d.as_micros()).unwrap_or(u32::MAX)
    }

    pub(super) fn into_frame_timing(self) -> FrameTiming {
        FrameTiming {
            source_wait: Duration::from_micros(u64::from(self.source_wait_us)),
            upload: Duration::from_micros(u64::from(self.upload_us)),
            detection: Duration::from_micros(u64::from(self.detection_us)),
            detection_ran: self.detection_ran,
            tracking: Duration::from_micros(u64::from(self.tracking_us)),
            native_sync: Duration::from_micros(u64::from(self.native_sync_us)),
            replay: Duration::from_micros(u64::from(self.replay_us)),
            total: Duration::from_micros(u64::from(self.total_us)),
            ..Default::default()
        }
    }
}

struct PlannedFrame {
    world_pose: WorldPose,
    world_ms: f64,
    timing: PlannedTiming,
    detection_count: u32,
    active_tracks: u32,
    event_data: Option<Box<PlannedEventData>>,
}

struct LookaheadPlan {
    run_start: Instant,
    frames: Vec<PlannedFrame>,
}

pub(super) struct PendingAnalysis {
    pub(super) detection_count: u32,
    pub(super) detections: Vec<MappedDetection>,
    pub(super) elapsed_ms: f64,
    pub(super) timing: PlannedTiming,
}

/// RAII guard restoring full pixel delivery (`stride = 1`) whenever Pass 1 exits.
struct AnalysisStrideGuard<'a> {
    source: &'a mut dyn FrameSource,
}

impl<'a> AnalysisStrideGuard<'a> {
    fn new(source: &'a mut dyn FrameSource, stride: usize) -> Self {
        source.set_analysis_stride(stride);
        Self { source }
    }
}

impl Drop for AnalysisStrideGuard<'_> {
    fn drop(&mut self) {
        self.source.set_analysis_stride(1);
    }
}

impl Session {
    pub(super) fn analysis_delivery_stride(&self) -> usize {
        if self.detector.is_some() && self.detection_interval > 1 {
            usize::try_from(self.detection_interval).unwrap_or(1)
        } else {
            1
        }
    }

    /// Read and analyze one frame from `source` with O(1) pixel retention, releasing
    /// decoded frame handles before returning. Shared by two-pass and packet-ring modes.
    pub(super) fn analyze_one_frame(
        &mut self,
        source: &mut dyn FrameSource,
        seq: u64,
        frame_secs: f32,
        start: Instant,
        prev_pts: &mut Option<Option<i64>>,
        prev_cap: &mut Option<Option<CaptureTiming>>,
    ) -> Result<Option<(PendingAnalysis, WorldState)>, SessionError> {
        let frame_t0 = Instant::now();
        let next = {
            crate::profile_scope!("wait_decode_analysis");
            self.acquire_validated_analysis_frame(source, frame_t0, prev_pts, prev_cap)?
        };
        let Some((analysis_frame, source_wait, replay)) = next else {
            return Ok(None);
        };
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let due = self.detection_due(seq);
        let (upload, native_sync, (world, detection, detection_ran, tracking)) =
            match analysis_frame {
                AnalysisFrame::Frame(SourceFrame {
                    images, capture, ..
                }) => {
                    #[cfg(feature = "gpu")]
                    let native_reads = if due {
                        #[cfg(target_os = "linux")]
                        let cuda_direct = matches!(
                            images,
                            crate::source::FrameSet::Native(crate::source::NativeFrameSet::Cuda(_))
                        ) && self
                            .detector
                            .as_ref()
                            .is_some_and(|d| d.prefers_cuda_nv12());
                        #[cfg(not(target_os = "linux"))]
                        let cuda_direct = false;
                        if cuda_direct {
                            None
                        } else {
                            match self.executor.gpu() {
                                Some(e) => crate::gpu::importer::NativeImporter::begin_reads(
                                    &e.gpu, &images,
                                )
                                .map_err(SessionError::ZeroCopy)?,
                                None => None,
                            }
                        }
                    } else {
                        None
                    };
                    let upload = if due {
                        self.prepare_immediate_native(&images, seq)?
                    } else {
                        Duration::ZERO
                    };

                    let detect_res =
                        (|| -> Result<(WorldState, Duration, bool, Duration), SessionError> {
                            let (expiry, det, det_ran) = self.run_source_detection(
                                &images,
                                seq,
                                capture.as_ref(),
                                frame_secs,
                            )?;
                            let t0 = Instant::now();
                            let world = self.update_trackers(seq, elapsed_ms);
                            Ok((world, det, det_ran, expiry + t0.elapsed()))
                        })();

                    #[cfg(feature = "gpu")]
                    let (detect_res, mut native_sync) =
                        super::run_loop::finish_native_reads(detect_res, native_reads);
                    #[cfg(not(feature = "gpu"))]
                    let native_sync = Duration::ZERO;
                    #[cfg(feature = "gpu")]
                    if due && let Some(exec) = self.executor.gpu_mut() {
                        let sync_t0 = Instant::now();
                        let dmabuf_sync = exec
                            .importer
                            .finish_immediate_detect(&exec.gpu)
                            .map_err(SessionError::ZeroCopy);
                        native_sync += sync_t0.elapsed();
                        dmabuf_sync?;
                    }
                    // Release decoded image buffers immediately (O(1) pixel memory).
                    drop(images);
                    (upload, native_sync, detect_res?)
                }
                AnalysisFrame::Skipped { capture, .. } => {
                    if due {
                        return Err(SessionError::Source(SourceError::Read {
                            reason: format!(
                                "analysis source skipped pixels on due detection frame {seq}"
                            ),
                        }));
                    }
                    let expiry_t0 = Instant::now();
                    self.expire_observations(capture.as_ref(), frame_secs)?;
                    let expiry = expiry_t0.elapsed();
                    let t0 = Instant::now();
                    let world = self.update_trackers(seq, elapsed_ms);
                    (
                        Duration::ZERO,
                        Duration::ZERO,
                        (world, Duration::ZERO, false, expiry + t0.elapsed()),
                    )
                }
            };

        let detections = if self.event_sink.is_some() {
            self.last_detections.clone()
        } else {
            Vec::new()
        };
        Ok(Some((
            PendingAnalysis {
                detection_count: self.last_detections.len() as u32,
                detections,
                elapsed_ms,
                timing: PlannedTiming {
                    source_wait_us: PlannedTiming::from_duration(source_wait),
                    upload_us: PlannedTiming::from_duration(upload),
                    detection_us: PlannedTiming::from_duration(detection),
                    tracking_us: PlannedTiming::from_duration(tracking),
                    native_sync_us: PlannedTiming::from_duration(native_sync),
                    replay_us: PlannedTiming::from_duration(replay),
                    total_us: PlannedTiming::from_duration(frame_t0.elapsed()),
                    detection_ran,
                    ball_present: false,
                },
            },
            world,
        )))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_two_pass(
        &mut self,
        source: &mut dyn FrameSource,
        rewind_position: u64,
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
        let saved_world_pose = self.requested_world_pose;
        let analysis_stride = self.analysis_delivery_stride();
        let (plan, completion) = {
            let guard = AnalysisStrideGuard::new(source, analysis_stride);
            guard
                .source
                .seek_exact(rewind_position)
                .map_err(SessionError::Source)?;
            match self.run_analysis_pass_inner(
                guard.source,
                lookahead,
                frame_limit,
                frame_secs,
                start,
                interrupted,
                on_progress,
            ) {
                Ok(outcome) => outcome,
                Err(err) => {
                    self.reset_autocam_state();
                    self.requested_world_pose = saved_world_pose;
                    let _ = guard.source.seek_exact(rewind_position);
                    return Err(err);
                }
            }
        };
        if completion == RunCompletion::Cancelled || interrupted.load(Ordering::Relaxed) {
            self.reset_autocam_state();
            self.requested_world_pose = saved_world_pose;
            source
                .seek_exact(rewind_position)
                .map_err(SessionError::Source)?;
            return Ok(RunResult {
                frames_processed: self.frame_count,
                completion: RunCompletion::Cancelled,
            });
        }
        if plan.frames.is_empty() {
            self.reset_autocam_state();
            self.requested_world_pose = saved_world_pose;
            return Ok(RunResult {
                frames_processed: self.frame_count,
                completion,
            });
        }
        self.requested_world_pose = saved_world_pose;
        if let Err(err) = source.seek_exact(rewind_position) {
            self.reset_autocam_state();
            return Err(SessionError::Source(err));
        }
        self.run_planned_pass_inner(
            source,
            plan,
            frame_limit,
            frame_secs,
            interrupted,
            on_progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_analysis_pass_inner(
        &mut self,
        source: &mut dyn FrameSource,
        lookahead: usize,
        frame_limit: u64,
        frame_secs: f32,
        start: Instant,
        interrupted: &AtomicBool,
        on_progress: &mut Option<ProgressCallback>,
    ) -> Result<(LookaheadPlan, RunCompletion), SessionError> {
        let capacity = lookahead
            .checked_add(1)
            .ok_or_else(|| SessionError::Config("lookahead capacity overflow".into()))?;
        let base_frame_index = self.frame_count;
        let remaining_limit = frame_limit.saturating_sub(base_frame_index);
        let phase_start = Instant::now();
        let (mut completion, mut prev_pts, mut prev_cap) = (RunCompletion::Completed, None, None);
        let (mut pending, mut produce_count, mut eof) =
            (VecDeque::<PendingAnalysis>::new(), 0u64, false);
        let initial_world_cap = capacity.min(256).saturating_mul(2);
        let mut worlds = VecDeque::<WorldState>::with_capacity(initial_world_cap);
        let mut planned = Vec::<PlannedFrame>::new();

        let result = (|| -> Result<(LookaheadPlan, RunCompletion), SessionError> {
            while (!eof || !pending.is_empty())
                && (planned.len() as u64) < remaining_limit
                && completion != RunCompletion::Cancelled
            {
                if interrupted.load(Ordering::Relaxed) {
                    completion = RunCompletion::Cancelled;
                    break;
                }
                if !eof && pending.len() < capacity {
                    let Some((analysis, world)) = self.analyze_one_frame(
                        source,
                        produce_count,
                        frame_secs,
                        start,
                        &mut prev_pts,
                        &mut prev_cap,
                    )?
                    else {
                        if interrupted.load(Ordering::Relaxed) {
                            completion = RunCompletion::Cancelled;
                        }
                        eof = true;
                        continue;
                    };
                    pending.push_back(analysis);
                    worlds.push_back(world);
                    produce_count += 1;
                    continue;
                }

                let Some(mut oldest) = pending.pop_front() else {
                    break;
                };
                let oldest_world = worlds
                    .pop_front()
                    .expect("lookahead world queue stays in lockstep with analysis queue");
                let futures = worlds.make_contiguous();
                let pan_idx = base_frame_index + planned.len() as u64;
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
                oldest.timing.ball_present = oldest_world
                    .ball
                    .as_ref()
                    .is_some_and(|b| b.state != TrackState::Lost);
                let event_data = self.event_sink.is_some().then(|| {
                    let panner_debug = self.panner.as_ref().and_then(|p| p.debug_event(pan_idx));
                    Box::new(PlannedEventData {
                        detections: oldest.detections,
                        world: oldest_world,
                        panner_debug,
                    })
                });
                planned.push(PlannedFrame {
                    world_pose,
                    detection_count: oldest.detection_count,
                    active_tracks,
                    world_ms: oldest.elapsed_ms,
                    timing: oldest.timing,
                    event_data,
                });
                if let Some(cb) = on_progress.as_mut() {
                    cb(&FrameProgress {
                        frames_completed: planned.len() as u64,
                        elapsed: phase_start.elapsed(),
                        phase: RunPhase::Analyze,
                    });
                }
            }
            Ok((
                LookaheadPlan {
                    run_start: start,
                    frames: planned,
                },
                completion,
            ))
        })();

        worlds.clear();
        let discarded = pending.len() as u64;
        if discarded > 0 {
            self.telemetry.record_lookahead_discarded(discarded);
        }
        pending.clear();
        self.finish_gpu_importer_run(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_planned_pass_inner(
        &mut self,
        source: &mut dyn FrameSource,
        plan: LookaheadPlan,
        frame_limit: u64,
        frame_secs: f32,
        interrupted: &AtomicBool,
        on_progress: &mut Option<ProgressCallback>,
    ) -> Result<RunResult, SessionError> {
        let phase_start = Instant::now();
        let base_frame_index = self.frame_count;
        let start_seek_pos = source.seek_position();
        let run_start = plan.run_start;
        let (mut completion, mut prev_pts, mut prev_cap) = (RunCompletion::Completed, None, None);

        let result = (|| -> Result<RunResult, SessionError> {
            for planned in plan.frames {
                if self.frame_count >= frame_limit {
                    break;
                }
                if interrupted.load(Ordering::Relaxed) {
                    completion = RunCompletion::Cancelled;
                    break;
                }
                let frame_t0 = Instant::now();
                let next = {
                    crate::profile_scope!("wait_decode_pass2");
                    self.acquire_validated_frame(source, frame_t0, &mut prev_pts, &mut prev_cap)?
                };
                let Some((SourceFrame { images, pts_us, .. }, source_wait, replay)) = next else {
                    if interrupted.load(Ordering::Relaxed) {
                        completion = RunCompletion::Cancelled;
                        break;
                    }
                    return Err(SessionError::Source(SourceError::Read {
                        reason: "source ended earlier on pass 2 than pass 1".into(),
                    }));
                };
                if interrupted.load(Ordering::Relaxed) {
                    completion = RunCompletion::Cancelled;
                    break;
                }

                #[cfg(feature = "gpu")]
                let native_reads = match self.executor.gpu() {
                    Some(e) => crate::gpu::importer::NativeImporter::begin_reads(&e.gpu, &images)
                        .map_err(SessionError::ZeroCopy)?,
                    None => None,
                };
                let upload = self.prepare_immediate_native(&images, self.frame_count)?;

                self.requested_world_pose = planned.world_pose;
                self.telemetry.record_detections(
                    planned.detection_count,
                    planned.active_tracks,
                    planned.timing.ball_present,
                );
                if let Some(ev) = planned.event_data {
                    self.emit_ai_events_with_debug(
                        Some(run_start.elapsed().as_secs_f64() * 1000.0),
                        planned.world_ms,
                        ev.detections,
                        Some((ev.world, planned.world_pose)),
                        ev.panner_debug,
                    );
                }
                let mut timing = planned.timing.into_frame_timing();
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
                    RunPhase::Render,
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

        let result = self.finish_gpu_importer_run(result);
        if matches!(
            result,
            Ok(RunResult {
                completion: RunCompletion::Cancelled,
                ..
            })
        ) && let Some(start_pos) = start_seek_pos
        {
            let rewind_to =
                start_pos.saturating_add(self.frame_count.saturating_sub(base_frame_index));
            // Always rewind on cancellation so a background decoder worker sharing `interrupted`
            // is torn down cleanly even when the source cursor already equals `rewind_to`.
            if let Err(err) = source.seek_exact(rewind_to) {
                log::warn!(
                    "Failed to rewind seekable source to frame {rewind_to} after Pass-2 cancellation: {err}"
                );
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planned_frame_stays_compact() {
        assert!(
            std::mem::size_of::<PlannedFrame>() <= 80,
            "PlannedFrame grew to {} bytes",
            std::mem::size_of::<PlannedFrame>()
        );
    }
}
