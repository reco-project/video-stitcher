//! Unified batch processing loop for [`Session`], handling both `lookahead = 0` and `lookahead > 0`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::Session;
use super::types::{
    FrameProgress, LookaheadMode, LookaheadStrategy, ProgressCallback, RunCompletion, RunPhase,
    RunResult, SessionError,
};
use crate::detect::mapped_detection::MappedDetection;
use crate::detect::pipeline_event::PipelineEvent;
use crate::detect::tracker::{TrackState, WorldState};
use crate::geometry::WorldPose;
use crate::lookahead::ImageBudget;
use crate::source::{CaptureTiming, FrameSet, FrameSource, SourceError, SourceFrame};
use crate::stitch::Executor;
use crate::telemetry::FrameTiming;

struct PlannedEventData {
    detections: Vec<MappedDetection>,
    world: WorldState,
    panner_debug: Option<PipelineEvent>,
}

struct PlannedFrame {
    world_pose: WorldPose,
    detection_count: u32,
    active_tracks: u32,
    ball_present: bool,
    world_ms: f64,
    timing: FrameTiming,
    event_data: Option<Box<PlannedEventData>>,
}

pub(crate) struct LookaheadPlan {
    lookahead_frames: usize,
    run_start: Instant,
    frames: Vec<PlannedFrame>,
}

struct PendingAnalysis {
    detection_count: u32,
    detections: Vec<MappedDetection>,
    elapsed_ms: f64,
    timing: FrameTiming,
}

enum InMemoryAdmission {
    Fit(ImageBudget),
    InsufficientMemory(String),
}

enum AdmittedLookahead {
    Disabled,
    InMemory(ImageBudget),
    TwoPass { rewind_position: u64 },
}

struct QueuedFrame {
    frame: Option<FrameSet>,
    pts_us: Option<i64>,
    detection_count: u32,
    detections: Vec<MappedDetection>,
    elapsed_ms: f64,
    timing: FrameTiming,
    #[cfg(feature = "gpu")]
    vram_slot: Option<usize>,
    retained_bytes: usize,
}

fn accept_timing(
    prev_pts: &mut Option<Option<i64>>,
    pts_us: Option<i64>,
    prev_cap: &mut Option<Option<CaptureTiming>>,
    capture: Option<&CaptureTiming>,
    cameras: usize,
) -> Result<(), SourceError> {
    let pts_ok = matches!((*prev_pts, pts_us), (None, Some(t)) if t >= 0)
        || matches!((*prev_pts, pts_us), (Some(Some(last)), Some(t)) if t > last)
        || matches!((*prev_pts, pts_us), (None | Some(None), None));
    if !pts_ok {
        return Err(SourceError::Read {
            reason: "source presentation timestamps must be nonnegative, strictly increasing and consistently present or absent".into(),
        });
    }
    *prev_pts = Some(pts_us);

    if let Some(c) = capture {
        c.validate(cameras)
            .map_err(|reason| SourceError::Read { reason })?;
    }
    let cap_ok = match (prev_cap.as_ref(), capture) {
        (None, _) | (Some(None), None) => true,
        (Some(Some(last)), Some(next)) => {
            last.max_age_us == next.max_age_us
                && next.at_us >= last.at_us
                && (next.max_age_us.is_none() || next.at_us > last.at_us)
                && last
                    .times_us
                    .iter()
                    .zip(&next.times_us)
                    .all(|(p, c)| c >= p)
        }
        _ => false,
    };
    if !cap_ok {
        return Err(SourceError::Read {
            reason: "capture timing must remain ordered, with consistent availability and age policy; bounded assessment time must advance".into(),
        });
    }
    if let (Some(Some(last)), Some(next)) = (prev_cap.as_mut(), capture) {
        last.times_us.clone_from(&next.times_us);
        last.at_us = next.at_us;
    } else {
        *prev_cap = Some(capture.cloned());
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn finish_native_reads<T>(
    result: Result<T, SessionError>,
    guard: Option<crate::gpu::importer::NativeReadGuard<'_>>,
) -> (Result<T, SessionError>, Duration) {
    let t0 = Instant::now();
    let done = match guard {
        Some(g) => {
            crate::profile_scope!("native_read_sync");
            g.finish().map_err(SessionError::ZeroCopy)
        }
        None => Ok(()),
    };
    (result.and_then(|v| done.map(|()| v)), t0.elapsed())
}

impl Session {
    fn validate_source_frame(&self, frame: &FrameSet) -> Result<(), SessionError> {
        frame
            .validate_host_images(self.source_sizes())
            .map_err(SessionError::Config)?;
        let streams = match frame {
            FrameSet::Yuv420p(c) => c.len(),
            FrameSet::Nv12(c) => c.len(),
            FrameSet::P010(c) => c.len(),
            #[cfg(any(
                target_os = "linux",
                all(
                    feature = "gpu",
                    any(target_os = "macos", target_os = "ios", target_os = "windows")
                )
            ))]
            FrameSet::Native(native) => {
                if matches!(self.executor, Executor::Cpu(_)) {
                    return Err(SessionError::Config(
                        "native resident frames require a GPU executor".into(),
                    ));
                }
                native
                    .validate(
                        self.source_sizes(),
                        #[cfg(feature = "gpu")]
                        &self.gpu_pixel_formats,
                    )
                    .map_err(SessionError::Config)?
            }
        };
        let expected = self.stream_layout().stream_count();
        if streams != expected {
            return Err(SessionError::Config(format!(
                "expected {expected} source streams, got {streams}"
            )));
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn check_native_vram_budget(
        &mut self,
        lookahead: usize,
        fps: f64,
        pool_size: usize,
        per_slot: usize,
        required: usize,
    ) -> Result<Option<String>, SessionError> {
        let already_admitted = self
            .admitted_native_lookahead
            .as_ref()
            .is_some_and(|(n, fmts)| *n == lookahead && *fmts == self.gpu_pixel_formats)
            || self.gpu_exec_ref().importer.has_lookahead_pool();
        if already_admitted {
            return Ok(None);
        }
        if self.delivery_format() == crate::sink::DeliveryFormat::P010 {
            self.gpu_exec().prepare_delivery()?;
        }
        if let Some(vram) = crate::gpu::lookahead_memory_budget(&self.gpu_exec_ref().gpu) {
            if !vram.unified_memory {
                let total_based =
                    (vram.total_bytes as f64 * crate::lookahead::DISCRETE_BUDGET_FRACTION) as u64;
                if (vram.usable_bytes as u64) < total_based {
                    log::warn!(
                        "Low free VRAM ({:.2}/{:.2} GB free); capping lookahead budget to {:.2} GB (keeping {:.2} GB reserve)",
                        vram.reported_free_bytes as f64 / 1e9,
                        vram.total_bytes as f64 / 1e9,
                        vram.usable_bytes as f64 / 1e9,
                        crate::lookahead::DISCRETE_FREE_RESERVE_BYTES as f64 / 1e9,
                    );
                }
            }
            log::info!(
                "VRAM budget: {:.2}/{:.2} GB ({:.2} GB free); lookahead needs {:.2} GB ({pool_size} slots)",
                vram.usable_bytes as f64 / 1e9,
                vram.total_bytes as f64 / 1e9,
                vram.reported_free_bytes as f64 / 1e9,
                required as f64 / 1e9,
            );
            if required > vram.usable_bytes {
                let fps = fps.max(1.0);
                let max_n = crate::lookahead::max_frames(per_slot, vram.usable_bytes);
                return Ok(Some(format!(
                    "not enough VRAM for {:.1}s lookahead (max <= {:.1}s; needs {:.1} GB, usable {:.1} GB)",
                    lookahead as f64 / fps,
                    max_n as f64 / fps,
                    required as f64 / 1e9,
                    vram.usable_bytes as f64 / 1e9,
                )));
            }
        }
        Ok(None)
    }

    #[cfg(feature = "gpu")]
    fn prepare_native_lookahead_pool(
        &mut self,
        source: &dyn FrameSource,
        lookahead: usize,
        fps: f64,
        image_budget: &mut ImageBudget,
    ) -> Result<Option<String>, SessionError> {
        #[cfg(not(target_os = "windows"))]
        let _ = source;
        let pool_size = crate::lookahead::pool_slots(lookahead).map_err(SessionError::Config)?;
        let bps: Vec<usize> = self
            .gpu_pixel_formats
            .iter()
            .map(|f| f.bytes_per_sample())
            .collect();
        let per_slot = crate::lookahead::image_bytes_per_camera(self.source_sizes(), &bps)
            .map_err(SessionError::Config)?;
        let required = per_slot
            .checked_mul(pool_size)
            .ok_or_else(|| SessionError::Config("lookahead pool byte size overflow".into()))?;
        // A prior immediate or two-pass run may leave a 2-slot immediate D3D11 staging
        // pool allocated without an admitted lookahead pool; drain and release it before
        // validating or allocating a new lookahead pool.
        if self.admitted_native_lookahead.is_none()
            && self.gpu_exec_ref().importer.has_lookahead_pool()
        {
            self.gpu_exec()
                .importer
                .finish_run()
                .map_err(SessionError::ZeroCopy)?;
            self.gpu_exec().importer.clear_staging();
        }
        self.gpu_exec_ref()
            .importer
            .validate_lookahead_pool(self.source_sizes(), pool_size, &self.gpu_pixel_formats)
            .map_err(SessionError::Config)?;
        if let Some(reason) =
            self.check_native_vram_budget(lookahead, fps, pool_size, per_slot, required)?
        {
            return Ok(Some(reason));
        }
        if let Err(error) = image_budget.retain(required) {
            let max_frames = crate::lookahead::max_frames(per_slot, self.lookahead_memory_bytes);
            return Ok(Some(format!(
                "{error}; requested {lookahead} frames, fits at most {max_frames}"
            )));
        }
        let formats = self.gpu_pixel_formats.clone();
        if let Err(error) = self.gpu_exec().create_lookahead_pool(pool_size, &formats) {
            return Ok(Some(error));
        }
        #[cfg(target_os = "windows")]
        if let Some(device) = source.d3d11_device() {
            if let Err(error) = self.gpu_exec().bind_d3d11_lookahead_device(&device) {
                self.gpu_exec().importer.clear_staging();
                return Ok(Some(error));
            }
        }
        self.admitted_native_lookahead = Some((lookahead, formats));
        Ok(None)
    }

    fn validate_run_source(&self, source: &dyn FrameSource) -> Result<f64, SessionError> {
        if source.info().layout != *self.stream_layout() {
            return Err(SessionError::Config(
                "source stream layout does not match the executor".into(),
            ));
        }
        if source.is_gpu_resident() && matches!(self.executor, Executor::Cpu(_)) {
            return Err(SessionError::Config(
                "native resident sources require a GPU executor".into(),
            ));
        }
        let fps = source.info().fps;
        let frame_secs = (1.0 / fps) as f32;
        if !(fps.is_finite() && fps > 0.0 && frame_secs.is_finite() && frame_secs > 0.0) {
            return Err(SessionError::Config(format!(
                "source frame rate must be finite and positive, got {fps}"
            )));
        }
        Ok(fps)
    }

    fn try_admit_in_memory(
        &mut self,
        source: &dyn FrameSource,
        lookahead: usize,
        fps: f64,
    ) -> Result<InMemoryAdmission, SessionError> {
        #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
        let mut budget = match ImageBudget::new(self.lookahead_memory_bytes) {
            Ok(b) => b,
            Err(reason) => return Ok(InMemoryAdmission::InsufficientMemory(reason)),
        };
        #[cfg(feature = "gpu")]
        if source.is_gpu_resident() {
            if crate::gpu::importer::NativeImporter::uses_lookahead_pool() {
                if let Some(reason) =
                    self.prepare_native_lookahead_pool(source, lookahead, fps, &mut budget)?
                {
                    return Ok(InMemoryAdmission::InsufficientMemory(reason));
                }
                return Ok(InMemoryAdmission::Fit(budget));
            }
            let pool_size =
                crate::lookahead::pool_slots(lookahead).map_err(SessionError::Config)?;
            let bps: Vec<usize> = self
                .gpu_pixel_formats
                .iter()
                .map(|f| f.bytes_per_sample())
                .collect();
            let per_slot = crate::lookahead::image_bytes_per_camera(self.source_sizes(), &bps)
                .map_err(SessionError::Config)?;
            let required = per_slot
                .checked_mul(pool_size)
                .ok_or_else(|| SessionError::Config("lookahead image byte size overflow".into()))?;
            if let Some(reason) =
                self.check_native_vram_budget(lookahead, fps, pool_size, per_slot, required)?
            {
                return Ok(InMemoryAdmission::InsufficientMemory(reason));
            }
            let mut preflight = match ImageBudget::new(self.lookahead_memory_bytes) {
                Ok(b) => b,
                Err(reason) => return Ok(InMemoryAdmission::InsufficientMemory(reason)),
            };
            if let Err(error) = preflight.retain(required) {
                let max_frames =
                    crate::lookahead::max_frames(per_slot, self.lookahead_memory_bytes);
                return Ok(InMemoryAdmission::InsufficientMemory(format!(
                    "{error}; requested {lookahead} frames, budget fits at most {max_frames}"
                )));
            }
            self.admitted_native_lookahead = Some((lookahead, self.gpu_pixel_formats.clone()));
            return Ok(InMemoryAdmission::Fit(budget));
        }
        let _ = fps;
        let pool_size = crate::lookahead::pool_slots(lookahead).map_err(SessionError::Config)?;
        let bytes_per_sample = match source.sample_format() {
            crate::render::color::YuvSampleFormat::Unorm8 => 1,
            crate::render::color::YuvSampleFormat::P010 => 2,
        };
        let per_slot = crate::lookahead::image_bytes(self.source_sizes(), bytes_per_sample)
            .map_err(SessionError::Config)?;
        let required = per_slot
            .checked_mul(pool_size)
            .ok_or_else(|| SessionError::Config("lookahead image byte size overflow".into()))?;
        let mut preflight = match ImageBudget::new(self.lookahead_memory_bytes) {
            Ok(b) => b,
            Err(reason) => return Ok(InMemoryAdmission::InsufficientMemory(reason)),
        };
        if let Err(error) = preflight.retain(required) {
            let max_frames = crate::lookahead::max_frames(per_slot, self.lookahead_memory_bytes);
            return Ok(InMemoryAdmission::InsufficientMemory(format!(
                "{error}; requested {lookahead} frames, budget fits at most {max_frames}"
            )));
        }
        Ok(InMemoryAdmission::Fit(budget))
    }

    fn set_active_lookahead_strategy(&mut self, strategy: LookaheadStrategy) {
        self.lookahead_strategy = strategy;
        self.telemetry.set_lookahead_strategy(strategy);
    }

    fn admit_lookahead_budget(
        &mut self,
        source: &dyn FrameSource,
        fps: f64,
    ) -> Result<AdmittedLookahead, SessionError> {
        let lookahead = self.lookahead_frames;
        if lookahead == 0 {
            self.set_active_lookahead_strategy(LookaheadStrategy::Disabled);
            return Ok(AdmittedLookahead::Disabled);
        }
        #[cfg(feature = "gpu")]
        if self.executor.gpu().is_some() {
            let formats = source.gpu_pixel_formats();
            if formats.len() != self.stream_layout().stream_count() {
                return Err(SessionError::Config(format!(
                    "expected {} GPU pixel format(s), got {}",
                    self.stream_layout().stream_count(),
                    formats.len()
                )));
            }
            self.gpu_pixel_formats = formats;
        }
        let rewind_position = (!source.is_live())
            .then(|| source.seek_position())
            .flatten();

        match self.lookahead_mode {
            LookaheadMode::TwoPass => {
                let Some(pos) = rewind_position else {
                    return Err(SessionError::Config(
                        "two-pass lookahead requires a seekable, non-live source".into(),
                    ));
                };
                #[cfg(feature = "gpu")]
                if let Some(exec) = self.executor.gpu_mut() {
                    exec.importer.clear_staging();
                    self.admitted_native_lookahead = None;
                }
                self.set_active_lookahead_strategy(LookaheadStrategy::TwoPass);
                Ok(AdmittedLookahead::TwoPass {
                    rewind_position: pos,
                })
            }
            LookaheadMode::InMemory => match self.try_admit_in_memory(source, lookahead, fps)? {
                InMemoryAdmission::Fit(budget) => {
                    self.set_active_lookahead_strategy(LookaheadStrategy::InMemory);
                    Ok(AdmittedLookahead::InMemory(budget))
                }
                InMemoryAdmission::InsufficientMemory(reason) => Err(SessionError::Config(reason)),
            },
            LookaheadMode::Auto => match self.try_admit_in_memory(source, lookahead, fps)? {
                InMemoryAdmission::Fit(budget) => {
                    self.set_active_lookahead_strategy(LookaheadStrategy::InMemory);
                    Ok(AdmittedLookahead::InMemory(budget))
                }
                InMemoryAdmission::InsufficientMemory(reason) => {
                    if let Some(pos) = rewind_position {
                        #[cfg(feature = "gpu")]
                        if let Some(exec) = self.executor.gpu_mut() {
                            exec.importer.clear_staging();
                            self.admitted_native_lookahead = None;
                        }
                        log::info!("Lookahead: {reason}; switching to two-pass execution");
                        self.set_active_lookahead_strategy(LookaheadStrategy::TwoPass);
                        Ok(AdmittedLookahead::TwoPass {
                            rewind_position: pos,
                        })
                    } else {
                        Err(SessionError::Config(reason))
                    }
                }
            },
        }
    }

    fn prepare_run_source_state(&mut self, source: &dyn FrameSource) -> Result<f64, SessionError> {
        let fps = self.validate_run_source(source)?;
        self.telemetry.start();
        self.telemetry.set_nominal_fps(fps);
        self.telemetry.set_source_live(source.is_live());
        self.sync_sink_windows();
        self.expire_finished_sinks();
        #[cfg(feature = "gpu")]
        if self.executor.gpu().is_some() {
            let formats = source.gpu_pixel_formats();
            if formats.len() != self.stream_layout().stream_count() {
                return Err(SessionError::Config(format!(
                    "expected {} GPU pixel format(s), got {}",
                    self.stream_layout().stream_count(),
                    formats.len()
                )));
            }
            self.gpu_pixel_formats = formats;
            self.delivery_delay_frames = crate::gpu::yuv_converter::YuvConverter::LATENCY_FRAMES;
            if !source.is_gpu_resident() {
                self.gpu_exec().importer.clear_staging();
                self.admitted_native_lookahead = None;
            }
        }
        let color = source.yuv_color();
        self.set_source_color(color);
        let delivery_matrix =
            crate::render::color::effective_delivery_matrix(color, self.output_color_mode());
        self.delivery_color = crate::render::color::YuvColor::delivery(delivery_matrix);
        self.set_camera_rotations(&source.camera_rotations())?;
        self.clear_detection_cache();
        Ok(fps)
    }

    /// Validate lookahead memory/VRAM admission and resolve the active strategy
    /// (`Disabled`, `InMemory`, or `TwoPass`) before opening output sinks.
    pub fn prepare_lookahead(&mut self, source: &dyn FrameSource) -> Result<(), SessionError> {
        let fps = self.validate_run_source(source)?;
        self.admit_lookahead_budget(source, fps)?;
        Ok(())
    }

    /// Execute Pass 1 of two-pass lookahead independently, storing the resulting pose
    /// trajectory on this session and rewinding `source` to its starting cursor.
    ///
    /// Useful when a consumer needs to wrap `source` with a pass-2-only decorator
    /// (such as host-side replay recording) between analysis and rendering. Returns
    /// `frames_processed` equal to the number of frames planned for Pass 2; [`Self::frame_count`]
    /// stays unchanged until Pass 2 renders via [`Self::run`].
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "session_analyze_lookahead")
    )]
    pub fn analyze_lookahead(
        &mut self,
        source: &mut dyn FrameSource,
        frame_limit: u64,
        interrupted: &AtomicBool,
        mut on_progress: Option<ProgressCallback>,
    ) -> Result<RunResult, SessionError> {
        let fps = self.prepare_run_source_state(source)?;
        let frame_secs = (1.0 / fps) as f32;
        let lookahead = self.lookahead_frames;
        self.active_lookahead_frames = lookahead;
        let rewind_position = match self.admit_lookahead_budget(source, fps)? {
            AdmittedLookahead::TwoPass { rewind_position } => rewind_position,
            _ => {
                return Err(SessionError::Config(
                    "analyze_lookahead requires two-pass lookahead strategy".into(),
                ));
            }
        };

        let start = Instant::now();
        let upstream_before = source.upstream_stats();
        self.telemetry.begin_run(start);
        self.telemetry
            .set_detection_interval(self.detection_interval);

        let res = source
            .seek_exact(rewind_position)
            .map_err(SessionError::Source)
            .and_then(|()| {
                self.run_analysis_pass_inner(
                    source,
                    lookahead,
                    frame_limit,
                    frame_secs,
                    start,
                    interrupted,
                    &mut on_progress,
                )
            });

        let res = res.and_then(|(plan, completion)| {
            let planned_count = plan.frames.len() as u64;
            if completion == RunCompletion::Completed && planned_count > 0 {
                source.seek_exact(rewind_position)?;
                self.pending_lookahead_plan = Some(plan);
            }
            Ok(RunResult {
                frames_processed: planned_count,
                completion,
            })
        });

        self.record_upstream_delta(source, upstream_before);
        self.telemetry.finish_run(start.elapsed());
        res
    }

    fn record_upstream_delta(
        &mut self,
        source: &dyn FrameSource,
        upstream_before: Option<crate::telemetry::UpstreamDecodeStats>,
    ) {
        if let Some(upstream_after) = source.upstream_stats() {
            let delta = match upstream_before {
                Some(before) => upstream_after.saturating_sub(before),
                None => upstream_after,
            };
            self.telemetry.record_upstream_stats(delta);
        }
    }

    fn prepare_immediate_native(
        &mut self,
        images: &FrameSet,
        seq: u64,
    ) -> Result<Duration, SessionError> {
        let _ = (images, seq);
        #[cfg(all(
            feature = "gpu",
            any(
                target_os = "linux",
                target_os = "macos",
                target_os = "ios",
                target_os = "windows"
            )
        ))]
        if let FrameSet::Native(native) = images {
            let formats = self.gpu_pixel_formats.clone();
            if let Some(exec) = self.executor.gpu_mut() {
                let t0 = Instant::now();
                if exec
                    .importer
                    .prepare_immediate(
                        &exec.gpu,
                        &exec.stream_layout.stream_sizes,
                        native,
                        seq,
                        0,
                        &formats,
                    )
                    .map_err(SessionError::ZeroCopy)?
                {
                    return Ok(t0.elapsed());
                }
            }
        }
        Ok(Duration::ZERO)
    }

    fn acquire_validated_frame(
        &mut self,
        source: &mut dyn FrameSource,
        frame_t0: Instant,
        prev_pts: &mut Option<Option<i64>>,
        prev_cap: &mut Option<Option<CaptureTiming>>,
    ) -> Result<Option<(SourceFrame, Duration, Duration)>, SessionError> {
        let Some(frame) = source.next_frame()? else {
            return Ok(None);
        };
        let raw_source_wait = frame_t0.elapsed();
        let replay = source.take_last_replay_duration().min(raw_source_wait);
        let source_wait = raw_source_wait.saturating_sub(replay);
        self.telemetry.record_frame_acquired();
        accept_timing(
            prev_pts,
            frame.pts_us,
            prev_cap,
            frame.capture.as_ref(),
            self.stream_layout().stream_count(),
        )?;
        self.validate_source_frame(&frame.images)?;
        Ok(Some((frame, source_wait, replay)))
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

        #[allow(unused_mut)]
        let mut result = (|| -> Result<(LookaheadPlan, RunCompletion), SessionError> {
            while (!eof || !pending.is_empty())
                && (planned.len() as u64) < remaining_limit
                && completion != RunCompletion::Cancelled
            {
                if interrupted.load(Ordering::Relaxed) {
                    completion = RunCompletion::Cancelled;
                    break;
                }
                if !eof && pending.len() < capacity {
                    let frame_t0 = Instant::now();
                    let next = {
                        crate::profile_scope!("wait_decode_pass1");
                        self.acquire_validated_frame(
                            source,
                            frame_t0,
                            &mut prev_pts,
                            &mut prev_cap,
                        )?
                    };
                    let Some((
                        SourceFrame {
                            images, capture, ..
                        },
                        source_wait,
                        replay,
                    )) = next
                    else {
                        if interrupted.load(Ordering::Relaxed) {
                            completion = RunCompletion::Cancelled;
                        }
                        eof = true;
                        continue;
                    };
                    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

                    let seq = produce_count;
                    let due = self.detection_due(seq);
                    #[cfg(feature = "gpu")]
                    let native_reads = due
                        .then(|| {
                            self.executor.gpu().and_then(|e| {
                                crate::gpu::importer::NativeImporter::begin_reads(&e.gpu, &images)
                            })
                        })
                        .flatten();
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
                        finish_native_reads(detect_res, native_reads);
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

                    let (world, detection, detection_ran, tracking) = detect_res?;
                    let detections = if self.event_sink.is_some() {
                        self.last_detections.clone()
                    } else {
                        Vec::new()
                    };
                    pending.push_back(PendingAnalysis {
                        detection_count: self.last_detections.len() as u32,
                        detections,
                        elapsed_ms,
                        timing: FrameTiming {
                            source_wait,
                            upload,
                            detection,
                            detection_ran,
                            tracking,
                            native_sync,
                            replay,
                            total: frame_t0.elapsed(),
                            ..Default::default()
                        },
                    });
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
                let pan_idx = planned.len() as u64;
                let pan_t0 = Instant::now();
                let world_pose = self.decide_pose_with_lookahead(
                    &oldest_world,
                    futures,
                    pan_idx,
                    oldest.elapsed_ms,
                );
                let pan_elapsed = pan_t0.elapsed();
                oldest.timing.tracking += pan_elapsed;
                oldest.timing.total += pan_elapsed;

                let active_tracks = oldest_world.players.len() as u32;
                let ball_present = oldest_world
                    .ball
                    .as_ref()
                    .is_some_and(|b| b.state != TrackState::Lost);
                let event_data = self.event_sink.is_some().then(|| {
                    let panner_debug = self
                        .panner
                        .as_ref()
                        .and_then(|p| p.debug_event(base_frame_index + pan_idx));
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
                    ball_present,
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
                    lookahead_frames: lookahead,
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
        #[cfg(feature = "gpu")]
        if let Some(exec) = self.executor.gpu_mut()
            && let Err(error) = exec.importer.finish_run()
        {
            if result.is_ok() {
                result = Err(SessionError::ZeroCopy(error));
            } else {
                log::error!("{error}");
            }
        }
        result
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
        let run_start = plan.run_start;
        let (mut completion, mut prev_pts, mut prev_cap) = (RunCompletion::Completed, None, None);

        #[allow(unused_mut)]
        let mut result = (|| -> Result<RunResult, SessionError> {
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

                #[cfg(feature = "gpu")]
                let native_reads = self.executor.gpu().and_then(|e| {
                    crate::gpu::importer::NativeImporter::begin_reads(&e.gpu, &images)
                });
                let upload = self.prepare_immediate_native(&images, self.frame_count)?;

                self.requested_world_pose = planned.world_pose;
                self.telemetry.record_detections(
                    planned.detection_count,
                    planned.active_tracks,
                    planned.ball_present,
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
                let mut timing = planned.timing;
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

        #[cfg(feature = "gpu")]
        if let Some(exec) = self.executor.gpu_mut()
            && let Err(error) = exec.importer.finish_run()
        {
            if result.is_ok() {
                result = Err(SessionError::ZeroCopy(error));
            } else {
                log::error!("{error}");
            }
        }
        result
    }

    /// Batch-process frames from `source` into attached sinks (`lookahead = 0` or `> 0`).
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "session_run")
    )]
    pub fn run(
        &mut self,
        source: &mut dyn FrameSource,
        frame_limit: u64,
        interrupted: &AtomicBool,
        mut on_progress: Option<ProgressCallback>,
    ) -> Result<RunResult, SessionError> {
        let fps = self.prepare_run_source_state(source)?;
        let frame_secs = (1.0 / fps) as f32;

        if let Some(plan) = self.pending_lookahead_plan.take() {
            self.active_lookahead_frames = plan.lookahead_frames;
            self.set_active_lookahead_strategy(LookaheadStrategy::TwoPass);
            let start = Instant::now();
            let upstream_before = source.upstream_stats();
            self.telemetry.begin_run(start);
            self.telemetry
                .set_detection_interval(self.detection_interval);
            let result = self.run_planned_pass_inner(
                source,
                plan,
                frame_limit,
                frame_secs,
                interrupted,
                &mut on_progress,
            );
            self.record_upstream_delta(source, upstream_before);
            self.telemetry.finish_run(start.elapsed());
            return result;
        }

        let lookahead = self.lookahead_frames;
        self.active_lookahead_frames = lookahead;
        let admitted = self.admit_lookahead_budget(source, fps)?;

        if let AdmittedLookahead::TwoPass { rewind_position } = admitted {
            let start = Instant::now();
            let upstream_before = source.upstream_stats();
            self.telemetry.begin_run(start);
            self.telemetry
                .set_detection_interval(self.detection_interval);
            let pass1 = source
                .seek_exact(rewind_position)
                .map_err(SessionError::Source)
                .and_then(|()| {
                    self.run_analysis_pass_inner(
                        source,
                        lookahead,
                        frame_limit,
                        frame_secs,
                        start,
                        interrupted,
                        &mut on_progress,
                    )
                });
            let result = match pass1 {
                Ok((_plan, RunCompletion::Cancelled)) => Ok(RunResult {
                    frames_processed: self.frame_count,
                    completion: RunCompletion::Cancelled,
                }),
                Ok((plan, RunCompletion::Completed)) if plan.frames.is_empty() => Ok(RunResult {
                    frames_processed: self.frame_count,
                    completion: RunCompletion::Completed,
                }),
                Ok((plan, RunCompletion::Completed)) => match source.seek_exact(rewind_position) {
                    Ok(()) => self.run_planned_pass_inner(
                        source,
                        plan,
                        frame_limit,
                        frame_secs,
                        interrupted,
                        &mut on_progress,
                    ),
                    Err(error) => Err(SessionError::Source(error)),
                },
                Err(error) => Err(error),
            };
            self.record_upstream_delta(source, upstream_before);
            self.telemetry.finish_run(start.elapsed());
            return result;
        }

        let mut image_budget = match admitted {
            AdmittedLookahead::Disabled => None,
            AdmittedLookahead::InMemory(budget) => Some(budget),
            AdmittedLookahead::TwoPass { .. } => unreachable!(),
        };
        let capacity = lookahead
            .checked_add(1)
            .ok_or_else(|| SessionError::Config("lookahead capacity overflow".into()))?;

        let (start, first_output) = (Instant::now(), self.frame_count);
        let upstream_before = source.upstream_stats();
        self.telemetry.begin_run(start);
        self.telemetry
            .set_detection_interval(self.detection_interval);
        let (mut completion, mut prev_pts, mut prev_cap) = (RunCompletion::Completed, None, None);
        let (mut queue, mut produce_count, mut eof) = (VecDeque::<QueuedFrame>::new(), 0u64, false);
        // Parallel deque of future WorldStates so `make_contiguous()` hands a borrowed
        // `&[WorldState]` slice to `Panner::decide_with_lookahead` with zero per-frame clones.
        let initial_world_cap = if lookahead > 0 {
            capacity.min(256).saturating_mul(2)
        } else {
            0
        };
        let mut worlds = VecDeque::<WorldState>::with_capacity(initial_world_cap);

        #[allow(unused_mut)]
        let mut result = (|| -> Result<RunResult, SessionError> {
            while (!eof || !queue.is_empty())
                && self.frame_count < frame_limit
                && completion != RunCompletion::Cancelled
            {
                if interrupted.load(Ordering::Relaxed) {
                    completion = RunCompletion::Cancelled;
                    break;
                }
                if !eof && queue.len() < capacity {
                    let frame_t0 = Instant::now();
                    let next = {
                        crate::profile_scope!("wait_decode");
                        self.acquire_validated_frame(
                            source,
                            frame_t0,
                            &mut prev_pts,
                            &mut prev_cap,
                        )?
                    };
                    let Some((
                        SourceFrame {
                            images,
                            pts_us,
                            capture,
                        },
                        source_wait,
                        replay,
                    )) = next
                    else {
                        if interrupted.load(Ordering::Relaxed) {
                            completion = RunCompletion::Cancelled;
                        }
                        eof = true;
                        continue;
                    };
                    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

                    let retained_bytes = if let Some(budget) = image_budget.as_mut() {
                        let bytes = images
                            .retained_image_bytes()
                            .map_err(SessionError::Config)?;
                        budget.retain(bytes).map_err(|error| {
                            let max_n =
                                crate::lookahead::max_frames(bytes, self.lookahead_memory_bytes);
                            SessionError::Config(format!(
                                "{error}; requested {lookahead} frames, budget fits at most {max_n}"
                            ))
                        })?;
                        bytes
                    } else {
                        0
                    };

                    #[cfg(feature = "gpu")]
                    let native_reads = self.executor.gpu().and_then(|e| {
                        crate::gpu::importer::NativeImporter::begin_reads(&e.gpu, &images)
                    });
                    let seq = if lookahead == 0 {
                        self.frame_count
                    } else {
                        produce_count
                    };

                    #[cfg(feature = "gpu")]
                    let (upload, vram_slot) = if lookahead > 0 {
                        let t0 = Instant::now();
                        let slot = self.copy_to_vram_pool(&images, seq)?;
                        (t0.elapsed(), slot)
                    } else {
                        (self.prepare_immediate_native(&images, seq)?, None)
                    };
                    #[cfg(not(feature = "gpu"))]
                    let upload = Duration::ZERO;

                    let detect_res =
                        (|| -> Result<(WorldState, Duration, bool, Duration), SessionError> {
                            let (expiry, det, det_ran) = self.run_source_detection(
                                &images,
                                seq,
                                capture.as_ref(),
                                frame_secs,
                            )?;
                            let t0 = Instant::now();
                            let world = if lookahead > 0 || self.panner.is_some() {
                                self.update_trackers(seq, elapsed_ms)
                            } else {
                                self.fresh_cameras.clear();
                                WorldState::default()
                            };
                            Ok((world, det, det_ran, expiry + t0.elapsed()))
                        })();
                    let make_item = |detection_count,
                                     detections,
                                     detection,
                                     detection_ran,
                                     tracking,
                                     native_sync,
                                     total| QueuedFrame {
                        frame: None,
                        pts_us,
                        detection_count,
                        detections,
                        elapsed_ms,
                        timing: FrameTiming {
                            source_wait,
                            upload,
                            detection,
                            detection_ran,
                            tracking,
                            native_sync,
                            replay,
                            total,
                            ..Default::default()
                        },
                        #[cfg(feature = "gpu")]
                        vram_slot,
                        retained_bytes,
                    };
                    if lookahead > 0 {
                        #[cfg(feature = "gpu")]
                        let (detect_res, native_sync) =
                            finish_native_reads(detect_res, native_reads);
                        #[cfg(not(feature = "gpu"))]
                        let native_sync = Duration::ZERO;
                        let (world, detection, detection_ran, tracking) = match detect_res {
                            Ok(v) => v,
                            Err(error) => {
                                #[cfg(feature = "gpu")]
                                if let Some(slot) = vram_slot {
                                    self.gpu_exec().importer.release_staged_slot(slot);
                                }
                                return Err(error);
                            }
                        };
                        let detections = if self.event_sink.is_some() {
                            self.last_detections.clone()
                        } else {
                            Vec::new()
                        };
                        let mut item = make_item(
                            self.last_detections.len() as u32,
                            detections,
                            detection,
                            detection_ran,
                            tracking,
                            native_sync,
                            frame_t0.elapsed(),
                        );
                        #[cfg(feature = "gpu")]
                        {
                            item.frame = vram_slot.is_none().then_some(images);
                        }
                        #[cfg(not(feature = "gpu"))]
                        {
                            item.frame = Some(images);
                        }
                        queue.push_back(item);
                        worlds.push_back(world);
                        produce_count += 1;
                    } else {
                        let (world, detection, detection_ran, tracking) = detect_res?;
                        let detections = if self.event_sink.is_some() {
                            self.last_detections.clone()
                        } else {
                            Vec::new()
                        };
                        let item = make_item(
                            self.last_detections.len() as u32,
                            detections,
                            detection,
                            detection_ran,
                            tracking,
                            Duration::ZERO,
                            Duration::ZERO,
                        );
                        self.consume_queued(
                            item,
                            world,
                            Some(&images),
                            &[],
                            self.frame_count,
                            frame_t0,
                            start,
                            frame_secs,
                            false,
                            &mut on_progress,
                            #[cfg(feature = "gpu")]
                            native_reads,
                        )?;
                    }
                    continue;
                }
                let Some(mut oldest) = queue.pop_front() else {
                    break;
                };
                let oldest_world = worlds
                    .pop_front()
                    .expect("lookahead world queue stays in lockstep with frame queue");
                let (retained, frame) = (oldest.retained_bytes, oldest.frame.take());
                let futures = worlds.make_contiguous();
                let pan_idx = self.frame_count - first_output;
                self.consume_queued(
                    oldest,
                    oldest_world,
                    frame.as_ref(),
                    futures,
                    pan_idx,
                    Instant::now(),
                    start,
                    frame_secs,
                    true,
                    &mut on_progress,
                    #[cfg(feature = "gpu")]
                    None,
                )?;
                if let Some(budget) = image_budget.as_mut() {
                    budget.release(retained);
                }
            }
            Ok(RunResult {
                frames_processed: self.frame_count,
                completion,
            })
        })();

        worlds.clear();

        let discarded = queue.len() as u64;
        if discarded > 0 {
            self.telemetry.record_lookahead_discarded(discarded);
        }
        while let Some(frame) = queue.pop_front() {
            #[cfg(feature = "gpu")]
            if let Some(slot) = frame.vram_slot {
                self.gpu_exec().importer.release_staged_slot(slot);
            }
            #[cfg(not(feature = "gpu"))]
            let _ = frame;
        }
        #[cfg(feature = "gpu")]
        if let Some(exec) = self.executor.gpu_mut()
            && let Err(error) = exec.importer.finish_run()
        {
            if result.is_ok() {
                result = Err(SessionError::ZeroCopy(error));
            } else {
                log::error!("{error}");
            }
        }
        self.record_upstream_delta(source, upstream_before);
        self.telemetry.finish_run(start.elapsed());
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn consume_queued(
        &mut self,
        mut item: QueuedFrame,
        world: WorldState,
        frame: Option<&FrameSet>,
        futures: &[WorldState],
        pan_index: u64,
        frame_t0: Instant,
        start: Instant,
        frame_secs: f32,
        buffered: bool,
        on_progress: &mut Option<ProgressCallback>,
        #[cfg(feature = "gpu")] native_reads: Option<crate::gpu::importer::NativeReadGuard<'_>>,
    ) -> Result<(), SessionError> {
        let pan_t0 = Instant::now();
        let has_panner = self.panner.is_some();
        let pose = self.decide_pose_with_lookahead(&world, futures, pan_index, item.elapsed_ms);
        item.timing.tracking += pan_t0.elapsed();

        self.telemetry.record_detections(
            item.detection_count,
            world.players.len() as u32,
            world
                .ball
                .as_ref()
                .is_some_and(|b| b.state != TrackState::Lost),
        );
        self.emit_ai_events(
            Some(if buffered {
                start.elapsed().as_secs_f64() * 1000.0
            } else {
                item.elapsed_ms
            }),
            item.elapsed_ms,
            item.detections,
            (buffered || has_panner).then_some((world, pose)),
        );
        #[cfg(feature = "gpu")]
        {
            self.current_vram_slot = item.vram_slot;
        }
        let result = self.finish_step_render(
            frame,
            item.pts_us,
            frame_secs,
            item.timing,
            frame_t0,
            start,
            RunPhase::Standard,
            on_progress,
            #[cfg(feature = "gpu")]
            native_reads,
        );
        #[cfg(feature = "gpu")]
        {
            if let Some(slot) = item.vram_slot {
                self.gpu_exec().importer.release_staged_slot(slot);
            }
            self.current_vram_slot = None;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_step_render(
        &mut self,
        frame: Option<&FrameSet>,
        pts_us: Option<i64>,
        frame_secs: f32,
        mut timing: FrameTiming,
        frame_t0: Instant,
        start: Instant,
        phase: RunPhase,
        on_progress: &mut Option<ProgressCallback>,
        #[cfg(feature = "gpu")] native_reads: Option<crate::gpu::importer::NativeReadGuard<'_>>,
    ) -> Result<(), SessionError> {
        let t0 = Instant::now();
        let pose = {
            crate::profile_scope!("advance_render_pose");
            self.advance_render_pose(frame_secs)?
        };
        timing.tracking += t0.elapsed();

        let render_res = match frame {
            #[cfg(feature = "gpu")]
            None if self.current_vram_slot.is_some() => {
                self.render_staged_frame_timed(self.current_vram_slot.unwrap(), pose, pts_us)
            }
            #[cfg(all(
                feature = "gpu",
                any(
                    target_os = "linux",
                    target_os = "macos",
                    target_os = "ios",
                    target_os = "windows"
                )
            ))]
            Some(FrameSet::Native(native)) => self.render_native_frame_timed(native, pose, pts_us),
            Some(frame) => self.render_frame_timed(frame, pose, pts_us),
            None => Err(SessionError::Config(
                "missing staged input for rendering".into(),
            )),
        };
        #[cfg(feature = "gpu")]
        let (render_res, native_sync) = finish_native_reads(render_res, native_reads);
        #[cfg(not(feature = "gpu"))]
        let native_sync = Duration::ZERO;

        let render = render_res?;
        timing.upload += render.upload;
        timing.stitch = render.stitch;
        timing.readback = render.readback;
        timing.native_sync += native_sync;
        timing.replay += render.replay;
        timing.submit = render.submit;
        timing.sink_wait = render.sink_wait;
        timing.pacing_wait = render.pacing_wait;
        timing.output_delivered = render.output_delivered;
        timing.total += frame_t0.elapsed();
        self.telemetry.record_frame(timing);
        self.publish_telemetry(false);
        if let Some(cb) = on_progress.as_mut() {
            cb(&FrameProgress {
                frames_completed: self.frame_count,
                elapsed: start.elapsed(),
                phase,
            });
        }
        Ok(())
    }
}
