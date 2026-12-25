//! Unified batch processing loop for [`Session`], handling both `lookahead = 0` and `lookahead > 0`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::Session;
use super::types::{
    FrameProgress, LookaheadMode, LookaheadPolicy, ProgressCallback, RunCompletion, RunPhase,
    RunResult, SessionError,
};
use crate::detect::mapped_detection::MappedDetection;
use crate::detect::tracker::{TrackState, WorldState};
use crate::lookahead::ImageBudget;
use crate::source::{CaptureTiming, FrameSet, FrameSource, SourceError, SourceFrame};
use crate::telemetry::FrameTiming;

enum InMemoryAdmission {
    Fit(ImageBudget),
    InsufficientMemory(String),
}

enum PacketRingAdmission {
    Fit(usize),
    Unavailable(String),
}

enum AdmittedLookahead {
    Disabled,
    InMemory(ImageBudget),
    PacketRing { max_bytes: usize },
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
pub(super) fn finish_native_reads<T>(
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
    pub(super) fn validate_source_frame(&self, frame: &FrameSet) -> Result<(), SessionError> {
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
                if !self.executor.accepts_native_frames() {
                    return Err(SessionError::Config(
                        "native resident frames require a GPU or native-capable custom executor"
                            .into(),
                    ));
                }
                native
                    .validate(
                        self.source_sizes(),
                        #[cfg(feature = "gpu")]
                        self.executor
                            .gpu()
                            .map(|_| self.gpu_pixel_formats.as_slice()),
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
    #[allow(clippy::too_many_arguments)]
    fn check_native_vram_budget(
        &mut self,
        source: &dyn FrameSource,
        lookahead: usize,
        fps: f64,
        pool_size: usize,
        per_slot: usize,
        required: usize,
        from_prepare: bool,
    ) -> Result<Option<String>, SessionError> {
        let decoder_reserve = source.estimated_decoder_memory_bytes();
        let uses_pool = crate::gpu::importer::NativeImporter::uses_lookahead_pool();
        let has_live_pool = uses_pool && self.gpu_exec_ref().importer.has_lookahead_pool();
        let has_allocated_pool =
            uses_pool && self.gpu_exec_ref().importer.has_allocated_lookahead_pool();

        // Scope cached admission reuse strictly to the single `run()` immediately
        // following `prepare_lookahead()` (when the caller may have already started
        // decoders between prepare and run) and only when lookahead, formats, decoder
        // reserve, and bound D3D11 device still match. Every subsequent prepare or
        // run re-samples live GPU and host memory.
        if !from_prepare {
            #[cfg(target_os = "windows")]
            let device_matches = !uses_pool
                || (has_allocated_pool
                    && self
                        .gpu_exec_ref()
                        .importer
                        .matches_d3d11_device(source.d3d11_device().as_ref()));
            #[cfg(not(target_os = "windows"))]
            let device_matches = true;

            if device_matches
                && let Some(prev) = self.admitted_native_lookahead.as_mut()
                && prev.prepared_for_next_run
                && prev.lookahead == lookahead
                && prev.formats == self.gpu_pixel_formats
                && decoder_reserve <= prev.decoder_reserve
                && (!uses_pool || has_live_pool)
            {
                prev.prepared_for_next_run = false;
                return Ok(None);
            }
        }
        if self.delivery_format() == crate::sink::DeliveryFormat::P010 {
            self.gpu_exec().prepare_delivery()?;
        }
        let vram = match crate::gpu::lookahead_memory_budget(&self.gpu_exec_ref().gpu) {
            Ok(Some(vram)) => vram,
            Ok(None) => return Ok(None),
            Err(reason) => return Ok(Some(reason)),
        };
        // Credit only bytes actually allocated by a live pool recorded during a prior
        // admission (never recomputing old pool size with new source formats).
        let resident_pool_bytes = if has_allocated_pool {
            self.admitted_native_lookahead
                .as_ref()
                .map_or(0, |prev| prev.allocated_bytes)
        } else {
            0
        };
        let effective_usable = vram.pool_allowance(resident_pool_bytes, decoder_reserve);
        if !vram.unified_memory {
            let total_based = (vram.gpu_budget_bytes() as f64
                * crate::lookahead::DISCRETE_BUDGET_FRACTION) as u64;
            let raw_pool = vram.pool_allowance(resident_pool_bytes, 0);
            if (raw_pool as u64) < total_based {
                log::warn!(
                    "Low free VRAM ({:.2}/{:.2} GB free); capping lookahead budget to {:.2} GB (keeping {:.2} GB reserve)",
                    vram.reported_free_bytes as f64 / 1e9,
                    vram.total_bytes as f64 / 1e9,
                    raw_pool as f64 / 1e9,
                    crate::lookahead::DISCRETE_FREE_RESERVE_BYTES as f64 / 1e9,
                );
            }
        }
        log::info!(
            "VRAM budget: {:.2}/{:.2} GB ({:.2} GB free, {:.2} GB decoder reserve -> {:.2} GB usable); lookahead needs {:.2} GB ({pool_size} slots)",
            vram.usable_bytes as f64 / 1e9,
            vram.total_bytes as f64 / 1e9,
            vram.reported_free_bytes as f64 / 1e9,
            decoder_reserve as f64 / 1e9,
            effective_usable as f64 / 1e9,
            required as f64 / 1e9,
        );
        if required > effective_usable {
            let fps = fps.max(1.0);
            let max_n = crate::lookahead::max_frames(per_slot, effective_usable);
            let max_secs = ((max_n as f64 / fps) * 10.0).floor() / 10.0;
            return Ok(Some(format!(
                "not enough VRAM for {:.1}s lookahead ({lookahead} frames; max <= {:.1}s / {max_n} frames; needs {:.2} GB, usable {:.2} GB)",
                lookahead as f64 / fps,
                max_secs,
                required as f64 / 1e9,
                effective_usable as f64 / 1e9,
            )));
        }
        Ok(None)
    }

    #[cfg(feature = "gpu")]
    fn native_slot_bytes(&self) -> Result<usize, SessionError> {
        let sizes = self.source_sizes();
        let formats = &self.gpu_pixel_formats;
        if sizes.len() != formats.len() {
            return Err(SessionError::Config(format!(
                "camera format count ({}) does not match stream count ({})",
                formats.len(),
                sizes.len()
            )));
        }
        let gpu = &self.gpu_exec_ref().gpu;
        let mut total = 0usize;
        for (&(w, h), &fmt) in sizes.iter().zip(formats) {
            let logical =
                crate::lookahead::image_bytes_per_camera(&[(w, h)], &[fmt.bytes_per_sample()])
                    .map_err(SessionError::Config)?;
            let physical = gpu
                .estimate_plane_image_bytes(w, h, fmt)
                .and_then(|bytes| usize::try_from(bytes).ok())
                .map_or(logical, |bytes| bytes.max(logical));
            total = total
                .checked_add(physical)
                .ok_or_else(|| SessionError::Config("lookahead image byte size overflow".into()))?;
        }
        Ok(total)
    }

    #[cfg(feature = "gpu")]
    fn prepare_native_lookahead_pool(
        &mut self,
        source: &dyn FrameSource,
        lookahead: usize,
        fps: f64,
        image_budget: &mut Option<ImageBudget>,
        from_prepare: bool,
    ) -> Result<Option<String>, SessionError> {
        let pool_size = crate::lookahead::pool_slots(lookahead).map_err(SessionError::Config)?;
        let per_slot = self.native_slot_bytes()?;
        let required = per_slot
            .checked_mul(pool_size)
            .ok_or_else(|| SessionError::Config("lookahead pool byte size overflow".into()))?;
        // Drain and release any existing staging pool whose size or pixel format does
        // not match the incoming source (including a 2-slot immediate D3D11 pool or a
        // prior NV12/P010 session run) before validating or sampling live VRAM.
        let pool_matches_existing = self.admitted_native_lookahead.as_ref().is_some_and(|prev| {
            prev.lookahead == lookahead && prev.formats == self.gpu_pixel_formats
        });
        if !pool_matches_existing {
            if self.gpu_exec_ref().importer.has_lookahead_pool() {
                self.gpu_exec()
                    .importer
                    .finish_run()
                    .map_err(SessionError::ZeroCopy)?;
                self.gpu_exec().importer.clear_staging();
            }
            self.admitted_native_lookahead = None;
        }
        self.gpu_exec_ref()
            .importer
            .validate_lookahead_pool(self.source_sizes(), pool_size, &self.gpu_pixel_formats)
            .map_err(SessionError::Config)?;
        if let Some(reason) = self.check_native_vram_budget(
            source,
            lookahead,
            fps,
            pool_size,
            per_slot,
            required,
            from_prepare,
        )? {
            return Ok(Some(reason));
        }
        let mut budget = match ImageBudget::new(self.lookahead_memory_bytes) {
            Ok(b) => b,
            Err(reason) => return Ok(Some(reason)),
        };
        if let Err(error) = budget.retain(required) {
            let max_frames = crate::lookahead::max_frames(per_slot, self.lookahead_memory_bytes);
            return Ok(Some(format!(
                "{error}; requested {lookahead} frames, fits at most {max_frames}"
            )));
        }
        *image_budget = Some(budget);
        let formats = self.gpu_pixel_formats.clone();
        if let Err(error) = self.gpu_exec().create_lookahead_pool(pool_size, &formats) {
            return Ok(Some(error));
        }
        #[cfg(target_os = "windows")]
        if let Some(device) = source.d3d11_device() {
            if let Err(error) = self.gpu_exec().bind_d3d11_lookahead_device(&device) {
                self.gpu_exec().importer.clear_staging();
                self.admitted_native_lookahead = None;
                return Ok(Some(error));
            }
        }
        self.admitted_native_lookahead = Some(super::AdmittedNativeLookahead {
            lookahead,
            formats,
            decoder_reserve: source.estimated_decoder_memory_bytes(),
            allocated_bytes: required,
            prepared_for_next_run: from_prepare,
        });
        Ok(None)
    }

    fn validate_run_source(&self, source: &dyn FrameSource) -> Result<f64, SessionError> {
        if source.info().layout != *self.stream_layout() {
            return Err(SessionError::Config(
                "source stream layout does not match the executor".into(),
            ));
        }
        if source.is_gpu_resident() && !self.executor.accepts_native_frames() {
            return Err(SessionError::Config(
                "native resident sources require a GPU or native-capable custom executor".into(),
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
        from_prepare: bool,
    ) -> Result<InMemoryAdmission, SessionError> {
        #[cfg(not(feature = "gpu"))]
        let _ = from_prepare;
        #[cfg(feature = "gpu")]
        if source.is_gpu_resident() && self.executor.gpu().is_some() {
            if crate::gpu::importer::NativeImporter::uses_lookahead_pool() {
                let mut budget = None;
                if let Some(reason) = self.prepare_native_lookahead_pool(
                    source,
                    lookahead,
                    fps,
                    &mut budget,
                    from_prepare,
                )? {
                    return Ok(InMemoryAdmission::InsufficientMemory(reason));
                }
                return Ok(InMemoryAdmission::Fit(
                    budget.expect("admitted native lookahead pool initializes budget"),
                ));
            }
            let pool_size =
                crate::lookahead::pool_slots(lookahead).map_err(SessionError::Config)?;
            let per_slot = self.native_slot_bytes()?;
            let required = per_slot
                .checked_mul(pool_size)
                .ok_or_else(|| SessionError::Config("lookahead image byte size overflow".into()))?;
            if let Some(reason) = self.check_native_vram_budget(
                source,
                lookahead,
                fps,
                pool_size,
                per_slot,
                required,
                from_prepare,
            )? {
                return Ok(InMemoryAdmission::InsufficientMemory(reason));
            }
            let budget = match ImageBudget::new(self.lookahead_memory_bytes) {
                Ok(b) => b,
                Err(reason) => return Ok(InMemoryAdmission::InsufficientMemory(reason)),
            };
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
            self.admitted_native_lookahead = Some(super::AdmittedNativeLookahead {
                lookahead,
                formats: self.gpu_pixel_formats.clone(),
                decoder_reserve: source.estimated_decoder_memory_bytes(),
                allocated_bytes: 0,
                prepared_for_next_run: from_prepare,
            });
            return Ok(InMemoryAdmission::Fit(budget));
        }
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
        // On unified-memory GPUs, host-delivered lookahead images and hardware decoder
        // surfaces share the same physical/commit RAM pool; enforce the unified allowance
        // even when zero-copy delivery is disabled or mono inputs fall back to host.
        #[cfg(feature = "gpu")]
        if self.executor.gpu().is_some() {
            let decoder_reserve = source.estimated_decoder_memory_bytes();
            let vram = match crate::gpu::lookahead_memory_budget(&self.gpu_exec_ref().gpu) {
                Ok(vram) => vram,
                Err(reason) => return Ok(InMemoryAdmission::InsufficientMemory(reason)),
            };
            if let Some(vram) = vram
                && vram.unified_memory
            {
                let effective_usable = vram.pool_allowance(0, decoder_reserve);
                log::info!(
                    "Unified host lookahead budget: {:.2}/{:.2} GB ({:.2} GB free, {:.2} GB decoder reserve -> {:.2} GB usable); lookahead needs {:.2} GB ({pool_size} slots)",
                    vram.usable_bytes as f64 / 1e9,
                    vram.total_bytes as f64 / 1e9,
                    vram.reported_free_bytes as f64 / 1e9,
                    decoder_reserve as f64 / 1e9,
                    effective_usable as f64 / 1e9,
                    required as f64 / 1e9,
                );
                if required > effective_usable {
                    let fps = fps.max(1.0);
                    let max_n = crate::lookahead::max_frames(per_slot, effective_usable);
                    let max_secs = ((max_n as f64 / fps) * 10.0).floor() / 10.0;
                    return Ok(InMemoryAdmission::InsufficientMemory(format!(
                        "not enough unified memory for {:.1}s lookahead ({lookahead} frames; max <= {:.1}s / {max_n} frames; needs {:.2} GB, usable {:.2} GB)",
                        lookahead as f64 / fps,
                        max_secs,
                        required as f64 / 1e9,
                        effective_usable as f64 / 1e9,
                    )));
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        let _ = fps;
        let budget = match ImageBudget::new(self.lookahead_memory_bytes) {
            Ok(b) => b,
            Err(reason) => return Ok(InMemoryAdmission::InsufficientMemory(reason)),
        };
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

    fn try_admit_packet_ring(
        &mut self,
        source: &dyn FrameSource,
    ) -> Result<PacketRingAdmission, SessionError> {
        if !source.supports_packet_ring() {
            return Ok(PacketRingAdmission::Unavailable(
                "packet-ring lookahead is not supported by this source".into(),
            ));
        }
        #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
        let mut max_bytes = self.packet_ring_memory_bytes;
        if max_bytes < crate::lookahead::MIN_PACKET_RING_BYTES {
            return Ok(PacketRingAdmission::Unavailable(format!(
                "packet-ring lookahead requires at least {} bytes compressed budget, got {max_bytes}",
                crate::lookahead::MIN_PACKET_RING_BYTES,
            )));
        }
        // Release any obsolete lookahead pool before sampling GPU/host headroom so
        // driver memory readings reflect actual available space without crediting
        // prior pools under new source formats.
        self.clear_native_lookahead_pool()?;
        #[cfg(feature = "gpu")]
        if self.executor.gpu().is_some() {
            let dual_decoder_reserve = source.estimated_packet_ring_decoder_memory_bytes();
            let immediate_staging = if cfg!(target_os = "windows") && source.is_gpu_resident() {
                self.native_slot_bytes()?.saturating_mul(2)
            } else {
                0
            };
            if self.delivery_format() == crate::sink::DeliveryFormat::P010 {
                self.gpu_exec().prepare_delivery()?;
            }
            // Always evaluate GPU/UMA working-set headroom even when `W == 0`
            // (e.g. a software source on a unified-memory GPU), because the
            // compressed packet ring shares physical RAM with the GPU on UMA.
            let vram = match crate::gpu::lookahead_memory_budget(&self.gpu_exec_ref().gpu) {
                Ok(Some(vram)) => vram,
                Ok(None) => return Ok(PacketRingAdmission::Fit(max_bytes)),
                Err(reason) => return Ok(PacketRingAdmission::Unavailable(reason)),
            };
            match vram.packet_ring_headroom(dual_decoder_reserve, immediate_staging) {
                crate::lookahead::PacketRingHeadroom::Fit { uma_ring_cap } => {
                    if let Some(uma_cap) = uma_ring_cap {
                        if uma_cap < crate::lookahead::MIN_PACKET_RING_BYTES {
                            return Ok(PacketRingAdmission::Unavailable(format!(
                                "not enough unified host memory headroom for compressed packet ring ({:.1} MiB left after {:.1} GB dual-cursor working set)",
                                uma_cap as f64 / (1024.0 * 1024.0),
                                (dual_decoder_reserve + immediate_staging) as f64 / 1e9,
                            )));
                        }
                        max_bytes = max_bytes.min(uma_cap);
                    }
                }
                crate::lookahead::PacketRingHeadroom::ExceedsGpu {
                    required,
                    gpu_headroom,
                } => {
                    return Ok(PacketRingAdmission::Unavailable(format!(
                        "not enough GPU headroom for dual-cursor packet-ring decoders (needs {:.1} GB, headroom {:.1} GB)",
                        required as f64 / 1e9,
                        gpu_headroom as f64 / 1e9,
                    )));
                }
                crate::lookahead::PacketRingHeadroom::ExceedsHost {
                    required,
                    host_headroom,
                } => {
                    return Ok(PacketRingAdmission::Unavailable(format!(
                        "not enough unified host memory headroom for dual-cursor packet-ring decoders (needs {:.1} GB, headroom {:.1} GB)",
                        required as f64 / 1e9,
                        host_headroom as f64 / 1e9,
                    )));
                }
                crate::lookahead::PacketRingHeadroom::MissingHostMemory => {
                    return Ok(PacketRingAdmission::Unavailable(
                        "unified-memory host RAM query failed; cannot admit dual-cursor packet-ring"
                            .into(),
                    ));
                }
            }
        }
        Ok(PacketRingAdmission::Fit(max_bytes))
    }

    fn clear_native_lookahead_pool(&mut self) -> Result<(), SessionError> {
        #[cfg(feature = "gpu")]
        if let Some(exec) = self.executor.gpu_mut() {
            if exec.importer.has_lookahead_pool() {
                exec.importer.finish_run().map_err(SessionError::ZeroCopy)?;
            }
            exec.importer.clear_staging();
            self.admitted_native_lookahead = None;
        }
        Ok(())
    }

    fn set_active_lookahead_mode(&mut self, mode: LookaheadMode) {
        self.lookahead_mode = mode;
        self.telemetry.set_lookahead_mode(mode);
    }

    fn admit_lookahead_budget(
        &mut self,
        source: &dyn FrameSource,
        fps: f64,
        from_prepare: bool,
    ) -> Result<AdmittedLookahead, SessionError> {
        // Invalidate any prior one-shot preparation authorization before starting
        // a new `prepare_lookahead` attempt so a failed second prepare can never
        // leave stale authorization reusable by a subsequent `run()`, while still
        // preserving `allocated_bytes` for resident-pool accounting.
        #[cfg(feature = "gpu")]
        if from_prepare && let Some(prev) = self.admitted_native_lookahead.as_mut() {
            prev.prepared_for_next_run = false;
        }
        let lookahead = self.lookahead_frames;
        if lookahead == 0 {
            #[cfg(feature = "gpu")]
            if let Some(exec) = self.executor.gpu_mut()
                && exec.importer.has_lookahead_pool()
            {
                exec.importer.finish_run().map_err(SessionError::ZeroCopy)?;
                exec.importer.clear_staging();
                self.admitted_native_lookahead = None;
            }
            self.set_active_lookahead_mode(LookaheadMode::Disabled);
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

        match self.lookahead_policy {
            LookaheadPolicy::TwoPass => {
                let Some(pos) = rewind_position else {
                    return Err(SessionError::Config(
                        "two-pass lookahead requires a seekable, non-live source".into(),
                    ));
                };
                self.clear_native_lookahead_pool()?;
                self.set_active_lookahead_mode(LookaheadMode::TwoPass);
                Ok(AdmittedLookahead::TwoPass {
                    rewind_position: pos,
                })
            }
            LookaheadPolicy::PacketRing => match self.try_admit_packet_ring(source)? {
                PacketRingAdmission::Fit(max_bytes) => {
                    self.clear_native_lookahead_pool()?;
                    self.set_active_lookahead_mode(LookaheadMode::PacketRing);
                    Ok(AdmittedLookahead::PacketRing { max_bytes })
                }
                PacketRingAdmission::Unavailable(reason) => Err(SessionError::Config(reason)),
            },
            LookaheadPolicy::InMemory => {
                match self.try_admit_in_memory(source, lookahead, fps, from_prepare)? {
                    InMemoryAdmission::Fit(budget) => {
                        self.set_active_lookahead_mode(LookaheadMode::InMemory);
                        Ok(AdmittedLookahead::InMemory(budget))
                    }
                    InMemoryAdmission::InsufficientMemory(reason) => {
                        Err(SessionError::Config(reason))
                    }
                }
            }
            LookaheadPolicy::Auto => {
                match self.try_admit_in_memory(source, lookahead, fps, from_prepare)? {
                    InMemoryAdmission::Fit(budget) => {
                        self.set_active_lookahead_mode(LookaheadMode::InMemory);
                        Ok(AdmittedLookahead::InMemory(budget))
                    }
                    InMemoryAdmission::InsufficientMemory(reason) => {
                        match self.try_admit_packet_ring(source)? {
                            PacketRingAdmission::Fit(max_bytes) => {
                                self.clear_native_lookahead_pool()?;
                                log::info!(
                                    "Lookahead: {reason}; switching to compressed packet-ring execution (cap {:.0} MiB)",
                                    max_bytes as f64 / (1024.0 * 1024.0),
                                );
                                self.set_active_lookahead_mode(LookaheadMode::PacketRing);
                                Ok(AdmittedLookahead::PacketRing { max_bytes })
                            }
                            PacketRingAdmission::Unavailable(ring_reason) => {
                                if let Some(pos) = rewind_position {
                                    self.clear_native_lookahead_pool()?;
                                    log::info!(
                                        "Lookahead: {reason} (packet-ring unavailable: {ring_reason}); switching to two-pass execution"
                                    );
                                    self.set_active_lookahead_mode(LookaheadMode::TwoPass);
                                    Ok(AdmittedLookahead::TwoPass {
                                        rewind_position: pos,
                                    })
                                } else {
                                    Err(SessionError::Config(reason))
                                }
                            }
                        }
                    }
                }
            }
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
        self.set_camera_rotations(&source.camera_rotations())?;
        self.clear_detection_cache();
        Ok(fps)
    }

    /// Validate lookahead memory/VRAM admission and resolve the active mode
    /// (`Disabled`, `InMemory`, `PacketRing`, or `TwoPass`) before opening output sinks.
    pub fn prepare_lookahead(&mut self, source: &dyn FrameSource) -> Result<(), SessionError> {
        // Invalidate any prior one-shot preparation authorization before validating
        // the source so a failed prepare (including invalid FPS/layout) never leaves
        // stale authorization reusable by a subsequent `run()`.
        #[cfg(feature = "gpu")]
        if let Some(prev) = self.admitted_native_lookahead.as_mut() {
            prev.prepared_for_next_run = false;
        }
        let fps = self.validate_run_source(source)?;
        self.admit_lookahead_budget(source, fps, true)?;
        self.active_lookahead_frames = self.lookahead_frames;
        #[cfg(feature = "gpu")]
        if self.executor.gpu().is_some() {
            self.delivery_delay_frames = crate::gpu::yuv_converter::YuvConverter::LATENCY_FRAMES;
        }
        Ok(())
    }

    fn with_run_telemetry<T>(
        &mut self,
        source: &mut dyn FrameSource,
        f: impl FnOnce(&mut Self, &mut dyn FrameSource, Instant) -> T,
    ) -> T {
        let start = Instant::now();
        let upstream_before = source.upstream_stats();
        self.telemetry.begin_run(start);
        self.telemetry
            .set_detection_interval(self.detection_interval);
        let result = f(self, source, start);
        if let Some(upstream_after) = source.upstream_stats() {
            let delta = match upstream_before {
                Some(before) => upstream_after.saturating_sub(before),
                None => upstream_after,
            };
            self.telemetry.record_upstream_stats(delta);
        }
        self.telemetry.finish_run(start.elapsed());
        result
    }

    pub(super) fn finish_gpu_importer_run<T>(
        &mut self,
        #[allow(unused_mut)] mut result: Result<T, SessionError>,
    ) -> Result<T, SessionError> {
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

    pub(super) fn prepare_immediate_native(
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

    pub(super) fn acquire_validated_analysis_frame(
        &mut self,
        source: &mut dyn FrameSource,
        frame_t0: Instant,
        prev_pts: &mut Option<Option<i64>>,
        prev_cap: &mut Option<Option<CaptureTiming>>,
    ) -> Result<Option<(crate::source::AnalysisFrame, Duration, Duration)>, SessionError> {
        let Some(frame) = source.next_analysis_frame()? else {
            return Ok(None);
        };
        let raw_source_wait = frame_t0.elapsed();
        let replay = source.take_last_replay_duration().min(raw_source_wait);
        let source_wait = raw_source_wait.saturating_sub(replay);
        self.telemetry.record_frame_acquired();
        match &frame {
            crate::source::AnalysisFrame::Frame(src) => {
                accept_timing(
                    prev_pts,
                    src.pts_us,
                    prev_cap,
                    src.capture.as_ref(),
                    self.stream_layout().stream_count(),
                )?;
                self.validate_source_frame(&src.images)?;
            }
            crate::source::AnalysisFrame::Skipped { pts_us, capture } => {
                accept_timing(
                    prev_pts,
                    *pts_us,
                    prev_cap,
                    capture.as_ref(),
                    self.stream_layout().stream_count(),
                )?;
            }
        }
        Ok(Some((frame, source_wait, replay)))
    }

    pub(super) fn acquire_validated_frame(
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
        let lookahead = self.lookahead_frames;
        self.active_lookahead_frames = lookahead;
        let admitted = self.admit_lookahead_budget(source, fps, false)?;
        // Pre-warm coverage before starting the run clock or pulling frame 0 so live streams
        // never take a cold `Controller::new` stall on the first dynamic pose. Defer error
        // propagation (cached in `self.coverage_error`) until a dynamic pose is actually needed
        // so empty or already-cancelled runs preserve their existing behavior.
        if self.constrained_look
            && self.fixed_render_pose.is_none()
            && !self.has_output_chart_override()
            && self.frame_count < frame_limit
            && !interrupted.load(Ordering::Relaxed)
        {
            let _ = self.prepare_coverage();
        }

        self.with_run_telemetry(source, |this, source, start| match admitted {
            AdmittedLookahead::TwoPass { rewind_position } => this.run_two_pass(
                source,
                rewind_position,
                lookahead,
                frame_limit,
                frame_secs,
                start,
                interrupted,
                &mut on_progress,
            ),
            AdmittedLookahead::PacketRing { max_bytes } => this.run_packet_ring(
                source,
                max_bytes,
                lookahead,
                frame_limit,
                frame_secs,
                start,
                interrupted,
                &mut on_progress,
            ),
            AdmittedLookahead::Disabled => this.run_single_pass(
                source,
                lookahead,
                None,
                frame_limit,
                frame_secs,
                start,
                interrupted,
                &mut on_progress,
            ),
            AdmittedLookahead::InMemory(budget) => this.run_single_pass(
                source,
                lookahead,
                Some(budget),
                frame_limit,
                frame_secs,
                start,
                interrupted,
                &mut on_progress,
            ),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_single_pass(
        &mut self,
        source: &mut dyn FrameSource,
        lookahead: usize,
        mut image_budget: Option<ImageBudget>,
        frame_limit: u64,
        frame_secs: f32,
        start: Instant,
        interrupted: &AtomicBool,
        on_progress: &mut Option<ProgressCallback>,
    ) -> Result<RunResult, SessionError> {
        let capacity = lookahead
            .checked_add(1)
            .ok_or_else(|| SessionError::Config("lookahead capacity overflow".into()))?;
        let first_output = self.frame_count;
        let start_seek_pos = source.seek_position();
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
                    if interrupted.load(Ordering::Relaxed) {
                        completion = RunCompletion::Cancelled;
                        break;
                    }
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

                    let seq = if lookahead == 0 {
                        self.frame_count
                    } else {
                        produce_count
                    };

                    // Keep exclusive VK_QUEUE_FAMILY_EXTERNAL ownership while CUDA detectors
                    // read mapped CUDA pointers; acquire into Vulkan only after CUDA detection
                    // completes and before any Vulkan copy, wgpu detection, or render pass.
                    #[cfg(all(feature = "gpu", target_os = "linux"))]
                    let cuda_detect_first = matches!(
                        images,
                        FrameSet::Native(crate::source::NativeFrameSet::Cuda(_))
                    ) && self
                        .detector
                        .as_ref()
                        .is_some_and(|d| d.prefers_cuda_nv12());
                    #[cfg(not(all(feature = "gpu", target_os = "linux")))]
                    let cuda_detect_first = false;

                    let (detect_res, upload, native_reads, vram_slot) = if cuda_detect_first {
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
                        if let Err(err) = detect_res {
                            return Err(err);
                        }
                        #[cfg(feature = "gpu")]
                        let native_reads = match self.executor.gpu() {
                            Some(e) => {
                                crate::gpu::importer::NativeImporter::begin_reads(&e.gpu, &images)
                                    .map_err(SessionError::ZeroCopy)?
                            }
                            None => None,
                        };
                        #[cfg(not(feature = "gpu"))]
                        let native_reads = ();
                        #[cfg(feature = "gpu")]
                        let (upload, vram_slot) = if lookahead > 0 {
                            let t0 = Instant::now();
                            let slot = self.copy_to_vram_pool(&images, seq)?;
                            (t0.elapsed(), slot)
                        } else {
                            (self.prepare_immediate_native(&images, seq)?, None)
                        };
                        #[cfg(not(feature = "gpu"))]
                        let (upload, vram_slot) = (Duration::ZERO, ());
                        (detect_res, upload, native_reads, vram_slot)
                    } else {
                        #[cfg(feature = "gpu")]
                        let native_reads = match self.executor.gpu() {
                            Some(e) => {
                                crate::gpu::importer::NativeImporter::begin_reads(&e.gpu, &images)
                                    .map_err(SessionError::ZeroCopy)?
                            }
                            None => None,
                        };
                        #[cfg(not(feature = "gpu"))]
                        let native_reads = ();
                        #[cfg(feature = "gpu")]
                        let (upload, vram_slot) = if lookahead > 0 {
                            let t0 = Instant::now();
                            let slot = self.copy_to_vram_pool(&images, seq)?;
                            (t0.elapsed(), slot)
                        } else {
                            (self.prepare_immediate_native(&images, seq)?, None)
                        };
                        #[cfg(not(feature = "gpu"))]
                        let (upload, vram_slot) = (Duration::ZERO, ());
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
                        (detect_res, upload, native_reads, vram_slot)
                    };
                    #[cfg(not(feature = "gpu"))]
                    let _ = (native_reads, vram_slot);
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
                        #[cfg(all(feature = "gpu", target_os = "linux"))]
                        if vram_slot.is_none()
                            && matches!(
                                images,
                                FrameSet::Native(crate::source::NativeFrameSet::Cuda(_))
                            )
                        {
                            return Err(SessionError::Config(
                                "in-memory lookahead over CUDA native leases requires the built-in GPU executor"
                                    .into(),
                            ));
                        }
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
                            first_output,
                            frame_secs,
                            false,
                            on_progress,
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
                let pan_idx = self.frame_count;
                self.consume_queued(
                    oldest,
                    oldest_world,
                    frame.as_ref(),
                    futures,
                    pan_idx,
                    Instant::now(),
                    start,
                    first_output,
                    frame_secs,
                    true,
                    on_progress,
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
            self.reset_speculative_tracking();
        }
        while let Some(frame) = queue.pop_front() {
            #[cfg(feature = "gpu")]
            if let Some(slot) = frame.vram_slot {
                self.gpu_exec().importer.release_staged_slot(slot);
            }
            #[cfg(not(feature = "gpu"))]
            let _ = frame;
        }
        let result = self.finish_gpu_importer_run(result);
        let expected_pos = start_seek_pos.map(|start_pos| {
            start_pos.saturating_add(self.frame_count.saturating_sub(first_output))
        });
        let cancelled = matches!(
            result,
            Ok(RunResult {
                completion: RunCompletion::Cancelled,
                ..
            })
        );
        // Unconditionally rewind on cancellation even when `source.seek_position() == Some(pos)`
        // and `discarded == 0`: a background decoder worker sharing `interrupted` may have already
        // queued an early EOF, which `seek_exact` tears down cleanly before the next resumed run.
        let should_rewind = discarded > 0 || cancelled;
        if should_rewind
            && let Some(rewind_to) = expected_pos
            && let Err(err) = source.seek_exact(rewind_to)
        {
            log::warn!(
                "Failed to rewind seekable source to frame {rewind_to} after cancellation/discard: {err}"
            );
        }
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
        base_frame_index: u64,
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
            base_frame_index,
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
        phase_start: Instant,
        base_frame_index: u64,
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
            Some(FrameSet::Native(native)) if self.executor.gpu().is_some() => {
                self.render_native_frame_timed(native, pose, pts_us)
            }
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
        timing.skipped_render = render.skipped_render;
        timing.total += frame_t0.elapsed();
        self.telemetry.record_frame(timing);
        self.publish_telemetry(false);
        if let Some(cb) = on_progress.as_mut() {
            cb(&FrameProgress {
                frames_completed: self.frame_count.saturating_sub(base_frame_index),
                elapsed: phase_start.elapsed(),
                phase,
            });
        }
        Ok(())
    }
}
