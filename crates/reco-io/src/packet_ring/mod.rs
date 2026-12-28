//! Byte-bounded compressed packet ring for single-pass, dual-cursor lookahead decoding.
//!
//! Demuxes each input recording once into immutable refcounted FFmpeg packets
//! ([`SharedPacket`], zero payload copies via `av_packet_ref`) and feeds two
//! independent cursors from the same ring:
//! - an **analysis cursor** leading by up to `lookahead_frames`, skipping
//!   non-due closed-GOP tails on indexed zero-delay streams and suppressing
//!   pixel staging/export/conversion on non-due frames, and
//! - a **delayed render cursor** decoding continuously from the start without
//!   rewinding and evicting consumed packets immediately behind it.

mod buffer;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use reco_core::calibration::PairingSchedule;
use reco_core::source::{AnalysisFrame, FrameSet, SourceError, SourceFrame};

use self::buffer::{CursorRole, PacketRing, RingItem, plan_ring_sparse_skip};
use crate::FileInput;
#[cfg(feature = "gpu")]
use crate::decode_stream::Cancel;
use crate::ffmpeg::ColorMetadata;
use crate::ffmpeg::decoder::packet::{PacketDemuxer, SegmentCodecConfig, SharedPacket};
use crate::ffmpeg::decoder::{
    DecodeBackend, DecodeCounters, DecodeError, HwDecodeTarget, PacketInput, PacketStep,
    SharedHwDevice, VideoDecoder,
};
use crate::file_source::decode::{Backend, HostFormat};
#[cfg(feature = "gpu")]
use crate::zero_copy::NativeDelivery;

/// Expected stream metadata validated across segments in a camera's packet ring.
#[derive(Clone, Copy)]
pub(crate) struct CameraExpectation {
    pub(crate) size: (u32, u32),
    pub(crate) rotation: i32,
    pub(crate) full_range: bool,
    pub(crate) color: ColorMetadata,
    pub(crate) is_10bit: bool,
}

struct CursorState {
    decoder: Option<VideoDecoder>,
    segment: usize,
    decoded_raw: Option<u64>,
    /// Raw ordinal whose pixels are currently materialized in `decoder` (differs from
    /// `decoded_raw` after sparse analysis skipping until the next decoded frame).
    materialized_raw: Option<u64>,
    next_raw: u64,
    eof: bool,
    force_software: bool,
    /// Expected first decoded picture PTS when startup used an indexed keyframe seek.
    verify_startup_pts: Option<i64>,
}

impl CursorState {
    fn new(start_raw: u64, force_software: bool, verify_startup_pts: Option<i64>) -> Self {
        Self {
            decoder: None,
            segment: 0,
            decoded_raw: None,
            materialized_raw: None,
            next_raw: start_raw,
            eof: false,
            force_software,
            verify_startup_pts,
        }
    }
}

/// Sparse closed-GOP state tracked solely for the analysis cursor (reset per segment).
struct AnalysisSparseState {
    /// Whether sparse skipping is still permitted in the current segment.
    segment_allowed: bool,
    /// True once the current segment's first decoded picture matched its first packet's
    /// PTS with `!has_b_frames()`, proving 1:1 packet-to-picture correspondence.
    segment_verified: bool,
    /// Expected PTS of the first indexed packet consumed in the current segment.
    first_pkt_pts: Option<i64>,
    /// Local ordinal of the first packet expected in the current segment (`0`, or `kf_start`
    /// after indexed startup).
    first_pkt_local: u64,
    seg_start_raw: Option<u64>,
    /// Verified local index of the next unread packet for `analysis` in its current segment.
    next_pkt_local: Option<u64>,
    /// True once `analysis` has already popped `RingItem::SegmentEnd` for its current segment.
    seg_end_popped_in_ring: bool,
    /// Set whenever `analysis` drops non-due ring packets without feeding `analysis.decoder`.
    needs_flush: bool,
}

impl AnalysisSparseState {
    fn new(indexed: bool, start_local: u64) -> Self {
        Self {
            segment_allowed: indexed,
            segment_verified: false,
            first_pkt_pts: None,
            first_pkt_local: start_local,
            seg_start_raw: Some(0),
            next_pkt_local: indexed.then_some(start_local),
            seg_end_popped_in_ring: false,
            needs_flush: false,
        }
    }

    fn enter_segment(&mut self, seg_start_raw: u64) {
        self.segment_allowed = true;
        self.segment_verified = false;
        self.first_pkt_pts = None;
        self.first_pkt_local = 0;
        self.seg_start_raw = Some(seg_start_raw);
        self.next_pkt_local = Some(0);
        self.seg_end_popped_in_ring = false;
        self.needs_flush = false;
    }
}

/// Byte-pressure and render-lockstep bounds enforced during analysis packet ingestion.
#[derive(Clone, Copy)]
struct AnalysisBudget {
    render_ceiling: u64,
    per_cam_cap: usize,
    can_yield_to_render: bool,
}

enum SkipStep {
    Advanced,
    YieldOrEof,
    FallbackDense,
}

/// Per-camera demuxer, compressed packet ring, and dual (analysis + render) decoders.
struct CameraRing {
    input: FileInput,
    expectation: CameraExpectation,
    shared_device: Option<SharedHwDevice>,
    initial_force_software: bool,
    sparse_slice_threading: bool,
    hw_target: HwDecodeTarget,
    counters: Arc<DecodeCounters>,
    demuxer: Option<PacketDemuxer>,
    demux_segment: usize,
    demux_eof: bool,
    segment_configs: Vec<Option<Arc<SegmentCodecConfig>>>,
    ring: PacketRing<SharedPacket>,
    analysis: CursorState,
    render: CursorState,
    sparse: AnalysisSparseState,
    pending_preroll_start: Option<u64>,
    needs_reset_from_zero: bool,
}

impl CameraRing {
    #[allow(clippy::too_many_arguments)]
    fn open(
        input: FileInput,
        expectation: CameraExpectation,
        start_raw: u64,
        shared_device: Option<SharedHwDevice>,
        force_software: bool,
        sparse_slice_threading: bool,
        hw_target: HwDecodeTarget,
        counters: Arc<DecodeCounters>,
    ) -> Result<Self, DecodeError> {
        let mut segment_configs = vec![None; input.len()];
        let (mut demuxer, mut cfg) = PacketDemuxer::open(&input.segments()[0])?;
        let (kf_start, expected_pts) = if !input.is_chained() && start_raw > 0 {
            match demuxer.try_seek_indexed_keyframe(start_raw)? {
                Some((kf, pts)) => (kf, Some(pts)),
                None => {
                    let (fresh_demux, fresh_cfg) = PacketDemuxer::open(&input.segments()[0])?;
                    demuxer = fresh_demux;
                    cfg = fresh_cfg;
                    (0, None)
                }
            }
        } else {
            (0, None)
        };
        let indexed = cfg.indexed_frame_count.is_some();
        segment_configs[0] = Some(cfg);
        Ok(Self {
            input,
            expectation,
            shared_device,
            initial_force_software: force_software,
            sparse_slice_threading,
            hw_target,
            counters,
            demuxer: Some(demuxer),
            demux_segment: 0,
            demux_eof: false,
            segment_configs,
            ring: PacketRing::new(),
            analysis: CursorState::new(kf_start, force_software, expected_pts),
            render: CursorState::new(kf_start, force_software, expected_pts),
            sparse: AnalysisSparseState::new(indexed, kf_start),
            pending_preroll_start: Some(start_raw),
            needs_reset_from_zero: false,
        })
    }

    fn cursor(&self, role: CursorRole) -> &CursorState {
        match role {
            CursorRole::Analysis => &self.analysis,
            CursorRole::Render => &self.render,
        }
    }

    fn cursor_mut(&mut self, role: CursorRole) -> &mut CursorState {
        match role {
            CursorRole::Analysis => &mut self.analysis,
            CursorRole::Render => &mut self.render,
        }
    }

    fn decoder_mut(&mut self, role: CursorRole) -> &mut VideoDecoder {
        self.cursor_mut(role)
            .decoder
            .as_mut()
            .expect("decoded frame")
    }

    fn reset_from_zero(&mut self) -> Result<(), DecodeError> {
        self.analysis.decoder = None;
        self.render.decoder = None;
        let mut segment_configs = vec![None; self.input.len()];
        let (demuxer, cfg) = PacketDemuxer::open(&self.input.segments()[0])?;
        let indexed = cfg.indexed_frame_count.is_some();
        segment_configs[0] = Some(cfg);
        self.demuxer = Some(demuxer);
        self.demux_segment = 0;
        self.demux_eof = false;
        self.segment_configs = segment_configs;
        self.ring = PacketRing::new();
        self.analysis = CursorState::new(0, self.initial_force_software, None);
        self.render = CursorState::new(0, self.initial_force_software, None);
        self.sparse = AnalysisSparseState::new(indexed, 0);
        self.needs_reset_from_zero = false;
        Ok(())
    }

    fn demux_one(&mut self) -> Result<bool, DecodeError> {
        if self.demux_eof {
            return Ok(false);
        }
        if self.demuxer.is_none() {
            if self.demux_segment >= self.input.len() {
                self.demux_eof = true;
                return Ok(false);
            }
            let (demux, cfg) = PacketDemuxer::open(&self.input.segments()[self.demux_segment])?;
            self.segment_configs[self.demux_segment] = Some(cfg);
            self.demuxer = Some(demux);
        }
        let seg = self.demux_segment;
        match self
            .demuxer
            .as_mut()
            .expect("active demuxer")
            .next_packet()?
        {
            Some((pkt, indexed_local)) => {
                let bytes = pkt.memory_bytes();
                self.ring.push_packet(seg, pkt, bytes, indexed_local);
                Ok(true)
            }
            None => {
                self.demuxer = None;
                self.ring.push_segment_end(seg);
                self.demux_segment += 1;
                if self.demux_segment >= self.input.len() {
                    self.demux_eof = true;
                }
                Ok(true)
            }
        }
    }

    fn open_decoder_for_config(
        &mut self,
        cfg: &SegmentCodecConfig,
        force_sw: bool,
        slice_threading: bool,
    ) -> Result<VideoDecoder, DecodeError> {
        let mut dec = VideoDecoder::open_from_segment_config(
            cfg,
            self.shared_device.as_ref(),
            force_sw,
            slice_threading,
            self.hw_target,
        )?;
        if self.shared_device.is_none()
            && crate::ffmpeg::decoder::DecodeResourcePolicy::for_backend(dec.backend())
                .share_hw_device
        {
            self.shared_device = dec.shared_hw_device();
        }
        dec.validate_expected_layout(
            self.expectation.size,
            self.expectation.rotation,
            self.expectation.full_range,
            self.expectation.color,
            self.expectation.is_10bit,
        )?;
        dec.set_fixed_color(self.expectation.full_range, self.expectation.color);
        dec.set_counters(Arc::clone(&self.counters));
        Ok(dec)
    }

    fn open_cursor_decoder(&mut self, role: CursorRole) -> Result<bool, DecodeError> {
        let seg = self.cursor(role).segment;
        if seg >= self.input.len() {
            return Ok(false);
        }
        while self.segment_configs[seg].is_none() {
            if !self.demux_one()? {
                return Ok(false);
            }
        }
        let cfg = Arc::clone(self.segment_configs[seg].as_ref().expect("segment config"));
        let force_sw = self.cursor(role).force_software;
        // Keep both software cursors on the same threading mode so preroll marches in
        // 1-packet lockstep without frame-threading pulling a GOP ahead of analysis.
        let slice_threading = self.sparse_slice_threading;
        let dec = self.open_decoder_for_config(&cfg, force_sw, slice_threading)?;
        let cursor = self.cursor_mut(role);
        if dec.backend() == DecodeBackend::Software {
            cursor.force_software = true;
        }
        cursor.decoder = Some(dec);
        Ok(true)
    }

    fn enforce_analysis_budget(
        &mut self,
        budget: Option<AnalysisBudget>,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<bool, DecodeError> {
        let Some(budget) = budget else {
            return Ok(true);
        };
        while self.ring.retained_bytes() >= budget.per_cam_cap {
            if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return Ok(false);
            }
            let render_can_step = !self.render.eof
                && self
                    .render
                    .decoded_raw
                    .is_none_or(|d| d < budget.render_ceiling)
                && self.ring.seq(CursorRole::Render) < self.ring.seq(CursorRole::Analysis);
            if render_can_step {
                self.step_cursor_once(CursorRole::Render, backend, interrupted)?;
            } else if budget.can_yield_to_render {
                return Ok(false);
            } else {
                break;
            }
        }
        Ok(true)
    }

    /// Advance `role` until `decoded_raw >= Some(want_raw)` (and when `deliver_pixels` is
    /// true, `materialized_raw == Some(want_raw)`).
    /// Returns `Ok(false)` at EOF, cancellation, or mid-frame analysis byte-cap yield.
    #[allow(clippy::too_many_arguments)]
    fn advance_to(
        &mut self,
        role: CursorRole,
        want_raw: u64,
        deliver_pixels: bool,
        analysis_budget: Option<AnalysisBudget>,
        next_due_raw: Option<u64>,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<bool, DecodeError> {
        if let Some(start_raw) = self.pending_preroll_start {
            self.preroll_to_start(start_raw, backend, interrupted)?;
            if self.pending_preroll_start.is_some() {
                return Ok(false);
            }
        }
        loop {
            if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return Ok(false);
            }
            let cursor = self.cursor(role);
            if cursor.eof {
                return Ok(false);
            }
            if cursor.decoded_raw.is_some_and(|cur| cur >= want_raw) {
                if !deliver_pixels || cursor.materialized_raw == Some(want_raw) {
                    return Ok(true);
                }
                // A cadence change (e.g. `set_analysis_stride(1)`) combined with negative
                // drift repeated a raw frame that was previously skipped without decoding:
                // materialize it densely without moving `ring` past the current packet.
                if role == CursorRole::Analysis {
                    let seg = self.analysis.segment;
                    let seg_start = self.sparse.seg_start_raw.unwrap_or(0);
                    let target_local = want_raw.saturating_sub(seg_start);
                    let ring_local = self
                        .sparse
                        .next_pkt_local
                        .unwrap_or_else(|| self.analysis.next_raw.saturating_sub(seg_start));
                    if !self.recover_analysis_dense(
                        seg,
                        target_local,
                        ring_local,
                        backend,
                        interrupted,
                    )? {
                        return Ok(false);
                    }
                    continue;
                }
            }
            if role == CursorRole::Analysis {
                if !self.enforce_analysis_budget(analysis_budget, backend, interrupted)? {
                    return Ok(false);
                }
                if let Some(next_due) =
                    next_due_raw.or_else(|| (self.analysis.next_raw < want_raw).then_some(want_raw))
                {
                    match self.try_skip_analysis_frame(
                        next_due,
                        analysis_budget,
                        backend,
                        interrupted,
                    )? {
                        SkipStep::Advanced => continue,
                        SkipStep::YieldOrEof => return Ok(false),
                        SkipStep::FallbackDense => {}
                    }
                }
                if self.sparse.needs_flush {
                    if !self.land_analysis_after_skip(analysis_budget, backend, interrupted)? {
                        return Ok(false);
                    }
                    continue;
                }
            }
            if !self.step_cursor_once(role, backend, interrupted)? {
                return Ok(false);
            }
        }
    }

    /// Drop one non-due analysis frame from the ring without decoding when inside a verified
    /// indexed zero-delay segment and a later keyframe (or segment end) precedes `next_due_raw`.
    fn try_skip_analysis_frame(
        &mut self,
        next_due_raw: u64,
        analysis_budget: Option<AnalysisBudget>,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<SkipStep, DecodeError> {
        if !self.sparse.segment_allowed || !self.sparse.segment_verified {
            return Ok(SkipStep::FallbackDense);
        }
        let Some(seg_start_raw) = self.sparse.seg_start_raw else {
            return Ok(SkipStep::FallbackDense);
        };
        let Some(dec) = self.analysis.decoder.as_ref() else {
            return Ok(SkipStep::FallbackDense);
        };
        if dec.has_b_frames() {
            self.sparse.segment_allowed = false;
            return Ok(SkipStep::FallbackDense);
        }
        let seg = self.analysis.segment;
        let Some(cfg) = self.segment_configs.get(seg).and_then(Option::as_ref) else {
            return Ok(SkipStep::FallbackDense);
        };
        let cur_raw = self.analysis.next_raw;
        let Some(skip_until_raw) = plan_ring_sparse_skip(
            cfg.indexed_frame_count,
            &cfg.indexed_keyframes,
            seg_start_raw,
            cur_raw,
            next_due_raw,
        ) else {
            return Ok(SkipStep::FallbackDense);
        };
        let Some(next_pkt_local) = self.sparse.next_pkt_local else {
            return Ok(SkipStep::FallbackDense);
        };
        let cur_local = cur_raw - seg_start_raw;
        let skip_until_local = skip_until_raw - seg_start_raw;
        // If frame-threaded software decoding already pulled packets past `cur_local`
        // (e.g. opened at `stride == 1` then switched to `stride > 1`), stay dense so
        // `ring` never falls ahead of a later flushed/recovered decoder.
        if next_pkt_local > cur_local || next_pkt_local > skip_until_local {
            return Ok(SkipStep::FallbackDense);
        }

        while self.sparse.next_pkt_local.is_some_and(|p| p <= cur_local) {
            if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return Ok(SkipStep::YieldOrEof);
            }
            if !self.enforce_analysis_budget(analysis_budget, backend, interrupted)? {
                return Ok(SkipStep::YieldOrEof);
            }
            if self.ring.peek(CursorRole::Analysis).is_none() && !self.demux_one()? {
                self.analysis.eof = true;
                return Ok(SkipStep::YieldOrEof);
            }
            let expected_pkt = self.sparse.next_pkt_local.unwrap();
            match self.ring.peek(CursorRole::Analysis) {
                Some(RingItem::Packet {
                    segment,
                    indexed_local: Some(loc),
                    ..
                }) if *segment == seg && *loc == expected_pkt => {
                    self.ring.skip_next(CursorRole::Analysis);
                    self.sparse.next_pkt_local = Some(expected_pkt + 1);
                }
                Some(RingItem::SegmentEnd { segment }) if *segment == seg => {
                    self.finish_analysis_skipped_segment();
                    return Ok(if self.analysis.eof {
                        SkipStep::YieldOrEof
                    } else {
                        SkipStep::Advanced
                    });
                }
                _ => {
                    self.sparse.segment_allowed = false;
                    return Ok(if self.sparse.needs_flush {
                        if self.recover_analysis_dense(
                            seg,
                            cur_local,
                            expected_pkt,
                            backend,
                            interrupted,
                        )? {
                            SkipStep::Advanced
                        } else {
                            SkipStep::YieldOrEof
                        }
                    } else {
                        SkipStep::FallbackDense
                    });
                }
            }
        }
        self.sparse.needs_flush = true;
        self.analysis.decoded_raw = Some(cur_raw);
        self.analysis.next_raw = cur_raw.saturating_add(1);
        Ok(SkipStep::Advanced)
    }

    fn finish_analysis_skipped_segment(&mut self) {
        self.analysis.decoder = None;
        if !self.sparse.seg_end_popped_in_ring {
            self.ring.skip_next(CursorRole::Analysis);
        }
        self.analysis.segment += 1;
        if self.analysis.segment >= self.input.len() {
            self.analysis.eof = true;
            self.sparse.needs_flush = false;
        } else {
            self.sparse.enter_segment(self.analysis.next_raw);
        }
    }

    /// Resume decoding after skipping non-due packets by probing the landing keyframe via
    /// non-destructive `ring.peek_at` reads and verifying `!has_b_frames() && decoded_pts == pkt.pts`.
    ///
    /// Because `ring.analysis_seq` is only advanced once landing succeeds, any verification
    /// failure (e.g. H.264 `intra-refresh=1`) or cancellation leaves the ring cursor untouched
    /// so exact dense recovery needs no catchup demuxer.
    fn land_analysis_after_skip(
        &mut self,
        analysis_budget: Option<AnalysisBudget>,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<bool, DecodeError> {
        if self.sparse.seg_end_popped_in_ring {
            self.finish_analysis_skipped_segment();
            return Ok(!self.analysis.eof);
        }
        if !self.enforce_analysis_budget(analysis_budget, backend, interrupted)? {
            return Ok(false);
        }
        if self.ring.peek(CursorRole::Analysis).is_none() && !self.demux_one()? {
            self.analysis.eof = true;
            self.sparse.needs_flush = false;
            return Ok(false);
        }
        let seg = self.analysis.segment;
        let seg_start = self.sparse.seg_start_raw.unwrap_or(0);
        let target_local = self.analysis.next_raw.saturating_sub(seg_start);

        let landing_pts = match self.ring.peek(CursorRole::Analysis) {
            Some(RingItem::SegmentEnd { segment }) if *segment == seg => {
                self.finish_analysis_skipped_segment();
                return Ok(!self.analysis.eof);
            }
            Some(RingItem::Packet {
                segment,
                packet,
                indexed_local: Some(loc),
                ..
            }) if self.sparse.segment_allowed
                && *segment == seg
                && *loc == target_local
                && packet.is_key() =>
            {
                packet.pts()
            }
            _ => None,
        };

        if let Some(expected_pts) = landing_pts
            && let Some(mut dec) = self.analysis.decoder.take()
        {
            dec.flush_decoder();
            let mut probe_offset = 0usize;
            let mut probe_saw_seg_end = false;
            let mut landed_ok = false;
            let mut aborted_early = false;
            loop {
                if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                    aborted_early = true;
                    break;
                }
                let mut budget_yield = false;
                let mut probe_budget_exceeded = false;
                let step = dec.step_packet_decode(|| {
                    while self
                        .ring
                        .peek_at(CursorRole::Analysis, probe_offset)
                        .is_none()
                    {
                        if probe_offset > 0
                            && analysis_budget
                                .is_some_and(|b| self.ring.retained_bytes() >= b.per_cam_cap)
                        {
                            if analysis_budget.is_some_and(|b| b.can_yield_to_render) {
                                budget_yield = true;
                            } else {
                                // Render already caught up: abort speculative probing so
                                // ring retention never grows across an entire GOP.
                                probe_budget_exceeded = true;
                            }
                            return Ok(PacketInput::Yield);
                        }
                        if !self.demux_one()? {
                            return Ok(PacketInput::Eof);
                        }
                    }
                    match self.ring.peek_at(CursorRole::Analysis, probe_offset) {
                        Some(RingItem::Packet {
                            segment, packet, ..
                        }) if *segment == seg => {
                            probe_offset += 1;
                            Ok(PacketInput::Packet(packet.try_clone()?))
                        }
                        Some(RingItem::SegmentEnd { segment }) if *segment == seg => {
                            probe_offset += 1;
                            probe_saw_seg_end = true;
                            Ok(PacketInput::Eof)
                        }
                        _ => Ok(PacketInput::Eof),
                    }
                });
                if budget_yield || interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                    aborted_early = true;
                    break;
                }
                if probe_budget_exceeded {
                    break;
                }
                match step {
                    Ok(PacketStep::Frame) => {
                        #[cfg(feature = "gpu")]
                        if let Backend::Native(delivery) = backend {
                            delivery.verify_frame(&dec)?;
                        }
                        #[cfg(not(feature = "gpu"))]
                        let _ = backend;
                        landed_ok = dec.verify_closed_gop_landing(Some(expected_pts));
                        break;
                    }
                    Ok(PacketStep::NeedMore) => continue,
                    Ok(PacketStep::SegmentEof) | Err(_) => break,
                }
            }
            if aborted_early {
                self.analysis.decoder = Some(dec);
                return Ok(false);
            }
            if landed_ok {
                let mut last_local = None;
                for _ in 0..probe_offset {
                    if let Some(RingItem::Packet { indexed_local, .. }) =
                        self.ring.peek(CursorRole::Analysis)
                    {
                        last_local = *indexed_local;
                    }
                    self.ring.skip_next(CursorRole::Analysis);
                }
                self.sparse.next_pkt_local = last_local.map(|l| l + 1);
                if probe_saw_seg_end {
                    self.sparse.seg_end_popped_in_ring = true;
                }
                self.sparse.needs_flush = false;
                self.analysis.decoder = Some(dec);
                self.analysis.decoded_raw = Some(self.analysis.next_raw);
                self.analysis.materialized_raw = Some(self.analysis.next_raw);
                self.analysis.next_raw = self.analysis.next_raw.saturating_add(1);
                return Ok(true);
            }
            drop(dec);
        }

        // Verification failed or exceeded budget (e.g. intra-refresh=1): recover densely while
        // ring cursor still sits at `ring_local`.
        self.sparse.segment_allowed = false;
        let ring_local = self.sparse.next_pkt_local.unwrap_or(target_local);
        self.recover_analysis_dense(seg, target_local, ring_local, backend, interrupted)
    }

    /// Exact dense fallback when closed-GOP landing verification fails or a cadence change
    /// requests pixels of a previously skipped frame. Decodes `0..=target_local` sequentially
    /// and aligns `ring.analysis_seq` (currently at `ring_local`) with `pkts_fed`.
    fn recover_analysis_dense(
        &mut self,
        seg: usize,
        target_local: u64,
        ring_local: u64,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<bool, DecodeError> {
        self.analysis.decoder = None;
        self.sparse.segment_allowed = false;
        let (mut demux, cfg) = PacketDemuxer::open(&self.input.segments()[seg])?;
        // Always use slice threading for dense recovery so `pkts_fed` stays 1:1 with
        // `target_local` and never pulls a 16-packet frame-threading window past the cap.
        let mut dec = self.open_decoder_for_config(&cfg, self.analysis.force_software, true)?;
        if dec.backend() == DecodeBackend::Software {
            self.analysis.force_software = true;
        }
        let mut decoded = 0u64;
        let mut pkts_fed = 0u64;
        let mut eof_hit = false;
        while decoded <= target_local {
            if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return Ok(false);
            }
            match dec.step_packet_decode(|| match demux.next_packet()? {
                Some((pkt, _)) => {
                    pkts_fed += 1;
                    Ok(PacketInput::Packet(pkt))
                }
                None => Ok(PacketInput::Eof),
            })? {
                PacketStep::Frame => {
                    #[cfg(feature = "gpu")]
                    if let Backend::Native(delivery) = backend {
                        delivery.verify_frame(&dec)?;
                    }
                    #[cfg(not(feature = "gpu"))]
                    let _ = backend;
                    decoded += 1;
                }
                PacketStep::NeedMore => {}
                PacketStep::SegmentEof => {
                    eof_hit = true;
                    break;
                }
            }
        }
        self.sparse.needs_flush = false;
        if eof_hit {
            drop(dec);
            // Consume every remaining packet and the matching SegmentEnd for `seg` so the
            // next segment's decoder does not immediately read the stale EOF marker.
            while !self.sparse.seg_end_popped_in_ring {
                if self.ring.peek(CursorRole::Analysis).is_none() && !self.demux_one()? {
                    break;
                }
                match self.ring.peek(CursorRole::Analysis) {
                    Some(RingItem::Packet { segment, .. }) if *segment == seg => {
                        self.ring.skip_next(CursorRole::Analysis);
                    }
                    Some(RingItem::SegmentEnd { segment }) if *segment == seg => {
                        self.ring.skip_next(CursorRole::Analysis);
                        self.sparse.seg_end_popped_in_ring = true;
                    }
                    _ => break,
                }
            }
            self.analysis.segment = seg + 1;
            if self.analysis.segment >= self.input.len() {
                self.analysis.eof = true;
                return Ok(false);
            }
            self.sparse.enter_segment(self.analysis.next_raw);
            return Ok(true);
        }
        let advance = pkts_fed.saturating_sub(ring_local);
        let mut last_local = None;
        for _ in 0..advance {
            if self.ring.peek(CursorRole::Analysis).is_none() && !self.demux_one()? {
                break;
            }
            if let Some(RingItem::Packet {
                segment,
                indexed_local,
                ..
            }) = self.ring.peek(CursorRole::Analysis)
                && *segment == seg
            {
                last_local = *indexed_local;
                self.ring.skip_next(CursorRole::Analysis);
            } else {
                break;
            }
        }
        if advance > 0 {
            self.sparse.next_pkt_local = last_local.map(|l| l + 1);
        }
        let seg_start = self.sparse.seg_start_raw.unwrap_or(0);
        let raw = seg_start.saturating_add(target_local);
        self.analysis.decoder = Some(dec);
        self.analysis.decoded_raw = Some(raw);
        self.analysis.materialized_raw = Some(raw);
        self.analysis.next_raw = self.analysis.next_raw.max(raw.saturating_add(1));
        Ok(true)
    }

    /// Advance `role` by at most one packet submission or decoded frame.
    fn step_cursor_once(
        &mut self,
        role: CursorRole,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<bool, DecodeError> {
        if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) || self.cursor(role).eof {
            return Ok(false);
        }
        if self.cursor(role).decoder.is_none() && !self.open_cursor_decoder(role)? {
            self.cursor_mut(role).eof = true;
            return Ok(false);
        }
        let mut dec = self
            .cursor_mut(role)
            .decoder
            .take()
            .expect("active decoder");
        let target_seg = self.cursor(role).segment;
        let mut yielded_on_interrupt = false;
        let step = dec.step_packet_decode(|| {
            loop {
                if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                    yielded_on_interrupt = true;
                    return Ok(PacketInput::Yield);
                }
                match self.ring.next(role, SharedPacket::try_clone)? {
                    Some(RingItem::Packet {
                        segment,
                        packet,
                        indexed_local,
                        ..
                    }) if segment == target_seg => {
                        if role == CursorRole::Analysis {
                            if !self.sparse.segment_verified
                                && self.sparse.first_pkt_pts.is_none()
                                && indexed_local == Some(self.sparse.first_pkt_local)
                            {
                                self.sparse.first_pkt_pts = packet.pts();
                            }
                            self.sparse.next_pkt_local = indexed_local.map(|l| l + 1);
                        }
                        return Ok(PacketInput::Packet(packet));
                    }
                    Some(RingItem::Packet { segment, .. }) => {
                        return Err(DecodeError::ConversionError(format!(
                            "packet ring segment mismatch: expected {target_seg}, got {segment}"
                        )));
                    }
                    Some(RingItem::SegmentEnd { segment }) if segment == target_seg => {
                        if role == CursorRole::Analysis {
                            self.sparse.seg_end_popped_in_ring = true;
                        }
                        return Ok(PacketInput::Eof);
                    }
                    Some(RingItem::SegmentEnd { segment }) => {
                        return Err(DecodeError::ConversionError(format!(
                            "packet ring segment EOF mismatch: expected {target_seg}, got {segment}"
                        )));
                    }
                    None => {
                        if !self.demux_one()? {
                            return Ok(PacketInput::Eof);
                        }
                    }
                }
            }
        });
        if yielded_on_interrupt {
            // Cancelled before consuming a packet or sending EOF: keep `dec` intact.
            self.cursor_mut(role).decoder = Some(dec);
            return Ok(false);
        }
        let was_interrupted = interrupted.is_some_and(|f| f.load(Ordering::Relaxed));
        match step {
            Ok(PacketStep::Frame) => {
                #[cfg(feature = "gpu")]
                if let Backend::Native(delivery) = backend {
                    delivery.verify_frame(&dec)?;
                }
                #[cfg(not(feature = "gpu"))]
                let _ = backend;
                if role == CursorRole::Analysis && !self.sparse.segment_verified {
                    if self.sparse.segment_allowed
                        && self.sparse.first_pkt_pts.is_some()
                        && dec.verify_closed_gop_landing(self.sparse.first_pkt_pts)
                    {
                        self.sparse.segment_verified = true;
                    } else {
                        self.sparse.segment_allowed = false;
                    }
                }
                let cursor = self.cursor_mut(role);
                let raw = cursor.next_raw;
                cursor.decoded_raw = Some(raw);
                cursor.materialized_raw = Some(raw);
                cursor.next_raw = raw.saturating_add(1);
                // Keep decoder alive even if interrupted right after decode so consumed
                // packets are never orphaned on resume.
                cursor.decoder = Some(dec);
                Ok(!was_interrupted)
            }
            Ok(PacketStep::NeedMore) => {
                // Keep decoder alive so the packet just popped from `ring` is preserved.
                self.cursor_mut(role).decoder = Some(dec);
                Ok(!was_interrupted)
            }
            Ok(PacketStep::SegmentEof) => {
                drop(dec);
                let seg_count = self.input.len();
                let cursor = self.cursor_mut(role);
                cursor.segment += 1;
                let next_raw = cursor.next_raw;
                let done = cursor.segment >= seg_count;
                if done {
                    cursor.eof = true;
                } else if role == CursorRole::Analysis {
                    self.sparse.enter_segment(next_raw);
                }
                Ok(!done && !was_interrupted)
            }
            Err(err) => {
                drop(dec);
                Err(err)
            }
        }
    }

    /// Preroll both cursors in 1-packet lockstep until `decoded_raw >= Some(start_raw)` or EOF,
    /// verifying indexed-seek startup landing PTS and resetting to frame 0 on mismatch.
    fn preroll_to_start(
        &mut self,
        start_raw: u64,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<(), DecodeError> {
        loop {
            if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                self.analysis.decoder = None;
                self.render.decoder = None;
                self.needs_reset_from_zero = true;
                return Ok(());
            }
            if self.needs_reset_from_zero {
                self.reset_from_zero()?;
            }
            let mut need_reset = false;
            for role in [CursorRole::Analysis, CursorRole::Render] {
                let cursor = self.cursor(role);
                if let Some(expected_pts) = cursor.verify_startup_pts {
                    if cursor.decoded_raw.is_some() {
                        if cursor
                            .decoder
                            .as_ref()
                            .is_some_and(|dec| dec.verify_closed_gop_landing(Some(expected_pts)))
                        {
                            self.cursor_mut(role).verify_startup_pts = None;
                        } else {
                            need_reset = true;
                            break;
                        }
                    } else if cursor.eof {
                        need_reset = true;
                        break;
                    }
                }
            }
            if need_reset {
                self.reset_from_zero()?;
                continue;
            }
            let verifying = self.analysis.verify_startup_pts.is_some()
                || self.render.verify_startup_pts.is_some();
            let a_ready = self.analysis.verify_startup_pts.is_none()
                && (self.analysis.eof || self.analysis.decoded_raw.is_some_and(|d| d >= start_raw));
            let r_ready = self.render.verify_startup_pts.is_none()
                && (self.render.eof || self.render.decoded_raw.is_some_and(|d| d >= start_raw));
            if a_ready && r_ready {
                self.pending_preroll_start = None;
                return Ok(());
            }
            let next_role = if !a_ready
                && (r_ready
                    || self.ring.seq(CursorRole::Analysis) <= self.ring.seq(CursorRole::Render))
            {
                Some(CursorRole::Analysis)
            } else if !r_ready {
                Some(CursorRole::Render)
            } else {
                None
            };
            let step_result = match next_role {
                Some(role) => self.step_cursor_once(role, backend, interrupted),
                None => Ok(false),
            };
            if let Err(err) = step_result {
                if verifying {
                    self.reset_from_zero()?;
                    continue;
                }
                return Err(err);
            }
        }
    }
}

/// Outcome of a nonblocking [`DualCursorRing::try_next_render_frame`] poll.
pub(crate) enum TryRenderFrame {
    /// A decoded and staged frame is ready.
    Frame(SourceFrame),
    /// Native staging lease pool currently has no free slot; caller should retry later.
    WouldBlock,
    /// End of stream or cancellation reached.
    Eof,
}

/// Multi-camera dual-cursor compressed packet-ring driver attached to [`crate::FileSource`].
pub(crate) struct DualCursorRing {
    cameras: Vec<CameraRing>,
    schedule: PairingSchedule,
    start_aligned: u64,
    analysis_aligned: u64,
    render_aligned: u64,
    max_bytes: usize,
    analysis_stride: usize,
    #[cfg(feature = "gpu")]
    stop: Cancel,
}

impl DualCursorRing {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        inputs: &[FileInput],
        expectations: &[CameraExpectation],
        schedule: PairingSchedule,
        start_aligned: u64,
        max_bytes: usize,
        analysis_stride: usize,
        backend: &Backend,
        counters: &Arc<DecodeCounters>,
        interrupted: Option<&AtomicBool>,
    ) -> Result<Self, SourceError> {
        let cam_count = inputs.len();
        let mut cameras = Vec::with_capacity(cam_count);
        let mut start_raws = Vec::with_capacity(cam_count);
        for (idx, (input, &exp)) in inputs.iter().zip(expectations).enumerate() {
            let start_raw = schedule.camera_frame(idx, start_aligned).unwrap_or(0);
            let shared = backend.shared_hw_device().map_err(|e| SourceError::Read {
                reason: format!("camera {idx}: {e}"),
            })?;
            let cam = CameraRing::open(
                input.clone(),
                exp,
                start_raw,
                shared,
                backend.force_software(),
                analysis_stride > 1,
                backend.hw_target(),
                Arc::clone(counters),
            )
            .map_err(|e| SourceError::Read {
                reason: format!("camera {idx}: {e}"),
            })?;
            cameras.push(cam);
            start_raws.push(start_raw);
        }
        for_each_camera(&mut cameras, |idx, cam| {
            cam.preroll_to_start(start_raws[idx], backend, interrupted)
                .map_err(|e| SourceError::Read {
                    reason: format!("camera {idx}: {e}"),
                })
        })?;
        Ok(Self {
            cameras,
            schedule,
            start_aligned,
            analysis_aligned: start_aligned,
            render_aligned: start_aligned,
            max_bytes: max_bytes.max(1),
            analysis_stride: analysis_stride.max(1),
            #[cfg(feature = "gpu")]
            stop: Cancel::new(),
        })
    }

    pub(crate) fn set_analysis_stride(&mut self, stride: usize) {
        self.analysis_stride = stride.max(1);
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.cameras.iter().map(|c| c.ring.retained_bytes()).sum()
    }

    #[cfg(test)]
    pub(crate) fn peak_bytes(&self) -> usize {
        self.cameras.iter().map(|c| c.ring.peak_bytes()).sum()
    }

    fn per_cam_cap(&self) -> usize {
        (self.max_bytes / self.cameras.len().max(1)).max(1)
    }

    /// Whether the compressed packet ring has reached its byte budget while the
    /// delayed render cursor still has buffered frames it can drain to free memory.
    pub(crate) fn analysis_budget_full(&self) -> bool {
        if self.render_aligned >= self.analysis_aligned {
            return false;
        }
        let per_cam_cap = self.per_cam_cap();
        self.retained_bytes() >= self.max_bytes
            || self
                .cameras
                .iter()
                .any(|c| c.ring.retained_bytes() >= per_cam_cap)
    }

    pub(crate) fn render_cursor(&self) -> u64 {
        self.render_aligned
    }

    pub(crate) fn render_codecs(&self) -> Vec<Option<&'static str>> {
        self.cameras
            .iter()
            .map(|c| c.render.decoder.as_ref().and_then(|d| d.codec_name()))
            .collect()
    }

    pub(crate) fn next_analysis_frame(
        &mut self,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<Option<AnalysisFrame>, SourceError> {
        let aligned = self.analysis_aligned;
        let stride = self.analysis_stride as u64;
        let rel = aligned.saturating_sub(self.start_aligned);
        let deliver_pixels = stride <= 1 || rel.is_multiple_of(stride);
        let next_due_aligned = (!deliver_pixels).then(|| {
            self.start_aligned
                .saturating_add(((rel / stride) + 1).saturating_mul(stride))
        });
        let Some(frame_opt) = self.step_cursor(
            CursorRole::Analysis,
            aligned,
            deliver_pixels,
            next_due_aligned,
            backend,
            interrupted,
            false,
        )?
        else {
            return Ok(None);
        };
        if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        self.analysis_aligned = aligned.saturating_add(1);
        Ok(Some(match frame_opt {
            Some(frame) => AnalysisFrame::Frame(frame),
            None => AnalysisFrame::Skipped {
                pts_us: None,
                capture: None,
            },
        }))
    }

    pub(crate) fn next_render_frame(
        &mut self,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<Option<SourceFrame>, SourceError> {
        let aligned = self.render_aligned;
        let Some(frame_opt) = self.step_cursor(
            CursorRole::Render,
            aligned,
            true,
            None,
            backend,
            interrupted,
            false,
        )?
        else {
            return Ok(None);
        };
        if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        self.render_aligned = aligned.saturating_add(1);
        Ok(frame_opt)
    }

    pub(crate) fn try_next_render_frame(
        &mut self,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<TryRenderFrame, SourceError> {
        if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(TryRenderFrame::Eof);
        }
        #[cfg(feature = "gpu")]
        if let Backend::Native(delivery) = backend
            && !delivery.has_free_slots()
        {
            return Ok(TryRenderFrame::WouldBlock);
        }
        let aligned = self.render_aligned;
        let Some(frame_opt) = self.step_cursor(
            CursorRole::Render,
            aligned,
            true,
            None,
            backend,
            interrupted,
            true,
        )?
        else {
            if interrupted.is_some_and(|f| f.load(Ordering::Relaxed))
                || self.cameras.iter().any(|c| c.render.eof)
            {
                return Ok(TryRenderFrame::Eof);
            }
            return Ok(TryRenderFrame::WouldBlock);
        };
        if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(TryRenderFrame::Eof);
        }
        self.render_aligned = aligned.saturating_add(1);
        Ok(match frame_opt {
            Some(frame) => TryRenderFrame::Frame(frame),
            None => TryRenderFrame::Eof,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_cursor(
        &mut self,
        role: CursorRole,
        aligned: u64,
        deliver_pixels: bool,
        next_due_aligned: Option<u64>,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
        nonblocking: bool,
    ) -> Result<Option<Option<SourceFrame>>, SourceError> {
        #[cfg(not(feature = "gpu"))]
        let _ = nonblocking;
        let cam_count = self.cameras.len();
        let mut wants = Vec::with_capacity(cam_count);
        let mut next_dues = Vec::with_capacity(cam_count);
        for idx in 0..cam_count {
            let Some(want) = self.schedule.camera_frame(idx, aligned) else {
                return Ok(None);
            };
            wants.push(want);
            next_dues.push(next_due_aligned.and_then(|d| self.schedule.camera_frame(idx, d)));
        }
        let budgets: Vec<Option<AnalysisBudget>> = if role == CursorRole::Analysis {
            let per_cam_cap = self.per_cam_cap();
            let can_yield_to_render = self.render_aligned < self.analysis_aligned;
            (0..cam_count)
                .map(|idx| {
                    let render_ceiling = self
                        .schedule
                        .camera_frame(idx, self.render_aligned)
                        .unwrap_or(wants[idx]);
                    Some(AnalysisBudget {
                        render_ceiling,
                        per_cam_cap,
                        can_yield_to_render,
                    })
                })
                .collect()
        } else {
            vec![None; cam_count]
        };

        if !deliver_pixels {
            let flags = for_each_camera(&mut self.cameras, |idx, cam| {
                cam.advance_to(
                    role,
                    wants[idx],
                    false,
                    budgets[idx],
                    next_dues[idx],
                    backend,
                    interrupted,
                )
                .map_err(|e| SourceError::Read {
                    reason: format!("camera {idx}: {e}"),
                })
            })?;
            return Ok(flags.into_iter().all(|ok| ok).then_some(None));
        }

        let extract_frame = |cameras: &mut [CameraRing]| -> Result<Option<FrameSet>, SourceError> {
            macro_rules! extract_as {
                ($wrap:expr, $f:expr) => {{
                    let items = for_each_camera(cameras, |idx, cam| {
                        if !cam
                            .advance_to(
                                role,
                                wants[idx],
                                true,
                                budgets[idx],
                                next_dues[idx],
                                backend,
                                interrupted,
                            )
                            .map_err(|e| SourceError::Read {
                                reason: format!("camera {idx}: {e}"),
                            })?
                        {
                            return Ok(None);
                        }
                        let res: Result<Option<_>, DecodeError> = ($f)(cam.decoder_mut(role), idx);
                        res.map_err(|e| SourceError::Read {
                            reason: format!("camera {idx}: {e}"),
                        })
                    })?;
                    Ok(items.into_iter().collect::<Option<Vec<_>>>().map($wrap))
                }};
            }
            match backend {
                Backend::Host {
                    format: HostFormat::P010,
                    ..
                } => extract_as!(FrameSet::P010, |dec: &mut VideoDecoder, _| Ok(Some(
                    dec.extract_p010()?
                ))),
                Backend::Host {
                    format: HostFormat::Nv12,
                    ..
                } => extract_as!(FrameSet::Nv12, |dec: &mut VideoDecoder, _| Ok(Some(
                    dec.extract_nv12()?
                ))),
                Backend::Host {
                    format: HostFormat::Yuv420p,
                    ..
                } => extract_as!(FrameSet::Yuv420p, |dec: &mut VideoDecoder, _| Ok(Some(
                    dec.extract_yuv420p()?
                ))),
                #[cfg(feature = "gpu")]
                Backend::Native(delivery) => {
                    let stop = &self.stop;
                    extract_as!(NativeDelivery::assemble, |dec: &mut VideoDecoder, cam| {
                        delivery.stage_camera(dec, cam, stop, interrupted, nonblocking)
                    })
                }
            }
        };

        Ok(extract_frame(&mut self.cameras)?.map(|fs| Some(SourceFrame::untimed(fs))))
    }
}

/// Run `f(camera_idx, camera)` across all cameras (inline for mono, scoped threads for multi-cam),
/// propagating any camera error even when another camera returned early.
fn for_each_camera<T: Send>(
    cameras: &mut [CameraRing],
    f: impl Fn(usize, &mut CameraRing) -> Result<T, SourceError> + Sync,
) -> Result<Vec<T>, SourceError> {
    if cameras.len() == 1 {
        return Ok(vec![f(0, &mut cameras[0])?]);
    }
    let results: Vec<Result<T, SourceError>> = std::thread::scope(|s| {
        let f = &f;
        let handles: Vec<_> = cameras
            .iter_mut()
            .enumerate()
            .map(|(idx, cam)| s.spawn(move || f(idx, cam)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    results.into_iter().collect()
}
