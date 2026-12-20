//! Byte-bounded compressed packet ring for single-pass, dual-cursor lookahead decoding.
//!
//! Demuxes each input recording once into immutable refcounted FFmpeg packets
//! ([`SharedPacket`], zero payload copies via `av_packet_ref`) and feeds two
//! independent cursors from the same ring:
//! - an **analysis cursor** leading by up to `lookahead_frames`, suppressing
//!   pixel staging/export/conversion on non-due frames, and
//! - a **delayed render cursor** decoding continuously from the start without
//!   rewinding and evicting consumed packets immediately behind it.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use reco_core::calibration::FrameSync;
use reco_core::source::{AnalysisFrame, FrameSet, SourceError, SourceFrame};

use crate::FileInput;
#[cfg(feature = "gpu")]
use crate::decode_stream::Cancel;
use crate::ffmpeg::ColorMetadata;
use crate::ffmpeg::decoder::packet::{PacketDemuxer, SegmentCodecConfig, SharedPacket};
use crate::ffmpeg::decoder::{
    DecodeBackend, DecodeCounters, DecodeError, PacketStep, SharedHwDevice, VideoDecoder,
};
use crate::file_source::decode::{Backend, HostFormat};
#[cfg(feature = "gpu")]
use crate::zero_copy::NativeDelivery;

/// One entry stored in a [`PacketRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RingItem<P> {
    /// Compressed video packet belonging to segment `segment`.
    Packet {
        segment: usize,
        packet: P,
        bytes: usize,
    },
    /// Logical end-of-stream marker for segment `segment` so decoders drain cleanly
    /// before switching to `segment + 1`.
    SegmentEnd { segment: usize },
}

impl<P> RingItem<P> {
    fn bytes(&self) -> usize {
        match self {
            Self::Packet { bytes, .. } => *bytes,
            Self::SegmentEnd { .. } => 0,
        }
    }
}

/// Pure, byte-accounted dual-cursor ring buffer for compressed packets.
///
/// Maintains `base_seq == analysis_seq.min(render_seq)` and evicts entries
/// strictly behind both cursors so `retained_bytes` tracks the live window exactly.
pub(crate) struct PacketRing<P> {
    entries: VecDeque<RingItem<P>>,
    base_seq: u64,
    analysis_seq: u64,
    render_seq: u64,
    retained_bytes: usize,
    peak_bytes: usize,
}

impl<P> PacketRing<P> {
    pub(crate) fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            base_seq: 0,
            analysis_seq: 0,
            render_seq: 0,
            retained_bytes: 0,
            peak_bytes: 0,
        }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    pub(crate) fn analysis_seq(&self) -> u64 {
        self.analysis_seq
    }

    pub(crate) fn render_seq(&self) -> u64 {
        self.render_seq
    }

    #[cfg(test)]
    pub(crate) fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn push_packet(&mut self, segment: usize, packet: P, bytes: usize) {
        self.entries.push_back(RingItem::Packet {
            segment,
            packet,
            bytes,
        });
        self.retained_bytes = self.retained_bytes.saturating_add(bytes);
        self.peak_bytes = self.peak_bytes.max(self.retained_bytes);
    }

    pub(crate) fn push_segment_end(&mut self, segment: usize) {
        self.entries.push_back(RingItem::SegmentEnd { segment });
    }

    /// Read the next item for the analysis cursor (`None` if demuxer must push more).
    pub(crate) fn next_analysis<E>(
        &mut self,
        clone_fn: impl Fn(&P) -> Result<P, E>,
    ) -> Result<Option<RingItem<P>>, E> {
        self.pop_cursor(true, clone_fn)
    }

    /// Read the next item for the render cursor (`None` if demuxer must push more).
    pub(crate) fn next_render<E>(
        &mut self,
        clone_fn: impl Fn(&P) -> Result<P, E>,
    ) -> Result<Option<RingItem<P>>, E> {
        self.pop_cursor(false, clone_fn)
    }

    fn pop_cursor<E>(
        &mut self,
        is_analysis: bool,
        clone_fn: impl Fn(&P) -> Result<P, E>,
    ) -> Result<Option<RingItem<P>>, E> {
        let seq = if is_analysis {
            self.analysis_seq
        } else {
            self.render_seq
        };
        let offset = usize::try_from(seq.checked_sub(self.base_seq).expect("cursor >= base_seq"))
            .expect("ring offset fits usize");
        if offset >= self.entries.len() {
            return Ok(None);
        }

        let other_seq = if is_analysis {
            self.render_seq
        } else {
            self.analysis_seq
        };
        // If this cursor sits at the front of the ring and the other cursor is strictly ahead,
        // move the item out directly without cloning and advance `base_seq`.
        let item = if offset == 0 && other_seq > seq {
            let popped = self.entries.pop_front().expect("offset 0 exists");
            self.base_seq += 1;
            self.retained_bytes = self.retained_bytes.saturating_sub(popped.bytes());
            popped
        } else {
            match &self.entries[offset] {
                RingItem::Packet {
                    segment,
                    packet,
                    bytes,
                } => RingItem::Packet {
                    segment: *segment,
                    packet: clone_fn(packet)?,
                    bytes: *bytes,
                },
                RingItem::SegmentEnd { segment } => RingItem::SegmentEnd { segment: *segment },
            }
        };

        if is_analysis {
            self.analysis_seq += 1;
        } else {
            self.render_seq += 1;
        }
        self.evict_consumed();
        Ok(Some(item))
    }

    fn evict_consumed(&mut self) {
        let min_cursor = self.analysis_seq.min(self.render_seq);
        while self.base_seq < min_cursor {
            let popped = self
                .entries
                .pop_front()
                .expect("entry exists below min cursor");
            self.base_seq += 1;
            self.retained_bytes = self.retained_bytes.saturating_sub(popped.bytes());
        }
    }
}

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
    next_raw: u64,
    eof: bool,
    force_software: bool,
}

impl CursorState {
    fn new(start_raw: u64, force_software: bool) -> Self {
        Self {
            decoder: None,
            segment: 0,
            decoded_raw: None,
            next_raw: start_raw,
            eof: false,
            force_software,
        }
    }
}

/// Byte-pressure and render-lockstep bounds enforced during analysis packet ingestion.
#[derive(Clone, Copy)]
struct AnalysisBudget {
    /// Next raw frame ordinal required by the delayed render cursor; render may
    /// step in 1-packet lockstep up to (and including) this frame to evict
    /// leading discard runs without skipping any undelivered render frame.
    render_ceiling: u64,
    /// Per-camera compressed byte cap (`max_bytes / camera_count`).
    per_cam_cap: usize,
    /// True when `render_aligned < analysis_aligned` so pausing analysis lets
    /// `Session` drain buffered render frames before retrying.
    can_yield_to_render: bool,
}

/// Per-camera demuxer, compressed packet ring, and dual (analysis + render) decoders.
struct CameraRing {
    input: FileInput,
    expectation: CameraExpectation,
    shared_device: Option<SharedHwDevice>,
    initial_force_software: bool,
    d3d11_adapter_index: Option<u32>,
    counters: Arc<DecodeCounters>,
    demuxer: Option<PacketDemuxer>,
    demux_segment: usize,
    demux_eof: bool,
    segment_configs: Vec<Option<Arc<SegmentCodecConfig>>>,
    ring: PacketRing<SharedPacket>,
    analysis: CursorState,
    render: CursorState,
    /// Expected first decoded picture PTS when startup used an indexed keyframe seek;
    /// cleared once each cursor verifies `!has_b_frames() && decoded_pts() == Some(pts)`.
    verify_analysis_first_pts: Option<i64>,
    verify_render_first_pts: Option<i64>,
    /// Start raw ordinal whose startup preroll and indexed-seek landing verification
    /// have not yet completed (e.g. if `enable_packet_ring` was cancelled mid-preroll).
    pending_preroll_start: Option<u64>,
    /// Set when startup preroll was interrupted after partially consuming packets so
    /// resuming reopens cleanly at frame 0 instead of dropping consumed keyframes.
    needs_reset_from_zero: bool,
}

impl CameraRing {
    fn open(
        input: FileInput,
        expectation: CameraExpectation,
        start_raw: u64,
        shared_device: Option<SharedHwDevice>,
        force_software: bool,
        d3d11_adapter_index: Option<u32>,
        counters: Arc<DecodeCounters>,
    ) -> Result<Self, DecodeError> {
        let seg_count = input.len();
        let mut segment_configs = vec![None; seg_count];
        let (mut demuxer, mut cfg) = PacketDemuxer::open(&input.segments()[0])?;
        let (kf_start, expected_pts) = if !input.is_chained() && start_raw > 0 {
            match demuxer.try_seek_indexed_keyframe(start_raw)? {
                Some((kf, pts)) => (kf, Some(pts)),
                None => {
                    // Reopen cleanly at frame 0 in case a failed fast-seek moved the demuxer.
                    let (fresh_demux, fresh_cfg) = PacketDemuxer::open(&input.segments()[0])?;
                    demuxer = fresh_demux;
                    cfg = fresh_cfg;
                    (0, None)
                }
            }
        } else {
            (0, None)
        };
        segment_configs[0] = Some(cfg);
        Ok(Self {
            input,
            expectation,
            shared_device,
            initial_force_software: force_software,
            d3d11_adapter_index,
            counters,
            demuxer: Some(demuxer),
            demux_segment: 0,
            demux_eof: false,
            segment_configs,
            ring: PacketRing::new(),
            analysis: CursorState::new(kf_start, force_software),
            render: CursorState::new(kf_start, force_software),
            verify_analysis_first_pts: expected_pts,
            verify_render_first_pts: expected_pts,
            pending_preroll_start: Some(start_raw),
            needs_reset_from_zero: false,
        })
    }

    fn reset_from_zero(&mut self) -> Result<(), DecodeError> {
        // Drop both decoders first so hardware surfaces are released before reopening.
        self.analysis.decoder = None;
        self.render.decoder = None;
        let seg_count = self.input.len();
        let mut segment_configs = vec![None; seg_count];
        let (demuxer, cfg) = PacketDemuxer::open(&self.input.segments()[0])?;
        segment_configs[0] = Some(cfg);
        self.demuxer = Some(demuxer);
        self.demux_segment = 0;
        self.demux_eof = false;
        self.segment_configs = segment_configs;
        self.ring = PacketRing::new();
        self.analysis = CursorState::new(0, self.initial_force_software);
        self.render = CursorState::new(0, self.initial_force_software);
        self.verify_analysis_first_pts = None;
        self.verify_render_first_pts = None;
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
        let next = self
            .demuxer
            .as_mut()
            .expect("active demuxer")
            .next_packet()?;
        match next {
            Some(pkt) => {
                let bytes = pkt.memory_bytes();
                self.ring.push_packet(seg, pkt, bytes);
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

    fn open_cursor_decoder(&mut self, is_analysis: bool) -> Result<bool, DecodeError> {
        let seg = if is_analysis {
            self.analysis.segment
        } else {
            self.render.segment
        };
        if seg >= self.input.len() {
            return Ok(false);
        }
        while self.segment_configs[seg].is_none() {
            if !self.demux_one()? {
                return Ok(false);
            }
        }
        let cfg = Arc::clone(self.segment_configs[seg].as_ref().expect("segment config"));
        let force_sw = if is_analysis {
            self.analysis.force_software
        } else {
            self.render.force_software
        };
        let mut dec = VideoDecoder::open_from_segment_config(
            &cfg,
            self.shared_device.as_ref(),
            force_sw,
            self.d3d11_adapter_index,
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
        let cursor = if is_analysis {
            &mut self.analysis
        } else {
            &mut self.render
        };
        if dec.backend() == DecodeBackend::Software {
            cursor.force_software = true;
        }
        cursor.decoder = Some(dec);
        Ok(true)
    }

    /// Advance the selected cursor (`is_analysis`) until `decoded_raw == Some(want_raw)`.
    /// Returns `Ok(false)` at EOF, cancellation, or mid-frame analysis byte-cap yield.
    fn advance_to(
        &mut self,
        is_analysis: bool,
        want_raw: u64,
        analysis_budget: Option<AnalysisBudget>,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<bool, DecodeError> {
        // Complete any startup preroll / indexed-seek landing verification that was
        // interrupted during `DualCursorRing::open` before delivering any frame.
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
            let (cur_decoded, cur_eof) = if is_analysis {
                (self.analysis.decoded_raw, self.analysis.eof)
            } else {
                (self.render.decoded_raw, self.render.eof)
            };
            if cur_eof {
                return Ok(false);
            }
            if cur_decoded.is_some_and(|cur| cur >= want_raw) {
                return Ok(true);
            }
            if is_analysis && let Some(budget) = analysis_budget {
                while self.ring.retained_bytes() >= budget.per_cam_cap {
                    if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                        return Ok(false);
                    }
                    let render_can_step = !self.render.eof
                        && self
                            .render
                            .decoded_raw
                            .is_none_or(|d| d < budget.render_ceiling)
                        && self.ring.render_seq() < self.ring.analysis_seq();
                    if render_can_step {
                        self.step_cursor_once(false, backend, interrupted)?;
                    } else if budget.can_yield_to_render {
                        return Ok(false);
                    } else {
                        // Single oversized packet exceeds `per_cam_cap` while both
                        // cursors are aligned: allow forward progress.
                        break;
                    }
                }
            }
            if !self.step_cursor_once(is_analysis, backend, interrupted)? {
                return Ok(false);
            }
        }
    }

    /// Advance `is_analysis` by at most one packet submission or decoded frame.
    /// Returns `Ok(true)` if the cursor still has work, or `Ok(false)` at EOF / cancellation.
    fn step_cursor_once(
        &mut self,
        is_analysis: bool,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
    ) -> Result<bool, DecodeError> {
        if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(false);
        }
        let (has_decoder, cur_eof) = if is_analysis {
            (self.analysis.decoder.is_some(), self.analysis.eof)
        } else {
            (self.render.decoder.is_some(), self.render.eof)
        };
        if cur_eof {
            return Ok(false);
        }
        if !has_decoder && !self.open_cursor_decoder(is_analysis)? {
            if is_analysis {
                self.analysis.eof = true;
            } else {
                self.render.eof = true;
            }
            return Ok(false);
        }
        let mut dec = if is_analysis {
            self.analysis
                .decoder
                .take()
                .expect("active analysis decoder")
        } else {
            self.render.decoder.take().expect("active render decoder")
        };
        let target_seg = if is_analysis {
            self.analysis.segment
        } else {
            self.render.segment
        };
        let step = dec.step_packet_decode(|| {
            loop {
                if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                    return Ok(None);
                }
                let item = if is_analysis {
                    self.ring.next_analysis(SharedPacket::try_clone)?
                } else {
                    self.ring.next_render(SharedPacket::try_clone)?
                };
                match item {
                    Some(RingItem::Packet {
                        segment, packet, ..
                    }) if segment == target_seg => return Ok(Some(packet)),
                    Some(RingItem::Packet { segment, .. }) => {
                        return Err(DecodeError::ConversionError(format!(
                            "packet ring segment mismatch: expected {target_seg}, got {segment}"
                        )));
                    }
                    Some(RingItem::SegmentEnd { .. }) => return Ok(None),
                    None => {
                        if !self.demux_one()? {
                            return Ok(None);
                        }
                    }
                }
            }
        });
        if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
            drop(dec);
            return Ok(false);
        }
        match step {
            Ok(PacketStep::Frame) => {
                #[cfg(feature = "gpu")]
                if let Backend::Native(delivery) = backend {
                    delivery.verify_frame(&dec)?;
                }
                #[cfg(not(feature = "gpu"))]
                let _ = backend;
                let cursor = if is_analysis {
                    &mut self.analysis
                } else {
                    &mut self.render
                };
                cursor.decoded_raw = Some(cursor.next_raw);
                cursor.next_raw = cursor.next_raw.saturating_add(1);
                cursor.decoder = Some(dec);
                Ok(true)
            }
            Ok(PacketStep::NeedMore) => {
                let cursor = if is_analysis {
                    &mut self.analysis
                } else {
                    &mut self.render
                };
                cursor.decoder = Some(dec);
                Ok(true)
            }
            Ok(PacketStep::SegmentEof) => {
                drop(dec);
                let cursor = if is_analysis {
                    &mut self.analysis
                } else {
                    &mut self.render
                };
                cursor.segment += 1;
                if cursor.segment >= self.input.len() {
                    cursor.eof = true;
                    return Ok(false);
                }
                Ok(true)
            }
            Err(err) => {
                drop(dec);
                Err(err)
            }
        }
    }

    /// Preroll both analysis and render cursors in 1-packet lockstep until both
    /// reach `decoded_raw == Some(start_raw)` (inclusive) or EOF.
    ///
    /// When startup used an indexed keyframe seek, verifies each cursor's first
    /// decoded picture has `!has_b_frames() && decoded_pts() == Some(expected_pts)`.
    /// Streams that suppress post-seek pictures (e.g. H.264 `intra-refresh=1`) fail
    /// verification, reopen cleanly at frame 0, and fall back to lockstep preroll.
    ///
    /// Alternating at packet granularity ensures even thousands of leading
    /// edit-list `AV_PKT_FLAG_DISCARD` packets before frame 0 (or long sequential
    /// prerolls across segments) retain at most 1 packet in RAM.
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
            if let Some(expected_pts) = self.verify_analysis_first_pts {
                if self.analysis.decoded_raw.is_some() {
                    let landed_ok = self
                        .analysis
                        .decoder
                        .as_ref()
                        .is_some_and(|dec| dec.verify_closed_gop_landing(Some(expected_pts)));
                    if landed_ok {
                        self.verify_analysis_first_pts = None;
                    } else {
                        self.reset_from_zero()?;
                        continue;
                    }
                } else if self.analysis.eof {
                    self.reset_from_zero()?;
                    continue;
                }
            }
            if let Some(expected_pts) = self.verify_render_first_pts {
                if self.render.decoded_raw.is_some() {
                    let landed_ok = self
                        .render
                        .decoder
                        .as_ref()
                        .is_some_and(|dec| dec.verify_closed_gop_landing(Some(expected_pts)));
                    if landed_ok {
                        self.verify_render_first_pts = None;
                    } else {
                        self.reset_from_zero()?;
                        continue;
                    }
                } else if self.render.eof {
                    self.reset_from_zero()?;
                    continue;
                }
            }
            let verifying =
                self.verify_analysis_first_pts.is_some() || self.verify_render_first_pts.is_some();
            let a_ready = self.verify_analysis_first_pts.is_none()
                && (self.analysis.eof || self.analysis.decoded_raw.is_some_and(|d| d >= start_raw));
            let r_ready = self.verify_render_first_pts.is_none()
                && (self.render.eof || self.render.decoded_raw.is_some_and(|d| d >= start_raw));
            if a_ready && r_ready {
                self.pending_preroll_start = None;
                return Ok(());
            }
            let step_result =
                if !a_ready && (r_ready || self.ring.analysis_seq() <= self.ring.render_seq()) {
                    self.step_cursor_once(true, backend, interrupted)
                } else if !r_ready {
                    self.step_cursor_once(false, backend, interrupted)
                } else {
                    Ok(false)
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

    fn decoder_mut(&mut self, is_analysis: bool) -> &mut VideoDecoder {
        if is_analysis {
            self.analysis
                .decoder
                .as_mut()
                .expect("decoded analysis frame")
        } else {
            self.render.decoder.as_mut().expect("decoded render frame")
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
    sync: FrameSync,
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
        sync: FrameSync,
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
            let start_raw = sync
                .camera_frame(cam_count, idx, start_aligned)
                .unwrap_or(0);
            let shared = backend.shared_hw_device().map_err(|e| SourceError::Read {
                reason: format!("camera {idx}: {e}"),
            })?;
            let cam = CameraRing::open(
                input.clone(),
                exp,
                start_raw,
                shared,
                backend.force_software(),
                backend.d3d11_adapter_index(),
                Arc::clone(counters),
            )
            .map_err(|e| SourceError::Read {
                reason: format!("camera {idx}: {e}"),
            })?;
            cameras.push(cam);
            start_raws.push(start_raw);
        }
        // Advance both cursors in lockstep through any non-keyframe preroll before
        // `start_aligned` so preroll packets are evicted immediately (O(1) RAM).
        if cameras.len() == 1 {
            cameras[0]
                .preroll_to_start(start_raws[0], backend, interrupted)
                .map_err(|e| SourceError::Read {
                    reason: format!("camera 0: {e}"),
                })?;
        } else {
            std::thread::scope(|scope| {
                let handles: Vec<_> = cameras
                    .iter_mut()
                    .enumerate()
                    .map(|(idx, cam)| {
                        let start_raw = start_raws[idx];
                        scope.spawn(move || {
                            cam.preroll_to_start(start_raw, backend, interrupted)
                                .map_err(|e| SourceError::Read {
                                    reason: format!("camera {idx}: {e}"),
                                })
                        })
                    })
                    .collect();
                for handle in handles {
                    handle.join().unwrap_or_else(|_| {
                        Err(SourceError::Read {
                            reason: "packet-ring preroll thread panicked".into(),
                        })
                    })?;
                }
                Ok::<(), SourceError>(())
            })?;
        }
        Ok(Self {
            cameras,
            sync,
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
        let deliver_pixels = self.analysis_stride <= 1
            || (aligned.saturating_sub(self.start_aligned))
                .is_multiple_of(self.analysis_stride as u64);
        let Some(frame_opt) =
            self.step_cursor(true, aligned, deliver_pixels, backend, interrupted, false)?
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
        let Some(frame_opt) =
            self.step_cursor(false, aligned, true, backend, interrupted, false)?
        else {
            return Ok(None);
        };
        if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        self.render_aligned = aligned.saturating_add(1);
        Ok(frame_opt)
    }

    /// Nonblocking render-cursor poll: returns `WouldBlock` immediately without
    /// waiting when native staging lease pools have no free slot.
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
        let Some(frame_opt) = self.step_cursor(false, aligned, true, backend, interrupted, true)?
        else {
            if interrupted.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return Ok(TryRenderFrame::Eof);
            }
            if self.cameras.iter().any(|c| c.render.eof) {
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

    fn step_cursor(
        &mut self,
        is_analysis: bool,
        aligned: u64,
        deliver_pixels: bool,
        backend: &Backend,
        interrupted: Option<&AtomicBool>,
        nonblocking: bool,
    ) -> Result<Option<Option<SourceFrame>>, SourceError> {
        #[cfg(not(feature = "gpu"))]
        let _ = nonblocking;
        let cam_count = self.cameras.len();
        let mut wants = Vec::with_capacity(cam_count);
        for idx in 0..cam_count {
            let Some(want) = self.sync.camera_frame(cam_count, idx, aligned) else {
                return Ok(None);
            };
            wants.push(want);
        }
        let analysis_budgets: Vec<Option<AnalysisBudget>> = if is_analysis {
            let per_cam_cap = self.per_cam_cap();
            let can_yield_to_render = self.render_aligned < self.analysis_aligned;
            (0..cam_count)
                .map(|idx| {
                    let render_ceiling = self
                        .sync
                        .camera_frame(cam_count, idx, self.render_aligned)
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
            let all_ok = advance_all_cameras(
                &mut self.cameras,
                &wants,
                &analysis_budgets,
                is_analysis,
                backend,
                interrupted,
            )?;
            return Ok(all_ok.then_some(None));
        }

        #[cfg(feature = "gpu")]
        let stop = &self.stop;
        let frame_set = match backend {
            Backend::Host {
                format: HostFormat::P010,
                ..
            } => {
                let Some(cams) = advance_and_extract(
                    &mut self.cameras,
                    &wants,
                    &analysis_budgets,
                    is_analysis,
                    backend,
                    interrupted,
                    |dec, _| Ok(Some(dec.extract_p010()?)),
                )?
                else {
                    return Ok(None);
                };
                FrameSet::P010(cams)
            }
            Backend::Host {
                format: HostFormat::Nv12,
                ..
            } => {
                let Some(cams) = advance_and_extract(
                    &mut self.cameras,
                    &wants,
                    &analysis_budgets,
                    is_analysis,
                    backend,
                    interrupted,
                    |dec, _| Ok(Some(dec.extract_nv12()?)),
                )?
                else {
                    return Ok(None);
                };
                FrameSet::Nv12(cams)
            }
            Backend::Host {
                format: HostFormat::Yuv420p,
                ..
            } => {
                let Some(cams) = advance_and_extract(
                    &mut self.cameras,
                    &wants,
                    &analysis_budgets,
                    is_analysis,
                    backend,
                    interrupted,
                    |dec, _| Ok(Some(dec.extract_yuv420p()?)),
                )?
                else {
                    return Ok(None);
                };
                FrameSet::Yuv420p(cams)
            }
            #[cfg(feature = "gpu")]
            Backend::Native(delivery) => {
                let Some(cams) = advance_and_extract(
                    &mut self.cameras,
                    &wants,
                    &analysis_budgets,
                    is_analysis,
                    backend,
                    interrupted,
                    |dec, cam| delivery.stage_camera(dec, cam, stop, interrupted, nonblocking),
                )?
                else {
                    return Ok(None);
                };
                NativeDelivery::assemble(cams)
            }
        };
        Ok(Some(Some(SourceFrame::untimed(frame_set))))
    }
}

fn advance_all_cameras(
    cameras: &mut [CameraRing],
    wants: &[u64],
    budgets: &[Option<AnalysisBudget>],
    is_analysis: bool,
    backend: &Backend,
    interrupted: Option<&AtomicBool>,
) -> Result<bool, SourceError> {
    if cameras.len() == 1 {
        return cameras[0]
            .advance_to(is_analysis, wants[0], budgets[0], backend, interrupted)
            .map_err(|e| SourceError::Read {
                reason: format!("camera 0: {e}"),
            });
    }
    let results: Vec<Result<bool, SourceError>> = std::thread::scope(|s| {
        let handles: Vec<_> = cameras
            .iter_mut()
            .zip(wants)
            .zip(budgets)
            .enumerate()
            .map(|(idx, ((cam, &want), &budget))| {
                s.spawn(move || {
                    cam.advance_to(is_analysis, want, budget, backend, interrupted)
                        .map_err(|e| SourceError::Read {
                            reason: format!("camera {idx}: {e}"),
                        })
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut all_ok = true;
    for res in results {
        if !res? {
            all_ok = false;
        }
    }
    Ok(all_ok)
}

fn advance_and_extract<T: Send>(
    cameras: &mut [CameraRing],
    wants: &[u64],
    budgets: &[Option<AnalysisBudget>],
    is_analysis: bool,
    backend: &Backend,
    interrupted: Option<&AtomicBool>,
    extract: impl Fn(&mut VideoDecoder, usize) -> Result<Option<T>, DecodeError> + Sync,
) -> Result<Option<Vec<T>>, SourceError> {
    if cameras.len() == 1 {
        if !cameras[0]
            .advance_to(is_analysis, wants[0], budgets[0], backend, interrupted)
            .map_err(|e| SourceError::Read {
                reason: format!("camera 0: {e}"),
            })?
        {
            return Ok(None);
        }
        return extract(cameras[0].decoder_mut(is_analysis), 0)
            .map(|opt| opt.map(|v| vec![v]))
            .map_err(|e| SourceError::Read {
                reason: format!("camera 0: {e}"),
            });
    }
    let results: Vec<Result<Option<T>, SourceError>> = std::thread::scope(|s| {
        let extract = &extract;
        let handles: Vec<_> = cameras
            .iter_mut()
            .zip(wants)
            .zip(budgets)
            .enumerate()
            .map(|(idx, ((cam, &want), &budget))| {
                s.spawn(move || {
                    if !cam
                        .advance_to(is_analysis, want, budget, backend, interrupted)
                        .map_err(|e| SourceError::Read {
                            reason: format!("camera {idx}: {e}"),
                        })?
                    {
                        return Ok(None);
                    }
                    extract(cam.decoder_mut(is_analysis), idx).map_err(|e| SourceError::Read {
                        reason: format!("camera {idx}: {e}"),
                    })
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::with_capacity(results.len());
    let mut all_some = true;
    for res in results {
        match res? {
            Some(val) => out.push(val),
            None => all_some = false,
        }
    }
    Ok(all_some.then_some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_ring_evicts_consumed_entries_and_tracks_exact_bytes() {
        let mut ring = PacketRing::<u64>::new();
        for i in 0..10u64 {
            ring.push_packet(0, i, (i as usize + 1) * 100);
        }
        assert_eq!(ring.retained_bytes(), 5_500);
        assert_eq!(ring.len(), 10);

        // Analysis reads 4 packets ahead: nothing evicted yet.
        for i in 0..4u64 {
            let item = ring.next_analysis(|p| Ok::<_, ()>(*p)).unwrap().unwrap();
            assert_eq!(
                item,
                RingItem::Packet {
                    segment: 0,
                    packet: i,
                    bytes: (i as usize + 1) * 100,
                }
            );
        }
        assert_eq!(ring.retained_bytes(), 5_500);
        assert_eq!(ring.len(), 10);

        // Render consumes 3 packets: front 3 entries evicted immediately.
        for i in 0..3u64 {
            let item = ring.next_render(|p| Ok::<_, ()>(*p)).unwrap().unwrap();
            assert_eq!(
                item,
                RingItem::Packet {
                    segment: 0,
                    packet: i,
                    bytes: (i as usize + 1) * 100,
                }
            );
        }
        assert_eq!(ring.len(), 7);
        assert_eq!(ring.retained_bytes(), 5_500 - 600);

        // Drain both cursors across a segment boundary.
        ring.push_segment_end(0);
        ring.push_packet(1, 99, 777);
        while ring.next_analysis(|p| Ok::<_, ()>(*p)).unwrap().is_some() {}
        let mut render_items = Vec::new();
        while let Some(item) = ring.next_render(|p| Ok::<_, ()>(*p)).unwrap() {
            render_items.push(item);
        }
        assert_eq!(ring.len(), 0);
        assert_eq!(ring.retained_bytes(), 0);
        assert_eq!(ring.peak_bytes(), 5_677);
        assert!(matches!(
            render_items.last(),
            Some(RingItem::Packet {
                segment: 1,
                packet: 99,
                bytes: 777
            })
        ));
    }

    #[test]
    fn shared_packet_try_clone_shares_payload_buffer_without_copying() {
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("pkt.mp4");
        let cfg = crate::ffmpeg::encoder::EncoderConfig {
            software_only: true,
            codec: Some(crate::output::Codec::H264),
            preset: Some("ultrafast".into()),
            gop_size: Some(4),
            ..Default::default()
        };
        let mut enc = crate::ffmpeg::encoder::VideoEncoder::new(
            &clip,
            64,
            64,
            ffmpeg_next::Rational(30, 1),
            &cfg,
        )
        .unwrap();
        let pixels = vec![128u8; 64 * 64 * 3 / 2];
        for _ in 0..8 {
            enc.write_nv12_frame(&pixels, None).unwrap();
        }
        enc.finish().unwrap();

        let (mut demux, _) = PacketDemuxer::open(&clip).unwrap();
        let first = demux.next_packet().unwrap().expect("first packet");
        assert!(first.is_key());
        assert!(first.memory_bytes() > std::mem::size_of::<ffmpeg_next::ffi::AVPacket>());
        let cloned = first.try_clone().unwrap();
        assert_eq!(
            first.data_ptr(),
            cloned.data_ptr(),
            "SharedPacket::try_clone must share AVBufferRef without payload memcpy"
        );
    }

    #[test]
    fn packet_ring_randomized_state_machine_invariants() {
        // Deterministic LCG fuzz over 2,000 random push / segment-end / analysis / render steps.
        let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
        let mut next_rand = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 32
        };

        let mut ring = PacketRing::<u64>::new();
        let mut oracle: Vec<RingItem<u64>> = Vec::new();
        let mut analysis_out: Vec<RingItem<u64>> = Vec::new();
        let mut render_out: Vec<RingItem<u64>> = Vec::new();
        let mut next_pkt_id = 0u64;
        let mut current_seg = 0usize;

        for _ in 0..2_000 {
            let op = next_rand() % 10;
            match op {
                0..=3 => {
                    let bytes = ((next_rand() % 4096) as usize) + 1;
                    ring.push_packet(current_seg, next_pkt_id, bytes);
                    oracle.push(RingItem::Packet {
                        segment: current_seg,
                        packet: next_pkt_id,
                        bytes,
                    });
                    next_pkt_id += 1;
                }
                4 => {
                    ring.push_segment_end(current_seg);
                    oracle.push(RingItem::SegmentEnd {
                        segment: current_seg,
                    });
                    current_seg += 1;
                }
                5..=7 => {
                    if let Some(item) = ring.next_analysis(|p| Ok::<_, ()>(*p)).unwrap() {
                        analysis_out.push(item);
                    }
                }
                _ => {
                    if let Some(item) = ring.next_render(|p| Ok::<_, ()>(*p)).unwrap() {
                        render_out.push(item);
                    }
                }
            }
            let min_c = (analysis_out.len() as u64).min(render_out.len() as u64);
            let expected_len = oracle.len() - min_c as usize;
            let expected_bytes: usize = oracle[min_c as usize..].iter().map(RingItem::bytes).sum();
            assert_eq!(ring.len(), expected_len);
            assert_eq!(ring.retained_bytes(), expected_bytes);
        }

        while let Some(item) = ring.next_analysis(|p| Ok::<_, ()>(*p)).unwrap() {
            analysis_out.push(item);
        }
        while let Some(item) = ring.next_render(|p| Ok::<_, ()>(*p)).unwrap() {
            render_out.push(item);
        }
        assert_eq!(ring.len(), 0);
        assert_eq!(ring.retained_bytes(), 0);
        assert_eq!(analysis_out, oracle);
        assert_eq!(render_out, oracle);
    }

    #[test]
    fn file_source_packet_ring_matches_single_cursor_across_segments_sync_and_bframes() {
        let dir = tempfile::tempdir().unwrap();
        let make_clip = |name: &str, codec: crate::output::Codec, base_luma: u8, frames: usize| {
            let path = dir.path().join(name);
            let cfg = crate::ffmpeg::encoder::EncoderConfig {
                software_only: true,
                codec: Some(codec),
                preset: Some("ultrafast".into()),
                gop_size: Some(6),
                ..Default::default()
            };
            let mut enc = crate::ffmpeg::encoder::VideoEncoder::new(
                &path,
                64,
                64,
                ffmpeg_next::Rational(30, 1),
                &cfg,
            )
            .unwrap();
            for i in 0..frames {
                let mut nv12 = vec![128u8; 64 * 64 * 3 / 2];
                let y = base_luma.wrapping_add((i as u8).wrapping_mul(7));
                nv12[..64 * 64].fill(y);
                enc.write_nv12_frame(&nv12, None).unwrap();
            }
            enc.finish().unwrap();
            path
        };

        // 2-segment stereo chain (mixed H.264 + HEVC for B-frames & segment rollover) + sync offset.
        let l0 = make_clip("l0.mp4", crate::output::Codec::H264, 40, 12);
        let l1 = make_clip("l1.mp4", crate::output::Codec::HEVC, 120, 12);
        let r0 = make_clip("r0.mp4", crate::output::Codec::H264, 60, 12);
        let r1 = make_clip("r1.mp4", crate::output::Codec::HEVC, 140, 12);

        let sync = FrameSync::new(2, 0.0).unwrap();
        let open_src = || {
            use reco_core::source::FrameSource as _;
            let mut src = crate::FileSource::open_host(
                &[
                    FileInput::from_segments(vec![l0.clone(), l1.clone()]).unwrap(),
                    FileInput::from_segments(vec![r0.clone(), r1.clone()]).unwrap(),
                ],
                sync,
                true,
            )
            .unwrap();
            src.seek_exact(4).unwrap();
            src
        };

        let extract_luma = |frame: &SourceFrame| -> (u8, u8) {
            match &frame.images {
                FrameSet::Yuv420p(cams) => (cams[0].y[0], cams[1].y[0]),
                FrameSet::Nv12(cams) => (cams[0].y[0], cams[1].y[0]),
                _ => panic!("unexpected frame set variant"),
            }
        };

        use reco_core::source::FrameSource as _;

        // Baseline single-cursor sequential read from frame 4.
        let mut baseline = open_src();
        let mut expected = Vec::new();
        while let Some(f) = baseline.next_frame().unwrap() {
            expected.push(extract_luma(&f));
        }
        assert!(
            expected.len() >= 16,
            "expected chained frames across both segments"
        );

        // Dual-cursor packet ring with analysis stride = 3 leading by 5 frames.
        let mut ringed = open_src();
        ringed.set_analysis_stride(3);
        ringed.enable_packet_ring(16 * 1024 * 1024).unwrap();
        let mut analysis_due = Vec::new();
        let mut rendered = Vec::new();
        let mut a_eof = false;
        let mut pending = 0usize;
        while !a_eof || pending > 0 {
            if !a_eof && pending < 5 {
                match ringed.next_analysis_frame().unwrap() {
                    Some(AnalysisFrame::Frame(f)) => {
                        analysis_due.push((analysis_due.len() * 3, extract_luma(&f)));
                        pending += 1;
                    }
                    Some(AnalysisFrame::Skipped { .. }) => {
                        pending += 1;
                    }
                    None => a_eof = true,
                }
            } else {
                let f = ringed
                    .next_frame()
                    .unwrap()
                    .expect("render cursor must match analysis count");
                rendered.push(extract_luma(&f));
                pending -= 1;
            }
        }
        ringed.disable_packet_ring();

        assert_eq!(
            rendered, expected,
            "packet-ring render output must match baseline"
        );
        for (idx, luma) in analysis_due {
            assert_eq!(
                luma, expected[idx],
                "packet-ring due analysis frame {idx} must match baseline"
            );
        }

        // Verify preroll into segment 2 evicts prerolled packets in lockstep (O(1) RAM)
        // and mixing next_frame/try_next_frame/start_decoding/disable preserves exact order.
        let mut preroll_src = crate::FileSource::open_host(
            &[
                FileInput::from_segments(vec![l0.clone(), l1.clone()]).unwrap(),
                FileInput::from_segments(vec![r0.clone(), r1.clone()]).unwrap(),
            ],
            sync,
            true,
        )
        .unwrap();
        preroll_src.seek_exact(14).unwrap();
        preroll_src.enable_packet_ring(16 * 1024 * 1024).unwrap();
        preroll_src.start_decoding();
        let f0 = preroll_src.next_frame().unwrap().expect("frame 0");
        let f1 = preroll_src.try_next_frame().unwrap().expect("frame 1");
        preroll_src.disable_packet_ring();
        let f2 = preroll_src.next_frame().unwrap().expect("frame 2");
        assert_eq!(
            [extract_luma(&f0), extract_luma(&f1), extract_luma(&f2)],
            [expected[10], expected[11], expected[12]],
            "mixing next_frame, try_next_frame, start_decoding, and disable must preserve exact frame order"
        );
    }

    #[test]
    fn packet_ring_indexed_startup_rejects_intra_refresh_pts_shift_in_mono_and_stereo() {
        use crate::file_source::tests::{decode_index, write_indexed};
        use reco_core::source::FrameSource as _;

        let dir = tempfile::tempdir().unwrap();
        let make_intra_refresh = |name: &str, index_offset: usize| {
            let path = dir.path().join(name);
            write_indexed(
                &path,
                "libx264",
                90,
                15,
                0,
                &[
                    ("preset", "ultrafast"),
                    ("crf", "14"),
                    (
                        "x264-params",
                        "intra-refresh=1:keyint=15:scenecut=0:bframes=0:ref=1",
                    ),
                ],
                &[],
                (1, 30),
                (30, 1),
                |i| i as i64,
                index_offset,
            );
            path
        };

        let left = make_intra_refresh("intra_left.mp4", 0);
        let right = make_intra_refresh("intra_right.mp4", 100);

        // Sanity: `try_seek_indexed_keyframe(15)` succeeds at packet level on intra-refresh
        // (packet DTS matches), proving startup picture PTS verification is what catches the shift.
        let (mut probe_demux, _) = PacketDemuxer::open(&left).unwrap();
        assert!(
            probe_demux.try_seek_indexed_keyframe(15).unwrap().is_some(),
            "intra-refresh fixture must exercise indexed keyframe startup path"
        );

        let verify_case = |inputs: &[FileInput],
                           sync: FrameSync,
                           start: u64,
                           expected_len: usize| {
            let mut baseline = crate::FileSource::open_host(inputs, sync, true).unwrap();
            baseline.seek_exact(start).unwrap();
            let mut expected = Vec::new();
            while let Some(f) = baseline.next_frame().unwrap() {
                let row: Vec<usize> = (0..inputs.len()).map(|c| decode_index(&f, c)).collect();
                expected.push(row);
            }
            assert_eq!(expected.len(), expected_len);

            let mut ringed = crate::FileSource::open_host(inputs, sync, true).unwrap();
            ringed.seek_exact(start).unwrap();
            ringed.set_analysis_stride(5);
            ringed.enable_packet_ring(16 * 1024 * 1024).unwrap();
            let mut analysis_due = Vec::new();
            let mut rendered = Vec::new();
            let mut a_eof = false;
            let mut pending = 0usize;
            while !a_eof || pending > 0 {
                if !a_eof && pending < 6 {
                    match ringed.next_analysis_frame().unwrap() {
                        Some(AnalysisFrame::Frame(f)) => {
                            let row: Vec<usize> =
                                (0..inputs.len()).map(|c| decode_index(&f, c)).collect();
                            analysis_due.push((analysis_due.len() * 5, row));
                            pending += 1;
                        }
                        Some(AnalysisFrame::Skipped { .. }) => pending += 1,
                        None => a_eof = true,
                    }
                } else {
                    let f = ringed
                        .next_frame()
                        .unwrap()
                        .expect("render cursor must match analysis count");
                    let row: Vec<usize> = (0..inputs.len()).map(|c| decode_index(&f, c)).collect();
                    rendered.push(row);
                    pending -= 1;
                }
            }
            ringed.disable_packet_ring();
            assert_eq!(
                rendered, expected,
                "packet-ring render frames must match dense baseline on intra-refresh"
            );
            for (idx, row) in analysis_due {
                assert_eq!(
                    row, expected[idx],
                    "packet-ring due analysis frame {idx} must match dense baseline on intra-refresh"
                );
            }
        };

        // 1. Mono nonzero start at frame 15 (75 remaining frames: 15..90).
        verify_case(&[FileInput::single(left.clone())], FrameSync::ZERO, 15, 75);

        // 2. Stereo at start=0 with sync_offset=+15 so only camera 1 triggers indexed startup.
        verify_case(
            &[FileInput::single(left.clone()), FileInput::single(right)],
            FrameSync::new(15, 0.0).unwrap(),
            0,
            75,
        );

        // 3. Cancelled indexed startup followed by clearing `interrupted` and resuming directly
        //    on FileSource must still run landing verification and deliver frame 15 (never 17).
        let flag = Arc::new(AtomicBool::new(true));
        let mut cancelled =
            crate::FileSource::open_host(&[FileInput::single(left.clone())], FrameSync::ZERO, true)
                .unwrap();
        cancelled.set_interrupted(Arc::clone(&flag));
        cancelled.seek_exact(15).unwrap();
        cancelled.enable_packet_ring(16 * 1024 * 1024).unwrap();
        // Clear cancellation and resume directly without tearing down the ring.
        flag.store(false, Ordering::SeqCst);
        let a0 = match cancelled.next_analysis_frame().unwrap() {
            Some(AnalysisFrame::Frame(f)) => decode_index(&f, 0),
            _ => panic!("expected analysis frame 15 after resume"),
        };
        let r0 = decode_index(
            &cancelled
                .next_frame()
                .unwrap()
                .expect("render frame 15 after resume"),
            0,
        );
        assert_eq!(
            (a0, r0),
            (15, 15),
            "resuming after cancelled indexed startup must verify landing and return frame 15"
        );
        cancelled.disable_packet_ring();
    }

    #[test]
    fn packet_ring_bounds_memory_across_midstream_segment_discard_run() {
        use crate::file_source::tests::{decode_index, write_indexed};
        use reco_core::source::FrameSource as _;

        let dir = tempfile::tempdir().unwrap();
        let seg1 = dir.path().join("seg1.mp4");
        let seg2 = dir.path().join("seg2_trimmed.mp4");

        write_indexed(
            &seg1,
            "libx264",
            2,
            2,
            0,
            &[("preset", "ultrafast"), ("crf", "14")],
            &[],
            (1, 30),
            (30, 1),
            |i| i as i64,
            0,
        );
        // Negative PTS for the first 80 packets writes an MP4 edit list (`elst`) marking
        // them AV_PKT_FLAG_DISCARD so segment 2 starts with an 80-packet discard run.
        write_indexed(
            &seg2,
            "libx264",
            90,
            90,
            0,
            &[("preset", "ultrafast"), ("crf", "10")],
            &[],
            (1, 30),
            (30, 1),
            |i| (i as i64) - 80,
            10,
        );

        // Verify segment 2's leading discard run actually exceeds `2 * cap` so the test
        // exercises mid-stream byte-pressure lockstep rather than trivially fitting.
        let cap = 4 * 1024;
        let (mut probe_demux, _) = PacketDemuxer::open(&seg2).unwrap();
        let mut discard_bytes = 0usize;
        let mut discard_count = 0usize;
        while let Some(pkt) = probe_demux.next_packet().unwrap() {
            if pkt.has_discard() {
                discard_bytes += pkt.memory_bytes();
                discard_count += 1;
            }
        }
        assert!(
            discard_count >= 50 && discard_bytes > cap * 2,
            "fixture must have a discard run exceeding 2x cap (count={discard_count}, bytes={discard_bytes})"
        );

        let inputs = [FileInput::from_segments(vec![seg1, seg2]).unwrap()];
        let mut baseline = crate::FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        let mut expected = Vec::new();
        while let Some(f) = baseline.next_frame().unwrap() {
            expected.push(decode_index(&f, 0));
        }
        assert!(
            expected.len() >= 12,
            "expected seg1 + visible seg2 frames, got {}",
            expected.len()
        );

        // Tight 8 KiB cap (< total size of the 80 discard packets) must stay bounded
        // both when render drains after every analysis frame AND when lookahead leads.
        for lead_cap in [1usize, 4usize] {
            let mut ringed = crate::FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
            ringed.enable_packet_ring(cap).unwrap();
            let mut rendered = Vec::new();
            let mut pending = 0usize;
            let mut eof = false;
            while !eof || pending > 0 {
                if !eof && pending < lead_cap && (pending == 0 || !ringed.packet_ring_budget_full())
                {
                    match ringed.next_analysis_frame().unwrap() {
                        Some(_) => pending += 1,
                        None if pending > 0 && ringed.packet_ring_budget_full() => {}
                        None => eof = true,
                    }
                    continue;
                }
                if pending == 0 {
                    break;
                }
                let f = ringed
                    .next_frame()
                    .unwrap()
                    .expect("render cursor must match analysis count");
                rendered.push(decode_index(&f, 0));
                pending -= 1;
            }
            let peak_bytes = ringed.packet_ring_peak_bytes();
            ringed.disable_packet_ring();
            assert_eq!(
                rendered, expected,
                "mid-stream discard-run output must match dense baseline (lead_cap={lead_cap})"
            );
            assert!(
                peak_bytes <= cap + 2 * 1024,
                "peak retained bytes {peak_bytes} exceeded tight budget {cap} + 1-packet margin (lead_cap={lead_cap}, discard_bytes={discard_bytes})"
            );
        }
    }
}
