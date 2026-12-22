//! Per-generation camera decoding, single-owner `SegmentChain`, two-tier
//! keyframe seeking, and backend-specific frame ownership.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::SyncSender,
};

use crossbeam_channel::Sender;
use ffmpeg_next::ffi;
use reco_core::calibration::FrameSync;
use reco_core::source::{AnalysisFrame, FrameSet, SourceError, SourceFrame};

use crate::FileInput;
use crate::decode_stream::{Cameras, Cancel, Message};
use crate::ffmpeg::ColorMetadata;
use crate::ffmpeg::decoder::catalog::{
    HOST_FILE_MODE_LABEL, HOST_FILE_NV12_MODE_LABEL, HOST_FILE_P010_MODE_LABEL,
};
use crate::ffmpeg::decoder::{
    DecodeBackend, DecodeCounters, DecodeError, HwDecodeTarget, SharedHwDevice, VideoDecoder,
};
#[cfg(feature = "gpu")]
use crate::zero_copy::NativeDelivery;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostFormat {
    Yuv420p,
    Nv12,
    P010,
}

pub(crate) enum Backend {
    Host {
        software_decode: bool,
        format: HostFormat,
        hw_target: HwDecodeTarget,
        shared_device: Option<Mutex<SharedHwDevice>>,
    },
    #[cfg(feature = "gpu")]
    Native(NativeDelivery),
}

impl Backend {
    #[cfg(feature = "gpu")]
    pub(super) fn native(
        gpu: &reco_core::gpu::GpuContext,
        probe: &super::Probe,
    ) -> Result<Self, String> {
        if let Some(reason) = &probe.native_fallback_reason {
            return Err(reason.clone());
        }
        let color = reco_core::render::color::YuvColor {
            full_range: probe.full_range,
            matrix: probe.matrix,
            transfer: probe.color.transfer_kind(),
            primaries: probe.color.primaries_kind(),
            ..Default::default()
        };
        NativeDelivery::select_file(
            gpu,
            probe.backend,
            probe.info.stream_sizes(),
            &probe.pixel_formats,
            color,
            &probe.rotations,
        )
        .map(Self::Native)
    }

    pub(super) fn is_host(&self) -> bool {
        matches!(self, Self::Host { .. })
    }

    pub(super) fn is_host_p010(&self) -> bool {
        matches!(
            self,
            Self::Host {
                format: HostFormat::P010,
                ..
            }
        )
    }

    #[cfg(feature = "gpu")]
    pub(super) fn input_format(&self) -> reco_core::render::renderer::InputFormat {
        match self {
            Self::Host {
                format: HostFormat::P010,
                ..
            } => reco_core::render::renderer::InputFormat::P010,
            Self::Host {
                format: HostFormat::Nv12,
                ..
            } => reco_core::render::renderer::InputFormat::Nv12,
            Self::Host {
                format: HostFormat::Yuv420p,
                ..
            } => reco_core::render::renderer::InputFormat::Yuv420p,
            Self::Native(_) => reco_core::render::renderer::InputFormat::Nv12,
        }
    }

    pub(super) fn mode(&self) -> &'static str {
        match self {
            Self::Host {
                format: HostFormat::P010,
                ..
            } => HOST_FILE_P010_MODE_LABEL,
            Self::Host {
                format: HostFormat::Nv12,
                ..
            } => HOST_FILE_NV12_MODE_LABEL,
            Self::Host {
                format: HostFormat::Yuv420p,
                ..
            } => HOST_FILE_MODE_LABEL,
            #[cfg(feature = "gpu")]
            Self::Native(delivery) => delivery.file_mode(),
        }
    }

    pub(crate) fn force_software(&self) -> bool {
        matches!(
            self,
            Self::Host {
                software_decode: true,
                ..
            }
        )
    }

    pub(crate) fn shared_hw_device(&self) -> Result<Option<SharedHwDevice>, DecodeError> {
        match self {
            Self::Host {
                shared_device: Some(device),
                ..
            } => device.lock().unwrap().try_clone().map(Some),
            Self::Host {
                shared_device: None,
                ..
            } => Ok(None),
            #[cfg(feature = "gpu")]
            Self::Native(delivery) => delivery.shared_hw_device(),
        }
    }

    pub(crate) fn hw_target(&self) -> HwDecodeTarget {
        match self {
            Self::Host { hw_target, .. } => *hw_target,
            #[cfg(feature = "gpu")]
            Self::Native(delivery) => {
                #[cfg(target_os = "linux")]
                {
                    HwDecodeTarget {
                        d3d11_adapter_index: None,
                        skip_cuda: delivery.backend() == DecodeBackend::Vaapi,
                    }
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = delivery;
                    HwDecodeTarget::default()
                }
            }
        }
    }

    #[cfg(all(feature = "gpu", target_os = "windows"))]
    pub(super) fn d3d11_device(&self) -> Option<reco_core::source::RetainedD3d11Device> {
        if let Self::Native(delivery) = self {
            return delivery.d3d11_device();
        }
        None
    }

    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "decode_file_frame")
    )]
    fn next(&self, decoder: &mut VideoDecoder) -> Result<bool, DecodeError> {
        if !decoder.receive_frame()? {
            return Ok(false);
        }
        #[cfg(feature = "gpu")]
        if let Self::Native(delivery) = self {
            delivery.verify_frame(decoder)?;
        }
        Ok(true)
    }
}

type Stage<T> = fn(&Backend, &mut VideoDecoder, usize, &Cancel) -> Result<Option<T>, DecodeError>;

struct Input {
    path: FileInput,
    expected_size: Option<(u32, u32)>,
    expected_rotation: i32,
    expected_full_range: bool,
    expected_color: ColorMetadata,
    expected_is_10bit: Option<bool>,
    seekable: AtomicBool,
    indexed_segments: Vec<Option<u64>>,
    observed_segments: Mutex<Vec<u64>>,
    observed_frames: AtomicU64,
    /// `(first_aligned_frame, codec_name)` transitions recorded as segments
    /// emit frames in the current decode generation.
    observed_codecs: Mutex<Vec<(u64, Option<&'static str>)>>,
}

impl Input {
    fn record_observed_codec(&self, aligned_frame: u64, codec: Option<&'static str>) {
        let mut codecs = self.observed_codecs.lock().unwrap();
        if codecs.last().is_some_and(|(_, prev)| *prev == codec) {
            return;
        }
        codecs.push((aligned_frame, codec));
    }

    fn mark_non_seekable(&self, camera: usize, reason: &str) {
        if self.seekable.swap(false, Ordering::AcqRel) {
            log::warn!(
                "Camera {camera} input is not seekable ({reason}); using sequential decode for seeks"
            );
        }
    }

    fn locate_segment(&self, frame: u64) -> Option<(usize, u64)> {
        if !self.path.is_chained() {
            return Some((0, frame));
        }
        let observed_frames = self.observed_frames.load(Ordering::Acquire);
        let observed = self.observed_segments.lock().unwrap();
        locate_segment_in_chain(
            &observed,
            observed_frames,
            &self.indexed_segments,
            self.path.len(),
            frame,
        )
    }

    fn validate_segment(&self, decoder: &VideoDecoder) -> Result<(), DecodeError> {
        let Some(expected_size) = self.expected_size else {
            return Ok(());
        };
        let expected_is_10bit = self.expected_is_10bit.unwrap_or_else(|| decoder.is_10bit());
        decoder.validate_expected_layout(
            expected_size,
            self.expected_rotation,
            self.expected_full_range,
            self.expected_color,
            expected_is_10bit,
        )
    }
}

/// Single owner of sequential multi-segment traversal for one camera worker.
/// Releases the previous segment's decoder (and hardware surfaces) before
/// opening the replacement segment while reusing the hardware device context.
struct SegmentChain<'a> {
    input: &'a Input,
    current: usize,
    decoder: Option<VideoDecoder>,
    shared_device: Option<SharedHwDevice>,
    hw_target: HwDecodeTarget,
    force_software: bool,
    counters: Arc<DecodeCounters>,
}

impl<'a> SegmentChain<'a> {
    fn open(
        input: &'a Input,
        backend: &Backend,
        start_segment: usize,
        counters: Arc<DecodeCounters>,
    ) -> Result<Self, DecodeError> {
        let mut chain = Self {
            input,
            current: start_segment,
            decoder: None,
            shared_device: backend.shared_hw_device()?,
            hw_target: backend.hw_target(),
            force_software: backend.force_software(),
            counters,
        };
        chain.open_segment(start_segment)?;
        Ok(chain)
    }

    fn open_segment(&mut self, index: usize) -> Result<(), DecodeError> {
        // Release hardware decode surfaces before allocating the replacement segment.
        self.decoder = None;
        self.current = index;
        let path = &self.input.path.segments()[index];
        let mut dec = VideoDecoder::open_with_options(
            path,
            self.shared_device.as_ref(),
            self.force_software,
            self.hw_target,
        )?;
        if self.shared_device.is_none() {
            self.shared_device = dec.shared_hw_device();
        }
        if dec.backend() == DecodeBackend::Software {
            self.force_software = true;
        }
        self.input.validate_segment(&dec)?;
        dec.set_fixed_color(self.input.expected_full_range, self.input.expected_color);
        dec.set_counters(Arc::clone(&self.counters));
        self.decoder = Some(dec);
        Ok(())
    }

    fn decoder(&self) -> &VideoDecoder {
        self.decoder.as_ref().expect("active segment decoder")
    }

    fn decoder_mut(&mut self) -> &mut VideoDecoder {
        self.decoder.as_mut().expect("active segment decoder")
    }

    /// Decode the next frame across segment boundaries, opening subsequent
    /// segments lazily after releasing the drained segment's hardware pool.
    fn next_frame(&mut self, inputs: &DecodeInputs) -> Result<bool, DecodeError> {
        loop {
            if inputs.decode_next(self.decoder_mut())? {
                return Ok(true);
            }
            if self.current + 1 >= self.input.path.len() {
                return Ok(false);
            }
            self.open_segment(self.current + 1)?;
        }
    }
}

fn locate_segment_in_chain(
    observed: &[u64],
    observed_frames: u64,
    indexed: &[Option<u64>],
    num_segments: usize,
    frame: u64,
) -> Option<(usize, u64)> {
    if num_segments == 0 {
        return None;
    }
    let last = num_segments - 1;
    let (mut remaining, mut consumed) = (frame, 0u64);
    for index in 0..num_segments {
        if index == last {
            return Some((last, remaining));
        }
        if let Some(count) = observed
            .get(index)
            .copied()
            .or_else(|| indexed.get(index).copied().flatten())
        {
            if remaining < count {
                return Some((index, remaining));
            }
            remaining -= count;
            consumed = consumed.saturating_add(count);
            continue;
        }
        if index == observed.len() && remaining < observed_frames.saturating_sub(consumed) {
            return Some((index, remaining));
        }
        return None;
    }
    None
}

enum SeekOutcome {
    Ready,
    Eof,
    FallbackSequential,
}

enum SparseJump {
    Landed { kf_raw: u64, kf_local: u64 },
    ReopenedSegment { seg_start_raw: u64 },
}

const MAX_SEEK_ATTEMPTS: usize = 8;

pub(super) struct DecodeInputs {
    pub(super) backend: Backend,
    sync: FrameSync,
    cameras: Vec<Input>,
    upstream_counters: Arc<DecodeCounters>,
    interrupted: Mutex<Option<Arc<AtomicBool>>>,
    consumed_first: AtomicU64,
    consumed_last: AtomicU64,
    #[cfg(test)]
    decoded_frames: AtomicU64,
    #[cfg(test)]
    sequential_fallbacks: AtomicU64,
}

impl DecodeInputs {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        inputs: &[FileInput],
        sync: FrameSync,
        backend: Backend,
        probe_seekable: &[bool],
        exact_counts: &[Vec<Option<u64>>],
        stream_sizes: &[(u32, u32)],
        rotations: &[i32],
        full_range: bool,
        color: ColorMetadata,
        is_10bit: &[bool],
    ) -> Self {
        Self {
            backend,
            sync,
            cameras: inputs
                .iter()
                .enumerate()
                .map(|(camera, path)| {
                    let seekable = probe_seekable.get(camera).copied().unwrap_or(true);
                    if !seekable {
                        log::warn!(
                            "Camera {camera} input is not seekable; using sequential decode for seeks"
                        );
                    }
                    Input {
                        path: path.clone(),
                        expected_size: stream_sizes.get(camera).copied(),
                        expected_rotation: rotations.get(camera).copied().unwrap_or(0),
                        expected_full_range: full_range,
                        expected_color: color,
                        expected_is_10bit: is_10bit.get(camera).copied(),
                        seekable: AtomicBool::new(seekable),
                        indexed_segments: exact_counts.get(camera).cloned().unwrap_or_default(),
                        observed_segments: Mutex::new(Vec::new()),
                        observed_frames: AtomicU64::new(0),
                        observed_codecs: Mutex::new(Vec::new()),
                    }
                })
                .collect(),
            upstream_counters: Arc::new(DecodeCounters::default()),
            interrupted: Mutex::new(None),
            consumed_first: AtomicU64::new(u64::MAX),
            consumed_last: AtomicU64::new(0),
            #[cfg(test)]
            decoded_frames: AtomicU64::new(0),
            #[cfg(test)]
            sequential_fallbacks: AtomicU64::new(0),
        }
    }

    pub(super) fn upstream_stats(&self) -> reco_core::telemetry::UpstreamDecodeStats {
        self.upstream_counters.snapshot()
    }

    pub(super) fn set_interrupted(&self, flag: Arc<AtomicBool>) {
        *self.interrupted.lock().unwrap() = Some(flag);
    }

    pub(super) fn interrupted_flag(&self) -> Option<Arc<AtomicBool>> {
        self.interrupted.lock().unwrap().clone()
    }

    pub(super) fn is_interrupted(&self) -> bool {
        self.interrupted
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    pub(super) fn open_packet_ring(
        &self,
        start_aligned: u64,
        max_bytes: usize,
        analysis_stride: usize,
    ) -> Result<crate::packet_ring::DualCursorRing, SourceError> {
        let inputs: Vec<FileInput> = self.cameras.iter().map(|c| c.path.clone()).collect();
        let expectations: Vec<crate::packet_ring::CameraExpectation> = self
            .cameras
            .iter()
            .map(|c| crate::packet_ring::CameraExpectation {
                size: c.expected_size.unwrap_or((0, 0)),
                rotation: c.expected_rotation,
                full_range: c.expected_full_range,
                color: c.expected_color,
                is_10bit: c.expected_is_10bit.unwrap_or(false),
            })
            .collect();
        let interrupted = self.interrupted_flag();
        crate::packet_ring::DualCursorRing::open(
            &inputs,
            &expectations,
            self.sync,
            start_aligned,
            max_bytes,
            analysis_stride,
            &self.backend,
            &self.upstream_counters,
            interrupted.as_deref(),
        )
    }

    #[inline]
    fn is_stopped(&self, stop: &Cancel) -> bool {
        stop.is_cancelled()
            || self
                .interrupted
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    pub(super) fn reset_consumed_window(&self) {
        self.consumed_first.store(u64::MAX, Ordering::Release);
        self.consumed_last.store(0, Ordering::Release);
    }

    pub(super) fn record_consumed_frame(&self, aligned_frame: u64) {
        self.consumed_first
            .fetch_min(aligned_frame, Ordering::AcqRel);
        self.consumed_last
            .fetch_max(aligned_frame, Ordering::AcqRel);
    }

    pub(super) fn record_observed_codecs(
        &self,
        aligned_frame: u64,
        codecs: &[Option<&'static str>],
    ) {
        for (input, &codec) in self.cameras.iter().zip(codecs) {
            input.record_observed_codec(aligned_frame, codec);
        }
    }

    pub(super) fn clear_observed_codecs(&self) {
        for cam in &self.cameras {
            cam.observed_codecs.lock().unwrap().clear();
        }
    }

    /// Resolve per-camera codecs actually consumed during the current window,
    /// falling back to `fallback` when no frames were delivered yet.
    pub(super) fn resolved_codecs(&self, fallback: &[Option<&'static str>]) -> Vec<Option<String>> {
        let first = self.consumed_first.load(Ordering::Acquire);
        let last = self.consumed_last.load(Ordering::Acquire);
        if first == u64::MAX || first > last {
            return fallback.iter().map(|c| c.map(str::to_string)).collect();
        }
        self.cameras
            .iter()
            .enumerate()
            .map(|(cam, input)| {
                let transitions = input.observed_codecs.lock().unwrap();
                if transitions.is_empty() {
                    fallback.get(cam).copied().flatten().map(str::to_string)
                } else {
                    resolve_window_codecs(&transitions, first, last)
                }
            })
            .collect()
    }

    fn can_locate_target(&self, camera: usize, target: u64) -> bool {
        self.sync
            .camera_frame(self.cameras.len(), camera, target)
            .and_then(|frame| self.cameras[camera].locate_segment(frame))
            .is_some()
    }

    pub(super) fn all_seekable(&self) -> bool {
        !self.cameras.is_empty()
            && self
                .cameras
                .iter()
                .all(|c| c.seekable.load(Ordering::Acquire))
    }

    #[cfg(test)]
    pub(super) fn is_seekable(&self, camera: usize) -> bool {
        self.cameras[camera].seekable.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(super) fn set_seekable(&self, camera: usize, seekable: bool) {
        self.cameras[camera]
            .seekable
            .store(seekable, Ordering::Release);
    }

    #[cfg(test)]
    pub(super) fn take_seek_stats(&self) -> (u64, u64) {
        (
            self.decoded_frames.swap(0, Ordering::AcqRel),
            self.sequential_fallbacks.swap(0, Ordering::AcqRel),
        )
    }

    #[cfg(test)]
    pub(super) fn observed_state(&self, camera: usize) -> (u64, Vec<u64>) {
        (
            self.cameras[camera].observed_frames.load(Ordering::Acquire),
            self.cameras[camera]
                .observed_segments
                .lock()
                .unwrap()
                .clone(),
        )
    }

    fn decode_next(&self, decoder: &mut VideoDecoder) -> Result<bool, DecodeError> {
        let received = self.backend.next(decoder)?;
        #[cfg(test)]
        if received {
            self.decoded_frames.fetch_add(1, Ordering::AcqRel);
        }
        Ok(received)
    }

    pub(super) fn run(
        self: Arc<Self>,
        target: u64,
        exact_only: bool,
        delivery_stride: usize,
        tx: &SyncSender<Message<AnalysisFrame>>,
        stop: &Cancel,
    ) -> Result<(), SourceError> {
        for cam in &self.cameras {
            cam.observed_codecs.lock().unwrap().clear();
        }
        match &self.backend {
            Backend::Host {
                format: HostFormat::P010,
                ..
            } => self.collect(
                target,
                exact_only,
                delivery_stride,
                tx,
                stop,
                |_, decoder, _, _| Ok(Some(decoder.extract_p010()?)),
                FrameSet::P010,
            ),
            Backend::Host {
                format: HostFormat::Nv12,
                ..
            } => self.collect(
                target,
                exact_only,
                delivery_stride,
                tx,
                stop,
                |_, decoder, _, _| Ok(Some(decoder.extract_nv12()?)),
                FrameSet::Nv12,
            ),
            Backend::Host {
                format: HostFormat::Yuv420p,
                ..
            } => self.collect(
                target,
                exact_only,
                delivery_stride,
                tx,
                stop,
                |_, decoder, _, _| Ok(Some(decoder.extract_yuv420p()?)),
                FrameSet::Yuv420p,
            ),
            #[cfg(feature = "gpu")]
            Backend::Native(_) => self.collect(
                target,
                exact_only,
                delivery_stride,
                tx,
                stop,
                |backend, decoder, camera, stop| {
                    let Backend::Native(delivery) = backend else {
                        unreachable!()
                    };
                    delivery.stage_camera(decoder, camera, stop, None, false)
                },
                NativeDelivery::assemble,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect<T: Send + 'static>(
        self: &Arc<Self>,
        target: u64,
        exact_only: bool,
        delivery_stride: usize,
        tx: &SyncSender<Message<AnalysisFrame>>,
        stop: &Cancel,
        stage: Stage<T>,
        assemble: fn(Vec<T>) -> FrameSet,
    ) -> Result<(), SourceError> {
        let cam_count = self.cameras.len();
        let needs_seek = (0..cam_count).any(|cam| {
            self.sync
                .camera_frame(cam_count, cam, target)
                .is_some_and(|frame| frame > 0)
        });
        let fast = needs_seek
            && self.cameras.iter().enumerate().all(|(cam, input)| {
                input.seekable.load(Ordering::Acquire) && self.can_locate_target(cam, target)
            });
        let stride = delivery_stride.max(1);
        let mut cameras = Cameras::new(stop);
        for index in 0..self.cameras.len() {
            if self.is_stopped(stop) {
                return Ok(());
            }
            let inputs = self.clone();
            cameras.spawn(index, move |tx, stop| {
                inputs.decode(index, target, fast, exact_only, stride, tx, stop, stage)
            })?;
        }
        cameras.collect(if fast { 0 } else { target }, tx, |frames| match frames {
            Some(frames) => AnalysisFrame::Frame(SourceFrame::untimed(assemble(frames))),
            None => AnalysisFrame::Skipped {
                pts_us: None,
                capture: None,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode<T>(
        &self,
        index: usize,
        target: u64,
        fast: bool,
        exact_only: bool,
        delivery_stride: usize,
        tx: &Sender<Message<Option<T>>>,
        stop: &Cancel,
        stage: Stage<T>,
    ) -> Result<(), DecodeError> {
        let cam_count = self.cameras.len();
        let input = &self.cameras[index];
        let target_raw = self.sync.camera_frame(cam_count, index, target);
        let (start_segment, local_frame) = if fast {
            let frame = target_raw.expect("fast seek validated target_raw");
            input.locate_segment(frame).unwrap_or((0, frame))
        } else {
            (0, 0)
        };
        let mut chain = SegmentChain::open(
            input,
            &self.backend,
            start_segment,
            Arc::clone(&self.upstream_counters),
        )?;
        log::info!(
            "Camera {index} decoder: {} ({}x{})",
            chain.decoder().backend(),
            chain.decoder().width(),
            chain.decoder().height()
        );
        if !chain.decoder().is_seekable() {
            input.mark_non_seekable(index, "I/O context reports non-seekable");
        }
        let mut current_segment = start_segment;
        let mut seg_start_raw = 0u64;
        let mut recorded_segment: Option<usize> = None;
        let mut segment_frame = 0u64;
        let mut next_raw = 0u64;
        let mut decoded_pos: Option<u64> = None;
        let mut aligned_frame = 0u64;
        let mut sequential = !fast;

        if fast {
            let can_seek = input.seekable.load(Ordering::Acquire) && chain.decoder().is_seekable();
            let mut decoder_advanced = false;
            let outcome = if can_seek {
                let is_last = start_segment + 1 >= input.path.len();
                let cached = input.indexed_segments.get(start_segment).copied();
                match self.fast_seek(
                    chain.decoder_mut(),
                    local_frame,
                    is_last,
                    cached,
                    exact_only || target == 0,
                    stop,
                    &mut decoder_advanced,
                ) {
                    Ok(outcome) => outcome,
                    Err(err) if err.is_non_seekable() => {
                        input.mark_non_seekable(index, &err.to_string());
                        SeekOutcome::FallbackSequential
                    }
                    Err(err) => return Err(err),
                }
            } else {
                SeekOutcome::FallbackSequential
            };
            match outcome {
                SeekOutcome::Ready => {
                    let frame = target_raw.expect("fast seek validated target_raw");
                    seg_start_raw = frame.saturating_sub(local_frame);
                    segment_frame = local_frame.saturating_add(1);
                    decoded_pos = Some(frame);
                    next_raw = frame.saturating_add(1);
                    aligned_frame = target;
                    if start_segment == 0 && frame == 0 {
                        // Raw frame 0 was decoded sequentially from segment 0 without seeking,
                        // so keep tracking observed segment counts for later chained seeks.
                        if input.observed_frames.load(Ordering::Relaxed) == 0 {
                            input.observed_frames.store(1, Ordering::Release);
                        }
                        sequential = true;
                    }
                }
                SeekOutcome::Eof => return Ok(()),
                SeekOutcome::FallbackSequential => {
                    if self.is_stopped(stop) {
                        return Ok(());
                    }
                    #[cfg(test)]
                    self.sequential_fallbacks.fetch_add(1, Ordering::AcqRel);
                    if start_segment != 0 || decoder_advanced {
                        chain.open_segment(0)?;
                    }
                    current_segment = 0;
                    seg_start_raw = 0;
                    segment_frame = 0;
                    next_raw = 0;
                    decoded_pos = None;
                    sequential = true;
                    aligned_frame = target;
                }
            }
        }

        let mut sparse_allowed = delivery_stride > 1
            && input.seekable.load(Ordering::Acquire)
            && chain.decoder().is_seekable();

        while !self.is_stopped(stop) {
            let Some(want_raw) = self.sync.camera_frame(cam_count, index, aligned_frame) else {
                break;
            };
            let is_skipped = aligned_frame >= target
                && delivery_stride > 1
                && !(aligned_frame - target).is_multiple_of(delivery_stride as u64);

            if is_skipped
                && sparse_allowed
                && decoded_pos.is_none_or(|cur| cur < want_raw)
                && let Some(jumped) = self.try_sparse_keyframe_jump(
                    input,
                    index,
                    &mut chain,
                    seg_start_raw,
                    aligned_frame,
                    target,
                    delivery_stride as u64,
                    next_raw,
                    want_raw,
                    &mut sparse_allowed,
                )?
            {
                match jumped {
                    SparseJump::Landed { kf_raw, kf_local } => {
                        decoded_pos = Some(kf_raw);
                        next_raw = kf_raw.saturating_add(1);
                        current_segment = chain.current;
                        segment_frame = kf_local.saturating_add(1);
                        sequential = false;
                    }
                    SparseJump::ReopenedSegment { seg_start_raw } => {
                        decoded_pos = None;
                        next_raw = seg_start_raw;
                        current_segment = chain.current;
                        segment_frame = 0;
                        sequential = false;
                    }
                }
            }

            while decoded_pos.is_none_or(|cur| cur < want_raw) {
                if self.is_stopped(stop) {
                    return Ok(());
                }
                if !chain.next_frame(self)? {
                    return Ok(());
                }
                let seg = chain.current;
                if seg != current_segment {
                    if sequential
                        && seg > current_segment
                        && input.observed_frames.load(Ordering::Relaxed) == next_raw
                    {
                        let mut segments = input.observed_segments.lock().unwrap();
                        if segments.len() == current_segment {
                            segments.push(segment_frame);
                            segments.resize(seg, 0);
                        }
                    }
                    current_segment = seg;
                    seg_start_raw = next_raw;
                    segment_frame = 0;
                }
                if sequential && input.observed_frames.load(Ordering::Relaxed) == next_raw {
                    input.observed_frames.store(next_raw + 1, Ordering::Release);
                }
                decoded_pos = Some(next_raw);
                next_raw = next_raw.saturating_add(1);
                segment_frame = segment_frame.saturating_add(1);
            }
            let frame = if aligned_frame < target {
                None
            } else if is_skipped {
                if recorded_segment != Some(chain.current) {
                    input.record_observed_codec(aligned_frame, chain.decoder().codec_name());
                    recorded_segment = Some(chain.current);
                }
                None
            } else {
                let Some(frame) = stage(&self.backend, chain.decoder_mut(), index, stop)? else {
                    break;
                };
                if recorded_segment != Some(chain.current) {
                    input.record_observed_codec(aligned_frame, chain.decoder().codec_name());
                    recorded_segment = Some(chain.current);
                }
                Some(frame)
            };
            if tx.send(Ok(Some(frame))).is_err() {
                break;
            }
            let Some(next) = aligned_frame.checked_add(1) else {
                break;
            };
            aligned_frame = next;
        }
        Ok(())
    }

    /// Best-effort closed-GOP keyframe jump during Pass 1 (`delivery_stride > 1`)
    /// to skip decoding unused inter-frame tails between due analysis frames.
    ///
    /// Strict guards guarantee exact frame-ordinal parity with dense Pass 1 across
    /// both zero and non-zero `sync_drift_ppm` (`FrameSync::camera_frame` is monotonic):
    /// - requires exact indexed frame counts through the current segment,
    /// - stays strictly inside the current segment (never skipping EOF or segment joins),
    /// - requires zero B-frame reorder delay (`!has_b_frames()`),
    /// - requires skipping at least `MIN_SPARSE_SKIP_FRAMES` inter-frames, and
    /// - verifies the exact post-seek keyframe DTS, decoded picture PTS, and zero
    ///   discard flags, reopening the current segment for dense decode on any mismatch.
    #[allow(clippy::too_many_arguments)]
    fn try_sparse_keyframe_jump(
        &self,
        input: &Input,
        index: usize,
        chain: &mut SegmentChain<'_>,
        seg_start_raw: u64,
        aligned_frame: u64,
        target: u64,
        stride: u64,
        next_raw: u64,
        want_raw: u64,
        sparse_allowed: &mut bool,
    ) -> Result<Option<SparseJump>, DecodeError> {
        if !input.seekable.load(Ordering::Acquire) || !chain.decoder().is_seekable() {
            *sparse_allowed = false;
            return Ok(None);
        }
        if chain.decoder().has_b_frames() {
            return Ok(None);
        }
        let seg_idx = chain.current;
        let Some(plan) = plan_sparse_keyframe_jump(
            &self.sync,
            self.cameras.len(),
            index,
            input.indexed_segments.get(seg_idx).copied().flatten(),
            seg_start_raw,
            aligned_frame,
            target,
            stride,
            next_raw,
            want_raw,
            |local_due| chain.decoder().index_keyframe_at_or_before(local_due),
        ) else {
            return Ok(None);
        };

        match chain.decoder_mut().seek_pts(plan.kf_dts) {
            Ok(()) => {}
            Err(err) => {
                if err.is_non_seekable() {
                    input.mark_non_seekable(index, &err.to_string());
                }
                *sparse_allowed = false;
                // `av_seek_frame` can flush or move demuxer state even when returning
                // an error (including ESPIPE); reopen the segment for exact dense recovery.
                chain.open_segment(seg_idx)?;
                return Ok(Some(SparseJump::ReopenedSegment {
                    seg_start_raw: plan.seg_start_raw,
                }));
            }
        }
        let landed_ok = match self.decode_next(chain.decoder_mut()) {
            Ok(true) => {
                let post = chain.decoder().post_seek_packets();
                !post.saw_discard
                    && post.first_dts == Some(plan.kf_dts)
                    && chain.decoder().verify_closed_gop_landing(post.first_pts)
                    && chain
                        .decoder()
                        .index_find_keyframe_dts(plan.kf_dts, plan.kf_local)
                        == Some(plan.kf_local)
            }
            Ok(false) | Err(_) => false,
        };
        if landed_ok {
            Ok(Some(SparseJump::Landed {
                kf_raw: plan.kf_raw,
                kf_local: plan.kf_local,
            }))
        } else {
            *sparse_allowed = false;
            chain.open_segment(seg_idx)?;
            Ok(Some(SparseJump::ReopenedSegment {
                seg_start_raw: plan.seg_start_raw,
            }))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fast_seek(
        &self,
        decoder: &mut VideoDecoder,
        local_frame: u64,
        is_last_segment: bool,
        cached_index: Option<Option<u64>>,
        exact_only: bool,
        stop: &Cancel,
        decoder_advanced: &mut bool,
    ) -> Result<SeekOutcome, DecodeError> {
        if local_frame == 0 {
            *decoder_advanced = true;
            return Ok(if self.decode_next(decoder)? {
                SeekOutcome::Ready
            } else if is_last_segment {
                SeekOutcome::Eof
            } else {
                SeekOutcome::FallbackSequential
            });
        }
        if let Some(outcome) = self.seek_indexed_frame(
            decoder,
            local_frame,
            is_last_segment,
            cached_index,
            stop,
            decoder_advanced,
        )? {
            return Ok(outcome);
        }
        // At frame-0 startup with a non-zero `sync_offset`, do not fall back to
        // approximate timestamp seeking on non-indexed containers (e.g. VFR MKV
        // with timestamp gaps): landing even one frame off would silently shift
        // stereo synchronization for the entire export.
        if exact_only {
            return Ok(SeekOutcome::FallbackSequential);
        }
        self.seek_timestamp_frame(
            decoder,
            local_frame,
            is_last_segment,
            stop,
            decoder_advanced,
        )
    }

    /// Tier-1 exact ordinal seek via complete non-discarding `AVIndexEntry` table.
    fn seek_indexed_frame(
        &self,
        decoder: &mut VideoDecoder,
        local_frame: u64,
        is_last_segment: bool,
        cached_index: Option<Option<u64>>,
        stop: &Cancel,
        decoder_advanced: &mut bool,
    ) -> Result<Option<SeekOutcome>, DecodeError> {
        let count = match cached_index {
            Some(Some(c)) => c,
            Some(None) => return Ok(None),
            None => match decoder.full_frame_index_count() {
                Some(c) => c,
                None => return Ok(None),
            },
        };
        if local_frame >= count {
            return Ok(Some(if is_last_segment {
                SeekOutcome::Eof
            } else {
                SeekOutcome::FallbackSequential
            }));
        }
        let mut search_end = local_frame;
        let mut need_seek = false;
        'attempt: for _ in 0..MAX_SEEK_ATTEMPTS {
            if self.is_stopped(stop) {
                return Ok(Some(SeekOutcome::FallbackSequential));
            }
            let Some((kf_idx, kf_dts)) = decoder.index_keyframe_at_or_before(search_end) else {
                return Ok(Some(SeekOutcome::FallbackSequential));
            };
            if kf_idx > 0 || need_seek {
                *decoder_advanced = true;
                if let Err(err) = decoder.seek_pts(kf_dts) {
                    return if err.is_non_seekable() {
                        Err(err)
                    } else {
                        Ok(Some(SeekOutcome::FallbackSequential))
                    };
                }
            }
            need_seek = true;

            // Skip any open-GOP RADL leading frames preceding the keyframe PTS.
            loop {
                if self.is_stopped(stop) {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                *decoder_advanced = true;
                match self.decode_next(decoder) {
                    Ok(true) => {}
                    Ok(false) => return Ok(Some(SeekOutcome::FallbackSequential)),
                    Err(err) if err.is_non_seekable() => return Err(err),
                    // Hardware decoders such as VideoToolbox reject starting on a
                    // non-IDR recovery point (e.g. `intra-refresh=1`) after a seek;
                    // fall back to sequential decode from frame 0.
                    Err(_) if kf_idx > 0 => return Ok(Some(SeekOutcome::FallbackSequential)),
                    Err(err) => return Err(err),
                }
                let post = decoder.post_seek_packets();
                if post.saw_discard {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                match (post.first_pts, decoder.decoded_pts()) {
                    (Some(kf), Some(pts)) if pts < kf => continue,
                    (Some(kf), Some(pts)) if pts == kf => break,
                    // Without a packet PTS, a recovery point can silently skip pictures.
                    (None, _) if kf_idx == 0 => break,
                    _ => return Ok(Some(SeekOutcome::FallbackSequential)),
                }
            }

            if decoder.has_b_frames() && !decoder.feed_leading_packets()? {
                return Ok(Some(SeekOutcome::FallbackSequential));
            }
            let post = decoder.post_seek_packets();
            if post.saw_discard || (post.saw_missing_pts && decoder.has_b_frames()) {
                return Ok(Some(SeekOutcome::FallbackSequential));
            }
            let actual_kf_idx = match post.first_dts {
                Some(dts) => match decoder.index_find_keyframe_dts(dts, kf_idx) {
                    Some(idx) => idx,
                    None => return Ok(Some(SeekOutcome::FallbackSequential)),
                },
                None if kf_idx == 0 => 0,
                None => return Ok(Some(SeekOutcome::FallbackSequential)),
            };
            let kf_ordinal = actual_kf_idx.saturating_add(post.leading_packets);
            if local_frame < kf_ordinal {
                if actual_kf_idx == 0 {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                search_end = actual_kf_idx - 1;
                continue;
            }
            for _ in 0..(local_frame - kf_ordinal) {
                if self.is_stopped(stop) {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                if !self.decode_next(decoder)? {
                    if actual_kf_idx > 0 {
                        search_end = actual_kf_idx - 1;
                        continue 'attempt;
                    }
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
            }
            return Ok(Some(SeekOutcome::Ready));
        }
        Ok(Some(SeekOutcome::FallbackSequential))
    }

    /// Tier-2 timestamp-based keyframe seek with overshoot recovery and half-frame VFR tolerance.
    fn seek_timestamp_frame(
        &self,
        decoder: &mut VideoDecoder,
        local_frame: u64,
        is_last_segment: bool,
        stop: &Cancel,
        decoder_advanced: &mut bool,
    ) -> Result<SeekOutcome, DecodeError> {
        let Some(timing) = decoder.stream_timing() else {
            return Ok(SeekOutcome::FallbackSequential);
        };
        let Some(target_pts) = decoder.frame_pts_for_timing(local_frame, timing) else {
            return Ok(SeekOutcome::FallbackSequential);
        };
        let stop_threshold =
            target_pts.saturating_sub((timing.frame_ticks / 2).saturating_sub(1).max(0));
        let mut seek_pts = target_pts;
        let mut prev_landed: Option<i64> = None;

        for _ in 0..MAX_SEEK_ATTEMPTS {
            if self.is_stopped(stop) || seek_pts == ffi::AV_NOPTS_VALUE {
                return Ok(SeekOutcome::FallbackSequential);
            }
            *decoder_advanced = true;
            if let Err(err) = decoder.seek_pts(seek_pts) {
                return if err.is_non_seekable() {
                    Err(err)
                } else {
                    Ok(SeekOutcome::FallbackSequential)
                };
            }
            match self.decode_next(decoder) {
                Ok(true) => {}
                Ok(false) => return Ok(SeekOutcome::FallbackSequential),
                Err(err) if err.is_non_seekable() => return Err(err),
                Err(_) => return Ok(SeekOutcome::FallbackSequential),
            }
            let Some(first_pts) = decoder.decoded_pts() else {
                return Ok(SeekOutcome::FallbackSequential);
            };
            let post = decoder.post_seek_packets();
            if first_pts > target_pts || post.first_pts.is_some_and(|kp| kp > target_pts) {
                if prev_landed == Some(first_pts) {
                    return Ok(SeekOutcome::FallbackSequential);
                }
                prev_landed = Some(first_pts);
                let next_pts = post
                    .first_dts
                    .map(|dts| dts.saturating_sub(1))
                    .filter(|&s| s < seek_pts && s != ffi::AV_NOPTS_VALUE)
                    .unwrap_or_else(|| {
                        let delta = first_pts
                            .saturating_sub(target_pts)
                            .max(timing.frame_ticks.max(1).saturating_mul(4));
                        seek_pts.saturating_sub(delta)
                    });
                if next_pts == ffi::AV_NOPTS_VALUE || next_pts >= seek_pts {
                    return Ok(SeekOutcome::FallbackSequential);
                }
                seek_pts = next_pts;
                continue;
            }
            let mut cur_pts = first_pts;
            while cur_pts < stop_threshold {
                if self.is_stopped(stop) {
                    return Ok(SeekOutcome::FallbackSequential);
                }
                if !self.decode_next(decoder)? {
                    return Ok(if is_last_segment {
                        SeekOutcome::Eof
                    } else {
                        SeekOutcome::FallbackSequential
                    });
                }
                let Some(pts) = decoder.decoded_pts() else {
                    return Ok(SeekOutcome::FallbackSequential);
                };
                cur_pts = pts;
            }
            return Ok(SeekOutcome::Ready);
        }
        Ok(SeekOutcome::FallbackSequential)
    }
}

fn resolve_window_codecs(
    transitions: &[(u64, Option<&'static str>)],
    first: u64,
    last: u64,
) -> Option<String> {
    if transitions.is_empty() || first > last {
        return None;
    }
    let mut active: Vec<&'static str> = Vec::new();
    let mut push_unique = |codec: Option<&'static str>| {
        if let Some(name) = codec
            && !active.contains(&name)
        {
            active.push(name);
        }
    };
    if let Some((_, start_codec)) = transitions.iter().rev().find(|(frame, _)| *frame <= first) {
        push_unique(*start_codec);
    }
    for &(frame, codec) in transitions {
        if frame > first && frame <= last {
            push_unique(codec);
        }
    }
    (!active.is_empty()).then(|| active.join("+"))
}

/// Pure sparse keyframe jump plan inside a single indexed segment.
struct SparseJumpPlan {
    seg_start_raw: u64,
    kf_raw: u64,
    kf_local: u64,
    kf_dts: i64,
}

/// Decide whether skipping to a keyframe before the next due analysis tick is
/// eligible and profitable inside `seg_idx`, returning the exact jump target.
///
/// Works identically for zero and non-zero `sync.drift_ppm()` because
/// [`FrameSync::camera_frame`] is monotonic (`want_raw <= kf_raw <= next_due_raw`).
#[allow(clippy::too_many_arguments)]
fn plan_sparse_keyframe_jump(
    sync: &FrameSync,
    cam_count: usize,
    camera_index: usize,
    seg_total: Option<u64>,
    seg_start_raw: u64,
    aligned_frame: u64,
    target: u64,
    stride: u64,
    next_raw: u64,
    want_raw: u64,
    keyframe_at_or_before: impl FnOnce(u64) -> Option<(u64, i64)>,
) -> Option<SparseJumpPlan> {
    const MIN_SPARSE_SKIP_FRAMES: u64 = 4;

    let seg_total = seg_total?;
    let offset = aligned_frame.saturating_sub(target);
    let next_due_aligned = (offset / stride)
        .checked_add(1)
        .and_then(|k| k.checked_mul(stride))
        .and_then(|delta| target.checked_add(delta))?;
    let next_due_raw = sync.camera_frame(cam_count, camera_index, next_due_aligned)?;
    let local_next_due = next_due_raw.checked_sub(seg_start_raw)?;
    if local_next_due >= seg_total {
        return None;
    }
    let (kf_local, kf_dts) = keyframe_at_or_before(local_next_due)?;
    let kf_raw = seg_start_raw.checked_add(kf_local)?;
    if kf_raw < want_raw || kf_raw < next_raw.saturating_add(MIN_SPARSE_SKIP_FRAMES) {
        return None;
    }
    Some(SparseJumpPlan {
        seg_start_raw,
        kf_raw,
        kf_local,
        kf_dts,
    })
}

#[cfg(test)]
mod locate_tests {
    use super::{locate_segment_in_chain, resolve_window_codecs};

    #[test]
    fn resolve_window_codecs_tracks_active_segments_and_ignores_unread_prefetch() {
        let transitions = [(0, Some("h264")), (5, Some("hevc"))];
        assert_eq!(
            resolve_window_codecs(&transitions, 0, 2).as_deref(),
            Some("h264")
        );
        assert_eq!(
            resolve_window_codecs(&transitions, 5, 7).as_deref(),
            Some("hevc")
        );
        assert_eq!(
            resolve_window_codecs(&transitions, 3, 7).as_deref(),
            Some("h264+hevc")
        );
        assert_eq!(
            resolve_window_codecs(&[(0, Some("h264")), (5, None)], 5, 7),
            None
        );
    }

    #[test]
    fn locates_frames_across_indexed_observed_and_empty_chapters() {
        assert_eq!(locate_segment_in_chain(&[], 0, &[], 1, 17), Some((0, 17)));
        let idx = [Some(30), Some(24), Some(10)];
        assert_eq!(locate_segment_in_chain(&[], 0, &idx, 3, 29), Some((0, 29)));
        assert_eq!(locate_segment_in_chain(&[], 0, &idx, 3, 30), Some((1, 0)));
        assert_eq!(locate_segment_in_chain(&[], 0, &idx, 3, 54), Some((2, 0)));
        let mixed = [None, Some(24), Some(10)];
        assert_eq!(locate_segment_in_chain(&[], 10, &mixed, 3, 9), Some((0, 9)));
        assert_eq!(locate_segment_in_chain(&[], 10, &mixed, 3, 10), None);
        assert_eq!(
            locate_segment_in_chain(&[30], 30, &mixed, 3, 55),
            Some((2, 1))
        );
        assert_eq!(
            locate_segment_in_chain(&[30, 0], 40, &[], 3, 35),
            Some((2, 5))
        );
    }
}
