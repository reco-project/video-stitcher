//! Per-generation camera decoding and backend-specific frame ownership.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::SyncSender,
};

use crossbeam_channel::Sender;
use ffmpeg_next::ffi;
use reco_core::calibration::FrameSync;
use reco_core::source::{FrameSet, SourceError, SourceFrame, Yuv420pData};

use crate::FileInput;
use crate::decode_stream::{Cameras, Cancel, Message};
use crate::ffmpeg::decoder::catalog::HOST_FILE_MODE_LABEL;
use crate::ffmpeg::decoder::{DecodeError, VideoDecoder};
#[cfg(feature = "gpu")]
use crate::zero_copy::NativeDelivery;

pub(super) enum Backend {
    Host {
        software_decode: bool,
    },
    #[cfg(feature = "gpu")]
    Native(NativeDelivery),
}

impl Backend {
    #[cfg(feature = "gpu")]
    pub(super) fn native(gpu: &reco_core::gpu::GpuContext, probe: &super::Probe) -> Option<Self> {
        if !probe.native_eligible {
            return None;
        }
        let color = reco_core::render::color::YuvColor {
            full_range: probe.full_range,
            matrix: probe.matrix,
            ..Default::default()
        };
        NativeDelivery::select_file(
            gpu,
            probe.backend,
            probe.info.stream_sizes(),
            probe.pixel_format,
            color,
            &probe.rotations,
        )
        .map(Self::Native)
    }

    pub(super) fn is_host(&self) -> bool {
        matches!(self, Self::Host { .. })
    }

    pub(super) fn mode(&self) -> &'static str {
        match self {
            Self::Host { .. } => HOST_FILE_MODE_LABEL,
            #[cfg(feature = "gpu")]
            Self::Native(delivery) => delivery.file_mode(),
        }
    }

    fn open_decoder_at(
        &self,
        input: &FileInput,
        start_segment: usize,
    ) -> Result<VideoDecoder, DecodeError> {
        #[cfg(feature = "gpu")]
        if let Self::Native(delivery) = self
            && let Some(shared) = delivery.shared_hw_device()
        {
            return if input.is_chained() {
                VideoDecoder::open_chained_at(input.segments(), start_segment, Some(&shared), false)
            } else {
                VideoDecoder::open_input_with_shared_device(input, &shared)
            };
        }
        let software = matches!(
            self,
            Self::Host {
                software_decode: true
            }
        );
        if input.is_chained() {
            VideoDecoder::open_chained_at(input.segments(), start_segment, None, software)
        } else if software {
            VideoDecoder::open_software(input.first())
        } else {
            VideoDecoder::open(input.first())
        }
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
    #[cfg(feature = "gpu")]
    expected_pixel_format: Option<reco_core::render::renderer::GpuPixelFormat>,
    seekable: AtomicBool,
    /// Exact per-segment frame counts verified from complete non-discarding
    /// `AVIndexEntry` tables during probing (`None` for non-indexed segments).
    indexed_segments: Vec<Option<u64>>,
    /// Exact frame counts of completed segments `0..k` observed during sequential decode,
    /// published before advancing `observed_frames` with `Ordering::Release`.
    observed_segments: Mutex<Vec<u64>>,
    observed_frames: AtomicU64,
}

impl Input {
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

    fn validate_segment_layout(&self, decoder: &VideoDecoder) -> Result<(), DecodeError> {
        let Some(expected_size) = self.expected_size else {
            return Ok(());
        };
        #[cfg(feature = "gpu")]
        let expected_pixel_format = self
            .expected_pixel_format
            .unwrap_or_else(|| decoder.pixel_format());
        decoder.validate_expected_layout(
            expected_size,
            self.expected_rotation,
            #[cfg(feature = "gpu")]
            expected_pixel_format,
        )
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
    let mut remaining = frame;
    let mut consumed = 0u64;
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
        if index == observed.len() {
            let observed_in_segment = observed_frames.saturating_sub(consumed);
            if remaining < observed_in_segment {
                return Some((index, remaining));
            }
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

const MAX_SEEK_ATTEMPTS: usize = 8;

pub(super) struct DecodeInputs {
    pub(super) backend: Backend,
    sync: FrameSync,
    cameras: Vec<Input>,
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
        #[cfg(feature = "gpu")] pixel_format: Option<reco_core::render::renderer::GpuPixelFormat>,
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
                            "Camera {camera} input is not seekable (I/O context reports non-seekable); using sequential decode for seeks"
                        );
                    }
                    Input {
                        path: path.clone(),
                        expected_size: stream_sizes.get(camera).copied(),
                        expected_rotation: rotations.get(camera).copied().unwrap_or(0),
                        #[cfg(feature = "gpu")]
                        expected_pixel_format: pixel_format,
                        seekable: AtomicBool::new(seekable),
                        indexed_segments: exact_counts.get(camera).cloned().unwrap_or_default(),
                        observed_segments: Mutex::new(Vec::new()),
                        observed_frames: AtomicU64::new(0),
                    }
                })
                .collect(),
            #[cfg(test)]
            decoded_frames: AtomicU64::new(0),
            #[cfg(test)]
            sequential_fallbacks: AtomicU64::new(0),
        }
    }

    fn can_locate_target(&self, camera: usize, target: u64) -> bool {
        self.sync
            .camera_frame(self.cameras.len(), camera, target)
            .and_then(|frame| self.cameras[camera].locate_segment(frame))
            .is_some()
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
        tx: &SyncSender<Message<SourceFrame>>,
        stop: &Cancel,
    ) -> Result<(), SourceError> {
        match &self.backend {
            Backend::Host { .. } => self.collect(
                target,
                tx,
                stop,
                |_, decoder, _, _| {
                    let frame = decoder.extract_yuv()?;
                    Ok(Some(Arc::new(Yuv420pData {
                        size: (frame.width, frame.height),
                        y: frame.y,
                        u: frame.u,
                        v: frame.v,
                    })))
                },
                FrameSet::Yuv420p,
            ),
            #[cfg(feature = "gpu")]
            Backend::Native(_) => self.collect(
                target,
                tx,
                stop,
                |backend, decoder, camera, stop| {
                    let Backend::Native(delivery) = backend else {
                        unreachable!()
                    };
                    delivery.stage_camera(decoder, camera, stop)
                },
                NativeDelivery::assemble,
            ),
        }
    }

    fn collect<T: Send + 'static>(
        self: &Arc<Self>,
        target: u64,
        tx: &SyncSender<Message<SourceFrame>>,
        stop: &Cancel,
        stage: Stage<T>,
        assemble: fn(Vec<T>) -> FrameSet,
    ) -> Result<(), SourceError> {
        // Take the fast path whenever every camera is seekable and can locate
        // its target segment. Otherwise walk collection boundaries sequentially
        // so non-seekable inputs (e.g. GVFS mounts) skip failing seeks and
        // redundant reopens, and chained inputs without known segment counts
        // discover exact segment boundaries first.
        let fast = target != 0
            && self.cameras.iter().enumerate().all(|(camera, input)| {
                input.seekable.load(Ordering::Acquire) && self.can_locate_target(camera, target)
            });
        let mut cameras = Cameras::new(stop);
        for index in 0..self.cameras.len() {
            if stop.is_cancelled() {
                return Ok(());
            }
            let inputs = self.clone();
            cameras.spawn(index, move |tx, stop| {
                inputs.decode(index, target, fast, tx, stop, stage)
            })?;
        }
        cameras.collect(if fast { 0 } else { target }, tx, |frames| {
            SourceFrame::untimed(assemble(frames))
        })
    }

    fn decode<T>(
        &self,
        index: usize,
        target: u64,
        fast: bool,
        tx: &Sender<Message<Option<T>>>,
        stop: &Cancel,
        stage: Stage<T>,
    ) -> Result<(), DecodeError> {
        let cam_count = self.cameras.len();
        let input = &self.cameras[index];
        let open = |start_segment| self.backend.open_decoder_at(&input.path, start_segment);
        let target_raw = self.sync.camera_frame(cam_count, index, target);
        let (start_segment, local_frame) = if fast {
            let frame = target_raw.expect("fast seek validated target_raw");
            input.locate_segment(frame).unwrap_or((0, frame))
        } else {
            (0, 0)
        };
        let mut decoder = open(start_segment)?;
        if start_segment > 0 {
            input.validate_segment_layout(&decoder)?;
        }
        log::info!(
            "Camera {index} decoder: {} ({}x{})",
            decoder.backend(),
            decoder.width(),
            decoder.height()
        );
        if !decoder.is_seekable() {
            input.mark_non_seekable(index, "I/O context reports non-seekable");
        }
        let mut current_segment = start_segment;
        let mut segment_frame = 0u64;
        let mut next_raw = 0u64;
        let mut decoded_pos: Option<u64> = None;
        let mut aligned_frame = 0u64;
        let mut sequential = !fast;
        if fast {
            let can_seek = input.seekable.load(Ordering::Acquire) && decoder.is_seekable();
            let mut decoder_advanced = false;
            let outcome = if can_seek {
                let is_last_segment = start_segment + 1 >= input.path.len();
                let cached_index = input.indexed_segments.get(start_segment).copied();
                match self.fast_seek(
                    &mut decoder,
                    start_segment,
                    local_frame,
                    is_last_segment,
                    cached_index,
                    stop,
                    &mut decoder_advanced,
                ) {
                    Ok(outcome) => outcome,
                    Err(error) if error.is_non_seekable() => {
                        input.mark_non_seekable(index, &error.to_string());
                        SeekOutcome::FallbackSequential
                    }
                    Err(error) => return Err(error),
                }
            } else {
                SeekOutcome::FallbackSequential
            };
            match outcome {
                SeekOutcome::Ready => {
                    let frame = target_raw.expect("fast seek validated target_raw");
                    decoded_pos = Some(frame);
                    next_raw = frame.saturating_add(1);
                    aligned_frame = target;
                }
                SeekOutcome::Eof => return Ok(()),
                SeekOutcome::FallbackSequential => {
                    if stop.is_cancelled() {
                        return Ok(());
                    }
                    #[cfg(test)]
                    self.sequential_fallbacks.fetch_add(1, Ordering::AcqRel);
                    // Reuse the already-open segment 0 decoder if we never sought
                    // or advanced it (e.g. non-seekable detected before seeking).
                    if start_segment != 0 || decoder_advanced {
                        // Release hardware decode resources before opening segment 0.
                        drop(decoder);
                        decoder = open(0)?;
                    }
                    current_segment = 0;
                    segment_frame = 0;
                    next_raw = 0;
                    decoded_pos = None;
                    sequential = true;
                    // The other cameras already start at `target` in this generation.
                    aligned_frame = target;
                }
            }
        }
        while !stop.is_cancelled() {
            let Some(want_raw) = self.sync.camera_frame(cam_count, index, aligned_frame) else {
                break;
            };
            while decoded_pos.is_none_or(|cur| cur < want_raw) {
                if stop.is_cancelled() {
                    return Ok(());
                }
                if !self.decode_next(&mut decoder)? {
                    return Ok(());
                }
                if sequential {
                    let seg = decoder.segment_index();
                    if seg != current_segment {
                        if seg > current_segment
                            && input.observed_frames.load(Ordering::Relaxed) == next_raw
                        {
                            let mut segments = input.observed_segments.lock().unwrap();
                            if segments.len() == current_segment {
                                segments.push(segment_frame);
                                for _ in (current_segment + 1)..seg {
                                    segments.push(0);
                                }
                            }
                        }
                        current_segment = seg;
                        segment_frame = 0;
                    }
                    if input.observed_frames.load(Ordering::Relaxed) == next_raw {
                        input.observed_frames.store(next_raw + 1, Ordering::Release);
                    }
                }
                decoded_pos = Some(next_raw);
                next_raw = next_raw.saturating_add(1);
                segment_frame = segment_frame.saturating_add(1);
            }
            let frame = if aligned_frame < target {
                None
            } else {
                let Some(frame) = stage(&self.backend, &mut decoder, index, stop)? else {
                    break;
                };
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

    #[allow(clippy::too_many_arguments)]
    fn fast_seek(
        &self,
        decoder: &mut VideoDecoder,
        segment: usize,
        local_frame: u64,
        is_last_segment: bool,
        cached_index: Option<Option<u64>>,
        stop: &Cancel,
        decoder_advanced: &mut bool,
    ) -> Result<SeekOutcome, DecodeError> {
        if local_frame == 0 {
            *decoder_advanced = true;
            return Ok(if self.decode_next(decoder)? {
                SeekOutcome::Ready
            } else {
                SeekOutcome::Eof
            });
        }
        if let Some(outcome) = self.seek_indexed_frame(
            decoder,
            segment,
            local_frame,
            is_last_segment,
            cached_index,
            stop,
            decoder_advanced,
        )? {
            return Ok(outcome);
        }
        self.seek_timestamp_frame(
            decoder,
            segment,
            local_frame,
            is_last_segment,
            stop,
            decoder_advanced,
        )
    }

    /// Exact ordinal seek using a container's complete per-frame `AVIndexEntry`
    /// table (MP4/MOV/AVI without discarded edit-list frames).
    ///
    /// Returns `Ok(None)` when the active demuxer does not expose a full
    /// per-frame index (e.g. MKV/WebM/TS or edit-list trimmed MP4).
    #[allow(clippy::too_many_arguments)]
    fn seek_indexed_frame(
        &self,
        decoder: &mut VideoDecoder,
        segment: usize,
        local_frame: u64,
        is_last_segment: bool,
        cached_index: Option<Option<u64>>,
        stop: &Cancel,
        decoder_advanced: &mut bool,
    ) -> Result<Option<SeekOutcome>, DecodeError> {
        let count = match cached_index {
            Some(Some(count)) => count,
            Some(None) => return Ok(None),
            None => match decoder.full_frame_index_count() {
                Some(count) => count,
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
            if stop.is_cancelled() {
                return Ok(Some(SeekOutcome::FallbackSequential));
            }
            let Some((kf_idx, kf_dts)) = decoder.index_keyframe_at_or_before(search_end) else {
                return Ok(Some(SeekOutcome::FallbackSequential));
            };
            if kf_idx > 0 || need_seek {
                *decoder_advanced = true;
                if let Err(error) = decoder.seek_stream_pts(kf_dts) {
                    if error.is_non_seekable() {
                        return Err(error);
                    }
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
            }
            need_seek = true;

            // Advance until the keyframe itself is emitted (skipping any RADL
            // leading frames whose PTS precedes the keyframe's PTS).
            loop {
                if stop.is_cancelled() {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                *decoder_advanced = true;
                if !self.decode_next(decoder)? {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                if decoder.segment_index() != segment {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                let Some(post_seek) = decoder.post_seek_packets() else {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                };
                if post_seek.saw_discard {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                match (post_seek.first_pts, decoder.decoded_pts()) {
                    (Some(kf_pts), Some(frame_pts)) if frame_pts < kf_pts => continue,
                    (Some(kf_pts), Some(frame_pts)) if frame_pts == kf_pts => break,
                    (Some(_), _) => return Ok(Some(SeekOutcome::FallbackSequential)),
                    (None, _) => break,
                }
            }

            if decoder.has_b_frames() && !decoder.feed_leading_packets()? {
                return Ok(Some(SeekOutcome::FallbackSequential));
            }

            let Some(post_seek) = decoder.post_seek_packets() else {
                return Ok(Some(SeekOutcome::FallbackSequential));
            };
            if post_seek.saw_discard || (post_seek.saw_missing_pts && decoder.has_b_frames()) {
                return Ok(Some(SeekOutcome::FallbackSequential));
            }
            let actual_kf_idx = match post_seek.first_dts {
                Some(first_dts) => match decoder.index_find_keyframe_dts(first_dts, kf_idx) {
                    Some(idx) => idx,
                    None => return Ok(Some(SeekOutcome::FallbackSequential)),
                },
                None if kf_idx == 0 => 0,
                None => return Ok(Some(SeekOutcome::FallbackSequential)),
            };

            let kf_ordinal = actual_kf_idx.saturating_add(post_seek.leading_packets);
            if local_frame < kf_ordinal {
                if actual_kf_idx == 0 {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                search_end = actual_kf_idx - 1;
                continue;
            }

            let remaining = local_frame - kf_ordinal;
            for _ in 0..remaining {
                if stop.is_cancelled() {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                if !self.decode_next(decoder)? {
                    if actual_kf_idx > 0 {
                        search_end = actual_kf_idx - 1;
                        continue 'attempt;
                    }
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
                if decoder.segment_index() != segment {
                    return Ok(Some(SeekOutcome::FallbackSequential));
                }
            }
            return Ok(Some(SeekOutcome::Ready));
        }
        Ok(Some(SeekOutcome::FallbackSequential))
    }

    /// Timestamp-based keyframe seek anchored to the stream's `start_time`,
    /// with B-frame/open-GOP overshoot recovery and half-frame VFR tolerance.
    fn seek_timestamp_frame(
        &self,
        decoder: &mut VideoDecoder,
        segment: usize,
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
        let half_frame = (timing.frame_ticks / 2).saturating_sub(1);
        let stop_threshold = target_pts.saturating_sub(half_frame);
        let mut seek_pts = target_pts;
        let mut prev_landed_pts: Option<i64> = None;

        for _ in 0..MAX_SEEK_ATTEMPTS {
            if stop.is_cancelled() {
                return Ok(SeekOutcome::FallbackSequential);
            }
            if seek_pts == ffi::AV_NOPTS_VALUE {
                return Ok(SeekOutcome::FallbackSequential);
            }
            *decoder_advanced = true;
            if let Err(error) = decoder.seek_stream_pts(seek_pts) {
                if error.is_non_seekable() {
                    return Err(error);
                }
                return Ok(SeekOutcome::FallbackSequential);
            }
            if !self.decode_next(decoder)? {
                return Ok(SeekOutcome::FallbackSequential);
            }
            if decoder.segment_index() != segment {
                return Ok(SeekOutcome::FallbackSequential);
            }
            let Some(first_pts) = decoder.decoded_pts() else {
                return Ok(SeekOutcome::FallbackSequential);
            };
            let kf_pts_overshot = decoder
                .post_seek_packets()
                .and_then(|info| info.first_pts)
                .is_some_and(|kp| kp > target_pts);
            if first_pts > target_pts || kf_pts_overshot {
                if prev_landed_pts == Some(first_pts) {
                    return Ok(SeekOutcome::FallbackSequential);
                }
                prev_landed_pts = Some(first_pts);
                let dts_step = decoder
                    .post_seek_packets()
                    .and_then(|info| info.first_dts)
                    .map(|dts| dts.saturating_sub(1))
                    .filter(|&step| step < seek_pts && step != ffi::AV_NOPTS_VALUE);
                let next_seek_pts = dts_step.unwrap_or_else(|| {
                    let delta = first_pts
                        .saturating_sub(target_pts)
                        .max(timing.frame_ticks.max(1).saturating_mul(4));
                    seek_pts.saturating_sub(delta)
                });
                if next_seek_pts == ffi::AV_NOPTS_VALUE || next_seek_pts >= seek_pts {
                    return Ok(SeekOutcome::FallbackSequential);
                }
                seek_pts = next_seek_pts;
                continue;
            }

            let mut current_pts = first_pts;
            while current_pts < stop_threshold {
                if stop.is_cancelled() {
                    return Ok(SeekOutcome::FallbackSequential);
                }
                if !self.decode_next(decoder)? {
                    return Ok(if is_last_segment {
                        SeekOutcome::Eof
                    } else {
                        SeekOutcome::FallbackSequential
                    });
                }
                if decoder.segment_index() != segment {
                    return Ok(SeekOutcome::FallbackSequential);
                }
                let Some(pts) = decoder.decoded_pts() else {
                    return Ok(SeekOutcome::FallbackSequential);
                };
                current_pts = pts;
            }
            return Ok(SeekOutcome::Ready);
        }
        Ok(SeekOutcome::FallbackSequential)
    }
}

#[cfg(test)]
mod locate_tests {
    use super::locate_segment_in_chain;

    #[test]
    fn locates_frames_across_segments_and_empty_chapters() {
        assert_eq!(locate_segment_in_chain(&[], 0, &[], 1, 0), Some((0, 0)));
        assert_eq!(locate_segment_in_chain(&[], 0, &[], 1, 17), Some((0, 17)));
        // Exact indexed counts allow direct cross-segment jumps before sequential observation.
        let indexed = [Some(30), Some(24), Some(10)];
        assert_eq!(
            locate_segment_in_chain(&[], 0, &indexed, 3, 0),
            Some((0, 0))
        );
        assert_eq!(
            locate_segment_in_chain(&[], 0, &indexed, 3, 29),
            Some((0, 29))
        );
        assert_eq!(
            locate_segment_in_chain(&[], 0, &indexed, 3, 30),
            Some((1, 0))
        );
        assert_eq!(
            locate_segment_in_chain(&[], 0, &indexed, 3, 53),
            Some((1, 23))
        );
        assert_eq!(
            locate_segment_in_chain(&[], 0, &indexed, 3, 54),
            Some((2, 0))
        );
        assert_eq!(
            locate_segment_in_chain(&[], 0, &indexed, 3, 61),
            Some((2, 7))
        );
        // Empty chapter handled cleanly.
        assert_eq!(
            locate_segment_in_chain(&[10, 0, 5], 15, &[], 3, 10),
            Some((2, 0))
        );
        assert_eq!(
            locate_segment_in_chain(&[10, 0, 5], 15, &[], 3, 15),
            Some((2, 5))
        );
        // Non-indexed preceding segment refuses unverified cross-segment jump until observed.
        assert_eq!(locate_segment_in_chain(&[], 0, &[None, None], 2, 10), None);
        // Observed progress inside segment 0 allows backward seek inside segment 0, not beyond.
        assert_eq!(
            locate_segment_in_chain(&[], 20, &[None, None], 2, 10),
            Some((0, 10))
        );
        assert_eq!(locate_segment_in_chain(&[], 20, &[None, None], 2, 20), None);
        // Once segment 0 is completed in observed_segments, segment 1 is directly locatable.
        assert_eq!(
            locate_segment_in_chain(&[30], 35, &[None, None], 2, 45),
            Some((1, 15))
        );
        // Observed counts take precedence over indexed counts and combine with later indexed segments.
        assert_eq!(
            locate_segment_in_chain(&[28], 28, &[None, Some(24), None], 3, 55),
            Some((2, 3))
        );
    }
}
