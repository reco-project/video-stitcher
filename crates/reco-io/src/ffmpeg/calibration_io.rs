//! Calibration-related I/O helpers: video probing, random-access / sequential
//! frame extraction (with optional luma downscaling), and PCM audio windowing.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};

use ffmpeg_next as ffmpeg;
use ffmpeg_next::ffi;
use ffmpeg_next::format::{Sample, sample::Type as SampleType};
use reco_core::source::Yuv420pFrame;
use thiserror::Error;

use crate::FileInput;

use super::decoder::{
    DecodeError, VideoDecoder, avio_error, compare_rates, context_first_packet_is_irap,
    exact_frame_count, is_input_seekable, is_non_seekable_seek_error, packet_nal_format,
    packet_starts_with_irap, rates_within_1ppm, stream_frame_rate, stream_rotation,
};

/// Audio lead/tail allowance across interior chapter joins so chapters whose audio leads
/// video slightly (e.g. `[-0.1, 3.9)`) or trails video slightly (e.g. `[0, 4.1)`) stitch
/// continuously without artificial boundary silence.
const BOUNDARY_AUDIO_MARGIN_SECS: f64 = 0.5;

/// Errors from calibration I/O operations (`Clone + Send + Sync`).
#[derive(Debug, Clone, Error)]
pub enum CalibrationIoError {
    /// Frame-index selection requires usable video timing.
    #[error("video frame rate is unknown; cannot select calibration frames by time")]
    UnknownFrameRate,
    /// No decoded image is within half a frame interval of the requested index's time.
    #[error("calibration frame {0} is unavailable at its expected time")]
    FrameUnavailable(u64),
    /// A chained segment is incompatible with the first segment or lacks usable timing.
    #[error("incompatible segment {path}: {reason}")]
    IncompatibleSegment {
        /// Path to the incompatible segment.
        path: String,
        /// Human-readable mismatch or missing-metadata description.
        reason: String,
    },
    /// Video decode error.
    #[error("decode: {0}")]
    Decode(#[from] DecodeError),
    /// Audio extraction failed.
    #[error("audio extraction failed: {0}")]
    AudioExtraction(String),
    /// No audio found in the video file.
    #[error("no audio in {0}")]
    NoAudio(String),
    /// Requested downscale limit is too small for calibration analysis.
    #[error("calibration downscale max_side ({0}) must be at least 64")]
    InvalidMaxSide(u32),
}

/// Tightly packed 8-bit luma plane extracted from a decoded video frame.
#[derive(Debug, Clone)]
pub struct LumaImage {
    /// Tightly packed row-major 8-bit luma samples (`width * height` bytes).
    pub y: Vec<u8>,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Presentation timestamp in microseconds.
    pub timestamp_us: i64,
}

/// Probed metadata for one segment in a [`VideoProbe`].
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentProbe {
    /// Segment file path.
    pub path: PathBuf,
    /// First global frame index belonging to this segment.
    pub start_frame: u64,
    /// Estimated frame count of this segment.
    pub frames: u64,
    /// Global start time of this segment in seconds on the combined timeline.
    pub start_secs: f64,
    /// Estimated duration of this segment in seconds.
    pub duration_secs: f64,
}

/// Video metadata needed for calibration frame selection, audio sync, and IMU lookup.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoProbe {
    /// Displayed frame width in pixels (after stream rotation).
    pub width: u32,
    /// Displayed frame height in pixels (after stream rotation).
    pub height: u32,
    /// Frames per second.
    pub fps: f64,
    /// Exact rational frame rate `(num, den)` from container/stream metadata.
    pub fps_rational: (u32, u32),
    /// Estimated total frame count across all segments.
    pub total_frames: u64,
    /// Ordered per-segment metadata (always non-empty for probes from [`probe_video`]).
    pub segments: Vec<SegmentProbe>,
}

impl VideoProbe {
    /// Map a global frame index to `(segment_index, local_frame_index)`.
    pub fn segment_for_frame(&self, frame_idx: u64) -> Option<(usize, u64)> {
        let pos = self
            .segments
            .partition_point(|s| s.start_frame <= frame_idx);
        if pos == 0 {
            return None;
        }
        let seg_idx = pos - 1;
        let seg = &self.segments[seg_idx];
        let local = frame_idx.checked_sub(seg.start_frame)?;
        (local < seg.frames).then_some((seg_idx, local))
    }

    /// Global start time of segment `seg_idx` in seconds on the combined timeline.
    pub fn segment_start_secs(&self, seg_idx: usize) -> f64 {
        self.segments.get(seg_idx).map_or(0.0, |s| s.start_secs)
    }

    /// Estimated duration of segment `seg_idx` in seconds.
    pub fn segment_duration_secs(&self, seg_idx: usize) -> f64 {
        self.segments.get(seg_idx).map_or(0.0, |s| s.duration_secs)
    }

    /// Extract tightly packed 8-bit luma frames across all probed segments, downscaling
    /// frames larger than `max_side` via area averaging and invoking `on_frame(done, total)`
    /// monotonically.
    pub fn extract_luma_frames(
        &self,
        frame_indices: &[u64],
        max_side: u32,
        mut on_frame: impl FnMut(usize, usize),
    ) -> Result<Vec<LumaImage>, CalibrationIoError> {
        if max_side < 64 {
            return Err(CalibrationIoError::InvalidMaxSide(max_side));
        }
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err(CalibrationIoError::UnknownFrameRate);
        }
        if frame_indices.is_empty() {
            return Ok(Vec::new());
        }
        if self.segments.is_empty() {
            return Err(CalibrationIoError::FrameUnavailable(frame_indices[0]));
        }
        if self.segments.len() == 1 {
            return extract_luma_frames(&self.segments[0].path, frame_indices, max_side, on_frame);
        }

        let total = frame_indices.len();
        let mut by_segment: BTreeMap<usize, Vec<(usize, u64)>> = BTreeMap::new();
        for (pos, &global_idx) in frame_indices.iter().enumerate() {
            let (seg_idx, local_idx) = self
                .segment_for_frame(global_idx)
                .ok_or(CalibrationIoError::FrameUnavailable(global_idx))?;
            by_segment
                .entry(seg_idx)
                .or_default()
                .push((pos, local_idx));
        }

        let mut scaler = LumaDownscaler::default();
        let mut out: Vec<Option<LumaImage>> = vec![None; total];
        let mut completed = 0usize;

        for (seg_idx, requests) in by_segment {
            let seg = &self.segments[seg_idx];
            let mut local_counts: HashMap<u64, usize> = HashMap::with_capacity(requests.len());
            let mut unique_locals: Vec<u64> = Vec::with_capacity(requests.len());
            for &(_, local_idx) in &requests {
                let entry = local_counts.entry(local_idx).or_insert(0);
                if *entry == 0 {
                    unique_locals.push(local_idx);
                }
                *entry += 1;
            }
            unique_locals.sort_unstable();

            let chapter_start_us = (self.segment_start_secs(seg_idx) * 1_000_000.0).round() as i64;
            let decoded = extract_selected_unique(
                &seg.path,
                &unique_locals,
                chapter_start_us,
                true,
                |yuv| scaler.scale(yuv, max_side),
                |local_idx| {
                    let uses = local_counts.get(&local_idx).copied().unwrap_or(1);
                    for _ in 0..uses {
                        completed = (completed + 1).min(total);
                        on_frame(completed, total);
                    }
                },
            )
            .map_err(|err| match err {
                CalibrationIoError::FrameUnavailable(local_idx) => {
                    CalibrationIoError::FrameUnavailable(seg.start_frame.saturating_add(local_idx))
                }
                other => other,
            })?;

            let mut by_local: HashMap<u64, LumaImage> =
                unique_locals.into_iter().zip(decoded).collect();
            for (pos, local_idx) in requests {
                let rem = local_counts
                    .get_mut(&local_idx)
                    .expect("local index counted above");
                *rem -= 1;
                let frame = if *rem == 0 {
                    by_local.remove(&local_idx)
                } else {
                    by_local.get(&local_idx).cloned()
                }
                .ok_or_else(|| {
                    CalibrationIoError::FrameUnavailable(seg.start_frame.saturating_add(local_idx))
                })?;
                out[pos] = Some(frame);
            }
        }

        Ok(out
            .into_iter()
            .map(|slot| slot.expect("every requested frame slot populated"))
            .collect())
    }

    /// Extract a mono PCM audio window covering global video-timeline
    /// `[start_secs, start_secs + duration_secs)` across one or more probed segments.
    ///
    /// Samples from consecutive chapters are anchored onto the combined video timeline
    /// (padding brief chapter-boundary gaps with silence and trimming overlap) so GCC-PHAT
    /// audio sync sees a continuous waveform even when a window straddles chapter boundaries.
    pub fn extract_audio_window(
        &self,
        start_secs: f64,
        duration_secs: f64,
        sample_rate: u32,
    ) -> Result<AudioWindow, CalibrationIoError> {
        validate_audio_window_args(start_secs, duration_secs, sample_rate)?;
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err(CalibrationIoError::UnknownFrameRate);
        }
        if self.segments.is_empty() {
            return Err(CalibrationIoError::NoAudio("empty video probe".into()));
        }
        if self.segments.len() == 1 {
            return extract_audio_window(
                &self.segments[0].path,
                start_secs,
                duration_secs,
                sample_rate,
            );
        }

        let req_end = start_secs + duration_secs;
        let sr_f64 = f64::from(sample_rate);
        let max_samples_f = (duration_secs * sr_f64).ceil();
        if !req_end.is_finite() || !max_samples_f.is_finite() || max_samples_f > usize::MAX as f64 {
            return Err(CalibrationIoError::AudioExtraction(
                "audio extraction window exceeds representable sample count".into(),
            ));
        }
        let max_samples = (max_samples_f as usize).max(1);
        let sample_budget = |base: f64| -> usize {
            let span = (req_end - base).max(0.0);
            // Sample `k` sits at `base + k / sr`; keep strictly `< req_end` with a
            // scale-aware tolerance so ULP drift at multi-hour timestamps (e.g.
            // `[1200.1, 1202.0)` @ 16 kHz) never rounds an exact endpoint up by 1 sample.
            let eps = 1e-6_f64.max(req_end.abs() * f64::EPSILON * 64.0 * sr_f64);
            let n = (span * sr_f64 - eps).ceil().max(0.0) as usize;
            n.min(max_samples)
        };

        let mut combined_start_secs: Option<f64> = None;
        let mut combined_samples: Vec<i16> = Vec::with_capacity(max_samples.min(1_048_576));

        for seg_idx in 0..self.segments.len() {
            let budget = combined_start_secs.map_or(max_samples, sample_budget);
            if combined_samples.len() >= budget {
                break;
            }
            let seg_start = self.segment_start_secs(seg_idx);
            let seg_dur = self.segment_duration_secs(seg_idx);
            let seg_end = seg_start + seg_dur;
            let lead_margin = if seg_idx > 0 {
                BOUNDARY_AUDIO_MARGIN_SECS
            } else {
                0.0
            };
            let is_last = seg_idx + 1 == self.segments.len();
            let tail_margin = if is_last {
                0.0
            } else {
                BOUNDARY_AUDIO_MARGIN_SECS
            };
            if seg_end + tail_margin <= start_secs {
                continue;
            }
            if seg_start - lead_margin >= req_end {
                break;
            }

            let global_fetch_start = start_secs.max(seg_start - lead_margin);
            let global_fetch_end = if is_last {
                req_end
            } else {
                req_end.min(seg_end + tail_margin)
            };
            let local_start = global_fetch_start - seg_start;
            let local_dur = global_fetch_end - global_fetch_start;
            if local_dur < 0.5 / sr_f64 {
                continue;
            }

            let win = match extract_audio_window_local(
                &self.segments[seg_idx].path,
                local_start,
                local_dur,
                sample_rate,
            ) {
                Ok(w) => w,
                Err(CalibrationIoError::NoAudio(_)) => continue,
                Err(err) => return Err(err),
            };

            let win_global_start = seg_start + win.start_secs;
            if win_global_start >= req_end {
                continue;
            }

            match combined_start_secs {
                None => {
                    let budget = sample_budget(win_global_start);
                    if budget == 0 {
                        break;
                    }
                    combined_start_secs = Some(win_global_start);
                    let take = win.samples.len().min(budget);
                    combined_samples.extend_from_slice(&win.samples[..take]);
                }
                Some(base) => {
                    let budget = sample_budget(base);
                    let remaining = budget.saturating_sub(combined_samples.len());
                    if remaining == 0 {
                        break;
                    }
                    let cursor_secs = base + combined_samples.len() as f64 / sr_f64;
                    let delta_secs = win_global_start - cursor_secs;
                    if delta_secs > 0.0 {
                        let pad = ((delta_secs * sr_f64).round().max(0.0) as usize).min(remaining);
                        combined_samples.resize(combined_samples.len() + pad, 0);
                        let rem_after_pad = budget.saturating_sub(combined_samples.len());
                        let take = win.samples.len().min(rem_after_pad);
                        combined_samples.extend_from_slice(&win.samples[..take]);
                    } else {
                        let trim = ((-delta_secs) * sr_f64).round().max(0.0) as usize;
                        if trim < win.samples.len() {
                            let slice = &win.samples[trim..];
                            let take = slice.len().min(remaining);
                            combined_samples.extend_from_slice(&slice[..take]);
                        }
                    }
                }
            }
        }

        if combined_samples.is_empty() {
            return Err(CalibrationIoError::NoAudio(
                self.segments[0].path.display().to_string(),
            ));
        }
        Ok(AudioWindow {
            samples: combined_samples,
            start_secs: combined_start_secs.unwrap_or(start_secs),
        })
    }
}

fn validate_ffmpeg_path(path: &Path) -> Result<&str, CalibrationIoError> {
    let raw = path.to_str().ok_or_else(|| {
        DecodeError::Ffmpeg("video path must be valid UTF-8 without NUL bytes".into())
    })?;
    if raw.contains('\0') {
        return Err(
            DecodeError::Ffmpeg("video path must be valid UTF-8 without NUL bytes".into()).into(),
        );
    }
    Ok(raw)
}

enum ExactIndexCheck {
    /// Complete, strictly monotonic, non-discarding, CFR-consistent per-frame index.
    ExactCfr(u64),
    /// Complete per-frame index exists, but frame timestamps deviate from constant `fps`
    /// (dropped frames / VFR gap) by >= 0.5 frame interval.
    VfrGap {
        indexed_frames: u64,
        duration_secs: f64,
    },
    /// No complete per-frame index (e.g. Matroska, MPEG-TS, fragmented MP4, edit-list MP4).
    Unavailable,
}

/// Inspect `stream`'s `AVIndexEntry` table for a complete, strictly monotonic,
/// non-discarding, constant-frame-rate per-frame index by layering a CFR check onto
/// [`exact_frame_count`] (which already rejects fragmented MP4s, truncated payloads,
/// edit-list trims, and incomplete indexes).
fn stream_exact_frame_index(
    ictx: &ffmpeg::format::context::Input,
    stream: &ffmpeg::Stream<'_>,
    fps: f64,
) -> ExactIndexCheck {
    if !fps.is_finite() || fps <= 0.0 {
        return ExactIndexCheck::Unavailable;
    }
    let Some(count) = exact_frame_count(ictx, stream) else {
        return ExactIndexCheck::Unavailable;
    };
    let tb = stream.time_base();
    if tb.0 <= 0 || tb.1 <= 0 {
        return ExactIndexCheck::Unavailable;
    }
    let tb_secs = f64::from(tb);
    let frame_dur = 1.0 / fps;
    let half_frame = 0.5 / fps;

    // SAFETY: `exact_frame_count` verified `count` valid, strictly monotonic,
    // non-discarding `AVIndexEntry` entries on this live `AVStream`.
    unsafe {
        let st_ptr = stream.as_ptr().cast_mut();
        let entry_count = count as i32;
        let first = (*ffi::avformat_index_get_entry(st_ptr, 0)).timestamp;
        let mut prev = first;
        let mut has_vfr_gap = false;
        for idx in 1..entry_count {
            let ts = (*ffi::avformat_index_get_entry(st_ptr, idx)).timestamp;
            let step_secs = (ts - prev) as f64 * tb_secs;
            let actual_secs = (ts - first) as f64 * tb_secs;
            let expected_secs = idx as f64 / fps;
            if (step_secs - frame_dur).abs() >= half_frame
                || (actual_secs - expected_secs).abs() >= half_frame
            {
                has_vfr_gap = true;
            }
            prev = ts;
        }
        let duration = stream.duration();
        let nominal_dur = count as f64 / fps;
        let stream_dur_secs = (duration > 0).then_some(duration as f64 * tb_secs);
        let indexed_span_secs = (prev - first) as f64 * tb_secs + frame_dur;
        if has_vfr_gap || stream_dur_secs.is_some_and(|d| (d - nominal_dur).abs() >= half_frame) {
            return ExactIndexCheck::VfrGap {
                indexed_frames: count,
                duration_secs: stream_dur_secs.unwrap_or(indexed_span_secs),
            };
        }
        ExactIndexCheck::ExactCfr(count)
    }
}

fn packet_is_discard(packet: &ffmpeg::Packet) -> bool {
    // SAFETY: `packet` owns a live `AVPacket`. Reading raw `flags` avoids `ffmpeg-next`'s
    // `Packet::flags()` truncation, which strips `AV_PKT_FLAG_DISCARD`.
    unsafe { ((*ffmpeg::packet::Ref::as_ptr(packet)).flags & ffi::AV_PKT_FLAG_DISCARD) != 0 }
}

fn packet_is_corrupt(packet: &ffmpeg::Packet) -> bool {
    // SAFETY: `packet` owns a live `AVPacket`.
    unsafe { ((*ffmpeg::packet::Ref::as_ptr(packet)).flags & ffi::AV_PKT_FLAG_CORRUPT) != 0 }
}

/// Verify exact frame count and constant-frame-rate timing for a seekable, unindexed
/// chained segment by walking non-discarded video packet timestamps from start to EOF
/// without decoding frames.
fn verify_unindexed_cfr_packets(
    ictx: &mut ffmpeg::format::context::Input,
    video_index: usize,
    video_tb: ffmpeg::Rational,
    fps: f64,
) -> Result<ExactIndexCheck, String> {
    const MAX_CHAINED_SCAN_PACKETS: usize = 500_000;
    if video_tb.0 <= 0 || video_tb.1 <= 0 {
        return Err("invalid video stream time base".into());
    }
    let nal_format = ictx.stream(video_index).and_then(|s| packet_nal_format(&s));
    let tb_secs = f64::from(video_tb);
    let frame_dur = 1.0 / fps;
    let half_frame = 0.5 / fps;

    let mut pts_list: Vec<f64> = Vec::new();
    let mut max_end: Option<f64> = None;
    let mut seen_packets = 0usize;
    let mut seen_keyframe = false;

    loop {
        // Fresh Packet per read so `Drop` calls `av_packet_unref` every iteration (no leak).
        let mut packet = ffmpeg::Packet::empty();
        match packet.read(ictx) {
            Ok(()) => {
                seen_packets += 1;
                if seen_packets > MAX_CHAINED_SCAN_PACKETS {
                    return Err(format!(
                        "unindexed segment exceeds {MAX_CHAINED_SCAN_PACKETS}-packet verification limit"
                    ));
                }
                if packet.stream() != video_index {
                    continue;
                }
                if packet_is_corrupt(&packet) {
                    return Err(
                        "segment contains a corrupt or truncated video packet and cannot establish exact decoded frame count"
                            .into(),
                    );
                }
                // Track leading closed-GOP IDR keyframes even on edit-list discard preroll so
                // valid preroll passes while cuts starting on non-keyframe inter-frames or
                // open-GOP / intra-refresh gradual-recovery packets are rejected.
                if !seen_keyframe
                    && packet.is_key()
                    && nal_format.is_none_or(|(is_hevc, nal_length)| {
                        use ffmpeg::packet::Ref as _;
                        // SAFETY: `packet` is a live demuxed AVPacket.
                        packet_starts_with_irap(unsafe { &*packet.as_ptr() }, is_hevc, nal_length)
                    })
                {
                    seen_keyframe = true;
                }
                if packet_is_discard(&packet) {
                    continue;
                }
                if !seen_keyframe {
                    return Err(
                        "unindexed segment does not start on a closed-GOP IDR keyframe and cannot establish exact decoded frame count"
                            .into(),
                    );
                }
                let raw_ts = packet
                    .pts()
                    .filter(|&p| p != ffi::AV_NOPTS_VALUE)
                    .or_else(|| packet.dts().filter(|&d| d != ffi::AV_NOPTS_VALUE))
                    .ok_or_else(|| "segment contains video packet without timestamp".to_string())?;
                let pkt_start = raw_ts as f64 * tb_secs;
                let pkt_dur = if packet.duration() > 0 {
                    (packet.duration() as f64 * tb_secs).max(frame_dur)
                } else {
                    frame_dur
                };
                pts_list.push(pkt_start);
                let end = pkt_start + pkt_dur;
                max_end = Some(max_end.map_or(end, |m| m.max(end)));
            }
            Err(ffmpeg::Error::Eof) => break,
            Err(err) => return Err(format!("read video packet: {err}")),
        }
    }
    if let Some(io_err) = avio_error(ictx) {
        return Err(format!("read video stream: {io_err}"));
    }

    if pts_list.is_empty() {
        return Err("segment contains no non-discarded video packets".into());
    }
    // Sort display timestamps so B-frame decode reordering does not trigger false VFR gaps.
    pts_list.sort_by(f64::total_cmp);
    let first_pts = pts_list[0];
    let count = pts_list.len() as u64;
    let nominal_dur = count as f64 / fps;
    let span_dur = max_end
        .map(|end| (end - first_pts).max(nominal_dur))
        .unwrap_or(nominal_dur);

    for (idx, &t) in pts_list.iter().enumerate() {
        let actual_secs = t - first_pts;
        let expected_secs = idx as f64 / fps;
        let step_gap = idx > 0 && ((t - pts_list[idx - 1]) - frame_dur).abs() >= half_frame;
        if step_gap || (actual_secs - expected_secs).abs() >= half_frame {
            return Ok(ExactIndexCheck::VfrGap {
                indexed_frames: count,
                duration_secs: span_dur,
            });
        }
    }
    if let Some(end) = max_end
        && ((end - first_pts) - nominal_dur).abs() >= half_frame
    {
        return Ok(ExactIndexCheck::VfrGap {
            indexed_frames: count,
            duration_secs: (end - first_pts).max(0.0),
        });
    }
    Ok(ExactIndexCheck::ExactCfr(count))
}

/// Measure actual video duration on a single-file seekable container without a verified
/// complete frame index (Matroska/WebM, fragmented MP4, edit-list MP4, MPEG-TS) by seeking
/// backward at least 2 seconds before the container end so the full final GOP (including
/// highest-PTS packets preceding trailing B-frames) is scanned to EOF.
fn measure_seekable_video_duration(
    ictx: &mut ffmpeg::format::context::Input,
    video_index: usize,
    video_tb: ffmpeg::Rational,
    has_video_start: bool,
    video_start_secs: f64,
    dur_hint_secs: Option<f64>,
    fps: f64,
) -> Option<f64> {
    const MAX_TAIL_PACKETS: usize = 50_000;
    if video_tb.0 <= 0 || video_tb.1 <= 0 {
        return None;
    }
    let tb_secs = f64::from(video_tb);
    let frame_dur = 1.0 / fps;
    let hint_end = dur_hint_secs.map_or(video_start_secs + 3600.0, |d| video_start_secs + d);
    // Start 2 seconds before `hint_end` so B-frame reordering in MPEG-TS/H.264 final GOPs
    // never lands after the highest-PTS packet; fall back to `video_start_secs` if empty.
    let seek_candidates = [(hint_end - 2.0).max(video_start_secs), video_start_secs];

    for (attempt, &target_secs) in seek_candidates.iter().enumerate() {
        if attempt > 0 && (target_secs - seek_candidates[attempt - 1]).abs() < 1e-6 {
            continue;
        }
        let target_pts = (target_secs / tb_secs).round();
        if !target_pts.is_finite() || target_pts <= i64::MIN as f64 || target_pts >= i64::MAX as f64
        {
            continue;
        }
        // SAFETY: `ictx` is live and `video_index` belongs to it.
        let seek_ret = unsafe {
            ffi::av_seek_frame(
                ictx.as_mut_ptr(),
                video_index as i32,
                target_pts as i64,
                ffi::AVSEEK_FLAG_BACKWARD,
            )
        };
        if seek_ret < 0 {
            continue;
        }

        let mut max_end: Option<f64> = None;
        let mut min_start: Option<f64> = None;
        let mut seen_packets = 0usize;
        let mut hit_cap = false;
        loop {
            // Allocate a fresh Packet per read so `Drop` unreferences every buffer via
            // `av_packet_unref` (reusing one Packet across `av_read_frame` leaks buffers).
            let mut packet = ffmpeg::Packet::empty();
            match packet.read(ictx) {
                Ok(()) => {
                    seen_packets += 1;
                    if seen_packets > MAX_TAIL_PACKETS {
                        hit_cap = true;
                        break;
                    }
                    if packet.stream() != video_index
                        || packet_is_discard(&packet)
                        || packet_is_corrupt(&packet)
                    {
                        continue;
                    }
                    if let Some(pts) = packet.pts().filter(|&p| p != ffi::AV_NOPTS_VALUE) {
                        let pkt_start = pts as f64 * tb_secs;
                        let pkt_dur = if packet.duration() > 0 {
                            (packet.duration() as f64 * tb_secs).max(frame_dur)
                        } else {
                            frame_dur
                        };
                        min_start = Some(min_start.map_or(pkt_start, |m| m.min(pkt_start)));
                        let end = pkt_start + pkt_dur;
                        max_end = Some(max_end.map_or(end, |m| m.max(end)));
                    }
                }
                Err(ffmpeg::Error::Eof) => break,
                Err(_) => return None,
            }
        }
        if hit_cap {
            return None;
        }
        if let Some(end) = max_end {
            let origin = if has_video_start {
                video_start_secs
            } else {
                min_start.unwrap_or(0.0).min(0.0)
            };
            let dur = end - origin;
            if dur.is_finite() && dur > 0.0 {
                return Some(dur);
            }
        }
    }
    None
}

struct ProbedSegmentMeta {
    coded_size: (u32, u32),
    rotation: i32,
    fps: f64,
    fps_rational: (u32, u32),
    frames: Option<u64>,
    duration_secs: Option<f64>,
}

fn probe_single_segment(
    path: &Path,
    require_verified_extent: bool,
) -> Result<ProbedSegmentMeta, CalibrationIoError> {
    validate_ffmpeg_path(path)?;
    crate::init();
    // Single demuxer open so one-shot inputs (stdin/FIFOs) are never reopened on fallback.
    let mut ictx = ffmpeg::format::input(path).map_err(DecodeError::from)?;
    let fmt_name = ictx.format().name().to_ascii_lowercase();
    let is_matroska = fmt_name.contains("matroska") || fmt_name.contains("webm");
    let seekable = is_input_seekable(&ictx);
    let container_dur = ictx.duration();

    let (video_index, video_tb, has_video_start, video_start_secs, stream_dur, rotation, params) = {
        let stream = ictx
            .streams()
            .best(ffmpeg::media::Type::Video)
            .ok_or(DecodeError::NoVideoStream)?;
        let tb = stream.time_base();
        let has_start = stream.start_time() != ffi::AV_NOPTS_VALUE && tb.0 > 0 && tb.1 > 0;
        (
            stream.index(),
            tb,
            has_start,
            stream_start_secs(&stream),
            stream.duration(),
            stream_rotation(&stream),
            stream.parameters(),
        )
    };

    let vdec = ffmpeg::codec::context::Context::from_parameters(params)
        .and_then(|ctx| ctx.decoder().video())
        .map_err(DecodeError::from)?;
    let (coded_w, coded_h) = (vdec.width(), vdec.height());
    if coded_w == 0 || coded_h == 0 || !coded_w.is_multiple_of(2) || !coded_h.is_multiple_of(2) {
        return Err(DecodeError::OddDimensions {
            width: coded_w,
            height: coded_h,
        }
        .into());
    }
    let rate = ictx
        .stream(video_index)
        .and_then(|stream| stream_frame_rate(&ictx, &stream, vdec.frame_rate()))
        .filter(|r| r.0 > 0 && r.1 > 0)
        .ok_or(CalibrationIoError::UnknownFrameRate)?;
    let fps_rational = (rate.0 as u32, rate.1 as u32);
    let fps = f64::from(fps_rational.0) / f64::from(fps_rational.1);
    if !fps.is_finite() || fps <= 0.0 {
        return Err(CalibrationIoError::UnknownFrameRate);
    }

    // On non-seekable streams (e.g. streamed fragmented MP4), `moov` may expose only the
    // first fragment's index; never treat a non-seekable index as a verified full extent.
    // For seekable indexed AVC/HEVC streams, also verify the first packet is a closed-GOP
    // IDR picture so gradual-recovery streams cannot overstate decoded frame counts.
    let mut buffered = VecDeque::new();
    let index_check = if seekable {
        match ictx
            .stream(video_index)
            .map(|s| stream_exact_frame_index(&ictx, &s, fps))
            .unwrap_or(ExactIndexCheck::Unavailable)
        {
            ExactIndexCheck::ExactCfr(n) => {
                if context_first_packet_is_irap(&mut ictx, video_index, &mut buffered) {
                    ExactIndexCheck::ExactCfr(n)
                } else if require_verified_extent {
                    return Err(CalibrationIoError::IncompatibleSegment {
                        path: path.display().to_string(),
                        reason: "segment does not start on a closed-GOP IDR keyframe and cannot establish exact decoded frame count".into(),
                    });
                } else {
                    ExactIndexCheck::Unavailable
                }
            }
            other => other,
        }
    } else {
        ExactIndexCheck::Unavailable
    };

    let stream_dur_secs = if stream_dur > 0 && video_tb.0 > 0 && video_tb.1 > 0 {
        let s = stream_dur as f64 * f64::from(video_tb);
        (s.is_finite() && s > 0.0).then_some(s)
    } else {
        None
    };
    let container_dur_secs = if container_dur > 0 {
        let s = container_dur as f64 / f64::from(ffi::AV_TIME_BASE);
        (s.is_finite() && s > 0.0).then_some(s)
    } else {
        None
    };

    let (frames, duration_secs) = match index_check {
        ExactIndexCheck::ExactCfr(n) => (Some(n), Some(n as f64 / fps)),
        ExactIndexCheck::VfrGap {
            indexed_frames,
            duration_secs,
        } => {
            return Err(CalibrationIoError::IncompatibleSegment {
                path: path.display().to_string(),
                reason: format!(
                    "variable frame timing or frame gap ({indexed_frames} indexed frames over {duration_secs:.3}s at {fps:.3} fps); constant frame rate is required for calibration alignment"
                ),
            });
        }
        ExactIndexCheck::Unavailable if require_verified_extent => {
            if !seekable {
                return Err(CalibrationIoError::IncompatibleSegment {
                    path: path.display().to_string(),
                    reason: "non-seekable segment without a verified frame index cannot establish chapter boundaries".into(),
                });
            }
            match verify_unindexed_cfr_packets(&mut ictx, video_index, video_tb, fps) {
                Ok(ExactIndexCheck::ExactCfr(n)) => (Some(n), Some(n as f64 / fps)),
                Ok(ExactIndexCheck::VfrGap {
                    indexed_frames,
                    duration_secs,
                }) => {
                    return Err(CalibrationIoError::IncompatibleSegment {
                        path: path.display().to_string(),
                        reason: format!(
                            "variable frame timing or frame gap ({indexed_frames} frames over {duration_secs:.3}s at {fps:.3} fps); constant frame rate is required for calibration alignment"
                        ),
                    });
                }
                Ok(ExactIndexCheck::Unavailable) => {
                    return Err(CalibrationIoError::IncompatibleSegment {
                        path: path.display().to_string(),
                        reason: "cannot verify segment frame count without a complete frame index"
                            .into(),
                    });
                }
                Err(reason) => {
                    return Err(CalibrationIoError::IncompatibleSegment {
                        path: path.display().to_string(),
                        reason,
                    });
                }
            }
        }
        ExactIndexCheck::Unavailable => {
            let adjusted_container = container_dur_secs.map(|d| {
                if is_matroska && has_video_start && video_start_secs > 0.0 && d > video_start_secs
                {
                    d - video_start_secs
                } else {
                    d
                }
            });
            let hint_dur_secs = stream_dur_secs.or(adjusted_container);
            let measured = if seekable {
                measure_seekable_video_duration(
                    &mut ictx,
                    video_index,
                    video_tb,
                    has_video_start,
                    video_start_secs,
                    hint_dur_secs,
                    fps,
                )
            } else {
                None
            };

            let effective_dur = measured.or(hint_dur_secs);

            match effective_dur {
                Some(d) => {
                    let n = (d * fps).round();
                    let count =
                        (n.is_finite() && n >= 1.0 && n < u64::MAX as f64).then_some(n as u64);
                    // Normalize verified CFR durations to `frames / fps` so quantized
                    // container time bases (e.g. 1 ms MKV ticks) do not drift from frame ordinals.
                    (count, count.map(|c| c as f64 / fps))
                }
                None => (None, None),
            }
        }
    };

    Ok(ProbedSegmentMeta {
        coded_size: (coded_w, coded_h),
        rotation,
        fps,
        fps_rational,
        frames,
        duration_secs,
    })
}

/// Probe a single-file or multi-segment [`FileInput`] for calibration-relevant metadata
/// without decoding video frames.
///
/// For chained recordings, validates that all segments share coded dimensions, rotation,
/// matching frame rates, constant-frame-rate timing, and verified positive extents.
pub fn probe_video(input: &FileInput) -> Result<VideoProbe, CalibrationIoError> {
    #[derive(Clone, Copy)]
    struct ProbeBaseline {
        coded_size: (u32, u32),
        rotation: i32,
        fps: f64,
        fps_rational: (u32, u32),
        min_rate: (u32, u32),
        max_rate: (u32, u32),
    }

    let is_chained = input.is_chained();
    let mut baseline: Option<ProbeBaseline> = None;
    let mut segments = Vec::with_capacity(input.len());
    let mut total_frames = 0u64;
    let mut total_secs = 0.0_f64;

    for (idx, path) in input.segments().iter().enumerate() {
        let meta = probe_single_segment(path, is_chained)?;
        let base = match baseline {
            None => {
                let b = ProbeBaseline {
                    coded_size: meta.coded_size,
                    rotation: meta.rotation,
                    fps: meta.fps,
                    fps_rational: meta.fps_rational,
                    min_rate: meta.fps_rational,
                    max_rate: meta.fps_rational,
                };
                baseline = Some(b);
                b
            }
            Some(mut b) => {
                if meta.coded_size != b.coded_size {
                    return Err(CalibrationIoError::IncompatibleSegment {
                        path: path.display().to_string(),
                        reason: format!(
                            "resolution {}x{} differs from first segment {}x{}",
                            meta.coded_size.0, meta.coded_size.1, b.coded_size.0, b.coded_size.1
                        ),
                    });
                }
                if meta.rotation != b.rotation {
                    return Err(CalibrationIoError::IncompatibleSegment {
                        path: path.display().to_string(),
                        reason: format!(
                            "rotation {} deg differs from first segment {} deg",
                            meta.rotation, b.rotation
                        ),
                    });
                }
                if compare_rates(meta.fps_rational, b.min_rate).is_lt() {
                    b.min_rate = meta.fps_rational;
                }
                if compare_rates(meta.fps_rational, b.max_rate).is_gt() {
                    b.max_rate = meta.fps_rational;
                }
                if !rates_within_1ppm(b.min_rate, b.max_rate) {
                    return Err(CalibrationIoError::IncompatibleSegment {
                        path: path.display().to_string(),
                        reason: format!(
                            "frame rate {:.4} fps differs from chain range {:.4}..{:.4} fps",
                            meta.fps,
                            f64::from(b.min_rate.0) / f64::from(b.min_rate.1),
                            f64::from(b.max_rate.0) / f64::from(b.max_rate.1),
                        ),
                    });
                }
                baseline = Some(b);
                b
            }
        };

        let (seg_frames, seg_dur) = match (meta.frames, meta.duration_secs) {
            (Some(n), Some(d)) => (n, d),
            (Some(n), None) => (n, n as f64 / meta.fps),
            (None, _) if !is_chained && idx == 0 => {
                let fallback_frames = (base.fps * 60.0).round().max(1.0) as u64;
                (fallback_frames, fallback_frames as f64 / base.fps)
            }
            (None, _) => {
                return Err(CalibrationIoError::IncompatibleSegment {
                    path: path.display().to_string(),
                    reason: "segment frame count and duration are unknown".into(),
                });
            }
        };

        let next_total = total_frames.checked_add(seg_frames).ok_or_else(|| {
            CalibrationIoError::IncompatibleSegment {
                path: path.display().to_string(),
                reason: "combined frame count overflows u64".into(),
            }
        })?;
        segments.push(SegmentProbe {
            path: path.clone(),
            start_frame: total_frames,
            frames: seg_frames,
            start_secs: total_secs,
            duration_secs: seg_dur,
        });
        total_frames = next_total;
        total_secs += seg_dur;
    }

    let base = baseline.ok_or_else(|| CalibrationIoError::IncompatibleSegment {
        path: String::new(),
        reason: "input contains no segments".into(),
    })?;
    let (width, height) = if matches!(base.rotation, 90 | 270) {
        (base.coded_size.1, base.coded_size.0)
    } else {
        base.coded_size
    };
    Ok(VideoProbe {
        width,
        height,
        fps: base.fps,
        fps_rational: base.fps_rational,
        total_frames,
        segments,
    })
}

/// Extract YUV420P frames at specific frame indices (falling back to single-pass
/// sequential decode on non-seekable streams).
pub fn extract_frames(
    video_path: &Path,
    frame_indices: &[u64],
) -> Result<Vec<Yuv420pFrame>, CalibrationIoError> {
    extract_selected(video_path, frame_indices, Ok, |_, _| {})
}

/// Extract tightly packed 8-bit luma frames, downscaling frames larger than `max_side`
/// via area averaging and invoking `on_frame(completed, total)` monotonically.
pub fn extract_luma_frames(
    video_path: &Path,
    frame_indices: &[u64],
    max_side: u32,
    on_frame: impl FnMut(usize, usize),
) -> Result<Vec<LumaImage>, CalibrationIoError> {
    if max_side < 64 {
        return Err(CalibrationIoError::InvalidMaxSide(max_side));
    }
    let mut scaler = LumaDownscaler::default();
    extract_selected(
        video_path,
        frame_indices,
        |yuv| scaler.scale(yuv, max_side),
        on_frame,
    )
}

fn scaled_luma_dimensions(width: u32, height: u32, max_side: u32) -> (u32, u32) {
    let largest = width.max(height);
    if largest <= max_side {
        return (width, height);
    }
    let (l64, m64) = (u64::from(largest), u64::from(max_side));
    (
        ((u64::from(width) * m64 + l64 / 2) / l64).max(1) as u32,
        ((u64::from(height) * m64 + l64 / 2) / l64).max(1) as u32,
    )
}

#[derive(Default)]
struct LumaDownscaler {
    key: Option<(u32, u32, u32, u32)>,
    ctx: Option<ffmpeg::software::scaling::Context>,
}

impl LumaDownscaler {
    fn scale(&mut self, yuv: Yuv420pFrame, max_side: u32) -> Result<LumaImage, CalibrationIoError> {
        let (sw, sh) = (yuv.width, yuv.height);
        let (dw, dh) = scaled_luma_dimensions(sw, sh, max_side);
        if (dw, dh) == (sw, sh) {
            return Ok(LumaImage {
                y: yuv.y,
                width: sw,
                height: sh,
                timestamp_us: yuv.timestamp_us,
            });
        }
        let key = (sw, sh, dw, dh);
        if self.key != Some(key) {
            self.ctx = Some(
                ffmpeg::software::scaling::Context::get(
                    ffmpeg::format::Pixel::GRAY8,
                    sw,
                    sh,
                    ffmpeg::format::Pixel::GRAY8,
                    dw,
                    dh,
                    ffmpeg::software::scaling::Flags::AREA,
                )
                .map_err(|e| {
                    DecodeError::ConversionError(format!(
                        "create luma scaler {sw}x{sh} -> {dw}x{dh}: {e}"
                    ))
                })?,
            );
            self.key = Some(key);
        }
        if yuv.y.len() < sw as usize * sh as usize {
            return Err(DecodeError::ConversionError(format!(
                "truncated luma plane: {} bytes for {sw}x{sh}",
                yuv.y.len()
            ))
            .into());
        }
        let mut src = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::GRAY8, sw, sh);
        let src_stride = src.stride(0);
        for row in 0..sh as usize {
            src.data_mut(0)[row * src_stride..row * src_stride + sw as usize]
                .copy_from_slice(&yuv.y[row * sw as usize..(row + 1) * sw as usize]);
        }
        let mut dst = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::GRAY8, dw, dh);
        self.ctx
            .as_mut()
            .unwrap()
            .run(&src, &mut dst)
            .map_err(|e| {
                DecodeError::ConversionError(format!("downscale luma {sw}x{sh} -> {dw}x{dh}: {e}"))
            })?;
        let dst_stride = dst.stride(0);
        let mut y = Vec::with_capacity(dw as usize * dh as usize);
        for row in 0..dh as usize {
            y.extend_from_slice(&dst.data(0)[row * dst_stride..row * dst_stride + dw as usize]);
        }
        Ok(LumaImage {
            y,
            width: dw,
            height: dh,
            timestamp_us: yuv.timestamp_us,
        })
    }
}

fn video_start_secs(decoder: &VideoDecoder) -> f64 {
    let Some(timing) = decoder.stream_timing() else {
        return 0.0;
    };
    if timing.start_pts == 0 {
        return 0.0;
    }
    for probe_secs in [1_000_000.0_f64, 1_000.0_f64, 1.0_f64] {
        if let Ok(ticks) = decoder.pts_for_secs(probe_secs)
            && ticks > 0
        {
            return timing.start_pts as f64 * (probe_secs / ticks as f64);
        }
    }
    0.0
}

fn rebase_frame_timestamp(
    yuv: &mut Yuv420pFrame,
    chapter_start_us: i64,
    stream_start_us: i64,
    rebase: bool,
) {
    if rebase {
        yuv.timestamp_us =
            chapter_start_us.saturating_add(yuv.timestamp_us.saturating_sub(stream_start_us));
    }
}

fn extract_selected<T: Clone>(
    video_path: &Path,
    frame_indices: &[u64],
    map_frame: impl FnMut(Yuv420pFrame) -> Result<T, CalibrationIoError>,
    mut on_frame: impl FnMut(usize, usize),
) -> Result<Vec<T>, CalibrationIoError> {
    validate_ffmpeg_path(video_path)?;
    if frame_indices.is_empty() {
        let decoder = VideoDecoder::open(video_path)?;
        decoder.fps().ok_or(CalibrationIoError::UnknownFrameRate)?;
        return Ok(Vec::new());
    }

    let total = frame_indices.len();
    let mut counts: HashMap<u64, usize> = HashMap::with_capacity(total);
    let mut unique: Vec<u64> = Vec::with_capacity(total);
    for &idx in frame_indices {
        let entry = counts.entry(idx).or_insert(0);
        if *entry == 0 {
            unique.push(idx);
        }
        *entry += 1;
    }
    unique.sort_unstable();

    let mut completed = 0usize;
    let decoded = extract_selected_unique(video_path, &unique, 0, false, map_frame, |idx| {
        let uses = counts.get(&idx).copied().unwrap_or(1);
        for _ in 0..uses {
            completed = (completed + 1).min(total);
            on_frame(completed, total);
        }
    })?;

    let mut by_index: HashMap<u64, T> = unique.into_iter().zip(decoded).collect();
    let mut frames = Vec::with_capacity(total);
    for &idx in frame_indices {
        let rem = counts.get_mut(&idx).expect("counted above");
        *rem -= 1;
        let frame = if *rem == 0 {
            by_index.remove(&idx)
        } else {
            by_index.get(&idx).cloned()
        }
        .ok_or(CalibrationIoError::FrameUnavailable(idx))?;
        frames.push(frame);
    }
    Ok(frames)
}

/// Extract frames at strictly sorted, deduplicated local indices from a single segment file.
fn extract_selected_unique<T: Clone>(
    video_path: &Path,
    sorted_unique_indices: &[u64],
    chapter_start_us: i64,
    rebase_timestamps: bool,
    mut map_frame: impl FnMut(Yuv420pFrame) -> Result<T, CalibrationIoError>,
    mut on_unique_frame: impl FnMut(u64),
) -> Result<Vec<T>, CalibrationIoError> {
    validate_ffmpeg_path(video_path)?;
    let mut decoder = VideoDecoder::open(video_path)?;
    let fps = decoder.fps().ok_or(CalibrationIoError::UnknownFrameRate)?;
    if sorted_unique_indices.is_empty() {
        return Ok(Vec::new());
    }
    let timing = decoder.stream_timing();
    let stream_start_secs = video_start_secs(&decoder);
    let stream_start_us = (stream_start_secs * 1_000_000.0).round() as i64;

    if !decoder.is_seekable() {
        log::info!(
            "Calibration frame extraction: {} is not seekable; stepping sequentially",
            video_path.display()
        );
        return extract_frames_sequential(
            &mut decoder,
            fps,
            sorted_unique_indices,
            stream_start_secs,
            stream_start_us,
            chapter_start_us,
            rebase_timestamps,
            None,
            &mut map_frame,
            &mut on_unique_frame,
        );
    }

    let mut frames = Vec::with_capacity(sorted_unique_indices.len());
    let half_frame = 0.5 / fps;

    for (pos, &target_idx) in sorted_unique_indices.iter().enumerate() {
        let target_secs = stream_start_secs + target_idx as f64 / fps;
        let attempted_seek = !(pos == 0 && target_idx == 0);
        let seek_res = if !attempted_seek {
            Ok(())
        } else if let Some(t) = timing {
            match decoder.frame_pts_for_timing(target_idx, t) {
                Some(pts) => decoder.seek_pts(pts),
                None => decoder
                    .pts_for_secs(target_secs)
                    .and_then(|pts| decoder.seek_pts(pts)),
            }
        } else {
            decoder
                .pts_for_secs(target_secs)
                .and_then(|pts| decoder.seek_pts(pts))
        };

        let mut hit_non_seekable = false;
        let mut missing_pts = false;
        let mut initial_ptsless_frame: Option<Yuv420pFrame> = None;
        let mut selected = None;
        let mut first_post_seek_secs: Option<f64> = None;
        match seek_res {
            Ok(()) => loop {
                match decoder.next_frame() {
                    Ok(Some(mut yuv)) => {
                        if decoder.decoded_pts().is_none() {
                            missing_pts = true;
                            if !attempted_seek && first_post_seek_secs.is_none() {
                                initial_ptsless_frame = Some(yuv);
                            }
                            break;
                        }
                        let t = yuv.timestamp_us as f64 / 1_000_000.0;
                        first_post_seek_secs.get_or_insert(t);
                        if t >= target_secs - half_frame {
                            if t <= target_secs + half_frame {
                                rebase_frame_timestamp(
                                    &mut yuv,
                                    chapter_start_us,
                                    stream_start_us,
                                    rebase_timestamps,
                                );
                                selected = Some(map_frame(yuv)?);
                            }
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(err) if err.is_non_seekable() => {
                        hit_non_seekable = true;
                        break;
                    }
                    Err(err) => return Err(err.into()),
                }
            },
            Err(err) if err.is_non_seekable() => hit_non_seekable = true,
            Err(err) => return Err(err.into()),
        }

        if let Some(first_frame) = initial_ptsless_frame {
            // Decoded picture 0 from segment start without native PTS (e.g. AVI with or
            // without B-frames): continue sequentially by decoded presentation ordinal so
            // B-frame reorder delay never shifts frame selection relative to `FileSource`.
            let tail = extract_frames_sequential(
                &mut decoder,
                fps,
                &sorted_unique_indices[pos..],
                stream_start_secs,
                stream_start_us,
                chapter_start_us,
                rebase_timestamps,
                Some((first_frame, false)),
                &mut map_frame,
                &mut on_unique_frame,
            )?;
            frames.extend(tail);
            return Ok(frames);
        }

        // Handle runtime non-seekable streams (e.g. GVFS ESPIPE), PTS-less streams where
        // post-seek frames lack native PTS (e.g. AVI with or without B-frames), seek
        // overshoot or final-GOP EOF seeks (e.g. MPEG-TS byte-bisection landing past the
        // target frame or at EOF), or Matroska ignoring a failed backward avio_seek.
        let seek_missed = attempted_seek
            && selected.is_none()
            && first_post_seek_secs.is_none_or(|landed| landed > target_secs + half_frame);
        if hit_non_seekable || missing_pts || seek_missed {
            drop(decoder);
            let mut fresh = VideoDecoder::open(video_path)?;
            let tail = extract_frames_sequential(
                &mut fresh,
                fps,
                &sorted_unique_indices[pos..],
                stream_start_secs,
                stream_start_us,
                chapter_start_us,
                rebase_timestamps,
                None,
                &mut map_frame,
                &mut on_unique_frame,
            )?;
            frames.extend(tail);
            return Ok(frames);
        }

        frames.push(selected.ok_or(CalibrationIoError::FrameUnavailable(target_idx))?);
        on_unique_frame(target_idx);
    }

    Ok(frames)
}

#[allow(clippy::too_many_arguments)]
fn extract_frames_sequential<T: Clone>(
    decoder: &mut VideoDecoder,
    fps: f64,
    sorted_unique_indices: &[u64],
    stream_start_secs: f64,
    stream_start_us: i64,
    chapter_start_us: i64,
    rebase_timestamps: bool,
    initial_frame: Option<(Yuv420pFrame, bool)>,
    map_frame: &mut impl FnMut(Yuv420pFrame) -> Result<T, CalibrationIoError>,
    on_unique_frame: &mut impl FnMut(u64),
) -> Result<Vec<T>, CalibrationIoError> {
    let half_frame = 0.5 / fps;
    let mut found: Vec<Option<T>> = vec![None; sorted_unique_indices.len()];
    let mut next_target = 0usize;
    let mut ordinal = 0u64;
    let mut pending = initial_frame;
    let mut pts_less_mode = false;

    while next_target < sorted_unique_indices.len() {
        let (mut yuv, has_pts) = match pending.take() {
            Some(first) => first,
            None => match decoder.next_frame()? {
                Some(frame) => (frame, decoder.decoded_pts().is_some()),
                None => break,
            },
        };
        let frame_ordinal = ordinal;
        ordinal = ordinal.saturating_add(1);

        if !has_pts {
            pts_less_mode = true;
        }
        if pts_less_mode {
            while next_target < sorted_unique_indices.len()
                && frame_ordinal > sorted_unique_indices[next_target]
            {
                next_target += 1;
            }
            if next_target < sorted_unique_indices.len()
                && frame_ordinal == sorted_unique_indices[next_target]
            {
                let offset_us = (frame_ordinal as f64 / fps * 1_000_000.0).round() as i64;
                yuv.timestamp_us = stream_start_us.saturating_add(offset_us);
                rebase_frame_timestamp(
                    &mut yuv,
                    chapter_start_us,
                    stream_start_us,
                    rebase_timestamps,
                );
                found[next_target] = Some(map_frame(yuv)?);
                on_unique_frame(sorted_unique_indices[next_target]);
                next_target += 1;
            }
            continue;
        }

        let frame_time = yuv.timestamp_us as f64 / 1_000_000.0;
        while next_target < sorted_unique_indices.len()
            && frame_time
                > stream_start_secs + sorted_unique_indices[next_target] as f64 / fps + half_frame
        {
            next_target += 1;
        }
        let mut mapped: Option<T> = None;
        while next_target < sorted_unique_indices.len() {
            let target_secs = stream_start_secs + sorted_unique_indices[next_target] as f64 / fps;
            if frame_time < target_secs - half_frame {
                break;
            }
            if frame_time <= target_secs + half_frame {
                if mapped.is_none() {
                    rebase_frame_timestamp(
                        &mut yuv,
                        chapter_start_us,
                        stream_start_us,
                        rebase_timestamps,
                    );
                    mapped = Some(map_frame(yuv.clone())?);
                }
                found[next_target] = mapped.clone();
                on_unique_frame(sorted_unique_indices[next_target]);
            }
            next_target += 1;
        }
    }

    sorted_unique_indices
        .iter()
        .copied()
        .zip(found)
        .map(|(idx, frame)| frame.ok_or(CalibrationIoError::FrameUnavailable(idx)))
        .collect()
}

const FORBIDDEN_PATH_PREFIXES: &[&str] = &["http://", "https://", "concat:", "pipe:", "data:"];

/// Decoded mono PCM audio window anchored to the video stream's timeline.
#[derive(Debug, Clone)]
pub struct AudioWindow {
    /// Mono 16-bit signed PCM samples at the requested sample rate.
    pub samples: Vec<i16>,
    /// Presentation timestamp of `samples[0]` relative to video frame 0 (`audio_pts - video_start_pts`).
    pub start_secs: f64,
}

fn stream_start_secs(stream: &ffmpeg::Stream<'_>) -> f64 {
    let (start, tb) = (stream.start_time(), stream.time_base());
    if start == ffmpeg::ffi::AV_NOPTS_VALUE || tb.0 <= 0 || tb.1 <= 0 {
        0.0
    } else {
        start as f64 * f64::from(tb)
    }
}

fn is_audio_seek_fallback_error(error: ffmpeg::Error, pb_seekable: bool) -> bool {
    is_non_seekable_seek_error(error, pb_seekable)
        || matches!(
            error,
            ffmpeg::Error::InvalidData
                | ffmpeg::Error::Unknown
                | ffmpeg::Error::Other {
                    errno: ffmpeg::error::EINVAL,
                }
        )
}

enum AudioWindowAttempt {
    Window(AudioWindow),
    RetrySequential(String),
}

struct AudioCollector {
    video_start_secs: f64,
    audio_start_secs: f64,
    audio_tb: ffmpeg::Rational,
    start_secs: f64,
    duration_secs: f64,
    window_end_pts: f64,
    sample_rate: u32,
    sr_f64: f64,
    max_samples: usize,
    samples: Vec<i16>,
    actual_start_secs: Option<f64>,
    resampler: Option<ffmpeg::software::resampling::Context>,
    cursor_pts_secs: Option<f64>,
    expected_input_pts_secs: Option<f64>,
    first_input_pts_secs: Option<f64>,
}

impl AudioCollector {
    fn new(
        video_start_secs: f64,
        audio_start_secs: f64,
        audio_tb: ffmpeg::Rational,
        start_secs: f64,
        duration_secs: f64,
        sample_rate: u32,
    ) -> Self {
        let sr_f64 = f64::from(sample_rate);
        let max_samples = ((duration_secs * sr_f64).ceil() as usize).max(1);
        Self {
            video_start_secs,
            audio_start_secs,
            audio_tb,
            start_secs,
            duration_secs,
            window_end_pts: video_start_secs + start_secs + duration_secs,
            sample_rate,
            sr_f64,
            max_samples,
            samples: Vec::with_capacity(max_samples.min(1_048_576)),
            actual_start_secs: None,
            resampler: None,
            cursor_pts_secs: None,
            expected_input_pts_secs: None,
            first_input_pts_secs: None,
        }
    }

    fn new_output_frame(&self, nb_samples: usize) -> ffmpeg::frame::Audio {
        let mut frame = ffmpeg::frame::Audio::new(
            Sample::I16(SampleType::Packed),
            nb_samples.max(1),
            ffmpeg::ChannelLayout::MONO,
        );
        frame.set_rate(self.sample_rate);
        frame
    }

    fn append(&mut self, chunk: &[i16]) -> bool {
        if chunk.is_empty() {
            return false;
        }
        let cursor = self.cursor_pts_secs.get_or_insert(self.audio_start_secs);
        let chunk_start = *cursor - self.video_start_secs;
        let chunk_end = chunk_start + chunk.len() as f64 / self.sr_f64;
        *cursor += chunk.len() as f64 / self.sr_f64;

        if chunk_end <= self.start_secs {
            return false;
        }
        let skip = if chunk_start < self.start_secs {
            ((self.start_secs - chunk_start) * self.sr_f64)
                .ceil()
                .max(0.0) as usize
        } else {
            0
        };
        if skip >= chunk.len() {
            return false;
        }
        let first_video = chunk_start + skip as f64 / self.sr_f64;
        if first_video >= self.start_secs + self.duration_secs {
            return true;
        }
        let by_time = (((self.start_secs + self.duration_secs) - first_video) * self.sr_f64)
            .ceil()
            .max(0.0) as usize;
        let take = (chunk.len() - skip)
            .min(by_time)
            .min(self.max_samples.saturating_sub(self.samples.len()));
        if take > 0 {
            self.actual_start_secs.get_or_insert(first_video);
            self.samples.extend_from_slice(&chunk[skip..skip + take]);
        }
        self.samples.len() >= self.max_samples || chunk_end >= self.start_secs + self.duration_secs
    }

    fn flush_resampler(&mut self) -> Result<bool, CalibrationIoError> {
        if self.resampler.is_none() || self.cursor_pts_secs.is_none() {
            return Ok(false);
        }
        loop {
            let cap = self
                .resampler
                .as_ref()
                .unwrap()
                .delay()
                .map_or(0, |d| d.output.max(0) as usize)
                .max(256);
            let mut tail = self.new_output_frame(cap);
            let delay = self
                .resampler
                .as_mut()
                .unwrap()
                .flush(&mut tail)
                .map_err(|e| {
                    CalibrationIoError::AudioExtraction(format!("drain audio resampler: {e}"))
                })?;
            let n = tail.samples();
            if n == 0 {
                break;
            }
            if self.append(&tail.plane::<i16>(0)[..n]) {
                return Ok(true);
            }
            if delay.is_none() {
                break;
            }
        }
        Ok(false)
    }

    fn process(&mut self, decoded: &mut ffmpeg::frame::Audio) -> Result<bool, CalibrationIoError> {
        const GAP_TOLERANCE_SECS: f64 = 0.020;
        let src_rate = decoded.rate();
        if src_rate == 0 || decoded.samples() == 0 {
            return Ok(false);
        }
        let frame_dur = decoded.samples() as f64 / f64::from(src_rate);
        let src_layout = if decoded.channel_layout().is_empty() {
            let fallback = ffmpeg::ChannelLayout::default(decoded.channels() as i32);
            decoded.set_channel_layout(fallback);
            fallback
        } else {
            decoded.channel_layout()
        };
        let frame_pts = decoded
            .pts()
            .or_else(|| decoded.timestamp())
            .filter(|&p| {
                p != ffmpeg::ffi::AV_NOPTS_VALUE && self.audio_tb.0 > 0 && self.audio_tb.1 > 0
            })
            .map(|p| p as f64 * f64::from(self.audio_tb));
        if let Some(pts) = frame_pts {
            self.first_input_pts_secs.get_or_insert(pts);
        }

        let mut overlap_trim = 0usize;
        match (self.expected_input_pts_secs, frame_pts) {
            (None, Some(pts)) => {
                self.expected_input_pts_secs = Some(pts);
                self.cursor_pts_secs = Some(pts);
            }
            (None, None) => {
                self.expected_input_pts_secs = Some(self.audio_start_secs);
                self.cursor_pts_secs = Some(self.audio_start_secs);
            }
            (Some(expected), Some(pts)) if pts - expected > GAP_TOLERANCE_SECS => {
                if self.flush_resampler()? {
                    return Ok(true);
                }
                self.resampler = None;
                let cur = self.cursor_pts_secs.unwrap_or(expected);
                if pts > cur {
                    if self.samples.is_empty() {
                        self.cursor_pts_secs = Some(pts);
                    } else {
                        const ZEROS: [i16; 4096] = [0; 4096];
                        let mut rem = ((pts - cur) * self.sr_f64).round().max(0.0) as usize;
                        while rem > 0 {
                            let n = rem.min(ZEROS.len());
                            if self.append(&ZEROS[..n]) {
                                return Ok(true);
                            }
                            rem -= n;
                        }
                    }
                }
                self.expected_input_pts_secs = Some(pts);
            }
            (Some(expected), Some(pts)) if expected - pts > GAP_TOLERANCE_SECS => {
                if pts + frame_dur <= expected + 1e-6 {
                    return Ok(false);
                }
                if self.flush_resampler()? {
                    return Ok(true);
                }
                self.resampler = None;
                let cur = self.cursor_pts_secs.unwrap_or(expected);
                overlap_trim = ((cur - pts).max(0.0) * self.sr_f64).round() as usize;
                self.expected_input_pts_secs = Some(pts);
            }
            (Some(_), _) => {}
        }

        let need_new = self.resampler.as_ref().is_none_or(|swr| {
            swr.input().format != decoded.format()
                || swr.input().channel_layout != src_layout
                || swr.input().rate != src_rate
        });
        if need_new {
            if self.resampler.is_some() && self.flush_resampler()? {
                return Ok(true);
            }
            self.resampler = Some(
                ffmpeg::software::resampling::Context::get(
                    decoded.format(),
                    src_layout,
                    src_rate,
                    Sample::I16(SampleType::Packed),
                    ffmpeg::ChannelLayout::MONO,
                    self.sample_rate,
                )
                .map_err(|e| {
                    CalibrationIoError::AudioExtraction(format!("init audio resampler: {e}"))
                })?,
            );
        }

        let queued = self
            .resampler
            .as_ref()
            .unwrap()
            .delay()
            .map_or(0, |d| d.output.max(0) as usize);
        let scaled = ((decoded.samples() as u64) * u64::from(self.sample_rate))
            .div_ceil(u64::from(src_rate)) as usize;
        let mut out = self.new_output_frame(queued.saturating_add(scaled).saturating_add(64));
        let mut delay = self
            .resampler
            .as_mut()
            .unwrap()
            .run(decoded, &mut out)
            .map_err(|e| {
                CalibrationIoError::AudioExtraction(format!("resample audio frame: {e}"))
            })?;
        self.expected_input_pts_secs = Some(
            self.expected_input_pts_secs
                .unwrap_or(self.audio_start_secs)
                + frame_dur,
        );

        let n = out.samples();
        if n > 0 {
            let pcm = &out.plane::<i16>(0)[..n];
            let trim = overlap_trim.min(pcm.len());
            overlap_trim -= trim;
            if self.append(&pcm[trim..]) {
                return Ok(true);
            }
        }
        while delay.is_some_and(|d| d.output >= self.sample_rate as i64 / 20) {
            let cap = delay.map_or(256, |d| d.output.max(256) as usize);
            let mut extra = self.new_output_frame(cap);
            delay = self
                .resampler
                .as_mut()
                .unwrap()
                .flush(&mut extra)
                .map_err(|e| {
                    CalibrationIoError::AudioExtraction(format!("drain audio resampler: {e}"))
                })?;
            let en = extra.samples();
            if en == 0 {
                break;
            }
            let pcm = &extra.plane::<i16>(0)[..en];
            let trim = overlap_trim.min(pcm.len());
            overlap_trim -= trim;
            if self.append(&pcm[trim..]) {
                return Ok(true);
            }
        }
        Ok(self.cursor_pts_secs.unwrap_or(self.audio_start_secs) >= self.window_end_pts)
    }
}

fn validate_audio_window_args(
    start_secs: f64,
    duration_secs: f64,
    sample_rate: u32,
) -> Result<(), CalibrationIoError> {
    if !start_secs.is_finite()
        || start_secs < 0.0
        || !duration_secs.is_finite()
        || duration_secs <= 0.0
        || sample_rate == 0
    {
        return Err(CalibrationIoError::AudioExtraction(
            "invalid audio extraction window or sample rate".into(),
        ));
    }
    Ok(())
}

fn extract_audio_window_local(
    video_path: &Path,
    start_secs: f64,
    duration_secs: f64,
    sample_rate: u32,
) -> Result<AudioWindow, CalibrationIoError> {
    if !start_secs.is_finite()
        || !duration_secs.is_finite()
        || duration_secs <= 0.0
        || sample_rate == 0
    {
        return Err(CalibrationIoError::AudioExtraction(
            "invalid audio extraction window or sample rate".into(),
        ));
    }
    let path_str = video_path
        .to_str()
        .ok_or_else(|| CalibrationIoError::AudioExtraction("non-UTF8 path".into()))?;
    if path_str.contains('\0') {
        return Err(CalibrationIoError::AudioExtraction(
            "path contains NUL byte".into(),
        ));
    }
    let lower = path_str.to_ascii_lowercase();
    for prefix in FORBIDDEN_PATH_PREFIXES {
        if lower.starts_with(prefix) {
            return Err(CalibrationIoError::AudioExtraction(format!(
                "path must be a local file, got forbidden prefix '{prefix}'"
            )));
        }
    }
    crate::init();
    let label = video_path.display().to_string();
    extract_audio_window_from_opener(
        &label,
        || {
            ffmpeg::format::input(video_path)
                .map_err(|e| CalibrationIoError::AudioExtraction(format!("open input: {e}")))
        },
        start_secs,
        duration_secs,
        sample_rate,
    )
}

/// Extract a mono PCM audio window covering video-timeline `[start_secs, start_secs + duration_secs)`
/// at `sample_rate` Hz, with non-seekable / GVFS `ESPIPE` sequential fallback.
pub fn extract_audio_window(
    video_path: &Path,
    start_secs: f64,
    duration_secs: f64,
    sample_rate: u32,
) -> Result<AudioWindow, CalibrationIoError> {
    validate_audio_window_args(start_secs, duration_secs, sample_rate)?;
    extract_audio_window_local(video_path, start_secs, duration_secs, sample_rate)
}

fn extract_audio_window_from_opener<F>(
    source_label: &str,
    mut open_input: F,
    start_secs: f64,
    duration_secs: f64,
    sample_rate: u32,
) -> Result<AudioWindow, CalibrationIoError>
where
    F: FnMut() -> Result<ffmpeg::format::context::Input, CalibrationIoError>,
{
    match extract_audio_window_attempt(
        open_input()?,
        source_label,
        start_secs,
        duration_secs,
        sample_rate,
        true,
    )? {
        AudioWindowAttempt::Window(w) => Ok(w),
        AudioWindowAttempt::RetrySequential(reason) => {
            log::info!(
                "Calibration audio extraction: seek on {source_label} failed ({reason}); reopening sequentially"
            );
            match extract_audio_window_attempt(
                open_input()?,
                source_label,
                start_secs,
                duration_secs,
                sample_rate,
                false,
            )? {
                AudioWindowAttempt::Window(w) => Ok(w),
                AudioWindowAttempt::RetrySequential(err) => {
                    Err(CalibrationIoError::AudioExtraction(format!(
                        "sequential audio decode failed for {source_label}: {err}"
                    )))
                }
            }
        }
    }
}

fn extract_audio_window_attempt(
    mut ictx: ffmpeg::format::context::Input,
    source_label: &str,
    start_secs: f64,
    duration_secs: f64,
    sample_rate: u32,
    allow_seek: bool,
) -> Result<AudioWindowAttempt, CalibrationIoError> {
    let video_start_secs = ictx
        .streams()
        .best(ffmpeg::media::Type::Video)
        .map(|s| stream_start_secs(&s))
        .unwrap_or(0.0);
    let (audio_index, audio_tb, audio_start_opt, codec_params) = {
        let stream = ictx
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .ok_or_else(|| CalibrationIoError::NoAudio(source_label.to_owned()))?;
        let tb = stream.time_base();
        let start = stream.start_time();
        let start_opt = (start != ffi::AV_NOPTS_VALUE && tb.0 > 0 && tb.1 > 0)
            .then(|| start as f64 * f64::from(tb));
        (stream.index(), tb, start_opt, stream.parameters())
    };
    let audio_start_secs = audio_start_opt.unwrap_or(0.0);
    let mut decoder = ffmpeg::codec::context::Context::from_parameters(codec_params)
        .and_then(|ctx| ctx.decoder().audio())
        .map_err(|e| CalibrationIoError::AudioExtraction(format!("open audio decoder: {e}")))?;

    const SEEK_PREROLL_SECS: f64 = 0.25;
    let target_pts_secs = video_start_secs + start_secs;
    let seek_secs = target_pts_secs - SEEK_PREROLL_SECS;
    let origin_secs = audio_start_opt.map_or(video_start_secs, |a| a.min(video_start_secs));
    let mut attempted_seek = false;
    if allow_seek && start_secs > SEEK_PREROLL_SECS && seek_secs > origin_secs {
        let pb_seekable = is_input_seekable(&ictx);
        if pb_seekable {
            let seek_ts_f = (seek_secs * f64::from(ffmpeg::ffi::AV_TIME_BASE)).round();
            if seek_ts_f.is_finite() && seek_ts_f > i64::MIN as f64 && seek_ts_f < i64::MAX as f64 {
                let seek_ts = seek_ts_f as i64;
                match ictx.seek(seek_ts, ..seek_ts) {
                    Ok(()) => attempted_seek = true,
                    Err(err) if is_audio_seek_fallback_error(err, pb_seekable) => {
                        return Ok(AudioWindowAttempt::RetrySequential(err.to_string()));
                    }
                    Err(err) => {
                        return Err(CalibrationIoError::AudioExtraction(format!(
                            "seek audio to {seek_secs:.2}s in {source_label}: {err}"
                        )));
                    }
                }
            }
        }
    }

    let mut collector = AudioCollector::new(
        video_start_secs,
        audio_start_secs,
        audio_tb,
        start_secs,
        duration_secs,
        sample_rate,
    );
    let expected_seek_start = audio_start_opt.map_or(target_pts_secs, |a| target_pts_secs.max(a));
    let mut checked_seek_landing = false;
    let mut decoded = ffmpeg::frame::Audio::empty();
    let mut done = false;
    let mut consecutive_invalid = 0usize;

    loop {
        let mut packet = ffmpeg::Packet::empty();
        match packet.read(&mut ictx) {
            Ok(()) => {
                consecutive_invalid = 0;
                if packet.stream() != audio_index || decoder.send_packet(&packet).is_err() {
                    continue;
                }
                while decoder.receive_frame(&mut decoded).is_ok() {
                    let reached_end = collector.process(&mut decoded)?;
                    if attempted_seek
                        && !checked_seek_landing
                        && let Some(first_pts) = collector.first_input_pts_secs
                    {
                        checked_seek_landing = true;
                        if first_pts > expected_seek_start + 0.5 / collector.sr_f64 {
                            return Ok(AudioWindowAttempt::RetrySequential(format!(
                                "post-seek audio landed at {first_pts:.3}s past target {expected_seek_start:.3}s"
                            )));
                        }
                    }
                    if reached_end {
                        done = true;
                        break;
                    }
                }
                if done {
                    break;
                }
            }
            Err(ffmpeg::Error::Eof) => break,
            Err(ffmpeg::Error::InvalidData) => {
                let pb_seekable = is_input_seekable(&ictx);
                if let Some(io_err) = avio_error(&ictx) {
                    if attempted_seek
                        && collector.samples.is_empty()
                        && is_audio_seek_fallback_error(io_err, pb_seekable)
                    {
                        return Ok(AudioWindowAttempt::RetrySequential(io_err.to_string()));
                    }
                    return Err(CalibrationIoError::AudioExtraction(format!(
                        "read audio packet from {source_label}: {io_err}"
                    )));
                }
                if attempted_seek && collector.samples.is_empty() {
                    return Ok(AudioWindowAttempt::RetrySequential(
                        "post-seek packet read returned invalid data".into(),
                    ));
                }
                consecutive_invalid += 1;
                if consecutive_invalid >= 64 {
                    return Err(CalibrationIoError::AudioExtraction(format!(
                        "read audio packet from {source_label}: repeated invalid data"
                    )));
                }
            }
            Err(err)
                if attempted_seek
                    && collector.samples.is_empty()
                    && is_audio_seek_fallback_error(err, is_input_seekable(&ictx)) =>
            {
                return Ok(AudioWindowAttempt::RetrySequential(err.to_string()));
            }
            Err(err) => {
                return Err(CalibrationIoError::AudioExtraction(format!(
                    "read audio packet from {source_label}: {err}"
                )));
            }
        }
    }

    if !done && let Some(io_err) = avio_error(&ictx) {
        if attempted_seek
            && collector.samples.is_empty()
            && is_audio_seek_fallback_error(io_err, is_input_seekable(&ictx))
        {
            return Ok(AudioWindowAttempt::RetrySequential(io_err.to_string()));
        }
        return Err(CalibrationIoError::AudioExtraction(format!(
            "read audio stream from {source_label}: {io_err}"
        )));
    }

    if !done {
        let _ = decoder.send_eof();
        while decoder.receive_frame(&mut decoded).is_ok() {
            if collector.process(&mut decoded)? {
                done = true;
                break;
            }
        }
        if !done {
            let _ = collector.flush_resampler()?;
        }
    }

    if collector.samples.is_empty() {
        if attempted_seek {
            return Ok(AudioWindowAttempt::RetrySequential(
                "post-seek audio produced no samples in target window".into(),
            ));
        }
        return Err(CalibrationIoError::NoAudio(source_label.to_owned()));
    }
    Ok(AudioWindowAttempt::Window(AudioWindow {
        samples: collector.samples,
        start_secs: collector.actual_start_secs.unwrap_or(start_secs),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg::decoder::tests::open_fake_gvfs_input;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    fn write_av_clip(path: &Path, duration_secs: usize) {
        crate::init();
        let mut octx = ffmpeg::format::output(path).unwrap();
        let gh = octx
            .format()
            .flags()
            .contains(ffmpeg::format::Flags::GLOBAL_HEADER);
        let is_mp4 = path.extension().and_then(|e| e.to_str()) == Some("mp4");

        let vc = ffmpeg::encoder::find(ffmpeg::codec::Id::MJPEG).unwrap();
        let mut vs = octx.add_stream(vc).unwrap();
        let mut ve = ffmpeg::codec::context::Context::new_with_codec(vc)
            .encoder()
            .video()
            .unwrap();
        ve.set_width(256);
        ve.set_height(256);
        ve.set_format(ffmpeg::format::Pixel::YUVJ420P);
        ve.set_time_base((1, 30));
        ve.set_frame_rate(Some((30, 1)));
        if gh {
            ve.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
        }
        let mut ve = ve.open_as(vc).unwrap();
        vs.set_parameters(&ve);
        let v_idx = vs.index();

        let (ac_id, a_fmt) = if is_mp4 {
            (ffmpeg::codec::Id::AAC, Sample::F32(SampleType::Planar))
        } else {
            (
                ffmpeg::codec::Id::PCM_S16LE,
                Sample::I16(SampleType::Packed),
            )
        };
        let ac = ffmpeg::encoder::find(ac_id).unwrap();
        let mut ast = octx.add_stream(ac).unwrap();
        ast.set_time_base((1, 16000));
        let mut ae = ffmpeg::codec::context::Context::new_with_codec(ac)
            .encoder()
            .audio()
            .unwrap();
        ae.set_rate(16000);
        ae.set_channel_layout(ffmpeg::ChannelLayout::MONO);
        ae.set_format(a_fmt);
        ae.set_time_base((1, 16000));
        if gh {
            ae.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
        }
        let mut ae = ae.open_as(ac).unwrap();
        ast.set_parameters(&ae);
        let a_idx = ast.index();

        let mut opts = ffmpeg::Dictionary::new();
        if is_mp4 {
            opts.set("movflags", "faststart");
        }
        octx.write_header_with(opts).unwrap();
        let (v_tb, a_tb) = (
            octx.stream(v_idx).unwrap().time_base(),
            octx.stream(a_idx).unwrap().time_base(),
        );

        let drain_v = |ve: &mut ffmpeg::encoder::video::Encoder,
                       out: &mut ffmpeg::format::context::Output| {
            let mut pkt = ffmpeg::Packet::empty();
            while ve.receive_packet(&mut pkt).is_ok() {
                pkt.set_stream(v_idx);
                pkt.rescale_ts((1, 30), v_tb);
                pkt.write_interleaved(out).unwrap();
            }
        };
        let drain_a = |ae: &mut ffmpeg::encoder::audio::Encoder,
                       out: &mut ffmpeg::format::context::Output| {
            let mut pkt = ffmpeg::Packet::empty();
            while ae.receive_packet(&mut pkt).is_ok() {
                pkt.set_stream(a_idx);
                pkt.rescale_ts((1, 16000), a_tb);
                pkt.write_interleaved(out).unwrap();
            }
        };

        for i in 0..(duration_secs * 30) {
            let mut f = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUVJ420P, 256, 256);
            let stride = f.stride(0);
            let mut rng = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for r in 0..256 {
                for b in &mut f.data_mut(0)[r * stride..r * stride + 256] {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *b = ((rng >> 56) as u8).clamp(16, 235);
                }
            }
            f.data_mut(1).fill(128);
            f.data_mut(2).fill(128);
            f.set_pts(Some(i as i64));
            ve.send_frame(&f).unwrap();
            drain_v(&mut ve, &mut octx);
        }
        ve.send_eof().unwrap();
        drain_v(&mut ve, &mut octx);

        let (total, chunk) = (
            duration_secs * 16_000,
            if is_mp4 {
                (ae.frame_size() as usize).max(1024)
            } else {
                1600
            },
        );
        let (mut seed, mut sent) = (42_424_u32, 0usize);
        while sent < total {
            let n = chunk.min(total - sent);
            let mut f = ffmpeg::frame::Audio::new(a_fmt, n, ffmpeg::ChannelLayout::MONO);
            f.set_rate(16_000);
            f.set_pts(Some(sent as i64));
            for i in 0..n {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let s = (seed >> 16) as i16;
                if is_mp4 {
                    f.plane_mut::<f32>(0)[i] = f32::from(s) / 32768.0;
                } else {
                    f.plane_mut::<i16>(0)[i] = s;
                }
            }
            ae.send_frame(&f).unwrap();
            drain_a(&mut ae, &mut octx);
            sent += n;
        }
        ae.send_eof().unwrap();
        drain_a(&mut ae, &mut octx);
        octx.write_trailer().unwrap();
    }

    #[test]
    fn audio_seek_fallback_classification_and_gvfs_espipe_recovery() {
        for errno in [
            ffmpeg::error::ESPIPE,
            ffmpeg::error::EOPNOTSUPP,
            ffmpeg::error::ENOTSUP,
            ffmpeg::error::ENOSYS,
            ffmpeg::error::EINVAL,
        ] {
            let err = ffmpeg::Error::Other { errno };
            assert!(
                is_audio_seek_fallback_error(err, true) && is_audio_seek_fallback_error(err, false)
            );
        }
        assert!(is_audio_seek_fallback_error(
            ffmpeg::Error::InvalidData,
            true
        ));
        assert!(is_audio_seek_fallback_error(ffmpeg::Error::Unknown, true));
        assert!(is_audio_seek_fallback_error(ffmpeg::Error::Eof, false));
        assert!(!is_audio_seek_fallback_error(ffmpeg::Error::Eof, true));
        for errno in [
            ffmpeg::error::EIO,
            ffmpeg::error::ENOENT,
            ffmpeg::error::EACCES,
        ] {
            assert!(!is_audio_seek_fallback_error(
                ffmpeg::Error::Other { errno },
                true
            ));
        }

        let dir = tempfile::tempdir().unwrap();
        for ext in ["avi", "mkv", "mp4"] {
            let clip = dir.path().join(format!("gvfs.{ext}"));
            write_av_clip(&clip, 5);
            let reference = extract_audio_window(&clip, 2.0, 2.0, 16_000).unwrap();
            assert_eq!(reference.samples.len(), 32_000);
            let bytes = std::fs::read(&clip).unwrap();
            let label = clip.display().to_string();

            for errno in [
                ffmpeg::error::ESPIPE,
                ffmpeg::error::EOPNOTSUPP,
                ffmpeg::error::ENOSYS,
            ] {
                let failures = Arc::new(AtomicUsize::new(0));
                let mut guards = Vec::new();
                let w = extract_audio_window_from_opener(
                    &label,
                    || {
                        let (g, ctx) =
                            open_fake_gvfs_input(bytes.clone(), errno, Arc::clone(&failures));
                        guards.push(g);
                        Ok(ctx)
                    },
                    2.0,
                    2.0,
                    16_000,
                )
                .unwrap();
                drop(guards);
                assert!(failures.load(Ordering::Acquire) >= 1 && w.samples == reference.samples);
                assert!((w.start_secs - reference.start_secs).abs() < 1e-4);
            }

            if ext == "avi" {
                let failures = Arc::new(AtomicUsize::new(0));
                let mut guards = Vec::new();
                let err = extract_audio_window_from_opener(
                    &label,
                    || {
                        let (g, ctx) = open_fake_gvfs_input(
                            bytes.clone(),
                            ffmpeg::error::EIO,
                            Arc::clone(&failures),
                        );
                        guards.push(g);
                        Ok(ctx)
                    },
                    2.0,
                    2.0,
                    16_000,
                )
                .unwrap_err();
                drop(guards);
                assert!(
                    matches!(err, CalibrationIoError::AudioExtraction(m) if m.contains("audio"))
                );
            }
        }
    }
}
