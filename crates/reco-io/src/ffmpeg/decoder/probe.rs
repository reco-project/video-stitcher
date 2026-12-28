//! Single-segment container and stream metadata inspection.

use super::{DecodeError, ffmpeg, is_full_range, raw_i32_to_pix_fmt};
use crate::ffmpeg::{ColorMetadata, HdrStaticMetadata};
use crate::output::{has_ffmpeg_protocol_prefix, local_ffmpeg_path};
use ffmpeg::Rescale;
use ffmpeg::ffi;
use ffmpeg::format::{Pixel, input};
use ffmpeg::media::Type;
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Range and colour metadata reported by a probed video stream.
pub(super) fn stream_color(stream: &ffmpeg::Stream<'_>) -> (bool, ColorMetadata) {
    let parameters = stream.parameters();
    // SAFETY: parameters owns a live AVCodecParameters for this video stream.
    let raw = unsafe { &*parameters.as_ptr() };
    let format = Pixel::from(raw_i32_to_pix_fmt(raw.format));
    (
        is_full_range(format, raw.color_range.into()),
        ColorMetadata::from_stream(stream),
    )
}

/// Probe up to the first decoded video frame for in-band HDR SEI side data (`mdcv`, `clli`, `amve`)
/// when the container header lacks stream-level static HDR metadata.
pub(super) fn probe_hdr_frame_side_data(
    context: &mut ffmpeg::format::context::Input,
    video_index: usize,
    buffered: &mut VecDeque<ffmpeg::Packet>,
) -> HdrStaticMetadata {
    let Some(stream) = context.stream(video_index) else {
        return HdrStaticMetadata::default();
    };
    let Ok(codec_ctx) = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
    else {
        return HdrStaticMetadata::default();
    };
    let Ok(mut decoder) = codec_ctx.decoder().video() else {
        return HdrStaticMetadata::default();
    };
    let mut frame = ffmpeg::frame::Video::empty();
    for (s, packet) in context.packets() {
        if s.index() != video_index {
            continue;
        }
        let sent = decoder.send_packet(&packet);
        buffered.push_back(packet);
        if sent.is_err() {
            break;
        }
        if decoder.receive_frame(&mut frame).is_ok() {
            return HdrStaticMetadata::from_frame(&frame);
        }
        if buffered.len() >= 64 {
            break;
        }
    }
    let _ = decoder.send_eof();
    if decoder.receive_frame(&mut frame).is_ok() {
        return HdrStaticMetadata::from_frame(&frame);
    }
    HdrStaticMetadata::default()
}

/// Exact ordering of two positive rational frame rates `(num, den)`.
pub(crate) fn compare_rates(a: (u32, u32), b: (u32, u32)) -> std::cmp::Ordering {
    (u64::from(a.0) * u64::from(b.1)).cmp(&(u64::from(b.0) * u64::from(a.1)))
}

/// Exact rational check that two positive frame rates differ by at most 1 ppm
/// (`|a - b| / max(a, b) <= 1 / 1_000_000`).
///
/// Permits equivalent container representations such as `30000/1001` vs `2997/100`
/// (exact 1.0 ppm) while rejecting drifting rates like `30` vs `30.002` (~67 ppm)
/// or `30` vs `29.97` (~1000 ppm).
pub(crate) fn rates_within_1ppm(a: (u32, u32), b: (u32, u32)) -> bool {
    if a.0 == 0 || a.1 == 0 || b.0 == 0 || b.1 == 0 {
        return false;
    }
    let lhs = u128::from(a.0) * u128::from(b.1);
    let rhs = u128::from(b.0) * u128::from(a.1);
    let (lo, hi) = if lhs <= rhs { (lhs, rhs) } else { (rhs, lhs) };
    (hi - lo) * 1_000_000 <= hi
}

/// Result of checking a stream's complete `AVIndexEntry` table for constant-frame-rate timing.
#[derive(Debug, Clone, Copy)]
pub(in crate::ffmpeg) enum ExactIndexCheck {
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

/// Check constant-frame-rate consistency of a verified per-frame `AVIndexEntry` table
/// whose exact entry count was already validated by [`exact_frame_count`].
///
/// Inspects in-memory indexed sample timestamps (DTS in MOV/MP4) without scanning media
/// payloads or parsing custom `ctts` boxes, matching `calibration_io`'s open-time contract.
pub(in crate::ffmpeg) fn check_indexed_cfr_with_count(
    stream: &ffmpeg::Stream<'_>,
    exact_frames: Option<u64>,
    fps: f64,
) -> ExactIndexCheck {
    if !fps.is_finite() || fps <= 0.0 {
        return ExactIndexCheck::Unavailable;
    }
    let Some(count) = exact_frames else {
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

/// Inspect `stream`'s `AVIndexEntry` table for a complete, strictly monotonic,
/// non-discarding, constant-frame-rate per-frame index.
pub(in crate::ffmpeg) fn check_indexed_cfr(
    context: &ffmpeg::format::context::Input,
    stream: &ffmpeg::Stream<'_>,
    fps: f64,
) -> ExactIndexCheck {
    check_indexed_cfr_with_count(stream, exact_frame_count(context, stream), fps)
}

/// Container metadata for chain compatibility checks, without decoding frames.
#[derive(Clone, Copy)]
pub(crate) struct RecordingMetadata {
    pub frames: Option<u64>,
    /// Exact frame count when the container exposes a complete, strictly
    /// monotonic, non-discarding per-frame `AVIndexEntry` table.
    pub exact_frames: Option<u64>,
    /// Detected VFR gap `(indexed_frames, duration_secs)` when `exact_frames` is present
    /// but sample timing deviates from `rate` by >= 0.5 frame interval.
    pub vfr_gap: Option<(u64, f64)>,
    pub size: (u32, u32),
    pub rate: Option<ffmpeg::Rational>,
    pub rotation: i32,
    pub full_range: bool,
    pub color: ColorMetadata,
    pub seekable: bool,
}

/// FFmpeg can report both nb_frames and an index for just the initial samples
/// of a fragmented movie. Even the DTS span can cover the full duration.
fn verify_unfragmented_movie(
    input: &ffmpeg::format::context::Input,
    file_size: u64,
    allow_truncated_mdat: bool,
) -> Option<()> {
    // Use an independent file cursor so the demuxer's buffered packets and
    // position are untouched. An uninspectable source gets no exact count.
    // SAFETY: the live input owns its NUL-terminated URL for this borrow.
    let url = unsafe {
        let ctx = &*input.as_ptr();
        if ctx.url.is_null() || ctx.flags & ffi::AVFMT_FLAG_CUSTOM_IO != 0 {
            return None;
        }
        std::ffi::CStr::from_ptr(ctx.url).to_str().ok()?
    };
    let path = local_ffmpeg_path(Path::new(url));
    if has_ffmpeg_protocol_prefix(path.to_str()?) {
        return None;
    }
    let file = std::fs::File::open(path).ok()?;
    if file.metadata().ok()?.len() != file_size {
        return None;
    }
    verify_movie_boxes(file, file_size, allow_truncated_mdat)
}

/// Inspect only top-level and direct moov child headers, skipping media by size.
fn verify_movie_boxes(
    mut file: impl Read + Seek,
    file_size: u64,
    allow_truncated_mdat: bool,
) -> Option<()> {
    // Bound the work even for a file composed of tiny boxes.
    const MAX_BOX_HEADERS: usize = 256;
    let mut headers = 0..MAX_BOX_HEADERS;
    let mut read_box = |offset: u64, limit: u64, allow_trunc_mdat: bool| {
        headers.next()?;
        file.seek(SeekFrom::Start(offset)).ok()?;
        let mut header = [0; 8];
        file.read_exact(&mut header).ok()?;
        let (size, header_len) = match u32::from_be_bytes(header[..4].try_into().ok()?) {
            0 => (limit - offset, 8),
            1 => {
                let mut extended = [0; 8];
                file.read_exact(&mut extended).ok()?;
                (u64::from_be_bytes(extended), 16)
            }
            size => (u64::from(size), 8),
        };
        let kind: [u8; 4] = header[4..].try_into().ok()?;
        if size < header_len {
            return None;
        }
        let end = if size > limit - offset {
            if allow_trunc_mdat && &kind == b"mdat" {
                limit
            } else {
                return None;
            }
        } else {
            offset + size
        };
        Some((kind, offset + header_len, end))
    };
    let mut found_moov = false;
    let mut offset = 0;
    while offset < file_size {
        let (kind, mut child, end) = read_box(offset, file_size, allow_truncated_mdat)?;
        match &kind {
            b"moof" => return None,
            b"moov" => {
                found_moov = true;
                while child < end {
                    let (kind, _, next) = read_box(child, end, false)?;
                    if &kind == b"mvex" {
                        return None;
                    }
                    child = next;
                }
            }
            _ => {}
        }
        offset = end;
    }
    found_moov.then_some(())
}

/// Exact frame count when `stream` provides a complete, strictly monotonic,
/// non-discarding per-frame `AVIndexEntry` table (e.g. MP4/MOV/AVI without
/// edit-list trim or partial fragmented `moov`/`sidx` counts).
pub(crate) fn exact_frame_count(
    input: &ffmpeg::format::context::Input,
    stream: &ffmpeg::Stream<'_>,
) -> Option<u64> {
    let nb_frames = stream.frames();
    if nb_frames <= 0 || !super::is_input_seekable(input) {
        return None;
    }
    // Seekable transports can still report an unknown length. A faststart index
    // alone cannot prove that the indexed media survived truncation.
    let file_size = input.io_size().filter(|&len| len > 0)?;
    let is_movie = input.format().name().split(',').any(|s| s == "mov");
    if is_movie {
        verify_unfragmented_movie(input, file_size as u64, false)?;
    }
    // AVI index positions include the RIFF chunk header, sizes cover only the payload.
    let is_avi = input.format().name().split(',').any(|s| s == "avi");
    validate_frame_index(stream, file_size, is_movie, if is_avi { 8 } else { 0 })
}

/// Visible (in-bounds, non-discarded) frame count from a complete, strictly
/// monotonic per-frame `AVIndexEntry` table when an unfragmented indexed file
/// carries edit-list `AVINDEX_DISCARD_FRAME` entries or is truncated past
/// `io_size()`.
///
/// Unlike [`exact_frame_count`], this tolerates truncated `mdat` payloads and
/// edit-list discard flags so multi-chapter audio timeline placement matches
/// the visible frames decoded by `FileSource` in memory without scanning
/// packets from disk.
pub(crate) fn indexed_visible_frame_count(
    input: &ffmpeg::format::context::Input,
    stream: &ffmpeg::Stream<'_>,
) -> Option<u64> {
    let nb_frames = stream.frames();
    if nb_frames <= 0 || !super::is_input_seekable(input) {
        return None;
    }
    let file_size = input.io_size().filter(|&len| len > 0)?;
    let is_movie = input.format().name().split(',').any(|s| s == "mov");
    let is_avi = input.format().name().split(',').any(|s| s == "avi");
    if !is_movie && !is_avi {
        return None;
    }
    if is_movie {
        verify_unfragmented_movie(input, file_size as u64, true)?;
    }
    let header_overhead = if is_avi { 8 } else { 0 };
    // SAFETY: `stream` borrows a live `AVStream` owned by its input context.
    unsafe {
        let st_ptr = stream.as_ptr().cast_mut();
        if st_ptr.is_null() {
            return None;
        }
        let count = ffi::avformat_index_get_entries_count(st_ptr);
        if count <= 0 || i64::from(count) != nb_frames {
            return None;
        }
        let mut prev_ts = None;
        let mut visible = 0u64;
        let mut saw_discard = false;
        let mut saw_truncated = false;
        for idx in 0..count {
            let entry = ffi::avformat_index_get_entry(st_ptr, idx);
            if entry.is_null() {
                return None;
            }
            let entry = &*entry;
            if entry.pos < 0 || entry.size() <= 0 || entry.timestamp == ffi::AV_NOPTS_VALUE {
                return None;
            }
            let flags = entry.flags();
            if idx == 0 {
                if (flags & ffi::AVINDEX_KEYFRAME) == 0 {
                    return None;
                }
            } else if entry.timestamp.checked_sub(prev_ts?)? <= 0 {
                return None;
            }
            prev_ts = Some(entry.timestamp);

            let end_pos = entry
                .pos
                .checked_add(header_overhead)?
                .checked_add(i64::from(entry.size()))?;
            if entry.pos >= file_size {
                saw_truncated = true;
                break;
            }
            if end_pos > file_size {
                saw_truncated = true;
                continue;
            }
            if (flags & ffi::AVINDEX_DISCARD_FRAME) != 0 {
                saw_discard = true;
                continue;
            }
            visible += 1;
        }
        (visible > 0 && (saw_truncated || (is_movie && saw_discard))).then_some(visible)
    }
}

/// Packet demux checks ordinals against each packet as it arrives. Only
/// exact seeking relies on a count before reading the underlying media.
pub(super) fn stream_full_frame_index_count(stream: &ffmpeg::Stream<'_>) -> Option<u64> {
    validate_frame_index(stream, i64::MAX, false, 0)
}

fn validate_frame_index(
    stream: &ffmpeg::Stream<'_>,
    file_size: i64,
    is_movie: bool,
    header_overhead: i64,
) -> Option<u64> {
    let nb_frames = stream.frames();
    // SAFETY: `stream` borrows a live `AVStream` owned by its input context.
    unsafe {
        let st_ptr = stream.as_ptr().cast_mut();
        if st_ptr.is_null() {
            return None;
        }
        let count = ffi::avformat_index_get_entries_count(st_ptr);
        if count <= 0 || i64::from(count) != nb_frames {
            return None;
        }
        let (mut first_ts, mut prev_ts) = (None, None);
        let mut min_step = i64::MAX;
        for idx in 0..count {
            let entry = ffi::avformat_index_get_entry(st_ptr, idx);
            if entry.is_null() {
                return None;
            }
            let entry = &*entry;
            if entry.pos < 0
                || entry.size() <= 0
                || entry
                    .pos
                    .checked_add(header_overhead)?
                    .checked_add(i64::from(entry.size()))?
                    > file_size
            {
                return None;
            }
            let flags = entry.flags();
            if entry.timestamp == ffi::AV_NOPTS_VALUE || (flags & ffi::AVINDEX_DISCARD_FRAME) != 0 {
                return None;
            }
            if idx == 0 {
                if (flags & ffi::AVINDEX_KEYFRAME) == 0 {
                    return None;
                }
                first_ts = Some(entry.timestamp);
            } else {
                let step = entry.timestamp.checked_sub(prev_ts?)?;
                if step <= 0 {
                    return None;
                }
                min_step = min_step.min(step);
            }
            prev_ts = Some(entry.timestamp);
        }
        // For an unfragmented movie the sample table establishes coverage.
        // With variable timing the shortest step can understate the final sample.
        let duration = stream.duration();
        if !is_movie && duration > 0 {
            let span = prev_ts?.checked_sub(first_ts?)?;
            // A gap already contributes to the span. It must never enlarge
            // the allowance for the final sample.
            let frame_ticks = if count > 1 {
                min_step
            } else {
                let rate = stream_frame_rate_inner(stream, None, false)?;
                let tb = stream.time_base();
                if tb.0 <= 0 || tb.1 <= 0 {
                    return None;
                }
                let one_frame = 1_i64.rescale(rate.invert(), tb);
                if one_frame == i64::MIN {
                    return None;
                }
                one_frame.max(1)
            };
            // The final timestamp starts the last indexed frame. Allow less than
            // half a frame of rounding beyond its end, never a full extra frame.
            let covered = span.checked_add(frame_ticks)?;
            if (duration - covered).saturating_mul(2) >= frame_ticks {
                return None;
            }
        }
        Some(count as u64)
    }
}

pub(in crate::ffmpeg) fn stream_rotation(stream: &ffmpeg::Stream<'_>) -> i32 {
    let Some(side_data) = stream
        .side_data()
        .find(|data| data.kind() == ffmpeg::codec::packet::side_data::Type::DisplayMatrix)
    else {
        return 0;
    };
    let Some(data) = side_data.data().get(..36) else {
        return 0;
    };
    let mut matrix = [0i32; 9];
    for (entry, bytes) in matrix.iter_mut().zip(data.chunks_exact(4)) {
        *entry = i32::from_ne_bytes(bytes.try_into().expect("four-byte matrix entry"));
    }
    // SAFETY: matrix contains the nine aligned native-endian entries required by FFmpeg.
    let angle = unsafe { ffi::av_display_rotation_get(matrix.as_ptr()) };
    ((-angle).round() as i32).rem_euclid(360)
}

/// Extract container metadata from an already-open FFmpeg input context.
pub(super) fn recording_metadata_from_context(
    context: &ffmpeg::format::context::Input,
    codec_rate: Option<ffmpeg::Rational>,
) -> Result<RecordingMetadata, DecodeError> {
    let stream = context
        .streams()
        .best(Type::Video)
        .ok_or(DecodeError::NoVideoStream)?;
    let parameters = stream.parameters();
    // SAFETY: parameters owns a live AVCodecParameters for this video stream.
    let size = unsafe {
        let p = &*parameters.as_ptr();
        (p.width.max(0) as u32, p.height.max(0) as u32)
    };
    let (full_range, color) = stream_color(&stream);
    let rate = stream_frame_rate(context, &stream, codec_rate);
    let exact_frames = exact_frame_count(context, &stream);
    let vfr_gap = rate.and_then(|r| {
        let fps = f64::from(r.0) / f64::from(r.1);
        match check_indexed_cfr_with_count(&stream, exact_frames, fps) {
            ExactIndexCheck::VfrGap {
                indexed_frames,
                duration_secs,
            } => Some((indexed_frames, duration_secs)),
            _ => None,
        }
    });
    Ok(RecordingMetadata {
        frames: video_frame_count(&stream, context.duration(), rate),
        exact_frames,
        vfr_gap,
        size,
        rate,
        rotation: stream_rotation(&stream),
        full_range,
        color,
        seekable: super::is_input_seekable(context),
    })
}

/// Require at least one VCL NAL and only closed-GOP IDR slices. A zero length field width denotes Annex B.
pub(in crate::ffmpeg) fn packet_starts_with_irap(
    packet: &ffi::AVPacket,
    is_hevc: bool,
    nal_length: usize,
) -> bool {
    if packet.data.is_null() || packet.size <= 0 {
        return false;
    }
    // SAFETY: `packet` owns `size` initialized bytes for this call.
    let mut bytes = unsafe { std::slice::from_raw_parts(packet.data, packet.size as usize) };
    // A bogus IDR header can precede the real non-IDR slice in a recovery packet.
    let mut saw_idr = false;
    let mut valid_nal = |nal: &[u8]| {
        if nal.is_empty() || nal[0] & 0x80 != 0 {
            return false;
        }
        if is_hevc {
            if nal.len() < 2 || nal[1] & 7 == 0 {
                return false;
            }
            let kind = nal[0] >> 1;
            if kind > 31 {
                return true;
            }
            let base_layer = nal[0] & 1 == 0 && nal[1] & 0xf8 == 0;
            if !matches!(kind, 19 | 20) || !base_layer || nal.len() == 2 {
                return false;
            }
        } else {
            match nal[0] & 31 {
                5 if nal[0] & 0x60 != 0 && nal.len() > 1 => {}
                1..=5 | 19..=21 => return false,
                _ => return true,
            }
        }
        saw_idr = true;
        true
    };
    if nal_length == 0 {
        // Both Annex B start codes end in 00 00 01.
        let mut starts = bytes
            .windows(3)
            .enumerate()
            .filter_map(|(i, w)| (w == [0, 0, 1]).then_some(i));
        let Some(mut start) = starts.next() else {
            return false;
        };
        if bytes[..start].iter().any(|&b| b != 0) {
            return false;
        }
        for end in starts.chain([bytes.len()]) {
            let mut nal = &bytes[start + 3..end];
            // Exclude trailing_zero_8bits and the extra zero of a four-byte start code.
            while let Some(rest) = nal.strip_suffix(&[0]) {
                nal = rest;
            }
            if !valid_nal(nal) {
                return false;
            }
            start = end;
        }
        return saw_idr;
    }
    while bytes.len() > nal_length {
        let size = bytes[..nal_length]
            .iter()
            .fold(0usize, |v, &b| (v << 8) | b as usize);
        if size == 0 || size > bytes.len() - nal_length {
            return false;
        }
        if !valid_nal(&bytes[nal_length..nal_length + size]) {
            return false;
        }
        bytes = &bytes[nal_length + size..];
    }
    saw_idr && bytes.is_empty()
}

/// Return the codec and NAL length field width for AVC/HEVC, including Annex B.
pub(in crate::ffmpeg) fn packet_nal_format(stream: &ffmpeg::Stream<'_>) -> Option<(bool, usize)> {
    let params = stream.parameters();
    // SAFETY: `params` owns a live `AVCodecParameters`.
    let raw = unsafe { &*params.as_ptr() };
    let (is_hevc, min_size, offset) = match raw.codec_id {
        ffi::AVCodecID::AV_CODEC_ID_H264 => (false, 7, 4),
        ffi::AVCodecID::AV_CODEC_ID_HEVC => (true, 23, 21),
        _ => return None,
    };
    if raw.extradata.is_null() || raw.extradata_size < min_size {
        return Some((is_hevc, 0));
    }
    // SAFETY: `extradata` points to `extradata_size` initialized bytes.
    let extra = unsafe { std::slice::from_raw_parts(raw.extradata, raw.extradata_size as usize) };
    let width = if extra[0] == 1 {
        usize::from(extra[offset] & 3) + 1
    } else {
        0
    };
    Some((is_hevc, width))
}

/// A keyframe flag can mark gradual recovery, where the decoder suppresses leading pictures.
pub(in crate::ffmpeg) fn context_first_packet_is_irap(
    context: &mut ffmpeg::format::context::Input,
    video_index: usize,
    buffered: &mut VecDeque<ffmpeg::Packet>,
) -> bool {
    let Some((is_hevc, nal_length)) = context
        .stream(video_index)
        .and_then(|s| packet_nal_format(&s))
    else {
        return true;
    };
    use ffmpeg::packet::Ref as _;
    if buffered.is_empty()
        && let Some((_, packet)) = context.packets().find(|(s, _)| s.index() == video_index)
    {
        buffered.push_back(packet);
    }
    let Some(packet) = buffered.front() else {
        return false;
    };
    // SAFETY: `packet` is a live demuxed AVPacket.
    packet_starts_with_irap(unsafe { &*packet.as_ptr() }, is_hevc, nal_length)
}

/// Demux the first video packet at `path` (without decoding) to verify whether an indexed
/// AVC/HEVC recording starts on a closed-GOP IDR picture.
#[cfg(any(feature = "gpu", test))]
pub(crate) fn probe_first_packet_is_irap(path: &Path) -> bool {
    let Ok(mut context) = input(path) else {
        return true;
    };
    let Some(video_index) = context.streams().best(Type::Video).map(|s| s.index()) else {
        return true;
    };
    context_first_packet_is_irap(&mut context, video_index, &mut VecDeque::new())
}

/// Read one recording independently for chain compatibility checks.
pub(crate) fn probe_recording(path: &Path) -> Result<RecordingMetadata, DecodeError> {
    crate::init();
    let mut context = input(path)?;
    let mut meta = recording_metadata_from_context(&context, None)?;
    let video_index = context
        .streams()
        .best(Type::Video)
        .ok_or(DecodeError::NoVideoStream)?
        .index();
    let mut buffered = VecDeque::new();
    if meta.seekable && meta.color.needs_hdr_sei_probe() {
        let frame_hdr = probe_hdr_frame_side_data(&mut context, video_index, &mut buffered);
        meta.color.hdr_static = meta.color.hdr_static.or(frame_hdr);
        meta.color = meta.color.normalized();
    }
    if meta.exact_frames.is_some()
        && !context_first_packet_is_irap(&mut context, video_index, &mut buffered)
    {
        meta.exact_frames = None;
    }
    Ok(meta)
}

fn count_discarded_index_frames(stream: &ffmpeg::Stream<'_>, nb_frames: u64) -> u64 {
    // SAFETY: `stream` borrows a live `AVStream` owned by its input context.
    unsafe {
        let st_ptr = stream.as_ptr().cast_mut();
        if st_ptr.is_null() {
            return 0;
        }
        let count = ffi::avformat_index_get_entries_count(st_ptr);
        if count <= 0 || count as u64 != nb_frames {
            return 0;
        }
        let mut discarded = 0u64;
        for idx in 0..count {
            let entry = ffi::avformat_index_get_entry(st_ptr, idx);
            if !entry.is_null() && ((*entry).flags() & ffi::AVINDEX_DISCARD_FRAME) != 0 {
                discarded += 1;
            }
        }
        discarded
    }
}

fn video_frame_count(
    stream: &ffmpeg::Stream<'_>,
    container_duration: i64,
    rate: Option<ffmpeg::Rational>,
) -> Option<u64> {
    if stream.frames() > 0 {
        let nb = stream.frames() as u64;
        let visible = nb.saturating_sub(count_discarded_index_frames(stream, nb));
        return (visible > 0).then_some(visible);
    }
    let rate = rate?;
    let tb = stream.time_base();
    let seconds = if stream.duration() > 0 && tb.0 > 0 && tb.1 > 0 {
        stream.duration() as f64 * tb.0 as f64 / tb.1 as f64
    } else if container_duration > 0 {
        container_duration as f64 / f64::from(ffi::AV_TIME_BASE)
    } else {
        return None;
    };
    let frames = (seconds * rate.0 as f64 / rate.1 as f64).round();
    (frames.is_finite() && frames > 0.0 && frames < u64::MAX as f64).then_some(frames as u64)
}

/// Upper bound for a believable source frame rate (rejects 90kHz time-base artifacts).
const MAX_SANE_FPS: f64 = 1000.0;

pub(super) fn is_plausible_rate(r: &ffmpeg::Rational) -> bool {
    r.0 > 0 && r.1 > 0 && (r.0 as f64 / r.1 as f64) <= MAX_SANE_FPS
}

fn is_matroska_format(context: &ffmpeg::format::context::Input) -> bool {
    context
        .format()
        .name()
        .split(',')
        .any(|name| matches!(name, "matroska" | "webm"))
}

/// Resolve FPS from stream/codec metadata and, when duration rounding skews
/// the average away from codec timing, the in-memory sample index. No second
/// demuxer, packet reads or decoding. The stream average takes priority over
/// codec timing, then FFmpeg's guessed timestamp base. Ignore averages
/// incompatible with the declared duration or caused solely by rounding of
/// CFR index timestamps. For Matroska streams without a declared frame count,
/// prefer lower codec timing over a clock above 210 Hz or a truncated
/// millisecond frame duration. A bare timestamp base equal to the clock at
/// 500 Hz or above is unknown.
pub(crate) fn stream_frame_rate(
    context: &ffmpeg::format::context::Input,
    stream: &ffmpeg::Stream<'_>,
    codec: Option<ffmpeg::Rational>,
) -> Option<ffmpeg::Rational> {
    stream_frame_rate_inner(stream, codec, is_matroska_format(context))
}

fn stream_frame_rate_inner(
    stream: &ffmpeg::Stream<'_>,
    codec: Option<ffmpeg::Rational>,
    matroska: bool,
) -> Option<ffmpeg::Rational> {
    // Later chapters have no open decoder. Read the same timing from codecpar.
    let codec = codec.filter(is_plausible_rate).unwrap_or_else(|| {
        // SAFETY: the stream owns live video parameters for this borrow.
        unsafe { (*stream.parameters().as_ptr()).framerate.into() }
    });
    let mut avg = stream.avg_frame_rate();
    let tb = stream.time_base();
    let frames = stream.frames();
    let duration = stream.duration();
    // Some short movies include encoder delay in the average even though
    // the reported frame count cannot fit at that rate in the stream duration.
    // Independent integer rounding of timestamps and final sample duration
    // can also skew `frames / duration` away from the exact codec cadence by
    // up to one container tick when every indexed sample follows that cadence.
    if is_plausible_rate(&avg) && frames > 0 && duration > 0 && tb.0 > 0 && tb.1 > 0 {
        let exceeds_duration = frames.rescale(avg.invert(), tb) > duration;
        let codec_step = i128::from(codec.0) * i128::from(tb.0);
        let clock_step = i128::from(codec.1) * i128::from(tb.1);
        let rounded_duration = is_plausible_rate(&codec)
            && avg != codec
            && codec_step <= clock_step
            && i128::from(avg.0) * i128::from(duration) * i128::from(tb.0)
                == i128::from(avg.1) * i128::from(frames) * i128::from(tb.1)
            && (i128::from(duration) * codec_step - i128::from(frames) * clock_step).abs()
                <= codec_step
            && index_matches_codec_cadence(stream, frames, duration, codec_step, clock_step);
        if exceeds_duration || rounded_duration {
            avg = ffmpeg::Rational(0, 1);
        }
    }
    pick_frame_rate(avg, codec, stream.rate(), tb, matroska && frames <= 0)
}

/// Return whether every indexed sample matches `codec` rounded to `tb` ticks.
fn index_matches_codec_cadence(
    stream: &ffmpeg::Stream<'_>,
    frames: i64,
    duration: i64,
    codec_step: i128,
    clock_step: i128,
) -> bool {
    // SAFETY: `stream` borrows a live `AVStream` owned by its input context.
    unsafe {
        let st_ptr = stream.as_ptr().cast_mut();
        if st_ptr.is_null() {
            return false;
        }
        let count = ffi::avformat_index_get_entries_count(st_ptr);
        if count <= 0 || i64::from(count) != frames {
            return false;
        }
        let first = ffi::avformat_index_get_entry(st_ptr, 0);
        if first.is_null() || ((*first).flags() & ffi::AVINDEX_DISCARD_FRAME) != 0 {
            return false;
        }
        let first_ts = (*first).timestamp;
        let mut prev_ts = first_ts;
        let mut min_err = 0i128;
        let mut max_err = 0i128;
        for idx in 1..count {
            let entry = ffi::avformat_index_get_entry(st_ptr, idx);
            if entry.is_null() || ((*entry).flags() & ffi::AVINDEX_DISCARD_FRAME) != 0 {
                return false;
            }
            let ts = (*entry).timestamp;
            let Some(delta) = ts.checked_sub(prev_ts) else {
                return false;
            };
            if delta <= 0 || (i128::from(delta) * codec_step - clock_step).abs() >= codec_step {
                return false;
            }
            let Some(rel) = ts.checked_sub(first_ts) else {
                return false;
            };
            let err = i128::from(rel) * codec_step - i128::from(idx) * clock_step;
            min_err = min_err.min(err);
            max_err = max_err.max(err);
            if (first_ts == 0 && 2 * err.abs() > codec_step) || max_err - min_err > codec_step {
                return false;
            }
            prev_ts = ts;
        }
        let Some(last_delta) = first_ts
            .checked_add(duration)
            .and_then(|end| end.checked_sub(prev_ts))
        else {
            return false;
        };
        if last_delta <= 0 || (i128::from(last_delta) * codec_step - clock_step).abs() >= codec_step
        {
            return false;
        }
        true
    }
}

fn pick_frame_rate(
    avg: ffmpeg::Rational,
    codec: ffmpeg::Rational,
    base: ffmpeg::Rational,
    time_base: ffmpeg::Rational,
    uncounted: bool,
) -> Option<ffmpeg::Rational> {
    let codec = Some(codec).filter(is_plausible_rate);
    let clock = time_base.invert();
    if is_plausible_rate(&avg) {
        if uncounted && let Some(rate) = codec.filter(|&r| r < avg) {
            // Streams without a declared frame count (such as Matroska) may
            // report their clock or a truncated whole-millisecond duration as
            // the average (16 ms for 60 fps, 4 ms for 240 fps).
            let whole_ms = base != avg
                && clock == ffmpeg::Rational(1000, 1)
                && f64::from(clock / avg) == f64::from(clock / rate).floor();
            if whole_ms || (avg == clock && f64::from(avg) > 210.0) {
                return Some(rate);
            }
        }
        return Some(avg);
    }
    // A short Matroska stream may expose its millisecond clock as 1000 fps.
    codec.or_else(|| {
        (is_plausible_rate(&base) && !(base == clock && f64::from(base) >= 500.0)).then_some(base)
    })
}

#[cfg(test)]
mod tests {
    use super::{ffi, input, pick_frame_rate};
    use ffmpeg_next as ffmpeg;

    const R60: ffmpeg::Rational = ffmpeg::Rational(60, 1);
    const R30: ffmpeg::Rational = ffmpeg::Rational(30, 1);
    const NTSC: ffmpeg::Rational = ffmpeg::Rational(30000, 1001);
    const UNSET: ffmpeg::Rational = ffmpeg::Rational(0, 0);

    fn starts_with_idr(data: &[u8], hevc: bool, length: usize) -> bool {
        use ffmpeg::packet::Ref as _;
        let packet = ffmpeg::Packet::copy(data);
        // SAFETY: the copied packet is live for this call.
        super::packet_starts_with_irap(unsafe { &*packet.as_ptr() }, hevc, length)
    }

    #[test]
    fn annex_b_requires_only_idr_slices() {
        let avc = |data: &[u8]| starts_with_idr(data, false, 0);
        assert!(avc(&[
            0, 0, 0, 1, 9, 0, 0, 1, 7, 0, 0, 1, 8, 0, 0, 1, 0x65, 1
        ]));
        assert!(!avc(&[0, 0, 1, 6, 0, 0, 0, 1, 0x41, 1, 0, 0, 1, 0x65, 1]));
        assert!(!avc(&[0, 0, 1, 7, 0, 0, 1]));
        for kind in [1, 16, 17, 18, 19, 20, 21] {
            let packet = [0, 0, 1, 78, 1, 0, 0, 1, kind << 1, 1, 1, 0, 0, 1, 38, 1, 1];
            assert_eq!(starts_with_idr(&packet, true, 0), matches!(kind, 19 | 20));
        }
        assert!(!starts_with_idr(&[0, 0, 1, 64, 1], true, 0));
    }

    #[test]
    fn avc_idr_requires_reference_and_no_conflicting_slices() {
        for header in [0x05, 0x25, 0x45, 0x65] {
            for (width, prefix) in [(0, &[0, 0, 1][..]), (1, &[2])] {
                let idr = [prefix, &[header, 1]].concat();
                assert_eq!(starts_with_idr(&idr, false, width), header != 0x05);
                for kind in 1..=4 {
                    let packet = [&idr[..], prefix, &[0x40 | kind, 1]].concat();
                    assert!(!starts_with_idr(&packet, false, width));
                }
            }
        }
    }

    #[test]
    fn invalid_or_conflicting_nal_rejects_entire_packet() {
        for (hevc, nal) in [
            (false, &[0xe5, 1][..]),
            (false, &[0x05, 1]),
            (false, &[0x86, 1]),
            (false, &[0x65]),
            (true, &[0x80 | 38, 1, 1]),
            (true, &[0x28, 0x09, 1]),
            (true, &[0x29, 1, 1]),
            (true, &[2, 1, 1]),
            (true, &[42, 1, 1]),
            (true, &[38, 0, 1]),
            (true, &[78, 0, 1]),
            (true, &[38]),
            (true, &[38, 1]),
        ] {
            let idr = if hevc { &[38, 1, 1][..] } else { &[0x65, 1] };
            let start = &[0, 0, 0, 1][..];
            for (width, first, next) in [
                (0, start, start),
                (1, &[nal.len() as u8], &[idr.len() as u8]),
            ] {
                assert!(starts_with_idr(&[next, idr].concat(), hevc, width));
                assert!(!starts_with_idr(&[first, nal].concat(), hevc, width));
                for packet in [[first, nal, next, idr], [next, idr, first, nal]] {
                    assert!(!starts_with_idr(&packet.concat(), hevc, width));
                }
            }
        }
    }

    #[test]
    fn length_prefixed_idr_requires_complete_packet() {
        assert!(starts_with_idr(&[2, 0x65, 1, 2, 0x65, 2], false, 1));
        assert!(!starts_with_idr(&[2, 0x65, 1, 2, 0x65], false, 1));
        assert!(!starts_with_idr(&[2, 0x65, 1, 0], false, 1));
    }

    #[test]
    fn movie_fragment_markers_must_be_checked_at_box_boundaries() {
        let accepts = |data: &[u8], allow_truncated_mdat: bool| {
            super::verify_movie_boxes(
                std::io::Cursor::new(data),
                data.len() as u64,
                allow_truncated_mdat,
            )
            .is_some()
        };
        // An extended-size mdat can contain either marker as ordinary payload.
        assert!(accepts(
            b"\0\0\0\x01mdat\0\0\0\0\0\0\0\x18mvexmoof\0\0\0\x08moov",
            false,
        ));
        assert!(!accepts(b"\0\0\0\x10moov\0\0\0\x08mvex", false));
        assert!(!accepts(b"\0\0\0\x08moov\0\0\0\0moof", false));
        assert!(!accepts(b"\0\0\0\x10moov\0\0\0\x10trak", false));
        // Truncated faststart mdat after intact moov is rejected for exact seeking but accepted
        // when counting in-bounds index entries; fragmented or truncated moov still fails.
        assert!(!accepts(b"\0\0\0\x08moov\0\0\0\x40mdat\x01\x02", false));
        assert!(accepts(b"\0\0\0\x08moov\0\0\0\x40mdat\x01\x02", true));
        assert!(!accepts(
            b"\0\0\0\x10moov\0\0\0\x08mvex\0\0\0\x40mdat",
            true
        ));
        assert!(!accepts(b"\0\0\0\x40moov\0\0\0\x08trak", true));
    }

    #[test]
    fn pick_frame_rate_contract() {
        let clock = ffmpeg::Rational(1000, 1);
        let invalid = ffmpeg::Rational(90000, 1);
        for (avg, codec, base, expected) in [
            (NTSC, R60, R30, Some(NTSC)),
            (R60, UNSET, R30, Some(R60)),
            (clock, R60, clock, Some(R60)),
            (ffmpeg::Rational(125, 2), R60, R60, Some(R60)),
            (
                ffmpeg::Rational(250, 1),
                ffmpeg::Rational(240, 1),
                clock,
                Some(ffmpeg::Rational(240, 1)),
            ),
            (clock, UNSET, clock, Some(clock)),
            (UNSET, R60, R30, Some(R60)),
            (invalid, R60, clock, Some(R60)),
            (UNSET, invalid, R30, Some(R30)),
            (UNSET, UNSET, clock, None),
            (UNSET, UNSET, invalid, None),
            (UNSET, UNSET, UNSET, None),
        ] {
            assert_eq!(
                pick_frame_rate(avg, codec, base, clock.invert(), true),
                expected
            );
        }
        // Sustained retiming with an explicit frame count keeps avg even when
        // it matches a whole-millisecond duration or a high container clock.
        assert_eq!(
            pick_frame_rate(
                ffmpeg::Rational(125, 1),
                ffmpeg::Rational(120, 1),
                ffmpeg::Rational(125, 1),
                clock.invert(),
                false,
            ),
            Some(ffmpeg::Rational(125, 1))
        );
        assert_eq!(
            pick_frame_rate(
                ffmpeg::Rational(250, 1),
                ffmpeg::Rational(240, 1),
                ffmpeg::Rational(250, 1),
                ffmpeg::Rational(1, 250),
                false,
            ),
            Some(ffmpeg::Rational(250, 1))
        );
        // Sustained MKV retiming where base agrees with avg also keeps avg.
        assert_eq!(
            pick_frame_rate(
                ffmpeg::Rational(250, 1),
                ffmpeg::Rational(240, 1),
                ffmpeg::Rational(250, 1),
                clock.invert(),
                true,
            ),
            Some(ffmpeg::Rational(250, 1))
        );
        for hz in [499, 500] {
            let rate = ffmpeg::Rational(hz, 1);
            assert_eq!(
                pick_frame_rate(UNSET, UNSET, rate, rate.invert(), true),
                (hz == 499).then_some(rate)
            );
            assert_eq!(
                pick_frame_rate(UNSET, UNSET, rate, clock.invert(), true),
                Some(rate)
            );
        }
    }

    #[test]
    fn seekable_input_with_unknown_size_has_no_exact_count() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("seekable.mov");
        super::super::tests::write_mjpeg_60fps(&path);
        let mut context = input(&path).unwrap();
        let exact = |context: &ffmpeg::format::context::Input| {
            super::recording_metadata_from_context(context, None)
                .unwrap()
                .exact_frames
        };
        assert_eq!(exact(&context), Some(6));
        // SAFETY: the test owns the context. Keep the seekable flag but disable size queries.
        unsafe { (*(*context.as_mut_ptr()).pb).seek = None };
        assert!(super::super::is_input_seekable(&context));
        assert_eq!(context.io_size(), None);
        assert_eq!(exact(&context), None);
    }

    #[test]
    fn frame_count_prefers_video_metadata_and_preserves_unknowns() {
        let video_frame_count =
            |context: &ffmpeg::format::context::Input, stream: &ffmpeg::Stream<'_>, duration| {
                super::video_frame_count(
                    stream,
                    duration,
                    super::stream_frame_rate(context, stream, None),
                )
            };
        crate::init();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mjpeg60.mov");
        super::super::tests::write_mjpeg_60fps(&path);
        let mut context = input(&path).unwrap();
        {
            let mut stream = context.stream_mut(0).unwrap();
            stream.set_rate(NTSC);
            stream.set_avg_frame_rate(NTSC);
            stream.set_time_base((1, 30000));
            // SAFETY: this test exclusively owns the demuxer and its stream.
            unsafe {
                (*stream.as_mut_ptr()).nb_frames = 48;
                (*stream.as_mut_ptr()).duration = 300300;
            }
        }
        let longer = 100 * i64::from(ffi::AV_TIME_BASE);
        assert_eq!(
            video_frame_count(&context, &context.stream(0).unwrap(), longer),
            Some(48)
        );
        unsafe { (*context.stream_mut(0).unwrap().as_mut_ptr()).nb_frames = 0 };
        assert_eq!(
            video_frame_count(&context, &context.stream(0).unwrap(), longer),
            Some(300)
        );
        unsafe {
            (*context.stream_mut(0).unwrap().as_mut_ptr()).duration = ffi::AV_NOPTS_VALUE;
        }
        assert_eq!(
            video_frame_count(
                &context,
                &context.stream(0).unwrap(),
                10 * i64::from(ffi::AV_TIME_BASE)
            ),
            Some(300)
        );
        assert_eq!(
            video_frame_count(&context, &context.stream(0).unwrap(), ffi::AV_NOPTS_VALUE),
            None
        );
        {
            let mut stream = context.stream_mut(0).unwrap();
            stream.set_rate(UNSET);
            stream.set_avg_frame_rate(UNSET);
        }
        assert_eq!(
            video_frame_count(&context, &context.stream(0).unwrap(), longer),
            None
        );
    }

    #[test]
    fn stream_frame_rate_handles_sub_tick_duration_rounding() {
        crate::init();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mjpeg60.mov");
        super::super::tests::write_mjpeg_60fps(&path);
        let mut context = input(&path).unwrap();
        let mut check = |frames, duration, tb: (i32, i32), avg, codec, base| {
            {
                let mut stream = context.stream_mut(0).unwrap();
                stream.set_time_base(tb);
                stream.set_avg_frame_rate(avg);
                stream.set_rate(base);
                // SAFETY: this test exclusively owns the demuxer and its stream.
                unsafe {
                    (*stream.as_mut_ptr()).nb_frames = frames;
                    (*stream.as_mut_ptr()).duration = duration;
                }
            }
            let stream = context.stream(0).unwrap();
            super::stream_frame_rate(&context, &stream, Some(codec))
        };
        // Full 1-tick difference (29.97 vs 30 fps) preserves container average.
        assert_eq!(check(1, 1001, (1, 30000), NTSC, R30, NTSC), Some(NTSC));
        // Codec rate above container clock never overrides container average.
        assert_eq!(check(1, 1, (1, 30), R30, R60, R30), Some(R30));
        // Missing/mismatched index cannot override container average as rounded CFR.
        assert_eq!(
            check(
                4,
                33,
                (1, 1000),
                ffmpeg::Rational(4000, 33),
                ffmpeg::Rational(120, 1),
                ffmpeg::Rational(120, 1),
            ),
            Some(ffmpeg::Rational(4000, 33))
        );
    }

    #[test]
    fn rates_within_1ppm_is_exact_rational() {
        assert!(super::rates_within_1ppm((30, 1), (30, 1)));
        assert!(super::rates_within_1ppm((30, 1), (60, 2)));
        // Exact 1.0 ppm boundary: 30000/1001 vs 2997/100 => (3_000_000 - 2_999_997) / 3_000_000 = 1e-6.
        assert!(super::rates_within_1ppm((30000, 1001), (2997, 100)));
        assert!(super::rates_within_1ppm((2997, 100), (30000, 1001)));
        assert!(super::rates_within_1ppm((60000, 1001), (19001, 317)));
        assert!(super::rates_within_1ppm((1_000_000, 1), (999_999, 1)));
        // Just over 1.0 ppm.
        assert!(!super::rates_within_1ppm((999_999, 1), (999_998, 1)));
        assert!(!super::rates_within_1ppm((30, 1), (15001, 500)));
        assert!(!super::rates_within_1ppm((60, 1), (60000, 1001)));
        assert!(!super::rates_within_1ppm((60, 1), (119, 2)));
        // Zero numerator or denominator is rejected.
        assert!(!super::rates_within_1ppm((0, 1), (30, 1)));
        assert!(!super::rates_within_1ppm((30, 0), (30, 1)));
    }
}
