//! Single-segment container and stream metadata inspection.

use super::{DecodeError, ffmpeg, is_full_range, raw_i32_to_pix_fmt};
use crate::ffmpeg::{ColorMetadata, HdrStaticMetadata};
use crate::file_source::FPS_TOLERANCE;
use ffmpeg::Rescale;
use ffmpeg::ffi;
use ffmpeg::format::Pixel;
use ffmpeg::media::Type;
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
fn probe_hdr_frame_side_data(
    context: &mut ffmpeg::format::context::Input,
    video_index: usize,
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
    let mut seen_video_packets = 0usize;
    for (s, packet) in context.packets() {
        if s.index() != video_index {
            continue;
        }
        seen_video_packets += 1;
        if decoder.send_packet(&packet).is_err() {
            break;
        }
        if decoder.receive_frame(&mut frame).is_ok() {
            return HdrStaticMetadata::from_frame(&frame);
        }
        if seen_video_packets >= 64 {
            break;
        }
    }
    let _ = decoder.send_eof();
    if decoder.receive_frame(&mut frame).is_ok() {
        return HdrStaticMetadata::from_frame(&frame);
    }
    HdrStaticMetadata::default()
}

/// Container metadata for chain compatibility checks, without decoding frames.
#[derive(Clone, Copy)]
pub(crate) struct RecordingMetadata {
    pub frames: Option<u64>,
    /// Exact frame count when the container exposes a complete, strictly
    /// monotonic, non-discarding per-frame `AVIndexEntry` table.
    pub exact_frames: Option<u64>,
    pub size: (u32, u32),
    pub rate: Option<ffmpeg::Rational>,
    pub rotation: i32,
    pub full_range: bool,
    pub color: ColorMetadata,
    pub seekable: bool,
}

/// FFmpeg can report both nb_frames and an index for just the initial samples
/// of a fragmented movie. Even the DTS span can cover the full duration.
fn verify_unfragmented_movie(input: &ffmpeg::format::context::Input, file_size: u64) -> Option<()> {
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
    let file = std::fs::File::open(url.strip_prefix("file:").unwrap_or(url)).ok()?;
    if file.metadata().ok()?.len() != file_size {
        return None;
    }
    verify_movie_boxes(file, file_size)
}

/// Inspect only top-level and direct moov child headers, skipping media by size.
fn verify_movie_boxes(mut file: impl Read + Seek, file_size: u64) -> Option<()> {
    // Bound the work even for a file composed of tiny boxes.
    const MAX_BOX_HEADERS: usize = 256;
    let mut headers = 0..MAX_BOX_HEADERS;
    let mut read_box = |offset: u64, limit: u64| {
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
        if size < header_len || size > limit - offset {
            return None;
        }
        let kind: [u8; 4] = header[4..].try_into().ok()?;
        Some((kind, offset + header_len, offset + size))
    };
    let mut found_moov = false;
    let mut offset = 0;
    while offset < file_size {
        let (kind, mut child, end) = read_box(offset, file_size)?;
        match &kind {
            b"moof" => return None,
            b"moov" => {
                found_moov = true;
                while child < end {
                    let (kind, _, next) = read_box(child, end)?;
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
pub(super) fn stream_full_frame_index_count(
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
        verify_unfragmented_movie(input, file_size as u64)?;
    }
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
                || entry.pos.checked_add(i64::from(entry.size()))? > file_size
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
                let rate = stream_frame_rate(stream, None)?;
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

pub(super) fn stream_rotation(stream: &ffmpeg::Stream<'_>) -> i32 {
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
    probe: FrameRateProbe,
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
    let rate = match probe {
        FrameRateProbe::Resolved(rate) => rate,
        FrameRateProbe::Unprobed => stream_frame_rate(&stream, None),
    };
    Ok(RecordingMetadata {
        frames: video_frame_count(&stream, context.duration(), rate),
        exact_frames: stream_full_frame_index_count(context, &stream),
        size,
        rate,
        rotation: stream_rotation(&stream),
        full_range,
        color,
        seekable: super::is_input_seekable(context),
    })
}

// FFmpeg strips "file:" literally, so normalize local authorities before
// both the initial open and the independent timestamp and HDR probes.
fn local_path(path: &Path) -> Option<&Path> {
    let Some(url) = path.to_str() else {
        return Some(path);
    };
    let mut name = url;
    if let Some(file) = url.strip_prefix("file:") {
        name = file;
        if let Some(rest) = file.strip_prefix("//") {
            let (host, _) = rest.split_once('/')?;
            if !host.is_empty() && !host.eq_ignore_ascii_case("localhost") {
                return None;
            }
            name = &rest[host.len()..];
            #[cfg(windows)]
            if name.as_bytes().get(2) == Some(&b':') {
                name = &name[1..];
            }
        }
    }
    if matches!(name.as_bytes(), [b'/' | b'\\', b'/' | b'\\', ..])
        || crate::output::has_ffmpeg_protocol_prefix(name)
    {
        return None;
    }
    Some(Path::new(name))
}

/// Open the same local file for playback and independent probes.
pub(super) fn input(path: &Path) -> Result<ffmpeg::format::context::Input, ffmpeg::Error> {
    ffmpeg::format::input(local_path(path).unwrap_or(path))
}

// A seekable URL can still be served by a single connection at a time.
fn can_reopen(path: &Path) -> bool {
    local_path(path).is_some_and(Path::is_file)
}

/// Probe up to the first decoded video frame at `path` for in-band HDR SEI side data.
pub(super) fn probe_hdr_frame_side_data_from_path(path: &Path) -> HdrStaticMetadata {
    if !can_reopen(path) {
        return HdrStaticMetadata::default();
    }
    let Ok(mut context) = input(path) else {
        return HdrStaticMetadata::default();
    };
    let Some(video_index) = context.streams().best(Type::Video).map(|s| s.index()) else {
        return HdrStaticMetadata::default();
    };
    probe_hdr_frame_side_data(&mut context, video_index)
}

/// Check whether a length-prefixed AVC (`avcC`) or HEVC (`hvcC`) packet starts with an
/// independent random-access picture (AVC IDR slice type 5 or HEVC BLA/IDR/CRA IRAP 16..=21),
/// returning `false` on non-IRAP slices (e.g. `intra-refresh=1` recovery points).
pub(super) fn packet_starts_with_irap(
    packet: &ffi::AVPacket,
    is_hevc: bool,
    nal_length: usize,
) -> bool {
    if packet.data.is_null() || packet.size <= 0 || nal_length == 0 {
        return false;
    }
    // SAFETY: `packet` owns `size` initialized bytes for this call.
    let mut bytes = unsafe { std::slice::from_raw_parts(packet.data, packet.size as usize) };
    // Skip length-prefixed AUD, SEI or parameter sets before the first VCL slice.
    while bytes.len() > nal_length {
        let size = bytes[..nal_length]
            .iter()
            .fold(0usize, |v, &b| (v << 8) | b as usize);
        if size == 0 || size > bytes.len() - nal_length {
            break;
        }
        if is_hevc {
            match (bytes[nal_length] >> 1) & 0x3f {
                19..=20 => return true,        // IDR_W_RADL / IDR_N_LP (closed-GOP IDR)
                0..=9 | 16..=18 | 21 => break, // non-IDR or open-GOP BLA/CRA with RASL
                _ => bytes = &bytes[nal_length + size..],
            }
        } else {
            match bytes[nal_length] & 31 {
                5 => return true, // IDR slice
                1..=4 => break,   // non-IDR VCL slice
                _ => bytes = &bytes[nal_length + size..],
            }
        }
    }
    false
}

/// Extract `(is_hevc, nal_length_size)` when `stream` carries length-prefixed `avcC`/`hvcC`
/// extradata (MP4/MOV). Returns `None` for Annex-B or other codecs.
fn avcc_or_hvcc_nal_length(stream: &ffmpeg::Stream<'_>) -> Option<(bool, usize)> {
    let params = stream.parameters();
    // SAFETY: `params` owns a live `AVCodecParameters`.
    let raw = unsafe { &*params.as_ptr() };
    if raw.extradata.is_null() || raw.extradata_size <= 0 {
        return None;
    }
    // SAFETY: `extradata` points to `extradata_size` initialized bytes.
    let extra = unsafe { std::slice::from_raw_parts(raw.extradata, raw.extradata_size as usize) };
    match raw.codec_id {
        ffi::AVCodecID::AV_CODEC_ID_H264 if extra.len() >= 7 && extra[0] == 1 => {
            Some((false, ((extra[4] & 3) + 1) as usize))
        }
        ffi::AVCodecID::AV_CODEC_ID_HEVC if extra.len() >= 23 && extra[0] == 1 => {
            Some((true, ((extra[21] & 3) + 1) as usize))
        }
        _ => None,
    }
}

/// Return `false` when `context` is an MP4/MOV `avcC`/`hvcC` stream whose first video packet
/// is a non-IDR/non-IRAP slice (such as a stream-copy trimmed `intra-refresh=1` clip whose
/// leading recovery packets are suppressed by the decoder so `decoded_frames < nb_frames`).
fn context_first_packet_is_irap(
    context: &mut ffmpeg::format::context::Input,
    video_index: usize,
) -> bool {
    let Some((is_hevc, nal_length)) = context
        .stream(video_index)
        .and_then(|s| avcc_or_hvcc_nal_length(&s))
    else {
        return true;
    };
    use ffmpeg::packet::Ref as _;
    for (s, packet) in context.packets() {
        if s.index() != video_index {
            continue;
        }
        // SAFETY: `packet` is a live demuxed AVPacket.
        return packet_starts_with_irap(unsafe { &*packet.as_ptr() }, is_hevc, nal_length);
    }
    false
}

/// Demux the first video packet at `path` (without decoding) to verify whether an indexed
/// `avcC`/`hvcC` recording starts on an independent IDR/IRAP picture.
pub(crate) fn probe_first_packet_is_irap(path: &Path) -> bool {
    let Ok(mut context) = input(path) else {
        return true;
    };
    let Some(video_index) = context.streams().best(Type::Video).map(|s| s.index()) else {
        return true;
    };
    context_first_packet_is_irap(&mut context, video_index)
}

/// Read one recording independently for chain compatibility checks.
pub(crate) fn probe_recording(path: &Path) -> Result<RecordingMetadata, DecodeError> {
    crate::init();
    let mut context = input(path)?;
    let rate = probe_frame_rate(&context, path);
    let mut meta = recording_metadata_from_context(&context, rate)?;
    if meta.exact_frames.is_some()
        && let Some(video_index) = context.streams().best(Type::Video).map(|s| s.index())
        && !context_first_packet_is_irap(&mut context, video_index)
    {
        meta.exact_frames = None;
    }
    if meta.seekable && meta.color.needs_hdr_sei_probe() {
        let frame_hdr = probe_hdr_frame_side_data_from_path(path);
        if !frame_hdr.is_empty() {
            meta.color.hdr_static = meta.color.hdr_static.or(frame_hdr);
            meta.color = meta.color.normalized();
        }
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

/// Only an unprobed decoder may fall back to stream or codec guesses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum FrameRateProbe {
    Unprobed,
    Resolved(Option<ffmpeg::Rational>),
}

// Allow for the full H.264/HEVC decoded picture buffer in decode order.
const REORDER_TAIL: usize = 16;

// A frame lasts period / divisor ticks. Keep fractional ticks until after
// comparing timestamps so integral periods still require an exact match.
struct FrameGrid {
    period: i128,
    divisor: i128,
}

impl FrameGrid {
    fn new(tb: ffmpeg::Rational, rate: ffmpeg::Rational) -> Self {
        Self {
            period: i128::from(rate.1) * i128::from(tb.1),
            divisor: i128::from(rate.0) * i128::from(tb.0),
        }
    }

    fn matches(&self, count: i128, elapsed: u64) -> bool {
        (i128::from(elapsed) * self.divisor - count * self.period).abs() < self.divisor
    }

    fn nearest_frame(&self, elapsed: u64) -> i128 {
        (i128::from(elapsed) * self.divisor + self.period / 2) / self.period
    }

    // A matching prefix and tail cannot distinguish one dropped interval
    // from a slower middle section. Check the complete in-memory DTS index
    // for constant cadence or a single shift matching the duration.
    fn fits_indexed_cadence(&self, stream: &ffmpeg::Stream<'_>, ticks: i64, frames: u64) -> bool {
        let total = self.nearest_frame(ticks as u64);
        let missing = total - i128::from(frames);
        if missing < 0 || !self.matches(total, ticks as u64) {
            return false;
        }
        let mut first = None;
        let mut shift = 0;
        for i in 0..frames {
            // SAFETY: the caller verified a complete index on this live stream.
            // Copy the timestamp before the next FFmpeg call invalidates the entry.
            let Some(ts) = (unsafe {
                ffi::avformat_index_get_entry(stream.as_ptr().cast_mut(), i as i32)
                    .as_ref()
                    .map(|entry| entry.timestamp)
            }) else {
                return false;
            };
            let elapsed = ts.abs_diff(*first.get_or_insert(ts));
            if shift == 0 && self.matches(i128::from(i), elapsed) {
                continue;
            }
            shift = missing;
            if !self.matches(i128::from(i) + shift, elapsed) {
                return false;
            }
        }
        shift == missing
    }

    // Anchor every timestamp to the first so rounding cannot accumulate.
    // Normally only one skip is credible. With an unknown frame count, a
    // truncated final reference group can lack several non-adjacent B-frames.
    fn missing_frames(&self, pts: &[i64], reorder_start: Option<usize>) -> Option<i128> {
        if (pts.len() < 4 && reorder_start.is_none()) || self.period < self.divisor {
            return None;
        }
        let mut previous = 0;
        let mut gap = false;
        for (i, &ts) in pts.iter().enumerate().skip(1) {
            let elapsed = ts.abs_diff(pts[0]);
            let frame = self.nearest_frame(elapsed);
            if frame <= previous || !self.matches(frame, elapsed) {
                return None;
            }
            if frame > previous + 1 {
                if let Some(start) = reorder_start {
                    if i < start || frame - start as i128 > REORDER_TAIL as i128 {
                        return None;
                    }
                } else if gap {
                    return None;
                }
                gap = true;
            }
            previous = frame;
        }
        gap.then_some(previous + 1 - pts.len() as i128)
    }
}

/// Check even unanimous metadata against PTS. Remuxers can change timestamps
/// while retaining both the codec rate and the container's default duration.
pub(super) fn probe_frame_rate(
    context: &ffmpeg::format::context::Input,
    path: &Path,
) -> FrameRateProbe {
    let Some(stream) = context.streams().best(Type::Video) else {
        return FrameRateProbe::Unprobed;
    };
    let average = Some(stream.avg_frame_rate()).filter(is_plausible_rate);
    if !super::is_input_seekable(context) || !can_reopen(path) {
        // Prefer an available average without opening a second connection.
        return match average {
            Some(_) => FrameRateProbe::Resolved(average),
            None => FrameRateProbe::Unprobed,
        };
    }
    // Playback and first-packet IRAP validation both need the original cursor.
    let Ok(sample) = input(path) else {
        return FrameRateProbe::Unprobed;
    };
    packet_frame_rate(context, &stream, sample, average)
}

// Three intervals distinguish a stable cadence from a lone gap. Estimate
// their joint period so rounding can alternate between adjacent tick counts.
fn final_cadence(pts: &[i64]) -> Option<FrameGrid> {
    let [.., a, b, c, last] = *pts else {
        return None;
    };
    let grid = FrameGrid {
        period: i128::from(last.checked_sub(a)?),
        divisor: 3,
    };
    let stable = [a, b, c, last]
        .windows(2)
        .all(|pair| grid.matches(1, pair[1].abs_diff(pair[0])));
    (grid.period >= grid.divisor && stable).then_some(grid)
}

// Decode duration can undershoot or overshoot the presentation end.
// When available, it must still be within the reorder window.
fn presentation_span(tail: &[i64], first: i64, ticks: i64) -> Option<i64> {
    let last = *tail.last()?;
    let grid = final_cadence(tail)?;
    let step = ((grid.period + grid.divisor / 2) / grid.divisor) as i64;
    let span = last.checked_sub(first)?.checked_add(step)?;
    if ticks > 0 && span.abs_diff(ticks) > (step as u64).saturating_mul(REORDER_TAIL as u64) {
        return None;
    }
    Some(span)
}

// Allow interleaved tracks without letting an input with no video run forever.
const MAX_PACKETS_PER_PROBE: usize = 16_384;
const MAX_VIDEO_PACKETS: usize = 1024;
// Without a seek target, a changing cadence needs a longer sequential sample.
const MAX_UNTIMED_PACKETS: usize = 4096;

fn tail_pts(
    sample: &mut ffmpeg::format::context::Input,
    index: usize,
    target: i64,
) -> Option<(Vec<i64>, i64)> {
    // SAFETY: sample is exclusively borrowed and the stream index was observed
    // while reading its prefix. The seek target is in that stream's time base.
    let status = unsafe {
        ffi::av_seek_frame(
            sample.as_mut_ptr(),
            index as i32,
            target,
            ffi::AVSEEK_FLAG_BACKWARD,
        )
    };
    if status < 0 {
        return None;
    }
    let mut pts = Vec::new();
    let mut last_pts = i64::MIN;
    let mut duration = 0;
    for _ in 0..MAX_PACKETS_PER_PROBE {
        let mut packet = ffmpeg::Packet::empty();
        match packet.read(sample) {
            Ok(()) if packet.stream() == index => {
                if pts.len() == MAX_VIDEO_PACKETS {
                    return None;
                }
                let ts = packet.pts()?;
                if ts >= last_pts {
                    last_pts = ts;
                    duration = packet.duration();
                }
                pts.push(ts);
            }
            Ok(()) => {}
            Err(ffmpeg::Error::Eof) if pts.len() >= 2 => {
                pts.sort_unstable();
                return Some((pts, duration));
            }
            Err(_) => return None,
        }
    }
    None
}

// A fragmented movie can expose a complete DTS table despite reporting only
// the first fragment in nb_frames. Without reordering we can compare it to
// both PTS samples. This establishes timing only, never exact seek eligibility.
fn movie_timing_count(
    stream: &ffmpeg::Stream<'_>,
    prefix: &[i64],
    tail: &[i64],
    average: &FrameGrid,
) -> Option<u64> {
    // SAFETY: stream belongs to the live demuxer. Each entry is consumed
    // before the next libavformat call can invalidate it.
    let st = unsafe { stream.as_ptr().cast_mut() };
    let count = usize::try_from(unsafe { ffi::avformat_index_get_entries_count(st) }).ok()?;
    let tail_start = count.checked_sub(tail.len())?;
    if count <= prefix.len() || !average.matches(count as i128, stream.duration() as u64) {
        return None;
    }
    let mut previous = ffi::AV_NOPTS_VALUE;
    for i in 0..count {
        let entry = unsafe { ffi::avformat_index_get_entry(st, i as i32).as_ref()? };
        let ts = entry.timestamp;
        if ts <= previous
            || entry.flags() & ffi::AVINDEX_DISCARD_FRAME != 0
            || entry.size() <= 0
            || (i < prefix.len() && prefix[i] != ts)
            || (i >= tail_start && tail[i - tail_start] != ts)
        {
            return None;
        }
        previous = ts;
    }
    Some(count as u64)
}

// A seek may land inside the complete, sorted prefix. In that case the
// samples establish the count directly. Otherwise the fragment average
// must imply a whole number of frames covering both disjoint samples.
fn fragment_count(prefix: &[i64], tail: &[i64], average: &FrameGrid, ticks: i64) -> Option<u64> {
    let start = prefix.partition_point(|&ts| ts < tail[0]);
    if start < prefix.len() {
        return tail
            .starts_with(&prefix[start..])
            .then_some((start + tail.len()) as u64);
    }
    let count = average.nearest_frame(ticks as u64);
    if count < (prefix.len() + tail.len()) as i128 || !average.matches(count, ticks as u64) {
        return None;
    }
    u64::try_from(count).ok()
}

fn packet_frame_rate(
    context: &ffmpeg::format::context::Input,
    stream: &ffmpeg::Stream<'_>,
    mut sample: ffmpeg::format::context::Input,
    average: Option<ffmpeg::Rational>,
) -> FrameRateProbe {
    use FrameRateProbe::{Resolved, Unprobed};
    let tb = stream.time_base();
    if tb.0 <= 0 || tb.1 <= 0 {
        return Unprobed;
    }
    // Fragmented movies can report only the initial moov sample count.
    // Avoid scanning the index unless timing needs independent corroboration.
    let exact_frames = std::cell::LazyCell::new(|| stream_full_frame_index_count(context, stream));
    let count_rate = |count: u64, ticks: i64| {
        if ticks <= 0 {
            return None;
        }
        let fps = count as f64 / (ticks as f64 * f64::from(tb));
        Some(ffmpeg::Rational::from(fps)).filter(is_plausible_rate)
    };
    let duration_rate = |ticks| count_rate((*exact_frames)?, ticks);
    let codec = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
        .ok()
        .map(|ctx| ctx.frame_rate())
        .filter(is_plausible_rate);
    // Prefer codec timing for indistinguishable short clips. r_frame_rate
    // can be the common timestamp base of several different frame durations.
    let rates = [
        codec,
        average,
        Some(stream.rate()).filter(is_plausible_rate),
    ];
    let mut candidates = Vec::new();
    for rate in rates.into_iter().flatten() {
        if !candidates.contains(&rate) {
            candidates.push(rate);
        }
    }

    const PREFIX: usize = 256;
    let limit = if stream.duration() > 0 {
        MAX_VIDEO_PACKETS
    } else {
        MAX_UNTIMED_PACKETS
    };
    let mut window = 32;
    let mut pts = Vec::with_capacity(PREFIX);
    let frames = stream.frames();
    // SAFETY: the stream owns live video parameters. FFmpeg copies video_delay
    // into AVCodecContext.has_b_frames.
    let mut reordered = unsafe { (*stream.parameters().as_ptr()).video_delay != 0 };
    let mut last_reference = 0;
    let mut last_dts = None;
    let mut monotonic = true;
    let mut last_pts = i64::MIN;
    let mut last_duration = 0;
    let mut eof = false;
    let mut packets = 0..MAX_PACKETS_PER_PROBE;
    loop {
        // Only read past a window to distinguish EOF at the final budget.
        // Earlier windows must leave the next video packet for continuation.
        while (pts.len() < window || window == limit) && packets.next().is_some() {
            let mut packet = ffmpeg::Packet::empty();
            match packet.read(&mut sample) {
                Ok(()) => {}
                Err(ffmpeg::Error::Eof) => {
                    eof = true;
                    break;
                }
                Err(_) => return Unprobed,
            }
            if packet.stream() == stream.index() {
                if pts.len() == window {
                    break;
                }
                // AVI can omit PTS even when the stream has reliable timing.
                // DTS is not presentation order for reordered pictures.
                let Some(ts) = packet.pts() else {
                    if let Some(avg) = average
                        && let Some(rate) = duration_rate(stream.duration())
                        && (f64::from(rate) - f64::from(avg)).abs() <= FPS_TOLERANCE
                    {
                        return Resolved(Some(avg));
                    }
                    return Unprobed;
                };
                // A new maximum starts a group in decode order. The B-frames
                // that follow it sort before that reference picture.
                if ts >= last_pts {
                    last_reference = pts.len();
                    last_pts = ts;
                    last_duration = packet.duration();
                } else {
                    reordered = true;
                }
                if let Some(dts) = packet.dts() {
                    monotonic &= last_dts.is_none_or(|prev| prev <= dts) && dts <= ts;
                    last_dts = Some(dts);
                }
                pts.push(ts);
            }
        }
        if !eof && packets.is_empty() {
            return Resolved(None);
        }
        if reordered {
            pts.sort_unstable();
        }
        // A fragmented movie may advertise only its first fragment. A
        // shorter read than advertised still indicates premature EOF.
        let complete_eof = eof && frames <= pts.len() as i64;
        let unknown_eof = eof && frames == 0;
        // Future PTS cannot precede a monotonic DTS. The smallest PTS-DTS
        // offset seen so far can still decrease on the next B-frame.
        // Without DTS, the previous reference group is complete.
        let prefix = if let Some(dts) = last_dts.filter(|_| monotonic) {
            pts.partition_point(|&ts| ts <= dts)
        } else {
            last_reference
        };
        // At unknown-count EOF, a cut before the first B-frame can leave
        // no PTS at or below DTS. Require holes confined to the last group
        // and corroborate short prefixes with the reference duration.
        if reordered
            && unknown_eof
            && let Some(rate) = codec
        {
            let grid = FrameGrid::new(tb, rate);
            let short_group = (pts.len() == 2 || last_reference + 1 < pts.len())
                && last_duration > 0
                && grid.matches(1, last_duration as u64);
            if (prefix >= 4 || short_group) && grid.missing_frames(&pts, Some(prefix)).is_some() {
                return Resolved(Some(rate));
            }
        }
        let complete = if reordered && !complete_eof {
            &pts[..prefix]
        } else {
            &pts[..]
        };
        let Some(&first) = complete.first() else {
            return Unprobed;
        };
        let intervals = complete.len() - 1;
        let span = complete[intervals].abs_diff(first);
        let fits = |rate: &ffmpeg::Rational| {
            let grid = FrameGrid::new(tb, *rate);
            if intervals == 0 {
                return complete_eof && last_duration > 0 && grid.matches(1, last_duration as u64);
            }
            complete
                .iter()
                .enumerate()
                .all(|(i, &ts)| grid.matches(i as i128, ts.abs_diff(first)))
        };
        candidates.retain(fits);
        // Even unanimous metadata may be stale. Two rates half an fps apart
        // must drift by two ticks before their rounding ranges are disjoint.
        let decisive = if let [rate] = candidates.as_slice() {
            let fps = f64::from(*rate);
            average.is_none_or(|avg| avg == *rate)
                && intervals as f64 * (1.0 / fps - 1.0 / (fps + FPS_TOLERANCE))
                    >= 2.0 * f64::from(tb)
        } else {
            false
        };
        if decisive || eof || window >= PREFIX {
            // Without independent timing, a nominal rate may just reflect
            // rounded PTS. Each endpoint can be off by half a tick.
            if codec.is_none() && average.is_none() {
                let ticks = span as f64;
                let scale = intervals as f64 / f64::from(tb);
                if span <= 1 || scale / (ticks - 1.0) - scale / (ticks + 1.0) > FPS_TOLERANCE {
                    return Resolved(None);
                }
            }
            // A partial sample can end anywhere in a cadence change, even
            // just one interval into it. Check both explanations against the
            // full duration, including the missing frames for an isolated gap.
            let ticks = stream.duration();
            let count = if complete_eof {
                pts.len() as i64
            } else {
                frames
            };
            let has_timing = count >= pts.len() as i64 && ticks > 0;
            let matches_stream = |grid: &FrameGrid, missing: i128| {
                has_timing && grid.matches(i128::from(count) + missing, ticks as u64)
            };
            let explains_gap = |rate| {
                let grid = FrameGrid::new(tb, rate);
                // Matroska may provide neither a frame count nor a duration.
                grid.missing_frames(complete, None).is_some_and(|missing| {
                    // A skip at the sample boundary may start a slower section.
                    // Require three more intervals on the shifted grid.
                    complete_eof
                        || (intervals >= 3
                            && grid.matches(
                                (intervals - 3) as i128 + missing,
                                complete[intervals - 3].abs_diff(first),
                            )
                            && (!has_timing || matches_stream(&grid, missing)))
                })
            };
            let prefix_rate = candidates.first().copied();
            if span == 0 {
                return Resolved(prefix_rate.or(average));
            }
            let gap_rate = || rates.into_iter().flatten().find(|&rate| explains_gap(rate));
            let measured = intervals as f64 / (span as f64 * f64::from(tb));
            // Matroska can lack stream timing and supply only a stale default
            // packet duration. Reordered movies may report decode durations.
            let observed_span = if complete_eof && (reordered || ticks <= 0) {
                presentation_span(complete, first, ticks)
            } else {
                None
            };
            // A rounded container average and the codec can describe the
            // same duration. Compare both on the stream clock.
            let consistent = prefix_rate.is_some_and(|rate| {
                let grid = FrameGrid::new(tb, rate);
                (!has_timing
                    || matches_stream(&grid, 0)
                    || observed_span
                        .is_some_and(|span| grid.matches(i128::from(count), span as u64)))
                    && average.is_none_or(|avg| {
                        avg == rate || matches_stream(&FrameGrid::new(tb, avg), 0)
                    })
            });
            // Continue conflicting samples before seeking or inferring cadence.
            let conflict = !eof
                && (!consistent || (!has_timing && rates.iter().flatten().any(|rate| !fits(rate))))
                && gap_rate().is_none();
            if conflict && window < limit {
                window = limit;
                continue;
            }
            if conflict
                && ticks > 0
                && let Some(rate) = duration_rate(ticks).or(average)
                && !fits(&rate)
            {
                let Some(end) = first.checked_add(ticks).filter(|&end| end > first) else {
                    return Resolved(None);
                };
                // Seek a few frames early even when the last frame is a keyframe.
                const SEEK_PREROLL_FRAMES: i64 = 8;
                let preroll = SEEK_PREROLL_FRAMES.rescale(rate.invert(), tb).max(1);
                let target = end.saturating_sub(preroll);
                let Some((tail, duration)) = tail_pts(&mut sample, stream.index(), target) else {
                    // An exhausted or failed probe cannot confirm either rate.
                    return Resolved(None);
                };
                // A reordered packet can carry a decode interval. Verify the
                // final frame against observed presentation intervals instead.
                let last = tail[tail.len() - 1];
                let packet_end_matches = !reordered
                    && duration > 0
                    && last
                        .checked_add(duration)
                        .is_some_and(|ts| ts.abs_diff(end) <= 1);
                let timing_count = exact_frames.or_else(|| {
                    if packet_end_matches && context.format().name().split(',').any(|s| s == "mov")
                    {
                        movie_timing_count(stream, complete, &tail, &FrameGrid::new(tb, rate))
                    } else {
                        None
                    }
                });
                let Some(timing_count) = timing_count else {
                    // Without an index, a rounded average must imply the
                    // same frame count as the prefix and the entire tail.
                    if let Some(prefix) = prefix_rate {
                        let grid = FrameGrid::new(tb, prefix);
                        let span = if reordered {
                            presentation_span(&tail, first, ticks).unwrap_or(ticks)
                        } else {
                            ticks
                        };
                        let total = grid.nearest_frame(span as u64);
                        let missing = grid.missing_frames(&tail, None).unwrap_or(0);
                        let tail_fits = if missing > 0 {
                            grid.matches(total - 1, last.abs_diff(first))
                        } else {
                            tail.iter().rev().enumerate().all(|(i, ts)| {
                                grid.matches(total - 1 - i as i128, ts.abs_diff(first))
                            })
                        };
                        if tail_fits
                            && total - missing > pts.len() as i128
                            && grid.matches(total, span as u64)
                            && FrameGrid::new(tb, rate).matches(total - missing, ticks as u64)
                        {
                            return Resolved(Some(prefix));
                        }
                    }
                    // Otherwise require a change of cadence and a verified end.
                    let Some(grid) = final_cadence(&tail) else {
                        return Resolved(None);
                    };
                    let prefix = prefix_rate.unwrap_or_else(|| ffmpeg::Rational::from(measured));
                    let unchanged =
                        FrameGrid::new(tb, prefix).matches(grid.divisor, grid.period as u64);
                    if unchanged {
                        return Resolved(None);
                    }
                    if reordered && let Some(span) = presentation_span(&tail, first, ticks) {
                        let count =
                            fragment_count(complete, &tail, &FrameGrid::new(tb, rate), ticks);
                        return Resolved(count.and_then(|n| count_rate(n, span)));
                    }
                    return Resolved(packet_end_matches.then_some(rate));
                };
                if packet_end_matches
                    || (reordered
                        && last < end
                        && tail.windows(2).any(|pair| {
                            pair[1].abs_diff(pair[0]).abs_diff(end.abs_diff(last)) <= 1
                        }))
                {
                    if let Some(prefix) = prefix_rate
                        && (Some(prefix) == codec || prefix == stream.rate())
                        && FrameGrid::new(tb, prefix).fits_indexed_cadence(
                            stream,
                            ticks,
                            timing_count,
                        )
                    {
                        return Resolved(Some(prefix));
                    }
                    return Resolved(Some(rate));
                }
                if reordered && let Some(span) = presentation_span(&tail, first, ticks) {
                    return Resolved(duration_rate(span));
                }
            }
            if let Some(rate) = prefix_rate {
                // At EOF the average can describe the decode duration while
                // every presentation timestamp fits a different constant grid.
                let grid = FrameGrid::new(tb, rate);
                if complete_eof
                    && frames > 0
                    && frames < count
                    && !consistent
                    && average.is_some_and(|avg| avg != rate)
                {
                    return Resolved(None);
                }
                // With one tick per frame a dropped frame can also fit a
                // fractional average within the timestamp rounding tolerance.
                if Some(rate) == average
                    && grid.period % grid.divisor != 0
                    && let Some(codec) = codec.filter(|&r| r != rate && explains_gap(r))
                {
                    return Resolved(Some(codec));
                }
                return Resolved(Some(rate));
            }
            if let Some(rate) = gap_rate() {
                return Resolved(Some(rate));
            }
            // A complete presentation span can confirm the stream duration
            // even when the advertised average was computed in decode order.
            let packet_span = (complete_eof && last_duration > 0)
                .then(|| span.checked_add(last_duration as u64))
                .flatten();
            if let Some(span) = observed_span
                && let Some(rate) = count_rate(pts.len() as u64, span)
            {
                // A millisecond clock can round the final PTS and interval
                // separately. Keep an integral rate only within one tick.
                let rounded = ffmpeg::Rational::from(f64::from(rate).round());
                if ticks <= 0
                    && is_plausible_rate(&rounded)
                    && FrameGrid::new(tb, rounded).matches(i128::from(count), span as u64)
                {
                    return Resolved(Some(rounded));
                }
                return Resolved(Some(rate));
            }
            if ticks > 0
                && packet_span.is_some_and(|end| end.abs_diff(ticks as u64) <= 1)
                && let Some(rate) = count_rate(pts.len() as u64, ticks)
            {
                return Resolved(Some(rate));
            }
            // A reordered packet can carry the decode interval instead of
            // the final presentation duration. Accept a verified stream average
            // if the remaining time fits an observed presentation interval.
            if let Some(rate) = average.filter(|&rate| {
                if !complete_eof {
                    return false;
                }
                let grid = FrameGrid::new(tb, rate);
                grid.matches(intervals as i128, span)
                    || packet_span.is_some_and(|end| grid.matches(i128::from(count), end))
                    || (matches_stream(&grid, 0)
                        && span < ticks as u64
                        && complete
                            .windows(2)
                            .any(|pair| pair[1].abs_diff(pair[0]) >= ticks as u64 - span))
            }) {
                return Resolved(Some(rate));
            }
            let rounded = ffmpeg::Rational::from(measured.round());
            if is_plausible_rate(&rounded) && fits(&rounded) {
                return Resolved(Some(rounded));
            }
            // A changing partial sample has no representative average.
            return Resolved(
                Some(ffmpeg::Rational::from(measured))
                    .filter(|r| is_plausible_rate(r) && (complete_eof || fits(r))),
            );
        }
        window *= 2;
    }
}

pub(super) fn stream_frame_rate(
    stream: &ffmpeg::Stream<'_>,
    codec: Option<ffmpeg::Rational>,
) -> Option<ffmpeg::Rational> {
    pick_frame_rate(Some(stream.rate()), Some(stream.avg_frame_rate()), codec)
}

/// A corroborated average avoids rounded nominal rates when AVI omits PTS.
fn pick_frame_rate(
    stream_r: Option<ffmpeg::Rational>,
    stream_avg: Option<ffmpeg::Rational>,
    codec: Option<ffmpeg::Rational>,
) -> Option<ffmpeg::Rational> {
    let codec = codec.filter(is_plausible_rate);
    let r = stream_r.filter(is_plausible_rate);
    let avg = stream_avg.filter(is_plausible_rate);
    if let (Some(nominal), Some(avg)) = (r, avg) {
        let corroborated =
            codec.is_some_and(|rate| (f64::from(rate) - f64::from(avg)).abs() <= FPS_TOLERANCE);
        if corroborated || (f64::from(avg) < 70.0 && f64::from(nominal) > 210.0) {
            return Some(avg);
        }
    }
    r.or(avg).or(codec)
}

#[cfg(test)]
mod tests {
    use super::{FrameRateProbe::Resolved, ffi, input, pick_frame_rate};
    use ffmpeg_next as ffmpeg;

    const R60: ffmpeg::Rational = ffmpeg::Rational(60, 1);
    const R30: ffmpeg::Rational = ffmpeg::Rational(30, 1);
    const NTSC: ffmpeg::Rational = ffmpeg::Rational(30000, 1001);
    const UNSET: ffmpeg::Rational = ffmpeg::Rational(0, 0);

    #[test]
    fn local_probe_paths_exclude_remote_authorities() {
        use std::path::Path;
        for (url, expected) in [
            ("file:relative.mkv", Some("relative.mkv")),
            ("file:///video.mkv", Some("/video.mkv")),
            ("file://localhost/video.mkv", Some("/video.mkv")),
            ("file://remotehost/share", None),
            ("file:////remotehost/share", None),
            ("https://localhost/video.mkv", None),
        ] {
            assert_eq!(super::local_path(Path::new(url)), expected.map(Path::new));
        }
    }

    #[test]
    fn movie_fragment_markers_must_be_checked_at_box_boundaries() {
        let accepts = |data: &[u8]| {
            super::verify_movie_boxes(std::io::Cursor::new(data), data.len() as u64).is_some()
        };
        // An extended-size mdat can contain either marker as ordinary payload.
        assert!(accepts(
            b"\0\0\0\x01mdat\0\0\0\0\0\0\0\x18mvexmoof\0\0\0\x08moov"
        ));
        assert!(!accepts(b"\0\0\0\x10moov\0\0\0\x08mvex"));
        assert!(!accepts(b"\0\0\0\x08moov\0\0\0\0moof"));
        assert!(!accepts(b"\0\0\0\x10moov\0\0\0\x10trak"));
    }

    #[test]
    fn quantized_gap_requires_one_skip_and_an_unchanged_grid() {
        let grid = super::FrameGrid::new(ffmpeg::Rational(1, 1000), R30);
        assert_eq!(grid.missing_frames(&[0, 33, 133, 167, 200], None), Some(2));
        assert_eq!(grid.missing_frames(&[0, 33, 67, 100, 133], None), None);
        assert_eq!(grid.missing_frames(&[0, 33, 100, 167, 200], None), None);
        assert_eq!(grid.missing_frames(&[0, 33, 100, 135, 167], None), None);
        assert_eq!(grid.missing_frames(&[0, 33, 100, 100, 133], None), None);
        // A short reorder group may lack the first or the second B-frame.
        for pts in [[0, 33, 133], [0, 67, 133]] {
            assert_eq!(grid.missing_frames(&pts, Some(1)), Some(2));
            assert_eq!(grid.missing_frames(&pts, None), None);
        }
        let reordered = [0, 33, 67, 100, 167, 233];
        assert_eq!(grid.missing_frames(&reordered, Some(4)), Some(2));
        assert_eq!(grid.missing_frames(&reordered, Some(5)), None);
    }

    #[test]
    fn matroska_timing_ignores_incomplete_reorder_tail_before_eof() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("reordered.mkv");
        crate::file_source::tests::write_h264_chapter(&path, 65, 0, 100, 3);
        // Packet 32 is a reference picture from beyond the first 32 frames.
        // Force a conflict even on demuxers that infer the correct rate.
        let mut context = input(&path).unwrap();
        let mut stream = context.stream_mut(0).unwrap();
        stream.set_rate((200, 1));
        stream.set_avg_frame_rate(UNSET);
        assert_eq!(
            super::probe_frame_rate(&context, &path),
            Resolved(Some(ffmpeg::Rational(100, 1)))
        );
    }

    #[test]
    fn vfr_uses_the_span_when_the_average_is_missing_or_stale() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vfr.mp4");
        crate::file_source::tests::write_vfr_movie(&path, "15360");
        let mut context = input(&path).unwrap();
        context.stream_mut(0).unwrap().set_rate(R60);
        // Without a local file, use the already open stream's average.
        let url = std::path::Path::new("pipe:0");
        assert_eq!(super::probe_frame_rate(&context, url), Resolved(Some(R30)));
        for avg in [UNSET, R60] {
            context.stream_mut(0).unwrap().set_avg_frame_rate(avg);
            assert_eq!(
                super::probe_frame_rate(&context, &path),
                Resolved(Some(R30))
            );
        }
    }

    #[test]
    fn fragmented_movie_needs_a_cadence_change_to_confirm_a_conflicting_average() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("constant.mp4");
        crate::file_source::tests::write_indexed(
            &path,
            "libx264",
            600,
            60,
            0,
            &[],
            &[("movflags", "frag_keyframe")],
            (1, 60),
            (60, 1),
            |i| i as i64,
            0,
        );
        let mut context = input(&path).unwrap();
        context.stream_mut(0).unwrap().set_avg_frame_rate(R30);
        assert_eq!(super::probe_frame_rate(&context, &path), Resolved(None));
    }

    #[test]
    fn stale_movie_duration_cannot_override_packet_timing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("retimed.mp4");
        crate::file_source::tests::write_h264_chapter(&path, 600, 0, 60, 3);
        for factor in [0.5, 2.0] {
            let mut context = input(&path).unwrap();
            let mut stream = context.stream_mut(0).unwrap();
            let ticks = (stream.duration() as f64 * factor) as i64;
            // SAFETY: the stream belongs to this live, exclusively borrowed context.
            unsafe { (*stream.as_mut_ptr()).duration = ticks };
            stream.set_avg_frame_rate(ffmpeg::Rational::from(60.0 / factor));
            assert_eq!(
                super::probe_frame_rate(&context, &path),
                Resolved(Some(R60))
            );
        }
    }

    #[test]
    fn pick_frame_rate_contract() {
        let cases = [
            (Some(NTSC), Some(R60), Some(R30), Some(NTSC)),
            (Some(R60), Some(NTSC), Some(R30), Some(NTSC)),
            (Some(UNSET), Some(R60), None, Some(R60)),
            (Some(ffmpeg::Rational(240, 1)), Some(NTSC), None, Some(NTSC)),
            (
                Some(ffmpeg::Rational(120, 1)),
                Some(R60),
                None,
                Some(ffmpeg::Rational(120, 1)),
            ),
            (
                Some(UNSET),
                Some(ffmpeg::Rational(0, 1)),
                Some(NTSC),
                Some(NTSC),
            ),
            (Some(UNSET), Some(UNSET), None, None),
            (None, None, None, None),
            (Some(ffmpeg::Rational(-1, 1)), Some(R30), None, Some(R30)),
            (
                Some(ffmpeg::Rational(90000, 1)),
                Some(ffmpeg::Rational(90000, 1)),
                Some(NTSC),
                Some(NTSC),
            ),
            (
                Some(ffmpeg::Rational(90000, 1)),
                Some(ffmpeg::Rational(90000, 1)),
                None,
                None,
            ),
        ];
        for (r, avg, codec, expected) in cases {
            assert_eq!(pick_frame_rate(r, avg, codec), expected);
        }
    }

    #[test]
    fn seekable_input_with_unknown_size_has_no_exact_count() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("seekable.mov");
        super::super::tests::write_mjpeg_60fps(&path);
        let mut context = input(&path).unwrap();
        let exact = |context: &ffmpeg::format::context::Input| {
            super::recording_metadata_from_context(context, super::FrameRateProbe::Unprobed)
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
        let video_frame_count = |stream: &ffmpeg::Stream<'_>, duration| {
            super::video_frame_count(stream, duration, super::stream_frame_rate(stream, None))
        };
        crate::init();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mjpeg60.mov");
        super::super::tests::write_mjpeg_60fps(&path);
        let mut context = input(&path).unwrap();
        let mut stream = context.stream_mut(0).unwrap();
        stream.set_rate(NTSC);
        stream.set_avg_frame_rate(NTSC);
        stream.set_time_base((1, 30000));
        // SAFETY: this test exclusively owns the demuxer and its stream.
        unsafe {
            (*stream.as_mut_ptr()).nb_frames = 48;
            (*stream.as_mut_ptr()).duration = 300300;
        }
        let longer = 100 * i64::from(ffi::AV_TIME_BASE);
        assert_eq!(video_frame_count(&stream, longer), Some(48));
        unsafe { (*stream.as_mut_ptr()).nb_frames = 0 };
        assert_eq!(video_frame_count(&stream, longer), Some(300));
        unsafe { (*stream.as_mut_ptr()).duration = ffi::AV_NOPTS_VALUE };
        assert_eq!(
            video_frame_count(&stream, 10 * i64::from(ffi::AV_TIME_BASE)),
            Some(300)
        );
        assert_eq!(video_frame_count(&stream, ffi::AV_NOPTS_VALUE), None);
        stream.set_rate(UNSET);
        stream.set_avg_frame_rate(UNSET);
        assert_eq!(video_frame_count(&stream, longer), None);
    }
}
