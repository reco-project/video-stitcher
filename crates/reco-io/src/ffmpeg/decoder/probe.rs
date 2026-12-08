//! Container and stream metadata inspection and chained-segment helpers.

use super::{DecodeError, ffmpeg, is_full_range, raw_i32_to_pix_fmt};
use crate::ffmpeg::ColorMetadata;
use ffmpeg::Rescale;
use ffmpeg::ffi;
use ffmpeg::format::Pixel;
use ffmpeg::format::input;
use ffmpeg::media::Type;
use std::path::{Path, PathBuf};

/// Range and colour metadata reported by a probed video stream.
pub(super) fn stream_color(stream: &ffmpeg::Stream<'_>) -> (bool, ColorMetadata) {
    let parameters = stream.parameters();
    // SAFETY: parameters owns a live AVCodecParameters for this video stream.
    let raw = unsafe { &*parameters.as_ptr() };
    let format = Pixel::from(raw_i32_to_pix_fmt(raw.format));
    (
        is_full_range(format, raw.color_range.into()),
        ColorMetadata::from_raw(raw.color_primaries, raw.color_trc, raw.color_space),
    )
}

/// Container metadata for chain compatibility checks, without decoding frames.
pub(crate) struct RecordingMetadata {
    pub frames: Option<u64>,
    /// Exact frame count when the container exposes a complete, strictly
    /// monotonic, non-discarding per-frame `AVIndexEntry` table.
    pub exact_frames: Option<u64>,
    pub size: (u32, u32),
    pub rate: Option<ffmpeg::Rational>,
    pub rotation: i32,
}

/// Exact frame count when `stream` provides a complete, strictly monotonic,
/// non-discarding per-frame `AVIndexEntry` table (e.g. MP4/MOV/AVI without
/// edit-list trim or partial fragmented `moov`/`sidx` counts).
pub(super) fn stream_full_frame_index_count(stream: &ffmpeg::Stream<'_>) -> Option<u64> {
    let nb_frames = stream.frames();
    if nb_frames <= 0 {
        return None;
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
        let mut first_ts: Option<i64> = None;
        let mut prev_ts: Option<i64> = None;
        let mut max_step: i64 = 0;
        for idx in 0..count {
            let entry = ffi::avformat_index_get_entry(st_ptr, idx);
            if entry.is_null() {
                return None;
            }
            let entry = &*entry;
            let flags = entry.flags();
            if entry.timestamp == ffi::AV_NOPTS_VALUE || (flags & ffi::AVINDEX_DISCARD_FRAME) != 0 {
                return None;
            }
            if idx == 0 {
                // Entry 0 must be a keyframe so ordinal 0 aligns with decoded frame 0.
                if (flags & ffi::AVINDEX_KEYFRAME) == 0 {
                    return None;
                }
                first_ts = Some(entry.timestamp);
            } else if let Some(prev) = prev_ts {
                if entry.timestamp <= prev {
                    return None;
                }
                max_step = max_step.max(entry.timestamp.saturating_sub(prev));
            }
            prev_ts = Some(entry.timestamp);
        }
        // Reject partial indexes such as fragmented MP4 with `global_sidx`, where
        // `moov` reports only the first fragment's `nb_frames` and index entries
        // while `stream.duration()` spans the full movie.
        let duration = stream.duration();
        if duration > 0 {
            let first = first_ts?;
            let last = prev_ts?;
            let margin = if count > 1 {
                max_step.saturating_mul(2)
            } else {
                let rate =
                    pick_frame_rate(Some(stream.rate()), Some(stream.avg_frame_rate()), None)?;
                let tb = stream.time_base();
                if tb.0 <= 0 || tb.1 <= 0 {
                    return None;
                }
                let one_frame = 1_i64.rescale(rate.invert(), tb);
                if one_frame == i64::MIN {
                    return None;
                }
                one_frame.max(1).saturating_mul(2)
            };
            let covered = last.checked_sub(first)?.saturating_add(margin);
            if covered < duration {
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
) -> Result<RecordingMetadata, DecodeError> {
    let stream = context
        .streams()
        .best(Type::Video)
        .ok_or(DecodeError::NoVideoStream)?;
    let parameters = stream.parameters();
    // SAFETY: parameters owns a live AVCodecParameters for this video stream.
    let size = unsafe {
        let parameters = &*parameters.as_ptr();
        (
            parameters.width.max(0) as u32,
            parameters.height.max(0) as u32,
        )
    };
    Ok(RecordingMetadata {
        frames: video_frame_count(&stream, context.duration()),
        exact_frames: stream_full_frame_index_count(&stream),
        size,
        rate: pick_frame_rate(Some(stream.rate()), Some(stream.avg_frame_rate()), None),
        rotation: stream_rotation(&stream),
    })
}

/// Read each recording independently for chain compatibility checks.
pub(crate) fn probe_recording(path: &Path) -> Result<RecordingMetadata, DecodeError> {
    ffmpeg::init()?;
    let context = input(path)?;
    recording_metadata_from_context(&context)
}

fn video_frame_count(stream: &ffmpeg::Stream<'_>, container_duration: i64) -> Option<u64> {
    if stream.frames() > 0 {
        return Some(stream.frames() as u64);
    }
    let rate = pick_frame_rate(Some(stream.rate()), Some(stream.avg_frame_rate()), None)?;
    let time_base = stream.time_base();
    let seconds = if stream.duration() > 0 && time_base.0 > 0 && time_base.1 > 0 {
        stream.duration() as f64 * time_base.0 as f64 / time_base.1 as f64
    } else if container_duration > 0 {
        container_duration as f64 / f64::from(ffi::AV_TIME_BASE)
    } else {
        return None;
    };
    let frames = (seconds * rate.0 as f64 / rate.1 as f64).round();
    (frames.is_finite() && frames > 0.0 && frames < u64::MAX as f64).then_some(frames as u64)
}

/// Exact video segment duration in microseconds, preferring the video stream's
/// own timeline so a longer audio track does not shift chained video PTS.
pub(super) fn segment_duration_us(
    stream: &ffmpeg::Stream<'_>,
    container_duration: i64,
) -> Option<i64> {
    let time_base = stream.time_base();
    if stream.duration() > 0 && time_base.0 > 0 && time_base.1 > 0 {
        let us = stream.duration().rescale_with(
            time_base,
            ffmpeg::util::mathematics::rescale::TIME_BASE,
            ffmpeg::Rounding::Zero,
        );
        if us > 0 && us != i64::MIN {
            return Some(us);
        }
    }
    if stream.frames() > 0
        && let Some(rate) =
            pick_frame_rate(Some(stream.rate()), Some(stream.avg_frame_rate()), None)
    {
        let us = stream.frames().rescale_with(
            rate.invert(),
            ffmpeg::util::mathematics::rescale::TIME_BASE,
            ffmpeg::Rounding::Zero,
        );
        if us > 0 && us != i64::MIN {
            return Some(us);
        }
    }
    (container_duration > 0).then_some(container_duration)
}

pub(super) struct ChainProbe {
    pub durations_us: Vec<Option<i64>>,
    pub full_range: bool,
    pub color: ColorMetadata,
}

/// Validate all segments in a chain for compatible colour metadata and gather
/// per-segment video durations. Reuses `open_context` at `open_index` to avoid
/// opening that segment twice.
pub(super) fn probe_chain(
    paths: &[PathBuf],
    open_index: usize,
    open_context: &ffmpeg::format::context::Input,
) -> Result<ChainProbe, DecodeError> {
    let mut durations_us = Vec::with_capacity(paths.len());
    let probe_segment = |path: &Path, context: &ffmpeg::format::context::Input| {
        let stream = context
            .streams()
            .best(Type::Video)
            .ok_or(DecodeError::NoVideoStream)?;
        let duration = segment_duration_us(&stream, context.duration());
        if duration.is_none() {
            log::warn!(
                "Chained decode: duration unknown for {}; cross-segment seek may be unavailable",
                path.display()
            );
        }
        Ok::<_, DecodeError>((stream_color(&stream), duration))
    };
    let probe_at = |index: usize| {
        let path = &paths[index];
        let result = if index == open_index {
            probe_segment(path, open_context)
        } else {
            input(path)
                .map_err(DecodeError::from)
                .and_then(|context| probe_segment(path, &context))
        };
        result.map_err(|error| {
            DecodeError::Ffmpeg(format!("chained segment {}: {error}", path.display()))
        })
    };

    let first = &paths[0];
    let ((full_range, mut color), duration) = probe_at(0)?;
    durations_us.push(duration);
    for (index, path) in paths.iter().enumerate().skip(1) {
        let ((segment_range, segment_color), duration) = probe_at(index)?;
        durations_us.push(duration);
        if segment_range != full_range {
            return Err(DecodeError::ConversionError(format!(
                "segment color ranges differ ({} and {})",
                first.display(),
                path.display()
            )));
        }
        let compatible = color
            .matches_description(segment_color)
            .map_err(DecodeError::ConversionError)?;
        if !compatible {
            return Err(DecodeError::ConversionError(format!(
                "segment color metadata differ ({}: {color}; {}: {segment_color})",
                first.display(),
                path.display()
            )));
        }
        color = color.or(segment_color);
    }
    Ok(ChainProbe {
        durations_us,
        full_range,
        color,
    })
}

/// Upper bound for a believable source frame rate. High-speed phone modes
/// reach 960fps; a 90000/1 rational is a demuxer surfacing its 90kHz time
/// base as `r_frame_rate`, not a camera.
const MAX_SANE_FPS: f64 = 1000.0;

/// FFmpeg reports "unset" as 0/0 or 0/1; anything non-positive or above
/// [`MAX_SANE_FPS`] is a placeholder or time-base artifact, not a rate.
pub(super) fn is_plausible_rate(r: &ffmpeg::Rational) -> bool {
    r.0 > 0 && r.1 > 0 && (r.0 as f64 / r.1 as f64) <= MAX_SANE_FPS
}

/// Pick the frame rate, nominal first, mirroring FFmpeg's own
/// `av_guess_frame_rate`: container `r_frame_rate` (for MP4 the demuxer
/// derives it from packet durations and snaps to the standard-rate table,
/// so it reads 30000/1001 where a raw measured average would read
/// 13455000/448949), then `avg_frame_rate`, then the codec context (needs
/// bitstream VUI timing). The `avg < 70 && r > 210` guard is ported from
/// av_guess_frame_rate: an r that high with a sane avg is a field or
/// telecine rate, not a picture rate.
pub(super) fn pick_frame_rate(
    stream_r: Option<ffmpeg::Rational>,
    stream_avg: Option<ffmpeg::Rational>,
    codec: Option<ffmpeg::Rational>,
) -> Option<ffmpeg::Rational> {
    let as_fps = |r: &ffmpeg::Rational| r.0 as f64 / r.1 as f64;
    let r = stream_r.filter(is_plausible_rate);
    let avg = stream_avg.filter(is_plausible_rate);
    match (r, avg) {
        (Some(r), Some(avg)) if as_fps(&avg) < 70.0 && as_fps(&r) > 210.0 => Some(avg),
        (Some(r), _) => Some(r),
        (None, Some(avg)) => Some(avg),
        (None, None) => codec.filter(is_plausible_rate),
    }
}

#[cfg(test)]
mod tests {
    use super::{ffi, input, pick_frame_rate, video_frame_count};
    use ffmpeg_next as ffmpeg;

    const R60: ffmpeg::Rational = ffmpeg::Rational(60, 1);
    const R30: ffmpeg::Rational = ffmpeg::Rational(30, 1);
    const NTSC: ffmpeg::Rational = ffmpeg::Rational(30000, 1001);
    const UNSET: ffmpeg::Rational = ffmpeg::Rational(0, 0);

    #[test]
    fn prefers_nominal_r_frame_rate() {
        // r is the demuxer's measured-then-snapped rate (30000/1001), avg
        // the raw average; nominal wins per av_guess_frame_rate.
        assert_eq!(
            pick_frame_rate(Some(NTSC), Some(R60), Some(R30)),
            Some(NTSC)
        );
    }

    #[test]
    fn falls_back_to_avg_frame_rate_when_r_unset() {
        assert_eq!(pick_frame_rate(Some(UNSET), Some(R60), None), Some(R60));
    }

    #[test]
    fn telecine_guard_prefers_sane_avg_over_field_rate() {
        // Ported av_guess_frame_rate guard: r=240 with avg=29.97 is a
        // field/telecine rate, not the picture rate.
        let field = ffmpeg::Rational(240, 1);
        assert_eq!(pick_frame_rate(Some(field), Some(NTSC), None), Some(NTSC));
        // r=120 is under the 210 threshold: a real high-speed rate wins.
        let r120 = ffmpeg::Rational(120, 1);
        assert_eq!(pick_frame_rate(Some(r120), Some(R60), None), Some(r120));
    }

    #[test]
    fn falls_back_to_codec_context_last() {
        assert_eq!(
            pick_frame_rate(Some(UNSET), Some(ffmpeg::Rational(0, 1)), Some(NTSC)),
            Some(NTSC)
        );
    }

    #[test]
    fn none_when_everything_is_unset() {
        assert_eq!(pick_frame_rate(Some(UNSET), Some(UNSET), None), None);
        assert_eq!(pick_frame_rate(None, None, None), None);
    }

    #[test]
    fn rejects_negative_rationals() {
        assert_eq!(
            pick_frame_rate(Some(ffmpeg::Rational(-1, 1)), Some(R30), None),
            Some(R30)
        );
    }

    /// A timing-less stream surfaces its 90kHz time base as r_frame_rate;
    /// trusting it would size the encoder at 90000fps, far worse than the
    /// old wrong-but-sane 30fps default.
    #[test]
    fn rejects_time_base_artifact_rates() {
        let tb = ffmpeg::Rational(90000, 1);
        assert_eq!(pick_frame_rate(Some(tb), Some(tb), Some(NTSC)), Some(NTSC));
        assert_eq!(pick_frame_rate(Some(tb), Some(tb), None), None);
    }

    #[test]
    fn frame_count_prefers_video_metadata_and_preserves_unknowns() {
        ffmpeg::init().unwrap();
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
        let longer_audio_duration = 100 * i64::from(ffi::AV_TIME_BASE);
        assert_eq!(video_frame_count(&stream, longer_audio_duration), Some(48));
        unsafe {
            (*stream.as_mut_ptr()).nb_frames = 0;
        }
        assert_eq!(video_frame_count(&stream, longer_audio_duration), Some(300));
        unsafe {
            (*stream.as_mut_ptr()).duration = ffi::AV_NOPTS_VALUE;
        }
        assert_eq!(
            video_frame_count(&stream, 10 * i64::from(ffi::AV_TIME_BASE)),
            Some(300)
        );
        assert_eq!(video_frame_count(&stream, ffi::AV_NOPTS_VALUE), None);
        stream.set_rate(UNSET);
        stream.set_avg_frame_rate(UNSET);
        assert_eq!(video_frame_count(&stream, longer_audio_duration), None);
    }
}
