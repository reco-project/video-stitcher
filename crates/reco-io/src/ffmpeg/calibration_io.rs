//! Calibration-related I/O helpers.
//!
//! Provides video probing, frame extraction, and audio extraction for
//! the calibration workflow. These functions wrap the low-level
//! [`VideoDecoder`] with the specific
//! access patterns that calibration needs (random-access frames at
//! computed indices, short audio segments for sync detection).
//!
//! Previously these lived as private functions in the CLI. They are
//! now public so that any consumer can use them without copying the
//! CLI's code.

use std::path::Path;

use reco_core::source::Yuv420pFrame;
use thiserror::Error;

use super::decoder::{DecodeError, VideoDecoder};

/// Errors from calibration I/O operations. `Clone + Send + Sync`
/// so they can cross the calibration-worker-thread boundary.
#[derive(Debug, Clone, Error)]
pub enum CalibrationIoError {
    /// Frame-index selection requires usable video timing.
    #[error("video frame rate is unknown; cannot select calibration frames by time")]
    UnknownFrameRate,
    /// No decoded image is within half a frame interval of the requested index's time.
    #[error("calibration frame {0} is unavailable at its expected time")]
    FrameUnavailable(u64),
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
    /// Frame width in pixels (at source resolution or downscaled to fit `max_side`).
    pub width: u32,
    /// Frame height in pixels (at source resolution or downscaled to fit `max_side`).
    pub height: u32,
    /// Presentation timestamp in microseconds.
    pub timestamp_us: i64,
}

/// Video metadata needed for calibration frame selection.
///
/// Probed from a video file without decoding any frames. This is
/// the I/O-side complement to
/// [`reco_calibrate::pipeline::VideoInfo`](https://docs.rs/reco-calibrate).
#[derive(Debug, Clone)]
pub struct VideoProbe {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Frames per second.
    pub fps: f64,
    /// Estimated total frame count (from duration * fps).
    pub total_frames: u64,
}

/// Probe a video file for calibration-relevant metadata.
///
/// Opens the file just long enough to read stream info, then closes
/// it. This replaces the common pattern of opening a `VideoDecoder`,
/// reading width/height/fps/duration, and immediately dropping it.
pub fn probe_video(path: &Path) -> Result<VideoProbe, CalibrationIoError> {
    let decoder = VideoDecoder::open(path)?;
    let fps = decoder.fps().ok_or(CalibrationIoError::UnknownFrameRate)?;
    let total_frames = decoder
        .duration_secs()
        .map(|d| (d * fps) as u64)
        .unwrap_or((fps * 60.0) as u64);

    Ok(VideoProbe {
        width: decoder.width(),
        height: decoder.height(),
        fps,
        total_frames,
    })
}

/// Extract YUV420P frames from a video at specific frame indices.
///
/// Seeks to each frame index (converted to seconds via the video's
/// frame rate) and decodes a single frame. When the underlying stream is not
/// seekable (for example a pipe, FIFO, or GVFS/FUSE mount), steps through the
/// stream sequentially in a single pass instead of failing on seek. Returns one
/// frame per requested index in the same order, including duplicates. An index
/// with no image within half a frame interval of its expected time returns
/// [`CalibrationIoError::FrameUnavailable`], rather than substituting the last
/// image or shifting subsequent pairs.
///
/// This is the I/O complement to
/// [`CalibrationPipeline::frame_indices()`](https://docs.rs/reco-calibrate).
pub fn extract_frames(
    video_path: &Path,
    frame_indices: &[u64],
) -> Result<Vec<Yuv420pFrame>, CalibrationIoError> {
    extract_selected(video_path, frame_indices, Ok, |_, _| {})
}

/// Extract tightly packed 8-bit luma frames at specific frame indices,
/// downscaling frames whose larger dimension exceeds `max_side` during
/// extraction using FFmpeg `swscale` area averaging.
///
/// This bounds memory and resize work for high-resolution (e.g. 8K+) sources
/// while preserving aspect ratio, timestamps, and exact half-frame-interval
/// index matching semantics (including single-pass sequential fallback for
/// non-seekable streams). Frames already within `max_side` are returned
/// unscaled without copying their luma plane. `on_frame` is invoked with
/// monotonically increasing `(completed, total)` counts as frames are extracted.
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

/// Compute aspect-preserving target dimensions bounded by `max_side`.
fn scaled_luma_dimensions(width: u32, height: u32, max_side: u32) -> (u32, u32) {
    let largest = width.max(height);
    if largest <= max_side {
        return (width, height);
    }
    let largest64 = u64::from(largest);
    let max64 = u64::from(max_side);
    let dst_w = ((u64::from(width) * max64 + largest64 / 2) / largest64).max(1) as u32;
    let dst_h = ((u64::from(height) * max64 + largest64 / 2) / largest64).max(1) as u32;
    (dst_w, dst_h)
}

#[derive(Default)]
struct LumaDownscaler {
    key: Option<(u32, u32, u32, u32)>,
    ctx: Option<ffmpeg_next::software::scaling::Context>,
}

impl LumaDownscaler {
    fn scale(&mut self, yuv: Yuv420pFrame, max_side: u32) -> Result<LumaImage, CalibrationIoError> {
        let (src_w, src_h) = (yuv.width, yuv.height);
        let (dst_w, dst_h) = scaled_luma_dimensions(src_w, src_h, max_side);
        if (dst_w, dst_h) == (src_w, src_h) {
            return Ok(LumaImage {
                y: yuv.y,
                width: src_w,
                height: src_h,
                timestamp_us: yuv.timestamp_us,
            });
        }

        let key = (src_w, src_h, dst_w, dst_h);
        if self.key != Some(key) {
            let ctx = ffmpeg_next::software::scaling::Context::get(
                ffmpeg_next::format::Pixel::GRAY8,
                src_w,
                src_h,
                ffmpeg_next::format::Pixel::GRAY8,
                dst_w,
                dst_h,
                ffmpeg_next::software::scaling::Flags::AREA,
            )
            .map_err(|e| {
                CalibrationIoError::Decode(DecodeError::ConversionError(format!(
                    "create luma scaler {src_w}x{src_h} -> {dst_w}x{dst_h}: {e}"
                )))
            })?;
            self.ctx = Some(ctx);
            self.key = Some(key);
        }

        let expected_src = src_w as usize * src_h as usize;
        if yuv.y.len() < expected_src {
            return Err(CalibrationIoError::Decode(DecodeError::ConversionError(
                format!(
                    "truncated luma plane: got {} bytes for {src_w}x{src_h}",
                    yuv.y.len()
                ),
            )));
        }

        let mut src_frame =
            ffmpeg_next::frame::Video::new(ffmpeg_next::format::Pixel::GRAY8, src_w, src_h);
        let src_stride = src_frame.stride(0);
        let src_data = src_frame.data_mut(0);
        for row in 0..src_h as usize {
            let src_start = row * src_w as usize;
            let dst_start = row * src_stride;
            src_data[dst_start..dst_start + src_w as usize]
                .copy_from_slice(&yuv.y[src_start..src_start + src_w as usize]);
        }

        let mut dst_frame =
            ffmpeg_next::frame::Video::new(ffmpeg_next::format::Pixel::GRAY8, dst_w, dst_h);
        self.ctx
            .as_mut()
            .expect("scaler initialized above")
            .run(&src_frame, &mut dst_frame)
            .map_err(|e| {
                CalibrationIoError::Decode(DecodeError::ConversionError(format!(
                    "downscale luma {src_w}x{src_h} -> {dst_w}x{dst_h}: {e}"
                )))
            })?;

        let dst_stride = dst_frame.stride(0);
        let dst_data = dst_frame.data(0);
        let mut y = Vec::with_capacity(dst_w as usize * dst_h as usize);
        for row in 0..dst_h as usize {
            let start = row * dst_stride;
            y.extend_from_slice(&dst_data[start..start + dst_w as usize]);
        }

        Ok(LumaImage {
            y,
            width: dst_w,
            height: dst_h,
            timestamp_us: yuv.timestamp_us,
        })
    }
}

fn extract_selected<T: Clone>(
    video_path: &Path,
    frame_indices: &[u64],
    mut map_frame: impl FnMut(Yuv420pFrame) -> Result<T, CalibrationIoError>,
    mut on_frame: impl FnMut(usize, usize),
) -> Result<Vec<T>, CalibrationIoError> {
    let mut decoder = VideoDecoder::open(video_path)?;
    let fps = decoder.fps().ok_or(CalibrationIoError::UnknownFrameRate)?;
    if frame_indices.is_empty() {
        return Ok(Vec::new());
    }
    let total_frames = frame_indices.len();
    if !decoder.is_seekable() {
        log::info!(
            "Calibration frame extraction: {} is not seekable; stepping sequentially",
            video_path.display()
        );
        return extract_frames_sequential(
            &mut decoder,
            fps,
            frame_indices,
            0,
            total_frames,
            &mut map_frame,
            &mut on_frame,
        );
    }

    let mut frames = Vec::with_capacity(total_frames);
    let half_frame = 0.5 / fps;

    for (pos, &target_idx) in frame_indices.iter().enumerate() {
        let target_secs = target_idx as f64 / fps;
        decoder.seek_to_secs(target_secs)?;

        let mut selected = None;
        while let Some(yuv) = decoder.next_frame()? {
            let frame_time = yuv.timestamp_us as f64 / 1_000_000.0;
            if frame_time >= target_secs - half_frame {
                if frame_time <= target_secs + half_frame {
                    selected = Some(map_frame(yuv)?);
                }
                break;
            }
        }
        frames.push(selected.ok_or(CalibrationIoError::FrameUnavailable(target_idx))?);
        on_frame(frames.len(), total_frames);

        // If seek_to_secs discovered at runtime that the stream is non-seekable
        // (e.g. a GVFS mount returning ESPIPE), collect the rest in one sequential pass.
        if !decoder.is_seekable() && pos + 1 < total_frames {
            let remaining = &frame_indices[pos + 1..];
            let tail = if remaining.iter().all(|&idx| idx > target_idx) {
                extract_frames_sequential(
                    &mut decoder,
                    fps,
                    remaining,
                    frames.len(),
                    total_frames,
                    &mut map_frame,
                    &mut on_frame,
                )?
            } else {
                drop(decoder);
                let mut fresh = VideoDecoder::open(video_path)?;
                extract_frames_sequential(
                    &mut fresh,
                    fps,
                    remaining,
                    frames.len(),
                    total_frames,
                    &mut map_frame,
                    &mut on_frame,
                )?
            };
            frames.extend(tail);
            break;
        }
    }

    Ok(frames)
}

/// Collect every requested index in a single sequential pass over `decoder`,
/// preserving requested order, duplicate indices, and exact half-frame-interval
/// matching semantics.
fn extract_frames_sequential<T: Clone>(
    decoder: &mut VideoDecoder,
    fps: f64,
    frame_indices: &[u64],
    completed_base: usize,
    total_frames: usize,
    map_frame: &mut impl FnMut(Yuv420pFrame) -> Result<T, CalibrationIoError>,
    on_frame: &mut impl FnMut(usize, usize),
) -> Result<Vec<T>, CalibrationIoError> {
    let mut targets = frame_indices.to_vec();
    targets.sort_unstable();
    targets.dedup();

    let mut remaining_uses: std::collections::HashMap<u64, usize> =
        std::collections::HashMap::with_capacity(frame_indices.len());
    for &idx in frame_indices {
        *remaining_uses.entry(idx).or_insert(0) += 1;
    }

    let half_frame = 0.5 / fps;
    let mut found: Vec<Option<T>> = vec![None; targets.len()];
    let mut next_target = 0usize;
    let mut completed = completed_base;

    while next_target < targets.len() {
        let Some(yuv) = decoder.next_frame()? else {
            break;
        };
        let frame_time = yuv.timestamp_us as f64 / 1_000_000.0;

        while next_target < targets.len() {
            let target_secs = targets[next_target] as f64 / fps;
            if frame_time > target_secs + half_frame {
                next_target += 1;
            } else {
                break;
            }
        }

        let mut mapped: Option<T> = None;
        while next_target < targets.len() {
            let target_secs = targets[next_target] as f64 / fps;
            if frame_time < target_secs - half_frame {
                break;
            }
            if frame_time <= target_secs + half_frame {
                if mapped.is_none() {
                    mapped = Some(map_frame(yuv.clone())?);
                }
                found[next_target] = mapped.clone();
                let uses = remaining_uses
                    .get(&targets[next_target])
                    .copied()
                    .unwrap_or(1);
                completed = (completed + uses).min(total_frames);
                on_frame(completed, total_frames);
            }
            next_target += 1;
        }
    }

    let mut by_index: std::collections::HashMap<u64, T> = targets
        .into_iter()
        .zip(found)
        .filter_map(|(idx, frame)| frame.map(|f| (idx, f)))
        .collect();

    let mut frames = Vec::with_capacity(frame_indices.len());
    for &target_idx in frame_indices {
        let uses = remaining_uses.get_mut(&target_idx).expect("counted above");
        *uses -= 1;
        let frame = if *uses == 0 {
            by_index.remove(&target_idx)
        } else {
            by_index.get(&target_idx).cloned()
        }
        .ok_or(CalibrationIoError::FrameUnavailable(target_idx))?;
        frames.push(frame);
    }

    Ok(frames)
}

/// FFmpeg protocol prefixes that must be rejected when passing paths to the
/// decoder. These could trigger network requests or read from arbitrary sources.
const FORBIDDEN_PATH_PREFIXES: &[&str] = &["http://", "https://", "concat:", "pipe:", "data:"];

/// Decoded mono PCM audio window anchored to the video stream's timeline.
#[derive(Debug, Clone)]
pub struct AudioWindow {
    /// Mono 16-bit signed PCM samples at the requested sample rate.
    pub samples: Vec<i16>,
    /// Presentation timestamp of `samples[0]` in seconds relative to video frame 0
    /// (`audio_pts - video_start_pts`). Preserves nonzero audio/video track start
    /// offsets and exact packet-boundary seek positions.
    pub start_secs: f64,
}

fn stream_start_secs(stream: &ffmpeg_next::Stream<'_>) -> f64 {
    let start = stream.start_time();
    let tb = stream.time_base();
    if start == ffmpeg_next::ffi::AV_NOPTS_VALUE || tb.0 <= 0 || tb.1 <= 0 {
        0.0
    } else {
        start as f64 * f64::from(tb)
    }
}

/// Whether an FFmpeg seek or post-seek read error indicates a non-seekable stream/filesystem
/// (`ESPIPE`, `EOPNOTSUPP`, `ENOTSUP`, `ENOSYS`, or `EOF` on a non-seekable `AVIOContext`)
/// or an unindexed container where reopening and decoding sequentially can recover.
fn is_audio_seek_fallback_error(error: ffmpeg_next::Error, pb_seekable: bool) -> bool {
    super::decoder::is_non_seekable_seek_error(error, pb_seekable)
        || matches!(
            error,
            ffmpeg_next::Error::InvalidData
                | ffmpeg_next::Error::Unknown
                | ffmpeg_next::Error::Other {
                    errno: ffmpeg_next::error::EINVAL,
                }
        )
}

/// Read any negative sticky I/O error latched on FFmpeg's `AVIOContext` (ignoring `AVERROR_EOF`).
fn avio_error(ictx: &ffmpeg_next::format::context::Input) -> Option<ffmpeg_next::Error> {
    // SAFETY: `ictx` is a live AVFormatContext owned by the caller.
    let code = unsafe {
        let pb = (*ictx.as_ptr()).pb;
        if pb.is_null() { 0 } else { (*pb).error }
    };
    (code < 0 && code != ffmpeg_next::ffi::AVERROR_EOF).then(|| ffmpeg_next::Error::from(code))
}

enum AudioWindowAttempt {
    Window(AudioWindow),
    RetrySequential(String),
}

/// Extract a mono PCM audio window from a video file covering video-timeline
/// `[start_secs, start_secs + duration_secs)` at `sample_rate` Hz.
///
/// Decodes in-process via FFmpeg and returns both the PCM samples and the exact
/// video-relative presentation timestamp (`AudioWindow::start_secs`) of sample 0,
/// accounting for nonzero audio-track and video-track start PTS.
///
/// When the underlying input is non-seekable (such as a pipe, FIFO, or GVFS/FUSE
/// mount returning `ESPIPE`), or when a container seek fails on an unindexed stream,
/// cleanly falls back to sequential decoding from the start (reopening first if a
/// runtime seek failed so corrupted demuxer or latched `AVIOContext` error state is
/// discarded).
pub fn extract_audio_window(
    video_path: &Path,
    start_secs: f64,
    duration_secs: f64,
    sample_rate: u32,
) -> Result<AudioWindow, CalibrationIoError> {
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
    let path_str = video_path
        .to_str()
        .ok_or_else(|| CalibrationIoError::AudioExtraction("non-UTF8 path".into()))?;

    // Reject paths that would be interpreted as ffmpeg protocols/URLs.
    let lower = path_str.to_ascii_lowercase();
    for prefix in FORBIDDEN_PATH_PREFIXES {
        if lower.starts_with(prefix) {
            return Err(CalibrationIoError::AudioExtraction(format!(
                "path must be a local file, got forbidden prefix '{prefix}'"
            )));
        }
    }

    crate::init();

    let source_label = video_path.display().to_string();
    extract_audio_window_from_opener(
        &source_label,
        || {
            ffmpeg_next::format::input(video_path)
                .map_err(|e| CalibrationIoError::AudioExtraction(format!("open input: {e}")))
        },
        start_secs,
        duration_secs,
        sample_rate,
    )
}

fn extract_audio_window_from_opener<F>(
    source_label: &str,
    mut open_input: F,
    start_secs: f64,
    duration_secs: f64,
    sample_rate: u32,
) -> Result<AudioWindow, CalibrationIoError>
where
    F: FnMut() -> Result<ffmpeg_next::format::context::Input, CalibrationIoError>,
{
    let first_ctx = open_input()?;
    match extract_audio_window_attempt(
        first_ctx,
        source_label,
        start_secs,
        duration_secs,
        sample_rate,
        true,
    )? {
        AudioWindowAttempt::Window(window) => Ok(window),
        AudioWindowAttempt::RetrySequential(reason) => {
            log::info!(
                "Calibration audio extraction: seek on {source_label} failed ({reason}); reopening for sequential decode"
            );
            let reopened = open_input()?;
            match extract_audio_window_attempt(
                reopened,
                source_label,
                start_secs,
                duration_secs,
                sample_rate,
                false,
            )? {
                AudioWindowAttempt::Window(window) => Ok(window),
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
    mut ictx: ffmpeg_next::format::context::Input,
    source_label: &str,
    start_secs: f64,
    duration_secs: f64,
    sample_rate: u32,
    allow_seek: bool,
) -> Result<AudioWindowAttempt, CalibrationIoError> {
    use ffmpeg_next as ffmpeg;
    use ffmpeg_next::format::Sample;
    use ffmpeg_next::format::sample::Type;

    let video_start_secs = ictx
        .streams()
        .best(ffmpeg::media::Type::Video)
        .map(|s| stream_start_secs(&s))
        .unwrap_or(0.0);

    let (audio_index, audio_tb, audio_start_secs, codec_params) = {
        let stream = ictx
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .ok_or_else(|| CalibrationIoError::NoAudio(source_label.to_owned()))?;
        (
            stream.index(),
            stream.time_base(),
            stream_start_secs(&stream),
            stream.parameters(),
        )
    };

    let mut decoder = ffmpeg::codec::context::Context::from_parameters(codec_params)
        .and_then(|ctx| ctx.decoder().audio())
        .map_err(|e| CalibrationIoError::AudioExtraction(format!("open audio decoder: {e}")))?;

    let window_start_pts = video_start_secs + start_secs;
    let window_end_pts = window_start_pts + duration_secs;

    // Hybrid seek: fast container seek 0.25s before target when seeking past the start,
    // then sample-accurate trim on decoded PTS. Skip seeking when the I/O context is
    // non-seekable (FIFO/pipe), and cleanly reopen + decode sequentially on runtime
    // ESPIPE / non-seekable / unindexed seek failures.
    const SEEK_PREROLL_SECS: f64 = 0.25;
    let mut attempted_seek = false;
    if allow_seek && start_secs > SEEK_PREROLL_SECS {
        let pb_seekable = super::decoder::is_input_seekable(&ictx);
        if !pb_seekable {
            log::info!(
                "Calibration audio extraction: {source_label} is not seekable; decoding sequentially"
            );
        } else {
            let seek_secs = (window_start_pts - SEEK_PREROLL_SECS).max(0.0);
            let seek_ts = (seek_secs * f64::from(ffmpeg::ffi::AV_TIME_BASE)).round() as i64;
            match ictx.seek(seek_ts, ..seek_ts) {
                Ok(()) => {
                    attempted_seek = true;
                }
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

    let sr_f64 = f64::from(sample_rate);
    let max_samples = ((duration_secs * sr_f64).ceil() as usize).max(1);
    let mut samples: Vec<i16> = Vec::with_capacity(max_samples.min(1_048_576));
    let mut actual_start_secs: Option<f64> = None;

    let mut resampler: Option<ffmpeg::software::resampling::Context> = None;
    let mut cursor_pts_secs: Option<f64> = None;
    let mut expected_input_pts_secs: Option<f64> = None;
    let mut done = false;

    const GAP_TOLERANCE_SECS: f64 = 0.020;

    let new_output_frame = |nb_samples: usize| -> ffmpeg::frame::Audio {
        let mut frame = ffmpeg::frame::Audio::new(
            Sample::I16(Type::Packed),
            nb_samples.max(1),
            ffmpeg::ChannelLayout::MONO,
        );
        frame.set_rate(sample_rate);
        frame
    };

    let append_resampled = |chunk: &[i16],
                            cursor_pts: &mut f64,
                            samples: &mut Vec<i16>,
                            actual_start: &mut Option<f64>|
     -> bool {
        if chunk.is_empty() {
            return false;
        }
        let chunk_start_video = *cursor_pts - video_start_secs;
        let chunk_end_video = chunk_start_video + chunk.len() as f64 / sr_f64;
        *cursor_pts += chunk.len() as f64 / sr_f64;

        if chunk_end_video <= start_secs {
            return false;
        }
        let skip = if chunk_start_video < start_secs {
            ((start_secs - chunk_start_video) * sr_f64).ceil().max(0.0) as usize
        } else {
            0
        };
        if skip >= chunk.len() {
            return false;
        }
        let first_video_secs = chunk_start_video + skip as f64 / sr_f64;
        if first_video_secs >= start_secs + duration_secs {
            return true;
        }
        let remaining_by_time = (((start_secs + duration_secs) - first_video_secs) * sr_f64)
            .ceil()
            .max(0.0) as usize;
        let remaining_by_cap = max_samples.saturating_sub(samples.len());
        let take = (chunk.len() - skip)
            .min(remaining_by_time)
            .min(remaining_by_cap);
        if take > 0 {
            if actual_start.is_none() {
                *actual_start = Some(first_video_secs);
            }
            samples.extend_from_slice(&chunk[skip..skip + take]);
        }
        samples.len() >= max_samples || chunk_end_video >= start_secs + duration_secs
    };

    let flush_resampler = |resampler: &mut Option<ffmpeg::software::resampling::Context>,
                           cursor_pts_secs: &mut Option<f64>,
                           samples: &mut Vec<i16>,
                           actual_start_secs: &mut Option<f64>|
     -> Result<bool, CalibrationIoError> {
        let (Some(swr), Some(mut cursor_val)) = (resampler.as_mut(), *cursor_pts_secs) else {
            return Ok(false);
        };
        loop {
            let flush_cap = swr.delay().map_or(0, |d| d.output.max(0) as usize).max(256);
            let mut tail = new_output_frame(flush_cap);
            let delay = swr.flush(&mut tail).map_err(|e| {
                CalibrationIoError::AudioExtraction(format!("drain audio resampler: {e}"))
            })?;
            let tn = tail.samples();
            if tn == 0 {
                break;
            }
            let pcm = &tail.plane::<i16>(0)[..tn];
            let finished = append_resampled(pcm, &mut cursor_val, samples, actual_start_secs);
            *cursor_pts_secs = Some(cursor_val);
            if finished {
                return Ok(true);
            }
            if delay.is_none() {
                break;
            }
        }
        Ok(false)
    };

    let mut decoded = ffmpeg::frame::Audio::empty();
    let process_decoded = |decoded: &mut ffmpeg::frame::Audio,
                           resampler: &mut Option<ffmpeg::software::resampling::Context>,
                           cursor_pts_secs: &mut Option<f64>,
                           expected_input_pts_secs: &mut Option<f64>,
                           samples: &mut Vec<i16>,
                           actual_start_secs: &mut Option<f64>|
     -> Result<bool, CalibrationIoError> {
        let src_rate = decoded.rate();
        if src_rate == 0 || decoded.samples() == 0 {
            return Ok(false);
        }
        let frame_dur_secs = decoded.samples() as f64 / f64::from(src_rate);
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
            .filter(|&p| p != ffmpeg::ffi::AV_NOPTS_VALUE && audio_tb.0 > 0 && audio_tb.1 > 0)
            .map(|p| p as f64 * f64::from(audio_tb));

        let mut overlap_trim_samples = 0usize;
        match (*expected_input_pts_secs, frame_pts) {
            (None, Some(pts)) => {
                *expected_input_pts_secs = Some(pts);
                *cursor_pts_secs = Some(pts);
            }
            (None, None) => {
                *expected_input_pts_secs = Some(audio_start_secs);
                *cursor_pts_secs = Some(audio_start_secs);
            }
            (Some(expected), Some(pts)) if pts - expected > GAP_TOLERANCE_SECS => {
                // Internal forward PTS gap: flush pre-gap FIR tail, then pad missing
                // duration with silence so emitted samples remain locked to real PTS.
                if flush_resampler(resampler, cursor_pts_secs, samples, actual_start_secs)? {
                    return Ok(true);
                }
                *resampler = None;
                let mut cursor_val = cursor_pts_secs.unwrap_or(expected);
                if pts > cursor_val {
                    if samples.is_empty() {
                        cursor_val = pts;
                    } else {
                        const ZEROS: [i16; 4096] = [0; 4096];
                        let mut remaining = ((pts - cursor_val) * sr_f64).round().max(0.0) as usize;
                        while remaining > 0 {
                            let n = remaining.min(ZEROS.len());
                            let finished = append_resampled(
                                &ZEROS[..n],
                                &mut cursor_val,
                                samples,
                                actual_start_secs,
                            );
                            remaining -= n;
                            if finished {
                                *cursor_pts_secs = Some(cursor_val);
                                return Ok(true);
                            }
                        }
                    }
                    *cursor_pts_secs = Some(cursor_val);
                }
                *expected_input_pts_secs = Some(pts);
            }
            (Some(expected), Some(pts)) if expected - pts > GAP_TOLERANCE_SECS => {
                // Backward / overlapping packet: drop fully redundant frames or trim
                // the overlapping leading samples so timestamps stay monotonic.
                if pts + frame_dur_secs <= expected + 1e-6 {
                    return Ok(false);
                }
                if flush_resampler(resampler, cursor_pts_secs, samples, actual_start_secs)? {
                    return Ok(true);
                }
                *resampler = None;
                let cursor_val = cursor_pts_secs.unwrap_or(expected);
                overlap_trim_samples = ((cursor_val - pts).max(0.0) * sr_f64).round() as usize;
                *expected_input_pts_secs = Some(pts);
            }
            (Some(_), _) => {}
        }

        let need_new = resampler.as_ref().is_none_or(|swr| {
            swr.input().format != decoded.format()
                || swr.input().channel_layout != src_layout
                || swr.input().rate != src_rate
        });
        if need_new {
            if resampler.is_some()
                && flush_resampler(resampler, cursor_pts_secs, samples, actual_start_secs)?
            {
                return Ok(true);
            }
            *resampler = Some(
                ffmpeg::software::resampling::Context::get(
                    decoded.format(),
                    src_layout,
                    src_rate,
                    Sample::I16(Type::Packed),
                    ffmpeg::ChannelLayout::MONO,
                    sample_rate,
                )
                .map_err(|e| {
                    CalibrationIoError::AudioExtraction(format!("init audio resampler: {e}"))
                })?,
            );
        }

        let mut cursor_val = cursor_pts_secs.unwrap_or(audio_start_secs);
        let swr = resampler.as_mut().expect("initialized above");
        let queued = swr.delay().map_or(0, |d| d.output.max(0) as usize);
        let scaled = ((decoded.samples() as u64) * u64::from(sample_rate))
            .div_ceil(u64::from(src_rate)) as usize;
        let out_cap = queued.saturating_add(scaled).saturating_add(64);
        let mut out = new_output_frame(out_cap);
        let mut delay = swr.run(decoded, &mut out).map_err(|e| {
            CalibrationIoError::AudioExtraction(format!("resample audio frame: {e}"))
        })?;
        *expected_input_pts_secs =
            Some(expected_input_pts_secs.unwrap_or(audio_start_secs) + frame_dur_secs);

        let n = out.samples();
        if n > 0 {
            let pcm = &out.plane::<i16>(0)[..n];
            let trim = overlap_trim_samples.min(pcm.len());
            overlap_trim_samples -= trim;
            if append_resampled(&pcm[trim..], &mut cursor_val, samples, actual_start_secs) {
                *cursor_pts_secs = Some(cursor_val);
                return Ok(true);
            }
        }
        // Drain any excess buffered output (e.g., high-ratio upsampling).
        while delay.is_some_and(|d| d.output >= sample_rate as i64 / 20) {
            let drain_cap = delay.map_or(256, |d| d.output.max(256) as usize);
            let mut extra = new_output_frame(drain_cap);
            delay = swr.flush(&mut extra).map_err(|e| {
                CalibrationIoError::AudioExtraction(format!("drain audio resampler: {e}"))
            })?;
            let en = extra.samples();
            if en == 0 {
                break;
            }
            let pcm = &extra.plane::<i16>(0)[..en];
            let trim = overlap_trim_samples.min(pcm.len());
            overlap_trim_samples -= trim;
            if append_resampled(&pcm[trim..], &mut cursor_val, samples, actual_start_secs) {
                *cursor_pts_secs = Some(cursor_val);
                return Ok(true);
            }
        }
        *cursor_pts_secs = Some(cursor_val);
        Ok(cursor_val >= window_end_pts)
    };

    const MAX_CONSECUTIVE_INVALID_PACKETS: usize = 64;
    let mut consecutive_invalid_packets = 0usize;
    let mut packet = ffmpeg::Packet::empty();
    loop {
        match packet.read(&mut ictx) {
            Ok(()) => {
                consecutive_invalid_packets = 0;
                if packet.stream() != audio_index {
                    continue;
                }
                if decoder.send_packet(&packet).is_err() {
                    continue;
                }
                while decoder.receive_frame(&mut decoded).is_ok() {
                    if process_decoded(
                        &mut decoded,
                        &mut resampler,
                        &mut cursor_pts_secs,
                        &mut expected_input_pts_secs,
                        &mut samples,
                        &mut actual_start_secs,
                    )? {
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
                // Check latched AVIO errors first so hard I/O errors (such as EIO) surface
                // directly instead of triggering a sequential retry.
                let pb_seekable = super::decoder::is_input_seekable(&ictx);
                if let Some(io_err) = avio_error(&ictx) {
                    if attempted_seek
                        && samples.is_empty()
                        && is_audio_seek_fallback_error(io_err, pb_seekable)
                    {
                        return Ok(AudioWindowAttempt::RetrySequential(io_err.to_string()));
                    }
                    return Err(CalibrationIoError::AudioExtraction(format!(
                        "read audio packet from {source_label}: {io_err}"
                    )));
                }
                // Demuxers like `mov`/MP4 defer `avio_seek` until the first `av_read_frame`
                // after `ictx.seek` (or the first packet past the initial buffered pre-roll)
                // and report a failed deferred seek (e.g. GVFS `ESPIPE`) as
                // `AVERROR_INVALIDDATA` ("partial file"). Fall back to sequential decode
                // instead of spinning on unreadable post-seek packets.
                if attempted_seek && samples.is_empty() {
                    return Ok(AudioWindowAttempt::RetrySequential(
                        "post-seek packet read returned invalid data".into(),
                    ));
                }
                consecutive_invalid_packets += 1;
                if consecutive_invalid_packets >= MAX_CONSECUTIVE_INVALID_PACKETS {
                    return Err(CalibrationIoError::AudioExtraction(format!(
                        "read audio packet from {source_label}: repeated invalid data"
                    )));
                }
            }
            Err(err)
                if attempted_seek
                    && samples.is_empty()
                    && is_audio_seek_fallback_error(
                        err,
                        super::decoder::is_input_seekable(&ictx),
                    ) =>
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
            && samples.is_empty()
            && is_audio_seek_fallback_error(io_err, super::decoder::is_input_seekable(&ictx))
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
            if process_decoded(
                &mut decoded,
                &mut resampler,
                &mut cursor_pts_secs,
                &mut expected_input_pts_secs,
                &mut samples,
                &mut actual_start_secs,
            )? {
                done = true;
                break;
            }
        }
        if !done {
            let _ = flush_resampler(
                &mut resampler,
                &mut cursor_pts_secs,
                &mut samples,
                &mut actual_start_secs,
            )?;
        }
    }

    if samples.is_empty() {
        return Err(CalibrationIoError::NoAudio(source_label.to_owned()));
    }

    Ok(AudioWindowAttempt::Window(AudioWindow {
        samples,
        start_secs: actual_start_secs.unwrap_or(start_secs),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ffmpeg_next as ffmpeg;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn audio_seek_fallback_error_classification() {
        for errno in [
            ffmpeg::error::ESPIPE,
            ffmpeg::error::EOPNOTSUPP,
            ffmpeg::error::ENOTSUP,
            ffmpeg::error::ENOSYS,
            ffmpeg::error::EINVAL,
        ] {
            let err = ffmpeg::Error::Other { errno };
            assert!(is_audio_seek_fallback_error(err, true), "errno {errno}");
            assert!(is_audio_seek_fallback_error(err, false), "errno {errno}");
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
            ffmpeg::error::EPERM,
            ffmpeg::error::ENOMEM,
        ] {
            let err = ffmpeg::Error::Other { errno };
            assert!(!is_audio_seek_fallback_error(err, true), "errno {errno}");
            assert!(!is_audio_seek_fallback_error(err, false), "errno {errno}");
        }
    }

    struct FakeGvfsAvio {
        data: Vec<u8>,
        pos: usize,
        fail_errno: i32,
        seek_failures: Arc<AtomicUsize>,
    }

    struct CustomAvioGuard {
        pb: *mut ffmpeg::ffi::AVIOContext,
        opaque: *mut FakeGvfsAvio,
    }

    impl Drop for CustomAvioGuard {
        fn drop(&mut self) {
            unsafe {
                if !self.pb.is_null() {
                    if !(*self.pb).buffer.is_null() {
                        ffmpeg::ffi::av_freep((&mut (*self.pb).buffer as *mut *mut u8).cast());
                    }
                    ffmpeg::ffi::avio_context_free(&mut self.pb);
                }
                if !self.opaque.is_null() {
                    drop(Box::from_raw(self.opaque));
                }
            }
        }
    }

    unsafe extern "C" fn fake_gvfs_read(
        opaque: *mut std::ffi::c_void,
        buf: *mut u8,
        buf_size: std::ffi::c_int,
    ) -> std::ffi::c_int {
        let state = unsafe { &mut *(opaque as *mut FakeGvfsAvio) };
        if state.pos >= state.data.len() {
            return ffmpeg::ffi::AVERROR_EOF;
        }
        let avail = state.data.len() - state.pos;
        let to_copy = avail.min(buf_size.max(0) as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(state.data.as_ptr().add(state.pos), buf, to_copy);
        }
        state.pos += to_copy;
        to_copy as std::ffi::c_int
    }

    unsafe extern "C" fn fake_gvfs_seek(
        opaque: *mut std::ffi::c_void,
        offset: i64,
        whence: std::ffi::c_int,
    ) -> i64 {
        let state = unsafe { &mut *(opaque as *mut FakeGvfsAvio) };
        if whence == ffmpeg::ffi::AVSEEK_SIZE {
            return state.data.len() as i64;
        }
        const SEEK_CUR: std::ffi::c_int = 1;
        if whence == SEEK_CUR && offset == 0 {
            return state.pos as i64;
        }
        state.seek_failures.fetch_add(1, Ordering::AcqRel);
        i64::from(ffmpeg::ffi::AVERROR(state.fail_errno))
    }

    fn open_fake_gvfs_input(
        data: Vec<u8>,
        fail_errno: i32,
        seek_failures: Arc<AtomicUsize>,
    ) -> (CustomAvioGuard, ffmpeg::format::context::Input) {
        crate::init();
        let opaque = Box::into_raw(Box::new(FakeGvfsAvio {
            data,
            pos: 0,
            fail_errno,
            seek_failures,
        }));
        const BUF_SIZE: usize = 4096;
        unsafe {
            let avio_buf = ffmpeg::ffi::av_malloc(BUF_SIZE) as *mut u8;
            assert!(!avio_buf.is_null());
            let pb = ffmpeg::ffi::avio_alloc_context(
                avio_buf,
                BUF_SIZE as std::ffi::c_int,
                0,
                opaque.cast(),
                Some(fake_gvfs_read),
                None,
                Some(fake_gvfs_seek),
            );
            assert!(!pb.is_null());
            let mut fmt_ctx = ffmpeg::ffi::avformat_alloc_context();
            assert!(!fmt_ctx.is_null());
            (*fmt_ctx).pb = pb;
            (*fmt_ctx).flags |= ffmpeg::ffi::AVFMT_FLAG_CUSTOM_IO;
            let ret = ffmpeg::ffi::avformat_open_input(
                &mut fmt_ctx,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            assert!(ret >= 0, "avformat_open_input failed: {ret}");
            let ret = ffmpeg::ffi::avformat_find_stream_info(fmt_ctx, std::ptr::null_mut());
            assert!(ret >= 0, "avformat_find_stream_info failed: {ret}");
            let guard = CustomAvioGuard { pb, opaque };
            (guard, ffmpeg::format::context::Input::wrap(fmt_ctx))
        }
    }

    /// Write a self-contained AV clip (256x256 noisy MJPEG video + 16 kHz mono audio)
    /// well above FFmpeg's 32 KiB `SHORT_SEEK_THRESHOLD` so seeking to `t = 1.75s` must
    /// invoke the underlying `AVIOContext` seek callback rather than short-seek reading.
    fn write_av_clip(path: &Path, duration_secs: usize) {
        crate::init();
        let mut octx = ffmpeg::format::output(path).unwrap();
        let global_header = octx
            .format()
            .flags()
            .contains(ffmpeg::format::Flags::GLOBAL_HEADER);
        let is_mp4 = path.extension().and_then(|e| e.to_str()) == Some("mp4");

        let v_codec = ffmpeg::encoder::find(ffmpeg::codec::Id::MJPEG).expect("MJPEG encoder");
        let mut v_stream = octx.add_stream(v_codec).unwrap();
        let mut v_enc = ffmpeg::codec::context::Context::new_with_codec(v_codec)
            .encoder()
            .video()
            .unwrap();
        v_enc.set_width(256);
        v_enc.set_height(256);
        v_enc.set_format(ffmpeg::format::Pixel::YUVJ420P);
        v_enc.set_time_base((1, 30));
        v_enc.set_frame_rate(Some((30, 1)));
        if global_header {
            v_enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
        }
        let mut v_enc = v_enc.open_as(v_codec).unwrap();
        v_stream.set_parameters(&v_enc);
        let v_idx = v_stream.index();

        let (a_codec_id, a_sample_fmt) = if is_mp4 {
            (
                ffmpeg::codec::Id::AAC,
                ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Planar),
            )
        } else {
            (
                ffmpeg::codec::Id::PCM_S16LE,
                ffmpeg::format::Sample::I16(ffmpeg::format::sample::Type::Packed),
            )
        };
        let a_codec = ffmpeg::encoder::find(a_codec_id).expect("audio encoder");
        let mut a_stream = octx.add_stream(a_codec).unwrap();
        a_stream.set_time_base((1, 16000));
        let mut a_enc = ffmpeg::codec::context::Context::new_with_codec(a_codec)
            .encoder()
            .audio()
            .unwrap();
        a_enc.set_rate(16000);
        a_enc.set_channel_layout(ffmpeg::ChannelLayout::MONO);
        a_enc.set_format(a_sample_fmt);
        a_enc.set_time_base((1, 16000));
        if global_header {
            a_enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
        }
        let mut a_enc = a_enc.open_as(a_codec).unwrap();
        a_stream.set_parameters(&a_enc);
        let a_idx = a_stream.index();

        let mut opts = ffmpeg::Dictionary::new();
        if is_mp4 {
            opts.set("movflags", "faststart");
        }
        octx.write_header_with(opts).unwrap();
        let v_tb = octx.stream(v_idx).unwrap().time_base();
        let a_tb = octx.stream(a_idx).unwrap().time_base();

        for i in 0..(duration_secs * 30) {
            let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUVJ420P, 256, 256);
            let stride = frame.stride(0);
            let mut rng = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for row in 0..256 {
                let line = &mut frame.data_mut(0)[row * stride..row * stride + 256];
                for byte in line.iter_mut() {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *byte = ((rng >> 56) as u8).clamp(16, 235);
                }
            }
            frame.data_mut(1).fill(128);
            frame.data_mut(2).fill(128);
            frame.set_pts(Some(i as i64));
            v_enc.send_frame(&frame).unwrap();
            let mut pkt = ffmpeg::Packet::empty();
            while v_enc.receive_packet(&mut pkt).is_ok() {
                pkt.set_stream(v_idx);
                pkt.rescale_ts((1, 30), v_tb);
                pkt.write_interleaved(&mut octx).unwrap();
            }
        }
        v_enc.send_eof().unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        while v_enc.receive_packet(&mut pkt).is_ok() {
            pkt.set_stream(v_idx);
            pkt.rescale_ts((1, 30), v_tb);
            pkt.write_interleaved(&mut octx).unwrap();
        }

        let sr = 16_000usize;
        let chunk = if is_mp4 {
            (a_enc.frame_size() as usize).max(1024)
        } else {
            1600usize
        };
        let total = duration_secs * sr;
        let mut seed = 42_424_u32;
        let mut sent = 0usize;
        while sent < total {
            let n = chunk.min(total - sent);
            let mut frame = ffmpeg::frame::Audio::new(a_sample_fmt, n, ffmpeg::ChannelLayout::MONO);
            frame.set_rate(sr as u32);
            frame.set_pts(Some(sent as i64));
            if is_mp4 {
                let plane = frame.plane_mut::<f32>(0);
                for slot in plane.iter_mut().take(n) {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *slot = f32::from((seed >> 16) as i16) / 32768.0;
                }
            } else {
                let plane = frame.plane_mut::<i16>(0);
                for slot in plane.iter_mut().take(n) {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *slot = (seed >> 16) as i16;
                }
            }
            a_enc.send_frame(&frame).unwrap();
            let mut apkt = ffmpeg::Packet::empty();
            while a_enc.receive_packet(&mut apkt).is_ok() {
                apkt.set_stream(a_idx);
                apkt.rescale_ts((1, sr as i32), a_tb);
                apkt.write_interleaved(&mut octx).unwrap();
            }
            sent += n;
        }
        a_enc.send_eof().unwrap();
        let mut apkt = ffmpeg::Packet::empty();
        while a_enc.receive_packet(&mut apkt).is_ok() {
            apkt.set_stream(a_idx);
            apkt.rescale_ts((1, sr as i32), a_tb);
            apkt.write_interleaved(&mut octx).unwrap();
        }

        octx.write_trailer().unwrap();
    }

    #[test]
    fn extract_audio_window_recovers_from_runtime_espipe_on_gvfs_seek() {
        let dir = tempfile::tempdir().unwrap();
        let avi = dir.path().join("gvfs_audio.avi");
        let mkv = dir.path().join("gvfs_audio.mkv");
        let mp4 = dir.path().join("gvfs_audio.mp4");
        write_av_clip(&avi, 5);
        write_av_clip(&mkv, 5);
        write_av_clip(&mp4, 5);

        for clip in [&avi, &mkv, &mp4] {
            let reference = extract_audio_window(clip, 2.0, 2.0, 16_000).unwrap();
            assert_eq!(reference.samples.len(), 32_000);
            let bytes = std::fs::read(clip).unwrap();

            for errno in [
                ffmpeg::error::ESPIPE,
                ffmpeg::error::EOPNOTSUPP,
                ffmpeg::error::ENOSYS,
            ] {
                let seek_failures = Arc::new(AtomicUsize::new(0));
                let mut guards = Vec::new();
                let label = clip.display().to_string();
                let window = extract_audio_window_from_opener(
                    &label,
                    || {
                        let (guard, ctx) =
                            open_fake_gvfs_input(bytes.clone(), errno, Arc::clone(&seek_failures));
                        guards.push(guard);
                        Ok(ctx)
                    },
                    2.0,
                    2.0,
                    16_000,
                )
                .unwrap_or_else(|e| {
                    panic!("extract_audio_window should recover from errno {errno} on {label}: {e}")
                });
                // Guard drop order: Input contexts were already dropped inside
                // extract_audio_window_from_opener, so CustomAvioGuards are safe to drop now.
                drop(guards);

                assert!(
                    seek_failures.load(Ordering::Acquire) >= 1,
                    "expected failing seek callback to trigger for errno {errno} on {label}"
                );
                assert_eq!(
                    window.samples, reference.samples,
                    "samples mismatch for errno {errno} on {label}"
                );
                assert!(
                    (window.start_secs - reference.start_secs).abs() < 1e-4,
                    "start_secs mismatch for errno {errno} on {label}: got {}, expected {}",
                    window.start_secs,
                    reference.start_secs
                );
            }
        }
    }

    #[test]
    fn extract_audio_window_surfaces_contextual_error_on_seek_eio() {
        let dir = tempfile::tempdir().unwrap();
        let avi = dir.path().join("gvfs_eio.avi");
        write_av_clip(&avi, 5);
        let bytes = std::fs::read(&avi).unwrap();
        let seek_failures = Arc::new(AtomicUsize::new(0));
        let mut guards = Vec::new();
        let label = avi.display().to_string();

        let err = extract_audio_window_from_opener(
            &label,
            || {
                let (guard, ctx) = open_fake_gvfs_input(
                    bytes.clone(),
                    ffmpeg::error::EIO,
                    Arc::clone(&seek_failures),
                );
                guards.push(guard);
                Ok(ctx)
            },
            2.0,
            2.0,
            16_000,
        )
        .unwrap_err();
        drop(guards);

        assert!(seek_failures.load(Ordering::Acquire) >= 1);
        match err {
            CalibrationIoError::AudioExtraction(msg) => {
                assert!(
                    msg.contains("seek audio") || msg.contains("read audio"),
                    "expected contextual seek/read audio error, got: {msg}"
                );
            }
            other => panic!("expected AudioExtraction error on EIO, got {other:?}"),
        }
    }
}
