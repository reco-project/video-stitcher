//! Calibration-related I/O helpers: video probing, random-access / sequential
//! frame extraction (with optional luma downscaling), and PCM audio windowing.

use std::collections::HashMap;
use std::path::Path;

use ffmpeg_next as ffmpeg;
use ffmpeg_next::format::{Sample, sample::Type as SampleType};
use reco_core::source::Yuv420pFrame;
use thiserror::Error;

use super::decoder::{
    DecodeError, VideoDecoder, avio_error, is_input_seekable, is_non_seekable_seek_error,
};

/// Errors from calibration I/O operations (`Clone + Send + Sync`).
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
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Presentation timestamp in microseconds.
    pub timestamp_us: i64,
}

/// Video metadata needed for calibration frame selection.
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

/// Probe a video file for calibration-relevant metadata without decoding frames.
pub fn probe_video(path: &Path) -> Result<VideoProbe, CalibrationIoError> {
    let decoder = VideoDecoder::open(path)?;
    let fps = decoder.fps().ok_or(CalibrationIoError::UnknownFrameRate)?;
    let total_frames = decoder
        .duration_secs()
        .map(|d| (d * fps) as u64)
        .unwrap_or((fps * 60.0) as u64);
    let (width, height) = if matches!(decoder.rotation().rem_euclid(360), 90 | 270) {
        (decoder.height(), decoder.width())
    } else {
        (decoder.width(), decoder.height())
    };
    Ok(VideoProbe {
        width,
        height,
        fps,
        total_frames,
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
    let total = frame_indices.len();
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
            total,
            &mut map_frame,
            &mut on_frame,
        );
    }

    let mut frames = Vec::with_capacity(total);
    let half_frame = 0.5 / fps;
    let mut prev_time_secs: Option<f64> = None;

    for (pos, &target_idx) in frame_indices.iter().enumerate() {
        let target_secs = target_idx as f64 / fps;
        let prior_time_secs = prev_time_secs;
        let seek_res = if pos == 0 && target_idx == 0 {
            Ok(())
        } else {
            decoder
                .pts_for_secs(target_secs)
                .and_then(|pts| decoder.seek_pts(pts))
        };

        let mut hit_non_seekable = false;
        let mut selected = None;
        let mut first_post_seek_secs: Option<f64> = None;
        match seek_res {
            Ok(()) => loop {
                match decoder.next_frame() {
                    Ok(Some(yuv)) => {
                        let t = yuv.timestamp_us as f64 / 1_000_000.0;
                        first_post_seek_secs.get_or_insert(t);
                        prev_time_secs = Some(t);
                        if t >= target_secs - half_frame {
                            if t <= target_secs + half_frame {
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

        // Handle runtime non-seekable streams (e.g. GVFS ESPIPE, or Matroska ignoring
        // a failed backward avio_seek without repositioning).
        let backward_missed = selected.is_none()
            && prior_time_secs.is_some_and(|prev| target_secs <= prev + half_frame)
            && first_post_seek_secs.is_none_or(|landed| landed > target_secs + half_frame);
        if hit_non_seekable || backward_missed {
            drop(decoder);
            let mut fresh = VideoDecoder::open(video_path)?;
            let tail = extract_frames_sequential(
                &mut fresh,
                fps,
                &frame_indices[pos..],
                frames.len(),
                total,
                &mut map_frame,
                &mut on_frame,
            )?;
            frames.extend(tail);
            return Ok(frames);
        }

        frames.push(selected.ok_or(CalibrationIoError::FrameUnavailable(target_idx))?);
        on_frame(frames.len(), total);
    }

    Ok(frames)
}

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

    let mut remaining_uses: HashMap<u64, usize> = HashMap::with_capacity(frame_indices.len());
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
        while next_target < targets.len()
            && frame_time > targets[next_target] as f64 / fps + half_frame
        {
            next_target += 1;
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

    let mut by_index: HashMap<u64, T> = targets
        .into_iter()
        .zip(found)
        .filter_map(|(idx, f)| f.map(|f| (idx, f)))
        .collect();

    let mut frames = Vec::with_capacity(frame_indices.len());
    for &idx in frame_indices {
        let uses = remaining_uses.get_mut(&idx).expect("counted above");
        *uses -= 1;
        let frame = if *uses == 0 {
            by_index.remove(&idx)
        } else {
            by_index.get(&idx).cloned()
        }
        .ok_or(CalibrationIoError::FrameUnavailable(idx))?;
        frames.push(frame);
    }
    Ok(frames)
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

/// Extract a mono PCM audio window covering video-timeline `[start_secs, start_secs + duration_secs)`
/// at `sample_rate` Hz, with non-seekable / GVFS `ESPIPE` sequential fallback.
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

    const SEEK_PREROLL_SECS: f64 = 0.25;
    let mut attempted_seek = false;
    if allow_seek && start_secs > SEEK_PREROLL_SECS {
        let pb_seekable = is_input_seekable(&ictx);
        if pb_seekable {
            let seek_secs = (video_start_secs + start_secs - SEEK_PREROLL_SECS).max(0.0);
            let seek_ts = (seek_secs * f64::from(ffmpeg::ffi::AV_TIME_BASE)).round() as i64;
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

    let mut collector = AudioCollector::new(
        video_start_secs,
        audio_start_secs,
        audio_tb,
        start_secs,
        duration_secs,
        sample_rate,
    );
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
                    if collector.process(&mut decoded)? {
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
