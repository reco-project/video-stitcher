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
    let mut decoder = VideoDecoder::open(video_path)?;
    let fps = decoder.fps().ok_or(CalibrationIoError::UnknownFrameRate)?;
    if frame_indices.is_empty() {
        return Ok(Vec::new());
    }
    if !decoder.is_seekable() {
        log::info!(
            "Calibration frame extraction: {} is not seekable; stepping sequentially",
            video_path.display()
        );
        return extract_frames_sequential(&mut decoder, fps, frame_indices);
    }

    let mut frames = Vec::with_capacity(frame_indices.len());
    let half_frame = 0.5 / fps;

    for (pos, &target_idx) in frame_indices.iter().enumerate() {
        let target_secs = target_idx as f64 / fps;
        decoder.seek_to_secs(target_secs)?;

        let mut selected = None;
        while let Some(yuv) = decoder.next_frame()? {
            let frame_time = yuv.timestamp_us as f64 / 1_000_000.0;
            if frame_time >= target_secs - half_frame {
                if frame_time <= target_secs + half_frame {
                    selected = Some(yuv);
                }
                break;
            }
        }
        frames.push(selected.ok_or(CalibrationIoError::FrameUnavailable(target_idx))?);

        // If seek_to_secs discovered at runtime that the stream is non-seekable
        // (e.g. a GVFS mount returning ESPIPE), collect the rest in one sequential pass.
        if !decoder.is_seekable() && pos + 1 < frame_indices.len() {
            let remaining = &frame_indices[pos + 1..];
            let tail = if remaining.iter().all(|&idx| idx > target_idx) {
                extract_frames_sequential(&mut decoder, fps, remaining)?
            } else {
                drop(decoder);
                let mut fresh = VideoDecoder::open(video_path)?;
                extract_frames_sequential(&mut fresh, fps, remaining)?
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
fn extract_frames_sequential(
    decoder: &mut VideoDecoder,
    fps: f64,
    frame_indices: &[u64],
) -> Result<Vec<Yuv420pFrame>, CalibrationIoError> {
    let mut targets = frame_indices.to_vec();
    targets.sort_unstable();
    targets.dedup();

    let half_frame = 0.5 / fps;
    let mut found: Vec<Option<Yuv420pFrame>> = vec![None; targets.len()];
    let mut next_target = 0usize;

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

        while next_target < targets.len() {
            let target_secs = targets[next_target] as f64 / fps;
            if frame_time < target_secs - half_frame {
                break;
            }
            if frame_time <= target_secs + half_frame {
                found[next_target] = Some(yuv.clone());
            }
            next_target += 1;
        }
    }

    let mut by_index: std::collections::HashMap<u64, Yuv420pFrame> = targets
        .into_iter()
        .zip(found)
        .filter_map(|(idx, frame)| frame.map(|f| (idx, f)))
        .collect();
    let mut remaining_uses: std::collections::HashMap<u64, usize> =
        std::collections::HashMap::with_capacity(frame_indices.len());
    for &idx in frame_indices {
        *remaining_uses.entry(idx).or_insert(0) += 1;
    }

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
/// CLI. These could trigger network requests or read from arbitrary sources.
const FORBIDDEN_PATH_PREFIXES: &[&str] = &["http://", "https://", "concat:", "pipe:", "data:"];

/// Extract mono PCM audio samples from a video file.
///
/// Uses the `ffmpeg` CLI to extract up to 60 seconds of mono audio
/// at the given sample rate. Returns signed 16-bit PCM samples.
///
/// Caps extraction at 60 seconds since that is more than enough for
/// cross-correlation sync detection, and avoids slow HDD reads on
/// long recordings.
///
/// This is the I/O complement to
/// [`CalibrationPipeline::audio_sync()`](https://docs.rs/reco-calibrate).
pub fn extract_audio_pcm(
    video_path: &Path,
    sample_rate: u32,
) -> Result<Vec<i16>, CalibrationIoError> {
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

    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.args([
        "-i",
        path_str,
        "-t",
        "60",
        "-vn",
        "-ac",
        "1",
        "-ar",
        &sample_rate.to_string(),
        "-f",
        "s16le",
        "-",
    ])
    .stdout(std::process::Stdio::piped())
    .stderr(std::process::Stdio::null());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }

    let output = cmd
        .output()
        .map_err(|e| CalibrationIoError::AudioExtraction(format!("failed to run ffmpeg: {e}")))?;

    if !output.status.success() {
        return Err(CalibrationIoError::AudioExtraction(format!(
            "ffmpeg exited with {}",
            output.status
        )));
    }

    let samples: Vec<i16> = output
        .stdout
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect();

    if samples.is_empty() {
        return Err(CalibrationIoError::NoAudio(
            video_path.display().to_string(),
        ));
    }

    Ok(samples)
}
