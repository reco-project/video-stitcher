//! Encoded audio stream copy (multi-segment files or live RTSP) and timestamp mapping.

use std::collections::VecDeque;
use std::path::PathBuf;

use ffmpeg_next::{self as ffmpeg, Rational, codec, format};

use super::super::live_audio::{LiveAudio, TIME_BASE as LIVE_AUDIO_TIME_BASE};
use super::{EncodeError, EncoderConfig};

pub(super) fn seconds_to_pts(secs: f64, time_base: Rational) -> i64 {
    if !secs.is_finite() || secs <= 0.0 {
        return 0;
    }
    let ts = (secs * f64::from(ffmpeg::ffi::AV_TIME_BASE)).round() as i64;
    // SAFETY: pure rational rescaling with valid time bases.
    unsafe {
        ffmpeg::sys::av_rescale_q(
            ts,
            Rational(1, ffmpeg::ffi::AV_TIME_BASE).into(),
            time_base.into(),
        )
    }
}

pub(super) enum AudioPassthrough {
    File(Box<FileAudio>),
    Live(LiveAudio),
}

impl AudioPassthrough {
    pub(super) fn open(
        config: &EncoderConfig,
        live: Option<LiveAudio>,
    ) -> Result<Option<Self>, EncodeError> {
        if let Some(source) = live {
            if config.audio_source.is_some() {
                return Err(EncodeError::InvalidConfig(
                    "select either live or file audio".into(),
                ));
            }
            return Ok(Some(Self::Live(source)));
        }
        match &config.audio_source {
            Some(paths) => {
                Ok(FileAudio::open(paths, config.audio_window)?
                    .map(|file| Self::File(Box::new(file))))
            }
            None => Ok(None),
        }
    }

    pub(super) fn parameters(&self) -> codec::Parameters {
        match self {
            // Deep-copy `AVStream::codecpar` so live egress threads never read it
            // concurrently while libavformat's demuxer mutates stream fields in place.
            Self::File(file) => file
                .ictx
                .stream(file.input_stream_index)
                .expect("selected audio stream")
                .parameters()
                .clone(),
            Self::Live(source) => source.parameters.clone(),
        }
    }

    pub(super) fn set_time_base(&mut self, tb: Rational) {
        if let Self::File(file) = self {
            file.output_time_base = tb;
        }
    }

    pub(super) fn time_base(&self) -> Rational {
        match self {
            Self::File(file) => file.output_time_base,
            Self::Live(_) => LIVE_AUDIO_TIME_BASE,
        }
    }

    pub(super) fn next_until(
        &mut self,
        max_pts: i64,
    ) -> Result<Option<ffmpeg::Packet>, EncodeError> {
        match self {
            Self::File(file) => file.next_until(max_pts),
            Self::Live(source) => source
                .next_until(max_pts)
                .map_err(EncodeError::InvalidConfig),
        }
    }
}

/// Multi-segment file audio stream copy preserving chapter positions on the video timeline.
pub(super) struct FileAudio {
    ictx: format::context::Input,
    input_stream_index: usize,
    input_time_base: Rational,
    output_time_base: Rational,
    window: crate::ProcessingWindow,
    exhausted: bool,
    remaining_segments: VecDeque<PathBuf>,
    shift_secs: f64,
    chapter_start_secs: f64,
    next_start_secs: f64,
    chained: bool,
    pending: Option<ffmpeg::Packet>,
}

/// A chapter's video defines its place in the recording even when audio is absent.
fn chapter_timing(ictx: &format::context::Input) -> Result<(f64, f64), EncodeError> {
    let stream = ictx
        .streams()
        .best(ffmpeg::media::Type::Video)
        .or_else(|| ictx.streams().best(ffmpeg::media::Type::Audio))
        .ok_or_else(|| {
            EncodeError::InvalidConfig("chapter has no audio or video timeline".into())
        })?;
    let tick = f64::from(stream.time_base());
    let start = if stream.start_time() == ffmpeg::ffi::AV_NOPTS_VALUE {
        0.0
    } else {
        stream.start_time() as f64 * tick
    };
    let duration = if stream.duration() > 0 {
        stream.duration() as f64 * tick
    } else if stream.frames() > 0 && stream.avg_frame_rate().0 > 0 {
        stream.frames() as f64 / f64::from(stream.avg_frame_rate())
    } else {
        ictx.duration() as f64 / f64::from(ffmpeg::ffi::AV_TIME_BASE)
    };
    if !duration.is_finite() || duration <= 0.0 {
        return Err(EncodeError::InvalidConfig(
            "cannot determine chained video duration for audio copy".into(),
        ));
    }
    Ok((start, duration))
}

impl FileAudio {
    fn open(
        sources: &[PathBuf],
        window: crate::ProcessingWindow,
    ) -> Result<Option<Self>, EncodeError> {
        let chained = sources.len() > 1;
        let mut remaining_segments: VecDeque<_> = sources.iter().cloned().collect();
        let mut next_start_secs = 0.0;
        let start_time_secs = window.start();

        let (source_path, mut ictx, shift_secs, chapter_start_secs) = loop {
            if window.end().is_some_and(|end| next_start_secs >= end) {
                return Ok(None);
            }
            let Some(path) = remaining_segments.pop_front() else {
                return Ok(None);
            };
            let ictx = format::input(&path)?;
            let chapter_start_secs = next_start_secs;
            let mut shift = 0.0;
            if chained {
                let (origin, duration) = chapter_timing(&ictx)?;
                shift = next_start_secs - origin;
                next_start_secs += duration;
                if next_start_secs <= start_time_secs {
                    continue;
                }
            }
            if ictx.streams().best(ffmpeg::media::Type::Audio).is_some() {
                break (path, ictx, shift, chapter_start_secs);
            }
        };

        let audio_stream = ictx
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .expect("selected an audible chapter");
        let input_stream_index = audio_stream.index();
        let input_time_base = audio_stream.time_base();

        if start_time_secs > shift_secs {
            let seek_ts = ((start_time_secs - shift_secs) * f64::from(ffmpeg::ffi::AV_TIME_BASE))
                .round() as i64;
            match ictx.seek(seek_ts, ..seek_ts) {
                Ok(()) => log::info!(
                    "Audio passthrough: seeking {} to {start_time_secs:.3}s",
                    source_path.display()
                ),
                Err(e) => log::warn!(
                    "Audio passthrough seek to {start_time_secs:.3}s failed for {} ({e}); \
                     falling back to packet filtering from the beginning",
                    source_path.display()
                ),
            }
        }

        log::info!(
            "Audio passthrough from {} (stream {}, codec: {:?})",
            source_path.display(),
            input_stream_index,
            ictx.stream(input_stream_index)
                .map(|s| s.parameters().id())
                .unwrap_or(codec::Id::None),
        );

        Ok(Some(Self {
            ictx,
            input_stream_index,
            input_time_base,
            output_time_base: input_time_base,
            window,
            exhausted: false,
            remaining_segments,
            shift_secs,
            chapter_start_secs,
            next_start_secs,
            chained,
            pending: None,
        }))
    }

    fn advance_segment(&mut self) -> Result<bool, EncodeError> {
        loop {
            if self
                .window
                .end()
                .is_some_and(|end| self.next_start_secs >= end)
            {
                return Ok(false);
            }
            let Some(next) = self.remaining_segments.pop_front() else {
                return Ok(false);
            };
            let ictx = format::input(&next)?;
            let (origin, duration) = chapter_timing(&ictx)?;
            self.chapter_start_secs = self.next_start_secs;
            self.shift_secs = self.next_start_secs - origin;
            self.next_start_secs += duration;
            let Some(stream) = ictx.streams().best(ffmpeg::media::Type::Audio) else {
                log::warn!(
                    "Chained audio: {} has no audio stream, skipping",
                    next.display()
                );
                continue;
            };
            self.input_stream_index = stream.index();
            self.input_time_base = stream.time_base();
            self.ictx = ictx;
            return Ok(true);
        }
    }

    fn next_until(&mut self, max_pts: i64) -> Result<Option<ffmpeg::Packet>, EncodeError> {
        if self.exhausted {
            return Ok(None);
        }
        let start_pts = seconds_to_pts(self.window.start(), self.output_time_base);
        let window_end_pts = self
            .window
            .end()
            .map(|end| seconds_to_pts(end, self.output_time_base) - start_pts);

        loop {
            let packet = if let Some(packet) = self.pending.take() {
                packet
            } else {
                let mut packet = ffmpeg::Packet::empty();
                match packet.read(&mut self.ictx) {
                    Ok(()) => {
                        if packet.stream() != self.input_stream_index {
                            continue;
                        }
                        packet.rescale_ts(self.input_time_base, self.output_time_base);
                        let shift =
                            (self.shift_secs / f64::from(self.output_time_base)).round() as i64;
                        let delta = shift - start_pts;
                        packet.set_pts(packet.pts().map(|ts| ts + delta));
                        packet.set_dts(packet.dts().map(|ts| ts + delta));
                        if start_pts > 0 || self.chapter_start_secs > 0.0 {
                            let lower =
                                seconds_to_pts(self.chapter_start_secs, self.output_time_base)
                                    .saturating_sub(start_pts)
                                    .max(0);
                            if packet
                                .dts()
                                .or_else(|| packet.pts())
                                .is_some_and(|ts| ts < lower)
                            {
                                continue;
                            }
                        }
                        if self.chained
                            && packet.pts().is_some_and(|pts| {
                                pts >= seconds_to_pts(self.next_start_secs, self.output_time_base)
                                    - start_pts
                            })
                        {
                            continue;
                        }
                    }
                    Err(ffmpeg::Error::Eof) => {
                        if !self.advance_segment()? {
                            self.exhausted = true;
                            return Ok(None);
                        }
                        continue;
                    }
                    Err(error) => return Err(error.into()),
                }
                packet
            };
            if let Some(end_pts) = window_end_pts
                && packet
                    .pts()
                    .or_else(|| packet.dts())
                    .is_some_and(|pts| pts >= end_pts)
            {
                self.exhausted = true;
                return Ok(None);
            }
            if packet
                .pts()
                .or_else(|| packet.dts())
                .is_some_and(|pts| pts > max_pts)
            {
                self.pending = Some(packet);
                return Ok(None);
            }
            return Ok(Some(packet));
        }
    }
}
