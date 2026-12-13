//! FFmpeg-backed network/RTMP [`PacketSink`] with bounded interrupt deadlines
//! and minimal silent AAC synthesis for FLV players without source audio.

extern crate ffmpeg_next as ffmpeg;

use std::ffi::{CString, c_int, c_void};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use ffmpeg::{Rational, Rescale, codec, format, sys};

use super::{EgressError, FinishDeadline, OwnedParameters, PacketSink};
use crate::ffmpeg::encoder::container::{ContainerPolicy, OutputColor, apply_video_codec_tag};

/// Validate that a secondary RTMP/RTMPS tee stream has FLV-compatible video and audio.
pub(crate) fn validate_rtmp_tee(
    url: &str,
    video_params: &codec::Parameters,
    audio_params: Option<&codec::Parameters>,
) -> Result<(), String> {
    if !url.starts_with("rtmp://") && !url.starts_with("rtmps://") {
        return Err("secondary output requires RTMP or RTMPS".into());
    }
    if video_params.id() != codec::Id::H264 {
        return Err("RTMP FLV streaming requires H.264".into());
    }
    // SAFETY: `video_params` is a live `AVCodecParameters`.
    let (video_delay, extradata_len) = unsafe {
        let raw = &*video_params.as_ptr();
        (raw.video_delay, raw.extradata_size)
    };
    if video_delay > 0 {
        return Err("RTMP FLV streaming requires zero B-frame reordering (low_latency)".into());
    }
    if extradata_len == 0 {
        log::warn!("RTMP egress: H.264 extradata is empty; FLV header will lack SPS/PPS");
    }
    if let Some(audio) = audio_params
        && !matches!(audio.id(), codec::Id::AAC | codec::Id::MP3)
    {
        return Err("RTMP audio copy requires AAC or MP3 source audio".into());
    }
    Ok(())
}

struct InterruptState {
    cancelled: Option<Arc<AtomicBool>>,
    stop: Arc<AtomicBool>,
    finish_deadline: Arc<FinishDeadline>,
    deadline_ms: AtomicU64,
}

impl InterruptState {
    fn new(
        cancelled: Option<Arc<AtomicBool>>,
        stop: Arc<AtomicBool>,
        finish_deadline: Arc<FinishDeadline>,
    ) -> Arc<Self> {
        Arc::new(Self {
            cancelled,
            stop,
            finish_deadline,
            deadline_ms: AtomicU64::new(u64::MAX),
        })
    }

    fn is_cancelled(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self
                .cancelled
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    fn arm(&self, timeout: Duration) {
        let deadline = self
            .finish_deadline
            .elapsed_ms()
            .saturating_add(timeout.as_millis().min(u64::MAX as u128) as u64);
        self.deadline_ms.store(deadline, Ordering::Relaxed);
    }

    fn disarm(&self) {
        self.deadline_ms.store(u64::MAX, Ordering::Relaxed);
    }
}

extern "C" fn interrupt_cb(opaque: *mut c_void) -> c_int {
    // SAFETY: `ActiveNetworkOutput` drops `octx` before `interrupt` so pointer stays valid.
    let state = unsafe { &*opaque.cast::<InterruptState>() };
    if state.is_cancelled() {
        return 1;
    }
    let deadline = state
        .deadline_ms
        .load(Ordering::Relaxed)
        .min(state.finish_deadline.deadline_ms());
    (state.finish_deadline.elapsed_ms() >= deadline) as c_int
}

enum NetworkAudio {
    None,
    Copy { index: usize, time_base: Rational },
    Silence(SilentAudio),
}

struct ActiveNetworkOutput {
    // Drop order matters: `octx` closes AVIO (invoking interrupt_cb if needed) BEFORE `interrupt` drops.
    octx: format::context::Output,
    interrupt: Arc<InterruptState>,
    video_index: usize,
    video_time_base: Rational,
    audio: NetworkAudio,
    header_written: bool,
}

// SAFETY: Exclusively owned by the single `LiveEgress` worker thread.
unsafe impl Send for ActiveNetworkOutput {}

impl ActiveNetworkOutput {
    fn map_err(&self, err: ffmpeg::Error) -> EgressError {
        if self.interrupt.is_cancelled() {
            EgressError::Cancelled
        } else {
            EgressError::Transport(err.to_string())
        }
    }

    fn with_deadline<T>(
        &mut self,
        timeout: Duration,
        op: impl FnOnce(&mut format::context::Output) -> Result<T, ffmpeg::Error>,
    ) -> Result<T, EgressError> {
        if self.interrupt.is_cancelled() {
            return Err(EgressError::Cancelled);
        }
        self.interrupt.arm(timeout);
        let res = op(&mut self.octx);
        self.interrupt.disarm();
        res.map_err(|err| self.map_err(err))
    }
}

impl Drop for ActiveNetworkOutput {
    fn drop(&mut self) {
        self.interrupt.arm(Duration::from_millis(250));
        if self.header_written {
            let _ = self.octx.write_trailer();
            self.header_written = false;
        }
        // Keep `interrupt` armed so `octx`'s field drop (`avio_closep`) stays bounded.
    }
}

/// FFmpeg-backed RTMP/RTMPS/SRT [`PacketSink`] with bounded operation timeouts,
/// TLS verification for `rtmps://`, clean reconnect, and optional FLV silent AAC.
pub(crate) struct NetworkSink {
    url: String,
    policy: ContainerPolicy,
    color: OutputColor,
    fps: Rational,
    apply_hvc1_tag: bool,
    video_params: OwnedParameters,
    audio_params: Option<(OwnedParameters, Rational)>,
    synthesize_silent_audio: bool,
    timeout: Duration,
    cancelled: Option<Arc<AtomicBool>>,
    stop: Arc<AtomicBool>,
    finish_deadline: Arc<FinishDeadline>,
    active: Option<ActiveNetworkOutput>,
}

impl NetworkSink {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        url: String,
        policy: ContainerPolicy,
        color: OutputColor,
        fps: Rational,
        apply_hvc1_tag: bool,
        video_params: OwnedParameters,
        audio_params: Option<(OwnedParameters, Rational)>,
        synthesize_silent_audio: bool,
        timeout: Duration,
        cancelled: Option<Arc<AtomicBool>>,
        stop: Arc<AtomicBool>,
        finish_deadline: Arc<FinishDeadline>,
    ) -> Self {
        Self {
            url,
            policy,
            color,
            fps,
            apply_hvc1_tag,
            video_params,
            audio_params,
            synthesize_silent_audio,
            timeout,
            cancelled,
            stop,
            finish_deadline,
            active: None,
        }
    }
}

impl PacketSink for NetworkSink {
    fn connect(&mut self) -> Result<(), EgressError> {
        // Close any previous broken session before opening a fresh one.
        self.active = None;

        let url_c = CString::new(self.url.as_str())
            .map_err(|_| EgressError::InvalidConfig("output URL contains NUL".into()))?;
        let muxer_c = CString::new(self.policy.muxer_name()).expect("static muxer name");
        let interrupt = InterruptState::new(
            self.cancelled.clone(),
            self.stop.clone(),
            Arc::clone(&self.finish_deadline),
        );
        if interrupt.is_cancelled() {
            return Err(EgressError::Cancelled);
        }

        // SAFETY: allocate unique output context, wrap immediately so failed setup releases it cleanly.
        let mut octx = unsafe {
            let mut raw = ptr::null_mut();
            let res = sys::avformat_alloc_output_context2(
                &mut raw,
                ptr::null(),
                muxer_c.as_ptr(),
                url_c.as_ptr(),
            );
            if res < 0 {
                return Err(EgressError::Transport(ffmpeg::Error::from(res).to_string()));
            }
            let mut octx = format::context::Output::wrap(raw);
            (*raw).interrupt_callback = sys::AVIOInterruptCB {
                callback: Some(interrupt_cb),
                opaque: Arc::as_ptr(&interrupt).cast_mut().cast(),
            };

            if (*(*raw).oformat).flags & sys::AVFMT_NOFILE == 0 {
                let mut opts: *mut sys::AVDictionary = ptr::null_mut();
                if self.url.starts_with("rtmps://") {
                    let set_res =
                        sys::av_dict_set(&mut opts, c"tls_verify".as_ptr(), c"1".as_ptr(), 0);
                    if set_res < 0 {
                        sys::av_dict_free(&mut opts);
                        return Err(EgressError::Transport(
                            ffmpeg::Error::from(set_res).to_string(),
                        ));
                    }
                }
                interrupt.arm(self.timeout);
                let open_res = sys::avio_open2(
                    &mut (*raw).pb,
                    url_c.as_ptr(),
                    sys::AVIO_FLAG_WRITE,
                    &(*raw).interrupt_callback,
                    &mut opts,
                );
                interrupt.disarm();
                sys::av_dict_free(&mut opts);
                if open_res < 0 {
                    return Err(if interrupt.is_cancelled() {
                        EgressError::Cancelled
                    } else {
                        EgressError::Transport(ffmpeg::Error::from(open_res).to_string())
                    });
                }
            }
            let _ = octx.as_mut_ptr();
            octx
        };

        let video_index = {
            let mut ost = octx
                .add_stream(ffmpeg::encoder::find(codec::Id::None))
                .map_err(|e| EgressError::Transport(e.to_string()))?;
            ost.set_parameters(self.video_params.as_params().clone());
            // SAFETY: newly added stream owns writable codec parameters.
            unsafe {
                (*ost.parameters().as_mut_ptr()).codec_tag = 0;
            }
            ost.set_rate(self.fps);
            ost.set_avg_frame_rate(self.fps);
            ost.index()
        };
        if self.apply_hvc1_tag {
            apply_video_codec_tag(&mut octx, video_index, self.video_params.as_params().id());
        }

        let mut audio = if let Some((ref params, tb)) = self.audio_params {
            let mut ost = octx
                .add_stream(ffmpeg::encoder::find(codec::Id::None))
                .map_err(|e| EgressError::Transport(e.to_string()))?;
            ost.set_parameters(params.as_params().clone());
            ost.set_time_base(tb);
            // SAFETY: newly added stream owns writable codec parameters.
            unsafe {
                (*ost.parameters().as_mut_ptr()).codec_tag = 0;
            }
            NetworkAudio::Copy {
                index: ost.index(),
                time_base: tb,
            }
        } else if self.synthesize_silent_audio {
            NetworkAudio::Silence(SilentAudio::new(&mut octx)?)
        } else {
            NetworkAudio::None
        };

        interrupt.arm(self.timeout);
        let hdr_res = octx
            .write_header_with(self.policy.muxer_options(self.color))
            .map(|_| ());
        interrupt.disarm();
        if let Err(err) = hdr_res {
            return Err(if interrupt.is_cancelled() {
                EgressError::Cancelled
            } else {
                EgressError::Transport(err.to_string())
            });
        }

        let video_time_base = octx
            .stream(video_index)
            .expect("video stream we just added")
            .time_base();
        match &mut audio {
            NetworkAudio::Copy { index, time_base } => {
                *time_base = octx
                    .stream(*index)
                    .expect("audio stream we just added")
                    .time_base();
            }
            NetworkAudio::Silence(silent) => {
                silent.output_time_base = octx
                    .stream(silent.stream_index)
                    .expect("silent audio stream we just added")
                    .time_base();
            }
            NetworkAudio::None => {}
        }

        self.active = Some(ActiveNetworkOutput {
            octx,
            interrupt,
            video_index,
            video_time_base,
            audio,
            header_written: true,
        });
        Ok(())
    }

    fn write_video(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
        _pts_us: i64,
        duration_us: i64,
    ) -> Result<(), EgressError> {
        let timeout = self.timeout;
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| EgressError::Transport("egress not connected".into()))?;
        let dst_tb = active.video_time_base;
        let video_index = active.video_index;
        packet.set_stream(video_index);
        packet.rescale_ts(src_tb, dst_tb);
        if packet.duration() <= 0 {
            packet.set_duration(duration_us.rescale(Rational(1, 1_000_000), dst_tb).max(1));
        }
        let video_pts = packet.pts().unwrap_or(0);
        let video_dur = packet.duration();
        active.with_deadline(timeout, |octx| packet.write_interleaved(octx))?;

        if let NetworkAudio::Silence(ref mut silent) = active.audio {
            if active.interrupt.is_cancelled() {
                return Err(EgressError::Cancelled);
            }
            active.interrupt.arm(timeout);
            let res = silent.write_for_video(&mut active.octx, video_pts, video_dur, dst_tb);
            active.interrupt.disarm();
            if let Err(err) = res {
                return Err(if active.interrupt.is_cancelled() {
                    EgressError::Cancelled
                } else {
                    err
                });
            }
        }
        Ok(())
    }

    fn write_audio(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
    ) -> Result<(), EgressError> {
        let timeout = self.timeout;
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| EgressError::Transport("egress not connected".into()))?;
        let NetworkAudio::Copy { index, time_base } = active.audio else {
            return Ok(());
        };
        packet.set_stream(index);
        packet.rescale_ts(src_tb, time_base);
        active.with_deadline(timeout, |octx| packet.write_interleaved(octx))
    }

    fn flush(&mut self) -> Result<(), EgressError> {
        let timeout = self.timeout;
        let Some(active) = self.active.as_mut() else {
            return Ok(());
        };
        active.with_deadline(timeout, |octx| {
            // SAFETY: uniquely owned output context; null packets request flush.
            unsafe {
                let raw = octx.as_mut_ptr();
                let res = sys::av_interleaved_write_frame(raw, ptr::null_mut());
                if res < 0 {
                    return Err(res.into());
                }
                if !(*raw).pb.is_null() {
                    sys::avio_flush((*raw).pb);
                    if (*(*raw).pb).error < 0 {
                        return Err((*(*raw).pb).error.into());
                    }
                }
            }
            Ok(())
        })
    }

    fn finish(&mut self, video_end_us: i64) -> Result<(), EgressError> {
        let timeout = self.timeout;
        let Some(mut active) = self.active.take() else {
            return Ok(());
        };
        if let NetworkAudio::Silence(ref mut silent) = active.audio {
            active.interrupt.arm(timeout);
            let res = silent.finish(&mut active.octx, video_end_us);
            active.interrupt.disarm();
            if let Err(err) = res {
                active.header_written = false;
                return Err(if active.interrupt.is_cancelled() {
                    EgressError::Cancelled
                } else {
                    err
                });
            }
        }
        if std::mem::take(&mut active.header_written) {
            active.with_deadline(timeout, |octx| octx.write_trailer())?;
        }
        Ok(())
    }
}

/// Minimal silent AAC track generator for RTMP FLV streams with no source audio.
pub(super) struct SilentAudio {
    encoder: ffmpeg::encoder::audio::Encoder,
    pub(super) stream_index: usize,
    pub(super) output_time_base: Rational,
    pub(super) frame: ffmpeg::frame::Audio,
    next_pts: Option<i64>,
    pub(super) samples_per_frame: usize,
    pub(super) sample_rate: u32,
}

// SAFETY: Exclusively owned by one `ActiveNetworkOutput` on the egress worker thread.
unsafe impl Send for SilentAudio {}

impl SilentAudio {
    pub(super) fn new(octx: &mut format::context::Output) -> Result<Self, EgressError> {
        let aac = ffmpeg::encoder::find(codec::Id::AAC)
            .ok_or_else(|| EgressError::InvalidConfig("AAC encoder not found".into()))?;
        let needs_global = octx.format().flags().contains(format::Flags::GLOBAL_HEADER);
        let mut ost = octx
            .add_stream(aac)
            .map_err(|e| EgressError::Transport(e.to_string()))?;
        let stream_index = ost.index();

        let sample_rate = 44_100u32;
        let mut enc = codec::context::Context::new_with_codec(aac)
            .encoder()
            .audio()
            .map_err(|e| EgressError::Transport(e.to_string()))?;
        enc.set_rate(sample_rate as i32);
        enc.set_format(ffmpeg::format::Sample::F32(
            ffmpeg::format::sample::Type::Planar,
        ));
        enc.set_channel_layout(ffmpeg::ChannelLayout::STEREO);
        enc.set_bit_rate(128_000);
        enc.set_time_base(Rational(1, sample_rate as i32));
        if needs_global {
            enc.set_flags(codec::Flags::GLOBAL_HEADER);
        }
        ost.set_parameters(&enc);
        let encoder = enc
            .open()
            .map_err(|e| EgressError::Transport(e.to_string()))?;
        ost.set_parameters(&encoder);

        // SAFETY: `encoder` is a live opened audio codec context.
        let frame_size = unsafe { (*encoder.as_ptr()).frame_size as usize };
        let samples_per_frame = if frame_size == 0 { 1024 } else { frame_size };

        let mut frame = ffmpeg::frame::Audio::new(
            ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Planar),
            samples_per_frame,
            ffmpeg::ChannelLayout::STEREO,
        );
        frame.set_rate(sample_rate);
        for plane in 0..frame.planes() {
            frame.data_mut(plane).fill(0);
        }

        Ok(Self {
            encoder,
            stream_index,
            output_time_base: Rational(0, 0),
            frame,
            next_pts: None,
            samples_per_frame,
            sample_rate,
        })
    }

    pub(super) fn write_for_video(
        &mut self,
        octx: &mut format::context::Output,
        start: i64,
        duration: i64,
        time_base: Rational,
    ) -> Result<(), EgressError> {
        let end = start.checked_add(duration).ok_or_else(|| {
            EgressError::InvalidConfig("stream video packet time overflow".into())
        })?;
        if self.next_pts.is_none() {
            self.next_pts = Some(start.rescale(time_base, (1, self.sample_rate as i32)));
        }
        self.write_up_to(octx, end, time_base)
    }

    fn write_up_to(
        &mut self,
        octx: &mut format::context::Output,
        video_pts: i64,
        video_time_base: Rational,
    ) -> Result<(), EgressError> {
        let target = video_pts.rescale(video_time_base, (1, self.sample_rate as i32));
        let Some(mut next_pts) = self.next_pts else {
            return Ok(());
        };
        while next_pts < target {
            self.frame.set_pts(Some(next_pts));
            self.encoder
                .send_frame(&self.frame)
                .map_err(|e| EgressError::Transport(e.to_string()))?;
            next_pts += self.samples_per_frame as i64;
            self.next_pts = Some(next_pts);
            self.drain_packets(octx)?;
        }
        Ok(())
    }

    pub(super) fn finish(
        &mut self,
        octx: &mut format::context::Output,
        end_us: i64,
    ) -> Result<(), EgressError> {
        self.write_up_to(octx, end_us, Rational(1, 1_000_000))?;
        self.encoder
            .send_eof()
            .map_err(|e| EgressError::Transport(e.to_string()))?;
        self.drain_packets(octx)
    }

    fn drain_packets(&mut self, octx: &mut format::context::Output) -> Result<(), EgressError> {
        let mut packet = ffmpeg::Packet::empty();
        loop {
            match self.encoder.receive_packet(&mut packet) {
                Ok(()) => {
                    packet.set_stream(self.stream_index);
                    packet.rescale_ts(Rational(1, self.sample_rate as i32), self.output_time_base);
                    packet
                        .write_interleaved(octx)
                        .map_err(|e| EgressError::Transport(e.to_string()))?;
                }
                Err(ffmpeg::Error::Eof) => return Ok(()),
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                    return Ok(());
                }
                Err(err) => return Err(EgressError::Transport(err.to_string())),
            }
        }
    }
}
