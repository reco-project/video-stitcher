//! FFmpeg-backed network/RTMP [`PacketSink`] with bounded interrupt deadlines
//! and minimal silent AAC synthesis for FLV players without source audio.

extern crate ffmpeg_next as ffmpeg;

use std::ffi::{CString, c_int, c_void};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ffmpeg::{Rational, Rescale, codec, format, sys};

use super::control::{EgressControl, EgressError};
use super::engine::PacketSink;
use super::ffmpeg_adapter::{FfmpegPacket, OwnedPacket, OwnedParameters, write_packet_interleaved};
use super::queue::WriteContext;
use crate::ffmpeg::encoder::container::{ContainerPolicy, OutputColor, apply_video_codec_tag};
use crate::output::AudioMuteControl;

/// Maximum FFmpeg muxer interleave buffering delta (50 ms) on live network sinks so
/// delayed or sparse audio never stalls live video delivery.
const LIVE_MAX_INTERLEAVE_DELTA_US: i64 = 50_000;

/// FFmpeg `FF_PROFILE_AAC_LOW` / `AV_PROFILE_AAC_LOW` value across FFmpeg 5–9.
const PROFILE_AAC_LOW: i32 = 1;

/// FFmpeg `FF_PROFILE_UNKNOWN` / `AV_PROFILE_UNKNOWN` sentinel across FFmpeg 5–9.
const PROFILE_UNKNOWN: i32 = -99;

/// MPEG-4 Audio ADTS sampling frequency index table (ISO/IEC 14496-3).
fn adts_sample_rate_index(sample_rate: i32) -> Option<u8> {
    const TABLE: [i32; 13] = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ];
    TABLE
        .iter()
        .position(|&sr| sr == sample_rate)
        .map(|idx| idx as u8)
}

/// Wrap a raw AAC-LC frame in a 7-byte MPEG-4 ADTS header (`protection_absent = 1`).
fn wrap_aac_lc_adts(raw_frame: &[u8], sr_idx: u8, channels: u8) -> Option<Vec<u8>> {
    let frame_len = 7usize.checked_add(raw_frame.len())?;
    if frame_len > 0x1FFF || !matches!(channels, 1 | 2) || sr_idx > 12 {
        return None;
    }
    const PROFILE_LC: u8 = 1; // audioObjectType (2) - 1
    let mut out = Vec::with_capacity(frame_len);
    out.extend_from_slice(&[
        0xFF,
        0xF1,
        (PROFILE_LC << 6) | ((sr_idx & 0x0F) << 2) | ((channels >> 2) & 0x01),
        ((channels & 0x03) << 6) | (((frame_len >> 11) & 0x03) as u8),
        ((frame_len >> 3) & 0xFF) as u8,
        (((frame_len & 0x07) << 5) as u8) | 0x1F,
        0xFC,
    ]);
    out.extend_from_slice(raw_frame);
    Some(out)
}

/// Strip an optional trailing explicit-SBR-off extension (`0x56, 0xe5, 0x00`) from an
/// AAC-LC `AudioSpecificConfig`, returning the core config bytes when the bitstream is
/// standard 1024-sample AAC-LC without extensions or program-config elements.
fn strip_aac_lc_explicit_sbr_off(extradata: &[u8]) -> Option<&[u8]> {
    const EXPLICIT_SBR_OFF: [u8; 3] = [0x56, 0xe5, 0x00];
    if extradata.len() < 2 {
        return None;
    }
    let object_type = extradata[0] >> 3;
    if object_type != 2 {
        return None;
    }
    let sr_index = ((extradata[0] & 0x07) << 1) | (extradata[1] >> 7);
    let core_len = if sr_index == 15 { 5 } else { 2 };
    if extradata.len() < core_len {
        return None;
    }
    // Reject 960-sample frames (`frameLengthFlag`), core-coder dependence, or GA extensions.
    if (extradata[core_len - 1] & 0x07) != 0 {
        return None;
    }
    let chan_cfg = if sr_index == 15 {
        (extradata[4] >> 3) & 0x0f
    } else {
        (extradata[1] >> 3) & 0x0f
    };
    if chan_cfg == 0 {
        return None;
    }
    let tail = &extradata[core_len..];
    if tail.is_empty() || tail == EXPLICIT_SBR_OFF {
        Some(&extradata[..core_len])
    } else {
        None
    }
}

/// True when `source` and `encoder` describe bit-compatible AAC-LC bitstreams
/// (accepting exact byte parity as well as 2-byte MPEG-TS ADTS-to-ASC configs
/// paired with FFmpeg's 5-byte explicit-SBR-off `AudioSpecificConfig`).
pub(super) fn aac_lc_extradata_compatible(source: &[u8], encoder: &[u8]) -> bool {
    if source.is_empty() || encoder.is_empty() {
        return false;
    }
    if source == encoder {
        return true;
    }
    match (
        strip_aac_lc_explicit_sbr_off(source),
        strip_aac_lc_explicit_sbr_off(encoder),
    ) {
        (Some(src_core), Some(enc_core)) => src_core == enc_core,
        _ => false,
    }
}

/// Pre-encoded or zero-filled silent audio packet template verified against an opened
/// stream's exact codec parameters, enabling lock-free runtime mute and leading-gap
/// silence synthesis without injecting mismatched codec payloads or disturbing monotonic DTS.
pub(crate) enum SilentAudioFrame {
    /// Steady-state silent encoded frame payload verified against stream `extradata` (e.g. AAC-LC).
    FixedPayload {
        bytes: Vec<u8>,
        sample_rate: i32,
        frame_samples: i64,
    },
    /// Uncompressed PCM silence byte (`0x00` for signed/float PCM, `0x80` for unsigned 8-bit PCM).
    FillByte {
        byte: u8,
        sample_rate: i32,
        frame_samples: i64,
        bytes_per_sample_frame: usize,
    },
}

impl SilentAudioFrame {
    /// Build a codec-exact silent packet template matching `params`, or `None` when runtime
    /// silence substitution cannot guarantee bitstream compatibility (callers then drop muted
    /// packets cleanly rather than mixing incompatible payloads).
    pub(crate) fn for_params(params: &codec::Parameters) -> Option<Self> {
        let id = params.id();
        if id == codec::Id::AAC {
            return Self::for_aac(params);
        }
        let (byte, bytes_per_sample) = match id {
            codec::Id::PCM_U8 => (0x80, 1usize),
            codec::Id::PCM_S8 => (0x00, 1),
            codec::Id::PCM_S16LE | codec::Id::PCM_S16BE => (0x00, 2),
            codec::Id::PCM_S24LE | codec::Id::PCM_S24BE => (0x00, 3),
            codec::Id::PCM_S32LE
            | codec::Id::PCM_S32BE
            | codec::Id::PCM_F32LE
            | codec::Id::PCM_F32BE => (0x00, 4),
            codec::Id::PCM_F64LE | codec::Id::PCM_F64BE => (0x00, 8),
            _ => return None,
        };
        // SAFETY: `params` owns a live `AVCodecParameters`.
        let (sample_rate, nb_channels) = unsafe {
            let raw = &*params.as_ptr();
            (raw.sample_rate, raw.ch_layout.nb_channels)
        };
        let bytes_per_sample_frame = if nb_channels > 0 {
            (nb_channels as usize).saturating_mul(bytes_per_sample)
        } else {
            0
        };
        Some(Self::FillByte {
            byte,
            sample_rate,
            frame_samples: 1024,
            bytes_per_sample_frame,
        })
    }

    fn for_aac(params: &codec::Parameters) -> Option<Self> {
        // SAFETY: `params` owns a live `AVCodecParameters`.
        let (sample_rate, nb_channels, profile, source_extradata) = unsafe {
            let raw = &*params.as_ptr();
            let extradata = if raw.extradata.is_null() || raw.extradata_size <= 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(raw.extradata, raw.extradata_size as usize).to_vec()
            };
            (
                raw.sample_rate,
                raw.ch_layout.nb_channels,
                raw.profile,
                extradata,
            )
        };
        if sample_rate <= 0 || nb_channels <= 0 {
            return None;
        }
        let adts_sr_idx = if source_extradata.is_empty() {
            if !matches!(profile, PROFILE_AAC_LOW | PROFILE_UNKNOWN)
                || !matches!(nb_channels, 1 | 2)
            {
                return None;
            }
            Some(adts_sample_rate_index(sample_rate)?)
        } else {
            None
        };
        let aac = ffmpeg::encoder::find(codec::Id::AAC)?;
        let mut enc = codec::context::Context::new_with_codec(aac)
            .encoder()
            .audio()
            .ok()?;
        let layout = ffmpeg::ChannelLayout::default(nb_channels);
        if layout.channels() != nb_channels {
            return None;
        }
        enc.set_rate(sample_rate);
        enc.set_format(ffmpeg::format::Sample::F32(
            ffmpeg::format::sample::Type::Planar,
        ));
        enc.set_channel_layout(layout);
        // Copy exact source AVChannelLayout across FFmpeg 5.1–9+ when specified.
        // SAFETY: both `enc` and `params` own live FFmpeg structs.
        unsafe {
            let src_layout = &(*params.as_ptr()).ch_layout;
            if src_layout.order != sys::AVChannelOrder::AV_CHANNEL_ORDER_UNSPEC
                && sys::av_channel_layout_copy(&mut (*enc.as_mut_ptr()).ch_layout, src_layout) < 0
            {
                return None;
            }
        }
        enc.set_bit_rate(128_000);
        enc.set_time_base(Rational(1, sample_rate));
        enc.set_flags(codec::Flags::GLOBAL_HEADER);
        let mut encoder = enc.open().ok()?;

        // Require semantic AAC-LC AudioSpecificConfig parity so we never mix
        // AAC-LC frames into HE-AAC/SBR or mismatched channel/sample-rate bitstreams,
        // while accepting 2-byte MPEG-TS ADTS-to-ASC configs alongside FFmpeg's 5-byte form
        // and raw ADTS streams (empty extradata) wrapped in a matching 7-byte ADTS header.
        // SAFETY: `encoder` is a live opened audio codec context.
        let (enc_extradata, frame_size) = unsafe {
            let raw = &*encoder.as_ptr();
            let ed = if raw.extradata.is_null() || raw.extradata_size <= 0 {
                &[]
            } else {
                std::slice::from_raw_parts(raw.extradata, raw.extradata_size as usize)
            };
            let fs = if raw.frame_size <= 0 {
                1024
            } else {
                raw.frame_size as usize
            };
            (ed, fs)
        };
        if adts_sr_idx.is_some() {
            strip_aac_lc_explicit_sbr_off(enc_extradata)?;
        } else if !aac_lc_extradata_compatible(&source_extradata, enc_extradata) {
            return None;
        }

        let mut frame = ffmpeg::frame::Audio::empty();
        frame.set_format(ffmpeg::format::Sample::F32(
            ffmpeg::format::sample::Type::Planar,
        ));
        frame.set_samples(frame_size);
        frame.set_channel_layout(layout);
        // SAFETY: `frame` and `encoder` own live FFmpeg structs; copy exact `ch_layout`
        // before allocating plane buffers so FFmpeg 6–9 agree on channel count and order.
        unsafe {
            if sys::av_channel_layout_copy(
                &mut (*frame.as_mut_ptr()).ch_layout,
                &(*encoder.as_ptr()).ch_layout,
            ) < 0
            {
                return None;
            }
            if sys::av_frame_get_buffer(frame.as_mut_ptr(), 0) < 0 {
                return None;
            }
        }
        frame.set_rate(sample_rate as u32);
        if frame.planes() != nb_channels as usize {
            return None;
        }
        for plane in 0..frame.planes() {
            frame.data_mut(plane).fill(0);
        }

        let mut steady_payload: Option<Vec<u8>> = None;
        let mut fallback_payload: Option<Vec<u8>> = None;
        let mut pkt = ffmpeg::Packet::empty();
        for i in 0..3i64 {
            frame.set_pts(Some(i * frame_size as i64));
            encoder.send_frame(&frame).ok()?;
            while encoder.receive_packet(&mut pkt).is_ok() {
                if let Some(data) = pkt.data()
                    && !data.is_empty()
                {
                    if pkt.pts().is_some_and(|p| p >= frame_size as i64) {
                        steady_payload = Some(data.to_vec());
                    }
                    fallback_payload = Some(data.to_vec());
                }
            }
        }
        let _ = encoder.send_eof();
        while encoder.receive_packet(&mut pkt).is_ok() {
            if let Some(data) = pkt.data()
                && !data.is_empty()
            {
                if steady_payload.is_none() && pkt.pts().is_some_and(|p| p >= frame_size as i64) {
                    steady_payload = Some(data.to_vec());
                }
                if fallback_payload.is_none() {
                    fallback_payload = Some(data.to_vec());
                }
            }
        }
        let raw_payload = steady_payload.or(fallback_payload)?;
        let bytes = match adts_sr_idx {
            Some(sr_idx) => wrap_aac_lc_adts(&raw_payload, sr_idx, nb_channels as u8)?,
            None => raw_payload,
        };
        Some(Self::FixedPayload {
            bytes,
            sample_rate,
            frame_samples: frame_size as i64,
        })
    }

    fn framing(&self) -> Option<(i32, i64)> {
        match self {
            Self::FixedPayload {
                sample_rate,
                frame_samples,
                ..
            } if *sample_rate > 0 && *frame_samples > 0 => Some((*sample_rate, *frame_samples)),
            Self::FillByte {
                sample_rate,
                frame_samples,
                bytes_per_sample_frame,
                ..
            } if *sample_rate > 0 && *frame_samples > 0 && *bytes_per_sample_frame > 0 => {
                Some((*sample_rate, *frame_samples))
            }
            _ => None,
        }
    }

    fn make_timed_packet(&self, samples: i64) -> Option<ffmpeg::Packet> {
        match self {
            Self::FixedPayload { bytes, .. } => Some(ffmpeg::Packet::copy(bytes)),
            Self::FillByte {
                byte,
                bytes_per_sample_frame,
                ..
            } => {
                let len = usize::try_from(samples)
                    .ok()?
                    .checked_mul(*bytes_per_sample_frame)?;
                let mut pkt = ffmpeg::Packet::new(len);
                if let Some(data) = pkt.data_mut() {
                    data.fill(*byte);
                }
                Some(pkt)
            }
        }
    }

    /// Synthesize a silent packet preserving `src`'s exact timestamps, duration, and key flag.
    pub(super) fn make_packet_like(&self, src: &ffmpeg::Packet) -> ffmpeg::Packet {
        let mut out = match self {
            Self::FixedPayload { bytes, .. } => ffmpeg::Packet::copy(bytes),
            Self::FillByte { byte, .. } => {
                let mut pkt = ffmpeg::Packet::new(src.size());
                if let Some(data) = pkt.data_mut() {
                    data.fill(*byte);
                }
                pkt
            }
        };
        out.set_pts(src.pts());
        out.set_dts(src.dts());
        out.set_duration(src.duration());
        if src.is_key() {
            out.set_flags(ffmpeg::packet::Flags::KEY);
        }
        out
    }
}

/// Progressive leading silent-frame synthesizer for positive audio delays on
/// streamable/fragmented containers (`FLV`, fragmented `MP4`).
pub(crate) struct LeadingSilence {
    limit_us: i64,
    received_real_audio: bool,
    next_sample: i64,
    last_dst_dts: Option<i64>,
}

impl LeadingSilence {
    pub(crate) fn new(limit_us: i64) -> Self {
        Self {
            limit_us: limit_us.max(0),
            received_real_audio: false,
            next_sample: 0,
            last_dst_dts: None,
        }
    }

    pub(crate) fn is_pending(&self) -> bool {
        !self.received_real_audio && self.limit_us > 0
    }

    pub(crate) fn last_dst_dts(&self) -> Option<i64> {
        self.last_dst_dts
    }

    pub(crate) fn cancel_pending(&mut self) {
        self.received_real_audio = true;
    }

    /// Emit leading silent frames covering `[next_sample, min(video_pts_us, limit_us)]`.
    pub(crate) fn emit_up_to_video<E>(
        &mut self,
        template: &SilentAudioFrame,
        stream_index: usize,
        dst_tb: Rational,
        video_pts_us: i64,
        write: impl FnMut(ffmpeg::Packet) -> Result<(), E>,
    ) -> Result<(), E> {
        if !self.is_pending() {
            return Ok(());
        }
        let target_us = video_pts_us.min(self.limit_us);
        if target_us <= 0 {
            return Ok(());
        }
        let target_dst = target_us.rescale(Rational(1, 1_000_000), dst_tb);
        self.emit_frames_until(template, stream_index, dst_tb, target_dst, write)
    }

    /// Emit any remaining leading silent frames strictly preceding the first real audio packet.
    pub(crate) fn emit_before_first_audio<E>(
        &mut self,
        template: &SilentAudioFrame,
        stream_index: usize,
        dst_tb: Rational,
        first_audio_dst_dts: i64,
        fill_gap: bool,
        write: impl FnMut(ffmpeg::Packet) -> Result<(), E>,
    ) -> Result<(), E> {
        if self.received_real_audio {
            return Ok(());
        }
        self.received_real_audio = true;
        if (!fill_gap && self.limit_us <= 0) || first_audio_dst_dts <= 0 {
            return Ok(());
        }
        self.emit_frames_until(template, stream_index, dst_tb, first_audio_dst_dts, write)
    }

    fn emit_frames_until<E>(
        &mut self,
        template: &SilentAudioFrame,
        stream_index: usize,
        dst_tb: Rational,
        target_dst: i64,
        mut write: impl FnMut(ffmpeg::Packet) -> Result<(), E>,
    ) -> Result<(), E> {
        let Some((sample_rate, frame_samples)) = template.framing() else {
            return Ok(());
        };
        let sample_tb = Rational(1, sample_rate);
        loop {
            let start_sample = self.next_sample;
            let Some(end_sample) = start_sample.checked_add(frame_samples) else {
                break;
            };
            let dst_pts = start_sample.rescale(sample_tb, dst_tb);
            let dst_end = end_sample.rescale(sample_tb, dst_tb);
            if dst_end > target_dst || dst_pts >= target_dst {
                break;
            }
            if self.last_dst_dts.is_some_and(|prev| dst_pts <= prev) {
                break;
            }
            let Some(mut pkt) = template.make_timed_packet(frame_samples) else {
                break;
            };
            pkt.set_stream(stream_index);
            pkt.set_pts(Some(dst_pts));
            pkt.set_dts(Some(dst_pts));
            pkt.set_duration((dst_end - dst_pts).max(1));
            pkt.set_flags(ffmpeg::packet::Flags::KEY);
            write(pkt)?;
            self.next_sample = end_sample;
            self.last_dst_dts = Some(dst_pts);
        }
        Ok(())
    }
}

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

/// Classify an FFmpeg negative status code before stringifying so configuration
/// and authorization failures fail fast instead of burning reconnect attempts.
pub(super) fn classify_ffmpeg_code(code: c_int, cancelled: bool) -> EgressError {
    if cancelled {
        return EgressError::Cancelled;
    }
    let msg = ffmpeg::Error::from(code).to_string();
    if code == sys::AVERROR_PROTOCOL_NOT_FOUND
        || code == sys::AVERROR_MUXER_NOT_FOUND
        || code == sys::AVERROR_ENCODER_NOT_FOUND
        || code == sys::AVERROR_OPTION_NOT_FOUND
        || code == sys::AVERROR(sys::EINVAL)
        || code == sys::AVERROR_INVALIDDATA
    {
        EgressError::InvalidConfig(msg)
    } else if code == sys::AVERROR_HTTP_UNAUTHORIZED
        || code == sys::AVERROR_HTTP_FORBIDDEN
        || code == sys::AVERROR(sys::EACCES)
    {
        EgressError::Fatal(msg)
    } else {
        EgressError::Transport(msg)
    }
}

fn classify_ffmpeg_error(err: ffmpeg::Error, cancelled: bool) -> EgressError {
    classify_ffmpeg_code(c_int::from(err), cancelled)
}

struct InterruptState {
    control: EgressControl,
    op_deadline_us: AtomicU64,
}

impl InterruptState {
    fn new(control: EgressControl) -> Arc<Self> {
        Arc::new(Self {
            control,
            op_deadline_us: AtomicU64::new(u64::MAX),
        })
    }

    fn is_cancelled(&self) -> bool {
        self.control.is_cancelled()
    }

    fn arm(&self, timeout: Duration) {
        let effective = self.control.effective_timeout(timeout);
        let deadline = self
            .control
            .elapsed_us()
            .saturating_add(effective.as_micros().min(u64::MAX as u128) as u64);
        self.op_deadline_us.store(deadline, Ordering::Relaxed);
    }

    fn disarm(&self) {
        self.op_deadline_us.store(u64::MAX, Ordering::Relaxed);
    }
}

extern "C" fn interrupt_cb(opaque: *mut c_void) -> c_int {
    // SAFETY: `ActiveNetworkOutput` drops `octx` before `interrupt` so pointer stays valid.
    let state = unsafe { &*opaque.cast::<InterruptState>() };
    if state.control.is_cancelled() || state.control.is_finish_expired() {
        return 1;
    }
    (state.control.elapsed_us() >= state.op_deadline_us.load(Ordering::Relaxed)) as c_int
}

enum NetworkAudio {
    None,
    Copy {
        index: usize,
        time_base: Rational,
        silent_frame: Option<SilentAudioFrame>,
        leading_silence: LeadingSilence,
    },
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
    last_video_end_us: i64,
}

// SAFETY: Exclusively owned by the single `LiveEgress` worker thread.
unsafe impl Send for ActiveNetworkOutput {}

impl ActiveNetworkOutput {
    fn map_err(&self, err: ffmpeg::Error) -> EgressError {
        classify_ffmpeg_error(err, self.interrupt.is_cancelled())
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
    audio_mute: AudioMuteControl,
    leading_silence_limit_us: i64,
    connected_once: bool,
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
        audio_mute: AudioMuteControl,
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
            audio_mute,
            leading_silence_limit_us: 0,
            connected_once: false,
            active: None,
        }
    }

    pub(crate) fn with_leading_silence_limit_us(mut self, limit_us: i64) -> Self {
        self.leading_silence_limit_us = limit_us.max(0);
        self
    }

    #[cfg(test)]
    pub(super) fn bytes_written(&self) -> i64 {
        let Some(active) = self.active.as_ref() else {
            return 0;
        };
        // SAFETY: `active.octx` owns a live `AVFormatContext`; `SEEK_CUR` (1) with offset 0
        // matches FFmpeg's inline `avio_tell(pb)` without flushing the interleaver.
        unsafe {
            let pb = (*active.octx.as_ptr()).pb;
            if pb.is_null() {
                0
            } else {
                sys::avio_seek(pb, 0, 1)
            }
        }
    }

    fn write_video(
        &mut self,
        packet: &mut OwnedPacket,
        src_tb: Rational,
        pts_us: i64,
        duration_us: i64,
        discontinuity: bool,
        timeout: Duration,
    ) -> Result<(), EgressError> {
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| EgressError::Transport("egress not connected".into()))?;
        if let NetworkAudio::Copy {
            index,
            time_base,
            silent_frame: Some(ref template),
            ref mut leading_silence,
        } = active.audio
            && leading_silence.is_pending()
        {
            if discontinuity {
                leading_silence.cancel_pending();
            } else {
                if active.interrupt.is_cancelled() {
                    return Err(EgressError::Cancelled);
                }
                let video_dts_us = packet
                    .as_packet()
                    .dts()
                    .or_else(|| packet.as_packet().pts())
                    .map_or(pts_us, |ts| ts.rescale(src_tb, Rational(1, 1_000_000)));
                active.interrupt.arm(timeout);
                let res = leading_silence.emit_up_to_video(
                    template,
                    index,
                    time_base,
                    video_dts_us,
                    |mut silent| {
                        write_packet_interleaved(&mut silent, &mut active.octx).map_err(|err| {
                            classify_ffmpeg_error(err, active.interrupt.is_cancelled())
                        })
                    },
                );
                active.interrupt.disarm();
                res?;
            }
        }
        let dst_tb = active.video_time_base;
        let video_index = active.video_index;
        let (video_pts, video_dur) =
            packet.prepare_for_mux(video_index, src_tb, dst_tb, Some(duration_us));
        let packet_end_us = video_pts
            .saturating_add(video_dur.max(0))
            .rescale(dst_tb, Rational(1, 1_000_000))
            .max(pts_us.saturating_add(duration_us.max(0)));
        active.last_video_end_us = active.last_video_end_us.max(packet_end_us);
        active.with_deadline(timeout, |octx| packet.write_interleaved(octx))?;

        if let NetworkAudio::Silence(ref mut silent) = active.audio {
            if active.interrupt.is_cancelled() {
                return Err(EgressError::Cancelled);
            }
            active.interrupt.arm(timeout);
            let res = silent.write_for_video(
                &mut active.octx,
                video_pts,
                video_dur,
                dst_tb,
                discontinuity,
            );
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
        packet: &mut OwnedPacket,
        src_tb: Rational,
        muted_at_enqueue: bool,
        discontinuity: bool,
        timeout: Duration,
    ) -> Result<(), EgressError> {
        let muted = muted_at_enqueue || self.audio_mute.is_live_muted();
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| EgressError::Transport("egress not connected".into()))?;
        let NetworkAudio::Copy {
            index,
            time_base,
            ref silent_frame,
            ref mut leading_silence,
        } = active.audio
        else {
            return Ok(());
        };
        if discontinuity {
            leading_silence.cancel_pending();
        }
        let dst_dts = packet
            .as_packet()
            .dts()
            .or_else(|| packet.as_packet().pts())
            .unwrap_or(0)
            .rescale(src_tb, time_base);
        if let Some(template) = silent_frame {
            if active.interrupt.is_cancelled() {
                return Err(EgressError::Cancelled);
            }
            active.interrupt.arm(timeout);
            let res = leading_silence.emit_before_first_audio(
                template,
                index,
                time_base,
                dst_dts,
                false,
                |mut silent| {
                    write_packet_interleaved(&mut silent, &mut active.octx)
                        .map_err(|err| classify_ffmpeg_error(err, active.interrupt.is_cancelled()))
                },
            );
            active.interrupt.disarm();
            res?;
        }
        if leading_silence
            .last_dst_dts()
            .is_some_and(|prev| dst_dts <= prev)
        {
            return Ok(());
        }
        if muted {
            let Some(template) = silent_frame else {
                // Never inject mismatched codec packets into an already-opened stream;
                // flush buffered video packets so FFmpeg's interleaver does not stall live video.
                return active.with_deadline(timeout, |octx| {
                    // SAFETY: uniquely owned output context; null packet flushes interleaver queue.
                    let res = unsafe {
                        sys::av_interleaved_write_frame(octx.as_mut_ptr(), ptr::null_mut())
                    };
                    if res < 0 { Err(res.into()) } else { Ok(()) }
                });
            };
            let mut silent = template.make_packet_like(packet.as_packet());
            silent.set_stream(index);
            silent.rescale_ts(src_tb, time_base);
            return active
                .with_deadline(timeout, |octx| write_packet_interleaved(&mut silent, octx));
        }
        let _ = packet.prepare_for_mux(index, src_tb, time_base, None);
        active.with_deadline(timeout, |octx| packet.write_interleaved(octx))
    }
}

impl PacketSink for NetworkSink {
    type Packet = FfmpegPacket;

    fn connect(&mut self, control: &EgressControl) -> Result<(), EgressError> {
        // Close any previous broken session before opening a fresh one.
        self.active = None;

        let url_c = CString::new(self.url.as_str())
            .map_err(|_| EgressError::InvalidConfig("output URL contains NUL".into()))?;
        let muxer_c = CString::new(self.policy.muxer_name()).expect("static muxer name");
        let timeout = control.network_timeout();
        let interrupt = InterruptState::new(control.clone());
        if interrupt.is_cancelled() {
            return Err(EgressError::Cancelled);
        }

        // SAFETY: allocate unique output context, wrap immediately so failed setup releases it cleanly.
        let octx = unsafe {
            let mut raw = ptr::null_mut();
            let res = sys::avformat_alloc_output_context2(
                &mut raw,
                ptr::null(),
                muxer_c.as_ptr(),
                url_c.as_ptr(),
            );
            if res < 0 {
                return Err(classify_ffmpeg_code(res, interrupt.is_cancelled()));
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
                        return Err(classify_ffmpeg_code(set_res, interrupt.is_cancelled()));
                    }
                }
                interrupt.arm(timeout);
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
                    return Err(classify_ffmpeg_code(open_res, interrupt.is_cancelled()));
                }
            }
            let _ = octx.as_mut_ptr();
            octx
        };

        // Wrap `octx` immediately in `ActiveNetworkOutput` (`header_written = false`) so
        // any error during stream setup or `write_header` still drops `octx` with a bounded
        // `interrupt` deadline rather than hanging inside `avio_closep`.
        let mut active = ActiveNetworkOutput {
            octx,
            interrupt,
            video_index: 0,
            video_time_base: Rational(0, 1),
            audio: NetworkAudio::None,
            header_written: false,
            last_video_end_us: 0,
        };

        active.video_index = {
            let mut ost = active
                .octx
                .add_stream(ffmpeg::encoder::find(codec::Id::None))
                .map_err(|e| classify_ffmpeg_error(e, active.interrupt.is_cancelled()))?;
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
            apply_video_codec_tag(
                &mut active.octx,
                active.video_index,
                self.video_params.as_params().id(),
            );
        }

        active.audio = if let Some((ref params, tb)) = self.audio_params {
            let mut ost = active
                .octx
                .add_stream(ffmpeg::encoder::find(codec::Id::None))
                .map_err(|e| classify_ffmpeg_error(e, active.interrupt.is_cancelled()))?;
            ost.set_parameters(params.as_params().clone());
            ost.set_time_base(tb);
            // SAFETY: newly added stream owns writable codec parameters.
            unsafe {
                (*ost.parameters().as_mut_ptr()).codec_tag = 0;
            }
            let index = ost.index();
            let silent_frame = SilentAudioFrame::for_params(params.as_params());
            NetworkAudio::Copy {
                index,
                time_base: tb,
                silent_frame,
                leading_silence: LeadingSilence::new(if self.connected_once {
                    0
                } else {
                    self.leading_silence_limit_us
                }),
            }
        } else if self.synthesize_silent_audio {
            NetworkAudio::Silence(SilentAudio::new(&mut active.octx)?)
        } else {
            NetworkAudio::None
        };

        // Bound muxer interleave buffering unconditionally on live network sinks so delayed,
        // early-ending (negative delay), muted, or sparse audio never stalls live video.
        // SAFETY: `active.octx` is uniquely owned before `write_header_with`.
        unsafe {
            (*active.octx.as_mut_ptr()).max_interleave_delta = LIVE_MAX_INTERLEAVE_DELTA_US;
        }

        active.with_deadline(timeout, |octx| {
            octx.write_header_with(self.policy.muxer_options(self.color))
                .map(|_| ())
        })?;
        active.header_written = true;

        active.video_time_base = active
            .octx
            .stream(active.video_index)
            .expect("video stream we just added")
            .time_base();
        match &mut active.audio {
            NetworkAudio::Copy {
                index, time_base, ..
            } => {
                *time_base = active
                    .octx
                    .stream(*index)
                    .expect("audio stream we just added")
                    .time_base();
            }
            NetworkAudio::Silence(silent) => {
                silent.output_time_base = active
                    .octx
                    .stream(silent.stream_index)
                    .expect("silent audio stream we just added")
                    .time_base();
            }
            NetworkAudio::None => {}
        }

        self.connected_once = true;
        self.active = Some(active);
        Ok(())
    }

    fn write(
        &mut self,
        packet: Self::Packet,
        ctx: WriteContext,
        control: &EgressControl,
    ) -> Result<(), EgressError> {
        let timeout = control.network_timeout();
        match packet {
            FfmpegPacket::Video {
                mut packet,
                src_tb,
                pts_us,
                duration_us,
            } => self.write_video(
                &mut packet,
                src_tb,
                pts_us,
                duration_us,
                ctx.discontinuity,
                timeout,
            ),
            FfmpegPacket::Audio {
                mut packet,
                src_tb,
                muted_at_enqueue,
            } => self.write_audio(
                &mut packet,
                src_tb,
                muted_at_enqueue,
                ctx.discontinuity,
                timeout,
            ),
        }
    }

    fn flush(&mut self, control: &EgressControl) -> Result<(), EgressError> {
        let timeout = control.network_timeout();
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

    fn finish(&mut self, control: &EgressControl) -> Result<(), EgressError> {
        let timeout = control.network_timeout();
        let Some(mut active) = self.active.take() else {
            return Ok(());
        };
        let video_end_us = active.last_video_end_us;
        if let NetworkAudio::Copy {
            index,
            time_base,
            silent_frame: Some(ref template),
            ref mut leading_silence,
        } = active.audio
            && leading_silence.is_pending()
        {
            active.interrupt.arm(timeout);
            let res = leading_silence.emit_up_to_video(
                template,
                index,
                time_base,
                video_end_us,
                |mut silent| {
                    write_packet_interleaved(&mut silent, &mut active.octx)
                        .map_err(|err| classify_ffmpeg_error(err, active.interrupt.is_cancelled()))
                },
            );
            active.interrupt.disarm();
            if let Err(err) = res {
                active.header_written = false;
                return Err(err);
            }
        }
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
            .map_err(|e| classify_ffmpeg_error(e, false))?;
        let stream_index = ost.index();

        let sample_rate = 44_100u32;
        let mut enc = codec::context::Context::new_with_codec(aac)
            .encoder()
            .audio()
            .map_err(|e| classify_ffmpeg_error(e, false))?;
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
        let encoder = enc.open().map_err(|e| classify_ffmpeg_error(e, false))?;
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
        discontinuity: bool,
    ) -> Result<(), EgressError> {
        let end = start.checked_add(duration).ok_or_else(|| {
            EgressError::InvalidConfig("stream video packet time overflow".into())
        })?;
        let start_samples = start.rescale(time_base, (1, self.sample_rate as i32));
        if self.next_pts.is_none() {
            self.next_pts = Some(start_samples);
        } else if discontinuity
            && let Some(next_pts) = self.next_pts
            && start_samples > next_pts
        {
            self.next_pts = Some(start_samples);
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
                .map_err(|e| classify_ffmpeg_error(e, false))?;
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
            .map_err(|e| classify_ffmpeg_error(e, false))?;
        self.drain_packets(octx)
    }

    fn drain_packets(&mut self, octx: &mut format::context::Output) -> Result<(), EgressError> {
        let mut packet = ffmpeg::Packet::empty();
        loop {
            match self.encoder.receive_packet(&mut packet) {
                Ok(()) => {
                    packet.set_stream(self.stream_index);
                    packet.rescale_ts(Rational(1, self.sample_rate as i32), self.output_time_base);
                    write_packet_interleaved(&mut packet, octx)
                        .map_err(|e| classify_ffmpeg_error(e, false))?;
                }
                Err(ffmpeg::Error::Eof) => return Ok(()),
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                    return Ok(());
                }
                Err(err) => return Err(classify_ffmpeg_error(err, false)),
            }
        }
    }
}
