//! Decode -> resample (48 kHz F32 planar) -> pure-Rust DSP -> AAC-LC transcode path
//! for [`super::audio::AudioPassthrough`] when [`AudioCleanupConfig`] is enabled.

use std::collections::VecDeque;
use std::ffi::c_int;
use std::mem::MaybeUninit;
use std::ptr;

use ffmpeg_next::format::{Sample, sample::Type as SampleType};
use ffmpeg_next::{self as ffmpeg, Rational, Rescale, codec, ffi};

use crate::audio::AudioCleanupProcessor;
use crate::output::AudioCleanupConfig;

use super::super::live_audio::{LiveAudio, TIME_BASE as LIVE_AUDIO_TIME_BASE};
use super::EncodeError;
use super::audio::{FileAudio, is_valid_time_base};

/// Fixed output sample rate for cleaned AAC-LC audio.
const OUT_SAMPLE_RATE: u32 = 48_000;
/// Encoder sample-clock time base (`1 / 48000`).
const ENC_TIME_BASE: Rational = Rational(1, OUT_SAMPLE_RATE as i32);
/// Discontinuity threshold (20 ms at 48 kHz) for gap flushing and DSP state reset.
const GAP_TOLERANCE_SAMPLES: i64 = (OUT_SAMPLE_RATE / 50) as i64;
/// Target AAC-LC bitrate for stereo output.
const STEREO_BITRATE: usize = 128_000;
/// Target AAC-LC bitrate for mono output.
const MONO_BITRATE: usize = 96_000;

/// Deeply-owned FFmpeg `AVChannelLayout` that releases any custom channel map (`u.map`) on drop.
///
/// Using `av_channel_layout_copy` / `av_channel_layout_uninit` avoids `ffmpeg-next`'s shallow
/// `Copy` `ChannelLayout` wrapper, which leaves dangling `u.map` pointers across `av_frame_unref`
/// on FFmpeg 7+ when inputs carry custom channel orders (e.g. Right-then-Left MOV streams).
struct OwnedChannelLayout {
    raw: ffi::AVChannelLayout,
}

// SAFETY: `AVChannelLayout` owns its optional heap `u.map` exclusively once copied via
// `av_channel_layout_copy`, with no thread-local state.
unsafe impl Send for OwnedChannelLayout {}

/// Resolved native resampler input layout and optional custom channel permutation.
struct SwrInputLayout {
    layout: OwnedChannelLayout,
    channel_map: Option<Box<[c_int]>>,
    remap_frame_layout: bool,
}

impl OwnedChannelLayout {
    fn default_for_channels(nb_channels: i32) -> Self {
        let mut raw = MaybeUninit::<ffi::AVChannelLayout>::zeroed();
        // SAFETY: `av_channel_layout_default` initializes a zeroed `AVChannelLayout` in place.
        unsafe {
            ffi::av_channel_layout_default(raw.as_mut_ptr(), nb_channels);
            Self {
                raw: raw.assume_init(),
            }
        }
    }

    fn from_mask(mask: u64) -> Result<Self, EncodeError> {
        let mut raw = MaybeUninit::<ffi::AVChannelLayout>::zeroed();
        // SAFETY: `av_channel_layout_from_mask` initializes `raw` in place.
        let rc = unsafe { ffi::av_channel_layout_from_mask(raw.as_mut_ptr(), mask) };
        if rc < 0 {
            return Err(ffmpeg::Error::from(rc).into());
        }
        // SAFETY: `av_channel_layout_from_mask` succeeded.
        Ok(Self {
            raw: unsafe { raw.assume_init() },
        })
    }

    fn copy_from(src: &ffi::AVChannelLayout) -> Result<Self, EncodeError> {
        let mut raw = MaybeUninit::<ffi::AVChannelLayout>::zeroed();
        // SAFETY: `src` is a valid initialized `AVChannelLayout`; `av_channel_layout_copy`
        // deep-copies custom channel maps into `raw`.
        let rc = unsafe { ffi::av_channel_layout_copy(raw.as_mut_ptr(), src) };
        if rc < 0 {
            return Err(ffmpeg::Error::from(rc).into());
        }
        // SAFETY: `av_channel_layout_copy` succeeded and initialized `raw`.
        Ok(Self {
            raw: unsafe { raw.assume_init() },
        })
    }

    fn equals_raw(&self, other: &ffi::AVChannelLayout) -> bool {
        // SAFETY: both `AVChannelLayout` values are valid and initialized.
        unsafe { ffi::av_channel_layout_compare(&self.raw, other) == 0 }
    }

    /// Translate an `AV_CHANNEL_ORDER_CUSTOM` layout into a native layout + input channel
    /// permutation accepted by `libswresample` across FFmpeg 6–9 (where `swr_init` rejects
    /// `AV_CHANNEL_ORDER_CUSTOM` directly with `EINVAL`).
    fn to_swr_input(&self) -> Result<SwrInputLayout, EncodeError> {
        if self.raw.order != ffi::AVChannelOrder::AV_CHANNEL_ORDER_CUSTOM {
            return Ok(SwrInputLayout {
                layout: Self::copy_from(&self.raw)?,
                channel_map: None,
                remap_frame_layout: false,
            });
        }
        let nb = usize::try_from(self.raw.nb_channels).unwrap_or(0);
        // SAFETY: for `AV_CHANNEL_ORDER_CUSTOM`, `u.map` points to `nb_channels` entries.
        let map_ptr = unsafe { self.raw.u.map };
        if nb > 0 && !map_ptr.is_null() {
            let mut mask = 0u64;
            let mut pairs = Vec::with_capacity(nb);
            let mut all_native_unique = true;
            for src_idx in 0..nb {
                // SAFETY: `src_idx < nb_channels`.
                let id = unsafe { (*map_ptr.add(src_idx)).id as i32 };
                if !(0..64).contains(&id) {
                    all_native_unique = false;
                    break;
                }
                let bit = 1u64 << (id as u32);
                if (mask & bit) != 0 {
                    all_native_unique = false;
                    break;
                }
                mask |= bit;
                pairs.push((id as u32, src_idx as c_int));
            }
            if all_native_unique && mask != 0 {
                // Native FFmpeg channel order is ascending channel-ID bit position.
                pairs.sort_unstable_by_key(|&(id, _)| id);
                let ch_map: Box<[c_int]> = pairs.into_iter().map(|(_, idx)| idx).collect();
                return Ok(SwrInputLayout {
                    layout: Self::from_mask(mask)?,
                    channel_map: Some(ch_map),
                    remap_frame_layout: true,
                });
            }
        }
        Ok(SwrInputLayout {
            layout: Self::default_for_channels(self.raw.nb_channels),
            channel_map: None,
            remap_frame_layout: true,
        })
    }
}

impl Drop for OwnedChannelLayout {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is uniquely owned and initialized; `av_channel_layout_uninit`
        // frees any custom channel map allocation.
        unsafe {
            ffi::av_channel_layout_uninit(&mut self.raw);
        }
    }
}

/// Safe owned wrapper around FFmpeg's `SwrContext` using FFmpeg 5.1+ `AVChannelLayout` APIs.
struct OwnedResampler {
    ptr: *mut ffi::SwrContext,
    in_format: i32,
    in_rate: i32,
    in_layout: OwnedChannelLayout,
    swr_in_layout: OwnedChannelLayout,
    out_layout: OwnedChannelLayout,
    remap_input_layout: bool,
    /// Stable heap allocation borrowed by `swr_set_channel_mapping` until `swr_free` in `Drop`.
    _channel_map: Option<Box<[c_int]>>,
}

// SAFETY: `SwrContext` is uniquely owned and accessed from a single thread at a time.
unsafe impl Send for OwnedResampler {}

impl OwnedResampler {
    fn new(
        in_format: i32,
        in_layout: OwnedChannelLayout,
        in_rate: i32,
        out_layout: OwnedChannelLayout,
    ) -> Result<Self, EncodeError> {
        let SwrInputLayout {
            layout: swr_in_layout,
            channel_map,
            remap_frame_layout: remap_input_layout,
        } = in_layout.to_swr_input()?;
        let mut ptr: *mut ffi::SwrContext = ptr::null_mut();
        // SAFETY: `swr_in_layout.raw` and `out_layout.raw` are valid initialized `AVChannelLayout`s;
        // `swr_alloc_set_opts2` deep-copies both layouts into the allocated `SwrContext`.
        let rc = unsafe {
            ffi::swr_alloc_set_opts2(
                &mut ptr,
                &out_layout.raw,
                ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP,
                OUT_SAMPLE_RATE as c_int,
                &swr_in_layout.raw,
                std::mem::transmute::<i32, ffi::AVSampleFormat>(in_format),
                in_rate as c_int,
                0,
                ptr::null_mut(),
            )
        };
        if rc < 0 || ptr.is_null() {
            return Err(ffmpeg::Error::from(if rc < 0 {
                rc
            } else {
                ffi::AVERROR(ffi::ENOMEM)
            })
            .into());
        }
        if let Some(ref map) = channel_map {
            // SAFETY: `map` is boxed on the heap and owned by `Self` until after `swr_free` in `Drop`.
            let rc = unsafe { ffi::swr_set_channel_mapping(ptr, map.as_ptr()) };
            if rc < 0 {
                // SAFETY: free the partially initialized context on error.
                unsafe { ffi::swr_free(&mut ptr) };
                return Err(ffmpeg::Error::from(rc).into());
            }
        }
        // SAFETY: `ptr` is a freshly allocated `SwrContext`.
        let rc = unsafe { ffi::swr_init(ptr) };
        if rc < 0 {
            // SAFETY: free the partially initialized context on error.
            unsafe { ffi::swr_free(&mut ptr) };
            return Err(ffmpeg::Error::from(rc).into());
        }
        Ok(Self {
            ptr,
            in_format,
            in_rate,
            in_layout,
            swr_in_layout,
            out_layout,
            remap_input_layout,
            _channel_map: channel_map,
        })
    }

    fn matches(&self, format: i32, rate: i32, layout: &ffi::AVChannelLayout) -> bool {
        self.in_format == format && self.in_rate == rate && self.in_layout.equals_raw(layout)
    }

    fn delay_samples_48k(&self) -> i64 {
        // SAFETY: `self.ptr` is an initialized `SwrContext`.
        unsafe { ffi::swr_get_delay(self.ptr, i64::from(OUT_SAMPLE_RATE)) }.max(0)
    }

    fn convert_frame(
        &mut self,
        input: Option<&ffmpeg::frame::Audio>,
    ) -> Result<ffmpeg::frame::Audio, EncodeError> {
        let mut out = ffmpeg::frame::Audio::empty();
        // When `input` carries `AV_CHANNEL_ORDER_CUSTOM`, build a zero-copy `av_frame_ref`
        // view tagged with `swr_in_layout` so `swr_convert_frame` accepts the frame while
        // `swr_set_channel_mapping` performs the exact channel permutation.
        let mut remapped_view = None;
        let in_ptr = match input {
            Some(frame) if self.remap_input_layout => {
                let mut view = ffmpeg::frame::Audio::empty();
                // SAFETY: `view` is freshly allocated and `frame` is live; `av_frame_ref`
                // shares underlying sample buffers without copying.
                unsafe {
                    let rc = ffi::av_frame_ref(view.as_mut_ptr(), frame.as_ptr());
                    if rc < 0 {
                        return Err(ffmpeg::Error::from(rc).into());
                    }
                    ffi::av_channel_layout_uninit(&mut (*view.as_mut_ptr()).ch_layout);
                    let rc = ffi::av_channel_layout_copy(
                        &mut (*view.as_mut_ptr()).ch_layout,
                        &self.swr_in_layout.raw,
                    );
                    if rc < 0 {
                        return Err(ffmpeg::Error::from(rc).into());
                    }
                }
                // SAFETY: `view` stays alive in `remapped_view` until after `swr_convert_frame`.
                let ptr = unsafe { view.as_ptr() };
                remapped_view = Some(view);
                ptr
            }
            // SAFETY: `frame` is borrowed for the duration of `swr_convert_frame`.
            Some(frame) => unsafe { frame.as_ptr() },
            None => ptr::null(),
        };
        // SAFETY: `out` is a freshly allocated empty `AVFrame`; setting format/rate/ch_layout
        // with `nb_samples = 0` lets `swr_convert_frame` allocate the exact output buffer size.
        unsafe {
            let raw = out.as_mut_ptr();
            (*raw).format = ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP as c_int;
            (*raw).sample_rate = OUT_SAMPLE_RATE as c_int;
            let rc = ffi::av_channel_layout_copy(&mut (*raw).ch_layout, &self.out_layout.raw);
            if rc < 0 {
                return Err(ffmpeg::Error::from(rc).into());
            }
            let rc = ffi::swr_convert_frame(self.ptr, raw, in_ptr);
            if rc < 0 {
                return Err(ffmpeg::Error::from(rc).into());
            }
        }
        drop(remapped_view);
        Ok(out)
    }
}

impl Drop for OwnedResampler {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is uniquely owned by `self`.
        unsafe {
            ffi::swr_free(&mut self.ptr);
        }
    }
}

/// Underlying encoded packet source wrapped by [`AudioTranscoder`].
pub(super) enum TranscodeSource {
    File(Box<FileAudio>),
    Live(LiveAudio),
}

impl TranscodeSource {
    fn parameters(&self) -> codec::Parameters {
        match self {
            Self::File(file) => file.parameters(),
            Self::Live(source) => source.parameters.clone(),
        }
    }

    fn time_base(&self) -> Rational {
        match self {
            Self::File(file) => file.time_base(),
            Self::Live(_) => LIVE_AUDIO_TIME_BASE,
        }
    }

    fn leading_silence_limit_us(&self) -> i64 {
        match self {
            Self::File(file) => file.leading_silence_limit_us(),
            Self::Live(source) => source.delay_us().max(0),
        }
    }

    fn window_duration_secs(&self) -> Option<f64> {
        match self {
            Self::File(file) => file.window_duration_secs(),
            Self::Live(_) => None,
        }
    }

    fn chapter_seq(&self) -> u64 {
        match self {
            Self::File(file) => file.chapter_seq(),
            Self::Live(_) => 0,
        }
    }

    fn chapter_end_secs(&self) -> Option<f64> {
        match self {
            Self::File(file) => file.chapter_end_secs(),
            Self::Live(_) => None,
        }
    }

    fn discard(&self) {
        if let Self::Live(source) = self {
            source.discard();
        }
    }

    fn next_until(&mut self, max_pts: i64) -> Result<Option<ffmpeg::Packet>, EncodeError> {
        match self {
            Self::File(file) => file.next_until(max_pts),
            Self::Live(source) => source
                .next_until(max_pts)
                .map_err(EncodeError::InvalidConfig),
        }
    }
}

/// Allocate an `F32` planar `AVFrame` whose `ch_layout` is copied verbatim from `encoder_ctx`
/// so FFmpeg 6–9 agree on channel count and layout without deprecated bitmask helpers.
fn alloc_f32_planar_frame(
    nb_samples: usize,
    encoder_ctx: &ffmpeg::encoder::Audio,
) -> Result<ffmpeg::frame::Audio, EncodeError> {
    let mut frame = ffmpeg::frame::Audio::empty();
    frame.set_format(Sample::F32(SampleType::Planar));
    frame.set_samples(nb_samples.max(1));
    // SAFETY: `frame` and `encoder_ctx` own live FFmpeg structs; copying `ch_layout` before
    // `av_frame_get_buffer` ensures FFmpeg 6–9 allocate the exact number of planar buffers.
    unsafe {
        let rc = ffi::av_channel_layout_copy(
            &mut (*frame.as_mut_ptr()).ch_layout,
            &(*encoder_ctx.as_ptr()).ch_layout,
        );
        if rc < 0 {
            return Err(ffmpeg::Error::from(rc).into());
        }
        let rc = ffi::av_frame_get_buffer(frame.as_mut_ptr(), 0);
        if rc < 0 {
            return Err(ffmpeg::Error::from(rc).into());
        }
    }
    frame.set_rate(OUT_SAMPLE_RATE);
    Ok(frame)
}

/// Real-time audio cleanup transcoder wrapping an existing file or live audio packet source.
///
/// Decodes incoming packets, resamples to 48 kHz `F32` planar, trims exact sample boundaries to
/// the active clip/chapter window, processes in-place with [`AudioCleanupProcessor`], and encodes
/// standard 48 kHz AAC-LC packets with monotonic DTS.
pub(super) struct AudioTranscoder {
    source: TranscodeSource,
    source_time_base: Rational,
    decoder: ffmpeg::decoder::Audio,
    resampler: Option<OwnedResampler>,
    dsp: AudioCleanupProcessor,
    encoder: ffmpeg::encoder::Audio,
    encoder_params: codec::Parameters,
    encoder_initial_padding: i32,
    out_channels: usize,
    out_channels_i32: i32,
    frame_size: usize,
    enc_frame: ffmpeg::frame::Audio,
    pending_samples: Vec<VecDeque<f32>>,
    dsp_scratch: Vec<Vec<f32>>,
    /// Sample-clock PTS (`1/48000`) of the next sample emerging from the resampler.
    resampled_pts_48k: Option<i64>,
    /// Inclusive lower sample-clock bound (`>= 0`, advancing past flushed gaps) for kept samples.
    min_sample_pts: i64,
    /// Exclusive upper sample-clock bound derived from `window.end() - window.start()` and `cap_end_us`.
    window_end_samples: Option<i64>,
    /// Exclusive upper sample-clock bound for the active chapter when followed by a silent chapter.
    active_chapter_end_samples: Option<i64>,
    /// Chapter sequence counter from `source` for flushing decoder state across chapter switches.
    last_chapter_seq: u64,
    /// Sample-clock PTS (`1/48000`) of the oldest sample in `pending_samples` (i.e. next AAC frame).
    next_frame_pts: Option<i64>,
    /// Fallback PTS (`1/48000`) from the most recently submitted source packet.
    last_packet_pts_48k: Option<i64>,
    /// Expected end (`pts + duration` in `1/48000`) of the last submitted source packet.
    last_packet_end_48k: Option<i64>,
    output_time_base: Rational,
    allow_equal_dts: bool,
    last_emitted_dts: Option<i64>,
    ready_packets: VecDeque<ffmpeg::Packet>,
    submitted_any_frame: bool,
    flushed: bool,
}

impl AudioTranscoder {
    pub(super) fn open(
        source: TranscodeSource,
        cleanup: AudioCleanupConfig,
        allow_equal_dts: bool,
    ) -> Result<Self, EncodeError> {
        cleanup.validate().map_err(EncodeError::InvalidConfig)?;

        let src_params = source.parameters();
        let source_time_base = source.time_base();
        if !is_valid_time_base(source_time_base) {
            return Err(EncodeError::InvalidConfig(
                "audio source has invalid time base for cleanup transcode".into(),
            ));
        }

        if codec::decoder::find(src_params.id()).is_none() {
            return Err(EncodeError::InvalidConfig(format!(
                "no audio decoder found for codec {:?}",
                src_params.id()
            )));
        }
        let mut dec_ctx = codec::context::Context::from_parameters(src_params.clone())?;
        // SAFETY: `dec_ctx` owns a live, unopened `AVCodecContext`. Setting `pkt_timebase` lets
        // FFmpeg rescale `skip_samples` side-data and packet timestamps accurately.
        unsafe {
            (*dec_ctx.as_mut_ptr()).pkt_timebase = source_time_base.into();
        }
        let decoder = dec_ctx.decoder().audio()?;

        // SAFETY: `src_params` owns a live `AVCodecParameters`.
        let src_channels = unsafe { (*src_params.as_ptr()).ch_layout.nb_channels };
        let out_channels_i32 = if src_channels == 1 { 1 } else { 2 };
        let out_channels = out_channels_i32 as usize;
        let out_layout = ffmpeg::ChannelLayout::default(out_channels_i32);
        let bitrate = if out_channels == 1 {
            MONO_BITRATE
        } else {
            STEREO_BITRATE
        };

        let aac = ffmpeg::encoder::find(codec::Id::AAC)
            .ok_or_else(|| EncodeError::CodecNotFound("aac".into()))?;
        let mut enc_ctx = codec::context::Context::new_with_codec(aac)
            .encoder()
            .audio()?;
        enc_ctx.set_rate(OUT_SAMPLE_RATE as i32);
        enc_ctx.set_format(Sample::F32(SampleType::Planar));
        enc_ctx.set_channel_layout(out_layout);
        enc_ctx.set_bit_rate(bitrate);
        enc_ctx.set_time_base(ENC_TIME_BASE);
        enc_ctx.set_flags(codec::Flags::GLOBAL_HEADER);
        let encoder = enc_ctx.open()?;

        let encoder_params = codec::Parameters::from(&encoder);
        // SAFETY: `encoder` is a live opened audio codec context.
        let (frame_size, encoder_initial_padding) = unsafe {
            let raw = &*encoder.as_ptr();
            let fs = if raw.frame_size <= 0 {
                1024
            } else {
                raw.frame_size as usize
            };
            (fs, raw.initial_padding.max(0))
        };
        let enc_frame = alloc_f32_planar_frame(frame_size, &encoder)?;
        let dsp = AudioCleanupProcessor::new(cleanup, OUT_SAMPLE_RATE, out_channels)
            .map_err(EncodeError::InvalidConfig)?;
        let min_sample_pts = source
            .leading_silence_limit_us()
            .rescale(Rational(1, 1_000_000), ENC_TIME_BASE)
            .max(0);
        let window_end_samples = source
            .window_duration_secs()
            .map(|d| (d * f64::from(OUT_SAMPLE_RATE)).round() as i64);
        let active_chapter_end_samples = source
            .chapter_end_secs()
            .map(|d| (d * f64::from(OUT_SAMPLE_RATE)).round() as i64);
        let last_chapter_seq = source.chapter_seq();

        log::info!(
            "Audio cleanup active: {:?} -> AAC-LC {} Hz {} ch (highpass={:?} Hz, leveler={})",
            src_params.id(),
            OUT_SAMPLE_RATE,
            out_channels,
            cleanup.highpass_hz,
            cleanup.leveler,
        );

        Ok(Self {
            source,
            source_time_base,
            decoder,
            resampler: None,
            dsp,
            encoder,
            encoder_params,
            encoder_initial_padding,
            out_channels,
            out_channels_i32,
            frame_size,
            enc_frame,
            pending_samples: (0..out_channels)
                .map(|_| VecDeque::with_capacity(frame_size * 4))
                .collect(),
            dsp_scratch: vec![vec![0.0f32; frame_size]; out_channels],
            resampled_pts_48k: None,
            min_sample_pts,
            window_end_samples,
            active_chapter_end_samples,
            last_chapter_seq,
            next_frame_pts: None,
            last_packet_pts_48k: None,
            last_packet_end_48k: None,
            output_time_base: ENC_TIME_BASE,
            allow_equal_dts,
            last_emitted_dts: None,
            ready_packets: VecDeque::new(),
            submitted_any_frame: false,
            flushed: false,
        })
    }

    pub(super) fn parameters(&self) -> codec::Parameters {
        self.encoder_params.clone()
    }

    pub(super) fn set_time_base(&mut self, tb: Rational) {
        if is_valid_time_base(tb) {
            self.output_time_base = tb;
        }
    }

    pub(super) fn time_base(&self) -> Rational {
        self.output_time_base
    }

    pub(super) fn discard(&self) {
        self.source.discard();
    }

    pub(super) fn leading_silence_limit_us(&self) -> i64 {
        let base = self.source.leading_silence_limit_us();
        if base <= 0 {
            return 0;
        }
        // Native AAC emits its priming frame at `first_frame_pts - initial_padding`; reserve
        // that exact window so `LeadingSilence` never overlaps the encoder's priming packet.
        let priming_us = i64::from(self.encoder_initial_padding)
            .rescale(ENC_TIME_BASE, Rational(1, 1_000_000))
            .max(0);
        base.saturating_sub(priming_us).max(0)
    }

    /// Cap transcoded audio to the exact video timeline duration before final EOF drain so
    /// unbounded exports never retain trailing samples beyond the video end.
    pub(super) fn cap_end_us(&mut self, end_us: i64) {
        if end_us < 0 {
            return;
        }
        let end_samples = end_us.rescale(Rational(1, 1_000_000), ENC_TIME_BASE).max(0);
        let effective_end = self
            .window_end_samples
            .map_or(end_samples, |w| w.min(end_samples));
        self.window_end_samples = Some(effective_end);
        if let Some(start) = self.next_frame_pts {
            let keep = effective_end.saturating_sub(start).max(0) as usize;
            for ch in &mut self.pending_samples {
                ch.truncate(keep);
            }
        }
    }

    pub(super) fn next_until(
        &mut self,
        max_pts: i64,
    ) -> Result<Option<ffmpeg::Packet>, EncodeError> {
        let source_max_pts = if self.output_time_base == self.source_time_base {
            max_pts
        } else {
            max_pts.rescale(self.output_time_base, self.source_time_base)
        };
        let encode_limit_48k = max_pts.rescale(self.output_time_base, ENC_TIME_BASE);

        loop {
            self.encode_full_chunks_until(Some(encode_limit_48k))?;
            if let Some(front) = self.ready_packets.front() {
                let dts = front.dts().or_else(|| front.pts()).unwrap_or(0);
                if dts <= max_pts {
                    return Ok(self.ready_packets.pop_front());
                }
                return Ok(None);
            }

            let Some(packet) = self.source.next_until(source_max_pts)? else {
                return Ok(None);
            };
            self.decode_and_process_packet(&packet)?;
        }
    }

    pub(super) fn flush(&mut self) -> Result<Vec<ffmpeg::Packet>, EncodeError> {
        if self.flushed {
            return Ok(Vec::new());
        }
        self.flushed = true;

        if let Err(err) = self.decoder.send_eof()
            && !matches!(err, ffmpeg::Error::Eof)
        {
            return Err(err.into());
        }
        self.drain_decoded_frames()?;

        if self.resampler.is_some() {
            self.flush_resampler()?;
            self.resampler = None;
        }

        self.encode_full_chunks_until(None)?;
        self.flush_partial_chunk()?;

        if self.submitted_any_frame {
            if let Err(err) = self.encoder.send_eof()
                && !matches!(err, ffmpeg::Error::Eof)
            {
                return Err(err.into());
            }
            self.drain_encoder_packets()?;
        }

        Ok(self.ready_packets.drain(..).collect())
    }

    fn pending_len(&self) -> usize {
        self.pending_samples.first().map_or(0, VecDeque::len)
    }

    fn effective_upper_sample_bound(&self) -> Option<i64> {
        match (self.window_end_samples, self.active_chapter_end_samples) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Drain decoder, resampler, and buffered tail, flush codec buffers, and clear the AAC
    /// encoder's MDCT overlap window before a gap or silent-chapter discontinuity so prior
    /// audio never bleeds across the gap.
    fn flush_discontinuity(&mut self, next_pkt_pts_48k: Option<i64>) -> Result<(), EncodeError> {
        if let Err(err) = self.decoder.send_eof()
            && !matches!(err, ffmpeg::Error::Eof)
        {
            return Err(err.into());
        }
        self.drain_decoded_frames()?;
        if self.resampler.is_some() {
            self.flush_resampler()?;
            self.resampler = None;
        }
        self.encode_full_chunks_until(None)?;
        self.flush_partial_chunk()?;
        // Push up to 2 zero frames into the gap (when space allows) to drain the AAC encoder's
        // 1024-sample MDCT lookback buffer so the post-gap chapter starts from exact silence.
        if self.submitted_any_frame
            && let Some(next_pts) = next_pkt_pts_48k
        {
            for _ in 0..2 {
                let frame_pts = self.next_frame_pts.unwrap_or(0);
                if frame_pts.saturating_add(self.frame_size as i64) > next_pts {
                    break;
                }
                self.encode_silent_frame()?;
            }
        }
        self.dsp.reset();
        self.decoder.flush();
        if let Some(after) = self.next_frame_pts {
            self.min_sample_pts = self.min_sample_pts.max(after);
        }
        self.next_frame_pts = None;
        self.resampled_pts_48k = None;
        Ok(())
    }

    fn decode_and_process_packet(&mut self, packet: &ffmpeg::Packet) -> Result<(), EncodeError> {
        let pkt_pts_48k = packet
            .pts()
            .or_else(|| packet.dts())
            .map(|p| p.rescale(self.source_time_base, ENC_TIME_BASE));
        let pkt_dur_48k = if packet.duration() > 0 {
            packet
                .duration()
                .rescale(self.source_time_base, ENC_TIME_BASE)
        } else {
            0
        };

        let cur_chapter_seq = self.source.chapter_seq();
        let chapter_switched = cur_chapter_seq != self.last_chapter_seq;
        let packet_gap = match (self.last_packet_end_48k, pkt_pts_48k) {
            (Some(prev_end), Some(pts)) => pts.saturating_sub(prev_end) > GAP_TOLERANCE_SAMPLES,
            _ => false,
        };
        if packet_gap {
            // Non-contiguous gap (e.g. silent chapter or live stall): flush decoder, resampler,
            // buffered tail, and AAC MDCT lookback window so prior audio never bleeds across.
            self.flush_discontinuity(pkt_pts_48k)?;
            self.last_chapter_seq = cur_chapter_seq;
            self.active_chapter_end_samples = self
                .source
                .chapter_end_secs()
                .map(|d| (d * f64::from(OUT_SAMPLE_RATE)).round() as i64);
        } else if chapter_switched {
            // Contiguous chapter transition: drain and reset the decoder so prior codec state
            // does not bleed, while keeping `pending_samples` and DSP continuous without
            // zero-padding a partial AAC frame over the next chapter's opening samples.
            if let Err(err) = self.decoder.send_eof()
                && !matches!(err, ffmpeg::Error::Eof)
            {
                return Err(err.into());
            }
            self.drain_decoded_frames()?;
            self.decoder.flush();
            self.last_chapter_seq = cur_chapter_seq;
            self.active_chapter_end_samples = self
                .source
                .chapter_end_secs()
                .map(|d| (d * f64::from(OUT_SAMPLE_RATE)).round() as i64);
        }

        if let Some(p) = pkt_pts_48k {
            self.last_packet_pts_48k = Some(p);
            self.last_packet_end_48k = Some(p.saturating_add(pkt_dur_48k.max(0)));
        }
        self.decoder.send_packet(packet)?;
        self.drain_decoded_frames()
    }

    fn drain_decoded_frames(&mut self) -> Result<(), EncodeError> {
        let mut decoded = ffmpeg::frame::Audio::empty();
        loop {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => self.process_decoded_frame(&mut decoded)?,
                Err(ffmpeg::Error::Eof) => break,
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
                Err(err) => return Err(err.into()),
            }
        }
        Ok(())
    }

    fn process_decoded_frame(
        &mut self,
        decoded: &mut ffmpeg::frame::Audio,
    ) -> Result<(), EncodeError> {
        // SAFETY: `decoded` is a valid decoded `AVFrame`. Inspect `ch_layout` directly via raw
        // FFI instead of `ffmpeg_next::frame::Audio::channel_layout()`, which shallow-copies
        // `AVChannelLayout` (and any custom `u.map` pointer).
        let (src_format, src_rate, src_nb_ch, layout_is_unspec) = unsafe {
            let raw = &*decoded.as_ptr();
            (
                raw.format,
                raw.sample_rate,
                raw.ch_layout.nb_channels,
                raw.ch_layout.order == ffi::AVChannelOrder::AV_CHANNEL_ORDER_UNSPEC,
            )
        };
        if src_rate <= 0 || src_nb_ch <= 0 || decoded.samples() == 0 {
            return Ok(());
        }
        if layout_is_unspec {
            // SAFETY: order is `UNSPEC` so `u.map` is unused; assign a default native layout so
            // `swr_convert_frame` sees a matching initialized layout on `decoded`.
            unsafe {
                ffi::av_channel_layout_default(&mut (*decoded.as_mut_ptr()).ch_layout, src_nb_ch);
            }
        }

        let frame_pts_48k = decoded
            .pts()
            .or_else(|| decoded.timestamp())
            .filter(|&p| p != ffi::AV_NOPTS_VALUE)
            .map(|p| p.rescale(self.source_time_base, ENC_TIME_BASE))
            .or(self.last_packet_pts_48k);

        let swr_delay = self
            .resampler
            .as_ref()
            .map_or(0, OwnedResampler::delay_samples_48k);

        match (self.resampled_pts_48k, frame_pts_48k) {
            (None, Some(pts)) => {
                self.resampled_pts_48k = Some(pts);
            }
            (None, None) => {
                self.resampled_pts_48k = Some(0);
            }
            (Some(cur), Some(pts)) => {
                let expected_in = cur.saturating_add(swr_delay);
                let gap = pts.saturating_sub(expected_in);
                if gap > GAP_TOLERANCE_SAMPLES {
                    // Timing gap (e.g. silent chapter or live stall): flush buffered tail,
                    // reset DSP state, and advance timeline monotonically to the new PTS.
                    if self.resampler.is_some() {
                        self.flush_resampler()?;
                        self.resampler = None;
                    }
                    self.encode_full_chunks_until(None)?;
                    self.flush_partial_chunk()?;
                    self.dsp.reset();
                    if let Some(after) = self.next_frame_pts {
                        self.min_sample_pts = self.min_sample_pts.max(after);
                    }
                    self.next_frame_pts = None;
                    self.resampled_pts_48k = Some(pts.max(self.min_sample_pts));
                } else if gap < -GAP_TOLERANCE_SAMPLES {
                    // Overlapping backwards packet: re-anchor resampler timeline; `push_resampled`
                    // clips against the already-committed sample end so nothing duplicates.
                    self.resampled_pts_48k = Some(pts.saturating_sub(swr_delay));
                }
            }
            (Some(_), None) => {}
        }

        // SAFETY: `decoded` is still live and its `ch_layout` is initialized.
        let need_new = self.resampler.as_ref().is_none_or(|swr| {
            let raw_layout = unsafe { &(*decoded.as_ptr()).ch_layout };
            !swr.matches(src_format, src_rate, raw_layout)
        });
        if need_new {
            if self.resampler.is_some() {
                self.flush_resampler()?;
                self.resampler = None;
            }
            // SAFETY: `decoded`'s `ch_layout` is initialized; deep-copy it into an owned struct.
            let in_layout =
                OwnedChannelLayout::copy_from(unsafe { &(*decoded.as_ptr()).ch_layout })?;
            let out_layout = OwnedChannelLayout::default_for_channels(self.out_channels_i32);
            self.resampler = Some(OwnedResampler::new(
                src_format, in_layout, src_rate, out_layout,
            )?);
        }

        // When the upper sample bound is already known (windowed clip or chapter preceding a
        // silent chapter), trim excess input samples before `swr_convert_frame` so sinc
        // resampling pre-ringing cannot pull energy from samples past the boundary.
        if let Some(upper_48k) = self.effective_upper_sample_bound()
            && let Some(in_pts_48k) = frame_pts_48k
        {
            if in_pts_48k >= upper_48k {
                return Ok(());
            }
            let max_in_samples =
                ((upper_48k - in_pts_48k) * i64::from(src_rate)) / i64::from(OUT_SAMPLE_RATE);
            if max_in_samples <= 0 {
                return Ok(());
            }
            let max_in = max_in_samples as usize;
            if max_in < decoded.samples() {
                decoded.set_samples(max_in);
            }
        }

        let out = self
            .resampler
            .as_mut()
            .expect("resampler initialized")
            .convert_frame(Some(decoded))?;
        self.push_resampled_samples(&out);
        Ok(())
    }

    fn flush_resampler(&mut self) -> Result<(), EncodeError> {
        let Some(swr) = self.resampler.as_mut() else {
            return Ok(());
        };
        let tail = swr.convert_frame(None)?;
        self.push_resampled_samples(&tail);
        Ok(())
    }

    fn push_resampled_samples(&mut self, frame: &ffmpeg::frame::Audio) {
        let n = frame.samples();
        if n == 0 {
            return;
        }
        let cur = self.resampled_pts_48k.unwrap_or(0);
        let next_cur = cur.saturating_add(n as i64);
        self.resampled_pts_48k = Some(next_cur);

        // Enforce sample-accurate clip/chapter bounds `[committed_end, upper_bound)` so preroll
        // samples before `t = 0`, trailing samples past `window.end()` / chapter end, and
        // backwards overlaps never leak across boundaries or duplicate audio.
        let committed_end = self.next_frame_pts.map_or(self.min_sample_pts, |p| {
            p.saturating_add(self.pending_len() as i64)
        });
        let keep_start_pts = cur.max(committed_end);
        let keep_end_pts = match self.effective_upper_sample_bound() {
            Some(end) => next_cur.min(end),
            None => next_cur,
        };
        if keep_start_pts >= keep_end_pts {
            return;
        }
        let skip = (keep_start_pts - cur) as usize;
        let end_idx = (keep_end_pts - cur) as usize;
        if self.next_frame_pts.is_none() {
            self.next_frame_pts = Some(keep_start_pts);
        }
        for ch in 0..self.out_channels {
            let plane = &frame.plane::<f32>(ch)[skip..end_idx];
            self.pending_samples[ch].extend(plane.iter().copied());
        }
    }

    fn encode_full_chunks_until(&mut self, max_end_pts: Option<i64>) -> Result<(), EncodeError> {
        while self.pending_len() >= self.frame_size {
            if let (Some(limit), Some(start)) = (max_end_pts, self.next_frame_pts)
                && start.saturating_add(self.frame_size as i64) > limit
            {
                break;
            }
            self.encode_one_chunk(self.frame_size)?;
        }
        Ok(())
    }

    fn flush_partial_chunk(&mut self) -> Result<(), EncodeError> {
        let rem = self.pending_len();
        if rem > 0 {
            self.encode_one_chunk(rem)?;
        }
        Ok(())
    }

    fn encode_silent_frame(&mut self) -> Result<(), EncodeError> {
        let frame_pts = self.next_frame_pts.unwrap_or(0);
        // SAFETY: `self.enc_frame` is uniquely owned; make buffers writable before zeroing.
        let rc = unsafe { ffi::av_frame_make_writable(self.enc_frame.as_mut_ptr()) };
        if rc < 0 {
            return Err(ffmpeg::Error::from(rc).into());
        }
        self.enc_frame.set_samples(self.frame_size);
        self.enc_frame.set_pts(Some(frame_pts));
        for ch in 0..self.out_channels {
            self.enc_frame.plane_mut::<f32>(ch)[..self.frame_size].fill(0.0);
        }
        self.next_frame_pts = Some(frame_pts.saturating_add(self.frame_size as i64));
        self.submitted_any_frame = true;
        self.encoder.send_frame(&self.enc_frame)?;
        self.drain_encoder_packets()
    }

    fn encode_one_chunk(&mut self, valid_samples: usize) -> Result<(), EncodeError> {
        debug_assert!(valid_samples <= self.frame_size);
        let frame_pts = self.next_frame_pts.unwrap_or(0);
        for ch in 0..self.out_channels {
            let scratch = &mut self.dsp_scratch[ch];
            for slot in &mut scratch[..valid_samples] {
                *slot = self.pending_samples[ch].pop_front().unwrap_or(0.0);
            }
            scratch[valid_samples..self.frame_size].fill(0.0);
        }

        match self.dsp_scratch.as_mut_slice() {
            [ch0] => {
                let mut planes = [ch0.as_mut_slice()];
                self.dsp.process_planar(&mut planes);
            }
            [ch0, ch1] => {
                let mut planes = [ch0.as_mut_slice(), ch1.as_mut_slice()];
                self.dsp.process_planar(&mut planes);
            }
            _ => unreachable!("output channel count is always 1 or 2"),
        }

        // SAFETY: `self.enc_frame` is uniquely owned; make buffers writable before overwriting
        // planar sample data in case libavcodec retained a reference from the previous frame.
        let rc = unsafe { ffi::av_frame_make_writable(self.enc_frame.as_mut_ptr()) };
        if rc < 0 {
            return Err(ffmpeg::Error::from(rc).into());
        }
        self.enc_frame.set_samples(self.frame_size);
        self.enc_frame.set_pts(Some(frame_pts));
        for ch in 0..self.out_channels {
            self.enc_frame.plane_mut::<f32>(ch)[..self.frame_size]
                .copy_from_slice(&self.dsp_scratch[ch][..self.frame_size]);
        }

        self.next_frame_pts = Some(frame_pts.saturating_add(self.frame_size as i64));
        self.submitted_any_frame = true;
        self.encoder.send_frame(&self.enc_frame)?;
        self.drain_encoder_packets()
    }

    fn drain_encoder_packets(&mut self) -> Result<(), EncodeError> {
        let mut pkt = ffmpeg::Packet::empty();
        loop {
            match self.encoder.receive_packet(&mut pkt) {
                Ok(()) => {
                    pkt.rescale_ts(ENC_TIME_BASE, self.output_time_base);
                    let mut pts = pkt.pts().or_else(|| pkt.dts()).unwrap_or(0);
                    let mut dts = pkt.dts().or_else(|| pkt.pts()).unwrap_or(pts);
                    dts = dts.min(pts);
                    if let Some(prev) = self.last_emitted_dts
                        && (dts < prev || (dts == prev && !self.allow_equal_dts))
                    {
                        dts = if self.allow_equal_dts {
                            prev
                        } else {
                            prev.checked_add(1).ok_or_else(|| {
                                EncodeError::InvalidConfig("audio packet DTS overflow".into())
                            })?
                        };
                        pts = pts.max(dts);
                    }
                    pkt.set_pts(Some(pts));
                    pkt.set_dts(Some(dts));
                    self.last_emitted_dts = Some(dts);
                    self.ready_packets.push_back(pkt);
                    pkt = ffmpeg::Packet::empty();
                }
                Err(ffmpeg::Error::Eof) => break,
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
                Err(err) => return Err(err.into()),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_resampler_handles_custom_channel_order_across_frame_reuse() {
        let out_layout = OwnedChannelLayout::default_for_channels(2);
        let mut resampler: Option<OwnedResampler> = None;

        // Reuse a single `AVFrame` across 8 iterations, unref'ing each time just like
        // `avcodec_receive_frame`, with `AV_CHANNEL_ORDER_CUSTOM` (`FR@R+FL@L` -> heap `u.map`).
        let mut frame = ffmpeg::frame::Audio::empty();
        for iter in 0..8 {
            // SAFETY: `frame` is uniquely owned; `av_frame_unref` releases prior buffers and `u.map`.
            unsafe {
                ffi::av_frame_unref(frame.as_mut_ptr());
                let raw = frame.as_mut_ptr();
                (*raw).format = ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP as c_int;
                (*raw).sample_rate = OUT_SAMPLE_RATE as c_int;
                (*raw).nb_samples = 128;
                assert_eq!(
                    ffi::av_channel_layout_from_string(
                        &mut (*raw).ch_layout,
                        c"FR@R+FL@L".as_ptr()
                    ),
                    0
                );
                assert_eq!(
                    (*raw).ch_layout.order,
                    ffi::AVChannelOrder::AV_CHANNEL_ORDER_CUSTOM
                );
                assert_eq!(ffi::av_frame_get_buffer(raw, 0), 0);
            }
            // Input ch0 is FR (+0.75), input ch1 is FL (-0.25).
            frame.plane_mut::<f32>(0)[..128].fill(0.75);
            frame.plane_mut::<f32>(1)[..128].fill(-0.25);

            // SAFETY: `frame` has initialized `ch_layout`.
            let need_new = resampler.as_ref().is_none_or(|swr| {
                let raw = unsafe { &*frame.as_ptr() };
                !swr.matches(raw.format, raw.sample_rate, &raw.ch_layout)
            });
            assert_eq!(
                need_new,
                iter == 0,
                "custom channel layout must match cached OwnedResampler on reuse (iter={iter})"
            );
            if need_new {
                // SAFETY: `frame.ch_layout` is initialized.
                let in_layout =
                    OwnedChannelLayout::copy_from(unsafe { &(*frame.as_ptr()).ch_layout }).unwrap();
                let dst_layout = OwnedChannelLayout::copy_from(&out_layout.raw).unwrap();
                resampler = Some(
                    OwnedResampler::new(
                        ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP as i32,
                        in_layout,
                        OUT_SAMPLE_RATE as i32,
                        dst_layout,
                    )
                    .unwrap(),
                );
            }
            let out = resampler
                .as_mut()
                .unwrap()
                .convert_frame(Some(&frame))
                .unwrap();
            assert_eq!(out.samples(), 128);
            // Standard stereo output must map FL (-0.25) -> ch0 and FR (+0.75) -> ch1.
            assert!((out.plane::<f32>(0)[64] - (-0.25)).abs() < 1e-4);
            assert!((out.plane::<f32>(1)[64] - 0.75).abs() < 1e-4);
        }
    }
}
