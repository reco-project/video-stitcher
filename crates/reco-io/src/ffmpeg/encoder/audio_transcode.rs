//! Decode -> resample (48 kHz F32 planar) -> pure-Rust DSP / dual-track commentary mixing
//! -> AAC-LC transcode path for [`super::audio::AudioPassthrough`].

use std::collections::VecDeque;
use std::ffi::c_int;
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ffmpeg_next::format::{Sample, sample::Type as SampleType};
use ffmpeg_next::{self as ffmpeg, Rational, Rescale, codec, ffi};

use crate::audio::{AudioCleanupProcessor, CommentaryMixer};
use crate::output::{AudioCleanupConfig, CommentaryConfig};

use super::super::live_audio::{LiveAudio, TIME_BASE as LIVE_AUDIO_TIME_BASE};
use super::EncodeError;
use super::audio::{FileAudio, is_valid_time_base};

/// Fixed output sample rate for cleaned / mixed AAC-LC audio.
const OUT_SAMPLE_RATE: u32 = 48_000;
/// Minimum accepted input audio sample rate for transcoding (prevents extreme upsampling OOM).
const MIN_INPUT_SAMPLE_RATE: i32 = 8_000;
/// Maximum accepted input audio sample rate for transcoding.
const MAX_INPUT_SAMPLE_RATE: i32 = 384_000;
/// Encoder sample-clock time base (`1 / 48000`).
const ENC_TIME_BASE: Rational = Rational(1, OUT_SAMPLE_RATE as i32);
/// Discontinuity threshold (20 ms at 48 kHz) for gap flushing and DSP state reset.
const GAP_TOLERANCE_SAMPLES: i64 = (OUT_SAMPLE_RATE / 50) as i64;
/// Decoder/resampler latency margin (100 ms at 48 kHz) before dual-track mixing treats a
/// non-EOF lagging track as silent.
const MIX_LATENCY_MARGIN_48K: i64 = (OUT_SAMPLE_RATE / 10) as i64;
/// Target AAC-LC bitrate for stereo output.
const STEREO_BITRATE: usize = 128_000;
/// Target AAC-LC bitrate for mono output.
const MONO_BITRATE: usize = 96_000;

fn validate_input_sample_rate(sample_rate: i32) -> Result<(), EncodeError> {
    if !(MIN_INPUT_SAMPLE_RATE..=MAX_INPUT_SAMPLE_RATE).contains(&sample_rate) {
        return Err(EncodeError::InvalidConfig(format!(
            "unsupported audio sample rate {sample_rate} Hz for transcoding \
             (supported range: {MIN_INPUT_SAMPLE_RATE}..={MAX_INPUT_SAMPLE_RATE} Hz)"
        )));
    }
    Ok(())
}

/// Convert a non-negative duration in seconds to a 48 kHz sample bound, returning `None`
/// when the value is non-finite or exceeds `i64::MAX` samples (effectively unbounded).
fn seconds_to_samples_48k(secs: f64) -> Option<i64> {
    if !secs.is_finite() {
        return None;
    }
    if secs <= 0.0 {
        return Some(0);
    }
    let scaled = (secs * f64::from(OUT_SAMPLE_RATE)).round();
    if !scaled.is_finite() || scaled >= i64::MAX as f64 {
        return None;
    }
    Some(scaled as i64)
}

/// Rescale a timestamp between valid time bases, saturating instead of returning `AV_NOPTS_VALUE`.
fn rescale_clamped(val: i64, from: Rational, to: Rational) -> i64 {
    if from == to {
        return val;
    }
    let res = val.rescale(from, to);
    if res == ffi::AV_NOPTS_VALUE {
        if val >= 0 { i64::MAX } else { i64::MIN + 1 }
    } else {
        res
    }
}

/// Rescale an input timestamp to `ENC_TIME_BASE` (`1/48000`), returning `None` on overflow.
fn pts_to_48k(val: i64, from: Rational) -> Option<i64> {
    if val == ffi::AV_NOPTS_VALUE {
        return None;
    }
    if from == ENC_TIME_BASE {
        return Some(val);
    }
    let res = val.rescale(from, ENC_TIME_BASE);
    (res != ffi::AV_NOPTS_VALUE).then_some(res)
}

/// Compute the maximum decoded input samples to retain before resampling so audio stays
/// strictly below `upper_48k`. Returns `Some(0)` if the entire frame lies at/past the bound,
/// `Some(n)` if the frame should be truncated to `n < decoded_samples`, or `None` if no trim
/// is needed.
fn pre_trim_input_samples(
    in_pts_48k: i64,
    upper_48k: i64,
    src_rate: i32,
    decoded_samples: usize,
) -> Option<usize> {
    if in_pts_48k >= upper_48k || src_rate <= 0 {
        return Some(0);
    }
    let delta_48k = i128::from(upper_48k) - i128::from(in_pts_48k);
    let max_in_samples = (delta_48k * i128::from(src_rate)) / i128::from(OUT_SAMPLE_RATE);
    if max_in_samples <= 0 {
        return Some(0);
    }
    match usize::try_from(max_in_samples) {
        Ok(max_in) if max_in < decoded_samples => Some(max_in),
        _ => None,
    }
}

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
    fn alloc_and_init_swr(
        in_format: i32,
        in_rate: i32,
        swr_in_layout: &OwnedChannelLayout,
        out_layout: &OwnedChannelLayout,
        channel_map: Option<&[c_int]>,
    ) -> Result<*mut ffi::SwrContext, c_int> {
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
            return Err(if rc < 0 {
                rc
            } else {
                ffi::AVERROR(ffi::ENOMEM)
            });
        }
        if let Some(map) = channel_map {
            // SAFETY: `map` is boxed on the heap and owned by `Self` until after `swr_free` in `Drop`.
            let rc = unsafe { ffi::swr_set_channel_mapping(ptr, map.as_ptr()) };
            if rc < 0 {
                // SAFETY: free the partially initialized context on error.
                unsafe { ffi::swr_free(&mut ptr) };
                return Err(rc);
            }
        }
        // SAFETY: `ptr` is a freshly allocated `SwrContext`.
        let rc = unsafe { ffi::swr_init(ptr) };
        if rc < 0 {
            // SAFETY: free the partially initialized context on error.
            unsafe { ffi::swr_free(&mut ptr) };
            return Err(rc);
        }
        Ok(ptr)
    }

    fn new(
        in_format: i32,
        in_layout: OwnedChannelLayout,
        in_rate: i32,
        out_layout: OwnedChannelLayout,
    ) -> Result<Self, EncodeError> {
        validate_input_sample_rate(in_rate)?;
        let SwrInputLayout {
            layout: mut swr_in_layout,
            mut channel_map,
            remap_frame_layout: mut remap_input_layout,
        } = in_layout.to_swr_input()?;
        let ptr = match Self::alloc_and_init_swr(
            in_format,
            in_rate,
            &swr_in_layout,
            &out_layout,
            channel_map.as_deref(),
        ) {
            Ok(ptr) => ptr,
            // Non-front layouts (e.g. `BL+BR`, `SL+SR`, or custom non-front maps) cannot be
            // downmixed directly by `libswresample` (`swr_init` returns `EINVAL`). Fall back to
            // remapping input frames to the default layout for `nb_channels` so audio transcodes
            // without failing.
            Err(rc) if rc == ffi::AVERROR(ffi::EINVAL) && in_layout.raw.nb_channels > 0 => {
                let fallback = OwnedChannelLayout::default_for_channels(in_layout.raw.nb_channels);
                if swr_in_layout.equals_raw(&fallback.raw) && channel_map.is_none() {
                    return Err(ffmpeg::Error::from(rc).into());
                }
                log::warn!(
                    "libswresample rejected input channel layout ({} ch) with EINVAL; \
                     remapping input frames to default {}-channel layout",
                    in_layout.raw.nb_channels,
                    in_layout.raw.nb_channels,
                );
                swr_in_layout = fallback;
                channel_map = None;
                remap_input_layout = true;
                Self::alloc_and_init_swr(in_format, in_rate, &swr_in_layout, &out_layout, None)
                    .map_err(ffmpeg::Error::from)?
            }
            Err(rc) => return Err(ffmpeg::Error::from(rc).into()),
        };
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
                    // On FFmpeg 6, `av_frame_ref` copies the legacy `AVFrame::channel_layout`
                    // bitmask which `swr_convert_frame` prioritizes over `ch_layout`. Clear it
                    // so libswresample uses the remapped `ch_layout`.
                    #[cfg(not(ffmpeg_7_0))]
                    {
                        (*view.as_mut_ptr()).channel_layout = 0;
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

    fn is_exhausted(&self) -> bool {
        match self {
            Self::File(file) => file.is_exhausted(),
            Self::Live(_) => false,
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

/// Contiguous decoded + resampled 48 kHz `F32` planar segment anchored at `start_pts` (`1/48000`).
struct AudioSegment {
    start_pts: i64,
    planes: Vec<VecDeque<f32>>,
}

impl AudioSegment {
    fn len(&self) -> usize {
        self.planes.first().map_or(0, VecDeque::len)
    }

    fn end_pts(&self) -> i64 {
        self.start_pts.saturating_add(self.len() as i64)
    }
}

/// Independent decode + resample (`OwnedResampler` -> 48 kHz `F32` planar) pipeline for one
/// audio track (either primary bed or external commentary).
struct TrackDecoder {
    source: TranscodeSource,
    source_time_base: Rational,
    decoder: ffmpeg::decoder::Audio,
    resampler: Option<OwnedResampler>,
    out_channels: usize,
    out_channels_i32: i32,
    segments: VecDeque<AudioSegment>,
    /// Sample-clock PTS (`1/48000`) of the next sample emerging from the resampler.
    resampled_pts_48k: Option<i64>,
    /// Inclusive lower sample-clock bound (`>= 0`, advancing past consumed/flushed audio).
    min_sample_pts: i64,
    /// Exclusive upper sample-clock bound derived from `window.end() - window.start()` and `cap_end_us`.
    window_end_samples: Option<i64>,
    /// Exclusive upper sample-clock bound for the active chapter when followed by a silent chapter.
    active_chapter_end_samples: Option<i64>,
    /// Chapter sequence counter from `source` for flushing decoder state across chapter switches.
    last_chapter_seq: u64,
    /// Fallback PTS (`1/48000`) from the most recently submitted source packet.
    last_packet_pts_48k: Option<i64>,
    /// Expected end (`pts + duration` in `1/48000`) of the last submitted source packet.
    last_packet_end_48k: Option<i64>,
    /// True once decoder and resampler have both been drained at EOF.
    eof: bool,
}

impl TrackDecoder {
    fn open(source: TranscodeSource, out_channels_i32: i32) -> Result<Self, EncodeError> {
        let src_params = source.parameters();
        let source_time_base = source.time_base();
        if !is_valid_time_base(source_time_base) {
            return Err(EncodeError::InvalidConfig(
                "audio source has invalid time base for transcode".into(),
            ));
        }
        // Reject pathological header sample rates up front (e.g. 1 Hz WAV headers) before
        // opening the decoder or output file so resampling cannot trigger huge PCM allocations.
        // SAFETY: `src_params` owns a live `AVCodecParameters`.
        let declared_rate = unsafe { (*src_params.as_ptr()).sample_rate };
        if declared_rate != 0 {
            validate_input_sample_rate(declared_rate)?;
        }
        if codec::decoder::find(src_params.id()).is_none() {
            return Err(EncodeError::InvalidConfig(format!(
                "no audio decoder found for codec {:?}",
                src_params.id()
            )));
        }
        let mut dec_ctx = codec::context::Context::from_parameters(src_params)?;
        // SAFETY: `dec_ctx` owns a live, unopened `AVCodecContext`. Setting `pkt_timebase` lets
        // FFmpeg rescale `skip_samples` side-data and packet timestamps accurately.
        unsafe {
            (*dec_ctx.as_mut_ptr()).pkt_timebase = source_time_base.into();
        }
        let decoder = dec_ctx.decoder().audio()?;

        let min_sample_pts = rescale_clamped(
            source.leading_silence_limit_us(),
            Rational(1, 1_000_000),
            ENC_TIME_BASE,
        )
        .max(0);
        let window_end_samples = source
            .window_duration_secs()
            .and_then(seconds_to_samples_48k);
        let active_chapter_end_samples = source.chapter_end_secs().and_then(seconds_to_samples_48k);
        let last_chapter_seq = source.chapter_seq();

        Ok(Self {
            source,
            source_time_base,
            decoder,
            resampler: None,
            out_channels: out_channels_i32 as usize,
            out_channels_i32,
            segments: VecDeque::new(),
            resampled_pts_48k: None,
            min_sample_pts,
            window_end_samples,
            active_chapter_end_samples,
            last_chapter_seq,
            last_packet_pts_48k: None,
            last_packet_end_48k: None,
            eof: false,
        })
    }

    fn leading_silence_limit_us(&self) -> i64 {
        self.source.leading_silence_limit_us()
    }

    fn discard(&self) {
        self.source.discard();
    }

    fn earliest_pts(&self) -> Option<i64> {
        self.segments.front().map(|s| s.start_pts)
    }

    fn latest_end_pts(&self) -> Option<i64> {
        self.segments.back().map(AudioSegment::end_pts)
    }

    fn effective_upper_sample_bound(&self) -> Option<i64> {
        match (self.window_end_samples, self.active_chapter_end_samples) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn cap_end_samples(&mut self, end_samples: i64) {
        let effective_end = self
            .window_end_samples
            .map_or(end_samples, |w| w.min(end_samples));
        self.window_end_samples = Some(effective_end);
        while let Some(back) = self.segments.back_mut() {
            if back.start_pts >= effective_end {
                self.segments.pop_back();
            } else if back.end_pts() > effective_end {
                let keep = usize::try_from(i128::from(effective_end) - i128::from(back.start_pts))
                    .unwrap_or(back.len())
                    .min(back.len());
                for ch in &mut back.planes {
                    ch.truncate(keep);
                }
                break;
            } else {
                break;
            }
        }
    }

    fn pull_one(&mut self, max_pts: i64, output_tb: Rational) -> Result<bool, EncodeError> {
        if self.eof {
            return Ok(false);
        }
        let src_max = rescale_clamped(max_pts, output_tb, self.source_time_base);
        let Some(packet) = self.source.next_until(src_max)? else {
            if self.source.is_exhausted() {
                self.finish_eof()?;
            }
            return Ok(false);
        };
        self.decode_and_process_packet(&packet)?;
        if self.source.is_exhausted() {
            self.finish_eof()?;
        }
        Ok(true)
    }

    fn pull_until(&mut self, max_pts: i64, output_tb: Rational) -> Result<(), EncodeError> {
        while self.pull_one(max_pts, output_tb)? {}
        Ok(())
    }

    fn ready_until(&self, pulled_48k: i64) -> i64 {
        if self.eof {
            return i64::MAX;
        }
        let lag_floor = pulled_48k.saturating_sub(MIX_LATENCY_MARGIN_48K);
        if let Some(end) = self.latest_end_pts() {
            end.max(lag_floor)
        } else if let Some(pkt_pts) = self.last_packet_pts_48k {
            pkt_pts.max(0).min(pulled_48k).max(lag_floor)
        } else {
            self.min_sample_pts.max(lag_floor)
        }
    }

    fn finish_eof(&mut self) -> Result<(), EncodeError> {
        if self.eof {
            return Ok(());
        }
        self.eof = true;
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
        Ok(())
    }

    fn decode_and_process_packet(&mut self, packet: &ffmpeg::Packet) -> Result<(), EncodeError> {
        let pkt_pts_48k = packet
            .pts()
            .or_else(|| packet.dts())
            .and_then(|p| pts_to_48k(p, self.source_time_base));
        let pkt_dur_48k = if packet.duration() > 0 {
            pts_to_48k(packet.duration(), self.source_time_base).unwrap_or(0)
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
            // Non-contiguous gap (e.g. silent chapter or live stall): flush decoder and
            // resampler so pre-gap samples stay sealed in their segment before the post-gap PTS.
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
            self.decoder.flush();
            if let Some(end) = self.latest_end_pts() {
                self.min_sample_pts = self.min_sample_pts.max(end);
            }
            self.resampled_pts_48k = None;
            self.last_chapter_seq = cur_chapter_seq;
            self.active_chapter_end_samples = self
                .source
                .chapter_end_secs()
                .and_then(seconds_to_samples_48k);
        } else if chapter_switched {
            // Contiguous chapter transition: drain and reset the decoder while keeping
            // buffered samples continuous across the seam without zero-padding.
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
                .and_then(seconds_to_samples_48k);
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
                #[cfg(not(ffmpeg_7_0))]
                {
                    (*decoded.as_mut_ptr()).channel_layout = 0;
                }
            }
        }

        let frame_pts_48k = decoded
            .pts()
            .or_else(|| decoded.timestamp())
            .and_then(|p| pts_to_48k(p, self.source_time_base))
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
                    // Timing gap: flush resampler tail into the current segment and start a new
                    // segment anchored at the post-gap PTS.
                    if self.resampler.is_some() {
                        self.flush_resampler()?;
                        self.resampler = None;
                    }
                    if let Some(end) = self.latest_end_pts() {
                        self.min_sample_pts = self.min_sample_pts.max(end);
                    }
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
            && let Some(max_in) =
                pre_trim_input_samples(in_pts_48k, upper_48k, src_rate, decoded.samples())
        {
            if max_in == 0 {
                return Ok(());
            }
            decoded.set_samples(max_in);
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
        let committed_end = self
            .latest_end_pts()
            .unwrap_or(self.min_sample_pts)
            .max(self.min_sample_pts);
        let keep_start_pts = cur.max(committed_end);
        let keep_end_pts = match self.effective_upper_sample_bound() {
            Some(end) => next_cur.min(end),
            None => next_cur,
        };
        if keep_start_pts >= keep_end_pts {
            return;
        }
        let skip = usize::try_from(i128::from(keep_start_pts) - i128::from(cur))
            .unwrap_or(n)
            .min(n);
        let end_idx = usize::try_from(i128::from(keep_end_pts) - i128::from(cur))
            .unwrap_or(n)
            .min(n);
        if skip >= end_idx {
            return;
        }

        let append_to_back = self
            .segments
            .back()
            .is_some_and(|seg| seg.end_pts() == keep_start_pts);
        if append_to_back {
            let back = self.segments.back_mut().expect("non-empty segments");
            for ch in 0..self.out_channels {
                let plane = &frame.plane::<f32>(ch)[skip..end_idx];
                back.planes[ch].extend(plane.iter().copied());
            }
        } else {
            let mut planes = Vec::with_capacity(self.out_channels);
            for ch in 0..self.out_channels {
                let plane = &frame.plane::<f32>(ch)[skip..end_idx];
                let mut q = VecDeque::with_capacity(plane.len().max(1024));
                q.extend(plane.iter().copied());
                planes.push(q);
            }
            self.segments.push_back(AudioSegment {
                start_pts: keep_start_pts,
                planes,
            });
        }
    }

    /// Pop samples overlapping `[start_pts, end_pts)` into `dst` (which must already be
    /// zeroed for `0..(end_pts - start_pts)`). Advances `min_sample_pts` monotonically.
    fn pop_range(&mut self, start_pts: i64, end_pts: i64, dst: &mut [Vec<f32>]) {
        if end_pts <= start_pts {
            return;
        }
        while let Some(front) = self.segments.front_mut() {
            if front.start_pts >= end_pts {
                break;
            }
            // Discard any stale samples strictly before `start_pts`.
            if front.start_pts < start_pts {
                let drop_count =
                    usize::try_from(i128::from(start_pts) - i128::from(front.start_pts))
                        .unwrap_or(usize::MAX)
                        .min(front.len());
                for ch in &mut front.planes {
                    ch.drain(..drop_count);
                }
                front.start_pts = front.start_pts.saturating_add(drop_count as i64);
                if front.len() == 0 {
                    self.segments.pop_front();
                    continue;
                }
            }
            if front.start_pts >= end_pts {
                break;
            }
            let dst_offset =
                usize::try_from(i128::from(front.start_pts) - i128::from(start_pts)).unwrap_or(0);
            let take = usize::try_from(i128::from(end_pts) - i128::from(front.start_pts))
                .unwrap_or(front.len())
                .min(front.len());
            for (ch, dst_plane) in dst.iter_mut().enumerate().take(self.out_channels) {
                let q = &mut front.planes[ch];
                for slot in &mut dst_plane[dst_offset..dst_offset + take] {
                    *slot = q.pop_front().unwrap_or(0.0);
                }
            }
            front.start_pts = front.start_pts.saturating_add(take as i64);
            if front.len() == 0 {
                self.segments.pop_front();
            }
        }
        self.min_sample_pts = self.min_sample_pts.max(end_pts);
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

/// Real-time audio cleanup and/or dual-track commentary-mixing transcoder.
///
/// Decodes one or two incoming tracks (primary bed and/or external commentary), resamples each
/// to 48 kHz `F32` planar via [`OwnedResampler`], applies optional [`AudioCleanupProcessor`]
/// and [`CommentaryMixer`] auto-ducking, and encodes 48 kHz AAC-LC packets with monotonic DTS.
pub(super) struct AudioTranscoder {
    primary: Option<TrackDecoder>,
    commentary: Option<TrackDecoder>,
    dsp: Option<AudioCleanupProcessor>,
    mixer: Option<CommentaryMixer>,
    encoder: ffmpeg::encoder::Audio,
    encoder_params: codec::Parameters,
    encoder_initial_padding: i32,
    out_channels: usize,
    frame_size: usize,
    enc_frame: ffmpeg::frame::Audio,
    bed_scratch: Vec<Vec<f32>>,
    comm_scratch: Vec<Vec<f32>>,
    /// Sample-clock PTS (`1/48000`) of the next AAC frame to emit.
    next_frame_pts: Option<i64>,
    output_time_base: Rational,
    allow_equal_dts: bool,
    last_emitted_dts: Option<i64>,
    ready_packets: VecDeque<ffmpeg::Packet>,
    submitted_any_frame: bool,
    flushed: bool,
    interrupted: Option<Arc<AtomicBool>>,
}

impl AudioTranscoder {
    pub(super) fn open(
        primary_source: Option<TranscodeSource>,
        commentary_source: Option<(TranscodeSource, CommentaryConfig)>,
        cleanup: AudioCleanupConfig,
        allow_equal_dts: bool,
        interrupted: Option<Arc<AtomicBool>>,
    ) -> Result<Self, EncodeError> {
        cleanup.validate().map_err(EncodeError::InvalidConfig)?;
        if primary_source.is_none() && commentary_source.is_none() {
            return Err(EncodeError::InvalidConfig(
                "audio transcoder requires at least one audio track".into(),
            ));
        }

        let source_channels = |src: &TranscodeSource| -> i32 {
            let params = src.parameters();
            // SAFETY: `params` owns a live `AVCodecParameters`.
            unsafe { (*params.as_ptr()).ch_layout.nb_channels }
        };
        let primary_ch = primary_source.as_ref().map_or(0, source_channels);
        let comm_ch = commentary_source
            .as_ref()
            .map_or(0, |(src, _)| source_channels(src));
        let out_channels_i32 = if primary_ch >= 2 || comm_ch >= 2 {
            2
        } else {
            1
        };
        let out_channels = out_channels_i32 as usize;

        let primary = match primary_source {
            Some(src) => Some(TrackDecoder::open(src, out_channels_i32)?),
            None => None,
        };
        let (commentary, mixer) = match commentary_source {
            Some((src, comm_cfg)) => {
                comm_cfg.validate().map_err(EncodeError::InvalidConfig)?;
                let track = TrackDecoder::open(src, out_channels_i32)?;
                let mixer =
                    CommentaryMixer::new(comm_cfg.gain_db, comm_cfg.ducking_db, OUT_SAMPLE_RATE)
                        .map_err(EncodeError::InvalidConfig)?;
                (Some(track), Some(mixer))
            }
            None => (None, None),
        };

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
        let dsp = if cleanup.is_enabled() {
            Some(
                AudioCleanupProcessor::new(cleanup, OUT_SAMPLE_RATE, out_channels)
                    .map_err(EncodeError::InvalidConfig)?,
            )
        } else {
            None
        };

        log::info!(
            "Audio transcoder active: primary={}, commentary={} -> AAC-LC {} Hz {} ch (highpass={:?} Hz, leveler={})",
            primary.is_some(),
            commentary.is_some(),
            OUT_SAMPLE_RATE,
            out_channels,
            cleanup.highpass_hz,
            cleanup.leveler,
        );

        Ok(Self {
            primary,
            commentary,
            dsp,
            mixer,
            encoder,
            encoder_params,
            encoder_initial_padding,
            out_channels,
            frame_size,
            enc_frame,
            bed_scratch: vec![vec![0.0f32; frame_size]; out_channels],
            comm_scratch: vec![vec![0.0f32; frame_size]; out_channels],
            next_frame_pts: None,
            output_time_base: ENC_TIME_BASE,
            allow_equal_dts,
            last_emitted_dts: None,
            ready_packets: VecDeque::new(),
            submitted_any_frame: false,
            flushed: false,
            interrupted,
        })
    }

    fn is_interrupted(&self) -> bool {
        self.interrupted
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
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
        if let Some(primary) = &self.primary {
            primary.discard();
        }
        if let Some(commentary) = &self.commentary {
            commentary.discard();
        }
    }

    pub(super) fn leading_silence_limit_us(&self) -> i64 {
        let base = match (&self.primary, &self.commentary) {
            (Some(p), Some(c)) => p
                .leading_silence_limit_us()
                .min(c.leading_silence_limit_us()),
            (Some(p), None) => p.leading_silence_limit_us(),
            (None, Some(c)) => c.leading_silence_limit_us(),
            (None, None) => 0,
        };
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
        let end_samples = rescale_clamped(end_us, Rational(1, 1_000_000), ENC_TIME_BASE).max(0);
        if let Some(primary) = &mut self.primary {
            primary.cap_end_samples(end_samples);
        }
        if let Some(commentary) = &mut self.commentary {
            commentary.cap_end_samples(end_samples);
        }
    }

    pub(super) fn next_until(
        &mut self,
        max_pts: i64,
    ) -> Result<Option<ffmpeg::Packet>, EncodeError> {
        let encode_limit_48k = rescale_clamped(max_pts, self.output_time_base, ENC_TIME_BASE);

        if self.commentary.is_none() {
            // Single-track primary-only cleanup path: pull packet-by-packet so ready packets
            // stream out with minimal buffering latency.
            loop {
                self.encode_single_track_until(Some(encode_limit_48k), false)?;
                if let Some(front) = self.ready_packets.front() {
                    let dts = front.dts().or_else(|| front.pts()).unwrap_or(0);
                    if dts <= max_pts {
                        return Ok(self.ready_packets.pop_front());
                    }
                    return Ok(None);
                }
                let output_tb = self.output_time_base;
                let Some(primary) = self.primary.as_mut() else {
                    return Ok(None);
                };
                if !primary.pull_one(max_pts, output_tb)? {
                    return Ok(None);
                }
            }
        }

        // Commentary-only or dual-track mix path.
        if let Some(front) = self.ready_packets.front() {
            let dts = front.dts().or_else(|| front.pts()).unwrap_or(0);
            if dts <= max_pts {
                return Ok(self.ready_packets.pop_front());
            }
            return Ok(None);
        }

        let output_tb = self.output_time_base;
        if let Some(primary) = &mut self.primary {
            primary.pull_until(max_pts, output_tb)?;
        }
        if let Some(commentary) = &mut self.commentary {
            commentary.pull_until(max_pts, output_tb)?;
        }

        let mut safe_limit = encode_limit_48k;
        if let Some(primary) = &self.primary {
            safe_limit = safe_limit.min(primary.ready_until(encode_limit_48k));
        }
        if let Some(commentary) = &self.commentary {
            safe_limit = safe_limit.min(commentary.ready_until(encode_limit_48k));
        }
        self.encode_mixed_until(Some(safe_limit), false)?;

        if let Some(front) = self.ready_packets.front() {
            let dts = front.dts().or_else(|| front.pts()).unwrap_or(0);
            if dts <= max_pts {
                return Ok(self.ready_packets.pop_front());
            }
        }
        Ok(None)
    }

    pub(super) fn flush(&mut self) -> Result<Vec<ffmpeg::Packet>, EncodeError> {
        if self.flushed {
            return Ok(Vec::new());
        }
        self.flushed = true;
        if self.is_interrupted() {
            return Ok(Vec::new());
        }

        if let Some(primary) = &mut self.primary {
            primary.finish_eof()?;
        }
        if let Some(commentary) = &mut self.commentary {
            commentary.finish_eof()?;
        }

        if self.commentary.is_none() {
            self.encode_single_track_until(None, true)?;
        } else {
            self.encode_mixed_until(None, true)?;
        }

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

    fn encode_single_track_until(
        &mut self,
        max_end_pts: Option<i64>,
        flushing: bool,
    ) -> Result<(), EncodeError> {
        loop {
            let Some(primary) = self.primary.as_ref() else {
                break;
            };
            let Some(front) = primary.segments.front() else {
                break;
            };
            let seg_start = front.start_pts;
            let seg_len = front.len();
            let seg_sealed = primary.segments.len() > 1 || primary.eof || flushing;

            match self.next_frame_pts {
                None => {
                    self.next_frame_pts = Some(seg_start);
                }
                Some(cur_pts) if seg_start > cur_pts => {
                    // Gap between sealed pre-gap audio and `seg_start`: push up to 2 zero frames
                    // to clear the AAC MDCT lookback buffer, reset DSP, and advance monotonically.
                    if self.submitted_any_frame {
                        for _ in 0..2 {
                            let fp = self.next_frame_pts.unwrap_or(0);
                            if fp.saturating_add(self.frame_size as i64) > seg_start {
                                break;
                            }
                            self.encode_silent_frame()?;
                        }
                    }
                    if let Some(dsp) = &mut self.dsp {
                        dsp.reset();
                    }
                    self.next_frame_pts = Some(seg_start);
                }
                Some(_) => {}
            }

            let cur_pts = self.next_frame_pts.unwrap_or(seg_start);
            if seg_len >= self.frame_size {
                if let Some(limit) = max_end_pts
                    && cur_pts.saturating_add(self.frame_size as i64) > limit
                {
                    break;
                }
                self.encode_chunk_at(cur_pts, self.frame_size)?;
            } else if seg_sealed && seg_len > 0 {
                if let Some(limit) = max_end_pts
                    && cur_pts.saturating_add(seg_len as i64) > limit
                {
                    break;
                }
                self.encode_chunk_at(cur_pts, seg_len)?;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn encode_mixed_until(
        &mut self,
        safe_limit_48k: Option<i64>,
        flushing: bool,
    ) -> Result<(), EncodeError> {
        let min_opt = |a: Option<i64>, b: Option<i64>| match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        };
        let max_opt = |a: Option<i64>, b: Option<i64>| match (a, b) {
            (Some(x), Some(y)) => Some(x.max(y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        };

        loop {
            let earliest = min_opt(
                self.primary.as_ref().and_then(TrackDecoder::earliest_pts),
                self.commentary
                    .as_ref()
                    .and_then(TrackDecoder::earliest_pts),
            );
            let latest = max_opt(
                self.primary.as_ref().and_then(TrackDecoder::latest_end_pts),
                self.commentary
                    .as_ref()
                    .and_then(TrackDecoder::latest_end_pts),
            );
            let (Some(earliest_pts), Some(latest_pts)) = (earliest, latest) else {
                break;
            };

            if self.next_frame_pts.is_none() {
                if !flushing
                    && safe_limit_48k.is_some_and(|lim| {
                        earliest_pts.saturating_add(self.frame_size as i64) > lim
                    })
                {
                    break;
                }
                self.next_frame_pts = Some(earliest_pts);
            }

            let cur_pts = self.next_frame_pts.unwrap_or(earliest_pts);
            if earliest_pts >= cur_pts.saturating_add(self.frame_size as i64) {
                let gap_end = if flushing {
                    earliest_pts
                } else {
                    match safe_limit_48k {
                        Some(lim) => earliest_pts.min(lim),
                        None => earliest_pts,
                    }
                };
                if gap_end < cur_pts.saturating_add(self.frame_size as i64) {
                    break;
                }
                if self.submitted_any_frame {
                    for _ in 0..2 {
                        let fp = self.next_frame_pts.unwrap_or(0);
                        if fp.saturating_add(self.frame_size as i64) > gap_end {
                            break;
                        }
                        self.encode_silent_frame()?;
                    }
                }
                if gap_end == earliest_pts {
                    if let Some(dsp) = &mut self.dsp {
                        dsp.reset();
                    }
                    if let Some(mixer) = &mut self.mixer {
                        mixer.reset();
                    }
                    self.next_frame_pts = Some(earliest_pts);
                    continue;
                }
                break;
            }

            let chunk_end = cur_pts.saturating_add(self.frame_size as i64);
            if !flushing {
                if safe_limit_48k.is_some_and(|lim| chunk_end > lim) {
                    break;
                }
                if latest_pts < chunk_end {
                    break;
                }
                self.encode_chunk_at(cur_pts, self.frame_size)?;
            } else {
                if latest_pts <= cur_pts {
                    break;
                }
                let valid = latest_pts
                    .saturating_sub(cur_pts)
                    .min(self.frame_size as i64) as usize;
                self.encode_chunk_at(cur_pts, valid)?;
            }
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

    fn encode_chunk_at(&mut self, frame_pts: i64, valid_samples: usize) -> Result<(), EncodeError> {
        debug_assert!(valid_samples <= self.frame_size);
        for ch in 0..self.out_channels {
            self.bed_scratch[ch][..self.frame_size].fill(0.0);
        }
        let end_pts = frame_pts.saturating_add(valid_samples as i64);
        if let Some(primary) = &mut self.primary {
            primary.pop_range(frame_pts, end_pts, &mut self.bed_scratch);
        }

        if let Some(commentary) = &mut self.commentary {
            for ch in 0..self.out_channels {
                self.comm_scratch[ch][..self.frame_size].fill(0.0);
            }
            commentary.pop_range(frame_pts, end_pts, &mut self.comm_scratch);
        }

        if let Some(dsp) = &mut self.dsp {
            // Apply cleanup to primary bed before mixing; in commentary-only mode, clean commentary.
            let target = if self.primary.is_some() {
                self.bed_scratch.as_mut_slice()
            } else {
                self.comm_scratch.as_mut_slice()
            };
            match target {
                [ch0] => {
                    let mut planes = [ch0.as_mut_slice()];
                    dsp.process_planar(&mut planes);
                }
                [ch0, ch1] => {
                    let mut planes = [ch0.as_mut_slice(), ch1.as_mut_slice()];
                    dsp.process_planar(&mut planes);
                }
                _ => unreachable!("output channel count is always 1 or 2"),
            }
        }

        if let Some(mixer) = &mut self.mixer {
            match (
                self.bed_scratch.as_mut_slice(),
                self.comm_scratch.as_slice(),
            ) {
                ([b0], [c0]) => {
                    let mut bed_planes = [b0.as_mut_slice()];
                    let comm_planes = [c0.as_slice()];
                    mixer.mix_planar(&mut bed_planes, &comm_planes);
                }
                ([b0, b1], [c0, c1]) => {
                    let mut bed_planes = [b0.as_mut_slice(), b1.as_mut_slice()];
                    let comm_planes = [c0.as_slice(), c1.as_slice()];
                    mixer.mix_planar(&mut bed_planes, &comm_planes);
                }
                _ => unreachable!("output channel count is always 1 or 2"),
            }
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
                .copy_from_slice(&self.bed_scratch[ch][..self.frame_size]);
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

    #[test]
    fn pre_trim_input_samples_handles_extreme_i64_bounds_without_overflow() {
        // Huge `--end-time 1e10` (4.8e14 samples at 48 kHz) multiplied by src_rate would overflow i64.
        let end_1e10 = seconds_to_samples_48k(1e10).unwrap();
        assert_eq!(pre_trim_input_samples(0, end_1e10, 48_000, 1024), None);
        assert_eq!(pre_trim_input_samples(-1024, i64::MAX, 384_000, 1024), None);
        assert_eq!(
            pre_trim_input_samples(i64::MIN / 2, i64::MAX / 2, 48_000, 1024),
            None
        );

        // Normal partial trim and past-end drop.
        assert_eq!(
            pre_trim_input_samples(1_000, 1_500, 48_000, 1024),
            Some(500)
        );
        assert_eq!(
            pre_trim_input_samples(1_000, 1_500, 24_000, 1024),
            Some(250)
        );
        assert_eq!(pre_trim_input_samples(1_500, 1_500, 48_000, 1024), Some(0));
        assert_eq!(pre_trim_input_samples(2_000, 1_500, 48_000, 1024), Some(0));

        // Out-of-range durations and rescaling overflows stay safe.
        assert_eq!(seconds_to_samples_48k(f64::NAN), None);
        assert_eq!(seconds_to_samples_48k(f64::INFINITY), None);
        assert_eq!(seconds_to_samples_48k(1e20), None);
        assert_eq!(seconds_to_samples_48k(-5.0), Some(0));
        assert_eq!(pts_to_48k(ffi::AV_NOPTS_VALUE, Rational(1, 1000)), None);
        assert_eq!(pts_to_48k(i64::MAX, Rational(1, 1)), None);
        assert_eq!(
            rescale_clamped(i64::MAX, Rational(1, 1), ENC_TIME_BASE),
            i64::MAX
        );
    }

    #[test]
    fn owned_resampler_rejects_out_of_range_sample_rates() {
        for bad_rate in [
            -48_000,
            0,
            1,
            100,
            MIN_INPUT_SAMPLE_RATE - 1,
            MAX_INPUT_SAMPLE_RATE + 1,
        ] {
            let in_layout = OwnedChannelLayout::default_for_channels(2);
            let out_layout = OwnedChannelLayout::default_for_channels(2);
            let err = OwnedResampler::new(
                ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP as i32,
                in_layout,
                bad_rate,
                out_layout,
            )
            .err()
            .expect("out-of-range sample rate must be rejected");
            assert!(
                matches!(err, EncodeError::InvalidConfig(_)),
                "rate={bad_rate}: expected InvalidConfig, got {err:?}"
            );
        }
        for ok_rate in [MIN_INPUT_SAMPLE_RATE, 44_100, 48_000, MAX_INPUT_SAMPLE_RATE] {
            let in_layout = OwnedChannelLayout::default_for_channels(2);
            let out_layout = OwnedChannelLayout::default_for_channels(2);
            assert!(
                OwnedResampler::new(
                    ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP as i32,
                    in_layout,
                    ok_rate,
                    out_layout,
                )
                .is_ok(),
                "rate={ok_rate} should be accepted"
            );
        }
    }

    #[test]
    fn owned_resampler_falls_back_on_non_front_channel_layouts() {
        for (label, layout_spec) in [
            ("BL+BR", c"BL+BR"),
            ("SL+SR", c"SL+SR"),
            ("USR5+USR9", c"USR5+USR9"),
        ] {
            for out_ch in [1i32, 2i32] {
                let out_layout = OwnedChannelLayout::default_for_channels(out_ch);
                let mut resampler: Option<OwnedResampler> = None;
                let mut frame = ffmpeg::frame::Audio::empty();

                for iter in 0..3 {
                    // SAFETY: `frame` is uniquely owned; `av_frame_unref` resets buffers/layout.
                    unsafe {
                        ffi::av_frame_unref(frame.as_mut_ptr());
                        let raw = frame.as_mut_ptr();
                        (*raw).format = ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP as c_int;
                        (*raw).sample_rate = OUT_SAMPLE_RATE as c_int;
                        (*raw).nb_samples = 128;
                        assert_eq!(
                            ffi::av_channel_layout_from_string(
                                &mut (*raw).ch_layout,
                                layout_spec.as_ptr()
                            ),
                            0,
                            "failed to parse layout {label}"
                        );
                        assert_eq!(ffi::av_frame_get_buffer(raw, 0), 0);
                    }
                    frame.plane_mut::<f32>(0)[..128].fill(0.5);
                    frame.plane_mut::<f32>(1)[..128].fill(-0.25);

                    // SAFETY: `frame` has initialized `ch_layout`.
                    let need_new = resampler.as_ref().is_none_or(|swr| {
                        let raw = unsafe { &*frame.as_ptr() };
                        !swr.matches(raw.format, raw.sample_rate, &raw.ch_layout)
                    });
                    assert_eq!(
                        need_new,
                        iter == 0,
                        "layout={label} out_ch={out_ch}: resampler must match on reuse (iter={iter})"
                    );
                    if need_new {
                        // SAFETY: `frame.ch_layout` is initialized.
                        let in_layout =
                            OwnedChannelLayout::copy_from(unsafe { &(*frame.as_ptr()).ch_layout })
                                .unwrap();
                        let dst_layout = OwnedChannelLayout::copy_from(&out_layout.raw).unwrap();
                        resampler = Some(
                            OwnedResampler::new(
                                ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP as i32,
                                in_layout,
                                OUT_SAMPLE_RATE as i32,
                                dst_layout,
                            )
                            .unwrap_or_else(|e| {
                                panic!("layout={label} out_ch={out_ch} failed: {e}")
                            }),
                        );
                    }
                    let out = resampler
                        .as_mut()
                        .unwrap()
                        .convert_frame(Some(&frame))
                        .unwrap();
                    assert_eq!(out.samples(), 128);
                    for ch in 0..out_ch as usize {
                        assert!(out.plane::<f32>(ch)[..128].iter().all(|s| s.is_finite()));
                    }
                }
            }
        }
    }
}
