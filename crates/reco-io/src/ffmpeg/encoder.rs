//! Encode RGBA, NV12, YUV420P, or packed 10-bit P010LE frames with FFmpeg.
//!
//! Wraps FFmpeg's video encoder, swscale, VAAPI upload, HEVC VUI colour filter,
//! and audio stream copy, handing encoded packets to [`crate::egress`] for local
//! muxing, non-blocking live teeing, or live-only output.

extern crate ffmpeg_next as ffmpeg;

mod audio;
mod audio_transcode;
pub(crate) mod catalog;
pub(crate) mod container;
mod options;
mod p010;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use ffmpeg::format::Pixel;
use ffmpeg::software::scaling::{context::Context as ScalingContext, flag::Flags as ScalingFlags};
use ffmpeg::util::frame::video::Video as VideoFrame;
use ffmpeg::{Rational, Rescale, codec, encoder};
use reco_core::sink::{
    HostOutputBuffer, HostOutputPlanesMut, OutputBufferFrame, OutputBufferPool, OutputFrame,
    OutputSink, PacingTracker, PixelFormat, SinkBuffer, SinkError, SinkInput,
};
use thiserror::Error;

use audio::AudioPassthrough;
use catalog::{
    BFramePolicy, EncoderFamily, EncoderSpec, StagingMode, find_encoder_spec, max_dimensions,
    specs_for_codec, validate_selection,
};
use container::{ContainerPolicy, HevcHeaderCheck, OutputColor};
use options::{EncodeContext, default_gop_size, validate_encoder_options};

use super::encoder_timing::{self, ReorderDts, Timeline};
use super::hevc_color::HevcColor;
use super::hw_upload::HardwareUpload;
use super::live_audio::LiveAudio;
use crate::egress::{
    DEFAULT_NETWORK_TIMEOUT, EgressError, EgressOptions, LiveEgress, LocalMuxer, NetworkSink,
    OwnedParameters, PacketDestination, PacketTee, StreamMonitor, validate_rtmp_tee,
};
use crate::output::{
    AudioCleanupConfig, AudioDelaySync, AudioMuteControl, BitDepth, Codec, CommentaryConfig,
    Container, Quality,
};

/// Errors from the video encoder.
#[derive(Debug, Error)]
pub enum EncodeError {
    /// The caller interrupted network output.
    #[error("output cancelled")]
    Cancelled,
    /// Invalid or unsupported encoder configuration.
    #[error("invalid encoder configuration: {0}")]
    InvalidConfig(String),
    /// FFmpeg error.
    #[error("FFmpeg: {0}")]
    Ffmpeg(#[from] ffmpeg::Error),
    /// Live egress transport failure (live-only mode).
    #[error("egress: {0}")]
    Egress(String),
    /// No encoder available for the requested codec.
    #[error("no encoder found for codec '{0}' — is FFmpeg built with the right encoder?")]
    CodecNotFound(String),
    /// Frame data has wrong size.
    #[error("frame data size mismatch: expected {expected} bytes, got {actual}")]
    FrameSizeMismatch {
        /// Expected byte count.
        expected: usize,
        /// Provided byte count.
        actual: usize,
    },
    /// The encoded picture does not match the requested output dimensions.
    #[error(
        "encoded picture is {actual:?}, expected {expected:?}; the encoder or driver produced incompatible dimensions"
    )]
    EncodedDimensions {
        /// Requested visible width and height.
        expected: (u32, u32),
        /// Visible width and height advertised in the bitstream.
        actual: (i32, i32),
    },
    /// Requested output dimensions exceed the selected encoder's maximum supported size.
    #[error(
        "output dimensions {width}x{height} exceed the maximum {max_width}x{max_height} supported by {codec} encoder '{encoder}'; {hint}"
    )]
    UnsupportedDimensions {
        /// Requested output width in pixels.
        width: u32,
        /// Requested output height in pixels.
        height: u32,
        /// Maximum width supported by the encoder.
        max_width: u32,
        /// Maximum height supported by the encoder.
        max_height: u32,
        /// Selected encoder name.
        encoder: String,
        /// Codec label (e.g. `"H.264"`, `"HEVC"`, `"AV1"`).
        codec: &'static str,
        /// Actionable suggestion for the caller.
        hint: String,
    },
}

fn format_hw_fallback_summary(failed_attempts: &[(&str, String)]) -> String {
    failed_attempts
        .iter()
        .map(|(name, err)| format!("{name}: {err}"))
        .collect::<Vec<_>>()
        .join("; ")
}

fn hevc_fits(width: u32, height: u32) -> bool {
    specs_for_codec(Codec::HEVC).any(|spec| width <= spec.max_width && height <= spec.max_height)
}

impl EncodeError {
    pub(crate) fn into_sink_init_error(self) -> SinkError {
        match self {
            Self::Cancelled => SinkError::Cancelled,
            other => SinkError::Init {
                reason: other.to_string(),
            },
        }
    }

    pub(crate) fn with_replay_hint(self, is_gpu_pack: bool, scale_requested: bool) -> Self {
        match self {
            Self::UnsupportedDimensions {
                width,
                height,
                max_width,
                max_height,
                encoder,
                codec,
                ..
            } => {
                let hint = if is_gpu_pack {
                    format!(
                        "use --replay-scale WxH so stacked replay fits within {max_width}x{max_height}"
                    )
                } else if scale_requested {
                    format!(
                        "--replay-scale is ignored on CPU-resident sources (full stacked size {width}x{height} exceeds {max_width}x{max_height}); enable GPU zero-copy decode to scale replay"
                    )
                } else {
                    format!(
                        "CPU-resident replay encodes full-size stacked tiles ({width}x{height} exceeds {max_width}x{max_height}); enable GPU zero-copy decode with --replay-scale WxH"
                    )
                };
                Self::UnsupportedDimensions {
                    width,
                    height,
                    max_width,
                    max_height,
                    encoder,
                    codec,
                    hint,
                }
            }
            other => other,
        }
    }
}

/// Configuration for [`VideoEncoder`].
#[derive(Debug, Clone)]
pub struct EncoderConfig {
    /// Force a specific encoder by name, or `None` for auto-detection.
    pub encoder_name: Option<String>,
    /// Output codec. When absent, inferred from `encoder_name`, or H.264 (8-bit) / HEVC (10-bit).
    pub codec: Option<Codec>,
    /// Output sample precision. 10-bit requires P010LE input and HEVC Main 10 (incompatible with FLV/RTMP).
    pub bit_depth: BitDepth,
    /// Restrict automatic selection to software encoders.
    pub software_only: bool,
    /// Explicit VAAPI render device or NVENC GPU index. Requires a named encoder.
    pub device: Option<String>,
    /// Normalized quality value (`0..=100`) or preset tier.
    pub quality: Quality,
    /// Override the encoder preset string.
    pub preset: Option<String>,
    /// Source files to copy audio from, in segment order (stream copy, no re-encoding).
    pub audio_source: Option<Vec<PathBuf>>,
    /// Source time window `[start, end)` for copied file audio.
    pub audio_window: crate::ProcessingWindow,
    /// Output time window `[start, end)` for external commentary audio (excludes camera sync offset).
    pub commentary_window: crate::ProcessingWindow,
    /// Lock-free independent mute controls for local recording and live egress audio.
    pub audio_mute: AudioMuteControl,
    /// Audio timestamp synchronization policy (`Auto` or explicit `ManualMs`).
    pub audio_delay: AudioDelaySync,
    /// Optional real-time audio cleanup DSP (high-pass wind filter and/or loudness leveler).
    pub audio_cleanup: AudioCleanupConfig,
    /// Optional external commentary track mixed over primary audio with auto-ducking.
    pub commentary: Option<CommentaryConfig>,
    /// Fixed session pipeline latency in milliseconds (from `Session::pipeline_delay_ms`).
    pub pipeline_delay_ms: f64,
    /// Whether primary audio shares a capture clock with video (`false` for live video + external audio).
    pub audio_is_co_clocked: bool,
    /// Whether commentary audio shares a capture clock with video (`false` for live video + commentary).
    pub commentary_is_co_clocked: bool,
    /// Output container format (default: plain MP4).
    pub container: Container,
    /// Override GOP length in frames (`None` = `round(2 * fps)`).
    pub gop_size: Option<u32>,
    /// Enforce zero B-frames (`bf=0`) and `bufsize = maxrate`. Auto-enabled for network/FLV/fMP4/stream_url.
    pub low_latency: bool,
    /// Optional RTMP/RTMPS URL for simultaneous local recording + non-blocking live tee.
    pub stream_url: Option<String>,
    /// Cancellation flag for live egress I/O (does not interrupt local file finalization).
    pub interrupted: Option<Arc<AtomicBool>>,
    /// Network open, write, and drain timeout (`None` = 10 seconds).
    pub network_timeout: Option<Duration>,
    /// Source colourimetry metadata to propagate to container and bitstream headers.
    pub color_metadata: super::ColorMetadata,
    /// Free-form text embedded in the container's `comment` metadata tag (skipped for network/FLV).
    pub metadata_comment: Option<String>,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            encoder_name: None,
            codec: None,
            bit_depth: BitDepth::default(),
            software_only: false,
            device: None,
            quality: Quality::default(),
            preset: None,
            audio_source: None,
            audio_window: crate::ProcessingWindow::default(),
            commentary_window: crate::ProcessingWindow::default(),
            audio_mute: AudioMuteControl::default(),
            audio_delay: AudioDelaySync::default(),
            audio_cleanup: AudioCleanupConfig::default(),
            commentary: None,
            pipeline_delay_ms: 0.0,
            audio_is_co_clocked: true,
            commentary_is_co_clocked: true,
            container: Container::default(),
            gop_size: None,
            low_latency: false,
            stream_url: None,
            interrupted: None,
            network_timeout: None,
            color_metadata: super::ColorMetadata::default(),
            metadata_comment: None,
        }
    }
}

impl EncoderConfig {
    fn auto_codec(&self) -> Codec {
        self.codec.unwrap_or(match self.bit_depth {
            BitDepth::Eight => Codec::H264,
            BitDepth::Ten => Codec::HEVC,
        })
    }

    fn is_live_or_low_latency(&self, path: &Path) -> bool {
        self.low_latency
            || crate::output::is_network_destination(path)
            || self.container.is_streaming()
            || self.container.is_fragmented()
            || self.stream_url.is_some()
    }
}

#[derive(Debug, Clone, Copy)]
struct ResolvedCandidate<'a> {
    name: &'a str,
    family: EncoderFamily,
    is_hardware: bool,
    staging: StagingMode,
    b_frames: BFramePolicy,
}

struct OpenedVideoEncoder {
    encoder: ffmpeg::encoder::video::Encoder,
    scaler: Option<ScalingContext>,
    hardware_upload: Option<HardwareUpload>,
    resolved_preset: Option<String>,
}

enum OpenAttemptError {
    /// `avcodec_open2` failed (eligible for a hardware `bf=0` retry).
    CodecOpen(ffmpeg::Error),
    /// Pre-open configuration, hardware upload init, or scaler setup failure.
    Other(EncodeError),
}

impl OpenAttemptError {
    fn is_codec_open(&self) -> bool {
        matches!(self, Self::CodecOpen(_))
    }

    fn into_encode_error(self) -> EncodeError {
        match self {
            Self::CodecOpen(err) => err.into(),
            Self::Other(err) => err,
        }
    }
}

/// Validated FFmpeg codec and audio-passthrough state opened without touching the output path.
pub struct PreparedVideoEncoder {
    opened: OpenedVideoEncoder,
    hevc_color: Option<HevcColor>,
    header_check: Option<HevcHeaderCheck>,
    candidate_name: String,
    candidate_codec_label: String,
    candidate_family: EncoderFamily,
    candidate_is_hardware: bool,
    candidate_staging: StagingMode,
    width: u32,
    height: u32,
    fps: Rational,
    color: OutputColor,
    video_params: codec::Parameters,
    audio: Option<AudioPassthrough>,
    live_audio: Option<LiveAudio>,
    audio_prepared: bool,
}

impl PreparedVideoEncoder {
    /// Name of the selected FFmpeg encoder (e.g. `"h264_nvenc"`, `"libx264"`).
    pub fn encoder_name(&self) -> &str {
        &self.candidate_name
    }

    /// Resolved output video codec label (e.g. `"H.264"`, `"HEVC"`, `"AV1"`, or FFmpeg codec name).
    pub fn codec_label(&self) -> &str {
        &self.candidate_codec_label
    }

    /// Resolved FFmpeg encoder preset or speed tier, if configured for this encoder.
    pub fn resolved_preset(&self) -> Option<&str> {
        self.opened.resolved_preset.as_deref()
    }

    /// Open and validate audio routing, cleanup, commentary mixing, and container/RTMP
    /// compatibility using the finalized [`EncoderConfig`] (including `pipeline_delay_ms`)
    /// without touching the output path.
    pub fn prepare_audio(
        &mut self,
        path: &Path,
        config: &EncoderConfig,
    ) -> Result<(), EncodeError> {
        if self.audio_prepared {
            return Ok(());
        }
        let path_str = path
            .to_str()
            .ok_or_else(|| EncodeError::InvalidConfig("output path is not UTF-8".into()))?;
        let path_is_network = crate::output::is_network_destination(path);
        let audio = AudioPassthrough::open(config, self.live_audio.take())?;
        let target_muted = if path_is_network {
            config.audio_mute.is_live_muted()
        } else {
            config.audio_mute.is_local_muted()
        };
        if config.container.is_fragmented()
            && !target_muted
            && let Some(ref a) = audio
            && a.leading_silence_limit_us() > 0
            && !crate::egress::can_substitute_silence(&a.parameters())
        {
            return Err(EncodeError::InvalidConfig(
                "positive audio delay on fragmented MP4 requires AAC or PCM audio".into(),
            ));
        }
        if path_is_network && (path_str.starts_with("rtmp://") || path_str.starts_with("rtmps://"))
        {
            let live_muted = config.audio_mute.is_live_muted();
            let audio_params = audio
                .as_ref()
                .map(|a| a.parameters())
                .filter(|p| !live_muted || crate::egress::can_substitute_silence(p));
            validate_rtmp_tee(path_str, &self.video_params, audio_params.as_ref())
                .map_err(EncodeError::InvalidConfig)?;
        }
        self.audio = audio;
        self.audio_prepared = true;
        Ok(())
    }

    /// Open the muxer or live egress destination for this prepared encoder.
    pub fn open(
        mut self,
        path: &Path,
        config: &EncoderConfig,
    ) -> Result<VideoEncoder, EncodeError> {
        self.prepare_audio(path, config)?;
        VideoEncoder::finish_setup(self, path, config)
    }
}

enum FrameInput<'a> {
    Rgba(&'a [u8]),
    Nv12(&'a [u8]),
    P010(&'a [u8]),
    Yuv420p {
        y: &'a [u8],
        u: &'a [u8],
        v: &'a [u8],
    },
}

/// Copy tightly packed rows into a potentially padded destination plane.
pub(super) fn copy_plane_strided(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    row_bytes: usize,
    rows: usize,
) {
    if dst_stride == row_bytes {
        dst[..row_bytes * rows].copy_from_slice(&src[..row_bytes * rows]);
    } else {
        for (s, d) in src
            .chunks_exact(row_bytes)
            .take(rows)
            .zip(dst.chunks_exact_mut(dst_stride))
        {
            d[..row_bytes].copy_from_slice(s);
        }
    }
}

const MAX_POOLED_AVFRAMES: usize = 6;

struct SendVideoFrame(VideoFrame);

// SAFETY: `SendVideoFrame` uniquely owns its `AVFrame` wrapper; FFmpeg's underlying
// `AVBufferRef`s use atomic refcounting so transferring ownership across threads is safe.
unsafe impl Send for SendVideoFrame {}

fn zero_avframe_buffers(frame: &mut VideoFrame) {
    // SAFETY: `frame` is newly allocated and uniquely owned. Zero-initialize every
    // backing `AVBufferRef` (including inter-row padding) before any Rust slice borrows
    // the planes, since `av_frame_get_buffer` allocates uninitialized memory.
    unsafe {
        let raw = frame.as_mut_ptr();
        for buf in (*raw).buf {
            if !buf.is_null() && !(*buf).data.is_null() && (*buf).size > 0 {
                std::ptr::write_bytes((*buf).data, 0, (*buf).size);
            }
        }
    }
}

fn alloc_avframe(pixel: Pixel, width: u32, height: u32) -> Result<VideoFrame, EncodeError> {
    let mut frame = VideoFrame::empty();
    // `VideoFrame::empty()` wraps `av_frame_alloc()` without checking for NULL on OOM.
    if unsafe { frame.as_ptr() }.is_null() {
        return Err(ffmpeg::Error::from(ffmpeg::sys::AVERROR(ffmpeg::sys::ENOMEM)).into());
    }
    frame.set_format(pixel);
    frame.set_width(width);
    frame.set_height(height);
    // SAFETY: `frame` is a non-null empty `AVFrame` with format and dimensions set.
    let status = unsafe { ffmpeg::sys::av_frame_get_buffer(frame.as_mut_ptr(), 32) };
    if status < 0 {
        return Err(ffmpeg::Error::from(status).into());
    }
    zero_avframe_buffers(&mut frame);
    Ok(frame)
}

fn alloc_staging_yuv_frame(
    pixel: Pixel,
    width: u32,
    height: u32,
    hdr_static: &super::color::HdrStaticMetadata,
) -> Result<VideoFrame, EncodeError> {
    let mut frame = alloc_avframe(pixel, width, height)?;
    // SAFETY: `frame` is newly allocated and uniquely owned.
    unsafe {
        (*frame.as_mut_ptr()).chroma_location = ffmpeg::sys::AVChromaLocation::AVCHROMA_LOC_LEFT;
    }
    hdr_static.apply_to_frame(&mut frame);
    Ok(frame)
}

#[derive(Clone, Copy)]
struct VerifiedPlane {
    stride: usize,
    len: usize,
}

fn spans_disjoint(a: (usize, usize), b: (usize, usize)) -> bool {
    let a_end = a.0.saturating_add(a.1);
    let b_end = b.0.saturating_add(b.1);
    a_end <= b.0 || b_end <= a.0
}

fn verify_avframe_planes(
    frame: &mut VideoFrame,
    width: u32,
    height: u32,
    format: PixelFormat,
) -> Option<[VerifiedPlane; 3]> {
    let (w, h) = (width as usize, height as usize);
    let specs: [(usize, usize, usize); 3] = match format {
        PixelFormat::Nv12 => [(0, w, h), (1, w, h / 2), (usize::MAX, 0, 0)],
        PixelFormat::P010 => [
            (0, w.checked_mul(2)?, h),
            (1, w.checked_mul(2)?, h / 2),
            (usize::MAX, 0, 0),
        ],
        PixelFormat::Yuv420p => [(0, w, h), (1, w / 2, h / 2), (2, w / 2, h / 2)],
        PixelFormat::Rgba8 => return None,
    };
    let mut verified = [VerifiedPlane { stride: 0, len: 0 }; 3];
    let mut ranges = [(0usize, 0usize); 3];
    let mut count = 0usize;

    // SAFETY: `frame` is a live allocated `AVFrame`. Use `as_mut_ptr()` because FFmpeg 5.1/6.0
    // declare `av_frame_get_plane_buffer(*mut AVFrame, c_int)` while newer FFmpeg accepts `*const`.
    // Validate plane spans strictly against raw `AVBufferRef` bounds without constructing slices.
    let raw_ptr = unsafe { frame.as_mut_ptr() };
    for (slot, (plane_idx, row_bytes, rows)) in specs.into_iter().enumerate() {
        if plane_idx == usize::MAX {
            continue;
        }
        if rows == 0 || row_bytes == 0 {
            return None;
        }
        let (ptr, linesize) =
            unsafe { ((*raw_ptr).data[plane_idx], (*raw_ptr).linesize[plane_idx]) };
        if ptr.is_null() || linesize <= 0 {
            return None;
        }
        let stride = usize::try_from(linesize).ok()?;
        if stride < row_bytes {
            return None;
        }
        let min_len = (rows - 1).checked_mul(stride)?.checked_add(row_bytes)?;
        let buf_ref = unsafe {
            ffmpeg::sys::av_frame_get_plane_buffer(raw_ptr, plane_idx as std::ffi::c_int)
        };
        let in_frame_bufs = unsafe { (*raw_ptr).buf.contains(&buf_ref) };
        if buf_ref.is_null() || !in_frame_bufs {
            return None;
        }
        let (buf_start, buf_size) = unsafe { ((*buf_ref).data as usize, (*buf_ref).size) };
        let ptr_addr = ptr as usize;
        if buf_start == 0 || ptr_addr < buf_start {
            return None;
        }
        if (ptr_addr - buf_start).checked_add(min_len)? > buf_size {
            return None;
        }
        verified[slot] = VerifiedPlane {
            stride,
            len: min_len,
        };
        ranges[count] = (ptr_addr, min_len);
        count += 1;
    }
    for i in 0..count {
        for j in (i + 1)..count {
            if !spans_disjoint(ranges[i], ranges[j]) {
                return None;
            }
        }
    }
    Some(verified)
}

struct AvFramePool {
    pixel: Pixel,
    format: PixelFormat,
    width: u32,
    height: u32,
    hdr_static: super::color::HdrStaticMetadata,
    free: Arc<Mutex<VecDeque<SendVideoFrame>>>,
}

impl AvFramePool {
    fn new(
        pixel: Pixel,
        width: u32,
        height: u32,
        hdr_static: super::color::HdrStaticMetadata,
    ) -> Option<Arc<Self>> {
        if width < 2 || height < 2 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return None;
        }
        let format = match pixel {
            Pixel::NV12 => PixelFormat::Nv12,
            Pixel::YUV420P => PixelFormat::Yuv420p,
            Pixel::P010LE => PixelFormat::P010,
            _ => return None,
        };
        Some(Arc::new(Self {
            pixel,
            format,
            width,
            height,
            hdr_static,
            free: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_POOLED_AVFRAMES))),
        }))
    }
}

struct PooledAvFrame {
    frame: Option<SendVideoFrame>,
    free: Weak<Mutex<VecDeque<SendVideoFrame>>>,
    dims: (u32, u32),
    format: PixelFormat,
    planes: [VerifiedPlane; 3],
}

impl Drop for PooledAvFrame {
    fn drop(&mut self) {
        if let Some(frame) = self.frame.take()
            && let Some(free) = self.free.upgrade()
        {
            let mut g = free.lock().unwrap_or_else(|e| e.into_inner());
            if g.len() < MAX_POOLED_AVFRAMES {
                g.push_back(frame);
            }
        }
    }
}

impl HostOutputBuffer for PooledAvFrame {
    fn dims(&self) -> (u32, u32) {
        self.dims
    }

    fn format(&self) -> PixelFormat {
        self.format
    }

    fn planes_mut(&mut self) -> HostOutputPlanesMut<'_> {
        let frame = &mut self
            .frame
            .as_mut()
            .expect("PooledAvFrame live until Drop")
            .0;
        // SAFETY: `frame` is uniquely owned and writable (`av_frame_is_writable != 0` or freshly
        // allocated), and `verify_avframe_planes` verified non-null pointers, minimum byte lengths
        // within FFmpeg's backing allocations, and strict pairwise disjointness across planes.
        let raw = unsafe { &mut *frame.as_mut_ptr() };
        let p = &self.planes;
        unsafe {
            let y = std::slice::from_raw_parts_mut(raw.data[0], p[0].len);
            let p1 = std::slice::from_raw_parts_mut(raw.data[1], p[1].len);
            match self.format {
                PixelFormat::Nv12 => HostOutputPlanesMut::Nv12 {
                    y,
                    y_stride: p[0].stride,
                    uv: p1,
                    uv_stride: p[1].stride,
                },
                PixelFormat::Yuv420p => HostOutputPlanesMut::Yuv420p {
                    y,
                    y_stride: p[0].stride,
                    u: p1,
                    u_stride: p[1].stride,
                    v: std::slice::from_raw_parts_mut(raw.data[2], p[2].len),
                    v_stride: p[2].stride,
                },
                PixelFormat::P010 => HostOutputPlanesMut::P010 {
                    y,
                    y_stride: p[0].stride,
                    uv: p1,
                    uv_stride: p[1].stride,
                },
                PixelFormat::Rgba8 => unreachable!("AvFramePool never serves RGBA8"),
            }
        }
    }
}

impl OutputBufferPool for AvFramePool {
    fn acquire(
        &self,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<Option<SinkBuffer>, SinkError> {
        if (width, height) != (self.width, self.height) || format != self.format {
            return Ok(None);
        }
        let popped = self
            .free
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front();
        // Reuse the oldest recycled AVFrame when the encoder has already released its ref
        // (zero alloc, zero copy); otherwise allocate fresh to avoid av_frame_make_writable's
        // full-frame copy of stale pixels.
        let mut frame = if let Some(mut f) = popped
            // SAFETY: `f.0` is a live `AVFrame` owned exclusively by this wrapper.
            && unsafe { ffmpeg::sys::av_frame_is_writable(f.0.as_mut_ptr()) } != 0
        {
            f
        } else {
            SendVideoFrame(
                alloc_staging_yuv_frame(self.pixel, self.width, self.height, &self.hdr_static)
                    .map_err(|e| SinkError::Consume {
                        frame_index: None,
                        reason: format!("failed to allocate staging AVFrame: {e}"),
                    })?,
            )
        };
        let Some(planes) =
            verify_avframe_planes(&mut frame.0, self.width, self.height, self.format)
        else {
            return Ok(None);
        };
        Ok(Some(SinkBuffer::Host(Box::new(PooledAvFrame {
            frame: Some(frame),
            free: Arc::downgrade(&self.free),
            dims: (self.width, self.height),
            format: self.format,
            planes,
        }))))
    }
}

/// FFmpeg video encoder implementing [`OutputSink`] directly for 8-bit or 10-bit P010LE frames.
///
/// # Example
///
/// ```rust,no_run
/// use reco_io::ffmpeg::encoder::{VideoEncoder, EncoderConfig};
/// use std::path::Path;
/// use ffmpeg_next::Rational;
///
/// let config = EncoderConfig::default();
/// let mut enc = VideoEncoder::new(Path::new("out.mp4"), 1920, 1080, Rational(30, 1), &config).unwrap();
/// enc.finish().unwrap();
/// ```
pub struct VideoEncoder {
    destination: PacketDestination,
    encoder: ffmpeg::encoder::video::Encoder,
    rgba_input: Option<(ScalingContext, VideoFrame)>,
    encoder_time_base: Rational,
    timeline: Timeline,
    width: u32,
    height: u32,
    finished: bool,
    encoder_name: String,
    header_check: Option<HevcHeaderCheck>,
    hevc_color: Option<HevcColor>,
    yuv_frame: VideoFrame,
    hdr_static: super::color::HdrStaticMetadata,
    frame_pool: Option<Arc<AvFramePool>>,
    hardware_upload: Option<HardwareUpload>,
    audio: Option<AudioPassthrough>,
    reorder_dts: Option<ReorderDts>,
    interrupted: Option<Arc<AtomicBool>>,
}

// SAFETY: `VideoEncoder` is driven from a single thread at a time; FFmpeg pointers are never aliased.
unsafe impl Send for VideoEncoder {}

impl Drop for VideoEncoder {
    fn drop(&mut self) {
        if !self.finished {
            if std::thread::panicking() {
                log::warn!(
                    "VideoEncoder dropped during panic unwind without finish() — skipping finalization"
                );
                return;
            }
            log::warn!(
                "VideoEncoder dropped without calling finish() — output file may be corrupt"
            );
            let _ = self.flush_and_finalize();
        }
    }
}

impl VideoEncoder {
    /// Create a generic video encoder without forcing rendered-output colour tags.
    pub fn new(
        path: &Path,
        width: u32,
        height: u32,
        fps: Rational,
        config: &EncoderConfig,
    ) -> Result<Self, EncodeError> {
        Self::open_inner(
            path,
            width,
            height,
            fps,
            config,
            OutputColor {
                metadata: config.color_metadata.normalized(),
                full_range: None,
                rgba_matrix: None,
            },
            None,
        )
    }

    /// Prepare a rendered-output encoder (codec, colour filter, and metadata validation)
    /// without opening or truncating `path`.
    pub fn prepare_rendered(
        path: &Path,
        width: u32,
        height: u32,
        fps: (i32, i32),
        config: &EncoderConfig,
    ) -> Result<PreparedVideoEncoder, EncodeError> {
        let matrix = config
            .color_metadata
            .matrix()
            .map_err(EncodeError::InvalidConfig)?;
        Self::prepare_rendered_with_audio(
            path,
            width,
            height,
            fps,
            config,
            None,
            reco_core::render::color::YuvColor::delivery(matrix),
        )
    }

    /// Create a rendered-output encoder (limited range + delivery colour matrix) ready for [`OutputSink`].
    pub fn open_rendered(
        path: &Path,
        width: u32,
        height: u32,
        fps: (i32, i32),
        config: &EncoderConfig,
    ) -> Result<Self, EncodeError> {
        Self::prepare_rendered(path, width, height, fps, config)?.open(path, config)
    }

    #[cfg(test)]
    pub(crate) fn open_rendered_with_audio(
        path: &Path,
        width: u32,
        height: u32,
        fps: (i32, i32),
        config: &EncoderConfig,
        live_audio: Option<LiveAudio>,
        output_color: reco_core::render::color::YuvColor,
    ) -> Result<Self, EncodeError> {
        Self::prepare_rendered_with_audio(
            path,
            width,
            height,
            fps,
            config,
            live_audio,
            output_color,
        )?
        .open(path, config)
    }

    pub(crate) fn prepare_rendered_with_audio(
        path: &Path,
        width: u32,
        height: u32,
        fps: (i32, i32),
        config: &EncoderConfig,
        live_audio: Option<LiveAudio>,
        output_color: reco_core::render::color::YuvColor,
    ) -> Result<PreparedVideoEncoder, EncodeError> {
        Self::prepare_inner(
            path,
            width,
            height,
            Rational(fps.0, fps.1),
            config,
            OutputColor {
                metadata: config.color_metadata.with_matrix(output_color.matrix),
                full_range: Some(output_color.full_range),
                rgba_matrix: Some(output_color.matrix),
            },
            live_audio,
        )
    }

    pub(crate) fn prepare_source(
        path: &Path,
        width: u32,
        height: u32,
        fps: Rational,
        config: &EncoderConfig,
        full_range: bool,
    ) -> Result<PreparedVideoEncoder, EncodeError> {
        Self::prepare_inner(
            path,
            width,
            height,
            fps,
            config,
            OutputColor {
                metadata: config.color_metadata.normalized(),
                full_range: Some(full_range),
                rgba_matrix: None,
            },
            None,
        )
    }

    fn open_inner(
        path: &Path,
        width: u32,
        height: u32,
        fps: Rational,
        config: &EncoderConfig,
        color: OutputColor,
        live_audio: Option<LiveAudio>,
    ) -> Result<Self, EncodeError> {
        Self::prepare_inner(path, width, height, fps, config, color, live_audio)?.open(path, config)
    }

    fn prepare_inner(
        path: &Path,
        width: u32,
        height: u32,
        fps: Rational,
        config: &EncoderConfig,
        color: OutputColor,
        live_audio: Option<LiveAudio>,
    ) -> Result<PreparedVideoEncoder, EncodeError> {
        Self::validate_layout_and_config(width, height, fps, config)?;
        let path_str = path
            .to_str()
            .ok_or_else(|| EncodeError::InvalidConfig("output path is not UTF-8".into()))?;
        if std::ffi::CString::new(path_str).is_err() {
            return Err(EncodeError::InvalidConfig(
                "output path contains NUL".into(),
            ));
        }
        let path_is_network = crate::output::is_network_destination(path);
        if !path_is_network {
            crate::output::validate_local_ffmpeg_destination(path)
                .map_err(EncodeError::InvalidConfig)?;
        }
        if path_is_network && config.stream_url.is_some() {
            return Err(EncodeError::InvalidConfig(
                "cannot combine a network primary destination with secondary stream_url".into(),
            ));
        }
        if config.bit_depth == BitDepth::Ten
            && (config.container == Container::Flv
                || config.stream_url.is_some()
                || path_str.starts_with("rtmp://")
                || path_str.starts_with("rtmps://"))
        {
            return Err(EncodeError::InvalidConfig(
                "10-bit HEVC output is incompatible with FLV or RTMP".into(),
            ));
        }
        crate::init();

        let forced_encoder = config.encoder_name.is_some();
        let candidates = Self::filter_candidates_by_dimensions(
            Self::resolve_candidates(config)?,
            width,
            height,
            config,
        )?;
        let policy = ContainerPolicy::for_container(config.container);
        let needs_global_header = policy.requires_global_header() || config.stream_url.is_some();
        let is_live = config.is_live_or_low_latency(path);
        let mut last_err = None;
        let mut failed_hw_attempts: Vec<(&str, String)> = Vec::new();

        for candidate in candidates {
            let Some(codec) = encoder::find_by_name(candidate.name) else {
                continue;
            };
            if color.has_tags() && codec.id() == codec::Id::HEVC && !HevcColor::available() {
                let err: EncodeError = ffmpeg::Error::BsfNotFound.into();
                if !forced_encoder && candidate.is_hardware {
                    failed_hw_attempts.push((candidate.name, err.to_string()));
                }
                last_err = Some(err);
                continue;
            }

            let initial_bf = !is_live;
            let mut attempts = Vec::with_capacity(2);
            attempts.push(initial_bf);
            if candidate.is_hardware && candidate.b_frames.can_retry_without_bf(initial_bf) {
                attempts.push(false);
            }

            let attempt_count = attempts.len();
            let mut offline_bf_err: Option<String> = None;
            for (idx, allow_b_frames) in attempts.into_iter().enumerate() {
                match Self::try_open_codec(
                    codec,
                    candidate,
                    width,
                    height,
                    fps,
                    config,
                    color,
                    needs_global_header,
                    is_live,
                    allow_b_frames,
                ) {
                    Ok(opened) => {
                        if !forced_encoder && let Some(ref bf_err) = offline_bf_err {
                            log::warn!(
                                "Hardware encoder {} failed with offline B-frames ({bf_err}); using bf=0",
                                candidate.name
                            );
                        }
                        let hevc_color = if color.has_tags() && codec.id() == codec::Id::HEVC {
                            match HevcColor::new(&opened.encoder, color.metadata, color.full_range)
                            {
                                Ok(filter) => Some(filter),
                                Err(err) => {
                                    let err: EncodeError = err.into();
                                    if !forced_encoder && candidate.is_hardware {
                                        failed_hw_attempts.push((candidate.name, err.to_string()));
                                    }
                                    last_err = Some(err);
                                    break;
                                }
                            }
                        } else {
                            None
                        };
                        let mut video_params = match &hevc_color {
                            Some(filter) => filter.parameters()?,
                            None => codec::Parameters::from(&opened.encoder),
                        };
                        color
                            .metadata
                            .hdr_static
                            .apply_to_codec_parameters(&mut video_params);
                        let header_check = (codec.id() == codec::Id::HEVC)
                            .then(|| HevcHeaderCheck::new(&opened.encoder))
                            .transpose()?;
                        let candidate_codec_label = match codec.id() {
                            codec::Id::H264 => Codec::H264.label().to_string(),
                            codec::Id::HEVC => Codec::HEVC.label().to_string(),
                            codec::Id::AV1 => Codec::AV1.label().to_string(),
                            _ => {
                                let name = codec.name();
                                if name.is_empty() {
                                    "unknown".to_string()
                                } else {
                                    name.to_string()
                                }
                            }
                        };
                        if !forced_encoder
                            && !candidate.is_hardware
                            && !failed_hw_attempts.is_empty()
                        {
                            let summary = format_hw_fallback_summary(&failed_hw_attempts);
                            log::warn!(
                                "Hardware encoders unavailable ({summary}); falling back to software encoder {}",
                                candidate.name
                            );
                        }
                        return Ok(PreparedVideoEncoder {
                            opened,
                            hevc_color,
                            header_check,
                            candidate_name: candidate.name.to_string(),
                            candidate_codec_label,
                            candidate_family: candidate.family,
                            candidate_is_hardware: candidate.is_hardware,
                            candidate_staging: candidate.staging,
                            width,
                            height,
                            fps,
                            color,
                            video_params,
                            audio: None,
                            live_audio,
                            audio_prepared: false,
                        });
                    }
                    Err(attempt_err) => {
                        let retry_without_bf = idx + 1 < attempt_count
                            && allow_b_frames
                            && candidate.is_hardware
                            && attempt_err.is_codec_open();
                        let e = attempt_err.into_encode_error();
                        if retry_without_bf {
                            if forced_encoder {
                                log::warn!(
                                    "Hardware encoder {} failed with offline B-frames ({e}); retrying with bf=0",
                                    candidate.name
                                );
                            } else {
                                log::debug!(
                                    "Hardware encoder {} failed with offline B-frames ({e}); retrying with bf=0",
                                    candidate.name
                                );
                                offline_bf_err = Some(e.to_string());
                            }
                            last_err = Some(e);
                        } else {
                            if forced_encoder {
                                log::warn!("Encoder {} failed to open: {e}", candidate.name);
                            } else {
                                log::debug!(
                                    "Encoder {} failed to open: {e}, trying next...",
                                    candidate.name
                                );
                                if candidate.is_hardware {
                                    failed_hw_attempts.push((candidate.name, e.to_string()));
                                }
                            }
                            last_err = Some(e);
                            break;
                        }
                    }
                }
            }
        }

        Err(last_err
            .unwrap_or_else(|| EncodeError::CodecNotFound(config.auto_codec().label().to_string())))
    }

    /// Check output dimensions against the selected encoder's maximum supported dimensions
    /// before opening inputs or creating output files.
    pub fn preflight_dimensions(
        width: u32,
        height: u32,
        config: &EncoderConfig,
    ) -> Result<(), EncodeError> {
        Self::validate_dimensions(width, height)?;
        if matches!(config.quality, Quality::Value(101..)) {
            return Err(EncodeError::InvalidConfig(
                "quality must be between 0 and 100".into(),
            ));
        }
        if config.device.is_some() && config.encoder_name.is_none() {
            return Err(EncodeError::InvalidConfig(
                "device selection requires a named encoder".into(),
            ));
        }
        crate::init();
        let candidates = Self::resolve_candidates(config)?;
        Self::filter_candidates_by_dimensions(candidates, width, height, config)?;
        Ok(())
    }

    fn validate_dimensions(width: u32, height: u32) -> Result<(), EncodeError> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
            || width > i32::MAX as u32
            || height > i32::MAX as u32
        {
            return Err(EncodeError::InvalidConfig(
                "4:2:0 dimensions must be positive even values representable as signed 32-bit integers".into(),
            ));
        }
        Ok(())
    }

    fn validate_layout_and_config(
        width: u32,
        height: u32,
        fps: Rational,
        config: &EncoderConfig,
    ) -> Result<(), EncodeError> {
        Self::validate_dimensions(width, height)?;
        if fps.0 <= 0 || fps.1 <= 0 {
            return Err(EncodeError::InvalidConfig(
                "frame-rate numerator and denominator must be positive".into(),
            ));
        }
        if matches!(config.quality, Quality::Value(101..)) {
            return Err(EncodeError::InvalidConfig(
                "quality must be between 0 and 100".into(),
            ));
        }
        if config.device.is_some() && config.encoder_name.is_none() {
            return Err(EncodeError::InvalidConfig(
                "device selection requires a named encoder".into(),
            ));
        }
        config
            .audio_delay
            .validate()
            .map_err(EncodeError::InvalidConfig)?;
        config
            .audio_cleanup
            .validate()
            .map_err(EncodeError::InvalidConfig)?;
        if let Some(ref comm) = config.commentary {
            comm.validate().map_err(EncodeError::InvalidConfig)?;
        }
        crate::egress::validate_metadata_comment(config.metadata_comment.as_deref())?;
        Ok(())
    }

    fn filter_candidates_by_dimensions<'a>(
        candidates: Vec<ResolvedCandidate<'a>>,
        width: u32,
        height: u32,
        config: &EncoderConfig,
    ) -> Result<Vec<ResolvedCandidate<'a>>, EncodeError> {
        let mut rejected: Option<(&str, Codec, (u32, u32))> = None;
        let mut supported = Vec::with_capacity(candidates.len());

        for candidate in candidates {
            let codec = find_encoder_spec(candidate.name)
                .map(|s| s.codec)
                .or_else(|| {
                    encoder::find_by_name(candidate.name).and_then(|f| match f.id() {
                        codec::Id::H264 => Some(Codec::H264),
                        codec::Id::HEVC => Some(Codec::HEVC),
                        codec::Id::AV1 => Some(Codec::AV1),
                        _ => None,
                    })
                })
                .unwrap_or_else(|| config.auto_codec());
            let limit = max_dimensions(candidate.name, codec);
            if width <= limit.0 && height <= limit.1 {
                supported.push(candidate);
            } else {
                match &mut rejected {
                    None => rejected = Some((candidate.name, codec, limit)),
                    Some((_, _, max_limit)) => {
                        max_limit.0 = max_limit.0.max(limit.0);
                        max_limit.1 = max_limit.1.max(limit.1);
                    }
                }
            }
        }

        if !supported.is_empty() {
            return Ok(supported);
        }
        let Some((encoder_name, codec, (max_width, max_height))) = rejected else {
            return Err(EncodeError::CodecNotFound(
                config.auto_codec().label().to_string(),
            ));
        };
        let encoder = if config.encoder_name.is_some() {
            encoder_name.to_string()
        } else {
            "auto".to_string()
        };
        let hint = if codec == Codec::H264 && hevc_fits(width, height) {
            if width > max_width {
                format!("use --codec hevc or --max-width {max_width}")
            } else {
                format!(
                    "use --codec hevc or reduce output dimensions to at most {max_width}x{max_height}"
                )
            }
        } else if width > max_width {
            format!("use --max-width {max_width}")
        } else {
            format!("reduce output dimensions to at most {max_width}x{max_height}")
        };
        Err(EncodeError::UnsupportedDimensions {
            width,
            height,
            max_width,
            max_height,
            encoder,
            codec: codec.label(),
            hint,
        })
    }

    /// Whether the named encoder supports 10-bit HEVC Main 10 staging in the encoder catalog.
    pub(crate) fn supports_10bit_encoder(name: &str) -> bool {
        find_encoder_spec(name)
            .and_then(|spec| spec.staging_for(BitDepth::Ten))
            .is_some()
    }

    fn resolve_candidates(
        config: &EncoderConfig,
    ) -> Result<Vec<ResolvedCandidate<'_>>, EncodeError> {
        let bit_depth = config.bit_depth;
        if bit_depth == BitDepth::Ten && config.auto_codec() != Codec::HEVC {
            return Err(EncodeError::InvalidConfig(
                "10-bit output requires HEVC Main 10".into(),
            ));
        }

        let candidates: Vec<ResolvedCandidate<'_>> = if let Some(ref name) = config.encoder_name {
            let spec = find_encoder_spec(name);
            let staging = match (bit_depth, spec.and_then(|s| s.staging_for(bit_depth))) {
                (_, Some(staging)) => staging,
                (BitDepth::Eight, None) => StagingMode::Yuv420p,
                (BitDepth::Ten, None) => {
                    return Err(EncodeError::InvalidConfig(format!(
                        "encoder {name} is unsupported for 10-bit HEVC Main 10 output"
                    )));
                }
            };
            let selected = encoder::find_by_name(name)
                .ok_or_else(|| EncodeError::CodecNotFound(name.clone()))?;
            if config.codec.is_some_and(|c| selected.id() != c.id()) {
                return Err(EncodeError::InvalidConfig(format!(
                    "encoder {name} does not encode the requested codec"
                )));
            }
            validate_selection(name, config)?;
            let family = spec
                .map(|s| s.family)
                .or_else(|| EncoderFamily::from_suffix(name))
                .unwrap_or(EncoderFamily::Software);
            vec![ResolvedCandidate {
                name: name.as_str(),
                family,
                is_hardware: spec.is_some_and(EncoderSpec::is_hardware),
                staging,
                b_frames: spec.map_or(BFramePolicy::Disabled, |s| s.b_frames),
            }]
        } else {
            specs_for_codec(config.auto_codec())
                .filter(|s| encoder::find_by_name(s.name).is_some())
                .filter(|s| !config.software_only || !s.is_hardware())
                .filter(|s| s.auto_candidate_allowed(bit_depth))
                .filter(|s| validate_selection(s.name, config).is_ok())
                .filter_map(|s| {
                    Some(ResolvedCandidate {
                        name: s.name,
                        family: s.family,
                        is_hardware: s.is_hardware(),
                        staging: s.staging_for(bit_depth)?,
                        b_frames: s.b_frames,
                    })
                })
                .collect()
        };

        if candidates.is_empty() {
            return Err(EncodeError::CodecNotFound(
                config.auto_codec().label().to_string(),
            ));
        }
        Ok(candidates)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_open_codec(
        codec: ffmpeg::Codec,
        candidate: ResolvedCandidate<'_>,
        width: u32,
        height: u32,
        fps: Rational,
        config: &EncoderConfig,
        color: OutputColor,
        needs_global_header: bool,
        is_live: bool,
        allow_b_frames: bool,
    ) -> Result<OpenedVideoEncoder, OpenAttemptError> {
        let mut enc = codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()
            .map_err(|e| OpenAttemptError::Other(e.into()))?;
        enc.set_width(width);
        enc.set_height(height);
        enc.set_format(candidate.staging.encoder_pixel_format());
        // Signal cosited-left 4:2:0 chroma matching swscale and reco-core's NV12/P010 shaders.
        // SAFETY: `enc` is a live, unopened encoder context.
        unsafe {
            (*enc.as_mut_ptr()).chroma_sample_location =
                ffmpeg::sys::AVChromaLocation::AVCHROMA_LOC_LEFT;
        }
        if let Some(primaries) = color.metadata.primaries {
            enc.set_color_primaries(primaries);
        }
        if let Some(transfer) = color.metadata.transfer {
            enc.set_color_transfer_characteristic(transfer);
        }
        if let Some(space) = color.metadata.space {
            enc.set_colorspace(space);
        }
        if let Some(full_range) = color.full_range {
            enc.set_color_range(if full_range {
                ffmpeg::color::Range::JPEG
            } else {
                ffmpeg::color::Range::MPEG
            });
        }
        color.metadata.hdr_static.apply_to_encoder_context(&mut enc);
        enc.set_frame_rate(Some(fps));
        enc.set_time_base(encoder_timing::TIME_BASE);
        let fps_f64 = f64::from(fps.0) / f64::from(fps.1);
        enc.set_gop(config.gop_size.unwrap_or_else(|| default_gop_size(fps_f64)));
        if needs_global_header {
            enc.set_flags(codec::Flags::GLOBAL_HEADER);
        }
        if !candidate.is_hardware {
            enc.set_threading(ffmpeg::threading::Config::count(0));
        }

        let hardware_upload = if candidate.staging.uses_vaapi_upload() {
            let upload = HardwareUpload::new_vaapi(
                width,
                height,
                config.device.as_deref(),
                candidate.staging.staging_pixel_format(),
            )
            .map_err(OpenAttemptError::Other)?;
            // SAFETY: `enc` is a live, unopened encoder context.
            upload
                .attach_to_encoder(unsafe { enc.as_mut_ptr() })
                .map_err(OpenAttemptError::Other)?;
            Some(upload)
        } else {
            None
        };

        let mut opts = options::build_encoder_opts(
            candidate.name,
            config.quality,
            config.preset.as_deref(),
            EncodeContext {
                width,
                height,
                fps: fps_f64,
                bit_depth: config.bit_depth,
                is_live,
                allow_b_frames,
            },
        );
        if candidate.family == EncoderFamily::Nvenc
            && let Some(device) = &config.device
        {
            opts.set("gpu", device);
        }
        validate_encoder_options(&enc, &opts).map_err(OpenAttemptError::Other)?;
        let resolved_preset = opts
            .get("preset")
            .map(str::to_string)
            .or_else(|| opts.get("cpu-used").map(|v| format!("cpu-used={v}")))
            .or_else(|| {
                (candidate.family == EncoderFamily::Amf)
                    .then(|| opts.get("quality").map(str::to_string))
                    .flatten()
            });
        let encoder = enc.open_with(opts).map_err(OpenAttemptError::CodecOpen)?;

        let scaler = (config.bit_depth == BitDepth::Eight)
            .then(|| Self::build_rgba_scaler(width, height, candidate.staging, color))
            .transpose()
            .map_err(OpenAttemptError::Other)?;

        Ok(OpenedVideoEncoder {
            encoder,
            scaler,
            hardware_upload,
            resolved_preset,
        })
    }

    fn build_rgba_scaler(
        width: u32,
        height: u32,
        staging: StagingMode,
        color: OutputColor,
    ) -> Result<ScalingContext, EncodeError> {
        let mut scaler = ScalingContext::get(
            Pixel::RGBA,
            width,
            height,
            staging.staging_pixel_format(),
            width,
            height,
            ScalingFlags::BILINEAR,
        )?;
        if let Some(matrix) = color.rgba_matrix {
            let colorspace = super::color::swscale_matrix(matrix);
            // SAFETY: scaler is uniquely borrowed; FFmpeg owns the static coefficient table.
            let result = unsafe {
                let coefficients = ffmpeg::sys::sws_getCoefficients(colorspace);
                ffmpeg::sys::sws_setColorspaceDetails(
                    scaler.as_mut_ptr(),
                    coefficients,
                    1,
                    coefficients,
                    i32::from(color.full_range.unwrap_or_default()),
                    0,
                    1 << 16,
                    1 << 16,
                )
            };
            if result < 0 {
                return Err(ffmpeg::Error::from(result).into());
            }
        }
        Ok(scaler)
    }

    fn finish_setup(
        prepared: PreparedVideoEncoder,
        path: &Path,
        config: &EncoderConfig,
    ) -> Result<Self, EncodeError> {
        let PreparedVideoEncoder {
            opened,
            hevc_color,
            header_check,
            candidate_name,
            candidate_codec_label: _,
            candidate_family,
            candidate_is_hardware,
            candidate_staging,
            width,
            height,
            fps,
            color,
            video_params,
            mut audio,
            live_audio: _,
            audio_prepared: _,
        } = prepared;
        let audio_info = audio.as_ref().map(|a| (a.parameters(), a.time_base()));
        let local_muted_at_open = config.audio_mute.is_local_muted();
        let live_muted_at_open = config.audio_mute.is_live_muted();
        let can_substitute_silence = (local_muted_at_open || live_muted_at_open)
            && audio_info
                .as_ref()
                .is_some_and(|(p, _)| crate::egress::can_substitute_silence(p));
        let local_audio_info = audio_info
            .as_ref()
            .filter(|_| !local_muted_at_open || can_substitute_silence);
        let live_audio_info = audio_info
            .as_ref()
            .filter(|_| !live_muted_at_open || can_substitute_silence);
        let leading_silence_limit_us = audio
            .as_ref()
            .map_or(0, AudioPassthrough::leading_silence_limit_us);
        let target_audio_info = if crate::output::is_network_destination(path) {
            live_audio_info
        } else {
            local_audio_info
        };
        if config.container.is_fragmented()
            && leading_silence_limit_us > 0
            && let Some((params, _)) = target_audio_info
            && !crate::egress::can_substitute_silence(params)
        {
            return Err(EncodeError::InvalidConfig(
                "positive audio delay on fragmented MP4 requires AAC or PCM audio".into(),
            ));
        }

        let timeout = config.network_timeout.unwrap_or(DEFAULT_NETWORK_TIMEOUT);
        // VAAPI Main 10 parameter sets can differ from FFmpeg's extradata; keep in-band `hev1`.
        let apply_hvc1_tag = !matches!(candidate_staging, StagingMode::VaapiSurface(BitDepth::Ten));
        let destination = if crate::output::is_network_destination(path) {
            let url = path
                .to_str()
                .ok_or_else(|| EncodeError::InvalidConfig("output URL is not UTF-8".into()))?
                .to_string();
            if url.starts_with("rtmp://") || url.starts_with("rtmps://") {
                validate_rtmp_tee(&url, &video_params, live_audio_info.map(|(p, _)| p))
                    .map_err(EncodeError::InvalidConfig)?;
            }
            let policy = ContainerPolicy::for_container(config.container);
            let sink = NetworkSink::new(
                url,
                policy,
                color,
                fps,
                apply_hvc1_tag,
                OwnedParameters::copy_from(&video_params),
                live_audio_info.map(|(p, tb)| (OwnedParameters::copy_from(p), *tb)),
                config.container == Container::Flv,
                config.audio_mute.clone(),
            )
            .with_leading_silence_limit_us(leading_silence_limit_us);
            let live = LiveEgress::connect_and_spawn(
                sink,
                EgressOptions {
                    require_initial_keyframe: false,
                    network_timeout: timeout,
                    finish_timeout: timeout,
                    interrupted: config.interrupted.clone(),
                    ..Default::default()
                },
            )
            .map_err(|err| match err {
                EgressError::Cancelled => EncodeError::Cancelled,
                EgressError::InvalidConfig(msg) => EncodeError::InvalidConfig(msg),
                EgressError::Fatal(msg) | EgressError::Transport(msg) | EgressError::Spawn(msg) => {
                    EncodeError::Egress(msg)
                }
            })?;
            if live_audio_info.is_none()
                && let Some(a) = audio.take()
            {
                a.discard();
            }
            PacketDestination::live_only(live, true, config.audio_mute.clone())
        } else {
            let mut local = LocalMuxer::open(
                path,
                config.container,
                &video_params,
                fps,
                apply_hvc1_tag,
                local_audio_info.map(|(p, tb)| (p, *tb)),
                config.audio_mute.clone(),
                color,
                config.metadata_comment.as_deref(),
            )?;
            local.set_leading_silence_limit_us(leading_silence_limit_us);
            if let Some(ref mut a) = audio
                && let Some(tb) = local.audio_time_base()
            {
                a.set_time_base(tb);
            }
            if let Some(ref url) = config.stream_url {
                let tee = match validate_rtmp_tee(
                    url,
                    &video_params,
                    live_audio_info.map(|(p, _)| p),
                ) {
                    Ok(()) => {
                        let sink = NetworkSink::new(
                            url.clone(),
                            ContainerPolicy::for_container(Container::Flv),
                            OutputColor::default(),
                            fps,
                            false,
                            OwnedParameters::copy_from(&video_params),
                            live_audio_info.map(|(p, tb)| (OwnedParameters::copy_from(p), *tb)),
                            true,
                            config.audio_mute.clone(),
                        )
                        .with_leading_silence_limit_us(leading_silence_limit_us);
                        match LiveEgress::spawn(
                            sink,
                            EgressOptions {
                                require_initial_keyframe: false,
                                network_timeout: timeout,
                                finish_timeout: timeout,
                                interrupted: config.interrupted.clone(),
                                ..Default::default()
                            },
                        ) {
                            Ok(live) => {
                                log::info!("Live RTMP egress tee active");
                                PacketTee::new(
                                    local,
                                    live,
                                    live_audio_info.is_some(),
                                    true,
                                    config.audio_mute.clone(),
                                )
                            }
                            Err(err) => {
                                log::warn!(
                                    "Live RTMP egress failed to start ({err}); local recording continues"
                                );
                                PacketTee::with_failed_egress(
                                    local,
                                    StreamMonitor::failed(err.to_string()),
                                )
                            }
                        }
                    }
                    Err(reason) => {
                        log::warn!(
                            "Live RTMP egress disabled ({reason}); local recording continues"
                        );
                        PacketTee::with_failed_egress(local, StreamMonitor::failed(reason))
                    }
                };
                if local_audio_info.is_none()
                    && live_audio_info.is_none()
                    && let Some(a) = audio.take()
                {
                    a.discard();
                }
                PacketDestination::Tee(tee)
            } else {
                if local_audio_info.is_none()
                    && let Some(a) = audio.take()
                {
                    a.discard();
                }
                PacketDestination::Local(local)
            }
        };

        log::info!(
            "Encoder: {width}x{height} {} ({}) @ {}/{} fps (path: {})",
            candidate_name,
            if candidate_is_hardware {
                "hardware"
            } else {
                "software"
            },
            fps.0,
            fps.1,
            if opened.hardware_upload.is_some() {
                "VAAPI surface upload"
            } else if candidate_is_hardware {
                "implicit driver upload"
            } else {
                "software"
            },
        );

        let staging_pixel = candidate_staging.staging_pixel_format();
        let yuv_frame =
            alloc_staging_yuv_frame(staging_pixel, width, height, &color.metadata.hdr_static)?;
        let rgba_input = match opened.scaler {
            Some(scaler) => Some((scaler, alloc_avframe(Pixel::RGBA, width, height)?)),
            None => None,
        };
        let frame_pool = AvFramePool::new(staging_pixel, width, height, color.metadata.hdr_static);

        let timeline = Timeline::new(fps);
        let reorder_dts = if matches!(candidate_family, EncoderFamily::Nvenc | EncoderFamily::Qsv) {
            // SAFETY: `opened.encoder` is a live opened FFmpeg encoder context.
            let delay = unsafe {
                let raw = &*opened.encoder.as_ptr();
                raw.has_b_frames.max(raw.max_b_frames).max(0) as usize
            };
            ReorderDts::new(delay, timeline.duration_us())
        } else {
            None
        };

        Ok(Self {
            destination,
            encoder: opened.encoder,
            rgba_input,
            encoder_time_base: encoder_timing::TIME_BASE,
            timeline,
            width,
            height,
            finished: false,
            encoder_name: candidate_name,
            header_check,
            hevc_color,
            yuv_frame,
            hdr_static: color.metadata.hdr_static,
            frame_pool,
            hardware_upload: opened.hardware_upload,
            audio,
            reorder_dts,
            interrupted: config.interrupted.clone(),
        })
    }

    fn is_interrupted(&self) -> bool {
        self.interrupted
            .as_ref()
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Name of the active encoder (e.g. `"h264_nvenc"`, `"libx264"`).
    pub fn encoder_name(&self) -> &str {
        &self.encoder_name
    }

    /// Configured `(width, height)` frame dimensions in pixels.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Observe live egress independently of local recording (`None` for local-only mode).
    pub fn stream_monitor(&self) -> Option<StreamMonitor> {
        self.destination.monitor()
    }

    /// Pick the best encoder for a secondary replay stream concurrent with primary encode.
    pub fn replay_encoder_name(primary_encoder: &str) -> Option<&'static str> {
        (!primary_encoder.contains("nvenc")).then_some("libx264")
    }

    pub(crate) fn input_pixel_format(&self) -> PixelFormat {
        match self.yuv_frame.format() {
            Pixel::P010LE | Pixel::YUV420P10LE => PixelFormat::P010,
            _ => PixelFormat::Nv12,
        }
    }

    /// Write an RGBA frame (`width * height * 4` bytes) to an 8-bit encoder.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "encode_frame")
    )]
    pub fn write_frame(
        &mut self,
        rgba_data: &[u8],
        pts_us: Option<i64>,
    ) -> Result<(), EncodeError> {
        self.stage_and_send(FrameInput::Rgba(rgba_data), pts_us)
    }

    /// Write a pre-converted NV12 frame (`width * height * 3 / 2` bytes) to an 8-bit encoder.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "encode_nv12_frame")
    )]
    pub fn write_nv12_frame(
        &mut self,
        nv12_data: &[u8],
        pts_us: Option<i64>,
    ) -> Result<(), EncodeError> {
        self.stage_and_send(FrameInput::Nv12(nv12_data), pts_us)
    }

    /// Write a tightly packed P010LE frame (`width * height * 3` bytes) to a 10-bit encoder.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "encode_p010_frame")
    )]
    pub fn write_p010_frame(
        &mut self,
        p010_data: &[u8],
        pts_us: Option<i64>,
    ) -> Result<(), EncodeError> {
        self.stage_and_send(FrameInput::P010(p010_data), pts_us)
    }

    /// Write tightly packed planar YUV420P planes to an 8-bit encoder.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "encode_yuv420p_frame")
    )]
    pub fn write_yuv420p_planes(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: Option<i64>,
    ) -> Result<(), EncodeError> {
        self.stage_and_send(FrameInput::Yuv420p { y, u, v }, pts_us)
    }

    fn ensure_yuv_frame_writable(&mut self) -> Result<(), EncodeError> {
        // SAFETY: `self.yuv_frame` is uniquely owned; libavcodec may retain refs for B-frames/lookahead.
        if unsafe { ffmpeg::sys::av_frame_is_writable(self.yuv_frame.as_mut_ptr()) } == 0 {
            // Allocate a fresh zero-initialized frame rather than calling `av_frame_make_writable`,
            // which leaves inter-row padding uninitialized and copies stale pixels.
            self.yuv_frame = alloc_staging_yuv_frame(
                self.yuv_frame.format(),
                self.width,
                self.height,
                &self.hdr_static,
            )?;
        }
        Ok(())
    }

    /// Unified frame validation, strided plane upload/conversion, and encoder submission.
    fn stage_and_send(
        &mut self,
        input: FrameInput<'_>,
        pts_us: Option<i64>,
    ) -> Result<(), EncodeError> {
        if self.finished {
            return Err(EncodeError::InvalidConfig(
                "output is already finalized".into(),
            ));
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let y_len = w * h;
        let is_10bit = self.rgba_input.is_none();

        {
            reco_core::profile_scope!("encoder_stage_planes");
            match input {
                FrameInput::P010(data) => {
                    if !is_10bit {
                        return Err(EncodeError::InvalidConfig(
                            "P010LE frames require a 10-bit encoder".into(),
                        ));
                    }
                    let expected = y_len * 3;
                    if data.len() != expected {
                        return Err(EncodeError::FrameSizeMismatch {
                            expected,
                            actual: data.len(),
                        });
                    }
                    self.ensure_yuv_frame_writable()?;
                    p010::stage(data, &mut self.yuv_frame);
                }
                FrameInput::Rgba(data) => {
                    if is_10bit {
                        return Err(EncodeError::InvalidConfig(
                            "10-bit encoders require P010LE frames".into(),
                        ));
                    }
                    let expected = y_len * 4;
                    if data.len() != expected {
                        return Err(EncodeError::FrameSizeMismatch {
                            expected,
                            actual: data.len(),
                        });
                    }
                    self.ensure_yuv_frame_writable()?;
                    let (scaler, rgba_frame) = self
                        .rgba_input
                        .as_mut()
                        .expect("8-bit encoder has an RGBA scaler");
                    let stride = rgba_frame.stride(0);
                    copy_plane_strided(rgba_frame.data_mut(0), stride, data, w * 4, h);
                    scaler.run(rgba_frame, &mut self.yuv_frame)?;
                }
                FrameInput::Nv12(data) => {
                    if is_10bit {
                        return Err(EncodeError::InvalidConfig(
                            "10-bit encoders require P010LE frames".into(),
                        ));
                    }
                    let expected = y_len * 3 / 2;
                    if data.len() != expected {
                        return Err(EncodeError::FrameSizeMismatch {
                            expected,
                            actual: data.len(),
                        });
                    }
                    self.ensure_yuv_frame_writable()?;
                    let (y_src, uv_src) = data.split_at(y_len);
                    let y_stride = self.yuv_frame.stride(0);
                    copy_plane_strided(self.yuv_frame.data_mut(0), y_stride, y_src, w, h);
                    if self.yuv_frame.format() == Pixel::NV12 {
                        let uv_stride = self.yuv_frame.stride(1);
                        copy_plane_strided(self.yuv_frame.data_mut(1), uv_stride, uv_src, w, h / 2);
                    } else {
                        let (u_stride, v_stride) =
                            (self.yuv_frame.stride(1), self.yuv_frame.stride(2));
                        let (cw, ch) = (w / 2, h / 2);
                        {
                            let u_dst = self.yuv_frame.data_mut(1);
                            for (src_row, dst_row) in uv_src
                                .chunks_exact(w)
                                .take(ch)
                                .zip(u_dst.chunks_exact_mut(u_stride))
                            {
                                for (d, pair) in
                                    dst_row[..cw].iter_mut().zip(src_row.chunks_exact(2))
                                {
                                    *d = pair[0];
                                }
                            }
                        }
                        {
                            let v_dst = self.yuv_frame.data_mut(2);
                            for (src_row, dst_row) in uv_src
                                .chunks_exact(w)
                                .take(ch)
                                .zip(v_dst.chunks_exact_mut(v_stride))
                            {
                                for (d, pair) in
                                    dst_row[..cw].iter_mut().zip(src_row.chunks_exact(2))
                                {
                                    *d = pair[1];
                                }
                            }
                        }
                    }
                }
                FrameInput::Yuv420p { y, u, v } => {
                    if is_10bit {
                        return Err(EncodeError::InvalidConfig(
                            "10-bit encoders require P010LE frames".into(),
                        ));
                    }
                    let (cw, ch) = (w / 2, h / 2);
                    let uv_len = cw * ch;
                    if y.len() != y_len {
                        return Err(EncodeError::FrameSizeMismatch {
                            expected: y_len,
                            actual: y.len(),
                        });
                    }
                    if u.len() != uv_len || v.len() != uv_len {
                        return Err(EncodeError::FrameSizeMismatch {
                            expected: uv_len,
                            actual: if u.len() != uv_len { u.len() } else { v.len() },
                        });
                    }
                    self.ensure_yuv_frame_writable()?;
                    let y_stride = self.yuv_frame.stride(0);
                    copy_plane_strided(self.yuv_frame.data_mut(0), y_stride, y, w, h);
                    if self.yuv_frame.format() == Pixel::NV12 {
                        let uv_stride = self.yuv_frame.stride(1);
                        let dst = self.yuv_frame.data_mut(1);
                        for row in 0..ch {
                            let (us, vs, ds) = (row * cw, row * cw, row * uv_stride);
                            for col in 0..cw {
                                dst[ds + col * 2] = u[us + col];
                                dst[ds + col * 2 + 1] = v[vs + col];
                            }
                        }
                    } else {
                        let (u_stride, v_stride) =
                            (self.yuv_frame.stride(1), self.yuv_frame.stride(2));
                        copy_plane_strided(self.yuv_frame.data_mut(1), u_stride, u, cw, ch);
                        copy_plane_strided(self.yuv_frame.data_mut(2), v_stride, v, cw, ch);
                    }
                }
            }
        }

        Self::submit_prepared_yuv_frame(
            &mut self.encoder,
            self.hardware_upload.as_mut(),
            &mut self.timeline,
            self.reorder_dts.as_mut(),
            &mut self.yuv_frame,
            pts_us,
        )?;
        self.receive_and_write_packets(false)
    }

    fn submit_prepared_yuv_frame(
        encoder: &mut ffmpeg::encoder::video::Encoder,
        hardware_upload: Option<&mut HardwareUpload>,
        timeline: &mut Timeline,
        reorder_dts: Option<&mut ReorderDts>,
        yuv_frame: &mut VideoFrame,
        pts_us: Option<i64>,
    ) -> Result<(), EncodeError> {
        let pts = timeline.next(pts_us)?;
        yuv_frame.set_pts(Some(pts));
        {
            reco_core::profile_scope!("encoder_submit");
            if let Some(upload) = hardware_upload {
                let frame = upload.upload(yuv_frame)?;
                encoder.send_frame(frame)?;
            } else {
                encoder.send_frame(yuv_frame)?;
            }
        }
        timeline.accept(pts, pts_us.is_some());
        if let Some(reorder_dts) = reorder_dts {
            reorder_dts.push_frame_pts(pts);
        }
        Ok(())
    }

    /// Flush buffered muxer packets and bytes without finalizing the container trailer.
    pub fn flush_to_disk(&mut self) -> Result<(), EncodeError> {
        if self.finished {
            return Ok(());
        }
        self.destination.flush()
    }

    /// Flush the encoder and finalize the output container. Safe to call multiple times.
    pub fn finish(&mut self) -> Result<(), EncodeError> {
        if self.finished {
            return Ok(());
        }
        self.flush_and_finalize()?;
        self.finished = true;
        log::info!("Encoder finished: {} frames written", self.timeline.frames);
        Ok(())
    }

    fn flush_and_finalize(&mut self) -> Result<(), EncodeError> {
        self.encoder.send_eof()?;
        self.receive_and_write_packets(true)?;
        if let Some(filter) = &mut self.hevc_color {
            filter.send(None)?;
            self.write_filtered_packets(true)?;
        }
        if self.header_check.is_some() && self.timeline.frames > 0 {
            return Err(EncodeError::InvalidConfig(
                "HEVC output has no readable picture header".into(),
            ));
        }
        let interrupted = self.is_interrupted();
        if let Some(audio) = &mut self.audio {
            let end_us = self.timeline.end_us();
            audio.cap_end_us(end_us);
            if !interrupted {
                let limit = end_us.rescale(self.encoder_time_base, audio.time_base());
                self.forward_audio_packets_until(limit)?;
            }
        }
        if let Some(audio) = &mut self.audio {
            let audio_tb = audio.time_base();
            for mut packet in audio.flush()? {
                self.destination.write_audio(&mut packet, audio_tb)?;
            }
        }
        self.destination.finish()
    }

    fn receive_and_write_packets(&mut self, flushing: bool) -> Result<(), EncodeError> {
        let mut packet = ffmpeg::Packet::empty();
        while receive_encoded_packet(&mut self.encoder, &mut packet)? {
            if let Some(ref mut reorder_dts) = self.reorder_dts
                && let Some(dts) = reorder_dts.pop_packet_dts()
            {
                packet.set_dts(Some(dts));
            } else if flushing
                && self.encoder_name == "libx265"
                && self.timeline.frames <= 2
                && packet.pts().is_some()
            {
                // libx265 3.5 leaves `m_bframeDelayTime` uninitialized until POC 2 with
                // B-pyramid active, then subtracts it during EOF drain on 1-2 frame clips
                // (emitting garbage DTS rejected by FFmpeg 9+ movenc). A 1-2 frame stream
                // contains only I/P frames in presentation order, so DTS equals PTS.
                packet.set_dts(packet.pts());
            }
            if let Some(check) = &mut self.header_check
                && check.verify(&packet, (self.width, self.height))?
            {
                self.header_check = None;
            }
            if let Some(filter) = &mut self.hevc_color {
                filter.send(Some(&mut packet))?;
                self.write_filtered_packets(flushing)?;
            } else {
                self.write_video_packet(&mut packet, flushing)?;
            }
        }
        Ok(())
    }

    fn write_filtered_packets(&mut self, flushing: bool) -> Result<(), EncodeError> {
        let mut packet = ffmpeg::Packet::empty();
        while self
            .hevc_color
            .as_mut()
            .expect("active HEVC filter")
            .receive(&mut packet)?
        {
            self.write_video_packet(&mut packet, flushing)?;
        }
        Ok(())
    }

    fn forward_audio_packets_until(&mut self, max_pts: i64) -> Result<(), EncodeError> {
        let Some(audio) = &mut self.audio else {
            return Ok(());
        };
        let audio_tb = audio.time_base();
        while let Some(mut packet) = audio.next_until(max_pts)? {
            self.destination.write_audio(&mut packet, audio_tb)?;
        }
        Ok(())
    }

    fn write_video_packet(
        &mut self,
        packet: &mut ffmpeg::Packet,
        flushing: bool,
    ) -> Result<(), EncodeError> {
        reco_core::profile_scope!("mux_write_packet");
        // Interleave copied audio as encoded video advances in decode order; skip pulling
        // new audio packets during post-cancellation finalization so a stalled pipe/FIFO
        // cannot block writing the local container trailer.
        if !(flushing && self.is_interrupted())
            && let Some(audio) = &self.audio
            && let Some(time) = packet.dts().or_else(|| packet.pts())
        {
            let limit = time.rescale(self.encoder_time_base, audio.time_base());
            self.forward_audio_packets_until(limit)?;
        }
        let pts_us = packet.pts().unwrap_or(0);
        let duration_us = if packet.duration() > 0 {
            packet.duration()
        } else {
            self.timeline.duration_us()
        };
        self.destination
            .write_video(packet, self.encoder_time_base, pts_us, duration_us)
    }
}

impl OutputSink for VideoEncoder {
    fn name(&self) -> &str {
        self.encoder_name()
    }

    fn wants(&self) -> SinkInput {
        SinkInput::CpuBytes(self.input_pixel_format())
    }

    fn prefers_yuv420p(&self) -> bool {
        self.yuv_frame.format() == Pixel::YUV420P
    }

    fn expected_dims(&self) -> Option<(u32, u32)> {
        Some(self.dimensions())
    }

    fn pacing_tracker(&self) -> Option<PacingTracker> {
        self.destination.pacing_tracker()
    }

    fn buffer_pool(&self) -> Option<Arc<dyn OutputBufferPool>> {
        self.frame_pool
            .as_ref()
            .map(|p| Arc::clone(p) as Arc<dyn OutputBufferPool>)
    }

    fn consume_buffer(&mut self, output: OutputBufferFrame) -> Result<(), SinkError> {
        if self.finished {
            return Err(SinkError::Consume {
                frame_index: None,
                reason: "output is already finalized".into(),
            });
        }
        let Some(expected_pool) = self.frame_pool.as_ref() else {
            return Err(SinkError::Consume {
                frame_index: None,
                reason: "encoder does not support direct buffer delivery".into(),
            });
        };
        let mut pooled =
            output
                .buffer
                .into_host::<PooledAvFrame>()
                .map_err(|_| SinkError::Consume {
                    frame_index: None,
                    reason: "unexpected sink buffer type for VideoEncoder".into(),
                })?;
        if !pooled.free.ptr_eq(&Arc::downgrade(&expected_pool.free))
            || output.width != self.width
            || output.height != self.height
            || output.format != expected_pool.format
        {
            return Err(SinkError::Consume {
                frame_index: None,
                reason: "sink buffer does not match VideoEncoder pool or layout".into(),
            });
        }
        let frame = &mut pooled
            .frame
            .as_mut()
            .expect("PooledAvFrame live until Drop")
            .0;
        let res = Self::submit_prepared_yuv_frame(
            &mut self.encoder,
            self.hardware_upload.as_mut(),
            &mut self.timeline,
            self.reorder_dts.as_mut(),
            frame,
            output.pts_us,
        )
        .and_then(|()| self.receive_and_write_packets(false));
        res.map_err(|e| match e {
            EncodeError::Cancelled => SinkError::Cancelled,
            _ => SinkError::Consume {
                frame_index: None,
                reason: e.to_string(),
            },
        })
    }

    fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
        let res = match frame.format {
            PixelFormat::Nv12 => self.write_nv12_frame(frame.data, frame.pts_us),
            PixelFormat::Yuv420p => {
                let y_len = (self.width as usize).saturating_mul(self.height as usize);
                let uv_len = y_len / 4;
                let expected = y_len + 2 * uv_len;
                if frame.data.len() != expected {
                    Err(EncodeError::FrameSizeMismatch {
                        expected,
                        actual: frame.data.len(),
                    })
                } else {
                    self.write_yuv420p_planes(
                        &frame.data[..y_len],
                        &frame.data[y_len..y_len + uv_len],
                        &frame.data[y_len + uv_len..],
                        frame.pts_us,
                    )
                }
            }
            PixelFormat::Rgba8 => self.write_frame(frame.data, frame.pts_us),
            PixelFormat::P010 => self.write_p010_frame(frame.data, frame.pts_us),
        };
        res.map_err(|e| match e {
            EncodeError::Cancelled => SinkError::Cancelled,
            _ => SinkError::Consume {
                frame_index: None,
                reason: e.to_string(),
            },
        })
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        VideoEncoder::finish(self).map_err(|e| match e {
            EncodeError::Cancelled => SinkError::Cancelled,
            _ => SinkError::Finish {
                reason: e.to_string(),
            },
        })
    }
}

fn receive_encoded_packet(
    encoder: &mut ffmpeg::encoder::Encoder,
    packet: &mut ffmpeg::Packet,
) -> Result<bool, ffmpeg::Error> {
    reco_core::profile_scope!("encoder_receive");
    match encoder.receive_packet(packet) {
        Ok(()) => Ok(true),
        Err(ffmpeg::Error::Eof) => Ok(false),
        Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => Ok(false),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod catalog_invariants;
    mod docs_export;

    #[test]
    fn hevc_header_check_accepts_separate_parameter_sets_and_rejects_wrong_dimensions() {
        crate::init();
        let codec = encoder::find_by_name("libx265").expect("software HEVC encoder");
        let mut video = codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()
            .unwrap();
        video.set_width(64);
        video.set_height(64);
        video.set_format(Pixel::YUV420P);
        video.set_time_base((1, 30));
        video.set_flags(codec::Flags::GLOBAL_HEADER);
        let mut opts = ffmpeg::Dictionary::new();
        opts.set("preset", "ultrafast");
        opts.set("x265-params", "log-level=error:pools=none");
        let mut enc = video.open_with(opts).unwrap();
        let mut check = HevcHeaderCheck::new(&enc).unwrap();
        check.context = codec::context::Context::new_with_codec(codec);
        // SAFETY: `enc` owns extradata; `Packet::copy` creates an owned padded copy.
        let headers = unsafe {
            let ctx = &*enc.as_ptr();
            assert!(ctx.extradata_size > 0);
            ffmpeg::Packet::copy(std::slice::from_raw_parts(
                ctx.extradata,
                ctx.extradata_size as usize,
            ))
        };
        assert!(!check.verify(&headers, (64, 64)).unwrap());

        let mut frame = VideoFrame::new(Pixel::YUV420P, 64, 64);
        for plane in 0..3 {
            frame.data_mut(plane).fill(128);
        }
        frame.set_pts(Some(0));
        enc.send_frame(&frame).unwrap();
        enc.send_eof().unwrap();
        let mut packet = ffmpeg::Packet::empty();
        enc.receive_packet(&mut packet).unwrap();
        assert!(check.verify(&packet, (64, 64)).unwrap());
        assert!(matches!(
            check.verify(&packet, (66, 64)),
            Err(EncodeError::EncodedDimensions {
                expected: (66, 64),
                actual: (64, 64)
            })
        ));
    }

    #[test]
    fn invalid_config_and_layout_preserve_destination() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("existing.mp4");
        std::fs::write(&path, b"keep").unwrap();

        for config in [
            EncoderConfig {
                codec: Some(Codec::HEVC),
                encoder_name: Some("libx264".into()),
                ..Default::default()
            },
            EncoderConfig {
                encoder_name: Some("libx264".into()),
                quality: Quality::Value(101),
                ..Default::default()
            },
            EncoderConfig {
                encoder_name: Some("libx264".into()),
                device: Some("0".into()),
                ..Default::default()
            },
            EncoderConfig {
                device: Some("/dev/dri/renderD129".into()),
                ..Default::default()
            },
        ] {
            assert!(VideoEncoder::new(&path, 64, 64, (30, 1).into(), &config).is_err());
        }

        let base = EncoderConfig {
            encoder_name: Some("libx264".into()),
            ..Default::default()
        };
        for (w, h, fps) in [
            (0, 64, (30, 1)),
            (63, 64, (30, 1)),
            (u32::MAX - 1, 64, (30, 1)),
            (64, 64, (0, 1)),
            (64, 64, (-30, 1)),
        ] {
            assert!(matches!(
                VideoEncoder::new(&path, w, h, fps.into(), &base),
                Err(EncodeError::InvalidConfig(_))
            ));
        }
        assert_eq!(std::fs::read(&path).unwrap(), b"keep");
    }

    #[test]
    fn avoption_validation_packet_receive_metadata_and_seconds_to_pts() {
        crate::init();
        let codec = encoder::find_by_name("libx264").unwrap();
        let mut video = codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()
            .unwrap();
        let mut bad = ffmpeg::Dictionary::new();
        bad.set("b:v", "1000000");
        assert!(validate_encoder_options(&video, &bad).is_err());
        let good = options::build_encoder_opts(
            "libx264",
            Quality::default(),
            None,
            EncodeContext::offline_1080p30(),
        );
        validate_encoder_options(&video, &good).unwrap();

        video.set_width(64);
        video.set_height(64);
        video.set_format(Pixel::YUV420P);
        video.set_time_base((1, 30));
        video.set_threading(ffmpeg::threading::Config::count(1));
        let mut open = video.open().unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        assert_eq!(receive_encoded_packet(&mut open, &mut pkt), Ok(false));
        open.send_eof().unwrap();
        assert_eq!(receive_encoded_packet(&mut open, &mut pkt), Ok(false));

        let mut unopened = codec::context::Context::new_with_codec(codec).encoder();
        assert!(receive_encoded_packet(&mut unopened, &mut pkt).is_err());

        // Container metadata tag preserves existing tags and rejects NUL.
        let dir = tempfile::tempdir().unwrap();
        let mut octx = ffmpeg::format::output_as(&dir.path().join("meta.mp4"), "mp4").unwrap();
        let mut initial = ffmpeg::Dictionary::new();
        initial.set("title", "Match");
        octx.set_metadata(initial);
        crate::egress::set_container_metadata_tag(&mut octx, "comment", "ok").unwrap();
        assert!(crate::egress::set_container_metadata_tag(&mut octx, "comment", "bad\0").is_err());

        assert_eq!(audio::seconds_to_pts(1.0, Rational(1, 44_100)), 44_100);
        assert_eq!(audio::seconds_to_pts(0.5, Rational(1, 1_000)), 500);
        assert_eq!(audio::seconds_to_pts(0.0, Rational(1, 44_100)), 0);
        assert_eq!(audio::seconds_to_pts(-1.0, Rational(1, 44_100)), 0);
        assert_eq!(audio::seconds_to_pts(f64::NAN, Rational(1, 44_100)), 0);
    }

    fn candidate_from_spec(name: &'static str) -> ResolvedCandidate<'static> {
        let spec = find_encoder_spec(name).expect("known catalog spec");
        ResolvedCandidate {
            name: spec.name,
            family: spec.family,
            is_hardware: spec.is_hardware(),
            staging: spec.staging,
            b_frames: spec.b_frames,
        }
    }

    #[test]
    fn dimension_preflight_hints_and_auto_encoder_name() {
        assert!(hevc_fits(3840, 4320) && hevc_fits(8192, 8192));
        assert!(!hevc_fits(7680, 8640) && !hevc_fits(8194, 4320));

        let auto = |codec| EncoderConfig {
            codec: Some(codec),
            ..Default::default()
        };
        let forced = EncoderConfig {
            encoder_name: Some("libx264".into()),
            ..Default::default()
        };
        let check = |names: &[&'static str], (w, h), cfg: &EncoderConfig| {
            let cands = names.iter().map(|&n| candidate_from_spec(n)).collect();
            let EncodeError::UnsupportedDimensions {
                max_width,
                max_height,
                encoder,
                codec,
                hint,
                ..
            } = VideoEncoder::filter_candidates_by_dimensions(cands, w, h, cfg).unwrap_err()
            else {
                panic!("expected UnsupportedDimensions for {w}x{h}");
            };
            (encoder, (max_width, max_height), codec, hint)
        };

        let h264 = &["h264_nvenc", "h264_v4l2m2m", "libx264"];
        let (enc, max, codec, hint) = check(h264, (5120, 2160), &auto(Codec::H264));
        assert_eq!((enc.as_str(), max, codec), ("auto", (4096, 4096), "H.264"));
        assert!(hint.contains("--codec hevc") && hint.contains("--max-width 4096"));

        let (enc, max, _, hint) = check(h264, (3840, 4320), &auto(Codec::H264));
        assert_eq!((enc.as_str(), max), ("auto", (4096, 4096)));
        assert!(hint.contains("--codec hevc") && !hint.contains("--max-width"));

        let (enc, max, _, hint) = check(h264, (7680, 8640), &auto(Codec::H264));
        assert_eq!((enc.as_str(), max), ("auto", (4096, 4096)));
        assert!(!hint.contains("--codec hevc") && hint.contains("--max-width 4096"));

        let (enc, _, _, hint) = check(h264, (3840, 8640), &auto(Codec::H264));
        assert_eq!(enc, "auto");
        assert!(
            !hint.contains("--codec hevc")
                && !hint.contains("--max-width")
                && hint.contains("4096x4096")
        );

        let (enc, _, _, hint) = check(&["libx264"], (5120, 2160), &forced);
        assert_eq!(enc, "libx264");
        assert!(hint.contains("--codec hevc"));

        // Auto HEVC reports the maximum limit across rejected candidates (libx265 8192x8192).
        let hevc = &["hevc_videotoolbox", "libx265"];
        let (enc, max, codec, hint) = check(hevc, (7680, 8640), &auto(Codec::HEVC));
        assert_eq!((enc.as_str(), max, codec), ("auto", (8192, 8192), "HEVC"));
        assert!(!hint.contains("--max-width") && hint.contains("8192x8192"));
    }

    #[test]
    fn replay_hints_and_bf_retry_eligibility() {
        let make_err = |width, height, codec| EncodeError::UnsupportedDimensions {
            width,
            height,
            max_width: 4096,
            max_height: 4096,
            encoder: "auto".into(),
            codec,
            hint: String::new(),
        };

        for (gpu_pack, scale_req) in [(true, false), (false, false), (false, true)] {
            for (w, h) in [(3840, 4320), (7680, 8640)] {
                let msg = make_err(w, h, Codec::H264.label())
                    .with_replay_hint(gpu_pack, scale_req)
                    .to_string();
                assert!(
                    msg.contains("--replay-scale") && !msg.contains("HEVC"),
                    "{msg}"
                );
                if !gpu_pack {
                    assert!(msg.contains("GPU zero-copy decode"), "{msg}");
                }
            }
        }

        let hevc_msg = make_err(7680, 8640, Codec::HEVC.label())
            .with_replay_hint(false, false)
            .to_string();
        assert!(hevc_msg.contains("--replay-scale") && !hevc_msg.contains("HEVC replay encoder"));

        assert!(BFramePolicy::Offline(2).can_retry_without_bf(true));
        assert!(!BFramePolicy::Offline(2).can_retry_without_bf(false));
        assert!(BFramePolicy::OfflineCodecManaged.can_retry_without_bf(true));
        assert!(!BFramePolicy::OfflineCodecManaged.can_retry_without_bf(false));
        assert!(!BFramePolicy::CodecManaged.can_retry_without_bf(true));
        assert!(!BFramePolicy::Disabled.can_retry_without_bf(true));

        assert!(OpenAttemptError::CodecOpen(ffmpeg::Error::InvalidData).is_codec_open());
        assert!(
            !OpenAttemptError::Other(EncodeError::InvalidConfig("bad opt".into())).is_codec_open()
        );
        assert!(
            !OpenAttemptError::Other(EncodeError::Ffmpeg(ffmpeg::Error::Unknown)).is_codec_open()
        );
    }

    #[test]
    fn hw_fallback_summary_formats_failed_attempts() {
        let attempts = vec![
            ("h264_nvenc", "FFmpeg: Cannot load libcuda.so.1".to_string()),
            ("h264_vaapi", "FFmpeg: Invalid argument".to_string()),
        ];
        assert_eq!(
            format_hw_fallback_summary(&attempts),
            "h264_nvenc: FFmpeg: Cannot load libcuda.so.1; h264_vaapi: FFmpeg: Invalid argument"
        );
        assert_eq!(format_hw_fallback_summary(&[]), "");
    }

    #[test]
    fn software_encoder_prefers_yuv420p_and_encodes_planar_and_nv12() {
        crate::init();
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (64u32, 32u32);
        let y_len = (w * h) as usize;
        let uv_len = y_len / 4;

        let mut y = vec![0u8; y_len];
        for (i, b) in y.iter_mut().enumerate() {
            *b = 20 + ((i * 7) % 200) as u8;
        }
        let u = vec![96u8; uv_len];
        let v = vec![160u8; uv_len];

        let mut planar = Vec::with_capacity(y_len + uv_len * 2);
        planar.extend_from_slice(&y);
        planar.extend_from_slice(&u);
        planar.extend_from_slice(&v);

        let mut nv12 = Vec::with_capacity(y_len + uv_len * 2);
        nv12.extend_from_slice(&y);
        for i in 0..uv_len {
            nv12.push(u[i]);
            nv12.push(v[i]);
        }

        let cfg = EncoderConfig {
            software_only: true,
            preset: Some("ultrafast".into()),
            ..Default::default()
        };

        for (tag, fmt, payload) in [
            ("planar", PixelFormat::Yuv420p, &planar),
            ("nv12", PixelFormat::Nv12, &nv12),
        ] {
            let out_path = dir.path().join(format!("{tag}.mp4"));
            let mut enc = VideoEncoder::new(&out_path, w, h, Rational(30, 1), &cfg).unwrap();
            assert!(
                enc.prefers_yuv420p(),
                "software encoder should prefer planar YUV420P"
            );
            for f in 0..3i64 {
                enc.consume(OutputFrame {
                    data: payload,
                    width: w,
                    height: h,
                    format: fmt,
                    pts_us: Some(f * 33_333),
                })
                .unwrap();
            }
            OutputSink::finish(&mut enc).unwrap();
            assert!(std::fs::metadata(&out_path).unwrap().len() > 0);
        }
    }

    #[test]
    fn dropping_unfinished_encoder_during_panic_does_not_abort() {
        crate::init();
        let dir = tempfile::tempdir().unwrap();
        let out_path = dir.path().join("panic_unwind.mp4");
        let cfg = EncoderConfig {
            software_only: true,
            preset: Some("ultrafast".into()),
            ..Default::default()
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _enc = VideoEncoder::new(&out_path, 64, 32, Rational(30, 1), &cfg).unwrap();
            panic!("simulated upstream panic while VideoEncoder is open");
        }));
        assert!(
            result.is_err(),
            "panic should unwind cleanly without SIGABRT"
        );
    }

    #[test]
    fn video_encoder_zero_copy_avframe_pool_encodes_and_recycles_via_session() {
        use reco_core::calibration::{Calibration, Framing, Lens};
        use reco_core::geometry::RenderPose;
        use reco_core::projection::CameraRig;
        use reco_core::render::viewport::ViewportSize;
        use reco_core::session::{Session, SinkOptions};
        use reco_core::source::{FrameSet, Nv12Data};
        use reco_core::stitch::{CpuExecutor, Executor};

        crate::init();
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (64u32, 32u32);
        let lens = Lens::flat(w, h);
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        let cfg = EncoderConfig {
            software_only: true,
            preset: Some("ultrafast".into()),
            ..Default::default()
        };

        for (tag, opts) in [
            ("inline", SinkOptions::inline_lossy()),
            ("threaded", SinkOptions::threaded(2)),
        ] {
            let out_path = dir.path().join(format!("zero_copy_{tag}.mp4"));
            let enc = VideoEncoder::new(&out_path, w, h, Rational(30, 1), &cfg).unwrap();
            assert!(
                enc.buffer_pool().is_some(),
                "8-bit software VideoEncoder must expose an AVFrame buffer pool"
            );

            let exec = CpuExecutor::new(
                cal.clone(),
                ViewportSize {
                    width: w,
                    height: h,
                },
                vec![(w, h); 2],
                false,
            )
            .unwrap();
            let mut session = Session::with_executor(Executor::Cpu(Box::new(exec)));
            session.set_constrained_look(false);
            session.add_sink(Box::new(enc), opts).unwrap();

            for i in 0..8i64 {
                let y = vec![(40 + i * 10) as u8; (w * h) as usize];
                let uv = vec![128u8; (w * h / 2) as usize];
                let cam = Arc::new(Nv12Data::new((w, h), y, uv).unwrap());
                let frame = FrameSet::Nv12(vec![Arc::clone(&cam), cam]);
                session
                    .render_frame(&frame, RenderPose::default(), Some(i * 33_333))
                    .unwrap();
            }
            session.finish().unwrap();

            // Decode the encoded output to verify valid bitstream and exact frame count.
            let mut ictx = ffmpeg::format::input(&out_path).unwrap();
            let stream = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
            let stream_idx = stream.index();
            let ctx =
                ffmpeg::codec::context::Context::from_parameters(stream.parameters()).unwrap();
            let mut dec = ctx.decoder().video().unwrap();
            let mut decoded = 0usize;
            let mut frame = VideoFrame::empty();
            for (s, packet) in ictx.packets() {
                if s.index() == stream_idx {
                    dec.send_packet(&packet).unwrap();
                    while dec.receive_frame(&mut frame).is_ok() {
                        assert_eq!((frame.width(), frame.height()), (w, h));
                        decoded += 1;
                    }
                }
            }
            dec.send_eof().unwrap();
            while dec.receive_frame(&mut frame).is_ok() {
                decoded += 1;
            }
            assert_eq!(decoded, 8, "{tag}: expected 8 decoded frames");
        }

        // Cross-encoder buffer rejection: a buffer acquired from encoder A must be rejected by encoder B.
        let enc_a =
            VideoEncoder::new(&dir.path().join("a.mp4"), w, h, Rational(30, 1), &cfg).unwrap();
        let mut enc_b =
            VideoEncoder::new(&dir.path().join("b.mp4"), w, h, Rational(30, 1), &cfg).unwrap();
        let pool_a = enc_a.buffer_pool().unwrap();
        let buf_a = pool_a.acquire(w, h, PixelFormat::Yuv420p).unwrap().unwrap();
        let err = enc_b
            .consume_buffer(OutputBufferFrame {
                buffer: buf_a,
                width: w,
                height: h,
                format: PixelFormat::Yuv420p,
                pts_us: Some(0),
            })
            .unwrap_err();
        assert!(err.to_string().contains("pool or layout"));
        drop(enc_a);
        drop(enc_b);
    }
}
