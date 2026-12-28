//! Single-segment FFmpeg video decoder: file or live stream → YUV420P or native GPU frames.
//!
//! Wraps one FFmpeg demuxer + codec context with hardware acceleration
//! (CUDA/NVDEC, VA-API, D3D11VA, VideoToolbox), fixed colour-range/colourimetry
//! validation, keyframe/index inspection, and a single [`VideoDecoder::seek_pts`]
//! primitive. Multi-segment chaining and two-tier frame seeking live in
//! `crate::file_source`.

extern crate ffmpeg_next as ffmpeg;

pub mod catalog;
mod hw_frame;
pub(crate) mod packet;
mod probe;
#[cfg(all(target_os = "linux", feature = "gpu"))]
mod vaapi;
#[cfg(all(target_os = "macos", feature = "gpu"))]
mod vt_async;

pub(crate) use catalog::DecodeResourcePolicy;
pub use catalog::{ALL_DECODE_PATHS, CameraTopology, DecodePathSpec, Platform};
#[cfg(all(target_os = "windows", feature = "gpu"))]
pub use hw_frame::D3d11Frame;
#[cfg(all(target_os = "linux", feature = "gpu"))]
pub use hw_frame::VaapiFrame;
#[cfg(all(target_os = "macos", feature = "gpu"))]
pub use hw_frame::VtFrame;
#[cfg(all(feature = "gpu", target_os = "windows"))]
pub(crate) use hw_frame::create_shared_d3d11_hw_device_for_gpu;
#[cfg(all(feature = "gpu", target_os = "windows"))]
use hw_frame::retained_d3d11_device_from_ref;
#[cfg(feature = "gpu")]
pub use hw_frame::{GpuFrame, HwFrame};
pub(crate) use hw_frame::{HwDecodeTarget, create_shared_hw_device_for_backend};
pub use hw_frame::{SharedHwDevice, create_shared_hw_device};
use hw_frame::{attach_shared_hw_device, is_hw_frame, raw_i32_to_pix_fmt, try_hwaccel};

#[cfg(any(feature = "gpu", test))]
pub(crate) use probe::probe_first_packet_is_irap;
pub(in crate::ffmpeg) use probe::{
    ExactIndexCheck, check_indexed_cfr, context_first_packet_is_irap, packet_nal_format,
    packet_starts_with_irap, stream_rotation,
};
pub(crate) use probe::{
    RecordingMetadata, compare_rates, exact_frame_count, indexed_visible_frame_count,
    probe_recording, rates_within_1ppm, stream_frame_rate,
};
use probe::{
    is_plausible_rate, probe_hdr_frame_side_data, recording_metadata_from_context, stream_color,
};

use ffmpeg::Rescale;
use ffmpeg::ffi;
use ffmpeg::format::{Pixel, input};
use ffmpeg::media::Type;
use ffmpeg::software::scaling::{context::Context as ScalingContext, flag::Flags as ScalingFlags};
use ffmpeg::util::frame::video::Video as VideoFrame;
use reco_core::profile_scope;
use std::path::Path;
use std::ptr;
use std::sync::Arc;
#[cfg(target_os = "windows")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Lock-free cumulative upstream decode, transfer, and conversion counters shared across camera workers.
#[derive(Debug, Default)]
pub(crate) struct DecodeCounters {
    frames_decoded: AtomicU64,
    decode_ns: AtomicU64,
    hw_transfer_ns: AtomicU64,
    convert_ns: AtomicU64,
}

impl DecodeCounters {
    #[inline]
    fn add_frame_decoded(&self) {
        self.frames_decoded.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn add_decode(&self, d: Duration) {
        let ns = d.as_nanos().min(u64::MAX as u128) as u64;
        self.decode_ns.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    fn add_hw_transfer(&self, d: Duration) {
        let ns = d.as_nanos().min(u64::MAX as u128) as u64;
        self.hw_transfer_ns.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    fn add_convert(&self, d: Duration) {
        let ns = d.as_nanos().min(u64::MAX as u128) as u64;
        self.convert_ns.fetch_add(ns, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> reco_core::telemetry::UpstreamDecodeStats {
        reco_core::telemetry::UpstreamDecodeStats {
            frames_decoded: self.frames_decoded.load(Ordering::Relaxed),
            decode_ms: self.decode_ns.load(Ordering::Relaxed) as f64 / 1e6,
            hw_transfer_ms: self.hw_transfer_ns.load(Ordering::Relaxed) as f64 / 1e6,
            convert_ms: self.convert_ns.load(Ordering::Relaxed) as f64 / 1e6,
        }
    }
}

/// Re-export the canonical YUV frame type from reco-core.
pub use reco_core::source::Yuv420pFrame;

/// Errors from the video decoder (`Clone + Send + Sync` for worker channels).
#[derive(Debug, Clone, Error)]
pub enum DecodeError {
    /// FFmpeg error (stringified at the `From` boundary because `ffmpeg::Error` is not `Clone`).
    #[error("FFmpeg: {0}")]
    Ffmpeg(String),

    /// The underlying input stream does not support random seeking (pipe, FIFO, GVFS/FUSE).
    #[error("stream is not seekable: {0}")]
    NonSeekable(String),

    /// No video stream found in the file.
    #[error("no video stream found")]
    NoVideoStream,

    /// A live decoder produced an image without presentation time.
    #[error("live input frame has no presentation timestamp")]
    MissingTimestamp,

    /// Video has odd width or height, incompatible with YUV420P.
    #[error("odd dimensions {width}x{height}: YUV420P requires even width and height")]
    OddDimensions {
        /// Frame width in pixels.
        width: u32,
        /// Frame height in pixels.
        height: u32,
    },

    /// Pixel format conversion or invariant violation.
    #[error("format conversion: {0}")]
    ConversionError(String),

    /// A hardware-only accessor was called on another backend.
    #[error("decoder backend mismatch: expected {expected}, got {actual}")]
    BackendMismatch {
        /// Required backend or hardware capability.
        expected: &'static str,
        /// Active backend.
        actual: DecodeBackend,
    },

    /// A decoder returned a frame with incompatible residency.
    #[error("unexpected decoded frame format: expected {expected:?}, got {actual:?}")]
    UnexpectedFrameFormat {
        /// Required hardware pixel format.
        expected: Pixel,
        /// Received pixel format.
        actual: Pixel,
    },
}

impl DecodeError {
    /// Whether this error indicates that random seeking is unsupported (`ESPIPE`, `EOPNOTSUPP`, `ENOSYS`).
    pub fn is_non_seekable(&self) -> bool {
        matches!(self, Self::NonSeekable(_))
    }
}

impl From<ffmpeg::Error> for DecodeError {
    fn from(e: ffmpeg::Error) -> Self {
        Self::Ffmpeg(e.to_string())
    }
}

/// Outcome of a single packet-decode step on an external [`packet::SharedPacket`] decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PacketStep {
    /// A decoded frame is now ready in `self.decoded_frame`.
    Frame,
    /// One packet or EOF flush was submitted; caller should step again.
    NeedMore,
    /// Current segment drained completely after EOF.
    SegmentEof,
}

/// Next input supplied to [`VideoDecoder::step_packet_decode`].
pub(crate) enum PacketInput {
    /// Submit this compressed packet to the decoder.
    Packet(packet::SharedPacket),
    /// Real segment end-of-stream: send EOF to drain buffered pictures.
    Eof,
    /// Cooperative pause (cancellation or budget yield) without sending EOF.
    Yield,
}

/// Whether an FFmpeg seek/read error indicates a non-seekable I/O context
/// (`ESPIPE`, `EOPNOTSUPP`, `ENOTSUP`, `ENOSYS`, or `EOF` when `pb_seekable == false`).
pub(crate) fn is_non_seekable_seek_error(error: ffmpeg::Error, pb_seekable: bool) -> bool {
    match error {
        ffmpeg::Error::Other { errno } => {
            errno == ffmpeg::error::ESPIPE
                || errno == ffmpeg::error::EOPNOTSUPP
                || errno == ffmpeg::error::ENOTSUP
                || errno == ffmpeg::error::ENOSYS
        }
        ffmpeg::Error::Eof => !pb_seekable,
        _ => false,
    }
}

/// Whether FFmpeg's `AVIOContext` on `input` advertises normal or time-based seeking.
pub(crate) fn is_input_seekable(input: &ffmpeg::format::context::Input) -> bool {
    // SAFETY: `input` is a live AVFormatContext owned by the caller.
    unsafe {
        let pb = (*input.as_ptr()).pb;
        !pb.is_null()
            && ((*pb).seekable & (ffi::AVIO_SEEKABLE_NORMAL | ffi::AVIO_SEEKABLE_TIME)) != 0
    }
}

/// Read any negative sticky I/O error latched on FFmpeg's `AVIOContext` (ignoring `AVERROR_EOF`).
pub(crate) fn avio_error(input: &ffmpeg::format::context::Input) -> Option<ffmpeg::Error> {
    // SAFETY: `input` is a live AVFormatContext owned by the caller.
    let code = unsafe {
        let pb = (*input.as_ptr()).pb;
        if pb.is_null() { 0 } else { (*pb).error }
    };
    (code < 0 && code != ffi::AVERROR_EOF).then(|| ffmpeg::Error::from(code))
}

/// Active decode backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeBackend {
    /// Software decode (libavcodec).
    Software,
    /// NVIDIA NVDEC via CUDA.
    Cuda,
    /// VA-API (Intel/AMD on Linux).
    Vaapi,
    /// Apple VideoToolbox (macOS).
    VideoToolbox,
    /// D3D11VA (Windows - AMD/Intel/NVIDIA).
    D3d11va,
}

impl DecodeBackend {
    /// Human-readable display label for this decode backend.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Software => "software",
            Self::Cuda => "NVDEC (CUDA)",
            Self::Vaapi => "VA-API",
            Self::VideoToolbox => "VideoToolbox",
            Self::D3d11va => "D3D11VA",
        }
    }
}

impl std::fmt::Display for DecodeBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

fn decoder_threading(backend: DecodeBackend, live: bool) -> ffmpeg::threading::Config {
    let mut config = ffmpeg::threading::Config::kind(if live {
        ffmpeg::threading::Type::Slice
    } else {
        ffmpeg::threading::Type::Frame
    });
    config.count = DecodeResourcePolicy::for_backend(backend).thread_count;
    config
}

struct OwnedHwDeviceRef(*mut ffi::AVBufferRef);

impl OwnedHwDeviceRef {
    fn as_ptr(&self) -> *mut ffi::AVBufferRef {
        self.0
    }
}

impl Drop for OwnedHwDeviceRef {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is an owned refcounted `AVBufferRef` released once on drop.
            unsafe { ffi::av_buffer_unref(&mut self.0) };
        }
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct PostSeekPackets {
    seen_any: bool,
    in_initial_gop: bool,
    pub(crate) first_dts: Option<i64>,
    pub(crate) first_pts: Option<i64>,
    pub(crate) leading_packets: u64,
    pub(crate) saw_after_kf: bool,
    pub(crate) saw_missing_pts: bool,
    pub(crate) saw_discard: bool,
}

impl PostSeekPackets {
    fn record(&mut self, packet: &ffmpeg::Packet) {
        use ffmpeg::packet::Ref as _;
        let (pkt_dts, pkt_pts) = (packet.dts(), packet.pts());
        // SAFETY: `packet` is a live AVPacket owned by the caller.
        if unsafe { ((*packet.as_ptr()).flags & ffi::AV_PKT_FLAG_DISCARD) != 0 } {
            self.saw_discard = true;
        }
        if !self.seen_any {
            self.seen_any = true;
            self.in_initial_gop = true;
            self.first_dts = pkt_dts;
            self.first_pts = pkt_pts;
            self.saw_missing_pts = pkt_pts.is_none();
            return;
        }
        if packet.is_key() {
            self.in_initial_gop = false;
            self.saw_after_kf = true;
        }
        if self.in_initial_gop {
            match (self.first_pts, pkt_pts) {
                (Some(kf), Some(pts)) if pts < kf => {
                    self.leading_packets = self.leading_packets.saturating_add(1);
                }
                (Some(kf), Some(pts)) if pts > kf => self.saw_after_kf = true,
                (_, None) => self.saw_missing_pts = true,
                _ => {}
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct StreamTiming {
    pub(crate) rate: ffmpeg::Rational,
    pub(crate) start_pts: i64,
    pub(crate) frame_ticks: i64,
}

/// Single-segment video decoder producing YUV420P or hardware-resident frames.
///
/// # Example
///
/// ```rust,no_run
/// use reco_io::ffmpeg::decoder::VideoDecoder;
/// use std::path::Path;
///
/// let mut decoder = VideoDecoder::open(Path::new("video.mp4")).unwrap();
/// while let Some(frame) = decoder.next_frame().unwrap() {
///     println!("Frame: {}x{} @ {}us", frame.width, frame.height, frame.timestamp_us);
/// }
/// ```
pub struct VideoDecoder {
    // Frame buffers and codec context drop BEFORE `hw_device_ref` so FFmpeg releases
    // hardware surfaces before unref'ing the parent AVHWDeviceContext.
    decoded_frame: VideoFrame,
    sw_frame: VideoFrame,
    converted_frame: VideoFrame,
    #[cfg(all(target_os = "macos", feature = "gpu"))]
    vt_async: Option<vt_async::VtAsyncDecoder>,
    decoder: ffmpeg::decoder::Video,
    scaler: Option<ScalingContext>,
    input: Option<ffmpeg::format::context::Input>,
    video_stream_index: usize,
    time_base: ffmpeg::Rational,
    eof_sent: bool,
    // Replay video packets consumed by HDR and initial keyframe checks.
    probe_packets: std::collections::VecDeque<ffmpeg::Packet>,
    post_seek: PostSeekPackets,
    backend: DecodeBackend,
    #[cfg_attr(not(feature = "profiling"), allow(dead_code))]
    codec_label: &'static str,
    #[cfg(target_os = "windows")]
    pending_hw_init: Option<Arc<Mutex<()>>>,
    width: u32,
    height: u32,
    rotation: i32,
    is_10bit: bool,
    is_full_range: bool,
    color_metadata: super::ColorMetadata,
    color_metadata_frozen: bool,
    last_frame_color: Option<super::ColorMetadata>,
    require_timestamps: bool,
    seekable: bool,
    non_seekable_logged: bool,
    live_audio: Option<super::live_audio::LiveAudio>,
    y_buf: Vec<u8>,
    u_buf: Vec<u8>,
    v_buf: Vec<u8>,
    yuv420p_pool: Vec<Arc<reco_core::source::Yuv420pData>>,
    nv12_pool: Vec<Arc<reco_core::source::Nv12Data>>,
    p010_pool: Vec<Arc<reco_core::source::P010Data>>,
    counters: Option<Arc<DecodeCounters>>,
    hw_device_ref: OwnedHwDeviceRef,
}

// SAFETY: FFmpeg contexts are exclusively owned. VideoToolbox callbacks
// only access stable, thread-safe senders owned until session invalidation.
unsafe impl Send for VideoDecoder {}

impl ffmpeg::packet::Ref for packet::SharedPacket {
    fn as_ptr(&self) -> *const ffi::AVPacket {
        self.as_ptr()
    }
}

/// Reason why native hardware file probing could not deliver GPU frames.
#[cfg(feature = "gpu")]
#[derive(Debug, Clone)]
pub(crate) enum NativeProbeError {
    /// Hardware decode itself failed to decode frame 0 (e.g. bitstream exceeds HW limits);
    /// callers should fall back to software decode rather than host-transfer HW decode.
    HwDecodeFailed(String),
    /// Hardware decode succeeded or codec is software-only, but zero-copy interop is unavailable.
    InteropUnavailable(String),
}

#[cfg(feature = "gpu")]
impl NativeProbeError {
    pub(crate) fn into_message(self) -> String {
        match self {
            Self::HwDecodeFailed(msg) | Self::InteropUnavailable(msg) => msg,
        }
    }

    pub(crate) fn is_hw_decode_failed(&self) -> bool {
        matches!(self, Self::HwDecodeFailed(_))
    }
}

impl VideoDecoder {
    /// Open a video file with automatic hardware decode (falling back to software).
    ///
    /// Set `RECO_NO_HWACCEL=1` to force software decode.
    pub fn open(path: &Path) -> Result<Self, DecodeError> {
        Self::open_with_options(path, None, false, HwDecodeTarget::default())
    }

    /// Open a video file with software decode forced (never touches a GPU).
    pub fn open_software(path: &Path) -> Result<Self, DecodeError> {
        Self::open_with_options(path, None, true, HwDecodeTarget::default())
    }

    /// Open a video file attached to a pre-created shared hardware device (e.g. D3D11VA).
    pub fn open_with_shared_device(
        path: &Path,
        shared: &SharedHwDevice,
    ) -> Result<Self, DecodeError> {
        Self::open_with_options(path, Some(shared), false, HwDecodeTarget::default())
    }

    pub(crate) fn open_with_options(
        path: &Path,
        shared: Option<&SharedHwDevice>,
        force_software: bool,
        hw_target: HwDecodeTarget,
    ) -> Result<Self, DecodeError> {
        crate::init();
        let ictx = input(path)?;
        let mut dec = Self::from_input_context(ictx, shared, force_software, false, hw_target)?;
        if dec.is_seekable() && dec.color_metadata.needs_hdr_sei_probe() {
            let hdr = probe_hdr_frame_side_data(
                dec.input.as_mut().ok_or(DecodeError::NoVideoStream)?,
                dec.video_stream_index,
                &mut dec.probe_packets,
            );
            dec.color_metadata.hdr_static = dec.color_metadata.hdr_static.or(hdr);
            dec.color_metadata = dec.color_metadata.normalized();
        }
        Ok(dec)
    }

    pub(crate) fn from_live_input(
        input: ffmpeg::format::context::Input,
        software: bool,
        audio: Option<super::live_audio::LiveAudio>,
    ) -> Result<Self, DecodeError> {
        let mut dec =
            Self::from_input_context(input, None, software, true, HwDecodeTarget::default())?;
        dec.live_audio = audio;
        Ok(dec)
    }

    pub(crate) fn open_from_segment_config(
        config: &packet::SegmentCodecConfig,
        shared_device: Option<&SharedHwDevice>,
        force_software: bool,
        slice_threading: bool,
        hw_target: HwDecodeTarget,
    ) -> Result<Self, DecodeError> {
        crate::init();
        let context = config.create_codec_context()?;
        Self::from_codec_context(
            None,
            0,
            context,
            config.time_base,
            config.rotation,
            config.is_10bit,
            config.is_full_range,
            config.color_metadata,
            config.seekable,
            shared_device,
            force_software,
            false,
            slice_threading,
            true,
            hw_target,
        )
    }

    fn from_input_context(
        ictx: ffmpeg::format::context::Input,
        shared_device: Option<&SharedHwDevice>,
        force_software: bool,
        live: bool,
        hw_target: HwDecodeTarget,
    ) -> Result<Self, DecodeError> {
        let stream = ictx
            .streams()
            .best(Type::Video)
            .ok_or(DecodeError::NoVideoStream)?;
        let video_stream_index = stream.index();
        let time_base = stream.time_base();
        let context = ffmpeg::codec::context::Context::from_parameters(stream.parameters())?;
        let rotation = stream_rotation(&stream);
        let is_10bit = {
            // SAFETY: `stream.parameters()` owns a live `AVCodecParameters`.
            let fmt_i32 = unsafe { (*stream.parameters().as_ptr()).format };
            let pix_fmt = raw_i32_to_pix_fmt(fmt_i32);
            // SAFETY: `av_pix_fmt_desc_get` accepts any AVPixelFormat and returns NULL if unknown.
            if unsafe { ffi::av_pix_fmt_desc_get(pix_fmt).is_null() } {
                false
            } else {
                matches!(
                    Pixel::from(pix_fmt),
                    Pixel::YUV420P10LE | Pixel::YUV420P10BE | Pixel::P010LE | Pixel::P010BE
                )
            }
        };
        let (is_full_range, color_metadata) = stream_color(&stream);
        let seekable = is_input_seekable(&ictx);
        Self::from_codec_context(
            Some(ictx),
            video_stream_index,
            context,
            time_base,
            rotation,
            is_10bit,
            is_full_range,
            color_metadata,
            seekable,
            shared_device,
            force_software,
            live,
            false,
            false,
            hw_target,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_codec_context(
        input: Option<ffmpeg::format::context::Input>,
        video_stream_index: usize,
        mut context: ffmpeg::codec::context::Context,
        time_base: ffmpeg::Rational,
        rotation: i32,
        is_10bit: bool,
        is_full_range: bool,
        color_metadata: super::ColorMetadata,
        seekable: bool,
        shared_device: Option<&SharedHwDevice>,
        force_software: bool,
        live: bool,
        slice_threading: bool,
        packet_ring: bool,
        hw_target: HwDecodeTarget,
    ) -> Result<Self, DecodeError> {
        let (backend, raw_device_ref) =
            if force_software || std::env::var("RECO_NO_HWACCEL").is_ok() {
                (DecodeBackend::Software, ptr::null_mut())
            } else if let Some(shared) = shared_device {
                attach_shared_hw_device(&mut context, shared)?
            } else {
                try_hwaccel(&mut context, hw_target)
            };
        let hw_device_ref = OwnedHwDeviceRef(raw_device_ref);

        let policy = DecodeResourcePolicy::for_backend(backend);
        context.set_threading(decoder_threading(backend, live || slice_threading));
        let extra_hw_frames = if packet_ring {
            policy.packet_ring_extra_hw_frames()
        } else {
            policy.extra_hw_frames
        };
        if extra_hw_frames > 0 {
            // Reserve extra hardware surfaces for frames retained in the decode
            // queue and async GPU handoff (DMA-BUF / D3D11VA in-flight copies).
            // SAFETY: `context` owns a live `AVCodecContext` before `avcodec_open2`.
            unsafe { (*context.as_mut_ptr()).extra_hw_frames = extra_hw_frames };
        }
        let decoder = context.decoder().video()?;
        let codec_label = codec_span_label(decoder.id());
        let (width, height) = (decoder.width(), decoder.height());

        if live
            && (width > reco_core::calibration::MAX_DIM || height > reco_core::calibration::MAX_DIM)
        {
            return Err(DecodeError::ConversionError(format!(
                "invalid live input dimensions {width}x{height}"
            )));
        }
        if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(DecodeError::OddDimensions { width, height });
        }

        let y_size = width as usize * height as usize;
        let uv_size = (width as usize / 2) * (height as usize / 2);

        log::debug!(
            "Decoder: {width}x{height} {:?}, time_base={}/{}, backend={backend}",
            decoder.format(),
            time_base.0,
            time_base.1,
        );

        Ok(Self {
            decoded_frame: VideoFrame::empty(),
            sw_frame: VideoFrame::empty(),
            converted_frame: VideoFrame::empty(),
            #[cfg(all(target_os = "macos", feature = "gpu"))]
            vt_async: vt_async::VtAsyncDecoder::try_open(
                &decoder,
                backend,
                force_software,
                live,
                is_10bit,
                is_full_range,
            ),
            decoder,
            scaler: None,
            input,
            video_stream_index,
            time_base,
            eof_sent: false,
            probe_packets: Default::default(),
            post_seek: PostSeekPackets::default(),
            backend,
            codec_label,
            #[cfg(target_os = "windows")]
            pending_hw_init: (backend == DecodeBackend::D3d11va)
                .then(|| shared_device.map(|s| Arc::clone(&s.decoder_init)))
                .flatten(),
            width,
            height,
            rotation,
            is_10bit,
            is_full_range,
            color_metadata,
            color_metadata_frozen: !live,
            last_frame_color: None,
            require_timestamps: live,
            seekable,
            non_seekable_logged: false,
            live_audio: None,
            y_buf: Vec::with_capacity(y_size),
            u_buf: Vec::with_capacity(uv_size),
            v_buf: Vec::with_capacity(uv_size),
            yuv420p_pool: Vec::new(),
            nv12_pool: Vec::new(),
            p010_pool: Vec::new(),
            counters: None,
            hw_device_ref,
        })
    }

    /// Active decode backend.
    pub fn backend(&self) -> DecodeBackend {
        self.backend
    }

    /// Canonical lowercase FFmpeg video codec name (e.g. `"hevc"`, `"h264"`, `"av1"`),
    /// or `None` if the stream codec is unset or unknown.
    pub(crate) fn codec_name(&self) -> Option<&'static str> {
        let id = self.decoder.id();
        if id == ffmpeg::codec::Id::None {
            return None;
        }
        let name = id.name().trim();
        (!name.is_empty() && name != "none" && name != "unknown_codec").then_some(name)
    }

    /// Frame width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether the stream uses a 10-bit 4:2:0 pixel format (`YUV420P10` or `P010`).
    pub fn is_10bit(&self) -> bool {
        self.is_10bit
    }

    /// Whether host-memory 8-bit extraction should deliver NV12 directly without swscale.
    ///
    /// Hardware decoders (CUDA/NVDEC, VA-API, D3D11VA, VideoToolbox) transfer 8-bit
    /// frames to host as `NV12`; software decoders emit `YUV420P`/`YUVJ420P` unless the
    /// underlying stream is already `NV12`.
    pub(crate) fn prefers_host_nv12(&self) -> bool {
        !self.is_10bit
            && (self.backend != DecodeBackend::Software || self.decoder.format() == Pixel::NV12)
    }

    /// GPU pixel format (`P010` for 10-bit sources, `Nv12` for 8-bit).
    #[cfg(feature = "gpu")]
    pub fn pixel_format(&self) -> reco_core::render::renderer::GpuPixelFormat {
        if self.is_10bit {
            reco_core::render::renderer::GpuPixelFormat::P010
        } else {
            reco_core::render::renderer::GpuPixelFormat::Nv12
        }
    }

    /// Whether the source uses full-range YUV (0-255) rather than limited range (16-235).
    pub fn is_full_range(&self) -> bool {
        self.is_full_range
    }

    /// Source colourimetry metadata from stream headers.
    pub fn color_metadata(&self) -> super::ColorMetadata {
        self.color_metadata
    }

    /// Rotation from stream metadata (0, 90, 180, 270 degrees).
    pub fn rotation(&self) -> i32 {
        self.rotation
    }

    /// Resolve the frame rate from FFmpeg metadata and in-memory index entries,
    /// without reopening the input or reading or decoding packets. Prefer the
    /// stream average, then codec timing, then the guessed base rate. Discard
    /// averages that exceed the available duration or stem solely from rounding
    /// of CFR index timestamps. For Matroska streams without a declared frame
    /// count, prefer lower codec timing over a clock above 210 Hz or a
    /// truncated millisecond frame duration. A bare clock of at least 500 Hz
    /// or missing timing yields `None`.
    pub fn frame_rate(&self) -> Option<ffmpeg::Rational> {
        let codec_rate = self.decoder.frame_rate();
        let rate = match self
            .input
            .as_ref()
            .and_then(|ictx| ictx.stream(self.video_stream_index).map(|s| (ictx, s)))
        {
            Some((ictx, stream)) => stream_frame_rate(ictx, &stream, codec_rate),
            None => codec_rate.filter(is_plausible_rate),
        }?;
        if !codec_rate.as_ref().is_some_and(is_plausible_rate) {
            log::debug!(
                "Bitstream carries no VUI timing; using container rate {}/{}",
                rate.0,
                rate.1
            );
        }
        Some(rate)
    }

    /// Frame rate as frames per second, or `None` if unavailable.
    pub fn fps(&self) -> Option<f64> {
        self.frame_rate().map(|r| r.0 as f64 / r.1 as f64)
    }

    /// Video duration in seconds, or `None` if unknown.
    pub fn duration_secs(&self) -> Option<f64> {
        let dur = self.input.as_ref()?.duration();
        (dur > 0).then(|| dur as f64 / f64::from(ffi::AV_TIME_BASE))
    }

    /// Whether the active input stream supports random seeking.
    pub fn is_seekable(&self) -> bool {
        self.seekable && self.input.as_ref().is_some_and(is_input_seekable)
    }

    pub(crate) fn shared_hw_device(&self) -> Option<SharedHwDevice> {
        SharedHwDevice::from_device_ref(self.hw_device_ref.as_ptr(), self.backend)
    }

    #[cfg(all(feature = "gpu", target_os = "windows"))]
    pub(crate) fn d3d11_adapter_luid(&self) -> Option<reco_interop::gpu::AdapterLuid> {
        if self.backend != DecodeBackend::D3d11va {
            return None;
        }
        retained_d3d11_device_from_ref(self.hw_device_ref.as_ptr())?
            .adapter_luid()
            .ok()
    }

    pub(crate) fn set_fixed_color(&mut self, full_range: bool, color: super::ColorMetadata) {
        self.is_full_range = full_range;
        self.color_metadata = color;
        self.color_metadata_frozen = true;
    }

    pub(crate) fn set_counters(&mut self, counters: Arc<DecodeCounters>) {
        self.counters = Some(counters);
    }

    pub(crate) fn recording_metadata(&mut self) -> Result<RecordingMetadata, DecodeError> {
        let input = self.input.as_mut().ok_or(DecodeError::NoVideoStream)?;
        let mut meta = recording_metadata_from_context(input, self.decoder.frame_rate())?;
        if meta.exact_frames.is_some()
            && !probe::context_first_packet_is_irap(
                input,
                self.video_stream_index,
                &mut self.probe_packets,
            )
        {
            meta.exact_frames = None;
        }
        meta.color = meta.color.or(self.color_metadata);
        Ok(meta)
    }

    fn mark_non_seekable(&mut self, reason: &str) {
        self.seekable = false;
        if !self.non_seekable_logged {
            self.non_seekable_logged = true;
            log::warn!("Input stream is not seekable ({reason})");
        }
    }

    fn pts_to_us(&self, raw_pts: i64) -> Result<i64, DecodeError> {
        if self.time_base.0 <= 0 || self.time_base.1 <= 0 {
            return Err(DecodeError::ConversionError(
                "invalid stream time base".into(),
            ));
        }
        if raw_pts == ffi::AV_NOPTS_VALUE {
            return if self.require_timestamps {
                Err(DecodeError::MissingTimestamp)
            } else {
                Ok(0)
            };
        }
        let ts = raw_pts.rescale_with(
            self.time_base,
            ffmpeg::util::mathematics::rescale::TIME_BASE,
            ffmpeg::Rounding::Zero,
        );
        if ts == i64::MIN {
            return Err(DecodeError::ConversionError(
                "decoded timestamp is outside the microsecond range".into(),
            ));
        }
        Ok(ts)
    }

    /// Convert a timestamp in seconds to stream `time_base` ticks for [`Self::seek_pts`].
    pub(crate) fn pts_for_secs(&self, secs: f64) -> Result<i64, DecodeError> {
        if !secs.is_finite() || self.time_base.0 <= 0 || self.time_base.1 <= 0 {
            return Err(DecodeError::ConversionError(
                "seek timestamp or stream time base is invalid".into(),
            ));
        }
        let ticks = (secs * f64::from(self.time_base.1) / f64::from(self.time_base.0)).round();
        if !ticks.is_finite() || ticks <= i64::MIN as f64 || ticks >= i64::MAX as f64 {
            return Err(DecodeError::ConversionError(
                "seek timestamp is outside the stream range".into(),
            ));
        }
        Ok(ticks as i64)
    }

    /// Seek backward to the nearest keyframe at or before `pts` (in stream `time_base` ticks)
    /// and flush decoder state.
    ///
    /// Returns [`DecodeError::NonSeekable`] when the underlying I/O context does not support
    /// random seeks (`ESPIPE`, `EOPNOTSUPP`, `ENOTSUP`, `ENOSYS`).
    pub fn seek_pts(&mut self, pts: i64) -> Result<(), DecodeError> {
        let Some(input) = self.input.as_mut() else {
            return Err(DecodeError::NonSeekable(
                "packet-fed decoder does not own a seekable I/O context".into(),
            ));
        };
        let pb_seekable = is_input_seekable(input);
        if !self.seekable || !pb_seekable {
            self.mark_non_seekable("I/O context is not seekable");
            return Err(DecodeError::NonSeekable(
                "underlying I/O context is not seekable".into(),
            ));
        }
        // SAFETY: `input` is live and `self.video_stream_index` belongs to it.
        let ret = unsafe {
            ffi::av_seek_frame(
                input.as_mut_ptr(),
                self.video_stream_index as i32,
                pts,
                ffi::AVSEEK_FLAG_BACKWARD,
            )
        };
        if ret < 0 {
            let err = ffmpeg::Error::from(ret);
            if is_non_seekable_seek_error(err, pb_seekable) {
                let msg = err.to_string();
                self.mark_non_seekable(&msg);
                return Err(DecodeError::NonSeekable(msg));
            }
            return Err(err.into());
        }
        self.flush_decoder();
        Ok(())
    }

    /// Flush buffered decoder frames and post-seek tracking state before resuming at a keyframe.
    pub(crate) fn flush_decoder(&mut self) {
        #[cfg(all(target_os = "macos", feature = "gpu"))]
        if let Some(vt) = &mut self.vt_async {
            vt.flush(&mut self.decoded_frame);
        }
        // SAFETY: `decoded_frame` is a valid FFmpeg AVFrame; unref unconditionally so
        // `decoded_pts()` resets to `None` and any retained HW surface is released even
        // when `vt_async` is inactive.
        unsafe { ffi::av_frame_unref(self.decoded_frame.as_mut_ptr()) };
        self.decoder.flush();
        self.eof_sent = false;
        self.probe_packets.clear();
        self.post_seek = PostSeekPackets::default();
        self.last_frame_color = None;
    }

    pub(crate) fn stream_timing(&self) -> Option<StreamTiming> {
        let stream = self.input.as_ref()?.stream(self.video_stream_index)?;
        let rate = self.frame_rate()?;
        if rate.0 <= 0 || rate.1 <= 0 || self.time_base.0 <= 0 || self.time_base.1 <= 0 {
            return None;
        }
        let start_pts = stream.start_time();
        if start_pts == ffi::AV_NOPTS_VALUE {
            return None;
        }
        let ticks_per_frame = f64::from(rate.invert()) / f64::from(self.time_base);
        if !ticks_per_frame.is_finite() || ticks_per_frame < 1.0 {
            return None;
        }
        let frame_ticks = 1_i64.rescale(rate.invert(), self.time_base);
        (frame_ticks != i64::MIN).then_some(StreamTiming {
            rate,
            start_pts,
            frame_ticks: frame_ticks.max(1),
        })
    }

    pub(crate) fn frame_pts_for_timing(&self, frame: u64, timing: StreamTiming) -> Option<i64> {
        let offset = i64::try_from(frame)
            .ok()?
            .rescale(timing.rate.invert(), self.time_base);
        if offset == i64::MIN {
            return None;
        }
        timing
            .start_pts
            .checked_add(offset)
            .filter(|&pts| pts != ffi::AV_NOPTS_VALUE)
    }

    pub(crate) fn full_frame_index_count(&self) -> Option<u64> {
        let input = self.input.as_ref()?;
        let stream = input.stream(self.video_stream_index)?;
        probe::exact_frame_count(input, &stream)
    }

    fn stream_index_entry(&self, idx: i32) -> Option<(i64, bool)> {
        let stream = self.input.as_ref()?.stream(self.video_stream_index)?;
        // SAFETY: `stream` borrows a live `AVStream` owned by `self.input`.
        unsafe {
            let st_ptr = stream.as_ptr().cast_mut();
            if st_ptr.is_null() || idx < 0 || idx >= ffi::avformat_index_get_entries_count(st_ptr) {
                return None;
            }
            let entry = ffi::avformat_index_get_entry(st_ptr, idx).as_ref()?;
            (entry.timestamp != ffi::AV_NOPTS_VALUE).then_some((
                entry.timestamp,
                (entry.flags() & ffi::AVINDEX_KEYFRAME) != 0,
            ))
        }
    }

    pub(crate) fn index_keyframe_at_or_before(&self, frame: u64) -> Option<(u64, i64)> {
        let frame_idx = i32::try_from(frame).ok()?;
        for idx in (0..=frame_idx).rev() {
            let (ts, is_kf) = self.stream_index_entry(idx)?;
            if is_kf {
                return Some((idx as u64, ts));
            }
        }
        None
    }

    pub(crate) fn index_find_keyframe_dts(&self, dts: i64, hint_max: u64) -> Option<u64> {
        if dts == ffi::AV_NOPTS_VALUE {
            return None;
        }
        let hint_idx = i32::try_from(hint_max).ok()?;
        for idx in (0..=hint_idx).rev() {
            let (ts, is_kf) = self.stream_index_entry(idx)?;
            if ts == dts && is_kf {
                return Some(idx as u64);
            }
            if ts < dts {
                return None;
            }
        }
        None
    }

    pub(crate) fn post_seek_packets(&self) -> PostSeekPackets {
        self.post_seek
    }

    pub(crate) fn feed_leading_packets(&mut self) -> Result<bool, DecodeError> {
        #[cfg(all(target_os = "macos", feature = "gpu"))]
        if self.vt_async.is_some() {
            // Async decode already read past the reorder window. If still
            // ambiguous, use the caller's sequential fallback instead of overfeeding.
            return Ok(self.post_seek.saw_after_kf || self.eof_sent);
        }
        const MAX_EXTRA_PACKETS: usize = 32;
        if self.post_seek.first_pts.is_none() {
            return Ok(false);
        }
        let Some(input) = self.input.as_mut() else {
            return Ok(false);
        };
        let mut fed = 0usize;
        while !self.post_seek.saw_after_kf && !self.eof_sent {
            if fed >= MAX_EXTRA_PACKETS {
                return Ok(false);
            }
            let mut packet = ffmpeg::Packet::empty();
            match packet.read(input) {
                Ok(()) if packet.stream() == self.video_stream_index => {
                    self.post_seek.record(&packet);
                    match self.decoder.send_packet(&packet) {
                        Ok(()) => fed += 1,
                        Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                            return Ok(false);
                        }
                        Err(err) => return Err(err.into()),
                    }
                }
                Ok(()) => continue,
                Err(ffmpeg::Error::Eof) => match self.decoder.send_eof() {
                    Ok(()) => {
                        self.eof_sent = true;
                        break;
                    }
                    Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                        return Ok(false);
                    }
                    Err(err) => return Err(err.into()),
                },
                Err(err) => return Err(self.classify_read_error(err)),
            }
        }
        Ok(self.post_seek.saw_after_kf || self.eof_sent)
    }

    pub(crate) fn has_b_frames(&self) -> bool {
        // SAFETY: `self.decoder` owns a live `AVCodecContext`.
        let ctx_delay = unsafe { (*self.decoder.as_ptr()).has_b_frames > 0 };
        let stream_delay = self
            .input
            .as_ref()
            .and_then(|input| input.stream(self.video_stream_index))
            .is_some_and(|stream| {
                // SAFETY: `stream.parameters()` borrows live `AVCodecParameters`.
                unsafe { (*stream.parameters().as_ptr()).video_delay > 0 }
            });
        ctx_delay || stream_delay
    }

    pub(crate) fn validate_expected_layout(
        &self,
        expected_size: (u32, u32),
        expected_rotation: i32,
        expected_full_range: bool,
        expected_color: super::ColorMetadata,
        expected_is_10bit: bool,
    ) -> Result<(), DecodeError> {
        if (self.width, self.height) != expected_size {
            return Err(DecodeError::ConversionError(format!(
                "decoded dimensions changed from {}x{} to {}x{}",
                expected_size.0, expected_size.1, self.width, self.height
            )));
        }
        if self.rotation != expected_rotation {
            return Err(DecodeError::ConversionError(format!(
                "decoded rotation changed from {expected_rotation} to {}",
                self.rotation
            )));
        }
        if self.is_10bit != expected_is_10bit {
            return Err(DecodeError::ConversionError(
                "decoded bit depth changed; the source requires a fixed pixel format".into(),
            ));
        }
        if self.is_full_range != expected_full_range {
            return Err(DecodeError::ConversionError(
                "decoded color range changed; the source requires a fixed range".into(),
            ));
        }
        match expected_color.matches_description(self.color_metadata) {
            Ok(true) => Ok(()),
            Ok(false) => Err(DecodeError::ConversionError(format!(
                "decoded color metadata changed under a fixed source description (opening: {expected_color}; segment: {})",
                self.color_metadata
            ))),
            Err(reason) => Err(DecodeError::ConversionError(format!(
                "decoded color metadata changed under a fixed source description (opening: {expected_color}; segment: {}): {reason}",
                self.color_metadata
            ))),
        }
    }

    pub(crate) fn decoded_pts(&self) -> Option<i64> {
        self.decoded_frame.pts()
    }

    /// Verify a post-seek decoded picture landed on `expected_pts` with zero B-frame
    /// reorder delay (rejecting intra-refresh / gradual-recovery streams that suppress
    /// pictures after the seek packet even when `codecpar.video_delay == 0`).
    pub(crate) fn verify_closed_gop_landing(&self, expected_pts: Option<i64>) -> bool {
        expected_pts.is_some() && !self.has_b_frames() && self.decoded_pts() == expected_pts
    }

    /// Return `(initial_pool_size, per_surface_bytes)` from FFmpeg's live fixed-size
    /// `AVHWFramesContext` pool when initialized (`initial_pool_size > 0`), returning
    /// `None` for dynamic pools or software decoders so callers fall back to
    /// [`DecodeResourcePolicy::estimate_camera_working_set_bytes_for_surfaces`].
    #[cfg(feature = "gpu")]
    pub(crate) fn hw_frames_pool_info(&self) -> Option<(usize, usize)> {
        if self.backend == DecodeBackend::Software || !self.supports_hw_backend() {
            return None;
        }
        // SAFETY: `self.decoder` owns a live `AVCodecContext`.
        let ctx_ref = unsafe { (*self.decoder.as_ptr()).hw_frames_ctx };
        if ctx_ref.is_null() {
            return None;
        }
        // SAFETY: `hw_frames_ctx->data` points to an initialized `AVHWFramesContext`.
        let frames_ctx = unsafe { ((*ctx_ref).data as *const ffi::AVHWFramesContext).as_ref() }?;
        if frames_ctx.initial_pool_size <= 0 || frames_ctx.width <= 0 || frames_ctx.height <= 0 {
            return None;
        }
        let bps: u64 = match frames_ctx.sw_format {
            ffi::AVPixelFormat::AV_PIX_FMT_P010LE
            | ffi::AVPixelFormat::AV_PIX_FMT_P010BE
            | ffi::AVPixelFormat::AV_PIX_FMT_P016LE
            | ffi::AVPixelFormat::AV_PIX_FMT_P016BE
            | ffi::AVPixelFormat::AV_PIX_FMT_YUV420P10LE
            | ffi::AVPixelFormat::AV_PIX_FMT_YUV420P10BE => 2,
            ffi::AVPixelFormat::AV_PIX_FMT_NONE => {
                if self.is_10bit() {
                    2
                } else {
                    1
                }
            }
            _ => 1,
        };
        let surface_bytes = u64::from(frames_ctx.width as u32)
            .saturating_mul(u64::from(frames_ctx.height as u32))
            .saturating_mul(3)
            / 2;
        let surface_bytes = usize::try_from(surface_bytes.saturating_mul(bps)).ok()?;
        Some((frames_ctx.initial_pool_size as usize, surface_bytes))
    }

    #[cfg(feature = "gpu")]
    /// Whether this decoder already holds a decoded frame from an earlier probe.
    pub(crate) fn has_decoded_frame(&self) -> bool {
        self.decoded_frame.width() > 0
    }

    #[cfg(feature = "gpu")]
    /// Whether this decoder's active codec actually advertises hardware decode for its
    /// attached hardware backend (as opposed to software-only codecs like FFV1 that open
    /// with a hardware device attached before falling back to CPU decode).
    pub(crate) fn supports_hw_backend(&self) -> bool {
        if self.backend == DecodeBackend::Software {
            return false;
        }
        let Some(spec) =
            catalog::current_platform_paths().find(|spec| spec.backend == self.backend)
        else {
            return false;
        };
        let Some(codec) = self.decoder.codec() else {
            return false;
        };
        // SAFETY: FFmpeg owns the static hardware configurations of this codec.
        unsafe {
            for index in 0.. {
                let Some(cfg) = ffi::avcodec_get_hw_config(codec.as_ptr(), index).as_ref() else {
                    break;
                };
                if cfg.device_type == spec.hw_device_type {
                    return true;
                }
            }
        }
        false
    }

    #[cfg(feature = "gpu")]
    /// Probe whether this decoder actually emits native hardware frames on the current platform.
    ///
    /// Returns `Ok(())` on success or a human-readable diagnostic reason on failure.
    pub(crate) fn probe_native_file_frames(&mut self) -> Result<(), NativeProbeError> {
        let Some(spec) = catalog::file_zero_copy_path(self.backend) else {
            return Err(NativeProbeError::InteropUnavailable(format!(
                "{} has no zero-copy file path",
                self.backend
            )));
        };
        let pix_fmt = self.decoder.format();
        if !matches!(
            pix_fmt,
            Pixel::YUV420P | Pixel::YUVJ420P | Pixel::NV12 | Pixel::YUV420P10LE | Pixel::P010LE
        ) {
            return Err(NativeProbeError::InteropUnavailable(format!(
                "unsupported decoded pixel format {pix_fmt:?} for native GPU delivery"
            )));
        }
        let Some(codec) = self.decoder.codec() else {
            return Err(NativeProbeError::InteropUnavailable(
                "decoder codec metadata unavailable".into(),
            ));
        };
        // SAFETY: FFmpeg owns the static hardware configurations of this codec.
        unsafe {
            for index in 0.. {
                let Some(cfg) = ffi::avcodec_get_hw_config(codec.as_ptr(), index).as_ref() else {
                    break;
                };
                if cfg.device_type == spec.hw_device_type && cfg.pix_fmt == spec.hw_pix_fmt.into() {
                    return match self.receive_frame() {
                        Ok(true) => self
                            .require_native(spec.backend, spec.hw_pix_fmt)
                            .map_err(|err| NativeProbeError::InteropUnavailable(err.to_string())),
                        Ok(false) => Err(NativeProbeError::InteropUnavailable(
                            "stream reached EOF before producing a native probe frame".into(),
                        )),
                        Err(err) => Err(NativeProbeError::HwDecodeFailed(format!(
                            "native probe decode failed: {err}"
                        ))),
                    };
                }
            }
        }
        Err(NativeProbeError::InteropUnavailable(format!(
            "codec {} does not advertise {} hardware output",
            codec.name(),
            spec.backend
        )))
    }

    fn classify_read_error(&mut self, error: ffmpeg::Error) -> DecodeError {
        if is_non_seekable_seek_error(error, true) {
            let msg = error.to_string();
            self.mark_non_seekable(&msg);
            return DecodeError::NonSeekable(msg);
        }
        if let Some(io_err) = self.input.as_ref().and_then(avio_error)
            && is_non_seekable_seek_error(io_err, true)
        {
            let msg = io_err.to_string();
            self.mark_non_seekable(&msg);
            return DecodeError::NonSeekable(msg);
        }
        error.into()
    }

    fn validate_frame_color(
        &mut self,
        frame_color: super::ColorMetadata,
    ) -> Result<(), DecodeError> {
        // Validate only VUI colourimetry tags; per-frame static SEI (e.g. mdcv/clli on IDR only)
        // legitimately disappears on non-keyframe pictures and must not abort decoding.
        let frame_vui = frame_color.vui_only();
        let opened_vui = self.color_metadata.vui_only();
        let previous = self.last_frame_color.unwrap_or_default().vui_only();
        let changed = || {
            format!(
                "decoded color metadata changed under a fixed source description (opening: {opened_vui}; previous frame: {previous}; frame: {frame_vui})",
            )
        };
        // Once a frame carries explicit tags, subsequent frames cannot drop them until seek.
        if frame_vui != previous && frame_vui.or(previous) != frame_vui {
            return Err(DecodeError::ConversionError(changed()));
        }
        let effective = frame_vui.or(opened_vui);
        if effective != opened_vui {
            match opened_vui.matches_description(effective) {
                Ok(true) => {}
                Ok(false) => return Err(DecodeError::ConversionError(changed())),
                Err(reason) => {
                    return Err(DecodeError::ConversionError(format!(
                        "{}: {reason}",
                        changed()
                    )));
                }
            }
        }
        self.last_frame_color = Some(frame_vui);
        Ok(())
    }

    fn send_packet(&mut self, packet: &impl ffmpeg::packet::Ref) -> Result<(), DecodeError> {
        #[cfg(all(target_os = "macos", feature = "gpu"))]
        if let Some(vt) = &mut self.vt_async {
            // SAFETY: both the demuxer and packet ring supply a live AVPacket.
            let raw = unsafe { &*packet.as_ptr() };
            if vt.is_handoff_pending() {
                self.decoder.send_packet(packet)?;
                return Ok(());
            }
            if vt.has_changed_sps(raw) {
                // Midstream SPS change (VUI color range/matrix or resolution switch):
                // drain already-submitted valid pictures, then hand this packet to FFmpeg's
                // decoder so color/range/dimension validation matches software exactly.
                vt.drain_for_handoff((self.width, self.height))?;
                if vt.is_handoff_complete() {
                    // SAFETY: `decoded_frame` is a valid FFmpeg AVFrame; unref before dropping
                    // `vt_async` so `data[3]` cannot dangle after `vt.current` is released.
                    unsafe { ffi::av_frame_unref(self.decoded_frame.as_mut_ptr()) };
                    self.vt_async = None;
                }
                self.decoder.flush();
                self.decoder.send_packet(packet)?;
                return Ok(());
            }
            if vt.can_start(raw) {
                return vt.submit(raw);
            }
            // Non-IDR start packet (e.g. trimmed `intra-refresh=1` or seek onto a
            // gradual recovery point): flush and drop the async session, then hand off
            // cleanly to FFmpeg's live decoder so recovery-point suppression matches FFmpeg.
            vt.flush(&mut self.decoded_frame);
            self.vt_async = None;
            self.decoder.flush();
        }
        self.decoder.send_packet(packet)?;
        Ok(())
    }

    fn send_eof(&mut self) -> Result<(), DecodeError> {
        #[cfg(all(target_os = "macos", feature = "gpu"))]
        if let Some(vt) = &self.vt_async
            && !vt.is_handoff_pending()
        {
            vt.wait()?;
            self.eof_sent = true;
            return Ok(());
        }
        self.decoder.send_eof()?;
        self.eof_sent = true;
        Ok(())
    }

    /// Poll the active decoder once and validate frame layout/color.
    ///
    /// Returns `Ok(Some(true))` on a decoded frame, `Ok(Some(false))` on EOF,
    /// or `Ok(None)` when the decoder needs more input packets (`EAGAIN`).
    fn poll_decoded_frame(
        &mut self,
        decode_t0: Option<Instant>,
    ) -> Result<Option<bool>, DecodeError> {
        #[cfg(all(target_os = "macos", feature = "gpu"))]
        if let Some(vt) = &mut self.vt_async {
            profile_scope!("video_decode", codec = self.codec_label);
            let result = vt.poll(
                &mut self.decoded_frame,
                self.eof_sent,
                (self.width, self.height),
            )?;
            if result == Some(true) {
                if let Some((counters, t0)) = self.counters.as_deref().zip(decode_t0) {
                    counters.add_frame_decoded();
                    counters.add_decode(t0.elapsed());
                }
                return Ok(Some(true));
            }
            if vt.is_handoff_complete() {
                // SAFETY: `decoded_frame` is a valid FFmpeg AVFrame; unref before dropping
                // `vt_async` so `data[3]` cannot dangle if FFmpeg returns `EAGAIN`.
                unsafe { ffi::av_frame_unref(self.decoded_frame.as_mut_ptr()) };
                self.vt_async = None;
            } else {
                return Ok(result);
            }
        }
        let received = {
            profile_scope!("video_decode", codec = self.codec_label);
            self.decoder.receive_frame(&mut self.decoded_frame)
        };
        match received {
            Ok(()) => {
                let (w, h) = (self.decoded_frame.width(), self.decoded_frame.height());
                if self.require_timestamps && (self.width == 0 || self.height == 0) {
                    if w == 0
                        || h == 0
                        || w > reco_core::calibration::MAX_DIM
                        || h > reco_core::calibration::MAX_DIM
                        || !w.is_multiple_of(2)
                        || !h.is_multiple_of(2)
                    {
                        return Err(DecodeError::ConversionError(format!(
                            "invalid initial live image dimensions {w}x{h}"
                        )));
                    }
                    self.width = w;
                    self.height = h;
                    self.is_full_range = is_full_range(
                        self.decoded_frame.format(),
                        self.decoded_frame.color_range(),
                    );
                }
                let frame_color = super::ColorMetadata::from_frame(&self.decoded_frame);
                if !self.color_metadata_frozen {
                    self.color_metadata = self.color_metadata.or(frame_color);
                    self.color_metadata_frozen = true;
                }
                if (w, h) != (self.width, self.height) {
                    return Err(DecodeError::ConversionError(format!(
                        "decoded dimensions changed from {}x{} to {w}x{h}",
                        self.width, self.height
                    )));
                }
                if is_full_range(
                    self.decoded_frame.format(),
                    self.decoded_frame.color_range(),
                ) != self.is_full_range
                {
                    return Err(DecodeError::ConversionError(
                        "decoded color range changed; the source requires a fixed range".into(),
                    ));
                }
                self.validate_frame_color(frame_color)?;
                #[cfg(target_os = "windows")]
                {
                    self.pending_hw_init = None;
                }
                if let Some((counters, t0)) = self.counters.as_deref().zip(decode_t0) {
                    counters.add_frame_decoded();
                    counters.add_decode(t0.elapsed());
                }
                Ok(Some(true))
            }
            Err(ffmpeg::Error::Eof) => {
                #[cfg(target_os = "windows")]
                {
                    self.pending_hw_init = None;
                }
                Ok(Some(false))
            }
            Err(ffmpeg::Error::Other { errno })
                if errno == ffmpeg::error::EAGAIN && !self.eof_sent =>
            {
                Ok(None)
            }
            Err(err) => Err(err.into()),
        }
    }

    /// Perform at most one poll or packet submission on an external [`packet::SharedPacket`] decoder.
    ///
    /// Used by packet-ring cursors and preroll to advance decoders at 1-packet
    /// granularity so leading edit-list discard runs never accumulate in RAM.
    pub(crate) fn step_packet_decode(
        &mut self,
        next_packet: impl FnOnce() -> Result<PacketInput, DecodeError>,
    ) -> Result<PacketStep, DecodeError> {
        #[cfg(target_os = "windows")]
        let initialization = self.pending_hw_init.clone();
        #[cfg(target_os = "windows")]
        let _guard = initialization
            .as_ref()
            .map(|gate| gate.lock().unwrap_or_else(|e| e.into_inner()));
        let decode_t0 = self.counters.is_some().then(Instant::now);
        if let Some(status) = self.poll_decoded_frame(decode_t0)? {
            return Ok(if status {
                PacketStep::Frame
            } else {
                PacketStep::SegmentEof
            });
        }
        match next_packet()? {
            PacketInput::Packet(pkt) => {
                profile_scope!("send_packet");
                self.send_packet(&pkt)?;
            }
            PacketInput::Eof => self.send_eof()?,
            PacketInput::Yield => return Ok(PacketStep::NeedMore),
        }
        #[cfg(all(target_os = "macos", feature = "gpu"))]
        if self.vt_async.is_some()
            && let Some((counters, t0)) = self.counters.as_deref().zip(decode_t0)
        {
            counters.add_decode(t0.elapsed());
        }
        Ok(PacketStep::NeedMore)
    }

    /// Receive one decoded frame from the active segment into `self.decoded_frame`.
    pub(crate) fn receive_frame(&mut self) -> Result<bool, DecodeError> {
        #[cfg(target_os = "windows")]
        let initialization = self.pending_hw_init.clone();
        #[cfg(target_os = "windows")]
        let _guard = initialization
            .as_ref()
            .map(|gate| gate.lock().unwrap_or_else(|e| e.into_inner()));
        let decode_t0 = self.counters.is_some().then(Instant::now);
        loop {
            if let Some(status) = self.poll_decoded_frame(decode_t0)? {
                return Ok(status);
            }
            loop {
                let mut packet = ffmpeg::Packet::empty();
                let read = if let Some(buffered) = self.probe_packets.pop_front() {
                    packet = buffered;
                    Ok(())
                } else {
                    let input = self.input.as_mut().ok_or(DecodeError::NoVideoStream)?;
                    packet.read(input)
                };
                match read {
                    Ok(()) if packet.stream() == self.video_stream_index => {
                        profile_scope!("send_packet");
                        self.post_seek.record(&packet);
                        self.send_packet(&packet)?;
                        break;
                    }
                    Ok(()) => {
                        if let Some(audio) = &self.live_audio
                            && packet.stream() == audio.stream_index
                        {
                            audio.push(packet).map_err(DecodeError::Ffmpeg)?;
                        }
                    }
                    Err(ffmpeg::Error::Eof) => {
                        self.send_eof()?;
                        break;
                    }
                    Err(err) => return Err(self.classify_read_error(err)),
                }
            }
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn require_native(
        &self,
        backend: DecodeBackend,
        format: Pixel,
    ) -> Result<(), DecodeError> {
        if self.backend != backend {
            return Err(DecodeError::BackendMismatch {
                expected: backend.label(),
                actual: self.backend,
            });
        }
        let actual = self.decoded_frame.format();
        if actual != format {
            return Err(DecodeError::UnexpectedFrameFormat {
                expected: format,
                actual,
            });
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn hw_frame_pixel_format(&self) -> Result<Pixel, DecodeError> {
        match self.backend {
            DecodeBackend::Cuda => Ok(Pixel::CUDA),
            #[cfg(target_os = "linux")]
            DecodeBackend::Vaapi => Ok(Pixel::VAAPI),
            #[cfg(target_os = "windows")]
            DecodeBackend::D3d11va => Ok(Pixel::D3D11),
            #[cfg(target_os = "macos")]
            DecodeBackend::VideoToolbox => Ok(Pixel::VIDEOTOOLBOX),
            actual => Err(DecodeError::BackendMismatch {
                expected: "hardware zero-copy backend",
                actual,
            }),
        }
    }

    /// Decode the next YUV420P frame, or `None` once drained.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "decode_frame")
    )]
    pub fn next_frame(&mut self) -> Result<Option<Yuv420pFrame>, DecodeError> {
        if !self.receive_frame()? {
            return Ok(None);
        }
        self.extract_yuv().map(Some)
    }

    /// Decode the next raw coded YUV420P frame without applying stream rotation or retaining a
    /// decoder pool reference (for live `FrameSource` workers that report `camera_rotations()`
    /// separately and release frame ownership as soon as downstream drops it).
    pub(crate) fn next_raw_yuv420p(
        &mut self,
    ) -> Result<Option<(i64, reco_core::source::Yuv420pData)>, DecodeError> {
        if !self.receive_frame()? {
            return Ok(None);
        }
        let timestamp_us = self.frame_timestamp_us()?;
        let (w, h) = (self.width as usize, self.height as usize);
        let full_range = self.is_full_range;
        let cpu_frame = transfer_if_hw(
            &self.decoded_frame,
            &mut self.sw_frame,
            self.counters.as_deref(),
        )?;
        let convert_t0 = self.counters.is_some().then(Instant::now);
        let frame_format = cpu_frame.format();
        let source = if needs_yuv420p_scale(frame_format) {
            scale_frame(
                &mut self.scaler,
                frame_format,
                Pixel::YUV420P,
                self.width,
                self.height,
                full_range,
                self.color_metadata,
                cpu_frame,
                &mut self.converted_frame,
            )?;
            &self.converted_frame
        } else {
            cpu_frame
        };
        let mut data = reco_core::source::Yuv420pData {
            size: (self.width, self.height),
            y: Vec::new(),
            u: Vec::new(),
            v: Vec::new(),
        };
        extract_yuv420p_into(
            source,
            w,
            h,
            full_range,
            [&mut data.y, &mut data.u, &mut data.v],
        )?;
        if let Some((c, t0)) = self.counters.as_deref().zip(convert_t0) {
            c.add_convert(t0.elapsed());
        }
        Ok(Some((timestamp_us, data)))
    }

    /// Decode the next hardware-resident frame (CUDA, VAAPI, D3D11VA, or VideoToolbox).
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "decode_frame_hw")
    )]
    #[cfg(feature = "gpu")]
    pub fn next_hw_frame(&mut self) -> Result<Option<HwFrame>, DecodeError> {
        let expected = self.hw_frame_pixel_format()?;
        if !self.receive_frame()? {
            return Ok(None);
        }
        self.require_native(self.backend, expected)?;
        self.extract_hw_frame().map(Some)
    }

    fn frame_timestamp_us(&self) -> Result<i64, DecodeError> {
        // SAFETY: `self.decoded_frame` is a live AVFrame owned by `self`.
        let raw_pts = unsafe { (*self.decoded_frame.as_ptr()).pts };
        self.pts_to_us(raw_pts)
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn extract_hw_frame(&self) -> Result<HwFrame, DecodeError> {
        let expected = self.hw_frame_pixel_format()?;
        self.require_native(self.backend, expected)?;
        match self.backend {
            DecodeBackend::Cuda => self.extract_cuda_frame().map(HwFrame::Cuda),
            #[cfg(target_os = "linux")]
            DecodeBackend::Vaapi => vaapi::extract_vaapi_frame(
                &self.decoded_frame,
                self.width,
                self.height,
                self.frame_timestamp_us()?,
            )
            .map(HwFrame::Vaapi),
            #[cfg(target_os = "windows")]
            DecodeBackend::D3d11va => self.extract_d3d11_frame().map(HwFrame::D3d11),
            #[cfg(target_os = "macos")]
            DecodeBackend::VideoToolbox => self.extract_vt_frame().map(HwFrame::VideoToolbox),
            _ => unreachable!("hw_frame_pixel_format already validated self.backend"),
        }
    }

    #[cfg(all(target_os = "macos", feature = "gpu"))]
    fn extract_vt_frame(&self) -> Result<VtFrame, DecodeError> {
        let timestamp_us = self.frame_timestamp_us()?;
        // SAFETY: `self.decoded_frame` is a live VideoToolbox AVFrame (`data[3]` = CVPixelBufferRef).
        let cv_buf = unsafe { (*self.decoded_frame.as_ptr()).data[3] as *mut std::ffi::c_void };
        if cv_buf.is_null() {
            return Err(DecodeError::ConversionError(
                "VideoToolbox frame has null CVPixelBufferRef".into(),
            ));
        }
        // SAFETY: `cv_buf` is non-null and alive until next decode; `retain` increments CF refcount.
        let pixel_buffer = unsafe { reco_interop::metal::RetainedCVPixelBuffer::retain(cv_buf) };
        Ok(VtFrame {
            pixel_buffer,
            width: self.width,
            height: self.height,
            timestamp_us,
        })
    }

    #[cfg(all(target_os = "windows", feature = "gpu"))]
    fn extract_d3d11_frame(&self) -> Result<D3d11Frame, DecodeError> {
        let timestamp_us = self.frame_timestamp_us()?;
        // SAFETY: `self.decoded_frame` is a live D3D11VA AVFrame (`data[0]` = texture, `data[1]` = slice).
        let (texture, array_slice, frame_ref) = unsafe {
            let raw = &*self.decoded_frame.as_ptr();
            let cloned = ffi::av_frame_clone(self.decoded_frame.as_ptr());
            (
                raw.data[0] as *mut std::ffi::c_void,
                raw.data[1] as usize,
                cloned,
            )
        };
        if frame_ref.is_null() {
            return Err(DecodeError::Ffmpeg(
                "failed to retain decoded D3D11 frame".into(),
            ));
        }
        Ok(D3d11Frame {
            texture,
            array_slice,
            width: self.width,
            height: self.height,
            timestamp_us,
            _frame_ref: frame_ref,
        })
    }

    #[cfg(feature = "gpu")]
    fn extract_cuda_frame(&self) -> Result<GpuFrame, DecodeError> {
        let timestamp_us = self.frame_timestamp_us()?;
        // SAFETY: `self.decoded_frame` is a live CUDA AVFrame owned by `self`.
        let raw = unsafe { &*self.decoded_frame.as_ptr() };
        let (y_ls, uv_ls) = (raw.linesize[0], raw.linesize[1]);
        if y_ls <= 0 || uv_ls <= 0 {
            return Err(DecodeError::ConversionError(format!(
                "negative or zero linesize: y={y_ls}, uv={uv_ls}"
            )));
        }
        let pixel_format = unsafe {
            if raw.hw_frames_ctx.is_null() || (*raw.hw_frames_ctx).data.is_null() {
                return Err(DecodeError::ConversionError(
                    "CUDA frame has no frame pool".into(),
                ));
            }
            let frames = &*((*raw.hw_frames_ctx).data as *const ffi::AVHWFramesContext);
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                if frames.device_ctx.is_null() || (*frames.device_ctx).hwctx.is_null() {
                    return Err(DecodeError::ConversionError(
                        "CUDA frame has no device context".into(),
                    ));
                }
                let device = &*((*frames.device_ctx).hwctx as *const ffi::AVCUDADeviceContext);
                if device.cuda_ctx.is_null() {
                    return Err(DecodeError::ConversionError(
                        "CUDA frame has no CUDA context".into(),
                    ));
                }
                profile_scope!("decode_cuda_ready");
                reco_interop::cuda::cuda_wait_stream(device.cuda_ctx.cast(), device.stream.cast())
                    .map_err(|e| DecodeError::ConversionError(e.to_string()))?;
            }
            match frames.sw_format {
                ffi::AVPixelFormat::AV_PIX_FMT_NV12 => {
                    reco_core::render::renderer::GpuPixelFormat::Nv12
                }
                ffi::AVPixelFormat::AV_PIX_FMT_P010LE => {
                    reco_core::render::renderer::GpuPixelFormat::P010
                }
                fmt => {
                    return Err(DecodeError::ConversionError(format!(
                        "unsupported CUDA plane format: {fmt:?}"
                    )));
                }
            }
        };
        let mut owner = VideoFrame::empty();
        // SAFETY: `av_frame_ref` retains the hardware buffers without copying pixels.
        unsafe {
            if owner.as_ptr().is_null() {
                return Err(DecodeError::ConversionError(
                    "cannot allocate frame reference".into(),
                ));
            }
            let ret = ffi::av_frame_ref(owner.as_mut_ptr(), self.decoded_frame.as_ptr());
            if ret < 0 {
                return Err(ffmpeg::Error::from(ret).into());
            }
        }
        Ok(GpuFrame {
            y_ptr: raw.data[0] as u64,
            uv_ptr: raw.data[1] as u64,
            y_pitch: y_ls as usize,
            uv_pitch: uv_ls as usize,
            width: self.width,
            height: self.height,
            timestamp_us,
            pixel_format,
            _owner: owner,
        })
    }

    /// Extract display-oriented YUV420P planes from `self.decoded_frame`,
    /// applying clockwise stream rotation (`0`, `90`, `180`, `270`).
    pub(crate) fn extract_yuv(&mut self) -> Result<Yuv420pFrame, DecodeError> {
        let timestamp_us = self.frame_timestamp_us()?;
        let (w, h) = (self.width as usize, self.height as usize);
        let full_range = self.is_full_range;
        let cpu_frame = transfer_if_hw(
            &self.decoded_frame,
            &mut self.sw_frame,
            self.counters.as_deref(),
        )?;
        let convert_t0 = self.counters.is_some().then(Instant::now);
        let frame_format = cpu_frame.format();
        let source = if needs_yuv420p_scale(frame_format) {
            scale_frame(
                &mut self.scaler,
                frame_format,
                Pixel::YUV420P,
                self.width,
                self.height,
                full_range,
                self.color_metadata,
                cpu_frame,
                &mut self.converted_frame,
            )?;
            &self.converted_frame
        } else {
            cpu_frame
        };
        extract_yuv420p_into(
            source,
            w,
            h,
            full_range,
            [&mut self.y_buf, &mut self.u_buf, &mut self.v_buf],
        )?;
        let (y, u, v, width, height) = match self.rotation.rem_euclid(360) {
            90 => (
                rotate_plane_u8(&self.y_buf, w, h, 90),
                rotate_plane_u8(&self.u_buf, w / 2, h / 2, 90),
                rotate_plane_u8(&self.v_buf, w / 2, h / 2, 90),
                self.height,
                self.width,
            ),
            180 => (
                self.y_buf.iter().rev().copied().collect(),
                self.u_buf.iter().rev().copied().collect(),
                self.v_buf.iter().rev().copied().collect(),
                self.width,
                self.height,
            ),
            270 => (
                rotate_plane_u8(&self.y_buf, w, h, 270),
                rotate_plane_u8(&self.u_buf, w / 2, h / 2, 270),
                rotate_plane_u8(&self.v_buf, w / 2, h / 2, 270),
                self.height,
                self.width,
            ),
            _ => (
                self.y_buf.clone(),
                self.u_buf.clone(),
                self.v_buf.clone(),
                self.width,
                self.height,
            ),
        };
        if let Some((c, t0)) = self.counters.as_deref().zip(convert_t0) {
            c.add_convert(t0.elapsed());
        }

        Ok(Yuv420pFrame {
            y,
            u,
            v,
            width,
            height,
            timestamp_us,
        })
    }

    /// Extract tightly packed YUV420P planes in raw coded orientation into a bounded pooled
    /// [`reco_core::source::Yuv420pData`] (matching GPU zero-copy; display rotation is
    /// reported via `rotation()` and applied by the stitcher/renderer).
    ///
    /// Reuses an unreferenced pooled allocation when no downstream strong or weak reference
    /// remains alive, avoiding per-frame plane allocations and clones on host delivery.
    pub(crate) fn extract_yuv420p(
        &mut self,
    ) -> Result<Arc<reco_core::source::Yuv420pData>, DecodeError> {
        const YUV420P_POOL_CAP: usize = 8;

        let size = (self.width, self.height);
        let (w, h) = (self.width as usize, self.height as usize);
        let full_range = self.is_full_range;
        let cpu_frame = transfer_if_hw(
            &self.decoded_frame,
            &mut self.sw_frame,
            self.counters.as_deref(),
        )?;
        let convert_t0 = self.counters.is_some().then(Instant::now);
        let frame_format = cpu_frame.format();
        let source = if needs_yuv420p_scale(frame_format) {
            scale_frame(
                &mut self.scaler,
                frame_format,
                Pixel::YUV420P,
                self.width,
                self.height,
                full_range,
                self.color_metadata,
                cpu_frame,
                &mut self.converted_frame,
            )?;
            &self.converted_frame
        } else {
            cpu_frame
        };

        if let Some(slot_idx) = self
            .yuv420p_pool
            .iter_mut()
            .position(|slot| Arc::get_mut(slot).is_some_and(|d| d.size == size))
        {
            let data = Arc::get_mut(&mut self.yuv420p_pool[slot_idx])
                .expect("exclusive pool slot verified above");
            extract_yuv420p_into(
                source,
                w,
                h,
                full_range,
                [&mut data.y, &mut data.u, &mut data.v],
            )?;
            if let Some((c, t0)) = self.counters.as_deref().zip(convert_t0) {
                c.add_convert(t0.elapsed());
            }
            return Ok(Arc::clone(&self.yuv420p_pool[slot_idx]));
        }

        let mut data = reco_core::source::Yuv420pData {
            size,
            y: Vec::new(),
            u: Vec::new(),
            v: Vec::new(),
        };
        extract_yuv420p_into(
            source,
            w,
            h,
            full_range,
            [&mut data.y, &mut data.u, &mut data.v],
        )?;
        if let Some((c, t0)) = self.counters.as_deref().zip(convert_t0) {
            c.add_convert(t0.elapsed());
        }
        let arc = Arc::new(data);
        if self.yuv420p_pool.len() < YUV420P_POOL_CAP {
            self.yuv420p_pool.push(Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Extract tightly packed 8-bit NV12 planes in raw coded orientation from `self.decoded_frame`
    /// directly into a bounded pooled [`reco_core::source::Nv12Data`], skipping `swscale` when the
    /// host frame is already `NV12`, `YUV420P`, `YUVJ420P`, or 10-bit 4:2:0.
    ///
    /// Reuses an unreferenced pooled allocation only when `Arc::get_mut` confirms exclusive
    /// ownership (no live strong or weak references, including GPU upload identity caches).
    pub(crate) fn extract_nv12(&mut self) -> Result<Arc<reco_core::source::Nv12Data>, DecodeError> {
        const NV12_POOL_CAP: usize = 8;

        let size = (self.width, self.height);
        let (w, h) = (self.width as usize, self.height as usize);
        let full_range = self.is_full_range;
        let cpu_frame = transfer_if_hw(
            &self.decoded_frame,
            &mut self.sw_frame,
            self.counters.as_deref(),
        )?;
        let convert_t0 = self.counters.is_some().then(Instant::now);
        let frame_format = cpu_frame.format();
        let source = if needs_nv12_scale(frame_format) {
            scale_frame(
                &mut self.scaler,
                frame_format,
                Pixel::NV12,
                self.width,
                self.height,
                full_range,
                self.color_metadata,
                cpu_frame,
                &mut self.converted_frame,
            )?;
            &self.converted_frame
        } else {
            cpu_frame
        };

        if let Some(slot_idx) = self.nv12_pool.iter_mut().position(|slot| {
            Arc::get_mut(slot).is_some_and(|d| d.size() == size && d.packed_planes_mut().is_some())
        }) {
            let data = Arc::get_mut(&mut self.nv12_pool[slot_idx])
                .expect("exclusive pool slot verified above");
            let (y, uv) = data
                .packed_planes_mut()
                .expect("packed owned pool slot verified above");
            extract_nv12_into(source, w, h, full_range, y, uv)?;
            if let Some((c, t0)) = self.counters.as_deref().zip(convert_t0) {
                c.add_convert(t0.elapsed());
            }
            return Ok(Arc::clone(&self.nv12_pool[slot_idx]));
        }

        if !w.is_multiple_of(2) || !h.is_multiple_of(2) {
            return Err(DecodeError::OddDimensions {
                width: self.width,
                height: self.height,
            });
        }
        let y_len = w
            .checked_mul(h)
            .ok_or_else(|| DecodeError::ConversionError("NV12 luma size overflow".into()))?;
        let uv_len = w
            .checked_mul(h / 2)
            .ok_or_else(|| DecodeError::ConversionError("NV12 chroma size overflow".into()))?;
        let mut y = vec![0u8; y_len];
        let mut uv = vec![0u8; uv_len];
        extract_nv12_into(source, w, h, full_range, &mut y, &mut uv)?;
        let data = reco_core::source::Nv12Data::new(size, y, uv)
            .map_err(|e| DecodeError::ConversionError(e.to_string()))?;
        if let Some((c, t0)) = self.counters.as_deref().zip(convert_t0) {
            c.add_convert(t0.elapsed());
        }
        let arc = Arc::new(data);
        if self.nv12_pool.len() < NV12_POOL_CAP {
            self.nv12_pool.push(Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Extract tightly packed MSB-aligned 10-bit P010 planes in raw coded orientation from
    /// `self.decoded_frame`, preserving full 10-bit precision.
    ///
    /// Reuses an unreferenced pooled [`reco_core::source::P010Data`] allocation when no
    /// downstream strong or weak reference remains alive, avoiding per-frame large allocations.
    pub(crate) fn extract_p010(&mut self) -> Result<Arc<reco_core::source::P010Data>, DecodeError> {
        const P010_POOL_CAP: usize = 4;

        let cpu_frame = transfer_if_hw(
            &self.decoded_frame,
            &mut self.sw_frame,
            self.counters.as_deref(),
        )?;
        let convert_t0 = self.counters.is_some().then(Instant::now);

        let frame_format = cpu_frame.format();
        if !matches!(
            frame_format,
            Pixel::P010LE | Pixel::P010BE | Pixel::YUV420P10LE | Pixel::YUV420P10BE
        ) {
            return Err(DecodeError::ConversionError(format!(
                "expected 10-bit P010 or YUV420P10 frame, got {frame_format:?}"
            )));
        }

        let size = (self.width, self.height);
        let (w, h) = (self.width as usize, self.height as usize);

        if let Some(slot_idx) = self
            .p010_pool
            .iter_mut()
            .position(|slot| Arc::get_mut(slot).is_some_and(|d| d.size == size))
        {
            let data = Arc::get_mut(&mut self.p010_pool[slot_idx])
                .expect("exclusive pool slot verified above");
            extract_10bit_p010_into(cpu_frame, w, h, &mut data.y, &mut data.uv)?;
            if let Some((c, t0)) = self.counters.as_deref().zip(convert_t0) {
                c.add_convert(t0.elapsed());
            }
            return Ok(Arc::clone(&self.p010_pool[slot_idx]));
        }

        let mut data = reco_core::source::P010Data {
            size,
            y: Vec::new(),
            uv: Vec::new(),
        };
        extract_10bit_p010_into(cpu_frame, w, h, &mut data.y, &mut data.uv)?;
        if let Some((c, t0)) = self.counters.as_deref().zip(convert_t0) {
            c.add_convert(t0.elapsed());
        }
        let arc = Arc::new(data);
        if self.p010_pool.len() < P010_POOL_CAP {
            self.p010_pool.push(Arc::clone(&arc));
        }
        Ok(arc)
    }
}

fn transfer_if_hw<'a>(
    decoded: &'a VideoFrame,
    sw_frame: &'a mut VideoFrame,
    counters: Option<&DecodeCounters>,
) -> Result<&'a VideoFrame, DecodeError> {
    #[cfg(all(target_os = "macos", feature = "gpu"))]
    if decoded.format() == Pixel::VIDEOTOOLBOX && !is_hw_frame(decoded) {
        let t0 = counters.map(|_| Instant::now());
        vt_async::transfer(decoded, sw_frame)?;
        if let Some((c, t0)) = counters.zip(t0) {
            c.add_hw_transfer(t0.elapsed());
        }
        return Ok(sw_frame);
    }
    if is_hw_frame(decoded) {
        profile_scope!("hw_transfer");
        let t0 = counters.map(|_| Instant::now());
        // SAFETY: `sw_frame` and `decoded` are live AVFrames owned by the decoder.
        unsafe {
            let ret = ffi::av_hwframe_transfer_data(sw_frame.as_mut_ptr(), decoded.as_ptr(), 0);
            if ret < 0 {
                return Err(DecodeError::ConversionError(format!(
                    "av_hwframe_transfer_data: {}",
                    ffmpeg::Error::from(ret)
                )));
            }
            (*sw_frame.as_mut_ptr()).pts = (*decoded.as_ptr()).pts;
            if let Some((c, t0)) = counters.zip(t0) {
                c.add_hw_transfer(t0.elapsed());
            }
            Ok(sw_frame)
        }
    } else {
        Ok(decoded)
    }
}

fn needs_yuv420p_scale(format: Pixel) -> bool {
    !matches!(
        format,
        Pixel::YUV420P
            | Pixel::YUVJ420P
            | Pixel::P010LE
            | Pixel::P010BE
            | Pixel::YUV420P10LE
            | Pixel::YUV420P10BE
    )
}

fn needs_nv12_scale(format: Pixel) -> bool {
    !matches!(
        format,
        Pixel::NV12
            | Pixel::YUV420P
            | Pixel::YUVJ420P
            | Pixel::P010LE
            | Pixel::P010BE
            | Pixel::YUV420P10LE
            | Pixel::YUV420P10BE
    )
}

#[allow(clippy::too_many_arguments)]
fn scale_frame(
    scaler_slot: &mut Option<ScalingContext>,
    src_format: Pixel,
    dst_format: Pixel,
    width: u32,
    height: u32,
    is_full_range: bool,
    color_metadata: super::ColorMetadata,
    src: &VideoFrame,
    dst: &mut VideoFrame,
) -> Result<(), DecodeError> {
    if scaler_slot
        .as_ref()
        .is_none_or(|s| s.input().format != src_format || s.output().format != dst_format)
    {
        let mut scaler = ScalingContext::get(
            src_format,
            width,
            height,
            dst_format,
            width,
            height,
            ScalingFlags::POINT,
        )
        .map_err(|e| {
            DecodeError::ConversionError(format!(
                "cannot create scaler for {src_format:?} -> {dst_format:?}: {e}"
            ))
        })?;
        // Preserve source range across pixel-layout conversions (YUVJ defaults compress).
        // SAFETY: `scaler` is uniquely owned; FFmpeg owns the static coefficient table.
        let ret = unsafe {
            let coeffs = ffi::sws_getCoefficients(super::color::swscale_matrix(
                color_metadata.matrix().unwrap_or_default(),
            ));
            ffi::sws_setColorspaceDetails(
                scaler.as_mut_ptr(),
                coeffs,
                i32::from(is_full_range),
                coeffs,
                i32::from(is_full_range),
                0,
                1 << 16,
                1 << 16,
            )
        };
        if ret < 0 {
            return Err(DecodeError::ConversionError(format!(
                "cannot preserve decoded color range: {}",
                ffmpeg::Error::from(ret)
            )));
        }
        *scaler_slot = Some(scaler);
    }
    profile_scope!("swscale");
    scaler_slot
        .as_mut()
        .unwrap()
        .run(src, dst)
        .map_err(|e| DecodeError::ConversionError(format!("swscale failed: {e}")))
}

/// Validated row cursor over one FFmpeg `AVFrame` plane.
///
/// Validates raw pointers, positive signed linesizes, and half-open `AVBufferRef`
/// containment before ever creating a Rust slice, and exposes slices strictly over
/// each row's initialized `row_bytes` (never spanning uninitialized inter-row padding).
struct CheckedPlane<'a> {
    ptr: *const u8,
    stride: usize,
    row_bytes: usize,
    rows: usize,
    _frame: std::marker::PhantomData<&'a VideoFrame>,
}

impl<'a> CheckedPlane<'a> {
    fn new(
        frame: &'a VideoFrame,
        plane: usize,
        row_bytes: usize,
        rows: usize,
    ) -> Result<Self, DecodeError> {
        if plane >= 4 {
            return Err(DecodeError::ConversionError(format!(
                "invalid video plane index {plane}"
            )));
        }
        // SAFETY: `frame` owns a live `AVFrame`; inspect `data`, signed `linesize`, and
        // `AVBufferRef` backing ranges before creating any Rust slice.
        let (data_ptr, raw_stride, backing_avail) = unsafe {
            let raw = &*frame.as_ptr();
            let data_ptr = raw.data[plane];
            let raw_stride = raw.linesize[plane];
            let mut backing_avail = None;
            if !data_ptr.is_null() {
                let start = data_ptr as usize;
                let check_buf = |buf: *mut ffi::AVBufferRef| -> Option<usize> {
                    if buf.is_null() || (*buf).data.is_null() {
                        return None;
                    }
                    let base = (*buf).data as usize;
                    let end = base.checked_add((*buf).size)?;
                    (start >= base && start < end).then(|| end - start)
                };
                for buf in raw.buf {
                    if let Some(avail) = check_buf(buf) {
                        backing_avail = Some(avail);
                        break;
                    }
                }
                if backing_avail.is_none() && !raw.extended_buf.is_null() && raw.nb_extended_buf > 0
                {
                    for i in 0..raw.nb_extended_buf as usize {
                        if let Some(avail) = check_buf(*raw.extended_buf.add(i)) {
                            backing_avail = Some(avail);
                            break;
                        }
                    }
                }
            }
            (data_ptr, raw_stride, backing_avail)
        };
        if raw_stride <= 0 {
            return Err(DecodeError::ConversionError(format!(
                "unsupported non-positive video plane {plane} linesize {raw_stride}"
            )));
        }
        let stride = raw_stride as usize;
        if stride < row_bytes {
            return Err(DecodeError::ConversionError(format!(
                "video plane {plane} stride ({stride}) < row bytes ({row_bytes})"
            )));
        }
        if rows == 0 || row_bytes == 0 {
            return Ok(Self {
                ptr: ptr::null(),
                stride,
                row_bytes: 0,
                rows: 0,
                _frame: std::marker::PhantomData,
            });
        }
        if data_ptr.is_null() {
            return Err(DecodeError::ConversionError(format!(
                "null data pointer on video plane {plane}"
            )));
        }
        let required = (rows - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(row_bytes))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| DecodeError::ConversionError("video plane size overflow".into()))?;
        let Some(avail) = backing_avail else {
            return Err(DecodeError::ConversionError(format!(
                "video plane {plane} data pointer is not backed by an AVBufferRef"
            )));
        };
        if avail < required {
            return Err(DecodeError::ConversionError(format!(
                "video plane {plane} buffer too small: {avail} < {required}"
            )));
        }
        Ok(Self {
            ptr: data_ptr,
            stride,
            row_bytes,
            rows,
            _frame: std::marker::PhantomData,
        })
    }

    #[inline]
    fn row(&self, r: usize) -> &'a [u8] {
        assert!(r < self.rows, "row index {r} out of bounds ({})", self.rows);
        if self.row_bytes == 0 {
            return &[];
        }
        // SAFETY: `CheckedPlane::new` verified `self.ptr` is non-null, `r * stride + row_bytes`
        // fits within `isize::MAX` and the owning `AVBufferRef`, and each row's `row_bytes`
        // bytes are visible pixel samples (excluding uninitialized inter-row stride padding).
        unsafe { std::slice::from_raw_parts(self.ptr.add(r * self.stride), self.row_bytes) }
    }
}

#[inline]
fn copy_p010_packed_le(dst: &mut [u16], src: &[u8]) {
    for (out, px) in dst.iter_mut().zip(src.chunks_exact(2)) {
        *out = u16::from_le_bytes([px[0], px[1]]) & 0xFFC0;
    }
}

#[inline]
fn copy_p010_packed_be(dst: &mut [u16], src: &[u8]) {
    for (out, px) in dst.iter_mut().zip(src.chunks_exact(2)) {
        *out = u16::from_be_bytes([px[0], px[1]]) & 0xFFC0;
    }
}

#[inline]
fn copy_yuv420p10_plane_le(dst: &mut [u16], src: &[u8]) {
    for (out, px) in dst.iter_mut().zip(src.chunks_exact(2)) {
        *out = (u16::from_le_bytes([px[0], px[1]]) & 0x03FF) << 6;
    }
}

#[inline]
fn copy_yuv420p10_plane_be(dst: &mut [u16], src: &[u8]) {
    for (out, px) in dst.iter_mut().zip(src.chunks_exact(2)) {
        *out = (u16::from_be_bytes([px[0], px[1]]) & 0x03FF) << 6;
    }
}

#[inline]
fn interleave_yuv420p10_uv_le(dst: &mut [u16], u_src: &[u8], v_src: &[u8]) {
    for ((out, u_px), v_px) in dst
        .chunks_exact_mut(2)
        .zip(u_src.chunks_exact(2))
        .zip(v_src.chunks_exact(2))
    {
        out[0] = (u16::from_le_bytes([u_px[0], u_px[1]]) & 0x03FF) << 6;
        out[1] = (u16::from_le_bytes([v_px[0], v_px[1]]) & 0x03FF) << 6;
    }
}

#[inline]
fn interleave_yuv420p10_uv_be(dst: &mut [u16], u_src: &[u8], v_src: &[u8]) {
    for ((out, u_px), v_px) in dst
        .chunks_exact_mut(2)
        .zip(u_src.chunks_exact(2))
        .zip(v_src.chunks_exact(2))
    {
        out[0] = (u16::from_be_bytes([u_px[0], u_px[1]]) & 0x03FF) << 6;
        out[1] = (u16::from_be_bytes([v_px[0], v_px[1]]) & 0x03FF) << 6;
    }
}

pub(crate) fn rotate_plane_u8(src: &[u8], w: usize, h: usize, rotation: i32) -> Vec<u8> {
    match rotation.rem_euclid(360) {
        90 => {
            let mut dst = Vec::with_capacity(w * h);
            for dy in 0..w {
                for dx in 0..h {
                    dst.push(src[(h - 1 - dx) * w + dy]);
                }
            }
            dst
        }
        270 => {
            let mut dst = Vec::with_capacity(w * h);
            for dy in 0..w {
                for dx in 0..h {
                    dst.push(src[dx * w + (w - 1 - dy)]);
                }
            }
            dst
        }
        180 => src.iter().rev().copied().collect(),
        _ => src.to_vec(),
    }
}

fn extract_10bit_p010_into(
    frame: &VideoFrame,
    w: usize,
    h: usize,
    y: &mut Vec<u16>,
    uv: &mut Vec<u16>,
) -> Result<(), DecodeError> {
    profile_scope!("extract_p010");
    if !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        return Err(DecodeError::OddDimensions {
            width: w as u32,
            height: h as u32,
        });
    }
    let format = frame.format();
    let (uw, uh) = (w / 2, h / 2);
    let y_row_bytes = w
        .checked_mul(2)
        .ok_or_else(|| DecodeError::ConversionError("10-bit luma row size overflow".into()))?;
    let y_len = w
        .checked_mul(h)
        .ok_or_else(|| DecodeError::ConversionError("10-bit luma size overflow".into()))?;
    let uv_len = w
        .checked_mul(uh)
        .ok_or_else(|| DecodeError::ConversionError("10-bit chroma size overflow".into()))?;

    // Validate every input plane before mutating destination buffers.
    let y_plane = CheckedPlane::new(frame, 0, y_row_bytes, h)?;
    match format {
        Pixel::P010LE | Pixel::P010BE => {
            let uv_plane = CheckedPlane::new(frame, 1, y_row_bytes, uh)?;
            y.resize(y_len, 0);
            uv.resize(uv_len, 0);
            if format == Pixel::P010LE {
                for r in 0..h {
                    copy_p010_packed_le(&mut y[r * w..(r + 1) * w], y_plane.row(r));
                }
                for r in 0..uh {
                    copy_p010_packed_le(&mut uv[r * w..(r + 1) * w], uv_plane.row(r));
                }
            } else {
                for r in 0..h {
                    copy_p010_packed_be(&mut y[r * w..(r + 1) * w], y_plane.row(r));
                }
                for r in 0..uh {
                    copy_p010_packed_be(&mut uv[r * w..(r + 1) * w], uv_plane.row(r));
                }
            }
        }
        Pixel::YUV420P10LE | Pixel::YUV420P10BE => {
            let c_row_bytes = uw.checked_mul(2).ok_or_else(|| {
                DecodeError::ConversionError("10-bit chroma row size overflow".into())
            })?;
            let u_plane = CheckedPlane::new(frame, 1, c_row_bytes, uh)?;
            let v_plane = CheckedPlane::new(frame, 2, c_row_bytes, uh)?;
            y.resize(y_len, 0);
            uv.resize(uv_len, 0);
            if format == Pixel::YUV420P10LE {
                for r in 0..h {
                    copy_yuv420p10_plane_le(&mut y[r * w..(r + 1) * w], y_plane.row(r));
                }
                for r in 0..uh {
                    interleave_yuv420p10_uv_le(
                        &mut uv[r * w..(r + 1) * w],
                        u_plane.row(r),
                        v_plane.row(r),
                    );
                }
            } else {
                for r in 0..h {
                    copy_yuv420p10_plane_be(&mut y[r * w..(r + 1) * w], y_plane.row(r));
                }
                for r in 0..uh {
                    interleave_yuv420p10_uv_be(
                        &mut uv[r * w..(r + 1) * w],
                        u_plane.row(r),
                        v_plane.row(r),
                    );
                }
            }
        }
        other => {
            return Err(DecodeError::ConversionError(format!(
                "expected 10-bit P010 or YUV420P10 frame, got {other:?}"
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
fn extract_10bit_p010(
    frame: &VideoFrame,
    w: usize,
    h: usize,
) -> Result<(Vec<u16>, Vec<u16>), DecodeError> {
    let (mut y, mut uv) = (Vec::new(), Vec::new());
    extract_10bit_p010_into(frame, w, h, &mut y, &mut uv)?;
    Ok((y, uv))
}

fn extract_10bit_yuv(
    frame: &VideoFrame,
    full_range: bool,
    output: [&mut Vec<u8>; 3],
) -> Result<(), DecodeError> {
    profile_scope!("extract_10bit_yuv");
    let format = frame.format();
    let packed = matches!(format, Pixel::P010LE | Pixel::P010BE);
    let big_endian = matches!(format, Pixel::P010BE | Pixel::YUV420P10BE);
    for (plane, buf) in output.into_iter().enumerate() {
        let chroma = plane != 0;
        let plane_index = if packed && chroma { 1 } else { plane };
        let width = frame.width() as usize >> usize::from(chroma);
        let height = frame.height() as usize >> usize::from(chroma);
        let (start, step) = if packed && chroma {
            ((plane - 1) * 2, 4)
        } else {
            (0, 2)
        };
        let row_bytes = width
            .checked_mul(if packed && chroma { 4 } else { 2 })
            .ok_or_else(|| DecodeError::ConversionError("10-bit plane row size overflow".into()))?;
        let checked = CheckedPlane::new(frame, plane_index, row_bytes, height)?;
        buf.clear();
        buf.reserve(width * height);
        for r in 0..height {
            let row = checked.row(r);
            buf.extend((0..width).map(|x| {
                let i = start + x * step;
                let raw = if big_endian {
                    u16::from_be_bytes([row[i], row[i + 1]])
                } else {
                    u16::from_le_bytes([row[i], row[i + 1]])
                };
                let msb = if packed {
                    raw & 0xFFC0
                } else {
                    (raw & 0x03FF) << 6
                };
                reco_core::render::color::downsample_p010_to_u8(msb, full_range, chroma)
            }));
        }
    }
    Ok(())
}

fn extract_yuv420p_into(
    frame: &VideoFrame,
    w: usize,
    h: usize,
    full_range: bool,
    output: [&mut Vec<u8>; 3],
) -> Result<(), DecodeError> {
    profile_scope!("extract_yuv420p");
    if !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        return Err(DecodeError::OddDimensions {
            width: w as u32,
            height: h as u32,
        });
    }
    let format = frame.format();
    let [y, u, v] = output;
    if matches!(
        format,
        Pixel::P010LE | Pixel::P010BE | Pixel::YUV420P10LE | Pixel::YUV420P10BE
    ) {
        extract_10bit_yuv(frame, full_range, [y, u, v])?;
    } else {
        let (uw, uh) = (w / 2, h / 2);
        let y_len = w
            .checked_mul(h)
            .ok_or_else(|| DecodeError::ConversionError("YUV420P luma size overflow".into()))?;
        let uv_len = uw
            .checked_mul(uh)
            .ok_or_else(|| DecodeError::ConversionError("YUV420P chroma size overflow".into()))?;
        let y_plane = CheckedPlane::new(frame, 0, w, h)?;
        let u_plane = CheckedPlane::new(frame, 1, uw, uh)?;
        let v_plane = CheckedPlane::new(frame, 2, uw, uh)?;
        y.resize(y_len, 0);
        u.resize(uv_len, 0);
        v.resize(uv_len, 0);
        for r in 0..h {
            y[r * w..(r + 1) * w].copy_from_slice(y_plane.row(r));
        }
        for r in 0..uh {
            u[r * uw..(r + 1) * uw].copy_from_slice(u_plane.row(r));
            v[r * uw..(r + 1) * uw].copy_from_slice(v_plane.row(r));
        }
    }
    Ok(())
}

#[inline]
fn downsample_p010_row(
    dst: &mut [u8],
    src: &[u8],
    big_endian: bool,
    full_range: bool,
    chroma: bool,
) {
    for (out, px) in dst.iter_mut().zip(src.chunks_exact(2)) {
        let raw = if big_endian {
            u16::from_be_bytes([px[0], px[1]])
        } else {
            u16::from_le_bytes([px[0], px[1]])
        };
        *out = reco_core::render::color::downsample_p010_to_u8(raw & 0xFFC0, full_range, chroma);
    }
}

#[inline]
fn downsample_yuv420p10_row(
    dst: &mut [u8],
    src: &[u8],
    big_endian: bool,
    full_range: bool,
    chroma: bool,
) {
    for (out, px) in dst.iter_mut().zip(src.chunks_exact(2)) {
        let raw = if big_endian {
            u16::from_be_bytes([px[0], px[1]])
        } else {
            u16::from_le_bytes([px[0], px[1]])
        };
        *out = reco_core::render::color::downsample_p010_to_u8(
            (raw & 0x03FF) << 6,
            full_range,
            chroma,
        );
    }
}

#[inline]
fn downsample_yuv420p10_uv_row(
    dst: &mut [u8],
    u_src: &[u8],
    v_src: &[u8],
    big_endian: bool,
    full_range: bool,
) {
    for ((out, u_px), v_px) in dst
        .chunks_exact_mut(2)
        .zip(u_src.chunks_exact(2))
        .zip(v_src.chunks_exact(2))
    {
        let (u_raw, v_raw) = if big_endian {
            (
                u16::from_be_bytes([u_px[0], u_px[1]]),
                u16::from_be_bytes([v_px[0], v_px[1]]),
            )
        } else {
            (
                u16::from_le_bytes([u_px[0], u_px[1]]),
                u16::from_le_bytes([v_px[0], v_px[1]]),
            )
        };
        out[0] = reco_core::render::color::downsample_p010_to_u8(
            (u_raw & 0x03FF) << 6,
            full_range,
            true,
        );
        out[1] = reco_core::render::color::downsample_p010_to_u8(
            (v_raw & 0x03FF) << 6,
            full_range,
            true,
        );
    }
}

fn extract_nv12_into(
    frame: &VideoFrame,
    w: usize,
    h: usize,
    full_range: bool,
    y: &mut [u8],
    uv: &mut [u8],
) -> Result<(), DecodeError> {
    profile_scope!("extract_nv12");
    if !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        return Err(DecodeError::OddDimensions {
            width: w as u32,
            height: h as u32,
        });
    }
    let format = frame.format();
    let (uw, uh) = (w / 2, h / 2);
    let y_len = w
        .checked_mul(h)
        .ok_or_else(|| DecodeError::ConversionError("NV12 luma size overflow".into()))?;
    let uv_len = w
        .checked_mul(uh)
        .ok_or_else(|| DecodeError::ConversionError("NV12 chroma size overflow".into()))?;
    if y.len() != y_len || uv.len() != uv_len {
        return Err(DecodeError::ConversionError(format!(
            "NV12 output buffer size mismatch: got ({}, {}), expected ({y_len}, {uv_len})",
            y.len(),
            uv.len()
        )));
    }

    // Validate every input plane before mutating destination buffers.
    match format {
        Pixel::NV12 => {
            let y_plane = CheckedPlane::new(frame, 0, w, h)?;
            let uv_plane = CheckedPlane::new(frame, 1, w, uh)?;
            for r in 0..h {
                y[r * w..(r + 1) * w].copy_from_slice(y_plane.row(r));
            }
            for r in 0..uh {
                uv[r * w..(r + 1) * w].copy_from_slice(uv_plane.row(r));
            }
        }
        Pixel::YUV420P | Pixel::YUVJ420P => {
            let y_plane = CheckedPlane::new(frame, 0, w, h)?;
            let u_plane = CheckedPlane::new(frame, 1, uw, uh)?;
            let v_plane = CheckedPlane::new(frame, 2, uw, uh)?;
            for r in 0..h {
                y[r * w..(r + 1) * w].copy_from_slice(y_plane.row(r));
            }
            for r in 0..uh {
                let dst = &mut uv[r * w..(r + 1) * w];
                for ((out, &u_val), &v_val) in dst
                    .chunks_exact_mut(2)
                    .zip(u_plane.row(r))
                    .zip(v_plane.row(r))
                {
                    out[0] = u_val;
                    out[1] = v_val;
                }
            }
        }
        Pixel::P010LE | Pixel::P010BE => {
            let big_endian = format == Pixel::P010BE;
            let y_row_bytes = w.checked_mul(2).ok_or_else(|| {
                DecodeError::ConversionError("10-bit luma row size overflow".into())
            })?;
            let y_plane = CheckedPlane::new(frame, 0, y_row_bytes, h)?;
            let uv_plane = CheckedPlane::new(frame, 1, y_row_bytes, uh)?;
            for r in 0..h {
                downsample_p010_row(
                    &mut y[r * w..(r + 1) * w],
                    y_plane.row(r),
                    big_endian,
                    full_range,
                    false,
                );
            }
            for r in 0..uh {
                downsample_p010_row(
                    &mut uv[r * w..(r + 1) * w],
                    uv_plane.row(r),
                    big_endian,
                    full_range,
                    true,
                );
            }
        }
        Pixel::YUV420P10LE | Pixel::YUV420P10BE => {
            let big_endian = format == Pixel::YUV420P10BE;
            let y_row_bytes = w.checked_mul(2).ok_or_else(|| {
                DecodeError::ConversionError("10-bit luma row size overflow".into())
            })?;
            let c_row_bytes = uw.checked_mul(2).ok_or_else(|| {
                DecodeError::ConversionError("10-bit chroma row size overflow".into())
            })?;
            let y_plane = CheckedPlane::new(frame, 0, y_row_bytes, h)?;
            let u_plane = CheckedPlane::new(frame, 1, c_row_bytes, uh)?;
            let v_plane = CheckedPlane::new(frame, 2, c_row_bytes, uh)?;
            for r in 0..h {
                downsample_yuv420p10_row(
                    &mut y[r * w..(r + 1) * w],
                    y_plane.row(r),
                    big_endian,
                    full_range,
                    false,
                );
            }
            for r in 0..uh {
                downsample_yuv420p10_uv_row(
                    &mut uv[r * w..(r + 1) * w],
                    u_plane.row(r),
                    v_plane.row(r),
                    big_endian,
                    full_range,
                );
            }
        }
        other => {
            return Err(DecodeError::ConversionError(format!(
                "expected NV12, YUV420P, or 10-bit 4:2:0 frame, got {other:?}"
            )));
        }
    }

    Ok(())
}

fn codec_span_label(id: ffmpeg::codec::Id) -> &'static str {
    match id {
        ffmpeg::codec::Id::H264 => "h264",
        ffmpeg::codec::Id::HEVC => "hevc",
        ffmpeg::codec::Id::AV1 => "av1",
        ffmpeg::codec::Id::VP9 => "vp9",
        ffmpeg::codec::Id::VP8 => "vp8",
        ffmpeg::codec::Id::MJPEG => "mjpeg",
        ffmpeg::codec::Id::MPEG4 => "mpeg4",
        ffmpeg::codec::Id::PRORES => "prores",
        ffmpeg::codec::Id::FFV1 => "ffv1",
        _ => "other",
    }
}

fn is_full_range(format: Pixel, range: ffmpeg::color::Range) -> bool {
    match range {
        ffmpeg::color::Range::JPEG => true,
        ffmpeg::color::Range::MPEG => false,
        ffmpeg::color::Range::Unspecified => {
            matches!(format, Pixel::YUVJ420P | Pixel::YUVJ422P | Pixel::YUVJ444P)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ffmpeg::{codec::Id, threading::Type};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    const R60: ffmpeg::Rational = ffmpeg::Rational(60, 1);

    pub(crate) struct FakeGvfsAvio {
        data: Vec<u8>,
        pos: usize,
        fail_errno: i32,
        seek_failures: Arc<AtomicUsize>,
    }

    pub(crate) struct CustomAvioGuard {
        pb: *mut ffi::AVIOContext,
        opaque: *mut FakeGvfsAvio,
    }

    impl Drop for CustomAvioGuard {
        fn drop(&mut self) {
            unsafe {
                if !self.pb.is_null() {
                    if !(*self.pb).buffer.is_null() {
                        ffi::av_freep((&mut (*self.pb).buffer as *mut *mut u8).cast());
                    }
                    ffi::avio_context_free(&mut self.pb);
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
            return ffi::AVERROR_EOF;
        }
        let n = (state.data.len() - state.pos).min(buf_size.max(0) as usize);
        unsafe { ptr::copy_nonoverlapping(state.data.as_ptr().add(state.pos), buf, n) };
        state.pos += n;
        n as std::ffi::c_int
    }

    unsafe extern "C" fn fake_gvfs_seek(
        opaque: *mut std::ffi::c_void,
        offset: i64,
        whence: std::ffi::c_int,
    ) -> i64 {
        let state = unsafe { &mut *(opaque as *mut FakeGvfsAvio) };
        if whence == ffi::AVSEEK_SIZE {
            return state.data.len() as i64;
        }
        if whence == 1 && offset == 0 {
            return state.pos as i64;
        }
        state.seek_failures.fetch_add(1, Ordering::AcqRel);
        i64::from(ffi::AVERROR(state.fail_errno))
    }

    /// Open a custom `AVIOContext` simulating a GVFS mount (`SEEK_CUR` succeeds at open
    /// so `pb->seekable != 0`, while random seeks fail with `AVERROR(fail_errno)`).
    pub(crate) fn open_fake_gvfs_input(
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
            let avio_buf = ffi::av_malloc(BUF_SIZE) as *mut u8;
            assert!(!avio_buf.is_null());
            let pb = ffi::avio_alloc_context(
                avio_buf,
                BUF_SIZE as std::ffi::c_int,
                0,
                opaque.cast(),
                Some(fake_gvfs_read),
                None,
                Some(fake_gvfs_seek),
            );
            assert!(!pb.is_null());
            let mut fmt_ctx = ffi::avformat_alloc_context();
            assert!(!fmt_ctx.is_null());
            (*fmt_ctx).pb = pb;
            (*fmt_ctx).flags |= ffi::AVFMT_FLAG_CUSTOM_IO;
            assert!(
                ffi::avformat_open_input(&mut fmt_ctx, ptr::null(), ptr::null(), ptr::null_mut())
                    >= 0
            );
            assert!(ffi::avformat_find_stream_info(fmt_ctx, ptr::null_mut()) >= 0);
            (
                CustomAvioGuard { pb, opaque },
                ffmpeg::format::context::Input::wrap(fmt_ctx),
            )
        }
    }

    pub(super) fn write_mjpeg_60fps(path: &Path) {
        write_mjpeg(path, 64, 64, R60, 6, false);
    }

    fn write_mjpeg(
        path: &Path,
        w: u32,
        h: u32,
        rate: ffmpeg::Rational,
        frames: usize,
        noisy: bool,
    ) {
        use ffmpeg::codec;
        crate::init();
        let mut octx = ffmpeg::format::output(path).unwrap();
        let mjpeg = ffmpeg::encoder::find(codec::Id::MJPEG).unwrap();
        let mut ost = octx.add_stream(mjpeg).unwrap();
        let mut enc = codec::context::Context::new_with_codec(mjpeg)
            .encoder()
            .video()
            .unwrap();
        enc.set_width(w);
        enc.set_height(h);
        enc.set_format(Pixel::YUVJ420P);
        enc.set_frame_rate(Some(rate));
        let tb = ffmpeg::Rational(rate.1, rate.0);
        enc.set_time_base(tb);
        ost.set_parameters(&enc);
        let mut enc = enc.open().unwrap();
        ost.set_parameters(&enc);
        octx.write_header().unwrap();
        let stream_tb = octx.stream(0).unwrap().time_base();

        let mut frame = VideoFrame::new(Pixel::YUVJ420P, w, h);
        for i in 0..frames {
            if noisy {
                let stride = frame.stride(0);
                let mut rng = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                for row in 0..h as usize {
                    for b in &mut frame.data_mut(0)[row * stride..row * stride + w as usize] {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                        *b = ((rng >> 56) as u8).clamp(16, 235);
                    }
                }
                frame.data_mut(1).fill(128);
                frame.data_mut(2).fill(128);
            } else {
                for (plane, val) in [32u8, 64, 192].into_iter().enumerate() {
                    frame.data_mut(plane).fill(val);
                }
            }
            frame.set_pts(Some(i as i64));
            enc.send_frame(&frame).unwrap();
            let mut pkt = ffmpeg::Packet::empty();
            while enc.receive_packet(&mut pkt).is_ok() {
                pkt.set_stream(0);
                pkt.set_duration(1);
                pkt.rescale_ts(tb, stream_tb);
                pkt.write_interleaved(&mut octx).unwrap();
            }
        }
        enc.send_eof().unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        while enc.receive_packet(&mut pkt).is_ok() {
            pkt.set_stream(0);
            pkt.set_duration(1);
            pkt.rescale_ts(tb, stream_tb);
            pkt.write_interleaved(&mut octx).unwrap();
        }
        octx.write_trailer().unwrap();
    }

    #[test]
    fn threading_and_non_seekable_error_classification() {
        for (backend, live, kind, count) in [
            (DecodeBackend::D3d11va, false, Type::Frame, 1),
            (DecodeBackend::Vaapi, false, Type::Frame, 1),
            (DecodeBackend::Cuda, false, Type::Frame, 1),
            (DecodeBackend::VideoToolbox, false, Type::Frame, 1),
            (DecodeBackend::Software, false, Type::Frame, 0),
            (DecodeBackend::Cuda, true, Type::Slice, 1),
            (DecodeBackend::VideoToolbox, true, Type::Slice, 1),
            (DecodeBackend::Software, true, Type::Slice, 0),
        ] {
            let cfg = decoder_threading(backend, live);
            assert_eq!((cfg.kind, cfg.count), (kind, count));
        }

        for errno in [
            ffmpeg::error::ESPIPE,
            ffmpeg::error::EOPNOTSUPP,
            ffmpeg::error::ENOTSUP,
            ffmpeg::error::ENOSYS,
        ] {
            let err = ffmpeg::Error::Other { errno };
            assert!(is_non_seekable_seek_error(err, true));
            assert!(is_non_seekable_seek_error(err, false));
        }
        assert!(is_non_seekable_seek_error(ffmpeg::Error::Eof, false));
        assert!(!is_non_seekable_seek_error(ffmpeg::Error::Eof, true));
        assert!(!is_non_seekable_seek_error(
            ffmpeg::Error::Other {
                errno: ffmpeg::error::EIO
            },
            true
        ));
    }

    #[test]
    fn frame_color_validator_timestamp_rescaling_and_rate_fallback() {
        use crate::ffmpeg::ColorMetadata;
        use ffmpeg::color::{Primaries, Space, TransferCharacteristic};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mjpeg60.mov");
        write_mjpeg_60fps(&path);

        let mut dec = VideoDecoder::open_software(&path).unwrap();
        assert_eq!(dec.frame_rate(), Some(R60));
        assert!(dec.is_full_range());

        // Color metadata transitions and seek reset.
        let orig_color = dec.color_metadata;
        let tagged = ColorMetadata {
            primaries: Some(Primaries::BT2020),
            transfer: Some(TransferCharacteristic::ARIB_STD_B67),
            space: Some(Space::BT2020NCL),
            ..Default::default()
        };
        dec.color_metadata = tagged;
        dec.validate_frame_color(ColorMetadata::default()).unwrap();
        // Disappearing per-frame static SEI (e.g. mdcv/clli on IDR only) must not abort decoding.
        let mut with_sei = tagged;
        with_sei.hdr_static = crate::ffmpeg::HdrStaticMetadata::test_populated();
        dec.color_metadata = with_sei;
        dec.last_frame_color = None;
        dec.validate_frame_color(with_sei).unwrap();
        dec.validate_frame_color(tagged).unwrap();
        dec.color_metadata = tagged;
        dec.last_frame_color = None;
        dec.validate_frame_color(tagged).unwrap();
        assert!(dec.validate_frame_color(ColorMetadata::default()).is_err());
        dec.seek_pts(0).unwrap();
        dec.validate_frame_color(ColorMetadata::default()).unwrap();
        dec.color_metadata = orig_color;
        dec.last_frame_color = None;

        // PTS rescaling across large clock origins and edge cases.
        for (tb, pts, expected) in [
            ((1, 90_000), 1_753_000_000 * 90_000, 1_753_000_000_000_000),
            ((1, 3), 1, 333_333),
            ((1, 3), -1, -333_333),
            ((1001, 30_000), 90_000, 3_003_000_000),
            ((1, 90_000), ffi::AV_NOPTS_VALUE, 0),
        ] {
            dec.time_base = tb.into();
            assert_eq!(dec.pts_to_us(pts).unwrap(), expected);
        }
        dec.require_timestamps = true;
        assert!(matches!(
            dec.pts_to_us(ffi::AV_NOPTS_VALUE),
            Err(DecodeError::MissingTimestamp)
        ));
        dec.require_timestamps = false;
        dec.time_base = (1, 1).into();
        assert!(dec.pts_to_us(i64::MAX).is_err());
        for bad in [(0, 1), (1, 0), (-1, 1)] {
            dec.time_base = bad.into();
            assert!(dec.pts_to_us(1).is_err());
            assert!(dec.pts_for_secs(0.0).is_err());
        }

        // Missing timing does not invent a rate or prevent decoding.
        dec.time_base = (1, 60).into();
        let mut st = dec
            .input
            .as_mut()
            .unwrap()
            .stream_mut(dec.video_stream_index)
            .unwrap();
        st.set_rate(ffmpeg::Rational(0, 0));
        st.set_avg_frame_rate(ffmpeg::Rational(0, 0));
        dec.decoder.set_frame_rate(None::<ffmpeg::Rational>);
        assert_eq!(dec.frame_rate(), None);
        assert!(dec.next_frame().unwrap().is_some());
    }

    #[test]
    fn p010_and_full_range_host_extraction_preserve_samples() {
        fn init_frame_backing(frame: &mut VideoFrame, fill: u8) {
            // SAFETY: `frame` owns a live `AVFrame`; initialize backing `AVBufferRef` storage
            // via raw pointer writes before creating any `&mut [u8]` slice in tests.
            unsafe {
                let raw = &*frame.as_ptr();
                for buf in raw.buf {
                    if !buf.is_null() && !(*buf).data.is_null() {
                        ptr::write_bytes((*buf).data, fill, (*buf).size);
                    }
                }
            }
        }

        for (full, y, cb, cr, expected) in [
            (
                false,
                [64_u16, 940],
                [64_u16, 960],
                512_u16,
                [[16, 235], [16, 240], [128, 128]],
            ),
            (
                true,
                [0, 1023],
                [0, 1023],
                512,
                [[0, 255], [0, 255], [128, 128]],
            ),
        ] {
            for (fmt, be) in [(Pixel::P010LE, false), (Pixel::P010BE, true)] {
                let mut frame = VideoFrame::new(fmt, 4, 2);
                init_frame_backing(&mut frame, 0);
                let enc = |c: u16| {
                    if be {
                        (c << 6).to_be_bytes()
                    } else {
                        (c << 6).to_le_bytes()
                    }
                };
                let stride = frame.stride(0);
                for row in 0..2 {
                    for (i, code) in y.into_iter().cycle().take(4).enumerate() {
                        frame.data_mut(0)[row * stride + i * 2..row * stride + i * 2 + 2]
                            .copy_from_slice(&enc(code));
                    }
                }
                for (i, code) in [cb[0], cr, cb[1], cr].into_iter().enumerate() {
                    frame.data_mut(1)[i * 2..i * 2 + 2].copy_from_slice(&enc(code));
                }
                let (mut oy, mut ou, mut ov) = (Vec::new(), Vec::new(), Vec::new());
                extract_10bit_yuv(&frame, full, [&mut oy, &mut ou, &mut ov]).unwrap();
                assert_eq!(
                    (oy, ou, ov),
                    (
                        expected[0].repeat(4),
                        expected[1].to_vec(),
                        expected[2].to_vec()
                    )
                );
                let (py, puv) = extract_10bit_p010(&frame, 4, 2).unwrap();
                assert_eq!(py.len(), 8);
                assert_eq!(puv.len(), 4);
                assert_eq!(py[0] >> 6, y[0]);
                assert_eq!(py[1] >> 6, y[1]);
                assert_eq!(puv[0] >> 6, cb[0]);
                assert_eq!(puv[1] >> 6, cr);

                // Negative/zero linesizes and unbacked / half-open-end pointers must be rejected.
                // Use scoped raw pointer writes so no `&mut AVFrame` aliases `&frame` reads.
                // SAFETY: `frame` owns a live `AVFrame`; restore original fields before drop.
                let (orig_linesize, orig_data, orig_buf0, orig_buf1) = unsafe {
                    let raw = frame.as_ptr();
                    (
                        (*raw).linesize[0],
                        (*raw).data[0],
                        (*raw).buf[0],
                        (*raw).buf[1],
                    )
                };
                unsafe { (*frame.as_mut_ptr()).linesize[0] = -orig_linesize };
                assert!(extract_10bit_p010(&frame, 4, 2).is_err());
                let (mut ny, mut nu, mut nv) = (Vec::new(), Vec::new(), Vec::new());
                assert!(extract_10bit_yuv(&frame, full, [&mut ny, &mut nu, &mut nv]).is_err());

                unsafe { (*frame.as_mut_ptr()).linesize[0] = 0 };
                assert!(extract_10bit_p010(&frame, 4, 2).is_err());
                unsafe { (*frame.as_mut_ptr()).linesize[0] = orig_linesize };

                // Half-open boundary: data == buf.data + buf.size must NOT match this buffer.
                let buf0_end = unsafe {
                    (!orig_buf0.is_null() && !(*orig_buf0).data.is_null())
                        .then(|| (*orig_buf0).data.add((*orig_buf0).size))
                };
                if let Some(end_ptr) = buf0_end {
                    unsafe {
                        (*frame.as_mut_ptr()).buf[1] = ptr::null_mut();
                        (*frame.as_mut_ptr()).data[0] = end_ptr;
                    }
                    assert!(extract_10bit_p010(&frame, 4, 2).is_err());
                    unsafe { (*frame.as_mut_ptr()).data[0] = orig_data };

                    // Unbacked frame (no matching AVBufferRef) must not silently bypass bounds.
                    unsafe { (*frame.as_mut_ptr()).buf[0] = ptr::null_mut() };
                    assert!(extract_10bit_p010(&frame, 4, 2).is_err());
                    unsafe {
                        (*frame.as_mut_ptr()).buf[0] = orig_buf0;
                        (*frame.as_mut_ptr()).buf[1] = orig_buf1;
                    }
                }
            }
        }

        // Padded-stride frame with sentinel bytes in inter-row padding extracts cleanly via row slices.
        for fmt in [Pixel::P010LE, Pixel::YUV420P10LE] {
            let mut frame = VideoFrame::new(fmt, 4, 2);
            init_frame_backing(&mut frame, 0xAA);
            let stride0 = frame.stride(0);
            assert!(stride0 >= 8);
            let sample_le = |c: u16| -> [u8; 2] {
                if fmt == Pixel::P010LE {
                    (c << 6).to_le_bytes()
                } else {
                    c.to_le_bytes()
                }
            };
            for r in 0..2 {
                let row = &mut frame.data_mut(0)[r * stride0..r * stride0 + 8];
                for (i, code) in [100u16, 200, 300, 400].into_iter().enumerate() {
                    row[i * 2..i * 2 + 2].copy_from_slice(&sample_le(code + r as u16));
                }
            }
            if fmt == Pixel::P010LE {
                let row = &mut frame.data_mut(1)[..8];
                for (i, code) in [512u16, 600, 520, 610].into_iter().enumerate() {
                    row[i * 2..i * 2 + 2].copy_from_slice(&sample_le(code));
                }
            } else {
                for (i, code) in [512u16, 520].into_iter().enumerate() {
                    frame.data_mut(1)[i * 2..i * 2 + 2].copy_from_slice(&sample_le(code));
                }
                for (i, code) in [600u16, 610].into_iter().enumerate() {
                    frame.data_mut(2)[i * 2..i * 2 + 2].copy_from_slice(&sample_le(code));
                }
            }
            let (py, puv) = extract_10bit_p010(&frame, 4, 2).unwrap();
            assert_eq!(
                py.iter().map(|&v| v >> 6).collect::<Vec<_>>(),
                vec![100, 200, 300, 400, 101, 201, 301, 401]
            );
            assert_eq!(
                puv.iter().map(|&v| v >> 6).collect::<Vec<_>>(),
                vec![512, 600, 520, 610]
            );
        }

        // VideoDecoder::extract_p010 pool reuses unreferenced buffers without aliasing Strong or Weak refs.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("full.mov");
        write_mjpeg_60fps(&path);
        let mut dec = VideoDecoder::open_software(&path).unwrap();
        let mut p010 = VideoFrame::new(Pixel::P010LE, 4, 2);
        init_frame_backing(&mut p010, 0);
        let p010_stride = p010.stride(0);
        for r in 0..2 {
            for x in 0..4 {
                p010.data_mut(0)[r * p010_stride + x * 2..r * p010_stride + x * 2 + 2]
                    .copy_from_slice(&(512u16 << 6).to_le_bytes());
            }
        }
        for x in 0..4 {
            p010.data_mut(1)[x * 2..x * 2 + 2].copy_from_slice(&(512u16 << 6).to_le_bytes());
        }
        dec.width = 4;
        dec.height = 2;
        dec.decoded_frame = p010;
        let a = dec.extract_p010().unwrap();
        let ptr_a = Arc::as_ptr(&a);
        // While Strong `a` is held, next call must allocate a distinct buffer.
        let b = dec.extract_p010().unwrap();
        assert_ne!(Arc::as_ptr(&b), ptr_a);
        // While Weak `wa` is held (e.g. GpuExecutor upload cache) even after Strong `a` drops,
        // pool must NOT mutate/reuse `a`.
        let wa = Arc::downgrade(&a);
        drop(a);
        let c = dec.extract_p010().unwrap();
        assert_ne!(Arc::as_ptr(&c), ptr_a);
        // Once Weak `wa` drops too, `a`'s pooled slot is safely reused in place.
        drop(wa);
        let d = dec.extract_p010().unwrap();
        assert_eq!(Arc::as_ptr(&d), ptr_a);
        drop((b, c, d));

        let mut dec = VideoDecoder::open_software(&path).unwrap();
        let f = dec.next_frame().unwrap().unwrap();
        assert!(f.y.iter().all(|&v| v.abs_diff(32) <= 1));
        assert!(f.u.iter().all(|&v| v.abs_diff(64) <= 1));
        assert!(f.v.iter().all(|&v| v.abs_diff(192) <= 1));
    }

    #[test]
    fn host_nv12_direct_extraction_rotation_bounds_and_pool_reuse() {
        fn init_frame_backing(frame: &mut VideoFrame, fill: u8) {
            // SAFETY: `frame` owns a live `AVFrame`; initialize backing `AVBufferRef` storage
            // via raw pointer writes before creating any `&mut [u8]` slice in tests.
            unsafe {
                let raw = &*frame.as_ptr();
                for buf in raw.buf {
                    if !buf.is_null() && !(*buf).data.is_null() {
                        ptr::write_bytes((*buf).data, fill, (*buf).size);
                    }
                }
            }
        }

        // 1. Direct NV12 extraction with padded stride and sentinel padding bytes.
        let mut nv12 = VideoFrame::new(Pixel::NV12, 4, 2);
        init_frame_backing(&mut nv12, 0xCC);
        let y_stride = nv12.stride(0);
        let uv_stride = nv12.stride(1);
        nv12.data_mut(0)[0..4].copy_from_slice(&[10, 20, 30, 40]);
        nv12.data_mut(0)[y_stride..y_stride + 4].copy_from_slice(&[50, 60, 70, 80]);
        nv12.data_mut(1)[0..4].copy_from_slice(&[110, 120, 130, 140]);
        assert!(uv_stride >= 4);

        let (mut y, mut uv) = (vec![0u8; 8], vec![0u8; 4]);
        extract_nv12_into(&nv12, 4, 2, false, &mut y, &mut uv).unwrap();
        assert_eq!(y, vec![10, 20, 30, 40, 50, 60, 70, 80]);
        assert_eq!(uv, vec![110, 120, 130, 140]);

        // 2. YUV420P and YUVJ420P direct interleave fallback produces identical NV12 planes.
        for fmt in [Pixel::YUV420P, Pixel::YUVJ420P] {
            let mut planar = VideoFrame::new(fmt, 4, 2);
            init_frame_backing(&mut planar, 0xEE);
            let ps0 = planar.stride(0);
            planar.data_mut(0)[0..4].copy_from_slice(&[10, 20, 30, 40]);
            planar.data_mut(0)[ps0..ps0 + 4].copy_from_slice(&[50, 60, 70, 80]);
            planar.data_mut(1)[0..2].copy_from_slice(&[110, 130]);
            planar.data_mut(2)[0..2].copy_from_slice(&[120, 140]);

            extract_nv12_into(&planar, 4, 2, fmt == Pixel::YUVJ420P, &mut y, &mut uv).unwrap();
            assert_eq!(y, vec![10, 20, 30, 40, 50, 60, 70, 80]);
            assert_eq!(uv, vec![110, 120, 130, 140]);
        }

        // 3. Odd dimensions, non-positive linesize, and unbacked pointers are rejected.
        assert!(matches!(
            extract_nv12_into(&nv12, 3, 2, false, &mut y, &mut uv),
            Err(DecodeError::OddDimensions { .. })
        ));
        let (orig_ls, orig_buf0) = unsafe {
            let raw = nv12.as_ptr();
            ((*raw).linesize[0], (*raw).buf[0])
        };
        unsafe { (*nv12.as_mut_ptr()).linesize[0] = -orig_ls };
        assert!(extract_nv12_into(&nv12, 4, 2, false, &mut y, &mut uv).is_err());
        unsafe {
            (*nv12.as_mut_ptr()).linesize[0] = orig_ls;
            (*nv12.as_mut_ptr()).buf[0] = ptr::null_mut();
        }
        assert!(extract_nv12_into(&nv12, 4, 2, false, &mut y, &mut uv).is_err());
        unsafe { (*nv12.as_mut_ptr()).buf[0] = orig_buf0 };

        // 4. Bounded Arc<Nv12Data> pool reuses exclusive slots without aliasing Strong or Weak refs
        //    and skips swscale on NV12 frames.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("full.mov");
        write_mjpeg_60fps(&path);
        let mut dec = VideoDecoder::open_software(&path).unwrap();
        dec.width = 4;
        dec.height = 2;
        dec.decoded_frame = nv12;
        let a = dec.extract_nv12().unwrap();
        assert!(
            dec.scaler.is_none(),
            "NV12 direct fast path must not allocate a swscale context"
        );
        let ptr_a = Arc::as_ptr(&a);
        let b = dec.extract_nv12().unwrap();
        assert_ne!(Arc::as_ptr(&b), ptr_a);
        let wa = Arc::downgrade(&a);
        drop(a);
        let c = dec.extract_nv12().unwrap();
        assert_ne!(Arc::as_ptr(&c), ptr_a);
        drop(wa);
        let d = dec.extract_nv12().unwrap();
        assert_eq!(Arc::as_ptr(&d), ptr_a);
        assert_eq!(d.y_plane(), &[10, 20, 30, 40, 50, 60, 70, 80]);
        assert_eq!(d.uv_plane(), &[110, 120, 130, 140]);
        drop((b, c, d));

        // 5. FrameSource host extraction (extract_nv12 / extract_yuv420p) preserves raw coded
        //    planes for all 4 rotations while standalone extract_yuv applies clockwise rotation.
        let expected_display = [
            (
                0,
                (4u32, 2u32),
                vec![10, 20, 30, 40, 50, 60, 70, 80],
                vec![110, 130],
                vec![120, 140],
            ),
            (
                90,
                (2, 4),
                vec![50, 10, 60, 20, 70, 30, 80, 40],
                vec![110, 130],
                vec![120, 140],
            ),
            (
                180,
                (4, 2),
                vec![80, 70, 60, 50, 40, 30, 20, 10],
                vec![130, 110],
                vec![140, 120],
            ),
            (
                270,
                (2, 4),
                vec![40, 80, 30, 70, 20, 60, 10, 50],
                vec![130, 110],
                vec![140, 120],
            ),
        ];
        for (rot, (exp_w, exp_h), exp_y, exp_u, exp_v) in expected_display {
            dec.rotation = rot;
            let nv = dec.extract_nv12().unwrap();
            let raw_yuv = dec.extract_yuv420p().unwrap();
            assert_eq!(nv.size(), (4, 2));
            assert_eq!(nv.y_plane(), &[10, 20, 30, 40, 50, 60, 70, 80]);
            assert_eq!(nv.uv_plane(), &[110, 120, 130, 140]);
            assert_eq!(raw_yuv.size, (4, 2));
            assert_eq!(raw_yuv.y.as_slice(), nv.y_plane());
            assert_eq!(raw_yuv.u, vec![110, 130]);
            assert_eq!(raw_yuv.v, vec![120, 140]);

            let disp = dec.extract_yuv().unwrap();
            assert_eq!((disp.width, disp.height), (exp_w, exp_h));
            assert_eq!(disp.y, exp_y);
            assert_eq!(disp.u, exp_u);
            assert_eq!(disp.v, exp_v);
        }

        // 6. Codec span label maps common codecs truthfully rather than hardcoding h264.
        assert_eq!(codec_span_label(Id::H264), "h264");
        assert_eq!(codec_span_label(Id::HEVC), "hevc");
        assert_eq!(codec_span_label(Id::AV1), "av1");
        assert_eq!(codec_span_label(Id::MJPEG), "mjpeg");
        assert_eq!(codec_span_label(Id::None), "other");
    }

    #[test]
    fn cpu_source_rejects_mixed_camera_ranges_in_both_orders() {
        let dir = tempfile::tempdir().unwrap();
        let full = dir.path().join("full.mov");
        let limited = dir.path().join("limited.mp4");
        write_mjpeg_60fps(&full);
        let config = crate::ffmpeg::encoder::EncoderConfig {
            encoder_name: Some("libx264".into()),
            ..Default::default()
        };
        let mut enc =
            crate::ffmpeg::encoder::VideoEncoder::new(&limited, 64, 64, R60, &config).unwrap();
        enc.write_nv12_frame(&[128; 64 * 64 * 3 / 2], None).unwrap();
        enc.finish().unwrap();
        for paths in [[full.clone(), limited.clone()], [limited, full]] {
            let inputs = paths.map(crate::FileInput::single);
            let err = crate::FileSource::open_host(
                &inputs,
                reco_core::calibration::FrameSync::ZERO,
                true,
            )
            .err()
            .expect("mixed range must fail");
            assert!(err.to_string().contains("color ranges differ"));
        }
    }

    #[test]
    fn runtime_espipe_seek_pts_marks_decoder_non_seekable() {
        let dir = tempfile::tempdir().unwrap();
        let backing = dir.path().join("gvfs.avi");
        write_mjpeg(&backing, 256, 256, ffmpeg::Rational(30, 1), 12, true);
        let data = std::fs::read(&backing).unwrap();
        let failures = Arc::new(AtomicUsize::new(0));
        let (_guard, ictx) =
            open_fake_gvfs_input(data, ffmpeg::error::ESPIPE, Arc::clone(&failures));
        let mut dec =
            VideoDecoder::from_input_context(ictx, None, true, false, HwDecodeTarget::default())
                .unwrap();
        assert!(dec.is_seekable());
        for _ in 0..6 {
            assert!(dec.next_frame().unwrap().is_some());
        }
        let target_pts = dec
            .frame_pts_for_timing(2, dec.stream_timing().unwrap())
            .unwrap();
        let err = dec
            .seek_pts(target_pts)
            .and_then(|()| dec.receive_frame().map(|_| ()))
            .unwrap_err();
        assert!(err.is_non_seekable(), "got {err:?}");
        assert!(!dec.is_seekable());
        let before = failures.load(Ordering::Acquire);
        assert!(before >= 1);
        assert!(dec.seek_pts(target_pts).unwrap_err().is_non_seekable());
        assert_eq!(failures.load(Ordering::Acquire), before);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn software_frame_on_hardware_accessor_is_error_not_eof() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sw.mov");
        write_mjpeg_60fps(&path);
        let mut dec = VideoDecoder::open_software(&path).unwrap();
        dec.backend = DecodeBackend::Cuda;
        assert!(matches!(
            dec.next_hw_frame(),
            Err(DecodeError::UnexpectedFrameFormat { .. })
        ));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn shared_initialization_gate_releases_after_first_result() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sw.mov");
        write_mjpeg_60fps(&path);
        let mut dec = VideoDecoder::open_software(&path).unwrap();
        let gate = Arc::new(Mutex::new(()));
        dec.pending_hw_init = Some(Arc::clone(&gate));
        dec.width += 2;
        assert!(dec.next_frame().is_err());
        assert!(dec.pending_hw_init.is_some());
        dec.width -= 2;
        assert!(dec.next_frame().unwrap().is_some());
        assert!(dec.pending_hw_init.is_none());
        assert_eq!(Arc::strong_count(&gate), 1);
    }
}
