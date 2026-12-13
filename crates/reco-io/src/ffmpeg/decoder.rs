//! Video decoder: file → YUV420P frames.
//!
//! Wraps FFmpeg's demuxer and decoder to produce YUV420P plane data
//! frame-by-frame from any video file FFmpeg can read. YUV planes are
//! uploaded directly to the GPU, eliminating CPU-side color conversion.
//!
//! ## Hardware Acceleration
//!
//! When available, the decoder uses hardware acceleration (NVDEC via CUDA,
//! or VAAPI) to offload H.264 decoding to the dedicated ASIC. Decoded
//! frames are transferred back to CPU and converted to YUV420P. Falls
//! back to software decoding transparently.

extern crate ffmpeg_next as ffmpeg;

pub mod catalog;
mod hw_frame;
mod probe;
#[cfg(all(target_os = "linux", feature = "gpu"))]
mod vaapi;

pub use catalog::{ALL_DECODE_PATHS, CameraTopology, DecodePathSpec, Platform};
#[cfg(all(target_os = "windows", feature = "gpu"))]
pub use hw_frame::D3d11Frame;
#[cfg(all(target_os = "linux", feature = "gpu"))]
pub use hw_frame::VaapiFrame;
#[cfg(all(target_os = "macos", feature = "gpu"))]
pub use hw_frame::VtFrame;
#[cfg(feature = "gpu")]
pub use hw_frame::{GpuFrame, HwFrame};
pub use hw_frame::{SharedHwDevice, create_shared_hw_device};
use hw_frame::{attach_shared_hw_device, is_hw_frame, raw_i32_to_pix_fmt, try_hwaccel};

pub(crate) use probe::{RecordingMetadata, probe_recording};
use probe::{
    is_plausible_rate, pick_frame_rate, probe_chain, recording_metadata_from_context, stream_color,
    stream_rotation,
};

use ffmpeg::Rescale;
use ffmpeg::format::{Pixel, input};
use ffmpeg::media::Type;
use ffmpeg::software::scaling::{context::Context as ScalingContext, flag::Flags as ScalingFlags};
use ffmpeg::util::frame::video::Video as VideoFrame;

// Raw FFI for hardware acceleration (not exposed by ffmpeg-next's safe API).
use ffmpeg::ffi;

// `profile_scope!` is defined and exported by `reco_core`. Using it here
// avoids maintaining a local copy.
use reco_core::profile_scope;

use std::path::{Path, PathBuf};
use std::ptr;
#[cfg(target_os = "windows")]
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Errors from the video decoder. `Clone + Send + Sync` so the
/// calibration background thread can send the full result through
/// an mpsc channel to the UI thread with the typed error preserved.
/// `ffmpeg::Error` is not `Clone`, so it is stringified at the
/// `From` boundary.
#[derive(Debug, Clone, Error)]
pub enum DecodeError {
    /// FFmpeg error (text message; original `ffmpeg::Error` is
    /// stringified at the `From` boundary because it is not `Clone`).
    #[error("FFmpeg: {0}")]
    Ffmpeg(String),

    /// The underlying input stream does not support random seeking
    /// (for example a pipe, FIFO, or non-seekable GVFS/FUSE mount).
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

    /// Pixel format conversion failed.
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
    /// Whether this error indicates that random seeking is unsupported by the
    /// underlying stream or filesystem (e.g. `ESPIPE`, `EOPNOTSUPP`, `ENOSYS`).
    pub fn is_non_seekable(&self) -> bool {
        matches!(self, Self::NonSeekable(_))
    }
}

impl From<ffmpeg::Error> for DecodeError {
    fn from(e: ffmpeg::Error) -> Self {
        Self::Ffmpeg(e.to_string())
    }
}

/// Whether an FFmpeg error from a seek call indicates that seeking is not
/// supported by the underlying I/O or container (such as Unix pipes/FIFOs or
/// GVFS/FUSE mounts returning `ESPIPE`, `EOPNOTSUPP`, `ENOTSUP`, or `ENOSYS`).
///
/// `AVERROR_EOF` is treated as non-seekable only when the I/O context already
/// reports `seekable == 0`, so seeking past the end of a normal seekable file
/// is not misclassified.
pub(super) fn is_non_seekable_seek_error(error: ffmpeg::Error, pb_seekable: bool) -> bool {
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
pub(super) fn is_input_seekable(input: &ffmpeg::format::context::Input) -> bool {
    // SAFETY: `input` is a live AVFormatContext owned by the caller.
    unsafe {
        let pb = (*input.as_ptr()).pb;
        !pb.is_null()
            && ((*pb).seekable & (ffi::AVIO_SEEKABLE_NORMAL | ffi::AVIO_SEEKABLE_TIME)) != 0
    }
}

/// Re-export the canonical YUV frame type from reco-core.
pub use reco_core::source::Yuv420pFrame;

/// Which decode backend is active.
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

fn decoder_threading(
    backend: DecodeBackend,
    codec: ffmpeg::codec::Id,
    live: bool,
) -> ffmpeg::threading::Config {
    // Frame threading adds latency. Live inputs use slice threading instead.
    let mut config = ffmpeg::threading::Config::kind(if live {
        ffmpeg::threading::Type::Slice
    } else {
        ffmpeg::threading::Type::Frame
    });
    config.count = match (backend, codec) {
        // FFmpeg adds a surface per active frame thread to the hardware
        // pool. Disable frame threading to keep D3D11VA's fixed texture
        // array and VA-API's surface pool at their base size.
        (DecodeBackend::D3d11va | DecodeBackend::Vaapi, _) => 1,
        // Leave room for the reference/reorder pool within NVDEC's
        // 32-surface limit for H.264.
        (DecodeBackend::Cuda, ffmpeg::codec::Id::H264) => 1,
        _ => 0,
    };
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
            unsafe {
                ffi::av_buffer_unref(&mut self.0);
            }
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
        let pkt_dts = packet.dts();
        let pkt_pts = packet.pts();
        use ffmpeg::packet::Ref as _;
        // SAFETY: `packet` is a live AVPacket owned by the caller.
        let pkt_discard = unsafe { ((*packet.as_ptr()).flags & ffi::AV_PKT_FLAG_DISCARD) != 0 };
        if pkt_discard {
            self.saw_discard = true;
        }
        if !self.seen_any {
            self.seen_any = true;
            self.in_initial_gop = true;
            self.first_dts = pkt_dts;
            self.first_pts = pkt_pts;
            if pkt_pts.is_none() {
                self.saw_missing_pts = true;
            }
            return;
        }
        if packet.is_key() {
            self.in_initial_gop = false;
            self.saw_after_kf = true;
        }
        if self.in_initial_gop {
            match (self.first_pts, pkt_pts) {
                (Some(kf_pts), Some(pts)) if pts < kf_pts => {
                    self.leading_packets = self.leading_packets.saturating_add(1);
                }
                (Some(kf_pts), Some(pts)) if pts > kf_pts => {
                    self.saw_after_kf = true;
                }
                (_, None) => {
                    self.saw_missing_pts = true;
                }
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

struct ActiveSegment {
    decoder: ffmpeg::decoder::Video,
    scaler: Option<ScalingContext>,
    input: ffmpeg::format::context::Input,
    video_stream_index: usize,
    time_base: ffmpeg::Rational,
    start_time_us: i64,
    eof_sent: bool,
    seek_verified: bool,
    post_seek: PostSeekPackets,
    backend: DecodeBackend,
    #[cfg(target_os = "windows")]
    pending_hw_init: Option<Arc<Mutex<()>>>,
    // Dropped last so `decoder` releases its reference to the hardware device first.
    hw_device_ref: OwnedHwDeviceRef,
}

impl ActiveSegment {
    fn pts_to_us(&self, raw_pts: i64, require_timestamps: bool) -> Result<i64, DecodeError> {
        if self.time_base.0 <= 0 || self.time_base.1 <= 0 {
            return Err(DecodeError::ConversionError(
                "invalid stream time base".into(),
            ));
        }
        if raw_pts == ffi::AV_NOPTS_VALUE {
            if require_timestamps {
                return Err(DecodeError::MissingTimestamp);
            }
            return Ok(0);
        }
        let timestamp = raw_pts.rescale_with(
            self.time_base,
            ffmpeg::util::mathematics::rescale::TIME_BASE,
            ffmpeg::Rounding::Zero,
        );
        // FFmpeg returns INT64_MIN when the rescaled value cannot be represented.
        if timestamp == i64::MIN {
            return Err(DecodeError::ConversionError(
                "decoded timestamp is outside the microsecond range".into(),
            ));
        }
        Ok(timestamp)
    }

    fn seek_timestamp_us(&self, secs: f64) -> Result<i64, DecodeError> {
        if self.time_base.0 <= 0 || self.time_base.1 <= 0 {
            return Err(DecodeError::ConversionError(
                "invalid stream time base".into(),
            ));
        }
        let ticks = (secs * f64::from(self.time_base.1) / f64::from(self.time_base.0)).round();
        if !ticks.is_finite() || ticks <= i64::MIN as f64 || ticks >= i64::MAX as f64 {
            return Err(DecodeError::ConversionError(
                "seek timestamp is outside the stream range".into(),
            ));
        }
        self.pts_to_us(ticks as i64, false)
    }

    fn is_seekable(&self) -> bool {
        is_input_seekable(&self.input)
    }

    fn seek_us(&mut self, ts: i64) -> Result<(), DecodeError> {
        let pb_seekable = self.is_seekable();
        if !pb_seekable {
            return Err(DecodeError::NonSeekable(
                "underlying I/O context is not seekable".into(),
            ));
        }
        self.input.seek(ts, ..ts).map_err(|err| {
            if is_non_seekable_seek_error(err, pb_seekable) {
                DecodeError::NonSeekable(err.to_string())
            } else {
                err.into()
            }
        })?;
        self.decoder.flush();
        self.eof_sent = false;
        self.post_seek = PostSeekPackets::default();
        Ok(())
    }

    fn frame_rate(&self) -> Option<ffmpeg::Rational> {
        let stream = self.input.stream(self.video_stream_index);
        let codec_rate = self.decoder.frame_rate();
        let rate = pick_frame_rate(
            stream.as_ref().map(|s| s.rate()),
            stream.as_ref().map(|s| s.avg_frame_rate()),
            codec_rate,
        )?;
        if !codec_rate.as_ref().is_some_and(is_plausible_rate) {
            log::debug!(
                "Bitstream carries no timing info (no VUI); using container frame rate {}/{}",
                rate.0,
                rate.1
            );
        }
        Some(rate)
    }
}

struct OpenedSegment {
    active: ActiveSegment,
    width: u32,
    height: u32,
    rotation: i32,
    #[cfg(feature = "gpu")]
    is_10bit: bool,
    is_full_range: bool,
    color_metadata: super::ColorMetadata,
}

enum SequentialSeekPlan {
    AlreadyPositioned,
    AdvanceInPlace,
    ReopenAndAdvance,
}

struct SingleSource {
    path: PathBuf,
    shared_device: Option<SharedHwDevice>,
    force_software: bool,
}

struct SegmentChain {
    paths: Vec<PathBuf>,
    current: usize,
    durations_us: Vec<Option<i64>>,
    current_offset_us: i64,
    last_local_pts_us: Option<i64>,
    last_frame_step_us: Option<i64>,
    shared_device: Option<SharedHwDevice>,
    force_software: bool,
}

fn stream_start_time_us(stream: &ffmpeg::Stream<'_>) -> i64 {
    let start = stream.start_time();
    let time_base = stream.time_base();
    if start == ffi::AV_NOPTS_VALUE || time_base.0 <= 0 || time_base.1 <= 0 {
        return 0;
    }
    let us = start.rescale_with(
        time_base,
        ffmpeg::util::mathematics::rescale::TIME_BASE,
        ffmpeg::Rounding::Zero,
    );
    if us == i64::MIN { 0 } else { us }
}

/// Video decoder that produces YUV420P frames from a video file.
///
/// Automatically attempts hardware-accelerated decoding (NVDEC, VA-API)
/// and falls back to software decode. In all cases, output is YUV420P
/// plane data ready for GPU upload.
///
/// # Example
///
/// ```rust,no_run
/// use reco_io::ffmpeg::decoder::VideoDecoder;
/// use std::path::Path;
///
/// let mut decoder = VideoDecoder::open(Path::new("video.mp4")).unwrap();
/// println!("Using: {}", decoder.backend());
/// while let Some(frame) = decoder.next_frame().unwrap() {
///     println!("Frame: {}x{} @ {}us", frame.width, frame.height, frame.timestamp_us);
/// }
/// ```
pub struct VideoDecoder {
    decoded_frame: VideoFrame,
    sw_frame: VideoFrame,
    converted_frame: VideoFrame,
    active: Option<ActiveSegment>,
    single_source: Option<SingleSource>,
    chain: Option<SegmentChain>,
    width: u32,
    height: u32,
    backend: DecodeBackend,
    rotation: i32,
    #[cfg(feature = "gpu")]
    is_10bit: bool,
    is_full_range: bool,
    color_metadata: super::ColorMetadata,
    color_metadata_frozen: bool,
    last_frame_color: Option<super::ColorMetadata>,
    require_timestamps: bool,
    seekable: bool,
    non_seekable_logged: bool,
    pending_frame: bool,
    last_delivered_ts_us: Option<i64>,
    reached_eof: bool,
    live_audio: Option<super::live_audio::LiveAudio>,
    y_buf: Vec<u8>,
    u_buf: Vec<u8>,
    v_buf: Vec<u8>,
}

// SAFETY: The FFmpeg contexts are only accessed from a single thread
// (the decode thread). The raw pointers are owned exclusively.
unsafe impl Send for VideoDecoder {}

impl VideoDecoder {
    /// Open a video file for decoding.
    ///
    /// Tries hardware acceleration in order: CUDA (NVDEC), VAAPI, then
    /// falls back to software decode. Hardware acceleration is transparent —
    /// the output is always YUV420P regardless of backend.
    ///
    /// Set `RECO_NO_HWACCEL=1` to force software decode (useful for benchmarking).
    pub fn open(path: &Path) -> Result<Self, DecodeError> {
        crate::init();
        let ictx = input(path)?;
        let mut decoder = Self::from_input_context(ictx)?;
        decoder.set_single_source(path, None, false);
        Ok(decoder)
    }

    /// Open with software decode, skipping the hardware-acceleration
    /// probe entirely. The typed form of `RECO_NO_HWACCEL` for callers
    /// that must not touch a GPU (e.g. `reco stitch --cpu`).
    pub fn open_software(path: &Path) -> Result<Self, DecodeError> {
        crate::init();
        let ictx = input(path)?;
        let mut decoder = Self::from_input_context_inner(ictx, None, true, false)?;
        decoder.set_single_source(path, None, true);
        Ok(decoder)
    }

    /// [`Self::open_input`] with software decode forced (see
    /// [`Self::open_software`]).
    pub fn open_input_software(input_path: &crate::FileInput) -> Result<Self, DecodeError> {
        if input_path.is_chained() {
            Self::open_chained_at(input_path.segments(), 0, None, true)
        } else {
            Self::open_software(input_path.first())
        }
    }

    /// Open from a [`FileInput`](crate::FileInput) (single file or chained segments).
    pub fn open_input(input_path: &crate::FileInput) -> Result<Self, DecodeError> {
        if input_path.is_chained() {
            Self::open_chained(input_path.segments())
        } else {
            Self::open(input_path.first())
        }
    }

    /// Probe the first segment's stream properties and validate colour across the chain.
    pub(crate) fn open_input_probe(
        source: &crate::FileInput,
        force_software: bool,
    ) -> Result<Self, DecodeError> {
        crate::init();
        let path = source.first();
        let context = input(path)?;
        let probe = if source.is_chained() {
            Some(probe_chain(source.segments(), 0, &context)?)
        } else {
            None
        };
        let mut decoder = Self::from_input_context_inner(context, None, force_software, false)?;
        if let Some(probe) = probe {
            decoder.is_full_range = probe.full_range;
            decoder.color_metadata = probe.color;
        } else {
            decoder.set_single_source(path, None, force_software);
        }
        Ok(decoder)
    }

    /// Open with a pre-created shared hw device.
    ///
    /// Both decoders in a stereo pair must share the same device so D3D11VA
    /// textures are on a single device (required by `CopySubresourceRegion`).
    pub fn open_input_with_shared_device(
        input_path: &crate::FileInput,
        shared: &SharedHwDevice,
    ) -> Result<Self, DecodeError> {
        crate::init();
        if input_path.is_chained() {
            // Chained segments must also attach the shared device so every segment
            // stays on the same D3D11 device as the staging pool.
            Self::open_chained_at(input_path.segments(), 0, Some(shared), false)
        } else {
            let p = input_path.first();
            let ictx = input(p)?;
            let mut decoder = Self::from_input_context_with_shared(ictx, shared)?;
            decoder.set_single_source(p, Some(shared), false);
            Ok(decoder)
        }
    }

    fn set_single_source(
        &mut self,
        path: &Path,
        shared: Option<&SharedHwDevice>,
        force_software: bool,
    ) {
        let shared_device = if let Some(shared) = shared {
            Some(shared.new_ref())
        } else {
            self.active.as_ref().and_then(|active| {
                SharedHwDevice::from_device_ref(active.hw_device_ref.as_ptr(), active.backend)
            })
        };
        let force_software = force_software || self.backend == DecodeBackend::Software;
        self.single_source = Some(SingleSource {
            path: path.to_path_buf(),
            shared_device,
            force_software,
        });
    }

    fn from_input_context(ictx: ffmpeg::format::context::Input) -> Result<Self, DecodeError> {
        Self::from_input_context_inner(ictx, None, false, false)
    }

    fn from_input_context_with_shared(
        ictx: ffmpeg::format::context::Input,
        shared: &SharedHwDevice,
    ) -> Result<Self, DecodeError> {
        Self::from_input_context_inner(ictx, Some(shared), false, false)
    }

    pub(crate) fn from_live_input(
        input: ffmpeg::format::context::Input,
        software: bool,
        audio: Option<super::live_audio::LiveAudio>,
    ) -> Result<Self, DecodeError> {
        let mut decoder = Self::from_input_context_inner(input, None, software, true)?;
        decoder.live_audio = audio;
        Ok(decoder)
    }

    fn open_segment_context(
        ictx: ffmpeg::format::context::Input,
        shared_device: Option<&SharedHwDevice>,
        force_software: bool,
        live: bool,
    ) -> Result<OpenedSegment, DecodeError> {
        let stream = ictx
            .streams()
            .best(Type::Video)
            .ok_or(DecodeError::NoVideoStream)?;
        let video_stream_index = stream.index();
        let time_base = stream.time_base();
        let start_time_us = stream_start_time_us(&stream);

        let mut context = ffmpeg::codec::context::Context::from_parameters(stream.parameters())?;
        let (backend, raw_device_ref) = if force_software {
            log::info!("Software decode: forced by the caller");
            (DecodeBackend::Software, ptr::null_mut())
        } else if std::env::var("RECO_NO_HWACCEL").is_ok() {
            log::info!("Hardware acceleration disabled via RECO_NO_HWACCEL");
            (DecodeBackend::Software, ptr::null_mut())
        } else if let Some(shared) = shared_device {
            attach_shared_hw_device(&mut context, shared)
        } else {
            try_hwaccel(&mut context)
        };
        let hw_device_ref = OwnedHwDeviceRef(raw_device_ref);

        context.set_threading(decoder_threading(backend, context.id(), live));
        if backend == DecodeBackend::Vaapi {
            // Reserve extra VA surfaces so frames retained in the decode queue
            // and DmaBufCompletion worker do not exhaust libva's surface pool.
            // SAFETY: `context` owns a live `AVCodecContext` before avcodec_open2.
            unsafe {
                (*context.as_mut_ptr()).extra_hw_frames = 8;
            }
        }
        let decoder = context.decoder().video()?;

        let width = decoder.width();
        let height = decoder.height();

        if live
            && (width > reco_core::calibration::MAX_DIM || height > reco_core::calibration::MAX_DIM)
        {
            return Err(DecodeError::ConversionError(format!(
                "invalid live input dimensions {width}x{height}"
            )));
        }

        // YUV420P chroma subsampling requires even dimensions.
        if width % 2 != 0 || height % 2 != 0 {
            return Err(DecodeError::OddDimensions { width, height });
        }

        // Read rotation from stream side data (display matrix).
        // Common with DJI cameras that store upside-down video with rotation=-180.
        // Uses ffmpeg-next's safe side_data() iterator which handles both
        // FFmpeg <7 (stream side data) and FFmpeg 8+ (codecpar coded_side_data).
        let rotation = stream_rotation(&stream);

        if rotation != 0 {
            log::info!("Stream has rotation={rotation} degrees, will apply to decoded frames");
        }

        // Detect 10-bit source from the codec parameters pixel format.
        // NVDEC reports Pixel::CUDA as its format, but the underlying surface is
        // P010 when the source is 10-bit HEVC (e.g. DJI Action 4). We check the
        // original stream parameters before hwaccel overrides the format.
        #[cfg(feature = "gpu")]
        let is_10bit = {
            let raw_codecpar = unsafe { &*stream.parameters().as_ptr() };
            let format_i32 = raw_codecpar.format;
            // Validate the pixel format via FFmpeg before converting to the
            // Rust enum. av_pix_fmt_desc_get returns NULL for unknown/invalid
            // format values, letting us avoid transmute on out-of-range i32.
            let desc = unsafe { ffi::av_pix_fmt_desc_get(raw_i32_to_pix_fmt(format_i32)) };
            if desc.is_null() {
                log::warn!("Unknown pixel format {format_i32}, assuming 8-bit");
                false
            } else {
                let pixel = Pixel::from(raw_i32_to_pix_fmt(format_i32));
                let is_10 = matches!(
                    pixel,
                    Pixel::YUV420P10LE | Pixel::YUV420P10BE | Pixel::P010LE | Pixel::P010BE
                );
                if is_10 {
                    log::debug!(
                        "Source is 10-bit ({pixel:?}), GPU textures will use R16Unorm/Rg16Unorm"
                    );
                }
                is_10
            }
        };

        let (is_full_range, color_metadata) = stream_color(&stream);
        if is_full_range {
            log::debug!("Source is full-range YUV");
        }
        if !color_metadata.is_empty() {
            log::debug!("Source colour metadata: {color_metadata}");
        }

        log::debug!(
            "Decoder: {}x{} {:?}, time_base={}/{}, backend={}",
            width,
            height,
            decoder.format(),
            time_base.0,
            time_base.1,
            backend,
        );

        let active = ActiveSegment {
            decoder,
            scaler: None,
            input: ictx,
            video_stream_index,
            time_base,
            start_time_us,
            eof_sent: false,
            seek_verified: false,
            post_seek: PostSeekPackets::default(),
            backend,
            #[cfg(target_os = "windows")]
            pending_hw_init: if backend == DecodeBackend::D3d11va {
                shared_device.map(|shared| Arc::clone(&shared.decoder_init))
            } else {
                None
            },
            hw_device_ref,
        };

        Ok(OpenedSegment {
            active,
            width,
            height,
            rotation,
            #[cfg(feature = "gpu")]
            is_10bit,
            is_full_range,
            color_metadata,
        })
    }

    fn from_input_context_inner(
        ictx: ffmpeg::format::context::Input,
        shared_device: Option<&SharedHwDevice>,
        force_software: bool,
        live: bool,
    ) -> Result<Self, DecodeError> {
        let opened = Self::open_segment_context(ictx, shared_device, force_software, live)?;
        let y_size = opened.width as usize * opened.height as usize;
        let uv_size = (opened.width as usize / 2) * (opened.height as usize / 2);
        let backend = opened.active.backend;
        let seekable = opened.active.is_seekable();

        Ok(Self {
            decoded_frame: VideoFrame::empty(),
            sw_frame: VideoFrame::empty(),
            converted_frame: VideoFrame::empty(),
            active: Some(opened.active),
            single_source: None,
            chain: None,
            width: opened.width,
            height: opened.height,
            backend,
            rotation: opened.rotation,
            #[cfg(feature = "gpu")]
            is_10bit: opened.is_10bit,
            is_full_range: opened.is_full_range,
            color_metadata: opened.color_metadata,
            color_metadata_frozen: !live,
            last_frame_color: None,
            require_timestamps: live,
            seekable,
            non_seekable_logged: false,
            pending_frame: false,
            last_delivered_ts_us: None,
            reached_eof: false,
            live_audio: None,
            y_buf: Vec::with_capacity(y_size),
            u_buf: Vec::with_capacity(uv_size),
            v_buf: Vec::with_capacity(uv_size),
        })
    }

    /// Open multiple video segments as a single continuous stream.
    ///
    /// Decodes each segment sequentially with a fresh per-segment decoder while
    /// reusing the hardware device context, rebasing timestamps across segment
    /// boundaries, and seeking directly into the target segment.
    pub fn open_chained(paths: &[PathBuf]) -> Result<Self, DecodeError> {
        Self::open_chained_at(paths, 0, None, false)
    }

    /// Open a chain of segments starting directly at `start_segment`.
    ///
    /// A stereo pair's chained decoders must share the same D3D11 device when
    /// `shared` is provided so every segment decodes onto the staging pool's
    /// device. When `shared` is `None`, the hardware device created for the
    /// initial segment is retained and reused across subsequent segments.
    pub(crate) fn open_chained_at(
        paths: &[PathBuf],
        start_segment: usize,
        shared: Option<&SharedHwDevice>,
        force_software: bool,
    ) -> Result<Self, DecodeError> {
        crate::init();

        if paths.len() <= 1 {
            let p = paths.first().map(|p| p.as_path()).unwrap_or(Path::new(""));
            return match shared {
                Some(s) => {
                    let mut decoder = Self::from_input_context_with_shared(input(p)?, s)?;
                    decoder.set_single_source(p, Some(s), false);
                    Ok(decoder)
                }
                None if force_software => Self::open_software(p),
                None => Self::open(p),
            };
        }

        let start = start_segment.min(paths.len() - 1);
        let ictx = input(&paths[start])?;
        let probe = probe_chain(paths, start, &ictx)?;
        let mut dec = Self::from_input_context_inner(ictx, shared, force_software, false)?;
        dec.is_full_range = probe.full_range;
        dec.color_metadata = probe.color;

        let active = dec.active_ref()?;
        let shared_device = if let Some(shared) = shared {
            Some(shared.new_ref())
        } else {
            SharedHwDevice::from_device_ref(active.hw_device_ref.as_ptr(), active.backend)
        };
        let start_offset_us = if start == 0 {
            active.start_time_us
        } else {
            probe.durations_us[..start]
                .iter()
                .try_fold(0_i64, |acc, d| {
                    d.filter(|&v| v > 0).and_then(|v| acc.checked_add(v))
                })
                .unwrap_or(0)
        };
        let chain_force_software = force_software || active.backend == DecodeBackend::Software;
        log::info!(
            "Chained decode: {} segments (starting at segment {}, backend={})",
            paths.len(),
            start,
            active.backend,
        );
        dec.chain = Some(SegmentChain {
            paths: paths.to_vec(),
            current: start,
            durations_us: probe.durations_us,
            current_offset_us: start_offset_us,
            last_local_pts_us: None,
            last_frame_step_us: None,
            shared_device,
            force_software: chain_force_software,
        });
        Ok(dec)
    }

    fn active_ref(&self) -> Result<&ActiveSegment, DecodeError> {
        self.active
            .as_ref()
            .ok_or_else(|| DecodeError::Ffmpeg("no active decoder segment".into()))
    }

    fn active_mut(&mut self) -> Result<&mut ActiveSegment, DecodeError> {
        self.active
            .as_mut()
            .ok_or_else(|| DecodeError::Ffmpeg("no active decoder segment".into()))
    }

    fn validate_reopened_segment(&self, opened: &OpenedSegment) -> Result<(), DecodeError> {
        if opened.width != self.width || opened.height != self.height {
            return Err(DecodeError::ConversionError(format!(
                "decoded dimensions changed from {}x{} to {}x{}",
                self.width, self.height, opened.width, opened.height
            )));
        }
        if opened.rotation != self.rotation {
            return Err(DecodeError::ConversionError(format!(
                "decoded rotation changed from {} to {}",
                self.rotation, opened.rotation
            )));
        }
        #[cfg(feature = "gpu")]
        if opened.is_10bit != self.is_10bit {
            return Err(DecodeError::ConversionError(
                "decoded bit depth changed; the source requires a fixed pixel format".into(),
            ));
        }
        if opened.is_full_range != self.is_full_range {
            return Err(DecodeError::ConversionError(
                "decoded color range changed; the source requires a fixed range".into(),
            ));
        }
        match self
            .color_metadata
            .matches_description(opened.color_metadata)
        {
            Ok(true) => Ok(()),
            Ok(false) => Err(DecodeError::ConversionError(format!(
                "decoded color metadata changed under a fixed source description (opening: {}; segment: {})",
                self.color_metadata, opened.color_metadata
            ))),
            Err(reason) => Err(DecodeError::ConversionError(format!(
                "decoded color metadata changed under a fixed source description (opening: {}; segment: {}): {reason}",
                self.color_metadata, opened.color_metadata
            ))),
        }
    }

    /// Reopen a single-file decoder from the beginning of the stream so a
    /// non-seekable input can recover from backward or failed seeks.
    fn reopen_single_file(&mut self) -> Result<(), DecodeError> {
        let (path, force_software) = {
            let source = self.single_source.as_ref().ok_or_else(|| {
                DecodeError::NonSeekable(
                    "cannot reopen non-seekable stream without a file path".into(),
                )
            })?;
            (source.path.clone(), source.force_software)
        };

        // Release hardware decode surfaces before opening the replacement context.
        self.active = None;
        self.decoded_frame = VideoFrame::empty();
        self.sw_frame = VideoFrame::empty();
        self.converted_frame = VideoFrame::empty();
        self.last_frame_color = None;
        self.pending_frame = false;
        self.last_delivered_ts_us = None;
        self.reached_eof = false;

        let ictx = input(&path)?;
        let shared = self
            .single_source
            .as_ref()
            .and_then(|source| source.shared_device.as_ref());
        let opened = Self::open_segment_context(ictx, shared, force_software, false)?;
        self.validate_reopened_segment(&opened)?;
        self.seekable = self.seekable && opened.active.is_seekable();
        self.active = Some(opened.active);
        Ok(())
    }

    /// Release the active segment before opening `index` so hardware decode
    /// surfaces are freed prior to allocating the next segment's pool.
    fn open_segment_index(&mut self, index: usize, offset_us: i64) -> Result<(), DecodeError> {
        self.active = None;
        self.decoded_frame = VideoFrame::empty();
        self.sw_frame = VideoFrame::empty();
        self.converted_frame = VideoFrame::empty();
        self.last_frame_color = None;
        self.pending_frame = false;
        self.last_delivered_ts_us = None;
        self.reached_eof = false;

        let (path, force_software) = {
            let chain = self
                .chain
                .as_mut()
                .ok_or_else(|| DecodeError::Ffmpeg("no chained segments configured".into()))?;
            chain.current = index;
            chain.current_offset_us = offset_us;
            chain.last_local_pts_us = None;
            chain.last_frame_step_us = None;
            (chain.paths[index].clone(), chain.force_software)
        };

        let ictx = input(&path)?;
        let shared = self
            .chain
            .as_ref()
            .and_then(|chain| chain.shared_device.as_ref());
        let opened = Self::open_segment_context(ictx, shared, force_software, false)?;
        self.validate_reopened_segment(&opened)?;

        if index == 0
            && let Some(chain) = &mut self.chain
        {
            chain.current_offset_us = opened.active.start_time_us;
        }
        self.seekable = self.seekable && opened.active.is_seekable();
        self.active = Some(opened.active);
        Ok(())
    }

    fn advance_segment(&mut self) -> Result<bool, DecodeError> {
        let Some((next_index, next_offset_us)) = self.next_segment_offset() else {
            return Ok(false);
        };
        log::debug!(
            "Chained decode: advancing to segment {next_index} at offset {next_offset_us}us"
        );
        self.open_segment_index(next_index, next_offset_us)?;
        Ok(true)
    }

    fn next_segment_offset(&self) -> Option<(usize, i64)> {
        let chain = self.chain.as_ref()?;
        let next_index = chain.current + 1;
        if next_index >= chain.paths.len() {
            return None;
        }
        let observed_min_us = chain.last_local_pts_us.map(|last| {
            let step = chain
                .last_frame_step_us
                .or_else(|| {
                    self.frame_rate().map(|r| {
                        1_i64.rescale_with(
                            r.invert(),
                            ffmpeg::util::mathematics::rescale::TIME_BASE,
                            ffmpeg::Rounding::Zero,
                        )
                    })
                })
                .unwrap_or(1)
                .max(1);
            last.saturating_add(step)
        });
        let seg_duration_us = match (chain.durations_us[chain.current], observed_min_us) {
            (Some(d), Some(min_d)) if d > 0 => d.max(min_d),
            (Some(d), None) if d > 0 => d,
            (_, Some(min_d)) => min_d.max(0),
            _ => 0,
        };
        Some((
            next_index,
            chain.current_offset_us.saturating_add(seg_duration_us),
        ))
    }

    /// Index of the currently active segment (`0` for single-file inputs).
    pub(crate) fn segment_index(&self) -> usize {
        self.chain.as_ref().map_or(0, |chain| chain.current)
    }

    /// Which decode backend is active.
    pub fn backend(&self) -> DecodeBackend {
        self.backend
    }

    /// Frame width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// GPU pixel format for zero-copy shared textures.
    ///
    /// Returns `GpuPixelFormat::P010` for 10-bit sources (R16Unorm/Rg16Unorm)
    /// or `GpuPixelFormat::Nv12` for 8-bit (R8Unorm/Rg8Unorm).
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

    /// Source colourimetry metadata (primaries, transfer characteristics, matrix) from stream headers.
    pub fn color_metadata(&self) -> super::ColorMetadata {
        self.color_metadata
    }

    /// Rotation from stream metadata (0, 90, 180, 270 degrees).
    ///
    /// The CPU decode path applies this by reversing buffers in `extract_yuv`.
    /// The GPU zero-copy path must apply it in the shader (UV flip).
    pub fn rotation(&self) -> i32 {
        self.rotation
    }

    /// Frame rate as an FFmpeg rational (numerator/denominator), or `None` if unavailable.
    ///
    /// Probes the container stream first (`r_frame_rate`, then `avg_frame_rate`), then codec timing. Missing or unusable timing is not replaced by an assumed rate.
    pub fn frame_rate(&self) -> Option<ffmpeg::Rational> {
        self.active.as_ref()?.frame_rate()
    }

    /// Frame rate as frames per second, or `None` if unavailable.
    pub fn fps(&self) -> Option<f64> {
        self.frame_rate().map(|r| r.0 as f64 / r.1 as f64)
    }

    /// Video duration in seconds, or `None` if unknown.
    pub fn duration_secs(&self) -> Option<f64> {
        if let Some(chain) = &self.chain {
            let total_us = chain.durations_us.iter().try_fold(0_i64, |acc, d| {
                d.filter(|&v| v > 0).and_then(|v| acc.checked_add(v))
            })?;
            return (total_us > 0)
                .then_some(total_us as f64 / f64::from(ffmpeg::ffi::AV_TIME_BASE));
        }
        let dur = self.active.as_ref()?.input.duration();
        if dur > 0 {
            // FFmpeg reports duration in AV_TIME_BASE units (microseconds).
            Some(dur as f64 / f64::from(ffmpeg::ffi::AV_TIME_BASE))
        } else {
            None
        }
    }

    /// Whether the active input stream supports random seeking.
    ///
    /// Returns `false` when FFmpeg reports a non-seekable `AVIOContext` (such
    /// as a pipe, FIFO, or GVFS/FUSE mount without random-access seek) or
    /// after a seek has failed with a non-seekable error (`ESPIPE`,
    /// `EOPNOTSUPP`, `ENOSYS`).
    pub fn is_seekable(&self) -> bool {
        self.seekable && self.active.as_ref().is_some_and(ActiveSegment::is_seekable)
    }

    /// Extract container metadata from the currently open input without reopening it.
    pub(crate) fn recording_metadata(&self) -> Result<RecordingMetadata, DecodeError> {
        let active = self.active_ref()?;
        recording_metadata_from_context(&active.input)
    }

    fn mark_non_seekable(&mut self, reason: &str) {
        self.seekable = false;
        if !self.non_seekable_logged {
            self.non_seekable_logged = true;
            log::warn!(
                "Input stream is not seekable ({reason}); falling back to sequential decode for seeks"
            );
        }
    }

    fn reset_seek_position_state(&mut self) {
        self.pending_frame = false;
        self.last_delivered_ts_us = None;
        self.reached_eof = false;
        self.last_frame_color = None;
        if let Some(chain) = &mut self.chain {
            chain.last_local_pts_us = None;
            chain.last_frame_step_us = None;
        }
    }

    /// Advance sequentially until the next decoded frame has timestamp `>= target_us`
    /// and retain it as `pending_frame`, or stop at EOF.
    fn advance_to_timestamp_us(&mut self, target_us: i64) -> Result<(), DecodeError> {
        while self.receive_frame_inner()? {
            let ts = self.frame_timestamp_us()?;
            if ts >= target_us {
                self.pending_frame = true;
                return Ok(());
            }
            self.last_delivered_ts_us = Some(ts);
        }
        self.reached_eof = true;
        Ok(())
    }

    /// Decide whether the current sequential decoder position is already at
    /// `target_us`, can advance forward in place without reopening, or must
    /// reopen from the start because it has already passed `target_us` or hit EOF.
    fn prepare_forward_sequential_seek(
        &mut self,
        secs: f64,
        target_us: i64,
    ) -> Result<SequentialSeekPlan, DecodeError> {
        if self.reached_eof {
            return Ok(SequentialSeekPlan::ReopenAndAdvance);
        }
        if self.pending_frame {
            let pending_ts = self.frame_timestamp_us()?;
            if pending_ts == target_us {
                self.last_frame_color = None;
                return Ok(SequentialSeekPlan::AlreadyPositioned);
            }
            if pending_ts < target_us {
                self.pending_frame = false;
                self.last_delivered_ts_us = Some(pending_ts);
                self.last_frame_color = None;
                return Ok(SequentialSeekPlan::AdvanceInPlace);
            }
            return Ok(SequentialSeekPlan::ReopenAndAdvance);
        }
        match self.last_delivered_ts_us {
            None => {
                self.last_frame_color = None;
                if secs <= 0.0 {
                    Ok(SequentialSeekPlan::AlreadyPositioned)
                } else {
                    Ok(SequentialSeekPlan::AdvanceInPlace)
                }
            }
            Some(last_ts) if secs > 0.0 && last_ts < target_us => {
                self.last_frame_color = None;
                Ok(SequentialSeekPlan::AdvanceInPlace)
            }
            Some(_) => Ok(SequentialSeekPlan::ReopenAndAdvance),
        }
    }

    fn seek_sequential_single(&mut self, secs: f64, target_us: i64) -> Result<(), DecodeError> {
        match self.prepare_forward_sequential_seek(secs, target_us)? {
            SequentialSeekPlan::AlreadyPositioned => Ok(()),
            SequentialSeekPlan::AdvanceInPlace => self.advance_to_timestamp_us(target_us),
            SequentialSeekPlan::ReopenAndAdvance => {
                self.reopen_single_file()?;
                if secs > 0.0 {
                    self.advance_to_timestamp_us(target_us)?;
                }
                Ok(())
            }
        }
    }

    /// Verify the first FFmpeg seek on an active segment actually repositioned
    /// the stream.
    ///
    /// Demuxers like `mov` defer `avio_seek` until the next `av_read_frame`,
    /// while demuxers like `matroska` ignore a failed `avio_seek` and return
    /// success without moving the stream. Decoding one frame into
    /// `pending_frame` catches both without extra decode work on the caller's
    /// next `next_frame()`.
    fn verify_seek_landed(
        &mut self,
        prev_ts_us: Option<i64>,
        target_us: i64,
        base_offset_us: i64,
    ) -> Result<bool, DecodeError> {
        if self.active_ref()?.seek_verified || (prev_ts_us.is_none() && target_us <= base_offset_us)
        {
            return Ok(true);
        }
        match self.receive_active_frame() {
            Ok(true) => {
                self.record_chain_frame_pts()?;
                let landed_ts = self.frame_timestamp_us()?;
                let backward = prev_ts_us.is_some_and(|prev| target_us <= prev);
                if backward && prev_ts_us.is_some_and(|prev| landed_ts > prev) {
                    self.mark_non_seekable("seek did not reposition stream");
                    return Ok(false);
                }
                self.pending_frame = true;
                if backward || landed_ts > base_offset_us {
                    self.active_mut()?.seek_verified = true;
                }
                Ok(true)
            }
            Ok(false) => {
                if prev_ts_us.is_some_and(|prev| target_us <= prev) {
                    self.mark_non_seekable("backward seek landed at EOF");
                    return Ok(false);
                }
                if self.chain.is_none() {
                    self.reached_eof = true;
                }
                Ok(true)
            }
            Err(DecodeError::NonSeekable(_)) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Seek to approximately the given timestamp in seconds.
    ///
    /// Seeks to the nearest keyframe before the target time, then the
    /// caller should call `next_frame()` to advance to the exact frame.
    /// Flushes the decoder so that subsequent frames are decoded fresh.
    ///
    /// On non-seekable streams (for example pipes, FIFOs, or GVFS mounts
    /// returning `ESPIPE`), falls back to sequential decoding: forward seeks
    /// stay on the active stream, while backward or failed seeks reopen the
    /// source from the beginning and advance to the target timestamp.
    pub fn seek_to_secs(&mut self, secs: f64) -> Result<(), DecodeError> {
        if !secs.is_finite() {
            return Err(DecodeError::ConversionError(
                "seek timestamp is outside the stream range".into(),
            ));
        }
        if self.chain.is_none() {
            let (ts, base_offset_us) = {
                let active = self.active_ref()?;
                (active.seek_timestamp_us(secs)?, active.start_time_us)
            };
            if !self.is_seekable() {
                self.mark_non_seekable("I/O context is not seekable");
                return self.seek_sequential_single(secs, ts);
            }
            let prev_ts_us = self.last_delivered_ts_us;
            match self.active_mut()?.seek_us(ts) {
                Ok(()) => {
                    self.reset_seek_position_state();
                    if self.verify_seek_landed(prev_ts_us, ts, base_offset_us)? {
                        return Ok(());
                    }
                    self.reopen_single_file()?;
                    if secs > 0.0 {
                        self.advance_to_timestamp_us(ts)?;
                    }
                    return Ok(());
                }
                Err(DecodeError::NonSeekable(reason)) => {
                    self.mark_non_seekable(&reason);
                    // A failed FFmpeg seek may have flushed or corrupted demuxer
                    // state, so reopen cleanly before advancing sequentially.
                    self.reopen_single_file()?;
                    if secs > 0.0 {
                        self.advance_to_timestamp_us(ts)?;
                    }
                    return Ok(());
                }
                Err(error) => return Err(error),
            }
        }

        let target_us_f64 = (secs * f64::from(ffi::AV_TIME_BASE)).round();
        if !target_us_f64.is_finite()
            || target_us_f64 <= i64::MIN as f64
            || target_us_f64 >= i64::MAX as f64
        {
            return Err(DecodeError::ConversionError(
                "seek timestamp is outside the stream range".into(),
            ));
        }
        let target_us = target_us_f64 as i64;

        let target_segment = {
            let chain = self.chain.as_ref().expect("checked above");
            if target_us <= 0 {
                Ok((0usize, 0_i64))
            } else {
                let mut offset_us = 0_i64;
                let mut chosen = Ok((chain.paths.len() - 1, 0_i64));
                for (index, &duration) in chain.durations_us.iter().enumerate() {
                    if index + 1 == chain.paths.len() {
                        chosen = Ok((index, offset_us));
                        break;
                    }
                    let Some(dur) = duration.filter(|&d| d > 0) else {
                        chosen = Err(DecodeError::ConversionError(
                            "cannot seek across chained segments with unknown duration".into(),
                        ));
                        break;
                    };
                    let next_offset = offset_us.saturating_add(dur);
                    if target_us < next_offset {
                        chosen = Ok((index, offset_us));
                        break;
                    }
                    offset_us = next_offset;
                }
                chosen
            }
        };

        let (target_index, seg_offset_us) = match target_segment {
            Ok(target) => target,
            Err(_) if !self.is_seekable() => {
                self.mark_non_seekable("I/O context is not seekable");
                match self.prepare_forward_sequential_seek(secs, target_us)? {
                    SequentialSeekPlan::AlreadyPositioned => return Ok(()),
                    SequentialSeekPlan::AdvanceInPlace => {
                        return self.advance_to_timestamp_us(target_us);
                    }
                    SequentialSeekPlan::ReopenAndAdvance => {
                        self.open_segment_index(0, 0)?;
                        if secs > 0.0 {
                            self.advance_to_timestamp_us(target_us)?;
                        }
                        return Ok(());
                    }
                }
            }
            Err(error) => return Err(error),
        };

        let same_segment = self.active.is_some()
            && self
                .chain
                .as_ref()
                .is_some_and(|chain| chain.current == target_index);

        let local_secs = if target_index == 0 {
            secs
        } else {
            (secs - seg_offset_us as f64 / f64::from(ffi::AV_TIME_BASE)).max(0.0)
        };

        if same_segment {
            let (ts, target_global_us, base_offset_us) = {
                let active = self.active_ref()?;
                let local_ts = active.seek_timestamp_us(local_secs)?;
                let seek_ts = if target_index > 0 {
                    local_ts.saturating_add(active.start_time_us)
                } else {
                    local_ts
                };
                let global_ts = if target_index > 0 {
                    seg_offset_us.saturating_add(local_ts)
                } else {
                    local_ts
                };
                let base_offset = if target_index > 0 {
                    seg_offset_us
                } else {
                    active.start_time_us
                };
                (seek_ts, global_ts, base_offset)
            };
            if !self.is_seekable() {
                self.mark_non_seekable("I/O context is not seekable");
                return match self.prepare_forward_sequential_seek(local_secs, target_global_us)? {
                    SequentialSeekPlan::AlreadyPositioned => Ok(()),
                    SequentialSeekPlan::AdvanceInPlace => {
                        self.advance_to_timestamp_us(target_global_us)
                    }
                    SequentialSeekPlan::ReopenAndAdvance => {
                        self.open_segment_index(target_index, seg_offset_us)?;
                        if local_secs > 0.0 {
                            self.advance_to_timestamp_us(target_global_us)?;
                        }
                        Ok(())
                    }
                };
            }
            let prev_ts_us = self.last_delivered_ts_us;
            match self.active_mut()?.seek_us(ts) {
                Ok(()) => {
                    self.reset_seek_position_state();
                    if self.verify_seek_landed(prev_ts_us, target_global_us, base_offset_us)? {
                        return Ok(());
                    }
                    self.open_segment_index(target_index, seg_offset_us)?;
                    if local_secs > 0.0 {
                        self.advance_to_timestamp_us(target_global_us)?;
                    }
                    return Ok(());
                }
                Err(DecodeError::NonSeekable(reason)) => {
                    self.mark_non_seekable(&reason);
                    self.open_segment_index(target_index, seg_offset_us)?;
                    if local_secs > 0.0 {
                        self.advance_to_timestamp_us(target_global_us)?;
                    }
                    return Ok(());
                }
                Err(error) => return Err(error),
            }
        }

        self.open_segment_index(target_index, seg_offset_us)?;
        if local_secs > 0.0 {
            let (seek_ts, target_global_us, base_offset_us) = {
                let active = self.active_ref()?;
                let local_ts = active.seek_timestamp_us(local_secs)?;
                let seek_ts = if target_index > 0 {
                    local_ts.saturating_add(active.start_time_us)
                } else {
                    local_ts
                };
                let global_ts = if target_index > 0 {
                    seg_offset_us.saturating_add(local_ts)
                } else {
                    local_ts
                };
                let base_offset = if target_index > 0 {
                    seg_offset_us
                } else {
                    active.start_time_us
                };
                (seek_ts, global_ts, base_offset)
            };
            if !self.is_seekable() {
                self.mark_non_seekable("I/O context is not seekable");
                self.advance_to_timestamp_us(target_global_us)?;
                return Ok(());
            }
            match self.active_mut()?.seek_us(seek_ts) {
                Ok(()) => {
                    if !self.verify_seek_landed(None, target_global_us, base_offset_us)? {
                        self.open_segment_index(target_index, seg_offset_us)?;
                        self.advance_to_timestamp_us(target_global_us)?;
                    }
                }
                Err(DecodeError::NonSeekable(reason)) => {
                    self.mark_non_seekable(&reason);
                    self.open_segment_index(target_index, seg_offset_us)?;
                    self.advance_to_timestamp_us(target_global_us)?;
                }
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    pub(crate) fn stream_timing(&self) -> Option<StreamTiming> {
        let active = self.active.as_ref()?;
        let stream = active.input.stream(active.video_stream_index)?;
        let rate = active.frame_rate()?;
        if rate.0 <= 0 || rate.1 <= 0 || active.time_base.0 <= 0 || active.time_base.1 <= 0 {
            return None;
        }
        let start_pts = stream.start_time();
        if start_pts == ffi::AV_NOPTS_VALUE {
            return None;
        }
        // Distinct ordinals must map to distinct stream timestamps.
        let ticks_per_frame = f64::from(rate.invert()) / f64::from(active.time_base);
        if !ticks_per_frame.is_finite() || ticks_per_frame < 1.0 {
            return None;
        }
        let frame_ticks = 1_i64.rescale(rate.invert(), active.time_base);
        if frame_ticks == i64::MIN {
            return None;
        }
        Some(StreamTiming {
            rate,
            start_pts,
            frame_ticks: frame_ticks.max(1),
        })
    }

    pub(crate) fn frame_pts_for_timing(&self, frame: u64, timing: StreamTiming) -> Option<i64> {
        let active = self.active.as_ref()?;
        let offset = i64::try_from(frame)
            .ok()?
            .rescale(timing.rate.invert(), active.time_base);
        if offset == i64::MIN {
            return None;
        }
        timing
            .start_pts
            .checked_add(offset)
            .filter(|&pts| pts != ffi::AV_NOPTS_VALUE)
    }

    /// Frame count when the active demuxer provides a complete, non-discarding
    /// per-frame `AVIndexEntry` table (e.g. MP4/MOV/AVI without edit-list trim).
    pub(crate) fn full_frame_index_count(&self) -> Option<u64> {
        let active = self.active.as_ref()?;
        let stream = active.input.stream(active.video_stream_index)?;
        probe::stream_full_frame_index_count(&stream)
    }

    /// Return `(keyframe_index, keyframe_dts)` for the latest keyframe at or before `frame`
    /// in the active stream's index table.
    pub(crate) fn index_keyframe_at_or_before(&self, frame: u64) -> Option<(u64, i64)> {
        let active = self.active.as_ref()?;
        let stream = active.input.stream(active.video_stream_index)?;
        let frame_idx = i32::try_from(frame).ok()?;
        // SAFETY: `stream` borrows a live `AVStream` owned by `active.input`.
        unsafe {
            let st_ptr = stream.as_ptr().cast_mut();
            if st_ptr.is_null() {
                return None;
            }
            let count = ffi::avformat_index_get_entries_count(st_ptr);
            if frame_idx < 0 || frame_idx >= count {
                return None;
            }
            for idx in (0..=frame_idx).rev() {
                let entry = ffi::avformat_index_get_entry(st_ptr, idx);
                if entry.is_null() {
                    return None;
                }
                let entry = &*entry;
                if entry.timestamp == ffi::AV_NOPTS_VALUE {
                    return None;
                }
                if (entry.flags() & ffi::AVINDEX_KEYFRAME) != 0 {
                    return Some((idx as u64, entry.timestamp));
                }
            }
            None
        }
    }

    /// Locate a keyframe index `<= hint_max` whose index entry timestamp equals `dts`.
    pub(crate) fn index_find_keyframe_dts(&self, dts: i64, hint_max: u64) -> Option<u64> {
        if dts == ffi::AV_NOPTS_VALUE {
            return None;
        }
        let active = self.active.as_ref()?;
        let stream = active.input.stream(active.video_stream_index)?;
        let hint_idx = i32::try_from(hint_max).ok()?;
        // SAFETY: `stream` borrows a live `AVStream` owned by `active.input`.
        unsafe {
            let st_ptr = stream.as_ptr().cast_mut();
            if st_ptr.is_null() {
                return None;
            }
            let count = ffi::avformat_index_get_entries_count(st_ptr);
            if hint_idx < 0 || hint_idx >= count {
                return None;
            }
            let hint_entry = ffi::avformat_index_get_entry(st_ptr, hint_idx);
            if !hint_entry.is_null() {
                let entry = &*hint_entry;
                if entry.timestamp == ffi::AV_NOPTS_VALUE {
                    return None;
                }
                if entry.timestamp == dts && (entry.flags() & ffi::AVINDEX_KEYFRAME) != 0 {
                    return Some(hint_max);
                }
                if dts > entry.timestamp {
                    return None;
                }
            }
            for idx in (0..hint_idx).rev() {
                let entry = ffi::avformat_index_get_entry(st_ptr, idx);
                if entry.is_null() {
                    return None;
                }
                let entry = &*entry;
                if entry.timestamp == ffi::AV_NOPTS_VALUE {
                    return None;
                }
                if entry.timestamp == dts && (entry.flags() & ffi::AVINDEX_KEYFRAME) != 0 {
                    return Some(idx as u64);
                }
                if entry.timestamp < dts {
                    return None;
                }
            }
            None
        }
    }

    pub(crate) fn post_seek_packets(&self) -> Option<PostSeekPackets> {
        self.active.as_ref().map(|active| active.post_seek)
    }

    /// Feed packets into the decoder without overwriting `self.decoded_frame`
    /// until the first post-keyframe packet (`pts > kf_pts`) or EOF has been
    /// observed, so `post_seek.leading_packets` includes every open-GOP
    /// leading packet regardless of decoder thread buffering depth.
    ///
    /// Returns `Ok(false)` if the decoder buffer fills (`EAGAIN`) or the bound
    /// is reached before seeing a post-keyframe packet; callers must treat
    /// `Ok(false)` as a signal to discard this decoder and fall back.
    pub(crate) fn feed_leading_packets(&mut self) -> Result<bool, DecodeError> {
        const MAX_EXTRA_PACKETS: usize = 32;
        let Some(active) = self.active.as_mut() else {
            return Ok(false);
        };
        if active.post_seek.first_pts.is_none() {
            return Ok(false);
        }
        let mut fed = 0usize;
        while !active.post_seek.saw_after_kf && !active.eof_sent {
            if fed >= MAX_EXTRA_PACKETS {
                return Ok(false);
            }
            let mut packet = ffmpeg::Packet::empty();
            match packet.read(&mut active.input) {
                Ok(()) if packet.stream() == active.video_stream_index => {
                    active.post_seek.record(&packet);
                    match active.decoder.send_packet(&packet) {
                        Ok(()) => fed += 1,
                        Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                            return Ok(false);
                        }
                        Err(error) => return Err(error.into()),
                    }
                }
                Ok(()) => continue,
                Err(ffmpeg::Error::Eof) => {
                    match active.decoder.send_eof() {
                        Ok(()) => active.eof_sent = true,
                        Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                            return Ok(false);
                        }
                        Err(error) => return Err(error.into()),
                    }
                    break;
                }
                Err(error) => {
                    if is_non_seekable_seek_error(error, true) {
                        let msg = error.to_string();
                        self.mark_non_seekable(&msg);
                        return Err(DecodeError::NonSeekable(msg));
                    }
                    return Err(error.into());
                }
            }
        }
        Ok(active.post_seek.saw_after_kf || active.eof_sent)
    }

    pub(crate) fn has_b_frames(&self) -> bool {
        self.active.as_ref().is_some_and(|active| {
            // SAFETY: `active.decoder` owns a live AVCodecContext.
            unsafe { (*active.decoder.as_ptr()).has_b_frames > 0 }
        })
    }

    pub(crate) fn validate_expected_layout(
        &self,
        expected_size: (u32, u32),
        expected_rotation: i32,
        #[cfg(feature = "gpu")] expected_pixel_format: reco_core::render::renderer::GpuPixelFormat,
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
        #[cfg(feature = "gpu")]
        if self.pixel_format() != expected_pixel_format {
            return Err(DecodeError::ConversionError(
                "decoded bit depth changed; the source requires a fixed pixel format".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn decoded_pts(&self) -> Option<i64> {
        self.decoded_frame.pts()
    }

    pub(crate) fn seek_stream_pts(&mut self, pts: i64) -> Result<(), DecodeError> {
        if !self.is_seekable() {
            self.mark_non_seekable("I/O context is not seekable");
            return Err(DecodeError::NonSeekable(
                "underlying I/O context is not seekable".into(),
            ));
        }
        let pb_seekable = self.active_ref()?.is_seekable();
        let result = {
            let active = self.active_mut()?;
            // SAFETY: the stream index and timestamp belong to this live input context.
            unsafe {
                ffi::av_seek_frame(
                    active.input.as_mut_ptr(),
                    active.video_stream_index as i32,
                    pts,
                    ffi::AVSEEK_FLAG_BACKWARD,
                )
            }
        };
        if result < 0 {
            let err = ffmpeg::Error::from(result);
            if is_non_seekable_seek_error(err, pb_seekable) {
                let msg = err.to_string();
                self.mark_non_seekable(&msg);
                return Err(DecodeError::NonSeekable(msg));
            }
            return Err(err.into());
        }
        let active = self.active_mut()?;
        active.decoder.flush();
        active.eof_sent = false;
        active.post_seek = PostSeekPackets::default();
        self.reset_seek_position_state();
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn probe_native_file_frames(&mut self) -> bool {
        let Some(spec) = catalog::file_zero_copy_path(self.backend) else {
            return false;
        };
        let Some(active) = self.active.as_ref() else {
            return false;
        };
        if !matches!(
            active.decoder.format(),
            Pixel::YUV420P | Pixel::YUVJ420P | Pixel::NV12 | Pixel::YUV420P10LE | Pixel::P010LE
        ) {
            return false;
        }
        let Some(codec) = active.decoder.codec() else {
            return false;
        };
        // SAFETY: FFmpeg owns the static hardware configurations of this codec.
        unsafe {
            for index in 0.. {
                let Some(config) = ffi::avcodec_get_hw_config(codec.as_ptr(), index).as_ref()
                else {
                    break;
                };
                if config.device_type == spec.hw_device_type
                    && config.pix_fmt == spec.hw_pix_fmt.into()
                {
                    // FFmpeg may pick a software pixel format after trying
                    // to initialize the hardware decoder for this stream.
                    return self
                        .receive_frame()
                        .and_then(|available| {
                            if available {
                                self.require_native(spec.backend, spec.hw_pix_fmt)?;
                            }
                            Ok(available)
                        })
                        .inspect_err(|error| log::info!("Native file decode unavailable: {error}"))
                        .unwrap_or(false);
                }
            }
        }
        false
    }

    /// Round a seek target to the stream's timestamp grid, then convert it exactly as decoded PTS.
    #[cfg(test)]
    pub(crate) fn seek_timestamp_us(&self, secs: f64) -> Result<i64, DecodeError> {
        self.active_ref()?.seek_timestamp_us(secs)
    }

    fn validate_frame_color(
        &mut self,
        frame_color: super::ColorMetadata,
    ) -> Result<(), DecodeError> {
        let previous = self.last_frame_color.unwrap_or_default();
        let changed = || {
            format!(
                "decoded color metadata changed under a fixed source description (opening: {}; previous frame: {previous}; frame: {frame_color})",
                self.color_metadata,
            )
        };
        // Stream tags can fill in fields absent from decoded frames.
        // A field observed on a frame must stay present until the decoder seeks.
        if frame_color != previous && frame_color.or(previous) != frame_color {
            return Err(DecodeError::ConversionError(changed()));
        }
        let effective_color = frame_color.or(self.color_metadata);
        if effective_color != self.color_metadata {
            match self.color_metadata.matches_description(effective_color) {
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
        self.last_frame_color = Some(frame_color);
        Ok(())
    }

    /// Receive one frame, supplying input only when the decoder requests it.
    /// A demuxer EOF starts draining; only the decoder's EOF ends a segment,
    /// and a chained decoder advances seamlessly to the next segment.
    pub(crate) fn receive_frame(&mut self) -> Result<bool, DecodeError> {
        if self.pending_frame {
            self.pending_frame = false;
            self.last_delivered_ts_us = self.frame_timestamp_us().ok();
            return Ok(true);
        }
        if self.receive_frame_inner()? {
            self.last_delivered_ts_us = self.frame_timestamp_us().ok();
            return Ok(true);
        }
        self.reached_eof = true;
        Ok(false)
    }

    fn receive_frame_inner(&mut self) -> Result<bool, DecodeError> {
        loop {
            if self.active.is_none() {
                let Some((index, offset_us)) = self
                    .chain
                    .as_ref()
                    .map(|chain| (chain.current, chain.current_offset_us))
                else {
                    return Ok(false);
                };
                self.open_segment_index(index, offset_us)?;
            }
            if self.receive_active_frame()? {
                self.record_chain_frame_pts()?;
                return Ok(true);
            }
            if !self.advance_segment()? {
                return Ok(false);
            }
        }
    }

    fn receive_active_frame(&mut self) -> Result<bool, DecodeError> {
        // D3D11 decoder profile enumeration can race on a shared device.
        // FFmpeg initializes lazily, so serialize through the first frame,
        // not just codec open. Subsequent decoding remains independent.
        #[cfg(target_os = "windows")]
        let initialization = self.active_ref()?.pending_hw_init.clone();
        #[cfg(target_os = "windows")]
        let _guard = initialization.as_ref().map(|gate| {
            // The mutex protects execution, not mutable state.
            gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
        });
        loop {
            let received = {
                profile_scope!("h264_decode");
                let active = self
                    .active
                    .as_mut()
                    .ok_or_else(|| DecodeError::Ffmpeg("no active decoder segment".into()))?;
                active.decoder.receive_frame(&mut self.decoded_frame)
            };
            match received {
                Ok(()) => {
                    let width = self.decoded_frame.width();
                    let height = self.decoded_frame.height();
                    if self.require_timestamps && (self.width == 0 || self.height == 0) {
                        if width == 0
                            || height == 0
                            || width > reco_core::calibration::MAX_DIM
                            || height > reco_core::calibration::MAX_DIM
                            || !width.is_multiple_of(2)
                            || !height.is_multiple_of(2)
                        {
                            return Err(DecodeError::ConversionError(format!(
                                "invalid initial live image dimensions {width}x{height}"
                            )));
                        }
                        // SDP need not describe image dimensions. Freeze metadata
                        // from the first actual image, before the source is published.
                        self.width = width;
                        self.height = height;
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
                    if width != self.width || height != self.height {
                        return Err(DecodeError::ConversionError(format!(
                            "decoded dimensions changed from {}x{} to {width}x{height}",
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
                    if let Some(active) = self.active.as_mut() {
                        active.pending_hw_init = None;
                    }
                    return Ok(true);
                }
                Err(ffmpeg::Error::Eof) => {
                    #[cfg(target_os = "windows")]
                    if let Some(active) = self.active.as_mut() {
                        active.pending_hw_init = None;
                    }
                    return Ok(false);
                }
                Err(ffmpeg::Error::Other { errno })
                    if errno == ffmpeg::error::EAGAIN && !self.active_ref()?.eof_sent => {}
                Err(error) => return Err(error.into()),
            }

            // PacketIter retries all non-EOF demux errors indefinitely.
            // Read directly so failures reach the caller instead.
            let active = self
                .active
                .as_mut()
                .ok_or_else(|| DecodeError::Ffmpeg("no active decoder segment".into()))?;
            loop {
                let mut packet = ffmpeg::Packet::empty();
                match packet.read(&mut active.input) {
                    Ok(()) if packet.stream() == active.video_stream_index => {
                        profile_scope!("send_packet");
                        active.post_seek.record(&packet);
                        active.decoder.send_packet(&packet)?;
                        break;
                    }
                    Ok(()) => {
                        if let Some(audio) = &self.live_audio
                            && packet.stream() == audio.stream_index
                        {
                            audio.push(packet).map_err(DecodeError::Ffmpeg)?;
                        }
                        continue;
                    }
                    Err(ffmpeg::Error::Eof) => {
                        active.decoder.send_eof()?;
                        active.eof_sent = true;
                        break;
                    }
                    Err(error) => {
                        // Demuxers like `mov` (MP4/MOV) defer `avio_seek` until
                        // the next `av_read_frame`, so illegal-seek errors can
                        // surface here right after a seek.
                        if is_non_seekable_seek_error(error, true) {
                            let msg = error.to_string();
                            self.mark_non_seekable(&msg);
                            return Err(DecodeError::NonSeekable(msg));
                        }
                        return Err(error.into());
                    }
                }
            }
        }
    }

    fn record_chain_frame_pts(&mut self) -> Result<(), DecodeError> {
        if self.chain.is_none() {
            return Ok(());
        }
        // SAFETY: `self.decoded_frame` is a live AVFrame owned by `self`.
        let raw_pts = unsafe { (*self.decoded_frame.as_ptr()).pts };
        if raw_pts == ffi::AV_NOPTS_VALUE {
            return Ok(());
        }
        let active = self.active_ref()?;
        if let Ok(pts_us) = active.pts_to_us(raw_pts, false) {
            let local_us = pts_us.saturating_sub(active.start_time_us);
            if let Some(chain) = &mut self.chain {
                if let Some(prev) = chain.last_local_pts_us {
                    let delta = local_us.saturating_sub(prev);
                    if delta > 0 {
                        chain.last_frame_step_us = Some(delta);
                    }
                }
                chain.last_local_pts_us = Some(local_us);
            }
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn require_backend(&self, expected: DecodeBackend) -> Result<(), DecodeError> {
        if self.backend != expected {
            return Err(DecodeError::BackendMismatch {
                expected: expected.label(),
                actual: self.backend,
            });
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn require_format(&self, expected: Pixel) -> Result<(), DecodeError> {
        let actual = self.decoded_frame.format();
        if actual != expected {
            return Err(DecodeError::UnexpectedFrameFormat { expected, actual });
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn require_native(
        &self,
        backend: DecodeBackend,
        format: Pixel,
    ) -> Result<(), DecodeError> {
        self.require_backend(backend)?;
        self.require_format(format)
    }

    /// Expected FFmpeg hardware pixel format for backends that expose a zero-copy
    /// [`HwFrame`] surface on this target.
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

    /// Decode the next YUV420P frame, or `None` once the decoder is drained.
    /// Pixel-layout conversion preserves the source range reported by [`Self::is_full_range`].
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

    /// Decode the next hardware-resident frame (CUDA, VAAPI, D3D11VA, or VideoToolbox).
    ///
    /// Requires a zero-copy hardware backend and matching hardware-resident
    /// output frames; backend or residency mismatches return an error (without
    /// consuming a frame on backend mismatch), not end-of-stream. Returns `None`
    /// once the decoder is drained. The returned [`HwFrame`] retains its
    /// underlying allocation independently of the decoder.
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
        self.require_format(expected)?;
        self.extract_hw_frame().map(Some)
    }

    /// Convert a raw PTS value to microseconds using the active stream time base.
    ///
    /// Missing PTS retains the frame API's zero placeholder. Invalid time bases and unrepresentable timestamps fail; valid timestamps truncate toward zero without intermediate overflow.
    #[cfg(test)]
    fn pts_to_us(&self, raw_pts: i64) -> Result<i64, DecodeError> {
        self.active_ref()?
            .pts_to_us(raw_pts, self.require_timestamps)
    }

    /// Presentation timestamp of the current decoded frame in microseconds,
    /// rebased onto the cumulative chain timeline for multi-segment inputs.
    fn frame_timestamp_us(&self) -> Result<i64, DecodeError> {
        let active = self.active_ref()?;
        // SAFETY: `self.decoded_frame` is a live AVFrame owned by `self`.
        let raw_pts = unsafe { (*self.decoded_frame.as_ptr()).pts };
        let pts_us = active.pts_to_us(raw_pts, self.require_timestamps)?;
        let Some(chain) = &self.chain else {
            return Ok(pts_us);
        };
        if raw_pts == ffi::AV_NOPTS_VALUE {
            return Ok(chain.current_offset_us);
        }
        let local_us = pts_us.checked_sub(active.start_time_us).ok_or_else(|| {
            DecodeError::ConversionError(
                "decoded timestamp is outside the microsecond range".into(),
            )
        })?;
        chain
            .current_offset_us
            .checked_add(local_us)
            .ok_or_else(|| {
                DecodeError::ConversionError(
                    "decoded timestamp is outside the microsecond range".into(),
                )
            })
    }

    /// Extract a retained hardware-resident frame from the current decoded `AVFrame`.
    ///
    /// Validates both backend eligibility and frame pixel format before retaining
    /// the underlying surface (CUDA `AVFrame` ref, VAAPI `DRM_PRIME_2` mapped
    /// `AVFrame`, D3D11 cloned `AVFrame`, or VideoToolbox `RetainedCVPixelBuffer`).
    #[cfg(feature = "gpu")]
    pub(crate) fn extract_hw_frame(&self) -> Result<HwFrame, DecodeError> {
        let expected = self.hw_frame_pixel_format()?;
        self.require_format(expected)?;
        match self.backend {
            DecodeBackend::Cuda => self.extract_cuda_frame().map(HwFrame::Cuda),
            #[cfg(target_os = "linux")]
            DecodeBackend::Vaapi => {
                let timestamp_us = self.frame_timestamp_us()?;
                vaapi::extract_vaapi_frame(
                    &self.decoded_frame,
                    self.width,
                    self.height,
                    timestamp_us,
                )
                .map(HwFrame::Vaapi)
            }
            #[cfg(target_os = "windows")]
            DecodeBackend::D3d11va => self.extract_d3d11_frame().map(HwFrame::D3d11),
            #[cfg(target_os = "macos")]
            DecodeBackend::VideoToolbox => self.extract_vt_frame().map(HwFrame::VideoToolbox),
            _ => unreachable!("hw_frame_pixel_format already validated self.backend"),
        }
    }

    /// Extract and retain the `CVPixelBufferRef` from a VideoToolbox-decoded frame.
    ///
    /// Per FFmpeg's hwaccel convention, `frame->data[3]` holds the surface
    /// pointer (`CVPixelBufferRef` for VideoToolbox).
    #[cfg(all(target_os = "macos", feature = "gpu"))]
    fn extract_vt_frame(&self) -> Result<VtFrame, DecodeError> {
        let timestamp_us = self.frame_timestamp_us()?;
        let raw = unsafe { &*self.decoded_frame.as_ptr() };
        let cv_pixel_buffer = raw.data[3] as *mut std::ffi::c_void;
        if cv_pixel_buffer.is_null() {
            return Err(DecodeError::ConversionError(
                "VideoToolbox frame has null CVPixelBufferRef".into(),
            ));
        }
        // SAFETY: `cv_pixel_buffer` is a non-null CVPixelBufferRef owned by
        // `self.decoded_frame` until the next receive call; `retain` increments
        // its CoreFoundation retain count so `VtFrame` owns an independent ref.
        let pixel_buffer =
            unsafe { reco_core::interop::metal::RetainedCVPixelBuffer::retain(cv_pixel_buffer) };

        Ok(VtFrame {
            pixel_buffer,
            width: self.width,
            height: self.height,
            timestamp_us,
        })
    }

    /// Extract the D3D11VA texture pointer and array slice from a decoded frame.
    ///
    /// Clones the AVFrame so the texture slice stays pinned in the decode
    /// pool until the `D3d11Frame` is dropped (after staging).
    #[cfg(all(target_os = "windows", feature = "gpu"))]
    fn extract_d3d11_frame(&self) -> Result<D3d11Frame, DecodeError> {
        let timestamp_us = self.frame_timestamp_us()?;
        let raw = unsafe { &*self.decoded_frame.as_ptr() };
        let frame_ref = unsafe { ffi::av_frame_clone(self.decoded_frame.as_ptr()) };
        if frame_ref.is_null() {
            return Err(DecodeError::Ffmpeg(
                "failed to retain decoded D3D11 frame".into(),
            ));
        }

        Ok(D3d11Frame {
            texture: raw.data[0] as *mut std::ffi::c_void,
            array_slice: raw.data[1] as usize,
            width: self.width,
            height: self.height,
            timestamp_us,
            _frame_ref: frame_ref,
        })
    }

    /// Extract CUDA device pointers from an NVDEC-decoded NV12/P010 frame.
    ///
    /// The frame's `data[0]` is the Y plane device pointer, `data[1]` is
    /// the UV plane device pointer. `linesize[0]` and `linesize[1]` are
    /// the respective pitches.
    #[cfg(feature = "gpu")]
    fn extract_cuda_frame(&self) -> Result<GpuFrame, DecodeError> {
        let timestamp_us = self.frame_timestamp_us()?;
        let raw = unsafe { &*self.decoded_frame.as_ptr() };

        // FFmpeg linesize can be negative for some pixel formats (bottom-to-top).
        // Negative values would wrap to huge usize, causing GPU memory corruption.
        let y_ls = raw.linesize[0];
        let uv_ls = raw.linesize[1];
        if y_ls <= 0 || uv_ls <= 0 {
            return Err(DecodeError::ConversionError(format!(
                "negative or zero linesize: y={y_ls}, uv={uv_ls}"
            )));
        }

        // The codec's opening metadata can become stale across segments.
        // CUDA frames describe their actual plane format in the frame pool.
        let pixel_format = unsafe {
            if raw.hw_frames_ctx.is_null() || (*raw.hw_frames_ctx).data.is_null() {
                return Err(DecodeError::ConversionError(
                    "CUDA frame has no frame pool".into(),
                ));
            }
            let frames = &*((*raw.hw_frames_ctx).data as *const ffi::AVHWFramesContext);
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                // FFmpeg's device-to-device transfer may still be queued on its own context.
                // The frame pool retains this device while the producer stream is drained.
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
                reco_core::interop::cuda::cuda_wait_stream(
                    device.cuda_ctx.cast(),
                    device.stream.cast(),
                )
                .map_err(|error| DecodeError::ConversionError(error.to_string()))?;
            }
            match frames.sw_format {
                ffi::AVPixelFormat::AV_PIX_FMT_NV12 => {
                    reco_core::render::renderer::GpuPixelFormat::Nv12
                }
                ffi::AVPixelFormat::AV_PIX_FMT_P010LE => {
                    reco_core::render::renderer::GpuPixelFormat::P010
                }
                format => {
                    return Err(DecodeError::ConversionError(format!(
                        "unsupported CUDA plane format: {format:?}"
                    )));
                }
            }
        };
        log::trace!(
            "GPU frame: y_ptr={:#x}, uv_ptr={:#x}, y_pitch={y_ls}, uv_pitch={uv_ls}, {pixel_format:?}, {}x{}",
            raw.data[0] as u64,
            raw.data[1] as u64,
            self.width,
            self.height
        );
        // Video::clone copies pixels. av_frame_ref retains the hardware buffers instead.
        let mut owner = VideoFrame::empty();
        unsafe {
            if owner.as_ptr().is_null() {
                return Err(DecodeError::ConversionError(
                    "cannot allocate frame reference".into(),
                ));
            }
            let result = ffi::av_frame_ref(owner.as_mut_ptr(), self.decoded_frame.as_ptr());
            if result < 0 {
                return Err(ffmpeg::Error::from(result).into());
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

    /// Extract YUV420P planes from the current decoded frame.
    ///
    /// For hardware-decoded frames, transfers from GPU to CPU first.
    /// Ten-bit 4:2:0 is quantized to 8-bit in the source range. Other layouts
    /// use swscale (e.g. deinterleave UV for NV12).
    pub(crate) fn extract_yuv(&mut self) -> Result<Yuv420pFrame, DecodeError> {
        let timestamp_us = self.frame_timestamp_us()?;

        // If hardware-decoded, transfer GPU frame to CPU
        let cpu_frame = if is_hw_frame(&self.decoded_frame) {
            profile_scope!("hw_transfer");
            unsafe {
                let ret = ffi::av_hwframe_transfer_data(
                    self.sw_frame.as_mut_ptr(),
                    self.decoded_frame.as_ptr(),
                    0,
                );
                if ret < 0 {
                    return Err(DecodeError::ConversionError(format!(
                        "av_hwframe_transfer_data: {}",
                        ffmpeg::Error::from(ret)
                    )));
                } else {
                    // Copy PTS from the original frame
                    (*self.sw_frame.as_mut_ptr()).pts = (*self.decoded_frame.as_ptr()).pts;
                    &self.sw_frame
                }
            }
        } else {
            &self.decoded_frame
        };

        let frame_format = cpu_frame.format();
        let w = self.width as usize;
        let h = self.height as usize;
        if matches!(
            frame_format,
            Pixel::P010LE | Pixel::P010BE | Pixel::YUV420P10LE | Pixel::YUV420P10BE
        ) {
            extract_10bit_yuv(
                cpu_frame,
                self.is_full_range,
                [&mut self.y_buf, &mut self.u_buf, &mut self.v_buf],
            );
        } else {
            // Get or create scaler if needed
            let source = if frame_format != Pixel::YUV420P {
                let active = self
                    .active
                    .as_mut()
                    .ok_or_else(|| DecodeError::Ffmpeg("no active decoder segment".into()))?;
                let needs_new_scaler = active
                    .scaler
                    .as_ref()
                    .is_none_or(|scaler| scaler.input().format != frame_format);

                if needs_new_scaler {
                    log::debug!(
                        "Creating scaler: {:?} → YUV420P ({}x{})",
                        frame_format,
                        self.width,
                        self.height
                    );
                    let mut scaler = ScalingContext::get(
                        frame_format,
                        self.width,
                        self.height,
                        Pixel::YUV420P,
                        self.width,
                        self.height,
                        ScalingFlags::POINT,
                    )
                    .map_err(|e| {
                        DecodeError::ConversionError(format!(
                            "cannot create scaler for {frame_format:?}: {e}"
                        ))
                    })?;
                    // Preserve the source range when changing pixel layout; YUVJ defaults would compress it.
                    // SAFETY: the scaler is uniquely owned and FFmpeg owns the constant coefficient table.
                    let result = unsafe {
                        let coefficients = ffi::sws_getCoefficients(super::color::swscale_matrix(
                            self.color_metadata.matrix().unwrap_or_default(),
                        ));
                        ffi::sws_setColorspaceDetails(
                            scaler.as_mut_ptr(),
                            coefficients,
                            i32::from(self.is_full_range),
                            coefficients,
                            i32::from(self.is_full_range),
                            0,
                            1 << 16,
                            1 << 16,
                        )
                    };
                    if result < 0 {
                        return Err(DecodeError::ConversionError(format!(
                            "cannot preserve decoded color range: {}",
                            ffmpeg::Error::from(result)
                        )));
                    }
                    active.scaler = Some(scaler);
                }

                if let Some(scaler) = &mut active.scaler {
                    profile_scope!("swscale");
                    scaler
                        .run(cpu_frame, &mut self.converted_frame)
                        .map_err(|e| {
                            DecodeError::ConversionError(format!("swscale failed: {e}"))
                        })?;
                    &self.converted_frame
                } else {
                    cpu_frame
                }
            } else {
                cpu_frame
            };

            let uv_w = w / 2;
            let uv_h = h / 2;

            extract_plane_into(&mut self.y_buf, source.data(0), source.stride(0), w, h);
            extract_plane_into(
                &mut self.u_buf,
                source.data(1),
                source.stride(1),
                uv_w,
                uv_h,
            );
            extract_plane_into(
                &mut self.v_buf,
                source.data(2),
                source.stride(2),
                uv_w,
                uv_h,
            );
        }

        // Apply rotation from stream metadata.
        // 180 degrees: reverse each row and reverse row order (equivalent to
        // reversing the entire buffer). Zero-copy, in-place.
        if self.rotation == 180 {
            self.y_buf.reverse();
            self.u_buf.reverse();
            self.v_buf.reverse();
        }

        Ok(Yuv420pFrame {
            y: self.y_buf.clone(),
            u: self.u_buf.clone(),
            v: self.v_buf.clone(),
            width: self.width,
            height: self.height,
            timestamp_us,
        })
    }
}

fn extract_10bit_yuv(frame: &VideoFrame, full_range: bool, output: [&mut Vec<u8>; 3]) {
    let packed = matches!(frame.format(), Pixel::P010LE | Pixel::P010BE);
    let big_endian = matches!(frame.format(), Pixel::P010BE | Pixel::YUV420P10BE);
    let read = if big_endian {
        u16::from_be_bytes
    } else {
        u16::from_le_bytes
    };

    for (plane, buf) in output.into_iter().enumerate() {
        let chroma = plane != 0;
        let plane_index = if packed && chroma { 1 } else { plane };
        let stride = frame.stride(plane_index);
        let data = frame.data(plane_index);
        let width = frame.width() as usize >> usize::from(chroma);
        let height = frame.height() as usize >> usize::from(chroma);
        let (start, step) = if packed && chroma {
            ((plane - 1) * 2, 4)
        } else {
            (0, 2)
        };
        let shift = if packed { 6 } else { 0 };
        buf.clear();
        buf.reserve(width * height);
        for row in data.chunks_exact(stride).take(height) {
            buf.extend((0..width).map(|x| {
                let i = start + x * step;
                let code = i32::from((read([row[i], row[i + 1]]) >> shift) & 1023);
                let sample = if !full_range {
                    // The legal offsets and spans are exactly four times their 8-bit values.
                    (code + 2) / 4
                } else if chroma {
                    // Scale about neutral so 512 maps exactly to 128.
                    128 + ((code - 512) * 255 + 511).div_euclid(1023)
                } else {
                    (code * 255 + 511) / 1023
                };
                sample.clamp(0, 255) as u8
            }));
        }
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

/// Copy one plane from an FFmpeg frame into a reusable buffer, removing stride padding.
///
/// Clears `buf` and fills it with tightly-packed row data. The buffer's
/// allocation is reused across frames, avoiding per-frame heap allocation.
/// If stride == width (common for 1920-wide frames), this is a single memcpy.
///
/// Panics if the `data` slice is too small for the given dimensions.
fn extract_plane_into(buf: &mut Vec<u8>, data: &[u8], stride: usize, width: usize, height: usize) {
    assert!(
        stride >= width,
        "extract_plane_into: stride ({stride}) < width ({width})"
    );
    if height > 0 {
        let required = (height - 1) * stride + width;
        assert!(
            data.len() >= required,
            "extract_plane_into: buffer too small: need {required} bytes for {width}x{height} (stride {stride}), got {}",
            data.len()
        );
    }

    buf.clear();
    if stride == width {
        buf.extend_from_slice(&data[..width * height]);
    } else {
        buf.reserve(width * height);
        for row in 0..height {
            let start = row * stride;
            buf.extend_from_slice(&data[start..start + width]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DecodeBackend, decoder_threading};
    use ffmpeg::{codec::Id, threading::Type};

    #[test]
    fn file_decode_threading_caps_d3d11va_and_cuda_h264() {
        for (backend, codec, count) in [
            (DecodeBackend::D3d11va, Id::HEVC, 1),
            (DecodeBackend::D3d11va, Id::H264, 1),
            (DecodeBackend::Cuda, Id::H264, 1),
            (DecodeBackend::Cuda, Id::HEVC, 0),
            (DecodeBackend::Software, Id::H264, 0),
            (DecodeBackend::Software, Id::HEVC, 0),
        ] {
            let config = decoder_threading(backend, codec, false);
            assert_eq!((config.kind, config.count), (Type::Frame, count));
        }
    }

    #[test]
    fn live_decode_uses_slice_threading_with_the_same_backend_caps() {
        for (backend, codec, count) in [
            (DecodeBackend::D3d11va, Id::HEVC, 1),
            (DecodeBackend::Cuda, Id::H264, 1),
            (DecodeBackend::Software, Id::H264, 0),
        ] {
            let config = decoder_threading(backend, codec, true);
            assert_eq!((config.kind, config.count), (Type::Slice, count));
        }
    }

    #[test]
    #[ignore = "requires NVIDIA NVENC/NVDEC; also runs without reco-io's gpu feature"]
    fn ffmpeg_hardware_codecs_preserve_host_frames() {
        use super::VideoDecoder;
        use crate::ffmpeg::encoder::{EncoderConfig, VideoEncoder};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hardware.mp4");
        let config = EncoderConfig {
            encoder_name: Some("h264_nvenc".into()),
            ..Default::default()
        };
        let mut encoder = VideoEncoder::new(&path, 256, 192, (30, 1).into(), &config).unwrap();
        assert_eq!(encoder.encoder_name(), "h264_nvenc");
        for index in 0..12 {
            let mut frame = vec![128; 256 * 192 * 3 / 2];
            frame[..256 * 192].fill(80 + index * 8);
            encoder.write_nv12_frame(&frame, None).unwrap();
        }
        encoder.finish().unwrap();
        let mut decoder = VideoDecoder::open(&path).unwrap();
        assert_eq!(decoder.backend(), DecodeBackend::Cuda);
        for index in 0..12 {
            let frame = decoder
                .next_frame()
                .unwrap()
                .expect("missing hardware-decoded frame");
            assert_eq!(
                decoder.decoded_frame.format(),
                ffmpeg::format::Pixel::CUDA,
                "hardware decode must not silently fall back"
            );
            assert_eq!((frame.width, frame.height), (256, 192));
            assert!(
                frame
                    .y
                    .iter()
                    .all(|value| value.abs_diff(80 + index * 8) <= 2)
            );
            assert!(
                frame
                    .u
                    .iter()
                    .chain(&frame.v)
                    .all(|value| value.abs_diff(128) <= 2)
            );
        }
        assert!(decoder.next_frame().unwrap().is_none());
    }

    use ffmpeg_next as ffmpeg;

    const R60: ffmpeg::Rational = ffmpeg::Rational(60, 1);
    const UNSET: ffmpeg::Rational = ffmpeg::Rational(0, 0);

    #[test]
    fn frame_color_validator_uses_stream_tags_until_frame_tags_appear() {
        use crate::ffmpeg::ColorMetadata;
        use ffmpeg::color::{Primaries, Space, TransferCharacteristic};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stream-color.mov");
        write_mjpeg_60fps(&path);
        let mut decoder = super::VideoDecoder::open_software(&path).unwrap();
        let tagged = ColorMetadata {
            primaries: Some(Primaries::BT2020),
            transfer: Some(TransferCharacteristic::ARIB_STD_B67),
            space: Some(Space::BT2020NCL),
        };
        let unspecified = ColorMetadata::default();
        decoder.color_metadata = tagged;

        for _ in 0..3 {
            decoder.validate_frame_color(unspecified).unwrap();
        }
        decoder.validate_frame_color(tagged).unwrap();
        let error = decoder.validate_frame_color(unspecified).unwrap_err();
        assert!(error.to_string().contains("decoded color metadata changed"));

        decoder.seek_to_secs(0.0).unwrap();
        assert_eq!(decoder.color_metadata(), tagged);
        for _ in 0..3 {
            decoder.validate_frame_color(unspecified).unwrap();
        }
    }

    #[test]
    fn seek_targets_use_decoded_timestamp_precision() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("seek.mov");
        write_mjpeg_60fps(&path);
        let mut decoder = super::VideoDecoder::open_software(&path).unwrap();
        for (base, seconds, expected) in [
            ((1, 1000), 1.0 / 30.0, 33_000),
            ((1, 1000), 2.0 / 30.0, 67_000),
            ((1, 1000), 1.001 / 30.0, 33_000),
            ((1, 15360), 1.0 / 30.0, 33_333),
            ((1, 90000), 1.001 / 30.0, 33_366),
            ((1, 1000), -1.0 / 30.0, -33_000),
        ] {
            decoder.active.as_mut().unwrap().time_base = base.into();
            assert_eq!(decoder.seek_timestamp_us(seconds).unwrap(), expected);
        }
        for invalid in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN,
        ] {
            assert!(decoder.seek_timestamp_us(invalid).is_err());
        }
        for base in [(0, 1), (1, 0), (-1, 1), (1, -1)] {
            decoder.active.as_mut().unwrap().time_base = base.into();
            assert!(decoder.seek_timestamp_us(0.0).is_err());
        }
    }

    #[test]
    fn decoded_timestamp_rescaling_handles_large_clock_origins() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clock.mov");
        write_mjpeg_60fps(&path);
        let mut decoder = super::VideoDecoder::open_software(&path).unwrap();
        assert!(decoder.receive_frame().unwrap());
        decoder.active.as_mut().unwrap().time_base = (1, 90_000).into();
        let seconds = 1_753_000_000_i64;
        // SAFETY: the decoder uniquely owns this decoded frame. Change only its timestamp.
        unsafe { (*decoder.decoded_frame.as_mut_ptr()).pts = seconds * 90_000 };
        assert_eq!(
            decoder.extract_yuv().unwrap().timestamp_us,
            seconds * 1_000_000
        );
        for (time_base, pts, expected) in [
            ((1, 3), 1, 333_333),
            ((1, 3), -1, -333_333),
            ((1001, 30_000), 90_000, 3_003_000_000),
            ((1, 1_000_000), i64::MAX, i64::MAX),
            ((1, 1_000_000), i64::MIN + 1, i64::MIN + 1),
            ((1, 90_000), ffmpeg::ffi::AV_NOPTS_VALUE, 0),
        ] {
            decoder.active.as_mut().unwrap().time_base = time_base.into();
            assert_eq!(decoder.pts_to_us(pts).unwrap(), expected);
        }
        decoder.require_timestamps = true;
        assert!(matches!(
            decoder.pts_to_us(ffmpeg::ffi::AV_NOPTS_VALUE),
            Err(super::DecodeError::MissingTimestamp)
        ));
        decoder.require_timestamps = false;
        decoder.active.as_mut().unwrap().time_base = (1, 1).into();
        assert!(decoder.pts_to_us(i64::MAX).is_err());
        assert!(decoder.pts_to_us(i64::MIN + 1).is_err());
        // SAFETY: the uniquely owned frame remains decoded and only its PTS changes.
        unsafe { (*decoder.decoded_frame.as_mut_ptr()).pts = i64::MAX };
        assert!(decoder.extract_yuv().is_err());
        let mut seed = 0x53ab_9000_u64;
        for _ in 0..1000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let pts = seed as i64;
            let time_base: ffmpeg::Rational =
                ((seed % 1001 + 1) as i32, (seed % 100_000 + 1) as i32).into();
            decoder.active.as_mut().unwrap().time_base = time_base;
            let exact =
                i128::from(pts) * i128::from(time_base.0) * 1_000_000 / i128::from(time_base.1);
            let expected = i64::try_from(exact).ok().filter(|&value| value != i64::MIN);
            assert_eq!(decoder.pts_to_us(pts).ok(), expected);
        }
        for time_base in [(0, 1), (1, 0), (-1, 1), (1, -1)] {
            decoder.active.as_mut().unwrap().time_base = time_base.into();
            assert!(decoder.pts_to_us(1).is_err());
        }
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn shared_initialization_gate_is_only_retained_until_first_result() {
        use super::{Arc, Mutex, VideoDecoder};

        ffmpeg::init().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("software.mov");
        write_mjpeg_60fps(&path);
        let mut decoder = VideoDecoder::open_software(&path).unwrap();
        let gate = Arc::new(Mutex::new(()));
        decoder.active.as_mut().unwrap().pending_hw_init = Some(Arc::clone(&gate));

        decoder.width += 2;
        assert!(decoder.next_frame().is_err());
        assert!(decoder.active.as_ref().unwrap().pending_hw_init.is_some());
        decoder.width -= 2;
        assert!(decoder.next_frame().unwrap().is_some());
        assert!(decoder.active.as_ref().unwrap().pending_hw_init.is_none());
        assert_eq!(Arc::strong_count(&gate), 1);
        while decoder.next_frame().unwrap().is_some() {}

        decoder.active.as_mut().unwrap().pending_hw_init = Some(Arc::clone(&gate));
        assert!(decoder.next_frame().unwrap().is_none());
        assert!(decoder.active.as_ref().unwrap().pending_hw_init.is_none());
        assert_eq!(Arc::strong_count(&gate), 1);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn software_frame_on_hardware_accessor_is_an_error_not_eof() {
        ffmpeg::init().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("software.mov");
        write_mjpeg_60fps(&path);
        let mut decoder = super::VideoDecoder::open_software(&path).unwrap();
        // A hardware device can be selected even for a software-only codec.
        // Exercise that boundary without requiring a GPU on the test host.
        decoder.backend = super::DecodeBackend::Cuda;
        assert!(matches!(
            decoder.next_hw_frame(),
            Err(super::DecodeError::UnexpectedFrameFormat { .. })
        ));
    }

    /// MJPEG carries no timing in its bitstream, so on decode the codec
    /// context's framerate is unset and only the container knows the rate -
    /// the same shape as camera-original HEVC without VUI timing, which
    /// used to hit the silent 30fps default (60fps club footage exported
    /// at 30fps).
    #[test]
    fn probes_container_rate_when_bitstream_has_no_timing() {
        ffmpeg::init().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mjpeg60.mov");
        write_mjpeg_60fps(&path);

        let dec = super::VideoDecoder::open(&path).unwrap();
        assert_eq!(dec.frame_rate(), Some(R60));
    }

    #[test]
    fn missing_timing_does_not_invent_a_rate_or_prevent_decoding() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mjpeg60.mov");
        write_mjpeg_60fps(&path);
        let mut decoder = super::VideoDecoder::open_software(&path).unwrap();
        {
            let active = decoder.active.as_mut().unwrap();
            let mut stream = active.input.stream_mut(active.video_stream_index).unwrap();
            stream.set_rate(UNSET);
            stream.set_avg_frame_rate(UNSET);
            active.decoder.set_frame_rate(None::<ffmpeg::Rational>);
        }
        assert_eq!(decoder.frame_rate(), None);
        assert_eq!(decoder.fps(), None);
        assert!(decoder.next_frame().unwrap().is_some());
    }

    #[test]
    fn p010_host_extraction_preserves_range_endpoints_and_neutral() {
        use super::{Pixel, VideoFrame, extract_10bit_yuv};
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
            for (format, big_endian) in [(Pixel::P010LE, false), (Pixel::P010BE, true)] {
                let mut frame = VideoFrame::new(format, 4, 2);
                let bytes = |code| {
                    let value: u16 = code << 6;
                    if big_endian {
                        value.to_be_bytes()
                    } else {
                        value.to_le_bytes()
                    }
                };
                let stride = frame.stride(0);
                for row in 0..2 {
                    for (i, code) in y.into_iter().cycle().take(4).enumerate() {
                        frame.data_mut(0)[row * stride + i * 2..row * stride + i * 2 + 2]
                            .copy_from_slice(&bytes(code));
                    }
                }
                for (i, code) in [cb[0], cr, cb[1], cr].into_iter().enumerate() {
                    frame.data_mut(1)[i * 2..i * 2 + 2].copy_from_slice(&bytes(code));
                }
                let (mut y, mut cb, mut cr) = (Vec::new(), Vec::new(), Vec::new());
                extract_10bit_yuv(&frame, full, [&mut y, &mut cb, &mut cr]);
                assert_eq!(y, expected[0].repeat(4));
                assert_eq!(cb, expected[1]);
                assert_eq!(cr, expected[2]);
            }
        }
    }

    #[test]
    fn cpu_extraction_preserves_full_range_samples() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("full-range.mov");
        write_mjpeg_60fps(&path);
        let mut decoder = super::VideoDecoder::open_software(&path).unwrap();
        assert!(decoder.is_full_range());
        let frame = decoder.next_frame().unwrap().unwrap();
        assert!(
            frame.y.iter().all(|&value| value.abs_diff(32) <= 1),
            "full-range samples changed: {}",
            frame.y[0]
        );
        use reco_core::source::FrameSource;
        let mut source = crate::FileSource::open_host(
            &[crate::FileInput::single(path)],
            reco_core::calibration::FrameSync::ZERO,
            true,
        )
        .unwrap();
        assert!(source.is_full_range());
        let reco_core::source::FrameSet::Yuv420p(planes) =
            source.next_frame().unwrap().unwrap().images
        else {
            panic!("expected CPU planes")
        };
        assert!(planes[0].y.iter().all(|&value| value.abs_diff(32) <= 1));
        assert!(frame.u.iter().all(|&value| value.abs_diff(64) <= 1));
        assert!(frame.v.iter().all(|&value| value.abs_diff(192) <= 1));
        assert!(planes[0].u.iter().all(|&value| value.abs_diff(64) <= 1));
        assert!(planes[0].v.iter().all(|&value| value.abs_diff(192) <= 1));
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
        let mut encoder =
            crate::ffmpeg::encoder::VideoEncoder::new(&limited, 64, 64, R60, &config).unwrap();
        encoder
            .write_nv12_frame(&[128; 64 * 64 * 3 / 2], None)
            .unwrap();
        encoder.finish().unwrap();
        for paths in [[full.clone(), limited.clone()], [limited, full]] {
            let inputs = paths.map(crate::FileInput::single);
            let error = crate::FileSource::open_host(
                &inputs,
                reco_core::calibration::FrameSync::ZERO,
                true,
            )
            .err()
            .expect("mixed range must fail");
            assert!(error.to_string().contains("color ranges differ"));
        }
    }

    pub(super) fn write_mjpeg_60fps(path: &std::path::Path) {
        use ffmpeg::codec;

        let mut octx = ffmpeg::format::output(path).unwrap();
        let mjpeg = ffmpeg::encoder::find(codec::Id::MJPEG).unwrap();
        let mut ost = octx.add_stream(mjpeg).unwrap();
        let mut enc = codec::context::Context::new_with_codec(mjpeg)
            .encoder()
            .video()
            .unwrap();
        enc.set_width(64);
        enc.set_height(64);
        enc.set_format(ffmpeg::format::Pixel::YUVJ420P);
        enc.set_frame_rate(Some(R60));
        let time_base = ffmpeg::Rational(R60.1, R60.0);
        enc.set_time_base(time_base);
        ost.set_parameters(&enc);
        let mut enc = enc.open().unwrap();
        ost.set_parameters(&enc);
        octx.write_header().unwrap();
        let stream_time_base = octx.stream(0).unwrap().time_base();

        let mut frame = ffmpeg::util::frame::Video::new(ffmpeg::format::Pixel::YUVJ420P, 64, 64);
        for (plane, value) in [32, 64, 192].into_iter().enumerate() {
            frame.data_mut(plane).fill(value);
        }
        for i in 0..6 {
            frame.set_pts(Some(i));
            enc.send_frame(&frame).unwrap();
            drain(&mut enc, &mut octx, time_base, stream_time_base);
        }
        enc.send_eof().unwrap();
        drain(&mut enc, &mut octx, time_base, stream_time_base);
        octx.write_trailer().unwrap();
    }

    fn drain(
        enc: &mut ffmpeg::encoder::video::Encoder,
        octx: &mut ffmpeg::format::context::Output,
        encoder_time_base: ffmpeg::Rational,
        stream_time_base: ffmpeg::Rational,
    ) {
        let mut packet = ffmpeg::Packet::empty();
        while enc.receive_packet(&mut packet).is_ok() {
            packet.set_stream(0);
            // Without an explicit duration the mov muxer guesses the last
            // sample's, skewing the demuxed average rate (6 frames / 5
            // ticks = 72fps).
            packet.set_duration(1);
            packet.rescale_ts(encoder_time_base, stream_time_base);
            packet.write_interleaved(octx).unwrap();
        }
    }

    #[test]
    fn non_seekable_seek_error_classification() {
        use super::is_non_seekable_seek_error;

        for errno in [
            ffmpeg::error::ESPIPE,
            ffmpeg::error::EOPNOTSUPP,
            ffmpeg::error::ENOTSUP,
            ffmpeg::error::ENOSYS,
        ] {
            let err = ffmpeg::Error::Other { errno };
            assert!(is_non_seekable_seek_error(err, true), "errno {errno}");
            assert!(is_non_seekable_seek_error(err, false), "errno {errno}");
        }

        assert!(is_non_seekable_seek_error(ffmpeg::Error::Eof, false));
        assert!(!is_non_seekable_seek_error(ffmpeg::Error::Eof, true));

        for errno in [
            ffmpeg::error::ENOENT,
            ffmpeg::error::EIO,
            ffmpeg::error::EPERM,
        ] {
            let err = ffmpeg::Error::Other { errno };
            assert!(!is_non_seekable_seek_error(err, true), "errno {errno}");
            assert!(!is_non_seekable_seek_error(err, false), "errno {errno}");
        }
    }

    /// Simulates a GVFS FUSE mount where `lseek(0, SEEK_CUR)` and `fstat`
    /// succeed at open (so FFmpeg sets `pb->seekable == AVIO_SEEKABLE_NORMAL`),
    /// but any actual random seek fails with `AVERROR(errno)`.
    struct FakeGvfsAvio {
        data: Vec<u8>,
        pos: usize,
        fail_errno: i32,
        seek_failures: std::sync::Arc<std::sync::atomic::AtomicUsize>,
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
        // SEEK_CUR == 1 with offset 0 reports current position during open.
        if whence == 1 && offset == 0 {
            return state.pos as i64;
        }
        state
            .seek_failures
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        i64::from(ffmpeg::ffi::AVERROR(state.fail_errno))
    }

    fn open_fake_gvfs_decoder(
        backing_path: &std::path::Path,
        fail_errno: i32,
    ) -> (
        CustomAvioGuard,
        super::VideoDecoder,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) {
        crate::init();
        let data = std::fs::read(backing_path).unwrap();
        let seek_failures = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let opaque = Box::into_raw(Box::new(FakeGvfsAvio {
            data,
            pos: 0,
            fail_errno,
            seek_failures: std::sync::Arc::clone(&seek_failures),
        }));
        const BUF_SIZE: usize = 4096;
        let ictx = unsafe {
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
        };
        let (guard, input_ctx) = ictx;
        let mut decoder =
            super::VideoDecoder::from_input_context_inner(input_ctx, None, true, false).unwrap();
        decoder.set_single_source(backing_path, None, true);
        (guard, decoder, seek_failures)
    }

    fn write_numbered_clip(
        path: &std::path::Path,
        encoder_name: &str,
        container: crate::output::Container,
        gop_size: u32,
        frames: usize,
    ) {
        let config = crate::ffmpeg::encoder::EncoderConfig {
            encoder_name: Some(encoder_name.into()),
            container,
            gop_size: Some(gop_size),
            ..Default::default()
        };
        let mut encoder = crate::ffmpeg::encoder::VideoEncoder::new(
            path,
            256,
            256,
            ffmpeg::Rational(30, 1),
            &config,
        )
        .unwrap();
        let y_len = 256 * 256;
        let mut pixels = vec![128u8; y_len * 3 / 2];
        for index in 0..frames {
            let base = 24u8 + (index as u8) * 10;
            let mut rng = (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for byte in &mut pixels[..y_len] {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = ((rng >> 56) as u8).clamp(16, 235);
            }
            for row in 112..144 {
                let start = row * 256 + 112;
                pixels[start..start + 32].fill(base);
            }
            encoder.write_nv12_frame(&pixels, None).unwrap();
        }
        encoder.finish().unwrap();
    }

    fn write_mjpeg_avi(path: &std::path::Path, frames: usize) {
        use ffmpeg::codec;

        let mut octx = ffmpeg::format::output(path).unwrap();
        let mjpeg = ffmpeg::encoder::find(codec::Id::MJPEG).unwrap();
        let mut ost = octx.add_stream(mjpeg).unwrap();
        let mut enc = codec::context::Context::new_with_codec(mjpeg)
            .encoder()
            .video()
            .unwrap();
        enc.set_width(256);
        enc.set_height(256);
        enc.set_format(ffmpeg::format::Pixel::YUVJ420P);
        let rate = ffmpeg::Rational(30, 1);
        enc.set_frame_rate(Some(rate));
        let time_base = ffmpeg::Rational(rate.1, rate.0);
        enc.set_time_base(time_base);
        ost.set_parameters(&enc);
        let mut enc = enc.open().unwrap();
        ost.set_parameters(&enc);
        octx.write_header().unwrap();
        let stream_time_base = octx.stream(0).unwrap().time_base();

        let mut frame = ffmpeg::util::frame::Video::new(ffmpeg::format::Pixel::YUVJ420P, 256, 256);
        for index in 0..frames {
            let base = 24u8 + (index as u8) * 10;
            let stride = frame.stride(0);
            let mut rng = (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for row in 0..256 {
                let line = &mut frame.data_mut(0)[row * stride..row * stride + 256];
                for byte in line.iter_mut() {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *byte = ((rng >> 56) as u8).clamp(16, 235);
                }
                if (112..144).contains(&row) {
                    line[112..144].fill(base);
                }
            }
            frame.data_mut(1).fill(128);
            frame.data_mut(2).fill(128);
            frame.set_pts(Some(index as i64));
            enc.send_frame(&frame).unwrap();
            drain(&mut enc, &mut octx, time_base, stream_time_base);
        }
        enc.send_eof().unwrap();
        drain(&mut enc, &mut octx, time_base, stream_time_base);
        octx.write_trailer().unwrap();
    }

    #[test]
    fn runtime_espipe_seek_to_secs_falls_back_and_preserves_pts_and_color() {
        let dir = tempfile::tempdir().unwrap();
        let mkv = dir.path().join("gvfs_clip.mkv");
        let avi = dir.path().join("gvfs_clip.avi");
        write_numbered_clip(&mkv, "ffv1", crate::output::Container::Mkv, 1, 12);
        write_mjpeg_avi(&avi, 12);

        for backing in [&mkv, &avi] {
            for errno in [
                ffmpeg::error::ESPIPE,
                ffmpeg::error::EOPNOTSUPP,
                ffmpeg::error::ENOSYS,
            ] {
                let (_guard, mut decoder, seek_failures) = open_fake_gvfs_decoder(backing, errno);
                assert!(
                    decoder.is_seekable(),
                    "custom AVIO with seek callback starts seekable"
                );
                let initial_color = decoder.color_metadata();

                // Decode past the 4 KiB AVIO buffer so seeking cannot be served from cache.
                for _ in 0..6 {
                    assert!(decoder.next_frame().unwrap().is_some());
                }

                // Backward seek triggers AVERROR(errno) in FFmpeg (silently ignored
                // by matroska or propagated by avi), flips seekable to false,
                // reopens backing cleanly, and advances sequentially to frame 2.
                decoder.seek_to_secs(2.0 / 30.0).unwrap();
                assert!(
                    !decoder.is_seekable(),
                    "decoder must remember non-seekable state after errno {errno} on {}",
                    backing.display()
                );
                assert!(
                    seek_failures.load(std::sync::atomic::Ordering::Acquire) >= 1,
                    "expected FFmpeg to invoke failing seek callback for errno {errno}"
                );
                let frame = decoder.next_frame().unwrap().expect("missing frame 2");
                assert!(
                    frame.y[128 * 256 + 128].abs_diff(24 + 2 * 10) <= 3,
                    "got {}, expected {}",
                    frame.y[128 * 256 + 128],
                    24 + 2 * 10
                );
                assert!(
                    (frame.timestamp_us - 66_667).abs() <= 1_500,
                    "expected ~66667us PTS for frame 2, got {}",
                    frame.timestamp_us
                );
                assert_eq!(decoder.color_metadata(), initial_color);

                // Subsequent forward seek uses sequential advance without hitting seek again.
                decoder.seek_to_secs(8.0 / 30.0).unwrap();
                let frame = decoder.next_frame().unwrap().expect("missing frame 8");
                assert!(
                    frame.y[128 * 256 + 128].abs_diff(24 + 8 * 10) <= 3,
                    "got {}, expected {}",
                    frame.y[128 * 256 + 128],
                    24 + 8 * 10
                );
            }
        }
    }

    #[test]
    fn runtime_espipe_seek_stream_pts_returns_non_seekable_and_marks_decoder() {
        let dir = tempfile::tempdir().unwrap();
        let backing = dir.path().join("gvfs_pts.avi");
        write_mjpeg_avi(&backing, 12);

        let (_guard, mut decoder, seek_failures) =
            open_fake_gvfs_decoder(&backing, ffmpeg::error::ESPIPE);
        assert!(decoder.is_seekable());

        for _ in 0..6 {
            assert!(decoder.next_frame().unwrap().is_some());
        }

        let timing = decoder.stream_timing().expect("stream timing");
        let target_pts = decoder
            .frame_pts_for_timing(2, timing)
            .expect("pts for frame 2");
        // Matches FileSource timestamp seek: seek_stream_pts followed by receive_frame.
        let outcome = decoder
            .seek_stream_pts(target_pts)
            .and_then(|()| decoder.receive_frame().map(|_| ()));
        let err = outcome.unwrap_err();
        assert!(
            err.is_non_seekable(),
            "expected NonSeekable error, got {err:?}"
        );
        assert!(
            !decoder.is_seekable(),
            "decoder must flip is_seekable() to false after ESPIPE"
        );
        assert!(seek_failures.load(std::sync::atomic::Ordering::Acquire) >= 1);

        // Subsequent seek_stream_pts immediately short-circuits without invoking FFmpeg seek again.
        let before = seek_failures.load(std::sync::atomic::Ordering::Acquire);
        let err2 = decoder.seek_stream_pts(target_pts).unwrap_err();
        assert!(err2.is_non_seekable());
        assert_eq!(
            seek_failures.load(std::sync::atomic::Ordering::Acquire),
            before
        );
    }
}
