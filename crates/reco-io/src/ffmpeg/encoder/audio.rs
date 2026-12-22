//! Encoded audio stream copy (multi-segment files or live RTSP) and timestamp mapping.

use std::collections::VecDeque;
use std::ffi::{CString, c_int, c_void};
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ffmpeg_next::{self as ffmpeg, Rational, codec, ffi, format};

#[cfg(unix)]
use crate::output::is_network_destination;
use crate::output::{has_ffmpeg_protocol_prefix, local_ffmpeg_path, validate_audio_source_path};

use super::super::decoder::{
    exact_frame_count, indexed_visible_frame_count, is_input_seekable, stream_frame_rate,
};
use super::super::live_audio::{LiveAudio, TIME_BASE as LIVE_AUDIO_TIME_BASE};
use super::audio_transcode::{AudioTranscoder, TranscodeSource};
use super::container::ContainerPolicy;
use super::{EncodeError, EncoderConfig};

/// Margin around audible-to-audible chapter boundaries so negative audio lead
/// (e.g. `[-0.1s, 0.0)`) and trailing muxer overrun (`[dur, dur + 0.1s)`)
/// stitch continuously without dropping samples or bleeding into silent chapters.
const BOUNDARY_AUDIO_MARGIN_SECS: f64 = 0.5;

/// Microsecond tolerance for chapter-boundary window comparisons so accumulated
/// rational chapter durations (e.g. `30/30 + 35/30` vs `65/30`) do not misclassify
/// an adjacent chapter as nominally intersecting the window.
const BOUNDARY_EPS_SECS: f64 = 1e-6;

/// Maximum negative initial codec priming offset preserved at `t = 0` (covers AAC
/// 1024/2048-sample MDCT priming at 44.1/48 kHz and Opus pre-skip while blocking
/// unbounded negative audio preroll when video starts after audio).
const MAX_INITIAL_PRIMING_SECS: f64 = 0.05;

/// Pre-window packet preroll duration (seconds) fed to [`AudioTranscoder`] when decoding
/// mid-stream clips so MDCT/resampler state warms up and straddling boundary packets are kept.
const DECODE_PREROLL_SECS: f64 = 0.25;

/// FFmpeg's `FF_PROFILE_UNKNOWN` / `AV_PROFILE_UNKNOWN` sentinel across FFmpeg 5–9.
const PROFILE_UNKNOWN: i32 = -99;

#[cfg(test)]
pub(super) fn seconds_to_pts(secs: f64, time_base: Rational) -> i64 {
    if !secs.is_finite() || secs <= 0.0 || time_base.0 <= 0 || time_base.1 <= 0 {
        return 0;
    }
    let ts = (secs * f64::from(ffi::AV_TIME_BASE)).round() as i64;
    // SAFETY: pure rational rescaling with validated positive time bases.
    unsafe { ffi::av_rescale_q(ts, Rational(1, ffi::AV_TIME_BASE).into(), time_base.into()) }
}

fn seconds_to_pts_signed(secs: f64, time_base: Rational) -> Result<i64, EncodeError> {
    if !secs.is_finite() || time_base.0 <= 0 || time_base.1 <= 0 {
        return Err(EncodeError::InvalidConfig(
            "invalid audio timestamp or stream time base".into(),
        ));
    }
    let scaled = (secs * f64::from(ffi::AV_TIME_BASE)).round();
    if !scaled.is_finite() || scaled <= i64::MIN as f64 || scaled >= i64::MAX as f64 {
        return Err(EncodeError::InvalidConfig(
            "audio timestamp exceeds representable range".into(),
        ));
    }
    // SAFETY: pure rational rescaling with validated positive time bases.
    let rescaled = unsafe {
        ffi::av_rescale_q(
            scaled as i64,
            Rational(1, ffi::AV_TIME_BASE).into(),
            time_base.into(),
        )
    };
    if rescaled == ffi::AV_NOPTS_VALUE {
        return Err(EncodeError::InvalidConfig(
            "audio timestamp rescaling overflowed".into(),
        ));
    }
    Ok(rescaled)
}

/// Redact embedded credentials, RTMP stream keys, and URL query strings before
/// logging or returning an external audio or commentary source path in errors.
pub(super) fn redact_audio_source(path: &Path) -> String {
    let redacted = crate::ffmpeg::redact_uris(&path.display().to_string());
    let lower = redacted.to_ascii_lowercase();
    if (lower.starts_with("rtsp://") || lower.starts_with("rtsps://"))
        && let Some(q_idx) = redacted.find(['?', '#'])
    {
        let prefix = &redacted[..=q_idx];
        return if q_idx + 1 < redacted.len() {
            format!("{prefix}<redacted>")
        } else {
            prefix.to_string()
        };
    }
    redacted
}

fn validate_audio_path(path: &Path) -> Result<(), EncodeError> {
    validate_audio_source_path(path).map_err(EncodeError::InvalidConfig)
}

extern "C" fn audio_interrupt_cb(opaque: *mut c_void) -> c_int {
    // SAFETY: `InterruptibleInput` drops `ictx` before `_interrupted`, keeping the
    // `AtomicBool` pointer valid for the entire lifetime of `AVFormatContext`.
    let flag = unsafe { &*opaque.cast::<AtomicBool>() };
    flag.load(Ordering::Relaxed) as c_int
}

#[cfg(unix)]
struct PollFdAvioState {
    fd: libc::c_int,
    close_on_drop: bool,
    interrupted: Option<Arc<AtomicBool>>,
}

#[cfg(unix)]
impl Drop for PollFdAvioState {
    fn drop(&mut self) {
        if self.close_on_drop && self.fd >= 0 {
            // SAFETY: `self.fd` is uniquely owned by `self`.
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}

#[cfg(unix)]
struct CustomAvioGuard {
    pb: *mut ffi::AVIOContext,
    opaque: *mut PollFdAvioState,
}

// SAFETY: `AVIOContext` and `PollFdAvioState` are uniquely owned and accessed by one thread at a time.
#[cfg(unix)]
unsafe impl Send for CustomAvioGuard {}

#[cfg(unix)]
impl Drop for CustomAvioGuard {
    fn drop(&mut self) {
        // SAFETY: `InterruptibleInput` drops `ictx` (with `AVFMT_FLAG_CUSTOM_IO`) before
        // `CustomAvioGuard`, so `self.pb` and `self.opaque` are no longer referenced.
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

#[cfg(unix)]
extern "C" fn poll_fd_read(opaque: *mut c_void, buf: *mut u8, buf_size: c_int) -> c_int {
    if buf.is_null() || buf_size <= 0 {
        return 0;
    }
    // SAFETY: `InterruptibleInput` drops `ictx` and frees `pb` before dropping `PollFdAvioState`.
    let state = unsafe { &*opaque.cast::<PollFdAvioState>() };
    loop {
        if state
            .interrupted
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return ffi::AVERROR_EXIT;
        }
        let mut pfd = libc::pollfd {
            fd: state.fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid stack `pollfd`; 50 ms bound keeps cancellation responsive.
        let rc = unsafe { libc::poll(&mut pfd, 1, 50) };
        if rc == 0 {
            continue;
        }
        if rc < 0 {
            let err = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO);
            if err == libc::EINTR {
                continue;
            }
            return ffi::AVERROR(err);
        }
        if (pfd.revents & libc::POLLNVAL) != 0 {
            return ffi::AVERROR(libc::EBADF);
        }
        // SAFETY: `buf` is valid for `buf_size` bytes as guaranteed by FFmpeg's `AVIOContext`.
        let n = unsafe { libc::read(state.fd, buf.cast::<c_void>(), buf_size as usize) };
        if n > 0 {
            return n as c_int;
        }
        if n == 0 {
            return ffi::AVERROR_EOF;
        }
        let err = std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO);
        if err == libc::EINTR || err == libc::EAGAIN || err == libc::EWOULDBLOCK {
            continue;
        }
        return ffi::AVERROR(err);
    }
}

/// Owned FFmpeg input context paired with its `AVIOInterruptCB` cancellation state
/// (and optional poll-based custom `AVIOContext` for Unix pipes/FIFOs).
struct InterruptibleInput {
    // Drop order matters: `ictx` closes first (invoking `interrupt_callback` if needed),
    // then `_custom_avio` frees custom `pb` and closes any dup/FIFO fd, then `_interrupted` drops.
    ictx: format::context::Input,
    #[cfg(unix)]
    _custom_avio: Option<CustomAvioGuard>,
    _interrupted: Option<Arc<AtomicBool>>,
}

// SAFETY: `format::context::Input`, `CustomAvioGuard`, and `Arc<AtomicBool>` are `Send`.
unsafe impl Send for InterruptibleInput {}

impl Deref for InterruptibleInput {
    type Target = format::context::Input;

    fn deref(&self) -> &Self::Target {
        &self.ictx
    }
}

impl DerefMut for InterruptibleInput {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.ictx
    }
}

#[cfg(unix)]
fn parse_pipe_fd(s: &str) -> Option<Result<libc::c_int, EncodeError>> {
    let head = s.get(..5)?;
    if !head.eq_ignore_ascii_case("pipe:") {
        return None;
    }
    let rest = &s[5..];
    if rest.is_empty() {
        return Some(Ok(0));
    }
    Some(
        rest.parse::<libc::c_int>()
            .map_err(|_| EncodeError::InvalidConfig("invalid pipe file descriptor".into())),
    )
}

#[cfg(unix)]
fn try_build_poll_fd_avio(
    path: &Path,
    interrupted: Option<&Arc<AtomicBool>>,
) -> Result<Option<(CustomAvioGuard, Option<CString>)>, EncodeError> {
    use std::os::unix::fs::FileTypeExt;

    let Some(flag) = interrupted else {
        return Ok(None);
    };
    let s = path
        .to_str()
        .ok_or_else(|| EncodeError::InvalidConfig("audio source path is not valid UTF-8".into()))?;

    let (fd, hint_path) = if let Some(fd_res) = parse_pipe_fd(s) {
        let src_fd = fd_res?;
        // Duplicate the descriptor with CLOEXEC so dropping our AVIO never closes the caller's fd.
        // SAFETY: `fcntl(F_DUPFD_CLOEXEC)` on a caller-supplied fd either returns a valid dup or `-1`.
        let dup_fd = unsafe { libc::fcntl(src_fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup_fd < 0 {
            let err = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EBADF);
            return Err(ffmpeg::Error::from(ffi::AVERROR(err)).into());
        }
        (dup_fd, None)
    } else if !is_network_destination(path) {
        let local = local_ffmpeg_path(path);
        let is_fifo = std::fs::metadata(local).is_ok_and(|m| m.file_type().is_fifo());
        if !is_fifo {
            return Ok(None);
        }
        let local_str = local.to_str().ok_or_else(|| {
            EncodeError::InvalidConfig("audio source path is not valid UTF-8".into())
        })?;
        let c_local = CString::new(local_str)
            .map_err(|_| EncodeError::InvalidConfig("audio source path contains NUL".into()))?;
        // Open FIFO with `O_NONBLOCK` so missing writers never block `open(2)` before `poll()`.
        // SAFETY: `c_local` is a valid NUL-terminated path.
        let fifo_fd = unsafe {
            libc::open(
                c_local.as_ptr(),
                libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fifo_fd < 0 {
            let err = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO);
            return Err(ffmpeg::Error::from(ffi::AVERROR(err)).into());
        }
        (fifo_fd, Some(c_local))
    } else {
        return Ok(None);
    };

    const AVIO_BUF_SIZE: usize = 8192;
    let state = Box::new(PollFdAvioState {
        fd,
        close_on_drop: true,
        interrupted: Some(Arc::clone(flag)),
    });
    let opaque = Box::into_raw(state);
    // SAFETY: `av_malloc` allocates an FFmpeg-owned buffer freed in `CustomAvioGuard::drop`.
    let avio_buf = unsafe { ffi::av_malloc(AVIO_BUF_SIZE) }.cast::<u8>();
    if avio_buf.is_null() {
        // SAFETY: `opaque` was just created via `Box::into_raw`.
        unsafe { drop(Box::from_raw(opaque)) };
        return Err(ffmpeg::Error::from(ffi::AVERROR(ffi::ENOMEM)).into());
    }
    // SAFETY: `avio_buf` and `opaque` are valid; `poll_fd_read` is our read callback.
    let pb = unsafe {
        ffi::avio_alloc_context(
            avio_buf,
            AVIO_BUF_SIZE as c_int,
            0,
            opaque.cast::<c_void>(),
            Some(poll_fd_read),
            None,
            None,
        )
    };
    if pb.is_null() {
        // SAFETY: `avio_alloc_context` failed; release both buffer and opaque state.
        unsafe {
            ffi::av_free(avio_buf.cast::<c_void>());
            drop(Box::from_raw(opaque));
        }
        return Err(ffmpeg::Error::from(ffi::AVERROR(ffi::ENOMEM)).into());
    }
    Ok(Some((CustomAvioGuard { pb, opaque }, hint_path)))
}

fn open_input_interruptible(
    path: &Path,
    interrupted: Option<&Arc<AtomicBool>>,
) -> Result<InterruptibleInput, EncodeError> {
    validate_audio_path(path)?;
    // Only attach cancellation hooks to potentially blocking inputs (pipes, FIFOs, sockets,
    // and network URLs). Plain local regular files stay non-blocking and must not abort
    // pre-first-frame cancelled jobs before `session.run` records the `Cancelled` outcome.
    let interrupted = (!is_local_regular_file(path))
        .then_some(interrupted)
        .flatten();
    if interrupted.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(EncodeError::Cancelled);
    }

    #[cfg(unix)]
    let custom_avio = try_build_poll_fd_avio(path, interrupted)?;

    let effective_str = path
        .to_str()
        .ok_or_else(|| EncodeError::InvalidConfig("audio source path is not valid UTF-8".into()))?;
    // Normalize `file:` / `file://` URIs before handing them to FFmpeg so the opened path
    // always matches the normalized filesystem path checked by collision guards.
    let open_path = if effective_str
        .get(..5)
        .is_some_and(|h| h.eq_ignore_ascii_case("file:"))
    {
        local_ffmpeg_path(path)
    } else {
        path
    };
    let open_str = open_path
        .to_str()
        .ok_or_else(|| EncodeError::InvalidConfig("audio source path is not valid UTF-8".into()))?;
    let c_open = CString::new(open_str)
        .map_err(|_| EncodeError::InvalidConfig("audio source path contains NUL".into()))?;
    let interrupted_owned = interrupted.cloned();

    // SAFETY: allocates an `AVFormatContext`, attaches `AVIOInterruptCB` pointing to
    // `interrupted_owned` (which stays alive in `InterruptibleInput` until after `ictx` drops),
    // opens the input, and probes stream info.
    unsafe {
        let mut raw = ffi::avformat_alloc_context();
        if raw.is_null() {
            return Err(ffmpeg::Error::from(ffi::AVERROR(ffi::ENOMEM)).into());
        }
        if let Some(ref flag) = interrupted_owned {
            (*raw).interrupt_callback = ffi::AVIOInterruptCB {
                callback: Some(audio_interrupt_cb),
                opaque: Arc::as_ptr(flag).cast::<c_void>().cast_mut(),
            };
        }

        #[cfg(unix)]
        let (custom_guard, open_url_ptr) = match custom_avio {
            Some((guard, hint)) => {
                (*raw).pb = guard.pb;
                (*raw).flags |= ffi::AVFMT_FLAG_CUSTOM_IO;
                let ptr = hint.as_ref().map_or(ptr::null(), |c| c.as_ptr());
                (Some((guard, hint)), ptr)
            }
            None => (None, c_open.as_ptr()),
        };
        #[cfg(not(unix))]
        let open_url_ptr = c_open.as_ptr();

        let rc = ffi::avformat_open_input(&mut raw, open_url_ptr, ptr::null_mut(), ptr::null_mut());
        if rc < 0 {
            // `avformat_open_input` frees `raw` on failure (leaving custom `pb` for `custom_guard`).
            if interrupted_owned
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
                || rc == ffi::AVERROR_EXIT
            {
                return Err(EncodeError::Cancelled);
            }
            return Err(ffmpeg::Error::from(rc).into());
        }

        let mut wrapped = InterruptibleInput {
            ictx: format::context::Input::wrap(raw),
            #[cfg(unix)]
            _custom_avio: custom_guard.map(|(g, _)| g),
            _interrupted: interrupted_owned,
        };
        let rc = ffi::avformat_find_stream_info(wrapped.ictx.as_mut_ptr(), ptr::null_mut());
        if rc < 0 {
            if wrapped
                ._interrupted
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
                || rc == ffi::AVERROR_EXIT
            {
                return Err(EncodeError::Cancelled);
            }
            return Err(ffmpeg::Error::from(rc).into());
        }
        if wrapped
            ._interrupted
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Err(EncodeError::Cancelled);
        }
        Ok(wrapped)
    }
}

pub(super) fn is_valid_time_base(tb: Rational) -> bool {
    tb.0 > 0 && tb.1 > 0
}

fn is_local_regular_file(path: &Path) -> bool {
    let local = local_ffmpeg_path(path);
    local
        .to_str()
        .is_some_and(|s| !has_ffmpeg_protocol_prefix(s))
        && std::fs::metadata(local).is_ok_and(|m| m.is_file())
}

/// Drain remaining packets and buffered transport bytes on a non-seekable input
/// (e.g. FIFO/pipe) before closing it so sequential producers finish writing without
/// `EPIPE` or deadlocking before opening the next segment.
fn drain_non_seekable(ictx: &mut format::context::Input, interrupted: Option<&Arc<AtomicBool>>) {
    let is_interrupted = || interrupted.is_some_and(|flag| flag.load(Ordering::Relaxed));
    if is_input_seekable(ictx) || is_interrupted() {
        return;
    }
    loop {
        if is_interrupted() {
            return;
        }
        let mut packet = ffmpeg::Packet::empty();
        if packet.read(ictx).is_err() {
            break;
        }
    }
    // Consume any trailing container bytes (e.g. post-mdat atoms in faststart MP4)
    // so the underlying pipe reaches OS EOF cleanly before closing.
    // SAFETY: `ictx` owns a live `AVFormatContext` that is about to be dropped.
    unsafe {
        let pb = (*ictx.as_mut_ptr()).pb;
        if !pb.is_null() {
            let mut scratch = [0u8; 8192];
            while !is_interrupted()
                && ffi::avio_read(pb, scratch.as_mut_ptr(), scratch.len() as i32) > 0
            {}
        }
    }
}

fn packet_is_discard(packet: &ffmpeg::Packet) -> bool {
    // SAFETY: `packet` owns a live `AVPacket`. Reading raw `flags` avoids `ffmpeg-next`'s
    // `Packet::flags()` truncation, which strips `AV_PKT_FLAG_DISCARD`.
    unsafe { ((*ffmpeg::packet::Ref::as_ptr(packet)).flags & ffi::AV_PKT_FLAG_DISCARD) != 0 }
}

fn packet_is_corrupt(packet: &ffmpeg::Packet) -> bool {
    // SAFETY: `packet` owns a live `AVPacket`.
    unsafe { ((*ffmpeg::packet::Ref::as_ptr(packet)).flags & ffi::AV_PKT_FLAG_CORRUPT) != 0 }
}

/// True when a negative-PTS packet at `t = 0` is a single codec MDCT priming frame
/// immediately straddling the timeline origin (e.g. AAC `-1024, dur=1024` or Opus pre-skip).
fn is_initial_priming(out_pts: i64, pkt_dur: i64, min_priming_pts: i64) -> bool {
    out_pts < 0
        && out_pts >= min_priming_pts
        && (pkt_dur <= 0 || out_pts.saturating_add(pkt_dur) >= 0)
}

fn extradata_slice(raw: &ffi::AVCodecParameters) -> &[u8] {
    if raw.extradata.is_null() || raw.extradata_size <= 0 {
        &[]
    } else {
        // SAFETY: `raw` is a live `AVCodecParameters` with non-null `extradata` of `extradata_size` bytes.
        unsafe { std::slice::from_raw_parts(raw.extradata, raw.extradata_size as usize) }
    }
}

/// Validate that a subsequent chained chapter's audio stream can be stream-copied
/// cleanly into the muxer track opened from the first audible chapter.
fn check_audio_params_compatible(
    expected: &codec::Parameters,
    candidate: &codec::Parameters,
    path: &Path,
) -> Result<(), EncodeError> {
    // SAFETY: both `Parameters` values own live `AVCodecParameters`.
    let (a, b) = unsafe { (&*expected.as_ptr(), &*candidate.as_ptr()) };
    if a.codec_id != b.codec_id {
        return Err(EncodeError::InvalidConfig(format!(
            "chained audio chapter '{}' uses codec {:?}, expected {:?}",
            redact_audio_source(path),
            candidate.id(),
            expected.id(),
        )));
    }
    if a.sample_rate != b.sample_rate {
        return Err(EncodeError::InvalidConfig(format!(
            "chained audio chapter '{}' uses {} Hz sample rate, expected {} Hz",
            redact_audio_source(path),
            b.sample_rate,
            a.sample_rate,
        )));
    }
    if a.ch_layout.nb_channels != b.ch_layout.nb_channels {
        return Err(EncodeError::InvalidConfig(format!(
            "chained audio chapter '{}' has {} audio channels, expected {}",
            redact_audio_source(path),
            b.ch_layout.nb_channels,
            a.ch_layout.nb_channels,
        )));
    }
    let a_unspec = a.ch_layout.order == ffi::AVChannelOrder::AV_CHANNEL_ORDER_UNSPEC;
    let b_unspec = b.ch_layout.order == ffi::AVChannelOrder::AV_CHANNEL_ORDER_UNSPEC;
    // SAFETY: both `ch_layout` structs live inside valid `AVCodecParameters`.
    if !a_unspec
        && !b_unspec
        && unsafe { ffi::av_channel_layout_compare(&a.ch_layout, &b.ch_layout) } != 0
    {
        return Err(EncodeError::InvalidConfig(format!(
            "chained audio chapter '{}' has an incompatible channel layout",
            redact_audio_source(path),
        )));
    }
    // Container demuxers report different dummy `bits_per_coded_sample` values for compressed
    // codecs (e.g. 16 in MP4 vs 32 in MKV for identical AAC-LC streams); only enforce coded
    // sample width and block alignment for PCM/ADPCM codecs where it defines packet framing.
    // SAFETY: `avcodec_get_name` always returns a valid static NUL-terminated string.
    let codec_name =
        unsafe { std::ffi::CStr::from_ptr(ffi::avcodec_get_name(a.codec_id)) }.to_bytes();
    if codec_name.starts_with(b"pcm_") || codec_name.starts_with(b"adpcm_") {
        if a.bits_per_coded_sample != b.bits_per_coded_sample {
            return Err(EncodeError::InvalidConfig(format!(
                "chained audio chapter '{}' uses {}-bit coded audio samples, expected {}-bit",
                redact_audio_source(path),
                b.bits_per_coded_sample,
                a.bits_per_coded_sample,
            )));
        }
        if a.block_align != b.block_align {
            return Err(EncodeError::InvalidConfig(format!(
                "chained audio chapter '{}' uses block_align {}, expected {}",
                redact_audio_source(path),
                b.block_align,
                a.block_align,
            )));
        }
    }
    if a.profile != PROFILE_UNKNOWN && b.profile != PROFILE_UNKNOWN && a.profile != b.profile {
        return Err(EncodeError::InvalidConfig(format!(
            "chained audio chapter '{}' uses audio profile {}, expected {}",
            redact_audio_source(path),
            b.profile,
            a.profile,
        )));
    }
    if extradata_slice(a) != extradata_slice(b) {
        return Err(EncodeError::InvalidConfig(format!(
            "chained audio chapter '{}' has incompatible codec extradata for stream copy",
            redact_audio_source(path),
        )));
    }
    Ok(())
}

/// Measure actual non-discarded video duration on a seekable local container lacking a complete
/// non-discarding frame index (Matroska/WebM, fragmented MP4, edit-list MP4, MPEG-TS).
fn measure_seekable_video_duration(
    ictx: &mut format::context::Input,
    video_index: usize,
    video_tb: Rational,
    has_video_start: bool,
    video_start_secs: f64,
    dur_hint_secs: Option<f64>,
    fps: Option<f64>,
) -> Option<f64> {
    const MAX_SCAN_PACKETS: usize = 10_000_000;
    if !is_valid_time_base(video_tb) {
        return None;
    }
    let tb_secs = f64::from(video_tb);
    let frame_dur = fps.map_or(0.0, |f| 1.0 / f);
    let hint_end = dur_hint_secs.map_or(video_start_secs + 3600.0, |d| video_start_secs + d);
    // Start 2 seconds before `hint_end` so B-frame reordering in final GOPs never lands
    // after the highest-PTS packet; fall back to `video_start_secs` if empty.
    let seek_candidates = [(hint_end - 2.0).max(video_start_secs), video_start_secs];

    for (attempt, &target_secs) in seek_candidates.iter().enumerate() {
        if attempt > 0 && (target_secs - seek_candidates[attempt - 1]).abs() < 1e-6 {
            continue;
        }
        let target_pts = (target_secs / tb_secs).round();
        if !target_pts.is_finite() || target_pts <= i64::MIN as f64 || target_pts >= i64::MAX as f64
        {
            continue;
        }
        // SAFETY: `ictx` is live and `video_index` belongs to it.
        let seek_ret = unsafe {
            ffi::av_seek_frame(
                ictx.as_mut_ptr(),
                video_index as i32,
                target_pts as i64,
                ffi::AVSEEK_FLAG_BACKWARD,
            )
        };
        if seek_ret < 0 {
            continue;
        }

        let mut max_end: Option<f64> = None;
        let mut min_start: Option<f64> = None;
        let mut seen_packets = 0usize;
        let mut hit_cap = false;
        loop {
            // Fresh Packet per read so `Drop` calls `av_packet_unref` every iteration (no leak).
            let mut packet = ffmpeg::Packet::empty();
            match packet.read(ictx) {
                Ok(()) => {
                    seen_packets += 1;
                    if seen_packets > MAX_SCAN_PACKETS {
                        hit_cap = true;
                        break;
                    }
                    if packet.stream() != video_index
                        || packet_is_discard(&packet)
                        || packet_is_corrupt(&packet)
                    {
                        continue;
                    }
                    if let Some(pts) = packet.pts().filter(|&p| p != ffi::AV_NOPTS_VALUE) {
                        let pkt_start = pts as f64 * tb_secs;
                        let pkt_dur = if packet.duration() > 0 {
                            (packet.duration() as f64 * tb_secs).max(frame_dur)
                        } else {
                            frame_dur
                        };
                        min_start = Some(min_start.map_or(pkt_start, |m| m.min(pkt_start)));
                        let end = pkt_start + pkt_dur;
                        max_end = Some(max_end.map_or(end, |m| m.max(end)));
                    }
                }
                Err(ffmpeg::Error::Eof) => break,
                // Truncated local files often surface `InvalidData`/`EIO` at the cut point;
                // stop this attempt so packets already read (or the fallback attempt from
                // `video_start_secs`) determine the actual readable duration.
                Err(_) => break,
            }
        }
        if hit_cap {
            return None;
        }
        if let Some(end) = max_end {
            let origin = if has_video_start {
                video_start_secs
            } else {
                min_start.unwrap_or(0.0).min(0.0)
            };
            let dur = end - origin;
            if dur.is_finite() && dur > 0.0 {
                // Snap CFR durations quantized by coarse container time bases (e.g. 1 ms MKV)
                // back to exact `frames / fps` while preserving non-integer VFR durations.
                if let Some(f) = fps {
                    let exact_frames = dur * f;
                    let rounded = exact_frames.round();
                    if rounded >= 1.0 && (exact_frames - rounded).abs() < 0.25 {
                        return Some(rounded / f);
                    }
                }
                return Some(dur);
            }
        }
    }
    None
}

struct ChapterTiming {
    origin_secs: f64,
    duration_secs: f64,
    seeked: bool,
}

/// Measure a chapter's video origin and duration (or audio timeline when audio-only).
/// A chapter's video defines its place in the recording even when audio is absent.
///
/// Only local regular files (`allow_seek_measure == true`) perform seek-based tail
/// duration measurement; remote/HTTP(S) and non-seekable streams stay single-open
/// without issuing range seeks or reopens.
fn chapter_timing(
    ictx: &mut format::context::Input,
    allow_seek_measure: bool,
) -> Result<ChapterTiming, EncodeError> {
    let seekable = is_input_seekable(ictx);
    let fmt_name = ictx.format().name().to_ascii_lowercase();
    let is_matroska = fmt_name.contains("matroska") || fmt_name.contains("webm");
    let container_dur_secs = if ictx.duration() > 0 {
        let s = ictx.duration() as f64 / f64::from(ffi::AV_TIME_BASE);
        (s.is_finite() && s > 0.0).then_some(s)
    } else {
        None
    };

    if let Some(stream) = ictx.streams().best(ffmpeg::media::Type::Video) {
        let video_index = stream.index();
        let tb = stream.time_base();
        if !is_valid_time_base(tb) {
            return Err(EncodeError::InvalidConfig(
                "chained chapter video stream has invalid time base".into(),
            ));
        }
        let tb_secs = f64::from(tb);
        let has_video_start = stream.start_time() != ffi::AV_NOPTS_VALUE;
        let origin_secs = if has_video_start {
            stream.start_time() as f64 * tb_secs
        } else {
            0.0
        };
        let fps = stream_frame_rate(ictx, &stream, None)
            .map(|r| r.0 as f64 / r.1 as f64)
            .filter(|f| f.is_finite() && *f > 0.0);
        let stream_dur_secs = (stream.duration() > 0)
            .then(|| stream.duration() as f64 * tb_secs)
            .filter(|d| d.is_finite() && *d > 0.0);
        let frame_count_dur = fps
            .filter(|_| stream.frames() > 0)
            .map(|f| stream.frames() as f64 / f);

        if let Some(exact_frames) = exact_frame_count(ictx, &stream) {
            let exact_dur = fps
                .map(|f| exact_frames as f64 / f)
                .or(stream_dur_secs)
                .filter(|d| d.is_finite() && *d > 0.0);
            if let Some(duration_secs) = exact_dur {
                return Ok(ChapterTiming {
                    origin_secs,
                    duration_secs,
                    seeked: false,
                });
            }
        }
        // Truncated indexed files and unfragmented edit-list movies expose exact visible
        // frame counts directly from in-memory `AVIndexEntry` tables (matching `FileSource`
        // without scanning packets from disk or reusing stale header durations).
        if allow_seek_measure
            && let Some(visible_frames) = indexed_visible_frame_count(ictx, &stream)
            && let Some(duration_secs) = fps
                .map(|f| visible_frames as f64 / f)
                .filter(|d| d.is_finite() && *d > 0.0)
        {
            return Ok(ChapterTiming {
                origin_secs,
                duration_secs,
                seeked: false,
            });
        }

        let adjusted_container = container_dur_secs.map(|d| {
            if is_matroska && has_video_start && origin_secs > 0.0 && d > origin_secs {
                d - origin_secs
            } else {
                d
            }
        });
        let hint_dur_secs = stream_dur_secs.or(adjusted_container);
        let mut seeked = false;
        let measured = if seekable && allow_seek_measure {
            seeked = true;
            measure_seekable_video_duration(
                ictx,
                video_index,
                tb,
                has_video_start,
                origin_secs,
                hint_dur_secs,
                fps,
            )
        } else {
            None
        };
        let duration_secs = measured
            .or(stream_dur_secs)
            .or(frame_count_dur)
            .or(adjusted_container)
            .ok_or_else(|| {
                EncodeError::InvalidConfig(
                    "cannot determine chained video duration for audio copy".into(),
                )
            })?;
        if !duration_secs.is_finite() || duration_secs <= 0.0 {
            return Err(EncodeError::InvalidConfig(
                "cannot determine chained video duration for audio copy".into(),
            ));
        }
        return Ok(ChapterTiming {
            origin_secs,
            duration_secs,
            seeked,
        });
    }

    let stream = ictx
        .streams()
        .best(ffmpeg::media::Type::Audio)
        .ok_or_else(|| {
            EncodeError::InvalidConfig("chapter has no audio or video timeline".into())
        })?;
    let tb = stream.time_base();
    if !is_valid_time_base(tb) {
        return Err(EncodeError::InvalidConfig(
            "chained chapter audio stream has invalid time base".into(),
        ));
    }
    let tb_secs = f64::from(tb);
    // Preserve small negative AAC priming on audio-only chapters while rebasing positive starts.
    let origin_secs = if stream.start_time() != ffi::AV_NOPTS_VALUE {
        (stream.start_time() as f64 * tb_secs).max(0.0)
    } else {
        0.0
    };
    let stream_dur_secs = (stream.duration() > 0)
        .then(|| stream.duration() as f64 * tb_secs)
        .filter(|d| d.is_finite() && *d > 0.0);
    let duration_secs = stream_dur_secs.or(container_dur_secs).ok_or_else(|| {
        EncodeError::InvalidConfig("cannot determine chained audio duration for audio copy".into())
    })?;
    if !duration_secs.is_finite() || duration_secs <= 0.0 {
        return Err(EncodeError::InvalidConfig(
            "cannot determine chained audio duration for audio copy".into(),
        ));
    }
    Ok(ChapterTiming {
        origin_secs,
        duration_secs,
        seeked: false,
    })
}

/// Video stream start time for single-file origin rebasing (0.0 for audio-only files so
/// AAC priming and intentional delayed audio-only clips keep their native origin).
fn single_file_origin(ictx: &format::context::Input) -> f64 {
    let Some(stream) = ictx.streams().best(ffmpeg::media::Type::Video) else {
        return 0.0;
    };
    let tb = stream.time_base();
    if stream.start_time() == ffi::AV_NOPTS_VALUE || !is_valid_time_base(tb) {
        return 0.0;
    }
    let secs = stream.start_time() as f64 * f64::from(tb);
    if secs.is_finite() { secs } else { 0.0 }
}

fn seek_chapter_to_window_start(
    ictx: &mut format::context::Input,
    path: &Path,
    start_time_secs: f64,
    chapter_start_secs: f64,
    shift_secs: f64,
) {
    // Non-seekable streams (pipes, FIFOs) and remote URLs (e.g. HTTP 206) must filter
    // sequentially from packet 0 so one-shot remote streams stay single-GET and pipes never
    // skip past target audio on bogus seek success.
    if start_time_secs <= chapter_start_secs
        || !is_local_regular_file(path)
        || !is_input_seekable(ictx)
    {
        return;
    }
    let local_secs = start_time_secs - shift_secs;
    let seek_ts = (local_secs * f64::from(ffi::AV_TIME_BASE)).round();
    if !seek_ts.is_finite() || seek_ts <= i64::MIN as f64 || seek_ts >= i64::MAX as f64 {
        return;
    }
    let seek_ts = seek_ts as i64;
    match ictx.seek(seek_ts, ..seek_ts) {
        Ok(()) => log::info!(
            "Audio passthrough: seeking {} to {start_time_secs:.3}s",
            redact_audio_source(path)
        ),
        Err(e) => log::warn!(
            "Audio passthrough seek to {start_time_secs:.3}s failed for {} ({e}); \
             falling back to packet filtering from the beginning",
            redact_audio_source(path)
        ),
    }
}

fn container_allows_equal_dts(container: crate::output::Container) -> bool {
    let name = CString::new(ContainerPolicy::for_container(container).muxer_name())
        .expect("static muxer name");
    // SAFETY: `av_guess_format` performs a read-only registry lookup returning a static descriptor.
    let fmt = unsafe { ffi::av_guess_format(name.as_ptr(), std::ptr::null(), std::ptr::null()) };
    if fmt.is_null() {
        return false;
    }
    // SAFETY: non-null static `AVOutputFormat` owned by libavformat.
    unsafe { ((*fmt).flags & ffi::AVFMT_TS_NONSTRICT) != 0 }
}

struct PlannedChapter {
    path: PathBuf,
    chapter_start_secs: f64,
    next_start_secs: f64,
    shift_secs: f64,
    prev_chapter_has_audio: bool,
    next_chapter_has_audio: bool,
}

enum RemainingSegment {
    /// Pre-scanned regular-file chapter with known neighbor audio flags and timing.
    Planned(PlannedChapter),
    /// One-shot / non-regular chapter opened lazily once on demand (e.g. FIFO or URL).
    Lazy(PathBuf),
}

fn is_headerless_aac(params: &codec::Parameters) -> bool {
    if params.id() != codec::Id::AAC {
        return false;
    }
    // SAFETY: `params` owns a live `AVCodecParameters`.
    unsafe {
        let raw = &*params.as_ptr();
        raw.extradata.is_null() || raw.extradata_size <= 0
    }
}

pub(super) enum AudioPassthrough {
    File(Box<FileAudio>),
    Live(LiveAudio),
    Transcode(Box<AudioTranscoder>),
}

impl AudioPassthrough {
    pub(super) fn open(
        config: &EncoderConfig,
        live: Option<LiveAudio>,
    ) -> Result<Option<Self>, EncodeError> {
        config
            .audio_cleanup
            .validate()
            .map_err(EncodeError::InvalidConfig)?;
        if let Some(ref comm) = config.commentary {
            comm.validate().map_err(EncodeError::InvalidConfig)?;
        }
        let delay_ms = config
            .audio_delay
            .resolved_offset_ms(config.pipeline_delay_ms, config.audio_is_co_clocked)
            .map_err(EncodeError::InvalidConfig)?;
        let allow_equal_dts = container_allows_equal_dts(config.container);
        let decode_preroll = config.audio_cleanup.is_enabled() || config.commentary.is_some();

        let primary = if let Some(source) = live {
            if config.audio_source.is_some() {
                return Err(EncodeError::InvalidConfig(
                    "select either live or file audio".into(),
                ));
            }
            source.configure_for_delay_ms(config.pipeline_delay_ms.max(0.0) + delay_ms.abs());
            source
                .set_delay_ms(delay_ms)
                .map_err(EncodeError::InvalidConfig)?;
            Some(TranscodeSource::Live(source))
        } else {
            match &config.audio_source {
                Some(paths) => FileAudio::open(
                    paths,
                    config.audio_window,
                    delay_ms / 1000.0,
                    allow_equal_dts,
                    decode_preroll,
                    config.audio_is_co_clocked,
                    config.interrupted.as_ref(),
                )?
                .map(|file| TranscodeSource::File(Box::new(file))),
                None => None,
            }
        };

        let commentary = if let Some(ref comm) = config.commentary {
            let comm_delay_ms = comm
                .delay
                .resolved_offset_ms(config.pipeline_delay_ms, config.commentary_is_co_clocked)
                .map_err(EncodeError::InvalidConfig)?;
            let file = FileAudio::open(
                std::slice::from_ref(&comm.source),
                config.commentary_window,
                comm_delay_ms / 1000.0,
                allow_equal_dts,
                true,
                config.commentary_is_co_clocked,
                config.interrupted.as_ref(),
            )?
            .ok_or_else(|| {
                EncodeError::InvalidConfig(format!(
                    "commentary source '{}' contains no audio stream",
                    redact_audio_source(&comm.source)
                ))
            })?;
            Some((TranscodeSource::File(Box::new(file)), comm.clone()))
        } else {
            None
        };

        match (primary, commentary) {
            (None, None) => Ok(None),
            (Some(source), None) if !config.audio_cleanup.is_enabled() => {
                let passthrough = match source {
                    TranscodeSource::File(file) => Self::File(file),
                    TranscodeSource::Live(live) => Self::Live(live),
                };
                if config.container.is_fragmented() && is_headerless_aac(&passthrough.parameters())
                {
                    passthrough.discard();
                    return Err(EncodeError::InvalidConfig(
                        "stream-copying ADTS AAC without AudioSpecificConfig into fragmented MP4 \
                         (fMP4) is unsupported; enable --audio-cleanup to transcode to AAC-LC or \
                         use --container mp4 or mkv"
                            .into(),
                    ));
                }
                Ok(Some(passthrough))
            }
            (primary, commentary) => {
                let transcoder = AudioTranscoder::open(
                    primary,
                    commentary,
                    config.audio_cleanup,
                    allow_equal_dts,
                    config.interrupted.clone(),
                )?;
                Ok(Some(Self::Transcode(Box::new(transcoder))))
            }
        }
    }

    pub(super) fn parameters(&self) -> codec::Parameters {
        match self {
            // Deep-copy `AVStream::codecpar` so live egress threads never read it
            // concurrently while libavformat's demuxer mutates stream fields in place.
            Self::File(file) => file.parameters(),
            Self::Live(source) => source.parameters.clone(),
            Self::Transcode(transcoder) => transcoder.parameters(),
        }
    }

    pub(super) fn set_time_base(&mut self, tb: Rational) {
        match self {
            Self::File(file) if is_valid_time_base(tb) => {
                file.output_time_base = tb;
            }
            Self::Transcode(transcoder) => transcoder.set_time_base(tb),
            Self::File(_) | Self::Live(_) => {}
        }
    }

    pub(super) fn time_base(&self) -> Rational {
        match self {
            Self::File(file) => file.time_base(),
            Self::Live(_) => LIVE_AUDIO_TIME_BASE,
            Self::Transcode(transcoder) => transcoder.time_base(),
        }
    }

    pub(super) fn discard(&self) {
        match self {
            Self::File(_) => {}
            Self::Live(source) => source.discard(),
            Self::Transcode(transcoder) => transcoder.discard(),
        }
    }

    /// Positive leading silence gap (in microseconds) before the first real output audio packet.
    ///
    /// For file audio with a non-zero clip `window.start()`, source audio preceding the clip start
    /// fills the first `window.start()` seconds of a positive delay, so only `(delay - window.start()).max(0)`
    /// remains uncovered at output time 0.
    pub(super) fn leading_silence_limit_us(&self) -> i64 {
        match self {
            Self::File(file) => file.leading_silence_limit_us(),
            Self::Live(source) => source.delay_us().max(0),
            Self::Transcode(transcoder) => transcoder.leading_silence_limit_us(),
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
            Self::Transcode(transcoder) => transcoder.next_until(max_pts),
        }
    }

    pub(super) fn cap_end_us(&mut self, end_us: i64) {
        if let Self::Transcode(transcoder) = self {
            transcoder.cap_end_us(end_us);
        }
    }

    pub(super) fn flush(&mut self) -> Result<Vec<ffmpeg::Packet>, EncodeError> {
        match self {
            Self::File(_) | Self::Live(_) => Ok(Vec::new()),
            Self::Transcode(transcoder) => transcoder.flush(),
        }
    }
}

struct PendingPacket {
    packet: ffmpeg::Packet,
    source_dts: i64,
    raw_out_pts: i64,
    raw_out_dts: i64,
    is_sub_tick: bool,
}

/// Multi-segment file audio stream copy preserving chapter positions on the video timeline.
pub(super) struct FileAudio {
    ictx: Option<InterruptibleInput>,
    interrupted: Option<Arc<AtomicBool>>,
    initial_params: codec::Parameters,
    input_stream_index: usize,
    input_time_base: Rational,
    output_time_base: Rational,
    window: crate::ProcessingWindow,
    delay_secs: f64,
    allow_equal_dts: bool,
    decode_preroll: bool,
    rebase_origin_from_first_packet: bool,
    exhausted: bool,
    remaining_segments: VecDeque<RemainingSegment>,
    shift_secs: f64,
    chapter_start_secs: f64,
    next_start_secs: f64,
    prev_chapter_has_audio: bool,
    next_chapter_has_audio: bool,
    chained: bool,
    chapter_seq: u64,
    /// Last emitted DTS across the entire output (used to seed `boundary_min_dts` and enforce
    /// cross-chapter monotonicity when coarse timestamps collide on a boundary tick).
    last_emitted_dts: Option<i64>,
    /// Last un-nudged output DTS emitted across the output (detects whether a sub-tick packet
    /// only rounded up onto the chapter boundary versus genuinely overrunning it).
    last_raw_out_dts: Option<i64>,
    /// Whether the last emitted packet was shorter than its chapter's input time-base tick.
    last_packet_sub_tick: bool,
    /// Strict exclusive lower DTS bound frozen at each chapter transition to trim
    /// cross-chapter overlap without dropping sub-ms quantized packets within a chapter.
    boundary_min_dts: Option<i64>,
    /// Last emitted DTS within the current chapter (enforces strictly increasing DTS on
    /// containers without `AVFMT_TS_NONSTRICT`).
    within_chapter_last_dts: Option<i64>,
    /// Last un-nudged source DTS (in `input_time_base`) emitted within the current chapter
    /// so strict-DTS nudging does not misclassify subsequent equal-DTS packets as backwards.
    within_chapter_last_source_dts: Option<i64>,
    pending: Option<PendingPacket>,
}

impl FileAudio {
    pub(super) fn parameters(&self) -> codec::Parameters {
        self.initial_params.clone()
    }

    pub(super) fn time_base(&self) -> Rational {
        self.output_time_base
    }

    pub(super) fn leading_silence_limit_us(&self) -> i64 {
        let gap_secs = (self.delay_secs - self.window.start()).max(0.0);
        (gap_secs * 1_000_000.0).round() as i64
    }

    pub(super) fn window_duration_secs(&self) -> Option<f64> {
        self.window
            .end()
            .map(|end| (end - self.window.start()).max(0.0))
    }

    pub(super) fn chapter_seq(&self) -> u64 {
        self.chapter_seq
    }

    pub(super) fn is_exhausted(&self) -> bool {
        self.exhausted && self.pending.is_none()
    }

    /// Output-timeline end of the current chapter when followed by a silent/video-only
    /// chapter so transcoding never overruns into the silent gap.
    pub(super) fn chapter_end_secs(&self) -> Option<f64> {
        (self.chained && !self.next_chapter_has_audio)
            .then(|| (self.next_start_secs - self.window.start() + self.delay_secs).max(0.0))
    }

    fn is_interrupted(&self) -> bool {
        self.interrupted
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    fn open(
        sources: &[PathBuf],
        window: crate::ProcessingWindow,
        delay_secs: f64,
        allow_equal_dts: bool,
        decode_preroll: bool,
        is_co_clocked: bool,
        interrupted: Option<&Arc<AtomicBool>>,
    ) -> Result<Option<Self>, EncodeError> {
        let Some(first_path) = sources.first() else {
            return Ok(None);
        };
        if sources.len() == 1 {
            return Self::open_single(
                first_path,
                window,
                delay_secs,
                allow_equal_dts,
                decode_preroll,
                is_co_clocked,
                interrupted,
            );
        }
        // Check filesystem metadata without opening FIFOs/pipes or remote URLs: only plain
        // local regular-file chains support upfront scanning and reopening.
        let all_regular_files = sources.iter().all(|p| is_local_regular_file(p));
        if all_regular_files {
            Self::open_chained_seekable(
                sources,
                window,
                delay_secs,
                allow_equal_dts,
                decode_preroll,
                interrupted,
            )
        } else {
            Self::open_chained_streaming(
                sources,
                window,
                delay_secs,
                allow_equal_dts,
                decode_preroll,
                interrupted,
            )
        }
    }

    fn open_single(
        source_path: &Path,
        window: crate::ProcessingWindow,
        delay_secs: f64,
        allow_equal_dts: bool,
        decode_preroll: bool,
        is_co_clocked: bool,
        interrupted: Option<&Arc<AtomicBool>>,
    ) -> Result<Option<Self>, EncodeError> {
        let mut ictx = open_input_interruptible(source_path, interrupted)?;
        let interruptible = !is_local_regular_file(source_path);
        let Some(audio_stream) = ictx.streams().best(ffmpeg::media::Type::Audio) else {
            return Ok(None);
        };
        let input_stream_index = audio_stream.index();
        let input_time_base = audio_stream.time_base();
        if !is_valid_time_base(input_time_base) {
            return Err(EncodeError::InvalidConfig(format!(
                "audio stream in '{}' has invalid time base",
                redact_audio_source(source_path)
            )));
        }
        // Deep-copy codec parameters so `initial_params` owns its copy independently of `ictx`.
        let initial_params = audio_stream.parameters().clone();
        // Co-clocked audio-only local files keep `origin_secs = 0.0` (preserving AAC priming
        // and intentional file offsets), while independent live transport streams (e.g. MPEG-TS
        // with +1.4 s default muxdelay or non-zero 33-bit PCR) rebase to `t = 0 + delay`.
        let (origin_secs, rebase_origin_from_first_packet) = if is_co_clocked {
            (single_file_origin(&ictx), false)
        } else {
            let audio_start = audio_stream.start_time();
            if audio_start != ffi::AV_NOPTS_VALUE {
                let secs = audio_start as f64 * f64::from(input_time_base);
                if secs.is_finite() {
                    (secs, false)
                } else {
                    (0.0, true)
                }
            } else {
                (0.0, true)
            }
        };
        let shift_secs = -origin_secs;
        let audio_start_secs = (window.start() - delay_secs).max(0.0);
        let seek_target = if decode_preroll {
            (audio_start_secs - DECODE_PREROLL_SECS).max(0.0)
        } else {
            audio_start_secs
        };

        seek_chapter_to_window_start(&mut ictx, source_path, seek_target, 0.0, shift_secs);

        log::info!(
            "Audio passthrough from {} (stream {}, codec: {:?})",
            redact_audio_source(source_path),
            input_stream_index,
            initial_params.id(),
        );

        Ok(Some(Self {
            ictx: Some(ictx),
            interrupted: interruptible.then(|| interrupted.cloned()).flatten(),
            initial_params,
            input_stream_index,
            input_time_base,
            output_time_base: input_time_base,
            window,
            delay_secs,
            allow_equal_dts,
            decode_preroll,
            rebase_origin_from_first_packet,
            exhausted: false,
            remaining_segments: VecDeque::new(),
            shift_secs,
            chapter_start_secs: 0.0,
            next_start_secs: 0.0,
            prev_chapter_has_audio: false,
            next_chapter_has_audio: false,
            chained: false,
            chapter_seq: 0,
            last_emitted_dts: None,
            last_raw_out_dts: None,
            last_packet_sub_tick: false,
            boundary_min_dts: None,
            within_chapter_last_dts: None,
            within_chapter_last_source_dts: None,
            pending: None,
        }))
    }

    /// Lazy single-open path for chained non-regular inputs (FIFOs, pipes, URLs): opens
    /// each chapter at most once in sequence so one-shot writers never block on reopen.
    fn open_chained_streaming(
        sources: &[PathBuf],
        window: crate::ProcessingWindow,
        delay_secs: f64,
        allow_equal_dts: bool,
        decode_preroll: bool,
        interrupted: Option<&Arc<AtomicBool>>,
    ) -> Result<Option<Self>, EncodeError> {
        let mut remaining: VecDeque<PathBuf> = sources.iter().cloned().collect();
        let mut next_start_secs = 0.0_f64;
        let mut prev_chapter_has_audio = false;
        let start_time_secs = window.start() - delay_secs;
        let end_time_secs = window.end().map(|end| end - delay_secs);

        let (source_path, mut ictx, shift_secs, chapter_start_secs, idx, tb, initial_params) = loop {
            if end_time_secs.is_some_and(|end| next_start_secs + BOUNDARY_EPS_SECS >= end) {
                return Ok(None);
            }
            let Some(path) = remaining.pop_front() else {
                return Ok(None);
            };
            let mut ictx = open_input_interruptible(&path, interrupted)?;
            let timing = chapter_timing(&mut ictx, is_local_regular_file(&path))?;
            let chapter_start_secs = next_start_secs;
            let shift_secs = chapter_start_secs - timing.origin_secs;
            next_start_secs += timing.duration_secs;

            let audio_info = ictx.streams().best(ffmpeg::media::Type::Audio).map(|s| {
                let tb = s.time_base();
                // Deep-copy parameters so dropping `ictx` closes the stream cleanly.
                (s.index(), tb, s.parameters().clone())
            });
            let has_audio = audio_info.is_some();
            if next_start_secs <= start_time_secs + BOUNDARY_EPS_SECS {
                drain_non_seekable(&mut ictx, interrupted);
                prev_chapter_has_audio = has_audio;
                continue;
            }
            if let Some((idx, tb, params)) = audio_info {
                if !is_valid_time_base(tb) {
                    return Err(EncodeError::InvalidConfig(format!(
                        "chained audio chapter '{}' has invalid audio time base",
                        redact_audio_source(&path)
                    )));
                }
                if timing.seeked {
                    ictx = open_input_interruptible(&path, interrupted)?;
                }
                break (path, ictx, shift_secs, chapter_start_secs, idx, tb, params);
            }
            drain_non_seekable(&mut ictx, interrupted);
            prev_chapter_has_audio = false;
        };

        let seek_target = if decode_preroll {
            (start_time_secs - DECODE_PREROLL_SECS).max(chapter_start_secs)
        } else {
            start_time_secs
        };
        seek_chapter_to_window_start(
            &mut ictx,
            &source_path,
            seek_target,
            chapter_start_secs,
            shift_secs,
        );

        log::info!(
            "Audio passthrough from {} (stream {}, codec: {:?})",
            redact_audio_source(&source_path),
            idx,
            initial_params.id(),
        );

        Ok(Some(Self {
            ictx: Some(ictx),
            interrupted: interrupted.cloned(),
            initial_params,
            input_stream_index: idx,
            input_time_base: tb,
            output_time_base: tb,
            window,
            delay_secs,
            allow_equal_dts,
            decode_preroll,
            rebase_origin_from_first_packet: false,
            exhausted: false,
            remaining_segments: remaining.into_iter().map(RemainingSegment::Lazy).collect(),
            shift_secs,
            chapter_start_secs,
            next_start_secs,
            prev_chapter_has_audio,
            next_chapter_has_audio: false,
            chained: true,
            chapter_seq: 0,
            last_emitted_dts: None,
            last_raw_out_dts: None,
            last_packet_sub_tick: false,
            boundary_min_dts: None,
            within_chapter_last_dts: None,
            within_chapter_last_source_dts: None,
            pending: None,
        }))
    }

    fn open_chained_seekable(
        sources: &[PathBuf],
        window: crate::ProcessingWindow,
        delay_secs: f64,
        allow_equal_dts: bool,
        decode_preroll: bool,
        interrupted: Option<&Arc<AtomicBool>>,
    ) -> Result<Option<Self>, EncodeError> {
        struct ScannedChapter {
            path: PathBuf,
            chapter_start_secs: f64,
            next_start_secs: f64,
            shift_secs: f64,
            has_audio: bool,
            audio_params: Option<codec::Parameters>,
            audio_stream_index: Option<usize>,
            audio_time_base: Option<Rational>,
            ictx: Option<InterruptibleInput>,
            seeked: bool,
        }

        let start_time_secs = window.start() - delay_secs;
        let end_time_secs = window.end().map(|end| end - delay_secs);
        let mut scanned = Vec::with_capacity(sources.len());
        let mut next_start_secs = 0.0_f64;

        for path in sources {
            if end_time_secs.is_some_and(|end| next_start_secs - BOUNDARY_AUDIO_MARGIN_SECS >= end)
            {
                break;
            }
            let mut ictx = open_input_interruptible(path, interrupted)?;
            let timing = chapter_timing(&mut ictx, true)?;
            let chapter_start_secs = next_start_secs;
            let shift_secs = chapter_start_secs - timing.origin_secs;
            next_start_secs += timing.duration_secs;

            let audio_info = ictx.streams().best(ffmpeg::media::Type::Audio).map(|s| {
                let tb = s.time_base();
                // Deep-copy parameters via `.clone()` so dropping `ictx` releases the file
                // descriptor immediately (raw `Stream::parameters()` retains the input context).
                (s.index(), tb, s.parameters().clone())
            });
            let (has_audio, audio_stream_index, audio_time_base, audio_params) = match audio_info {
                Some((idx, tb, params)) => {
                    if !is_valid_time_base(tb) {
                        return Err(EncodeError::InvalidConfig(format!(
                            "chained audio chapter '{}' has invalid audio time base",
                            redact_audio_source(path)
                        )));
                    }
                    (true, Some(idx), Some(tb), Some(params))
                }
                None => (false, None, None, None),
            };

            let keep_ictx = has_audio
                && !timing.seeked
                && next_start_secs + BOUNDARY_AUDIO_MARGIN_SECS > start_time_secs
                && scanned.iter().all(|c: &ScannedChapter| c.ictx.is_none());
            scanned.push(ScannedChapter {
                path: path.clone(),
                chapter_start_secs,
                next_start_secs,
                shift_secs,
                has_audio,
                audio_params,
                audio_stream_index,
                audio_time_base,
                ictx: keep_ictx.then_some(ictx),
                seeked: timing.seeked,
            });
        }

        let total = scanned.len();
        let has_audio_flags: Vec<bool> = scanned.iter().map(|c| c.has_audio).collect();

        let is_nominal = |ch: &ScannedChapter| {
            ch.has_audio
                && ch.next_start_secs > start_time_secs + BOUNDARY_EPS_SECS
                && end_time_secs.is_none_or(|end| ch.chapter_start_secs + BOUNDARY_EPS_SECS < end)
        };
        let Some(canonical_params) = scanned
            .iter()
            .find(|ch| is_nominal(ch))
            .and_then(|ch| ch.audio_params.as_ref())
            .cloned()
        else {
            return Ok(None);
        };

        let mut first_active: Option<(
            PlannedChapter,
            InterruptibleInput,
            usize,
            Rational,
            codec::Parameters,
        )> = None;
        let mut remaining_segments = VecDeque::new();

        for (i, mut ch) in scanned.into_iter().enumerate() {
            if !ch.has_audio {
                continue;
            }
            let prev_chapter_has_audio = i > 0 && has_audio_flags[i - 1];
            let next_chapter_has_audio = i + 1 < total && has_audio_flags[i + 1];
            let nominal_intersects = is_nominal(&ch);
            let reach_start = if prev_chapter_has_audio {
                (ch.chapter_start_secs - BOUNDARY_AUDIO_MARGIN_SECS).max(0.0)
            } else {
                ch.chapter_start_secs
            };
            let reach_end = if next_chapter_has_audio {
                ch.next_start_secs + BOUNDARY_AUDIO_MARGIN_SECS
            } else {
                ch.next_start_secs
            };
            if reach_end <= start_time_secs {
                continue;
            }
            if end_time_secs.is_some_and(|end| reach_start >= end) {
                continue;
            }

            let params = ch.audio_params.take().expect("audible chapter has params");
            if nominal_intersects {
                check_audio_params_compatible(&canonical_params, &params, &ch.path)?;
            } else if check_audio_params_compatible(&canonical_params, &params, &ch.path).is_err() {
                // Margin-only neighbors with incompatible parameters cannot contribute boundary
                // lead/overrun into the requested window; skip without failing the window.
                continue;
            }

            let planned = PlannedChapter {
                path: ch.path,
                chapter_start_secs: ch.chapter_start_secs,
                next_start_secs: ch.next_start_secs,
                shift_secs: ch.shift_secs,
                prev_chapter_has_audio,
                next_chapter_has_audio,
            };

            match &first_active {
                None => {
                    // Reopen cleanly if `chapter_timing` seeked the demuxer or if this wasn't
                    // the cached demuxer, guaranteeing playback starts at packet 0.
                    let ictx = match ch.ictx.take() {
                        Some(ctx) if !ch.seeked => ctx,
                        _ => open_input_interruptible(&planned.path, interrupted)?,
                    };
                    let idx = ch.audio_stream_index.expect("audible chapter stream index");
                    let tb = ch.audio_time_base.expect("audible chapter time base");
                    first_active = Some((planned, ictx, idx, tb, params));
                }
                Some(_) => {
                    remaining_segments.push_back(RemainingSegment::Planned(planned));
                }
            }
        }

        let Some((first, mut ictx, input_stream_index, input_time_base, initial_params)) =
            first_active
        else {
            return Ok(None);
        };

        let seek_target = if decode_preroll {
            (start_time_secs - DECODE_PREROLL_SECS).max(first.chapter_start_secs)
        } else {
            start_time_secs
        };
        seek_chapter_to_window_start(
            &mut ictx,
            &first.path,
            seek_target,
            first.chapter_start_secs,
            first.shift_secs,
        );

        log::info!(
            "Audio passthrough from {} (stream {}, codec: {:?})",
            redact_audio_source(&first.path),
            input_stream_index,
            initial_params.id(),
        );

        Ok(Some(Self {
            ictx: Some(ictx),
            interrupted: None,
            initial_params,
            input_stream_index,
            input_time_base,
            output_time_base: input_time_base,
            window,
            delay_secs,
            allow_equal_dts,
            decode_preroll,
            rebase_origin_from_first_packet: false,
            exhausted: false,
            remaining_segments,
            shift_secs: first.shift_secs,
            chapter_start_secs: first.chapter_start_secs,
            next_start_secs: first.next_start_secs,
            prev_chapter_has_audio: first.prev_chapter_has_audio,
            next_chapter_has_audio: first.next_chapter_has_audio,
            chained: true,
            chapter_seq: 0,
            last_emitted_dts: None,
            last_raw_out_dts: None,
            last_packet_sub_tick: false,
            boundary_min_dts: None,
            within_chapter_last_dts: None,
            within_chapter_last_source_dts: None,
            pending: None,
        }))
    }

    fn packet_duration_secs(&self, packet: &ffmpeg::Packet) -> Option<f64> {
        if packet.duration() > 0 {
            let dur = packet.duration() as f64 * f64::from(self.output_time_base);
            return (dur.is_finite() && dur > 0.0).then_some(dur);
        }
        // Coarse containers (e.g. Matroska PCM) often leave `packet.duration == 0`;
        // query codec framing directly from the stream parameters and packet size.
        // SAFETY: `self.initial_params` owns a live `AVCodecParameters`.
        let dur = unsafe {
            let raw = self.initial_params.as_ptr();
            let sr = (*raw).sample_rate;
            if sr <= 0 {
                return None;
            }
            let samples = ffi::av_get_audio_frame_duration2(raw.cast_mut(), packet.size() as i32);
            (samples > 0).then(|| samples as f64 / f64::from(sr))
        };
        dur.filter(|d| d.is_finite() && *d > 0.0)
    }

    fn compute_boundary_min_dts(
        &self,
        new_chapter_start_secs: f64,
    ) -> Result<Option<i64>, EncodeError> {
        let Some(last_emitted) = self.last_emitted_dts else {
            return Ok(None);
        };
        if !self.last_packet_sub_tick {
            return Ok(Some(last_emitted));
        }
        let last_raw = self.last_raw_out_dts.unwrap_or(last_emitted);
        let start_pts = seconds_to_pts_signed(self.window.start(), self.output_time_base)?;
        let delay_pts = seconds_to_pts_signed(self.delay_secs, self.output_time_base)?;
        let boundary_pts = seconds_to_pts_signed(new_chapter_start_secs, self.output_time_base)?
            .saturating_sub(start_pts)
            .saturating_add(delay_pts);
        let half_prev_tb = seconds_to_pts_signed(
            0.5 * f64::from(self.input_time_base) + BOUNDARY_EPS_SECS,
            self.output_time_base,
        )?;
        // Coarse input timestamps (e.g. MKV 1/1000) round sub-tick packets near the end of the
        // previous chapter up by up to half an input tick, colliding on the boundary tick with
        // the next chapter's opening packets. Keep packets at or after the boundary tick (or
        // un-nudged overrun tick) and let monotonic nudging maintain strict DTS order.
        let floor =
            if last_raw > boundary_pts && last_raw <= boundary_pts.saturating_add(half_prev_tb) {
                boundary_pts
            } else {
                last_raw
            };
        Ok(Some(floor.saturating_sub(1)))
    }

    fn advance_segment(&mut self) -> Result<bool, EncodeError> {
        // Drain and drop the previous input before opening the next one so sequential
        // FIFO/pipe producers finish closing the first FIFO before waiting on the next open.
        if let Some(mut prev) = self.ictx.take() {
            drain_non_seekable(&mut prev, self.interrupted.as_ref());
        }
        if self.is_interrupted() {
            return Err(EncodeError::Cancelled);
        }
        let mut prev_had_audio = true;
        loop {
            let Some(next) = self.remaining_segments.pop_front() else {
                return Ok(false);
            };
            match next {
                RemainingSegment::Planned(planned) => {
                    let mut ictx =
                        open_input_interruptible(&planned.path, self.interrupted.as_ref())?;
                    let Some(stream) = ictx.streams().best(ffmpeg::media::Type::Audio) else {
                        return Err(EncodeError::InvalidConfig(format!(
                            "chained audio chapter '{}' lost its audio stream",
                            redact_audio_source(&planned.path)
                        )));
                    };
                    let tb = stream.time_base();
                    if !is_valid_time_base(tb) {
                        return Err(EncodeError::InvalidConfig(format!(
                            "chained audio chapter '{}' has invalid audio time base",
                            redact_audio_source(&planned.path)
                        )));
                    }
                    check_audio_params_compatible(
                        &self.initial_params,
                        &stream.parameters(),
                        &planned.path,
                    )?;
                    let stream_index = stream.index();
                    seek_chapter_to_window_start(
                        &mut ictx,
                        &planned.path,
                        self.window.start() - self.delay_secs,
                        planned.chapter_start_secs,
                        planned.shift_secs,
                    );
                    self.boundary_min_dts =
                        self.compute_boundary_min_dts(planned.chapter_start_secs)?;
                    self.chapter_start_secs = planned.chapter_start_secs;
                    self.next_start_secs = planned.next_start_secs;
                    self.shift_secs = planned.shift_secs;
                    self.prev_chapter_has_audio = planned.prev_chapter_has_audio;
                    self.next_chapter_has_audio = planned.next_chapter_has_audio;
                    self.input_stream_index = stream_index;
                    self.input_time_base = tb;
                    self.ictx = Some(ictx);
                    self.within_chapter_last_dts = None;
                    self.within_chapter_last_source_dts = None;
                    self.chapter_seq = self.chapter_seq.wrapping_add(1);
                    return Ok(true);
                }
                RemainingSegment::Lazy(path) => {
                    if self.window.end().is_some_and(|end| {
                        self.next_start_secs + BOUNDARY_EPS_SECS >= end - self.delay_secs
                    }) {
                        return Ok(false);
                    }
                    let mut ictx = open_input_interruptible(&path, self.interrupted.as_ref())?;
                    let timing = chapter_timing(&mut ictx, is_local_regular_file(&path))?;
                    let chapter_start_secs = self.next_start_secs;
                    let shift_secs = chapter_start_secs - timing.origin_secs;
                    self.next_start_secs += timing.duration_secs;
                    let Some(stream) = ictx.streams().best(ffmpeg::media::Type::Audio) else {
                        log::warn!(
                            "Chained audio: {} has no audio stream, skipping",
                            redact_audio_source(&path)
                        );
                        drain_non_seekable(&mut ictx, self.interrupted.as_ref());
                        prev_had_audio = false;
                        continue;
                    };
                    let tb = stream.time_base();
                    if !is_valid_time_base(tb) {
                        return Err(EncodeError::InvalidConfig(format!(
                            "chained audio chapter '{}' has invalid audio time base",
                            redact_audio_source(&path)
                        )));
                    }
                    check_audio_params_compatible(
                        &self.initial_params,
                        &stream.parameters(),
                        &path,
                    )?;
                    let stream_index = stream.index();
                    if timing.seeked {
                        ictx = open_input_interruptible(&path, self.interrupted.as_ref())?;
                    }
                    seek_chapter_to_window_start(
                        &mut ictx,
                        &path,
                        self.window.start() - self.delay_secs,
                        chapter_start_secs,
                        shift_secs,
                    );
                    self.boundary_min_dts = self.compute_boundary_min_dts(chapter_start_secs)?;
                    self.chapter_start_secs = chapter_start_secs;
                    self.shift_secs = shift_secs;
                    self.prev_chapter_has_audio = prev_had_audio;
                    self.next_chapter_has_audio = false;
                    self.input_stream_index = stream_index;
                    self.input_time_base = tb;
                    self.ictx = Some(ictx);
                    self.within_chapter_last_dts = None;
                    self.within_chapter_last_source_dts = None;
                    self.chapter_seq = self.chapter_seq.wrapping_add(1);
                    return Ok(true);
                }
            }
        }
    }

    pub(super) fn next_until(
        &mut self,
        max_pts: i64,
    ) -> Result<Option<ffmpeg::Packet>, EncodeError> {
        if self.exhausted {
            return Ok(None);
        }
        if self.is_interrupted() {
            return Err(EncodeError::Cancelled);
        }
        let start_pts = seconds_to_pts_signed(self.window.start(), self.output_time_base)?;
        let delay_pts = seconds_to_pts_signed(self.delay_secs, self.output_time_base)?;
        let priming_allowance = if self.decode_preroll {
            DECODE_PREROLL_SECS
        } else {
            MAX_INITIAL_PRIMING_SECS
        };
        let min_priming_pts = seconds_to_pts_signed(-priming_allowance, self.output_time_base)?;
        let window_end_pts = match self.window.end() {
            Some(end) => {
                let end_pts = seconds_to_pts_signed(end, self.output_time_base)?;
                Some(end_pts.checked_sub(start_pts).ok_or_else(|| {
                    EncodeError::InvalidConfig("audio window endpoint overflow".into())
                })?)
            }
            None => None,
        };

        loop {
            if self.is_interrupted() {
                return Err(EncodeError::Cancelled);
            }
            let pending = if let Some(pending) = self.pending.take() {
                pending
            } else {
                let Some(ictx) = self.ictx.as_mut() else {
                    self.exhausted = true;
                    return Ok(None);
                };
                let seekable = is_input_seekable(ictx);
                let mut packet = ffmpeg::Packet::empty();
                match packet.read(ictx) {
                    Ok(()) => {
                        if packet.stream() != self.input_stream_index {
                            continue;
                        }
                        let is_discard = packet_is_discard(&packet);
                        let raw_in_pts = packet.pts();
                        let raw_in_dts = packet.dts();
                        let (Some(in_pts), Some(in_dts)) =
                            (raw_in_pts.or(raw_in_dts), raw_in_dts.or(raw_in_pts))
                        else {
                            continue;
                        };
                        let source_dts = in_dts.min(in_pts);
                        if self.rebase_origin_from_first_packet {
                            let first_secs = in_pts as f64 * f64::from(self.input_time_base);
                            if first_secs.is_finite() {
                                self.shift_secs = -first_secs;
                            }
                            self.rebase_origin_from_first_packet = false;
                        }

                        packet.rescale_ts(self.input_time_base, self.output_time_base);
                        let raw_pts = packet.pts();
                        let raw_dts = packet.dts();
                        let (Some(pts), Some(dts)) = (raw_pts.or(raw_dts), raw_dts.or(raw_pts))
                        else {
                            continue;
                        };
                        // Audio packets carry no B-frame reordering; clamp malformed dts > pts.
                        let dts = dts.min(pts);

                        let shift = seconds_to_pts_signed(self.shift_secs, self.output_time_base)?;
                        let delta = shift
                            .checked_sub(start_pts)
                            .and_then(|d| d.checked_add(delay_pts))
                            .ok_or_else(|| {
                                EncodeError::InvalidConfig("audio timestamp shift overflow".into())
                            })?;
                        let mut out_pts = pts.checked_add(delta).ok_or_else(|| {
                            EncodeError::InvalidConfig("audio packet PTS overflow".into())
                        })?;
                        let mut out_dts = dts.checked_add(delta).ok_or_else(|| {
                            EncodeError::InvalidConfig("audio packet DTS overflow".into())
                        })?;
                        let raw_out_pts = out_pts;
                        let raw_out_dts = out_dts;
                        let pkt_dur = packet.duration();
                        let is_sub_tick = self
                            .packet_duration_secs(&packet)
                            .is_some_and(|d| d < f64::from(self.input_time_base));

                        // Allow a single codec MDCT priming frame immediately straddling `t = 0`
                        // (even when marked `AV_PKT_FLAG_DISCARD` with `skip_samples`) so initial
                        // AAC/Opus samples decode cleanly, while dropping edit-list preroll and
                        // unbounded negative audio preceding video start. In transcode mode, also
                        // allow origin priming under positive manual delay (and at post-silence
                        // chapter starts) so MDCT state warms up before sample 0.
                        let at_origin_start = self.chapter_start_secs == 0.0
                            && self.last_emitted_dts.is_none()
                            && ((start_pts == 0 && self.delay_secs == 0.0)
                                || (self.decode_preroll && self.delay_secs >= self.window.start()));
                        let at_post_gap_chapter_start = self.decode_preroll
                            && self.chained
                            && !self.prev_chapter_has_audio
                            && self.within_chapter_last_dts.is_none();
                        let priming_ref_pts = if at_post_gap_chapter_start {
                            let ch_start = seconds_to_pts_signed(
                                self.chapter_start_secs,
                                self.output_time_base,
                            )?;
                            out_pts
                                .saturating_sub(ch_start)
                                .saturating_add(start_pts)
                                .saturating_sub(delay_pts)
                        } else {
                            out_pts.saturating_add(start_pts).saturating_sub(delay_pts)
                        };
                        let valid_initial_priming = (at_origin_start || at_post_gap_chapter_start)
                            && is_initial_priming(priming_ref_pts, pkt_dur, min_priming_pts);

                        if is_discard && !valid_initial_priming {
                            continue;
                        }

                        if start_pts > 0 || self.chapter_start_secs > 0.0 || self.delay_secs != 0.0
                        {
                            let lower_secs = if self.prev_chapter_has_audio {
                                (self.chapter_start_secs - BOUNDARY_AUDIO_MARGIN_SECS).max(0.0)
                            } else {
                                self.chapter_start_secs
                            };
                            let lower_floor = if self.decode_preroll {
                                seconds_to_pts_signed(-DECODE_PREROLL_SECS, self.output_time_base)?
                            } else {
                                0
                            };
                            let lower = seconds_to_pts_signed(lower_secs, self.output_time_base)?
                                .saturating_sub(start_pts)
                                .saturating_add(delay_pts)
                                .max(lower_floor);
                            if out_dts < lower && !valid_initial_priming {
                                continue;
                            }
                        } else if out_dts < 0 && !valid_initial_priming {
                            continue;
                        }

                        if self.chained {
                            let upper_secs = if self.next_chapter_has_audio {
                                self.next_start_secs + BOUNDARY_AUDIO_MARGIN_SECS
                            } else if is_sub_tick {
                                // Coarse container timestamps (e.g. MKV 1/1000) round sub-tick
                                // packets near the end of a chapter up by up to half a tick onto
                                // or slightly past `next_start_secs`.
                                self.next_start_secs
                                    + 0.5 * f64::from(self.input_time_base)
                                    + BOUNDARY_EPS_SECS
                            } else {
                                self.next_start_secs
                            };
                            let upper = seconds_to_pts_signed(upper_secs, self.output_time_base)?
                                .saturating_sub(start_pts)
                                .saturating_add(delay_pts);
                            if out_pts >= upper {
                                // On non-seekable streams (FIFOs/pipes), drain to EOF before
                                // closing and opening the next segment so sequential producers
                                // do not block on unread trailing bytes.
                                if !seekable {
                                    continue;
                                }
                                if !self.advance_segment()? {
                                    self.exhausted = true;
                                    return Ok(None);
                                }
                                continue;
                            }
                        }

                        // Strictly trim cross-chapter overlaps (`out_dts <= boundary_min_dts`).
                        // Within a chapter, drop only genuinely backwards source packets; when
                        // coarse input timestamps (e.g. MKV 1/1000 -> MP4/MOV) repeat the same
                        // source DTS across multiple sub-ms packets (including across a chapter
                        // boundary), advance monotonically by +1 tick on strict-DTS muxers
                        // without dropping subsequent packets.
                        if self.boundary_min_dts.is_some_and(|min| out_dts <= min) {
                            continue;
                        }
                        if self
                            .within_chapter_last_source_dts
                            .is_some_and(|prev_src| source_dts < prev_src)
                        {
                            continue;
                        }
                        if let Some(prev) = self.within_chapter_last_dts.or(self.last_emitted_dts)
                            && (out_dts < prev || (out_dts == prev && !self.allow_equal_dts))
                        {
                            out_dts = if self.allow_equal_dts {
                                prev
                            } else {
                                prev.checked_add(1).ok_or_else(|| {
                                    EncodeError::InvalidConfig("audio packet DTS overflow".into())
                                })?
                            };
                            out_pts = out_pts.max(out_dts);
                        }

                        packet.set_pts(Some(out_pts));
                        packet.set_dts(Some(out_dts));
                        PendingPacket {
                            packet,
                            source_dts,
                            raw_out_pts,
                            raw_out_dts,
                            is_sub_tick,
                        }
                    }
                    Err(ffmpeg::Error::Eof) => {
                        if self.is_interrupted() {
                            return Err(EncodeError::Cancelled);
                        }
                        if !self.advance_segment()? {
                            self.exhausted = true;
                            return Ok(None);
                        }
                        continue;
                    }
                    Err(error) => {
                        if self.is_interrupted() || matches!(error, ffmpeg::Error::Exit) {
                            return Err(EncodeError::Cancelled);
                        }
                        return Err(error.into());
                    }
                }
            };

            if let Some(end_pts) = window_end_pts
                && pending.raw_out_pts >= end_pts
            {
                self.exhausted = true;
                return Ok(None);
            }
            if pending.raw_out_dts > max_pts {
                self.pending = Some(pending);
                return Ok(None);
            }
            let pkt_dts = pending
                .packet
                .dts()
                .or_else(|| pending.packet.pts())
                .expect("timed packet");
            self.last_emitted_dts = Some(pkt_dts);
            self.last_raw_out_dts = Some(pending.raw_out_dts);
            self.last_packet_sub_tick = pending.is_sub_tick;
            self.within_chapter_last_dts = Some(pkt_dts);
            self.within_chapter_last_source_dts = Some(pending.source_dts);
            return Ok(Some(pending.packet));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_timestamp_rescaling_handles_negative_values_and_rejects_overflow() {
        assert_eq!(
            seconds_to_pts_signed(-10.0, Rational(1, 48_000)).unwrap(),
            -480_000
        );
        assert_eq!(seconds_to_pts_signed(0.5, Rational(1, 1_000)).unwrap(), 500);
        assert!(seconds_to_pts_signed(f64::NAN, Rational(1, 48_000)).is_err());
        assert!(seconds_to_pts_signed(1.0, Rational(0, 1)).is_err());
        // 5e9s at 1/2_000_000_000 overflows `av_rescale_q` to `AV_NOPTS_VALUE` (`i64::MIN`).
        assert!(seconds_to_pts_signed(5e9, Rational(1, 2_000_000_000)).is_err());
    }

    #[test]
    fn redact_audio_source_scrubs_credentials_and_query_strings() {
        for (raw, expected) in [
            (
                "http://user:secret@host.example/path?token=xyz",
                "http://<redacted>@host.example/path?<redacted>",
            ),
            (
                "https://user:secret@host.example/audio.aac?token=xyz&sig=1",
                "https://<redacted>@host.example/audio.aac?<redacted>",
            ),
            (
                "rtsp://admin:pw@10.0.0.5:554/live?token=xyz",
                "rtsp://<redacted>@10.0.0.5:554/live?<redacted>",
            ),
            (
                "rtsps://admin:pw@10.0.0.5:8322/live?token=xyz",
                "rtsps://<redacted>@10.0.0.5:8322/live?<redacted>",
            ),
            (
                "srt://ingest.example:9000?passphrase=topsecret",
                "srt://ingest.example:9000?<redacted>",
            ),
            (
                "rtmp://user:pass@live.example/app/secret_key?k=v",
                "rtmp://<redacted>@live.example/app/<redacted>",
            ),
            ("/tmp/booth.wav", "/tmp/booth.wav"),
            ("pipe:0", "pipe:0"),
        ] {
            let redacted = redact_audio_source(Path::new(raw));
            assert_eq!(redacted, expected, "raw={raw}");
            assert!(!redacted.contains("secret"), "leaked secret: {redacted}");
            assert!(!redacted.contains("token=xyz"), "leaked query: {redacted}");
        }
    }

    #[test]
    fn validate_audio_path_rejects_compound_protocols() {
        for bad in [
            "concat:/tmp/a.wav|/tmp/b.wav",
            "subfile:/tmp/a.wav",
            "subfile,,start,0,,:/tmp/a.wav",
            "crypto:/tmp/a.wav",
            "cache:/tmp/a.wav",
            "data:audio/wav;base64,AA==",
        ] {
            assert!(
                matches!(
                    validate_audio_path(Path::new(bad)),
                    Err(EncodeError::InvalidConfig(_))
                ),
                "expected InvalidConfig for {bad}"
            );
        }
    }

    #[test]
    fn headerless_adts_aac_stream_copy_rejected_for_fmp4_without_partial_output() {
        crate::init();
        let dir = tempfile::tempdir().unwrap();
        let adts_path = dir.path().join("stream.aac");

        // Write a tiny valid raw ADTS AAC file (extradata_size == 0 when demuxed).
        {
            let mut octx = format::output_as(&adts_path, "adts").unwrap();
            let aac = ffmpeg::encoder::find(codec::Id::AAC).expect("AAC encoder");
            let mut enc = codec::context::Context::new_with_codec(aac)
                .encoder()
                .audio()
                .unwrap();
            enc.set_rate(48_000);
            enc.set_format(ffmpeg::format::Sample::F32(
                ffmpeg::format::sample::Type::Planar,
            ));
            enc.set_channel_layout(ffmpeg::ChannelLayout::STEREO);
            enc.set_bit_rate(128_000);
            enc.set_time_base(Rational(1, 48_000));
            let mut enc = enc.open().unwrap();
            {
                let mut st = octx.add_stream(aac).unwrap();
                st.set_parameters(&enc);
                st.set_time_base(Rational(1, 48_000));
            }
            octx.write_header().unwrap();
            let out_tb = octx.stream(0).unwrap().time_base();
            let mut frame = ffmpeg::frame::Audio::new(
                ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Planar),
                1024,
                ffmpeg::ChannelLayout::STEREO,
            );
            frame.set_rate(48_000);
            frame.plane_mut::<f32>(0).fill(0.0);
            frame.plane_mut::<f32>(1).fill(0.0);
            let mut pkt = ffmpeg::Packet::empty();
            for i in 0..4i64 {
                frame.set_pts(Some(i * 1024));
                enc.send_frame(&frame).unwrap();
                while enc.receive_packet(&mut pkt).is_ok() {
                    pkt.set_stream(0);
                    pkt.rescale_ts(Rational(1, 48_000), out_tb);
                    pkt.write_interleaved(&mut octx).unwrap();
                }
            }
            enc.send_eof().unwrap();
            while enc.receive_packet(&mut pkt).is_ok() {
                pkt.set_stream(0);
                pkt.rescale_ts(Rational(1, 48_000), out_tb);
                pkt.write_interleaved(&mut octx).unwrap();
            }
            octx.write_trailer().unwrap();
        }

        // Verify the fixture indeed demuxes as headerless ADTS AAC.
        {
            let ictx = format::input(&adts_path).unwrap();
            let a_stream = ictx.streams().best(ffmpeg::media::Type::Audio).unwrap();
            assert!(is_headerless_aac(&a_stream.parameters()));
        }

        // Stream-copy into fMP4 must fail cleanly with actionable InvalidConfig and no partial file.
        let rejected_out = dir.path().join("rejected.mp4");
        let copy_cfg = EncoderConfig {
            software_only: true,
            preset: Some("ultrafast".into()),
            container: crate::output::Container::Mp4Fragmented,
            audio_source: Some(vec![adts_path.clone()]),
            ..Default::default()
        };
        let err =
            super::super::VideoEncoder::new(&rejected_out, 64, 32, Rational(30, 1), &copy_cfg)
                .err()
                .expect("headerless ADTS AAC stream-copy into fMP4 must be rejected");
        let msg = err.to_string();
        assert!(
            matches!(err, EncodeError::InvalidConfig(_)),
            "expected InvalidConfig, got {err:?}"
        );
        assert!(
            msg.contains("ADTS") && msg.contains("fMP4") && msg.contains("--audio-cleanup"),
            "unexpected error message: {msg}"
        );
        assert!(
            !rejected_out.exists(),
            "rejected fMP4 open must not leave a partial output file behind"
        );

        // With audio cleanup enabled (transcode to AAC-LC with GLOBAL_HEADER), fMP4 succeeds.
        let transcoded_out = dir.path().join("transcoded.mp4");
        let cleanup_cfg = EncoderConfig {
            audio_cleanup: crate::output::AudioCleanupConfig::standard(),
            ..copy_cfg
        };
        let mut enc =
            super::super::VideoEncoder::new(&transcoded_out, 64, 32, Rational(30, 1), &cleanup_cfg)
                .unwrap();
        reco_core::sink::OutputSink::finish(&mut enc).unwrap();
        assert!(std::fs::metadata(&transcoded_out).unwrap().len() > 0);
    }

    #[test]
    fn low_sample_rate_wav_rejected_before_resampling_without_partial_output() {
        crate::init();
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("one_hz.wav");

        // Minimal 1 Hz mono 16-bit PCM WAV header + 64 bytes of sample data.
        let data_len: u32 = 64;
        let riff_size: u32 = 36 + data_len;
        let sample_rate: u32 = 1;
        let channels: u16 = 1;
        let bits_per_sample: u16 = 16;
        let block_align: u16 = channels * (bits_per_sample / 8);
        let byte_rate: u32 = sample_rate * u32::from(block_align);
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&riff_size.to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&block_align.to_le_bytes());
        wav.extend_from_slice(&bits_per_sample.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        wav.resize(44 + data_len as usize, 0u8);
        std::fs::write(&wav_path, &wav).unwrap();

        let out_path = dir.path().join("out.mp4");
        let cfg = EncoderConfig {
            software_only: true,
            preset: Some("ultrafast".into()),
            audio_source: Some(vec![wav_path]),
            audio_cleanup: crate::output::AudioCleanupConfig::standard(),
            ..Default::default()
        };
        let err = super::super::VideoEncoder::new(&out_path, 64, 32, Rational(30, 1), &cfg)
            .err()
            .expect("1 Hz WAV must be rejected before resampling");
        assert!(
            matches!(err, EncodeError::InvalidConfig(_)),
            "expected InvalidConfig, got {err:?}"
        );
        assert!(
            !out_path.exists(),
            "rejected low-sample-rate open must not leave a partial output file"
        );
    }
}
