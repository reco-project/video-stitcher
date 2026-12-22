//! Encoded packet delivery: local file muxing, non-blocking [`PacketTee`], and
//! isolated asynchronous live egress (`#597` boundary).
//!
//! [`VideoEncoder`](crate::ffmpeg::encoder::VideoEncoder) produces encoded packets
//! without owning network transport, FIFO muxers, or broadcast pacing. Each packet
//! flows into one of three destinations:
//!
//! - **Local-only** ([`LocalMuxer`]): synchronous writes to an FFmpeg container.
//! - **Local + live tee** ([`PacketTee`]): synchronous master writes to [`LocalMuxer`]
//!   plus non-blocking cloned-packet fan-out into a bounded, keyframe-recovering
//!   [`LiveEgress`] worker. Remote stalls, overflows, or disconnects never block or
//!   fail the local recording.
//! - **Live-only** ([`LiveEgress`]): direct packet delivery to an isolated live
//!   [`PacketSink`] worker (e.g. RTMP/RTMPS/SRT without a local file).

extern crate ffmpeg_next as ffmpeg;

mod rtmp;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::ffi::CString;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ffmpeg::{Rational, Rescale, codec, format, sys};
use reco_core::sink::PacingTracker;

use crate::ffmpeg::encoder::EncodeError;
use crate::ffmpeg::encoder::container::{ContainerPolicy, OutputColor, apply_video_codec_tag};
use crate::output::{AudioMuteControl, Container};

pub(crate) use rtmp::{LeadingSilence, NetworkSink, SilentAudioFrame, validate_rtmp_tee};

/// True when `params` supports bitstream-exact silent packet substitution (AAC-LC or PCM)
/// for lock-free runtime mute toggling and leading-delay silence synthesis.
pub(crate) fn can_substitute_silence(params: &codec::Parameters) -> bool {
    SilentAudioFrame::for_params(params).is_some()
}

/// Default bounded packet queue capacity for [`LiveEgress`].
pub const DEFAULT_EGRESS_QUEUE_CAPACITY: usize = 60;

/// Default automatic reconnect attempts for transient live egress failures.
pub const DEFAULT_MAX_RECONNECT_ATTEMPTS: u32 = 3;

/// Default delay between reconnect attempts.
pub const DEFAULT_RECONNECT_BACKOFF: Duration = Duration::from_millis(500);

/// Default per-operation network timeout for live egress I/O.
pub const DEFAULT_NETWORK_TIMEOUT: Duration = Duration::from_secs(10);

/// Errors returned by a [`PacketSink`] implementation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EgressError {
    /// Caller cancelled live egress.
    #[error("egress cancelled")]
    Cancelled,
    /// Invalid stream or protocol configuration.
    #[error("invalid egress configuration: {0}")]
    InvalidConfig(String),
    /// Network or muxer transport failure.
    #[error("egress transport failed: {0}")]
    Transport(String),
}

/// Live egress transport state, observable independently of local recording.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamStatus {
    /// Establishing connection to the remote ingest endpoint.
    Connecting,
    /// Connected and publishing packets normally.
    Live,
    /// Connected, but packets were dropped due to backpressure; recovering on the next keyframe.
    Degraded {
        /// Cumulative packets dropped due to bounded queue overflow or reconnect resync.
        dropped_packets: u64,
    },
    /// Transport connection lost; attempting to reconnect before resuming at the next keyframe.
    Reconnecting {
        /// 1-based reconnect attempt number.
        attempt: u32,
        /// Sanitized transport error reason (never contains stream URLs or keys).
        reason: String,
    },
    /// Egress finalized cleanly after draining queued packets.
    Finished,
    /// Egress stopped via caller cancellation.
    Cancelled,
    /// Terminal configuration or transport failure (local recording unaffected when tee'd).
    Failed(String),
}

struct MonitorState {
    status: StreamStatus,
    dropped_packets: u64,
}

/// Read-only live egress handle usable across threads and after encoder drop.
#[derive(Clone)]
pub struct StreamMonitor {
    state: Arc<Mutex<MonitorState>>,
}

impl StreamMonitor {
    fn new(initial: StreamStatus) -> Self {
        Self {
            state: Arc::new(Mutex::new(MonitorState {
                status: initial,
                dropped_packets: 0,
            })),
        }
    }

    pub(crate) fn failed(reason: impl Into<String>) -> Self {
        Self::new(StreamStatus::Failed(reason.into()))
    }

    /// Read the current live egress status.
    pub fn status(&self) -> StreamStatus {
        self.state.lock().unwrap().status.clone()
    }

    /// Cumulative packets dropped due to overflow or reconnect keyframe alignment.
    pub fn dropped_packets(&self) -> u64 {
        self.state.lock().unwrap().dropped_packets
    }

    fn set_status(&self, status: StreamStatus) {
        self.state.lock().unwrap().status = status;
    }

    fn record_drop(&self) -> u64 {
        let mut s = self.state.lock().unwrap();
        s.dropped_packets += 1;
        let dropped = s.dropped_packets;
        if matches!(s.status, StreamStatus::Live | StreamStatus::Degraded { .. }) {
            s.status = StreamStatus::Degraded {
                dropped_packets: dropped,
            };
        }
        dropped
    }

    fn mark_recovered_if_degraded(&self) {
        let mut s = self.state.lock().unwrap();
        if matches!(s.status, StreamStatus::Degraded { .. }) {
            s.status = StreamStatus::Live;
        }
    }
}

impl std::fmt::Debug for StreamMonitor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.status().fmt(f)
    }
}

/// Owned FFmpeg packet safe to transfer across threads.
///
/// Each `OwnedPacket` holds an independent `AVPacket` struct whose underlying
/// `AVBufferRef` uses atomic reference counting inside libavutil.
pub struct OwnedPacket(pub ffmpeg::Packet);

// SAFETY: `ffmpeg::Packet` uniquely owns its `AVPacket` header and shares
// payload buffers solely through FFmpeg's atomic `AVBufferRef`.
unsafe impl Send for OwnedPacket {}

/// Owned FFmpeg codec parameters safe to transfer to a worker thread.
pub(crate) struct OwnedParameters(codec::Parameters);

impl OwnedParameters {
    /// Deep-copy `AVCodecParameters` via `avcodec_parameters_copy` so the returned
    /// handle owns an independent allocation safe to move across threads.
    pub(crate) fn copy_from(params: &codec::Parameters) -> Self {
        Self(params.clone())
    }

    pub(crate) fn as_params(&self) -> &codec::Parameters {
        &self.0
    }
}

// SAFETY: `OwnedParameters` always constructs its `codec::Parameters` via `clone()`
// (`avcodec_parameters_copy`), so it uniquely owns a heap-allocated `AVCodecParameters`
// with no borrowed `AVStream` pointer or thread-local affinity.
unsafe impl Send for OwnedParameters {}

/// Shared absolute finish-drain deadline observed by both the egress queue loop
/// and FFmpeg network `AVIOInterruptCB` callbacks so finalization stays bounded
/// across in-flight writes and trailer flushes.
pub(crate) struct FinishDeadline {
    start: Instant,
    deadline_ms: AtomicU64,
}

impl FinishDeadline {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            start: Instant::now(),
            deadline_ms: AtomicU64::new(u64::MAX),
        })
    }

    pub(crate) fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis().min(u64::MAX as u128) as u64
    }

    pub(crate) fn deadline_ms(&self) -> u64 {
        self.deadline_ms.load(Ordering::Relaxed)
    }

    pub(crate) fn arm(&self, timeout: Duration) {
        let target = self
            .start
            .elapsed()
            .saturating_add(timeout)
            .as_millis()
            .min(u64::MAX as u128) as u64;
        self.deadline_ms.fetch_min(target, Ordering::Relaxed);
    }

    pub(crate) fn is_expired(&self) -> bool {
        self.elapsed_ms() >= self.deadline_ms()
    }
}

/// Pluggable packet consumer executed on an isolated [`LiveEgress`] worker thread.
///
/// Production RTMP/RTMPS/SRT uses FFmpeg FLV/Matroska/ISOBMFF muxing behind this
/// boundary; future native transports (`#597`) and deterministic unit tests
/// implement the same trait.
///
/// Implementations must honor cooperative cancellation and bounded I/O timeouts
/// so [`LiveEgress::finish`] and [`Drop`] complete within [`EgressOptions::network_timeout`].
pub trait PacketSink: Send + 'static {
    /// Open or reopen the remote transport session.
    fn connect(&mut self) -> Result<(), EgressError>;

    /// Write one encoded video packet whose timestamps are in `src_tb`.
    fn write_video(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
        pts_us: i64,
        duration_us: i64,
    ) -> Result<(), EgressError>;

    /// Write one encoded audio packet whose timestamps are in `src_tb`.
    fn write_audio(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
    ) -> Result<(), EgressError>;

    /// Flush buffered transport data without finalizing the stream.
    fn flush(&mut self) -> Result<(), EgressError> {
        Ok(())
    }

    /// Finalize the stream cleanly through `video_end_us` and release transport state.
    fn finish(&mut self, video_end_us: i64) -> Result<(), EgressError>;
}

/// Configuration for [`LiveEgress`] queue sizing, reconnect policy, and cancellation.
#[derive(Debug, Clone)]
pub struct EgressOptions {
    /// Maximum packets buffered before dropping until the next video keyframe.
    pub queue_capacity: usize,
    /// Number of automatic reconnect attempts after a transport failure (`0` = fail fast).
    pub max_reconnect_attempts: u32,
    /// Delay between reconnect attempts.
    pub reconnect_backoff: Duration,
    /// Per-operation network I/O timeout (also bounds `LiveEgress::finish` drain time).
    pub network_timeout: Duration,
    /// Pace video packets to media timestamps while live egress is active.
    ///
    /// Stops pacing immediately if optional live egress terminates so local
    /// recording finishes unrestricted.
    pub pace_media: bool,
    /// Optional caller cancellation flag.
    pub interrupted: Option<Arc<AtomicBool>>,
}

impl Default for EgressOptions {
    fn default() -> Self {
        Self {
            queue_capacity: DEFAULT_EGRESS_QUEUE_CAPACITY,
            max_reconnect_attempts: DEFAULT_MAX_RECONNECT_ATTEMPTS,
            reconnect_backoff: DEFAULT_RECONNECT_BACKOFF,
            network_timeout: DEFAULT_NETWORK_TIMEOUT,
            pace_media: false,
            interrupted: None,
        }
    }
}

/// Synchronous FFmpeg local file muxer with zero network callbacks or FIFO threads.
pub struct LocalMuxer {
    octx: format::context::Output,
    video_index: usize,
    video_time_base: Rational,
    audio_index: Option<usize>,
    audio_time_base: Option<Rational>,
    audio_mute: AudioMuteControl,
    silent_audio: Option<SilentAudioFrame>,
    needs_leading_silence: bool,
    leading_silence: LeadingSilence,
    header_written: bool,
}

// SAFETY: `LocalMuxer` is used from one thread at a time (owned by `VideoEncoder`).
unsafe impl Send for LocalMuxer {}

impl LocalMuxer {
    /// Open a local container file, register video and optional audio streams, and write its header.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        path: &Path,
        container: Container,
        video_params: &codec::Parameters,
        fps: Rational,
        apply_hvc1_tag: bool,
        audio_stream: Option<(&codec::Parameters, Rational)>,
        audio_mute: AudioMuteControl,
        color: OutputColor,
        metadata_comment: Option<&str>,
    ) -> Result<Self, EncodeError> {
        crate::output::validate_local_ffmpeg_destination(path)
            .map_err(EncodeError::InvalidConfig)?;
        validate_metadata_comment(metadata_comment)?;
        let policy = ContainerPolicy::for_container(container);
        let mut octx = format::output_as(path, policy.muxer_name())?;

        let video_index = {
            let mut ost = octx.add_stream(ffmpeg::encoder::find(codec::Id::None))?;
            ost.set_parameters(video_params.clone());
            // SAFETY: newly added stream owns writable parameters until `write_header`.
            unsafe {
                (*ost.parameters().as_mut_ptr()).codec_tag = 0;
            }
            ost.set_rate(fps);
            ost.set_avg_frame_rate(fps);
            ost.index()
        };
        if apply_hvc1_tag {
            apply_video_codec_tag(&mut octx, video_index, video_params.id());
        }

        let (audio_index, silent_audio) = if let Some((params, tb)) = audio_stream {
            let mut ost = octx.add_stream(ffmpeg::encoder::find(codec::Id::None))?;
            ost.set_parameters(params.clone());
            ost.set_time_base(tb);
            // SAFETY: newly added stream owns writable parameters until `write_header`.
            unsafe {
                (*ost.parameters().as_mut_ptr()).codec_tag = 0;
            }
            (Some(ost.index()), SilentAudioFrame::for_params(params))
        } else {
            (None, None)
        };

        if let Some(comment) = metadata_comment
            && container != Container::Flv
        {
            set_container_metadata_tag(&mut octx, "comment", comment)?;
        }

        octx.write_header_with(policy.muxer_options(color))?;
        let video_time_base = octx
            .stream(video_index)
            .expect("video stream we just added")
            .time_base();
        let audio_time_base = audio_index.map(|idx| {
            octx.stream(idx)
                .expect("audio stream we just added")
                .time_base()
        });

        Ok(Self {
            octx,
            video_index,
            video_time_base,
            audio_index,
            audio_time_base,
            audio_mute,
            silent_audio,
            needs_leading_silence: container.is_fragmented() || container == Container::Flv,
            leading_silence: LeadingSilence::new(0),
            header_written: true,
        })
    }

    pub(crate) fn set_leading_silence_limit_us(&mut self, limit_us: i64) {
        if self.needs_leading_silence {
            self.leading_silence = LeadingSilence::new(limit_us);
        }
    }

    pub(crate) fn audio_time_base(&self) -> Option<Rational> {
        self.audio_time_base
    }

    /// Write one video packet rescaled from `src_tb` into the local container.
    pub fn write_video(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
        fallback_duration_us: i64,
    ) -> Result<(), EncodeError> {
        if self.needs_leading_silence
            && self.leading_silence.is_pending()
            && let (Some(audio_index), Some(audio_tb), Some(template)) = (
                self.audio_index,
                self.audio_time_base,
                self.silent_audio.as_ref(),
            )
        {
            let video_dts_us = packet
                .dts()
                .or_else(|| packet.pts())
                .unwrap_or(0)
                .rescale(src_tb, Rational(1, 1_000_000));
            self.leading_silence.emit_up_to_video(
                template,
                audio_index,
                audio_tb,
                video_dts_us,
                |silent| {
                    silent.write_interleaved(&mut self.octx)?;
                    Ok::<_, EncodeError>(())
                },
            )?;
        }
        packet.set_stream(self.video_index);
        packet.rescale_ts(src_tb, self.video_time_base);
        if packet.duration() <= 0 {
            let one_frame =
                fallback_duration_us.rescale(Rational(1, 1_000_000), self.video_time_base);
            packet.set_duration(one_frame.max(1));
        }
        packet.write_interleaved(&mut self.octx)?;
        Ok(())
    }

    /// Write one audio packet rescaled from `src_tb` into the local container.
    pub fn write_audio(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
    ) -> Result<(), EncodeError> {
        let Some(index) = self.audio_index else {
            return Ok(());
        };
        let dst_tb = self.audio_time_base.expect("audio stream has time base");
        let dst_dts = packet
            .dts()
            .or_else(|| packet.pts())
            .unwrap_or(0)
            .rescale(src_tb, dst_tb);
        if let Some(ref template) = self.silent_audio {
            self.leading_silence.emit_before_first_audio(
                template,
                index,
                dst_tb,
                dst_dts,
                self.needs_leading_silence,
                |silent| {
                    silent.write_interleaved(&mut self.octx)?;
                    Ok::<_, EncodeError>(())
                },
            )?;
        }
        if self
            .leading_silence
            .last_dst_dts()
            .is_some_and(|prev| dst_dts <= prev)
        {
            return Ok(());
        }
        if self.audio_mute.is_local_muted() {
            let Some(ref template) = self.silent_audio else {
                // Never inject mismatched codec packets into an already-opened stream.
                return Ok(());
            };
            let mut silent = template.make_packet_like(packet);
            silent.set_stream(index);
            silent.rescale_ts(src_tb, dst_tb);
            silent.write_interleaved(&mut self.octx)?;
            return Ok(());
        }
        packet.set_stream(index);
        packet.rescale_ts(src_tb, dst_tb);
        packet.write_interleaved(&mut self.octx)?;
        Ok(())
    }

    /// Flush buffered muxer packets and AVIO bytes without finalizing the trailer.
    pub fn flush(&mut self) -> Result<(), EncodeError> {
        if !self.header_written {
            return Ok(());
        }
        // SAFETY: unique open output context; null packets request flush, not finalization.
        unsafe {
            let raw = self.octx.as_mut_ptr();
            let res = sys::av_interleaved_write_frame(raw, ptr::null_mut());
            if res < 0 {
                return Err(ffmpeg::Error::from(res).into());
            }
            let res = sys::av_write_frame(raw, ptr::null_mut());
            if res < 0 {
                return Err(ffmpeg::Error::from(res).into());
            }
            if !(*raw).pb.is_null() {
                sys::avio_flush((*raw).pb);
                let io_err = (*(*raw).pb).error;
                if io_err < 0 {
                    return Err(ffmpeg::Error::from(io_err).into());
                }
            }
        }
        Ok(())
    }

    /// Write container trailer once. Subsequent calls are no-ops.
    pub fn finish(&mut self) -> Result<(), EncodeError> {
        if std::mem::take(&mut self.header_written) {
            self.octx.write_trailer()?;
        }
        Ok(())
    }
}

impl Drop for LocalMuxer {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

pub(crate) fn validate_metadata_comment(comment: Option<&str>) -> Result<(), EncodeError> {
    if let Some(comment) = comment
        && CString::new(comment).is_err()
    {
        return Err(EncodeError::InvalidConfig(
            "metadata value contains NUL".into(),
        ));
    }
    Ok(())
}

pub(crate) fn set_container_metadata_tag(
    octx: &mut format::context::Output,
    key: &str,
    value: &str,
) -> Result<(), EncodeError> {
    let key = CString::new(key)
        .map_err(|_| EncodeError::InvalidConfig("metadata key contains NUL".into()))?;
    let value = CString::new(value)
        .map_err(|_| EncodeError::InvalidConfig("metadata value contains NUL".into()))?;
    // SAFETY: `octx` is uniquely borrowed; `av_dict_set` updates metadata in place.
    let status = unsafe {
        sys::av_dict_set(
            &mut (*octx.as_mut_ptr()).metadata,
            key.as_ptr(),
            value.as_ptr(),
            0,
        )
    };
    if status < 0 {
        return Err(ffmpeg::Error::from(status).into());
    }
    Ok(())
}

enum QueuedItem {
    Video {
        packet: OwnedPacket,
        src_tb: Rational,
        is_key: bool,
        pts_us: i64,
        duration_us: i64,
    },
    Audio {
        packet: OwnedPacket,
        src_tb: Rational,
    },
}

struct QueueState {
    items: VecDeque<QueuedItem>,
    capacity: usize,
    awaiting_keyframe: bool,
    flush_requested: bool,
    eof_end_us: Option<i64>,
    finish_deadline: Option<Instant>,
    closed: bool,
}

impl QueueState {
    fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            items: VecDeque::with_capacity(capacity),
            capacity,
            awaiting_keyframe: false,
            flush_requested: false,
            eof_end_us: None,
            finish_deadline: None,
            closed: false,
        }
    }

    /// Discard queued leading non-keyframe packets after a reconnect so the fresh
    /// transport session starts cleanly on a video keyframe.
    fn align_front_to_keyframe(&mut self, monitor: &StreamMonitor) {
        while let Some(front) = self.items.front() {
            if matches!(front, QueuedItem::Video { is_key: true, .. }) {
                // Preserve `self.awaiting_keyframe`: if the producer previously overflowed
                // after the remaining queued packets, keep it gated until a post-gap
                // keyframe arrives rather than appending across the dropped tail.
                return;
            }
            self.items.pop_front();
            monitor.record_drop();
        }
        self.awaiting_keyframe = true;
    }
}

struct SharedQueue {
    state: Mutex<QueueState>,
    cvar: Condvar,
    monitor: StreamMonitor,
    interrupted: Option<Arc<AtomicBool>>,
    stop: Arc<AtomicBool>,
    finish_deadline: Arc<FinishDeadline>,
}

impl SharedQueue {
    fn is_cancelled(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self
                .interrupted
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    fn try_push(&self, item: QueuedItem) -> bool {
        let mut q = self.state.lock().unwrap();
        if q.closed || q.eof_end_us.is_some() {
            return false;
        }
        let is_video_key = matches!(item, QueuedItem::Video { is_key: true, .. });
        if q.awaiting_keyframe {
            if is_video_key && q.items.len() < q.capacity {
                q.awaiting_keyframe = false;
                q.items.push_back(item);
                self.cvar.notify_one();
                return true;
            }
            self.monitor.record_drop();
            return false;
        }
        if q.items.len() >= q.capacity {
            q.awaiting_keyframe = true;
            self.monitor.record_drop();
            return false;
        }
        q.items.push_back(item);
        self.cvar.notify_one();
        true
    }
}

#[derive(Default)]
struct MediaPacer {
    origin: Option<(Instant, i64)>,
}

impl MediaPacer {
    fn pace(
        &mut self,
        pts_us: i64,
        shared: &SharedQueue,
        pacing: Option<&PacingTracker>,
    ) -> Result<(), EncodeError> {
        let (start, first_pts) = *self.origin.get_or_insert((Instant::now(), pts_us));
        let target_us = pts_us.saturating_sub(first_pts).max(0) as u64;
        let target = start + Duration::from_micros(target_us);
        while target > Instant::now() {
            if shared.is_cancelled() {
                return Err(EncodeError::Cancelled);
            }
            if shared.state.lock().unwrap().closed {
                return Ok(());
            }
            let Some(remaining) = target.checked_duration_since(Instant::now()) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            let _guard = pacing.map(PacingTracker::begin_sleep);
            thread::sleep(remaining.min(Duration::from_millis(20)));
        }
        Ok(())
    }
}

/// Isolated asynchronous worker driving any [`PacketSink`] through a bounded,
/// keyframe-recovering packet queue.
pub struct LiveEgress {
    shared: Arc<SharedQueue>,
    worker: Option<JoinHandle<()>>,
    finish_timeout: Duration,
    pace_media: bool,
    pacer: MediaPacer,
    pacing: Option<PacingTracker>,
}

impl LiveEgress {
    /// Spawn a background egress worker that connects asynchronously and drains packets.
    pub fn spawn<S: PacketSink>(sink: S, options: EgressOptions) -> Self {
        Self::spawn_inner(
            sink,
            options,
            false,
            Arc::new(AtomicBool::new(false)),
            FinishDeadline::new(),
        )
    }

    pub(crate) fn spawn_with_control<S: PacketSink>(
        sink: S,
        options: EgressOptions,
        already_connected: bool,
        stop: Arc<AtomicBool>,
        finish_deadline: Arc<FinishDeadline>,
    ) -> Self {
        Self::spawn_inner(sink, options, already_connected, stop, finish_deadline)
    }

    fn spawn_inner<S: PacketSink>(
        mut sink: S,
        options: EgressOptions,
        already_connected: bool,
        stop: Arc<AtomicBool>,
        finish_deadline: Arc<FinishDeadline>,
    ) -> Self {
        let initial = if already_connected {
            StreamStatus::Live
        } else {
            StreamStatus::Connecting
        };
        let shared = Arc::new(SharedQueue {
            state: Mutex::new(QueueState::new(options.queue_capacity)),
            cvar: Condvar::new(),
            monitor: StreamMonitor::new(initial),
            interrupted: options.interrupted.clone(),
            stop,
            finish_deadline,
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("reco-egress".into())
            .spawn(move || {
                struct PanicGuard<'a> {
                    shared: &'a SharedQueue,
                    armed: bool,
                }
                impl Drop for PanicGuard<'_> {
                    fn drop(&mut self) {
                        if self.armed {
                            self.shared
                                .monitor
                                .set_status(StreamStatus::Failed("egress worker panicked".into()));
                            close_queue(self.shared);
                        }
                    }
                }
                let mut guard = PanicGuard {
                    shared: &worker_shared,
                    armed: true,
                };
                run_egress_worker(
                    &mut sink,
                    &worker_shared,
                    already_connected,
                    options.max_reconnect_attempts,
                    options.reconnect_backoff,
                );
                guard.armed = false;
            })
            .expect("spawn reco-egress thread");
        Self {
            shared,
            worker: Some(worker),
            finish_timeout: options.network_timeout,
            pace_media: options.pace_media,
            pacer: MediaPacer::default(),
            pacing: options.pace_media.then(PacingTracker::new),
        }
    }

    /// Observe egress state without locking or blocking packet delivery.
    pub fn monitor(&self) -> StreamMonitor {
        self.shared.monitor.clone()
    }

    /// Shared pacing sleep interval tracker when media-clock pacing is enabled.
    pub(crate) fn pacing_tracker(&self) -> Option<PacingTracker> {
        self.pacing.clone()
    }

    /// Whether the worker has already terminated (failed, cancelled, or finished).
    pub fn is_closed(&self) -> bool {
        self.shared.state.lock().unwrap().closed
    }

    /// Pace media timestamps when `pace_media` is enabled and the worker is still active.
    pub(crate) fn pace_if_active(&mut self, pts_us: i64) -> Result<(), EncodeError> {
        if !self.pace_media || self.is_closed() {
            return Ok(());
        }
        self.pacer.pace(pts_us, &self.shared, self.pacing.as_ref())
    }

    /// Enqueue a video packet without blocking. Drops and awaits the next keyframe on overflow.
    pub fn try_push_video(
        &self,
        packet: OwnedPacket,
        src_tb: Rational,
        is_key: bool,
        pts_us: i64,
        duration_us: i64,
    ) -> bool {
        self.shared.try_push(QueuedItem::Video {
            packet,
            src_tb,
            is_key,
            pts_us,
            duration_us,
        })
    }

    /// Enqueue an audio packet without blocking. Dropped while recovering to a video keyframe.
    pub fn try_push_audio(&self, packet: OwnedPacket, src_tb: Rational) -> bool {
        self.shared.try_push(QueuedItem::Audio { packet, src_tb })
    }

    /// Request a non-blocking flush on the worker thread.
    pub fn request_flush(&self) {
        let mut q = self.shared.state.lock().unwrap();
        if !q.closed {
            q.flush_requested = true;
            self.shared.cvar.notify_one();
        }
    }

    /// Signal EOF, wait for the worker to drain and finalize, and return final status.
    pub fn finish(&mut self, video_end_us: i64) -> StreamStatus {
        self.shared.finish_deadline.arm(self.finish_timeout);
        {
            let mut q = self.shared.state.lock().unwrap();
            if q.eof_end_us.is_none() {
                q.eof_end_us = Some(video_end_us);
                q.finish_deadline = Some(Instant::now() + self.finish_timeout);
            }
            self.shared.cvar.notify_all();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.shared.monitor.status()
    }

    /// Check whether a live-only egress worker has already hit a terminal error or cancellation.
    pub(crate) fn check_live_only_error(&self) -> Result<(), EncodeError> {
        match self.shared.monitor.status() {
            StreamStatus::Cancelled => Err(EncodeError::Cancelled),
            StreamStatus::Failed(reason) => Err(EncodeError::Egress(reason)),
            _ => Ok(()),
        }
    }
}

impl Drop for LiveEgress {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        {
            let mut q = self.shared.state.lock().unwrap();
            q.closed = true;
            q.items.clear();
            self.shared.cvar.notify_all();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn connect_with_retries<S: PacketSink>(
    sink: &mut S,
    shared: &SharedQueue,
    max_reconnect_attempts: u32,
    reconnect_backoff: Duration,
    initial_error: Option<EgressError>,
) -> bool {
    let mut attempt: u32 = 0;
    let mut pending_err = initial_error;

    loop {
        if let Some(err) = pending_err.take() {
            match err {
                EgressError::Cancelled => {
                    shared.monitor.set_status(StreamStatus::Cancelled);
                    return false;
                }
                other => {
                    if shared.is_cancelled() {
                        shared.monitor.set_status(StreamStatus::Cancelled);
                        return false;
                    }
                    let eof = shared.state.lock().unwrap().eof_end_us.is_some();
                    if attempt >= max_reconnect_attempts || eof {
                        shared
                            .monitor
                            .set_status(StreamStatus::Failed(other.to_string()));
                        return false;
                    }
                    attempt += 1;
                    shared.monitor.set_status(StreamStatus::Reconnecting {
                        attempt,
                        reason: other.to_string(),
                    });
                    if !wait_backoff(shared, reconnect_backoff) {
                        if shared.is_cancelled() {
                            shared.monitor.set_status(StreamStatus::Cancelled);
                        } else {
                            shared
                                .monitor
                                .set_status(StreamStatus::Failed(other.to_string()));
                        }
                        return false;
                    }
                }
            }
        }

        if shared.is_cancelled() {
            shared.monitor.set_status(StreamStatus::Cancelled);
            return false;
        }
        match sink.connect() {
            Ok(()) => {
                let dropped = shared.monitor.dropped_packets();
                let awaiting = shared.state.lock().unwrap().awaiting_keyframe;
                if awaiting && dropped > 0 {
                    shared.monitor.set_status(StreamStatus::Degraded {
                        dropped_packets: dropped,
                    });
                } else {
                    shared.monitor.set_status(StreamStatus::Live);
                }
                return true;
            }
            Err(err) => pending_err = Some(err),
        }
    }
}

fn wait_backoff(shared: &SharedQueue, backoff: Duration) -> bool {
    let deadline = Instant::now() + backoff;
    let mut q = shared.state.lock().unwrap();
    loop {
        if shared.is_cancelled() || q.closed || q.eof_end_us.is_some() {
            return false;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return true;
        };
        if remaining.is_zero() {
            return true;
        }
        let step = remaining.min(Duration::from_millis(20));
        let (guard, _) = shared.cvar.wait_timeout(q, step).unwrap();
        q = guard;
    }
}

fn close_queue(shared: &SharedQueue) {
    let mut q = shared.state.lock().unwrap();
    q.closed = true;
    q.items.clear();
    shared.cvar.notify_all();
}

fn run_egress_worker<S: PacketSink>(
    sink: &mut S,
    shared: &SharedQueue,
    already_connected: bool,
    max_reconnect_attempts: u32,
    reconnect_backoff: Duration,
) {
    if !already_connected
        && !connect_with_retries(
            sink,
            shared,
            max_reconnect_attempts,
            reconnect_backoff,
            None,
        )
    {
        close_queue(shared);
        return;
    }

    loop {
        enum Action {
            Packet(QueuedItem),
            Flush,
            Finish(i64),
            DrainTimeout,
            Cancel,
        }

        let action = {
            let mut q = shared.state.lock().unwrap();
            loop {
                if shared.is_cancelled() || q.closed {
                    break Action::Cancel;
                }
                if q.finish_deadline.is_some_and(|d| Instant::now() >= d)
                    || shared.finish_deadline.is_expired()
                {
                    break Action::DrainTimeout;
                }
                if let Some(item) = q.items.pop_front() {
                    break Action::Packet(item);
                }
                if q.flush_requested {
                    q.flush_requested = false;
                    break Action::Flush;
                }
                if let Some(end_us) = q.eof_end_us {
                    break Action::Finish(end_us);
                }
                let (guard, _) = shared
                    .cvar
                    .wait_timeout(q, Duration::from_millis(20))
                    .unwrap();
                q = guard;
            }
        };

        match action {
            Action::Cancel => {
                shared.monitor.set_status(StreamStatus::Cancelled);
                close_queue(shared);
                return;
            }
            Action::DrainTimeout => {
                shared
                    .monitor
                    .set_status(StreamStatus::Failed("egress drain timed out".into()));
                close_queue(shared);
                return;
            }
            Action::Flush => {
                if let Err(err) = sink.flush()
                    && !recover_after_error(
                        sink,
                        shared,
                        max_reconnect_attempts,
                        reconnect_backoff,
                        err,
                    )
                {
                    close_queue(shared);
                    return;
                }
            }
            Action::Finish(end_us) => {
                match sink.finish(end_us) {
                    Ok(()) => shared.monitor.set_status(StreamStatus::Finished),
                    Err(EgressError::Cancelled) => {
                        shared.monitor.set_status(StreamStatus::Cancelled);
                    }
                    Err(err) => shared
                        .monitor
                        .set_status(StreamStatus::Failed(err.to_string())),
                }
                close_queue(shared);
                return;
            }
            Action::Packet(item) => {
                let is_video_key = matches!(item, QueuedItem::Video { is_key: true, .. });
                let result = match item {
                    QueuedItem::Video {
                        mut packet,
                        src_tb,
                        pts_us,
                        duration_us,
                        ..
                    } => sink.write_video(&mut packet.0, src_tb, pts_us, duration_us),
                    QueuedItem::Audio { mut packet, src_tb } => {
                        sink.write_audio(&mut packet.0, src_tb)
                    }
                };
                match result {
                    Ok(()) => {
                        if is_video_key && !shared.state.lock().unwrap().awaiting_keyframe {
                            shared.monitor.mark_recovered_if_degraded();
                        }
                    }
                    Err(err) => {
                        if !recover_after_error(
                            sink,
                            shared,
                            max_reconnect_attempts,
                            reconnect_backoff,
                            err,
                        ) {
                            close_queue(shared);
                            return;
                        }
                    }
                }
            }
        }
    }
}

fn recover_after_error<S: PacketSink>(
    sink: &mut S,
    shared: &SharedQueue,
    max_reconnect_attempts: u32,
    reconnect_backoff: Duration,
    err: EgressError,
) -> bool {
    {
        let mut q = shared.state.lock().unwrap();
        q.align_front_to_keyframe(&shared.monitor);
    }
    connect_with_retries(
        sink,
        shared,
        max_reconnect_attempts,
        reconnect_backoff,
        Some(err),
    )
}

/// Tees encoded packets synchronously to a local master [`LocalMuxer`] and
/// asynchronously (non-blocking) to an isolated [`LiveEgress`] worker.
pub struct PacketTee {
    local: LocalMuxer,
    live: Option<LiveEgress>,
    tee_audio: bool,
    monitor: StreamMonitor,
}

impl PacketTee {
    /// Pair a local master muxer with a live egress worker.
    pub fn new(local: LocalMuxer, live: LiveEgress) -> Self {
        Self::with_audio_tee(local, live, true)
    }

    /// Pair a local master muxer with a live egress worker, optionally skipping
    /// live audio packet queueing (e.g. when live egress synthesizes its own silent track).
    pub(crate) fn with_audio_tee(local: LocalMuxer, live: LiveEgress, tee_audio: bool) -> Self {
        let monitor = live.monitor();
        Self {
            local,
            live: Some(live),
            tee_audio,
            monitor,
        }
    }

    /// Record locally while reporting an immediate live egress configuration failure.
    pub(crate) fn with_failed_egress(local: LocalMuxer, monitor: StreamMonitor) -> Self {
        Self {
            local,
            live: None,
            tee_audio: false,
            monitor,
        }
    }

    /// Observe live egress status independently of local recording.
    pub fn monitor(&self) -> StreamMonitor {
        self.monitor.clone()
    }

    /// Shared pacing sleep interval tracker when live egress pacing is active.
    pub(crate) fn pacing_tracker(&self) -> Option<PacingTracker> {
        self.live.as_ref().and_then(LiveEgress::pacing_tracker)
    }

    /// Write one video packet locally (synchronous) and tee a clone to live egress (non-blocking).
    pub fn write_video(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
        pts_us: i64,
        duration_us: i64,
    ) -> Result<(), EncodeError> {
        if let Some(ref mut live) = self.live {
            // Cancelling optional live egress stops pacing and teeing immediately
            // without aborting or truncating the local master recording.
            if live.pace_if_active(pts_us).is_ok() && !live.is_closed() {
                let is_key = packet.is_key();
                live.try_push_video(
                    OwnedPacket(packet.clone()),
                    src_tb,
                    is_key,
                    pts_us,
                    duration_us,
                );
            }
        }
        self.local.write_video(packet, src_tb, duration_us)
    }

    /// Write one audio packet locally (synchronous) and tee a clone to live egress (non-blocking).
    pub fn write_audio(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
    ) -> Result<(), EncodeError> {
        if self.tee_audio
            && let Some(ref live) = self.live
            && !live.is_closed()
        {
            live.try_push_audio(OwnedPacket(packet.clone()), src_tb);
        }
        self.local.write_audio(packet, src_tb)
    }

    /// Flush local muxer buffers and signal a non-blocking flush to live egress.
    pub fn flush(&mut self) -> Result<(), EncodeError> {
        if let Some(ref live) = self.live {
            live.request_flush();
        }
        self.local.flush()
    }

    /// Finalize local master recording first, then drain live egress (non-fatal).
    pub fn finish(&mut self, video_end_us: i64) -> Result<(), EncodeError> {
        let local_result = self.local.finish();
        if let Some(mut live) = self.live.take() {
            let status = live.finish(video_end_us);
            if let StreamStatus::Failed(reason) = status {
                log::warn!(
                    "Live egress finished with error (local recording unaffected): {reason}"
                );
            }
        }
        local_result
    }
}

/// Destination for encoded packets inside [`crate::ffmpeg::encoder::VideoEncoder`].
pub(crate) enum PacketDestination {
    Local(LocalMuxer),
    Tee(PacketTee),
    LiveOnly(LiveEgress),
}

impl PacketDestination {
    pub(crate) fn monitor(&self) -> Option<StreamMonitor> {
        match self {
            Self::Local(_) => None,
            Self::Tee(tee) => Some(tee.monitor()),
            Self::LiveOnly(live) => Some(live.monitor()),
        }
    }

    pub(crate) fn pacing_tracker(&self) -> Option<PacingTracker> {
        match self {
            Self::Local(_) => None,
            Self::Tee(tee) => tee.pacing_tracker(),
            Self::LiveOnly(live) => live.pacing_tracker(),
        }
    }

    pub(crate) fn write_video(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
        pts_us: i64,
        duration_us: i64,
    ) -> Result<(), EncodeError> {
        match self {
            Self::Local(local) => local.write_video(packet, src_tb, duration_us),
            Self::Tee(tee) => tee.write_video(packet, src_tb, pts_us, duration_us),
            Self::LiveOnly(live) => {
                live.check_live_only_error()?;
                live.pace_if_active(pts_us)?;
                live.check_live_only_error()?;
                let is_key = packet.is_key();
                let owned = std::mem::replace(packet, ffmpeg::Packet::empty());
                live.try_push_video(OwnedPacket(owned), src_tb, is_key, pts_us, duration_us);
                Ok(())
            }
        }
    }

    pub(crate) fn write_audio(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
    ) -> Result<(), EncodeError> {
        match self {
            Self::Local(local) => local.write_audio(packet, src_tb),
            Self::Tee(tee) => tee.write_audio(packet, src_tb),
            Self::LiveOnly(live) => {
                live.check_live_only_error()?;
                let owned = std::mem::replace(packet, ffmpeg::Packet::empty());
                live.try_push_audio(OwnedPacket(owned), src_tb);
                Ok(())
            }
        }
    }

    pub(crate) fn flush(&mut self) -> Result<(), EncodeError> {
        match self {
            Self::Local(local) => local.flush(),
            Self::Tee(tee) => tee.flush(),
            Self::LiveOnly(live) => {
                live.check_live_only_error()?;
                live.request_flush();
                Ok(())
            }
        }
    }

    pub(crate) fn finish(&mut self, video_end_us: i64) -> Result<(), EncodeError> {
        match self {
            Self::Local(local) => local.finish(),
            Self::Tee(tee) => tee.finish(video_end_us),
            Self::LiveOnly(live) => match live.finish(video_end_us) {
                StreamStatus::Finished => Ok(()),
                StreamStatus::Cancelled => Err(EncodeError::Cancelled),
                StreamStatus::Failed(reason) => Err(EncodeError::Egress(reason)),
                _ => Ok(()),
            },
        }
    }
}
