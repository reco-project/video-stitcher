//! Crate-private FFmpeg egress adapter: `LocalMuxer`, `PacketTee`, `FfmpegPacket`,
//! `OwnedPacket`, `MediaPacer`, and `PacketDestination`.

extern crate ffmpeg_next as ffmpeg;

use std::ffi::CString;
use std::path::Path;
use std::ptr;
use std::thread;
use std::time::{Duration, Instant};

use ffmpeg::{Rational, Rescale, codec, format, sys};
use reco_core::sink::PacingTracker;

use super::control::{EgressControl, StreamMonitor, StreamStatus};
use super::engine::{EgressSender, LiveEgress};
use super::queue::{PacketKind, PacketMeta};
use super::rtmp::{LeadingSilence, SilentAudioFrame};
use crate::ffmpeg::encoder::EncodeError;
use crate::ffmpeg::encoder::container::{ContainerPolicy, OutputColor, apply_video_codec_tag};
use crate::output::{AudioMuteControl, Container};

/// True when `params` supports bitstream-exact silent packet substitution (AAC-LC or PCM)
/// for lock-free runtime mute toggling and leading-delay silence synthesis.
pub(crate) fn can_substitute_silence(params: &codec::Parameters) -> bool {
    SilentAudioFrame::for_params(params).is_some()
}

/// Owned FFmpeg packet safe to transfer across threads.
///
/// Each `OwnedPacket` holds an independent `AVPacket` header whose underlying
/// `AVBufferRef` uses atomic reference counting inside libavutil. The inner
/// `ffmpeg::Packet` is kept private so callers can never call `data_mut()` on a
/// shared refcounted packet; only header-only metadata updates and FFmpeg mux writes
/// (which treat shared `AVBufferRef`s as immutable / copy-on-write) are exposed.
pub(crate) struct OwnedPacket(ffmpeg::Packet);

// SAFETY: `OwnedPacket` uniquely owns its `AVPacket` header and shares payload buffers
// solely through FFmpeg's atomic `AVBufferRef`. No method exposes `&mut [u8]` payload
// mutation on a shared buffer.
unsafe impl Send for OwnedPacket {}

impl OwnedPacket {
    /// Take exclusive ownership of an FFmpeg packet so neither this handle nor any
    /// refcounted share created via [`Self::try_share`] can expose mutable payload slices.
    pub(crate) fn new(packet: ffmpeg::Packet) -> Self {
        Self(packet)
    }

    /// Create a zero-copy refcounted share of this owned packet via `av_packet_ref`.
    ///
    /// Both `self` and the returned `OwnedPacket` encapsulate their `ffmpeg::Packet`
    /// without exposing `data_mut()`, keeping shared `AVBufferRef` payloads sound while
    /// giving each handle an independent `AVPacket` header (`pts`/`dts`/`stream_index`).
    pub(crate) fn try_share(&self) -> Result<Self, ffmpeg::Error> {
        use ffmpeg::packet::{Mut as _, Ref as _};
        let mut dst = ffmpeg::Packet::empty();
        let dst_ptr = dst.as_mut_ptr();
        if dst_ptr.is_null() {
            return Err(ffmpeg::Error::from(sys::AVERROR(sys::ENOMEM)));
        }
        // SAFETY: `dst_ptr` is a freshly allocated empty `AVPacket` and `self.0` is live.
        let ret = unsafe { sys::av_packet_ref(dst_ptr, self.0.as_ptr()) };
        if ret < 0 {
            return Err(ffmpeg::Error::from(ret));
        }
        Ok(Self(dst))
    }

    /// Borrow the underlying packet immutably (read-only metadata/payload inspection).
    pub(crate) fn as_packet(&self) -> &ffmpeg::Packet {
        &self.0
    }

    /// Payload size in bytes.
    pub(crate) fn byte_len(&self) -> usize {
        self.0.size()
    }

    /// Update only this packet's independent `AVPacket` header fields (`stream_index`,
    /// `pts`, `dts`, `duration`) for muxing into `dst_tb`, never mutating payload bytes.
    ///
    /// Returns the rescaled `(pts, duration)` in `dst_tb`.
    pub(crate) fn prepare_for_mux(
        &mut self,
        stream_index: usize,
        src_tb: Rational,
        dst_tb: Rational,
        fallback_duration_us: Option<i64>,
    ) -> (i64, i64) {
        self.0.set_stream(stream_index);
        self.0.rescale_ts(src_tb, dst_tb);
        if let Some(fallback_us) = fallback_duration_us
            && self.0.duration() <= 0
        {
            self.0
                .set_duration(fallback_us.rescale(Rational(1, 1_000_000), dst_tb).max(1));
        }
        (self.0.pts().unwrap_or(0), self.0.duration())
    }

    /// Hand this packet's `AVPacket` to FFmpeg's interleaved muxer (`av_interleaved_write_frame`),
    /// which moves/unrefs the `AVBufferRef` without mutating shared payload bytes in place.
    pub(crate) fn write_interleaved(
        &mut self,
        octx: &mut format::context::Output,
    ) -> Result<(), ffmpeg::Error> {
        write_packet_interleaved(&mut self.0, octx)
    }
}

/// Write an exclusively borrowed `ffmpeg::Packet` via `av_interleaved_write_frame` using
/// `as_mut_ptr()` so FFmpeg's header blanking never aliases a Rust shared `&AVPacket` reference.
pub(crate) fn write_packet_interleaved(
    packet: &mut ffmpeg::Packet,
    octx: &mut format::context::Output,
) -> Result<(), ffmpeg::Error> {
    use ffmpeg::packet::Mut as _;
    let pkt_ptr = packet.as_mut_ptr();
    // SAFETY: `packet` and `octx` are uniquely borrowed; `av_interleaved_write_frame`
    // takes/unrefs the packet header and `AVBufferRef` without mutating shared payload bytes.
    unsafe {
        if (*pkt_ptr).size == 0 && (*pkt_ptr).side_data_elems == 0 {
            return Err(ffmpeg::Error::InvalidData);
        }
        match sys::av_interleaved_write_frame(octx.as_mut_ptr(), pkt_ptr) {
            0 => Ok(()),
            e => Err(ffmpeg::Error::from(e)),
        }
    }
}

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

/// FFmpeg encoded packet payload carried through [`LiveEgress`] to FFmpeg-backed sinks.
pub(crate) enum FfmpegPacket {
    /// Encoded video packet with source time base and microsecond timing metadata.
    Video {
        /// Owned video packet.
        packet: OwnedPacket,
        /// Source timestamp time base.
        src_tb: Rational,
        /// Presentation timestamp in microseconds.
        pts_us: i64,
        /// Fallback packet duration in microseconds when packet duration is unset.
        duration_us: i64,
    },
    /// Encoded audio packet with source time base and enqueue-time mute snapshot.
    Audio {
        /// Owned audio packet.
        packet: OwnedPacket,
        /// Source timestamp time base.
        src_tb: Rational,
        /// Whether live audio was already muted when this packet was enqueued.
        muted_at_enqueue: bool,
    },
}

impl FfmpegPacket {
    /// Build a video packet paired with its transport-agnostic [`PacketMeta`].
    pub(crate) fn video(
        packet: OwnedPacket,
        src_tb: Rational,
        is_key: bool,
        pts_us: i64,
        duration_us: i64,
    ) -> (Self, PacketMeta) {
        let meta = PacketMeta::video(is_key, Some(pts_us), packet.byte_len());
        (
            Self::Video {
                packet,
                src_tb,
                pts_us,
                duration_us,
            },
            meta,
        )
    }

    /// Build an audio packet paired with its transport-agnostic [`PacketMeta`].
    pub(crate) fn audio(
        packet: OwnedPacket,
        src_tb: Rational,
        muted_at_enqueue: bool,
    ) -> (Self, PacketMeta) {
        let pts_us = packet
            .as_packet()
            .dts()
            .or_else(|| packet.as_packet().pts())
            .map(|ts| ts.rescale(src_tb, Rational(1, 1_000_000)));
        let meta = PacketMeta::audio(pts_us, packet.byte_len());
        (
            Self::Audio {
                packet,
                src_tb,
                muted_at_enqueue,
            },
            meta,
        )
    }
}

/// Media-clock pacer used exclusively by FFmpeg file-to-live streaming adapters.
///
/// Hardware-clocked live producers never pay producer-side pacing; this pacer lives
/// strictly in the FFmpeg adapter layer (`PacketTee` and `PacketDestination::LiveOnly`).
#[derive(Default)]
pub(crate) struct MediaPacer {
    origin: Option<(Instant, i64)>,
}

impl MediaPacer {
    pub(crate) fn pace(
        &mut self,
        pts_us: i64,
        control: &EgressControl,
        is_closed: impl Fn() -> bool,
        pacing: Option<&PacingTracker>,
    ) -> Result<(), EncodeError> {
        let (start, first_pts) = *self.origin.get_or_insert((Instant::now(), pts_us));
        let target_us = pts_us.saturating_sub(first_pts).max(0) as u64;
        let target = start + Duration::from_micros(target_us);
        while target > Instant::now() {
            if control.is_cancelled() {
                return Err(EncodeError::Cancelled);
            }
            if is_closed() {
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

/// Synchronous FFmpeg local file muxer with zero network callbacks or FIFO threads.
pub(crate) struct LocalMuxer {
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
    pub(crate) fn write_video(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
        fallback_duration_us: i64,
    ) -> Result<(), EncodeError> {
        let owned = OwnedPacket::new(std::mem::replace(packet, ffmpeg::Packet::empty()));
        self.write_video_owned(owned, src_tb, fallback_duration_us)
    }

    /// Write an owned (possibly refcount-shared) video packet without exposing mutable payload slices.
    pub(crate) fn write_video_owned(
        &mut self,
        mut packet: OwnedPacket,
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
                .as_packet()
                .dts()
                .or_else(|| packet.as_packet().pts())
                .unwrap_or(0)
                .rescale(src_tb, Rational(1, 1_000_000));
            self.leading_silence.emit_up_to_video(
                template,
                audio_index,
                audio_tb,
                video_dts_us,
                |mut silent| {
                    write_packet_interleaved(&mut silent, &mut self.octx)?;
                    Ok::<_, EncodeError>(())
                },
            )?;
        }
        let _ = packet.prepare_for_mux(
            self.video_index,
            src_tb,
            self.video_time_base,
            Some(fallback_duration_us),
        );
        packet.write_interleaved(&mut self.octx)?;
        Ok(())
    }

    /// Write one audio packet rescaled from `src_tb` into the local container.
    pub(crate) fn write_audio(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
    ) -> Result<(), EncodeError> {
        let owned = OwnedPacket::new(std::mem::replace(packet, ffmpeg::Packet::empty()));
        self.write_audio_owned(owned, src_tb)
    }

    /// Write an owned (possibly refcount-shared) audio packet without exposing mutable payload slices.
    pub(crate) fn write_audio_owned(
        &mut self,
        mut packet: OwnedPacket,
        src_tb: Rational,
    ) -> Result<(), EncodeError> {
        let Some(index) = self.audio_index else {
            return Ok(());
        };
        let dst_tb = self.audio_time_base.expect("audio stream has time base");
        let dst_dts = packet
            .as_packet()
            .dts()
            .or_else(|| packet.as_packet().pts())
            .unwrap_or(0)
            .rescale(src_tb, dst_tb);
        if let Some(ref template) = self.silent_audio {
            self.leading_silence.emit_before_first_audio(
                template,
                index,
                dst_tb,
                dst_dts,
                self.needs_leading_silence,
                |mut silent| {
                    write_packet_interleaved(&mut silent, &mut self.octx)?;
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
            let mut silent = template.make_packet_like(packet.as_packet());
            silent.set_stream(index);
            silent.rescale_ts(src_tb, dst_tb);
            write_packet_interleaved(&mut silent, &mut self.octx)?;
            return Ok(());
        }
        let _ = packet.prepare_for_mux(index, src_tb, dst_tb, None);
        packet.write_interleaved(&mut self.octx)?;
        Ok(())
    }

    /// Flush buffered muxer packets and AVIO bytes without finalizing the trailer.
    pub(crate) fn flush(&mut self) -> Result<(), EncodeError> {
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
    pub(crate) fn finish(&mut self) -> Result<(), EncodeError> {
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

/// Tees encoded packets synchronously to a local master [`LocalMuxer`] and
/// asynchronously (non-blocking, zero-copy via `av_packet_ref`) to an isolated
/// [`LiveEgress`] worker.
pub(crate) struct PacketTee {
    local: LocalMuxer,
    live: Option<LiveEgress<FfmpegPacket>>,
    sender: Option<EgressSender<FfmpegPacket>>,
    pacer: Option<MediaPacer>,
    pacing: Option<PacingTracker>,
    tee_audio: bool,
    audio_mute: AudioMuteControl,
    monitor: StreamMonitor,
}

impl PacketTee {
    /// Pair a local master muxer with a live egress worker, configuring audio teeing,
    /// producer-side pacing, and enqueue-time live mute snapshotting.
    pub(crate) fn new(
        local: LocalMuxer,
        live: LiveEgress<FfmpegPacket>,
        tee_audio: bool,
        pace_media: bool,
        audio_mute: AudioMuteControl,
    ) -> Self {
        let monitor = live.monitor();
        let sender = live.sender();
        Self {
            local,
            live: Some(live),
            sender: Some(sender),
            pacer: pace_media.then(MediaPacer::default),
            pacing: pace_media.then(PacingTracker::new),
            tee_audio,
            audio_mute,
            monitor,
        }
    }

    /// Record locally while reporting an immediate live egress configuration failure.
    pub(crate) fn with_failed_egress(local: LocalMuxer, monitor: StreamMonitor) -> Self {
        Self {
            local,
            live: None,
            sender: None,
            pacer: None,
            pacing: None,
            tee_audio: false,
            audio_mute: AudioMuteControl::default(),
            monitor,
        }
    }

    /// Observe live egress status independently of local recording.
    pub(crate) fn monitor(&self) -> StreamMonitor {
        self.monitor.clone()
    }

    /// Shared pacing sleep interval tracker when live egress pacing is active.
    pub(crate) fn pacing_tracker(&self) -> Option<PacingTracker> {
        self.pacing.clone()
    }

    /// Write one video packet locally (synchronous) and tee a zero-copy ref to live egress.
    pub(crate) fn write_video(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
        pts_us: i64,
        duration_us: i64,
    ) -> Result<(), EncodeError> {
        let local_pkt = OwnedPacket::new(std::mem::replace(packet, ffmpeg::Packet::empty()));
        if let Some(ref sender) = self.sender
            && !sender.is_closed()
        {
            // Cancelling optional live egress stops pacing and teeing immediately
            // without aborting or truncating the local master recording.
            let should_push = match self.pacer.as_mut() {
                Some(pacer) => pacer
                    .pace(
                        pts_us,
                        &sender.control(),
                        || sender.is_closed(),
                        self.pacing.as_ref(),
                    )
                    .is_ok(),
                None => !sender.control().is_cancelled(),
            };
            if should_push && !sender.is_closed() {
                let is_key = local_pkt.as_packet().is_key();
                match local_pkt.try_share() {
                    Ok(shared) => {
                        let (pkt, meta) =
                            FfmpegPacket::video(shared, src_tb, is_key, pts_us, duration_us);
                        sender.try_push(pkt, meta);
                    }
                    Err(err) => {
                        log::warn!(
                            "Live egress video packet share failed (local unaffected): {err}"
                        );
                        sender.record_producer_drop(PacketKind::Video);
                    }
                }
            }
        }
        self.local.write_video_owned(local_pkt, src_tb, duration_us)
    }

    /// Write one audio packet locally (synchronous) and tee a zero-copy ref to live egress.
    pub(crate) fn write_audio(
        &mut self,
        packet: &mut ffmpeg::Packet,
        src_tb: Rational,
    ) -> Result<(), EncodeError> {
        let local_pkt = OwnedPacket::new(std::mem::replace(packet, ffmpeg::Packet::empty()));
        if self.tee_audio
            && let Some(ref sender) = self.sender
            && !sender.is_closed()
            && !sender.control().is_cancelled()
        {
            let muted_at_enqueue = self.audio_mute.is_live_muted();
            match local_pkt.try_share() {
                Ok(shared) => {
                    let (pkt, meta) = FfmpegPacket::audio(shared, src_tb, muted_at_enqueue);
                    sender.try_push(pkt, meta);
                }
                Err(err) => {
                    log::warn!("Live egress audio packet share failed (local unaffected): {err}");
                    sender.record_producer_drop(PacketKind::Audio);
                }
            }
        }
        self.local.write_audio_owned(local_pkt, src_tb)
    }

    /// Flush local muxer buffers and signal a non-blocking flush to live egress.
    pub(crate) fn flush(&mut self) -> Result<(), EncodeError> {
        if let Some(ref sender) = self.sender {
            sender.request_flush();
        }
        self.local.flush()
    }

    /// Finalize local master recording first, then drain live egress (non-fatal).
    pub(crate) fn finish(&mut self) -> Result<(), EncodeError> {
        let local_result = self.local.finish();
        self.sender = None;
        if let Some(mut live) = self.live.take() {
            let status = live.finish();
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
    LiveOnly {
        live: LiveEgress<FfmpegPacket>,
        sender: EgressSender<FfmpegPacket>,
        pacer: Option<MediaPacer>,
        pacing: Option<PacingTracker>,
        audio_mute: AudioMuteControl,
    },
}

impl PacketDestination {
    pub(crate) fn live_only(
        live: LiveEgress<FfmpegPacket>,
        pace_media: bool,
        audio_mute: AudioMuteControl,
    ) -> Self {
        let sender = live.sender();
        Self::LiveOnly {
            live,
            sender,
            pacer: pace_media.then(MediaPacer::default),
            pacing: pace_media.then(PacingTracker::new),
            audio_mute,
        }
    }

    pub(crate) fn monitor(&self) -> Option<StreamMonitor> {
        match self {
            Self::Local(_) => None,
            Self::Tee(tee) => Some(tee.monitor()),
            Self::LiveOnly { live, .. } => Some(live.monitor()),
        }
    }

    pub(crate) fn pacing_tracker(&self) -> Option<PacingTracker> {
        match self {
            Self::Local(_) => None,
            Self::Tee(tee) => tee.pacing_tracker(),
            Self::LiveOnly { pacing, .. } => pacing.clone(),
        }
    }

    fn check_live_only_error(live: &LiveEgress<FfmpegPacket>) -> Result<(), EncodeError> {
        match live.monitor().status() {
            StreamStatus::Cancelled => Err(EncodeError::Cancelled),
            StreamStatus::Failed(reason) => Err(EncodeError::Egress(reason)),
            _ => Ok(()),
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
            Self::LiveOnly {
                live,
                sender,
                pacer,
                pacing,
                ..
            } => {
                Self::check_live_only_error(live)?;
                if let Some(pacer) = pacer.as_mut()
                    && !sender.is_closed()
                {
                    pacer.pace(
                        pts_us,
                        &sender.control(),
                        || sender.is_closed(),
                        pacing.as_ref(),
                    )?;
                }
                Self::check_live_only_error(live)?;
                let is_key = packet.is_key();
                let owned = std::mem::replace(packet, ffmpeg::Packet::empty());
                let (pkt, meta) = FfmpegPacket::video(
                    OwnedPacket::new(owned),
                    src_tb,
                    is_key,
                    pts_us,
                    duration_us,
                );
                sender.try_push(pkt, meta);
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
            Self::LiveOnly {
                live,
                sender,
                audio_mute,
                ..
            } => {
                Self::check_live_only_error(live)?;
                let muted_at_enqueue = audio_mute.is_live_muted();
                let owned = std::mem::replace(packet, ffmpeg::Packet::empty());
                let (pkt, meta) =
                    FfmpegPacket::audio(OwnedPacket::new(owned), src_tb, muted_at_enqueue);
                sender.try_push(pkt, meta);
                Ok(())
            }
        }
    }

    pub(crate) fn flush(&mut self) -> Result<(), EncodeError> {
        match self {
            Self::Local(local) => local.flush(),
            Self::Tee(tee) => tee.flush(),
            Self::LiveOnly { live, sender, .. } => {
                Self::check_live_only_error(live)?;
                sender.request_flush();
                Ok(())
            }
        }
    }

    pub(crate) fn finish(&mut self) -> Result<(), EncodeError> {
        match self {
            Self::Local(local) => local.finish(),
            Self::Tee(tee) => tee.finish(),
            Self::LiveOnly { live, .. } => match live.finish() {
                StreamStatus::Finished => Ok(()),
                StreamStatus::Cancelled => Err(EncodeError::Cancelled),
                StreamStatus::Failed(reason) => Err(EncodeError::Egress(reason)),
                _ => Ok(()),
            },
        }
    }
}
