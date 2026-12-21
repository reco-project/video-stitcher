//! Zero-copy refcounted FFmpeg packet handles, per-segment codec parameters,
//! and single-segment video packet demuxing for compressed packet-ring decoding.

use std::path::Path;
use std::sync::Arc;

use super::probe::{stream_color, stream_rotation};
use super::{DecodeError, avio_error, ffmpeg, is_input_seekable, raw_i32_to_pix_fmt};
use crate::ffmpeg::ColorMetadata;
use ffmpeg::ffi;
use ffmpeg::format::Pixel;
use ffmpeg::media::Type;

/// Immutable refcounted compressed FFmpeg packet (`av_packet_ref`, zero payload copy).
///
/// Unlike `ffmpeg_next::Packet::clone()` (which calls `av_packet_make_writable` and
/// copies payload bytes when shared), [`SharedPacket::try_clone`] only bumps the
/// underlying `AVBufferRef` atomic reference count.
pub(crate) struct SharedPacket {
    raw: *mut ffi::AVPacket,
    bytes: usize,
}

// SAFETY: Each `SharedPacket` owns its own `AVPacket` header referencing immutable
// refcounted `AVBufferRef` payload/side-data buffers; payload bytes are never mutated.
unsafe impl Send for SharedPacket {}

impl SharedPacket {
    /// Wrap a demuxed FFmpeg packet by creating a refcounted reference (`av_packet_ref`).
    pub(crate) fn from_packet(packet: &ffmpeg::Packet) -> Result<Self, DecodeError> {
        use ffmpeg::packet::Ref as _;
        // SAFETY: `packet` is a live FFmpeg packet owned by the caller.
        unsafe { Self::from_raw_ref(packet.as_ptr()) }
    }

    /// Create another refcounted handle to the same compressed packet without copying bytes.
    pub(crate) fn try_clone(&self) -> Result<Self, DecodeError> {
        // SAFETY: `self.raw` is a live refcounted `AVPacket` owned by `self`.
        unsafe { Self::from_raw_ref(self.raw) }
    }

    /// # Safety
    /// `src` must point to a valid, initialized `AVPacket`.
    unsafe fn from_raw_ref(src: *const ffi::AVPacket) -> Result<Self, DecodeError> {
        let dst = unsafe { ffi::av_packet_alloc() };
        if dst.is_null() {
            return Err(DecodeError::Ffmpeg("av_packet_alloc returned null".into()));
        }
        let ret = unsafe { ffi::av_packet_ref(dst, src) };
        if ret < 0 {
            let mut cleanup = dst;
            unsafe { ffi::av_packet_free(&mut cleanup) };
            return Err(ffmpeg::Error::from(ret).into());
        }
        let bytes = unsafe { packet_memory_bytes(dst) };
        Ok(Self { raw: dst, bytes })
    }

    /// Approximate retained RAM footprint in bytes (payload + side data + header).
    pub(crate) fn memory_bytes(&self) -> usize {
        self.bytes
    }

    /// Raw `AVPacket` pointer for `avcodec_send_packet`.
    pub(crate) fn as_ptr(&self) -> *const ffi::AVPacket {
        self.raw
    }

    /// Whether this packet carries the keyframe flag (`AV_PKT_FLAG_KEY`).
    pub(crate) fn is_key(&self) -> bool {
        // SAFETY: `self.raw` is a live `AVPacket`.
        unsafe { ((*self.raw).flags & ffi::AV_PKT_FLAG_KEY) != 0 }
    }

    /// Whether this packet carries the discard flag (`AV_PKT_FLAG_DISCARD`).
    pub(crate) fn has_discard(&self) -> bool {
        // SAFETY: `self.raw` is a live `AVPacket`.
        unsafe { ((*self.raw).flags & ffi::AV_PKT_FLAG_DISCARD) != 0 }
    }

    /// Decoding timestamp (`dts`), or `None` if `AV_NOPTS_VALUE`.
    pub(crate) fn dts(&self) -> Option<i64> {
        // SAFETY: `self.raw` is a live `AVPacket`.
        let dts = unsafe { (*self.raw).dts };
        (dts != ffi::AV_NOPTS_VALUE).then_some(dts)
    }

    /// Presentation timestamp (`pts`), or `None` if `AV_NOPTS_VALUE`.
    pub(crate) fn pts(&self) -> Option<i64> {
        // SAFETY: `self.raw` is a live `AVPacket`.
        let pts = unsafe { (*self.raw).pts };
        (pts != ffi::AV_NOPTS_VALUE).then_some(pts)
    }

    /// Raw payload pointer (used by tests to verify zero-copy refcount sharing).
    #[cfg(test)]
    pub(crate) fn data_ptr(&self) -> *const u8 {
        // SAFETY: `self.raw` is a live `AVPacket`.
        unsafe { (*self.raw).data }
    }
}

impl Drop for SharedPacket {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated by `av_packet_alloc` and is exclusively owned here.
            unsafe { ffi::av_packet_free(&mut self.raw) };
        }
    }
}

/// # Safety
/// `pkt` must point to a live `AVPacket`.
unsafe fn packet_memory_bytes(pkt: *const ffi::AVPacket) -> usize {
    let payload = unsafe { (*pkt).size.max(0) as usize };
    let side_count = unsafe { (*pkt).side_data_elems.max(0) as usize };
    let side_ptr = unsafe { (*pkt).side_data };
    let mut side_bytes = 0usize;
    if !side_ptr.is_null() {
        for i in 0..side_count {
            // SAFETY: `i < side_data_elems` and `side_data` is non-null.
            let entry = unsafe { &*side_ptr.add(i) };
            side_bytes = side_bytes.saturating_add(entry.size);
        }
    }
    payload
        .saturating_add(side_bytes)
        .saturating_add(std::mem::size_of::<ffi::AVPacket>())
}

/// Immutable per-segment codec parameters and stream metadata shared between
/// the demuxer, analysis decoder, and delayed render decoder.
pub(crate) struct SegmentCodecConfig {
    params: *mut ffi::AVCodecParameters,
    pub(crate) time_base: ffmpeg::Rational,
    pub(crate) rotation: i32,
    pub(crate) is_full_range: bool,
    pub(crate) color_metadata: ColorMetadata,
    pub(crate) is_10bit: bool,
    pub(crate) seekable: bool,
    /// Total frame count when the container exposes a complete, monotonic,
    /// non-discarding `AVIndexEntry` table with zero reorder delay (`video_delay == 0`).
    pub(crate) indexed_frame_count: Option<u64>,
    /// `(local_ordinal, dts)` pairs for every `AVINDEX_KEYFRAME` entry when
    /// `indexed_frame_count.is_some()`.
    pub(crate) indexed_keyframes: Vec<(u64, i64)>,
}

// SAFETY: `params` is never mutated after construction; decoders only read it via
// `avcodec_parameters_to_context` (which copies fields/extradata into the decoder's context).
unsafe impl Send for SegmentCodecConfig {}
unsafe impl Sync for SegmentCodecConfig {}

impl SegmentCodecConfig {
    fn from_stream(
        input: &ffmpeg::format::context::Input,
        stream: &ffmpeg::format::stream::Stream<'_>,
    ) -> Result<Self, DecodeError> {
        // SAFETY: `avcodec_parameters_alloc` returns an owned zeroed `AVCodecParameters`
        // and `stream.parameters().as_ptr()` is valid for the duration of this call.
        let params = unsafe { ffi::avcodec_parameters_alloc() };
        if params.is_null() {
            return Err(DecodeError::Ffmpeg(
                "avcodec_parameters_alloc returned null".into(),
            ));
        }
        let ret = unsafe { ffi::avcodec_parameters_copy(params, stream.parameters().as_ptr()) };
        if ret < 0 {
            let mut cleanup = params;
            unsafe { ffi::avcodec_parameters_free(&mut cleanup) };
            return Err(ffmpeg::Error::from(ret).into());
        }
        let fmt_i32 = unsafe { (*params).format };
        let pix_fmt = raw_i32_to_pix_fmt(fmt_i32);
        let is_10bit = if unsafe { ffi::av_pix_fmt_desc_get(pix_fmt).is_null() } {
            false
        } else {
            matches!(
                Pixel::from(pix_fmt),
                Pixel::YUV420P10LE | Pixel::YUV420P10BE | Pixel::P010LE | Pixel::P010BE
            )
        };
        let rotation = stream_rotation(stream);
        let (is_full_range, color_metadata) = stream_color(stream);
        let (indexed_frame_count, indexed_keyframes) =
            collect_indexed_keyframes(input, stream, unsafe { (*params).video_delay });
        Ok(Self {
            params,
            time_base: stream.time_base(),
            rotation,
            is_full_range,
            color_metadata,
            is_10bit,
            seekable: is_input_seekable(input),
            indexed_frame_count,
            indexed_keyframes,
        })
    }

    /// Build a fresh `AVCodecContext` populated from these segment parameters.
    pub(crate) fn create_codec_context(
        &self,
    ) -> Result<ffmpeg::codec::context::Context, DecodeError> {
        // SAFETY: `avcodec_alloc_context3(null)` allocates an unbound context or returns null on OOM.
        let raw_ctx = unsafe { ffi::avcodec_alloc_context3(std::ptr::null()) };
        if raw_ctx.is_null() {
            return Err(DecodeError::Ffmpeg(
                "avcodec_alloc_context3 returned null".into(),
            ));
        }
        // SAFETY: `raw_ctx` is non-null and freshly allocated; `Context::wrap` takes ownership.
        let mut ctx = unsafe { ffmpeg::codec::context::Context::wrap(raw_ctx, None) };
        // SAFETY: `ctx.as_mut_ptr()` is a live `AVCodecContext` and `self.params` is
        // an immutable initialized `AVCodecParameters`.
        let ret = unsafe { ffi::avcodec_parameters_to_context(ctx.as_mut_ptr(), self.params) };
        if ret < 0 {
            return Err(ffmpeg::Error::from(ret).into());
        }
        Ok(ctx)
    }
}

impl Drop for SegmentCodecConfig {
    fn drop(&mut self) {
        if !self.params.is_null() {
            // SAFETY: `self.params` was allocated by `avcodec_parameters_alloc`.
            unsafe { ffi::avcodec_parameters_free(&mut self.params) };
        }
    }
}

fn collect_indexed_keyframes(
    input: &ffmpeg::format::context::Input,
    stream: &ffmpeg::format::stream::Stream<'_>,
    video_delay: i32,
) -> (Option<u64>, Vec<(u64, i64)>) {
    if video_delay != 0 {
        return (None, Vec::new());
    }
    let Some(total) = super::probe::stream_full_frame_index_count(input, stream) else {
        return (None, Vec::new());
    };
    // SAFETY: `stream` borrows a live `AVStream`.
    let st_ptr = unsafe { stream.as_ptr() }.cast_mut();
    let count = unsafe { ffi::avformat_index_get_entries_count(st_ptr) };
    if count <= 0 || count as u64 != total {
        return (None, Vec::new());
    }
    let mut prev_ts = i64::MIN;
    let mut keyframes = Vec::new();
    for i in 0..count {
        // SAFETY: `0 <= i < count` and `st_ptr` is live.
        let Some(entry) = (unsafe { ffi::avformat_index_get_entry(st_ptr, i).as_ref() }) else {
            return (None, Vec::new());
        };
        if entry.timestamp == ffi::AV_NOPTS_VALUE || entry.timestamp < prev_ts {
            return (None, Vec::new());
        }
        prev_ts = entry.timestamp;
        if (entry.flags() & ffi::AVINDEX_KEYFRAME) != 0 {
            keyframes.push((i as u64, entry.timestamp));
        }
    }
    (Some(total), keyframes)
}

/// Single-segment video packet demuxer emitting immutable refcounted [`SharedPacket`]s.
pub(crate) struct PacketDemuxer {
    input: ffmpeg::format::context::Input,
    video_stream_index: usize,
    config: Arc<SegmentCodecConfig>,
    prefetched: Option<(SharedPacket, Option<u64>)>,
    /// Next expected entry ordinal in `AVStream`'s index when sequential packets
    /// remain 1:1 with the non-discarding index table (`None` once invalidated).
    next_index_pos: Option<u64>,
}

impl PacketDemuxer {
    /// Open `path` for video packet demuxing and extract its [`SegmentCodecConfig`].
    pub(crate) fn open(path: &Path) -> Result<(Self, Arc<SegmentCodecConfig>), DecodeError> {
        crate::init();
        let ictx = super::probe::input(path)?;
        let stream = ictx
            .streams()
            .best(Type::Video)
            .ok_or(DecodeError::NoVideoStream)?;
        let video_stream_index = stream.index();
        let config = Arc::new(SegmentCodecConfig::from_stream(&ictx, &stream)?);
        let next_index_pos = config.indexed_frame_count.map(|_| 0);
        Ok((
            Self {
                input: ictx,
                video_stream_index,
                config: Arc::clone(&config),
                prefetched: None,
                next_index_pos,
            },
            config,
        ))
    }

    /// Read the next video packet as `(SharedPacket, indexed_local_ordinal)`, or `Ok(None)` at EOF.
    ///
    /// `indexed_local_ordinal` is `Some(i)` only when the container exposes a complete
    /// non-discarding zero-delay index and every packet emitted so far matched its
    /// indexed DTS and keyframe flag without `AV_PKT_FLAG_DISCARD`.
    pub(crate) fn next_packet(
        &mut self,
    ) -> Result<Option<(SharedPacket, Option<u64>)>, DecodeError> {
        if let Some(pkt) = self.prefetched.take() {
            return Ok(Some(pkt));
        }
        loop {
            // Allocate a fresh `Packet` per read so skipped non-video packets (audio/subtitle/data)
            // are unref'd immediately on drop instead of leaking their `AVBufferRef`.
            let mut packet = ffmpeg::Packet::empty();
            match packet.read(&mut self.input) {
                Ok(()) if packet.stream() == self.video_stream_index => {
                    let pkt = SharedPacket::from_packet(&packet)?;
                    let indexed_local = self.verify_next_index(&pkt);
                    return Ok(Some((pkt, indexed_local)));
                }
                Ok(()) => {}
                Err(ffmpeg::Error::Eof) => {
                    if let Some(io_err) = avio_error(&self.input) {
                        return Err(io_err.into());
                    }
                    return Ok(None);
                }
                Err(err) => return Err(err.into()),
            }
        }
    }

    fn verify_next_index(&mut self, pkt: &SharedPacket) -> Option<u64> {
        let pos = self.next_index_pos?;
        let total = self.config.indexed_frame_count?;
        if pos >= total || pkt.has_discard() {
            self.next_index_pos = None;
            return None;
        }
        let stream = self.input.stream(self.video_stream_index)?;
        // SAFETY: `stream` borrows a live `AVStream` and `pos < total <= i32::MAX`.
        let st_ptr = unsafe { stream.as_ptr() }.cast_mut();
        let entry = unsafe { ffi::avformat_index_get_entry(st_ptr, pos as i32).as_ref() }?;
        let expected_key = (entry.flags() & ffi::AVINDEX_KEYFRAME) != 0;
        if pkt.dts() == Some(entry.timestamp) && pkt.is_key() == expected_key {
            self.next_index_pos = Some(pos + 1);
            Some(pos)
        } else {
            self.next_index_pos = None;
            None
        }
    }

    /// Best-effort indexed keyframe seek for `local_frame` when the container exposes
    /// a complete frame index (e.g. MP4/MOV `stss`/`stts`) with no B-frame reorder delay.
    ///
    /// Verifies the first post-seek packet is a non-discarding keyframe at the exact
    /// indexed DTS with a known PTS (stashing it in `prefetched` for the first
    /// `next_packet()` call); returns `Ok(Some((kf_ordinal, first_pts)))` so callers
    /// can verify the first decoded picture PTS matches before committing to the seek,
    /// or `Ok(None)` if verification fails and the caller should reopen from frame 0.
    pub(crate) fn try_seek_indexed_keyframe(
        &mut self,
        local_frame: u64,
    ) -> Result<Option<(u64, i64)>, DecodeError> {
        if local_frame == 0 {
            return Ok(None);
        }
        let Some(total) = self.config.indexed_frame_count else {
            return Ok(None);
        };
        if local_frame >= total {
            return Ok(None);
        }
        let pos = self
            .config
            .indexed_keyframes
            .partition_point(|&(kf_ord, _)| kf_ord <= local_frame);
        let Some(&(kf_ordinal, kf_ts)) = pos
            .checked_sub(1)
            .map(|i| &self.config.indexed_keyframes[i])
        else {
            return Ok(None);
        };
        if kf_ordinal == 0 {
            return Ok(None);
        }
        // SAFETY: `self.input` is live and `video_stream_index` is valid.
        let ret = unsafe {
            ffi::av_seek_frame(
                self.input.as_mut_ptr(),
                self.video_stream_index as i32,
                kf_ts,
                ffi::AVSEEK_FLAG_BACKWARD,
            )
        };
        if ret < 0 {
            return Ok(None);
        }
        self.next_index_pos = Some(kf_ordinal);
        let Some((first, indexed_local)) = self.next_packet()? else {
            return Ok(None);
        };
        if indexed_local != Some(kf_ordinal)
            || !first.is_key()
            || first.has_discard()
            || first.dts() != Some(kf_ts)
        {
            return Ok(None);
        }
        let Some(first_pts) = first.pts() else {
            return Ok(None);
        };
        self.prefetched = Some((first, Some(kf_ordinal)));
        Ok(Some((kf_ordinal, first_pts)))
    }
}
