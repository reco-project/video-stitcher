//! Bounded VideoToolbox decode for length-prefixed file and packet-ring samples.
//! Retire callbacks in submission order, then reorder by PTS. Thus a late callback
//! cannot move a picture outside the codec's display window.

use super::{DecodeBackend, DecodeError, Pixel, VideoFrame, ffi, ffmpeg};
use crossbeam_channel::{Receiver, Sender, bounded};
use reco_interop::metal::{CVPixelBufferRef, RetainedCVPixelBuffer, pixel_buffer_format};
use std::ffi::c_void;
use std::ptr::{null, null_mut};

const MAX_IN_FLIGHT: usize = 3;
const ASYNC: u32 = 1; // kVTDecodeFrame_EnableAsynchronousDecompression
const NO_OUTPUT: u32 = 2; // kVTDecodeFrame_DoNotOutputFrame
const READ_ONLY: u64 = 1; // kCVPixelBufferLock_ReadOnly

type Ref = *const c_void;
type Output = (i32, Option<RetainedCVPixelBuffer>);

#[repr(C, packed(4))]
struct CMTime {
    value: i64,
    scale: i32,
    flags: u32,
    epoch: i64,
}

#[repr(C)]
struct Callback {
    output: unsafe extern "C" fn(Ref, Ref, i32, u32, CVPixelBufferRef, CMTime, CMTime),
    context: Ref,
}

// CMBlockBuffer.h uses four-byte packing, including for function pointers.
#[repr(C, packed(4))]
struct BlockSource {
    version: u32,
    allocate: Option<unsafe extern "C" fn(Ref, usize) -> *mut c_void>,
    free: unsafe extern "C" fn(*mut c_void, *mut c_void, usize),
    context: *mut c_void,
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFBooleanTrue: Ref;
    static kCFTypeDictionaryKeyCallBacks: u8;
    static kCFTypeDictionaryValueCallBacks: u8;
    fn CFDictionaryCreate(
        allocator: Ref,
        keys: *const Ref,
        values: *const Ref,
        count: isize,
        key_callbacks: Ref,
        value_callbacks: Ref,
    ) -> Ref;
    fn CFDataCreate(allocator: Ref, data: *const u8, len: isize) -> Ref;
    fn CFNumberCreate(allocator: Ref, kind: isize, value: Ref) -> Ref;
    fn CFStringCreateWithCString(
        allocator: Ref,
        text: *const std::ffi::c_char,
        encoding: u32,
    ) -> Ref;
    fn CFRelease(object: Ref);
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    static kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: Ref;
    fn CMVideoFormatDescriptionCreate(
        allocator: Ref,
        codec: u32,
        width: i32,
        height: i32,
        extensions: Ref,
        out: *mut Ref,
    ) -> i32;
    fn CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
        format: Ref,
        index: usize,
        data: *mut *const u8,
        size: *mut usize,
        count: *mut usize,
        length: *mut i32,
    ) -> i32;
    fn CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
        format: Ref,
        index: usize,
        data: *mut *const u8,
        size: *mut usize,
        count: *mut usize,
        length: *mut i32,
    ) -> i32;
    fn CMBlockBufferCreateWithMemoryBlock(
        allocator: Ref,
        data: *mut u8,
        size: usize,
        block_allocator: Ref,
        source: *const BlockSource,
        offset: usize,
        len: usize,
        flags: u32,
        out: *mut Ref,
    ) -> i32;
    fn CMSampleBufferCreateReady(
        allocator: Ref,
        data: Ref,
        format: Ref,
        samples: isize,
        timings: isize,
        timing: Ref,
        sizes: isize,
        size: *const usize,
        out: *mut Ref,
    ) -> i32;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    static kCVPixelBufferPixelFormatTypeKey: Ref;
    static kCVPixelBufferIOSurfacePropertiesKey: Ref;
    static kCVPixelBufferMetalCompatibilityKey: Ref;
    fn CVPixelBufferLockBaseAddress(buffer: CVPixelBufferRef, flags: u64) -> i32;
    fn CVPixelBufferUnlockBaseAddress(buffer: CVPixelBufferRef, flags: u64) -> i32;
    fn CVPixelBufferGetBaseAddressOfPlane(buffer: CVPixelBufferRef, plane: usize) -> *const u8;
    fn CVPixelBufferGetBytesPerRowOfPlane(buffer: CVPixelBufferRef, plane: usize) -> usize;
    fn CVPixelBufferGetHeightOfPlane(buffer: CVPixelBufferRef, plane: usize) -> usize;
}

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    static kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder: Ref;
    fn VTDecompressionSessionCreate(
        allocator: Ref,
        format: Ref,
        spec: Ref,
        attributes: Ref,
        callback: *const Callback,
        out: *mut Ref,
    ) -> i32;
    fn VTDecompressionSessionDecodeFrame(
        session: Ref,
        sample: Ref,
        flags: u32,
        context: Ref,
        info: *mut u32,
    ) -> i32;
    fn VTDecompressionSessionWaitForAsynchronousFrames(session: Ref) -> i32;
    fn VTDecompressionSessionInvalidate(session: Ref);
}

/// One Create-rule reference, including partially constructed sessions on early return.
struct Owned(Ref);

impl Drop for Owned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: each Owned takes exactly one +1 Core Foundation reference.
            unsafe { CFRelease(self.0) };
        }
    }
}

fn dictionary<const N: usize>(keys: [Ref; N], values: [Ref; N]) -> Option<Owned> {
    if keys.iter().chain(&values).any(|p| p.is_null()) {
        return None;
    }
    // SAFETY: parallel arrays contain live CF objects. The callbacks retain each entry.
    let dict = Owned(unsafe {
        CFDictionaryCreate(
            null(),
            keys.as_ptr(),
            values.as_ptr(),
            N as isize,
            (&raw const kCFTypeDictionaryKeyCallBacks).cast(),
            (&raw const kCFTypeDictionaryValueCallBacks).cast(),
        )
    });
    (!dict.0.is_null()).then_some(dict)
}

unsafe extern "C" fn output(
    _: Ref,
    context: Ref,
    status: i32,
    _: u32,
    image: CVPixelBufferRef,
    _: CMTime,
    _: CMTime,
) {
    // SAFETY: each submission borrows a stable slot until wait/invalidate. VT lends
    // the image only during this callback, so take a retain before publishing it.
    unsafe {
        let sender = &*context.cast::<Sender<Output>>();
        let buffer = (!image.is_null()).then(|| RetainedCVPixelBuffer::retain(image));
        let _ = sender.try_send((status, buffer));
    }
}

unsafe extern "C" fn release_packet(context: *mut c_void, _: *mut c_void, _: usize) {
    // SAFETY: CoreMedia calls this once for the AVBufferRef transferred in sample().
    unsafe { ffi::av_buffer_unref(&mut context.cast()) };
}

fn check(status: i32) -> Result<(), DecodeError> {
    if status != 0 {
        return Err(DecodeError::Ffmpeg(format!(
            "VideoToolbox decode status {status}"
        )));
    }
    Ok(())
}

/// Borrow compressed bytes for exactly the lifetime of CoreMedia's block buffer.
fn sample(packet: &ffi::AVPacket, format: Ref) -> Result<Owned, DecodeError> {
    if packet.size <= 0 || packet.data.is_null() || packet.buf.is_null() {
        return Err(DecodeError::Ffmpeg(
            "invalid compressed video packet".into(),
        ));
    }
    let len = packet.size as usize;
    let mut block = Owned(null());
    let mut sample = Owned(null());
    // SAFETY: demuxed packets are refcounted. CoreMedia copies the block source,
    // and the sample retains the block if VT needs it after DecodeFrame returns.
    unsafe {
        let mut buffer = ffi::av_buffer_ref(packet.buf);
        if buffer.is_null() {
            return Err(DecodeError::Ffmpeg("av_buffer_ref failed".into()));
        }
        let source = BlockSource {
            version: 0,
            allocate: None,
            free: release_packet,
            context: buffer.cast(),
        };
        let status = CMBlockBufferCreateWithMemoryBlock(
            null(),
            packet.data,
            len,
            null(),
            &source,
            0,
            len,
            0,
            &mut block.0,
        );
        if status != 0 {
            ffi::av_buffer_unref(&mut buffer);
            check(status)?;
        }
        // PTS stays in the submission slot in exact stream ticks, including AV_NOPTS_VALUE.
        check(CMSampleBufferCreateReady(
            null(),
            block.0,
            format,
            1,
            0,
            null(),
            1,
            &len,
            &mut sample.0,
        ))?;
    }
    Ok(sample)
}

struct Slot {
    sender: Box<Sender<Output>>,
    receiver: Receiver<Output>,
    pts: i64,
    sort_key: i64,
    discard: bool,
}

/// Each slot has exactly one outstanding callback before it can be reused.
/// The display queue holds at most the stream's reorder delay between polls.
pub(super) struct VtAsyncDecoder {
    session: Owned,
    format: Owned,
    slots: [Slot; MAX_IN_FLIGHT],
    submitted: usize,
    retired: usize,
    reorder_depth: usize,
    is_hevc: bool,
    nal_length: usize,
    ready: Vec<(i64, usize, i64, RetainedCVPixelBuffer)>,
    current: Option<RetainedCVPixelBuffer>,
    fourcc: u32,
}

impl VtAsyncDecoder {
    /// Open a hardware-only session, leaving unsupported streams to FFmpeg.
    pub(super) fn try_open(
        decoder: &ffmpeg::decoder::Video,
        backend: DecodeBackend,
        force_software: bool,
        live: bool,
        ten_bit: bool,
        full_range: bool,
    ) -> Option<Self> {
        if backend != DecodeBackend::VideoToolbox || force_software || live {
            return None;
        }
        // SAFETY: avcodec_parameters_to_context copied the stream's decoder
        // configuration record and video_delay into this live codec context.
        let ctx = unsafe { &*decoder.as_ptr() };
        // Both codecs limit the decoded picture buffer to 16 pictures.
        if ctx.width <= 0
            || ctx.height <= 0
            || ctx.extradata.is_null()
            || !(0..=16).contains(&ctx.has_b_frames)
            || !matches!(
                decoder.format(),
                Pixel::YUV420P | Pixel::YUVJ420P | Pixel::NV12 | Pixel::YUV420P10LE | Pixel::P010LE
            )
        {
            return None;
        }
        let (codec, key) = match ctx.codec_id {
            ffi::AVCodecID::AV_CODEC_ID_H264 if ctx.extradata_size >= 7 => (b"avc1", c"avcC"),
            ffi::AVCodecID::AV_CODEC_ID_HEVC if ctx.extradata_size >= 23 => (b"hvc1", c"hvcC"),
            _ => return None,
        };
        // SAFETY: the context owns a nonempty configuration record.
        if unsafe { *ctx.extradata } != 1 {
            return None; // Annex B
        }
        let mut length = 0;
        let fourcc = u32::from_be_bytes(*match (ten_bit, full_range) {
            (false, false) => b"420v",
            (false, true) => b"420f",
            (true, false) => b"x420",
            (true, true) => b"xf20",
        });
        let mut format = Owned(null());
        let mut session = Owned(null());
        // SAFETY: CF copies the atom and number, and all dictionary entries are
        // retained. Both Create calls write owned objects into initialized slots.
        unsafe {
            let atom = Owned(CFStringCreateWithCString(null(), key.as_ptr(), 0x08000100)); // UTF-8
            let data = Owned(CFDataCreate(
                null(),
                ctx.extradata,
                ctx.extradata_size as isize,
            ));
            let atoms = dictionary([atom.0], [data.0])?;
            let extensions = dictionary(
                [kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms],
                [atoms.0],
            )?;
            if CMVideoFormatDescriptionCreate(
                null(),
                u32::from_be_bytes(*codec),
                ctx.width,
                ctx.height,
                extensions.0,
                &mut format.0,
            ) != 0
                || format.0.is_null()
            {
                return None;
            }
            // Let CoreMedia validate the configuration record, including NAL
            // lengths and the presence of parameter sets, before opting in.
            let mut count = 0;
            let parameters = if codec == b"avc1" {
                CMVideoFormatDescriptionGetH264ParameterSetAtIndex
            } else {
                CMVideoFormatDescriptionGetHEVCParameterSetAtIndex
            };
            if parameters(format.0, 0, null_mut(), null_mut(), &mut count, &mut length) != 0
                || count < 2
                || !matches!(length, 1 | 2 | 4)
            {
                return None;
            }
            let spec = dictionary(
                [kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder],
                [kCFBooleanTrue],
            )?;
            let surface = dictionary([], [])?;
            let pixel = Owned(CFNumberCreate(null(), 3, (&raw const fourcc).cast())); // kCFNumberSInt32Type
            let attrs = dictionary(
                [
                    kCVPixelBufferPixelFormatTypeKey,
                    kCVPixelBufferIOSurfacePropertiesKey,
                    kCVPixelBufferMetalCompatibilityKey,
                ],
                [pixel.0, surface.0, kCFBooleanTrue],
            )?;
            let callback = Callback {
                output,
                context: null(),
            };
            if VTDecompressionSessionCreate(
                null(),
                format.0,
                spec.0,
                attrs.0,
                &callback,
                &mut session.0,
            ) != 0
                || session.0.is_null()
            {
                return None;
            }
        }
        let reorder_depth = ctx.has_b_frames as usize;
        log::debug!("Async VideoToolbox depth={MAX_IN_FLIGHT}, reorder={reorder_depth}");
        Some(Self {
            session,
            format,
            fourcc,
            reorder_depth,
            is_hevc: codec == b"hvc1",
            nal_length: length as usize,
            submitted: 0,
            retired: 0,
            ready: Vec::new(),
            current: None,
            slots: std::array::from_fn(|_| {
                let (sender, receiver) = bounded(1);
                Slot {
                    sender: Box::new(sender),
                    receiver,
                    pts: 0,
                    sort_key: 0,
                    discard: false,
                }
            }),
        })
    }

    /// An MP4 sync sample can be a gradual recovery point (e.g. `intra-refresh=1`).
    /// Only start async decode at an independent keyframe (AVC IDR or HEVC IRAP) so
    /// concealed pictures never pass PTS landing checks; callers fall back to FFmpeg
    /// on non-IRAP starts or trimmed recovery-point streams.
    pub(super) fn can_start(&self, packet: &ffi::AVPacket) -> bool {
        if self.submitted != 0 {
            return true;
        }
        let n = self.nal_length;
        if packet.data.is_null() || packet.size <= 0 {
            return false;
        }
        // SAFETY: the demuxed packet owns size initialized bytes for this call.
        let mut bytes = unsafe { std::slice::from_raw_parts(packet.data, packet.size as usize) };
        // Skip length-prefixed AUD, SEI or parameter sets before the first VCL slice.
        while bytes.len() > n {
            let size = bytes[..n].iter().fold(0usize, |v, &b| v << 8 | b as usize);
            if size == 0 || size > bytes.len() - n {
                break;
            }
            if self.is_hevc {
                match (bytes[n] >> 1) & 0x3f {
                    16..=21 => return true, // BLA / IDR / CRA IRAP
                    0..=9 => break,         // non-IRAP trailing/leading slice
                    _ => bytes = &bytes[n + size..],
                }
            } else {
                match bytes[n] & 31 {
                    5 => return true, // IDR slice
                    1..=4 => break,   // non-IDR VCL slice
                    _ => bytes = &bytes[n + size..],
                }
            }
        }
        false
    }

    /// Submit one sample only when poll has made a slot available.
    pub(super) fn submit(&mut self, packet: &ffi::AVPacket) -> Result<(), DecodeError> {
        debug_assert!(self.submitted - self.retired < MAX_IN_FLIGHT);
        let sample = sample(packet, self.format.0)?;
        let seq = self.submitted;
        let slot = &mut self.slots[seq % MAX_IN_FLIGHT];
        // Drain any stale callback result left by an earlier synchronous error return.
        let _ = slot.receiver.try_recv();
        slot.pts = packet.pts;
        slot.sort_key = if packet.pts != ffi::AV_NOPTS_VALUE {
            packet.pts
        } else if packet.dts != ffi::AV_NOPTS_VALUE {
            packet.dts
        } else {
            seq as i64
        };
        slot.discard = packet.flags & ffi::AV_PKT_FLAG_DISCARD != 0;
        let flags = if slot.discard {
            ASYNC | NO_OUTPUT
        } else {
            ASYNC
        };
        // SAFETY: the boxed sender outlives the asynchronous callback, even on
        // cancellation. VT emits one callback per accepted single-sample buffer.
        unsafe {
            check(VTDecompressionSessionDecodeFrame(
                self.session.0,
                sample.0,
                flags,
                (&raw const *slot.sender).cast(),
                null_mut(),
            ))?;
        }
        self.submitted += 1;
        Ok(())
    }

    /// Refill before waiting. During drain all pending samples retire before
    /// emitting the final reorder window.
    pub(super) fn poll(
        &mut self,
        frame: &mut VideoFrame,
        eof: bool,
        size: (u32, u32),
    ) -> Result<Option<bool>, DecodeError> {
        // Verify a zero-delay landing before prefetching. The packet ring can
        // accept a sparse jump with just the keyframe inside its byte budget.
        let landing = self.retired == 0 && self.reorder_depth == 0;
        let depth = if landing { 1 } else { MAX_IN_FLIGHT };
        while self.retired < self.submitted && (eof || self.submitted - self.retired >= depth) {
            let seq = self.retired;
            let slot = &self.slots[seq % MAX_IN_FLIGHT];
            let (status, buffer) = slot
                .receiver
                .recv()
                .map_err(|e| DecodeError::Ffmpeg(e.to_string()))?;
            self.retired += 1;
            check(status)?;
            if slot.discard {
                continue;
            }
            let buffer =
                buffer.ok_or_else(|| DecodeError::Ffmpeg("VideoToolbox dropped frame".into()))?;
            // SAFETY: buffer owns the retain taken by the callback.
            if unsafe { pixel_buffer_format(buffer.as_ptr()) } != self.fourcc
                || (buffer.width(), buffer.height()) != size
            {
                return Err(DecodeError::ConversionError(
                    "VideoToolbox output layout changed".into(),
                ));
            }
            let index = self
                .ready
                .partition_point(|(key, id, _, _)| (*key, *id) < (slot.sort_key, seq));
            self.ready
                .insert(index, (slot.sort_key, seq, slot.pts, buffer));
            if self.ready.len() > self.reorder_depth {
                break;
            }
        }
        if !eof && self.ready.len() <= self.reorder_depth {
            return Ok(None);
        }
        if self.ready.is_empty() {
            return Ok(Some(false));
        }
        let (_, _, pts, buffer) = self.ready.remove(0);
        frame.set_pts((pts != ffi::AV_NOPTS_VALUE).then_some(pts));
        frame.set_format(Pixel::VIDEOTOOLBOX);
        frame.set_width(size.0);
        frame.set_height(size.1);
        // SAFETY: this private AVFrame borrows data[3] from current until the
        // next poll or flush. Hardware delivery takes its own retain.
        unsafe { (*frame.as_mut_ptr()).data[3] = buffer.as_ptr().cast() };
        self.current = Some(buffer);
        Ok(Some(true))
    }

    /// Complete all callbacks before draining or resetting submission slots.
    pub(super) fn wait(&self) -> Result<(), DecodeError> {
        // SAFETY: session is alive and callbacks never wait on the decode thread.
        check(unsafe { VTDecompressionSessionWaitForAsynchronousFrames(self.session.0) })
    }

    /// Discard outstanding output and errors on seek, keeping the session for reuse.
    pub(super) fn flush(&mut self, frame: &mut VideoFrame) {
        let _ = self.wait();
        // SAFETY: this clears the borrowed data[3] before releasing current.
        unsafe { ffi::av_frame_unref(frame.as_mut_ptr()) };
        self.current = None;
        self.ready.clear();
        for slot in &self.slots {
            let _ = slot.receiver.try_recv();
        }
        self.submitted = 0;
        self.retired = 0;
    }
}

impl Drop for VtAsyncDecoder {
    fn drop(&mut self) {
        let _ = self.wait();
        // SAFETY: invalidate before Owned releases the session and before
        // any callback sender is freed, even on early cancellation or errors.
        unsafe { VTDecompressionSessionInvalidate(self.session.0) };
    }
}

struct ReadLock(CVPixelBufferRef);

impl Drop for ReadLock {
    fn drop(&mut self) {
        // SAFETY: constructed only after a successful read lock on this buffer.
        unsafe { CVPixelBufferUnlockBaseAddress(self.0, READ_ONLY) };
    }
}

/// Stage CPU reads in the existing transfer frame, sharing all conversion and pooling paths.
pub(super) fn transfer(frame: &VideoFrame, dst: &mut VideoFrame) -> Result<(), DecodeError> {
    // SAFETY: the async AVFrame borrows a validated, retained two-plane pixel buffer.
    unsafe {
        let buffer = (*frame.as_ptr()).data[3].cast::<c_void>();
        if buffer.is_null() {
            return Err(DecodeError::ConversionError(
                "missing VideoToolbox surface".into(),
            ));
        }
        check(CVPixelBufferLockBaseAddress(buffer, READ_ONLY))?;
        let _lock = ReadLock(buffer);
        let ten_bit = matches!(
            &pixel_buffer_format(buffer).to_be_bytes(),
            b"x420" | b"xf20"
        );
        let format = if ten_bit { Pixel::P010LE } else { Pixel::NV12 };
        if dst.format() != format || dst.width() != frame.width() || dst.height() != frame.height()
        {
            *dst = VideoFrame::new(format, frame.width(), frame.height());
        }
        let bytes = frame.width() as i32 * if ten_bit { 2 } else { 1 };
        let dst = &mut *dst.as_mut_ptr();
        for plane in 0..2 {
            let src = CVPixelBufferGetBaseAddressOfPlane(buffer, plane);
            let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane);
            let rows = frame.height() as usize >> plane;
            if src.is_null()
                || dst.data[plane].is_null()
                || dst.linesize[plane] < bytes
                || stride < bytes as usize
                || stride > i32::MAX as usize
                || CVPixelBufferGetHeightOfPlane(buffer, plane) < rows
            {
                return Err(DecodeError::ConversionError(
                    "invalid VideoToolbox plane".into(),
                ));
            }
            ffi::av_image_copy_plane(
                dst.data[plane],
                dst.linesize[plane],
                src,
                stride as i32,
                bytes,
                rows as i32,
            );
        }
        dst.pts = (*frame.as_ptr()).pts;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{DecodeCounters, HwFrame, VideoDecoder, packet::PacketDemuxer};
    use crate::{FileInput, FileSource};
    use reco_core::calibration::FrameSync;
    use reco_core::source::{AnalysisFrame, FrameSet, FrameSource};
    use std::path::Path;
    use std::process::Command;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    fn clip(path: &Path, hevc: bool, ten: bool, options: &str) {
        encode(path, hevc, ten, options, "318x182");
    }

    fn encode(path: &Path, hevc: bool, ten: bool, options: &str, size: &str) {
        let codec = if hevc { "libx265" } else { "libx264" };
        let params = if hevc { "-x265-params" } else { "-x264-params" };
        let format = if ten { "yuv420p10le" } else { "yuv420p" };
        let options = format!("keyint=15:min-keyint=15:scenecut=0:b-adapt=0:{options}");
        assert!(
            Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("testsrc2=size={size}:rate=30")
                ])
                .args(["-frames:v", "45", "-pix_fmt", format, "-c:v", codec])
                .args(["-preset", "fast", params, &options])
                .arg(path)
                .status()
                .unwrap()
                .success()
        );
    }

    fn compare(path: &Path, seek: bool) -> usize {
        let mut hw = VideoDecoder::open(path).unwrap();
        let mut sw = VideoDecoder::open_software(path).unwrap();
        assert!(hw.vt_async.is_some() && sw.vt_async.is_none());
        if seek {
            let pts = sw.pts_for_secs(0.5).unwrap();
            for decoder in [&mut hw, &mut sw] {
                assert!(decoder.receive_frame().unwrap());
                decoder.seek_pts(pts).unwrap();
            }
            assert_eq!(hw.decoded_pts(), None);
        }
        let counters = Arc::new(DecodeCounters::default());
        hw.set_counters(counters.clone());
        let mut count = 0;
        while sw.receive_frame().unwrap() {
            assert!(hw.receive_frame().unwrap() && hw.vt_async.is_some());
            assert_eq!(hw.decoded_pts(), sw.decoded_pts(), "{path:?} frame {count}");
            let (a, b) = (hw.extract_nv12().unwrap(), sw.extract_nv12().unwrap());
            assert!(a.y == b.y && a.uv == b.uv, "NV12 {path:?} frame {count}");
            let (a, b) = (hw.extract_yuv420p().unwrap(), sw.extract_yuv420p().unwrap());
            assert!(
                a.y == b.y && a.u == b.u && a.v == b.v,
                "YUV {path:?} frame {count}"
            );
            if hw.is_10bit() {
                let (a, b) = (hw.extract_p010().unwrap(), sw.extract_p010().unwrap());
                assert!(a.y == b.y && a.uv == b.uv, "P010 {path:?} frame {count}");
            }
            count += 1;
        }
        assert!(!hw.receive_frame().unwrap());
        assert_eq!(counters.snapshot().frames_decoded, count as u64);
        assert!(counters.snapshot().decode_ms > 0.0);
        count
    }

    #[test]
    fn display_order_and_host_planes_match_software() {
        let dir = tempfile::tempdir().unwrap();
        for (hevc, ten, b) in [
            (false, false, 0),
            (false, false, 2),
            (false, false, 3),
            (true, false, 2),
            (true, true, 3),
            (true, false, 3),
            (true, true, 2),
        ] {
            let path = dir.path().join(format!("{hevc}-{ten}-{b}.mp4"));
            clip(
                &path,
                hevc,
                ten,
                &format!("bframes={b}:open-gop=0:log-level=error"),
            );
            assert_eq!(compare(&path, false), 45);
        }
        for (hevc, ten, options) in [
            (false, false, "fullrange=on"),
            (true, true, "range=full:log-level=error"),
        ] {
            let path = dir.path().join(format!("full-{hevc}.mp4"));
            clip(&path, hevc, ten, options);
            assert!(VideoDecoder::open_software(&path).unwrap().is_full_range());
            assert_eq!(compare(&path, false), 45);
        }
    }

    #[test]
    fn packet_steps_yield_and_drain_b_frames() {
        use super::super::{PacketInput, PacketStep};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("packet.mp4");
        clip(&path, true, true, "bframes=3:log-level=error");
        let (mut demux, cfg) = PacketDemuxer::open(&path).unwrap();
        let mut hw = VideoDecoder::open_from_segment_config(&cfg, None, false, true, None).unwrap();
        let mut sw = VideoDecoder::open_software(&path).unwrap();
        assert!(hw.vt_async.is_some() && hw.has_b_frames());
        let mut pause = false;
        let mut eof = false;
        loop {
            match hw
                .step_packet_decode(|| {
                    assert!(!eof);
                    pause = !pause;
                    if pause {
                        return Ok(PacketInput::Yield);
                    }
                    match demux.next_packet()? {
                        Some((p, _)) => Ok(PacketInput::Packet(p)),
                        None => {
                            eof = true;
                            Ok(PacketInput::Eof)
                        }
                    }
                })
                .unwrap()
            {
                PacketStep::NeedMore => continue,
                PacketStep::SegmentEof => break,
                PacketStep::Frame => {
                    assert!(sw.receive_frame().unwrap());
                    assert_eq!(hw.decoded_pts(), sw.decoded_pts());
                    let (a, b) = (hw.extract_p010().unwrap(), sw.extract_p010().unwrap());
                    assert!(a.y == b.y && a.uv == b.uv);
                }
            }
        }
        assert!(eof && !sw.receive_frame().unwrap());
    }

    #[test]
    fn edit_list_discards_decode_references_without_output() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source.mp4");
        let cut = dir.path().join("cut.mp4");
        clip(&path, false, false, "bframes=2");
        assert!(
            Command::new("ffmpeg")
                .args(["-v", "error", "-ss", "0.2", "-i"])
                .arg(path)
                .args(["-c", "copy"])
                .arg(&cut)
                .status()
                .unwrap()
                .success()
        );
        let (mut demux, _) = PacketDemuxer::open(&cut).unwrap();
        let (first, _) = demux.next_packet().unwrap().unwrap();
        assert!(first.has_discard() && first.pts().unwrap() < 0);
        assert_eq!(compare(&cut, false), 39);
    }

    #[test]
    fn seek_flush_and_intra_refresh_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let normal = dir.path().join("normal.mp4");
        clip(&normal, false, false, "bframes=0");
        assert_eq!(compare(&normal, true), 30);
        let intra = dir.path().join("intra.mp4");
        let cut15 = dir.path().join("cut15.mp4");
        clip(&intra, false, false, "bframes=0:intra-refresh=1:ref=1");
        assert!(
            Command::new("ffmpeg")
                .args(["-v", "error", "-ss", "0.5", "-i"])
                .arg(&intra)
                .args(["-frames:v", "15", "-map", "0:v", "-c", "copy"])
                .arg(&cut15)
                .status()
                .unwrap()
                .success()
        );
        // Trimmed intra-refresh starting on a non-IDR recovery point hands off to FFmpeg's
        // decoder rather than letting VideoToolbox emit concealed pictures with target PTS.
        let mut cut_hw = VideoDecoder::open(&cut15).unwrap();
        let mut cut_sw = VideoDecoder::open_software(&cut15).unwrap();
        assert!(cut_sw.receive_frame().unwrap());
        let expected_cut_pts = cut_sw.decoded_pts();
        let expected_cut = cut_sw.extract_nv12().unwrap();
        assert!(!cut_sw.receive_frame().unwrap());
        match cut_hw.receive_frame() {
            Ok(true) => {
                assert_eq!(cut_hw.decoded_pts(), expected_cut_pts);
                let got = cut_hw.extract_nv12().unwrap();
                assert!(got.y == expected_cut.y && got.uv == expected_cut.uv);
                assert!(!cut_hw.receive_frame().unwrap());
            }
            Ok(false) | Err(_) => {
                // FFmpeg's VideoToolbox hwaccel itself rejects non-IDR H.264 starts; verify
                // async VT handed off cleanly rather than emitting a concealed picture.
                assert!(cut_hw.vt_async.is_none());
            }
        }

        let mut hw = VideoDecoder::open(&intra).unwrap();
        let mut sw = VideoDecoder::open_software(&intra).unwrap();
        let target = hw.pts_for_secs(0.5).unwrap();
        hw.seek_pts(target).unwrap();
        match hw.receive_frame() {
            Ok(true) => assert!(!hw.verify_closed_gop_landing(Some(target))),
            Ok(false) | Err(_) => assert!(hw.vt_async.is_none()),
        }
        for _ in 0..=15 {
            assert!(sw.receive_frame().unwrap());
        }
        assert_eq!(sw.decoded_pts(), Some(target));
        let b = sw.extract_nv12().unwrap();
        for ring in [false, true] {
            let mut source =
                FileSource::open_host(&[FileInput::single(&intra)], FrameSync::ZERO, false)
                    .unwrap();
            source.set_analysis_stride(15);
            source.seek_exact(15).unwrap();
            if ring {
                source.enable_packet_ring(1 << 20).unwrap();
            }
            let Some(AnalysisFrame::Frame(frame)) = source.next_analysis_frame().unwrap() else {
                panic!()
            };
            let FrameSet::Nv12(frames) = frame.images else {
                panic!()
            };
            assert!(frames[0].y == b.y && frames[0].uv == b.uv);
        }
    }

    #[test]
    fn ffi_struct_layouts_match_apple_abi() {
        assert_eq!(std::mem::size_of::<super::CMTime>(), 24);
        assert_eq!(std::mem::offset_of!(super::CMTime, value), 0);
        assert_eq!(std::mem::offset_of!(super::CMTime, scale), 8);
        assert_eq!(std::mem::offset_of!(super::CMTime, flags), 12);
        assert_eq!(std::mem::offset_of!(super::CMTime, epoch), 16);
        assert_eq!(std::mem::size_of::<super::BlockSource>(), 28);
        assert_eq!(std::mem::offset_of!(super::BlockSource, version), 0);
        assert_eq!(std::mem::offset_of!(super::BlockSource, allocate), 4);
        assert_eq!(std::mem::offset_of!(super::BlockSource, free), 12);
        assert_eq!(std::mem::offset_of!(super::BlockSource, context), 20);
    }

    #[test]
    fn sparse_packet_ring_cancel_resume_matches_dense() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sparse.mp4");
        encode(&path, false, false, "bframes=0:crf=8", "1280x720");
        assert!(path.metadata().unwrap().len() > 1 << 20);
        let mut sw = VideoDecoder::open_software(&path).unwrap();
        let mut source =
            FileSource::open_host(&[FileInput::single(path)], FrameSync::ZERO, false).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        source.set_interrupted(stop.clone());
        source.set_analysis_stride(15);
        source.enable_packet_ring(1 << 20).unwrap();
        for i in 0..45 {
            if i == 15 {
                stop.store(true, Ordering::Relaxed);
                assert!(source.next_analysis_frame().unwrap().is_none());
                stop.store(false, Ordering::Relaxed);
            }
            assert!(sw.receive_frame().unwrap());
            let expected = sw.extract_nv12().unwrap();
            let check = |images: FrameSet| {
                let FrameSet::Nv12(frames) = images else {
                    panic!("expected NV12")
                };
                assert!(
                    frames[0].y == expected.y && frames[0].uv == expected.uv,
                    "frame {i}"
                );
            };
            match source.next_analysis_frame().unwrap().unwrap() {
                AnalysisFrame::Frame(frame) if i % 15 == 0 => check(frame.images),
                AnalysisFrame::Skipped { .. } if i % 15 != 0 => {}
                _ => panic!("wrong cadence at {i}"),
            }
            check(source.next_frame().unwrap().unwrap().images);
        }
        assert!(source.packet_ring_peak_bytes() <= 1 << 20);
        assert!(source.upstream_stats().unwrap().frames_decoded < 60);
    }

    #[test]
    fn retained_frame_outlives_flush_and_drop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stress.mp4");
        clip(&path, false, false, "bframes=2");
        for _ in 0..32 {
            let mut hw = VideoDecoder::open(&path).unwrap();
            let HwFrame::VideoToolbox(frame) = hw.next_hw_frame().unwrap().unwrap() else {
                panic!("expected VideoToolbox")
            };
            hw.flush_decoder();
            assert_eq!(hw.decoded_pts(), None);
            hw.seek_pts(0).unwrap();
            assert!(hw.receive_frame().unwrap());
            drop(hw);
            assert_eq!(frame.pixel_buffer.width(), 318);
            assert_eq!(frame.timestamp_us, 0);
        }
    }
}
