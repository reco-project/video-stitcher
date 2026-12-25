//! Output sink trait and packed delivery formats for consuming stitched frames.

use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use thiserror::Error;

/// Errors returned by an [`OutputSink`].
#[derive(Debug, Clone, Error)]
pub enum SinkError {
    /// Output I/O was interrupted by the caller.
    #[error("output cancelled")]
    Cancelled,
    /// Sink failed to initialize.
    #[error("sink initialization failed: {reason}")]
    Init {
        /// Human-readable explanation.
        reason: String,
    },
    /// Failed to consume a frame.
    #[error("sink rejected frame {frame_index:?}: {reason}")]
    Consume {
        /// Frame index, if known.
        frame_index: Option<u64>,
        /// Human-readable explanation.
        reason: String,
    },
    /// Failed to finalize output.
    #[error("sink finalization failed: {reason}")]
    Finish {
        /// Human-readable explanation.
        reason: String,
    },
}

/// Packed 4:2:0 delivery format produced by a stitching session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DeliveryFormat {
    /// 8-bit Y followed by interleaved Cb/Cr bytes.
    #[default]
    Nv12,
    /// 10-bit Y followed by interleaved Cb/Cr in high 10 bits of little-endian `u16`.
    P010,
}

impl DeliveryFormat {
    /// Pixel format advertised to output sinks.
    pub const fn pixel_format(self) -> PixelFormat {
        match self {
            Self::Nv12 => PixelFormat::Nv12,
            Self::P010 => PixelFormat::P010,
        }
    }

    /// Packed frame dimensions for a rendered `(width, height)` viewport.
    pub const fn viewport_dims(self, width: u32, height: u32) -> (u32, u32) {
        match self {
            Self::Nv12 => crate::render::nv12_cpu::nv12_dims(width, height),
            Self::P010 => (width, height),
        }
    }

    /// Tightly packed frame size in bytes, or `None` on zero/odd dimensions or overflow.
    pub fn frame_bytes(self, width: u32, height: u32) -> Option<usize> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return None;
        }
        let pixels = (width as usize).checked_mul(height as usize)?;
        match self {
            Self::Nv12 => (pixels / 2).checked_mul(3),
            Self::P010 => pixels.checked_mul(3),
        }
    }
}

/// Pixel format of frame data delivered to an [`OutputSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Packed 8-bit RGBA (4 bytes/pixel).
    Rgba8,
    /// NV12: Y plane followed by interleaved UV plane.
    Nv12,
    /// Planar 8-bit 4:2:0: tightly packed Y, then U, then V planes.
    Yuv420p,
    /// Tightly packed P010LE.
    P010,
}

/// Frame residency and pixel format requested by an [`OutputSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SinkInput {
    /// Borrowed tightly packed CPU bytes in the declared pixel format.
    ///
    /// Sinks requesting `CpuBytes` may also expose an [`OutputBufferPool`] via
    /// [`OutputSink::buffer_pool`] so compatible single-sink sessions can render
    /// directly into sink-owned (optionally row-strided) host planes without an
    /// intermediate copy, while falling back to [`OutputSink::consume`] under
    /// multi-sink fan-out or GPU readback.
    CpuBytes(PixelFormat),
    /// Sink-owned writable Linux DMA-BUF surface in the declared 4:2:0 delivery format.
    ///
    /// Requires an executor supporting direct DMA-BUF output
    /// (`CustomExecutor::accepts_dmabuf_output`) and a sink returning an
    /// [`OutputBufferPool`] from [`OutputSink::buffer_pool`].
    #[cfg(target_os = "linux")]
    DmaBuf(DeliveryFormat),
}

/// Borrowed mutable 4:2:0 destination planes for direct host-memory rendering.
///
/// Row-strided layout (no trailing padding required after the final row).
pub enum HostOutputPlanesMut<'a> {
    /// Semi-planar 8-bit 4:2:0 (`Y`, interleaved `UV`).
    Nv12 {
        /// Luma plane (`>= (height - 1) * y_stride + width` bytes).
        y: &'a mut [u8],
        /// Luma row stride in bytes (`>= width`).
        y_stride: usize,
        /// Interleaved chroma plane (`>= (height / 2 - 1) * uv_stride + width` bytes).
        uv: &'a mut [u8],
        /// Chroma row stride in bytes (`>= width`).
        uv_stride: usize,
    },
    /// Planar 8-bit 4:2:0 (`Y`, `U`, `V`).
    Yuv420p {
        /// Luma plane (`>= (height - 1) * y_stride + width` bytes).
        y: &'a mut [u8],
        /// Luma row stride in bytes (`>= width`).
        y_stride: usize,
        /// U (Cb) plane (`>= (height / 2 - 1) * u_stride + width / 2` bytes).
        u: &'a mut [u8],
        /// U row stride in bytes (`>= width / 2`).
        u_stride: usize,
        /// V (Cr) plane (`>= (height / 2 - 1) * v_stride + width / 2` bytes).
        v: &'a mut [u8],
        /// V row stride in bytes (`>= width / 2`).
        v_stride: usize,
    },
    /// Semi-planar 10-bit little-endian P010 (`Y`, interleaved `UV`, 2 bytes/sample).
    P010 {
        /// Luma plane (`>= (height - 1) * y_stride + width * 2` bytes).
        y: &'a mut [u8],
        /// Luma row stride in bytes (`>= width * 2`).
        y_stride: usize,
        /// Interleaved chroma plane (`>= (height / 2 - 1) * uv_stride + width * 2` bytes).
        uv: &'a mut [u8],
        /// Chroma row stride in bytes (`>= width * 2`).
        uv_stride: usize,
    },
}

fn check_host_output_plane(
    plane: &str,
    actual_len: usize,
    row_bytes: usize,
    rows: usize,
    stride: usize,
) -> Result<(), String> {
    if stride < row_bytes || u32::try_from(stride).is_err() {
        return Err(format!(
            "invalid output {plane} stride {stride} for row width {row_bytes}"
        ));
    }
    let min_len = (rows - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(row_bytes))
        .filter(|&n| u32::try_from(n).is_ok())
        .ok_or_else(|| format!("output {plane} plane size overflow"))?;
    if actual_len < min_len {
        return Err(format!(
            "output {plane} plane has {actual_len} bytes, need at least {min_len}"
        ));
    }
    Ok(())
}

impl<'a> HostOutputPlanesMut<'a> {
    /// Pixel format represented by this plane bundle.
    pub fn pixel_format(&self) -> PixelFormat {
        match self {
            Self::Nv12 { .. } => PixelFormat::Nv12,
            Self::Yuv420p { .. } => PixelFormat::Yuv420p,
            Self::P010 { .. } => PixelFormat::P010,
        }
    }

    /// Borrow a tightly packed 4:2:0 destination slice as mutable planes for `(width, height)`.
    pub fn from_packed(
        format: PixelFormat,
        (width, height): (u32, u32),
        buf: &'a mut [u8],
    ) -> Result<Self, String> {
        let delivery = match format {
            PixelFormat::Nv12 | PixelFormat::Yuv420p => DeliveryFormat::Nv12,
            PixelFormat::P010 => DeliveryFormat::P010,
            PixelFormat::Rgba8 => {
                return Err("packed delivery planes only support 4:2:0 formats".into());
            }
        };
        let expected = delivery
            .frame_bytes(width, height)
            .ok_or_else(|| format!("invalid {format:?} output dimensions {width}x{height}"))?;
        if buf.len() != expected {
            return Err(format!(
                "packed {format:?} output buffer has {} bytes, expected {expected}",
                buf.len()
            ));
        }
        let (w, h) = (width as usize, height as usize);
        Ok(match format {
            PixelFormat::Nv12 => {
                let (y, uv) = buf.split_at_mut(w * h);
                Self::Nv12 {
                    y,
                    y_stride: w,
                    uv,
                    uv_stride: w,
                }
            }
            PixelFormat::Yuv420p => {
                let (y, rest) = buf.split_at_mut(w * h);
                let (u, v) = rest.split_at_mut((w * h) / 4);
                Self::Yuv420p {
                    y,
                    y_stride: w,
                    u,
                    u_stride: w / 2,
                    v,
                    v_stride: w / 2,
                }
            }
            PixelFormat::P010 => {
                let row = w * 2;
                let (y, uv) = buf.split_at_mut(row * h);
                Self::P010 {
                    y,
                    y_stride: row,
                    uv,
                    uv_stride: row,
                }
            }
            PixelFormat::Rgba8 => unreachable!(),
        })
    }

    /// Validate format match, dimensions, strides, and minimum required plane byte lengths.
    pub fn validate(
        &self,
        (width, height): (u32, u32),
        expected_format: PixelFormat,
    ) -> Result<(), String> {
        let actual_format = self.pixel_format();
        if actual_format != expected_format {
            return Err(format!(
                "output planes format {actual_format:?} does not match expected {expected_format:?}"
            ));
        }
        if width < 2 || height < 2 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(format!(
                "4:2:0 output dimensions must be positive and even, got {width}x{height}"
            ));
        }
        let (w, h) = (width as usize, height as usize);
        match self {
            Self::Nv12 {
                y,
                y_stride,
                uv,
                uv_stride,
            } => {
                check_host_output_plane("NV12 Y", y.len(), w, h, *y_stride)?;
                check_host_output_plane("NV12 UV", uv.len(), w, h / 2, *uv_stride)?;
            }
            Self::Yuv420p {
                y,
                y_stride,
                u,
                u_stride,
                v,
                v_stride,
            } => {
                check_host_output_plane("YUV420P Y", y.len(), w, h, *y_stride)?;
                check_host_output_plane("YUV420P U", u.len(), w / 2, h / 2, *u_stride)?;
                check_host_output_plane("YUV420P V", v.len(), w / 2, h / 2, *v_stride)?;
            }
            Self::P010 {
                y,
                y_stride,
                uv,
                uv_stride,
            } => {
                let row = w
                    .checked_mul(2)
                    .ok_or_else(|| "P010 row width overflow".to_string())?;
                check_host_output_plane("P010 Y", y.len(), row, h, *y_stride)?;
                check_host_output_plane("P010 UV", uv.len(), row, h / 2, *uv_stride)?;
            }
        }
        Ok(())
    }
}

/// Sink-owned writable host-memory frame buffer (e.g., mapped encoder/V4L2/FFmpeg frame).
///
/// Dropping a buffer without passing it to [`OutputSink::consume_buffer`] must safely
/// release or recycle the underlying allocation.
pub trait HostOutputBuffer: Any + Send {
    /// Output frame dimensions `(width, height)` in pixels.
    fn dims(&self) -> (u32, u32);
    /// Pixel format of the writable planes returned by [`Self::planes_mut`].
    fn format(&self) -> PixelFormat;
    /// Borrow mutable strided planes for direct backend rendering.
    fn planes_mut(&mut self) -> HostOutputPlanesMut<'_>;
}

/// Sink-owned writable Linux DMA-BUF output surface (e.g., hardware encoder input slot).
///
/// The sink keeps the underlying DMA-BUF file descriptors open and exclusively writable by the
/// renderer until this object is returned via [`OutputSink::consume_buffer`] or dropped on render
/// error/cancellation. Implementors must return a stable descriptor from [`Self::info`] for the
/// lifetime of the buffer; [`Session`](crate::session::Session) snapshots and validates it once
/// before rendering and passes that snapshot in [`DeliveryTarget::DmaBuf`].
#[cfg(target_os = "linux")]
pub trait DmaBufOutputBuffer: Any + Send {
    /// Stable DMA-BUF plane descriptors and dimensions for direct backend rendering.
    fn info(&self) -> crate::source::DmaBufFrameInfo;
}

#[cfg(target_os = "linux")]
impl dyn DmaBufOutputBuffer {
    /// Downcast a shared DMA-BUF output buffer trait object to concrete type `T`.
    pub fn downcast_ref<T: DmaBufOutputBuffer>(&self) -> Option<&T> {
        (self as &dyn Any).downcast_ref::<T>()
    }

    /// Downcast a mutable DMA-BUF output buffer trait object to concrete type `T`.
    pub fn downcast_mut<T: DmaBufOutputBuffer>(&mut self) -> Option<&mut T> {
        (self as &mut dyn Any).downcast_mut::<T>()
    }
}

/// Validate that a Linux DMA-BUF output descriptor matches the requested `(width, height)`
/// and `expected_format`, checking linear plane pitches and bounds when applicable.
#[cfg(target_os = "linux")]
pub(crate) fn validate_dmabuf_output(
    info: &crate::source::DmaBufFrameInfo,
    (width, height): (u32, u32),
    expected_format: PixelFormat,
) -> Result<(), String> {
    use crate::render::color::YuvSampleFormat;
    use crate::source::DmaBufTiling;

    if width < 2 || height < 2 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(format!(
            "DMA-BUF output dimensions must be positive and even, got {width}x{height}"
        ));
    }
    if (info.width, info.height) != (width, height) {
        return Err(format!(
            "DMA-BUF output dimensions {}x{} do not match requested {width}x{height}",
            info.width, info.height
        ));
    }
    let expected_sample = match expected_format {
        PixelFormat::Nv12 => YuvSampleFormat::Unorm8,
        PixelFormat::P010 => YuvSampleFormat::P010,
        other => {
            return Err(format!(
                "DMA-BUF output only supports Nv12 or P010, got {other:?}"
            ));
        }
    };
    if info.sample_format != expected_sample {
        return Err(format!(
            "DMA-BUF output sample format {:?} does not match expected {expected_sample:?}",
            info.sample_format
        ));
    }
    let row_bytes = u64::from(width)
        * match expected_sample {
            YuvSampleFormat::Unorm8 => 1,
            YuvSampleFormat::P010 => 2,
        };
    let shared_fd = info.y.fd == info.uv.fd;
    if shared_fd
        && info.y.object_size > 0
        && info.uv.object_size > 0
        && info.y.object_size != info.uv.object_size
    {
        return Err(format!(
            "DMA-BUF Y and UV planes share fd {} with conflicting object_size ({} vs {})",
            info.y.fd, info.y.object_size, info.uv.object_size
        ));
    }
    let shared_object_size = if shared_fd {
        info.y.object_size.max(info.uv.object_size)
    } else {
        0
    };
    let mut linear_spans: [Option<(i32, u64, u64)>; 2] = [None, None];
    for (idx, (name, plane, rows)) in [
        ("Y", info.y, u64::from(height)),
        ("UV", info.uv, u64::from(height / 2)),
    ]
    .into_iter()
    .enumerate()
    {
        if plane.fd < 0 {
            return Err(format!(
                "DMA-BUF {name} plane has invalid file descriptor {}",
                plane.fd
            ));
        }
        let bound = if shared_fd {
            shared_object_size
        } else {
            plane.object_size
        };
        if bound > 0 && plane.offset >= bound {
            return Err(format!(
                "DMA-BUF {name} plane offset {} is at or beyond object_size {bound}",
                plane.offset
            ));
        }
        // `DRM_FORMAT_MOD_LINEAR == 0` uses the same row-major linear layout as `DmaBufTiling::Linear`.
        if matches!(
            plane.tiling,
            DmaBufTiling::Linear | DmaBufTiling::DrmModifier(0)
        ) {
            if plane.pitch < row_bytes {
                return Err(format!(
                    "linear DMA-BUF {name} pitch {} is smaller than row width {row_bytes}",
                    plane.pitch
                ));
            }
            let min_end = (rows - 1)
                .checked_mul(plane.pitch)
                .and_then(|n| n.checked_add(row_bytes))
                .and_then(|n| n.checked_add(plane.offset))
                .ok_or_else(|| format!("DMA-BUF {name} plane size overflow"))?;
            if bound > 0 && min_end > bound {
                return Err(format!(
                    "linear DMA-BUF {name} plane end {min_end} exceeds object_size {bound}"
                ));
            }
            linear_spans[idx] = Some((plane.fd, plane.offset, min_end));
        }
    }
    if let [
        Some((y_fd, y_start, y_end)),
        Some((uv_fd, uv_start, uv_end)),
    ] = linear_spans
        && y_fd == uv_fd
        && y_start < uv_end
        && uv_start < y_end
    {
        return Err(format!(
            "linear DMA-BUF Y [{y_start}..{y_end}) and UV [{uv_start}..{uv_end}) planes overlap on fd {y_fd}"
        ));
    }
    Ok(())
}

/// Sink-owned writable destination buffer acquired before rendering and returned to
/// [`OutputSink::consume_buffer`] on success (or dropped on render error/cancellation).
#[non_exhaustive]
pub enum SinkBuffer {
    /// Writable CPU/mmap destination buffer (optionally row-strided).
    Host(Box<dyn HostOutputBuffer>),
    /// Writable Linux DMA-BUF destination surface.
    #[cfg(target_os = "linux")]
    DmaBuf(Box<dyn DmaBufOutputBuffer>),
}

impl SinkBuffer {
    /// Downcast a host buffer into concrete type `T`, returning `Err(self)` on mismatch.
    pub fn into_host<T: HostOutputBuffer>(self) -> Result<Box<T>, Self> {
        match self {
            Self::Host(buf) if (&*buf as &dyn Any).is::<T>() => Ok((buf as Box<dyn Any>)
                .downcast::<T>()
                .expect("type verified via Any::is")),
            other => Err(other),
        }
    }

    /// Downcast a DMA-BUF buffer into concrete type `T`, returning `Err(self)` on mismatch.
    #[cfg(target_os = "linux")]
    pub fn into_dmabuf<T: DmaBufOutputBuffer>(self) -> Result<Box<T>, Self> {
        match self {
            Self::DmaBuf(buf) if (&*buf as &dyn Any).is::<T>() => Ok((buf as Box<dyn Any>)
                .downcast::<T>()
                .expect("type verified via Any::is")),
            other => Err(other),
        }
    }
}

/// Writable destination surface supplied to a stitch backend for one delivered frame.
#[non_exhaustive]
pub enum DeliveryTarget<'a> {
    /// Writable CPU/mmap planes (tightly packed or row-strided).
    Host(HostOutputPlanesMut<'a>),
    /// Writable Linux DMA-BUF surface paired with its validated descriptor snapshot.
    ///
    /// Backends should read plane descriptors from `info` rather than calling `buffer.info()`
    /// again. `buffer` stays mutably borrowed for exclusive ownership and optional downcasting.
    #[cfg(target_os = "linux")]
    DmaBuf {
        /// Validated DMA-BUF surface descriptor snapshot.
        info: crate::source::DmaBufFrameInfo,
        /// Mutably borrowed sink buffer owning the backing DMA-BUF file descriptors.
        buffer: &'a mut dyn DmaBufOutputBuffer,
    },
}

impl DeliveryTarget<'_> {
    /// Pixel format expected by this delivery target.
    pub fn pixel_format(&self) -> PixelFormat {
        match self {
            Self::Host(planes) => planes.pixel_format(),
            #[cfg(target_os = "linux")]
            Self::DmaBuf { info, .. } => match info.sample_format {
                crate::render::color::YuvSampleFormat::Unorm8 => PixelFormat::Nv12,
                crate::render::color::YuvSampleFormat::P010 => PixelFormat::P010,
            },
        }
    }
}

/// Sink-owned rendered frame delivered to [`OutputSink::consume_buffer`].
pub struct OutputBufferFrame {
    /// Filled sink-owned destination buffer previously acquired from [`OutputBufferPool::acquire`].
    pub buffer: SinkBuffer,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Pixel format rendered into `buffer`.
    pub format: PixelFormat,
    /// Presentation timestamp in microseconds, or `None` for fixed-rate cadence.
    pub pts_us: Option<i64>,
}

/// Thread-safe provider of sink-owned writable output buffers.
///
/// Returned by [`OutputSink::buffer_pool`] so [`crate::Session`] can acquire
/// writable destination buffers on the render thread even when the sink itself
/// runs on a dedicated [`crate::session::SinkDelivery::Threaded`] worker thread.
pub trait OutputBufferPool: Send + Sync {
    /// Acquire a writable destination buffer for one `(width, height)` frame in `format`.
    ///
    /// - Return `Ok(Some(buffer))` to render directly into sink-owned memory.
    /// - Return `Ok(None)` to decline direct delivery for this frame (for
    ///   [`SinkInput::CpuBytes`] sinks, the session falls back to its pooled packed
    ///   buffer and [`OutputSink::consume`]; for Linux `SinkInput::DmaBuf` sinks,
    ///   declining is treated as an error).
    /// - Return `Err(SinkError)` on fatal acquisition failure or cancellation.
    ///
    /// If rendering fails or is cancelled after acquisition, the session drops the
    /// returned [`SinkBuffer`] without calling [`OutputSink::consume_buffer`].
    ///
    /// For threaded sinks, size bounded pools to at least `queue_depth + 2` slots so
    /// backpressure and pacing waits occur on the sink queue rather than inside `acquire()`.
    fn acquire(
        &self,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<Option<SinkBuffer>, SinkError>;

    /// Signal that the owning sink is shutting down and will no longer consume frames.
    ///
    /// Called on threaded sink shutdown, failure, or unwind before waiting for any in-flight
    /// [`Self::acquire`] call or producer-held [`SinkBuffer`] to release. Pools whose `acquire()`
    /// can block waiting for recycled slots **must** latch a persistent closed state checked
    /// atomically with waiter registration (e.g., under the same mutex as the condition variable)
    /// and wake all waiting callers so both already-blocked and late-arriving `acquire()` calls
    /// return immediately (`Ok(None)` or `Err(...)`) without deadlocking shutdown. Non-blocking
    /// pools may inherit the default no-op.
    fn close(&self) {}
}

/// Borrowed stitched frame delivered to [`OutputSink::consume`].
#[derive(Debug, Clone, Copy)]
pub struct OutputFrame<'a> {
    /// Tightly packed pixel bytes.
    pub data: &'a [u8],
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Pixel format of `data`.
    pub format: PixelFormat,
    /// Presentation timestamp in microseconds, or `None` for fixed-rate cadence.
    pub pts_us: Option<i64>,
}

/// Steady-state cap on completed pacing sleep intervals retained when no active
/// observation window requires older intervals.
const MAX_PACING_INTERVALS: usize = 64;

#[derive(Default)]
struct PacingState {
    active_sleep_start: Option<Instant>,
    active_depth: usize,
    completed: VecDeque<(Instant, Instant)>,
    next_observer_id: u64,
    active_observers: Vec<(u64, Instant)>,
}

impl PacingState {
    fn trim_completed(&mut self) {
        let min_observer_start = self.active_observers.iter().map(|&(_, s)| s).min();
        while self.completed.len() > MAX_PACING_INTERVALS {
            let can_evict = match min_observer_start {
                None => true,
                Some(min_start) => self
                    .completed
                    .front()
                    .is_some_and(|&(_, end)| end <= min_start),
            };
            if can_evict {
                self.completed.pop_front();
            } else {
                break;
            }
        }
    }
}

/// Shared tracker recording exact wall-clock intervals of intentional pacing sleeps.
///
/// Sinks that deliberately sleep to match a media clock (for example live RTMP/SRT
/// egress) construct a `PacingTracker`, return a clone from [`OutputSink::pacing_tracker`],
/// and bracket each pacing sleep with [`PacingTracker::begin_sleep`]. Unpaced sinks
/// and unblocked submissions never acquire the internal lock.
#[derive(Clone, Default)]
pub struct PacingTracker {
    state: Arc<Mutex<PacingState>>,
    /// Incremented whenever an outer pacing sleep starts (odd) or ends (even),
    /// letting non-sleeping frames skip locking the mutex.
    seq: Arc<AtomicU64>,
}

impl std::fmt::Debug for PacingTracker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PacingTracker")
            .field("seq", &self.seq.load(Ordering::Relaxed))
            .finish()
    }
}

impl PacingTracker {
    /// Create a new empty pacing sleep tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Begin recording an intentional pacing sleep interval starting now.
    ///
    /// Dropping the returned [`PacingSleepGuard`] records the completed `(start, end)`
    /// interval and clears the active sleep marker even on early return or panic.
    pub fn begin_sleep(&self) -> PacingSleepGuard<'_> {
        let start = Instant::now();
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.active_depth == 0 {
                state.active_sleep_start = Some(start);
                self.seq.fetch_add(1, Ordering::Release);
            }
            state.active_depth += 1;
        }
        PacingSleepGuard { tracker: self }
    }

    /// Exact wall-clock duration within `[window_start, window_end]` that overlapped
    /// recorded or currently active pacing sleeps, clamped to `window_end - window_start`.
    pub fn overlap(&self, window_start: Instant, window_end: Instant) -> Duration {
        if window_end <= window_start || self.seq.load(Ordering::Acquire) == 0 {
            return Duration::ZERO;
        }
        let max_dur = window_end.saturating_duration_since(window_start);
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut total = Duration::ZERO;
        for &(s, e) in &state.completed {
            let ov_start = s.max(window_start);
            let ov_end = e.min(window_end);
            if ov_end > ov_start {
                total = total.saturating_add(ov_end.saturating_duration_since(ov_start));
            }
        }
        if let Some(active_start) = state.active_sleep_start {
            let ov_start = active_start.max(window_start);
            if window_end > ov_start {
                total = total.saturating_add(window_end.saturating_duration_since(ov_start));
            }
        }
        total.min(max_dur)
    }

    /// Register an active observation window starting at `start` so completed pacing
    /// intervals ending after `start` are not evicted before [`Self::overlap`] runs.
    pub(crate) fn begin_observation(&self, start: Instant) -> PacingObservationGuard<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let id = state.next_observer_id;
        state.next_observer_id = state.next_observer_id.wrapping_add(1);
        state.active_observers.push((id, start));
        PacingObservationGuard { tracker: self, id }
    }

    pub(crate) fn sequence(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn completed_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .completed
            .len()
    }

    #[cfg(test)]
    pub(crate) fn record_interval(&self, start: Instant, end: Instant) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.completed.push_back((start, end.max(start)));
        state.trim_completed();
        self.seq.fetch_add(2, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn set_active_sleep(&self, start: Option<Instant>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active_sleep_start = start;
        state.active_depth = usize::from(start.is_some());
        self.seq.fetch_add(1, Ordering::Release);
    }
}

/// RAII guard recording one intentional pacing sleep interval in a [`PacingTracker`].
pub struct PacingSleepGuard<'a> {
    tracker: &'a PacingTracker,
}

impl Drop for PacingSleepGuard<'_> {
    fn drop(&mut self) {
        let end = Instant::now();
        let mut state = self.tracker.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active_depth = state.active_depth.saturating_sub(1);
        if state.active_depth == 0
            && let Some(start) = state.active_sleep_start.take()
        {
            state.completed.push_back((start, end.max(start)));
            state.trim_completed();
            self.tracker.seq.fetch_add(1, Ordering::Release);
        }
    }
}

/// RAII guard pinning completed pacing intervals needed by an active overlap observation window.
pub(crate) struct PacingObservationGuard<'a> {
    tracker: &'a PacingTracker,
    id: u64,
}

impl Drop for PacingObservationGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.tracker.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = state
            .active_observers
            .iter()
            .position(|&(id, _)| id == self.id)
        {
            state.active_observers.swap_remove(pos);
        }
        state.trim_completed();
    }
}

/// Stitched-output consumer (encoders, snapshots, live streams).
pub trait OutputSink: Send {
    /// Short human-readable name for logs and telemetry.
    fn name(&self) -> &str;
    /// Declared input residency and pixel format.
    fn wants(&self) -> SinkInput;
    /// Whether this sink also accepts tightly packed planar [`PixelFormat::Yuv420p`]
    /// (`Y`, then `U`, then `V`) in addition to its baseline [`Self::wants`] format.
    ///
    /// Sessions on the CPU backend may deliver planar `Yuv420p` when every attached sink
    /// opts in, avoiding unnecessary UV interleaving and deinterleaving before software encoding.
    fn prefers_yuv420p(&self) -> bool {
        false
    }
    /// Fixed `(width, height)` expected by this sink, or `None` if size-agnostic.
    fn expected_dims(&self) -> Option<(u32, u32)> {
        None
    }
    /// Cumulative frames dropped internally by this sink (lossless sinks return `0`).
    fn dropped_frames(&self) -> u64 {
        0
    }
    /// Optional tracker reporting exact wall-clock intervals of intentional pacing sleeps.
    ///
    /// Sinks that deliberately sleep to pace output (such as live RTMP/SRT egress) return
    /// a shared [`PacingTracker`] so telemetry excludes only pacing sleeps that actually
    /// overlapped sink execution or queue waits, without erasing genuine stalls.
    fn pacing_tracker(&self) -> Option<PacingTracker> {
        None
    }
    /// Optional thread-safe pool providing sink-owned destination buffers for zero-copy delivery.
    ///
    /// Required for Linux `SinkInput::DmaBuf` sinks; optional for [`SinkInput::CpuBytes`] sinks
    /// (used on the single-sink direct path when supported by the active stitch backend).
    fn buffer_pool(&self) -> Option<Arc<dyn OutputBufferPool>> {
        None
    }
    /// Consume one rendered frame in presentation order.
    ///
    /// Sinks that only accept Linux `SinkInput::DmaBuf` do not need to override this method.
    fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
        Err(SinkError::Consume {
            frame_index: None,
            reason: format!(
                "sink '{}' does not accept borrowed packed CPU frames",
                self.name()
            ),
        })
    }
    /// Consume one sink-owned buffer previously acquired from [`Self::buffer_pool`].
    ///
    /// Must be implemented by any sink returning `Some(_)` from [`Self::buffer_pool`].
    fn consume_buffer(&mut self, _frame: OutputBufferFrame) -> Result<(), SinkError> {
        Err(SinkError::Consume {
            frame_index: None,
            reason: format!(
                "sink '{}' provides a buffer pool but does not implement consume_buffer()",
                self.name()
            ),
        })
    }
    /// Flush buffered frames and finalize the output.
    fn finish(&mut self) -> Result<(), SinkError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pacing_tracker_computes_exact_temporal_overlap() {
        let tracker = PacingTracker::new();
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);

        // No recorded sleeps -> zero overlap.
        assert_eq!(tracker.overlap(t0, ms(10)), Duration::ZERO);

        // Completed sleep [0ms, 16ms].
        tracker.record_interval(t0, ms(16));
        // Strictly after sleep [16ms, 24ms]: zero overlap (must NOT credit prior sleep!).
        assert_eq!(tracker.overlap(ms(16), ms(24)), Duration::ZERO);
        // Strictly before sleep: zero overlap.
        assert_eq!(tracker.overlap(t0, t0), Duration::ZERO);
        // Strictly inside sleep [2ms, 14ms]: full 12ms overlap.
        assert_eq!(tracker.overlap(ms(2), ms(14)), Duration::from_millis(12));
        // Partial overlap [10ms, 24ms]: only [10ms, 16ms] = 6ms overlaps.
        assert_eq!(tracker.overlap(ms(10), ms(24)), Duration::from_millis(6));
        // Spanning entire sleep plus real work [0ms, 24ms]: only 16ms overlaps.
        assert_eq!(tracker.overlap(t0, ms(24)), Duration::from_millis(16));

        // Second completed sleep [30ms, 40ms] + currently active sleep starting at 50ms.
        tracker.record_interval(ms(30), ms(40));
        tracker.set_active_sleep(Some(ms(50)));
        // Window [10ms, 55ms] intersects [10..16]=6ms + [30..40]=10ms + [50..55]=5ms = 21ms.
        assert_eq!(tracker.overlap(ms(10), ms(55)), Duration::from_millis(21));
        // Window ending before active sleep [42ms, 48ms]: zero overlap.
        assert_eq!(tracker.overlap(ms(42), ms(48)), Duration::ZERO);
    }

    #[test]
    fn pacing_sleep_guard_records_active_then_completed_interval() {
        let tracker = PacingTracker::new();
        let before = Instant::now();
        {
            let _guard = tracker.begin_sleep();
            std::thread::sleep(Duration::from_millis(10));
            let mid = Instant::now();
            let active_ov = tracker.overlap(before, mid);
            assert!(
                active_ov >= Duration::from_millis(5),
                "in-progress sleep must overlap active query, got {active_ov:?}"
            );
        }
        let after = Instant::now();
        let completed_ov = tracker.overlap(before, after);
        assert!(
            completed_ov >= Duration::from_millis(8),
            "completed sleep interval must overlap [before, after], got {completed_ov:?}"
        );
        // A window strictly after the guard dropped has zero overlap.
        let later = after + Duration::from_millis(5);
        assert_eq!(tracker.overlap(after, later), Duration::ZERO);
    }

    #[test]
    fn observation_guard_prevents_interval_eviction_across_many_sleep_chunks() {
        // (a) Deterministic 70 consecutive 1 ms intervals (> MAX_PACING_INTERVALS = 64) spanning
        //     an active observation window preserve exact 70 ms overlap (0 false backpressure)
        //     and trim back to MAX_PACING_INTERVALS once the observer drops.
        let synthetic = PacingTracker::new();
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);

        // Pre-observer intervals ending <= obs_start may still be evicted once cap is exceeded.
        for i in 0..10u64 {
            synthetic.record_interval(ms(i), ms(i + 1));
        }
        let obs_start = ms(10);
        let obs = synthetic.begin_observation(obs_start);
        for i in 10..80u64 {
            synthetic.record_interval(ms(i), ms(i + 1));
        }
        // All 70 post-observer intervals survive (> 64), while the 10 older ones were evicted.
        assert_eq!(synthetic.completed_len(), 70);
        let obs_end = ms(80);
        let exact_overlap = synthetic.overlap(obs_start, obs_end);
        assert_eq!(exact_overlap, Duration::from_millis(70));
        assert_eq!(
            obs_end
                .saturating_duration_since(obs_start)
                .saturating_sub(exact_overlap),
            Duration::ZERO,
            "zero unattributed backpressure when all 70 intervals are preserved"
        );
        drop(obs);
        assert_eq!(
            synthetic.completed_len(),
            MAX_PACING_INTERVALS,
            "steady-state cap must be restored once all observation guards drop"
        );

        // (b) Real 70 consecutive 1 ms sleeps under an active observation guard retain every
        //     interval without eviction and report >= 65 ms overlap.
        let live = PacingTracker::new();
        let start = Instant::now();
        let live_obs = live.begin_observation(start);
        for _ in 0..70 {
            let _sleep = live.begin_sleep();
            std::thread::sleep(Duration::from_millis(1));
        }
        let end = Instant::now();
        assert_eq!(live.completed_len(), 70);
        let live_overlap = live.overlap(start, end);
        assert!(
            live_overlap >= Duration::from_millis(65),
            "expected >= 65 ms overlap across 70 consecutive 1 ms sleeps, got {live_overlap:?}"
        );
        drop(live_obs);
        assert_eq!(live.completed_len(), MAX_PACING_INTERVALS);
    }

    #[test]
    fn host_output_planes_and_sink_buffer_validation() {
        for (fmt, delivery) in [
            (PixelFormat::Nv12, DeliveryFormat::Nv12),
            (PixelFormat::Yuv420p, DeliveryFormat::Nv12),
            (PixelFormat::P010, DeliveryFormat::P010),
        ] {
            let mut packed = vec![0u8; delivery.frame_bytes(16, 8).unwrap()];
            HostOutputPlanesMut::from_packed(fmt, (16, 8), &mut packed)
                .unwrap()
                .validate((16, 8), fmt)
                .unwrap();
        }
        assert!(
            HostOutputPlanesMut::from_packed(PixelFormat::Nv12, (16, 8), &mut [0; 10]).is_err()
        );
        assert!(
            HostOutputPlanesMut::from_packed(PixelFormat::Rgba8, (16, 8), &mut [0; 16 * 8 * 4])
                .is_err()
        );

        let (w, h, ys, uvs) = (16usize, 8usize, 24usize, 20usize);
        let y_min = (h - 1) * ys + w;
        let uv_min = (h / 2 - 1) * uvs + w;
        let (mut y, mut uv) = (vec![0u8; y_min], vec![0u8; uv_min]);
        HostOutputPlanesMut::Nv12 {
            y: &mut y,
            y_stride: ys,
            uv: &mut uv,
            uv_stride: uvs,
        }
        .validate((16, 8), PixelFormat::Nv12)
        .unwrap();
        assert!(
            HostOutputPlanesMut::Nv12 {
                y: &mut y[..y_min - 1],
                y_stride: ys,
                uv: &mut uv,
                uv_stride: uvs,
            }
            .validate((16, 8), PixelFormat::Nv12)
            .is_err()
        );
        assert!(
            HostOutputPlanesMut::Nv12 {
                y: &mut y,
                y_stride: w - 1,
                uv: &mut uv,
                uv_stride: uvs,
            }
            .validate((16, 8), PixelFormat::Nv12)
            .is_err()
        );

        struct BufA(u32, Vec<u8>, Vec<u8>);
        impl HostOutputBuffer for BufA {
            fn dims(&self) -> (u32, u32) {
                (4, 2)
            }
            fn format(&self) -> PixelFormat {
                PixelFormat::Nv12
            }
            fn planes_mut(&mut self) -> HostOutputPlanesMut<'_> {
                HostOutputPlanesMut::Nv12 {
                    y: &mut self.1,
                    y_stride: 4,
                    uv: &mut self.2,
                    uv_stride: 4,
                }
            }
        }
        struct BufB;
        impl HostOutputBuffer for BufB {
            fn dims(&self) -> (u32, u32) {
                (4, 2)
            }
            fn format(&self) -> PixelFormat {
                PixelFormat::Nv12
            }
            fn planes_mut(&mut self) -> HostOutputPlanesMut<'_> {
                HostOutputPlanesMut::Nv12 {
                    y: &mut [],
                    y_stride: 4,
                    uv: &mut [],
                    uv_stride: 4,
                }
            }
        }
        let buf = SinkBuffer::Host(Box::new(BufA(7, vec![0; 8], vec![0; 4])))
            .into_host::<BufB>()
            .err()
            .expect("mismatch returns Err(self)");
        assert_eq!(buf.into_host::<BufA>().ok().unwrap().0, 7);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dmabuf_output_validation_checks_dims_format_and_linear_bounds() {
        use crate::render::color::YuvSampleFormat;
        use crate::source::{DmaBufFrameInfo, DmaBufOrigin, DmaBufPlane, DmaBufTiling};

        let valid = DmaBufFrameInfo {
            width: 16,
            height: 8,
            sample_format: YuvSampleFormat::Unorm8,
            y: DmaBufPlane {
                fd: 10,
                offset: 0,
                pitch: 32,
                object_size: 7 * 32 + 16,
                tiling: DmaBufTiling::Linear,
            },
            uv: DmaBufPlane {
                fd: 11,
                offset: 0,
                pitch: 32,
                object_size: 3 * 32 + 16,
                tiling: DmaBufTiling::Linear,
            },
            origin: DmaBufOrigin::External,
        };
        validate_dmabuf_output(&valid, (16, 8), PixelFormat::Nv12).unwrap();
        assert!(validate_dmabuf_output(&valid, (16, 8), PixelFormat::P010).is_err());
        assert!(validate_dmabuf_output(&valid, (32, 8), PixelFormat::Nv12).is_err());

        let mut bad = valid;
        bad.y.fd = -1;
        assert!(validate_dmabuf_output(&bad, (16, 8), PixelFormat::Nv12).is_err());
        bad = valid;
        bad.y.object_size -= 1;
        assert!(validate_dmabuf_output(&bad, (16, 8), PixelFormat::Nv12).is_err());
        bad = valid;
        bad.uv.pitch = 15;
        assert!(validate_dmabuf_output(&bad, (16, 8), PixelFormat::Nv12).is_err());
        // `DrmModifier(0)` (`DRM_FORMAT_MOD_LINEAR`) enforces the same pitch/extent rules.
        bad = valid;
        bad.y.tiling = DmaBufTiling::DrmModifier(0);
        bad.y.pitch = 8;
        assert!(validate_dmabuf_output(&bad, (16, 8), PixelFormat::Nv12).is_err());
        // Extent arithmetic overflow is rejected even when object_size == 0.
        bad = valid;
        bad.y.object_size = 0;
        bad.y.offset = u64::MAX;
        assert!(validate_dmabuf_output(&bad, (16, 8), PixelFormat::Nv12).is_err());
        // Overlapping linear Y and UV planes on a shared fd are rejected; disjoint offsets pass.
        bad = valid;
        bad.uv.fd = bad.y.fd;
        bad.y.object_size = 512;
        bad.uv.object_size = 512;
        assert!(validate_dmabuf_output(&bad, (16, 8), PixelFormat::Nv12).is_err());
        bad.uv.offset = 7 * 32 + 16;
        validate_dmabuf_output(&bad, (16, 8), PixelFormat::Nv12).unwrap();
        // Shared fd applies known nonzero object_size to both planes and rejects conflicting sizes.
        bad = valid;
        bad.uv.fd = bad.y.fd;
        bad.y.object_size = 7 * 32 + 16;
        bad.uv.offset = 7 * 32 + 16;
        bad.uv.object_size = 0;
        assert!(validate_dmabuf_output(&bad, (16, 8), PixelFormat::Nv12).is_err());
        bad.uv.object_size = 512;
        assert!(validate_dmabuf_output(&bad, (16, 8), PixelFormat::Nv12).is_err());

        let mut optimal = valid;
        optimal.y.tiling = DmaBufTiling::Optimal;
        optimal.uv.tiling = DmaBufTiling::Optimal;
        optimal.y.pitch = 0;
        optimal.uv.pitch = 0;
        validate_dmabuf_output(&optimal, (16, 8), PixelFormat::Nv12).unwrap();
        // Nonlinear tilings still reject offsets at or beyond a known object_size.
        optimal.y.offset = optimal.y.object_size;
        assert!(validate_dmabuf_output(&optimal, (16, 8), PixelFormat::Nv12).is_err());
    }
}
