//! Output sink trait for consuming stitched frames.
//!
//! A sink receives rendered frames after GPU readback and delivers
//! them somewhere: a video encoder, a periodic JPEG snapshot, a
//! network stream. Implementations live in `reco-io` and consumers;
//! the session fans each frame out to every attached sink.

use thiserror::Error;

/// Errors that can occur in a sink. `Clone + Send + Sync` so a
/// background sink thread can send the result through an mpsc
/// channel without forcing the consumer to stringify.
#[derive(Debug, Clone, Error)]
pub enum SinkError {
    /// Output I/O was interrupted by the caller.
    #[error("output cancelled")]
    Cancelled,
    /// The sink failed to initialize.
    #[error("sink initialization failed: {reason}")]
    Init {
        /// Human-readable explanation of the failure.
        reason: String,
    },

    /// Failed to consume a frame.
    #[error("sink rejected frame {frame_index:?}: {reason}")]
    Consume {
        /// Index of the frame that failed, if known.
        frame_index: Option<u64>,
        /// Human-readable explanation of the failure.
        reason: String,
    },

    /// Failed to finalize the output.
    #[error("sink finalization failed: {reason}")]
    Finish {
        /// Human-readable explanation of the failure.
        reason: String,
    },
}

/// Packed 4:2:0 delivery format used by a stitching session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DeliveryFormat {
    /// 8-bit Y followed by interleaved Cb/Cr bytes.
    #[default]
    Nv12,
    /// Y followed by interleaved Cb/Cr, each sample in the high ten bits of a little-endian u16.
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

    /// Packed frame dimensions delivered for a rendered `(width, height)` viewport.
    ///
    /// NV12 rounds width down to a multiple of 4 and height down to a multiple of 2
    /// to match the GPU and CPU NV12 converters; P010 preserves the viewport dimensions.
    pub const fn viewport_dims(self, width: u32, height: u32) -> (u32, u32) {
        match self {
            Self::Nv12 => crate::render::nv12_cpu::nv12_dims(width, height),
            Self::P010 => (width, height),
        }
    }

    /// Tightly packed frame size. Returns `None` for zero or odd dimensions or overflow.
    ///
    /// The GPU converter uses four buffers of this size (one compute output and
    /// three staging buffers), three host vectors of this size, and a GPU
    /// uniform containing two u32 dimensions. Sizes exclude allocator padding.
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

/// Pixel format of the frame data passed to a sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// RGBA 8-bit per channel, 4 bytes per pixel.
    Rgba8,
    /// NV12: Y plane followed by interleaved UV plane.
    Nv12,
    /// Tightly packed P010LE, as described by [`DeliveryFormat::P010`].
    P010,
}

/// What a sink consumes, declared up front so the delivery loop can
/// provide it (or reject the sink at attach time with a typed error).
///
/// Residency is part of the declaration: GPU-resident variants (a
/// sink consuming the rendered texture without readback) extend this
/// enum later without breaking the [`OutputSink`] trait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SinkInput {
    /// CPU bytes in the given pixel format, borrowed per frame.
    CpuBytes(PixelFormat),
}

/// A rendered frame ready for a sink.
///
/// Borrows pixel data for the duration of the sink's consume call.
/// A sink that retains the image must copy it into its own storage.
#[derive(Debug, Clone, Copy)]
pub struct OutputFrame<'a> {
    /// Borrowed, tightly packed pixel data.
    pub data: &'a [u8],
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Pixel format of the data.
    pub format: PixelFormat,
    /// Presentation time in microseconds on the output timeline, or `None` for
    /// consecutive frames at the sink's configured frame rate. Timed streams
    /// must supply strictly increasing, nonnegative timestamps for every frame.
    pub pts_us: Option<i64>,
}

/// Trait for stitched-output consumers (encoders, snapshots, streams).
///
/// The delivery loop calls [`OutputSink::consume`] for each rendered
/// frame in presentation order, then [`OutputSink::finish`] when all
/// frames have been processed.
pub trait OutputSink: Send {
    /// A short human-readable identity for logs and errors
    /// (e.g. the active encoder name, `"snapshot"`).
    fn name(&self) -> &str;

    /// What this sink consumes. The session delivers frames in the
    /// declared format, or rejects the sink at attach time if it
    /// cannot provide it.
    fn wants(&self) -> SinkInput;

    /// Fixed frame dimensions `(width, height)` this sink expects, if any.
    ///
    /// Size-agnostic sinks (such as JPEG snapshot writers or test stubs) return
    /// `None`. Fixed-geometry sinks (such as video encoders) return their
    /// configured dimensions so
    /// [`StitchSession::add_sink`](crate::session::StitchSession::add_sink)
    /// rejects dimension mismatches immediately at attach time rather than
    /// failing on the first rendered frame.
    fn expected_dims(&self) -> Option<(u32, u32)> {
        None
    }

    /// Cumulative frames dropped internally by this sink (for example, lossy
    /// snapshot or preview taps dropping frames on a full internal queue).
    /// Lossless sinks keep the default of `0`.
    fn dropped_frames(&self) -> u64 {
        0
    }

    /// Consume a rendered frame.
    ///
    /// Frames arrive in presentation order. The sink is responsible
    /// for buffering and reordering if needed (e.g. B-frames).
    fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError>;

    /// Signal that all frames have been submitted.
    ///
    /// The sink should flush any buffered frames and finalize its
    /// output file or stream.
    fn finish(&mut self) -> Result<(), SinkError>;
}
