//! Output sink trait and packed delivery formats for consuming stitched frames.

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
    /// Tightly packed P010LE.
    P010,
}

/// Frame residency and pixel format requested by an [`OutputSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SinkInput {
    /// Borrowed CPU bytes in the declared pixel format.
    CpuBytes(PixelFormat),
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

/// Stitched-output consumer (encoders, snapshots, live streams).
pub trait OutputSink: Send {
    /// Short human-readable name for logs and telemetry.
    fn name(&self) -> &str;
    /// Declared input residency and pixel format.
    fn wants(&self) -> SinkInput;
    /// Fixed `(width, height)` expected by this sink, or `None` if size-agnostic.
    fn expected_dims(&self) -> Option<(u32, u32)> {
        None
    }
    /// Cumulative frames dropped internally by this sink (lossless sinks return `0`).
    fn dropped_frames(&self) -> u64 {
        0
    }
    /// Whether this sink intentionally paces frames to real-time media cadence
    /// (for example, streaming a recorded file to RTMP/SRT).
    fn is_paced(&self) -> bool {
        false
    }
    /// Intentional pacing sleep duration spent inside the most recent [`OutputSink::consume`] call.
    ///
    /// Subtracted from sink worker timing so telemetry measures actual encode/write work
    /// instead of deliberate media-clock sleeps.
    fn last_pacing_wait(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }
    /// Consume one rendered frame in presentation order.
    fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError>;
    /// Flush buffered frames and finalize the output.
    fn finish(&mut self) -> Result<(), SinkError>;
}
