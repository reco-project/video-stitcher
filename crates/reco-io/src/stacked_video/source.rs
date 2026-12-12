//! Stacked-video source. Wraps [`crate::FileSource`] over a single packed stream.
//!
//! Two consumer shapes:
//!
//! - [`StackedSource::next_tuple`] splits each packed host frame on CPU into N tiles
//!   for host-side analysis or round-trip verification.
//! - The [`reco_core::source::FrameSource`] impl delivers the packed frame
//!   directly as a single stream (`1` physical stream in [`FrameSet`]) paired with
//!   [`StreamLayout::stacked_grid`] so GPU/CPU stitching samples each camera tile
//!   zero-copy without CPU unpacking, while inheriting [`crate::FileSource`]'s
//!   background decode worker (`try_next_frame`, `is_exhausted`), exact indexed/timestamp
//!   frame seeking, deferred cleanup, and optional zero-copy GPU decode.
use super::{GridLayout, StackError, unpack_yuv420p};
use crate::{DecoderCleanup, FileInput, FileSource};
use reco_core::calibration::FrameSync;
use reco_core::source::{
    FrameSet, FrameSource, SourceError, SourceFrame, SourceInfo, StreamLayout, Yuv420pFrame,
};
use std::path::Path;
use std::sync::Arc;
use thiserror::Error;

/// Errors from stacked-video decoding.
#[derive(Debug, Error)]
pub enum StackedDecodeError {
    /// Underlying [`FileSource`] error (open, decode, seek).
    #[error("source: {0}")]
    Source(#[from] SourceError),
    /// Unpack-layer error (packed frame shape vs layout).
    #[error("unpack: {0}")]
    Unpack(#[from] StackError),
    /// The container dimensions don't match the given grid
    /// layout. The caller supplied the wrong grid for the file.
    #[error("layout mismatch: file is {file_w}x{file_h}, layout expects {layout_w}x{layout_h}")]
    LayoutMismatch {
        /// The decoded file's reported width.
        file_w: u32,
        /// The decoded file's reported height.
        file_h: u32,
        /// What `layout.packed_width()` returns.
        layout_w: u32,
        /// What `layout.packed_height()` returns.
        layout_h: u32,
    },
    /// The grid shape or camera count cannot partition the file's dimensions
    /// into even-sized YUV420P tiles.
    #[error(
        "invalid stacked grid {rows}x{cols} for {camera_count} camera(s) on {file_w}x{file_h} file: {reason}"
    )]
    InvalidGrid {
        /// Grid row count.
        rows: u32,
        /// Grid column count.
        cols: u32,
        /// Logical camera count.
        camera_count: usize,
        /// Decoded file width.
        file_w: u32,
        /// Decoded file height.
        file_h: u32,
        /// Human-readable reason.
        reason: &'static str,
    },
}

/// Stacked-video source. One instance per packed input file.
pub struct StackedSource {
    layout: GridLayout,
    stream_layout: StreamLayout,
    camera_count: usize,
    inner: FileSource,
}

impl StackedSource {
    /// Open a stacked video file for the given grid layout on host YUV420P delivery.
    ///
    /// Verifies that the file's dimensions match
    /// `layout.packed_width() x layout.packed_height()`. A
    /// mismatch means the caller passed the wrong grid for
    /// the file - probably a shape change between writer and
    /// reader.
    pub fn open(layout: GridLayout, input_path: &Path) -> Result<Self, StackedDecodeError> {
        let inner =
            FileSource::open_host(&[FileInput::single(input_path)], FrameSync::ZERO, false)?;
        let (file_w, file_h) = inner.info().stream_sizes()[0];
        if file_w != layout.packed_width() || file_h != layout.packed_height() {
            return Err(StackedDecodeError::LayoutMismatch {
                file_w,
                file_h,
                layout_w: layout.packed_width(),
                layout_h: layout.packed_height(),
            });
        }
        Ok(Self::from_file_source(
            layout,
            layout.capacity() as usize,
            inner,
        ))
    }

    /// Open a stacked video file from a grid shape (`rows x cols`) and logical
    /// `camera_count` (`1..=rows*cols`), inferring per-tile dimensions from the
    /// decoded frame dimensions.
    pub fn open_grid(
        rows: u32,
        cols: u32,
        camera_count: usize,
        input_path: &Path,
        software_decode: bool,
    ) -> Result<Self, StackedDecodeError> {
        let inner = FileSource::open_host(
            &[FileInput::single(input_path)],
            FrameSync::ZERO,
            software_decode,
        )?;
        Self::from_file_source_grid(rows, cols, camera_count, inner)
    }

    /// Open a stacked video file with native GPU zero-copy decode when supported,
    /// falling back to host YUV420P delivery otherwise.
    #[cfg(feature = "gpu")]
    pub(crate) fn open_grid_gpu(
        rows: u32,
        cols: u32,
        camera_count: usize,
        input_path: &Path,
        gpu: &reco_core::gpu::GpuContext,
    ) -> Result<Self, StackedDecodeError> {
        let inner = FileSource::open(&[FileInput::single(input_path)], gpu, FrameSync::ZERO)?;
        Self::from_file_source_grid(rows, cols, camera_count, inner)
    }

    fn from_file_source_grid(
        rows: u32,
        cols: u32,
        camera_count: usize,
        inner: FileSource,
    ) -> Result<Self, StackedDecodeError> {
        let (file_w, file_h) = inner.info().stream_sizes()[0];
        let invalid = |reason: &'static str| StackedDecodeError::InvalidGrid {
            rows,
            cols,
            camera_count,
            file_w,
            file_h,
            reason,
        };
        if rows == 0 || cols == 0 {
            return Err(invalid("rows and cols must be positive"));
        }
        let capacity = (rows as usize).saturating_mul(cols as usize);
        if camera_count == 0 || camera_count > capacity {
            return Err(invalid("camera_count must be in 1..=rows*cols"));
        }
        if !file_w.is_multiple_of(cols) || !file_h.is_multiple_of(rows) {
            return Err(invalid("file dimensions are not evenly divisible by grid"));
        }
        let tile_w = file_w / cols;
        let tile_h = file_h / rows;
        let layout = GridLayout::grid(tile_w, tile_h, rows, cols)
            .ok_or_else(|| invalid("tile dimensions must be positive and even for YUV420P"))?;
        Ok(Self::from_file_source(layout, camera_count, inner))
    }

    fn from_file_source(layout: GridLayout, camera_count: usize, inner: FileSource) -> Self {
        let stream_layout = StreamLayout::stacked_grid(
            layout.tile_width(),
            layout.tile_height(),
            layout.rows(),
            layout.cols(),
            camera_count,
        )
        .expect("validated GridLayout yields valid StreamLayout");
        Self {
            layout,
            stream_layout,
            camera_count,
            inner,
        }
    }

    /// Logical camera count exposed by this source (`<= layout.capacity()`).
    pub fn camera_count(&self) -> usize {
        self.camera_count
    }

    /// Whether the underlying container supports seeking.
    pub fn is_seekable(&self) -> bool {
        self.inner.is_seekable()
    }

    /// Human-readable decode backend description.
    pub fn decode_mode(&self) -> &'static str {
        self.inner.decode_mode()
    }

    /// Grid layout this source was opened with.
    pub fn layout(&self) -> &GridLayout {
        &self.layout
    }

    /// Frame rate of the underlying file (frames per second), or `None` if unavailable.
    pub fn fps(&self) -> Option<f64> {
        let info = self.inner.info();
        (info.fps.is_finite() && info.fps > 0.0).then_some(info.fps)
    }

    /// Colourimetry metadata probed from the underlying stacked video stream.
    pub fn color_metadata(&self) -> crate::ffmpeg::ColorMetadata {
        self.inner.color_metadata()
    }

    /// Transfer decoder worker teardown to an interactive consumer's cleanup scope.
    pub fn defer_cleanup(&mut self, cleanup: &DecoderCleanup) {
        self.inner.defer_cleanup(cleanup);
    }

    /// Decode the next packed host frame and split it into N tiles,
    /// or `None` at end of stream.
    pub fn next_tuple(&mut self) -> Result<Option<Vec<Yuv420pFrame>>, StackedDecodeError> {
        let Some(frame) = self.inner.next_frame()? else {
            return Ok(None);
        };
        let FrameSet::Yuv420p(streams) = frame.images else {
            return Err(StackedDecodeError::Source(SourceError::Read {
                reason: "next_tuple requires host YUV420P frames".into(),
            }));
        };
        let Some(packed) = streams.into_iter().next() else {
            return Ok(None);
        };
        let data = Arc::try_unwrap(packed).unwrap_or_else(|arc| (*arc).clone());
        let yuv = Yuv420pFrame {
            width: data.size.0,
            height: data.size.1,
            y: data.y,
            u: data.u,
            v: data.v,
            timestamp_us: frame.pts_us.unwrap_or(0),
        };
        let tiles = unpack_yuv420p(&self.layout, &yuv)?;
        Ok(Some(tiles))
    }
}

impl crate::stacked_video::replay::ReplaySource for StackedSource {
    fn replay_color_metadata(&self) -> crate::ffmpeg::ColorMetadata {
        self.color_metadata()
    }
}

impl FrameSource for StackedSource {
    fn info(&self) -> SourceInfo {
        let mut info = self.inner.info();
        info.layout = self.stream_layout.clone();
        info
    }

    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        self.inner.next_frame()
    }

    fn try_next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        self.inner.try_next_frame()
    }

    fn is_gpu_resident(&self) -> bool {
        self.inner.is_gpu_resident()
    }

    #[cfg(feature = "gpu")]
    fn input_format(&self) -> reco_core::render::renderer::InputFormat {
        self.inner.input_format()
    }

    #[cfg(feature = "gpu")]
    fn gpu_pixel_format(&self) -> reco_core::render::renderer::GpuPixelFormat {
        self.inner.gpu_pixel_format()
    }

    fn is_full_range(&self) -> bool {
        self.inner.is_full_range()
    }

    fn yuv_matrix(&self) -> reco_core::render::color::YuvMatrix {
        self.inner.yuv_matrix()
    }

    fn yuv_color(&self) -> reco_core::render::color::YuvColor {
        self.inner.yuv_color()
    }

    fn camera_rotations(&self) -> Vec<i32> {
        self.inner.camera_rotations()
    }

    fn seek(&mut self, frame: u64) -> Result<(), SourceError> {
        self.inner.seek(frame)
    }

    fn total_frames(&self) -> Option<u64> {
        self.inner.total_frames()
    }

    fn is_exhausted(&self) -> bool {
        self.inner.is_exhausted()
    }

    fn start_decoding(&mut self) {
        self.inner.start_decoding();
    }
}
