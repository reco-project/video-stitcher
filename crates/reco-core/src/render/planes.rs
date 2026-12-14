//! Frame plane types for pipeline input.
//!
//! Pure data types with no GPU dependency. These represent borrowed views
//! into decoded video frame data in various pixel formats (YUV420P, NV12,
//! RGBA/BGRA). Used at the boundary between decode backends and the
//! stitch pipeline.

/// Borrowed YUV420P plane references for pipeline input.
///
/// `Copy` because this is a bundle of slice references: duplicating it
/// copies pointers, never pixels, which lets the N-ary stitch seam
/// build per-camera arrays by value.
///
/// Tightly packed (no stride padding):
/// - `y`: `width * height` bytes
/// - `u`: `(width/2) * (height/2)` bytes
/// - `v`: `(width/2) * (height/2)` bytes
#[derive(Clone, Copy)]
pub struct Yuv420pPlanes<'a> {
    /// Y (luma) plane, full resolution.
    pub y: &'a [u8],
    /// U (Cb) plane, half resolution.
    pub u: &'a [u8],
    /// V (Cr) plane, half resolution.
    pub v: &'a [u8],
}

/// Borrowed NV12 plane references for pipeline input.
///
/// `Copy` for the same reason as [`Yuv420pPlanes`]: slice references only,
/// so per-camera arrays at the stitch seam copy pointers, not pixels.
///
/// Tightly packed (no stride padding):
/// - `y`: `width * height` bytes
/// - `uv`: `width * (height/2)` bytes (interleaved U,V)
#[derive(Clone, Copy)]
pub struct Nv12Planes<'a> {
    /// Y (luma) plane, full resolution.
    pub y: &'a [u8],
    /// Interleaved UV (CbCr) plane, half resolution in each dimension.
    pub uv: &'a [u8],
}

/// Borrowed 10-bit P010 plane references for pipeline input.
///
/// Samples are tightly packed MSB-aligned 10-bit codes (`code << 6` in each
/// `u16`), matching hardware P010 / `R16Unorm` + `Rg16Unorm` normalization:
/// - `y`: `width * height` `u16` samples
/// - `uv`: `width * (height/2)` `u16` samples (interleaved U,V pairs)
#[derive(Clone, Copy)]
pub struct P010Planes<'a> {
    /// Y (luma) plane, full resolution.
    pub y: &'a [u16],
    /// Interleaved UV (CbCr) plane, half resolution in each dimension.
    pub uv: &'a [u16],
}
