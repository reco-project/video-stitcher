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
/// Row-strided layout (no trailing padding required after the final row):
/// - `y`: at least `(height - 1) * y_stride + width` bytes (`y_stride >= width`)
/// - `uv`: at least `(height / 2 - 1) * uv_stride + (width / 2) * 2` bytes
///   (`uv_stride >= (width / 2) * 2`, interleaved U,V)
#[derive(Clone, Copy)]
pub struct Nv12Planes<'a> {
    /// Y (luma) plane, full resolution.
    pub y: &'a [u8],
    /// Interleaved UV (CbCr) plane, half resolution in each dimension.
    pub uv: &'a [u8],
    /// Row stride in bytes for `y` (`>= width`).
    pub y_stride: usize,
    /// Row stride in bytes for `uv` (`>= (width / 2) * 2`).
    pub uv_stride: usize,
}

impl<'a> Nv12Planes<'a> {
    /// Construct tightly packed NV12 plane references (`y_stride == width`, `uv_stride == (width / 2) * 2`).
    pub const fn packed(width: u32, y: &'a [u8], uv: &'a [u8]) -> Self {
        let w = width as usize;
        Self {
            y,
            uv,
            y_stride: w,
            uv_stride: (w / 2) * 2,
        }
    }

    /// Validate dimensions, strides, and minimum required slice lengths without requiring
    /// trailing padding after the last row.
    pub(crate) fn validate(
        &self,
        (width, height): (u32, u32),
    ) -> Result<(), crate::stitch::StitchError> {
        use crate::stitch::StitchError;

        if width < 2 || height < 2 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(StitchError::InvalidConfig(format!(
                "NV12 dimensions must be positive and even, got {width}x{height}"
            )));
        }
        let (w, h) = (width as usize, height as usize);
        let uv_row_bytes = (w / 2) * 2;
        let uv_rows = h / 2;
        if self.y_stride < w || u32::try_from(self.y_stride).is_err() {
            return Err(StitchError::InvalidConfig(format!(
                "invalid NV12 Y stride {} for width {width}",
                self.y_stride
            )));
        }
        if self.uv_stride < uv_row_bytes || u32::try_from(self.uv_stride).is_err() {
            return Err(StitchError::InvalidConfig(format!(
                "invalid NV12 UV stride {} for width {width}",
                self.uv_stride
            )));
        }
        let y_min = (h - 1)
            .checked_mul(self.y_stride)
            .and_then(|n| n.checked_add(w))
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| StitchError::InvalidConfig("NV12 Y plane size overflow".into()))?;
        if self.y.len() < y_min {
            return Err(StitchError::FrameSizeMismatch {
                expected: y_min,
                actual: self.y.len(),
            });
        }
        let uv_min = (uv_rows - 1)
            .checked_mul(self.uv_stride)
            .and_then(|n| n.checked_add(uv_row_bytes))
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| StitchError::InvalidConfig("NV12 UV plane size overflow".into()))?;
        if self.uv.len() < uv_min {
            return Err(StitchError::FrameSizeMismatch {
                expected: uv_min,
                actual: self.uv.len(),
            });
        }
        Ok(())
    }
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
