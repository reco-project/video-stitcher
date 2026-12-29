//! Object detection trait and input frame variants for raw camera images.

use crate::geometry::CameraIndex;
pub use crate::render::planes::{Nv12Planes, Yuv420pPlanes};
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use reco_interop::cuda::CudaNv12Frame;
pub use reco_interop::format::{YuvColor, YuvMatrix};

/// Borrowed CPU YUV image planes, dimensions, and colour metadata for detection.
#[derive(Clone, Copy)]
pub struct YuvView<'a> {
    /// Image planes in YUV420P or row-strided NV12 layout.
    pub planes: YuvPlanes<'a>,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Authoritative YCbCr matrix, code range, and sample storage.
    pub color: YuvColor,
}

/// Borrowed CPU YUV plane storage.
#[derive(Clone, Copy)]
pub enum YuvPlanes<'a> {
    /// YUV420P: tightly packed Y and separate half-resolution U and V planes.
    Yuv420p(Yuv420pPlanes<'a>),
    /// NV12: row-strided Y and interleaved half-resolution UV planes.
    Nv12(Nv12Planes<'a>),
}

impl<'a> YuvView<'a> {
    /// Construct a tightly packed NV12 view with explicit [`YuvColor`].
    pub const fn packed_nv12(
        width: u32,
        height: u32,
        y: &'a [u8],
        uv: &'a [u8],
        color: YuvColor,
    ) -> Self {
        Self {
            planes: YuvPlanes::Nv12(Nv12Planes::packed(width, y, uv)),
            width,
            height,
            color,
        }
    }

    /// Construct a row-strided NV12 view with explicit [`YuvColor`].
    pub const fn from_nv12(
        width: u32,
        height: u32,
        planes: Nv12Planes<'a>,
        color: YuvColor,
    ) -> Self {
        Self {
            planes: YuvPlanes::Nv12(planes),
            width,
            height,
            color,
        }
    }

    /// Construct a tightly packed YUV420P view with explicit [`YuvColor`].
    pub const fn packed_yuv420p(
        width: u32,
        height: u32,
        y: &'a [u8],
        u: &'a [u8],
        v: &'a [u8],
        color: YuvColor,
    ) -> Self {
        Self {
            planes: YuvPlanes::Yuv420p(Yuv420pPlanes { y, u, v }),
            width,
            height,
            color,
        }
    }

    /// Borrow the full Y (luma) plane buffer.
    pub const fn y_plane(&self) -> &'a [u8] {
        match self.planes {
            YuvPlanes::Yuv420p(p) => p.y,
            YuvPlanes::Nv12(p) => p.y,
        }
    }

    /// Row stride in bytes for the Y (luma) plane.
    pub const fn y_stride(&self) -> usize {
        match self.planes {
            YuvPlanes::Yuv420p(_) => self.width as usize,
            YuvPlanes::Nv12(p) => p.y_stride,
        }
    }

    /// Validate even dimensions, row strides, and minimum slice lengths.
    pub fn validate(&self) -> Result<(), DetectorError> {
        if self.width < 2
            || self.height < 2
            || !self.width.is_multiple_of(2)
            || !self.height.is_multiple_of(2)
        {
            return Err(DetectorError::InferenceFailed(format!(
                "YUV detection requires positive even dimensions, got {}x{}",
                self.width, self.height
            )));
        }
        match self.planes {
            YuvPlanes::Nv12(nv12) => nv12
                .validate((self.width, self.height))
                .map_err(|e| DetectorError::InferenceFailed(e.to_string())),
            YuvPlanes::Yuv420p(p) => {
                let pixels = (self.width as usize)
                    .checked_mul(self.height as usize)
                    .ok_or_else(|| {
                        DetectorError::InferenceFailed("YUV420P frame dimensions overflow".into())
                    })?;
                let chroma = pixels / 4;
                if p.y.len() < pixels || p.u.len() < chroma || p.v.len() < chroma {
                    return Err(DetectorError::InferenceFailed(
                        "YUV420P planes are shorter than their declared dimensions".into(),
                    ));
                }
                Ok(())
            }
        }
    }
}

/// A detected object in normalized `[0, 1]` raw camera coordinates.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Detection {
    /// Source camera index.
    pub camera: CameraIndex,
    /// Model class index (e.g. ball, person).
    pub class_id: u16,
    /// Confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Bounding box center X in normalized image coordinates `[0.0, 1.0]`.
    pub center_x: f32,
    /// Bounding box center Y in normalized image coordinates `[0.0, 1.0]`.
    pub center_y: f32,
    /// Bounding box width in normalized image coordinates `[0.0, 1.0]`.
    pub width: f32,
    /// Bounding box height in normalized image coordinates `[0.0, 1.0]`.
    pub height: f32,
}

/// Reasons a [`Detector::detect`] call can fail.
#[derive(Debug, Clone)]
pub enum DetectorError {
    /// Inference engine failure.
    InferenceFailed(String),
    /// Caller-side deadline elapsed before a result arrived.
    Timeout {
        /// Wait duration before timeout.
        after: std::time::Duration,
    },
    /// The backend does not accept this [`DetectorFrame`] variant.
    UnsupportedFrameKind,
    /// Remote transport / IPC / serialization failure.
    Transport(String),
    /// In-flight detection was cancelled.
    Canceled,
}

impl std::fmt::Display for DetectorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InferenceFailed(m) => write!(f, "inference failed: {m}"),
            Self::Timeout { after } => write!(f, "detector timed out after {after:?}"),
            Self::UnsupportedFrameKind => {
                f.write_str("detector does not support this frame variant")
            }
            Self::Transport(m) => write!(f, "transport error: {m}"),
            Self::Canceled => f.write_str("detection canceled"),
        }
    }
}

impl std::error::Error for DetectorError {}

/// Unified frame input for [`Detector`], distinguishing pixel layout and memory residency.
#[non_exhaustive]
pub enum DetectorFrame<'a> {
    /// CPU-resident YUV420P or row-strided NV12 image planes with colour metadata.
    Yuv(YuvView<'a>),
    /// CUDA device-pointer NV12 frame.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    CudaNv12(CudaNv12Frame),
    /// Pre-processed float32 CHW tensor at model input resolution.
    PreprocessedChw {
        /// Float32 CHW data, `3 * input_size * input_size` elements.
        data: &'a [f32],
        /// Square model input size.
        input_size: u32,
        /// Original source frame width.
        src_width: u32,
        /// Original source frame height.
        src_height: u32,
    },
    /// CPU-resident packed RGBA frame.
    Rgba {
        /// Packed RGBA bytes, `width * height * 4` length.
        data: &'a [u8],
        /// Frame width in pixels.
        width: u32,
        /// Frame height in pixels.
        height: u32,
    },
    /// CUDA device-pointer packed RGBA frame.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "gpu"))]
    CudaRgba {
        /// CUDA device pointer to packed RGBA data.
        ptr: reco_interop::cuda::CUdeviceptr,
        /// Row pitch in bytes.
        pitch: usize,
        /// Frame width in pixels.
        width: u32,
        /// Frame height in pixels.
        height: u32,
    },
    /// Retained Jetson NVMM NV12 image.
    #[cfg(all(target_os = "linux", feature = "gpu"))]
    Nvmm(&'a crate::source::DmaBufFrame),
    /// Metal / VideoToolbox `CVPixelBufferRef`.
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
    Metal {
        /// Opaque CVPixelBuffer pointer from VideoToolbox.
        cv_pixel_buffer: reco_interop::metal::CVPixelBufferRef,
        /// Frame width in pixels.
        width: u32,
        /// Frame height in pixels.
        height: u32,
    },
    /// wgpu NV12/P010 texture views (e.g. D3D11VA/VAAPI staging) with source colour metadata.
    #[cfg(feature = "gpu")]
    WgpuNv12 {
        /// Y plane view (`R8Unorm` / `R16Unorm`, full resolution).
        y_view: &'a wgpu::TextureView,
        /// UV plane view (`Rg8Unorm` / `Rg16Unorm`, half resolution).
        uv_view: &'a wgpu::TextureView,
        /// Frame width in pixels.
        width: u32,
        /// Frame height in pixels.
        height: u32,
        /// Stream rotation (`0` or `180`).
        rotation: i32,
        /// Authoritative YCbCr matrix, code range, and sample storage.
        color: YuvColor,
    },
}

impl DetectorFrame<'_> {
    /// Short variant label for logs and error messages.
    pub fn variant_name(&self) -> &'static str {
        match self {
            Self::Yuv(_) => "Yuv",
            Self::Rgba { .. } => "Rgba",
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::CudaNv12(_) => "CudaNv12",
            #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "gpu"))]
            Self::CudaRgba { .. } => "CudaRgba",
            #[cfg(all(target_os = "linux", feature = "gpu"))]
            Self::Nvmm(_) => "Nvmm",
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
            Self::Metal { .. } => "Metal",
            Self::PreprocessedChw { .. } => "PreprocessedChw",
            #[cfg(feature = "gpu")]
            Self::WgpuNv12 { .. } => "WgpuNv12",
        }
    }
}

/// Object detection over raw camera frames.
pub trait Detector: Send {
    /// Short human-readable backend name (e.g. `"ort-cuda"`, `"ncnn"`).
    fn name(&self) -> &'static str;

    /// Active inference execution provider (e.g. `"TensorRT"`, `"CUDA"`, `"CoreML"`,
    /// `"DirectML"`, `"NCNN (CPU)"`, `"CPU (fallback)"`, or `"CPU"`).
    fn execution_provider(&self) -> &str {
        self.name()
    }

    /// Prefer CUDA NV12 pointers over wgpu textures when the source offers both.
    fn prefers_cuda_nv12(&self) -> bool {
        false
    }

    /// Run detection on `frame`, completing any reads of borrowed GPU inputs before returning.
    fn detect(
        &mut self,
        camera: CameraIndex,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError>;

    /// Optional class-label table mapping `class_id` to model class names.
    fn class_names(&self) -> Option<&[String]> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yuv_view_validates_strided_nv12_without_trailing_row_padding() {
        // 4x4 NV12 with y_stride=8, uv_stride=8, minimal length without trailing padding:
        // y_min = 3 * 8 + 4 = 28, uv_min = 1 * 8 + 4 = 12.
        let y = vec![128u8; 28];
        let uv = vec![128u8; 12];
        let view = YuvView::from_nv12(
            4,
            4,
            Nv12Planes {
                y: &y,
                uv: &uv,
                y_stride: 8,
                uv_stride: 8,
            },
            YuvColor::default(),
        );
        assert!(view.validate().is_ok());

        let short_y = YuvView::from_nv12(
            4,
            4,
            Nv12Planes {
                y: &y[..27],
                uv: &uv,
                y_stride: 8,
                uv_stride: 8,
            },
            YuvColor::default(),
        );
        assert!(short_y.validate().is_err());
    }
}
