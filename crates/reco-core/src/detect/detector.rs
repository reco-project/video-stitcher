//! Object detection trait and input frame variants for raw camera images.

use crate::geometry::CameraIndex;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use reco_interop::cuda::CudaNv12Frame;

/// Borrowed CPU YUV image planes and dimensions for detection.
pub struct YuvView<'a> {
    /// Y (luma) plane, full resolution (`width * height` bytes).
    pub y: &'a [u8],
    /// Chroma planes in source decode layout.
    pub chroma: ChromaPlanes<'a>,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
}

/// Borrowed chroma planes in the source image's layout.
pub enum ChromaPlanes<'a> {
    /// YUV420P: separate half-resolution U and V planes.
    Yuv420p {
        /// U (Cb) plane, `(width/2) * (height/2)` bytes.
        u: &'a [u8],
        /// V (Cr) plane, `(width/2) * (height/2)` bytes.
        v: &'a [u8],
    },
    /// NV12: interleaved UV plane, `width * (height/2)` bytes.
    Nv12 {
        /// Interleaved U,V data.
        uv: &'a [u8],
    },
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
    /// Bounding box width in normalized image coordinates.
    pub width: f32,
    /// Bounding box height in normalized image coordinates.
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
    /// CPU-resident YUV420P or NV12 image planes.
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
    /// wgpu NV12 texture views (e.g. D3D11VA/VAAPI staging).
    #[cfg(feature = "gpu")]
    WgpuNv12 {
        /// Y plane view (`R8Unorm`, full resolution).
        y_view: &'a wgpu::TextureView,
        /// UV plane view (`Rg8Unorm`, half resolution).
        uv_view: &'a wgpu::TextureView,
        /// Frame width in pixels.
        width: u32,
        /// Frame height in pixels.
        height: u32,
        /// Stream rotation (`0` or `180`).
        rotation: i32,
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
