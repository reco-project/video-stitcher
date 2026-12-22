//! Pluggable frame source trait, host/native frame sets, and stream layout descriptors.

use std::sync::Arc;
use thiserror::Error;

/// Errors from frame sources.
#[derive(Debug, Clone, Error)]
pub enum SourceError {
    /// The source failed to open or initialize.
    #[error("source init ({path}): {reason}")]
    Init {
        /// Path or identifier of the source that failed.
        path: String,
        /// Human-readable explanation of the failure.
        reason: String,
    },
    /// A frame could not be read.
    #[error("frame read: {reason}")]
    Read {
        /// Human-readable explanation of the failure.
        reason: String,
    },
    /// The requested input path was rejected during pre-open validation.
    #[error("invalid input path ({path}): {reason}")]
    InvalidPath {
        /// Path the caller supplied.
        path: String,
        /// Structured reason the path was rejected.
        reason: InvalidPathReason,
    },
}

/// Structured reasons a source path can be rejected before opening.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum InvalidPathReason {
    /// Path does not exist on disk.
    #[error("file not found")]
    NotFound,
    /// Path exists but is not a regular file.
    #[error("not a regular file")]
    NotAFile,
    /// File is zero bytes.
    #[error("file is empty")]
    Empty,
    /// Current process cannot read the file.
    #[error("permission denied")]
    PermissionDenied,
}

/// Tightly packed owned YUV420P frame with dimensions and timestamp.
#[derive(Debug, Clone)]
pub struct Yuv420pFrame {
    /// Y (luma) plane, full resolution (`width * height`).
    pub y: Vec<u8>,
    /// U (Cb) plane, half resolution (`(width/2) * (height/2)`).
    pub u: Vec<u8>,
    /// V (Cr) plane, half resolution (`(width/2) * (height/2)`).
    pub v: Vec<u8>,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Presentation timestamp in microseconds (0 if unknown).
    pub timestamp_us: i64,
}

impl Yuv420pFrame {
    /// Validate that plane sizes match the declared dimensions.
    pub fn validate(&self) -> Result<(), String> {
        let exp_y = self.width as usize * self.height as usize;
        let exp_uv = (self.width as usize / 2) * (self.height as usize / 2);
        for (name, actual, expected) in [
            ("Y", self.y.len(), exp_y),
            ("U", self.u.len(), exp_uv),
            ("V", self.v.len(), exp_uv),
        ] {
            if actual != expected {
                return Err(format!(
                    "{name} plane size mismatch: expected {expected}, got {actual}"
                ));
            }
        }
        Ok(())
    }
}

/// Owned tightly packed YUV420P image in decoded pixel coordinates.
#[derive(Debug, Clone)]
pub struct Yuv420pData {
    /// Decoded `(width, height)`, independent of calibration resolution.
    pub size: (u32, u32),
    /// Y (luma) plane, full resolution.
    pub y: Vec<u8>,
    /// U (Cb) plane, half resolution.
    pub u: Vec<u8>,
    /// V (Cr) plane, half resolution.
    pub v: Vec<u8>,
}

impl Yuv420pData {
    /// Borrow as pipeline-ready plane references.
    pub fn as_planes(&self) -> crate::render::planes::Yuv420pPlanes<'_> {
        crate::render::planes::Yuv420pPlanes {
            y: &self.y,
            u: &self.u,
            v: &self.v,
        }
    }
}

/// Caller-owned host NV12 frame backing (e.g., mapped V4L2/DMA/ISP camera buffer).
///
/// Implementations release the underlying capture buffer when dropped.
pub trait Nv12PlaneBuffer: Send + Sync {
    /// Frame dimensions `(width, height)` in pixels.
    fn size(&self) -> (u32, u32);
    /// Luma (Y) plane slice (at least `(height - 1) * y_stride + width` bytes).
    fn y_plane(&self) -> &[u8];
    /// Interleaved chroma (UV) plane slice (at least `(height / 2 - 1) * uv_stride + (width / 2) * 2` bytes).
    fn uv_plane(&self) -> &[u8];
    /// Row stride in bytes for `y_plane` (`>= width`).
    fn y_stride(&self) -> usize {
        self.size().0 as usize
    }
    /// Row stride in bytes for `uv_plane` (`>= (width / 2) * 2`).
    fn uv_stride(&self) -> usize {
        (self.size().0 as usize / 2) * 2
    }
}

enum Nv12Backing {
    Owned { y: Vec<u8>, uv: Vec<u8> },
    External(Box<dyn Nv12PlaneBuffer>),
}

/// Host-resident NV12 plane data with optional row-stride padding.
///
/// Holds either owned plane vectors or a caller-owned [`Nv12PlaneBuffer`] whose
/// `Drop` runs as soon as the last strong [`Arc`] reference is released.
pub struct Nv12Data {
    size: (u32, u32),
    y_stride: usize,
    uv_stride: usize,
    backing: Nv12Backing,
}

impl std::fmt::Debug for Nv12Data {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let backing = match &self.backing {
            Nv12Backing::Owned { .. } => "owned",
            Nv12Backing::External(_) => "external",
        };
        f.debug_struct("Nv12Data")
            .field("size", &self.size)
            .field("y_stride", &self.y_stride)
            .field("uv_stride", &self.uv_stride)
            .field("y_len", &self.y_plane().len())
            .field("uv_len", &self.uv_plane().len())
            .field("backing", &backing)
            .finish()
    }
}

impl Nv12Data {
    /// Construct tightly packed owned NV12 plane data (`y_stride == width`, `uv_stride == (width / 2) * 2`).
    pub fn new(
        size: (u32, u32),
        y: Vec<u8>,
        uv: Vec<u8>,
    ) -> Result<Self, crate::stitch::StitchError> {
        let y_stride = size.0 as usize;
        let uv_stride = (y_stride / 2) * 2;
        Self::with_strides(size, y, y_stride, uv, uv_stride)
    }

    /// Construct owned NV12 plane data with explicit row strides in bytes.
    pub fn with_strides(
        size: (u32, u32),
        y: Vec<u8>,
        y_stride: usize,
        uv: Vec<u8>,
        uv_stride: usize,
    ) -> Result<Self, crate::stitch::StitchError> {
        crate::render::planes::Nv12Planes {
            y: &y,
            uv: &uv,
            y_stride,
            uv_stride,
        }
        .validate(size)?;
        Ok(Self {
            size,
            y_stride,
            uv_stride,
            backing: Nv12Backing::Owned { y, uv },
        })
    }

    /// Wrap a caller-owned [`Nv12PlaneBuffer`] without copying pixels.
    pub fn from_external<B: Nv12PlaneBuffer + 'static>(
        buffer: B,
    ) -> Result<Self, crate::stitch::StitchError> {
        let size = buffer.size();
        let y_stride = buffer.y_stride();
        let uv_stride = buffer.uv_stride();
        crate::render::planes::Nv12Planes {
            y: buffer.y_plane(),
            uv: buffer.uv_plane(),
            y_stride,
            uv_stride,
        }
        .validate(size)?;
        Ok(Self {
            size,
            y_stride,
            uv_stride,
            backing: Nv12Backing::External(Box::new(buffer)),
        })
    }

    /// Decoded `(width, height)` in pixels, independent of calibration resolution.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Luma (Y) plane slice.
    pub fn y_plane(&self) -> &[u8] {
        match &self.backing {
            Nv12Backing::Owned { y, .. } => y,
            Nv12Backing::External(b) => b.y_plane(),
        }
    }

    /// Interleaved chroma (UV) plane slice.
    pub fn uv_plane(&self) -> &[u8] {
        match &self.backing {
            Nv12Backing::Owned { uv, .. } => uv,
            Nv12Backing::External(b) => b.uv_plane(),
        }
    }

    /// Row stride in bytes for `y_plane`.
    pub fn y_stride(&self) -> usize {
        self.y_stride
    }

    /// Row stride in bytes for `uv_plane`.
    pub fn uv_stride(&self) -> usize {
        self.uv_stride
    }

    /// Whether both planes have tightly packed row strides (`y_stride == width`, `uv_stride == (width / 2) * 2`).
    pub fn is_packed(&self) -> bool {
        let w = self.size.0 as usize;
        self.y_stride == w && self.uv_stride == (w / 2) * 2
    }

    /// Borrow mutable tightly packed owned `(y, uv)` slices for in-place pool reuse.
    ///
    /// Returns `None` for external buffers or non-packed row strides.
    pub fn packed_planes_mut(&mut self) -> Option<(&mut [u8], &mut [u8])> {
        if !self.is_packed() {
            return None;
        }
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        let y_len = w * h;
        let uv_len = w * (h / 2);
        match &mut self.backing {
            Nv12Backing::Owned { y, uv } if y.len() == y_len && uv.len() == uv_len => {
                Some((y.as_mut_slice(), uv.as_mut_slice()))
            }
            _ => None,
        }
    }

    /// Borrow as pipeline-ready stride-aware plane references.
    pub fn as_planes(&self) -> crate::render::planes::Nv12Planes<'_> {
        crate::render::planes::Nv12Planes {
            y: self.y_plane(),
            uv: self.uv_plane(),
            y_stride: self.y_stride,
            uv_stride: self.uv_stride,
        }
    }
}

/// Owned tightly packed 10-bit P010 plane data (`Y: w*h`, `UV: w*(h/2)` `u16` samples).
///
/// Samples use MSB-aligned 10-bit codes (`code << 6`), matching hardware P010
/// and `R16Unorm` / `Rg16Unorm` textures.
#[derive(Debug, Clone)]
pub struct P010Data {
    /// Decoded `(width, height)`, independent of calibration resolution.
    pub size: (u32, u32),
    /// Y (luma) plane, full resolution.
    pub y: Vec<u16>,
    /// Interleaved UV (CbCr) plane, half resolution.
    pub uv: Vec<u16>,
}

impl P010Data {
    /// Borrow as pipeline-ready plane references.
    pub fn as_planes(&self) -> crate::render::planes::P010Planes<'_> {
        crate::render::planes::P010Planes {
            y: &self.y,
            uv: &self.uv,
        }
    }
}

#[cfg(all(feature = "gpu", target_os = "windows"))]
pub use reco_interop::d3d11::{D3d11CameraFrame, RetainedD3d11Device};
#[cfg(target_os = "linux")]
pub use reco_interop::dmabuf::{
    DmaBufFrame, DmaBufFrameInfo, DmaBufOrigin, DmaBufPlane, DmaBufTiling,
};

#[cfg(all(test, feature = "gpu", target_os = "linux"))]
pub(crate) fn lifetime_test_dmabuf_frame(owner: impl Send + Sync + 'static) -> DmaBufFrame {
    // SAFETY: synthetic lifetime-only fixture; descriptors are never imported or dereferenced.
    let plane = |offset| DmaBufPlane {
        fd: -1,
        offset,
        pitch: 4,
        object_size: 12,
        tiling: DmaBufTiling::Optimal,
    };
    unsafe {
        DmaBufFrame::new(
            DmaBufFrameInfo {
                width: 4,
                height: 2,
                sample_format: crate::render::color::YuvSampleFormat::Unorm8,
                y: plane(0),
                uv: plane(8),
                origin: DmaBufOrigin::Nvmm {
                    surface_ptr: std::ptr::null_mut(),
                },
            },
            owner,
        )
    }
}

/// Native GPU-resident camera images, one per stream in projection order.
///
/// All cameras in a set share one native interop backend while permitting
/// independent per-camera pixel formats (`Nv12` or `P010`).
#[cfg(any(
    target_os = "linux",
    all(
        feature = "gpu",
        any(target_os = "macos", target_os = "ios", target_os = "windows")
    )
))]
#[non_exhaustive]
pub enum NativeFrameSet {
    /// CUDA/Vulkan NV12 or P010 images, one exclusive lease per camera.
    #[cfg(all(feature = "gpu", target_os = "linux"))]
    Cuda(Vec<reco_interop::cuda_lease::CudaLease>),
    /// Linux DMA-BUF zero-copy NV12/P010 frames (Jetson NVMM or VAAPI DRM_PRIME_2).
    #[cfg(target_os = "linux")]
    DmaBuf(Vec<DmaBufFrame>),
    /// Apple zero-copy retained CVPixelBuffers imported as Metal textures.
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
    Metal(Vec<reco_interop::metal::RetainedCVPixelBuffer>),
    /// Windows D3D11VA zero-copy GPU frames staged into shared NV12/P010 textures.
    #[cfg(all(feature = "gpu", target_os = "windows"))]
    D3d11(Vec<D3d11CameraFrame>),
}

#[cfg(any(
    target_os = "linux",
    all(
        feature = "gpu",
        any(target_os = "macos", target_os = "ios", target_os = "windows")
    )
))]
impl NativeFrameSet {
    /// Number of camera images in this native set.
    pub fn len(&self) -> usize {
        match self {
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            Self::Cuda(v) => v.len(),
            #[cfg(target_os = "linux")]
            Self::DmaBuf(v) => v.len(),
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
            Self::Metal(v) => v.len(),
            #[cfg(all(feature = "gpu", target_os = "windows"))]
            Self::D3d11(v) => v.len(),
        }
    }

    /// Whether this native set contains no camera images.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn validate(
        &self,
        sizes: &[(u32, u32)],
        #[cfg(feature = "gpu")] gpu_pixel_formats: Option<
            &[crate::render::renderer::GpuPixelFormat],
        >,
    ) -> Result<usize, String> {
        let _ = sizes;
        #[cfg(feature = "gpu")]
        let _ = gpu_pixel_formats;
        match self {
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            Self::Cuda(images) => {
                for (cam, img) in images.iter().enumerate() {
                    let (y, _) = img.textures();
                    if sizes.get(cam) != Some(&(y.width(), y.height()))
                        || gpu_pixel_formats
                            .is_some_and(|fmts| fmts.get(cam) != Some(&img.pixel_format()))
                    {
                        return Err("CUDA image layout does not match the configured source".into());
                    }
                }
                Ok(images.len())
            }
            #[cfg(target_os = "linux")]
            Self::DmaBuf(images) => {
                for (cam, img) in images.iter().enumerate() {
                    let info = img.info();
                    if sizes.get(cam) != Some(&(info.width, info.height)) {
                        return Err("DMA-BUF image dimensions changed".into());
                    }
                    #[cfg(feature = "gpu")]
                    if gpu_pixel_formats.is_some_and(|fmts| {
                        fmts.get(cam).map(|f| f.sample_format()) != Some(info.sample_format)
                    }) {
                        return Err(
                            "DMA-BUF sample format does not match the configured source".into()
                        );
                    }
                }
                Ok(images.len())
            }
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
            Self::Metal(images) => {
                for (cam, img) in images.iter().enumerate() {
                    if sizes.get(cam) != Some(&(img.width(), img.height())) {
                        return Err("Metal image dimensions changed".into());
                    }
                    if let Some(fmts) = gpu_pixel_formats {
                        let (pixel_format, _) = img.video_layout().map_err(|e| e.to_string())?;
                        if fmts.get(cam) != Some(&pixel_format) {
                            return Err(
                                "Metal pixel format does not match the configured source".into()
                            );
                        }
                    }
                }
                Ok(images.len())
            }
            #[cfg(all(feature = "gpu", target_os = "windows"))]
            Self::D3d11(images) => Ok(images.len()),
        }
    }

    pub(crate) fn retained_image_bytes(&self) -> Result<usize, String> {
        match self {
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
            Self::Metal(frames) => {
                let mut specs = Vec::with_capacity(frames.len());
                for frame in frames {
                    let (format, _) = frame.video_layout().map_err(|e| e.to_string())?;
                    specs.push((
                        frame.width(),
                        frame.height(),
                        format.bytes_per_sample(),
                        frame.data_size(),
                    ));
                }
                metal_retained_image_bytes(&specs)
            }
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            Self::Cuda(_) => Ok(0),
            #[cfg(target_os = "linux")]
            Self::DmaBuf(_) => Ok(0),
            #[cfg(all(feature = "gpu", target_os = "windows"))]
            Self::D3d11(_) => Ok(0),
        }
    }
}

#[cfg(any(
    all(feature = "gpu", any(target_os = "macos", target_os = "ios")),
    test
))]
pub(crate) fn metal_retained_image_bytes(
    frames: &[(u32, u32, usize, usize)],
) -> Result<usize, String> {
    frames
        .iter()
        .try_fold(0usize, |total, &(w, h, bps, data_size)| {
            if data_size == 0 {
                return Err("retained Metal image byte size unavailable".into());
            }
            let logical = crate::lookahead::image_bytes(&[(w, h)], bps)?;
            total
                .checked_add(logical)
                .ok_or_else(|| "retained image byte size overflow".into())
        })
}

/// One image per physical stream in projection order.
#[non_exhaustive]
pub enum FrameSet {
    /// Shared CPU-resident YUV420P images (3 planes per stream).
    Yuv420p(Vec<Arc<Yuv420pData>>),
    /// Shared CPU-resident NV12 images (2 planes per stream).
    Nv12(Vec<Arc<Nv12Data>>),
    /// Shared CPU-resident 10-bit P010 images (2 MSB-aligned `u16` planes per stream).
    P010(Vec<Arc<P010Data>>),
    /// Native GPU-resident camera images (CUDA/Vulkan, DMA-BUF/NVMM, Metal, or D3D11VA).
    #[cfg(any(
        target_os = "linux",
        all(
            feature = "gpu",
            any(target_os = "macos", target_os = "ios", target_os = "windows")
        )
    ))]
    Native(NativeFrameSet),
}

impl FrameSet {
    pub(crate) fn is_host(&self) -> bool {
        match self {
            Self::Yuv420p(_) | Self::Nv12(_) | Self::P010(_) => true,
            #[cfg(any(
                target_os = "linux",
                all(
                    feature = "gpu",
                    any(target_os = "macos", target_os = "ios", target_os = "windows")
                )
            ))]
            Self::Native(_) => false,
        }
    }

    pub(crate) fn validate_host_images(&self, sizes: &[(u32, u32)]) -> Result<(), String> {
        let check =
            |cam: usize, size: (u32, u32), lens: &[usize], exp: &[usize]| -> Result<(), String> {
                (sizes.get(cam) == Some(&size) && lens == exp)
                    .then_some(())
                    .ok_or_else(|| {
                        format!(
                            "camera {cam} image layout does not match its configured dimensions"
                        )
                    })
            };
        let count = match self {
            Self::Yuv420p(images) => {
                for (cam, img) in images.iter().enumerate() {
                    let px = (img.size.0 as usize)
                        .checked_mul(img.size.1 as usize)
                        .ok_or("image size overflow")?;
                    check(
                        cam,
                        img.size,
                        &[img.y.len(), img.u.len(), img.v.len()],
                        &[px, px / 4, px / 4],
                    )?;
                }
                images.len()
            }
            Self::Nv12(images) => {
                for (cam, img) in images.iter().enumerate() {
                    if sizes.get(cam) != Some(&img.size()) {
                        return Err(format!(
                            "camera {cam} image layout does not match its configured dimensions"
                        ));
                    }
                    img.as_planes()
                        .validate(img.size())
                        .map_err(|e| format!("camera {cam} invalid NV12 layout: {e}"))?;
                }
                images.len()
            }
            Self::P010(images) => {
                for (cam, img) in images.iter().enumerate() {
                    let px = (img.size.0 as usize)
                        .checked_mul(img.size.1 as usize)
                        .ok_or("image size overflow")?;
                    check(cam, img.size, &[img.y.len(), img.uv.len()], &[px, px / 2])?;
                }
                images.len()
            }
            #[cfg(any(
                target_os = "linux",
                all(
                    feature = "gpu",
                    any(target_os = "macos", target_os = "ios", target_os = "windows")
                )
            ))]
            Self::Native(_) => return Ok(()),
        };
        if count != sizes.len() {
            return Err(format!(
                "expected {} camera(s) but {count} frame(s) were supplied",
                sizes.len()
            ));
        }
        Ok(())
    }

    pub(crate) fn retained_image_bytes(&self) -> Result<usize, String> {
        let sum = |total: usize, b: usize| total.checked_add(b);
        match self {
            Self::Yuv420p(frames) => frames
                .iter()
                .flat_map(|f| [f.y.len(), f.u.len(), f.v.len()])
                .try_fold(0, sum)
                .ok_or_else(|| "retained image byte size overflow".into()),
            Self::Nv12(frames) => frames
                .iter()
                .flat_map(|f| [f.y_plane().len(), f.uv_plane().len()])
                .try_fold(0, sum)
                .ok_or_else(|| "retained image byte size overflow".into()),
            Self::P010(frames) => frames
                .iter()
                .flat_map(|f| [f.y.len(), f.uv.len()])
                .try_fold(0usize, |total, samples| {
                    samples
                        .checked_mul(std::mem::size_of::<u16>())
                        .and_then(|bytes| total.checked_add(bytes))
                })
                .ok_or_else(|| "retained image byte size overflow".into()),
            #[cfg(any(
                target_os = "linux",
                all(
                    feature = "gpu",
                    any(target_os = "macos", target_os = "ios", target_os = "windows")
                )
            ))]
            Self::Native(native) => native.retained_image_bytes(),
        }
    }
}

/// Result of reading one frame during a pixel-optional analysis pass.
pub enum AnalysisFrame {
    /// Full decoded frame delivered for detection.
    Frame(SourceFrame),
    /// Frame was advanced on the source timeline without staging, exporting,
    /// or converting pixels (preserving exact reference-picture decode state).
    Skipped {
        /// Optional presentation time in microseconds.
        pts_us: Option<i64>,
        /// Optional capture timing.
        capture: Option<CaptureTiming>,
    },
}

/// Source images paired with optional presentation and capture timestamps.
pub struct SourceFrame {
    /// Shared host images or retained native handles.
    pub images: FrameSet,
    /// Presentation time in microseconds, or `None` for fixed-rate cadence.
    pub pts_us: Option<i64>,
    /// Capture identity and source-clock assessment, or `None` when unavailable.
    pub capture: Option<CaptureTiming>,
}

impl SourceFrame {
    /// Deliver images at the consumer's configured fixed frame rate.
    pub fn untimed(images: FrameSet) -> Self {
        Self {
            images,
            pts_us: None,
            capture: None,
        }
    }
}

/// Per-camera capture identity and age on one source clock, independent of output PTS.
#[derive(Clone, Debug)]
pub struct CaptureTiming {
    /// Original capture times, one per physical input stream.
    pub times_us: Vec<i64>,
    /// Source-clock instant at which capture ages are assessed.
    pub at_us: i64,
    /// Maximum permitted image age (`None` = unbounded).
    pub max_age_us: Option<u64>,
}

impl CaptureTiming {
    pub(crate) fn validate(&self, cameras: usize) -> Result<(), String> {
        if self.at_us < 0
            || self.times_us.len() != cameras
            || self.times_us.iter().any(|&t| {
                t < 0
                    || t > self.at_us
                    || self
                        .max_age_us
                        .is_some_and(|age| (self.at_us - t) as u64 > age)
            })
        {
            return Err("capture timing must cover all cameras with nonnegative times no later than assessment and within the declared age limit".into());
        }
        Ok(())
    }
}

/// Sub-rectangle inside a physical video stream (in displayed stream pixels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRect {
    /// Even-aligned tile `[x, y, width, height]` in displayed stream pixels.
    pub tile: [u32; 4],
    /// Active image `[x, y, width, height]` inside `tile`.
    pub content: [u32; 4],
}

impl TileRect {
    /// Construct a gutter-free tile rectangle where `content == tile`.
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        let r = [x, y, width, height];
        Self {
            tile: r,
            content: r,
        }
    }

    /// Validate alignment, nesting, and containment within `stream_size`.
    pub fn validate(&self, stream_size: (u32, u32), subsampled: bool) -> Result<(), String> {
        let ([tx, ty, tw, th], [cx, cy, cw, ch]) = (self.tile, self.content);
        if tw == 0 || th == 0 || cw == 0 || ch == 0 {
            return Err("tile and content dimensions must be non-zero".into());
        }
        if subsampled && self.tile.iter().any(|v| !v.is_multiple_of(2)) {
            return Err(format!(
                "subsampled tile {:?} must be even-aligned for 4:2:0 chroma",
                self.tile
            ));
        }
        if cx < tx
            || cy < ty
            || u64::from(cx) + u64::from(cw) > u64::from(tx) + u64::from(tw)
            || u64::from(cy) + u64::from(ch) > u64::from(ty) + u64::from(th)
        {
            return Err(format!(
                "content {:?} falls outside tile {:?}",
                self.content, self.tile
            ));
        }
        let (sw, sh) = stream_size;
        if u64::from(tx) + u64::from(tw) > u64::from(sw)
            || u64::from(ty) + u64::from(th) > u64::from(sh)
        {
            return Err(format!(
                "tile {:?} exceeds stream dimensions {sw}x{sh}",
                self.tile
            ));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn uv_clamp_f64(&self, disp_size: (u32, u32)) -> [f64; 4] {
        let (sw, sh) = (f64::from(disp_size.0.max(1)), f64::from(disp_size.1.max(1)));
        let [cx, cy, cw, ch] = self.content;
        let (ix, iy) = (
            1.0_f64.min(0.5 * f64::from(cw)),
            1.0_f64.min(0.5 * f64::from(ch)),
        );
        let (u0, v0) = ((f64::from(cx) + ix) / sw, (f64::from(cy) + iy) / sh);
        [
            u0,
            v0,
            ((f64::from(cx) + f64::from(cw) - ix) / sw).max(u0),
            ((f64::from(cy) + f64::from(ch) - iy) / sh).max(v0),
        ]
    }

    #[inline]
    pub(crate) fn map_uv(&self, u: f64, v: f64, disp_size: (u32, u32)) -> [f64; 2] {
        let (sw, sh) = (f64::from(disp_size.0.max(1)), f64::from(disp_size.1.max(1)));
        let [cx, cy, cw, ch] = self.content;
        let [u0, v0, u1, v1] = self.uv_clamp_f64(disp_size);
        [
            ((f64::from(cx) + u * f64::from(cw)) / sw).clamp(u0, u1),
            ((f64::from(cy) + v * f64::from(ch)) / sh).clamp(v0, v1),
        ]
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_uv_transform(&self, disp_size: (u32, u32)) -> ([f32; 4], [f32; 4]) {
        let (sw, sh) = (f64::from(disp_size.0.max(1)), f64::from(disp_size.1.max(1)));
        let [cx, cy, cw, ch] = self.content;
        let scale_off = [
            (f64::from(cw) / sw) as f32,
            (f64::from(ch) / sh) as f32,
            (f64::from(cx) / sw) as f32,
            (f64::from(cy) / sh) as f32,
        ];
        let [u0, v0, u1, v1] = self.uv_clamp_f64(disp_size);
        (scale_off, [u0 as f32, v0 as f32, u1 as f32, v1 as f32])
    }
}

/// Maps one logical calibration camera `i` to a physical stream and optional sub-rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CameraBinding {
    /// Physical stream index inside [`FrameSet`].
    pub stream: usize,
    /// Optional tile rectangle in displayed stream pixels (`None` = full stream).
    pub rect: Option<TileRect>,
}

impl CameraBinding {
    #[inline]
    pub(crate) fn uv_clamp_f64(&self, disp_size: (u32, u32)) -> [f64; 4] {
        self.rect
            .map_or([0.0, 0.0, 1.0, 1.0], |r| r.uv_clamp_f64(disp_size))
    }

    #[inline]
    pub(crate) fn uv_scale_f64(&self, disp_size: (u32, u32)) -> (f64, f64) {
        self.rect.map_or((1.0, 1.0), |r| {
            (
                f64::from(r.content[2]) / f64::from(disp_size.0.max(1)),
                f64::from(r.content[3]) / f64::from(disp_size.1.max(1)),
            )
        })
    }

    #[inline]
    pub(crate) fn map_uv(&self, u: f64, v: f64, disp_size: (u32, u32)) -> [f64; 2] {
        self.rect.map_or([u, v], |r| r.map_uv(u, v, disp_size))
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_uv_transform(&self, disp_size: (u32, u32)) -> ([f32; 4], [f32; 4]) {
        self.rect
            .map_or(([1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]), |r| {
                r.gpu_uv_transform(disp_size)
            })
    }
}

/// Physical-stream-to-logical-camera sampling layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamLayout {
    /// Physical decoded `(width, height)` for each stream in [`FrameSet`] order.
    pub stream_sizes: Vec<(u32, u32)>,
    /// One binding per logical camera in projection order.
    pub cameras: Vec<CameraBinding>,
}

impl StreamLayout {
    /// Default 1:1 unstacked layout (`S == N`, each camera owns its full stream).
    pub fn separate(stream_sizes: Vec<(u32, u32)>) -> Self {
        let cameras = (0..stream_sizes.len())
            .map(|stream| CameraBinding { stream, rect: None })
            .collect();
        Self {
            stream_sizes,
            cameras,
        }
    }

    /// Single-stream row-major stacked grid layout (`S == 1`, `cameras <= rows * cols`).
    pub fn stacked_grid(
        tile_w: u32,
        tile_h: u32,
        rows: u32,
        cols: u32,
        camera_count: usize,
    ) -> Result<Self, String> {
        if tile_w == 0 || tile_h == 0 {
            return Err(format!(
                "stacked_grid tile dimensions must be non-zero, got {tile_w}x{tile_h}"
            ));
        }
        let capacity = rows.checked_mul(cols).ok_or("grid dimensions overflow")? as usize;
        if camera_count == 0 || camera_count > capacity {
            return Err(format!(
                "stacked_grid camera_count {camera_count} out of range 1..={capacity}"
            ));
        }
        let packed_w = tile_w
            .checked_mul(cols)
            .ok_or("stacked_grid packed width overflow")?;
        let packed_h = tile_h
            .checked_mul(rows)
            .ok_or("stacked_grid packed height overflow")?;
        let cameras = (0..camera_count)
            .map(|idx| CameraBinding {
                stream: 0,
                rect: Some(TileRect::new(
                    (idx as u32 % cols) * tile_w,
                    (idx as u32 / cols) * tile_h,
                    tile_w,
                    tile_h,
                )),
            })
            .collect();
        Ok(Self {
            stream_sizes: vec![(packed_w, packed_h)],
            cameras,
        })
    }

    /// Number of physical streams delivered per [`FrameSet`].
    pub fn stream_count(&self) -> usize {
        self.stream_sizes.len()
    }

    /// Number of logical cameras sampled from those streams.
    pub fn camera_count(&self) -> usize {
        self.cameras.len()
    }

    /// Whether the layout deviates from a 1:1 identity separate-stream mapping.
    pub fn is_packed(&self) -> bool {
        self.stream_sizes.len() != self.cameras.len()
            || self
                .cameras
                .iter()
                .enumerate()
                .any(|(cam, b)| b.stream != cam || b.rect.is_some())
    }

    /// Physical stream index bound to logical camera `cam` (clamped if out of range).
    pub fn camera_stream(&self, cam: usize) -> usize {
        self.cameras
            .get(cam)
            .map_or(cam, |b| b.stream)
            .min(self.stream_sizes.len().saturating_sub(1))
    }

    /// Validate stream dimensions, camera count, stream indices, and tile bounds.
    pub fn validate(&self, expected_cameras: usize, subsampled: bool) -> Result<(), String> {
        if self.cameras.len() != expected_cameras || expected_cameras == 0 {
            return Err(format!(
                "expected {expected_cameras} camera binding(s), got {}",
                self.cameras.len()
            ));
        }
        if self.stream_sizes.is_empty() {
            return Err("stream layout must declare at least one physical stream".into());
        }
        for &(w, h) in &self.stream_sizes {
            if w == 0
                || h == 0
                || (subsampled && (!w.is_multiple_of(2) || !h.is_multiple_of(2)))
                || w > crate::calibration::MAX_DIM
                || h > crate::calibration::MAX_DIM
            {
                return Err(format!(
                    "invalid stream dimensions {w}x{h} (subsampled={subsampled})"
                ));
            }
        }
        let mut used = vec![false; self.stream_sizes.len()];
        for (cam, b) in self.cameras.iter().enumerate() {
            let Some(&sz) = self.stream_sizes.get(b.stream) else {
                return Err(format!(
                    "camera {cam} references out-of-range stream {}",
                    b.stream
                ));
            };
            used[b.stream] = true;
            if let Some(rect) = b.rect {
                rect.validate(sz, subsampled)
                    .map_err(|e| format!("camera {cam} {e}"))?;
            }
        }
        if let Some((unused, _)) = used.iter().enumerate().find(|(_, u)| !**u) {
            return Err(format!(
                "physical stream {unused} is not referenced by any camera binding"
            ));
        }
        Ok(())
    }
}

impl From<Vec<(u32, u32)>> for StreamLayout {
    fn from(stream_sizes: Vec<(u32, u32)>) -> Self {
        Self::separate(stream_sizes)
    }
}

/// Metadata about a frame source.
#[derive(Debug, Clone)]
pub struct SourceInfo {
    /// Physical-stream-to-logical-camera sampling layout.
    pub layout: StreamLayout,
    /// Frames per second, or zero if unknown.
    pub fps: f64,
    /// Exact frame rate as `(num, den)` when known (e.g. `(30000, 1001)`).
    pub fps_rational: Option<(i32, i32)>,
    /// Estimated total frame sets after alignment (`None` for live/unknown).
    pub total_frames: Option<u64>,
}

impl SourceInfo {
    /// Physical stream dimensions `(width, height)` delivered per [`FrameSet`].
    pub fn stream_sizes(&self) -> &[(u32, u32)] {
        &self.layout.stream_sizes
    }
    /// Number of physical streams delivered per [`FrameSet`].
    pub fn stream_count(&self) -> usize {
        self.layout.stream_count()
    }
    /// Number of logical cameras represented by this source.
    pub fn camera_count(&self) -> usize {
        self.layout.camera_count()
    }
}

/// Re-export upstream decode statistics alongside [`FrameSource::upstream_stats`].
pub use crate::telemetry::UpstreamDecodeStats;

/// Pluggable frame source delivering per-instant [`FrameSet`]s.
pub trait FrameSource: Send {
    /// Source metadata (layout, frame rate, estimated total frames).
    fn info(&self) -> SourceInfo;

    /// Blocking read for the next frame set, or `None` on end-of-stream.
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError>;

    /// Non-blocking poll for the next frame (`Ok(None)` = not ready yet).
    fn try_next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        Err(SourceError::Read {
            reason: "this source does not support non-blocking frame polling".into(),
        })
    }

    /// Whether this source delivers GPU-resident (`FrameSet::Native`) frames.
    fn is_gpu_resident(&self) -> bool {
        false
    }

    /// Whether this source delivers frames against a live real-time clock.
    fn is_live(&self) -> bool {
        false
    }

    /// Plane layout used to configure the GPU renderer before reading images.
    #[cfg(feature = "gpu")]
    fn input_format(&self) -> crate::render::renderer::InputFormat {
        if self.is_gpu_resident() {
            crate::render::renderer::InputFormat::Nv12
        } else if self.sample_format() == crate::render::color::YuvSampleFormat::P010 {
            crate::render::renderer::InputFormat::P010
        } else {
            crate::render::renderer::InputFormat::Yuv420p
        }
    }

    /// Per-stream GPU pixel formats for GPU-resident sources (`Nv12` or `P010`), in stream order.
    #[cfg(feature = "gpu")]
    fn gpu_pixel_formats(&self) -> Vec<crate::render::renderer::GpuPixelFormat> {
        vec![crate::render::renderer::GpuPixelFormat::Nv12; self.info().stream_count()]
    }

    /// Sample storage format delivered by homogeneous sources (`Unorm8` or `P010`).
    ///
    /// For GPU-resident sources with mixed per-stream formats, per-camera sampling
    /// derives from `gpu_pixel_formats` and the imported texture formats;
    /// this returns `P010` only when every stream is `P010`.
    fn sample_format(&self) -> crate::render::color::YuvSampleFormat {
        #[cfg(feature = "gpu")]
        if self.is_gpu_resident() {
            let formats = self.gpu_pixel_formats();
            if !formats.is_empty()
                && formats
                    .iter()
                    .all(|&f| f == crate::render::renderer::GpuPixelFormat::P010)
            {
                return crate::render::color::YuvSampleFormat::P010;
            }
        }
        crate::render::color::YuvSampleFormat::Unorm8
    }

    /// Whether the source uses full-range YUV (0-255) rather than limited (16-235).
    fn is_full_range(&self) -> bool {
        false
    }

    /// YCbCr matrix of the delivered source planes (defaults to BT.709).
    fn yuv_matrix(&self) -> crate::render::color::YuvMatrix {
        crate::render::color::YuvMatrix::Bt709
    }

    /// Matrix, range, sample storage, and colourimetry of frames supplied by this source.
    fn yuv_color(&self) -> crate::render::color::YuvColor {
        crate::render::color::YuvColor {
            full_range: self.is_full_range(),
            samples: self.sample_format(),
            matrix: self.yuv_matrix(),
            ..Default::default()
        }
    }

    /// Per-stream clockwise camera rotation from stream metadata (0, 90, 180, 270 degrees).
    fn camera_rotations(&self) -> Vec<i32> {
        vec![0; self.info().stream_count()]
    }

    /// Seek to a specific frame number (unsupported for live sources).
    fn seek(&mut self, _frame: u64) -> Result<(), SourceError> {
        Err(SourceError::Read {
            reason: "seek not supported by this source".into(),
        })
    }

    /// Position deterministically at an exact aligned frame ordinal for multi-pass processing.
    ///
    /// Defaults to [`Self::seek`]; sources whose normal seek may land approximately on
    /// non-indexed or VFR containers override this to require exact ordinal positioning.
    fn seek_exact(&mut self, frame: u64) -> Result<(), SourceError> {
        self.seek(frame)
    }

    /// Current 0-based aligned frame cursor if this source supports deterministic
    /// rewinding via [`Self::seek_exact`] for multi-pass processing (`None` for live,
    /// non-seekable, or one-shot sources).
    fn seek_position(&self) -> Option<u64> {
        None
    }

    /// Estimated total number of frame sets, if known.
    fn total_frames(&self) -> Option<u64> {
        None
    }

    /// Whether the source has reached final end-of-stream.
    fn is_exhausted(&self) -> bool {
        false
    }

    /// Optional retained D3D11 decode device backing D3D11VA frames so lookahead staging
    /// textures can be allocated eagerly during [`crate::Session::prepare_lookahead`].
    #[cfg(all(feature = "gpu", target_os = "windows"))]
    fn d3d11_device(&self) -> Option<RetainedD3d11Device> {
        None
    }

    /// Begin data flow after probing metadata and initializing GPU resources.
    fn start_decoding(&mut self) {}

    /// Duration spent in synchronous source-side replay recording during the most recent
    /// `next_frame` or `try_next_frame` call, resetting the stored value to [`std::time::Duration::ZERO`].
    fn take_last_replay_duration(&mut self) -> std::time::Duration {
        std::time::Duration::ZERO
    }

    /// Optional cumulative upstream decode, hardware transfer, and host conversion counters.
    fn upstream_stats(&self) -> Option<UpstreamDecodeStats> {
        None
    }

    /// Estimated GPU/unified memory (bytes) required by this source's own active
    /// decoder surfaces and staging pools when streaming starts.
    ///
    /// Subtracted from driver-reported VRAM headroom during lookahead admission
    /// so in-memory pools do not overcommit GPU memory ahead of decoder startup.
    fn estimated_decoder_memory_bytes(&self) -> usize {
        0
    }

    /// Estimated combined GPU/unified memory (bytes) required by concurrent
    /// analysis and render decoders when [`Self::enable_packet_ring`] is active.
    ///
    /// Defaults to `2 * estimated_decoder_memory_bytes()`. Sources whose
    /// synchronous packet-ring decoders allocate fewer queued hardware surfaces
    /// than buffered streaming decoders override this to match their actual pool.
    fn estimated_packet_ring_decoder_memory_bytes(&self) -> usize {
        self.estimated_decoder_memory_bytes().saturating_mul(2)
    }

    /// Configure an optional pixel-delivery cadence for analysis passes.
    ///
    /// When `stride > 1`, implementations that decode sequentially may deliver
    /// pixels only when `(frame_ordinal - start_ordinal) % stride == 0` after the
    /// next seek or start, emitting [`AnalysisFrame::Skipped`] for intermediate
    /// frames while still decoding reference pictures normally. `stride <= 1`
    /// restores full pixel delivery.
    fn set_analysis_stride(&mut self, _stride: usize) {}

    /// Read the next frame during a pixel-optional analysis pass.
    ///
    /// Defaults to [`Self::next_frame`] wrapped in [`AnalysisFrame::Frame`].
    fn next_analysis_frame(&mut self) -> Result<Option<AnalysisFrame>, SourceError> {
        Ok(self.next_frame()?.map(AnalysisFrame::Frame))
    }

    /// Whether this source supports single-pass dual-cursor compressed packet-ring
    /// lookahead via [`Self::enable_packet_ring`].
    fn supports_packet_ring(&self) -> bool {
        false
    }

    /// Activate single-pass dual-cursor compressed packet-ring mode capped at
    /// `max_compressed_bytes`. Once enabled, [`Self::next_analysis_frame`] advances
    /// the leading analysis cursor while [`Self::next_frame`] advances the delayed
    /// render cursor from the same packet ring without rewinding.
    fn enable_packet_ring(&mut self, _max_compressed_bytes: usize) -> Result<(), SourceError> {
        Err(SourceError::Read {
            reason: "compressed packet-ring lookahead is not supported by this source".into(),
        })
    }

    /// Tear down any active compressed packet-ring state and release its decoders.
    fn disable_packet_ring(&mut self) {}

    /// Whether an active compressed packet ring has reached its byte budget while
    /// buffered frames remain for the delayed render cursor to drain.
    fn packet_ring_budget_full(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_polling_never_calls_blocking_read() {
        struct S;
        impl FrameSource for S {
            fn info(&self) -> SourceInfo {
                panic!("must not query metadata")
            }
            fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
                panic!("must not block")
            }
        }
        assert!(S.try_next_frame().is_err());
    }

    #[test]
    fn stream_layout_stacked_grid_validates_and_clamps_uvs() {
        let layout = StreamLayout::stacked_grid(1920, 1080, 2, 1, 2).unwrap();
        assert_eq!(
            (
                layout.stream_count(),
                layout.camera_count(),
                layout.is_packed()
            ),
            (1, 2, true)
        );
        assert_eq!(layout.stream_sizes, vec![(1920, 2160)]);
        assert!(layout.validate(2, true).is_ok() && layout.validate(1, true).is_err());
        assert!(layout.cameras[0].map_uv(0.5, 0.5, (1920, 2160))[1] < 0.5);
        assert!(layout.cameras[1].map_uv(0.5, 0.5, (1920, 2160))[1] > 0.5);
        assert!(
            StreamLayout::stacked_grid(0, 1080, 2, 1, 2).is_err()
                && StreamLayout::stacked_grid(1920, 0, 2, 1, 2).is_err()
        );
        let swapped = StreamLayout {
            stream_sizes: vec![(64, 64); 2],
            cameras: vec![
                CameraBinding {
                    stream: 1,
                    rect: None,
                },
                CameraBinding {
                    stream: 0,
                    rect: None,
                },
            ],
        };
        assert!(swapped.is_packed());
        let tiny = TileRect {
            tile: [0, 0, 2, 2],
            content: [1, 1, 1, 1],
        };
        assert!(tiny.validate((4, 4), true).is_ok());
        assert!((tiny.map_uv(0.0, 0.0, (4, 4))[0] - 1.5 / 4.0).abs() < 1e-12);
        assert!((tiny.map_uv(1.0, 1.0, (4, 4))[0] - 1.5 / 4.0).abs() < 1e-12);
        #[cfg(feature = "gpu")]
        {
            let (_, c) = tiny.gpu_uv_transform((4, 4));
            assert!((c[0] - 1.5 / 4.0).abs() < 1e-6 && (c[2] - 1.5 / 4.0).abs() < 1e-6);
        }
        assert!(
            StreamLayout {
                stream_sizes: vec![(64, 64)],
                cameras: vec![
                    CameraBinding {
                        stream: 0,
                        rect: None
                    },
                    CameraBinding {
                        stream: 1,
                        rect: None
                    }
                ],
            }
            .validate(2, true)
            .is_err()
        );
        assert!(
            StreamLayout {
                stream_sizes: vec![(64, 64); 2],
                cameras: vec![CameraBinding {
                    stream: 0,
                    rect: None
                }],
            }
            .validate(1, true)
            .is_err()
        );
    }

    #[test]
    fn metal_retained_image_bytes_matches_preflight_despite_iosurface_padding() {
        let sizes = [(1920, 1080), (1920, 1080)];
        for bps in [1usize, 2usize] {
            let preflight = crate::lookahead::image_bytes(&sizes, bps).unwrap();
            // Simulate Apple Silicon IOSurface 256-byte row-stride and 16 KiB page padding.
            let padded_surface = (preflight / 2) + 65_536;
            let specs = [
                (1920, 1080, bps, padded_surface),
                (1920, 1080, bps, padded_surface),
            ];
            assert_eq!(metal_retained_image_bytes(&specs).unwrap(), preflight);
        }
        assert!(metal_retained_image_bytes(&[(1920, 1080, 1, 0)]).is_err());
    }

    struct TrackedExternalNv12 {
        size: (u32, u32),
        y: Vec<u8>,
        uv: Vec<u8>,
        y_stride: usize,
        uv_stride: usize,
        dropped: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Drop for TrackedExternalNv12 {
        fn drop(&mut self) {
            self.dropped
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    impl Nv12PlaneBuffer for TrackedExternalNv12 {
        fn size(&self) -> (u32, u32) {
            self.size
        }
        fn y_plane(&self) -> &[u8] {
            &self.y
        }
        fn uv_plane(&self) -> &[u8] {
            &self.uv
        }
        fn y_stride(&self) -> usize {
            self.y_stride
        }
        fn uv_stride(&self) -> usize {
            self.uv_stride
        }
    }

    #[test]
    fn nv12_plane_buffer_drop_fires_immediately_even_with_live_weak_ref() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let dropped = Arc::new(AtomicBool::new(false));
        let buf = TrackedExternalNv12 {
            size: (16, 8),
            y: vec![0x42; 7 * 64 + 16],
            uv: vec![0x80; 3 * 64 + 16],
            y_stride: 64,
            uv_stride: 64,
            dropped: Arc::clone(&dropped),
        };
        let mut data = Nv12Data::from_external(buf).unwrap();
        assert_eq!(data.size(), (16, 8));
        assert_eq!((data.y_stride(), data.uv_stride()), (64, 64));
        assert!(!data.is_packed());
        assert!(data.packed_planes_mut().is_none());
        let dbg = format!("{data:?}");
        assert!(dbg.contains("external") && dbg.contains("y_stride: 64") && dbg.len() < 200);

        let arc = Arc::new(data);
        let weak = Arc::downgrade(&arc);
        let frame = FrameSet::Nv12(vec![arc]);
        assert!(!dropped.load(Ordering::Acquire));

        drop(frame);
        // Box<dyn Nv12PlaneBuffer> must drop as soon as the last strong Arc drops,
        // even while a Weak<Nv12Data> upload-cache token remains alive.
        assert!(dropped.load(Ordering::Acquire));
        assert!(weak.upgrade().is_none());
        drop(weak);

        // Packed owned Nv12Data supports in-place reuse; strided owned does not.
        let mut packed = Nv12Data::new((8, 4), vec![1; 32], vec![2; 16]).unwrap();
        assert!(packed.is_packed() && packed.packed_planes_mut().is_some());
        let mut strided =
            Nv12Data::with_strides((8, 4), vec![1; 3 * 16 + 8], 16, vec![2; 24], 16).unwrap();
        assert!(!strided.is_packed() && strided.packed_planes_mut().is_none());
    }

    #[test]
    fn nv12_data_validation_rejects_bad_dims_strides_truncation_and_overflow() {
        use crate::stitch::StitchError;

        // Zero or odd dimensions rejected.
        for bad_size in [(0, 4), (4, 0), (3, 4), (4, 3)] {
            assert!(matches!(
                Nv12Data::new(bad_size, vec![0; 64], vec![0; 64]),
                Err(StitchError::InvalidConfig(_))
            ));
        }

        // Stride smaller than row bytes rejected.
        assert!(matches!(
            Nv12Data::with_strides((16, 8), vec![0; 256], 15, vec![0; 256], 16),
            Err(StitchError::InvalidConfig(_))
        ));
        assert!(matches!(
            Nv12Data::with_strides((16, 8), vec![0; 256], 16, vec![0; 256], 14),
            Err(StitchError::InvalidConfig(_))
        ));

        // Exact minimum `(h - 1) * stride + row_bytes` (no trailing padding on last row) accepted.
        let y_min = 7 * 64 + 16;
        let uv_min = 3 * 128 + 16;
        assert!(Nv12Data::with_strides((16, 8), vec![0; y_min], 64, vec![0; uv_min], 128).is_ok());

        // Truncated by 1 byte on last row rejected with FrameSizeMismatch.
        assert!(matches!(
            Nv12Data::with_strides((16, 8), vec![0; y_min - 1], 64, vec![0; uv_min], 128),
            Err(StitchError::FrameSizeMismatch {
                expected,
                actual,
            }) if expected == y_min && actual == y_min - 1
        ));
        assert!(matches!(
            Nv12Data::with_strides((16, 8), vec![0; y_min], 64, vec![0; uv_min - 1], 128),
            Err(StitchError::FrameSizeMismatch {
                expected,
                actual,
            }) if expected == uv_min && actual == uv_min - 1
        ));

        // Integer overflow and >u32::MAX stride guards (including height == 2 where uv_rows == 1).
        assert!(matches!(
            Nv12Data::with_strides((16, 8), vec![0; 64], usize::MAX, vec![0; 64], 16),
            Err(StitchError::InvalidConfig(_))
        ));
        assert!(matches!(
            Nv12Data::with_strides((16, 2), vec![0; 32], 16, vec![0; 16], usize::MAX),
            Err(StitchError::InvalidConfig(_))
        ));
        assert!(matches!(
            Nv12Data::with_strides((16, 8), vec![0; 64], 16, vec![0; 64], usize::MAX / 2),
            Err(StitchError::InvalidConfig(_))
        ));

        // Plane byte extent exceeding u32::MAX rejected (prevents u32 row-offset wrap in wgpu).
        assert!(matches!(
            Nv12Data::with_strides((64, 4098), vec![], 1 << 20, vec![], 64),
            Err(StitchError::InvalidConfig(_))
        ));
        assert!(matches!(
            Nv12Data::with_strides((64, 8194), vec![0; 64 * 8194], 64, vec![], 1 << 20),
            Err(StitchError::InvalidConfig(_))
        ));

        // External buffer constructor enforces identical validation.
        let bad_ext = TrackedExternalNv12 {
            size: (16, 8),
            y: vec![0; y_min - 1],
            uv: vec![0; uv_min],
            y_stride: 64,
            uv_stride: 128,
            dropped: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        assert!(matches!(
            Nv12Data::from_external(bad_ext),
            Err(StitchError::FrameSizeMismatch { .. })
        ));
    }
}
