//! Frame source trait for pluggable input backends.
//!
//! The pipeline doesn't care where frames come from - video files,
//! live cameras, network streams, or test patterns. Each source
//! implements [`FrameSource`] and delivers per-camera frame sets in
//! YUV420P or NV12 format.
//!
//! ## Implementations (in `reco-io`)
//!
//! - FFmpeg backend: file-based decode via FFmpeg (software + hardware)
//! - GStreamer backend: live camera capture (Jetson ISP, V4L2, AVFoundation, Media Foundation)
//!
//! ## Design
//!
//! Frame data is YUV420P or NV12 on the CPU. YUV420P uses three
//! separate planes (Y full-res, U half-res, V half-res). NV12 uses
//! two planes (Y full-res, interleaved UV half-res) and is the
//! native output of NVIDIA ISP and NVDEC. The GPU pipeline uploads
//! either format directly and converts to RGB in the shader, avoiding
//! any CPU-side color conversion.
//!
//! For GPU-resident frames (e.g. NVDEC output via CUDA interop),
//! sources can write directly to shared GPU textures, avoiding
//! CPU-GPU transfers entirely. See `interop::cuda` in `reco-core`.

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
    ///
    /// Emitted before any decoder is touched when the path fails basic
    /// sanity checks (missing, not a file, empty, unreadable). Consumers
    /// should prefer this over [`Init`](Self::Init) for user-facing
    /// error messages because it carries structured reasons instead of
    /// relying on stringified FFmpeg diagnostics.
    #[error("invalid input path ({path}): {reason}")]
    InvalidPath {
        /// Path the caller supplied.
        path: String,
        /// Structured reason the path was rejected.
        reason: InvalidPathReason,
    },
}

/// Structured reasons a source path can be rejected before opening.
///
/// Kept in an enum so consumers can branch on failure mode (show a
/// specific red tint for "file not found" vs "empty file") without
/// regex-matching an error string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum InvalidPathReason {
    /// Path does not exist on disk.
    #[error("file not found")]
    NotFound,
    /// Path exists but is not a regular file (directory, pipe, device).
    #[error("not a regular file")]
    NotAFile,
    /// File is zero bytes; nothing for a decoder to work with.
    #[error("file is empty")]
    Empty,
    /// Current process cannot read the file (permission denied).
    #[error("permission denied")]
    PermissionDenied,
}

/// Validate an input path against the basic prerequisites every
/// file-backed source needs: exists, is a regular file, is non-empty,
/// and is readable by the current process.
///
/// Returns `Ok(())` for valid paths, or
/// [`SourceError::InvalidPath`] describing
/// why it was rejected. Consumers should call this before attempting
/// any codec-specific open so the user sees a clear error instead of
/// a stringified FFmpeg "Invalid argument".
///
/// This is a cheap syscall (`metadata` + optional `open` probe) and is
/// safe to run on every file pick.
pub fn validate_input_path(path: &std::path::Path) -> Result<(), SourceError> {
    let make_err = |reason: InvalidPathReason| SourceError::InvalidPath {
        path: path.display().to_string(),
        reason,
    };

    let metadata = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) => {
            return Err(match e.kind() {
                std::io::ErrorKind::NotFound => make_err(InvalidPathReason::NotFound),
                std::io::ErrorKind::PermissionDenied => {
                    make_err(InvalidPathReason::PermissionDenied)
                }
                _ => SourceError::InvalidPath {
                    path: path.display().to_string(),
                    reason: InvalidPathReason::NotFound,
                },
            });
        }
    };
    if !metadata.is_file() {
        return Err(make_err(InvalidPathReason::NotAFile));
    }
    if metadata.len() == 0 {
        return Err(make_err(InvalidPathReason::Empty));
    }
    // Touch the file to surface permission errors that stat might miss
    // (e.g. readable dir, unreadable file on some filesystems).
    match std::fs::File::open(path) {
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            Err(make_err(InvalidPathReason::PermissionDenied))
        }
        Err(_) => Ok(()), // surface non-permission errors via the real opener
    }
}

/// Owned YUV420P frame data with dimensions and optional timestamp.
///
/// The canonical YUV frame type used across all reco crates.
/// Tightly packed (no stride padding):
/// - Y: `width × height` bytes
/// - U: `(width/2) × (height/2)` bytes
/// - V: `(width/2) × (height/2)` bytes
#[derive(Debug, Clone)]
pub struct Yuv420pFrame {
    /// Y (luma) plane, full resolution.
    pub y: Vec<u8>,
    /// U (Cb) plane, half resolution.
    pub u: Vec<u8>,
    /// V (Cr) plane, half resolution.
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
    ///
    /// Y plane must be `width * height` bytes, U and V planes must each
    /// be `(width / 2) * (height / 2)` bytes (YUV420P subsampling).
    ///
    /// Returns `Ok(())` if valid, or an `Err` describing the mismatch.
    pub fn validate(&self) -> Result<(), String> {
        let expected_y = self.width as usize * self.height as usize;
        if self.y.len() != expected_y {
            return Err(format!(
                "Y plane size mismatch: expected {} ({}x{}), got {}",
                expected_y,
                self.width,
                self.height,
                self.y.len()
            ));
        }
        let expected_uv = (self.width as usize / 2) * (self.height as usize / 2);
        if self.u.len() != expected_uv {
            return Err(format!(
                "U plane size mismatch: expected {} ({}x{}), got {}",
                expected_uv,
                self.width / 2,
                self.height / 2,
                self.u.len()
            ));
        }
        if self.v.len() != expected_uv {
            return Err(format!(
                "V plane size mismatch: expected {} ({}x{}), got {}",
                expected_uv,
                self.width / 2,
                self.height / 2,
                self.v.len()
            ));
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

/// Owned NV12 plane data.
///
/// Tightly packed (no stride padding):
/// - Y: `width × height` bytes
/// - UV: `width × (height/2)` bytes (interleaved U,V at half resolution)
#[derive(Debug, Clone)]
pub struct Nv12Data {
    /// Decoded `(width, height)`, independent of calibration resolution.
    pub size: (u32, u32),
    /// Y (luma) plane, full resolution.
    pub y: Vec<u8>,
    /// Interleaved UV (CbCr) plane, half resolution in each dimension.
    pub uv: Vec<u8>,
}

impl Nv12Data {
    /// Borrow as pipeline-ready plane references.
    pub fn as_planes(&self) -> crate::render::planes::Nv12Planes<'_> {
        crate::render::planes::Nv12Planes {
            y: &self.y,
            uv: &self.uv,
        }
    }
}

/// One camera's D3D11VA decoded frame: an array texture plus the slice
/// index within the decode pool.
///
/// Retains the texture and pins the decode slice until staging completes.
#[cfg(all(feature = "gpu", target_os = "windows"))]
pub struct D3d11CameraFrame {
    pub(crate) texture: Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D>,
    pub(crate) slice: usize,
    _owner: Box<dyn Send>,
}

#[cfg(all(feature = "gpu", target_os = "windows"))]
impl D3d11CameraFrame {
    /// Attach the owner that pins the decoded texture slice until staging completes.
    ///
    /// # Safety
    /// A non-null pointer must denote a live ID3D11Texture2D on the decode device.
    /// The owner must prevent reuse of the slice for the entire lifetime of this frame.
    pub unsafe fn from_raw(
        texture: *mut std::ffi::c_void,
        slice: usize,
        owner: impl Send + 'static,
    ) -> Self {
        use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;
        use windows::core::Interface;
        let texture = (!texture.is_null()).then(|| {
            // The caller lends its COM reference; retain a reference for this frame.
            let borrowed =
                std::mem::ManuallyDrop::new(unsafe { ID3D11Texture2D::from_raw(texture) });
            ID3D11Texture2D::clone(&borrowed)
        });
        Self {
            texture,
            slice,
            _owner: Box::new(owner),
        }
    }
}
#[cfg(target_os = "linux")]
mod dmabuf;
#[cfg(target_os = "linux")]
pub use dmabuf::{DmaBufFrame, DmaBufFrameInfo, DmaBufOrigin, DmaBufPlane, DmaBufTiling};

/// Homogeneous native GPU-resident camera images, one per camera in projection order.
///
/// Residency is a set-level property: every source commits to one zero-copy
/// backend at open, so mixed-residency camera sets are unrepresentable.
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
    /// Keep the leases until all GPU reads complete.
    #[cfg(all(feature = "gpu", target_os = "linux"))]
    Cuda(Vec<crate::interop::cuda_lease::CudaLease>),
    /// Linux DMA-BUF zero-copy: NV12 or P010 frames from Jetson NVMM capture or
    /// Linux VAAPI `DRM_PRIME_2` decode, one per camera. Frames retain their
    /// native buffers until GPU reads complete.
    #[cfg(target_os = "linux")]
    DmaBuf(Vec<DmaBufFrame>),
    /// Apple zero-copy: retained CVPixelBuffers from VideoToolbox decode,
    /// one per camera. Imported as Metal textures each frame.
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
    Metal(Vec<crate::interop::metal::RetainedCVPixelBuffer>),
    /// Windows D3D11VA zero-copy: decoded frames on D3D11 GPU memory,
    /// one per camera. Staged into shared NV12/P010 textures for wgpu rendering.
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
            Self::Cuda(images) => images.len(),
            #[cfg(target_os = "linux")]
            Self::DmaBuf(images) => images.len(),
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
            Self::Metal(images) => images.len(),
            #[cfg(all(feature = "gpu", target_os = "windows"))]
            Self::D3d11(images) => images.len(),
        }
    }

    /// Whether this native set contains no camera images.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Validate per-camera extents and pixel format against the configured source,
    /// returning the camera count on success.
    pub(crate) fn validate(
        &self,
        sizes: &[(u32, u32)],
        #[cfg(feature = "gpu")] gpu_pixel_format: crate::render::renderer::GpuPixelFormat,
    ) -> Result<usize, String> {
        let _ = sizes;
        #[cfg(feature = "gpu")]
        let _ = gpu_pixel_format;
        match self {
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            Self::Cuda(images) => {
                for (camera, image) in images.iter().enumerate() {
                    let (y, _) = image.textures();
                    if sizes.get(camera) != Some(&(y.width(), y.height()))
                        || gpu_pixel_format != image.pixel_format()
                    {
                        return Err("CUDA image layout does not match the configured source".into());
                    }
                }
                Ok(images.len())
            }
            #[cfg(target_os = "linux")]
            Self::DmaBuf(images) => {
                for (camera, image) in images.iter().enumerate() {
                    let info = image.info();
                    if sizes.get(camera) != Some(&(info.width, info.height)) {
                        return Err("DMA-BUF image dimensions changed".into());
                    }
                    #[cfg(feature = "gpu")]
                    {
                        let expected_sample = match gpu_pixel_format {
                            crate::render::renderer::GpuPixelFormat::Nv12 => {
                                crate::render::color::YuvSampleFormat::Unorm8
                            }
                            crate::render::renderer::GpuPixelFormat::P010 => {
                                crate::render::color::YuvSampleFormat::P010
                            }
                        };
                        if info.sample_format != expected_sample {
                            return Err(
                                "DMA-BUF sample format does not match the configured source".into(),
                            );
                        }
                    }
                }
                Ok(images.len())
            }
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
            Self::Metal(images) => {
                for (camera, image) in images.iter().enumerate() {
                    if sizes.get(camera) != Some(&(image.width(), image.height())) {
                        return Err("Metal image dimensions changed".into());
                    }
                }
                Ok(images.len())
            }
            #[cfg(all(feature = "gpu", target_os = "windows"))]
            Self::D3d11(images) => Ok(images.len()),
        }
    }

    /// Conservative image payload budget retained directly by these native handles
    /// (excluding separately accounted staging pools).
    pub(crate) fn retained_image_bytes(&self) -> Result<usize, String> {
        match self {
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]
            Self::Metal(frames) => frames.iter().try_fold(0usize, |total, frame| {
                let bytes = frame.data_size();
                if bytes == 0 {
                    return Err("retained Metal image byte size unavailable".to_string());
                }
                total
                    .checked_add(bytes)
                    .ok_or_else(|| "retained image byte size overflow".to_string())
            }),
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            Self::Cuda(_) => Ok(0),
            #[cfg(target_os = "linux")]
            Self::DmaBuf(_) => Ok(0),
            #[cfg(all(feature = "gpu", target_os = "windows"))]
            Self::D3d11(_) => Ok(0),
        }
    }
}

/// One image from every camera, in projection order
/// (index `i` pairs with `calibration.lenses[i]`).
///
/// Residency - where the pixel data lives - is a set-level property:
/// every source decides its backend once at open (one decode path, one
/// shared texture pool for all cameras), so one variant covers the
/// whole set and a mixed-residency set is unrepresentable.
///
/// Sources produce whichever variant is most efficient for their backend:
/// - File decode (CPU path): `Yuv420p`
/// - Jetson ISP / NVDEC host NV12: `Nv12`
/// - Zero-copy GPU-resident frames (CUDA/Vulkan, NVMM, Metal, D3D11VA): `Native`
///
/// Every variant carries one entry per physical stream; the stitch
/// boundary rejects a length that does not match `StreamLayout::stream_count()`.
#[non_exhaustive]
pub enum FrameSet {
    /// Shared CPU-resident YUV420P images (3 planes per camera).
    /// Cloning a camera handle retains the image without copying its planes.
    Yuv420p(Vec<Arc<Yuv420pData>>),
    /// Shared CPU-resident NV12 images (2 planes per camera).
    /// Cloning a camera handle retains the image without copying its planes.
    Nv12(Vec<Arc<Nv12Data>>),
    /// Native GPU-resident camera images (CUDA/Vulkan, NVMM, Metal, or D3D11VA).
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
    /// Check host image shapes and plane lengths before inference or rendering.
    pub(crate) fn validate_host_images(&self, sizes: &[(u32, u32)]) -> Result<(), String> {
        let check = |camera: usize, size: (u32, u32), lengths: &[usize], expected: &[usize]| {
            if sizes.get(camera) != Some(&size) || lengths != expected {
                return Err(format!(
                    "camera {camera} image layout does not match its configured dimensions"
                ));
            }
            Ok(())
        };
        let count = match self {
            Self::Yuv420p(images) => {
                for (camera, image) in images.iter().enumerate() {
                    let (w, h) = image.size;
                    let pixels = (w as usize)
                        .checked_mul(h as usize)
                        .ok_or("image size overflow")?;
                    check(
                        camera,
                        image.size,
                        &[image.y.len(), image.u.len(), image.v.len()],
                        &[pixels, pixels / 4, pixels / 4],
                    )?;
                }
                images.len()
            }
            Self::Nv12(images) => {
                for (camera, image) in images.iter().enumerate() {
                    let (w, h) = image.size;
                    let pixels = (w as usize)
                        .checked_mul(h as usize)
                        .ok_or("image size overflow")?;
                    check(
                        camera,
                        image.size,
                        &[image.y.len(), image.uv.len()],
                        &[pixels, pixels / 2],
                    )?;
                }
                images.len()
            }
            _ => return Ok(()),
        };
        if count != sizes.len() {
            return Err(format!(
                "expected {} camera(s) but {count} frame(s) were supplied",
                sizes.len()
            ));
        }
        Ok(())
    }

    /// Conservative image payload budget retained by this descriptor, excluding
    /// separately accounted staging pools and borrowed native handles. Shared host
    /// images are charged per reference, even if another frame retains the same allocation.
    pub(crate) fn retained_image_bytes(&self) -> Result<usize, String> {
        let sum = |total: usize, bytes: usize| total.checked_add(bytes);
        match self {
            Self::Yuv420p(frames) => frames
                .iter()
                .flat_map(|f| [f.y.capacity(), f.u.capacity(), f.v.capacity()])
                .try_fold(0, sum)
                .ok_or_else(|| "retained image byte size overflow".into()),
            Self::Nv12(frames) => frames
                .iter()
                .flat_map(|f| [f.y.capacity(), f.uv.capacity()])
                .try_fold(0, sum)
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

/// Source images and their presentation time, independent of pixel residency.
///
/// A timestamp is relative to the source's output timeline, not wall-clock or
/// arrival time. It must be nonnegative and strictly increasing within a run.
/// `None` requests the configured fixed-rate cadence; a run cannot mix modes.
/// Sources own clock normalization and camera alignment. A timestamp does not
/// by itself assert that the images were captured simultaneously.
pub struct SourceFrame {
    /// Shared host images or retained native handles.
    pub images: FrameSet,
    /// Presentation time in microseconds, or an explicitly untimed frame.
    pub pts_us: Option<i64>,
    /// Capture identity and source-clock assessment, or unavailable acquisition timing.
    pub capture: Option<CaptureTiming>,
}

/// Per-camera capture identity and age on one source clock, independent of output PTS.
///
/// Times are listed in projection order and must be nonnegative and nondecreasing for each camera across frames. An unchanged time identifies the same immutable image; new images require later times. For bounded reuse the assessment instant must advance with source media time even when all images repeat, not with processing elapsed time. A source run cannot change timing availability or its age policy.
#[derive(Clone, Debug)]
pub struct CaptureTiming {
    /// Original capture times, one per physical input stream.
    pub times_us: Vec<i64>,
    /// Source-clock instant at which this set's capture ages are assessed.
    pub at_us: i64,
    /// The source's maximum permitted image age. None means the source declares no age bound, not that images are fresh.
    ///
    /// Tracking may retain a successful observation for this duration plus one scheduled detection interval. Repeated display or inference never renews its original capture time.
    pub max_age_us: Option<u64>,
}

impl CaptureTiming {
    pub(crate) fn validate(&self, cameras: usize) -> Result<(), String> {
        if self.at_us < 0
            || self.times_us.len() != cameras
            || self.times_us.iter().any(|&time| {
                time < 0
                    || time > self.at_us
                    || self
                        .max_age_us
                        .is_some_and(|age| (self.at_us - time) as u64 > age)
            })
        {
            return Err("capture timing must cover all cameras with nonnegative times no later than assessment and within the declared age limit".into());
        }
        Ok(())
    }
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

/// Sub-rectangle inside a physical video stream (in displayed stream pixels).
///
/// Separating `tile` (even-aligned for 4:2:0 NV12 chroma and H.264/HEVC CTUs)
/// from `content` allows optional replicated gutters so bilinear/RGSS sampling
/// never bleeds across packed tile borders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRect {
    /// Aligned tile `[x, y, width, height]` in displayed stream pixels.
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
        let [tx, ty, tw, th] = self.tile;
        let [cx, cy, cw, ch] = self.content;
        if tw == 0 || th == 0 || cw == 0 || ch == 0 {
            return Err("tile and content dimensions must be non-zero".into());
        }
        if subsampled {
            for (name, val) in [("x", tx), ("y", ty), ("width", tw), ("height", th)] {
                if !val.is_multiple_of(2) {
                    return Err(format!(
                        "subsampled tile.{name} ({val}) must be even for 4:2:0 chroma alignment"
                    ));
                }
            }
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

    /// Safe sampling clamp `[u_min, v_min, u_max, v_max]` in displayed stream UV,
    /// inset by `min(1.0, 0.5 * dim)` luma pixels so 4:2:0 NV12 chroma (±0.5 chroma texel)
    /// and bilinear taps never bleed across adjacent tiles.
    #[inline]
    pub(crate) fn uv_clamp_f64(&self, disp_size: (u32, u32)) -> [f64; 4] {
        let sw = f64::from(disp_size.0.max(1));
        let sh = f64::from(disp_size.1.max(1));
        let [cx, cy, cw, ch] = self.content;
        let inset_x = 1.0_f64.min(0.5 * f64::from(cw));
        let inset_y = 1.0_f64.min(0.5 * f64::from(ch));
        let u_min = (f64::from(cx) + inset_x) / sw;
        let v_min = (f64::from(cy) + inset_y) / sh;
        let u_max = ((f64::from(cx) + f64::from(cw) - inset_x) / sw).max(u_min);
        let v_max = ((f64::from(cy) + f64::from(ch) - inset_y) / sh).max(v_min);
        [u_min, v_min, u_max, v_max]
    }

    /// Map camera-local normalized `[u, v] ∈ [0, 1]²` into displayed stream UV,
    /// clamped to [`Self::uv_clamp_f64`].
    #[inline]
    pub(crate) fn map_uv(&self, u: f64, v: f64, disp_size: (u32, u32)) -> [f64; 2] {
        let sw = f64::from(disp_size.0.max(1));
        let sh = f64::from(disp_size.1.max(1));
        let [cx, cy, cw, ch] = self.content;
        let [u_min, v_min, u_max, v_max] = self.uv_clamp_f64(disp_size);
        let mapped_u = (f64::from(cx) + u * f64::from(cw)) / sw;
        let mapped_v = (f64::from(cy) + v * f64::from(ch)) / sh;
        [mapped_u.clamp(u_min, u_max), mapped_v.clamp(v_min, v_max)]
    }

    /// Compute GPU `[u_scale, v_scale, u_offset, v_offset]` and `[u_min, v_min, u_max, v_max]`
    /// in displayed stream UV coordinates.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_uv_transform(&self, disp_size: (u32, u32)) -> ([f32; 4], [f32; 4]) {
        let sw = f64::from(disp_size.0.max(1));
        let sh = f64::from(disp_size.1.max(1));
        let [cx, cy, cw, ch] = self.content;
        let scale_off = [
            (f64::from(cw) / sw) as f32,
            (f64::from(ch) / sh) as f32,
            (f64::from(cx) / sw) as f32,
            (f64::from(cy) / sh) as f32,
        ];
        let [u_min, v_min, u_max, v_max] = self.uv_clamp_f64(disp_size);
        let clamp = [u_min as f32, v_min as f32, u_max as f32, v_max as f32];
        (scale_off, clamp)
    }
}

/// Maps one logical calibration camera `i` to a physical stream and optional sub-rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CameraBinding {
    /// Physical stream index inside [`FrameSet`] (`0..stream_sizes.len()`).
    pub stream: usize,
    /// Optional tile rectangle in displayed stream pixels (`None` = full stream).
    pub rect: Option<TileRect>,
}

impl CameraBinding {
    /// Safe sampling clamp `[u_min, v_min, u_max, v_max]` in displayed stream UV.
    #[inline]
    pub(crate) fn uv_clamp_f64(&self, disp_size: (u32, u32)) -> [f64; 4] {
        match self.rect {
            Some(rect) => rect.uv_clamp_f64(disp_size),
            None => [0.0, 0.0, 1.0, 1.0],
        }
    }

    /// UV scale `(u_scale, v_scale)` mapping camera-local `[0, 1]²` to displayed stream UV.
    #[inline]
    pub(crate) fn uv_scale_f64(&self, disp_size: (u32, u32)) -> (f64, f64) {
        match self.rect {
            Some(rect) => (
                f64::from(rect.content[2]) / f64::from(disp_size.0.max(1)),
                f64::from(rect.content[3]) / f64::from(disp_size.1.max(1)),
            ),
            None => (1.0, 1.0),
        }
    }

    /// Map camera-local normalized `[u, v] ∈ [0, 1]²` into displayed stream UV.
    #[inline]
    pub(crate) fn map_uv(&self, u: f64, v: f64, disp_size: (u32, u32)) -> [f64; 2] {
        match self.rect {
            Some(rect) => rect.map_uv(u, v, disp_size),
            None => [u, v],
        }
    }

    /// Compute GPU `(uv_xform, uv_clamp)` in displayed stream UV coordinates.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_uv_transform(&self, disp_size: (u32, u32)) -> ([f32; 4], [f32; 4]) {
        match self.rect {
            Some(rect) => rect.gpu_uv_transform(disp_size),
            None => ([1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]),
        }
    }
}

/// Physical-stream-to-logical-camera sampling layout.
///
/// Owned by [`FrameSource`] and stitch executors — never stored in [`crate::calibration::Calibration`]
/// so the same optical rig calibration works identically across separate files, live cameras,
/// and single-stream stacked replay files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamLayout {
    /// Physical decoded `(width, height)` for each stream in [`FrameSet`] order.
    pub stream_sizes: Vec<(u32, u32)>,
    /// One binding per logical camera in projection order (`cameras.len() == calibration.camera_count()`).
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
        let mut cameras = Vec::with_capacity(camera_count);
        for idx in 0..camera_count {
            let r = (idx as u32) / cols;
            let c = (idx as u32) % cols;
            cameras.push(CameraBinding {
                stream: 0,
                rect: Some(TileRect::new(c * tile_w, r * tile_h, tile_w, tile_h)),
            });
        }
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

    /// Whether the layout deviates from a 1:1 identity separate-stream mapping
    /// (shared/packed streams, sub-rectangle tiles, or non-identity stream order).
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
        for &(width, height) in &self.stream_sizes {
            if width == 0
                || height == 0
                || (subsampled && (!width.is_multiple_of(2) || !height.is_multiple_of(2)))
                || width > crate::calibration::MAX_DIM
                || height > crate::calibration::MAX_DIM
            {
                return Err(format!(
                    "invalid stream dimensions {width}x{height} (subsampled={subsampled})"
                ));
            }
        }
        let mut used = vec![false; self.stream_sizes.len()];
        for (cam, binding) in self.cameras.iter().enumerate() {
            let Some(&stream_size) = self.stream_sizes.get(binding.stream) else {
                return Err(format!(
                    "camera {cam} references stream {}, but only {} stream(s) exist",
                    binding.stream,
                    self.stream_sizes.len()
                ));
            };
            used[binding.stream] = true;
            if let Some(rect) = binding.rect {
                rect.validate(stream_size, subsampled)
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

/// Metadata about the frame source.
#[derive(Debug, Clone)]
pub struct SourceInfo {
    /// Physical-stream-to-logical-camera sampling layout.
    pub layout: StreamLayout,
    /// Frames per second (may be approximate for live sources), or zero if unknown.
    pub fps: f64,
    /// Exact frame rate as a rational number (numerator, denominator).
    /// For example, 29.97fps is `(30000, 1001)`. Used by encoders for
    /// precise timing. `None` if the source cannot determine exact timing.
    pub fps_rational: Option<(i32, i32)>,
    /// Estimated total number of frame sets, after source alignment.
    /// `None` for live sources or when the count is unknown. Container metadata may be approximate; use end-of-stream, not this count, to stop processing.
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

/// Trait for frame sources.
///
/// A frame source delivers one [`FrameSet`] per time instant to the
/// pipeline in whatever format is most efficient for the backend. The
/// pipeline handles format differences internally via the set's variant.
///
/// Implementations handle their own threading (e.g. dedicated capture
/// threads with bounded channels). The pipeline calls [`Self::next_frame`]
/// and expects it to block until data is ready or return `None` for
/// end-of-stream.
///
/// ## GPU-resident sources
///
/// Sources that deliver GPU-resident frames (CUDA/Vulkan shared textures,
/// Metal CVPixelBuffers) should override [`is_gpu_resident`](Self::is_gpu_resident)
/// to return `true` and provide their pixel format via
/// `gpu_pixel_format` (with the `gpu` feature). The session uses this metadata
/// to auto-configure bind groups, texture formats, and rotation handling.
pub trait FrameSource: Send {
    /// Source metadata (dimensions, frame rate).
    fn info(&self) -> SourceInfo;

    /// Get the next images with their presentation time, or `None` if exhausted.
    ///
    /// For live sources (cameras), this blocks until a frame is available.
    /// For file sources, returns `None` at end of file.
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError>;

    /// Non-blocking attempt to get the next frame.
    ///
    /// Returns `Ok(None)` if no frame is available yet (not exhausted,
    /// just not ready). Used by interactive consumers (preview window)
    /// that need to poll without blocking the UI thread.
    ///
    /// Sources implementing this must also report final exhaustion through [`Self::is_exhausted`]. The default returns an error without reading a frame, so an unsupported source cannot block an interactive caller.
    fn try_next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        Err(SourceError::Read {
            reason: "this source does not support non-blocking frame polling".into(),
        })
    }

    /// Whether this source delivers GPU-resident frames.
    ///
    /// When `true`, [`next_frame`](Self::next_frame) may return `FrameSet::Native`.
    /// The session uses this to choose the appropriate rendering and lookahead path.
    fn is_gpu_resident(&self) -> bool {
        false
    }

    /// Plane layout used to configure the GPU renderer before reading images.
    ///
    /// Host NV12 sources must override the YUV420P default. Native sources use NV12 plane bindings; [`Self::gpu_pixel_format`] distinguishes their sample depth. The layout must remain fixed for the source's lifetime.
    #[cfg(feature = "gpu")]
    fn input_format(&self) -> crate::render::renderer::InputFormat {
        if self.is_gpu_resident() {
            crate::render::renderer::InputFormat::Nv12
        } else {
            crate::render::renderer::InputFormat::Yuv420p
        }
    }

    /// GPU pixel format for GPU-resident sources.
    ///
    /// Only meaningful when [`is_gpu_resident`](Self::is_gpu_resident) returns `true`.
    /// Determines shared texture formats (R8Unorm for NV12, R16Unorm for P010).
    #[cfg(feature = "gpu")]
    fn gpu_pixel_format(&self) -> crate::render::renderer::GpuPixelFormat {
        crate::render::renderer::GpuPixelFormat::Nv12
    }

    /// Whether the source uses full-range YUV (0-255) rather than limited (16-235).
    fn is_full_range(&self) -> bool {
        false
    }

    /// YCbCr matrix of the delivered source planes. Untagged input defaults to BT.709.
    fn yuv_matrix(&self) -> crate::render::color::YuvMatrix {
        crate::render::color::YuvMatrix::Bt709
    }

    /// Matrix, range and sample storage of the frames supplied by this source.
    fn yuv_color(&self) -> crate::render::color::YuvColor {
        use crate::render::color::YuvColor;
        #[cfg(feature = "gpu")]
        if self.is_gpu_resident()
            && self.gpu_pixel_format() == crate::render::renderer::GpuPixelFormat::P010
        {
            return YuvColor {
                full_range: self.is_full_range(),
                samples: crate::render::color::YuvSampleFormat::P010,
                matrix: self.yuv_matrix(),
            };
        }
        YuvColor {
            full_range: self.is_full_range(),
            matrix: self.yuv_matrix(),
            ..Default::default()
        }
    }

    /// Per-stream clockwise camera rotation from stream metadata (degrees: 0, 90, 180, 270).
    ///
    /// The session applies rotation automatically: the CPU path handles it
    /// via buffer rotation in the decoder, while the GPU zero-copy path
    /// uses a shader UV orientation transform.
    fn camera_rotations(&self) -> Vec<i32> {
        vec![0; self.info().stream_count()]
    }

    /// Seek to a specific frame number.
    ///
    /// File-based sources should implement this for interactive scrubbing.
    /// Live sources (cameras) return `Err` from the default implementation.
    fn seek(&mut self, _frame: u64) -> Result<(), SourceError> {
        Err(SourceError::Read {
            reason: "seek not supported by this source".into(),
        })
    }

    /// Estimated total number of frame sets in the source, if known.
    ///
    /// File-based sources should return [`SourceInfo::total_frames`]. Live sources return `None`. This is not an end-of-stream boundary.
    fn total_frames(&self) -> Option<u64> {
        None
    }

    /// Whether the source has reached end-of-stream.
    ///
    /// Once [`try_next_frame`](Self::try_next_frame) or
    /// [`next_frame`](Self::next_frame) has returned `Ok(None)` for reasons
    /// that are final (container EOF, camera stream ended), implementations
    /// should return `true` from this method so callers can distinguish
    /// "finished" from "frame not ready yet".
    ///
    /// Used by interactive consumers (GUI playback, OBS) that need to tell
    /// end-of-stream apart from a transiently empty decode channel without
    /// a timeout heuristic. File sources should override this to track EOF;
    /// live sources (cameras) can keep the default (`false`) since they
    /// never exhaust under normal operation.
    fn is_exhausted(&self) -> bool {
        false
    }

    /// Begin data flow (spawn decode threads, start capture, etc.).
    ///
    /// After `open()`, all metadata is available but no frames are
    /// produced yet. Call this to start the decode pipeline. If not
    /// called explicitly, `next_frame()` must auto-start.
    ///
    /// This exists so callers can initialize GPU resources (ORT/DML,
    /// Metal compute, etc.) between probe and decode without contending
    /// for the GPU device with decode threads.
    fn start_decoding(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;

    #[test]
    fn unsupported_polling_never_calls_blocking_read() {
        struct BlockingSource;
        impl FrameSource for BlockingSource {
            fn info(&self) -> SourceInfo {
                panic!("polling must not query metadata")
            }
            fn next_frame(&mut self) -> Result<Option<crate::source::SourceFrame>, SourceError> {
                panic!("polling must not invoke a blocking read")
            }
        }
        assert!(BlockingSource.try_next_frame().is_err());
    }

    #[test]
    fn validate_path_accepts_real_file() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("video.mp4");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(b"not a real mp4 but non-empty").unwrap();
        assert!(validate_input_path(&path).is_ok());
    }

    #[test]
    fn validate_path_rejects_missing() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("does-not-exist.mp4");
        match validate_input_path(&path) {
            Err(SourceError::InvalidPath {
                reason: InvalidPathReason::NotFound,
                ..
            }) => {}
            other => panic!("expected NotFound, got {other:?}"),
        }
    }

    #[test]
    fn validate_path_rejects_directory() {
        let dir = tempdir().unwrap();
        match validate_input_path(dir.path()) {
            Err(SourceError::InvalidPath {
                reason: InvalidPathReason::NotAFile,
                ..
            }) => {}
            other => panic!("expected NotAFile, got {other:?}"),
        }
    }

    #[test]
    fn validate_path_rejects_empty_file() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("empty.mp4");
        std::fs::File::create(&path).unwrap();
        match validate_input_path(&path) {
            Err(SourceError::InvalidPath {
                reason: InvalidPathReason::Empty,
                ..
            }) => {}
            other => panic!("expected Empty, got {other:?}"),
        }
    }

    #[test]
    fn stream_layout_stacked_grid_validates_and_clamps_uvs() {
        let layout = StreamLayout::stacked_grid(1920, 1080, 2, 1, 2).unwrap();
        assert_eq!(layout.stream_count(), 1);
        assert_eq!(layout.camera_count(), 2);
        assert!(layout.is_packed());
        assert_eq!(layout.stream_sizes, vec![(1920, 2160)]);
        assert!(layout.validate(2, true).is_ok());
        assert!(layout.validate(1, true).is_err());

        let uv_top = layout.cameras[0].map_uv(0.5, 0.5, (1920, 2160));
        let uv_bot = layout.cameras[1].map_uv(0.5, 0.5, (1920, 2160));
        assert!(uv_top[1] > 0.0 && uv_top[1] < 0.5);
        assert!(uv_bot[1] > 0.5 && uv_bot[1] < 1.0);

        assert!(StreamLayout::stacked_grid(0, 1080, 2, 1, 2).is_err());
        assert!(StreamLayout::stacked_grid(1920, 0, 2, 1, 2).is_err());

        // Swapped stream binding counts as non-identity / packed.
        let swapped = StreamLayout {
            stream_sizes: vec![(64, 64), (64, 64)],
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

        // 1-px content rect clamps strictly to pixel center (cx + 0.5)/sw without spilling onto borders.
        let tiny = TileRect {
            tile: [0, 0, 2, 2],
            content: [1, 1, 1, 1],
        };
        assert!(tiny.validate((4, 4), true).is_ok());
        let uv_lo = tiny.map_uv(0.0, 0.0, (4, 4));
        let uv_hi = tiny.map_uv(1.0, 1.0, (4, 4));
        assert!((uv_lo[0] - 1.5 / 4.0).abs() < 1e-12);
        assert!((uv_hi[0] - 1.5 / 4.0).abs() < 1e-12);
        #[cfg(feature = "gpu")]
        {
            let (_, clamp) = tiny.gpu_uv_transform((4, 4));
            assert!((clamp[0] - 1.5 / 4.0).abs() < 1e-6);
            assert!((clamp[2] - 1.5 / 4.0).abs() < 1e-6);
        }

        // Out-of-bounds stream index and unused physical stream must both fail validation.
        let oob = StreamLayout {
            stream_sizes: vec![(64, 64)],
            cameras: vec![
                CameraBinding {
                    stream: 0,
                    rect: None,
                },
                CameraBinding {
                    stream: 1,
                    rect: None,
                },
            ],
        };
        assert!(oob.validate(2, true).is_err());

        let unused = StreamLayout {
            stream_sizes: vec![(64, 64), (64, 64)],
            cameras: vec![CameraBinding {
                stream: 0,
                rect: None,
            }],
        };
        assert!(unused.validate(1, true).is_err());
    }
}
