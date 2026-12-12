//! Unified opening options and [`OpenedSource`] wrapper for [`super::SourceSpec`].

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use reco_core::calibration::FrameSync;
use reco_core::source::{FrameSource, SourceError, SourceFrame, SourceInfo};

use super::{SourceKind, SourceSpec};
use crate::decoder_cleanup::DecoderCleanup;

/// Opening mode governing native GPU residency and interactive polling safety.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpenMode {
    /// Session/batch-driven reads (`next_frame()`). Enables native GPU zero-copy
    /// for files, CUDA RTSP (Linux), and Tegra GStreamer NVMM.
    #[default]
    Batch,
    /// Interactive polling (`try_next_frame()`). Keeps GPU zero-copy enabled for
    /// seekable files, while selecting host delivery for RTSP because non-blocking
    /// RTSP polling requires host frames.
    Interactive,
}

/// Typed options for [`SourceSpec::open`].
pub struct SourceOpenOptions<'a> {
    /// Batch vs interactive delivery policy.
    pub mode: OpenMode,
    /// Force software decoding instead of hardware decode probes.
    pub software_decode: bool,
    /// Permit zero-copy GPU-resident frame delivery when supported.
    pub zero_copy: bool,
    /// Cooperative cancellation flag observed during open and live reads.
    pub interrupted: Arc<AtomicBool>,
    /// Optional 0-based camera index to capture live audio from (RTSP).
    pub audio_camera: Option<usize>,
    /// Optional cleanup scope for non-blocking decoder teardown.
    pub cleanup: Option<&'a DecoderCleanup>,
    /// Display/compute GPU context for native zero-copy decode.
    #[cfg(feature = "gpu")]
    pub gpu: Option<&'a reco_core::gpu::GpuContext>,
}

impl Default for SourceOpenOptions<'_> {
    fn default() -> Self {
        Self::batch()
    }
}

impl<'a> SourceOpenOptions<'a> {
    /// Options for batch/session processing (`next_frame()`).
    pub fn batch() -> Self {
        Self {
            mode: OpenMode::Batch,
            software_decode: false,
            zero_copy: true,
            interrupted: Arc::new(AtomicBool::new(false)),
            audio_camera: None,
            cleanup: None,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Options for interactive playback/preview (`try_next_frame()`).
    pub fn interactive() -> Self {
        Self {
            mode: OpenMode::Interactive,
            ..Self::batch()
        }
    }

    /// Force software decoding instead of hardware decoders.
    pub fn with_software_decode(mut self, software_decode: bool) -> Self {
        self.software_decode = software_decode;
        self
    }

    /// Enable or disable zero-copy GPU-resident frame delivery.
    pub fn with_zero_copy(mut self, zero_copy: bool) -> Self {
        self.zero_copy = zero_copy;
        self
    }

    /// Attach a cooperative cancellation flag.
    pub fn with_interrupted(mut self, interrupted: Arc<AtomicBool>) -> Self {
        self.interrupted = interrupted;
        self
    }

    /// Request live audio from the given 0-based camera index (RTSP sources).
    pub fn with_audio_camera(mut self, audio_camera: Option<usize>) -> Self {
        self.audio_camera = audio_camera;
        self
    }

    /// Defer decoder teardown to the supplied [`DecoderCleanup`] scope.
    pub fn with_cleanup(mut self, cleanup: &'a DecoderCleanup) -> Self {
        self.cleanup = Some(cleanup);
        self
    }

    /// Provide the GPU context used for zero-copy native decode interop.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(mut self, gpu: &'a reco_core::gpu::GpuContext) -> Self {
        self.gpu = Some(gpu);
        self
    }
}

/// Concrete opened media source returned by [`SourceSpec::open`].
///
/// Implements [`FrameSource`] directly while preserving cross-backend metadata,
/// decode mode diagnostics, cleanup scoping, and live audio access.
pub struct OpenedSource {
    inner: OpenedSourceInner,
}

enum OpenedSourceInner {
    #[cfg(feature = "ffmpeg")]
    Files(Box<crate::FileSource>),
    #[cfg(feature = "ffmpeg")]
    Stacked(Box<crate::stacked_video::source::StackedSource>),
    #[cfg(feature = "ffmpeg")]
    Rtsp(Box<crate::rtsp::RtspSource>),
    #[cfg(feature = "gstreamer")]
    GstreamerI420(Box<crate::gstreamer::camera::GstreamerCameraSource>),
    #[cfg(feature = "gstreamer")]
    GstreamerNv12(Box<crate::gstreamer::camera::GstreamerNv12CameraSource>),
    #[cfg(all(feature = "gstreamer", feature = "gpu", target_os = "linux"))]
    GstreamerNvmm(Box<crate::gstreamer::camera::GstreamerNvmmCameraSource>),
    #[cfg(feature = "libcamera")]
    Libcamera(Box<crate::libcamera::LibcameraCameraSource>),
    Custom(Box<dyn FrameSource>),
}

impl OpenedSource {
    /// Wrap an externally constructed [`FrameSource`].
    pub fn from_frame_source(source: impl FrameSource + 'static) -> Self {
        Self {
            inner: OpenedSourceInner::Custom(Box::new(source)),
        }
    }

    /// Wrap an already-boxed [`FrameSource`].
    pub fn from_boxed_frame_source(source: Box<dyn FrameSource>) -> Self {
        Self {
            inner: OpenedSourceInner::Custom(source),
        }
    }

    /// Source backend kind.
    pub fn kind(&self) -> SourceKind {
        match &self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(_) | OpenedSourceInner::Stacked(_) => SourceKind::Files,
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(_) => SourceKind::Rtsp,
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerI420(_) | OpenedSourceInner::GstreamerNv12(_) => {
                SourceKind::Gstreamer
            }
            #[cfg(all(feature = "gstreamer", feature = "gpu", target_os = "linux"))]
            OpenedSourceInner::GstreamerNvmm(_) => SourceKind::Gstreamer,
            #[cfg(feature = "libcamera")]
            OpenedSourceInner::Libcamera(_) => SourceKind::Libcamera,
            OpenedSourceInner::Custom(_) => SourceKind::Custom,
        }
    }

    /// Whether this source follows a live capture clock rather than a seekable file.
    pub fn is_live(&self) -> bool {
        matches!(
            self.kind(),
            SourceKind::Rtsp | SourceKind::Gstreamer | SourceKind::Libcamera
        )
    }

    /// Whether [`FrameSource::seek`] is supported on this source.
    pub fn is_seekable(&self) -> bool {
        match &self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(_) | OpenedSourceInner::Stacked(_) => true,
            _ => false,
        }
    }

    /// Human-readable description of the active decode / capture path.
    pub fn decode_mode(&self) -> &'static str {
        match &self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(source) => source.decode_mode(),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Stacked(source) => source.decode_mode(),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(source) => source.decode_mode(),
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerI420(_) => "GStreamer I420",
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerNv12(_) => "GStreamer NV12",
            #[cfg(all(feature = "gstreamer", feature = "gpu", target_os = "linux"))]
            OpenedSourceInner::GstreamerNvmm(_) => "GStreamer NVMM zero-copy",
            #[cfg(feature = "libcamera")]
            OpenedSourceInner::Libcamera(_) => "libcamera YUV420P",
            OpenedSourceInner::Custom(_) => "supplied host source",
        }
    }

    /// Defer native decoder teardown to `cleanup` so dropping this source does
    /// not block the caller.
    pub fn defer_cleanup(&mut self, cleanup: &DecoderCleanup) {
        #[cfg(not(feature = "ffmpeg"))]
        let _ = cleanup;
        match &mut self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(source) => source.defer_cleanup(cleanup),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Stacked(source) => source.defer_cleanup(cleanup),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(source) => source.defer_cleanup(cleanup),
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerI420(_) | OpenedSourceInner::GstreamerNv12(_) => {}
            #[cfg(all(feature = "gstreamer", feature = "gpu", target_os = "linux"))]
            OpenedSourceInner::GstreamerNvmm(_) => {}
            #[cfg(feature = "libcamera")]
            OpenedSourceInner::Libcamera(_) => {}
            OpenedSourceInner::Custom(_) => {}
        }
    }

    /// Explicitly stop live capture pipelines before finalizing downstream encoders.
    /// No-op for sources that stop on drop.
    pub fn stop(&mut self) -> Result<(), SourceError> {
        match &mut self.inner {
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerI420(source) => source.stop(),
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerNv12(source) => source.stop(),
            #[cfg(all(feature = "gstreamer", feature = "gpu", target_os = "linux"))]
            OpenedSourceInner::GstreamerNvmm(source) => source.stop(),
            _ => Ok(()),
        }
    }

    /// Convert into a type-erased [`FrameSource`].
    pub fn into_frame_source(self) -> Box<dyn FrameSource> {
        match self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(source) => source,
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Stacked(source) => source,
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(source) => source,
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerI420(source) => source,
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerNv12(source) => source,
            #[cfg(all(feature = "gstreamer", feature = "gpu", target_os = "linux"))]
            OpenedSourceInner::GstreamerNvmm(source) => source,
            #[cfg(feature = "libcamera")]
            OpenedSourceInner::Libcamera(source) => source,
            OpenedSourceInner::Custom(source) => source,
        }
    }

    /// Source colourimetry metadata (primaries, transfer, matrix) when decoded via FFmpeg.
    #[cfg(feature = "ffmpeg")]
    pub fn color_metadata(&self) -> crate::ffmpeg::ColorMetadata {
        match &self.inner {
            OpenedSourceInner::Files(source) => source.color_metadata(),
            OpenedSourceInner::Stacked(source) => source.color_metadata(),
            OpenedSourceInner::Rtsp(source) => source.color_metadata(),
            _ => crate::ffmpeg::ColorMetadata::default(),
        }
    }

    /// Per-camera probed frame rate for audio window origin conversion on multi-camera files.
    #[cfg(feature = "ffmpeg")]
    pub(crate) fn camera_fps(&self, camera: usize) -> Option<f64> {
        match &self.inner {
            OpenedSourceInner::Files(source) => source.camera_fps(camera),
            _ => None,
        }
    }

    /// Live encoded audio stream captured alongside video (RTSP only).
    #[cfg(feature = "ffmpeg")]
    pub(crate) fn audio(&self) -> Option<crate::ffmpeg::live_audio::LiveAudio> {
        match &self.inner {
            OpenedSourceInner::Rtsp(source) => source.audio(),
            _ => None,
        }
    }

    fn as_frame_source(&self) -> &dyn FrameSource {
        match &self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(source) => source.as_ref(),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Stacked(source) => source.as_ref(),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(source) => source.as_ref(),
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerI420(source) => source.as_ref(),
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerNv12(source) => source.as_ref(),
            #[cfg(all(feature = "gstreamer", feature = "gpu", target_os = "linux"))]
            OpenedSourceInner::GstreamerNvmm(source) => source.as_ref(),
            #[cfg(feature = "libcamera")]
            OpenedSourceInner::Libcamera(source) => source.as_ref(),
            OpenedSourceInner::Custom(source) => source.as_ref(),
        }
    }

    fn as_frame_source_mut(&mut self) -> &mut dyn FrameSource {
        match &mut self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(source) => source.as_mut(),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Stacked(source) => source.as_mut(),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(source) => source.as_mut(),
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerI420(source) => source.as_mut(),
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::GstreamerNv12(source) => source.as_mut(),
            #[cfg(all(feature = "gstreamer", feature = "gpu", target_os = "linux"))]
            OpenedSourceInner::GstreamerNvmm(source) => source.as_mut(),
            #[cfg(feature = "libcamera")]
            OpenedSourceInner::Libcamera(source) => source.as_mut(),
            OpenedSourceInner::Custom(source) => source.as_mut(),
        }
    }
}

impl FrameSource for OpenedSource {
    fn info(&self) -> SourceInfo {
        self.as_frame_source().info()
    }

    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        self.as_frame_source_mut().next_frame()
    }

    fn try_next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        self.as_frame_source_mut().try_next_frame()
    }

    fn is_gpu_resident(&self) -> bool {
        self.as_frame_source().is_gpu_resident()
    }

    #[cfg(feature = "gpu")]
    fn input_format(&self) -> reco_core::render::renderer::InputFormat {
        self.as_frame_source().input_format()
    }

    #[cfg(feature = "gpu")]
    fn gpu_pixel_format(&self) -> reco_core::render::renderer::GpuPixelFormat {
        self.as_frame_source().gpu_pixel_format()
    }

    fn is_full_range(&self) -> bool {
        self.as_frame_source().is_full_range()
    }

    fn yuv_matrix(&self) -> reco_core::render::color::YuvMatrix {
        self.as_frame_source().yuv_matrix()
    }

    fn yuv_color(&self) -> reco_core::render::color::YuvColor {
        self.as_frame_source().yuv_color()
    }

    fn camera_rotations(&self) -> Vec<i32> {
        self.as_frame_source().camera_rotations()
    }

    fn seek(&mut self, frame: u64) -> Result<(), SourceError> {
        self.as_frame_source_mut().seek(frame)
    }

    fn total_frames(&self) -> Option<u64> {
        self.as_frame_source().total_frames()
    }

    fn is_exhausted(&self) -> bool {
        self.as_frame_source().is_exhausted()
    }

    fn start_decoding(&mut self) {
        self.as_frame_source_mut().start_decoding();
    }
}

pub(super) fn open_spec(
    spec: &SourceSpec,
    options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    spec.validate().map_err(|err| SourceError::Init {
        path: spec.kind().label().into(),
        reason: err.to_string(),
    })?;

    match spec {
        SourceSpec::Files { inputs, sync } => {
            open_files(inputs, sync.unwrap_or(FrameSync::ZERO), options)
        }
        SourceSpec::StackedFile {
            path,
            rows,
            cols,
            camera_count,
        } => open_stacked_file(path, *rows, *cols, *camera_count, options),
        SourceSpec::Rtsp { inputs, config } => open_rtsp(inputs, *config, options),
        SourceSpec::Gstreamer(config) => open_gstreamer(config, options),
        SourceSpec::Libcamera(config) => open_libcamera(config, options),
    }
}

#[cfg(feature = "ffmpeg")]
fn open_files(
    inputs: &[super::FileInput],
    sync: FrameSync,
    options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    #[cfg(feature = "gpu")]
    let mut source = if let Some(gpu) = options
        .gpu
        .filter(|_| options.zero_copy && !options.software_decode)
    {
        crate::FileSource::open(inputs, gpu, sync)?
    } else {
        crate::FileSource::open_host(inputs, sync, options.software_decode)?
    };
    #[cfg(not(feature = "gpu"))]
    let mut source = crate::FileSource::open_host(inputs, sync, options.software_decode)?;

    if let Some(cleanup) = options.cleanup {
        source.defer_cleanup(cleanup);
    }
    Ok(OpenedSource {
        inner: OpenedSourceInner::Files(Box::new(source)),
    })
}

#[cfg(not(feature = "ffmpeg"))]
fn open_files(
    _inputs: &[super::FileInput],
    _sync: FrameSync,
    _options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    Err(SourceError::Init {
        path: "file source".into(),
        reason: "file decoding requires Cargo feature `ffmpeg`".into(),
    })
}

#[cfg(feature = "ffmpeg")]
fn open_stacked_file(
    path: &std::path::Path,
    rows: u32,
    cols: u32,
    camera_count: usize,
    options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    reco_core::source::validate_input_path(path)?;
    #[cfg(feature = "gpu")]
    let mut source = if let Some(gpu) = options
        .gpu
        .filter(|_| options.zero_copy && !options.software_decode)
    {
        crate::stacked_video::source::StackedSource::open_grid_gpu(
            rows,
            cols,
            camera_count,
            path,
            gpu,
        )
    } else {
        crate::stacked_video::source::StackedSource::open_grid(
            rows,
            cols,
            camera_count,
            path,
            options.software_decode,
        )
    }
    .map_err(|err| SourceError::Init {
        path: path.display().to_string(),
        reason: err.to_string(),
    })?;
    #[cfg(not(feature = "gpu"))]
    let mut source = crate::stacked_video::source::StackedSource::open_grid(
        rows,
        cols,
        camera_count,
        path,
        options.software_decode,
    )
    .map_err(|err| SourceError::Init {
        path: path.display().to_string(),
        reason: err.to_string(),
    })?;
    if let Some(cleanup) = options.cleanup {
        source.defer_cleanup(cleanup);
    }
    Ok(OpenedSource {
        inner: OpenedSourceInner::Stacked(Box::new(source)),
    })
}

#[cfg(not(feature = "ffmpeg"))]
fn open_stacked_file(
    path: &std::path::Path,
    _rows: u32,
    _cols: u32,
    _camera_count: usize,
    _options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    Err(SourceError::Init {
        path: path.display().to_string(),
        reason: "stacked file decoding requires Cargo feature `ffmpeg`".into(),
    })
}

#[cfg(feature = "ffmpeg")]
fn open_rtsp(
    inputs: &[super::RtspInput],
    mut config: super::RtspConfig,
    options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    config.software_decode |= options.software_decode;
    // Non-blocking interactive polling (`try_next_frame`) requires host delivery
    // because RtspSource rejects GPU-resident frames in interactive polling.
    #[cfg(feature = "gpu")]
    let gpu = options.gpu.filter(|_| {
        options.mode == OpenMode::Batch && options.zero_copy && !config.software_decode
    });
    let mut source = crate::rtsp::RtspSource::open_with_audio(
        inputs.to_vec(),
        config,
        options.interrupted,
        options.audio_camera,
        #[cfg(feature = "gpu")]
        gpu,
    )?;
    if let Some(cleanup) = options.cleanup {
        source.defer_cleanup(cleanup);
    }
    Ok(OpenedSource {
        inner: OpenedSourceInner::Rtsp(Box::new(source)),
    })
}

#[cfg(not(feature = "ffmpeg"))]
fn open_rtsp(
    _inputs: &[super::RtspInput],
    _config: super::RtspConfig,
    _options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    Err(SourceError::Init {
        path: "RTSP capture".into(),
        reason: "RTSP capture requires Cargo feature `ffmpeg`".into(),
    })
}

#[cfg(feature = "gstreamer")]
fn open_gstreamer(
    config: &super::GstreamerConfig,
    options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    use super::GstreamerPixelFormat;

    let want_nvmm = match config.pixel_format {
        GstreamerPixelFormat::Nvmm => true,
        GstreamerPixelFormat::Auto => super::is_tegra() && options.zero_copy,
        GstreamerPixelFormat::I420 | GstreamerPixelFormat::Nv12 => false,
    };

    if want_nvmm {
        #[cfg(all(feature = "gpu", target_os = "linux"))]
        {
            let source = crate::gstreamer::camera::GstreamerNvmmCameraSource::open(
                config,
                options.interrupted,
            )?;
            return Ok(OpenedSource {
                inner: OpenedSourceInner::GstreamerNvmm(Box::new(source)),
            });
        }
        #[cfg(not(all(feature = "gpu", target_os = "linux")))]
        if config.pixel_format == GstreamerPixelFormat::Nvmm {
            return Err(SourceError::Init {
                path: "GStreamer NVMM capture".into(),
                reason: "NVMM zero-copy requires Linux with Cargo features `gstreamer` and `gpu`"
                    .into(),
            });
        }
    }

    let want_nv12 = match config.pixel_format {
        GstreamerPixelFormat::Nv12 => true,
        GstreamerPixelFormat::Auto => super::is_tegra(),
        GstreamerPixelFormat::I420 | GstreamerPixelFormat::Nvmm => false,
    };

    if want_nv12 {
        let source =
            crate::gstreamer::camera::GstreamerNv12CameraSource::open(config, options.interrupted)?;
        Ok(OpenedSource {
            inner: OpenedSourceInner::GstreamerNv12(Box::new(source)),
        })
    } else {
        let source =
            crate::gstreamer::camera::GstreamerCameraSource::open(config, options.interrupted)?;
        Ok(OpenedSource {
            inner: OpenedSourceInner::GstreamerI420(Box::new(source)),
        })
    }
}

#[cfg(not(feature = "gstreamer"))]
fn open_gstreamer(
    _config: &super::GstreamerConfig,
    _options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    Err(SourceError::Init {
        path: "GStreamer capture".into(),
        reason: "GStreamer capture requires Cargo feature `gstreamer`".into(),
    })
}

#[cfg(feature = "libcamera")]
fn open_libcamera(
    config: &super::LibcameraConfig,
    options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    let source = crate::libcamera::LibcameraCameraSource::open(config, options.interrupted)?;
    Ok(OpenedSource {
        inner: OpenedSourceInner::Libcamera(Box::new(source)),
    })
}

#[cfg(not(feature = "libcamera"))]
fn open_libcamera(
    _config: &super::LibcameraConfig,
    _options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    Err(SourceError::Init {
        path: "libcamera capture".into(),
        reason: "libcamera capture requires Cargo feature `libcamera`".into(),
    })
}
