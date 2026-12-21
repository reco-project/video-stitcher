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
    /// seekable files while selecting host delivery for RTSP.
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
pub struct OpenedSource {
    inner: OpenedSourceInner,
}

/// Handle for resolving per-stream input codecs after a session finishes.
#[cfg(feature = "ffmpeg")]
pub(crate) enum StreamCodecsTracker {
    Files(crate::file_source::FileCodecsTracker),
    Static(Vec<Option<String>>),
}

#[cfg(feature = "ffmpeg")]
impl StreamCodecsTracker {
    pub(crate) fn resolve(&self) -> Vec<Option<String>> {
        match self {
            Self::Files(tracker) => tracker.resolve(),
            Self::Static(codecs) => codecs.clone(),
        }
    }
}

enum OpenedSourceInner {
    #[cfg(feature = "ffmpeg")]
    Files(Box<crate::FileSource>),
    #[cfg(feature = "ffmpeg")]
    Rtsp(Box<crate::rtsp::RtspSource>),
    #[cfg(feature = "gstreamer")]
    Gstreamer(Box<crate::gstreamer::camera::GstreamerSource>),
    Custom(Box<dyn FrameSource>),
}

impl OpenedSource {
    /// Wrap an externally constructed [`FrameSource`].
    pub fn from_frame_source(source: impl FrameSource + 'static) -> Self {
        Self::from_boxed_frame_source(Box::new(source))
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
            OpenedSourceInner::Files(_) => SourceKind::Files,
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(_) => SourceKind::Rtsp,
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::Gstreamer(_) => SourceKind::Gstreamer,
            OpenedSourceInner::Custom(_) => SourceKind::Custom,
        }
    }

    /// Whether this source follows a live capture clock rather than a seekable file.
    pub fn is_live(&self) -> bool {
        self.as_source().is_live()
    }

    /// Whether [`FrameSource::seek`] is supported on this source.
    pub fn is_seekable(&self) -> bool {
        matches!(self.kind(), SourceKind::Files)
    }

    /// Human-readable description of the active decode / capture path.
    pub fn decode_mode(&self) -> &'static str {
        match &self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(s) => s.decode_mode(),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(s) => s.decode_mode(),
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::Gstreamer(s) => s.decode_mode(),
            OpenedSourceInner::Custom(_) => "supplied host source",
        }
    }

    /// Defer native decoder teardown to `cleanup` so dropping this source does not block.
    pub fn defer_cleanup(&mut self, cleanup: &DecoderCleanup) {
        #[cfg(not(feature = "ffmpeg"))]
        let _ = cleanup;
        match &mut self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(s) => s.defer_cleanup(cleanup),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(s) => s.defer_cleanup(cleanup),
            _ => {}
        }
    }

    /// Explicitly stop live capture pipelines before finalizing downstream encoders.
    pub fn stop(&mut self) -> Result<(), SourceError> {
        match &mut self.inner {
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::Gstreamer(s) => s.stop(),
            _ => Ok(()),
        }
    }

    /// Convert into a type-erased [`FrameSource`].
    pub fn into_frame_source(self) -> Box<dyn FrameSource> {
        match self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(s) => s,
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(s) => s,
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::Gstreamer(s) => s,
            OpenedSourceInner::Custom(s) => s,
        }
    }

    /// Source colourimetry metadata (primaries, transfer, matrix) when decoded via FFmpeg.
    #[cfg(feature = "ffmpeg")]
    pub fn color_metadata(&self) -> crate::ffmpeg::ColorMetadata {
        match &self.inner {
            OpenedSourceInner::Files(s) => s.color_metadata(),
            OpenedSourceInner::Rtsp(s) => s.color_metadata(),
            _ => crate::ffmpeg::ColorMetadata::default(),
        }
    }

    /// Per-camera probed frame rate for audio window origin conversion on multi-camera files.
    #[cfg(feature = "ffmpeg")]
    pub(crate) fn camera_fps(&self, camera: usize) -> Option<f64> {
        match &self.inner {
            OpenedSourceInner::Files(s) => s.camera_fps(camera),
            _ => None,
        }
    }

    /// Tracker resolving per-stream lowercase video codec names after playback.
    ///
    /// For chained [`crate::FileSource`] inputs this reflects the segments
    /// actually consumed during the run rather than only segment 0.
    #[cfg(feature = "ffmpeg")]
    pub(crate) fn stream_codecs_tracker(&self) -> StreamCodecsTracker {
        match &self.inner {
            OpenedSourceInner::Files(s) => StreamCodecsTracker::Files(s.stream_codecs_tracker()),
            OpenedSourceInner::Rtsp(s) => StreamCodecsTracker::Static(
                s.stream_codecs()
                    .iter()
                    .map(|c| c.map(str::to_string))
                    .collect(),
            ),
            _ => StreamCodecsTracker::Static(Vec::new()),
        }
    }

    /// Live encoded audio stream captured alongside video (RTSP only).
    #[cfg(feature = "ffmpeg")]
    pub(crate) fn audio(&self) -> Option<crate::ffmpeg::live_audio::LiveAudio> {
        match &self.inner {
            OpenedSourceInner::Rtsp(s) => s.audio(),
            _ => None,
        }
    }

    fn as_source(&self) -> &dyn FrameSource {
        match &self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(s) => s.as_ref(),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(s) => s.as_ref(),
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::Gstreamer(s) => s.as_ref(),
            OpenedSourceInner::Custom(s) => s.as_ref(),
        }
    }

    fn as_source_mut(&mut self) -> &mut dyn FrameSource {
        match &mut self.inner {
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Files(s) => s.as_mut(),
            #[cfg(feature = "ffmpeg")]
            OpenedSourceInner::Rtsp(s) => s.as_mut(),
            #[cfg(feature = "gstreamer")]
            OpenedSourceInner::Gstreamer(s) => s.as_mut(),
            OpenedSourceInner::Custom(s) => s.as_mut(),
        }
    }
}

impl FrameSource for OpenedSource {
    fn info(&self) -> SourceInfo {
        self.as_source().info()
    }
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        self.as_source_mut().next_frame()
    }
    fn try_next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        self.as_source_mut().try_next_frame()
    }
    fn is_gpu_resident(&self) -> bool {
        self.as_source().is_gpu_resident()
    }
    fn is_live(&self) -> bool {
        OpenedSource::is_live(self)
    }
    #[cfg(feature = "gpu")]
    fn input_format(&self) -> reco_core::render::renderer::InputFormat {
        self.as_source().input_format()
    }
    #[cfg(feature = "gpu")]
    fn gpu_pixel_formats(&self) -> Vec<reco_core::render::renderer::GpuPixelFormat> {
        self.as_source().gpu_pixel_formats()
    }
    fn sample_format(&self) -> reco_core::render::color::YuvSampleFormat {
        self.as_source().sample_format()
    }
    fn is_full_range(&self) -> bool {
        self.as_source().is_full_range()
    }
    fn yuv_matrix(&self) -> reco_core::render::color::YuvMatrix {
        self.as_source().yuv_matrix()
    }
    fn yuv_color(&self) -> reco_core::render::color::YuvColor {
        self.as_source().yuv_color()
    }
    fn camera_rotations(&self) -> Vec<i32> {
        self.as_source().camera_rotations()
    }
    fn seek(&mut self, frame: u64) -> Result<(), SourceError> {
        self.as_source_mut().seek(frame)
    }
    fn seek_exact(&mut self, frame: u64) -> Result<(), SourceError> {
        self.as_source_mut().seek_exact(frame)
    }
    fn seek_position(&self) -> Option<u64> {
        self.as_source().seek_position()
    }
    fn total_frames(&self) -> Option<u64> {
        self.as_source().total_frames()
    }
    fn is_exhausted(&self) -> bool {
        self.as_source().is_exhausted()
    }
    #[cfg(all(feature = "gpu", target_os = "windows"))]
    fn d3d11_device(&self) -> Option<reco_core::source::RetainedD3d11Device> {
        self.as_source().d3d11_device()
    }
    fn start_decoding(&mut self) {
        self.as_source_mut().start_decoding();
    }
    fn take_last_replay_duration(&mut self) -> std::time::Duration {
        self.as_source_mut().take_last_replay_duration()
    }
    fn upstream_stats(&self) -> Option<reco_core::telemetry::UpstreamDecodeStats> {
        self.as_source().upstream_stats()
    }
    fn estimated_decoder_memory_bytes(&self) -> usize {
        self.as_source().estimated_decoder_memory_bytes()
    }
    fn estimated_packet_ring_decoder_memory_bytes(&self) -> usize {
        self.as_source()
            .estimated_packet_ring_decoder_memory_bytes()
    }
    fn set_analysis_stride(&mut self, stride: usize) {
        self.as_source_mut().set_analysis_stride(stride);
    }
    fn next_analysis_frame(
        &mut self,
    ) -> Result<Option<reco_core::source::AnalysisFrame>, SourceError> {
        self.as_source_mut().next_analysis_frame()
    }
    fn supports_packet_ring(&self) -> bool {
        self.as_source().supports_packet_ring()
    }
    fn enable_packet_ring(&mut self, max_compressed_bytes: usize) -> Result<(), SourceError> {
        self.as_source_mut()
            .enable_packet_ring(max_compressed_bytes)
    }
    fn disable_packet_ring(&mut self) {
        self.as_source_mut().disable_packet_ring();
    }
    fn packet_ring_budget_full(&self) -> bool {
        self.as_source().packet_ring_budget_full()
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
            open_files(inputs, sync.unwrap_or(FrameSync::ZERO), None, options)
        }
        SourceSpec::StackedFile {
            path,
            rows,
            cols,
            camera_count,
        } => open_files(
            &[super::FileInput::single(path)],
            FrameSync::ZERO,
            Some((*rows, *cols, *camera_count)),
            options,
        ),
        SourceSpec::Rtsp { inputs, config } => open_rtsp(inputs, *config, options),
        SourceSpec::Gstreamer(config) => open_gstreamer(config, options),
    }
}

#[cfg(feature = "ffmpeg")]
fn open_files(
    inputs: &[super::FileInput],
    sync: FrameSync,
    stacked: Option<(u32, u32, usize)>,
    options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    #[cfg(feature = "gpu")]
    let mut source = if let Some(gpu) = options
        .gpu
        .filter(|_| options.zero_copy && !options.software_decode)
    {
        crate::FileSource::open(inputs, gpu, sync)?
    } else {
        let allow_p010 = options.gpu.is_none_or(|gpu| {
            gpu.device()
                .features()
                .contains(reco_core::wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        });
        crate::FileSource::open_host_inner(
            inputs,
            sync,
            options.software_decode,
            allow_p010,
            options.gpu,
        )?
    };
    #[cfg(not(feature = "gpu"))]
    let mut source = crate::FileSource::open_host(inputs, sync, options.software_decode)?;

    if let Some((rows, cols, cameras)) = stacked {
        source = source.with_stacked_grid(crate::StackedGrid {
            rows,
            cols,
            cameras,
        })?;
    }
    if let Some(cleanup) = options.cleanup {
        source.defer_cleanup(cleanup);
    }
    source.set_interrupted(options.interrupted);
    Ok(OpenedSource {
        inner: OpenedSourceInner::Files(Box::new(source)),
    })
}

#[cfg(not(feature = "ffmpeg"))]
fn open_files(
    inputs: &[super::FileInput],
    _sync: FrameSync,
    stacked: Option<(u32, u32, usize)>,
    _options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    let path = if stacked.is_some() {
        inputs
            .first()
            .map(|i| i.first().display().to_string())
            .unwrap_or_else(|| "stacked file".into())
    } else {
        "file source".into()
    };
    Err(SourceError::Init {
        path,
        reason: "file decoding requires Cargo feature `ffmpeg`".into(),
    })
}

#[cfg(feature = "ffmpeg")]
fn open_rtsp(
    inputs: &[super::RtspInput],
    mut config: super::RtspConfig,
    options: SourceOpenOptions<'_>,
) -> Result<OpenedSource, SourceError> {
    config.software_decode |= options.software_decode;
    // Interactive polling (`try_next_frame`) requires host delivery for RTSP.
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
    let source = crate::gstreamer::camera::GstreamerSource::open(
        config,
        options.zero_copy,
        options.interrupted,
    )?;
    Ok(OpenedSource {
        inner: OpenedSourceInner::Gstreamer(Box::new(source)),
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::source::{SourceInfo, StreamLayout};

    struct DummySource {
        live: bool,
    }

    impl FrameSource for DummySource {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                layout: StreamLayout::separate(vec![(64, 32)]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: None,
            }
        }
        fn is_live(&self) -> bool {
            self.live
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            Ok(None)
        }
        fn is_exhausted(&self) -> bool {
            true
        }
    }

    #[test]
    fn custom_opened_source_delegates_is_live_to_wrapped_frame_source() {
        let live = OpenedSource::from_frame_source(DummySource { live: true });
        let offline = OpenedSource::from_frame_source(DummySource { live: false });
        assert!(live.is_live());
        assert!(FrameSource::is_live(&live));
        assert!(!offline.is_live());
        assert!(!FrameSource::is_live(&offline));
    }
}
