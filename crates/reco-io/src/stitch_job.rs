//! One-shot file or live-input stitching (Layer 3 API).
//!
//! [`StitchJob`] is the simplest way to stitch per-camera video files
//! into a panoramic output. It handles all orchestration internally: GPU
//! initialization (or the all-software path via [`StitchJob::cpu`]),
//! zero-copy detection, encoder creation, decode thread management,
//! and audio passthrough.
//! Without the `gpu` feature, rendering uses the CPU executor; FFmpeg can still use hardware decode and encode. [`StitchJob::cpu`] explicitly forces software codecs as well.
//!
//! SDR exports default to 8-bit H.264. HDR exports require GPU rendering and
//! default to 10-bit HEVC Main 10 with the source colour metadata. Native P010
//! decoding retains 10-bit input precision. Host-backed file decoding supplies
//! 8-bit YUV420P to the renderer.
//!
//! # Example
//!
//! ```rust,ignore
//! use reco_io::{SourceSpec, StitchJob};
//! use reco_io::output::{Codec, Quality, QualityPreset};
//!
//! StitchJob::new(
//!     SourceSpec::stereo_files("left.mp4", "right.mp4"),
//!     "match.json",
//!     "output.mp4",
//! )
//!     .codec(Codec::HEVC)
//!     .quality(Quality::Preset(QualityPreset::High))
//!     .on_progress(|p| println!("{:.0}%", p.percent()))
//!     .run(&interrupted)?;
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use crate::output::{AudioMode, BitDepth, Codec, Container, Quality};
use crate::source::{OpenedSource, SourceOpenOptions, SourceSpec};
use crate::stacked_video::replay::ReplayRecordingSource;
use crate::window::{ProcessingWindow, ProcessingWindowError};
use reco_core::calibration::FrameSync;
use reco_core::render::viewport::ViewportSize;
use reco_core::session::StitchSession;
use reco_core::session::types::FrameProgress;
use reco_core::source::FrameSource;

#[cfg(test)]
mod source_tests;

/// One-shot stitching job: camera-ordered images in, encoded video out.
///
/// Use the builder methods to configure output settings, then call
/// [`run`](Self::run) to execute. All GPU, encoder, and decode lifecycle
/// is managed internally.
pub struct StitchJob {
    /// Camera source specification or externally supplied [`FrameSource`].
    /// Arity is validated against the calibration's projection in [`run`](Self::run)
    /// before any decoder spins up.
    source: JobSource,
    calibration: CalibrationSource,
    auxiliary_inputs: Vec<PathBuf>,
    output: PathBuf,

    // Output settings
    codec: Option<Codec>,
    quality: Quality,
    container: Option<Container>,
    audio: AudioMode,
    resolution: Option<(u32, u32)>,
    native_panorama: Option<Option<u32>>,
    fixed_pose: Option<reco_core::geometry::RenderPose>,
    encoder_name: Option<String>,
    encoder_device: Option<String>,
    preset: Option<String>,
    stream_url: Option<String>,
    /// Free-form text embedded in the output container's `comment` metadata tag.
    /// See [`Self::metadata_comment`].
    metadata_comment: Option<String>,

    // Processing window
    window: ProcessingWindow,
    max_frames: Option<u64>,
    sync_offset: Option<i64>,
    /// Seam blend override. `None` (default) respects the calibration
    /// document's saved value - the single home for render params.
    blend_width: Option<f32>,
    /// Manual seam-position nudge override, same override semantics as
    /// `blend_width`.
    seam_offset: Option<f32>,
    /// Draw a debug line at the exact seam position. Pure visualization,
    /// not calibration state - always defaults off.
    show_seam_line: bool,
    /// Optional fixed output chart (`Panini` / `Equirectangular`) overriding dynamic `Perspective`.
    output_chart: Option<reco_core::projection::SphericalMap>,

    // Callbacks
    on_progress: Option<ProgressCallback>,
    on_finalizing: Option<Box<dyn FnOnce() + Send>>,
    on_stream_ready: Option<Box<dyn FnOnce(crate::ffmpeg::encoder::StreamMonitor) + Send>>,
    // Vec so multiple consumers can hook the session (telemetry, autocam,
    // future dual-output). A trait-based hook system would be cleaner for
    // complex composition but Vec<FnOnce> is sufficient for now.
    session_hooks: Vec<SessionCallback>,

    // Optional replay recording (stacked-video).
    replay_recording: Option<ReplayRecordingConfig>,

    /// Force CPU decode instead of GPU zero-copy. Needed when ORT
    /// CPU detection is wanted but TensorRT is not available.
    force_cpu_decode: bool,

    /// Use software rendering and decoding on systems without a GPU.
    cpu_stitch: bool,

    /// Lookahead buffer depth in seconds. When > 0, the session
    /// decodes N frames ahead to give the panner future context.
    lookahead_secs: f64,
    lookahead_memory_bytes: Option<usize>,

    /// Path for pipeline event JSONL output. When set, attaches a
    /// `JsonlSink` to the session that records every detection,
    /// filter decision, and pan decision for offline analysis.
    events_path: Option<std::path::PathBuf>,
}

/// Configuration for optional replay recording (see
/// [`StitchJob::with_replay_recording`]). Stored rather than eagerly
/// opened so `StitchJob::run` is the single allocation / error
/// boundary for the replay file.
struct ReplayRecordingConfig {
    path: PathBuf,
    encoder_config: Box<crate::stacked_video::encoder::StackedEncoderConfig>,
    /// Optional replay tile downscale `(width, height)`. When
    /// `None`, replay tiles match the source tile dims. When
    /// `Some`, the GPU pack shader downscales each tile via the
    /// sampler's linear filter (free on the GPU path) and the CPU
    /// decorator rejects the config with a warn (the CPU path has no
    /// free downscale).
    scale: Option<(u32, u32)>,
}

/// Boxed progress callback type alias to satisfy clippy::type_complexity.
type ProgressCallback = Box<dyn FnMut(&FrameProgress) + Send>;

/// Boxed session callback type alias to satisfy clippy::type_complexity.
type SessionCallback =
    Box<dyn FnOnce(&mut StitchSession, &dyn FrameSource) -> Result<(), StitchError> + Send>;

/// Where to load calibration from.
enum CalibrationSource {
    /// Load from a JSON file path.
    File(PathBuf),
    /// Use an in-memory calibration (no file I/O).
    Memory(Box<reco_core::calibration::Calibration>),
}

enum JobSource {
    Spec(SourceSpec),
    Supplied(Box<dyn FrameSource>),
}

impl JobSource {
    fn camera_count(&self) -> usize {
        match self {
            Self::Spec(spec) => spec.camera_count(),
            Self::Supplied(source) => source.info().camera_count(),
        }
    }

    fn supports_frame_sync(&self) -> bool {
        matches!(self, Self::Spec(SourceSpec::Files { inputs, .. }) if inputs.len() == 2)
    }

    fn spec_sync(&self) -> Option<FrameSync> {
        match self {
            Self::Spec(SourceSpec::Files { sync, .. }) => *sync,
            _ => None,
        }
    }

    fn validate_options(
        &self,
        window: ProcessingWindow,
        offset: Option<i64>,
        audio: &AudioMode,
    ) -> Result<(), StitchError> {
        if let AudioMode::CopyFrom(camera) = audio
            && *camera >= self.camera_count()
        {
            return Err(StitchError::Other(
                "audio camera index exceeds the input count".into(),
            ));
        }
        match self {
            Self::Spec(spec) => {
                spec.validate()
                    .map_err(|err| StitchError::Other(err.to_string()))?;
                match spec {
                    SourceSpec::Files { .. } => {}
                    SourceSpec::StackedFile { .. } => {
                        if offset.is_some() {
                            return Err(StitchError::Other(
                                "stacked video sources are already synchronized; frame sync offsets are unavailable".into(),
                            ));
                        }
                        if matches!(audio, AudioMode::CopyFrom(camera) if *camera > 0) {
                            return Err(StitchError::Other(
                                "stacked video has a single physical stream; use audio source 0 or disable audio".into(),
                            ));
                        }
                    }
                    SourceSpec::Rtsp { .. } => {
                        if !window.is_full() || offset.is_some() {
                            return Err(StitchError::Other(
                                "RTSP jobs do not support file time windows or frame sync offsets; configure RTSP media timestamp offsets instead".into(),
                            ));
                        }
                    }
                    SourceSpec::Gstreamer(_) | SourceSpec::Libcamera(_) => {
                        if window.start() > 0.0 || offset.is_some() {
                            return Err(StitchError::Other(
                                "live camera sources do not support start times or frame sync offsets".into(),
                            ));
                        }
                        if !matches!(audio, AudioMode::Disabled) {
                            return Err(StitchError::Other(
                                "live camera sources deliver images only; source audio copying is unavailable".into(),
                            ));
                        }
                    }
                }
            }
            Self::Supplied(source) => {
                if source.is_gpu_resident() {
                    return Err(StitchError::Other(
                        "supplied native GPU sources require device-aware StitchSession setup"
                            .into(),
                    ));
                }
                if window.start() > 0.0 || offset.is_some() {
                    return Err(StitchError::Other(
                        "supplied sources own seeking and synchronization; job start time and frame sync offsets are unavailable".into(),
                    ));
                }
                if !matches!(audio, AudioMode::Disabled) {
                    return Err(StitchError::Other(
                        "supplied FrameSource delivers images only; source audio copying is unavailable".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn audio_paths(&self, mode: &AudioMode) -> Option<Vec<PathBuf>> {
        match self {
            Self::Spec(spec) => spec.audio_file_paths(mode),
            Self::Supplied(_) => None,
        }
    }

    fn open(
        self,
        sync: FrameSync,
        software_only: bool,
        force_cpu_decode: bool,
        #[cfg(feature = "gpu")] gpu: Option<&reco_core::gpu::GpuContext>,
        interrupted: &Arc<AtomicBool>,
        audio: &AudioMode,
    ) -> Result<OpenedSource, StitchError> {
        match self {
            Self::Spec(spec) => {
                let spec = if matches!(spec, SourceSpec::Files { .. }) {
                    spec.with_frame_sync(sync)
                        .map_err(|err| StitchError::Other(err.to_string()))?
                } else {
                    spec
                };
                let opts = SourceOpenOptions::batch()
                    .with_software_decode(software_only)
                    .with_zero_copy(!force_cpu_decode && !software_only)
                    .with_interrupted(interrupted.clone())
                    .with_audio_camera(match audio {
                        AudioMode::CopyFrom(camera) => Some(*camera),
                        AudioMode::Disabled => None,
                    });
                #[cfg(feature = "gpu")]
                let opts = if let Some(gpu) = gpu {
                    opts.with_gpu(gpu)
                } else {
                    opts
                };
                Ok(spec.open(opts)?)
            }
            Self::Supplied(source) => Ok(OpenedSource::from_boxed_frame_source(source)),
        }
    }
}

/// Statistics and stop reason of a finalized stitch job.
#[derive(Debug)]
pub struct StitchResult {
    /// Stop reason observed before output finalization.
    pub completion: reco_core::session::types::RunCompletion,
    pub frames_processed: u64,
    pub elapsed: Duration,
    pub gpu_name: String,
    pub encoder_name: String,
    pub decode_mode: String,
    pub telemetry: Option<reco_core::telemetry::TelemetrySnapshot>,
    /// Final optional-stream state. A failed stream does not imply that the recording failed.
    pub stream_status: Option<crate::ffmpeg::encoder::StreamStatus>,
}

impl StitchResult {
    /// Average frames per second.
    pub fn fps(&self) -> f64 {
        self.frames_processed as f64 / self.elapsed.as_secs_f64()
    }
}

/// Errors from [`StitchJob::run`].
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum StitchError {
    /// Calibration file could not be loaded or parsed.
    #[error("calibration: {0}")]
    Calibration(String),
    /// Source video could not be opened.
    #[error("source: {0}")]
    Source(#[from] reco_core::source::SourceError),
    /// GPU initialization failed.
    #[error("GPU: {0}")]
    #[cfg(feature = "gpu")]
    Gpu(#[from] reco_core::gpu::GpuError),
    /// Session/pipeline error during stitching.
    #[error("session: {0}")]
    Session(#[from] reco_core::session::types::SessionError),
    /// Encoder sink error.
    #[error("encoder: {0}")]
    Encoder(#[from] reco_core::sink::SinkError),
    /// Encoder completed without error but the output file has no
    /// usable video stream. Typical cause: an encoder ffmpeg listed as
    /// available silently rejected every frame (e.g. AV1/NVENC on
    /// pre-Ada hardware). The file usually still has the audio stream.
    #[error(
        "encoder produced no video frames (output={}): the selected codec may not be supported on this hardware - try a different codec",
        path
    )]
    EmptyOutput {
        /// Path to the output file that was created but contains no
        /// video.
        path: String,
    },
    /// Processing window could not be resolved for the source timeline.
    #[error("{0}")]
    Window(#[from] ProcessingWindowError),
    /// I/O or other error.
    #[error("{0}")]
    Other(String),
}

impl StitchJob {
    fn resolved_container(&self) -> Container {
        self.container
            .unwrap_or_else(|| Container::for_output(&self.output.to_string_lossy()))
    }

    /// Create a job from a [`SourceSpec`] (loads calibration from JSON).
    ///
    /// Camera arity is validated against the calibration's projection before
    /// any decoder or capture device opens. Audio defaults to copying from
    /// camera 0 for file and RTSP sources, and is disabled by default for
    /// video-only live camera sources.
    pub fn new(
        source: SourceSpec,
        calibration: impl AsRef<Path>,
        output: impl AsRef<Path>,
    ) -> Self {
        let default_audio = match &source {
            SourceSpec::Files { .. } | SourceSpec::StackedFile { .. } | SourceSpec::Rtsp { .. } => {
                AudioMode::default()
            }
            _ => AudioMode::Disabled,
        };
        Self::new_inner(
            JobSource::Spec(source),
            CalibrationSource::File(calibration.as_ref().to_path_buf()),
            output.as_ref().to_path_buf(),
            default_audio,
        )
    }

    /// Create a job from a [`SourceSpec`] with in-memory calibration (no JSON file needed).
    pub fn with_calibration(
        source: SourceSpec,
        calibration: reco_core::calibration::Calibration,
        output: impl AsRef<Path>,
    ) -> Self {
        let default_audio = match &source {
            SourceSpec::Files { .. } | SourceSpec::StackedFile { .. } | SourceSpec::Rtsp { .. } => {
                AudioMode::default()
            }
            _ => AudioMode::Disabled,
        };
        Self::new_inner(
            JobSource::Spec(source),
            CalibrationSource::Memory(Box::new(calibration)),
            output.as_ref().to_path_buf(),
            default_audio,
        )
    }

    /// Create a job from a caller-owned host-backed image source.
    ///
    /// The job takes ownership of the source. On success or error, the job attempts to finalize attached outputs before dropping the session and its sinks. The source is dropped last, including during unwinding. The source owns acquisition, timestamp mapping and cancellation; pass the same interruption flag to its opener and [`Self::run`]. Metadata and image layout must remain fixed. Native GPU sources require device-aware [`StitchSession`] setup and are rejected here.
    ///
    /// Audio is disabled because [`FrameSource`] delivers images only. File start-time and frame-offset settings are unavailable; [`Self::window`] with `start == 0.0` (e.g. [`ProcessingWindow::until`]) converts duration to a frame limit using the source rate, and [`Self::max_frames`] limits the number of images processed.
    pub fn from_source(
        source: impl FrameSource + 'static,
        calibration: reco_core::calibration::Calibration,
        output: impl AsRef<Path>,
    ) -> Self {
        Self::new_inner(
            JobSource::Supplied(Box::new(source)),
            CalibrationSource::Memory(Box::new(calibration)),
            output.as_ref().to_path_buf(),
            AudioMode::Disabled,
        )
    }

    fn new_inner(
        source: JobSource,
        calibration: CalibrationSource,
        output: PathBuf,
        audio: AudioMode,
    ) -> Self {
        Self {
            source,
            calibration,
            auxiliary_inputs: Vec::new(),
            output,
            codec: None,
            quality: Quality::default(),
            container: None,
            audio,
            resolution: None,
            native_panorama: None,
            fixed_pose: None,
            encoder_name: None,
            encoder_device: None,
            preset: None,
            stream_url: None,
            metadata_comment: None,
            window: ProcessingWindow::full(),
            max_frames: None,
            sync_offset: None,
            blend_width: None,
            seam_offset: None,
            show_seam_line: false,
            output_chart: None,
            on_progress: None,
            on_finalizing: None,
            on_stream_ready: None,
            session_hooks: Vec::new(),
            replay_recording: None,
            force_cpu_decode: false,
            cpu_stitch: false,
            lookahead_secs: 0.0,
            lookahead_memory_bytes: None,
            events_path: None,
        }
    }

    // ── Output settings ──

    /// Set the output video codec. With automatic encoder selection, the
    /// default is 8-bit H.264 for SDR or 10-bit HEVC Main 10 for HDR.
    /// HDR requires HEVC Main 10 and is incompatible with FLV and RTMP.
    pub fn codec(mut self, codec: Codec) -> Self {
        self.codec = Some(codec);
        self
    }

    /// Set the output quality selection.
    pub fn quality(mut self, quality: Quality) -> Self {
        self.quality = quality;
        self
    }

    /// Set the output container format.
    pub fn container(mut self, container: Container) -> Self {
        self.container = Some(container);
        self
    }

    /// Set the output resolution. Default: 1920x1080.
    pub fn resolution(mut self, width: u32, height: u32) -> Self {
        self.resolution = Some((width, height));
        self.native_panorama = None;
        self
    }

    /// Derive the output dimensions and fixed pose from the calibration's
    /// native panorama geometry. Optional `max_width` scales the output down
    /// proportionally while preserving the native aspect ratio.
    pub fn native_panorama(mut self, max_width: Option<u32>) -> Self {
        self.native_panorama = Some(max_width);
        self.resolution = None;
        self.fixed_pose = None;
        self
    }

    /// Lock rendering to a fixed virtual-camera pose (for example, a precomputed
    /// [`reco_core::projection::FittedMap::perspective_pose`]).
    pub fn fixed_pose(mut self, pose: reco_core::geometry::RenderPose) -> Self {
        self.fixed_pose = Some(pose);
        self.native_panorama = None;
        self
    }

    /// Set the audio mode. Default: copy audio from the first input.
    pub fn audio(mut self, mode: AudioMode) -> Self {
        self.audio = mode;
        self
    }

    /// Force a specific encoder by name (e.g. `"h264_nvenc"`, `"libx264"`).
    pub fn encoder_name(mut self, name: impl Into<String>) -> Self {
        self.encoder_name = Some(name.into());
        self
    }

    /// Select a device for the named encoder: VAAPI render node or NVENC GPU index.
    pub fn encoder_device(mut self, device: impl Into<String>) -> Self {
        self.encoder_device = Some(device.into());
        self
    }

    /// Override the encoder preset string (passed through to the encoder).
    pub fn preset(mut self, preset: impl Into<String>) -> Self {
        self.preset = Some(preset.into());
        self
    }

    /// Also publish the recording's encoded packets to RTMP/RTMPS at media speed.
    /// Requires FFmpeg 8+, H.264 and AAC/MP3 source audio; absent audio produces a silent AAC track on the stream.
    /// A bounded, lossy transport FIFO isolates network stalls from recording. Failures do not reconnect.
    /// Observe failures with [`Self::on_stream_ready`] and [`StitchResult::stream_status`].
    pub fn stream_to(mut self, url: impl Into<String>) -> Self {
        self.stream_url = Some(url.into());
        self
    }

    /// Embed free-form text (such as a JSON snapshot of export settings) in the
    /// output container's `comment` metadata tag, readable via
    /// `ffprobe -show_entries format_tags`. `None` (default) writes no tag.
    pub fn metadata_comment(mut self, comment: impl Into<String>) -> Self {
        self.metadata_comment = Some(comment.into());
        self
    }

    // ── Processing window ──

    /// Set the source processing window `[start, end)` in seconds.
    ///
    /// Default: [`ProcessingWindow::full()`] (the entire source timeline).
    /// Both video frame selection and audio passthrough resolve their trim from
    /// this window at the source frame rate, so audio and video origins stay
    /// locked to the same frame boundary.
    pub fn window(mut self, window: ProcessingWindow) -> Self {
        self.window = window;
        self
    }

    /// Hard cap on the number of output frames. Default: no limit.
    ///
    /// Applied after the processing window: if the window implies 900 frames
    /// but `max_frames` is 300, only 300 are produced.
    pub fn max_frames(mut self, n: u64) -> Self {
        self.max_frames = Some(n);
        self
    }

    /// Override the temporal sync offset between cameras (frames).
    /// Positive: right camera started first. Negative: left started first.
    /// Default: use the value from calibration.
    pub fn sync_offset(mut self, frames: i64) -> Self {
        self.sync_offset = Some(frames);
        self
    }

    /// Override the calibration's saved angular Voronoi seam blend half-width (radians, `0.0..=0.5`).
    /// When not called, the calibration document's value is used.
    pub fn blend_width(mut self, blend: f32) -> Self {
        self.blend_width = Some(blend);
        self
    }

    /// Override the calibration's saved angular Voronoi seam bias (radians, `-0.5..=0.5`)
    /// for 2-camera rigs. When not called, the calibration document's value is used.
    pub fn seam_offset(mut self, offset: f32) -> Self {
        self.seam_offset = Some(offset);
        self
    }

    /// Draw a debug line at the exact seam position (offset included).
    /// Pure visualization aid for tuning calibration; has no effect on the
    /// blend math itself. Off by default.
    pub fn show_seam_line(mut self, show: bool) -> Self {
        self.show_seam_line = show;
        self
    }

    /// Override the output projection chart (`Panini` or `Equirectangular`) for
    /// every rendered frame of this job.
    pub fn output_chart(mut self, chart: reco_core::projection::SphericalMap) -> Self {
        self.output_chart = Some(chart);
        self
    }

    // ── Replay recording (stacked-video) ──

    /// Record pre-stitch source frames to a stacked-video file at
    /// `path` while the job runs. The file is a grid-layout video
    /// (vertical stack for the default N=2 layout) that can be read
    /// back via [`crate::stacked_video::source::StackedSource`] for
    /// professional replay, web panorama generation, or cloud
    /// deployment.
    ///
    /// Defaults to 8-bit H.264 in Matroska with a 30-frame GOP. See
    /// [`crate::stacked_video::encoder::StackedEncoderConfig`] for
    /// the full default and use [`Self::replay_recording_config`]
    /// to override.
    ///
    /// Recording is best-effort and never fails the stitch run: if
    /// the encoder can't keep up, the replay file gracefully stops
    /// recording while the stitch output completes.
    ///
    /// # Pack path
    ///
    /// At [`Self::run`] time, `StitchJob` picks between two pack
    /// paths based on whether the source delivers frames on CPU or
    /// GPU. The choice is logged explicitly once per run so it's
    /// never a silent decision:
    ///
    /// - **GPU path** (`source.is_gpu_resident() == true`): the
    ///   stacked-video compute shader packs the same GPU textures
    ///   the stitch pipeline samples, then triple-buffers a
    ///   readback of the packed atlas. Used by NVDEC zero-copy
    ///   today; Metal / Jetson ISP will follow the same path once
    ///   wired. No extra upload, no CPU memcpy.
    /// - **CPU path** (default for software-decoded YUV): wraps
    ///   the source in
    ///   [`crate::stacked_video::replay::ReplayRecordingSource`]
    ///   which packs YUV planes on the CPU. Uploading them just
    ///   to pack would lose to this path.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// StitchJob::new(["left.mp4", "right.mp4"], "match.json", "out.mp4")
    ///     .with_replay_recording("replay.mkv")
    ///     .run(&interrupted)?;
    /// ```
    pub fn with_replay_recording(mut self, path: impl AsRef<Path>) -> Self {
        self.replay_recording = Some(ReplayRecordingConfig {
            path: path.as_ref().to_path_buf(),
            encoder_config: Box::new(
                crate::stacked_video::encoder::StackedEncoderConfig::default(),
            ),
            scale: None,
        });
        self
    }

    /// Deliver decoded frames in CPU memory instead of using GPU zero-copy, for consumers such as CPU detectors.
    ///
    /// Hardware decoding may still be used with a transfer to CPU memory. [`Self::cpu`] selects software decoding and rendering together. This setting does not reconfigure a caller-supplied source.
    pub fn force_cpu_decode(mut self) -> Self {
        self.force_cpu_decode = true;
        self
    }

    /// Stitch on the CPU executor: software render + CPU decode, no
    /// GPU initialized. Implies [`Self::force_cpu_decode`] (there is
    /// no GPU to decode into).
    /// A caller-supplied source keeps its own acquisition/decoder configuration.
    /// CPU stitching only supports 8-bit output and rejects HDR export.
    pub fn cpu(mut self) -> Self {
        self.cpu_stitch = true;
        self
    }

    /// Set the lookahead buffer depth in seconds.
    pub fn lookahead(mut self, seconds: f64) -> Self {
        self.lookahead_secs = seconds;
        self
    }

    /// Override the retained lookahead image allowance in bytes.
    ///
    /// Without an override, the application selects an allowance at run time.
    /// This is not a total process-memory limit. Zero rejects enabled lookahead.
    pub fn lookahead_memory_limit(mut self, bytes: usize) -> Self {
        self.lookahead_memory_bytes = Some(bytes);
        self
    }

    /// Protect an application input such as a loaded calibration or detector model from export writers.
    pub fn protect_input(mut self, path: impl AsRef<Path>) -> Self {
        self.auxiliary_inputs.push(path.as_ref().to_owned());
        self
    }

    /// Record pipeline events (detections, filter decisions, pan
    /// decisions) to a JSONL file for offline analysis.
    pub fn events(mut self, path: impl AsRef<Path>) -> Self {
        self.events_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Downscale replay recording on the GPU. Width must be divisible by four and height even.
    /// The CPU executor ignores this setting. Call after [`Self::with_replay_recording`].
    pub fn with_replay_scale(mut self, width: u32, height: u32) -> Self {
        if let Some(ref mut cfg) = self.replay_recording {
            cfg.scale = Some((width, height));
        } else {
            log::warn!(
                "with_replay_scale({width}x{height}) called without with_replay_recording \
                 - ignored; call with_replay_recording(path) first"
            );
        }
        self
    }

    /// Override the encoder configuration used for replay recording.
    /// Only meaningful in combination with [`Self::with_replay_recording`].
    pub fn replay_recording_config(
        mut self,
        config: crate::stacked_video::encoder::StackedEncoderConfig,
    ) -> Self {
        if let Some(ref mut cfg) = self.replay_recording {
            *cfg.encoder_config = config;
        } else {
            log::warn!("replay_recording_config called without with_replay_recording - ignored");
        }
        self
    }

    // ── Callbacks ──

    /// Set a progress callback. Called periodically during processing.
    pub fn on_progress(mut self, cb: impl FnMut(&FrameProgress) + Send + 'static) -> Self {
        self.on_progress = Some(Box::new(cb));
        self
    }

    /// Hook called after frame processing ends and before encoder finalization and source teardown.
    pub fn on_finalizing(mut self, cb: impl FnOnce() + Send + 'static) -> Self {
        self.on_finalizing = Some(Box::new(cb));
        self
    }

    /// Receive a read-only stream monitor before processing starts, including if optional streaming could not open.
    /// The hook runs on the job thread only when streaming was requested. The monitor can be polled from another thread.
    pub fn on_stream_ready(
        mut self,
        cb: impl FnOnce(crate::ffmpeg::encoder::StreamMonitor) + Send + 'static,
    ) -> Self {
        self.on_stream_ready = Some(Box::new(cb));
        self
    }

    /// Hook called after the session is created but before output creation and the frame loop.
    /// An error aborts setup and prevents subsequent hooks from running.
    ///
    /// Use this to attach a detector, director, or other session configuration
    /// that requires access to the session and source metadata (dimensions, fps).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use reco_autocam::{AutocamConfig, TrackingMode};
    /// use reco_io::{SourceSpec, StitchJob};
    ///
    /// StitchJob::new(
    ///     SourceSpec::stereo_files("left.mp4", "right.mp4"),
    ///     "match.json",
    ///     "out.mp4",
    /// )
    ///     .on_session(|session, source| {
    ///         let config = AutocamConfig::new("model.onnx")
    ///             .with_tracking_mode(TrackingMode::Field)
    ///             .with_detection_interval(3);
    ///         let active = reco_autocam::setup_autocam(session, &config, source.info().fps as f32, source.is_gpu_resident())
    ///             .map_err(|error| reco_io::stitch_job::StitchError::Other(error.to_string()))?;
    ///         if !active {
    ///             return Err(reco_io::stitch_job::StitchError::Other("tracking unavailable".into()));
    ///         }
    ///         Ok(())
    ///     })
    ///     .run(&interrupted)?;
    /// ```
    pub fn on_session(
        mut self,
        cb: impl FnOnce(&mut StitchSession, &dyn FrameSource) -> Result<(), StitchError>
        + Send
        + 'static,
    ) -> Self {
        self.session_hooks.push(Box::new(cb));
        self
    }

    // ── Execute ──

    /// Run the stitching job.
    ///
    /// This is a blocking call that processes all frames (or until the
    /// interrupt flag is set). Returns a [`StitchResult`] with statistics.
    pub fn run(mut self, interrupted: &Arc<AtomicBool>) -> Result<StitchResult, StitchError> {
        let mut destinations = vec![ffmpeg_file_path(&self.output)];
        destinations.extend(self.events_path.as_deref());
        destinations.extend(
            self.replay_recording
                .as_ref()
                .map(|cfg| ffmpeg_file_path(&cfg.path)),
        );
        let mut sources = std::mem::take(&mut self.auxiliary_inputs);
        if let JobSource::Spec(spec) = &self.source {
            for path in spec.file_paths() {
                sources.push(ffmpeg_file_path(path).to_owned());
            }
        }
        if let CalibrationSource::File(path) = &self.calibration {
            sources.push(path.clone());
        }
        for (index, destination) in destinations.iter().enumerate() {
            if destination.is_symlink() && !destination.exists() {
                return Err(StitchError::Other(
                    "output symlink has no accessible target".into(),
                ));
            }
            for other in destinations[..index]
                .iter()
                .copied()
                .chain(sources.iter().map(|p| p.as_path()))
            {
                if paths_collide(destination, other) {
                    return Err(StitchError::Other(
                        "input, event, replay and output paths must be distinct".into(),
                    ));
                }
            }
        }
        let container = self.resolved_container();
        if self.encoder_device.is_some() && self.encoder_name.is_none() {
            return Err(StitchError::Other(
                "encoder device selection requires a named encoder".into(),
            ));
        }
        crate::init();
        let start = std::time::Instant::now();

        // Load calibration
        let mut cal = match self.calibration {
            CalibrationSource::File(ref path) => {
                reco_core::calibration::Calibration::from_file(path)
                    .map_err(|e| StitchError::Calibration(format!("{e}")))?
            }
            CalibrationSource::Memory(cal) => {
                cal.validate()
                    .map_err(|e| StitchError::Calibration(format!("{e}")))?;
                *cal
            }
        };
        self.source
            .validate_options(self.window, self.sync_offset, &self.audio)?;
        let supports_frame_sync = self.source.supports_frame_sync();
        let spec_sync = self.source.spec_sync();
        let effective_sync = if supports_frame_sync {
            let base = match spec_sync {
                Some(sync) => sync,
                None => cal
                    .frame_sync()
                    .map_err(|e| StitchError::Calibration(format!("{e}")))?,
            };
            match self.sync_offset {
                Some(offset) => FrameSync::new(offset, base.drift_ppm())
                    .map_err(|e| StitchError::Calibration(format!("{e}")))?,
                None => base,
            }
        } else {
            FrameSync::ZERO
        };
        if supports_frame_sync
            && self.sync_offset.is_none()
            && spec_sync.is_none()
            && cal.sync_offset != 0
        {
            log::info!(
                "Sync offset: {} frames (from calibration)",
                effective_sync.offset()
            );
        }
        if supports_frame_sync && effective_sync.drift_ppm() != 0.0 {
            log::info!(
                "Sync drift compensation: {:+.2} ppm (camera 1 relative to camera 0)",
                effective_sync.drift_ppm()
            );
        }

        // Input arity must match the calibration's logical camera count before any
        // decoder spins up (StackedSource declares `layout.camera_count() == N`).
        let camera_count = cal.projection.camera_count();
        if self.source.camera_count() != camera_count {
            return Err(StitchError::Other(format!(
                "this calibration's projection consumes {camera_count} camera(s), \
                 but {} were given",
                self.source.camera_count()
            )));
        }
        if let Some(blend) = self.blend_width
            && (!blend.is_finite() || !(0.0..=0.5).contains(&blend))
        {
            return Err(StitchError::Calibration(format!(
                "blend_width must be finite and in [0.0, 0.5], got {blend}"
            )));
        }
        if let Some(offset) = self.seam_offset {
            let limit = reco_core::projection::SEAM_OFFSET_RANGE;
            if !offset.is_finite() || !(-limit..=limit).contains(&offset) {
                return Err(StitchError::Calibration(format!(
                    "seam_offset must be finite and in [{}, {}], got {offset}",
                    -limit, limit
                )));
            }
        }
        if let Some(chart) = self.output_chart {
            chart
                .validate()
                .map_err(|e| StitchError::Calibration(e.to_string()))?;
            if self.native_panorama.is_some() || self.fixed_pose.is_some() {
                return Err(StitchError::Other(
                    "output_chart cannot be combined with native_panorama or fixed_pose".into(),
                ));
            }
        }
        let (out_w, out_h, resolved_fixed_pose) = if let Some(max_width) = self.native_panorama {
            let native = cal
                .fit_map(reco_core::projection::FitMapRequest::Perspective, max_width)
                .map_err(|e| StitchError::Calibration(e.to_string()))?;
            let pose = native
                .perspective_pose()
                .expect("perspective fit yields RenderPose");
            log::info!(
                "Native panorama: {}x{} (yaw={:.2} deg, pitch={:.2} deg, vfov={:.2} deg)",
                native.width,
                native.height,
                pose.yaw.to_degrees(),
                pose.pitch.to_degrees(),
                pose.fov_degrees,
            );
            (native.width, native.height, Some(pose))
        } else {
            let (w, h) = self.resolution.unwrap_or((1920, 1080));
            if self.resolution.is_none() {
                log::info!("Output resolution not specified, defaulting to {w}x{h}");
            }
            (w, h, self.fixed_pose)
        };
        let preflight_encoder = |bit_depth: BitDepth| -> Result<(), StitchError> {
            let delivery_format = match bit_depth {
                BitDepth::Eight => reco_core::sink::DeliveryFormat::Nv12,
                BitDepth::Ten => reco_core::sink::DeliveryFormat::P010,
            };
            let (enc_w, enc_h) = delivery_format.viewport_dims(out_w, out_h);
            if enc_w == 0 || enc_h == 0 {
                return Err(StitchError::Encoder(reco_core::sink::SinkError::Init {
                    reason: format!(
                        "output dimensions {out_w}x{out_h} are too small for {delivery_format:?} delivery (aligned size {enc_w}x{enc_h})"
                    ),
                }));
            }
            let preflight_config = crate::ffmpeg::encoder::EncoderConfig {
                encoder_name: self.encoder_name.clone(),
                device: self.encoder_device.clone(),
                software_only: self.cpu_stitch,
                codec: self.codec,
                bit_depth,
                quality: self.quality,
                preset: self.preset.clone(),
                container,
                stream_url: self.stream_url.clone(),
                ..Default::default()
            };
            crate::ffmpeg::encoder::VideoEncoder::preflight_dimensions(
                enc_w,
                enc_h,
                &preflight_config,
            )
            .map_err(|e| {
                StitchError::Encoder(reco_core::sink::SinkError::Init {
                    reason: e.to_string(),
                })
            })
        };
        // When the codec or encoder is already fixed (or CPU stitching rules out
        // 10-bit HDR auto-HEVC), fail on unsupported output dimensions before
        // initializing the GPU or opening input videos.
        if self.codec.is_some() || self.encoder_name.is_some() || self.cpu_stitch {
            preflight_encoder(BitDepth::Eight)?;
        }
        #[cfg(feature = "gpu")]
        let gpu = if self.cpu_stitch {
            log::info!("CPU stitch: software render + software decode");
            None
        } else {
            let gpu = reco_core::gpu::GpuContext::new_blocking()?;
            let max_dim = gpu.max_texture_dimension_2d();
            if out_w > max_dim || out_h > max_dim {
                return Err(StitchError::Other(format!(
                    "output dimensions {out_w}x{out_h} exceed GPU max_texture_dimension_2d ({max_dim}); use --max-width {max_dim} or render with --cpu"
                )));
            }
            Some(gpu)
        };
        let audio_source = self.source.audio_paths(&self.audio);
        let opened = self.source.open(
            effective_sync,
            self.cpu_stitch,
            self.force_cpu_decode,
            #[cfg(feature = "gpu")]
            gpu.as_ref(),
            interrupted,
            &self.audio,
        )?;
        let source_color = opened.color_metadata();
        if !source_color.is_empty() {
            log::info!("Source colour metadata: {source_color}");
        }
        let bit_depth = if source_color.is_hdr() {
            BitDepth::Ten
        } else {
            BitDepth::Eight
        };
        if bit_depth == BitDepth::Ten {
            #[cfg(feature = "gpu")]
            let gpu_rendering = gpu.is_some();
            #[cfg(not(feature = "gpu"))]
            let gpu_rendering = false;
            if !gpu_rendering {
                return Err(StitchError::Other(
                    "10-bit HDR export requires GPU rendering (CPU stitching only supports 8-bit output)".into(),
                ));
            }
            if self.codec.is_some_and(|codec| codec != Codec::HEVC) {
                return Err(StitchError::Other(
                    "10-bit HDR export requires HEVC Main 10".into(),
                ));
            }
            log::info!("Selected 10-bit HDR delivery (P010LE, HEVC Main 10)");
        }
        // Re-check encoder dimension limits with the resolved bit depth before
        // creating any session or output files (auto-codec picks H.264 for SDR
        // and HEVC Main 10 for HDR).
        preflight_encoder(bit_depth)?;
        let info = opened.info();
        let fps_rational = info.fps_rational.ok_or_else(|| StitchError::Other(
            "video frame rate is unknown for one or more inputs; cannot export with reliable timing".into()
        ))?;
        let fps = info.fps;
        let resolved_window = self.window.resolve(fps)?;

        if self.replay_recording.is_some()
            && (info.layout.is_packed()
                || info
                    .stream_sizes()
                    .windows(2)
                    .any(|pair| pair[0] != pair[1]))
        {
            return Err(StitchError::Other(
                "stacked replay requires separate equal camera dimensions".into(),
            ));
        }
        let decode_mode = opened.decode_mode().to_string();

        // Build session. Seam settings live on the calibration; explicit job
        // overrides replace them, otherwise the saved values render as-is.
        // Seamless topologies (mono surfaces and 1-cam rigs) have no seam to configure.
        match (self.blend_width, &mut cal.projection) {
            (Some(blend), reco_core::calibration::Projection::CameraRig(rig))
                if rig.cameras.len() >= 2 =>
            {
                log::info!(
                    "seam blend: overriding calibration value {} with {blend}",
                    rig.blend_width_rad
                );
                rig.blend_width_rad = blend;
            }
            (Some(blend), _) => {
                log::warn!("seam blend override {blend} ignored: this projection has no seam");
            }
            (None, proj) if proj.has_seam() => {
                log::info!("seam blend: using calibration value {}", proj.blend_width());
            }
            (None, _) => {}
        }
        match (self.seam_offset, &mut cal.projection) {
            (Some(offset), reco_core::calibration::Projection::CameraRig(rig))
                if rig.cameras.len() == 2 =>
            {
                let prev = (rig.cameras[0].seam_bias_rad - rig.cameras[1].seam_bias_rad) as f32;
                log::info!("seam offset: overriding calibration value {prev} with {offset}");
                rig.cameras[0].seam_bias_rad = f64::from(offset);
                rig.cameras[1].seam_bias_rad = 0.0;
            }
            (Some(offset), reco_core::calibration::Projection::CameraRig(rig))
                if rig.cameras.len() > 2 =>
            {
                log::warn!(
                    "scalar seam offset override {offset} ignored for {}-camera rig; \
                     set per-camera seam_bias_rad in calibration JSON",
                    rig.cameras.len()
                );
            }
            (Some(offset), _) => {
                log::warn!("seam offset override {offset} ignored: this projection has no seam");
            }
            (None, proj) if proj.has_seam() => {
                log::info!(
                    "seam offset: using calibration value {}",
                    proj.seam_offset()
                );
            }
            (None, _) => {}
        }
        let viewport_size = ViewportSize {
            width: out_w,
            height: out_h,
        };
        let cpu_session = |cal| -> Result<_, StitchError> {
            let executor = reco_core::stitch::CpuExecutor::new(
                cal,
                viewport_size.clone(),
                info.layout.clone(),
                false,
            )
            .map_err(|e| StitchError::Other(format!("CPU executor: {e}")))?;
            Ok(StitchSession::with_executor(
                reco_core::stitch::Executor::Cpu(Box::new(executor)),
            )?)
        };
        // Declare the owned source first so the session releases its sinks
        // and pending GPU work before source teardown, including during unwind.
        let mut source;
        let gpu_name;
        #[cfg(feature = "gpu")]
        let mut session = match gpu {
            Some(gpu) => {
                gpu_name = gpu.gpu_name().to_string();
                let session_config = reco_core::session::types::SessionConfig {
                    calibration: cal,
                    viewport_size,
                    stream_layout: info.layout.clone(),
                    output_format: match bit_depth {
                        BitDepth::Eight => reco_core::gpu::OutputFormat::Rgba8Unorm,
                        BitDepth::Ten => reco_core::gpu::OutputFormat::Rgb10a2Unorm,
                    },
                    input_format: opened.input_format(),
                };
                reco_core::session::StitchSession::with_gpu(gpu, session_config)?
            }
            None => {
                gpu_name = "software (CPU)".to_string();
                cpu_session(cal)?
            }
        };

        #[cfg(not(feature = "gpu"))]
        let mut session = {
            gpu_name = "software (CPU)".to_string();
            cpu_session(cal)?
        };

        session.set_show_seam_line(self.show_seam_line);
        if let Some(chart) = self.output_chart {
            session.set_output_chart_override(Some(chart))?;
        }
        if let Some(pose) = resolved_fixed_pose {
            session.set_fixed_pose(Some(pose));
        }

        session.telemetry_mut().set_gpu_name(gpu_name.clone());
        session.telemetry_mut().set_decode_mode(decode_mode.clone());

        let live_audio = opened.audio();
        let audio_camera_fps = match self.audio {
            AudioMode::CopyFrom(camera) => opened.camera_fps(camera).unwrap_or(fps),
            AudioMode::Disabled => fps,
        };
        let file_source = opened.is_seekable();
        source = opened.into_frame_source();
        let output_color = reco_core::render::color::YuvColor::delivery(source.yuv_color().matrix);

        let start_frame = resolved_window.start_frame();
        let setup_result = (|| -> Result<_, StitchError> {
            for hook in self.session_hooks.drain(..) {
                hook(&mut session, source.as_ref())?;
            }

            if session.core().constrained_look() {
                session
                    .core_mut()
                    .prepare_coverage()
                    .map_err(|error| StitchError::Other(error.to_string()))?;
            }

            // Set the file timeline before starting workers after GPU setup.
            if file_source && start_frame > 0 {
                source.seek(start_frame)?;
            }
            // Start decode threads now that hooks (ORT/DML init) have completed.
            source.start_decoding();

            // Attach JSONL event sink if requested.
            if let Some(ref events_path) = self.events_path {
                let sink = crate::jsonl_sink::JsonlSink::create(events_path).map_err(|e| {
                    StitchError::Other(format!("could not create requested event file: {e}"))
                })?;
                session.set_event_sink(Box::new(sink));
            }

            // Create encoder with optional audio passthrough.
            // Camera 0 is the unslipped reference timeline so CopyFrom(0) stays
            // clock-locked to output video across multi-hour drift-compensated exports.
            // CopyFrom(1) aligns its window origin to camera 1's slipped start frame,
            // though raw packet copy from camera 1 is not resampled.
            let audio_start_frame = match self.audio {
                AudioMode::CopyFrom(camera) if supports_frame_sync => effective_sync
                    .camera_frame(2, camera, start_frame)
                    .ok_or(ProcessingWindowError::FrameOverflow { fps })?,
                _ => start_frame,
            };
            if supports_frame_sync
                && matches!(self.audio, AudioMode::CopyFrom(1))
                && effective_sync.drift_ppm() != 0.0
            {
                log::warn!(
                    "Passthrough audio from camera 1 is not resampled and may drift at {:+.1} ppm \
                     relative to camera 0's reference video clock; select camera 0 audio for drift-locked A/V sync",
                    effective_sync.drift_ppm()
                );
            }
            let audio_window =
                resolved_window.audio_window_from_frame(audio_start_frame, audio_camera_fps)?;

            let enc_config = crate::ffmpeg::encoder::EncoderConfig {
                encoder_name: self.encoder_name.clone(),
                device: self.encoder_device.clone(),
                software_only: self.cpu_stitch,
                codec: self.codec,
                bit_depth,
                quality: self.quality,
                preset: self.preset.clone(),
                audio_source,
                audio_window,
                container,
                gop_size: self
                    .stream_url
                    .as_ref()
                    .map(|_| (fps * 2.0).round().max(1.0) as u32),
                stream_url: self.stream_url.take(),
                interrupted: Some(interrupted.clone()),
                network_timeout: None,
                color_metadata: source_color,
                metadata_comment: self.metadata_comment.clone(),
                low_latency: false,
            };
            let (enc_w, enc_h) = session.delivery_dims();
            if (enc_w, enc_h) != (out_w, out_h) {
                log::info!(
                    "Encoder delivery dimensions adjusted from {out_w}x{out_h} to {enc_w}x{enc_h} for {:?} alignment",
                    session.delivery_format()
                );
            }
            let encoder = crate::adapters::FfmpegFileEncoder::with_live_audio(
                &self.output,
                enc_w,
                enc_h,
                (fps_rational.0, fps_rational.1),
                &enc_config,
                live_audio,
                output_color,
            )?;
            let enc_name = encoder.encoder_name().to_string();
            let stream_monitor = encoder.stream_monitor();
            if let Some(monitor) = &stream_monitor
                && let Some(callback) = self.on_stream_ready.take()
            {
                callback(monitor.clone());
            }
            session.telemetry_mut().set_encoder_name(enc_name.clone());
            session.add_sink(
                Box::new(encoder),
                reco_core::session::SinkOptions::threaded(2),
            )?;

            // Sample the allowance after inference and output resources are initialized.
            if self.lookahead_secs > 0.0 {
                let frames = (self.lookahead_secs * info.fps).round() as usize;
                let budget = match source.is_gpu_resident() {
                    #[cfg(feature = "gpu")]
                    true => crate::lookahead::native_image_budget(
                        session.core().gpu(),
                        self.lookahead_memory_bytes,
                    ),
                    _ => crate::lookahead::image_budget(self.lookahead_memory_bytes),
                }
                .map_err(StitchError::Other)?;
                session.set_lookahead(frames, budget);
            }

            if let Some(ref mut cfg) = self.replay_recording {
                if cfg.encoder_config.inner.encoder_name.is_none() {
                    // Match the primary hardware family when useful. The replay
                    // config still selects its own codec and 8-bit input.
                    cfg.encoder_config.inner.encoder_name =
                        crate::ffmpeg::encoder::VideoEncoder::replay_encoder_name(&enc_name)
                            .map(String::from);
                }
                crate::stacked_video::replay::configure_replay_color(
                    &mut cfg.encoder_config,
                    source.as_ref(),
                    source_color,
                )
                .map_err(|e| StitchError::Other(format!("replay recording color: {e}")))?;
                if cfg.encoder_config.fps.is_none() {
                    cfg.encoder_config.fps = Some(fps_rational);
                    log::info!(
                        "replay recording follows the source rate {}/{}",
                        fps_rational.0,
                        fps_rational.1
                    );
                }
            }

            if !file_source {
                for skipped in 0..start_frame {
                    if source.next_frame()?.is_none() {
                        log::warn!("source ended during skip at frame {skipped}/{start_frame}");
                        break;
                    }
                }
            }

            // Compute frame limit from the resolved window and max_frames.
            let frame_limit = match (resolved_window.frame_count(), self.max_frames) {
                (Some(window_frames), Some(mf)) => {
                    let limit = window_frames.min(mf);
                    if limit == mf {
                        log::info!("frame limit: {limit} (from max_frames)");
                    } else {
                        log::info!(
                            "frame limit: {limit} (from processing window end {:.2}s)",
                            self.window.end().unwrap()
                        );
                    }
                    limit
                }
                (Some(window_frames), None) => {
                    log::info!(
                        "frame limit: {window_frames} (from processing window end {:.2}s)",
                        self.window.end().unwrap()
                    );
                    window_frames
                }
                (None, Some(mf)) => {
                    log::info!("frame limit: {mf} (from max_frames)");
                    mf
                }
                (None, None) => u64::MAX,
            };

            // Replay starts after skipped frames, on the same output window.
            let replay_encoder = if let Some(cfg) = self.replay_recording.take() {
                if session.core().calibration().projection.camera_count() != 2
                    || info.layout.is_packed()
                    || !matches!(info.stream_sizes(), [left, right] if left == right)
                {
                    return Err(StitchError::Other(
                        "stacked replay requires two cameras with separate equal-sized streams"
                            .into(),
                    ));
                }
                // Pack-path selection. GPU-resident sources (NVDEC
                // zero-copy, future Metal / Jetson ISP) send frames
                // through `submit_render_output`; the session's
                // zero-copy driver now taps the pack shader directly
                // against those shared textures (post-#270 wiring in
                // reco-core). CPU-resident sources continue through
                // the `ReplayRecordingSource` decorator: uploading
                // just-to-pack would lose to a straight CPU memcpy.
                //
                // Both arms log the decision explicitly so the pack
                // path is never a silent choice.
                match source.is_gpu_resident() {
                    #[cfg(feature = "gpu")]
                    true => {
                        // Resolve the output tile size. `scale` is the
                        // per-tile dims after downscale; the layout stays
                        // sized by the source tile dims (layout.capacity
                        // is N, atlas h = output.height * rows).
                        let first_stream = info.stream_sizes()[0];
                        let (out_w, out_h) = cfg.scale.unwrap_or(first_stream);
                        use reco_core::gpu::yuv_stack_packer::{OutputTileSize, StackGridLayout};

                        let layout = StackGridLayout::vstack(out_w, out_h, 2).ok_or_else(|| {
                            let (source_w, source_h) = first_stream;
                            StitchError::Other(format!(
                                "GPU stacked replay: replay tile dims {out_w}x{out_h} are not YUV420P-aligned \
                                 (width must be divisible by 4, height must be even). Source: {source_w}x{source_h}",
                            ))
                        })?;
                        let output_size = if cfg.scale.is_some() {
                            OutputTileSize::scaled(out_w, out_h)
                        } else {
                            OutputTileSize::unscaled(out_w, out_h)
                        };
                        session
                            .enable_gpu_stacked_replay(layout, output_size)
                            .map_err(|e| {
                                StitchError::Other(format!("enable GPU stacked replay: {e}"))
                            })?;
                        let (atlas_w, atlas_h) = session.stacked_atlas_dims().ok_or_else(|| {
                            StitchError::Other(
                                "stacked_atlas_dims returned None right after enable; internal bug"
                                    .into(),
                            )
                        })?;
                        let recorder = crate::stacked_video::replay::session_gpu_recorder(
                            &cfg.path,
                            *cfg.encoder_config,
                            atlas_w,
                            atlas_h,
                        )
                        .map_err(|e| {
                            StitchError::Other(format!("open GPU replay recorder: {e}"))
                        })?;
                        session.set_stacked_gpu_recorder(recorder);
                        let scale_note = if cfg.scale.is_some() {
                            format!(
                                " [A19 downscale: source {}x{} -> tile {}x{}]",
                                first_stream.0, first_stream.1, out_w, out_h
                            )
                        } else {
                            String::new()
                        };
                        log::info!(
                            "reco-io: replay pack path = GPU (source GPU-resident; tile {}x{}, N=2, atlas {}x{}){} -> {}",
                            out_w,
                            out_h,
                            atlas_w,
                            atlas_h,
                            scale_note,
                            cfg.path.display(),
                        );
                        None
                    }
                    _ => {
                        let first_stream = info.stream_sizes()[0];
                        if cfg.scale.is_some() {
                            log::warn!(
                                "reco-io: --replay-scale requested on a CPU-resident source, but the \
                             CPU ReplayRecordingSource decorator doesn't support downscale today. \
                             Recording at source dims {}x{} instead. Use a GPU-resident source \
                             (zero-copy NVDEC) or disable --replay-scale.",
                                first_stream.0,
                                first_stream.1,
                            );
                        }
                        log::info!(
                            "reco-io: replay pack path = CPU (source CPU-resident; ReplayRecordingSource decorator, tile {}x{}, N=2) -> {}",
                            first_stream.0,
                            first_stream.1,
                            cfg.path.display(),
                        );
                        Some(
                            ReplayRecordingSource::open_encoder(
                                source.as_ref(),
                                &cfg.path,
                                *cfg.encoder_config,
                            )
                            .map_err(|e| {
                                StitchError::Other(format!("replay recording open: {e}"))
                            })?,
                        )
                    }
                }
            } else {
                None
            };
            Ok((enc_name, stream_monitor, frame_limit, replay_encoder))
        })();
        let (enc_name, stream_monitor, frame_limit, replay_encoder) = match setup_result {
            Ok(setup) => setup,
            Err(error) => {
                // Keep the source alive through sink shutdown, including a failed replay open.
                if let Err(finish_error) = session.finish() {
                    log::warn!("output finalization also failed: {finish_error}");
                }
                return Err(error);
            }
        };
        if let Some(encoder) = replay_encoder {
            source = Box::new(ReplayRecordingSource::with_encoder(source, encoder));
        }
        let run_result = session.run(
            source.as_mut(),
            frame_limit,
            interrupted,
            self.on_progress.take(),
        );

        if let Some(cb) = self.on_finalizing.take() {
            cb();
        }

        // GPU-path finalize: drop the atlas recorder (its `finish`
        // closes the encoder file) before `session.finish()` so
        // the replay file lands before the main encoder's trailer.
        // No-op when the GPU path wasn't selected.
        #[cfg(feature = "gpu")]
        session.clear_stacked_gpu_recorder();
        let finish_result = session.finish();
        let telemetry_snap = session.telemetry_snapshot();
        drop(session);
        drop(source);

        // A failed run can still have rendered frames awaiting delivery. Finalize
        // them before returning, retaining the run failure as the primary error.
        if run_result.is_err()
            && let Err(error) = &finish_result
        {
            log::warn!("output finalization also failed: {error}");
        }
        let run_result = run_result?;
        finish_result?;
        let completion = run_result.completion;
        let frame_count = run_result.frames_processed;

        if frame_count == 0
            && start_frame > 0
            && frame_limit > 0
            && completion == reco_core::session::types::RunCompletion::Completed
        {
            return Err(StitchError::Other(format!(
                "no video frames remain at start time ({:.2}s)",
                self.window.start()
            )));
        }

        // Post-run sanity check: re-open the output file and verify it
        // actually contains a video stream. Catches silent encoder
        // failures where ffmpeg accepts every frame but produces a file
        // with only audio (e.g. AV1/NVENC on hardware that doesn't
        // support it). Without this check, the user thinks their export
        // succeeded because StitchResult came back Ok; they only find
        // out when they open the file in a player.
        //
        // Skipped when the caller asked for 0 frames (max_frames=0 or
        // duration=0 short-circuit) because an empty output is the
        // requested outcome.
        if frame_count > 0 && !crate::output::is_network_destination(&self.output) {
            let output_path = self.output.clone();
            match crate::ffmpeg::decoder::VideoDecoder::open_software(&output_path) {
                Ok(d) => {
                    let dur = d.duration_secs().unwrap_or(0.0);
                    if d.width() == 0 || d.height() == 0 || dur <= 0.0 {
                        return Err(StitchError::EmptyOutput {
                            path: output_path.display().to_string(),
                        });
                    }
                }
                Err(e) => {
                    log::warn!(
                        "post-run probe of {} failed ({e}); cannot verify video stream, trusting encoder",
                        output_path.display()
                    );
                }
            }
        }

        Ok(StitchResult {
            completion,
            frames_processed: frame_count,
            elapsed: start.elapsed(),
            gpu_name,
            encoder_name: enc_name,
            decode_mode,
            telemetry: Some(telemetry_snap),
            stream_status: stream_monitor.map(|monitor| monitor.status()),
        })
    }
}

// libavformat's file protocol opens the filename after the prefix verbatim.
fn ffmpeg_file_path(path: &Path) -> &Path {
    path.to_str()
        .and_then(|s| s.strip_prefix("file:"))
        .map(Path::new)
        .unwrap_or(path)
}

fn paths_collide(first: &Path, second: &Path) -> bool {
    if first == second || same_file::is_same_file(first, second).unwrap_or(false) {
        return true;
    }
    // A destination may not exist yet. Compare its filename and resolved parent.
    fn resolved_parent(path: &Path) -> Option<PathBuf> {
        std::path::absolute(path)
            .ok()?
            .parent()?
            .canonicalize()
            .ok()
    }
    first.file_name() == second.file_name()
        && resolved_parent(first).is_some_and(|dir| Some(dir) == resolved_parent(second))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_frame_window_leaves_output_intact() {
        use reco_core::calibration::{Calibration, Framing, Lens};
        use reco_core::projection::Cylinder;
        use reco_core::source::{SourceError, SourceFrame, SourceInfo};

        struct FixedRateSource;
        impl FrameSource for FixedRateSource {
            fn info(&self) -> SourceInfo {
                SourceInfo {
                    layout: reco_core::source::StreamLayout::separate(vec![(64, 32)]),
                    fps: 30.0,
                    fps_rational: Some((30, 1)),
                    total_frames: Some(30),
                }
            }
            fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
                Ok(None)
            }
        }

        for (start, end) in [(1.0, 0.5), (0.0, f64::INFINITY), (f64::NAN, 2.0)] {
            let error = ProcessingWindow::new(start, Some(end)).unwrap_err();
            assert!(error.to_string().contains("window"), "{error}");
        }

        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("export.mp4");
        std::fs::write(&output, b"original").unwrap();
        let cal = Calibration::new(
            vec![Lens::flat(64, 32)],
            Cylinder::default(),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        // Sub-half-frame window at 30 fps resolves to zero frames.
        let tiny = ProcessingWindow::until(0.005).unwrap();
        let error = StitchJob::from_source(FixedRateSource, cal, &output)
            .cpu()
            .window(tiny)
            .run(&Arc::new(AtomicBool::new(false)))
            .unwrap_err();
        assert!(
            matches!(
                error,
                StitchError::Window(ProcessingWindowError::EmptyFrameRange { .. })
            ),
            "{error}"
        );
        assert_eq!(std::fs::read(&output).unwrap(), b"original");
    }

    #[test]
    fn colliding_outputs_preserve_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("output.mp4");
        std::fs::write(&output, b"sentinel").unwrap();
        let alias = dir.path().join("events.jsonl");
        std::fs::hard_link(&output, &alias).unwrap();
        let job =
            StitchJob::new(SourceSpec::file("missing.mp4"), "missing.json", &output).events(alias);
        let err = job.run(&Arc::new(AtomicBool::new(false))).unwrap_err();
        assert!(err.to_string().contains("distinct"), "{err}");
        assert_eq!(std::fs::read(&output).unwrap(), b"sentinel");
    }

    #[test]
    fn replay_file_url_cannot_replace_a_chapter() {
        let dir = tempfile::tempdir().unwrap();
        let chapter = dir.path().join("second.mkv");
        std::fs::write(&chapter, b"preserve chapter").unwrap();
        let input =
            crate::FileInput::from_segments(vec![dir.path().join("first.mkv"), chapter.clone()])
                .unwrap();
        let job = StitchJob::new(
            SourceSpec::file(input),
            "missing.json",
            dir.path().join("out.mp4"),
        )
        .with_replay_recording(format!("file:{}", chapter.display()));
        let error = job.run(&Arc::new(AtomicBool::new(false))).unwrap_err();
        assert!(error.to_string().contains("distinct"), "{error}");
        assert_eq!(std::fs::read(chapter).unwrap(), b"preserve chapter");
    }

    #[cfg(unix)]
    #[test]
    fn dangling_event_symlink_cannot_create_an_alias_for_a_new_output() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("new.mp4");
        let alias = dir.path().join("events");
        std::os::unix::fs::symlink(&target, &alias).unwrap();
        let job =
            StitchJob::new(SourceSpec::file("missing.mp4"), "missing.json", &target).events(alias);
        let error = job.run(&Arc::new(AtomicBool::new(false))).unwrap_err();
        assert!(error.to_string().contains("symlink"), "{error}");
        assert!(!target.exists());
    }

    #[test]
    fn omitted_container_follows_destination_explicit_container_wins() {
        for (path, expected) in [
            ("out.mkv", Container::Mkv),
            ("out.mov", Container::Mov),
            ("out.mp4", Container::Mp4),
        ] {
            let job = StitchJob::new(SourceSpec::file("missing.mp4"), "missing.json", path);
            assert_eq!(job.resolved_container(), expected);
            assert_eq!(
                job.container(Container::Mp4Fragmented).resolved_container(),
                Container::Mp4Fragmented
            );
        }
    }

    #[test]
    fn device_without_encoder_is_rejected_before_loading_calibration() {
        let job = StitchJob::new(SourceSpec::file("missing.mp4"), "missing.json", "out.mp4")
            .encoder_device("/dev/dri/renderD129");
        let error = job.run(&Arc::new(AtomicBool::new(false))).unwrap_err();
        assert!(error.to_string().contains("encoder"), "{error}");
        assert!(!matches!(error, StitchError::Calibration(_)));
    }

    /// The arity check runs against the projection BEFORE any decoder or
    /// GPU spins up: with nonexistent input paths, a wrong input count
    /// must surface as the typed arity error, never as a file-open
    /// error (which would prove a decoder was touched first).
    #[test]
    fn run_rejects_arity_mismatch_before_opening_inputs() {
        let cam = || {
            reco_core::calibration::Lens::fisheye(
                640,
                360,
                320.0,
                320.0,
                320.0,
                180.0,
                [-0.02, 0.004, 0.0, 0.0],
            )
        };
        let cal = reco_core::calibration::Calibration::new(
            vec![cam(), cam()],
            reco_core::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            reco_core::calibration::Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let job = StitchJob::with_calibration(
            SourceSpec::file("does-not-exist.mp4"),
            cal,
            "arity-mismatch-out.mp4",
        );
        let interrupted = Arc::new(AtomicBool::new(false));
        let err = job.run(&interrupted).expect_err("1 input vs 2 cameras");
        let msg = err.to_string();
        assert!(
            msg.contains("consumes 2 camera(s), but 1 were given"),
            "expected the typed arity error, got: {msg}"
        );
    }

    fn stereo_4k_calibration() -> reco_core::calibration::Calibration {
        let lens = reco_core::calibration::Lens::fisheye(
            3840,
            2160,
            1950.0,
            1950.0,
            1920.0,
            1080.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        reco_core::calibration::Calibration::new(
            vec![lens.clone(), lens],
            reco_core::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            reco_core::calibration::Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        )
    }

    #[test]
    fn encoder_preflight_rejects_oversized_h264_without_creating_output() {
        use crate::ffmpeg::encoder::{EncodeError, EncoderConfig, VideoEncoder};

        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("too-wide-h264.mp4");
        let h264_cfg = EncoderConfig {
            codec: Some(Codec::H264),
            software_only: true,
            ..Default::default()
        };
        let err = VideoEncoder::preflight_dimensions(5980, 2348, &h264_cfg).unwrap_err();
        assert!(
            matches!(
                err,
                EncodeError::UnsupportedDimensions {
                    width: 5980,
                    height: 2348,
                    max_width: 4096,
                    ..
                }
            ),
            "expected UnsupportedDimensions, got: {err}"
        );
        let msg = err.to_string();
        assert!(msg.contains("5980x2348"), "{msg}");
        assert!(msg.contains("4096"), "{msg}");
        assert!(msg.contains("--codec hevc"), "{msg}");
        assert!(msg.contains("--max-width 4096"), "{msg}");

        let open_err =
            VideoEncoder::new(&output, 5980, 2348, ffmpeg_next::Rational(30, 1), &h264_cfg)
                .err()
                .expect("oversized H.264 encoder open must fail");
        assert!(
            matches!(open_err, EncodeError::UnsupportedDimensions { .. }),
            "expected UnsupportedDimensions, got: {open_err}"
        );
        assert!(
            !output.exists(),
            "failed dimension preflight must not create output file"
        );

        let hevc_cfg = EncoderConfig {
            codec: Some(Codec::HEVC),
            software_only: true,
            ..Default::default()
        };
        if ffmpeg_next::encoder::find_by_name("libx265").is_some() {
            VideoEncoder::preflight_dimensions(5980, 2348, &hevc_cfg)
                .expect("HEVC preflight must accept 5980x2348");
        }
    }

    #[test]
    fn native_panorama_h264_preflight_fails_before_creating_output() {
        use reco_core::source::{FrameSet, SourceError, SourceFrame, SourceInfo, Yuv420pData};

        struct BrightSource {
            size: (u32, u32),
            frames: usize,
            emitted: usize,
        }
        impl FrameSource for BrightSource {
            fn info(&self) -> SourceInfo {
                SourceInfo {
                    layout: reco_core::source::StreamLayout::separate(vec![self.size, self.size]),
                    fps: 30.0,
                    fps_rational: Some((30, 1)),
                    total_frames: Some(self.frames as u64),
                }
            }
            fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
                if self.emitted >= self.frames {
                    return Ok(None);
                }
                self.emitted += 1;
                let (w, h) = self.size;
                let img = Arc::new(Yuv420pData {
                    size: (w, h),
                    y: vec![200; (w * h) as usize],
                    u: vec![128; (w * h / 4) as usize],
                    v: vec![128; (w * h / 4) as usize],
                });
                Ok(Some(SourceFrame {
                    images: FrameSet::Yuv420p(vec![img.clone(), img]),
                    pts_us: Some(self.emitted as i64 * 33_333),
                    capture: None,
                }))
            }
        }

        let cal = stereo_4k_calibration();
        let native = cal
            .fit_map(reco_core::projection::FitMapRequest::Perspective, None)
            .unwrap();
        assert!(native.width > 4096, "expected native width > 4096");

        let dir = tempfile::tempdir().unwrap();
        // Case A: explicit H.264 fails before opening input files or creating output.
        let out_a = dir.path().join("explicit-h264.mp4");
        let err_a = StitchJob::with_calibration(
            SourceSpec::stereo_files("does-not-exist-left.mp4", "does-not-exist-right.mp4"),
            cal.clone(),
            &out_a,
        )
        .codec(Codec::H264)
        .native_panorama(None)
        .run(&Arc::new(AtomicBool::new(false)))
        .unwrap_err();
        let msg_a = err_a.to_string();
        assert!(msg_a.contains("--codec hevc"), "{msg_a}");
        assert!(msg_a.contains("4096"), "{msg_a}");
        assert!(!out_a.exists());

        // Case B: default SDR auto-codec (H.264) fails before creating output.
        let out_b = dir.path().join("auto-h264.mp4");
        let err_b = StitchJob::from_source(
            BrightSource {
                size: (64, 36),
                frames: 1,
                emitted: 0,
            },
            cal,
            &out_b,
        )
        .cpu()
        .native_panorama(None)
        .run(&Arc::new(AtomicBool::new(false)))
        .unwrap_err();
        let msg_b = err_b.to_string();
        assert!(msg_b.contains("--codec hevc"), "{msg_b}");
        assert!(!out_b.exists());
    }

    #[test]
    fn native_panorama_hevc_encodes_valid_wider_than_4k_mp4_with_hvc1_tag() {
        use reco_core::source::{FrameSet, SourceError, SourceFrame, SourceInfo, Yuv420pData};

        crate::init();
        if ffmpeg_next::encoder::find_by_name("libx265").is_none() {
            return;
        }

        struct BrightSource {
            size: (u32, u32),
            frames: usize,
            emitted: usize,
        }
        impl FrameSource for BrightSource {
            fn info(&self) -> SourceInfo {
                SourceInfo {
                    layout: reco_core::source::StreamLayout::separate(vec![self.size, self.size]),
                    fps: 30.0,
                    fps_rational: Some((30, 1)),
                    total_frames: Some(self.frames as u64),
                }
            }
            fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
                if self.emitted >= self.frames {
                    return Ok(None);
                }
                self.emitted += 1;
                let (w, h) = self.size;
                let img = Arc::new(Yuv420pData {
                    size: (w, h),
                    y: vec![200; (w * h) as usize],
                    u: vec![128; (w * h / 4) as usize],
                    v: vec![128; (w * h / 4) as usize],
                });
                Ok(Some(SourceFrame {
                    images: FrameSet::Yuv420p(vec![img.clone(), img]),
                    pts_us: Some((self.emitted as i64 - 1) * 33_333),
                    capture: None,
                }))
            }
        }

        let cal = stereo_4k_calibration();
        // Use max_width=4200 (> 4096 H.264 limit) to verify >4K HEVC native
        // panorama encoding end-to-end quickly on software x265.
        let expected = cal
            .fit_map(
                reco_core::projection::FitMapRequest::Perspective,
                Some(4200),
            )
            .unwrap();
        assert!(expected.width > 4096);
        assert_eq!(expected.width % 2, 0);
        assert_eq!(expected.height % 2, 0);

        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("native-hevc.mp4");
        let result = StitchJob::from_source(
            BrightSource {
                size: (128, 72),
                frames: 3,
                emitted: 0,
            },
            cal,
            &output,
        )
        .cpu()
        .codec(Codec::HEVC)
        .preset("ultrafast")
        .native_panorama(Some(4200))
        .run(&Arc::new(AtomicBool::new(false)))
        .expect("HEVC native panorama encode must succeed");
        assert_eq!(result.frames_processed, 3);
        assert!(output.exists());

        // Inspect container metadata and verify QuickTime-compatible `hvc1` tag.
        let ictx = ffmpeg_next::format::input(&output).expect("open encoded MP4");
        let stream = ictx
            .streams()
            .best(ffmpeg_next::media::Type::Video)
            .expect("video stream present");
        let params = stream.parameters();
        assert_eq!(params.id(), ffmpeg_next::codec::Id::HEVC);
        // SAFETY: `params.as_ptr()` is valid for the lifetime of `params`.
        let codec_tag = unsafe { (*params.as_ptr()).codec_tag };
        assert_eq!(
            codec_tag,
            u32::from_le_bytes(*b"hvc1"),
            "HEVC in MP4 must carry QuickTime-compatible hvc1 tag"
        );

        let mut decoder = crate::ffmpeg::decoder::VideoDecoder::open_software(&output)
            .expect("decode encoded MP4");
        assert_eq!(decoder.width(), expected.width);
        assert_eq!(decoder.height(), expected.height);
        let frame = decoder
            .next_frame()
            .expect("decode first frame")
            .expect("at least one frame");
        // Every pixel inside the certified native panorama must be bright (no black borders).
        let min_y = *frame.y.iter().min().unwrap();
        assert!(
            min_y > 100,
            "native panorama HEVC frame has dark border pixel min_y={min_y}"
        );
    }

    #[test]
    fn stitch_job_aligns_encoder_to_nv12_delivery_dims_for_mod4_width() {
        use reco_core::source::{FrameSet, SourceError, SourceFrame, SourceInfo, Yuv420pData};

        struct SolidSource {
            size: (u32, u32),
            frames: usize,
            emitted: usize,
        }
        impl FrameSource for SolidSource {
            fn info(&self) -> SourceInfo {
                SourceInfo {
                    layout: reco_core::source::StreamLayout::separate(vec![self.size, self.size]),
                    fps: 30.0,
                    fps_rational: Some((30, 1)),
                    total_frames: Some(self.frames as u64),
                }
            }
            fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
                if self.emitted >= self.frames {
                    return Ok(None);
                }
                self.emitted += 1;
                let (w, h) = self.size;
                let img = Arc::new(Yuv420pData {
                    size: (w, h),
                    y: vec![180; (w * h) as usize],
                    u: vec![128; (w * h / 4) as usize],
                    v: vec![128; (w * h / 4) as usize],
                });
                Ok(Some(SourceFrame {
                    images: FrameSet::Yuv420p(vec![img.clone(), img]),
                    pts_us: Some((self.emitted as i64 - 1) * 33_333),
                    capture: None,
                }))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("mod4-width.mp4");
        // Width 642 is even but not divisible by 4; NV12 delivery rounds to 640x360.
        let result = StitchJob::from_source(
            SolidSource {
                size: (128, 72),
                frames: 2,
                emitted: 0,
            },
            stereo_4k_calibration(),
            &output,
        )
        .cpu()
        .resolution(642, 360)
        .preset("ultrafast")
        .run(&Arc::new(AtomicBool::new(false)))
        .expect("StitchJob must align encoder dimensions to session.delivery_dims()");
        assert_eq!(result.frames_processed, 2);

        let decoder = crate::ffmpeg::decoder::VideoDecoder::open_software(&output)
            .expect("decode encoded MP4");
        assert_eq!(decoder.width(), 640);
        assert_eq!(decoder.height(), 360);
    }
}
