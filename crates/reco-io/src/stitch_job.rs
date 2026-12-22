//! Declarative one-shot stitching job (`StitchConfig` + `run_stitch_job`).
//!
//! Orchestrates calibration loading, source opening, unified [`Session`] setup
//! (GPU or CPU), encoder + [`crate::egress::PacketTee`] live RTMP output,
//! audio stream copy, lookahead memory budgeting, and optional stacked replay.
//!
//! # Example
//!
//! ```rust,no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::path::Path;
//! use std::sync::Arc;
//! use std::sync::atomic::AtomicBool;
//! use reco_io::{SourceSpec, StitchConfig, StitchHooks, run_stitch_job};
//! use reco_io::output::{Codec, Quality, QualityPreset};
//!
//! let result = run_stitch_job(
//!     SourceSpec::stereo_files("left.mp4", "right.mp4").into(),
//!     Path::new("match.json").into(),
//!     Path::new("output.mp4"),
//!     StitchConfig {
//!         codec: Some(Codec::HEVC),
//!         quality: Quality::Preset(QualityPreset::High),
//!         ..Default::default()
//!     },
//!     StitchHooks::default(),
//!     &Arc::new(AtomicBool::new(false)),
//! )?;
//! # Ok(())
//! # }
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use reco_core::calibration::{Calibration, FrameSync};
use reco_core::geometry::RenderPose;
use reco_core::projection::{FitMapRequest, SEAM_OFFSET_RANGE, SphericalMap};
use reco_core::render::color::{
    ColorGradeMode, ColorMatchMode, OutputColorMode, ToneMapOperator, YuvColor, YuvMatrix,
    effective_delivery_matrix,
};
use reco_core::render::viewport::ViewportSize;
use reco_core::session::{FrameProgress, RunCompletion, Session, SessionError, SinkOptions};
use reco_core::sink::{DeliveryFormat, SinkError};
use reco_core::source::FrameSource;

use crate::egress::{StreamMonitor, StreamStatus};
use crate::ffmpeg::ColorMetadata;
use crate::ffmpeg::encoder::{EncoderConfig, VideoEncoder};
use crate::output::{
    AudioCleanupConfig, AudioDelaySync, AudioMode, AudioMuteControl, BitDepth, BitDepthPolicy,
    Codec, CommentaryConfig, Container, Quality, ToneMapPolicy,
};
use crate::source::{OpenedSource, SourceOpenOptions, SourceSpec};
use crate::stacked_video::encoder::{PreparedStackedEncoder, StackedEncoderConfig};
use crate::stacked_video::replay::{HostReplayRecorder, ReplayCompletion};
use crate::window::{ProcessingWindow, ProcessingWindowError};

/// Camera input for [`run_stitch_job`].
pub enum StitchInput {
    /// Declarative [`SourceSpec`] (local files, stacked file, RTSP, or GStreamer).
    Spec(SourceSpec),
    /// Caller-owned host-backed [`FrameSource`].
    Supplied(Box<dyn FrameSource>),
}

impl StitchInput {
    /// Wrap any host-backed [`FrameSource`] implementation.
    pub fn supplied(source: impl FrameSource + 'static) -> Self {
        Self::Supplied(Box::new(source))
    }

    fn camera_count(&self) -> usize {
        match self {
            Self::Spec(spec) => spec.camera_count(),
            Self::Supplied(src) => src.info().camera_count(),
        }
    }

    fn default_audio(&self) -> AudioMode {
        match self {
            Self::Spec(
                SourceSpec::Files { .. } | SourceSpec::StackedFile { .. } | SourceSpec::Rtsp { .. },
            ) => AudioMode::default(),
            _ => AudioMode::Disabled,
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

    fn audio_paths(&self, mode: &AudioMode) -> Option<Vec<PathBuf>> {
        match mode {
            AudioMode::External(path) => Some(vec![path.clone()]),
            _ => match self {
                Self::Spec(spec) => spec.audio_file_paths(mode),
                Self::Supplied(_) => None,
            },
        }
    }

    fn validate_options(
        &self,
        window: ProcessingWindow,
        offset: Option<i64>,
        audio: &AudioMode,
    ) -> Result<(), StitchError> {
        match audio {
            AudioMode::CopyFrom(cam) if *cam >= self.camera_count() => {
                return Err(StitchError::Other(
                    "audio camera index exceeds the input count".into(),
                ));
            }
            AudioMode::External(path) => {
                crate::output::validate_audio_source_path(path).map_err(StitchError::Other)?;
            }
            _ => {}
        }
        match self {
            Self::Spec(spec) => {
                spec.validate()
                    .map_err(|e| StitchError::Other(e.to_string()))?;
                match spec {
                    SourceSpec::Files { .. } => {}
                    SourceSpec::StackedFile { .. } => {
                        if offset.is_some() {
                            return Err(StitchError::Other(
                                "stacked video sources are already synchronized; frame sync offsets are unavailable".into(),
                            ));
                        }
                        if matches!(audio, AudioMode::CopyFrom(c) if *c > 0) {
                            return Err(StitchError::Other(
                                "stacked video has a single physical stream; use audio source 0 or disable audio".into(),
                            ));
                        }
                    }
                    SourceSpec::Rtsp { .. } if !window.is_full() || offset.is_some() => {
                        return Err(StitchError::Other(
                            "RTSP jobs do not support file time windows or frame sync offsets; configure RTSP media timestamp offsets instead".into(),
                        ));
                    }
                    SourceSpec::Gstreamer(_) => {
                        if window.start() > 0.0 || offset.is_some() {
                            return Err(StitchError::Other(
                                "live camera sources do not support start times or frame sync offsets".into(),
                            ));
                        }
                        if matches!(audio, AudioMode::CopyFrom(_)) {
                            return Err(StitchError::Other(
                                "live camera sources deliver images only; source audio copying is unavailable".into(),
                            ));
                        }
                    }
                    _ => {}
                }
            }
            Self::Supplied(src) => {
                if src.is_gpu_resident() {
                    return Err(StitchError::Other(
                        "supplied native GPU sources require device-aware Session setup".into(),
                    ));
                }
                if window.start() > 0.0 || offset.is_some() {
                    return Err(StitchError::Other(
                        "supplied sources own seeking and synchronization; job start time and frame sync offsets are unavailable".into(),
                    ));
                }
                if matches!(audio, AudioMode::CopyFrom(_)) {
                    return Err(StitchError::Other(
                        "supplied FrameSource delivers images only; source audio copying is unavailable".into(),
                    ));
                }
            }
        }
        Ok(())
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
                        .map_err(|e| StitchError::Other(e.to_string()))?
                } else {
                    spec
                };
                let opts = SourceOpenOptions::batch()
                    .with_software_decode(software_only)
                    .with_zero_copy(!force_cpu_decode && !software_only)
                    .with_interrupted(interrupted.clone())
                    .with_audio_camera(match audio {
                        AudioMode::CopyFrom(c) => Some(*c),
                        AudioMode::External(_) | AudioMode::Disabled => None,
                    });
                #[cfg(feature = "gpu")]
                let opts = match gpu {
                    Some(g) => opts.with_gpu(g),
                    None => opts,
                };
                Ok(spec.open(opts)?)
            }
            Self::Supplied(src) => Ok(OpenedSource::from_boxed_frame_source(src)),
        }
    }
}

impl From<SourceSpec> for StitchInput {
    fn from(spec: SourceSpec) -> Self {
        Self::Spec(spec)
    }
}

/// Calibration source for [`run_stitch_job`].
pub enum CalibrationInput {
    /// Load calibration from a JSON file path.
    File(PathBuf),
    /// Use an in-memory calibration (validated before use).
    Memory(Box<Calibration>),
}

impl From<Calibration> for CalibrationInput {
    fn from(cal: Calibration) -> Self {
        Self::Memory(Box::new(cal))
    }
}

impl From<PathBuf> for CalibrationInput {
    fn from(path: PathBuf) -> Self {
        Self::File(path)
    }
}

impl From<&Path> for CalibrationInput {
    fn from(path: &Path) -> Self {
        Self::File(path.to_path_buf())
    }
}

impl From<&str> for CalibrationInput {
    fn from(path: &str) -> Self {
        Self::File(PathBuf::from(path))
    }
}

/// Output resolution and projection geometry for [`StitchConfig`].
#[derive(Debug, Clone)]
pub enum OutputGeometry {
    /// Explicit `(width, height)` with optional fixed virtual-camera pose (default: 1920x1080).
    Fixed {
        /// Output width in pixels.
        width: u32,
        /// Output height in pixels.
        height: u32,
        /// Optional fixed perspective pose overriding dynamic panning.
        fixed_pose: Option<RenderPose>,
    },
    /// Derive dimensions and fixed perspective pose from calibration's native panorama geometry.
    NativePanorama {
        /// Optional proportional width cap preserving native aspect ratio.
        max_width: Option<u32>,
    },
    /// Fixed spherical output chart (`Panini`, `Equirectangular`, `Cylinder`) at `(width, height)`.
    Chart {
        /// Output width in pixels.
        width: u32,
        /// Output height in pixels.
        height: u32,
        /// Spherical projection chart overriding dynamic perspective rendering.
        chart: SphericalMap,
    },
}

impl Default for OutputGeometry {
    fn default() -> Self {
        Self::Fixed {
            width: 1920,
            height: 1080,
            fixed_pose: None,
        }
    }
}

/// Optional stacked-video replay recording alongside the primary stitch output.
#[derive(Debug, Clone)]
pub struct ReplayConfig {
    /// Output path for the stacked replay file (e.g. `match.replay.mkv`).
    pub path: PathBuf,
    /// Encoder settings for the replay stream (defaults to 8-bit H.264 Matroska, GOP 30).
    pub encoder: StackedEncoderConfig,
    /// Optional per-tile downscale `(width, height)` on the GPU pack path.
    pub scale: Option<(u32, u32)>,
}

impl ReplayConfig {
    /// Create a default replay recording configuration for `path`.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            encoder: StackedEncoderConfig::default(),
            scale: None,
        }
    }
}

/// Declarative configuration for [`run_stitch_job`].
#[derive(Debug, Clone, Default)]
pub struct StitchConfig {
    /// Output codec (`None` = auto: 8-bit H.264 for SDR, 10-bit HEVC Main 10 for HDR passthrough).
    pub codec: Option<Codec>,
    /// Output bit-depth policy (`Auto`, `Eight`, or `Ten`).
    pub bit_depth: BitDepthPolicy,
    /// HDR-to-SDR tone-mapping policy (`Auto`, `Off`, `Bt2390`, or `Reinhard`).
    pub tone_map: ToneMapPolicy,
    /// Single-pass linear color grading mode (`Static(ColorGrade::IDENTITY)` = disabled).
    pub color_grade: ColorGradeMode,
    /// Dynamic inter-camera exposure and color matching (`ColorMatchMode::Off` = disabled).
    pub color_match: ColorMatchMode,
    /// Output quality preset or numeric value (`0..=100`).
    pub quality: Quality,
    /// Output container (`None` = inferred from output path / URL).
    pub container: Option<Container>,
    /// Audio mode (`None` = copy camera 0 for file/RTSP, disabled for live camera / supplied source).
    pub audio: Option<AudioMode>,
    /// Lock-free independent mute controls for local recording and live egress audio.
    pub audio_mute: AudioMuteControl,
    /// Audio timestamp synchronization policy (`Auto` or explicit `ManualMs`).
    pub audio_delay: AudioDelaySync,
    /// Optional real-time audio cleanup DSP (high-pass wind filter and/or loudness leveler).
    pub audio_cleanup: AudioCleanupConfig,
    /// Optional external commentary audio track mixed over primary audio with auto-ducking.
    pub commentary: Option<CommentaryConfig>,
    /// Output dimensions, pose, or spherical chart.
    pub geometry: OutputGeometry,
    /// Explicit FFmpeg encoder name (e.g. `"h264_nvenc"`, `"libx264"`).
    pub encoder_name: Option<String>,
    /// Explicit VAAPI render node or NVENC GPU index (requires `encoder_name`).
    pub encoder_device: Option<String>,
    /// Override encoder preset string.
    pub preset: Option<String>,
    /// Optional RTMP/RTMPS URL for simultaneous live tee via [`crate::egress::PacketTee`].
    pub stream_url: Option<String>,
    /// Free-form text embedded in container `comment` metadata tag (skipped for network/FLV).
    pub metadata_comment: Option<String>,
    /// Source processing window `[start, end)` in seconds.
    pub window: ProcessingWindow,
    /// Optional hard cap on output frame count (applied after `window`).
    pub max_frames: Option<u64>,
    /// Override stereo temporal sync offset in frames (`None` = calibration value).
    pub sync_offset: Option<i64>,
    /// Override calibration Voronoi seam blend half-width (radians, `0.0..=0.5`).
    pub blend_width: Option<f32>,
    /// Override calibration 2-camera seam bias (radians, `-0.5..=0.5`).
    pub seam_offset: Option<f32>,
    /// Render a debug seam overlay line.
    pub show_seam_line: bool,
    /// Force host CPU frame delivery instead of GPU zero-copy decode.
    pub force_cpu_decode: bool,
    /// Force software rendering, decoding, and encoding (no GPU initialized; 8-bit only).
    pub cpu_stitch: bool,
    /// Lookahead buffer depth in seconds (`0.0` = disabled).
    pub lookahead_secs: f64,
    /// Lookahead execution policy (`Auto`, `InMemory`, or `TwoPass`).
    pub lookahead_policy: reco_core::session::LookaheadPolicy,
    /// Optional retained lookahead image memory allowance override in bytes.
    pub lookahead_memory_bytes: Option<usize>,
    /// Optional JSONL path for [`crate::jsonl_sink::JsonlSink`] pipeline events.
    pub events_path: Option<PathBuf>,
    /// Optional stacked-video replay recording alongside the primary output.
    pub replay: Option<ReplayConfig>,
    /// Additional input files (calibration, model, trajectory) protected against output collision.
    pub protected_inputs: Vec<PathBuf>,
}

impl StitchConfig {
    /// Resolve effective output container (explicit setting or inferred from `output`).
    pub fn resolved_container(&self, output: &Path) -> Container {
        self.container
            .unwrap_or_else(|| Container::for_output(&output.to_string_lossy()))
    }
}

/// Boxed progress callback type alias.
pub type ProgressHook = Box<dyn FnMut(&FrameProgress) + Send>;

/// Boxed session configuration hook called after [`Session`] creation and before output open.
pub type SessionHook =
    Box<dyn FnOnce(&mut Session, &dyn FrameSource) -> Result<(), StitchError> + Send>;

/// Optional lifecycle callbacks for [`run_stitch_job`].
#[derive(Default)]
pub struct StitchHooks {
    /// Periodically invoked with frame progress during processing.
    pub on_progress: Option<ProgressHook>,
    /// Invoked after frame processing ends and before encoder finalization and source teardown.
    pub on_finalizing: Option<Box<dyn FnOnce() + Send>>,
    /// Invoked once before frame processing when live RTMP egress was requested.
    pub on_stream_ready: Option<Box<dyn FnOnce(StreamMonitor) + Send>>,
    /// Invoked after [`Session`] creation to attach detectors, panners, or telemetry sinks.
    pub on_session: Option<SessionHook>,
}

/// Statistics and completion status of a finalized stitch job.
#[derive(Debug)]
pub struct StitchResult {
    /// Stop reason observed before output finalization.
    pub completion: RunCompletion,
    /// Total frames rendered and submitted to sinks.
    pub frames_processed: u64,
    /// Total end-to-end wall-clock elapsed time (`startup_elapsed + run_elapsed + finalize_elapsed`).
    pub elapsed: Duration,
    /// Wall-clock time spent in initialization and setup before frame processing began.
    pub startup_elapsed: Duration,
    /// Wall-clock time spent in the active frame-processing loop (`Session::run`).
    pub run_elapsed: Duration,
    /// Wall-clock time spent draining GPU delivery, flushing encoders, muxing, and verifying output.
    pub finalize_elapsed: Duration,
    /// Time from run start to the first completed output frame, if any frame was rendered.
    pub first_output_elapsed: Option<Duration>,
    /// Active GPU adapter name or `"software (CPU)"`.
    pub gpu_name: String,
    /// Active FFmpeg encoder name.
    pub encoder_name: String,
    /// Active source decode mode description.
    pub decode_mode: String,
    /// Final live rolling telemetry snapshot.
    pub telemetry: Option<reco_core::telemetry::TelemetrySnapshot>,
    /// Full-session cumulative telemetry report from `Session`.
    pub export_report: Option<reco_core::telemetry::ExportReport>,
    /// Strictly allowlisted, privacy-safe benchmark summary ready for CLI output or clipboard sharing.
    pub benchmark: Option<crate::benchmark::ExportBenchmarkReport>,
    /// Final live egress state (`None` when live streaming was not requested).
    pub stream_status: Option<StreamStatus>,
    /// Whether the optional stacked replay recording wrote frames without error and finalized cleanly.
    pub replay_finalized: bool,
}

impl StitchResult {
    /// Average frames per second across the full end-to-end job wall time.
    pub fn fps(&self) -> f64 {
        let secs = self.elapsed.as_secs_f64();
        if secs > 0.0 {
            self.frames_processed as f64 / secs
        } else {
            0.0
        }
    }

    /// Average frames per second across the active frame-processing loop (`run_elapsed`).
    pub fn run_fps(&self) -> f64 {
        let secs = self.run_elapsed.as_secs_f64();
        if secs > 0.0 {
            self.frames_processed as f64 / secs
        } else {
            0.0
        }
    }

    /// Active lookahead execution strategy resolved for this job.
    pub fn lookahead_mode(&self) -> reco_core::session::LookaheadMode {
        self.export_report
            .as_ref()
            .map_or(reco_core::session::LookaheadMode::Disabled, |r| {
                r.lookahead_mode
            })
    }
}

/// Errors returned by [`run_stitch_job`].
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum StitchError {
    /// Calibration file could not be loaded or validated.
    #[error("calibration: {0}")]
    Calibration(String),
    /// Source video or capture stream could not be opened.
    #[error("source: {0}")]
    Source(#[from] reco_core::source::SourceError),
    /// GPU initialization failed.
    #[error("GPU: {0}")]
    #[cfg(feature = "gpu")]
    Gpu(#[from] reco_core::gpu::GpuError),
    /// Session/pipeline error during stitching.
    #[error("session: {0}")]
    Session(#[from] SessionError),
    /// Encoder sink error.
    #[error("encoder: {0}")]
    Encoder(#[from] SinkError),
    /// Encoder completed without error but output file contains no usable video stream.
    #[error(
        "encoder produced no video frames (output={path}): the selected codec may not be supported on this hardware - try a different codec"
    )]
    EmptyOutput {
        /// Path to the output file that contains no video.
        path: String,
    },
    /// Processing window could not be resolved for the source timeline.
    #[error("{0}")]
    Window(#[from] ProcessingWindowError),
    /// Configuration, I/O, or hook error.
    #[error("{0}")]
    Other(String),
}

/// Resolved file-audio source, trim window, manual delay, and cleanup state captured from a staged stitch run.
#[derive(Debug, Clone)]
pub(crate) struct StagedAudioSource {
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) window: ProcessingWindow,
    pub(crate) delay_secs: f64,
    pub(crate) cleaned: bool,
}

/// Execute a complete stitching job synchronously from declarative [`StitchConfig`].
pub fn run_stitch_job(
    input: StitchInput,
    calibration: CalibrationInput,
    output: impl AsRef<Path>,
    config: StitchConfig,
    hooks: StitchHooks,
    interrupted: &Arc<AtomicBool>,
) -> Result<StitchResult, StitchError> {
    run_stitch_job_with_low_latency(
        input,
        calibration,
        output,
        config,
        hooks,
        interrupted,
        false,
        None,
    )
}

/// Internal entry point allowing combined fragmented-MP4 project staging to enforce the
/// zero-B-frame `low_latency` encoder policy while staging in plain MP4 and capture the
/// resolved file-audio source/window for seam continuity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_stitch_job_with_low_latency(
    input: StitchInput,
    calibration: CalibrationInput,
    output: impl AsRef<Path>,
    mut config: StitchConfig,
    mut hooks: StitchHooks,
    interrupted: &Arc<AtomicBool>,
    force_low_latency: bool,
    staged_audio_out: Option<&mut Option<StagedAudioSource>>,
) -> Result<StitchResult, StitchError> {
    let output = output.as_ref().to_path_buf();
    validate_paths(&output, &input, &calibration, &config)?;
    let container = config.resolved_container(&output);
    if config.encoder_device.is_some() && config.encoder_name.is_none() {
        return Err(StitchError::Other(
            "encoder device selection requires a named encoder".into(),
        ));
    }
    if config.max_frames == Some(0) {
        return Err(StitchError::Other("max_frames must be at least 1".into()));
    }
    config
        .color_grade
        .validated()
        .map_err(|e| StitchError::Other(e.to_string()))?;
    config.audio_delay.validate().map_err(StitchError::Other)?;
    config
        .audio_cleanup
        .validate()
        .map_err(StitchError::Other)?;
    if let Some(ref comm) = config.commentary {
        comm.validate().map_err(StitchError::Other)?;
    }

    crate::init();
    let start = Instant::now();
    let audio_mode = config
        .audio
        .clone()
        .unwrap_or_else(|| input.default_audio());

    let (mut cal, effective_sync, supports_frame_sync) =
        load_and_validate_calibration(calibration, &input, &config, &audio_mode)?;
    let (out_w, out_h, resolved_fixed_pose, resolved_chart) =
        resolve_geometry(&cal, &config.geometry)?;

    if config.bit_depth == BitDepthPolicy::Ten {
        #[cfg(feature = "gpu")]
        let cpu_only = config.cpu_stitch;
        #[cfg(not(feature = "gpu"))]
        let cpu_only = true;
        if cpu_only {
            return Err(StitchError::Other(
                "10-bit export requires GPU rendering (CPU stitching only supports 8-bit output)"
                    .into(),
            ));
        }
        preflight_encoder(out_w, out_h, BitDepth::Ten, container, &config)?;
    } else if config.codec.is_some() || config.encoder_name.is_some() || config.cpu_stitch {
        preflight_encoder(out_w, out_h, BitDepth::Eight, container, &config)?;
    }

    #[cfg(feature = "gpu")]
    let gpu = if config.cpu_stitch {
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

    let audio_source = input.audio_paths(&audio_mode);
    let opened = input.open(
        effective_sync,
        config.cpu_stitch,
        config.force_cpu_decode,
        #[cfg(feature = "gpu")]
        gpu.as_ref(),
        interrupted,
        &audio_mode,
    )?;

    let source_yuv = opened.yuv_color();
    let source_color = opened.color_metadata().fallback_from_yuv_color(source_yuv);
    if !source_color.is_empty() {
        log::info!("Source colour metadata: {source_color}");
    }
    #[cfg(feature = "gpu")]
    let gpu_rendering = gpu.is_some();
    #[cfg(not(feature = "gpu"))]
    let gpu_rendering = false;

    let plan = resolve_delivery_plan(
        source_color,
        source_yuv,
        &config,
        container,
        &output,
        gpu_rendering,
    )?;
    let bit_depth = plan.bit_depth;
    if bit_depth == BitDepth::Ten {
        log::info!(
            "Selected 10-bit delivery (P010LE, HEVC Main 10, color: {})",
            plan.encoder_color
        );
    }
    if let OutputColorMode::ToneMapSdr(op) = plan.output_color_mode {
        log::info!("Enabled single-pass HDR-to-SDR tone-mapping ({op:?} -> BT.709)");
    }

    preflight_encoder(out_w, out_h, bit_depth, container, &config)?;
    let info = opened.info();
    let fps_rational = info.fps_rational.ok_or_else(|| {
        StitchError::Other(
            "video frame rate is unknown for one or more inputs; cannot export with reliable timing".into(),
        )
    })?;
    let fps = info.fps;
    let resolved_window = config.window.resolve(fps)?;
    if config.replay.is_some() {
        let rotations = opened.camera_rotations();
        let displayed: Vec<(u32, u32)> = info
            .stream_sizes()
            .iter()
            .enumerate()
            .map(|(i, &sz)| {
                let rot = rotations.get(i).copied().unwrap_or(0);
                if matches!(rot.rem_euclid(360), 90 | 270) {
                    (sz.1, sz.0)
                } else {
                    sz
                }
            })
            .collect();
        if info.layout.is_packed() || displayed.windows(2).any(|p| p[0] != p[1]) {
            return Err(StitchError::Other(
                "stacked replay requires separate equal camera dimensions".into(),
            ));
        }
    }

    let decode_mode = opened.decode_mode().to_string();
    apply_seam_overrides(&mut cal, config.blend_width, config.seam_offset);

    // Declare `pending_tx` before `source` and `session` so any unwind drops open
    // file/muxer handles before transactional rollback deletes or restores outputs.
    let pending_tx = Arc::new(std::sync::Mutex::new(
        None::<crate::output::OutputOpenTransaction>,
    ));
    // Declare `source` before `session` so `session` drops sinks and GPU work before source teardown.
    let mut source;
    let (mut session, gpu_name) = build_session(
        cal,
        ViewportSize {
            width: out_w,
            height: out_h,
        },
        &info.layout,
        bit_depth,
        &opened,
        #[cfg(feature = "gpu")]
        gpu,
    )?;

    session.set_show_seam_line(config.show_seam_line);
    session.set_output_color_mode(plan.output_color_mode);
    session.set_color_grade_mode(config.color_grade)?;
    match config.color_grade {
        ColorGradeMode::Auto => {
            log::info!("Enabled adaptive single-pass linear color grading (auto)");
        }
        ColorGradeMode::Static(g) if !g.is_identity() => {
            log::info!("Enabled single-pass linear color grading");
        }
        ColorGradeMode::Static(_) => {}
    }
    session.set_color_match_mode(config.color_match);
    if config.color_match != ColorMatchMode::Off {
        log::info!(
            "Enabled dynamic inter-camera color matching ({})",
            config.color_match
        );
    }
    if let Some(chart) = resolved_chart {
        session.set_output_chart_override(Some(chart))?;
    }
    if let Some(pose) = resolved_fixed_pose {
        session.set_fixed_pose(Some(pose));
    }
    session.telemetry_mut().set_gpu_name(gpu_name.clone());
    session.telemetry_mut().set_decode_mode(decode_mode.clone());
    let realtime_deadline =
        is_realtime_deadline(opened.is_live(), config.stream_url.as_deref(), &output);
    session
        .telemetry_mut()
        .set_realtime_deadline(realtime_deadline);

    let live_audio = opened.audio();
    let live_audio_handle = live_audio.clone();
    let is_live_source = opened.is_live();
    let audio_camera_fps = match audio_mode {
        AudioMode::CopyFrom(c) => opened.camera_fps(c).unwrap_or(fps),
        AudioMode::External(_) | AudioMode::Disabled => fps,
    };
    let file_source = opened.is_seekable();
    let stream_codecs_tracker = opened.stream_codecs_tracker();
    source = opened.into_frame_source();
    let output_color = YuvColor::delivery(plan.delivery_matrix);
    let start_frame = resolved_window.start_frame();
    let replay_enabled = config.replay.is_some();

    let setup_result = (|| -> Result<_, StitchError> {
        if let Some(hook) = hooks.on_session.take() {
            hook(&mut session, source.as_ref())?;
        }
        if session.output_color_mode() != plan.output_color_mode {
            return Err(StitchError::Other(
                "on_session hook cannot change output_color_mode; configure StitchConfig::tone_map instead"
                    .into(),
            ));
        }
        if session.constrained_look() {
            session
                .prepare_coverage()
                .map_err(|e| StitchError::Other(e.to_string()))?;
        }

        let audio_start_frame = match audio_mode {
            AudioMode::CopyFrom(c) if supports_frame_sync => effective_sync
                .camera_frame(2, c, start_frame)
                .ok_or(ProcessingWindowError::FrameOverflow { fps })?,
            _ => start_frame,
        };
        if supports_frame_sync
            && matches!(audio_mode, AudioMode::CopyFrom(1))
            && effective_sync.drift_ppm() != 0.0
        {
            log::warn!(
                "Passthrough audio from camera 1 is not resampled and may drift at {:+.1} ppm relative to camera 0; select camera 0 audio for drift-locked A/V sync",
                effective_sync.drift_ppm()
            );
        }
        let audio_window =
            resolved_window.audio_window_from_frame(audio_start_frame, audio_camera_fps)?;
        let commentary_window = resolved_window.audio_window_from_frame(start_frame, fps)?;
        let audio_is_co_clocked = !is_live_source || !matches!(audio_mode, AudioMode::External(_));
        let commentary_is_co_clocked = !is_live_source;

        let network_egress = config.stream_url.is_some()
            || crate::output::is_network_destination(&output)
            || config.replay.as_ref().is_some_and(|r| {
                r.encoder.inner.stream_url.is_some()
                    || crate::output::is_network_destination(&r.path)
            });

        let mut enc_config = EncoderConfig {
            encoder_name: config.encoder_name.clone(),
            device: config.encoder_device.clone(),
            software_only: config.cpu_stitch,
            codec: config.codec,
            bit_depth,
            quality: config.quality,
            preset: config.preset.clone(),
            audio_source,
            audio_window,
            commentary_window,
            audio_mute: config.audio_mute.clone(),
            audio_delay: config.audio_delay,
            audio_cleanup: config.audio_cleanup,
            commentary: config.commentary.clone(),
            pipeline_delay_ms: 0.0,
            audio_is_co_clocked,
            commentary_is_co_clocked,
            container,
            gop_size: config
                .stream_url
                .as_ref()
                .map(|_| (fps * 2.0).round().max(1.0) as u32),
            stream_url: config.stream_url.take(),
            interrupted: Some(interrupted.clone()),
            network_timeout: None,
            color_metadata: plan.encoder_color,
            metadata_comment: config.metadata_comment.clone(),
            low_latency: force_low_latency,
        };
        let (enc_w, enc_h) = session.delivery_dims();
        if (enc_w, enc_h) != (out_w, out_h) {
            log::info!(
                "Encoder delivery dimensions adjusted from {out_w}x{out_h} to {enc_w}x{enc_h} for {:?} alignment",
                session.delivery_format()
            );
        }

        // Open both primary and replay codecs in memory before creating or truncating any output file
        // and before sampling GPU/RAM headroom for lookahead admission.
        let mut prepared_primary = VideoEncoder::prepare_rendered_with_audio(
            &output,
            enc_w,
            enc_h,
            fps_rational,
            &enc_config,
            live_audio,
            output_color,
        )
        .map_err(|e| StitchError::Encoder(e.into_sink_init_error()))?;
        let enc_name = prepared_primary.encoder_name().to_string();
        let resolved_codec = prepared_primary.codec_label().to_string();
        let resolved_preset = prepared_primary.resolved_preset().map(str::to_string);

        let prepared_replay = match config.replay.take() {
            Some(replay_cfg) => Some(prepare_replay(
                &mut session,
                source.as_ref(),
                &info,
                replay_cfg,
                &enc_name,
                source_color,
                fps_rational,
            )?),
            None => None,
        };

        // Resolve and admit lookahead storage after opening encoders in memory (so
        // encoder and replay GPU allocations are already reflected in free headroom)
        // and still before creating or truncating any output file.
        let network_auto_fallback = {
            use reco_core::session::LookaheadPolicy;
            let clamp_network_policy =
                |policy: LookaheadPolicy| -> Result<(LookaheadPolicy, bool), StitchError> {
                    if !network_egress {
                        return Ok((policy, false));
                    }
                    match policy {
                        LookaheadPolicy::TwoPass => Err(StitchError::Other(
                            "two-pass lookahead is incompatible with live network streaming; \
                             use --lookahead-mode in-memory, packet-ring, or reduce --lookahead"
                                .into(),
                        )),
                        // Single-pass `Auto` on network egress tries `InMemory`, then
                        // `PacketRing` if supported, never rewinding into `TwoPass`.
                        LookaheadPolicy::Auto => Ok((LookaheadPolicy::InMemory, true)),
                        LookaheadPolicy::InMemory => Ok((LookaheadPolicy::InMemory, false)),
                        LookaheadPolicy::PacketRing => Ok((LookaheadPolicy::PacketRing, false)),
                    }
                };
            if config.lookahead_secs > 0.0 {
                let (effective_policy, net_auto) = clamp_network_policy(config.lookahead_policy)?;
                session.set_lookahead_policy(effective_policy);

                let ring_budget = match crate::lookahead::packet_ring_budget(
                    config.lookahead_memory_bytes,
                ) {
                    Ok(bytes) => bytes,
                    Err(reason) if effective_policy == LookaheadPolicy::PacketRing => {
                        return Err(StitchError::Other(reason));
                    }
                    Err(reason) => {
                        log::info!(
                            "Lookahead packet-ring budget unavailable ({reason}); disabling packet-ring fallback"
                        );
                        0
                    }
                };
                session.set_packet_ring_budget(ring_budget);

                let frames = (config.lookahead_secs * info.fps).round() as usize;
                let can_auto_fallback = (effective_policy == LookaheadPolicy::Auto || net_auto)
                    && config.lookahead_memory_bytes.is_none()
                    && (source.supports_packet_ring()
                        || (!network_egress
                            && !source.is_live()
                            && source.seek_position().is_some()));
                let budget = if matches!(
                    effective_policy,
                    LookaheadPolicy::TwoPass | LookaheadPolicy::PacketRing
                ) {
                    0
                } else {
                    #[cfg(feature = "gpu")]
                    let use_native_budget = session.gpu().is_some_and(|gpu| {
                        source.is_gpu_resident()
                            || reco_core::gpu::lookahead_memory_budget(gpu)
                                .ok()
                                .flatten()
                                .is_some_and(|b| b.unified_memory)
                    });
                    #[cfg(not(feature = "gpu"))]
                    let use_native_budget = false;
                    let res = if use_native_budget {
                        #[cfg(feature = "gpu")]
                        {
                            crate::lookahead::native_image_budget(
                                session.gpu().expect("GPU session"),
                                config.lookahead_memory_bytes,
                                source.estimated_decoder_memory_bytes(),
                            )
                        }
                        #[cfg(not(feature = "gpu"))]
                        unreachable!()
                    } else {
                        crate::lookahead::image_budget(config.lookahead_memory_bytes)
                    };
                    match res {
                        Ok(bytes) => bytes,
                        Err(reason) if can_auto_fallback => {
                            log::info!(
                                "Lookahead in-memory budget unavailable ({reason}); using fallback lookahead mode"
                            );
                            0
                        }
                        // When a GPU/UMA allowance is 0 bytes under explicit `InMemory`, let
                        // `Session::prepare_lookahead` report the exact frame/GB headroom error.
                        Err(_) if use_native_budget && config.lookahead_memory_bytes.is_none() => 0,
                        Err(reason) => return Err(StitchError::Other(reason)),
                    }
                };
                session.set_lookahead(frames, budget);
                net_auto
            } else {
                let (effective_policy, net_auto) =
                    clamp_network_policy(session.lookahead_policy())?;
                session.set_lookahead_policy(effective_policy);
                if let Some(explicit) = config.lookahead_memory_bytes {
                    let ring_budget = match crate::lookahead::packet_ring_budget(Some(explicit)) {
                        Ok(bytes) => bytes,
                        Err(reason) if effective_policy == LookaheadPolicy::PacketRing => {
                            return Err(StitchError::Other(reason));
                        }
                        Err(_) => 0,
                    };
                    session.set_packet_ring_budget(ring_budget);
                }
                net_auto
            }
        };
        if let Err(err) = session.prepare_lookahead(source.as_ref()) {
            if network_auto_fallback && source.supports_packet_ring() {
                session.set_lookahead_policy(reco_core::session::LookaheadPolicy::PacketRing);
                session.prepare_lookahead(source.as_ref())?;
            } else {
                return Err(err.into());
            }
        }
        if session.lookahead_mode() != reco_core::session::LookaheadMode::Disabled {
            log::info!("Lookahead execution mode: {}", session.lookahead_mode());
        }

        let pipeline_delay_ms = session.pipeline_delay_ms(fps);
        enc_config.pipeline_delay_ms = pipeline_delay_ms;
        let resolved_audio_offset_ms = config
            .audio_delay
            .resolved_offset_ms(pipeline_delay_ms, audio_is_co_clocked)
            .map_err(StitchError::Other)?;
        if !config.audio_mute.is_local_muted()
            && let Some(slot) = staged_audio_out
        {
            if let Some(paths) = enc_config.audio_source.as_ref() {
                *slot = Some(StagedAudioSource {
                    paths: paths.clone(),
                    window: audio_window,
                    delay_secs: resolved_audio_offset_ms / 1000.0,
                    cleaned: config.audio_cleanup.is_enabled() || config.commentary.is_some(),
                });
            } else if let Some(ref comm) = config.commentary {
                let resolved_comm_ms = comm
                    .delay
                    .resolved_offset_ms(pipeline_delay_ms, commentary_is_co_clocked)
                    .map_err(StitchError::Other)?;
                *slot = Some(StagedAudioSource {
                    paths: vec![comm.source.clone()],
                    window: audio_window,
                    delay_secs: resolved_comm_ms / 1000.0,
                    cleaned: true,
                });
            }
        }
        if let Some(ref live_audio_ctrl) = live_audio_handle {
            live_audio_ctrl
                .configure_for_delay_ms(pipeline_delay_ms + resolved_audio_offset_ms.abs());
            live_audio_ctrl
                .set_delay_ms(resolved_audio_offset_ms)
                .map_err(StitchError::Other)?;
        }
        if pipeline_delay_ms > 0.0 || resolved_audio_offset_ms != 0.0 {
            log::debug!(
                "Audio sync resolved: pipeline_delay_ms={pipeline_delay_ms:.1}, audio_delay_mode={}, effective_offset_ms={resolved_audio_offset_ms:+.1}",
                config.audio_delay,
            );
        }
        // Open and validate audio routing, commentary mixing, and container compatibility with the
        // finalized `pipeline_delay_ms` before creating or truncating any output file.
        prepared_primary
            .prepare_audio(&output, &enc_config)
            .map_err(|e| StitchError::Encoder(e.into_sink_init_error()))?;

        if file_source && start_frame > 0 {
            source.seek_exact(start_frame)?;
        }
        if session.lookahead_mode() != reco_core::session::LookaheadMode::PacketRing {
            source.start_decoding();
        }

        if !file_source {
            for skipped in 0..start_frame {
                if source.next_frame()?.is_none() {
                    log::warn!("source ended during skip at frame {skipped}/{start_frame}");
                    break;
                }
            }
        }

        let frame_limit = match (resolved_window.frame_count(), config.max_frames) {
            (Some(w), Some(m)) => w.min(m),
            (Some(w), None) => w,
            (None, Some(m)) => m,
            (None, None) => u64::MAX,
        };

        // Stage all local output destinations transactionally so a failure while
        // opening any output restores every pre-existing primary, replay, and
        // events file byte-for-byte and removes any newly created partial files.
        let mut local_destinations = Vec::new();
        if !crate::output::is_network_destination(&output) {
            local_destinations.push(crate::output::local_ffmpeg_path(&output));
        }
        if let Some(ref replay) = prepared_replay
            && !crate::output::is_network_destination(replay.path())
        {
            local_destinations.push(crate::output::local_ffmpeg_path(replay.path()));
        }
        if let Some(events_path) = config.events_path.as_deref() {
            local_destinations.push(events_path);
        }
        let output_tx = crate::output::OutputOpenTransaction::begin(&local_destinations)
            .map_err(StitchError::Other)?;

        let opened_replay = match prepared_replay {
            Some(prepared) => match prepared.open() {
                Ok(opened) => Some(opened),
                Err(err) => {
                    output_tx.rollback();
                    return Err(err);
                }
            },
            None => None,
        };

        let events_sink = match config.events_path.as_deref() {
            Some(events_path) => match crate::jsonl_sink::JsonlSink::create(events_path) {
                Ok(sink) => Some(sink),
                Err(e) => {
                    drop(opened_replay);
                    output_tx.rollback();
                    return Err(StitchError::Other(format!(
                        "could not create requested event file: {e}"
                    )));
                }
            },
            None => None,
        };

        let encoder = match prepared_primary.open(&output, &enc_config) {
            Ok(encoder) => encoder,
            Err(e) => {
                drop(opened_replay);
                drop(events_sink);
                output_tx.rollback();
                return Err(StitchError::Encoder(e.into_sink_init_error()));
            }
        };
        // Hold the transaction open until the first video frame renders so 0-frame
        // runs (pre-first-frame cancellation or empty/out-of-range inputs) discard
        // newly created video-less files and restore any pre-existing outputs.
        *pending_tx.lock().unwrap() = Some(output_tx);

        if let Some(sink) = events_sink {
            session.set_event_sink(Box::new(sink));
        }
        let stream_monitor = encoder.stream_monitor();
        if let Some(monitor) = &stream_monitor
            && let Some(cb) = hooks.on_stream_ready.take()
        {
            cb(monitor.clone());
        }
        session.telemetry_mut().set_encoder_name(enc_name.clone());
        session.add_sink(Box::new(encoder), SinkOptions::threaded(2))?;

        let replay_completion = match opened_replay {
            #[cfg(feature = "gpu")]
            Some(OpenedReplay::Gpu(recorder, completion)) => {
                session.set_stacked_gpu_recorder(recorder);
                Some(completion)
            }
            Some(OpenedReplay::Cpu(recorder, completion)) => {
                session.set_stacked_host_recorder(recorder);
                Some(completion)
            }
            None => None,
        };

        Ok((
            enc_name,
            resolved_codec,
            resolved_preset,
            enc_w,
            enc_h,
            stream_monitor,
            frame_limit,
            replay_completion,
        ))
    })();

    let (
        enc_name,
        resolved_codec,
        resolved_preset,
        enc_w,
        enc_h,
        stream_monitor,
        frame_limit,
        replay_completion,
    ) = match setup_result {
        Ok(setup) => setup,
        Err(error) => {
            if let Err(finish_error) = session.finish() {
                log::warn!("output finalization also failed: {finish_error}");
            }
            drop(session);
            drop(source);
            if let Some(tx) = pending_tx.lock().unwrap().take() {
                tx.rollback();
            }
            return Err(error);
        }
    };

    let (input_bit_depth, input_bit_depths) = {
        #[cfg(feature = "gpu")]
        let per_cam: Vec<u8> = if source.is_gpu_resident() {
            source
                .gpu_pixel_formats()
                .into_iter()
                .map(|f| {
                    if f == reco_core::render::renderer::GpuPixelFormat::P010 {
                        10
                    } else {
                        8
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        #[cfg(not(feature = "gpu"))]
        let per_cam: Vec<u8> = Vec::new();

        let has_8 = per_cam.contains(&8);
        let has_10 = per_cam.contains(&10);
        if has_8 && has_10 {
            (None, Some(per_cam))
        } else if has_10 {
            (Some(10), None)
        } else if has_8 {
            (Some(8), None)
        } else {
            let d = match source.sample_format() {
                reco_core::render::color::YuvSampleFormat::P010 => 10,
                reco_core::render::color::YuvSampleFormat::Unorm8 => 8,
            };
            (Some(d), None)
        }
    };
    let source_is_hdr = source_color.is_hdr() || source_yuv.is_hdr();
    let input_color_space = crate::benchmark::format_input_color_space(source_yuv, source_is_hdr);
    let output_color_mode_label = crate::benchmark::format_output_color_mode(
        source_yuv,
        source_is_hdr,
        plan.output_color_mode,
    );
    #[cfg(feature = "gpu")]
    let (gpu_backend, gpu_driver, gpu_vram_mib, gpu_unified_memory) = session
        .gpu()
        .map(|g| {
            let (vram_mib, unified) = g
                .adapter_vram_info()
                .map(|(total_bytes, unified)| {
                    crate::benchmark::gpu_vram_summary(total_bytes, unified)
                })
                .unwrap_or((None, None));
            (
                Some(g.backend_name().to_string()),
                Some(g.driver_info().to_string()),
                vram_mib,
                unified,
            )
        })
        .unwrap_or((None, None, None, None));
    #[cfg(not(feature = "gpu"))]
    let (gpu_backend, gpu_driver, gpu_vram_mib, gpu_unified_memory): (
        Option<String>,
        Option<String>,
        Option<u64>,
        Option<bool>,
    ) = (None, None, None, None);

    let mut user_progress = hooks.on_progress.take();
    let tx_on_progress = pending_tx.clone();
    let mut outputs_committed = false;
    let progress_cb: ProgressHook = Box::new(move |p| {
        if !outputs_committed
            && p.phase != reco_core::session::RunPhase::Analyze
            && p.frames_completed > 0
        {
            outputs_committed = true;
            if let Some(tx) = tx_on_progress.lock().unwrap().take() {
                tx.commit();
            }
        }
        if let Some(cb) = user_progress.as_mut() {
            cb(p);
        }
    });

    let run_start = Instant::now();
    let startup_elapsed = run_start.saturating_duration_since(start);
    let run_result = session.run(source.as_mut(), frame_limit, interrupted, Some(progress_cb));
    let finalize_start = Instant::now();
    let run_elapsed = finalize_start.saturating_duration_since(run_start);

    if let Some(cb) = hooks.on_finalizing.take() {
        cb();
    }

    let finish_result = session.finish();
    let telemetry_snap = session.telemetry_snapshot();
    let export_report = session.export_report();
    let has_fixed_pose = session.fixed_pose().is_some();
    let has_panner = session.has_panner();
    let effective_lookahead_secs = if config.lookahead_secs > 0.0 {
        config.lookahead_secs
    } else if session.lookahead_frames() > 0 && info.fps > 0.0 {
        session.lookahead_frames() as f64 / info.fps
    } else {
        0.0
    };
    drop(session);
    drop(source);

    let rollback_uncommitted_outputs = || {
        if let Some(tx) = pending_tx.lock().unwrap().take() {
            tx.rollback();
        }
    };

    if run_result.is_err() {
        if let Err(error) = &finish_result {
            log::warn!("output finalization also failed: {error}");
        }
        rollback_uncommitted_outputs();
    }
    let run_result = run_result?;
    let completion = run_result.completion;
    let frame_count = run_result.frames_processed;

    if frame_count == 0 {
        rollback_uncommitted_outputs();
        if let Err(error) = finish_result {
            log::debug!("ignoring 0-frame finalization error: {error}");
        }
        if completion != RunCompletion::Cancelled {
            return Err(zero_frame_error(
                start_frame,
                config.window.start(),
                effective_sync.offset(),
            ));
        }
    } else {
        if let Some(tx) = pending_tx.lock().unwrap().take() {
            tx.commit();
        }
        finish_result?;
        verify_output_non_empty(&output, frame_count)?;
    }

    let job_end = Instant::now();
    let finalize_elapsed = job_end.saturating_duration_since(finalize_start);
    let wall_elapsed = job_end.saturating_duration_since(start);
    let output_file_bytes = (frame_count > 0 && !crate::output::is_network_destination(&output))
        .then(|| {
            std::fs::metadata(crate::output::local_ffmpeg_path(&output))
                .ok()
                .map(|m| m.len())
        })
        .flatten();

    let first_output_elapsed = export_report
        .first_output_ms
        .filter(|ms| ms.is_finite() && *ms >= 0.0)
        .map(|ms| Duration::from_secs_f64(ms / 1000.0));

    let has_ai =
        export_report.detector_name.is_some() || export_report.execution_provider.is_some();
    let view_mode =
        format_view_mode(&config.geometry, has_fixed_pose, has_ai, has_panner).to_string();
    let resolved_stream_codecs = stream_codecs_tracker.resolve();
    let (input_codec, input_codecs) =
        crate::benchmark::summarize_input_codecs(&resolved_stream_codecs);

    let benchmark = crate::benchmark::ExportBenchmarkReport::from_export_report(
        &export_report,
        crate::benchmark::JobClocks {
            setup: startup_elapsed,
            run: run_elapsed,
            finalize: finalize_elapsed,
            wall: wall_elapsed,
        },
        crate::benchmark::BenchmarkInput {
            camera_count: info.camera_count(),
            resolutions: info.stream_sizes().to_vec(),
            fps,
            codec: input_codec,
            codecs: input_codecs,
            bit_depth: input_bit_depth,
            bit_depths: input_bit_depths,
            decode_mode: decode_mode.clone(),
            color_space: input_color_space,
        },
        crate::benchmark::BenchmarkOutput::from_stitch(
            enc_w,
            enc_h,
            view_mode,
            replay_enabled,
            resolved_codec,
            enc_name.clone(),
            resolved_preset,
            config.quality,
            bit_depth,
            output_color_mode_label,
            container,
            completion,
        ),
        crate::benchmark::GpuSystemInfo {
            backend: gpu_backend.as_deref(),
            driver: gpu_driver.as_deref(),
            vram_mib: gpu_vram_mib,
            unified_memory: gpu_unified_memory,
        },
        output_file_bytes,
        effective_lookahead_secs,
    );

    let replay_finalized = frame_count > 0
        && replay_completion
            .as_ref()
            .is_some_and(ReplayCompletion::finalized_cleanly);

    Ok(StitchResult {
        completion,
        frames_processed: frame_count,
        elapsed: wall_elapsed,
        startup_elapsed,
        run_elapsed,
        finalize_elapsed,
        first_output_elapsed,
        gpu_name,
        encoder_name: enc_name,
        decode_mode,
        telemetry: Some(telemetry_snap),
        export_report: Some(export_report),
        benchmark: Some(benchmark),
        stream_status: stream_monitor.map(|m| m.status()),
        replay_finalized,
    })
}

fn validate_paths(
    output: &Path,
    input: &StitchInput,
    calibration: &CalibrationInput,
    config: &StitchConfig,
) -> Result<(), StitchError> {
    let mut raw_destinations: Vec<(&Path, bool)> = vec![(output, false)];
    if let Some(events) = config.events_path.as_deref() {
        raw_destinations.push((events, true));
    }
    if let Some(replay) = config.replay.as_ref() {
        raw_destinations.push((&replay.path, false));
    }

    let normalized_destinations: Vec<&Path> = raw_destinations
        .iter()
        .map(|&(dst, is_events)| {
            if is_events {
                dst
            } else {
                crate::output::local_ffmpeg_path(dst)
            }
        })
        .collect();

    let mut sources: Vec<PathBuf> = config
        .protected_inputs
        .iter()
        .flat_map(|p| {
            crate::output::local_ffmpeg_path_variants(p)
                .into_iter()
                .map(Path::to_path_buf)
        })
        .collect();
    if let StitchInput::Spec(spec) = input {
        sources.extend(spec.file_paths().into_iter().flat_map(|p| {
            crate::output::local_ffmpeg_path_variants(p)
                .into_iter()
                .map(Path::to_path_buf)
        }));
    }
    if let CalibrationInput::File(path) = calibration {
        sources.push(path.clone());
    }
    if let Some(AudioMode::External(ref path)) = config.audio {
        crate::output::validate_audio_source_path(path).map_err(StitchError::Other)?;
        if !crate::output::is_network_destination(path) {
            sources.extend(
                crate::output::local_ffmpeg_path_variants(path)
                    .into_iter()
                    .map(Path::to_path_buf),
            );
        }
    }
    if let Some(ref comm) = config.commentary {
        crate::output::validate_audio_source_path(&comm.source).map_err(StitchError::Other)?;
        if !crate::output::is_network_destination(&comm.source) {
            sources.extend(
                crate::output::local_ffmpeg_path_variants(&comm.source)
                    .into_iter()
                    .map(Path::to_path_buf),
            );
        }
    }

    // Check collisions first (after stripping any `file:` prefixes) so aliasing an input,
    // calibration, or sibling output always reports a clear distinct-path error.
    for (idx, &dst) in normalized_destinations.iter().enumerate() {
        for other in normalized_destinations[..idx]
            .iter()
            .copied()
            .chain(sources.iter().map(PathBuf::as_path))
        {
            if crate::output::paths_collide(dst, other) {
                return Err(StitchError::Other(
                    "input, event, replay and output paths must be distinct".into(),
                ));
            }
        }
    }

    for &(raw_dst, is_events) in &raw_destinations {
        if is_events {
            crate::output::validate_local_destination(raw_dst).map_err(StitchError::Other)?;
        } else if !crate::output::is_network_destination(raw_dst) {
            crate::output::validate_local_ffmpeg_destination(raw_dst)
                .map_err(StitchError::Other)?;
            crate::output::validate_local_destination(raw_dst).map_err(StitchError::Other)?;
        }
    }
    Ok(())
}

fn load_and_validate_calibration(
    calibration: CalibrationInput,
    input: &StitchInput,
    config: &StitchConfig,
    audio_mode: &AudioMode,
) -> Result<(Calibration, FrameSync, bool), StitchError> {
    let cal = match calibration {
        CalibrationInput::File(path) => {
            Calibration::from_file(&path).map_err(|e| StitchError::Calibration(e.to_string()))?
        }
        CalibrationInput::Memory(cal) => {
            cal.validate()
                .map_err(|e| StitchError::Calibration(e.to_string()))?;
            *cal
        }
    };
    input.validate_options(config.window, config.sync_offset, audio_mode)?;

    let supports_sync = input.supports_frame_sync();
    let spec_sync = input.spec_sync();
    let effective_sync = if supports_sync {
        let base = match spec_sync {
            Some(sync) => sync,
            None => cal
                .frame_sync()
                .map_err(|e| StitchError::Calibration(e.to_string()))?,
        };
        const MAX_SYNC_OFFSET_FRAMES: i64 = 100_000;
        match config.sync_offset {
            Some(offset) => {
                if !(-MAX_SYNC_OFFSET_FRAMES..=MAX_SYNC_OFFSET_FRAMES).contains(&offset) {
                    return Err(StitchError::Calibration(format!(
                        "sync_offset must be in [{}, {}] frames, got {offset}",
                        -MAX_SYNC_OFFSET_FRAMES, MAX_SYNC_OFFSET_FRAMES
                    )));
                }
                FrameSync::new(offset, base.drift_ppm())
                    .map_err(|e| StitchError::Calibration(e.to_string()))?
            }
            None => base,
        }
    } else {
        FrameSync::ZERO
    };

    let camera_count = cal.projection.camera_count();
    if input.camera_count() != camera_count {
        return Err(StitchError::Other(format!(
            "this calibration's projection consumes {camera_count} camera(s), but {} were given",
            input.camera_count()
        )));
    }
    if let Some(blend) = config.blend_width
        && (!blend.is_finite() || !(0.0..=0.5).contains(&blend))
    {
        return Err(StitchError::Calibration(format!(
            "blend_width must be finite and in [0.0, 0.5], got {blend}"
        )));
    }
    if let Some(offset) = config.seam_offset
        && (!offset.is_finite() || !(-SEAM_OFFSET_RANGE..=SEAM_OFFSET_RANGE).contains(&offset))
    {
        return Err(StitchError::Calibration(format!(
            "seam_offset must be finite and in [{}, {}], got {offset}",
            -SEAM_OFFSET_RANGE, SEAM_OFFSET_RANGE
        )));
    }
    Ok((cal, effective_sync, supports_sync))
}

fn resolve_geometry(
    cal: &Calibration,
    geometry: &OutputGeometry,
) -> Result<(u32, u32, Option<RenderPose>, Option<SphericalMap>), StitchError> {
    match *geometry {
        OutputGeometry::Fixed {
            width,
            height,
            fixed_pose,
        } => Ok((width, height, fixed_pose, None)),
        OutputGeometry::NativePanorama { max_width } => {
            let native = cal
                .fit_map(FitMapRequest::Perspective, max_width)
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
            Ok((native.width, native.height, Some(pose), None))
        }
        OutputGeometry::Chart {
            width,
            height,
            chart,
        } => {
            chart
                .validate()
                .map_err(|e| StitchError::Calibration(e.to_string()))?;
            Ok((width, height, None, Some(chart)))
        }
    }
}

fn format_view_mode(
    geometry: &OutputGeometry,
    has_fixed_pose: bool,
    has_ai: bool,
    has_panner: bool,
) -> &'static str {
    match geometry {
        OutputGeometry::NativePanorama { .. } => "native panorama",
        OutputGeometry::Chart { chart, .. } => match chart {
            SphericalMap::Panini(_) => "panini",
            SphericalMap::Equirectangular(_) => "equirectangular",
            SphericalMap::Cylinder(_) => "cylinder",
            SphericalMap::Perspective(_) => "camera (fixed)",
        },
        OutputGeometry::Fixed { .. } => {
            if has_fixed_pose {
                "camera (fixed)"
            } else if has_ai {
                "camera (AI)"
            } else if has_panner {
                "camera (panned)"
            } else {
                "camera (fixed)"
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DeliveryPlan {
    bit_depth: BitDepth,
    output_color_mode: OutputColorMode,
    encoder_color: ColorMetadata,
    delivery_matrix: YuvMatrix,
}

fn is_realtime_deadline(source_is_live: bool, stream_url: Option<&str>, output: &Path) -> bool {
    source_is_live || stream_url.is_some() || crate::output::is_network_destination(output)
}

fn resolve_delivery_plan(
    source_color: ColorMetadata,
    source_yuv: YuvColor,
    config: &StitchConfig,
    container: Container,
    output: &Path,
    gpu_rendering: bool,
) -> Result<DeliveryPlan, StitchError> {
    let source_is_hdr = source_color.is_hdr() || source_yuv.is_hdr();
    let flv_or_rtmp = container == Container::Flv
        || config.stream_url.is_some()
        || crate::output::is_rtmp_destination(output);
    let encoder_forbids_10bit = config
        .encoder_name
        .as_deref()
        .is_some_and(|name| !VideoEncoder::supports_10bit_encoder(name));
    let target_forbids_10bit = !gpu_rendering
        || flv_or_rtmp
        || config.codec.is_some_and(|c| c != Codec::HEVC)
        || encoder_forbids_10bit;

    let output_color_mode = if !source_is_hdr {
        if matches!(
            config.tone_map,
            ToneMapPolicy::Bt2390 | ToneMapPolicy::Reinhard
        ) {
            log::info!("Tone-mapping ignored for SDR source");
        }
        OutputColorMode::Passthrough
    } else {
        match config.tone_map {
            ToneMapPolicy::Bt2390 => OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
            ToneMapPolicy::Reinhard => {
                OutputColorMode::ToneMapSdr(ToneMapOperator::ReinhardExtended)
            }
            ToneMapPolicy::Off => OutputColorMode::Passthrough,
            ToneMapPolicy::Auto => {
                if config.bit_depth == BitDepthPolicy::Eight
                    || (config.bit_depth == BitDepthPolicy::Auto && target_forbids_10bit)
                {
                    OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390)
                } else {
                    OutputColorMode::Passthrough
                }
            }
        }
    };

    let bit_depth = match config.bit_depth {
        BitDepthPolicy::Ten => BitDepth::Ten,
        BitDepthPolicy::Eight => BitDepth::Eight,
        BitDepthPolicy::Auto => {
            if source_is_hdr && matches!(output_color_mode, OutputColorMode::Passthrough) {
                BitDepth::Ten
            } else {
                BitDepth::Eight
            }
        }
    };

    if bit_depth == BitDepth::Ten {
        if !gpu_rendering {
            return Err(StitchError::Other(
                "10-bit export requires GPU rendering (CPU stitching only supports 8-bit output)"
                    .into(),
            ));
        }
        if config.codec.is_some_and(|c| c != Codec::HEVC) {
            return Err(StitchError::Other(
                "10-bit export requires HEVC Main 10".into(),
            ));
        }
        if flv_or_rtmp {
            return Err(StitchError::Other(
                "10-bit HEVC output is incompatible with FLV or RTMP".into(),
            ));
        }
    }

    let tone_mapped = source_is_hdr && matches!(output_color_mode, OutputColorMode::ToneMapSdr(_));
    let mut encoder_color = if tone_mapped {
        ColorMetadata::sdr_bt709()
    } else if source_color.is_empty() && bit_depth == BitDepth::Ten {
        ColorMetadata::from_yuv_color(source_yuv)
    } else {
        source_color.fallback_from_yuv_color(source_yuv)
    };
    if !tone_mapped
        && (!config.color_grade.is_identity() || config.color_match != ColorMatchMode::Off)
    {
        // Pixel grading or dynamic exposure matching invalidates source MaxCLL/MaxFALL.
        encoder_color.hdr_static = encoder_color.hdr_static.without_content_light();
    }
    let delivery_matrix = effective_delivery_matrix(source_yuv, output_color_mode);

    Ok(DeliveryPlan {
        bit_depth,
        output_color_mode,
        encoder_color,
        delivery_matrix,
    })
}

fn preflight_encoder(
    out_w: u32,
    out_h: u32,
    bit_depth: BitDepth,
    container: Container,
    config: &StitchConfig,
) -> Result<(), StitchError> {
    let delivery = match bit_depth {
        BitDepth::Eight => DeliveryFormat::Nv12,
        BitDepth::Ten => DeliveryFormat::P010,
    };
    let (enc_w, enc_h) = delivery.viewport_dims(out_w, out_h);
    if enc_w == 0 || enc_h == 0 {
        return Err(StitchError::Encoder(SinkError::Init {
            reason: format!(
                "output dimensions {out_w}x{out_h} are too small for {delivery:?} delivery (aligned size {enc_w}x{enc_h})"
            ),
        }));
    }
    let preflight = EncoderConfig {
        encoder_name: config.encoder_name.clone(),
        device: config.encoder_device.clone(),
        software_only: config.cpu_stitch,
        codec: config.codec,
        bit_depth,
        quality: config.quality,
        preset: config.preset.clone(),
        container,
        stream_url: config.stream_url.clone(),
        ..Default::default()
    };
    VideoEncoder::preflight_dimensions(enc_w, enc_h, &preflight)
        .map_err(|e| StitchError::Encoder(e.into_sink_init_error()))
}

fn apply_seam_overrides(cal: &mut Calibration, blend: Option<f32>, seam_offset: Option<f32>) {
    if let Some(blend) = blend {
        if let reco_core::calibration::Projection::CameraRig(rig) = &mut cal.projection
            && rig.cameras.len() >= 2
        {
            rig.blend_width_rad = blend;
        } else {
            log::warn!("seam blend override {blend} ignored: this projection has no seam");
        }
    }
    if let Some(offset) = seam_offset {
        if let reco_core::calibration::Projection::CameraRig(rig) = &mut cal.projection
            && rig.cameras.len() == 2
        {
            rig.cameras[0].seam_bias_rad = f64::from(offset);
            rig.cameras[1].seam_bias_rad = 0.0;
        } else {
            log::warn!("seam offset override {offset} ignored for this projection");
        }
    }
}

fn build_session(
    cal: Calibration,
    viewport_size: ViewportSize,
    layout: &reco_core::source::StreamLayout,
    bit_depth: BitDepth,
    opened: &OpenedSource,
    #[cfg(feature = "gpu")] gpu: Option<reco_core::gpu::GpuContext>,
) -> Result<(Session, String), StitchError> {
    let cpu_session = |cal| -> Result<(Session, String), StitchError> {
        let exec =
            reco_core::stitch::CpuExecutor::new(cal, viewport_size.clone(), layout.clone(), false)
                .map_err(|e| StitchError::Other(format!("CPU executor: {e}")))?;
        Ok((
            Session::with_executor(reco_core::stitch::Executor::Cpu(Box::new(exec))),
            "software (CPU)".into(),
        ))
    };

    #[cfg(feature = "gpu")]
    {
        if let Some(gpu) = gpu {
            let gpu_name = gpu.gpu_name().to_string();
            let session = Session::with_gpu(
                gpu,
                reco_core::session::SessionConfig {
                    calibration: cal,
                    viewport_size,
                    stream_layout: layout.clone(),
                    output_format: match bit_depth {
                        BitDepth::Eight => reco_core::gpu::OutputFormat::Rgba8Unorm,
                        BitDepth::Ten => reco_core::gpu::OutputFormat::Rgb10a2Unorm,
                    },
                    input_format: opened.input_format(),
                },
            )?;
            return Ok((session, gpu_name));
        }
        cpu_session(cal)
    }

    #[cfg(not(feature = "gpu"))]
    {
        let _ = (bit_depth, opened);
        cpu_session(cal)
    }
}

enum PreparedReplay {
    #[cfg(feature = "gpu")]
    Gpu {
        path: PathBuf,
        tile_w: u32,
        tile_h: u32,
        atlas_w: u32,
        atlas_h: u32,
        prepared: PreparedStackedEncoder,
    },
    Cpu {
        path: PathBuf,
        prepared: PreparedStackedEncoder,
        rotations: [i32; 2],
        full_range: bool,
    },
}

enum OpenedReplay {
    #[cfg(feature = "gpu")]
    Gpu(
        Box<dyn reco_core::session::StackedReplayGpuRecorder>,
        ReplayCompletion,
    ),
    Cpu(
        Box<dyn reco_core::session::StackedReplayHostRecorder>,
        ReplayCompletion,
    ),
}

impl PreparedReplay {
    fn path(&self) -> &Path {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu { path, .. } => path,
            Self::Cpu { path, .. } => path,
        }
    }

    fn open(self) -> Result<OpenedReplay, StitchError> {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu {
                path,
                tile_w,
                tile_h,
                atlas_w,
                atlas_h,
                prepared,
            } => {
                let (recorder, completion) =
                    crate::stacked_video::replay::GpuAtlasRecorder::open_prepared(
                        prepared, atlas_w, atlas_h,
                    )
                    .map_err(|e| StitchError::Other(format!("open GPU replay recorder: {e}")))?;
                log::info!(
                    "reco-io: replay pack path = GPU (tile {tile_w}x{tile_h}, atlas {atlas_w}x{atlas_h}) -> {}",
                    path.display()
                );
                Ok(OpenedReplay::Gpu(recorder, completion))
            }
            Self::Cpu {
                path,
                prepared,
                rotations,
                full_range,
            } => {
                let (recorder, completion) =
                    HostReplayRecorder::open_prepared(prepared, rotations, full_range)
                        .map_err(|e| StitchError::Other(format!("replay recording open: {e}")))?;
                log::info!("reco-io: replay pack path = CPU -> {}", path.display());
                Ok(OpenedReplay::Cpu(recorder, completion))
            }
        }
    }
}

fn displayed_replay_tile_size(
    info: &reco_core::source::SourceInfo,
    rotations: &[i32],
) -> Result<(u32, u32), StitchError> {
    if info.layout.is_packed() {
        return Err(StitchError::Other(
            "stacked replay requires two cameras with separate equal-sized streams".into(),
        ));
    }
    let [left_raw, right_raw] = info.stream_sizes() else {
        return Err(StitchError::Other(
            "stacked replay requires two cameras with separate equal-sized streams".into(),
        ));
    };
    let pair = [
        rotations.first().copied().unwrap_or(0),
        rotations.get(1).copied().unwrap_or(0),
    ];
    for rot in pair {
        if !matches!(rot.rem_euclid(360), 0 | 90 | 180 | 270) {
            return Err(StitchError::Other(format!(
                "unsupported camera rotation {rot}°"
            )));
        }
    }
    let disp = |(w, h): (u32, u32), rot: i32| {
        if matches!(rot.rem_euclid(360), 90 | 270) {
            (h, w)
        } else {
            (w, h)
        }
    };
    let left = disp(*left_raw, pair[0]);
    let right = disp(*right_raw, pair[1]);
    if left != right {
        return Err(StitchError::Other(
            "stacked replay requires two cameras with separate equal-sized streams".into(),
        ));
    }
    Ok(left)
}

fn prepare_replay(
    session: &mut Session,
    source: &dyn FrameSource,
    info: &reco_core::source::SourceInfo,
    mut cfg: ReplayConfig,
    primary_encoder: &str,
    source_color: crate::ffmpeg::ColorMetadata,
    fps_rational: (i32, i32),
) -> Result<PreparedReplay, StitchError> {
    if session.calibration().projection.camera_count() != 2 {
        return Err(StitchError::Other(
            "stacked replay requires two cameras with separate equal-sized streams".into(),
        ));
    }
    let rotations = source.camera_rotations();
    #[cfg_attr(not(feature = "gpu"), allow(unused_variables))]
    let displayed_tile = displayed_replay_tile_size(info, &rotations)?;
    if cfg.encoder.inner.encoder_name.is_none() {
        cfg.encoder.inner.encoder_name =
            VideoEncoder::replay_encoder_name(primary_encoder).map(String::from);
    }
    crate::stacked_video::replay::configure_replay_color(&mut cfg.encoder, source, source_color)
        .map_err(|e| StitchError::Other(format!("replay recording color: {e}")))?;
    if cfg.encoder.fps.is_none() {
        cfg.encoder.fps = Some(fps_rational);
    }

    match source.is_gpu_resident() {
        #[cfg(feature = "gpu")]
        true => {
            use reco_core::gpu::yuv_stack_packer::{OutputTileSize, StackGridLayout};
            session
                .set_camera_rotations(&rotations)
                .map_err(|e| StitchError::Other(format!("replay camera rotations: {e}")))?;
            let (tile_w, tile_h) = cfg.scale.unwrap_or(displayed_tile);
            let layout = StackGridLayout::vstack(tile_w, tile_h, 2).ok_or_else(|| {
                StitchError::Other(format!(
                    "GPU stacked replay: tile dims {tile_w}x{tile_h} are not YUV420P-aligned (width % 4 == 0, height % 2 == 0)"
                ))
            })?;
            let output_size = if cfg.scale.is_some() {
                OutputTileSize::scaled(tile_w, tile_h)
            } else {
                OutputTileSize::unscaled(tile_w, tile_h)
            };
            session
                .enable_gpu_stacked_replay(layout, output_size)
                .map_err(|e| StitchError::Other(format!("enable GPU stacked replay: {e}")))?;
            let (atlas_w, atlas_h) = session.stacked_atlas_dims().ok_or_else(|| {
                StitchError::Other("stacked_atlas_dims missing after enable".into())
            })?;
            let prepared = crate::stacked_video::replay::GpuAtlasRecorder::prepare(
                &cfg.path,
                cfg.encoder,
                atlas_w,
                atlas_h,
                cfg.scale.is_some(),
            )
            .map_err(|e| StitchError::Other(format!("prepare GPU replay recorder: {e}")))?;
            Ok(PreparedReplay::Gpu {
                path: cfg.path,
                tile_w,
                tile_h,
                atlas_w,
                atlas_h,
                prepared,
            })
        }
        _ => {
            if cfg.scale.is_some() {
                log::warn!("reco-io: --replay-scale ignored on CPU-resident source");
            }
            let (prepared, rotations, full_range) =
                HostReplayRecorder::prepare(source, &cfg.path, cfg.encoder, cfg.scale.is_some())
                    .map_err(|e| StitchError::Other(format!("replay recording prepare: {e}")))?;
            Ok(PreparedReplay::Cpu {
                path: cfg.path,
                prepared,
                rotations,
                full_range,
            })
        }
    }
}

fn zero_frame_error(start_frame: u64, start_secs: f64, sync_offset: i64) -> StitchError {
    if start_frame > 0 {
        StitchError::Other(format!(
            "no video frames remain at start time ({start_secs:.2}s)"
        ))
    } else if sync_offset != 0 {
        StitchError::Other(format!(
            "no video frames produced (sync offset {sync_offset} exceeds available frames)"
        ))
    } else {
        StitchError::Other("no video frames produced from input".into())
    }
}

fn verify_output_non_empty(output: &Path, frame_count: u64) -> Result<(), StitchError> {
    if frame_count == 0 || crate::output::is_network_destination(output) {
        return Ok(());
    }
    match crate::ffmpeg::decoder::VideoDecoder::open_software(output) {
        Ok(d) => {
            if d.width() == 0 || d.height() == 0 || d.duration_secs().unwrap_or(0.0) <= 0.0 {
                return Err(StitchError::EmptyOutput {
                    path: output.display().to_string(),
                });
            }
        }
        Err(e) => log::warn!(
            "post-run probe of {} failed ({e}); trusting encoder",
            output.display()
        ),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use reco_core::calibration::{Framing, Lens};
    use reco_core::projection::{CameraRig, Cylinder};
    use reco_core::source::{
        FrameSet, Nv12Data, SourceError, SourceFrame, SourceInfo, Yuv420pData,
    };

    use super::*;

    struct SyntheticSource {
        size: (u32, u32),
        frames: usize,
        emitted: usize,
        nv12: bool,
        native: bool,
        fail_at_end: bool,
        stopped: Arc<AtomicBool>,
    }

    impl Drop for SyntheticSource {
        fn drop(&mut self) {
            self.stopped.store(true, Ordering::SeqCst);
        }
    }

    impl FrameSource for SyntheticSource {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                layout: reco_core::source::StreamLayout::separate(vec![self.size; 2]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: Some(self.frames as u64),
            }
        }

        fn is_gpu_resident(&self) -> bool {
            self.native
        }

        #[cfg(feature = "gpu")]
        fn input_format(&self) -> reco_core::render::renderer::InputFormat {
            if self.nv12 {
                reco_core::render::renderer::InputFormat::Nv12
            } else {
                reco_core::render::renderer::InputFormat::Yuv420p
            }
        }

        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            if self.emitted >= self.frames {
                return if self.fail_at_end {
                    Err(SourceError::Read {
                        reason: "capture failed".into(),
                    })
                } else {
                    Ok(None)
                };
            }
            let idx = self.emitted;
            self.emitted += 1;
            let (w, h) = self.size;
            let y = vec![160 + (idx % 4) as u8 * 15; (w * h) as usize];
            let images = if self.nv12 {
                let img = Arc::new(Nv12Data {
                    size: (w, h),
                    y,
                    uv: vec![128; (w * h / 2) as usize],
                });
                FrameSet::Nv12(vec![img.clone(), img])
            } else {
                let img = Arc::new(Yuv420pData {
                    size: (w, h),
                    y,
                    u: vec![128; (w * h / 4) as usize],
                    v: vec![128; (w * h / 4) as usize],
                });
                FrameSet::Yuv420p(vec![img.clone(), img])
            };
            let pts_us = idx as i64 * 1_000_000 / 30 + if idx >= 2 { 66_667 } else { 0 };
            Ok(Some(SourceFrame {
                images,
                pts_us: Some(pts_us),
                capture: None,
            }))
        }
    }

    fn stereo_cal(w: u32, h: u32) -> Calibration {
        let lens = Lens::fisheye(
            w,
            h,
            w as f64 / 2.0,
            w as f64 / 2.0,
            w as f64 / 2.0,
            h as f64 / 2.0,
            [0.0; 4],
        );
        Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        )
    }

    #[test]
    fn preflight_validation_guards_preserve_existing_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("keep.mp4");
        std::fs::write(&output, b"sentinel").unwrap();
        let stop = Arc::new(AtomicBool::new(false));

        // 1. Path collision (hardlink + file: URL chapter).
        let alias = dir.path().join("events.jsonl");
        std::fs::hard_link(&output, &alias).unwrap();
        let err = run_stitch_job(
            SourceSpec::file("missing.mp4").into(),
            "missing.json".into(),
            &output,
            StitchConfig {
                events_path: Some(alias),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("distinct"), "{err}");

        let chapter = dir.path().join("seg2.mkv");
        std::fs::write(&chapter, b"chapter").unwrap();
        let chained =
            crate::FileInput::from_segments(vec![dir.path().join("seg1.mkv"), chapter.clone()])
                .unwrap();
        let err = run_stitch_job(
            SourceSpec::file(chained).into(),
            "missing.json".into(),
            dir.path().join("out.mp4"),
            StitchConfig {
                replay: Some(ReplayConfig::new(format!("file:{}", chapter.display()))),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("distinct"), "{err}");
        assert_eq!(std::fs::read(&chapter).unwrap(), b"chapter");

        #[cfg(unix)]
        {
            let target = dir.path().join("new.mp4");
            let sym = dir.path().join("dangling");
            std::os::unix::fs::symlink(&target, &sym).unwrap();
            let err = run_stitch_job(
                SourceSpec::file("missing.mp4").into(),
                "missing.json".into(),
                &target,
                StitchConfig {
                    events_path: Some(sym),
                    ..Default::default()
                },
                StitchHooks::default(),
                &stop,
            )
            .unwrap_err();
            assert!(err.to_string().contains("symlink"), "{err}");
            assert!(!target.exists());
        }

        // 2. Device without encoder rejected before calibration load.
        let err = run_stitch_job(
            SourceSpec::file("missing.mp4").into(),
            "missing.json".into(),
            "out.mp4",
            StitchConfig {
                encoder_device: Some("/dev/dri/renderD129".into()),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(!matches!(err, StitchError::Calibration(_)));

        // 3. Arity mismatch rejected before opening files.
        let err = run_stitch_job(
            SourceSpec::file("does-not-exist.mp4").into(),
            stereo_cal(640, 360).into(),
            &output,
            StitchConfig::default(),
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("consumes 2 camera(s), but 1 were given")
        );

        // 4. Oversized native panorama H.264 rejected before opening files.
        let err = run_stitch_job(
            SourceSpec::stereo_files("missing-l.mp4", "missing-r.mp4").into(),
            stereo_cal(3840, 2160).into(),
            &output,
            StitchConfig {
                codec: Some(Codec::H264),
                geometry: OutputGeometry::NativePanorama { max_width: None },
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("--codec hevc") && err.to_string().contains("4096"));

        // 5. Empty sub-frame window rejected without touching output.
        let src_stopped = Arc::new(AtomicBool::new(false));
        let err = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (64, 32),
                frames: 2,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: src_stopped.clone(),
            }),
            stereo_cal(64, 32).into(),
            &output,
            StitchConfig {
                cpu_stitch: true,
                window: ProcessingWindow::until(0.005).unwrap(),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            StitchError::Window(ProcessingWindowError::EmptyFrameRange { .. })
        ));
        assert!(src_stopped.load(Ordering::SeqCst));
        assert_eq!(std::fs::read(&output).unwrap(), b"sentinel");

        // 6. Container inference vs explicit override.
        let default_cfg = StitchConfig::default();
        assert_eq!(
            default_cfg.resolved_container(Path::new("out.mkv")),
            Container::Mkv
        );
        assert_eq!(
            default_cfg.resolved_container(Path::new("out.mov")),
            Container::Mov
        );
        let explicit = StitchConfig {
            container: Some(Container::Mp4Fragmented),
            ..Default::default()
        };
        assert_eq!(
            explicit.resolved_container(Path::new("out.mkv")),
            Container::Mp4Fragmented
        );
    }

    #[test]
    fn supplied_source_guards_lifecycle_mod4_alignment_and_native_hevc() {
        let dir = tempfile::tempdir().unwrap();
        let stop = Arc::new(AtomicBool::new(false));

        // Supplied-source guards (start window, sync_offset, audio, native GPU, arity).
        for case in 0..5 {
            let out = dir.path().join(format!("guard_{case}.mp4"));
            let stopped = Arc::new(AtomicBool::new(false));
            let mut cal = stereo_cal(64, 32);
            if case == 4 {
                cal.projection = Cylinder::default().into();
            }
            let mut cfg = StitchConfig {
                cpu_stitch: true,
                ..Default::default()
            };
            match case {
                0 => cfg.window = ProcessingWindow::from_start(1.0).unwrap(),
                1 => cfg.sync_offset = Some(0),
                2 => cfg.audio = Some(AudioMode::CopyFrom(0)),
                _ => {}
            }
            assert!(
                run_stitch_job(
                    StitchInput::supplied(SyntheticSource {
                        size: (64, 32),
                        frames: 2,
                        emitted: 0,
                        nv12: false,
                        native: case == 3,
                        fail_at_end: false,
                        stopped: stopped.clone(),
                    }),
                    cal.into(),
                    &out,
                    cfg,
                    StitchHooks::default(),
                    &stop,
                )
                .is_err()
            );
            assert!(stopped.load(Ordering::SeqCst));
            assert!(!out.exists());
        }

        // Host formats (YUV420P + NV12), lookahead, CPU replay, finalizing order, and failure finalize.
        for (nv12, lookahead, fail) in [(false, 0.1, false), (true, 0.0, true)] {
            let out = dir.path().join(format!("life_{nv12}_{fail}.mp4"));
            let replay = dir.path().join(format!("life_{nv12}_{fail}.mkv"));
            let stopped = Arc::new(AtomicBool::new(false));
            let fin_checked = Arc::new(AtomicBool::new(false));
            let fin_flag = fin_checked.clone();
            let src_flag = stopped.clone();
            let res = run_stitch_job(
                StitchInput::supplied(SyntheticSource {
                    size: (64, 32),
                    frames: 8,
                    emitted: 0,
                    nv12,
                    native: false,
                    fail_at_end: fail,
                    stopped: stopped.clone(),
                }),
                stereo_cal(64, 32).into(),
                &out,
                StitchConfig {
                    cpu_stitch: true,
                    geometry: OutputGeometry::Fixed {
                        width: 64,
                        height: 32,
                        fixed_pose: None,
                    },
                    encoder_name: Some("libx264".into()),
                    preset: Some("ultrafast".into()),
                    lookahead_secs: lookahead,
                    lookahead_memory_bytes: Some(1024 * 1024),
                    replay: (!nv12).then(|| ReplayConfig::new(&replay)),
                    ..Default::default()
                },
                StitchHooks {
                    on_session: Some(Box::new(|s, _| {
                        s.set_constrained_look(false);
                        Ok(())
                    })),
                    on_finalizing: Some(Box::new(move || {
                        assert!(!src_flag.load(Ordering::SeqCst));
                        fin_flag.store(true, Ordering::SeqCst);
                    })),
                    ..Default::default()
                },
                &stop,
            );
            assert!(fin_checked.load(Ordering::SeqCst));
            assert!(stopped.load(Ordering::SeqCst));
            if fail {
                assert!(res.unwrap_err().to_string().contains("capture failed"));
            } else {
                assert_eq!(res.unwrap().frames_processed, 8);
                let mut rdec =
                    crate::ffmpeg::decoder::VideoDecoder::open_software(&replay).unwrap();
                assert_eq!(std::iter::from_fn(|| rdec.next_frame().unwrap()).count(), 8);
            }
            let mut dec = crate::ffmpeg::decoder::VideoDecoder::open_software(&out).unwrap();
            let count = std::iter::from_fn(|| dec.next_frame().unwrap()).count();
            assert!(if fail { count > 0 } else { count == 8 });
        }

        // Mod-4 width alignment (642 -> 640).
        let mod4_out = dir.path().join("mod4.mp4");
        let res = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (128, 72),
                frames: 2,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(3840, 2160).into(),
            &mod4_out,
            StitchConfig {
                cpu_stitch: true,
                geometry: OutputGeometry::Fixed {
                    width: 642,
                    height: 360,
                    fixed_pose: None,
                },
                preset: Some("ultrafast".into()),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(res.frames_processed, 2);
        let dec = crate::ffmpeg::decoder::VideoDecoder::open_software(&mod4_out).unwrap();
        assert_eq!((dec.width(), dec.height()), (640, 360));

        // >4K native panorama HEVC with QuickTime hvc1 tag.
        if ffmpeg_next::encoder::find_by_name("libx265").is_some() {
            let cal = stereo_cal(3840, 2160);
            let expected = cal.fit_map(FitMapRequest::Perspective, Some(4200)).unwrap();
            let hevc_out = dir.path().join("native-hevc.mp4");
            let res = run_stitch_job(
                StitchInput::supplied(SyntheticSource {
                    size: (128, 72),
                    frames: 3,
                    emitted: 0,
                    nv12: false,
                    native: false,
                    fail_at_end: false,
                    stopped: Arc::new(AtomicBool::new(false)),
                }),
                cal.into(),
                &hevc_out,
                StitchConfig {
                    cpu_stitch: true,
                    codec: Some(Codec::HEVC),
                    preset: Some("ultrafast".into()),
                    geometry: OutputGeometry::NativePanorama {
                        max_width: Some(4200),
                    },
                    ..Default::default()
                },
                StitchHooks::default(),
                &stop,
            )
            .unwrap();
            assert_eq!(res.frames_processed, 3);
            let ictx = ffmpeg_next::format::input(&hevc_out).unwrap();
            let stream = ictx
                .streams()
                .best(ffmpeg_next::media::Type::Video)
                .unwrap();
            let params = stream.parameters();
            assert_eq!(params.id(), ffmpeg_next::codec::Id::HEVC);
            // SAFETY: `params` is live for this inspection.
            assert_eq!(
                unsafe { (*params.as_ptr()).codec_tag },
                u32::from_le_bytes(*b"hvc1")
            );
            let mut dec = crate::ffmpeg::decoder::VideoDecoder::open_software(&hevc_out).unwrap();
            assert_eq!(
                (dec.width(), dec.height()),
                (expected.width, expected.height)
            );
            let frame = dec.next_frame().unwrap().unwrap();
            assert!(*frame.y.iter().min().unwrap() > 100);
        }
    }

    #[test]
    fn resolve_delivery_plan_policy_matrix() {
        use ffmpeg_next::color::{Primaries, Space, TransferCharacteristic};
        use reco_core::render::color::{ColorPrimaries, ColorTransfer};

        let hdr_meta = ColorMetadata {
            primaries: Some(Primaries::BT2020),
            transfer: Some(TransferCharacteristic::ARIB_STD_B67),
            space: Some(Space::BT2020NCL),
            ..Default::default()
        };
        let hdr_yuv = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            transfer: ColorTransfer::Hlg,
            primaries: ColorPrimaries::Bt2020,
            ..Default::default()
        };
        let sdr_meta = ColorMetadata::default();
        let sdr_yuv = YuvColor::default();
        let mp4 = Path::new("out.mp4");
        let flv = Path::new("out.flv");

        // HDR + Auto + GPU + MP4 => 10-bit passthrough.
        let p = resolve_delivery_plan(
            hdr_meta,
            hdr_yuv,
            &StitchConfig::default(),
            Container::Mp4,
            mp4,
            true,
        )
        .unwrap();
        assert_eq!(
            (
                p.bit_depth,
                p.output_color_mode,
                p.encoder_color,
                p.delivery_matrix
            ),
            (
                BitDepth::Ten,
                OutputColorMode::Passthrough,
                hdr_meta,
                YuvMatrix::Bt2020Ncl
            )
        );

        // HDR + Auto + (H.264 / FLV / RTMP / CPU / BitDepthPolicy::Eight) => 8-bit BT.2390 SDR BT.709.
        for (cfg, container, path, gpu) in [
            (
                StitchConfig {
                    codec: Some(Codec::H264),
                    ..Default::default()
                },
                Container::Mp4,
                mp4,
                true,
            ),
            (
                StitchConfig {
                    encoder_name: Some("libx264".into()),
                    ..Default::default()
                },
                Container::Mp4,
                mp4,
                true,
            ),
            (StitchConfig::default(), Container::Flv, flv, true),
            (
                StitchConfig {
                    stream_url: Some("rtmp://127.0.0.1/live/k".into()),
                    ..Default::default()
                },
                Container::Mp4,
                mp4,
                true,
            ),
            (StitchConfig::default(), Container::Mp4, mp4, false),
            (
                StitchConfig {
                    bit_depth: BitDepthPolicy::Eight,
                    ..Default::default()
                },
                Container::Mp4,
                mp4,
                true,
            ),
        ] {
            let p = resolve_delivery_plan(hdr_meta, hdr_yuv, &cfg, container, path, gpu).unwrap();
            assert_eq!(p.bit_depth, BitDepth::Eight);
            assert_eq!(
                p.output_color_mode,
                OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390)
            );
            assert_eq!(p.encoder_color, ColorMetadata::sdr_bt709());
            assert_eq!(p.delivery_matrix, YuvMatrix::Bt709);
        }

        // SDR + BitDepthPolicy::Ten + GPU => 10-bit HEVC with explicit BT.709 tags.
        let p = resolve_delivery_plan(
            sdr_meta,
            sdr_yuv,
            &StitchConfig {
                bit_depth: BitDepthPolicy::Ten,
                ..Default::default()
            },
            Container::Mp4,
            mp4,
            true,
        )
        .unwrap();
        assert_eq!(p.bit_depth, BitDepth::Ten);
        assert_eq!(p.output_color_mode, OutputColorMode::Passthrough);
        assert_eq!(p.encoder_color, ColorMetadata::sdr_bt709());
        assert_eq!(p.delivery_matrix, YuvMatrix::Bt709);

        // HDR + BitDepthPolicy::Ten + ToneMapPolicy::Reinhard => 10-bit tone-mapped BT.709.
        let p = resolve_delivery_plan(
            hdr_meta,
            hdr_yuv,
            &StitchConfig {
                bit_depth: BitDepthPolicy::Ten,
                tone_map: ToneMapPolicy::Reinhard,
                ..Default::default()
            },
            Container::Mp4,
            mp4,
            true,
        )
        .unwrap();
        assert_eq!(p.bit_depth, BitDepth::Ten);
        assert_eq!(
            p.output_color_mode,
            OutputColorMode::ToneMapSdr(ToneMapOperator::ReinhardExtended)
        );
        assert_eq!(p.encoder_color, ColorMetadata::sdr_bt709());
        assert_eq!(p.delivery_matrix, YuvMatrix::Bt709);

        // Supplied HDR source with empty FFmpeg metadata retains HDR VUI tags on both 10-bit
        // auto passthrough and explicit 8-bit passthrough.
        for (cfg, expected_depth) in [
            (StitchConfig::default(), BitDepth::Ten),
            (
                StitchConfig {
                    bit_depth: BitDepthPolicy::Eight,
                    tone_map: ToneMapPolicy::Off,
                    ..Default::default()
                },
                BitDepth::Eight,
            ),
        ] {
            let p = resolve_delivery_plan(
                ColorMetadata::default(),
                hdr_yuv,
                &cfg,
                Container::Mp4,
                mp4,
                true,
            )
            .unwrap();
            assert_eq!(p.bit_depth, expected_depth);
            assert_eq!(p.output_color_mode, OutputColorMode::Passthrough);
            assert_eq!(p.encoder_color, hdr_meta);
            assert_eq!(p.delivery_matrix, YuvMatrix::Bt2020Ncl);
        }

        // Supplied SDR BT.709 primaries on BT.2020 NCL matrix retains explicit BT.709 primaries
        // so reopening does not infer BT.2020 HDR from the matrix tag alone.
        let sdr_on_bt2020_matrix = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            transfer: ColorTransfer::Sdr,
            primaries: ColorPrimaries::Bt709,
            ..Default::default()
        };
        let p = resolve_delivery_plan(
            ColorMetadata::default(),
            sdr_on_bt2020_matrix,
            &StitchConfig::default(),
            Container::Mp4,
            mp4,
            true,
        )
        .unwrap();
        assert_eq!(p.bit_depth, BitDepth::Eight);
        assert_eq!(p.output_color_mode, OutputColorMode::Passthrough);
        assert_eq!(p.encoder_color.primaries, Some(Primaries::BT709));
        assert_eq!(
            p.encoder_color.transfer,
            Some(TransferCharacteristic::BT709)
        );
        assert_eq!(p.encoder_color.space, Some(Space::BT2020NCL));
        assert!(!p.encoder_color.is_hdr());

        // SRT (Matroska) permits 10-bit HEVC HDR passthrough on Auto and explicit BitDepthPolicy::Ten.
        let srt = Path::new("srt://127.0.0.1:9000");
        let p = resolve_delivery_plan(
            hdr_meta,
            hdr_yuv,
            &StitchConfig::default(),
            Container::Mkv,
            srt,
            true,
        )
        .unwrap();
        assert_eq!(p.bit_depth, BitDepth::Ten);
        assert_eq!(p.output_color_mode, OutputColorMode::Passthrough);
        assert_eq!(p.encoder_color, hdr_meta);

        // Static HDR metadata policy: preserved on ungraded passthrough, clli dropped when graded
        // or color-matched, and completely stripped on HDR->SDR tone-mapping.
        let mut hdr_with_static = hdr_meta;
        hdr_with_static.hdr_static = crate::ffmpeg::HdrStaticMetadata::test_populated();
        let p_pass = resolve_delivery_plan(
            hdr_with_static,
            hdr_yuv,
            &StitchConfig::default(),
            Container::Mp4,
            mp4,
            true,
        )
        .unwrap();
        assert_eq!(p_pass.encoder_color.hdr_static, hdr_with_static.hdr_static);
        let p_graded = resolve_delivery_plan(
            hdr_with_static,
            hdr_yuv,
            &StitchConfig {
                color_grade: ColorGradeMode::Auto,
                ..Default::default()
            },
            Container::Mp4,
            mp4,
            true,
        )
        .unwrap();
        assert!(p_graded.encoder_color.hdr_static.has_mastering_display());
        assert!(!p_graded.encoder_color.hdr_static.has_content_light());
        assert!(p_graded.encoder_color.hdr_static.has_ambient_viewing());
        let p_tm = resolve_delivery_plan(
            hdr_with_static,
            hdr_yuv,
            &StitchConfig {
                tone_map: ToneMapPolicy::Bt2390,
                ..Default::default()
            },
            Container::Mp4,
            mp4,
            true,
        )
        .unwrap();
        assert!(p_tm.encoder_color.hdr_static.is_empty());
        let p_forced = resolve_delivery_plan(
            sdr_meta,
            sdr_yuv,
            &StitchConfig {
                bit_depth: BitDepthPolicy::Ten,
                ..Default::default()
            },
            Container::Mkv,
            srt,
            true,
        )
        .unwrap();
        assert_eq!(p_forced.bit_depth, BitDepth::Ten);
        assert_eq!(p_forced.encoder_color, ColorMetadata::sdr_bt709());

        // Explicit contradictions fail fast.
        for (cfg, container, path, gpu, needle) in [
            (
                StitchConfig {
                    tone_map: ToneMapPolicy::Off,
                    codec: Some(Codec::H264),
                    ..Default::default()
                },
                Container::Mp4,
                mp4,
                true,
                "HEVC Main 10",
            ),
            (
                StitchConfig {
                    tone_map: ToneMapPolicy::Off,
                    ..Default::default()
                },
                Container::Mp4,
                mp4,
                false,
                "requires GPU rendering",
            ),
            (
                StitchConfig {
                    bit_depth: BitDepthPolicy::Ten,
                    codec: Some(Codec::H264),
                    ..Default::default()
                },
                Container::Mp4,
                mp4,
                true,
                "HEVC Main 10",
            ),
            (
                StitchConfig {
                    bit_depth: BitDepthPolicy::Ten,
                    ..Default::default()
                },
                Container::Flv,
                flv,
                true,
                "incompatible with FLV or RTMP",
            ),
        ] {
            let err =
                resolve_delivery_plan(hdr_meta, hdr_yuv, &cfg, container, path, gpu).unwrap_err();
            assert!(err.to_string().contains(needle), "unexpected error: {err}");
        }

        // on_session hook mutating output_color_mode after delivery planning must fail fast.
        let dir = tempfile::tempdir().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let err = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (128, 72),
                frames: 1,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(128, 72).into(),
            dir.path().join("hook-reject.mp4"),
            StitchConfig {
                cpu_stitch: true,
                preset: Some("ultrafast".into()),
                ..Default::default()
            },
            StitchHooks {
                on_session: Some(Box::new(|session, _| {
                    session.set_output_color_mode(OutputColorMode::ToneMapSdr(
                        ToneMapOperator::Bt2390,
                    ));
                    Ok(())
                })),
                ..Default::default()
            },
            &stop,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("output_color_mode"),
            "unexpected hook error: {err}"
        );
    }

    #[test]
    fn realtime_deadline_enables_for_srt_rtmp_stream_url_and_live_sources() {
        // File-to-SRT / RTMP / UDP streaming uses paced live egress and requires live deadlines.
        for url in [
            "srt://127.0.0.1:9000",
            "rtmp://live.example.com/app/key",
            "rtmps://live.example.com/app/key",
            "udp://127.0.0.1:5000",
        ] {
            assert!(
                is_realtime_deadline(false, None, Path::new(url)),
                "expected realtime_deadline for {url}"
            );
        }
        // Local file outputs with offline sources keep offline batch semantics.
        for local in ["/tmp/match.mp4", "match.mkv", "file:///tmp/match.mp4"] {
            assert!(
                !is_realtime_deadline(false, None, Path::new(local)),
                "unexpected realtime_deadline for local output {local}"
            );
        }
        // Secondary stream_url or live source enables real-time deadlines even for local files.
        assert!(is_realtime_deadline(
            false,
            Some("rtmp://live.example.com/app/key"),
            Path::new("/tmp/match.mp4")
        ));
        assert!(is_realtime_deadline(
            true,
            None,
            Path::new("/tmp/match.mp4")
        ));
    }

    #[test]
    fn late_replay_and_lookahead_failures_preserve_playable_primary_export() {
        let dir = tempfile::tempdir().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let primary = dir.path().join("existing_primary.mp4");

        // Build a real playable 4-frame primary export to serve as the sentinel destination.
        let seed_res = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (64, 32),
                frames: 4,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(64, 32).into(),
            &primary,
            StitchConfig {
                cpu_stitch: true,
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(seed_res.frames_processed, 4);
        let original_bytes = std::fs::read(&primary).unwrap();
        assert!(!original_bytes.is_empty());
        let mut seed_dec = crate::ffmpeg::decoder::VideoDecoder::open_software(&primary).unwrap();
        assert_eq!(
            std::iter::from_fn(|| seed_dec.next_frame().unwrap()).count(),
            4
        );

        let assert_primary_intact = |label: &str, replay_path: &Path| {
            assert_eq!(
                std::fs::read(&primary).unwrap(),
                original_bytes,
                "{label}: existing primary export bytes were modified"
            );
            assert!(
                !replay_path.exists(),
                "{label}: partial replay file was created at {}",
                replay_path.display()
            );
        };

        // 1. Unscaled UHD replay exceeds H.264 encoder limits (3840x4320 > 4096x4096).
        // Primary is already HEVC when libx265 is present, or 64x32 H.264 otherwise.
        let primary_codec = ffmpeg_next::encoder::find_by_name("libx265")
            .is_some()
            .then_some(Codec::HEVC);
        let replay_unscaled = dir.path().join("fail_unscaled.mkv");
        let err = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (3840, 2160),
                frames: 0,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(3840, 2160).into(),
            &primary,
            StitchConfig {
                cpu_stitch: true,
                codec: primary_codec,
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                replay: Some(ReplayConfig::new(&replay_unscaled)),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("3840x4320")
                && msg.contains("4096x4096")
                && msg.contains("--replay-scale")
                && !msg.contains("--codec hevc")
                && !msg.contains("--max-width"),
            "unexpected unscaled UHD replay error: {msg}"
        );
        assert_primary_intact("unscaled UHD replay", &replay_unscaled);

        // GPU-pack replay hint also points to --replay-scale / replay encoder, not primary flags.
        #[cfg(feature = "gpu")]
        {
            let gpu_err = crate::stacked_video::replay::GpuAtlasRecorder::prepare(
                &replay_unscaled,
                StackedEncoderConfig::default(),
                3840,
                4320,
                false,
            )
            .err()
            .expect("3840x4320 H.264 GPU replay must be rejected");
            let gpu_msg = gpu_err.to_string();
            assert!(
                gpu_msg.contains("3840x4320")
                    && gpu_msg.contains("--replay-scale")
                    && !gpu_msg.contains("--codec hevc")
                    && !gpu_msg.contains("--max-width"),
                "unexpected GPU replay hint: {gpu_msg}"
            );
            assert!(!replay_unscaled.exists());
        }

        // 2. Forced host delivery ignores --replay-scale and hits full-size replay encoder limits.
        let replay_host_scaled = dir.path().join("fail_host_scaled.mkv");
        let mut host_replay = ReplayConfig::new(&replay_host_scaled);
        host_replay.scale = Some((640, 360));
        let err = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (3840, 2160),
                frames: 0,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(3840, 2160).into(),
            &primary,
            StitchConfig {
                cpu_stitch: true,
                force_cpu_decode: true,
                codec: primary_codec,
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                replay: Some(host_replay),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("3840x4320")
                && msg.contains("--replay-scale")
                && msg.contains("ignored on CPU-resident")
                && !msg.contains("--codec hevc")
                && !msg.contains("--max-width"),
            "unexpected forced-host replay error: {msg}"
        );
        assert_primary_intact("forced host replay scale", &replay_host_scaled);

        // 3. Lookahead budget admission fails before opening primary or replay outputs.
        let replay_lookahead = dir.path().join("fail_lookahead.mkv");
        let err = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (64, 32),
                frames: 4,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(64, 32).into(),
            &primary,
            StitchConfig {
                cpu_stitch: true,
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                lookahead_secs: 1.5,
                lookahead_memory_bytes: Some(6144),
                replay: Some(ReplayConfig::new(&replay_lookahead)),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("lookahead"),
            "unexpected lookahead rejection: {err}"
        );
        assert_primary_intact("lookahead budget rejection", &replay_lookahead);

        // 4a. Replay encoder codec open fails (missing encoder name).
        let replay_bad_codec = dir.path().join("fail_bad_codec.mkv");
        let mut bad_codec_replay = ReplayConfig::new(&replay_bad_codec);
        bad_codec_replay.encoder.inner.encoder_name = Some("nonexistent_replay_codec".into());
        let err = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (64, 32),
                frames: 4,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(64, 32).into(),
            &primary,
            StitchConfig {
                cpu_stitch: true,
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                replay: Some(bad_codec_replay),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("nonexistent_replay_codec"),
            "unexpected bad replay codec error: {err}"
        );
        assert_primary_intact("replay codec open failure", &replay_bad_codec);

        // 4b. Replay output in a nonexistent directory is rejected upfront without touching primary.
        let replay_missing_dir = dir.path().join("missing-dir").join("fail_open.mkv");
        let err = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (64, 32),
                frames: 4,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(64, 32).into(),
            &primary,
            StitchConfig {
                cpu_stitch: true,
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                replay: Some(ReplayConfig::new(&replay_missing_dir)),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("parent directory does not exist"),
            "unexpected replay path open error: {err}"
        );
        assert_primary_intact("replay file open failure", &replay_missing_dir);

        // 5. Positive scaled-replay run succeeds end-to-end (GPU zero-copy scales tiles when
        // available; host fallback still succeeds cleanly with playable primary and replay).
        let input_clip = dir.path().join("clip_320x180.mp4");
        {
            let enc_cfg = EncoderConfig {
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                ..Default::default()
            };
            let mut enc = VideoEncoder::new(
                &input_clip,
                320,
                180,
                ffmpeg_next::Rational(30, 1),
                &enc_cfg,
            )
            .unwrap();
            let y = vec![140u8; 320 * 180];
            let u = vec![128u8; 160 * 90];
            let v = vec![128u8; 160 * 90];
            for _ in 0..4 {
                enc.write_yuv420p_planes(&y, &u, &v, None).unwrap();
            }
            enc.finish().unwrap();
        }
        let ok_primary = dir.path().join("ok_primary.mp4");
        let ok_replay = dir.path().join("ok_replay_scaled.mkv");
        let mut ok_replay_cfg = ReplayConfig::new(&ok_replay);
        ok_replay_cfg.scale = Some((160, 90));
        #[cfg(feature = "gpu")]
        let use_cpu = reco_core::gpu::GpuContext::new_blocking().is_err();
        #[cfg(not(feature = "gpu"))]
        let use_cpu = true;
        let ok_res = run_stitch_job(
            SourceSpec::stereo_files(input_clip.as_path(), input_clip.as_path()).into(),
            stereo_cal(320, 180).into(),
            &ok_primary,
            StitchConfig {
                cpu_stitch: use_cpu,
                preset: use_cpu.then(|| "ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 320,
                    height: 180,
                    fixed_pose: None,
                },
                replay: Some(ok_replay_cfg),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(ok_res.frames_processed, 4);
        let mut pdec = crate::ffmpeg::decoder::VideoDecoder::open_software(&ok_primary).unwrap();
        assert_eq!(std::iter::from_fn(|| pdec.next_frame().unwrap()).count(), 4);
        let mut rdec = crate::ffmpeg::decoder::VideoDecoder::open_software(&ok_replay).unwrap();
        let is_host_decode = matches!(
            ok_res.decode_mode.as_str(),
            crate::ffmpeg::decoder::catalog::HOST_FILE_MODE_LABEL
                | crate::ffmpeg::decoder::catalog::HOST_FILE_NV12_MODE_LABEL
                | crate::ffmpeg::decoder::catalog::HOST_FILE_P010_MODE_LABEL
        );
        let expected_replay_dims = if !use_cpu && !is_host_decode {
            (160, 180)
        } else {
            (320, 360)
        };
        assert_eq!((rdec.width(), rdec.height()), expected_replay_dims);
        assert_eq!(std::iter::from_fn(|| rdec.next_frame().unwrap()).count(), 4);
    }

    #[test]
    fn partial_open_and_metadata_failures_preserve_primary_replay_and_events() {
        let dir = tempfile::tempdir().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let make_source = || {
            StitchInput::supplied(SyntheticSource {
                size: (64, 32),
                frames: 3,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            })
        };

        // Seed existing playable primary, playable replay, and JSONL events files.
        let primary = dir.path().join("existing_primary.mp4");
        let replay = dir.path().join("existing_replay.mkv");
        let events = dir.path().join("existing_events.jsonl");
        let seed_res = run_stitch_job(
            make_source(),
            stereo_cal(64, 32).into(),
            &primary,
            StitchConfig {
                cpu_stitch: true,
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                replay: Some(ReplayConfig::new(&replay)),
                events_path: Some(events.clone()),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(seed_res.frames_processed, 3);
        let original_primary = std::fs::read(&primary).unwrap();
        let original_replay = std::fs::read(&replay).unwrap();
        let original_events = std::fs::read(&events).unwrap();
        assert!(!original_primary.is_empty());
        assert!(!original_replay.is_empty());
        assert!(!original_events.is_empty());

        let assert_all_intact = |case: &str| {
            assert_eq!(
                std::fs::read(&primary).unwrap(),
                original_primary,
                "{case}: primary output was altered"
            );
            assert_eq!(
                std::fs::read(&replay).unwrap(),
                original_replay,
                "{case}: replay output was altered"
            );
            assert_eq!(
                std::fs::read(&events).unwrap(),
                original_events,
                "{case}: events output was altered"
            );
        };

        let base_cfg = || StitchConfig {
            cpu_stitch: true,
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            geometry: OutputGeometry::Fixed {
                width: 64,
                height: 32,
                fixed_pose: None,
            },
            replay: Some(ReplayConfig::new(&replay)),
            events_path: Some(events.clone()),
            ..Default::default()
        };

        // 1. Primary in nonexistent directory leaves existing replay and events intact.
        let missing_primary = dir.path().join("missing_dir").join("out.mp4");
        let err = run_stitch_job(
            make_source(),
            stereo_cal(64, 32).into(),
            &missing_primary,
            base_cfg(),
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("parent directory"), "{err}");
        assert!(!missing_primary.exists());
        assert_all_intact("primary missing parent dir");

        // 2. Primary pointing to an existing directory leaves replay and events intact.
        let existing_dir = dir.path().join("subdir");
        std::fs::create_dir(&existing_dir).unwrap();
        let err = run_stitch_job(
            make_source(),
            stereo_cal(64, 32).into(),
            &existing_dir,
            base_cfg(),
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("directory"), "{err}");
        assert_all_intact("primary is directory");

        // 3. Events in nonexistent directory leaves primary and replay intact.
        let mut bad_events_cfg = base_cfg();
        let missing_events = dir.path().join("missing_events").join("events.jsonl");
        bad_events_cfg.events_path = Some(missing_events.clone());
        let err = run_stitch_job(
            make_source(),
            stereo_cal(64, 32).into(),
            &primary,
            bad_events_cfg,
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("parent directory"), "{err}");
        assert!(!missing_events.exists());
        assert_all_intact("events missing parent dir");

        // 4. Embedded NUL in metadata_comment fails with InvalidConfig before opening any file.
        let mut bad_meta_cfg = base_cfg();
        bad_meta_cfg.metadata_comment = Some("bad\0tag".into());
        let err = run_stitch_job(
            make_source(),
            stereo_cal(64, 32).into(),
            &primary,
            bad_meta_cfg,
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(
            matches!(err, StitchError::Encoder(SinkError::Init { .. }))
                && err.to_string().contains("NUL"),
            "unexpected metadata_comment error: {err}"
        );
        assert_all_intact("metadata_comment NUL via stitch_job");

        // 5. Direct VideoEncoder::open_rendered rejects NUL metadata_comment before touching primary.
        let direct_err = VideoEncoder::open_rendered(
            &primary,
            64,
            32,
            (30, 1),
            &EncoderConfig {
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                metadata_comment: Some("bad\0tag".into()),
                ..Default::default()
            },
        )
        .err()
        .expect("NUL metadata comment must fail");
        assert!(
            matches!(
                direct_err,
                crate::ffmpeg::encoder::EncodeError::InvalidConfig(_)
            ),
            "expected InvalidConfig, got {direct_err}"
        );
        assert_all_intact("metadata_comment NUL via VideoEncoder::open_rendered");

        // 5b. Protocol-prefixed local outputs (`file:file:...`, `tee:...`, `tee:///...`) are
        // rejected cleanly without touching existing primary, replay, or events files.
        for bad_out in [
            format!("file:file:{}", primary.display()),
            format!("tee:{}", primary.display()),
            format!("tee:///{}", primary.display()),
        ] {
            let err = run_stitch_job(
                make_source(),
                stereo_cal(64, 32).into(),
                &bad_out,
                base_cfg(),
                StitchHooks::default(),
                &stop,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("protocol prefix") || err.to_string().contains("distinct"),
                "unexpected protocol-prefixed output error for {bad_out}: {err}"
            );
            assert_all_intact(&format!("protocol prefix output {bad_out}"));
        }

        // 5c. Nested `file:file:` input segments protect every stripped stage (`file:clip.mp4`
        // as well as `clip.mp4`) from colliding with a local destination such as `--events`.
        {
            let nested_input = PathBuf::from("file:file:clip.mp4");
            let mut cfg = base_cfg();
            cfg.protected_inputs = vec![nested_input];
            cfg.events_path = Some(PathBuf::from("./file:clip.mp4"));
            let err = validate_paths(&primary, &make_source(), &stereo_cal(64, 32).into(), &cfg)
                .unwrap_err();
            assert!(
                err.to_string().contains("distinct"),
                "expected collision with intermediate file:-stripped input stage, got: {err}"
            );
        }

        // 6. Transaction rollback restores all pre-existing files and deletes newly created partial
        // files if a later open fails after earlier outputs were already opened.
        let new_partial = dir.path().join("partial_new.mp4");
        {
            let tx = crate::output::OutputOpenTransaction::begin(&[
                &primary,
                &replay,
                &events,
                &new_partial,
            ])
            .unwrap();
            std::fs::write(&replay, b"corrupted replay").unwrap();
            std::fs::write(&events, b"corrupted events").unwrap();
            std::fs::write(&new_partial, b"partial new").unwrap();
            tx.rollback();
        }
        assert!(!new_partial.exists());
        assert_all_intact("transaction rollback");

        // 7. Read-only existing destination (when enforced by OS permissions) preserves all files.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let ro_file = dir.path().join("readonly_primary.mp4");
            std::fs::write(&ro_file, b"immutable").unwrap();
            std::fs::set_permissions(&ro_file, std::fs::Permissions::from_mode(0o444)).unwrap();
            let ro_writable = std::fs::OpenOptions::new()
                .write(true)
                .open(&ro_file)
                .is_ok();
            if !ro_writable {
                let err = run_stitch_job(
                    make_source(),
                    stereo_cal(64, 32).into(),
                    &ro_file,
                    base_cfg(),
                    StitchHooks::default(),
                    &stop,
                )
                .unwrap_err();
                assert!(err.to_string().contains("not writable"), "{err}");
                assert_eq!(std::fs::read(&ro_file).unwrap(), b"immutable");
                assert_all_intact("read-only primary destination");
            }
            let _ = std::fs::set_permissions(&ro_file, std::fs::Permissions::from_mode(0o644));

            let ro_dir = dir.path().join("readonly_dir");
            std::fs::create_dir(&ro_dir).unwrap();
            std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
            let ro_new = ro_dir.join("new_primary.mp4");
            let dir_writable = std::fs::File::create(&ro_new).is_ok();
            if dir_writable {
                let _ = std::fs::remove_file(&ro_new);
            } else {
                let err = run_stitch_job(
                    make_source(),
                    stereo_cal(64, 32).into(),
                    &ro_new,
                    base_cfg(),
                    StitchHooks::default(),
                    &stop,
                )
                .unwrap_err();
                assert!(err.to_string().contains("not writable"), "{err}");
                assert!(!ro_new.exists());
                assert_all_intact("read-only primary parent directory");
            }
            let _ = std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755));

            // 8. Symlinked events target survives byte-for-byte when primary fails to open
            // (both on upfront path rejection and mid-transaction rollback).
            let events_link = dir.path().join("events_symlink.jsonl");
            std::os::unix::fs::symlink(&events, &events_link).unwrap();
            let mut symlink_cfg = base_cfg();
            symlink_cfg.events_path = Some(events_link.clone());
            let err = run_stitch_job(
                make_source(),
                stereo_cal(64, 32).into(),
                &missing_primary,
                symlink_cfg,
                StitchHooks::default(),
                &stop,
            )
            .unwrap_err();
            assert!(err.to_string().contains("parent directory"), "{err}");
            assert!(events_link.is_symlink());
            assert_all_intact("symlinked events with failing primary");

            // Rollback after overwriting through a symlink restores the target intact.
            let tx =
                crate::output::OutputOpenTransaction::begin(&[&primary, &replay, &events_link])
                    .unwrap();
            std::fs::write(&events_link, b"clobbered through symlink").unwrap();
            tx.rollback();
            assert!(events_link.is_symlink());
            assert_all_intact("symlinked events rollback");
        }
    }

    #[test]
    fn zero_frame_runs_discard_new_outputs_and_preserve_existing_files() {
        let dir = tempfile::tempdir().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let existing = dir.path().join("existing.mp4");
        std::fs::write(&existing, b"keep-me").unwrap();

        let clip = dir.path().join("short.mp4");
        {
            let cfg = EncoderConfig {
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                ..Default::default()
            };
            let mut enc =
                VideoEncoder::new(&clip, 64, 32, ffmpeg_next::Rational(30, 1), &cfg).unwrap();
            let y = vec![140u8; 64 * 32];
            let uv = vec![128u8; 32 * 16];
            for _ in 0..3 {
                enc.write_yuv420p_planes(&y, &uv, &uv, None).unwrap();
            }
            enc.finish().unwrap();
        }

        let base_cfg = || StitchConfig {
            cpu_stitch: true,
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            geometry: OutputGeometry::Fixed {
                width: 64,
                height: 32,
                fixed_pose: None,
            },
            ..Default::default()
        };

        // 1. max_frames = Some(0) rejected upfront without creating or modifying output.
        let new_zero_max = dir.path().join("zero_max.mp4");
        let err = run_stitch_job(
            SourceSpec::stereo_files(clip.as_path(), clip.as_path()).into(),
            stereo_cal(64, 32).into(),
            &new_zero_max,
            StitchConfig {
                max_frames: Some(0),
                ..base_cfg()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("max_frames"), "{err}");
        assert!(!new_zero_max.exists());

        // 2. Out-of-range sync_offset rejected upfront without touching existing output.
        let err = run_stitch_job(
            SourceSpec::stereo_files(clip.as_path(), clip.as_path()).into(),
            stereo_cal(64, 32).into(),
            &existing,
            StitchConfig {
                sync_offset: Some(999_999),
                ..base_cfg()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("sync_offset"), "{err}");
        assert_eq!(std::fs::read(&existing).unwrap(), b"keep-me");

        // 3. In-range sync_offset past clip length produces 0 video frames: returns error,
        // removes newly created output, and preserves pre-existing output intact.
        let new_oob_sync = dir.path().join("oob_sync.mp4");
        for (target, existed) in [(&new_oob_sync, false), (&existing, true)] {
            let err = run_stitch_job(
                SourceSpec::stereo_files(clip.as_path(), clip.as_path()).into(),
                stereo_cal(64, 32).into(),
                target,
                StitchConfig {
                    sync_offset: Some(100),
                    ..base_cfg()
                },
                StitchHooks::default(),
                &stop,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("sync offset 100"),
                "unexpected 0-frame sync error: {err}"
            );
            if existed {
                assert_eq!(std::fs::read(target).unwrap(), b"keep-me");
            } else {
                assert!(
                    !target.exists(),
                    "0-frame sync export left empty file behind at {}",
                    target.display()
                );
            }
        }

        // 4. Empty supplied source (0 frames, non-cancelled) returns error and removes new output.
        let new_empty = dir.path().join("empty_src.mp4");
        let err = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (64, 32),
                frames: 0,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(64, 32).into(),
            &new_empty,
            base_cfg(),
            StitchHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("no video frames produced"),
            "{err}"
        );
        assert!(!new_empty.exists());

        // 5. Pre-first-frame cancellation (0 frames rendered) discards new MKV/MP4 outputs
        // and restores pre-existing outputs while still returning Cancelled + benchmark.
        let cancelled = Arc::new(AtomicBool::new(true));
        for (target, existed) in [
            (dir.path().join("cancel_zero.mkv"), false),
            (dir.path().join("cancel_zero.mp4"), false),
            (existing.clone(), true),
        ] {
            let res = run_stitch_job(
                SourceSpec::stereo_files(clip.as_path(), clip.as_path()).into(),
                stereo_cal(64, 32).into(),
                &target,
                base_cfg(),
                StitchHooks::default(),
                &cancelled,
            )
            .unwrap();
            assert_eq!(res.completion, RunCompletion::Cancelled);
            assert_eq!(res.frames_processed, 0);
            let bench = res.benchmark.expect("cancelled 0-frame benchmark");
            assert_eq!(bench.output.file_size_mib, None);
            if existed {
                assert_eq!(std::fs::read(&target).unwrap(), b"keep-me");
            } else {
                assert!(
                    !target.exists(),
                    "pre-first-frame cancel left empty file behind at {}",
                    target.display()
                );
            }
        }
    }

    #[test]
    fn prepare_replay_uses_displayed_dimensions_for_quarter_turn_gpu_sources() {
        let info_same = reco_core::source::SourceInfo {
            layout: reco_core::source::StreamLayout::separate(vec![(128, 64), (128, 64)]),
            fps: 30.0,
            fps_rational: Some((30, 1)),
            total_frames: Some(1),
        };
        assert_eq!(
            displayed_replay_tile_size(&info_same, &[90, 90]).unwrap(),
            (64, 128)
        );
        assert_eq!(
            displayed_replay_tile_size(&info_same, &[270, 270]).unwrap(),
            (64, 128)
        );
        assert!(displayed_replay_tile_size(&info_same, &[90, 0]).is_err());

        // Different coded sizes that share equal displayed dimensions after rotation are accepted.
        let info_mixed_coded = reco_core::source::SourceInfo {
            layout: reco_core::source::StreamLayout::separate(vec![(128, 64), (64, 128)]),
            fps: 30.0,
            fps_rational: Some((30, 1)),
            total_frames: Some(1),
        };
        assert_eq!(
            displayed_replay_tile_size(&info_mixed_coded, &[90, 0]).unwrap(),
            (64, 128)
        );

        #[cfg(feature = "gpu")]
        if let Ok(gpu) = reco_core::gpu::GpuContext::new_blocking() {
            struct GpuRotatedSource {
                info: reco_core::source::SourceInfo,
                rotations: Vec<i32>,
            }
            impl FrameSource for GpuRotatedSource {
                fn info(&self) -> reco_core::source::SourceInfo {
                    self.info.clone()
                }
                fn next_frame(
                    &mut self,
                ) -> Result<Option<reco_core::source::SourceFrame>, reco_core::source::SourceError>
                {
                    Ok(None)
                }
                fn is_gpu_resident(&self) -> bool {
                    true
                }
                fn camera_rotations(&self) -> Vec<i32> {
                    self.rotations.clone()
                }
            }

            let dir = tempfile::tempdir().unwrap();
            let replay_path = dir.path().join("gpu_rot90.mkv");
            let mut session = Session::with_gpu(
                gpu,
                reco_core::session::SessionConfig {
                    calibration: stereo_cal(64, 128),
                    viewport_size: ViewportSize {
                        width: 64,
                        height: 64,
                    },
                    stream_layout: info_same.layout.clone(),
                    input_format: reco_core::render::renderer::InputFormat::Nv12,
                    output_format: reco_core::gpu::OutputFormat::Rgba8Unorm,
                },
            )
            .unwrap();
            let mut cfg = ReplayConfig::new(&replay_path);
            cfg.encoder.inner.encoder_name = Some("libx264".into());
            cfg.encoder.inner.preset = Some("ultrafast".into());
            cfg.encoder.inner.container = crate::output::Container::Mkv;
            let src = GpuRotatedSource {
                info: info_same.clone(),
                rotations: vec![90, 90],
            };
            let prepared = prepare_replay(
                &mut session,
                &src,
                &info_same,
                cfg,
                "libx264",
                Default::default(),
                (30, 1),
            )
            .unwrap();
            assert!(
                matches!(
                    prepared,
                    PreparedReplay::Gpu {
                        tile_w: 64,
                        tile_h: 128,
                        atlas_w: 64,
                        atlas_h: 256,
                        ..
                    }
                ),
                "expected swapped unscaled GPU replay dimensions 64x128 (atlas 64x256)"
            );

            // Mismatched displayed dimensions ([90, 0] on 128x64) must fail prepare_replay.
            let mut bad_cfg = ReplayConfig::new(dir.path().join("gpu_bad.mkv"));
            bad_cfg.encoder.inner.encoder_name = Some("libx264".into());
            bad_cfg.encoder.inner.preset = Some("ultrafast".into());
            bad_cfg.encoder.inner.container = crate::output::Container::Mkv;
            let bad_src = GpuRotatedSource {
                info: info_same.clone(),
                rotations: vec![90, 0],
            };
            assert!(
                prepare_replay(
                    &mut session,
                    &bad_src,
                    &info_same,
                    bad_cfg,
                    "libx264",
                    Default::default(),
                    (30, 1),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn benchmark_metadata_plumbs_file_codecs_view_modes_and_replay() {
        use reco_core::projection::{Equirectangular, Panini};

        assert_eq!(
            format_view_mode(&OutputGeometry::default(), false, true, true),
            "camera (AI)"
        );
        assert_eq!(
            format_view_mode(&OutputGeometry::default(), false, false, true),
            "camera (panned)"
        );
        assert_eq!(
            format_view_mode(&OutputGeometry::default(), false, false, false),
            "camera (fixed)"
        );
        assert_eq!(
            format_view_mode(&OutputGeometry::default(), true, true, true),
            "camera (fixed)"
        );
        assert_eq!(
            format_view_mode(
                &OutputGeometry::NativePanorama { max_width: None },
                true,
                true,
                false
            ),
            "native panorama"
        );
        assert_eq!(
            format_view_mode(
                &OutputGeometry::Chart {
                    width: 64,
                    height: 36,
                    chart: SphericalMap::Panini(Panini::default()),
                },
                false,
                false,
                false
            ),
            "panini"
        );
        assert_eq!(
            format_view_mode(
                &OutputGeometry::Chart {
                    width: 64,
                    height: 36,
                    chart: SphericalMap::Equirectangular(Equirectangular::default()),
                },
                false,
                false,
                false
            ),
            "equirectangular"
        );
        assert_eq!(
            format_view_mode(
                &OutputGeometry::Chart {
                    width: 64,
                    height: 36,
                    chart: SphericalMap::Cylinder(Cylinder::default()),
                },
                false,
                false,
                false
            ),
            "cylinder"
        );
        assert_eq!(
            format_view_mode(
                &OutputGeometry::Chart {
                    width: 64,
                    height: 36,
                    chart: SphericalMap::Perspective(RenderPose::default()),
                },
                false,
                true,
                true
            ),
            "camera (fixed)"
        );

        let dir = tempfile::tempdir().unwrap();
        let clip_a = dir.path().join("secret_camera_left.mp4");
        let clip_b = dir.path().join("secret_camera_right.mp4");
        let out = dir.path().join("secret_match_panini.mp4");
        let replay_path = dir.path().join("secret_match_replay.mkv");
        let interrupted = Arc::new(AtomicBool::new(false));

        // Produce a small real H.264 file first so the second job exercises FileSource codec probing.
        let seed_src = SyntheticSource {
            size: (64, 36),
            frames: 4,
            emitted: 0,
            nv12: false,
            native: false,
            fail_at_end: false,
            stopped: Arc::new(AtomicBool::new(false)),
        };
        run_stitch_job(
            StitchInput::supplied(seed_src),
            stereo_cal(64, 36).into(),
            &clip_a,
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 36,
                    fixed_pose: None,
                },
                ..Default::default()
            },
            StitchHooks::default(),
            &interrupted,
        )
        .unwrap();
        std::fs::copy(&clip_a, &clip_b).unwrap();

        let mut replay_cfg = ReplayConfig::new(&replay_path);
        replay_cfg.encoder.inner.software_only = true;
        let res = run_stitch_job(
            SourceSpec::stereo_files(clip_a.as_path(), clip_b.as_path()).into(),
            stereo_cal(64, 36).into(),
            &out,
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                geometry: OutputGeometry::Chart {
                    width: 64,
                    height: 36,
                    chart: SphericalMap::Panini(Panini::default()),
                },
                replay: Some(replay_cfg),
                ..Default::default()
            },
            StitchHooks::default(),
            &interrupted,
        )
        .unwrap();

        let bench = res.benchmark.as_ref().expect("benchmark report emitted");
        assert_eq!(bench.input.codec.as_deref(), Some("h264"));
        assert!(bench.input.codecs.is_none());
        assert_eq!(bench.output.view_mode, "panini");
        assert!(bench.output.replay);
        assert!(
            bench.warnings.iter().all(|w| w.contains("backpressure")),
            "unexpected warnings: {:?}",
            bench.warnings
        );

        let text = bench.to_shareable_text();
        let json = serde_json::to_string(bench).unwrap();
        assert!(text.contains("h264 8-bit"), "{text}");
        assert!(text.contains("| view=panini | replay=on |"), "{text}");
        for leak in [
            "secret_camera_left",
            "secret_camera_right",
            "secret_match_panini",
            "secret_match_replay",
            dir.path().to_string_lossy().as_ref(),
        ] {
            assert!(
                !text.contains(leak) && !json.contains(leak),
                "leaked {leak}"
            );
        }
    }

    #[test]
    fn benchmark_chained_segment_window_reports_active_segment_codec() {
        let dir = tempfile::tempdir().unwrap();
        let seg_h264 = dir.path().join("seg0_h264.mp4");
        let seg_hevc = dir.path().join("seg1_hevc.mp4");
        let out = dir.path().join("chained_out.mp4");
        let interrupted = Arc::new(AtomicBool::new(false));

        for (path, codec) in [(&seg_h264, Codec::H264), (&seg_hevc, Codec::HEVC)] {
            let src = SyntheticSource {
                size: (64, 64),
                frames: 6,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            };
            run_stitch_job(
                StitchInput::supplied(src),
                stereo_cal(64, 64).into(),
                path,
                StitchConfig {
                    cpu_stitch: true,
                    codec: Some(codec),
                    geometry: OutputGeometry::Fixed {
                        width: 64,
                        height: 64,
                        fixed_pose: None,
                    },
                    ..Default::default()
                },
                StitchHooks::default(),
                &interrupted,
            )
            .unwrap();
        }

        let chained = crate::FileInput::from_segments(vec![seg_h264, seg_hevc]).unwrap();
        let res = run_stitch_job(
            SourceSpec::files(vec![chained.clone(), chained])
                .unwrap()
                .into(),
            stereo_cal(64, 64).into(),
            &out,
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                window: ProcessingWindow::from_start(6.0 / 30.0).unwrap(),
                max_frames: Some(3),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 64,
                    fixed_pose: None,
                },
                ..Default::default()
            },
            StitchHooks::default(),
            &interrupted,
        )
        .unwrap();

        let bench = res.benchmark.as_ref().expect("benchmark report emitted");
        assert_eq!(bench.input.codec.as_deref(), Some("hevc"));
        assert!(bench.input.codecs.is_none());
    }

    #[test]
    fn stitch_job_validates_color_grade_and_applies_preset() {
        use reco_core::render::color::{ColorGrade, ColorGradePreset};

        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("graded.mp4");
        let interrupted = Arc::new(AtomicBool::new(false));

        // 1. Invalid ColorGrade (NaN and out-of-range) fails fast before opening files.
        for bad_grade in [
            ColorGrade {
                exposure_ev: f32::NAN,
                ..ColorGrade::IDENTITY
            },
            ColorGrade {
                contrast: 1.5,
                ..ColorGrade::IDENTITY
            },
        ] {
            let err = run_stitch_job(
                StitchInput::supplied(SyntheticSource {
                    size: (64, 64),
                    frames: 2,
                    emitted: 0,
                    nv12: false,
                    native: false,
                    fail_at_end: false,
                    stopped: Arc::new(AtomicBool::new(false)),
                }),
                stereo_cal(64, 64).into(),
                &out,
                StitchConfig {
                    cpu_stitch: true,
                    color_grade: ColorGradeMode::Static(bad_grade),
                    ..Default::default()
                },
                StitchHooks::default(),
                &interrupted,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("color grade"),
                "unexpected error for invalid color_grade: {err}"
            );
            assert!(!out.exists(), "invalid color_grade must not create output");
        }

        // 2. Valid static preset applies cleanly to the Session and completes export.
        let expected_grade = ColorGradePreset::Daylight.static_grade().unwrap();
        let observed = Arc::new(std::sync::Mutex::new(None));
        let observed_hook = observed.clone();
        let res = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (64, 64),
                frames: 3,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(64, 64).into(),
            &out,
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                color_grade: ColorGradePreset::Daylight.mode(),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 64,
                    fixed_pose: None,
                },
                ..Default::default()
            },
            StitchHooks {
                on_session: Some(Box::new(move |session, _| {
                    *observed_hook.lock().unwrap() = Some(session.color_grade());
                    Ok(())
                })),
                ..Default::default()
            },
            &interrupted,
        )
        .unwrap();
        assert_eq!(res.frames_processed, 3);
        assert_eq!(*observed.lock().unwrap(), Some(expected_grade));

        // 3. Auto adaptive preset wires ColorGradeMode::Auto to the Session and completes export.
        let out_auto = dir.path().join("auto_graded.mp4");
        let observed_mode = Arc::new(std::sync::Mutex::new(None));
        let observed_mode_hook = observed_mode.clone();
        let res_auto = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (64, 64),
                frames: 3,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(64, 64).into(),
            &out_auto,
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                color_grade: ColorGradePreset::Auto.mode(),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 64,
                    fixed_pose: None,
                },
                ..Default::default()
            },
            StitchHooks {
                on_session: Some(Box::new(move |session, _| {
                    *observed_mode_hook.lock().unwrap() = Some(session.color_grade_mode());
                    Ok(())
                })),
                ..Default::default()
            },
            &interrupted,
        )
        .unwrap();
        assert_eq!(res_auto.frames_processed, 3);
        assert_eq!(*observed_mode.lock().unwrap(), Some(ColorGradeMode::Auto));
    }

    #[test]
    fn stitch_job_wires_color_match_mode_to_session() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("matched.mp4");
        let interrupted = Arc::new(AtomicBool::new(false));
        let observed = Arc::new(std::sync::Mutex::new(None));
        let observed_hook = observed.clone();

        let res = run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (64, 64),
                frames: 3,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(64, 64).into(),
            &out,
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                color_match: ColorMatchMode::Auto,
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 64,
                    fixed_pose: None,
                },
                ..Default::default()
            },
            StitchHooks {
                on_session: Some(Box::new(move |session, _| {
                    *observed_hook.lock().unwrap() = Some(session.color_match_mode());
                    Ok(())
                })),
                ..Default::default()
            },
            &interrupted,
        )
        .unwrap();
        assert_eq!(res.frames_processed, 3);
        assert_eq!(*observed.lock().unwrap(), Some(ColorMatchMode::Auto));
    }

    #[test]
    fn two_pass_lookahead_file_source_auto_fallback_replay_and_rtmp_guards() {
        use reco_core::session::{LookaheadMode, LookaheadPolicy};

        let dir = tempfile::tempdir().unwrap();
        let clip_a = dir.path().join("cam_a.mp4");
        let clip_b = dir.path().join("cam_b.mp4");
        let interrupted = Arc::new(AtomicBool::new(false));

        // Produce a 12-frame stereo H.264 pair at 30 fps.
        run_stitch_job(
            StitchInput::supplied(SyntheticSource {
                size: (64, 36),
                frames: 12,
                emitted: 0,
                nv12: false,
                native: false,
                fail_at_end: false,
                stopped: Arc::new(AtomicBool::new(false)),
            }),
            stereo_cal(64, 36).into(),
            &clip_a,
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 36,
                    fixed_pose: None,
                },
                ..Default::default()
            },
            StitchHooks::default(),
            &interrupted,
        )
        .unwrap();
        std::fs::copy(&clip_a, &clip_b).unwrap();

        // 1. Auto mode with tiny byte budget falls back to TwoPass on FileSource, respects
        //    non-zero start window, and records CPU replay exactly once (no Pass-1 duplication).
        let out = dir.path().join("two_pass.mp4");
        let replay_path = dir.path().join("two_pass_replay.mkv");
        let mut replay_cfg = ReplayConfig::new(&replay_path);
        replay_cfg.encoder.inner.software_only = true;
        replay_cfg.encoder.inner.preset = Some("ultrafast".into());
        let res = run_stitch_job(
            SourceSpec::stereo_files(clip_a.as_path(), clip_b.as_path()).into(),
            stereo_cal(64, 36).into(),
            &out,
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 36,
                    fixed_pose: None,
                },
                window: ProcessingWindow::from_bounds(Some(0.1), None).unwrap(),
                max_frames: Some(5),
                lookahead_secs: 0.1,
                lookahead_policy: LookaheadPolicy::Auto,
                lookahead_memory_bytes: Some(1),
                replay: Some(replay_cfg),
                ..Default::default()
            },
            StitchHooks::default(),
            &interrupted,
        )
        .unwrap();
        assert_eq!(res.frames_processed, 5);
        assert_eq!(res.lookahead_mode(), LookaheadMode::TwoPass);
        assert_eq!(
            res.export_report.as_ref().unwrap().lookahead_mode,
            LookaheadMode::TwoPass
        );
        assert_eq!(
            res.benchmark.as_ref().unwrap().performance.lookahead_mode,
            LookaheadMode::TwoPass
        );

        let count_frames = |path: &std::path::Path| -> u64 {
            let mut dec =
                crate::ffmpeg::decoder::VideoDecoder::open_software(path).expect("open video");
            let mut n = 0u64;
            while dec.receive_frame().unwrap() {
                n += 1;
            }
            n
        };
        assert_eq!(
            count_frames(&replay_path),
            5,
            "CPU replay must record Pass 2 frames only (not double-record Pass 1)"
        );

        // 1b. InMemory mode with the same frame_limit and lookahead records the exact same replay length.
        let out_mem = dir.path().join("in_mem.mp4");
        let replay_mem = dir.path().join("in_mem_replay.mkv");
        let mut replay_mem_cfg = ReplayConfig::new(&replay_mem);
        replay_mem_cfg.encoder.inner.software_only = true;
        replay_mem_cfg.encoder.inner.preset = Some("ultrafast".into());
        let res_mem = run_stitch_job(
            SourceSpec::stereo_files(clip_a.as_path(), clip_b.as_path()).into(),
            stereo_cal(64, 36).into(),
            &out_mem,
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 36,
                    fixed_pose: None,
                },
                window: ProcessingWindow::from_bounds(Some(0.1), None).unwrap(),
                max_frames: Some(5),
                lookahead_secs: 0.1,
                lookahead_policy: LookaheadPolicy::InMemory,
                lookahead_memory_bytes: Some(16 * 1024 * 1024),
                replay: Some(replay_mem_cfg),
                ..Default::default()
            },
            StitchHooks::default(),
            &interrupted,
        )
        .unwrap();
        assert_eq!(res_mem.lookahead_mode(), LookaheadMode::InMemory);
        assert_eq!(
            count_frames(&replay_mem),
            5,
            "InMemory CPU replay must also stay bounded to frame_limit"
        );

        // 1c. PacketRing mode runs single-pass with non-zero start window, bounded replay,
        //     and reports LookaheadMode::PacketRing across result, export report, and benchmark.
        let out_pr = dir.path().join("packet_ring.mp4");
        let replay_pr = dir.path().join("packet_ring_replay.mkv");
        let mut replay_pr_cfg = ReplayConfig::new(&replay_pr);
        replay_pr_cfg.encoder.inner.software_only = true;
        replay_pr_cfg.encoder.inner.preset = Some("ultrafast".into());
        let res_pr = run_stitch_job(
            SourceSpec::stereo_files(clip_a.as_path(), clip_b.as_path()).into(),
            stereo_cal(64, 36).into(),
            &out_pr,
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 36,
                    fixed_pose: None,
                },
                window: ProcessingWindow::from_bounds(Some(0.1), None).unwrap(),
                max_frames: Some(5),
                lookahead_secs: 0.1,
                lookahead_policy: LookaheadPolicy::PacketRing,
                lookahead_memory_bytes: Some(16 * 1024 * 1024),
                replay: Some(replay_pr_cfg),
                ..Default::default()
            },
            StitchHooks::default(),
            &interrupted,
        )
        .unwrap();
        assert_eq!(res_pr.frames_processed, 5);
        assert_eq!(res_pr.lookahead_mode(), LookaheadMode::PacketRing);
        assert_eq!(
            res_pr.export_report.as_ref().unwrap().lookahead_mode,
            LookaheadMode::PacketRing
        );
        assert_eq!(
            res_pr
                .benchmark
                .as_ref()
                .unwrap()
                .performance
                .lookahead_mode,
            LookaheadMode::PacketRing
        );
        assert_eq!(
            count_frames(&replay_pr),
            5,
            "PacketRing CPU replay must record render cursor frames only"
        );

        // 1d. Hook-enabled PacketRing (with lookahead_secs=0) still honors explicit
        //     lookahead_memory_bytes override and rejects a 1-byte ring budget.
        let hook_err = run_stitch_job(
            SourceSpec::stereo_files(clip_a.as_path(), clip_b.as_path()).into(),
            stereo_cal(64, 36).into(),
            dir.path().join("hook_tiny_ring.mp4"),
            StitchConfig {
                cpu_stitch: true,
                codec: Some(Codec::H264),
                preset: Some("ultrafast".into()),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 36,
                    fixed_pose: None,
                },
                lookahead_secs: 0.0,
                lookahead_memory_bytes: Some(1),
                ..Default::default()
            },
            StitchHooks {
                on_session: Some(Box::new(|session, _| {
                    session.set_lookahead(3, 1);
                    session.set_lookahead_policy(LookaheadPolicy::PacketRing);
                    Ok(())
                })),
                ..Default::default()
            },
            &interrupted,
        )
        .unwrap_err();
        assert!(
            hook_err.to_string().contains("packet-ring"),
            "expected packet-ring budget rejection, got: {hook_err}"
        );

        // 2. Live network egress (both --stream-url tee and direct rtmp:// output) rejects
        //    explicit TwoPass and disables Auto two-pass fallback.
        for (idx, (dest, tee)) in [
            (
                dir.path().join("rtmp_tee.mkv"),
                Some("rtmp://127.0.0.1:1935/live/test".to_string()),
            ),
            (PathBuf::from("rtmp://127.0.0.1:1935/live/direct"), None),
        ]
        .into_iter()
        .enumerate()
        {
            for policy in [LookaheadPolicy::TwoPass, LookaheadPolicy::Auto] {
                let err = run_stitch_job(
                    SourceSpec::stereo_files(clip_a.as_path(), clip_b.as_path()).into(),
                    stereo_cal(64, 36).into(),
                    &dest,
                    StitchConfig {
                        cpu_stitch: true,
                        codec: Some(Codec::H264),
                        preset: Some("ultrafast".into()),
                        stream_url: tee.clone(),
                        geometry: OutputGeometry::Fixed {
                            width: 64,
                            height: 36,
                            fixed_pose: None,
                        },
                        lookahead_secs: 0.2,
                        lookahead_policy: policy,
                        lookahead_memory_bytes: Some(1),
                        ..Default::default()
                    },
                    StitchHooks::default(),
                    &interrupted,
                )
                .unwrap_err();
                assert!(
                    err.to_string().contains("lookahead") || err.to_string().contains("two-pass"),
                    "unexpected network lookahead error (case={idx}, policy={policy}): {err}"
                );
                if idx == 0 {
                    assert!(
                        !dest.exists(),
                        "rejected RTMP lookahead must not create output file"
                    );
                }
            }
        }
    }
}
