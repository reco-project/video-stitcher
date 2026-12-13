//! Unified media source specification and opener API.
//!
//! [`SourceSpec`] is the single entry point for describing and opening any
//! [`reco_core::source::FrameSource`]-backed media source across CLI, GUI, and
//! external Rust consumers:
//! - Local single files and `;`-chained multi-segment recordings ([`FileInput`])
//! - RTSP-over-TCP live camera streams ([`RtspInput`], [`RtspConfig`])
//! - Feature-gated stereo GStreamer / Jetson NVMM capture ([`GstreamerConfig`])
//!
//! The data model and validation helpers in this module are always compiled,
//! even under `--no-default-features` (zero `wgpu` or FFmpeg dependency).
//! Opening a backend whose Cargo feature is disabled returns
//! [`reco_core::source::SourceError::Init`].

mod open;
mod parse;

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use reco_core::calibration::FrameSync;
use reco_core::source::{InvalidPathReason, SourceError};

use crate::output::AudioMode;

pub use open::{OpenMode, OpenedSource, SourceOpenOptions};
pub use parse::{parse_fps_rational, validate_fps_rational, validate_rtsp_url};

/// Validation or parsing error for [`SourceSpec`] and [`FileInput`].
///
/// Error messages never include full RTSP URLs so embedded credentials cannot
/// leak into logs or UI dialogs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SourceSpecError {
    /// No inputs or only empty segments were supplied.
    #[error("at least one media input is required")]
    EmptyInput,
    /// Local file paths and network URLs were mixed in the same camera set.
    #[error("cannot mix local files and network streams in one source")]
    MixedInputKinds,
    /// A URL used an unsupported scheme (e.g. `http`, `https`, `rtsps`, `rtmp`).
    #[error("unsupported URI scheme `{scheme}://`; only local files and `rtsp://` are supported")]
    UnsupportedScheme {
        /// Lowercase URI scheme name without authority or credentials.
        scheme: String,
    },
    /// Malformed `file://` or `file:` URL (e.g. non-local host or empty path).
    #[error("invalid local file:// URL")]
    InvalidFileUrl,
    /// File path contained NUL or ASCII control characters.
    #[error("file path contains invalid control characters")]
    InvalidFilePath,
    /// RTSP URL was empty, lacked an authority, or contained whitespace/control bytes.
    #[error("expected a nonempty rtsp:// URL without whitespace or control characters")]
    InvalidRtspUrl,
    /// Rational frame rate was zero, non-numeric, or out of representable range.
    #[error("expected a positive FPS cadence or numerator/denominator (e.g. 30 or 30000/1001)")]
    InvalidFps,
    /// RTSP open/read timeout was zero or exceeded representable microseconds.
    #[error("RTSP timeouts must be positive representable microseconds")]
    InvalidTimeout,
    /// RTSP synchronization window violated `max_age_us >= skew_us` or `capacity >= 1`.
    #[error("invalid synchronization policy: capacity must be >= 1 and max_age_us >= skew_us")]
    InvalidSyncPolicy,
    /// Supplied per-camera offset list did not match the source's camera count.
    #[error("expected {expected} timestamp offsets, got {actual}")]
    OffsetCountMismatch {
        /// Number of cameras in the source.
        expected: usize,
        /// Number of offsets provided.
        actual: usize,
    },
    /// Modifier is not valid for the current [`SourceSpec`] variant.
    #[error("{option} is only supported for {expected} sources")]
    IncompatibleOption {
        /// Option name.
        option: &'static str,
        /// Required source kind description.
        expected: &'static str,
    },
    /// Live capture dimensions or frame rate were invalid.
    #[error("invalid capture geometry or frame rate: {reason}")]
    InvalidCaptureConfig {
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Stacked grid geometry or camera count was invalid.
    #[error("invalid stacked layout: {reason}")]
    InvalidStackedLayout {
        /// Human-readable reason.
        reason: &'static str,
    },
}

/// One camera's local file recording: either a single file or sequential
/// `;`-chained segments.
///
/// Invariant: always contains at least one segment path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileInput {
    segments: Vec<PathBuf>,
}

impl FileInput {
    /// Construct a single-file input verbatim (without splitting on `;`).
    pub fn single(path: impl Into<PathBuf>) -> Self {
        Self {
            segments: vec![path.into()],
        }
    }

    /// Construct from one or more ordered segment paths.
    pub fn from_segments(segments: Vec<PathBuf>) -> Result<Self, SourceSpecError> {
        if segments.is_empty() {
            return Err(SourceSpecError::EmptyInput);
        }
        Ok(Self { segments })
    }

    /// First segment path (used for probing metadata and display labels).
    pub fn first(&self) -> &Path {
        &self.segments[0]
    }

    /// All segment paths in playback order.
    pub fn segments(&self) -> &[PathBuf] {
        &self.segments
    }

    /// Number of segments in this camera input (always `>= 1`).
    pub fn len(&self) -> usize {
        self.segments.len()
    }

    /// Always `false`; included for clippy `len_without_is_empty` parity.
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Whether this camera spans multiple chained segments.
    pub fn is_chained(&self) -> bool {
        self.segments.len() > 1
    }

    /// Append one segment to this camera input.
    pub fn push(&mut self, path: PathBuf) {
        self.segments.push(path);
    }

    /// Append multiple segments to this camera input.
    pub fn extend_segments(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        self.segments.extend(paths);
    }

    /// Remove segment `index` from an optional camera slot, clearing the slot
    /// to `None` if the last segment is removed so the non-empty invariant holds.
    /// Returns `true` if a segment was removed.
    pub fn remove_from_slot(slot: &mut Option<Self>, index: usize) -> bool {
        let Some(input) = slot.as_mut() else {
            return false;
        };
        if index >= input.segments.len() {
            return false;
        }
        if input.segments.len() == 1 {
            *slot = None;
        } else {
            input.segments.remove(index);
        }
        true
    }

    /// Move segment `from` to position `to`. Returns `true` if reordered.
    pub fn reorder(&mut self, from: usize, to: usize) -> bool {
        if from >= self.segments.len() || to >= self.segments.len() || from == to {
            return false;
        }
        let item = self.segments.remove(from);
        self.segments.insert(to, item);
        true
    }
}

impl From<PathBuf> for FileInput {
    fn from(path: PathBuf) -> Self {
        Self::single(path)
    }
}

impl From<&Path> for FileInput {
    fn from(path: &Path) -> Self {
        Self::single(path.to_path_buf())
    }
}

impl From<&str> for FileInput {
    fn from(path: &str) -> Self {
        Self::single(PathBuf::from(path))
    }
}

impl From<String> for FileInput {
    fn from(path: String) -> Self {
        Self::single(PathBuf::from(path))
    }
}

impl FromStr for FileInput {
    type Err = SourceSpecError;

    /// Parse a single local path or `;`-separated segment list.
    ///
    /// Trims whitespace, skips empty segments (rejecting all-empty strings),
    /// rejects control characters and non-`file://` URI schemes, and normalizes
    /// local `file://` / `file:` URLs.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse::parse_file_input(s)
    }
}

/// RTSP video input and its mapping to the source's common media timeline.
#[derive(Clone, PartialEq, Eq)]
pub struct RtspInput {
    /// RTSP URL. Credentials are never included in Reco errors, debug output, or source labels.
    pub url: String,
    /// Microseconds added to decoded media timestamps. Equal offsets only synchronize streams
    /// that already share a timestamp origin/rate; this is not clock-drift estimation.
    pub timestamp_offset_us: i64,
}

impl RtspInput {
    /// Create an RTSP camera input with an explicit media timestamp offset.
    pub fn new(url: impl Into<String>, timestamp_offset_us: i64) -> Self {
        Self {
            url: url.into(),
            timestamp_offset_us,
        }
    }
}

impl fmt::Debug for RtspInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RtspInput")
            .field("url", &"<redacted>")
            .field("timestamp_offset_us", &self.timestamp_offset_us)
            .finish()
    }
}

/// Explicit resource, cadence, and matching policy for RTSP capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtspConfig {
    /// Output cadence as `(numerator, denominator)`, including rates such as `(30000, 1001)`.
    pub fps: (u32, u32),
    /// Matching/reuse limits on the common media timeline. Capacity bounds both each worker queue
    /// and each selector queue separately.
    pub synchronization: crate::frame_sync::Config,
    /// Deadline for connecting, probing, and receiving the initial image from every input.
    pub open_timeout: Duration,
    /// Deadline for obtaining another decoded image (includes demux reads, not only socket silence).
    pub read_timeout: Duration,
    /// Disable hardware decode probes. Rendering is selected separately by the consumer.
    pub software_decode: bool,
}

impl Default for RtspConfig {
    fn default() -> Self {
        Self {
            fps: (30, 1),
            synchronization: crate::frame_sync::Config {
                wait_us: 150_000,
                skew_us: 40_000,
                max_age_us: 500_000,
                capacity: 4,
            },
            open_timeout: Duration::from_secs(5),
            read_timeout: Duration::from_secs(2),
            software_decode: false,
        }
    }
}

impl RtspConfig {
    /// Validate cadence, timeout bounds, and frame synchronization policy.
    pub fn validate(&self) -> Result<(), SourceSpecError> {
        validate_fps_rational(self.fps)?;
        if [self.open_timeout, self.read_timeout]
            .iter()
            .any(|d| d.as_micros() == 0 || d.as_micros() > i64::MAX as u128)
        {
            return Err(SourceSpecError::InvalidTimeout);
        }
        let sync = self.synchronization;
        if sync.capacity == 0
            || sync.wait_us < 0
            || sync.skew_us < 0
            || sync.max_age_us < sync.skew_us
        {
            return Err(SourceSpecError::InvalidSyncPolicy);
        }
        Ok(())
    }
}

/// Preferred pixel delivery format for GStreamer live camera capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GstreamerPixelFormat {
    /// Platform default: NVMM zero-copy on Jetson when enabled, NV12 on Jetson host, I420 elsewhere.
    #[default]
    Auto,
    /// Planar YUV420P (I420) in host memory.
    I420,
    /// Semi-planar NV12 in host memory.
    Nv12,
    /// Zero-copy NVIDIA NVMM DMA-BUF (Linux/Jetson with `gstreamer` + `gpu`).
    Nvmm,
}

/// Stereo GStreamer live camera capture configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GstreamerConfig {
    /// Capture width in pixels.
    pub width: u32,
    /// Capture height in pixels.
    pub height: u32,
    /// Capture frame rate in frames per second.
    pub fps: u32,
    /// Left camera device or sensor ID (`"0"` on Jetson/macOS/Windows, `"/dev/video0"` on Linux V4L2).
    pub left_device: String,
    /// Right camera device or sensor ID.
    pub right_device: String,
    /// Optional bounded matching/reuse policy (`None` preserves arrival-order capture).
    pub synchronization: Option<crate::frame_sync::Config>,
    /// Pixel format / residency selection.
    pub pixel_format: GstreamerPixelFormat,
}

impl GstreamerConfig {
    /// Validate capture geometry, frame rate, and optional synchronization policy.
    pub fn validate(&self) -> Result<(), SourceSpecError> {
        if self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(2)
            || !self.height.is_multiple_of(2)
        {
            return Err(SourceSpecError::InvalidCaptureConfig {
                reason: "capture width and height must be positive and even",
            });
        }
        if self.fps == 0 || self.fps > i32::MAX as u32 {
            return Err(SourceSpecError::InvalidCaptureConfig {
                reason: "capture frame rate must be in 1..=i32::MAX",
            });
        }
        if self.left_device.is_empty() || self.right_device.is_empty() {
            return Err(SourceSpecError::InvalidCaptureConfig {
                reason: "left and right capture devices must be nonempty",
            });
        }
        if let Some(sync) = self.synchronization
            && (sync.capacity == 0
                || sync.wait_us < 0
                || sync.skew_us < 0
                || sync.max_age_us < sync.skew_us)
        {
            return Err(SourceSpecError::InvalidSyncPolicy);
        }
        Ok(())
    }
}

/// Coarse backend family of a [`SourceSpec`] or [`OpenedSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SourceKind {
    /// Local single or `;`-chained file recordings.
    Files,
    /// RTSP-over-TCP live camera streams.
    Rtsp,
    /// GStreamer / Jetson NVMM stereo camera capture.
    Gstreamer,
    /// Externally supplied [`reco_core::source::FrameSource`].
    Custom,
}

impl SourceKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Files => "file source",
            Self::Rtsp => "RTSP capture",
            Self::Gstreamer => "GStreamer capture",
            Self::Custom => "custom source",
        }
    }
}

/// Unified, backend-agnostic description of a mono, stereo, or multi-camera media source.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SourceSpec {
    /// One or more local file-backed cameras (single file or `;`-chained clips per camera).
    Files {
        /// Ordered per-camera file inputs (in calibration projection order).
        inputs: Vec<FileInput>,
        /// Optional explicit stereo frame sync schedule (initial offset and clock drift).
        /// `None` uses [`FrameSync::ZERO`] on direct open and defers to calibration in
        /// [`crate::StitchJob`]. Ignored for non-stereo inputs.
        sync: Option<FrameSync>,
    },
    /// Single local frame-packed video file carrying `camera_count` tiles in a `rows x cols` grid.
    StackedFile {
        /// Path to the packed video file.
        path: PathBuf,
        /// Number of tile rows in the packed frame.
        rows: u32,
        /// Number of tile columns in the packed frame.
        cols: u32,
        /// Logical camera count (`1..=rows*cols`, row-major order).
        camera_count: usize,
    },
    /// One or more RTSP-over-TCP live camera streams.
    Rtsp {
        /// Ordered per-camera RTSP inputs.
        inputs: Vec<RtspInput>,
        /// Cadence, synchronization, and timeout policy.
        config: RtspConfig,
    },
    /// Stereo GStreamer live camera capture (Linux V4L2 / Jetson ISP / NVMM / macOS / Windows).
    Gstreamer(GstreamerConfig),
}

impl SourceSpec {
    /// Mono local file source (single file or pre-parsed [`FileInput`]).
    pub fn file(input: impl Into<FileInput>) -> Self {
        Self::Files {
            inputs: vec![input.into()],
            sync: None,
        }
    }

    /// Stereo local file source.
    pub fn stereo_files(left: impl Into<FileInput>, right: impl Into<FileInput>) -> Self {
        Self::Files {
            inputs: vec![left.into(), right.into()],
            sync: None,
        }
    }

    /// Multi-camera local file source from one or more [`FileInput`]s.
    pub fn files(
        inputs: impl IntoIterator<Item = impl Into<FileInput>>,
    ) -> Result<Self, SourceSpecError> {
        let inputs: Vec<FileInput> = inputs.into_iter().map(Into::into).collect();
        if inputs.is_empty() {
            return Err(SourceSpecError::EmptyInput);
        }
        Ok(Self::Files { inputs, sync: None })
    }

    /// Single frame-packed local file carrying `camera_count` tiles in a `rows x cols` grid.
    pub fn stacked_file(
        path: impl Into<PathBuf>,
        rows: u32,
        cols: u32,
        camera_count: usize,
    ) -> Result<Self, SourceSpecError> {
        let path = path.into();
        let spec = Self::StackedFile {
            path,
            rows,
            cols,
            camera_count,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// One or more RTSP-over-TCP camera streams.
    pub fn rtsp(inputs: Vec<RtspInput>, config: RtspConfig) -> Result<Self, SourceSpecError> {
        if inputs.is_empty() {
            return Err(SourceSpecError::EmptyInput);
        }
        for input in &inputs {
            validate_rtsp_url(&input.url)?;
        }
        config.validate()?;
        Ok(Self::Rtsp { inputs, config })
    }

    /// Stereo GStreamer live camera source.
    pub fn gstreamer(config: GstreamerConfig) -> Self {
        Self::Gstreamer(config)
    }

    /// Parse one or more user-supplied camera strings (`"a.mp4"`, `"a1.mp4;a2.mp4"`,
    /// `"file:///a.mp4"`, or `"rtsp://..."`).
    ///
    /// Rejects empty slices, mixed file + network streams, unsupported URI schemes,
    /// malformed URLs, and empty segment lists.
    pub fn parse_inputs<S: AsRef<str>>(raw: &[S]) -> Result<Self, SourceSpecError> {
        parse::parse_inputs(raw)
    }

    /// Attach an explicit stereo frame synchronization schedule (offset + clock drift)
    /// to a file-backed source.
    pub fn with_frame_sync(self, sync: FrameSync) -> Result<Self, SourceSpecError> {
        match self {
            Self::Files { inputs, .. } => Ok(Self::Files {
                inputs,
                sync: Some(sync),
            }),
            _ => Err(SourceSpecError::IncompatibleOption {
                option: "frame_sync",
                expected: "file",
            }),
        }
    }

    /// Replace the [`RtspConfig`] on an RTSP source after validating it.
    pub fn with_rtsp_config(self, config: RtspConfig) -> Result<Self, SourceSpecError> {
        match self {
            Self::Rtsp { inputs, .. } => {
                config.validate()?;
                Ok(Self::Rtsp { inputs, config })
            }
            _ => Err(SourceSpecError::IncompatibleOption {
                option: "rtsp_config",
                expected: "RTSP",
            }),
        }
    }

    /// Apply per-camera media timestamp offsets (in microseconds) to an RTSP source.
    pub fn with_rtsp_offsets(self, offsets_us: &[i64]) -> Result<Self, SourceSpecError> {
        match self {
            Self::Rtsp { mut inputs, config } => {
                if offsets_us.len() != inputs.len() {
                    return Err(SourceSpecError::OffsetCountMismatch {
                        expected: inputs.len(),
                        actual: offsets_us.len(),
                    });
                }
                for (input, &offset) in inputs.iter_mut().zip(offsets_us) {
                    input.timestamp_offset_us = offset;
                }
                Ok(Self::Rtsp { inputs, config })
            }
            _ => Err(SourceSpecError::IncompatibleOption {
                option: "rtsp_offsets",
                expected: "RTSP",
            }),
        }
    }

    /// Backend family of this specification.
    pub fn kind(&self) -> SourceKind {
        match self {
            Self::Files { .. } | Self::StackedFile { .. } => SourceKind::Files,
            Self::Rtsp { .. } => SourceKind::Rtsp,
            Self::Gstreamer(_) => SourceKind::Gstreamer,
        }
    }

    /// Number of cameras described by this specification.
    pub fn camera_count(&self) -> usize {
        match self {
            Self::Files { inputs, .. } => inputs.len(),
            Self::StackedFile { camera_count, .. } => *camera_count,
            Self::Rtsp { inputs, .. } => inputs.len(),
            Self::Gstreamer(_) => 2,
        }
    }

    /// Whether this specification describes local file recordings.
    pub fn is_file(&self) -> bool {
        matches!(self, Self::Files { .. } | Self::StackedFile { .. })
    }

    /// Whether this specification describes a live camera or network stream.
    pub fn is_live(&self) -> bool {
        !self.is_file()
    }

    /// Validate all fields without performing any filesystem or network I/O.
    pub fn validate(&self) -> Result<(), SourceSpecError> {
        match self {
            Self::Files { inputs, .. } => {
                if inputs.is_empty() {
                    return Err(SourceSpecError::EmptyInput);
                }
                for input in inputs {
                    if input.segments().is_empty() {
                        return Err(SourceSpecError::EmptyInput);
                    }
                }
                Ok(())
            }
            Self::StackedFile {
                path,
                rows,
                cols,
                camera_count,
            } => {
                if path.as_os_str().is_empty() {
                    return Err(SourceSpecError::EmptyInput);
                }
                if *rows == 0 || *cols == 0 {
                    return Err(SourceSpecError::InvalidStackedLayout {
                        reason: "grid rows and cols must be positive",
                    });
                }
                let capacity = (*rows as usize).saturating_mul(*cols as usize);
                if *camera_count == 0 || *camera_count > capacity {
                    return Err(SourceSpecError::InvalidStackedLayout {
                        reason: "camera_count must be between 1 and rows * cols",
                    });
                }
                Ok(())
            }
            Self::Rtsp { inputs, config } => {
                if inputs.is_empty() {
                    return Err(SourceSpecError::EmptyInput);
                }
                for input in inputs {
                    validate_rtsp_url(&input.url)?;
                }
                config.validate()
            }
            Self::Gstreamer(config) => config.validate(),
        }
    }

    /// All local file paths referenced by this specification (empty for live sources).
    pub fn file_paths(&self) -> Vec<&Path> {
        match self {
            Self::Files { inputs, .. } => inputs
                .iter()
                .flat_map(|input| input.segments().iter().map(PathBuf::as_path))
                .collect(),
            Self::StackedFile { path, .. } => vec![path.as_path()],
            _ => Vec::new(),
        }
    }

    /// Ordered file paths for the selected audio camera on file-backed sources.
    pub fn audio_file_paths(&self, mode: &AudioMode) -> Option<Vec<PathBuf>> {
        let AudioMode::CopyFrom(camera) = mode else {
            return None;
        };
        match self {
            Self::Files { inputs, .. } => {
                inputs.get(*camera).map(|input| input.segments().to_vec())
            }
            Self::StackedFile { path, .. } if *camera == 0 => Some(vec![path.clone()]),
            _ => None,
        }
    }

    /// Open this source using the requested delivery mode and backend options.
    pub fn open(&self, options: SourceOpenOptions<'_>) -> Result<OpenedSource, SourceError> {
        open::open_spec(self, options)
    }
}

impl FromStr for SourceSpec {
    type Err = SourceSpecError;

    /// Parse a single camera input string (`"panorama.mp4"`, `"a.mp4;b.mp4"`,
    /// `"file:///clip.mp4"`, or `"rtsp://..."`).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse::parse_single_spec(s)
    }
}

/// Validate an input path against the basic prerequisites every
/// file-backed source needs: exists, is a regular file, is non-empty,
/// and is readable by the current process.
///
/// Returns `Ok(())` for valid paths, or
/// [`SourceError::InvalidPath`] describing why it was rejected.
pub fn validate_input_path(path: &Path) -> Result<(), SourceError> {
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

/// Detect whether we are running on an NVIDIA Tegra (Jetson) platform.
pub fn is_tegra() -> bool {
    Path::new("/etc/nv_tegra_release").exists()
        || std::fs::read_to_string("/proc/device-tree/compatible")
            .unwrap_or_default()
            .contains("nvidia,tegra")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_input_from_str_parses_single_chained_and_file_urls() {
        let single: FileInput = "left.mp4".parse().unwrap();
        assert_eq!(single.segments(), &[PathBuf::from("left.mp4")]);
        assert!(!single.is_chained());

        let chained: FileInput = " a.mp4 ; b.mp4 ; ".parse().unwrap();
        assert_eq!(
            chained.segments(),
            &[PathBuf::from("a.mp4"), PathBuf::from("b.mp4")]
        );
        assert!(chained.is_chained());

        let file_url: FileInput = "file:///tmp/clip.mp4".parse().unwrap();
        assert_eq!(file_url.first(), Path::new("/tmp/clip.mp4"));

        let localhost_url: FileInput = "file://localhost/tmp/clip.mp4".parse().unwrap();
        assert_eq!(localhost_url.first(), Path::new("/tmp/clip.mp4"));

        let ffmpeg_file: FileInput = "file:/tmp/clip.mp4".parse().unwrap();
        assert_eq!(ffmpeg_file.first(), Path::new("/tmp/clip.mp4"));

        let win_url: FileInput = "file:///C:/videos/left.mp4".parse().unwrap();
        assert_eq!(win_url.first(), Path::new("C:/videos/left.mp4"));

        // Windows drive letters must never be confused with URL schemes.
        let win_path: FileInput = r"C:\videos\left.mp4".parse().unwrap();
        assert_eq!(win_path.first(), Path::new(r"C:\videos\left.mp4"));
        let win_forward: FileInput = "C:/videos/left.mp4".parse().unwrap();
        assert_eq!(win_forward.first(), Path::new("C:/videos/left.mp4"));
    }

    #[test]
    fn file_input_rejects_empty_control_chars_and_invalid_urls() {
        for bad in ["", "   ", ";;", " ; ; "] {
            assert_eq!(bad.parse::<FileInput>(), Err(SourceSpecError::EmptyInput));
        }
        assert_eq!(
            "file://remote-host/share/a.mp4".parse::<FileInput>(),
            Err(SourceSpecError::InvalidFileUrl)
        );
        assert_eq!(
            "a.mp4\0b.mp4".parse::<FileInput>(),
            Err(SourceSpecError::InvalidFilePath)
        );
        assert_eq!(
            "a.mp4;rtsp://cam/live".parse::<FileInput>(),
            Err(SourceSpecError::MixedInputKinds)
        );
    }

    #[test]
    fn file_input_segment_editing_preserves_nonempty_invariant() {
        let mut slot = Some(FileInput::single("a.mp4"));
        slot.as_mut().unwrap().push(PathBuf::from("b.mp4"));
        slot.as_mut().unwrap().push(PathBuf::from("c.mp4"));
        assert!(slot.as_mut().unwrap().reorder(2, 0));
        assert_eq!(
            slot.as_ref().unwrap().segments(),
            &[
                PathBuf::from("c.mp4"),
                PathBuf::from("a.mp4"),
                PathBuf::from("b.mp4"),
            ]
        );
        assert!(FileInput::remove_from_slot(&mut slot, 1));
        assert_eq!(slot.as_ref().unwrap().len(), 2);
        assert!(FileInput::remove_from_slot(&mut slot, 0));
        assert!(FileInput::remove_from_slot(&mut slot, 0));
        assert!(slot.is_none());
        assert!(!FileInput::remove_from_slot(&mut slot, 0));
    }

    #[test]
    fn source_spec_parse_inputs_handles_files_rtsp_and_errors_without_leaking_credentials() {
        let stereo = SourceSpec::parse_inputs(&["l1.mp4;l2.mp4", "r1.mp4"]).unwrap();
        assert_eq!(stereo.kind(), SourceKind::Files);
        assert_eq!(stereo.camera_count(), 2);
        assert_eq!(stereo.file_paths().len(), 3);

        let rtsp = SourceSpec::parse_inputs(&[
            "rtsp://user:supersecret@127.0.0.1/left;param=1",
            "rtsp://127.0.0.1/right",
        ])
        .unwrap();
        assert_eq!(rtsp.kind(), SourceKind::Rtsp);
        assert_eq!(rtsp.camera_count(), 2);
        assert!(rtsp.is_live());
        // Debug formatting must never print RTSP credentials.
        assert!(!format!("{rtsp:?}").contains("supersecret"));

        // Unsupported schemes must not leak credentials in error messages.
        for bad in [
            "rtsps://user:supersecret@host/live",
            "https://user:supersecret@host/live",
            "rtmp://user:supersecret@host/live",
        ] {
            let err = SourceSpec::parse_inputs(&[bad]).unwrap_err();
            assert!(matches!(err, SourceSpecError::UnsupportedScheme { .. }));
            assert!(!err.to_string().contains("supersecret"));
        }

        // Mixed inputs rejected.
        assert_eq!(
            SourceSpec::parse_inputs(&["left.mp4", "rtsp://127.0.0.1/right"]),
            Err(SourceSpecError::MixedInputKinds)
        );
        // Malformed RTSP URL never leaks credentials.
        let bad_rtsp =
            SourceSpec::parse_inputs(&["rtsp://user:supersecret@host/bad path"]).unwrap_err();
        assert_eq!(bad_rtsp, SourceSpecError::InvalidRtspUrl);
        assert!(!bad_rtsp.to_string().contains("supersecret"));
    }

    #[test]
    fn fps_rational_parsing_and_validation() {
        assert_eq!(parse_fps_rational("30").unwrap(), (30, 1));
        assert_eq!(parse_fps_rational(" 30000/1001 ").unwrap(), (30000, 1001));
        for bad in ["0", "0/1", "1/0", "30/1/1", "NaN", "2147483648", "1000001"] {
            assert_eq!(
                parse_fps_rational(bad),
                Err(SourceSpecError::InvalidFps),
                "{bad}"
            );
        }
    }

    #[test]
    fn validate_path_accepts_real_file() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("video.mp4");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(b"not a real mp4 but non-empty").unwrap();
        assert!(validate_input_path(&path).is_ok());
    }

    #[test]
    fn validate_path_rejects_missing() {
        let dir = tempfile::tempdir().unwrap();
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
        let dir = tempfile::tempdir().unwrap();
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
        let dir = tempfile::tempdir().unwrap();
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
    fn disabled_backend_features_fail_cleanly_at_open() {
        #[cfg(not(feature = "gstreamer"))]
        {
            let spec = SourceSpec::gstreamer(GstreamerConfig {
                width: 640,
                height: 480,
                fps: 30,
                left_device: "/dev/video0".into(),
                right_device: "/dev/video1".into(),
                synchronization: None,
                pixel_format: GstreamerPixelFormat::Auto,
            });
            let err = spec.open(SourceOpenOptions::batch()).err().unwrap();
            assert!(err.to_string().contains("gstreamer"));
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            let spec = SourceSpec::file("clip.mp4");
            let err = spec.open(SourceOpenOptions::batch()).err().unwrap();
            assert!(err.to_string().contains("ffmpeg"));
        }
    }
}
