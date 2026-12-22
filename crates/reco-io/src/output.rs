//! Output configuration for the encoding pipeline.
//!
//! These types describe codec, quality, format, and audio choices for
//! encoded video output. Encoder backends in this crate map these to
//! their native parameters (NVENC CQ values, x264 CRF, etc.).

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn starts_with_ascii_ci(s: &str, prefix: &str) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

pub(crate) fn is_network_destination(path: &std::path::Path) -> bool {
    const NETWORK_SCHEMES: &[&str] = &[
        "rtmp://", "rtmps://", "srt://", "rtsp://", "rtsps://", "udp://", "tcp://", "rtp://",
        "http://", "https://",
    ];
    path.to_str().is_some_and(|value| {
        NETWORK_SCHEMES
            .iter()
            .any(|scheme| starts_with_ascii_ci(value, scheme))
    })
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn is_rtmp_destination(path: &std::path::Path) -> bool {
    path.to_str().is_some_and(|value| {
        starts_with_ascii_ci(value, "rtmp://") || starts_with_ascii_ci(value, "rtmps://")
    })
}

/// Video codec for the output stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Codec {
    /// H.264 / AVC. Widest compatibility.
    #[default]
    H264,
    /// H.265 / HEVC. Better compression, less compatible.
    HEVC,
    /// AV1. Best compression, newest.
    AV1,
}

impl FromStr for Codec {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "h264" | "avc" | "h.264" | "x264" => Ok(Self::H264),
            "hevc" | "h265" | "h.265" | "x265" => Ok(Self::HEVC),
            "av1" | "svt-av1" | "libaom-av1" => Ok(Self::AV1),
            _ => Err(format!("unknown codec: {s:?}")),
        }
    }
}

impl fmt::Display for Codec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::H264 => f.write_str("h264"),
            Self::HEVC => f.write_str("hevc"),
            Self::AV1 => f.write_str("av1"),
        }
    }
}

/// Sample precision for encoded video.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BitDepth {
    /// 8-bit 4:2:0. Accepts NV12, YUV420P, or RGBA8 input.
    #[default]
    Eight,
    /// 10-bit 4:2:0. Requires packed P010LE input and encodes HEVC Main 10.
    Ten,
}

/// Caller policy for output bit depth in `StitchConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BitDepthPolicy {
    /// Preserve 10-bit HEVC Main 10 for HDR passthrough on GPU; otherwise 8-bit.
    #[default]
    Auto,
    /// Force 8-bit output (auto tone-maps HDR sources to SDR BT.709 unless `--tone-map off`).
    Eight,
    /// Force 10-bit HEVC Main 10 output (requires GPU rendering and an HEVC-capable container).
    Ten,
}

impl FromStr for BitDepthPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "8" | "8bit" | "8-bit" => Ok(Self::Eight),
            "10" | "10bit" | "10-bit" => Ok(Self::Ten),
            _ => Err(format!(
                "unknown bit depth: {s:?} (expected auto, 8, or 10)"
            )),
        }
    }
}

impl fmt::Display for BitDepthPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Eight => f.write_str("8"),
            Self::Ten => f.write_str("10"),
        }
    }
}

/// Caller policy for HDR-to-SDR tone-mapping in `StitchConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToneMapPolicy {
    /// Preserve HDR for 10-bit HEVC outputs; automatically apply BT.2390 SDR tone-mapping
    /// when targeting 8-bit, H.264, FLV/RTMP, or CPU rendering.
    #[default]
    Auto,
    /// Disable tone-mapping (pass through source transfer and primaries unchanged).
    Off,
    /// Always apply ITU-R BT.2390 HDR-to-SDR tone-mapping on HDR sources.
    Bt2390,
    /// Always apply luminance-preserving extended Reinhard HDR-to-SDR tone-mapping on HDR sources.
    Reinhard,
}

impl FromStr for ToneMapPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" | "none" | "passthrough" => Ok(Self::Off),
            "bt2390" => Ok(Self::Bt2390),
            "reinhard" => Ok(Self::Reinhard),
            _ => Err(format!(
                "unknown tone-map mode: {s:?} (expected auto, off, bt2390, or reinhard)"
            )),
        }
    }
}

impl fmt::Display for ToneMapPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Off => f.write_str("off"),
            Self::Bt2390 => f.write_str("bt2390"),
            Self::Reinhard => f.write_str("reinhard"),
        }
    }
}

/// Mutually exclusive encoder quality selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    /// Normalized quality, from 0 to 100 (higher is better).
    Value(u8),
    /// Best-effort encoder tuning selected from a shared tier. Backends without portable quality controls use their driver defaults.
    Preset(QualityPreset),
}

impl Default for Quality {
    fn default() -> Self {
        Self::Preset(QualityPreset::default())
    }
}

impl FromStr for Quality {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.parse().map(Self::Preset)
    }
}

/// Encoder-agnostic quality tier.
///
/// Each encoder backend maps these to its own CRF/CQ/preset values,
/// abstracting away encoder-specific knobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QualityPreset {
    /// Prioritize encode speed over quality/compression.
    Fast,
    /// Balance between speed and quality.
    #[default]
    Balanced,
    /// Prioritize quality and compression over speed.
    High,
}

impl FromStr for QualityPreset {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "fast" | "low" => Ok(Self::Fast),
            "balanced" | "medium" => Ok(Self::Balanced),
            "high" | "slow" => Ok(Self::High),
            _ => Err(format!("unknown quality: {s:?}")),
        }
    }
}

impl fmt::Display for QualityPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fast => f.write_str("fast"),
            Self::Balanced => f.write_str("balanced"),
            Self::High => f.write_str("high"),
        }
    }
}

/// Output container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Container {
    /// MPEG-4 Part 14. Widest compatibility. `moov` atom finalized
    /// at close - partial files are unreadable.
    #[default]
    Mp4,
    /// Fragmented MP4 (empty_moov + frag_keyframe).
    /// Readable mid-write, self-contained fragments on keyframes.
    Mp4Fragmented,
    /// Matroska (`.mkv`). Naturally streamable, crash-safe.
    Mkv,
    /// QuickTime. Preferred on macOS.
    Mov,
    /// FLV container for RTMP streaming (YouTube, Twitch).
    Flv,
}

impl Container {
    /// Detect the appropriate container from an output path or URL.
    /// RTMP URLs get FLV, SRT URLs get Matroska; file paths infer from extension.
    pub fn for_output(path: &str) -> Self {
        if path.starts_with("rtmp://") || path.starts_with("rtmps://") {
            Self::Flv
        } else if path.starts_with("srt://") {
            Self::Mkv
        } else {
            match std::path::Path::new(path)
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_lowercase())
                .as_deref()
            {
                Some("mkv") => Self::Mkv,
                Some("mov") => Self::Mov,
                Some("flv") => Self::Flv,
                _ => Self::Mp4,
            }
        }
    }

    /// Whether this format targets a network URL (not a local file).
    pub fn is_streaming(&self) -> bool {
        matches!(self, Self::Flv)
    }

    /// Whether this format writes fragmented segments for live / write-while-read workflows.
    pub fn is_fragmented(&self) -> bool {
        matches!(self, Self::Mp4Fragmented)
    }
}

impl FromStr for Container {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "mp4" => Ok(Self::Mp4),
            "fmp4" | "mp4-fragmented" | "mp4_fragmented" => Ok(Self::Mp4Fragmented),
            "mkv" | "matroska" => Ok(Self::Mkv),
            "mov" | "quicktime" => Ok(Self::Mov),
            "flv" => Ok(Self::Flv),
            _ => Err(format!("unknown format: {s:?}")),
        }
    }
}

/// Audio handling for the output.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum AudioMode {
    /// Copy audio from an input stream without re-encoding.
    /// The index refers to the input position (0 = first/left, 1 = second/right).
    CopyFrom(usize),
    /// Route primary audio from an external file, pipe/FIFO, or audio stream URL.
    External(PathBuf),
    /// No audio track in the output.
    Disabled,
}

impl Default for AudioMode {
    fn default() -> Self {
        Self::CopyFrom(0)
    }
}

/// Minimum commentary gain in dB (`-24.0`).
pub const MIN_COMMENTARY_GAIN_DB: f32 = -24.0;
/// Maximum commentary gain in dB (`+24.0`).
pub const MAX_COMMENTARY_GAIN_DB: f32 = 24.0;
/// Minimum automatic bed ducking attenuation in dB (`-24.0`).
pub const MIN_COMMENTARY_DUCKING_DB: f32 = -24.0;
/// Default automatic bed ducking attenuation in dB when commentary voice is active (`-10.0`).
pub const DEFAULT_COMMENTARY_DUCKING_DB: f32 = -10.0;

/// Configuration for mixing an external commentary audio track over primary audio with auto-ducking.
#[derive(Debug, Clone, PartialEq)]
pub struct CommentaryConfig {
    /// External commentary audio file, pipe/FIFO, or stream URL.
    pub source: PathBuf,
    /// Commentary gain in dB (`-24.0..=24.0`, default `0.0`).
    pub gain_db: f32,
    /// Automatic primary-bed attenuation in dB when commentary voice is active
    /// (`-24.0..=0.0`, default `-10.0`; `0.0` disables ducking).
    pub ducking_db: f32,
    /// Timestamp synchronization policy (`Auto` aligns independent live commentary to
    /// `pipeline_delay_ms`, or explicit `ManualMs`).
    pub delay: AudioDelaySync,
}

impl CommentaryConfig {
    /// Create a commentary configuration with default gain (`0.0 dB`), ducking (`-10.0 dB`),
    /// and [`AudioDelaySync::Auto`].
    pub fn new(source: impl Into<PathBuf>) -> Self {
        Self {
            source: source.into(),
            gain_db: 0.0,
            ducking_db: DEFAULT_COMMENTARY_DUCKING_DB,
            delay: AudioDelaySync::Auto,
        }
    }

    /// Validate source path, gain/ducking dB ranges, and delay synchronization policy.
    pub fn validate(&self) -> Result<(), String> {
        validate_audio_source_path(&self.source).map_err(|e| format!("commentary {e}"))?;
        if !self.gain_db.is_finite()
            || !(MIN_COMMENTARY_GAIN_DB..=MAX_COMMENTARY_GAIN_DB).contains(&self.gain_db)
        {
            return Err(format!(
                "commentary gain must be finite and within {MIN_COMMENTARY_GAIN_DB}..={MAX_COMMENTARY_GAIN_DB} dB, got {}",
                self.gain_db
            ));
        }
        if !self.ducking_db.is_finite()
            || !(MIN_COMMENTARY_DUCKING_DB..=0.0).contains(&self.ducking_db)
        {
            return Err(format!(
                "commentary ducking must be finite and within {MIN_COMMENTARY_DUCKING_DB}..=0.0 dB, got {}",
                self.ducking_db
            ));
        }
        self.delay.validate()?;
        Ok(())
    }
}

/// Default 2nd-order Butterworth wind high-pass filter cutoff frequency in Hz.
pub const DEFAULT_WIND_HIGHPASS_HZ: f32 = 100.0;

/// Optional real-time audio cleanup DSP applied before AAC encoding.
///
/// When all cleanup stages are disabled (`AudioCleanupConfig::default()`),
/// audio uses the zero-reencode stream-copy path unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AudioCleanupConfig {
    /// Optional 2nd-order Butterworth wind high-pass filter cutoff in Hz (`20.0..=500.0`).
    pub highpass_hz: Option<f32>,
    /// Enable causal broadcast loudness leveling with noise gate and soft-knee peak limiter.
    pub leveler: bool,
}

impl AudioCleanupConfig {
    /// Preset enabling the default wind high-pass filter (`100 Hz`) without loudness leveling.
    pub fn wind_default() -> Self {
        Self {
            highpass_hz: Some(DEFAULT_WIND_HIGHPASS_HZ),
            leveler: false,
        }
    }

    /// Preset enabling standard outdoor sports cleanup (`100 Hz` wind high-pass + loudness leveler).
    pub fn standard() -> Self {
        Self {
            highpass_hz: Some(DEFAULT_WIND_HIGHPASS_HZ),
            leveler: true,
        }
    }

    /// Whether any cleanup processing stage is enabled.
    pub fn is_enabled(&self) -> bool {
        self.highpass_hz.is_some() || self.leveler
    }

    /// Validate that any configured high-pass cutoff is finite and within `20.0..=500.0` Hz.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(hz) = self.highpass_hz
            && (!hz.is_finite() || !(20.0..=500.0).contains(&hz))
        {
            return Err(format!(
                "audio high-pass cutoff must be finite and within 20.0..=500.0 Hz, got {hz}"
            ));
        }
        Ok(())
    }
}

/// Lock-free independent mute controls for local recording and live egress audio.
///
/// Cloning shares the same underlying atomic flags so callers can toggle local
/// and live audio mute states independently at runtime while encoding or streaming.
#[derive(Debug, Clone)]
pub struct AudioMuteControl {
    local_muted: Arc<AtomicBool>,
    live_muted: Arc<AtomicBool>,
}

impl AudioMuteControl {
    /// Construct independent local and live mute flags.
    pub fn new(local_muted: bool, live_muted: bool) -> Self {
        Self {
            local_muted: Arc::new(AtomicBool::new(local_muted)),
            live_muted: Arc::new(AtomicBool::new(live_muted)),
        }
    }

    /// Whether local recording audio is currently muted.
    pub fn is_local_muted(&self) -> bool {
        self.local_muted.load(Ordering::Acquire)
    }

    /// Whether live egress audio is currently muted.
    pub fn is_live_muted(&self) -> bool {
        self.live_muted.load(Ordering::Acquire)
    }

    /// Mute or unmute local recording audio without affecting live egress.
    pub fn set_local_muted(&self, muted: bool) {
        self.local_muted.store(muted, Ordering::Release);
    }

    /// Mute or unmute live egress audio without affecting local recording.
    pub fn set_live_muted(&self, muted: bool) {
        self.live_muted.store(muted, Ordering::Release);
    }
}

impl Default for AudioMuteControl {
    fn default() -> Self {
        Self::new(false, false)
    }
}

/// Maximum absolute manual audio delay offset in milliseconds (±60 seconds).
pub const MAX_AUDIO_DELAY_MS: f64 = 60_000.0;

/// Audio timestamp synchronization policy relative to output video presentation time.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum AudioDelaySync {
    /// Align automatically to the pipeline's fixed latency (`Session::pipeline_delay_ms`).
    ///
    /// For co-clocked sources (file containers and in-band RTSP streams whose audio and
    /// video share capture PTS), buffered video preserves capture timestamps so the extra
    /// shift is `0.0 ms`. For independent wall-clock / external live audio sources, the
    /// resolved offset equals `+pipeline_delay_ms`.
    #[default]
    Auto,
    /// Shift audio timestamps by an explicit offset in milliseconds.
    ///
    /// Positive values delay audio (plays later relative to video); negative values
    /// advance audio (clipping pre-zero packets cleanly).
    ManualMs(f64),
}

impl AudioDelaySync {
    /// Validate that a manual delay offset is finite and within `±MAX_AUDIO_DELAY_MS`.
    pub fn validate(self) -> Result<(), String> {
        match self {
            Self::Auto => Ok(()),
            Self::ManualMs(ms) => {
                if !ms.is_finite() {
                    return Err(format!("audio delay must be finite, got {ms}"));
                }
                if ms.abs() > MAX_AUDIO_DELAY_MS {
                    return Err(format!(
                        "audio delay {ms} ms exceeds allowed range [-{MAX_AUDIO_DELAY_MS}, {MAX_AUDIO_DELAY_MS}] ms"
                    ));
                }
                Ok(())
            }
        }
    }

    /// Resolve the effective audio timestamp offset in milliseconds given the session's
    /// fixed `pipeline_delay_ms` and whether audio shares a capture clock with video.
    pub fn resolved_offset_ms(
        self,
        pipeline_delay_ms: f64,
        is_co_clocked: bool,
    ) -> Result<f64, String> {
        self.validate()?;
        match self {
            Self::Auto => {
                if is_co_clocked || !pipeline_delay_ms.is_finite() || pipeline_delay_ms <= 0.0 {
                    Ok(0.0)
                } else {
                    Ok(pipeline_delay_ms)
                }
            }
            Self::ManualMs(ms) => Ok(ms),
        }
    }
}

impl FromStr for AudioDelaySync {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let ms: f64 = trimmed
            .parse()
            .map_err(|_| format!("invalid audio delay '{s}': expected 'auto' or milliseconds"))?;
        let sync = Self::ManualMs(ms);
        sync.validate()?;
        Ok(sync)
    }
}

impl fmt::Display for AudioDelaySync {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::ManualMs(ms) => write!(f, "{ms}ms"),
        }
    }
}

/// Whether `path` starts with an FFmpeg protocol prefix (such as `file:`, `tee:`,
/// `pipe:`, or `subfile,...:`) rather than a plain local filesystem path.
///
/// Mirrors FFmpeg's `libavformat/avio.c` scheme parsing so Windows drive letters
/// (`C:\...`, `C:/...`) and paths with colons after a directory separator
/// (`/tmp/12:30/out.mp4`, `./12:30.mp4`) remain valid plain local paths.
pub fn has_ffmpeg_protocol_prefix(path: &str) -> bool {
    let bytes = path.as_bytes();
    // Single-letter Windows drive prefix (`C:\...`, `C:/...`, `C:file.mp4`).
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    // FFmpeg's `subfile,,options,,:path` protocol uses commas before the colon.
    if starts_with_ascii_ci(path, "subfile,") && path.contains(':') {
        return true;
    }
    let scheme_len = bytes
        .iter()
        .take_while(|&&b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        .count();
    scheme_len >= 2 && bytes.get(scheme_len) == Some(&b':')
}

fn strip_file_authority(rest: &str) -> Option<&str> {
    let after = rest.strip_prefix("//")?;
    let local = if starts_with_ascii_ci(after, "localhost/") {
        &after["localhost".len()..]
    } else if after.starts_with('/') {
        after
    } else {
        return None;
    };
    let bytes = local.as_bytes();
    let stripped = if bytes.len() >= 4
        && bytes[0] == b'/'
        && bytes[1].is_ascii_alphabetic()
        && bytes[2] == b':'
        && matches!(bytes[3], b'/' | b'\\')
    {
        &local[1..]
    } else {
        local
    };
    (!stripped.is_empty() && stripped != "/").then_some(stripped)
}

/// Iteratively strip FFmpeg's `file:` protocol prefix(es) and RFC 8089 `file://`
/// local authorities (`file:///...`, `file://localhost/...`) from a local filesystem
/// path so collision checks inspect the underlying filesystem target.
pub fn local_ffmpeg_path(path: &std::path::Path) -> &std::path::Path {
    let Some(mut s) = path.to_str() else {
        return path;
    };
    while starts_with_ascii_ci(s, "file:") {
        // `starts_with_ascii_ci` guarantees the first 5 bytes are ASCII `"file:"`.
        s = &s[5..];
        if let Some(norm) = strip_file_authority(s) {
            s = norm;
        }
    }
    std::path::Path::new(s)
}

/// Return every `file:`-stripped path stage for `path` (from the literal path through
/// each stripped ASCII case-insensitive `file:` prefix and RFC 8089 `file://` local
/// normalization) so input collision checks protect both literal `file:...` files and
/// every FFmpeg-resolved stage.
pub fn local_ffmpeg_path_variants(path: &std::path::Path) -> Vec<&std::path::Path> {
    let mut variants = vec![path];
    let Some(mut s) = path.to_str() else {
        return variants;
    };
    while starts_with_ascii_ci(s, "file:") {
        // `starts_with_ascii_ci` guarantees the first 5 bytes are ASCII `"file:"`.
        s = &s[5..];
        variants.push(std::path::Path::new(s));
        if let Some(norm) = strip_file_authority(s) {
            s = norm;
            variants.push(std::path::Path::new(s));
        }
    }
    variants
}

/// Validate an external audio or commentary input path/URL.
///
/// Permits plain local paths, `file:` / `file://` local URIs (normalized via
/// [`local_ffmpeg_path`]), `pipe:` inputs (e.g. `pipe:0`), and explicit network
/// URL schemes (`rtsp://`, `rtsps://`, `srt://`, `rtmp://`, `rtmps://`, `http://`,
/// `https://`, `udp://`, `tcp://`, `rtp://`). Rejects compound and pseudo-protocol
/// FFmpeg wrappers such as `concat:`, `subfile:`, `crypto:`, `cache:`, or `data:`.
pub fn validate_audio_source_path(path: &std::path::Path) -> Result<(), String> {
    let Some(s) = path.to_str() else {
        return Err("audio source path is not valid UTF-8".into());
    };
    if s.trim().is_empty() {
        return Err("audio source path must not be empty".into());
    }
    if s.contains('\0') {
        return Err("audio source path contains NUL".into());
    }
    if !has_ffmpeg_protocol_prefix(s) {
        return Ok(());
    }
    if is_network_destination(path) {
        return Ok(());
    }
    if starts_with_ascii_ci(s, "pipe:") {
        let rest = &s["pipe:".len()..];
        if rest.is_empty() || rest.bytes().all(|b| b.is_ascii_digit()) {
            return Ok(());
        }
        return Err(
            "unsupported pipe audio source specification (expected 'pipe:' or 'pipe:<fd>')".into(),
        );
    }
    if starts_with_ascii_ci(s, "file:") {
        let local = local_ffmpeg_path(path);
        let Some(local_str) = local.to_str() else {
            return Err("audio source path is not valid UTF-8".into());
        };
        if !local_str.trim().is_empty() && !has_ffmpeg_protocol_prefix(local_str) {
            return Ok(());
        }
    }
    Err(
        "unsupported FFmpeg protocol prefix in audio source path; use a local file path, file:, pipe:, or a supported network URL (rtsp/rtsps/srt/rtmp/rtmps/http/https/udp/tcp/rtp)"
            .into(),
    )
}

/// Reject local FFmpeg output destinations that carry an FFmpeg protocol prefix
/// (including `file:`, nested `file:file:`, `tee:`, `pipe:`, or `subfile,...:`)
/// so FFmpeg cannot resolve a different target than path validation and
/// [`OutputOpenTransaction`] inspect.
pub fn validate_local_ffmpeg_destination(path: &std::path::Path) -> Result<(), String> {
    let Some(s) = path.to_str() else {
        return Err(format!("output path is not UTF-8: {}", path.display()));
    };
    if s.contains('\0') {
        return Err("output path contains NUL".into());
    }
    if has_ffmpeg_protocol_prefix(s) {
        return Err(format!(
            "local output path must not include an FFmpeg protocol prefix: {}",
            path.display()
        ));
    }
    Ok(())
}

#[cfg(feature = "ffmpeg")]
fn filenames_match(
    first: Option<&std::ffi::OsStr>,
    second: Option<&std::ffi::OsStr>,
    case_insensitive: bool,
) -> bool {
    let (Some(a), Some(b)) = (first, second) else {
        return false;
    };
    if a == b {
        return true;
    }
    if case_insensitive {
        match (a.to_str(), b.to_str()) {
            (Some(a), Some(b)) => a.to_lowercase() == b.to_lowercase(),
            _ => false,
        }
    } else {
        false
    }
}

#[cfg(all(feature = "ffmpeg", unix))]
fn is_same_file_nonblocking(first: &std::path::Path, second: &std::path::Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    // Compare `(st_dev, st_ino)` via `stat(2)` without calling `open(2)` so named pipes
    // (FIFOs) on either operand never block collision validation.
    let (Ok(a), Ok(b)) = (std::fs::metadata(first), std::fs::metadata(second)) else {
        return false;
    };
    a.dev() == b.dev() && a.ino() == b.ino()
}

#[cfg(all(feature = "ffmpeg", not(unix)))]
fn is_same_file_nonblocking(first: &std::path::Path, second: &std::path::Path) -> bool {
    same_file::is_same_file(first, second).unwrap_or(false)
}

#[cfg(feature = "ffmpeg")]
fn paths_collide_with_case(
    first: &std::path::Path,
    second: &std::path::Path,
    case_insensitive: bool,
) -> bool {
    if first == second || is_same_file_nonblocking(first, second) {
        return true;
    }
    fn resolved_parent(path: &std::path::Path) -> Option<std::path::PathBuf> {
        std::path::absolute(path)
            .ok()?
            .parent()?
            .canonicalize()
            .ok()
    }
    filenames_match(first.file_name(), second.file_name(), case_insensitive)
        && resolved_parent(first).is_some_and(|dir| Some(dir) == resolved_parent(second))
}

/// Whether two local filesystem paths refer to the same file (existing or to-be-created).
///
/// Uses case-insensitive filename comparison for not-yet-created destinations in the same
/// parent directory on Windows and macOS.
#[cfg(feature = "ffmpeg")]
pub fn paths_collide(first: &std::path::Path, second: &std::path::Path) -> bool {
    paths_collide_with_case(
        first,
        second,
        cfg!(any(target_os = "windows", target_os = "macos")),
    )
}

/// Validate that a local filesystem output path has an existing parent directory,
/// is not an existing directory or dangling symlink, and is valid UTF-8 without NULs.
pub fn validate_local_destination(path: &std::path::Path) -> Result<(), String> {
    let Some(s) = path.to_str() else {
        return Err(format!("output path is not UTF-8: {}", path.display()));
    };
    if s.contains('\0') {
        return Err("output path contains NUL".into());
    }
    if path.is_symlink() && !path.exists() {
        return Err("output symlink has no accessible target".into());
    }
    if path.is_dir() {
        return Err(format!("output path is a directory: {}", path.display()));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        if !parent.exists() {
            return Err(format!(
                "output parent directory does not exist: {}",
                parent.display()
            ));
        }
        if !parent.is_dir() {
            return Err(format!(
                "output parent path is not a directory: {}",
                parent.display()
            ));
        }
    }
    Ok(())
}

struct StagedDestination {
    /// Filesystem path to restore on rollback (the destination itself, or the
    /// resolved regular-file target when the destination is a symlink).
    target_path: std::path::PathBuf,
    backup: Option<std::path::PathBuf>,
    existed_before: bool,
}

/// Transactional guard for opening one or more local output files without
/// truncating or losing pre-existing files if any sibling open fails.
///
/// Validates all destinations and checks writability without truncation before
/// staging same-directory backups for pre-existing regular files (including
/// resolved targets of symlinks). Any backup failure aborts before opening or
/// truncating any file. Call [`Self::commit`] once all outputs have opened
/// cleanly to delete the backups before encoding begins, or drop/call
/// [`Self::rollback`] after closing all opened output handles to restore every
/// pre-existing file byte-for-byte and remove any partial newly created files.
pub struct OutputOpenTransaction {
    entries: Vec<StagedDestination>,
    committed: bool,
}

impl OutputOpenTransaction {
    /// Validate writability of every local path without truncating existing files,
    /// then stage same-directory backups for pre-existing regular files and symlink targets.
    pub fn begin(paths: &[&std::path::Path]) -> Result<Self, String> {
        use std::fs::{self, OpenOptions};
        use std::io::ErrorKind;
        use std::path::{Path, PathBuf};
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT_NONCE: AtomicU64 = AtomicU64::new(1);

        let next_backup_path = |target: &Path| -> PathBuf {
            let parent = target
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let name = target
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("output");
            let pid = std::process::id();
            loop {
                let seq = NEXT_NONCE.fetch_add(1, Ordering::Relaxed);
                let candidate = parent.join(format!(".{name}.reco-bak-{pid}-{seq}"));
                if !candidate.exists() {
                    return candidate;
                }
            }
        };

        let mut unique: Vec<&Path> = Vec::with_capacity(paths.len());
        for &path in paths {
            if !unique.contains(&path) {
                unique.push(path);
            }
        }

        // Phase 1: validate every path and verify writability without truncating any file.
        for &path in &unique {
            validate_local_destination(path)?;
            match fs::symlink_metadata(path) {
                Ok(meta) => {
                    if meta.is_dir() || path.is_dir() {
                        return Err(format!("output path is a directory: {}", path.display()));
                    }
                    OpenOptions::new().write(true).open(path).map_err(|e| {
                        format!("output path is not writable ({}): {e}", path.display())
                    })?;
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    let parent = path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| Path::new("."));
                    let pid = std::process::id();
                    let probe = loop {
                        let seq = NEXT_NONCE.fetch_add(1, Ordering::Relaxed);
                        let candidate = parent.join(format!(".reco-probe-{pid}-{seq}"));
                        match OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .open(&candidate)
                        {
                            Ok(file) => {
                                drop(file);
                                break candidate;
                            }
                            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                            Err(err) => {
                                return Err(format!(
                                    "output directory is not writable ({}): {err}",
                                    parent.display()
                                ));
                            }
                        }
                    };
                    let _ = fs::remove_file(&probe);
                }
                Err(e) => {
                    return Err(format!(
                        "cannot access output path ({}): {e}",
                        path.display()
                    ));
                }
            }
        }

        // Phase 2: stage same-directory backups for pre-existing regular files and
        // symlink targets. Never ignore backup errors (including PermissionDenied).
        let mut tx = Self {
            entries: Vec::with_capacity(unique.len()),
            committed: false,
        };
        for &path in &unique {
            match fs::symlink_metadata(path) {
                Ok(meta) if meta.file_type().is_file() => {
                    let backup = next_backup_path(path);
                    if let Err(e) = fs::rename(path, &backup) {
                        tx.rollback();
                        return Err(format!(
                            "cannot stage output backup ({}): {e}",
                            path.display()
                        ));
                    }
                    tx.entries.push(StagedDestination {
                        target_path: path.to_path_buf(),
                        backup: Some(backup),
                        existed_before: true,
                    });
                }
                Ok(meta) if meta.file_type().is_symlink() => {
                    let target = match fs::canonicalize(path) {
                        Ok(t) => t,
                        Err(e) => {
                            tx.rollback();
                            return Err(format!(
                                "cannot resolve output symlink ({}): {e}",
                                path.display()
                            ));
                        }
                    };
                    let target_meta = match fs::metadata(&target) {
                        Ok(m) => m,
                        Err(e) => {
                            tx.rollback();
                            return Err(format!(
                                "cannot inspect output symlink target ({}): {e}",
                                target.display()
                            ));
                        }
                    };
                    if target_meta.is_file() {
                        #[cfg(unix)]
                        {
                            let backup = next_backup_path(&target);
                            // Rename the original inode aside so sibling hard links are never
                            // exposed to truncation and rollback restores the exact inode
                            // (`open(dangling_symlink, O_CREAT)` creates a fresh inode at `target`).
                            if let Err(e) = fs::rename(&target, &backup) {
                                tx.rollback();
                                return Err(format!(
                                    "cannot stage output backup for symlink target ({}): {e}",
                                    target.display()
                                ));
                            }
                            tx.entries.push(StagedDestination {
                                target_path: target,
                                backup: Some(backup),
                                existed_before: true,
                            });
                        }
                        #[cfg(not(unix))]
                        {
                            // Windows cannot create through a dangling symlink and stable std
                            // does not expose NTFS link counts, so copy-backup would expose
                            // sibling hard links to truncation. Reject before touching any file.
                            tx.rollback();
                            return Err(format!(
                                "refusing to overwrite existing symlink target ({}): pass the target path directly",
                                target.display()
                            ));
                        }
                    } else {
                        // Special non-regular target (e.g. /dev/null).
                        tx.entries.push(StagedDestination {
                            target_path: target,
                            backup: None,
                            existed_before: true,
                        });
                    }
                }
                Ok(_) => {
                    // Non-regular special device (e.g. /dev/null, /dev/full, FIFO).
                    tx.entries.push(StagedDestination {
                        target_path: path.to_path_buf(),
                        backup: None,
                        existed_before: true,
                    });
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    tx.entries.push(StagedDestination {
                        target_path: path.to_path_buf(),
                        backup: None,
                        existed_before: false,
                    });
                }
                Err(e) => {
                    tx.rollback();
                    return Err(format!(
                        "cannot inspect output path ({}): {e}",
                        path.display()
                    ));
                }
            }
        }
        Ok(tx)
    }

    /// Commit the open transaction, discarding backups of overwritten files.
    pub fn commit(mut self) {
        self.committed = true;
        for entry in &mut self.entries {
            if let Some(backup) = entry.backup.take() {
                let _ = std::fs::remove_file(&backup);
            }
        }
    }

    /// Roll back opened outputs, removing newly created files and restoring backups.
    ///
    /// Callers must drop any open file/muxer handles for the staged paths before
    /// calling this method so Windows releases file locks prior to rename/delete.
    pub fn rollback(mut self) {
        self.restore_all();
        self.committed = true;
    }

    fn restore_all(&mut self) {
        for entry in self.entries.iter_mut().rev() {
            if let Some(backup) = entry.backup.take() {
                let _ = std::fs::remove_file(&entry.target_path);
                if let Err(e) = std::fs::rename(&backup, &entry.target_path) {
                    log::warn!(
                        "failed to restore previous output {} from {}: {e}",
                        entry.target_path.display(),
                        backup.display()
                    );
                }
            } else if !entry.existed_before {
                let _ = std::fs::remove_file(&entry.target_path);
            }
        }
    }
}

impl Drop for OutputOpenTransaction {
    fn drop(&mut self) {
        if !self.committed {
            self.restore_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn paths_collide_handles_case_insensitive_missing_destinations_and_file_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let lower = dir.path().join("match.mkv");
        let upper = dir.path().join("MATCH.mkv");
        assert!(paths_collide_with_case(&lower, &upper, true));
        assert!(!paths_collide_with_case(&lower, &upper, false));

        let cal = dir.path().join("cal.json");
        let prefixed = std::path::PathBuf::from(format!("file:{}", cal.display()));
        let nested = std::path::PathBuf::from(format!("file:FILE:{}", cal.display()));
        assert_eq!(local_ffmpeg_path(&prefixed), cal.as_path());
        assert_eq!(local_ffmpeg_path(&nested), cal.as_path());
        assert!(paths_collide(local_ffmpeg_path(&prefixed), &cal));
        assert!(paths_collide(local_ffmpeg_path(&nested), &cal));

        let variants = local_ffmpeg_path_variants(std::path::Path::new("file:file:clip.mp4"));
        assert_eq!(
            variants,
            vec![
                std::path::Path::new("file:file:clip.mp4"),
                std::path::Path::new("file:clip.mp4"),
                std::path::Path::new("clip.mp4"),
            ]
        );

        let file_uri = std::path::PathBuf::from(format!("file://{}", cal.display()));
        assert_eq!(local_ffmpeg_path(&file_uri), cal.as_path());
        assert!(paths_collide(local_ffmpeg_path(&file_uri), &cal));

        let localhost_uri = std::path::PathBuf::from(format!("file://localhost{}", cal.display()));
        assert_eq!(local_ffmpeg_path(&localhost_uri), cal.as_path());
        assert!(paths_collide(local_ffmpeg_path(&localhost_uri), &cal));

        assert_eq!(
            local_ffmpeg_path(std::path::Path::new("file:///C:/dir/mic.wav")),
            std::path::Path::new("C:/dir/mic.wav")
        );
        assert_eq!(
            local_ffmpeg_path(std::path::Path::new("file://localhost/C:/dir/mic.wav")),
            std::path::Path::new("C:/dir/mic.wav")
        );
    }

    #[test]
    fn validate_audio_source_path_allows_safe_inputs_and_rejects_compound_protocols() {
        for ok in [
            "mic.wav",
            "/tmp/12:30/mic.wav",
            "C:\\audio\\mic.wav",
            "file:/tmp/mic.wav",
            "file:///tmp/mic.wav",
            "FILE://localhost/tmp/mic.wav",
            "pipe:",
            "pipe:0",
            "PIPE:3",
            "rtsp://user:pass@127.0.0.1:8554/audio",
            "rtsps://127.0.0.1:8322/audio",
            "srt://127.0.0.1:9000?mode=caller",
            "rtmp://127.0.0.1/live/stream",
            "rtmps://127.0.0.1/live/stream",
            "http://127.0.0.1:8080/audio.aac",
            "https://example.com/audio.aac?token=secret",
            "udp://127.0.0.1:5000",
            "tcp://127.0.0.1:5000",
            "rtp://127.0.0.1:5004",
        ] {
            assert!(
                validate_audio_source_path(std::path::Path::new(ok)).is_ok(),
                "expected allowed audio source path: {ok}"
            );
        }

        for bad in [
            "",
            "   ",
            "bad\0path.wav",
            "concat:/tmp/a.wav|/tmp/b.wav",
            "CONCAT:/tmp/a.wav|/tmp/b.wav",
            "file:concat:/tmp/a.wav|/tmp/b.wav",
            "concatf:/tmp/list.txt",
            "subfile:/tmp/a.wav",
            "subfile,,start,0,end,100,,:/tmp/a.wav",
            "crypto:https://user:secret@example.com/a.wav",
            "cache:/tmp/a.wav",
            "data:audio/wav;base64,UklGRg==",
            "tee:/tmp/a.wav",
            "pipe:concat:/tmp/a.wav",
            "file:",
        ] {
            assert!(
                validate_audio_source_path(std::path::Path::new(bad)).is_err(),
                "expected rejected audio source path: {bad}"
            );
        }
    }

    #[test]
    fn local_ffmpeg_destination_rejects_protocol_prefixes_and_allows_plain_paths() {
        for bad in [
            "file:cal.json",
            "FILE:cal.json",
            "file:file:cal.json",
            "file:///tmp/cal.json",
            "FILE:///tmp/cal.json",
            "tee:cal.json",
            "tee:///tmp/cal.json",
            "TEE:///tmp/cal.json",
            "tee:[f=mp4]cal.json|rtmp://example.com/live/key",
            "pipe:1",
            "subfile,,start,0,end,100,,:cal.json",
        ] {
            assert!(
                has_ffmpeg_protocol_prefix(bad),
                "expected protocol prefix for {bad}"
            );
            assert!(
                validate_local_ffmpeg_destination(std::path::Path::new(bad)).is_err(),
                "expected local destination rejection for {bad}"
            );
            #[cfg(feature = "ffmpeg")]
            assert!(
                !is_network_destination(std::path::Path::new(bad)),
                "protocol-prefixed local path {bad} must not be treated as a network URL"
            );
        }

        assert!(
            validate_local_ffmpeg_destination(std::path::Path::new("bad\0path.mp4")).is_err(),
            "embedded NUL must be rejected"
        );

        for good in [
            "out.mp4",
            "/tmp/12:30/out.mp4",
            "./12:30.mp4",
            "C:\\videos\\match.mp4",
            "C:/videos/match.mp4",
            // Multi-byte UTF-8 characters straddling byte indices 5 and 8 must never panic.
            "1234567é.mp4",
            "1234é.mp4",
            "ééé.mp4",
        ] {
            let p = std::path::Path::new(good);
            assert!(
                !has_ffmpeg_protocol_prefix(good),
                "unexpected protocol prefix for {good}"
            );
            assert_eq!(local_ffmpeg_path(p), p);
            assert_eq!(local_ffmpeg_path_variants(p), vec![p]);
            assert!(
                validate_local_ffmpeg_destination(p).is_ok(),
                "expected plain local path {good} to be allowed"
            );
            #[cfg(feature = "ffmpeg")]
            assert!(
                !is_network_destination(p),
                "plain UTF-8 local path {good} must not be treated as a network URL"
            );
        }

        #[cfg(feature = "ffmpeg")]
        for net in [
            "rtmp://a.rtmp.youtube.com/live2/key",
            "RTMPS://example.com/app/key",
            "srt://127.0.0.1:9000",
            "rtsp://127.0.0.1:8554/stream",
            "rtsps://127.0.0.1:8322/stream",
            "udp://127.0.0.1:5000",
            "tcp://127.0.0.1:5000",
            "rtp://127.0.0.1:5004",
            "http://example.com/ingest",
            "https://example.com/ingest",
        ] {
            assert!(
                is_network_destination(std::path::Path::new(net)),
                "expected network URL for {net}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn output_transaction_backs_up_symlink_targets_and_rejects_backup_permission_denied() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let dir = tempfile::tempdir().unwrap();

        // 1. Existing hard-linked symlink target survives byte-for-byte on rollback,
        // keeps the symlink intact, and never truncates the sibling hard link.
        let target = dir.path().join("real_events.jsonl");
        let sibling_hardlink = dir.path().join("sibling_events.jsonl");
        let link = dir.path().join("events_link.jsonl");
        std::fs::write(&target, b"{\"kind\":\"original\"}\n").unwrap();
        std::fs::hard_link(&target, &sibling_hardlink).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let orig_ino = std::fs::metadata(&target).unwrap().ino();

        let tx = OutputOpenTransaction::begin(&[&link]).unwrap();
        std::fs::write(&link, b"truncated").unwrap();
        // Even while the transaction is open, the sibling hard link must remain intact.
        assert_eq!(
            std::fs::read(&sibling_hardlink).unwrap(),
            b"{\"kind\":\"original\"}\n"
        );
        tx.rollback();

        assert!(link.is_symlink(), "symlink must remain a symlink");
        assert_eq!(
            std::fs::read(&target).unwrap(),
            b"{\"kind\":\"original\"}\n"
        );
        assert_eq!(std::fs::read(&link).unwrap(), b"{\"kind\":\"original\"}\n");
        assert_eq!(
            std::fs::read(&sibling_hardlink).unwrap(),
            b"{\"kind\":\"original\"}\n"
        );
        assert_eq!(
            std::fs::metadata(&target).unwrap().ino(),
            orig_ino,
            "rollback must restore the original inode shared with the hard link"
        );
        assert_eq!(
            std::fs::metadata(&sibling_hardlink).unwrap().ino(),
            orig_ino
        );

        // 2. Writable file inside a read-only parent directory cannot be backed up:
        // transaction must fail without truncating the file (when enforced by OS permissions).
        let ro_dir = dir.path().join("ro_dir");
        std::fs::create_dir(&ro_dir).unwrap();
        let existing = ro_dir.join("existing.mp4");
        std::fs::write(&existing, b"precious-export").unwrap();
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();

        let probe = ro_dir.join(".perm_check");
        let can_write_dir = std::fs::File::create(&probe).is_ok();
        if can_write_dir {
            let _ = std::fs::remove_file(&probe);
        } else {
            let err = OutputOpenTransaction::begin(&[&existing])
                .err()
                .expect("backup PermissionDenied must fail transaction");
            assert!(
                err.contains("cannot stage output backup"),
                "unexpected backup error: {err}"
            );
            assert_eq!(std::fs::read(&existing).unwrap(), b"precious-export");
        }
        let _ = std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755));
    }

    #[cfg(all(feature = "ffmpeg", unix))]
    #[test]
    fn paths_collide_never_blocks_on_named_pipe() {
        let dir = tempfile::tempdir().unwrap();
        let regular = dir.path().join("existing.mp4");
        let fifo = dir.path().join("model.labels");
        std::fs::write(&regular, b"video").unwrap();
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("mkfifo should run on Unix");
        assert!(status.success(), "mkfifo failed");

        assert!(!paths_collide(&regular, &fifo));
        assert!(!paths_collide(&fifo, &regular));
        assert!(paths_collide(&fifo, &fifo));
    }

    #[test]
    fn audio_mute_control_shares_independent_atomic_flags() {
        let mute = AudioMuteControl::default();
        assert!(!mute.is_local_muted());
        assert!(!mute.is_live_muted());

        let handle = mute.clone();
        handle.set_live_muted(true);
        assert!(!mute.is_local_muted());
        assert!(mute.is_live_muted());

        mute.set_local_muted(true);
        assert!(handle.is_local_muted());
        assert!(handle.is_live_muted());

        handle.set_live_muted(false);
        assert!(mute.is_local_muted());
        assert!(!mute.is_live_muted());

        let preset = AudioMuteControl::new(true, false);
        assert!(preset.is_local_muted());
        assert!(!preset.is_live_muted());
    }

    #[test]
    fn audio_delay_sync_validates_parses_and_resolves() {
        assert_eq!(
            "auto".parse::<AudioDelaySync>().unwrap(),
            AudioDelaySync::Auto
        );
        assert_eq!(
            "AUTO".parse::<AudioDelaySync>().unwrap(),
            AudioDelaySync::Auto
        );
        assert_eq!(
            "250".parse::<AudioDelaySync>().unwrap(),
            AudioDelaySync::ManualMs(250.0)
        );
        assert_eq!(
            "-125.5".parse::<AudioDelaySync>().unwrap(),
            AudioDelaySync::ManualMs(-125.5)
        );
        for bad in ["", "nan", "NaN", "inf", "-inf", "60001", "-60001", "fast"] {
            assert!(
                bad.parse::<AudioDelaySync>().is_err(),
                "expected err for {bad:?}"
            );
        }

        // Auto: co-clocked preserves capture PTS (0 extra shift); wall-clock shifts by pipeline_delay_ms.
        assert_eq!(
            AudioDelaySync::Auto
                .resolved_offset_ms(1500.0, true)
                .unwrap(),
            0.0
        );
        assert_eq!(
            AudioDelaySync::Auto
                .resolved_offset_ms(1500.0, false)
                .unwrap(),
            1500.0
        );
        assert_eq!(
            AudioDelaySync::Auto
                .resolved_offset_ms(-10.0, false)
                .unwrap(),
            0.0
        );
        assert_eq!(
            AudioDelaySync::Auto
                .resolved_offset_ms(f64::NAN, false)
                .unwrap(),
            0.0
        );

        // Manual overrides both co-clocked and wall-clock sources.
        assert_eq!(
            AudioDelaySync::ManualMs(-200.0)
                .resolved_offset_ms(1500.0, true)
                .unwrap(),
            -200.0
        );
        assert_eq!(
            AudioDelaySync::ManualMs(350.0)
                .resolved_offset_ms(1500.0, false)
                .unwrap(),
            350.0
        );
        assert!(AudioDelaySync::ManualMs(f64::INFINITY).validate().is_err());
    }

    #[test]
    fn commentary_config_defaults_and_validation() {
        let cfg = CommentaryConfig::new("commentary.wav");
        assert_eq!(cfg.source, PathBuf::from("commentary.wav"));
        assert_eq!(cfg.gain_db, 0.0);
        assert_eq!(cfg.ducking_db, -10.0);
        assert_eq!(cfg.delay, AudioDelaySync::Auto);
        assert!(cfg.validate().is_ok());

        for bad_source in ["", "   ", "bad\0path.wav"] {
            assert!(CommentaryConfig::new(bad_source).validate().is_err());
        }
        for bad_gain in [-24.1, 24.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut c = CommentaryConfig::new("c.wav");
            c.gain_db = bad_gain;
            assert!(c.validate().is_err(), "gain {bad_gain} should fail");
        }
        for bad_duck in [-24.1, 0.1, 6.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut c = CommentaryConfig::new("c.wav");
            c.ducking_db = bad_duck;
            assert!(c.validate().is_err(), "ducking {bad_duck} should fail");
        }
        let mut c = CommentaryConfig::new("c.wav");
        c.delay = AudioDelaySync::ManualMs(70_000.0);
        assert!(c.validate().is_err());
    }
}
