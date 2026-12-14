//! Output configuration for the encoding pipeline.
//!
//! These types describe codec, quality, format, and audio choices for
//! encoded video output. Encoder backends in this crate map these to
//! their native parameters (NVENC CQ values, x264 CRF, etc.).

use std::fmt;
use std::str::FromStr;

#[cfg(feature = "ffmpeg")]
pub(crate) fn is_network_destination(path: &std::path::Path) -> bool {
    path.to_str()
        .is_some_and(|value| value.contains("://") && !value.starts_with("file://"))
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn is_rtmp_destination(path: &std::path::Path) -> bool {
    path.to_str()
        .is_some_and(|value| value.starts_with("rtmp://") || value.starts_with("rtmps://"))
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
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AudioMode {
    /// Copy audio from an input stream without re-encoding.
    /// The index refers to the input position (0 = first/left, 1 = second/right).
    CopyFrom(usize),
    /// No audio track in the output.
    Disabled,
}

impl Default for AudioMode {
    fn default() -> Self {
        Self::CopyFrom(0)
    }
}

/// Whether two local filesystem paths refer to the same file (existing or to-be-created).
#[cfg(feature = "ffmpeg")]
pub fn paths_collide(first: &std::path::Path, second: &std::path::Path) -> bool {
    if first == second || same_file::is_same_file(first, second).unwrap_or(false) {
        return true;
    }
    fn resolved_parent(path: &std::path::Path) -> Option<std::path::PathBuf> {
        std::path::absolute(path)
            .ok()?
            .parent()?
            .canonicalize()
            .ok()
    }
    first.file_name() == second.file_name()
        && resolved_parent(first).is_some_and(|dir| Some(dir) == resolved_parent(second))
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
    path: std::path::PathBuf,
    backup: Option<std::path::PathBuf>,
    existed_before: bool,
}

/// Transactional guard for opening one or more local output files without
/// truncating or losing pre-existing files if any sibling open fails.
///
/// Validates all destinations and checks writability without truncation before
/// moving any pre-existing regular files aside into same-directory backups.
/// Call [`Self::commit`] once all outputs have opened cleanly to delete the
/// backups before encoding begins, or drop/call [`Self::rollback`] after
/// closing all opened output handles to restore every pre-existing file
/// byte-for-byte and remove any partial newly created files.
pub struct OutputOpenTransaction {
    entries: Vec<StagedDestination>,
    committed: bool,
}

impl OutputOpenTransaction {
    /// Validate writability of every local path without truncating existing files,
    /// then stage same-directory backups for pre-existing regular files.
    pub fn begin(paths: &[&std::path::Path]) -> Result<Self, String> {
        use std::fs::{self, OpenOptions};
        use std::io::ErrorKind;
        use std::path::Path;
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT_NONCE: AtomicU64 = AtomicU64::new(1);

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

        // Phase 2: atomically stash same-directory backups for pre-existing regular files.
        let mut tx = Self {
            entries: Vec::with_capacity(unique.len()),
            committed: false,
        };
        let pid = std::process::id();
        for &path in &unique {
            let meta = fs::symlink_metadata(path);
            let is_regular = meta.as_ref().is_ok_and(|m| m.file_type().is_file());
            if is_regular {
                let parent = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("output");
                let backup = loop {
                    let seq = NEXT_NONCE.fetch_add(1, Ordering::Relaxed);
                    let candidate = parent.join(format!(".{name}.reco-bak-{pid}-{seq}"));
                    if !candidate.exists() {
                        break candidate;
                    }
                };
                match fs::rename(path, &backup) {
                    Ok(()) => tx.entries.push(StagedDestination {
                        path: path.to_path_buf(),
                        backup: Some(backup),
                        existed_before: true,
                    }),
                    // Writable existing file inside a read-only parent directory on Unix:
                    // cannot create a sibling backup, so proceed without staging this entry.
                    Err(e) if e.kind() == ErrorKind::PermissionDenied => {
                        tx.entries.push(StagedDestination {
                            path: path.to_path_buf(),
                            backup: None,
                            existed_before: true,
                        });
                    }
                    Err(e) => {
                        tx.rollback();
                        return Err(format!(
                            "cannot stage output backup ({}): {e}",
                            path.display()
                        ));
                    }
                }
            } else {
                tx.entries.push(StagedDestination {
                    path: path.to_path_buf(),
                    backup: None,
                    existed_before: path.exists(),
                });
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
                let _ = std::fs::remove_file(&entry.path);
                if let Err(e) = std::fs::rename(&backup, &entry.path) {
                    log::warn!(
                        "failed to restore previous output {} from {}: {e}",
                        entry.path.display(),
                        backup.display()
                    );
                }
            } else if !entry.existed_before {
                let _ = std::fs::remove_file(&entry.path);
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
