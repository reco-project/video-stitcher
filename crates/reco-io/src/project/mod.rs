//! Portable multi-segment and multi-period project manifest, validation, and chapter grouping.
//!
//! A [`Project`] ties together one or more ordered [`Period`]s (continuous camera
//! takes such as match halves or tournament games), each owning its per-camera
//! chapter chains (or stacked replay video), optional per-period calibration and
//! temporal sync overrides, audio selection, and optional keep-range [`PeriodClip`]s.
//!
//! The data model, path normalization, validation, and filename/timestamp grouper
//! compile unconditionally (including under `--no-default-features`, with zero
//! `wgpu` or FFmpeg dependency). Container metadata probing for chapter timing is
//! available behind the `ffmpeg` feature.

pub mod group;
#[cfg(feature = "ffmpeg")]
pub mod run;

#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use reco_core::calibration::{CalibrationError, FrameSync, MAX_SYNC_DRIFT_PPM};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::calibration_archive::write_file_atomic;
use crate::output::{AudioMode, has_ffmpeg_protocol_prefix};
use crate::source::{FileInput, SourceSpec, SourceSpecError};
use crate::window::{ProcessingWindow, ProcessingWindowError};

/// Current [`Project`] manifest schema version.
pub const PROJECT_SCHEMA_VERSION: u32 = 1;

/// Conventional filename for a project manifest stored alongside media.
pub const DEFAULT_PROJECT_FILENAME: &str = "reco-project.json";

/// Maximum accepted project manifest size in bytes (1 MiB, matching calibration files).
const MAX_PROJECT_FILE_SIZE: u64 = 1_048_576;

/// Symmetric frame bound matching `reco_core::calibration::Calibration`.
const MAX_SYNC_OFFSET_FRAMES: i64 = 100_000;

/// Maximum UTF-8 byte length for period identifiers and group slugs.
const MAX_IDENTIFIER_BYTES: usize = 128;

/// Maximum UTF-8 byte length for display titles and labels.
const MAX_TEXT_BYTES: usize = 256;

/// Maximum UTF-8 byte length for manifest file paths (matching POSIX `PATH_MAX`).
const MAX_PATH_BYTES: usize = 4096;

fn default_schema_version() -> u32 {
    PROJECT_SCHEMA_VERSION
}

/// Validation and resolution errors for [`Project`] documents.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum ProjectError {
    /// Manifest declares an unsupported schema version.
    #[error(
        "unsupported project schema version {found}; this reco requires version {PROJECT_SCHEMA_VERSION}"
    )]
    UnsupportedSchemaVersion {
        /// Declared document version.
        found: u32,
    },
    /// Project has no periods.
    #[error("project must contain at least one period")]
    NoPeriods,
    /// Two periods share the same [`Period::id`].
    #[error("duplicate period id '{id}'")]
    DuplicatePeriodId {
        /// Repeated period identifier.
        id: String,
    },
    /// A period `id` or `group` slug is empty or contains disallowed characters.
    #[error("invalid {field} '{value}': expected nonempty ASCII [A-Za-z0-9_-]+")]
    InvalidIdentifier {
        /// Field name (`"period.id"` or `"period.group"`).
        field: &'static str,
        /// Rejected identifier value.
        value: String,
    },
    /// A display text field (`title`, `label`) is empty/whitespace or has control bytes.
    #[error("invalid {field}: must be nonempty and contain no ASCII control characters")]
    InvalidText {
        /// Dotted field path.
        field: String,
    },
    /// A stored manifest path is empty, contains control bytes, uses an FFmpeg protocol
    /// prefix, or uses an ambiguous drive-relative Windows path.
    #[error("invalid path in {field}: {reason}")]
    InvalidPath {
        /// Dotted field path.
        field: String,
        /// Human-readable reason.
        reason: String,
    },
    /// A manifest path is absolute for another operating system (e.g. `C:/...` on Unix).
    #[error("path '{path}' in {field} uses an absolute path from another operating system")]
    ForeignAbsolutePath {
        /// Dotted field path.
        field: String,
        /// Offending stored path string.
        path: String,
    },
    /// Period media source failed structural validation.
    #[error("period '{period_id}' source is invalid: {reason}")]
    InvalidSource {
        /// Owning period identifier.
        period_id: String,
        /// Human-readable reason.
        reason: String,
    },
    /// Period temporal sync override is invalid or incompatible with the period's source.
    #[error("period '{period_id}' sync is invalid: {reason}")]
    InvalidSync {
        /// Owning period identifier.
        period_id: String,
        /// Human-readable reason.
        reason: String,
    },
    /// Period audio camera selection is out of range for the period's source.
    #[error("period '{period_id}' audio selection is invalid: {reason}")]
    InvalidAudio {
        /// Owning period identifier.
        period_id: String,
        /// Human-readable reason.
        reason: String,
    },
    /// A period clip window failed validation.
    #[error("period '{period_id}' clip[{clip_index}] is invalid: {source}")]
    InvalidClip {
        /// Owning period identifier.
        period_id: String,
        /// Zero-based clip index.
        clip_index: usize,
        /// Underlying processing-window validation error.
        #[source]
        source: ProcessingWindowError,
    },
    /// Requested period index or identifier was not found.
    #[error("period '{selector}' not found in project")]
    PeriodNotFound {
        /// Missing period id or index description.
        selector: String,
    },
}

/// Errors from reading or writing a [`Project`] manifest file.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ProjectIoError {
    /// Filesystem I/O error reading, writing, or atomically renaming the manifest.
    #[error("project manifest I/O error for '{path}': {source}")]
    Io {
        /// Target path.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// Manifest file exceeded the maximum allowed size.
    #[error("project manifest '{path}' is too large ({size} bytes, max {max})")]
    TooLarge {
        /// Offending manifest path.
        path: String,
        /// Actual byte count read before aborting.
        size: u64,
        /// Maximum allowed size.
        max: u64,
    },
    /// JSON parsing error.
    #[error("invalid project manifest JSON: {0}")]
    Parse(#[from] serde_json::Error),
    /// Manifest failed structural validation.
    #[error(transparent)]
    Invalid(#[from] ProjectError),
}

/// Canonical, serializable multi-segment and multi-period project manifest.
///
/// Stored paths should be relative to the manifest's parent directory using `/`
/// separators so project folders remain portable across Linux, macOS, and Windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Project {
    /// Document schema version (validated against [`PROJECT_SCHEMA_VERSION`]).
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Optional human-readable project title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Optional default calibration JSON path shared by periods that do not
    /// specify [`Period::calibration`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<String>,
    /// Ordered continuous recording periods in this project (must be non-empty).
    pub periods: Vec<Period>,
}

/// One continuous camera recording period (e.g. one match half or one game take).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Period {
    /// Unique ASCII slug (`[A-Za-z0-9_-]+`) identifying this period within the project.
    pub id: String,
    /// Optional human-readable display label (e.g. `"1st Half"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Optional logical group slug (`[A-Za-z0-9_-]+`, e.g. `"game-1"`) linking
    /// related periods such as halves of the same tournament match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Media source for this period (per-camera chapter lists or a stacked video).
    pub source: PeriodSource,
    /// Optional per-period calibration JSON path overriding [`Project::calibration`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<String>,
    /// Optional per-period stereo synchronization overriding the calibration's sync fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync: Option<PeriodSync>,
    /// Optional audio selection (`None` defaults to camera 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<PeriodAudio>,
    /// Optional ordered keep-ranges within this period (trim, stoppage removal, or highlights).
    /// Empty means the full period `[0.0, end)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clips: Vec<PeriodClip>,
}

/// Media inputs belonging to one [`Period`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum PeriodSource {
    /// One or more cameras, each represented as an ordered list of chapter paths.
    Cameras {
        /// Per-camera ordered chapter paths in calibration projection order.
        cameras: Vec<Vec<String>>,
    },
    /// A single frame-packed stacked video file carrying `camera_count` tiles in `rows x cols`.
    Stacked {
        /// Path to the frame-packed video file.
        path: String,
        /// Number of tile rows.
        rows: u32,
        /// Number of tile columns.
        cols: u32,
        /// Logical camera count (`1..=rows * cols`, row-major order).
        camera_count: usize,
    },
}

impl PeriodSource {
    /// Number of logical cameras represented by this source.
    pub fn camera_count(&self) -> usize {
        match self {
            Self::Cameras { cameras } => cameras.len(),
            Self::Stacked { camera_count, .. } => *camera_count,
        }
    }
}

/// Per-period stereo frame synchronization override.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeriodSync {
    /// Initial stereo frame offset (positive skips right camera leading frames).
    pub offset: i64,
    /// Relative inter-camera clock drift in ppm (camera 1 relative to camera 0).
    #[serde(default)]
    pub drift_ppm: f64,
}

impl PeriodSync {
    /// Construct a constant-offset sync override with zero clock drift.
    pub const fn with_offset(offset: i64) -> Self {
        Self {
            offset,
            drift_ppm: 0.0,
        }
    }

    /// Convert to a validated [`FrameSync`], enforcing the same bounds as `Calibration`.
    pub fn to_frame_sync(self) -> Result<FrameSync, CalibrationError> {
        if !(-MAX_SYNC_OFFSET_FRAMES..=MAX_SYNC_OFFSET_FRAMES).contains(&self.offset) {
            return Err(CalibrationError::SyncOffsetOutOfRange {
                value: self.offset,
                min: -MAX_SYNC_OFFSET_FRAMES,
                max: MAX_SYNC_OFFSET_FRAMES,
            });
        }
        FrameSync::new(self.offset, self.drift_ppm)
    }
}

/// Audio source selection for a [`Period`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum PeriodAudio {
    /// Copy audio from the zero-based camera stream index in this period.
    Camera {
        /// Zero-based camera index.
        index: usize,
    },
    /// Route primary audio from an external audio file (resolved relative to the manifest directory).
    External {
        /// Path to the external audio file.
        path: PathBuf,
    },
    /// Disable audio output for this period.
    ///
    /// Empty struct variant (rather than unit variant) so serde's
    /// `deny_unknown_fields` rejects stray keys on `{"type": "none", ...}`.
    None {},
}

impl PeriodAudio {
    /// Convert to runtime [`AudioMode`].
    pub fn to_audio_mode(&self) -> AudioMode {
        match self {
            Self::Camera { index } => AudioMode::CopyFrom(*index),
            Self::External { path } => AudioMode::External(path.clone()),
            Self::None {} => AudioMode::Disabled,
        }
    }
}

/// One half-open keep-range `[start_secs, end_secs)` on a period's aligned timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeriodClip {
    /// Inclusive start time in seconds (`>= 0.0`).
    pub start_secs: f64,
    /// Optional exclusive end time in seconds (`> start_secs`). `None` runs to period end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_secs: Option<f64>,
    /// Optional human-readable label (e.g. `"Kickoff"`, `"Goal 1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// One validated clip window inside a [`ResolvedPeriod`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedClip {
    /// Validated source timeline range `[start, end)`.
    pub window: ProcessingWindow,
    /// Optional display or chapter label.
    pub label: Option<String>,
}

/// Subset of periods to resolve or execute from a [`Project`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ProjectSelection {
    /// All periods in manifest order.
    #[default]
    All,
    /// Explicit ordered list of unique [`Period::id`] values.
    Periods(Vec<String>),
    /// All periods belonging to a logical [`Period::group`] slug, in manifest order.
    Group(String),
}

/// Derive a portable capture-package manifest path alongside a stacked replay file
/// (e.g. `match_raw.mkv` -> `match_raw.reco-project.json`).
pub fn capture_package_manifest_path(replay_path: &Path) -> PathBuf {
    let normalized = crate::output::local_ffmpeg_path(replay_path);
    let stem = normalized
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("replay");
    let filename = format!("{stem}.{DEFAULT_PROJECT_FILENAME}");
    match normalized.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(filename),
        _ => PathBuf::from(filename),
    }
}

/// A validated [`Period`] with paths resolved against a project base directory
/// and converted into runtime `reco-io` primitives.
#[derive(Debug, Clone)]
pub struct ResolvedPeriod {
    /// Unique period identifier.
    pub id: String,
    /// Optional display label.
    pub label: Option<String>,
    /// Optional logical group identifier.
    pub group: Option<String>,
    /// Resolved media source specification ready to open or pass to `run_stitch_job`.
    /// Any per-period stereo sync override is embedded in `SourceSpec::Files { sync, .. }`.
    pub source: SourceSpec,
    /// Resolved calibration path (period override if present, else project default).
    pub calibration: Option<PathBuf>,
    /// Effective audio selection for this period (`AudioMode::CopyFrom(0)` when unspecified).
    pub audio: AudioMode,
    /// Ordered keep-ranges to process (empty `Period::clips` resolves to `[ProcessingWindow::full()]`).
    pub clips: Vec<ResolvedClip>,
}

impl ResolvedPeriod {
    /// Per-period stereo frame sync override embedded in [`Self::source`], if any.
    pub fn sync(&self) -> Option<FrameSync> {
        match &self.source {
            SourceSpec::Files { sync, .. } => *sync,
            _ => None,
        }
    }
}

impl Project {
    /// Construct a new project manifest at [`PROJECT_SCHEMA_VERSION`].
    pub fn new(periods: Vec<Period>) -> Self {
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            title: None,
            calibration: None,
            periods,
        }
    }

    /// Construct a validated portable capture-package manifest for a stacked replay
    /// recording so live captures reopen directly in offline post-processing.
    pub fn for_stacked_replay(
        manifest_dir: &Path,
        replay_path: &Path,
        calibration_path: Option<&Path>,
        rows: u32,
        cols: u32,
        camera_count: usize,
        title: Option<String>,
    ) -> Result<Self, ProjectError> {
        let replay_rel =
            portable_relative_path(manifest_dir, crate::output::local_ffmpeg_path(replay_path))?;
        let calibration = calibration_path
            .map(|cal| portable_relative_path(manifest_dir, crate::output::local_ffmpeg_path(cal)))
            .transpose()?;
        let project = Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            title,
            calibration,
            periods: vec![Period {
                id: "capture".into(),
                label: Some("Live Capture".into()),
                group: None,
                source: PeriodSource::Stacked {
                    path: replay_rel,
                    rows,
                    cols,
                    camera_count,
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::None {}),
                clips: Vec::new(),
            }],
        };
        project.validate()?;
        Ok(project)
    }

    /// Parse and validate a project manifest from a JSON string.
    pub fn from_json(json: &str) -> Result<Self, ProjectIoError> {
        #[derive(Deserialize)]
        struct SchemaHeader {
            #[serde(default)]
            schema_version: Option<u32>,
        }
        let header: SchemaHeader = serde_json::from_str(json)?;
        if let Some(found) = header.schema_version
            && found != PROJECT_SCHEMA_VERSION
        {
            return Err(ProjectIoError::Invalid(
                ProjectError::UnsupportedSchemaVersion { found },
            ));
        }
        let project: Self = serde_json::from_str(json)?;
        project.validate()?;
        Ok(project)
    }

    /// Read, parse, and validate a project manifest from disk (bounded at 1 MiB).
    pub fn from_file(path: &Path) -> Result<Self, ProjectIoError> {
        let io_err = |source| ProjectIoError::Io {
            path: path.display().to_string(),
            source,
        };
        let file = std::fs::File::open(path).map_err(io_err)?;
        let mut json = String::new();
        file.take(MAX_PROJECT_FILE_SIZE + 1)
            .read_to_string(&mut json)
            .map_err(io_err)?;
        if json.len() as u64 > MAX_PROJECT_FILE_SIZE {
            return Err(ProjectIoError::TooLarge {
                path: path.display().to_string(),
                size: json.len() as u64,
                max: MAX_PROJECT_FILE_SIZE,
            });
        }
        Self::from_json(&json)
    }

    /// Serialize this project to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("Project is always serializable")
    }

    /// Validate and atomically write this project manifest to `path`.
    pub fn save(&self, path: &Path) -> Result<(), ProjectIoError> {
        self.validate()?;
        let json = self.to_json_pretty();
        if json.len() as u64 > MAX_PROJECT_FILE_SIZE {
            return Err(ProjectIoError::TooLarge {
                path: path.display().to_string(),
                size: json.len() as u64,
                max: MAX_PROJECT_FILE_SIZE,
            });
        }
        write_file_atomic(path, json.as_bytes()).map_err(|source| ProjectIoError::Io {
            path: path.display().to_string(),
            source,
        })
    }

    /// Validate schema version, identifiers, paths, sources, sync overrides, audio, and clips.
    pub fn validate(&self) -> Result<(), ProjectError> {
        if self.schema_version != PROJECT_SCHEMA_VERSION {
            return Err(ProjectError::UnsupportedSchemaVersion {
                found: self.schema_version,
            });
        }
        if let Some(title) = self.title.as_deref() {
            validate_text("title", title)?;
        }
        if let Some(cal) = self.calibration.as_deref() {
            validate_manifest_path("calibration", cal)?;
        }
        if self.periods.is_empty() {
            return Err(ProjectError::NoPeriods);
        }

        let mut seen_ids = HashSet::with_capacity(self.periods.len());
        for period in &self.periods {
            validate_identifier("period.id", &period.id)?;
            if !seen_ids.insert(period.id.as_str()) {
                return Err(ProjectError::DuplicatePeriodId {
                    id: period.id.clone(),
                });
            }
            if let Some(label) = period.label.as_deref() {
                validate_text(&format!("periods[{}].label", period.id), label)?;
            }
            if let Some(group) = period.group.as_deref() {
                validate_identifier("period.group", group)?;
            }
            validate_period_source(&period.id, &period.source)?;
            if let Some(cal) = period.calibration.as_deref() {
                validate_manifest_path(&format!("periods[{}].calibration", period.id), cal)?;
            }
            if let Some(sync) = period.sync {
                validate_period_sync(&period.id, &period.source, sync)?;
            }
            if let Some(audio) = period.audio.as_ref() {
                validate_period_audio(&period.id, &period.source, audio)?;
            }
            for (clip_index, clip) in period.clips.iter().enumerate() {
                ProcessingWindow::new(clip.start_secs, clip.end_secs).map_err(|source| {
                    ProjectError::InvalidClip {
                        period_id: period.id.clone(),
                        clip_index,
                        source,
                    }
                })?;
                if let Some(label) = clip.label.as_deref() {
                    validate_text(
                        &format!("periods[{}].clips[{clip_index}].label", period.id),
                        label,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Look up a period by its unique [`Period::id`].
    pub fn period_by_id(&self, id: &str) -> Option<&Period> {
        self.periods.iter().find(|p| p.id == id)
    }

    /// Return all periods belonging to logical `group`, in manifest order.
    pub fn periods_in_group<'a>(&'a self, group: &'a str) -> Vec<&'a Period> {
        self.periods
            .iter()
            .filter(|p| p.group.as_deref() == Some(group))
            .collect()
    }

    /// Resolve a single period by `id` against `base_dir` (usually the manifest's parent directory).
    pub fn resolve_period_by_id(
        &self,
        id: &str,
        base_dir: &Path,
    ) -> Result<ResolvedPeriod, ProjectError> {
        self.validate()?;
        let period = self
            .period_by_id(id)
            .ok_or_else(|| ProjectError::PeriodNotFound {
                selector: id.to_owned(),
            })?;
        self.resolve_validated_period(period, base_dir)
    }

    /// Resolve all periods in manifest order against `base_dir`.
    pub fn resolve_all(&self, base_dir: &Path) -> Result<Vec<ResolvedPeriod>, ProjectError> {
        self.validate()?;
        self.periods
            .iter()
            .map(|period| self.resolve_validated_period(period, base_dir))
            .collect()
    }

    /// Resolve the subset of periods chosen by `selection` against `base_dir`.
    pub fn resolve_selection(
        &self,
        base_dir: &Path,
        selection: &ProjectSelection,
    ) -> Result<Vec<ResolvedPeriod>, ProjectError> {
        self.validate()?;
        match selection {
            ProjectSelection::All => self
                .periods
                .iter()
                .map(|period| self.resolve_validated_period(period, base_dir))
                .collect(),
            ProjectSelection::Periods(ids) => {
                if ids.is_empty() {
                    return Err(ProjectError::NoPeriods);
                }
                let mut seen = HashSet::with_capacity(ids.len());
                let mut resolved = Vec::with_capacity(ids.len());
                for id in ids {
                    validate_identifier("period.id", id)?;
                    if !seen.insert(id.as_str()) {
                        return Err(ProjectError::DuplicatePeriodId { id: id.clone() });
                    }
                    let period =
                        self.period_by_id(id)
                            .ok_or_else(|| ProjectError::PeriodNotFound {
                                selector: id.clone(),
                            })?;
                    resolved.push(self.resolve_validated_period(period, base_dir)?);
                }
                Ok(resolved)
            }
            ProjectSelection::Group(group) => {
                validate_identifier("period.group", group)?;
                let matched = self.periods_in_group(group);
                if matched.is_empty() {
                    return Err(ProjectError::PeriodNotFound {
                        selector: format!("group:{group}"),
                    });
                }
                matched
                    .into_iter()
                    .map(|period| self.resolve_validated_period(period, base_dir))
                    .collect()
            }
        }
    }

    fn resolve_validated_period(
        &self,
        period: &Period,
        base_dir: &Path,
    ) -> Result<ResolvedPeriod, ProjectError> {
        let sync = match period.sync {
            Some(sync) => Some(
                sync.to_frame_sync()
                    .map_err(|err| ProjectError::InvalidSync {
                        period_id: period.id.clone(),
                        reason: err.to_string(),
                    })?,
            ),
            None => None,
        };

        let mut source = match &period.source {
            PeriodSource::Cameras { cameras } => {
                let mut inputs = Vec::with_capacity(cameras.len());
                for (cam_idx, chapters) in cameras.iter().enumerate() {
                    let mut paths = Vec::with_capacity(chapters.len());
                    for (ch_idx, raw) in chapters.iter().enumerate() {
                        let field =
                            format!("periods[{}].source.cameras[{cam_idx}][{ch_idx}]", period.id);
                        paths.push(resolve_manifest_path(base_dir, &field, raw)?);
                    }
                    let input = FileInput::from_segments(paths)
                        .map_err(|err| source_err(&period.id, err))?;
                    inputs.push(input);
                }
                SourceSpec::files(inputs).map_err(|err| source_err(&period.id, err))?
            }
            PeriodSource::Stacked {
                path,
                rows,
                cols,
                camera_count,
            } => {
                let field = format!("periods[{}].source.path", period.id);
                let resolved = resolve_manifest_path(base_dir, &field, path)?;
                SourceSpec::stacked_file(resolved, *rows, *cols, *camera_count)
                    .map_err(|err| source_err(&period.id, err))?
            }
        };

        if let Some(frame_sync) = sync {
            source =
                source
                    .with_frame_sync(frame_sync)
                    .map_err(|err| ProjectError::InvalidSync {
                        period_id: period.id.clone(),
                        reason: err.to_string(),
                    })?;
        }

        let calibration = match period
            .calibration
            .as_deref()
            .or(self.calibration.as_deref())
        {
            Some(raw) => {
                let field = if period.calibration.is_some() {
                    format!("periods[{}].calibration", period.id)
                } else {
                    "calibration".to_owned()
                };
                Some(resolve_manifest_path(base_dir, &field, raw)?)
            }
            None => None,
        };

        let audio = match period.audio.as_ref() {
            None => AudioMode::CopyFrom(0),
            Some(PeriodAudio::Camera { index }) => AudioMode::CopyFrom(*index),
            Some(PeriodAudio::None {}) => AudioMode::Disabled,
            Some(PeriodAudio::External { path }) => {
                let field = format!("periods[{}].audio.path", period.id);
                let raw = path.to_str().ok_or_else(|| ProjectError::InvalidPath {
                    field: field.clone(),
                    reason: "path is not valid UTF-8".into(),
                })?;
                AudioMode::External(resolve_manifest_path(base_dir, &field, raw)?)
            }
        };

        let clips = if period.clips.is_empty() {
            vec![ResolvedClip {
                window: ProcessingWindow::full(),
                label: None,
            }]
        } else {
            period
                .clips
                .iter()
                .enumerate()
                .map(|(clip_index, clip)| {
                    let window = ProcessingWindow::new(clip.start_secs, clip.end_secs).map_err(
                        |source| ProjectError::InvalidClip {
                            period_id: period.id.clone(),
                            clip_index,
                            source,
                        },
                    )?;
                    Ok(ResolvedClip {
                        window,
                        label: clip.label.clone(),
                    })
                })
                .collect::<Result<Vec<_>, ProjectError>>()?
        };

        Ok(ResolvedPeriod {
            id: period.id.clone(),
            label: period.label.clone(),
            group: period.group.clone(),
            source,
            calibration,
            audio,
            clips,
        })
    }
}

fn source_err(period_id: &str, err: SourceSpecError) -> ProjectError {
    ProjectError::InvalidSource {
        period_id: period_id.to_owned(),
        reason: err.to_string(),
    }
}

fn validate_identifier(field: &'static str, value: &str) -> Result<(), ProjectError> {
    if value.is_empty()
        || value.len() > MAX_IDENTIFIER_BYTES
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(ProjectError::InvalidIdentifier {
            field,
            value: value.chars().take(64).collect(),
        });
    }
    Ok(())
}

fn validate_text(field: &str, value: &str) -> Result<(), ProjectError> {
    if value.trim().is_empty()
        || value.len() > MAX_TEXT_BYTES
        || value.bytes().any(|b| b == 0 || b.is_ascii_control())
    {
        return Err(ProjectError::InvalidText {
            field: field.to_owned(),
        });
    }
    Ok(())
}

fn is_windows_drive_prefix(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn is_windows_absolute(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    (is_windows_drive_prefix(raw) && bytes.get(2).is_some_and(|&b| b == b'/' || b == b'\\'))
        || raw.starts_with(r"\\")
        || raw.starts_with("//")
}

fn is_windows_drive_relative(raw: &str) -> bool {
    is_windows_drive_prefix(raw) && !is_windows_absolute(raw)
}

fn validate_manifest_path(field: &str, raw: &str) -> Result<(), ProjectError> {
    let err = |reason: &str| ProjectError::InvalidPath {
        field: field.to_owned(),
        reason: reason.to_owned(),
    };
    if raw.trim().is_empty() {
        return Err(err("path must be nonempty"));
    }
    if raw.len() > MAX_PATH_BYTES {
        return Err(err("path exceeds maximum length of 4096 bytes"));
    }
    if raw.bytes().any(|b| b == 0 || b.is_ascii_control()) {
        return Err(err("path contains NUL or ASCII control characters"));
    }
    if has_ffmpeg_protocol_prefix(raw) {
        return Err(err(
            "manifest paths must be plain filesystem paths without URI or FFmpeg protocol prefixes",
        ));
    }
    if is_windows_drive_relative(raw) {
        return Err(err(
            "drive-relative Windows paths (e.g. 'C:file.mp4') are ambiguous; use a relative path or full path",
        ));
    }
    if raw.starts_with('\\') && !raw.starts_with(r"\\") {
        return Err(err(
            "rooted backslash paths (e.g. '\\folder\\file.mp4') bypass the manifest directory; use a relative path with '/' separators or a full path",
        ));
    }
    if !is_windows_absolute(raw) && raw.contains('\\') {
        return Err(err(
            "relative manifest paths must use '/' separators for cross-platform portability",
        ));
    }
    Ok(())
}

fn validate_period_source(period_id: &str, source: &PeriodSource) -> Result<(), ProjectError> {
    let err = |reason: String| ProjectError::InvalidSource {
        period_id: period_id.to_owned(),
        reason,
    };
    match source {
        PeriodSource::Cameras { cameras } => {
            if cameras.is_empty() {
                return Err(err("at least one camera is required".into()));
            }
            for (cam_idx, chapters) in cameras.iter().enumerate() {
                if chapters.is_empty() {
                    return Err(err(format!(
                        "camera {cam_idx} must have at least one chapter"
                    )));
                }
                for (ch_idx, path) in chapters.iter().enumerate() {
                    validate_manifest_path(
                        &format!("periods[{period_id}].source.cameras[{cam_idx}][{ch_idx}]"),
                        path,
                    )?;
                }
            }
            Ok(())
        }
        PeriodSource::Stacked {
            path,
            rows,
            cols,
            camera_count,
        } => {
            validate_manifest_path(&format!("periods[{period_id}].source.path"), path)?;
            if *rows == 0 || *cols == 0 {
                return Err(err("stacked grid rows and cols must be positive".into()));
            }
            let capacity = (*rows as usize).saturating_mul(*cols as usize);
            if *camera_count == 0 || *camera_count > capacity {
                return Err(err(format!(
                    "stacked camera_count ({camera_count}) must be between 1 and rows * cols ({capacity})"
                )));
            }
            Ok(())
        }
    }
}

fn validate_period_sync(
    period_id: &str,
    source: &PeriodSource,
    sync: PeriodSync,
) -> Result<(), ProjectError> {
    let err = |reason: String| ProjectError::InvalidSync {
        period_id: period_id.to_owned(),
        reason,
    };
    if matches!(source, PeriodSource::Stacked { .. }) {
        return Err(err(
            "stacked video frames are already synchronized; omit per-period sync".into(),
        ));
    }
    if source.camera_count() != 2 {
        return Err(err(format!(
            "stereo frame sync requires 2 cameras, got {}",
            source.camera_count()
        )));
    }
    sync.to_frame_sync().map_err(|e| match e {
        CalibrationError::OutOfRange { field, value, .. } => err(format!(
            "{field} must be in [{}, {}], got {value}",
            -MAX_SYNC_DRIFT_PPM, MAX_SYNC_DRIFT_PPM
        )),
        other => err(other.to_string()),
    })?;
    Ok(())
}

fn validate_period_audio(
    period_id: &str,
    source: &PeriodSource,
    audio: &PeriodAudio,
) -> Result<(), ProjectError> {
    match audio {
        PeriodAudio::None {} => Ok(()),
        PeriodAudio::External { path } => {
            let field = format!("periods[{period_id}].audio.path");
            let raw = path.to_str().ok_or_else(|| ProjectError::InvalidPath {
                field: field.clone(),
                reason: "path is not valid UTF-8".into(),
            })?;
            validate_manifest_path(&field, raw)
        }
        PeriodAudio::Camera { index } => {
            let err = |reason: String| ProjectError::InvalidAudio {
                period_id: period_id.to_owned(),
                reason,
            };
            match source {
                PeriodSource::Cameras { cameras } if *index >= cameras.len() => Err(err(format!(
                    "camera index {index} out of range for {} camera(s)",
                    cameras.len()
                ))),
                PeriodSource::Stacked { .. } if *index > 0 => Err(err(
                    "stacked video has a single physical stream; use camera index 0 or 'none'"
                        .into(),
                )),
                _ => Ok(()),
            }
        }
    }
}

/// Resolve a validated manifest path string against `base_dir`, collapsing `.` and `..`
/// components while resolving symlinked directories traversed by `..`, without requiring
/// the target to exist yet.
pub fn resolve_manifest_path(
    base_dir: &Path,
    field: &str,
    raw: &str,
) -> Result<PathBuf, ProjectError> {
    validate_manifest_path(field, raw)?;

    #[cfg(not(windows))]
    if is_windows_absolute(raw) {
        return Err(ProjectError::ForeignAbsolutePath {
            field: field.to_owned(),
            path: raw.to_owned(),
        });
    }

    #[cfg(windows)]
    if raw.starts_with('/') && !raw.starts_with("//") {
        return Err(ProjectError::ForeignAbsolutePath {
            field: field.to_owned(),
            path: raw.to_owned(),
        });
    }

    let candidate = Path::new(raw);
    if candidate.is_absolute() {
        return Ok(normalize_resolving_symlink_parents(candidate));
    }
    let effective_base = if base_dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        base_dir
    };
    Ok(normalize_resolving_symlink_parents(
        &effective_base.join(candidate),
    ))
}

/// Compute a portable `/`‑separated path from `base_dir` to `target`.
///
/// Canonicalizes existing ancestor directories for both `base_dir` and `target` so
/// symlinked directories (e.g. `usb -> real/storage`) yield relative paths that resolve
/// identically through both the symlink and the real directory. Prefers a relative path
/// (including `..` segments when `target` is outside `base_dir` on the same root/drive).
/// Falls back to a `/`‑formatted absolute path when `base_dir` and `target` live on
/// different roots (e.g. `C:\` vs `D:\`). Rejects non-UTF-8 paths instead of silently
/// inserting replacement characters.
pub fn portable_relative_path(base_dir: &Path, target: &Path) -> Result<String, ProjectError> {
    let base_dir = if base_dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        base_dir
    };
    let (base, tgt) = match (
        resolve_existing_ancestors(base_dir),
        resolve_existing_ancestors(target),
    ) {
        (Some(b), Some(t)) => (b, t),
        _ => match (base_dir.is_absolute(), target.is_absolute()) {
            (true, true) | (false, false) => {
                (normalize_lexical(base_dir), normalize_lexical(target))
            }
            _ => absolutize_pair(base_dir, target)?,
        },
    };

    if let Some(rel) = relative_from_normalized(&base, &tgt)? {
        return Ok(rel);
    }

    // Relative `base` escaped above the working directory (leading `..` not shared
    // with `target`), so resolve both against the current working directory first.
    if !base.is_absolute() && !tgt.is_absolute() {
        let (abs_base, abs_tgt) = absolutize_pair(base_dir, target)?;
        if let Some(rel) = relative_from_normalized(&abs_base, &abs_tgt)? {
            return Ok(rel);
        }
        return format_portable_path(&abs_tgt);
    }

    format_portable_path(&tgt)
}

#[cfg(windows)]
fn strip_windows_verbatim(path: PathBuf) -> PathBuf {
    use std::path::Prefix;
    let mut comps = path.components();
    if let Some(Component::Prefix(prefix)) = comps.next() {
        if let Prefix::VerbatimDisk(drive) = prefix.kind() {
            let mut stripped = PathBuf::from(format!("{}:", drive as char));
            for c in comps {
                stripped.push(c.as_os_str());
            }
            return stripped;
        }
    }
    path
}

#[cfg(not(windows))]
fn strip_windows_verbatim(path: PathBuf) -> PathBuf {
    path
}

/// Resolve symlinks along the deepest existing ancestor of `path` while preserving any
/// non-existent trailing components and collapsing `.` / `..`.
fn resolve_existing_ancestors(path: &Path) -> Option<PathBuf> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Some(strip_windows_verbatim(canon));
    }
    let abs = std::path::absolute(path).ok()?;
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = abs.as_path();
    loop {
        if let Ok(canon) = std::fs::canonicalize(cur) {
            let mut resolved = strip_windows_verbatim(canon);
            for part in tail.into_iter().rev() {
                resolved.push(part);
            }
            return Some(normalize_lexical(&resolved));
        }
        match (cur.parent(), cur.file_name()) {
            (Some(parent), Some(name)) => {
                tail.push(name.to_os_string());
                cur = parent;
            }
            _ => return None,
        }
    }
}

/// Normalize `.` and `..` components while resolving any symlink directory traversed by
/// `..` so relative manifest paths such as `../../cal.json` resolve identically whether
/// opened through a symlinked directory or its real target directory.
fn normalize_resolving_symlink_parents(path: &Path) -> PathBuf {
    let mut stack: Vec<Component<'_>> = Vec::new();
    let mut owned_prefix: Option<PathBuf> = None;
    let mut has_root = false;
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Prefix(_) => {
                if let Some(ref mut p) = owned_prefix {
                    p.push(comp.as_os_str());
                } else {
                    stack.push(comp);
                }
            }
            Component::RootDir => {
                has_root = true;
                if let Some(ref mut p) = owned_prefix {
                    p.push(comp.as_os_str());
                } else {
                    stack.push(comp);
                }
            }
            Component::ParentDir => {
                let cur: PathBuf = match &owned_prefix {
                    Some(p) => p.clone(),
                    None => stack.iter().collect(),
                };
                if !cur.as_os_str().is_empty()
                    && std::fs::symlink_metadata(&cur).is_ok_and(|m| m.file_type().is_symlink())
                    && let Ok(canon) = std::fs::canonicalize(&cur)
                {
                    let mut resolved = strip_windows_verbatim(canon);
                    resolved.pop();
                    owned_prefix = Some(resolved);
                    stack.clear();
                    has_root = true;
                    continue;
                }
                if let Some(ref mut p) = owned_prefix {
                    if !p.pop() {
                        p.push("..");
                    }
                } else {
                    match stack.last() {
                        Some(Component::Normal(_)) => {
                            stack.pop();
                        }
                        Some(Component::RootDir) | Some(Component::Prefix(_)) if has_root => {}
                        _ => stack.push(comp),
                    }
                }
            }
            Component::Normal(s) => {
                if let Some(ref mut p) = owned_prefix {
                    p.push(s);
                } else {
                    stack.push(comp);
                }
            }
        }
    }
    if let Some(p) = owned_prefix {
        if p.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            p
        }
    } else if stack.is_empty() {
        PathBuf::from(".")
    } else {
        stack.into_iter().collect()
    }
}

fn absolutize_pair(base_dir: &Path, target: &Path) -> Result<(PathBuf, PathBuf), ProjectError> {
    let abs_base = std::path::absolute(base_dir)
        .map(|p| normalize_lexical(&p))
        .map_err(|err| ProjectError::InvalidPath {
            field: "base_dir".into(),
            reason: format!("cannot resolve base directory against working directory: {err}"),
        })?;
    let abs_tgt = std::path::absolute(target)
        .map(|p| normalize_lexical(&p))
        .map_err(|err| ProjectError::InvalidPath {
            field: "path".into(),
            reason: format!("cannot resolve target path against working directory: {err}"),
        })?;
    Ok((abs_base, abs_tgt))
}

/// Compute a relative `/` path between two already-normalized paths, or `Ok(None)`
/// when they lie on different roots or `base` has unmatched leading `..` segments.
fn relative_from_normalized(base: &Path, tgt: &Path) -> Result<Option<String>, ProjectError> {
    let base_comps: Vec<Component<'_>> = base.components().collect();
    let tgt_comps: Vec<Component<'_>> = tgt.components().collect();

    let same_root = match (base_comps.first(), tgt_comps.first()) {
        (Some(Component::Prefix(a)), Some(Component::Prefix(b))) => {
            components_equal(&Component::Prefix(*a), &Component::Prefix(*b))
                && base_comps.get(1) == tgt_comps.get(1)
        }
        (Some(Component::RootDir), Some(Component::RootDir)) => true,
        (Some(Component::Prefix(_)) | Some(Component::RootDir), _)
        | (_, Some(Component::Prefix(_)) | Some(Component::RootDir)) => false,
        _ => true,
    };

    if !same_root {
        return Ok(None);
    }

    let mut common = 0usize;
    while common < base_comps.len()
        && common < tgt_comps.len()
        && components_equal(&base_comps[common], &tgt_comps[common])
    {
        common += 1;
    }

    let mut parts: Vec<String> = Vec::new();
    for comp in &base_comps[common..] {
        match comp {
            Component::Normal(_) => parts.push("..".to_owned()),
            Component::ParentDir => return Ok(None),
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    for comp in &tgt_comps[common..] {
        match comp {
            Component::Normal(s) => parts.push(os_str_to_utf8(s, "path")?.to_owned()),
            Component::ParentDir => parts.push("..".to_owned()),
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    Ok(Some(if parts.is_empty() {
        ".".to_owned()
    } else {
        parts.join("/")
    }))
}

fn os_str_to_utf8<'a>(s: &'a std::ffi::OsStr, field: &str) -> Result<&'a str, ProjectError> {
    s.to_str().ok_or_else(|| ProjectError::InvalidPath {
        field: field.to_owned(),
        reason: "path is not valid UTF-8".into(),
    })
}

fn components_equal(a: &Component<'_>, b: &Component<'_>) -> bool {
    match (a, b) {
        (Component::Prefix(pa), Component::Prefix(pb)) => pa
            .as_os_str()
            .to_string_lossy()
            .eq_ignore_ascii_case(&pb.as_os_str().to_string_lossy()),
        _ => a == b,
    }
}

fn format_portable_path(path: &Path) -> Result<String, ProjectError> {
    let raw = os_str_to_utf8(path.as_os_str(), "path")?;
    #[cfg(windows)]
    {
        Ok(raw.replace('\\', "/"))
    }
    #[cfg(not(windows))]
    {
        Ok(raw.to_owned())
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut stack: Vec<Component<'_>> = Vec::new();
    let mut has_root = false;
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Prefix(_) => {
                stack.push(comp);
            }
            Component::RootDir => {
                has_root = true;
                stack.push(comp);
            }
            Component::ParentDir => match stack.last() {
                Some(Component::Normal(_)) => {
                    stack.pop();
                }
                Some(Component::RootDir) | Some(Component::Prefix(_)) if has_root => {}
                _ => stack.push(comp),
            },
            Component::Normal(_) => stack.push(comp),
        }
    }
    if stack.is_empty() {
        return PathBuf::from(".");
    }
    stack.into_iter().collect()
}
