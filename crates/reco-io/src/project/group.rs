//! Camera-aware chapter sorting and multi-period take grouping.
//!
//! Real sports cameras split long takes at 4 GB boundaries using conventions
//! that naive lexicographic sorting breaks (for example GoPro `GX<CC><NNNN>.MP4`
//! interleaves chapters across takes, and DJI Action 3/4/5/6 increments both
//! timestamp and counter on every split). This module groups each camera's files
//! independently into ordered continuous [`CameraTake`]s and pairs them across
//! cameras into a [`Project`], even when chapter counts differ per camera or an
//! intermediate take was missed on one camera.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::{Period, PeriodSource, Project, ProjectError, ProjectIoError, portable_relative_path};

/// Video file extensions accepted by [`scan_video_dir`] (explicitly excluding
/// camera sidecars such as GoPro/DJI `.LRV`, `.THM`, `.SRT`, and `.JPG`).
const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "mov", "mkv", "avi", "m4v", "mts", "m2ts", "ts", "webm",
];

/// Timing metadata for one candidate chapter file.
#[derive(Debug, Clone, PartialEq)]
pub struct ChapterMedia {
    /// Filesystem path to the chapter video file.
    pub path: PathBuf,
    /// Explicit or container recording start time in seconds since the Unix epoch.
    ///
    /// Kept separate from filename-encoded local wall-clock timestamps (such as
    /// DJI `DJI_YYYYMMDDHHMMSS_...`) so grouping can reconcile timezone offsets
    /// cleanly when some chapters lack container metadata.
    pub start_epoch_secs: Option<i64>,
    /// Recording duration in seconds (`> 0.0` when known).
    pub duration_secs: Option<f64>,
}

impl ChapterMedia {
    /// Construct from a path alone with no container timing metadata.
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            start_epoch_secs: None,
            duration_secs: None,
        }
    }

    /// Construct with explicit or container-probed start timestamp and duration.
    pub fn with_timing(
        path: impl Into<PathBuf>,
        start_epoch_secs: Option<i64>,
        duration_secs: Option<f64>,
    ) -> Self {
        Self {
            path: path.into(),
            start_epoch_secs: start_epoch_secs.filter(|&t| t > 0),
            duration_secs: duration_secs.filter(|d| d.is_finite() && *d > 0.0),
        }
    }
}

/// Thresholds controlling chapter rollover merging and cross-camera take pairing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupingOptions {
    /// Maximum gap (in seconds) between `prev_start + prev_duration` and
    /// `next_start` to merge two sequential clips into the same continuous take.
    pub max_chapter_gap_secs: f64,
    /// Maximum negative gap (overlap/clock-rounding tolerance in seconds) still
    /// treated as a continuous rollover rather than an out-of-order jump.
    pub max_chapter_overlap_secs: f64,
    /// Maximum residual start-time difference (in seconds, after subtracting any
    /// constant inter-camera clock offset) to pair two camera takes into one period.
    pub max_take_start_skew_secs: f64,
    /// Minimum absolute duration difference (seconds) before flagging a paired
    /// period with [`GroupingWarning::DurationMismatch`].
    pub duration_mismatch_abs_secs: f64,
    /// Relative duration difference threshold (`|a - b| / min(a, b)`) paired with
    /// [`Self::duration_mismatch_abs_secs`] (both must be exceeded to warn).
    pub duration_mismatch_ratio: f64,
}

impl Default for GroupingOptions {
    fn default() -> Self {
        Self {
            max_chapter_gap_secs: 15.0,
            max_chapter_overlap_secs: 5.0,
            max_take_start_skew_secs: 300.0,
            duration_mismatch_abs_secs: 60.0,
            duration_mismatch_ratio: 0.25,
        }
    }
}

/// Non-fatal chapter sequence anomaly detected within one camera's recording files.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TakeWarning {
    /// One or more chapter numbers were missing inside a chaptered recording,
    /// so the recording was split into separate contiguous runs to avoid silent desync.
    MissingChapters {
        /// Normalized recording identifier (e.g. `"GX0142"`, `"DJI_0042"`, `"half1"`).
        recording: String,
        /// First missing chapter number (`prev + 1`).
        first_missing: u32,
        /// Next chapter number observed after the gap.
        next_found: u32,
    },
    /// Multiple files claimed the same chapter number within one recording.
    DuplicateChapter {
        /// Normalized recording identifier.
        recording: String,
        /// Repeated chapter number.
        chapter: u32,
        /// Paths sharing this chapter number.
        paths: Vec<PathBuf>,
    },
}

/// One continuous recording take for a single camera, consisting of one or more
/// ordered chapter files.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraTake {
    /// Ordered chapter paths in playback sequence (always non-empty).
    pub chapters: Vec<PathBuf>,
    /// Earliest known effective start timestamp across chapters in this take.
    pub start_epoch_secs: Option<i64>,
    /// Sum of chapter durations when every chapter's duration is known.
    pub total_duration_secs: Option<f64>,
    /// `true` when this run follows a missing chapter gap inside a split recording
    /// (excluded from automatic multi-camera pairing so chapter 3+ cannot mispair
    /// against another camera's chapter 1).
    pub is_continuation: bool,
    /// Chapter sequence anomalies detected while assembling this take.
    pub warnings: Vec<TakeWarning>,
}

/// Non-fatal diagnostics produced when pairing multi-camera takes into a [`Project`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum GroupingWarning {
    /// One or more takes on at least one camera could not be paired into a period;
    /// unmatched takes are returned in [`GroupingOutcome::unmatched_takes`].
    TakeCountMismatch {
        /// Take count detected for each camera.
        counts: Vec<usize>,
        /// Number of periods paired across all cameras.
        paired: usize,
    },
    /// Multiple distinct timestamp alignments tied equally well when pairing
    /// `camera` against camera 0 (e.g. evenly spaced recordings with a missing take);
    /// the closest clock-offset alignment was chosen.
    AmbiguousTakePairing {
        /// Zero-based camera index whose alignment was ambiguous.
        camera: usize,
        /// Number of paired takes in the selected alignment.
        paired: usize,
    },
    /// Paired camera takes in `period_id` have substantially different total
    /// durations, indicating a possible missed recording or extra stray clip.
    DurationMismatch {
        /// Period identifier assigned to the paired takes.
        period_id: String,
        /// Per-camera total take durations in seconds.
        durations_secs: Vec<Option<f64>>,
    },
    /// A per-camera chapter sequence anomaly propagated from [`CameraTake::warnings`].
    ChapterSequenceIssue {
        /// Zero-based camera index.
        camera: usize,
        /// Underlying chapter sequence warning.
        warning: TakeWarning,
    },
}

impl std::fmt::Display for TakeWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingChapters {
                recording,
                first_missing,
                next_found,
            } => write!(
                f,
                "recording '{recording}' is missing chapter {first_missing} before chapter {next_found}; split into separate runs"
            ),
            Self::DuplicateChapter {
                recording,
                chapter,
                paths,
            } => write!(
                f,
                "recording '{recording}' has {} files claiming chapter {chapter}",
                paths.len()
            ),
        }
    }
}

impl std::fmt::Display for GroupingWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TakeCountMismatch { counts, paired } => write!(
                f,
                "cameras have unequal take counts {counts:?}; paired {paired} period(s)"
            ),
            Self::AmbiguousTakePairing { camera, paired } => write!(
                f,
                "camera {camera} had multiple equally valid take alignments ({paired} paired); verify period pairings"
            ),
            Self::DurationMismatch {
                period_id,
                durations_secs,
            } => write!(
                f,
                "period '{period_id}' has mismatched camera durations ({durations_secs:?}s)"
            ),
            Self::ChapterSequenceIssue { camera, warning } => {
                write!(f, "camera {camera}: {warning}")
            }
        }
    }
}

/// Result of pairing per-camera [`CameraTake`] sequences into a [`Project`].
#[derive(Debug, Clone, PartialEq)]
pub struct GroupingOutcome {
    /// Assembled, validated [`Project`] manifest with portable paths relative to `base_dir`.
    pub project: Project,
    /// Non-fatal pairing and chapter-sequence diagnostics for CLI/GUI display.
    pub warnings: Vec<GroupingWarning>,
    /// Per-camera takes that were not paired into any period (in original order;
    /// empty vec per camera when every take paired cleanly).
    pub unmatched_takes: Vec<Vec<CameraTake>>,
}

/// Collect direct video files from `dir` (skipping subdirectories, dot-files,
/// and camera sidecars like `.LRV`/`.THM`/`.SRT`), ordered naturally by filename.
pub fn scan_video_dir(dir: &Path) -> Result<Vec<PathBuf>, ProjectIoError> {
    let entries = std::fs::read_dir(dir).map_err(|source| ProjectIoError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| ProjectIoError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|source| ProjectIoError::Io {
            path: path.display().to_string(),
            source,
        })?;
        // Follow symlinks to regular files, skip directories.
        let is_file = file_type.is_file() || (file_type.is_symlink() && path.is_file());
        if !is_file {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let is_video = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| VIDEO_EXTENSIONS.iter().any(|v| ext.eq_ignore_ascii_case(v)));
        if is_video {
            paths.push(path);
        }
    }
    paths.sort_by(|a, b| compare_paths_natural(a, b));
    Ok(paths)
}

/// Probe container `creation_time` and duration for one chapter file via FFmpeg
/// without decoding video frames.
///
/// Validates UTF-8 / NUL safety before invoking FFmpeg so malformed OS paths
/// return a typed [`crate::ffmpeg::decoder::DecodeError`] instead of panicking.
/// Leaves `start_epoch_secs` as `None` when container `creation_time` is absent
/// or unset (epoch 0), allowing [`group_camera_chapters`] to align filename
/// timestamps without mixing UTC and camera-local clocks.
#[cfg(feature = "ffmpeg")]
pub fn probe_chapter_media(
    path: &Path,
) -> Result<ChapterMedia, crate::ffmpeg::decoder::DecodeError> {
    let raw = path.to_str().ok_or_else(|| {
        crate::ffmpeg::decoder::DecodeError::Ffmpeg("chapter path is not valid UTF-8".into())
    })?;
    if raw.contains('\0') {
        return Err(crate::ffmpeg::decoder::DecodeError::Ffmpeg(
            "chapter path contains a NUL byte".into(),
        ));
    }

    crate::init();
    let context = ffmpeg_next::format::input(path)?;
    let video = context
        .streams()
        .best(ffmpeg_next::media::Type::Video)
        .ok_or(crate::ffmpeg::decoder::DecodeError::NoVideoStream)?;

    let container_ts = context
        .metadata()
        .get("creation_time")
        .and_then(parse_iso8601_timestamp)
        .filter(|&ts| ts > 0)
        .or_else(|| {
            video
                .metadata()
                .get("creation_time")
                .and_then(parse_iso8601_timestamp)
                .filter(|&ts| ts > 0)
        });

    let tb = video.time_base();
    let duration_secs = if video.duration() > 0 && tb.0 > 0 && tb.1 > 0 {
        Some(video.duration() as f64 * f64::from(tb))
    } else {
        let avg = video.avg_frame_rate();
        if video.frames() > 0 && avg.0 > 0 && avg.1 > 0 {
            Some(video.frames() as f64 / f64::from(avg))
        } else {
            None
        }
    };
    let duration_secs = duration_secs.or_else(|| {
        let dur = context.duration();
        (dur > 0).then(|| dur as f64 / f64::from(ffmpeg_next::ffi::AV_TIME_BASE))
    });

    Ok(ChapterMedia::with_timing(path, container_ts, duration_secs))
}

/// Group one camera's chapter files into ordered continuous [`CameraTake`]s.
///
/// Grouping rules:
/// 1. **GoPro** (`GX`/`GH<CC><NNNN>`, `GOPR<NNNN>` + `GP<CC><NNNN>`) files group
///    by recording ID and sort by chapter number, splitting on missing chapter
///    gaps and flagging duplicate chapters in [`CameraTake::warnings`].
/// 2. **DJI Action 1/2 / Pocket counters** (`DJI_<NNNN>` + `DJI_<NNNN>_<CCC>`)
///    group by recording ID `NNNN` and sort by sub-chapter index, likewise
///    splitting on missing chapter gaps.
/// 3. **Explicit sub-chapters** (`<stem>_partN`/`_segN`/`_chN`, or `<stem>` +
///    `<stem>_<NNN>` when the bare base stem also exists) group by `<stem>`.
/// 4. **Timestamped / generic files** (including DJI Action 3/4/5/6
///    `DJI_YYYYMMDDHHMMSS_NNNN_D.MP4`) reconcile any container-vs-filename clock
///    offset across DJI chapters, sort chronologically (or naturally when untimed),
///    and split whenever consecutive clips have known timestamps and previous
///    duration with a gap outside `[-max_chapter_overlap_secs, max_chapter_gap_secs]`.
pub fn group_camera_chapters(
    chapters: &[ChapterMedia],
    options: &GroupingOptions,
) -> Vec<CameraTake> {
    if chapters.is_empty() {
        return Vec::new();
    }

    let defaults = GroupingOptions::default();
    let max_gap = if options.max_chapter_gap_secs.is_finite() {
        options.max_chapter_gap_secs.max(0.0)
    } else {
        defaults.max_chapter_gap_secs
    };
    let max_overlap = if options.max_chapter_overlap_secs.is_finite() {
        options.max_chapter_overlap_secs.max(0.0)
    } else {
        defaults.max_chapter_overlap_secs
    };

    // Derive a uniform container-minus-filename clock offset across DJI timestamped
    // files that have container `creation_time`, so untagged DJI chapters stay on
    // the same clock instead of jumping by the camera's local timezone offset.
    let dji_clock_offset = derive_dji_clock_offset(chapters);

    // Collect lowercased stems present so pure-numeric `<base>_<NNN>` suffixes
    // only group as explicit sub-chapters when bare `<base>` also exists.
    let present_stems: HashSet<String> = chapters
        .iter()
        .filter_map(|item| file_stem_str(&item.path).map(str::to_ascii_lowercase))
        .collect();

    let mut explicit_sub_bases: HashMap<String, usize> = HashMap::new();
    for item in chapters {
        if let Some(stem) = file_stem_str(&item.path)
            && parse_gopro_stem(stem).is_none()
            && parse_dji_timestamp_stem(stem).is_none()
            && parse_dji_counter_stem(stem).is_none()
            && let Some(sub) = parse_explicit_subchapter(stem)
            && (sub.has_keyword || present_stems.contains(&sub.base))
        {
            *explicit_sub_bases.entry(sub.base).or_insert(0) += 1;
        }
    }

    let mut gopro_groups: BTreeMap<(GoProFamily, u32), Vec<(u32, &ChapterMedia)>> = BTreeMap::new();
    let mut dji_counter_groups: BTreeMap<u32, Vec<(u32, &ChapterMedia)>> = BTreeMap::new();
    let mut explicit_groups: BTreeMap<String, Vec<(u32, &ChapterMedia)>> = BTreeMap::new();
    let mut sequential_items: Vec<(Option<u32>, &ChapterMedia)> = Vec::new();

    for item in chapters {
        if let Some(stem) = file_stem_str(&item.path) {
            if let Some(gp) = parse_gopro_stem(stem) {
                gopro_groups
                    .entry((gp.family, gp.recording_id))
                    .or_default()
                    .push((gp.chapter, item));
                continue;
            }
            if let Some(dji) = parse_dji_timestamp_stem(stem) {
                sequential_items.push((Some(dji.sequence), item));
                continue;
            }
            if let Some(dji_c) = parse_dji_counter_stem(stem) {
                dji_counter_groups
                    .entry(dji_c.recording_id)
                    .or_default()
                    .push((dji_c.chapter, item));
                continue;
            }
            let lower = stem.to_ascii_lowercase();
            if explicit_sub_bases.contains_key(&lower) {
                explicit_groups.entry(lower).or_default().push((0, item));
                continue;
            }
            if let Some(sub) = parse_explicit_subchapter(stem)
                && explicit_sub_bases.contains_key(&sub.base)
            {
                explicit_groups
                    .entry(sub.base)
                    .or_default()
                    .push((sub.chapter, item));
                continue;
            }
        }
        sequential_items.push((None, item));
    }

    let mut takes: Vec<TaggedTake> = Vec::new();

    // 1. GoPro takes: split on missing chapters and warn on duplicates.
    for ((family, recording_id), entries) in gopro_groups {
        let recording = format!("{}{recording_id:04}", family.prefix());
        takes.extend(split_chaptered_group(
            &recording,
            entries,
            |run_start| TakeSortKey::GoPro {
                recording_id,
                family,
                run_start_chapter: run_start,
            },
            dji_clock_offset,
        ));
    }

    // 2. DJI Action 1/2 standalone counter takes (`DJI_0042` + `DJI_0042_001`).
    for (recording_id, entries) in dji_counter_groups {
        let recording = format!("DJI_{recording_id:04}");
        takes.extend(split_chaptered_group(
            &recording,
            entries,
            |run_start| TakeSortKey::DjiCounter {
                recording_id,
                run_start_chapter: run_start,
            },
            dji_clock_offset,
        ));
    }

    // 3. Explicit `<base>` + `<base>_001` or `_partN`/`_segN`/`_chN` takes.
    for (base, entries) in explicit_groups {
        takes.extend(split_chaptered_group(
            &base,
            entries,
            |run_start| TakeSortKey::Explicit {
                base: base.clone(),
                run_start_chapter: run_start,
            },
            dji_clock_offset,
        ));
    }

    // 4. DJI timestamped and generic items: order chronologically when every item
    //    has an effective timestamp, otherwise naturally by filename, then split on gaps.
    if !sequential_items.is_empty() {
        let all_timed = sequential_items
            .iter()
            .all(|(_, m)| effective_start_epoch(m, dji_clock_offset).is_some());
        sequential_items.sort_by(|a, b| {
            if all_timed {
                effective_start_epoch(a.1, dji_clock_offset)
                    .cmp(&effective_start_epoch(b.1, dji_clock_offset))
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| compare_paths_natural(&a.1.path, &b.1.path))
            } else {
                compare_paths_natural(&a.1.path, &b.1.path)
            }
        });

        let mut current: Vec<&ChapterMedia> = Vec::new();
        for (_, item) in sequential_items {
            if let Some(&prev) = current.last()
                && should_split_take(prev, item, dji_clock_offset, max_gap, max_overlap)
            {
                takes.push(TaggedTake {
                    take: build_take(&current, dji_clock_offset, false, Vec::new()),
                    sort_key: TakeSortKey::Sequential,
                });
                current.clear();
            }
            current.push(item);
        }
        if !current.is_empty() {
            takes.push(TaggedTake {
                take: build_take(&current, dji_clock_offset, false, Vec::new()),
                sort_key: TakeSortKey::Sequential,
            });
        }
    }

    // Strictly transitive total ordering across takes: chronological when all takes
    // have timestamps, otherwise deterministic `TakeSortKey` + natural filename order.
    let all_takes_timed = takes.iter().all(|t| t.take.start_epoch_secs.is_some());
    takes.sort_by(|a, b| {
        if all_takes_timed {
            a.take
                .start_epoch_secs
                .cmp(&b.take.start_epoch_secs)
                .then_with(|| a.sort_key.cmp(&b.sort_key))
                .then_with(|| compare_paths_natural(&a.take.chapters[0], &b.take.chapters[0]))
        } else {
            a.sort_key
                .cmp(&b.sort_key)
                .then_with(|| compare_paths_natural(&a.take.chapters[0], &b.take.chapters[0]))
        }
    });

    takes.into_iter().map(|t| t.take).collect()
}

/// Pair per-camera [`CameraTake`] lists into a validated [`Project`], storing
/// portable paths relative to `base_dir`.
///
/// When every take across all cameras has a start timestamp, aligns cameras by
/// estimating each camera's constant clock offset against camera 0 and matching
/// takes monotonically within [`GroupingOptions::max_take_start_skew_secs`] so a
/// missed intermediate recording never shifts subsequent periods out of sync.
/// Falls back to positional pairing when timestamps are absent.
pub fn build_project_from_takes(
    per_camera_takes: &[Vec<CameraTake>],
    base_dir: &Path,
    calibration: Option<&Path>,
    options: &GroupingOptions,
) -> Result<GroupingOutcome, ProjectError> {
    if per_camera_takes.is_empty() || per_camera_takes.iter().any(Vec::is_empty) {
        return Err(ProjectError::NoPeriods);
    }

    let counts: Vec<usize> = per_camera_takes.iter().map(Vec::len).collect();
    let mut warnings = Vec::new();

    // Propagate any per-camera chapter sequence anomalies first.
    for (camera, takes) in per_camera_takes.iter().enumerate() {
        for take in takes {
            for w in &take.warnings {
                warnings.push(GroupingWarning::ChapterSequenceIssue {
                    camera,
                    warning: w.clone(),
                });
            }
        }
    }

    let (matched_indices, ambiguous_cameras) = pair_camera_takes(per_camera_takes, options);
    let paired = matched_indices.len();
    if paired == 0 {
        return Err(ProjectError::NoPeriods);
    }

    for camera in ambiguous_cameras {
        warnings.push(GroupingWarning::AmbiguousTakePairing { camera, paired });
    }
    if counts.iter().any(|&c| c != paired) {
        warnings.push(GroupingWarning::TakeCountMismatch {
            counts: counts.clone(),
            paired,
        });
    }

    let mut used: Vec<Vec<bool>> = per_camera_takes
        .iter()
        .map(|takes| vec![false; takes.len()])
        .collect();

    let mut periods = Vec::with_capacity(paired);
    for (period_idx, cam_indices) in matched_indices.iter().enumerate() {
        let id = format!("period-{}", period_idx + 1);
        let mut cameras = Vec::with_capacity(per_camera_takes.len());
        let mut durations = Vec::with_capacity(per_camera_takes.len());

        for (cam_idx, &take_idx) in cam_indices.iter().enumerate() {
            used[cam_idx][take_idx] = true;
            let take = &per_camera_takes[cam_idx][take_idx];
            if take.chapters.is_empty() {
                return Err(ProjectError::InvalidSource {
                    period_id: id,
                    reason: "camera take must contain at least one chapter".into(),
                });
            }
            let rel_chapters = take
                .chapters
                .iter()
                .map(|p| portable_relative_path(base_dir, p))
                .collect::<Result<Vec<_>, _>>()?;
            cameras.push(rel_chapters);
            durations.push(take.total_duration_secs);
        }

        if has_duration_mismatch(&durations, options) {
            warnings.push(GroupingWarning::DurationMismatch {
                period_id: id.clone(),
                durations_secs: durations,
            });
        }

        periods.push(Period {
            id,
            label: None,
            group: None,
            source: PeriodSource::Cameras { cameras },
            calibration: None,
            sync: None,
            audio: None,
            clips: Vec::new(),
        });
    }

    let unmatched_takes: Vec<Vec<CameraTake>> = per_camera_takes
        .iter()
        .enumerate()
        .map(|(cam_idx, takes)| {
            takes
                .iter()
                .enumerate()
                .filter(|(take_idx, _)| !used[cam_idx][*take_idx])
                .map(|(_, take)| take.clone())
                .collect()
        })
        .collect();

    let mut project = Project::new(periods);
    project.calibration = match calibration {
        Some(p) => Some(portable_relative_path(base_dir, p)?),
        None => None,
    };
    project.validate()?;

    Ok(GroupingOutcome {
        project,
        warnings,
        unmatched_takes,
    })
}

/// Pair take indices across all cameras. Returns `(matched_tuples, ambiguous_cameras)`.
///
/// For multi-camera projects, post-gap continuation runs ([`CameraTake::is_continuation`])
/// are excluded from automatic cross-camera pairing so a mid-recording fragment
/// (e.g. GoPro chapters 3–4 after missing chapter 2) cannot mispair against another
/// camera's chapter-1 take.
fn pair_camera_takes(
    per_camera_takes: &[Vec<CameraTake>],
    options: &GroupingOptions,
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let cam_count = per_camera_takes.len();
    if cam_count == 1 {
        let tuples = (0..per_camera_takes[0].len()).map(|i| vec![i]).collect();
        return (tuples, Vec::new());
    }

    let eligible: Vec<Vec<usize>> = per_camera_takes
        .iter()
        .map(|takes| {
            takes
                .iter()
                .enumerate()
                .filter(|(_, t)| !t.is_continuation)
                .map(|(idx, _)| idx)
                .collect()
        })
        .collect();
    if eligible.iter().any(Vec::is_empty) {
        return (Vec::new(), Vec::new());
    }

    let all_timed = eligible.iter().enumerate().all(|(cam, idxs)| {
        idxs.iter()
            .all(|&idx| per_camera_takes[cam][idx].start_epoch_secs.is_some())
    });

    if !all_timed {
        let paired = eligible.iter().map(Vec::len).min().unwrap_or(0);
        let tuples = (0..paired)
            .map(|pos| (0..cam_count).map(|cam| eligible[cam][pos]).collect())
            .collect();
        return (tuples, Vec::new());
    }

    let max_skew = if options.max_take_start_skew_secs.is_finite() {
        options
            .max_take_start_skew_secs
            .clamp(0.0, i64::MAX as f64)
            .floor() as i128
    } else {
        GroupingOptions::default().max_take_start_skew_secs.floor() as i128
    };

    let ref_takes: Vec<&CameraTake> = eligible[0]
        .iter()
        .map(|&idx| &per_camera_takes[0][idx])
        .collect();
    let mut per_cam_maps: Vec<HashMap<usize, usize>> = Vec::with_capacity(cam_count - 1);
    let mut ambiguous_cameras = Vec::new();

    for cam_idx in 1..cam_count {
        let cam_takes: Vec<&CameraTake> = eligible[cam_idx]
            .iter()
            .map(|&idx| &per_camera_takes[cam_idx][idx])
            .collect();
        let (pairs, ambiguous) = align_two_cameras_by_time(&ref_takes, &cam_takes, max_skew);
        if ambiguous {
            ambiguous_cameras.push(cam_idx);
        }
        let mapped: HashMap<usize, usize> = pairs
            .into_iter()
            .map(|(r_pos, c_pos)| (eligible[0][r_pos], eligible[cam_idx][c_pos]))
            .collect();
        per_cam_maps.push(mapped);
    }

    // Keep every eligible camera-0 take that matched across every other camera.
    let mut matched = Vec::new();
    for &ref_idx in &eligible[0] {
        let mut tuple = Vec::with_capacity(cam_count);
        tuple.push(ref_idx);
        let mut all_present = true;
        for map in &per_cam_maps {
            if let Some(&cam_take_idx) = map.get(&ref_idx) {
                tuple.push(cam_take_idx);
            } else {
                all_present = false;
                break;
            }
        }
        if all_present {
            matched.push(tuple);
        }
    }

    (matched, ambiguous_cameras)
}

/// Optimal order-preserving matching between two timed camera take lists under an
/// unknown constant clock offset `C = t_cam - t_ref`.
///
/// Returns `(matched_pairs, is_ambiguous)`.
fn align_two_cameras_by_time(
    ref_takes: &[&CameraTake],
    cam_takes: &[&CameraTake],
    max_skew_secs: i128,
) -> (Vec<(usize, usize)>, bool) {
    let n = ref_takes.len();
    let m = cam_takes.len();
    let ref_ts: Vec<i128> = ref_takes
        .iter()
        .map(|t| i128::from(t.start_epoch_secs.expect("checked all_timed")))
        .collect();
    let cam_ts: Vec<i128> = cam_takes
        .iter()
        .map(|t| i128::from(t.start_epoch_secs.expect("checked all_timed")))
        .collect();

    // Only apply duration tie-breaking when every take in both cameras has a known
    // duration, so `None` durations never score as an artificial 0-second match.
    let compare_durations = ref_takes.iter().all(|t| t.total_duration_secs.is_some())
        && cam_takes.iter().all(|t| t.total_duration_secs.is_some());

    // Include each observed pairwise difference AND its ±max_skew interval endpoints
    // so maximal-cardinality alignments centered between two observed differences
    // (e.g. `[0, 3600]` vs `[0, 3608]` at `max_skew = 5`, feasible at offset `4`)
    // are always discovered.
    let mut offsets: Vec<i128> = Vec::with_capacity(n * m * 3);
    for &rt in &ref_ts {
        for &ct in &cam_ts {
            let d = ct.saturating_sub(rt);
            offsets.push(d);
            if max_skew_secs > 0 {
                offsets.push(d.saturating_sub(max_skew_secs));
                offsets.push(d.saturating_add(max_skew_secs));
            }
        }
    }
    offsets.sort_unstable();
    offsets.dedup();

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct AlignmentScore {
        count: usize,
        time_residual: i128,
        duration_err: i128,
        abs_offset: i128,
    }

    impl AlignmentScore {
        fn cmp_quality(&self, other: &Self) -> Ordering {
            self.count
                .cmp(&other.count)
                .then_with(|| other.time_residual.cmp(&self.time_residual))
                .then_with(|| other.duration_err.cmp(&self.duration_err))
        }

        fn cmp_total(&self, other: &Self) -> Ordering {
            self.cmp_quality(other)
                .then_with(|| other.abs_offset.cmp(&self.abs_offset))
        }
    }

    let mut best_score: Option<AlignmentScore> = None;
    let mut best_opt_offset: i128 = 0;
    let mut best_pairs: Vec<(usize, usize)> = Vec::new();
    let mut distinct_top_pairings: HashSet<Vec<(usize, usize)>> = HashSet::new();

    for offset in offsets {
        let (pairs, _raw_residual, duration_err, _dp_ambiguous) = dp_match_monotonic(
            ref_takes,
            cam_takes,
            &ref_ts,
            &cam_ts,
            offset,
            max_skew_secs,
            compare_durations,
        );
        if pairs.is_empty() {
            continue;
        }
        // Re-center `offset` to the L1-optimal feasible integer offset for `pairs`
        // so endpoint candidates (`d ± max_skew`) score at their true minimum residual.
        let (opt_offset, opt_residual) =
            optimal_feasible_offset(&pairs, &ref_ts, &cam_ts, max_skew_secs);
        let score = AlignmentScore {
            count: pairs.len(),
            time_residual: opt_residual,
            duration_err,
            abs_offset: opt_offset.saturating_abs(),
        };

        match best_score {
            None => {
                best_score = Some(score);
                best_opt_offset = opt_offset;
                distinct_top_pairings.insert(pairs.clone());
                best_pairs = pairs;
            }
            Some(prev) => match score.cmp_quality(&prev) {
                Ordering::Greater => {
                    distinct_top_pairings.clear();
                    distinct_top_pairings.insert(pairs.clone());
                    best_score = Some(score);
                    best_opt_offset = opt_offset;
                    best_pairs = pairs;
                }
                Ordering::Equal => {
                    distinct_top_pairings.insert(pairs.clone());
                    if score.cmp_total(&prev) == Ordering::Greater {
                        best_score = Some(score);
                        best_opt_offset = opt_offset;
                        best_pairs = pairs;
                    }
                }
                Ordering::Less => {}
            },
        }
    }

    // Check for equally optimal distinct matchings at the winning re-centered offset.
    let intra_ambiguous = if best_score.is_some() {
        dp_match_monotonic(
            ref_takes,
            cam_takes,
            &ref_ts,
            &cam_ts,
            best_opt_offset,
            max_skew_secs,
            compare_durations,
        )
        .3
    } else {
        false
    };

    let ambiguous = intra_ambiguous || distinct_top_pairings.len() > 1;
    (best_pairs, ambiguous)
}

/// Compute the integer offset `c` minimizing `sum(|(cam_ts[j] - c) - ref_ts[i]|)`
/// subject to `|(cam_ts[j] - c) - ref_ts[i]| <= max_skew_secs` for all matched pairs.
fn optimal_feasible_offset(
    pairs: &[(usize, usize)],
    ref_ts: &[i128],
    cam_ts: &[i128],
    max_skew_secs: i128,
) -> (i128, i128) {
    let mut diffs: Vec<i128> = pairs
        .iter()
        .map(|&(i, j)| cam_ts[j].saturating_sub(ref_ts[i]))
        .collect();
    diffs.sort_unstable();
    let min_d = diffs[0];
    let max_d = diffs[diffs.len() - 1];
    let lo = max_d.saturating_sub(max_skew_secs);
    let hi = min_d.saturating_add(max_skew_secs);

    // Median minimizes L1 residual; when even-length, pick the point in the median
    // interval closest to 0 (clamped to the feasible `[lo, hi]` interval).
    let mid = diffs.len() / 2;
    let raw_opt = if diffs.len() % 2 == 1 {
        diffs[mid]
    } else {
        let a = diffs[mid - 1];
        let b = diffs[mid];
        0i128.clamp(a, b)
    };
    let opt = if lo <= hi {
        raw_opt.clamp(lo, hi)
    } else {
        raw_opt
    };
    let residual = diffs.iter().fold(0i128, |acc, &d| {
        acc.saturating_add(d.saturating_sub(opt).saturating_abs())
    });
    (opt, residual)
}

/// Exact order-preserving DP matching for one candidate clock offset `offset`.
///
/// Uses a 2-state canonical path encoding (`state 0`: may skip `j`, skip `i`, or match;
/// `state 1`: just skipped `i`, so only skip `i` or match) so every distinct set of
/// matched pairs corresponds to exactly one DP path. `ways` (capped at 2) therefore
/// detects multiple equally optimal distinct matchings at the same `offset` without
/// double-counting equivalent skip orders.
fn dp_match_monotonic(
    ref_takes: &[&CameraTake],
    cam_takes: &[&CameraTake],
    ref_ts: &[i128],
    cam_ts: &[i128],
    offset: i128,
    max_skew_secs: i128,
    compare_durations: bool,
) -> (Vec<(usize, usize)>, i128, i128, bool) {
    let n = ref_takes.len();
    let m = cam_takes.len();

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Score {
        count: usize,
        residual: i128,
        dur_err: i128,
    }

    impl Score {
        const ZERO: Self = Self {
            count: 0,
            residual: 0,
            dur_err: 0,
        };

        fn cmp_quality(self, other: Self) -> Ordering {
            self.count
                .cmp(&other.count)
                .then_with(|| other.residual.cmp(&self.residual))
                .then_with(|| other.dur_err.cmp(&self.dur_err))
        }
    }

    // Cell: `(best_score, distinct_ways_capped_at_2, prev_state, action)`
    // action 0 = skip_i, 1 = skip_j, 2 = match (i-1, j-1).
    let mut dp = vec![vec![[None::<(Score, u8, u8, u8)>; 2]; m + 1]; n + 1];
    dp[0][0][0] = Some((Score::ZERO, 1, 0, 0));

    let relax = |slot: &mut Option<(Score, u8, u8, u8)>,
                 cand: Score,
                 cand_ways: u8,
                 prev_state: u8,
                 action: u8| {
        match slot {
            None => *slot = Some((cand, cand_ways.min(2), prev_state, action)),
            Some((cur_score, cur_ways, cur_prev, cur_act)) => match cand.cmp_quality(*cur_score) {
                Ordering::Greater => {
                    *cur_score = cand;
                    *cur_ways = cand_ways.min(2);
                    *cur_prev = prev_state;
                    *cur_act = action;
                }
                Ordering::Equal => {
                    *cur_ways = cur_ways.saturating_add(cand_ways).min(2);
                }
                Ordering::Less => {}
            },
        }
    };

    for i in 0..=n {
        for j in 0..=m {
            for state in 0..2u8 {
                let Some((score, ways, _, _)) = dp[i][j][state as usize] else {
                    continue;
                };
                if i < n {
                    relax(&mut dp[i + 1][j][1], score, ways, state, 0);
                }
                if state == 0 && j < m {
                    relax(&mut dp[i][j + 1][0], score, ways, state, 1);
                }
                if i < n && j < m {
                    let residual = cam_ts[j]
                        .saturating_sub(offset)
                        .saturating_sub(ref_ts[i])
                        .saturating_abs();
                    if residual <= max_skew_secs {
                        let dur_err = if compare_durations {
                            let a = ref_takes[i].total_duration_secs.expect("checked known");
                            let b = cam_takes[j].total_duration_secs.expect("checked known");
                            let diff = (a - b).abs();
                            if diff.is_finite() {
                                diff.clamp(0.0, i64::MAX as f64).round() as i128
                            } else {
                                i128::from(i64::MAX)
                            }
                        } else {
                            0
                        };
                        let cand = Score {
                            count: score.count + 1,
                            residual: score.residual.saturating_add(residual),
                            dur_err: score.dur_err.saturating_add(dur_err),
                        };
                        relax(&mut dp[i + 1][j + 1][0], cand, ways, state, 2);
                    }
                }
            }
        }
    }

    let (end_score, total_ways, mut state) = match (dp[n][m][0], dp[n][m][1]) {
        (Some((s0, w0, _, _)), Some((s1, w1, _, _))) => match s0.cmp_quality(s1) {
            Ordering::Greater => (s0, w0, 0usize),
            Ordering::Less => (s1, w1, 1usize),
            Ordering::Equal => (s0, w0.saturating_add(w1).min(2), 0usize),
        },
        (Some((s0, w0, _, _)), None) => (s0, w0, 0usize),
        (None, Some((s1, w1, _, _))) => (s1, w1, 1usize),
        (None, None) => return (Vec::new(), 0, 0, false),
    };

    let mut pairs = Vec::with_capacity(end_score.count);
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        let (_, _, prev_state, act) = dp[i][j][state].expect("valid backpointer");
        match act {
            2 => {
                pairs.push((i - 1, j - 1));
                i -= 1;
                j -= 1;
            }
            1 => j -= 1,
            _ => i -= 1,
        }
        state = prev_state as usize;
    }
    pairs.reverse();
    (pairs, end_score.residual, end_score.dur_err, total_ways > 1)
}

/// Natural case-insensitive ASCII filename comparison (`clip2.mp4` < `clip10.mp4`),
/// tie-broken by exact UTF-8 string order for deterministic total ordering.
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let mut ai = a.as_bytes();
    let mut bi = b.as_bytes();

    while !ai.is_empty() && !bi.is_empty() {
        if ai[0].is_ascii_digit() && bi[0].is_ascii_digit() {
            let a_len = ai.iter().take_while(|b| b.is_ascii_digit()).count();
            let b_len = bi.iter().take_while(|b| b.is_ascii_digit()).count();
            let a_num = &ai[..a_len];
            let b_num = &bi[..b_len];
            let a_trim = trim_leading_zeros(a_num);
            let b_trim = trim_leading_zeros(b_num);
            let cmp = a_trim
                .len()
                .cmp(&b_trim.len())
                .then_with(|| a_trim.cmp(b_trim))
                // Shorter leading-zero count first when numeric values match (`1` < `01`).
                .then_with(|| a_num.len().cmp(&b_num.len()));
            if cmp != Ordering::Equal {
                return cmp;
            }
            ai = &ai[a_len..];
            bi = &bi[b_len..];
        } else {
            let cmp = ai[0].to_ascii_lowercase().cmp(&bi[0].to_ascii_lowercase());
            if cmp != Ordering::Equal {
                return cmp;
            }
            ai = &ai[1..];
            bi = &bi[1..];
        }
    }

    ai.len().cmp(&bi.len()).then_with(|| a.cmp(b))
}

fn trim_leading_zeros(digits: &[u8]) -> &[u8] {
    let first_non_zero = digits
        .iter()
        .position(|&b| b != b'0')
        .unwrap_or(digits.len());
    &digits[first_non_zero..]
}

fn compare_paths_natural(a: &Path, b: &Path) -> Ordering {
    let a_name = a.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let b_name = b.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    natural_cmp(a_name, b_name).then_with(|| a.as_os_str().cmp(b.as_os_str()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TakeSortKey {
    GoPro {
        recording_id: u32,
        family: GoProFamily,
        run_start_chapter: u32,
    },
    DjiCounter {
        recording_id: u32,
        run_start_chapter: u32,
    },
    Explicit {
        base: String,
        run_start_chapter: u32,
    },
    Sequential,
}

impl TakeSortKey {
    const fn rank(&self) -> u8 {
        match self {
            Self::GoPro { .. } => 0,
            Self::DjiCounter { .. } => 1,
            Self::Explicit { .. } => 2,
            Self::Sequential => 3,
        }
    }
}

impl Ord for TakeSortKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank()
            .cmp(&other.rank())
            .then_with(|| match (self, other) {
                (
                    Self::GoPro {
                        recording_id: a_id,
                        family: a_fam,
                        run_start_chapter: a_ch,
                    },
                    Self::GoPro {
                        recording_id: b_id,
                        family: b_fam,
                        run_start_chapter: b_ch,
                    },
                ) => a_id
                    .cmp(b_id)
                    .then_with(|| a_fam.cmp(b_fam))
                    .then_with(|| a_ch.cmp(b_ch)),
                (
                    Self::DjiCounter {
                        recording_id: a_id,
                        run_start_chapter: a_ch,
                    },
                    Self::DjiCounter {
                        recording_id: b_id,
                        run_start_chapter: b_ch,
                    },
                ) => a_id.cmp(b_id).then_with(|| a_ch.cmp(b_ch)),
                (
                    Self::Explicit {
                        base: a_base,
                        run_start_chapter: a_ch,
                    },
                    Self::Explicit {
                        base: b_base,
                        run_start_chapter: b_ch,
                    },
                ) => natural_cmp(a_base, b_base).then_with(|| a_ch.cmp(b_ch)),
                _ => Ordering::Equal,
            })
    }
}

impl PartialOrd for TakeSortKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct TaggedTake {
    take: CameraTake,
    sort_key: TakeSortKey,
}

/// Sort an explicit chapter group by chapter number, splitting into separate
/// contiguous runs whenever a chapter number is missing (`next > prev + 1`) and
/// flagging duplicate chapter numbers.
fn split_chaptered_group(
    recording: &str,
    mut entries: Vec<(u32, &ChapterMedia)>,
    make_key: impl Fn(u32) -> TakeSortKey,
    dji_clock_offset: Option<i64>,
) -> Vec<TaggedTake> {
    entries.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| compare_paths_natural(&a.1.path, &b.1.path))
    });

    let mut out = Vec::new();
    let mut run_members: Vec<&ChapterMedia> = Vec::new();
    let mut run_warnings: Vec<TakeWarning> = Vec::new();
    let mut run_start_chapter = entries[0].0;
    let mut is_continuation = false;
    let mut prev_chapter: Option<u32> = None;

    for (chapter, media) in entries {
        if let Some(prev) = prev_chapter {
            if chapter == prev {
                // Record duplicate chapter without silently dropping the file.
                if let Some(TakeWarning::DuplicateChapter {
                    chapter: dup_ch,
                    paths,
                    ..
                }) = run_warnings.last_mut()
                    && *dup_ch == chapter
                {
                    paths.push(media.path.clone());
                } else {
                    let prev_path = run_members
                        .last()
                        .expect("previous chapter member")
                        .path
                        .clone();
                    run_warnings.push(TakeWarning::DuplicateChapter {
                        recording: recording.to_owned(),
                        chapter,
                        paths: vec![prev_path, media.path.clone()],
                    });
                }
            } else if chapter > prev.saturating_add(1) {
                // Split on missing chapter(s) so non-contiguous chapters are never
                // concatenated directly across a missing 4 GB split.
                run_warnings.push(TakeWarning::MissingChapters {
                    recording: recording.to_owned(),
                    first_missing: prev + 1,
                    next_found: chapter,
                });
                out.push(TaggedTake {
                    take: build_take(
                        &run_members,
                        dji_clock_offset,
                        is_continuation,
                        std::mem::take(&mut run_warnings),
                    ),
                    sort_key: make_key(run_start_chapter),
                });
                run_members.clear();
                run_start_chapter = chapter;
                is_continuation = true;
            }
        }
        run_members.push(media);
        prev_chapter = Some(chapter);
    }

    if !run_members.is_empty() {
        out.push(TaggedTake {
            take: build_take(
                &run_members,
                dji_clock_offset,
                is_continuation,
                run_warnings,
            ),
            sort_key: make_key(run_start_chapter),
        });
    }
    out
}

fn derive_dji_clock_offset(chapters: &[ChapterMedia]) -> Option<i64> {
    let mut offsets: Vec<i64> = chapters
        .iter()
        .filter_map(|item| {
            let container = item.start_epoch_secs?;
            let stem = file_stem_str(&item.path)?;
            let dji = parse_dji_timestamp_stem(stem)?;
            container.checked_sub(dji.start_epoch_secs)
        })
        .collect();
    if offsets.is_empty() {
        return None;
    }
    offsets.sort_unstable();
    Some(offsets[offsets.len() / 2])
}

fn effective_start_epoch(item: &ChapterMedia, dji_clock_offset: Option<i64>) -> Option<i64> {
    if let Some(ts) = item.start_epoch_secs {
        return Some(ts);
    }
    let stem = file_stem_str(&item.path)?;
    let dji = parse_dji_timestamp_stem(stem)?;
    dji.start_epoch_secs
        .checked_add(dji_clock_offset.unwrap_or(0))
}

fn build_take(
    members: &[&ChapterMedia],
    dji_clock_offset: Option<i64>,
    is_continuation: bool,
    warnings: Vec<TakeWarning>,
) -> CameraTake {
    let chapters = members.iter().map(|m| m.path.clone()).collect();
    let start_epoch_secs = members
        .iter()
        .filter_map(|m| effective_start_epoch(m, dji_clock_offset))
        .min();
    let total_duration_secs = members.iter().try_fold(0.0_f64, |sum, m| {
        let d = m.duration_secs.filter(|d| d.is_finite() && *d > 0.0)?;
        Some(sum + d)
    });
    CameraTake {
        chapters,
        start_epoch_secs,
        total_duration_secs,
        is_continuation,
        warnings,
    }
}

fn should_split_take(
    prev: &ChapterMedia,
    next: &ChapterMedia,
    dji_clock_offset: Option<i64>,
    max_gap_secs: f64,
    max_overlap_secs: f64,
) -> bool {
    let (Some(prev_start), Some(prev_dur), Some(next_start)) = (
        effective_start_epoch(prev, dji_clock_offset),
        prev.duration_secs.filter(|d| d.is_finite() && *d > 0.0),
        effective_start_epoch(next, dji_clock_offset),
    ) else {
        return false;
    };
    let delta = (i128::from(next_start) - i128::from(prev_start)) as f64;
    let gap = delta - prev_dur;
    gap > max_gap_secs || gap < -max_overlap_secs
}

fn has_duration_mismatch(durations: &[Option<f64>], options: &GroupingOptions) -> bool {
    let known: Vec<f64> = durations
        .iter()
        .filter_map(|d| d.filter(|v| v.is_finite() && *v > 0.0))
        .collect();
    if known.len() < 2 {
        return false;
    }
    let min_d = known.iter().copied().fold(f64::INFINITY, f64::min);
    let max_d = known.iter().copied().fold(0.0_f64, f64::max);
    let diff = max_d - min_d;
    let defaults = GroupingOptions::default();
    let abs_thresh = if options.duration_mismatch_abs_secs.is_finite() {
        options.duration_mismatch_abs_secs.max(0.0)
    } else {
        defaults.duration_mismatch_abs_secs
    };
    let ratio_thresh = if options.duration_mismatch_ratio.is_finite() {
        options.duration_mismatch_ratio.max(0.0)
    } else {
        defaults.duration_mismatch_ratio
    };
    diff > abs_thresh && diff > min_d * ratio_thresh
}

fn file_stem_str(path: &Path) -> Option<&str> {
    path.file_stem().and_then(|s| s.to_str())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum GoProFamily {
    /// Hero 3–5 legacy (`GOPR<NNNN>` + `GP<CC><NNNN>`).
    LegacyGp,
    /// Hero 6+ H.264 (`GH<CC><NNNN>`).
    Gh,
    /// Hero 6+ HEVC (`GX<CC><NNNN>`).
    Gx,
}

impl GoProFamily {
    const fn prefix(self) -> &'static str {
        match self {
            Self::LegacyGp => "GP",
            Self::Gh => "GH",
            Self::Gx => "GX",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GoProName {
    family: GoProFamily,
    recording_id: u32,
    chapter: u32,
}

/// Parse official GoPro chaptered stems (`GX010142`, `GH020142`, `GOPR0142`, `GP010142`).
fn parse_gopro_stem(stem: &str) -> Option<GoProName> {
    let bytes = stem.as_bytes();
    if bytes.len() != 8 || !bytes.is_ascii() {
        return None;
    }
    let prefix4 = &stem[..4];
    if prefix4.eq_ignore_ascii_case("GOPR") {
        let recording_id = parse_ascii_digits(&bytes[4..8])?;
        return Some(GoProName {
            family: GoProFamily::LegacyGp,
            recording_id,
            chapter: 0,
        });
    }
    let family = match (bytes[0].to_ascii_uppercase(), bytes[1].to_ascii_uppercase()) {
        (b'G', b'X') => GoProFamily::Gx,
        (b'G', b'H') => GoProFamily::Gh,
        (b'G', b'P') => GoProFamily::LegacyGp,
        _ => return None,
    };
    let chapter = parse_ascii_digits(&bytes[2..4])?;
    if chapter == 0 {
        return None;
    }
    let recording_id = parse_ascii_digits(&bytes[4..8])?;
    Some(GoProName {
        family,
        recording_id,
        chapter,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DjiTimestampName {
    start_epoch_secs: i64,
    sequence: u32,
}

/// Parse DJI Osmo Action 3/4/5/6 stems (`DJI_YYYYMMDDHHMMSS_NNNN_D`, optional suffixes).
fn parse_dji_timestamp_stem(stem: &str) -> Option<DjiTimestampName> {
    let rest = strip_ascii_ci(stem, "DJI_")?;
    let mut parts = rest.split('_');
    let ts_part = parts.next()?;
    let seq_part = parts.next()?;
    let start_epoch_secs = parse_compact_datetime_14(ts_part)?;
    if seq_part.is_empty() || seq_part.len() > 8 {
        return None;
    }
    let sequence = parse_ascii_digits(seq_part.as_bytes())?;
    Some(DjiTimestampName {
        start_epoch_secs,
        sequence,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DjiCounterName {
    recording_id: u32,
    chapter: u32,
}

/// Parse DJI Action 1/2 and Pocket standalone counter stems (`DJI_0042` and `DJI_0042_001`).
fn parse_dji_counter_stem(stem: &str) -> Option<DjiCounterName> {
    let rest = strip_ascii_ci(stem, "DJI_")?;
    match rest.split_once('_') {
        None => {
            if rest.len() != 4 {
                return None;
            }
            let recording_id = parse_ascii_digits(rest.as_bytes())?;
            Some(DjiCounterName {
                recording_id,
                chapter: 0,
            })
        }
        Some((id_str, ch_str)) => {
            if id_str.len() != 4 || ch_str.is_empty() || ch_str.len() > 4 {
                return None;
            }
            let recording_id = parse_ascii_digits(id_str.as_bytes())?;
            let chapter = parse_ascii_digits(ch_str.as_bytes())?;
            if chapter == 0 {
                return None;
            }
            Some(DjiCounterName {
                recording_id,
                chapter,
            })
        }
    }
}

struct ExplicitSubchapter {
    base: String,
    chapter: u32,
    has_keyword: bool,
}

/// Parse explicit `<base>_<subchapter>` suffixes (`match_001`, `clip_part2`, `half1_seg03`),
/// requiring a 1..=4 digit chapter number (rejecting 6–14 digit dates/timestamps).
fn parse_explicit_subchapter(stem: &str) -> Option<ExplicitSubchapter> {
    let (prefix, tail) = stem.rsplit_once('_')?;
    if prefix.is_empty() || tail.is_empty() {
        return None;
    }
    let digits_str = strip_ascii_ci(tail, "part")
        .or_else(|| strip_ascii_ci(tail, "seg"))
        .or_else(|| strip_ascii_ci(tail, "ch"))
        .unwrap_or(tail);
    if digits_str.is_empty() || digits_str.len() > 4 {
        return None;
    }
    let chapter = parse_ascii_digits(digits_str.as_bytes())?;
    let has_keyword = digits_str.len() != tail.len();
    if !has_keyword && chapter == 0 {
        return None;
    }
    Some(ExplicitSubchapter {
        base: prefix.to_ascii_lowercase(),
        chapter,
        has_keyword,
    })
}

fn strip_ascii_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    debug_assert!(prefix.is_ascii());
    let head = s.as_bytes().get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix.as_bytes())
        .then(|| &s[prefix.len()..])
}

fn parse_ascii_digits(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut val = 0u32;
    for &b in bytes {
        val = val.checked_mul(10)?.checked_add(u32::from(b - b'0'))?;
    }
    Some(val)
}

/// Parse 14-digit compact wall-clock timestamps (`YYYYMMDDHHMMSS`) into Unix seconds.
fn parse_compact_datetime_14(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() != 14 || !b.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let year = parse_ascii_digits(&b[0..4])? as i32;
    let month = parse_ascii_digits(&b[4..6])?;
    let day = parse_ascii_digits(&b[6..8])?;
    let hour = parse_ascii_digits(&b[8..10])?;
    let minute = parse_ascii_digits(&b[10..12])?;
    let second = parse_ascii_digits(&b[12..14])?;
    civil_to_unix_secs(year, month, day, hour, minute, second)
}

/// Parse RFC 3339 / ISO 8601 timestamps written by FFmpeg containers (`creation_time`),
/// such as `2026-04-12T10:15:00.000000Z`, `2026-04-12 10:15:00`, or `2026-04-12T12:15:00+02:00`.
#[cfg(any(feature = "ffmpeg", test))]
pub(crate) fn parse_iso8601_timestamp(raw: &str) -> Option<i64> {
    let s = raw.trim();
    let b = s.as_bytes();
    if b.len() < 19 {
        return None;
    }
    if b[4] != b'-'
        || b[7] != b'-'
        || !matches!(b[10], b'T' | b't' | b' ')
        || b[13] != b':'
        || b[16] != b':'
    {
        return None;
    }
    let year = parse_ascii_digits(&b[0..4])? as i32;
    let month = parse_ascii_digits(&b[5..7])?;
    let day = parse_ascii_digits(&b[8..10])?;
    let hour = parse_ascii_digits(&b[11..13])?;
    let minute = parse_ascii_digits(&b[14..16])?;
    let second = parse_ascii_digits(&b[17..19])?;

    let mut rest = &b[19..];
    // Optional fractional seconds (`.123456`).
    if rest.first() == Some(&b'.') {
        rest = &rest[1..];
        let frac_len = rest.iter().take_while(|c| c.is_ascii_digit()).count();
        if frac_len == 0 {
            return None;
        }
        rest = &rest[frac_len..];
    }

    let tz_offset_secs: i64 = match rest {
        [] | [b'Z'] | [b'z'] => 0,
        [sign @ (b'+' | b'-'), h1, h2, b':', m1, m2] => {
            let hh = i64::from(parse_ascii_digits(&[*h1, *h2])?);
            let mm = i64::from(parse_ascii_digits(&[*m1, *m2])?);
            if hh > 23 || mm > 59 {
                return None;
            }
            let mag = hh * 3600 + mm * 60;
            if *sign == b'+' { mag } else { -mag }
        }
        [sign @ (b'+' | b'-'), h1, h2, m1, m2] => {
            let hh = i64::from(parse_ascii_digits(&[*h1, *h2])?);
            let mm = i64::from(parse_ascii_digits(&[*m1, *m2])?);
            if hh > 23 || mm > 59 {
                return None;
            }
            let mag = hh * 3600 + mm * 60;
            if *sign == b'+' { mag } else { -mag }
        }
        _ => return None,
    };

    let local = civil_to_unix_secs(year, month, day, hour, minute, second)?;
    local.checked_sub(tz_offset_secs)
}

/// Convert a validated proleptic Gregorian UTC timestamp to Unix seconds using
/// Howard Hinnant's `days_from_civil` algorithm (exact inverse of `civil_from_days`).
fn civil_to_unix_secs(
    year: i32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
) -> Option<i64> {
    if !(1970..=9999).contains(&year)
        || !(1..=12).contains(&month)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    let max_day = days_in_month(year, month);
    if day == 0 || day > max_day {
        return None;
    }
    let second = second.min(59);

    let y = i64::from(if month <= 2 { year - 1 } else { year });
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = i64::from(month);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;

    Some(days * 86_400 + i64::from(hour) * 3_600 + i64::from(minute) * 60 + i64::from(second))
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_camera_takes_handles_extreme_skew_and_epoch_bounds_without_overflow() {
        let take = |name: &str, ts: i64, dur: Option<f64>| CameraTake {
            chapters: vec![PathBuf::from(name)],
            start_epoch_secs: Some(ts),
            total_duration_secs: dur,
            is_continuation: false,
            warnings: Vec::new(),
        };

        let per_cam = vec![
            vec![
                take("l0.mp4", i64::MIN, Some(100.0)),
                take("l1.mp4", 0, Some(100.0)),
            ],
            vec![
                take("r0.mp4", i64::MAX, Some(f64::MAX)),
                take("r1.mp4", 10, Some(100.0)),
            ],
        ];

        for skew in [f64::MAX, f64::INFINITY, f64::NAN, -10.0, 1e30] {
            let opts = GroupingOptions {
                max_take_start_skew_secs: skew,
                ..Default::default()
            };
            let (matched, _ambiguous) = pair_camera_takes(&per_cam, &opts);
            assert!(
                !matched.is_empty(),
                "skew={skew} should pair without panicking"
            );
        }
    }
}
