//! Unit and FFmpeg container-probe tests for [`crate::project`].

use std::path::{Path, PathBuf};

use reco_core::calibration::FrameSync;

use super::group::{
    CameraTake, ChapterMedia, GroupingOptions, GroupingWarning, TakeWarning,
    build_project_from_takes, group_camera_chapters, natural_cmp, parse_iso8601_timestamp,
    scan_video_dir,
};
use super::{
    DEFAULT_PROJECT_FILENAME, PROJECT_SCHEMA_VERSION, Period, PeriodAudio, PeriodClip,
    PeriodSource, PeriodSync, Project, ProjectError, ProjectIoError, portable_relative_path,
    resolve_manifest_path,
};
use crate::output::AudioMode;
use crate::source::{FileInput, SourceSpec};
use crate::window::ProcessingWindow;

fn sample_stereo_project() -> Project {
    Project {
        schema_version: PROJECT_SCHEMA_VERSION,
        title: Some("Weekend Tournament".into()),
        calibration: Some("../rig_calibration.json".into()),
        periods: vec![
            Period {
                id: "game1-half1".into(),
                label: Some("Game 1 - 1st Half".into()),
                group: Some("game-1".into()),
                source: PeriodSource::Cameras {
                    cameras: vec![
                        vec!["Left/GX010142.MP4".into(), "Left/GX020142.MP4".into()],
                        vec![
                            "Right/GX010088.MP4".into(),
                            "Right/GX020088.MP4".into(),
                            "Right/GX030088.MP4".into(),
                        ],
                    ],
                },
                calibration: None,
                sync: Some(PeriodSync {
                    offset_us: -466_667,
                    drift_ppm: 12.5,
                }),
                audio: Some(PeriodAudio::Camera { index: 0 }),
                clips: vec![
                    PeriodClip {
                        start_secs: 42.0,
                        end_secs: Some(1200.0),
                        label: Some("Kickoff".into()),
                    },
                    PeriodClip {
                        start_secs: 1350.0,
                        end_secs: None,
                        label: Some("Restart".into()),
                    },
                ],
            },
            Period {
                id: "game1-half2".into(),
                label: Some("Game 1 - 2nd Half".into()),
                group: Some("game-1".into()),
                source: PeriodSource::Stacked {
                    path: "capture/half2_replay.mkv".into(),
                    rows: 2,
                    cols: 1,
                    camera_count: 2,
                },
                calibration: Some("field_b.json".into()),
                sync: None,
                audio: Some(PeriodAudio::None {}),
                clips: Vec::new(),
            },
        ],
    }
}

#[test]
fn project_roundtrip_atomic_save_queries_and_resolution() {
    let dir = tempfile::tempdir().unwrap();
    let match_dir = dir.path().join("Game1");
    std::fs::create_dir_all(&match_dir).unwrap();
    let manifest_path = match_dir.join(DEFAULT_PROJECT_FILENAME);

    let project = sample_stereo_project();
    project.save(&manifest_path).unwrap();

    // Atomic save leaves no stray temp files behind.
    assert!(
        std::fs::read_dir(&match_dir)
            .unwrap()
            .filter_map(Result::ok)
            .all(|e| !e.file_name().to_string_lossy().ends_with(".tmp"))
    );

    let loaded = Project::from_file(&manifest_path).unwrap();
    assert_eq!(loaded, project);
    assert_eq!(loaded.periods_in_group("game-1").len(), 2);
    assert!(loaded.periods_in_group("game-2").is_empty());
    assert_eq!(
        loaded.period_by_id("game1-half2").unwrap().label.as_deref(),
        Some("Game 1 - 2nd Half")
    );
    assert!(matches!(
        loaded.resolve_period_by_id("missing", &match_dir),
        Err(ProjectError::PeriodNotFound { .. })
    ));

    let resolved = loaded.resolve_all(&match_dir).unwrap();
    assert_eq!(resolved.len(), 2);

    // Period 1 inherits project calibration (`../rig_calibration.json` -> `<dir>/rig_calibration.json`).
    let p1 = &resolved[0];
    assert_eq!(
        p1.calibration.as_deref(),
        Some(dir.path().join("rig_calibration.json").as_path())
    );
    assert_eq!(p1.sync(), Some(FrameSync::new(-466_667, 12.5).unwrap()));
    assert!(matches!(p1.audio, AudioMode::CopyFrom(0)));
    assert_eq!(
        p1.source,
        SourceSpec::files([
            FileInput::from_segments(vec![
                match_dir.join("Left/GX010142.MP4"),
                match_dir.join("Left/GX020142.MP4"),
            ])
            .unwrap(),
            FileInput::from_segments(vec![
                match_dir.join("Right/GX010088.MP4"),
                match_dir.join("Right/GX020088.MP4"),
                match_dir.join("Right/GX030088.MP4"),
            ])
            .unwrap(),
        ])
        .unwrap()
        .with_frame_sync(FrameSync::new(-466_667, 12.5).unwrap())
        .unwrap()
    );
    assert_eq!(p1.clips.len(), 2);
    assert_eq!(
        p1.clips[0].window,
        ProcessingWindow::new(42.0, Some(1200.0)).unwrap()
    );
    assert_eq!(
        p1.clips[1].window,
        ProcessingWindow::from_start(1350.0).unwrap()
    );

    // Period 2 uses its own calibration override, stacked source, disabled audio, and full window.
    let p2 = &resolved[1];
    assert_eq!(
        p2.calibration.as_deref(),
        Some(match_dir.join("field_b.json").as_path())
    );
    assert_eq!(p2.sync(), None);
    assert!(matches!(p2.audio, AudioMode::Disabled));
    assert_eq!(
        p2.source,
        SourceSpec::stacked_file(match_dir.join("capture/half2_replay.mkv"), 2, 1, 2).unwrap()
    );
    assert_eq!(p2.clips.len(), 1);
    assert_eq!(p2.clips[0].window, ProcessingWindow::full());
}

#[test]
fn period_audio_external_serde_resolution_and_validation() {
    let dir = tempfile::tempdir().unwrap();
    let match_dir = dir.path().join("match_ext");
    std::fs::create_dir_all(&match_dir).unwrap();

    let project = Project {
        schema_version: PROJECT_SCHEMA_VERSION,
        title: Some("External Audio Test".into()),
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "half1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["left.mp4".into()], vec!["right.mp4".into()]],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::External {
                path: PathBuf::from("audio/mic.wav"),
            }),
            clips: Vec::new(),
        }],
    };
    let json = project.to_json_pretty();
    assert!(json.contains("\"type\": \"external\""), "{json}");
    assert!(json.contains("\"path\": \"audio/mic.wav\""), "{json}");
    let parsed = Project::from_json(&json).unwrap();
    assert_eq!(parsed, project);

    let resolved = parsed.resolve_all(&match_dir).unwrap();
    assert_eq!(
        resolved[0].audio,
        AudioMode::External(match_dir.join("audio/mic.wav"))
    );

    // Invalid external audio paths (empty or FFmpeg protocol prefix) are rejected.
    let mut bad = project.clone();
    bad.periods[0].audio = Some(PeriodAudio::External {
        path: PathBuf::from("file:mic.wav"),
    });
    assert!(matches!(
        bad.validate(),
        Err(ProjectError::InvalidPath { .. })
    ));

    bad.periods[0].audio = Some(PeriodAudio::External {
        path: PathBuf::from(""),
    });
    assert!(matches!(
        bad.validate(),
        Err(ProjectError::InvalidPath { .. })
    ));
}

#[test]
fn project_validation_rejects_bad_schema_unknown_fields_and_invalid_values() {
    // Legacy v1 and future v99 schema versions report UnsupportedSchemaVersion cleanly.
    for (found, raw) in [
        (1, r#"{"schema_version": 1, "periods": []}"#),
        (
            99,
            r#"{"schema_version": 99, "future_field": true, "periods": []}"#,
        ),
    ] {
        assert!(matches!(
            Project::from_json(raw),
            Err(ProjectIoError::Invalid(
                ProjectError::UnsupportedSchemaVersion { found: f }
            )) if f == found
        ));
    }

    // Unknown fields rejected at project, period, source, sync, audio, and clip levels.
    for bad_json in [
        r#"{"schema_version":2,"extra":1,"periods":[{"id":"p1","source":{"type":"cameras","cameras":[["a.mp4"]]}}]}"#,
        r#"{"schema_version":2,"periods":[{"id":"p1","extra":1,"source":{"type":"cameras","cameras":[["a.mp4"]]}}]}"#,
        r#"{"schema_version":2,"periods":[{"id":"p1","source":{"type":"cameras","cameras":[["a.mp4"]],"extra":1}}]}"#,
        r#"{"schema_version":2,"periods":[{"id":"p1","source":{"type":"stacked","path":"s.mkv","rows":2,"cols":1,"camera_count":2,"extra":1}}]}"#,
        r#"{"schema_version":2,"periods":[{"id":"p1","source":{"type":"cameras","cameras":[["a.mp4"]]},"audio":{"type":"none","extra":1}}]}"#,
        r#"{"schema_version":2,"periods":[{"id":"p1","source":{"type":"cameras","cameras":[["a.mp4"]]},"clips":[{"start_secs":0.0,"extra":1}]}]}"#,
    ] {
        assert!(
            matches!(Project::from_json(bad_json), Err(ProjectIoError::Parse(_))),
            "expected parse rejection for {bad_json}"
        );
    }

    assert!(matches!(
        Project::new(vec![]).validate(),
        Err(ProjectError::NoPeriods)
    ));

    let base = sample_stereo_project();

    let mut dup = base.clone();
    dup.periods[1].id = dup.periods[0].id.clone();
    assert!(matches!(
        dup.validate(),
        Err(ProjectError::DuplicatePeriodId { .. })
    ));

    for bad_id in ["", "half 1", "half/1", "../escape", "half:1"] {
        let mut p = base.clone();
        p.periods[0].id = bad_id.into();
        assert!(
            matches!(p.validate(), Err(ProjectError::InvalidIdentifier { .. })),
            "id={bad_id}"
        );
    }

    let mut bad_group = base.clone();
    bad_group.periods[0].group = Some("game 1".into());
    assert!(matches!(
        bad_group.validate(),
        Err(ProjectError::InvalidIdentifier { .. })
    ));

    let mut bad_title = base.clone();
    bad_title.title = Some("   ".into());
    assert!(matches!(
        bad_title.validate(),
        Err(ProjectError::InvalidText { .. })
    ));

    // Reject control bytes, FFmpeg/URI prefixes, Windows drive-relative paths,
    // rooted backslash paths, and non-portable relative backslashes.
    for bad_path in [
        "",
        "   ",
        "bad\0path.mp4",
        "bad\npath.mp4",
        "file:///tmp/a.mp4",
        "file:a.mp4",
        "rtsp://cam/live",
        "http://example.com/a.mp4",
        "concat:a.mp4|b.mp4",
        "subfile,,start,0,,:a.mp4",
        "C:drive_relative.mp4",
        r"\Left\rooted.mp4",
        r"Left\backslash_relative.mp4",
    ] {
        let mut p = base.clone();
        p.calibration = Some(bad_path.into());
        assert!(
            matches!(p.validate(), Err(ProjectError::InvalidPath { .. })),
            "path={bad_path:?}"
        );
    }

    // Stacked source rejects sync and audio index > 0.
    let mut stacked_sync = base.clone();
    stacked_sync.periods[1].sync = Some(PeriodSync::with_offset_us(0));
    assert!(matches!(
        stacked_sync.validate(),
        Err(ProjectError::InvalidSync { .. })
    ));

    let mut stacked_audio = base.clone();
    stacked_audio.periods[1].audio = Some(PeriodAudio::Camera { index: 1 });
    assert!(matches!(
        stacked_audio.validate(),
        Err(ProjectError::InvalidAudio { .. })
    ));

    // Mono source rejects stereo sync; camera audio index out of bounds rejected.
    let mut mono = Project::new(vec![Period {
        id: "mono".into(),
        label: None,
        group: None,
        source: PeriodSource::Cameras {
            cameras: vec![vec!["pano.mp4".into()]],
        },
        calibration: None,
        sync: Some(PeriodSync::with_offset_us(0)),
        audio: None,
        clips: Vec::new(),
    }]);
    assert!(matches!(
        mono.validate(),
        Err(ProjectError::InvalidSync { .. })
    ));
    mono.periods[0].sync = None;
    mono.periods[0].audio = Some(PeriodAudio::Camera { index: 1 });
    assert!(matches!(
        mono.validate(),
        Err(ProjectError::InvalidAudio { .. })
    ));

    // Sync offset/drift bounds and invalid clip range.
    let mut bad_sync = base.clone();
    bad_sync.periods[0].sync = Some(PeriodSync::with_offset_us(
        reco_core::calibration::MAX_SYNC_OFFSET_US + 1,
    ));
    let err = bad_sync.validate().unwrap_err();
    assert!(
        matches!(err, ProjectError::InvalidSync { .. })
            && err.to_string().contains("sync_offset_us"),
        "expected sync_offset_us bound message, got {err}"
    );
    bad_sync.periods[0].sync = Some(PeriodSync {
        offset_us: 0,
        drift_ppm: f64::NAN,
    });
    assert!(matches!(
        bad_sync.validate(),
        Err(ProjectError::InvalidSync { .. })
    ));

    let mut bad_clip = base.clone();
    bad_clip.periods[0].clips[0].end_secs = Some(10.0); // end < start (42.0)
    assert!(matches!(
        bad_clip.validate(),
        Err(ProjectError::InvalidClip { .. })
    ));

    // Both `from_file` AND `save` enforce the 1 MiB manifest limit without overwriting destination.
    let dir = tempfile::tempdir().unwrap();
    let huge = dir.path().join("huge.json");
    std::fs::write(&huge, vec![b' '; 1_048_577]).unwrap();
    assert!(matches!(
        Project::from_file(&huge),
        Err(ProjectIoError::TooLarge { .. })
    ));

    let existing = dir.path().join("keep.json");
    std::fs::write(&existing, "original").unwrap();
    let oversize = Project::new(
        (0..5_000)
            .map(|i| Period {
                id: format!("period_{i:05}"),
                label: Some(format!("Period {i:05} with valid bounded display label")),
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec![format!("camera_0/chapter_{i:05}.mp4")]],
                },
                calibration: None,
                sync: None,
                audio: None,
                clips: Vec::new(),
            })
            .collect(),
    );
    assert!(matches!(
        oversize.save(&existing),
        Err(ProjectIoError::TooLarge { .. })
    ));
    assert_eq!(std::fs::read_to_string(&existing).unwrap(), "original");
}

#[test]
fn portable_paths_roundtrip_above_cwd_and_detect_foreign_os_and_non_utf8() {
    let base = Path::new("/matches/tournament/game1");
    assert_eq!(
        portable_relative_path(base, Path::new("/matches/tournament/game1/Left/a.mp4")).unwrap(),
        "Left/a.mp4"
    );
    assert_eq!(
        portable_relative_path(base, Path::new("/matches/tournament/rig.json")).unwrap(),
        "../rig.json"
    );
    assert_eq!(
        portable_relative_path(Path::new(""), Path::new("Left/a.mp4")).unwrap(),
        "Left/a.mp4"
    );
    assert_eq!(
        resolve_manifest_path(Path::new(""), "calibration", "rig.json").unwrap(),
        PathBuf::from("rig.json")
    );
    assert_eq!(
        resolve_manifest_path(base, "calibration", "../rig.json").unwrap(),
        PathBuf::from("/matches/tournament/rig.json")
    );

    // Relative base escaping above working directory (`../projects`) must still round-trip.
    let escaped_base = Path::new("../projects");
    let target = Path::new("Left/a.mp4");
    let stored = portable_relative_path(escaped_base, target).unwrap();
    assert!(stored.starts_with("../"), "stored={stored}");
    let roundtrip = resolve_manifest_path(escaped_base, "test", &stored).unwrap();
    assert_eq!(
        super::normalize_lexical(&std::path::absolute(&roundtrip).unwrap()),
        super::normalize_lexical(&std::path::absolute(target).unwrap())
    );

    #[cfg(unix)]
    {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let bad = Path::new(OsStr::from_bytes(b"/matches/tournament/game1/\xff.mp4"));
        assert!(matches!(
            portable_relative_path(base, bad),
            Err(ProjectError::InvalidPath { .. })
        ));
    }

    #[cfg(not(windows))]
    {
        for foreign in [
            r"C:\Videos\left.mp4",
            "D:/Videos/left.mp4",
            r"\\nas\share\a.mp4",
        ] {
            assert!(
                matches!(
                    resolve_manifest_path(base, "test", foreign),
                    Err(ProjectError::ForeignAbsolutePath { .. })
                ),
                "foreign={foreign}"
            );
        }
    }
    #[cfg(windows)]
    {
        assert!(matches!(
            resolve_manifest_path(Path::new(r"C:\matches\game1"), "test", "/home/user/a.mp4"),
            Err(ProjectError::ForeignAbsolutePath { .. })
        ));
    }
}

#[test]
fn natural_sort_and_iso8601_timestamp_parsing() {
    let mut names = vec![
        "clip10.mp4",
        "clip2.mp4",
        "clip1.mp4",
        "Clip02.mp4",
        "clip20.mp4",
    ];
    names.sort_by(|a, b| natural_cmp(a, b));
    assert_eq!(
        names,
        vec![
            "clip1.mp4",
            "clip2.mp4",
            "Clip02.mp4",
            "clip10.mp4",
            "clip20.mp4"
        ]
    );

    assert_eq!(parse_iso8601_timestamp("1970-01-01T00:00:00Z"), Some(0));
    assert_eq!(
        parse_iso8601_timestamp("2024-02-29T12:34:56.789000Z"),
        Some(1_709_210_096)
    );
    assert_eq!(
        parse_iso8601_timestamp("2024-02-29T14:34:56+02:00"),
        Some(1_709_210_096)
    );
    assert_eq!(
        parse_iso8601_timestamp("2024-02-29 12:34:56"),
        Some(1_709_210_096)
    );
    for bad in [
        "2023-02-29T00:00:00Z",
        "2026-13-01T00:00:00Z",
        "2026-04-31T00:00:00Z",
        "2026-04-12T24:00:00Z",
        "not-a-timestamp",
    ] {
        assert_eq!(parse_iso8601_timestamp(bad), None, "bad={bad}");
    }
}

#[test]
fn gopro_chapters_group_detect_missing_and_duplicate_chapters_and_keep_transitive_order() {
    // GoPro Hero 6+ interleaves when sorted lexicographically (GX010142, GX010143, GX020142...)
    // and often repeats chapter 1's creation_time on chapter 2.
    let inputs = vec![
        ChapterMedia::with_timing("Left/GX020143.MP4", Some(1_700_005_000), Some(500.0)),
        ChapterMedia::with_timing("Left/GX010142.MP4", Some(1_700_000_000), Some(540.0)),
        ChapterMedia::with_timing("Left/GX010143.MP4", Some(1_700_005_000), Some(540.0)),
        ChapterMedia::with_timing("Left/GX020142.MP4", Some(1_700_000_000), Some(540.0)),
        ChapterMedia::with_timing("Left/GX030142.MP4", Some(1_700_000_000), Some(200.0)),
    ];
    let takes = group_camera_chapters(&inputs, &GroupingOptions::default());
    assert_eq!(takes.len(), 2);
    assert!(takes[0].warnings.is_empty() && takes[1].warnings.is_empty());
    assert_eq!(
        takes[0].chapters,
        vec![
            PathBuf::from("Left/GX010142.MP4"),
            PathBuf::from("Left/GX020142.MP4"),
            PathBuf::from("Left/GX030142.MP4"),
        ]
    );
    assert_eq!(takes[0].total_duration_secs, Some(1280.0));
    assert_eq!(
        takes[1].chapters,
        vec![
            PathBuf::from("Left/GX010143.MP4"),
            PathBuf::from("Left/GX020143.MP4"),
        ]
    );

    // Missing chapter (`GX010142` + `GX030142`) splits into separate contiguous runs
    // and emits `TakeWarning::MissingChapters` instead of silently shifting sync.
    let gap_inputs = vec![
        ChapterMedia::from_path("Left/GX010142.MP4"),
        ChapterMedia::from_path("Left/GX030142.MP4"),
    ];
    let gap_takes = group_camera_chapters(&gap_inputs, &GroupingOptions::default());
    assert_eq!(gap_takes.len(), 2);
    assert_eq!(
        gap_takes[0].chapters,
        vec![PathBuf::from("Left/GX010142.MP4")]
    );
    assert_eq!(
        gap_takes[1].chapters,
        vec![PathBuf::from("Left/GX030142.MP4")]
    );
    assert!(matches!(
        gap_takes[0].warnings.as_slice(),
        [TakeWarning::MissingChapters {
            recording,
            first_missing: 2,
            next_found: 3
        }] if recording == "GX0142"
    ));

    // Duplicate chapter number is surfaced via `TakeWarning::DuplicateChapter`.
    let dup_inputs = vec![
        ChapterMedia::from_path("card1/GX010142.MP4"),
        ChapterMedia::from_path("card2/GX010142.MP4"),
        ChapterMedia::from_path("card1/GX020142.MP4"),
    ];
    let dup_takes = group_camera_chapters(&dup_inputs, &GroupingOptions::default());
    assert_eq!(dup_takes.len(), 1);
    assert!(matches!(
        dup_takes[0].warnings.as_slice(),
        [TakeWarning::DuplicateChapter {
            recording,
            chapter: 1,
            paths
        }] if recording == "GX0142" && paths.len() == 2
    ));

    // Untimed mixed GoPro (`GOPR`, `GH`, `GX`) + generic files maintain a strict
    // transitive total order with recording ID prioritized over GH/GX codec family.
    let mixed = vec![
        ChapterMedia::from_path("GLtest.MP4"),
        ChapterMedia::from_path("GX010003.MP4"),
        ChapterMedia::from_path("GH010002.MP4"),
        ChapterMedia::from_path("GOPR0001.MP4"),
        ChapterMedia::from_path("GP010001.MP4"),
    ];
    let mixed_takes = group_camera_chapters(&mixed, &GroupingOptions::default());
    assert_eq!(mixed_takes.len(), 4);
    assert_eq!(
        mixed_takes[0].chapters,
        vec![PathBuf::from("GOPR0001.MP4"), PathBuf::from("GP010001.MP4")]
    );
    assert_eq!(mixed_takes[1].chapters, vec![PathBuf::from("GH010002.MP4")]);
    assert_eq!(mixed_takes[2].chapters, vec![PathBuf::from("GX010003.MP4")]);
    assert_eq!(mixed_takes[3].chapters, vec![PathBuf::from("GLtest.MP4")]);

    // Timestamp wraparound (`9999` -> `0001`) respects wall-clock timestamps.
    let wrap = vec![
        ChapterMedia::with_timing("GX010001.MP4", Some(1_700_004_000), Some(600.0)),
        ChapterMedia::with_timing("GX019999.MP4", Some(1_700_000_000), Some(600.0)),
    ];
    let wrap_takes = group_camera_chapters(&wrap, &GroupingOptions::default());
    assert_eq!(wrap_takes[0].chapters, vec![PathBuf::from("GX019999.MP4")]);
    assert_eq!(wrap_takes[1].chapters, vec![PathBuf::from("GX010001.MP4")]);
}

#[test]
fn dji_action_rollover_clock_offset_standalone_counters_and_gap_safety() {
    // DJI Osmo Action 4/5/6: filename encodes timestamp + counter; durations distinguish
    // 4 GB chapter rollovers (~0-2s gap) from a 15-minute halftime break.
    let dji_inputs = vec![
        ChapterMedia::with_timing("Left/DJI_20260412104500_0005_D.MP4", None, Some(400.0)),
        ChapterMedia::with_timing("Left/DJI_20260412100000_0001_D.MP4", None, Some(540.0)),
        ChapterMedia::with_timing("Left/DJI_20260412100900_0002_D.MP4", None, Some(540.0)),
        ChapterMedia::with_timing("Left/DJI_20260412101802_0003_D.MP4", None, Some(220.0)),
        ChapterMedia::with_timing("Left/DJI_20260412103600_0004_D.MP4", None, Some(540.0)),
    ];
    let takes = group_camera_chapters(&dji_inputs, &GroupingOptions::default());
    assert_eq!(takes.len(), 2);
    assert_eq!(
        takes[0].chapters,
        vec![
            PathBuf::from("Left/DJI_20260412100000_0001_D.MP4"),
            PathBuf::from("Left/DJI_20260412100900_0002_D.MP4"),
            PathBuf::from("Left/DJI_20260412101802_0003_D.MP4"),
        ]
    );
    assert_eq!(
        takes[1].chapters,
        vec![
            PathBuf::from("Left/DJI_20260412103600_0004_D.MP4"),
            PathBuf::from("Left/DJI_20260412104500_0005_D.MP4"),
        ]
    );

    // Mixed UTC container timestamp (`08:00Z`) + untagged chapter (`10:09` local)
    // reconciles the -2h timezone offset instead of creating a fake 2-hour split.
    let utc_0800 = parse_iso8601_timestamp("2026-04-12T08:00:00Z");
    let mixed_tz = vec![
        ChapterMedia::with_timing("Left/DJI_20260412100000_0001_D.MP4", utc_0800, Some(540.0)),
        ChapterMedia::with_timing("Left/DJI_20260412100900_0002_D.MP4", None, Some(540.0)),
    ];
    let tz_takes = group_camera_chapters(&mixed_tz, &GroupingOptions::default());
    assert_eq!(tz_takes.len(), 1);
    assert_eq!(tz_takes[0].chapters.len(), 2);

    // DJI Action 1/2 standalone counters (`DJI_0041`, `DJI_0042`, `DJI_0042_001`, `DJI_0043`)
    // stay ordered `[41]`, `[42, 42_001]`, `[43]` without lumping 41 and 43 together.
    let action1 = vec![
        ChapterMedia::from_path("DJI_0043.MP4"),
        ChapterMedia::from_path("DJI_0042_001.MP4"),
        ChapterMedia::from_path("DJI_0041.MP4"),
        ChapterMedia::from_path("DJI_0042.MP4"),
    ];
    let a1_takes = group_camera_chapters(&action1, &GroupingOptions::default());
    assert_eq!(a1_takes.len(), 3);
    assert_eq!(a1_takes[0].chapters, vec![PathBuf::from("DJI_0041.MP4")]);
    assert_eq!(
        a1_takes[1].chapters,
        vec![
            PathBuf::from("DJI_0042.MP4"),
            PathBuf::from("DJI_0042_001.MP4"),
        ]
    );
    assert_eq!(a1_takes[2].chapters, vec![PathBuf::from("DJI_0043.MP4")]);

    // Missing explicit subchapter (`DJI_0042` + `DJI_0042_002`) splits with MissingChapters warning.
    let a1_gap = vec![
        ChapterMedia::from_path("DJI_0042.MP4"),
        ChapterMedia::from_path("DJI_0042_002.MP4"),
    ];
    let a1_gap_takes = group_camera_chapters(&a1_gap, &GroupingOptions::default());
    assert_eq!(a1_gap_takes.len(), 2);
    assert!(matches!(
        a1_gap_takes[0].warnings.as_slice(),
        [TakeWarning::MissingChapters {
            recording,
            first_missing: 1,
            next_found: 2
        }] if recording == "DJI_0042"
    ));

    // Sequential camera counters without a bare base (`CAM01_0001`, `CAM01_0002`)
    // still split across a halftime gap rather than force-merging.
    let generic_counters = vec![
        ChapterMedia::with_timing("CAM01_0001.MP4", Some(1_700_000_000), Some(2700.0)),
        ChapterMedia::with_timing("CAM01_0002.MP4", Some(1_700_003_600), Some(2700.0)),
    ];
    assert_eq!(
        group_camera_chapters(&generic_counters, &GroupingOptions::default()).len(),
        2
    );
    // Natural ordering of explicit keyword bases (`game2_part1` before `game10_part1`).
    let explicit_natural = vec![
        ChapterMedia::from_path("game10_part1.mp4"),
        ChapterMedia::from_path("game2_part2.mp4"),
        ChapterMedia::from_path("game2_part1.mp4"),
    ];
    let en_takes = group_camera_chapters(&explicit_natural, &GroupingOptions::default());
    assert_eq!(en_takes.len(), 2);
    assert_eq!(
        en_takes[0].chapters,
        vec![
            PathBuf::from("game2_part1.mp4"),
            PathBuf::from("game2_part2.mp4"),
        ]
    );
    assert_eq!(
        en_takes[1].chapters,
        vec![PathBuf::from("game10_part1.mp4")]
    );
}

#[test]
fn stereo_take_pairing_aligns_across_missed_intermediate_take_and_clock_offset() {
    let base = Path::new("/matches/weekend");
    let mk = |path: &str, ts: i64, dur: Option<f64>| CameraTake {
        chapters: vec![base.join(path)],
        start_epoch_secs: Some(ts),
        total_duration_secs: dur,
        is_continuation: false,
        warnings: Vec::new(),
    };

    // Left recorded 10:00, 11:00, 12:00 (equal 2700s durations).
    // Right missed the 11:00 take AND its internal clock is 2 hours ahead (12:00, 14:00).
    let left = vec![
        mk("Left/L_10.mp4", 1_700_000_000, Some(2700.0)),
        mk("Left/L_11.mp4", 1_700_003_600, Some(2700.0)),
        mk("Left/L_12.mp4", 1_700_007_200, Some(2700.0)),
    ];
    let right = vec![
        mk("Right/R_10.mp4", 1_700_007_204, Some(2700.0)), // +7204s (~2h clock offset + 4s start skew)
        mk("Right/R_12.mp4", 1_700_014_402, Some(2700.0)),
    ];

    let outcome = build_project_from_takes(
        &[left, right],
        base,
        Some(&base.join("rig.json")),
        &GroupingOptions::default(),
    )
    .unwrap();

    // Must pair (10:00 <-> R_10) and (12:00 <-> R_12), leaving 11:00 unmatched!
    assert_eq!(outcome.project.periods.len(), 2);
    assert_eq!(
        outcome.project.periods[0].source,
        PeriodSource::Cameras {
            cameras: vec![vec!["Left/L_10.mp4".into()], vec!["Right/R_10.mp4".into()]]
        }
    );
    assert_eq!(
        outcome.project.periods[1].source,
        PeriodSource::Cameras {
            cameras: vec![vec!["Left/L_12.mp4".into()], vec!["Right/R_12.mp4".into()]]
        }
    );
    assert_eq!(outcome.unmatched_takes[0].len(), 1);
    assert_eq!(
        outcome.unmatched_takes[0][0].chapters,
        vec![base.join("Left/L_11.mp4")]
    );
    assert!(outcome.unmatched_takes[1].is_empty());
    assert!(outcome.warnings.iter().any(|w| matches!(
        w,
        GroupingWarning::TakeCountMismatch {
            counts,
            paired: 2
        } if counts == &[3, 2]
    )));
    assert!(
        !outcome
            .warnings
            .iter()
            .any(|w| matches!(w, GroupingWarning::AmbiguousTakePairing { .. }))
    );

    // Midpoint offset discovery: `[0, 3600]` vs `[0, 3608]` at 5s tolerance pairs BOTH at offset 4s.
    let tight = GroupingOptions {
        max_take_start_skew_secs: 5.0,
        ..GroupingOptions::default()
    };
    let mid_outcome = build_project_from_takes(
        &[
            vec![
                mk("Left/A.mp4", 1_700_000_000, Some(600.0)),
                mk("Left/B.mp4", 1_700_003_600, Some(600.0)),
            ],
            vec![
                mk("Right/A.mp4", 1_700_000_000, Some(600.0)),
                mk("Right/B.mp4", 1_700_003_608, Some(600.0)),
            ],
        ],
        base,
        None,
        &tight,
    )
    .unwrap();
    assert_eq!(mid_outcome.project.periods.len(), 2);
    assert!(mid_outcome.warnings.is_empty());

    // Fractional skew tolerance (`0.6s`) floors to 0s rather than rounding up to permit 1s residuals.
    let subsec = GroupingOptions {
        max_take_start_skew_secs: 0.6,
        ..GroupingOptions::default()
    };
    let subsec_outcome = build_project_from_takes(
        &[
            vec![
                mk("Left/A.mp4", 1_700_000_000, Some(600.0)),
                mk("Left/B.mp4", 1_700_003_600, Some(600.0)),
            ],
            vec![
                mk("Right/A.mp4", 1_700_000_000, Some(600.0)),
                mk("Right/B.mp4", 1_700_003_601, Some(600.0)),
            ],
        ],
        base,
        None,
        &subsec,
    )
    .unwrap();
    assert_eq!(subsec_outcome.project.periods.len(), 1);

    // Unknown duration (`None`) must not outscore a known 3s duration difference.
    let unknown_dur = build_project_from_takes(
        &[
            vec![
                mk("Left/A.mp4", 1_700_000_000, Some(2700.0)),
                mk("Left/B.mp4", 1_700_003_600, None),
            ],
            vec![mk("Right/A.mp4", 1_700_000_000, Some(2697.0))],
        ],
        base,
        None,
        &GroupingOptions::default(),
    )
    .unwrap();
    assert_eq!(
        unknown_dur.project.periods[0].source,
        PeriodSource::Cameras {
            cameras: vec![vec!["Left/A.mp4".into()], vec!["Right/A.mp4".into()]]
        }
    );
    assert!(unknown_dur.warnings.iter().any(|w| matches!(
        w,
        GroupingWarning::AmbiguousTakePairing {
            camera: 1,
            paired: 1
        }
    )));

    // Intra-offset DP ambiguity (`[0, 3600, 7200]` vs `[0, 3540, 3660, 7200]`) is detected.
    let intra = build_project_from_takes(
        &[
            vec![
                mk("Left/A.mp4", 1_700_000_000, Some(600.0)),
                mk("Left/B.mp4", 1_700_003_600, Some(600.0)),
                mk("Left/C.mp4", 1_700_007_200, Some(600.0)),
            ],
            vec![
                mk("Right/A.mp4", 1_700_000_000, Some(600.0)),
                mk("Right/B1.mp4", 1_700_003_540, Some(600.0)),
                mk("Right/B2.mp4", 1_700_003_660, Some(600.0)),
                mk("Right/C.mp4", 1_700_007_200, Some(600.0)),
            ],
        ],
        base,
        None,
        &GroupingOptions::default(),
    )
    .unwrap();
    assert_eq!(intra.project.periods.len(), 3);
    assert!(intra.warnings.iter().any(|w| matches!(
        w,
        GroupingWarning::AmbiguousTakePairing {
            camera: 1,
            paired: 3
        }
    )));

    // Post-gap GoPro continuation (`[1]` and `[3, 4]` with shared `creation_time`)
    // never pairs `[3, 4]` against Right's full `[1, 2, 3, 4]` take.
    let left_gp = group_camera_chapters(
        &[
            ChapterMedia::with_timing(
                base.join("Left/GX010142.MP4"),
                Some(1_700_000_000),
                Some(540.0),
            ),
            ChapterMedia::with_timing(
                base.join("Left/GX030142.MP4"),
                Some(1_700_000_000),
                Some(540.0),
            ),
            ChapterMedia::with_timing(
                base.join("Left/GX040142.MP4"),
                Some(1_700_000_000),
                Some(540.0),
            ),
        ],
        &GroupingOptions::default(),
    );
    let right_gp = group_camera_chapters(
        &[
            ChapterMedia::with_timing(
                base.join("Right/GX010088.MP4"),
                Some(1_700_000_000),
                Some(540.0),
            ),
            ChapterMedia::with_timing(
                base.join("Right/GX020088.MP4"),
                Some(1_700_000_000),
                Some(540.0),
            ),
            ChapterMedia::with_timing(
                base.join("Right/GX030088.MP4"),
                Some(1_700_000_000),
                Some(540.0),
            ),
            ChapterMedia::with_timing(
                base.join("Right/GX040088.MP4"),
                Some(1_700_000_000),
                Some(540.0),
            ),
        ],
        &GroupingOptions::default(),
    );
    assert!(!left_gp[0].is_continuation && left_gp[1].is_continuation);
    let gp_paired = build_project_from_takes(
        &[left_gp, right_gp],
        base,
        None,
        &GroupingOptions::default(),
    )
    .unwrap();
    assert_eq!(gp_paired.project.periods.len(), 1);
    assert_eq!(
        gp_paired.project.periods[0].source,
        PeriodSource::Cameras {
            cameras: vec![
                vec!["Left/GX010142.MP4".into()],
                vec![
                    "Right/GX010088.MP4".into(),
                    "Right/GX020088.MP4".into(),
                    "Right/GX030088.MP4".into(),
                    "Right/GX040088.MP4".into(),
                ],
            ]
        }
    );
    assert_eq!(gp_paired.unmatched_takes[0].len(), 1);
    assert!(gp_paired.unmatched_takes[0][0].is_continuation);

    // Evenly spaced 1-hour takes with equal durations where Right has 2 of 3 takes
    // chooses closest clock offset (0s) AND surfaces `AmbiguousTakePairing`.
    let even_left = vec![
        mk("Left/G1.mp4", 1_700_000_000, Some(2700.0)),
        mk("Left/G2.mp4", 1_700_003_600, Some(2700.0)),
        mk("Left/G3.mp4", 1_700_007_200, Some(2700.0)),
    ];
    let even_right = vec![
        mk("Right/G1.mp4", 1_700_000_000, Some(2700.0)),
        mk("Right/G2.mp4", 1_700_003_600, Some(2700.0)),
    ];
    let amb = build_project_from_takes(
        &[even_left, even_right],
        base,
        None,
        &GroupingOptions::default(),
    )
    .unwrap();
    assert!(amb.warnings.iter().any(|w| matches!(
        w,
        GroupingWarning::AmbiguousTakePairing {
            camera: 1,
            paired: 2
        }
    )));
    assert_eq!(
        amb.unmatched_takes[0][0].chapters,
        vec![base.join("Left/G3.mp4")]
    );
}

#[test]
fn stereo_take_pairing_propagates_duration_and_chapter_sequence_warnings() {
    let base = Path::new("/matches/weekend");
    let left_takes = vec![CameraTake {
        chapters: vec![
            base.join("Left/L1_a.mp4"),
            base.join("Left/L1_b.mp4"),
            base.join("Left/L1_c.mp4"),
        ],
        start_epoch_secs: Some(1_700_000_000),
        total_duration_secs: Some(2700.0),
        is_continuation: false,
        warnings: vec![TakeWarning::MissingChapters {
            recording: "GX0142".into(),
            first_missing: 2,
            next_found: 3,
        }],
    }];
    let right_takes = vec![CameraTake {
        chapters: vec![base.join("Right/R1_a.mp4"), base.join("Right/R1_b.mp4")],
        start_epoch_secs: Some(1_700_000_005),
        total_duration_secs: Some(1500.0),
        is_continuation: false,
        warnings: Vec::new(),
    }];

    let outcome = build_project_from_takes(
        &[left_takes, right_takes],
        base,
        Some(&base.join("rig.json")),
        &GroupingOptions::default(),
    )
    .unwrap();

    assert_eq!(outcome.project.periods.len(), 1);
    assert!(outcome.warnings.iter().any(|w| matches!(
        w,
        GroupingWarning::DurationMismatch { period_id, .. } if period_id == "period-1"
    )));
    assert!(
        outcome
            .warnings
            .iter()
            .any(|w| matches!(w, GroupingWarning::ChapterSequenceIssue { camera: 0, .. }))
    );
}

#[test]
fn scan_video_dir_filters_sidecars_hidden_files_and_sorts_naturally() {
    let dir = tempfile::tempdir().unwrap();
    for name in [
        "GX020142.MP4",
        "GX010142.MP4",
        "GX010142.LRV",
        "GX010142.THM",
        "DJI_0001.SRT",
        ".hidden.mp4",
        "notes.json",
        "clip10.mov",
        "clip2.mov",
    ] {
        std::fs::write(dir.path().join(name), b"x").unwrap();
    }
    std::fs::create_dir(dir.path().join("subdir.mp4")).unwrap();

    let found = scan_video_dir(dir.path()).unwrap();
    let names: Vec<String> = found
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names,
        vec!["clip2.mov", "clip10.mov", "GX010142.MP4", "GX020142.MP4"]
    );
}

#[cfg(feature = "ffmpeg")]
#[test]
fn probe_chapter_media_reads_container_timing_and_guards_non_utf8_paths() {
    use ffmpeg_next as ffmpeg;

    #[cfg(unix)]
    {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let bad = Path::new(OsStr::from_bytes(b"/tmp/non_utf8_\xff.mkv"));
        assert!(super::group::probe_chapter_media(bad).is_err());
    }

    fn write_chapter_mkv(path: &Path, frames: usize, creation_time: Option<&str>) {
        crate::init();
        let codec = ffmpeg::encoder::find_by_name("ffv1").expect("ffv1 encoder");
        let mut output = ffmpeg::format::output(path).unwrap();
        if let Some(ts) = creation_time {
            let mut meta = ffmpeg::Dictionary::new();
            meta.set("creation_time", ts);
            output.set_metadata(meta);
        }
        let mut stream = output.add_stream(codec).unwrap();
        let mut enc = ffmpeg::codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()
            .unwrap();
        enc.set_width(64);
        enc.set_height(64);
        enc.set_format(ffmpeg::format::Pixel::YUV420P);
        enc.set_time_base((1, 10));
        enc.set_frame_rate(Some((10, 1)));
        enc.set_gop(1);
        stream.set_parameters(&enc);
        let mut enc = enc.open().unwrap();
        stream.set_parameters(&enc);
        stream.set_time_base((1, 10));
        output.write_header().unwrap();
        let out_tb = output.stream(0).unwrap().time_base();

        let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, 64, 64);
        frame.data_mut(0).fill(128);
        frame.data_mut(1).fill(128);
        frame.data_mut(2).fill(128);
        let mut pkt = ffmpeg::Packet::empty();
        for i in 0..frames {
            frame.set_pts(Some(i as i64));
            enc.send_frame(&frame).unwrap();
            while enc.receive_packet(&mut pkt).is_ok() {
                pkt.set_stream(0);
                pkt.rescale_ts((1, 10), out_tb);
                pkt.write_interleaved(&mut output).unwrap();
            }
        }
        enc.send_eof().unwrap();
        while enc.receive_packet(&mut pkt).is_ok() {
            pkt.set_stream(0);
            pkt.rescale_ts((1, 10), out_tb);
            pkt.write_interleaved(&mut output).unwrap();
        }
        output.write_trailer().unwrap();
    }

    let dir = tempfile::tempdir().unwrap();
    let c1 = dir.path().join("cam_001.mkv");
    let c2 = dir.path().join("cam_002.mkv");
    let c3 = dir.path().join("DJI_20260412120500_0003_D.mkv");
    let c4 = dir.path().join("DJI_20260412120502_0004_D.mkv");
    write_chapter_mkv(&c1, 20, Some("2026-04-12T10:00:00.000000Z"));
    write_chapter_mkv(&c2, 20, Some("2026-04-12T10:00:02.000000Z"));
    // DJI chapter 3 has UTC container tag (10:05Z vs 12:05 local filename); chapter 4 has no container tag.
    write_chapter_mkv(&c3, 20, Some("2026-04-12T10:05:00.000000Z"));
    write_chapter_mkv(&c4, 20, None);

    let probed: Vec<ChapterMedia> = [&c1, &c2, &c3, &c4]
        .iter()
        .map(|p| super::group::probe_chapter_media(p).unwrap())
        .collect();
    assert!(probed[0].start_epoch_secs.is_some());
    assert!(probed[3].start_epoch_secs.is_none());
    for m in &probed {
        let dur = m.duration_secs.expect("probed duration");
        assert!(
            (dur - 2.0).abs() < 0.25,
            "unexpected duration {dur} for {:?}",
            m.path
        );
    }

    let takes = group_camera_chapters(&probed, &GroupingOptions::default());
    assert_eq!(takes.len(), 2);
    assert_eq!(takes[0].chapters, vec![c1, c2]);
    assert_eq!(takes[1].chapters, vec![c3, c4]);
}

#[test]
fn project_selection_and_stacked_replay_manifest_helpers() {
    use super::{ProjectSelection, capture_package_manifest_path};

    let p = Project {
        schema_version: PROJECT_SCHEMA_VERSION,
        title: Some("Cup".into()),
        calibration: Some("cal.json".into()),
        periods: vec![
            Period {
                id: "g1-h1".into(),
                label: Some("Game 1 H1".into()),
                group: Some("game-1".into()),
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["a.mp4".into()]],
                },
                calibration: None,
                sync: None,
                audio: None,
                clips: Vec::new(),
            },
            Period {
                id: "g1-h2".into(),
                label: Some("Game 1 H2".into()),
                group: Some("game-1".into()),
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["b.mp4".into()]],
                },
                calibration: None,
                sync: None,
                audio: None,
                clips: Vec::new(),
            },
            Period {
                id: "g2-h1".into(),
                label: None,
                group: Some("game-2".into()),
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["c.mp4".into()]],
                },
                calibration: None,
                sync: None,
                audio: None,
                clips: Vec::new(),
            },
        ],
    };
    let base = Path::new("/matches");

    // Ordered period selection, duplicates, empty, and unknown IDs.
    let ordered = p
        .resolve_selection(
            base,
            &ProjectSelection::Periods(vec!["g2-h1".into(), "g1-h1".into()]),
        )
        .unwrap();
    let ids: Vec<&str> = ordered.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids, vec!["g2-h1", "g1-h1"]);
    assert!(matches!(
        p.resolve_selection(base, &ProjectSelection::Periods(Vec::new())),
        Err(ProjectError::NoPeriods)
    ));
    assert!(matches!(
        p.resolve_selection(
            base,
            &ProjectSelection::Periods(vec!["g1-h1".into(), "g1-h1".into()])
        ),
        Err(ProjectError::DuplicatePeriodId { .. })
    ));
    assert!(matches!(
        p.resolve_selection(base, &ProjectSelection::Periods(vec!["missing".into()])),
        Err(ProjectError::PeriodNotFound { .. })
    ));

    // Group selection and missing group.
    let g1 = p
        .resolve_selection(base, &ProjectSelection::Group("game-1".into()))
        .unwrap();
    assert_eq!(g1.len(), 2);
    assert!(matches!(
        p.resolve_selection(base, &ProjectSelection::Group("game-9".into())),
        Err(ProjectError::PeriodNotFound { .. })
    ));

    // Stacked replay capture package manifest helper + portable relative paths.
    let manifest_path = capture_package_manifest_path(Path::new("/captures/match1_raw.mkv"));
    assert_eq!(
        manifest_path,
        PathBuf::from("/captures/match1_raw.reco-project.json")
    );
    let replay_proj = Project::for_stacked_replay(
        Path::new("/captures"),
        Path::new("/captures/match1_raw.mkv"),
        Some(Path::new("/rigs/cal.json")),
        2,
        1,
        2,
        Some("Live Session".into()),
    )
    .unwrap();
    assert_eq!(replay_proj.calibration.as_deref(), Some("../rigs/cal.json"));
    assert_eq!(
        replay_proj.periods[0].source,
        PeriodSource::Stacked {
            path: "match1_raw.mkv".into(),
            rows: 2,
            cols: 1,
            camera_count: 2,
        }
    );
    assert_eq!(replay_proj.periods[0].audio, Some(PeriodAudio::None {}));

    // Oversized identifiers and display labels are rejected to bound result and metadata memory.
    let mut huge_label = replay_proj.clone();
    huge_label.periods[0].label = Some("x".repeat(512));
    assert!(matches!(
        huge_label.validate(),
        Err(ProjectError::InvalidText { .. })
    ));
    let mut huge_id = replay_proj.clone();
    huge_id.periods[0].id = "p".repeat(200);
    assert!(matches!(
        huge_id.validate(),
        Err(ProjectError::InvalidIdentifier { .. })
    ));
    let mut huge_path = replay_proj;
    huge_path.calibration = Some(format!("{}.json", "a".repeat(4100)));
    assert!(matches!(
        huge_path.validate(),
        Err(ProjectError::InvalidPath { .. })
    ));

    // Directory symlink (`usb -> real/storage`) must store portable relative paths from
    // the canonical directory (`../../cal.json`) that resolve identically via both paths.
    #[cfg(unix)]
    {
        let dir = tempfile::tempdir().unwrap();
        let real_storage = dir.path().join("real/storage");
        std::fs::create_dir_all(&real_storage).unwrap();
        let cal = dir.path().join("cal.json");
        std::fs::write(&cal, b"{}").unwrap();
        let rig = real_storage.join("rig.mkv");
        std::fs::write(&rig, b"mkv").unwrap();
        let usb = dir.path().join("usb");
        std::os::unix::fs::symlink(&real_storage, &usb).unwrap();

        assert_eq!(
            portable_relative_path(&usb, &cal).unwrap(),
            "../../cal.json"
        );
        let manifest_proj =
            Project::for_stacked_replay(&usb, &usb.join("rig.mkv"), Some(&cal), 2, 1, 2, None)
                .unwrap();
        assert_eq!(manifest_proj.calibration.as_deref(), Some("../../cal.json"));
        assert_eq!(
            manifest_proj.periods[0].source,
            PeriodSource::Stacked {
                path: "rig.mkv".into(),
                rows: 2,
                cols: 1,
                camera_count: 2,
            }
        );

        let manifest_via_usb = usb.join("rig.reco-project.json");
        let manifest_via_real = real_storage.join("rig.reco-project.json");
        manifest_proj.save(&manifest_via_usb).unwrap();
        assert!(manifest_via_real.exists());

        let canon_cal = std::fs::canonicalize(&cal).unwrap();
        let canon_rig = std::fs::canonicalize(&rig).unwrap();
        for manifest_path in [&manifest_via_usb, &manifest_via_real] {
            let loaded = Project::from_file(manifest_path).unwrap();
            let resolved = loaded.resolve_all(manifest_path.parent().unwrap()).unwrap();
            assert_eq!(
                std::fs::canonicalize(resolved[0].calibration.as_deref().unwrap()).unwrap(),
                canon_cal
            );
            assert_eq!(
                std::fs::canonicalize(resolved[0].source.file_paths()[0]).unwrap(),
                canon_rig
            );
        }

        // Absolute manifest paths traversing a symlinked directory via `..` must resolve
        // symlink parents identically to the OS (`$TMP/usb/../game.mp4` -> `$TMP/real/game.mp4`).
        let real_game = dir.path().join("real/game.mp4");
        std::fs::write(&real_game, b"game").unwrap();
        let abs_via_link = format!("{}/../game.mp4", usb.to_str().unwrap());
        let resolved_abs = resolve_manifest_path(dir.path(), "cameras[0][0]", &abs_via_link)
            .expect("resolve absolute path with symlink parent");
        assert_eq!(
            std::fs::canonicalize(&resolved_abs).unwrap(),
            std::fs::canonicalize(&real_game).unwrap()
        );
    }
}
