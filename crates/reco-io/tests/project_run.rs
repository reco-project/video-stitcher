//! Integration tests for multi-period project execution, chaptered combined export,
//! and live stacked-replay capture package manifests.

#![cfg(feature = "ffmpeg")]

mod common;

use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::fixtures::stereo_calibration;
use ffmpeg_next as ffmpeg;
use reco_io::ffmpeg::decoder::VideoDecoder;
use reco_io::output::{AudioMode, AudioMuteControl, Container, Quality};
use reco_io::project::run::{
    ProjectExportMode, ProjectRunError, ProjectRunHooks, ProjectRunOptions, run_project_job,
};
use reco_io::project::{
    Period, PeriodAudio, PeriodClip, PeriodSource, PeriodSync, Project, ProjectSelection,
    capture_package_manifest_path,
};
use reco_io::{
    OutputGeometry, ReplayConfig, SourceSpec, StitchConfig, StitchHooks, run_stitch_job,
};

fn run_ffmpeg(args: &[&str]) {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error"])
        .args(args)
        .output()
        .expect("spawn ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg {:?} failed:\n{}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn make_av_clip(path: &Path, secs: u32, freq_hz: u32, luma_color: &str) {
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        &format!("color=c={luma_color}:s=64x64:r=30:d={secs}"),
        "-f",
        "lavfi",
        "-i",
        &format!("sine=frequency={freq_hz}:sample_rate=48000:duration={secs}"),
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        path.to_str().unwrap(),
    ]);
}

fn decode_video_frame_count(path: &Path) -> usize {
    let mut dec = VideoDecoder::open_software(path).unwrap();
    let mut prev_ts: Option<i64> = None;
    let mut count = 0usize;
    while let Some(frame) = dec.next_frame().unwrap() {
        if let Some(prev) = prev_ts {
            assert!(
                frame.timestamp_us > prev,
                "{}: decoded video timestamp went backward ({prev} -> {})",
                path.display(),
                frame.timestamp_us
            );
        }
        prev_ts = Some(frame.timestamp_us);
        count += 1;
    }
    count
}

fn tone_hz_in(path: &Path, ss: &str, duration: &str) -> f64 {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-ss", ss, "-t", duration, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1",
        ])
        .output()
        .expect("decode audio");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let samples: Vec<f32> = out
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert!(!samples.is_empty(), "empty decoded audio at ss={ss}");
    let crossings = samples
        .windows(2)
        .filter(|p| p[0] <= 0.0 && p[1] > 0.0)
        .count();
    crossings as f64 * 48_000.0 / samples.len() as f64
}

fn ffprobe_chapters(path: &Path) -> Vec<(f64, f64, String)> {
    let out = Command::new("ffprobe")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_chapters",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .expect("spawn ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    val["chapters"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|c| {
            let start = c["start_time"].as_str().unwrap().parse::<f64>().unwrap();
            let end = c["end_time"].as_str().unwrap().parse::<f64>().unwrap();
            let title = c["tags"]["title"].as_str().unwrap_or("").to_owned();
            (start, end, title)
        })
        .collect()
}

fn assert_monotonic_stream_dts(path: &Path, kind: ffmpeg::media::Type, label: &str) {
    let mut ictx = ffmpeg::format::input(path).unwrap();
    let stream = ictx.streams().best(kind).expect("expected stream");
    let idx = stream.index();
    let mut prev: Option<i64> = None;
    let mut count = 0usize;
    for (s, pkt) in ictx.packets() {
        if s.index() != idx {
            continue;
        }
        count += 1;
        // Matroska video streams omit DTS on B-frames (decoded PTS monotonicity is checked
        // in `decode_video_frame_count`); verify every explicit DTS is strictly increasing.
        let Some(dts) = pkt.dts() else {
            continue;
        };
        if let Some(p) = prev {
            assert!(dts > p, "{label}: non-monotonic DTS {p} -> {dts}");
        }
        prev = Some(dts);
    }
    assert!(count > 0, "{label}: expected packets");
}

fn fast_cpu_stitch_config() -> StitchConfig {
    StitchConfig {
        cpu_stitch: true,
        geometry: OutputGeometry::Fixed {
            width: 64,
            height: 64,
            fixed_pose: None,
        },
        encoder_name: Some("libx264".into()),
        preset: Some("ultrafast".into()),
        quality: Quality::Value(80),
        ..Default::default()
    }
}

#[test]
fn separate_and_combined_project_export_handles_multi_chapter_clips_and_chapters() {
    let dir = tempfile::tempdir().unwrap();
    let cal_a = dir.path().join("cal_a.json");
    let cal_b = dir.path().join("cal_b.json");
    stereo_calibration(64, 64).to_file(&cal_a).unwrap();
    let mut cal2 = stereo_calibration(64, 64);
    cal2.framing.yaw = 0.05;
    cal2.to_file(&cal_b).unwrap();

    // Period 1 ("half-1"): 2 chapters x 1s (2s total, 450 Hz in ch0, 750 Hz in ch1), 2 clips.
    let p1_c0 = dir.path().join("p1_c0.mp4");
    let p1_c1 = dir.path().join("p1_c1.mp4");
    // Period 2 ("half-2"): 1 chapter x 1s (1150 Hz) with its own calibration override.
    let p2_c0 = dir.path().join("p2_c0.mp4");
    make_av_clip(&p1_c0, 1, 450, "gray");
    make_av_clip(&p1_c1, 1, 750, "black");
    make_av_clip(&p2_c0, 1, 1150, "silver");

    let project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: Some("Tournament Match".into()),
        calibration: Some("cal_a.json".into()),
        periods: vec![
            Period {
                id: "half-1".into(),
                label: Some("1st Half".into()),
                group: Some("game-1".into()),
                source: PeriodSource::Cameras {
                    cameras: vec![
                        vec!["p1_c0.mp4".into(), "p1_c1.mp4".into()],
                        vec!["p1_c0.mp4".into(), "p1_c1.mp4".into()],
                    ],
                },
                calibration: None,
                sync: Some(PeriodSync::with_offset_us(0)),
                audio: Some(PeriodAudio::Camera { index: 0 }),
                clips: vec![
                    PeriodClip {
                        start_secs: 0.0,
                        end_secs: Some(0.5),
                        label: Some("Kickoff".into()),
                    },
                    PeriodClip {
                        start_secs: 1.0,
                        end_secs: Some(1.5),
                        label: Some("Goal 1".into()),
                    },
                ],
            },
            Period {
                id: "half-2".into(),
                label: Some("2nd Half".into()),
                group: Some("game-1".into()),
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["p2_c0.mp4".into()], vec!["p2_c0.mp4".into()]],
                },
                calibration: Some("cal_b.json".into()),
                sync: None,
                audio: Some(PeriodAudio::Camera { index: 0 }),
                clips: Vec::new(),
            },
        ],
    };

    // 1. Separate per-period / per-clip export.
    let sep_dir = dir.path().join("separate");
    let stop = Arc::new(AtomicBool::new(false));
    let sep_res = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::Group("game-1".into()),
            export: ProjectExportMode::Separate {
                output_dir: sep_dir.clone(),
                extension: None,
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    assert_eq!(sep_res.entries.len(), 3);
    assert_eq!(sep_res.total_frames, 60); // 15 + 15 + 30
    assert_eq!(sep_res.chapters_written, 0);
    assert!(sep_dir.join("half-1_clip01.mp4").exists());
    assert!(sep_dir.join("half-1_clip02.mp4").exists());
    assert!(sep_dir.join("half-2.mp4").exists());
    assert_eq!(
        decode_video_frame_count(&sep_dir.join("half-1_clip01.mp4")),
        15
    );
    assert_eq!(
        decode_video_frame_count(&sep_dir.join("half-1_clip02.mp4")),
        15
    );
    assert_eq!(decode_video_frame_count(&sep_dir.join("half-2.mp4")), 30);
    assert!((tone_hz_in(&sep_dir.join("half-1_clip01.mp4"), "0.1", "0.25") - 450.0).abs() < 30.0);
    assert!((tone_hz_in(&sep_dir.join("half-1_clip02.mp4"), "0.1", "0.25") - 750.0).abs() < 30.0);
    assert!((tone_hz_in(&sep_dir.join("half-2.mp4"), "0.2", "0.4") - 1150.0).abs() < 30.0);

    // 2. Combined chaptered export in BOTH MP4 and MKV.
    for (filename, container) in [
        ("combined.mp4", Container::Mp4),
        ("combined.mkv", Container::Mkv),
    ] {
        let out_file = dir.path().join(filename);
        let mut cfg = fast_cpu_stitch_config();
        cfg.container = Some(container);
        let comb_res = run_project_job(
            &project,
            dir.path(),
            ProjectRunOptions {
                selection: ProjectSelection::All,
                export: ProjectExportMode::Combined {
                    output: out_file.clone(),
                },
                default_calibration: None,
                audio_override: None,
                stitch_config: cfg,
            },
            ProjectRunHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(
            comb_res.combined_output.as_deref(),
            Some(out_file.as_path())
        );
        assert_eq!(comb_res.chapters_written, 3);
        assert_eq!(comb_res.total_frames, 60);
        let ts = decode_video_timestamps_us(&out_file);
        assert_eq!(ts.len(), 60);
        assert_monotonic_stream_dts(&out_file, ffmpeg::media::Type::Video, filename);
        assert_monotonic_stream_dts(&out_file, ffmpeg::media::Type::Audio, filename);

        let chapters = ffprobe_chapters(&out_file);
        assert_eq!(chapters.len(), 3, "{filename}: expected 3 chapters");
        assert_eq!(chapters[0].2, "Kickoff");
        assert_eq!(chapters[1].2, "Goal 1");
        assert_eq!(chapters[2].2, "2nd Half");
        assert!(
            (chapters[0].0 * 1_000_000.0 - ts[0] as f64).abs() <= 2_500.0
                && ((chapters[0].1 - chapters[0].0) - 0.5).abs() < 0.01
        );
        assert!(
            (chapters[1].0 * 1_000_000.0 - ts[15] as f64).abs() <= 2_500.0
                && ((chapters[1].1 - chapters[1].0) - 0.5).abs() < 0.01
        );
        assert!(
            (chapters[2].0 * 1_000_000.0 - ts[30] as f64).abs() <= 2_500.0
                && ((chapters[2].1 - chapters[2].0) - 1.0).abs() < 0.01
        );

        assert!((tone_hz_in(&out_file, "0.1", "0.25") - 450.0).abs() < 35.0);
        assert!((tone_hz_in(&out_file, "0.6", "0.25") - 750.0).abs() < 35.0);
        assert!((tone_hz_in(&out_file, "1.25", "0.4") - 1150.0).abs() < 35.0);
    }
}

#[test]
fn stacked_replay_capture_package_manifest_reopens_seamlessly_offline() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("rig.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();
    let cam = dir.path().join("cam.mp4");
    make_av_clip(&cam, 1, 500, "gray");

    let live_out = dir.path().join("live.mp4");
    let replay_path = dir.path().join("match_raw.mkv");
    let stop = Arc::new(AtomicBool::new(false));
    let mut live_cfg = fast_cpu_stitch_config();
    live_cfg.max_frames = Some(15);
    live_cfg.replay = Some(ReplayConfig::new(&replay_path));
    live_cfg.audio = Some(AudioMode::Disabled);
    run_stitch_job(
        SourceSpec::stereo_files(cam.as_path(), cam.as_path()).into(),
        cal_path.as_path().into(),
        &live_out,
        live_cfg,
        StitchHooks::default(),
        &stop,
    )
    .unwrap();
    assert!(replay_path.exists());

    // Emit portable capture package manifest alongside replay and reload it cleanly offline.
    let manifest_path = capture_package_manifest_path(&replay_path);
    assert_eq!(
        manifest_path.file_name().and_then(|n| n.to_str()),
        Some("match_raw.reco-project.json")
    );
    let manifest = Project::for_stacked_replay(
        dir.path(),
        &replay_path,
        Some(&cal_path),
        2,
        1,
        2,
        Some("Live Match".into()),
    )
    .unwrap();
    manifest.save(&manifest_path).unwrap();

    let reloaded = Project::from_file(&manifest_path).unwrap();
    let offline_out = dir.path().join("offline_restitched.mp4");
    let res = run_project_job(
        &reloaded,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: offline_out.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    assert_eq!(res.total_frames, 15);
    assert_eq!(decode_video_frame_count(&offline_out), 15);
    let chapters = ffprobe_chapters(&offline_out);
    assert_eq!(chapters.len(), 1);
    assert_eq!(chapters[0].2, "Live Capture");
}

#[test]
fn project_run_preflight_rejects_missing_calibration_collisions_and_mixed_audio() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();
    let clip = dir.path().join("clip.mp4");
    make_av_clip(&clip, 1, 500, "gray");

    let no_cal_project = Project::new(vec![Period {
        id: "p1".into(),
        label: None,
        group: None,
        source: PeriodSource::Cameras {
            cameras: vec![vec!["clip.mp4".into()], vec!["clip.mp4".into()]],
        },
        calibration: None,
        sync: None,
        audio: Some(PeriodAudio::None {}),
        clips: Vec::new(),
    }]);

    let stop = Arc::new(AtomicBool::new(false));
    let missing_cal = run_project_job(
        &no_cal_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: dir.path().join("out.mp4"),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(matches!(
        missing_cal,
        Err(ProjectRunError::MissingCalibration { ref period_id }) if period_id == "p1"
    ));

    // Output colliding with an input video must fail preflight before overwriting input.
    let collide = run_project_job(
        &no_cal_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: clip.clone(),
            },
            default_calibration: Some(cal_path.clone()),
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(matches!(
        collide,
        Err(ProjectRunError::OutputCollision { .. })
    ));

    // Mixed audio presence across periods must fail cleanly in Combined mode.
    let mixed_audio_project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![
            Period {
                id: "audible".into(),
                label: None,
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["clip.mp4".into()], vec!["clip.mp4".into()]],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::Camera { index: 0 }),
                clips: Vec::new(),
            },
            Period {
                id: "silent".into(),
                label: None,
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["clip.mp4".into()], vec!["clip.mp4".into()]],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::None {}),
                clips: Vec::new(),
            },
        ],
    };
    let mut cfg = fast_cpu_stitch_config();
    cfg.max_frames = Some(5);
    let mixed_out = dir.path().join("mixed.mp4");
    let mixed_res = run_project_job(
        &mixed_audio_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: mixed_out.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: cfg,
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(matches!(
        mixed_res,
        Err(ProjectRunError::IncompatibleCombinedSegment { .. })
    ));
    assert!(!mixed_out.exists());

    // Pre-cancelled execution returns Cancelled immediately.
    let cancelled = Arc::new(AtomicBool::new(true));
    let cancel_res = run_project_job(
        &no_cal_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: dir.path().join("cancelled.mp4"),
            },
            default_calibration: Some(cal_path.clone()),
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &cancelled,
    );
    assert!(matches!(cancel_res, Err(ProjectRunError::Cancelled)));

    // Unselected period footage must remain protected when running with `--period`.
    let clip2 = dir.path().join("clip2.mp4");
    make_av_clip(&clip2, 1, 700, "black");
    let clip2_bytes = std::fs::read(&clip2).unwrap();
    let two_period_project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![
            Period {
                id: "p1".into(),
                label: None,
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["clip.mp4".into()], vec!["clip.mp4".into()]],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::None {}),
                clips: Vec::new(),
            },
            Period {
                id: "p2".into(),
                label: None,
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["clip2.mp4".into()], vec!["clip2.mp4".into()]],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::None {}),
                clips: Vec::new(),
            },
        ],
    };
    let unselected_collide = run_project_job(
        &two_period_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::Periods(vec!["p1".into()]),
            export: ProjectExportMode::Combined {
                output: clip2.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(matches!(
        unselected_collide,
        Err(ProjectRunError::OutputCollision { .. })
    ));
    assert_eq!(std::fs::read(&clip2).unwrap(), clip2_bytes);

    // Project-level default calibration must remain protected even when every period overrides it
    // and even when the default calibration path contains a non-existent `missing/../` segment.
    let override_cal = dir.path().join("override_cal.json");
    stereo_calibration(64, 64).to_file(&override_cal).unwrap();
    let default_cal_bytes = std::fs::read(&cal_path).unwrap();
    let overridden_project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("missing/../cal.json".into()),
        periods: vec![Period {
            id: "p1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["clip.mp4".into()], vec!["clip.mp4".into()]],
            },
            calibration: Some("override_cal.json".into()),
            sync: None,
            audio: Some(PeriodAudio::None {}),
            clips: Vec::new(),
        }],
    };
    let default_cal_collide = run_project_job(
        &overridden_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: cal_path.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(matches!(
        default_cal_collide,
        Err(ProjectRunError::OutputCollision { .. })
    ));
    assert_eq!(std::fs::read(&cal_path).unwrap(), default_cal_bytes);

    // Sibling symlink collision (`out/p2.mp4 -> p1.mp4`) traversed through a non-existent
    // directory (`new/../out`) must be caught after directory creation before rendering.
    #[cfg(unix)]
    {
        let real_out = dir.path().join("symlink_sibling_out");
        std::fs::create_dir_all(&real_out).unwrap();
        let p1_file = real_out.join("p1.mp4");
        std::fs::write(&p1_file, b"sentinel").unwrap();
        std::os::unix::fs::symlink(&p1_file, real_out.join("p2.mp4")).unwrap();
        let trav_out = dir.path().join("absent_dir/../symlink_sibling_out");
        let sib_res = run_project_job(
            &two_period_project,
            dir.path(),
            ProjectRunOptions {
                selection: ProjectSelection::All,
                export: ProjectExportMode::Separate {
                    output_dir: trav_out,
                    extension: None,
                },
                default_calibration: None,
                audio_override: None,
                stitch_config: fast_cpu_stitch_config(),
            },
            ProjectRunHooks::default(),
            &stop,
        );
        assert!(matches!(
            sib_res,
            Err(ProjectRunError::OutputCollision { .. })
        ));
        assert_eq!(std::fs::read(&p1_file).unwrap(), b"sentinel");
    }

    // Single-entry combined `events_path` colliding with final output must fail preflight,
    // while a distinct `events_path` must succeed without self-colliding.
    let ev_out = dir.path().join("ev_out.mp4");
    let mut ev_collide_cfg = fast_cpu_stitch_config();
    ev_collide_cfg.max_frames = Some(3);
    ev_collide_cfg.events_path = Some(ev_out.clone());
    let ev_collide = run_project_job(
        &no_cal_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: ev_out.clone(),
            },
            default_calibration: Some(cal_path.clone()),
            audio_override: None,
            stitch_config: ev_collide_cfg,
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(matches!(
        ev_collide,
        Err(ProjectRunError::OutputCollision { .. })
    ));

    let ev_log = dir.path().join("events.jsonl");
    let mut ev_ok_cfg = fast_cpu_stitch_config();
    ev_ok_cfg.max_frames = Some(3);
    ev_ok_cfg.events_path = Some(ev_log.clone());
    let ev_ok = run_project_job(
        &no_cal_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: ev_out.clone(),
            },
            default_calibration: Some(cal_path),
            audio_override: None,
            stitch_config: ev_ok_cfg,
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    assert_eq!(ev_ok.total_frames, 3);
    assert!(ev_log.exists());

    // Case-insensitive filename collisions (`Half` vs `half`) must fail preflight before
    // creating the output directory.
    let ci_dir = dir.path().join("case_insensitive_out");
    let ci_project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![
            Period {
                id: "Half".into(),
                label: None,
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["clip.mp4".into()], vec!["clip.mp4".into()]],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::None {}),
                clips: Vec::new(),
            },
            Period {
                id: "half".into(),
                label: None,
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["clip.mp4".into()], vec!["clip.mp4".into()]],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::None {}),
                clips: Vec::new(),
            },
        ],
    };
    let ci_res = run_project_job(
        &ci_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Separate {
                output_dir: ci_dir.clone(),
                extension: None,
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(matches!(
        ci_res,
        Err(ProjectRunError::OutputCollision { .. })
    ));
    assert!(!ci_dir.exists());
}

fn decode_video_timestamps_us(path: &Path) -> Vec<i64> {
    let mut dec = VideoDecoder::open_software(path).unwrap();
    let mut out = Vec::new();
    while let Some(frame) = dec.next_frame().unwrap() {
        if let Some(&prev) = out.last() {
            assert!(
                frame.timestamp_us > prev,
                "{}: decoded video timestamp went backward ({prev} -> {})",
                path.display(),
                frame.timestamp_us
            );
        }
        out.push(frame.timestamp_us);
    }
    out
}

fn make_opus_mkv_clip(path: &Path, secs: u32, freq_hz: u32, luma_color: &str) {
    // Use FFmpeg's built-in `opus` encoder (no external `libopus` dependency required by CI SDK).
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        &format!("color=c={luma_color}:s=64x64:r=30:d={secs}"),
        "-f",
        "lavfi",
        "-i",
        &format!("sine=frequency={freq_hz}:sample_rate=48000:duration={secs}"),
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "opus",
        "-strict",
        "-2",
        "-b:a",
        "64k",
        path.to_str().unwrap(),
    ]);
}

#[test]
fn combined_export_preserves_bframe_seam_timing_fmp4_zero_bframes_and_mkv_opus() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();

    let clip = dir.path().join("clip.mp4");
    make_av_clip(&clip, 1, 500, "gray");

    // 2 frames followed by 15 frames at 30 fps with B-frame libx264 (`veryfast`):
    // second segment's first displayed picture must land at ~66.67ms (not shifted to ~100ms).
    let two_plus_fifteen = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "seam".into(),
            label: Some("Seam Test".into()),
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["clip.mp4".into()], vec!["clip.mp4".into()]],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::Camera { index: 0 }),
            clips: vec![
                PeriodClip {
                    start_secs: 0.0,
                    end_secs: Some(2.0 / 30.0),
                    label: Some("Short Intro".into()),
                },
                PeriodClip {
                    start_secs: 0.0,
                    end_secs: Some(15.0 / 30.0),
                    label: Some("Main Clip".into()),
                },
            ],
        }],
    };

    let stop = Arc::new(AtomicBool::new(false));
    for (filename, container) in [
        ("bframe_seam.mp4", Container::Mp4),
        ("fragmented_seam.mp4", Container::Mp4Fragmented),
    ] {
        let out_file = dir.path().join(filename);
        let mut cfg = fast_cpu_stitch_config();
        cfg.preset = Some("veryfast".into());
        cfg.container = Some(container);
        let res = run_project_job(
            &two_plus_fifteen,
            dir.path(),
            ProjectRunOptions {
                selection: ProjectSelection::All,
                export: ProjectExportMode::Combined {
                    output: out_file.clone(),
                },
                default_calibration: None,
                audio_override: None,
                stitch_config: cfg,
            },
            ProjectRunHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(res.total_frames, 17, "{filename}");
        assert_eq!(res.chapters_written, 2, "{filename}");

        let ts = decode_video_timestamps_us(&out_file);
        assert_eq!(ts.len(), 17, "{filename}: expected 17 decoded frames");
        assert!(
            ts[0].abs() <= 2_000,
            "{filename}: frame 0 should start at ~0us, got {}us",
            ts[0]
        );
        let seam_step = ts[2] - ts[1];
        assert!(
            (seam_step - 33_333).abs() <= 2_500,
            "{filename}: expected ~33333us step at segment seam, got {seam_step}us (ts[1]={}, ts[2]={})",
            ts[1],
            ts[2]
        );
        if container == Container::Mp4 {
            assert!(
                (ts[2] - 66_667).abs() <= 2_000,
                "{filename}: segment 2 frame 0 must land at ~66667us, got {}us",
                ts[2]
            );
        }

        let chapters = ffprobe_chapters(&out_file);
        assert_eq!(chapters.len(), 2, "{filename}");
        assert!(
            (chapters[0].0 * 1_000_000.0 - ts[0] as f64).abs() <= 2_500.0,
            "{filename}: chapter 0 start ({:.6}s) should align with frame 0 ({}us)",
            chapters[0].0,
            ts[0]
        );
        assert!(
            (chapters[1].0 * 1_000_000.0 - ts[2] as f64).abs() <= 2_500.0,
            "{filename}: chapter 1 start ({:.6}s) should align with frame 2 ({}us)",
            chapters[1].0,
            ts[2]
        );
    }

    // Native MKV staging preserves Opus audio passthrough AND B-frame H.264 timestamps.
    let mkv_a = dir.path().join("opus_a.mkv");
    let mkv_b = dir.path().join("opus_b.mkv");
    make_opus_mkv_clip(&mkv_a, 1, 450, "gray");
    make_opus_mkv_clip(&mkv_b, 1, 850, "black");
    let mkv_project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![
            Period {
                id: "m1".into(),
                label: Some("Opus Part 1".into()),
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["opus_a.mkv".into()], vec!["opus_a.mkv".into()]],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::Camera { index: 0 }),
                clips: Vec::new(),
            },
            Period {
                id: "m2".into(),
                label: Some("Opus Part 2".into()),
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["opus_b.mkv".into()], vec!["opus_b.mkv".into()]],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::Camera { index: 0 }),
                clips: Vec::new(),
            },
        ],
    };
    let mkv_out = dir.path().join("combined_opus.mkv");
    let mut mkv_cfg = fast_cpu_stitch_config();
    mkv_cfg.preset = Some("veryfast".into());
    mkv_cfg.container = Some(Container::Mkv);
    let mkv_res = run_project_job(
        &mkv_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: mkv_out.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: mkv_cfg,
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    assert_eq!(mkv_res.total_frames, 60);
    assert_eq!(mkv_res.chapters_written, 2);
    let mkv_ts = decode_video_timestamps_us(&mkv_out);
    assert_eq!(mkv_ts.len(), 60);
    assert!(
        ((mkv_ts[30] - mkv_ts[0]) - 1_000_000).abs() <= 5_000,
        "expected ~1000000us span from frame 0 to frame 30, got {}us (ts[0]={}, ts[30]={})",
        mkv_ts[30] - mkv_ts[0],
        mkv_ts[0],
        mkv_ts[30]
    );
    let mkv_chapters = ffprobe_chapters(&mkv_out);
    assert_eq!(mkv_chapters.len(), 2);
    assert!(
        (mkv_chapters[0].0 * 1_000_000.0 - mkv_ts[0] as f64).abs() <= 5_000.0,
        "combined_opus.mkv: chapter 0 start ({:.6}s) should align with frame 0 ({}us)",
        mkv_chapters[0].0,
        mkv_ts[0]
    );
    assert!(
        (mkv_chapters[1].0 * 1_000_000.0 - mkv_ts[30] as f64).abs() <= 5_000.0,
        "combined_opus.mkv: chapter 1 start ({:.6}s) should align with frame 30 ({}us)",
        mkv_chapters[1].0,
        mkv_ts[30]
    );
    assert!((tone_hz_in(&mkv_out, "0.2", "0.4") - 450.0).abs() < 35.0);
    assert!((tone_hz_in(&mkv_out, "1.2", "0.4") - 850.0).abs() < 35.0);

    // Single period with multiple clips must preserve an explicit `sync_offset_us` override.
    let multi_clip_sync_project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "sync-p".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["clip.mp4".into()], vec!["clip.mp4".into()]],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::None {}),
            clips: vec![
                PeriodClip {
                    start_secs: 0.0,
                    end_secs: Some(0.05),
                    label: None,
                },
                PeriodClip {
                    start_secs: 0.0,
                    end_secs: Some(0.2),
                    label: None,
                },
            ],
        }],
    };
    let mut sync_cfg = fast_cpu_stitch_config();
    // 1-second 30 fps clip shifted by 900 ms (27 frames) leaves only 3 overlapping stereo frames.
    sync_cfg.sync_offset_us = Some(900_000);
    let sync_dir = dir.path().join("sync_preserved");
    let sync_res = run_project_job(
        &multi_clip_sync_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Separate {
                output_dir: sync_dir,
                extension: None,
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: sync_cfg,
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    assert_eq!(sync_res.entries.len(), 2);
    assert_eq!(
        sync_res.entries[1].frames_processed, 3,
        "explicit sync_offset_us=900_000 must cap clip 2 to 3 overlapping frames instead of 6"
    );

    // 60 fps H.264 + 48 kHz AAC with `[0.0, 0.5)` + `[0.5, 1.0)` across MP4, fMP4, and MKV:
    // AAC priming shifts inside staged segments must normalize cleanly so seam timestamps stay
    // monotonic with exact 1-frame (16.67 ms) spacing in every container.
    let clip_60 = dir.path().join("clip_60fps_aac.mp4");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=60:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=450:sample_rate=48000:duration=0.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=900:sample_rate=48000:duration=0.5",
        "-filter_complex",
        "[1:a][2:a]concat=n=2:v=0:a=1[aout]",
        "-map",
        "0:v",
        "-map",
        "[aout]",
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        clip_60.to_str().unwrap(),
    ]);
    let aac_60_project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "aac60".into(),
            label: Some("60fps AAC".into()),
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![
                    vec!["clip_60fps_aac.mp4".into()],
                    vec!["clip_60fps_aac.mp4".into()],
                ],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::Camera { index: 0 }),
            clips: vec![
                PeriodClip {
                    start_secs: 0.0,
                    end_secs: Some(0.5),
                    label: Some("First Half Second".into()),
                },
                PeriodClip {
                    start_secs: 0.5,
                    end_secs: Some(1.0),
                    label: Some("Second Half Second".into()),
                },
            ],
        }],
    };
    for (filename, container) in [
        ("aac60_combined.mp4", Container::Mp4),
        ("aac60_combined_fmp4.mp4", Container::Mp4Fragmented),
        ("aac60_combined.mkv", Container::Mkv),
    ] {
        let out_file = dir.path().join(filename);
        let mut cfg = fast_cpu_stitch_config();
        cfg.container = Some(container);
        let res = run_project_job(
            &aac_60_project,
            dir.path(),
            ProjectRunOptions {
                selection: ProjectSelection::All,
                export: ProjectExportMode::Combined {
                    output: out_file.clone(),
                },
                default_calibration: None,
                audio_override: None,
                stitch_config: cfg,
            },
            ProjectRunHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(res.total_frames, 60, "{filename}");
        let ts = decode_video_timestamps_us(&out_file);
        assert_eq!(ts.len(), 60, "{filename}: expected 60 decoded frames");
        let seam_step = ts[30] - ts[29];
        assert!(
            (seam_step - 16_667).abs() <= 2_500,
            "{filename}: expected ~16667us seam step across 60fps AAC clips, got {seam_step}us (ts[29]={}, ts[30]={})",
            ts[29],
            ts[30]
        );
        let half_span = if container == Container::Mp4Fragmented {
            // `empty_moov` clamps frame 0 to `tfdt=0` when AAC priming shifts frames 1..N;
            // verify the exact 30-frame span across the seam from frame 1 to frame 31.
            ts[31] - ts[1]
        } else {
            ts[30] - ts[0]
        };
        assert!(
            (half_span - 500_000).abs() <= 2_500,
            "{filename}: expected ~500000us across 30 frames, got {half_span}us"
        );
        let chapters = ffprobe_chapters(&out_file);
        assert_eq!(chapters.len(), 2, "{filename}");
        assert!(
            (chapters[0].0 * 1_000_000.0 - ts[0] as f64).abs() <= 2_500.0,
            "{filename}: chapter 0 start ({:.6}s) should align with frame 0 ({}us)",
            chapters[0].0,
            ts[0]
        );
        assert!(
            (chapters[1].0 * 1_000_000.0 - ts[30] as f64).abs() <= 2_500.0,
            "{filename}: chapter 1 start ({:.6}s) should align with frame 30 ({}us)",
            chapters[1].0,
            ts[30]
        );
        assert!((tone_hz_in(&out_file, "0.1", "0.25") - 450.0).abs() < 35.0);
        assert!((tone_hz_in(&out_file, "0.6", "0.25") - 900.0).abs() < 35.0);
    }
}

fn decoded_audio_duration_secs(path: &Path) -> f64 {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"])
        .output()
        .expect("decode full audio");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let sample_count = out.stdout.len() / 4;
    sample_count as f64 / 48_000.0
}

#[test]
fn separate_export_stages_atomically_and_destination_validation_rejects_readonly_and_fifo() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();
    let clip = dir.path().join("clip.mp4");
    make_av_clip(&clip, 1, 500, "gray");

    let project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "p1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["clip.mp4".into()], vec!["clip.mp4".into()]],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::None {}),
            clips: Vec::new(),
        }],
    };

    // 1. Mid-encode cancellation in Separate mode preserves pre-existing destination file
    //    untouched and cleans up all temporary staging directories.
    let sep_dir = dir.path().join("sep_atomic");
    std::fs::create_dir_all(&sep_dir).unwrap();
    let existing = sep_dir.join("p1.mp4");
    let sentinel = b"original-separate-output-bytes";
    std::fs::write(&existing, sentinel).unwrap();

    let stop_mid = Arc::new(AtomicBool::new(false));
    let trigger = stop_mid.clone();
    let hooks = ProjectRunHooks {
        make_stitch_hooks: Some(Box::new(move |_period, _clip_idx| {
            let trigger = trigger.clone();
            StitchHooks {
                on_progress: Some(Box::new(move |p| {
                    if p.frames_completed >= 2 {
                        trigger.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                })),
                ..Default::default()
            }
        })),
        ..Default::default()
    };
    let cancel_err = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Separate {
                output_dir: sep_dir.clone(),
                extension: None,
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        hooks,
        &stop_mid,
    )
    .unwrap_err();
    assert!(
        matches!(cancel_err, ProjectRunError::Cancelled),
        "expected Cancelled, got {cancel_err:?}"
    );
    assert_eq!(std::fs::read(&existing).unwrap(), sentinel);
    assert!(
        std::fs::read_dir(&sep_dir)
            .unwrap()
            .filter_map(Result::ok)
            .all(|e| !e
                .file_name()
                .to_string_lossy()
                .starts_with(".reco-project-stage-")),
        "staging directory must be cleaned up after cancellation"
    );

    // 2. Failing stitch in Separate mode preserves pre-existing destination file untouched.
    let stop = Arc::new(AtomicBool::new(false));
    let fail_hooks = ProjectRunHooks {
        make_stitch_hooks: Some(Box::new(|_period, _clip_idx| StitchHooks {
            on_session: Some(Box::new(|_session, _source| {
                Err(reco_io::StitchError::Other("simulated failure".into()))
            })),
            ..Default::default()
        })),
        ..Default::default()
    };
    let fail_err = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Separate {
                output_dir: sep_dir.clone(),
                extension: None,
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        fail_hooks,
        &stop,
    )
    .unwrap_err();
    assert!(
        matches!(fail_err, ProjectRunError::Stitch { .. }),
        "expected Stitch error, got {fail_err:?}"
    );
    assert_eq!(std::fs::read(&existing).unwrap(), sentinel);

    // 3. Read-only (`0444`) files and named pipes (FIFOs) are rejected BEFORE rendering in
    //    BOTH Combined and Separate modes without hanging or altering existing files.
    let ro_combined = dir.path().join("readonly_combined.mp4");
    std::fs::write(&ro_combined, b"ro-combined").unwrap();
    let mut ro_perms = std::fs::metadata(&ro_combined).unwrap().permissions();
    ro_perms.set_readonly(true);
    std::fs::set_permissions(&ro_combined, ro_perms).unwrap();

    let ro_comb_err = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: ro_combined.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap_err();
    assert!(
        matches!(ro_comb_err, ProjectRunError::InvalidConfig(_)),
        "expected InvalidConfig for read-only combined output, got {ro_comb_err:?}"
    );
    assert_eq!(std::fs::read(&ro_combined).unwrap(), b"ro-combined");

    let ro_sep_dir = dir.path().join("ro_sep");
    std::fs::create_dir_all(&ro_sep_dir).unwrap();
    let ro_sep_file = ro_sep_dir.join("p1.mp4");
    std::fs::write(&ro_sep_file, b"ro-separate").unwrap();
    let mut sep_perms = std::fs::metadata(&ro_sep_file).unwrap().permissions();
    sep_perms.set_readonly(true);
    std::fs::set_permissions(&ro_sep_file, sep_perms).unwrap();

    let ro_sep_err = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Separate {
                output_dir: ro_sep_dir.clone(),
                extension: None,
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap_err();
    assert!(
        matches!(ro_sep_err, ProjectRunError::InvalidConfig(_)),
        "expected InvalidConfig for read-only separate output, got {ro_sep_err:?}"
    );
    assert_eq!(std::fs::read(&ro_sep_file).unwrap(), b"ro-separate");

    // Restore write bits so tempdir cleanup succeeds on all platforms.
    for p in [&ro_combined, &ro_sep_file] {
        let mut perms = std::fs::metadata(p).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        std::fs::set_permissions(p, perms).unwrap();
    }

    #[cfg(unix)]
    {
        let fifo_combined = dir.path().join("combined.fifo.mp4");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo_combined)
                .status()
                .unwrap()
                .success()
        );
        let fifo_comb_err = run_project_job(
            &project,
            dir.path(),
            ProjectRunOptions {
                selection: ProjectSelection::All,
                export: ProjectExportMode::Combined {
                    output: fifo_combined.clone(),
                },
                default_calibration: None,
                audio_override: None,
                stitch_config: fast_cpu_stitch_config(),
            },
            ProjectRunHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(
            matches!(fifo_comb_err, ProjectRunError::InvalidConfig(_)),
            "expected InvalidConfig for FIFO combined output, got {fifo_comb_err:?}"
        );
        assert!(
            !std::fs::symlink_metadata(&fifo_combined)
                .unwrap()
                .file_type()
                .is_file(),
            "FIFO must remain untouched"
        );

        let fifo_sep_dir = dir.path().join("fifo_sep");
        std::fs::create_dir_all(&fifo_sep_dir).unwrap();
        let fifo_sep_file = fifo_sep_dir.join("p1.mp4");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo_sep_file)
                .status()
                .unwrap()
                .success()
        );
        let fifo_sep_err = run_project_job(
            &project,
            dir.path(),
            ProjectRunOptions {
                selection: ProjectSelection::All,
                export: ProjectExportMode::Separate {
                    output_dir: fifo_sep_dir.clone(),
                    extension: None,
                },
                default_calibration: None,
                audio_override: None,
                stitch_config: fast_cpu_stitch_config(),
            },
            ProjectRunHooks::default(),
            &stop,
        )
        .unwrap_err();
        assert!(
            matches!(fifo_sep_err, ProjectRunError::InvalidConfig(_)),
            "expected InvalidConfig for FIFO separate output, got {fifo_sep_err:?}"
        );
    }
}

#[test]
fn adjacent_half_second_25fps_clips_produce_exact_unique_frames_without_duplicates() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();

    // Generate a 2.0s 25 fps clip (50 frames) where frame N has distinct luma `16 + N * 4`.
    let clip_25 = dir.path().join("ramp_25fps.mp4");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=64x64:r=25:d=2,format=yuv420p,geq=lum='16+N*4':cb=128:cr=128",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "0",
        clip_25.to_str().unwrap(),
    ]);

    let project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "half".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["ramp_25fps.mp4".into()], vec!["ramp_25fps.mp4".into()]],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::None {}),
            clips: vec![
                PeriodClip {
                    start_secs: 0.0,
                    end_secs: Some(0.5),
                    label: Some("Q1".into()),
                },
                PeriodClip {
                    start_secs: 0.5,
                    end_secs: Some(1.0),
                    label: Some("Q2".into()),
                },
                PeriodClip {
                    start_secs: 1.0,
                    end_secs: Some(1.5),
                    label: Some("Q3".into()),
                },
                PeriodClip {
                    start_secs: 1.5,
                    end_secs: Some(2.0),
                    label: Some("Q4".into()),
                },
            ],
        }],
    };

    let out_file = dir.path().join("contiguous_25fps.mp4");
    let stop = Arc::new(AtomicBool::new(false));
    let mut cfg = fast_cpu_stitch_config();
    cfg.quality = Quality::Value(98);
    let res = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: out_file.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: cfg,
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    assert_eq!(
        res.total_frames, 50,
        "4 x 0.5s at 25 fps must yield 50 frames"
    );
    let entry_counts: Vec<u64> = res.entries.iter().map(|e| e.frames_processed).collect();
    assert_eq!(entry_counts, vec![13, 12, 13, 12]);

    // Decode every frame and verify strictly increasing center luma (zero duplicated boundary frames).
    let mut dec = VideoDecoder::open_software(&out_file).unwrap();
    let mut mean_lumas = Vec::new();
    while let Some(frame) = dec.next_frame().unwrap() {
        let sum: u64 = frame.y.iter().map(|&b| u64::from(b)).sum();
        mean_lumas.push(sum as f64 / frame.y.len() as f64);
    }
    assert_eq!(mean_lumas.len(), 50);
    for (idx, pair) in mean_lumas.windows(2).enumerate() {
        assert!(
            pair[1] > pair[0] + 1.0,
            "duplicate or stalled frame between {idx} ({:.2}) and {} ({:.2})",
            pair[0],
            idx + 1,
            pair[1]
        );
    }
}

fn assert_continuous_aac_48k_packets(path: &Path, label: &str) {
    let mut ictx = ffmpeg::format::input(path).unwrap();
    let (aidx, tb) = {
        let s = ictx
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .expect("audio stream");
        (s.index(), s.time_base())
    };
    let mut prev_pts_us: Option<i64> = None;
    let mut pkt_count = 0usize;
    let mut pkt = ffmpeg::Packet::empty();
    while pkt.read(&mut ictx).is_ok() {
        if pkt.stream() != aidx {
            continue;
        }
        // SAFETY: `pkt` owns a live `AVPacket`.
        let is_discard = unsafe {
            ((*ffmpeg::packet::Ref::as_ptr(&pkt)).flags & ffmpeg::ffi::AV_PKT_FLAG_DISCARD) != 0
        };
        if is_discard {
            continue;
        }
        let Some(pts) = pkt.pts().or_else(|| pkt.dts()) else {
            continue;
        };
        let pts_us = (pts as i128 * i128::from(tb.0) * 1_000_000 / i128::from(tb.1)) as i64;
        if let Some(prev) = prev_pts_us {
            let step_us = pts_us - prev;
            assert!(
                (18_000..=25_000).contains(&step_us),
                "{label}: unexpected AAC packet step {step_us}us at packet {pkt_count} (prev={prev}us, cur={pts_us}us)"
            );
        }
        prev_pts_us = Some(pts_us);
        pkt_count += 1;
    }
    assert!(
        pkt_count >= 230,
        "{label}: too few audio packets ({pkt_count})"
    );
}

fn assert_no_audio_initial_padding_or_skip_samples(path: &Path, label: &str) {
    let mut ictx = ffmpeg::format::input(path).unwrap();
    let (aidx, initial_padding) = {
        let s = ictx
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .expect("audio stream");
        // SAFETY: `s.parameters()` owns a live `AVCodecParameters`.
        let pad = unsafe { (*s.parameters().as_ptr()).initial_padding };
        (s.index(), pad)
    };
    assert_eq!(
        initial_padding, 0,
        "{label}: mid-stream combined export must clear audio initial_padding, got {initial_padding}"
    );
    let mut pkt = ffmpeg::Packet::empty();
    while pkt.read(&mut ictx).is_ok() {
        if pkt.stream() != aidx {
            continue;
        }
        // SAFETY: `pkt` owns a live `AVPacket`.
        let raw = unsafe { &*ffmpeg::packet::Ref::as_ptr(&pkt) };
        if !raw.side_data.is_null() {
            for i in 0..raw.side_data_elems.max(0) as usize {
                // SAFETY: `i < side_data_elems` and `side_data` is non-null.
                let entry = unsafe { &*raw.side_data.add(i) };
                if entry.type_ == ffmpeg::ffi::AVPacketSideDataType::AV_PKT_DATA_SKIP_SAMPLES
                    && !entry.data.is_null()
                    && entry.size >= 4
                {
                    // SAFETY: `entry.data` has at least 4 readable bytes.
                    let bytes = unsafe { std::slice::from_raw_parts(entry.data, 4) };
                    let skip = u32::from_le_bytes(bytes.try_into().unwrap());
                    assert_eq!(
                        skip, 0,
                        "{label}: first mid-stream audio packet must have zero skip_samples, got {skip}"
                    );
                }
            }
        }
        break;
    }
}

#[test]
fn ten_clip_aac_combined_export_has_no_cumulative_seam_overlap() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();

    // 6 seconds at 30 fps (180 frames) with 48 kHz AAC audio.
    let src = dir.path().join("six_sec_aac.mp4");
    make_av_clip(&src, 6, 440, "gray");

    let stop = Arc::new(AtomicBool::new(false));
    // Verify phase offsets 0 (`[16k, 16k+15)`), 1 (`[16k+1, 16k+16)`), and 2 (`[16k+2, 16k+17)`)
    // at 30 fps (150 frames = 5.000s video) across MP4, fMP4, and MKV.
    for phase_offset in [0usize, 1, 2] {
        let clips: Vec<PeriodClip> = (0..10)
            .map(|k| PeriodClip {
                start_secs: (k * 16 + phase_offset) as f64 / 30.0,
                end_secs: Some((k * 16 + phase_offset + 15) as f64 / 30.0),
                label: Some(format!("Clip {}", k + 1)),
            })
            .collect();
        let project = Project {
            schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
            title: None,
            calibration: Some("cal.json".into()),
            periods: vec![Period {
                id: "ten-clips".into(),
                label: None,
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![
                        vec!["six_sec_aac.mp4".into()],
                        vec!["six_sec_aac.mp4".into()],
                    ],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::Camera { index: 0 }),
                clips,
            }],
        };

        for (tag, ext, container) in [
            ("mp4", "mp4", Container::Mp4),
            ("fmp4", "mp4", Container::Mp4Fragmented),
            ("mkv", "mkv", Container::Mkv),
        ] {
            let filename = format!("ten_aac_p{phase_offset}_{tag}.{ext}");
            let out_file = dir.path().join(&filename);
            let mut cfg = fast_cpu_stitch_config();
            cfg.container = Some(container);
            let res = run_project_job(
                &project,
                dir.path(),
                ProjectRunOptions {
                    selection: ProjectSelection::All,
                    export: ProjectExportMode::Combined {
                        output: out_file.clone(),
                    },
                    default_calibration: None,
                    audio_override: None,
                    stitch_config: cfg,
                },
                ProjectRunHooks::default(),
                &stop,
            )
            .unwrap();
            assert_eq!(res.total_frames, 150, "{filename}");
            assert_eq!(res.chapters_written, 10, "{filename}");
            assert_eq!(decode_video_frame_count(&out_file), 150, "{filename}");
            assert_monotonic_stream_dts(&out_file, ffmpeg::media::Type::Video, &filename);
            assert_monotonic_stream_dts(&out_file, ffmpeg::media::Type::Audio, &filename);
            assert_continuous_aac_48k_packets(&out_file, &filename);
            if phase_offset > 0 {
                assert_no_audio_initial_padding_or_skip_samples(&out_file, &filename);
            }

            let audio_secs = decoded_audio_duration_secs(&out_file);
            assert!(
                (audio_secs - 5.0).abs() <= 0.025,
                "{filename}: expected decoded 48 kHz AAC duration within ~1 AAC frame of 5.000s, got {audio_secs:.4}s"
            );
        }
    }
}

#[test]
fn ten_clip_nonzero_origin_aac_mkv_combined_export_preserves_lead_packets_and_clears_padding() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();

    // 6 seconds at 30 fps (180 frames) with 48 kHz AAC audio in MKV shifted by +10.0 s.
    let src = dir.path().join("six_sec_aac_offset10.mkv");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=6",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=6",
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        "-output_ts_offset",
        "10",
        src.to_str().unwrap(),
    ]);

    let clips: Vec<PeriodClip> = (0..10)
        .map(|k| PeriodClip {
            start_secs: (k * 16 + 1) as f64 / 30.0,
            end_secs: Some((k * 16 + 16) as f64 / 30.0),
            label: Some(format!("Clip {}", k + 1)),
        })
        .collect();
    let project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "ten-clips-offset10".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![
                    vec!["six_sec_aac_offset10.mkv".into()],
                    vec!["six_sec_aac_offset10.mkv".into()],
                ],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::Camera { index: 0 }),
            clips,
        }],
    };

    let stop = Arc::new(AtomicBool::new(false));
    for (tag, ext, container) in [
        ("mp4", "mp4", Container::Mp4),
        ("fmp4", "mp4", Container::Mp4Fragmented),
        ("mkv", "mkv", Container::Mkv),
    ] {
        let filename = format!("ten_aac_offset10_p1_{tag}.{ext}");
        let out_file = dir.path().join(&filename);
        let mut cfg = fast_cpu_stitch_config();
        cfg.container = Some(container);
        let res = run_project_job(
            &project,
            dir.path(),
            ProjectRunOptions {
                selection: ProjectSelection::All,
                export: ProjectExportMode::Combined {
                    output: out_file.clone(),
                },
                default_calibration: None,
                audio_override: None,
                stitch_config: cfg,
            },
            ProjectRunHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(res.total_frames, 150, "{filename}");
        assert_eq!(res.chapters_written, 10, "{filename}");
        assert_eq!(decode_video_frame_count(&out_file), 150, "{filename}");
        assert_monotonic_stream_dts(&out_file, ffmpeg::media::Type::Video, &filename);
        assert_monotonic_stream_dts(&out_file, ffmpeg::media::Type::Audio, &filename);
        assert_continuous_aac_48k_packets(&out_file, &filename);
        assert_no_audio_initial_padding_or_skip_samples(&out_file, &filename);

        let audio_secs = decoded_audio_duration_secs(&out_file);
        assert!(
            (audio_secs - 5.0).abs() <= 0.025,
            "{filename}: expected decoded 48 kHz AAC duration within ~1 AAC frame of 5.000s, got {audio_secs:.4}s"
        );
    }
}

#[cfg(unix)]
#[test]
fn absolute_manifest_path_through_symlink_parent_blocks_overwrite() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();

    let clip = dir.path().join("selected.mp4");
    make_av_clip(&clip, 1, 440, "gray");

    let real_dir = dir.path().join("real");
    let real_usb = real_dir.join("usb");
    std::fs::create_dir_all(&real_usb).unwrap();
    let protected_game = real_dir.join("game.mp4");
    std::fs::write(&protected_game, b"protected-unselected-footage").unwrap();
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&real_usb, &link).unwrap();

    // Unselected period references existing `real/game.mp4` via absolute `$TMP/link/../game.mp4`.
    let abs_via_link = format!("{}/../game.mp4", link.to_str().unwrap());
    let project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![
            Period {
                id: "game".into(),
                label: None,
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec!["selected.mp4".into()], vec!["selected.mp4".into()]],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::None {}),
                clips: Vec::new(),
            },
            Period {
                id: "other".into(),
                label: None,
                group: None,
                source: PeriodSource::Cameras {
                    cameras: vec![vec![abs_via_link.clone()], vec![abs_via_link]],
                },
                calibration: None,
                sync: None,
                audio: Some(PeriodAudio::None {}),
                clips: Vec::new(),
            },
        ],
    };

    let stop = Arc::new(AtomicBool::new(false));
    let combined_err = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::Periods(vec!["game".into()]),
            export: ProjectExportMode::Combined {
                output: protected_game.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(
        matches!(combined_err, Err(ProjectRunError::OutputCollision { .. })),
        "expected OutputCollision for combined export to real/game.mp4, got {combined_err:?}"
    );
    assert_eq!(
        std::fs::read(&protected_game).unwrap(),
        b"protected-unselected-footage"
    );

    let separate_err = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::Periods(vec!["game".into()]),
            export: ProjectExportMode::Separate {
                output_dir: real_dir.clone(),
                extension: Some("mp4".into()),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(
        matches!(separate_err, Err(ProjectRunError::OutputCollision { .. })),
        "expected OutputCollision for separate export to real/game.mp4, got {separate_err:?}"
    );
    assert_eq!(
        std::fs::read(&protected_game).unwrap(),
        b"protected-unselected-footage"
    );
}

#[test]
fn muted_combined_mp4_export_clip_decodes_exact_silence_without_lead_packet_leak() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();

    let src = dir.path().join("tone_2s.mp4");
    make_av_clip(&src, 2, 440, "gray");

    let project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "half1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["tone_2s.mp4".into()], vec!["tone_2s.mp4".into()]],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::Camera { index: 0 }),
            clips: vec![PeriodClip {
                label: Some("clip".into()),
                start_secs: 0.5,
                end_secs: Some(1.0),
            }],
        }],
    };

    let out_file = dir.path().join("muted_combined.mp4");
    let mut cfg = fast_cpu_stitch_config();
    cfg.audio_mute = AudioMuteControl::new(true, false);

    let stop = Arc::new(AtomicBool::new(false));
    let res = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: out_file.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: cfg,
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    assert_eq!(res.total_frames, 15);
    assert_monotonic_stream_dts(&out_file, ffmpeg::media::Type::Video, "muted_combined.mp4");
    assert_monotonic_stream_dts(&out_file, ffmpeg::media::Type::Audio, "muted_combined.mp4");

    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&out_file)
        .args(["-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"])
        .output()
        .expect("decode muted combined audio");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let samples: Vec<f32> = out
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert!(!samples.is_empty(), "muted combined MP4 must have audio");
    let peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert_eq!(
        peak, 0.0,
        "muted combined MP4 leaked unmuted lead audio (peak={peak})"
    );
}

#[test]
fn combined_export_preserves_fmp4_leading_silence_rejects_non_aac_and_honors_manual_delay_lead() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();

    // 1. Combined fMP4 [0, 2) + 48 kHz AAC + ManualMs(500) must emit silent leading frames
    // rather than clamping audible audio to t = 0.
    let tone_aac = dir.path().join("tone_aac_2s.mp4");
    make_av_clip(&tone_aac, 2, 440, "gray");
    let aac_project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "p1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![
                    vec!["tone_aac_2s.mp4".into()],
                    vec!["tone_aac_2s.mp4".into()],
                ],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::Camera { index: 0 }),
            clips: Vec::new(),
        }],
    };
    let fmp4_out = dir.path().join("combined_delayed.mp4");
    let mut fmp4_cfg = fast_cpu_stitch_config();
    fmp4_cfg.container = Some(Container::Mp4Fragmented);
    fmp4_cfg.audio_delay = reco_io::output::AudioDelaySync::ManualMs(500.0);
    let stop = Arc::new(AtomicBool::new(false));
    run_project_job(
        &aac_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: fmp4_out.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fmp4_cfg.clone(),
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    assert_monotonic_stream_dts(
        &fmp4_out,
        ffmpeg::media::Type::Video,
        "combined_delayed.mp4",
    );
    assert_monotonic_stream_dts(
        &fmp4_out,
        ffmpeg::media::Type::Audio,
        "combined_delayed.mp4",
    );

    let decode_pcm = |path: &Path| -> Vec<f32> {
        let out = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(path)
            .args(["-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"])
            .output()
            .expect("decode combined audio");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let fmp4_samples = decode_pcm(&fmp4_out);
    assert!(
        fmp4_samples.len() >= 48_000,
        "combined fMP4 audio unexpectedly short ({} samples)",
        fmp4_samples.len()
    );
    let lead_peak = fmp4_samples[..19_200]
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    let body_peak = fmp4_samples[28_800..48_000]
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    assert_eq!(
        lead_peak, 0.0,
        "combined fMP4 leaked audible audio at t=0 during 500ms delay (peak={lead_peak})"
    );
    assert!(
        body_peak > 0.08,
        "combined fMP4 missing delayed audible audio after 500ms (peak={body_peak})"
    );

    // 2. Combined fMP4 + ManualMs(500) with built-in Opus must fail cleanly without output.
    let opus_src = dir.path().join("tone_opus_2s.mkv");
    make_opus_mkv_clip(&opus_src, 2, 440, "gray");
    let opus_project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "p1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![
                    vec!["tone_opus_2s.mkv".into()],
                    vec!["tone_opus_2s.mkv".into()],
                ],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::Camera { index: 0 }),
            clips: Vec::new(),
        }],
    };
    let opus_fmp4_out = dir.path().join("combined_opus_delayed.mp4");
    let opus_err = run_project_job(
        &opus_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: opus_fmp4_out.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fmp4_cfg,
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .expect_err("combined fMP4 + positive delay + Opus must fail explicitly");
    assert!(
        opus_err
            .to_string()
            .contains("positive audio delay on fragmented MP4 requires AAC or PCM audio"),
        "unexpected Opus combined fMP4 error: {opus_err}"
    );
    assert!(!opus_fmp4_out.exists());

    // 3. Combined MP4 clip [0.5, 1.0) + ManualMs(320) on source silent until 400 ms must probe
    // the shifted lead packet around 180 ms (silent), never the unadjusted 490 ms audible packet.
    let delayed_tone = dir.path().join("silent_until_400ms.mp4");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=2",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=if(gte(t\\,0.4)\\,0.5*sin(2*PI*440*t)\\,0):s=48000:d=2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        delayed_tone.to_str().unwrap(),
    ]);
    let shifted_project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "p1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![
                    vec!["silent_until_400ms.mp4".into()],
                    vec!["silent_until_400ms.mp4".into()],
                ],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::Camera { index: 0 }),
            clips: vec![PeriodClip {
                label: Some("clip".into()),
                start_secs: 0.5,
                end_secs: Some(1.0),
            }],
        }],
    };
    let shifted_out = dir.path().join("combined_shifted_lead.mp4");
    let mut shifted_cfg = fast_cpu_stitch_config();
    shifted_cfg.audio_delay = reco_io::output::AudioDelaySync::ManualMs(320.0);
    run_project_job(
        &shifted_project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: shifted_out.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: shifted_cfg,
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    let shifted_samples = decode_pcm(&shifted_out);
    assert!(
        shifted_samples.len() >= 19_200,
        "shifted combined MP4 unexpectedly short ({} samples)",
        shifted_samples.len()
    );
    // Audible audio starts at source 0.400s -> output 0.400 - (0.500 - 0.320) = 0.220s.
    let opening_peak = shifted_samples[..7_200]
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    let tone_peak = shifted_samples[12_000..19_200]
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        opening_peak < 1e-3,
        "combined MP4 leaked unshifted lead packet at t=0 (peak={opening_peak})"
    );
    assert!(
        tone_peak > 0.25,
        "combined MP4 missing delayed tone after 220ms (peak={tone_peak})"
    );
}

#[test]
fn project_run_external_audio_routes_and_protects_from_output_collision() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();

    let cam = dir.path().join("cam.mp4");
    make_av_clip(&cam, 1, 440, "gray");

    let ext_audio = dir.path().join("ext_audio.m4a");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.4*sin(2*PI*1200*t):s=48000:d=1",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        ext_audio.to_str().unwrap(),
    ]);

    let project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "half1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["cam.mp4".into()], vec!["cam.mp4".into()]],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::External {
                path: std::path::PathBuf::from("ext_audio.m4a"),
            }),
            clips: Vec::new(),
        }],
    };
    let stop = Arc::new(AtomicBool::new(false));

    // Collision guard rejects combined output targeting the period's external audio file.
    let before = std::fs::read(&ext_audio).unwrap();
    let collision = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: ext_audio.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(
        matches!(collision, Err(ProjectRunError::OutputCollision { .. })),
        "expected OutputCollision protecting PeriodAudio::External, got {collision:?}"
    );
    assert_eq!(std::fs::read(&ext_audio).unwrap(), before);

    // Separate export succeeds and routes external 1200 Hz audio instead of camera 440 Hz audio.
    let out_dir = dir.path().join("out");
    let res = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Separate {
                output_dir: out_dir.clone(),
                extension: None,
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    assert_eq!(res.entries.len(), 1);
    let hz = tone_hz_in(&out_dir.join("half1.mp4"), "0.15", "0.5");
    assert!(
        (hz - 1_200.0).abs() < 80.0,
        "expected PeriodAudio::External 1200 Hz audio, measured {hz:.1} Hz"
    );
}

#[test]
fn project_run_combined_export_protects_commentary_and_file_uri_from_overwrite() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();

    let cam = dir.path().join("cam.mp4");
    make_av_clip(&cam, 1, 440, "gray");

    let comm = dir.path().join("commentary.wav");
    std::fs::write(&comm, b"precious-commentary-bytes").unwrap();
    let comm_uri = format!("file://{}", comm.display());

    let project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "half1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["cam.mp4".into()], vec!["cam.mp4".into()]],
            },
            calibration: None,
            sync: None,
            audio: None,
            clips: Vec::new(),
        }],
    };
    let stop = Arc::new(AtomicBool::new(false));

    for source in [comm.clone(), std::path::PathBuf::from(&comm_uri)] {
        let mut cfg = fast_cpu_stitch_config();
        cfg.commentary = Some(reco_io::output::CommentaryConfig::new(&source));
        let err = run_project_job(
            &project,
            dir.path(),
            ProjectRunOptions {
                selection: ProjectSelection::All,
                export: ProjectExportMode::Combined {
                    output: comm.clone(),
                },
                default_calibration: None,
                audio_override: None,
                stitch_config: cfg,
            },
            ProjectRunHooks::default(),
            &stop,
        );
        assert!(
            matches!(err, Err(ProjectRunError::OutputCollision { .. })),
            "expected OutputCollision protecting commentary '{source:?}', got {err:?}"
        );
        assert_eq!(std::fs::read(&comm).unwrap(), b"precious-commentary-bytes");
    }

    let mut bad_cfg = fast_cpu_stitch_config();
    bad_cfg.commentary = Some(reco_io::output::CommentaryConfig::new(format!(
        "concat:{}",
        comm.display()
    )));
    let err = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: dir.path().join("combined.mp4"),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: bad_cfg,
        },
        ProjectRunHooks::default(),
        &stop,
    );
    assert!(
        matches!(err, Err(ProjectRunError::InvalidConfig(_))),
        "expected InvalidConfig rejecting concat: commentary, got {err:?}"
    );
    assert_eq!(std::fs::read(&comm).unwrap(), b"precious-commentary-bytes");
}

#[cfg(unix)]
#[test]
fn combined_project_export_with_one_shot_external_fifo_completes_without_reopen_hang() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    stereo_calibration(64, 64).to_file(&cal_path).unwrap();

    let cam = dir.path().join("cam_2s.mp4");
    make_av_clip(&cam, 2, 440, "gray");

    let ext_m4a = dir.path().join("ext_faststart.m4a");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.4*sin(2*PI*1200*t):s=48000:d=2",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-movflags",
        "+faststart",
        ext_m4a.to_str().unwrap(),
    ]);
    let m4a_bytes = std::fs::read(&ext_m4a).unwrap();

    let fifo = dir.path().join("mic.fifo");
    let mkfifo = Command::new("mkfifo").arg(&fifo).status().expect("mkfifo");
    assert!(mkfifo.success());

    // Single one-shot writer feeding the FIFO once and closing; if combined muxing tried to
    // reopen the FIFO for lead-packet recovery it would block indefinitely.
    let writer_fifo = fifo.clone();
    let writer = std::thread::spawn(move || {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&writer_fifo)
            .expect("open fifo for one-shot write");
        let _ = f.write_all(&m4a_bytes);
    });

    let project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "half1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["cam_2s.mp4".into()], vec!["cam_2s.mp4".into()]],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::Camera { index: 0 }),
            clips: vec![PeriodClip {
                label: Some("clip".into()),
                start_secs: 0.5,
                end_secs: Some(2.0),
            }],
        }],
    };
    let out_file = dir.path().join("combined_fifo.mp4");
    let stop = Arc::new(AtomicBool::new(false));
    let res = run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: out_file.clone(),
            },
            default_calibration: None,
            audio_override: Some(reco_io::output::AudioMode::External(fifo)),
            stitch_config: fast_cpu_stitch_config(),
        },
        ProjectRunHooks::default(),
        &stop,
    )
    .unwrap();
    writer.join().unwrap();
    assert_eq!(res.total_frames, 45);
    assert_monotonic_stream_dts(&out_file, ffmpeg::media::Type::Video, "combined_fifo.mp4");
    assert_monotonic_stream_dts(&out_file, ffmpeg::media::Type::Audio, "combined_fifo.mp4");
}
