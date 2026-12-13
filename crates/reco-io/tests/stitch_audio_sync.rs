//! File-job audio must follow the same source offset, processing window, and drift schedule as video.

#![cfg(feature = "ffmpeg")]

mod common;

use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use common::fixtures::stereo_calibration;
use reco_core::calibration::{Calibration, FrameSync};
use reco_io::ffmpeg::decoder::VideoDecoder;
use reco_io::output::{AudioMode, Container, Quality};
use reco_io::{
    OutputGeometry, ProcessingWindow, SourceSpec, StitchConfig, StitchHooks, run_stitch_job,
};

fn fixture_with_rate(path: &Path, size: &str, fps_arg: &str, secs: u32, audio_expr: &str) {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg(format!("color=c=gray:s={size}:r={fps_arg}:d={secs}"))
        .args(["-f", "lavfi", "-i"])
        .arg(format!("aevalsrc={audio_expr}:s=48000:d={secs}"))
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-y",
        ])
        .arg(path)
        .output()
        .expect("ffmpeg fixture");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn cal_with_offset(offset: i64) -> Calibration {
    let mut cal = stereo_calibration(64, 64);
    cal.sync_offset = offset;
    cal
}

fn tone_hz_in(path: &Path, ss: &str, duration: &str) -> f64 {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-ss", ss, "-t", duration, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1",
        ])
        .output()
        .expect("ffmpeg audio decode");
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
    assert!(!samples.is_empty(), "missing output audio");
    let crossings = samples
        .windows(2)
        .filter(|p| p[0] <= 0.0 && p[1] > 0.0)
        .count();
    crossings as f64 * 48_000.0 / samples.len() as f64
}

fn audio_end_secs(path: &Path) -> f64 {
    let mut input = ffmpeg_next::format::input(path).unwrap();
    let stream = input
        .streams()
        .best(ffmpeg_next::media::Type::Audio)
        .expect("audio stream");
    let (idx, tb) = (stream.index(), stream.time_base());
    input
        .packets()
        .filter(|(s, _)| s.index() == idx)
        .filter_map(|(_, p)| {
            p.pts()
                .map(|pts| (pts + p.duration()) as f64 * tb.0 as f64 / tb.1 as f64)
        })
        .fold(0.0_f64, f64::max)
}

fn base_config(audio: AudioMode) -> StitchConfig {
    StitchConfig {
        cpu_stitch: true,
        geometry: OutputGeometry::Fixed {
            width: 64,
            height: 64,
            fixed_pose: None,
        },
        audio: Some(audio),
        encoder_name: Some("libx264".into()),
        preset: Some("ultrafast".into()),
        ..Default::default()
    }
}

fn unconstrained_hooks() -> StitchHooks {
    StitchHooks {
        on_session: Some(Box::new(|s, _| {
            s.set_constrained_look(false);
            Ok(())
        })),
        ..Default::default()
    }
}

fn check_offsets(cases: &[(i64, usize, f64, bool)]) {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.mp4");
    fixture_with_rate(
        &input,
        "64x64",
        "30",
        4,
        "0.5*sin(2*PI*(400+200*floor(t))*t)",
    );
    for &(offset, camera, start, explicit) in cases {
        let out = dir
            .path()
            .join(format!("out-{offset}-{camera}-{start}-{explicit}.mp4"));
        run_stitch_job(
            SourceSpec::stereo_files(input.clone(), input.clone()).into(),
            cal_with_offset(if explicit { -offset } else { offset }).into(),
            &out,
            StitchConfig {
                window: ProcessingWindow::from_start(start).unwrap(),
                max_frames: Some(15),
                sync_offset: explicit.then_some(offset),
                ..base_config(AudioMode::CopyFrom(camera))
            },
            unconstrained_hooks(),
            &Arc::default(),
        )
        .unwrap();

        let skipped = match (offset, camera) {
            (v, 0) if v < 0 => -v,
            (v, 1) if v > 0 => v,
            _ => 0,
        };
        let expected = 400.0 + 200.0 * (start + skipped as f64 / 30.0).floor();
        assert!((tone_hz_in(&out, "0.1", "0.2") - expected).abs() < 15.0);
        let mut dec = VideoDecoder::open_software(&out).unwrap();
        assert_eq!(std::iter::from_fn(|| dec.next_frame().unwrap()).count(), 15);
    }
}

#[test]
fn sync_offsets_trim_selected_camera_and_preserve_unshifted_origin() {
    check_offsets(&[
        (-30, 0, 0.0, false),
        (-30, 0, 1.0, true),
        (30, 1, 0.0, true),
        (30, 1, 1.0, false),
        (-30, 1, 1.0, false),
        (30, 0, 1.0, true),
        (0, 0, 0.0, false),
        (0, 1, 1.0, true),
    ]);
}

#[test]
fn processing_window_shapes_and_rounded_start_frame_align_video_and_audio() {
    let dir = tempfile::tempdir().unwrap();
    for (label, fps_arg, fps_val) in [
        ("29.97", "30000/1001", 30_000.0 / 1001.0),
        ("59.94", "60000/1001", 60_000.0 / 1001.0),
    ] {
        let input = dir.path().join(format!("in-{label}.mp4"));
        fixture_with_rate(
            &input,
            "64x64",
            fps_arg,
            3,
            "0.5*sin(2*PI*(400+200*floor(t))*t)",
        );
        let mut probe = VideoDecoder::open_software(&input).unwrap();
        let total = std::iter::from_fn(|| probe.next_frame().unwrap()).count() as u64;

        for (name, window, expected_hz) in [
            ("full", ProcessingWindow::full(), 400.0),
            ("start", ProcessingWindow::from_start(1.05).unwrap(), 600.0),
            ("end", ProcessingWindow::until(1.45).unwrap(), 400.0),
            (
                "bounded",
                ProcessingWindow::new(1.05, Some(2.45)).unwrap(),
                600.0,
            ),
        ] {
            let out = dir.path().join(format!("out-{label}-{name}.mp4"));
            let expected_frames = window.resolve(fps_val).unwrap().estimated_frames(total);
            let res = run_stitch_job(
                SourceSpec::stereo_files(input.clone(), input.clone()).into(),
                cal_with_offset(0).into(),
                &out,
                StitchConfig {
                    window,
                    ..base_config(AudioMode::CopyFrom(0))
                },
                unconstrained_hooks(),
                &Arc::default(),
            )
            .unwrap();
            assert_eq!(res.frames_processed, expected_frames, "{label}/{name}");
            assert!(
                (tone_hz_in(&out, "0.1", "0.2") - expected_hz).abs() < 20.0,
                "{label}/{name}"
            );
            assert!((audio_end_secs(&out) - expected_frames as f64 / fps_val).abs() < 0.04);
        }
    }

    // Rounded start frame: at 10 fps, start=0.96s rounds to frame 10 (1.000s -> 1400 Hz, no 400 Hz bleed).
    let step = dir.path().join("step-10fps.mp4");
    fixture_with_rate(
        &step,
        "64x64",
        "10",
        3,
        "0.5*sin(2*PI*if(lt(t\\,1.0)\\,400\\,1400)*t)",
    );
    let out = dir.path().join("aligned.mp4");
    let window = ProcessingWindow::new(0.96, Some(1.96)).unwrap();
    assert_eq!(window.resolve(10.0).unwrap().start_frame(), 10);
    let res = run_stitch_job(
        SourceSpec::stereo_files(step.clone(), step).into(),
        cal_with_offset(0).into(),
        &out,
        StitchConfig {
            window,
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    assert_eq!(res.frames_processed, 10);
    assert!((tone_hz_in(&out, "0.02", "0.06") - 1400.0).abs() < 40.0);
}

#[test]
fn stacked_source_ignores_saved_calibration_sync_offset_for_audio() {
    let dir = tempfile::tempdir().unwrap();
    let stacked = dir.path().join("packed.mp4");
    fixture_with_rate(
        &stacked,
        "64x128",
        "10",
        5,
        "0.5*sin(2*PI*(400+200*floor(t))*t)",
    );
    let out = dir.path().join("stitched_packed.mp4");
    let mut cal = cal_with_offset(-10);
    cal.sync_drift_ppm = -10_000.0;
    let res = run_stitch_job(
        SourceSpec::stacked_file(&stacked, 2, 1, 2).unwrap().into(),
        cal.into(),
        &out,
        base_config(AudioMode::CopyFrom(0)),
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    assert_eq!(res.frames_processed, 50);
    assert!((tone_hz_in(&out, "0.1", "0.2") - 400.0).abs() < 20.0);
    assert!((audio_end_secs(&out) - 5.0).abs() < 0.08);
}

#[test]
fn drift_compensated_stitch_keeps_long_clip_seam_aligned_and_audio_locked() {
    use reco_io::ffmpeg::encoder::{EncoderConfig, VideoEncoder};

    let dir = tempfile::tempdir().unwrap();
    let (lv, rv, la, ra) = (
        dir.path().join("l.mkv"),
        dir.path().join("r.mkv"),
        dir.path().join("l.mp4"),
        dir.path().join("r.mp4"),
    );
    let write_wave = |path: &Path, rate_scale: f64| {
        let cfg = EncoderConfig {
            encoder_name: Some("ffv1".into()),
            container: Container::Mkv,
            gop_size: Some(1),
            ..Default::default()
        };
        let mut enc = VideoEncoder::new(path, 64, 64, ffmpeg_next::Rational(30, 1), &cfg).unwrap();
        let mut nv12 = vec![128u8; 64 * 64 * 3 / 2];
        for i in 0..210usize {
            let phase = (i as f64 / rate_scale).rem_euclid(18.0);
            let tri = if phase <= 9.0 {
                phase / 9.0
            } else {
                (18.0 - phase) / 9.0
            };
            nv12[..64 * 64].fill((36.0 + 180.0 * tri).round() as u8);
            enc.write_nv12_frame(&nv12, None).unwrap();
        }
        enc.finish().unwrap();
    };
    const DRIFT_PPM: f64 = -10_000.0;
    write_wave(&lv, 1.0);
    write_wave(&rv, 1.0 + DRIFT_PPM * 1e-6);

    for (src, dst, expr) in [
        (&lv, &la, "0.5*sin(2*PI*(400+200*floor(t))*t)"),
        (&rv, &ra, "0.5*sin(2*PI*1800*t)"),
    ] {
        let st = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(src)
            .args(["-f", "lavfi", "-i", &format!("aevalsrc={expr}:s=48000:d=7")])
            .args([
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "8",
                "-c:a",
                "aac",
                "-shortest",
            ])
            .arg(dst)
            .status()
            .unwrap();
        assert!(st.success());
    }

    let measure_seam = |path: &Path| -> Vec<f64> {
        let mut dec = VideoDecoder::open_software(path).unwrap();
        std::iter::from_fn(|| dec.next_frame().unwrap())
            .map(|f| {
                let (w, row) = (f.width as usize, f.height as usize / 2);
                (f64::from(f.y[row * w + w / 4]) - f64::from(f.y[row * w + 3 * w / 4])).abs()
            })
            .collect()
    };
    let hard_cal = |offset: i64, drift: f64| {
        let mut c = cal_with_offset(offset);
        c.projection.camera_rig_mut().unwrap().blend_width_rad = 0.0;
        c.sync_drift_ppm = drift;
        c
    };

    // Uncompensated diverges >30 luma late; compensated stays <=14 across all 205 frames with locked audio.
    let uncomp = dir.path().join("uncomp.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(la.clone(), ra.clone()).into(),
        hard_cal(0, 0.0).into(),
        &uncomp,
        StitchConfig {
            quality: Quality::Value(95),
            max_frames: Some(205),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    assert!(
        measure_seam(&uncomp)[180..205]
            .iter()
            .copied()
            .fold(0.0, f64::max)
            > 30.0
    );

    let comp = dir.path().join("comp.mp4");
    assert_eq!(
        run_stitch_job(
            SourceSpec::stereo_files(la.clone(), ra.clone()).into(),
            hard_cal(0, DRIFT_PPM).into(),
            &comp,
            StitchConfig {
                quality: Quality::Value(95),
                max_frames: Some(205),
                ..base_config(AudioMode::CopyFrom(0))
            },
            unconstrained_hooks(),
            &Arc::default(),
        )
        .unwrap()
        .frames_processed,
        205
    );
    assert!(measure_seam(&comp).into_iter().fold(0.0, f64::max) <= 14.0);
    assert!((tone_hz_in(&comp, "0.2", "0.2") - 400.0).abs() < 20.0);
    assert!((tone_hz_in(&comp, "5.2", "0.2") - 1400.0).abs() < 25.0);
    assert!((audio_end_secs(&comp) - 205.0 / 30.0).abs() < 0.08);

    // Explicit SourceSpec::with_frame_sync overrides calibration (offset, drift) as a unit.
    let ov = dir.path().join("override.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(la.clone(), ra.clone())
            .with_frame_sync(FrameSync::new(0, DRIFT_PPM).unwrap())
            .unwrap()
            .into(),
        hard_cal(-30, 0.0).into(),
        &ov,
        StitchConfig {
            quality: Quality::Value(95),
            window: ProcessingWindow::from_start(3.0).unwrap(),
            max_frames: Some(90),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    assert!((tone_hz_in(&ov, "0.2", "0.2") - 1000.0).abs() < 25.0);
    assert!(measure_seam(&ov).into_iter().fold(0.0, f64::max) <= 14.0);

    let zero_ov = dir.path().join("zero_ov.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(la, ra)
            .with_frame_sync(FrameSync::ZERO)
            .unwrap()
            .into(),
        hard_cal(0, DRIFT_PPM).into(),
        &zero_ov,
        StitchConfig {
            quality: Quality::Value(95),
            window: ProcessingWindow::from_start(6.0).unwrap(),
            max_frames: Some(20),
            ..base_config(AudioMode::Disabled)
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    assert!(measure_seam(&zero_ov).into_iter().fold(0.0, f64::max) > 30.0);
}
