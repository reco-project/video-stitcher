//! File-job audio must follow the same source offset as synchronized video.

#![cfg(feature = "ffmpeg")]

use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::projection::CameraRig;
use reco_io::ffmpeg::decoder::VideoDecoder;
use reco_io::output::AudioMode;
use reco_io::{ProcessingWindow, StitchJob};

fn fixture_with_rate(path: &Path, fps_arg: &str, duration_secs: u32, audio_expr: &str) {
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg(format!(
            "color=c=gray:s=64x64:r={fps_arg}:d={duration_secs}"
        ))
        .args(["-f", "lavfi", "-i"])
        .arg(format!("aevalsrc={audio_expr}:s=48000:d={duration_secs}"))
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
        .expect("ffmpeg fixture encoder");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn fixture(path: &Path) {
    // Each second has a different tone, exposing a one-second audio/video slip.
    fixture_with_rate(path, "30", 4, "0.5*sin(2*PI*(400+200*floor(t))*t)");
}

fn calibration(offset: i64) -> Calibration {
    let lens = Lens::fisheye(64, 64, 32.0, 32.0, 32.0, 32.0, [0.0; 4]);
    let mut cal = Calibration::new(
        vec![lens.clone(), lens],
        CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    cal.sync_offset = offset;
    cal
}

fn tone_hz_in(path: &Path, ss: &str, duration: &str) -> f64 {
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-ss", ss, "-t", duration, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1",
        ])
        .output()
        .expect("ffmpeg audio decoder");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let samples: Vec<_> = output
        .stdout
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert!(!samples.is_empty(), "missing output audio");
    let crossings = samples
        .windows(2)
        .filter(|pair| pair[0] <= 0.0 && pair[1] > 0.0)
        .count();
    crossings as f64 * 48_000.0 / samples.len() as f64
}

fn tone_hz(path: &Path) -> f64 {
    tone_hz_in(path, "0.1", "0.2")
}

fn audio_end_secs(path: &Path) -> f64 {
    let mut input = ffmpeg_next::format::input(path).unwrap();
    let stream = input
        .streams()
        .best(ffmpeg_next::media::Type::Audio)
        .expect("output audio stream");
    let index = stream.index();
    let tb = stream.time_base();
    let mut end: f64 = 0.0;
    for (stream, packet) in input.packets() {
        if stream.index() == index
            && let Some(pts) = packet.pts()
        {
            end = end.max((pts + packet.duration()) as f64 * tb.0 as f64 / tb.1 as f64);
        }
    }
    end
}

fn check_offsets(cases: &[(i64, usize, f64, bool)]) {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.mp4");
    fixture(&input);
    for &(offset, camera, start, explicit) in cases {
        let output = dir
            .path()
            .join(format!("out-{offset}-{camera}-{start}-{explicit}.mp4"));
        // A conflicting saved offset proves an explicit job offset takes precedence.
        let mut job = StitchJob::with_calibration(
            reco_io::SourceSpec::stereo_files(input.clone(), input.clone()),
            calibration(if explicit { -offset } else { offset }),
            &output,
        )
        .cpu()
        .resolution(64, 64)
        .audio(AudioMode::CopyFrom(camera))
        .encoder_name("libx264")
        .window(ProcessingWindow::from_start(start).unwrap())
        .max_frames(15)
        .on_session(|session, _| {
            session.core_mut().set_constrained_look(false);
            Ok(())
        });
        if explicit {
            job = job.sync_offset(offset);
        }
        job.run(&Arc::new(AtomicBool::new(false))).unwrap();

        let skipped = match (offset, camera) {
            (value, 0) if value < 0 => -value,
            (value, 1) if value > 0 => value,
            _ => 0,
        };
        let expected = 400.0 + 200.0 * (start + skipped as f64 / 30.0).floor();
        let measured = tone_hz(&output);
        assert!(
            (measured - expected).abs() < 15.0,
            "offset={offset} camera={camera} start={start} explicit={explicit}: tone {measured}, expected {expected}"
        );
        let mut decoder = VideoDecoder::open_software(&output).unwrap();
        let mut count = 0;
        while decoder.next_frame().unwrap().is_some() {
            count += 1;
        }
        assert_eq!(count, 15);
    }
}

#[test]
fn negative_sync_trims_selected_left_audio() {
    check_offsets(&[(-30, 0, 0.0, false), (-30, 0, 1.0, true)]);
}

#[test]
fn positive_sync_trims_selected_right_audio() {
    check_offsets(&[(30, 1, 0.0, true), (30, 1, 1.0, false)]);
}

#[test]
fn unshifted_camera_and_zero_offset_keep_their_audio_origin() {
    check_offsets(&[
        (-30, 1, 1.0, false),
        (30, 0, 1.0, true),
        (0, 0, 0.0, false),
        (0, 1, 1.0, true),
    ]);
}

#[test]
fn processing_window_shapes_align_video_and_audio_on_fractional_fps() {
    let dir = tempfile::tempdir().unwrap();
    for (label, fps_arg, fps_value) in [
        ("29.97", "30000/1001", 30_000.0 / 1001.0),
        ("59.94", "60000/1001", 60_000.0 / 1001.0),
    ] {
        let input = dir.path().join(format!("input-{label}.mp4"));
        fixture_with_rate(&input, fps_arg, 3, "0.5*sin(2*PI*(400+200*floor(t))*t)");
        let mut probe = VideoDecoder::open_software(&input).unwrap();
        let mut total_source_frames = 0u64;
        while probe.next_frame().unwrap().is_some() {
            total_source_frames += 1;
        }

        let cases = [
            ("full", ProcessingWindow::full(), 400.0),
            (
                "start_only",
                ProcessingWindow::from_start(1.05).unwrap(),
                600.0,
            ),
            ("end_only", ProcessingWindow::until(1.45).unwrap(), 400.0),
            (
                "bounded",
                ProcessingWindow::new(1.05, Some(2.45)).unwrap(),
                600.0,
            ),
        ];

        for (name, window, expected_start_hz) in cases {
            let output = dir.path().join(format!("out-{label}-{name}.mp4"));
            let resolved = window.resolve(fps_value).unwrap();
            let expected_frames = resolved.estimated_frames(total_source_frames);

            let result = StitchJob::with_calibration(
                reco_io::SourceSpec::stereo_files(input.clone(), input.clone()),
                calibration(0),
                &output,
            )
            .cpu()
            .resolution(64, 64)
            .audio(AudioMode::CopyFrom(0))
            .encoder_name("libx264")
            .preset("ultrafast")
            .window(window)
            .on_session(|session, _| {
                session.core_mut().set_constrained_look(false);
                Ok(())
            })
            .run(&Arc::new(AtomicBool::new(false)))
            .unwrap();

            assert_eq!(
                result.frames_processed, expected_frames,
                "{label}/{name}: video frame count"
            );

            let measured_hz = tone_hz(&output);
            assert!(
                (measured_hz - expected_start_hz).abs() < 20.0,
                "{label}/{name}: tone {measured_hz} Hz, expected {expected_start_hz} Hz"
            );

            let expected_duration = expected_frames as f64 / fps_value;
            let actual_audio_end = audio_end_secs(&output);
            assert!(
                (actual_audio_end - expected_duration).abs() < 0.04,
                "{label}/{name}: audio end {actual_audio_end:.4}s vs expected {expected_duration:.4}s"
            );
        }
    }
}

#[test]
fn audio_origin_follows_rounded_start_frame_not_raw_start_time() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("step-10fps.mp4");
    // At 10 fps (100ms/frame), start=0.96s rounds to frame 10 (1.000s).
    // Audio switches cleanly from 400 Hz to 1400 Hz at t=1.000s.
    fixture_with_rate(
        &input,
        "10",
        3,
        "0.5*sin(2*PI*if(lt(t\\,1.0)\\,400\\,1400)*t)",
    );

    let output = dir.path().join("aligned.mp4");
    let window = ProcessingWindow::new(0.96, Some(1.96)).unwrap();
    let resolved = window.resolve(10.0).unwrap();
    assert_eq!(resolved.start_frame(), 10);
    assert_eq!(resolved.audio_start_secs(), 1.0);

    let result = StitchJob::with_calibration(
        reco_io::SourceSpec::stereo_files(input.clone(), input.clone()),
        calibration(0),
        &output,
    )
    .cpu()
    .resolution(64, 64)
    .audio(AudioMode::CopyFrom(0))
    .encoder_name("libx264")
    .preset("ultrafast")
    .window(window)
    .on_session(|session, _| {
        session.core_mut().set_constrained_look(false);
        Ok(())
    })
    .run(&Arc::new(AtomicBool::new(false)))
    .unwrap();

    assert_eq!(result.frames_processed, 10);

    // Inspecting output [0.02s, 0.08s]: frame-aligned audio starts at source 1.000s,
    // so this slice is purely 1400 Hz (unaligned 0.96s would contain 400 Hz bleed-in).
    let measured_hz = tone_hz_in(&output, "0.02", "0.06");
    assert!(
        (measured_hz - 1400.0).abs() < 40.0,
        "expected frame-aligned 1400 Hz at output origin, measured {measured_hz:.1} Hz"
    );
}

#[test]
fn stacked_source_ignores_saved_calibration_sync_offset_for_audio() {
    let dir = tempfile::tempdir().unwrap();
    let stacked = dir.path().join("packed_5s_10fps.mp4");

    // 5s 10 fps vstack (64x128 = two 64x64 tiles) with per-second stepped audio tones.
    let output_gen = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg("color=c=gray:s=64x128:r=10:d=5")
        .args(["-f", "lavfi", "-i"])
        .arg("aevalsrc=0.5*sin(2*PI*(400+200*floor(t))*t):s=48000:d=5")
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-y",
        ])
        .arg(&stacked)
        .output()
        .expect("ffmpeg stacked fixture encoder");
    assert!(
        output_gen.status.success(),
        "{}",
        String::from_utf8_lossy(&output_gen.stderr)
    );

    let out = dir.path().join("stitched_packed.mp4");
    // Calibration carries sync_offset = -10 (-1.0s at 10 fps); packed video is already synced
    // so neither video nor audio may be trimmed by calibration.sync_offset.
    let result = StitchJob::with_calibration(
        reco_io::SourceSpec::stacked_file(&stacked, 2, 1, 2).unwrap(),
        calibration(-10),
        &out,
    )
    .cpu()
    .resolution(64, 64)
    .audio(AudioMode::CopyFrom(0))
    .encoder_name("libx264")
    .preset("ultrafast")
    .on_session(|session, _| {
        session.core_mut().set_constrained_look(false);
        Ok(())
    })
    .run(&Arc::new(AtomicBool::new(false)))
    .unwrap();

    assert_eq!(result.frames_processed, 50, "expected full 5.0s video");
    let measured_hz = tone_hz(&out);
    assert!(
        (measured_hz - 400.0).abs() < 20.0,
        "packed audio was shifted by calibration sync_offset: expected 400 Hz, got {measured_hz:.1} Hz"
    );
    let audio_dur = audio_end_secs(&out);
    assert!(
        (audio_dur - 5.0).abs() < 0.08,
        "packed audio was trimmed by calibration sync_offset: expected ~5.0s, got {audio_dur:.3}s"
    );
}
