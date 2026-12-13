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
    // Calibration carries sync_offset = -10 (-1.0s at 10 fps) and non-zero drift; packed video
    // is already synced so neither video nor audio may be shifted or slipped by calibration sync.
    let mut cal = calibration(-10);
    cal.sync_drift_ppm = -10_000.0;
    let result = StitchJob::with_calibration(
        reco_io::SourceSpec::stacked_file(&stacked, 2, 1, 2).unwrap(),
        cal,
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

#[test]
fn drift_compensated_stitch_keeps_long_clip_seam_aligned_and_audio_locked() {
    use reco_io::ffmpeg::encoder::{EncoderConfig, VideoEncoder};
    use reco_io::output::{Container, Quality};

    // Synthesize a 210-frame (7 s @ 30 fps) dual-camera pair where camera 1's clock runs
    // 1% slower (-10,000 ppm -> ~2.1 frames of cumulative drift, matching a 45-minute match
    // at -38 ppm compressed into a fast deterministic clip). A smooth 18-frame triangle luma
    // wave (20 luma/frame slope) spans both cameras so any inter-camera lag shows directly
    // across the hard stitch seam.
    let dir = tempfile::tempdir().unwrap();
    let left_video = dir.path().join("left_raw.mkv");
    let right_video = dir.path().join("right_raw.mkv");
    let left_av = dir.path().join("left.mp4");
    let right_av = dir.path().join("right.mp4");

    let wave_luma = |t_frames: f64| -> u8 {
        let phase = t_frames.rem_euclid(18.0);
        let tri = if phase <= 9.0 {
            phase / 9.0
        } else {
            (18.0 - phase) / 9.0
        };
        (36.0 + 180.0 * tri).round() as u8
    };

    let write_wave = |path: &Path, frames: usize, rate_scale: f64| {
        let cfg = EncoderConfig {
            encoder_name: Some("ffv1".into()),
            container: Container::Mkv,
            gop_size: Some(1),
            ..Default::default()
        };
        let mut enc = VideoEncoder::new(path, 64, 64, ffmpeg_next::Rational(30, 1), &cfg).unwrap();
        let mut nv12 = vec![128u8; 64 * 64 * 3 / 2];
        for i in 0..frames {
            nv12[..64 * 64].fill(wave_luma(i as f64 / rate_scale));
            enc.write_nv12_frame(&nv12, None).unwrap();
        }
        enc.finish().unwrap();
    };

    const TOTAL_FRAMES: usize = 210;
    const DRIFT_PPM: f64 = -10_000.0;
    let right_rate = 1.0 + DRIFT_PPM * 1e-6; // 0.99
    write_wave(&left_video, TOTAL_FRAMES, 1.0);
    write_wave(&right_video, TOTAL_FRAMES, right_rate);

    // Mux distinct audio tracks: camera 0 gets a per-second stepped tone (400 + 200*floor(t) Hz)
    // so both camera selection and timeline origin are verified; camera 1 gets a distinct 1800 Hz tone.
    for (src, dst, audio_expr) in [
        (&left_video, &left_av, "0.5*sin(2*PI*(400+200*floor(t))*t)"),
        (&right_video, &right_av, "0.5*sin(2*PI*1800*t)"),
    ] {
        let status = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(src)
            .args([
                "-f",
                "lavfi",
                "-i",
                &format!("aevalsrc={audio_expr}:s=48000:d=7"),
            ])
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
            .expect("mux wave fixture");
        assert!(status.success());
    }

    let stitch_and_measure_seam =
        |drift_ppm: f64, name: &str| -> (Vec<f64>, Vec<f64>, std::path::PathBuf) {
            let mut cal = calibration(0);
            cal.projection.camera_rig_mut().unwrap().blend_width_rad = 0.0;
            cal.sync_drift_ppm = drift_ppm;
            let out = dir.path().join(name);
            let result = StitchJob::with_calibration(
                reco_io::SourceSpec::stereo_files(left_av.clone(), right_av.clone()),
                cal,
                &out,
            )
            .cpu()
            .resolution(64, 64)
            .quality(Quality::Value(95))
            .audio(AudioMode::CopyFrom(0))
            .encoder_name("libx264")
            .preset("ultrafast")
            .max_frames(205)
            .on_session(|session, _| {
                session.core_mut().set_constrained_look(false);
                Ok(())
            })
            .run(&Arc::new(AtomicBool::new(false)))
            .unwrap();
            assert_eq!(result.frames_processed, 205);

            let mut dec = VideoDecoder::open_software(&out).unwrap();
            let mut left_series = Vec::with_capacity(205);
            let mut right_series = Vec::with_capacity(205);
            while let Some(frame) = dec.next_frame().unwrap() {
                let w = frame.width as usize;
                let row = (frame.height as usize) / 2;
                left_series.push(f64::from(frame.y[row * w + w / 4]));
                right_series.push(f64::from(frame.y[row * w + (3 * w) / 4]));
            }
            assert_eq!(left_series.len(), 205);
            (left_series, right_series, out)
        };

    // Without drift compensation, late frames accumulate ~2 frames (~40 luma) of seam desync.
    let (uncomp_l, uncomp_r, _) = stitch_and_measure_seam(0.0, "uncompensated.mp4");
    let uncomp_late_max = uncomp_l[180..205]
        .iter()
        .zip(&uncomp_r[180..205])
        .map(|(l, r)| (l - r).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        uncomp_late_max > 30.0,
        "expected >=1.5-frame (~30+ luma) uncompensated late seam desync, got {uncomp_late_max:.1}"
    );

    // With sync_drift_ppm = -10,000, every single frame stays within ±0.5 frames (~10 luma
    // plus small codec/color tolerance) across the entire clip, and camera-0 audio stays locked.
    let (comp_l, comp_r, comp_out) = stitch_and_measure_seam(DRIFT_PPM, "compensated.mp4");
    let comp_max_diff = comp_l
        .iter()
        .zip(&comp_r)
        .map(|(l, r)| (l - r).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        comp_max_diff <= 14.0,
        "drift-compensated seam diverged beyond ±0.5 frames: max luma diff {comp_max_diff:.1} (expected <= 14.0)"
    );
    let early_hz = tone_hz_in(&comp_out, "0.2", "0.2");
    assert!(
        (early_hz - 400.0).abs() < 20.0,
        "camera 0 early audio wrong: {early_hz:.1} Hz (expected 400 Hz)"
    );
    let late_hz = tone_hz_in(&comp_out, "5.2", "0.2");
    assert!(
        (late_hz - 1400.0).abs() < 25.0,
        "camera 0 late audio drifted or wrong source: {late_hz:.1} Hz (expected 1400 Hz)"
    );
    let audio_dur = audio_end_secs(&comp_out);
    let expected_dur = 205.0 / 30.0;
    assert!(
        (audio_dur - expected_dur).abs() < 0.08,
        "camera 0 audio duration drifted from output video: {audio_dur:.3}s vs {expected_dur:.3}s"
    );

    // Explicit SourceSpec::with_frame_sync overrides calibration (offset, drift) as a unit:
    // (1) passing (0, DRIFT_PPM) must NOT inherit a conflicting calibration sync_offset, and
    // (2) passing FrameSync::ZERO must disable saved calibration drift.
    let mut conflicting_cal = calibration(-30);
    conflicting_cal
        .projection
        .camera_rig_mut()
        .unwrap()
        .blend_width_rad = 0.0;
    conflicting_cal.sync_drift_ppm = 0.0;
    let spec_override_out = dir.path().join("spec_override.mp4");
    let spec_sync = reco_core::calibration::FrameSync::new(0, DRIFT_PPM).unwrap();
    StitchJob::with_calibration(
        reco_io::SourceSpec::stereo_files(left_av.clone(), right_av.clone())
            .with_frame_sync(spec_sync)
            .unwrap(),
        conflicting_cal,
        &spec_override_out,
    )
    .cpu()
    .resolution(64, 64)
    .quality(Quality::Value(95))
    .audio(AudioMode::CopyFrom(0))
    .encoder_name("libx264")
    .preset("ultrafast")
    .window(ProcessingWindow::from_start(3.0).unwrap())
    .max_frames(90)
    .on_session(|session, _| {
        session.core_mut().set_constrained_look(false);
        Ok(())
    })
    .run(&Arc::new(AtomicBool::new(false)))
    .unwrap();
    // Window starts at t=3.0s (past the n=50 slip) with offset=0 -> camera 0 tone is 1000 Hz
    // (inheriting cal.sync_offset=-30 would have shifted audio to t=4.0s = 1200 Hz).
    let override_hz = tone_hz_in(&spec_override_out, "0.2", "0.2");
    assert!(
        (override_hz - 1000.0).abs() < 25.0,
        "explicit SourceSpec sync(0, drift) inherited calibration offset: got {override_hz:.1} Hz (expected 1000 Hz)"
    );
    let mut dec = VideoDecoder::open_software(&spec_override_out).unwrap();
    let mut override_max_diff = 0.0_f64;
    while let Some(frame) = dec.next_frame().unwrap() {
        let w = frame.width as usize;
        let row = (frame.height as usize) / 2;
        let l = f64::from(frame.y[row * w + w / 4]);
        let r = f64::from(frame.y[row * w + (3 * w) / 4]);
        override_max_diff = override_max_diff.max((l - r).abs());
    }
    assert!(
        override_max_diff <= 14.0,
        "explicit SourceSpec drift after start_time=3.0s diverged: {override_max_diff:.1}"
    );

    let mut drift_cal = calibration(0);
    drift_cal
        .projection
        .camera_rig_mut()
        .unwrap()
        .blend_width_rad = 0.0;
    drift_cal.sync_drift_ppm = DRIFT_PPM;
    let zero_override_out = dir.path().join("spec_zero_override.mp4");
    StitchJob::with_calibration(
        reco_io::SourceSpec::stereo_files(left_av, right_av)
            .with_frame_sync(reco_core::calibration::FrameSync::ZERO)
            .unwrap(),
        drift_cal,
        &zero_override_out,
    )
    .cpu()
    .resolution(64, 64)
    .quality(Quality::Value(95))
    .audio(AudioMode::Disabled)
    .encoder_name("libx264")
    .preset("ultrafast")
    .window(ProcessingWindow::from_start(6.0).unwrap())
    .max_frames(20)
    .on_session(|session, _| {
        session.core_mut().set_constrained_look(false);
        Ok(())
    })
    .run(&Arc::new(AtomicBool::new(false)))
    .unwrap();
    let mut dec = VideoDecoder::open_software(&zero_override_out).unwrap();
    let mut zero_override_max_diff = 0.0_f64;
    while let Some(frame) = dec.next_frame().unwrap() {
        let w = frame.width as usize;
        let row = (frame.height as usize) / 2;
        let l = f64::from(frame.y[row * w + w / 4]);
        let r = f64::from(frame.y[row * w + (3 * w) / 4]);
        zero_override_max_diff = zero_override_max_diff.max((l - r).abs());
    }
    assert!(
        zero_override_max_diff > 30.0,
        "explicit FrameSync::ZERO failed to disable saved calibration drift: max diff {zero_override_max_diff:.1}"
    );
}
