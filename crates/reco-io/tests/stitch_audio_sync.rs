//! File-job audio must follow the same source offset, processing window, and drift schedule as video.

#![cfg(feature = "ffmpeg")]

mod common;

use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use common::fixtures::stereo_calibration;
use reco_core::calibration::{Calibration, FrameSync};
use reco_io::ffmpeg::decoder::VideoDecoder;
use reco_io::output::{
    AudioCleanupConfig, AudioDelaySync, AudioMode, AudioMuteControl, Container, Quality,
};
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

#[test]
fn manual_audio_delay_shifts_decoded_phase_and_mute_local_silences_audio() {
    let dir = tempfile::tempdir().unwrap();
    // Step tone: 400 Hz for t < 1.0s, 1400 Hz for t >= 1.0s (3 seconds total @ 30 fps).
    let input = dir.path().join("step.mp4");
    fixture_with_rate(
        &input,
        "64x64",
        "30",
        3,
        "0.5*sin(2*PI*if(lt(t\\,1.0)\\,400\\,1400)*t)",
    );

    // 1. Positive manual delay (+500 ms): transition shifts from 1.0s -> 1.5s.
    //    So at t=[1.15s, 1.35s] we hear 400 Hz, and at t=[1.65s, 1.85s] we hear 1400 Hz.
    let delayed = dir.path().join("delayed.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input.clone()).into(),
        cal_with_offset(0).into(),
        &delayed,
        StitchConfig {
            audio_delay: AudioDelaySync::ManualMs(500.0),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    // Verify first audio packet starts near +0.5s with strictly monotonic DTS.
    {
        let mut ictx = ffmpeg_next::format::input(&delayed).unwrap();
        let stream = ictx
            .streams()
            .best(ffmpeg_next::media::Type::Audio)
            .unwrap();
        let (idx, tb) = (stream.index(), stream.time_base());
        let times: Vec<f64> = ictx
            .packets()
            .filter(|(s, _)| s.index() == idx)
            .map(|(_, p)| p.pts().unwrap() as f64 * tb.0 as f64 / tb.1 as f64)
            .collect();
        assert!(!times.is_empty());
        assert!(
            (times[0] - 0.5).abs() < 0.04,
            "expected first audio PTS near +0.5s, got {:.4}s",
            times[0]
        );
        assert!(times.windows(2).all(|w| w[1] > w[0]));
    }
    assert!((tone_hz_in(&delayed, "1.15", "0.2") - 400.0).abs() < 30.0);
    assert!((tone_hz_in(&delayed, "1.65", "0.2") - 1400.0).abs() < 40.0);

    // 2. Negative manual delay (-500 ms): pre-zero [0..0.5s) clips cleanly, transition shifts 1.0s -> 0.5s.
    //    So at t=[0.15s, 0.35s] we hear 400 Hz, and at t=[0.65s, 0.85s] we hear 1400 Hz.
    let advanced = dir.path().join("advanced.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input.clone()).into(),
        cal_with_offset(0).into(),
        &advanced,
        StitchConfig {
            audio_delay: AudioDelaySync::ManualMs(-500.0),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    {
        let mut ictx = ffmpeg_next::format::input(&advanced).unwrap();
        let stream = ictx
            .streams()
            .best(ffmpeg_next::media::Type::Audio)
            .unwrap();
        let (idx, tb) = (stream.index(), stream.time_base());
        let times: Vec<f64> = ictx
            .packets()
            .filter(|(s, _)| s.index() == idx)
            .map(|(_, p)| p.pts().unwrap() as f64 * tb.0 as f64 / tb.1 as f64)
            .collect();
        assert!(!times.is_empty());
        assert!(
            times[0] >= 0.0 && times[0] < 0.05,
            "expected first advanced audio PTS near 0.0s, got {:.4}s",
            times[0]
        );
        assert!(times.windows(2).all(|w| w[1] > w[0]));
    }
    assert!((tone_hz_in(&advanced, "0.15", "0.2") - 400.0).abs() < 30.0);
    assert!((tone_hz_in(&advanced, "0.65", "0.2") - 1400.0).abs() < 40.0);

    // 3. AudioMode::Disabled omits the audio stream completely; AudioMuteControl::new(true, false)
    //    keeps a silent AAC route so runtime unmute stays possible.
    let disabled = dir.path().join("disabled_audio.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input.clone()).into(),
        cal_with_offset(0).into(),
        &disabled,
        StitchConfig {
            max_frames: Some(15),
            ..base_config(AudioMode::Disabled)
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let disabled_ctx = ffmpeg_next::format::input(&disabled).unwrap();
    assert!(
        disabled_ctx
            .streams()
            .best(ffmpeg_next::media::Type::Audio)
            .is_none(),
        "AudioMode::Disabled must omit the audio stream"
    );

    let muted = dir.path().join("muted_local.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input).into(),
        cal_with_offset(0).into(),
        &muted,
        StitchConfig {
            audio_mute: AudioMuteControl::new(true, false),
            max_frames: Some(30),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let muted_pcm = decode_mono_48k(&muted);
    assert!(
        !muted_pcm.is_empty(),
        "muted AAC route must emit silent samples"
    );
    let muted_peak = muted_pcm.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert_eq!(muted_peak, 0.0, "muted local output leaked non-zero audio");
}

fn decode_mono_48k(path: &Path) -> Vec<f32> {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"])
        .output()
        .expect("ffmpeg full audio decode");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[test]
fn fragmented_mp4_positive_audio_delay_emits_leading_silence_before_delayed_audio() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("steady_tone.mp4");
    fixture_with_rate(&input, "64x64", "30", 3, "0.5*sin(2*PI*440*t)");

    let fmp4 = dir.path().join("delayed_frag.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input).into(),
        cal_with_offset(0).into(),
        &fmp4,
        StitchConfig {
            container: Some(Container::Mp4Fragmented),
            audio_delay: AudioDelaySync::ManualMs(500.0),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();

    // First fragment's audio timeline starts cleanly at t = 0 with strictly monotonic DTS.
    {
        let mut ictx = ffmpeg_next::format::input(&fmp4).unwrap();
        let stream = ictx
            .streams()
            .best(ffmpeg_next::media::Type::Audio)
            .expect("fMP4 audio stream");
        let (idx, tb) = (stream.index(), stream.time_base());
        let pts_list: Vec<i64> = ictx
            .packets()
            .filter(|(s, _)| s.index() == idx)
            .map(|(_, p)| p.pts().unwrap())
            .collect();
        assert!(!pts_list.is_empty());
        assert_eq!(
            pts_list[0], 0,
            "fragmented MP4 leading silence must anchor first audio packet at tfdt = 0"
        );
        assert!(
            pts_list.windows(2).all(|w| w[1] > w[0]),
            "fragmented MP4 audio PTS must stay strictly monotonic"
        );
        let total_secs = pts_list.last().unwrap().to_owned() as f64 * tb.0 as f64 / tb.1 as f64;
        assert!(
            total_secs > 2.5,
            "expected ~3s fMP4 audio, got {total_secs:.3}s"
        );
    }

    // Decoded PCM must be exact silence throughout [0, 480 ms) and audible ~440 Hz starting at ~500 ms.
    let samples = decode_mono_48k(&fmp4);
    assert!(
        samples.len() >= 96_000,
        "expected >= 2s decoded samples, got {}",
        samples.len()
    );
    let lead_480ms = &samples[..23_040]; // 0.480 s * 48_000 Hz
    let lead_peak = lead_480ms.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert_eq!(
        lead_peak, 0.0,
        "fragmented MP4 with ManualMs(500) played audible audio before 480 ms (peak={lead_peak})"
    );

    let audible_window = &samples[26_400..72_000]; // [0.550 s, 1.500 s)
    let audible_peak = audible_window.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        audible_peak > 0.25,
        "expected audible signal after 500 ms delay, got peak={audible_peak}"
    );
    assert!((tone_hz_in(&fmp4, "0.60", "0.30") - 440.0).abs() < 30.0);
}

#[test]
fn positive_audio_delay_with_start_time_and_sync_offset_stays_monotonic_on_fmp4_and_flv() {
    use std::io::Read;
    use std::net::TcpListener;

    let dir = tempfile::tempdir().unwrap();
    let input_25 = dir.path().join("in_25fps.mp4");
    fixture_with_rate(&input_25, "64x64", "25", 2, "0.5*sin(2*PI*440*t)");

    // 1. 25 fps fMP4 with --start-time 0.04 and --audio-delay-ms 250:
    //    effective leading gap is 210 ms (10080 ticks @ 48 kHz); must not overshoot into 10240 >= 10080.
    let fmp4_start = dir.path().join("fmp4_start_004.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input_25.clone(), input_25.clone()).into(),
        cal_with_offset(0).into(),
        &fmp4_start,
        StitchConfig {
            container: Some(Container::Mp4Fragmented),
            window: ProcessingWindow::from_start(0.04).unwrap(),
            audio_delay: AudioDelaySync::ManualMs(250.0),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();

    // 2. 25 fps fMP4 with 1-frame camera sync offset (-1 on cam 0) and --audio-delay-ms 250.
    let fmp4_sync = dir.path().join("fmp4_sync_1frame.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input_25.clone(), input_25).into(),
        cal_with_offset(-1).into(),
        &fmp4_sync,
        StitchConfig {
            container: Some(Container::Mp4Fragmented),
            audio_delay: AudioDelaySync::ManualMs(250.0),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();

    for (label, path) in [("start=0.04", &fmp4_start), ("sync=-1", &fmp4_sync)] {
        let mut ictx = ffmpeg_next::format::input(path).unwrap();
        let stream = ictx
            .streams()
            .best(ffmpeg_next::media::Type::Audio)
            .expect("fMP4 audio stream");
        let idx = stream.index();
        let dts_list: Vec<i64> = ictx
            .packets()
            .filter(|(s, _)| s.index() == idx)
            .map(|(_, p)| p.dts().or_else(|| p.pts()).unwrap())
            .collect();
        assert!(!dts_list.is_empty(), "{label}: empty audio");
        assert!(
            dts_list.windows(2).all(|w| w[1] > w[0]),
            "{label}: non-monotonic audio DTS"
        );
        let samples = decode_mono_48k(path);
        // Effective gap is 210 ms: [0, 180 ms) silent, [300 ms, 1000 ms) audible 440 Hz.
        let lead_peak = samples[..8_640].iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        let tail_peak = samples[14_400..48_000]
            .iter()
            .fold(0.0f32, |m, &s| m.max(s.abs()));
        assert_eq!(lead_peak, 0.0, "{label}: leaked audio during leading delay");
        assert!(tail_peak > 0.25, "{label}: missing delayed audio");
        assert!((tone_hz_in(path, "0.35", "0.30") - 440.0).abs() < 30.0);
    }

    // 3. 20 fps live FLV over localhost TCP with --audio-delay-ms 250 (and 1-frame start-time 0.05).
    let input_20 = dir.path().join("in_20fps.mp4");
    fixture_with_rate(&input_20, "64x64", "20", 2, "0.5*sin(2*PI*440*t)");
    for (label, start_opt) in [("20fps_flv_0", None), ("20fps_flv_005", Some(0.05))] {
        let received_flv = dir.path().join(format!("{label}.flv"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let out_clone = received_flv.clone();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let _ = stream.read_to_end(&mut buf);
            std::fs::write(&out_clone, &buf).unwrap();
        });

        let window = match start_opt {
            Some(s) => ProcessingWindow::from_start(s).unwrap(),
            None => ProcessingWindow::full(),
        };
        let url = format!("tcp://{addr}");
        run_stitch_job(
            SourceSpec::stereo_files(input_20.clone(), input_20.clone()).into(),
            cal_with_offset(0).into(),
            Path::new(&url),
            StitchConfig {
                container: Some(Container::Flv),
                window,
                audio_delay: AudioDelaySync::ManualMs(250.0),
                ..base_config(AudioMode::CopyFrom(0))
            },
            unconstrained_hooks(),
            &Arc::default(),
        )
        .unwrap();
        server.join().unwrap();

        let mut ictx = ffmpeg_next::format::input(&received_flv).unwrap();
        let stream = ictx
            .streams()
            .best(ffmpeg_next::media::Type::Audio)
            .expect("FLV audio stream");
        let idx = stream.index();
        let dts_list: Vec<i64> = ictx
            .packets()
            .filter(|(s, _)| s.index() == idx)
            .map(|(_, p)| p.dts().or_else(|| p.pts()).unwrap())
            .collect();
        assert!(!dts_list.is_empty(), "{label}: empty FLV audio");
        assert!(
            dts_list.windows(2).all(|w| w[1] > w[0]),
            "{label}: non-monotonic FLV audio DTS"
        );
        let samples = decode_mono_48k(&received_flv);
        let lead_end = if start_opt.is_some() { 8_160 } else { 10_560 }; // 170ms or 220ms
        let lead_peak = samples[..lead_end]
            .iter()
            .fold(0.0f32, |m, &s| m.max(s.abs()));
        let tail_peak = samples[16_800..48_000]
            .iter()
            .fold(0.0f32, |m, &s| m.max(s.abs()));
        assert_eq!(lead_peak, 0.0, "{label}: leaked audio during FLV delay");
        assert!(tail_peak > 0.25, "{label}: missing delayed FLV audio");
    }
}

#[test]
fn fragmented_mp4_positive_audio_delay_rejects_non_aac_pcm_local_and_network() {
    let dir = tempfile::tempdir().unwrap();
    // Use built-in FFmpeg encoders (`mp2` and native `opus`) present in both system FFmpeg and
    // the pinned CI SDK (which omits external `libmp3lame`/`libopus`).
    let codecs: &[(&str, &[&str])] = &[
        ("mp2", &["-c:a", "mp2", "-b:a", "128k"]),
        ("opus", &["-c:a", "opus", "-strict", "-2", "-b:a", "64k"]),
    ];
    for &(codec_label, audio_args) in codecs {
        let input = dir.path().join(format!("in_{codec_label}.mkv"));
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=2",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(2*PI*440*t):s=48000:d=2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
        ])
        .args(audio_args)
        .arg(&input);
        let out = cmd.output().expect("ffmpeg fixture");
        assert!(
            out.status.success(),
            "{codec_label} fixture failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let fmp4 = dir.path().join(format!("out_{codec_label}_fmp4.mp4"));
        let err = run_stitch_job(
            SourceSpec::stereo_files(input.clone(), input.clone()).into(),
            cal_with_offset(0).into(),
            &fmp4,
            StitchConfig {
                container: Some(Container::Mp4Fragmented),
                audio_delay: AudioDelaySync::ManualMs(500.0),
                ..base_config(AudioMode::CopyFrom(0))
            },
            unconstrained_hooks(),
            &Arc::default(),
        )
        .expect_err("local fMP4 + positive delay + non-AAC/PCM must fail explicitly");
        let msg = err.to_string();
        assert!(
            msg.contains("positive audio delay on fragmented MP4 requires AAC or PCM audio"),
            "{codec_label} local: unexpected error: {msg}"
        );
        assert!(
            !fmp4.exists(),
            "{codec_label} local: rejected run must not leave partial output file"
        );

        // Network fMP4 destinations must enforce the same validation before connecting/muxing.
        let net_err = run_stitch_job(
            SourceSpec::stereo_files(input.clone(), input).into(),
            cal_with_offset(0).into(),
            "tcp://127.0.0.1:1",
            StitchConfig {
                container: Some(Container::Mp4Fragmented),
                audio_delay: AudioDelaySync::ManualMs(500.0),
                ..base_config(AudioMode::CopyFrom(0))
            },
            unconstrained_hooks(),
            &Arc::default(),
        )
        .expect_err("network fMP4 + positive delay + non-AAC/PCM must fail explicitly");
        let net_msg = net_err.to_string();
        assert!(
            net_msg.contains("positive audio delay on fragmented MP4 requires AAC or PCM audio"),
            "{codec_label} network: unexpected error: {net_msg}"
        );
    }
}

fn tone_amplitude_at_hz(samples: &[f32], sample_rate: f64, freq_hz: f64) -> f64 {
    assert!(!samples.is_empty());
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    let step = std::f64::consts::TAU * freq_hz / sample_rate;
    for (i, &s) in samples.iter().enumerate() {
        let phase = step * i as f64;
        re += f64::from(s) * phase.cos();
        im += f64::from(s) * phase.sin();
    }
    2.0 * (re * re + im * im).sqrt() / samples.len() as f64
}

fn rms_f32(samples: &[f32]) -> f64 {
    assert!(!samples.is_empty());
    let sum: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum / samples.len() as f64).sqrt()
}

fn dbfs(val: f64) -> f64 {
    20.0 * val.max(1e-12).log10()
}

#[test]
fn audio_cleanup_wind_highpass_attenuates_30hz_while_default_stream_copy_preserves_it() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("wind_and_tone.mp4");
    // Strong 30 Hz wind rumble (0.35) + 1 kHz tone (0.35), 2 seconds @ 30 fps.
    fixture_with_rate(
        &input,
        "64x64",
        "30",
        2,
        "0.35*sin(2*PI*30*t)+0.35*sin(2*PI*1000*t)",
    );

    // 1. Default stream-copy path leaves 30 Hz wind rumble untouched.
    let copy_out = dir.path().join("copy.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input.clone()).into(),
        cal_with_offset(0).into(),
        &copy_out,
        base_config(AudioMode::CopyFrom(0)),
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let copy_pcm = decode_mono_48k(&copy_out);
    let copy_mid = &copy_pcm[24_000..72_000]; // 1.0 s steady-state window
    let copy_ratio_db = dbfs(
        tone_amplitude_at_hz(copy_mid, 48_000.0, 30.0)
            / tone_amplitude_at_hz(copy_mid, 48_000.0, 1_000.0),
    );
    assert!(
        copy_ratio_db.abs() < 2.0,
        "stream copy must preserve 30 Hz / 1 kHz balance, got {copy_ratio_db:.2} dB"
    );

    // 2. Wind high-pass at 100 Hz attenuates 30 Hz by > 15 dB relative to 1 kHz.
    let hpf_out = dir.path().join("hpf.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input).into(),
        cal_with_offset(0).into(),
        &hpf_out,
        StitchConfig {
            audio_cleanup: AudioCleanupConfig {
                highpass_hz: Some(100.0),
                leveler: false,
            },
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let hpf_pcm = decode_mono_48k(&hpf_out);
    let hpf_mid = &hpf_pcm[24_000..72_000];
    let hpf_30 = tone_amplitude_at_hz(hpf_mid, 48_000.0, 30.0);
    let hpf_1k = tone_amplitude_at_hz(hpf_mid, 48_000.0, 1_000.0);
    let hpf_ratio_db = dbfs(hpf_30 / hpf_1k);
    assert!(
        hpf_ratio_db < copy_ratio_db - 15.0,
        "expected 30 Hz / 1 kHz drop > 15 dB (copy={copy_ratio_db:.2} dB, hpf={hpf_ratio_db:.2} dB)"
    );
    assert!(
        hpf_1k > 0.25,
        "1 kHz passband tone should remain strong, got amp={hpf_1k:.3}"
    );
}

#[test]
fn audio_cleanup_leveler_boosts_quiet_tone_without_clipping_and_keeps_silence_silent() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("quiet_then_silent.mp4");
    // [0.0, 2.0) quiet -30 dBFS RMS (~0.0447 peak) 440 Hz tone; [2.0, 3.0) silence.
    fixture_with_rate(
        &input,
        "64x64",
        "30",
        3,
        "if(lt(t\\,2.0)\\,0.0447*sin(2*PI*440*t)\\,0)",
    );

    let copy_out = dir.path().join("copy_quiet.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input.clone()).into(),
        cal_with_offset(0).into(),
        &copy_out,
        base_config(AudioMode::CopyFrom(0)),
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();

    let leveled_out = dir.path().join("leveled_quiet.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input).into(),
        cal_with_offset(0).into(),
        &leveled_out,
        StitchConfig {
            audio_cleanup: AudioCleanupConfig {
                highpass_hz: None,
                leveler: true,
            },
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();

    let copy_pcm = decode_mono_48k(&copy_out);
    let leveled_pcm = decode_mono_48k(&leveled_out);
    assert!(leveled_pcm.len() >= 134_400, "expected ~3s audio");

    // Compare settled quiet tone window [1.0, 1.8) s.
    let copy_rms_db = dbfs(rms_f32(&copy_pcm[48_000..86_400]));
    let leveled_rms_db = dbfs(rms_f32(&leveled_pcm[48_000..86_400]));
    let boost_db = leveled_rms_db - copy_rms_db;
    assert!(
        boost_db > 6.0,
        "expected > +6 dB leveler boost on quiet tone (copy={copy_rms_db:.2} dBFS, leveled={leveled_rms_db:.2} dBFS)"
    );
    let peak = leveled_pcm.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        peak <= 0.95,
        "leveled output must remain unclipped (peak={peak:.4})"
    );

    // Trailing silence segment [2.2, 2.8) s must stay silent (not boosted).
    let silence_peak = leveled_pcm[105_600..134_400]
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        silence_peak < 1e-3,
        "silence segment should remain silent, got peak={silence_peak}"
    );
}

#[test]
fn audio_cleanup_transcodes_non_aac_inputs_for_fmp4_delay_and_mute_control() {
    let dir = tempfile::tempdir().unwrap();
    // Built-in encoders only (`opus -strict -2` and `pcm_s16le`), both rejected by raw fMP4+delay
    // stream copy unless transcoded to 48 kHz AAC-LC via AudioCleanupConfig.
    let codecs: &[(&str, &[&str])] = &[
        ("opus", &["-c:a", "opus", "-strict", "-2", "-b:a", "64k"]),
        ("pcm_s16le", &["-c:a", "pcm_s16le"]),
    ];

    for &(label, audio_args) in codecs {
        let input = dir.path().join(format!("in_{label}.mkv"));
        let out = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=64x64:r=30:d=3",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc=0.4*sin(2*PI*440*t):s=48000:d=3",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
            ])
            .args(audio_args)
            .arg(&input)
            .output()
            .expect("ffmpeg non-aac fixture");
        assert!(
            out.status.success(),
            "{label} fixture failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 1. fMP4 + ManualMs(500.0) + cleanup succeeds cleanly and preserves 500 ms leading silence.
        let fmp4 = dir.path().join(format!("out_{label}_fmp4.mp4"));
        run_stitch_job(
            SourceSpec::stereo_files(input.clone(), input.clone()).into(),
            cal_with_offset(0).into(),
            &fmp4,
            StitchConfig {
                container: Some(Container::Mp4Fragmented),
                audio_delay: AudioDelaySync::ManualMs(500.0),
                audio_cleanup: AudioCleanupConfig::standard(),
                ..base_config(AudioMode::CopyFrom(0))
            },
            unconstrained_hooks(),
            &Arc::default(),
        )
        .unwrap();

        {
            let mut ictx = ffmpeg_next::format::input(&fmp4).unwrap();
            let stream = ictx
                .streams()
                .best(ffmpeg_next::media::Type::Audio)
                .expect("transcoded AAC audio stream");
            assert_eq!(stream.parameters().id(), ffmpeg_next::codec::Id::AAC);
            let idx = stream.index();
            let dts: Vec<i64> = ictx
                .packets()
                .filter(|(s, _)| s.index() == idx)
                .map(|(_, p)| p.dts().or_else(|| p.pts()).unwrap())
                .collect();
            assert!(!dts.is_empty(), "{label}: empty fMP4 audio");
            assert!(
                dts.windows(2).all(|w| w[1] > w[0]),
                "{label}: non-monotonic fMP4 audio DTS"
            );
        }

        let pcm = decode_mono_48k(&fmp4);
        assert!(pcm.len() >= 96_000, "{label}: short decoded audio");
        let lead_peak = pcm[..22_080].iter().fold(0.0f32, |m, &s| m.max(s.abs())); // [0, 460 ms)
        assert_eq!(
            lead_peak, 0.0,
            "{label}: expected 500 ms leading silence on fMP4, got peak={lead_peak}"
        );
        let audible_peak = pcm[28_800..72_000]
            .iter()
            .fold(0.0f32, |m, &s| m.max(s.abs())); // [0.60, 1.50) s
        assert!(
            audible_peak > 0.1,
            "{label}: expected audible cleaned tone after 500 ms delay, got peak={audible_peak}"
        );
        assert!((tone_hz_in(&fmp4, "0.70", "0.30") - 440.0).abs() < 35.0);

        // 2. Runtime mute control works cleanly on the transcoded AAC stream (both static and mid-stream toggle).
        let mute = AudioMuteControl::new(false, false);
        let mute_toggle = mute.clone();
        let muted = dir.path().join(format!("out_{label}_muted.mp4"));
        run_stitch_job(
            SourceSpec::stereo_files(input.clone(), input).into(),
            cal_with_offset(0).into(),
            &muted,
            StitchConfig {
                audio_mute: mute,
                audio_cleanup: AudioCleanupConfig::standard(),
                ..base_config(AudioMode::CopyFrom(0))
            },
            StitchHooks {
                on_progress: Some(Box::new(move |p| {
                    if p.frames_completed >= 30 {
                        mute_toggle.set_local_muted(true);
                    }
                })),
                ..unconstrained_hooks()
            },
            &Arc::default(),
        )
        .unwrap();
        let toggled_pcm = decode_mono_48k(&muted);
        assert!(
            toggled_pcm.len() >= 120_000,
            "{label}: toggled transcoded AAC route must emit full timeline samples"
        );
        let early_peak = toggled_pcm[4_800..24_000]
            .iter()
            .fold(0.0f32, |m, &s| m.max(s.abs())); // [0.10, 0.50) s: unmuted
        let late_peak = toggled_pcm[96_000..124_800]
            .iter()
            .fold(0.0f32, |m, &s| m.max(s.abs())); // [2.00, 2.60) s: muted mid-stream
        assert!(
            early_peak > 0.1,
            "{label}: expected audible cleaned audio before runtime mute (peak={early_peak})"
        );
        assert_eq!(
            late_peak, 0.0,
            "{label}: runtime mute leaked non-zero audio after toggle (peak={late_peak})"
        );
    }
}

#[test]
fn audio_cleanup_windowed_clip_and_combined_project_flush_cleanly_without_raw_lead_leak() {
    use reco_io::project::run::{
        ProjectExportMode, ProjectRunHooks, ProjectRunOptions, run_project_job,
    };
    use reco_io::project::{
        Period, PeriodAudio, PeriodClip, PeriodSource, PeriodSync, Project, ProjectSelection,
    };

    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("wind_3s.mp4");
    // 3 seconds containing heavy 30 Hz wind rumble + 1 kHz tone.
    fixture_with_rate(
        &input,
        "64x64",
        "30",
        3,
        "0.35*sin(2*PI*30*t)+0.35*sin(2*PI*1000*t)",
    );

    // 1. Windowed clip [0.5, 1.5): valid monotonic PTS/DTS and full 1.0 s flushed cleanly.
    let windowed = dir.path().join("windowed_cleanup.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input.clone()).into(),
        cal_with_offset(0).into(),
        &windowed,
        StitchConfig {
            window: ProcessingWindow::new(0.5, Some(1.5)).unwrap(),
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    {
        let mut ictx = ffmpeg_next::format::input(&windowed).unwrap();
        let stream = ictx
            .streams()
            .best(ffmpeg_next::media::Type::Audio)
            .expect("windowed audio");
        let idx = stream.index();
        let dts: Vec<i64> = ictx
            .packets()
            .filter(|(s, _)| s.index() == idx)
            .map(|(_, p)| p.dts().or_else(|| p.pts()).unwrap())
            .collect();
        assert!(!dts.is_empty());
        assert!(dts.windows(2).all(|w| w[1] > w[0]));
    }
    let end_secs = audio_end_secs(&windowed);
    assert!(
        (end_secs - 1.0).abs() < 0.05,
        "windowed clip [0.5, 1.5) should flush full ~1.0s duration, got {end_secs:.3}s"
    );

    // 2. Combined project export with two clipped segments [0.5, 1.5) and [1.5, 2.5):
    //    must stay monotonic across seam, flush full ~2.0s duration, and never splice
    //    raw uncleaned source lead packets into the cleaned AAC output.
    let cal_path = dir.path().join("cal.json");
    cal_with_offset(0).to_file(&cal_path).unwrap();
    let project = Project {
        schema_version: 1,
        title: Some("cleanup-combined".into()),
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "half1".into(),
            label: Some("First Half".into()),
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["wind_3s.mp4".into()], vec!["wind_3s.mp4".into()]],
            },
            calibration: None,
            sync: Some(PeriodSync {
                offset: 0,
                drift_ppm: 0.0,
            }),
            audio: Some(PeriodAudio::Camera { index: 0 }),
            clips: vec![
                PeriodClip {
                    label: Some("Clip 1".into()),
                    start_secs: 0.5,
                    end_secs: Some(1.5),
                },
                PeriodClip {
                    label: Some("Clip 2".into()),
                    start_secs: 1.5,
                    end_secs: Some(2.5),
                },
            ],
        }],
    };
    let combined = dir.path().join("combined_cleanup.mp4");
    let options = ProjectRunOptions {
        selection: ProjectSelection::All,
        export: ProjectExportMode::Combined {
            output: combined.clone(),
        },
        default_calibration: None,
        audio_override: None,
        stitch_config: StitchConfig {
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
    };
    let hooks = ProjectRunHooks {
        make_stitch_hooks: Some(Box::new(|_, _| unconstrained_hooks())),
        ..Default::default()
    };
    let result = run_project_job(&project, dir.path(), options, hooks, &Arc::default()).unwrap();
    assert_eq!(result.chapters_written, 2);

    {
        let mut ictx = ffmpeg_next::format::input(&combined).unwrap();
        let stream = ictx
            .streams()
            .best(ffmpeg_next::media::Type::Audio)
            .expect("combined audio");
        let idx = stream.index();
        let dts: Vec<i64> = ictx
            .packets()
            .filter(|(s, _)| s.index() == idx)
            .map(|(_, p)| p.dts().or_else(|| p.pts()).unwrap())
            .collect();
        assert!(!dts.is_empty());
        assert!(
            dts.windows(2).all(|w| w[1] > w[0]),
            "combined project cleaned audio DTS must stay strictly monotonic"
        );
    }
    let combined_end = audio_end_secs(&combined);
    assert!(
        (combined_end - 2.0).abs() < 0.08,
        "combined project should flush full ~2.0s duration, got {combined_end:.3}s"
    );

    // Check across the clip-0/clip-1 seam [0.6, 1.6) s: 30 Hz wind remains attenuated > 15 dB
    // (proving no raw uncleaned lead packets were spliced at the seam).
    let pcm = decode_mono_48k(&combined);
    assert!(pcm.len() >= 86_400);
    let seam_window = &pcm[28_800..76_800]; // 1.0 s spanning the 1.0 s seam
    let seam_30 = tone_amplitude_at_hz(seam_window, 48_000.0, 30.0);
    let seam_1k = tone_amplitude_at_hz(seam_window, 48_000.0, 1_000.0);
    assert!(
        dbfs(seam_30 / seam_1k) < -15.0,
        "combined seam leaked uncleaned 30 Hz audio (30Hz/1kHz={:.2} dB)",
        dbfs(seam_30 / seam_1k)
    );
}

#[test]
fn audio_cleanup_custom_channel_order_mov_preserves_stereo_without_uaf() {
    use ffmpeg_next::ffi;

    let dir = tempfile::tempdir().unwrap();
    let raw_mov = dir.path().join("raw_stereo.mov");
    let input = dir.path().join("custom_rl_order.mov");
    // Channel 0 = 1000 Hz, Channel 1 = 440 Hz; remux with explicit `AV_CHANNEL_ORDER_CUSTOM`
    // (`[FR, FL]`) so MOV writes a `chan` atom with heap-allocated `AVChannelLayout.u.map`.
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=1.5",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.4*sin(2*PI*1000*t)|0.4*sin(2*PI*440*t):s=48000:d=1.5",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(&raw_mov)
        .output()
        .expect("ffmpeg stereo mov fixture");
    assert!(
        out.status.success(),
        "stereo mov fixture failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    {
        let mut ictx = ffmpeg_next::format::input(&raw_mov).unwrap();
        let mut octx = ffmpeg_next::format::output_as(&input, "mov").unwrap();
        let mut in_to_out = vec![0usize; ictx.nb_streams() as usize];
        let mut in_tbs = vec![ffmpeg_next::Rational(1, 1); ictx.nb_streams() as usize];
        for ist in ictx.streams() {
            let idx = ist.index();
            in_tbs[idx] = ist.time_base();
            let mut ost = octx
                .add_stream(ffmpeg_next::encoder::find(ffmpeg_next::codec::Id::None))
                .unwrap();
            ost.set_parameters(ist.parameters());
            // SAFETY: newly added stream owns writable `AVCodecParameters` until `write_header`.
            unsafe {
                let par = ost.parameters().as_mut_ptr();
                (*par).codec_tag = 0;
                if ist.parameters().medium() == ffmpeg_next::media::Type::Audio {
                    ffi::av_channel_layout_uninit(&mut (*par).ch_layout);
                    assert_eq!(
                        ffi::av_channel_layout_from_string(
                            &mut (*par).ch_layout,
                            c"FR@R+FL@L".as_ptr(),
                        ),
                        0
                    );
                }
            }
            in_to_out[idx] = ost.index();
        }
        octx.write_header().unwrap();
        let out_tbs: Vec<_> = octx.streams().map(|s| s.time_base()).collect();
        for (stream, mut pkt) in ictx.packets() {
            let idx = stream.index();
            let oidx = in_to_out[idx];
            pkt.rescale_ts(in_tbs[idx], out_tbs[oidx]);
            pkt.set_position(-1);
            pkt.set_stream(oidx);
            pkt.write_interleaved(&mut octx).unwrap();
        }
        octx.write_trailer().unwrap();
    }

    // Check whether the linked FFmpeg MOV muxer preserved `AV_CHANNEL_ORDER_CUSTOM`
    // (FFmpeg 7+/9.0.2 writes custom `chan` descriptions; FFmpeg 6.1 normalizes to native stereo).
    let mov_preserved_custom_order = {
        let ictx = ffmpeg_next::format::input(&input).unwrap();
        let astream = ictx
            .streams()
            .best(ffmpeg_next::media::Type::Audio)
            .expect("custom mov audio");
        // SAFETY: `astream` has valid `AVCodecParameters`.
        let order = unsafe { (*astream.parameters().as_ptr()).ch_layout.order };
        order == ffi::AVChannelOrder::AV_CHANNEL_ORDER_CUSTOM
    };

    let cleaned = dir.path().join("cleaned_rl.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input).into(),
        cal_with_offset(0).into(),
        &cleaned,
        StitchConfig {
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();

    // Decode as interleaved stereo F32 at 48 kHz and verify standard L/R order.
    let dec = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&cleaned)
        .args(["-vn", "-ac", "2", "-ar", "48000", "-f", "f32le", "pipe:1"])
        .output()
        .expect("decode stereo cleaned output");
    assert!(
        dec.status.success(),
        "decode stereo failed: {}",
        String::from_utf8_lossy(&dec.stderr)
    );
    let interleaved: Vec<f32> = dec
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let left: Vec<f32> = interleaved.iter().step_by(2).copied().collect();
    let right: Vec<f32> = interleaved.iter().skip(1).step_by(2).copied().collect();
    assert!(left.len() >= 48_000 && right.len() >= 48_000);
    let l_mid = &left[12_000..48_000];
    let r_mid = &right[12_000..48_000];
    if mov_preserved_custom_order {
        assert!(
            tone_amplitude_at_hz(l_mid, 48_000.0, 440.0)
                > tone_amplitude_at_hz(l_mid, 48_000.0, 1_000.0) * 5.0,
            "Left channel should carry remapped FL 440 Hz tone"
        );
        assert!(
            tone_amplitude_at_hz(r_mid, 48_000.0, 1_000.0)
                > tone_amplitude_at_hz(r_mid, 48_000.0, 440.0) * 5.0,
            "Right channel should carry remapped FR 1000 Hz tone"
        );
    } else {
        assert!(
            tone_amplitude_at_hz(l_mid, 48_000.0, 1_000.0) > 0.1
                && tone_amplitude_at_hz(r_mid, 48_000.0, 440.0) > 0.1,
            "Native-order stereo fallback should preserve both channel tones"
        );
    }
}

#[test]
fn audio_cleanup_adjacent_clips_trim_exact_boundaries_without_bleed_or_loss() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("boundary_burst_16k_aac.mp4");
    // 16 kHz AAC has 64 ms frames, so frame 15 spans [0.960s, 1.024s). Place a 20 ms 1 kHz
    // burst strictly inside Clip 2 at [1.000s, 1.020s): Clip 1 [0.0, 1.0) must stay silent
    // and Clip 2 [1.0, 2.0) must retain the burst at its start.
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=2",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=if(between(t\\,1.000\\,1.020)\\,0.6*sin(2*PI*1000*t)\\,0):s=16000:d=2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
        ])
        .arg(&input)
        .output()
        .expect("ffmpeg boundary burst fixture");
    assert!(
        out.status.success(),
        "boundary burst fixture failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let clip1 = dir.path().join("clip1.mp4");
    let clip2 = dir.path().join("clip2.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input.clone()).into(),
        cal_with_offset(0).into(),
        &clip1,
        StitchConfig {
            window: ProcessingWindow::from_bounds(Some(0.0), Some(1.0)).unwrap(),
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    run_stitch_job(
        SourceSpec::stereo_files(input.clone(), input).into(),
        cal_with_offset(0).into(),
        &clip2,
        StitchConfig {
            window: ProcessingWindow::from_bounds(Some(1.0), Some(2.0)).unwrap(),
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();

    let pcm1 = decode_mono_48k(&clip1);
    let pcm2 = decode_mono_48k(&clip2);
    let peak1 = pcm1.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let peak2_head = pcm2[..4_800.min(pcm2.len())]
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        peak1 < 0.02,
        "Clip 1 [0, 1.0) bled tone from [1.000s, 1.020s) (peak1={peak1:.4})"
    );
    assert!(
        peak2_head > 0.2,
        "Clip 2 [1.0, 2.0) lost burst at [1.000s, 1.020s) (peak2_head={peak2_head:.4})"
    );
}

#[test]
fn audio_cleanup_preserves_opening_priming_combined_fmp4_delay_and_flushes_silent_chapters() {
    use reco_io::project::run::{
        ProjectExportMode, ProjectRunHooks, ProjectRunOptions, run_project_job,
    };
    use reco_io::project::{Period, PeriodAudio, PeriodSource, Project, ProjectSelection};

    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("cal.json");
    cal_with_offset(0).to_file(&cal_path).unwrap();

    // 1. 16 kHz AAC (64 ms priming packet) with 12 ms opening 1 kHz burst: opening burst survives.
    let burst_16k = dir.path().join("opening_burst_16k.mp4");
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=1",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=if(lt(t\\,0.012)\\,0.6*sin(2*PI*1000*t)\\,0):s=16000:d=1",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
        ])
        .arg(&burst_16k)
        .output()
        .expect("16k opening burst fixture");
    assert!(out.status.success());

    let cleaned_16k = dir.path().join("cleaned_16k.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(burst_16k.clone(), burst_16k.clone()).into(),
        cal_with_offset(0).into(),
        &cleaned_16k,
        StitchConfig {
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let pcm_16k = decode_mono_48k(&cleaned_16k);
    let peak_16k = pcm_16k[..2_400.min(pcm_16k.len())]
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        peak_16k > 0.2,
        "16 kHz AAC opening 12 ms burst was lost when priming packet was dropped (peak={peak_16k:.4})"
    );

    // 2. 48 kHz AAC 12 ms opening burst + ManualMs(500) + cleanup: opening burst survives at 500 ms.
    let burst_48k = dir.path().join("opening_burst_48k.mp4");
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=1.5",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=if(lt(t\\,0.012)\\,0.6*sin(2*PI*1000*t)\\,0):s=48000:d=1.5",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
        ])
        .arg(&burst_48k)
        .output()
        .expect("48k opening burst fixture");
    assert!(out.status.success());

    let delayed_48k = dir.path().join("delayed_48k.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(burst_48k.clone(), burst_48k).into(),
        cal_with_offset(0).into(),
        &delayed_48k,
        StitchConfig {
            audio_delay: AudioDelaySync::ManualMs(500.0),
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let pcm_delayed = decode_mono_48k(&delayed_48k);
    let peak_delayed = pcm_delayed.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        peak_delayed > 0.2,
        "48 kHz AAC opening 12 ms burst with +500 ms delay was lost (peak={peak_delayed:.4})"
    );

    // 3. Combined fMP4 + cleanup + ManualMs(500) preserves 500 ms leading silence.
    let tone_2s = dir.path().join("tone_2s.mp4");
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=2",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(2*PI*440*t):s=48000:d=2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
        ])
        .arg(&tone_2s)
        .output()
        .expect("tone_2s fixture");
    assert!(out.status.success());

    let combined_fmp4 = dir.path().join("combined_cleaned_fmp4.mp4");
    let project = Project {
        schema_version: reco_io::project::PROJECT_SCHEMA_VERSION,
        title: None,
        calibration: Some("cal.json".into()),
        periods: vec![Period {
            id: "p1".into(),
            label: None,
            group: None,
            source: PeriodSource::Cameras {
                cameras: vec![vec!["tone_2s.mp4".into()], vec!["tone_2s.mp4".into()]],
            },
            calibration: None,
            sync: None,
            audio: Some(PeriodAudio::Camera { index: 0 }),
            clips: Vec::new(),
        }],
    };
    run_project_job(
        &project,
        dir.path(),
        ProjectRunOptions {
            selection: ProjectSelection::All,
            export: ProjectExportMode::Combined {
                output: combined_fmp4.clone(),
            },
            default_calibration: None,
            audio_override: None,
            stitch_config: StitchConfig {
                container: Some(Container::Mp4Fragmented),
                audio_delay: AudioDelaySync::ManualMs(500.0),
                audio_cleanup: AudioCleanupConfig::wind_default(),
                ..base_config(AudioMode::CopyFrom(0))
            },
        },
        ProjectRunHooks {
            make_stitch_hooks: Some(Box::new(|_, _| unconstrained_hooks())),
            ..Default::default()
        },
        &Arc::default(),
    )
    .unwrap();
    let fmp4_pcm = decode_mono_48k(&combined_fmp4);
    assert!(fmp4_pcm.len() >= 48_000);
    let fmp4_lead_peak = fmp4_pcm[..19_200]
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    let fmp4_body_peak = fmp4_pcm[28_800..48_000]
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    assert_eq!(
        fmp4_lead_peak, 0.0,
        "combined fMP4 + cleanup leaked audio during 500 ms delay (peak={fmp4_lead_peak})"
    );
    assert!(
        fmp4_body_peak > 0.2,
        "combined fMP4 + cleanup missing delayed audio (peak={fmp4_body_peak})"
    );

    // 4. Three-chapter chain (AAC tone -> video-only -> AAC silence): decoder flushes across the
    // silent chapter so zero tone leaks at t = 2.0 s.
    let ch1_tone = dir.path().join("ch1_tone.mp4");
    let ch2_silent_vid = dir.path().join("ch2_video_only.mp4");
    let ch3_silence = dir.path().join("ch3_silence.mp4");
    for (path, audio_expr) in [
        (&ch1_tone, Some("0.5*sin(2*PI*1000*t)")),
        (&ch2_silent_vid, None),
        (&ch3_silence, Some("0")),
    ] {
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=1",
        ]);
        if let Some(expr) = audio_expr {
            cmd.args(["-f", "lavfi", "-i", &format!("aevalsrc={expr}:s=48000:d=1")])
                .args(["-c:a", "aac", "-b:a", "96k"]);
        } else {
            cmd.arg("-an");
        }
        cmd.args(["-c:v", "libx264", "-preset", "ultrafast"])
            .arg(path);
        assert!(cmd.output().unwrap().status.success());
    }
    let chained_out = dir.path().join("chained_silent_gap.mp4");
    let chain = vec![ch1_tone, ch2_silent_vid.clone(), ch3_silence];
    let chain_input = reco_io::source::FileInput::from_segments(chain).unwrap();
    run_stitch_job(
        SourceSpec::Files {
            inputs: vec![chain_input.clone(), chain_input],
            sync: Default::default(),
        }
        .into(),
        cal_with_offset(0).into(),
        &chained_out,
        StitchConfig {
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let async_dec = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&chained_out)
        .args([
            "-vn",
            "-af",
            "aresample=async=1:first_pts=0",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .output()
        .expect("decode async chained audio");
    assert!(async_dec.status.success());
    let async_pcm: Vec<f32> = async_dec
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert!(async_pcm.len() >= 120_000);
    let ch3_peak = async_pcm[96_000..120_000]
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        ch3_peak < 0.01,
        "chapter 1 tone bled across silent chapter into chapter 3 at t=2.0s (peak={ch3_peak:.4})"
    );

    // 5. Unbounded 1.0 s video with 1.2 s 16 kHz PCM (tone starting at 1.000 s): zero overrun
    // both standalone and when followed by a video-only chapter.
    let overrun_src = dir.path().join("overrun_16k_pcm.mkv");
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=1",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=if(gte(t\\,1.000)\\,0.6*sin(2*PI*1000*t)\\,0):s=16000:d=1.2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(&overrun_src)
        .output()
        .expect("overrun 16k pcm fixture");
    assert!(out.status.success());

    let unbounded_out = dir.path().join("unbounded_capped.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(overrun_src.clone(), overrun_src.clone()).into(),
        cal_with_offset(0).into(),
        &unbounded_out,
        StitchConfig {
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let unbounded_pcm = decode_mono_48k(&unbounded_out);
    let unbounded_peak = unbounded_pcm.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let after_1s_peak = if unbounded_pcm.len() > 48_000 {
        unbounded_pcm[48_000..]
            .iter()
            .fold(0.0f32, |m, &s| m.max(s.abs()))
    } else {
        0.0
    };
    assert!(
        unbounded_peak < 0.04 && after_1s_peak < 0.01,
        "unbounded 1.0s video retained tone starting at 1.000s (peak={unbounded_peak:.4}, after_1s={after_1s_peak:.4})"
    );

    let chained_overrun_out = dir.path().join("chained_overrun_capped.mp4");
    let overrun_chain = vec![overrun_src, ch2_silent_vid];
    let overrun_input = reco_io::source::FileInput::from_segments(overrun_chain).unwrap();
    run_stitch_job(
        SourceSpec::Files {
            inputs: vec![overrun_input.clone(), overrun_input],
            sync: Default::default(),
        }
        .into(),
        cal_with_offset(0).into(),
        &chained_overrun_out,
        StitchConfig {
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let chained_overrun_pcm = decode_mono_48k(&chained_overrun_out);
    let chained_overrun_peak = chained_overrun_pcm
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        chained_overrun_peak < 0.01,
        "chapter 1 PCM overrun bled into following video-only chapter (peak={chained_overrun_peak:.4})"
    );

    // 6. Trimmed export (--start-time 0.2 --audio-delay-ms 500) where delayed source origin
    // remains inside the export window (at 300 ms): 16 kHz AAC priming burst survives.
    let trimmed_delayed_16k = dir.path().join("trimmed_delayed_16k.mp4");
    run_stitch_job(
        SourceSpec::stereo_files(burst_16k.clone(), burst_16k).into(),
        cal_with_offset(0).into(),
        &trimmed_delayed_16k,
        StitchConfig {
            window: ProcessingWindow::from_bounds(Some(0.2), None).unwrap(),
            audio_delay: AudioDelaySync::ManualMs(500.0),
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let td_pcm = decode_mono_48k(&trimmed_delayed_16k);
    let td_peak = td_pcm.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        td_peak > 0.2,
        "trimmed +500 ms delayed 16 kHz AAC opening burst lost priming (peak={td_peak:.4})"
    );

    // 7. Contiguous PCM chapters (900 ms silent PCM + 12 ms opening burst in chapter 2):
    // partial AAC frame at chapter 1 end must not zero-pad over chapter 2's opening burst.
    let pcm_ch1 = dir.path().join("pcm_900ms_silent.mkv");
    let pcm_ch2 = dir.path().join("pcm_12ms_burst.mkv");
    assert!(
        Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=64x64:r=30:d=0.9",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc=0:s=48000:d=0.9",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "pcm_s16le",
            ])
            .arg(&pcm_ch1)
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=64x64:r=30:d=0.5",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc=if(lt(t\\,0.012)\\,0.6*sin(2*PI*1000*t)\\,0):s=48000:d=0.5",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "pcm_s16le",
            ])
            .arg(&pcm_ch2)
            .output()
            .unwrap()
            .status
            .success()
    );
    let contig_out = dir.path().join("contiguous_pcm_cleaned.mp4");
    let contig_input = reco_io::source::FileInput::from_segments(vec![pcm_ch1, pcm_ch2]).unwrap();
    run_stitch_job(
        SourceSpec::Files {
            inputs: vec![contig_input.clone(), contig_input],
            sync: Default::default(),
        }
        .into(),
        cal_with_offset(0).into(),
        &contig_out,
        StitchConfig {
            audio_cleanup: AudioCleanupConfig::wind_default(),
            ..base_config(AudioMode::CopyFrom(0))
        },
        unconstrained_hooks(),
        &Arc::default(),
    )
    .unwrap();
    let contig_pcm = decode_mono_48k(&contig_out);
    let contig_peak = contig_pcm.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        contig_peak > 0.2,
        "contiguous PCM chapter 2 opening 12 ms burst was dropped across seam (peak={contig_peak:.4})"
    );
}
