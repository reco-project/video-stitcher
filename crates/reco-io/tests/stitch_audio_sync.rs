//! File-job audio must follow the same source offset, processing window, and drift schedule as video.

#![cfg(feature = "ffmpeg")]

mod common;

use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use common::fixtures::stereo_calibration;
use reco_core::calibration::{Calibration, FrameSync};
use reco_io::ffmpeg::decoder::VideoDecoder;
use reco_io::output::{AudioDelaySync, AudioMode, AudioMuteControl, Container, Quality};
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
