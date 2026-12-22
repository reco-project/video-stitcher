//! Same-connection RTSP audio/video clock mapping and live audio muxing tests.

use super::*;
use crate::ffmpeg::encoder::{EncoderConfig, VideoEncoder};
use crate::output::AudioMode;
use ffmpeg_next::{self as ffmpeg, Rescale};
use reco_core::render::viewport::ViewportSize;
use reco_core::session::{Session, SinkOptions};
use reco_core::stitch::{CpuExecutor, Executor};

#[test]
fn late_video_and_common_clock_preserve_audio_phase() {
    let peer = Peer::delayed_video_with_audio(50, 6);
    let mut src = RtspSource::open_with_audio(
        vec![input(&peer)],
        config(),
        Arc::default(),
        Some(0),
        #[cfg(feature = "gpu")]
        None,
    )
    .unwrap();
    let first = src.next_frame().unwrap().unwrap();
    assert_eq!(first.pts_us, Some(0));
    assert!(first.capture.unwrap().times_us[0] + src.media_origin_us >= 600_000);
    let pkt = src
        .audio()
        .unwrap()
        .next_until(100_000)
        .unwrap()
        .expect("audio at video origin");
    assert!((0..=21_334).contains(&pkt.pts().unwrap()));

    for (origin, phase) in [(0, 250_000), (7_000_000, 125_000)] {
        let peer = Peer::with_audio(25, origin, phase);
        let mut opts = ffmpeg::Dictionary::new();
        for (k, v) in [
            ("rtsp_transport", "tcp"),
            ("allowed_media_types", "video+audio"),
            ("analyzeduration", "100000"),
            ("probesize", "1048576"),
            ("fpsprobesize", "0"),
        ] {
            opts.set(k, v);
        }
        let deadline = Instant::now() + Duration::from_secs(4);
        let mut ictx = ffmpeg::format::input_with_interrupt_and_dictionary(
            std::path::Path::new(&peer.url),
            move || Instant::now() >= deadline,
            opts,
        )
        .unwrap();
        let (mut audio, mut video) = (Vec::new(), Vec::new());
        while audio.len() < 25 || video.len() < 8 {
            let mut pkt = ffmpeg::Packet::empty();
            pkt.read(&mut ictx).unwrap();
            let s = ictx.stream(pkt.stream()).unwrap();
            let Some(t) = pkt.pts() else { continue };
            let us = t.rescale(s.time_base(), (1, 1_000_000));
            match s.parameters().medium() {
                ffmpeg::media::Type::Video => video.push(us),
                ffmpeg::media::Type::Audio => audio.push(us),
                _ => panic!("unexpected stream"),
            }
        }
        assert_eq!(audio[0], origin + phase);
        assert!(video[0].abs_diff(origin) <= 100_000);
        for (i, t) in audio.into_iter().enumerate() {
            let exp = origin + phase + (i as i64 * 1024).rescale((1, 48000), (1, 1_000_000));
            assert!(t.abs_diff(exp) <= 1);
        }
        assert!(video.windows(2).all(|p| p[1] - p[0] == 100_000));
    }
}

#[test]
fn selected_live_audio_survives_startup_trim_offsets_lookahead_and_job_modes() {
    for (camera, delay_ms, depth) in [(0, 0, 0), (1, 700, 3)] {
        let phase = 125_000;
        let peers = [
            Peer::with_audio(40, 0, phase),
            Peer::with_audio(40, 7_000_000, phase),
        ];
        let mut inputs: Vec<_> = peers.iter().map(input).collect();
        inputs[1].timestamp_offset_us = -7_000_000;
        let stop = Arc::new(AtomicBool::new(false));
        let mut src = RtspSource::open_with_audio(
            inputs,
            config(),
            stop.clone(),
            Some(camera),
            #[cfg(feature = "gpu")]
            None,
        )
        .unwrap();
        let audio = src.audio().expect("AAC track");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("live-audio.mp4");
        let encoder = VideoEncoder::open_rendered_with_audio(
            &path,
            64,
            32,
            (10, 1),
            &EncoderConfig {
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                ..Default::default()
            },
            Some(audio),
            Default::default(),
        )
        .unwrap();
        let exec = CpuExecutor::new(
            pipeline::calibration(),
            ViewportSize {
                width: 64,
                height: 32,
            },
            vec![(64, 32); 2],
            false,
        )
        .unwrap();
        let mut session = Session::with_executor(Executor::Cpu(Box::new(exec)));
        session.set_constrained_look(false);
        session.set_lookahead(depth, 1024 * 1024);
        session
            .add_sink(Box::new(encoder), SinkOptions::threaded(2))
            .unwrap();
        std::thread::sleep(Duration::from_millis(delay_ms));
        session.run(&mut src, 12, &stop, None).unwrap();
        session.finish().unwrap();
        let origin = src.media_origin_us + src.playout.output_origin_us().unwrap();
        if delay_ms > 0 {
            assert!(origin >= 700_000);
        }
        drop(src);
        let mut out = ffmpeg::format::input(&path).unwrap();
        let a = out.streams().best(ffmpeg::media::Type::Audio).unwrap();
        assert_eq!(a.parameters().id(), ffmpeg::codec::Id::AAC);
        let (idx, tb) = (a.index(), a.time_base());
        let times: Vec<_> = out
            .packets()
            .filter(|(_, p)| p.stream() == idx)
            .map(|(_, p)| p.pts().unwrap().rescale(tb, (1, 1_000_000)))
            .collect();
        assert!(times.len() >= 40 && times.last().unwrap() <= &1_201_000);
        let first_idx = (u128::try_from((origin - phase).max(0)).unwrap() * 48000)
            .div_ceil(1_024_000_000) as i64;
        for (i, &t) in times.iter().enumerate() {
            let exp = phase + (first_idx + i as i64) * 1_024_000_000 / 48000 - origin;
            assert!(t.abs_diff(exp) <= 50, "audio {t} != {exp}");
        }
    }

    for mode in [AudioMode::CopyFrom(1), AudioMode::Disabled] {
        let expect_audio = matches!(mode, AudioMode::CopyFrom(_));
        let peers = [
            Peer::video(30, None),
            Peer::with_audio(30, 7_000_000, 125_000),
        ];
        let mut inputs: Vec<_> = peers.iter().map(input).collect();
        inputs[1].timestamp_offset_us = -7_000_000;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("job.mp4");
        let res = crate::run_stitch_job(
            crate::SourceSpec::rtsp(inputs, config()).unwrap().into(),
            pipeline::calibration().into(),
            &path,
            crate::StitchConfig {
                audio: Some(mode),
                cpu_stitch: true,
                geometry: crate::OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                encoder_name: Some("libx264".into()),
                lookahead_secs: 0.3,
                lookahead_memory_bytes: Some(1024 * 1024),
                max_frames: Some(12),
                ..Default::default()
            },
            crate::StitchHooks {
                on_session: Some(Box::new(|s, _| {
                    s.set_constrained_look(false);
                    Ok(())
                })),
                ..Default::default()
            },
            &Arc::default(),
        )
        .unwrap();
        assert_eq!(res.frames_processed, 12);
        let mut out = ffmpeg::format::input(&path).unwrap();
        let audio = out
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .map(|s| s.index());
        assert_eq!(audio.is_some(), expect_audio);
        if let Some(idx) = audio {
            assert!(out.packets().filter(|(_, p)| p.stream() == idx).count() >= 40);
        }
    }
}

#[test]
fn live_rtsp_audio_applies_manual_delay_and_preserves_monotonic_timestamps() {
    use crate::output::AudioDelaySync;

    for delay_ms in [250.0, -250.0] {
        let phase = 125_000;
        let peers = [Peer::with_audio(30, 0, phase), Peer::video(30, None)];
        let inputs: Vec<_> = peers.iter().map(input).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(format!("live-delay-{delay_ms}.mp4"));
        let res = crate::run_stitch_job(
            crate::SourceSpec::rtsp(inputs, config()).unwrap().into(),
            pipeline::calibration().into(),
            &path,
            crate::StitchConfig {
                audio: Some(AudioMode::CopyFrom(0)),
                audio_delay: AudioDelaySync::ManualMs(delay_ms),
                cpu_stitch: true,
                geometry: crate::OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                lookahead_secs: 0.3,
                lookahead_memory_bytes: Some(1024 * 1024),
                max_frames: Some(15),
                ..Default::default()
            },
            crate::StitchHooks {
                on_session: Some(Box::new(|s, _| {
                    s.set_constrained_look(false);
                    Ok(())
                })),
                ..Default::default()
            },
            &Arc::default(),
        )
        .unwrap();
        assert_eq!(res.frames_processed, 15);

        let mut out = ffmpeg::format::input(&path).unwrap();
        let a = out.streams().best(ffmpeg::media::Type::Audio).unwrap();
        let (idx, tb) = (a.index(), a.time_base());
        let times: Vec<i64> = out
            .packets()
            .filter(|(_, p)| p.stream() == idx)
            .map(|(_, p)| p.pts().unwrap().rescale(tb, (1, 1_000_000)))
            .collect();
        assert!(
            times.len() >= 25,
            "delay_ms={delay_ms}: got {} packets",
            times.len()
        );
        assert!(
            times.windows(2).all(|w| w[1] > w[0]),
            "live audio PTS must stay strictly monotonic for delay_ms={delay_ms}"
        );
        if delay_ms > 0.0 {
            assert!(
                times[0] >= 250_000,
                "positive delay must shift first audio packet >= 250ms, got {}us",
                times[0]
            );
        } else {
            assert!(
                (0..=30_000).contains(&times[0]),
                "negative delay must clip pre-zero packets and start near 0, got {}us",
                times[0]
            );
        }
    }
}
