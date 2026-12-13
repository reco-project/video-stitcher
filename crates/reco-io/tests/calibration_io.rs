//! Integration tests for calibration I/O helpers.
//!
//! Self-contained fixtures exercise exact image selection. Ignored checks additionally require the local test footage collection.

#![cfg(feature = "ffmpeg")]

use std::path::Path;

use reco_io::ffmpeg::calibration_io;

fn fixture() -> std::path::PathBuf {
    std::env::var_os("RECO_TEST_VIDEO")
        .expect("set RECO_TEST_VIDEO to a video with audio")
        .into()
}

#[test]
#[ignore]
fn probe_video_returns_valid_metadata() {
    reco_io::init();

    let probe = calibration_io::probe_video(&fixture()).unwrap();

    assert!(probe.width > 0);
    assert!(probe.height > 0);
    assert!(probe.fps > 0.0, "fps: {}", probe.fps);
    assert!(
        probe.total_frames > 100,
        "total_frames: {}",
        probe.total_frames
    );
}

#[test]
#[ignore]
fn extract_frames_returns_correct_dimensions() {
    reco_io::init();

    let indices = vec![30, 60, 90];
    let frames = calibration_io::extract_frames(&fixture(), &indices).unwrap();

    assert_eq!(frames.len(), 3);
    for frame in &frames {
        assert!(frame.width > 0);
        assert!(frame.height > 0);
        // Y plane: width * height bytes
        assert_eq!(frame.y.len(), (frame.width * frame.height) as usize);
        // U plane: (width/2) * (height/2) bytes
        assert_eq!(frame.u.len(), (frame.width / 2 * frame.height / 2) as usize);
    }
}

#[test]
#[ignore]
fn extract_audio_returns_samples() {
    let window = calibration_io::extract_audio_window(&fixture(), 0.0, 60.0, 44100).unwrap();

    // 60 seconds at 44100 Hz = 2_646_000 samples max
    assert!(!window.samples.is_empty());
    assert!(
        window.samples.len() > 44100,
        "too few samples: {}",
        window.samples.len()
    );
}

#[test]
fn probe_nonexistent_file_returns_error() {
    reco_io::init();
    let result = calibration_io::probe_video(Path::new("/nonexistent/video.mp4"));
    assert!(result.is_err());
}

#[test]
fn extract_frames_nonexistent_file_returns_error() {
    reco_io::init();
    let result = calibration_io::extract_frames(Path::new("/nonexistent/video.mp4"), &[0]);
    assert!(result.is_err());
}

fn numbered_clip(path: &Path, times: &[Option<i64>]) {
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat};
    use reco_io::adapters::FfmpegFileEncoder;
    use reco_io::ffmpeg::encoder::EncoderConfig;

    let config = EncoderConfig {
        encoder_name: Some("libx264".into()),
        ..Default::default()
    };
    let mut encoder = FfmpegFileEncoder::new(path, 64, 64, (30, 1), &config).unwrap();
    let mut pixels = vec![128; 64 * 64 * 3 / 2];
    for (index, &pts_us) in times.iter().enumerate() {
        pixels[..64 * 64].fill(40 + index as u8 * 40);
        encoder
            .consume(OutputFrame {
                data: &pixels,
                width: 64,
                height: 64,
                format: PixelFormat::Nv12,
                pts_us,
            })
            .unwrap();
    }
    encoder.finish().unwrap();
}

#[test]
fn extraction_preserves_requested_order_duplicates_and_image_time() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("numbered.mp4");
    numbered_clip(&path, &[None; 3]);
    let indices = [2, 0, 1, 2];
    let frames = calibration_io::extract_frames(&path, &indices).unwrap();
    assert_eq!(frames.len(), indices.len());
    for (frame, index) in frames.iter().zip(indices) {
        assert!(
            (frame.timestamp_us - (index as f64 / 30.0 * 1_000_000.0).round() as i64).abs() <= 1
        );
        assert!(frame.y[32 * 64 + 32].abs_diff(40 + index as u8 * 40) <= 2);
    }
}

#[test]
fn extraction_does_not_substitute_or_skip_unavailable_frames() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("short.mp4");
    numbered_clip(&path, &[None; 3]);
    for indices in [&[3][..], &[0, 10, 2][..], &[u64::MAX][..]] {
        assert!(
            calibration_io::extract_frames(&path, indices).is_err(),
            "accepted {indices:?}"
        );
    }
    assert!(matches!(
        calibration_io::extract_frames(&path, &[0, 3, 1]),
        Err(calibration_io::CalibrationIoError::FrameUnavailable(3))
    ));
}

#[test]
fn extraction_does_not_substitute_a_later_image_across_a_timestamp_gap() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("gap.mp4");
    numbered_clip(&path, &[Some(0), Some(33_333), Some(200_000)]);
    assert!(matches!(
        calibration_io::extract_frames(&path, &[1]),
        Err(calibration_io::CalibrationIoError::FrameUnavailable(1))
    ));
}

/// Mux a minimal MKV containing a video stream starting at `video_start_ms` and a
/// PCM S16LE mono audio stream starting at `audio_start_ms`, purely in-process via `ffmpeg_next`.
fn write_av_mkv_with_start_pts(
    path: &Path,
    video_start_ms: i64,
    audio_start_ms: i64,
    duration_secs: usize,
) {
    use ffmpeg_next as ffmpeg;

    reco_io::init();
    let mut octx = ffmpeg::format::output(path).unwrap();

    let global_header = octx
        .format()
        .flags()
        .contains(ffmpeg::format::Flags::GLOBAL_HEADER);

    // Video stream: libx264 64x64 @ 30fps
    let v_codec = ffmpeg::encoder::find_by_name("libx264")
        .or_else(|| ffmpeg::encoder::find(ffmpeg::codec::Id::H264))
        .expect("H264 encoder");
    let mut v_stream = octx.add_stream(v_codec).unwrap();
    v_stream.set_time_base((1, 1000));
    let mut v_enc = ffmpeg::codec::context::Context::new_with_codec(v_codec)
        .encoder()
        .video()
        .unwrap();
    v_enc.set_width(64);
    v_enc.set_height(64);
    v_enc.set_format(ffmpeg::format::Pixel::YUV420P);
    v_enc.set_time_base((1, 30));
    v_enc.set_frame_rate(Some((30, 1)));
    if global_header {
        v_enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
    }
    let mut v_enc = v_enc.open_as(v_codec).unwrap();
    v_stream.set_parameters(&v_enc);
    let v_idx = v_stream.index();

    // Audio stream: pcm_s16le 16 kHz mono
    let a_codec = ffmpeg::encoder::find(ffmpeg::codec::Id::PCM_S16LE).expect("PCM_S16LE encoder");
    let mut a_stream = octx.add_stream(a_codec).unwrap();
    a_stream.set_time_base((1, 16000));
    let mut a_enc = ffmpeg::codec::context::Context::new_with_codec(a_codec)
        .encoder()
        .audio()
        .unwrap();
    a_enc.set_rate(16000);
    a_enc.set_channel_layout(ffmpeg::ChannelLayout::MONO);
    a_enc.set_format(ffmpeg::format::Sample::I16(
        ffmpeg::format::sample::Type::Packed,
    ));
    a_enc.set_time_base((1, 16000));
    if global_header {
        a_enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
    }
    let mut a_enc = a_enc.open_as(a_codec).unwrap();
    a_stream.set_parameters(&a_enc);
    let a_idx = a_stream.index();

    octx.write_header().unwrap();
    let v_tb = octx.stream(v_idx).unwrap().time_base();
    let a_tb = octx.stream(a_idx).unwrap().time_base();

    // Write video frames starting at `video_start_ms`.
    let total_v_frames = duration_secs * 30;
    for i in 0..total_v_frames {
        let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, 64, 64);
        frame.data_mut(0).fill(128);
        frame.data_mut(1).fill(128);
        frame.data_mut(2).fill(128);
        frame.set_pts(Some(i as i64));
        v_enc.send_frame(&frame).unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        while v_enc.receive_packet(&mut pkt).is_ok() {
            pkt.set_stream(v_idx);
            pkt.rescale_ts((1, 30), v_tb);
            let shift = (video_start_ms * i64::from(v_tb.1)) / (1000 * i64::from(v_tb.0));
            if let Some(p) = pkt.pts() {
                pkt.set_pts(Some(p + shift));
            }
            if let Some(d) = pkt.dts() {
                pkt.set_dts(Some(d + shift));
            }
            pkt.write_interleaved(&mut octx).unwrap();
        }
    }
    v_enc.send_eof().unwrap();
    let mut pkt = ffmpeg::Packet::empty();
    while v_enc.receive_packet(&mut pkt).is_ok() {
        pkt.set_stream(v_idx);
        pkt.rescale_ts((1, 30), v_tb);
        let shift = (video_start_ms * i64::from(v_tb.1)) / (1000 * i64::from(v_tb.0));
        if let Some(p) = pkt.pts() {
            pkt.set_pts(Some(p + shift));
        }
        if let Some(d) = pkt.dts() {
            pkt.set_dts(Some(d + shift));
        }
        pkt.write_interleaved(&mut octx).unwrap();
    }

    // Write deterministic PRNG audio chunks starting at `audio_start_ms`.
    let sr = 16_000usize;
    let chunk = 1600usize; // 100 ms
    let total_samples = duration_secs * sr;
    let mut seed = 12345_u32;
    let mut sent = 0usize;
    while sent < total_samples {
        let n = chunk.min(total_samples - sent);
        let mut frame = ffmpeg::frame::Audio::new(
            ffmpeg::format::Sample::I16(ffmpeg::format::sample::Type::Packed),
            n,
            ffmpeg::ChannelLayout::MONO,
        );
        frame.set_rate(sr as u32);
        frame.set_pts(Some(sent as i64));
        let plane = frame.plane_mut::<i16>(0);
        for slot in plane.iter_mut().take(n) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *slot = (seed >> 16) as i16;
        }
        a_enc.send_frame(&frame).unwrap();
        let mut apkt = ffmpeg::Packet::empty();
        while a_enc.receive_packet(&mut apkt).is_ok() {
            apkt.set_stream(a_idx);
            apkt.rescale_ts((1, sr as i32), a_tb);
            let shift = (audio_start_ms * i64::from(a_tb.1)) / (1000 * i64::from(a_tb.0));
            if let Some(p) = apkt.pts() {
                apkt.set_pts(Some(p + shift));
            }
            if let Some(d) = apkt.dts() {
                apkt.set_dts(Some(d + shift));
            }
            apkt.write_interleaved(&mut octx).unwrap();
        }
        sent += n;
    }
    a_enc.send_eof().unwrap();
    let mut apkt = ffmpeg::Packet::empty();
    while a_enc.receive_packet(&mut apkt).is_ok() {
        apkt.set_stream(a_idx);
        apkt.rescale_ts((1, sr as i32), a_tb);
        let shift = (audio_start_ms * i64::from(a_tb.1)) / (1000 * i64::from(a_tb.0));
        if let Some(p) = apkt.pts() {
            apkt.set_pts(Some(p + shift));
        }
        if let Some(d) = apkt.dts() {
            apkt.set_dts(Some(d + shift));
        }
        apkt.write_interleaved(&mut octx).unwrap();
    }

    octx.write_trailer().unwrap();
}

#[test]
fn extract_audio_window_preserves_nonzero_audio_track_start_pts() {
    let dir = tempfile::tempdir().unwrap();
    let clip_zero = dir.path().join("zero_pts.mkv");
    let clip_delayed = dir.path().join("delayed_audio_500ms.mkv");

    write_av_mkv_with_start_pts(&clip_zero, 0, 0, 4);
    write_av_mkv_with_start_pts(&clip_delayed, 0, 500, 4);

    let win_zero = calibration_io::extract_audio_window(&clip_zero, 0.0, 4.0, 16_000).unwrap();
    let win_delayed =
        calibration_io::extract_audio_window(&clip_delayed, 0.0, 4.0, 16_000).unwrap();

    assert!(
        win_zero.start_secs.abs() < 1e-3,
        "expected ~0.0s start_secs, got {}",
        win_zero.start_secs
    );
    assert!(
        (win_delayed.start_secs - 0.5).abs() < 5e-3,
        "expected ~0.5s audio start_secs relative to video, got {}",
        win_delayed.start_secs
    );
    assert!(win_delayed.samples.len() >= 16_000 * 3);
}

/// Mux an MKV with a 64x64 30fps video stream and a PCM S16LE audio stream at configurable
/// `src_rate`, `stereo`, and an optional internal dropped packet range `[gap_start_ms, gap_end_ms)`.
fn write_av_mkv_custom_audio(
    path: &Path,
    src_rate: u32,
    stereo: bool,
    duration_secs: usize,
    drop_range_ms: Option<(usize, usize)>,
) {
    use ffmpeg_next as ffmpeg;

    reco_io::init();
    let mut octx = ffmpeg::format::output(path).unwrap();
    let global_header = octx
        .format()
        .flags()
        .contains(ffmpeg::format::Flags::GLOBAL_HEADER);

    // Video stream: libx264 64x64 @ 30fps
    let v_codec = ffmpeg::encoder::find_by_name("libx264")
        .or_else(|| ffmpeg::encoder::find(ffmpeg::codec::Id::H264))
        .expect("H264 encoder");
    let mut v_stream = octx.add_stream(v_codec).unwrap();
    v_stream.set_time_base((1, 1000));
    let mut v_enc = ffmpeg::codec::context::Context::new_with_codec(v_codec)
        .encoder()
        .video()
        .unwrap();
    v_enc.set_width(64);
    v_enc.set_height(64);
    v_enc.set_format(ffmpeg::format::Pixel::YUV420P);
    v_enc.set_time_base((1, 30));
    v_enc.set_frame_rate(Some((30, 1)));
    if global_header {
        v_enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
    }
    let mut v_enc = v_enc.open_as(v_codec).unwrap();
    v_stream.set_parameters(&v_enc);
    let v_idx = v_stream.index();

    // Audio stream: pcm_s16le
    let layout = if stereo {
        ffmpeg::ChannelLayout::STEREO
    } else {
        ffmpeg::ChannelLayout::MONO
    };
    let channels = if stereo { 2usize } else { 1usize };
    let a_codec = ffmpeg::encoder::find(ffmpeg::codec::Id::PCM_S16LE).expect("PCM_S16LE encoder");
    let mut a_stream = octx.add_stream(a_codec).unwrap();
    a_stream.set_time_base((1, src_rate as i32));
    let mut a_enc = ffmpeg::codec::context::Context::new_with_codec(a_codec)
        .encoder()
        .audio()
        .unwrap();
    a_enc.set_rate(src_rate as i32);
    a_enc.set_channel_layout(layout);
    a_enc.set_format(ffmpeg::format::Sample::I16(
        ffmpeg::format::sample::Type::Packed,
    ));
    a_enc.set_time_base((1, src_rate as i32));
    if global_header {
        a_enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
    }
    let mut a_enc = a_enc.open_as(a_codec).unwrap();
    a_stream.set_parameters(&a_enc);
    let a_idx = a_stream.index();

    octx.write_header().unwrap();
    let v_tb = octx.stream(v_idx).unwrap().time_base();
    let a_tb = octx.stream(a_idx).unwrap().time_base();

    let total_v_frames = duration_secs * 30;
    for i in 0..total_v_frames {
        let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, 64, 64);
        frame.data_mut(0).fill(128);
        frame.data_mut(1).fill(128);
        frame.data_mut(2).fill(128);
        frame.set_pts(Some(i as i64));
        v_enc.send_frame(&frame).unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        while v_enc.receive_packet(&mut pkt).is_ok() {
            pkt.set_stream(v_idx);
            pkt.rescale_ts((1, 30), v_tb);
            pkt.write_interleaved(&mut octx).unwrap();
        }
    }
    v_enc.send_eof().unwrap();
    let mut pkt = ffmpeg::Packet::empty();
    while v_enc.receive_packet(&mut pkt).is_ok() {
        pkt.set_stream(v_idx);
        pkt.rescale_ts((1, 30), v_tb);
        pkt.write_interleaved(&mut octx).unwrap();
    }

    // Write 32 ms audio packets so a 512 ms gap is an exact 16-packet omission.
    let sr = src_rate as usize;
    let chunk = (sr * 32) / 1000;
    let total_samples = duration_secs * sr;
    let mut seed = 98765_u32;
    let mut sent = 0usize;
    while sent < total_samples {
        let n = chunk.min(total_samples - sent);
        let t_ms = (sent * 1000) / sr;
        let mut frame = ffmpeg::frame::Audio::new(
            ffmpeg::format::Sample::I16(ffmpeg::format::sample::Type::Packed),
            n,
            layout,
        );
        frame.set_rate(src_rate);
        frame.set_pts(Some(sent as i64));
        let plane = frame.plane_mut::<i16>(0);
        for s in 0..n {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let sample = (seed >> 16) as i16;
            for ch in 0..channels {
                plane[s * channels + ch] = sample;
            }
        }
        let drop_pkt = drop_range_ms.is_some_and(|(lo, hi)| t_ms >= lo && t_ms < hi);
        if !drop_pkt {
            a_enc.send_frame(&frame).unwrap();
            let mut apkt = ffmpeg::Packet::empty();
            while a_enc.receive_packet(&mut apkt).is_ok() {
                apkt.set_stream(a_idx);
                apkt.rescale_ts((1, src_rate as i32), a_tb);
                apkt.write_interleaved(&mut octx).unwrap();
            }
        }
        sent += n;
    }
    a_enc.send_eof().unwrap();
    let mut apkt = ffmpeg::Packet::empty();
    while a_enc.receive_packet(&mut apkt).is_ok() {
        apkt.set_stream(a_idx);
        apkt.rescale_ts((1, src_rate as i32), a_tb);
        apkt.write_interleaved(&mut octx).unwrap();
    }

    octx.write_trailer().unwrap();
}

#[test]
fn extract_audio_window_pads_internal_pts_gaps_with_silence() {
    let dir = tempfile::tempdir().unwrap();
    let clean = dir.path().join("clean_12s.mkv");
    let gapped = dir.path().join("gapped_512ms_12s.mkv");

    write_av_mkv_custom_audio(&clean, 16_000, false, 12, None);
    write_av_mkv_custom_audio(&gapped, 16_000, false, 12, Some((4000, 4512)));

    let win_clean = calibration_io::extract_audio_window(&clean, 0.0, 12.0, 16_000).unwrap();
    let win_gapped = calibration_io::extract_audio_window(&gapped, 0.0, 12.0, 16_000).unwrap();

    assert_eq!(win_clean.samples.len(), 12 * 16_000);
    assert_eq!(
        win_gapped.samples.len(),
        12 * 16_000,
        "gapped track must stay full 12s duration via silence padding"
    );
    // Inside the 512 ms dropped window [4.0s, 4.512s), padded samples must be silent (0).
    let gap_slice = &win_gapped.samples[(4 * 16_000 + 64)..(4 * 16_000 + 8192 - 64)];
    assert!(
        gap_slice.iter().all(|&s| s == 0),
        "internal PTS gap must be padded with zeros"
    );
    // Post-gap samples (from 5.0s onward) must stay sample-aligned with the clean track (zero shift).
    let post_start = 5 * 16_000;
    assert_eq!(
        &win_gapped.samples[post_start..post_start + 4096],
        &win_clean.samples[post_start..post_start + 4096],
        "post-gap samples shifted out of alignment with wall-clock PTS"
    );
}

#[test]
fn extract_audio_window_upsamples_8khz_and_drains_48khz_stereo_tail() {
    let dir = tempfile::tempdir().unwrap();
    let clip_8k = dir.path().join("mono_8khz_4s.mkv");
    let clip_48k = dir.path().join("stereo_48khz_4s.mkv");

    write_av_mkv_custom_audio(&clip_8k, 8_000, false, 4, None);
    write_av_mkv_custom_audio(&clip_48k, 48_000, true, 4, None);

    // 8 kHz mono -> 16 kHz mono upsampling must not fail with `Output changed` and must drain full 4s.
    let win_8k = calibration_io::extract_audio_window(&clip_8k, 0.0, 4.0, 16_000)
        .expect("8 kHz mono upsampling to 16 kHz must succeed");
    assert_eq!(
        win_8k.samples.len(),
        64_000,
        "expected full 64,000 upsampled samples for 4s @ 16 kHz"
    );

    // 48 kHz stereo -> 16 kHz mono downsampling must flush trailing FIR delay samples (64,000, not 63,984).
    let win_48k = calibration_io::extract_audio_window(&clip_48k, 0.0, 4.0, 16_000)
        .expect("48 kHz stereo downsampling to 16 kHz must succeed");
    assert_eq!(
        win_48k.samples.len(),
        64_000,
        "expected full 64,000 downsampled samples for 4s @ 16 kHz (no 16-sample tail loss)"
    );
}

#[test]
fn extract_luma_frames_downscales_preserving_aspect_and_timestamps() {
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat};
    use reco_io::adapters::FfmpegFileEncoder;
    use reco_io::ffmpeg::encoder::EncoderConfig;

    reco_io::init();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scaled_320x180.mp4");
    let (src_w, src_h) = (320u32, 180u32);
    let config = EncoderConfig {
        encoder_name: Some("libx264".into()),
        ..Default::default()
    };
    let mut encoder = FfmpegFileEncoder::new(&path, src_w, src_h, (30, 1), &config).unwrap();
    let mut pixels = vec![128u8; (src_w * src_h * 3 / 2) as usize];
    for idx in 0..5u8 {
        pixels[..(src_w * src_h) as usize].fill(35 + idx * 40);
        encoder
            .consume(OutputFrame {
                data: &pixels,
                width: src_w,
                height: src_h,
                format: PixelFormat::Nv12,
                pts_us: None,
            })
            .unwrap();
    }
    encoder.finish().unwrap();

    let indices = [0, 2, 4, 2];

    // Reject max_side < 64.
    assert!(matches!(
        calibration_io::extract_luma_frames(&path, &indices, 63, |_, _| {}),
        Err(calibration_io::CalibrationIoError::InvalidMaxSide(63))
    ));

    // Full-res reference via extract_frames.
    let full = calibration_io::extract_frames(&path, &indices).unwrap();

    // Unscaled path (max_side >= largest dimension) keeps exact dimensions and bytes.
    let mut unscaled_progress = Vec::new();
    let unscaled = calibration_io::extract_luma_frames(&path, &indices, src_w, |done, total| {
        unscaled_progress.push((done, total));
    })
    .unwrap();
    assert_eq!(unscaled_progress, vec![(1, 4), (2, 4), (3, 4), (4, 4)]);
    assert_eq!(unscaled.len(), full.len());
    for (u, f) in unscaled.iter().zip(&full) {
        assert_eq!(
            (u.width, u.height, u.timestamp_us),
            (f.width, f.height, f.timestamp_us)
        );
        assert_eq!(u.y, f.y);
    }

    // Downscaled path (max_side = 160) preserves 16:9 aspect (160x90), timestamps, duplicates, and luma.
    let mut scaled_progress = Vec::new();
    let scaled = calibration_io::extract_luma_frames(&path, &indices, 160, |done, total| {
        scaled_progress.push((done, total));
    })
    .unwrap();
    assert_eq!(scaled_progress, vec![(1, 4), (2, 4), (3, 4), (4, 4)]);
    assert_eq!(scaled.len(), full.len());
    for (s, f) in scaled.iter().zip(&full) {
        assert_eq!((s.width, s.height), (160, 90));
        assert_eq!(s.y.len(), 160 * 90);
        assert_eq!(s.timestamp_us, f.timestamp_us);
        let mean_s: f64 = s.y.iter().map(|&b| f64::from(b)).sum::<f64>() / s.y.len() as f64;
        let mean_f: f64 = f.y.iter().map(|&b| f64::from(b)).sum::<f64>() / f.y.len() as f64;
        assert!(
            (mean_s - mean_f).abs() < 2.0,
            "downscaled luma mean ({mean_s:.2}) drifted from full-res mean ({mean_f:.2})"
        );
    }
    assert_eq!(scaled[1].y, scaled[3].y);
}
