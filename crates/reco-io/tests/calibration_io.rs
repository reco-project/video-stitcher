//! Integration tests for calibration I/O frame, luma, and audio extraction helpers.

#![cfg(feature = "ffmpeg")]

mod common;

use std::path::Path;

use common::fixtures::{
    NonSeekableHttpStream, center_luma, expected_luma, mean, write_av_mkv, write_numbered_clip,
    write_video_fixture,
};
use ffmpeg_next as ffmpeg;
use reco_io::FileInput;
use reco_io::ffmpeg::calibration_io::{self, CalibrationIoError};
use reco_io::output::Container;

#[test]
fn nonexistent_files_return_errors() {
    reco_io::init();
    assert!(calibration_io::probe_video(&FileInput::single("/nonexistent/video.mp4")).is_err());
    assert!(calibration_io::extract_frames(Path::new("/nonexistent/video.mp4"), &[0]).is_err());
}

#[test]
fn extract_frames_preserves_order_duplicates_and_rejects_missing_or_gapped_indices() {
    let dir = tempfile::tempdir().unwrap();
    let numbered = dir.path().join("numbered.mp4");
    write_numbered_clip(
        &numbered,
        "libx264",
        Container::Mp4,
        64,
        64,
        3,
        10,
        0,
        false,
        None,
    );

    let indices = [2, 0, 1, 2];
    let frames = calibration_io::extract_frames(&numbered, &indices).unwrap();
    assert_eq!(frames.len(), indices.len());
    for (frame, idx) in frames.iter().zip(indices) {
        let expected_ts = (idx as f64 / 30.0 * 1_000_000.0).round() as i64;
        assert!((frame.timestamp_us - expected_ts).abs() <= 1);
        assert!(center_luma(&frame.y, 64, 64).abs_diff(expected_luma(idx as usize)) <= 2);
    }

    for bad in [&[3][..], &[0, 10, 2][..], &[u64::MAX][..]] {
        assert!(calibration_io::extract_frames(&numbered, bad).is_err());
    }
    assert!(matches!(
        calibration_io::extract_frames(&numbered, &[0, 3, 1]),
        Err(CalibrationIoError::FrameUnavailable(3))
    ));

    // Must not substitute a later frame across a timestamp gap.
    let gapped = dir.path().join("gap.mp4");
    write_numbered_clip(
        &gapped,
        "libx264",
        Container::Mp4,
        64,
        64,
        3,
        10,
        0,
        false,
        Some(&[Some(0), Some(33_333), Some(200_000)]),
    );
    assert!(matches!(
        calibration_io::extract_frames(&gapped, &[1]),
        Err(CalibrationIoError::FrameUnavailable(1))
    ));
}

#[test]
fn extract_audio_window_handles_nonzero_start_internal_gaps_and_resampling() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Nonzero audio start PTS relative to video.
    let (zero, delayed) = (dir.path().join("zero.mkv"), dir.path().join("delayed.mkv"));
    write_av_mkv(&zero, 4, 0, 0, 16_000, false, None);
    write_av_mkv(&delayed, 4, 0, 500, 16_000, false, None);
    let win_zero = calibration_io::extract_audio_window(&zero, 0.0, 4.0, 16_000).unwrap();
    let win_delayed = calibration_io::extract_audio_window(&delayed, 0.0, 4.0, 16_000).unwrap();
    assert!(win_zero.start_secs.abs() < 1e-3);
    assert!((win_delayed.start_secs - 0.5).abs() < 5e-3 && win_delayed.samples.len() >= 16_000 * 3);

    // 2. Internal PTS gap is padded with silence while keeping post-gap samples aligned.
    let (clean, gapped) = (dir.path().join("clean.mkv"), dir.path().join("gapped.mkv"));
    write_av_mkv(&clean, 12, 0, 0, 16_000, false, None);
    write_av_mkv(&gapped, 12, 0, 0, 16_000, false, Some((4000, 4512)));
    let w_clean = calibration_io::extract_audio_window(&clean, 0.0, 12.0, 16_000).unwrap();
    let w_gap = calibration_io::extract_audio_window(&gapped, 0.0, 12.0, 16_000).unwrap();
    assert_eq!(w_clean.samples.len(), 12 * 16_000);
    assert_eq!(w_gap.samples.len(), 12 * 16_000);
    assert!(
        w_gap.samples[(4 * 16_000 + 64)..(4 * 16_000 + 8192 - 64)]
            .iter()
            .all(|&s| s == 0)
    );
    let post = 5 * 16_000;
    assert_eq!(
        &w_gap.samples[post..post + 4096],
        &w_clean.samples[post..post + 4096]
    );

    // 3. 8 kHz mono upsampling and 48 kHz stereo downsampling drain full 4s (no tail loss).
    let (c8k, c48k) = (dir.path().join("8k.mkv"), dir.path().join("48k.mkv"));
    write_av_mkv(&c8k, 4, 0, 0, 8_000, false, None);
    write_av_mkv(&c48k, 4, 0, 0, 48_000, true, None);
    assert_eq!(
        calibration_io::extract_audio_window(&c8k, 0.0, 4.0, 16_000)
            .unwrap()
            .samples
            .len(),
        64_000
    );
    assert_eq!(
        calibration_io::extract_audio_window(&c48k, 0.0, 4.0, 16_000)
            .unwrap()
            .samples
            .len(),
        64_000
    );
}

#[test]
fn extract_luma_frames_downscales_preserving_aspect_and_timestamps() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scaled.mp4");
    write_numbered_clip(
        &path,
        "libx264",
        Container::Mp4,
        320,
        180,
        5,
        10,
        0,
        false,
        None,
    );

    let indices = [0, 2, 4, 2];
    assert!(matches!(
        calibration_io::extract_luma_frames(&path, &indices, 63, |_, _| {}),
        Err(CalibrationIoError::InvalidMaxSide(63))
    ));

    let full = calibration_io::extract_frames(&path, &indices).unwrap();

    // Unscaled (max_side >= largest dimension) keeps exact dimensions and bytes.
    let mut progress = Vec::new();
    let unscaled =
        calibration_io::extract_luma_frames(&path, &indices, 320, |d, t| progress.push((d, t)))
            .unwrap();
    assert_eq!(progress, vec![(1, 4), (2, 4), (3, 4), (4, 4)]);
    for (u, f) in unscaled.iter().zip(&full) {
        assert_eq!(
            (u.width, u.height, u.timestamp_us),
            (f.width, f.height, f.timestamp_us)
        );
        assert_eq!(u.y, f.y);
    }

    // Downscaled (max_side = 160) keeps 16:9 (160x90), timestamps, duplicates, and luma mean.
    progress.clear();
    let scaled =
        calibration_io::extract_luma_frames(&path, &indices, 160, |d, t| progress.push((d, t)))
            .unwrap();
    assert_eq!(progress, vec![(1, 4), (2, 4), (3, 4), (4, 4)]);
    for (s, f) in scaled.iter().zip(&full) {
        assert_eq!(
            (s.width, s.height, s.timestamp_us),
            (160, 90, f.timestamp_us)
        );
        assert!((mean(&s.y) - mean(&f.y)).abs() < 2.0);
    }
    assert_eq!(scaled[1].y, scaled[3].y);
}

fn write_pcm_av_mkv(
    path: &Path,
    video_frames: usize,
    audio_samples: Option<&[i16]>,
    audio_start_ms: i64,
    sample_rate: u32,
) {
    reco_io::init();
    let mut octx = ffmpeg::format::output(path).unwrap();
    let global_header = octx
        .format()
        .flags()
        .contains(ffmpeg::format::Flags::GLOBAL_HEADER);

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

    let mut a_state = audio_samples.map(|samples| {
        let a_codec = ffmpeg::encoder::find(ffmpeg::codec::Id::PCM_S16LE).expect("PCM_S16LE");
        let mut a_stream = octx.add_stream(a_codec).unwrap();
        a_stream.set_time_base((1, sample_rate as i32));
        let mut a_enc = ffmpeg::codec::context::Context::new_with_codec(a_codec)
            .encoder()
            .audio()
            .unwrap();
        a_enc.set_rate(sample_rate as i32);
        a_enc.set_channel_layout(ffmpeg::ChannelLayout::MONO);
        a_enc.set_format(ffmpeg::format::Sample::I16(
            ffmpeg::format::sample::Type::Packed,
        ));
        a_enc.set_time_base((1, sample_rate as i32));
        if global_header {
            a_enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
        }
        let a_enc = a_enc.open_as(a_codec).unwrap();
        a_stream.set_parameters(&a_enc);
        (a_stream.index(), a_enc, samples)
    });

    octx.write_header().unwrap();
    let v_tb = octx.stream(v_idx).unwrap().time_base();
    let a_tb = a_state
        .as_ref()
        .map(|(idx, _, _)| octx.stream(*idx).unwrap().time_base());

    let emit = |pkt: &mut ffmpeg::Packet,
                idx: usize,
                src_tb: (i32, i32),
                dst_tb: ffmpeg::Rational,
                shift_ms: i64,
                octx: &mut ffmpeg::format::context::Output| {
        pkt.set_stream(idx);
        pkt.rescale_ts(src_tb, dst_tb);
        let shift = (shift_ms * i64::from(dst_tb.1)) / (1000 * i64::from(dst_tb.0));
        if let Some(p) = pkt.pts() {
            pkt.set_pts(Some(p + shift));
        }
        if let Some(d) = pkt.dts() {
            pkt.set_dts(Some(d + shift));
        }
        pkt.write_interleaved(octx).unwrap();
    };

    for i in 0..video_frames {
        let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, 64, 64);
        frame.data_mut(0).fill(128);
        frame.data_mut(1).fill(128);
        frame.data_mut(2).fill(128);
        frame.set_pts(Some(i as i64));
        v_enc.send_frame(&frame).unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        while v_enc.receive_packet(&mut pkt).is_ok() {
            pkt.set_duration(1);
            emit(&mut pkt, v_idx, (1, 30), v_tb, 0, &mut octx);
        }
    }
    v_enc.send_eof().unwrap();
    let mut pkt = ffmpeg::Packet::empty();
    while v_enc.receive_packet(&mut pkt).is_ok() {
        pkt.set_duration(1);
        emit(&mut pkt, v_idx, (1, 30), v_tb, 0, &mut octx);
    }

    if let Some((a_idx, ref mut a_enc, samples)) = a_state {
        let a_tb = a_tb.unwrap();
        let chunk = (sample_rate as usize * 32) / 1000;
        let mut sent = 0usize;
        while sent < samples.len() {
            let n = chunk.min(samples.len() - sent);
            let mut frame = ffmpeg::frame::Audio::new(
                ffmpeg::format::Sample::I16(ffmpeg::format::sample::Type::Packed),
                n,
                ffmpeg::ChannelLayout::MONO,
            );
            frame.set_rate(sample_rate);
            frame.set_pts(Some(sent as i64));
            frame.plane_mut::<i16>(0)[..n].copy_from_slice(&samples[sent..sent + n]);
            a_enc.send_frame(&frame).unwrap();
            let mut apkt = ffmpeg::Packet::empty();
            while a_enc.receive_packet(&mut apkt).is_ok() {
                emit(
                    &mut apkt,
                    a_idx,
                    (1, sample_rate as i32),
                    a_tb,
                    audio_start_ms,
                    &mut octx,
                );
            }
            sent += n;
        }
        a_enc.send_eof().unwrap();
        let mut apkt = ffmpeg::Packet::empty();
        while a_enc.receive_packet(&mut apkt).is_ok() {
            emit(
                &mut apkt,
                a_idx,
                (1, sample_rate as i32),
                a_tb,
                audio_start_ms,
                &mut octx,
            );
        }
    }
    octx.write_trailer().unwrap();
}

#[test]
fn probe_video_validates_chained_segments_and_rejects_mismatches() {
    let dir = tempfile::tempdir().unwrap();
    let c0 = dir.path().join("c0.mp4");
    let c1 = dir.path().join("c1.mp4");
    let c2 = dir.path().join("c2.mp4");
    let diff_res = dir.path().join("diff_res.mp4");
    let diff_fps = dir.path().join("diff_fps.mp4");

    write_numbered_clip(
        &c0,
        "libx264",
        Container::Mp4,
        160,
        90,
        4,
        4,
        0,
        false,
        None,
    );
    write_numbered_clip(
        &c1,
        "libx264",
        Container::Mp4,
        160,
        90,
        6,
        4,
        4,
        false,
        None,
    );
    write_numbered_clip(
        &c2,
        "libx264",
        Container::Mp4,
        160,
        90,
        5,
        4,
        10,
        false,
        None,
    );
    write_numbered_clip(
        &diff_res,
        "libx264",
        Container::Mp4,
        128,
        90,
        4,
        4,
        0,
        false,
        None,
    );
    write_video_fixture(
        &diff_fps,
        "libx264",
        (160, 90),
        (60, 1),
        8,
        4,
        0,
        ffmpeg::color::Range::MPEG,
        &[],
        expected_luma,
        |i| i as i64,
    );

    let chain = FileInput::from_segments(vec![c0.clone(), c1, c2]).unwrap();
    let probe = calibration_io::probe_video(&chain).unwrap();
    assert_eq!((probe.width, probe.height), (160, 90));
    assert!((probe.fps - 30.0).abs() < 1e-6);
    assert_eq!(probe.total_frames, 15);
    assert_eq!(probe.segments.len(), 3);
    assert_eq!(
        probe
            .segments
            .iter()
            .map(|s| (s.start_frame, s.frames))
            .collect::<Vec<_>>(),
        vec![(0, 4), (4, 6), (10, 5)]
    );
    assert_eq!(probe.segment_for_frame(0), Some((0, 0)));
    assert_eq!(probe.segment_for_frame(3), Some((0, 3)));
    assert_eq!(probe.segment_for_frame(4), Some((1, 0)));
    assert_eq!(probe.segment_for_frame(9), Some((1, 5)));
    assert_eq!(probe.segment_for_frame(10), Some((2, 0)));
    assert_eq!(probe.segment_for_frame(14), Some((2, 4)));
    assert_eq!(probe.segment_for_frame(15), None);

    let bad_res = FileInput::from_segments(vec![c0.clone(), diff_res]).unwrap();
    assert!(matches!(
        calibration_io::probe_video(&bad_res),
        Err(CalibrationIoError::IncompatibleSegment { .. })
    ));

    let bad_fps = FileInput::from_segments(vec![c0, diff_fps]).unwrap();
    assert!(matches!(
        calibration_io::probe_video(&bad_fps),
        Err(CalibrationIoError::IncompatibleSegment { .. })
    ));
}

#[test]
fn extract_luma_frames_across_chapters_preserves_order_duplicates_timestamps_and_progress() {
    let dir = tempfile::tempdir().unwrap();
    let c0 = dir.path().join("ch0.mp4");
    let c1 = dir.path().join("ch1.mp4");
    let c2 = dir.path().join("ch2.mp4");

    write_numbered_clip(
        &c0,
        "libx264",
        Container::Mp4,
        160,
        90,
        4,
        4,
        0,
        false,
        None,
    );
    // Chapter 1 uses nonzero continuous PTS starting at 10.0s (frame 300 @ 30fps) to verify
    // continuous-timestamp chapters rebase cleanly onto the combined recording timeline.
    write_video_fixture(
        &c1,
        "libx264",
        (160, 90),
        (30, 1),
        6,
        3,
        0,
        ffmpeg::color::Range::MPEG,
        &[],
        |i| expected_luma(4 + i),
        |i| 300 + i as i64,
    );
    write_numbered_clip(
        &c2,
        "libx264",
        Container::Mp4,
        160,
        90,
        5,
        4,
        10,
        false,
        None,
    );

    let chain = FileInput::from_segments(vec![c0, c1, c2]).unwrap();
    let probe = calibration_io::probe_video(&chain).unwrap();
    assert_eq!(probe.total_frames, 15);

    let indices = [14u64, 0, 4, 10, 4, 3, 9];
    let mut progress = Vec::new();
    let frames = probe
        .extract_luma_frames(&indices, 80, |done, total| progress.push((done, total)))
        .unwrap();
    assert_eq!(frames.len(), indices.len());
    assert_eq!(
        progress,
        (1..=indices.len())
            .map(|d| (d, indices.len()))
            .collect::<Vec<_>>()
    );
    for (frame, &global_idx) in frames.iter().zip(&indices) {
        assert_eq!((frame.width, frame.height), (80, 45));
        let expected_ts = (global_idx as f64 / 30.0 * 1_000_000.0).round() as i64;
        assert!(
            (frame.timestamp_us - expected_ts).abs() <= 1,
            "frame {global_idx}: expected ts {expected_ts}, got {}",
            frame.timestamp_us
        );
        assert!(
            center_luma(&frame.y, 80, 45).abs_diff(expected_luma(global_idx as usize)) <= 2,
            "frame {global_idx}: luma mismatch"
        );
    }
    assert_eq!(frames[2].y, frames[4].y);

    // Out-of-range index reports the global index cleanly.
    assert!(matches!(
        probe.extract_luma_frames(&[0, 15, 2], 160, |_, _| {}),
        Err(CalibrationIoError::FrameUnavailable(15))
    ));
}

#[test]
fn extract_audio_window_across_chapters_stitches_boundaries_and_silent_gaps() {
    let dir = tempfile::tempdir().unwrap();
    let sr = 16_000u32;
    let total_samples = 12 * sr as usize;
    let mut seed = 123_456_u32;
    let waveform: Vec<i16> = (0..total_samples)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as i16
        })
        .collect();

    let unsplit = dir.path().join("full.mkv");
    let c0 = dir.path().join("c0.mkv");
    let c1 = dir.path().join("c1.mkv");
    let c2 = dir.path().join("c2.mkv");
    let c1_silent = dir.path().join("c1_silent.mkv");
    let c0_short_audio = dir.path().join("c0_short.mkv");
    let c0_delayed = dir.path().join("c0_delayed.mkv");

    let s4 = 4 * sr as usize;
    write_pcm_av_mkv(&unsplit, 12 * 30, Some(&waveform), 0, sr);
    write_pcm_av_mkv(&c0, 4 * 30, Some(&waveform[0..s4]), 0, sr);
    write_pcm_av_mkv(&c1, 4 * 30, Some(&waveform[s4..2 * s4]), 0, sr);
    write_pcm_av_mkv(&c2, 4 * 30, Some(&waveform[2 * s4..3 * s4]), 0, sr);
    write_pcm_av_mkv(&c1_silent, 4 * 30, None, 0, sr);
    // Chapter 0 audio stops 100 ms early before video end (3.9s audio in 4.0s video).
    write_pcm_av_mkv(
        &c0_short_audio,
        4 * 30,
        Some(&waveform[0..(s4 - (sr as usize / 10))]),
        0,
        sr,
    );
    // Chapter 0 audio starts 500 ms after video frame 0, covering [0.5s..4.0s).
    write_pcm_av_mkv(
        &c0_delayed,
        4 * 30,
        Some(&waveform[(sr as usize / 2)..s4]),
        500,
        sr,
    );

    let chain = FileInput::from_segments(vec![c0.clone(), c1.clone(), c2.clone()]).unwrap();
    let probe = calibration_io::probe_video(&chain).unwrap();

    // 1. Straddling window [2.0s, 10.0s) across chapters 0 -> 1 -> 2 matches unsplit clip exactly.
    let reference = calibration_io::extract_audio_window(&unsplit, 2.0, 8.0, sr).unwrap();
    let stitched = probe.extract_audio_window(2.0, 8.0, sr).unwrap();
    assert!((stitched.start_secs - reference.start_secs).abs() < 1e-4);
    assert_eq!(stitched.samples.len(), 8 * sr as usize);
    assert_eq!(stitched.samples, reference.samples);

    // 2. Late window completely inside chapter 2 [9.0s, 11.5s) anchors start_secs globally.
    let late_ref = calibration_io::extract_audio_window(&unsplit, 9.0, 2.5, sr).unwrap();
    let late_stitched = probe.extract_audio_window(9.0, 2.5, sr).unwrap();
    assert!((late_stitched.start_secs - 9.0).abs() < 1e-4);
    assert_eq!(late_stitched.samples, late_ref.samples);

    // 3. Video-only middle chapter is padded with silence while chapter 2 stays sample-aligned.
    let gapped_probe = calibration_io::probe_video(
        &FileInput::from_segments(vec![c0, c1_silent, c2.clone()]).unwrap(),
    )
    .unwrap();
    let gapped_win = gapped_probe.extract_audio_window(2.0, 8.0, sr).unwrap();
    assert!((gapped_win.start_secs - 2.0).abs() < 1e-4);
    assert_eq!(gapped_win.samples.len(), 8 * sr as usize);
    assert_eq!(
        &gapped_win.samples[0..2 * sr as usize],
        &reference.samples[0..2 * sr as usize]
    );
    assert!(
        gapped_win.samples[2 * sr as usize..6 * sr as usize]
            .iter()
            .all(|&s| s == 0)
    );
    assert_eq!(
        &gapped_win.samples[6 * sr as usize..8 * sr as usize],
        &reference.samples[6 * sr as usize..8 * sr as usize]
    );

    // 4. Short-tail chapter 0 pads the 100 ms boundary gap with silence and keeps chapter 1 exact.
    let short_probe = calibration_io::probe_video(
        &FileInput::from_segments(vec![c0_short_audio, c1.clone()]).unwrap(),
    )
    .unwrap();
    let short_win = short_probe.extract_audio_window(0.0, 6.0, sr).unwrap();
    assert_eq!(short_win.samples.len(), 6 * sr as usize);
    let pad_start = s4 - sr as usize / 10;
    assert_eq!(&short_win.samples[..pad_start], &waveform[..pad_start]);
    assert!(short_win.samples[pad_start..s4].iter().all(|&s| s == 0));
    assert_eq!(
        &short_win.samples[s4..6 * sr as usize],
        &waveform[s4..6 * sr as usize]
    );

    // 5. Delayed chapter 0 (+500 ms) joins seamlessly to chapter 1 at t = 4.0s.
    let delayed_probe =
        calibration_io::probe_video(&FileInput::from_segments(vec![c0_delayed, c1, c2]).unwrap())
            .unwrap();
    let delayed_win = delayed_probe.extract_audio_window(0.0, 6.0, sr).unwrap();
    assert!((delayed_win.start_secs - 0.5).abs() < 5e-3);
    assert_eq!(
        delayed_win.samples,
        waveform[(sr as usize / 2)..(6 * sr as usize)]
    );
}

#[test]
fn probe_video_rejects_mismatched_rates_and_vfr_frame_gaps() {
    let dir = tempfile::tempdir().unwrap();
    let c_int = dir.path().join("fps30.mp4");
    let c_ntsc = dir.path().join("fps2997.mp4");
    let c_drift = dir.path().join("fps30002.mp4");
    let c_vfr_one = dir.path().join("vfr_1_drop.mp4");
    let c_vfr_gap = dir.path().join("vfr_500ms_gap.mp4");

    write_numbered_clip(
        &c_int,
        "libx264",
        Container::Mp4,
        160,
        90,
        15,
        15,
        0,
        false,
        None,
    );
    write_video_fixture(
        &c_ntsc,
        "libx264",
        (160, 90),
        (30000, 1001),
        15,
        15,
        0,
        ffmpeg::color::Range::MPEG,
        &[],
        expected_luma,
        |i| i as i64,
    );
    // 119 frames over 4.0s at 30 fps (1 missing frame at ordinal 60).
    write_video_fixture(
        &c_vfr_one,
        "libx264",
        (64, 64),
        (30, 1),
        119,
        30,
        0,
        ffmpeg::color::Range::MPEG,
        &[],
        |i| (32 + (i % 180)) as u8,
        |i| if i < 60 { i as i64 } else { i as i64 + 1 },
    );
    // 90 frames over 3.5s at 30 fps (500 ms gap after frame 44).
    write_video_fixture(
        &c_vfr_gap,
        "libx264",
        (64, 64),
        (30, 1),
        90,
        30,
        0,
        ffmpeg::color::Range::MPEG,
        &[],
        |i| (32 + (i % 180)) as u8,
        |i| if i < 45 { i as i64 } else { i as i64 + 15 },
    );

    // Reject 30 vs 30000/1001.
    let mixed_ntsc = FileInput::from_segments(vec![c_int.clone(), c_ntsc]).unwrap();
    assert!(matches!(
        calibration_io::probe_video(&mixed_ntsc),
        Err(CalibrationIoError::IncompatibleSegment { .. })
    ));

    // Reject slight drifting rates like 30 vs 30.002 fps (~7.2 frames/hour).
    if std::process::Command::new("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok()
    {
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=160x90:r=30002/1000:d=1",
                "-c:v",
                "libx264",
                c_drift.to_str().unwrap(),
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("run ffmpeg");
        assert!(status.success());
        let drift_probe = calibration_io::probe_video(&FileInput::single(&c_drift)).unwrap();
        assert!(
            (drift_probe.fps - 30.002).abs() < 1e-4,
            "fixture must probe at 30.002 fps, got {}",
            drift_probe.fps
        );
        let mixed_drift = FileInput::from_segments(vec![c_int, c_drift]).unwrap();
        assert!(matches!(
            calibration_io::probe_video(&mixed_drift),
            Err(CalibrationIoError::IncompatibleSegment { .. })
        ));
    }

    // Reject VFR / frame-dropped segments (both 1-frame missing and 500ms gap) in both
    // indexed MP4 and unindexed chained MKV so calibration never diverges from stitching.
    for vfr in [c_vfr_one, c_vfr_gap] {
        assert!(
            matches!(
                calibration_io::probe_video(&FileInput::single(&vfr)),
                Err(CalibrationIoError::IncompatibleSegment { .. })
            ),
            "expected IncompatibleSegment for VFR fixture {}",
            vfr.display()
        );
    }

    let mkv_vfr_one = dir.path().join("vfr_1_drop.mkv");
    let mkv_vfr_gap = dir.path().join("vfr_500ms_gap.mkv");
    let mkv_cfr = dir.path().join("cfr.mkv");
    write_video_fixture(
        &mkv_vfr_one,
        "libx264",
        (64, 64),
        (30, 1),
        119,
        30,
        0,
        ffmpeg::color::Range::MPEG,
        &[],
        |i| (32 + (i % 180)) as u8,
        |i| if i < 60 { i as i64 } else { i as i64 + 1 },
    );
    write_video_fixture(
        &mkv_vfr_gap,
        "libx264",
        (64, 64),
        (30, 1),
        90,
        30,
        0,
        ffmpeg::color::Range::MPEG,
        &[],
        |i| (32 + (i % 180)) as u8,
        |i| if i < 45 { i as i64 } else { i as i64 + 15 },
    );
    write_video_fixture(
        &mkv_cfr,
        "libx264",
        (64, 64),
        (30, 1),
        30,
        15,
        0,
        ffmpeg::color::Range::MPEG,
        &[],
        |i| (32 + (i % 180)) as u8,
        |i| i as i64,
    );
    for vfr_mkv in [mkv_vfr_one, mkv_vfr_gap] {
        let chained = FileInput::from_segments(vec![vfr_mkv.clone(), mkv_cfr.clone()]).unwrap();
        assert!(
            matches!(
                calibration_io::probe_video(&chained),
                Err(CalibrationIoError::IncompatibleSegment { .. })
            ),
            "expected IncompatibleSegment for chained VFR MKV {}",
            vfr_mkv.display()
        );
    }
}

#[test]
fn probe_and_extract_handles_fmp4_edit_list_offset_mkv_negative_pts_and_seek_overshoot() {
    if std::process::Command::new("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_err()
    {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let frag_mp4 = dir.path().join("frag.mp4");
    let dash_mp4 = dir.path().join("dash.mp4");
    let full_mp4 = dir.path().join("full.mp4");
    let editlist_mp4 = dir.path().join("editlist.mp4");
    let offset10_mkv = dir.path().join("offset10.mkv");
    let ts_clip = dir.path().join("overshoot.ts");
    let neg_src_mkv = dir.path().join("neg_src.mkv");
    let neg_ts = dir.path().join("neg_start.ts");

    let run_ffmpeg = |args: &[&str]| {
        let status = std::process::Command::new("ffmpeg")
            .args(args)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("run ffmpeg");
        assert!(status.success(), "ffmpeg failed: {args:?}");
    };

    // 1. Genuine negative demuxed start_time (-0.5s in MPEG-TS): frame 0 must select the
    // first decoded frame (not frame 15). Assert demuxed start_time < 0 so the test is non-vacuous.
    let neg_luma = |i: usize| (32 + (i * 6)) as u8;
    write_video_fixture(
        &neg_src_mkv,
        "libx264",
        (64, 64),
        (30, 1),
        30,
        10,
        0,
        ffmpeg::color::Range::MPEG,
        &[],
        neg_luma,
        |i| i as i64,
    );
    run_ffmpeg(&[
        "-y",
        "-i",
        neg_src_mkv.to_str().unwrap(),
        "-c:v",
        "copy",
        "-avoid_negative_ts",
        "disabled",
        "-muxdelay",
        "0",
        "-muxpreload",
        "0",
        "-output_ts_offset",
        "-0.5",
        neg_ts.to_str().unwrap(),
    ]);
    {
        let ictx = ffmpeg::format::input(&neg_ts).unwrap();
        let st = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
        assert!(
            st.start_time() < 0,
            "negative-start fixture must demux with start_time < 0, got {}",
            st.start_time()
        );
    }
    let neg_probe = calibration_io::probe_video(&FileInput::single(&neg_ts)).unwrap();
    assert_eq!(neg_probe.total_frames, 30);
    let neg_frames = neg_probe
        .extract_luma_frames(&[0, 15, 29], 64, |_, _| {})
        .unwrap();
    for (frame, idx) in neg_frames.iter().zip([0usize, 15, 29]) {
        assert!(
            center_luma(&frame.y, 64, 64).abs_diff(neg_luma(idx)) <= 2,
            "negative-start frame {idx}: got luma {}, expected {}",
            center_luma(&frame.y, 64, 64),
            neg_luma(idx)
        );
    }

    // 2. Fragmented MP4, DASH-fragmented MP4, edit-list MP4, offset Matroska, and MPEG-TS.
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=3",
        "-c:v",
        "libx264",
        "-g",
        "30",
        "-movflags",
        "frag_keyframe",
        frag_mp4.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=3",
        "-c:v",
        "libx264",
        "-g",
        "30",
        "-movflags",
        "frag_keyframe+dash",
        dash_mp4.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=3",
        "-c:v",
        "libx264",
        "-g",
        "30",
        full_mp4.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-ss",
        "0.5",
        "-i",
        full_mp4.to_str().unwrap(),
        "-c",
        "copy",
        editlist_mp4.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=3",
        "-c:v",
        "libx264",
        "-output_ts_offset",
        "10",
        offset10_mkv.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=3",
        "-c:v",
        "libx264",
        "-g",
        "30",
        ts_clip.to_str().unwrap(),
    ]);

    for fmp4 in [&frag_mp4, &dash_mp4] {
        let p = calibration_io::probe_video(&FileInput::single(fmp4)).unwrap();
        assert_eq!(p.total_frames, 90, "fMP4 {}", fmp4.display());
        assert_eq!(
            p.extract_luma_frames(&[0, 45, 89], 64, |_, _| {})
                .unwrap()
                .len(),
            3
        );
    }

    // Verify editlist_mp4 truly has 90 raw container frames (15 edit-list discarded packets)
    // while both single-file and chained probes report exactly 75 displayed frames.
    {
        let ictx = ffmpeg::format::input(&editlist_mp4).unwrap();
        let st = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
        assert_eq!(st.frames(), 90);
    }
    let edit_probe = calibration_io::probe_video(&FileInput::single(&editlist_mp4)).unwrap();
    assert_eq!(edit_probe.total_frames, 75);
    assert_eq!(
        edit_probe
            .extract_luma_frames(&[0, 37, 74], 64, |_, _| {})
            .unwrap()
            .len(),
        3
    );

    let off10_probe = calibration_io::probe_video(&FileInput::single(&offset10_mkv)).unwrap();
    assert_eq!(off10_probe.total_frames, 90);
    assert_eq!(
        off10_probe
            .extract_luma_frames(&[0, 45, 89], 64, |_, _| {})
            .unwrap()
            .len(),
        3
    );

    // Chained edit-list + offset10 MKV must preserve exact combined boundary at 75 + 90 = 165.
    let chain_probe = calibration_io::probe_video(
        &FileInput::from_segments(vec![editlist_mp4, offset10_mkv]).unwrap(),
    )
    .unwrap();
    assert_eq!(chain_probe.total_frames, 165);
    assert_eq!(chain_probe.segments[1].start_frame, 75);
    assert_eq!(
        chain_probe
            .extract_luma_frames(&[0, 74, 75, 164], 64, |_, _| {})
            .unwrap()
            .len(),
        4
    );

    // MPEG-TS recovers both mid-GOP overshoot ([16]) and final-GOP EOF seeks ([75], [60, 75, 89]),
    // and measures exact frame counts (93, 94, 95) despite B-frame reordering in the final GOP.
    let ts_probe = calibration_io::probe_video(&FileInput::single(&ts_clip)).unwrap();
    assert_eq!(ts_probe.total_frames, 90);
    assert_eq!(
        ts_probe
            .extract_luma_frames(&[16, 46], 64, |_, _| {})
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        ts_probe
            .extract_luma_frames(&[75], 64, |_, _| {})
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        ts_probe
            .extract_luma_frames(&[60, 75, 89], 64, |_, _| {})
            .unwrap()
            .len(),
        3
    );

    for expected_frames in [93u64, 94, 95] {
        let ts_n = dir.path().join(format!("bframe_{expected_frames}.ts"));
        run_ffmpeg(&[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30",
            "-frames:v",
            &expected_frames.to_string(),
            "-c:v",
            "libx264",
            "-g",
            "30",
            ts_n.to_str().unwrap(),
        ]);
        let p = calibration_io::probe_video(&FileInput::single(&ts_n)).unwrap();
        assert_eq!(
            p.total_frames, expected_frames,
            "MPEG-TS H.264 tail probe must recover exact {expected_frames} frames"
        );
    }

    // Non-seekable fragmented MP4 must be rejected in a chained input rather than trusting
    // the first fragment's moov index (30 of 90 frames).
    let frag_bytes = std::fs::read(&frag_mp4).unwrap();
    let http_frag = NonSeekableHttpStream::new("frag.mp4", frag_bytes);
    let non_seekable_chain =
        FileInput::from_segments(vec![http_frag.path().to_path_buf(), frag_mp4.clone()]).unwrap();
    assert!(matches!(
        calibration_io::probe_video(&non_seekable_chain),
        Err(CalibrationIoError::IncompatibleSegment { .. })
    ));

    // Negative-start 93-frame H.264 MPEG-TS must preserve its negative origin when seeking to
    // measure the B-frame tail (93 frames, not 92).
    let neg_ts_93 = dir.path().join("neg_bframe_93.ts");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30",
        "-frames:v",
        "93",
        "-c:v",
        "libx264",
        "-g",
        "30",
        "-avoid_negative_ts",
        "disabled",
        "-muxdelay",
        "0",
        "-muxpreload",
        "0",
        "-output_ts_offset",
        "-1.9",
        neg_ts_93.to_str().unwrap(),
    ]);
    let neg_93_probe = calibration_io::probe_video(&FileInput::single(&neg_ts_93)).unwrap();
    assert_eq!(neg_93_probe.total_frames, 93);

    // Valid CFR fragmented MP4 with fine encoder time base (1/120s packet duration on 30fps)
    // must report exact 90 frames both standalone and chained.
    let fine_tb_fmp4 = dir.path().join("fine_tb_fmp4.mp4");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=3",
        "-c:v",
        "libx264",
        "-g",
        "30",
        "-enc_time_base",
        "1:120",
        "-fps_mode",
        "passthrough",
        "-movflags",
        "frag_keyframe+empty_moov",
        fine_tb_fmp4.to_str().unwrap(),
    ]);
    let fine_single = calibration_io::probe_video(&FileInput::single(&fine_tb_fmp4)).unwrap();
    assert_eq!(fine_single.total_frames, 90);
    let fine_chain = calibration_io::probe_video(
        &FileInput::from_segments(vec![fine_tb_fmp4.clone(), fine_tb_fmp4]).unwrap(),
    )
    .unwrap();
    assert_eq!(fine_chain.total_frames, 180);

    // Unindexed MKV cut starting on non-keyframe inter-frames (-copyinkf) must be rejected in
    // chained mode so undecodable leading packets do not inflate chapter boundaries.
    let copyinkf_src = dir.path().join("copyinkf_src.mp4");
    let copyinkf_mkv = dir.path().join("copyinkf.mkv");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=3",
        "-c:v",
        "libx264",
        "-g",
        "30",
        "-bf",
        "0",
        copyinkf_src.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-i",
        copyinkf_src.to_str().unwrap(),
        "-ss",
        "0.5",
        "-c",
        "copy",
        "-copyinkf",
        copyinkf_mkv.to_str().unwrap(),
    ]);
    let copyinkf_chain = FileInput::from_segments(vec![copyinkf_mkv, frag_mp4]).unwrap();
    assert!(matches!(
        calibration_io::probe_video(&copyinkf_chain),
        Err(CalibrationIoError::IncompatibleSegment { .. })
    ));
}

#[test]
fn extract_audio_window_handles_boundary_lead_overrun_and_delayed_endpoint_cap() {
    let dir = tempfile::tempdir().unwrap();
    let sr = 16_000u32;
    let total_samples = 8 * sr as usize;
    let mut seed = 555_777_u32;
    let waveform: Vec<i16> = (0..total_samples)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as i16
        })
        .collect();

    let s4 = 4 * sr as usize;
    let d100 = sr as usize / 10; // 100 ms = 1600 samples

    // 1. Negative lead in chapter 1: ch0 covers [0, 3.9s), ch1 covers [-0.1s, 3.9s) relative to ch1 video.
    let lead_c0 = dir.path().join("lead_c0.mkv");
    let lead_c1 = dir.path().join("lead_c1.mkv");
    write_pcm_av_mkv(&lead_c0, 4 * 30, Some(&waveform[0..(s4 - d100)]), 0, sr);
    write_pcm_av_mkv(
        &lead_c1,
        4 * 30,
        Some(&waveform[(s4 - d100)..(2 * s4 - d100)]),
        -100,
        sr,
    );
    let lead_probe =
        calibration_io::probe_video(&FileInput::from_segments(vec![lead_c0, lead_c1]).unwrap())
            .unwrap();
    assert_eq!(lead_probe.segments[0].frames, 120);
    assert_eq!(lead_probe.segments[1].frames, 120);
    let lead_win = lead_probe.extract_audio_window(2.0, 4.0, sr).unwrap();
    assert!((lead_win.start_secs - 2.0).abs() < 1e-4);
    assert_eq!(
        lead_win.samples,
        waveform[(2 * sr as usize)..(6 * sr as usize)]
    );
    // Window ending right on the boundary [3.0, 4.0) must still pull ch1's [-0.1, 0.0) lead.
    let lead_edge = lead_probe.extract_audio_window(3.0, 1.0, sr).unwrap();
    assert!((lead_edge.start_secs - 3.0).abs() < 1e-4);
    assert_eq!(
        lead_edge.samples,
        waveform[(3 * sr as usize)..(4 * sr as usize)]
    );

    // 2. Trailing overrun in zero-start MKV chapter 0: ch0 has 120 video frames (4.0s) and
    // 4.1s of audio; ch1 covers [+0.1s, 4.0s). `probe_video` must measure exact video tail
    // (120 frames, NOT 123 from container audio duration) and stitch continuously.
    let over_c0 = dir.path().join("over_c0.mkv");
    let over_c1 = dir.path().join("over_c1.mkv");
    write_pcm_av_mkv(&over_c0, 4 * 30, Some(&waveform[0..(s4 + d100)]), 0, sr);
    write_pcm_av_mkv(
        &over_c1,
        4 * 30,
        Some(&waveform[(s4 + d100)..(2 * s4)]),
        100,
        sr,
    );
    let over_probe =
        calibration_io::probe_video(&FileInput::from_segments(vec![over_c0, over_c1]).unwrap())
            .unwrap();
    assert_eq!(over_probe.segments[0].frames, 120);
    assert_eq!(over_probe.segments[1].frames, 120);
    let over_win = over_probe.extract_audio_window(2.0, 4.0, sr).unwrap();
    assert!((over_win.start_secs - 2.0).abs() < 1e-4);
    assert_eq!(
        over_win.samples,
        waveform[(2 * sr as usize)..(6 * sr as usize)]
    );
    // Window starting right on the boundary [4.0, 5.0) must still pull ch0's [4.0, 4.1) overrun.
    let over_edge = over_probe.extract_audio_window(4.0, 1.0, sr).unwrap();
    assert!((over_edge.start_secs - 4.0).abs() < 1e-4);
    assert_eq!(
        over_edge.samples,
        waveform[(4 * sr as usize)..(5 * sr as usize)]
    );

    // 3. Non-integer boundary (32 frames @ 30fps = 1.06667s) with delayed audio must strictly
    // exclude the endpoint both near t = 0 ([0.0, 2.0) -> 24_000) and at large timestamps
    // ([1200.0, 1202.0) with +100ms delay -> 30_400, never 30_401).
    let cap_c0 = dir.path().join("cap_c0.mkv");
    let cap_c1 = dir.path().join("cap_c1.mkv");
    let c0_end_samples = ((32.0 / 30.0) * f64::from(sr)).round() as usize;
    let d500 = sr as usize / 2;
    write_pcm_av_mkv(&cap_c0, 32, Some(&waveform[d500..c0_end_samples]), 500, sr);
    write_pcm_av_mkv(
        &cap_c1,
        60,
        Some(&waveform[c0_end_samples..(c0_end_samples + 2 * sr as usize)]),
        0,
        sr,
    );
    let cap_probe =
        calibration_io::probe_video(&FileInput::from_segments(vec![cap_c0, cap_c1]).unwrap())
            .unwrap();
    assert_eq!(cap_probe.segments[0].frames, 32);
    // Verified CFR chapter duration must normalize to exact frames / fps (32 / 30 = 1.066667s),
    // not 1 ms-quantized 1.066s.
    assert!(
        (cap_probe.segments[0].duration_secs - (32.0 / 30.0)).abs() < 1e-9,
        "expected exact 32/30s duration, got {}",
        cap_probe.segments[0].duration_secs
    );
    assert!(
        (cap_probe.segments[1].start_secs - (32.0 / 30.0)).abs() < 1e-9,
        "expected exact 32/30s chapter-1 start, got {}",
        cap_probe.segments[1].start_secs
    );
    let cap_win = cap_probe.extract_audio_window(0.0, 2.0, sr).unwrap();
    assert!((cap_win.start_secs - 0.5).abs() < 1e-3);
    assert_eq!(cap_win.samples.len(), 24_000);

    // Large-timestamp delayed-endpoint check at [1200.0, 1202.0) with +100ms delay.
    let late_c0 = dir.path().join("late_c0.mkv");
    let late_c1 = dir.path().join("late_c1.mkv");
    write_pcm_av_mkv(&late_c0, 32, Some(&waveform[d100..c0_end_samples]), 100, sr);
    write_pcm_av_mkv(
        &late_c1,
        60,
        Some(&waveform[c0_end_samples..(c0_end_samples + 2 * sr as usize)]),
        0,
        sr,
    );
    let late_probe = calibration_io::VideoProbe {
        width: 64,
        height: 64,
        fps: 30.0,
        fps_rational: (30, 1),
        total_frames: 36_092,
        segments: vec![
            calibration_io::SegmentProbe {
                path: late_c0.clone(),
                start_frame: 0,
                frames: 36_000,
                start_secs: 0.0,
                duration_secs: 1200.0,
            },
            calibration_io::SegmentProbe {
                path: late_c0,
                start_frame: 36_000,
                frames: 32,
                start_secs: 1200.0,
                duration_secs: 32.0 / 30.0,
            },
            calibration_io::SegmentProbe {
                path: late_c1,
                start_frame: 36_032,
                frames: 60,
                start_secs: 1200.0 + 32.0 / 30.0,
                duration_secs: 2.0,
            },
        ],
    };
    let late_win = late_probe.extract_audio_window(1200.0, 2.0, sr).unwrap();
    assert!((late_win.start_secs - 1200.1).abs() < 1e-3);
    assert_eq!(late_win.samples.len(), 30_400);
}

#[test]
fn chained_probe_and_extract_regressions_irap_corrupt_neg_ts_audio_and_avi() {
    if std::process::Command::new("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_err()
    {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let run_ffmpeg = |args: &[&str]| {
        let status = std::process::Command::new("ffmpeg")
            .args(args)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("run ffmpeg");
        assert!(status.success(), "ffmpeg failed: {args:?}");
    };

    // 1. Intra-refresh unindexed MKV trimmed mid-stream has AV_PKT_FLAG_KEY without closed-GOP
    // IDR and must be rejected in chained mode so chapter boundaries cannot shift.
    let ir_base = dir.path().join("ir_base.mp4");
    let ir_trim = dir.path().join("ir_trim.mkv");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=64x64:r=30:d=4",
        "-c:v",
        "libx264",
        "-x264-params",
        "intra-refresh=1:keyint=15:scenecut=0:bframes=0:ref=1",
        "-movflags",
        "+faststart",
        ir_base.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-ss",
        "0.5",
        "-i",
        ir_base.to_str().unwrap(),
        "-c",
        "copy",
        ir_trim.to_str().unwrap(),
    ]);
    {
        // Confirm non-vacuity: the trimmed MKV's first video packet carries AV_PKT_FLAG_KEY.
        let mut ictx = ffmpeg::format::input(&ir_trim).unwrap();
        let v_idx = ictx
            .streams()
            .best(ffmpeg::media::Type::Video)
            .unwrap()
            .index();
        let (_, first_pkt) = ictx.packets().find(|(s, _)| s.index() == v_idx).unwrap();
        assert!(
            first_pkt.is_key(),
            "intra-refresh trimmed MKV must start with AV_PKT_FLAG_KEY"
        );
    }
    for segs in [
        vec![ir_trim.clone(), ir_base.clone()],
        vec![ir_base.clone(), ir_trim],
    ] {
        assert!(
            matches!(
                calibration_io::probe_video(&FileInput::from_segments(segs).unwrap()),
                Err(CalibrationIoError::IncompatibleSegment { .. })
            ),
            "intra-refresh non-IDR MKV chapter must be rejected in chained probe"
        );
    }

    // 2. Faststart MP4 truncated mid-packet emits AV_PKT_FLAG_CORRUPT on fallback packet scan
    // and must be rejected rather than accepting the truncated packet as a verified frame.
    let fast_mp4 = dir.path().join("faststart.mp4");
    let trunc_mp4 = dir.path().join("truncated_mid_pkt.mp4");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=64x64:r=30:d=3",
        "-c:v",
        "libx264",
        "-g",
        "30",
        "-bf",
        "0",
        "-movflags",
        "+faststart",
        fast_mp4.to_str().unwrap(),
    ]);
    let cut_len = {
        let mut ictx = ffmpeg::format::input(&fast_mp4).unwrap();
        let v_idx = ictx
            .streams()
            .best(ffmpeg::media::Type::Video)
            .unwrap()
            .index();
        let (_, last_pkt) = ictx
            .packets()
            .filter(|(s, _)| s.index() == v_idx)
            .last()
            .unwrap();
        assert!(last_pkt.position() >= 0 && last_pkt.size() >= 2);
        (last_pkt.position() as u64) + (last_pkt.size() as u64 / 2)
    };
    std::fs::copy(&fast_mp4, &trunc_mp4).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&trunc_mp4)
        .unwrap()
        .set_len(cut_len)
        .unwrap();
    {
        // Confirm non-vacuity: FFmpeg actually surfaces AV_PKT_FLAG_CORRUPT on the truncated tail.
        let mut ictx = ffmpeg::format::input(&trunc_mp4).unwrap();
        let v_idx = ictx
            .streams()
            .best(ffmpeg::media::Type::Video)
            .unwrap()
            .index();
        let mut saw_corrupt = false;
        loop {
            let mut pkt = ffmpeg::Packet::empty();
            match pkt.read(&mut ictx) {
                Ok(()) => {
                    if pkt.stream() == v_idx
                        && unsafe {
                            ((*ffmpeg::packet::Ref::as_ptr(&pkt)).flags
                                & ffmpeg::ffi::AV_PKT_FLAG_CORRUPT)
                                != 0
                        }
                    {
                        saw_corrupt = true;
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        assert!(
            saw_corrupt,
            "mid-packet truncated faststart MP4 must emit AV_PKT_FLAG_CORRUPT"
        );
    }
    assert!(
        matches!(
            calibration_io::probe_video(
                &FileInput::from_segments(vec![trunc_mp4, fast_mp4]).unwrap()
            ),
            Err(CalibrationIoError::IncompatibleSegment { .. })
        ),
        "truncated faststart MP4 with corrupt packet must be rejected in chained probe"
    );

    // 3. Negative-origin MPEG-TS chapter (-1.9s): seeking inside chapter 2 for [5.0, 6.0)
    // must preserve the signed seek target and return all 16,000 samples matching the unshifted
    // chapter audio rather than clamping the seek target to 0 and dropping [-1.9, 0).
    let ts_ch0 = dir.path().join("ts_ch0.ts");
    let ts_ch1_zero = dir.path().join("ts_ch1_zero.ts");
    let ts_ch1_neg = dir.path().join("ts_ch1_neg.ts");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=16000:duration=4",
        "-c:v",
        "libx264",
        "-g",
        "30",
        "-bf",
        "0",
        "-c:a",
        "mp2",
        "-ar",
        "16000",
        "-ac",
        "1",
        ts_ch0.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=660:sample_rate=16000:duration=4",
        "-c:v",
        "libx264",
        "-g",
        "30",
        "-bf",
        "0",
        "-c:a",
        "mp2",
        "-ar",
        "16000",
        "-ac",
        "1",
        ts_ch1_zero.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-i",
        ts_ch1_zero.to_str().unwrap(),
        "-c",
        "copy",
        "-avoid_negative_ts",
        "disabled",
        "-muxdelay",
        "0",
        "-muxpreload",
        "0",
        "-output_ts_offset",
        "-1.9",
        ts_ch1_neg.to_str().unwrap(),
    ]);
    {
        let ictx = ffmpeg::format::input(&ts_ch1_neg).unwrap();
        let vst = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
        let ast = ictx.streams().best(ffmpeg::media::Type::Audio).unwrap();
        assert!(
            vst.start_time() < 0 && ast.start_time() < 0,
            "negative-origin TS chapter must demux with negative video and audio start_time"
        );
    }
    let ts_chain =
        calibration_io::probe_video(&FileInput::from_segments(vec![ts_ch0, ts_ch1_neg]).unwrap())
            .unwrap();
    assert_eq!(ts_chain.segments[0].frames, 120);
    assert_eq!(ts_chain.segments[1].frames, 120);
    let ref_win = calibration_io::extract_audio_window(&ts_ch1_zero, 1.0, 1.0, 16_000).unwrap();
    let neg_win = ts_chain.extract_audio_window(5.0, 1.0, 16_000).unwrap();
    assert_eq!(neg_win.samples.len(), 16_000);
    assert!((neg_win.start_secs - 5.0).abs() < 5e-3);
    assert_eq!(neg_win.samples, ref_win.samples);

    // 4. Chained 120-frame 30 fps libx264 AVI (both 0-B-frame ultrafast and default B-frame
    // preset where AVFrame.pts == AV_NOPTS_VALUE and best_effort_timestamp is shifted by the
    // B-frame reorder delay): probing accepts 240 frames, and luma extraction selects exact
    // decoded presentation ordinals matching sequential FileSource decoding pixel-for-pixel.
    let collect_file_source_luma = |chain: &FileInput| -> Vec<Vec<u8>> {
        use reco_core::calibration::FrameSync;
        use reco_core::source::{FrameSet, FrameSource};

        let mut src =
            reco_io::FileSource::open_host(std::slice::from_ref(chain), FrameSync::ZERO, true)
                .unwrap();
        let mut out = Vec::new();
        while let Some(frame) = src.next_frame().unwrap() {
            match frame.images {
                FrameSet::Yuv420p(cams) => out.push(cams[0].y.clone()),
                FrameSet::Nv12(cams) => out.push(cams[0].y_plane().to_vec()),
                _ => panic!("unexpected host FrameSet variant"),
            }
        }
        out
    };

    let avi0 = dir.path().join("ch0_ultrafast.avi");
    let avi1 = dir.path().join("ch1_ultrafast.avi");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=64x64:r=30:d=4",
        "-frames:v",
        "120",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        avi0.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=s=64x64:r=30:d=4",
        "-frames:v",
        "120",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        avi1.to_str().unwrap(),
    ]);
    let avi_chain = FileInput::from_segments(vec![avi0.clone(), avi1]).unwrap();
    let avi_probe = calibration_io::probe_video(&avi_chain).unwrap();
    assert_eq!(avi_probe.total_frames, 240);
    let avi_fs_luma = collect_file_source_luma(&avi_chain);
    assert_eq!(avi_fs_luma.len(), 240);
    let avi_indices = [0u64, 39, 119, 120, 159, 239];
    let avi_frames = avi_probe
        .extract_luma_frames(&avi_indices, 64, |_, _| {})
        .unwrap();
    assert_eq!(avi_frames.len(), avi_indices.len());
    for (frame, &idx) in avi_frames.iter().zip(&avi_indices) {
        let expected_us = (idx as f64 / 30.0 * 1_000_000.0).round() as i64;
        assert!(
            (frame.timestamp_us - expected_us).abs() <= 1,
            "ultrafast AVI frame {idx}: expected timestamp {expected_us}us, got {}us",
            frame.timestamp_us
        );
        assert_eq!(
            frame.y, avi_fs_luma[idx as usize],
            "ultrafast AVI frame {idx} must match FileSource pixel-for-pixel"
        );
    }

    // 5. Chained default-libx264 B-frame AVI (part1.avi;part2.avi, 4s each @ 30fps):
    // confirm non-vacuity (pts == None and best_effort_timestamp > 0 due to B-frame reorder
    // delay), verify 240-frame probe, and verify both chapter-start ([0, 39, 119, 120, 159, 239])
    // and mid-chapter seek-fallback ([39, 119, 159, 239]) extractions match FileSource
    // pixel-for-pixel with zero B-frame shift.
    let bframe_avi0 = dir.path().join("part1.avi");
    let bframe_avi1 = dir.path().join("part2.avi");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=64x64:r=30:d=4",
        "-c:v",
        "libx264",
        bframe_avi0.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=s=64x64:r=30:d=4",
        "-c:v",
        "libx264",
        bframe_avi1.to_str().unwrap(),
    ]);
    {
        let mut ictx = ffmpeg::format::input(&bframe_avi0).unwrap();
        let vst = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
        let v_idx = vst.index();
        let mut dec = ffmpeg::codec::context::Context::from_parameters(vst.parameters())
            .unwrap()
            .decoder()
            .video()
            .unwrap();
        let mut frame = ffmpeg::frame::Video::empty();
        let mut checked = false;
        for (s, pkt) in ictx.packets() {
            if s.index() != v_idx {
                continue;
            }
            dec.send_packet(&pkt).unwrap();
            if dec.receive_frame(&mut frame).is_ok() {
                assert!(
                    frame.pts().is_none(),
                    "B-frame AVI fixture must have missing pts"
                );
                assert!(
                    frame.timestamp().is_some_and(|ts| ts > 0),
                    "B-frame AVI fixture must exhibit positive B-frame-shifted best_effort_timestamp on picture 0, got {:?}",
                    frame.timestamp()
                );
                checked = true;
                break;
            }
        }
        assert!(checked);
    }
    let bframe_chain = FileInput::from_segments(vec![bframe_avi0, bframe_avi1]).unwrap();
    let bframe_probe = calibration_io::probe_video(&bframe_chain).unwrap();
    assert_eq!(bframe_probe.total_frames, 240);
    let bframe_fs_luma = collect_file_source_luma(&bframe_chain);
    assert_eq!(bframe_fs_luma.len(), 240);
    // Sanity check: adjacent frames are visually distinct so pixel equality cannot pass vacuously.
    assert_ne!(bframe_fs_luma[37], bframe_fs_luma[39]);
    assert_ne!(bframe_fs_luma[0], bframe_fs_luma[120]);

    for indices in [
        &[0u64, 39, 119, 120, 159, 239][..],
        &[39u64, 119, 159, 239][..],
    ] {
        let extracted = bframe_probe
            .extract_luma_frames(indices, 64, |_, _| {})
            .unwrap();
        assert_eq!(extracted.len(), indices.len());
        for (frame, &idx) in extracted.iter().zip(indices) {
            let expected_us = (idx as f64 / 30.0 * 1_000_000.0).round() as i64;
            assert!(
                (frame.timestamp_us - expected_us).abs() <= 1,
                "B-frame AVI frame {idx}: expected timestamp {expected_us}us, got {}us",
                frame.timestamp_us
            );
            assert_eq!(
                frame.y, bframe_fs_luma[idx as usize],
                "B-frame AVI frame {idx} must match FileSource pixel-for-pixel (no B-frame shift)"
            );
        }
    }
}
