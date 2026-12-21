//! Integration tests for hardened multi-chapter and nonzero-origin `FileAudio` stream copy.

#![cfg(feature = "ffmpeg")]

use std::path::Path;
use std::process::Command;

use ffmpeg_next as ffmpeg;
use reco_io::ProcessingWindow;
use reco_io::ffmpeg::encoder::{EncodeError, EncoderConfig, VideoEncoder};
use reco_io::output::Container;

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

fn encode_with_audio(
    out: &Path,
    container: Container,
    fps: (i32, i32),
    frames: usize,
    audio_source: Vec<std::path::PathBuf>,
    audio_window: ProcessingWindow,
) -> Result<(), EncodeError> {
    let mut enc = VideoEncoder::new(
        out,
        64,
        64,
        ffmpeg::Rational(fps.0, fps.1),
        &EncoderConfig {
            software_only: true,
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            container,
            audio_source: Some(audio_source),
            audio_window,
            ..Default::default()
        },
    )?;
    let nv12 = vec![128u8; 64 * 64 * 3 / 2];
    for _ in 0..frames {
        enc.write_nv12_frame(&nv12, None)?;
    }
    enc.finish()
}

fn inspect_audio_packets(path: &Path) -> Vec<(i64, i64, f64)> {
    let mut ictx = ffmpeg::format::input(path).unwrap();
    let Some(stream) = ictx.streams().best(ffmpeg::media::Type::Audio) else {
        return Vec::new();
    };
    let idx = stream.index();
    let tb = stream.time_base();
    let tb_secs = f64::from(tb);
    let mut out = Vec::new();
    for (s, pkt) in ictx.packets() {
        if s.index() != idx {
            continue;
        }
        let dts = pkt.dts().or_else(|| pkt.pts()).expect("audio packet dts");
        let pts = pkt.pts().or_else(|| pkt.dts()).expect("audio packet pts");
        out.push((dts, pts, pts as f64 * tb_secs));
    }
    out
}

fn assert_strictly_monotonic_dts(packets: &[(i64, i64, f64)], label: &str) {
    assert!(!packets.is_empty(), "{label}: expected audio packets");
    for w in packets.windows(2) {
        assert!(
            w[1].0 > w[0].0,
            "{label}: non-monotonic audio DTS {} -> {}",
            w[0].0,
            w[1].0
        );
    }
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

fn write_pcm_av_mkv(
    path: &Path,
    video_frames: usize,
    pcm_samples: Option<&[i16]>,
    audio_start_ms: i64,
    sample_rate: u32,
) {
    ffmpeg::init().unwrap();
    let mut octx = ffmpeg::format::output_as(path, "matroska").unwrap();

    let vcodec = ffmpeg::encoder::find_by_name("ffv1").unwrap();
    let mut vctx = ffmpeg::codec::context::Context::new_with_codec(vcodec)
        .encoder()
        .video()
        .unwrap();
    vctx.set_width(64);
    vctx.set_height(64);
    vctx.set_format(ffmpeg::format::Pixel::YUV420P);
    vctx.set_time_base(ffmpeg::Rational(1, 30));
    vctx.set_frame_rate(Some(ffmpeg::Rational(30, 1)));
    let mut venc = vctx.open().unwrap();
    let v_idx = {
        let mut vst = octx.add_stream(vcodec).unwrap();
        vst.set_parameters(&venc);
        vst.set_time_base(ffmpeg::Rational(1, 30));
        vst.set_rate(ffmpeg::Rational(30, 1));
        vst.set_avg_frame_rate(ffmpeg::Rational(30, 1));
        vst.index()
    };

    let a_idx = pcm_samples.map(|_| {
        let acodec = ffmpeg::encoder::find(ffmpeg::codec::Id::PCM_S16LE).unwrap();
        let mut ast = octx.add_stream(acodec).unwrap();
        let mut actx = ffmpeg::codec::context::Context::new_with_codec(acodec)
            .encoder()
            .audio()
            .unwrap();
        actx.set_rate(sample_rate as i32);
        actx.set_format(ffmpeg::format::Sample::I16(
            ffmpeg::format::sample::Type::Packed,
        ));
        actx.set_channel_layout(ffmpeg::ChannelLayout::MONO);
        actx.set_time_base(ffmpeg::Rational(1, sample_rate as i32));
        let aenc = actx.open().unwrap();
        ast.set_parameters(&aenc);
        ast.set_time_base(ffmpeg::Rational(1, sample_rate as i32));
        ast.index()
    });

    octx.write_header().unwrap();
    let v_tb = octx.stream(v_idx).unwrap().time_base();
    let a_tb = a_idx.map(|i| octx.stream(i).unwrap().time_base());

    for i in 0..video_frames {
        let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, 64, 64);
        frame.data_mut(0).fill(128);
        frame.data_mut(1).fill(128);
        frame.data_mut(2).fill(128);
        frame.set_pts(Some(i as i64));
        venc.send_frame(&frame).unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        while venc.receive_packet(&mut pkt).is_ok() {
            pkt.set_duration(1);
            pkt.rescale_ts(ffmpeg::Rational(1, 30), v_tb);
            pkt.set_stream(v_idx);
            pkt.write_interleaved(&mut octx).unwrap();
        }
    }
    venc.send_eof().unwrap();
    let mut pkt = ffmpeg::Packet::empty();
    while venc.receive_packet(&mut pkt).is_ok() {
        pkt.set_duration(1);
        pkt.rescale_ts(ffmpeg::Rational(1, 30), v_tb);
        pkt.set_stream(v_idx);
        pkt.write_interleaved(&mut octx).unwrap();
    }

    if let (Some(idx), Some(samples), Some(dst_tb)) = (a_idx, pcm_samples, a_tb) {
        let chunk = (sample_rate / 50) as usize; // 20 ms chunks
        let start_sample =
            ((audio_start_ms as f64 / 1000.0) * f64::from(sample_rate)).round() as i64;
        for (c_idx, slice) in samples.chunks(chunk).enumerate() {
            let mut bytes = Vec::with_capacity(slice.len() * 2);
            for &s in slice {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            let mut apkt = ffmpeg::Packet::copy(&bytes);
            let pts = start_sample + (c_idx * chunk) as i64;
            apkt.set_pts(Some(pts));
            apkt.set_dts(Some(pts));
            apkt.set_duration(slice.len() as i64);
            apkt.rescale_ts(ffmpeg::Rational(1, sample_rate as i32), dst_tb);
            apkt.set_stream(idx);
            apkt.write_interleaved(&mut octx).unwrap();
        }
    }
    octx.write_trailer().unwrap();
}

fn sine_pcm(sample_rate: u32, secs: f64, freq_hz: f64) -> Vec<i16> {
    let n = (f64::from(sample_rate) * secs).round() as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(sample_rate);
            (0.6 * (2.0 * std::f64::consts::PI * freq_hz * t).sin() * 32_767.0).round() as i16
        })
        .collect()
}

#[test]
fn single_file_nonzero_origin_rebases_audio_to_video_start() {
    let dir = tempfile::tempdir().unwrap();
    let offset_mkv = dir.path().join("offset10.mkv");
    let neg_ts = dir.path().join("neg_start.ts");

    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=600:sample_rate=48000:duration=2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        "-output_ts_offset",
        "10",
        offset_mkv.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=900:sample_rate=48000:duration=2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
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

    for (name, src, expected_hz) in [
        ("out_offset.mp4", &offset_mkv, 600.0),
        ("out_neg.mp4", &neg_ts, 900.0),
    ] {
        let out = dir.path().join(name);
        encode_with_audio(
            &out,
            Container::Mp4,
            (30, 1),
            60,
            vec![src.clone()],
            ProcessingWindow::full(),
        )
        .unwrap();
        let pkts = inspect_audio_packets(&out);
        assert_strictly_monotonic_dts(&pkts, name);
        assert!(
            pkts[0].2.abs() < 0.05,
            "{name}: first audio PTS should rebase near 0.0s, got {}",
            pkts[0].2
        );
        let last_s = pkts.last().unwrap().2;
        assert!(
            last_s > 1.8 && last_s < 2.1,
            "{name}: expected ~2.0s audio span, got {last_s}"
        );
        assert!(
            (tone_hz_in(&out, "0.5", "0.4") - expected_hz).abs() < 25.0,
            "{name}: tone mismatch"
        );
    }
}

#[test]
fn chained_audio_stitches_overlaps_margins_and_coarse_mkv_monotonically() {
    let dir = tempfile::tempdir().unwrap();
    let sr = 48_000u32;

    // 1. Overlapping AAC chapters (2.2s audio in 2.0s video ch0 + 0-start ch1) in both MP4 and MKV.
    let c0_aac = dir.path().join("ov_c0.mkv");
    let c1_aac = dir.path().join("ov_c1.mkv");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=500:sample_rate=48000:duration=2.2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        c0_aac.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1100:sample_rate=48000:duration=2.0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        c1_aac.to_str().unwrap(),
    ]);
    for (name, container) in [("ov.mp4", Container::Mp4), ("ov.mkv", Container::Mkv)] {
        let out = dir.path().join(name);
        encode_with_audio(
            &out,
            container,
            (30, 1),
            120,
            vec![c0_aac.clone(), c1_aac.clone()],
            ProcessingWindow::full(),
        )
        .unwrap();
        let pkts = inspect_audio_packets(&out);
        assert_strictly_monotonic_dts(&pkts, name);
        assert!((tone_hz_in(&out, "0.5", "0.4") - 500.0).abs() < 25.0);
        assert!((tone_hz_in(&out, "2.6", "0.4") - 1100.0).abs() < 25.0);
    }

    // 2. Negative lead across audible chapters: ch0 audio [0, 1.9s), ch1 audio [-0.1s, 1.9s).
    let pcm_440 = sine_pcm(sr, 4.0, 440.0);
    let s2 = 2 * sr as usize;
    let d100 = sr as usize / 10;
    let lead_c0 = dir.path().join("lead_c0.mkv");
    let lead_c1 = dir.path().join("lead_c1.mkv");
    write_pcm_av_mkv(&lead_c0, 60, Some(&pcm_440[0..(s2 - d100)]), 0, sr);
    write_pcm_av_mkv(
        &lead_c1,
        60,
        Some(&pcm_440[(s2 - d100)..(2 * s2 - d100)]),
        -100,
        sr,
    );
    let lead_out = dir.path().join("lead_out.mkv");
    encode_with_audio(
        &lead_out,
        Container::Mkv,
        (30, 1),
        120,
        vec![lead_c0.clone(), lead_c1.clone()],
        ProcessingWindow::full(),
    )
    .unwrap();
    let lead_pkts = inspect_audio_packets(&lead_out);
    assert_strictly_monotonic_dts(&lead_pkts, "lead_out");
    // Boundary window [1.90, 2.00) must be populated from ch1's negative lead (no dropout).
    assert!(
        lead_pkts.iter().any(|p| p.2 >= 1.90 && p.2 < 1.98),
        "expected ch1 negative-lead packets in [1.90, 1.98)"
    );
    assert!((tone_hz_in(&lead_out, "1.85", "0.25") - 440.0).abs() < 25.0);

    // Window ending right on the boundary [1.0, 2.0) must still pull ch1's [-0.1, 0.0) lead.
    let lead_edge = dir.path().join("lead_edge.mkv");
    encode_with_audio(
        &lead_edge,
        Container::Mkv,
        (30, 1),
        30,
        vec![lead_c0, lead_c1],
        ProcessingWindow::new(1.0, Some(2.0)).unwrap(),
    )
    .unwrap();
    let edge_pkts = inspect_audio_packets(&lead_edge);
    assert_strictly_monotonic_dts(&edge_pkts, "lead_edge");
    assert!(
        edge_pkts.last().unwrap().2 >= 0.94,
        "expected boundary-end window to keep ch1 lead up to ~0.98s, got {}",
        edge_pkts.last().unwrap().2
    );

    // 3. Trailing overrun in zero-start MKV: ch0 has 60 video frames (2.0s) + 2.1s audio,
    // ch1 has 60 video frames (2.0s) + audio starting at +0.1s.
    let over_c0 = dir.path().join("over_c0.mkv");
    let over_c1 = dir.path().join("over_c1.mkv");
    write_pcm_av_mkv(&over_c0, 60, Some(&pcm_440[0..(s2 + d100)]), 0, sr);
    write_pcm_av_mkv(&over_c1, 60, Some(&pcm_440[(s2 + d100)..(2 * s2)]), 100, sr);
    let over_out = dir.path().join("over_out.mkv");
    encode_with_audio(
        &over_out,
        Container::Mkv,
        (30, 1),
        120,
        vec![over_c0.clone(), over_c1.clone()],
        ProcessingWindow::full(),
    )
    .unwrap();
    let over_pkts = inspect_audio_packets(&over_out);
    assert_strictly_monotonic_dts(&over_pkts, "over_out");
    assert!(
        over_pkts.iter().any(|p| p.2 >= 2.00 && p.2 < 2.08),
        "expected ch0 overrun packets in [2.00, 2.08)"
    );
    assert!((tone_hz_in(&over_out, "1.95", "0.25") - 440.0).abs() < 25.0);

    // Window starting right on the boundary [2.0, 3.0) must still pull ch0's [2.0, 2.1) overrun.
    let over_edge = dir.path().join("over_edge.mkv");
    encode_with_audio(
        &over_edge,
        Container::Mkv,
        (30, 1),
        30,
        vec![over_c0, over_c1],
        ProcessingWindow::new(2.0, Some(3.0)).unwrap(),
    )
    .unwrap();
    let over_edge_pkts = inspect_audio_packets(&over_edge);
    assert_strictly_monotonic_dts(&over_edge_pkts, "over_edge");
    assert!(
        over_edge_pkts[0].2 < 0.05,
        "expected boundary-start window to pull ch0 overrun near 0.0s, got {}",
        over_edge_pkts[0].2
    );
}

#[test]
fn chained_edit_list_mp4_and_offset_mkv_preserve_exact_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let full_mp4 = dir.path().join("full.mp4");
    let edit_mp4 = dir.path().join("editlist.mp4");
    let offset_mkv = dir.path().join("offset10.mkv");

    // 3.0s video + 400 Hz audio -> edit-list trim at -ss 0.5 yields 2.5s displayed (75 frames).
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=400:sample_rate=48000:duration=3",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-g",
        "30",
        "-c:a",
        "aac",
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
        edit_mp4.to_str().unwrap(),
    ]);
    // 2.0s video + 1200 Hz audio starting at +10.0s in MKV.
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1200:sample_rate=48000:duration=2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        "-output_ts_offset",
        "10",
        offset_mkv.to_str().unwrap(),
    ]);

    let out = dir.path().join("edit_plus_offset.mp4");
    encode_with_audio(
        &out,
        Container::Mp4,
        (30, 1),
        135, // 75 + 60 frames = 4.5s
        vec![edit_mp4, offset_mkv],
        ProcessingWindow::full(),
    )
    .unwrap();
    let pkts = inspect_audio_packets(&out);
    assert_strictly_monotonic_dts(&pkts, "edit_plus_offset");
    // Chapter 0 covers [0.0, 2.5) @ 400 Hz; chapter 1 must start at 2.5s (not 3.0s or 12.5s) @ 1200 Hz.
    assert!((tone_hz_in(&out, "1.0", "0.4") - 400.0).abs() < 25.0);
    assert!((tone_hz_in(&out, "2.65", "0.3") - 1200.0).abs() < 30.0);
    let last_s = pkts.last().unwrap().2;
    assert!(
        last_s > 4.3 && last_s < 4.6,
        "expected ~4.5s combined audio, got {last_s}"
    );
}

#[test]
fn chained_audio_rejects_incompatible_parameters_and_omits_silent_windows() {
    let dir = tempfile::tempdir().unwrap();
    let aac_48k_mono = dir.path().join("aac_48k_mono.mp4");
    let aac_44k_mono = dir.path().join("aac_44k_mono.mp4");
    let aac_48k_stereo = dir.path().join("aac_48k_stereo.mp4");
    let pcm_48k_mono = dir.path().join("pcm_48k_mono.mkv");
    let silent = dir.path().join("silent.mp4");

    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=500:sample_rate=48000:duration=1",
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        aac_48k_mono.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=500:sample_rate=44100:duration=1",
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        aac_44k_mono.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=500:sample_rate=48000:duration=1",
        "-ac",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        aac_48k_stereo.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=500:sample_rate=48000:duration=1",
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "pcm_s16le",
        pcm_48k_mono.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        silent.to_str().unwrap(),
    ]);

    for (label, bad_ch1) in [
        ("sample_rate", &aac_44k_mono),
        ("channels", &aac_48k_stereo),
        ("codec", &pcm_48k_mono),
    ] {
        let out = dir.path().join(format!("reject_{label}.mp4"));
        let res = encode_with_audio(
            &out,
            Container::Mp4,
            (30, 1),
            60,
            vec![aac_48k_mono.clone(), bad_ch1.clone()],
            ProcessingWindow::full(),
        );
        assert!(
            matches!(res, Err(EncodeError::InvalidConfig(_))),
            "{label}: expected InvalidConfig, got {res:?}"
        );
        assert!(!out.exists(), "{label}: must fail before creating output");
    }

    // Window starting cleanly inside a trailing silent chapter must not add a phantom audio stream.
    let silent_win = dir.path().join("silent_window.mp4");
    encode_with_audio(
        &silent_win,
        Container::Mp4,
        (30, 1),
        22,
        vec![aac_48k_mono, silent],
        ProcessingWindow::from_start(1.25).unwrap(),
    )
    .unwrap();
    let ictx = ffmpeg::format::input(&silent_win).unwrap();
    assert!(
        ictx.streams().best(ffmpeg::media::Type::Audio).is_none(),
        "expected no audio stream when window covers only silent chapter"
    );
}

#[test]
fn coarse_mkv_sub_ms_packets_and_unbounded_preroll_and_compatible_windows() {
    let dir = tempfile::tempdir().unwrap();
    let sr = 48_000u32;

    // 1. Sub-1ms PCM packets (24 samples = 0.5 ms per packet) muxed to MKV (1/1000 time base)
    // must keep all 2,000 packets (48,000 samples) without dropping equal-DTS ticks.
    let sub_ms = dir.path().join("sub_ms.mkv");
    {
        ffmpeg::init().unwrap();
        let mut octx = ffmpeg::format::output_as(&sub_ms, "matroska").unwrap();
        let vcodec = ffmpeg::encoder::find_by_name("ffv1").unwrap();
        let mut vctx = ffmpeg::codec::context::Context::new_with_codec(vcodec)
            .encoder()
            .video()
            .unwrap();
        vctx.set_width(64);
        vctx.set_height(64);
        vctx.set_format(ffmpeg::format::Pixel::YUV420P);
        vctx.set_time_base(ffmpeg::Rational(1, 30));
        vctx.set_frame_rate(Some(ffmpeg::Rational(30, 1)));
        let mut venc = vctx.open().unwrap();
        let v_idx = {
            let mut vst = octx.add_stream(vcodec).unwrap();
            vst.set_parameters(&venc);
            vst.set_time_base(ffmpeg::Rational(1, 30));
            vst.set_rate(ffmpeg::Rational(30, 1));
            vst.set_avg_frame_rate(ffmpeg::Rational(30, 1));
            vst.index()
        };
        let acodec = ffmpeg::encoder::find(ffmpeg::codec::Id::PCM_S16LE).unwrap();
        let mut ast = octx.add_stream(acodec).unwrap();
        let mut actx = ffmpeg::codec::context::Context::new_with_codec(acodec)
            .encoder()
            .audio()
            .unwrap();
        actx.set_rate(sr as i32);
        actx.set_format(ffmpeg::format::Sample::I16(
            ffmpeg::format::sample::Type::Packed,
        ));
        actx.set_channel_layout(ffmpeg::ChannelLayout::MONO);
        actx.set_time_base(ffmpeg::Rational(1, sr as i32));
        let aenc = actx.open().unwrap();
        ast.set_parameters(&aenc);
        ast.set_time_base(ffmpeg::Rational(1, sr as i32));
        let a_idx = ast.index();
        octx.write_header().unwrap();
        let v_tb = octx.stream(v_idx).unwrap().time_base();
        let a_tb = octx.stream(a_idx).unwrap().time_base();

        for i in 0..30usize {
            let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, 64, 64);
            frame.data_mut(0).fill(128);
            frame.data_mut(1).fill(128);
            frame.data_mut(2).fill(128);
            frame.set_pts(Some(i as i64));
            venc.send_frame(&frame).unwrap();
            let mut pkt = ffmpeg::Packet::empty();
            while venc.receive_packet(&mut pkt).is_ok() {
                pkt.set_duration(1);
                pkt.rescale_ts(ffmpeg::Rational(1, 30), v_tb);
                pkt.set_stream(v_idx);
                pkt.write_interleaved(&mut octx).unwrap();
            }
        }
        venc.send_eof().unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        while venc.receive_packet(&mut pkt).is_ok() {
            pkt.set_duration(1);
            pkt.rescale_ts(ffmpeg::Rational(1, 30), v_tb);
            pkt.set_stream(v_idx);
            pkt.write_interleaved(&mut octx).unwrap();
        }
        let samples = sine_pcm(sr, 1.0, 500.0);
        for (c_idx, slice) in samples.chunks(24).enumerate() {
            let mut bytes = Vec::with_capacity(slice.len() * 2);
            for &s in slice {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            let mut apkt = ffmpeg::Packet::copy(&bytes);
            let pts = (c_idx * 24) as i64;
            apkt.set_pts(Some(pts));
            apkt.set_dts(Some(pts));
            apkt.set_duration(slice.len() as i64);
            apkt.rescale_ts(ffmpeg::Rational(1, sr as i32), a_tb);
            apkt.set_stream(a_idx);
            apkt.write_interleaved(&mut octx).unwrap();
        }
        octx.write_trailer().unwrap();
    }
    for (name, container, check_strict) in [
        ("sub_ms_out.mkv", Container::Mkv, false),
        ("sub_ms_out.mov", Container::Mov, true),
    ] {
        let sub_ms_out = dir.path().join(name);
        encode_with_audio(
            &sub_ms_out,
            container,
            (30, 1),
            30,
            vec![sub_ms.clone()],
            ProcessingWindow::full(),
        )
        .unwrap();
        let sub_pkts = inspect_audio_packets(&sub_ms_out);
        if check_strict {
            assert_strictly_monotonic_dts(&sub_pkts, name);
        } else {
            assert_eq!(
                sub_pkts.len(),
                2_000,
                "{name}: must preserve all 2,000 sub-ms packets without dropping quantized ticks"
            );
        }
        // Verify full decoded PCM sample count (MOV coalesces PCM packets into sample chunks).
        let dec = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(&sub_ms_out)
            .args(["-vn", "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1"])
            .output()
            .unwrap();
        assert!(dec.status.success());
        assert_eq!(
            dec.stdout.len() / 2,
            48_000,
            "{name}: must preserve all 48,000 decoded PCM samples"
        );
    }

    // 2. Single-file MKV with video starting at +1.0s and PCM audio starting at 0.0s must
    // drop the pre-video [-1.0, 0.0) audio rather than stretching a 2s output to 3s.
    let pre_audio = dir.path().join("pre_audio.mkv");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=500:sample_rate=48000:duration=3",
        "-filter_complex",
        "[0:v]setpts=PTS+1/TB[v]",
        "-map",
        "[v]",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "pcm_s16le",
        pre_audio.to_str().unwrap(),
    ]);
    let pre_out = dir.path().join("pre_audio_out.mkv");
    encode_with_audio(
        &pre_out,
        Container::Mkv,
        (30, 1),
        60,
        vec![pre_audio],
        ProcessingWindow::full(),
    )
    .unwrap();
    let pre_pkts = inspect_audio_packets(&pre_out);
    assert!(!pre_pkts.is_empty());
    assert!(
        pre_pkts[0].2 >= -0.05 && pre_pkts[0].2 < 0.05,
        "pre-video audio must be clipped to ~0.0s, got {}",
        pre_pkts[0].2
    );
    assert!(
        pre_pkts.last().unwrap().2 < 2.1,
        "output audio must span ~2.0s (not 3.0s), got {}",
        pre_pkts.last().unwrap().2
    );

    // 3. Compatible windows on incompatible adjacent chapters ([0, 0.75) and [1.25, 2.0) on
    // [48k 1s, 44.1k 1s]) must succeed instead of failing on the 0.5s boundary margin.
    let c48 = dir.path().join("win_48k.mp4");
    let c44 = dir.path().join("win_44k.mp4");
    for (p, rate, freq) in [(&c48, "48000", "500"), (&c44, "44100", "1000")] {
        run_ffmpeg(&[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=1",
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency={freq}:sample_rate={rate}:duration=1"),
            "-ac",
            "1",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            p.to_str().unwrap(),
        ]);
    }
    let early_win = dir.path().join("early_win.mp4");
    encode_with_audio(
        &early_win,
        Container::Mp4,
        (30, 1),
        23,
        vec![c48.clone(), c44.clone()],
        ProcessingWindow::new(0.0, Some(0.75)).unwrap(),
    )
    .unwrap();
    assert!((tone_hz_in(&early_win, "0.2", "0.3") - 500.0).abs() < 25.0);

    let late_win = dir.path().join("late_win.mp4");
    encode_with_audio(
        &late_win,
        Container::Mp4,
        (30, 1),
        23,
        vec![c48.clone(), c44.clone()],
        ProcessingWindow::new(1.25, Some(2.0)).unwrap(),
    )
    .unwrap();
    assert!((tone_hz_in(&late_win, "0.2", "0.3") - 1000.0).abs() < 30.0);

    // Accumulated 30 + 35 frames at 30 fps (`2.166666666666667` vs `65/30 = 2.1666666666666665`)
    // must not misclassify chapter 2 as nominally intersecting a window starting at frame 65.
    let c48_35f = dir.path().join("win_48k_35f.mp4");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=500:sample_rate=48000:duration=1.166667",
        "-frames:v",
        "35",
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        c48_35f.to_str().unwrap(),
    ]);
    let f65_win = dir.path().join("f65_win.mp4");
    encode_with_audio(
        &f65_win,
        Container::Mp4,
        (30, 1),
        30,
        vec![c48, c48_35f, c44],
        ProcessingWindow::from_start(65.0 / 30.0).unwrap(),
    )
    .unwrap();
    assert!((tone_hz_in(&f65_win, "0.2", "0.4") - 1000.0).abs() < 30.0);

    // 4. Ordinary AAC MP4 initial priming packet must be preserved so sample 0 decodes at full RMS.
    let aac_src = dir.path().join("aac_priming_src.mp4");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.65*sin(2*PI*1000*t):s=48000:d=1",
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        aac_src.to_str().unwrap(),
    ]);
    let aac_copy = dir.path().join("aac_priming_copy.mp4");
    encode_with_audio(
        &aac_copy,
        Container::Mp4,
        (30, 1),
        30,
        vec![aac_src.clone()],
        ProcessingWindow::full(),
    )
    .unwrap();
    let decode_first_512 = |p: &Path| -> Vec<f32> {
        let dec = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(p)
            .args(["-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"])
            .output()
            .unwrap();
        assert!(dec.status.success());
        dec.stdout
            .chunks_exact(4)
            .take(512)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let ref_512 = decode_first_512(&aac_src);
    let copy_512 = decode_first_512(&aac_copy);
    assert_eq!(ref_512.len(), 512);
    assert_eq!(copy_512.len(), 512);
    let max_diff = ref_512
        .iter()
        .zip(&copy_512)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let copy_rms = (copy_512
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        / copy_512.len() as f64)
        .sqrt();
    assert!(
        copy_rms > 0.35 && max_diff < 1e-4,
        "initial AAC MDCT priming must match source (rms={copy_rms:.3}, max_diff={max_diff:.6})"
    );
}

#[cfg(unix)]
#[test]
fn non_seekable_fifo_window_and_chained_one_shot_fifos_succeed() {
    use std::io::Write;
    use std::thread;

    let dir = tempfile::tempdir().unwrap();
    let five_s = dir.path().join("five_s.mkv");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=700:sample_rate=48000:duration=5",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-g",
        "30",
        "-c:a",
        "aac",
        five_s.to_str().unwrap(),
    ]);
    let five_bytes = std::fs::read(&five_s).unwrap();

    // 1. Non-seekable single FIFO with window [2.0, 3.0) must not seek-skip past 2.0s.
    let fifo_win = dir.path().join("win.mkv.fifo");
    let st = Command::new("mkfifo").arg(&fifo_win).status().unwrap();
    assert!(st.success());
    let writer_path = fifo_win.clone();
    let writer_bytes = five_bytes.clone();
    let writer = thread::spawn(move || {
        if let Ok(mut f) = std::fs::OpenOptions::new().write(true).open(&writer_path) {
            let _ = f.write_all(&writer_bytes);
        }
    });
    let win_out = dir.path().join("fifo_win_out.mp4");
    encode_with_audio(
        &win_out,
        Container::Mp4,
        (30, 1),
        30,
        vec![fifo_win],
        ProcessingWindow::new(2.0, Some(3.0)).unwrap(),
    )
    .unwrap();
    let _ = writer.join();
    let win_pkts = inspect_audio_packets(&win_out);
    assert!(
        win_pkts[0].2 < 0.05,
        "non-seekable FIFO [2.0, 3.0) must preserve audio from ~0.0s, got {}",
        win_pkts[0].2
    );
    assert!((tone_hz_in(&win_out, "0.1", "0.4") - 700.0).abs() < 25.0);

    // 2. Chained one-shot FIFOs driven by a single sequential producer (writes FIFO 0 to EOF
    // including trailing audio overrun past video duration before opening FIFO 1) must drain
    // FIFO 0 to EOF and close it before opening FIFO 1 without deadlocking.
    let c0_src = dir.path().join("f_c0.mp4");
    let c1_src = dir.path().join("f_c1.mp4");
    for (p, freq, dur) in [(&c0_src, "450", "1.4"), (&c1_src, "950", "1.0")] {
        run_ffmpeg(&[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=1",
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency={freq}:sample_rate=48000:duration={dur}"),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            p.to_str().unwrap(),
        ]);
    }
    let b0 = std::fs::read(&c0_src).unwrap();
    let b1 = std::fs::read(&c1_src).unwrap();
    let fifo0 = dir.path().join("ch0.mp4.fifo");
    let fifo1 = dir.path().join("ch1.mp4.fifo");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo0)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("mkfifo")
            .arg(&fifo1)
            .status()
            .unwrap()
            .success()
    );

    let p0 = fifo0.clone();
    let p1 = fifo1.clone();
    let seq_writer = thread::spawn(move || {
        let mut f0 = std::fs::OpenOptions::new().write(true).open(&p0).unwrap();
        f0.write_all(&b0).unwrap();
        drop(f0);
        let mut f1 = std::fs::OpenOptions::new().write(true).open(&p1).unwrap();
        f1.write_all(&b1).unwrap();
    });
    let chain_out = dir.path().join("fifo_chain_out.mp4");
    encode_with_audio(
        &chain_out,
        Container::Mp4,
        (30, 1),
        60,
        vec![fifo0, fifo1],
        ProcessingWindow::full(),
    )
    .unwrap();
    seq_writer.join().unwrap();
    assert!((tone_hz_in(&chain_out, "0.2", "0.4") - 450.0).abs() < 25.0);
    assert!((tone_hz_in(&chain_out, "1.2", "0.4") - 950.0).abs() < 25.0);
}

#[test]
fn chained_audio_handles_vfr_cadence_fragmented_sidx_and_truncated_faststart() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Silent 120-frame VFR MP4 with base rate 60 fps and avg rate 30 fps must advance the
    // timeline by 4.0s (not 2.0s from picking r_frame_rate=60).
    let vfr_silent = dir.path().join("vfr_silent.mp4");
    let audible_ch1 = dir.path().join("audible_ch1.mp4");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30",
        "-vf",
        "settb=1/60,setpts='2*N-eq(N,10)'",
        "-fps_mode",
        "passthrough",
        "-enc_time_base",
        "1/60",
        "-frames:v",
        "120",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        vfr_silent.to_str().unwrap(),
    ]);
    {
        let ictx = ffmpeg::format::input(&vfr_silent).unwrap();
        let vs = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
        assert_eq!(
            vs.rate(),
            ffmpeg::Rational(60, 1),
            "fixture must expose 60 fps base rate"
        );
        assert_eq!(
            vs.avg_frame_rate(),
            ffmpeg::Rational(30, 1),
            "fixture must expose 30 fps average rate"
        );
        assert_eq!(vs.frames(), 120);
    }
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=700:sample_rate=48000:duration=1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        audible_ch1.to_str().unwrap(),
    ]);

    let vfr_full = dir.path().join("vfr_full.mp4");
    encode_with_audio(
        &vfr_full,
        Container::Mp4,
        (30, 1),
        150,
        vec![vfr_silent.clone(), audible_ch1.clone()],
        ProcessingWindow::full(),
    )
    .unwrap();
    let vfr_pkts = inspect_audio_packets(&vfr_full);
    assert_strictly_monotonic_dts(&vfr_pkts, "vfr_full");
    assert!(
        vfr_pkts[0].2 >= 3.95 && vfr_pkts[0].2 <= 4.05,
        "VFR silent chapter must advance timeline by 4.0s, got first audio at {:.3}s",
        vfr_pkts[0].2
    );
    assert!((tone_hz_in(&vfr_full, "4.2", "0.4") - 700.0).abs() < 25.0);

    let vfr_early = dir.path().join("vfr_early.mp4");
    encode_with_audio(
        &vfr_early,
        Container::Mp4,
        (30, 1),
        90,
        vec![vfr_silent, audible_ch1.clone()],
        ProcessingWindow::new(0.0, Some(3.0)).unwrap(),
    )
    .unwrap();
    assert!(
        ffmpeg::format::input(&vfr_early)
            .unwrap()
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .is_none(),
        "[0, 3.0) inside 4.0s silent VFR chapter must not leak chapter 1 audio"
    );

    // 2. Fragmented 31-frame silent MP4 (GOP 30 + global_sidx) exposes a partial 30-entry index:
    // must not trust the partial index as 1.0s and leak chapter 1 into [0, 31/30).
    let frag_sidx = dir.path().join("frag_sidx.mp4");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30",
        "-frames:v",
        "31",
        "-g",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-movflags",
        "frag_keyframe+default_base_moof+global_sidx",
        frag_sidx.to_str().unwrap(),
    ]);
    {
        let ictx = ffmpeg::format::input(&frag_sidx).unwrap();
        let vs = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
        assert_eq!(
            vs.frames(),
            30,
            "fixture must exhibit partial 30-entry sidx index for 31 frames"
        );
    }

    let sidx_win = dir.path().join("sidx_win.mp4");
    encode_with_audio(
        &sidx_win,
        Container::Mp4,
        (30, 1),
        31,
        vec![frag_sidx.clone(), audible_ch1.clone()],
        ProcessingWindow::new(0.0, Some(31.0 / 30.0)).unwrap(),
    )
    .unwrap();
    assert!(
        ffmpeg::format::input(&sidx_win)
            .unwrap()
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .is_none(),
        "[0, 31/30) across 31-frame global_sidx silent chapter must not leak chapter 1 audio"
    );

    let sidx_full = dir.path().join("sidx_full.mp4");
    encode_with_audio(
        &sidx_full,
        Container::Mp4,
        (30, 1),
        61,
        vec![frag_sidx, audible_ch1.clone()],
        ProcessingWindow::full(),
    )
    .unwrap();
    let sidx_pkts = inspect_audio_packets(&sidx_full);
    assert_strictly_monotonic_dts(&sidx_pkts, "sidx_full");
    assert!(
        sidx_pkts[0].2 >= 31.0 / 30.0 - 0.015,
        "chapter 1 after 31-frame global_sidx chapter must start at ~31/30s (1.033s), got {:.4}s",
        sidx_pkts[0].2
    );

    // 3. Truncated faststart MP4 must reject its incomplete sample index rather than trusting
    // the full 3.0s moov duration.
    let full_fs = dir.path().join("full_faststart.mp4");
    let trunc_fs = dir.path().join("trunc_faststart.mp4");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=128x128:r=30",
        "-frames:v",
        "90",
        "-g",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-movflags",
        "+faststart",
        full_fs.to_str().unwrap(),
    ]);
    let full_bytes = std::fs::read(&full_fs).unwrap();
    std::fs::write(&trunc_fs, &full_bytes[..full_bytes.len() * 60 / 100]).unwrap();
    let readable_frames = {
        let mut ictx = ffmpeg::format::input(&trunc_fs).unwrap();
        let vs = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
        assert_eq!(
            vs.frames(),
            90,
            "truncated faststart moov still claims 90 frames"
        );
        let v_idx = vs.index();
        let mut n = 0usize;
        loop {
            let mut pkt = ffmpeg::Packet::empty();
            match pkt.read(&mut ictx) {
                Ok(()) if pkt.stream() == v_idx => {
                    // SAFETY: `pkt` owns a live `AVPacket`.
                    let corrupt = unsafe {
                        ((*ffmpeg::packet::Ref::as_ptr(&pkt)).flags
                            & ffmpeg::ffi::AV_PKT_FLAG_CORRUPT)
                            != 0
                    };
                    if !corrupt {
                        n += 1;
                    }
                }
                Ok(()) => {}
                Err(_) => break,
            }
        }
        n
    };
    assert!(
        (10..80).contains(&readable_frames),
        "expected partial readable frames in truncated faststart MP4, got {readable_frames}"
    );
    let expected_trunc_secs = readable_frames as f64 / 30.0;

    let trunc_out = dir.path().join("trunc_out.mp4");
    encode_with_audio(
        &trunc_out,
        Container::Mp4,
        (30, 1),
        readable_frames + 30,
        vec![trunc_fs, audible_ch1],
        ProcessingWindow::full(),
    )
    .unwrap();
    let trunc_pkts = inspect_audio_packets(&trunc_out);
    assert_strictly_monotonic_dts(&trunc_pkts, "trunc_out");
    assert!(
        (trunc_pkts[0].2 - expected_trunc_secs).abs() < 0.08,
        "chapter 1 after truncated faststart chapter must start near actual readable duration \
         {expected_trunc_secs:.3}s (not 3.0s), got {:.3}s",
        trunc_pkts[0].2
    );
}

#[cfg(unix)]
#[test]
fn non_seekable_skipped_and_silent_fifo_chapters_drain_to_eof() {
    use std::io::Write;
    use std::thread;

    let dir = tempfile::tempdir().unwrap();
    let silent_fs = dir.path().join("silent_big_fs.mp4");
    let ch0_fs = dir.path().join("ch0_big_fs.mp4");
    let ch1_fs = dir.path().join("ch1_big_fs.mp4");

    // Generate >128 KiB faststart MP4s (larger than the 64 KiB Linux pipe buffer) so dropping
    // any skipped/silent FIFO without draining to EOF deterministically triggers EPIPE.
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=256x256:r=30:d=1,noise=alls=40:allf=t",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "12",
        "-movflags",
        "+faststart",
        silent_fs.to_str().unwrap(),
    ]);
    for (p, freq) in [(&ch0_fs, "450"), (&ch1_fs, "950")] {
        run_ffmpeg(&[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=256x256:r=30:d=1,noise=alls=40:allf=t",
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency={freq}:sample_rate=48000:duration=1"),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "12",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            p.to_str().unwrap(),
        ]);
    }
    let silent_bytes = std::fs::read(&silent_fs).unwrap();
    let ch0_bytes = std::fs::read(&ch0_fs).unwrap();
    let ch1_bytes = std::fs::read(&ch1_fs).unwrap();
    assert!(
        silent_bytes.len() > 128 * 1024 && ch0_bytes.len() > 128 * 1024,
        "faststart fixtures must exceed OS pipe buffer"
    );

    let mkfifo = |name: &str| {
        let p = dir.path().join(name);
        assert!(Command::new("mkfifo").arg(&p).status().unwrap().success());
        p
    };

    // Case 1: Leading silent faststart FIFO followed by audible FIFO (`open_chained_streaming`).
    let f_s0 = mkfifo("lead_silent.mp4.fifo");
    let f_a1 = mkfifo("lead_audible.mp4.fifo");
    let (w0, w1, b0, b1) = (
        f_s0.clone(),
        f_a1.clone(),
        silent_bytes.clone(),
        ch1_bytes.clone(),
    );
    let writer = thread::spawn(move || {
        std::fs::OpenOptions::new()
            .write(true)
            .open(&w0)
            .unwrap()
            .write_all(&b0)
            .unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&w1)
            .unwrap()
            .write_all(&b1)
            .unwrap();
    });
    let out1 = dir.path().join("lead_silent_fifo_out.mp4");
    encode_with_audio(
        &out1,
        Container::Mp4,
        (30, 1),
        60,
        vec![f_s0, f_a1],
        ProcessingWindow::full(),
    )
    .unwrap();
    writer.join().unwrap();
    assert!((tone_hz_in(&out1, "1.2", "0.4") - 950.0).abs() < 25.0);

    // Case 2: Leading audible FIFO skipped before output window (`start = 1.25s`).
    let f_skip0 = mkfifo("skip_ch0.mp4.fifo");
    let f_skip1 = mkfifo("skip_ch1.mp4.fifo");
    let (w0, w1, b0, b1) = (
        f_skip0.clone(),
        f_skip1.clone(),
        ch0_bytes.clone(),
        ch1_bytes.clone(),
    );
    let writer = thread::spawn(move || {
        std::fs::OpenOptions::new()
            .write(true)
            .open(&w0)
            .unwrap()
            .write_all(&b0)
            .unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&w1)
            .unwrap()
            .write_all(&b1)
            .unwrap();
    });
    let out2 = dir.path().join("skip_window_fifo_out.mp4");
    encode_with_audio(
        &out2,
        Container::Mp4,
        (30, 1),
        23,
        vec![f_skip0, f_skip1],
        ProcessingWindow::from_start(1.25).unwrap(),
    )
    .unwrap();
    writer.join().unwrap();
    assert!((tone_hz_in(&out2, "0.1", "0.4") - 950.0).abs() < 25.0);

    // Case 3: Middle silent faststart FIFO skipped during `advance_segment`.
    let f_m0 = mkfifo("mid_ch0.mp4.fifo");
    let f_m1 = mkfifo("mid_silent.mp4.fifo");
    let f_m2 = mkfifo("mid_ch2.mp4.fifo");
    let (w0, w1, w2) = (f_m0.clone(), f_m1.clone(), f_m2.clone());
    let writer = thread::spawn(move || {
        for (p, bytes) in [(w0, ch0_bytes), (w1, silent_bytes), (w2, ch1_bytes)] {
            std::fs::OpenOptions::new()
                .write(true)
                .open(&p)
                .unwrap()
                .write_all(&bytes)
                .unwrap();
        }
    });
    let out3 = dir.path().join("mid_silent_fifo_out.mp4");
    encode_with_audio(
        &out3,
        Container::Mp4,
        (30, 1),
        90,
        vec![f_m0, f_m1, f_m2],
        ProcessingWindow::full(),
    )
    .unwrap();
    writer.join().unwrap();
    assert!((tone_hz_in(&out3, "0.2", "0.4") - 450.0).abs() < 25.0);
    assert!((tone_hz_in(&out3, "2.2", "0.4") - 950.0).abs() < 25.0);
}

#[test]
fn chained_http_206_mkv_stays_single_get_per_chapter() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::thread;

    let dir = tempfile::tempdir().unwrap();
    let ch0 = dir.path().join("http_ch0.mkv");
    let ch1 = dir.path().join("http_ch1.mkv");
    for (p, freq) in [(&ch0, "500"), (&ch1, "1100")] {
        run_ffmpeg(&[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=2",
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency={freq}:sample_rate=48000:duration=2"),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            p.to_str().unwrap(),
        ]);
    }
    let data0 = Arc::new(std::fs::read(&ch0).unwrap());
    let data1 = Arc::new(std::fs::read(&ch1).unwrap());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let ch0_gets = Arc::new(AtomicUsize::new(0));
    let ch1_gets = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));

    let (s_d0, s_d1, s_c0, s_c1, s_stop) = (
        data0,
        data1,
        ch0_gets.clone(),
        ch1_gets.clone(),
        stop.clone(),
    );
    let server = thread::spawn(move || {
        while let Ok((mut stream, _)) = listener.accept() {
            if s_stop.load(Ordering::Acquire) {
                break;
            }
            let mut req = [0u8; 4096];
            let n = stream.read(&mut req).unwrap_or(0);
            let req_str = String::from_utf8_lossy(&req[..n]);
            let first_line = req_str.lines().next().unwrap_or("");
            let (body, counter) = if first_line.contains("/ch0.mkv") {
                (&s_d0, &s_c0)
            } else if first_line.contains("/ch1.mkv") {
                (&s_d1, &s_c1)
            } else {
                continue;
            };
            let hit = counter.fetch_add(1, Ordering::AcqRel) + 1;
            if hit > 1 {
                // One-shot server: reject any second GET/range reopen immediately.
                let _ = stream.write_all(b"HTTP/1.1 410 Gone\r\nConnection: close\r\n\r\n");
                continue;
            }
            let len = body.len();
            let header = format!(
                "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\n\
                 Content-Range: bytes 0-{}/{len}\r\nContent-Length: {len}\r\n\
                 Connection: close\r\n\r\n",
                len - 1
            );
            if stream.write_all(header.as_bytes()).is_ok() {
                let _ = stream.write_all(body);
            }
        }
    });

    let out = dir.path().join("http_206_out.mp4");
    encode_with_audio(
        &out,
        Container::Mp4,
        (30, 1),
        120,
        vec![
            std::path::PathBuf::from(format!("http://{addr}/ch0.mkv")),
            std::path::PathBuf::from(format!("http://{addr}/ch1.mkv")),
        ],
        ProcessingWindow::full(),
    )
    .unwrap();

    stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    server.join().unwrap();

    assert_eq!(
        ch0_gets.load(Ordering::Acquire),
        1,
        "HTTP 206 ch0.mkv must be fetched with a single GET"
    );
    assert_eq!(
        ch1_gets.load(Ordering::Acquire),
        1,
        "HTTP 206 ch1.mkv must be fetched with a single GET"
    );
    assert!((tone_hz_in(&out, "0.5", "0.4") - 500.0).abs() < 25.0);
    assert!((tone_hz_in(&out, "2.5", "0.4") - 1100.0).abs() < 25.0);
}

#[test]
fn sub_ms_quarter_ms_pcm_in_mkv_copied_to_mov_preserves_all_48000_samples() {
    let dir = tempfile::tempdir().unwrap();
    let src_mkv = dir.path().join("pcm_12_samples.mkv");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=500:sample_rate=48000:duration=1",
        "-af",
        "asetnsamples=n=12:p=0",
        "-c:v",
        "ffv1",
        "-c:a",
        "pcm_s16le",
        src_mkv.to_str().unwrap(),
    ]);
    assert_eq!(
        inspect_audio_packets(&src_mkv).len(),
        4_000,
        "fixture must contain 4,000 quarter-millisecond PCM packets (4 per 1ms MKV tick)"
    );

    let out_mov = dir.path().join("pcm_12_samples_out.mov");
    encode_with_audio(
        &out_mov,
        Container::Mov,
        (30, 1),
        30,
        vec![src_mkv],
        ProcessingWindow::full(),
    )
    .unwrap();

    let pkts = inspect_audio_packets(&out_mov);
    assert_strictly_monotonic_dts(&pkts, "pcm_12_samples_out.mov");

    let dec = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&out_mov)
        .args(["-vn", "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1"])
        .output()
        .unwrap();
    assert!(dec.status.success());
    assert_eq!(
        dec.stdout.len() / 2,
        48_000,
        "48 kHz PCM with 4 packets per 1 ms MKV tick must decode all 48,000 samples in MOV"
    );
    assert!((tone_hz_in(&out_mov, "0.2", "0.5") - 500.0).abs() < 25.0);
}

#[test]
fn long_truncated_faststart_mp4_resolves_exact_in_bounds_duration_without_cap() {
    let dir = tempfile::tempdir().unwrap();
    let base_10s = dir.path().join("base_10s.mp4");
    let full_60k = dir.path().join("full_60k.mp4");
    let trunc_54k = dir.path().join("trunc_54k.mp4");
    let audible_ch1 = dir.path().join("audible_after_54k.mp4");

    // Build a 60,000-frame (2,000 s) 30 fps silent faststart MP4 quickly via stream-copy looping.
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=16x16:r=30:d=10",
        "-g",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        base_10s.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-stream_loop",
        "199",
        "-i",
        base_10s.to_str().unwrap(),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        full_60k.to_str().unwrap(),
    ]);

    // Truncate right before packet 54,001 (0-based index 54,000) -> 54,000 readable frames (1800.0 s).
    let cut_offset = {
        let ictx = ffmpeg::format::input(&full_60k).unwrap();
        let vs = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
        assert_eq!(vs.frames(), 60_000, "fixture must declare 60,000 frames");
        // SAFETY: `vs` borrows a live `AVStream` owned by `ictx`.
        unsafe {
            let st_ptr = vs.as_ptr().cast_mut();
            assert_eq!(
                ffmpeg::ffi::avformat_index_get_entries_count(st_ptr),
                60_000
            );
            let entry = ffmpeg::ffi::avformat_index_get_entry(st_ptr, 54_000);
            assert!(!entry.is_null());
            (*entry).pos as usize
        }
    };
    let full_bytes = std::fs::read(&full_60k).unwrap();
    assert!(cut_offset > 0 && cut_offset < full_bytes.len());
    std::fs::write(&trunc_54k, &full_bytes[..cut_offset]).unwrap();

    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=750:sample_rate=48000:duration=1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        audible_ch1.to_str().unwrap(),
    ]);

    // Exporting [1800, 1801) must place chapter 1 right at t=0.0s (not 2000.0s from stale moov).
    let out = dir.path().join("trunc_54k_window.mp4");
    encode_with_audio(
        &out,
        Container::Mp4,
        (30, 1),
        30,
        vec![trunc_54k, audible_ch1],
        ProcessingWindow::new(1800.0, Some(1801.0)).unwrap(),
    )
    .unwrap();
    let pkts = inspect_audio_packets(&out);
    assert_strictly_monotonic_dts(&pkts, "trunc_54k_window");
    assert!(
        pkts[0].2 < 0.05,
        "chapter 1 audio at [1800, 1801) must start near 0.0s, got {:.3}s",
        pkts[0].2
    );
    assert!((tone_hz_in(&out, "0.2", "0.4") - 750.0).abs() < 25.0);
}

#[test]
fn chained_bframe_edit_list_trims_match_visible_frames_without_drift() {
    let dir = tempfile::tempdir().unwrap();
    let make_trimmed = |name: &str, freq: &str, rate: &str| -> std::path::PathBuf {
        let full = dir.path().join(format!("{name}_full.mp4"));
        let trimmed = dir.path().join(format!("{name}_trim.mp4"));
        run_ffmpeg(&[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x64:r=30:d=10",
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency={freq}:sample_rate={rate}:duration=10"),
            "-ac",
            "1",
            "-c:v",
            "libx264",
            "-g",
            "60",
            "-c:a",
            "aac",
            full.to_str().unwrap(),
        ]);
        run_ffmpeg(&[
            "-y",
            "-ss",
            "3.2",
            "-i",
            full.to_str().unwrap(),
            "-t",
            "3",
            "-c",
            "copy",
            trimmed.to_str().unwrap(),
        ]);
        trimmed
    };

    let ch0 = make_trimmed("bf_ch0", "450", "48000");
    let ch1 = make_trimmed("bf_ch1", "900", "48000");
    let ch2 = make_trimmed("bf_ch2", "1350", "48000");
    let ch1_44k = make_trimmed("bf_ch1_44k", "1050", "44100");

    // Verify VideoDecoder (backing FileSource) decodes 92 visible frames (3.06667 s) on this
    // B-frame edit-list fixture while max non-discarded packet PTS end exceeds 92/30 s.
    let visible_frames = {
        let mut dec = reco_io::ffmpeg::decoder::VideoDecoder::open(&ch0).unwrap();
        let mut count = 0usize;
        while dec.next_frame().unwrap().is_some() {
            count += 1;
        }
        count
    };
    assert_eq!(
        visible_frames, 92,
        "B-frame -ss 3.2 -t 3 -c copy fixture must decode 92 visible frames"
    );
    {
        let mut ictx = ffmpeg::format::input(&ch0).unwrap();
        let vs = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
        let v_idx = vs.index();
        let tb_secs = f64::from(vs.time_base());
        let mut max_end = 0.0_f64;
        let mut saw_discard = false;
        for (s, pkt) in ictx.packets() {
            if s.index() != v_idx {
                continue;
            }
            // SAFETY: `pkt` owns a live `AVPacket`.
            let discard = unsafe {
                ((*ffmpeg::packet::Ref::as_ptr(&pkt)).flags & ffmpeg::ffi::AV_PKT_FLAG_DISCARD) != 0
            };
            if discard {
                saw_discard = true;
                continue;
            }
            if let Some(pts) = pkt.pts() {
                let dur = (pkt.duration() as f64 * tb_secs).max(1.0 / 30.0);
                max_end = max_end.max(pts as f64 * tb_secs + dur);
            }
        }
        assert!(saw_discard, "fixture must carry edit-list discard packets");
        assert!(
            max_end > visible_frames as f64 / 30.0 + 0.03,
            "fixture max non-discarded PTS end ({max_end:.5}s) must exceed visible span ({:.5}s)",
            visible_frames as f64 / 30.0
        );
    }

    // 1. Chain 3 B-frame edit-list chapters (3 * 92 = 276 frames = 9.200 s) and verify zero
    // cumulative boundary drift across chapter transitions at 92/30 (~3.067 s) and 184/30 (~6.133 s).
    let out_chain = dir.path().join("bf_chain.mp4");
    encode_with_audio(
        &out_chain,
        Container::Mp4,
        (30, 1),
        visible_frames * 3,
        vec![ch0.clone(), ch1, ch2],
        ProcessingWindow::full(),
    )
    .unwrap();
    let pkts = inspect_audio_packets(&out_chain);
    assert_strictly_monotonic_dts(&pkts, "bf_chain");
    // Check chapter 2's onset right after 184/30 (~6.133 s): with the old 3.133 s bug, chapter 2
    // wouldn't start until 6.267 s and the final audio would end near 9.33 s instead of ~9.14 s.
    assert!((tone_hz_in(&out_chain, "0.5", "0.4") - 450.0).abs() < 25.0);
    assert!((tone_hz_in(&out_chain, "3.15", "0.3") - 900.0).abs() < 30.0);
    assert!((tone_hz_in(&out_chain, "6.22", "0.3") - 1350.0).abs() < 35.0);
    let last_s = pkts.last().unwrap().2;
    assert!(
        last_s > 9.05 && last_s < 9.22,
        "expected ~9.14 s span (3 * 92/30 s) without cumulative B-frame drift, got {last_s:.3}s"
    );

    // 2. Window starting at frame 92 (92/30 s) on [48 kHz ch0, 44.1 kHz ch1] must skip ch0
    // cleanly rather than misclassifying ch0 as nominally intersecting the window.
    let out_f92 = dir.path().join("bf_from_f92.mp4");
    encode_with_audio(
        &out_f92,
        Container::Mp4,
        (30, 1),
        visible_frames,
        vec![ch0, ch1_44k],
        ProcessingWindow::from_start(visible_frames as f64 / 30.0).unwrap(),
    )
    .unwrap();
    let f92_pkts = inspect_audio_packets(&out_f92);
    assert_strictly_monotonic_dts(&f92_pkts, "bf_from_f92");
    assert!(
        f92_pkts[0].2 < 0.05,
        "frame-92 window must start ch1 audio near 0.0s, got {:.3}s",
        f92_pkts[0].2
    );
    assert!((tone_hz_in(&out_f92, "0.2", "0.4") - 1050.0).abs() < 30.0);
}

#[test]
fn windowed_http_206_10s_mkv_stays_single_get() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::thread;

    let dir = tempfile::tempdir().unwrap();
    let ten_s = dir.path().join("http_10s.mkv");
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=256x256:r=30:d=10",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=850:sample_rate=48000:duration=10",
        "-g",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        ten_s.to_str().unwrap(),
    ]);
    let data = Arc::new(std::fs::read(&ten_s).unwrap());
    assert!(
        data.len() > 128 * 1024,
        "10s 256x256 MKV fixture must exceed AVIO read buffer so seeking would trigger range GETs"
    );

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let single_gets = Arc::new(AtomicUsize::new(0));
    let chain_gets = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));

    let (s_data, s_single, s_chain, s_stop) =
        (data, single_gets.clone(), chain_gets.clone(), stop.clone());
    let server = thread::spawn(move || {
        while let Ok((mut stream, _)) = listener.accept() {
            if s_stop.load(Ordering::Acquire) {
                break;
            }
            let mut req = [0u8; 4096];
            let n = stream.read(&mut req).unwrap_or(0);
            let req_str = String::from_utf8_lossy(&req[..n]);
            let first_line = req_str.lines().next().unwrap_or("");
            let counter = if first_line.contains("/single.mkv") {
                &s_single
            } else if first_line.contains("/chain0.mkv") {
                &s_chain
            } else {
                continue;
            };
            let hit = counter.fetch_add(1, Ordering::AcqRel) + 1;
            if hit > 1 {
                let _ = stream.write_all(b"HTTP/1.1 410 Gone\r\nConnection: close\r\n\r\n");
                continue;
            }
            let len = s_data.len();
            let header = format!(
                "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\n\
                 Content-Range: bytes 0-{}/{len}\r\nContent-Length: {len}\r\n\
                 Connection: close\r\n\r\n",
                len - 1
            );
            if stream.write_all(header.as_bytes()).is_ok() {
                let _ = stream.write_all(&s_data);
            }
        }
    });

    // 1. Single HTTP 206 input with window [8, 9).
    let out_single = dir.path().join("http_10s_single_win.mp4");
    encode_with_audio(
        &out_single,
        Container::Mp4,
        (30, 1),
        30,
        vec![std::path::PathBuf::from(format!(
            "http://{addr}/single.mkv"
        ))],
        ProcessingWindow::new(8.0, Some(9.0)).unwrap(),
    )
    .unwrap();

    // 2. Chained HTTP 206 input with window [8, 9) inside chapter 0.
    let out_chain = dir.path().join("http_10s_chain_win.mp4");
    encode_with_audio(
        &out_chain,
        Container::Mp4,
        (30, 1),
        30,
        vec![
            std::path::PathBuf::from(format!("http://{addr}/chain0.mkv")),
            std::path::PathBuf::from(format!("http://{addr}/chain1_unused.mkv")),
        ],
        ProcessingWindow::new(8.0, Some(9.0)).unwrap(),
    )
    .unwrap();

    stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    server.join().unwrap();

    assert_eq!(
        single_gets.load(Ordering::Acquire),
        1,
        "windowed [8, 9) single HTTP 206 MKV must stay strictly single-GET"
    );
    assert_eq!(
        chain_gets.load(Ordering::Acquire),
        1,
        "windowed [8, 9) chained HTTP 206 MKV must stay strictly single-GET"
    );
    for (label, path) in [("single", &out_single), ("chain", &out_chain)] {
        let pkts = inspect_audio_packets(path);
        assert_strictly_monotonic_dts(&pkts, label);
        assert!(
            pkts[0].2 < 0.05,
            "{label}: windowed [8, 9) audio must start near 0.0s, got {:.3}s",
            pkts[0].2
        );
        assert!((tone_hz_in(path, "0.2", "0.4") - 850.0).abs() < 25.0);
    }
}

#[cfg(unix)]
#[test]
fn streaming_chain_fifo_applies_boundary_tolerance_at_frame_65() {
    use std::io::Write;
    use std::thread;

    let dir = tempfile::tempdir().unwrap();
    let c48_30f = dir.path().join("s_48k_30f.mp4");
    let c48_35f = dir.path().join("s_48k_35f.mp4");
    let c44_30f = dir.path().join("s_44k_30f.mp4");

    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=500:sample_rate=48000:duration=1",
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        c48_30f.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=500:sample_rate=48000:duration=1.166667",
        "-frames:v",
        "35",
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        c48_35f.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=30:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1000:sample_rate=44100:duration=1",
        "-ac",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        c44_30f.to_str().unwrap(),
    ]);

    // 1. Start boundary at 65.0/30.0 with the trailing 44.1 kHz chapter on a FIFO:
    // 1.0 + 35/30 = 2.166666666666667 > 65/30 = 2.1666666666666665 by 4.44e-16; streaming chain
    // must apply BOUNDARY_EPS_SECS to skip the preceding 48 kHz chapter cleanly.
    let fifo_44k = dir.path().join("tail_44k.mp4.fifo");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo_44k)
            .status()
            .unwrap()
            .success()
    );
    let b44 = std::fs::read(&c44_30f).unwrap();
    let w_fifo = fifo_44k.clone();
    let writer = thread::spawn(move || {
        std::fs::OpenOptions::new()
            .write(true)
            .open(&w_fifo)
            .unwrap()
            .write_all(&b44)
            .unwrap();
    });
    let out_start = dir.path().join("fifo_f65_start.mp4");
    encode_with_audio(
        &out_start,
        Container::Mp4,
        (30, 1),
        30,
        vec![c48_30f.clone(), c48_35f.clone(), fifo_44k],
        ProcessingWindow::from_start(65.0 / 30.0).unwrap(),
    )
    .unwrap();
    writer.join().unwrap();
    assert!((tone_hz_in(&out_start, "0.2", "0.4") - 1000.0).abs() < 30.0);

    // 2. End boundary at 65.0/30.0 with chapter 0 on a FIFO (forces streaming path) and an
    // incompatible 44.1 kHz chapter 2 after frame 65: must stop cleanly at 65/30 without opening ch2.
    let fifo_48k = dir.path().join("head_48k.mp4.fifo");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo_48k)
            .status()
            .unwrap()
            .success()
    );
    let b48 = std::fs::read(&c48_30f).unwrap();
    let w_fifo0 = fifo_48k.clone();
    let writer0 = thread::spawn(move || {
        std::fs::OpenOptions::new()
            .write(true)
            .open(&w_fifo0)
            .unwrap()
            .write_all(&b48)
            .unwrap();
    });
    let out_end = dir.path().join("fifo_f65_end.mp4");
    encode_with_audio(
        &out_end,
        Container::Mp4,
        (30, 1),
        65,
        vec![fifo_48k, c48_35f, c44_30f],
        ProcessingWindow::new(0.0, Some(65.0 / 30.0)).unwrap(),
    )
    .unwrap();
    writer0.join().unwrap();
    assert!((tone_hz_in(&out_end, "0.2", "0.4") - 500.0).abs() < 25.0);
    assert!((tone_hz_in(&out_end, "1.3", "0.4") - 500.0).abs() < 25.0);
}

#[test]
fn chained_quarter_ms_pcm_mkvs_copied_to_mov_decode_all_96000_samples_byte_identically() {
    let dir = tempfile::tempdir().unwrap();
    let ch0 = dir.path().join("pcm12_ch0.mkv");
    let ch1 = dir.path().join("pcm12_ch1.mkv");
    for (p, freq) in [(&ch0, "500"), (&ch1, "900")] {
        run_ffmpeg(&[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=1",
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency={freq}:sample_rate=48000:duration=1"),
            "-af",
            "asetnsamples=n=12:p=0",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            p.to_str().unwrap(),
        ]);
        assert_eq!(inspect_audio_packets(p).len(), 4_000);
    }

    let decode_raw_s16le = |p: &Path| -> Vec<u8> {
        let dec = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(p)
            .args(["-vn", "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1"])
            .output()
            .unwrap();
        assert!(
            dec.status.success(),
            "{}",
            String::from_utf8_lossy(&dec.stderr)
        );
        dec.stdout
    };
    let mut expected_pcm = decode_raw_s16le(&ch0);
    expected_pcm.extend_from_slice(&decode_raw_s16le(&ch1));
    assert_eq!(expected_pcm.len() / 2, 96_000);

    for (name, container, check_strict) in [
        ("pcm12_chain.mov", Container::Mov, true),
        ("pcm12_chain.mkv", Container::Mkv, false),
    ] {
        let out = dir.path().join(name);
        encode_with_audio(
            &out,
            container,
            (30, 1),
            60,
            vec![ch0.clone(), ch1.clone()],
            ProcessingWindow::full(),
        )
        .unwrap();
        let pkts = inspect_audio_packets(&out);
        if check_strict {
            assert_strictly_monotonic_dts(&pkts, name);
        } else {
            assert_eq!(pkts.len(), 8_000, "{name}: must keep all 8,000 packets");
        }
        let actual_pcm = decode_raw_s16le(&out);
        assert_eq!(
            actual_pcm.len() / 2,
            96_000,
            "{name}: chained 2 x 1s 12-sample PCM MKVs must decode all 96,000 samples"
        );
        assert_eq!(
            actual_pcm, expected_pcm,
            "{name}: decoded PCM samples must be byte-identical to concatenated inputs"
        );
    }
}
