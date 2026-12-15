//! Consolidated encoder pipeline integration tests: containers, HEVC `hvc1` tags,
//! container metadata, pixel/dimension fidelity, VFR/B-frame timing, and audio copy.

#![cfg(feature = "ffmpeg")]

mod common;

use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::fixtures::stereo_calibration;
use ffmpeg_next::{self as ffmpeg, Rescale};
use reco_core::sink::{OutputFrame, OutputSink, PixelFormat};
use reco_core::source::{FrameSet, FrameSource, SourceError, SourceFrame, SourceInfo, Yuv420pData};
use reco_io::ffmpeg::decoder::{DecodeBackend, VideoDecoder};
use reco_io::ffmpeg::encoder::{EncodeError, EncoderConfig, VideoEncoder};
use reco_io::output::{Codec, Container, Quality, QualityPreset};
use reco_io::{
    OutputGeometry, ProcessingWindow, ReplayConfig, StitchConfig, StitchHooks, StitchInput,
    run_stitch_job,
};

struct ConstantSource {
    size: (u32, u32),
    frames: usize,
    emitted: usize,
}

impl FrameSource for ConstantSource {
    fn info(&self) -> SourceInfo {
        SourceInfo {
            layout: reco_core::source::StreamLayout::separate(vec![self.size, self.size]),
            fps: 30.0,
            fps_rational: Some((30, 1)),
            total_frames: Some(self.frames as u64),
        }
    }

    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        if self.emitted >= self.frames {
            return Ok(None);
        }
        self.emitted += 1;
        let (w, h) = self.size;
        let img = Arc::new(Yuv420pData {
            size: (w, h),
            y: vec![180; (w * h) as usize],
            u: vec![128; (w * h / 4) as usize],
            v: vec![128; (w * h / 4) as usize],
        });
        Ok(Some(SourceFrame {
            images: FrameSet::Yuv420p(vec![img.clone(), img]),
            pts_us: Some((self.emitted as i64 - 1) * 33_333),
            capture: None,
        }))
    }
}

fn run_ffmpeg(args: &[&str], out: &Path) {
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin"])
        .args(args)
        .arg(out)
        .output()
        .expect("ffmpeg CLI");
    assert!(
        status.status.success(),
        "{}",
        String::from_utf8_lossy(&status.stderr)
    );
}

fn audio_packets_us(path: &Path) -> Vec<i64> {
    let mut input = ffmpeg::format::input(path).unwrap();
    input
        .packets()
        .filter_map(|(s, p)| {
            (s.parameters().medium() == ffmpeg::media::Type::Audio)
                .then(|| p.pts().unwrap().rescale(s.time_base(), (1, 1_000_000)))
        })
        .collect()
}

#[test]
fn container_override_hevc_hvc1_tag_and_metadata_comment() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Explicit container overrides misleading filename extension across all 5 containers.
    for container in [
        Container::Mp4,
        Container::Mp4Fragmented,
        Container::Mov,
        Container::Mkv,
        Container::Flv,
    ] {
        for filename in ["out.mp4", "out.mkv", "out"] {
            let path = dir.path().join(format!("{container:?}_{filename}"));
            let cfg = EncoderConfig {
                container,
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                ..Default::default()
            };
            let mut enc = VideoEncoder::new(&path, 64, 64, (30, 1).into(), &cfg).unwrap();
            for _ in 0..3 {
                enc.write_nv12_frame(&[128; 64 * 64 * 3 / 2], None).unwrap();
            }
            enc.finish().unwrap();
            drop(enc);

            let input = ffmpeg::format::input(&path).unwrap();
            match container {
                Container::Mp4 | Container::Mp4Fragmented => {
                    assert_eq!(input.metadata().get("major_brand"), Some("isom"));
                }
                Container::Mov => assert_eq!(input.metadata().get("major_brand"), Some("qt  ")),
                Container::Mkv => assert_eq!(input.format().name(), "matroska,webm"),
                Container::Flv => assert_eq!(input.format().name(), "flv"),
                _ => unreachable!(),
            }
            drop(input);

            let mut dec = VideoDecoder::open_software(&path).unwrap();
            for _ in 0..3 {
                let f = dec.next_frame().unwrap().unwrap();
                assert_eq!((f.width, f.height), (64, 64));
                assert!(f.y[32 * 64 + 32].abs_diff(128) <= 4);
            }
            assert!(dec.next_frame().unwrap().is_none());
        }
    }

    // 2. HEVC writes QuickTime-compatible `hvc1` tag on MP4/fMP4/MOV, never on MKV.
    if ffmpeg::encoder::find_by_name("libx265").is_some() {
        let hvc1 = u32::from_le_bytes(*b"hvc1");
        for rendered in [false, true] {
            for (container, filename, expect_hvc1) in [
                (Container::Mp4, "hevc.mp4", true),
                (Container::Mp4Fragmented, "hevc-frag.mp4", true),
                (Container::Mov, "hevc.mov", true),
                (Container::Mkv, "hevc-misleading.mp4", false),
            ] {
                let path = dir.path().join(format!("{rendered}_{filename}"));
                let cfg = EncoderConfig {
                    encoder_name: Some("libx265".into()),
                    codec: Some(Codec::HEVC),
                    preset: Some("ultrafast".into()),
                    container,
                    ..Default::default()
                };
                let mut enc = if rendered {
                    VideoEncoder::open_rendered(&path, 64, 64, (30, 1), &cfg).unwrap()
                } else {
                    VideoEncoder::new(&path, 64, 64, (30, 1).into(), &cfg).unwrap()
                };
                for _ in 0..3 {
                    enc.write_nv12_frame(&[128; 64 * 64 * 3 / 2], None).unwrap();
                }
                enc.finish().unwrap();
                drop(enc);

                let input = ffmpeg::format::input(&path).unwrap();
                let params = input
                    .streams()
                    .best(ffmpeg::media::Type::Video)
                    .unwrap()
                    .parameters();
                assert_eq!(params.id(), ffmpeg::codec::Id::HEVC);
                // SAFETY: `params` is live during inspection.
                let (tag, extra) = unsafe {
                    (
                        (*params.as_ptr()).codec_tag,
                        (*params.as_ptr()).extradata_size,
                    )
                };
                if expect_hvc1 {
                    assert_eq!(tag, hvc1, "{container:?} rendered={rendered}");
                    assert!(extra > 0);
                } else {
                    assert_ne!(tag, hvc1);
                }
            }
        }
    }

    // 3. Container `comment` metadata tag across VideoEncoder & run_stitch_job (omitted on unset/FLV/replay).
    let expected = serde_json::json!({ "reco_export": { "codec": "h264", "resolution": "64x64" } })
        .to_string();
    let expected_json: serde_json::Value = serde_json::from_str(&expected).unwrap();

    for (container, name, expect_tag) in [
        (Container::Mp4, "meta.mp4", true),
        (Container::Mp4Fragmented, "meta-frag.mp4", true),
        (Container::Mkv, "meta.mkv", true),
        (Container::Flv, "meta.flv", false),
    ] {
        let path = dir.path().join(name);
        let cfg = EncoderConfig {
            container,
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            gop_size: Some(2),
            metadata_comment: Some(expected.clone()),
            ..Default::default()
        };
        let mut enc = VideoEncoder::new(&path, 64, 64, (30, 1).into(), &cfg).unwrap();
        for _ in 0..3 {
            enc.write_nv12_frame(&[128; 64 * 64 * 3 / 2], None).unwrap();
        }
        enc.finish().unwrap();
        let ictx = ffmpeg::format::input(&path).unwrap();
        if expect_tag {
            let meta = ictx.metadata();
            let actual = meta.get("comment").expect("comment tag");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(actual).unwrap(),
                expected_json
            );
        } else {
            assert_eq!(ictx.metadata().get("comment"), None);
        }
    }

    let no_comment = dir.path().join("no-comment.mp4");
    let mut enc = VideoEncoder::new(
        &no_comment,
        64,
        64,
        (30, 1).into(),
        &EncoderConfig {
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            ..Default::default()
        },
    )
    .unwrap();
    enc.write_nv12_frame(&[128; 64 * 64 * 3 / 2], None).unwrap();
    enc.finish().unwrap();
    assert_eq!(
        ffmpeg::format::input(&no_comment)
            .unwrap()
            .metadata()
            .get("comment"),
        None
    );

    for (container, filename, with_replay) in [
        (Container::Mp4, "stitch-meta.mp4", true),
        (Container::Mp4Fragmented, "stitch-meta-frag.mp4", false),
        (Container::Mkv, "stitch-meta.mkv", false),
    ] {
        let stitch_out = dir.path().join(filename);
        let replay_out = dir.path().join("stitch-meta.replay.mkv");
        let res = run_stitch_job(
            StitchInput::supplied(ConstantSource {
                size: (64, 64),
                frames: 3,
                emitted: 0,
            }),
            stereo_calibration(64, 64).into(),
            &stitch_out,
            StitchConfig {
                cpu_stitch: true,
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                container: Some(container),
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 64,
                    fixed_pose: None,
                },
                metadata_comment: Some(expected.clone()),
                replay: with_replay.then(|| ReplayConfig::new(&replay_out)),
                ..Default::default()
            },
            StitchHooks::default(),
            &Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        assert_eq!(res.frames_processed, 3);
        let ictx = ffmpeg::format::input(&stitch_out).unwrap();
        let meta = ictx.metadata();
        let actual = meta.get("comment").expect("stitch comment tag");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(actual).unwrap(),
            expected_json
        );
        if with_replay {
            assert_eq!(
                ffmpeg::format::input(&replay_out)
                    .unwrap()
                    .metadata()
                    .get("comment"),
                None,
                "replay must not inherit export metadata_comment"
            );
        }
    }
}

const CONTENT_W: usize = 260;
const CONTENT_H: usize = 130;
const PATCHES: [(u8, u8, u8); 4] = [
    (16, 128, 128),
    (235, 128, 128),
    (63, 102, 240),
    (173, 42, 26),
];

fn content_planes(index: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![16; CONTENT_W * CONTENT_H];
    let mut u = vec![128; CONTENT_W * CONTENT_H / 4];
    let mut v = u.clone();
    if index == 0 {
        return (y, u, v);
    }
    for row in 0..CONTENT_H {
        for col in 0..CONTENT_W {
            let patch = if row < 64 && col < 256 {
                PATCHES[col / 64]
            } else if col < 128 {
                (48 + (index % 32) as u8 * 5, 128, 128)
            } else {
                (48 + ((index / 32) % 32) as u8 * 5, 128, 128)
            };
            y[row * CONTENT_W + col] = patch.0;
            u[(row / 2) * (CONTENT_W / 2) + col / 2] = patch.1;
            v[(row / 2) * (CONTENT_W / 2) + col / 2] = patch.2;
        }
    }
    (y, u, v)
}

fn content_roundtrip(name: &str, count: usize, planar: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("content.mp4");
    let codec = if name.contains("265") || name.starts_with("hevc") {
        Codec::HEVC
    } else if name.contains("av1") {
        Codec::AV1
    } else {
        Codec::H264
    };
    let config = EncoderConfig {
        encoder_name: Some(name.into()),
        device: std::env::var("RECO_TEST_ENCODER_DEVICE").ok(),
        codec: Some(codec),
        quality: Quality::Value(90),
        gop_size: Some(30),
        ..Default::default()
    };
    let mut enc = VideoEncoder::new(
        &path,
        CONTENT_W as u32,
        CONTENT_H as u32,
        (30000, 1001).into(),
        &config,
    )
    .unwrap();
    assert_eq!(enc.encoder_name(), name);
    for idx in 0..count {
        let (y, u, v) = content_planes(idx);
        if planar {
            enc.write_yuv420p_planes(&y, &u, &v, None).unwrap();
        } else {
            let mut nv12 = y;
            for (u, v) in u.into_iter().zip(v) {
                nv12.extend_from_slice(&[u, v]);
            }
            enc.write_nv12_frame(&nv12, None).unwrap();
        }
    }
    enc.finish().unwrap();
    enc.finish().unwrap();
    drop(enc);

    let mut dec = VideoDecoder::open_software(&path).unwrap();
    assert_eq!(dec.backend(), DecodeBackend::Software);
    for idx in 0..count {
        let frame = dec.next_frame().unwrap().expect("missing output frame");
        assert_eq!(
            (frame.width, frame.height),
            (CONTENT_W as u32, CONTENT_H as u32)
        );
        let expected_pts = (idx as i64 * 1_001_000 + 15) / 30;
        assert!(frame.timestamp_us.abs_diff(expected_pts) <= 1);
        let (y, u, v) = content_planes(idx);
        for (col, row) in [
            (32, 16),
            (96, 16),
            (160, 16),
            (224, 16),
            (64, 96),
            (192, 96),
        ] {
            let li = row * CONTENT_W + col;
            let ci = (row / 2) * (CONTENT_W / 2) + col / 2;
            assert!(frame.y[li].abs_diff(y[li]) <= 4);
            assert!(frame.u[ci].abs_diff(u[ci]) <= 4);
            assert!(frame.v[ci].abs_diff(v[ci]) <= 4);
        }
    }
    assert!(dec.next_frame().unwrap().is_none());
    assert!(dec.next_frame().unwrap().is_none());
}

#[test]
fn software_selection_and_content_roundtrip_preserve_pixels_and_fractional_timing() {
    // Software-only H.264 selects a software `lib*` encoder.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sw.mp4");
    let mut enc = VideoEncoder::new(
        &path,
        256,
        128,
        (30, 1).into(),
        &EncoderConfig {
            codec: Some(Codec::H264),
            software_only: true,
            quality: Quality::Preset(QualityPreset::Fast),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(enc.encoder_name().starts_with("lib"));
    enc.write_nv12_frame(&[128; 256 * 128 * 3 / 2], None)
        .unwrap();
    enc.finish().unwrap();
    assert_eq!(
        ffmpeg::format::input(&path)
            .unwrap()
            .streams()
            .best(ffmpeg::media::Type::Video)
            .unwrap()
            .parameters()
            .id(),
        ffmpeg::codec::Id::H264
    );

    for planar in [false, true] {
        content_roundtrip("libx264", 48, planar);
    }
}

fn timing_roundtrip(name: &str, times: &[Option<i64>], fps: (i32, i32)) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("timing.mp4");
    let cfg = EncoderConfig {
        encoder_name: Some(name.into()),
        device: std::env::var("RECO_TEST_ENCODER_DEVICE").ok(),
        ..Default::default()
    };
    let mut enc = VideoEncoder::open_rendered(&path, 256, 128, fps, &cfg).unwrap();
    let mut data = vec![128; 256 * 128 * 3 / 2];
    for (i, &pts_us) in times.iter().enumerate() {
        data[..256 * 128].fill(48 + i as u8 * 20);
        enc.consume(OutputFrame {
            data: &data,
            width: 256,
            height: 128,
            format: PixelFormat::Nv12,
            pts_us,
        })
        .unwrap();
    }
    OutputSink::finish(&mut enc).unwrap();
    drop(enc);

    let mut dec = VideoDecoder::open_software(&path).unwrap();
    for (i, &supplied) in times.iter().enumerate() {
        let img = dec.next_frame().unwrap().expect("missing image");
        let expected = supplied
            .unwrap_or_else(|| (i as f64 * 1e6 * fps.1 as f64 / fps.0 as f64).round() as i64);
        assert!((img.timestamp_us - expected).abs() <= 1);
        assert!(img.y[64 * 256 + 128].abs_diff(48 + i as u8 * 20) <= 3);
    }
    assert!(dec.next_frame().unwrap().is_none());

    let input = ffmpeg::format::input(&path).unwrap();
    let stream = input.streams().best(ffmpeg::media::Type::Video).unwrap();
    let tb = stream.time_base();
    let dur = stream.duration() as f64 * tb.0 as f64 / tb.1 as f64;
    let expected_end = match times.last().unwrap() {
        Some(last) => *last as f64 / 1e6 + fps.1 as f64 / fps.0 as f64,
        None => times.len() as f64 * fps.1 as f64 / fps.0 as f64,
    };
    let start = times[0].unwrap_or(0) as f64 / 1e6;
    assert!((dur - (expected_end - start)).abs() < 0.00001);
}

#[test]
fn vfr_timing_invalid_pts_rejection_and_b_frame_dts_ordering() {
    timing_roundtrip("libx264", &[Some(1_000_000), Some(1_100_000)], (30, 1));
    timing_roundtrip(
        "libx264",
        &[Some(0), Some(33_333), Some(133_333), Some(141_667)],
        (30, 1),
    );
    timing_roundtrip("libx264", &[None; 8], (30000, 1001));

    // Reject negative, duplicate, mixed explicit/fixed, and post-finish timestamps.
    let dir = tempfile::tempdir().unwrap();
    let mut enc = VideoEncoder::open_rendered(
        &dir.path().join("invalid.mp4"),
        64,
        64,
        (30, 1),
        &EncoderConfig {
            encoder_name: Some("libx264".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let buf = [128; 64 * 64 * 3 / 2];
    let mk = |pts_us| OutputFrame {
        data: &buf,
        width: 64,
        height: 64,
        format: PixelFormat::Nv12,
        pts_us,
    };
    assert!(enc.consume(mk(Some(-1))).is_err());
    enc.consume(mk(Some(0))).unwrap();
    assert!(enc.consume(mk(Some(0))).is_err());
    assert!(enc.consume(mk(None)).is_err());
    enc.consume(mk(Some(33_333))).unwrap();
    OutputSink::finish(&mut enc).unwrap();
    assert!(enc.consume(mk(Some(66_667))).is_err());
    drop(enc);

    // Offline B-frames (dts <= pts, strictly monotonic dts, B-pictures present) vs live/low-latency (bf=0).
    let cases = [
        ("offline.mp4", Container::Mp4, false, "libx264", true),
        ("offline.mkv", Container::Mkv, false, "libx264", true),
        ("offline.mov", Container::Mov, false, "libx264", true),
        ("offline_hevc.mp4", Container::Mp4, false, "libx265", true),
        ("low_latency.mp4", Container::Mp4, true, "libx264", false),
        (
            "fragmented.mp4",
            Container::Mp4Fragmented,
            false,
            "libx264",
            false,
        ),
        ("live.flv", Container::Flv, false, "libx264", false),
    ];
    for (filename, container, low_latency, encoder_name, expect_reordering) in cases {
        let path = dir.path().join(filename);
        let cfg = EncoderConfig {
            encoder_name: Some(encoder_name.into()),
            container,
            low_latency,
            ..Default::default()
        };
        let mut enc = VideoEncoder::open_rendered(&path, 128, 64, (30, 1), &cfg).unwrap();
        let mut data = vec![128u8; 128 * 64 * 3 / 2];
        for i in 0..18u8 {
            for (idx, px) in data[..128 * 64].iter_mut().enumerate() {
                *px = 32u8.wrapping_add(((idx as u8).wrapping_mul(3)).wrapping_add(i * 15));
            }
            enc.consume(OutputFrame {
                data: &data,
                width: 128,
                height: 64,
                format: PixelFormat::Nv12,
                pts_us: None,
            })
            .unwrap();
        }
        OutputSink::finish(&mut enc).unwrap();
        drop(enc);

        let mut input = ffmpeg::format::input(&path).unwrap();
        let stream_idx = input
            .streams()
            .best(ffmpeg::media::Type::Video)
            .unwrap()
            .index();
        let (mut prev_dts, mut max_pts, mut saw_reorder, mut count, mut dts_count) =
            (i64::MIN, i64::MIN, false, 0usize, 0usize);
        for (stream, packet) in input.packets() {
            if stream.index() != stream_idx {
                continue;
            }
            count += 1;
            let pts = packet.pts().expect("video pts");
            if pts < max_pts {
                saw_reorder = true;
            }
            max_pts = max_pts.max(pts);
            if let Some(dts) = packet.dts() {
                dts_count += 1;
                assert!(
                    dts > prev_dts,
                    "{filename}: non-monotonic DTS {dts} <= {prev_dts}"
                );
                assert!(dts <= pts, "{filename}: DTS {dts} > PTS {pts}");
                if dts < pts {
                    saw_reorder = true;
                }
                prev_dts = dts;
            }
        }
        assert_eq!(count, 18, "{filename}");
        if container != Container::Mkv {
            assert_eq!(dts_count, count, "{filename}");
        }
        assert_eq!(saw_reorder, expect_reordering, "{filename}");

        let mut dec = VideoDecoder::open_software(&path).unwrap();
        let (mut decoded, mut prev_pts) = (0usize, i64::MIN);
        while let Some(f) = dec.next_frame().unwrap() {
            assert!(f.timestamp_us > prev_pts);
            prev_pts = f.timestamp_us;
            decoded += 1;
        }
        assert_eq!(decoded, 18);
    }
}

#[test]
fn multi_segment_audio_copy_silent_chapters_and_bounded_windows() {
    let dir = tempfile::tempdir().unwrap();
    let tone = dir.path().join("tone.m4a");
    run_ffmpeg(
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=997:sample_rate=48000",
            "-t",
            "2",
            "-c:a",
            "aac",
        ],
        &tone,
    );

    // 1. Copied audio uses presentation end (not submitted frame count).
    for (name, times, expected_end) in [
        ("fixed.mp4", [None; 3], 0.1),
        ("timed.mp4", [Some(0), Some(33_333), Some(466_667)], 0.5),
    ] {
        let out = dir.path().join(name);
        let mut enc = VideoEncoder::open_rendered(
            &out,
            64,
            64,
            (30, 1),
            &EncoderConfig {
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                audio_source: Some(vec![tone.clone()]),
                ..Default::default()
            },
        )
        .unwrap();
        for pts_us in times {
            enc.consume(OutputFrame {
                data: &[128; 64 * 64 * 3 / 2],
                width: 64,
                height: 64,
                format: PixelFormat::Nv12,
                pts_us,
            })
            .unwrap();
        }
        OutputSink::finish(&mut enc).unwrap();
        let mut input = ffmpeg::format::input(&out).unwrap();
        let s = input.streams().best(ffmpeg::media::Type::Audio).unwrap();
        let (idx, tb) = (s.index(), s.time_base());
        let end = input
            .packets()
            .filter(|(s, _)| s.index() == idx)
            .map(|(_, p)| (p.pts().unwrap() + p.duration()) as f64 * tb.0 as f64 / tb.1 as f64)
            .fold(0.0_f64, f64::max);
        assert!(
            (end - expected_end).abs() < 0.025,
            "{name}: {end} vs {expected_end}"
        );
    }

    // 2. Bounded audio window stops copied audio at window end.
    let bounded = dir.path().join("bounded.mp4");
    let mut enc = VideoEncoder::new(
        &bounded,
        64,
        64,
        (30, 1).into(),
        &EncoderConfig {
            software_only: true,
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            audio_source: Some(vec![tone]),
            audio_window: ProcessingWindow::new(0.25, Some(0.75)).unwrap(),
            ..Default::default()
        },
    )
    .unwrap();
    for _ in 0..45 {
        enc.write_nv12_frame(&[128; 64 * 64 * 3 / 2], None).unwrap();
    }
    enc.finish().unwrap();
    let audio = audio_packets_us(&bounded);
    let first_s = *audio.first().unwrap() as f64 / 1e6;
    let last_s = *audio.last().unwrap() as f64 / 1e6;
    assert!(
        first_s.abs() < 0.03 && (0.45..0.5).contains(&last_s),
        "{first_s}..{last_s}"
    );

    // 3. Silent chapters preserve video timeline across chained segments.
    let audible = dir.path().join("audible.mp4");
    let silent = dir.path().join("silent.mp4");
    run_ffmpeg(
        &[
            "-f",
            "lavfi",
            "-i",
            "color=size=64x64:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=sample_rate=48000",
            "-c:a",
            "aac",
            "-t",
            "1",
            "-c:v",
            "mpeg4",
        ],
        &audible,
    );
    run_ffmpeg(
        &[
            "-f",
            "lavfi",
            "-i",
            "color=size=64x64:rate=25",
            "-t",
            "1",
            "-c:v",
            "mpeg4",
        ],
        &silent,
    );
    for (name, chapters, start, spans) in [
        (
            "middle",
            vec![&audible, &silent, &audible],
            0.0,
            vec![(0.0, 1.0), (2.0, 3.0)],
        ),
        ("first", vec![&silent, &audible], 0.25, vec![(0.75, 1.75)]),
        ("trim", vec![&silent, &audible], 1.25, vec![(0.0, 0.75)]),
    ] {
        let out = dir.path().join(format!("ch_{name}.mp4"));
        let mut enc = VideoEncoder::new(
            &out,
            64,
            64,
            (25, 1).into(),
            &EncoderConfig {
                software_only: true,
                encoder_name: Some("libx264".into()),
                preset: Some("ultrafast".into()),
                audio_source: Some(chapters.into_iter().cloned().collect()),
                audio_window: ProcessingWindow::from_start(start).unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
        for _ in 0..75 {
            enc.write_nv12_frame(&[128; 64 * 64 * 3 / 2], None).unwrap();
        }
        enc.finish().unwrap();
        let times: Vec<f64> = audio_packets_us(&out)
            .into_iter()
            .map(|us| us as f64 / 1e6)
            .collect();
        for &(a, b) in &spans {
            assert!(
                times.iter().any(|&t| (t - a).abs() < 0.03),
                "{name} start {a}"
            );
            assert!(
                times.iter().any(|&t| (t - b).abs() < 0.03),
                "{name} end {b}"
            );
        }
        assert!(
            times
                .iter()
                .all(|&t| spans.iter().any(|&(a, b)| t >= a - 0.025 && t < b + 0.001))
        );
    }
}

#[test]
#[ignore = "requires RECO_TEST_ENCODERS and the corresponding encoder hardware/libraries"]
fn selected_encoders_preserve_pixels_timing_and_hevc_dimensions() {
    for name in std::env::var("RECO_TEST_ENCODERS")
        .expect("set RECO_TEST_ENCODERS")
        .split(',')
    {
        let count: usize = std::env::var("RECO_TEST_ENCODE_FRAMES")
            .map(|v| v.parse().expect("positive frame count"))
            .unwrap_or(48);
        for planar in [false, true] {
            content_roundtrip(name, count, planar);
        }
        timing_roundtrip(
            name,
            &[Some(0), Some(33_333), Some(133_333), Some(141_667)],
            (30, 1),
        );
        timing_roundtrip(name, &[None; 8], (30000, 1001));
        timing_roundtrip(name, &[None; 4], (2, 1));
        timing_roundtrip(name, &[None; 3], (1, 1));
        if name.contains("265") || name.starts_with("hevc") {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("hevc_dim.mp4");
            let mut enc = VideoEncoder::new(
                &path,
                260,
                130,
                (30, 1).into(),
                &EncoderConfig {
                    encoder_name: Some(name.into()),
                    codec: Some(Codec::HEVC),
                    device: std::env::var("RECO_TEST_ENCODER_DEVICE").ok(),
                    ..Default::default()
                },
            )
            .unwrap();
            let res = (|| {
                for _ in 0..48 {
                    enc.write_nv12_frame(&[128; 260 * 130 * 3 / 2], None)?;
                }
                enc.finish()
            })();
            match res {
                Err(EncodeError::EncodedDimensions { expected, actual }) => {
                    assert_eq!(expected, (260, 130));
                    assert!(actual.0 > 0 && actual.1 > 0 && actual != (260, 130));
                }
                Err(e) => panic!("unexpected error: {e}"),
                Ok(()) => {
                    drop(enc);
                    let mut dec = VideoDecoder::open_software(&path).unwrap();
                    for _ in 0..48 {
                        let f = dec.next_frame().unwrap().unwrap();
                        assert_eq!((f.width, f.height), (260, 130));
                    }
                }
            }
        }
    }
}
