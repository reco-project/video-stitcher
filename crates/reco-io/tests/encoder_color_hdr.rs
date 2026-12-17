//! Consolidated colour tagging, passthrough, midstream/segment color validation,
//! 10-bit P010LE Main 10 encoding, and end-to-end HDR stitch roundtrip tests.

#![cfg(feature = "ffmpeg")]

mod common;

use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::fixtures::stereo_calibration;
use ffmpeg_next::{
    self as ffmpeg,
    color::{Primaries, Range, Space, TransferCharacteristic as Transfer},
    format::Pixel,
};
use reco_core::render::nv12_cpu::rgba_to_nv12_into;
use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkInput};
use reco_core::source::FrameSource;
#[cfg(feature = "gpu")]
use reco_io::ReplayConfig;
use reco_io::ffmpeg::decoder::VideoDecoder;
use reco_io::ffmpeg::encoder::{EncodeError, EncoderConfig, VideoEncoder};
use reco_io::ffmpeg::{ColorMetadata, HdrStaticMetadata};
#[cfg(feature = "gpu")]
use reco_io::output::Codec;
use reco_io::output::{BitDepth, BitDepthPolicy, Container, Quality, ToneMapPolicy};
use reco_io::{
    FileInput, FileSource, OutputGeometry, SourceSpec, StackedGrid, StitchConfig, StitchError,
    StitchHooks, run_stitch_job,
};

const HLG_META: ColorMetadata = ColorMetadata {
    primaries: Some(Primaries::BT2020),
    transfer: Some(Transfer::ARIB_STD_B67),
    space: Some(Space::BT2020NCL),
    hdr_static: HdrStaticMetadata::empty(),
};

const PQ_META: ColorMetadata = ColorMetadata {
    primaries: Some(Primaries::BT2020),
    transfer: Some(Transfer::SMPTE2084),
    space: Some(Space::BT2020NCL),
    hdr_static: HdrStaticMetadata::empty(),
};

const HLG_TAGS: &[&str] = &[
    "-colorspace",
    "bt2020nc",
    "-color_primaries",
    "bt2020",
    "-color_trc",
    "arib-std-b67",
    "-color_range",
    "tv",
];

const BT709_TAGS: &[&str] = &[
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-color_range",
    "tv",
];

const UNSPECIFIED_H264_COLOR: &str = "h264_metadata=video_format=0:colour_primaries=2:transfer_characteristics=2:matrix_coefficients=2";

fn run_cmd(cmd: &mut Command) -> Vec<u8> {
    let out = cmd.output().expect("run FFmpeg CLI");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn write_color_fixture(path: &Path, color_args: &[&str]) {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-v",
        "error",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        "color=s=64x64:r=30",
        "-t",
        "2",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-bf",
        "0",
    ])
    .args(color_args)
    .arg(path);
    run_cmd(&mut cmd);
}

fn decode_first_frame(path: &Path) -> ffmpeg::frame::Video {
    let mut input = ffmpeg::format::input(path).unwrap();
    let stream = input.streams().best(ffmpeg::media::Type::Video).unwrap();
    let idx = stream.index();
    let mut dec = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
        .unwrap()
        .decoder()
        .video()
        .unwrap();
    let mut frame = ffmpeg::frame::Video::empty();
    for (s, pkt) in input.packets() {
        if s.index() == idx {
            dec.send_packet(&pkt).unwrap();
            if dec.receive_frame(&mut frame).is_ok() {
                return frame;
            }
        }
    }
    dec.send_eof().unwrap();
    dec.receive_frame(&mut frame).unwrap();
    frame
}

fn assert_color_metadata(path: &Path, expected: ColorMetadata, expected_full: bool) {
    let dec = VideoDecoder::open_software(path).unwrap();
    assert_eq!(dec.color_metadata(), expected, "{}", path.display());
    assert_eq!(dec.is_full_range(), expected_full, "{}", path.display());
    drop(dec);

    let input = ffmpeg::format::input(path).unwrap();
    let params = input
        .streams()
        .best(ffmpeg::media::Type::Video)
        .unwrap()
        .parameters();
    // SAFETY: `params` is live while inspected.
    let raw = unsafe { &*params.as_ptr() };
    let exp_range = if expected_full {
        Range::JPEG
    } else {
        Range::MPEG
    };
    assert_eq!(
        Primaries::from(raw.color_primaries),
        expected.primaries.unwrap_or(Primaries::Unspecified)
    );
    assert_eq!(
        Transfer::from(raw.color_trc),
        expected.transfer.unwrap_or(Transfer::Unspecified)
    );
    assert_eq!(
        Space::from(raw.color_space),
        expected.space.unwrap_or(Space::Unspecified)
    );
    assert_eq!(Range::from(raw.color_range), exp_range);

    let frame = decode_first_frame(path);
    assert_eq!(
        frame.color_primaries(),
        expected.primaries.unwrap_or(Primaries::Unspecified)
    );
    assert_eq!(
        frame.color_transfer_characteristic(),
        expected.transfer.unwrap_or(Transfer::Unspecified)
    );
    assert_eq!(
        frame.color_space(),
        expected.space.unwrap_or(Space::Unspecified)
    );
    assert_eq!(frame.color_range(), exp_range);
}

fn check_rendered_colors(name: &str, device: Option<String>, count: usize, container: Container) {
    let dir = tempfile::tempdir().unwrap();
    let patches = [
        [208u8, 48, 48],
        [48, 208, 48],
        [48, 48, 208],
        [208, 208, 48],
    ];
    let mut rgba = vec![255; 256 * 128 * 4];
    for row in 0..128 {
        for col in 0..256 {
            rgba[(row * 256 + col) * 4..(row * 256 + col) * 4 + 3]
                .copy_from_slice(&patches[col / 64]);
        }
    }
    let mut nv12 = Vec::new();
    rgba_to_nv12_into(&rgba, 256, 256, 128, &mut nv12).unwrap();

    let mut decoded_first = Vec::new();
    for is_rgba in [true, false] {
        let path = dir.path().join(format!("{is_rgba}.bin"));
        let cfg = EncoderConfig {
            encoder_name: Some(name.into()),
            device: device.clone(),
            quality: Quality::Value(100),
            gop_size: Some(3),
            container,
            ..Default::default()
        };
        let mut enc = VideoEncoder::open_rendered(&path, 256, 128, (30, 1), &cfg).unwrap();
        assert_eq!(enc.encoder_name(), name);
        for i in 0..count {
            enc.consume(OutputFrame {
                data: if is_rgba { &rgba } else { &nv12 },
                width: 256,
                height: 128,
                pts_us: Some(i as i64 * 1_000_000 / 30),
                format: if is_rgba {
                    PixelFormat::Rgba8
                } else {
                    PixelFormat::Nv12
                },
            })
            .unwrap();
        }
        OutputSink::finish(&mut enc).unwrap();
        drop(enc);

        assert_color_metadata(
            &path,
            ColorMetadata {
                space: Some(Space::BT709),
                ..Default::default()
            },
            false,
        );

        let mut dec = VideoDecoder::open_software(&path).unwrap();
        let tol = if container == Container::Mkv { 1000 } else { 1 };
        for i in 0..count {
            let f = dec.next_frame().unwrap().expect("frame");
            assert!((f.timestamp_us - i as i64 * 1_000_000 / 30).abs() <= tol);
            for col in [32, 96, 160, 224] {
                let (yi, uvi) = (32 * 256 + col, 16 * 128 + col / 2);
                assert!(f.y[yi].abs_diff(nv12[yi]) <= 3);
                assert!(f.u[uvi].abs_diff(nv12[256 * 128 + 2 * uvi]) <= 3);
                assert!(f.v[uvi].abs_diff(nv12[256 * 128 + 2 * uvi + 1]) <= 3);
            }
            if i == 0 {
                decoded_first.push(f);
            }
        }
        assert!(dec.next_frame().unwrap().is_none());
    }
    for col in [32, 96, 160, 224] {
        let (yi, uvi) = (32 * 256 + col, 16 * 128 + col / 2);
        assert!(decoded_first[0].y[yi].abs_diff(decoded_first[1].y[yi]) <= 3);
        assert!(decoded_first[0].u[uvi].abs_diff(decoded_first[1].u[uvi]) <= 3);
        assert!(decoded_first[0].v[uvi].abs_diff(decoded_first[1].v[uvi]) <= 3);
    }
}

#[test]
fn rendered_vs_raw_color_labeling_swscale_matrices_and_hdr_container_boxes() {
    check_rendered_colors("libx264", None, 3, Container::Mp4);
    if ffmpeg::encoder::find_by_name("libx265").is_some() {
        for c in [
            Container::Mp4,
            Container::Mp4Fragmented,
            Container::Mov,
            Container::Mkv,
        ] {
            check_rendered_colors("libx265", None, 3, c);
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let cfg = EncoderConfig {
        encoder_name: Some("libx264".into()),
        ..Default::default()
    };
    // Rendered sink writes BT.709 `colr nclx` box; generic `VideoEncoder::new` leaves tags unspecified.
    let rendered = dir.path().join("rendered.mp4");
    let mut sink = VideoEncoder::open_rendered(&rendered, 64, 64, (30, 1), &cfg).unwrap();
    sink.consume(OutputFrame {
        data: &[128; 64 * 64 * 3 / 2],
        width: 64,
        height: 64,
        format: PixelFormat::Nv12,
        pts_us: Some(0),
    })
    .unwrap();
    OutputSink::finish(&mut sink).unwrap();
    let bytes = std::fs::read(&rendered).unwrap();
    let pos = bytes
        .windows(8)
        .position(|t| t == b"colrnclx")
        .expect("colr nclx");
    assert_eq!(&bytes[pos + 8..pos + 15], &[0, 2, 0, 2, 0, 1, 0]);

    let raw_path = dir.path().join("raw.mp4");
    let mut raw = VideoEncoder::new(&raw_path, 64, 64, (30, 1).into(), &cfg).unwrap();
    raw.write_nv12_frame(&[128; 64 * 64 * 3 / 2], None).unwrap();
    raw.finish().unwrap();
    assert_eq!(
        VideoDecoder::open_software(&raw_path)
            .unwrap()
            .color_metadata(),
        ColorMetadata::default()
    );

    // swscale RGBA conversion honors BT.709, BT.2020 NCL, and BT.601 matrices.
    let red_rgba = [255, 0, 0, 255].repeat(64 * 64);
    for (space, expected) in [
        (Space::BT709, [63u8, 102, 240]),
        (Space::BT2020NCL, [74, 97, 240]),
        (Space::SMPTE170M, [81, 90, 240]),
        (Space::BT470BG, [81, 90, 240]),
    ] {
        let p = dir.path().join(format!("mat_{space:?}.mp4"));
        let mut enc = VideoEncoder::open_rendered(
            &p,
            64,
            64,
            (30, 1),
            &EncoderConfig {
                encoder_name: Some("libx264".into()),
                quality: Quality::Value(100),
                color_metadata: ColorMetadata {
                    space: Some(space),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        enc.consume(OutputFrame {
            data: &red_rgba,
            width: 64,
            height: 64,
            format: PixelFormat::Rgba8,
            pts_us: Some(0),
        })
        .unwrap();
        OutputSink::finish(&mut enc).unwrap();
        let mut dec = VideoDecoder::open_software(&p).unwrap();
        assert_eq!(dec.color_metadata().space, Some(space));
        assert!(!dec.is_full_range());
        let f = dec.next_frame().unwrap().unwrap();
        assert!(
            [f.y[0], f.u[0], f.v[0]]
                .into_iter()
                .zip(expected)
                .all(|(a, b)| a.abs_diff(b) <= 2)
        );
    }

    // HLG & PQ BT.2020 metadata + `colr nclx`/`colr nclc` boxes + partial HDR matrix inference.
    let targets = [
        ("libx265", Container::Mp4),
        ("libx265", Container::Mp4Fragmented),
        ("libx265", Container::Mov),
        ("libx265", Container::Mkv),
        ("libx264", Container::Mp4),
    ];
    for (label, meta, nclx) in [
        ("hlg", HLG_META, [0u8, 9, 0, 18, 0, 9, 0]),
        ("pq", PQ_META, [0u8, 9, 0, 16, 0, 9, 0]),
    ] {
        for (enc_name, container) in targets {
            if ffmpeg::encoder::find_by_name(enc_name).is_none() {
                continue;
            }
            let p = dir
                .path()
                .join(format!("{label}_{enc_name}_{container:?}.bin"));
            let mut sink = VideoEncoder::open_rendered(
                &p,
                64,
                64,
                (30, 1),
                &EncoderConfig {
                    encoder_name: Some(enc_name.into()),
                    container,
                    gop_size: Some(2),
                    color_metadata: meta,
                    ..Default::default()
                },
            )
            .unwrap();
            for i in 0..3 {
                sink.consume(OutputFrame {
                    data: &[128; 64 * 64 * 3 / 2],
                    width: 64,
                    height: 64,
                    format: PixelFormat::Nv12,
                    pts_us: Some(i * 1_000_000 / 30),
                })
                .unwrap();
            }
            OutputSink::finish(&mut sink).unwrap();
            assert_color_metadata(&p, meta, false);
            let bytes = std::fs::read(&p).unwrap();
            match container {
                Container::Mp4 | Container::Mp4Fragmented => {
                    let i = bytes
                        .windows(8)
                        .position(|t| t == b"colrnclx")
                        .expect("colrnclx");
                    assert_eq!(&bytes[i + 8..i + 15], &nclx);
                }
                Container::Mov => {
                    let i = bytes
                        .windows(8)
                        .position(|t| t == b"colrnclc")
                        .expect("colrnclc");
                    assert_eq!(&bytes[i + 8..i + 14], &nclx[..6]);
                }
                _ => {}
            }
        }
    }

    let partial = ColorMetadata {
        primaries: Some(Primaries::BT2020),
        transfer: Some(Transfer::ARIB_STD_B67),
        space: None,
        ..Default::default()
    };
    let p = dir.path().join("partial_hdr.mp4");
    let mut sink = VideoEncoder::open_rendered(
        &p,
        64,
        64,
        (30, 1),
        &EncoderConfig {
            encoder_name: Some("libx264".into()),
            gop_size: Some(2),
            color_metadata: partial,
            ..Default::default()
        },
    )
    .unwrap();
    sink.consume(OutputFrame {
        data: &[128; 64 * 64 * 3 / 2],
        width: 64,
        height: 64,
        format: PixelFormat::Nv12,
        pts_us: Some(0),
    })
    .unwrap();
    OutputSink::finish(&mut sink).unwrap();
    assert_color_metadata(&p, HLG_META, false);
}

#[test]
fn segment_mismatch_midstream_color_changes_seek_reset_and_container_only_tags() {
    let dir = tempfile::tempdir().unwrap();
    let (hdr, untagged, full) = (
        dir.path().join("hdr.mp4"),
        dir.path().join("untagged.mp4"),
        dir.path().join("full.mp4"),
    );
    write_color_fixture(&hdr, HLG_TAGS);
    write_color_fixture(&untagged, &[]);
    write_color_fixture(&full, &["-color_range", "pc"]);

    // 1. Concat segment color/range mismatch rejected before decode.
    for (paths, needle) in [
        (
            [hdr.clone(), untagged.clone()],
            "segment color metadata differ",
        ),
        ([untagged.clone(), full], "segment color ranges differ"),
    ] {
        let input = FileInput::from_segments(paths.to_vec()).unwrap();
        let err = FileSource::open_host(&[input], reco_core::calibration::FrameSync::ZERO, true)
            .err()
            .unwrap();
        assert!(err.to_string().contains(needle), "{err}");
    }

    // 2. Midstream color change (both explicit BT.709 and explicit unspecified) rejected on file & stacked.
    for (tag, second_args) in [
        ("bt709", BT709_TAGS),
        ("unspec", &["-bsf:v", UNSPECIFIED_H264_COLOR][..]),
    ] {
        let a = dir.path().join(format!("{tag}_a.ts"));
        let b = dir.path().join(format!("{tag}_b.ts"));
        let joined = dir.path().join(format!("{tag}_join.ts"));
        write_color_fixture(&a, HLG_TAGS);
        let mut args = second_args.to_vec();
        args.extend(["-output_ts_offset", "2"]);
        write_color_fixture(&b, &args);
        let mut bytes = std::fs::read(&a).unwrap();
        bytes.extend(std::fs::read(&b).unwrap());
        std::fs::write(&joined, bytes).unwrap();

        let mut dec = VideoDecoder::open_software(&joined).unwrap();
        let mut stacked = FileSource::open_host(
            &[FileInput::single(&joined)],
            reco_core::calibration::FrameSync::ZERO,
            true,
        )
        .unwrap()
        .with_stacked_grid(StackedGrid {
            rows: 2,
            cols: 1,
            cameras: 2,
        })
        .unwrap();
        for _ in 0..60 {
            assert!(dec.next_frame().unwrap().is_some());
            assert!(stacked.next_frame().unwrap().is_some());
        }
        let dec_err = dec
            .next_frame()
            .expect_err("expected decoder color drift error");
        assert!(
            dec_err
                .to_string()
                .contains("decoded color metadata changed")
        );
        let Err(stacked_err) = stacked.next_frame() else {
            panic!("expected stacked color drift error");
        };
        assert!(
            stacked_err
                .to_string()
                .contains("decoded color metadata changed")
        );
    }

    // 3. Seek clears frame color history.
    let (u_ts, t_ts, seek_ts) = (
        dir.path().join("u.ts"),
        dir.path().join("t.ts"),
        dir.path().join("seek.ts"),
    );
    write_color_fixture(&u_ts, &["-bsf:v", UNSPECIFIED_H264_COLOR, "-muxdelay", "0"]);
    let mut args = BT709_TAGS.to_vec();
    args.extend(["-muxdelay", "0", "-output_ts_offset", "2"]);
    write_color_fixture(&t_ts, &args);
    let mut bytes = std::fs::read(&u_ts).unwrap();
    bytes.extend(std::fs::read(&t_ts).unwrap());
    std::fs::write(&seek_ts, bytes).unwrap();

    let mut dec = VideoDecoder::open_software(&seek_ts).unwrap();
    for _ in 0..120 {
        assert!(dec.next_frame().unwrap().is_some());
    }
    assert!(dec.next_frame().unwrap().is_none());
    dec.seek_pts(0).unwrap();
    assert_eq!(dec.next_frame().unwrap().unwrap().timestamp_us, 0);

    // 4. Container-only color tags (untagged SPS) keep decoding cleanly.
    for ext in ["mp4", "mkv"] {
        let p = dir.path().join(format!("container_only.{ext}"));
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-v", "error", "-nostdin", "-i"])
            .arg(&untagged)
            .args(["-c:v", "copy"])
            .args(HLG_TAGS)
            .arg(&p);
        run_cmd(&mut cmd);
        let mut dec = VideoDecoder::open_software(&p).unwrap();
        assert_eq!(dec.color_metadata(), HLG_META);
        for _ in 0..60 {
            assert!(dec.next_frame().unwrap().is_some());
        }
        assert!(dec.next_frame().unwrap().is_none());
    }
}

const P010_W: u32 = 256;
const P010_H: u32 = 128;

fn p010_word(sample: u16) -> [u8; 2] {
    (sample << 6).to_le_bytes()
}

fn p010_center(frame: &ffmpeg::frame::Video, plane: usize) -> u16 {
    let off = frame.plane_height(plane) as usize / 2 * frame.stride(plane)
        + frame.plane_width(plane) as usize;
    u16::from_le_bytes(frame.data(plane)[off..off + 2].try_into().unwrap())
}

fn p010_config(transfer: Transfer) -> EncoderConfig {
    EncoderConfig {
        bit_depth: BitDepth::Ten,
        quality: Quality::Value(100),
        color_metadata: ColorMetadata {
            primaries: Some(Primaries::BT2020),
            transfer: Some(transfer),
            space: Some(Space::BT2020NCL),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn software_main10_available() -> bool {
    reco_io::init();
    ffmpeg::encoder::find_by_name("libx265")
        .and_then(|c| c.video().ok())
        .and_then(|e| e.formats())
        .is_some_and(|mut f| f.any(|p| p == Pixel::YUV420P10LE))
}

fn decode_main10_vui(path: &Path, transfer: Transfer, tag: &[u8; 4]) -> Vec<ffmpeg::frame::Video> {
    let mut input = ffmpeg::format::input(path).unwrap();
    let stream = input.streams().best(ffmpeg::media::Type::Video).unwrap();
    let idx = stream.index();
    let mut params = stream.parameters().clone();
    assert_eq!(params.id(), ffmpeg::codec::Id::HEVC);
    // SAFETY: `params` owns an independent AVCodecParameters copy; clear container tags to verify HEVC VUI.
    unsafe {
        let raw = &mut *params.as_mut_ptr();
        assert_eq!(raw.codec_tag, u32::from_le_bytes(*tag));
        assert_eq!(Primaries::from(raw.color_primaries), Primaries::BT2020);
        assert_eq!(Transfer::from(raw.color_trc), transfer);
        assert_eq!(Space::from(raw.color_space), Space::BT2020NCL);
        assert_eq!(Range::from(raw.color_range), Range::MPEG);
        raw.color_primaries = Primaries::Unspecified.into();
        raw.color_trc = Transfer::Unspecified.into();
        raw.color_space = Space::Unspecified.into();
        raw.color_range = Range::Unspecified.into();
    }
    let mut dec = ffmpeg::codec::context::Context::from_parameters(params)
        .unwrap()
        .decoder()
        .video()
        .unwrap();
    let mut frames = Vec::new();
    let mut drain = |d: &mut ffmpeg::decoder::Video| loop {
        let mut f = ffmpeg::frame::Video::empty();
        match d.receive_frame(&mut f) {
            Ok(()) => {
                assert_eq!(f.format(), Pixel::YUV420P10LE);
                assert_eq!(f.color_primaries(), Primaries::BT2020);
                assert_eq!(f.color_transfer_characteristic(), transfer);
                assert_eq!(f.color_space(), Space::BT2020NCL);
                assert_eq!(f.color_range(), Range::MPEG);
                frames.push(f);
            }
            Err(
                ffmpeg::Error::Eof
                | ffmpeg::Error::Other {
                    errno: ffmpeg::error::EAGAIN,
                },
            ) => break,
            Err(e) => panic!("decode failed: {e}"),
        }
    };
    for (s, pkt) in input.packets() {
        if s.index() == idx {
            dec.send_packet(&pkt).unwrap();
            drain(&mut dec);
        }
    }
    dec.send_eof().unwrap();
    drain(&mut dec);
    assert_eq!(
        dec.profile(),
        ffmpeg::codec::Profile::HEVC(ffmpeg::codec::profile::HEVC::Main10)
    );
    frames
}

fn encode_and_verify_p010(cfg: &EncoderConfig, expected_encoder: &str, tag: &[u8; 4]) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p010.mp4");
    let mut sink = VideoEncoder::open_rendered(&path, P010_W, P010_H, (30, 1), cfg).unwrap();
    assert_eq!(sink.encoder_name(), expected_encoder);
    assert!(matches!(
        sink.wants(),
        SinkInput::CpuBytes(PixelFormat::P010)
    ));

    for wrong in [PixelFormat::Nv12, PixelFormat::Rgba8] {
        let err = sink
            .consume(OutputFrame {
                data: &[],
                width: P010_W,
                height: P010_H,
                pts_us: Some(0),
                format: wrong,
            })
            .unwrap_err();
        assert!(err.to_string().contains("require P010LE"));
    }
    let pixels = (P010_W * P010_H) as usize;
    let uv = [p010_word(378), p010_word(675)].concat().repeat(pixels / 4);
    for (i, luma) in [512u16, 513].into_iter().enumerate() {
        let mut data = p010_word(luma).repeat(pixels);
        data.extend_from_slice(&uv);
        sink.consume(OutputFrame {
            data: &data,
            width: P010_W,
            height: P010_H,
            pts_us: Some(i as i64 * 33_333),
            format: PixelFormat::P010,
        })
        .unwrap();
    }
    OutputSink::finish(&mut sink).unwrap();

    let decoded = decode_main10_vui(&path, cfg.color_metadata.transfer.unwrap(), tag);
    assert_eq!(
        decoded
            .iter()
            .map(|f| p010_center(f, 0))
            .collect::<Vec<_>>(),
        [512, 513]
    );
    for f in &decoded {
        assert!(p010_center(f, 1).abs_diff(378) <= 1);
        assert!(p010_center(f, 2).abs_diff(675) <= 1);
    }
}

#[test]
fn p010_main10_roundtrip_and_bit_depth_guards() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("depth.mp4");
    let sdr = EncoderConfig {
        software_only: true,
        ..Default::default()
    };
    let mut enc = VideoEncoder::new(&path, P010_W, P010_H, (30, 1).into(), &sdr).unwrap();
    assert!(matches!(
        enc.write_p010_frame(&[], None),
        Err(EncodeError::InvalidConfig(_))
    ));
    assert!(matches!(
        enc.wants(),
        SinkInput::CpuBytes(PixelFormat::Nv12)
    ));
    drop(enc);

    if !software_main10_available() {
        return;
    }
    let hdr = EncoderConfig {
        software_only: true,
        ..p010_config(Transfer::SMPTE2084)
    };
    let mut enc = VideoEncoder::new(&path, P010_W, P010_H, (30, 1).into(), &hdr).unwrap();
    assert!(matches!(
        enc.write_frame(&[], None),
        Err(EncodeError::InvalidConfig(_))
    ));
    assert!(matches!(
        enc.write_nv12_frame(&[], None),
        Err(EncodeError::InvalidConfig(_))
    ));
    assert!(matches!(
        enc.write_yuv420p_planes(&[], &[], &[], None),
        Err(EncodeError::InvalidConfig(_))
    ));
    assert!(matches!(
        enc.write_p010_frame(&[], None),
        Err(EncodeError::FrameSizeMismatch { expected, actual: 0 }) if expected == (P010_W * P010_H) as usize * 3
    ));
    drop(enc);

    for transfer in [Transfer::ARIB_STD_B67, Transfer::SMPTE2084] {
        encode_and_verify_p010(
            &EncoderConfig {
                software_only: true,
                ..p010_config(transfer)
            },
            "libx265",
            b"hvc1",
        );
    }
}

fn write_hdr_or_sdr_clip(path: &Path, hdr: bool) {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"]);
    let src = "nullsrc=s=256x256:r=10";
    if hdr {
        cmd.arg(format!(
            "{src},format=yuv420p10le,geq=lum='512+mod(N,2)':cb=512:cr=512,\
             setparams=range=tv:color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc"
        ))
        .args([
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-x265-params",
            "lossless=1:pools=none:frame-threads=1",
            "-color_range",
            "tv",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "arib-std-b67",
            "-colorspace",
            "bt2020nc",
        ]);
    } else {
        cmd.arg(format!("{src},format=yuv420p,geq=lum=128:cb=128:cr=128"))
            .args(["-c:v", "libx264", "-preset", "ultrafast"]);
    }
    run_cmd(cmd.args(["-frames:v", "6"]).arg(path));
}

fn ffprobe_video(path: &Path) -> serde_json::Value {
    let json = run_cmd(
        Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_streams",
                "-of",
                "json",
            ])
            .arg(path),
    );
    let info: serde_json::Value = serde_json::from_slice(&json).unwrap();
    let stream = info["streams"][0].clone();
    assert_eq!(stream["nb_read_frames"], "6");
    stream
}

#[test]
fn stitch_hdr_sdr_defaults_guards_and_gpu_main10_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let (sdr_in, hdr_in) = (dir.path().join("sdr.mp4"), dir.path().join("hlg.mp4"));
    write_hdr_or_sdr_clip(&sdr_in, false);
    write_hdr_or_sdr_clip(&hdr_in, true);
    let stop = Arc::new(AtomicBool::new(false));

    // 1. SDR defaults to 8-bit H.264.
    let sdr_out = dir.path().join("sdr_out.mp4");
    #[cfg(feature = "gpu")]
    let has_gpu = reco_core::gpu::GpuContext::new_blocking().is_ok();
    #[cfg(not(feature = "gpu"))]
    let has_gpu = false;

    run_stitch_job(
        SourceSpec::stereo_files(sdr_in.as_path(), sdr_in.as_path()).into(),
        stereo_calibration(256, 256).into(),
        &sdr_out,
        StitchConfig {
            cpu_stitch: !has_gpu,
            geometry: OutputGeometry::Fixed {
                width: 256,
                height: 256,
                fixed_pose: None,
            },
            ..Default::default()
        },
        StitchHooks::default(),
        &stop,
    )
    .unwrap();
    let sdr_v = ffprobe_video(&sdr_out);
    assert_eq!(
        (sdr_v["codec_name"].as_str(), sdr_v["pix_fmt"].as_str()),
        (Some("h264"), Some("yuv420p"))
    );

    // 2. HDR + ToneMapPolicy::Off rejects CPU rendering before opening output,
    //    while default Auto tone-maps HDR -> 8-bit SDR BT.709 on CPU cleanly.
    //    Mixed HDR/SDR cameras remain rejected.
    let cpu_hdr_off_out = dir.path().join("cpu_hdr_off.mp4");
    let err = run_stitch_job(
        SourceSpec::stereo_files(hdr_in.as_path(), hdr_in.as_path()).into(),
        stereo_calibration(256, 256).into(),
        &cpu_hdr_off_out,
        StitchConfig {
            cpu_stitch: true,
            tone_map: ToneMapPolicy::Off,
            geometry: OutputGeometry::Fixed {
                width: 256,
                height: 256,
                fixed_pose: None,
            },
            ..Default::default()
        },
        StitchHooks {
            on_session: Some(Box::new(|_, _| {
                panic!("must not build session for CPU HDR passthrough")
            })),
            ..Default::default()
        },
        &stop,
    )
    .unwrap_err();
    assert!(
        matches!(err, StitchError::Other(m) if m.contains("10-bit export requires GPU rendering"))
    );
    assert!(!cpu_hdr_off_out.exists());

    // Explicit BitDepthPolicy::Ten also rejects CPU rendering before opening output.
    let cpu_10bit_out = dir.path().join("cpu_10bit.mp4");
    let err = run_stitch_job(
        SourceSpec::stereo_files(sdr_in.as_path(), sdr_in.as_path()).into(),
        stereo_calibration(256, 256).into(),
        &cpu_10bit_out,
        StitchConfig {
            cpu_stitch: true,
            bit_depth: BitDepthPolicy::Ten,
            geometry: OutputGeometry::Fixed {
                width: 256,
                height: 256,
                fixed_pose: None,
            },
            ..Default::default()
        },
        StitchHooks::default(),
        &stop,
    )
    .unwrap_err();
    assert!(
        matches!(err, StitchError::Other(m) if m.contains("10-bit export requires GPU rendering"))
    );
    assert!(!cpu_10bit_out.exists());

    let cpu_hdr_sdr_out = dir.path().join("cpu_hdr_tonemapped.mp4");
    let res = run_stitch_job(
        SourceSpec::stereo_files(hdr_in.as_path(), hdr_in.as_path()).into(),
        stereo_calibration(256, 256).into(),
        &cpu_hdr_sdr_out,
        StitchConfig {
            cpu_stitch: true,
            geometry: OutputGeometry::Fixed {
                width: 256,
                height: 256,
                fixed_pose: None,
            },
            ..Default::default()
        },
        StitchHooks::default(),
        &stop,
    )
    .unwrap();
    assert_eq!(res.frames_processed, 6);
    let cpu_v = ffprobe_video(&cpu_hdr_sdr_out);
    assert_eq!(
        (
            cpu_v["codec_name"].as_str(),
            cpu_v["pix_fmt"].as_str(),
            cpu_v["color_primaries"].as_str(),
            cpu_v["color_transfer"].as_str(),
            cpu_v["color_space"].as_str(),
        ),
        (
            Some("h264"),
            Some("yuv420p"),
            Some("bt709"),
            Some("bt709"),
            Some("bt709"),
        )
    );

    let mixed_out = dir.path().join("mixed.mp4");
    let err = run_stitch_job(
        SourceSpec::stereo_files(hdr_in.as_path(), sdr_in.as_path()).into(),
        stereo_calibration(256, 256).into(),
        &mixed_out,
        StitchConfig {
            cpu_stitch: true,
            ..Default::default()
        },
        StitchHooks::default(),
        &stop,
    )
    .unwrap_err();
    assert!(err.to_string().contains("camera color metadata differ") && !mixed_out.exists());

    // 3. GPU HDR checks: explicit 10-bit/passthrough + H.264 rejects; Auto HDR + H.264 / FLV
    //    auto tone-maps to SDR BT.709; default HDR produces Main 10 HLG + 8-bit replay and
    //    preserves adjacent 10-bit codes on both native and host P010 decode.
    #[cfg(feature = "gpu")]
    if has_gpu {
        let bad_codec_out = dir.path().join("hdr_h264_off.mp4");
        let err = run_stitch_job(
            SourceSpec::stereo_files(hdr_in.as_path(), hdr_in.as_path()).into(),
            stereo_calibration(256, 256).into(),
            &bad_codec_out,
            StitchConfig {
                codec: Some(Codec::H264),
                tone_map: ToneMapPolicy::Off,
                geometry: OutputGeometry::Fixed {
                    width: 256,
                    height: 256,
                    fixed_pose: None,
                },
                ..Default::default()
            },
            StitchHooks {
                on_session: Some(Box::new(|_, _| {
                    panic!("must reject HDR+H264 with tone_map=Off before session")
                })),
                ..Default::default()
            },
            &stop,
        )
        .unwrap_err();
        assert!(
            matches!(err, StitchError::Other(m) if m.contains("10-bit export requires HEVC Main 10"))
        );
        assert!(!bad_codec_out.exists());

        // Auto HDR + H.264 tone-maps to 8-bit SDR BT.709.
        let hdr_h264_out = dir.path().join("hdr_h264_sdr.mp4");
        let res = run_stitch_job(
            SourceSpec::stereo_files(hdr_in.as_path(), hdr_in.as_path()).into(),
            stereo_calibration(256, 256).into(),
            &hdr_h264_out,
            StitchConfig {
                codec: Some(Codec::H264),
                geometry: OutputGeometry::Fixed {
                    width: 256,
                    height: 256,
                    fixed_pose: None,
                },
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(res.frames_processed, 6);
        let h264_v = ffprobe_video(&hdr_h264_out);
        assert_eq!(
            (
                h264_v["codec_name"].as_str(),
                h264_v["pix_fmt"].as_str(),
                h264_v["color_primaries"].as_str(),
                h264_v["color_transfer"].as_str(),
                h264_v["color_space"].as_str(),
            ),
            (
                Some("h264"),
                Some("yuv420p"),
                Some("bt709"),
                Some("bt709"),
                Some("bt709"),
            )
        );

        // Auto HDR + FLV (RTMP container) tone-maps to 8-bit H.264 SDR BT.709.
        let hdr_flv_out = dir.path().join("hdr_stream.flv");
        let res = run_stitch_job(
            SourceSpec::stereo_files(hdr_in.as_path(), hdr_in.as_path()).into(),
            stereo_calibration(256, 256).into(),
            &hdr_flv_out,
            StitchConfig {
                geometry: OutputGeometry::Fixed {
                    width: 256,
                    height: 256,
                    fixed_pose: None,
                },
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(res.frames_processed, 6);
        let flv_v = ffprobe_video(&hdr_flv_out);
        assert_eq!(
            (flv_v["codec_name"].as_str(), flv_v["pix_fmt"].as_str()),
            (Some("h264"), Some("yuv420p"))
        );

        let hdr_out = dir.path().join("hdr_out.mp4");
        let replay_out = dir.path().join("hdr_replay.mkv");
        let has_16bit_norm = reco_core::gpu::GpuContext::new_blocking().is_ok_and(|g| {
            g.device()
                .features()
                .contains(reco_core::wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        });
        let res = run_stitch_job(
            SourceSpec::stereo_files(hdr_in.as_path(), hdr_in.as_path()).into(),
            stereo_calibration(256, 256).into(),
            &hdr_out,
            StitchConfig {
                quality: Quality::Value(100),
                geometry: OutputGeometry::Fixed {
                    width: 256,
                    height: 256,
                    fixed_pose: None,
                },
                replay: Some(ReplayConfig::new(&replay_out)),
                ..Default::default()
            },
            StitchHooks::default(),
            &stop,
        )
        .unwrap();
        assert_eq!(res.frames_processed, 6);
        let hv = ffprobe_video(&hdr_out);
        assert_eq!(hv["codec_name"], "hevc");
        assert_eq!(hv["profile"], "Main 10");
        assert_eq!(hv["pix_fmt"], "yuv420p10le");
        assert_eq!(hv["color_primaries"], "bt2020");
        assert_eq!(hv["color_transfer"], "arib-std-b67");
        assert_eq!(hv["color_space"], "bt2020nc");

        let rv = ffprobe_video(&replay_out);
        assert_eq!(
            (rv["codec_name"].as_str(), rv["pix_fmt"].as_str()),
            (Some("h264"), Some("yuv420p"))
        );

        if has_16bit_norm {
            let check_adjacent = |path: &Path| {
                let bytes = run_cmd(
                    Command::new("ffmpeg")
                        .args(["-v", "error", "-i"])
                        .arg(path)
                        .args([
                            "-f",
                            "rawvideo",
                            "-pix_fmt",
                            "yuv420p10le",
                            "-threads",
                            "1",
                            "pipe:1",
                        ]),
                );
                let center = (128 * 256 + 128) * 2;
                let luma: Vec<u16> = bytes
                    .chunks_exact(256 * 256 * 3)
                    .map(|f| u16::from_le_bytes(f[center..center + 2].try_into().unwrap()))
                    .collect();
                assert_eq!(luma, [512, 513, 512, 513, 512, 513]);
            };
            check_adjacent(&hdr_out);

            // Force host P010 decode (`force_cpu_decode: true`) + replay: must ALSO preserve
            // exact adjacent 10-bit codes [512, 513] AND write valid 8-bit H.264 replay!
            let host_hdr_out = dir.path().join("hdr_host_p010.mp4");
            let host_replay_out = dir.path().join("hdr_host_replay.mkv");
            run_stitch_job(
                SourceSpec::stereo_files(hdr_in.as_path(), hdr_in.as_path()).into(),
                stereo_calibration(256, 256).into(),
                &host_hdr_out,
                StitchConfig {
                    force_cpu_decode: true,
                    quality: Quality::Value(100),
                    geometry: OutputGeometry::Fixed {
                        width: 256,
                        height: 256,
                        fixed_pose: None,
                    },
                    replay: Some(ReplayConfig::new(&host_replay_out)),
                    ..Default::default()
                },
                StitchHooks::default(),
                &stop,
            )
            .unwrap();
            check_adjacent(&host_hdr_out);
            let hrv = ffprobe_video(&host_replay_out);
            assert_eq!(
                (hrv["codec_name"].as_str(), hrv["pix_fmt"].as_str()),
                (Some("h264"), Some("yuv420p"))
            );

            // End-to-end 10-bit SDR BT.709 (BitDepthPolicy::Ten) + host P010 ramp (>256 distinct codes)
            // and explicit Reinhard tone-map into 10-bit SDR BT.709 HEVC Main 10.
            let ramp_sdr_in = dir.path().join("ramp_sdr10.mp4");
            run_cmd(
                Command::new("ffmpeg")
                    .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
                    .arg(
                        "nullsrc=s=512x64:r=10,format=yuv420p10le,\
                         geq=lum='64+floor(X*876/511)':cb=512:cr=512,\
                         setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                    )
                    .args([
                        "-c:v",
                        "libx265",
                        "-preset",
                        "ultrafast",
                        "-x265-params",
                        "lossless=1:pools=none:frame-threads=1",
                        "-color_range",
                        "tv",
                        "-color_primaries",
                        "bt709",
                        "-color_trc",
                        "bt709",
                        "-colorspace",
                        "bt709",
                        "-frames:v",
                        "6",
                    ])
                    .arg(&ramp_sdr_in),
            );
            let cyl = reco_core::projection::Cylinder::symmetric_deg(180.0, 90.0);
            let mono_cal = reco_core::calibration::Calibration::new(
                vec![reco_core::calibration::Lens::flat(512, 64)],
                cyl,
                reco_core::calibration::Framing::default(),
            );
            let sdr10_out = dir.path().join("ramp_sdr10_out.mp4");
            run_stitch_job(
                SourceSpec::file(ramp_sdr_in.as_path()).into(),
                mono_cal.into(),
                &sdr10_out,
                StitchConfig {
                    force_cpu_decode: true,
                    bit_depth: BitDepthPolicy::Ten,
                    encoder_name: software_main10_available().then(|| "libx265".into()),
                    quality: Quality::Value(100),
                    geometry: OutputGeometry::Chart {
                        width: 512,
                        height: 64,
                        chart: reco_core::projection::SphericalMap::Cylinder(cyl),
                    },
                    ..Default::default()
                },
                StitchHooks::default(),
                &stop,
            )
            .unwrap();
            let s10v = ffprobe_video(&sdr10_out);
            assert_eq!(
                (
                    s10v["codec_name"].as_str(),
                    s10v["profile"].as_str(),
                    s10v["pix_fmt"].as_str(),
                    s10v["color_primaries"].as_str(),
                    s10v["color_transfer"].as_str(),
                    s10v["color_space"].as_str(),
                ),
                (
                    Some("hevc"),
                    Some("Main 10"),
                    Some("yuv420p10le"),
                    Some("bt709"),
                    Some("bt709"),
                    Some("bt709"),
                )
            );
            let raw = run_cmd(
                Command::new("ffmpeg")
                    .args(["-v", "error", "-i"])
                    .arg(&sdr10_out)
                    .args([
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "yuv420p10le",
                        "-frames:v",
                        "1",
                        "pipe:1",
                    ]),
            );
            let mid_row = 32 * 512 * 2;
            let distinct: std::collections::BTreeSet<u16> = raw[mid_row..mid_row + 512 * 2]
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            assert!(
                distinct.len() > 256,
                "10-bit SDR BT.709 host pipeline lost precision: only {} distinct luma codes",
                distinct.len()
            );

            // Explicit Reinhard tone-map + BitDepthPolicy::Ten produces 10-bit SDR BT.709 HEVC.
            let hdr_reinhard10 = dir.path().join("hdr_reinhard10.mp4");
            run_stitch_job(
                SourceSpec::stereo_files(hdr_in.as_path(), hdr_in.as_path()).into(),
                stereo_calibration(256, 256).into(),
                &hdr_reinhard10,
                StitchConfig {
                    bit_depth: BitDepthPolicy::Ten,
                    tone_map: ToneMapPolicy::Reinhard,
                    geometry: OutputGeometry::Fixed {
                        width: 256,
                        height: 256,
                        fixed_pose: None,
                    },
                    ..Default::default()
                },
                StitchHooks::default(),
                &stop,
            )
            .unwrap();
            let r10v = ffprobe_video(&hdr_reinhard10);
            assert_eq!(
                (
                    r10v["codec_name"].as_str(),
                    r10v["profile"].as_str(),
                    r10v["pix_fmt"].as_str(),
                    r10v["color_primaries"].as_str(),
                    r10v["color_transfer"].as_str(),
                    r10v["color_space"].as_str(),
                ),
                (
                    Some("hevc"),
                    Some("Main 10"),
                    Some("yuv420p10le"),
                    Some("bt709"),
                    Some("bt709"),
                    Some("bt709"),
                )
            );
        }

        // Verify BT.2020 NCL clamping/matrix fidelity on GPU stitch with 8-bit host decode.
        let gamut_in = dir.path().join("bt2020_gamut.mp4");
        let mut enc = VideoEncoder::open_rendered(
            &gamut_in,
            64,
            64,
            (30, 1),
            &EncoderConfig {
                encoder_name: Some("libx264".into()),
                color_metadata: HLG_META,
                ..Default::default()
            },
        )
        .unwrap();
        let mut samples = vec![168u8; 64 * 64];
        samples.extend([224, 16].repeat(32 * 32));
        for i in 0..4 {
            enc.consume(OutputFrame {
                data: &samples,
                width: 64,
                height: 64,
                format: PixelFormat::Nv12,
                pts_us: Some(i * 1_000_000 / 30),
            })
            .unwrap();
        }
        OutputSink::finish(&mut enc).unwrap();
        let gamut_out = dir.path().join("bt2020_stitched.mp4");
        run_stitch_job(
            SourceSpec::stereo_files(gamut_in.as_path(), gamut_in.as_path()).into(),
            stereo_calibration(64, 64).into(),
            &gamut_out,
            StitchConfig {
                force_cpu_decode: true,
                geometry: OutputGeometry::Fixed {
                    width: 64,
                    height: 64,
                    fixed_pose: None,
                },
                encoder_name: Some("libx265".into()),
                quality: Quality::Value(100),
                max_frames: Some(4),
                ..Default::default()
            },
            StitchHooks {
                on_session: Some(Box::new(|s, _| {
                    s.set_constrained_look(false);
                    Ok(())
                })),
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
        assert_color_metadata(&gamut_out, HLG_META, false);
        let mut dec = VideoDecoder::open_software(&gamut_out).unwrap();
        let f = dec.next_frame().unwrap().unwrap();
        let actual = [f.y[32 * 64 + 32], f.u[16 * 32 + 16], f.v[16 * 32 + 16]];
        assert!(
            actual
                .into_iter()
                .zip([164u8, 167, 25])
                .all(|(a, b)| a.abs_diff(b) <= 2),
            "{actual:?}"
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_session_main10_preserves_adjacent_10bit_luma_codes() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::geometry::RenderPose;
    use reco_core::gpu::{GpuContext, OutputFormat};
    use reco_core::projection::Cylinder;
    use reco_core::render::color::{YuvColor, YuvMatrix};
    use reco_core::render::renderer::{GpuPixelFormat, InputFormat};
    use reco_core::render::viewport::ViewportSize;
    use reco_core::session::{Session, SessionConfig, SinkOptions};
    use reco_core::wgpu;

    if !software_main10_available() {
        return;
    }
    let Ok(gpu) = GpuContext::new_blocking() else {
        return;
    };
    if !gpu
        .device()
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        return;
    }
    let cal = Calibration::new(
        vec![Lens::flat(P010_W, P010_H)],
        Cylinder::symmetric_deg(180.0, 90.0),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gpu_main10.mp4");
    let sink = VideoEncoder::open_rendered(
        &path,
        P010_W,
        P010_H,
        (30, 1),
        &EncoderConfig {
            software_only: true,
            ..p010_config(Transfer::SMPTE2084)
        },
    )
    .unwrap();
    let mut session = Session::with_gpu(
        gpu.clone(),
        SessionConfig {
            calibration: cal,
            stream_layout: vec![(P010_W, P010_H)].into(),
            viewport_size: ViewportSize {
                width: P010_W,
                height: P010_H,
            },
            output_format: OutputFormat::Rgb10a2Unorm,
            input_format: InputFormat::Nv12,
        },
    )
    .unwrap();
    session
        .add_sink(Box::new(sink), SinkOptions::inline_lossy())
        .unwrap();
    session.set_source_color(YuvColor::delivery(YuvMatrix::Bt2020Ncl));

    let upload = |w, h, fmt, data: &[u8]| {
        let tex = gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("p010-plane"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue().write_texture(
            tex.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(P010_W * 2),
                rows_per_image: None,
            },
            tex.size(),
        );
        tex.create_view(&Default::default())
    };
    let pixels = (P010_W * P010_H) as usize;
    let uv = upload(
        P010_W / 2,
        P010_H / 2,
        GpuPixelFormat::P010.uv_format(),
        &p010_word(512).repeat(pixels / 2),
    );
    for (i, code) in [512u16, 513].into_iter().enumerate() {
        let y = upload(
            P010_W,
            P010_H,
            GpuPixelFormat::P010.y_format(),
            &p010_word(code).repeat(pixels),
        );
        session
            .render_frame_imported_nv12(
                &[(&y, &uv)],
                RenderPose::default(),
                Some(i as i64 * 33_333),
            )
            .unwrap();
    }
    session.finish().unwrap();
    let decoded = decode_main10_vui(&path, Transfer::SMPTE2084, b"hvc1");
    assert_eq!(
        decoded
            .iter()
            .map(|f| p010_center(f, 0))
            .collect::<Vec<_>>(),
        [512, 513]
    );
}

#[test]
#[ignore = "requires explicitly selected native encoders"]
fn selected_encoders_preserve_rendered_colors() {
    for name in std::env::var("RECO_TEST_ENCODERS")
        .expect("set RECO_TEST_ENCODERS")
        .split(',')
    {
        let count = std::env::var("RECO_TEST_ENCODE_FRAMES")
            .map(|v| v.parse().unwrap())
            .unwrap_or(3);
        check_rendered_colors(
            name,
            std::env::var("RECO_TEST_ENCODER_DEVICE").ok(),
            count,
            Container::Mp4,
        );
    }
}

#[test]
#[ignore = "requires HEVC Main 10 capable NVENC hardware"]
fn automatic_main10_prefers_nvenc() {
    encode_and_verify_p010(&p010_config(Transfer::SMPTE2084), "hevc_nvenc", b"hvc1");
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires a Main 10 capable VAAPI render device in RECO_TEST_ENCODER_DEVICE"]
fn explicit_main10_vaapi_upload() {
    let device = std::env::var("RECO_TEST_ENCODER_DEVICE").expect("set RECO_TEST_ENCODER_DEVICE");
    encode_and_verify_p010(
        &EncoderConfig {
            encoder_name: Some("hevc_vaapi".into()),
            device: Some(device),
            ..p010_config(Transfer::SMPTE2084)
        },
        "hevc_vaapi",
        b"hev1",
    );
}

#[test]
fn hdr10_static_metadata_survives_file_probe_and_mp4_passthrough_encode() {
    if !software_main10_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let src_path = dir.path().join("hdr10_in.mp4");
    run_cmd(
        Command::new("ffmpeg").args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x408040:s=128x128:r=30:d=0.1",
            "-pix_fmt",
            "yuv420p10le",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-x265-params",
            "log-level=error:hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=850,203",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            "-color_range",
            "tv",
            src_path.to_str().unwrap(),
        ]),
    );

    let source = FileSource::open_host(
        &[FileInput::single(&src_path)],
        reco_core::calibration::FrameSync::ZERO,
        true,
    )
    .expect("open HDR10 source");
    let probed = source.color_metadata();
    assert!(probed.is_hdr());
    assert!(
        probed.hdr_static.has_mastering_display(),
        "expected mdcv from HDR10 source"
    );
    assert!(
        probed.hdr_static.has_content_light(),
        "expected clli from HDR10 source"
    );

    let out_path = dir.path().join("hdr10_out.mp4");
    let mut cfg = p010_config(Transfer::SMPTE2084);
    cfg.software_only = true;
    cfg.color_metadata = probed;
    let mut enc = VideoEncoder::open_rendered(&out_path, 128, 128, (30, 1), &cfg)
        .expect("open 10-bit HEVC encoder");
    let y = vec![512u16 << 6; 128 * 128];
    let uv = vec![512u16 << 6; 128 * 64];
    let mut p010 = Vec::with_capacity((y.len() + uv.len()) * 2);
    for &sample in y.iter().chain(uv.iter()) {
        p010.extend_from_slice(&sample.to_ne_bytes());
    }
    for i in 0..3i64 {
        enc.consume(OutputFrame {
            data: &p010,
            width: 128,
            height: 128,
            pts_us: Some(i * 33_333),
            format: PixelFormat::P010,
        })
        .expect("deliver P010 frame");
    }
    OutputSink::finish(&mut enc).expect("finish HDR10 output");

    // Verify container-level mdcv + clli survive on the emitted MP4 stream.
    let probe_out = String::from_utf8(run_cmd(Command::new("ffprobe").args([
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream_side_data",
        out_path.to_str().unwrap(),
    ])))
    .unwrap();
    assert!(
        probe_out.contains("Mastering display metadata"),
        "expected mdcv on output stream, got:\n{probe_out}"
    );
    assert!(
        probe_out.contains("Content light level metadata"),
        "expected clli on output stream, got:\n{probe_out}"
    );
    assert!(
        probe_out.contains("max_content=850") && probe_out.contains("max_average=203"),
        "expected MaxCLL=850 MaxFALL=203 on output stream, got:\n{probe_out}"
    );

    // Re-probing the emitted MP4 captures container-level mdcv + clli directly.
    let reopened = FileSource::open_host(
        &[FileInput::single(&out_path)],
        reco_core::calibration::FrameSync::ZERO,
        true,
    )
    .expect("reopen emitted HDR10 MP4");
    assert_eq!(reopened.color_metadata().hdr_static, probed.hdr_static);

    // Chained segments with conflicting MaxCLL (850 vs 1100) must drop clli while keeping mdcv,
    // even when a second camera still carries MaxCLL=850.
    let src_1100 = dir.path().join("hdr10_in_1100.mp4");
    run_cmd(
        Command::new("ffmpeg").args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x408040:s=128x128:r=30:d=0.1",
            "-pix_fmt",
            "yuv420p10le",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-x265-params",
            "log-level=error:hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1100,203",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            "-color_range",
            "tv",
            src_1100.to_str().unwrap(),
        ]),
    );
    let chained = FileSource::open_host(
        &[
            FileInput::from_segments(vec![src_path.clone(), src_1100.clone()]).unwrap(),
            FileInput::from_segments(vec![src_path.clone(), src_path.clone()]).unwrap(),
        ],
        reco_core::calibration::FrameSync::ZERO,
        true,
    )
    .expect("open chained HDR10 stereo source");
    let chained_hdr = chained.color_metadata().hdr_static;
    assert!(
        chained_hdr.has_mastering_display(),
        "matching mdcv should survive chained conflict"
    );
    assert!(
        !chained_hdr.has_content_light(),
        "conflicting MaxCLL across chained segments must drop clli"
    );
}
