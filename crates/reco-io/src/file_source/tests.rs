//! FileSource state-machine, non-seekable discovery, keyframe seeking, and drift-slip tests.

use super::*;

fn mock_source(messages: Vec<Message<SourceFrame>>) -> FileSource {
    let (tx, rx) = std::sync::mpsc::sync_channel(messages.len());
    for m in messages {
        tx.send(m).unwrap();
    }
    let mut source = FileSource::new(
        &[],
        FrameSync::ZERO,
        Probe {
            info: SourceInfo {
                layout: StreamLayout::separate(vec![(2, 2); 2]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: None,
            },
            backend: DecodeBackend::Software,
            #[cfg(feature = "gpu")]
            any_hw_decoder: false,
            full_range: false,
            matrix: Default::default(),
            color: Default::default(),
            #[cfg(feature = "gpu")]
            pixel_formats: vec![reco_core::render::renderer::GpuPixelFormat::Nv12; 2],
            #[cfg(feature = "gpu")]
            native_fallback_reason: Some("camera 0 uses software decode".into()),
            rotations: vec![0],
            camera_fps: vec![],
            counts: vec![],
            exact_counts: vec![],
            seekable: vec![],
            is_10bit: vec![false; 2],
            codecs: vec![None; 2],
            host_nv12: vec![false; 2],
        },
        Backend::Host {
            software_decode: true,
            format: HostFormat::Yuv420p,
            d3d11_adapter_index: None,
        },
    );
    source.stream = Some(Restartable::from_receiver(rx));
    source
}

fn ok_frame() -> Message<SourceFrame> {
    Ok(Some(SourceFrame::untimed(
        reco_core::source::FrameSet::Yuv420p(vec![]),
    )))
}

fn err_msg() -> Message<SourceFrame> {
    Err(SourceError::Read {
        reason: "decode failed".into(),
    })
}

fn write_numbered_mkv(path: &std::path::Path, frames: usize, base_luma: u8) {
    let cfg = crate::ffmpeg::encoder::EncoderConfig {
        encoder_name: Some("ffv1".into()),
        container: crate::output::Container::Mkv,
        gop_size: Some(1),
        ..Default::default()
    };
    let mut enc =
        crate::ffmpeg::encoder::VideoEncoder::new(path, 64, 64, ffmpeg_next::Rational(30, 1), &cfg)
            .unwrap();
    let mut pixels = vec![128u8; 64 * 64 * 3 / 2];
    for i in 0..frames {
        pixels[..64 * 64].fill(base_luma + (i as u8) * 10);
        enc.write_nv12_frame(&pixels, None).unwrap();
    }
    enc.finish().unwrap();
}

fn plane_luma(frame: &SourceFrame, cam: usize) -> u8 {
    let reco_core::source::FrameSet::Yuv420p(planes) = &frame.images else {
        panic!("expected host YUV420P planes");
    };
    planes[cam].y[32 * 64 + 32]
}

fn decode_index(frame: &SourceFrame, cam: usize) -> usize {
    let reco_core::source::FrameSet::Yuv420p(planes) = &frame.images else {
        panic!("expected host YUV420P planes");
    };
    let (w, h) = (planes[cam].size.0 as usize, planes[cam].size.1 as usize);
    let hi = ((planes[cam].y[(h / 4) * w + w / 2] as i32 - 24 + 3) / 7).max(0) as usize;
    let lo = ((planes[cam].y[(3 * h / 4) * w + w / 2] as i32 - 24 + 6) / 12).max(0) as usize;
    hi * 16 + lo
}

#[allow(clippy::too_many_arguments)]
fn write_indexed(
    path: &std::path::Path,
    codec_name: &str,
    frames: usize,
    gop: u32,
    b_frames: usize,
    enc_opts: &[(&str, &str)],
    mux_opts: &[(&str, &str)],
    enc_tb: (i32, i32),
    rate: (i32, i32),
    pts_for: impl Fn(usize) -> i64,
    index_offset: usize,
) {
    use ffmpeg_next::{self as ffmpeg, Rescale as _};
    crate::init();
    let (w, h) = (64u32, 64u32);
    let codec = ffmpeg::encoder::find_by_name(codec_name).expect("test encoder");
    let mut output = ffmpeg::format::output(path).unwrap();
    let mut stream = output.add_stream(codec).unwrap();
    let mut enc = ffmpeg::codec::context::Context::new_with_codec(codec)
        .encoder()
        .video()
        .unwrap();
    enc.set_width(w);
    enc.set_height(h);
    enc.set_format(ffmpeg::format::Pixel::YUV420P);
    enc.set_time_base(enc_tb);
    enc.set_frame_rate(Some(rate));
    enc.set_gop(gop);
    enc.set_max_b_frames(b_frames);
    enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
    stream.set_parameters(&enc);
    let mut opts = ffmpeg::Dictionary::new();
    for &(k, v) in enc_opts {
        opts.set(k, v);
    }
    let mut enc = enc.open_with(opts).unwrap();
    stream.set_parameters(&enc);
    stream.set_time_base(enc_tb);
    if mux_opts.is_empty() {
        output.write_header().unwrap();
    } else {
        let mut dict = ffmpeg::Dictionary::new();
        for &(k, v) in mux_opts {
            dict.set(k, v);
        }
        output.write_header_with(dict).unwrap();
    }
    let stream_tb = output.stream(0).unwrap().time_base();
    let default_dur = 1_i64
        .rescale(
            ffmpeg::Rational(rate.1, rate.0),
            ffmpeg::Rational(enc_tb.0, enc_tb.1),
        )
        .max(1);
    let drain = |enc: &mut ffmpeg::encoder::video::Encoder,
                 out: &mut ffmpeg::format::context::Output| loop {
        let mut pkt = ffmpeg::Packet::empty();
        match enc.receive_packet(&mut pkt) {
            Ok(()) => {
                pkt.set_stream(0);
                if pkt.duration() <= 0 {
                    pkt.set_duration(default_dur);
                }
                pkt.rescale_ts(enc_tb, stream_tb);
                pkt.write_interleaved(out).unwrap();
            }
            Err(ffmpeg::Error::Eof) => break,
            Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
            Err(e) => panic!("encode: {e}"),
        }
    };
    let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, w, h);
    let stride = frame.stride(0);
    for i in 0..frames {
        let idx = index_offset + i;
        let (hi, lo) = (24 + (idx / 16) as u8 * 7, 24 + (idx % 16) as u8 * 12);
        for row in 0..h as usize {
            let val = if row < h as usize / 2 { hi } else { lo };
            frame.data_mut(0)[row * stride..row * stride + w as usize].fill(val);
        }
        frame.data_mut(1).fill(128);
        frame.data_mut(2).fill(128);
        let pts = pts_for(i);
        let dur = if i + 1 < frames {
            (pts_for(i + 1) - pts).max(1)
        } else if i > 0 {
            (pts - pts_for(i - 1)).max(1)
        } else {
            default_dur
        };
        frame.set_pts(Some(pts));
        // SAFETY: `frame` owns a live AVFrame.
        unsafe { (*frame.as_mut_ptr()).duration = dur };
        enc.send_frame(&frame).unwrap();
        drain(&mut enc, &mut output);
    }
    enc.send_eof().unwrap();
    drain(&mut enc, &mut output);
    output.write_trailer().unwrap();
}

const FAST_H264: &[(&str, &str)] = &[
    ("preset", "ultrafast"),
    ("crf", "14"),
    ("x264-params", "scenecut=0:bframes=0"),
];

#[test]
fn segment_counts_polling_errors_eof_and_forward_seek_contracts() {
    let counts = vec![Some(vec![10, 30, 20]), Some(vec![40, 30])];
    assert_eq!(frame_set_count(&counts, FrameSync::ZERO), Some(60));
    assert_eq!(
        frame_set_count(&counts, FrameSync::with_offset(20)),
        Some(50)
    );
    assert_eq!(
        frame_set_count(&counts, FrameSync::with_offset(-20)),
        Some(40)
    );
    assert_eq!(
        frame_set_count(&[Some(vec![10]), None], FrameSync::ZERO),
        None
    );
    assert_eq!(
        frame_set_count(&[Some(vec![u64::MAX, 1])], FrameSync::ZERO),
        None
    );
    assert_eq!(frame_set_count(&[], FrameSync::ZERO), None);

    let mut cached = mock_source(vec![]);
    cached.probe.counts = vec![Some(vec![100, 300, 200]), None];
    assert_eq!(
        cached.segment_frame_counts(0),
        Some([100, 300, 200].as_slice())
    );
    assert_eq!(cached.segment_frame_counts(1), None);
    assert_eq!(cached.segment_frame_counts(2), None);

    // Sticky errors, EOF, unexpected disconnect, and forward-seek preservation.
    for polling in [false, true] {
        let mut s = mock_source(vec![ok_frame(), err_msg()]);
        assert!(s.next_frame().unwrap().is_some());
        let r = if polling {
            s.try_next_frame()
        } else {
            s.next_frame()
        };
        assert!(r.err().unwrap().to_string().contains("decode failed"));
        assert!(
            s.next_frame()
                .err()
                .unwrap()
                .to_string()
                .contains("decode failed")
        );
        assert!(
            s.try_next_frame()
                .err()
                .unwrap()
                .to_string()
                .contains("decode failed")
        );
        assert!(!s.is_exhausted() && s.current_frame == 1);

        let mut disc = mock_source(vec![]);
        let r = if polling {
            disc.try_next_frame()
        } else {
            disc.next_frame()
        };
        assert!(r.err().unwrap().to_string().contains("disconnected"));
        assert!(!disc.is_exhausted());

        for failed in [false, true] {
            let term = if failed { err_msg() } else { Ok(None) };
            let mut s = mock_source(vec![ok_frame(), term]);
            s.seek(3).unwrap();
            assert_eq!(s.current_frame, 0);
            let r = if polling {
                assert!(s.try_next_frame().unwrap().is_none() && !s.is_exhausted());
                s.try_next_frame()
            } else {
                s.next_frame()
            };
            assert_eq!(r.is_err(), failed);
            assert_eq!(s.is_exhausted(), !failed);
            assert_eq!(s.current_frame, 1);
        }
    }

    // Bounded forward-seek polling & target replacement.
    let mut s = mock_source((0..12).map(|_| ok_frame()).collect());
    s.seek(9).unwrap();
    assert!(s.try_next_frame().unwrap().is_none() && s.current_frame == 1);
    s.seek(2).unwrap();
    assert!(s.try_next_frame().unwrap().is_none());
    assert!(s.try_next_frame().unwrap().is_some() && s.current_frame == 3);
    assert!(s.next_frame().unwrap().is_some() && s.current_frame == 4);
}

#[test]
fn non_seekable_seeking_and_runtime_http_discovery() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let (left, right) = (dir.path().join("left.mkv"), dir.path().join("right.mkv"));
    write_numbered_mkv(&left, 12, 24);
    write_numbered_mkv(&right, 12, 30);

    let mut source = FileSource::open_host(
        &[FileInput::single(left.clone()), FileInput::single(right)],
        FrameSync::with_offset(2),
        true,
    )
    .unwrap();
    source.inputs.set_seekable(0, false);
    for target in [3u64, 7, 1] {
        source.seek(target).unwrap();
        let frame = source.next_frame().unwrap().unwrap();
        assert_eq!(plane_luma(&frame, 0), 24 + (target as u8) * 10);
        assert_eq!(plane_luma(&frame, 1), 30 + (target as u8 + 2) * 10);
    }

    // Runtime HTTP non-seekability discovery remembered across subsequent seeks.
    let payload = Arc::new(std::fs::read(&left).unwrap());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let opens = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let (t_opens, t_stop, t_data) = (opens.clone(), stop.clone(), payload.clone());
    let server = std::thread::spawn(move || {
        let mut hs = Vec::new();
        while let Ok((mut s, _)) = listener.accept() {
            if t_stop.load(Ordering::Acquire) {
                break;
            }
            t_opens.fetch_add(1, Ordering::AcqRel);
            let data = t_data.clone();
            hs.push(std::thread::spawn(move || {
                let _ = s.read(&mut [0u8; 4096]);
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: none\r\nConnection: close\r\n\r\n",
                    data.len()
                );
                if s.write_all(hdr.as_bytes()).is_ok() {
                    let _ = s.write_all(&data);
                }
                let _ = s.shutdown(std::net::Shutdown::Write);
            }));
        }
        hs.into_iter().for_each(|h| {
            let _ = h.join();
        });
    });

    let url = std::path::PathBuf::from(format!("http://{addr}/cam0.mkv"));
    let inputs = Arc::new(DecodeInputs::new(
        &[FileInput::single(url)],
        FrameSync::ZERO,
        Backend::Host {
            software_decode: true,
            format: HostFormat::Yuv420p,
            d3d11_adapter_index: None,
        },
        &[true],
        &[],
        &[],
        &[],
        false,
        Default::default(),
        &[],
    ));
    let read_target = |target: u64, drain: bool| {
        let wi = inputs.clone();
        let (stream, worker) = Restartable::new(move |tx, s| wi.run(target, tx, s)).unwrap();
        let mut out = Vec::new();
        while let Some(f) = stream.receive().unwrap() {
            out.push(plane_luma(&f, 0));
            if !drain {
                break;
            }
        }
        drop(stream);
        let _ = worker.join();
        out
    };
    assert_eq!(read_target(0, true).len(), 12);
    assert!(!inputs.is_seekable(0));
    assert_eq!(opens.load(Ordering::Acquire), 1);
    assert_eq!(read_target(6, false), vec![24 + 60]);
    assert_eq!(opens.load(Ordering::Acquire), 2);
    assert_eq!(read_target(2, false), vec![24 + 20]);
    assert_eq!(opens.load(Ordering::Acquire), 3);

    stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    server.join().unwrap();
}

#[test]
fn keyframe_fast_seek_cfr_vfr_nonzero_start_chained_and_fmp4() {
    let dir = tempfile::tempdir().unwrap();
    let jitter = |i: usize| {
        let j = [0, 360, -270, 180, -330][i % 5];
        (i as i64) * 3000 + if i == 0 { 0 } else { j }
    };
    let fixtures = [
        (
            dir.path().join("cfr.mp4"),
            (1, 30),
            Box::new(|i: usize| i as i64) as Box<dyn Fn(usize) -> i64>,
        ),
        (
            dir.path().join("cfr.mkv"),
            (1, 30),
            Box::new(|i: usize| i as i64),
        ),
        (dir.path().join("vfr.mp4"), (1, 90_000), Box::new(jitter)),
        (dir.path().join("vfr.mkv"), (1, 90_000), Box::new(jitter)),
        (
            dir.path().join("nz.mp4"),
            (1, 90_000),
            Box::new(|i: usize| 450_000 + (i as i64) * 3000),
        ),
        (
            dir.path().join("nz.mkv"),
            (1, 90_000),
            Box::new(|i: usize| 450_000 + (i as i64) * 3000),
        ),
    ];
    for (path, tb, pts) in &fixtures {
        write_indexed(
            path,
            "libx264",
            420,
            30,
            0,
            FAST_H264,
            &[],
            *tb,
            (30, 1),
            pts,
            0,
        );
        let mut src =
            FileSource::open_host(&[FileInput::single(path.clone())], FrameSync::ZERO, true)
                .unwrap();
        for target in [375u64, 45, 395, 135] {
            src.seek(target).unwrap();
            let f = src.next_frame().unwrap().unwrap();
            assert_eq!(
                decode_index(&f, 0),
                target as usize,
                "{}@{target}",
                path.display()
            );
            let (decoded, fallbacks) = src.inputs.take_seek_stats();
            assert_eq!(fallbacks, 0, "{}@{target}", path.display());
            assert!(
                decoded <= 70,
                "{}@{target}: decoded {decoded}",
                path.display()
            );
        }
    }

    // Direct 3-segment chained seek + mismatched dimension rejection/recovery.
    let segs: Vec<_> = (0..3)
        .map(|s| {
            let p = dir.path().join(format!("seg{s}.mp4"));
            write_indexed(
                &p,
                "libx264",
                120,
                30,
                0,
                FAST_H264,
                &[],
                (1, 30),
                (30, 1),
                |i| i as i64,
                s * 120,
            );
            p
        })
        .collect();
    let chain = FileInput::from_segments(segs.clone()).unwrap();
    let mut src =
        FileSource::open_host(&[chain.clone(), chain], FrameSync::with_offset(5), true).unwrap();
    src.seek(310).unwrap();
    let f = src.next_frame().unwrap().unwrap();
    assert_eq!((decode_index(&f, 0), decode_index(&f, 1)), (310, 315));
    let (decoded, fallbacks) = src.inputs.take_seek_stats();
    assert!(fallbacks == 0 && decoded <= 120);

    // Mismatched second segment dimension rejected and recoverable via seek(0).
    let big = dir.path().join("big.mp4");
    let cfg = crate::ffmpeg::encoder::EncoderConfig {
        encoder_name: Some("libx264".into()),
        gop_size: Some(15),
        ..Default::default()
    };
    let mut enc = crate::ffmpeg::encoder::VideoEncoder::new(
        &big,
        128,
        96,
        ffmpeg_next::Rational(30, 1),
        &cfg,
    )
    .unwrap();
    for _ in 0..30 {
        enc.write_nv12_frame(&vec![128u8; 128 * 96 * 3 / 2], None)
            .unwrap();
    }
    enc.finish().unwrap();
    let mut mis = FileSource::open_host(
        &[FileInput::from_segments(vec![segs[0].clone(), big]).unwrap()],
        FrameSync::ZERO,
        true,
    )
    .unwrap();
    for bad in [130u64, 150] {
        mis.seek(bad).unwrap();
        assert!(
            mis.next_frame()
                .err()
                .unwrap()
                .to_string()
                .contains("decoded dimensions changed")
        );
        assert!(!mis.is_exhausted());
    }
    mis.seek(0).unwrap();
    assert!(mis.next_frame().unwrap().is_some());

    // Non-indexed chained MKV learns segment boundary on first walk, then jumps directly.
    let (m0, m1) = (dir.path().join("m0.mkv"), dir.path().join("m1.mkv"));
    write_indexed(
        &m0,
        "libx264",
        90,
        30,
        0,
        FAST_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    write_indexed(
        &m1,
        "libx264",
        90,
        30,
        0,
        FAST_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        90,
    );
    let mut mkv = FileSource::open_host(
        &[FileInput::from_segments(vec![m0, m1]).unwrap()],
        FrameSync::ZERO,
        true,
    )
    .unwrap();
    mkv.seek(140).unwrap();
    assert_eq!(decode_index(&mkv.next_frame().unwrap().unwrap(), 0), 140);
    let _ = mkv.inputs.take_seek_stats();
    mkv.seek(165).unwrap();
    assert_eq!(decode_index(&mkv.next_frame().unwrap().unwrap(), 0), 165);
    let (decoded, fallbacks) = mkv.inputs.take_seek_stats();
    assert!(fallbacks == 0 && decoded <= 40);

    // Fragmented MP4 partial moov/sidx guard.
    for (tag, flags) in [
        ("frag", "frag_keyframe+default_base_moof"),
        ("sidx", "frag_keyframe+default_base_moof+global_sidx"),
    ] {
        let (f0, f1) = (
            dir.path().join(format!("{tag}0.mp4")),
            dir.path().join(format!("{tag}1.mp4")),
        );
        write_indexed(
            &f0,
            "libx264",
            90,
            30,
            0,
            FAST_H264,
            &[("movflags", flags)],
            (1, 30),
            (30, 1),
            |i| i as i64,
            0,
        );
        write_indexed(
            &f1,
            "libx264",
            90,
            30,
            0,
            FAST_H264,
            &[("movflags", flags)],
            (1, 30),
            (30, 1),
            |i| i as i64,
            90,
        );
        assert!(
            VideoDecoder::open_software(&f0)
                .unwrap()
                .full_frame_index_count()
                .is_none()
        );
        let mut s = FileSource::open_host(
            &[FileInput::from_segments(vec![f0, f1]).unwrap()],
            FrameSync::ZERO,
            true,
        )
        .unwrap();
        for target in [45u64, 135] {
            s.seek(target).unwrap();
            assert_eq!(
                decode_index(&s.next_frame().unwrap().unwrap(), 0),
                target as usize
            );
        }
    }
}

#[test]
fn open_gop_h264_and_hevc_mp4_and_mkv_seek_exact_ordinals() {
    let dir = tempfile::tempdir().unwrap();
    for ext in ["mp4", "mkv"] {
        let (h264, hevc) = (
            dir.path().join(format!("og_h264.{ext}")),
            dir.path().join(format!("og_hevc.{ext}")),
        );
        write_indexed(
            &h264,
            "libx264",
            48,
            12,
            3,
            &[
                ("crf", "10"),
                ("x264-params", "b-adapt=0:scenecut=0:open-gop=1"),
            ],
            &[],
            (1001, 30_000),
            (30_000, 1001),
            |i| i as i64,
            0,
        );
        write_indexed(
            &hevc,
            "libx265",
            48,
            12,
            3,
            &[("crf", "12"), ("x265-params", "log-level=error:open-gop=1")],
            &[],
            (1, 30),
            (30, 1),
            |i| i as i64,
            0,
        );
        for path in [&h264, &hevc] {
            if ext == "mp4" {
                assert_eq!(
                    VideoDecoder::open_software(path)
                        .unwrap()
                        .full_frame_index_count(),
                    Some(48)
                );
            }
            let mut src =
                FileSource::open_host(&[FileInput::single(path.clone())], FrameSync::ZERO, true)
                    .unwrap();
            for target in [47u64, 37, 36, 35, 34, 25, 24, 23, 12, 11, 1, 0] {
                src.seek(target).unwrap();
                let f = src.next_frame().unwrap().unwrap();
                assert_eq!(
                    decode_index(&f, 0),
                    target as usize,
                    "{}@{target}",
                    path.display()
                );
                if ext == "mp4" {
                    assert_eq!(src.inputs.take_seek_stats().1, 0);
                }
            }
        }
    }
}

#[test]
fn stereo_drift_slip_drops_repeats_and_seeks_consistently() {
    let dir = tempfile::tempdir().unwrap();
    const TOTAL: usize = 160;
    let (left, right) = (dir.path().join("left.mp4"), dir.path().join("right.mp4"));
    for p in [&left, &right] {
        write_indexed(
            p,
            "libx264",
            TOTAL,
            30,
            0,
            FAST_H264,
            &[],
            (1, 30),
            (30, 1),
            |i| i as i64,
            0,
        );
    }
    let inputs = [FileInput::single(left), FileInput::single(right)];

    for (offset, drift_ppm) in [(3_i64, 10_000.0_f64), (-4_i64, -10_000.0_f64)] {
        let sync = FrameSync::new(offset, drift_ppm).unwrap();
        let expected_total = sync.aligned_frame_count(TOTAL as u64, TOTAL as u64);
        let mut src = FileSource::open_host(&inputs, sync, true).unwrap();
        assert_eq!(src.total_frames(), Some(expected_total));

        let mut pairs = Vec::new();
        while let Some(f) = src.next_frame().unwrap() {
            pairs.push((decode_index(&f, 0) as u64, decode_index(&f, 1) as u64));
        }
        assert_eq!(pairs.len() as u64, expected_total);
        for (n, &(l, r)) in pairs.iter().enumerate() {
            assert_eq!(l, sync.camera_frame(2, 0, n as u64).unwrap());
            assert_eq!(r, sync.camera_frame(2, 1, n as u64).unwrap());
        }
        assert_eq!(
            pairs[50].1 - pairs[49].1,
            if drift_ppm > 0.0 { 2 } else { 0 }
        );

        for target in [49_u64, 50, 51, 149, 150, 48, 50] {
            if target >= expected_total {
                continue;
            }
            src.seek(target).unwrap();
            for step in 0..3_u64 {
                let n = target + step;
                if n >= expected_total {
                    break;
                }
                let f = src.next_frame().unwrap().unwrap();
                assert_eq!(
                    (decode_index(&f, 0) as u64, decode_index(&f, 1) as u64),
                    pairs[n as usize]
                );
            }
        }
        src.inputs.set_seekable(1, false);
        src.seek(50).unwrap();
        for step in 0..3_u64 {
            let f = src.next_frame().unwrap().unwrap();
            assert_eq!(
                (decode_index(&f, 0) as u64, decode_index(&f, 1) as u64),
                pairs[50 + step as usize]
            );
        }
    }
}

#[test]
fn mixed_bit_depth_host_decode_and_one_tick_timestamp_seek() {
    use ffmpeg_next as ffmpeg;

    let dir = tempfile::tempdir().unwrap();
    let eight_bit = dir.path().join("cam8.mkv");
    let ten_bit = dir.path().join("cam10.mkv");
    write_numbered_mkv(&eight_bit, 4, 40);

    // Encode a 10-bit YUV420P10LE FFV1 clip for camera 1.
    crate::init();
    let (w, h) = (64u32, 64u32);
    let codec = ffmpeg::encoder::find_by_name("ffv1").expect("ffv1 encoder");
    let mut out = ffmpeg::format::output(&ten_bit).unwrap();
    let mut stream = out.add_stream(codec).unwrap();
    let mut enc = ffmpeg::codec::context::Context::new_with_codec(codec)
        .encoder()
        .video()
        .unwrap();
    enc.set_width(w);
    enc.set_height(h);
    enc.set_format(ffmpeg::format::Pixel::YUV420P10LE);
    enc.set_time_base((1, 30));
    enc.set_frame_rate(Some((30, 1)));
    enc.set_gop(1);
    let mut enc = enc.open().unwrap();
    stream.set_parameters(&enc);
    stream.set_time_base((1, 30));
    out.write_header().unwrap();
    let stream_tb = out.stream(0).unwrap().time_base();
    let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P10LE, w, h);
    let y_stride = frame.stride(0);
    let u_stride = frame.stride(1);
    let v_stride = frame.stride(2);
    for i in 0..4usize {
        let luma10 = (240u16 + (i as u16) * 40).to_le_bytes();
        for row in 0..h as usize {
            for col in 0..w as usize {
                let off = row * y_stride + col * 2;
                frame.data_mut(0)[off..off + 2].copy_from_slice(&luma10);
            }
        }
        let chroma10 = 512u16.to_le_bytes();
        for (plane, stride) in [(1, u_stride), (2, v_stride)] {
            for row in 0..(h / 2) as usize {
                for col in 0..(w / 2) as usize {
                    let off = row * stride + col * 2;
                    frame.data_mut(plane)[off..off + 2].copy_from_slice(&chroma10);
                }
            }
        }
        frame.set_pts(Some(i as i64));
        enc.send_frame(&frame).unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        while enc.receive_packet(&mut pkt).is_ok() {
            pkt.set_stream(0);
            pkt.rescale_ts((1, 30), stream_tb);
            pkt.write_interleaved(&mut out).unwrap();
        }
    }
    enc.send_eof().unwrap();
    let mut pkt = ffmpeg::Packet::empty();
    while enc.receive_packet(&mut pkt).is_ok() {
        pkt.set_stream(0);
        pkt.rescale_ts((1, 30), stream_tb);
        pkt.write_interleaved(&mut out).unwrap();
    }
    out.write_trailer().unwrap();

    // Mixed 8-bit + 10-bit inputs must open and decode cleanly on the host path.
    let mut mixed = FileSource::open_host(
        &[FileInput::single(eight_bit), FileInput::single(ten_bit)],
        FrameSync::ZERO,
        true,
    )
    .unwrap();
    let mut decoded_pairs = 0usize;
    while let Some(f) = mixed.next_frame().unwrap() {
        assert_eq!(plane_luma(&f, 0), 40 + (decoded_pairs as u8) * 10);
        let expected_cam1 = 60 + (decoded_pairs as u8) * 10;
        assert!(
            plane_luma(&f, 1).abs_diff(expected_cam1) <= 1,
            "camera 1 frame {decoded_pairs}: got {}, expected ~{expected_cam1}",
            plane_luma(&f, 1)
        );
        decoded_pairs += 1;
    }
    assert_eq!(decoded_pairs, 4);

    // One-tick-per-frame timestamp seek must reach the exact last frame without EOF overshoot.
    let one_tick = dir.path().join("one_tick.mp4");
    write_indexed(
        &one_tick,
        "libx264",
        20,
        5,
        0,
        FAST_H264,
        &[
            ("movflags", "frag_keyframe+empty_moov"),
            ("video_track_timescale", "30"),
        ],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    let dec = VideoDecoder::open_software(&one_tick).unwrap();
    assert_eq!(dec.full_frame_index_count(), None);
    let timing = dec.stream_timing().unwrap();
    assert_eq!(timing.frame_ticks, 1);
    drop(dec);

    let mut src =
        FileSource::open_host(&[FileInput::single(one_tick)], FrameSync::ZERO, true).unwrap();
    for target in [19u64, 18, 5, 0, 19] {
        src.seek(target).unwrap();
        let f = src
            .next_frame()
            .unwrap()
            .unwrap_or_else(|| panic!("one-tick seek to frame {target} returned EOF"));
        assert_eq!(decode_index(&f, 0), target as usize);
        assert_eq!(src.inputs.take_seek_stats().1, 0);
    }
}

#[test]
fn mixed_bit_depth_host_format_range_rejection_and_native_fallback_diagnostics() {
    use ffmpeg_next as ffmpeg;

    let make_probe = |is_10bit: Vec<bool>, host_nv12: Vec<bool>, any_hw_decoder: bool| Probe {
        info: SourceInfo {
            layout: StreamLayout::separate(vec![(64, 64); is_10bit.len()]),
            fps: 30.0,
            fps_rational: Some((30, 1)),
            total_frames: Some(4),
        },
        backend: if any_hw_decoder {
            DecodeBackend::Cuda
        } else {
            DecodeBackend::Software
        },
        #[cfg(feature = "gpu")]
        any_hw_decoder,
        full_range: false,
        matrix: Default::default(),
        color: Default::default(),
        rotations: vec![0; is_10bit.len()],
        camera_fps: vec![Some(30.0); is_10bit.len()],
        counts: vec![Some(vec![4]); is_10bit.len()],
        exact_counts: vec![vec![Some(4)]; is_10bit.len()],
        seekable: vec![true; is_10bit.len()],
        codecs: vec![Some("hevc"); is_10bit.len()],
        is_10bit,
        host_nv12,
        #[cfg(feature = "gpu")]
        pixel_formats: vec![
            reco_core::render::renderer::GpuPixelFormat::P010,
            reco_core::render::renderer::GpuPixelFormat::Nv12,
        ],
        #[cfg(feature = "gpu")]
        native_fallback_reason: Some("mixed decode backends".into()),
    };

    // Host fallback policy: homogeneous 10-bit -> P010 (when allowed), homogeneous HW 8-bit -> NV12,
    // mixed 10-bit + 8-bit -> homogeneous YUV420P.
    assert_eq!(
        make_probe(vec![true, true], vec![false, false], true).host_format(true),
        HostFormat::P010
    );
    assert_eq!(
        make_probe(vec![true, true], vec![false, false], true).host_format(false),
        HostFormat::Yuv420p
    );
    assert_eq!(
        make_probe(vec![false, false], vec![true, true], true).host_format(true),
        HostFormat::Nv12
    );
    assert_eq!(
        make_probe(vec![true, false], vec![false, true], true).host_format(true),
        HostFormat::Yuv420p
    );
    assert_eq!(
        make_probe(vec![false, true], vec![true, false], true).host_format(true),
        HostFormat::Yuv420p
    );

    // Mixed 10-bit + 8-bit with differing limited vs full color range must still be rejected.
    let dir = tempfile::tempdir().unwrap();
    let limited_8 = dir.path().join("limited8.mkv");
    let full_10 = dir.path().join("full10.mkv");
    write_numbered_mkv(&limited_8, 2, 40);

    crate::init();
    let (w, h) = (64u32, 64u32);
    let codec = ffmpeg::encoder::find_by_name("ffv1").expect("ffv1 encoder");
    let mut out = ffmpeg::format::output(&full_10).unwrap();
    let mut stream = out.add_stream(codec).unwrap();
    let mut enc = ffmpeg::codec::context::Context::new_with_codec(codec)
        .encoder()
        .video()
        .unwrap();
    enc.set_width(w);
    enc.set_height(h);
    enc.set_format(ffmpeg::format::Pixel::YUV420P10LE);
    enc.set_color_range(ffmpeg::util::color::Range::JPEG);
    enc.set_time_base((1, 30));
    enc.set_frame_rate(Some((30, 1)));
    enc.set_gop(1);
    let mut enc = enc.open().unwrap();
    stream.set_parameters(&enc);
    stream.set_time_base((1, 30));
    out.write_header().unwrap();
    let stream_tb = out.stream(0).unwrap().time_base();
    let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P10LE, w, h);
    for i in 0..2i64 {
        frame.set_pts(Some(i));
        enc.send_frame(&frame).unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        while enc.receive_packet(&mut pkt).is_ok() {
            pkt.set_stream(0);
            pkt.rescale_ts((1, 30), stream_tb);
            pkt.write_interleaved(&mut out).unwrap();
        }
    }
    enc.send_eof().unwrap();
    let mut pkt = ffmpeg::Packet::empty();
    while enc.receive_packet(&mut pkt).is_ok() {
        pkt.set_stream(0);
        pkt.rescale_ts((1, 30), stream_tb);
        pkt.write_interleaved(&mut out).unwrap();
    }
    out.write_trailer().unwrap();

    let err = FileSource::open_host(
        &[
            FileInput::single(full_10.clone()),
            FileInput::single(limited_8.clone()),
        ],
        FrameSync::ZERO,
        true,
    )
    .err()
    .expect("mixed full-range 10-bit and limited-range 8-bit must be rejected");
    assert!(
        err.to_string().contains("camera color ranges differ"),
        "unexpected error: {err}"
    );

    // Verify fallback warning diagnostics on GPU when hardware decoders are present vs absent.
    #[cfg(feature = "gpu")]
    if let Ok(gpu) = reco_core::gpu::GpuContext::new_blocking() {
        let hw_probe = make_probe(vec![true, false], vec![false, true], true);
        let (backend, warning) = select_open_backend(&gpu, &hw_probe, HostFormat::Yuv420p);
        assert!(backend.is_host());
        let warning = warning.expect("HW native fallback must produce a diagnostic warning");
        assert!(
            warning.contains("mixed decode backends") && warning.contains("Host YUV420P"),
            "unexpected fallback warning: {warning}"
        );

        let sw_probe = make_probe(vec![true, false], vec![false, false], false);
        let (backend, warning) = select_open_backend(&gpu, &sw_probe, HostFormat::Yuv420p);
        assert!(backend.is_host());
        assert!(
            warning.is_none(),
            "software-only inputs should not emit a native HW fallback warning"
        );

        // Software-only codecs (FFV1) must not trigger false native-HW fallback warnings
        // even when opened on a machine that has a hardware decode device available.
        let ffv1_pair = [
            FileInput::single(limited_8.clone()),
            FileInput::single(limited_8.clone()),
        ];
        let ffv1_probe = Probe::open(&ffv1_pair, FrameSync::ZERO, false, Some(&gpu)).unwrap();
        assert!(
            !ffv1_probe.any_hw_decoder,
            "FFV1 software-only codec must not report a hardware decoder"
        );
        let (ffv1_backend, ffv1_warning) =
            select_open_backend(&gpu, &ffv1_probe, HostFormat::Yuv420p);
        assert!(ffv1_backend.is_host());
        assert!(
            ffv1_warning.is_none(),
            "FFV1 software-only codec must not emit a hardware fallback warning: {ffv1_warning:?}"
        );

        // Probe mixed 10-bit HEVC + 8-bit H.264 if libx265 is available; use NVDEC-compatible
        // 256x144 dimensions (>= 144px HEVC minimum) so HW-capable hosts exercise real native
        // per-camera [P010, Nv12] and [Nv12, P010] GPU delivery end-to-end.
        if let Some(hevc) = ffmpeg::encoder::find_by_name("libx265") {
            let (hw_w, hw_h) = (256u32, 144u32);
            let cam10_mp4 = dir.path().join("cam10_hevc.mp4");
            let cam8_mp4 = dir.path().join("cam8_h264.mp4");
            let write_mp4 = |path: &std::path::Path,
                             codec: ffmpeg::Codec,
                             pix_fmt: ffmpeg::format::Pixel,
                             opts: &[(&str, &str)]|
             -> bool {
                let mut out = ffmpeg::format::output(path).unwrap();
                let mut stream = out.add_stream(codec).unwrap();
                let mut enc = ffmpeg::codec::context::Context::new_with_codec(codec)
                    .encoder()
                    .video()
                    .unwrap();
                enc.set_width(hw_w);
                enc.set_height(hw_h);
                enc.set_format(pix_fmt);
                enc.set_time_base((1, 30));
                enc.set_frame_rate(Some((30, 1)));
                enc.set_gop(4);
                enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
                let mut dict = ffmpeg::Dictionary::new();
                for &(k, v) in opts {
                    dict.set(k, v);
                }
                let Ok(mut enc) = enc.open_with(dict) else {
                    return false;
                };
                stream.set_parameters(&enc);
                stream.set_time_base((1, 30));
                out.write_header().unwrap();
                let stream_tb = out.stream(0).unwrap().time_base();
                let mut frame = ffmpeg::frame::Video::new(pix_fmt, hw_w, hw_h);
                for i in 0..4i64 {
                    frame.set_pts(Some(i));
                    enc.send_frame(&frame).unwrap();
                    let mut pkt = ffmpeg::Packet::empty();
                    while enc.receive_packet(&mut pkt).is_ok() {
                        pkt.set_stream(0);
                        pkt.rescale_ts((1, 30), stream_tb);
                        pkt.write_interleaved(&mut out).unwrap();
                    }
                }
                enc.send_eof().unwrap();
                let mut pkt = ffmpeg::Packet::empty();
                while enc.receive_packet(&mut pkt).is_ok() {
                    pkt.set_stream(0);
                    pkt.rescale_ts((1, 30), stream_tb);
                    pkt.write_interleaved(&mut out).unwrap();
                }
                out.write_trailer().unwrap();
                true
            };
            let h264 = ffmpeg::encoder::find_by_name("libx264").expect("libx264 encoder");
            let wrote_8 = write_mp4(&cam8_mp4, h264, ffmpeg::format::Pixel::YUV420P, FAST_H264);
            let wrote_10 = write_mp4(
                &cam10_mp4,
                hevc,
                ffmpeg::format::Pixel::YUV420P10LE,
                &[
                    ("preset", "ultrafast"),
                    ("x265-params", "log-level=none:bframes=0"),
                ],
            );
            if wrote_8 && wrote_10 {
                use reco_core::render::renderer::GpuPixelFormat;
                // Establish native capability for homogeneous 10-bit and 8-bit pairs independently;
                // whenever both homogeneous paths run natively on this host, mixed 10-bit + 8-bit
                // must also stay native in both camera orders rather than silently falling back.
                let homo10_native = FileSource::open(
                    &[
                        FileInput::single(cam10_mp4.clone()),
                        FileInput::single(cam10_mp4.clone()),
                    ],
                    &gpu,
                    FrameSync::ZERO,
                )
                .unwrap()
                .is_gpu_resident();
                let homo8_native = FileSource::open(
                    &[
                        FileInput::single(cam8_mp4.clone()),
                        FileInput::single(cam8_mp4.clone()),
                    ],
                    &gpu,
                    FrameSync::ZERO,
                )
                .unwrap()
                .is_gpu_resident();
                let native_expected = homo10_native && homo8_native;

                for (pair, expected_probe_fmts) in [
                    (
                        [
                            FileInput::single(cam10_mp4.clone()),
                            FileInput::single(cam8_mp4.clone()),
                        ],
                        vec![GpuPixelFormat::P010, GpuPixelFormat::Nv12],
                    ),
                    (
                        [FileInput::single(cam8_mp4), FileInput::single(cam10_mp4)],
                        vec![GpuPixelFormat::Nv12, GpuPixelFormat::P010],
                    ),
                ] {
                    let mut src = FileSource::open(&pair, &gpu, FrameSync::ZERO).unwrap();
                    assert_eq!(src.probe.pixel_formats, expected_probe_fmts);
                    if native_expected {
                        assert!(
                            src.is_gpu_resident(),
                            "mixed {expected_probe_fmts:?} fell back to host despite native homogeneous 10-bit and 8-bit support"
                        );
                    }
                    if src.is_gpu_resident() {
                        assert_eq!(src.gpu_pixel_formats(), expected_probe_fmts);
                        assert_eq!(
                            src.sample_format(),
                            reco_core::render::color::YuvSampleFormat::Unorm8
                        );
                        let frame = src.next_frame().unwrap().unwrap();
                        assert!(matches!(
                            frame.images,
                            reco_core::source::FrameSet::Native(_)
                        ));
                    } else {
                        assert_eq!(src.gpu_pixel_formats(), vec![GpuPixelFormat::Nv12; 2]);
                        assert!(src.next_frame().unwrap().is_some());
                    }
                }
            }
        }
    }
}

#[test]
fn file_source_populates_upstream_decode_stats() {
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("left.mkv");
    let right = dir.path().join("right.mkv");
    write_numbered_mkv(&left, 4, 40);
    write_numbered_mkv(&right, 4, 80);

    let mut src = FileSource::open_host(
        &[FileInput::single(&left), FileInput::single(&right)],
        FrameSync::ZERO,
        true,
    )
    .unwrap();
    let mut pairs = 0u64;
    while src.next_frame().unwrap().is_some() {
        pairs += 1;
    }
    assert_eq!(pairs, 4);
    let stats = src
        .upstream_stats()
        .expect("FileSource reports upstream stats");
    assert_eq!(stats.frames_decoded, 8);
    assert!(
        stats.decode_ms > 0.0,
        "expected nonzero decode_ms: {stats:?}"
    );
    assert!(
        stats.convert_ms > 0.0,
        "expected nonzero convert_ms on host path: {stats:?}"
    );
    assert_eq!(stats.hw_transfer_ms, 0.0);
    assert!(stats.mean_decode_ms() > 0.0);
}

#[test]
fn mixed_resolution_warnings_deduplicate_for_logging_while_preserving_per_camera_reports() {
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("left_64x64.mkv");
    let right = dir.path().join("right_96x64.mkv");
    write_numbered_mkv(&left, 2, 40);
    {
        let cfg = crate::ffmpeg::encoder::EncoderConfig {
            encoder_name: Some("ffv1".into()),
            container: crate::output::Container::Mkv,
            gop_size: Some(1),
            ..Default::default()
        };
        let mut enc = crate::ffmpeg::encoder::VideoEncoder::new(
            &right,
            96,
            64,
            ffmpeg_next::Rational(30, 1),
            &cfg,
        )
        .unwrap();
        let pixels = vec![128u8; 96 * 64 * 3 / 2];
        for _ in 0..2 {
            enc.write_nv12_frame(&pixels, None).unwrap();
        }
        enc.finish().unwrap();
    }

    let reports = inspect_recordings(&[FileInput::single(&left), FileInput::single(&right)]);
    assert_eq!(reports.len(), 2);
    // Per-camera inspection reports and non-baseline recording_warnings remain intact.
    assert!(reports[0].warnings[0].contains("Camera resolutions differ"));
    assert!(reports[1].warnings[0].contains("Camera resolutions differ"));
    assert!(reports[1].recording_warnings[0].contains("Camera resolutions differ"));
    assert_eq!(reports[1].different, vec![true]);

    // Logging path deduplicates identical cross-camera warnings to a single line.
    let logged = unique_report_warnings(&reports);
    assert_eq!(logged.len(), 1);
    assert!(logged[0].contains("Camera resolutions differ"));
}
