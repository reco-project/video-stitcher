//! FileSource state-machine, non-seekable discovery, keyframe seeking, and drift-slip tests.

use super::*;

fn mock_source(messages: Vec<Message<AnalysisFrame>>) -> FileSource {
    let (tx, rx) = std::sync::mpsc::sync_channel(messages.len());
    for m in messages {
        tx.send(m).unwrap();
    }
    let mut source = FileSource::new(
        &[],
        Probe {
            info: SourceInfo {
                layout: StreamLayout::separate(vec![(2, 2); 2]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: None,
            },
            backend: DecodeBackend::Software,
            camera_backends: vec![DecodeBackend::Software; 2],
            #[cfg(feature = "gpu")]
            camera_is_chained: vec![false; 2],
            #[cfg(feature = "gpu")]
            hw_allowed: false,
            #[cfg(feature = "gpu")]
            camera_supports_hw: vec![false; 2],
            #[cfg(feature = "gpu")]
            camera_hw_pool_info: vec![None; 2],
            #[cfg(feature = "gpu")]
            any_hw_decoder: false,
            full_range: false,
            matrix: Default::default(),
            color: Default::default(),
            #[cfg(feature = "gpu")]
            pixel_formats: vec![reco_core::render::renderer::GpuPixelFormat::Nv12; 2],
            #[cfg(feature = "gpu")]
            native_fallback_reason: Some("camera 0 uses software decode".into()),
            #[cfg(feature = "gpu")]
            hw_decode_failed: false,
            rotations: vec![0],
            schedule: PairingSchedule::identity(2),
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
            hw_target: crate::ffmpeg::decoder::HwDecodeTarget::default(),
            shared_device: None,
        },
    );
    source.stream = Some(Restartable::from_receiver(rx));
    source
}

fn ok_frame() -> Message<AnalysisFrame> {
    Ok(Some(AnalysisFrame::Frame(SourceFrame::untimed(
        reco_core::source::FrameSet::Yuv420p(vec![]),
    ))))
}

fn err_msg() -> Message<AnalysisFrame> {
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

pub(crate) fn decode_index(frame: &SourceFrame, cam: usize) -> usize {
    let reco_core::source::FrameSet::Yuv420p(planes) = &frame.images else {
        panic!("expected host YUV420P planes");
    };
    let (w, h) = (planes[cam].size.0 as usize, planes[cam].size.1 as usize);
    let hi = ((planes[cam].y[(h / 4) * w + w / 2] as i32 - 24 + 3) / 7).max(0) as usize;
    let lo = ((planes[cam].y[(3 * h / 4) * w + w / 2] as i32 - 24 + 6) / 12).max(0) as usize;
    hi * 16 + lo
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_indexed(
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
        // The two luma bands encode 9 bits. Repeat the pattern for longer fixtures.
        let idx = (index_offset + i) % 512;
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
    let sched_30 = |frames: i64| {
        PairingSchedule::new(
            &[(30, 1), (30, 1)],
            FrameSync::from_frames(frames, (30, 1), 0.0).unwrap(),
        )
        .unwrap()
    };
    assert_eq!(frame_set_count(&counts, &sched_30(0)), Some(60));
    assert_eq!(frame_set_count(&counts, &sched_30(20)), Some(50));
    assert_eq!(frame_set_count(&counts, &sched_30(-20)), Some(40));
    assert_eq!(
        frame_set_count(&[Some(vec![10]), None], &PairingSchedule::identity(2)),
        None
    );
    assert_eq!(
        frame_set_count(&[Some(vec![u64::MAX, 1])], &PairingSchedule::identity(1)),
        None
    );
    assert_eq!(frame_set_count(&[], &PairingSchedule::identity(0)), None);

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
fn seekable_http_decoder_opens_only_one_connection() {
    for chunked in [false, true] {
        check_http_open(chunked);
    }
}

fn check_http_open(chunked: bool) {
    use std::io::{BufRead, BufReader, ErrorKind, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("movie.mp4");
    write_chapter(&path, 12, 0, (30, 1));
    let data = std::fs::read(path).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (opened, done) = mpsc::channel();
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let headers = BufReader::new(&socket)
            .lines()
            .map(Result::unwrap)
            .take_while(|line| !line.is_empty())
            .collect::<Vec<_>>();
        assert!(
            headers
                .iter()
                .any(|line| line.eq_ignore_ascii_case("Range: bytes=0-"))
        );
        let len = data.len();
        if chunked {
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nAccept-Ranges: bytes\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{len:x}\r\n"
            ).unwrap();
            socket.write_all(&data).unwrap();
            socket.write_all(b"\r\n0\r\n\r\n").unwrap();
        } else {
            write!(
                socket,
                "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Range: bytes 0-{}/{len}\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n",
                len - 1
            ).unwrap();
            socket.write_all(&data).unwrap();
        }

        // A serial server cannot service another request while streaming the first.
        // Bound the wait so a second open fails the test instead of hanging it.
        done.recv_timeout(Duration::from_secs(5)).unwrap();
        listener.set_nonblocking(true).unwrap();
        assert_eq!(listener.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
    });
    let url = format!("http://{addr}/movie.mp4");
    let mut decoder = VideoDecoder::open_software(std::path::Path::new(&url)).unwrap();
    assert!(decoder.is_seekable());
    assert_eq!(decoder.fps(), Some(30.0));
    assert_eq!(decoder.recording_metadata().unwrap().exact_frames, None);
    let _ = opened.send(());
    server.join().unwrap();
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
        FrameSync::from_frames(2, (30, 1), 0.0).unwrap(),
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
        PairingSchedule::identity(1),
        Backend::Host {
            software_decode: true,
            format: HostFormat::Yuv420p,
            hw_target: crate::ffmpeg::decoder::HwDecodeTarget::default(),
            shared_device: None,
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
        let (stream, worker) =
            Restartable::new(move |tx, s| wi.run(target, false, 1, tx, s)).unwrap();
        let mut out = Vec::new();
        while let Some(AnalysisFrame::Frame(f)) = stream.receive().unwrap() {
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
        if path.extension().unwrap() == "mp4" {
            assert_eq!(
                src.probe.exact_counts[0][0],
                Some(420),
                "{}",
                path.display()
            );
        }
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
    let mut src = FileSource::open_host(
        &[chain.clone(), chain],
        FrameSync::from_frames(5, (30, 1), 0.0).unwrap(),
        true,
    )
    .unwrap();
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

const FIXED_GOP_H264: &[(&str, &str)] = &[("crf", "12"), ("x264-params", "b-adapt=0:scenecut=0")];

fn write_chapter(path: &std::path::Path, frames: usize, offset: usize, rate: (i32, i32)) {
    write_indexed(
        path,
        "libx264",
        frames,
        30,
        3,
        FIXED_GOP_H264,
        &[("movflags", "+faststart")],
        (rate.1, rate.0),
        rate,
        |i| i as i64,
        offset,
    );
}

fn truncate_before_packet(path: &std::path::Path, packets: usize) {
    let cut = ffmpeg_next::format::input(path)
        .unwrap()
        .packets()
        .nth(packets)
        .unwrap()
        .1
        .position();
    std::fs::File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(cut.try_into().unwrap())
        .unwrap();
}

#[test]
fn chapter_rate_ignores_incomplete_reorder_tail_at_premature_eof() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("truncated.mp4");
    write_chapter(&path, 32, 0, (60, 1));
    // The last reference picture survives but some preceding B-frames do not.
    truncate_before_packet(&path, 23);
    let mut decoder = VideoDecoder::open_software(&path).unwrap();
    for _ in 0..23 {
        assert!(decoder.next_frame().unwrap().is_some());
    }
    assert!(decoder.next_frame().unwrap().is_none());
    check_chapter_rate(&dir.path().join("first.mp4"), &path, 60, 55);
}

#[test]
fn chapter_rate_handles_truncated_reordering_without_a_frame_count() {
    let dir = tempfile::tempdir().unwrap();
    for (ext, flags) in [
        (
            "mp4",
            Some(("movflags", "frag_keyframe+empty_moov+default_base_moof")),
        ),
        ("mkv", None),
    ] {
        let path = dir.path().join(format!("truncated.{ext}"));
        let write = |frames| {
            write_indexed(
                &path,
                "libx264",
                frames,
                30,
                3,
                FIXED_GOP_H264,
                flags.as_slice(),
                (1, 60),
                (60, 1),
                |i| i as i64,
                0,
            )
        };
        write(2);
        check_chapter_rate(&dir.path().join("first.mp4"), &path, 60, 55);
        write(32);
        for packets in [23, 3, 2] {
            truncate_before_packet(&path, packets);
            let input = ffmpeg_next::format::input(&path).unwrap();
            assert_eq!(input.stream(0).unwrap().frames(), 0);
            check_chapter_rate(&dir.path().join("first.mp4"), &path, 60, 55);
        }
    }
}

#[test]
fn chained_seek_exact_after_truncated_faststart_matches_sequential() {
    let dir = tempfile::tempdir().unwrap();
    let [left, first, second, third] =
        ["left", "first", "second", "third"].map(|name| dir.path().join(format!("{name}.mp4")));
    write_chapter(&left, 1134, 0, (60, 1));
    write_chapter(&first, 1000, 0, (60, 1));
    write_chapter(&second, 1, 1000, (60, 1));
    write_chapter(&third, 133, 1001, (60, 1));

    // Leave the front index intact but remove the last 100 whole packets.
    truncate_before_packet(&first, 900);
    let inputs = [
        FileInput::single(left),
        FileInput::from_segments(vec![first, second, third]).unwrap(),
    ];
    for ppm in [0.0, 500.0] {
        let sync = FrameSync::new(0, ppm).unwrap();
        let schedule = PairingSchedule::new(&[(60, 1), (60, 1)], sync).unwrap();
        let (_, expected) = drain_sequential_oracle(&inputs, sync);
        assert_eq!(
            expected.len() as u64,
            schedule.aligned_frame_count(&[1134, 1034])
        );
        // A fresh source cannot use chapter lengths learned by the sequential read.
        for target in [1000, expected.len()] {
            let mut src = FileSource::open_host(&inputs, sync, true).unwrap();
            src.seek_exact(target as u64).unwrap();
            let frame = src.next_frame().unwrap();
            assert!(
                frame.as_ref().map(snapshot_yuv420p).as_ref() == expected.get(target),
                "exact seek differs at frame {target}, drift {ppm} ppm"
            );
        }
    }
}

fn write_h264_chapter(
    path: &std::path::Path,
    frames: usize,
    offset: usize,
    fps: i32,
    b_frames: usize,
) {
    write_indexed(
        path,
        "libx264",
        frames,
        30,
        b_frames,
        FIXED_GOP_H264,
        &[],
        (1, fps),
        (fps, 1),
        |i| i as i64,
        offset,
    );
}

fn check_exact_seeks(segments: Vec<std::path::PathBuf>, target: usize) -> usize {
    let inputs = [FileInput::from_segments(segments).unwrap()];
    let (_, expected) = drain_sequential_oracle(&inputs, FrameSync::ZERO);
    // EOF teaches the source the actual chapter lengths, enabling indexed seeks.
    let mut drained = FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
    while drained.next_frame().unwrap().is_some() {}
    for index in [target, expected.len()] {
        let mut fresh = FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        for src in [&mut fresh, &mut drained] {
            src.seek_exact(index as u64).unwrap();
            let frame = src.next_frame().unwrap();
            assert!(
                frame.as_ref().map(snapshot_yuv420p).as_ref() == expected.get(index),
                "exact seek differs at frame {index}"
            );
        }
    }
    expected.len()
}

fn write_recovery_avi(dir: &std::path::Path) -> [std::path::PathBuf; 2] {
    let base = dir.join("base.avi");
    let trim = dir.join("trim.avi");
    let ffmpeg = |args: &str| {
        let status = std::process::Command::new("ffmpeg")
            .current_dir(dir)
            .args(["-v", "error"])
            .args(args.split_ascii_whitespace())
            .status()
            .unwrap();
        assert!(status.success());
    };
    ffmpeg(
        "-f lavfi -i testsrc2=s=128x96:r=30 -frames:v 120 -c:v libx264 -preset ultrafast -crf 14 \
            -x264-params intra-refresh=1:keyint=15:scenecut=0:bframes=0:ref=1 base.avi",
    );
    ffmpeg("-ss 0.5 -i base.avi -frames:v 70 -c copy trim.avi");
    [trim, base]
}

#[test]
fn avi_chain_trimmed_at_annex_b_recovery_point() {
    let dir = tempfile::tempdir().unwrap();
    let [trim, base] = write_recovery_avi(dir.path());
    // The first six packets of the trim precede recovery and yield no frames.
    assert!(!crate::ffmpeg::decoder::probe_first_packet_is_irap(&trim));
    assert!(crate::ffmpeg::decoder::probe_first_packet_is_irap(&base));
    assert_eq!(check_exact_seeks(vec![trim, base], 80), 64 + 120);
}

#[test]
fn avi_chain_recovery_sei_cannot_fake_idr() {
    let dir = tempfile::tempdir().unwrap();
    let [trim, base] = write_recovery_avi(dir.path());
    let mut data = std::fs::read(&trim).unwrap();
    // The recovery SEI precedes a non-IDR slice in the same packet.
    let sei = data.windows(4).position(|w| w == [0, 0, 1, 6]).unwrap() + 3;
    for header in [0x05, 0x65, 0xe5] {
        data[sei] = header;
        std::fs::write(&trim, &data).unwrap();
        let meta = crate::ffmpeg::decoder::probe_recording(&trim).unwrap();
        assert_eq!(meta.exact_frames, None, "header {header:#x}");
        assert_eq!(
            check_exact_seeks(vec![trim.clone(), base.clone()], 80),
            49 + 120
        );
    }
}

#[test]
fn hevc_non_base_layer_idr_cannot_establish_exact_count() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("hevc.mp4");
    write_indexed(
        &path,
        "libx265",
        120,
        30,
        0,
        &[("x265-params", "log-level=error:open-gop=0:scenecut=0")],
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    let exact_frames = || {
        crate::ffmpeg::decoder::probe_recording(&path)
            .unwrap()
            .exact_frames
    };
    assert_eq!(exact_frames(), Some(120));
    let mut data = std::fs::read(&path).unwrap();
    let first = ffmpeg_next::format::input(&path)
        .unwrap()
        .packets()
        .next()
        .unwrap()
        .1;
    let idr = first.position() as usize + 4;
    assert_eq!(data[idr..idr + 2], [0x28, 1]);
    data[idr + 1] = 0x09;
    std::fs::write(&path, data).unwrap();
    assert_eq!(exact_frames(), None);
    // FFmpeg may discard just the IDR or the entire first GOP.
    assert!(matches!(check_exact_seeks(vec![path], 80), 119 | 90));
}

#[test]
fn avi_chain_missing_final_chunk_payload() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("short.avi");
    // Two 2x2 I420 frames with an OpenDML standard index before the media.
    let mut avi = Vec::new();
    let mut chunk = |tag: &[u8], words: &[u32]| {
        avi.extend_from_slice(tag);
        avi.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    };
    let i420 = u32::from_le_bytes(*b"I420");
    let video = u32::from_le_bytes(*b"00dc");
    chunk(b"RIFF", &[292]);
    chunk(b"AVI LIST", &[240]);
    chunk(
        b"hdrlavih",
        &[56, 33333, 180, 0, 16, 2, 0, 1, 6, 2, 2, 0, 0, 0, 0],
    );
    chunk(b"LIST", &[164]);
    let vids = u32::from_le_bytes(*b"vids");
    chunk(
        b"strlstrh",
        &[56, vids, i420, 0, 0, 0, 1, 30, 0, 2, 6, 0, 0, 0, 0x20002],
    );
    chunk(b"strf", &[40, 40, 2, 2, 0xc0001, i420, 6, 0, 0, 0, 0]);
    chunk(
        b"indx",
        &[40, 0x01000002, 2, video, 0, 0, 0, 280, 6, 294, 6],
    );
    chunk(b"LIST", &[32]);
    chunk(b"movi00dc", &[6]);
    avi.extend([16, 16, 16, 16, 128, 128]);
    avi.extend(b"00dc\x06\0\0\0");
    avi.extend([32, 32, 32, 32, 128, 128]);
    let exact = |data: &[u8]| {
        std::fs::write(&path, data).unwrap();
        crate::ffmpeg::decoder::probe_recording(&path)
            .unwrap()
            .exact_frames
    };
    assert_eq!(exact(&avi), Some(2));
    // Leave only the second chunk's eight-byte header.
    assert_eq!(exact(&avi[..avi.len() - 6]), None);
    assert_eq!(check_exact_seeks(vec![path.clone(), path], 1), 2);
}

#[test]
fn avi_chapters_without_packet_pts_keep_their_frame_rates() {
    let dir = tempfile::tempdir().unwrap();
    let [fast, slow] = [60, 30].map(|fps| {
        let path = dir.path().join(format!("{fps}.avi"));
        write_h264_chapter(&path, 120, 0, fps, 3);
        let decoder = VideoDecoder::open_software(&path).unwrap();
        assert_eq!(decoder.frame_rate(), Some(ffmpeg_next::Rational(fps, 1)));
        path
    });
    let open = |last| {
        let inputs = [FileInput::from_segments(vec![fast.clone(), last]).unwrap()];
        FileSource::open_host(&inputs, FrameSync::ZERO, true)
    };
    open(fast.clone()).unwrap();
    assert!(matches!(
        open(slow.clone()),
        Err(SourceError::Init { path, reason })
            if path == slow.display().to_string() && reason.contains("frame rate mismatch")
    ));
}

#[test]
fn avi_chapter_rate_preserves_fractional_tolerance_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    for b_frames in [0, 3] {
        let [slow, middle, fast] = [(59, 1), (119, 2), (121, 2)].map(|rate| {
            let path = dir.path().join(format!("{}.avi", rate.0));
            write_indexed(
                &path,
                "libx264",
                120,
                30,
                b_frames,
                FIXED_GOP_H264,
                &[],
                (rate.1, rate.0),
                rate,
                |i| i as i64,
                0,
            );
            assert_eq!(
                VideoDecoder::open_software(&path).unwrap().frame_rate(),
                Some(rate.into())
            );
            path
        });
        let open = |paths| {
            let inputs = [FileInput::from_segments(paths).unwrap()];
            FileSource::open_host(&inputs, FrameSync::ZERO, true)
        };
        open(vec![slow, middle.clone()]).unwrap();
        assert!(matches!(
            open(vec![middle, fast.clone()]),
            Err(SourceError::Init { path, reason })
                if path == fast.display().to_string() && reason.contains("frame rate mismatch")
        ));
    }
}

#[test]
fn short_mkv_chapter_rejects_a_change_of_cadence() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.mkv");
    let slow = dir.path().join("slow.mkv");
    write_h264_chapter(&first, 120, 0, 60, 0);
    for frames in [1, 2, 5] {
        write_h264_chapter(&slow, frames, 120, 30, 0);
        let inputs = [FileInput::from_segments(vec![first.clone(), slow.clone()]).unwrap()];
        assert!(
            matches!(
                FileSource::open_host(&inputs, FrameSync::ZERO, true),
                Err(SourceError::Init { path, reason })
                    if path == slow.display().to_string() && reason.contains("frame rate mismatch")
            ),
            "{frames}-frame chapter"
        );
        assert_eq!(
            VideoDecoder::open_software(&slow).unwrap().fps(),
            Some(30.0)
        );
    }
}

#[test]
fn short_movies_with_two_ticks_per_frame_keep_their_container_rate() {
    let dir = tempfile::tempdir().unwrap();
    for frames in [1, 2] {
        let path = dir.path().join(format!("{frames}.mp4"));
        write_indexed(
            &path,
            "libx264",
            frames,
            30,
            0,
            FAST_H264,
            &[("video_track_timescale", "60")],
            (1, 60),
            (30, 1),
            |i| 2 * i as i64,
            0,
        );
        check_chapter_rate(&dir.path().join("first.mp4"), &path, 30, 60);
    }
}

#[test]
fn short_mkv_chapter_with_rounded_timestamps_keeps_the_codec_rate() {
    // At 240 fps the first three timestamps round to 0, 4 and 8 ms, just like 250 fps.

    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.mkv");
    let last = dir.path().join("last.mkv");
    write_h264_chapter(&last, 3, 120, 240, 3);
    check_chapter_rate(&first, &last, 240, 250);
}

fn check_chapter_rate(
    first: &std::path::Path,
    last: &std::path::Path,
    fps: i32,
    mismatched_fps: i32,
) {
    assert_eq!(
        VideoDecoder::open_software(last).unwrap().fps(),
        Some(f64::from(fps))
    );
    let inputs = [FileInput::from_segments(vec![first.to_owned(), last.to_owned()]).unwrap()];
    write_h264_chapter(first, 120, 0, fps, 0);
    FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();

    write_h264_chapter(first, 120, 0, mismatched_fps, 0);
    assert!(matches!(
        FileSource::open_host(&inputs, FrameSync::ZERO, true),
        Err(SourceError::Init { path, reason })
            if path == last.display().to_string() && reason.contains("frame rate mismatch")
    ));
}

#[test]
fn chapter_rate_uses_presentation_timing_for_short_reordered_movies() {
    let dir = tempfile::tempdir().unwrap();
    for ext in ["mp4", "mov"] {
        let paths = [120, 3].map(|frames| {
            let path = dir.path().join(format!("{frames}.{ext}"));
            write_indexed(
                &path,
                "libx264",
                frames,
                30,
                3,
                FIXED_GOP_H264,
                &[("video_track_timescale", "1000")],
                (1, 60),
                (60, 1),
                |i| i as i64,
                0,
            );
            path
        });
        assert_eq!(
            VideoDecoder::open_software(&paths[1]).unwrap().fps(),
            Some(60.0)
        );
        let inputs = [FileInput::from_segments(paths.to_vec()).unwrap()];
        FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
    }
}

#[test]
fn short_mkv_chapter_uses_the_recorded_cadence() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.mkv");
    let last = dir.path().join("last.mkv");
    write_h264_chapter(&first, 120, 0, 60, 0);
    // With one B-frame, 0, 17, 33, 50, 67 ms fit both 59 and 60 fps within a tick.
    for (frames, b_frames) in [
        (1, 0),
        (2, 0),
        (5, 0),
        (10, 0),
        (11, 0),
        (5, 1),
        (5, 3),
        (10, 3),
    ] {
        write_h264_chapter(&last, frames, 120, 60, b_frames);
        let inputs = [FileInput::from_segments(vec![first.clone(), last.clone()]).unwrap()];
        let mut src = FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        assert!(inspect_recordings(&inputs)[0].warnings.is_empty());
        assert_eq!(
            VideoDecoder::open_software(&last).unwrap().fps(),
            Some(60.0)
        );
        assert_eq!(src.info().fps, 60.0);
        assert_eq!(src.info().total_frames, Some((120 + frames) as u64));
        for i in 0..120 + frames {
            assert_eq!(decode_index(&src.next_frame().unwrap().unwrap(), 0), i);
        }
        assert!(src.next_frame().unwrap().is_none());
    }
}

#[test]
fn fragmented_chapter_rate_ignores_the_initial_sample_count() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("split.mp4");
    write_indexed(
        &path,
        "libx264",
        120,
        60,
        0,
        FAST_H264,
        &[("movflags", "frag_keyframe")],
        (1, 60),
        (60, 1),
        |i| i as i64,
        0,
    );
    check_chapter_rate(&dir.path().join("first.mp4"), &path, 60, 30);
}

#[test]
fn fragmented_index_cannot_skip_the_final_frame() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("fragmented.mp4");
    for (b_frames, gap_at, gap) in [(0, 15, 0), (0, 15, 29), (3, 1, 2)] {
        write_indexed(
            &first,
            "libx264",
            31,
            30,
            b_frames,
            FIXED_GOP_H264,
            &[("movflags", "frag_keyframe+default_base_moof+global_sidx")],
            (1, 30),
            (30, 1),
            |i| i as i64 + if i >= gap_at { gap } else { 0 },
            0,
        );
        // Repeat the fragment so both chapters have the same average even
        // across a timestamp gap. Skipping the final sample would land on 0.
        let inputs = [FileInput::from_segments(vec![first.clone(), first.clone()]).unwrap()];
        let (_, expected) = drain_sequential_oracle(&inputs, FrameSync::ZERO);
        let mut src = FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        src.seek_exact(30).unwrap();
        let frame = src.next_frame().unwrap().unwrap();
        assert_eq!(decode_index(&frame, 0), 30, "gap {gap}");
        assert!(snapshot_yuv420p(&frame) == expected[30]);
        assert_eq!(src.probe.exact_counts[0][0], None);
    }
}

#[test]
fn intact_movie_index_is_exact_before_or_after_media_data() {
    let dir = tempfile::tempdir().unwrap();
    for ext in ["mp4", "mov"] {
        let first = dir.path().join(format!("first.{ext}"));
        let last = dir.path().join(format!("last.{ext}"));
        write_chapter(&first, 31, 0, (30, 1));
        write_h264_chapter(&last, 31, 31, 30, 3);
        let inputs = [FileInput::from_segments(vec![first, last]).unwrap()];
        let src = FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        assert_eq!(src.probe.exact_counts[0], [Some(31), Some(31)]);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn sparse_movies_larger_than_four_gib_keep_exact_seeks() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    for ext in ["mp4", "mov"] {
        let path = dir.path().join(format!("large.{ext}"));
        write_chapter(&path, 120, 0, (30, 1));
        // An extended-size free box creates a sparse hole without moving any samples.
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        let size = 1_u64 << 32;
        let end = file.metadata().unwrap().len() + size;
        file.write_all(b"\0\0\0\x01free").unwrap();
        file.write_all(&size.to_be_bytes()).unwrap();
        file.set_len(end).unwrap();
        drop(file);
        let mut src =
            FileSource::open_host(&[FileInput::single(path)], FrameSync::ZERO, true).unwrap();
        assert_eq!(src.probe.exact_counts[0], [Some(120)]);
        src.seek_exact(90).unwrap();
        assert_eq!(decode_index(&src.next_frame().unwrap().unwrap(), 0), 90);
    }
}

fn write_vfr_movie(path: &std::path::Path, timescale: &str) {
    // One short interval followed by a longer one preserves the total duration.
    write_indexed(
        path,
        "libx264",
        120,
        30,
        0,
        FAST_H264,
        &[("video_track_timescale", timescale)],
        (1, 60),
        (30, 1),
        |i| 2 * i as i64 - i64::from(i == 10),
        0,
    );
}

#[test]
fn chapter_rate_keeps_short_ffv1_timing_unknown() {
    let dir = tempfile::tempdir().unwrap();
    let write = |frames| {
        let path = dir.path().join(format!("{frames}.mkv"));
        write_indexed(
            &path,
            "ffv1",
            frames,
            30,
            0,
            &[],
            &[],
            (1, 30),
            (30, 1),
            |i| i as i64,
            0,
        );
        path
    };
    let first = write(120);
    assert_eq!(
        VideoDecoder::open_software(&first).unwrap().fps(),
        Some(30.0)
    );
    let last = write(1);
    let inputs = [FileInput::from_segments(vec![first.clone(), last.clone()]).unwrap()];
    FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
    let mut decoder = VideoDecoder::open_software(&last).unwrap();
    assert_eq!(decoder.fps(), None);
    assert_eq!(decoder.recording_metadata().unwrap().rate, None);
    assert_eq!(
        crate::ffmpeg::decoder::probe_recording(&last).unwrap().rate,
        None
    );
}

#[test]
fn intact_vfr_movie_keeps_its_exact_index_for_seeking() {
    let dir = tempfile::tempdir().unwrap();
    for (ext, timescale) in [("mp4", "60"), ("mov", "60"), ("mp4", "15360")] {
        let path = dir.path().join(format!("vfr.{ext}"));
        write_vfr_movie(&path, timescale);
        check_chapter_rate(&dir.path().join("first.mp4"), &path, 30, 60);
        let mut src =
            FileSource::open_host(&[FileInput::single(path)], FrameSync::ZERO, true).unwrap();
        src.seek(90).unwrap();
        let landed = decode_index(&src.next_frame().unwrap().unwrap(), 0);
        assert_eq!(
            (src.probe.exact_counts[0][0], landed),
            (Some(120), 90),
            "{ext}"
        );
    }
}

#[test]
fn zero_size_final_sample_is_not_an_exact_frame() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("empty-sample.mp4");
    let next = dir.path().join("next.mp4");
    write_chapter(&first, 8, 0, (30, 1));
    write_chapter(&next, 8, 7, (30, 1));
    let mut data = std::fs::read(&first).unwrap();
    let stsz = data.windows(4).position(|w| w == b"stsz").unwrap();
    // stsz has a variable sample size and eight entries. Leave the media bytes in place.
    assert_eq!(&data[stsz + 8..stsz + 16], &[0, 0, 0, 0, 0, 0, 0, 8]);
    let last = stsz + 16 + 7 * 4;
    data[last..last + 4].fill(0);
    std::fs::write(&first, data).unwrap();
    let inputs = [FileInput::from_segments(vec![first, next]).unwrap()];
    let mut src = FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
    assert_eq!(src.probe.exact_counts[0][0], None);
    src.seek_exact(8).unwrap();
    assert_eq!(decode_index(&src.next_frame().unwrap().unwrap(), 0), 8);
}

#[test]
fn short_mp4_chapter_with_rounded_duration_keeps_codec_rate() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.mp4");
    let last = dir.path().join("last.mp4");
    // 4 frames at 120 fps in a 1000 Hz track round to 33 ms (avg 4000/33 fps).
    write_indexed(
        &last,
        "libx264",
        4,
        30,
        0,
        FAST_H264,
        &[("video_track_timescale", "1000")],
        (1, 120),
        (120, 1),
        |i| i as i64,
        0,
    );
    check_chapter_rate(&first, &last, 120, 121);

    // 59.5 fps in a 90 kHz track rounds duration by < 1 tick; keep exact half-fps boundary.
    write_h264_chapter(&first, 120, 0, 60, 0);
    for frames in [1, 2, 3, 4, 7] {
        let half = dir.path().join(format!("595_{frames}.mp4"));
        write_indexed(
            &half,
            "libx264",
            frames,
            30,
            0,
            FAST_H264,
            &[("video_track_timescale", "90000")],
            (2, 119),
            (119, 2),
            |i| i as i64,
            0,
        );
        assert_eq!(
            crate::ffmpeg::decoder::probe_recording(&half).unwrap().rate,
            Some(Rational(119, 2)),
            "{frames}-frame 59.5 fps chapter"
        );
        for order in [vec![first.clone(), half.clone()], vec![half, first.clone()]] {
            let inputs = [FileInput::from_segments(order).unwrap()];
            FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        }
    }

    // 5 frames at 120000/1001 fps in a 1000 Hz track keep codec rate despite independent end rounding.
    let ntsc120 = dir.path().join("ntsc120_5.mp4");
    write_indexed(
        &ntsc120,
        "libx264",
        5,
        30,
        0,
        FAST_H264,
        &[("video_track_timescale", "1000")],
        (1001, 120_000),
        (120_000, 1001),
        |i| i as i64,
        0,
    );
    assert_eq!(
        crate::ffmpeg::decoder::probe_recording(&ntsc120)
            .unwrap()
            .rate,
        Some(Rational(120_000, 1001))
    );

    // Sustained 240 -> 250 fps retiming (full MP4, short 23/24-frame MP4,
    // empty_moov fragmented MP4, and MKV) must keep 250 fps.
    let c240 = dir.path().join("c240.mp4");
    let c250 = dir.path().join("c250.mp4");
    write_h264_chapter(&c240, 120, 0, 240, 0);
    write_h264_chapter(&c250, 120, 0, 250, 0);
    for (tag, ext, frames, timescale, extra, pts_step) in [
        ("scaled250", "mp4", 120, "250", &[][..], 1i64),
        ("short23_250", "mp4", 23, "250", &[][..], 1),
        ("short24_250", "mp4", 24, "250", &[][..], 1),
        (
            "frag250",
            "mp4",
            120,
            "250",
            &[("movflags", "frag_keyframe+empty_moov")][..],
            1,
        ),
        ("long250_mkv", "mkv", 120, "1000", &[][..], 4),
    ] {
        let mut opts = Vec::new();
        if ext == "mp4" {
            opts.push(("video_track_timescale", timescale));
        }
        opts.extend_from_slice(extra);
        let scaled = dir.path().join(format!("{tag}.{ext}"));
        let enc_tb = if ext == "mkv" { (1, 1000) } else { (1, 250) };
        write_indexed(
            &scaled,
            "libx264",
            frames,
            30,
            0,
            FAST_H264,
            &opts,
            enc_tb,
            (240, 1),
            |i| pts_step * i as i64,
            0,
        );
        assert_eq!(
            crate::ffmpeg::decoder::probe_recording(&scaled)
                .unwrap()
                .rate,
            Some(Rational(250, 1)),
            "{tag}"
        );
        for order in [
            vec![c250.clone(), scaled.clone()],
            vec![scaled.clone(), c250.clone()],
        ] {
            let inputs = [FileInput::from_segments(order).unwrap()];
            FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        }
        for order in [
            vec![c240.clone(), scaled.clone()],
            vec![scaled.clone(), c240.clone()],
        ] {
            let inputs = [FileInput::from_segments(order).unwrap()];
            assert!(matches!(
                FileSource::open_host(&inputs, FrameSync::ZERO, true),
                Err(SourceError::Init { reason, .. }) if reason.contains("frame rate mismatch")
            ));
        }
    }

    // Half-tick rounding can accumulate to exactly 1 tick across the final sample.
    for (fps, timescale) in [(120, "900"), (80, "1000"), (240, "3000")] {
        let short = dir.path().join(format!("half_tick_{fps}.mp4"));
        write_indexed(
            &short,
            "libx264",
            6,
            30,
            0,
            FAST_H264,
            &[("video_track_timescale", timescale)],
            (1, fps),
            (fps, 1),
            |i| i as i64,
            0,
        );
        assert_eq!(
            crate::ffmpeg::decoder::probe_recording(&short)
                .unwrap()
                .rate,
            Some(Rational(fps, 1)),
            "{fps} fps @ {timescale} Hz"
        );
        let companion = dir.path().join(format!("comp_{fps}.mp4"));
        write_h264_chapter(&companion, 120, 0, fps, 0);
        for order in [
            vec![companion.clone(), short.clone()],
            vec![short, companion],
        ] {
            let inputs = [FileInput::from_segments(order).unwrap()];
            FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        }
    }

    // Fragmented empty_moov 120 -> 125 fps retiming in 1000 Hz keeps 125 fps.
    let frag125 = dir.path().join("frag125.mp4");
    write_indexed(
        &frag125,
        "libx264",
        120,
        30,
        0,
        FAST_H264,
        &[
            ("video_track_timescale", "1000"),
            ("movflags", "frag_keyframe+empty_moov"),
        ],
        (1, 1000),
        (120, 1),
        |i| 8 * i as i64,
        0,
    );
    assert_eq!(
        crate::ffmpeg::decoder::probe_recording(&frag125)
            .unwrap()
            .rate,
        Some(Rational(125, 1))
    );

    // Genuine VFR [6, 11, 9, 8] ms (duration 34 ms, avg 2000/17 = 117.647 fps)
    // is within 1 tick of 4 frames at 120 fps overall, but must not collapse to 120 fps.
    let vfr = dir.path().join("vfr.mp4");
    write_indexed(
        &vfr,
        "libx264",
        4,
        30,
        0,
        FAST_H264,
        &[("video_track_timescale", "1000")],
        (1, 1000),
        (120, 1),
        |i| [0, 6, 17, 26][i],
        0,
    );
    assert_eq!(
        crate::ffmpeg::decoder::probe_recording(&vfr).unwrap().rate,
        Some(Rational(2000, 17))
    );
    let c118 = dir.path().join("c118.mp4");
    let c120 = dir.path().join("c120.mp4");
    let c125 = dir.path().join("c125.mp4");
    write_h264_chapter(&c118, 120, 0, 118, 0);
    write_h264_chapter(&c120, 120, 0, 120, 0);
    write_h264_chapter(&c125, 120, 0, 125, 0);
    for order in [vec![c118.clone(), vfr.clone()], vec![vfr.clone(), c118]] {
        let inputs = [FileInput::from_segments(order).unwrap()];
        FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
    }
    for order in [
        vec![c120.clone(), vfr.clone()],
        vec![vfr.clone(), c120.clone()],
    ] {
        let inputs = [FileInput::from_segments(order).unwrap()];
        assert!(matches!(
            FileSource::open_host(&inputs, FrameSync::ZERO, true),
            Err(SourceError::Init { reason, .. }) if reason.contains("frame rate mismatch")
        ));
    }

    // Sustained retiming (120 fps codec at 8 ms / 125 fps in MP4) must keep 125 fps.
    let faster = dir.path().join("faster.mp4");
    write_indexed(
        &faster,
        "libx264",
        120,
        30,
        0,
        FAST_H264,
        &[("video_track_timescale", "1000")],
        (1, 1000),
        (120, 1),
        |i| 8 * i as i64,
        0,
    );
    assert_eq!(
        crate::ffmpeg::decoder::probe_recording(&faster)
            .unwrap()
            .rate,
        Some(Rational(125, 1))
    );
    for order in [
        vec![c125.clone(), faster.clone()],
        vec![faster.clone(), c125],
    ] {
        let inputs = [FileInput::from_segments(order).unwrap()];
        FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
    }
    for order in [vec![c120.clone(), faster.clone()], vec![faster, c120]] {
        let inputs = [FileInput::from_segments(order).unwrap()];
        assert!(matches!(
            FileSource::open_host(&inputs, FrameSync::ZERO, true),
            Err(SourceError::Init { reason, .. }) if reason.contains("frame rate mismatch")
        ));
    }
}

#[test]
fn chapter_rate_tolerance_is_exact_for_decimal_rates() {
    let dir = tempfile::tempdir().unwrap();
    let [slow, boundary, fast] = [(317, 10), (161, 5), (323, 10)].map(|rate| {
        let path = dir.path().join(format!("{}.mp4", rate.0));
        write_chapter(&path, 120, 0, rate);
        path
    });
    let open = |paths| {
        let inputs = [FileInput::from_segments(paths).unwrap()];
        FileSource::open_host(&inputs, FrameSync::ZERO, true)
    };
    open(vec![slow.clone(), boundary.clone()]).unwrap();
    open(vec![boundary, slow.clone()]).unwrap();
    assert!(matches!(
        open(vec![slow, fast]),
        Err(SourceError::Init { reason, .. }) if reason.contains("31.70 to 32.30 fps")
    ));
}

#[test]
fn rate_tolerance_applies_to_every_pair_of_known_rates() {
    let mut known = None;
    for rate in [Some(Rational(60, 1)), None, Some(Rational(119, 2))] {
        assert!(frame_rate_mismatch(&mut known, rate).is_none());
    }
    assert!(frame_rate_mismatch(&mut known, Some(Rational(121, 2))).is_some());
}

#[test]
fn chained_frame_rate_mismatch_is_checked_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("left.mp4");
    let first = dir.path().join("first.mp4");
    let second = dir.path().join("second.mp4");
    write_chapter(&left, 8, 0, (60, 1));
    write_chapter(&first, 1, 0, (60, 1));
    let inputs = [
        FileInput::single(left),
        FileInput::from_segments(vec![first, second.clone()]).unwrap(),
    ];
    write_chapter(&second, 7, 1, (30, 1));
    let chain = FileInput::from_segments(vec![
        inputs[0].first().to_owned(),
        inputs[1].first().to_owned(),
        second.clone(),
    ])
    .unwrap();
    assert!(matches!(
        FileSource::open_host(&[chain], FrameSync::ZERO, true),
        Err(SourceError::Init { path, reason })
            if path == second.display().to_string() && reason.contains("frame rate mismatch")
    ));
    assert!(matches!(
        FileSource::open_host(&inputs, FrameSync::ZERO, true),
        Err(SourceError::Init { path, reason })
            if path == second.display().to_string() && reason.contains("frame rate mismatch")
    ));
    for rate in [(60000, 1001), (119, 2)] {
        write_chapter(&second, 7, 1, rate);
        // Single-camera chains keep the <= 0.5 fps chapter tolerance (with a warning).
        let mono_chain =
            FileInput::from_segments(vec![inputs[1].first().to_owned(), second.clone()]).unwrap();
        FileSource::open_host(&[mono_chain], FrameSync::ZERO, true).unwrap();
        assert!(inspect_recordings(&inputs)[1].recording_warnings[1].contains("frame rate"));

        // Multi-camera chains require <= 1 ppm chapter uniformity regardless of chapter order,
        // so `[60] + [60, 59.5]` and `[60] + [59.5, 60]` both reject symmetrically.
        assert!(matches!(
            FileSource::open_host(&inputs, FrameSync::ZERO, true),
            Err(SourceError::Init { reason, .. }) if reason.contains("inconsistent frame rates")
        ));
        let reversed = [
            inputs[0].clone(),
            FileInput::from_segments(vec![second.clone(), inputs[1].first().to_owned()]).unwrap(),
        ];
        assert!(matches!(
            FileSource::open_host(&reversed, FrameSync::ZERO, true),
            Err(SourceError::Init { reason, .. }) if reason.contains("inconsistent frame rates")
        ));
    }

    // Equivalent container rates within exact 1.0 ppm (30000/1001 vs 2997/100) stay accepted
    // in either chapter order for multi-camera chains.
    let ntsc_left = dir.path().join("ntsc_left.mp4");
    let ntsc_a = dir.path().join("ntsc_a.mp4");
    let ntsc_b = dir.path().join("ntsc_b.mp4");
    write_chapter(&ntsc_left, 8, 0, (30000, 1001));
    write_chapter(&ntsc_a, 2, 0, (30000, 1001));
    write_chapter(&ntsc_b, 6, 2, (2997, 100));
    for order in [vec![ntsc_a.clone(), ntsc_b.clone()], vec![ntsc_b, ntsc_a]] {
        let pair = [
            FileInput::single(ntsc_left.clone()),
            FileInput::from_segments(order).unwrap(),
        ];
        FileSource::open_host(&pair, FrameSync::ZERO, true).unwrap();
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
        let sync = FrameSync::from_frames(offset, (30, 1), drift_ppm).unwrap();
        let schedule = PairingSchedule::new(&[(30, 1), (30, 1)], sync).unwrap();
        let expected_total = schedule.aligned_frame_count(&[TOTAL as u64, TOTAL as u64]);
        let mut src = FileSource::open_host(&inputs, sync, true).unwrap();
        assert_eq!(src.total_frames(), Some(expected_total));

        let mut pairs = Vec::new();
        while let Some(f) = src.next_frame().unwrap() {
            pairs.push((decode_index(&f, 0) as u64, decode_index(&f, 1) as u64));
        }
        assert_eq!(pairs.len() as u64, expected_total);
        for (n, &(l, r)) in pairs.iter().enumerate() {
            assert_eq!(l, schedule.camera_frame(0, n as u64).unwrap());
            assert_eq!(r, schedule.camera_frame(1, n as u64).unwrap());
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
        camera_backends: vec![
            if any_hw_decoder {
                DecodeBackend::Cuda
            } else {
                DecodeBackend::Software
            };
            is_10bit.len()
        ],
        #[cfg(feature = "gpu")]
        camera_is_chained: vec![false; is_10bit.len()],
        #[cfg(feature = "gpu")]
        hw_allowed: any_hw_decoder,
        #[cfg(feature = "gpu")]
        camera_supports_hw: vec![any_hw_decoder; is_10bit.len()],
        #[cfg(feature = "gpu")]
        camera_hw_pool_info: vec![None; is_10bit.len()],
        #[cfg(feature = "gpu")]
        any_hw_decoder,
        full_range: false,
        matrix: Default::default(),
        color: Default::default(),
        rotations: vec![0; is_10bit.len()],
        schedule: PairingSchedule::new(&vec![(30, 1); is_10bit.len()], FrameSync::ZERO).unwrap(),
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
        #[cfg(feature = "gpu")]
        hw_decode_failed: false,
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
    // Hardware probe decode failure clears hardware flags so fallback uses software decode.
    #[cfg(feature = "gpu")]
    {
        let mut failed_probe = make_probe(vec![false, false], vec![false, false], false);
        failed_probe.hw_decode_failed = true;
        assert_eq!(failed_probe.host_format(true), HostFormat::Yuv420p);
        assert!(failed_probe.hw_decode_failed);
    }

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

type Yuv420pSnapshot = Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>;

fn snapshot_yuv420p(frame: &SourceFrame) -> Yuv420pSnapshot {
    let reco_core::source::FrameSet::Yuv420p(planes) = &frame.images else {
        panic!("expected host YUV420P planes");
    };
    planes
        .iter()
        .map(|p| (p.y.clone(), p.u.clone(), p.v.clone()))
        .collect()
}

fn drain_sequential_oracle(inputs: &[FileInput], sync: FrameSync) -> (u64, Vec<Yuv420pSnapshot>) {
    let mut seq = FileSource::open_host(inputs, sync, true).unwrap();
    for cam in 0..inputs.len() {
        seq.inputs.set_seekable(cam, false);
    }
    let first = seq
        .next_frame()
        .unwrap()
        .expect("oracle must produce aligned frame 0");
    let (first_decoded, _) = seq.inputs.take_seek_stats();
    let mut frames = vec![snapshot_yuv420p(&first)];
    while let Some(frame) = seq.next_frame().unwrap() {
        frames.push(snapshot_yuv420p(&frame));
    }
    (first_decoded, frames)
}

#[test]
fn stereo_sync_offset_fast_seeks_at_target_zero_and_matches_sequential() {
    let dir = tempfile::tempdir().unwrap();
    const TOTAL: usize = 150;
    let (left, right) = (dir.path().join("left.mp4"), dir.path().join("right.mp4"));
    for (path, index_offset) in [(&left, 0usize), (&right, 160usize)] {
        write_indexed(
            path,
            "libx264",
            TOTAL,
            15,
            0,
            FAST_H264,
            &[],
            (1, 30),
            (30, 1),
            |i| i as i64,
            index_offset,
        );
    }
    let inputs = [
        FileInput::single(left.clone()),
        FileInput::single(right.clone()),
    ];

    // Large positive and negative sync offsets (both keyframe-aligned ±90 and mid-GOP ±95)
    // must fast-seek at target == 0 and match sequential decode pixel-for-pixel.
    for (offset, drift_ppm) in [
        (90_i64, 0.0_f64),
        (-90_i64, 0.0_f64),
        (95_i64, 0.0_f64),
        (-95_i64, 0.0_f64),
        (90_i64, 10_000.0_f64),
        (-90_i64, -10_000.0_f64),
    ] {
        let sync = FrameSync::from_frames(offset, (30, 1), drift_ppm).unwrap();
        let schedule = PairingSchedule::new(&[(30, 1), (30, 1)], sync).unwrap();
        let expected_total = schedule.aligned_frame_count(&[TOTAL as u64, TOTAL as u64]);
        let (seq_first_decoded, expected) = drain_sequential_oracle(&inputs, sync);
        assert_eq!(expected.len() as u64, expected_total);
        assert!(
            seq_first_decoded >= offset.unsigned_abs() + 2,
            "offset={offset}: sequential oracle unexpectedly decoded only {seq_first_decoded} frames"
        );

        let mut src = FileSource::open_host(&inputs, sync, true).unwrap();
        // Lazy start: opening FileSource must not decode before first read or start_decoding.
        assert_eq!(src.inputs.take_seek_stats(), (0, 0));
        let codecs = src.stream_codecs_tracker();

        let first = src
            .next_frame()
            .unwrap()
            .expect("fast-seek source must produce aligned frame 0");
        let (fast_first_decoded, fallbacks) = src.inputs.take_seek_stats();
        assert_eq!(fallbacks, 0, "offset={offset} drift={drift_ppm}");
        assert!(
            fast_first_decoded < 45,
            "offset={offset} drift={drift_ppm}: expected fast seek at target 0, decoded {fast_first_decoded} (sequential decoded {seq_first_decoded})"
        );
        assert_eq!(
            codecs.resolve(),
            vec![Some("h264".to_string()), Some("h264".to_string())]
        );

        let mut actual = vec![snapshot_yuv420p(&first)];
        while let Some(frame) = src.next_frame().unwrap() {
            actual.push(snapshot_yuv420p(&frame));
        }
        assert_eq!(
            actual, expected,
            "offset={offset} drift={drift_ppm}: fast-seek frames diverged from sequential decode"
        );

        // Backward seek(0) re-uses fast seek, and subsequent short_forward seek(10) stays aligned.
        let _ = src.inputs.take_seek_stats();
        src.seek(0).unwrap();
        let f0 = src.next_frame().unwrap().unwrap();
        let (reseek_decoded, reseek_fallbacks) = src.inputs.take_seek_stats();
        assert_eq!(reseek_fallbacks, 0);
        assert!(
            reseek_decoded < 45,
            "offset={offset}: backward seek(0) decoded {reseek_decoded}"
        );
        assert_eq!(snapshot_yuv420p(&f0), expected[0]);

        src.seek(10).unwrap();
        let f10 = src.next_frame().unwrap().unwrap();
        assert_eq!(snapshot_yuv420p(&f10), expected[10]);
    }

    // Calling seek(start_frame) before first read must remain lazy (no wasted decode at frame 0).
    let sync = FrameSync::from_frames(95, (30, 1), 0.0).unwrap();
    let (_, expected_95) = drain_sequential_oracle(&inputs, sync);
    let mut lazy = FileSource::open_host(&inputs, sync, true).unwrap();
    lazy.seek(10).unwrap();
    assert_eq!(lazy.inputs.take_seek_stats(), (0, 0));
    let f10 = lazy.next_frame().unwrap().unwrap();
    let (decoded, fallbacks) = lazy.inputs.take_seek_stats();
    assert_eq!(fallbacks, 0);
    assert!(decoded < 45, "lazy seek(10) decoded {decoded}");
    assert_eq!(snapshot_yuv420p(&f10), expected_95[10]);

    // Offset >= clip length must hit clean EOF at target == 0 without error.
    let mut eof_src = FileSource::open_host(
        &inputs,
        FrameSync::from_frames(TOTAL as i64, (30, 1), 0.0).unwrap(),
        true,
    )
    .unwrap();
    assert!(eof_src.next_frame().unwrap().is_none());
    assert!(eof_src.is_exhausted());
}

#[test]
fn stereo_sync_offset_target_zero_fast_seeks_into_chained_segment() {
    let dir = tempfile::tempdir().unwrap();
    const SEG_FRAMES: usize = 90;
    let make_chain = |prefix: &str, base_offset: usize| {
        let segs: Vec<_> = (0..2)
            .map(|s| {
                let path = dir.path().join(format!("{prefix}_seg{s}.mp4"));
                write_indexed(
                    &path,
                    "libx264",
                    SEG_FRAMES,
                    15,
                    0,
                    FAST_H264,
                    &[],
                    (1, 30),
                    (30, 1),
                    |i| i as i64,
                    base_offset + s * SEG_FRAMES,
                );
                path
            })
            .collect();
        FileInput::from_segments(segs).unwrap()
    };
    let inputs = [make_chain("left", 0), make_chain("right", 200)];

    // +125 jumps camera 1 directly into segment 1 (local frame 35);
    // -90 jumps camera 0 directly to segment 1 local frame 0.
    for offset in [125_i64, -90_i64] {
        let sync = FrameSync::from_frames(offset, (30, 1), 0.0).unwrap();
        let (seq_first_decoded, expected) = drain_sequential_oracle(&inputs, sync);
        assert_eq!(
            expected.len(),
            2 * SEG_FRAMES - offset.unsigned_abs() as usize
        );
        assert!(seq_first_decoded >= offset.unsigned_abs() + 2);

        let mut src = FileSource::open_host(&inputs, sync, true).unwrap();
        let codecs = src.stream_codecs_tracker();
        let first = src
            .next_frame()
            .unwrap()
            .expect("chained fast-seek must produce aligned frame 0");
        let (fast_first_decoded, fallbacks) = src.inputs.take_seek_stats();
        assert_eq!(fallbacks, 0, "chained offset={offset}");
        assert!(
            fast_first_decoded < 45,
            "chained offset={offset}: expected direct segment-1 fast seek, decoded {fast_first_decoded} (sequential decoded {seq_first_decoded})"
        );
        assert_eq!(
            codecs.resolve(),
            vec![Some("h264".to_string()), Some("h264".to_string())]
        );

        let mut actual = vec![snapshot_yuv420p(&first)];
        while let Some(frame) = src.next_frame().unwrap() {
            actual.push(snapshot_yuv420p(&frame));
        }
        assert_eq!(
            actual, expected,
            "chained offset={offset}: fast-seek frames diverged from sequential decode"
        );
    }

    // Leading camera (target_raw == 0) starts sequentially at segment 0 and must keep
    // observing frame counts and segment boundaries as it crosses into segment 1.
    let mut obs = FileSource::open_host(
        &inputs,
        FrameSync::from_frames(35, (30, 1), 0.0).unwrap(),
        true,
    )
    .unwrap();
    let mut count = 0u64;
    while obs.next_frame().unwrap().is_some() {
        count += 1;
    }
    assert_eq!(count, (2 * SEG_FRAMES - 35) as u64);
    let (_, fallbacks) = obs.inputs.take_seek_stats();
    assert_eq!(fallbacks, 0);
    let (obs_frames, obs_segments) = obs.inputs.observed_state(0);
    assert!(
        obs_frames >= count && obs_frames <= (2 * SEG_FRAMES) as u64,
        "unexpected observed_frames={obs_frames} for count={count}"
    );
    assert_eq!(obs_segments, vec![SEG_FRAMES as u64]);

    // Runtime FallbackSequential on the delayed camera when fast == true at target == 0
    // (cam 0 Ready at raw 0, cam 1 falls back to sequential and aligns to raw 20).
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};

    let (left_mkv, right_mkv) = (dir.path().join("fb_l.mkv"), dir.path().join("fb_r.mkv"));
    for (path, offset) in [(&left_mkv, 0usize), (&right_mkv, 50usize)] {
        write_indexed(
            path,
            "libx264",
            40,
            10,
            0,
            FAST_H264,
            &[],
            (1, 30),
            (30, 1),
            |i| i as i64,
            offset,
        );
    }
    let payload = Arc::new(std::fs::read(&right_mkv).unwrap());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop_srv = Arc::new(AtomicBool::new(false));
    let (t_stop, t_data) = (stop_srv.clone(), payload.clone());
    let server = std::thread::spawn(move || {
        let mut hs = Vec::new();
        while let Ok((mut s, _)) = listener.accept() {
            if t_stop.load(Ordering::Acquire) {
                break;
            }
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

    let fb_inputs = Arc::new(DecodeInputs::new(
        &[
            FileInput::single(left_mkv),
            FileInput::single(std::path::PathBuf::from(format!("http://{addr}/cam1.mkv"))),
        ],
        PairingSchedule::new(
            &[(30, 1), (30, 1)],
            FrameSync::from_frames(20, (30, 1), 0.0).unwrap(),
        )
        .unwrap(),
        Backend::Host {
            software_decode: true,
            format: HostFormat::Yuv420p,
            hw_target: crate::ffmpeg::decoder::HwDecodeTarget::default(),
            shared_device: None,
        },
        &[true, true],
        &[],
        &[],
        &[],
        false,
        Default::default(),
        &[],
    ));
    let wi = fb_inputs.clone();
    let (stream, worker) = Restartable::new(move |tx, s| wi.run(0, false, 1, tx, s)).unwrap();
    let mut pairs = Vec::new();
    while let Some(AnalysisFrame::Frame(f)) = stream.receive().unwrap() {
        pairs.push((decode_index(&f, 0), decode_index(&f, 1)));
    }
    drop(stream);
    worker.join().unwrap();
    assert_eq!(pairs.len(), 20);
    for (n, &(l, r)) in pairs.iter().enumerate() {
        assert_eq!((l, r), (n, 50 + 20 + n));
    }
    assert!(!fb_inputs.is_seekable(1));
    let (_, fb_fallbacks) = fb_inputs.take_seek_stats();
    assert_eq!(fb_fallbacks, 1);

    stop_srv.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    server.join().unwrap();
}

#[test]
fn stereo_sync_offset_target_zero_preserves_exact_sync_on_timestamp_gap_mkv() {
    let dir = tempfile::tempdir().unwrap();
    let left_mkv = dir.path().join("left_cfr.mkv");
    let right_mkv = dir.path().join("right_gap.mkv");

    // Left is 120 CFR frames at 30 fps (90 kHz timebase); right inserts a
    // 1-frame timestamp gap at frame 10 so raw frame 94 sits at PTS = 95 * 3000.
    // Approximate timestamp seeking at target == 0 would pair (0, 94) instead
    // of (0, 95); exact-only startup must fall back sequentially and stay exact.
    write_indexed(
        &left_mkv,
        "libx264",
        120,
        10,
        0,
        FAST_H264,
        &[],
        (1, 90_000),
        (30, 1),
        |i| (i as i64) * 3000,
        0,
    );
    write_indexed(
        &right_mkv,
        "libx264",
        120,
        10,
        0,
        FAST_H264,
        &[],
        (1, 90_000),
        (30, 1),
        |i| ((i + usize::from(i >= 10)) as i64) * 3000,
        128,
    );

    let mut src = FileSource::open_host(
        &[FileInput::single(left_mkv), FileInput::single(right_mkv)],
        FrameSync::from_frames(95, (30, 1), 0.0).unwrap(),
        true,
    )
    .unwrap();
    let mut pairs = Vec::new();
    while let Some(f) = src.next_frame().unwrap() {
        pairs.push((decode_index(&f, 0), decode_index(&f, 1)));
    }
    assert_eq!(pairs.len(), 25);
    for (n, &(l, r)) in pairs.iter().enumerate() {
        assert_eq!(
            (l, r),
            (n, 128 + 95 + n),
            "sync shifted at aligned frame {n}"
        );
    }
}

#[test]
fn analysis_stride_skips_non_due_delivery_and_restores_on_rewind() {
    let dir = tempfile::tempdir().unwrap();
    let clip = dir.path().join("stride.mp4");
    write_indexed(
        &clip,
        "libx264",
        12,
        4,
        0,
        FAST_H264,
        &[],
        (1, 90_000),
        (30, 1),
        |i| i as i64 * 3000,
        0,
    );

    let mut src = FileSource::open_host(&[FileInput::single(clip)], FrameSync::ZERO, true).unwrap();
    src.start_decoding();
    src.set_analysis_stride(3);
    src.seek_exact(0).unwrap();

    let mut delivered = Vec::new();
    let mut skipped = 0usize;
    let mut total = 0usize;
    while let Some(item) = src.next_analysis_frame().unwrap() {
        match item {
            AnalysisFrame::Frame(frame) => {
                assert_eq!(total % 3, 0, "unexpected full frame at {total}");
                delivered.push(decode_index(&frame, 0));
            }
            AnalysisFrame::Skipped { .. } => {
                assert_ne!(
                    total % 3,
                    0,
                    "unexpected skipped frame at due index {total}"
                );
                skipped += 1;
            }
        }
        total += 1;
    }
    assert_eq!(total, 12);
    assert_eq!(skipped, 8);
    assert_eq!(delivered, vec![0, 3, 6, 9]);

    // Restoring stride = 1 and rewinding delivers every frame in full.
    src.set_analysis_stride(1);
    src.seek_exact(0).unwrap();
    let mut pass2 = Vec::new();
    while let Some(frame) = src.next_frame().unwrap() {
        pass2.push(decode_index(&frame, 0));
    }
    assert_eq!(pass2, (0..12).collect::<Vec<_>>());

    // Mid-stream stride reset without an explicit seek restarts full-frame delivery at the cursor.
    src.set_analysis_stride(3);
    src.seek_exact(0).unwrap();
    assert!(matches!(
        src.next_analysis_frame().unwrap(),
        Some(AnalysisFrame::Frame(f)) if decode_index(&f, 0) == 0
    ));
    src.set_analysis_stride(1);
    let next_full = src
        .next_frame()
        .unwrap()
        .expect("frame 1 after stride reset");
    assert_eq!(decode_index(&next_full, 0), 1);

    // Short forward seek under an active stride resets the stride origin to the seek target.
    src.set_analysis_stride(3);
    src.seek_exact(0).unwrap();
    assert!(matches!(
        src.next_analysis_frame().unwrap(),
        Some(AnalysisFrame::Frame(f)) if decode_index(&f, 0) == 0
    ));
    src.seek(2).unwrap();
    assert!(matches!(
        src.next_analysis_frame().unwrap(),
        Some(AnalysisFrame::Frame(f)) if decode_index(&f, 0) == 2
    ));
}

#[test]
fn sparse_pass1_keyframe_skip_reduces_decode_and_matches_dense_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let left_a = dir.path().join("left_a.mp4");
    let left_b = dir.path().join("left_b.mp4");
    let right_a = dir.path().join("right_a.mp4");
    let right_short = dir.path().join("right_short.mp4");
    let bframes_clip = dir.path().join("bframes.mp4");

    // Closed-GOP 15-frame clips (no B-frames) for exact sparse keyframe jumping.
    write_indexed(
        &left_a,
        "libx264",
        90,
        15,
        0,
        FAST_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    write_indexed(
        &left_b,
        "libx264",
        60,
        15,
        0,
        FAST_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        100,
    );
    write_indexed(
        &right_a,
        "libx264",
        90,
        15,
        0,
        FAST_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        200,
    );
    write_indexed(
        &right_short,
        "libx264",
        70,
        15,
        0,
        FAST_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        300,
    );
    // B-frame clip (2 B-frames, no b-adapt) must stay strictly dense with exact parity.
    write_indexed(
        &bframes_clip,
        "libx264",
        60,
        15,
        2,
        &[
            ("preset", "superfast"),
            ("crf", "14"),
            ("x264-params", "scenecut=0:bframes=2:b-adapt=0"),
        ],
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        40,
    );

    let verify_sparse = |inputs: &[FileInput],
                         sync: FrameSync,
                         start: u64,
                         stride: usize,
                         max_decode_pct: Option<u64>,
                         expect_dense: bool| {
        let (_, oracle) = drain_sequential_oracle(inputs, sync);
        let expected_slice = &oracle[start as usize..];

        let mut src = FileSource::open_host(inputs, sync, true).unwrap();
        src.set_analysis_stride(stride);
        if start > 0 {
            src.seek_exact(start).unwrap();
        }
        let mut total = 0usize;
        let mut delivered = 0usize;
        let mut skipped = 0usize;
        while let Some(item) = src.next_analysis_frame().unwrap() {
            let expected_due = total.is_multiple_of(stride);
            match item {
                AnalysisFrame::Frame(frame) => {
                    assert!(expected_due, "unexpected Frame at offset {total}");
                    assert_eq!(
                        snapshot_yuv420p(&frame),
                        expected_slice[total],
                        "due frame mismatch at offset {total} (start={start}, stride={stride})"
                    );
                    delivered += 1;
                }
                AnalysisFrame::Skipped { .. } => {
                    assert!(!expected_due, "unexpected Skipped at due offset {total}");
                    skipped += 1;
                }
            }
            total += 1;
        }
        assert_eq!(total, expected_slice.len());
        assert_eq!(delivered + skipped, total);
        let (decoded, _) = src.inputs.take_seek_stats();
        let dense_floor = (expected_slice.len() * inputs.len()) as u64;
        if let Some(pct) = max_decode_pct {
            assert!(
                decoded * 100 <= dense_floor * pct,
                "expected sparse Pass 1 decoded <= {pct}% of dense: decoded={decoded}, dense_floor={dense_floor}"
            );
        }
        if expect_dense {
            assert!(
                decoded >= dense_floor,
                "expected dense Pass 1 without sparse jumps: decoded={decoded}, dense_floor={dense_floor}"
            );
        }
    };

    // 1. Equal-length stereo, stride == GOP (15) with sync_offset = 0, +5, -4 and non-zero start.
    let stereo = [
        FileInput::single(left_a.clone()),
        FileInput::single(right_a.clone()),
    ];
    for (offset, start, stride, max_pct) in [
        (0_i64, 0_u64, 15_usize, Some(25)),
        (5, 0, 15, Some(45)),
        (-4, 3, 15, Some(60)),
        (0, 0, 10, None),
    ] {
        verify_sparse(
            &stereo,
            FrameSync::from_frames(offset, (30, 1), 0.0).unwrap(),
            start,
            stride,
            max_pct,
            false,
        );
    }

    // 2. Unequal camera lengths (90 vs 70 frames) with stride == 15.
    let unequal = [
        FileInput::single(left_a.clone()),
        FileInput::single(right_short),
    ];
    verify_sparse(&unequal, FrameSync::ZERO, 0, 15, Some(30), false);

    // 3. Multi-segment chained input (90 + 60 = 150 frames) with stride == 15.
    let chained = [FileInput::from_segments(vec![left_a, left_b]).unwrap()];
    verify_sparse(&chained, FrameSync::ZERO, 0, 15, Some(30), false);

    // 4. B-frame clip stays strictly dense (zero sparse jumps) with exact parity.
    let bframes = [FileInput::single(bframes_clip)];
    verify_sparse(&bframes, FrameSync::ZERO, 0, 15, None, true);

    // 5. Intra-refresh clip (`bframes=0`, gradual recovery) fails PTS landing check,
    //    falls back to dense decoding, and preserves all 90 frames with exact parity.
    let intra_refresh = dir.path().join("intra_refresh.mp4");
    write_indexed(
        &intra_refresh,
        "libx264",
        90,
        15,
        0,
        &[
            ("preset", "ultrafast"),
            ("crf", "14"),
            (
                "x264-params",
                "intra-refresh=1:keyint=15:scenecut=0:bframes=0:ref=1",
            ),
        ],
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        50,
    );
    verify_sparse(
        &[FileInput::single(&intra_refresh)],
        FrameSync::ZERO,
        0,
        15,
        None,
        true,
    );

    // 5b. Chained stream-copy trimmed intra-refresh (`cut15`, `cut70`) followed by a
    //     regular closed-GOP segment: first-packet IRAP probe rejects false indexed counts
    //     on `cut15`/`cut70`, and runtime `seg_start_raw` keeps sparse Pass 1 & seek_exact exact.
    let cut15 = dir.path().join("cut15.mp4");
    let cut70 = dir.path().join("cut70.mp4");
    for (out, count) in [(&cut15, "15"), (&cut70, "70")] {
        let status = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-ss", "0.5", "-i"])
            .arg(&intra_refresh)
            .args(["-frames:v", count, "-map", "0:v", "-c", "copy"])
            .arg(out)
            .status()
            .expect("ffmpeg stream-copy trim");
        assert!(status.success(), "ffmpeg trim failed for {out:?}");
    }
    assert!(!crate::ffmpeg::decoder::probe_first_packet_is_irap(&cut15));
    assert!(!crate::ffmpeg::decoder::probe_first_packet_is_irap(&cut70));
    assert!(crate::ffmpeg::decoder::probe_first_packet_is_irap(
        &dir.path().join("left_a.mp4")
    ));
    verify_sparse(
        &[FileInput::from_segments(vec![cut15, dir.path().join("left_a.mp4")]).unwrap()],
        FrameSync::ZERO,
        0,
        15,
        None,
        false,
    );
    let cut70_chain =
        [FileInput::from_segments(vec![cut70, dir.path().join("left_a.mp4")]).unwrap()];
    let mut seq_src = FileSource::open_host(&cut70_chain, FrameSync::ZERO, true).unwrap();
    let mut oracle_80 = None;
    for i in 0..=80u64 {
        let f = seq_src.next_frame().unwrap().unwrap();
        if i == 80 {
            oracle_80 = Some(decode_index(&f, 0));
        }
    }
    let mut seek_src = FileSource::open_host(&cut70_chain, FrameSync::ZERO, true).unwrap();
    seek_src.seek_exact(80).unwrap();
    let sought = seek_src.next_frame().unwrap().unwrap();
    assert_eq!(
        decode_index(&sought, 0),
        oracle_80.unwrap(),
        "chained seek_exact(80) after trimmed intra-refresh must not shift frames"
    );

    // 6. Non-zero clock drift (including +/-10,000 ppm max drift, realistic +/-37.7 ppm,
    //    both offset signs, nonzero starts, slips before/on/after due ticks, and segment
    //    joins) must still perform sparse keyframe skipping and match the dense oracle.
    let right_b = dir.path().join("right_b.mp4");
    write_indexed(
        &right_b,
        "libx264",
        60,
        15,
        0,
        FAST_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        160,
    );
    let chained_stereo = [
        FileInput::from_segments(vec![
            dir.path().join("left_a.mp4"),
            dir.path().join("left_b.mp4"),
        ])
        .unwrap(),
        FileInput::from_segments(vec![dir.path().join("right_a.mp4"), right_b]).unwrap(),
    ];
    for (offset, drift_ppm, start, stride, max_pct) in [
        // +/-10,000 ppm slips at aligned frame 50 and 150 (immediately before/on/after due ticks).
        (0_i64, 10_000.0_f64, 0_u64, 15_usize, Some(50)),
        (0, -10_000.0, 0, 15, Some(50)),
        // Slip lands directly on due tick 50 (start=5, stride=15 -> due 5,20,35,50,65,...);
        // camera 1 starts at raw frame 10 inside a 15-frame GOP so camera 0 drives most skipping.
        (5, 10_000.0, 5, 15, Some(85)),
        (-4, -10_000.0, 5, 15, Some(85)),
        // Slip lands immediately before due tick 51 (start=6, stride=15) and after due tick 49 (start=4, stride=15).
        (3, 10_000.0, 6, 15, Some(85)),
        (-3, -10_000.0, 4, 15, Some(85)),
        // Mid-range positive/negative drift (first slip at aligned frame 67 inside 150-frame chain).
        (7, 7_500.0, 0, 15, Some(75)),
        (-6, -7_500.0, 3, 15, Some(75)),
    ] {
        verify_sparse(
            &chained_stereo,
            FrameSync::from_frames(offset, (30, 1), drift_ppm).unwrap(),
            start,
            stride,
            max_pct,
            false,
        );
    }
}

#[test]
fn file_source_cancel_seek_resume_and_edit_list_frame_total() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let clip = dir.path().join("clip.mp4");
    write_indexed(
        &clip,
        "libx264",
        30,
        15,
        0,
        FAST_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        10,
    );

    // 1. Rewinding with `seek_exact` while `interrupted` is still true (as `Session::run`
    //    does during cancellation teardown) must not spawn an immediately-cancelled worker
    //    whose EOF poisons the next resumed run.
    let mut src =
        FileSource::open_host(&[FileInput::single(&clip)], FrameSync::ZERO, true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    src.set_interrupted(stop.clone());
    let mut first_part = Vec::new();
    for _ in 0..7 {
        first_part.push(decode_index(&src.next_frame().unwrap().unwrap(), 0));
    }
    stop.store(true, Ordering::Relaxed);
    src.seek_exact(7).unwrap();
    assert!(!src.is_exhausted());
    stop.store(false, Ordering::Relaxed);
    let mut rest = Vec::new();
    while let Some(f) = src.next_frame().unwrap() {
        rest.push(decode_index(&f, 0));
    }
    assert_eq!(first_part.len() + rest.len(), 30);
    let combined: Vec<usize> = first_part.into_iter().chain(rest).collect();
    let expected: Vec<usize> = (10..40).collect();
    assert_eq!(combined, expected);

    // 2. Edit-list trimmed MP4 (`AVINDEX_DISCARD_FRAME`) must report visible frames, not raw packets.
    let cut = dir.path().join("acut2.mp4");
    let status = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-ss", "0.2", "-i"])
        .arg(&clip)
        .args(["-c", "copy"])
        .arg(&cut)
        .status()
        .expect("ffmpeg edit-list trim");
    assert!(status.success());
    let mut cut_src =
        FileSource::open_host(&[FileInput::single(&cut)], FrameSync::ZERO, true).unwrap();
    let reported = cut_src.total_frames().unwrap();
    let mut decoded = 0u64;
    while cut_src.next_frame().unwrap().is_some() {
        decoded += 1;
    }
    assert_eq!(
        reported, decoded,
        "edit-list trimmed clip total_frames must match visible decoded frames"
    );
}

#[test]
fn mixed_fps_pairing_parity_across_sequential_seek_sparse_and_packet_ring() {
    use reco_core::source::AnalysisFrame;

    let dir = tempfile::tempdir().unwrap();
    let fps30 = dir.path().join("c30.mp4");
    let fps60 = dir.path().join("c60.mp4");
    let fps60_bf_nz = dir.path().join("c60_bf_nz.mp4");
    let fps24 = dir.path().join("c24.mp4");
    let ch30_a = dir.path().join("ch30_a.mp4");
    let ch30_b = dir.path().join("ch30_b.mp4");
    let ch60_a = dir.path().join("ch60_a.mp4");
    let ch60_b = dir.path().join("ch60_b.mp4");
    let ch60_c = dir.path().join("ch60_c.mp4");

    // Zero-delay indexed fixtures (GOP=6 on 60 fps so stride=3 lands directly on keyframe 6).
    write_indexed(
        &fps30,
        "libx264",
        60,
        6,
        0,
        FIXED_GOP_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    write_indexed(
        &fps60,
        "libx264",
        120,
        6,
        0,
        FIXED_GOP_H264,
        &[],
        (1, 60),
        (60, 1),
        |i| i as i64,
        0,
    );
    // B-frames (bf=2) + nonzero PTS origin (+120 ticks = +2s).
    write_indexed(
        &fps60_bf_nz,
        "libx264",
        120,
        12,
        2,
        FIXED_GOP_H264,
        &[],
        (1, 60),
        (60, 1),
        |i| 120 + i as i64,
        0,
    );
    write_indexed(
        &fps24,
        "libx264",
        48,
        12,
        0,
        FIXED_GOP_H264,
        &[],
        (1, 24),
        (24, 1),
        |i| i as i64,
        0,
    );
    // Asymmetric chained chapters: [25, 35] at 30 fps vs [40, 40, 40] at 60 fps.
    write_indexed(
        &ch30_a,
        "libx264",
        25,
        10,
        0,
        FIXED_GOP_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    write_indexed(
        &ch30_b,
        "libx264",
        35,
        10,
        0,
        FIXED_GOP_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        25,
    );
    for (idx, p) in [&ch60_a, &ch60_b, &ch60_c].into_iter().enumerate() {
        write_indexed(
            p,
            "libx264",
            40,
            10,
            0,
            FIXED_GOP_H264,
            &[],
            (1, 60),
            (60, 1),
            |i| i as i64,
            idx * 40,
        );
    }

    struct MixedCase {
        label: &'static str,
        inputs: [FileInput; 2],
        rates: [(u32, u32); 2],
        totals: [u64; 2],
        sync: FrameSync,
    }
    let cases = [
        MixedCase {
            label: "30+60_pos_offset_pos_drift",
            inputs: [FileInput::single(&fps30), FileInput::single(&fps60)],
            rates: [(30, 1), (60, 1)],
            totals: [60, 120],
            sync: FrameSync::new(12_500, 10_000.0).unwrap(),
        },
        MixedCase {
            label: "60+30_neg_offset_neg_drift_repeat",
            inputs: [FileInput::single(&fps60), FileInput::single(&fps30)],
            rates: [(60, 1), (30, 1)],
            totals: [120, 60],
            sync: FrameSync::new(-12_500, -10_000.0).unwrap(),
        },
        MixedCase {
            label: "30+60_bframes_nonzero_pts",
            inputs: [FileInput::single(&fps30), FileInput::single(&fps60_bf_nz)],
            rates: [(30, 1), (60, 1)],
            totals: [60, 120],
            sync: FrameSync::new(50_000, 0.0).unwrap(),
        },
        MixedCase {
            label: "24+60_fractional_decimation",
            inputs: [FileInput::single(&fps24), FileInput::single(&fps60)],
            rates: [(24, 1), (60, 1)],
            totals: [48, 120],
            sync: FrameSync::new(10_000, 0.0).unwrap(),
        },
        MixedCase {
            label: "asymmetric_chapters_30+60",
            inputs: [
                FileInput::from_segments(vec![ch30_a, ch30_b]).unwrap(),
                FileInput::from_segments(vec![ch60_a, ch60_b, ch60_c]).unwrap(),
            ],
            rates: [(30, 1), (60, 1)],
            totals: [60, 120],
            sync: FrameSync::new(100_000, -10_000.0).unwrap(),
        },
    ];

    for MixedCase {
        label,
        inputs,
        rates,
        totals,
        sync,
    } in cases
    {
        let sched = PairingSchedule::new(&rates, sync).unwrap();
        let expected_total = sched.aligned_frame_count(&totals);
        let expected: Vec<(u64, u64)> = (0..expected_total)
            .map(|n| {
                (
                    sched.camera_frame(0, n).unwrap(),
                    sched.camera_frame(1, n).unwrap(),
                )
            })
            .collect();

        // 1. Dense sequential decode.
        let mut src = FileSource::open_host(&inputs, sync, true).unwrap();
        assert_eq!(
            src.info().fps_rational,
            sched
                .output_fps_rational()
                .map(|(n, d)| (n as i32, d as i32)),
            "{label}: output fps_rational"
        );
        assert_eq!(src.total_frames(), Some(expected_total), "{label}: total");
        let mut dense = Vec::new();
        while let Some(f) = src.next_frame().unwrap() {
            dense.push((decode_index(&f, 0) as u64, decode_index(&f, 1) as u64));
        }
        assert_eq!(dense, expected, "{label}: dense sequential mismatch");

        // 2. Exact seek (backward + forward) and short_forward seek preserve pairing phase.
        for target in [0_u64, 1, 7, 25, expected_total.saturating_sub(1), 3] {
            if target >= expected_total {
                continue;
            }
            src.seek_exact(target).unwrap();
            let f = src.next_frame().unwrap().expect("seek_exact frame");
            assert_eq!(
                (decode_index(&f, 0) as u64, decode_index(&f, 1) as u64),
                expected[target as usize],
                "{label}: seek_exact({target})"
            );
            // Short-forward seek (+5 aligned frames) without resetting phase.
            if target + 5 < expected_total {
                src.seek(target + 5).unwrap();
                let f2 = src.next_frame().unwrap().expect("short_forward frame");
                assert_eq!(
                    (decode_index(&f2, 0) as u64, decode_index(&f2, 1) as u64),
                    expected[(target + 5) as usize],
                    "{label}: short_forward({})",
                    target + 5
                );
            }
        }

        // 3. TwoPass sparse analysis (stride=3).
        src.seek_exact(0).unwrap();
        src.set_analysis_stride(3);
        let mut sparse_seen = Vec::new();
        while let Some(af) = src.next_analysis_frame().unwrap() {
            match af {
                AnalysisFrame::Frame(f) => {
                    sparse_seen.push(Some((
                        decode_index(&f, 0) as u64,
                        decode_index(&f, 1) as u64,
                    )));
                }
                AnalysisFrame::Skipped { .. } => sparse_seen.push(None),
            }
        }
        assert_eq!(
            sparse_seen.len() as u64,
            expected_total,
            "{label}: sparse len"
        );
        for (n, item) in sparse_seen.iter().enumerate() {
            if n % 3 == 0 {
                assert_eq!(*item, Some(expected[n]), "{label}: sparse due frame {n}");
            } else {
                assert!(item.is_none(), "{label}: sparse skipped frame {n}");
            }
        }

        // 4. PacketRing with normal budget (1 MiB) AND tiny budget (256 B forcing yield-to-render),
        //    with sparse analysis stride=3 (lands directly on GOP=6 keyframes at aligned=3,6,...).
        for max_bytes in [1024 * 1024_usize, 256_usize] {
            src.set_analysis_stride(3);
            src.seek_exact(0).unwrap();
            src.enable_packet_ring(max_bytes).unwrap();
            let lookahead = 8_usize;
            let mut analysis_out = Vec::new();
            let mut render_out = Vec::new();
            let mut analysis_eof = false;
            while render_out.len() < expected.len() {
                while !analysis_eof
                    && analysis_out.len() < render_out.len() + lookahead
                    && !src.packet_ring_budget_full()
                {
                    match src.next_analysis_frame().unwrap() {
                        Some(AnalysisFrame::Frame(f)) => {
                            analysis_out.push(Some((
                                decode_index(&f, 0) as u64,
                                decode_index(&f, 1) as u64,
                            )));
                        }
                        Some(AnalysisFrame::Skipped { .. }) => analysis_out.push(None),
                        None if src.packet_ring_budget_full() => break,
                        None => analysis_eof = true,
                    }
                }
                let Some(rf) = src.next_frame().unwrap() else {
                    break;
                };
                render_out.push((decode_index(&rf, 0) as u64, decode_index(&rf, 1) as u64));
            }
            assert_eq!(
                render_out, expected,
                "{label}: packet_ring(max_bytes={max_bytes}) render mismatch"
            );
            assert_eq!(
                analysis_out.len(),
                expected.len(),
                "{label}: packet_ring(max_bytes={max_bytes}) analysis len"
            );
            for (n, item) in analysis_out.iter().enumerate() {
                if n % 3 == 0 {
                    assert_eq!(
                        *item,
                        Some(expected[n]),
                        "{label}: packet_ring(max_bytes={max_bytes}) analysis frame {n}"
                    );
                } else {
                    assert!(item.is_none());
                }
            }
            src.disable_packet_ring();
        }
    }
}

#[test]
fn mixed_fps_rejects_indexed_vfr_while_matching_fps_vfr_remains_supported() {
    let dir = tempfile::tempdir().unwrap();
    let vfr30 = dir.path().join("vfr30.mp4");
    let cfr60 = dir.path().join("cfr60.mp4");

    // 30 fps indexed MP4 with a 2-frame timestamp gap after frame 10.
    write_indexed(
        &vfr30,
        "libx264",
        24,
        12,
        0,
        FAST_H264,
        &[],
        (1, 30),
        (30, 1),
        |i| if i < 10 { i as i64 } else { (i + 2) as i64 },
        0,
    );
    write_indexed(
        &cfr60,
        "libx264",
        48,
        12,
        0,
        FAST_H264,
        &[],
        (1, 60),
        (60, 1),
        |i| i as i64,
        0,
    );

    // Matching-FPS VFR continues to open (preserves intact VFR regression contract).
    FileSource::open_host(
        &[FileInput::single(&vfr30), FileInput::single(&vfr30)],
        FrameSync::ZERO,
        true,
    )
    .unwrap();

    // Mixed-FPS rejects indexed VFR explicitly in either camera order.
    for pair in [
        [FileInput::single(&vfr30), FileInput::single(&cfr60)],
        [FileInput::single(&cfr60), FileInput::single(&vfr30)],
    ] {
        assert!(matches!(
            FileSource::open_host(&pair, FrameSync::ZERO, true),
            Err(SourceError::Init { reason, .. })
                if reason.contains("variable frame timing") && reason.contains("CFR")
        ));
    }
}
