//! Source terminal-state and polling tests.

use super::*;

#[test]
fn segment_counts_form_the_same_total_and_keep_unknowns_unknown() {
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
}

#[test]
fn recording_metadata_is_cached_and_unknown_inputs_are_not_invented() {
    let mut source = source(vec![]);
    source.probe.counts = vec![Some(vec![100, 300, 200]), None];
    assert_eq!(
        source.segment_frame_counts(0),
        Some([100, 300, 200].as_slice())
    );
    assert_eq!(source.segment_frame_counts(1), None);
    assert_eq!(source.segment_frame_counts(2), None);
}
fn source(messages: Vec<Message<SourceFrame>>) -> FileSource {
    let (tx, rx) = std::sync::mpsc::sync_channel(messages.len());
    for message in messages {
        tx.send(message).unwrap();
    }
    let mut source = FileSource::new(
        &[],
        FrameSync::ZERO,
        Probe {
            info: SourceInfo {
                layout: reco_core::source::StreamLayout::separate(vec![(2, 2); 2]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: None,
            },
            backend: DecodeBackend::Software,
            full_range: false,
            matrix: Default::default(),
            color: Default::default(),
            #[cfg(feature = "gpu")]
            pixel_format: reco_core::render::renderer::GpuPixelFormat::Nv12,
            #[cfg(feature = "gpu")]
            native_eligible: false,
            rotations: vec![0],
            camera_fps: vec![],
            counts: vec![],
            exact_counts: vec![],
            seekable: vec![],
        },
        Backend::Host {
            software_decode: true,
        },
    );
    source.stream = Some(Restartable::from_receiver(rx));
    source
}

fn failure() -> Message<SourceFrame> {
    Err(SourceError::Read {
        reason: "decode failed".into(),
    })
}

fn frame() -> Message<SourceFrame> {
    Ok(Some(SourceFrame::untimed(
        reco_core::source::FrameSet::Yuv420p(vec![]),
    )))
}

#[test]
fn blocking_and_polling_reads_propagate_worker_failure() {
    for polling in [true, false] {
        let mut source = source(vec![frame(), failure()]);
        assert!(source.next_frame().unwrap().is_some());
        let error = if polling {
            source.try_next_frame()
        } else {
            source.next_frame()
        };
        assert!(error.err().unwrap().to_string().contains("decode failed"));
        assert!(
            source
                .next_frame()
                .err()
                .unwrap()
                .to_string()
                .contains("decode failed")
        );
        assert!(
            source
                .try_next_frame()
                .err()
                .unwrap()
                .to_string()
                .contains("decode failed")
        );
        assert!(!source.is_exhausted());
        assert_eq!(source.current_frame, 1);
    }
}

#[test]
fn forward_seek_does_not_swallow_a_worker_failure() {
    let mut source = source(vec![frame(), failure()]);
    source.seek(2).unwrap();
    assert_eq!(source.current_frame, 0, "request must not consume frames");
    assert!(
        source
            .next_frame()
            .err()
            .unwrap()
            .to_string()
            .contains("decode failed")
    );
    assert_eq!(source.current_frame, 1);
    assert!(!source.is_exhausted());
}

#[test]
fn forward_seek_polling_is_bounded_and_newer_targets_replace_the_old_one() {
    let mut source = source((0..12).map(|_| frame()).collect());
    source.seek(9).unwrap();
    assert!(source.try_next_frame().unwrap().is_none());
    assert_eq!(source.current_frame, 1);
    assert!(!source.is_exhausted());
    source.seek(2).unwrap();
    assert!(source.try_next_frame().unwrap().is_none());
    assert!(source.try_next_frame().unwrap().is_some());
    assert_eq!(source.current_frame, 3);
    assert!(source.next_frame().unwrap().is_some());
    assert_eq!(source.current_frame, 4);
}

#[test]
fn forward_seek_preserves_eof_and_errors_in_both_read_modes() {
    for polling in [false, true] {
        for failed in [false, true] {
            let terminal = if failed { failure() } else { Ok(None) };
            let mut source = source(vec![frame(), terminal]);
            source.seek(3).unwrap();
            let result = if polling {
                assert!(source.try_next_frame().unwrap().is_none());
                assert!(!source.is_exhausted());
                source.try_next_frame()
            } else {
                source.next_frame()
            };
            assert_eq!(result.is_err(), failed);
            assert_eq!(source.is_exhausted(), !failed);
            assert_eq!(source.current_frame, 1);
            if !failed {
                assert!(result.unwrap().is_none());
            }
        }
    }
}

#[test]
fn unexpected_worker_disconnect_is_not_completion() {
    for polling in [true, false] {
        let mut source = source(vec![]);
        let result = if polling {
            source.try_next_frame()
        } else {
            source.next_frame()
        };
        assert!(result.err().unwrap().to_string().contains("disconnected"));
        assert!(!source.is_exhausted());
    }
}

fn write_numbered_mkv(path: &std::path::Path, frames: usize, base_luma: u8) {
    let config = crate::ffmpeg::encoder::EncoderConfig {
        encoder_name: Some("ffv1".into()),
        container: crate::output::Container::Mkv,
        gop_size: Some(1),
        ..Default::default()
    };
    let mut encoder = crate::ffmpeg::encoder::VideoEncoder::new(
        path,
        64,
        64,
        ffmpeg_next::Rational(30, 1),
        &config,
    )
    .unwrap();
    let y_len = 64 * 64;
    let mut pixels = vec![128u8; y_len * 3 / 2];
    for index in 0..frames {
        pixels[..y_len].fill(base_luma + (index as u8) * 10);
        encoder.write_nv12_frame(&pixels, None).unwrap();
    }
    encoder.finish().unwrap();
}

fn plane_luma(frame: &SourceFrame, camera: usize) -> u8 {
    let reco_core::source::FrameSet::Yuv420p(planes) = &frame.images else {
        panic!("expected host YUV420P planes");
    };
    planes[camera].y[32 * 64 + 32]
}

#[test]
fn non_seekable_file_source_seeks_forward_backward_and_with_start_time() {
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("left.mkv");
    let right = dir.path().join("right.mkv");
    write_numbered_mkv(&left, 12, 24);
    write_numbered_mkv(&right, 12, 30);

    let inputs = [FileInput::single(left), FileInput::single(right)];
    // Positive sync offset discards 2 leading frames from camera 1.
    let mut source = FileSource::open_host(&inputs, FrameSync::with_offset(2), true).unwrap();
    source.inputs.set_seekable(0, false);

    // Start-time seek before the first read.
    source.seek(3).unwrap();
    let frame = source.next_frame().unwrap().expect("missing frame 3");
    assert_eq!(plane_luma(&frame, 0), 24 + 3 * 10);
    assert_eq!(plane_luma(&frame, 1), 30 + 5 * 10);

    // Forward seek.
    source.seek(7).unwrap();
    let frame = source.next_frame().unwrap().expect("missing frame 7");
    assert_eq!(plane_luma(&frame, 0), 24 + 7 * 10);
    assert_eq!(plane_luma(&frame, 1), 30 + 9 * 10);

    // Backward seek.
    source.seek(1).unwrap();
    let frame = source.next_frame().unwrap().expect("missing frame 1");
    assert_eq!(plane_luma(&frame, 0), 24 + 10);
    assert_eq!(plane_luma(&frame, 1), 30 + 3 * 10);
}

#[test]
fn decode_inputs_discovers_non_seekable_stream_and_remembers_across_seeks() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let backing = dir.path().join("cam0.mkv");
    write_numbered_mkv(&backing, 12, 24);
    let payload = Arc::new(std::fs::read(&backing).unwrap());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let opens = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let thread_opens = Arc::clone(&opens);
    let thread_stop = Arc::clone(&stop);
    let thread_payload = Arc::clone(&payload);
    let server = std::thread::spawn(move || {
        let mut handlers = Vec::new();
        while let Ok((mut stream, _)) = listener.accept() {
            if thread_stop.load(Ordering::Acquire) {
                break;
            }
            thread_opens.fetch_add(1, Ordering::AcqRel);
            let data = Arc::clone(&thread_payload);
            handlers.push(std::thread::spawn(move || {
                let mut req = [0u8; 4096];
                let _ = stream.read(&mut req);
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nAccept-Ranges: none\r\nConnection: close\r\n\r\n",
                    data.len()
                );
                if stream.write_all(header.as_bytes()).is_ok() {
                    let _ = stream.write_all(&data);
                }
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Write);
            }));
        }
        for handle in handlers {
            let _ = handle.join();
        }
    });

    let url = std::path::PathBuf::from(format!("http://{addr}/cam0.mkv"));
    // Deliberately initialize probe_seekable as true so DecodeInputs must discover
    // non-seekability at runtime and remember it for all subsequent seeks.
    let inputs = Arc::new(DecodeInputs::new(
        &[FileInput::single(url)],
        FrameSync::ZERO,
        Backend::Host {
            software_decode: true,
        },
        &[true],
        &[],
        &[],
        &[],
        #[cfg(feature = "gpu")]
        None,
    ));
    assert!(inputs.is_seekable(0));

    let read_target = |target: u64, drain_all: bool| -> Vec<u8> {
        let worker_inputs = Arc::clone(&inputs);
        let (stream, worker) =
            Restartable::new(move |tx, stop| worker_inputs.run(target, tx, stop)).unwrap();
        let mut lumas = Vec::new();
        while let Some(frame) = stream.receive().unwrap() {
            lumas.push(plane_luma(&frame, 0));
            if !drain_all {
                break;
            }
        }
        drop(stream);
        let _ = worker.join();
        lumas
    };

    // First run verifies frames 0..12 and flips seekable to false.
    let all = read_target(0, true);
    assert_eq!(all.len(), 12);
    assert!(
        !inputs.is_seekable(0),
        "DecodeInputs must remember non-seekability once discovered"
    );
    assert_eq!(opens.load(Ordering::Acquire), 1);

    // Forward seek to verified frame 6 skips seek_grid and opens only once.
    let at_6 = read_target(6, false);
    assert_eq!(at_6, vec![24 + 6 * 10]);
    assert_eq!(opens.load(Ordering::Acquire), 2);

    // Backward seek to verified frame 2 skips seek_grid and opens only once.
    let at_2 = read_target(2, false);
    assert_eq!(at_2, vec![24 + 2 * 10]);
    assert_eq!(opens.load(Ordering::Acquire), 3);

    stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    server.join().unwrap();
}

fn encode_frame_index(y: &mut [u8], width: usize, height: usize, index: usize) {
    let hi = 24 + (index / 16) as u8 * 7;
    let lo = 24 + (index % 16) as u8 * 12;
    let half = (height / 2) * width;
    y[..half].fill(hi);
    y[half..].fill(lo);
}

fn decode_frame_index(frame: &SourceFrame, camera: usize) -> usize {
    let reco_core::source::FrameSet::Yuv420p(planes) = &frame.images else {
        panic!("expected host YUV420P planes");
    };
    let (w, h) = planes[camera].size;
    let w = w as usize;
    let h = h as usize;
    let top = planes[camera].y[(h / 4) * w + (w / 2)] as i32;
    let bot = planes[camera].y[(3 * h / 4) * w + (w / 2)] as i32;
    let hi = ((top - 24 + 3) / 7).max(0) as usize;
    let lo = ((bot - 24 + 6) / 12).max(0) as usize;
    hi * 16 + lo
}

#[allow(clippy::too_many_arguments)]
fn write_indexed_fixture(
    path: &std::path::Path,
    codec_name: &str,
    frames: usize,
    gop: u32,
    max_b_frames: usize,
    extra_opts: &[(&str, &str)],
    enc_tb: (i32, i32),
    rate: (i32, i32),
    pts_for: impl Fn(usize) -> i64,
    index_offset: usize,
) {
    write_indexed_fixture_with_muxer_opts(
        path,
        codec_name,
        frames,
        gop,
        max_b_frames,
        extra_opts,
        &[],
        enc_tb,
        rate,
        pts_for,
        index_offset,
    );
}

#[allow(clippy::too_many_arguments)]
fn write_indexed_fixture_with_muxer_opts(
    path: &std::path::Path,
    codec_name: &str,
    frames: usize,
    gop: u32,
    max_b_frames: usize,
    extra_opts: &[(&str, &str)],
    muxer_opts: &[(&str, &str)],
    enc_tb: (i32, i32),
    rate: (i32, i32),
    pts_for: impl Fn(usize) -> i64,
    index_offset: usize,
) {
    use ffmpeg_next as ffmpeg;
    crate::init();
    let (w, h) = (64u32, 64u32);
    let codec = ffmpeg::encoder::find_by_name(codec_name).expect("test encoder");
    let mut output = ffmpeg::format::output(path).unwrap();
    let mut stream = output.add_stream(codec).unwrap();
    let mut encoder = ffmpeg::codec::context::Context::new_with_codec(codec)
        .encoder()
        .video()
        .unwrap();
    encoder.set_width(w);
    encoder.set_height(h);
    encoder.set_format(ffmpeg::format::Pixel::YUV420P);
    encoder.set_time_base(enc_tb);
    encoder.set_frame_rate(Some(rate));
    encoder.set_gop(gop);
    encoder.set_max_b_frames(max_b_frames);
    encoder.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
    stream.set_parameters(&encoder);
    let mut options = ffmpeg::Dictionary::new();
    for &(k, v) in extra_opts {
        options.set(k, v);
    }
    let mut encoder = encoder.open_with(options).unwrap();
    stream.set_parameters(&encoder);
    stream.set_time_base(enc_tb);
    if muxer_opts.is_empty() {
        output.write_header().unwrap();
    } else {
        let mut dict = ffmpeg::Dictionary::new();
        for &(k, v) in muxer_opts {
            dict.set(k, v);
        }
        output.write_header_with(dict).unwrap();
    }
    let stream_tb = output.stream(0).unwrap().time_base();

    let default_pkt_dur = {
        use ffmpeg::Rescale as _;
        1_i64
            .rescale(
                ffmpeg::Rational(rate.1, rate.0),
                ffmpeg::Rational(enc_tb.0, enc_tb.1),
            )
            .max(1)
    };
    let drain = |encoder: &mut ffmpeg::encoder::video::Encoder,
                 output: &mut ffmpeg::format::context::Output| {
        loop {
            let mut packet = ffmpeg::Packet::empty();
            match encoder.receive_packet(&mut packet) {
                Ok(()) => {
                    packet.set_stream(0);
                    // Give the final sample a defined end when the encoder leaves
                    // duration unset; otherwise FFmpeg 9's movenc writes an elst
                    // duration ending at the last frame's PTS and drops it on read.
                    if packet.duration() <= 0 {
                        packet.set_duration(default_pkt_dur);
                    }
                    packet.rescale_ts(enc_tb, stream_tb);
                    packet.write_interleaved(output).unwrap();
                }
                Err(ffmpeg::Error::Eof) => break,
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
                Err(error) => panic!("encode: {error}"),
            }
        }
    };

    let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, w, h);
    let stride = frame.stride(0);
    for i in 0..frames {
        let mut y_packed = vec![0u8; (w * h) as usize];
        encode_frame_index(&mut y_packed, w as usize, h as usize, index_offset + i);
        for row in 0..h as usize {
            frame.data_mut(0)[row * stride..row * stride + w as usize]
                .copy_from_slice(&y_packed[row * w as usize..(row + 1) * w as usize]);
        }
        frame.data_mut(1).fill(128);
        frame.data_mut(2).fill(128);
        let pts = pts_for(i);
        let dur = if i + 1 < frames {
            (pts_for(i + 1) - pts).max(1)
        } else if i > 0 {
            (pts - pts_for(i - 1)).max(1)
        } else {
            default_pkt_dur
        };
        frame.set_pts(Some(pts));
        // SAFETY: `frame` owns a live AVFrame.
        unsafe {
            (*frame.as_mut_ptr()).duration = dur;
        }
        encoder.send_frame(&frame).unwrap();
        drain(&mut encoder, &mut output);
    }
    encoder.send_eof().unwrap();
    drain(&mut encoder, &mut output);
    output.write_trailer().unwrap();
}

#[test]
fn unvisited_forward_seek_uses_keyframe_seek_instead_of_linear_decode() {
    let dir = tempfile::tempdir().unwrap();
    let mp4 = dir.path().join("cfr.mp4");
    let mkv = dir.path().join("cfr.mkv");
    let opts = [
        ("preset", "ultrafast"),
        ("crf", "14"),
        ("x264-params", "scenecut=0:bframes=0"),
    ];
    for path in [&mp4, &mkv] {
        write_indexed_fixture(
            path,
            "libx264",
            420,
            30,
            0,
            &opts,
            (1, 30),
            (30, 1),
            |i| i as i64,
            0,
        );
    }

    for path in [&mp4, &mkv] {
        let mut source =
            FileSource::open_host(&[FileInput::single(path.clone())], FrameSync::ZERO, true)
                .unwrap();
        // Unvisited forward seek on a freshly opened file (never decoded frame 0).
        source.seek(375).unwrap();
        let frame = source.next_frame().unwrap().expect("missing frame 375");
        assert_eq!(decode_frame_index(&frame, 0), 375, "{}", path.display());
        let (decoded, fallbacks) = source.inputs.take_seek_stats();
        assert_eq!(fallbacks, 0, "{}: expected zero fallbacks", path.display());
        assert!(
            decoded <= 60,
            "{}: unvisited forward seek decoded {decoded} frames (expected keyframe seek, not linear from 0)",
            path.display()
        );

        // Backward seek to an unvisited earlier GOP.
        source.seek(45).unwrap();
        let frame = source.next_frame().unwrap().expect("missing frame 45");
        assert_eq!(decode_frame_index(&frame, 0), 45, "{}", path.display());
        let (decoded, fallbacks) = source.inputs.take_seek_stats();
        assert_eq!(fallbacks, 0, "{}", path.display());
        assert!(
            decoded <= 60,
            "{}: backward seek decoded {decoded} frames",
            path.display()
        );

        // Long forward seek (> 10s threshold) triggers keyframe seek as well.
        source.seek(395).unwrap();
        let frame = source.next_frame().unwrap().expect("missing frame 395");
        assert_eq!(decode_frame_index(&frame, 0), 395, "{}", path.display());
        let (decoded, fallbacks) = source.inputs.take_seek_stats();
        assert_eq!(fallbacks, 0, "{}", path.display());
        assert!(
            decoded <= 60,
            "{}: >10s forward seek decoded {decoded} frames",
            path.display()
        );
    }
}

#[test]
fn vfr_jittered_and_nonzero_start_time_fast_seek_forward_and_backward() {
    let dir = tempfile::tempdir().unwrap();
    let opts = [
        ("preset", "ultrafast"),
        ("crf", "14"),
        ("x264-params", "scenecut=0:bframes=0"),
    ];

    // 1. VFR smartphone-style jittered PTS (1/90000 timebase, ±4ms per-frame jitter).
    let vfr_mp4 = dir.path().join("vfr_jitter.mp4");
    let vfr_mkv = dir.path().join("vfr_jitter.mkv");
    let jitter_pts = |i: usize| -> i64 {
        let jitter = match i % 5 {
            0 => 0,
            1 => 360,
            2 => -270,
            3 => 180,
            _ => -330,
        };
        (i as i64) * 3000 + if i == 0 { 0 } else { jitter }
    };
    write_indexed_fixture(
        &vfr_mp4,
        "libx264",
        420,
        30,
        0,
        &opts,
        (1, 90_000),
        (30, 1),
        jitter_pts,
        0,
    );
    write_indexed_fixture(
        &vfr_mkv,
        "libx264",
        420,
        30,
        0,
        &opts,
        (1, 90_000),
        (30, 1),
        jitter_pts,
        0,
    );

    // 2. Non-zero start_time (5.0s = 450_000 ticks at 1/90000).
    let nonzero_mp4 = dir.path().join("nonzero_start.mp4");
    let nonzero_mkv = dir.path().join("nonzero_start.mkv");
    let offset_pts = |i: usize| -> i64 { 450_000 + (i as i64) * 3000 };
    write_indexed_fixture(
        &nonzero_mp4,
        "libx264",
        420,
        30,
        0,
        &opts,
        (1, 90_000),
        (30, 1),
        offset_pts,
        0,
    );
    write_indexed_fixture(
        &nonzero_mkv,
        "libx264",
        420,
        30,
        0,
        &opts,
        (1, 90_000),
        (30, 1),
        offset_pts,
        0,
    );

    for path in [&vfr_mp4, &vfr_mkv, &nonzero_mp4, &nonzero_mkv] {
        let mut source =
            FileSource::open_host(&[FileInput::single(path.clone())], FrameSync::ZERO, true)
                .unwrap();
        for target in [375u64, 45, 395, 135] {
            source.seek(target).unwrap();
            let frame = source.next_frame().unwrap().expect("missing target frame");
            assert_eq!(
                decode_frame_index(&frame, 0),
                target as usize,
                "{} at target {target}",
                path.display()
            );
            let (decoded, fallbacks) = source.inputs.take_seek_stats();
            assert_eq!(
                fallbacks,
                0,
                "{} at target {target}: unexpected sequential fallback",
                path.display()
            );
            assert!(
                decoded <= 70,
                "{} at target {target}: decoded {decoded} frames (expected keyframe seek)",
                path.display()
            );
        }
    }
}

#[test]
fn unvisited_chained_segment_seek_jumps_directly_into_later_segment() {
    let dir = tempfile::tempdir().unwrap();
    let opts = [
        ("preset", "ultrafast"),
        ("crf", "14"),
        ("x264-params", "scenecut=0:bframes=0"),
    ];
    let mut segs = Vec::new();
    for seg in 0..3 {
        let path = dir.path().join(format!("seg{seg}.mp4"));
        write_indexed_fixture(
            &path,
            "libx264",
            120,
            30,
            0,
            &opts,
            (1, 30),
            (30, 1),
            |i| i as i64,
            seg * 120,
        );
        segs.push(path);
    }
    let chain = FileInput::from_segments(segs).unwrap();
    let mut source =
        FileSource::open_host(&[chain.clone(), chain], FrameSync::with_offset(5), true).unwrap();

    // Unvisited seek directly into segment 2 (cam0 frame 310 -> seg2 local 70;
    // cam1 frame 315 -> seg2 local 75).
    source.seek(310).unwrap();
    let frame = source.next_frame().unwrap().expect("missing chained frame");
    assert_eq!(decode_frame_index(&frame, 0), 310);
    assert_eq!(decode_frame_index(&frame, 1), 315);
    let (decoded, fallbacks) = source.inputs.take_seek_stats();
    assert_eq!(fallbacks, 0);
    assert!(
        decoded <= 120,
        "unvisited chained seek decoded {decoded} frames across 2 cameras (expected direct segment 2 jump, not 625+)"
    );
}

#[test]
fn open_gop_h264_and_hevc_seek_matches_every_frame_ordinal() {
    let dir = tempfile::tempdir().unwrap();
    let h264 = dir.path().join("open_gop_h264.mp4");
    let hevc = dir.path().join("open_gop_hevc.mp4");

    write_indexed_fixture(
        &h264,
        "libx264",
        48,
        12,
        3,
        &[
            ("crf", "10"),
            ("x264-params", "b-adapt=0:scenecut=0:open-gop=1"),
        ],
        (1001, 30_000),
        (30_000, 1001),
        |i| i as i64,
        0,
    );
    write_indexed_fixture(
        &hevc,
        "libx265",
        48,
        12,
        3,
        &[("crf", "12"), ("x265-params", "log-level=error:open-gop=1")],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );

    for path in [&h264, &hevc] {
        // Verify Tier 1 indexed seeking is active (no elst-discarded frames).
        assert_eq!(
            VideoDecoder::open_software(path)
                .unwrap()
                .full_frame_index_count(),
            Some(48),
            "{}: expected full 48-frame index",
            path.display()
        );
        // Test every frame around keyframe/RASL boundaries via fresh unvisited seeks
        // in strictly decreasing order so short_forward never hides a seek bug.
        let targets = [47u64, 37, 36, 35, 34, 25, 24, 23, 22, 13, 12, 11, 10, 1, 0];
        let mut source =
            FileSource::open_host(&[FileInput::single(path.clone())], FrameSync::ZERO, true)
                .unwrap();
        for target in targets {
            source.seek(target).unwrap();
            let frame = source.next_frame().unwrap().unwrap_or_else(|| {
                panic!(
                    "missing open-GOP frame: {} at target {target}",
                    path.display()
                )
            });
            assert_eq!(
                decode_frame_index(&frame, 0),
                target as usize,
                "{} at target {target}",
                path.display()
            );
            let (_decoded, fallbacks) = source.inputs.take_seek_stats();
            assert_eq!(
                fallbacks,
                0,
                "{} at target {target}: unexpected sequential fallback",
                path.display()
            );
        }
    }
}

#[test]
fn direct_chained_seek_rejects_mismatched_segment_dimensions_and_recovers() {
    let dir = tempfile::tempdir().unwrap();
    let seg0 = dir.path().join("seg0_64.mp4");
    let seg1 = dir.path().join("seg1_128.mp4");
    let opts = [
        ("preset", "ultrafast"),
        ("crf", "14"),
        ("x264-params", "scenecut=0:bframes=0"),
    ];
    write_indexed_fixture(
        &seg0,
        "libx264",
        30,
        15,
        0,
        &opts,
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    // Write a 128x96 second segment.
    {
        let config = crate::ffmpeg::encoder::EncoderConfig {
            encoder_name: Some("libx264".into()),
            gop_size: Some(15),
            ..Default::default()
        };
        let mut encoder = crate::ffmpeg::encoder::VideoEncoder::new(
            &seg1,
            128,
            96,
            ffmpeg_next::Rational(30, 1),
            &config,
        )
        .unwrap();
        let pixels = vec![128u8; 128 * 96 * 3 / 2];
        for _ in 0..30 {
            encoder.write_nv12_frame(&pixels, None).unwrap();
        }
        encoder.finish().unwrap();
    }

    let chain = FileInput::from_segments(vec![seg0, seg1]).unwrap();
    let mut source = FileSource::open_host(&[chain], FrameSync::ZERO, true).unwrap();
    for bad_target in [40u64, 60] {
        source.seek(bad_target).unwrap();
        let err = source
            .next_frame()
            .err()
            .expect("dimension change must fail");
        assert!(
            err.to_string().contains("decoded dimensions changed"),
            "{err}"
        );
        assert!(!source.is_exhausted());
    }
    source.seek(0).unwrap();
    assert!(source.next_frame().unwrap().is_some());
}

#[test]
fn open_gop_h264_and_hevc_mkv_seek_matches_every_frame_ordinal() {
    let dir = tempfile::tempdir().unwrap();
    let h264 = dir.path().join("open_gop_h264.mkv");
    let hevc = dir.path().join("open_gop_hevc.mkv");

    write_indexed_fixture(
        &h264,
        "libx264",
        48,
        12,
        3,
        &[
            ("crf", "10"),
            ("x264-params", "b-adapt=0:scenecut=0:open-gop=1"),
        ],
        (1001, 30_000),
        (30_000, 1001),
        |i| i as i64,
        0,
    );
    write_indexed_fixture(
        &hevc,
        "libx265",
        48,
        12,
        3,
        &[("crf", "12"), ("x265-params", "log-level=error:open-gop=1")],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );

    for path in [&h264, &hevc] {
        let targets = [47u64, 37, 36, 35, 34, 25, 24, 23, 22, 13, 12, 11, 10, 1, 0];
        let mut source =
            FileSource::open_host(&[FileInput::single(path.clone())], FrameSync::ZERO, true)
                .unwrap();
        for target in targets {
            source.seek(target).unwrap();
            let frame = source
                .next_frame()
                .unwrap()
                .expect("missing open-GOP MKV frame");
            assert_eq!(
                decode_frame_index(&frame, 0),
                target as usize,
                "{} at target {target}",
                path.display()
            );
        }
    }
}

#[test]
fn chained_non_indexed_mkv_learns_segment_boundaries_and_preserves_exact_ordinals() {
    let dir = tempfile::tempdir().unwrap();
    let seg0 = dir.path().join("seg0.mkv");
    let seg1 = dir.path().join("seg1.mkv");
    let opts = [
        ("preset", "ultrafast"),
        ("crf", "14"),
        ("x264-params", "scenecut=0:bframes=0"),
    ];
    write_indexed_fixture(
        &seg0,
        "libx264",
        90,
        30,
        0,
        &opts,
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    write_indexed_fixture(
        &seg1,
        "libx264",
        90,
        30,
        0,
        &opts,
        (1, 30),
        (30, 1),
        |i| i as i64,
        90,
    );

    let chain = FileInput::from_segments(vec![seg0, seg1]).unwrap();
    let mut source = FileSource::open_host(&[chain], FrameSync::ZERO, true).unwrap();

    // First unvisited seek into segment 1 cannot trust estimated MKV segment counts,
    // so it walks sequentially and records segment 0's exact observed boundary.
    source.seek(140).unwrap();
    let frame = source.next_frame().unwrap().expect("missing seg1 frame");
    assert_eq!(decode_frame_index(&frame, 0), 140);
    let _ = source.inputs.take_seek_stats();

    // Now that segment 0's exact boundary was observed, a subsequent seek into
    // segment 1 jumps directly into segment 1 without falling back.
    source.seek(165).unwrap();
    let frame = source
        .next_frame()
        .unwrap()
        .expect("missing seg1 frame 165");
    assert_eq!(decode_frame_index(&frame, 0), 165);
    let (decoded, fallbacks) = source.inputs.take_seek_stats();
    assert_eq!(fallbacks, 0);
    assert!(
        decoded <= 40,
        "second seek into observed MKV segment 1 decoded {decoded} frames"
    );
}

#[test]
fn fragmented_mp4_chain_does_not_misjump_on_partial_moov_nb_frames() {
    let dir = tempfile::tempdir().unwrap();
    let enc_opts = [
        ("preset", "ultrafast"),
        ("crf", "14"),
        ("x264-params", "scenecut=0:bframes=0"),
    ];
    for (tag, movflags) in [
        ("frag", "frag_keyframe+default_base_moof"),
        ("sidx", "frag_keyframe+default_base_moof+global_sidx"),
    ] {
        let seg0 = dir.path().join(format!("{tag}0.mp4"));
        let seg1 = dir.path().join(format!("{tag}1.mp4"));
        let mux_opts = [("movflags", movflags)];
        write_indexed_fixture_with_muxer_opts(
            &seg0,
            "libx264",
            90,
            30,
            0,
            &enc_opts,
            &mux_opts,
            (1, 30),
            (30, 1),
            |i| i as i64,
            0,
        );
        write_indexed_fixture_with_muxer_opts(
            &seg1,
            "libx264",
            90,
            30,
            0,
            &enc_opts,
            &mux_opts,
            (1, 30),
            (30, 1),
            |i| i as i64,
            90,
        );

        // Fragmented MP4 must not be misclassified as an exact full-file index when
        // `moov`/`sidx` only covers the first fragment.
        let dec = VideoDecoder::open_software(&seg0).unwrap();
        assert!(
            dec.full_frame_index_count().is_none(),
            "{tag}: fragmented MP4 with partial moov/sidx index must not report exact index count"
        );
        drop(dec);

        // Single-file seek past the first fragment must not hit premature EOF.
        let mut single =
            FileSource::open_host(&[FileInput::single(seg0.clone())], FrameSync::ZERO, true)
                .unwrap();
        single.seek(45).unwrap();
        let frame = single
            .next_frame()
            .unwrap()
            .expect("missing single fMP4 frame 45");
        assert_eq!(decode_frame_index(&frame, 0), 45, "{tag} single");

        // Chained seek: frame 45 is still in seg0 (actual length 90); partial
        // `nb_frames` (30) must not mis-jump into seg1.
        let chain = FileInput::from_segments(vec![seg0, seg1]).unwrap();
        let mut source = FileSource::open_host(&[chain], FrameSync::ZERO, true).unwrap();

        source.seek(45).unwrap();
        let frame = source
            .next_frame()
            .unwrap()
            .expect("missing fMP4 chain frame 45");
        assert_eq!(decode_frame_index(&frame, 0), 45, "{tag} chain 45");

        // Frame 135 is in seg1 (local frame 45).
        source.seek(135).unwrap();
        let frame = source
            .next_frame()
            .unwrap()
            .expect("missing fMP4 chain frame 135");
        assert_eq!(decode_frame_index(&frame, 0), 135, "{tag} chain 135");
    }
}

#[test]
fn stereo_drift_slip_drops_repeats_and_seeks_consistently() {
    let dir = tempfile::tempdir().unwrap();
    let opts = [
        ("preset", "ultrafast"),
        ("crf", "14"),
        ("x264-params", "scenecut=0:bframes=0"),
    ];
    let left = dir.path().join("left.mp4");
    let right = dir.path().join("right.mp4");
    const TOTAL: usize = 160;
    write_indexed_fixture(
        &left,
        "libx264",
        TOTAL,
        30,
        0,
        &opts,
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    write_indexed_fixture(
        &right,
        "libx264",
        TOTAL,
        30,
        0,
        &opts,
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    let inputs = [FileInput::single(left), FileInput::single(right)];

    // Positive drift (+10,000 ppm -> drops cam 1 at n=50, 150) and negative drift
    // (-10,000 ppm -> repeats cam 1 at n=50, 150), with nonzero initial offsets.
    for (offset, drift_ppm) in [(3_i64, 10_000.0_f64), (-4_i64, -10_000.0_f64)] {
        let sync = FrameSync::new(offset, drift_ppm).unwrap();
        let expected_total = sync.aligned_frame_count(TOTAL as u64, TOTAL as u64);
        let mut source = FileSource::open_host(&inputs, sync, true).unwrap();
        assert_eq!(source.total_frames(), Some(expected_total));

        // 1. Full sequential drain verifies every frame pair and exact slip points.
        let mut pairs = Vec::new();
        while let Some(frame) = source.next_frame().unwrap() {
            pairs.push((
                decode_frame_index(&frame, 0) as u64,
                decode_frame_index(&frame, 1) as u64,
            ));
        }
        assert_eq!(pairs.len() as u64, expected_total);
        for (n, &(l, r)) in pairs.iter().enumerate() {
            let n = n as u64;
            assert_eq!(
                l,
                sync.camera_frame(2, 0, n).unwrap(),
                "drift={drift_ppm} n={n}"
            );
            assert_eq!(
                r,
                sync.camera_frame(2, 1, n).unwrap(),
                "drift={drift_ppm} n={n}"
            );
        }
        // Explicitly check the slip transition around n = 50.
        let slip_delta = pairs[50].1 - pairs[49].1;
        assert_eq!(
            slip_delta,
            if drift_ppm > 0.0 { 2 } else { 0 },
            "drift={drift_ppm}: expected slip at n=50"
        );

        // 2. Fast seek before, directly on, and after slip boundaries + backward & short-forward seek.
        for target in [49_u64, 50, 51, 149, 150, 48, 50] {
            if target >= expected_total {
                continue;
            }
            source.seek(target).unwrap();
            for step in 0..3_u64 {
                let n = target + step;
                if n >= expected_total {
                    break;
                }
                let frame = source.next_frame().unwrap().unwrap_or_else(|| {
                    panic!("missing frame at drift={drift_ppm} target={target} step={step}")
                });
                assert_eq!(
                    (
                        decode_frame_index(&frame, 0) as u64,
                        decode_frame_index(&frame, 1) as u64
                    ),
                    pairs[n as usize],
                    "fast seek mismatch at drift={drift_ppm} target={target} n={n}"
                );
            }
        }

        // 3. Non-seekable sequential seek landing directly on slip frame n=50.
        source.inputs.set_seekable(1, false);
        source.seek(50).unwrap();
        for step in 0..3_u64 {
            let n = 50 + step;
            let frame = source.next_frame().unwrap().expect("non-seekable frame");
            assert_eq!(
                (
                    decode_frame_index(&frame, 0) as u64,
                    decode_frame_index(&frame, 1) as u64
                ),
                pairs[n as usize],
                "non-seekable seek mismatch at drift={drift_ppm} n={n}"
            );
        }
    }
}
