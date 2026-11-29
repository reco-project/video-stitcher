//! Source terminal-state and polling tests.

use super::*;

#[test]
fn segment_counts_form_the_same_total_and_keep_unknowns_unknown() {
    let counts = vec![Some(vec![10, 30, 20]), Some(vec![40, 30])];
    assert_eq!(frame_set_count(&counts, 0), Some(60));
    assert_eq!(frame_set_count(&counts, 20), Some(50));
    assert_eq!(frame_set_count(&counts, -20), Some(40));
    assert_eq!(frame_set_count(&[Some(vec![10]), None], 0), None);
    assert_eq!(frame_set_count(&[Some(vec![u64::MAX, 1])], 0), None);
    assert_eq!(frame_set_count(&[], 0), None);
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
        0,
        Probe {
            info: SourceInfo {
                camera_sizes: vec![(2, 2); 2],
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
            counts: vec![],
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

    let inputs = [InputPath::Single(left), InputPath::Single(right)];
    // Positive sync offset discards 2 leading frames from camera 1.
    let mut source = FileSource::open_host(&inputs, 2, true).unwrap();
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
                let header = b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\nAccept-Ranges: none\r\nConnection: close\r\n\r\n";
                if stream.write_all(header).is_ok() {
                    let chunk = format!("{:x}\r\n", data.len());
                    if stream.write_all(chunk.as_bytes()).is_ok() && stream.write_all(&data).is_ok()
                    {
                        let _ = stream.write_all(b"\r\n0\r\n\r\n");
                    }
                }
                let _ = stream.flush();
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
        &[InputPath::Single(url)],
        0,
        Backend::Host {
            software_decode: true,
        },
        &[true],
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
