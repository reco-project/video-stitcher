//! Deterministic reproduction and regression tests for non-seekable / GVFS
//! (`ESPIPE` / "Illegal seek") inputs across `VideoDecoder` and `calibration_io`.

#![cfg(feature = "ffmpeg")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::thread::JoinHandle;

use reco_core::sink::{OutputFrame, OutputSink, PixelFormat};
use reco_io::adapters::FfmpegFileEncoder;
use reco_io::ffmpeg::calibration_io::{self, CalibrationIoError};
use reco_io::ffmpeg::decoder::VideoDecoder;
use reco_io::ffmpeg::encoder::EncoderConfig;
use reco_io::output::Container;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 256;
const FPS: (i32, i32) = (30, 1);

fn expected_luma(index: usize) -> u8 {
    24 + (index as u8) * 10
}

fn center_luma(y: &[u8]) -> u8 {
    y[128 * WIDTH as usize + 128]
}

/// Write a Matroska clip larger than FFmpeg's 32 KiB `AVIOContext` read buffer
/// and with multiple keyframes, so seeking across the stream cannot be served
/// from FFmpeg's internal buffer and must invoke underlying I/O seek.
fn write_numbered_mkv(path: &Path, frames: usize, offset: usize) {
    let config = EncoderConfig {
        encoder_name: Some("ffv1".into()),
        container: Container::Mkv,
        gop_size: Some(1),
        ..Default::default()
    };
    let mut encoder = FfmpegFileEncoder::new(path, WIDTH, HEIGHT, FPS, &config).unwrap();
    let y_len = (WIDTH * HEIGHT) as usize;
    let mut pixels = vec![128u8; y_len * 3 / 2];
    for index in 0..frames {
        // High-entropy noise keeps FFV1 frames well above 16 KiB each, while
        // the center 32x32 patch encodes the exact frame index.
        let base = expected_luma(offset + index);
        let mut rng = ((offset + index) as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for byte in &mut pixels[..y_len] {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *byte = ((rng >> 56) as u8).clamp(16, 235);
        }
        for row in 112..144 {
            let start = row * WIDTH as usize + 112;
            pixels[start..start + 32].fill(base);
        }
        encoder
            .consume(OutputFrame {
                data: &pixels,
                width: WIDTH,
                height: HEIGHT,
                format: PixelFormat::Nv12,
                pts_us: None,
            })
            .unwrap();
    }
    encoder.finish().unwrap();
}

fn write_numbered_fmp4(path: &Path, frames: usize) {
    let config = EncoderConfig {
        encoder_name: Some("libx264".into()),
        container: Container::Mp4Fragmented,
        gop_size: Some(2),
        ..Default::default()
    };
    let mut encoder = FfmpegFileEncoder::new(path, WIDTH, HEIGHT, FPS, &config).unwrap();
    let y_len = (WIDTH * HEIGHT) as usize;
    let mut pixels = vec![128u8; y_len * 3 / 2];
    for index in 0..frames {
        let base = expected_luma(index);
        let mut rng = (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for byte in &mut pixels[..y_len] {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *byte = ((rng >> 56) as u8).clamp(16, 235);
        }
        for row in 112..144 {
            let start = row * WIDTH as usize + 112;
            pixels[start..start + 32].fill(base);
        }
        encoder
            .consume(OutputFrame {
                data: &pixels,
                width: WIDTH,
                height: HEIGHT,
                format: PixelFormat::Nv12,
                pts_us: None,
            })
            .unwrap();
    }
    encoder.finish().unwrap();
}

/// Local non-seekable HTTP stream server (`200 OK` with `Accept-Ranges: none`,
/// ignoring byte-range requests) so FFmpeg opens the stream with
/// `AVIOContext.seekable == 0` while each reopen receives a clean, isolated
/// stream starting at byte 0.
struct NonSeekableHttpStream {
    addr: SocketAddr,
    url: PathBuf,
    opens: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    server: Option<JoinHandle<()>>,
}

impl NonSeekableHttpStream {
    fn new(name: &str, payload: Vec<u8>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
        let addr = listener.local_addr().unwrap();
        let url = PathBuf::from(format!("http://{addr}/{name}"));
        let opens = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let thread_opens = Arc::clone(&opens);
        let thread_stop = Arc::clone(&stop);

        let server = std::thread::spawn(move || {
            let mut handlers = Vec::new();
            let payload = Arc::new(payload);
            while let Ok((mut stream, _)) = listener.accept() {
                if thread_stop.load(Ordering::Acquire) {
                    break;
                }
                thread_opens.fetch_add(1, Ordering::AcqRel);
                let data = Arc::clone(&payload);
                handlers.push(std::thread::spawn(move || {
                    let mut req_buf = [0u8; 4096];
                    let _ = stream.read(&mut req_buf);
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

        Self {
            addr,
            url,
            opens,
            stop,
            server: Some(server),
        }
    }

    fn path(&self) -> &Path {
        &self.url
    }

    fn open_count(&self) -> usize {
        self.opens.load(Ordering::Acquire)
    }
}

impl Drop for NonSeekableHttpStream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(self.addr);
        if let Some(server) = self.server.take() {
            let _ = server.join();
        }
    }
}

#[test]
fn non_seekable_http_video_decoder_seek_forward_and_backward() {
    let dir = tempfile::tempdir().unwrap();
    let backing = dir.path().join("source.mkv");
    write_numbered_mkv(&backing, 12, 0);
    let payload = std::fs::read(&backing).unwrap();
    assert!(
        payload.len() > 256 * 1024,
        "fixture must exceed AVIO buffer size, got {} bytes",
        payload.len()
    );
    let stream = NonSeekableHttpStream::new("stream.mkv", payload);

    let mut decoder = VideoDecoder::open_software(stream.path()).unwrap();
    assert!(!decoder.is_seekable(), "stream should report non-seekable");
    assert_eq!(stream.open_count(), 1);

    // Decode past the AVIO buffer, then seek backward to 0.
    for _ in 0..6 {
        assert!(decoder.next_frame().unwrap().is_some());
    }
    decoder.seek_to_secs(0.0).unwrap();
    let frame = decoder.next_frame().unwrap().expect("missing frame 0");
    assert!(
        center_luma(&frame.y).abs_diff(expected_luma(0)) <= 2,
        "got {}, expected {}",
        center_luma(&frame.y),
        expected_luma(0)
    );
    assert_eq!(stream.open_count(), 2, "backward seek should reopen once");

    // Forward seek from frame 0 stays on the active stream without reopening.
    decoder.seek_to_secs(5.0 / 30.0).unwrap();
    let frame = decoder.next_frame().unwrap().expect("missing frame 5");
    assert!(
        center_luma(&frame.y).abs_diff(expected_luma(5)) <= 2,
        "got {}, expected {}",
        center_luma(&frame.y),
        expected_luma(5)
    );
    assert_eq!(stream.open_count(), 2, "forward seek should not reopen");

    // Further forward seek still stays on the active stream.
    decoder.seek_to_secs(9.0 / 30.0).unwrap();
    let frame = decoder.next_frame().unwrap().expect("missing frame 9");
    assert!(
        center_luma(&frame.y).abs_diff(expected_luma(9)) <= 2,
        "got {}, expected {}",
        center_luma(&frame.y),
        expected_luma(9)
    );
    assert_eq!(
        stream.open_count(),
        2,
        "second forward seek should not reopen"
    );

    // Backward seek reopens from start and advances sequentially to target.
    decoder.seek_to_secs(2.0 / 30.0).unwrap();
    let frame = decoder.next_frame().unwrap().expect("missing frame 2");
    assert!(
        center_luma(&frame.y).abs_diff(expected_luma(2)) <= 2,
        "got {}, expected {}",
        center_luma(&frame.y),
        expected_luma(2)
    );
    assert_eq!(stream.open_count(), 3, "backward seek should reopen once");
}

#[test]
fn non_seekable_http_fmp4_recovers_from_illegal_seek() {
    let dir = tempfile::tempdir().unwrap();
    let backing = dir.path().join("source.mp4");
    write_numbered_fmp4(&backing, 12);
    let payload = std::fs::read(&backing).unwrap();
    let stream = NonSeekableHttpStream::new("stream.mp4", payload);

    let mut decoder = VideoDecoder::open_software(stream.path()).unwrap();
    assert!(!decoder.is_seekable());
    for _ in 0..6 {
        assert!(decoder.next_frame().unwrap().is_some());
    }
    decoder.seek_to_secs(2.0 / 30.0).unwrap();
    let frame = decoder.next_frame().unwrap().expect("missing frame 2");
    assert!(
        center_luma(&frame.y).abs_diff(expected_luma(2)) <= 2,
        "got {}, expected {}",
        center_luma(&frame.y),
        expected_luma(2)
    );
    assert_eq!(stream.open_count(), 2);
}

#[test]
fn non_seekable_http_chained_decoder_seeks_across_segments() {
    let dir = tempfile::tempdir().unwrap();
    let seg0_path = dir.path().join("seg0.mkv");
    let seg1_path = dir.path().join("seg1.mkv");
    write_numbered_mkv(&seg0_path, 6, 0);
    write_numbered_mkv(&seg1_path, 6, 6);
    let seg0 = NonSeekableHttpStream::new("seg0.mkv", std::fs::read(&seg0_path).unwrap());
    let seg1 = NonSeekableHttpStream::new("seg1.mkv", std::fs::read(&seg1_path).unwrap());

    let paths = vec![seg0.path().to_path_buf(), seg1.path().to_path_buf()];
    let mut decoder = VideoDecoder::open_chained(&paths).unwrap();
    assert!(!decoder.is_seekable());

    // Forward seek into segment 1.
    decoder.seek_to_secs(8.0 / 30.0).unwrap();
    let frame = decoder.next_frame().unwrap().expect("missing frame 8");
    assert!(
        center_luma(&frame.y).abs_diff(expected_luma(8)) <= 2,
        "got {}, expected {}",
        center_luma(&frame.y),
        expected_luma(8)
    );

    // Backward seek into segment 0.
    decoder.seek_to_secs(2.0 / 30.0).unwrap();
    let frame = decoder.next_frame().unwrap().expect("missing frame 2");
    assert!(
        center_luma(&frame.y).abs_diff(expected_luma(2)) <= 2,
        "got {}, expected {}",
        center_luma(&frame.y),
        expected_luma(2)
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod fifo_tests {
    use super::*;
    use std::os::unix::fs::OpenOptionsExt;
    use std::process::Command;
    use std::time::Duration;

    #[cfg(target_os = "linux")]
    const O_NONBLOCK: i32 = 0o4000;
    #[cfg(target_os = "macos")]
    const O_NONBLOCK: i32 = 0x0004;

    /// Single-session Unix FIFO feeding a real container payload over FFmpeg's
    /// `file` protocol so the kernel returns `ESPIPE` on `lseek` and FFmpeg
    /// sets `AVIOContext.seekable == 0`.
    struct OneShotFifo {
        path: PathBuf,
        opens: Arc<AtomicUsize>,
        done: Arc<AtomicBool>,
        feeder: Option<JoinHandle<()>>,
    }

    impl OneShotFifo {
        fn new(path: PathBuf, payload: Vec<u8>) -> Self {
            let status = Command::new("mkfifo")
                .arg(&path)
                .status()
                .expect("mkfifo should be available on Unix");
            assert!(status.success(), "mkfifo failed with {status}");

            let opens = Arc::new(AtomicUsize::new(0));
            let done = Arc::new(AtomicBool::new(false));
            let thread_path = path.clone();
            let thread_opens = Arc::clone(&opens);
            let thread_done = Arc::clone(&done);

            let feeder = std::thread::spawn(move || {
                if let Ok(mut writer) = std::fs::OpenOptions::new().write(true).open(&thread_path) {
                    thread_opens.fetch_add(1, Ordering::AcqRel);
                    let _ = writer.write_all(&payload);
                }
                thread_done.store(true, Ordering::Release);
            });

            Self {
                path,
                opens,
                done,
                feeder: Some(feeder),
            }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn open_count(&self) -> usize {
            self.opens.load(Ordering::Acquire)
        }
    }

    impl Drop for OneShotFifo {
        fn drop(&mut self) {
            while !self.done.load(Ordering::Acquire) {
                let _ = std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(O_NONBLOCK)
                    .open(&self.path);
                std::thread::sleep(Duration::from_millis(1));
            }
            if let Some(feeder) = self.feeder.take() {
                let _ = feeder.join();
            }
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn non_seekable_fifo_video_decoder_forward_seeks_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let backing = dir.path().join("source.mkv");
        write_numbered_mkv(&backing, 12, 0);
        let payload = std::fs::read(&backing).unwrap();
        let fifo = OneShotFifo::new(dir.path().join("stream.mkv"), payload);

        let mut decoder = VideoDecoder::open_software(fifo.path()).unwrap();
        assert!(!decoder.is_seekable(), "FIFO must be detected non-seekable");

        decoder.seek_to_secs(4.0 / 30.0).unwrap();
        let frame = decoder.next_frame().unwrap().expect("missing frame 4");
        assert!(center_luma(&frame.y).abs_diff(expected_luma(4)) <= 2);

        decoder.seek_to_secs(9.0 / 30.0).unwrap();
        let frame = decoder.next_frame().unwrap().expect("missing frame 9");
        assert!(center_luma(&frame.y).abs_diff(expected_luma(9)) <= 2);
        assert_eq!(fifo.open_count(), 1);
    }

    #[test]
    fn non_seekable_fifo_calibration_extract_frames_succeeds_in_single_pass() {
        let dir = tempfile::tempdir().unwrap();
        let backing = dir.path().join("source.mkv");
        write_numbered_mkv(&backing, 12, 0);
        let payload = std::fs::read(&backing).unwrap();
        let fifo = OneShotFifo::new(dir.path().join("cal.mkv"), payload);

        // Unsorted with duplicates, matching the calibration contract.
        let indices = [7, 0, 3, 7, 2];
        let frames = calibration_io::extract_frames(fifo.path(), &indices).unwrap();
        assert_eq!(frames.len(), indices.len());
        for (frame, &index) in frames.iter().zip(&indices) {
            assert!(
                center_luma(&frame.y).abs_diff(expected_luma(index as usize)) <= 2,
                "index {index}: got {}, expected {}",
                center_luma(&frame.y),
                expected_luma(index as usize)
            );
        }
        assert_eq!(
            fifo.open_count(),
            1,
            "non-seekable calibration extraction should complete in one pass"
        );
    }

    #[test]
    fn non_seekable_fifo_calibration_extract_frames_reports_missing_index() {
        let dir = tempfile::tempdir().unwrap();
        let backing = dir.path().join("source.mkv");
        write_numbered_mkv(&backing, 6, 0);
        let payload = std::fs::read(&backing).unwrap();
        let fifo = OneShotFifo::new(dir.path().join("cal_missing.mkv"), payload);

        let err = calibration_io::extract_frames(fifo.path(), &[1, 99]).unwrap_err();
        assert!(
            matches!(err, CalibrationIoError::FrameUnavailable(99)),
            "expected FrameUnavailable(99), got {err:?}"
        );
        assert_eq!(fifo.open_count(), 1);
    }

    fn write_av_mkv(path: &Path, duration_secs: usize) {
        use ffmpeg_next as ffmpeg;

        reco_io::init();
        let mut octx = ffmpeg::format::output(path).unwrap();
        let global_header = octx
            .format()
            .flags()
            .contains(ffmpeg::format::Flags::GLOBAL_HEADER);

        let v_codec = ffmpeg::encoder::find(ffmpeg::codec::Id::MJPEG).expect("MJPEG encoder");
        let mut v_stream = octx.add_stream(v_codec).unwrap();
        let mut v_enc = ffmpeg::codec::context::Context::new_with_codec(v_codec)
            .encoder()
            .video()
            .unwrap();
        v_enc.set_width(64);
        v_enc.set_height(64);
        v_enc.set_format(ffmpeg::format::Pixel::YUVJ420P);
        v_enc.set_time_base((1, 30));
        v_enc.set_frame_rate(Some((30, 1)));
        if global_header {
            v_enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
        }
        let mut v_enc = v_enc.open_as(v_codec).unwrap();
        v_stream.set_parameters(&v_enc);
        let v_idx = v_stream.index();

        let a_codec =
            ffmpeg::encoder::find(ffmpeg::codec::Id::PCM_S16LE).expect("PCM_S16LE encoder");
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

        for i in 0..(duration_secs * 30) {
            let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUVJ420P, 64, 64);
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

        let sr = 16_000usize;
        let chunk = 1600usize;
        let total = duration_secs * sr;
        let mut seed = 13_579_u32;
        let mut sent = 0usize;
        while sent < total {
            let n = chunk.min(total - sent);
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
                apkt.write_interleaved(&mut octx).unwrap();
            }
            sent += n;
        }
        a_enc.send_eof().unwrap();
        let mut apkt = ffmpeg::Packet::empty();
        while a_enc.receive_packet(&mut apkt).is_ok() {
            apkt.set_stream(a_idx);
            apkt.rescale_ts((1, sr as i32), a_tb);
            apkt.write_interleaved(&mut octx).unwrap();
        }

        octx.write_trailer().unwrap();
    }

    #[test]
    fn non_seekable_fifo_calibration_extract_audio_window_succeeds_in_single_pass() {
        let dir = tempfile::tempdir().unwrap();
        let backing = dir.path().join("audio_source.mkv");
        write_av_mkv(&backing, 5);
        let reference = calibration_io::extract_audio_window(&backing, 2.0, 2.0, 16_000).unwrap();
        assert_eq!(reference.samples.len(), 32_000);

        let payload = std::fs::read(&backing).unwrap();
        let fifo = OneShotFifo::new(dir.path().join("audio.mkv"), payload);

        let window = calibration_io::extract_audio_window(fifo.path(), 2.0, 2.0, 16_000).unwrap();
        assert_eq!(window.samples, reference.samples);
        assert!(
            (window.start_secs - reference.start_secs).abs() < 1e-4,
            "start_secs mismatch: got {}, expected {}",
            window.start_secs,
            reference.start_secs
        );
        assert_eq!(
            fifo.open_count(),
            1,
            "non-seekable audio window extraction should complete in one pass without seeking"
        );
    }

    #[test]
    fn non_seekable_fifo_fmp4_calibration_extract_frames_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let backing = dir.path().join("source.mp4");
        write_numbered_fmp4(&backing, 12);
        let payload = std::fs::read(&backing).unwrap();
        let fifo = OneShotFifo::new(dir.path().join("cal.mp4"), payload);

        let indices = [8, 1, 5];
        let frames = calibration_io::extract_frames(fifo.path(), &indices).unwrap();
        assert_eq!(frames.len(), indices.len());
        for (frame, &index) in frames.iter().zip(&indices) {
            assert!(
                center_luma(&frame.y).abs_diff(expected_luma(index as usize)) <= 2,
                "index {index}: got {}, expected {}",
                center_luma(&frame.y),
                expected_luma(index as usize)
            );
        }
        assert_eq!(fifo.open_count(), 1);
    }
}
