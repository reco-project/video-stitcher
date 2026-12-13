//! Deterministic regression tests for non-seekable / GVFS (`ESPIPE`) inputs
//! across `VideoDecoder` and `calibration_io`.

#![cfg(feature = "ffmpeg")]

mod common;

use common::fixtures::{NonSeekableHttpStream, center_luma, expected_luma, write_numbered_clip};
use reco_io::ffmpeg::calibration_io;
use reco_io::ffmpeg::decoder::VideoDecoder;
use reco_io::output::Container;

const W: u32 = 256;
const H: u32 = 256;

#[test]
fn non_seekable_http_mkv_and_fmp4_decoder_and_calibration_single_pass() {
    let dir = tempfile::tempdir().unwrap();
    let mkv = dir.path().join("source.mkv");
    let fmp4 = dir.path().join("source.mp4");
    write_numbered_clip(&mkv, "ffv1", Container::Mkv, W, H, 12, 1, 0, true, None);
    write_numbered_clip(
        &fmp4,
        "libx264",
        Container::Mp4Fragmented,
        W,
        H,
        12,
        2,
        0,
        true,
        None,
    );

    let mkv_bytes = std::fs::read(&mkv).unwrap();
    assert!(
        mkv_bytes.len() > 256 * 1024,
        "fixture must exceed AVIO buffer"
    );

    for (name, data) in [
        ("stream.mkv", mkv_bytes),
        ("stream.mp4", std::fs::read(&fmp4).unwrap()),
    ] {
        let stream = NonSeekableHttpStream::new(name, data);

        // 1. VideoDecoder reports non-seekable, decodes past AVIO buffer, and rejects seek_pts cleanly.
        let mut dec = VideoDecoder::open_software(stream.path()).unwrap();
        assert!(!dec.is_seekable(), "{name} must report non-seekable");
        assert_eq!(stream.open_count(), 1);
        for i in 0..6 {
            let f = dec.next_frame().unwrap().unwrap();
            assert!(
                center_luma(&f.y, W, H).abs_diff(expected_luma(i)) <= 2,
                "{name}@{i}"
            );
        }
        assert!(dec.seek_pts(0).unwrap_err().is_non_seekable());
        assert_eq!(stream.open_count(), 1);
        drop(dec);

        // 2. calibration_io::extract_frames handles unsorted + duplicate indices in one HTTP pass.
        let indices = [9u64, 0, 5, 9, 2];
        let frames = calibration_io::extract_frames(stream.path(), &indices).unwrap();
        assert_eq!(frames.len(), indices.len());
        for (f, &idx) in frames.iter().zip(&indices) {
            assert!(
                center_luma(&f.y, W, H).abs_diff(expected_luma(idx as usize)) <= 2,
                "{name}@{idx}"
            );
        }
        assert_eq!(stream.open_count(), 2);
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod fifo_tests {
    use super::*;
    use common::fixtures::write_av_mkv;
    use reco_io::ffmpeg::calibration_io::CalibrationIoError;
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::thread::JoinHandle;
    use std::time::Duration;

    #[cfg(target_os = "linux")]
    const O_NONBLOCK: i32 = 0o4000;
    #[cfg(target_os = "macos")]
    const O_NONBLOCK: i32 = 0x0004;

    struct OneShotFifo {
        path: PathBuf,
        opens: Arc<AtomicUsize>,
        done: Arc<AtomicBool>,
        feeder: Option<JoinHandle<()>>,
    }

    impl OneShotFifo {
        fn new(path: PathBuf, payload: Vec<u8>) -> Self {
            assert!(
                Command::new("mkfifo")
                    .arg(&path)
                    .status()
                    .unwrap()
                    .success()
            );
            let (opens, done) = (
                Arc::new(AtomicUsize::new(0)),
                Arc::new(AtomicBool::new(false)),
            );
            let (tp, to, td) = (path.clone(), opens.clone(), done.clone());
            let feeder = std::thread::spawn(move || {
                if let Ok(mut w) = std::fs::OpenOptions::new().write(true).open(&tp) {
                    to.fetch_add(1, Ordering::AcqRel);
                    let _ = w.write_all(&payload);
                }
                td.store(true, Ordering::Release);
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
            if let Some(f) = self.feeder.take() {
                let _ = f.join();
            }
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn non_seekable_fifo_decoder_and_calibration_single_pass() {
        let dir = tempfile::tempdir().unwrap();
        let mkv = dir.path().join("src.mkv");
        let fmp4 = dir.path().join("src.mp4");
        write_numbered_clip(&mkv, "ffv1", Container::Mkv, W, H, 12, 1, 0, true, None);
        write_numbered_clip(
            &fmp4,
            "libx264",
            Container::Mp4Fragmented,
            W,
            H,
            12,
            2,
            0,
            true,
            None,
        );
        let mkv_bytes = std::fs::read(&mkv).unwrap();
        let fmp4_bytes = std::fs::read(&fmp4).unwrap();

        // VideoDecoder detects non-seekable FIFO without attempting lseek.
        let fifo = OneShotFifo::new(dir.path().join("dec.mkv"), mkv_bytes.clone());
        let mut dec = VideoDecoder::open_software(fifo.path()).unwrap();
        assert!(!dec.is_seekable());
        for i in 0..6 {
            let f = dec.next_frame().unwrap().unwrap();
            assert!(center_luma(&f.y, W, H).abs_diff(expected_luma(i)) <= 2);
        }
        assert_eq!(fifo.open_count(), 1);
        drop((dec, fifo));

        // calibration_io::extract_frames over single-pass FIFO for MKV & fMP4 (unsorted + duplicates).
        for (name, bytes, indices) in [
            ("cal.mkv", mkv_bytes.clone(), &[7u64, 0, 3, 7, 2][..]),
            ("cal.mp4", fmp4_bytes, &[8u64, 1, 5][..]),
        ] {
            let fifo = OneShotFifo::new(dir.path().join(name), bytes);
            let frames = calibration_io::extract_frames(fifo.path(), indices).unwrap();
            assert_eq!(frames.len(), indices.len());
            for (f, &idx) in frames.iter().zip(indices) {
                assert!(center_luma(&f.y, W, H).abs_diff(expected_luma(idx as usize)) <= 2);
            }
            assert_eq!(fifo.open_count(), 1);
        }

        // Missing index reports FrameUnavailable in a single pass.
        let fifo = OneShotFifo::new(dir.path().join("missing.mkv"), mkv_bytes);
        assert!(matches!(
            calibration_io::extract_frames(fifo.path(), &[1, 99]),
            Err(CalibrationIoError::FrameUnavailable(99))
        ));
        assert_eq!(fifo.open_count(), 1);

        // calibration_io::extract_audio_window succeeds in a single pass matching regular file.
        let av = dir.path().join("av.mkv");
        write_av_mkv(&av, 5, 0, 0, 16_000, false, None);
        let reference = calibration_io::extract_audio_window(&av, 2.0, 2.0, 16_000).unwrap();
        assert_eq!(reference.samples.len(), 32_000);
        let fifo = OneShotFifo::new(dir.path().join("audio.mkv"), std::fs::read(&av).unwrap());
        let window = calibration_io::extract_audio_window(fifo.path(), 2.0, 2.0, 16_000).unwrap();
        assert_eq!(window.samples, reference.samples);
        assert!((window.start_secs - reference.start_secs).abs() < 1e-4);
        assert_eq!(fifo.open_count(), 1);
    }
}
