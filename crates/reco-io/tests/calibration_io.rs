//! Integration tests for calibration I/O frame, luma, and audio extraction helpers.

#![cfg(feature = "ffmpeg")]

mod common;

use std::path::Path;

use common::fixtures::{center_luma, expected_luma, mean, write_av_mkv, write_numbered_clip};
use reco_io::ffmpeg::calibration_io::{self, CalibrationIoError};
use reco_io::output::Container;

#[test]
fn nonexistent_files_return_errors() {
    reco_io::init();
    assert!(calibration_io::probe_video(Path::new("/nonexistent/video.mp4")).is_err());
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
