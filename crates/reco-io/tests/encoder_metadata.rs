//! Container metadata `comment` tag integration tests for `VideoEncoder` and `StitchJob`.

#![cfg(feature = "ffmpeg")]

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::projection::LShape;
use reco_core::source::{FrameSet, FrameSource, SourceError, SourceFrame, SourceInfo, Yuv420pData};
use reco_io::StitchJob;
use reco_io::ffmpeg::encoder::{EncoderConfig, VideoEncoder};
use reco_io::output::Container;

struct ConstantSource {
    size: (u32, u32),
    frames: usize,
    emitted: usize,
}

impl FrameSource for ConstantSource {
    fn info(&self) -> SourceInfo {
        SourceInfo {
            camera_sizes: vec![self.size, self.size],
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

fn sample_export_metadata() -> String {
    serde_json::json!({
        "reco_export": {
            "codec": "h264",
            "quality": "fast",
            "quality_value": null,
            "resolution": "64x64",
            "size_mode": "fixed",
            "fixed_pose": null,
            "blend_width": 0.05,
            "seam_offset": -0.02,
            "autocam": {
                "enabled": false,
                "model_path": null,
                "tracking_mode": null,
                "detection_interval": 1,
                "lookahead_secs": 0.0,
                "panner_preset": null,
                "panner_config_path": null,
            },
        }
    })
    .to_string()
}

fn stereo_calibration() -> Calibration {
    let lens = Lens::fisheye(
        3840,
        2160,
        1950.0,
        1950.0,
        1920.0,
        1080.0,
        [-0.02, 0.004, 0.0, 0.0],
    );
    Calibration::new(
        vec![lens.clone(), lens],
        LShape {
            intersect: 0.5,
            x_ty: 0.0,
            x_rz: 0.0,
            z_rx: 0.0,
            x_rx: 0.0,
            z_rz: 0.0,
            blend_width: 0.05,
            seam_offset: -0.02,
        },
        Framing {
            axis_offset: 0.25,
            tilt: 0.0,
            roll: 0.0,
        },
    )
}

#[test]
fn video_encoder_embeds_metadata_comment_in_mp4_fmp4_and_mkv() {
    let expected = sample_export_metadata();
    let expected_json: serde_json::Value = serde_json::from_str(&expected).unwrap();

    for (container, filename) in [
        (Container::Mp4, "out.mp4"),
        (Container::Mp4Fragmented, "out-frag.mp4"),
        (Container::Mkv, "out.mkv"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(filename);
        let config = EncoderConfig {
            container,
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            gop_size: Some(2),
            metadata_comment: Some(expected.clone()),
            ..Default::default()
        };
        let mut encoder = VideoEncoder::new(&path, 64, 64, (30, 1).into(), &config).unwrap();
        for _ in 0..4 {
            encoder
                .write_nv12_frame(&[128; 64 * 64 * 3 / 2], None)
                .unwrap();
        }
        encoder.finish().unwrap();
        drop(encoder);

        let ictx = ffmpeg_next::format::input(&path).unwrap();
        let metadata = ictx.metadata();
        let actual = metadata.get("comment");
        assert_eq!(
            actual,
            Some(expected.as_str()),
            "comment metadata mismatch for {container:?}"
        );
        let parsed: serde_json::Value =
            serde_json::from_str(actual.unwrap()).expect("comment metadata must be valid JSON");
        assert_eq!(parsed, expected_json, "JSON mismatch for {container:?}");
    }
}

#[test]
fn video_encoder_omits_comment_when_unset_and_skips_flv() {
    let dir = tempfile::tempdir().unwrap();

    // Unset metadata_comment writes no comment tag.
    let mp4_path = dir.path().join("no-comment.mp4");
    let config = EncoderConfig {
        container: Container::Mp4,
        encoder_name: Some("libx264".into()),
        preset: Some("ultrafast".into()),
        metadata_comment: None,
        ..Default::default()
    };
    let mut encoder = VideoEncoder::new(&mp4_path, 64, 64, (30, 1).into(), &config).unwrap();
    encoder
        .write_nv12_frame(&[128; 64 * 64 * 3 / 2], None)
        .unwrap();
    encoder.finish().unwrap();
    drop(encoder);

    let ictx = ffmpeg_next::format::input(&mp4_path).unwrap();
    assert_eq!(ictx.metadata().get("comment"), None);

    // FLV streaming container ignores metadata_comment and still muxes cleanly.
    let flv_path = dir.path().join("stream.flv");
    let flv_config = EncoderConfig {
        container: Container::Flv,
        encoder_name: Some("libx264".into()),
        preset: Some("ultrafast".into()),
        metadata_comment: Some(sample_export_metadata()),
        ..Default::default()
    };
    let mut flv_encoder =
        VideoEncoder::new(&flv_path, 64, 64, (30, 1).into(), &flv_config).unwrap();
    flv_encoder
        .write_nv12_frame(&[128; 64 * 64 * 3 / 2], None)
        .unwrap();
    flv_encoder.finish().unwrap();
    drop(flv_encoder);

    let flv_ictx = ffmpeg_next::format::input(&flv_path).unwrap();
    assert_eq!(flv_ictx.metadata().get("comment"), None);
}

#[test]
fn stitch_job_embeds_metadata_comment_in_mp4_fmp4_and_mkv_without_clobbering_replay() {
    let expected = sample_export_metadata();
    let expected_json: serde_json::Value = serde_json::from_str(&expected).unwrap();

    for (container, filename, with_replay) in [
        (Container::Mp4, "stitch.mp4", true),
        (Container::Mp4Fragmented, "stitch-frag.mp4", false),
        (Container::Mkv, "stitch.mkv", false),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join(filename);
        let replay = dir.path().join("stitch.replay.mkv");

        let mut job = StitchJob::from_source(
            ConstantSource {
                size: (64, 64),
                frames: 3,
                emitted: 0,
            },
            stereo_calibration(),
            &output,
        )
        .cpu()
        .encoder_name("libx264")
        .preset("ultrafast")
        .container(container)
        .resolution(64, 64)
        .metadata_comment(expected.clone());

        if with_replay {
            job = job.with_replay_recording(&replay);
        }

        let result = job
            .run(&Arc::new(AtomicBool::new(false)))
            .expect("stitch job must succeed");
        assert_eq!(result.frames_processed, 3);

        let ictx = ffmpeg_next::format::input(&output).unwrap();
        let metadata = ictx.metadata();
        let actual = metadata.get("comment");
        assert_eq!(
            actual,
            Some(expected.as_str()),
            "StitchJob comment metadata mismatch for {container:?}"
        );
        let parsed: serde_json::Value =
            serde_json::from_str(actual.unwrap()).expect("comment metadata must be valid JSON");
        assert_eq!(parsed, expected_json, "JSON mismatch for {container:?}");

        if with_replay {
            assert!(replay.exists(), "replay file should be created");
            let replay_ictx = ffmpeg_next::format::input(&replay).unwrap();
            assert_eq!(
                replay_ictx.metadata().get("comment"),
                None,
                "replay output must not inherit main export metadata_comment"
            );
        }
    }
}
