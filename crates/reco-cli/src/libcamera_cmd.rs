//! Live camera stitching via libcamera (rpicam-vid).
//!
//! Captures stereo camera feeds from Raspberry Pi CSI cameras using
//! `rpicam-vid`, stitches them on the GPU, and encodes the panoramic
//! output to a video file in real time.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::helpers;

/// Configuration for libcamera live stitching.
pub(crate) struct LibcameraRunConfig<'a> {
    pub(crate) cam_config: reco_io::LibcameraConfig,
    pub(crate) calibration: &'a str,
    pub(crate) output: &'a str,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) blend: Option<f32>,
    pub(crate) encoder_name: Option<String>,
    /// Device identifier for the named encoder.
    pub(crate) encoder_device: Option<String>,
    pub(crate) codec: Option<&'a str>,
    pub(crate) quality: &'a str,
    pub(crate) window: reco_io::ProcessingWindow,
    pub(crate) max_frames: Option<u64>,
    pub(crate) model_path: Option<&'a str>,
    pub(crate) detection_interval: u64,
    pub(crate) quality_value: Option<u8>,
    pub(crate) preset: Option<String>,
}

/// Run live camera stitching via libcamera (`rpicam-vid`, YUV420P).
pub(crate) fn run_libcamera(
    config: LibcameraRunConfig<'_>,
    interrupted: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let LibcameraRunConfig {
        cam_config,
        calibration,
        output,
        width,
        height,
        blend,
        encoder_name,
        encoder_device,
        codec,
        quality,
        window,
        max_frames,
        model_path,
        detection_interval,
        quality_value,
        preset,
    } = config;
    anyhow::ensure!(
        !output.contains("://"),
        "Output path looks like a network URL. Only local file paths are supported.",
    );

    let cal = reco_core::calibration::Calibration::from_file(Path::new(calibration))?;
    let out_quality = quality.parse().map_err(anyhow::Error::msg)?;
    let out_codec = codec
        .map(str::parse)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let spec = reco_io::SourceSpec::libcamera(cam_config.clone());
    let progress = helpers::ProgressReporter::new(30);
    let mut job = reco_io::StitchJob::with_calibration(spec, cal, output)
        .protect_input(calibration)
        .resolution(width, height)
        .quality(quality_value.map_or(out_quality, reco_io::output::Quality::Value))
        .on_progress(move |p| progress.report_with_elapsed(p.frames_completed, p.elapsed));
    if let Some(model) = model_path {
        job = job.protect_input(model);
    }
    if let Some(blend) = blend {
        job = job.blend_width(blend);
    }
    if let Some(codec) = out_codec {
        job = job.codec(codec);
    }
    if let Some(encoder) = encoder_name {
        job = job.encoder_name(encoder);
    }
    if let Some(device) = encoder_device {
        job = job.encoder_device(device);
    }
    if let Some(preset) = preset {
        job = job.preset(preset);
    }
    job = job.window(window);
    if let Some(limit) = max_frames {
        job = job.max_frames(limit);
    }

    // Set up autocam (detector + director) if model provided.
    #[cfg(feature = "autocam")]
    if let Some(model) = model_path {
        let autocam_config =
            reco_autocam::AutocamConfig::new(model).with_detection_interval(detection_interval);
        job = job.on_session(move |session, source| {
            match reco_autocam::setup_autocam(
                session,
                &autocam_config,
                source.info().fps as f32,
                false,
            ) {
                Ok(true) => println!("Autocam: YOLO ball tracking enabled"),
                Ok(false) => {
                    return Err(reco_io::stitch_job::StitchError::Other(
                        "tracking unavailable in current capture mode".into(),
                    ));
                }
                Err(e) => {
                    return Err(reco_io::stitch_job::StitchError::Other(format!(
                        "autocam setup failed: {e}"
                    )));
                }
            }
            Ok(())
        });
    }
    #[cfg(not(feature = "autocam"))]
    {
        let _ = detection_interval;
        if model_path.is_some() {
            anyhow::bail!("--model requires the autocam feature");
        }
    }

    println!(
        "Capture: {}x{}@{}fps (YUV420P, libcamera)",
        cam_config.width, cam_config.height, cam_config.fps
    );
    let result = job.run(interrupted)?;
    println!(
        "\nDone: {} frames in {:.1}s -> {output}",
        result.frames_processed,
        result.elapsed.as_secs_f64()
    );

    Ok(())
}
