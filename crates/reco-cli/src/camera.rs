//! Live camera stitching via GStreamer.
//!
//! Captures stereo camera feeds, stitches them on the GPU, and encodes
//! the panoramic output to a video file in real time. Supports optional
//! YOLO ball detection and auto-tracking via the panner pipeline.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use reco_core::render::viewport::ViewportSize;
use reco_io::{GstreamerConfig, GstreamerPixelFormat, OpenedSource, SourceOpenOptions, SourceSpec};

use crate::helpers;
use crate::snapshot::SnapshotWriter;

/// Configuration for live camera stitching.
pub(crate) struct CameraRunConfig<'a> {
    pub(crate) cam_config: GstreamerConfig,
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
    pub(crate) end_time: Option<f64>,
    pub(crate) max_frames: Option<u64>,
    pub(crate) model_path: Option<&'a str>,
    pub(crate) detection_interval: u64,
    /// Directory for periodic JPEG snapshots of the stitched output
    /// (live preview).
    pub(crate) snapshot_dir: Option<&'a str>,
    /// Write a snapshot every N frames (only with `snapshot_dir`).
    pub(crate) snapshot_interval: u64,
    /// Maximum future input for the panner, in seconds. Zero disables lookahead.
    /// Only effective with AI tracking (a model + non-sweep mode).
    pub(crate) lookahead: f64,
    /// Optional retained-image byte allowance for buffered capture.
    pub(crate) lookahead_memory_bytes: Option<usize>,
    pub(crate) quality_value: Option<u8>,
    pub(crate) preset: Option<String>,
    /// Output container (`mp4` / `fmp4` / `mkv`). None -> `mp4`.
    /// `mkv` recommended for live recording (crash-safe, streamable).
    pub(crate) container: Option<&'a str>,
    /// Tracking panner: `ball`, `field`, `sweep`. Sweep mode
    /// bypasses detection entirely (no --model needed).
    pub(crate) tracking: &'a str,
    /// Disable coverage-boundary clamp on the panner output.
    /// Useful in sweep mode to cover the full panorama width.
    pub(crate) unconstrained: bool,
    /// Optional path for stacked-replay recording. Same replay
    /// feature as `StitchJob::with_replay_recording`.
    pub(crate) replay_path: Option<&'a str>,
    /// Optional downscaled replay tile dims `(width, height)`.
    /// GPU-pack path only; no-op when replay_path is None.
    pub(crate) replay_scale: Option<(u32, u32)>,
    /// RTMP stream URL for simultaneous file + stream output.
    pub(crate) stream_url: Option<&'a str>,
    /// Use NVMM zero-copy capture (DMA-buf + NvBufSurfTransform).
    /// Auto-enabled on Tegra when NvBufSurfTransform is available.
    pub(crate) use_nvmm: bool,
    /// Use V4L2 direct capture with raw Bayer + GPU demosaic.
    pub(crate) v4l2_direct: bool,
    /// Sensor exposure in microseconds (V4L2 direct only).
    pub(crate) exposure: u32,
    /// Sensor analog gain (V4L2 direct only).
    pub(crate) sensor_gain: u32,
}

/// Run live camera stitching via GStreamer (NV12 on Tegra, I420 elsewhere).
pub(crate) fn run_camera(
    config: CameraRunConfig<'_>,
    interrupted: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let CameraRunConfig {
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
        end_time,
        max_frames,
        model_path,
        detection_interval,
        snapshot_dir,
        snapshot_interval,
        lookahead,
        lookahead_memory_bytes,
        quality_value,
        preset,
        container,
        tracking,
        unconstrained,
        replay_path,
        replay_scale,
        stream_url,
        use_nvmm,
        v4l2_direct,
        exposure: _exposure,
        sensor_gain: _sensor_gain,
    } = config;
    let capture_fps = cam_config.fps;
    #[cfg(feature = "autocam")]
    let tracking_mode = helpers::parse_tracking_mode(tracking)?;
    // Reject FFmpeg network URLs as output to prevent data exfiltration (#64).
    anyhow::ensure!(
        !output.contains("://"),
        "Output path looks like a network URL. Only local file paths are supported.",
    );

    let mut cal = reco_core::calibration::Calibration::from_file(Path::new(calibration))?;
    if let Some(b) = blend {
        if cal.projection.has_seam()
            && let Some(rig) = cal.projection.camera_rig_mut()
        {
            eprintln!(
                "Seam blend: --blend {b} overrides the calibration's {}",
                rig.blend_width_rad
            );
            rig.blend_width_rad = b;
        } else {
            eprintln!("Seam blend: --blend {b} ignored - this projection has no seam");
        }
    }

    let viewport_size = ViewportSize { width, height };

    let gpu = reco_core::gpu::GpuContext::new_blocking()?;

    let (use_nv12_capture, input_format) = if v4l2_direct {
        // V4L2 direct: raw Bayer -> GPU demosaic -> RGBA -> stitch via BGRA path.
        (true, reco_core::render::renderer::InputFormat::Rgba)
    } else if use_nvmm || reco_io::source::is_tegra() {
        (true, reco_core::render::renderer::InputFormat::Nv12)
    } else {
        (false, reco_core::render::renderer::InputFormat::Yuv420p)
    };

    let capture_width = cam_config.width;
    let capture_height = cam_config.height;

    let session_config = reco_core::session::types::SessionConfig {
        calibration: cal,
        viewport_size,
        stream_layout: reco_core::source::StreamLayout::separate(vec![
            (
                capture_width,
                capture_height
            );
            2
        ]),
        output_format: reco_core::gpu::OutputFormat::Rgba8Unorm,
        input_format,
    };
    let mut session = reco_core::session::StitchSession::with_gpu(gpu, session_config)?;

    // Constrained-look clamp. Default on; `--unconstrained` flips it
    // off so sweep / debug views can pan past the coverage boundary.
    if unconstrained {
        session.core_mut().set_constrained_look(false);
        log::info!("constrained_look: disabled (unconstrained viewport)");
    }

    // Set up autocam (detector + panner). Model path is optional in
    // sweep mode — SweepPanner needs no detector.
    #[cfg(feature = "autocam")]
    {
        let effective_model = model_path.unwrap_or("");
        if !effective_model.is_empty() || tracking_mode == reco_autocam::TrackingMode::Sweep {
            let autocam_config = reco_autocam::AutocamConfig::new(effective_model)
                .with_tracking_mode(tracking_mode)
                .with_detection_interval(detection_interval);
            match reco_autocam::setup_autocam(
                &mut session,
                &autocam_config,
                capture_fps as f32,
                use_nvmm,
            ) {
                Ok(true) => println!("Autocam: {tracking_mode:?} panner attached"),
                Ok(false) => {
                    anyhow::bail!("tracking unavailable in current capture mode")
                }
                Err(e) => {
                    anyhow::bail!("autocam setup failed: {e}")
                }
            }
        }
    }
    #[cfg(not(feature = "autocam"))]
    {
        let _ = detection_interval;
        if model_path.is_some() {
            anyhow::bail!("--model requires the autocam feature");
        }
    }

    let ai_tracking = model_path.is_some() && tracking != "sweep";
    if lookahead > 0.0 && (!ai_tracking || v4l2_direct) {
        log::warn!(
            "capture lookahead requires AI tracking and is unavailable with raw Bayer capture"
        );
    }

    let mode_str = if v4l2_direct {
        "Bayer RGGB (V4L2 direct)"
    } else if use_nvmm {
        "NVMM zero-copy (DMA-buf + NvBufSurfTransform)"
    } else if use_nv12_capture {
        "NV12"
    } else {
        "I420"
    };
    println!(
        "Pipeline ready: GPU = {}, capture = {}x{}@{}fps ({}), output = {}x{}",
        session.gpu_name(),
        capture_width,
        capture_height,
        capture_fps,
        mode_str,
        width,
        height
    );

    // Replay recording on live cams. Live capture
    // runs through `session.render_frame` → CPU-upload render
    // path; the GPU pack tap in `render_frame` reads from the
    // renderer's internal plane textures (populated by
    // `queue.write_texture` on each frame), so replay works
    // regardless of whether the source is NV12 or I420.
    if let Some(replay_path) = replay_path {
        let (out_w, out_h, is_scaled) = if let Some((w, h)) = replay_scale {
            (w, h, true)
        } else if capture_width > 1920 {
            let scale = 1920.0 / capture_width as f64;
            let h = ((capture_height as f64 * scale) / 2.0).round() as u32 * 2;
            log::info!(
                "Replay auto-downscale: {}x{} -> 1920x{} (--replay-scale overrides)",
                capture_width,
                capture_height,
                h,
            );
            (1920, h, true)
        } else {
            (capture_width, capture_height, false)
        };
        let layout = reco_core::gpu::yuv_stack_packer::StackGridLayout::vstack(out_w, out_h, 2)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "replay tile dims {out_w}x{out_h} not YUV420P-aligned \
                     (width divisible by 4, height even)"
                )
            })?;
        let output_size = if is_scaled {
            reco_core::gpu::yuv_stack_packer::OutputTileSize::scaled(out_w, out_h)
        } else {
            reco_core::gpu::yuv_stack_packer::OutputTileSize::unscaled(out_w, out_h)
        };
        session
            .enable_gpu_stacked_replay(layout, output_size)
            .map_err(|e| anyhow::anyhow!("enable GPU stacked replay: {e}"))?;
        let (atlas_w, atlas_h) = session
            .stacked_atlas_dims()
            .ok_or_else(|| anyhow::anyhow!("stacked_atlas_dims returned None after enable"))?;
        // Jetson has no NVENC; libx264 default is what we have. On
        // non-Jetson the same default applies per session discussion
        // (NVENC + NV12 pack shader combo deferred to #271).
        let encoder_config = reco_io::stacked_video::encoder::StackedEncoderConfig {
            fps: Some((capture_fps as i32, 1)),
            ..Default::default()
        };
        let recorder = reco_io::stacked_video::replay::session_gpu_recorder(
            std::path::Path::new(replay_path),
            encoder_config,
            atlas_w,
            atlas_h,
        )
        .map_err(|e| anyhow::anyhow!("open GPU replay recorder: {e}"))?;
        session.set_stacked_gpu_recorder(recorder);
        log::info!("GPU replay recording: {out_w}x{out_h} tiles, {atlas_w}x{atlas_h} atlas");
    }

    reco_io::init();
    let out_quality: reco_io::output::Quality = quality.parse().map_err(anyhow::Error::msg)?;
    let out_codec = codec
        .map(str::parse)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let out_format: reco_io::output::Container = if let Some(c) = container {
        c.parse()
            .map_err(|e: String| anyhow::anyhow!("{e} (expected mp4, fmp4, mkv, mov, or flv)"))?
    } else {
        reco_io::output::Container::for_output(output)
    };
    let enc_config = reco_io::ffmpeg::encoder::EncoderConfig {
        encoder_name,
        device: encoder_device,
        codec: out_codec,
        quality: quality_value.map_or(out_quality, reco_io::output::Quality::Value),
        preset,
        container: out_format,
        gop_size: Some(60),
        stream_url: stream_url.map(|s| s.to_string()),
        interrupted: Some(interrupted.clone()),
        low_latency: true,
        ..Default::default()
    };

    let (enc_w, enc_h) = session.delivery_dims();
    if (enc_w, enc_h) != (width, height) {
        log::info!(
            "Encoder delivery dimensions adjusted from {width}x{height} to {enc_w}x{enc_h} for {:?} alignment",
            session.delivery_format()
        );
    }
    let encoder = reco_io::adapters::FfmpegFileEncoder::new(
        Path::new(output),
        enc_w,
        enc_h,
        (capture_fps as i32, 1),
        &enc_config,
    )?;
    println!("Encoder: {}", encoder.encoder_name());
    let stream_monitor = encoder.stream_monitor();

    session.set_nominal_fps(capture_fps as f64);
    session.add_sink(
        Box::new(encoder),
        reco_core::session::SinkOptions::threaded(2),
    )?;

    // Snapshot sink for live preview (gameday panel): writes a JPEG
    // every N frames on a background thread. Inline delivery - its
    // consume never blocks the frame loop.
    if let Some(dir) = snapshot_dir {
        let writer = SnapshotWriter::new(Path::new(dir), snapshot_interval)?;
        session.add_sink(
            Box::new(writer),
            reco_core::session::SinkOptions::inline_lossy(),
        )?;
        println!("Snapshots: {dir}/snapshot.jpg (every {snapshot_interval} frames)");
    }

    let frame_limit =
        reco_core::session::types::compute_frame_limit(end_time, max_frames, capture_fps as f64);

    if frame_limit < u64::MAX {
        println!("Capturing up to {frame_limit} frames");
    }

    let summary = helpers::ProgressReporter::new(30);

    let capture_result = helpers::run_capture(&mut session, |session| {
        if lookahead > 0.0 && ai_tracking && !v4l2_direct {
            let frames = (lookahead * capture_fps as f64).round() as usize;
            let budget = if use_nvmm {
                reco_io::lookahead::native_image_budget(
                    session.core().gpu(),
                    lookahead_memory_bytes,
                )
            } else {
                reco_io::lookahead::image_budget(lookahead_memory_bytes)
            }
            .map_err(anyhow::Error::msg)?;
            session.set_lookahead(frames, budget);
        }
        if v4l2_direct {
            #[cfg(not(feature = "v4l2"))]
            anyhow::bail!("--v4l2-direct requires the `v4l2` feature flag");

            #[cfg(feature = "v4l2")]
            {
                use reco_core::bayer::{AeController, AwbController, BayerDemosaic, IspParams};
                use reco_io::v4l2::{V4l2CameraConfig, V4l2StereoCameraSource};
                use std::sync::atomic::Ordering;

                let mut frame_count = 0;
                let make_v4l2_config = |device: String| V4l2CameraConfig {
                    device,
                    width: capture_width,
                    height: capture_height,
                    fps: capture_fps,
                    exposure: _exposure,
                    gain: _sensor_gain,
                };
                let left_v4l2 = make_v4l2_config(cam_config.left_device.clone());
                let right_v4l2 = make_v4l2_config(cam_config.right_device.clone());

                let mut isp = IspParams::imx477_default(capture_width, capture_height);
                let mut demosaic_left =
                    BayerDemosaic::new(session.gpu(), capture_width, capture_height, &isp);
                let mut demosaic_right =
                    BayerDemosaic::new(session.gpu(), capture_width, capture_height, &isp);

                let mut awb = AwbController::new(isp.wb_r, isp.wb_b, 15);
                let mut ae = AeController::new(
                    _exposure,
                    _sensor_gain,
                    200.0,
                    vec![left_v4l2.device.clone(), right_v4l2.device.clone()],
                    15,
                );

                println!(
                    "GPU demosaic ready ({}x{}, zero-copy, AE+AWB), exposure={}, gain={}",
                    capture_width, capture_height, _exposure, _sensor_gain,
                );

                let mut source = V4l2StereoCameraSource::open(&left_v4l2, &right_v4l2)?;
                if source.next_pair(interrupted)?.is_some() {
                    println!("Warmup complete, starting V4L2 Bayer capture...");
                }

                let start = std::time::Instant::now();
                let progress = helpers::ProgressReporter::new(30);

                while frame_count < frame_limit && !interrupted.load(Ordering::Relaxed) {
                    let (left_bytes, right_bytes) = {
                        reco_core::profile_scope!("wait_capture");
                        match source.next_pair(interrupted)? {
                            Some(p) => p,
                            None => break,
                        }
                    };

                    if let Some((r, b)) = awb.update(left_bytes, capture_width, capture_height) {
                        isp.wb_r = r;
                        isp.wb_b = b;
                        demosaic_left.update_params(session.gpu(), &isp);
                        demosaic_right.update_params(session.gpu(), &isp);
                    }
                    ae.update(left_bytes, capture_width, capture_height);

                    {
                        reco_core::profile_scope!("demosaic");
                        let gpu = session.gpu();
                        let mut encoder = gpu.device().create_command_encoder(
                            &reco_core::wgpu::CommandEncoderDescriptor {
                                label: Some("bayer_demosaic"),
                            },
                        );
                        demosaic_left.encode_demosaic(gpu, &mut encoder, left_bytes);
                        demosaic_right.encode_demosaic(gpu, &mut encoder, right_bytes);
                        gpu.queue().submit(std::iter::once(encoder.finish()));
                    }

                    // Detection: zero-copy CUDA path when available, CPU readback fallback.
                    if session.detection_due() {
                        #[cfg(target_os = "linux")]
                        {
                            reco_core::profile_scope!("detection_zerocopy");
                            let gpu = session.gpu();
                            let mut det_encoder = gpu.device().create_command_encoder(
                                &reco_core::wgpu::CommandEncoderDescriptor {
                                    label: Some("detection_copy"),
                                },
                            );
                            let (l_ptr, l_pitch, w, h) =
                                demosaic_left.copy_to_detection_shared(gpu, &mut det_encoder)?;
                            let (r_ptr, r_pitch, _, _) =
                                demosaic_right.copy_to_detection_shared(gpu, &mut det_encoder)?;
                            let copied = gpu.queue().submit(std::iter::once(det_encoder.finish()));
                            // CUDA cannot observe Vulkan queue ordering without a handoff.
                            gpu.device().poll(reco_core::wgpu::PollType::Wait {
                                submission_index: Some(copied),
                                timeout: None,
                            })?;
                            session.detect_and_update_world_pose_cuda_rgba(
                                l_ptr,
                                l_pitch,
                                r_ptr,
                                r_pitch,
                                w,
                                h,
                                start.elapsed(),
                            )?;
                        }
                        #[cfg(not(target_os = "linux"))]
                        {
                            reco_core::profile_scope!("detection_readback");
                            let left_rgba = demosaic_left.readback_rgba(session.gpu())?;
                            let right_rgba = demosaic_right.readback_rgba(session.gpu())?;
                            session.detect_and_update_world_pose_rgba(
                                &left_rgba,
                                &right_rgba,
                                capture_width,
                                capture_height,
                                start.elapsed(),
                            )?;
                        }
                    } else {
                        session.update_world_pose(start.elapsed())?;
                    }
                    let pos = session.advance_render_pose(1.0 / capture_fps as f32)?;
                    session.render_frame_gpu_rgba(
                        demosaic_left.output_texture(),
                        demosaic_right.output_texture(),
                        pos,
                        None,
                    )?;
                    frame_count += 1;
                    progress.report_with_elapsed(frame_count, start.elapsed());
                }

                drop(source);
                Ok((progress, frame_count))
            }
        } else {
            let mut cam_config = cam_config;
            cam_config.pixel_format = if use_nvmm {
                GstreamerPixelFormat::Nvmm
            } else if use_nv12_capture {
                GstreamerPixelFormat::Nv12
            } else {
                GstreamerPixelFormat::I420
            };
            let mut source = SourceSpec::gstreamer(cam_config)
                .open(SourceOpenOptions::batch().with_interrupted(interrupted.clone()))?;
            if use_nvmm {
                println!("Starting NVMM capture...");
            }
            let frame_count =
                helpers::run_capture_source(session, &mut source, frame_limit, interrupted)?
                    .frames_processed;
            // Stop cameras before finishing the encoder.
            source.stop()?;
            Ok((summary, frame_count))
        }
    });
    if let Some(monitor) = stream_monitor {
        eprintln!("Stream: {:?}", monitor.status());
    }
    let (progress, frame_count) = capture_result?;
    progress.finish(frame_count, output);

    Ok(())
}

/// Capture `num_pairs` synchronized luma pairs directly from a live NV12 stereo source.
fn capture_live_luma_pairs(
    source: &mut OpenedSource,
    width: u32,
    height: u32,
    fps: u32,
    num_pairs: usize,
    timeout_per_pair: std::time::Duration,
    interrupted: &AtomicBool,
) -> anyhow::Result<Vec<(reco_calibrate::LumaFrame, reco_calibrate::LumaFrame)>> {
    if !(1..=16).contains(&num_pairs) {
        anyhow::bail!("live calibration requires 1..=16 frame pairs, got {num_pairs}");
    }
    let mut pairs = Vec::with_capacity(num_pairs);
    let mut frame_count = 0_u32;
    let mut pair_deadline = std::time::Instant::now() + timeout_per_pair;
    while pairs.len() < num_pairs {
        if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
            anyhow::bail!("calibration cancelled");
        }
        if std::time::Instant::now() >= pair_deadline {
            anyhow::bail!(
                "camera capture timed out after receiving {}/{num_pairs} frame pairs",
                pairs.len()
            );
        }
        match reco_core::source::FrameSource::next_frame(source)? {
            Some(frame) => {
                let reco_core::source::FrameSet::Nv12(images) = frame.images else {
                    anyhow::bail!("expected NV12 frames from live camera source");
                };
                let capture = frame.capture.ok_or_else(|| {
                    anyhow::anyhow!("missing capture timestamps from live source")
                })?;
                let [left, right] = images.as_slice() else {
                    anyhow::bail!("expected stereo frame pair from live source");
                };
                let [left_time, right_time] = capture.times_us.as_slice() else {
                    anyhow::bail!("expected stereo capture timestamps from live source");
                };
                frame_count += 1;
                if frame_count < fps && frame_count > 1 {
                    continue;
                }
                pairs.push((
                    reco_calibrate::LumaFrame {
                        y: left.y.clone(),
                        width,
                        height,
                        timestamp_us: *left_time,
                    },
                    reco_calibrate::LumaFrame {
                        y: right.y.clone(),
                        width,
                        height,
                        timestamp_us: *right_time,
                    },
                ));
                eprintln!(
                    "  [ExtractingFrames] Captured frame pair {}/{num_pairs}",
                    pairs.len()
                );
                pair_deadline = std::time::Instant::now() + timeout_per_pair;
            }
            None => anyhow::bail!(
                "camera stream ended after {}/{num_pairs} frame pairs",
                pairs.len()
            ),
        }
    }
    Ok(pairs)
}

/// Run live calibration from camera feeds.
pub(crate) fn run_live_calibrate(
    mut cam_config: GstreamerConfig,
    output_path: &str,
    num_pairs: usize,
    left_profile: Option<&str>,
    right_profile: Option<&str>,
    interrupted: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    use reco_core::calibration::Lens;

    let capture_width = cam_config.width;
    let capture_height = cam_config.height;
    eprintln!(
        "Live calibration: capturing {num_pairs} frame pairs at {capture_width}x{capture_height}",
    );

    let load = |path: &str| -> anyhow::Result<Lens> {
        let lens = reco_calibrate::lens_database::load_from_file(std::path::Path::new(path))?;
        eprintln!("Lens profile: {path}");
        Ok(lens)
    };
    let left_params = left_profile.map(load).transpose()?;
    let right_params = right_profile.map(load).transpose()?;

    cam_config.pixel_format = GstreamerPixelFormat::Nv12;
    let fps = cam_config.fps;
    let mut source = SourceSpec::gstreamer(cam_config)
        .open(SourceOpenOptions::batch().with_interrupted(interrupted.clone()))?;
    eprintln!("Cameras open, warming up ISP...");

    let pairs_result = capture_live_luma_pairs(
        &mut source,
        capture_width,
        capture_height,
        fps,
        num_pairs,
        std::time::Duration::from_secs(10),
        interrupted,
    );
    let stopped = source.stop();
    let pairs = pairs_result?;
    stopped?;

    eprintln!("  [Optimizing] Fitting and verifying image alignment");
    let result = reco_calibrate::calibrate(
        &pairs,
        [left_params.as_ref(), right_params.as_ref()],
        interrupted,
    )?;

    eprintln!("Calibration complete: {} matches", result.total_matches,);

    if let reco_calibrate::CalibrationAssessment::NeedsReview { reason } = &result.assessment {
        let report = format!("{output_path}.review.json");
        std::fs::write(&report, serde_json::to_string_pretty(&result)?)?;
        anyhow::bail!(
            "{reason} Candidate retained in {report}; current calibration was not changed."
        );
    }

    // Preserve field_roi and rig tilt/roll from any existing calibration
    // file at the output path - current or legacy 'match' shape alike.
    // Re-calibrating must never silently discard hand-tuned framing, so
    // the extraction goes through a raw Value (schema-agnostic) and an
    // unreadable file warns loudly instead of being skipped.
    let mut cal = result.calibration;
    if let Ok(existing) = std::fs::read_to_string(output_path) {
        match serde_json::from_str::<serde_json::Value>(&existing) {
            Ok(prev) => {
                if let Some(roi) = prev.get("field_roi").filter(|r| !r.is_null()) {
                    match serde_json::from_value(roi.clone()) {
                        Ok(roi) => {
                            cal.field_roi = Some(roi);
                            eprintln!("Preserved existing field_roi");
                        }
                        Err(e) => eprintln!("WARNING: existing field_roi NOT preserved: {e}"),
                    }
                }
                // Current shape stores tilt/roll under framing; the legacy
                // 'match' shape kept rig_tilt/rig_roll at the top level.
                let angle = |ptr: &str, legacy: &str| {
                    prev.pointer(ptr)
                        .or_else(|| prev.get(legacy))
                        .and_then(serde_json::Value::as_f64)
                        .filter(|v| v.abs() > 1e-6)
                };
                if let Some(tilt) = angle("/framing/tilt", "rig_tilt") {
                    cal.framing.tilt = tilt;
                    eprintln!("Preserved existing rig tilt ({:.1} deg)", tilt.to_degrees());
                }
                if let Some(roll) = angle("/framing/roll", "rig_roll") {
                    cal.framing.roll = roll;
                    eprintln!("Preserved existing rig roll ({:.1} deg)", roll.to_degrees());
                }
            }
            Err(e) => eprintln!(
                "WARNING: existing calibration at {output_path} is unreadable ({e}); \
                 its field_roi and rig tilt/roll are NOT preserved"
            ),
        }
    }
    let metadata = reco_core::calibration::CalibrationMetadata::now(
        crate::calibrate::lens_profile_id(left_profile, right_profile),
        Vec::new(),
    );
    cal.save_with_archive(std::path::Path::new(output_path), metadata)?;
    eprintln!("Written to {output_path}");

    let summary = serde_json::json!({
        "status": "ok",
        "assessment": result.assessment,
        "overlap_checks": result.overlap_checks,
        "matches": result.total_matches,
        "path": output_path,
    });
    println!("{summary}");

    Ok(())
}
