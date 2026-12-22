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
    /// feature as `StitchConfig::replay`.
    pub(crate) replay_path: Option<&'a str>,
    /// Optional downscaled replay tile dims `(width, height)`.
    /// GPU-pack path only; no-op when replay_path is None.
    pub(crate) replay_scale: Option<(u32, u32)>,
    /// RTMP stream URL for simultaneous file + stream output.
    pub(crate) stream_url: Option<&'a str>,
    /// Optional external audio source (`AudioMode::External(path)` or `AudioMode::Disabled`).
    pub(crate) audio_source: reco_io::output::AudioMode,
    /// Independent local recording and live egress audio mute controls.
    pub(crate) audio_mute: reco_io::output::AudioMuteControl,
    /// Primary audio delay synchronization policy (`Auto` aligns to `pipeline_delay_ms`).
    pub(crate) audio_delay: reco_io::output::AudioDelaySync,
    /// Optional real-time audio cleanup DSP (wind high-pass and/or loudness leveler).
    pub(crate) audio_cleanup: reco_io::output::AudioCleanupConfig,
    /// Optional external commentary track mixed over primary audio with auto-ducking.
    pub(crate) commentary: Option<reco_io::output::CommentaryConfig>,
    /// Use NVMM zero-copy capture (DMA-buf + NvBufSurfTransform).
    /// Auto-enabled on Tegra when NvBufSurfTransform is available.
    pub(crate) use_nvmm: bool,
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
        audio_source,
        audio_mute,
        audio_delay,
        audio_cleanup,
        commentary,
        use_nvmm,
    } = config;
    audio_delay.validate().map_err(anyhow::Error::msg)?;
    audio_cleanup.validate().map_err(anyhow::Error::msg)?;
    if let Some(ref comm) = commentary {
        comm.validate().map_err(anyhow::Error::msg)?;
    }
    let capture_fps = cam_config.fps;
    #[cfg(feature = "autocam")]
    let tracking_mode = helpers::parse_tracking_mode(tracking)?;
    // Reject FFmpeg network URLs and protocol-prefixed local destinations upfront before
    // opening anything, checking distinctness after stripping any nested `file:` prefixes.
    anyhow::ensure!(
        !output.contains("://"),
        "Output path looks like a network URL. Only local file paths are supported.",
    );
    let output_raw = Path::new(output);
    let output_norm = reco_io::output::local_ffmpeg_path(output_raw);
    let calibration_path = Path::new(calibration);
    anyhow::ensure!(
        !reco_io::output::paths_collide(output_norm, calibration_path),
        "calibration and output paths must be distinct",
    );
    reco_io::output::validate_local_ffmpeg_destination(output_raw).map_err(anyhow::Error::msg)?;
    reco_io::output::validate_local_destination(output_raw).map_err(anyhow::Error::msg)?;
    let output_path = output_raw;

    let mut protected_audio = crate::path_guard::ProtectedPaths::default();
    let audio_source_paths = match audio_source {
        reco_io::output::AudioMode::External(path) => {
            reco_io::output::validate_audio_source_path(&path).map_err(anyhow::Error::msg)?;
            if let Some(raw) = path.to_str() {
                protected_audio.push_ffmpeg_path(raw);
            } else {
                protected_audio.push_literal(&path);
            }
            Some(vec![path])
        }
        reco_io::output::AudioMode::Disabled => None,
        _ => {
            anyhow::bail!(
                "live camera sources deliver images only; use an external audio path/URL or 'none'"
            );
        }
    };
    if let Some(ref comm) = commentary {
        if let Some(raw) = comm.source.to_str() {
            protected_audio.push_ffmpeg_path(raw);
        } else {
            protected_audio.push_literal(&comm.source);
        }
    }
    for audio_p in &protected_audio.files {
        anyhow::ensure!(
            !reco_io::output::paths_collide(output_norm, audio_p),
            "audio source and output paths must be distinct",
        );
    }

    let replay_fs_path = if let Some(rp) = replay_path {
        anyhow::ensure!(
            !rp.contains("://"),
            "Replay path looks like a network URL. Only local file paths are supported.",
        );
        let rp_raw = Path::new(rp);
        let rp_norm = reco_io::output::local_ffmpeg_path(rp_raw);
        anyhow::ensure!(
            !reco_io::output::paths_collide(rp_norm, output_norm)
                && !reco_io::output::paths_collide(rp_norm, calibration_path)
                && !protected_audio
                    .files
                    .iter()
                    .any(|p| reco_io::output::paths_collide(rp_norm, p)),
            "calibration, audio, replay and output paths must be distinct",
        );
        reco_io::output::validate_local_ffmpeg_destination(rp_raw).map_err(anyhow::Error::msg)?;
        reco_io::output::validate_local_destination(rp_raw).map_err(anyhow::Error::msg)?;
        Some(rp_raw)
    } else {
        None
    };

    let out_quality: reco_io::output::Quality = quality.parse().map_err(anyhow::Error::msg)?;
    let out_codec = codec
        .map(str::parse)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let out_format: reco_io::output::Container = if let Some(c) = container {
        c.parse()
            .map_err(|e: String| anyhow::anyhow!("{e} (expected mp4, fmp4, mkv, mov, or flv)"))?
    } else {
        reco_io::output::Container::for_output(output_path.to_str().unwrap_or(output))
    };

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

    let (use_nv12_capture, input_format) = if use_nvmm || reco_io::source::is_tegra() {
        (true, reco_core::render::renderer::InputFormat::Nv12)
    } else {
        (false, reco_core::render::renderer::InputFormat::Yuv420p)
    };

    let capture_width = cam_config.width;
    let capture_height = cam_config.height;

    let session_config = reco_core::session::SessionConfig {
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
    let mut session = reco_core::Session::with_gpu(gpu, session_config)?;

    // Constrained-look clamp. Default on; `--unconstrained` flips it
    // off so sweep / debug views can pan past the coverage boundary.
    if unconstrained {
        session.set_constrained_look(false);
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
    if lookahead > 0.0 && !ai_tracking {
        log::warn!("capture lookahead requires AI tracking");
    }

    let mode_str = if use_nvmm {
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

    if session.constrained_look() {
        session.prepare_coverage()?;
    }

    // Configure lookahead budget before opening any output file.
    if lookahead > 0.0 && ai_tracking {
        let frames = (lookahead * capture_fps as f64).round() as usize;
        let budget = if use_nvmm {
            reco_io::lookahead::native_image_budget(
                session.gpu().expect("GPU capture session"),
                lookahead_memory_bytes,
                0,
            )
        } else {
            reco_io::lookahead::image_budget(lookahead_memory_bytes)
        }
        .map_err(anyhow::Error::msg)?;
        session.set_lookahead(frames, budget);
    }

    reco_io::init();
    let mut enc_config = reco_io::ffmpeg::encoder::EncoderConfig {
        encoder_name,
        device: encoder_device,
        codec: out_codec,
        quality: quality_value.map_or(out_quality, reco_io::output::Quality::Value),
        preset,
        audio_source: audio_source_paths,
        audio_mute,
        audio_delay,
        audio_cleanup,
        commentary,
        pipeline_delay_ms: 0.0,
        audio_is_co_clocked: false,
        commentary_is_co_clocked: false,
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
    // Prepare primary and replay codecs in memory before opening capture or creating output files.
    let mut prepared_primary = reco_io::ffmpeg::encoder::VideoEncoder::prepare_rendered(
        output_path,
        enc_w,
        enc_h,
        (capture_fps as i32, 1),
        &enc_config,
    )?;

    // Replay recording on live cams. Live capture
    // runs through `session.render_frame` → CPU-upload render
    // path; the GPU pack tap in `render_frame` reads from the
    // renderer's internal plane textures (populated by
    // `queue.write_texture` on each frame), so replay works
    // regardless of whether the source is NV12 or I420.
    let prepared_replay = if let Some(replay_path) = replay_fs_path {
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
        let prepared = reco_io::stacked_video::replay::GpuAtlasRecorder::prepare(
            replay_path,
            encoder_config,
            atlas_w,
            atlas_h,
            replay_scale.is_some(),
        )
        .map_err(|e| anyhow::anyhow!("prepare GPU replay recorder: {e}"))?;
        Some((replay_path, prepared, out_w, out_h, atlas_w, atlas_h))
    } else {
        None
    };

    // Snapshot sink for live preview (gameday panel): validate directory before opening video files.
    let snapshot_writer = snapshot_dir
        .map(|dir| SnapshotWriter::new(Path::new(dir), snapshot_interval))
        .transpose()?;

    // Open capture source and admit lookahead storage before creating or truncating any output file.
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
    if let Err(err) = session.prepare_lookahead(&source) {
        let _ = source.stop();
        return Err(err.into());
    }
    enc_config.pipeline_delay_ms = session.pipeline_delay_ms(capture_fps as f64);
    if let Err(err) = prepared_primary.prepare_audio(output_path, &enc_config) {
        let _ = source.stop();
        return Err(err.into());
    }

    // Open replay and primary outputs transactionally so any failure preserves existing files.
    let mut local_destinations = vec![output_path];
    if let Some((rp, ..)) = &prepared_replay {
        local_destinations.push(rp);
    }
    let output_tx = reco_io::output::OutputOpenTransaction::begin(&local_destinations)
        .map_err(anyhow::Error::msg)?;

    let (opened_replay, replay_completion) = match prepared_replay {
        Some((rp, prepared, out_w, out_h, atlas_w, atlas_h)) => {
            match reco_io::stacked_video::replay::GpuAtlasRecorder::open_prepared(
                prepared, atlas_w, atlas_h,
            ) {
                Ok((recorder, completion)) => {
                    log::info!(
                        "GPU replay recording: {out_w}x{out_h} tiles, {atlas_w}x{atlas_h} atlas -> {}",
                        rp.display()
                    );
                    (Some(recorder), Some(completion))
                }
                Err(e) => {
                    let _ = source.stop();
                    output_tx.rollback();
                    return Err(anyhow::anyhow!("open GPU replay recorder: {e}"));
                }
            }
        }
        None => (None, None),
    };

    let encoder = match prepared_primary.open(output_path, &enc_config) {
        Ok(encoder) => encoder,
        Err(e) => {
            drop(opened_replay);
            let _ = source.stop();
            output_tx.rollback();
            return Err(e.into());
        }
    };
    output_tx.commit();

    if let Some(recorder) = opened_replay {
        session.set_stacked_gpu_recorder(recorder);
    }
    println!("Encoder: {}", encoder.encoder_name());
    let stream_monitor = encoder.stream_monitor();

    session.set_nominal_fps(capture_fps as f64);
    session.add_sink(
        Box::new(encoder),
        reco_core::session::SinkOptions::threaded(2),
    )?;

    // Snapshot sink inline delivery - its consume never blocks the frame loop.
    if let (Some(dir), Some(writer)) = (snapshot_dir, snapshot_writer) {
        session.add_sink(
            Box::new(writer),
            reco_core::session::SinkOptions::inline_lossy(),
        )?;
        println!("Snapshots: {dir}/snapshot.jpg (every {snapshot_interval} frames)");
    }

    let frame_limit =
        reco_core::session::compute_frame_limit(end_time, max_frames, capture_fps as f64);

    if frame_limit < u64::MAX {
        println!("Capturing up to {frame_limit} frames");
    }

    let summary = helpers::ProgressReporter::new(30);

    let capture_result = helpers::run_capture(&mut session, |session| {
        if use_nvmm {
            println!("Starting NVMM capture...");
        }
        let run_result =
            helpers::run_capture_source(session, &mut source, frame_limit, interrupted)?;
        // Stop cameras before finishing the encoder.
        source.stop()?;
        Ok((summary, run_result))
    });
    if let Some(monitor) = stream_monitor {
        eprintln!("Stream: {:?}", monitor.status());
    }
    let (progress, run_result) = capture_result?;
    let frame_count = run_result.frames_processed;
    let replay_finalized = replay_completion
        .as_ref()
        .is_some_and(reco_io::stacked_video::replay::ReplayCompletion::finalized_cleanly);
    if frame_count > 0
        && run_result.completion != reco_core::session::RunCompletion::Cancelled
        && !interrupted.load(std::sync::atomic::Ordering::Relaxed)
        && replay_finalized
        && let Some(replay_path) = replay_fs_path
        && replay_path.exists()
    {
        let mut manifest_protected = crate::path_guard::ProtectedPaths::default();
        manifest_protected.push_literal(calibration_path);
        manifest_protected.push_ffmpeg_path(output);
        manifest_protected.push_literal(replay_path);
        if let Some(raw) = replay_path.to_str() {
            manifest_protected.push_ffmpeg_path(raw);
        }
        if let Some(dir) = snapshot_dir {
            manifest_protected.push_directory(dir);
        }
        if let Some(model) = model_path {
            manifest_protected.push_model(model);
        }
        helpers::write_replay_capture_manifest(replay_path, calibration_path, &manifest_protected);
    }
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
                let packed_luma = |img: &reco_core::source::Nv12Data| {
                    let (w, h) = (img.size().0 as usize, img.size().1 as usize);
                    let y = img.y_plane();
                    let stride = img.y_stride();
                    if stride == w {
                        y[..w * h].to_vec()
                    } else {
                        let mut out = Vec::with_capacity(w * h);
                        for r in 0..h {
                            out.extend_from_slice(&y[r * stride..r * stride + w]);
                        }
                        out
                    }
                };
                pairs.push((
                    reco_calibrate::LumaFrame {
                        y: packed_luma(left),
                        width,
                        height,
                        timestamp_us: *left_time,
                    },
                    reco_calibrate::LumaFrame {
                        y: packed_luma(right),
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
        None,
        interrupted,
    )?;

    eprintln!("Calibration complete: {} matches", result.total_matches,);

    if let reco_calibrate::CalibrationAssessment::NeedsReview { reason, .. } = &result.assessment {
        let report = crate::calibrate::review_report_path(Path::new(output_path));
        std::fs::write(&report, serde_json::to_string_pretty(&result)?)?;
        anyhow::bail!(
            "{reason} Candidate retained in {}; current calibration was not changed.",
            report.display()
        );
    }

    // Preserve field_corners and rig tilt/roll from any existing calibration
    // file at the output path - current or legacy 'match' shape alike.
    // Re-calibrating must never silently discard hand-tuned framing, so
    // the extraction goes through a raw Value (schema-agnostic) and an
    // unreadable file warns loudly instead of being skipped.
    let mut cal = result.calibration;
    if let Ok(existing) = std::fs::read_to_string(output_path) {
        match serde_json::from_str::<serde_json::Value>(&existing) {
            Ok(prev) => {
                if let Some(roi) = prev.get("field_corners").filter(|r| !r.is_null()) {
                    match serde_json::from_value(roi.clone()) {
                        Ok(roi) => {
                            cal.field_corners = Some(roi);
                            eprintln!("Preserved existing field_corners");
                        }
                        Err(e) => eprintln!("WARNING: existing field_corners NOT preserved: {e}"),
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
                if let Some(yaw) = angle("/framing/yaw", "rig_yaw") {
                    cal.framing.yaw = yaw;
                    eprintln!("Preserved existing rig yaw ({:.1} deg)", yaw.to_degrees());
                }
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
                 its field_corners and rig tilt/roll are NOT preserved"
            ),
        }
    }
    let metadata = reco_io::calibration_archive::metadata_now(
        crate::calibrate::lens_profile_id(left_profile, right_profile),
        Vec::new(),
    );
    reco_io::calibration_archive::save_with_archive(
        &cal,
        std::path::Path::new(output_path),
        metadata,
    )?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::projection::CameraRig;

    struct TempDirGuard(std::path::PathBuf);
    impl TempDirGuard {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("reco-camera-test-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_stereo_cal_file(dir: &Path) -> std::path::PathBuf {
        let cal = Calibration::new(
            vec![Lens::flat(640, 360), Lens::flat(640, 360)],
            CameraRig::dual_yaw(0.7, 0.05),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let path = dir.join("cal.json");
        cal.to_file(&path).unwrap();
        path
    }

    fn base_camera_config<'a>(
        cal: &'a str,
        output: &'a str,
        replay_path: Option<&'a str>,
    ) -> CameraRunConfig<'a> {
        CameraRunConfig {
            cam_config: GstreamerConfig {
                width: 640,
                height: 360,
                fps: 30,
                left_device: "/dev/video99".into(),
                right_device: "/dev/video98".into(),
                synchronization: None,
                pixel_format: GstreamerPixelFormat::I420,
            },
            calibration: cal,
            output,
            width: 640,
            height: 360,
            blend: None,
            encoder_name: Some("libx264".into()),
            encoder_device: None,
            codec: Some("h264"),
            quality: "fast",
            end_time: None,
            max_frames: Some(1),
            model_path: None,
            detection_interval: 1,
            snapshot_dir: None,
            snapshot_interval: 30,
            lookahead: 0.0,
            lookahead_memory_bytes: None,
            quality_value: None,
            preset: Some("ultrafast".into()),
            container: Some("mp4"),
            tracking: "ball",
            unconstrained: false,
            replay_path,
            replay_scale: None,
            stream_url: None,
            audio_source: reco_io::output::AudioMode::Disabled,
            audio_mute: reco_io::output::AudioMuteControl::default(),
            audio_delay: reco_io::output::AudioDelaySync::Auto,
            audio_cleanup: reco_io::output::AudioCleanupConfig::default(),
            commentary: None,
            use_nvmm: false,
        }
    }

    #[test]
    fn camera_preflight_failures_preserve_existing_primary_and_replay_files() {
        let dir = TempDirGuard::new("preflight");
        let cal_path = test_stereo_cal_file(dir.path());
        let cal_str = cal_path.to_str().unwrap();
        let primary = dir.path().join("primary.mp4");
        let replay = dir.path().join("replay.mkv");
        std::fs::write(&primary, b"existing-primary-bytes").unwrap();
        std::fs::write(&replay, b"existing-replay-bytes").unwrap();
        let primary_str = primary.to_str().unwrap();
        let replay_str = replay.to_str().unwrap();
        let stop = Arc::new(AtomicBool::new(false));

        // 1. Primary in missing parent directory leaves existing replay untouched.
        let missing_primary = dir.path().join("no_such_dir").join("out.mp4");
        let err = run_camera(
            base_camera_config(cal_str, missing_primary.to_str().unwrap(), Some(replay_str)),
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("parent directory"), "{err}");
        assert_eq!(std::fs::read(&replay).unwrap(), b"existing-replay-bytes");

        // 2. Primary and replay colliding path rejected before touching file.
        let err = run_camera(
            base_camera_config(cal_str, primary_str, Some(primary_str)),
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("distinct"), "{err}");
        assert_eq!(std::fs::read(&primary).unwrap(), b"existing-primary-bytes");

        // 2b. FFmpeg protocol prefixes (`file:`, nested `file:file:`, `tee:`) are rejected
        // cleanly without touching the calibration or sibling files.
        let original_cal = std::fs::read(&cal_path).unwrap();
        for bad_path in [
            format!("file:{cal_str}"),
            format!("file:file:{cal_str}"),
            format!("tee:{cal_str}"),
        ] {
            let err = run_camera(
                base_camera_config(cal_str, &bad_path, Some(replay_str)),
                &stop,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("distinct") || err.to_string().contains("protocol prefix"),
                "unexpected error for --output {bad_path}: {err}"
            );
            assert_eq!(std::fs::read(&cal_path).unwrap(), original_cal);

            let err = run_camera(
                base_camera_config(cal_str, primary_str, Some(&bad_path)),
                &stop,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("distinct") || err.to_string().contains("protocol prefix"),
                "unexpected error for --replay {bad_path}: {err}"
            );
            assert_eq!(std::fs::read(&cal_path).unwrap(), original_cal);
        }

        // 2c. External audio and commentary `file:///` URIs must be protected from
        // overwriting via `--output` or `--replay`, and compound `concat:` rejected.
        let mic = dir.path().join("mic.wav");
        std::fs::write(&mic, b"precious-mic-wav").unwrap();
        let mic_uri = format!("file://{}", mic.display());
        let mic_str = mic.to_str().unwrap();

        let mut ext_out_cfg = base_camera_config(cal_str, mic_str, Some(replay_str));
        ext_out_cfg.audio_source =
            reco_io::output::AudioMode::External(std::path::PathBuf::from(&mic_uri));
        let err = run_camera(ext_out_cfg, &stop).unwrap_err();
        assert!(err.to_string().contains("distinct"), "{err}");
        assert_eq!(std::fs::read(&mic).unwrap(), b"precious-mic-wav");

        let mut comm_replay_cfg = base_camera_config(cal_str, primary_str, Some(mic_str));
        comm_replay_cfg.commentary = Some(reco_io::output::CommentaryConfig::new(&mic_uri));
        let err = run_camera(comm_replay_cfg, &stop).unwrap_err();
        assert!(err.to_string().contains("distinct"), "{err}");
        assert_eq!(std::fs::read(&mic).unwrap(), b"precious-mic-wav");

        let mut concat_cfg = base_camera_config(cal_str, primary_str, Some(replay_str));
        concat_cfg.audio_source = reco_io::output::AudioMode::External(std::path::PathBuf::from(
            format!("concat:{mic_str}"),
        ));
        let err = run_camera(concat_cfg, &stop).unwrap_err();
        assert!(
            err.to_string().contains("protocol"),
            "expected protocol rejection for concat:, got: {err}"
        );
        assert_eq!(std::fs::read(&mic).unwrap(), b"precious-mic-wav");

        // 3. Invalid primary codec rejected before touching primary or replay.
        let mut bad_codec = base_camera_config(cal_str, primary_str, Some(replay_str));
        bad_codec.codec = Some("not-a-codec");
        let err = run_camera(bad_codec, &stop).unwrap_err();
        assert!(err.to_string().contains("unknown codec"), "{err}");
        assert_eq!(std::fs::read(&primary).unwrap(), b"existing-primary-bytes");
        assert_eq!(std::fs::read(&replay).unwrap(), b"existing-replay-bytes");

        // 4. Primary encoder preparation failure (e.g. non-existent named encoder)
        // must fail before opening or truncating either replay or primary.
        let mut bad_enc = base_camera_config(cal_str, primary_str, Some(replay_str));
        bad_enc.encoder_name = Some("nonexistent_test_encoder".into());
        let err = run_camera(bad_enc, &stop).unwrap_err();
        assert!(
            err.to_string().contains("nonexistent_test_encoder")
                || err.to_string().contains("not found")
                || err.to_string().contains("GPU"),
            "{err}"
        );
        assert_eq!(std::fs::read(&primary).unwrap(), b"existing-primary-bytes");
        assert_eq!(std::fs::read(&replay).unwrap(), b"existing-replay-bytes");

        // 5. GStreamer source open failure (e.g. invalid/nonexistent camera device)
        // must fail AFTER codec preflight and BEFORE opening/truncating primary or replay.
        let err = run_camera(
            base_camera_config(cal_str, primary_str, Some(replay_str)),
            &stop,
        )
        .unwrap_err();
        let _ = err;
        assert_eq!(std::fs::read(&primary).unwrap(), b"existing-primary-bytes");
        assert_eq!(std::fs::read(&replay).unwrap(), b"existing-replay-bytes");
    }
}
