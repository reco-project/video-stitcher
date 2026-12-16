//! Interactive preview window for debugging the panoramic stitch.
//!
//! Opens a `winit` window with GPU-rendered preview. Controls:
//! - Space: play/pause
//! - N: step one frame, P: skip 30 frames
//! - R: toggle recording to MP4
//! - `[`/`]`: seek backward/forward 5 seconds, Home: restart
//! - Arrows / mouse drag: pan (yaw/pitch)
//! - +/- / scroll: zoom (FOV)
//! - Q / Escape: quit
//!
//! This module is intentionally CLI-only. Rendering and recording delivery are
//! handled by `Session` in reco-core. What remains here is the winit event
//! loop, surface management, input handling, and frame pacing - all tightly
//! coupled to the CLI preview window. Other consumers use their own event loops
//! and call the same `Session` API directly.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Context as _;

use reco_core::pose_control::{ControlIntent, PoseControl, PoseControlConfig};
use reco_core::render::viewport::ViewportSize;
use reco_core::session::{PreviewFrame, Session, SinkOptions};
use reco_core::source::{FrameSource, SourceInfo};
use reco_core::stitch::{Executor, GpuExecutor, GpuExecutorConfig};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowAttributes, WindowId};

// ---- Preview constants ----

/// Yaw/pitch increment per arrow key press (radians). Also the
/// PoseControl hotkey step for the preview window.
const ARROW_PAN_STEP: f32 = 0.05;
/// FOV change per +/- key press (degrees).
const FOV_KEY_STEP: f32 = 5.0;
/// FOV change per scroll tick (degrees).
const FOV_SCROLL_STEP: f32 = 3.0;
/// Minimum FOV (degrees) - prevents extreme zoom-in.
const FOV_MIN: f32 = 1.0;
/// Maximum FOV (degrees) - prevents extreme zoom-out.
const FOV_MAX: f32 = 150.0;
/// Default FOV at startup (degrees).
const FOV_DEFAULT: f32 = 75.0;
/// Number of frames to skip on P key press.
const FRAME_SKIP_COUNT: usize = 30;
/// Number of seconds to seek on `[`/`]` key press.
const SEEK_STEP_SECS: f64 = 5.0;
/// Filename written in the working directory when pressing `S` to save adjusted calibration.
pub(crate) const ADJUSTED_CALIBRATION_PATH: &str = "calibration_adjusted.json";

/// Strictly monotonic wall-clock presentation timestamp generator for interactive recording.
struct RecordingClock {
    start: Instant,
    last_pts_us: Option<i64>,
}

impl RecordingClock {
    fn start() -> Self {
        Self {
            start: Instant::now(),
            last_pts_us: None,
        }
    }

    fn next_pts_us(&mut self) -> i64 {
        let elapsed_us = i64::try_from(self.start.elapsed().as_micros()).unwrap_or(i64::MAX);
        let pts = match self.last_pts_us {
            Some(prev) => elapsed_us.max(prev.saturating_add(1)),
            None => elapsed_us.max(0),
        };
        self.last_pts_us = Some(pts);
        pts
    }

    fn elapsed_since_last(&self) -> Duration {
        let Some(prev) = self.last_pts_us else {
            return Duration::ZERO;
        };
        let elapsed_us = i64::try_from(self.start.elapsed().as_micros()).unwrap_or(i64::MAX);
        Duration::from_micros(elapsed_us.saturating_sub(prev).max(0) as u64)
    }
}

/// Configuration for the interactive preview window.
pub(crate) struct PreviewConfig<'a> {
    pub(crate) inputs: &'a [String],
    pub(crate) input_layout: Option<crate::stitch::input::InputLayout>,
    pub(crate) calibration_path: &'a str,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) sync_offset: Option<i64>,
    /// Overrides the calibration's saved seam blend when set.
    pub(crate) blend_width: Option<f32>,
    pub(crate) rig_tilt_degrees: f32,
    pub(crate) color_preset: reco_core::render::color::ColorGradePreset,
    pub(crate) color_match: reco_core::render::color::ColorMatchMode,
}

/// Run the interactive preview window.
pub(crate) fn run_preview(
    config: &PreviewConfig<'_>,
    interrupted: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let PreviewConfig {
        inputs,
        input_layout,
        calibration_path,
        width,
        height,
        sync_offset,
        blend_width,
        rig_tilt_degrees,
        color_preset,
        color_match,
    } = *config;
    anyhow::ensure!(
        width > 0 && height > 0,
        "Preview dimensions must be positive"
    );

    // Load calibration first so we can use its sync_offset and rig_tilt
    let mut cal = reco_core::calibration::Calibration::from_file(Path::new(calibration_path))?;
    // Blend lives on the calibration document; --blend is an explicit
    // override, otherwise the saved value is used (and hotkey edits
    // mutate the document directly - no shadow copy).
    let expected_inputs = if input_layout.is_some() {
        1
    } else {
        cal.projection.camera_count()
    };
    anyhow::ensure!(
        inputs.len() == expected_inputs,
        "calibration requires {} input(s), got {}",
        expected_inputs,
        inputs.len()
    );
    if input_layout.is_some() && sync_offset.is_some() {
        anyhow::bail!(
            "--input-layout cannot be combined with --sync-offset (packed frames are already synchronized)"
        );
    }
    if let Some(b) = blend_width {
        anyhow::ensure!(
            cal.projection.has_seam(),
            "--blend requires a multi-camera rig projection with a seam"
        );
        let rig = cal
            .projection
            .camera_rig_mut()
            .ok_or_else(|| anyhow::anyhow!("--blend requires a multi-camera rig projection"))?;
        eprintln!(
            "Seam blend: --blend {b} overrides the calibration's {}",
            rig.blend_width_rad
        );
        rig.blend_width_rad = b;
    }

    // Use calibration's sync offset unless the user explicitly overrode it, while preserving
    // any calibrated inter-camera clock drift compensation.
    let effective_sync = reco_core::calibration::FrameSync::new(
        sync_offset.unwrap_or(cal.sync_offset),
        cal.sync_drift_ppm,
    )?;
    // Use calibration's rig tilt unless the user explicitly overrode it.
    // User provides degrees, calibration stores radians.
    let rig_tilt_degrees = if rig_tilt_degrees.abs() > 1e-6 {
        rig_tilt_degrees
    } else {
        (cal.framing.tilt as f32).to_degrees()
    };

    let spec = crate::stitch::input::build_file_or_stacked_spec(
        inputs,
        input_layout,
        cal.projection.camera_count(),
    )?;
    let spec = if input_layout.is_none() {
        spec.with_frame_sync(effective_sync)?
    } else {
        spec
    };
    let event_loop = EventLoop::new()?;
    let rig_roll = cal.framing.roll as f32;

    let mut app = App {
        spec,
        source: None,
        decoder_cleanup: reco_io::DecoderCleanup::default(),
        window: None,
        surface: None,
        surface_format: reco_core::wgpu::TextureFormat::Bgra8UnormSrgb, // overwritten in resumed()
        alpha_mode: reco_core::wgpu::CompositeAlphaMode::Auto,          // overwritten in resumed()
        session: None,
        cal,
        width,
        height,
        pending_resize: None,
        preview: None,

        pose: {
            use reco_core::geometry::RenderPose;
            PoseControl::new(PoseControlConfig {
                wheel_fov_step_degrees: FOV_SCROLL_STEP,
                fov_min_degrees: FOV_MIN,
                fov_max_degrees: FOV_MAX,
                invert_drag_x: true,
                invert_drag_y: false,
                hotkey_fov_step_degrees: FOV_KEY_STEP,
                rest_pose: RenderPose {
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_degrees: FOV_DEFAULT,
                },
            })?
        },
        frame_count: 0,
        playing: false,
        needs_redraw: false,
        frame_duration: Duration::ZERO,
        last_frame_time: Instant::now(),
        mouse_dragging: false,
        last_mouse_pos: None,
        rig_tilt: rig_tilt_degrees.to_radians(),
        rig_roll,
        color_preset,
        color_match,
        clamp_enabled: true,
        failure: None,
        coverage_error_reported: false,
        interrupted: interrupted.clone(),
        recording_clock: None,
        recording_path: None,
        recording_frames: 0,
        fps: 0.0,
        total_frames: None,
        pending_seek: None,
    };

    event_loop.run_app(&mut app)?;
    app.failure.take().map_or(Ok(()), Err)
}

struct App {
    // Release the selected frame and drain decoder workers while the display
    // session and surface are still alive. Rust drops fields in declaration order.
    preview: Option<PreviewFrame>,
    source: Option<reco_io::OpenedSource>,
    decoder_cleanup: reco_io::DecoderCleanup,
    session: Option<Session>,
    surface: Option<reco_core::wgpu::Surface<'static>>,
    window: Option<Arc<Window>>,
    surface_format: reco_core::wgpu::TextureFormat,
    alpha_mode: reco_core::wgpu::CompositeAlphaMode,
    spec: reco_io::SourceSpec,
    cal: reco_core::calibration::Calibration,
    width: u32,
    height: u32,
    /// Deferred window resize received while recording was active.
    pending_resize: Option<(u32, u32)>,
    /// Requested and accepted render-space pose, with no temporal smoothing.
    pose: PoseControl,
    frame_count: u64,
    playing: bool,
    needs_redraw: bool,
    frame_duration: std::time::Duration,
    last_frame_time: Instant,
    // Mouse drag state
    mouse_dragging: bool,
    last_mouse_pos: Option<(f64, f64)>,
    rig_tilt: f32,
    rig_roll: f32,
    color_preset: reco_core::render::color::ColorGradePreset,
    color_match: reco_core::render::color::ColorMatchMode,
    /// Whether coverage boundary clamping is active.
    clamp_enabled: bool,
    failure: Option<anyhow::Error>,
    coverage_error_reported: bool,
    /// Ctrl-C signal from the main thread.
    interrupted: Arc<AtomicBool>,
    // -- Recording state --
    recording_clock: Option<RecordingClock>,
    recording_path: Option<String>,
    recording_frames: u64,
    fps: f64,
    // -- Seek state --
    total_frames: Option<u64>,
    /// Coalesced seek target. Multiple rapid key presses accumulate here;
    /// only the final value is executed (in about_to_wait).
    pending_seek: Option<u64>,
}

impl Drop for App {
    fn drop(&mut self) {
        if self.is_recording() {
            self.stop_recording();
        }
    }
}

impl App {
    fn is_recording(&self) -> bool {
        self.recording_clock.is_some()
    }

    fn configure_surface(&self) {
        let (Some(surface), Some(session)) = (&self.surface, &self.session) else {
            return;
        };
        let render_format = reco_core::render::strip_srgb(self.surface_format);
        let view_formats = if render_format != self.surface_format {
            vec![render_format]
        } else {
            vec![]
        };
        surface.configure(
            session.gpu().expect("GPU preview session").device(),
            &reco_core::wgpu::SurfaceConfiguration {
                usage: reco_core::wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: self.surface_format,
                width: self.width,
                height: self.height,
                present_mode: reco_core::wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: self.alpha_mode,
                view_formats,
            },
        );
    }

    fn advance_playback(&mut self) {
        if self.playing
            && let Some(clock) =
                advance_playback_clock(self.last_frame_time, Instant::now(), self.frame_duration)
        {
            self.last_frame_time = clock;
            self.advance_frame();
        }
    }

    fn start_recording(&mut self) {
        let epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let path = format!("reco_recording_{epoch}.mp4");
        let (Some(session), Some(source)) = (&mut self.session, &self.source) else {
            return;
        };
        let Some(fps_rational) = source.info().fps_rational else {
            return;
        };
        let (rec_w, rec_h) = session.delivery_dims();
        let encoder = match reco_io::ffmpeg::encoder::VideoEncoder::open_rendered(
            Path::new(&path),
            rec_w,
            rec_h,
            fps_rational,
            &reco_io::ffmpeg::encoder::EncoderConfig {
                color_metadata: if source.color_metadata().is_hdr() {
                    reco_io::ffmpeg::ColorMetadata::sdr_bt709()
                } else {
                    source.color_metadata()
                },
                low_latency: true,
                ..Default::default()
            },
        ) {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("Failed to start recording: {e}");
                return;
            }
        };
        let encoder_name = encoder.encoder_name().to_owned();
        if let Err(e) = session.add_sink(Box::new(encoder), SinkOptions::threaded(4)) {
            eprintln!("Failed to attach recording sink: {e}");
            return;
        }
        println!("[REC] Recording to {path} ({encoder_name})");
        self.recording_clock = Some(RecordingClock::start());
        self.recording_path = Some(path);
        self.recording_frames = 0;
        self.needs_redraw = true;
    }

    fn stop_recording(&mut self) {
        if let Some(mut clock) = self.recording_clock.take()
            && self.recording_frames > 0
            && clock.elapsed_since_last() >= self.frame_duration
            && let (Some(session), Some(preview)) = (&mut self.session, &self.preview)
        {
            match session.render_prepared_frame(
                preview,
                self.pose.current_pose(),
                Some(clock.next_pts_us()),
            ) {
                Ok(()) => self.recording_frames += 1,
                Err(e) => eprintln!("Failed to record final hold frame: {e}"),
            }
        }
        if let Some(ref mut session) = self.session
            && let Err(e) = session.finish_sinks()
        {
            eprintln!("Failed to finalize recording: {e}");
        }
        if let Some(path) = self.recording_path.take() {
            println!("[STOP] Recorded {} frames to {path}", self.recording_frames);
        }
        if let Some((width, height)) = self.pending_resize.take() {
            self.width = width;
            self.height = height;
            self.configure_surface();
            self.needs_redraw = true;
        }
    }

    /// Seek and display the first frame at the new position (blocking).
    /// Only called from about_to_wait after coalescing rapid key presses.
    fn seek_to(&mut self, frame: u64) {
        let Some(ref mut source) = self.source else {
            return;
        };
        if let Err(e) = source.seek(frame) {
            eprintln!("Seek failed: {e}");
            return;
        }
        if let Some(session) = self.session.as_mut() {
            session.reset_temporal_color();
        }
        if !self.step_frame() {
            return;
        }
        self.frame_count = frame + 1;
        let secs = frame as f64 / self.fps;
        println!("Seeked to frame {frame} ({secs:.1}s)");
    }

    /// Accept an edited document before updating preview controls.
    fn edit_calibration(&mut self, edit: impl FnOnce(&mut reco_core::calibration::Calibration)) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        let mut draft = session.calibration().clone();
        edit(&mut draft);
        if let Err(error) = session.update_calibration_preview(draft) {
            eprintln!("Calibration unchanged: {error}");
            return;
        }
        self.cal = session.calibration().clone();
        self.needs_redraw = true;
    }

    fn read_frame(&mut self, blocking: bool) -> anyhow::Result<bool> {
        let (Some(source), Some(session)) = (&mut self.source, &mut self.session) else {
            return Ok(false);
        };
        let frame = if blocking {
            source.next_frame()?
        } else {
            source.try_next_frame()?
        };
        let Some(frame) = frame else {
            if source.is_exhausted() {
                self.playing = false;
                println!("End of video");
            }
            return Ok(false);
        };
        self.preview = Some(
            session
                .prepare_preview_frame(frame.images, source.yuv_color(), &source.camera_rotations())
                .context("Preview preparation failed")?,
        );
        self.frame_count += 1;
        self.needs_redraw = true;
        Ok(true)
    }

    fn advance_frame(&mut self) {
        if let Err(error) = self.read_frame(false) {
            self.playing = false;
            eprintln!("Playback failed: {error:#}");
        }
    }

    /// Blocking advance for step mode (N key, P key).
    fn step_frame(&mut self) -> bool {
        match self.read_frame(true) {
            Ok(accepted) => accepted,
            Err(error) => {
                self.playing = false;
                eprintln!("Playback failed: {error:#}");
                false
            }
        }
    }

    /// Resolve each input against the accepted pose, discarding blocked movement.
    fn apply_camera(&mut self) {
        if let Some(session) = &mut self.session {
            session.set_constrained_look(self.clamp_enabled);
            match self.pose.constrain(session) {
                Ok(()) => self.coverage_error_reported = false,
                Err(error) => {
                    if !self.coverage_error_reported {
                        eprintln!("Coverage unavailable; preview remains unconstrained: {error}");
                        self.coverage_error_reported = true;
                    }
                    self.pose.set_pose(self.pose.target_pose());
                }
            }
        }
    }

    fn initialize(&mut self, event_loop: &ActiveEventLoop) -> anyhow::Result<()> {
        let attrs = WindowAttributes::default()
            .with_title("Reco Preview")
            .with_inner_size(winit::dpi::PhysicalSize::new(self.width, self.height));

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .context("Create preview window")?,
        );

        let instance = reco_core::wgpu::Instance::new(&reco_core::wgpu::InstanceDescriptor {
            backends: reco_core::gpu::GpuContext::select_backends(),
            ..Default::default()
        });
        let surface = instance
            .create_surface(window.clone())
            .context("Create preview surface")?;

        let (gpu, surface_info) =
            pollster::block_on(reco_core::gpu::GpuContext::for_surface(&instance, &surface))
                .context("Create preview GPU context")?;

        self.surface_format = surface_info.format;
        self.alpha_mode = surface_info.alpha_modes[0];
        let surface_format = self.surface_format;
        log::info!("Surface format: {:?}", surface_format);

        // Configure surface with stripped sRGB view format to avoid double-gamma.
        let render_format = reco_core::render::strip_srgb(surface_format);
        let view_formats = if render_format != surface_format {
            vec![render_format]
        } else {
            vec![]
        };

        surface.configure(
            gpu.device(),
            &reco_core::wgpu::SurfaceConfiguration {
                usage: reco_core::wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: surface_format,
                width: self.width,
                height: self.height,
                present_mode: reco_core::wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: self.alpha_mode,
                view_formats,
            },
        );

        // Rig tilt/roll live on the calibration now; seed them from the
        // preview's resolved startup state before building the renderer.
        // (Blend was already resolved onto self.cal at load.)
        self.cal.framing.tilt = self.rig_tilt as f64;
        self.cal.framing.roll = self.rig_roll as f64;
        let viewport_size = ViewportSize {
            width: self.width,
            height: self.height,
        };

        self.surface = Some(surface);
        self.window = Some(window);
        let source = self
            .spec
            .open(
                reco_io::SourceOpenOptions::interactive()
                    .with_gpu(&gpu)
                    .with_cleanup(&self.decoder_cleanup),
            )
            .context("Open preview inputs")?;
        let info = source.info();
        self.frame_duration = preview_frame_duration(&info)?;
        self.fps = info.fps;
        self.total_frames = source.total_frames();
        let mode = source.decode_mode();

        let executor = GpuExecutor::new(
            gpu.clone(),
            GpuExecutorConfig {
                calibration: self.cal.clone(),
                viewport_size,
                stream_layout: info.layout.clone(),
                input_format: reco_core::render::renderer::InputFormat::Yuv420p,
                output_format: render_format,
                full_range: false,
            },
        )
        .context("Create preview executor")?;
        let mut session = Session::with_executor(Executor::Gpu(Box::new(executor)));
        session.set_output_color_mode(reco_core::render::color::OutputColorMode::ToneMapSdr(
            reco_core::render::color::ToneMapOperator::Bt2390,
        ));
        session
            .set_color_grade_mode(self.color_preset.mode())
            .context("Set preview color grade")?;
        session.set_color_match_mode(self.color_match);
        session.set_nominal_fps(self.fps);
        let initial_world = reco_core::geometry::WorldPose {
            fov_degrees: self.pose.target_pose().fov_degrees,
            ..Default::default()
        };
        self.pose
            .set_target(session.calibration().world_to_render_pose(initial_world));

        let gpu_name = session.gpu_name().to_owned();
        self.session = Some(session);
        self.source = Some(source);
        anyhow::ensure!(
            self.read_frame(true)
                .context("Prepare the first video frame")?,
            "No video frames available at the requested sync offset"
        );
        println!(
            "Preview ready: {}x{} input, {}x{} window, {gpu_name}, {surface_format:?}, {mode}",
            info.stream_sizes()[0].0,
            info.stream_sizes()[0].1,
            self.width,
            self.height,
        );
        println!("Controls: Space = play/pause, N = next, P = skip 30, Q = quit");
        println!("          R = toggle recording, [/] = seek -/+ 5s, Home = restart");
        println!("          Arrows/drag = pan, +/-/scroll = zoom");
        println!("          3/4 = yaw framing, C = toggle clamping, S = save calibration");
        if self.cal.projection.has_seam() {
            println!(
                "          1/2 = camera separation, 5/6 = relative pitch, B = cycle blend width"
            );
        }
        if self.cal.projection.camera_rig().is_some() {
            println!("          7/8 = focal length, 9/0 = k1 distortion (barrel/pincushion)");
        }

        Ok(())
    }
}

fn preview_frame_duration(info: &SourceInfo) -> anyhow::Result<Duration> {
    anyhow::ensure!(
        info.fps_rational.is_some() && info.fps.is_finite() && info.fps > 0.0,
        "Video frame rate is unknown; timed preview is unavailable"
    );
    Ok(Duration::from_secs_f64(1.0 / info.fps))
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(error) = self.initialize(event_loop)
        {
            self.failure = Some(error);
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                if self.is_recording() {
                    self.stop_recording();
                }
                event_loop.exit();
            }
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                if self.is_recording() {
                    // Defer swapchain and pipeline resize until recording stops so
                    // the active encoder's fixed dimensions remain matched.
                    self.pending_resize = Some((size.width, size.height));
                } else {
                    self.width = size.width;
                    self.height = size.height;
                    self.configure_surface();
                    self.needs_redraw = true;
                }
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } => {
                use winit::keyboard::{KeyCode, PhysicalKey};
                if event.state == winit::event::ElementState::Pressed {
                    if let PhysicalKey::Code(key) = event.physical_key
                        && let Some(intent) = pose_key_intent(key)
                    {
                        self.pose.apply_intent(intent);
                        self.needs_redraw = true;
                    } else {
                        match event.physical_key {
                            PhysicalKey::Code(KeyCode::Escape | KeyCode::KeyQ) => {
                                if self.is_recording() {
                                    self.stop_recording();
                                }
                                event_loop.exit();
                            }
                            PhysicalKey::Code(KeyCode::Space) if !event.repeat => {
                                self.playing = !self.playing;
                                println!("{}", if self.playing { "Playing" } else { "Paused" });
                            }
                            PhysicalKey::Code(KeyCode::KeyN) => {
                                // Step one frame (blocking - waits for decode)
                                self.playing = false;
                                self.step_frame();
                            }
                            PhysicalKey::Code(KeyCode::KeyP) => {
                                // Skip 30 frames (blocking - waits for decode)
                                for _ in 0..FRAME_SKIP_COUNT {
                                    if !self.step_frame() {
                                        break;
                                    }
                                }
                            }
                            PhysicalKey::Code(
                                key @ (KeyCode::Digit0
                                | KeyCode::Digit1
                                | KeyCode::Digit2
                                | KeyCode::Digit3
                                | KeyCode::Digit4
                                | KeyCode::Digit5
                                | KeyCode::Digit6
                                | KeyCode::Digit7
                                | KeyCode::Digit8
                                | KeyCode::Digit9
                                | KeyCode::KeyB),
                            ) => {
                                self.edit_calibration(|cal| {
                                    if key == KeyCode::Digit3 {
                                        cal.framing.yaw += 0.01;
                                        return;
                                    }
                                    if key == KeyCode::Digit4 {
                                        cal.framing.yaw -= 0.01;
                                        return;
                                    }
                                    let Some(rig) = cal.projection.camera_rig_mut() else {
                                        return;
                                    };
                                    match key {
                                        KeyCode::Digit1 if rig.cameras.len() >= 2 => {
                                            rig.cameras[0].apply_so3_delta(0.0, -0.005, 0.0);
                                            rig.cameras[1].apply_so3_delta(0.0, 0.005, 0.0);
                                        }
                                        KeyCode::Digit2 if rig.cameras.len() >= 2 => {
                                            rig.cameras[0].apply_so3_delta(0.0, 0.005, 0.0);
                                            rig.cameras[1].apply_so3_delta(0.0, -0.005, 0.0);
                                        }
                                        KeyCode::Digit5 if rig.cameras.len() >= 2 => {
                                            rig.cameras[1].apply_so3_delta(0.005, 0.0, 0.0);
                                        }
                                        KeyCode::Digit6 if rig.cameras.len() >= 2 => {
                                            rig.cameras[1].apply_so3_delta(-0.005, 0.0, 0.0);
                                        }
                                        KeyCode::KeyB if rig.cameras.len() >= 2 => {
                                            rig.blend_width_rad = if rig.blend_width_rad >= 0.19 {
                                                0.0
                                            } else {
                                                rig.blend_width_rad + 0.05
                                            };
                                        }
                                        KeyCode::Digit7 | KeyCode::Digit8 => {
                                            let scale =
                                                if key == KeyCode::Digit7 { 1.02 } else { 0.98 };
                                            for lens in &mut cal.lenses {
                                                lens.fx *= scale;
                                                lens.fy *= scale;
                                            }
                                        }
                                        KeyCode::Digit9 | KeyCode::Digit0 => {
                                            let delta = if key == KeyCode::Digit9 {
                                                0.005
                                            } else {
                                                -0.005
                                            };
                                            for lens in &mut cal.lenses {
                                                lens.distortion[0] += delta;
                                            }
                                        }
                                        _ => {}
                                    }
                                });
                                println!(
                                    "projection: {:?}, framing: {:?}",
                                    self.cal.projection, self.cal.framing,
                                );
                            }
                            PhysicalKey::Code(KeyCode::KeyC) if !event.repeat => {
                                self.clamp_enabled = !self.clamp_enabled;
                                println!(
                                    "Coverage clamping: {}",
                                    if self.clamp_enabled { "ON" } else { "OFF" }
                                );
                                self.needs_redraw = true;
                            }
                            PhysicalKey::Code(KeyCode::KeyS) => {
                                // Save calibration
                                let path = std::path::Path::new(ADJUSTED_CALIBRATION_PATH);
                                let mut source_footage: Vec<String> = self
                                    .spec
                                    .file_paths()
                                    .into_iter()
                                    .map(|p| {
                                        p.file_name()
                                            .map(|n| n.to_string_lossy().into_owned())
                                            .unwrap_or_else(|| p.display().to_string())
                                    })
                                    .collect();
                                if source_footage.is_empty()
                                    && let Some(existing) = self.cal.metadata.as_ref()
                                {
                                    source_footage = existing.source_footage.clone();
                                }
                                let metadata = reco_io::calibration_archive::metadata_now(
                                    self.cal
                                        .metadata
                                        .as_ref()
                                        .and_then(|m| m.lens_profile_id.clone()),
                                    source_footage,
                                );
                                match reco_io::calibration_archive::save_with_archive(
                                    &self.cal, path, metadata,
                                ) {
                                    Ok(saved) => {
                                        if let Some(session) = self.session.as_mut() {
                                            let _ =
                                                session.update_calibration_preview(saved.clone());
                                        }
                                        self.cal = saved;
                                        println!("Calibration saved to {}", path.display());
                                    }
                                    Err(e) => eprintln!("Failed to save calibration: {e}"),
                                }
                            }
                            PhysicalKey::Code(KeyCode::KeyR) if !event.repeat => {
                                if self.is_recording() {
                                    self.stop_recording();
                                } else {
                                    self.start_recording();
                                }
                            }
                            PhysicalKey::Code(KeyCode::BracketLeft) => {
                                let step = (SEEK_STEP_SECS * self.fps) as u64;
                                let base = self.pending_seek.unwrap_or(self.frame_count);
                                self.pending_seek = Some(base.saturating_sub(step));
                            }
                            PhysicalKey::Code(KeyCode::BracketRight) => {
                                let step = (SEEK_STEP_SECS * self.fps) as u64;
                                let max =
                                    self.total_frames.map_or(u64::MAX, |n| n.saturating_sub(1));
                                let base = self.pending_seek.unwrap_or(self.frame_count);
                                self.pending_seek = Some(base.saturating_add(step).min(max));
                            }
                            PhysicalKey::Code(KeyCode::Home) => {
                                self.pending_seek = Some(0);
                            }
                            _ => {}
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                use winit::event::ElementState;
                use winit::event::MouseButton;
                if button == MouseButton::Left {
                    let pressed = state == ElementState::Pressed;
                    self.mouse_dragging = pressed;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.mouse_dragging
                    && let Some((prev_x, prev_y)) = self.last_mouse_pos
                {
                    let dx = (position.x - prev_x) as f32;
                    let dy = (position.y - prev_y) as f32;
                    self.pose.apply_drag(dx, dy, self.height as f32);
                    self.needs_redraw = true;
                }
                self.last_mouse_pos = Some((position.x, position.y));
            }
            WindowEvent::Focused(false) | WindowEvent::CursorLeft { .. } => {
                self.mouse_dragging = false;
                self.last_mouse_pos = None;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(pos) => (pos.y / 30.0) as f32,
                };
                self.pose.apply_wheel(scroll);
                self.needs_redraw = true;
            }
            WindowEvent::RedrawRequested => {
                if !self.needs_redraw {
                    return;
                }
                self.apply_camera();
                let Some(surface) = self.surface.as_ref() else {
                    return;
                };

                let frame = match surface.get_current_texture() {
                    Ok(f) => f,
                    Err(e) => {
                        log::warn!("Surface error: {e:?}");
                        return;
                    }
                };
                // Surface acquisition can wait for vsync. Select a due video
                // frame after that wait rather than presenting stale content.
                self.advance_playback();
                self.needs_redraw = false;
                let render_format = reco_core::render::strip_srgb(self.surface_format);
                let view = frame
                    .texture
                    .create_view(&reco_core::wgpu::TextureViewDescriptor {
                        format: Some(render_format),
                        ..Default::default()
                    });

                let render = self.pose.current_pose();
                let pts_us = self
                    .recording_clock
                    .as_mut()
                    .map(RecordingClock::next_pts_us);
                let render_result = {
                    let (Some(session), Some(preview)) =
                        (self.session.as_mut(), self.preview.as_ref())
                    else {
                        return;
                    };
                    session.present_preview_frame(preview, render, &view, pts_us)
                };
                if let Err(e) = render_result {
                    if pts_us.is_some() {
                        eprintln!("Recording failed: {e}");
                        self.stop_recording();
                    } else {
                        log::error!("Render failed: {e}");
                    }
                    return;
                }
                if pts_us.is_some() {
                    self.recording_frames += 1;
                }

                frame.present();
            }
            _ => {}
        }

        if self.needs_redraw {
            self.apply_camera();
            if let Some(w) = &self.window {
                w.request_redraw();
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // Check Ctrl-C
        if self.interrupted.load(Ordering::Relaxed) {
            if self.is_recording() {
                self.stop_recording();
            }
            event_loop.exit();
            return;
        }

        // Execute coalesced seek: rapid key presses accumulate into
        // pending_seek; only the final target runs here (one seek
        // instead of many). Blocking: waits for first frame to render.
        if let Some(target) = self.pending_seek.take() {
            self.seek_to(target);
            self.needs_redraw = true;
        }

        let mut needs_clamp = false;
        if !self.is_recording()
            && let Some(session) = &mut self.session
        {
            let before = session.output_dims();
            match session.resize_preview(self.width, self.height) {
                Ok(()) => {
                    if session.output_dims() != before {
                        self.needs_redraw = true;
                        needs_clamp =
                            self.clamp_enabled && session.coverage_max_fov_degrees().is_none();
                    }
                }
                Err(error) => {
                    self.failure = Some(error.into());
                    event_loop.exit();
                    return;
                }
            }
        }

        if needs_clamp {
            let before = self.pose.current_pose();
            self.apply_camera();
            self.needs_redraw |= self.pose.current_pose() != before;
        }

        if self.playing {
            self.advance_playback();
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                self.last_frame_time + self.frame_duration,
            ));
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }

        if self.needs_redraw
            && let Some(w) = &self.window
        {
            w.request_redraw();
        }
    }
}

fn pose_key_intent(key: winit::keyboard::KeyCode) -> Option<ControlIntent> {
    use winit::keyboard::KeyCode;
    match key {
        KeyCode::ArrowLeft => Some(ControlIntent::DeltaYawRad(ARROW_PAN_STEP)),
        KeyCode::ArrowRight => Some(ControlIntent::DeltaYawRad(-ARROW_PAN_STEP)),
        KeyCode::ArrowUp => Some(ControlIntent::DeltaPitchRad(ARROW_PAN_STEP)),
        KeyCode::ArrowDown => Some(ControlIntent::DeltaPitchRad(-ARROW_PAN_STEP)),
        KeyCode::Equal | KeyCode::NumpadAdd => Some(ControlIntent::ZoomIn),
        KeyCode::Minus | KeyCode::NumpadSubtract => Some(ControlIntent::ZoomOut),
        _ => None,
    }
}

fn advance_playback_clock(
    previous: Instant,
    now: Instant,
    period: std::time::Duration,
) -> Option<Instant> {
    // Redraw delays must not accumulate into slower playback. Rebase after
    // a missed whole period so pauses and stalls cannot cause catch-up bursts.
    let next = previous + period;
    if now < next {
        return None;
    }
    if now.saturating_duration_since(next) >= period {
        Some(now)
    } else {
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_timing_rejects_unknown_fps() {
        let mut info = SourceInfo {
            layout: reco_core::source::StreamLayout::separate(vec![(64, 64)]),
            fps: 0.0,
            fps_rational: None,
            total_frames: None,
        };
        assert!(
            preview_frame_duration(&info)
                .unwrap_err()
                .to_string()
                .contains("frame rate is unknown")
        );
        info.fps = 30_000.0 / 1_001.0;
        info.fps_rational = Some((30_000, 1_001));
        assert_eq!(
            preview_frame_duration(&info).unwrap(),
            Duration::from_nanos(33_366_667)
        );
    }

    #[test]
    fn keyboard_pose_bindings_preserve_signs_and_zoom_steps() {
        use winit::keyboard::KeyCode;
        for (key, yaw, pitch, fov) in [
            (KeyCode::ArrowLeft, 0.05, 0.0, 75.0),
            (KeyCode::ArrowRight, -0.05, 0.0, 75.0),
            (KeyCode::ArrowUp, 0.0, 0.05, 75.0),
            (KeyCode::ArrowDown, 0.0, -0.05, 75.0),
            (KeyCode::Equal, 0.0, 0.0, 70.0),
            (KeyCode::NumpadAdd, 0.0, 0.0, 70.0),
            (KeyCode::Minus, 0.0, 0.0, 80.0),
            (KeyCode::NumpadSubtract, 0.0, 0.0, 80.0),
        ] {
            let mut control = PoseControl::new(PoseControlConfig {
                hotkey_fov_step_degrees: FOV_KEY_STEP,
                ..Default::default()
            })
            .unwrap();
            control.apply_intent(pose_key_intent(key).unwrap());
            let pose = control.target_pose();
            assert_eq!((pose.yaw, pose.pitch, pose.fov_degrees), (yaw, pitch, fov));
        }
        for key in [KeyCode::KeyC, KeyCode::KeyR, KeyCode::Space] {
            assert!(pose_key_intent(key).is_none());
        }
    }

    #[test]
    fn redraw_jitter_does_not_accumulate_over_900_frames() {
        let start = Instant::now();
        let period = Duration::from_micros(33_367);
        let mut clock = start;
        for frame in 1..=900 {
            let scheduled = start + period * frame;
            let redraw_delay = Duration::from_millis(u64::from(frame % 17));
            clock = advance_playback_clock(clock, scheduled + redraw_delay, period).unwrap();
            assert_eq!(clock, scheduled);
        }
    }

    #[test]
    fn missed_periods_rebase_without_a_catch_up_burst() {
        let start = Instant::now();
        let period = Duration::from_millis(33);
        for delay in [period * 2, Duration::from_secs(60)] {
            let resumed = start + delay;
            let clock = advance_playback_clock(start, resumed, period).unwrap();
            assert_eq!(clock, resumed);
            let next = advance_playback_clock(clock, resumed + period, period).unwrap();
            assert_eq!(next, resumed + period);
        }
    }

    #[test]
    fn display_wait_crosses_deadline_without_advancing_twice() {
        let start = Instant::now();
        let period = Duration::from_millis(33);
        assert_eq!(
            advance_playback_clock(start, start + Duration::from_millis(25), period),
            None
        );
        let after_display_wait = start + Duration::from_millis(40);
        let clock = advance_playback_clock(start, after_display_wait, period).unwrap();
        assert_eq!(clock, start + period);
        assert_eq!(
            advance_playback_clock(clock, after_display_wait, period),
            None
        );
        assert_eq!(
            advance_playback_clock(clock, start + period * 2, period),
            Some(start + period * 2)
        );
    }
}
