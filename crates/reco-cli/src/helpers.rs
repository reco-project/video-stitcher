//! Shared CLI helpers: capture lifecycle, progress reporting and platform detection.

use std::cell::Cell;

/// Resolve a CLI tracking name without silently changing the requested strategy.
#[cfg(feature = "autocam")]
pub(crate) fn parse_tracking_mode(value: &str) -> anyhow::Result<reco_autocam::TrackingMode> {
    use reco_autocam::TrackingMode;
    match value {
        "field" => Ok(TrackingMode::Field),
        "ball" => Ok(TrackingMode::Ball),
        "sweep" => Ok(TrackingMode::Sweep),
        _ => anyhow::bail!("unknown tracking mode '{value}' (expected field, ball or sweep)"),
    }
}

#[cfg(all(test, feature = "autocam"))]
mod tracking_tests {
    #[test]
    fn every_tracking_name_reaches_its_requested_strategy() {
        use reco_autocam::TrackingMode;
        for (name, expected) in [
            ("field", TrackingMode::Field),
            ("ball", TrackingMode::Ball),
            ("sweep", TrackingMode::Sweep),
        ] {
            assert_eq!(super::parse_tracking_mode(name).unwrap(), expected);
        }
        assert!(super::parse_tracking_mode("bal").is_err());
    }
}

/// Progress reporter that prints frame count and FPS every N frames.
///
/// Reports two rates when driven from the session's own elapsed
/// clock via [`Self::report_phase_with_elapsed`]:
///
/// - **cumulative fps**: frames / elapsed (biased by startup when
///   the fallback clock is used; accurate when the session clock
///   is passed in)
/// - **recent fps**: frames / time since last checkpoint — the
///   steady-state rate, unaffected by startup costs
///
/// Useful because a benchmarking run's "final cumulative fps" still
/// carries early-frame warmup suppression: NVDEC context init, NVENC
/// encoder open, shader compile, triple-buffer warmup, ORT BFCArena
/// extensions, etc. can each cost tens to hundreds of milliseconds
/// spread across the first 10-30 frames. Cumulative averages those
/// in forever; recent tells you what the pipeline is actually doing
/// right now.
pub(crate) struct ProgressReporter {
    #[cfg(feature = "gstreamer")]
    start: std::time::Instant,
    interval: u64,
    /// Last `(frame_count, elapsed)` checkpoint — used to compute
    /// the recent-window fps as a delta against the previous
    /// report. Cell makes this interior-mutable without forcing
    /// `&mut self` on `report*` (ergonomic in Slint/session
    /// callback closures that capture by value).
    last_checkpoint: Cell<Option<(u64, std::time::Duration)>>,
    last_phase: Cell<reco_core::session::RunPhase>,
}

impl ProgressReporter {
    /// Create a reporter that prints every `interval` frames.
    pub(crate) fn new(interval: u64) -> Self {
        Self {
            #[cfg(feature = "gstreamer")]
            start: std::time::Instant::now(),
            interval,
            last_checkpoint: Cell::new(None),
            last_phase: Cell::new(reco_core::session::RunPhase::Standard),
        }
    }

    /// Report progress using an externally-supplied elapsed time.
    ///
    /// Call this from a session progress callback that already
    /// carries the session's own clock (e.g.
    /// `FrameProgress::elapsed`). That clock starts after GPU +
    /// encoder init, so neither the cumulative nor the recent rate
    /// is diluted by startup costs.
    ///
    /// Emits a line like:
    /// ```text
    /// Processed 900 frames (555.6 / 588.2 fps)
    /// ```
    /// where the first rate is cumulative and the second is the
    /// recent-window rate since the last report.
    #[cfg(feature = "gstreamer")]
    pub(crate) fn report_with_elapsed(&self, frame_count: u64, elapsed: std::time::Duration) {
        self.report_phase_with_elapsed(
            reco_core::session::RunPhase::Standard,
            frame_count,
            elapsed,
        );
    }

    pub(crate) fn report_phase_with_elapsed(
        &self,
        phase: reco_core::session::RunPhase,
        frame_count: u64,
        elapsed: std::time::Duration,
    ) {
        use reco_core::session::RunPhase;
        use std::io::Write;
        if self.last_phase.get() != phase {
            if self.last_checkpoint.get().is_some() {
                println!();
            }
            self.last_phase.set(phase);
            self.last_checkpoint.set(None);
        }
        if frame_count == 0 || !frame_count.is_multiple_of(self.interval) {
            return;
        }
        let elapsed_secs = elapsed.as_secs_f64();
        let fps_cum = if elapsed_secs > 0.0 {
            frame_count as f64 / elapsed_secs
        } else {
            0.0
        };

        let fps_recent = match self.last_checkpoint.get() {
            Some((prev_frames, prev_elapsed))
                if frame_count > prev_frames && elapsed > prev_elapsed =>
            {
                let df = (frame_count - prev_frames) as f64;
                let dt = (elapsed - prev_elapsed).as_secs_f64();
                df / dt
            }
            _ => fps_cum,
        };
        self.last_checkpoint.set(Some((frame_count, elapsed)));

        let prefix = match phase {
            RunPhase::Standard => "Processed",
            RunPhase::Analyze => "Pass 1/2 (analyzing)",
            RunPhase::Render => "Pass 2/2 (rendering)",
        };
        print!("\r{prefix} {frame_count} frames ({fps_cum:.1} / {fps_recent:.1} fps)");
        let _ = std::io::stdout().flush();
    }

    /// Print the final summary line.
    #[cfg(feature = "gstreamer")]
    pub(crate) fn finish(&self, frame_count: u64, output_path: &str) {
        let elapsed = self.start.elapsed().as_secs_f64();
        let fps = frame_count as f64 / elapsed;
        println!(
            "\n\nDone: {frame_count} frames in {elapsed:.1}s ({fps:.1} fps) \u{2192} {output_path}"
        );
    }
}

/// Process a capture source with shared timing, lookahead and progress reporting.
/// The caller owns capture shutdown and output finalization.
#[cfg(feature = "gstreamer")]
pub(crate) fn run_capture_source(
    session: &mut reco_core::Session,
    source: &mut dyn reco_core::source::FrameSource,
    frame_limit: u64,
    interrupted: &std::sync::atomic::AtomicBool,
) -> Result<reco_core::session::RunResult, reco_core::session::SessionError> {
    let reporter = ProgressReporter::new(30);
    session.run(
        source,
        frame_limit,
        interrupted,
        Some(Box::new(move |progress| {
            reporter.report_with_elapsed(progress.frames_completed, progress.elapsed);
        })),
    )
}

/// Emit a portable `*.reco-project.json` capture-package manifest alongside a completed
/// 2x1 vertical stacked replay recording so live captures reopen directly offline.
///
/// Best-effort after recording completes: never overwrites an existing file or any path
/// in `protected`, logging a warning rather than failing a finished recording.
pub(crate) fn write_replay_capture_manifest(
    replay_path: &std::path::Path,
    calibration_path: &std::path::Path,
    protected: &crate::path_guard::ProtectedPaths,
) {
    if replay_path.to_str().is_some_and(|s| s.contains("://")) {
        return;
    }
    let replay_norm = reco_io::output::local_ffmpeg_path(replay_path);
    let manifest_path = reco_io::project::capture_package_manifest_path(replay_norm);
    if manifest_path.exists() || manifest_path.is_symlink() {
        log::info!(
            "Capture manifest '{}' already exists; leaving existing file unchanged",
            manifest_path.display()
        );
        return;
    }
    if let Err(err) =
        crate::path_guard::validate_against_protected(&manifest_path, protected, "capture manifest")
    {
        log::warn!("Skipping capture package manifest: {err}");
        return;
    }
    let manifest_dir = match manifest_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => std::path::Path::new("."),
    };
    let write_exclusive = || -> anyhow::Result<bool> {
        use std::io::Write;
        let project = reco_io::project::Project::for_stacked_replay(
            manifest_dir,
            replay_norm,
            Some(calibration_path),
            2,
            1,
            2,
            None,
        )?;
        let mut json = serde_json::to_string_pretty(&project)?;
        json.push('\n');
        // Use kernel-atomic exclusive creation (`O_CREAT | O_EXCL` / `CREATE_NEW`) so a
        // concurrent writer creating the manifest after the existence check is never clobbered.
        let mut file = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&manifest_path)
        {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => return Ok(false),
            Err(err) => return Err(err.into()),
        };
        if let Err(err) = file
            .write_all(json.as_bytes())
            .and_then(|()| file.sync_all())
        {
            drop(file);
            let _ = std::fs::remove_file(&manifest_path);
            return Err(err.into());
        }
        Ok(true)
    };
    match write_exclusive() {
        Ok(true) => println!("Capture manifest: {}", manifest_path.display()),
        Ok(false) => log::info!(
            "Capture manifest '{}' already exists; leaving existing file unchanged",
            manifest_path.display()
        ),
        Err(err) => log::warn!(
            "Failed to write capture package manifest '{}': {err}",
            manifest_path.display()
        ),
    }
}

/// Prepare coverage, run capture, and finalize outputs while preserving the first error.
/// Keep capture sources inside the callback so they stop before finalization.
#[cfg(feature = "gstreamer")]
pub(crate) fn run_capture<T>(
    session: &mut reco_core::Session,
    capture: impl FnOnce(&mut reco_core::Session) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let result = (|| {
        if session.constrained_look() {
            session.prepare_coverage()?;
        }
        capture(session)
    })();
    session.clear_stacked_gpu_recorder();
    let finished = session.finish();
    if result.is_err()
        && let Err(error) = &finished
    {
        log::warn!("Output finalization also failed after capture error: {error}");
    }
    let value = result?;
    finished?;
    Ok(value)
}

#[cfg(all(test, feature = "gstreamer"))]
mod capture_tests;

#[cfg(all(test, feature = "gstreamer"))]
mod tests {
    use super::*;
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::geometry::RenderPose;
    use reco_core::projection::Cylinder;
    use reco_core::render::viewport::ViewportSize;
    use reco_core::session::{Session, SessionConfig, SinkDelivery, SinkErrorPolicy, SinkOptions};
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use reco_core::source::{FrameSet, Yuv420pData};
    use reco_core::stitch::{CpuExecutor, Executor};
    use std::sync::{Arc, Mutex};

    struct CaptureOwner(Arc<Mutex<Vec<&'static str>>>);
    impl Drop for CaptureOwner {
        fn drop(&mut self) {
            self.0.lock().unwrap().push("capture stopped");
        }
    }

    struct RecordingSink {
        events: Arc<Mutex<Vec<&'static str>>>,
        fail_finish: bool,
    }
    impl OutputSink for RecordingSink {
        fn name(&self) -> &str {
            "recording"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _: OutputFrame<'_>) -> Result<(), SinkError> {
            self.events.lock().unwrap().push("frame");
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            self.events.lock().unwrap().push("finished");
            if self.fail_finish {
                Err(SinkError::Finish {
                    reason: "finalization failure".into(),
                })
            } else {
                Ok(())
            }
        }
    }

    pub(super) fn session(gpu: bool) -> Session {
        session_with_format(gpu, false)
    }

    pub(super) fn session_with_format(gpu: bool, nv12: bool) -> Session {
        let calibration = Calibration::new(
            vec![Lens::flat(64, 32)],
            Cylinder::default(),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        );
        let size = ViewportSize {
            width: 64,
            height: 32,
        };
        if gpu {
            let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
            Session::with_gpu(
                gpu,
                SessionConfig {
                    calibration,
                    stream_layout: vec![(64, 32)].into(),
                    viewport_size: size,
                    output_format: reco_core::gpu::OutputFormat::Rgba8Unorm,
                    input_format: if nv12 {
                        reco_core::render::renderer::InputFormat::Nv12
                    } else {
                        reco_core::render::renderer::InputFormat::Yuv420p
                    },
                },
            )
            .unwrap()
        } else {
            Session::with_executor(Executor::Cpu(Box::new(
                CpuExecutor::new(calibration, size, vec![(64, 32)], false).unwrap(),
            )))
        }
    }

    fn capture_finalization(gpu: bool) {
        for fail_capture in [true, false] {
            for fail_finish in [false, true] {
                let mut session = session(gpu);
                session.set_constrained_look(false);
                let events = Arc::new(Mutex::new(Vec::new()));
                session
                    .add_sink(
                        Box::new(RecordingSink {
                            events: events.clone(),
                            fail_finish,
                        }),
                        SinkOptions {
                            delivery: SinkDelivery::Inline,
                            on_error: SinkErrorPolicy::Abort,
                        },
                    )
                    .unwrap();
                let result = run_capture(&mut session, |session| {
                    let _capture = CaptureOwner(events.clone());
                    let images = FrameSet::Yuv420p(vec![Arc::new(Yuv420pData {
                        size: (64, 32),
                        y: vec![80; 64 * 32],
                        u: vec![128; 32 * 16],
                        v: vec![128; 32 * 16],
                    })]);
                    for index in 0..2 {
                        session.render_frame(
                            &images,
                            RenderPose::default(),
                            Some(index * 33_333),
                        )?;
                    }
                    if fail_capture {
                        anyhow::bail!("capture failure");
                    }
                    Ok(7)
                });
                let events = events.lock().unwrap();
                assert_eq!(events.iter().filter(|&&event| event == "frame").count(), 2);
                assert_eq!(
                    events.iter().filter(|&&event| event == "finished").count(),
                    1
                );
                assert!(
                    events
                        .iter()
                        .position(|&event| event == "capture stopped")
                        .unwrap()
                        < events
                            .iter()
                            .position(|&event| event == "finished")
                            .unwrap()
                );
                match (fail_capture, fail_finish) {
                    (true, _) => {
                        assert!(result.unwrap_err().to_string().contains("capture failure"))
                    }
                    (false, true) => assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("finalization failure")
                    ),
                    (false, false) => assert_eq!(result.unwrap(), 7),
                }
            }
        }
    }

    #[test]
    fn coverage_is_ready_before_capture_opens() {
        for constrained in [true, false] {
            let mut session = session(false);
            session.set_constrained_look(constrained);
            assert!(session.coverage_max_fov_degrees().is_none());
            run_capture(&mut session, |session| {
                assert_eq!(session.coverage_max_fov_degrees().is_some(), constrained);
                Ok(())
            })
            .unwrap();
        }
    }

    #[test]
    fn unusable_coverage_finalizes_outputs_without_opening_capture() {
        let mut session = session(false);
        let mut calibration = session.calibration().clone();
        calibration.projection = Cylinder {
            v_min: -0.001,
            v_max: 0.001,
            ..Default::default()
        }
        .into();
        session.update_calibration_preview(calibration).unwrap();
        let events = Arc::new(Mutex::new(Vec::new()));
        session
            .add_sink(
                Box::new(RecordingSink {
                    events: events.clone(),
                    fail_finish: true,
                }),
                SinkOptions {
                    delivery: SinkDelivery::Inline,
                    on_error: SinkErrorPolicy::Abort,
                },
            )
            .unwrap();
        let result: anyhow::Result<()> = run_capture(&mut session, |_| {
            panic!("capture opened without usable coverage");
        });
        assert!(result.unwrap_err().to_string().contains("coverage"));
        assert_eq!(*events.lock().unwrap(), ["finished"]);
    }

    #[test]
    fn cpu_capture_finalizes_after_success_or_failure() {
        capture_finalization(false);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn gpu_capture_finalizes_after_success_or_failure() {
        capture_finalization(true);
    }
}
