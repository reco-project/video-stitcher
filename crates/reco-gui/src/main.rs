#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Reco GUI - Slint-based panoramic video stitcher.
//!
//! Preview-first workspace for source files, calibration, camera controls and export.
//!
//! ## Architecture
//!
//! Reco creates the wgpu 28 context and supplies its handles to Slint.
//! Preview textures are rendered and displayed on the shared device
//! without a CPU readback.

#[cfg(test)]
mod calibration_edit_tests;
mod calibration_job;
mod coverage_worker;
mod export;
mod field_editor;
mod logging;
mod network;
mod playback;
mod preview;
#[cfg(feature = "profiling")]
mod profiling;
mod settings;
#[cfg(test)]
mod shutdown_tests;
mod telemetry_client;
mod toast;
#[cfg(test)]
mod ui_tests;

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use reco_calibrate::{LensProfileInfo, ProfileSource};
use reco_core::calibration::Calibration;
use reco_core::gpu::GpuContext;
use reco_core::log_throttle::LogThrottle;
use reco_core::pose_control::{ControlIntent, PoseControl, PoseControlConfig};
use reco_core::render::viewport::ViewportSize;

use crate::playback::{PlayState, Playback};
use crate::preview::PreviewBridge;
use crate::toast::{Severity, ToastManager};

/// Hint NVIDIA Optimus hybrid-graphics drivers on Windows to select the
/// high-performance GPU so DX12 and D3D11VA bind to the discrete adapter.
#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
#[used]
#[allow(non_upper_case_globals)]
pub static NvOptimusEnablement: u32 = 1;

/// Hint AMD PowerXpress / Switchable Graphics drivers on Windows to select the
/// high-performance GPU so DX12 and D3D11VA bind to the discrete adapter.
#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
#[used]
#[allow(non_upper_case_globals)]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

slint::include_modules!();

/// Default preview viewport dimensions (used before the first
/// adaptive resize reads the actual preview container size from Slint).
const PREVIEW_WIDTH_DEFAULT: u32 = 1920;
const PREVIEW_HEIGHT_DEFAULT: u32 = 1080;

/// Poll interval ONLY while an active RTMP/RTMPS export stream is running.
const STREAM_STATUS_POLL_INTERVAL: Duration = Duration::from_millis(200);

/// Round positive sub-millisecond timer delays up to whole milliseconds so
/// Slint's millisecond-truncating `Timer` never busy-spins on fractional remainders.
fn ceil_millis(delay: Duration) -> Duration {
    if delay.is_zero() {
        return Duration::ZERO;
    }
    let whole_ms = delay.as_millis();
    let rounded = if !delay.subsec_nanos().is_multiple_of(1_000_000) {
        whole_ms.saturating_add(1)
    } else {
        whole_ms
    };
    Duration::from_millis(u64::try_from(rounded).unwrap_or(u64::MAX))
}

/// Debounce window before rebuilding coverage after interactive calibration edits
/// so rig tilt/roll and geometry sliders stay responsive on the UI thread.
const COVERAGE_RECLAMP_DEBOUNCE: Duration = Duration::from_millis(180);

/// FOV clamp range (degrees), matching CLI preview.
const FOV_MIN: f32 = 1.0;
const FOV_MAX: f32 = 150.0;

/// Fitted calibration with the assessment, verification checks, and optical source for each camera.
struct CalibrationOutput {
    calibration: Calibration,
    assessment: reco_calibrate::CalibrationAssessment,
    overlap_checks: Vec<reco_calibrate::OverlapCheck>,
    total_matches: usize,
    left_lens_profile: Option<LensProfileInfo>,
    right_lens_profile: Option<LensProfileInfo>,
}

/// Result sent from the calibration background thread. The error is
/// the typed [`reco_calibrate::video::CalibrateVideosError`] (which
/// is `Clone + Send + Sync`), so the UI thread can pattern-match
/// specific failure modes (`Cancelled`, `NoFrames`, `Io(...)`, etc.)
/// instead of parsing a stringified message.
type CalibrationResult = Result<CalibrationOutput, reco_calibrate::video::CalibrateVideosError>;

trait FileDialogAction: Send {
    fn apply(self: Box<Self>, state: &Rc<RefCell<AppState>>, app_weak: &slint::Weak<RecoApp>);
}

struct SelectedFileDialog<T, A> {
    selection: T,
    apply: A,
}

impl<T, A> FileDialogAction for SelectedFileDialog<T, A>
where
    T: Send + 'static,
    A: FnOnce(T, &Rc<RefCell<AppState>>, &slint::Weak<RecoApp>) + Send + 'static,
{
    fn apply(self: Box<Self>, state: &Rc<RefCell<AppState>>, app_weak: &slint::Weak<RecoApp>) {
        let Self { selection, apply } = *self;
        apply(selection, state, app_weak);
    }
}

/// Headless dev/test preload hook. When `RECO_AUTOLOAD` is set the GUI loads
/// the given left/right videos and calibration on startup (and optionally
/// starts an export via `RECO_AUTOEXPORT`), so the app can be driven under
/// Xvfb for screenshots and CI smoke tests. Inert when the env var is unset.
#[cfg(feature = "automation")]
struct AutoloadSpec {
    left: Vec<PathBuf>,
    right: Vec<PathBuf>,
    cal: PathBuf,
    export: Option<AutoExportSpec>,
}

/// Optional auto-export for [`AutoloadSpec`], from `RECO_AUTOEXPORT`.
#[cfg(feature = "automation")]
struct AutoExportSpec {
    output: PathBuf,
    model: Option<PathBuf>,
    lookahead_secs: f32,
    /// Total number of exports to run back-to-back in one session, from
    /// `RECO_AUTOEXPORT_REPEAT` (default 1). Used to surface cross-export GPU
    /// resource leaks: VRAM is logged between runs, so a leak shows up as a
    /// figure that never returns to baseline. The output path gets a `_N`
    /// suffix per run so runs don't clobber each other.
    repeats: u32,
}

#[cfg(feature = "automation")]
impl AutoloadSpec {
    /// Parse `RECO_AUTOLOAD="left[;left2,...],right[;right2,...],cal.json"`
    /// (segments within a side separated by `;`). Returns `None` when unset or
    /// malformed. An empty right field selects mono input.
    fn from_env() -> Option<Self> {
        let raw = std::env::var("RECO_AUTOLOAD").ok()?;
        let parts: Vec<&str> = raw.split(',').collect();
        if parts.len() != 3 {
            log::warn!(
                "RECO_AUTOLOAD ignored: expected 'left[;left2],right[;right2],cal.json', got {raw:?}"
            );
            return None;
        }
        let to_paths =
            |s: &str| -> Vec<PathBuf> { s.split(';').map(|p| PathBuf::from(p.trim())).collect() };
        let left = to_paths(parts[0]);
        let right = if parts[1].trim().is_empty() {
            Vec::new()
        } else {
            to_paths(parts[1])
        };
        let cal = PathBuf::from(parts[2].trim());
        if left
            .iter()
            .chain(right.iter())
            .any(|p| p.as_os_str().is_empty())
        {
            log::warn!("RECO_AUTOLOAD ignored: empty path component");
            return None;
        }
        let export = std::env::var("RECO_AUTOEXPORT")
            .ok()
            .map(|out| AutoExportSpec {
                output: PathBuf::from(out),
                model: std::env::var("RECO_AUTOEXPORT_MODEL")
                    .ok()
                    .map(PathBuf::from),
                lookahead_secs: std::env::var("RECO_AUTOEXPORT_LOOKAHEAD")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0.0),
                repeats: std::env::var("RECO_AUTOEXPORT_REPEAT")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(1),
            });
        Some(Self {
            left,
            right,
            cal,
            export,
        })
    }
}

/// Event- and deadline-driven UI scheduling plan computed from [`AppState`].
///
/// Replaces the 500 Hz polling loop: when paused and idle, both `request_redraw`
/// is `false` and `next_wake` is `None`, letting the timer stop completely (0 Hz).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SchedulePlan {
    /// Request an immediate Slint window redraw (`BeforeRendering` / `vsync_render_tick`).
    pub(crate) request_redraw: bool,
    /// Earliest future wakeup deadline needed, or `None` when completely dormant.
    pub(crate) next_wake: Option<Instant>,
}

thread_local! {
    static UI_PUMP: RefCell<Option<Rc<dyn Fn()>>> = const { RefCell::new(None) };
}

/// Clears the thread-local UI pump registration when `main()` exits.
struct UiPumpGuard;

impl Drop for UiPumpGuard {
    fn drop(&mut self) {
        UI_PUMP.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
}

/// Coalesced cross-thread wakeup handle that schedules at most one pending UI pump.
#[derive(Clone)]
struct BackgroundWake {
    queued: Arc<AtomicBool>,
}

impl BackgroundWake {
    fn new() -> Self {
        Self {
            queued: Arc::new(AtomicBool::new(false)),
        }
    }

    fn notify(&self) {
        if !self.queued.swap(true, Ordering::AcqRel) {
            let queued = Arc::clone(&self.queued);
            if slint::invoke_from_event_loop(move || {
                queued.store(false, Ordering::Release);
                let pump = UI_PUMP.with(|slot| slot.borrow().clone());
                if let Some(pump) = pump {
                    pump();
                }
            })
            .is_err()
            {
                self.queued.store(false, Ordering::Release);
            }
        }
    }

    fn as_callback(&self) -> Arc<dyn Fn() + Send + Sync> {
        let wake = self.clone();
        Arc::new(move || wake.notify())
    }
}

/// Wakes the UI thread on drop (including during worker panic unwinding).
/// Declare BEFORE moving channel senders into worker code so senders drop first.
struct WakeOnDrop(Option<BackgroundWake>);

impl Drop for WakeOnDrop {
    fn drop(&mut self) {
        if let Some(wake) = &self.0 {
            wake.notify();
        }
    }
}

type UiScheduler = Rc<dyn Fn(SchedulePlan)>;

struct AppState {
    left_path: Option<PathBuf>,
    right_path: Option<PathBuf>,
    left_input: Option<reco_io::FileInput>,
    right_input: Option<reco_io::FileInput>,
    calibration_path: Option<PathBuf>,
    calibration: Option<Calibration>,
    /// Per-camera lens profile identifiers selected via picker, file, or loaded metadata.
    lens_profile_ids: [Option<String>; 2],
    playback: Playback,
    network: network::State,
    // Playback cancels before this scope waits for all retired decoders.
    decoder_cleanup: reco_io::DecoderCleanup,
    bridge: Option<PreviewBridge>,
    recording_clock: Option<RecordingClock>,
    recording_error: Option<String>,
    recording_path: Option<PathBuf>,
    /// True only when `start_recording` actually opened/created `recording_path` on disk.
    recording_owns_file: bool,
    recording_frames: u64,
    /// Owns a calibration worker and the document it was started for.
    calibration_job: Option<calibration_job::PendingCalibration>,
    review_calibration: Option<(CalibrationOutput, calibration_job::CalibrationSnapshot)>,
    field_editor: Option<field_editor::FieldEditor>,
    displayed_view: Option<(ViewportSize, reco_core::geometry::RenderPose)>,
    /// Receives native file dialog selections after the OS dialog
    /// completes on a background waiter.
    file_dialog_rx: Option<std::sync::mpsc::Receiver<Option<Box<dyn FileDialogAction>>>>,
    /// Prevents stacking multiple native pickers while the app window
    /// remains responsive.
    file_dialog_open: bool,
    /// The context shared with Slint. Software rendering leaves preview disabled.
    shared_gpu: Option<GpuContext>,
    /// Headless preload/auto-export hook (RECO_AUTOLOAD); `None` in normal use.
    #[cfg(feature = "automation")]
    autoload: Option<AutoloadSpec>,
    /// Repeat-export driver state (RECO_AUTOEXPORT_REPEAT). When `mode` is set,
    /// the export-completion handler re-triggers another export until `done`
    /// reaches `total`, then quits the event loop. Inert otherwise.
    #[cfg(feature = "automation")]
    auto_export_mode: bool,
    /// Total exports to run back-to-back this session.
    #[cfg(feature = "automation")]
    auto_export_total: u32,
    /// Exports completed so far (the next run is `done + 1`).
    #[cfg(feature = "automation")]
    auto_export_done: u32,
    /// Base output path for repeat exports; each run appends `_N` before the
    /// extension so successive runs do not overwrite each other.
    #[cfg(feature = "automation")]
    auto_export_base: Option<PathBuf>,
    /// Pending direct input, accepted pose, and built-in coverage cache.
    pose: PoseControl,
    /// Timestamp of the last smoothed pose resolution for frame-rate-independent damping.
    last_pose_resolve: Option<Instant>,
    /// A changed frame or control needs rendering even while playback is paused.
    preview_dirty: bool,
    /// Deferred coverage re-clamp deadline after an interactive calibration edit
    /// invalidated coverage, avoiding eager background builds per drag tick.
    coverage_reclamp_after: Option<Instant>,
    /// Bounded single-thread worker building preview coverage off the UI thread.
    coverage_worker: coverage_worker::CoverageWorker,
    /// `(Session::coverage_revision(), worker_request_id)` for an in-flight background coverage build.
    coverage_build_requested: Option<(u64, u64)>,
    /// `Session::coverage_revision()` that already consumed its one bounded retry after a worker panic.
    coverage_panic_retry_rev: Option<u64>,
    /// `Session::coverage_revision()` whose background worker crashed repeatedly and stopped retrying.
    coverage_worker_failed_rev: Option<u64>,
    /// Pending status-bar update for worker crash notice (`Some(true)` sets, `Some(false)` clears).
    coverage_worker_error_status_update: Option<bool>,
    /// Whether the status bar currently displays this state's coverage-worker crash notice.
    coverage_worker_error_status_active: bool,
    coverage_error_reported: bool,
    /// Event/deadline-driven UI scheduler installed by `main()` (`None` in headless tests).
    scheduler: Option<UiScheduler>,
    /// Coalesced wakeup handle handed to background worker threads (`None` in headless tests).
    bg_wake: Option<BackgroundWake>,
    /// Interrupt flag for a running export. Set to true when the user
    /// clicks Cancel; the stitch job checks it between frames and aborts.
    export_interrupted: Arc<AtomicBool>,
    /// Shared lock-free local/live audio mute flags for the active export worker.
    export_audio_mute: reco_io::output::AudioMuteControl,
    /// Join handle for the export worker. Held so the timer can see
    /// when the export finishes (via try_recv on export_rx).
    export_thread: Option<std::thread::JoinHandle<()>>,
    /// Receives export completion notifications from the worker.
    export_rx: Option<std::sync::mpsc::Receiver<ExportOutcome>>,
    /// Privacy-safe full-session benchmark retained from the most recent completed export
    /// for local clipboard sharing ("Copy benchmark").
    last_export_benchmark: Option<reco_io::ExportBenchmarkReport>,
    export_stream: crate::export::StreamState,
    /// Editor state retained while export releases the preview's GPU resources and decoders.
    export_preview: Option<PreviewBookmark>,
    /// Original Projection values — what auto-calibrate produced. Live
    /// calibration sliders edit relative to this so Reset restores.
    cal_baseline: Option<reco_core::calibration::Calibration>,
    /// Persisted user preferences (recent files, default export
    /// settings, AI model path). Loaded at startup from the reco-io
    /// settings namespace and saved on any change via the convenience
    /// `push_*` methods.
    user_settings: crate::settings::GuiSettings,
    /// Fit direct input through engine coverage. Disabling permits inspecting outside the stitched region during calibration. Bound to the Slint `use-constrained-look` checkbox.
    use_constrained_look: bool,
    /// When true, the preview shows a single camera through orthographic
    /// projection instead of the stitched panorama.
    lens_preview_active: bool,
    /// Which camera to show in lens preview mode ("left" or "right").
    lens_preview_side: String,
    /// Debug seam overlay toggle (preview visualization only; not saved in calibration).
    show_seam_line: bool,
    toasts: ToastManager,
    telemetry: Option<telemetry_client::TelemetryClient>,
    /// Retained clipboard handle so X11/Wayland selections persist while the app stays open.
    clipboard: Option<arboard::Clipboard>,
    render_error_throttle: LogThrottle,
    playback_tick_error_throttle: LogThrottle,
}

/// Runtime AI capability summary.
///
/// Reports compiled native inference backends and registered ORT execution
/// providers before model-specific initialization.
///
/// Returns `(status_text, any_detector_available)`.
fn ai_capability_summary() -> (String, bool) {
    #[cfg(not(feature = "autocam"))]
    return ("AI: disabled (build without autocam feature)".into(), false);

    #[cfg(feature = "autocam")]
    {
        let caps = reco_detect::probe_capabilities();
        let mut active: Vec<String> = caps
            .compiled_backends
            .iter()
            .filter(|b| b.runtime != "ONNX Runtime")
            .map(|b| b.name.to_string())
            .collect();
        if let Some(ort) = &caps.ort_probe {
            active.extend(ort.providers.iter().cloned());
        }
        if active.is_empty() {
            let reason = caps
                .ort_probe
                .as_ref()
                .and_then(|p| p.errors.first().cloned())
                .unwrap_or_else(|| "no inference backends compiled or loaded".into());
            return (format!("AI: unavailable ({reason})"), false);
        }
        (format!("AI providers: {}", active.join(", ")), true)
    }
}

use crate::export::ExportOutcome;

fn build_bug_report(state: &AppState, app_weak: &slint::Weak<RecoApp>) -> String {
    build_bug_report_with_log_path(state, app_weak, logging::log_file_path().as_deref())
}

fn build_bug_report_with_log_path(
    state: &AppState,
    app_weak: &slint::Weak<RecoApp>,
    log_path: Option<&std::path::Path>,
) -> String {
    let gpu = state
        .bridge
        .as_ref()
        .and_then(|b| b.session().gpu())
        .or(state.shared_gpu.as_ref())
        .map(|g| format!("{} ({:?})", g.gpu_name(), g.backend_name()))
        .unwrap_or_else(|| "no GPU context".into());

    let version = format!(
        "v{}{}",
        env!("CARGO_PKG_VERSION"),
        option_env!("GIT_HASH")
            .filter(|h| !h.is_empty())
            .map(|h| format!(" ({h})"))
            .unwrap_or_default()
    );

    let os = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
    let (ai_status, _) = ai_capability_summary();

    let mut report = format!(
        "## Environment\n\
         - Reco {version}\n\
         - OS: {os}\n\
         - GPU: {gpu}\n\
         - {ai_status}\n"
    );

    // Telemetry snapshot if available
    if let Some(app) = app_weak.upgrade() {
        let fps_avg = app.get_telem_fps_avg();
        let fps_recent = app.get_telem_fps_recent();
        let total_ms = app.get_telem_total_ms();
        let p99_ms = app.get_telem_p99_ms();
        if fps_avg > 0.0 || total_ms > 0.0 {
            let source_wait_ms = app.get_telem_source_wait_ms();
            let upload_ms = app.get_telem_upload_ms();
            let stitch_ms = app.get_telem_stitch_ms();
            let readback_ms = app.get_telem_readback_ms();
            let submit_ms = app.get_telem_submit_ms();
            let sink_wait_ms = app.get_telem_sink_wait_ms();
            let delay_ms = app.get_telem_delay_ms();
            let bottleneck = app.get_telem_bottleneck();
            let health = app.get_telem_health_status();
            let recording_ok = app.get_telem_recording_unaffected();
            let sink_issue = app.get_telem_sink_issue();
            let dropped = app.get_telem_frames_dropped();
            report.push_str(&format!(
                "\n## Last export performance\n\
                 - FPS: {fps_avg:.1} avg / {fps_recent:.1} recent\n\
                 - Frame time: {total_ms:.1} ms avg / {p99_ms:.1} ms p99\n\
                 - Stages: source_wait={source_wait_ms:.1}ms upload={upload_ms:.1}ms stitch={stitch_ms:.1}ms readback={readback_ms:.1}ms submit={submit_ms:.1}ms sink_wait={sink_wait_ms:.1}ms\n"
            ));
            if !bottleneck.is_empty() && bottleneck.as_str() != "unknown" {
                report.push_str(&format!("- Bottleneck: {bottleneck}\n"));
            }
            if delay_ms > 0.0 {
                report.push_str(&format!("- Pipeline delay: {delay_ms:.1} ms\n"));
            }
            if !health.is_empty() {
                report.push_str(&format!(
                    "- Health: {health} (recording_unaffected={recording_ok})\n"
                ));
            }
            if !sink_issue.is_empty() {
                report.push_str(&format!("- Sink issue: {sink_issue}\n"));
            }
            if dropped > 0 {
                report.push_str(&format!("- Frames dropped: {dropped}\n"));
            }
        }
    }

    // Redact file paths
    if let Some(cal) = &state.calibration_path {
        let name = cal.file_name().unwrap_or_default().to_string_lossy();
        report.push_str(&format!("\n## Files\n- Calibration: {name}\n"));
    }

    if let Some(log_path) = log_path
        && let Some(tail) = logging::read_log_tail(log_path, 200)
    {
        let scrubbed = logging::scrub_log_lines_for_bug_report(&tail);
        report.push_str("\n## Log (last 200 lines)\n```\n");
        if !scrubbed.is_empty() {
            report.push_str(&scrubbed);
            if !scrubbed.ends_with('\n') {
                report.push('\n');
            }
        }
        report.push_str("```\n");
    }

    report
}

/// Format a signed microsecond sync offset as a trimmed decimal millisecond string
/// that round-trips losslessly through [`parse_sync_offset_ms`].
fn format_sync_offset_ms(offset_us: i64) -> String {
    let sign = if offset_us < 0 { "-" } else { "" };
    let abs = offset_us.unsigned_abs();
    let whole = abs / 1000;
    let frac = abs % 1000;
    if frac == 0 {
        format!("{sign}{whole}")
    } else {
        let frac_str = format!("{frac:03}");
        format!("{sign}{whole}.{}", frac_str.trim_end_matches('0'))
    }
}

/// Parse a signed millisecond sync offset string into validated integer microseconds.
fn parse_sync_offset_ms(raw: &str) -> Result<i64, String> {
    reco_core::calibration::FrameSync::parse_offset_ms(raw).map_err(|e| e.to_string())
}

/// Strictly monotonic wall-clock presentation timestamp generator for quick recording.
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

struct PreviewBookmark {
    inputs: Vec<Vec<PathBuf>>,
    calibration: Calibration,
    pose: PoseControl,
    frame: u64,
}

impl PreviewBookmark {
    fn capture(state: &AppState) -> Option<Self> {
        let calibration = state.calibration.clone()?;
        let inputs = state.selected_inputs(&calibration)?;
        Some(Self {
            inputs: inputs.iter().map(|i| i.segments().to_vec()).collect(),
            calibration,
            pose: state.pose.clone(),
            frame: state.playback.frame_index().saturating_sub(1),
        })
    }

    fn matches(&self, state: &AppState) -> bool {
        state
            .calibration
            .as_ref()
            .is_some_and(|cal| cal.same_parameters(&self.calibration))
            && state
                .selected_inputs(&self.calibration)
                .is_some_and(|inputs| {
                    inputs
                        .iter()
                        .map(|i| i.segments())
                        .eq(self.inputs.iter().map(Vec::as_slice))
                })
    }
}

fn preview_pose_control(session: Option<&reco_core::Session>) -> PoseControl {
    let mut config = PoseControlConfig {
        fov_min_degrees: FOV_MIN,
        fov_max_degrees: FOV_MAX,
        invert_drag_x: true,
        ..PoseControlConfig::default()
    };
    if let Some(session) = session {
        config.rest_pose = session
            .calibration()
            .world_to_render_pose(reco_core::geometry::WorldPose::default());
    }
    PoseControl::new(config).expect("valid calibrated preview controls")
}

fn parse_lens_profile_ids(id: Option<&str>) -> [Option<String>; 2] {
    let Some(s) = id else {
        return [None, None];
    };
    if let Some((left, right)) = s
        .strip_prefix("left:")
        .and_then(|rest| rest.split_once(", right:"))
    {
        [Some(left.to_owned()), Some(right.to_owned())]
    } else if let Some(left) = s.strip_prefix("left:") {
        [Some(left.to_owned()), None]
    } else if let Some(right) = s.strip_prefix("right:") {
        [None, Some(right.to_owned())]
    } else {
        [Some(s.to_owned()), Some(s.to_owned())]
    }
}

fn format_lens_profile_ids(ids: &[Option<String>; 2], mono: bool) -> Option<String> {
    if mono {
        return ids[0].clone();
    }
    match (&ids[0], &ids[1]) {
        (Some(l), Some(r)) if l == r => Some(l.clone()),
        (Some(l), Some(r)) => Some(format!("left:{l}, right:{r}")),
        (Some(l), None) => Some(format!("left:{l}")),
        (None, Some(r)) => Some(format!("right:{r}")),
        (None, None) => None,
    }
}

fn displayed_image_height(width: f32, height: f32, image: (u32, u32)) -> f32 {
    height.min(width * image.1 as f32 / image.0 as f32)
}

impl Drop for AppState {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl AppState {
    fn shutdown(&mut self) {
        self.scheduler = None;
        self.bg_wake = None;
        self.export_interrupted.store(true, Ordering::Relaxed);
        self.coverage_worker.shutdown();
        self.unload_pipeline();
        // An active export owns the cleanup scope for its suspended preview.
        if let Some(worker) = self.export_thread.take() {
            let _ = worker.join();
        }
        drop(std::mem::take(&mut self.decoder_cleanup));
    }

    fn new(user_settings: crate::settings::GuiSettings) -> Self {
        Self {
            left_path: None,
            right_path: None,
            left_input: None,
            right_input: None,
            calibration_path: None,
            calibration: None,
            lens_profile_ids: [None, None],
            playback: Playback::new(),
            network: network::State::default(),
            decoder_cleanup: reco_io::DecoderCleanup::default(),
            bridge: None,
            recording_clock: None,
            recording_error: None,
            recording_path: None,
            recording_owns_file: false,
            recording_frames: 0,
            calibration_job: None,
            review_calibration: None,
            field_editor: None,
            displayed_view: None,
            file_dialog_rx: None,
            file_dialog_open: false,
            shared_gpu: None,
            #[cfg(feature = "automation")]
            autoload: AutoloadSpec::from_env(),
            #[cfg(feature = "automation")]
            auto_export_mode: false,
            #[cfg(feature = "automation")]
            auto_export_total: 0,
            #[cfg(feature = "automation")]
            auto_export_done: 0,
            #[cfg(feature = "automation")]
            auto_export_base: None,
            pose: preview_pose_control(None),
            last_pose_resolve: None,
            preview_dirty: false,
            coverage_reclamp_after: None,
            coverage_worker: coverage_worker::CoverageWorker::new(),
            coverage_build_requested: None,
            coverage_panic_retry_rev: None,
            coverage_worker_failed_rev: None,
            coverage_worker_error_status_update: None,
            coverage_worker_error_status_active: false,
            coverage_error_reported: false,
            scheduler: None,
            bg_wake: None,
            export_interrupted: Arc::new(AtomicBool::new(false)),
            export_audio_mute: reco_io::output::AudioMuteControl::default(),
            export_thread: None,
            export_rx: None,
            last_export_benchmark: None,
            export_stream: crate::export::StreamState::default(),
            export_preview: None,
            cal_baseline: None,
            user_settings,
            use_constrained_look: true,
            lens_preview_active: false,
            lens_preview_side: "left".into(),
            show_seam_line: false,
            toasts: ToastManager::default(),
            telemetry: None,
            clipboard: None,
            render_error_throttle: LogThrottle::new(),
            playback_tick_error_throttle: LogThrottle::new(),
        }
    }

    fn set_clipboard_text(&mut self, text: String) -> Result<(), arboard::Error> {
        if let Some(cb) = self.clipboard.as_mut()
            && cb.set_text(text.clone()).is_ok()
        {
            return Ok(());
        }
        let mut cb = arboard::Clipboard::new()?;
        cb.set_text(text)?;
        self.clipboard = Some(cb);
        Ok(())
    }

    fn is_exporting(&self) -> bool {
        self.export_thread.is_some()
    }

    /// Compute the exact redraw and future timer wakeup required by current state.
    ///
    /// Returns `SchedulePlan { request_redraw: false, next_wake: None }` when paused
    /// and idle, allowing the UI timer to stay completely stopped (0 Hz idle).
    pub(crate) fn schedule_plan(&self, now: Instant) -> SchedulePlan {
        let mut request_redraw = !self.is_exporting()
            && self.bridge.is_some()
            && (self.preview_dirty || self.pose.is_settling());
        let mut next_wake: Option<Instant> = None;
        let mut add_deadline = |deadline: Instant| {
            next_wake = Some(match next_wake {
                Some(prev) => prev.min(deadline),
                None => deadline,
            });
        };

        if let Some(expiry) = self.toasts.next_expiry() {
            add_deadline(expiry);
        }

        if let Some(reclamp) = self.coverage_reclamp_after {
            add_deadline(reclamp);
        }

        if let Some(seek_poll) = self.playback.seek_poll_deadline() {
            add_deadline(seek_poll);
        }

        if self.is_exporting() && self.export_stream.is_active() {
            add_deadline(now + STREAM_STATUS_POLL_INTERVAL);
        }

        if !self.is_exporting()
            && self.bridge.is_some()
            && let Some(frame_due) = self.playback.next_frame_deadline(now)
        {
            if frame_due <= now {
                request_redraw = true;
            } else {
                add_deadline(frame_due);
            }
        }

        SchedulePlan {
            request_redraw,
            next_wake,
        }
    }

    /// Push the current [`SchedulePlan`] to the event-driven UI scheduler, if installed.
    pub(crate) fn sync_schedule(&self) {
        if let Some(scheduler) = &self.scheduler {
            scheduler(self.schedule_plan(Instant::now()));
        }
    }

    /// Sync toast entries to Slint and arm the toast-expiry deadline.
    fn sync_toasts(&mut self, app: &RecoApp) {
        self.toasts.mark_synced();
        crate::toast::sync_to_ui(&self.toasts, app);
        self.sync_schedule();
    }

    /// Push pending toast mutations (if any) to Slint regardless of which caller queued them.
    fn sync_toasts_if_dirty(&mut self, app: &RecoApp) {
        if self.toasts.take_dirty() {
            crate::toast::sync_to_ui(&self.toasts, app);
        }
    }

    fn reset_pipeline(&mut self) {
        self.network.cancel();
        self.field_editor = None;
        self.displayed_view = None;
        self.cancel_calibration();
        self.export_preview = None;
        self.playback = Playback::new();
        self.bridge = None;
        self.pose = preview_pose_control(None);
        self.last_pose_resolve = None;
        self.preview_dirty = false;
        self.coverage_reclamp_after = None;
        self.invalidate_coverage_state();
        self.coverage_error_reported = false;
        self.render_error_throttle.reset();
        self.playback_tick_error_throttle.reset();
        self.poll_shared_gpu();
    }

    /// Poll the shared wgpu device without blocking so retired preview
    /// textures and completed command buffers are reclaimed promptly instead
    /// of accumulating across rapid redraws or pipeline teardown.
    fn poll_shared_gpu(&self) {
        if let Some(gpu) = self.shared_gpu.as_ref() {
            let _ = gpu.device().poll(reco_core::wgpu::PollType::Poll);
        }
    }

    /// Replace the Slint preview image and prompt non-blocking GPU reclamation
    /// for the previously displayed texture.
    fn set_preview_frame(&self, app: &RecoApp, img: slint::Image) {
        app.set_preview_frame(img);
        self.poll_shared_gpu();
    }

    /// Release the displayed Slint preview image and prompt non-blocking GPU
    /// reclamation.
    pub(crate) fn clear_preview_frame(&self, app: &RecoApp) {
        self.set_preview_frame(app, slint::Image::default());
    }

    /// Validate preview prerequisites that can be checked before releasing the
    /// active playback decoders and GPU bridge, so rejected calibrations leave
    /// the current preview running.
    fn validate_preview_calibration(&self, cal: &Calibration) -> Result<(), String> {
        if self.shared_gpu.is_none() {
            return Err("GPU preview unavailable".into());
        }
        cal.validate()
            .map_err(|e| format!("Invalid calibration: {e}"))?;
        Ok(())
    }

    /// Stop active recording and drop the current playback decoders and GPU
    /// bridge before opening replacements so reloads do not double peak RAM
    /// and VRAM.
    fn release_preview_resources(&mut self) {
        let _ = self.stop_recording();
        self.field_editor = None;
        self.displayed_view = None;
        // Drop playback before the bridge so PreviewFrame releases its
        // PreviewStorage slot references before GPU storage tears down.
        self.playback = Playback::new();
        self.bridge = None;
        self.pose = preview_pose_control(None);
        self.last_pose_resolve = None;
        self.preview_dirty = false;
        self.coverage_reclamp_after = None;
        self.invalidate_coverage_state();
        self.coverage_error_reported = false;
        self.render_error_throttle.reset();
        self.playback_tick_error_throttle.reset();
        self.poll_shared_gpu();
    }

    /// Discard any pending unaccepted calibration review card and clear its UI notice.
    pub(crate) fn clear_review_calibration(&mut self, app: &RecoApp) {
        self.review_calibration = None;
        app.set_calibration_needs_review(false);
        app.set_calibration_review_summary("".into());
    }

    /// Replace or append a video input slot, resetting any stale preview and review card.
    fn select_video_input(
        &mut self,
        app: Option<&RecoApp>,
        left: bool,
        input: reco_io::FileInput,
        label: String,
    ) {
        let first = input.first().to_path_buf();
        let current_path = if left {
            &self.left_path
        } else {
            &self.right_path
        };
        let path_changed = current_path.as_ref() != Some(&first);
        if path_changed {
            self.unload_pipeline();
            if let Some(app) = app {
                self.sync_unloaded_preview_ui(app);
                app.set_status_text("File changed - re-calibrate or load calibration".into());
            }
        }
        self.review_calibration = None;
        if let Some(app) = app {
            self.clear_review_calibration(app);
            if left {
                app.set_left_path(label.into());
            } else {
                app.set_right_path(label.into());
            }
        }
        if left {
            self.user_settings.push_left(first.clone());
            self.left_input = Some(input);
            self.left_path = Some(first);
        } else {
            self.user_settings.push_right(first.clone());
            self.right_input = Some(input);
            self.right_path = Some(first);
        }
        if let Some(app) = app {
            sync_recent_paths(&self.user_settings, app);
        }
    }

    /// Clear one video input slot and any stale review card tied to the previous videos.
    fn clear_video_input(&mut self, app: Option<&RecoApp>, left: bool) {
        self.unload_pipeline();
        if left {
            self.left_path = None;
            self.left_input = None;
        } else {
            self.right_path = None;
            self.right_input = None;
        }
        self.review_calibration = None;
        if let Some(app) = app {
            self.clear_review_calibration(app);
            if left {
                app.set_left_path("".into());
                app.set_status_text("Left video cleared. Calibration preserved.".into());
            } else {
                app.set_right_path("".into());
                app.set_status_text("Right video cleared. Calibration preserved.".into());
            }
            self.sync_unloaded_preview_ui(app);
            sync_segments(self, app);
        }
    }

    /// Synchronize UI properties after the active preview pipeline has been
    /// torn down without a replacement.
    pub(crate) fn sync_unloaded_preview_ui(&mut self, app: &RecoApp) {
        app.set_files_loaded(false);
        app.set_playing(false);
        app.set_recording(self.is_recording());
        app.set_network_active(self.network.active.is_some());
        app.set_network_opening(self.network.is_opening());
        self.clear_preview_frame(app);
        field_editor::sync(self, app);
    }

    fn cancel_calibration(&self) {
        if let Some(job) = &self.calibration_job {
            job.cancel();
        }
    }

    fn poll_calibration(&mut self, app_weak: &slint::Weak<RecoApp>) -> bool {
        let Some(job) = &self.calibration_job else {
            return false;
        };
        let result = match job.receiver.try_recv() {
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                if job.is_cancelled()
                    && let Some(app) = app_weak.upgrade()
                    && app.get_calibration_step() != "Stopping…"
                {
                    app.set_calibration_step("Stopping…".into());
                }
                return false;
            }
            result => result,
        };
        let current = job.matches(self);
        let cancelled = job.is_cancelled();
        self.calibration_job = None;
        if let Some(app) = app_weak.upgrade() {
            app.set_calibrating(false);
        }
        if !current || cancelled {
            if current
                && cancelled
                && let Some(app) = app_weak.upgrade()
            {
                app.set_status_text("Calibration cancelled".into());
            }
            log::info!("Discarded calibration result for superseded inputs or settings");
            return true;
        }
        match result {
            Ok(result) => handle_calibration_result(result, self, app_weak, false),
            Err(_) => {
                self.toasts.push(
                    Severity::Error,
                    "Calibration stopped",
                    "The worker stopped without a result. You can retry calibration.",
                );
                if let Some(app) = app_weak.upgrade() {
                    crate::toast::sync_to_ui(&self.toasts, &app);
                }
            }
        }
        true
    }

    fn suspend_preview_for_export(&mut self) {
        let bookmark = PreviewBookmark::capture(self);
        self.reset_pipeline();
        self.export_preview = bookmark;
    }

    fn restore_preview_after_export(&mut self) -> Result<(), String> {
        if self.network.active.is_some() {
            return Ok(());
        }
        let Some(saved) = self.export_preview.take() else {
            return Ok(());
        };
        let same_context = saved.matches(self);
        let Some(cal) = self.calibration.clone() else {
            return Ok(());
        };
        self.init_preview(&cal, same_context.then_some(saved.frame))?;
        if same_context {
            self.pose = saved.pose;
        }
        self.preview_dirty = true;
        Ok(())
    }

    /// Build the preview on the same device and queue that display its textures.
    fn build_bridge(
        &self,
        cal: &Calibration,
        source_sizes: Vec<(u32, u32)>,
    ) -> Result<PreviewBridge, String> {
        let gpu = self
            .shared_gpu
            .as_ref()
            .ok_or("GPU preview unavailable")?
            .clone();
        let mut bridge = PreviewBridge::new(
            gpu,
            cal.clone(),
            source_sizes,
            PREVIEW_WIDTH_DEFAULT,
            PREVIEW_HEIGHT_DEFAULT,
        )
        .map_err(|e| format!("GPU init error: {e}"))?;
        bridge.session_mut().set_show_seam_line(
            self.show_seam_line
                && cal
                    .projection
                    .camera_rig()
                    .is_some_and(|r| r.cameras.len() >= 2),
        );
        Ok(bridge)
    }

    /// Toggle the seam debug overlay line. Pure visualization state; not
    /// persisted in the calibration document.
    fn set_show_seam_line(&mut self, show: bool) {
        self.show_seam_line = show;
        if let Some(bridge) = self.bridge.as_mut() {
            bridge.session_mut().set_show_seam_line(show);
            self.preview_dirty = true;
            self.sync_schedule();
        }
    }

    /// Apply validated editor geometry without waiting for derived coverage.
    fn edit_calibration(&mut self, app: &RecoApp, edit: impl FnOnce(&mut Calibration)) -> bool {
        let Some(mut draft) = self.editor_calibration().cloned() else {
            return false;
        };
        edit(&mut draft);
        if self.editor_calibration() == Some(&draft) {
            return true;
        }
        match self.apply_calibration(draft) {
            Ok(()) => self.finish_calibration_edit(app),
            Err(error) => {
                self.report_calibration_error(app, error);
                return false;
            }
        }
        true
    }

    fn editor_calibration(&self) -> Option<&Calibration> {
        self.calibration.as_ref()
    }

    fn apply_calibration(
        &mut self,
        calibration: Calibration,
    ) -> Result<(), reco_core::session::SessionError> {
        let mut geometry_changed = false;
        if let Some(bridge) = self.bridge.as_mut() {
            let previous = bridge.session().calibration().clone();
            let rev_before = bridge.session().coverage_revision();
            bridge
                .session_mut()
                .update_calibration_preview(calibration.clone())?;
            geometry_changed = bridge.session().coverage_revision() != rev_before;
            self.pose
                .reproject_framing(&previous, bridge.session().calibration());
        } else {
            calibration.validate()?;
        }
        self.cancel_calibration();
        self.calibration = Some(calibration);
        self.displayed_view = None;
        self.preview_dirty = true;
        if geometry_changed {
            self.invalidate_coverage_state();
            if self.use_constrained_look {
                self.coverage_reclamp_after = Some(Instant::now() + COVERAGE_RECLAMP_DEBOUNCE);
            } else {
                self.coverage_reclamp_after = None;
            }
        } else if self.coverage_reclamp_after.is_none() {
            self.clamp_targets_nonblocking();
        }
        self.sync_schedule();
        Ok(())
    }

    fn finish_calibration_edit(&mut self, app: &RecoApp) {
        app.set_cal_dirty(true);
        self.sync_calibration_controls(app);
        field_editor::sync(self, app);
        app.set_status_text("Calibration updated".into());
        self.sync_schedule();
    }

    fn report_calibration_error(&mut self, app: &RecoApp, error: impl std::fmt::Display) {
        self.sync_calibration_controls(app);
        self.toasts
            .push(Severity::Error, "Calibration unchanged", error.to_string());
        self.sync_toasts(app);
    }

    fn apply_lens_profile(
        &mut self,
        app: &RecoApp,
        profile: &reco_core::calibration::Lens,
        side: &str,
    ) -> bool {
        let Some(cal) = self.editor_calibration() else {
            return false;
        };
        let lenses = cal
            .lenses
            .iter()
            .enumerate()
            .map(|(index, lens)| {
                if (side == "left" && index != 0) || (side == "right" && index != 1) {
                    return Ok(lens.clone());
                }
                let mut scaled = profile.rescaled(lens.width, lens.height)?;
                scaled.correction = lens.correction;
                Ok(scaled)
            })
            .collect::<Result<Vec<_>, reco_core::calibration::CalibrationError>>();
        match lenses {
            Ok(lenses) => self.edit_calibration(app, |cal| cal.lenses = lenses),
            Err(error) => {
                self.report_calibration_error(app, error);
                false
            }
        }
    }

    fn sync_calibration_controls(&self, app: &RecoApp) {
        let Some(cal) = self.editor_calibration() else {
            return;
        };
        if let Some(rig) = cal.projection.camera_rig()
            && let Some(sep) = rig.dual_yaw_separation_rad()
        {
            app.set_cal_intersect((sep as f32).to_degrees());
            app.set_cal_x_ty((rig.cameras[1].axis_pitch_rad() as f32).to_degrees());
        }
        app.set_cal_camera_axis_offset((cal.framing.yaw as f32).to_degrees());
        app.set_rig_tilt((cal.framing.tilt as f32).to_degrees());
        app.set_rig_roll((cal.framing.roll as f32).to_degrees());
        app.set_blend_width(cal.projection.blend_width());
        app.set_seam_offset(cal.projection.seam_offset());
        app.set_lens_correction_amount(cal.lenses[0].correction);
        app.set_sync_offset_ms(format_sync_offset_ms(cal.sync_offset_us).into());
        let has_seam = cal.projection.has_seam();
        let stream_count = cal.projection.camera_count();
        let has_lens = cal.projection.camera_rig().is_some();
        let has_two_cam_rig = cal
            .projection
            .camera_rig()
            .is_some_and(|r| r.cameras.len() == 2);
        let lens_preview_available = supports_lens_preview(cal);
        app.set_has_seam(has_seam);
        app.set_stream_count(stream_count as i32);
        app.set_has_lens(has_lens);
        app.set_has_two_cam_rig(has_two_cam_rig);
        app.set_lens_preview_available(lens_preview_available);
        if !has_seam {
            app.set_show_seam_line(false);
        }
        if !has_two_cam_rig {
            app.set_lens_selected_camera("left".into());
            app.set_lens_preview_side("left".into());
        }
        if !lens_preview_available {
            app.set_lens_preview_active(false);
            app.set_lens_preview_side("left".into());
        }
        if !(stream_count == 2 && has_two_cam_rig) {
            app.set_export_replay_enabled(false);
        }
        set_lens_sliders(app, &cal.lenses);
    }

    fn set_lens_profile_for_side(&mut self, side: &str, id: String) {
        match side {
            "left" => self.lens_profile_ids[0] = Some(id),
            "right" => self.lens_profile_ids[1] = Some(id),
            _ => self.lens_profile_ids = [Some(id.clone()), Some(id)],
        }
    }

    fn calibration_inputs(&self) -> Option<(reco_io::FileInput, reco_io::FileInput)> {
        let left = self
            .left_input
            .clone()
            .or_else(|| self.left_path.clone().map(reco_io::FileInput::single))?;
        let right = self
            .right_input
            .clone()
            .or_else(|| self.right_path.clone().map(reco_io::FileInput::single))?;
        Some((left, right))
    }

    fn calibration_save_metadata(&self) -> reco_core::calibration::CalibrationMetadata {
        let mut source_footage = Vec::new();
        let push_input = |input: &Option<reco_io::FileInput>,
                          fallback: &Option<PathBuf>,
                          out: &mut Vec<String>| {
            if let Some(input) = input {
                for path in input.segments() {
                    out.push(display_name(path));
                }
            } else if let Some(path) = fallback {
                out.push(display_name(path));
            }
        };
        push_input(&self.left_input, &self.left_path, &mut source_footage);
        push_input(&self.right_input, &self.right_path, &mut source_footage);
        if source_footage.is_empty()
            && let Some(existing) = self.calibration.as_ref().and_then(|c| c.metadata.as_ref())
        {
            source_footage = existing.source_footage.clone();
        }
        let mono = self
            .calibration
            .as_ref()
            .is_some_and(|c| c.projection.camera_count() == 1);
        let lens_profile_id = format_lens_profile_ids(&self.lens_profile_ids, mono);
        reco_io::calibration_archive::metadata_now(lens_profile_id, source_footage)
    }

    /// Write the current (edited) calibration back to disk with metadata and archive history.
    fn save_calibration(&mut self) -> Result<(), String> {
        let (Some(cal), Some(path)) = (&self.calibration, &self.calibration_path) else {
            return Err("No calibration or path to save".into());
        };
        let metadata = self.calibration_save_metadata();
        let saved = reco_io::calibration_archive::save_with_archive(cal, path, metadata)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        let path_display = path.display().to_string();
        if let Some(bridge) = self.bridge.as_mut() {
            let _ = bridge
                .session_mut()
                .update_calibration_preview(saved.clone());
        }
        self.calibration = Some(saved);
        log::info!("Saved calibration to {path_display}");
        Ok(())
    }

    /// Select only the physical input streams consumed by the calibration.
    fn selected_inputs(&self, cal: &Calibration) -> Option<Vec<reco_io::FileInput>> {
        match cal.projection.camera_count() {
            1 => Some(vec![self.left_input.clone()?]),
            2 => Some(vec![self.left_input.clone()?, self.right_input.clone()?]),
            _ => None,
        }
    }

    /// Rebuild preview from the accepted document when its inputs and GPU are ready.
    fn try_init(&mut self) -> Result<bool, String> {
        let Some(cal) = self.calibration.clone() else {
            return Ok(false);
        };
        if self.selected_inputs(&cal).is_none() || self.shared_gpu.is_none() {
            return Ok(false);
        }
        self.init_preview(&cal, None)?;
        Ok(true)
    }

    /// Load a document without discarding the accepted calibration on read or preview failure.
    ///
    /// Note that post-validation preview failures release the previous preview pipeline
    /// before attempting to open the replacement, while keeping `self.calibration` unchanged.
    fn load_calibration(&mut self, path: PathBuf) -> Result<bool, String> {
        let cal =
            Calibration::from_file(&path).map_err(|e| format!("Calibration load error: {e}"))?;
        if cal.projection.camera_count() > 2 {
            return Err(format!(
                "This calibration uses {} cameras, which the desktop GUI does not support yet (max 2). Use the `reco stitch` CLI instead.",
                cal.projection.camera_count()
            ));
        }
        let loaded_profile_ids = parse_lens_profile_ids(
            cal.metadata
                .as_ref()
                .and_then(|m| m.lens_profile_id.as_deref()),
        );
        let ready = (self.selected_inputs(&cal).is_some() || self.playback.is_live())
            && self.shared_gpu.is_some();
        if ready {
            self.init_with_calibration(cal)?;
        } else {
            self.unload_pipeline();
            if !supports_lens_preview(&cal) {
                self.lens_preview_active = false;
                self.lens_preview_side = "left".into();
            } else if cal.projection.camera_count() == 1 {
                self.lens_preview_side = "left".into();
            }
            if !cal.projection.has_seam() {
                self.show_seam_line = false;
            }
            self.cal_baseline = Some(cal.clone());
            self.calibration = Some(cal);
        }
        self.lens_profile_ids = loaded_profile_ids;
        self.calibration_path = Some(path);
        Ok(ready)
    }

    /// Initialize preview from a calibration result (no file needed).
    fn init_with_calibration(&mut self, cal: Calibration) -> Result<(), String> {
        self.init_preview(&cal, None)?;
        self.cal_baseline = Some(cal.clone());
        self.calibration = Some(cal);
        Ok(())
    }

    /// Replace playback and rendering together without changing the document or reset baseline.
    fn init_preview(&mut self, cal: &Calibration, start_frame: Option<u64>) -> Result<(), String> {
        if self.playback.is_live() {
            let sizes = self
                .playback
                .source_sizes()
                .ok_or("No input dimensions")?
                .to_vec();
            if sizes.len() != cal.projection.camera_count() {
                return Err(
                    "Disconnect live inputs before changing the input stream count.".into(),
                );
            }
            self.validate_preview_calibration(cal)?;
            // Release the previous GPU bridge before building its replacement
            // so peak VRAM does not hold two sessions simultaneously.
            let _ = self.stop_recording();
            self.field_editor = None;
            self.displayed_view = None;
            self.bridge = None;
            self.poll_shared_gpu();

            let bridge = match self.build_bridge(cal, sizes) {
                Ok(bridge) => bridge,
                Err(err) => {
                    self.release_preview_resources();
                    return Err(err);
                }
            };
            if !supports_lens_preview(cal) {
                self.lens_preview_active = false;
                self.lens_preview_side = "left".into();
            } else if cal.projection.camera_count() == 1 {
                self.lens_preview_side = "left".into();
            }
            if !cal.projection.has_seam() {
                self.show_seam_line = false;
            }
            self.bridge = Some(bridge);
            self.render_error_throttle.reset();
            self.reset_view();
            return Ok(());
        }
        let inputs = self
            .selected_inputs(cal)
            .ok_or("Select the calibration's video inputs")?;

        self.validate_preview_calibration(cal)?;
        let sync = cal
            .frame_sync()
            .map_err(|e| format!("Invalid calibration sync: {e}"))?;

        self.release_preview_resources();

        let mut playback = Playback::new();
        playback
            .open(
                &inputs,
                self.shared_gpu.as_ref(),
                sync,
                &self.decoder_cleanup,
            )
            .map_err(|e| format!("Video open error: {e}"))?;

        if let Some(frame) = start_frame.filter(|&frame| frame > 0) {
            playback
                .seek_frame(frame)
                .map_err(|error| error.to_string())?;
            playback
                .advance_blocking()
                .map_err(|error| error.to_string())?;
        }

        let source_sizes = playback
            .source_sizes()
            .ok_or("No input dimensions")?
            .to_vec();

        let mut bridge = self.build_bridge(cal, source_sizes)?;
        playback
            .prepare_preview(bridge.session_mut())
            .map_err(|e| e.to_string())?;

        self.cancel_calibration();
        if !supports_lens_preview(cal) {
            self.lens_preview_active = false;
            self.lens_preview_side = "left".into();
        } else if cal.projection.camera_count() == 1 {
            self.lens_preview_side = "left".into();
        }
        if !cal.projection.has_seam() {
            self.show_seam_line = false;
        }
        self.playback = playback;
        self.bridge = Some(bridge);
        self.export_preview = None;
        self.reset_view();
        Ok(())
    }

    /// Release preview resources and pending work while retaining the selected paths and calibration document.
    fn unload_pipeline(&mut self) {
        self.network.active = None;
        self.field_editor = None;
        self.displayed_view = None;
        let _ = self.stop_recording();
        self.reset_pipeline();
    }

    fn start_recording(&mut self, codec: &str, quality: &str) -> Result<PathBuf, String> {
        let (rec_w, rec_h) = self
            .bridge
            .as_ref()
            .ok_or("No pipeline")?
            .session()
            .delivery_dims();
        let fps_r = self.playback.fps_rational().unwrap_or_else(|| {
            let fps = self.playback.fps();
            if fps.is_finite() && fps > 0.0 {
                (fps.round().max(1.0) as i32, 1)
            } else {
                (30, 1)
            }
        });

        let epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let folder = self
            .user_settings
            .recording_folder
            .as_ref()
            .filter(|p| p.is_dir())
            .cloned()
            .or_else(|| {
                self.left_path
                    .as_ref()
                    .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            })
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let folder = std::fs::canonicalize(&folder).unwrap_or(folder);
        let path = folder.join(format!("reco_recording_{epoch}.mp4"));

        if self.use_constrained_look {
            self.coverage_reclamp_after = None;
            let _ = self.poll_coverage_worker();
            if !self.clamp_targets() || !self.can_deliver_recording_frame() {
                return Err(
                    "Coverage is unavailable for the current calibration; fix geometry or disable constrained look before recording."
                        .into(),
                );
            }
        }

        let source_color = self.playback.color_metadata();
        let config = reco_io::ffmpeg::encoder::EncoderConfig {
            codec: Some(codec.parse::<reco_io::output::Codec>()?),
            quality: quality.parse()?,
            color_metadata: if source_color.is_hdr() {
                reco_io::ffmpeg::ColorMetadata::sdr_bt709()
            } else {
                source_color
            },
            low_latency: true,
            ..Default::default()
        };
        let encoder = reco_io::ffmpeg::encoder::VideoEncoder::open_rendered(
            &path, rec_w, rec_h, fps_r, &config,
        )
        .map_err(|e| format!("Failed to start recording: {e}"))?;
        let enc_name = encoder.encoder_name().to_owned();

        let bridge = self.bridge.as_mut().ok_or("No pipeline")?;
        if fps_r.1 > 0 {
            bridge
                .session_mut()
                .set_nominal_fps(f64::from(fps_r.0) / f64::from(fps_r.1));
        }
        if let Err(e) = bridge.session_mut().add_sink(
            Box::new(encoder),
            reco_core::session::SinkOptions::threaded(4),
        ) {
            let _ = std::fs::remove_file(&path);
            return Err(format!("Failed to attach recording sink: {e}"));
        }

        log::info!(
            "Recording started: {} ({enc_name}, {codec}/{quality})",
            path.display()
        );

        self.lens_preview_active = false;
        self.preview_dirty = true;
        self.recording_clock = Some(RecordingClock::start());
        self.recording_error = None;
        self.recording_path = Some(path.clone());
        self.recording_owns_file = true;
        self.recording_frames = 0;
        Ok(path)
    }

    fn stop_recording(&mut self) -> Option<Result<(PathBuf, u64), String>> {
        let path = self.recording_path.take();
        let owns_file = std::mem::replace(&mut self.recording_owns_file, false);
        let clock = self.recording_clock.take();
        self.recording_error = None;

        let mut finish_err: Option<String> = None;
        if let Some(mut clock) = clock
            && !self.lens_preview_active
            && clock.elapsed_since_last() >= Duration::from_millis(50)
            && self.playback.preview().is_some()
            && self
                .bridge
                .as_ref()
                .is_some_and(|bridge| bridge.session().has_sinks())
        {
            if self.use_constrained_look
                && (!self.can_deliver_recording_frame() || self.pose.has_pending_input())
            {
                self.coverage_reclamp_after = None;
                let _ = self.poll_coverage_worker();
                let _ = self.clamp_targets();
            } else if !self.use_constrained_look {
                let _ = self.clamp_targets();
            }
            if self.can_deliver_recording_frame() {
                let pose = self.pose.current_pose();
                if let Some(frame) = self.playback.preview()
                    && let Some(bridge) = self.bridge.as_mut()
                    && bridge.session().has_sinks()
                {
                    match bridge.session_mut().render_prepared_frame(
                        frame,
                        pose,
                        Some(clock.next_pts_us()),
                    ) {
                        Ok(()) => self.recording_frames += 1,
                        Err(e) => finish_err = Some(e.to_string()),
                    }
                }
            }
        }

        if let Some(bridge) = self.bridge.as_mut()
            && bridge.session().has_sinks()
            && let Err(e) = bridge.session_mut().finish_sinks()
            && finish_err.is_none()
        {
            finish_err = Some(e.to_string());
        }

        let frames = self.recording_frames;
        self.recording_frames = 0;
        let path = path?;
        Some(match finish_err {
            Some(err) => {
                if frames == 0 && owns_file {
                    let _ = std::fs::remove_file(&path);
                }
                log::error!("Recording stopped with error ({frames} frames): {err}");
                Err(err)
            }
            None if frames == 0 => {
                if owns_file {
                    let _ = std::fs::remove_file(&path);
                    log::warn!(
                        "Recording stopped with 0 frames; removed empty output {}",
                        path.display()
                    );
                } else {
                    log::warn!("Recording stopped with 0 frames");
                }
                Err("No frames were recorded.".into())
            }
            None => {
                log::info!("Recording stopped: {frames} frames to {}", path.display());
                Ok((path, frames))
            }
        })
    }

    fn is_recording(&self) -> bool {
        self.recording_path.is_some()
            || self
                .bridge
                .as_ref()
                .is_some_and(|bridge| bridge.session().has_sinks())
    }

    /// Whether the active pose is certified for recording delivery under constrained look.
    fn can_deliver_recording_frame(&self) -> bool {
        if !self.use_constrained_look {
            return true;
        }
        let Some(bridge) = self.bridge.as_ref() else {
            return false;
        };
        let session = bridge.session();
        session.constrained_look() && self.pose.is_certified(session)
    }

    fn clear_coverage_worker_error_status(&mut self) {
        if self.coverage_worker_error_status_active
            || self.coverage_worker_error_status_update == Some(true)
        {
            self.coverage_worker_error_status_update = Some(false);
        }
    }

    fn invalidate_coverage_state(&mut self) {
        self.coverage_worker.invalidate();
        self.coverage_build_requested = None;
        self.coverage_panic_retry_rev = None;
        self.coverage_worker_failed_rev = None;
        self.clear_coverage_worker_error_status();
    }

    fn sync_coverage_status(&mut self, app: &RecoApp) {
        const WORKER_ERROR_STATUS: &str = "Coverage unavailable: background worker crashed; edit geometry or toggle Constrained Look to retry.";
        if let Some(show) = self.coverage_worker_error_status_update.take() {
            if show {
                app.set_status_text(WORKER_ERROR_STATUS.into());
                self.coverage_worker_error_status_active = true;
            } else {
                if self.coverage_worker_error_status_active
                    && app.get_status_text().as_str() == WORKER_ERROR_STATUS
                {
                    app.set_status_text("".into());
                }
                self.coverage_worker_error_status_active = false;
            }
        }
    }

    fn schedule_coverage_build(&mut self) {
        if !self.use_constrained_look {
            return;
        }
        let Some(bridge) = self.bridge.as_ref() else {
            return;
        };
        let session = bridge.session();
        if session.is_coverage_ready() || session.has_coverage_error() {
            self.coverage_build_requested = None;
            if session.is_coverage_ready() {
                self.clear_coverage_worker_error_status();
            }
            return;
        }
        let rev = session.coverage_revision();
        if self
            .coverage_build_requested
            .is_some_and(|(req_rev, _)| req_rev == rev)
            || self.coverage_worker_failed_rev == Some(rev)
        {
            return;
        }
        let (width, height) = bridge.viewport_size();
        let cal = session.calibration();
        let pose = self.pose.target_pose();
        let req_id = self
            .coverage_worker
            .request(cal, ViewportSize { width, height }, pose);
        self.coverage_build_requested = Some((rev, req_id));
    }

    fn poll_coverage_worker(&mut self) -> bool {
        let done = match self.coverage_worker.poll() {
            coverage_worker::CoveragePoll::Pending => return false,
            coverage_worker::CoveragePoll::WorkerPanicked(failed_req_id) => {
                let Some(bridge) = self.bridge.as_ref() else {
                    self.coverage_build_requested = None;
                    return false;
                };
                let session = bridge.session();
                let rev = session.coverage_revision();
                // Ignore stale panics from superseded revisions/requests so they never consume
                // the current revision's retry budget.
                if self.coverage_build_requested != Some((rev, failed_req_id)) {
                    return false;
                }
                self.coverage_build_requested = None;
                if !self.use_constrained_look
                    || session.is_coverage_ready()
                    || session.has_coverage_error()
                {
                    return false;
                }
                if self.coverage_panic_retry_rev != Some(rev) {
                    log::warn!(
                        "Coverage worker panicked for revision {rev}; scheduling bounded retry"
                    );
                    self.coverage_panic_retry_rev = Some(rev);
                    self.schedule_coverage_build();
                } else if self.coverage_worker_failed_rev != Some(rev) {
                    log::error!(
                        "Coverage worker panicked again for revision {rev}; leaving coverage unavailable"
                    );
                    self.coverage_worker_failed_rev = Some(rev);
                    self.toasts.push(
                        Severity::Error,
                        "Coverage unavailable",
                        "Background coverage worker crashed repeatedly; constrained look is unavailable until geometry or viewport changes.",
                    );
                    self.coverage_worker_error_status_update = Some(true);
                    self.coverage_error_reported = true;
                    self.preview_dirty = true;
                }
                return false;
            }
            coverage_worker::CoveragePoll::Ready(done) => *done,
        };
        let installed = self
            .bridge
            .as_mut()
            .is_some_and(|bridge| bridge.session_mut().install_coverage(done.prepared));
        if !installed {
            return false;
        }
        self.coverage_build_requested = None;
        self.coverage_panic_retry_rev = None;
        self.coverage_worker_failed_rev = None;
        self.clear_coverage_worker_error_status();
        if self.use_constrained_look {
            if let Some(fitted) = done.fitted_pose
                && self.pose.current_pose() == done.requested_pose
                && self.pose.target_pose() == done.requested_pose
            {
                self.pose.set_pose(fitted);
            }
            self.clamp_targets();
        }
        self.preview_dirty = true;
        true
    }

    fn is_coverage_clamp_deferred(&mut self) -> bool {
        match self.coverage_reclamp_after {
            Some(deadline) if Instant::now() < deadline => true,
            Some(_) => {
                self.coverage_reclamp_after = None;
                false
            }
            None => false,
        }
    }

    /// Redraw the accepted frame, preparing a new selection when one is available.
    fn render_current(&mut self) -> Option<slint::Image> {
        let session = self.bridge.as_mut()?.session_mut();
        if let Err(e) = self.playback.prepare_preview(session) {
            if let Some(emit) = self
                .render_error_throttle
                .record_args(format_args!("Preview preparation failed: {e}"))
            {
                log::error!("Preview preparation failed: {e}{}", emit.suffix());
            }
            return None;
        }
        if !self.lens_preview_active {
            let _ = self.poll_coverage_worker();
            // Never emit a quick-recorded frame with an unconstrained or unverified pose
            // (including after a view reset or while coverage is deferred/rebuilding).
            if self.is_recording()
                && self.use_constrained_look
                && !self.can_deliver_recording_frame()
            {
                self.coverage_reclamp_after = None;
                if !self.clamp_targets() {
                    return None;
                }
            } else if !self.is_coverage_clamp_deferred() {
                let already_certified_settling = self.pose.is_settling()
                    && self
                        .bridge
                        .as_ref()
                        .is_some_and(|bridge| self.pose.is_certified(bridge.session()));
                if !already_certified_settling && !self.clamp_targets_nonblocking() {
                    return None;
                }
            }
        }
        let frame = self.playback.preview()?;

        // Lens preview mode: render single camera flat
        if self.lens_preview_active {
            let bridge = self.bridge.as_mut()?;
            let cal = bridge.session().calibration();
            if !supports_lens_preview(cal) {
                return None;
            }
            let camera = usize::from(
                self.lens_preview_side == "right" && cal.projection.camera_count() >= 2,
            );
            let source_size = frame
                .displayed_size(camera)
                .or_else(|| bridge.session().source_sizes().get(camera).copied())?;
            let size = capped_lens_preview_size(source_size, bridge.viewport_size());
            let params = cal.lenses.get(camera)?.clone();
            return match bridge.render_lens_preview(frame, camera, size, &params) {
                Ok(img) => {
                    self.render_error_throttle.reset();
                    Some(img)
                }
                Err(e) => {
                    if let Some(emit) = self
                        .render_error_throttle
                        .record_args(format_args!("Lens preview error: {e}"))
                    {
                        log::error!("Lens preview error: {e}{}", emit.suffix());
                    }
                    None
                }
            };
        }

        let pose = self.pose.current_pose();
        let recording = self.is_recording();
        let deliver_recording = recording && self.can_deliver_recording_frame();
        let pts_us = if deliver_recording {
            self.recording_clock
                .as_mut()
                .map(RecordingClock::next_pts_us)
        } else {
            None
        };
        let bridge = self.bridge.as_mut()?;

        let render_result = if deliver_recording {
            bridge.render_frame(frame, pose, pts_us)
        } else {
            bridge.render_preview_only(frame, pose)
        };
        match render_result {
            Ok(img) => {
                self.render_error_throttle.reset();
                if deliver_recording && pts_us.is_some() {
                    self.recording_frames += 1;
                }
                Some(img)
            }
            Err(e) => {
                if deliver_recording {
                    log::error!("Recording render error: {e}");
                    self.recording_clock = None;
                    self.recording_error = Some(e.to_string());
                } else if let Some(emit) = self
                    .render_error_throttle
                    .record_args(format_args!("Render error: {e}"))
                {
                    log::error!("Render error: {e}{}", emit.suffix());
                }
                None
            }
        }
    }

    /// Accumulate a pixel-space pan delta into pending `PoseControl` input.
    /// Coverage clamping is coalesced to once per rendered frame in `resolve_camera()`.
    fn apply_pan(&mut self, dx_px: f32, dy_px: f32, width: f32, height: f32) {
        let Some(bridge) = &self.bridge else { return };
        let height = displayed_image_height(width, height, bridge.viewport_size());
        self.coverage_reclamp_after = None;
        self.pose.apply_drag(dx_px, dy_px, height);
        // Paused playback still needs a redraw after input.
        self.preview_dirty = true;
        self.sync_schedule();
    }

    /// Accumulate a FOV delta in degrees into pending input; clamped on the next frame.
    fn apply_zoom(&mut self, delta_deg: f32) {
        self.coverage_reclamp_after = None;
        self.pose
            .apply_intent(ControlIntent::DeltaFovDeg(delta_deg));
        self.preview_dirty = true;
        self.sync_schedule();
    }

    /// Set the slider's pending absolute FOV; clamped on the next frame.
    fn set_fov(&mut self, fov_deg: f32) {
        self.coverage_reclamp_after = None;
        self.pose.apply_intent(ControlIntent::SetFovDeg(fov_deg));
        self.preview_dirty = true;
        self.sync_schedule();
    }

    /// Refit input after geometry changes, reporting whether a redraw is needed.
    fn resolve_camera(&mut self) -> bool {
        let before = self.pose.current_pose();
        let installed = self.poll_coverage_worker();
        if self.is_coverage_clamp_deferred() {
            return installed;
        }
        self.resolve_targets_nonblocking(false);
        let after = self.pose.current_pose();

        let yaw_changed = (before.yaw - after.yaw).abs() > f32::EPSILON;
        let pitch_changed = (before.pitch - after.pitch).abs() > f32::EPSILON;
        let fov_changed = before.fov_degrees != after.fov_degrees;

        // FOV rides the pose into every render_frame call, so no cached
        // push is needed here - the render can never see a stale value.
        installed || yaw_changed || pitch_changed || fov_changed
    }

    fn set_sync_offset_ms(&mut self, app: &RecoApp, raw: &str) -> bool {
        if self.playback.is_live() {
            self.sync_calibration_controls(app);
            return false;
        }
        let offset_us = match parse_sync_offset_ms(raw) {
            Ok(us) => us,
            Err(error) => {
                self.sync_calibration_controls(app);
                self.toasts
                    .push(Severity::Error, "Invalid sync offset", error);
                self.sync_toasts(app);
                return false;
            }
        };
        let mut playback = None;
        if let Some(inputs) = self
            .calibration
            .as_ref()
            .and_then(|cal| self.selected_inputs(cal))
            .filter(|inputs| inputs.len() == 2)
            && let Some(bridge) = self.bridge.as_mut()
        {
            let drift_ppm = self.calibration.as_ref().map_or(0.0, |c| c.sync_drift_ppm);
            let mut candidate = Playback::new();
            let result = (|| -> Result<(), String> {
                let sync = reco_core::calibration::FrameSync::new(offset_us, drift_ppm)
                    .map_err(|error| error.to_string())?;
                candidate
                    .open(
                        &inputs,
                        self.shared_gpu.as_ref(),
                        sync,
                        &self.decoder_cleanup,
                    )
                    .map_err(|error| error.to_string())?;
                let target = self.playback.frame_index().saturating_sub(1);
                if target > 0 && candidate.total_frames().is_some_and(|total| target < total) {
                    candidate
                        .seek_frame(target)
                        .map_err(|error| error.to_string())?;
                    candidate
                        .advance_blocking()
                        .map_err(|error| error.to_string())?;
                }
                candidate
                    .prepare_preview(bridge.session_mut())
                    .map_err(|error| error.to_string())
            })();
            if let Err(error) = result {
                self.sync_calibration_controls(app);
                self.toasts.push(Severity::Error, "Sync unchanged", error);
                self.sync_toasts(app);
                return false;
            }
            playback = Some(candidate);
        }
        if !self.edit_calibration(app, |cal| cal.sync_offset_us = offset_us) {
            return false;
        }
        if let Some(playback) = playback {
            self.playback = playback;
            app.set_playing(false);
        }
        true
    }

    /// Reopen reordered inputs with the existing renderer.
    fn reopen_source(&mut self) -> Result<(), String> {
        let Some(cal) = self.calibration.as_ref() else {
            return Ok(());
        };
        let Some(inputs) = self.selected_inputs(cal) else {
            return Ok(());
        };
        let Some(bridge) = self.bridge.as_mut() else {
            return Ok(());
        };
        let sync = cal.frame_sync().map_err(|error| error.to_string())?;
        let mut candidate = Playback::new();
        candidate
            .open(
                &inputs,
                self.shared_gpu.as_ref(),
                sync,
                &self.decoder_cleanup,
            )
            .map_err(|error| error.to_string())?;
        candidate
            .prepare_preview(bridge.session_mut())
            .map_err(|error| error.to_string())?;
        self.playback = candidate;
        self.preview_dirty = true;
        self.sync_schedule();
        Ok(())
    }

    fn reorder_segment(&mut self, app: &RecoApp, left: bool, from: usize, to: usize) {
        let input = if left {
            &mut self.left_input
        } else {
            &mut self.right_input
        };
        let Some(input) = input else {
            return;
        };
        if !input.reorder(from, to) {
            return;
        }
        let first = input.first().to_path_buf();
        let label = input_label(input);
        if let Err(error) = self.reopen_source() {
            let input = if left {
                &mut self.left_input
            } else {
                &mut self.right_input
            };
            if let Some(input) = input {
                input.reorder(to, from);
            }
            self.toasts
                .push(Severity::Error, "Could not reopen reordered inputs", error);
            self.sync_toasts(app);
            return;
        }

        self.cancel_calibration();
        self.clear_review_calibration(app);
        if left {
            self.left_path = Some(first);
            app.set_left_path(label.into());
        } else {
            self.right_path = Some(first);
            app.set_right_path(label.into());
        }
        app.set_playing(self.playback.state() == PlayState::Playing);
        sync_segments(self, app);
    }

    /// Restore the calibrated world-space rest direction as render-space input.
    fn reset_view(&mut self) {
        self.coverage_reclamp_after = None;
        self.pose = preview_pose_control(self.bridge.as_ref().map(|bridge| bridge.session()));
        self.last_pose_resolve = None;
        self.preview_dirty = true;
        self.sync_schedule();
    }

    /// Fit input through coverage when already ready, or schedule a background build
    /// without blocking the UI thread.
    fn clamp_targets_nonblocking(&mut self) -> bool {
        self.resolve_targets_nonblocking(true)
    }

    fn resolve_targets_nonblocking(&mut self, immediate: bool) -> bool {
        let Some(bridge) = self.bridge.as_ref() else {
            return false;
        };
        let session = bridge.session();
        if !self.use_constrained_look || session.is_coverage_ready() || session.has_coverage_error()
        {
            return self.resolve_pose_with_mode(immediate);
        }
        self.schedule_coverage_build();
        // Keep pending unconstrained user input out of current_pose while
        // quick recording is active; render_current resolves coverage before
        // emitting a recorded frame.
        if !self.is_recording() {
            self.pose.set_pose(self.pose.target_pose());
        }
        true
    }

    /// Accept the render-space input through the session immediately, discarding blocked deltas.
    fn clamp_targets(&mut self) -> bool {
        self.resolve_pose_with_mode(true)
    }

    fn resolve_pose_with_mode(&mut self, immediate: bool) -> bool {
        let Some(bridge) = self.bridge.as_mut() else {
            return false;
        };
        let session = bridge.session_mut();
        session.set_constrained_look(self.use_constrained_look);
        let dt = if !immediate && self.pose.config().smoothing_seconds > 0.0 {
            let now = Instant::now();
            let dt = self.last_pose_resolve.map_or(1.0 / 60.0, |prev| {
                now.duration_since(prev).as_secs_f32().clamp(1e-4, 0.1)
            });
            self.last_pose_resolve = Some(now);
            Some(dt)
        } else {
            self.last_pose_resolve = None;
            None
        };
        match self.pose.resolve(session, dt) {
            Ok(_) => {
                self.coverage_error_reported = false;
                if session.is_coverage_ready() {
                    self.coverage_panic_retry_rev = None;
                    self.coverage_worker_failed_rev = None;
                    self.clear_coverage_worker_error_status();
                }
            }
            Err(error) => {
                if !self.coverage_error_reported {
                    log::error!("Cannot fit preview: {error}");
                    self.toasts
                        .push(Severity::Error, "Coverage unavailable", error.to_string());
                    self.coverage_error_reported = true;
                }
                // Valid geometry remains editable even when no covered viewport exists;
                // recording delivery is gated separately by `can_deliver_recording_frame`.
                self.pose.set_pose(self.pose.target_pose());
            }
        }
        true
    }

    /// Seek by a relative number of seconds (positive = forward).
    fn seek_relative(&mut self, secs: f32) -> Result<(), String> {
        let fps = self.playback.fps();
        let total = self.playback.total_frames().unwrap_or(0);
        if fps <= 0.0 || total == 0 || !secs.is_finite() {
            return Ok(());
        }
        let current = self.playback.requested_frame();
        let delta = (secs as f64 * fps).round() as i64;
        let target = current.saturating_add_signed(delta).min(total - 1);
        self.playback.seek_frame(target).map_err(|e| e.to_string())
    }
}

fn begin_file_dialog<T, F, B, A>(
    state: &Rc<RefCell<AppState>>,
    app_weak: &slint::Weak<RecoApp>,
    build: B,
    apply: A,
) where
    T: Send + 'static,
    F: Future<Output = Option<T>> + Send + 'static,
    B: FnOnce() -> F,
    A: FnOnce(T, &Rc<RefCell<AppState>>, &slint::Weak<RecoApp>) + Send + 'static,
{
    let (tx, rx) = std::sync::mpsc::channel();
    let bg_wake = {
        let mut s = state.borrow_mut();
        if s.file_dialog_open {
            if let Some(app) = app_weak.upgrade() {
                app.set_status_text("Finish the current file selection first".into());
            }
            return;
        }
        s.file_dialog_open = true;
        s.file_dialog_rx = Some(rx);
        s.bg_wake.clone()
    };
    // Mirror into Slint: raises the modal-guard overlay that blocks
    // pointer input while the (unparented, non-modal) picker is up.
    if let Some(app) = app_weak.upgrade() {
        app.set_file_dialog_open(true);
    }

    let task = build();
    std::thread::spawn(move || {
        let _wake_guard = WakeOnDrop(bg_wake);
        let tx = tx;
        let action = pollster::block_on(task).map(|selection| {
            Box::new(SelectedFileDialog { selection, apply }) as Box<dyn FileDialogAction>
        });
        if tx.send(action).is_err() {
            log::debug!("File dialog result dropped because the GUI closed");
        }
    });
}

fn poll_file_dialog(state: &Rc<RefCell<AppState>>, app_weak: &slint::Weak<RecoApp>) -> bool {
    let action = {
        let mut s = state.borrow_mut();
        let Some(rx) = s.file_dialog_rx.as_ref() else {
            return false;
        };
        match rx.try_recv() {
            Ok(action) => {
                s.file_dialog_rx = None;
                s.file_dialog_open = false;
                action
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => return false,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                s.file_dialog_rx = None;
                s.file_dialog_open = false;
                log::warn!("File dialog worker disconnected before returning a selection");
                None
            }
        }
    };

    // Both delivery and disconnect end the dialog: drop the overlay
    // before applying so the result lands on an interactive UI.
    if let Some(app) = app_weak.upgrade() {
        app.set_file_dialog_open(false);
    }
    if let Some(action) = action {
        action.apply(state, app_weak);
    }
    true
}

fn file_handle_to_path(handle: rfd::FileHandle) -> PathBuf {
    handle.path().to_path_buf()
}

fn file_handles_to_paths(handles: Vec<rfd::FileHandle>) -> Vec<PathBuf> {
    handles.into_iter().map(file_handle_to_path).collect()
}

/// Lens preview renders a single camera stream flat; it is available for 1- or 2-camera
/// `CameraRig` calibrations whose physical streams map 1:1 to logical cameras (not stacked atlases).
fn supports_lens_preview(cal: &Calibration) -> bool {
    cal.projection
        .camera_rig()
        .is_some_and(|r| r.cameras.len() <= 2)
}

const MAX_LENS_PREVIEW_SIZE: (u32, u32) = (1920, 1080);

/// Cap single-camera lens preview output to fit inside the viewport (at most 1920x1080)
/// without upscaling above `source`, preserving the source aspect ratio.
fn capped_lens_preview_size(source: (u32, u32), viewport: (u32, u32)) -> (u32, u32) {
    let (sw, sh) = (source.0.max(1), source.1.max(1));
    let max_w = if viewport.0 > 0 {
        viewport.0.min(MAX_LENS_PREVIEW_SIZE.0)
    } else {
        MAX_LENS_PREVIEW_SIZE.0
    };
    let max_h = if viewport.1 > 0 {
        viewport.1.min(MAX_LENS_PREVIEW_SIZE.1)
    } else {
        MAX_LENS_PREVIEW_SIZE.1
    };
    if sw <= max_w && sh <= max_h {
        return (sw, sh);
    }
    let scale = (f64::from(max_w) / f64::from(sw)).min(f64::from(max_h) / f64::from(sh));
    let w = ((f64::from(sw) * scale).round() as u32).clamp(1, max_w);
    let h = ((f64::from(sh) * scale).round() as u32).clamp(1, max_h);
    (w, h)
}

/// Seed the Slint lens-tune sliders and their display ranges from a
/// pair of baseline `Lens`. Called after auto-calibrate completes
/// and on Reset Lens. Ranges are chosen wide enough for meaningful
/// manual tuning (fx/fy: +/-15%, cx/cy: +/-10% of image dim) but tight
/// enough that the slider granularity is useful.
fn set_lens_sliders(app: &RecoApp, lenses: &[reco_core::calibration::Lens]) {
    let Some(left) = lenses.first() else { return };
    // Ranges are computed from the left camera's baseline. In stereo
    // rigs the two lenses are typically matched models, so a single
    // range keeps the UI simpler. If the cameras ever differ materially
    // this can be revisited.
    let f_baseline = left.fx.max(left.fy);
    let fx_span = (f_baseline * 0.15).max(5.0);
    let w = left.width.max(1) as f64;
    let h = left.height.max(1) as f64;
    let cx_span = (w * 0.10).max(5.0);
    let cy_span = (h * 0.10).max(5.0);

    app.set_lens_fx_min((left.fx - fx_span) as f32);
    app.set_lens_fx_max((left.fx + fx_span) as f32);
    app.set_lens_fy_min((left.fy - fx_span) as f32);
    app.set_lens_fy_max((left.fy + fx_span) as f32);
    app.set_lens_cx_min((left.cx - cx_span) as f32);
    app.set_lens_cx_max((left.cx + cx_span) as f32);
    app.set_lens_cy_min((left.cy - cy_span) as f32);
    app.set_lens_cy_max((left.cy + cy_span) as f32);
    app.set_lens_k_range(0.3);

    app.set_lens_left_fx(left.fx as f32);
    app.set_lens_left_fy(left.fy as f32);
    app.set_lens_left_cx(left.cx as f32);
    app.set_lens_left_cy(left.cy as f32);
    app.set_lens_left_k1(left.distortion[0] as f32);
    app.set_lens_left_k2(left.distortion[1] as f32);
    app.set_lens_left_k3(left.distortion[2] as f32);
    app.set_lens_left_k4(left.distortion[3] as f32);

    let Some(right) = lenses.get(1) else { return };
    app.set_lens_right_fx(right.fx as f32);
    app.set_lens_right_fy(right.fy as f32);
    app.set_lens_right_cx(right.cx as f32);
    app.set_lens_right_cy(right.cy as f32);
    app.set_lens_right_k1(right.distortion[0] as f32);
    app.set_lens_right_k2(right.distortion[1] as f32);
    app.set_lens_right_k3(right.distortion[2] as f32);
    app.set_lens_right_k4(right.distortion[3] as f32);
}

/// Human-readable description of how a lens profile was resolved.
fn profile_source_label(info: &LensProfileInfo) -> &'static str {
    match info.source {
        ProfileSource::Estimated => "Stitching estimate",
        ProfileSource::Supplied => "Supplied optics",
    }
}

/// Display the optical provenance reported by the fitter.
fn set_lens_profile_props(
    app: &RecoApp,
    left: Option<LensProfileInfo>,
    right: Option<LensProfileInfo>,
) {
    if let Some(info) = &left {
        app.set_lens_left_camera(info.camera.clone().into());
        app.set_lens_left_source(profile_source_label(info).into());
    } else {
        app.set_lens_left_camera("Unknown".into());
        app.set_lens_left_source("Unknown".into());
    }
    if let Some(info) = &right {
        app.set_lens_right_camera(info.camera.clone().into());
        app.set_lens_right_source(profile_source_label(info).into());
    } else {
        app.set_lens_right_camera("Unknown".into());
        app.set_lens_right_source("Unknown".into());
    }

    app.set_lens_info_available(left.is_some() || right.is_some());
}

fn format_time(frame: u64, fps: f64) -> String {
    if fps <= 0.0 {
        return "0:00".into();
    }
    let total_secs = (frame as f64 / fps) as u64;
    let m = total_secs / 60;
    let s = total_secs % 60;
    format!("{m}:{s:02}")
}

fn sync_frame_display(app: &RecoApp, frame: u64, total: u64, fps: f64) {
    app.set_current_frame(frame as i32);
    app.set_total_frames(total as i32);
    app.set_current_time_text(if app.get_network_active() {
        "LIVE".into()
    } else {
        format_time(frame, fps).into()
    });
    app.set_total_time_text(if app.get_network_active() {
        "".into()
    } else {
        format_time(total, fps).into()
    });
}

fn display_name(path: &std::path::Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

/// Push the current MRU lists into the Slint properties that back the
/// Recent-files dialog. Called at startup and after every file pick.
fn sync_recent_paths(settings: &settings::GuiSettings, app: &RecoApp) {
    fn to_model(paths: &[std::path::PathBuf]) -> slint::ModelRc<slint::SharedString> {
        let v: Vec<slint::SharedString> = paths
            .iter()
            .map(|p| slint::SharedString::from(p.to_string_lossy().as_ref()))
            .collect();
        slint::ModelRc::new(slint::VecModel::from(v))
    }
    app.set_recent_left_paths(to_model(settings.recent_left.entries()));
    app.set_recent_right_paths(to_model(settings.recent_right.entries()));
    app.set_recent_calibration_paths(to_model(settings.recent_calibration.entries()));
}

fn input_label(input: &reco_io::FileInput) -> String {
    if input.is_chained() {
        format!("{} ({} segments)", display_name(input.first()), input.len())
    } else {
        display_name(input.first())
    }
}

/// Push the per-side segment filenames into the Slint left/right-segments
/// models so the Files panel shows what was imported.
fn sync_segments(state: &AppState, app: &RecoApp) {
    fn input_to_names(input: &Option<reco_io::FileInput>) -> Vec<slint::SharedString> {
        input.as_ref().map_or_else(Vec::new, |i| {
            i.segments()
                .iter()
                .map(|p| display_name(p).into())
                .collect()
        })
    }
    app.set_left_segments(slint::ModelRc::new(slint::VecModel::from(input_to_names(
        &state.left_input,
    ))));
    app.set_right_segments(slint::ModelRc::new(slint::VecModel::from(input_to_names(
        &state.right_input,
    ))));
}

/// Keeps any active profiling trace writer open until the GUI exits.
#[must_use]
struct TracingGuard {
    #[cfg(feature = "profiling")]
    _chrome: Option<profiling::Guard>,
}

/// Install the standard tracing subscriber + log bridge (plus opt-in Chrome trace
/// when compiled with `--features profiling` and `RECO_TRACE_PATH` is set).
///
/// Bridges `log::*` calls
/// from reco-core / reco-io / reco-calibrate into tracing so user bug
/// reports arrive as one structured event stream instead of two
/// loggers writing to the same stderr.
fn init_tracing() -> TracingGuard {
    #[cfg(not(debug_assertions))]
    let log_path = logging::log_file_path();
    #[cfg(debug_assertions)]
    let log_path = None;
    init_tracing_with_log_path(log_path)
}

fn init_tracing_with_log_path(log_path: Option<PathBuf>) -> TracingGuard {
    use tracing_subscriber::{EnvFilter, fmt, prelude::*};

    let make_filter = || {
        EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| EnvFilter::new("info,ort::logging=warn"))
    };
    #[cfg(feature = "profiling")]
    let (chrome_layer, guard) = match profiling::maybe_layer() {
        Some((layer, guard)) => (
            Some(layer),
            TracingGuard {
                _chrome: Some(guard),
            },
        ),
        None => (None, TracingGuard { _chrome: None }),
    };
    #[cfg(not(feature = "profiling"))]
    let (chrome_layer, guard): (Option<tracing_subscriber::layer::Identity>, TracingGuard) =
        (None, TracingGuard {});

    if let Some(log_path) = log_path {
        let writer_result =
            logging::RotatingLogWriter::open(log_path.clone(), logging::LOG_MAX_BYTES);
        if let Err(ref e) = writer_result {
            eprintln!(
                "Warning: could not open log file {}: {e}",
                log_path.display()
            );
        }
        if let Ok(writer) = writer_result {
            let writer = Mutex::new(writer);
            // Windows: file only (stderr is detached by windows_subsystem="windows").
            // Mac/Linux: file + stderr (user may launch from terminal).
            #[cfg(target_os = "windows")]
            {
                let _ = tracing_subscriber::registry()
                    .with(chrome_layer)
                    .with(
                        fmt::layer()
                            .with_target(true)
                            .with_level(true)
                            .with_ansi(false)
                            .with_writer(writer)
                            .with_filter(make_filter()),
                    )
                    .try_init();
                return guard;
            }
            #[cfg(not(target_os = "windows"))]
            {
                let _ = tracing_subscriber::registry()
                    .with(chrome_layer)
                    .with(
                        fmt::layer()
                            .with_target(true)
                            .with_level(true)
                            .with_ansi(false)
                            .with_writer(writer)
                            .with_filter(make_filter()),
                    )
                    .with(
                        fmt::layer()
                            .with_target(true)
                            .with_level(true)
                            .with_writer(std::io::stderr)
                            .with_filter(make_filter()),
                    )
                    .try_init();
                eprintln!("Log file: {}", log_path.display());
                return guard;
            }
        }
    }

    let _ = tracing_subscriber::registry()
        .with(chrome_layer)
        .with(
            fmt::layer()
                .with_target(true)
                .with_level(true)
                .with_writer(std::io::stderr)
                .with_filter(make_filter()),
        )
        .try_init();
    guard
}

#[cfg(target_os = "linux")]
fn quiet_libva_info_by_default() {
    if std::env::var_os("LIBVA_MESSAGING_LEVEL").is_none() {
        // SAFETY: Runs at GUI process startup before tracing, GPU, or FFmpeg
        // worker threads are spawned. Callers can still opt back into libva
        // info logs by setting `LIBVA_MESSAGING_LEVEL` explicitly.
        unsafe {
            std::env::set_var("LIBVA_MESSAGING_LEVEL", "1");
        }
    }
}

/// Panic hook: emit panic thread, location, payload, and backtrace as a
/// `tracing::error!` before the default hook runs, so a user-reported log file
/// contains the panic context alongside surrounding events.
fn install_panic_hook() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current()
            .name()
            .unwrap_or("<unnamed>")
            .to_owned();
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown>".into());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic payload>".into()
        };
        let backtrace = std::backtrace::Backtrace::force_capture();
        tracing::error!(
            target: "panic",
            thread = %thread,
            location = %location,
            payload = %payload,
            backtrace = %backtrace,
            "panic caught by tracing panic hook"
        );
        default_hook(info);
    }));
}

/// Choose the renderer before creating any Slint component. The returned GPU
/// is the context used to configure Slint and create preview textures.
fn select_preview_gpu() -> anyhow::Result<Option<GpuContext>> {
    let software_requested = std::env::var("SLINT_BACKEND").is_ok_and(|backend| {
        matches!(
            backend.to_ascii_lowercase().as_str(),
            "sw" | "software" | "winit-sw" | "winit-software"
        )
    });
    if !software_requested {
        match GpuContext::new_blocking() {
            Ok(gpu) => {
                slint::BackendSelector::new()
                    .require_wgpu_28(slint::wgpu_28::WGPUConfiguration::Manual {
                        instance: gpu.instance().clone(),
                        adapter: gpu.adapter().clone(),
                        device: gpu.device().clone(),
                        queue: gpu.queue().clone(),
                    })
                    .select()?;
                return Ok(Some(gpu));
            }
            Err(error) => log::warn!("GPU preview unavailable: {error}"),
        }
    }

    slint::BackendSelector::new()
        .renderer_name("software".into())
        .select()?;
    Ok(None)
}

fn main() -> anyhow::Result<()> {
    #[cfg(target_os = "linux")]
    quiet_libva_info_by_default();
    let _tracing_guard = init_tracing();
    install_panic_hook();
    reco_io::system::raise_open_file_limit(4096);
    reco_io::init();

    let mut gpu = select_preview_gpu()?;
    let app = RecoApp::new()?;
    let mut user_settings = crate::settings::GuiSettings::load();
    if user_settings.telemetry_client_id.is_none() {
        user_settings.telemetry_client_id = Some(uuid::Uuid::new_v4().to_string());
        user_settings.save();
    }
    let state = Rc::new(RefCell::new(AppState::new(user_settings)));

    if gpu.is_some() {
        let state = Rc::clone(&state);
        let app_weak = app.as_weak();
        match app
            .window()
            .set_rendering_notifier(move |rendering_state, _| {
                if matches!(rendering_state, slint::RenderingState::BeforeRendering) {
                    vsync_render_tick(&state, &app_weak);
                }
            }) {
            Ok(()) => {}
            Err(slint::SetRenderingNotifierError::Unsupported) => {
                log::warn!("Slint renderer does not support GPU preview");
                gpu = None;
            }
            Err(error) => return Err(error.into()),
        }
    }
    if gpu.is_none() {
        app.set_status_text("GPU preview unavailable".into());
    }
    state.borrow_mut().shared_gpu = gpu;

    // Initialize opt-in telemetry if the user enabled it.
    {
        let mut s = state.borrow_mut();
        if s.user_settings.telemetry_enabled {
            let cid = s
                .user_settings
                .telemetry_client_id
                .clone()
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            log::info!("Telemetry enabled (client_id={}).", &cid[..8]);
            let client = telemetry_client::TelemetryClient::new(cid);
            client.app_open();
            s.telemetry = Some(client);
        } else {
            log::info!("Telemetry disabled (opt-in via Preferences).");
        }
    }

    let (ai_status, ai_available) = ai_capability_summary();
    log::info!("{ai_status}");
    app.set_ai_status(ai_status.clone().into());
    app.set_ai_available(ai_available);

    // Send context telemetry after AI probe.
    {
        let s = state.borrow();
        if let Some(ref t) = s.telemetry {
            let os = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
            let gpu = if s.shared_gpu.is_some() {
                "(available)"
            } else {
                "(unavailable)"
            };
            t.context(gpu, &os, &ai_status);
        }
    }

    let version = format!(
        "v{}{}",
        env!("CARGO_PKG_VERSION"),
        option_env!("GIT_HASH")
            .filter(|h| !h.is_empty())
            .map(|h| format!(" ({h})"))
            .unwrap_or_default()
    );
    log::info!("Reco GUI {version}");
    app.set_version(version.into());

    {
        let s = state.borrow();
        app.set_dark_mode(s.user_settings.dark_mode);
    }

    // Event- and deadline-driven scheduler: replaces the old 500 Hz polling timer.
    // Background threads wake the UI loop via `bg_wake`, while time-bounded work
    // (next video frame deadline, toast expiry, coverage debounce, active seek)
    // arms a single-shot `slint::Timer` and stops completely (0 Hz) while paused and idle.
    let update_result: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let bg_wake = BackgroundWake::new();
    let wake_timer = Rc::new(slint::Timer::default());
    let pump: Rc<dyn Fn()> = {
        let state_weak = Rc::downgrade(&state);
        let app_weak = app.as_weak();
        let update_check = Arc::clone(&update_result);
        Rc::new(move || {
            if let Some(state_ref) = state_weak.upgrade() {
                pump_ui_events(&state_ref, &app_weak, &update_check);
            }
        })
    };
    UI_PUMP.with(|slot| {
        *slot.borrow_mut() = Some(Rc::clone(&pump));
    });
    let _ui_pump_guard = UiPumpGuard;
    {
        let timer_for_sched = Rc::clone(&wake_timer);
        let app_for_sched = app.as_weak();
        let pump_for_sched = Rc::clone(&pump);
        let armed_deadline: Rc<Cell<Option<Instant>>> = Rc::new(Cell::new(None));
        let mut s = state.borrow_mut();
        s.coverage_worker.set_wake(bg_wake.as_callback());
        s.network.set_wake(bg_wake.as_callback());
        s.bg_wake = Some(bg_wake.clone());
        s.scheduler = Some(Rc::new(move |plan: SchedulePlan| {
            if plan.request_redraw
                && let Some(app) = app_for_sched.upgrade()
            {
                app.window().request_redraw();
            }
            match plan.next_wake {
                Some(deadline) => {
                    if armed_deadline.get() != Some(deadline) || !timer_for_sched.running() {
                        armed_deadline.set(Some(deadline));
                        let delay = ceil_millis(deadline.saturating_duration_since(Instant::now()));
                        let pump_cb = Rc::clone(&pump_for_sched);
                        let armed_cb = Rc::clone(&armed_deadline);
                        timer_for_sched.start(slint::TimerMode::SingleShot, delay, move || {
                            armed_cb.set(None);
                            pump_cb();
                        });
                    }
                }
                None => {
                    if armed_deadline.take().is_some() || timer_for_sched.running() {
                        timer_for_sched.stop();
                    }
                }
            }
        }));
    }

    // Check for updates in the background and push a wakeup on arrival.
    {
        let result = Arc::clone(&update_result);
        let wake = bg_wake.clone();
        std::thread::spawn(move || {
            let current = env!("CARGO_PKG_VERSION");
            let resp = ureq::get(
                "https://api.github.com/repos/reco-project/video-stitcher/releases/latest",
            )
            .header("User-Agent", "reco-gui")
            .call();
            if let Ok(mut resp) = resp
                && let Ok(body) = resp.body_mut().read_to_string()
                && let Ok(json) = serde_json::from_str::<serde_json::Value>(&body)
                && let Some(tag) = json["tag_name"].as_str()
                && is_newer_release_tag(tag, current)
            {
                let tag = tag.trim();
                log::info!(
                    "Update available: {current} -> {}",
                    tag.trim_start_matches('v')
                );
                if let Ok(mut guard) = result.lock() {
                    *guard = Some(tag.to_string());
                }
                wake.notify();
            }
        });
    }

    let io_caps = reco_io::capabilities::probe();
    let mut codecs: Vec<slint::SharedString> = io_caps
        .available_codecs
        .iter()
        .map(|&label| label.into())
        .collect();
    if codecs.is_empty() {
        log::warn!("No video encoders available - export will fail");
        codecs.push("h264".into());
    } else {
        log::info!(
            "Available codecs: {}",
            codecs
                .iter()
                .map(|c| c.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    app.set_available_codecs(slint::ModelRc::new(slint::VecModel::from(codecs)));

    // Seed recording and preview settings from persisted preferences.
    {
        let s = state.borrow();
        app.set_recording_codec(s.user_settings.recording_codec.clone().into());
        app.set_recording_quality(s.user_settings.recording_quality.clone().into());
        app.set_preview_aspect(s.user_settings.preview_aspect.clone().into());
    }

    // Seed the Recent-files dialog with the persisted MRU lists. If
    // the user never loaded anything before, these are empty and the
    // Recent button in the file bar stays disabled.
    sync_recent_paths(&state.borrow().user_settings, &app);

    network::bind(&app, &state);

    // ── File picker callbacks ──

    let pick_video = |left: bool| {
        let app_weak = app.as_weak();
        let state_ref = Rc::clone(&state);
        move || {
            let side = if left { "Left" } else { "Right" };
            let title = if left {
                "Select left camera video(s)"
            } else {
                "Select right camera video(s)"
            };
            begin_file_dialog(
                &state_ref,
                &app_weak,
                move || {
                    let task = rfd::AsyncFileDialog::new()
                        .set_title(title)
                        .add_filter(
                            "Video",
                            &["mp4", "MP4", "mov", "MOV", "avi", "AVI", "mkv", "MKV"],
                        )
                        .pick_files();
                    async move { task.await.map(file_handles_to_paths) }
                },
                move |mut paths, state_ref, app_weak| {
                    if paths.is_empty() {
                        return;
                    }
                    paths.sort();
                    let input = {
                        let s = state_ref.borrow();
                        let existing = if left { &s.left_input } else { &s.right_input };
                        match existing {
                            Some(existing) => {
                                let mut next = existing.clone();
                                next.extend_segments(paths);
                                log::info!("{side}: appended to {} total segments", next.len());
                                next
                            }
                            None => {
                                if paths.len() > 1 {
                                    log::info!(
                                        "{side}: {} segments selected, chaining sequentially",
                                        paths.len()
                                    );
                                }
                                reco_io::FileInput::from_segments(paths).expect("non-empty paths")
                            }
                        }
                    };
                    let label = input_label(&input);
                    let app = app_weak.upgrade();
                    let mut s = state_ref.borrow_mut();
                    s.select_video_input(app.as_ref(), left, input, label);
                    drop(s);
                    try_init_and_update(state_ref, app_weak);
                },
            );
        }
    };
    app.on_pick_left_video(pick_video(true));
    app.on_pick_right_video(pick_video(false));

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_calibration(move || {
        begin_file_dialog(
            &state_ref,
            &app_weak,
            || {
                let task = rfd::AsyncFileDialog::new()
                    .set_title("Select calibration JSON")
                    .add_filter("JSON", &["json", "JSON"])
                    .pick_file();
                async move { task.await.map(file_handle_to_path) }
            },
            |path, state_ref, app_weak| {
                load_calibration_and_update(state_ref, app_weak, path);
            },
        );
    });

    // ── Recent-files dialog callbacks ──
    //
    // Clicking an entry in the dialog is functionally equivalent to
    // picking that file via the native dialog: update the MRU (so it
    // moves to front), push to the Slint label property, and try to
    // initialize if all three slots are now filled.
    let load_recent_video = |left: bool| {
        let app_weak = app.as_weak();
        let state_ref = Rc::clone(&state);
        move |entry: slint::SharedString| {
            let path = PathBuf::from(entry.as_str());
            let label = display_name(&path);
            let input = reco_io::FileInput::single(path);
            let app = app_weak.upgrade();
            let mut s = state_ref.borrow_mut();
            s.select_video_input(app.as_ref(), left, input, label);
            drop(s);
            try_init_and_update(&state_ref, &app_weak);
        }
    };
    app.on_load_recent_left(load_recent_video(true));
    app.on_load_recent_right(load_recent_video(false));

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_load_recent_calibration(move |entry| {
        load_calibration_and_update(&state_ref, &app_weak, PathBuf::from(entry.as_str()));
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_clear_recent_files(move || {
        let mut s = state_ref.borrow_mut();
        s.user_settings.recent_left.clear();
        s.user_settings.recent_right.clear();
        s.user_settings.recent_calibration.clear();
        s.user_settings.save();
        if let Some(app) = app_weak.upgrade() {
            sync_recent_paths(&s.user_settings, &app);
        }
    });

    // ── File management callbacks (left panel) ──

    let clear_video = |left: bool| {
        let app_weak = app.as_weak();
        let state_ref = Rc::clone(&state);
        move || {
            let app = app_weak.upgrade();
            let mut s = state_ref.borrow_mut();
            s.clear_video_input(app.as_ref(), left);
        }
    };
    app.on_clear_left(clear_video(true));
    app.on_clear_right(clear_video(false));

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_clear_calibration(move || {
        let mut s = state_ref.borrow_mut();
        s.unload_pipeline();
        s.calibration_path = None;
        s.calibration = None;
        s.cal_baseline = None;
        s.lens_profile_ids = [None, None];
        s.review_calibration = None;
        if let Some(app) = app_weak.upgrade() {
            s.clear_review_calibration(&app);
            app.set_cal_dirty(false);
            app.set_lens_dirty(false);
            app.set_calibration_path("".into());
            s.sync_unloaded_preview_ui(&app);
            app.set_status_text("Calibration cleared".into());
        }
        s.sync_schedule();
    });

    field_editor::install(&app, &state);

    let remove_segment = |left: bool| {
        let app_weak = app.as_weak();
        let state_ref = Rc::clone(&state);
        move |idx: i32| {
            let mut s = state_ref.borrow_mut();
            let slot = if left {
                &mut s.left_input
            } else {
                &mut s.right_input
            };
            let removed = idx >= 0 && reco_io::FileInput::remove_from_slot(slot, idx as usize);
            if removed {
                let first = slot.as_ref().map(|i| i.first().to_path_buf());
                let label = slot.as_ref().map(input_label).unwrap_or_default();
                if left {
                    s.left_path = first;
                } else {
                    s.right_path = first;
                }
                s.unload_pipeline();
                s.review_calibration = None;
                if let Some(app) = app_weak.upgrade() {
                    s.clear_review_calibration(&app);
                    if left {
                        app.set_left_path(label.into());
                    } else {
                        app.set_right_path(label.into());
                    }
                    s.sync_unloaded_preview_ui(&app);
                    sync_segments(&s, &app);
                }
                drop(s);
                try_init_and_update(&state_ref, &app_weak);
            }
        }
    };
    app.on_remove_left_segment(remove_segment(true));
    app.on_remove_right_segment(remove_segment(false));

    // Let the drag handler return before probing the reordered recordings.
    let reorder = |left| {
        let state = Rc::clone(&state);
        let app = app.as_weak();
        move |from, to| {
            let state = Rc::clone(&state);
            let app = app.clone();
            slint::Timer::single_shot(std::time::Duration::from_millis(40), move || {
                if let Some(app) = app.upgrade() {
                    state
                        .borrow_mut()
                        .reorder_segment(&app, left, from as usize, to as usize);
                }
            });
        }
    };
    app.on_reorder_left_segment(reorder(true));
    app.on_reorder_right_segment(reorder(false));

    // ── Preferences dialog callbacks ──
    //
    // Open prefills the prefs-* properties from user_settings; Save
    // reads them back and persists. Cancel just closes - no state
    // change needed because the Slint properties are scratch space
    // that gets re-seeded on next open.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_open_prefs_dialog(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let s = state_ref.borrow();
        app.set_prefs_default_codec(s.user_settings.default_codec.clone().into());
        app.set_prefs_default_quality(s.user_settings.default_quality.clone().into());
        app.set_prefs_default_blend_width(s.user_settings.default_blend_width);
        app.set_prefs_ai_model_path(
            s.user_settings
                .ai_model_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
                .into(),
        );
        app.set_prefs_recording_codec(s.user_settings.recording_codec.clone().into());
        app.set_prefs_recording_quality(s.user_settings.recording_quality.clone().into());
        app.set_prefs_recording_folder(
            s.user_settings
                .recording_folder
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
                .into(),
        );
        app.set_prefs_telemetry_enabled(s.user_settings.telemetry_enabled);
        app.set_prefs_dark_mode(s.user_settings.dark_mode);
        app.set_prefs_dialog_open(true);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_save_prefs(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        s.user_settings.default_codec = app.get_prefs_default_codec().to_string();
        s.user_settings.default_quality = app.get_prefs_default_quality().to_string();
        s.user_settings.default_blend_width = app.get_prefs_default_blend_width();
        let model_path = app.get_prefs_ai_model_path().to_string();
        s.user_settings.ai_model_path = if model_path.is_empty() {
            None
        } else {
            Some(PathBuf::from(model_path))
        };
        s.user_settings.recording_codec = app.get_prefs_recording_codec().to_string();
        s.user_settings.recording_quality = app.get_prefs_recording_quality().to_string();
        app.set_recording_codec(app.get_prefs_recording_codec());
        app.set_recording_quality(app.get_prefs_recording_quality());
        let rec_folder = app.get_prefs_recording_folder().to_string();
        s.user_settings.recording_folder = if rec_folder.is_empty() {
            None
        } else {
            Some(PathBuf::from(rec_folder))
        };
        let dark = app.get_prefs_dark_mode();
        s.user_settings.dark_mode = dark;
        app.set_dark_mode(dark);

        let telemetry_wanted = app.get_prefs_telemetry_enabled();
        s.user_settings.telemetry_enabled = telemetry_wanted;
        if telemetry_wanted && s.telemetry.is_none() {
            let cid = s
                .user_settings
                .telemetry_client_id
                .clone()
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            log::info!("Telemetry enabled by user (client_id={}).", &cid[..8]);
            let client = telemetry_client::TelemetryClient::new(cid);
            client.app_open();
            s.telemetry = Some(client);
        } else if !telemetry_wanted {
            if s.telemetry.is_some() {
                log::info!("Telemetry disabled by user.");
            }
            s.telemetry = None;
        }
        s.user_settings.save();
    });

    app.on_open_website(|| {
        let _ = open::that("https://github.com/reco-project/video-stitcher");
    });

    app.on_open_forum(|| {
        let _ = open::that("https://forum.reco-project.org/");
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_open_logs_folder(move || {
        if let Err(err) = logging::open_logs_folder_with(logging::log_dir(), |p| open::that(p)) {
            log::warn!("{err}");
            let mut s = state_ref.borrow_mut();
            s.toasts
                .push(Severity::Warn, "Could not open logs folder", err);
            if let Some(app) = app_weak.upgrade() {
                s.sync_toasts(&app);
            }
        }
    });

    // User-initiated via the toolbar button (`update-available` in main.slint)
    // rather than auto-opening a browser tab when the background version check
    // finds a newer release.
    install_open_update_page_handler(&app, |url| {
        if let Err(e) = open::that(url) {
            log::warn!("Failed to open update page {url}: {e}");
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_prefs_model(move || {
        begin_file_dialog(
            &state_ref,
            &app_weak,
            || {
                let task = rfd::AsyncFileDialog::new()
                    .set_title("Select YOLO ONNX model")
                    .add_filter("ONNX", &["onnx"])
                    .pick_file();
                async move { task.await.map(file_handle_to_path) }
            },
            |path, _, app_weak| {
                if let Some(app) = app_weak.upgrade() {
                    app.set_prefs_ai_model_path(path.to_string_lossy().to_string().into());
                }
            },
        );
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_recording_folder(move || {
        begin_file_dialog(
            &state_ref,
            &app_weak,
            || {
                let task = rfd::AsyncFileDialog::new()
                    .set_title("Select default recording folder")
                    .pick_folder();
                async move { task.await.map(file_handle_to_path) }
            },
            |path, _, app_weak| {
                if let Some(app) = app_weak.upgrade() {
                    app.set_prefs_recording_folder(path.to_string_lossy().to_string().into());
                }
            },
        );
    });

    let state_ref = Rc::clone(&state);
    app.on_changed_preview_aspect(move |aspect| {
        let mut s = state_ref.borrow_mut();
        s.user_settings.preview_aspect = aspect.to_string();
        s.user_settings.save();
    });

    // ── Auto-calibration callback ──

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_cancel_calibration(move || {
        let s = state_ref.borrow();
        s.cancel_calibration();
        if s.calibration_job.is_some()
            && let Some(app) = app_weak.upgrade()
        {
            app.set_calibration_step("Stopping…".into());
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_review_calibration(move || {
        let mut s = state_ref.borrow_mut();
        if let Some(app) = app_weak.upgrade() {
            app.set_calibration_needs_review(false);
            app.set_calibration_review_summary("".into());
        }
        if let Some((output, snapshot)) = s.review_calibration.take() {
            if snapshot.matches(&s)
                && !s.is_exporting()
                && !s.is_recording()
                && s.calibration_job.is_none()
            {
                handle_calibration_result(Ok(output), &mut s, &app_weak, true);
                s.sync_schedule();
            } else {
                s.toasts.push(
                    Severity::Warn,
                    "Calibration discarded",
                    "Inputs changed. Run calibration again.",
                );
                if let Some(app) = app_weak.upgrade() {
                    s.sync_toasts(&app);
                }
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_auto_calibrate(move || {
        let s = state_ref.borrow();
        if s.calibration_job.is_some() || s.is_exporting() || s.is_recording() {
            return;
        }
        let Some((left, right)) = s.calibration_inputs() else {
            return;
        };
        // Capture current playback position as calibration start time
        let current_time_secs = if s.playback.fps() > 0.0 {
            s.playback.frame_index() as f64 / s.playback.fps()
        } else {
            0.0
        };
        drop(s);

        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let cal_frames = app.get_calibration_frames() as usize;
        let skip_end = app.get_cal_skip_end_secs() as f64;
        let input = app.get_calibration_offset_input();
        let sync_offset_us = if input.trim().is_empty() {
            None
        } else {
            match parse_sync_offset_ms(&input) {
                Ok(offset_us) => Some(offset_us),
                Err(error) => {
                    app.set_status_text(error.into());
                    return;
                }
            }
        };
        app.set_calibrating(true);
        app.set_calibration_needs_review(false);
        app.set_calibration_review_summary("".into());
        app.set_calibration_step("Starting...".into());
        app.set_status_text("Auto-calibrating...".into());

        let interrupted = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();

        let (existing_left_params, existing_right_params) = {
            let s = state_ref.borrow();
            let lenses = s
                .calibration
                .as_ref()
                .map(|c| c.lenses.as_slice())
                .unwrap_or_default();
            (
                lenses
                    .first()
                    .filter(|_| app.get_fix_left_optics())
                    .cloned(),
                lenses
                    .get(1)
                    .filter(|_| app.get_fix_right_optics())
                    .cloned(),
            )
        };

        let bg_wake = {
            let mut s = state_ref.borrow_mut();
            s.calibration_job = Some(calibration_job::PendingCalibration::new(
                &s,
                rx,
                Arc::clone(&interrupted),
            ));
            s.review_calibration = None;
            s.bg_wake.clone()
        };

        // Run calibration on a background thread. Only Send types
        // (FileInput, channel, AtomicBool, Weak) cross the boundary.
        let app_weak_bg = app_weak.clone();
        std::thread::spawn(move || {
            let _wake_guard = WakeOnDrop(bg_wake);
            let tx = tx;
            let _sleep_guard = reco_io::system::SleepInhibitor::acquire("Reco GUI calibration");
            let app_weak_progress = app_weak_bg.clone();
            let config = reco_calibrate::CalibrationConfig {
                num_frames: cal_frames,
                skip_start_secs: current_time_secs,
                skip_end_secs: skip_end,
            };
            let result = reco_calibrate::video::calibrate_videos(
                &left,
                &right,
                reco_calibrate::video::CalibrateVideosOptions {
                    config: Some(config),
                    left_params: existing_left_params,
                    right_params: existing_right_params,
                    sync_offset_us,
                    ..Default::default()
                },
                &mut |progress| {
                    let step_name = format!("{:?}", progress.step);
                    let detail = progress.detail.clone();
                    let weak = app_weak_progress.clone();
                    let active = Arc::clone(&interrupted);
                    slint::invoke_from_event_loop(move || {
                        if !active.load(Ordering::Relaxed)
                            && let Some(app) = weak.upgrade()
                        {
                            app.set_calibration_step(step_name.into());
                            app.set_status_text(format!("Calibrating: {detail}").into());
                        }
                    })
                    .ok();
                },
                &interrupted,
            );

            let cal_result: CalibrationResult = match result {
                Ok(r) => {
                    log::info!("Auto-calibration complete: {} matches", r.total_matches,);
                    Ok(CalibrationOutput {
                        calibration: r.calibration,
                        assessment: r.assessment,
                        overlap_checks: r.overlap_checks,
                        total_matches: r.total_matches,
                        left_lens_profile: r.left_lens_profile,
                        right_lens_profile: r.right_lens_profile,
                    })
                }
                Err(e) => Err(e),
            };
            tx.send(cal_result).ok();
        });
    });

    // ── Playback callbacks ──

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_toggle_playback(move || {
        let mut s = state_ref.borrow_mut();
        if s.is_exporting() {
            log::info!("Playback toggle ignored: export in progress");
            return;
        }
        let new_state = s.playback.toggle();
        if let Some(app) = app_weak.upgrade() {
            app.set_playing(new_state == PlayState::Playing);
        }
        s.sync_schedule();
    });

    let step_frame = |forward: bool| {
        let app_weak = app.as_weak();
        let state_ref = Rc::clone(&state);
        move || {
            let mut s = state_ref.borrow_mut();
            if s.is_exporting() || s.playback.is_live() {
                return;
            }
            if s.playback.state() == PlayState::Playing {
                s.playback.toggle();
            }
            let current = s.playback.requested_frame();
            let target = if forward {
                current.saturating_add(1)
            } else {
                current.saturating_sub(1)
            };
            if let Err(e) = s.playback.seek_frame(target) {
                let dir = if forward { "forward" } else { "backward" };
                log::error!("Step {dir} error: {e}");
            }
            if let Some(app) = app_weak.upgrade() {
                app.set_playing(false);
            }
            s.sync_schedule();
        }
    };
    app.on_step_forward(step_frame(true));
    app.on_step_backward(step_frame(false));

    let state_ref = Rc::clone(&state);
    app.on_seek_frame(move |frame| {
        let mut s = state_ref.borrow_mut();
        if s.is_exporting() || frame < 0 {
            return;
        }
        // Slint emits this only on pointer/key release, never from playback updates.
        if let Err(e) = s.playback.seek_frame(frame as u64) {
            log::error!("Seek error: {e}");
        }
        s.sync_schedule();
    });

    // ── Camera / view control callbacks ──
    //
    // Accumulate direct input and request a redraw so `BeforeRendering`
    // coalesces coverage clamping to once per rendered frame.

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_pan(move |dx_px, dy_px| {
        if let Some(app) = app_weak.upgrade() {
            state_ref.borrow_mut().apply_pan(
                dx_px,
                dy_px,
                app.get_preview_area_width(),
                app.get_preview_area_height(),
            );
            app.window().request_redraw();
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_zoom(move |delta_deg| {
        state_ref.borrow_mut().apply_zoom(delta_deg);
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_reset_view(move || {
        state_ref.borrow_mut().reset_view();
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_blend_width(move |v| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        state_ref.borrow_mut().edit_calibration(&app, |cal| {
            if let Some(rig) = cal.projection.camera_rig_mut() {
                rig.blend_width_rad = v;
            }
        });
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_seam_offset(move |v| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let v = v.clamp(
            -reco_core::projection::SEAM_OFFSET_RANGE,
            reco_core::projection::SEAM_OFFSET_RANGE,
        );
        state_ref.borrow_mut().edit_calibration(&app, |cal| {
            if let Some(rig) = cal.projection.camera_rig_mut()
                && rig.cameras.len() == 2
            {
                rig.cameras[0].seam_bias_rad = f64::from(v);
                rig.cameras[1].seam_bias_rad = 0.0;
            }
        });
    });

    let state_ref = Rc::clone(&state);
    app.on_toggled_show_seam_line(move |show| {
        state_ref.borrow_mut().set_show_seam_line(show);
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_rig_tilt(move |v| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        state_ref.borrow_mut().edit_calibration(&app, |cal| {
            cal.framing.tilt = (v as f64).to_radians();
        });
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_rig_roll(move |v| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        state_ref.borrow_mut().edit_calibration(&app, |cal| {
            cal.framing.roll = (v as f64).to_radians();
        });
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_sync_offset_ms(move |raw| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        state_ref
            .borrow_mut()
            .set_sync_offset_ms(&app, raw.as_str());
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_fov(move |deg| {
        state_ref.borrow_mut().set_fov(deg);
        if let Some(app) = app_weak.upgrade() {
            app.window().request_redraw();
        }
    });

    let state_ref = Rc::clone(&state);
    app.on_seek_relative(move |secs| {
        let mut s = state_ref.borrow_mut();
        if let Err(e) = s.seek_relative(secs) {
            log::error!("Seek relative error: {e}");
        }
        s.sync_schedule();
    });

    // ── Live calibration editing callbacks ──
    //
    // Accepted document edits share validation, renderer updates and unsaved-state tracking.

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_cal_intersect(move |deg| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        state_ref.borrow_mut().edit_calibration(&app, |cal| {
            if let Some(rig) = cal.projection.camera_rig_mut()
                && let Some(cur_sep) = rig.dual_yaw_separation_rad()
            {
                let d_sep = f64::from(deg).to_radians() - cur_sep;
                rig.cameras[0].apply_so3_delta(0.0, -0.5 * d_sep, 0.0);
                rig.cameras[1].apply_so3_delta(0.0, 0.5 * d_sep, 0.0);
            }
        });
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_cal_camera_axis_offset(move |deg| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        state_ref.borrow_mut().edit_calibration(&app, |cal| {
            cal.framing.yaw = f64::from(deg).to_radians();
        });
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_cal_x_ty(move |deg| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        state_ref.borrow_mut().edit_calibration(&app, |cal| {
            if let Some(rig) = cal.projection.camera_rig_mut()
                && rig.cameras.len() >= 2
            {
                let d_pitch = f64::from(deg).to_radians() - rig.cameras[1].axis_pitch_rad();
                rig.cameras[1].apply_so3_delta(d_pitch, 0.0, 0.0);
            }
        });
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_save_calibration(move || {
        let save_result = state_ref.borrow_mut().save_calibration();
        match save_result {
            Err(e) => {
                log::error!("Save calibration: {e}");
                let mut s = state_ref.borrow_mut();
                if let Some(app) = app_weak.upgrade() {
                    app.set_status_text("Save failed".into());
                    s.toasts.push(Severity::Error, "Save failed", e);
                    s.sync_toasts(&app);
                }
            }
            Ok(()) => {
                let mut s = state_ref.borrow_mut();
                if let Some(app) = app_weak.upgrade() {
                    app.set_status_text("Calibration saved".into());
                    // Clear BOTH dirty flags: the Save button is shown on
                    // `cal-dirty || lens-dirty`, so leaving lens-dirty set
                    // kept the button visible after a successful save.
                    app.set_cal_dirty(false);
                    app.set_lens_dirty(false);
                    s.toasts.push(Severity::Info, "Calibration saved", "");
                    s.sync_toasts(&app);
                }
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_reset_calibration(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let Some(base) = s.cal_baseline.clone() else {
            return;
        };
        s.edit_calibration(&app, |cal| {
            cal.projection = base.projection;
            cal.framing = base.framing;
        });
    });

    // ── Live lens tuning callbacks ──
    //
    // Lens sliders edit intrinsics while preserving dimensions and correction.

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_lens_param(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let selected = app.get_lens_selected_camera();
        // Slider edits replace only the intrinsics; everything else on the
        // lens (dims, correction strength) is preserved from the current
        // document lens - rebuilding via a constructor here used to reset
        // the user's lens-correction toggle to full.
        let (fx, fy, cx, cy, distortion) = if selected == "right" {
            (
                app.get_lens_right_fx(),
                app.get_lens_right_fy(),
                app.get_lens_right_cx(),
                app.get_lens_right_cy(),
                [
                    app.get_lens_right_k1(),
                    app.get_lens_right_k2(),
                    app.get_lens_right_k3(),
                    app.get_lens_right_k4(),
                ],
            )
        } else {
            (
                app.get_lens_left_fx(),
                app.get_lens_left_fy(),
                app.get_lens_left_cx(),
                app.get_lens_left_cy(),
                [
                    app.get_lens_left_k1(),
                    app.get_lens_left_k2(),
                    app.get_lens_left_k3(),
                    app.get_lens_left_k4(),
                ],
            )
        };
        if s.edit_calibration(&app, |cal| {
            for (camera, lens) in cal.lenses.iter_mut().enumerate() {
                if selected == "both" || camera == usize::from(selected == "right") {
                    lens.fx = f64::from(fx);
                    lens.fy = f64::from(fy);
                    lens.cx = f64::from(cx);
                    lens.cy = f64::from(cy);
                    lens.distortion = distortion.map(f64::from);
                }
            }
        }) {
            app.set_lens_dirty(true);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_reset_lens(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let baseline_profile_ids = parse_lens_profile_ids(
            s.cal_baseline
                .as_ref()
                .and_then(|cal| cal.metadata.as_ref())
                .and_then(|m| m.lens_profile_id.as_deref()),
        );
        if let Some(lenses) = s.cal_baseline.as_ref().map(|cal| cal.lenses.clone())
            && s.edit_calibration(&app, |cal| cal.lenses = lenses)
        {
            s.lens_profile_ids = baseline_profile_ids;
            s.sync_calibration_controls(&app);
            app.set_lens_dirty(false);
        }
    });

    // ── Lens picker callbacks ──

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_lens_search_changed(move |query| {
        let s = state_ref.borrow();
        let (in_w, in_h) = s.playback.input_dimensions().unwrap_or((0, 0));
        let db = reco_calibrate::lens_database::LensDatabase::embedded();
        let results = db.search(query.as_str(), in_w, in_h);
        let model: Vec<slint::SharedString> = results
            .iter()
            .map(|r| {
                slint::SharedString::from(format!(
                    "{} - {} - {}x{}",
                    r.camera, r.lens, r.width, r.height
                ))
            })
            .collect();
        if let Some(app) = app_weak.upgrade() {
            app.set_lens_search_results(slint::ModelRc::new(slint::VecModel::from(model)));
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_lens_pick(move |idx, side| {
        let app_ref = app_weak.upgrade();
        let query = app_ref
            .as_ref()
            .map(|a| a.get_lens_search_query().to_string())
            .unwrap_or_default();
        let mut s = state_ref.borrow_mut();
        let (in_w, in_h) = s.playback.input_dimensions().unwrap_or((0, 0));
        let db = reco_calibrate::lens_database::LensDatabase::embedded();
        let results = db.search(&query, in_w, in_h);
        let idx = idx as usize;
        if idx < results.len() {
            let summary = &results[idx];
            if let Some(params) = db.load_by_summary(summary) {
                let side_str = side.as_str();
                log::info!(
                    "Lens picker: applying {} - {} ({}x{}) to {side_str}",
                    summary.camera,
                    summary.lens,
                    summary.width,
                    summary.height
                );
                let Some(app) = app_ref.as_ref() else {
                    return;
                };
                if !s.apply_lens_profile(app, &params, side_str) {
                    return;
                }
                s.set_lens_profile_for_side(
                    side_str,
                    format!(
                        "{} - {} - {}x{}",
                        summary.camera, summary.lens, summary.width, summary.height
                    ),
                );
                if side_str != "right" {
                    app.set_fix_left_optics(true);
                    app.set_lens_left_camera(summary.camera.clone().into());
                    app.set_lens_left_source("Picker".into());
                }
                if side_str != "left" {
                    app.set_fix_right_optics(true);
                    app.set_lens_right_camera(summary.camera.clone().into());
                    app.set_lens_right_source("Picker".into());
                }
                s.sync_calibration_controls(app);
                app.set_lens_dirty(true);
                app.set_lens_info_available(true);
            }
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_lens_pick_file(move || {
        begin_file_dialog(
            &state_ref,
            &app_weak,
            || {
                let task = rfd::AsyncFileDialog::new()
                    .set_title("Load lens profile JSON")
                    .add_filter("JSON", &["json"])
                    .pick_file();
                async move { task.await.map(file_handle_to_path) }
            },
            |path, state_ref, app_weak| match reco_calibrate::lens_database::load_from_file(&path) {
                Ok(params) => {
                    let mut s = state_ref.borrow_mut();
                    let Some(app) = app_weak.upgrade() else {
                        return;
                    };
                    if !s.apply_lens_profile(&app, &params, "both") {
                        return;
                    }
                    let name = display_name(&path);
                    s.set_lens_profile_for_side("both", name.clone());
                    app.set_fix_left_optics(true);
                    app.set_fix_right_optics(true);
                    s.sync_calibration_controls(&app);
                    app.set_lens_dirty(true);
                    app.set_lens_picker_open(false);
                    app.set_lens_left_camera(name.clone().into());
                    app.set_lens_left_source("File".into());
                    app.set_lens_right_camera(name.into());
                    app.set_lens_right_source("File".into());
                    app.set_lens_info_available(true);
                    s.toasts.push(
                        crate::toast::Severity::Info,
                        "Lens profile loaded",
                        path.display().to_string(),
                    );
                    s.sync_toasts(&app);
                }
                Err(e) => {
                    log::error!("Failed to load lens profile: {e}");
                    let mut s = state_ref.borrow_mut();
                    if let Some(app) = app_weak.upgrade() {
                        s.toasts.push(
                            crate::toast::Severity::Error,
                            "Failed to load lens profile",
                            e.to_string(),
                        );
                        s.sync_toasts(&app);
                    }
                }
            },
        );
    });

    // Slint's <=> binding updates the use-constrained-look property but
    // does not call back into Rust. Without this notify, AppState's
    // use_constrained_look stays at its initial value forever and the
    // UI checkbox is cosmetic.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_changed_constrained_look(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let new_value = app.get_use_constrained_look();
        let mut s = state_ref.borrow_mut();
        s.use_constrained_look = new_value;
        s.coverage_reclamp_after = None;
        // When re-enabling, apply the clamp if coverage is ready or start
        // building coverage in the background without stalling the UI thread.
        if new_value {
            s.invalidate_coverage_state();
            s.clamp_targets_nonblocking();
        } else {
            s.clear_coverage_worker_error_status();
        }
        s.sync_coverage_status(&app);
        s.preview_dirty = true;
        s.sync_schedule();
    });

    // ── Lens preview mode callbacks ──

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_lens_preview(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        if app.get_lens_preview_active()
            && !s.calibration.as_ref().is_some_and(supports_lens_preview)
        {
            app.set_lens_preview_active(false);
            s.lens_preview_active = false;
            s.toasts.push(
                crate::toast::Severity::Info,
                "Lens preview unavailable",
                "Single-camera lens preview requires a 1- or 2-camera rig with separate streams.",
            );
            s.sync_toasts(&app);
            return;
        }
        if s.is_recording() && app.get_lens_preview_active() {
            app.set_lens_preview_active(false);
            s.toasts.push(
                crate::toast::Severity::Info,
                "Lens preview unavailable",
                "Stop quick recording before switching to lens preview.",
            );
            s.sync_toasts(&app);
            return;
        }
        s.lens_preview_active = app.get_lens_preview_active();
        s.lens_preview_side = app.get_lens_preview_side().to_string();
        field_editor::sync(&mut s, &app);
        s.preview_dirty = true;
        s.sync_schedule();
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_changed_lens_correction(move |amount| {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let mut s = state_ref.borrow_mut();
        let correction = if amount > 0.5 { 1.0 } else { 0.0 };
        s.edit_calibration(&app, |cal| {
            for lens in &mut cal.lenses {
                lens.correction = correction;
            }
        });
    });

    // ── Toast dismissal ──
    //
    // Slint's ToastStack fires `toast-dismissed(id)` when the user
    // clicks the × on a card. Rust removes the matching entry and
    // pushes the refreshed list back to Slint.
    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_toast_dismissed(move |id| {
        let mut s = state_ref.borrow_mut();
        s.toasts.dismiss(id);
        if let Some(app) = app_weak.upgrade() {
            s.sync_toasts(&app);
        }
    });

    // ── Export dialog callbacks ──
    //
    // "Open" populates default values from current state (blend width
    // from preview, output path blank so user must pick one). "Start"
    // spawns a background thread running `reco_io::run_stitch_job`; progress flows
    // back via invoke_from_event_loop so Slint properties stay on the
    // UI thread. "Cancel" flips the AtomicBool the job polls.

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_open_export_dialog(move || {
        let s = state_ref.borrow();
        if let Some(app) = app_weak.upgrade() {
            use slint::Model as _;

            app.set_export_codec(
                crate::export::initial_codec(
                    app.get_export_stream_enabled(),
                    s.playback.color_metadata().is_hdr(),
                    app.get_available_codecs()
                        .iter()
                        .any(|codec| codec == "hevc"),
                    &s.user_settings.default_codec,
                )
                .into(),
            );
            app.set_export_quality(s.user_settings.default_quality.clone().into());
            let count = s
                .calibration
                .as_ref()
                .map_or(0, |cal| cal.projection.camera_count());
            let choices: Vec<slint::SharedString> = std::iter::once("No source audio".into())
                .chain((1..=count).map(|index| format!("Camera {index}").into()))
                .collect();
            app.set_export_audio_options(std::rc::Rc::new(slint::VecModel::from(choices)).into());
            if app.get_export_audio_choice() as usize > count {
                app.set_export_audio_choice(0);
            }
            if let Some(model_path) = s.user_settings.ai_model_path.as_ref() {
                app.set_export_model_path(model_path.to_string_lossy().to_string().into());
            }
            let clip_secs = if s.playback.fps() > 0.0 {
                s.playback.total_frames().unwrap_or(0) as f32 / s.playback.fps() as f32
            } else {
                0.0
            };
            app.set_clip_duration_secs(clip_secs);
            if app.get_export_end_secs() == 0.0 {
                app.set_export_end_secs(clip_secs);
            }
            match s
                .calibration
                .as_ref()
                .map(|cal| cal.fit_map(reco_core::projection::FitMapRequest::Perspective, None))
            {
                Some(Ok(native)) => {
                    app.set_export_native_available(true);
                    app.set_export_native_width(native.width as i32);
                    app.set_export_native_height(native.height as i32);
                    app.set_export_native_error("".into());
                    if app.get_export_native_panorama() {
                        app.set_export_width(native.width as i32);
                        app.set_export_height(native.height as i32);
                        app.set_export_autocam_enabled(false);
                    }
                }
                Some(Err(err)) => {
                    app.set_export_native_available(false);
                    app.set_export_native_width(0);
                    app.set_export_native_height(0);
                    app.set_export_native_error(err.to_string().into());
                }
                None => {
                    app.set_export_native_available(false);
                    app.set_export_native_width(0);
                    app.set_export_native_height(0);
                    app.set_export_native_error("Load a calibration first.".into());
                }
            }
            app.set_export_dialog_open(true);
        }
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_export_output(move || {
        begin_file_dialog(
            &state_ref,
            &app_weak,
            || {
                let task = rfd::AsyncFileDialog::new()
                    .set_title("Export stitched video to...")
                    .add_filter("MP4", &["mp4"])
                    .add_filter("MOV", &["mov"])
                    .add_filter("MKV", &["mkv"])
                    .save_file();
                async move { task.await.map(file_handle_to_path) }
            },
            |mut path, _, app_weak| {
                // Ensure an extension - ffmpeg picks muxer by extension.
                if path.extension().is_none() {
                    path.set_extension("mp4");
                }
                if let Some(app) = app_weak.upgrade() {
                    app.set_export_output_path(path.to_string_lossy().to_string().into());
                }
            },
        );
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_pick_export_model(move || {
        begin_file_dialog(
            &state_ref,
            &app_weak,
            || {
                let task = rfd::AsyncFileDialog::new()
                    .set_title("Select YOLO ONNX model")
                    .add_filter("ONNX", &["onnx"])
                    .pick_file();
                async move { task.await.map(file_handle_to_path) }
            },
            |path, state_ref, app_weak| {
                if let Some(app) = app_weak.upgrade() {
                    app.set_export_model_path(path.to_string_lossy().to_string().into());
                    // Remember across sessions so the user doesn't re-pick
                    // the same ONNX every run. Save is best-effort.
                    let mut s = state_ref.borrow_mut();
                    s.user_settings.ai_model_path = Some(path);
                    s.user_settings.save();
                }
            },
        );
    });

    let app_weak = app.as_weak();
    app.on_apply_panner_preset(move |name| {
        #[cfg(feature = "autocam")]
        if let Some(app) = app_weak.upgrade() {
            use reco_autocam::panners::{ClusterMode, FieldPannerConfig, FramingMode};
            let cfg = FieldPannerConfig::from_preset_name(name.as_str()).unwrap_or_default();
            let framing = if cfg.framing == FramingMode::FrameAll {
                "frame_all"
            } else {
                "action"
            };
            let cluster = if cfg.cluster_mode == ClusterMode::TrimmedMean {
                "trimmed_mean"
            } else {
                "density"
            };
            app.set_export_framing(framing.into());
            app.set_export_cluster_mode(cluster.into());
            app.set_export_lock_pitch(cfg.lock_pitch);
            app.set_export_cluster_bandwidth(cfg.cluster_bandwidth_rad);
            app.set_export_dead_zone(cfg.dead_zone_rad);
            app.set_export_ball_weight(cfg.ball_weight);
            app.set_export_fov_tight(cfg.fov_tight);
            app.set_export_fov_wide(cfg.fov_wide);
            app.set_export_fov_default(cfg.fov_default);
            app.set_export_frame_all_margin(cfg.frame_all_margin_deg);
        }
        #[cfg(not(feature = "autocam"))]
        let _ = (&app_weak, &name);
    });

    let app_weak = app.as_weak();
    let state_ref = Rc::clone(&state);
    app.on_start_export(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        let output_str = app.get_export_output_path().to_string();
        if output_str.is_empty() {
            log::warn!("Export: no output path set, ignoring");
            return;
        }
        log::info!("Export requested: output={output_str}");
        let mut s = state_ref.borrow_mut();
        if s.export_thread.is_some() {
            log::warn!("Export already running, ignoring start request");
            return;
        }
        if s.is_recording() {
            app.set_export_error_text("Stop quick recording before starting export.".into());
            return;
        }
        if s.calibration_job.is_some() {
            app.set_export_error_text("Wait for calibration to finish before exporting.".into());
            return;
        }
        if s.network.is_opening() {
            app.set_export_error_text("Wait for the RTSP connection to finish or cancel it.".into());
            return;
        }
        let output_path = PathBuf::from(&output_str);
        if let Some(parent) = output_path.parent() {
            if !parent.exists() {
                log::warn!("Export: output directory does not exist: {}", parent.display());
                app.set_export_error_text(
                    format!("Output directory does not exist: {}", parent.display()).into(),
                );
                return;
            }
            if parent
                .metadata()
                .is_ok_and(|m| m.permissions().readonly())
            {
                log::warn!(
                    "Export: output directory has read-only attribute: {} (may be normal on Windows)",
                    parent.display()
                );
            }
        }
        let Some(cal) = s.calibration.clone() else {
            log::error!("Cannot start export without calibration");
            return;
        };
        let source = if let Some(spec) = &s.network.active {
            spec.clone()
        } else if let Some(inputs) = s.selected_inputs(&cal) {
            match reco_io::SourceSpec::files(inputs) {
                Ok(spec) => spec,
                Err(err) => {
                    log::error!("Cannot start export: {err}");
                    return;
                }
            }
        } else {
            log::error!("Cannot start export without the calibrated inputs");
            return;
        };

        // Snapshot all export settings. Slint properties must not be
        // read from the worker thread — only the UI thread owns them.
        let output = PathBuf::from(output_str);
        let native_panorama = app.get_export_native_panorama();
        let (width, height, fixed_pose) = if native_panorama {
            match cal.fit_map(reco_core::projection::FitMapRequest::Perspective, None) {
                Ok(native) => {
                    let pose = native
                        .perspective_pose()
                        .expect("perspective fit yields RenderPose");
                    app.set_export_width(native.width as i32);
                    app.set_export_height(native.height as i32);
                    log::info!(
                        "GUI native panorama export: {}x{} (yaw={:.2} deg, pitch={:.2} deg, vfov={:.2} deg)",
                        native.width,
                        native.height,
                        pose.yaw.to_degrees(),
                        pose.pitch.to_degrees(),
                        pose.fov_degrees,
                    );
                    (native.width, native.height, Some(pose))
                }
                Err(error) => {
                    app.set_export_error_text(error.to_string().into());
                    return;
                }
            }
        } else {
            (app.get_export_width() as u32, app.get_export_height() as u32, None)
        };
        let codec_str = app.get_export_codec().to_string();
        let quality_str = app.get_export_quality().to_string();
        let stream_url = app.get_export_stream_enabled().then(|| app.get_export_stream_url().trim().to_string());
        if let Err(error) = crate::export::validate_stream(stream_url.as_deref(), &codec_str) {
            app.set_export_error_text(error.into());
            return;
        }
        let audio = if app.get_export_audio_choice() == 0 { reco_io::output::AudioMode::Disabled }
            else { reco_io::output::AudioMode::CopyFrom(app.get_export_audio_choice().saturating_sub(1) as usize) };
        let audio_cleanup = if app.get_export_audio_cleanup() {
            reco_io::output::AudioCleanupConfig::standard()
        } else {
            reco_io::output::AudioCleanupConfig::default()
        };
        let commentary_raw = app.get_export_commentary_path().trim().to_string();
        let commentary = if commentary_raw.is_empty() {
            None
        } else {
            let cfg = reco_io::output::CommentaryConfig::new(commentary_raw);
            if let Err(error) = cfg.validate() {
                app.set_export_error_text(error.into());
                return;
            }
            Some(cfg)
        };
        s.export_audio_mute.set_local_muted(app.get_export_mute_local());
        s.export_audio_mute.set_live_muted(app.get_export_mute_live());
        let audio_mute = s.export_audio_mute.clone();
        let blend = app.get_blend_width();
        let window = if s.network.active.is_some() {
            reco_io::ProcessingWindow::full()
        } else {
            let start_secs = app.get_export_start_secs() as f64;
            let end_secs = app.get_export_end_secs() as f64;
            let start = if start_secs == 0.0 { None } else { Some(start_secs) };
            let end = if end_secs == 0.0 { None } else { Some(end_secs) };
            match reco_io::ProcessingWindow::from_bounds(start, end) {
                Ok(window) => window,
                Err(error) => {
                    app.set_export_error_text(error.to_string().into());
                    return;
                }
            }
        };
        log::info!("Export window: {window}");
        let autocam = crate::export::AutocamUiConfig {
            enabled: !native_panorama && app.get_export_autocam_enabled(),
            model_path: app.get_export_model_path().to_string(),
            tracking_mode: app.get_export_tracking_mode().to_string(),
            detection_interval: app.get_export_detection_interval() as u32,
            lookahead_secs: app.get_export_lookahead_secs() as f64,
            preset: app.get_export_panner_preset().to_string(),
            framing: app.get_export_framing().to_string(),
            lock_pitch: app.get_export_lock_pitch(),
            cluster_mode: app.get_export_cluster_mode().to_string(),
            cluster_bandwidth_rad: app.get_export_cluster_bandwidth(),
            dead_zone_rad: app.get_export_dead_zone(),
            ball_weight: app.get_export_ball_weight(),
            fov_tight: app.get_export_fov_tight(),
            fov_wide: app.get_export_fov_wide(),
            fov_default: app.get_export_fov_default(),
            frame_all_margin_deg: app.get_export_frame_all_margin(),
        };
        let replay_enabled = app.get_export_replay_enabled();
        let events_enabled = app.get_export_events_enabled();
        let events_path = if events_enabled {
            Some(output_path.with_extension("events.jsonl"))
        } else {
            None
        };

        // Persist export defaults. HDR's required codec is source-specific,
        // so keep the saved SDR codec preference. Model path is saved in the
        // on_pick_export_model callback so it sticks even if the user
        // never actually hits Start. Save is best-effort.
        if !s.playback.color_metadata().is_hdr() {
            s.user_settings.default_codec = codec_str.clone();
        }
        s.user_settings.default_quality = quality_str.clone();
        s.user_settings.default_blend_width = blend;
        s.user_settings.save();

        // Reset cancel flag, start a fresh channel for completion.
        s.export_interrupted.store(false, Ordering::Relaxed);
        let interrupted = Arc::clone(&s.export_interrupted);
        let (tx, rx) = std::sync::mpsc::channel();
        s.export_rx = Some(rx);
        s.export_stream = crate::export::StreamState::new(stream_url.is_some());
        let stream_monitor = s.export_stream.monitor();
        app.set_export_stream_status(if stream_url.is_some() { "Stream: waiting for output…".into() } else { "".into() });
        app.set_export_stream_failed(false);

        // Pause preview playback to avoid GPU contention with the
        // export pipeline. Preview rendering is also gated by
        // is_exporting() in vsync_render_tick.
        s.playback.pause();
        app.set_playing(false);

        // Release the preview pipeline so its VRAM is free for the export;
        // rebuilt on completion. run_export uses its own source.
        log::info!("Releasing preview GPU pipeline to free VRAM for export");
        s.suspend_preview_for_export();
        let preview_cleanup = std::mem::take(&mut s.decoder_cleanup);

        app.set_export_error_text("".into());
        app.set_export_in_progress(true);
        app.set_export_progress(0.0);
        s.last_export_benchmark = None;
        app.set_has_export_benchmark(false);
        export::reset_telemetry(&app);
        app.set_export_status_text("Initializing…".into());
        app.set_export_dialog_open(false);

        let app_weak_bg = app_weak.clone();
        let output_for_thread = output.clone();
        let calibration_path = s.calibration_path.clone();
        let bg_wake = s.bg_wake.clone();
        let handle = std::thread::spawn(move || {
            let _wake_guard = WakeOnDrop(bg_wake);
            let tx = tx;
            let _sleep_guard = reco_io::system::SleepInhibitor::acquire("Reco GUI export");
            // Close the preview connections before opening output inputs, off the UI thread.
            drop(preview_cleanup);
            let outcome = crate::export::run_export(
                crate::export::ExportRequest {
                    source, calibration: cal, calibration_path, output: output_for_thread, stream_url, audio,
                    audio_cleanup, audio_mute, commentary,
                    replay_enabled, events_path, width, height, fixed_pose, codec: codec_str, quality: quality_str,
                    window, autocam,
                },
                stream_monitor,
                app_weak_bg,
                &interrupted,
            );
            let _ = tx.send(outcome);
        });
        s.export_thread = Some(handle);
        s.sync_schedule();
    });

    let state_ref = Rc::clone(&state);
    app.on_cancel_export(move || {
        let s = state_ref.borrow();
        log::info!("Cancel requested");
        s.export_interrupted.store(true, Ordering::Relaxed);
    });

    let state_ref = Rc::clone(&state);
    app.on_export_mute_local_changed(move |muted| {
        state_ref.borrow().export_audio_mute.set_local_muted(muted);
    });

    let state_ref = Rc::clone(&state);
    app.on_export_mute_live_changed(move |muted| {
        state_ref.borrow().export_audio_mute.set_live_muted(muted);
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_toggle_recording(move |codec, quality| {
        let mut s = state_ref.borrow_mut();
        if s.network.active.is_some() {
            return;
        }
        if s.is_recording() {
            if let Some(result) = s.stop_recording()
                && let Some(app) = app_weak.upgrade()
            {
                app.set_recording(false);
                match result {
                    Ok((path, frames)) => {
                        app.set_last_output_path(path.display().to_string().into());
                        s.toasts.push_with_ttl(
                            crate::toast::Severity::Info,
                            "Recording saved",
                            format!("{frames} frames\n{}", path.display()),
                            Duration::from_secs(8),
                        );
                    }
                    Err(e) => {
                        s.toasts
                            .push(crate::toast::Severity::Error, "Recording failed", e);
                    }
                }
                s.sync_toasts(&app);
            }
        } else {
            match s.start_recording(codec.as_str(), quality.as_str()) {
                Ok(path) => {
                    if let Some(app) = app_weak.upgrade() {
                        app.set_lens_preview_active(false);
                        app.set_recording(true);
                        s.toasts.push(
                            crate::toast::Severity::Info,
                            "Recording started",
                            path.display().to_string(),
                        );
                        s.sync_toasts(&app);
                    }
                }
                Err(e) => {
                    log::error!("Recording failed: {e}");
                    if let Some(app) = app_weak.upgrade() {
                        s.toasts
                            .push(crate::toast::Severity::Error, "Recording failed", e);
                        s.sync_toasts(&app);
                    }
                }
            }
        }
    });

    app.on_show_in_folder(move |path| {
        let path = PathBuf::from(path.as_str());
        let folder = path.parent().unwrap_or(&path);
        if let Err(e) = open::that(folder) {
            log::error!("Failed to open folder: {e}");
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_copy_export_benchmark(move || {
        let mut s = state_ref.borrow_mut();
        let Some(ref benchmark) = s.last_export_benchmark else {
            return;
        };
        let text = benchmark.to_shareable_text();
        match s.set_clipboard_text(text) {
            Ok(()) => {
                s.toasts.push(
                    crate::toast::Severity::Info,
                    "Benchmark copied",
                    "Privacy-safe export benchmark copied to clipboard.",
                );
            }
            Err(e) => {
                log::warn!("Failed to copy export benchmark to clipboard: {e}");
                s.toasts.push(
                    crate::toast::Severity::Error,
                    "Copy failed",
                    "Could not write benchmark to clipboard.",
                );
            }
        }
        if let Some(app) = app_weak.upgrade() {
            s.sync_toasts(&app);
        }
    });

    let state_ref = Rc::clone(&state);
    let app_weak = app.as_weak();
    app.on_submit_bug_report(move |user_message, contact, include_logs| {
        let mut s = state_ref.borrow_mut();
        let msg = user_message.to_string();
        let contact_str = contact.to_string();

        let report = if include_logs {
            let sys_report = build_bug_report(&s, &app_weak);
            format!(
                "## User description\n{msg}\n\n## Contact\n{}\n\n{sys_report}",
                if contact_str.trim().is_empty() {
                    "(not provided)"
                } else {
                    contact_str.trim()
                }
            )
        } else {
            format!(
                "## User description\n{msg}\n\n## Contact\n{}",
                if contact_str.trim().is_empty() {
                    "(not provided)"
                } else {
                    contact_str.trim()
                }
            )
        };

        // Always try to send via telemetry (even without opt-in -
        // bug reports are an explicit user action, not passive tracking).
        let cid = s
            .user_settings
            .telemetry_client_id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        if let Some(client) = &s.telemetry {
            client.bug_report(&report);
        } else {
            telemetry_client::TelemetryClient::new(cid).bug_report(&report);
        }

        let _ = s.set_clipboard_text(report);

        s.toasts.push(
            crate::toast::Severity::Info,
            "Report queued",
            "The report has been queued for delivery.",
        );

        if let Some(app) = app_weak.upgrade() {
            s.sync_toasts(&app);
        }
    });

    // Dev/test preload (RECO_AUTOLOAD): schedule once after event loop startup.
    #[cfg(feature = "automation")]
    {
        let has_autoload = {
            let s = state.borrow();
            s.autoload.is_some() && s.shared_gpu.is_some()
        };
        if has_autoload {
            let state_ref = Rc::clone(&state);
            let app_weak = app.as_weak();
            slint::Timer::single_shot(Duration::ZERO, move || {
                let spec = state_ref.borrow_mut().autoload.take();
                if let Some(spec) = spec {
                    run_autoload(&state_ref, &app_weak, spec);
                }
            });
        }
    }

    // Drain any early background completions (such as a fast update check)
    // and arm initial deadlines before entering the event loop.
    pump();

    // Keep the window and Slint renderer alive while retired decoders drain.
    app.window().on_close_requested(|| {
        let _ = slint::quit_event_loop();
        slint::CloseRequestResponse::KeepWindowShown
    });
    app.show()?;
    let result = slint::run_event_loop();
    state.borrow_mut().shutdown();
    let hide = app.hide();
    result?;
    hide?;
    Ok(())
}

/// Event- and deadline-driven UI maintenance pass.
///
/// Invoked when a background worker notifies `BackgroundWake` or when a single-shot
/// deadline (next video frame, toast expiry, coverage debounce, active seek, or live
/// export stream status) fires. Re-arms only the earliest future deadline needed, or
/// leaves the timer stopped (0 Hz) while paused and idle.
fn pump_ui_events(
    state_ref: &Rc<RefCell<AppState>>,
    app_weak: &slint::Weak<RecoApp>,
    update_check: &Arc<Mutex<Option<String>>>,
) {
    // Poll native file dialogs. The OS dialog waits off the Slint event loop,
    // but path application stays on this UI thread because AppState is Rc<RefCell<_>>.
    let _ = poll_file_dialog(state_ref, app_weak);

    let mut s = state_ref.borrow_mut();

    network::poll(&mut s, app_weak);
    if let Some(app) = app_weak.upgrade() {
        app.set_network_active(s.network.active.is_some());
        app.set_network_opening(s.network.is_opening());
    }

    // Seek readiness is independent of display cadence; paused seeks
    // must progress without submitting unchanged preview frames.
    if s.playback.is_seeking() {
        match s.playback.poll_seek() {
            Ok(ready) => s.preview_dirty |= ready,
            Err(error) => {
                log::error!("Seek failed: {error}");
                if let Some(app) = app_weak.upgrade() {
                    app.set_status_text(format!("Seek failed: {error}").into());
                }
            }
        }
    }

    // Check for update notification from the background thread.
    // Surfaced as a toolbar button (`update-available`/`update-tag`)
    // and toast notification rather than auto-opening a browser tab.
    if let Some(app) = app_weak.upgrade() {
        apply_pending_update(update_check, &mut s.toasts, &app);
    }

    // Poll for calibration results from the background thread.
    let _ = s.poll_calibration(app_weak);

    // Poll the export worker for completion and stream status.
    if let Some(app) = app_weak.upgrade() {
        s.export_stream.update(&app);
    }
    if let Some(rx) = &s.export_rx
        && let Some(outcome) = crate::export::poll_export(rx)
    {
        s.export_rx = None;
        if let Some(h) = s.export_thread.take() {
            let _ = h.join();
        }
        // Rebuild the preview from the in-memory calibration, on any outcome.
        if let Err(e) = s.restore_preview_after_export() {
            log::warn!("Failed to rebuild preview after export: {e}");
            s.unload_pipeline();
            s.toasts
                .push(Severity::Error, "Could not restore preview", e);
            if let Some(app) = app_weak.upgrade() {
                s.sync_unloaded_preview_ui(&app);
                crate::toast::sync_to_ui(&s.toasts, &app);
            }
        }
        if let Some(app) = app_weak.upgrade() {
            s.export_stream.finish(&app);
            if s.network.active.is_some() {
                s.sync_unloaded_preview_ui(&app);
            }
            app.set_export_in_progress(false);
            app.set_export_progress(0.0);
            match outcome {
                ExportOutcome::Ok {
                    result,
                    output: path,
                } => {
                    let frames = result.frames_processed;
                    if let Some(ref report) = result.export_report {
                        export::apply_export_report(&app, report);
                    }
                    s.last_export_benchmark = result.benchmark.clone();
                    app.set_has_export_benchmark(s.last_export_benchmark.is_some());
                    app.set_export_status_text("".into());
                    app.set_status_text(
                        export::format_export_completion_summary(&result, &path).into(),
                    );
                    app.set_last_output_path(path.display().to_string().into());
                    if let Some(ref t) = s.telemetry {
                        let fps = s.playback.fps();
                        let dur = if fps > 0.0 { frames as f64 / fps } else { 0.0 };
                        let codec = app.get_export_codec().to_string();
                        t.export_complete(frames, dur, &codec);
                    }
                    s.toasts.push(
                        if app.get_export_stream_failed() {
                            Severity::Warn
                        } else {
                            Severity::Info
                        },
                        if app.get_export_stream_failed() {
                            "Recording saved; streaming failed"
                        } else {
                            "Export complete"
                        },
                        format!("{frames} frames to {}", path.display()),
                    );
                    crate::toast::sync_to_ui(&s.toasts, &app);

                    #[cfg(feature = "automation")]
                    if s.auto_export_mode {
                        s.auto_export_done += 1;
                        let done = s.auto_export_done;
                        let total = s.auto_export_total;
                        let vram = autoexport_vram();
                        if done < total {
                            log::info!(
                                "RECO_AUTOEXPORT: run {done}/{total} complete, {vram}; starting next"
                            );
                            let base = s.auto_export_base.clone();
                            let app_w = app_weak.clone();
                            slint::Timer::single_shot(
                                std::time::Duration::from_millis(800),
                                move || {
                                    if let Some(app) = app_w.upgrade() {
                                        if let Some(base) = base {
                                            let out = autoexport_run_path(&base, done + 1);
                                            app.set_export_output_path(
                                                out.display().to_string().into(),
                                            );
                                        }
                                        app.invoke_start_export();
                                    }
                                },
                            );
                        } else {
                            log::info!(
                                "RECO_AUTOEXPORT: all {total} runs complete, final {vram}; quitting"
                            );
                            slint::Timer::single_shot(
                                std::time::Duration::from_millis(1500),
                                || {
                                    let _ = slint::quit_event_loop();
                                },
                            );
                        }
                    }
                }
                ExportOutcome::Cancelled => {
                    app.set_export_status_text("".into());
                    app.set_status_text("Export cancelled".into());
                    #[cfg(feature = "automation")]
                    if s.auto_export_mode {
                        log::warn!(
                            "RECO_AUTOEXPORT: run cancelled, {}; quitting",
                            autoexport_vram()
                        );
                        slint::Timer::single_shot(std::time::Duration::from_millis(1000), || {
                            let _ = slint::quit_event_loop();
                        });
                    }
                }
                ExportOutcome::Failed(err) => {
                    app.set_export_status_text("".into());
                    let (title, body) = match &err {
                        reco_io::stitch_job::StitchError::EmptyOutput { .. } => (
                            "Export produced no video",
                            "The selected codec may not be supported on this hardware. Try H.264 or HEVC.".to_string(),
                        ),
                        reco_io::stitch_job::StitchError::Gpu(e) => (
                            "GPU error",
                            format!("{e}"),
                        ),
                        reco_io::stitch_job::StitchError::Calibration(e) => (
                            "Calibration error",
                            e.clone(),
                        ),
                        reco_io::stitch_job::StitchError::Session(
                            reco_core::session::SessionError::Config(detail),
                        ) => ("Export failed", detail.clone()),
                        other => (
                            "Export failed",
                            format!("{other}"),
                        ),
                    };
                    let status = format!("Export failed - {body}");
                    let msg = format!("{err}");
                    if let Some(ref t) = s.telemetry {
                        let codec = app.get_export_codec().to_string();
                        t.export_error(&msg, &codec);
                    }
                    s.toasts.push(Severity::Error, title, body);
                    crate::toast::sync_to_ui(&s.toasts, &app);
                    app.set_status_text(status.into());
                    #[cfg(feature = "automation")]
                    if s.auto_export_mode {
                        log::warn!(
                            "RECO_AUTOEXPORT: run failed ({msg}), {}; quitting",
                            autoexport_vram()
                        );
                        slint::Timer::single_shot(std::time::Duration::from_millis(1000), || {
                            let _ = slint::quit_event_loop();
                        });
                    }
                }
            }
        }
    }

    // Expire aged toasts (Tier 3a).
    if !s.toasts.is_empty() {
        let _ = s.toasts.expire(Instant::now());
    }

    // Install completed background coverage and trigger any due reclamp debounce.
    let _ = s.poll_coverage_worker();
    let reclamp_due = s
        .coverage_reclamp_after
        .is_some_and(|deadline| Instant::now() >= deadline);
    if reclamp_due {
        s.coverage_reclamp_after = None;
        s.schedule_coverage_build();
    }

    if let Some(app) = app_weak.upgrade() {
        s.sync_coverage_status(&app);
        s.sync_toasts_if_dirty(&app);
    }
    s.sync_schedule();
}

/// Advance playback and render from Slint's `BeforeRendering` notifier.
/// Returns `true` when a frame was submitted; display cadence depends on the backend.
fn vsync_render_tick(state: &Rc<RefCell<AppState>>, app_weak: &slint::Weak<RecoApp>) -> bool {
    reco_core::profile_scope!("vsync_render_tick");
    let mut s = state.borrow_mut();
    if s.is_exporting() {
        return false;
    }

    // Adaptive preview: resize render target to match the preview
    // container. Skipped during recording because the encoder was
    // initialized at a fixed resolution and the NV12 readback must
    // match. Also caps at 1920x1080 to prevent GPU starvation on
    // high-DPI displays.
    if !s.is_recording()
        && let Some(app) = app_weak.upgrade()
        && let Some(bridge) = s.bridge.as_mut()
    {
        let area_w = (app.get_preview_area_width().max(320.0) as u32).min(1920);
        let area_h = (app.get_preview_area_height().max(240.0) as u32).min(1080);
        let (cur_w, cur_h) = bridge.viewport_size();
        if area_w.abs_diff(cur_w) > 16 || area_h.abs_diff(cur_h) > 16 {
            let resize_res = bridge.resize(area_w, area_h);
            let coverage_ready = bridge.session().is_coverage_ready();
            match resize_res {
                Ok(()) => {
                    s.preview_dirty = true;
                    if !coverage_ready {
                        s.coverage_reclamp_after = None;
                        s.invalidate_coverage_state();
                        s.schedule_coverage_build();
                    } else {
                        s.coverage_panic_retry_rev = None;
                        s.coverage_worker_failed_rev = None;
                        s.clear_coverage_worker_error_status();
                    }
                }
                Err(error) => app.set_status_text(format!("Cannot resize preview: {error}").into()),
            }
        }
    }

    let camera_changed = s.resolve_camera();
    let video_advanced = match s.playback.tick() {
        Ok(advanced) => {
            s.playback_tick_error_throttle.reset();
            advanced
        }
        Err(e) => {
            if let Some(emit) = s.playback_tick_error_throttle.record_display(&e) {
                log::error!("Playback tick error: {e}{}", emit.suffix());
            }
            if let Some(app) = app_weak.upgrade() {
                app.set_status_text(format!("Error: {e}").into());
            }
            false
        }
    };

    if let Some(app) = app_weak.upgrade()
        && app.get_playing() != (s.playback.state() == PlayState::Playing)
    {
        app.set_playing(s.playback.state() == PlayState::Playing);
        if s.playback.state() == PlayState::Finished {
            app.set_status_text("Playback finished".into());
        }
    }

    let was_dirty = s.preview_dirty;
    // Poll readiness while paused without submitting unchanged video frames.
    s.preview_dirty = false;
    if !(camera_changed || video_advanced || was_dirty) {
        if let Some(app) = app_weak.upgrade() {
            s.sync_coverage_status(&app);
            s.sync_toasts_if_dirty(&app);
        }
        s.sync_schedule();
        return false;
    }

    let img = s.render_current();
    if let Some(error) = s.recording_error.take() {
        let _ = s.stop_recording();
        if let Some(app) = app_weak.upgrade() {
            app.set_recording(false);
            s.toasts
                .push(crate::toast::Severity::Error, "Recording failed", error);
        }
    }
    let submitted = if let (Some(app), Some(img)) = (app_weak.upgrade(), img) {
        s.displayed_view = (!s.lens_preview_active).then_some((
            ViewportSize {
                width: img.size().width,
                height: img.size().height,
            },
            s.pose.current_pose(),
        ));
        s.set_preview_frame(&app, img);
        field_editor::sync(&mut s, &app);
        let fps = s.playback.fps();
        let total = s.playback.total_frames().unwrap_or(0);
        sync_frame_display(&app, s.playback.frame_index(), total, fps);
        // Show the accepted pose, including any geometric FOV cap.
        let current = s.pose.current_pose();
        app.set_fov(current.fov_degrees);
        true
    } else {
        false
    };
    if let Some(app) = app_weak.upgrade() {
        let is_playing = s.playback.state() == PlayState::Playing;
        if app.get_playing() != is_playing {
            app.set_playing(is_playing);
        }
        s.sync_coverage_status(&app);
        s.sync_toasts_if_dirty(&app);
    }
    s.sync_schedule();
    submitted
}

/// GPU free/used VRAM (MB) via `nvidia-smi`, for repeat-export leak logging.
/// Returns a short descriptive string; never fails the run.
#[cfg(feature = "automation")]
fn autoexport_vram() -> String {
    std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.free,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| format!("free/used MB = {}", s.trim()))
        .unwrap_or_else(|| "nvidia-smi unavailable".into())
}

/// Output path for repeat-export run `n`: `base_n.ext` (1-based), so successive
/// runs in one session do not overwrite each other.
#[cfg(feature = "automation")]
fn autoexport_run_path(base: &std::path::Path, n: u32) -> PathBuf {
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("export");
    let ext = base.extension().and_then(|e| e.to_str()).unwrap_or("mp4");
    let name = format!("{stem}_{n}.{ext}");
    base.with_file_name(name)
}

/// Execute an [`AutoloadSpec`]: set inputs + calibration, build the preview,
/// and optionally start an export. Dev/test hook (RECO_AUTOLOAD) only.
#[cfg(feature = "automation")]
fn run_autoload(
    state: &Rc<RefCell<AppState>>,
    app_weak: &slint::Weak<RecoApp>,
    spec: AutoloadSpec,
) {
    log::info!(
        "RECO_AUTOLOAD: preloading {} left + {} right segment(s), cal {}",
        spec.left.len(),
        spec.right.len(),
        spec.cal.display()
    );
    let make_input = |paths: &[PathBuf]| {
        reco_io::FileInput::from_segments(paths.to_vec()).expect("non-empty autoload segments")
    };
    {
        let mut s = state.borrow_mut();
        s.left_input = Some(make_input(&spec.left));
        s.left_path = Some(spec.left[0].clone());
        s.right_input = (!spec.right.is_empty()).then(|| make_input(&spec.right));
        s.right_path = spec.right.first().cloned();
        if let Some(app) = app_weak.upgrade() {
            app.set_left_path(display_name(&spec.left[0]).into());
            app.set_right_path(
                spec.right
                    .first()
                    .map(|p| display_name(p))
                    .unwrap_or_default()
                    .into(),
            );
        }
    }
    if !load_calibration_and_update(state, app_weak, spec.cal) {
        return;
    }
    if let Some(exp) = spec.export
        && let Some(app) = app_weak.upgrade()
    {
        // Repeat-export driver: run `exp.repeats` exports back-to-back in this
        // one session so a cross-export GPU leak shows up as VRAM that never
        // returns to baseline. The completion handler re-triggers the next run
        // and quits when done. `remaining` counts runs AFTER this first one.
        {
            let mut s = state.borrow_mut();
            s.auto_export_mode = true;
            s.auto_export_total = exp.repeats;
            s.auto_export_done = 0;
            s.auto_export_base = Some(exp.output.clone());
        }
        let first_out = autoexport_run_path(&exp.output, 1);
        app.set_export_output_path(first_out.display().to_string().into());
        if let Some(model) = &exp.model {
            app.set_export_autocam_enabled(true);
            app.set_export_model_path(model.display().to_string().into());
            app.set_export_tracking_mode("field".into());
            app.set_export_lookahead_secs(exp.lookahead_secs);
        }
        log::info!(
            "RECO_AUTOEXPORT: baseline {}; starting export 1/{} -> {} (lookahead {}s)",
            autoexport_vram(),
            exp.repeats,
            first_out.display(),
            exp.lookahead_secs
        );
        app.invoke_start_export();
    }
}

fn try_init_and_update(state: &Rc<RefCell<AppState>>, app_weak: &slint::Weak<RecoApp>) {
    let mut s = state.borrow_mut();
    if let Some(app) = app_weak.upgrade() {
        sync_segments(&s, &app);
    }
    // Capture the pre-init clip length so we can distinguish an input
    // change (new load / appended segments) from a calibration-only
    // reload further down.
    let prev_total = s.playback.total_frames();
    let result = s.try_init();
    if result.is_err() {
        // Selected inputs now differ from the old playback. Do not keep rendering that old source.
        s.unload_pipeline();
    }
    update_preview_ui(&mut s, app_weak, result, prev_total);
}

fn load_calibration_and_update(
    state: &Rc<RefCell<AppState>>,
    app_weak: &slint::Weak<RecoApp>,
    path: PathBuf,
) -> bool {
    let mut s = state.borrow_mut();
    let prev_total = s.playback.total_frames();
    let had_bridge = s.bridge.is_some();
    match s.load_calibration(path.clone()) {
        Ok(ready) => {
            s.review_calibration = None;
            s.user_settings.push_calibration(path.clone());
            if let Some(app) = app_weak.upgrade() {
                app.set_calibration_needs_review(false);
                app.set_calibration_review_summary("".into());
                app.set_calibration_path(display_name(&path).into());
                app.set_cal_dirty(false);
                app.set_lens_dirty(false);
                if ready {
                    app.set_files_loaded(true);
                } else {
                    s.sync_unloaded_preview_ui(&app);
                }
                s.sync_calibration_controls(&app);
                app.set_fix_left_optics(false);
                app.set_fix_right_optics(false);
                set_lens_profile_props(&app, None, None);
                sync_recent_paths(&s.user_settings, &app);
                sync_segments(&s, &app);
            }
            update_preview_ui(&mut s, app_weak, Ok(ready), prev_total);
            ready
        }
        Err(error) => {
            log::error!("Calibration load failed: {error}");
            if let Some(app) = app_weak.upgrade() {
                if had_bridge && s.bridge.is_none() {
                    let (title, _) = classify_init_error(&error);
                    s.sync_unloaded_preview_ui(&app);
                    app.set_status_text(title.into());
                }
                s.toasts
                    .push(Severity::Error, "Calibration unchanged", error);
                s.sync_toasts(&app);
            }
            false
        }
    }
}

fn update_preview_ui(
    s: &mut AppState,
    app_weak: &slint::Weak<RecoApp>,
    result: Result<bool, String>,
    prev_total: Option<u64>,
) {
    if let Some(app) = app_weak.upgrade() {
        app.set_recording(s.is_recording());
    }
    match result {
        Ok(true) => {
            let fps = s.playback.fps();
            let total = s.playback.total_frames().unwrap_or(0);

            s.clamp_targets();
            let clamped_fov = s.pose.current_fov_deg();
            let img = s.render_current();
            if let Some(error) = s.recording_error.take() {
                let _ = s.stop_recording();
                if let Some(app) = app_weak.upgrade() {
                    app.set_recording(false);
                    s.toasts
                        .push(crate::toast::Severity::Error, "Recording failed", error);
                    s.sync_toasts(&app);
                }
            }
            if let Some(app) = app_weak.upgrade() {
                app.set_files_loaded(true);
                app.set_has_roi(
                    s.calibration
                        .as_ref()
                        .and_then(|c| c.field_corners.as_ref())
                        .is_some(),
                );
                sync_frame_display(&app, s.playback.frame_index(), total, fps);
                app.set_fps(fps as f32);
                app.set_status_text(format!("Ready - {:.0} fps - {total} frames", fps).into());
                // The export trim defaults to the whole clip. When the input
                // length changes (new file, appended segments, or a shorter
                // clip) a previously seeded trim end would stick to the old
                // duration and silently truncate the export, so refresh it
                // here. A manual trim survives a calibration-only reload,
                // where the frame total is unchanged.
                if prev_total != Some(total) && fps > 0.0 {
                    let clip_secs = total as f32 / fps as f32;
                    app.set_clip_duration_secs(clip_secs);
                    app.set_export_start_secs(0.0);
                    app.set_export_end_secs(clip_secs);
                    log::info!(
                        "Export trim reset to full clip ({clip_secs:.1}s, {total} frames) after input change"
                    );
                }
                if let Some(img) = img {
                    s.displayed_view = (!s.lens_preview_active).then_some((
                        ViewportSize {
                            width: img.size().width,
                            height: img.size().height,
                        },
                        s.pose.current_pose(),
                    ));
                    s.set_preview_frame(&app, img);
                    field_editor::sync(s, &app);
                }
                app.set_fov(clamped_fov);
                // Lens fine-tune sliders are seeded from the loaded
                // calibration's camera params either way; the Lens
                // fine-tune section is gated on `files-loaded` in Slint.
                s.sync_calibration_controls(&app);
                // Seed export dialog output filename suggestion to
                // sit next to the left-video file for convenience.
                let left_path = s.left_path.clone();
                if let Some(left_path) = left_path {
                    let suggested = left_path.with_file_name(format!(
                        "{}_stitched.mp4",
                        left_path
                            .file_stem()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_else(|| "reco".into())
                    ));
                    app.set_export_output_path(suggested.to_string_lossy().to_string().into());
                }

                if let Some(ref t) = s.telemetry {
                    let gpu = s
                        .bridge
                        .as_ref()
                        .and_then(|b| b.session().gpu())
                        .map(|g| format!("{} ({:?})", g.gpu_name(), g.backend_name()))
                        .unwrap_or_else(|| "unknown".into());
                    let os = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
                    let (ai_status, _) = ai_capability_summary();
                    t.context(&gpu, &os, &ai_status);
                    let (w, h) = s.playback.input_dimensions().unwrap_or((0, 0));
                    let fps = s.playback.fps();
                    let decoder = s
                        .bridge
                        .as_ref()
                        .map(|_| "D3D11VA/NVDEC/VT")
                        .unwrap_or("unknown");
                    let sync_us = s
                        .calibration
                        .as_ref()
                        .map(|c| c.sync_offset_us)
                        .unwrap_or(0);
                    t.source_info(w, h, fps, decoder, sync_us);
                }
            }
        }
        Ok(false) => {
            if let Some(app) = app_weak.upgrade() {
                let status = if s.shared_gpu.is_some() {
                    "Select a calibration and its video inputs"
                } else {
                    "GPU preview unavailable"
                };
                app.set_status_text(status.into());
            }
        }
        Err(e) => {
            log::error!("Init error: {e}");
            if let Some(app) = app_weak.upgrade() {
                // Source validation emits "invalid input path (...): <reason>" for
                // validation failures. Classify so the toast carries a
                // reason-specific title; fall back to generic "Init
                // failed" otherwise.
                let (title, body) = classify_init_error(&e);
                app.set_status_text(title.clone().into());
                s.sync_unloaded_preview_ui(&app);
                s.toasts.push(Severity::Error, title, body);
                s.sync_toasts(&app);
            }
        }
    }
    s.sync_schedule();
}

/// Inspect an init error string and decide what to show the user.
///
/// `SourceError::InvalidPath` display format is
/// `"invalid input path (path): reason"`. We substring-match to pick
/// a friendlier title; the full stringified error becomes the body.
fn classify_init_error(err: &str) -> (String, String) {
    if err.contains("invalid input path") {
        let title = if err.contains("file not found") {
            "File not found"
        } else if err.contains("permission denied") {
            "Permission denied"
        } else if err.contains("file is empty") {
            "Empty file"
        } else if err.contains("not a regular file") {
            "Not a video file"
        } else {
            "Invalid file"
        };
        (title.to_string(), err.to_string())
    } else {
        ("Init failed".to_string(), err.to_string())
    }
}

/// Format an actionable review summary combining the failing gate reason with per-pair metrics.
fn format_calibration_review_summary(
    reason: &str,
    checks: &[reco_calibrate::OverlapCheck],
) -> String {
    if checks.is_empty() {
        return reason.to_string();
    }
    let pairs: Vec<String> = checks
        .iter()
        .enumerate()
        .map(|(idx, c)| match (c.median_pixels, c.p95_pixels) {
            (Some(med), Some(p95)) => {
                format!(
                    "#{} {}m (med {med:.2}, p95 {p95:.2} px)",
                    idx + 1,
                    c.matches
                )
            }
            _ => format!("#{} {}m", idx + 1, c.matches),
        })
        .collect();
    format!("{reason}\nPairs: {}", pairs.join(" | "))
}

/// Handle a calibration result from the background thread.
fn handle_calibration_result(
    result: CalibrationResult,
    state: &mut AppState,
    app_weak: &slint::Weak<RecoApp>,
    explicit_preview: bool,
) {
    if let Some(app) = app_weak.upgrade() {
        app.set_calibrating(false);
    }

    match result {
        Ok(output) => {
            let confirmed = output.assessment == reco_calibrate::CalibrationAssessment::Confirmed;
            let review_summary = match &output.assessment {
                reco_calibrate::CalibrationAssessment::NeedsReview { reason, .. } => Some((
                    reason.clone(),
                    format_calibration_review_summary(reason, &output.overlap_checks),
                )),
                reco_calibrate::CalibrationAssessment::Confirmed => None,
            };
            if let Some((reason, summary)) = &review_summary
                && !explicit_preview
            {
                state
                    .toasts
                    .push(Severity::Warn, "Calibration needs review", summary.clone());
                if let Some(app) = app_weak.upgrade() {
                    app.set_calibration_needs_review(true);
                    app.set_calibration_review_summary(summary.clone().into());
                    app.set_status_text(format!("Review calibration: {reason}").into());
                    crate::toast::sync_to_ui(&state.toasts, &app);
                }
                state.review_calibration =
                    Some((output, calibration_job::CalibrationSnapshot::new(state)));
                return;
            }
            let total_matches = output.total_matches;
            if let Some(ref t) = state.telemetry {
                t.calibration_complete(confirmed, total_matches);
            }
            let left_profile = output.left_lens_profile.clone();
            let right_profile = output.right_lens_profile.clone();
            let prev_total = state.playback.total_frames();
            let had_bridge = state.bridge.is_some();
            match state.init_with_calibration(output.calibration) {
                Ok(()) => {
                    let fps = state.playback.fps();
                    let total = state.playback.total_frames().unwrap_or(0);

                    let left_supplied = matches!(
                        left_profile.as_ref().map(|info| &info.source),
                        Some(reco_calibrate::ProfileSource::Supplied)
                    );
                    let right_supplied = matches!(
                        right_profile.as_ref().map(|info| &info.source),
                        Some(reco_calibrate::ProfileSource::Supplied)
                    );
                    if !left_supplied {
                        state.lens_profile_ids[0] = None;
                    }
                    if !right_supplied {
                        state.lens_profile_ids[1] = None;
                    }
                    // Keep the intended destination on failure so Save cannot overwrite an older document.
                    state.calibration_path = state.left_path.as_ref().map(|left| {
                        left.with_file_name(format!(
                            "{}_calibration.json",
                            left.file_stem()
                                .map(|s| s.to_string_lossy().into_owned())
                                .unwrap_or_else(|| "reco".into())
                        ))
                    });
                    let saved = if !confirmed {
                        false
                    } else {
                        match state.save_calibration() {
                            Ok(()) => {
                                if let Some(path) = &state.calibration_path {
                                    state.user_settings.push_calibration(path.clone());
                                }
                                true
                            }
                            Err(error) => {
                                log::warn!("Failed to auto-save calibration: {error}");
                                state
                                    .toasts
                                    .push(Severity::Error, "Calibration not saved", error);
                                false
                            }
                        }
                    };
                    update_preview_ui(state, app_weak, Ok(true), prev_total);

                    if let Some(app) = app_weak.upgrade() {
                        let cal_label = state
                            .calibration_path
                            .as_ref()
                            .map(|p| display_name(p))
                            .unwrap_or_else(|| "(auto-calibrated)".into());
                        app.set_calibration_path(cal_label.into());
                        sync_recent_paths(&state.user_settings, &app);
                        app.set_status_text(
                            format!("Auto-calibrated - {:.0} fps - {total} frames", fps,).into(),
                        );
                        set_lens_profile_props(&app, left_profile, right_profile);
                        app.set_cal_dirty(!saved);
                        app.set_lens_dirty(false);
                        crate::toast::sync_to_ui(&state.toasts, &app);

                        if !confirmed {
                            let preview_body = review_summary
                                .as_ref()
                                .map(|(reason, _)| {
                                    format!("{reason} Use Save to accept this candidate.")
                                })
                                .unwrap_or_else(|| {
                                    "Inspect the seam and use Save to accept this candidate.".into()
                                });
                            state.toasts.push(
                                Severity::Warn,
                                "Unsaved calibration preview",
                                preview_body,
                            );
                            crate::toast::sync_to_ui(&state.toasts, &app);
                        }
                    }
                }
                Err(e) => {
                    log::error!("Post-calibration init: {e}");
                    if let Some(app) = app_weak.upgrade() {
                        if had_bridge && state.bridge.is_none() {
                            state.sync_unloaded_preview_ui(&app);
                        }
                        app.set_status_text("Post-calibration init failed".into());
                        state.toasts.push(Severity::Error, "Init failed", e.clone());
                        crate::toast::sync_to_ui(&state.toasts, &app);
                    }
                }
            }
        }
        Err(reco_calibrate::video::CalibrateVideosError::TimingRequired) => {
            if let Some(app) = app_weak.upgrade() {
                app.set_status_text("Match an event in both recordings. Enter the right frame minus the left frame, then calibrate again.".into());
            }
        }
        Err(e) => {
            log::error!("Auto-calibration failed: {e}");
            if let Some(ref t) = state.telemetry {
                t.calibration_error(&e.to_string());
            }
            if let Some(app) = app_weak.upgrade() {
                app.set_status_text("Calibration failed".into());
                // Toast wants a display-ready message; stringify at
                // the UI boundary (not across the mpsc channel).
                state
                    .toasts
                    .push(Severity::Error, "Auto-calibration failed", e.to_string());
                crate::toast::sync_to_ui(&state.toasts, &app);
            }
        }
    }
}

const RELEASES_TAG_BASE_URL: &str = "https://github.com/reco-project/video-stitcher/releases/tag";

/// Validate a GitHub release tag and build its release page URL.
///
/// Rejects empty tags, path traversal, and characters outside the safe ASCII
/// tag alphabet so user-initiated browser opens cannot navigate to unexpected
/// URLs.
fn update_release_url(tag: &str) -> Option<String> {
    let tag = tag.trim();
    let valid = !tag.is_empty()
        && tag.as_bytes()[0].is_ascii_alphanumeric()
        && !tag.contains("..")
        && tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'));
    valid.then(|| format!("{RELEASES_TAG_BASE_URL}/{tag}"))
}

/// Return `true` when `tag` is a valid release tag strictly newer than `current`.
fn is_newer_release_tag(tag: &str, current: &str) -> bool {
    if update_release_url(tag).is_none() {
        return false;
    }
    let latest = tag.trim().trim_start_matches('v');
    let parse_ver = |s: &str| -> Option<Vec<u64>> {
        s.split(&['.', '-'][..])
            .take(3)
            .map(|p| p.parse().ok())
            .collect()
    };
    parse_ver(latest)
        .zip(parse_ver(current))
        .is_some_and(|(l, c)| l > c)
}

/// Apply a pending update tag from the background checker to the toolbar button
/// and toast stack without auto-opening a browser.
fn apply_pending_update(
    update_check: &Mutex<Option<String>>,
    toasts: &mut ToastManager,
    app: &RecoApp,
) -> bool {
    let Ok(mut guard) = update_check.try_lock() else {
        return false;
    };
    let Some(tag) = guard.take() else {
        return false;
    };
    let tag = tag.trim();
    if update_release_url(tag).is_none() {
        log::warn!("Ignoring invalid update release tag: {tag:?}");
        return false;
    }
    toasts.push_with_ttl(
        Severity::Info,
        format!("Update available: {tag}"),
        "Click \"Update available\" in the toolbar to open the download page.",
        Duration::from_secs(30),
    );
    log::info!("Toast pushed for update {tag}");
    crate::toast::sync_to_ui(toasts, app);
    app.set_update_available(true);
    app.set_update_tag(tag.into());
    true
}

/// Wire the toolbar's `open-update-page` callback to open the validated release
/// URL via `open_url` only while an update is marked available.
fn install_open_update_page_handler<F>(app: &RecoApp, mut open_url: F)
where
    F: FnMut(&str) + 'static,
{
    let app_weak = app.as_weak();
    app.on_open_update_page(move || {
        let Some(app) = app_weak.upgrade() else {
            return;
        };
        if !app.get_update_available() {
            return;
        }
        let tag = app.get_update_tag();
        let Some(url) = update_release_url(tag.as_str()) else {
            log::warn!(
                "Cannot open update page for invalid tag: {:?}",
                tag.as_str()
            );
            return;
        };
        open_url(&url);
    });
}

#[cfg(test)]
pub(crate) fn headless_workspace() -> (
    RecoApp,
    Rc<slint::platform::software_renderer::MinimalSoftwareWindow>,
) {
    use slint::platform::software_renderer::{MinimalSoftwareWindow, RepaintBufferType};
    struct HeadlessPlatform(Rc<MinimalSoftwareWindow>);
    impl slint::platform::Platform for HeadlessPlatform {
        fn create_window_adapter(
            &self,
        ) -> Result<Rc<dyn slint::platform::WindowAdapter>, slint::PlatformError> {
            Ok(self.0.clone())
        }
    }
    let window = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
    slint::platform::set_platform(Box::new(HeadlessPlatform(window.clone()))).unwrap();
    let app = RecoApp::new().unwrap();
    app.show().unwrap();
    (app, window)
}

#[cfg(test)]
mod logging_tests {
    #[test]
    fn gui_logging_subprocess_helper() {
        let Ok(mode) = std::env::var("RECO_GUI_LOG_TEST_MODE") else {
            return;
        };
        let log_path = std::env::var_os("RECO_GUI_LOG_TEST_FILE").map(std::path::PathBuf::from);
        let _guard = crate::init_tracing_with_log_path(log_path);
        match mode.as_str() {
            "default" => {
                assert_eq!(log::max_level(), log::LevelFilter::Info);
            }
            "panic_hook" => {
                crate::install_panic_hook();
                let res = std::thread::Builder::new()
                    .name("gui-panic-worker".into())
                    .spawn(|| panic!("boom-gui-panic"))
                    .unwrap()
                    .join();
                assert!(res.is_err());
            }
            other => panic!("unknown test mode: {other}"),
        }
    }

    #[test]
    fn gui_logging_fastpath_and_panic_hook() {
        let dir = tempfile::tempdir().unwrap();
        let run = |mode: &str| {
            let log_file = dir.path().join(format!("gui-{mode}.log"));
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "logging_tests::gui_logging_subprocess_helper",
                    "--nocapture",
                ])
                .env("RECO_GUI_LOG_TEST_MODE", mode)
                .env("RECO_GUI_LOG_TEST_FILE", &log_file)
                .env_remove("RUST_LOG")
                .env_remove("RECO_TRACE_PATH")
                .output()
                .unwrap();
            assert!(out.status.success(), "{mode} failed: {out:?}");
            let file_text = std::fs::read_to_string(&log_file).unwrap_or_default();
            format!(
                "{}{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
                file_text
            )
        };

        let _ = run("default");
        let combined = run("panic_hook");
        assert!(combined.contains("gui-panic-worker"), "output: {combined}");
        assert!(combined.contains("boom-gui-panic"), "output: {combined}");
        assert!(combined.contains("backtrace"), "output: {combined}");
        assert!(
            combined.contains("0:"),
            "missing captured backtrace frame in output: {combined}"
        );
    }

    #[test]
    fn bug_report_uses_shared_gpu_and_redacts_paths_and_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("reco-gui.log");
        let prev_path = crate::logging::prev_log_path(&log_path);
        std::fs::write(
            &prev_path,
            "ERROR Prior crash opening C:\\Users\\Charlie\\Videos\\left.mp4 from rtsp://admin:pw@10.0.0.5:554/ch1\n",
        )
        .unwrap();
        std::fs::write(
            &log_path,
            "INFO Loaded /home/alice/match.mp4 and /Users/bob/cal.json\n\
             INFO Stream rtmps://live.example.com/app/secret_stream_key\n",
        )
        .unwrap();

        let mut state = crate::AppState::new(Default::default());
        state.calibration_path = Some(std::path::PathBuf::from("/home/alice/matches/stadium.json"));

        let no_gpu_report =
            crate::build_bug_report_with_log_path(&state, &slint::Weak::default(), Some(&log_path));
        assert!(
            no_gpu_report.contains("- GPU: no GPU context\n"),
            "{no_gpu_report}"
        );
        assert!(
            no_gpu_report.contains("- Calibration: stadium.json\n"),
            "{no_gpu_report}"
        );
        assert!(!no_gpu_report.contains("alice"), "{no_gpu_report}");
        assert!(!no_gpu_report.contains("bob"), "{no_gpu_report}");
        assert!(!no_gpu_report.contains("Charlie"), "{no_gpu_report}");
        assert!(!no_gpu_report.contains("admin:pw"), "{no_gpu_report}");
        assert!(
            !no_gpu_report.contains("secret_stream_key"),
            "{no_gpu_report}"
        );
        assert!(
            no_gpu_report.contains("Prior crash opening <HOME>/Videos\\left.mp4"),
            "{no_gpu_report}"
        );
        assert!(
            no_gpu_report.contains("rtsp://<redacted>@10.0.0.5:554/ch1"),
            "{no_gpu_report}"
        );
        assert!(
            no_gpu_report.contains("rtmps://live.example.com/app/<redacted>"),
            "{no_gpu_report}"
        );
        assert!(
            no_gpu_report.contains("Loaded <HOME>/match.mp4 and <HOME>/cal.json"),
            "{no_gpu_report}"
        );

        match reco_core::gpu::GpuContext::new_blocking() {
            Ok(gpu) => {
                let expected_gpu =
                    format!("- GPU: {} ({:?})\n", gpu.gpu_name(), gpu.backend_name());
                state.shared_gpu = Some(gpu);
                let gpu_report = crate::build_bug_report_with_log_path(
                    &state,
                    &slint::Weak::default(),
                    Some(&log_path),
                );
                assert!(
                    gpu_report.contains(&expected_gpu),
                    "expected {expected_gpu:?} in:\n{gpu_report}"
                );
                assert!(!gpu_report.contains("no GPU context"), "{gpu_report}");
            }
            Err(
                error @ (reco_core::gpu::GpuError::NoAdapter
                | reco_core::gpu::GpuError::AdapterRequest(_)),
            ) => {
                assert!(
                    std::env::var("RECO_REQUIRE_GPU").is_err(),
                    "GPU required: {error}"
                );
            }
            Err(error) => panic!("GPU init: {error}"),
        }
    }

    #[test]
    fn tick_error_throttles_reset_on_recovery_and_pipeline_reset() {
        use reco_core::log_throttle::ThrottleEmission;

        let state = std::rc::Rc::new(std::cell::RefCell::new(crate::AppState::new(
            Default::default(),
        )));

        {
            let mut s = state.borrow_mut();
            assert!(
                s.playback_tick_error_throttle
                    .record_display("decode err")
                    .is_some()
            );
            assert!(
                s.playback_tick_error_throttle
                    .record_display("decode err")
                    .is_some()
            );
            assert!(
                s.playback_tick_error_throttle
                    .record_display("decode err")
                    .is_none()
            );
        }

        // A successful playback tick resets the playback tick error throttle.
        assert!(!crate::vsync_render_tick(&state, &slint::Weak::default()));
        assert_eq!(
            state
                .borrow_mut()
                .playback_tick_error_throttle
                .record_display("decode err"),
            Some(ThrottleEmission {
                occurrence: 1,
                suppressed: 0,
            })
        );

        // Resetting the pipeline clears both render and playback tick throttles.
        {
            let mut s = state.borrow_mut();
            assert!(
                s.render_error_throttle
                    .record_display("Render error: lost")
                    .is_some()
            );
            assert!(
                s.render_error_throttle
                    .record_display("Render error: lost")
                    .is_some()
            );
            assert!(
                s.render_error_throttle
                    .record_display("Render error: lost")
                    .is_none()
            );
            s.reset_pipeline();
            assert_eq!(
                s.render_error_throttle.record_display("Render error: lost"),
                Some(ThrottleEmission {
                    occurrence: 1,
                    suppressed: 0,
                })
            );
            assert_eq!(
                s.playback_tick_error_throttle.record_display("decode err"),
                Some(ThrottleEmission {
                    occurrence: 1,
                    suppressed: 0,
                })
            );
        }
    }
}
