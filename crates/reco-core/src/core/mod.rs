//! `StitchCore` - push-first canonical entry point for the stitching engine.
//!
//! Live sports production is the primary use case, so the canonical
//! API is push-based: consumers call `StitchCore::submit_frame`
//! whenever a new frame set is ready, and the
//! core owns the render substrate, readback, detection, pose
//! resolution, coverage, and the replay ring buffer.
//!
//! Batch file processing layers a thin pull-adapter on top
//! (`StitchSession::run`, available with the `gpu` feature).
//!
//! ## Foundation traits
//!
//! `StitchCore` composes the foundation traits:
//!
//! - [`Projection`](crate::calibration::Projection) and [`SphericalMap`](crate::projection::SphericalMap)
//!   unify multi-camera rigs and mono surfaces ([`CameraRig`](crate::projection::CameraRig),
//!   [`Panini`](crate::projection::Panini),
//!   [`Equirectangular`](crate::projection::Equirectangular),
//!   [`Cylinder`](crate::projection::Cylinder)). The executor reads it
//!   through the document; the engine reads it back for coverage
//!   construction.
//! - [`crate::detect::detector::Detector`] - collapsed CPU/CUDA/Metal
//!   detector contract with `DetectorError` for remote-inference futures.
//!   Wired via `StitchCore::set_detector`; detection loops use `StitchCore::detection_due` for scheduling and map detections to world-reference angles before tracking. Explicit render-at-pose methods do not run detection.
//!
//! ## Sub-modules
//!
//! - `types` - error types, config, render outcome, replay frame, recorder traits
//! - `replay_buffer` - bounded-duration ring buffer for replay frames
//! - `render` - submit and render-at-pose methods
//! - `replay_management` - stacked replay recorder wiring (CPU + GPU paths)
//! - `pose` - pose resolution, detection scheduling, panorama mapping

mod calibration_update;
mod coverage_motion;
mod pose;
mod render;
pub mod replay_buffer;
mod replay_management;
#[cfg(test)]
mod submission_tests;
pub mod types;

#[cfg(feature = "gpu")]
pub use crate::render::preview::PreviewFrame;

use std::time::{Duration, Instant};

use crate::calibration::Calibration;
use crate::detect::detector::Detector;
use crate::detect::mapped_detection::MappedDetection;
use crate::detect::panner::Panner;
use crate::detect::tracker::Tracker;
use crate::geometry::{RenderPose, WorldPose};
#[cfg(feature = "gpu")]
use crate::gpu::rgba_readback::RgbaReadback;
#[cfg(feature = "gpu")]
use crate::gpu::yuv_stack_packer::YuvStackPacker;
use crate::stitch::{Executor, StitchExecutor};

use self::replay_buffer::ReplayBuffer;
#[cfg(feature = "gpu")]
use self::types::StackedReplayGpuRecorder;
use self::types::{StackedReplayRecorder, StitchCoreError};

/// Canonical push-first stitching core.
///
/// See the module-level docs for design rationale. `StitchCore` owns:
///
/// - An [`Executor`] (CPU or GPU) - the render substrate, which itself
///   owns the active calibration and its projection geometry
///   (and, on the GPU arm, the wgpu pipeline).
/// - An `RgbaReadback` triple-buffered staging ring for CPU delivery
///   (GPU executors only; the CPU path returns owned bytes).
/// - A lazily derived coverage controller shared by manual input and automatic motion.
/// - Optional [`Tracker`]s and an optional [`Panner`] that together
///   drive the viewport pose, plus a pipeline-stage chain.
/// - An optional [`ReplayBuffer`].
///
/// Detection is wired through [`Detector`]. Frame loops dispatch supported detector inputs, map results to world-reference angles, update trackers and request a world-space pose from the panner. Explicit render-at-pose methods render an already resolved pose without advancing that chain.
pub struct StitchCore {
    /// Receives completed atlas readbacks when attached via
    /// [`Self::set_stacked_gpu_recorder`]. Drop it before the executor
    /// and packer so the encoder can close during unwind. Explicit
    /// [`Self::clear_stacked_gpu_recorder`] drains pending atlases first.
    #[cfg(feature = "gpu")]
    pub(crate) stacked_gpu_recorder: Option<Box<dyn StackedReplayGpuRecorder>>,

    pub(crate) executor: Executor,
    /// Pipelined RGBA delivery ring, allocated on the first GPU push submission. Texture-only previews, NV12 delivery and CPU executors do not allocate it.
    #[cfg(feature = "gpu")]
    pub(crate) readback: Option<RgbaReadback>,
    /// The last CPU-stitched frame - the synchronous dual of the GPU
    /// staging ring. [`RenderOutcome::Rgba`](self::types::RenderOutcome)
    /// borrows from it on the CPU arm; empty on GPU engines.
    pub(crate) cpu_frame: Vec<u8>,
    pub(crate) output_width: u32,
    pub(crate) output_height: u32,

    pub(crate) coverage_motion: Option<crate::projection::coverage::controller::Controller>,
    pub(crate) coverage_error: Option<String>,

    /// Per-class trackers that feed a shared [`WorldState`](crate::detect::tracker::WorldState)
    /// consumed by [`StitchCore::panner`]. Slot-based on purpose:
    /// `ball_tracker` fills `world.ball`, `player_tracker` fills
    /// `world.players`. An attached panner also runs without trackers,
    /// receiving an empty world state.
    pub(crate) ball_tracker: Option<Box<dyn Tracker>>,
    pub(crate) player_tracker: Option<Box<dyn Tracker>>,
    /// Camera-motion policy. Consumes the assembled
    /// [`WorldState`](crate::detect::tracker::WorldState) each frame and emits
    /// a [`WorldPose`]. When unset, the last world request is retained.
    pub(crate) panner: Option<Box<dyn Panner>>,
    /// Latest world-space request. Used for render-pose resolution and passed as the previous pose on the next panner update.
    pub(crate) requested_world_pose: WorldPose,

    /// Structured observability sink for the detect -> track -> pan
    /// chain (see [`crate::detect::pipeline_event`]). Owned by the
    /// engine so push consumers (`submit_frame_*`) and the pull
    /// session trace through the same slot.
    pub(crate) event_sink: Option<Box<dyn crate::detect::pipeline_event::PipelineEventSink>>,

    pub(crate) detector: Option<Box<dyn Detector>>,
    detection_filter: Option<Box<dyn crate::detect::DetectionFilter>>,
    /// How often detection runs. 1 = every frame (default), higher =
    /// skip frames. On skipped frames the panner still ticks with
    /// the previously tracked detections.
    pub(crate) detection_interval: u64,
    /// Latest successful observations per camera, retained between measurements.
    pub(crate) last_detections: Vec<MappedDetection>,
    /// Cameras with successful measurements not yet consumed by a tracker tick.
    pub(crate) fresh_cameras: Vec<crate::geometry::CameraIndex>,
    /// Capture time of each camera's last successfully analysed image.
    pub(crate) detected_capture_times: Vec<Option<i64>>,

    pub(crate) replay: Option<ReplayBuffer>,

    /// Optional stacked-video replay recorder attached via
    /// [`Self::set_stacked_recorder`]. Runs before rendering stereo YUV420P submits (not RGBA - see [`StackedReplayRecorder`] docs).
    /// Decouples reco-core from the actual encoder implementation
    /// (lives in reco-io under `ffmpeg`) so mobile / wasm
    /// builds that skip reco-io see no replay-recording code.
    pub(crate) stacked_recorder: Option<Box<dyn StackedReplayRecorder>>,

    /// Optional GPU-pack packer attached via
    /// [`Self::enable_gpu_stacked_replay`]. Holds the compute
    /// pipelines and triple-buffered staging ring. `None` when the
    /// session runs on a CPU-pack (or no replay) path.
    #[cfg(feature = "gpu")]
    pub(crate) stacked_packer: Option<YuvStackPacker>,

    /// Apply coverage constraints to automatic presentation and direct interaction. Explicit render-at-pose methods bypass this policy.
    pub(crate) constrained_look: bool,

    /// Optional fixed render-space pose (e.g. native panorama export). When set,
    /// pose resolution emits this exact pose for every frame without coverage clamping.
    pub(crate) fixed_render_pose: Option<RenderPose>,

    pub(crate) frame_count: u64,
    pub(crate) session_start: Option<Instant>,
}

impl StitchCore {
    /// Build a new core around an executor - GPU or CPU, the engine's
    /// orchestration is the same.
    ///
    /// The executor owns the render substrate and the projection (see
    /// `GpuExecutorConfig` (with the `gpu` feature) /
    /// [`CpuExecutor::new`](crate::stitch::CpuExecutor::new)); the
    /// engine layers orchestration on top: detection, pose resolution,
    /// coverage clamping, replay, and delivery. Enable the replay ring
    /// after construction via [`Self::enable_replay_buffer`].
    pub fn new(executor: Executor) -> Result<Self, StitchCoreError> {
        let (output_width, output_height) = {
            let viewport = executor.viewport_size();
            (viewport.width, viewport.height)
        };
        log::info!(
            "StitchCore: engine constructed over the '{}' executor",
            StitchExecutor::name(&executor)
        );

        let constrained_look = true;
        Ok(Self {
            #[cfg(feature = "gpu")]
            stacked_gpu_recorder: None,
            executor,
            #[cfg(feature = "gpu")]
            readback: None,
            cpu_frame: Vec::new(),
            output_width,
            output_height,
            coverage_motion: None,
            coverage_error: None,
            ball_tracker: None,
            player_tracker: None,
            panner: None,
            requested_world_pose: WorldPose::default(),
            event_sink: None,
            detector: None,
            detection_filter: None,
            detection_interval: 1,
            last_detections: Vec::new(),
            fresh_cameras: Vec::new(),
            detected_capture_times: Vec::new(),
            replay: None,
            stacked_recorder: None,
            #[cfg(feature = "gpu")]
            stacked_packer: None,
            constrained_look,
            fixed_render_pose: None,
            frame_count: 0,
            session_start: None,
        })
    }

    // -----------------------------------------------------------------
    // Tracker / panner wiring
    // -----------------------------------------------------------------

    /// Attach a singleton ball tracker. Replaces any existing one.
    ///
    /// The tracker only drives the pose when a [`Panner`] is also
    /// attached via [`set_panner`](Self::set_panner). Automatic immediate dispatch runs trackers only with a panner; [`Self::update_trackers`] also permits explicit tracking without moving the camera.
    pub fn set_ball_tracker(&mut self, tracker: Box<dyn Tracker>) {
        log::info!(
            "StitchCore: ball tracker attached (class_id={})",
            tracker.class_id()
        );
        self.ball_tracker = Some(tracker);
    }

    /// Remove the currently attached ball tracker.
    pub fn clear_ball_tracker(&mut self) {
        self.ball_tracker = None;
    }

    /// Attach a multi-entity player tracker. Replaces any existing one.
    ///
    /// The tracker's output populates
    /// [`WorldState::players`](crate::detect::tracker::WorldState::players)
    /// when tracking runs.
    pub fn set_player_tracker(&mut self, tracker: Box<dyn Tracker>) {
        log::info!(
            "StitchCore: player tracker attached (class_id={})",
            tracker.class_id()
        );
        self.player_tracker = Some(tracker);
    }

    /// Remove the currently attached player tracker.
    pub fn clear_player_tracker(&mut self) {
        self.player_tracker = None;
    }

    /// Attach a panner. Replaces any existing one.
    ///
    /// Pose dispatch runs the registered trackers, builds a [`WorldState`], and delegates to [`Panner::decide`].
    ///
    /// [`WorldState`]: crate::detect::tracker::WorldState
    pub fn set_panner(&mut self, panner: Box<dyn Panner>) {
        log::info!("StitchCore: panner attached");
        self.panner = Some(panner);
    }

    /// Remove the attached panner without resetting the stored world request. Automatic submissions and sessions retain that request; explicit-pose rendering is unaffected.
    pub fn clear_panner(&mut self) {
        log::info!("StitchCore: panner detached");
        self.panner = None;
    }

    /// Attach a pipeline event sink for structured observability.
    ///
    /// The sink receives the detect -> track -> pan event stream
    /// (see [`crate::detect::pipeline_event`]) from every pose
    /// dispatch, whichever entry point drives it (push `submit_*`
    /// or the pull session). There is deliberately no clear method -
    /// in a <1.0.0 codebase the engine is re-created for that.
    pub fn set_event_sink(
        &mut self,
        sink: Box<dyn crate::detect::pipeline_event::PipelineEventSink>,
    ) {
        log::info!("StitchCore: event sink attached");
        self.event_sink = Some(sink);
    }

    /// Attach a detector. Replaces any existing one.
    ///
    /// Frame loops schedule detection using [`Self::detection_due`]. Results carry world-reference angular positions for tracking and observation. Input requirements and failure handling follow [`Self::run_detection_frames`].
    pub fn set_detector(&mut self, detector: Box<dyn Detector>) {
        self.clear_detection_cache();
        self.detector = Some(detector);
    }

    /// Replace the post-inference image-support policy and clear previously accepted observations.
    pub fn set_detection_filter(
        &mut self,
        filter: Option<Box<dyn crate::detect::DetectionFilter>>,
    ) {
        self.clear_detection_cache();
        self.detection_filter = filter;
    }

    /// Remove the currently attached detector. Cached last detections
    /// are cleared so the panner does not keep seeing stale data.
    pub fn clear_detector(&mut self) {
        self.detector = None;
        self.clear_detection_cache();
    }

    pub(crate) fn clear_detection_cache(&mut self) {
        self.last_detections.clear();
        self.fresh_cameras.clear();
        self.detected_capture_times.clear();
    }

    /// Set how often detection runs.
    ///
    /// `1` (default) = every frame, `3` = every third frame, etc.
    /// Values `< 1` are clamped to `1`. Detection is expensive
    /// (2-20 ms depending on the model and backend); skipping frames
    /// lets the render loop run faster while the panner interpolates
    /// using the latest detection output.
    pub fn set_detection_interval(&mut self, interval: u64) {
        self.detection_interval = interval.max(1);
    }

    /// Current detection interval.
    pub fn detection_interval(&self) -> u64 {
        self.detection_interval
    }

    /// The most recent world-mapped detections (cached across
    /// skipped frames so the panner keeps context).
    pub fn last_detections(&self) -> &[MappedDetection] {
        &self.last_detections
    }

    #[cfg(test)]
    pub(crate) fn current_pose(&self) -> RenderPose {
        self.coverage_motion
            .as_ref()
            .and_then(|c| c.current())
            .unwrap_or_else(|| {
                self.calibration()
                    .world_to_render_pose(self.requested_world_pose)
            })
    }

    // -----------------------------------------------------------------
    // Live render parameters (first-class - no pipeline reach-through)
    // -----------------------------------------------------------------

    /// The active calibration document.
    pub fn calibration(&self) -> &Calibration {
        self.executor.calibration()
    }

    /// Packed CPU delivery format selected by this core's executor.
    pub fn delivery_format(&self) -> crate::sink::DeliveryFormat {
        match &self.executor {
            Executor::Cpu(_) => crate::sink::DeliveryFormat::Nv12,
            #[cfg(feature = "gpu")]
            Executor::Gpu(gpu) => gpu.delivery_format(),
        }
    }

    /// Resize the output viewport. Returns the accepted `(width, height)`,
    /// or `None` when dimensions or coverage preparation are rejected.
    ///
    /// A resize is a stream discontinuity for the delivery machinery:
    /// the GPU streaming readback ring is invalidated and recreated on use
    /// (frames in flight in the old ring are dropped) and the executor's
    /// packed delivery discards pending images and their timestamps together.
    /// Configured coverage motion is rebuilt before the resize is accepted. A failed
    /// coverage rebuild returns `None` without changing the viewport or motion state.
    pub fn resize(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        if width == 0 || height == 0 {
            return None;
        }
        if (width, height) == (self.output_width, self.output_height)
            && (width, height)
                == (
                    self.executor.viewport_size().width,
                    self.executor.viewport_size().height,
                )
        {
            return Some((width, height));
        }
        let rebuilt = match self
            .coverage_motion
            .as_ref()
            .filter(|controller| {
                !controller
                    .matches_viewport(&crate::render::viewport::ViewportSize { width, height })
            })
            .map(|_| {
                crate::projection::coverage::controller::Controller::new(
                    self.calibration(),
                    &crate::render::viewport::ViewportSize { width, height },
                )
            })
            .transpose()
        {
            Ok(controller) => controller,
            Err(error) => {
                log::warn!("Coverage resize rejected: {error}");
                return None;
            }
        };
        self.apply_resize(width, height, rebuilt)
    }

    fn apply_resize(
        &mut self,
        width: u32,
        height: u32,
        rebuilt: Option<crate::projection::coverage::controller::Controller>,
    ) -> Option<(u32, u32)> {
        let prev = self.executor.viewport_size().clone();
        let aspect_changed =
            u64::from(prev.width) * u64::from(height) != u64::from(width) * u64::from(prev.height);
        let accepted = self.executor.resize(width, height);
        if accepted.is_some() {
            if let Some(controller) = rebuilt {
                self.coverage_motion = Some(controller);
                self.coverage_error = None;
            } else if aspect_changed {
                self.coverage_error = None;
            }
            self.output_width = width;
            self.output_height = height;
            #[cfg(feature = "gpu")]
            {
                self.readback = None;
            }
        }
        accepted
    }

    /// Whether source YUV uses full-range (0-255) quantization rather
    /// than limited range (16-235).
    pub fn set_full_range(&mut self, full_range: bool) {
        self.executor.set_full_range(full_range);
    }

    /// Configure matrix, range and storage of the source YUV planes.
    pub fn set_source_color(&mut self, color: crate::render::color::YuvColor) {
        self.executor.set_source_color(color);
    }

    /// Configure clockwise source camera rotations (`0`, `90`, `180`, `270` degrees)
    /// applied at GPU sample time (for rotated mounts). CPU sources rotate buffers at decode.
    pub fn set_camera_rotations(&mut self, rotations: &[i32]) -> Result<(), StitchCoreError> {
        self.executor.set_camera_rotations(rotations)?;
        Ok(())
    }

    /// Toggle the seam debug overlay line (GPU executor only; no-op on CPU).
    pub fn set_show_seam_line(&mut self, show: bool) {
        self.executor.set_show_seam_line(show);
    }

    /// Override the output chart (`Panini` / `Equirectangular`) on all rendered frames,
    /// or `None` to return to dynamic `Perspective(pose)`.
    ///
    /// Validates `chart` before applying and automatically disables perspective
    /// `constrained_look` when setting an explicit output chart override so wide-chart
    /// Panini/Equirectangular exports do not require perspective coverage construction.
    pub fn set_output_chart_override(
        &mut self,
        chart: Option<crate::projection::SphericalMap>,
    ) -> Result<(), StitchCoreError> {
        if let Some(c) = chart {
            c.validate()
                .map_err(|e| StitchCoreError::Config(e.to_string()))?;
        }
        self.executor.set_output_chart_override(chart)?;
        if chart.is_some() {
            self.set_constrained_look(false);
        }
        Ok(())
    }

    /// Connected coverage FOV cap, or `None` before coverage has been prepared.
    pub fn coverage_max_fov_degrees(&self) -> Option<f32> {
        self.coverage_motion.as_ref().map(|c| c.cap())
    }

    // -----------------------------------------------------------------
    // Coverage / calibration / projection introspection
    // -----------------------------------------------------------------

    /// Whether the render loop's pose resolution clamps through the
    /// coverage boundary. `true` by default except for fixed panoramas. Consumers
    /// expose this as a UI toggle ("Constrained look") so users can
    /// choose between "never show black edges" (on) and "unrestricted
    /// panning" (off).
    pub fn constrained_look(&self) -> bool {
        self.constrained_look
    }

    /// Enable or disable constrained-look clamping.
    ///
    /// Applies to [`Self::advance_pose`], panner-driven push submits and session
    /// presentation. Disabling it bypasses coverage but retains world-to-render
    /// orientation. Changing the flag resets the motion clock, not the controller.
    /// Explicit render-at-pose methods consume an already-resolved render pose.
    ///
    pub fn set_constrained_look(&mut self, enabled: bool) {
        if enabled != self.constrained_look
            && let Some(controller) = &mut self.coverage_motion
        {
            controller.reset();
        }
        self.constrained_look = enabled;
    }

    /// Toggle the constrained-look flag. Returns the new value.
    /// Consumers handling a constrained-look toggle
    /// wire it to this method.
    pub fn toggle_constrained_look(&mut self) -> bool {
        self.set_constrained_look(!self.constrained_look);
        self.constrained_look
    }

    /// Active fixed render-space pose, if any.
    pub fn fixed_pose(&self) -> Option<RenderPose> {
        self.fixed_render_pose
    }

    /// Lock presentation pose resolution to a fixed render-space pose (or clear it with `None`).
    ///
    /// When set, [`Self::advance_pose`] returns this exact pose on every frame without
    /// running coverage clamping or world-to-render conversion, and disables
    /// `constrained_look` so static exports (such as native panorama) do not build
    /// a panning coverage controller.
    pub fn set_fixed_pose(&mut self, pose: Option<RenderPose>) {
        if pose.is_some() {
            self.set_constrained_look(false);
        }
        self.fixed_render_pose = pose;
    }

    /// Short name of the active projection (for logs + UI labels).
    pub fn projection_name(&self) -> &'static str {
        self.executor.projection().name()
    }

    /// Camera count the active projection consumes. For a stereo `CameraRig`
    /// this is `2` (or `N` for multi-camera rigs); a mono projection exposes `1`.
    pub fn camera_count(&self) -> usize {
        self.executor.projection().camera_count()
    }

    // -----------------------------------------------------------------
    // Replay buffer
    // -----------------------------------------------------------------

    /// Enable (or reconfigure) the replay ring buffer.
    ///
    /// Passing `None` disables replay and drops any buffered frames,
    /// freeing the allocation. Passing `Some(duration)` creates (or
    /// resizes) the ring to retain at most `duration` of the most
    /// recent rendered frames. The ring only grows as frames arrive;
    /// no pre-allocation.
    pub fn enable_replay_buffer(&mut self, duration: Option<Duration>) {
        self.replay = duration.map(ReplayBuffer::new);
    }

    /// Borrow the replay buffer, if enabled.
    pub fn replay_buffer(&self) -> Option<&ReplayBuffer> {
        self.replay.as_ref()
    }

    /// Mutable borrow of the replay buffer. Consumers wire this to
    /// "Clear replay" / "Save replay + reset" UI buttons which call
    /// [`ReplayBuffer::clear`] or [`ReplayBuffer::take`] respectively.
    pub fn replay_buffer_mut(&mut self) -> Option<&mut ReplayBuffer> {
        self.replay.as_mut()
    }

    // -----------------------------------------------------------------
    // Introspection
    // -----------------------------------------------------------------

    /// Output dimensions in pixels. Identical to
    /// `config.viewport_size.{width,height}` at construction.
    pub fn output_dims(&self) -> (u32, u32) {
        (self.output_width, self.output_height)
    }

    /// Physical-stream-to-logical-camera sampling layout configured on the executor.
    pub fn stream_layout(&self) -> &crate::source::StreamLayout {
        self.executor.stream_layout()
    }

    /// Physical stream frame dimensions `(width, height)`.
    pub fn source_sizes(&self) -> &[(u32, u32)] {
        self.executor.source_sizes()
    }

    /// Number of frames submitted so far.
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// The GPU context, for consumers that create auxiliary resources
    /// on the engine's device (preview surfaces, demosaic kernels,
    /// VRAM queries). Panics when the engine runs the CPU executor;
    /// use [`DetectionTarget::gpu`](crate::detect::DetectionTarget::gpu)
    /// for executor-agnostic access.
    #[cfg(feature = "gpu")]
    pub fn gpu(&self) -> &crate::gpu::GpuContext {
        self.executor
            .gpu()
            .expect("gpu() requires the GPU executor")
            .pipeline
            .gpu()
    }
}

impl crate::detect::DetectionTarget for StitchCore {
    fn set_detection_filter(&mut self, filter: Option<Box<dyn crate::detect::DetectionFilter>>) {
        self.set_detection_filter(filter);
    }
    fn set_detector(&mut self, detector: Box<dyn crate::detect::detector::Detector>) {
        self.set_detector(detector);
    }
    fn set_detection_interval(&mut self, interval: u64) {
        self.set_detection_interval(interval);
    }
    fn set_ball_tracker(&mut self, tracker: Box<dyn crate::detect::tracker::Tracker>) {
        self.set_ball_tracker(tracker);
    }
    fn set_player_tracker(&mut self, tracker: Box<dyn crate::detect::tracker::Tracker>) {
        self.set_player_tracker(tracker);
    }
    fn set_panner(&mut self, panner: Box<dyn crate::detect::panner::Panner>) {
        self.set_panner(panner);
    }
    fn source_sizes(&self) -> &[(u32, u32)] {
        self.source_sizes()
    }
    #[cfg(feature = "gpu")]
    fn gpu(&self) -> Option<&crate::gpu::GpuContext> {
        self.executor.gpu().map(|g| g.pipeline.gpu())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    #[test]
    fn detector_input_selection_ignores_display_name() {
        use crate::core::StitchCore;
        use crate::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
        use crate::stitch::{CpuExecutor, Executor, test_support::calib};
        struct InputPreferenceDetector(&'static str, bool);
        impl Detector for InputPreferenceDetector {
            fn name(&self) -> &'static str {
                self.0
            }
            fn prefers_cuda_nv12(&self) -> bool {
                self.1
            }
            fn detect(
                &mut self,
                _: usize,
                _: &DetectorFrame<'_>,
            ) -> Result<Vec<Detection>, DetectorError> {
                Ok(Vec::new())
            }
        }
        let executor = CpuExecutor::new(
            calib(64, 32),
            crate::render::viewport::ViewportSize {
                width: 64,
                height: 32,
            },
            vec![(64, 32); 2],
            false,
        )
        .unwrap();
        let mut core = StitchCore::new(Executor::Cpu(Box::new(executor))).unwrap();
        for (name, native) in [
            ("renamed-backend", true),
            ("ort-cuda", false),
            ("tensorrt-native", true),
        ] {
            core.set_detector(Box::new(InputPreferenceDetector(name, native)));
            assert_eq!(core.detector_prefers_cuda_nv12(), native);
        }
    }

    use crate::core::replay_buffer::ReplayBuffer;
    use crate::core::types::{RenderOutcome, ReplayFrame, StitchCoreError};
    use crate::geometry::RenderPose;

    /// Assert `ReplayBuffer` trims old frames as the newest ages past
    /// `max_duration`. This is the core guarantee OBS A16 relies on:
    /// the buffer never grows unboundedly during a long session.
    #[test]
    fn replay_buffer_trims_old_frames() {
        let mut buf = ReplayBuffer::new(Duration::from_secs(2));
        for i in 0..5 {
            buf.push(ReplayFrame {
                rgba: vec![i as u8; 4],
                captured_at: Duration::from_millis(i as u64 * 1000),
                pose: RenderPose::default(),
            });
        }
        // Newest is at 4s; anything older than 2s should be evicted.
        // Frames at 0s and 1s are older than (4s - 2s = 2s), so evicted.
        // Frames at 2s, 3s, 4s remain.
        assert_eq!(buf.len(), 3);
        assert_eq!(buf.iter().next().unwrap().rgba[0], 2);
        assert_eq!(buf.latest().unwrap().rgba[0], 4);
    }

    /// Replay trimming respects `max_duration` exactly: the boundary
    /// is inclusive on the retain side.
    #[test]
    fn replay_buffer_boundary_inclusive() {
        let mut buf = ReplayBuffer::new(Duration::from_millis(100));
        buf.push(ReplayFrame {
            rgba: vec![],
            captured_at: Duration::from_millis(0),
            pose: RenderPose::default(),
        });
        buf.push(ReplayFrame {
            rgba: vec![],
            captured_at: Duration::from_millis(100),
            pose: RenderPose::default(),
        });
        // Newest - max_duration = 0, so frame at 0ms is exactly on the
        // boundary and retained.
        assert_eq!(buf.len(), 2);
    }

    /// An empty replay buffer answers `latest()` = None and is_empty.
    #[test]
    fn replay_buffer_empty_semantics() {
        let buf = ReplayBuffer::new(Duration::from_secs(1));
        assert!(buf.is_empty());
        assert!(buf.latest().is_none());
        assert!(buf.oldest().is_none());
        assert_eq!(buf.len(), 0);
        assert_eq!(buf.buffered_duration(), Duration::ZERO);
        assert_eq!(buf.max_duration(), Duration::from_secs(1));
    }

    /// A16 "Clear replay" / "Save replay" UI wiring: `clear`,
    /// `snapshot`, `take`, `buffered_duration`, `oldest`.
    #[test]
    fn replay_buffer_snapshot_and_take_preserve_ordering() {
        let mut buf = ReplayBuffer::new(Duration::from_secs(10));
        for i in 0..3u8 {
            buf.push(ReplayFrame {
                rgba: vec![i; 4],
                captured_at: Duration::from_millis(i as u64 * 100),
                pose: RenderPose::default(),
            });
        }
        // snapshot returns oldest-to-newest, no consumption.
        let snap = buf.snapshot();
        assert_eq!(snap.len(), 3);
        assert_eq!(snap[0].rgba[0], 0);
        assert_eq!(snap[2].rgba[0], 2);
        assert_eq!(buf.len(), 3, "snapshot does not drain");

        // take drains and returns owned vec in same order.
        let drained = buf.take();
        assert_eq!(drained.len(), 3);
        assert_eq!(drained[0].rgba[0], 0);
        assert!(buf.is_empty(), "take empties the buffer");
    }

    #[test]
    fn replay_buffer_clear_drops_frames_keeps_max_duration() {
        let mut buf = ReplayBuffer::new(Duration::from_secs(5));
        buf.push(ReplayFrame {
            rgba: vec![0u8; 4],
            captured_at: Duration::ZERO,
            pose: RenderPose::default(),
        });
        assert!(!buf.is_empty());
        buf.clear();
        assert!(buf.is_empty());
        assert_eq!(
            buf.max_duration(),
            Duration::from_secs(5),
            "clear preserves the configured window"
        );
    }

    #[test]
    fn replay_buffer_duration_tracks_oldest_newest_spread() {
        let mut buf = ReplayBuffer::new(Duration::from_secs(10));
        buf.push(ReplayFrame {
            rgba: vec![],
            captured_at: Duration::from_millis(100),
            pose: RenderPose::default(),
        });
        buf.push(ReplayFrame {
            rgba: vec![],
            captured_at: Duration::from_millis(850),
            pose: RenderPose::default(),
        });
        assert_eq!(buf.buffered_duration(), Duration::from_millis(750));
        assert_eq!(
            buf.oldest().unwrap().captured_at,
            Duration::from_millis(100)
        );
    }

    /// The SAME engine constructs over the CPU executor - pure-logic
    /// surfaces (coverage, clamp, live setters, introspection) work
    /// identically, and the GPU-only streaming paths return the typed
    /// error instead of panicking.
    #[test]
    fn engine_over_cpu_executor_pure_logic_works() {
        use crate::core::StitchCore;
        use crate::render::viewport::ViewportSize;
        use crate::stitch::{CpuExecutor, Executor, test_support::calib};

        let (w, h) = (64u32, 36u32);
        let executor = CpuExecutor::new(
            calib(w, h),
            ViewportSize {
                width: w,
                height: h,
            },
            vec![(w, h); 2],
            false,
        )
        .expect("cpu executor");
        let mut core =
            StitchCore::new(Executor::Cpu(Box::new(executor))).expect("cpu engine constructs");

        assert_eq!(core.output_dims(), (w, h));
        assert_eq!(core.camera_count(), 2);
        assert_eq!(core.projection_name(), "camera-rig-2camera");
        assert!(
            core.prepare_coverage().is_ok(),
            "coverage builds without a GPU"
        );
        assert!(core.coverage_max_fov_degrees().is_some());

        let mut calibration = core.calibration().clone();
        calibration
            .projection
            .camera_rig_mut()
            .unwrap()
            .blend_width_rad = 0.1;
        calibration.framing.tilt = 0.2;
        core.update_calibration(calibration).unwrap();
        assert!((core.calibration().projection.blend_width() - 0.1).abs() < 1e-6);
        assert!((core.calibration().framing.tilt - 0.2).abs() < 1e-6);
        assert_eq!(core.resize(48, 26), Some((48, 26)));
        assert_eq!(core.output_dims(), (48, 26));

        // Coverage clamp works CPU-side (pure geometry).
        let requested = RenderPose {
            yaw: 10.0,
            pitch: 10.0,
            fov_degrees: 50.0,
        };
        let clamped = core.constrain_render_pose(requested, requested).unwrap();
        assert!(clamped.yaw.is_finite() && clamped.pitch.is_finite());
        assert!(clamped.pitch.abs() < std::f32::consts::FRAC_PI_2);
        assert!(clamped.fov_degrees <= core.coverage_max_fov_degrees().unwrap());

        // The YUV submit path works on the CPU arm - synchronously
        // (no warmup), at the resized output dimensions.
        let y = vec![0u8; (w * h) as usize];
        let uv = vec![128u8; (w * h / 4) as usize];
        let cam = crate::source::Yuv420pData {
            size: (w, h),
            y,
            u: uv.clone(),
            v: uv,
        };
        let frames = crate::source::FrameSet::Yuv420p(vec![cam.clone().into(), cam.into()]);
        match core.submit_frame(&frames, 1.0 / 30.0) {
            Ok(crate::core::types::RenderOutcome::Rgba(bytes)) => {
                assert_eq!(bytes.len(), 48 * 26 * 4);
            }
            Ok(crate::core::types::RenderOutcome::Warmup) => {
                panic!("CPU submit is synchronous - no warmup")
            }
            Err(e) => panic!("cpu submit failed: {e}"),
        }
        assert_eq!(core.frame_count(), 1);

        // Genuinely GPU-only paths stay typed errors, not panics
        // (the methods exist only when the gpu feature compiles them).
        #[cfg(feature = "gpu")]
        {
            assert!(matches!(
                core.flush().unwrap_err(),
                StitchCoreError::RequiresGpu
            ));
        }
    }

    /// The FrameSet arity invariant: a set whose length does not match
    /// the projection's camera count is rejected with a typed error at
    /// the submit boundary (`check_camera_count` on the CPU stitch
    /// path), never silently mis-sampled. This is the enforcement
    /// artifact for the "len == camera_count" claim on [`FrameSet`].
    #[test]
    fn submit_frame_rejects_camera_count_mismatch() {
        use crate::core::StitchCore;
        use crate::render::viewport::ViewportSize;
        use crate::stitch::{CpuExecutor, Executor, test_support::calib};

        let (w, h) = (64u32, 36u32);
        let executor = CpuExecutor::new(
            calib(w, h), // L-shape: camera_count == 2
            ViewportSize {
                width: w,
                height: h,
            },
            vec![(w, h); 2],
            false,
        )
        .expect("cpu executor");
        let mut core = StitchCore::new(Executor::Cpu(Box::new(executor))).expect("cpu engine");

        let cam = crate::source::Yuv420pData {
            size: (w, h),
            y: vec![0u8; (w * h) as usize],
            u: vec![128u8; (w * h / 4) as usize],
            v: vec![128u8; (w * h / 4) as usize],
        };
        let mono_set = crate::source::FrameSet::Yuv420p(vec![cam.into()]);
        // RenderOutcome borrows the core and is not Debug; unwrap by match.
        let err = match core.submit_frame(&mono_set, 1.0 / 30.0) {
            Ok(_) => panic!("a 1-camera set on a 2-camera projection must be rejected"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("2 camera(s) but 1 frame(s)"),
            "expected the camera-count mismatch error, got: {err}"
        );
    }

    /// Engine-level executor agreement: the same submit API
    /// (`submit_frame`, NV12 set) driven over a CPU engine and a GPU engine
    /// produces the same frame within the established oracle bounds.
    /// The Step-12 guarantee: swapping the executor does not change
    /// the picture.
    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_and_gpu_engines_agree_via_submit_nv12() {
        use crate::core::StitchCore;
        use crate::core::types::RenderOutcome;
        use crate::render::renderer::InputFormat;
        use crate::render::viewport::ViewportSize;
        use crate::stitch::test_support::{Agreement, AgreementBounds, calib, gpu_or_skip, nv12};
        use crate::stitch::{CpuExecutor, Executor, GpuExecutor, GpuExecutorConfig};

        let Some(gpu) = gpu_or_skip() else {
            return;
        };
        let (cam_w, cam_h) = (192u32, 108u32);
        let (out_w, out_h) = (160u32, 90u32);
        let config = ViewportSize {
            width: out_w,
            height: out_h,
        };
        let (ly, luv) = nv12(cam_w, cam_h, 0);
        let (ry, ruv) = nv12(cam_w, cam_h, 30);
        let frames = crate::source::FrameSet::Nv12(vec![
            crate::source::Nv12Data {
                size: (cam_w, cam_h),
                y: ly,
                uv: luv,
            }
            .into(),
            crate::source::Nv12Data {
                size: (cam_w, cam_h),
                y: ry,
                uv: ruv,
            }
            .into(),
        ]);

        let cpu_exec = CpuExecutor::new(
            calib(cam_w, cam_h),
            config.clone(),
            vec![(cam_w, cam_h); 2],
            false,
        )
        .expect("cpu executor");
        let mut cpu_core = StitchCore::new(Executor::Cpu(Box::new(cpu_exec))).expect("cpu engine");

        let gpu_exec = GpuExecutor::new(
            gpu,
            GpuExecutorConfig {
                viewport_size: config,
                ..GpuExecutorConfig::new(
                    calib(cam_w, cam_h),
                    vec![(cam_w, cam_h); 2],
                    InputFormat::Nv12,
                )
            },
        )
        .expect("gpu executor");
        let mut gpu_core = StitchCore::new(Executor::Gpu(Box::new(gpu_exec))).expect("gpu engine");

        // CPU: synchronous - the first submit yields the frame.
        let cpu_rgba = match cpu_core
            .submit_frame(&frames, 1.0 / 30.0)
            .expect("cpu submit")
        {
            RenderOutcome::Rgba(bytes) => bytes.to_vec(),
            RenderOutcome::Warmup => panic!("CPU submit is synchronous - no warmup"),
        };

        // GPU: triple-buffered - the ring yields the first frame by
        // the third submit. Every submit renders the identical frame
        // (same input, same resolved pose), so any yielded frame works.
        let mut gpu_rgba = None;
        for _ in 0..3 {
            if let RenderOutcome::Rgba(bytes) = gpu_core
                .submit_frame(&frames, 1.0 / 30.0)
                .expect("gpu submit")
            {
                gpu_rgba = Some(bytes.to_vec());
                break;
            }
        }
        let gpu_rgba = gpu_rgba.expect("gpu produced a frame by the third submit");
        assert_eq!(cpu_rgba.len(), gpu_rgba.len());
        Agreement::compare(&gpu_rgba, &cpu_rgba)
            .assert_within(AgreementBounds::DEFAULT, "engine cpu-vs-gpu submit_nv12");
    }

    /// Resize is a delivery-machinery discontinuity: the streaming
    /// readback ring must follow the new size, so a submit after a
    /// resize yields frames at the resized dimensions. A ring left at
    /// the construction size fails wgpu copy validation on the next
    /// submit.
    #[test]
    #[cfg(feature = "gpu")]
    fn resize_then_submit_yields_resized_frames() {
        use crate::core::StitchCore;
        use crate::core::types::RenderOutcome;
        use crate::render::renderer::InputFormat;
        use crate::render::viewport::ViewportSize;
        use crate::stitch::test_support::{calib, gpu_or_skip, nv12};
        use crate::stitch::{Executor, GpuExecutor, GpuExecutorConfig};

        let Some(gpu) = gpu_or_skip() else {
            return;
        };
        let (cam_w, cam_h) = (192u32, 108u32);
        let exec = GpuExecutor::new(
            gpu,
            GpuExecutorConfig {
                viewport_size: ViewportSize {
                    width: 160,
                    height: 90,
                },
                ..GpuExecutorConfig::new(
                    calib(cam_w, cam_h),
                    vec![(cam_w, cam_h); 2],
                    InputFormat::Nv12,
                )
            },
        )
        .expect("gpu executor");
        let mut core = StitchCore::new(Executor::Gpu(Box::new(exec))).expect("engine");

        let (ly, luv) = nv12(cam_w, cam_h, 0);
        let (ry, ruv) = nv12(cam_w, cam_h, 30);
        let frames = crate::source::FrameSet::Nv12(vec![
            crate::source::Nv12Data {
                size: (cam_w, cam_h),
                y: ly,
                uv: luv,
            }
            .into(),
            crate::source::Nv12Data {
                size: (cam_w, cam_h),
                y: ry,
                uv: ruv,
            }
            .into(),
        ]);

        assert!(core.readback.is_none());
        assert!(core.flush().unwrap().is_none());
        core.set_constrained_look(false);
        // Warm the ring at the original size, then resize.
        let _ = core.submit_frame(&frames, 1.0 / 30.0).expect("submit");
        assert!(core.readback.is_some());
        for (width, height) in [(128, 72), (72, 128), (256, 144), (160, 90)] {
            assert_eq!(core.resize(width, height), Some((width, height)));
            assert!(core.readback.is_none());
            assert!(core.flush().unwrap().is_none());
            let mut delivered = None;
            for _ in 0..3 {
                if let RenderOutcome::Rgba(bytes) =
                    core.submit_frame(&frames, 1.0 / 30.0).expect("submit")
                {
                    delivered = Some(bytes.len());
                    break;
                }
            }
            assert_eq!(delivered, Some((width * height * 4) as usize));
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn nv12_after_preview_resize_matches_fresh_output_without_rgba_staging() {
        use crate::render::renderer::InputFormat;
        use crate::render::viewport::ViewportSize;
        use crate::session::{SinkDelivery, SinkErrorPolicy, SinkOptions, StitchSession};
        use crate::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
        use crate::source::{FrameSet, Nv12Data};
        use crate::stitch::test_support::{calib, gpu_or_skip, nv12};
        use crate::stitch::{Executor, GpuExecutor, GpuExecutorConfig};
        use std::sync::{Arc, Mutex};

        let inline_sink = || SinkOptions {
            delivery: SinkDelivery::Inline,
            on_error: SinkErrorPolicy::Abort,
        };

        struct Collector(Arc<Mutex<Vec<Vec<u8>>>>);
        impl OutputSink for Collector {
            fn name(&self) -> &str {
                "collector"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
                self.0.lock().unwrap().push(frame.data.to_vec());
                Ok(())
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Ok(())
            }
        }

        let Some(gpu) = gpu_or_skip() else { return };
        let create = |width, height| {
            StitchSession::with_executor(Executor::Gpu(Box::new(
                GpuExecutor::new(
                    gpu.clone(),
                    GpuExecutorConfig {
                        viewport_size: ViewportSize { width, height },
                        ..GpuExecutorConfig::new(
                            calib(64, 32),
                            vec![(64, 32); 2],
                            InputFormat::Nv12,
                        )
                    },
                )
                .unwrap(),
            )))
            .unwrap()
        };
        let frames = || {
            FrameSet::Nv12(
                (0..2)
                    .map(|camera| {
                        let (y, uv) = nv12(64, 32, camera * 30);
                        Nv12Data {
                            size: (64, 32),
                            y,
                            uv,
                        }
                        .into()
                    })
                    .collect(),
            )
        };
        let mut resized = create(80, 48);
        let frame = resized
            .prepare_preview_frame(frames(), Default::default(), &[0; 2])
            .unwrap();
        for (width, height) in [(80, 48), (81, 49), (48, 80), (256, 144), (80, 48)] {
            resized.resize_preview(width, height).unwrap();
            let mut fresh = create(width, height);
            let actual_frames = Arc::new(Mutex::new(Vec::new()));
            let expected_frames = Arc::new(Mutex::new(Vec::new()));
            resized
                .add_sink(Box::new(Collector(actual_frames.clone())), inline_sink())
                .unwrap();
            fresh
                .add_sink(Box::new(Collector(expected_frames.clone())), inline_sink())
                .unwrap();
            for step in 0..5 {
                let pose = RenderPose {
                    yaw: step as f32 * 0.1,
                    pitch: 0.05,
                    fov_degrees: 50.0,
                };
                resized.render_prepared_frame(&frame, pose, None).unwrap();
                fresh.render_prepared_frame(&frame, pose, None).unwrap();
            }
            resized.finish_sinks().unwrap();
            fresh.finish_sinks().unwrap();
            let actual = actual_frames.lock().unwrap();
            let expected = expected_frames.lock().unwrap();
            assert_eq!(actual.len(), 5, "{width}x{height}");
            assert_eq!(*actual, *expected, "{width}x{height}");
            for bytes in actual.iter() {
                assert_eq!(bytes.len(), ((width & !3) * (height & !1) * 3 / 2) as usize);
            }
            assert!(resized.core().readback.is_none());
            assert!(fresh.core().readback.is_none());
        }
        resized.resize_preview(48, 80).unwrap();
        resized.resize_preview(80, 48).unwrap();
        let after = Arc::new(Mutex::new(Vec::new()));
        resized
            .add_sink(Box::new(Collector(after.clone())), inline_sink())
            .unwrap();
        resized
            .render_prepared_frame(&frame, RenderPose::default(), None)
            .unwrap();
        assert!(after.lock().unwrap().is_empty());
        resized.finish_sinks().unwrap();
        assert_eq!(after.lock().unwrap().len(), 1);
    }

    /// `StitchCoreError` is `std::error::Error` (so downstream
    /// consumers can `?` it through `Box<dyn Error>` channels) and
    /// `Send + Sync` (so it can cross thread boundaries in a future
    /// worker-thread detection pipeline).
    #[test]
    fn stitch_core_error_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<StitchCoreError>();
        fn assert_error<T: std::error::Error + 'static>() {}
        assert_error::<StitchCoreError>();
    }

    /// `RenderOutcome` is `Send` - needed so consumers that post
    /// rendered frames onto worker channels (or mpsc splits) can
    /// forward the enum without boxing it.
    #[test]
    fn render_outcome_warmup_constructs() {
        let outcome: RenderOutcome<'_> = RenderOutcome::Warmup;
        match outcome {
            RenderOutcome::Warmup => {}
            RenderOutcome::Rgba(_) => unreachable!("built a Warmup"),
        }
    }

    #[test]
    fn detection_policy_reads_accepted_calibration_and_invalidates_failed_batches() {
        use crate::detect::{
            DetectionFilter,
            detector::{Detection, Detector, DetectorError, DetectorFrame},
        };
        struct Boxes;
        impl Detector for Boxes {
            fn name(&self) -> &'static str {
                "policy-fixture"
            }
            fn detect(
                &mut self,
                camera: usize,
                _: &DetectorFrame<'_>,
            ) -> Result<Vec<Detection>, DetectorError> {
                Ok(vec![Detection {
                    camera,
                    class_id: 0,
                    confidence: 0.9,
                    center_x: 0.5,
                    center_y: 0.5,
                    width: 0.1,
                    height: 0.1,
                }])
            }
        }
        struct Policy;
        impl DetectionFilter for Policy {
            fn retain(
                &mut self,
                cal: &crate::calibration::Calibration,
                boxes: &mut Vec<Detection>,
            ) -> Result<(), crate::calibration::CalibrationError> {
                if cal.sync_offset == 1 {
                    boxes.retain(|d| d.camera == 1);
                }
                if cal.sync_offset == 2 {
                    return Err(crate::calibration::CalibrationError::InvalidFieldRegion(
                        "fixture".into(),
                    ));
                }
                Ok(())
            }
            fn reset(&mut self) {}
        }
        let mut core = cpu_engine(16, 16);
        core.set_detector(Box::new(Boxes));
        core.set_detection_filter(Some(Box::new(Policy)));
        let data = [0; 16 * 16 * 4];
        let frame = || DetectorFrame::Rgba {
            data: &data,
            width: 16,
            height: 16,
        };
        core.run_detection_frames(&[(0, frame()), (1, frame())], &[10, 10])
            .unwrap();
        assert_eq!(core.last_detections.len(), 2);
        let mut cal = core.calibration().clone();
        cal.sync_offset = 1;
        core.update_calibration(cal.clone()).unwrap();
        core.run_detection_frames(&[(0, frame()), (1, frame())], &[20, 20])
            .unwrap();
        assert_eq!(core.last_detections.len(), 1);
        assert_eq!(core.last_detections[0].camera, 1);
        cal.sync_offset = 2;
        core.update_calibration(cal).unwrap();
        assert!(
            core.run_detection_frames(&[(0, frame()), (1, frame())], &[30, 30])
                .is_err()
        );
        assert!(core.last_detections.is_empty());
        assert!(core.fresh_cameras.is_empty());
        core.set_detection_filter(None);
        core.run_detection_frames(&[(0, frame()), (1, frame())], &[30, 30])
            .unwrap();
        assert_eq!(core.last_detections.len(), 2);
    }

    /// A stub detector returning no detections - just enough for
    /// scheduling assertions.
    struct NullDetector;

    impl crate::detect::detector::Detector for NullDetector {
        fn name(&self) -> &'static str {
            "null"
        }
        fn detect(
            &mut self,
            _camera: crate::geometry::CameraIndex,
            _frame: &crate::detect::detector::DetectorFrame<'_>,
        ) -> Result<Vec<crate::detect::detector::Detection>, crate::detect::detector::DetectorError>
        {
            Ok(Vec::new())
        }
    }

    fn cpu_engine(w: u32, h: u32) -> crate::core::StitchCore {
        use crate::render::viewport::ViewportSize;
        use crate::stitch::{CpuExecutor, Executor, test_support::calib};
        let executor = CpuExecutor::new(
            calib(w, h),
            ViewportSize {
                width: w,
                height: h,
            },
            vec![(w, h); 2],
            false,
        )
        .expect("cpu executor");
        crate::core::StitchCore::new(Executor::Cpu(Box::new(executor))).expect("cpu engine")
    }

    #[test]
    fn clearing_panner_retains_request_for_push_and_session() {
        use crate::detect::panner::{PanContext, Panner};
        use crate::detect::tracker::WorldState;
        use crate::geometry::WorldPose;
        struct FixedPanner;
        impl Panner for FixedPanner {
            fn decide(&mut self, _: &WorldState, _: &PanContext<'_>) -> WorldPose {
                WorldPose {
                    yaw: 0.3,
                    pitch: -0.2,
                    fov_degrees: 52.0,
                }
            }
            fn reset(&mut self) {}
        }
        let mut core = cpu_engine(64, 36);
        assert_eq!(core.request_current_pose(), WorldPose::default());
        core.set_panner(Box::new(FixedPanner));
        let requested = core.request_current_pose();
        assert_eq!(requested.fov_degrees, 52.0);
        core.clear_panner();
        assert_eq!(core.requested_world_pose, requested);
        assert_eq!(
            core.decide_pose_with_lookahead(&WorldState::default(), &[], 1, 33.0),
            requested
        );
        assert_eq!(core.request_current_pose(), requested);
        assert_eq!(core.requested_world_pose, requested);

        core.set_constrained_look(false);
        core.enable_replay_buffer(Some(std::time::Duration::from_secs(1)));
        let image = crate::source::Yuv420pData {
            size: (64, 36),
            y: vec![128; 64 * 36],
            u: vec![128; 32 * 18],
            v: vec![128; 32 * 18],
        };
        let frames = crate::source::FrameSet::Yuv420p(vec![image.clone().into(), image.into()]);
        core.submit_frame(&frames, 1.0 / 30.0).unwrap();
        let presented = core.replay_buffer().unwrap().latest().unwrap().pose;
        assert_eq!(
            presented,
            core.calibration().world_to_render_pose(requested)
        );
        {
            let mut session =
                crate::session::StitchSession::with_executor(cpu_engine(64, 36).executor).unwrap();
            session.core_mut().set_constrained_look(false);
            session.set_panner(Box::new(FixedPanner));
            session
                .update_world_pose(std::time::Duration::ZERO)
                .unwrap();
            session.core_mut().clear_panner();
            assert_eq!(session.advance_render_pose(1.0 / 30.0).unwrap(), presented);
        }
    }

    /// Detection scheduling: no detector means never due; with one,
    /// the interval gates and the setter clamps to >= 1.
    #[test]
    fn detection_due_needs_detector_and_respects_interval() {
        let mut core = cpu_engine(64, 36);
        assert!(!core.detection_due(0), "no detector attached");

        core.set_detector(Box::new(NullDetector));
        assert!(core.detection_due(0));
        assert!(core.detection_due(1));

        core.set_detection_interval(3);
        assert!(core.detection_due(0));
        assert!(!core.detection_due(1));
        assert!(!core.detection_due(2));
        assert!(core.detection_due(3));

        core.set_detection_interval(0);
        assert!(core.detection_due(1), "interval clamps to 1");
    }

    /// `run_detection_frames` dispatches once per camera and caches
    /// the world-mapped results for the panner.
    #[test]
    fn detection_freshness_is_consumed_once_and_invalidated() {
        use super::StitchCore;
        use crate::detect::detector::{
            ChromaPlanes, Detection, Detector, DetectorError, DetectorFrame, YuvView,
        };
        use crate::detect::mapped_detection::MappedDetection;
        use crate::detect::tracker::{TrackedEntity, Tracker};
        use std::sync::{Arc, Mutex};

        struct Probe(Arc<Mutex<Vec<(usize, bool)>>>);
        impl Tracker for Probe {
            fn class_id(&self) -> u16 {
                0
            }
            fn reset(&mut self) {}
            fn update(
                &mut self,
                detections: &[MappedDetection],
                fresh_cameras: &[crate::geometry::CameraIndex],
                _: f64,
            ) -> Vec<TrackedEntity> {
                let fresh = !fresh_cameras.is_empty();
                self.0.lock().unwrap().push((detections.len(), fresh));
                vec![]
            }
        }
        struct ScriptedDetector;
        impl Detector for ScriptedDetector {
            fn name(&self) -> &'static str {
                "scripted"
            }
            fn detect(
                &mut self,
                camera: usize,
                frame: &DetectorFrame<'_>,
            ) -> Result<Vec<Detection>, DetectorError> {
                let DetectorFrame::Yuv(frame) = frame else {
                    unreachable!()
                };
                match frame.y[0] {
                    0 => Ok(vec![]),
                    1 => Ok(vec![Detection {
                        camera,
                        class_id: 0,
                        confidence: 0.9,
                        center_x: 0.5,
                        center_y: 0.5,
                        width: 0.1,
                        height: 0.1,
                    }]),
                    _ => Err(DetectorError::InferenceFailed("injected".into())),
                }
            }
        }
        let mut core = cpu_engine(64, 36);
        let log = Arc::new(Mutex::new(Vec::new()));
        core.set_ball_tracker(Box::new(Probe(log.clone())));
        core.set_detector(Box::new(ScriptedDetector));
        let detect = |core: &mut StitchCore, value: u8| {
            core.run_detection_frames(
                &[(
                    0,
                    DetectorFrame::Yuv(YuvView {
                        y: &[value; 4],
                        chroma: ChromaPlanes::Yuv420p {
                            u: &[128],
                            v: &[128],
                        },
                        width: 2,
                        height: 2,
                    }),
                )],
                &[],
            )
            .unwrap();
        };
        detect(&mut core, 1);
        core.update_trackers(0, 0.0);
        core.update_trackers(1, 33.3);
        detect(&mut core, 0);
        core.update_trackers(2, 66.6);
        detect(&mut core, 1);
        detect(&mut core, 2);
        core.update_trackers(3, 99.9);
        detect(&mut core, 1);
        core.set_detector(Box::new(ScriptedDetector));
        core.update_trackers(4, 133.2);
        detect(&mut core, 1);
        core.clear_detector();
        core.update_trackers(5, 166.5);
        assert_eq!(
            *log.lock().unwrap(),
            [
                (1, true),
                (1, false),
                (0, true),
                (1, true),
                (0, false),
                (0, false)
            ]
        );
        let detect_camera = |core: &mut StitchCore, camera, value| {
            core.run_detection_frames(
                &[(
                    camera,
                    DetectorFrame::Yuv(YuvView {
                        y: &[value; 4],
                        chroma: ChromaPlanes::Yuv420p {
                            u: &[128],
                            v: &[128],
                        },
                        width: 2,
                        height: 2,
                    }),
                )],
                &[],
            )
            .unwrap();
        };
        for camera in [0, 1] {
            core.set_detector(Box::new(ScriptedDetector));
            // Independent calls accumulate measurements until the tracking tick.
            detect_camera(&mut core, 0, 1);
            detect_camera(&mut core, 1, 1);
            assert_eq!(core.fresh_cameras, [0, 1]);
            core.update_trackers(6, 200.0);
            assert!(core.fresh_cameras.is_empty());
            assert_eq!(core.last_detections.len(), 2);

            // Failure invalidates older observations without declaring a fresh empty scene.
            detect_camera(&mut core, camera, 2);
            assert!(core.fresh_cameras.is_empty());
            assert_eq!(core.last_detections.len(), 1);
            assert_eq!(core.last_detections[0].camera, 1 - camera);

            // A successful empty result reports freshness only for this camera.
            detect_camera(&mut core, camera, 0);
            assert_eq!(core.fresh_cameras, [camera]);
            assert_eq!(core.last_detections.len(), 1);
            assert_eq!(core.last_detections[0].camera, 1 - camera);
            core.update_trackers(7, 233.3);
            assert!(core.fresh_cameras.is_empty());

            // Replacing one camera never duplicates or removes its peer's cache.
            detect_camera(&mut core, camera, 1);
            detect_camera(&mut core, camera, 1);
            assert_eq!(core.fresh_cameras, [camera]);
            assert_eq!(
                core.last_detections
                    .iter()
                    .map(|d| d.camera)
                    .collect::<Vec<_>>(),
                [0, 1]
            );
            core.update_trackers(8, 266.6);
            assert!(core.fresh_cameras.is_empty());
        }
    }

    #[test]
    fn unsupported_input_preserves_peer_measurements_and_retry_identity() {
        use crate::detect::detector::{
            ChromaPlanes, Detection, Detector, DetectorError, DetectorFrame, YuvView,
        };
        use std::sync::{Arc, Mutex};

        struct RejectOnce {
            camera: usize,
            calls: Arc<Mutex<Vec<usize>>>,
        }
        impl Detector for RejectOnce {
            fn name(&self) -> &'static str {
                "reject-once"
            }
            fn detect(
                &mut self,
                camera: usize,
                _: &DetectorFrame<'_>,
            ) -> Result<Vec<Detection>, DetectorError> {
                self.calls.lock().unwrap().push(camera);
                if camera == self.camera {
                    self.camera = usize::MAX;
                    return Err(DetectorError::UnsupportedFrameKind);
                }
                Ok(vec![Detection {
                    camera,
                    class_id: 0,
                    confidence: 0.9,
                    center_x: 0.5,
                    center_y: 0.5,
                    width: 0.1,
                    height: 0.1,
                }])
            }
        }
        for rejected in [0, 1] {
            let mut core = cpu_engine(64, 36);
            let calls = Arc::new(Mutex::new(Vec::new()));
            core.set_detector(Box::new(RejectOnce {
                camera: rejected,
                calls: calls.clone(),
            }));
            let frames = [0, 1].map(|camera| {
                (
                    camera,
                    DetectorFrame::Yuv(YuvView {
                        y: &[128; 4],
                        chroma: ChromaPlanes::Yuv420p {
                            u: &[128],
                            v: &[128],
                        },
                        width: 2,
                        height: 2,
                    }),
                )
            });
            let error = core.run_detection_frames(&frames, &[10, 20]).unwrap_err();
            assert!(error.to_string().contains(&format!("camera {rejected}")));
            assert_eq!(*calls.lock().unwrap(), [0, 1]);
            assert_eq!(core.last_detections.len(), 1);
            assert_eq!(core.last_detections[0].camera, 1 - rejected);
            assert_eq!(core.fresh_cameras, [1 - rejected]);
            assert_eq!(core.detected_capture_times[rejected], None);
            assert_eq!(
                core.detected_capture_times[1 - rejected],
                Some([10, 20][1 - rejected])
            );

            core.run_detection_frames(&frames, &[10, 20]).unwrap();
            assert_eq!(*calls.lock().unwrap(), [0, 1, rejected]);
            assert_eq!(
                core.last_detections
                    .iter()
                    .map(|d| d.camera)
                    .collect::<Vec<_>>(),
                [0, 1]
            );
            assert_eq!(core.detected_capture_times, [Some(10), Some(20)]);
        }
    }

    #[test]
    fn run_detection_frames_dispatches_both_cameras() {
        use crate::detect::detector::{
            ChromaPlanes, Detection, Detector, DetectorError, DetectorFrame, YuvView,
        };
        use crate::geometry::CameraIndex;

        struct RecordingDetector;
        impl Detector for RecordingDetector {
            fn name(&self) -> &'static str {
                "recording"
            }
            fn detect(
                &mut self,
                camera: CameraIndex,
                frame: &DetectorFrame<'_>,
            ) -> Result<Vec<Detection>, DetectorError> {
                match frame {
                    DetectorFrame::Yuv(_) => Ok(vec![Detection {
                        camera,
                        class_id: 0,
                        confidence: 0.9,
                        center_x: 0.5,
                        center_y: 0.5,
                        width: 0.1,
                        height: 0.1,
                    }]),
                    _ => Err(DetectorError::UnsupportedFrameKind),
                }
            }
        }

        let mut core = cpu_engine(64, 36);
        core.set_detector(Box::new(RecordingDetector));

        let y = vec![0u8; 8];
        let uv = vec![128u8; 2];
        let frame = |cam| {
            (
                cam,
                DetectorFrame::Yuv(YuvView {
                    y: &y,
                    chroma: ChromaPlanes::Yuv420p { u: &uv, v: &uv },
                    width: 4,
                    height: 2,
                }),
            )
        };
        core.run_detection_frames(&[frame(0), frame(1)], &[])
            .unwrap();

        let dets = core.last_detections();
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].camera, 0);
        assert_eq!(dets[1].camera, 1);
    }
}
