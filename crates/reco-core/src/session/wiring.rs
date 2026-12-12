//! Configuration wiring methods for [`StitchSession`].
//!
//! Set/clear/attach methods that configure the session after
//! construction but before running. Each method is a thin setter
//! or delegates to the underlying [`StitchCore`](crate::core::StitchCore).

use super::StitchSession;
use crate::session::sinks::{AttachedSink, SinkOptions, validate_sink_dims, validate_sink_input};
use crate::session::types::SessionError;
use crate::sink::OutputSink;

impl StitchSession {
    /// Attach an output sink to this session.
    ///
    /// Every rendered frame fans out to all attached sinks in attach
    /// order. [`SinkOptions`] decides the delivery mode (dedicated
    /// thread vs inline on the render loop) and whether a sink error
    /// aborts the session or just detaches the sink.
    ///
    /// Must be called before rendering or starting [`Self::run`].
    ///
    /// # Errors
    ///
    /// Rejects sinks whose [`wants`](OutputSink::wants) the session
    /// cannot provide (see [`Self::delivery_format`]), or whose
    /// [`expected_dims`](OutputSink::expected_dims) disagree with
    /// [`Self::delivery_dims`].
    pub fn add_sink(
        &mut self,
        sink: Box<dyn OutputSink>,
        options: SinkOptions,
    ) -> Result<(), SessionError> {
        validate_sink_input(self.delivery_format(), sink.wants(), sink.name())
            .map_err(SessionError::Config)?;
        let (width, height) = self.delivery_dims();
        validate_sink_dims(sink.expected_dims(), (width, height), sink.name())
            .map_err(SessionError::Config)?;
        // Starting a fresh sink cycle after finish_sinks() drops stale retired stats from the prior recording.
        if self.sinks.is_empty() {
            self.retired_sinks.clear();
        }
        #[cfg(feature = "gpu")]
        if self.core.executor.gpu().is_some() {
            self.delivery_delay_frames = crate::gpu::yuv_converter::YuvConverter::LATENCY_FRAMES;
        }
        self.sinks
            .push(AttachedSink::new(sink, options, width, height));
        Ok(())
    }

    /// Attach a [`Detector`](crate::detect::detector::Detector)
    /// for object detection on raw camera frames.
    ///
    /// Unsupported input residencies return a configuration error from the detection step. Temporary inference failures retain the recovery behavior of [`StitchCore::run_detection_frames`](crate::core::StitchCore::run_detection_frames).
    pub fn set_detector(&mut self, detector: Box<dyn crate::detect::detector::Detector>) {
        self.core.set_detector(detector);
    }

    /// Set the detection interval (run detection every N frames).
    ///
    /// Default is 1 (every frame). Higher values reduce detection CPU load
    /// at the cost of tracking responsiveness. The panner still receives
    /// the last known tracked objects on skipped frames.
    pub fn set_detection_interval(&mut self, interval: u64) {
        self.core.set_detection_interval(interval);
    }

    /// Attach a pipeline event sink for structured observability.
    ///
    /// See [`crate::detect::pipeline_event`] for the event vocabulary and the
    /// `BackpressuredSink` wrapper that keeps emission off the render
    /// thread. Typical usage:
    ///
    /// ```rust,ignore
    /// use reco_core::detect::pipeline_event::BackpressuredSink;
    /// use reco_io::jsonl_sink::JsonlSink;
    ///
    /// let inner = JsonlSink::create("trace.jsonl")?;
    /// let sink = BackpressuredSink::new(Box::new(inner), 256, None);
    /// session.set_event_sink(Box::new(sink));
    /// ```
    ///
    /// Pass [`None`] equivalent by not calling this at
    /// all. There is deliberately no `clear_event_sink` - in a
    /// <1.0.0 codebase we re-create the session for that. When an
    /// external consumer hits this friction we'll add one.
    pub fn set_event_sink(
        &mut self,
        sink: Box<dyn crate::detect::pipeline_event::PipelineEventSink>,
    ) {
        self.core.set_event_sink(sink);
    }

    /// Attach a singleton ball tracker. See
    /// [`StitchCore::set_ball_tracker`](crate::core::StitchCore::set_ball_tracker)
    /// for semantics - the session mirrors the core's API so push
    /// and pull consumers stay symmetric.
    pub fn set_ball_tracker(&mut self, tracker: Box<dyn crate::detect::tracker::Tracker>) {
        self.core.set_ball_tracker(tracker);
    }

    /// Attach a multi-entity player tracker. Mirror of
    /// [`StitchCore::set_player_tracker`](crate::core::StitchCore::set_player_tracker).
    pub fn set_player_tracker(&mut self, tracker: Box<dyn crate::detect::tracker::Tracker>) {
        self.core.set_player_tracker(tracker);
    }

    /// Attach a panner. When set, the tracker/panner path owns
    /// pose resolution each frame; without a panner the last world request is retained.
    pub fn set_panner(&mut self, panner: Box<dyn crate::detect::panner::Panner>) {
        self.core.set_panner(panner);
    }

    /// Set the lookahead depth and retained source-image allowance in bytes.
    ///
    /// A nonzero depth requires a nonzero allowance. Counts owned host planes
    /// in the frame buffer and native staging payload estimates,
    /// not total process memory or driver overhead. Exceeding the allowance
    /// aborts the run without shortening the requested lookahead.
    pub fn set_lookahead(&mut self, frames: usize, max_image_bytes: usize) {
        self.lookahead_frames = frames;
        self.active_lookahead_frames = frames;
        self.lookahead_memory_bytes = max_image_bytes;
    }

    /// Toggle the seam debug overlay line (see
    /// [`StitchCore::set_show_seam_line`](crate::core::StitchCore::set_show_seam_line)).
    /// Pure visualization aid with no effect on the rendered seam blend.
    pub fn set_show_seam_line(&mut self, show: bool) {
        self.core.set_show_seam_line(show);
    }

    /// Lock presentation pose resolution to a fixed render-space pose (see
    /// [`StitchCore::set_fixed_pose`](crate::core::StitchCore::set_fixed_pose)).
    pub fn set_fixed_pose(&mut self, pose: Option<crate::geometry::RenderPose>) {
        self.core.set_fixed_pose(pose);
    }

    /// Override the rendered output projection (`Panini` / `Equirectangular`) for
    /// all frames in this session, or `None` for per-frame `Perspective(pose)`.
    pub fn set_output_chart_override(
        &mut self,
        chart: Option<crate::projection::SphericalMap>,
    ) -> Result<(), SessionError> {
        Ok(self.core.set_output_chart_override(chart)?)
    }

    /// Attach a stacked-video replay recorder.
    ///
    /// Forwards to `StitchCore::set_stacked_recorder` on the
    /// session's underlying core. Push-based consumers (OBS,
    /// GStreamer bridge) that wire this get the same replay-recording
    /// ergonomics the pull-side `StitchJob::with_replay_recording`
    /// already provides: one method call, the session handles the
    /// per-frame tap + encoder lifecycle internally.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // reco-io exposes a constructor that returns the concrete
    /// // `Box<dyn StackedReplayRecorder>`; consumers don't touch
    /// // the encoder type directly.
    /// let recorder = reco_io::stacked_video::replay::session_recorder(
    ///     "replay.mkv",
    ///     reco_io::stacked_video::encoder::StackedEncoderConfig::default(),
    ///     info.stream_sizes()[0].0,
    ///     info.stream_sizes()[0].1,
    /// )?;
    /// session.set_stacked_recorder(recorder)?;
    /// ```
    pub fn set_stacked_recorder(
        &mut self,
        recorder: Box<dyn crate::core::types::StackedReplayRecorder>,
    ) -> Result<(), crate::core::types::StitchCoreError> {
        self.core.set_stacked_recorder(recorder)
    }

    /// Finalize and drop the currently attached replay recorder.
    /// No-op if no recorder is attached.
    pub fn clear_stacked_recorder(&mut self) {
        self.core.clear_stacked_recorder();
    }

    /// Flush the replay recorder's buffered bytes to disk. Call
    /// periodically (e.g. once per second) so a concurrent reader
    /// sees recent frames. No-op if no recorder is attached.
    pub fn flush_stacked_recorder(&mut self) {
        self.core.flush_stacked_recorder();
    }

    /// Enable the GPU-pack replay path.
    ///
    /// Forwards to [`crate::core::StitchCore::enable_gpu_stacked_replay`].
    /// After enabling, attach a
    /// [`crate::core::types::StackedReplayGpuRecorder`] via
    /// [`Self::set_stacked_gpu_recorder`] to route the packed atlas
    /// to an encoder. The pack runs on every YUV submit and logs
    /// its path choice once at enable time.
    #[cfg(feature = "gpu")]
    pub fn enable_gpu_stacked_replay(
        &mut self,
        layout: crate::gpu::yuv_stack_packer::StackGridLayout,
        output_size: crate::gpu::yuv_stack_packer::OutputTileSize,
    ) -> Result<(), crate::core::types::StitchCoreError> {
        self.core.enable_gpu_stacked_replay(layout, output_size)
    }

    /// Disable the GPU-pack replay path. Also finalizes any
    /// attached GPU recorder.
    #[cfg(feature = "gpu")]
    pub fn disable_gpu_stacked_replay(&mut self) {
        self.core.disable_gpu_stacked_replay();
    }

    /// Attach a GPU-pack atlas recorder. Call after
    /// [`Self::enable_gpu_stacked_replay`].
    #[cfg(feature = "gpu")]
    pub fn set_stacked_gpu_recorder(
        &mut self,
        recorder: Box<dyn crate::core::types::StackedReplayGpuRecorder>,
    ) {
        self.core.set_stacked_gpu_recorder(recorder);
    }

    /// Finalize and drop the GPU-pack atlas recorder. No-op if none
    /// is attached.
    #[cfg(feature = "gpu")]
    pub fn clear_stacked_gpu_recorder(&mut self) {
        self.core.clear_stacked_gpu_recorder();
    }

    /// Flush the GPU-pack recorder's buffered bytes to disk. No-op
    /// if none is attached.
    #[cfg(feature = "gpu")]
    pub fn flush_stacked_gpu_recorder(&mut self) {
        self.core.flush_stacked_gpu_recorder();
    }

    /// Atlas dimensions the active GPU packer produces, or `None` if
    /// the GPU-pack path is not enabled. Consumers use this to open
    /// an encoder sized for the atlas.
    #[cfg(feature = "gpu")]
    pub fn stacked_atlas_dims(&self) -> Option<(u32, u32)> {
        self.core.stacked_atlas_dims()
    }

    /// Update calibration parameters and recompute coverage boundary.
    ///
    /// Delegates to [`StitchCore::update_calibration`](crate::core::StitchCore::update_calibration), including its validation and reconstruction requirements.
    pub fn update_calibration(
        &mut self,
        calibration: crate::calibration::Calibration,
    ) -> Result<(), SessionError> {
        self.core.update_calibration(calibration)?;
        Ok(())
    }

    /// Update calibration parameters in place for interactive preview editing.
    ///
    /// Delegates to [`StitchCore::update_calibration_preview`](crate::core::StitchCore::update_calibration_preview).
    pub fn update_calibration_preview(
        &mut self,
        calibration: crate::calibration::Calibration,
    ) -> Result<(), SessionError> {
        self.core.update_calibration_preview(calibration)?;
        Ok(())
    }

    /// Resize the preview viewport without discarding prepared preview frames.
    ///
    /// Rejected while output sinks are attached so fixed-dimension encoders never receive
    /// mismatched delivery frames; finish sinks with [`Self::finish_sinks`] before resizing.
    pub fn resize_preview(&mut self, width: u32, height: u32) -> Result<(), SessionError> {
        if self.has_sinks() {
            return Err(SessionError::Config(
                "cannot resize preview while output sinks are attached; call finish_sinks first"
                    .into(),
            ));
        }
        self.core.resize_preview(width, height)?;
        Ok(())
    }
}
