//! Shared coverage for world-space tracking and direct render-space interaction.

use super::{StitchCore, StitchCoreError};
use crate::geometry::{RenderPose, WorldPose};
use crate::projection::coverage::controller::Controller;
use crate::render::viewport::ViewportSize;

impl StitchCore {
    /// Constrain direct manipulation without advancing the tracking clock or adding inertia.
    ///
    /// Both arguments and the result are render-space poses, directly usable by render-at-pose methods. Feed the accepted result back into the input control so blocked movement does not accumulate. Yaw requests use the nearest periodic equivalent to the previous pose. Movement follows a supported segment and slides at contact; zoom may move the view inward to fit. A previous pose invalidated by geometry changes or re-enabling constraints is fitted anew. Disabled constraints return the request unchanged. The derived coverage controller is built on first use.
    pub fn constrain_render_pose(
        &mut self,
        previous: RenderPose,
        requested: RenderPose,
    ) -> Result<RenderPose, StitchCoreError> {
        validate_interactive_poses(previous, requested)?;
        if !self.constrained_look {
            return Ok(requested);
        }
        self.prepare_coverage()?;
        self.coverage_motion
            .as_ref()
            .expect("prepared coverage")
            .constrain(previous, requested)
            .map_err(StitchCoreError::Config)
    }

    /// Prepare coverage for the accepted calibration and viewport, returning its vertical FOV cap.
    ///
    /// Optional warm-up: pose constraints and tracking call this lazily. Repeated calls preserve the controller and motion state, and cache preparation failures until geometry or viewport aspect changes. Strict calibration edits refresh coverage whenever a controller is already prepared or constrained look is active without a fixed pose; viewport resizes rebuild an existing controller; preview edits invalidate it. No-op, provenance-only, and (without a detection filter) `CameraRig` blend-width and seam-bias edits preserve it.
    pub fn prepare_coverage(&mut self) -> Result<f32, StitchCoreError> {
        let size = self.executor.viewport_size();
        if let Some(controller) = &self.coverage_motion
            && controller.matches_viewport(size)
        {
            return Ok(controller.cap());
        }
        if let Some(error) = &self.coverage_error {
            return Err(StitchCoreError::Config(error.clone()));
        }
        match Controller::new(self.calibration(), size) {
            Ok(controller) => {
                let cap = controller.cap();
                self.coverage_motion = Some(controller);
                self.coverage_error = None;
                Ok(cap)
            }
            Err(error) => {
                self.coverage_motion = None;
                self.coverage_error = Some(error.clone());
                Err(StitchCoreError::Config(error))
            }
        }
    }

    /// Apply preview dimensions immediately, invalidating coverage when the aspect changes.
    ///
    /// Coverage is rebuilt lazily on the next pose constraint or [`Self::prepare_coverage`]
    /// call. Same-aspect resizes preserve coverage and motion. Internal output and readback storage
    /// are recreated when next used. Recording consumers must retain their encoder dimensions.
    pub fn resize_preview(&mut self, width: u32, height: u32) -> Result<(), StitchCoreError> {
        let size = ViewportSize { width, height };
        size.validate()
            .map_err(|e| StitchCoreError::Config(e.to_string()))?;
        if (width, height) == self.output_dims() && self.executor.viewport_size() == &size {
            return Ok(());
        }
        let prev = self.executor.viewport_size();
        let aspect_changed = u64::from(prev.width) * u64::from(size.height)
            != u64::from(size.width) * u64::from(prev.height);
        self.apply_resize(width, height, None)
            .ok_or_else(|| StitchCoreError::Config("viewport resize rejected".into()))?;
        if aspect_changed {
            self.invalidate_preview_coverage();
        }
        Ok(())
    }

    pub(super) fn invalidate_preview_coverage(&mut self) {
        self.coverage_motion = None;
        self.coverage_error = None;
    }

    /// Resolve one world-space request into a render-space pose over one output frame.
    ///
    /// `frame_seconds` is the finite positive output frame duration, not processing time. Indices must be consecutive; repeating the current index returns the same pose without advancing motion. The first index after geometry changes or a constrained-look toggle establishes a new stream. Do not feed the returned render-space pose back as a world-space request.
    ///
    /// Disabling constrained look bypasses coverage but still applies the world-to-render orientation. Explicit render-at-pose methods accept the result directly and do not advance this controller a second time.
    pub fn advance_pose(
        &mut self,
        requested: WorldPose,
        index: u64,
        frame_seconds: f32,
    ) -> Result<RenderPose, StitchCoreError> {
        if !frame_seconds.is_finite()
            || frame_seconds <= 0.0
            || !requested.yaw.is_finite()
            || !requested.pitch.is_finite()
            || !requested.fov_degrees.is_finite()
            || !(1.0..=179.0).contains(&requested.fov_degrees)
        {
            return Err(StitchCoreError::Config(
                "invalid presentation pose or frame duration".into(),
            ));
        }
        let pose = if let Some(fixed) = self.fixed_render_pose {
            if !fixed.yaw.is_finite()
                || !fixed.pitch.is_finite()
                || !fixed.fov_degrees.is_finite()
                || !(1.0..=179.0).contains(&fixed.fov_degrees)
            {
                return Err(StitchCoreError::Config("invalid fixed render pose".into()));
            }
            fixed
        } else if !self.constrained_look {
            self.calibration().world_to_render_pose(requested)
        } else {
            self.prepare_coverage()?;
            self.coverage_motion
                .as_mut()
                .expect("prepared coverage")
                .advance(self.executor.calibration(), requested, index, frame_seconds)
                .map_err(StitchCoreError::Config)?
        };
        if let Some(sink) = self.event_sink.as_deref_mut() {
            sink.emit(
                crate::detect::pipeline_event::PipelineEvent::RenderPoseResolved {
                    frame_index: index,
                    pose,
                },
            );
        }
        Ok(pose)
    }
}

fn validate_interactive_poses(
    previous: RenderPose,
    requested: RenderPose,
) -> Result<(), StitchCoreError> {
    if [previous, requested].iter().any(|p| {
        !p.yaw.is_finite()
            || !p.pitch.is_finite()
            || !p.fov_degrees.is_finite()
            || !(1.0..=179.0).contains(&p.fov_degrees)
    }) {
        return Err(StitchCoreError::Config("invalid interactive pose".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
