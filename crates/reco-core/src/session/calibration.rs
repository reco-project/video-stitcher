//! Coverage constraints, render-pose resolution, and transactional live calibration updates.

use super::{Session, SessionError};
use crate::calibration::Calibration;
use crate::detect::pipeline_event::PipelineEvent;
use crate::geometry::{RenderPose, WorldPose};
use crate::projection::coverage::controller::Controller;
use crate::render::viewport::ViewportSize;

fn valid_render_pose(p: RenderPose) -> bool {
    p.yaw.is_finite()
        && p.pitch.is_finite()
        && p.fov_degrees.is_finite()
        && (1.0..=179.0).contains(&p.fov_degrees)
}

fn same_geometry(current: &Calibration, updated: &Calibration) -> bool {
    if current.same_parameters(updated) {
        return true;
    }
    let mut g = updated.clone();
    if let (Some(old), Some(new)) = (
        current.projection.camera_rig(),
        g.projection.camera_rig_mut(),
    ) {
        new.blend_width_rad = old.blend_width_rad;
        for (o, n) in old.cameras.iter().zip(new.cameras.iter_mut()) {
            n.seam_bias_rad = o.seam_bias_rad;
        }
    }
    current.same_parameters(&g)
}

impl Session {
    /// Edit a private calibration draft and apply it transactionally via [`Self::update_calibration`].
    pub fn edit_calibration(
        &mut self,
        edit: impl FnOnce(&mut Calibration),
    ) -> Result<(), SessionError> {
        let mut draft = self.calibration().clone();
        edit(&mut draft);
        self.update_calibration(draft)
    }

    /// Apply an edited calibration without changing input layout or projection kind.
    ///
    /// Invalid documents or changed dimensions/camera count/projection kind are rejected without
    /// mutation. Geometry changes rebuild coverage (when prepared or constrained look is active
    /// without a fixed pose), clear cached detections, and reset attached filter/trackers/panner.
    pub fn update_calibration(&mut self, calibration: Calibration) -> Result<(), SessionError> {
        self.apply_calibration_update(calibration, true)
    }

    /// Apply validated preview geometry immediately without eagerly rebuilding coverage.
    ///
    /// Geometry changes invalidate coverage and reset cached detections, filter, trackers, panner,
    /// and requested world pose; the next pose constraint or [`Self::prepare_coverage`] rebuilds it.
    pub fn update_calibration_preview(
        &mut self,
        calibration: Calibration,
    ) -> Result<(), SessionError> {
        self.apply_calibration_update(calibration, false)
    }

    fn apply_calibration_update(
        &mut self,
        calibration: Calibration,
        eager_coverage: bool,
    ) -> Result<(), SessionError> {
        calibration.validate()?;
        let current = self.calibration();
        if current == &calibration {
            return Ok(());
        }
        if std::mem::discriminant(&current.projection)
            != std::mem::discriminant(&calibration.projection)
            || current.projection.camera_count() != calibration.projection.camera_count()
            || current.lenses.len() != calibration.lenses.len()
            || current
                .lenses
                .iter()
                .zip(&calibration.lenses)
                .any(|(o, n)| (o.width, o.height) != (n.width, n.height))
        {
            return Err(SessionError::CalibrationRequiresRebuild(
                "projection kind, camera count, or calibration image dimensions changed",
            ));
        }
        let tracking_unchanged = same_geometry(current, &calibration)
            && (self.detection_filter.is_none() || current.same_parameters(&calibration));
        let rebuilt = if !tracking_unchanged
            && eager_coverage
            && (self.coverage_motion.is_some()
                || (self.constrained_look && self.fixed_render_pose.is_none()))
        {
            Some(
                Controller::new(&calibration, self.executor.viewport_size())
                    .map_err(SessionError::Config)?,
            )
        } else {
            None
        };
        if !tracking_unchanged && !eager_coverage {
            self.invalidate_preview_coverage();
        }
        self.executor.apply_calibration(calibration);
        if let Some(controller) = rebuilt {
            self.coverage_motion = Some(controller);
            self.coverage_error = None;
            self.reset_coverage_clock();
        } else if !tracking_unchanged {
            self.coverage_error = None;
        }
        if !tracking_unchanged {
            self.clear_detection_cache();
            if let Some(f) = &mut self.detection_filter {
                f.reset();
            }
            if let Some(t) = &mut self.ball_tracker {
                t.reset();
            }
            if let Some(t) = &mut self.player_tracker {
                t.reset();
            }
            if let Some(p) = &mut self.panner {
                p.reset();
            }
            self.requested_world_pose = WorldPose::default();
        }
        Ok(())
    }

    /// Constrain direct render-space manipulation without advancing tracking motion.
    pub fn constrain_render_pose(
        &mut self,
        previous: RenderPose,
        requested: RenderPose,
    ) -> Result<RenderPose, SessionError> {
        if !valid_render_pose(previous) || !valid_render_pose(requested) {
            return Err(SessionError::Config("invalid interactive pose".into()));
        }
        if !self.constrained_look {
            return Ok(requested);
        }
        self.prepare_coverage()?;
        self.coverage_motion
            .as_ref()
            .expect("prepared coverage")
            .constrain(previous, requested)
            .map_err(SessionError::Config)
    }

    /// Prepare coverage for the accepted calibration and viewport, returning its vertical FOV cap.
    pub fn prepare_coverage(&mut self) -> Result<f32, SessionError> {
        let size = self.executor.viewport_size();
        if let Some(c) = &self.coverage_motion
            && c.matches_viewport(size)
        {
            return Ok(c.cap());
        }
        if let Some(error) = &self.coverage_error {
            return Err(SessionError::Config(error.clone()));
        }
        match Controller::new(self.calibration(), size) {
            Ok(c) => {
                let cap = c.cap();
                self.coverage_motion = Some(c);
                self.coverage_error = None;
                self.reset_coverage_clock();
                Ok(cap)
            }
            Err(error) => {
                self.coverage_motion = None;
                self.coverage_error = Some(error.clone());
                self.reset_coverage_clock();
                Err(SessionError::Config(error))
            }
        }
    }

    pub(super) fn reset_coverage_clock(&mut self) {
        self.coverage_step = 0;
        self.last_coverage_frame = None;
    }

    fn validate_presentation_request(
        requested: WorldPose,
        frame_seconds: f32,
    ) -> Result<(), SessionError> {
        if !frame_seconds.is_finite()
            || frame_seconds <= 0.0
            || !requested.yaw.is_finite()
            || !requested.pitch.is_finite()
            || !requested.fov_degrees.is_finite()
            || !(1.0..=179.0).contains(&requested.fov_degrees)
        {
            return Err(SessionError::Config(
                "invalid presentation pose or frame duration".into(),
            ));
        }
        Ok(())
    }

    fn advance_pose_inner(
        &mut self,
        requested: WorldPose,
        event_frame_index: u64,
        coverage_index: u64,
        frame_seconds: f32,
    ) -> Result<(RenderPose, bool), SessionError> {
        Self::validate_presentation_request(requested, frame_seconds)?;
        let mut stepped_coverage = false;
        let pose = if let Some(fixed) = self.fixed_render_pose {
            if !valid_render_pose(fixed) {
                return Err(SessionError::Config("invalid fixed render pose".into()));
            }
            fixed
        } else if !self.constrained_look {
            self.calibration().world_to_render_pose(requested)
        } else {
            self.prepare_coverage()?;
            let pose = self
                .coverage_motion
                .as_mut()
                .expect("prepared coverage")
                .advance(
                    self.executor.calibration(),
                    requested,
                    coverage_index,
                    frame_seconds,
                )
                .map_err(SessionError::Config)?;
            stepped_coverage = true;
            pose
        };
        if let Some(sink) = self.event_sink.as_deref_mut() {
            sink.emit(PipelineEvent::RenderPoseResolved {
                frame_index: event_frame_index,
                pose,
            });
        }
        Ok((pose, stepped_coverage))
    }

    pub(super) fn advance_pose_for_current_frame(
        &mut self,
        requested: WorldPose,
        frame_seconds: f32,
    ) -> Result<RenderPose, SessionError> {
        Self::validate_presentation_request(requested, frame_seconds)?;
        let frame_index = self.frame_count;
        let next_step = if self.fixed_render_pose.is_none() && self.constrained_look {
            match self.last_coverage_frame {
                Some(prev) if prev == frame_index => self.coverage_step,
                Some(_) => self.coverage_step.checked_add(1).ok_or_else(|| {
                    SessionError::Config("coverage presentation clock overflow".into())
                })?,
                None => 0,
            }
        } else {
            0
        };
        let (pose, stepped_coverage) =
            self.advance_pose_inner(requested, frame_index, next_step, frame_seconds)?;
        if stepped_coverage {
            self.coverage_step = next_step;
            self.last_coverage_frame = Some(frame_index);
        }
        Ok(pose)
    }

    /// Resolve one world-space pose request into a render-space pose over one output frame.
    pub fn advance_pose(
        &mut self,
        requested: WorldPose,
        index: u64,
        frame_seconds: f32,
    ) -> Result<RenderPose, SessionError> {
        Self::validate_presentation_request(requested, frame_seconds)?;
        let next_step = if self.fixed_render_pose.is_none() && self.constrained_look {
            match self.last_coverage_frame {
                Some(prev) if prev == index => self.coverage_step,
                Some(prev) if Some(index) == prev.checked_add(1) => {
                    self.coverage_step.checked_add(1).ok_or_else(|| {
                        SessionError::Config("coverage presentation clock overflow".into())
                    })?
                }
                Some(_) => {
                    return Err(SessionError::Config(
                        "coverage presentation clock is discontinuous".into(),
                    ));
                }
                None => 0,
            }
        } else {
            0
        };
        let (pose, stepped_coverage) =
            self.advance_pose_inner(requested, index, next_step, frame_seconds)?;
        if stepped_coverage {
            self.coverage_step = next_step;
            self.last_coverage_frame = Some(index);
        }
        Ok(pose)
    }

    /// Resolve the latest world-space camera decision for the next submitted frame.
    pub fn advance_render_pose(&mut self, frame_seconds: f32) -> Result<RenderPose, SessionError> {
        self.advance_pose_for_current_frame(self.requested_world_pose, frame_seconds)
    }

    /// Resize the output viewport, rebuilding an active coverage controller before accepting.
    pub fn resize(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        if width == 0 || height == 0 {
            return None;
        }
        let size = ViewportSize { width, height };
        if self.executor.viewport_size() == &size {
            return Some((width, height));
        }
        let delivered = self.delivery_format().viewport_dims(width, height);
        if let Some(sink) = self
            .sinks
            .iter()
            .find(|s| s.expected_dims().is_some_and(|exp| exp != delivered))
        {
            let exp = sink.expected_dims().expect("matched Some above");
            log::warn!(
                "Resize to {width}x{height} (delivery {}x{}) rejected: sink '{}' expects {}x{}",
                delivered.0,
                delivered.1,
                sink.name(),
                exp.0,
                exp.1
            );
            return None;
        }
        let rebuilt = match self
            .coverage_motion
            .as_ref()
            .filter(|c| !c.matches_viewport(&size))
            .map(|_| Controller::new(self.calibration(), &size))
            .transpose()
        {
            Ok(c) => c,
            Err(error) => {
                log::warn!("Coverage resize rejected: {error}");
                return None;
            }
        };
        self.apply_resize(width, height, rebuilt)
    }

    /// Resize the preview viewport without discarding prepared preview frames.
    ///
    /// Rejected while output sinks are attached so fixed-dimension encoders never receive
    /// mismatched frames; call [`Self::finish_sinks`] before resizing.
    pub fn resize_preview(&mut self, width: u32, height: u32) -> Result<(), SessionError> {
        if self.has_sinks() {
            return Err(SessionError::Config(
                "cannot resize preview while output sinks are attached; call finish_sinks first"
                    .into(),
            ));
        }
        let size = ViewportSize { width, height };
        size.validate()
            .map_err(|e| SessionError::Config(e.to_string()))?;
        if self.executor.viewport_size() == &size {
            return Ok(());
        }
        let prev = self.executor.viewport_size();
        let aspect_changed = u64::from(prev.width) * u64::from(size.height)
            != u64::from(size.width) * u64::from(prev.height);
        self.apply_resize(width, height, None)
            .ok_or_else(|| SessionError::Config("viewport resize rejected".into()))?;
        if aspect_changed {
            self.invalidate_preview_coverage();
        }
        Ok(())
    }

    pub(super) fn invalidate_preview_coverage(&mut self) {
        self.coverage_motion = None;
        self.coverage_error = None;
        self.reset_coverage_clock();
    }

    fn apply_resize(
        &mut self,
        width: u32,
        height: u32,
        rebuilt: Option<Controller>,
    ) -> Option<(u32, u32)> {
        let prev = self.executor.viewport_size().clone();
        let aspect_changed =
            u64::from(prev.width) * u64::from(height) != u64::from(width) * u64::from(prev.height);
        let accepted = self.executor.resize(width, height);
        if accepted.is_some() {
            if let Some(c) = rebuilt {
                self.coverage_motion = Some(c);
                self.coverage_error = None;
                self.reset_coverage_clock();
            } else if aspect_changed {
                self.coverage_error = None;
            }
        }
        accepted
    }
}
