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

#[inline]
fn render_pose_bits(p: RenderPose) -> [u32; 3] {
    [p.yaw.to_bits(), p.pitch.to_bits(), p.fov_degrees.to_bits()]
}

/// Bit-exact cache of the most recent constrained-look pose resolution on a `Session`.
///
/// Keyed by `(coverage_revision, lut_generation)` so any calibration geometry edit,
/// viewport aspect change, coverage install/rebuild, output chart override, or lazy
/// LUT cell promotion invalidates it automatically.
#[derive(Clone, Copy)]
pub(crate) struct ConstrainedPoseCache {
    coverage_revision: u64,
    lut_generation: u64,
    previous_bits: [u32; 3],
    requested_bits: [u32; 3],
    accepted: RenderPose,
}

fn same_coverage_geometry(current: &Calibration, updated: &Calibration) -> bool {
    if current.lenses != updated.lenses || current.framing != updated.framing {
        return false;
    }
    if current.projection == updated.projection {
        return true;
    }
    let mut g = updated.projection.clone();
    if let (Some(old), Some(new)) = (current.projection.camera_rig(), g.camera_rig_mut()) {
        new.blend_width_rad = old.blend_width_rad;
        for (o, n) in old.cameras.iter().zip(new.cameras.iter_mut()) {
            n.seam_bias_rad = o.seam_bias_rad;
        }
    }
    current.projection == g
}

fn same_aspect(a: &ViewportSize, b: &ViewportSize) -> bool {
    u64::from(a.width) * u64::from(b.height) == u64::from(b.width) * u64::from(a.height)
}

fn strip_calibration_metadata(calibration: &Calibration) -> Calibration {
    let mut stripped = calibration.clone();
    stripped.metadata = None;
    stripped.archive.clear();
    stripped
}

/// Pre-built coverage state computed off-thread for a specific calibration geometry and viewport aspect.
pub struct PreparedCoverage {
    calibration: Calibration,
    viewport: ViewportSize,
    outcome: Result<Controller, String>,
}

impl PreparedCoverage {
    /// Compute coverage bounds and anchor for `calibration` and `viewport_size`.
    ///
    /// Safe to invoke on a background worker thread and install later via
    /// [`Session::install_coverage`].
    pub fn build(calibration: &Calibration, viewport_size: &ViewportSize) -> Self {
        let outcome = Controller::new(calibration, viewport_size);
        Self {
            calibration: strip_calibration_metadata(calibration),
            viewport: viewport_size.clone(),
            outcome,
        }
    }

    /// Constrain a render-space pose against this pre-built coverage off-thread.
    ///
    /// Produces the same accepted pose as [`Session::constrain_render_pose`] once
    /// installed into a session with matching geometry and viewport aspect.
    pub fn constrain_pose(
        &self,
        previous: RenderPose,
        requested: RenderPose,
    ) -> Result<RenderPose, SessionError> {
        if !valid_render_pose(previous) || !valid_render_pose(requested) {
            return Err(SessionError::Config("invalid interactive pose".into()));
        }
        match &self.outcome {
            Ok(controller) => controller
                .constrain(previous, requested)
                .map_err(SessionError::Config),
            Err(error) => Err(SessionError::Config(error.clone())),
        }
    }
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
        let coverage_unchanged = same_coverage_geometry(current, &calibration);
        let tracking_unchanged = coverage_unchanged
            && current.schema_version == calibration.schema_version
            && current.sync_offset == calibration.sync_offset
            && current.sync_drift_ppm == calibration.sync_drift_ppm
            && current.field_corners == calibration.field_corners
            && (self.detection_filter.is_none() || current.same_parameters(&calibration));
        let rebuilt = if !coverage_unchanged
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
        if !coverage_unchanged && !eager_coverage {
            self.invalidate_preview_coverage();
        }
        self.executor.apply_calibration(calibration);
        if let Some(controller) = rebuilt {
            self.coverage_motion = Some(controller);
            self.coverage_error = None;
            self.bump_coverage_revision();
            self.reset_coverage_clock();
        } else if !coverage_unchanged {
            self.coverage_error = None;
            if eager_coverage {
                self.bump_coverage_revision();
            }
        }
        if !tracking_unchanged {
            self.reset_autocam_state();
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
        if self.has_output_chart_override() {
            return Err(SessionError::Config(
                "constrained look requires dynamic perspective output (clear output chart override first)"
                    .into(),
            ));
        }
        self.prepare_coverage()?;
        let ctrl = self.coverage_motion.as_ref().expect("prepared coverage");
        let lut_gen_before = ctrl.lut_generation();
        let previous_bits = render_pose_bits(previous);
        let requested_bits = render_pose_bits(requested);
        if let Some(cached) = self.last_constrained_pose
            && cached.coverage_revision == self.coverage_revision
            && cached.lut_generation == lut_gen_before
            && cached.previous_bits == previous_bits
            && cached.requested_bits == requested_bits
        {
            return Ok(cached.accepted);
        }
        let accepted = ctrl
            .constrain(previous, requested)
            .map_err(SessionError::Config)?;
        let lut_gen_after = ctrl.lut_generation();
        self.last_constrained_pose =
            (lut_gen_after == lut_gen_before).then_some(ConstrainedPoseCache {
                coverage_revision: self.coverage_revision,
                lut_generation: lut_gen_after,
                previous_bits,
                requested_bits,
                accepted,
            });
        Ok(accepted)
    }

    /// Signed unwrapped yaw delta from `from` to `to` avoiding uncovered gaps when
    /// constrained look coverage is active.
    pub(crate) fn preferred_yaw_delta(&self, from: RenderPose, to: RenderPose) -> f32 {
        if self.constrained_look
            && let Some(ctrl) = self.coverage_motion.as_ref()
            && ctrl.matches_viewport(self.executor.viewport_size())
        {
            return ctrl.preferred_yaw_delta(from, to);
        }
        let x = (f64::from(to.yaw - from.yaw) + std::f64::consts::PI)
            .rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;
        x as f32
    }

    /// Whether a usable coverage controller is built and matches the current viewport.
    ///
    /// Returns `false` while coverage is unbuilt, stale for the viewport aspect, or
    /// cached as unavailable for the current geometry.
    pub fn is_coverage_ready(&self) -> bool {
        let size = self.executor.viewport_size();
        self.coverage_motion
            .as_ref()
            .is_some_and(|c| c.matches_viewport(size))
    }

    /// Whether coverage computation failed for the current calibration geometry and is cached.
    pub fn has_coverage_error(&self) -> bool {
        self.coverage_error.is_some()
    }

    /// Install pre-built coverage if its geometry and viewport aspect still match this session.
    ///
    /// Returns `true` when installed (including a cached coverage error for the current geometry),
    /// or `false` if calibration geometry or viewport aspect changed while the build was in flight.
    pub fn install_coverage(&mut self, prepared: PreparedCoverage) -> bool {
        if !same_coverage_geometry(self.calibration(), &prepared.calibration)
            || !same_aspect(self.executor.viewport_size(), &prepared.viewport)
        {
            return false;
        }
        match prepared.outcome {
            Ok(controller) => {
                self.coverage_motion = Some(controller);
                self.coverage_error = None;
            }
            Err(error) => {
                self.coverage_motion = None;
                self.coverage_error = Some(error);
            }
        }
        self.bump_coverage_revision();
        self.reset_coverage_clock();
        true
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
                self.bump_coverage_revision();
                self.reset_coverage_clock();
                Ok(cap)
            }
            Err(error) => {
                self.coverage_motion = None;
                self.coverage_error = Some(error.clone());
                self.bump_coverage_revision();
                self.reset_coverage_clock();
                Err(SessionError::Config(error))
            }
        }
    }

    pub(super) fn reset_coverage_clock(&mut self) {
        self.coverage_step = 0;
        self.last_coverage_frame = None;
        self.last_constrained_pose = None;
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
        self.bump_coverage_revision();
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
                self.bump_coverage_revision();
                self.reset_coverage_clock();
            } else if aspect_changed {
                self.coverage_error = None;
                self.bump_coverage_revision();
            }
        }
        accepted
    }
}
