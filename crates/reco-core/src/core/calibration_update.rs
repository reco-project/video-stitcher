//! Acceptance boundary for live calibration edits.

use super::{StitchCore, StitchCoreError};
use crate::calibration::Calibration;
use crate::projection::coverage::controller::Controller;

/// Compare geometry while ignoring blending and save provenance (`metadata`/`archive`).
/// Detection policies may depend on blending independently.
pub(super) fn same_geometry(current: &Calibration, updated: &Calibration) -> bool {
    if current.same_parameters(updated) {
        return true;
    }
    // Newly added fields conservatively require invalidation too.
    let mut geometry = updated.clone();
    if let (Some(old), Some(new)) = (
        current.projection.camera_rig(),
        geometry.projection.camera_rig_mut(),
    ) {
        new.blend_width_rad = old.blend_width_rad;
        for (o, n) in old.cameras.iter().zip(new.cameras.iter_mut()) {
            n.seam_bias_rad = o.seam_bias_rad;
        }
    }
    current.same_parameters(&geometry)
}

impl StitchCore {
    /// Edit a private draft and accept it through [`Self::update_calibration`].
    ///
    /// The closure runs once. Rejected edits leave the engine unchanged.
    pub fn edit_calibration(
        &mut self,
        edit: impl FnOnce(&mut Calibration),
    ) -> Result<(), StitchCoreError> {
        let mut draft = self.calibration().clone();
        edit(&mut draft);
        self.update_calibration(draft)
    }

    /// Apply an edited calibration without changing input layout or projection kind.
    ///
    /// Invalid documents and changed image dimensions, camera count, or projection kind are rejected without changing the accepted state. No-op edits, provenance-only (`metadata`/`archive`) edits, and (without a detection filter) `CameraRig` blend-width and seam-bias edits preserve coverage, cached detections, detection-filter state, and attached camera control. Other accepted edits refresh coverage (preflighting it whenever coverage was already prepared or constrained look is active without a fixed pose), clear cached detections, reset any attached detection filter, trackers, and panner, and reset the requested world pose to its default. Filters can use blending to select camera ownership. Backend geometry is refreshed on every changed document. See this module's CPU/GPU regression tests.
    pub fn update_calibration(&mut self, calibration: Calibration) -> Result<(), StitchCoreError> {
        let tracking_unchanged = self.validate_calibration_update(&calibration)?;
        if self.calibration() == &calibration {
            return Ok(());
        }
        let rebuilt = if tracking_unchanged {
            None
        } else if self.coverage_motion.is_some()
            || (self.constrained_look && self.fixed_render_pose.is_none())
        {
            Some(
                Controller::new(&calibration, self.executor.viewport_size())
                    .map_err(StitchCoreError::Config)?,
            )
        } else {
            None
        };
        self.accept_calibration(calibration, tracking_unchanged, rebuilt);
        Ok(())
    }

    /// Apply validated preview geometry immediately without eagerly rebuilding coverage.
    ///
    /// Geometry changes invalidate coverage and reset cached detections, any attached detection filter, trackers, panner, and the requested world pose; the next pose constraint or [`Self::prepare_coverage`] rebuilds coverage synchronously. A valid document can have no usable coverage: that preparation error does not roll back the edited document. Invalid documents and changed image dimensions, camera count, or projection kind are rejected without mutation. Offline export and automatic tracking should use [`Self::update_calibration`].
    pub fn update_calibration_preview(
        &mut self,
        calibration: Calibration,
    ) -> Result<(), StitchCoreError> {
        let tracking_unchanged = self.validate_calibration_update(&calibration)?;
        if self.calibration() == &calibration {
            return Ok(());
        }
        if !tracking_unchanged {
            self.invalidate_preview_coverage();
        }
        self.accept_calibration(calibration, tracking_unchanged, None);
        Ok(())
    }

    fn validate_calibration_update(
        &self,
        calibration: &Calibration,
    ) -> Result<bool, StitchCoreError> {
        calibration.validate()?;
        let current = self.calibration();
        if current == calibration {
            return Ok(true);
        }
        if std::mem::discriminant(&current.projection)
            != std::mem::discriminant(&calibration.projection)
            || current.projection.camera_count() != calibration.projection.camera_count()
            || current.lenses.len() != calibration.lenses.len()
            || current
                .lenses
                .iter()
                .zip(&calibration.lenses)
                .any(|(old, new)| (old.width, old.height) != (new.width, new.height))
        {
            return Err(StitchCoreError::CalibrationRequiresRebuild(
                "projection kind, camera count, or calibration image dimensions changed",
            ));
        }
        Ok(same_geometry(current, calibration)
            && (self.detection_filter.is_none() || current.same_parameters(calibration)))
    }

    fn accept_calibration(
        &mut self,
        calibration: Calibration,
        tracking_unchanged: bool,
        rebuilt: Option<Controller>,
    ) {
        self.executor.apply_calibration(calibration);
        if let Some(controller) = rebuilt {
            self.coverage_motion = Some(controller);
            self.coverage_error = None;
        } else if !tracking_unchanged {
            self.coverage_error = None;
        }
        if !tracking_unchanged {
            self.clear_detection_cache();
            if let Some(filter) = &mut self.detection_filter {
                filter.reset();
            }
            if let Some(tracker) = &mut self.ball_tracker {
                tracker.reset();
            }
            if let Some(tracker) = &mut self.player_tracker {
                tracker.reset();
            }
            if let Some(panner) = &mut self.panner {
                panner.reset();
            }
            self.requested_world_pose = crate::geometry::WorldPose::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{Lens, Projection};
    use crate::detect::DetectionFilter;
    use crate::detect::mapped_detection::MappedDetection;
    use crate::detect::panner::{PanContext, Panner};
    use crate::detect::tracker::{TrackedEntity, Tracker, WorldState};
    use crate::geometry::{RenderPose, WorldPose};
    use crate::render::planes::Nv12Planes;
    use crate::render::viewport::ViewportSize;
    use crate::stitch::test_support::{calib, nv12};
    use crate::stitch::{CpuExecutor, Executor, StitchExecutor};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 36;

    #[test]
    fn preview_edits_render_immediately_and_publish_only_current_coverage() {
        let mut core = cpu(calib(WIDTH, HEIGHT));
        core.prepare_coverage().unwrap();
        let original = core.calibration().clone();
        let original_pixels = render(&mut core);
        let mut first = original.clone();
        first.framing.tilt += 0.03;
        core.update_calibration_preview(first.clone()).unwrap();
        assert_eq!(core.calibration(), &first);
        assert_eq!(core.coverage_max_fov_degrees(), None);
        assert_ne!(render(&mut core), original_pixels);
        assert!(core.prepare_coverage().is_ok());

        let mut latest = original.clone();
        latest.framing.roll -= 0.04;
        latest.lenses[0].correction = 0.8;
        core.update_calibration_preview(latest.clone()).unwrap();
        assert_eq!(core.calibration(), &latest);
        assert_eq!(core.coverage_max_fov_degrees(), None);
        let cap = core.prepare_coverage().unwrap();
        assert_eq!(core.calibration(), &latest);
        let mut fresh = cpu(latest.clone());
        assert_eq!(cap, fresh.prepare_coverage().unwrap());
        assert_eq!(core.coverage_max_fov_degrees(), Some(cap));
        assert_eq!(render(&mut core), render(&mut fresh));
        let accepted_pixels = render(&mut core);
        let mut invalid = latest;
        invalid.lenses[0].width = 0;
        assert!(core.update_calibration_preview(invalid).is_err());
        assert_eq!(render(&mut core), accepted_pixels);
    }

    #[test]
    fn preview_edits_reset_attached_camera_control_and_invalidate_coverage() {
        let mut core = cpu(calib(WIDTH, HEIGHT));
        core.prepare_coverage().unwrap();
        let (ball, player, panner, filter) = attach_counting_controls(&mut core);
        seed_tracking_state(&mut core);

        let mut draft = core.calibration().clone();
        draft.framing.roll += 0.05;
        core.update_calibration_preview(draft.clone()).unwrap();
        assert_eq!(core.calibration(), &draft);
        assert_eq!(core.coverage_max_fov_degrees(), None);
        assert_eq!(
            reset_counts(&[&ball, &player, &panner, &filter]),
            [1, 1, 1, 1]
        );
        assert_tracking_state_cleared(&core);

        // Rejected preview edits must not reset controls or clear cached state.
        seed_tracking_state(&mut core);
        let mut invalid = draft.clone();
        invalid.lenses[0].width = 0;
        assert!(matches!(
            core.update_calibration_preview(invalid),
            Err(StitchCoreError::Calibration(_))
        ));
        let mut resized = draft.clone();
        resized.lenses[0].width *= 2;
        assert!(matches!(
            core.update_calibration_preview(resized),
            Err(StitchCoreError::CalibrationRequiresRebuild(_))
        ));
        assert_eq!(core.calibration(), &draft);
        assert_eq!(
            reset_counts(&[&ball, &player, &panner, &filter]),
            [1, 1, 1, 1]
        );
        assert_tracking_state_preserved(&core);
    }

    fn cpu(calibration: Calibration) -> StitchCore {
        let executor = {
            let source_sizes = vec![(WIDTH, HEIGHT); calibration.projection.camera_count()];
            CpuExecutor::new(
                calibration,
                ViewportSize {
                    width: WIDTH,
                    height: HEIGHT,
                },
                source_sizes,
                false,
            )
        }
        .unwrap();
        StitchCore::new(Executor::Cpu(Box::new(executor))).unwrap()
    }

    fn render(core: &mut StitchCore) -> Vec<u8> {
        let (y, uv) = nv12(WIDTH, HEIGHT, 20);
        let planes = vec![Nv12Planes { y: &y, uv: &uv }; core.camera_count()];
        core.executor
            .stitch(
                &planes,
                RenderPose {
                    yaw: 0.1,
                    pitch: -0.03,
                    fov_degrees: 70.0,
                },
            )
            .unwrap()
    }

    fn detection() -> MappedDetection {
        MappedDetection {
            camera: 0,
            class_id: 0,
            confidence: 1.0,
            camera_center: (0.5, 0.5),
            camera_size: (0.1, 0.1),
            position: Some(crate::geometry::YawPitch {
                yaw: 0.0,
                pitch: 0.0,
            }),
        }
    }

    fn rejection_preserves_state(make: impl Fn(Calibration) -> StitchCore) {
        let calibration = calib(WIDTH, HEIGHT);
        let mut core = make(calibration.clone());
        core.last_detections.push(detection());
        let accepted = serde_json::to_value(core.calibration()).unwrap();
        let pixels = render(&mut core);
        let coverage = core.prepare_coverage().unwrap();
        let mut drafts = Vec::new();
        let mut draft = calibration.clone();
        draft.schema_version = u32::MAX;
        drafts.push(draft);
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut draft = calibration.clone();
            draft.framing.yaw = invalid;
            drafts.push(draft);
        }
        let mut draft = calibration.clone();
        draft.lenses[0].fx = 0.0;
        drafts.push(draft);
        let mut draft = calibration.clone();
        draft.lenses[1].correction = f32::NAN;
        drafts.push(draft);
        let mut draft = calibration.clone();
        draft.lenses.pop();
        drafts.push(draft);
        for draft in drafts {
            assert!(matches!(
                core.update_calibration(draft),
                Err(StitchCoreError::Calibration(_))
            ));
            assert_eq!(serde_json::to_value(core.calibration()).unwrap(), accepted);
            assert_eq!(core.prepare_coverage().unwrap(), coverage);
            assert_eq!(render(&mut core), pixels);
            assert_eq!(core.last_detections.len(), 1);
        }
        let mut resized = calibration.clone();
        resized.lenses[0].width *= 2;
        let mono = Calibration::new(
            vec![Lens::flat(WIDTH, HEIGHT)],
            crate::projection::Cylinder::default(),
            calibration.framing,
        );
        for draft in [resized, mono] {
            draft.validate().unwrap();
            assert!(matches!(
                core.update_calibration(draft),
                Err(StitchCoreError::CalibrationRequiresRebuild(_))
            ));
            assert_eq!(serde_json::to_value(core.calibration()).unwrap(), accepted);
            assert_eq!(render(&mut core), pixels);
        }
    }

    fn accepted_matches_fresh(make: impl Fn(Calibration) -> StitchCore, calibration: Calibration) {
        let mut core = make(calibration);
        // Exercise repeated edits, including correction and projection-specific geometry.
        for step in 0..4 {
            let mut draft = core.calibration().clone();
            match step {
                0 => {
                    draft.framing.tilt = 0.21;
                    draft.framing.roll = -0.08;
                }
                1 => {
                    draft.lenses[0].fx *= 1.1;
                    draft.lenses[0].cx += 3.0;
                }
                2 => {
                    for lens in &mut draft.lenses {
                        lens.correction = 0.4;
                    }
                }
                _ => match &mut draft.projection {
                    Projection::CameraRig(rig) => {
                        rig.cameras[0].rotation[1] -= 0.04;
                        rig.blend_width_rad = 0.1;
                        draft.framing.yaw = 0.05;
                    }
                    Projection::Panini(p) => p.d = 0.8,
                    Projection::Equirectangular(e) => {
                        e.lon_min = -1.2;
                        e.lon_max = 1.2;
                    }
                    Projection::Cylinder(c) => {
                        *c = crate::projection::Cylinder::symmetric_deg(240.0, 90.0);
                    }
                },
            }
            let mut fresh = make(draft.clone());
            core.last_detections.push(detection());
            if step % 2 == 0 {
                core.edit_calibration(|cal| *cal = draft).unwrap();
            } else {
                core.update_calibration(draft).unwrap();
            }
            assert!(core.last_detections.is_empty());
            assert_eq!(
                serde_json::to_value(core.calibration()).unwrap(),
                serde_json::to_value(fresh.calibration()).unwrap()
            );
            assert_eq!(
                core.prepare_coverage().unwrap(),
                fresh.prepare_coverage().unwrap()
            );
            for yaw in [-3.0, 0.0, 3.0] {
                let pose = crate::geometry::WorldPose {
                    yaw,
                    pitch: 1.0,
                    fov_degrees: 60.0,
                };
                let requested = core.calibration().world_to_render_pose(pose);
                let actual = core.constrain_render_pose(requested, requested).unwrap();
                let expected = fresh.constrain_render_pose(requested, requested).unwrap();
                assert_eq!((actual.yaw, actual.pitch), (expected.yaw, expected.pitch));
            }
            assert_eq!(render(&mut core), render(&mut fresh));
        }
    }

    #[test]
    fn cpu_rejected_edits_preserve_document_coverage_detections_and_render() {
        rejection_preserves_state(cpu);
    }

    #[test]
    fn rejected_closure_runs_once_without_publishing_its_draft() {
        let mut core = cpu(calib(WIDTH, HEIGHT));
        let accepted = core.calibration().clone();
        let pixels = render(&mut core);
        core.last_detections.push(detection());
        let mut calls = 0;
        assert!(
            core.edit_calibration(|cal| {
                calls += 1;
                cal.lenses[0].fx = 0.0;
            })
            .is_err()
        );
        assert_eq!(calls, 1);
        assert_eq!(core.calibration(), &accepted);
        assert_eq!(render(&mut core), pixels);
        assert_eq!(core.last_detections.len(), 1);
    }

    fn blend_edits_preserve_tracking(make: impl Fn(Calibration) -> StitchCore) {
        let mut cached_coverage: Option<Controller> = None;
        for slot in 0..3 {
            let mut core = make(calib(WIDTH, HEIGHT));
            let resets = Arc::new(AtomicUsize::new(0));
            match slot {
                0 => core.set_ball_tracker(Box::new(CountingControl(resets.clone()))),
                1 => core.set_player_tracker(Box::new(CountingControl(resets.clone()))),
                _ => core.set_panner(Box::new(CountingControl(resets.clone()))),
            }
            seed_tracking_state(&mut core);
            if let Some(prepared) = &cached_coverage {
                core.coverage_motion = Some(prepared.clone_reset());
            }
            let coverage = core.prepare_coverage().unwrap();
            if cached_coverage.is_none() {
                cached_coverage = core.coverage_motion.as_ref().map(Controller::clone_reset);
            }
            let initial_pixels = render(&mut core);
            let mut changed_pixels = false;
            core.edit_calibration(|_| {}).unwrap();
            for blend_width in [0.0, 0.15, 0.5] {
                core.edit_calibration(|cal| {
                    cal.projection.camera_rig_mut().unwrap().blend_width_rad = blend_width;
                })
                .unwrap();
                assert_eq!(resets.load(Ordering::Relaxed), 0);
                assert_tracking_state_preserved(&core);
                assert_eq!(core.prepare_coverage().unwrap(), coverage);
                assert_eq!(core.ball_tracker.is_some(), slot == 0);
                assert_eq!(core.player_tracker.is_some(), slot == 1);
                assert_eq!(core.panner.is_some(), slot == 2);
                let mut fresh = make(core.calibration().clone());
                let pixels = render(&mut core);
                changed_pixels |= pixels != initial_pixels;
                assert_eq!(pixels, render(&mut fresh));
            }
            assert!(changed_pixels, "fixture must exercise the blend seam");
        }
    }

    #[test]
    fn cpu_blend_edits_preserve_tracking_and_match_fresh_render() {
        blend_edits_preserve_tracking(cpu);
    }

    #[test]
    fn cpu_live_edits_match_fresh_engines() {
        accepted_matches_fresh(cpu, calib(WIDTH, HEIGHT));
        for camera in 0..2 {
            let mut mixed = calib(WIDTH, HEIGHT);
            mixed.lenses[camera] = mixed.lenses[camera].rescaled(WIDTH, HEIGHT * 2).unwrap();
            accepted_matches_fresh(cpu, mixed);
        }
        accepted_matches_fresh(
            cpu,
            Calibration::new(
                vec![Lens::flat(WIDTH, HEIGHT)],
                crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
                calib(WIDTH, HEIGHT).framing,
            ),
        );
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn gpu_live_edits_are_atomic_and_match_fresh_engines() {
        use crate::render::renderer::InputFormat;
        use crate::stitch::{GpuExecutor, GpuExecutorConfig};
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let make = |calibration: Calibration| {
            let executor = GpuExecutor::new(
                gpu.clone(),
                GpuExecutorConfig {
                    viewport_size: ViewportSize {
                        width: WIDTH,
                        height: HEIGHT,
                    },
                    ..{
                        let source_sizes =
                            vec![(WIDTH, HEIGHT); calibration.projection.camera_count()];
                        GpuExecutorConfig::new(calibration, source_sizes, InputFormat::Nv12)
                    }
                },
            )
            .unwrap();
            StitchCore::new(Executor::Gpu(Box::new(executor))).unwrap()
        };
        rejection_preserves_state(make);
        accepted_matches_fresh(make, calib(WIDTH, HEIGHT));
        for camera in 0..2 {
            let mut mixed = calib(WIDTH, HEIGHT);
            mixed.lenses[camera] = mixed.lenses[camera].rescaled(WIDTH, HEIGHT * 2).unwrap();
            accepted_matches_fresh(make, mixed);
        }
        accepted_matches_fresh(
            make,
            Calibration::new(
                vec![Lens::flat(WIDTH, HEIGHT)],
                crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
                crate::calibration::Framing {
                    yaw: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                },
            ),
        );
        blend_edits_preserve_tracking(make);
        let mut core = make(calib(WIDTH, HEIGHT));
        core.prepare_coverage().unwrap();
        let (ball, player, panner, filter) = attach_counting_controls(&mut core);
        seed_tracking_state(&mut core);
        core.edit_calibration(|cal| cal.framing.tilt = 0.15)
            .unwrap();
        assert_eq!(reset_counts(&[&ball, &player, &panner, &filter]), [1; 4]);
        assert_tracking_state_cleared(&core);
        let mut fresh = make(core.calibration().clone());
        assert_eq!(render(&mut core), render(&mut fresh));
    }

    struct CountingControl(Arc<AtomicUsize>);

    impl Tracker for CountingControl {
        fn update(
            &mut self,
            _: &[MappedDetection],
            _: &[crate::geometry::CameraIndex],
            _: f64,
        ) -> Vec<TrackedEntity> {
            vec![]
        }
        fn reset(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
        fn class_id(&self) -> u16 {
            0
        }
    }

    impl Panner for CountingControl {
        fn decide(&mut self, _: &WorldState, _: &PanContext<'_>) -> WorldPose {
            WorldPose::default()
        }
        fn reset(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl DetectionFilter for CountingControl {
        fn retain(
            &mut self,
            _: &Calibration,
            _: &mut Vec<crate::detect::detector::Detection>,
        ) -> Result<(), crate::calibration::CalibrationError> {
            Ok(())
        }
        fn reset(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn non_default_world_pose() -> WorldPose {
        WorldPose {
            yaw: 0.4,
            pitch: -0.1,
            fov_degrees: 38.0,
        }
    }

    fn attach_counting_controls(
        core: &mut StitchCore,
    ) -> (
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
    ) {
        let ball = Arc::new(AtomicUsize::new(0));
        let player = Arc::new(AtomicUsize::new(0));
        let panner = Arc::new(AtomicUsize::new(0));
        let filter = Arc::new(AtomicUsize::new(0));
        core.set_ball_tracker(Box::new(CountingControl(ball.clone())));
        core.set_player_tracker(Box::new(CountingControl(player.clone())));
        core.set_panner(Box::new(CountingControl(panner.clone())));
        core.set_detection_filter(Some(Box::new(CountingControl(filter.clone()))));
        (ball, player, panner, filter)
    }

    fn reset_counts<const N: usize>(counters: &[&Arc<AtomicUsize>; N]) -> [usize; N] {
        counters.map(|c| c.load(Ordering::Relaxed))
    }

    fn seed_tracking_state(core: &mut StitchCore) {
        core.last_detections.clear();
        core.last_detections.push(detection());
        core.fresh_cameras = vec![0];
        core.detected_capture_times = vec![Some(100); core.camera_count()];
        core.requested_world_pose = non_default_world_pose();
    }

    fn assert_tracking_state_preserved(core: &StitchCore) {
        assert_eq!(core.last_detections.len(), 1);
        assert_eq!(core.fresh_cameras, [0]);
        assert_eq!(
            core.detected_capture_times,
            vec![Some(100); core.camera_count()]
        );
        assert_eq!(core.requested_world_pose, non_default_world_pose());
    }

    fn assert_tracking_state_cleared(core: &StitchCore) {
        assert!(core.last_detections.is_empty());
        assert!(core.fresh_cameras.is_empty());
        assert!(core.detected_capture_times.is_empty());
        assert_eq!(core.requested_world_pose, WorldPose::default());
    }

    fn archived_snapshot(cal: &Calibration) -> crate::calibration::ArchivedCalibration {
        crate::calibration::ArchivedCalibration {
            archived_at: "2026-01-01T00:00:00Z".into(),
            metadata: cal.metadata.clone(),
            schema_version: cal.schema_version,
            lenses: cal.lenses.clone(),
            projection: cal.projection.clone(),
            framing: cal.framing,
            sync_offset: cal.sync_offset,
            sync_drift_ppm: cal.sync_drift_ppm,
            field_roi: cal.field_roi.clone(),
        }
    }

    #[test]
    fn geometry_edits_reset_attached_camera_control_and_clear_detections() {
        let mut core = cpu(calib(WIDTH, HEIGHT));
        core.prepare_coverage().unwrap();
        let (ball, player, panner, filter) = attach_counting_controls(&mut core);
        let edits: [fn(&mut Calibration); 7] = [
            |cal| cal.framing.tilt = 0.2,
            |cal| cal.lenses[0].fx += 1.0,
            |cal| cal.lenses[0].correction = 0.5,
            |cal| cal.projection.camera_rig_mut().unwrap().cameras[0].rotation[1] = -0.7,
            |cal| cal.sync_offset = 1,
            |cal| cal.sync_drift_ppm = -37.7,
            |cal| {
                cal.field_roi = Some(crate::calibration::FieldRoi {
                    corners: [[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]].map(|position| {
                        crate::projection::SourcePoint {
                            camera: 0,
                            position,
                        }
                    }),
                })
            },
        ];
        for (i, edit) in edits.into_iter().enumerate() {
            seed_tracking_state(&mut core);
            core.edit_calibration(|cal| {
                cal.projection.camera_rig_mut().unwrap().blend_width_rad = 0.2;
                edit(cal);
            })
            .unwrap();
            let expected = i + 1;
            assert_eq!(
                reset_counts(&[&ball, &player, &panner, &filter]),
                [expected; 4]
            );
            assert_tracking_state_cleared(&core);
            let mut fresh = cpu(core.calibration().clone());
            assert_eq!(
                core.prepare_coverage().unwrap(),
                fresh.prepare_coverage().unwrap()
            );
            assert_eq!(render(&mut core), render(&mut fresh));
        }
    }

    #[test]
    fn blend_edits_with_detection_filter_reset_tracking_while_metadata_preserves_it() {
        let mut core = cpu(calib(WIDTH, HEIGHT));
        let motion_req = WorldPose::default();
        core.advance_pose(motion_req, 0, 1.0 / 30.0).unwrap();
        let (ball, player, panner, filter) = attach_counting_controls(&mut core);
        seed_tracking_state(&mut core);

        // Provenance-only updates (metadata and archive) preserve active coverage motion
        // and tracking even with a detection filter attached.
        core.edit_calibration(|cal| {
            cal.metadata = Some(crate::calibration::CalibrationMetadata {
                saved_at: "2026-05-01T00:00:00Z".into(),
                software_version: "0.5.4".into(),
                lens_profile_id: Some("profile-1".into()),
                source_footage: vec!["left.mp4".into(), "right.mp4".into()],
            });
        })
        .unwrap();
        assert_eq!(reset_counts(&[&ball, &player, &panner, &filter]), [0; 4]);
        assert_tracking_state_preserved(&core);
        assert!(core.advance_pose(motion_req, 10, 1.0 / 30.0).is_err());

        let snapshot = archived_snapshot(core.calibration());
        core.edit_calibration(|cal| cal.archive.push(snapshot))
            .unwrap();
        assert_eq!(reset_counts(&[&ball, &player, &panner, &filter]), [0; 4]);
        assert_tracking_state_preserved(&core);
        assert!(core.advance_pose(motion_req, 10, 1.0 / 30.0).is_err());
        assert!(core.advance_pose(motion_req, 1, 1.0 / 30.0).is_ok());

        // Blend and seam edits invalidate tracking when a detection filter is attached.
        core.edit_calibration(|c| c.projection.camera_rig_mut().unwrap().blend_width_rad += 0.1)
            .unwrap();
        assert_eq!(reset_counts(&[&ball, &player, &panner, &filter]), [1; 4]);
        assert_tracking_state_cleared(&core);
        // Rebuilt coverage motion accepts a new presentation stream index.
        assert!(core.advance_pose(motion_req, 10, 1.0 / 30.0).is_ok());

        seed_tracking_state(&mut core);
        core.edit_calibration(|c| {
            c.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad += 0.1;
        })
        .unwrap();
        assert_eq!(reset_counts(&[&ball, &player, &panner, &filter]), [2; 4]);
        assert_tracking_state_cleared(&core);

        // Without a detection filter, blend and seam edits preserve active coverage motion
        // and tracking without resetting controls.
        core.set_detection_filter(None);
        core.advance_pose(motion_req, 20, 1.0 / 30.0).unwrap();
        seed_tracking_state(&mut core);
        let before = render(&mut core);
        core.edit_calibration(|c| {
            let rig = c.projection.camera_rig_mut().unwrap();
            rig.blend_width_rad += 0.1;
            rig.cameras[0].seam_bias_rad = 0.15;
        })
        .unwrap();
        assert_eq!(core.calibration().projection.seam_offset(), 0.15);
        assert_eq!(reset_counts(&[&ball, &player, &panner, &filter]), [2; 4]);
        assert_tracking_state_preserved(&core);
        assert!(core.advance_pose(motion_req, 30, 1.0 / 30.0).is_err());
        assert!(core.advance_pose(motion_req, 21, 1.0 / 30.0).is_ok());
        assert_ne!(render(&mut core), before);
    }

    #[test]
    fn cylinder_hotswap_resets_tracking_and_failed_updates_remain_transactional() {
        let make_cylinder = || {
            let cal = Calibration::new(
                vec![Lens::flat(WIDTH, HEIGHT)],
                crate::projection::Cylinder::default(),
                calib(WIDTH, HEIGHT).framing,
            );
            let executor = CpuExecutor::new(
                cal,
                ViewportSize {
                    width: 320,
                    height: 90,
                },
                vec![(WIDTH, HEIGHT)],
                false,
            )
            .unwrap();
            StitchCore::new(Executor::Cpu(Box::new(executor))).unwrap()
        };

        for prepared in [true, false] {
            let mut core = make_cylinder();
            if prepared {
                core.prepare_coverage().unwrap();
            }
            let (ball, player, panner, filter) = attach_counting_controls(&mut core);
            seed_tracking_state(&mut core);

            let accepted = core.calibration().clone();
            core.update_calibration(accepted).unwrap();
            assert_eq!(reset_counts(&[&ball, &player, &panner, &filter]), [0; 4]);
            assert_tracking_state_preserved(&core);

            core.edit_calibration(|cal| {
                let Projection::Cylinder(cylinder) = &mut cal.projection else {
                    unreachable!()
                };
                *cylinder = crate::projection::Cylinder::symmetric_deg(240.0, 90.0);
            })
            .unwrap();
            assert_eq!(reset_counts(&[&ball, &player, &panner, &filter]), [1; 4]);
            assert_tracking_state_cleared(&core);

            // Coverage preflight failure on a valid document must leave tracking state intact,
            // whether coverage was already prepared or invalidated by an earlier preview edit.
            if !prepared {
                let mut preview = core.calibration().clone();
                preview.framing.yaw += 0.05;
                core.update_calibration_preview(preview).unwrap();
                assert_eq!(core.coverage_max_fov_degrees(), None);
            }
            let expected_resets = if prepared { 1 } else { 2 };
            seed_tracking_state(&mut core);
            let before_failure = core.calibration().clone();
            let cap_before = core.coverage_max_fov_degrees();
            assert!(matches!(
                core.edit_calibration(|cal| {
                    let Projection::Cylinder(cylinder) = &mut cal.projection else {
                        unreachable!()
                    };
                    *cylinder = crate::projection::Cylinder::symmetric_deg(3.0, 20.0);
                }),
                Err(StitchCoreError::Config(_))
            ));
            assert_eq!(core.calibration(), &before_failure);
            assert_eq!(core.coverage_max_fov_degrees(), cap_before);
            assert_eq!(
                reset_counts(&[&ball, &player, &panner, &filter]),
                [expected_resets; 4]
            );
            assert_tracking_state_preserved(&core);

            // Structural layout change still requires reconstruction without resetting controls.
            let rig_cal = calib(WIDTH, HEIGHT);
            rig_cal.validate().unwrap();
            assert!(matches!(
                core.update_calibration(rig_cal),
                Err(StitchCoreError::CalibrationRequiresRebuild(_))
            ));
            assert_eq!(core.calibration(), &before_failure);
            assert_eq!(
                reset_counts(&[&ball, &player, &panner, &filter]),
                [expected_resets; 4]
            );
            assert_tracking_state_preserved(&core);
        }

        // With constrained look disabled and no prepared controller, strict update does not
        // require perspective coverage.
        let mut unconstrained = make_cylinder();
        unconstrained.set_constrained_look(false);
        let (ball, player, panner, filter) = attach_counting_controls(&mut unconstrained);
        seed_tracking_state(&mut unconstrained);
        unconstrained
            .edit_calibration(|cal| {
                let Projection::Cylinder(cylinder) = &mut cal.projection else {
                    unreachable!()
                };
                *cylinder = crate::projection::Cylinder::symmetric_deg(3.0, 20.0);
            })
            .unwrap();
        assert_eq!(reset_counts(&[&ball, &player, &panner, &filter]), [1; 4]);
        assert_tracking_state_cleared(&unconstrained);
        assert_eq!(unconstrained.coverage_max_fov_degrees(), None);
    }
}
