//! Headless checks for calibration editor acceptance and rollback.

use super::*;
use reco_core::calibration::{Framing, Lens};
use reco_core::projection::CameraRig;
use slint::Model;
use slint::platform::software_renderer::{MinimalSoftwareWindow, RepaintBufferType};

fn chained(paths: Vec<PathBuf>) -> reco_io::FileInput {
    reco_io::FileInput::from_segments(paths).unwrap()
}

#[test]
fn preview_rest_and_reset_keep_the_world_direction_on_tilted_rigs() {
    use reco_core::Session;
    use reco_core::render::viewport::ViewportSize;
    use reco_core::stitch::{CpuExecutor, Executor};

    for (tilt, roll) in [(0.0, 0.0), (0.2, 0.0), (0.12, -0.09)] {
        let mut cal = calibration();
        cal.framing.tilt = tilt;
        cal.framing.roll = roll;
        let executor = {
            let source_sizes = vec![(64, 36); cal.projection.camera_count()];
            CpuExecutor::new(
                cal,
                ViewportSize {
                    width: 64,
                    height: 36,
                },
                source_sizes,
                false,
            )
        }
        .unwrap();
        let mut session = Session::with_executor(Executor::Cpu(Box::new(executor)));
        session.set_constrained_look(false);
        let expected = session
            .calibration()
            .world_to_render_pose(reco_core::geometry::WorldPose::default());
        let mut pose = preview_pose_control(Some(&session));
        assert_eq!(pose.current_pose(), expected);
        pose.apply_drag(100.0, -30.0, 360.0);
        pose.resolve(&mut session, None).unwrap();
        assert_ne!(pose.current_pose(), expected);
        pose.apply_intent(ControlIntent::Reset);
        pose.resolve(&mut session, None).unwrap();
        assert_eq!(pose.current_pose(), expected);
    }
}

#[test]
fn drag_scale_uses_the_contained_image_not_the_letterbox() {
    assert_eq!(displayed_image_height(600.0, 900.0, (1920, 1080)), 337.5);
    assert_eq!(displayed_image_height(900.0, 600.0, (1080, 1920)), 600.0);
    assert_eq!(displayed_image_height(640.0, 360.0, (1920, 1080)), 360.0);
    let mut fitted = preview_pose_control(None);
    let mut letterboxed = fitted.clone();
    fitted.apply_drag(40.0, 20.0, 337.5);
    letterboxed.apply_drag(
        40.0,
        20.0,
        displayed_image_height(600.0, 900.0, (1920, 1080)),
    );
    assert_eq!(fitted.target_pose(), letterboxed.target_pose());
}

struct HeadlessPlatform;

#[test]
fn reviewable_calibration_does_not_replace_or_save_the_current_document() {
    let _ = slint::platform::set_platform(Box::new(HeadlessPlatform));
    reco_io::init();
    let app = RecoApp::new().unwrap();
    let mut state = AppState::new(Default::default());
    let accepted = calibration();
    state.calibration = Some(accepted.clone());
    state.calibration_path = Some("accepted.json".into());
    let mut candidate = accepted.clone();
    candidate.framing.roll = 0.2;
    let diagnostics = reco_calibrate::ReviewDiagnostics {
        passing_pairs: 1,
        total_pairs: 3,
        failing_gates: vec![
            reco_calibrate::ReviewGate::MajorityNotPassing {
                passing_pairs: 1,
                total_pairs: 3,
            },
            reco_calibrate::ReviewGate::InsufficientMatches {
                pair: 2,
                matches: 19,
                min_matches: 20,
            },
            reco_calibrate::ReviewGate::InsufficientMatches {
                pair: 3,
                matches: 18,
                min_matches: 20,
            },
        ],
    };
    let reason = diagnostics.format_reason();
    let overlap_checks = vec![
        reco_calibrate::OverlapCheck {
            matches: 24,
            bands: [8, 8, 8],
            median_pixels: Some(0.40),
            p95_pixels: Some(0.90),
        },
        reco_calibrate::OverlapCheck {
            matches: 19,
            bands: [6, 7, 6],
            median_pixels: Some(0.25),
            p95_pixels: Some(0.55),
        },
        reco_calibrate::OverlapCheck {
            matches: 18,
            bands: [6, 6, 6],
            median_pixels: Some(0.30),
            p95_pixels: Some(0.60),
        },
    ];
    handle_calibration_result(
        Ok(CalibrationOutput {
            calibration: candidate,
            assessment: reco_calibrate::CalibrationAssessment::NeedsReview {
                reason: reason.clone(),
                diagnostics,
            },
            overlap_checks,
            total_matches: 50,
            left_lens_profile: None,
            right_lens_profile: None,
        }),
        &mut state,
        &app.as_weak(),
        false,
    );
    assert_eq!(state.calibration.as_ref(), Some(&accepted));
    assert_eq!(
        state.calibration_path.as_deref(),
        Some(std::path::Path::new("accepted.json"))
    );
    assert!(state.bridge.is_none());
    assert!(app.get_calibration_needs_review());
    let review_summary = app.get_calibration_review_summary();
    assert!(
        review_summary.contains("1 of 3 verification pairs passed")
            && review_summary.contains("pair 2 had 19 matches (20 required)")
            && review_summary.contains("pair 3 had 18 matches (20 required)")
            && review_summary.contains("#1 24m (med 0.40, p95 0.90 px)")
            && review_summary.contains("#2 19m (med 0.25, p95 0.55 px)"),
        "unexpected review summary: {review_summary}"
    );
    assert!(
        app.get_status_text().contains(&reason),
        "status text should carry the failing gate reason: {}",
        app.get_status_text()
    );
    let toast = app.get_toasts().row_data(0).expect("review warning toast");
    assert_eq!(toast.title, "Calibration needs review");
    assert_eq!(toast.body, review_summary);
    let (_, snapshot) = state.review_calibration.as_ref().unwrap();
    assert!(snapshot.matches(&state));
    state.calibration.as_mut().unwrap().framing.roll = 0.1;
    assert!(!state.review_calibration.as_ref().unwrap().1.matches(&state));

    // Switching a video input clears the persistent review card immediately so
    // stale diagnostics from a previous video never remain visible.
    state.select_video_input(
        Some(&app),
        true,
        reco_io::FileInput::single(PathBuf::from("other_left.mp4")),
        "other_left.mp4".into(),
    );
    assert!(!app.get_calibration_needs_review());
    assert_eq!(app.get_calibration_review_summary(), "");
    assert!(state.review_calibration.is_none());

    // Re-trigger NeedsReview, then clear the right video and verify it also clears the card.
    handle_calibration_result(
        Ok(CalibrationOutput {
            calibration: calibration(),
            assessment: reco_calibrate::CalibrationAssessment::NeedsReview {
                reason: reason.clone(),
                diagnostics: reco_calibrate::ReviewDiagnostics {
                    passing_pairs: 1,
                    total_pairs: 3,
                    failing_gates: vec![reco_calibrate::ReviewGate::MajorityNotPassing {
                        passing_pairs: 1,
                        total_pairs: 3,
                    }],
                },
            },
            overlap_checks: Vec::new(),
            total_matches: 10,
            left_lens_profile: None,
            right_lens_profile: None,
        }),
        &mut state,
        &app.as_weak(),
        false,
    );
    assert!(app.get_calibration_needs_review());
    assert!(!app.get_calibration_review_summary().is_empty());
    state.clear_video_input(Some(&app), false);
    assert!(!app.get_calibration_needs_review());
    assert_eq!(app.get_calibration_review_summary(), "");
    assert!(state.review_calibration.is_none());

    // Re-trigger NeedsReview and verify loading a valid calibration file clears it too.
    handle_calibration_result(
        Ok(CalibrationOutput {
            calibration: calibration(),
            assessment: reco_calibrate::CalibrationAssessment::NeedsReview {
                reason,
                diagnostics: reco_calibrate::ReviewDiagnostics {
                    passing_pairs: 1,
                    total_pairs: 3,
                    failing_gates: vec![reco_calibrate::ReviewGate::MajorityNotPassing {
                        passing_pairs: 1,
                        total_pairs: 3,
                    }],
                },
            },
            overlap_checks: Vec::new(),
            total_matches: 10,
            left_lens_profile: None,
            right_lens_profile: None,
        }),
        &mut state,
        &app.as_weak(),
        false,
    );
    assert!(app.get_calibration_needs_review());
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("loaded.json");
    accepted.to_file(&cal_path).unwrap();
    let state_rc = Rc::new(RefCell::new(state));
    let _ = load_calibration_and_update(&state_rc, &app.as_weak(), cal_path);
    assert!(!app.get_calibration_needs_review());
    assert_eq!(app.get_calibration_review_summary(), "");
    assert!(state_rc.borrow().review_calibration.is_none());
}

impl slint::platform::Platform for HeadlessPlatform {
    fn create_window_adapter(
        &self,
    ) -> Result<Rc<dyn slint::platform::WindowAdapter>, slint::PlatformError> {
        Ok(MinimalSoftwareWindow::new(RepaintBufferType::ReusedBuffer))
    }
}

fn calibration() -> Calibration {
    Calibration::new(
        vec![Lens::fisheye(64, 36, 32.0, 32.0, 32.0, 18.0, [0.0; 4]); 2],
        {
            let mut r = CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05);
            r.cameras[0].seam_bias_rad = 0.0;
            r
        },
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    )
}

#[test]
fn rejected_document_load_preserves_accepted_state_and_pending_calibration() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let mut state = AppState::new(Default::default());
    let accepted = calibration();
    state.calibration = Some(accepted.clone());
    state.cal_baseline = Some(accepted.clone());
    state.calibration_path = Some("accepted.json".into());
    let (_sender, interrupted) = pending_calibration(&mut state);
    app.set_calibration_path("accepted.json".into());
    app.set_files_loaded(true);
    app.set_cal_dirty(true);
    app.set_lens_dirty(true);
    app.set_current_frame(42);
    let state = Rc::new(RefCell::new(state));
    let path =
        std::env::temp_dir().join(format!("reco-invalid-document-{}.json", std::process::id()));
    for contents in ["not json".to_string(), {
        let mut invalid = accepted.clone();
        invalid.lenses[0].fx = 0.0;
        serde_json::to_string(&invalid).unwrap()
    }] {
        std::fs::write(&path, contents).unwrap();
        assert!(!load_calibration_and_update(
            &state,
            &app.as_weak(),
            path.clone()
        ));
        assert_eq!(state.borrow().calibration.as_ref(), Some(&accepted));
        assert_eq!(state.borrow().cal_baseline.as_ref(), Some(&accepted));
        assert_eq!(
            state.borrow().calibration_path.as_deref(),
            Some(std::path::Path::new("accepted.json"))
        );
        assert!(!interrupted.load(Ordering::Relaxed));
        assert!(app.get_files_loaded());
        assert!(app.get_cal_dirty());
        assert!(app.get_lens_dirty());
        assert_eq!(app.get_current_frame(), 42);
        assert_eq!(app.get_calibration_path().as_str(), "accepted.json");
        assert!(
            state
                .borrow()
                .user_settings
                .recent_calibration
                .entries()
                .is_empty()
        );
    }
    std::fs::remove_file(&path).unwrap();
    assert!(!load_calibration_and_update(&state, &app.as_weak(), path));
    assert_eq!(
        app.get_toasts().row_data(0).unwrap().title,
        "Calibration unchanged"
    );
}

#[test]
fn valid_document_loads_before_its_inputs_and_cancels_superseded_work() {
    let mut state = AppState::new(Default::default());
    state.calibration = Some(calibration());
    let (_sender, interrupted) = pending_calibration(&mut state);
    let mut replacement = calibration();
    replacement.framing.roll = 0.2;
    let path =
        std::env::temp_dir().join(format!("reco-pending-document-{}.json", std::process::id()));
    replacement.to_file(&path).unwrap();
    assert!(!state.load_calibration(path.clone()).unwrap());
    assert_eq!(state.calibration.as_ref(), Some(&replacement));
    assert_eq!(state.cal_baseline.as_ref(), Some(&replacement));
    assert_eq!(state.calibration_path.as_ref(), Some(&path));
    assert!(interrupted.load(Ordering::Relaxed));
    assert!(state.bridge.is_none());
    assert!(!state.try_init().unwrap());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn inputs_follow_calibration_without_duplicating_mono_frames() {
    let mut state = AppState::new(crate::settings::GuiSettings::default());
    let mono = Calibration::new(
        vec![Lens::flat(64, 36)],
        reco_core::projection::Cylinder::default(),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    assert!(state.selected_inputs(&mono).is_none());
    let left = chained(vec![
        PathBuf::from("first.mp4"),
        PathBuf::from("second.mp4"),
    ]);
    state.left_input = Some(left);
    let inputs = state.selected_inputs(&mono).unwrap();
    assert_eq!(inputs.len(), 1);
    assert_eq!(inputs[0].len(), 2);
    assert!(state.selected_inputs(&calibration()).is_none());
    state.right_input = Some(reco_io::FileInput::single(PathBuf::from("right.mp4")));
    assert_eq!(state.selected_inputs(&calibration()).unwrap().len(), 2);
    assert_eq!(state.selected_inputs(&mono).unwrap().len(), 1);
}

#[test]
fn region_apply_is_unsaved_even_without_a_writable_path() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let roi = reco_core::calibration::FieldCorners::new(
        [[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]].map(|position| {
            reco_core::projection::RigPoint::Source(reco_core::projection::SourcePoint {
                camera: 0,
                position,
            })
        }),
    );
    for path in [None, Some(std::env::temp_dir())] {
        let mut state = AppState::new(Default::default());
        state.calibration = Some(calibration());
        state.calibration_path = path;
        app.set_cal_dirty(false);
        assert!(state.edit_calibration(&app, |cal| cal.field_corners = Some(roi.clone())));
        assert_eq!(
            state.calibration.as_ref().unwrap().field_corners,
            Some(roi.clone())
        );
        assert!(app.get_has_roi());
        assert!(
            app.get_cal_dirty(),
            "an unsaved ROI must remain visibly dirty"
        );
        assert!(state.save_calibration().is_err());
        assert!(app.get_cal_dirty());
    }
}

#[test]
fn accepted_calibration_edits_and_resets_remain_unsaved_until_persisted() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let edits: [fn(&mut Calibration); 4] = [
        |cal| cal.framing.roll = 0.1,
        |cal| cal.lenses[0].fx *= 1.1,
        |cal| cal.sync_offset_us = 33_333,
        |cal| cal.projection.camera_rig_mut().unwrap().blend_width_rad = 0.1,
    ];
    for edit in edits {
        let mut state = AppState::new(Default::default());
        state.calibration = Some(calibration());
        app.set_cal_dirty(false);
        assert!(state.edit_calibration(&app, edit));
        assert!(
            app.get_cal_dirty(),
            "every accepted document edit must be unsaved"
        );
        app.set_cal_dirty(false);
        let baseline = calibration();
        assert!(state.edit_calibration(&app, |cal| *cal = baseline));
        assert!(
            app.get_cal_dirty(),
            "resetting values must not pretend to save them"
        );
    }

    // Decimal millisecond sync offset string round-trips losslessly without Slint f32 truncation.
    let mut state = AppState::new(Default::default());
    state.calibration = Some(calibration());
    for (raw, expected_us, expected_fmt) in [
        ("0", 0_i64, "0"),
        ("-16.667", -16_667, "-16.667"),
        ("123456.789", 123_456_789, "123456.789"),
        ("-500.5", -500_500, "-500.5"),
        ("3600000", 3_600_000_000, "3600000"),
    ] {
        assert!(state.set_sync_offset_ms(&app, raw), "raw={raw}");
        assert_eq!(
            state.calibration.as_ref().unwrap().sync_offset_us,
            expected_us
        );
        assert_eq!(app.get_sync_offset_ms().as_str(), expected_fmt);
        assert_eq!(
            parse_sync_offset_ms(&format_sync_offset_ms(expected_us)),
            Ok(expected_us)
        );
    }
    for bad in ["", "abc", "NaN", "3600001", "-3600001"] {
        assert!(!state.set_sync_offset_ms(&app, bad), "bad={bad}");
    }
}

#[test]
fn region_changes_persist_only_when_explicitly_saved() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let path = std::env::temp_dir().join(format!("reco-gui-roi-{}.json", uuid::Uuid::new_v4()));
    let mut state = AppState::new(Default::default());
    state.calibration = Some(calibration());
    state.calibration_path = Some(path.clone());
    app.set_lens_dirty(true);
    let roi = reco_core::calibration::FieldCorners::new(
        [[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]].map(|position| {
            reco_core::projection::RigPoint::Source(reco_core::projection::SourcePoint {
                camera: 0,
                position,
            })
        }),
    );
    assert!(state.edit_calibration(&app, |cal| cal.field_corners = Some(roi.clone())));
    assert!(app.get_cal_dirty());
    assert!(app.get_lens_dirty());
    assert!(!path.exists());
    state.save_calibration().unwrap();
    assert_eq!(
        Calibration::from_file(&path).unwrap(),
        state.calibration.clone().unwrap()
    );
    assert!(state.edit_calibration(&app, |cal| cal.field_corners = None));
    assert!(app.get_cal_dirty());
    state.save_calibration().unwrap();
    assert!(!app.get_has_roi());
    assert_eq!(Calibration::from_file(&path).unwrap().field_corners, None);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn save_calibration_writes_metadata_and_archives_prior_runs() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("match.json");

    let mut state = AppState::new(Default::default());
    let mut cal = calibration();
    cal.framing.roll = 0.01;
    state.calibration = Some(cal.clone());
    state.calibration_path = Some(path.clone());
    state.left_input = Some(reco_io::FileInput::single(PathBuf::from(
        "/home/alice/videos/left.mp4",
    )));
    state.right_input = Some(reco_io::FileInput::single(PathBuf::from(
        "/home/alice/videos/right.mp4",
    )));
    state.set_lens_profile_for_side("both", "GoPro HERO10 - Wide - 3840x2160".into());

    let bookmark = PreviewBookmark::capture(&state).expect("bookmark captured");
    let snapshot = calibration_job::CalibrationSnapshot::new(&state);

    // First save writes portable basename metadata, omits empty archive, and keeps identity checks matching.
    state.save_calibration().unwrap();
    assert!(bookmark.matches(&state));
    assert!(snapshot.matches(&state));
    let first = Calibration::from_file(&path).unwrap();
    assert_eq!(state.calibration.as_ref(), Some(&first));
    assert!(first.same_parameters(&cal));
    assert!(first.archive.is_empty());
    let meta = first.metadata.as_ref().expect("metadata written on save");
    assert_eq!(meta.software_version, env!("CARGO_PKG_VERSION"));
    assert_eq!(
        meta.lens_profile_id.as_deref(),
        Some("GoPro HERO10 - Wide - 3840x2160")
    );
    assert_eq!(meta.source_footage, vec!["left.mp4", "right.mp4"]);

    // Picking a profile on only one side preserves the other side.
    state.set_lens_profile_for_side("right", "DJI Action 4 - Wide - 3840x2160".into());
    assert_eq!(
        state.calibration_save_metadata().lens_profile_id.as_deref(),
        Some("left:GoPro HERO10 - Wide - 3840x2160, right:DJI Action 4 - Wide - 3840x2160")
    );

    // Second save with edited parameters archives the first calibration.
    state.calibration.as_mut().unwrap().framing.roll = 0.05;
    state.save_calibration().unwrap();
    let second = Calibration::from_file(&path).unwrap();
    assert_eq!(state.calibration.as_ref(), Some(&second));
    assert_eq!(second.archive.len(), 1);
    assert_eq!(second.archive[0].framing.roll, 0.01);
    assert_eq!(second.archive[0].metadata, first.metadata);

    // Third save with edited parameters appends flatly without nesting archive.
    state.calibration.as_mut().unwrap().framing.roll = 0.09;
    state.save_calibration().unwrap();
    let third = Calibration::from_file(&path).unwrap();
    assert_eq!(state.calibration.as_ref(), Some(&third));
    assert_eq!(third.archive.len(), 2);
    assert_eq!(third.archive[0].framing.roll, 0.01);
    assert_eq!(third.archive[1].framing.roll, 0.05);

    // Re-saving unchanged parameters does not push a duplicate entry.
    state.save_calibration().unwrap();
    let fourth = Calibration::from_file(&path).unwrap();
    assert_eq!(fourth.archive.len(), 2);
}

#[test]
#[ignore = "requires RECO_PLAYBACK_TEST_VIDEO pointing to a video with at least 30 frames"]
fn relative_seek_uses_the_displayed_frame_without_fractional_rounding() {
    let mut state = AppState::new(Default::default());
    let input = reco_io::FileInput::single(std::env::var("RECO_PLAYBACK_TEST_VIDEO").unwrap());
    state
        .playback
        .open(
            &[input],
            None,
            reco_core::calibration::FrameSync::ZERO,
            &state.decoder_cleanup,
        )
        .unwrap();
    state.playback.seek_frame(17).unwrap();
    state.playback.advance_blocking().unwrap();
    let fps = state.playback.fps() as f32;
    for (seconds, expected) in [(0.0, 18), (1.0 / fps, 19), (-1.0 / fps, 18), (-100.0, 1)] {
        state.seek_relative(seconds).unwrap();
        if state.playback.is_seeking() {
            state.playback.advance_blocking().unwrap();
        }
        assert_eq!(state.playback.frame_index(), expected);
    }
    state.seek_relative(100.0).unwrap();
    state.playback.advance_blocking().unwrap();
    assert_eq!(
        state.playback.frame_index(),
        state.playback.total_frames().unwrap()
    );
    state.seek_relative(-100.0).unwrap();
    state.seek_relative(1.0 / fps).unwrap();
    state.seek_relative(1.0 / fps).unwrap();
    assert_eq!(
        state.playback.requested_frame(),
        2,
        "rapid relative input accumulates on the pending target"
    );
    state.playback.advance_blocking().unwrap();
    assert_eq!(state.playback.frame_index(), 3);
}

#[test]
fn clearing_sources_discards_pending_calibration_results() {
    let mut state = AppState::new(Default::default());
    let (sender, interrupted) = pending_calibration(&mut state);
    state.unload_pipeline();
    assert!(interrupted.load(Ordering::Relaxed));
    assert!(
        state.calibration_job.is_some(),
        "retain the worker until it stops"
    );
    assert!(!state.poll_calibration(&slint::Weak::default()));
    sender
        .send(Err(reco_calibrate::video::CalibrateVideosError::NoFrames))
        .unwrap();
    assert!(state.poll_calibration(&slint::Weak::default()));
    assert!(state.calibration_job.is_none());
    assert!(state.calibration.is_none());
}

fn pending_calibration(
    state: &mut AppState,
) -> (std::sync::mpsc::Sender<CalibrationResult>, Arc<AtomicBool>) {
    let (sender, receiver) = std::sync::mpsc::channel();
    let interrupted = Arc::new(AtomicBool::new(false));
    state.calibration_job = Some(calibration_job::PendingCalibration::new(
        state,
        receiver,
        Arc::clone(&interrupted),
    ));
    (sender, interrupted)
}

#[test]
fn calibration_result_requires_the_same_inputs_and_document() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    for change in 0..4 {
        let mut state = AppState::new(Default::default());
        state.calibration = Some(calibration());
        state.calibration_path = Some("first.json".into());
        state.left_input = Some(chained(vec!["first.mp4".into(), "second.mp4".into()]));
        state.right_input = Some(reco_io::FileInput::single("right.mp4"));
        let (sender, _) = pending_calibration(&mut state);
        match change {
            0 => state.left_input = Some(chained(vec!["first.mp4".into(), "new.mp4".into()])),
            1 => state.right_input = None,
            2 => state.calibration_path = Some("second.json".into()),
            _ => state.calibration.as_mut().unwrap().framing.roll = 0.2,
        }
        let current = state.calibration.clone();
        sender
            .send(Ok(CalibrationOutput {
                calibration: calibration(),
                assessment: reco_calibrate::CalibrationAssessment::Confirmed,
                overlap_checks: vec![],
                total_matches: 50,
                left_lens_profile: None,
                right_lens_profile: None,
            }))
            .unwrap();
        app.set_calibrating(true);
        assert!(state.poll_calibration(&app.as_weak()));
        assert!(!app.get_calibrating());
        assert_eq!(state.calibration, current);
        assert!(
            state.bridge.is_none(),
            "stale results must not initialize a renderer"
        );
        assert_eq!(app.get_toasts().row_count(), 0);
    }
}

#[test]
fn recalibration_failure_and_worker_disconnect_preserve_the_current_document() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    for disconnect in [false, true] {
        let mut state = AppState::new(Default::default());
        state.calibration = Some(calibration());
        let (sender, _) = pending_calibration(&mut state);
        if !disconnect {
            sender
                .send(Err(reco_calibrate::video::CalibrateVideosError::NoFrames))
                .unwrap();
        }
        drop(sender);
        app.set_files_loaded(true);
        app.set_calibrating(true);
        assert!(state.poll_calibration(&app.as_weak()));
        assert!(state.calibration_job.is_none());
        assert!(!app.get_calibrating());
        assert!(app.get_files_loaded());
        assert_eq!(state.calibration, Some(calibration()));
        assert!(app.get_toasts().row_count() > 0);
    }
}

#[test]
fn accepted_edits_and_shutdown_cancel_calibration() {
    let mut state = AppState::new(Default::default());
    let (_, interrupted) = pending_calibration(&mut state);
    let mut invalid = calibration();
    invalid.lenses[0].fx = 0.0;
    assert!(state.apply_calibration(invalid).is_err());
    assert!(!interrupted.load(Ordering::Relaxed));
    state.apply_calibration(calibration()).unwrap();
    assert!(interrupted.load(Ordering::Relaxed));
    assert!(state.calibration_job.is_some());
    drop(state);
    let mut state = AppState::new(Default::default());
    let (_, interrupted) = pending_calibration(&mut state);
    drop(state);
    assert!(interrupted.load(Ordering::Relaxed));
}

#[test]
fn explicit_calibration_cancellation_keeps_the_current_preview() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let mut state = AppState::new(Default::default());
    state.calibration = Some(calibration());
    let (sender, _) = pending_calibration(&mut state);
    app.set_files_loaded(true);
    app.set_calibrating(true);
    state.cancel_calibration();
    assert!(!state.poll_calibration(&app.as_weak()));
    assert!(app.get_calibrating());
    assert_eq!(app.get_calibration_step(), "Stopping…");
    sender
        .send(Err(reco_calibrate::video::CalibrateVideosError::Cancelled))
        .unwrap();
    assert!(state.poll_calibration(&app.as_weak()));
    assert!(!app.get_calibrating());
    assert!(app.get_files_loaded());
    assert_eq!(state.calibration, Some(calibration()));
    assert_eq!(app.get_status_text(), "Calibration cancelled");
    assert_eq!(app.get_toasts().row_count(), 0);
}

#[test]
fn export_bookmark_matches_the_document_and_every_source_segment() {
    let mut state = AppState::new(Default::default());
    state.calibration = Some(calibration());
    state.left_input = Some(chained(vec!["left-1.mp4".into(), "left-2.mp4".into()]));
    state.right_input = Some(reco_io::FileInput::single("right.mp4"));
    let bookmark = PreviewBookmark::capture(&state).unwrap();
    assert!(bookmark.matches(&state));
    state.calibration.as_mut().unwrap().framing.roll = 0.1;
    assert!(!bookmark.matches(&state));
    state.calibration = Some(calibration());
    state.left_input = Some(chained(vec!["left-1.mp4".into(), "different.mp4".into()]));
    assert!(!bookmark.matches(&state));
    state.suspend_preview_for_export();
    assert!(state.export_preview.is_some());
    state.unload_pipeline();
    state.restore_preview_after_export().unwrap();
    assert!(state.bridge.is_none());
    assert_eq!(state.playback.state(), PlayState::Empty);
}

fn decoded_gpu_state() -> AppState {
    let mut state = AppState::new(Default::default());
    state.shared_gpu = Some(GpuContext::new_blocking().unwrap());
    let input = reco_io::FileInput::single(std::env::var("RECO_PLAYBACK_TEST_VIDEO").unwrap());
    state.left_input = Some(input.clone());
    state.right_input = Some(input);
    state.use_constrained_look = false;
    state
}

#[test]
#[ignore = "requires a GPU and RECO_PLAYBACK_TEST_VIDEO pointing to a short video with at least 15 frames"]
fn export_preview_restores_exact_source_frame_pose_and_calibration_reset_baseline() {
    let mut state = decoded_gpu_state();
    state.init_with_calibration(calibration()).unwrap();
    let baseline = state.cal_baseline.clone();
    let mut edited = state.calibration.clone().unwrap();
    edited.framing.roll = -0.1;
    state.apply_calibration(edited.clone()).unwrap();
    let pose = reco_core::geometry::RenderPose {
        yaw: 0.3,
        pitch: -0.15,
        fov_degrees: 40.0,
    };
    state.pose.set_pose(pose);
    for _ in 0..12 {
        assert!(state.playback.advance_blocking().unwrap());
    }
    state
        .playback
        .prepare_preview(state.bridge.as_mut().unwrap().session_mut())
        .unwrap();
    let pixels = |state: &mut AppState| {
        use reco_core::session::{SinkDelivery, SinkErrorPolicy, SinkOptions};
        use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};

        struct CaptureSink(Arc<std::sync::Mutex<Vec<Vec<u8>>>>);
        impl OutputSink for CaptureSink {
            fn name(&self) -> &str {
                "capture"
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

        let frames = Arc::new(std::sync::Mutex::new(Vec::new()));
        let session = state.bridge.as_mut().unwrap().session_mut();
        session
            .add_sink(
                Box::new(CaptureSink(Arc::clone(&frames))),
                SinkOptions {
                    delivery: SinkDelivery::Inline,
                    on_error: SinkErrorPolicy::Abort,
                },
            )
            .unwrap();
        let frame = state.playback.preview().unwrap();
        session.render_prepared_frame(frame, pose, None).unwrap();
        session.finish_sinks().unwrap();
        let mut captured = frames.lock().unwrap();
        assert_eq!(captured.len(), 1);
        captured.pop().unwrap()
    };
    let frame = state.playback.frame_index();
    let before = pixels(&mut state);
    let mut invalid = edited.clone();
    invalid.lenses[0].fx = 0.0;
    assert!(state.init_with_calibration(invalid).is_err());
    assert_eq!(
        state.playback.frame_index(),
        frame,
        "rejected calibration reset playback"
    );
    assert_eq!(pixels(&mut state), before);
    assert_eq!(
        state.cal_baseline, baseline,
        "rejected calibration replaced Reset baseline"
    );
    state.suspend_preview_for_export();
    assert!(state.bridge.is_none());
    assert_eq!(state.playback.state(), PlayState::Empty);
    state.restore_preview_after_export().unwrap();
    assert!(state.export_preview.is_none());
    assert_eq!(state.playback.state(), PlayState::Paused);
    assert_eq!(state.playback.frame_index(), frame);
    assert_eq!(pixels(&mut state), before);
    assert_eq!(state.pose.current_pose(), pose);
    assert_eq!(state.calibration.as_ref(), Some(&edited));
    assert_eq!(state.cal_baseline, baseline);
}

#[test]
#[ignore = "requires a GPU and RECO_PLAYBACK_TEST_VIDEO pointing to a readable video"]
fn rebuilding_sources_preserves_unsaved_calibration_and_reset_baseline() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let mut state = decoded_gpu_state();
    let path = PathBuf::from(std::env::var("RECO_PLAYBACK_TEST_VIDEO").unwrap());
    let baseline = calibration();
    let cal_path =
        std::env::temp_dir().join(format!("reco-rebuild-document-{}.json", std::process::id()));
    baseline.to_file(&cal_path).unwrap();
    state.calibration_path = Some(cal_path.clone());
    state.init_with_calibration(baseline.clone()).unwrap();
    assert!(state.edit_calibration(&app, |cal| cal.framing.roll = -0.1));
    app.set_lens_dirty(true);
    app.set_lens_info_available(true);
    app.set_lens_left_camera("Camera fixture".into());
    let edited = state.calibration.clone().unwrap();
    state.left_input = Some(chained(vec![path.clone(), path.clone()]));
    state.right_input = Some(chained(vec![path.clone(), path]));
    state.unload_pipeline();
    let state = Rc::new(RefCell::new(state));
    try_init_and_update(&state, &app.as_weak());
    assert_eq!(state.borrow().calibration.as_ref(), Some(&edited));
    assert_eq!(state.borrow().cal_baseline.as_ref(), Some(&baseline));
    assert!(app.get_files_loaded());
    assert!(app.get_cal_dirty());
    assert!(app.get_lens_dirty());
    assert!(app.get_lens_info_available());
    assert_eq!(app.get_lens_left_camera().as_str(), "Camera fixture");
    assert!((app.get_rig_roll() - (-0.1_f32).to_degrees()).abs() < 1e-5);
    assert_eq!(Calibration::from_file(&cal_path).unwrap(), baseline);
    std::fs::remove_file(&cal_path).unwrap();
    state.borrow_mut().unload_pipeline();
    try_init_and_update(&state, &app.as_weak());
    assert!(
        app.get_files_loaded(),
        "an accepted document does not depend on rereading its file"
    );
    assert_eq!(state.borrow().calibration.as_ref(), Some(&edited));
    state.borrow_mut().left_input = Some(reco_io::FileInput::single(cal_path));
    try_init_and_update(&state, &app.as_weak());
    assert!(!app.get_files_loaded());
    assert!(state.borrow().bridge.is_none());
    assert_eq!(state.borrow().playback.state(), PlayState::Empty);
    assert_eq!(state.borrow().calibration.as_ref(), Some(&edited));
    assert!(app.get_cal_dirty());
}

#[test]
#[ignore = "requires a GPU and RECO_PLAYBACK_TEST_VIDEO pointing to a readable video"]
fn failed_automatic_save_keeps_the_new_document_dirty_and_does_not_target_the_old_file() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let mut state = decoded_gpu_state();
    let directory =
        std::env::temp_dir().join(format!("reco-auto-save-failure-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let previous_path = directory.join("previous.json");
    let destination = directory.join("left_calibration.json");
    std::fs::create_dir(&destination).unwrap();
    let baseline = calibration();
    baseline.to_file(&previous_path).unwrap();
    state.calibration_path = Some(previous_path.clone());
    state.calibration = Some(baseline.clone());
    state.cal_baseline = Some(baseline.clone());
    state.left_path = Some(directory.join("left.mp4"));
    let mut replacement = baseline.clone();
    replacement.framing.roll = 0.2;
    handle_calibration_result(
        Ok(CalibrationOutput {
            calibration: replacement.clone(),
            assessment: reco_calibrate::CalibrationAssessment::Confirmed,
            overlap_checks: vec![],
            total_matches: 50,
            left_lens_profile: None,
            right_lens_profile: None,
        }),
        &mut state,
        &app.as_weak(),
        false,
    );
    assert_eq!(state.calibration.as_ref(), Some(&replacement));
    assert!(app.get_files_loaded());
    assert!(app.get_clip_duration_secs() > 0.0);
    assert_eq!(app.get_export_end_secs(), app.get_clip_duration_secs());
    assert!(
        app.get_cal_dirty(),
        "failed persistence must not claim a saved document"
    );
    assert_eq!(state.calibration_path.as_ref(), Some(&destination));
    assert_eq!(Calibration::from_file(&previous_path).unwrap(), baseline);
    assert!(
        app.get_toasts()
            .iter()
            .any(|toast| toast.title == "Calibration not saved")
    );
    std::fs::remove_dir(&destination).unwrap();
    state.save_calibration().unwrap();
    let saved_dest = Calibration::from_file(&destination).unwrap();
    assert!(saved_dest.same_parameters(&replacement));
    assert!(saved_dest.metadata.is_some());
    assert!(saved_dest.archive.is_empty());
    assert_eq!(Calibration::from_file(&previous_path).unwrap(), baseline);
    std::fs::remove_file(destination).unwrap();
    std::fs::remove_file(previous_path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
#[ignore = "requires a GPU and RECO_PLAYBACK_TEST_VIDEO pointing to a readable video"]
fn explicit_candidate_preview_does_not_save_until_requested() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let mut state = decoded_gpu_state();
    let directory =
        std::env::temp_dir().join(format!("reco-candidate-preview-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&directory).unwrap();
    state.left_path = Some(directory.join("left.mp4"));
    let destination = directory.join("left_calibration.json");
    let previous = calibration();
    previous.to_file(&destination).unwrap();
    let mut candidate = previous.clone();
    candidate.framing.roll = 0.2;
    handle_calibration_result(
        Ok(CalibrationOutput {
            calibration: candidate.clone(),
            assessment: reco_calibrate::CalibrationAssessment::NeedsReview {
                reason: "insufficient evidence".into(),
                diagnostics: reco_calibrate::ReviewDiagnostics {
                    passing_pairs: 0,
                    total_pairs: 0,
                    failing_gates: vec![reco_calibrate::ReviewGate::NoVerificationPairs],
                },
            },
            overlap_checks: vec![],
            total_matches: 50,
            left_lens_profile: None,
            right_lens_profile: None,
        }),
        &mut state,
        &app.as_weak(),
        true,
    );
    assert_eq!(state.calibration.as_ref(), Some(&candidate));
    assert!(app.get_files_loaded());
    assert!(app.get_cal_dirty());
    assert_eq!(state.calibration_path.as_ref(), Some(&destination));
    assert_eq!(Calibration::from_file(&destination).unwrap(), previous);
    state.save_calibration().unwrap();
    let saved_dest = Calibration::from_file(&destination).unwrap();
    assert!(saved_dest.same_parameters(&candidate));
    assert!(saved_dest.metadata.is_some());
    assert_eq!(saved_dest.archive.len(), 1);
    assert_eq!(saved_dest.archive[0].framing, previous.framing);
    std::fs::remove_file(destination).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

fn exercise_editor(state: &mut AppState, app: &RecoApp) {
    let accepted = serde_json::to_value(state.calibration.as_ref().unwrap()).unwrap();
    let was_dirty = app.get_cal_dirty();
    app.set_cal_camera_axis_offset(f32::NAN);
    assert!(!state.edit_calibration(app, |cal| cal.framing.yaw = f64::NAN));
    assert_eq!(app.get_cal_camera_axis_offset(), 0.0);
    assert_eq!(app.get_cal_dirty(), was_dirty);
    assert_eq!(
        serde_json::to_value(state.calibration.as_ref().unwrap()).unwrap(),
        accepted
    );
    if let Some(bridge) = &state.bridge {
        assert_eq!(
            serde_json::to_value(bridge.session().calibration()).unwrap(),
            accepted
        );
    }

    state.lens_preview_active = true;
    assert!(state.edit_calibration(app, |cal| {
        for lens in &mut cal.lenses {
            lens.correction = 0.0;
        }
    }));
    assert_eq!(
        state.calibration.as_ref().unwrap().lenses[0].correction,
        0.0
    );
    let untouched_right =
        serde_json::to_value(&state.calibration.as_ref().unwrap().lenses[1]).unwrap();
    let profile = Lens::fisheye(128, 72, 80.0, 82.0, 66.0, 38.0, [-0.01, 0.0, 0.0, 0.0]);
    assert!(state.apply_lens_profile(app, &profile, "left"));
    state.sync_calibration_controls(app);
    let cal = state.calibration.as_ref().unwrap();
    assert_eq!((cal.lenses[0].width, cal.lenses[0].height), (64, 36));
    assert_eq!((cal.lenses[0].fx, cal.lenses[0].fy), (40.0, 41.0));
    assert_eq!(cal.lenses[0].correction, 0.0);
    assert_eq!(
        serde_json::to_value(&cal.lenses[1]).unwrap(),
        untouched_right
    );
    assert_eq!(app.get_lens_left_fx(), 40.0);
    assert_eq!(app.get_lens_right_fx(), 32.0);
    if let Some(bridge) = &state.bridge {
        assert_eq!(
            serde_json::to_value(bridge.session().calibration()).unwrap(),
            serde_json::to_value(cal).unwrap()
        );
    }

    let accepted = state.calibration.clone().unwrap();
    let mut invalid = profile.clone();
    invalid.height = 0;
    assert!(!state.apply_lens_profile(app, &invalid, "both"));
    assert_eq!(state.calibration.as_ref().unwrap(), &accepted);
    if let Some(bridge) = &state.bridge {
        assert_eq!(bridge.session().calibration(), &accepted);
    }
    assert!(state.apply_lens_profile(app, &profile, "both"));
    let accepted = state.calibration.as_ref().unwrap();
    assert_eq!(accepted.lenses[0], accepted.lenses[1]);
    assert_eq!(accepted.lenses[1].correction, 0.0);
}

fn exercise_pending_framing(state: &mut AppState, app: &RecoApp) {
    state
        .bridge
        .as_mut()
        .unwrap()
        .session_mut()
        .prepare_coverage()
        .unwrap();
    state.use_constrained_look = false;
    state.lens_preview_active = false;
    state.reset_view();
    state.clamp_targets();
    assert!(state.edit_calibration(app, |cal| cal.framing.tilt = 0.12));
    assert_eq!(state.calibration.as_ref().unwrap().framing.tilt, 0.12);
    assert_eq!(
        state
            .bridge
            .as_ref()
            .unwrap()
            .session()
            .coverage_max_fov_degrees(),
        None
    );

    // Interactive framing edits with constrained look enabled must defer coverage
    // rebuilds instead of blocking every slider tick on Controller::new.
    state.use_constrained_look = true;
    state.coverage_reclamp_after = None;
    state
        .bridge
        .as_mut()
        .unwrap()
        .session_mut()
        .prepare_coverage()
        .unwrap();
    assert!(state.edit_calibration(app, |cal| cal.framing.roll = 0.08));
    assert_eq!(
        state
            .bridge
            .as_ref()
            .unwrap()
            .session()
            .coverage_max_fov_degrees(),
        None,
        "framing slider tick must not synchronously rebuild coverage"
    );
    assert!(state.coverage_reclamp_after.is_some());
    assert!(!state.resolve_camera());
    let _ = state.render_current();
    assert_eq!(
        state
            .bridge
            .as_ref()
            .unwrap()
            .session()
            .coverage_max_fov_degrees(),
        None,
        "debounce window must skip coverage rebuild across both resolve_camera and render_current"
    );
    state.coverage_reclamp_after = Some(Instant::now() - Duration::from_millis(1));
    let _ = state.resolve_camera();
    assert!(state.coverage_reclamp_after.is_none());
    let deadline = Instant::now() + Duration::from_secs(5);
    while state
        .bridge
        .as_ref()
        .unwrap()
        .session()
        .coverage_max_fov_degrees()
        .is_none()
    {
        assert!(
            Instant::now() < deadline,
            "background coverage build did not install within timeout"
        );
        std::thread::sleep(Duration::from_millis(1));
        let _ = state.resolve_camera();
    }
    state.use_constrained_look = false;
    assert!(state.edit_calibration(app, |cal| cal.framing.roll = 0.0));
    state.use_constrained_look = true;
    // A recording sink must not change interactive camera acceptance or editing.
    {
        use reco_core::session::SinkOptions;
        use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};

        struct StubSink;
        impl OutputSink for StubSink {
            fn name(&self) -> &str {
                "stub"
            }
            fn wants(&self) -> SinkInput {
                SinkInput::CpuBytes(PixelFormat::Nv12)
            }
            fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
                Ok(())
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                Ok(())
            }
        }

        state
            .bridge
            .as_mut()
            .unwrap()
            .session_mut()
            .add_sink(Box::new(StubSink), SinkOptions::threaded(2))
            .unwrap();
        state.recording_clock = Some(RecordingClock::start());
    }
    assert!(state.is_recording());
    assert!(state.clamp_targets());
    assert!(
        state
            .bridge
            .as_ref()
            .unwrap()
            .session()
            .coverage_max_fov_degrees()
            .is_some()
    );
    state.use_constrained_look = false;
    assert!(state.edit_calibration(app, |cal| cal.framing.roll = -0.09));
    assert_eq!(state.calibration.as_ref().unwrap().framing.tilt, 0.12);
    assert!(!state.edit_calibration(app, |cal| cal.framing.yaw = f64::NAN));
    assert_eq!(state.calibration.as_ref().unwrap().framing.roll, -0.09);
    state.apply_pan(30.0, -10.0, 640.0, 360.0);
    assert!(state.resolve_camera());
    let world = state
        .bridge
        .as_ref()
        .unwrap()
        .session()
        .calibration()
        .render_to_world_pose(state.pose.current_pose());
    let cal = state.calibration.as_ref().unwrap();
    assert_eq!(cal.framing.tilt, 0.12);
    assert_eq!(cal.framing.roll, -0.09);
    assert_eq!(state.bridge.as_ref().unwrap().session().calibration(), cal);
    let accepted = state
        .bridge
        .as_ref()
        .unwrap()
        .session()
        .calibration()
        .render_to_world_pose(state.pose.current_pose());
    assert!((world.yaw - accepted.yaw).abs() < 1e-5);
    assert!((world.pitch - accepted.pitch).abs() < 1e-5);
    assert_eq!(world.fov_degrees, accepted.fov_degrees);
    state.reset_view();
    let reset = state
        .bridge
        .as_ref()
        .unwrap()
        .session()
        .calibration()
        .render_to_world_pose(state.pose.current_pose());
    assert!(reset.yaw.abs() < 1e-5 && reset.pitch.abs() < 1e-5);

    assert!(state.edit_calibration(app, |cal| {
        for lens in &mut cal.lenses {
            lens.cx = 1e9;
        }
    }));
    let edited = state.calibration.clone().unwrap();
    assert_eq!(edited.lenses[0].cx, 1e9);
    assert_eq!(
        state.bridge.as_ref().unwrap().session().calibration(),
        &edited
    );
    assert_eq!(app.get_lens_left_cx(), 1e9_f32);
    assert_eq!(app.get_status_text(), "Calibration updated");
    state.use_constrained_look = true;
    assert!(
        state.clamp_targets(),
        "coverage failure must not freeze editing"
    );
    assert!(state.coverage_error_reported);
    assert_eq!(state.calibration.as_ref(), Some(&edited));
    assert!(state.is_recording());
    let before = state.pose.current_pose();
    state.apply_pan(20.0, 10.0, 640.0, 360.0);
    assert!(state.resolve_camera());
    assert_ne!(before, state.pose.current_pose());
    let _ = state.stop_recording();
}

#[test]
fn editor_rolls_back_invalid_controls_and_keeps_preview_and_document_together() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let mut state = AppState::new(crate::settings::GuiSettings::default());
    state.calibration = Some(Calibration::new(
        vec![Lens::flat(64, 36)],
        reco_core::projection::Cylinder::default(),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    ));
    state.sync_calibration_controls(&app);
    assert!(!app.get_has_seam());
    assert_eq!(app.get_stream_count(), 1);
    assert!(!app.get_has_lens());
    assert!(!app.get_has_two_cam_rig());
    assert!(!app.get_lens_preview_available());
    assert!(state.edit_calibration(&app, |cal| cal.framing.roll = 0.1));
    assert_eq!(state.calibration.as_ref().unwrap().lenses.len(), 1);
    state.calibration = Some(calibration());
    state.sync_calibration_controls(&app);
    assert!(app.get_has_seam());
    assert_eq!(app.get_stream_count(), 2);
    assert!(app.get_has_lens());
    assert!(app.get_has_two_cam_rig());
    assert!(app.get_lens_preview_available());
    exercise_editor(&mut state, &app);

    let gpu = match GpuContext::new_blocking() {
        Ok(gpu) => gpu,
        Err(
            error @ (reco_core::gpu::GpuError::NoAdapter
            | reco_core::gpu::GpuError::AdapterRequest(_)),
        ) => {
            assert!(
                std::env::var("RECO_REQUIRE_GPU").is_err(),
                "GPU required: {error}"
            );
            eprintln!("Skipping GPU editor checks: {error}");
            return;
        }
        Err(error) => panic!("GPU init: {error}"),
    };
    state.calibration = Some(calibration());
    state.bridge = Some(PreviewBridge::new(gpu, calibration(), vec![(64, 36); 2], 64, 36).unwrap());
    exercise_editor(&mut state, &app);
    if state.bridge.is_some() {
        exercise_pending_framing(&mut state, &app);
    }

    // A failed reorder leaves the selected input order and renderer in place.
    let paths = vec![PathBuf::from("first.mp4"), PathBuf::from("second.mp4")];
    state.left_input = Some(chained(paths.clone()));
    state.right_input = state.left_input.clone();
    app.set_files_loaded(true);
    state.reorder_segment(&app, true, 0, 1);
    assert_eq!(
        state.left_input.as_ref().map(reco_io::FileInput::segments),
        Some(paths.as_slice())
    );
    assert!(state.bridge.is_some());
    assert!(app.get_files_loaded());
}

#[test]
fn seam_offset_edits_persist_and_reset_while_show_seam_line_stays_transient() {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let mut state = AppState::new(Default::default());
    let base = calibration();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seam_gui.json");
    base.to_file(&path).unwrap();

    state.calibration = Some(base.clone());
    state.cal_baseline = Some(base.clone());
    state.calibration_path = Some(path.clone());
    state.sync_calibration_controls(&app);
    assert_eq!(app.get_seam_offset(), 0.0);
    assert!(!app.get_show_seam_line());
    assert!(!app.get_cal_dirty());

    // Toggling the debug seam line is transient and never dirties calibration.
    state.set_show_seam_line(true);
    app.set_show_seam_line(true);
    assert!(state.show_seam_line);
    assert!(!app.get_cal_dirty());

    // Valid seam_offset edit updates state, UI, and dirty flag.
    assert!(state.edit_calibration(&app, |cal| {
        cal.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = -0.125;
    }));
    assert_eq!(
        state.calibration.as_ref().unwrap().projection.seam_offset(),
        -0.125
    );
    assert_eq!(app.get_seam_offset(), -0.125);
    assert!(app.get_cal_dirty());

    // Out-of-range seam_offset edit is rejected and rolled back cleanly.
    assert!(!state.edit_calibration(&app, |cal| {
        cal.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = 9.0;
    }));
    assert_eq!(
        state.calibration.as_ref().unwrap().projection.seam_offset(),
        -0.125
    );
    assert_eq!(app.get_seam_offset(), -0.125);

    // Saving persists seam_offset (and never persists show_seam_line).
    state.save_calibration().unwrap();
    let reloaded = Calibration::from_file(&path).unwrap();
    assert_eq!(reloaded.projection.seam_offset(), -0.125);
    assert!(
        !std::fs::read_to_string(&path)
            .unwrap()
            .contains("show_seam_line")
    );

    // Resetting projection to baseline restores seam_offset in UI and state.
    let reset_proj = base.projection.clone();
    assert!(state.edit_calibration(&app, |cal| {
        cal.projection = reset_proj;
    }));
    assert_eq!(app.get_seam_offset(), 0.0);

    // Switching to mono Panini (no seam controls) clears show_seam_line.
    let pano_cal = reco_core::calibration::Calibration::new(
        vec![base.lenses[0].clone()],
        reco_core::projection::Panini::default(),
        base.framing,
    );
    let pano_path = dir.path().join("panorama.json");
    pano_cal.to_file(&pano_path).unwrap();
    state.set_show_seam_line(true);
    app.set_show_seam_line(true);
    state.load_calibration(pano_path).unwrap();
    state.sync_calibration_controls(&app);
    assert!(!app.get_has_seam());
    assert_eq!(app.get_stream_count(), 1);
    assert!(!app.get_has_lens());
    assert!(!state.show_seam_line);
    assert!(!app.get_show_seam_line());

    // 2-camera rig exposes seam + lens controls, uses 2 inputs, and enables lens preview.
    let dual_rig = reco_core::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05);
    state.calibration = Some(Calibration::new(
        vec![base.lenses[0].clone(), base.lenses[1].clone()],
        dual_rig,
        base.framing,
    ));
    state.sync_calibration_controls(&app);
    assert!(app.get_has_seam());
    assert_eq!(app.get_stream_count(), 2);
    assert!(app.get_has_lens());
    assert!(app.get_has_two_cam_rig());
    assert!(app.get_lens_preview_available());

    // 1-camera CameraRig shows Lens (Left-only) + lens preview, no seam.
    state.calibration = Some(Calibration::new(
        vec![base.lenses[0].clone()],
        reco_core::projection::CameraRig::single(),
        base.framing,
    ));
    state.sync_calibration_controls(&app);
    assert!(!app.get_has_seam());
    assert_eq!(app.get_stream_count(), 1);
    assert!(app.get_has_lens());
    assert!(!app.get_has_two_cam_rig());
    assert!(app.get_lens_preview_available());

    // 3-stream CameraRig is rejected cleanly on load_calibration.
    let three_rig = reco_core::projection::CameraRig {
        cameras: vec![
            reco_core::projection::RigCamera {
                rotation: reco_core::projection::RigCamera::rodrigues_from_angles(0.0, -0.7, 0.0),
                ..Default::default()
            },
            reco_core::projection::RigCamera {
                rotation: reco_core::projection::RigCamera::rodrigues_from_angles(0.0, 0.0, 0.0),
                ..Default::default()
            },
            reco_core::projection::RigCamera {
                rotation: reco_core::projection::RigCamera::rodrigues_from_angles(0.0, 0.7, 0.0),
                ..Default::default()
            },
        ],
        blend_width_rad: 0.05,
    };
    let three_cal = Calibration::new(vec![base.lenses[0].clone(); 3], three_rig, base.framing);
    let three_path = dir.path().join("three_stream.json");
    three_cal.to_file(&three_path).unwrap();
    let err = state.load_calibration(three_path).unwrap_err();
    assert!(err.contains("3 cameras"), "unexpected error: {err}");

    // Switching to mono Cylinder clears seam controls and debug overlay.
    state.calibration = Some(Calibration::new(
        vec![Lens::flat(64, 36)],
        reco_core::projection::Cylinder::default(),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    ));
    state.sync_calibration_controls(&app);
    assert!(!app.get_has_seam());
    assert_eq!(app.get_stream_count(), 1);
    assert!(!app.get_has_lens());
    assert_eq!(app.get_seam_offset(), 0.0);
    assert!(!app.get_show_seam_line());
}

fn mono_calibration() -> Calibration {
    Calibration::new(
        vec![Lens::flat(64, 36)],
        reco_core::projection::Cylinder::default(),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    )
}

fn probe_bridge(finished: Arc<AtomicBool>, dropped: Arc<AtomicBool>) -> PreviewBridge {
    use reco_core::session::{Session, SinkOptions};
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use reco_core::stitch::{CpuExecutor, Executor};

    struct ProbeSink {
        finished: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
    }

    impl OutputSink for ProbeSink {
        fn name(&self) -> &str {
            "teardown-probe"
        }

        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }

        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            Ok(())
        }

        fn finish(&mut self) -> Result<(), SinkError> {
            self.finished.store(true, Ordering::Relaxed);
            Ok(())
        }
    }

    impl Drop for ProbeSink {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Relaxed);
        }
    }

    let cpu = CpuExecutor::new(
        mono_calibration(),
        ViewportSize {
            width: 64,
            height: 36,
        },
        vec![(64, 36)],
        false,
    )
    .unwrap();
    let mut session = Session::with_executor(Executor::Cpu(Box::new(cpu)));
    session
        .add_sink(
            Box::new(ProbeSink { finished, dropped }),
            SinkOptions::threaded(2),
        )
        .unwrap();
    PreviewBridge::for_test_session(session, 64, 36)
}

fn gpu_or_skip() -> Option<GpuContext> {
    match GpuContext::new_blocking() {
        Ok(gpu) => Some(gpu),
        Err(
            error @ (reco_core::gpu::GpuError::NoAdapter
            | reco_core::gpu::GpuError::AdapterRequest(_)),
        ) => {
            assert!(
                std::env::var("RECO_REQUIRE_GPU").is_err(),
                "GPU required: {error}"
            );
            eprintln!("Skipping GPU preview lifecycle checks: {error}");
            None
        }
        Err(error) => panic!("GPU init: {error}"),
    }
}

#[test]
fn init_preview_preserves_existing_bridge_on_prevalidation_failure() {
    let finished = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));
    let mut state = AppState::new(Default::default());
    let valid = mono_calibration();
    state.calibration = Some(valid.clone());
    state.bridge = Some(probe_bridge(finished.clone(), dropped.clone()));
    state.recording_path = Some(PathBuf::from("probe.mp4"));
    state.recording_clock = Some(RecordingClock::start());

    // Missing input files fail before tearing down the existing bridge.
    assert!(state.init_preview(&valid, None).is_err());
    assert!(state.bridge.is_some());
    assert!(!finished.load(Ordering::Relaxed));
    assert!(!dropped.load(Ordering::Relaxed));

    // Missing shared GPU fails before tearing down the existing bridge.
    state.left_input = Some(reco_io::FileInput::single(PathBuf::from("missing.mp4")));
    assert_eq!(
        state.init_preview(&valid, None).unwrap_err(),
        "GPU preview unavailable"
    );
    assert!(state.bridge.is_some());
    assert!(!finished.load(Ordering::Relaxed));
    assert!(!dropped.load(Ordering::Relaxed));

    // Invalid calibration fails validation before tearing down.
    let mut invalid = valid.clone();
    invalid.lenses[0].fx = 0.0;
    assert!(state.init_preview(&invalid, None).is_err());
    assert!(state.bridge.is_some());
    assert!(!finished.load(Ordering::Relaxed));
    assert!(!dropped.load(Ordering::Relaxed));

    // Dropping AppState cleanly drains and releases the probe sink.
    drop(state);
    assert!(finished.load(Ordering::Relaxed));
    assert!(dropped.load(Ordering::Relaxed));
}

#[test]
fn release_preview_resources_drains_recording_and_drops_bridge() {
    let finished = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));
    let mut state = AppState::new(Default::default());
    let cal = mono_calibration();
    state.calibration = Some(cal.clone());
    state.cal_baseline = Some(cal.clone());
    state.left_input = Some(reco_io::FileInput::single(PathBuf::from("left.mp4")));
    let dir = tempfile::tempdir().unwrap();
    state.bridge = Some(probe_bridge(finished.clone(), dropped.clone()));
    state.recording_path = Some(dir.path().join("recording.mp4"));
    state.recording_clock = Some(RecordingClock::start());
    state.displayed_view = Some((
        ViewportSize {
            width: 64,
            height: 36,
        },
        state.pose.current_pose(),
    ));
    state.preview_dirty = true;

    state.release_preview_resources();

    assert!(finished.load(Ordering::Relaxed));
    assert!(dropped.load(Ordering::Relaxed));
    assert!(state.bridge.is_none());
    assert_eq!(state.playback.state(), PlayState::Empty);
    assert!(!state.is_recording());
    assert!(state.displayed_view.is_none());
    assert!(!state.preview_dirty);
    assert_eq!(state.calibration.as_ref(), Some(&cal));
    assert_eq!(state.cal_baseline.as_ref(), Some(&cal));
    assert!(state.left_input.is_some());
}

#[test]
fn init_preview_drops_previous_bridge_before_opening_replacement_and_syncs_ui() {
    let Some(gpu) = gpu_or_skip() else {
        return;
    };
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing-input.mp4");

    // Pre-validation errors with a live GPU must still keep the active bridge intact.
    let finished = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));
    let mut state = AppState::new(Default::default());
    let accepted = mono_calibration();
    state.shared_gpu = Some(gpu.clone());
    state.calibration = Some(accepted.clone());
    state.cal_baseline = Some(accepted.clone());
    state.left_input = Some(reco_io::FileInput::single(missing.clone()));
    state.bridge = Some(probe_bridge(finished.clone(), dropped.clone()));
    state.recording_path = Some(dir.path().join("active.mp4"));
    state.recording_clock = Some(RecordingClock::start());

    let mut invalid_lens = accepted.clone();
    invalid_lens.lenses[0].fx = 0.0;
    assert!(state.init_preview(&invalid_lens, None).is_err());
    assert!(state.bridge.is_some());
    assert!(!finished.load(Ordering::Relaxed));
    assert!(!dropped.load(Ordering::Relaxed));

    let mut invalid_sync = accepted.clone();
    invalid_sync.sync_drift_ppm = f64::NAN;
    assert!(state.init_preview(&invalid_sync, None).is_err());
    assert!(state.bridge.is_some());
    assert!(!finished.load(Ordering::Relaxed));
    assert!(!dropped.load(Ordering::Relaxed));

    // A valid replacement drops the old bridge before opening the new source.
    let err = state.init_preview(&accepted, None).unwrap_err();
    assert!(
        err.starts_with("Video open error:"),
        "unexpected error: {err}"
    );
    assert!(
        finished.load(Ordering::Relaxed) && dropped.load(Ordering::Relaxed),
        "previous bridge must be drained and dropped before opening replacements"
    );
    assert!(state.bridge.is_none());
    assert_eq!(state.playback.state(), PlayState::Empty);

    // When load_calibration_and_update tears down an active bridge and then fails
    // to open replacements, the UI must drop files_loaded/preview_frame cleanly.
    let finished = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));
    state.bridge = Some(probe_bridge(finished.clone(), dropped.clone()));
    state.recording_path = Some(dir.path().join("active.mp4"));
    state.recording_clock = Some(RecordingClock::start());
    let mut replacement = accepted.clone();
    replacement.framing.roll = 0.15;
    let replacement_path = dir.path().join("replacement.json");
    replacement.to_file(&replacement_path).unwrap();

    let stub_image = slint::Image::from_rgb8(slint::SharedPixelBuffer::new(4, 4));
    app.set_preview_frame(stub_image.clone());
    app.set_files_loaded(true);
    app.set_recording(true);
    let state = Rc::new(RefCell::new(state));
    assert!(!load_calibration_and_update(
        &state,
        &app.as_weak(),
        replacement_path
    ));
    assert!(finished.load(Ordering::Relaxed));
    assert!(dropped.load(Ordering::Relaxed));
    assert!(state.borrow().bridge.is_none());
    assert_eq!(state.borrow().calibration.as_ref(), Some(&accepted));
    assert!(!app.get_files_loaded());
    assert!(!app.get_recording());
    assert_eq!(app.get_preview_frame().size().width, 0);
    assert!(
        app.get_toasts()
            .iter()
            .any(|toast| toast.title == "Calibration unchanged")
    );

    // Same clean UI sync when post-calibration init fails after teardown.
    let finished = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));
    {
        let mut s = state.borrow_mut();
        s.bridge = Some(probe_bridge(finished.clone(), dropped.clone()));
        s.recording_path = Some(PathBuf::from("active.mp4"));
        s.recording_clock = Some(RecordingClock::start());
    }
    app.set_preview_frame(stub_image);
    app.set_files_loaded(true);
    app.set_recording(true);
    handle_calibration_result(
        Ok(CalibrationOutput {
            calibration: replacement,
            assessment: reco_calibrate::CalibrationAssessment::Confirmed,
            overlap_checks: vec![],
            total_matches: 50,
            left_lens_profile: None,
            right_lens_profile: None,
        }),
        &mut state.borrow_mut(),
        &app.as_weak(),
        false,
    );
    assert!(finished.load(Ordering::Relaxed));
    assert!(dropped.load(Ordering::Relaxed));
    assert!(state.borrow().bridge.is_none());
    assert!(!app.get_files_loaded());
    assert!(!app.get_recording());
    assert_eq!(app.get_preview_frame().size().width, 0);
    assert_eq!(app.get_status_text(), "Post-calibration init failed");
}

#[test]
fn set_preview_frame_and_clear_poll_shared_gpu_across_rapid_redraws() {
    let Some(gpu) = gpu_or_skip() else {
        return;
    };
    slint::platform::set_platform(Box::new(HeadlessPlatform)).unwrap();
    let app = RecoApp::new().unwrap();

    let mut state = AppState::new(Default::default());
    state.shared_gpu = Some(gpu.clone());
    let mut bridge = PreviewBridge::new(gpu, calibration(), vec![(64, 36); 2], 64, 36).unwrap();
    bridge.session_mut().set_constrained_look(false);

    let yuv = reco_core::source::Yuv420pData {
        size: (64, 36),
        y: vec![128; 64 * 36],
        u: vec![128; 32 * 18],
        v: vec![128; 32 * 18],
    };
    let prepared = bridge
        .session_mut()
        .prepare_preview_frame(
            reco_core::source::FrameSet::Yuv420p(vec![Arc::new(yuv.clone()), Arc::new(yuv)]),
            Default::default(),
            &[0, 0],
        )
        .unwrap();

    let pose = reco_core::geometry::RenderPose::default();
    for _ in 0..8 {
        let img = bridge.render_frame(&prepared, pose, None).unwrap();
        state.set_preview_frame(&app, img);
        assert_eq!(app.get_preview_frame().size().width, 64);
        assert_eq!(app.get_preview_frame().size().height, 36);
    }

    state.clear_preview_frame(&app);
    assert_eq!(app.get_preview_frame().size().width, 0);
    drop(prepared);
    state.bridge = Some(bridge);
    state.reset_pipeline();
    assert!(state.bridge.is_none());
}

#[test]
fn capped_lens_preview_size_fits_viewport_and_1080p_preserving_aspect() {
    // 8K and 4K sources cap to viewport (or 1080p max on HiDPI viewports)
    assert_eq!(
        capped_lens_preview_size((7680, 4320), (1280, 720)),
        (1280, 720)
    );
    assert_eq!(
        capped_lens_preview_size((7680, 4320), (2560, 1440)),
        (1920, 1080)
    );
    // Non-16:9 (4:3 and 9:16) preserve exact aspect ratio inside bounds
    assert_eq!(
        capped_lens_preview_size((4000, 3000), (1280, 720)),
        (960, 720)
    );
    assert_eq!(
        capped_lens_preview_size((4000, 3000), (2560, 1440)),
        (1440, 1080)
    );
    assert_eq!(
        capped_lens_preview_size((2160, 3840), (1920, 1080)),
        (608, 1080)
    );
    // Sources smaller than bounds are never upscaled
    assert_eq!(
        capped_lens_preview_size((640, 480), (1280, 720)),
        (640, 480)
    );
    // Degenerate zero viewport / zero source / extreme aspect ratio edge cases
    assert_eq!(capped_lens_preview_size((3840, 2160), (0, 0)), (1920, 1080));
    assert_eq!(
        capped_lens_preview_size((3840, 2160), (0, 720)),
        (1280, 720)
    );
    assert_eq!(capped_lens_preview_size((0, 0), (1280, 720)), (1, 1));
    assert_eq!(
        capped_lens_preview_size((10000, 1), (1920, 1080)),
        (1920, 1)
    );
}

#[test]
fn lens_preview_renders_at_capped_viewport_size_from_larger_source() {
    let Some(gpu) = gpu_or_skip() else {
        return;
    };
    let mut bridge = PreviewBridge::new(gpu, calibration(), vec![(256, 144); 2], 128, 72).unwrap();
    let yuv = reco_core::source::Yuv420pData {
        size: (256, 144),
        y: vec![160; 256 * 144],
        u: vec![128; 128 * 72],
        v: vec![128; 128 * 72],
    };
    let prepared = bridge
        .session_mut()
        .prepare_preview_frame(
            reco_core::source::FrameSet::Yuv420p(vec![Arc::new(yuv.clone()), Arc::new(yuv)]),
            Default::default(),
            &[0, 0],
        )
        .unwrap();
    let capped = capped_lens_preview_size((256, 144), bridge.viewport_size());
    assert_eq!(capped, (128, 72));
    let lens = bridge.session().calibration().lenses[0].clone();
    let img = bridge
        .render_lens_preview(&prepared, 0, capped, &lens)
        .unwrap();
    assert_eq!((img.size().width, img.size().height), (128, 72));
}

fn cpu_stereo_bridge(cal: Calibration, viewport: (u32, u32)) -> PreviewBridge {
    let source_sizes: Vec<(u32, u32)> = cal.lenses.iter().map(|l| (l.width, l.height)).collect();
    let exec = reco_core::stitch::CpuExecutor::new(
        cal,
        ViewportSize {
            width: viewport.0,
            height: viewport.1,
        },
        source_sizes,
        false,
    )
    .unwrap();
    PreviewBridge::for_test_session(
        reco_core::Session::with_executor(reco_core::stitch::Executor::Cpu(Box::new(exec))),
        viewport.0,
        viewport.1,
    )
}

#[test]
fn async_coverage_worker_supersedes_stale_builds_without_blocking_ui() {
    use std::sync::mpsc;

    let _ = slint::platform::set_platform(Box::new(HeadlessPlatform));
    reco_io::init();
    let app = RecoApp::new().unwrap();

    let (first_started_tx, first_started_rx) = mpsc::channel();
    let (release_first_tx, release_first_rx) = mpsc::channel();
    let (build_done_tx, build_done_rx) = mpsc::channel();
    let release_first_rx = Arc::new(Mutex::new(release_first_rx));
    let built_rolls = Arc::new(Mutex::new(Vec::<f64>::new()));
    let built_rolls_bg = Arc::clone(&built_rolls);

    let builder = Arc::new(
        move |cal: &Calibration, vp: &ViewportSize| -> reco_core::session::PreparedCoverage {
            let roll = cal.framing.roll;
            let is_first = {
                let mut log = built_rolls_bg.lock().unwrap();
                log.push(roll);
                log.len() == 1
            };
            if is_first {
                let _ = first_started_tx.send(roll);
                let _ = release_first_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5));
            }
            let prepared = reco_core::session::PreparedCoverage::build(cal, vp);
            let _ = build_done_tx.send(roll);
            prepared
        },
    );

    let cal = calibration();
    let mut state = AppState::new(Default::default());
    state.use_constrained_look = true;
    state.coverage_worker = coverage_worker::CoverageWorker::with_builder(builder);
    state.calibration = Some(cal.clone());
    state.bridge = Some(cpu_stereo_bridge(cal, (64, 36)));

    // 1. Trigger first geometry edit (A = 0.05) and expire debounce.
    assert!(state.edit_calibration(&app, |c| c.framing.roll = 0.05));
    state.coverage_reclamp_after = Some(Instant::now() - Duration::from_millis(1));
    let t0 = Instant::now();
    let changed = state.resolve_camera();
    assert!(
        t0.elapsed() < Duration::from_millis(50),
        "resolve_camera must dispatch off-thread without blocking"
    );
    assert!(!changed);
    assert_eq!(
        first_started_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        0.05
    );
    assert!(
        state
            .bridge
            .as_ref()
            .unwrap()
            .session()
            .coverage_max_fov_degrees()
            .is_none()
    );

    // 2. While A is mid-build, queue B = 0.10 then immediately supersede with C = 0.15.
    assert!(state.edit_calibration(&app, |c| c.framing.roll = 0.10));
    state.coverage_reclamp_after = Some(Instant::now() - Duration::from_millis(1));
    assert!(!state.resolve_camera());

    assert!(state.edit_calibration(&app, |c| c.framing.roll = 0.15));
    state.coverage_reclamp_after = Some(Instant::now() - Duration::from_millis(1));
    assert!(!state.resolve_camera());

    // 3. Release A; stale A must be discarded, B must be skipped, and C must install cleanly.
    release_first_tx.send(()).unwrap();
    assert_eq!(
        build_done_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        0.05
    );
    assert_eq!(
        build_done_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        0.15
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    while state
        .bridge
        .as_ref()
        .unwrap()
        .session()
        .coverage_max_fov_degrees()
        .is_none()
    {
        assert!(
            Instant::now() < deadline,
            "latest coverage C did not install"
        );
        std::thread::sleep(Duration::from_millis(1));
        let _ = state.resolve_camera();
    }
    assert_eq!(
        *built_rolls.lock().unwrap(),
        vec![0.05, 0.15],
        "intermediate queued request B (0.10) must be superseded before building"
    );

    // 4. Same-value slider no-op and blend/seam edits must not trigger coverage rebuilds.
    app.set_cal_dirty(false);
    assert!(state.edit_calibration(&app, |c| c.framing.roll = 0.15));
    assert!(
        !app.get_cal_dirty(),
        "same-value slider edit must be a no-op"
    );
    assert!(state.coverage_reclamp_after.is_none());

    assert!(state.edit_calibration(&app, |c| {
        c.projection.camera_rig_mut().unwrap().blend_width_rad = 0.12;
    }));
    assert!(state.coverage_reclamp_after.is_none());
    assert!(state.bridge.as_ref().unwrap().session().is_coverage_ready());
    assert!(!state.resolve_camera());
    assert_eq!(built_rolls.lock().unwrap().len(), 2);
}

#[test]
fn rig_roll_and_tilt_edits_during_paced_playback_have_no_ui_stalls() {
    let _ = slint::platform::set_platform(Box::new(HeadlessPlatform));
    reco_io::init();
    let app = RecoApp::new().unwrap();

    // Stereo 4K fisheye rig (matching the 3840x2160 stereo rig that previously stalled 319-481 ms).
    let lens = Lens::fisheye(
        3840,
        2160,
        1920.0,
        1920.0,
        1920.0,
        1080.0,
        [0.034, 0.067, -0.074, 0.0299],
    );
    let mut rig = CameraRig::dual_yaw(0.90, 0.05);
    rig.cameras[0].rotation = [0.0, -0.45, 0.0];
    rig.cameras[1].rotation = [0.0, 0.45, 0.0];
    let cal = Calibration::new(vec![lens.clone(), lens], rig, Framing::default());

    let mut state = AppState::new(Default::default());
    state.use_constrained_look = true;
    state.calibration = Some(cal.clone());
    state.bridge = Some(cpu_stereo_bridge(cal, (1920, 1080)));
    let sync_start = Instant::now();
    state.clamp_targets();
    let sync_build = sync_start.elapsed();
    assert!(
        state
            .bridge
            .as_ref()
            .unwrap()
            .session()
            .coverage_max_fov_degrees()
            .is_some()
    );

    let mut worst_ui_tick = Duration::ZERO;
    let mut worst_dispatch = Duration::ZERO;
    let mut worst_install = Duration::ZERO;
    for burst in 0..3 {
        // Active drag burst alternating roll and tilt.
        for step in 1..=10 {
            let v = (burst as f64 * 0.02) + (step as f64 * 0.005);
            let t0 = Instant::now();
            if burst % 2 == 0 {
                assert!(state.edit_calibration(&app, |c| c.framing.roll = v));
            } else {
                assert!(state.edit_calibration(&app, |c| c.framing.tilt = v));
            }
            let _ = state.resolve_camera();
            worst_ui_tick = worst_ui_tick.max(t0.elapsed());
        }

        // Expire debounce and simulate 16 ms playback ticks until async coverage settles.
        state.coverage_reclamp_after = Some(Instant::now() - Duration::from_millis(1));
        let dispatch_t0 = Instant::now();
        let _ = state.resolve_camera();
        let dispatch_elapsed = dispatch_t0.elapsed();
        worst_dispatch = worst_dispatch.max(dispatch_elapsed);
        worst_ui_tick = worst_ui_tick.max(dispatch_elapsed);

        let settle_deadline = Instant::now() + Duration::from_secs(10);
        while state
            .bridge
            .as_ref()
            .unwrap()
            .session()
            .coverage_max_fov_degrees()
            .is_none()
        {
            assert!(
                Instant::now() < settle_deadline,
                "burst {burst}: coverage did not settle"
            );
            std::thread::sleep(Duration::from_millis(16));
            let t0 = Instant::now();
            let installed = state.resolve_camera();
            let dt = t0.elapsed();
            if installed {
                worst_install = worst_install.max(dt);
            }
            worst_ui_tick = worst_ui_tick.max(dt);
        }
    }

    // Measure blend/seam edits with valid coverage (must skip redundant constraints).
    let mut worst_blend = Duration::ZERO;
    for step in 1..=20 {
        let b = 0.05 + (step as f32 * 0.005);
        let t0 = Instant::now();
        assert!(state.edit_calibration(&app, |c| {
            c.projection.camera_rig_mut().unwrap().blend_width_rad = b;
        }));
        let _ = state.resolve_camera();
        assert!(state.clamp_targets_nonblocking());
        worst_blend = worst_blend.max(t0.elapsed());
    }

    eprintln!(
        "stereo-4k UI resolve benchmark: sync_baseline={:.2}ms worst_ui_tick={:.3}ms worst_dispatch={:.3}ms worst_install_clamp={:.3}ms worst_blend_3step={:.3}ms",
        sync_build.as_secs_f64() * 1e3,
        worst_ui_tick.as_secs_f64() * 1e3,
        worst_dispatch.as_secs_f64() * 1e3,
        worst_install.as_secs_f64() * 1e3,
        worst_blend.as_secs_f64() * 1e3,
    );

    assert!(
        worst_ui_tick < Duration::from_millis(50),
        "UI thread stalled for {worst_ui_tick:?} during rig roll/tilt edits (limit < 50 ms)"
    );
    assert!(
        worst_blend < Duration::from_millis(10),
        "blend edit + resolve took {worst_blend:?}"
    );
}

#[test]
fn quick_recording_never_emits_unconstrained_pose_during_async_coverage_rebuild() {
    use reco_core::session::SinkOptions;
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use reco_core::source::{FrameSet, Yuv420pData};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    struct CountingSink(Arc<AtomicUsize>);
    impl OutputSink for CountingSink {
        fn name(&self) -> &str {
            "counting"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let _ = slint::platform::set_platform(Box::new(HeadlessPlatform));
    reco_io::init();
    let app = RecoApp::new().unwrap();

    let run_case = |bridge: PreviewBridge, with_preview_frame: bool| {
        let mut state = AppState::new(crate::settings::GuiSettings::default());
        let cal = calibration();
        state.calibration = Some(cal);
        state.use_constrained_look = true;
        state.bridge = Some(bridge);

        if with_preview_frame {
            let make_yuv = || {
                let y_len = 64 * 36;
                let uv_len = y_len / 4;
                Arc::new(Yuv420pData {
                    y: vec![180u8; y_len],
                    u: vec![128u8; uv_len],
                    v: vec![128u8; uv_len],
                    size: (64, 36),
                })
            };
            let preview = state
                .bridge
                .as_mut()
                .unwrap()
                .session_mut()
                .prepare_preview_frame(
                    FrameSet::Yuv420p(vec![make_yuv(), make_yuv()]),
                    Default::default(),
                    &[0, 0],
                )
                .unwrap();
            state.playback.set_preview_for_test(preview);
        }

        assert!(state.clamp_targets());
        let initial_pose = state.pose.current_pose();

        let recorded_frames = Arc::new(AtomicUsize::new(0));
        state
            .bridge
            .as_mut()
            .unwrap()
            .session_mut()
            .add_sink(
                Box::new(CountingSink(Arc::clone(&recorded_frames))),
                SinkOptions::inline_lossy(),
            )
            .unwrap();
        state.recording_clock = Some(RecordingClock::start());
        assert!(state.is_recording());

        // Block the background coverage worker so async coverage remains in flight.
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(release_rx));
        state.coverage_worker =
            crate::coverage_worker::CoverageWorker::with_builder(Arc::new(move |cal, vp| {
                let _ = release_rx.lock().unwrap().recv();
                reco_core::session::PreparedCoverage::build(cal, vp)
            }));

        // Edit rig roll mid-recording (invalidates coverage), then drive an extreme
        // unconstrained pan + FOV target while async coverage is still blocked.
        assert!(state.edit_calibration(&app, |c| c.framing.roll = 0.08));
        assert!(!state.bridge.as_ref().unwrap().session().is_coverage_ready());
        state.apply_pan(1200.0, 800.0, 640.0, 360.0);
        state.set_fov(140.0);
        let unconstrained_target = state.pose.target_pose();
        assert_eq!(unconstrained_target.fov_degrees, 140.0);

        // Non-blocking resolve/clamp while recording must NEVER promote the unchecked
        // target pose into current_pose.
        let _ = state.resolve_camera();
        assert_ne!(
            state.pose.current_pose(),
            unconstrained_target,
            "unconstrained target must not be promoted to current_pose while recording"
        );
        assert_eq!(state.pose.current_pose(), initial_pose);

        // Emitting a recorded frame via render_current must synchronously resolve
        // coverage for the active geometry and constrain the pose before rendering.
        let img = state.render_current();
        if with_preview_frame {
            assert!(img.is_some());
            assert_eq!(state.recording_frames, 1);
        }

        let emitted_pose = state.pose.current_pose();
        assert_ne!(emitted_pose, unconstrained_target);
        let session = state.bridge.as_mut().unwrap().session_mut();
        assert!(session.is_coverage_ready());
        let max_fov = session
            .coverage_max_fov_degrees()
            .expect("resolved coverage cap");
        assert!(
            emitted_pose.fov_degrees <= max_fov + 1e-4,
            "recorded FOV {} exceeded coverage cap {max_fov}",
            emitted_pose.fov_degrees
        );
        let rechecked = session
            .constrain_render_pose(emitted_pose, emitted_pose)
            .expect("recorded pose must satisfy active coverage");
        assert!(
            (rechecked.yaw - emitted_pose.yaw).abs() < 1e-4
                && (rechecked.pitch - emitted_pose.pitch).abs() < 1e-4
                && (rechecked.fov_degrees - emitted_pose.fov_degrees).abs() < 1e-4,
            "recorded pose {emitted_pose:?} was not constrained (expected {rechecked:?})"
        );

        let _ = release_tx.send(());
        let _ = state.stop_recording();
        if with_preview_frame {
            assert_eq!(recorded_frames.load(Ordering::SeqCst), 1);
        }
    };

    // Deterministic CPU path runs in every environment (including GPU-less CI).
    run_case(cpu_stereo_bridge(calibration(), (64, 36)), false);

    // End-to-end GPU preview + sink frame emission path runs whenever GPU/lavapipe is available.
    if let Ok(gpu) = reco_core::gpu::GpuContext::new_blocking()
        && let Ok(bridge) = PreviewBridge::new(gpu, calibration(), vec![(64, 36); 2], 64, 36)
    {
        run_case(bridge, true);
    }
}

#[test]
fn failed_coverage_suppresses_recording_delivery_while_keeping_preview_editable() {
    use reco_core::session::SinkOptions;
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use reco_core::source::{FrameSet, Yuv420pData};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingSink(Arc<AtomicUsize>);
    impl OutputSink for CountingSink {
        fn name(&self) -> &str {
            "counting"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let _ = slint::platform::set_platform(Box::new(HeadlessPlatform));
    reco_io::init();
    let app = RecoApp::new().unwrap();

    let run_case = |bridge: PreviewBridge, with_preview_frame: bool| {
        let mut state = AppState::new(crate::settings::GuiSettings::default());
        state.calibration = Some(calibration());
        state.use_constrained_look = true;
        state.bridge = Some(bridge);

        if with_preview_frame {
            let make_yuv = || {
                let y_len = 64 * 36;
                let uv_len = y_len / 4;
                Arc::new(Yuv420pData {
                    y: vec![180u8; y_len],
                    u: vec![128u8; uv_len],
                    v: vec![128u8; uv_len],
                    size: (64, 36),
                })
            };
            let preview = state
                .bridge
                .as_mut()
                .unwrap()
                .session_mut()
                .prepare_preview_frame(
                    FrameSet::Yuv420p(vec![make_yuv(), make_yuv()]),
                    Default::default(),
                    &[0, 0],
                )
                .unwrap();
            state.playback.set_preview_for_test(preview);
        }

        assert!(state.clamp_targets());
        assert!(state.can_deliver_recording_frame());

        let recorded_frames = Arc::new(AtomicUsize::new(0));
        state
            .bridge
            .as_mut()
            .unwrap()
            .session_mut()
            .add_sink(
                Box::new(CountingSink(Arc::clone(&recorded_frames))),
                SinkOptions::inline_lossy(),
            )
            .unwrap();
        let dummy_dir = tempfile::tempdir().unwrap();
        state.recording_path = Some(dummy_dir.path().join("suppressed.mp4"));
        state.recording_clock = Some(RecordingClock::start());
        assert!(state.is_recording());

        // Record one valid frame first so `RecordingClock::last_pts_us` is populated and
        // `elapsed_since_last()` later crosses the 50 ms trailing-frame threshold in
        // `stop_recording()`.
        let expected_valid_frames = if with_preview_frame {
            assert!(
                state.render_current().is_some(),
                "initial valid preview frame must render and record"
            );
            assert_eq!(state.recording_frames, 1);
            1usize
        } else {
            // CPU bridge has no GPU preview texture; prime the clock directly to exercise
            // the trailing-frame elapsed check.
            let _ = state.recording_clock.as_mut().unwrap().next_pts_us();
            0usize
        };

        // Break coverage mid-recording so no covered viewport exists.
        assert!(state.edit_calibration(&app, |cal| {
            for lens in &mut cal.lenses {
                lens.cx = 1e9;
            }
        }));
        assert!(state.clamp_targets());
        let session = state.bridge.as_ref().unwrap().session();
        assert!(
            !session.is_coverage_ready(),
            "failed coverage must not report is_coverage_ready == true"
        );
        assert!(session.has_coverage_error());
        assert!(!state.can_deliver_recording_frame());

        // Preview remains editable even though recording delivery is suppressed.
        let before = state.pose.current_pose();
        state.apply_pan(20.0, 10.0, 640.0, 360.0);
        assert!(state.resolve_camera());
        assert_ne!(before, state.pose.current_pose());
        assert!(!state.can_deliver_recording_frame());

        // render_current renders live preview without delivering to the recording sink.
        let img = state.render_current();
        if with_preview_frame {
            assert!(img.is_some(), "preview must still render while editing");
        }
        assert_eq!(state.recording_frames, expected_valid_frames as u64);

        // Wait past the 50 ms trailing-frame threshold in stop_recording and verify the
        // clock actually exceeded it, then ensure stop_recording suppresses unconstrained
        // final-frame delivery.
        std::thread::sleep(Duration::from_millis(60));
        assert!(
            state.recording_clock.as_ref().unwrap().elapsed_since_last()
                >= Duration::from_millis(50),
            "test must exercise stop_recording's trailing-frame branch"
        );
        let stop_res = state.stop_recording();
        assert_eq!(
            recorded_frames.load(Ordering::SeqCst),
            expected_valid_frames,
            "no unconstrained frame may reach the recording sink during render or stop_recording"
        );
        if with_preview_frame {
            assert!(
                matches!(stop_res, Some(Ok((_, 1)))),
                "expected 1 valid frame saved, got {stop_res:?}"
            );
        } else {
            assert!(
                matches!(stop_res, Some(Err(ref msg)) if msg.contains("No frames")),
                "0-frame stop must return an error, got {stop_res:?}"
            );
        }
    };

    run_case(cpu_stereo_bridge(calibration(), (64, 36)), false);

    if let Ok(gpu) = reco_core::gpu::GpuContext::new_blocking()
        && let Ok(bridge) = PreviewBridge::new(gpu, calibration(), vec![(64, 36); 2], 64, 36)
    {
        run_case(bridge, true);
    }
}

#[test]
fn reset_view_reclamps_before_trailing_recording_frame_and_start_stop_guards_hold() {
    use reco_core::session::SinkOptions;
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use reco_core::source::{FrameSet, Yuv420pData};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingSink(Arc<AtomicUsize>);
    impl OutputSink for CountingSink {
        fn name(&self) -> &str {
            "counting"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let _ = slint::platform::set_platform(Box::new(HeadlessPlatform));
    reco_io::init();
    let app = RecoApp::new().unwrap();

    // 1. start_recording rejects failed coverage under constrained look without creating a file.
    let rec_dir = tempfile::tempdir().unwrap();
    let settings = crate::settings::GuiSettings {
        recording_folder: Some(rec_dir.path().to_path_buf()),
        ..Default::default()
    };
    let mut state = AppState::new(settings.clone());
    state.calibration = Some(calibration());
    state.use_constrained_look = true;
    state.bridge = Some(cpu_stereo_bridge(calibration(), (64, 36)));
    assert!(state.edit_calibration(&app, |cal| {
        for lens in &mut cal.lenses {
            lens.cx = 1e9;
        }
    }));
    let err = state
        .start_recording("h264", "fast")
        .expect_err("start_recording must fail when constrained coverage is unavailable");
    assert!(
        err.contains("Coverage"),
        "expected coverage error from start_recording, got: {err}"
    );
    assert!(!state.is_recording());
    assert_eq!(
        std::fs::read_dir(rec_dir.path()).unwrap().count(),
        0,
        "rejected start_recording must not create an output file"
    );

    // 2. stop_recording with 0 recorded frames deletes the empty file and reports an error.
    let mut state_zero = AppState::new(settings);
    state_zero.calibration = Some(calibration());
    state_zero.use_constrained_look = true;
    state_zero.bridge = Some(cpu_stereo_bridge(calibration(), (64, 36)));
    let started_path = state_zero
        .start_recording("h264", "fast")
        .expect("valid coverage must allow start_recording");
    assert!(started_path.exists());
    let stop_zero = state_zero
        .stop_recording()
        .expect("active recording must return stop result");
    let zero_err = stop_zero.expect_err("0-frame recording must not report success");
    assert!(
        zero_err.contains("No frames"),
        "expected 0-frame error, got: {zero_err}"
    );
    assert!(
        !started_path.exists(),
        "0-frame recording must delete its empty output file"
    );

    // 2b. stop_recording with 0 frames must NEVER delete a file it did not create
    // (when recording_owns_file is false, e.g. synthetic state or pre-existing path).
    let unowned_path = rec_dir.path().join("unrelated.mp4");
    std::fs::write(&unowned_path, b"keep-me").unwrap();
    state_zero.recording_path = Some(unowned_path.clone());
    state_zero.recording_clock = Some(RecordingClock::start());
    assert!(!state_zero.recording_owns_file);
    let unowned_stop = state_zero
        .stop_recording()
        .expect("stop_recording must return result");
    assert!(
        matches!(unowned_stop, Err(ref msg) if msg.contains("No frames")),
        "expected 0-frame error, got {unowned_stop:?}"
    );
    assert_eq!(
        std::fs::read(&unowned_path).unwrap(),
        b"keep-me",
        "stop_recording must not unlink a file it did not open"
    );

    // 3. reset_view invalidates `last_constraint_ok` and re-clamps before trailing delivery.
    let mut state_reset = AppState::new(crate::settings::GuiSettings::default());
    state_reset.calibration = Some(calibration());
    state_reset.use_constrained_look = true;
    state_reset.bridge = Some(cpu_stereo_bridge(calibration(), (64, 36)));
    assert!(state_reset.clamp_targets());
    assert!(state_reset.can_deliver_recording_frame());
    let max_fov = state_reset
        .bridge
        .as_ref()
        .unwrap()
        .session()
        .coverage_max_fov_degrees()
        .expect("test calibration must have a finite coverage cap");
    assert!(
        max_fov < 70.0,
        "test calibration must cap FOV below the 75 deg rest pose (got {max_fov})"
    );
    state_reset.reset_view();
    assert!(
        state_reset.pose.current_pose().fov_degrees > max_fov + 1.0,
        "reset_view sets the unconstrained rest FOV before clamping"
    );
    assert!(
        !state_reset.can_deliver_recording_frame(),
        "reset_view must invalidate constrained delivery certification"
    );

    // Full GPU trailing-frame path: record 1 frame, reset_view to 75 deg, wait >= 50 ms,
    // and call stop_recording directly without rendering in between.
    if let Ok(gpu) = reco_core::gpu::GpuContext::new_blocking()
        && let Ok(bridge) = PreviewBridge::new(gpu, calibration(), vec![(64, 36); 2], 64, 36)
    {
        let mut gpu_state = AppState::new(crate::settings::GuiSettings::default());
        gpu_state.calibration = Some(calibration());
        gpu_state.use_constrained_look = true;
        gpu_state.bridge = Some(bridge);
        let make_yuv = || {
            let y_len = 64 * 36;
            let uv_len = y_len / 4;
            Arc::new(Yuv420pData {
                y: vec![180u8; y_len],
                u: vec![128u8; uv_len],
                v: vec![128u8; uv_len],
                size: (64, 36),
            })
        };
        let preview = gpu_state
            .bridge
            .as_mut()
            .unwrap()
            .session_mut()
            .prepare_preview_frame(
                FrameSet::Yuv420p(vec![make_yuv(), make_yuv()]),
                Default::default(),
                &[0, 0],
            )
            .unwrap();
        gpu_state.playback.set_preview_for_test(preview);
        assert!(gpu_state.clamp_targets());

        let recorded_frames = Arc::new(AtomicUsize::new(0));
        gpu_state
            .bridge
            .as_mut()
            .unwrap()
            .session_mut()
            .add_sink(
                Box::new(CountingSink(Arc::clone(&recorded_frames))),
                SinkOptions::inline_lossy(),
            )
            .unwrap();
        let gpu_dir = tempfile::tempdir().unwrap();
        gpu_state.recording_path = Some(gpu_dir.path().join("reset-view.mp4"));
        gpu_state.recording_clock = Some(RecordingClock::start());

        assert!(gpu_state.render_current().is_some());
        assert_eq!(gpu_state.recording_frames, 1);

        gpu_state.reset_view();
        assert!(gpu_state.pose.current_pose().fov_degrees > max_fov + 1.0);
        assert!(!gpu_state.can_deliver_recording_frame());

        std::thread::sleep(Duration::from_millis(60));
        assert!(
            gpu_state
                .recording_clock
                .as_ref()
                .unwrap()
                .elapsed_since_last()
                >= Duration::from_millis(50)
        );
        let stop_res = gpu_state.stop_recording();
        assert!(
            matches!(stop_res, Some(Ok((_, 2)))),
            "expected initial + clamped trailing frame, got {stop_res:?}"
        );
        assert_eq!(recorded_frames.load(Ordering::SeqCst), 2);
        assert!(
            gpu_state.pose.current_pose().fov_degrees <= max_fov + 1e-4,
            "stop_recording must clamp reset_view pose (got {}, cap {max_fov})",
            gpu_state.pose.current_pose().fov_degrees
        );
    }
}

#[test]
fn interactive_pan_zoom_and_fov_coalesce_until_resolve_camera() {
    let cal = calibration();
    let mut state = AppState::new(crate::settings::GuiSettings::default());
    state.calibration = Some(cal.clone());
    state.use_constrained_look = true;
    state.bridge = Some(cpu_stereo_bridge(cal, (640, 360)));
    assert!(state.clamp_targets());
    let initial = state.pose.current_pose();
    let max_fov = state
        .bridge
        .as_ref()
        .unwrap()
        .session()
        .coverage_max_fov_degrees()
        .expect("prebuilt coverage cap");
    state.preview_dirty = false;

    // Rapid pointer/wheel/slider input accumulates into target_pose without
    // synchronously clamping on every event.
    for _ in 0..10 {
        state.apply_pan(40.0, -25.0, 640.0, 360.0);
    }
    for _ in 0..5 {
        state.apply_zoom(2.0);
    }
    state.set_fov(max_fov + 40.0);

    assert!(state.preview_dirty);
    assert_eq!(
        state.pose.current_pose(),
        initial,
        "raw pan/zoom/fov events must coalesce into target_pose until BeforeRendering"
    );
    assert_ne!(state.pose.target_pose(), initial);
    assert!(state.pose.target_pose().fov_degrees > max_fov + 10.0);

    // One per-frame resolve_camera() constrains the coalesced input into coverage.
    assert!(state.resolve_camera());
    let clamped = state.pose.current_pose();
    assert_ne!(clamped, initial);
    assert_eq!(state.pose.target_pose(), clamped);
    assert!(
        clamped.fov_degrees <= max_fov + 1e-4,
        "clamped FOV {} exceeded cap {max_fov}",
        clamped.fov_degrees
    );
    // Repeated resolve without new input is a cached no-op.
    assert!(!state.resolve_camera());

    // Framing edits (tilt/roll) before BeforeRendering must preserve pending target_pose
    // independently from current_pose rather than discarding queued input.
    let before_framing_current = state.pose.current_pose();
    state.apply_pan(30.0, -15.0, 640.0, 360.0);
    state.set_fov((max_fov - 5.0).max(20.0));
    let pending_target_before = state.pose.target_pose();
    assert_ne!(pending_target_before, before_framing_current);
    let mut tilted = state.calibration.clone().unwrap();
    tilted.framing.tilt += 0.05;
    state.apply_calibration(tilted).unwrap();
    assert_ne!(
        state.pose.target_pose(),
        state.pose.current_pose(),
        "framing edit must transform and preserve pending target_pose independently"
    );
    assert!(
        (state.pose.target_pose().fov_degrees - pending_target_before.fov_degrees).abs() < 1e-4,
        "pending target FOV must survive tilt/roll edit"
    );
}

#[test]
fn unconstrained_stop_recording_resolves_pending_input_before_trailing_frame() {
    use reco_core::session::SinkOptions;
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
    use reco_core::source::{FrameSet, Yuv420pData};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingSink(Arc<AtomicUsize>);
    impl OutputSink for CountingSink {
        fn name(&self) -> &str {
            "counting"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let Ok(gpu) = reco_core::gpu::GpuContext::new_blocking() else {
        return;
    };
    let Ok(bridge) = PreviewBridge::new(gpu, calibration(), vec![(64, 36); 2], 64, 36) else {
        return;
    };
    let mut state = AppState::new(crate::settings::GuiSettings::default());
    state.calibration = Some(calibration());
    state.use_constrained_look = false;
    state.bridge = Some(bridge);
    let make_yuv = || {
        let y_len = 64 * 36;
        let uv_len = y_len / 4;
        Arc::new(Yuv420pData {
            y: vec![180u8; y_len],
            u: vec![128u8; uv_len],
            v: vec![128u8; uv_len],
            size: (64, 36),
        })
    };
    let preview = state
        .bridge
        .as_mut()
        .unwrap()
        .session_mut()
        .prepare_preview_frame(
            FrameSet::Yuv420p(vec![make_yuv(), make_yuv()]),
            Default::default(),
            &[0, 0],
        )
        .unwrap();
    state.playback.set_preview_for_test(preview);
    assert!(state.clamp_targets());

    let recorded_frames = Arc::new(AtomicUsize::new(0));
    state
        .bridge
        .as_mut()
        .unwrap()
        .session_mut()
        .add_sink(
            Box::new(CountingSink(Arc::clone(&recorded_frames))),
            SinkOptions::inline_lossy(),
        )
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    state.recording_path = Some(dir.path().join("unconstrained-stop.mp4"));
    state.recording_clock = Some(RecordingClock::start());

    assert!(state.render_current().is_some());
    let before = state.pose.current_pose();
    state.apply_pan(45.0, -20.0, 640.0, 360.0);
    state.set_fov(52.0);
    let pending = state.pose.target_pose();
    assert_eq!(state.pose.current_pose(), before);

    std::thread::sleep(Duration::from_millis(60));
    let stop_res = state.stop_recording();
    assert!(matches!(stop_res, Some(Ok((_, 2)))));
    assert_eq!(recorded_frames.load(Ordering::SeqCst), 2);
    assert_eq!(
        state.pose.current_pose(),
        pending,
        "unconstrained trailing recording frame must resolve pending input before delivery"
    );
}

#[test]
fn event_driven_scheduler_is_idle_when_paused_and_paces_playback_to_video_fps() {
    let cal = calibration();
    let mut state = AppState::new(crate::settings::GuiSettings::default());
    state.calibration = Some(cal.clone());
    state.use_constrained_look = true;
    state.bridge = Some(cpu_stereo_bridge(cal, (640, 360)));
    assert!(state.clamp_targets());
    state.preview_dirty = false;

    let now = Instant::now();

    // 1. Paused and idle: 0 Hz wakeups (no redraw, no timer deadline).
    assert_eq!(
        state.schedule_plan(now),
        SchedulePlan {
            request_redraw: false,
            next_wake: None,
        },
        "paused idle GUI must not schedule any timer or redraw"
    );

    // 2. Interactive pan marks redraw immediately without arming a polling timer.
    state.apply_pan(25.0, -10.0, 640.0, 360.0);
    assert_eq!(
        state.schedule_plan(now),
        SchedulePlan {
            request_redraw: true,
            next_wake: None,
        }
    );
    assert!(state.resolve_camera());
    state.preview_dirty = false;
    assert_eq!(
        state.schedule_plan(now),
        SchedulePlan {
            request_redraw: false,
            next_wake: None,
        }
    );

    // 3. Toast schedules a single wakeup at its exact expiry deadline (seconds away, not 2 ms).
    let toast_id = state.toasts.push_with_ttl(
        crate::toast::Severity::Info,
        "Saved",
        "",
        Duration::from_secs(5),
    );
    let plan = state.schedule_plan(now);
    assert!(!plan.request_redraw);
    let wake = plan.next_wake.expect("toast must arm expiry deadline");
    assert!(
        wake.saturating_duration_since(now) >= Duration::from_secs(4),
        "toast wake should sleep until expiry, not poll: {:?}",
        wake.saturating_duration_since(now)
    );
    state.toasts.dismiss(toast_id);
    assert_eq!(
        state.schedule_plan(now),
        SchedulePlan {
            request_redraw: false,
            next_wake: None,
        }
    );

    // 4. Framing edit arms the deferred coverage reclamp deadline and redraws once.
    let mut tilted = state.calibration.clone().unwrap();
    tilted.framing.tilt += 0.04;
    state.apply_calibration(tilted).unwrap();
    let plan = state.schedule_plan(now);
    assert!(plan.request_redraw);
    assert_eq!(plan.next_wake, state.coverage_reclamp_after);
    state.coverage_reclamp_after = None;
    state.preview_dirty = false;

    // 5. Playback paces redraws to the video frame deadline instead of 500 Hz polling.
    state
        .playback
        .set_playing_for_test(Duration::from_secs_f64(1.0 / 30.0), Some((now, 1)), 1);
    let mid_frame = now + Duration::from_millis(10);
    let mid_plan = state.schedule_plan(mid_frame);
    assert!(
        !mid_plan.request_redraw,
        "mid-frame playback must wait until the next video frame deadline"
    );
    let due = mid_plan
        .next_wake
        .expect("playing video must schedule next frame deadline");
    let remaining = due.saturating_duration_since(mid_frame);
    assert!(
        remaining >= Duration::from_millis(20) && remaining <= Duration::from_millis(26),
        "expected ~23.3 ms until next 30 fps frame, got {remaining:?}"
    );
    // Once the deadline arrives, request a redraw immediately with no tight timer spin.
    let due_plan = state.schedule_plan(due);
    assert_eq!(
        due_plan,
        SchedulePlan {
            request_redraw: true,
            next_wake: None,
        }
    );

    // 5b. Pending seek during playback suppresses stale playback deadlines and keeps
    // a stable seek-poll deadline across unrelated redraws.
    let seek_poll_at = due + Duration::from_millis(8);
    state.playback.set_pending_seek_for_test(5, seek_poll_at);
    assert_eq!(
        state.schedule_plan(due + Duration::from_millis(3)),
        SchedulePlan {
            request_redraw: false,
            next_wake: Some(seek_poll_at),
        }
    );
    assert_eq!(
        state.schedule_plan(due + Duration::from_millis(6)),
        SchedulePlan {
            request_redraw: false,
            next_wake: Some(seek_poll_at),
        }
    );
    state
        .playback
        .set_playing_for_test(Duration::from_secs_f64(1.0 / 30.0), Some((now, 1)), 1);

    // Pausing immediately returns to 0 Hz idle.
    state.playback.pause();
    assert_eq!(
        state.schedule_plan(due),
        SchedulePlan {
            request_redraw: false,
            next_wake: None,
        }
    );

    // 6. Optional PoseControl smoothing survives resolve_camera + render_current without
    // snapping on frame 1 and requests redraws only while settling.
    state.set_fov(30.0);
    assert!(state.clamp_targets());
    state.pose.set_smoothing_seconds(0.05).unwrap();
    state.apply_pan(30.0, 0.0, 640.0, 360.0);
    let target_yaw = state.pose.target_pose().yaw;
    state.preview_dirty = false;
    assert!(state.resolve_camera());
    assert!(state.pose.is_settling());
    let first_step_yaw = state.pose.current_pose().yaw;
    assert!(
        (first_step_yaw - target_yaw).abs() > 1e-3,
        "first smoothed step must remain intermediate"
    );
    let _ = state.render_current();
    assert!(state.pose.is_settling());
    assert_eq!(state.pose.current_pose().yaw, first_step_yaw);
    assert!(state.schedule_plan(now).request_redraw);
    assert!(state.clamp_targets());
    assert!(!state.pose.is_settling());
    assert_eq!(
        state.schedule_plan(now),
        SchedulePlan {
            request_redraw: false,
            next_wake: None,
        }
    );

    // 7. Fractional timer delays round up to whole milliseconds so Slint never spins.
    assert_eq!(ceil_millis(Duration::ZERO), Duration::ZERO);
    assert_eq!(
        ceil_millis(Duration::from_micros(1)),
        Duration::from_millis(1)
    );
    assert_eq!(
        ceil_millis(Duration::from_micros(999)),
        Duration::from_millis(1)
    );
    assert_eq!(
        ceil_millis(Duration::from_millis(5)),
        Duration::from_millis(5)
    );
    assert_eq!(
        ceil_millis(Duration::from_micros(5_001)),
        Duration::from_millis(6)
    );
}

#[test]
fn paused_coverage_worker_panic_retries_once_then_surfaces_persistent_error() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let _ = slint::platform::set_platform(Box::new(HeadlessPlatform));
    let app = RecoApp::new().unwrap();
    let cal = calibration();
    let mut state = AppState::new(crate::settings::GuiSettings::default());
    state.calibration = Some(cal.clone());
    state.use_constrained_look = true;
    state.bridge = Some(cpu_stereo_bridge(cal.clone(), (640, 360)));
    assert!(state.clamp_targets());
    state.preview_dirty = false;

    let wait_for_wake = |wakes: &Arc<AtomicUsize>, target: usize| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while wakes.load(Ordering::SeqCst) < target {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for coverage worker wake #{target}"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    };

    // Part A: A transient worker panic during a paused debounced edit triggers one
    // automatic retry and installs coverage without stalling.
    let transient_calls = Arc::new(AtomicUsize::new(0));
    let transient_calls_bg = Arc::clone(&transient_calls);
    let transient_wakes = Arc::new(AtomicUsize::new(0));
    let transient_wakes_bg = Arc::clone(&transient_wakes);
    state.coverage_worker =
        coverage_worker::CoverageWorker::with_builder(Arc::new(move |cal, vp| {
            let attempt = transient_calls_bg.fetch_add(1, Ordering::SeqCst);
            if attempt == 0 {
                panic!("simulated transient coverage panic");
            }
            reco_core::session::PreparedCoverage::build(cal, vp)
        }));
    state.coverage_worker.set_wake(Arc::new(move || {
        transient_wakes_bg.fetch_add(1, Ordering::SeqCst);
    }));

    let mut tilted = cal.clone();
    tilted.framing.tilt += 0.05;
    state.apply_calibration(tilted.clone()).unwrap();
    let rev_a = state.bridge.as_ref().unwrap().session().coverage_revision();
    assert!(!state.bridge.as_ref().unwrap().session().is_coverage_ready());
    state.coverage_reclamp_after = None;
    state.preview_dirty = false;

    // Fire the debounced build while paused; attempt #1 panics and wakes the UI.
    state.schedule_coverage_build();
    wait_for_wake(&transient_wakes, 1);
    assert!(!state.poll_coverage_worker());
    assert_eq!(state.coverage_panic_retry_rev, Some(rev_a));
    assert!(
        state
            .coverage_build_requested
            .is_some_and(|(rev, _)| rev == rev_a)
    );
    assert_eq!(state.coverage_worker_failed_rev, None);

    // Retry attempt #2 succeeds and wakes the UI, restoring coverage readiness.
    wait_for_wake(&transient_wakes, 2);
    assert!(state.poll_coverage_worker());
    assert_eq!(transient_calls.load(Ordering::SeqCst), 2);
    assert!(state.bridge.as_ref().unwrap().session().is_coverage_ready());
    assert!(state.can_deliver_recording_frame());
    assert!(state.preview_dirty);
    assert_eq!(state.coverage_panic_retry_rev, None);
    assert_eq!(state.coverage_worker_failed_rev, None);

    // Part B: Repeated panics stop after the single bounded retry and surface a
    // persistent error instead of looping or silently stalling.
    let fatal_calls = Arc::new(AtomicUsize::new(0));
    let fatal_calls_bg = Arc::clone(&fatal_calls);
    let fatal_wakes = Arc::new(AtomicUsize::new(0));
    let fatal_wakes_bg = Arc::clone(&fatal_wakes);
    state.coverage_worker =
        coverage_worker::CoverageWorker::with_builder(Arc::new(move |_cal, _vp| {
            fatal_calls_bg.fetch_add(1, Ordering::SeqCst);
            panic!("simulated persistent coverage panic");
        }));
    state.coverage_worker.set_wake(Arc::new(move || {
        fatal_wakes_bg.fetch_add(1, Ordering::SeqCst);
    }));

    tilted.framing.tilt += 0.05;
    state.apply_calibration(tilted.clone()).unwrap();
    let rev_b = state.bridge.as_ref().unwrap().session().coverage_revision();
    state.coverage_reclamp_after = None;
    state.preview_dirty = false;

    state.schedule_coverage_build();
    wait_for_wake(&fatal_wakes, 1);
    assert!(!state.poll_coverage_worker());
    assert_eq!(state.coverage_panic_retry_rev, Some(rev_b));

    wait_for_wake(&fatal_wakes, 2);
    assert!(!state.poll_coverage_worker());
    assert_eq!(fatal_calls.load(Ordering::SeqCst), 2);
    assert_eq!(state.coverage_worker_failed_rev, Some(rev_b));
    assert!(state.coverage_error_reported);
    assert!(state.preview_dirty);
    assert!(!state.can_deliver_recording_frame());

    // Further schedule calls for the same revision must not respawn in a loop.
    state.schedule_coverage_build();
    assert_eq!(state.coverage_build_requested, None);
    assert_eq!(fatal_calls.load(Ordering::SeqCst), 2);

    // UI receives both the error toast and the persistent status bar message.
    state.sync_coverage_status(&app);
    state.sync_toasts_if_dirty(&app);
    assert!(
        app.get_status_text().contains("Coverage unavailable"),
        "persistent status bar must report worker failure: {}",
        app.get_status_text()
    );
    let toast = app
        .get_toasts()
        .row_data(0)
        .expect("error toast must be published on repeated worker panic");
    assert_eq!(toast.title, "Coverage unavailable");
    assert_eq!(toast.severity, "error");

    // Part C: Subsequent resize recovery clears the worker-owned status message.
    state.coverage_worker = coverage_worker::CoverageWorker::new();
    state.bridge.as_mut().unwrap().resize(800, 450).unwrap();
    state.invalidate_coverage_state();
    assert!(state.clamp_targets());
    assert!(state.bridge.as_ref().unwrap().session().is_coverage_ready());
    state.sync_coverage_status(&app);
    assert_eq!(
        app.get_status_text().as_str(),
        "",
        "worker crash status text must clear after resize recovery"
    );

    // Part D: A superseded panic from revision C must never consume revision D's retry budget.
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
    let stale_calls = Arc::new(AtomicUsize::new(0));
    let stale_calls_bg = Arc::clone(&stale_calls);
    let stale_wakes = Arc::new(AtomicUsize::new(0));
    let stale_wakes_bg = Arc::clone(&stale_wakes);
    state.coverage_worker =
        coverage_worker::CoverageWorker::with_builder(Arc::new(move |cal, vp| {
            let attempt = stale_calls_bg.fetch_add(1, Ordering::SeqCst);
            if attempt == 0 {
                // Revision C blocks until superseded by revision D, then panics.
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
                panic!("stale revision C panic");
            }
            if attempt == 1 {
                // Revision D's first attempt suffers a transient panic; it must still
                // get its own retry instead of being locked out by revision C's stale panic.
                panic!("transient revision D panic");
            }
            reco_core::session::PreparedCoverage::build(cal, vp)
        }));
    state.coverage_worker.set_wake(Arc::new(move || {
        stale_wakes_bg.fetch_add(1, Ordering::SeqCst);
    }));

    // Start revision C build and wait until it is actively running on the worker thread.
    tilted.framing.tilt += 0.03;
    state.apply_calibration(tilted.clone()).unwrap();
    state.coverage_reclamp_after = None;
    state.schedule_coverage_build();
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("worker entered revision C");

    // Supersede with revision D while revision C is still in flight, then let C panic.
    tilted.framing.tilt += 0.03;
    state.apply_calibration(tilted).unwrap();
    let rev_d = state.bridge.as_ref().unwrap().session().coverage_revision();
    state.coverage_reclamp_after = None;
    let _ = release_tx.send(());

    // Wait for C's stale panic to unwind, then verify polling ignores it cleanly.
    let deadline = Instant::now() + Duration::from_secs(5);
    while state.coverage_worker.is_worker_alive_for_test() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(!state.poll_coverage_worker());
    assert_eq!(state.coverage_panic_retry_rev, None);
    assert_eq!(state.coverage_worker_failed_rev, None);

    // Now schedule revision D: its first attempt panics, retries once, and succeeds.
    let wakes_before_d = stale_wakes.load(Ordering::SeqCst);
    state.schedule_coverage_build();
    wait_for_wake(&stale_wakes, wakes_before_d + 1);
    assert!(!state.poll_coverage_worker());
    assert_eq!(state.coverage_panic_retry_rev, Some(rev_d));
    assert_eq!(state.coverage_worker_failed_rev, None);

    wait_for_wake(&stale_wakes, wakes_before_d + 2);
    assert!(state.poll_coverage_worker());
    assert_eq!(stale_calls.load(Ordering::SeqCst), 3);
    assert!(state.bridge.as_ref().unwrap().session().is_coverage_ready());
    assert!(state.can_deliver_recording_frame());
}

#[test]
fn calibration_inputs_preserves_chained_segments_and_falls_back_to_single_paths() {
    let mut state = AppState::new(Default::default());
    assert!(state.calibration_inputs().is_none());

    state.left_input = Some(chained(vec!["L1.mp4".into(), "L2.mp4".into()]));
    assert!(state.calibration_inputs().is_none());

    state.right_input = Some(chained(vec![
        "R1.mp4".into(),
        "R2.mp4".into(),
        "R3.mp4".into(),
    ]));
    let (left, right) = state.calibration_inputs().expect("both inputs present");
    assert_eq!(
        left.segments(),
        &[PathBuf::from("L1.mp4"), PathBuf::from("L2.mp4")]
    );
    assert_eq!(
        right.segments(),
        &[
            PathBuf::from("R1.mp4"),
            PathBuf::from("R2.mp4"),
            PathBuf::from("R3.mp4"),
        ]
    );

    // Fallback to single left_path / right_path when FileInput slots are unset.
    let mut fallback_state = AppState::new(Default::default());
    fallback_state.left_path = Some(PathBuf::from("left.mp4"));
    fallback_state.right_path = Some(PathBuf::from("right.mp4"));
    let (l, r) = fallback_state.calibration_inputs().expect("fallback paths");
    assert_eq!(l.segments(), &[PathBuf::from("left.mp4")]);
    assert_eq!(r.segments(), &[PathBuf::from("right.mp4")]);
}
