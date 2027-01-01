//! Four rig-space field corners edited in the displayed, framed panorama.

use super::{AppState, PreviewBookmark, RecoApp};
use reco_core::{
    calibration::FieldCorners,
    geometry::RenderPose,
    projection::{RigPoint, SourcePoint},
    render::viewport::ViewportSize,
};
use slint::{ComponentHandle, Model};
use std::{cell::RefCell, fmt::Write, rc::Rc};

pub(super) struct FieldEditor {
    bookmark: PreviewBookmark,
    corners: Vec<RigPoint>,
    far_mid: Option<SourcePoint>,
    near_mid: Option<SourcePoint>,
    preserve_persisted_order: bool,
}

impl FieldEditor {
    fn region(&self) -> Result<FieldCorners, String> {
        let corners: [RigPoint; 4] = self.corners.as_slice().try_into().map_err(|_| {
            format!(
                "Select {} more corners around the field",
                4 - self.corners.len()
            )
        })?;
        let validate_roi = |corners: [RigPoint; 4]| -> Result<FieldCorners, String> {
            let roi = FieldCorners {
                corners,
                far_mid: self.far_mid,
                near_mid: self.near_mid,
            };
            let mut cal = self.bookmark.calibration.clone();
            cal.field_corners = Some(roi.clone());
            cal.field_boundary().map_err(|e| e.to_string())?;
            Ok(roi)
        };
        if !self.preserve_persisted_order {
            let canonical = self
                .bookmark
                .calibration
                .canonicalize_field_corners(corners)
                .unwrap_or(corners);
            return validate_roi(canonical);
        }
        // Preserve established corner identities on persisted fields even if framing yaw
        // changed; only re-canonicalize if dragging crossed the cycle.
        match validate_roi(corners) {
            Ok(roi) => Ok(roi),
            Err(err) => self
                .bookmark
                .calibration
                .canonicalize_field_corners(corners)
                .map_or(Err(err), validate_roi),
        }
    }

    fn place(&mut self, view: (ViewportSize, RenderPose), index: i32, p: [f64; 2]) -> bool {
        let Some(point) = self.bookmark.calibration.pick_rig_point(&view.0, view.1, p) else {
            return false;
        };
        if index < 0 && self.corners.len() < 4 {
            self.corners.push(point);
            if let Ok(arr) = <[RigPoint; 4]>::try_from(self.corners.as_slice())
                && let Some(ordered) = self.bookmark.calibration.canonicalize_field_corners(arr)
            {
                self.corners = ordered.to_vec();
            }
        } else if let Some(corner) = self.corners.get_mut(index as usize) {
            *corner = point;
        } else {
            return false;
        }
        true
    }
}

pub(super) fn sync(state: &mut AppState, app: &RecoApp) {
    if state
        .field_editor
        .as_ref()
        .is_some_and(|e| !e.bookmark.matches(state))
    {
        state.field_editor = None;
    }
    let editor = state.field_editor.as_ref();
    app.set_field_editing(editor.is_some());
    app.set_has_roi(
        state
            .calibration
            .as_ref()
            .is_some_and(|c| c.field_corners.is_some()),
    );
    let region = editor.map(FieldEditor::region);
    app.set_field_can_apply(region.as_ref().is_some_and(Result::is_ok));
    app.set_field_corner_count(editor.map_or(0, |e| e.corners.len() as i32));
    app.set_field_message(
        region
            .as_ref()
            .map_or_else(String::new, |result| match result {
                Ok(_) => "Drag corners to adjust. Drag elsewhere to pan; scroll to zoom.".into(),
                Err(error) => error.clone(),
            })
            .into(),
    );
    if editor.is_none() {
        if app.get_roi_points_x().row_count() != 0 {
            app.set_roi_points_x(Default::default());
            app.set_roi_points_y(Default::default());
        }
        if !app.get_field_outline().is_empty() {
            app.set_field_outline("".into());
        }
        return;
    }
    let mut xs = vec![];
    let mut ys = vec![];
    let mut path = String::new();
    if let Some(cal) = &state.calibration
        && let Some((size, pose)) = state.displayed_view.clone()
        && !state.lens_preview_active
    {
        let corners = editor
            .map(|e| e.corners.as_slice())
            .or_else(|| cal.field_corners.as_ref().map(|r| r.corners.as_slice()))
            .unwrap_or(&[]);
        for corner in corners {
            let p = cal
                .project_rig_point(*corner, &size, pose)
                .ok()
                .flatten()
                .unwrap_or([-1.0; 2]);
            xs.push(p[0] as f32);
            ys.push(p[1] as f32);
        }
        let mut draft = cal.clone();
        draft.field_corners = region.and_then(Result::ok);
        if let Ok(Some(boundary)) = draft.field_boundary() {
            let points = boundary.outline(cal, &size, pose);
            for (i, p) in points.iter().enumerate() {
                let _ = write!(
                    path,
                    "{} {} {} ",
                    if i == 0 { "M" } else { "L" },
                    p[0] * f64::from(size.width),
                    p[1] * f64::from(size.height)
                );
            }
            if !points.is_empty() {
                path.push('Z');
            }
        }
    }
    app.set_roi_points_x(slint::ModelRc::new(slint::VecModel::from(xs)));
    app.set_roi_points_y(slint::ModelRc::new(slint::VecModel::from(ys)));
    app.set_field_outline(path.into());
}

pub(super) fn install(app: &RecoApp, state: &Rc<RefCell<AppState>>) {
    let weak = app.as_weak();
    app.on_hit_field_corner(move |x, y, width, height| {
        let Some(app) = weak.upgrade() else {
            return -1;
        };
        let xs = app.get_roi_points_x();
        let ys = app.get_roi_points_y();
        (0..xs.row_count())
            .find(|&i| {
                let px = xs.row_data(i).unwrap_or(-1.0);
                let py = ys.row_data(i).unwrap_or(-1.0);
                (0.0..=1.0).contains(&px)
                    && (0.0..=1.0).contains(&py)
                    && ((px - x) * width).hypot((py - y) * height) <= 14.0
            })
            .map_or(-1, |i| i as i32)
    });
    let weak = app.as_weak();
    let shared = state.clone();
    app.on_edit_field(move || {
        let Some(app) = weak.upgrade() else {
            return;
        };
        let mut state = shared.borrow_mut();
        if state.is_recording()
            || app.get_export_in_progress()
            || app.get_calibrating()
            || state.displayed_view.is_none()
        {
            return;
        }
        let Some(bookmark) = PreviewBookmark::capture(&state) else {
            return;
        };
        let (corners, far_mid, near_mid, preserve_persisted_order) = bookmark
            .calibration
            .field_corners
            .as_ref()
            .map(|r| (r.corners.to_vec(), r.far_mid, r.near_mid, true))
            .unwrap_or_else(|| (Vec::new(), None, None, false));
        state.playback.pause();
        app.set_playing(false);
        state.lens_preview_active = false;
        app.set_lens_preview_active(false);
        state.preview_dirty = true;
        state.field_editor = Some(FieldEditor {
            bookmark,
            corners,
            far_mid,
            near_mid,
            preserve_persisted_order,
        });
        sync(&mut state, &app);
        state.sync_schedule();
    });
    let weak = app.as_weak();
    let shared = state.clone();
    app.on_place_field_corner(move |index, x, y| {
        let Some(app) = weak.upgrade() else {
            return;
        };
        let mut state = shared.borrow_mut();
        if state
            .field_editor
            .as_ref()
            .is_some_and(|e| !e.bookmark.matches(&state))
        {
            state.field_editor = None;
        }
        if let Some(view) = state.displayed_view.clone()
            && let Some(editor) = &mut state.field_editor
        {
            let placed = editor.place(view, index, [f64::from(x), f64::from(y)]);
            sync(&mut state, &app);
            if !placed {
                app.set_field_message("Choose a point inside the preview viewport".into());
            }
        }
    });
    let weak = app.as_weak();
    let shared = state.clone();
    app.on_finish_field(move |apply| {
        let Some(app) = weak.upgrade() else {
            return;
        };
        let mut state = shared.borrow_mut();
        if apply {
            let roi = state
                .field_editor
                .as_ref()
                .filter(|e| e.bookmark.matches(&state))
                .and_then(|e| e.region().ok());
            let Some(roi) = roi else {
                sync(&mut state, &app);
                return;
            };
            if !state.edit_calibration(&app, |c| c.field_corners = Some(roi)) {
                return;
            }
        }
        state.field_editor = None;
        sync(&mut state, &app);
    });
    let weak = app.as_weak();
    let shared = state.clone();
    app.on_reset_field_draft(move || {
        let Some(app) = weak.upgrade() else {
            return;
        };
        let mut state = shared.borrow_mut();
        if let Some(editor) = &mut state.field_editor {
            editor.corners.clear();
            editor.far_mid = None;
            editor.near_mid = None;
            editor.preserve_persisted_order = false;
        }
        sync(&mut state, &app);
    });
    let weak = app.as_weak();
    let shared = state.clone();
    app.on_remove_field(move || {
        let Some(app) = weak.upgrade() else {
            return;
        };
        let mut state = shared.borrow_mut();
        state.edit_calibration(&app, |c| c.field_corners = None);
        sync(&mut state, &app);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::{
        calibration::{Calibration, Framing, Lens},
        geometry::WorldPose,
        projection::Cylinder,
    };
    use slint::platform::{
        Platform, WindowAdapter,
        software_renderer::{MinimalSoftwareWindow, RepaintBufferType},
    };

    struct Headless;
    impl Platform for Headless {
        fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, slint::PlatformError> {
            Ok(MinimalSoftwareWindow::new(RepaintBufferType::ReusedBuffer))
        }
    }

    fn editor() -> (RecoApp, Rc<RefCell<AppState>>) {
        slint::platform::set_platform(Box::new(Headless)).unwrap();
        let app = RecoApp::new().unwrap();
        let mut state = AppState::new(Default::default());
        let cal = Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Cylinder::default(),
            Framing {
                yaw: 0.0,
                tilt: 0.1,
                roll: -0.15,
            },
        );
        let pose = cal.world_to_render_pose(WorldPose {
            yaw: 0.2,
            pitch: 0.0,
            fov_degrees: 55.0,
        });
        state.pose.set_pose(pose);
        state.displayed_view = Some((
            ViewportSize {
                width: 1280,
                height: 720,
            },
            pose,
        ));
        state.calibration = Some(cal);
        state.left_input = Some(reco_io::FileInput::single("panorama.mp4"));
        let shared = Rc::new(RefCell::new(state));
        install(&app, &shared);
        (app, shared)
    }

    fn place_four(app: &RecoApp) {
        for [x, y] in [[0.3, 0.35], [0.7, 0.35], [0.7, 0.65], [0.3, 0.65]] {
            app.invoke_place_field_corner(-1, x, y);
        }
    }

    #[test]
    fn draft_apply_cancel_and_explicit_save_preserve_the_framed_view() {
        let (app, state) = editor();
        let original = state.borrow().calibration.clone().unwrap();
        let pose = state.borrow().pose.current_pose();
        app.invoke_edit_field();
        assert!(app.get_field_editing());
        place_four(&app);
        assert!(app.get_field_can_apply());
        assert_eq!(app.get_field_corner_count(), 4);
        assert!(!app.get_cal_dirty());
        assert_eq!(state.borrow().calibration.as_ref(), Some(&original));
        assert_eq!(state.borrow().pose.current_pose(), pose);
        app.invoke_finish_field(false);
        assert!(!app.get_field_editing());
        assert_eq!(state.borrow().calibration.as_ref(), Some(&original));
        app.invoke_edit_field();
        place_four(&app);
        app.invoke_finish_field(true);
        assert!(app.get_has_roi());
        assert!(app.get_cal_dirty());
        assert!(!app.get_field_editing());
        assert_eq!(state.borrow().pose.current_pose(), pose);
        let path = std::env::temp_dir().join(format!("reco-corners-{}.json", uuid::Uuid::new_v4()));
        state.borrow_mut().calibration_path = Some(path.clone());
        state.borrow_mut().save_calibration().unwrap();
        assert_eq!(
            Calibration::from_file(&path).unwrap(),
            state.borrow().calibration.clone().unwrap()
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn unordered_corners_canonicalize_to_far_left_clockwise_order() {
        let (app, state) = editor();
        app.invoke_edit_field();
        // Click BL, TL, BR, TR out of order; 4th placement canonicalizes to [FL, FR, NR, NL].
        for [x, y] in [[0.3, 0.65], [0.3, 0.35], [0.7, 0.65], [0.7, 0.35]] {
            app.invoke_place_field_corner(-1, x, y);
        }
        assert!(app.get_field_can_apply());
        assert!(!app.get_field_outline().is_empty());
        let xs: Vec<f32> = (0..4)
            .map(|i| app.get_roi_points_x().row_data(i).unwrap())
            .collect();
        let ys: Vec<f32> = (0..4)
            .map(|i| app.get_roi_points_y().row_data(i).unwrap())
            .collect();
        for (i, [ex, ey]) in [[0.3, 0.35], [0.7, 0.35], [0.7, 0.65], [0.3, 0.65]]
            .into_iter()
            .enumerate()
        {
            assert!((xs[i] - ex).abs() < 1e-4 && (ys[i] - ey).abs() < 1e-4);
        }
        let selected = state
            .borrow()
            .field_editor
            .as_ref()
            .unwrap()
            .corners
            .clone();
        app.invoke_finish_field(true);
        assert!(!app.get_field_editing());
        let state = state.borrow();
        let cal = state.calibration.as_ref().unwrap();
        assert_eq!(
            cal.field_corners.as_ref().unwrap().corners.as_slice(),
            selected.as_slice()
        );
        cal.validate().unwrap();
    }

    #[test]
    fn off_texture_corners_pick_rig_rays_and_apply_cleanly() {
        let (app, state) = editor();
        {
            let mut s = state.borrow_mut();
            let cal = Calibration::new(
                vec![Lens::flat(3840, 2160)],
                Cylinder::symmetric_deg(120.0, 20.0),
                Framing::default(),
            );
            let pose = RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 90.0,
            };
            s.calibration = Some(cal);
            s.pose.set_pose(pose);
            s.displayed_view = Some((
                ViewportSize {
                    width: 1280,
                    height: 720,
                },
                pose,
            ));
        }
        app.invoke_edit_field();
        // Far corners on texture, near corners below the 20° cylinder in black canvas.
        for [x, y] in [[0.25, 0.5], [0.75, 0.5], [0.85, 0.95], [0.15, 0.95]] {
            app.invoke_place_field_corner(-1, x, y);
        }
        assert!(app.get_field_can_apply());
        assert!(!app.get_field_outline().is_empty());
        {
            let s = state.borrow();
            let corners = &s.field_editor.as_ref().unwrap().corners;
            assert!(matches!(corners[0], RigPoint::Source(_)));
            assert!(matches!(corners[1], RigPoint::Source(_)));
            assert!(matches!(corners[2], RigPoint::Ray(_)));
            assert!(matches!(corners[3], RigPoint::Ray(_)));
        }
        // Drag an off-texture corner and verify it updates cleanly.
        app.invoke_place_field_corner(2, 0.82, 0.92);
        assert!((app.get_roi_points_x().row_data(2).unwrap() - 0.82).abs() < 1e-4);
        assert!((app.get_roi_points_y().row_data(2).unwrap() - 0.92).abs() < 1e-4);
        app.invoke_finish_field(true);
        assert!(!app.get_field_editing());
        assert!(app.get_has_roi());
        state
            .borrow()
            .calibration
            .as_ref()
            .unwrap()
            .validate()
            .unwrap();
    }

    #[test]
    fn unsupported_and_interior_corners_never_change_the_accepted_region() {
        let (app, state) = editor();
        app.invoke_edit_field();
        app.invoke_place_field_corner(-1, -0.1, 0.5);
        assert_eq!(app.get_field_corner_count(), 0);
        app.invoke_place_field_corner(-1, 0.5, f32::NAN);
        assert_eq!(app.get_field_corner_count(), 0);
        for [x, y] in [[0.55, 0.55], [0.7, 0.65], [0.7, 0.35], [0.3, 0.65]] {
            app.invoke_place_field_corner(-1, x, y);
        }
        assert!(!app.get_field_can_apply());
        app.invoke_finish_field(true);
        assert!(app.get_field_editing());
        assert!(
            state
                .borrow()
                .calibration
                .as_ref()
                .unwrap()
                .field_corners
                .is_none()
        );
        app.invoke_reset_field_draft();
        place_four(&app);
        assert!(app.get_field_can_apply());
        state
            .borrow_mut()
            .calibration
            .as_mut()
            .unwrap()
            .framing
            .roll += 0.1;
        app.invoke_finish_field(true);
        assert!(!app.get_field_editing());
        assert!(
            state
                .borrow()
                .calibration
                .as_ref()
                .unwrap()
                .field_corners
                .is_none()
        );
    }

    #[test]
    fn handle_drag_uses_displayed_pose_and_source_anchors_survive_zoom() {
        let (app, state) = editor();
        app.invoke_edit_field();
        place_four(&app);
        assert_eq!(app.invoke_hit_field_corner(0.3, 0.35, 800.0, 450.0), 0);
        assert_eq!(app.invoke_hit_field_corner(0.5, 0.5, 800.0, 450.0), -1);
        // A newer requested pose must not be used until its image is displayed.
        state.borrow_mut().pose.set_pose(RenderPose {
            yaw: -0.3,
            pitch: 0.0,
            fov_degrees: 40.0,
        });
        app.invoke_place_field_corner(0, 0.32, 0.36);
        assert!((app.get_roi_points_x().row_data(0).unwrap() - 0.32).abs() < 1e-5);
        let before = state
            .borrow()
            .field_editor
            .as_ref()
            .unwrap()
            .corners
            .clone();
        let mut state = state.borrow_mut();
        state.displayed_view.as_mut().unwrap().1.fov_degrees = 45.0;
        sync(&mut state, &app);
        assert_eq!(state.field_editor.as_ref().unwrap().corners, before);
        assert!((app.get_roi_points_x().row_data(0).unwrap() - 0.32).abs() > 0.01);
    }

    #[test]
    fn open_and_apply_preserves_persisted_touchline_midpoints() {
        let (app, state) = editor();
        let (size, pose) = state.borrow().displayed_view.clone().unwrap();
        let expected = {
            let mut s = state.borrow_mut();
            let cal = s.calibration.as_mut().unwrap();
            let fc = FieldCorners {
                corners: [[0.3, 0.35], [0.7, 0.35], [0.7, 0.65], [0.3, 0.65]]
                    .map(|p| cal.pick_rig_point(&size, pose, p).unwrap()),
                far_mid: Some(cal.pick_source_point(&size, pose, [0.5, 0.35]).unwrap()),
                near_mid: Some(cal.pick_source_point(&size, pose, [0.5, 0.65]).unwrap()),
            };
            cal.field_corners = Some(fc.clone());
            cal.validate().unwrap();
            fc
        };

        app.invoke_edit_field();
        assert!(app.get_field_can_apply());
        app.invoke_finish_field(true);
        assert!(!app.get_field_editing());
        assert_eq!(
            state.borrow().calibration.as_ref().unwrap().field_corners,
            Some(expected)
        );
    }

    #[test]
    fn dragging_invalid_unordered_draft_recovers_canonical_region_without_shifting_handle() {
        let (app, state) = editor();
        app.invoke_edit_field();
        // Place TL, BR, TR, and a point strictly inside triangle (TL, TR, BR) -> non-convex draft stays in placement order.
        for [x, y] in [[0.3, 0.35], [0.7, 0.65], [0.7, 0.35], [0.6, 0.45]] {
            app.invoke_place_field_corner(-1, x, y);
        }
        assert!(!app.get_field_can_apply());
        assert!(app.get_field_outline().is_empty());

        // Drag handle 3 (the interior point) to BL -> recovers canonical region while handle 3 stays at BL.
        app.invoke_place_field_corner(3, 0.3, 0.65);
        assert!(app.get_field_can_apply());
        assert!(!app.get_field_outline().is_empty());
        assert!((app.get_roi_points_x().row_data(3).unwrap() - 0.3).abs() < 1e-4);
        assert!((app.get_roi_points_y().row_data(3).unwrap() - 0.65).abs() < 1e-4);

        let (size, pose) = state.borrow().displayed_view.clone().unwrap();
        app.invoke_finish_field(true);
        assert!(!app.get_field_editing());
        let s = state.borrow();
        let cal = s.calibration.as_ref().unwrap();
        cal.validate().unwrap();
        let saved = cal.field_corners.as_ref().unwrap().corners;
        for (corner, [ex, ey]) in
            saved
                .iter()
                .zip([[0.3, 0.35], [0.7, 0.35], [0.7, 0.65], [0.3, 0.65]])
        {
            let p = cal
                .project_rig_point(*corner, &size, pose)
                .unwrap()
                .unwrap();
            assert!((p[0] - ex).abs() < 1e-4 && (p[1] - ey).abs() < 1e-4);
        }
    }

    #[test]
    fn dragging_rotated_cycle_draft_canonicalizes_to_far_left_order() {
        let (app, state) = editor();
        app.invoke_edit_field();
        // Place TR, BR, BL, and an interior point inside (TR, BR, BL) -> invalid draft stays in placement order.
        for [x, y] in [[0.7, 0.35], [0.7, 0.65], [0.3, 0.65], [0.6, 0.55]] {
            app.invoke_place_field_corner(-1, x, y);
        }
        assert!(!app.get_field_can_apply());

        // Drag handle 3 (interior) to TL -> stored order is cyclically rotated [TR, BR, BL, TL],
        // yet handle 3 stays at TL and region()/Apply canonicalize to [TL, TR, BR, BL].
        app.invoke_place_field_corner(3, 0.3, 0.35);
        assert!(app.get_field_can_apply());
        assert!((app.get_roi_points_x().row_data(3).unwrap() - 0.3).abs() < 1e-4);
        assert!((app.get_roi_points_y().row_data(3).unwrap() - 0.35).abs() < 1e-4);

        let (size, pose) = state.borrow().displayed_view.clone().unwrap();
        app.invoke_finish_field(true);
        assert!(!app.get_field_editing());
        let s = state.borrow();
        let cal = s.calibration.as_ref().unwrap();
        cal.validate().unwrap();
        let saved = cal.field_corners.as_ref().unwrap().corners;
        for (corner, [ex, ey]) in
            saved
                .iter()
                .zip([[0.3, 0.35], [0.7, 0.35], [0.7, 0.65], [0.3, 0.65]])
        {
            let p = cal
                .project_rig_point(*corner, &size, pose)
                .unwrap()
                .unwrap();
            assert!((p[0] - ex).abs() < 1e-4 && (p[1] - ey).abs() < 1e-4);
        }
    }

    #[test]
    fn open_and_apply_preserves_corner_order_after_yaw_rotation() {
        let (app, state) = editor();
        let make_ray = |x: f64, y: f64, z: f64| {
            let n = (x * x + y * y + z * z).sqrt();
            RigPoint::Ray([x / n, y / n, z / n])
        };
        // Ground-plane pitch under level framing; rotating framing yaw by +90° must not
        // relabel the established corners or break persisted touchline midpoints on Apply.
        let persisted = FieldCorners {
            corners: [
                make_ray(-50.0, -6.0, -70.0),
                make_ray(50.0, -6.0, -70.0),
                make_ray(50.0, -6.0, -5.0),
                make_ray(-50.0, -6.0, -5.0),
            ],
            far_mid: Some(SourcePoint {
                camera: 0,
                position: [0.5, 0.45],
            }),
            near_mid: Some(SourcePoint {
                camera: 0,
                position: [0.5, 0.65],
            }),
        };
        {
            let mut s = state.borrow_mut();
            let cal = s.calibration.as_mut().unwrap();
            cal.framing = Framing {
                yaw: std::f64::consts::FRAC_PI_2,
                tilt: 0.0,
                roll: 0.0,
            };
            cal.field_corners = Some(persisted.clone());
            cal.validate().unwrap();
        }

        app.invoke_edit_field();
        assert!(app.get_field_can_apply());
        app.invoke_finish_field(true);
        assert!(!app.get_field_editing());
        assert_eq!(
            state.borrow().calibration.as_ref().unwrap().field_corners,
            Some(persisted)
        );
    }
}
