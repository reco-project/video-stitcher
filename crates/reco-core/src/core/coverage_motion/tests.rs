//! CPU presentation, cache ownership and invalidation regressions.

use super::*;
use crate::calibration::{Calibration, Framing, Lens};
use crate::render::viewport::ViewportSize;
use crate::stitch::{CpuExecutor, Executor};

#[test]
fn render_pose_round_trip_preserves_world_direction_and_fov() {
    let mut core = core();
    for (tilt, roll) in [(0.0, 0.0), (0.2, -0.1), (-0.3, 0.25)] {
        core.edit_calibration(|cal| {
            cal.framing.tilt = tilt;
            cal.framing.roll = roll;
        })
        .unwrap();
        for yaw in [-1.0, 0.0, 0.7] {
            for pitch in [-0.4, 0.0, 0.5] {
                let world = WorldPose {
                    yaw,
                    pitch,
                    fov_degrees: 37.0,
                };
                let result = core
                    .calibration()
                    .render_to_world_pose(core.calibration().world_to_render_pose(world));
                assert!((result.yaw - yaw).abs() < 1e-5);
                assert!((result.pitch - pitch).abs() < 1e-5);
                assert_eq!(result.fov_degrees, world.fov_degrees);
            }
        }
    }
}

fn core() -> StitchCore {
    let cal = Calibration::new(
        vec![Lens::flat(3840, 2000)],
        crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    let executor = {
        let source_sizes = vec![(64, 32); cal.projection.camera_count()];
        CpuExecutor::new(
            cal,
            ViewportSize {
                width: 160,
                height: 90,
            },
            source_sizes,
            false,
        )
    }
    .unwrap();
    StitchCore::new(Executor::Cpu(Box::new(executor))).unwrap()
}

fn assert_border_supported(core: &StitchCore, render: RenderPose) {
    let size = core.executor.viewport_size();
    let maps = core.calibration().surface_maps(size, render);
    for i in 0..=128 {
        let t = -1.0 + i as f64 / 64.0;
        for point in [[t, -1.0], [t, 1.0], [-1.0, t], [1.0, t]] {
            assert!(
                maps.iter().any(|(map, _)| map.sample_uv(point).is_some()),
                "{render:?}: {point:?}"
            );
        }
    }
}

#[test]
fn manual_input_is_immediate_and_does_not_advance_tracking() {
    let mut core = core();
    core.prepare_coverage().unwrap();
    let start = RenderPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 30.0,
    };
    let world_start = core.calibration().render_to_world_pose(start);
    let tracking = core.advance_pose(world_start, 17, 1.0 / 30.0).unwrap();
    let requested = RenderPose { yaw: 0.3, ..start };
    assert_eq!(
        core.constrain_render_pose(start, requested).unwrap(),
        requested
    );
    assert_eq!(core.current_pose(), tracking);
    assert!(core.advance_pose(world_start, 18, 1.0 / 30.0).is_ok());
    core.set_constrained_look(false);
    let outside = RenderPose { yaw: 2.0, ..start };
    assert_eq!(
        core.constrain_render_pose(requested, outside).unwrap(),
        outside
    );
    assert!(
        core.constrain_render_pose(
            outside,
            RenderPose {
                yaw: f32::NAN,
                ..start
            }
        )
        .is_err()
    );
}

#[test]
fn manual_drag_release_zoom_and_resize_keep_render_space_and_support() {
    let mut core = core();
    core.edit_calibration(|cal| {
        cal.framing.tilt = 0.12;
        cal.framing.roll = -0.09;
    })
    .unwrap();
    let cap = core.prepare_coverage().unwrap();
    let start = RenderPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: cap,
    };
    let mut p = core.constrain_render_pose(start, start).unwrap();
    for i in 0..900 {
        if i == 450 {
            assert_eq!(core.resize(90, 160), Some((90, 160)));
        }
        let angle = i as f32 * 0.019;
        let request = RenderPose {
            yaw: p.yaw + 0.025 * angle.cos(),
            pitch: p.pitch + 0.012 * angle.sin(),
            fov_degrees: if i % 60 < 30 {
                p.fov_degrees
            } else {
                p.fov_degrees + 0.3
            },
        };
        p = core.constrain_render_pose(p, request).unwrap();
        assert_border_supported(&core, p);
        let released = core.constrain_render_pose(p, p).unwrap();
        assert_eq!(released, p, "release drift at {i}");
    }
}

#[test]
fn fixed_rate_presentation_is_idempotent_and_keeps_requests_separate() {
    let mut core = core();
    let cap = core.prepare_coverage().unwrap();
    let requested = WorldPose {
        yaw: -0.7,
        pitch: 0.0,
        fov_degrees: 100.0,
    };
    core.requested_world_pose = requested;
    let mut previous = core.advance_pose(requested, 0, 1.0 / 30.0).unwrap();
    for index in 1..=900 {
        let target = WorldPose {
            yaw: if index < 450 { 0.7 } else { -0.7 },
            ..requested
        };
        let pose = core.advance_pose(target, index, 1.0 / 30.0).unwrap();
        assert_eq!(pose.fov_degrees, cap);
        assert!((pose.yaw - previous.yaw).hypot(pose.pitch - previous.pitch) <= 0.9 / 30.0 + 1e-6);
        assert_eq!(core.advance_pose(target, index, 1.0 / 30.0).unwrap(), pose);
        assert_eq!(core.current_pose(), pose);
        assert_eq!(core.requested_world_pose, requested);
        previous = pose;
    }
    assert!(previous.yaw < -0.35, "{previous:?}");
    assert_border_supported(&core, previous);
    assert!(core.advance_pose(requested, 902, 1.0 / 30.0).is_err());
    assert_eq!(core.current_pose(), previous);
    assert!(
        core.advance_pose(
            WorldPose {
                yaw: f32::NAN,
                ..requested
            },
            901,
            1.0 / 30.0
        )
        .is_err()
    );
    assert!(core.advance_pose(requested, 901, 1.0 / 30.0).is_ok());
}

#[test]
fn reconfiguration_and_geometry_edits_are_transactional() {
    let mut core = core();
    core.prepare_coverage().unwrap();
    let request = WorldPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 50.0,
    };
    let first = core.advance_pose(request, 0, 1.0 / 30.0).unwrap();
    assert!(core.advance_pose(request, 1, f32::NAN).is_err());
    assert_eq!(core.current_pose(), first);
    core.prepare_coverage().unwrap();
    assert_eq!(core.resize(0, 100), None);
    assert_eq!(core.current_pose(), first);
    assert_eq!(core.resize(90, 160), Some((90, 160)));
    let resized = core.advance_pose(request, 10, 1.0 / 30.0).unwrap();
    assert!(resized.fov_degrees <= core.coverage_max_fov_degrees().unwrap());
    core.edit_calibration(|cal| cal.framing.tilt = 0.03)
        .unwrap();
    assert!(core.advance_pose(request, 20, 1.0 / 30.0).is_ok());
    let before = core.calibration().clone();
    let pose = core.current_pose();
    assert!(
        core.edit_calibration(|cal| cal.framing.tilt = f64::NAN)
            .is_err()
    );
    assert_eq!(core.calibration(), &before);
    assert_eq!(core.current_pose(), pose);
}

#[test]
fn toggling_constraints_resets_the_clock_without_losing_configuration() {
    let mut core = core();
    let cap = core.prepare_coverage().unwrap();
    let request = WorldPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 110.0,
    };
    core.advance_pose(request, 0, 1.0 / 30.0).unwrap();
    core.set_constrained_look(false);
    assert_eq!(
        core.advance_pose(request, 50, 1.0 / 30.0).unwrap(),
        core.calibration().world_to_render_pose(request)
    );
    assert!(core.toggle_constrained_look());
    assert_eq!(
        core.advance_pose(request, 100, 1.0 / 30.0)
            .unwrap()
            .fov_degrees,
        cap
    );
}

#[test]
fn plain_presentation_prepares_coverage_without_configuration() {
    let mut core = core();
    let request = WorldPose {
        yaw: 1.0,
        pitch: 0.3,
        fov_degrees: 100.0,
    };
    let actual = core.advance_pose(request, 0, 1.0 / 30.0).unwrap();
    assert_border_supported(&core, actual);
    assert!(actual.fov_degrees <= core.prepare_coverage().unwrap());
}

#[test]
fn push_submissions_share_the_presentation_boundary() {
    use crate::source::{FrameSet, Nv12Data, Yuv420pData};
    for nv12 in [false, true] {
        let mut core = core();
        let cap = core.prepare_coverage().unwrap();
        let frames = if nv12 {
            FrameSet::Nv12(vec![
                Nv12Data {
                    size: (64, 32),
                    y: vec![128; 64 * 32],
                    uv: vec![128; 64 * 16],
                }
                .into(),
            ])
        } else {
            FrameSet::Yuv420p(vec![
                Yuv420pData {
                    size: (64, 32),
                    y: vec![128; 64 * 32],
                    u: vec![128; 32 * 16],
                    v: vec![128; 32 * 16],
                }
                .into(),
            ])
        };
        for _ in 0..3 {
            core.submit_frame(&frames, 1.0 / 30.0).unwrap();
            assert!(core.current_pose().fov_degrees <= cap);
        }
        assert_eq!(core.frame_count, 3);
        assert!(core.coverage_motion.as_ref().unwrap().current().is_some());
    }
}

#[test]
fn executor_resize_cannot_reuse_a_stale_motion_map() {
    let mut core = core();
    core.prepare_coverage().unwrap();
    let request = WorldPose {
        yaw: 0.4,
        pitch: 0.0,
        fov_degrees: 100.0,
    };
    core.advance_pose(request, 0, 1.0 / 30.0).unwrap();
    core.executor.resize(90, 160).unwrap();
    let actual = core.advance_pose(request, 1, 1.0 / 30.0).unwrap();
    let mut rebuilt = Controller::new(core.calibration(), core.executor.viewport_size()).unwrap();
    assert_eq!(
        actual,
        rebuilt
            .advance(core.calibration(), request, 1, 1.0 / 30.0)
            .unwrap()
    );
    assert_eq!(core.resize(160, 90), Some((160, 90)));
    assert_eq!(core.executor.viewport_size().width, 160);
    assert_eq!(core.executor.viewport_size().height, 90);
}

#[test]
fn same_aspect_resize_preserves_the_map_and_motion() {
    let mut core = core();
    let request = WorldPose {
        yaw: -0.5,
        pitch: 0.0,
        fov_degrees: 50.0,
    };
    let initial = core.advance_pose(request, 7, 1.0 / 30.0).unwrap();
    let cap = core.coverage_max_fov_degrees();
    core.resize_preview(320, 180).unwrap();
    assert_eq!(core.current_pose(), initial);
    assert_eq!(core.coverage_max_fov_degrees(), cap);
    let next = core
        .advance_pose(
            WorldPose {
                yaw: 0.5,
                ..request
            },
            8,
            1.0 / 30.0,
        )
        .unwrap();
    assert!((next.yaw - initial.yaw).hypot(next.pitch - initial.pitch) <= 0.9 / 30.0 + 1e-6);
    assert_border_supported(&core, next);
}

#[test]
fn preview_resize_invalidates_and_rebuilds_for_current_dimensions_and_calibration() {
    let mut core = core();
    core.prepare_coverage().unwrap();
    core.resize_preview(90, 160).unwrap();
    assert_eq!(core.output_dims(), (90, 160));
    assert!(core.coverage_max_fov_degrees().is_none());
    assert!(core.prepare_coverage().is_ok());
    core.edit_calibration(|cal| cal.framing.roll = 0.08)
        .unwrap();
    core.resize_preview(200, 200).unwrap();
    assert!(core.prepare_coverage().is_ok());
    assert_eq!(core.output_dims(), (200, 200));
    let mut expected = self::core();
    expected
        .update_calibration(core.calibration().clone())
        .unwrap();
    expected.resize(200, 200).unwrap();
    assert_eq!(
        core.coverage_max_fov_degrees().unwrap(),
        expected.prepare_coverage().unwrap()
    );
    assert!(core.resize_preview(0, 100).is_err());
    assert_eq!(core.output_dims(), (200, 200));
}

#[test]
fn invalid_pose_or_timing_never_changes_presentation() {
    let mut core = core();
    let request = WorldPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 40.0,
    };
    let previous = core.advance_pose(request, 0, 1.0 / 30.0).unwrap();
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for bad in [
            WorldPose {
                yaw: value,
                ..request
            },
            WorldPose {
                pitch: value,
                ..request
            },
            WorldPose {
                fov_degrees: value,
                ..request
            },
        ] {
            let bad_render = RenderPose {
                yaw: bad.yaw,
                pitch: bad.pitch,
                fov_degrees: bad.fov_degrees,
            };
            assert!(core.constrain_render_pose(previous, bad_render).is_err());
            assert!(core.advance_pose(bad, 1, 1.0 / 30.0).is_err());
            assert_eq!(core.current_pose(), previous);
        }
        assert!(core.advance_pose(request, 1, value).is_err());
        assert_eq!(core.current_pose(), previous);
    }
}

#[test]
fn invalid_requests_are_rejected_before_building_even_without_constraints() {
    for constrained in [true, false] {
        let mut core = core();
        core.set_constrained_look(constrained);
        for duration in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            assert!(
                core.advance_pose(WorldPose::default(), 0, duration)
                    .is_err()
            );
        }
        for fov_degrees in [0.0, 180.0, f32::INFINITY] {
            assert!(
                core.advance_pose(
                    WorldPose {
                        fov_degrees,
                        ..WorldPose::default()
                    },
                    0,
                    1.0 / 30.0
                )
                .is_err()
            );
        }
        assert!(core.coverage_motion.is_none());
    }
}

#[test]
fn renderable_fov_endpoints_are_accepted() {
    let mut core = core();
    core.set_constrained_look(false);
    for (index, fov_degrees) in [1.0, 179.0].into_iter().enumerate() {
        let result = core
            .advance_pose(
                WorldPose {
                    fov_degrees,
                    ..WorldPose::default()
                },
                index as u64,
                1.0 / 30.0,
            )
            .unwrap();
        assert_eq!(result.fov_degrees, fov_degrees);
    }
}

#[test]
fn first_preview_preparation_publishes_synchronously() {
    let mut core = core();
    assert!(core.coverage_motion.is_none());
    let cap = core.prepare_coverage().unwrap();
    assert_eq!(core.prepare_coverage().unwrap(), cap);
}

#[test]
fn failed_preview_resize_caches_error_until_aspect_or_geometry_changes() {
    let mut core = core();
    core.prepare_coverage().unwrap();
    core.resize_preview(100_000, 1).unwrap();
    let error = core.prepare_coverage().unwrap_err().to_string();
    assert!(
        error.contains("no connected coverage"),
        "unexpected preparation failure: {error}"
    );
    assert_eq!(core.output_dims(), (100_000, 1));
    assert!(core.coverage_error.is_some());
    assert_eq!(core.prepare_coverage().unwrap_err().to_string(), error);
    core.resize_preview(200, 200).unwrap();
    assert!(core.coverage_error.is_none());
    assert!(core.prepare_coverage().is_ok());
    assert_eq!(core.output_dims(), (200, 200));
}

#[test]
fn combined_preview_edits_immediately_constrain_with_zero_black_edges() {
    let mut core = core();
    core.prepare_coverage().unwrap();
    let outside = RenderPose {
        yaw: 2.5,
        pitch: 0.7,
        fov_degrees: 120.0,
    };
    let mut fitted = outside;
    for i in 0..24 {
        let mut cal = core.calibration().clone();
        cal.framing.roll = f64::from(i) * 0.005;
        core.update_calibration_preview(cal.clone()).unwrap();
        core.resize_preview(160 + i, 100 + i % 3).unwrap();
        assert_eq!(core.calibration(), &cal);
        assert_eq!(core.output_dims(), (160 + i, 100 + i % 3));
        assert_eq!(core.coverage_max_fov_degrees(), None);
        fitted = core.constrain_render_pose(outside, outside).unwrap();
        assert_ne!(fitted, outside);
        assert_border_supported(&core, fitted);
        assert!(core.coverage_max_fov_degrees().is_some());
    }
    let mut expected = self::core();
    expected
        .update_calibration(core.calibration().clone())
        .unwrap();
    let (width, height) = core.output_dims();
    expected.resize(width, height).unwrap();
    assert_eq!(
        core.coverage_max_fov_degrees(),
        Some(expected.prepare_coverage().unwrap())
    );
    assert_eq!(core.constrain_render_pose(fitted, fitted).unwrap(), fitted);
}

#[test]
fn strict_resolution_after_preview_edit_never_returns_uncovered_input() {
    let mut core = core();
    core.resize_preview(200, 200).unwrap();
    let outside = RenderPose {
        yaw: 2.0,
        pitch: 0.6,
        fov_degrees: 100.0,
    };
    let fitted = core.constrain_render_pose(outside, outside).unwrap();
    assert_border_supported(&core, fitted);
    let mut cal = core.calibration().clone();
    cal.framing.roll = 0.1;
    core.update_calibration_preview(cal).unwrap();
    assert!(core.coverage_max_fov_degrees().is_none());
    let request = WorldPose {
        yaw: 2.0,
        pitch: 0.6,
        fov_degrees: 100.0,
    };
    let tracked = core.advance_pose(request, 0, 1.0 / 30.0).unwrap();
    assert_border_supported(&core, tracked);
}

#[test]
fn cached_coverage_failure_clears_after_successful_resize() {
    use crate::projection::Cylinder;
    use crate::source::StreamLayout;

    // 3° HFOV × 20° VFOV cylinder: at 1920x540 (aspect ~3.56), even MIN_FOV=1° needs
    // ~3.56° HFOV so coverage preparation fails; at 1920x1080 (aspect ~1.78), it succeeds.
    let cal = Calibration::new(
        vec![Lens::flat(1920, 1080)],
        Cylinder::symmetric_deg(3.0, 20.0),
        Framing::default(),
    );
    let executor = Executor::Cpu(Box::new(
        CpuExecutor::new(
            cal,
            ViewportSize {
                width: 1920,
                height: 540,
            },
            StreamLayout::separate(vec![(1920, 1080)]),
            false,
        )
        .unwrap(),
    ));
    let mut core = StitchCore::new(executor).unwrap();
    assert!(core.prepare_coverage().is_err());
    assert!(core.coverage_error.is_some());

    assert_eq!(core.resize(1920, 1080), Some((1920, 1080)));
    assert!(
        core.coverage_error.is_none(),
        "successful aspect-changing resize must clear cached coverage error"
    );
    let cap = core
        .prepare_coverage()
        .expect("coverage preparation must succeed after resizing to 1920x1080");
    assert!(cap >= 1.0);
}
