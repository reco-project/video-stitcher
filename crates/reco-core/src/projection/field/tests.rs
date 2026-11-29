use super::*;
use crate::calibration::{FieldRoi, Framing, Lens};
use crate::projection::{Cylinder, LShape};

fn calibrations() -> [Calibration; 2] {
    let lens = Lens::fisheye(
        3840,
        2160,
        1796.32,
        1797.22,
        1919.37,
        1063.17,
        [0.0342, 0.0677, -0.0741, 0.0299],
    );
    [
        Calibration::new(
            vec![lens.clone(), lens],
            LShape {
                intersect: 0.5446,
                x_ty: 0.00476,
                x_rz: 0.00753,
                z_rx: -0.00431,
                x_rx: 0.0,
                z_rz: 0.0,
                blend_width: 0.05,
                seam_offset: 0.0,
            },
            Framing {
                axis_offset: 0.2398,
                tilt: 0.13,
                roll: -0.08,
            },
        ),
        Calibration::new(
            vec![Lens::flat(3840, 2160)],
            Cylinder::default(),
            Framing {
                axis_offset: 0.0,
                tilt: 0.13,
                roll: -0.08,
            },
        ),
    ]
}

const SIZE: ViewportSize = ViewportSize {
    width: 1280,
    height: 720,
};

fn corner_orders() -> Vec<[usize; 4]> {
    let mut orders = Vec::new();
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                if a != b && b != c && a != c {
                    let d = (0..4).find(|i| ![a, b, c].contains(i)).unwrap();
                    orders.push([a, b, c, d]);
                }
            }
        }
    }
    assert_eq!(orders.len(), 24);
    orders
}

#[test]
fn all_corner_orders_preserve_membership_outline_and_source_observations() {
    for mut cal in calibrations() {
        let pose = region(&mut cal);
        let original = cal.field_roi.as_ref().unwrap().corners;
        let baseline = cal.field_boundary().unwrap().unwrap();
        let outline = baseline.outline(&cal, &SIZE, pose);
        for order in corner_orders() {
            let corners = order.map(|i| original[i]);
            cal.field_roi = Some(FieldRoi { corners });
            cal.validate().unwrap();
            let boundary = cal.field_boundary().unwrap().unwrap();
            for y in 1..10 {
                for x in 1..10 {
                    if let Some(point) =
                        cal.pick_source_point(&SIZE, pose, [x as f64 / 10.0, y as f64 / 10.0])
                    {
                        assert_eq!(
                            boundary.contains(point),
                            baseline.contains(point),
                            "{order:?}"
                        );
                    }
                }
            }
            let actual = boundary.outline(&cal, &SIZE, pose);
            assert_eq!(actual.len(), outline.len());
            assert!(actual.iter().all(|p| {
                outline
                    .iter()
                    .any(|q| (p[0] - q[0]).hypot(p[1] - q[1]) < 1e-6)
            }));
            let restored: Calibration = serde_json::from_str(&cal.to_json_pretty()).unwrap();
            restored.validate().unwrap();
            assert_eq!(restored.field_roi.unwrap().corners, corners);
        }
    }
}

#[test]
fn touchline_camera_accepts_wide_field_and_contains_ground_points() {
    // A 105 x 68 m pitch, with the camera 2 m high and 1 m inside the
    // near touchline. The near corners are slightly behind the camera,
    // so the field spans more than 180 degrees of horizontal bearing.
    let mut cal = Calibration::new(
        vec![Lens::flat(4096, 2048)],
        Cylinder {
            radius: 1.0,
            arc_deg: 360.0,
            surface_height: Some(8.0),
        },
        Framing {
            axis_offset: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    let source = |x: f64, z: f64| SourcePoint {
        camera: 0,
        position: [
            0.5 + x.atan2(-z) / std::f64::consts::TAU,
            0.5 + 2.0 / (8.0 * x.hypot(z)),
        ],
    };
    let ground_corners = [(-52.5, -67.0), (52.5, -67.0), (52.5, 1.0), (-52.5, 1.0)];
    let corners = ground_corners.map(|(x, z)| source(x, z));
    assert!((corners[2].position[0] - corners[3].position[0]) * 360.0 > 180.0);
    let map = cal
        .projection
        .geometry()
        .source_rays(0, &cal.lenses, &cal.framing)
        .unwrap();
    let rays = corners.map(|point| map(point.position).unwrap());
    for (ray, (x, z)) in rays.iter().zip(ground_corners) {
        assert!((ray - Vector3::new(x, -2.0, z).normalize()).norm() < 1e-12);
    }
    let center = rays.iter().copied().sum::<Vector3<f64>>().normalize();
    assert!(
        rays.iter().any(|ray| ray.dot(&center) < 0.0),
        "exercise the removed hemisphere restriction"
    );
    for order in corner_orders() {
        let corners = order.map(|i| corners[i]);
        cal.field_roi = Some(FieldRoi { corners });
        cal.validate().unwrap();
        let boundary = cal.field_boundary().unwrap().unwrap();
        for corner in corners {
            assert!(boundary.contains(corner));
            assert!(boundary.owns(corner));
        }
        for x in [-60.0, -52.5, -50.0, -20.0, 0.0, 20.0, 50.0, 52.5, 60.0] {
            for z in [-70.0, -67.0, -60.0, -10.0, -1.0, 1.0, 2.0, 5.0] {
                let expected = (-52.5..=52.5).contains(&x) && (-67.0..=1.0).contains(&z);
                assert_eq!(
                    boundary.contains(source(x, z)),
                    expected,
                    "ground=({x},{z}), order={order:?}"
                );
            }
        }
    }
}

fn region(cal: &mut Calibration) -> RenderPose {
    let pose = cal.world_to_render_pose(WorldPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 65.0,
    });
    cal.field_roi = Some(FieldRoi {
        corners: [[0.2, 0.25], [0.8, 0.25], [0.8, 0.75], [0.2, 0.75]].map(|p| {
            cal.pick_source_point(&SIZE, pose, p)
                .expect("supported corner")
        }),
    });
    cal.validate().unwrap();
    pose
}

#[test]
fn source_selection_roundtrips_through_rotated_panned_viewports() {
    for cal in calibrations() {
        for yaw in [-0.3, 0.0, 0.3] {
            let pose = RenderPose {
                yaw,
                pitch: 0.1,
                fov_degrees: 75.0,
            };
            let mut found = 0;
            for y in 1..10 {
                for x in 1..10 {
                    let p = [x as f64 / 10.0, y as f64 / 10.0];
                    if let Some(raw) = cal.pick_source_point(&SIZE, pose, p) {
                        let back = cal.project_source_point(raw, &SIZE, pose).unwrap().unwrap();
                        assert!(
                            (back[0] - p[0]).abs() < 2e-6 && (back[1] - p[1]).abs() < 2e-6,
                            "{p:?} -> {raw:?} -> {back:?}"
                        );
                        found += 1;
                    }
                }
            }
            assert!(found > 20);
        }
    }
}

#[test]
fn calibrated_membership_and_ownership_match_the_rendered_region() {
    for mut cal in calibrations() {
        let pose = region(&mut cal);
        let boundary = cal.field_boundary().unwrap().unwrap();
        let maps = cal.surface_maps(&SIZE, pose);
        let mut overlap = 0;
        for y in 1..20 {
            for x in 1..20 {
                let p = [x as f64 / 20.0, y as f64 / 20.0];
                let ndc = [2.0 * p[0] - 1.0, 1.0 - 2.0 * p[1]];
                let expected_inside = p[0] > 0.201 && p[0] < 0.799 && p[1] > 0.251 && p[1] < 0.749;
                // Avoid the f32 renderer's subpixel boundary noise in this interior oracle.
                if [0.2, 0.8].iter().any(|v| (p[0] - v).abs() < 0.001)
                    || [0.25, 0.75].iter().any(|v| (p[1] - v).abs() < 0.001)
                {
                    continue;
                }
                let owner = dominant_source(&maps, ndc);
                let mut owners = 0;
                let mut supported = 0;
                for (camera, (map, _)) in maps.iter().enumerate() {
                    if let Some(uv) = map.sample_uv(ndc) {
                        let point = SourcePoint {
                            camera,
                            position: [uv.u, uv.v],
                        };
                        assert_eq!(boundary.contains(point), expected_inside, "{camera}: {p:?}");
                        if expected_inside {
                            assert_eq!(
                                boundary.owns(point),
                                owner.is_some_and(|o| o.camera == camera),
                                "owner {camera}: {p:?}"
                            );
                            owners += usize::from(boundary.owns(point));
                        }
                        supported += 1;
                    }
                }
                if expected_inside {
                    assert_eq!(owners, usize::from(owner.is_some()));
                }
                overlap += usize::from(supported > 1);
            }
        }
        if cal.lenses.len() == 2 {
            assert!(overlap > 0);
        }
        let outline = boundary.outline(&cal, &SIZE, pose);
        assert_eq!(outline.len(), 4);
        for (p, expected) in
            outline
                .iter()
                .zip([[0.2, 0.25], [0.8, 0.25], [0.8, 0.75], [0.2, 0.75]])
        {
            assert!((p[0] - expected[0]).abs() < 2e-6 && (p[1] - expected[1]).abs() < 2e-6);
        }
    }
}

#[test]
fn corners_are_source_attached_and_both_windings_work() {
    for mut cal in calibrations() {
        region(&mut cal);
        let original = cal.field_roi.clone();
        let point = cal.field_roi.as_ref().unwrap().corners[0];
        cal.field_roi.as_mut().unwrap().corners.reverse();
        assert!(cal.field_boundary().unwrap().unwrap().contains(point));
        cal.framing.roll += 0.25;
        cal.framing.tilt -= 0.13;
        let boundary = cal.field_boundary().unwrap().unwrap();
        assert!(boundary.contains(point));
        for yaw in [-0.4, 0.0, 0.4] {
            let pose = RenderPose {
                yaw,
                pitch: 0.1,
                fov_degrees: 45.0,
            };
            let outline = boundary.outline(&cal, &SIZE, pose);
            assert!(
                outline
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite() && (-1e-8..=1.0 + 1e-8).contains(v))
            );
        }
        cal.field_roi.as_mut().unwrap().corners.reverse();
        assert_eq!(cal.field_roi, original);
        let restored: Calibration = serde_json::from_str(&cal.to_json_pretty()).unwrap();
        restored.validate().unwrap();
        assert_eq!(restored.field_roi, cal.field_roi);
    }
}

#[test]
fn bad_regions_never_turn_into_unfiltered_or_clamped_regions() {
    let mut cal = calibrations()[0].clone();
    let pose = region(&mut cal);
    let good = cal.field_roi.clone();
    let interior = cal.pick_source_point(&SIZE, pose, [0.55, 0.55]).unwrap();
    for case in 0..6 {
        cal.field_roi = good.clone();
        let corners = &mut cal.field_roi.as_mut().unwrap().corners;
        match case {
            0 => corners[0] = interior,
            1 => corners[1] = corners[0],
            2 => corners[0].position[0] = f64::NAN,
            3 => corners[0].position[1] = -0.1,
            4 => corners[0].camera = 2,
            _ => cal.lenses.clear(),
        }
        assert!(cal.field_boundary().is_err(), "case {case}");
    }
    for raw in [r#"{"left":[],"right":[]}"#, r#"{"corners":[]}"#] {
        assert!(serde_json::from_str::<FieldRoi>(raw).is_err());
    }
}

#[test]
fn collinear_and_antipodal_selections_have_no_convex_quadrilateral() {
    let mut cal = Calibration::new(
        vec![Lens::flat(3840, 2160)],
        Cylinder {
            arc_deg: 360.0,
            ..Default::default()
        },
        Framing {
            axis_offset: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    for positions in [
        [[0.3, 0.5], [0.4, 0.5], [0.6, 0.5], [0.7, 0.5]],
        [[0.0, 0.5], [0.5, 0.5], [0.3, 0.7], [0.7, 0.7]],
        [[0.0, 0.5], [1.0, 0.5], [0.3, 0.7], [0.7, 0.7]],
    ] {
        for order in corner_orders() {
            cal.field_roi = Some(FieldRoi {
                corners: order.map(|i| SourcePoint {
                    camera: 0,
                    position: positions[i],
                }),
            });
            assert!(cal.field_boundary().is_err(), "{positions:?} {order:?}");
        }
    }
}

#[test]
fn a_straight_view_edge_is_not_replaced_by_a_raw_image_chord() {
    let mut cal = calibrations()[1].clone();
    cal.field_roi = Some(FieldRoi {
        corners: [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]].map(|position| SourcePoint {
            camera: 0,
            position,
        }),
    });
    let boundary = cal.field_boundary().unwrap().unwrap();
    assert!(
        boundary.contains(SourcePoint {
            camera: 0,
            position: [0.5, 0.9]
        }),
        "the cylindrical raw-image edge bows below its endpoint chord"
    );
    assert!(!boundary.contains(SourcePoint {
        camera: 0,
        position: [0.2, 0.9]
    }));
}

#[test]
fn geometric_camera_ownership_does_not_inherit_render_depth_clipping() {
    let mut cal = calibrations()[0].clone();
    cal.lenses = vec![Lens::flat(3840, 2160); 2];
    cal.framing = Framing {
        axis_offset: 0.001,
        tilt: 0.0,
        roll: 0.0,
    };
    let shape = cal.projection.l_shape_mut().unwrap();
    shape.intersect = 1.0;
    shape.x_ty = 0.0;
    shape.x_rz = 0.0;
    shape.z_rx = 0.0;
    cal.field_roi = Some(FieldRoi {
        corners: [
            [0.499, 0.499],
            [0.501, 0.499],
            [0.501, 0.501],
            [0.499, 0.501],
        ]
        .map(|position| SourcePoint {
            camera: 0,
            position,
        }),
    });
    cal.validate().unwrap();
    let boundary = cal.field_boundary().unwrap().unwrap();
    let pose = RenderPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 90.0,
    };
    assert!(
        cal.pick_source_point(&SIZE, pose, [0.5, 0.5]).is_none(),
        "render near plane clips this fixture"
    );
    let points = [0, 1].map(|camera| SourcePoint {
        camera,
        position: [0.5, 0.5],
    });
    assert!(points.iter().all(|&p| boundary.contains(p)));
    assert_eq!(
        points.iter().filter(|&&p| boundary.owns(p)).count(),
        1,
        "ownership partitions raw evidence even outside the current render-depth range"
    );
}

#[test]
fn ownership_follows_blending_not_a_field_halfway_split() {
    let mut cal = calibrations()[0].clone();
    let pose = region(&mut cal);
    let original_corners = cal.field_roi.clone();
    cal.projection.l_shape_mut().unwrap().blend_width = 0.0;
    let hard = cal.field_boundary().unwrap().unwrap();
    let maps = cal.surface_maps(&SIZE, pose);
    cal.projection.l_shape_mut().unwrap().blend_width = 1.0;
    let soft = cal.field_boundary().unwrap().unwrap();
    let mut changed = 0;
    for y in 6..14 {
        for x in 21..79 {
            let ndc = [x as f64 / 50.0 - 1.0, 1.0 - y as f64 / 10.0];
            for (camera, (map, _)) in maps.iter().enumerate() {
                if let Some(uv) = map.sample_uv(ndc) {
                    let point = SourcePoint {
                        camera,
                        position: [uv.u, uv.v],
                    };
                    if hard.contains(point) && soft.contains(point) {
                        changed += usize::from(hard.owns(point) != soft.owns(point));
                    }
                }
            }
        }
    }
    assert!(
        changed > 0,
        "changing the stitch blend must move camera ownership"
    );
    assert_eq!(
        cal.field_roi, original_corners,
        "field geometry is a separate concern"
    );
}

#[test]
fn right_only_zero_weight_blend_point_is_picked_and_owned() {
    let left_lens = Lens::fisheye(
        256,
        144,
        120.0,
        120.0,
        128.0,
        72.0,
        [-0.02, 0.004, 0.0, 0.0],
    );
    let mut right_lens = Lens::fisheye(
        256,
        192,
        120.0,
        120.0,
        125.0,
        93.0,
        [-0.02, 0.004, 0.0, 0.0],
    );
    right_lens.correction = 0.85;
    let mut cal = Calibration::new(
        vec![left_lens, right_lens],
        LShape {
            intersect: 0.5,
            x_ty: 0.04,
            x_rz: 0.06,
            z_rx: -0.05,
            x_rx: 0.07,
            z_rz: 0.05,
            blend_width: 0.15,
            seam_offset: 0.0,
        },
        Framing {
            axis_offset: 0.25,
            tilt: 0.12,
            roll: -0.08,
        },
    );
    cal.validate().unwrap();

    let size = ViewportSize {
        width: 256,
        height: 144,
    };
    let pose = RenderPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 112.0,
    };
    let maps = cal.surface_maps(&size, pose);

    // Pixel (119, 39) is right-only with negative edge (nominal weight 0.0).
    let target_pt = [119.5 / 256.0, 39.5 / 144.0];
    let target_ndc = [2.0 * target_pt[0] - 1.0, 1.0 - 2.0 * target_pt[1]];
    assert!(
        maps[0].0.sample_uv(target_ndc).is_none(),
        "fixture pixel (119, 39) must not be covered by left camera"
    );
    let target_uv = maps[1]
        .0
        .sample_uv(target_ndc)
        .expect("fixture pixel (119, 39) must be covered by right camera");
    assert!(
        target_uv.edge < 0.0 && maps[1].1.alpha(target_uv.edge) == 0.0,
        "fixture pixel (119, 39) must have zero nominal blend weight, got edge={}",
        target_uv.edge
    );

    let picked = cal
        .pick_source_point(&size, pose, target_pt)
        .expect("visible right-only zero-weight pixel must be pickable");
    assert_eq!(picked.camera, 1);
    assert!((picked.position[0] - target_uv.u).abs() < 1e-12);
    assert!((picked.position[1] - target_uv.v).abs() < 1e-12);

    // Every right-only pixel in the fade band (including zero nominal weight)
    // must pick camera 1, while overlap pixels with nominal weight < 0.5 still
    // pick camera 0.
    let mut right_only_zero = 0usize;
    let mut right_only_frac = 0usize;
    let mut overlap_left_wins = 0usize;
    for py in 0..size.height {
        for px in 0..size.width {
            let pt = [
                (px as f64 + 0.5) / size.width as f64,
                (py as f64 + 0.5) / size.height as f64,
            ];
            let ndc = [2.0 * pt[0] - 1.0, 1.0 - 2.0 * pt[1]];
            match (maps[0].0.sample_uv(ndc), maps[1].0.sample_uv(ndc)) {
                (None, Some(rs)) => {
                    let picked = cal
                        .pick_source_point(&size, pose, pt)
                        .expect("right-only pixel must pick camera 1");
                    assert_eq!(picked.camera, 1);
                    let w = maps[1].1.alpha(rs.edge);
                    if w == 0.0 {
                        right_only_zero += 1;
                    } else if w < 1.0 {
                        right_only_frac += 1;
                    }
                }
                (Some(_), Some(rs)) if maps[1].1.alpha(rs.edge) < 0.5 => {
                    let picked = cal
                        .pick_source_point(&size, pose, pt)
                        .expect("overlap pixel must pick a source");
                    assert_eq!(picked.camera, 0);
                    overlap_left_wins += 1;
                }
                _ => {}
            }
        }
    }
    assert!(right_only_zero > 0);
    assert!(right_only_frac > 0);
    assert!(overlap_left_wins > 0);

    // A small field ROI around the right-only zero-weight source point must
    // both contain and own that point on camera 1.
    let [u, v] = picked.position;
    let d = 0.01;
    cal.field_roi = Some(FieldRoi {
        corners: [
            [u - d, v - d],
            [u + d, v - d],
            [u + d, v + d],
            [u - d, v + d],
        ]
        .map(|position| SourcePoint {
            camera: 1,
            position,
        }),
    });
    cal.validate().unwrap();
    let boundary = cal.field_boundary().unwrap().unwrap();
    assert!(boundary.contains(picked));
    assert!(
        boundary.owns(picked),
        "right-only zero-weight pixel inside the ROI must be owned by camera 1"
    );
}
