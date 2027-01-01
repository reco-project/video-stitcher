use super::*;
use crate::calibration::{FieldCorners, Framing, Lens};
use crate::geometry::WorldPose;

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
            crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing {
                yaw: 0.0,
                tilt: 0.13,
                roll: -0.08,
            },
        ),
        Calibration::new(
            vec![Lens::flat(3840, 2160)],
            crate::projection::Cylinder::default(),
            Framing {
                yaw: 0.0,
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
fn canonical_order_and_cyclic_shifts_work_while_reversed_and_bowtie_reject() {
    for mut cal in calibrations() {
        let pose = region(&mut cal);
        let original = cal.field_corners.as_ref().unwrap().corners;
        let baseline = cal.field_boundary().unwrap().unwrap();
        let outline = baseline.outline(&cal, &SIZE, pose);
        for order in corner_orders() {
            let corners = order.map(|i| original[i]);
            cal.field_corners = Some(FieldCorners::new(corners));
            // Canonical cyclic order [0,1,2,3] and its 3 cyclic rotations preserve inward
            // edge normals; reversed winding and crossed bowties are rejected.
            let is_canonical_cycle = matches!(
                order,
                [0, 1, 2, 3] | [1, 2, 3, 0] | [2, 3, 0, 1] | [3, 0, 1, 2]
            );
            if !is_canonical_cycle {
                assert!(
                    cal.field_boundary().is_err(),
                    "expected reject for {order:?}"
                );
                continue;
            }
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
            assert_eq!(restored.field_corners.unwrap().corners, corners);
        }
    }
}

#[test]
fn touchline_camera_accepts_wide_field_and_contains_ground_points() {
    // Near corners sit slightly behind the camera, so the field spans
    // more than 180 degrees of horizontal bearing.
    let mut cal = Calibration::new(
        vec![Lens::flat(4096, 2048)],
        crate::projection::Cylinder {
            lon_min: -std::f64::consts::PI,
            lon_max: std::f64::consts::PI,
            v_min: -4.0,
            v_max: 4.0,
        },
        Framing {
            yaw: 0.0,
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
    let input = PreparedInput::new(&cal);
    let rays = corners.map(|point| input.uv_to_ray(0, point.position).unwrap());
    for (ray, (x, z)) in rays.iter().zip(ground_corners) {
        assert!((ray - Vector3::new(x, -2.0, z).normalize()).norm() < 1e-12);
    }
    let center = rays.iter().copied().sum::<Vector3<f64>>().normalize();
    assert!(
        rays.iter().any(|ray| ray.dot(&center) < 0.0),
        "exercise the removed hemisphere restriction"
    );
    cal.field_corners = Some(FieldCorners::new(corners.map(RigPoint::Source)));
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
                "ground=({x},{z})"
            );
        }
    }
    // Reversed order on >180 deg wide field is rejected.
    cal.field_corners = Some(FieldCorners::new(
        [corners[0], corners[3], corners[2], corners[1]].map(RigPoint::Source),
    ));
    assert!(cal.field_boundary().is_err());
}

fn region(cal: &mut Calibration) -> RenderPose {
    let pose = cal.world_to_render_pose(WorldPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 65.0,
    });
    cal.field_corners = Some(FieldCorners::new(
        [[0.2, 0.25], [0.8, 0.25], [0.8, 0.75], [0.2, 0.75]].map(|p| {
            RigPoint::Source(
                cal.pick_source_point(&SIZE, pose, p)
                    .expect("supported corner"),
            )
        }),
    ));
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
                let owner = cal.pick_source_point(&SIZE, pose, p);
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
fn corners_are_source_attached_and_reversed_winding_is_rejected() {
    for mut cal in calibrations() {
        region(&mut cal);
        let original = cal.field_corners.clone();
        let point = cal.field_corners.as_ref().unwrap().corners[0]
            .as_source()
            .unwrap();
        cal.field_corners.as_mut().unwrap().corners.reverse();
        assert!(cal.field_boundary().is_err());
        cal.field_corners.as_mut().unwrap().corners.reverse();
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
        assert_eq!(cal.field_corners, original);
        let restored: Calibration = serde_json::from_str(&cal.to_json_pretty()).unwrap();
        restored.validate().unwrap();
        assert_eq!(restored.field_corners, cal.field_corners);
    }
}

#[test]
fn bad_regions_never_turn_into_unfiltered_or_clamped_regions() {
    let mut cal = calibrations()[0].clone();
    let pose = region(&mut cal);
    let good = cal.field_corners.clone();
    let interior = RigPoint::Source(cal.pick_source_point(&SIZE, pose, [0.55, 0.55]).unwrap());
    for case in 0..8 {
        cal.field_corners = good.clone();
        let corners = &mut cal.field_corners.as_mut().unwrap().corners;
        match case {
            0 => corners[0] = interior,
            1 => corners[1] = corners[0],
            2 => {
                if let RigPoint::Source(sp) = &mut corners[0] {
                    sp.position[0] = f64::NAN;
                }
            }
            3 => {
                if let RigPoint::Source(sp) = &mut corners[0] {
                    sp.position[1] = -0.1;
                }
            }
            4 => {
                if let RigPoint::Source(sp) = &mut corners[0] {
                    sp.camera = 2;
                }
            }
            5 => corners[0] = RigPoint::Ray([0.0, 0.0, 0.0]),
            6 => corners[0] = RigPoint::Ray([f64::NAN, 0.0, -1.0]),
            _ => cal.lenses.clear(),
        }
        assert!(cal.field_boundary().is_err(), "case {case}");
    }
    for raw in [
        r#"{"left":[],"right":[]}"#,
        r#"{"corners":[]}"#,
        r#"{"corners":[{"unknown":[0,0,-1]},{"ray":[0,0,-1]},{"ray":[0,0,-1]},{"ray":[0,0,-1]}]}"#,
    ] {
        assert!(serde_json::from_str::<FieldCorners>(raw).is_err());
    }
}

#[test]
fn collinear_and_antipodal_selections_have_no_convex_quadrilateral() {
    let mut cal = Calibration::new(
        vec![Lens::flat(3840, 2160)],
        crate::projection::Cylinder::symmetric_deg(360.0, 90.0),
        Framing {
            yaw: 0.0,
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
            cal.field_corners = Some(FieldCorners::new(order.map(|i| {
                RigPoint::Source(SourcePoint {
                    camera: 0,
                    position: positions[i],
                })
            })));
            assert!(cal.field_boundary().is_err(), "{positions:?} {order:?}");
        }
    }
}

#[test]
fn a_straight_view_edge_is_not_replaced_by_a_raw_image_chord() {
    let mut cal = calibrations()[1].clone();
    cal.field_corners = Some(FieldCorners::new(
        [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]].map(|position| {
            RigPoint::Source(SourcePoint {
                camera: 0,
                position,
            })
        }),
    ));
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
    cal.framing = Framing::default();
    let rig = cal.projection.camera_rig_mut().unwrap();
    rig.cameras[0].rotation = [0.0, -0.3, 0.0];
    rig.cameras[1].rotation = [0.0, 0.3, 0.0];
    cal.field_corners = Some(FieldCorners::new(
        [
            [0.499, 0.499],
            [0.501, 0.499],
            [0.501, 0.501],
            [0.499, 0.501],
        ]
        .map(|position| {
            RigPoint::Source(SourcePoint {
                camera: 0,
                position,
            })
        }),
    ));
    cal.validate().unwrap();
    let boundary = cal.field_boundary().unwrap().unwrap();
    let points = [0, 1].map(|camera| SourcePoint {
        camera,
        position: [0.5, 0.5],
    });
    assert!(boundary.contains(points[0]));
    assert!(boundary.owns(points[0]));
}

#[test]
fn ownership_follows_blending_not_a_field_halfway_split() {
    let mut cal = calibrations()[0].clone();
    let pose = region(&mut cal);
    let original_corners = cal.field_corners.clone();
    cal.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = -0.2;
    let hard = cal.field_boundary().unwrap().unwrap();
    let maps = cal.surface_maps(&SIZE, pose);
    cal.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = 0.2;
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
        cal.field_corners, original_corners,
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
        crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.15),
        Framing {
            yaw: 0.0,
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

    // Find a right-only pixel (uncovered by camera 0, covered by camera 1):
    // under symmetric Voronoi weighting, any sole-covering camera has full weight 1.0.
    let (target_pt, target_uv) = (0..size.height)
        .flat_map(|py| (0..size.width).map(move |px| (px, py)))
        .find_map(|(px, py)| {
            let pt = [
                (px as f64 + 0.5) / size.width as f64,
                (py as f64 + 0.5) / size.height as f64,
            ];
            let ndc = [2.0 * pt[0] - 1.0, 1.0 - 2.0 * pt[1]];
            if maps[0].0.sample_uv(ndc).is_none() {
                maps[1]
                    .0
                    .sample_uv(ndc)
                    .filter(|uv| (0.05..=0.95).contains(&uv.u) && (0.05..=0.95).contains(&uv.v))
                    .map(|uv| (pt, uv))
            } else {
                None
            }
        })
        .expect("fixture must contain a right-only pixel");
    assert!(
        (maps[1].1.alpha(target_uv.edge) - 1.0).abs() < 1e-6,
        "sole-covering camera must have full weight 1.0, got {}",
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
    let mut right_only_full = 0usize;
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
                    } else if (w - 1.0).abs() < 1e-6 {
                        right_only_full += 1;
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
    assert_eq!(right_only_zero, 0);
    assert!(right_only_full > 0);
    assert!(overlap_left_wins > 0);

    // A small field ROI around the right-only zero-weight source point must
    // both contain and own that point on camera 1.
    let [u, v] = picked.position;
    let d = 0.01;
    cal.field_corners = Some(FieldCorners::new(
        [
            [u - d, v - d],
            [u + d, v - d],
            [u + d, v + d],
            [u - d, v + d],
        ]
        .map(|position| {
            RigPoint::Source(SourcePoint {
                camera: 1,
                position,
            })
        }),
    ));
    cal.validate().unwrap();
    let boundary = cal.field_boundary().unwrap().unwrap();
    assert!(boundary.contains(picked));
    assert!(
        boundary.owns(picked),
        "right-only zero-weight pixel inside the ROI must be owned by camera 1"
    );
}

#[test]
fn wide_360_rig_owns_observations_beyond_180_degrees() {
    let lens = Lens::fisheye(
        3840,
        2160,
        1796.32,
        1797.22,
        1919.37,
        1063.17,
        [0.0342, 0.0677, -0.0741, 0.0299],
    );
    let rig = crate::projection::CameraRig {
        cameras: [-135.0_f64, -45.0, 45.0, 135.0]
            .into_iter()
            .map(|deg| crate::projection::RigCamera {
                rotation: [0.0, deg.to_radians(), 0.0],
                ..Default::default()
            })
            .collect(),
        blend_width_rad: 0.04,
    };
    let mut cal = Calibration::new(vec![lens; 4], rig, Framing::default());
    // Four corners around camera 1's center.
    cal.field_corners = Some(FieldCorners::new(
        [
            SourcePoint {
                camera: 1,
                position: [0.2, 0.2],
            },
            SourcePoint {
                camera: 1,
                position: [0.8, 0.2],
            },
            SourcePoint {
                camera: 1,
                position: [0.8, 0.8],
            },
            SourcePoint {
                camera: 1,
                position: [0.2, 0.8],
            },
        ]
        .map(RigPoint::Source),
    ));
    cal.validate().unwrap();
    let boundary = cal.field_boundary().unwrap().unwrap();
    // Every camera's optical center must be owned by that camera, including cameras
    // pointing at ±135° (well past the 90° tangent-plane hemisphere boundary).
    for cam in 0..4 {
        assert!(
            boundary.owns(SourcePoint {
                camera: cam,
                position: [0.5, 0.5],
            }),
            "camera {cam} optical center must be owned by camera {cam}"
        );
    }
}

#[test]
fn pick_source_point_returns_camera_local_uv_on_camera_rig() {
    use crate::projection::{CameraRig, RigCamera};

    let (sw, sh) = (320u32, 360u32);
    let lens = Lens::fisheye(sw, sh / 2, 160.0, 160.0, 160.0, 90.0, [0.0; 4]);
    let cam0 = RigCamera {
        rotation: RigCamera::rodrigues_from_angles(0.0, -0.45, 0.0),
        ..Default::default()
    };
    let cam1 = RigCamera {
        rotation: RigCamera::rodrigues_from_angles(0.0, 0.45, 0.0),
        ..Default::default()
    };
    let rig = CameraRig {
        cameras: vec![cam0, cam1],
        blend_width_rad: 0.03,
    };
    let cal = Calibration::new(vec![lens.clone(), lens], rig, Framing::default());
    cal.validate().unwrap();
    let vp = ViewportSize {
        width: 320,
        height: 180,
    };
    let pose = RenderPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 60.0,
    };
    for target in [[0.25, 0.5], [0.75, 0.5], [0.3, 0.3], [0.7, 0.7]] {
        let picked = cal
            .pick_source_point(&vp, pose, target)
            .expect("point should be covered");
        let back = cal
            .project_source_point(picked, &vp, pose)
            .unwrap()
            .expect("picked camera-local UV should project back");
        assert!(
            (back[0] - target[0]).abs() < 1e-6 && (back[1] - target[1]).abs() < 1e-6,
            "stacked pick_source_point did not round-trip: target={target:?} picked={picked:?} back={back:?}"
        );
    }
}

#[test]
fn pick_and_project_rig_point_handles_off_texture_rays_and_framing_invariance() {
    // Narrow vertical cylinder so bottom of viewport is uncovered black canvas.
    let mut cal = Calibration::new(
        vec![Lens::flat(3840, 2160)],
        crate::projection::Cylinder::symmetric_deg(120.0, 20.0),
        Framing {
            yaw: 0.12,
            tilt: 0.18,
            roll: -0.07,
        },
    );
    let pose = RenderPose {
        yaw: 0.0,
        pitch: -0.18,
        fov_degrees: 90.0,
    };
    let on_tex = cal.pick_rig_point(&SIZE, pose, [0.5, 0.5]).unwrap();
    assert!(matches!(on_tex, RigPoint::Source(_)));

    // Far corners sit on texture; near corners sit below the 20° vertical cylinder -> RigPoint::Ray.
    let off_fl = cal.pick_rig_point(&SIZE, pose, [0.25, 0.5]).unwrap();
    let off_fr = cal.pick_rig_point(&SIZE, pose, [0.75, 0.5]).unwrap();
    let off_nr = cal.pick_rig_point(&SIZE, pose, [0.85, 0.95]).unwrap();
    let off_nl = cal.pick_rig_point(&SIZE, pose, [0.15, 0.95]).unwrap();
    assert!(matches!(off_fl, RigPoint::Source(_)));
    assert!(matches!(off_fr, RigPoint::Source(_)));
    assert!(matches!(off_nr, RigPoint::Ray(_)));
    assert!(matches!(off_nl, RigPoint::Ray(_)));

    // Both Source and Ray round-trip cleanly through project_rig_point.
    for (pt, expected) in [
        (off_fl, [0.25, 0.5]),
        (off_fr, [0.75, 0.5]),
        (off_nr, [0.85, 0.95]),
        (off_nl, [0.15, 0.95]),
    ] {
        let back = cal.project_rig_point(pt, &SIZE, pose).unwrap().unwrap();
        assert!(
            (back[0] - expected[0]).abs() < 1e-6 && (back[1] - expected[1]).abs() < 1e-6,
            "pt={pt:?}, expected={expected:?}, got={back:?}"
        );
    }

    // RigPoint::Ray is stored in rig space, so unproject_rig_point_rig is invariant to Framing.
    let ray_before = cal.unproject_rig_point_rig(off_nr).unwrap();
    cal.field_corners = Some(FieldCorners {
        corners: [off_fl, off_fr, off_nr, off_nl],
        far_mid: cal.pick_source_point(&SIZE, pose, [0.5, 0.5]),
        near_mid: None,
    });
    cal.validate().unwrap();
    let boundary = cal.field_boundary().unwrap().unwrap();
    assert!(boundary.contains(cal.pick_source_point(&SIZE, pose, [0.5, 0.55]).unwrap()));
    assert!(!boundary.contains(cal.pick_source_point(&SIZE, pose, [0.5, 0.45]).unwrap()));
    assert_eq!(boundary.outline(&cal, &SIZE, pose).len(), 4);

    cal.framing.tilt += 0.2;
    cal.framing.roll -= 0.15;
    cal.validate().unwrap();
    let ray_after = cal.unproject_rig_point_rig(off_nr).unwrap();
    assert!((ray_after - ray_before).norm() < 1e-12);

    // JSON round-trip preserves mixed Source + Ray + far_mid.
    let restored: Calibration = serde_json::from_str(&cal.to_json_pretty()).unwrap();
    restored.validate().unwrap();
    assert_eq!(restored.field_corners, cal.field_corners);
}

#[test]
fn field_boundary_validates_optional_touchline_midpoints() {
    let mut cal = calibrations()[0].clone();
    let pose = region(&mut cal);
    let fl = cal.field_corners.as_ref().unwrap().corners[0]
        .as_source()
        .unwrap();
    let nr = cal.field_corners.as_ref().unwrap().corners[2]
        .as_source()
        .unwrap();
    let far_mid = cal.pick_source_point(&SIZE, pose, [0.5, 0.25]).unwrap();
    let near_mid = cal.pick_source_point(&SIZE, pose, [0.5, 0.75]).unwrap();

    // Valid far_mid and near_mid pass validation.
    cal.field_corners.as_mut().unwrap().far_mid = Some(far_mid);
    cal.field_corners.as_mut().unwrap().near_mid = Some(near_mid);
    cal.validate().unwrap();

    // Coincident with far endpoint -> rejected.
    cal.field_corners.as_mut().unwrap().far_mid = Some(fl);
    assert!(cal.field_boundary().is_err());
    cal.field_corners.as_mut().unwrap().far_mid = Some(far_mid);

    // Coincident with near endpoint -> rejected.
    cal.field_corners.as_mut().unwrap().near_mid = Some(nr);
    assert!(cal.field_boundary().is_err());

    // Invalid camera or out-of-range midpoint -> rejected.
    cal.field_corners.as_mut().unwrap().near_mid = Some(SourcePoint {
        camera: 5,
        position: [0.5, 0.5],
    });
    assert!(cal.field_boundary().is_err());
    cal.field_corners.as_mut().unwrap().near_mid = Some(SourcePoint {
        camera: 0,
        position: [1.2, 0.5],
    });
    assert!(cal.field_boundary().is_err());
}

#[test]
fn canonicalize_field_corners_handles_off_center_wide_pitch_and_tilted_rolled_framing() {
    use crate::projection::spherical_map::rodrigues_matrix;

    // Asymmetric wide pitch where the left goal line (x = -80) is farther from the camera
    // than the right side of the far touchline (x = +25), and near corners sit behind the camera.
    let ground = [
        Vector3::new(-80.0, -2.0, -67.0).normalize(), // FL
        Vector3::new(25.0, -2.0, -67.0).normalize(),  // FR
        Vector3::new(25.0, -2.0, 1.0).normalize(),    // NR
        Vector3::new(-80.0, -2.0, 1.0).normalize(),   // NL
    ];

    for (phys_tilt, phys_roll, cal_framing) in [
        (0.0_f64, 0.0_f64, Framing::default()),
        // Un-leveled calibration on a tilted + rolled rig.
        (0.28, -0.14, Framing::default()),
        // Partially leveled calibration with residual tilt + roll.
        (
            0.35,
            0.18,
            Framing {
                yaw: 0.0,
                tilt: 0.12,
                roll: -0.05,
            },
        ),
        // Uncorrected 180°-rolled inverted mount (`u = (0, -1, 0)`).
        (0.0, std::f64::consts::PI, Framing::default()),
        // Tilted 180°-rolled inverted mount (`Rx(30°) * Rz(180°)`).
        (
            30.0_f64.to_radians(),
            std::f64::consts::PI,
            Framing::default(),
        ),
    ] {
        let cal = Calibration::new(
            vec![Lens::flat(4096, 2048)],
            crate::projection::Cylinder::symmetric_deg(360.0, 120.0),
            cal_framing,
        );
        // R_world2rig = Rx(+tilt) * Rz(+roll)
        let r_w2r =
            rodrigues_matrix([phys_tilt, 0.0, 0.0]) * rodrigues_matrix([0.0, 0.0, phys_roll]);
        let expected: [RigPoint; 4] = ground.map(|g| {
            let r = r_w2r * g;
            RigPoint::Ray([r.x, r.y, r.z])
        });
        for order in corner_orders() {
            let permuted = order.map(|i| expected[i]);
            let canonical = cal
                .canonicalize_field_corners(permuted)
                .expect("off-center wide pitch must canonicalize");
            assert_eq!(
                canonical, expected,
                "phys_tilt={phys_tilt}, phys_roll={phys_roll}, framing={cal_framing:?}, order={order:?}"
            );
        }
    }
}
