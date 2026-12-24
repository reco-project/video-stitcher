//! Soundness checks for chart-ball certification and [`cube::CubeCoverage`].

use super::*;

#[test]
fn narrow_cylinder_fit_matches_perspective_limit_and_keeps_orientation() {
    let cal = Calibration::new(
        vec![Lens::flat(3840, 2160)],
        crate::projection::Cylinder {
            lon_min: -15.0_f64.to_radians(),
            lon_max: 15.0_f64.to_radians(),
            v_min: -0.45,
            v_max: 0.45,
        },
        Framing::default(),
    );
    for (width, height) in [(65, 37), (37, 65), (400, 20)] {
        let size = ViewportSize { width, height };
        let request = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 100.0,
        };
        let expected = 2.0
            * ((15_f64.to_radians().tan() / size.aspect_ratio() as f64).min(0.45))
                .atan()
                .to_degrees();
        let result = fit_fov(&cal, &size, request).unwrap();
        assert_eq!((result.yaw, result.pitch), (request.yaw, request.pitch));
        assert!(
            (f64::from(result.fov_degrees) - expected).abs() < 0.01,
            "{size:?}: {result:?}, expected={expected}"
        );
        let missing = fit_fov(
            &cal,
            &size,
            RenderPose {
                yaw: 2.0,
                ..request
            },
        );
        assert!(
            missing.is_none(),
            "must not invent a fit facing the unpainted side"
        );
    }
}

#[test]
fn overflowing_cylinder_and_four_corners_only_are_rejected() {
    let cal_over = Calibration::new(
        vec![Lens::flat(3840, 2160)],
        crate::projection::Cylinder::symmetric_deg(360.0, 90.0),
        Framing::default(),
    );
    let input_over = PreparedInput::new(&cal_over);
    assert!(!certify_chart(
        &input_over,
        SphericalMap::Perspective(RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 170.0,
        }),
        65.0 / 37.0,
        4096,
    ));

    // Four corners and center are covered while the top midpoint dips outside the cylinder.
    let cal_dip = Calibration::new(
        vec![Lens::flat(3840, 2160)],
        crate::projection::Cylinder {
            lon_min: -std::f64::consts::PI,
            lon_max: std::f64::consts::PI,
            v_min: -0.55,
            v_max: 0.55,
        },
        Framing::default(),
    );
    let size = ViewportSize {
        width: 401,
        height: 101,
    };
    let pose = RenderPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 90.0,
    };
    let maps = cal_dip.surface_maps(&size, pose);
    for (x, y) in [(0, 0), (400, 0), (0, 100), (400, 100), (200, 50)] {
        assert!(maps[0].0.sample_uv(size.pixel_ndc(x, y)).is_some());
    }
    assert!(maps[0].0.sample_uv(size.pixel_ndc(200, 0)).is_none());
    let input_dip = PreparedInput::new(&cal_dip);
    assert!(!certify_chart(
        &input_dip,
        SphericalMap::Perspective(pose),
        401.0 / 101.0,
        4096,
    ));
}

#[test]
fn continuous_certificates_never_accept_missing_pixels() {
    let mut cal = stereo();
    let size = ViewportSize {
        width: 129,
        height: 73,
    };
    let aspect = f64::from(size.width) / f64::from(size.height);
    let mut seed = 41_u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as u32) as f64 / u32::MAX as f64
    };
    let mut accepted = 0;
    for _ in 0..1200 {
        for lens in &mut cal.lenses {
            lens.correction = random() as f32;
            lens.fx = 1200.0 + 1800.0 * random();
            lens.fy = 1200.0 + 1800.0 * random();
            lens.cx = 1700.0 + 400.0 * random();
            lens.cy = 850.0 + 350.0 * random();
        }
        cal.framing.tilt = (random() - 0.5) * 0.8;
        cal.framing.roll = (random() - 0.5) * 0.8;
        let topo = cal.projection.camera_rig_mut().unwrap();
        topo.cameras[0].rotation[0] = (random() - 0.5) * 0.2;
        topo.cameras[1].rotation[2] = (random() - 0.5) * 0.2;
        let pose = RenderPose {
            yaw: ((random() - 0.5) * 3.0) as f32,
            pitch: ((random() - 0.5) * 0.8) as f32,
            fov_degrees: (10.0 + 60.0 * random()) as f32,
        };
        let input = PreparedInput::new(&cal);
        if certify_chart(&input, SphericalMap::Perspective(pose), aspect, 2048) {
            let maps = cal.surface_maps(&size, pose);
            assert_eq!(exhaustive(&maps, &size), 0, "{pose:?} {cal:?}");
            accepted += 1;
        }
    }
    assert!(accepted > 100);
}

#[test]
fn extreme_lenses_and_placements_cannot_invent_support() {
    let size = ViewportSize {
        width: 97,
        height: 55,
    };
    let aspect = f64::from(size.width) / f64::from(size.height);
    let mut seed = 317_u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as u32) as f64 / u32::MAX as f64
    };
    let mut accepted = 0;
    for i in 0..2400 {
        let mut cal = stereo();
        cal.framing.yaw = (random() - 0.5) * 3.0;
        cal.framing.tilt = (random() - 0.5) * 3.0;
        cal.framing.roll = (random() - 0.5) * 3.0;
        for lens in &mut cal.lenses {
            lens.fx = 200.0 + random() * 6000.0;
            lens.fy = 200.0 + random() * 6000.0;
            lens.cx = random() * 3840.0;
            lens.cy = random() * 2160.0;
            lens.distortion = [
                (random() - 0.5) * 2.0,
                (random() - 0.5) * 1.5,
                (random() - 0.5) * 0.3,
                (random() - 0.5) * 0.08,
            ];
            lens.correction = [0.0, 0.4, 1.0][i % 3];
        }
        let rig = cal.projection.camera_rig_mut().unwrap();
        let sep = (30.0 + random() * 80.0).to_radians();
        rig.cameras[0].rotation = [(random() - 0.5) * 0.6, -0.5 * sep, (random() - 0.5) * 0.6];
        rig.cameras[1].rotation = [(random() - 0.5) * 0.6, 0.5 * sep, (random() - 0.5) * 0.6];
        cal.validate().unwrap();
        let pose = RenderPose {
            yaw: ((random() - 0.5) * 6.0) as f32,
            pitch: ((random() - 0.5) * 2.0) as f32,
            fov_degrees: (1.0 + random() * 150.0) as f32,
        };
        let input = PreparedInput::new(&cal);
        if certify_chart(&input, SphericalMap::Perspective(pose), aspect, 2048) {
            let maps = cal.surface_maps(&size, pose);
            accepted += 1;
            assert_eq!(exhaustive(&maps, &size), 0, "case {i}: {pose:?}, {cal:?}");
        }
    }
    assert!(accepted > 10);
}

#[test]
fn certify_chart_handles_tilted_panini_cylinder_equirectangular_and_ring_holes() {
    let size = ViewportSize {
        width: 120,
        height: 90,
    };
    let mut cal = stereo();
    cal.framing.tilt = 15.0_f64.to_radians();
    cal.framing.roll = 5.0_f64.to_radians();
    let input = PreparedInput::new(&cal);

    // Tilted Panini output charts must agree with exhaustive pixel sampling (zero black).
    for (d, axis_pitch) in [(0.0, 0.0), (1.0, 0.25), (1.5, -0.30)] {
        let fit = cal
            .fit_map(native::FitMapRequest::Panini { d, axis_pitch }, Some(640))
            .unwrap();
        assert!(certify_chart(&input, fit.map, 1.0, 8192));
        let maps = cal.chart_surface_maps(&size, fit.map);
        assert_eq!(
            exhaustive(&maps, &size),
            0,
            "tilted Panini d={d} axis_pitch={axis_pitch} leaked black pixels"
        );
    }

    // Cylinder and Equirectangular outputs on a full-360° cylinder.
    let cyl_cal = Calibration::new(
        vec![Lens::flat(3840, 1080)],
        crate::projection::Cylinder::symmetric_deg(360.0, 90.0),
        Framing::default(),
    );
    let cyl_in = PreparedInput::new(&cyl_cal);
    assert!(certify_chart(
        &cyl_in,
        SphericalMap::Cylinder(crate::projection::Cylinder::symmetric_deg(360.0, 88.0)),
        1.0,
        8192,
    ));
    assert!(!certify_chart(
        &cyl_in,
        SphericalMap::Cylinder(crate::projection::Cylinder::symmetric_deg(360.0, 92.0)),
        1.0,
        8192,
    ));
    assert!(certify_chart(
        &cyl_in,
        SphericalMap::Equirectangular(crate::projection::Equirectangular {
            lon_min: -PI,
            lon_max: PI,
            lat_min: -44.0_f64.to_radians(),
            lat_max: 44.0_f64.to_radians(),
        }),
        1.0,
        8192,
    ));
    assert!(!certify_chart(
        &cyl_in,
        SphericalMap::Equirectangular(crate::projection::Equirectangular::full_360()),
        1.0,
        8192,
    ));
}

#[test]
fn cube_coverage_agrees_with_exhaustive_pixels_and_rejects_polar_holes() {
    let cylinder = Calibration::new(
        vec![Lens::flat(3840, 2000)],
        crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
        Framing::default(),
    );
    let mut checked = 0;
    for mut cal in [stereo(), cylinder] {
        for (tilt, roll) in [(0.0, 0.0), (0.25, -0.3), (-0.3, 0.4)] {
            cal.framing.tilt = tilt;
            cal.framing.roll = roll;
            let input = PreparedInput::new(&cal);
            let cube = cube::CubeCoverage::build(&input).unwrap();
            for (width, height) in [(160, 90), (90, 160), (160, 40)] {
                let size = ViewportSize { width, height };
                let aspect = f64::from(width) / f64::from(height);
                for i in 0..40 {
                    let pose = RenderPose {
                        yaw: -0.9 + (i * 23 % 40) as f32 * 0.045,
                        pitch: -0.4 + (i * 13 % 40) as f32 * 0.02,
                        fov_degrees: 20.0 + (i % 5) as f32 * 10.0,
                    };
                    if !cube.is_covered(aspect, pose) {
                        continue;
                    }
                    let maps = cal.surface_maps(&size, pose);
                    assert_eq!(exhaustive(&maps, &size), 0, "{pose:?}");
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 100);

    // Interior polar hole inside a 360° cylinder whose 4 edges and center [0,0] are all covered.
    let cyl360 = Calibration::new(
        vec![Lens::flat(3840, 2160)],
        crate::projection::Cylinder::symmetric_deg(360.0, 140.0),
        Framing::default(),
    );
    let input = PreparedInput::new(&cyl360);
    let cube = cube::CubeCoverage::build(&input).unwrap();
    let polar_pose = RenderPose {
        yaw: 0.0,
        pitch: 68.0_f32.to_radians(),
        fov_degrees: 90.0,
    };
    assert!(
        !cube.is_covered(160.0 / 90.0, polar_pose),
        "must reject enclosed north-pole hole inside viewport"
    );
    assert!(
        !certify_chart(
            &input,
            SphericalMap::Perspective(polar_pose),
            160.0 / 90.0,
            4096,
        ),
        "chart-ball certifier must also reject enclosed north-pole hole"
    );
}

#[test]
fn cube_coverage_and_chart_certifier_reject_antipode_ring_and_axis_holes() {
    // 1. Single >180° fisheye camera leaving a small antipode hole around (0, 0, +1).
    let ultra_wide = Calibration::new(
        vec![Lens::fisheye(
            3840, 3840, 400.0, 400.0, 1920.0, 1920.0, [0.0; 4],
        )],
        CameraRig::single(),
        Framing::default(),
    );
    let wide_input = PreparedInput::new(&ultra_wide);
    let wide_cube = cube::CubeCoverage::build(&wide_input).unwrap();
    assert!(wide_cube.is_covered(
        16.0 / 9.0,
        RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 120.0,
        },
    ));
    for (yaw, pitch) in [
        (std::f32::consts::PI, 0.0),
        (std::f32::consts::PI + 0.18, 0.12),
    ] {
        let pose = RenderPose {
            yaw,
            pitch,
            fov_degrees: 60.0,
        };
        assert!(!wide_cube.is_covered(16.0 / 9.0, pose));
        assert!(!certify_chart(
            &wide_input,
            SphericalMap::Perspective(pose),
            16.0 / 9.0,
            4096,
        ));
    }

    // 2. Four-camera ring leaving a small square interior hole around (0, 0, -1).
    let lr_lens = Lens::fisheye(1000, 1000, 900.0, 500.0, 500.0, 500.0, [0.0; 4]);
    let tb_lens = Lens::fisheye(1000, 1000, 500.0, 900.0, 500.0, 500.0, [0.0; 4]);
    let ring = Calibration::new(
        vec![lr_lens.clone(), lr_lens, tb_lens.clone(), tb_lens],
        CameraRig {
            cameras: vec![
                crate::projection::RigCamera {
                    rotation: [0.0, -0.62, 0.0],
                    seam_bias_rad: 0.0,
                },
                crate::projection::RigCamera {
                    rotation: [0.0, 0.62, 0.0],
                    seam_bias_rad: 0.0,
                },
                crate::projection::RigCamera {
                    rotation: [0.62, 0.0, 0.0],
                    seam_bias_rad: 0.0,
                },
                crate::projection::RigCamera {
                    rotation: [-0.62, 0.0, 0.0],
                    seam_bias_rad: 0.0,
                },
            ],
            blend_width_rad: 0.0,
        },
        Framing::default(),
    );
    let ring_input = PreparedInput::new(&ring);
    let ring_cube = cube::CubeCoverage::build(&ring_input).unwrap();
    let hole_pose = RenderPose {
        yaw: 0.12,
        pitch: 0.12,
        fov_degrees: 50.0,
    };
    let check_size = ViewportSize {
        width: 120,
        height: 120,
    };
    let ring_maps = ring.surface_maps(&check_size, hole_pose);
    for pt in [
        [0.0, 0.0],
        [-1.0, -1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [1.0, 1.0],
    ] {
        assert!(ring_maps.iter().any(|(s, _)| s.sample_uv(pt).is_some()));
    }
    assert!(exhaustive(&ring_maps, &check_size) > 0);
    assert!(!ring_cube.is_covered(1.0, hole_pose));
    assert!(!certify_chart(
        &ring_input,
        SphericalMap::Perspective(hole_pose),
        1.0,
        4096,
    ));

    // 3. Off-sensor principal point crossing CPU (`r_xy < 1e-12`) and GPU (`r_xy <= 1e-7`) cutoffs.
    let lens_l = Lens::fisheye(1000, 1000, 4000.0, 2000.0, -0.00012, 500.0, [0.0; 4]);
    let lens_r = Lens::fisheye(1000, 1000, 4000.0, 2000.0, 1000.00012, 500.0, [0.0; 4]);
    let off_pp = Calibration::new(
        vec![lens_l, lens_r],
        CameraRig::dual_yaw(1.0e-7, 0.0),
        Framing::default(),
    );
    off_pp.validate().expect("off-sensor pp test rig is valid");
    let off_input = PreparedInput::new(&off_pp);
    let off_cube = cube::CubeCoverage::build(&off_input).unwrap();
    let axis_pose = RenderPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 3.0,
    };
    assert!(!off_cube.is_covered(1.0, axis_pose));
    assert!(!certify_chart(
        &off_input,
        SphericalMap::Perspective(axis_pose),
        1.0,
        4096,
    ));
}
