//! Numerical and behavioral checks for the coverage candidate.

use super::*;

#[test]
fn spatial_refinement_is_bounded_and_never_uses_samples_as_proof() {
    use crate::stitch::SurfaceUv;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct RefinedSheet {
        leaf_width: f64,
        hole: bool,
        queries: Arc<AtomicUsize>,
    }
    impl SurfaceMap for RefinedSheet {
        fn sample_uv(&self, p: [f64; 2]) -> Option<SurfaceUv> {
            (!(self.hole && p[0].abs() < 0.01 && p[1].abs() < 0.01)).then_some(SurfaceUv {
                u: 0.5,
                v: 0.5,
                edge: 0.5,
            })
        }
        fn covers_ndc(&self, lo: [f64; 2], hi: [f64; 2], _: f64) -> bool {
            self.queries.fetch_add(1, Ordering::Relaxed);
            !self.hole && (0..2).all(|i| hi[i] - lo[i] <= self.leaf_width)
        }
    }
    let queries = Arc::new(AtomicUsize::new(0));
    let maps = |leaf_width, hole| {
        vec![(
            Box::new(RefinedSheet {
                leaf_width,
                hole,
                queries: queries.clone(),
            }) as Box<dyn SurfaceMap>,
            BlendRule::Opaque,
        )]
    };
    // 64 x 64 leaves require 8,191 nodes in this binary subdivision.
    for budget in [0, 1, 2048, 8190, 8191, 8192] {
        queries.store(0, Ordering::Relaxed);
        let result = certify_rect(&maps(1.0 / 32.0, false), [-1.0; 2], [1.0; 2], 0.0, budget);
        assert_eq!(
            result,
            if budget < 8191 {
                Certificate::Unknown
            } else {
                Certificate::Covered
            }
        );
        assert_eq!(queries.load(Ordering::Relaxed), budget.min(8191));
    }
    queries.store(0, Ordering::Relaxed);
    assert_eq!(
        certify_rect(&maps(2.0, false), [-1.0; 2], [1.0; 2], 0.0, 8192),
        Certificate::Covered
    );
    assert_eq!(
        queries.load(Ordering::Relaxed),
        1,
        "easy regions do not spend the larger allowance"
    );
    assert_eq!(
        certify_rect(&maps(0.0, false), [-1.0; 2], [1.0; 2], 0.0, 8192),
        Certificate::Unknown
    );
    assert_eq!(
        certify_rect(&maps(2.0, true), [-1.0; 2], [1.0; 2], 0.0, 8192),
        Certificate::Uncovered
    );
}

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
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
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
            (f64::from(result.fov_degrees) - expected).abs() < 0.003,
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
fn overflowing_cylinder_bounds_are_not_a_certificate() {
    let size = ViewportSize {
        width: 65,
        height: 37,
    };
    let cal = Calibration::new(
        vec![Lens::flat(3840, 2160)],
        crate::projection::Cylinder::symmetric_deg(360.0, 90.0),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    let maps = cal.surface_maps(
        &size,
        RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 170.0,
        },
    );
    assert!(!maps[0].0.covers_ndc([-1.0; 2], [1.0; 2], 0.0));
}

#[test]
fn continuous_certificates_never_accept_missing_pixels() {
    let mut cal = stereo();
    let size = ViewportSize {
        width: 129,
        height: 73,
    };
    let mut seed = 41_u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as u32) as f64 / u32::MAX as f64
    };
    let mut accepted = 0;
    let mut unknown = 0;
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
        let maps = cal.surface_maps(&size, pose);
        match certify(&maps, 0.0) {
            Certificate::Covered => {
                assert_eq!(exhaustive(&maps, &size), 0, "{pose:?} {cal:?}");
                accepted += 1;
            }
            Certificate::Unknown => unknown += 1,
            Certificate::Uncovered => {}
        }
    }
    eprintln!("random viewports: certified={accepted}, unknown={unknown}, total=1200");
    assert!(accepted > 100);
}

#[test]
fn extreme_lenses_and_placements_cannot_invent_support() {
    let size = ViewportSize {
        width: 97,
        height: 55,
    };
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
        let maps = cal.surface_maps(&size, pose);
        if certify(&maps, 0.0) == Certificate::Covered {
            accepted += 1;
            assert_eq!(exhaustive(&maps, &size), 0, "case {i}: {pose:?}, {cal:?}");
        }
    }
    eprintln!("extreme-domain certified cases={accepted}/2400");
    assert!(accepted > 10);
}

#[test]
fn interior_holes_and_more_than_two_surfaces_are_not_sampling_special_cases() {
    use crate::stitch::SurfaceUv;
    struct Rect {
        lo: [f64; 2],
        hi: [f64; 2],
    }
    impl SurfaceMap for Rect {
        fn sample_uv(&self, p: [f64; 2]) -> Option<SurfaceUv> {
            (0..2)
                .all(|i| p[i] >= self.lo[i] && p[i] <= self.hi[i])
                .then_some(SurfaceUv {
                    u: 0.5,
                    v: 0.5,
                    edge: 0.5,
                })
        }
        fn covers_ndc(&self, lo: [f64; 2], hi: [f64; 2], _: f64) -> bool {
            (0..2).all(|i| lo[i] >= self.lo[i] && hi[i] <= self.hi[i])
        }
    }
    let size = ViewportSize {
        width: 101,
        height: 99,
    };
    let rect = |lo, hi| {
        (
            Box::new(Rect { lo, hi }) as Box<dyn SurfaceMap>,
            BlendRule::Opaque,
        )
    };
    let maps = vec![
        rect([-1.0, -1.0], [-0.2, 1.0]),
        rect([-0.21, -1.0], [0.21, 1.0]),
        rect([0.2, -1.0], [0.6, 1.0]),
        rect([0.59, -1.0], [1.0, 1.0]),
    ];
    assert_eq!(certify(&maps, 0.0), Certificate::Covered);
    // Four surfaces surround a subpixel hole that misses every pixel centre, all corners, and the viewport centre.
    let maps = vec![
        rect([-1.0, -1.0], [0.2340, 1.0]),
        rect([0.2341, -1.0], [1.0, 1.0]),
        rect([-1.0, -1.0], [1.0, 0.3450]),
        rect([-1.0, 0.3451], [1.0, 1.0]),
    ];
    assert_eq!(exhaustive(&maps, &size), 0);
    assert_eq!(certify(&maps, 0.0), Certificate::Uncovered);
}

#[test]
fn swept_certificates_contain_intermediate_rendered_views() {
    let mut cases = vec![stereo()];
    for arc_deg in [30.0, 180.0, 270.0, 360.0] {
        cases.push(Calibration::new(
            vec![Lens::flat(3840, 2160)],
            crate::projection::Cylinder::symmetric_deg(arc_deg, 90.0),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        ));
    }
    let size = ViewportSize {
        width: 65,
        height: 37,
    };
    let mut seed = 819_u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as u32) as f64 / u32::MAX as f64
    };
    let mut accepted = 0;
    for mut cal in cases {
        for _ in 0..300 {
            cal.framing.tilt = (random() - 0.5) * 0.8;
            cal.framing.roll = (random() - 0.5) * 0.8;
            let a = RenderPose {
                yaw: ((random() - 0.5) * 6.0) as f32,
                pitch: ((random() - 0.5) * 0.8) as f32,
                fov_degrees: (5.0 + 45.0 * random()) as f32,
            };
            let b = RenderPose {
                yaw: a.yaw + ((random() - 0.5) * 0.25) as f32,
                pitch: a.pitch + ((random() - 0.5) * 0.15) as f32,
                fov_degrees: (a.fov_degrees + ((random() - 0.5) * 12.0) as f32).max(1.0),
            };
            if certify_sweep_enclosure(&cal, &size, a, b, 2048) != Certificate::Covered {
                continue;
            }
            accepted += 1;
            for step in 0..=20 {
                let pose = interpolate(a, b, step as f32 / 20.0);
                let maps = cal.surface_maps(&size, pose);
                assert_eq!(
                    exhaustive(&maps, &size),
                    0,
                    "{a:?} -> {b:?}, step={step}, {cal:?}"
                );
            }
        }
    }
    eprintln!("certified swept paths={accepted}/1500, 21 exhaustive intermediate views each");
    assert!(accepted > 100);
}

#[test]
fn four_corners_and_center_do_not_prove_cylinder_support() {
    let cal = Calibration::new(
        vec![Lens::flat(3840, 2160)],
        crate::projection::Cylinder {
            lon_min: -std::f64::consts::PI,
            lon_max: std::f64::consts::PI,
            v_min: -0.55,
            v_max: 0.55,
        },
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    let size = ViewportSize {
        width: 401,
        height: 101,
    };
    let maps = cal.surface_maps(
        &size,
        RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 90.0,
        },
    );
    for (x, y) in [(0, 0), (400, 0), (0, 100), (400, 100), (200, 50)] {
        assert!(maps[0].0.sample_uv(size.pixel_ndc(x, y)).is_some());
    }
    assert!(maps[0].0.sample_uv(size.pixel_ndc(200, 0)).is_none());
    assert_eq!(certify(&maps, 0.0), Certificate::Uncovered);
}

#[test]
fn certified_rectangles_match_all_pixel_oracle() {
    let mut cases = vec![stereo()];
    for arc_deg in [30.0, 180.0, 270.0, 360.0] {
        cases.push(Calibration::new(
            vec![Lens::flat(3840, 2160)],
            crate::projection::Cylinder::symmetric_deg(arc_deg, 90.0),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        ));
    }
    let mut checked = 0;
    for mut cal in cases {
        for (tilt, roll) in [(0.0, 0.0), (0.25, 0.3)] {
            cal.framing.tilt = tilt;
            cal.framing.roll = roll;
            for (width, height) in [(65, 37), (37, 65)] {
                let size = ViewportSize { width, height };
                for yaw in [-2.8, -1.6, -1.0, 0.0, 1.0, 1.6, 2.8] {
                    for pitch in [-0.4, 0.0, 0.4] {
                        for fov_degrees in [10.0, 30.0, 60.0, 100.0] {
                            let pose = RenderPose {
                                yaw,
                                pitch,
                                fov_degrees,
                            };
                            let maps = cal.surface_maps(&size, pose);
                            let (result, work) = covered(&maps, &size);
                            let missing = exhaustive(&maps, &size);
                            assert_eq!(
                                result,
                                missing == 0,
                                "{} tilt={tilt} roll={roll} {size:?} {pose:?} missing={missing}, work={work}",
                                cal.projection.name()
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("checked {checked} complete viewports against every output pixel");
}

#[test]
fn coverage_check_work_at_output_resolution() {
    let cal = stereo();
    for (width, height) in [(65, 37), (1920, 1080), (3840, 2160)] {
        let size = ViewportSize { width, height };
        for yaw in [-1.0, 0.0, 1.0] {
            let pose = RenderPose {
                yaw,
                pitch: 0.0,
                fov_degrees: 30.0,
            };
            let maps = cal.surface_maps(&size, pose);
            let start = std::time::Instant::now();
            let (result, work) = covered(&maps, &size);
            eprintln!(
                "{size:?} yaw={yaw}: covered={result}, work={work}, time={:?}",
                start.elapsed()
            );
            assert!(result);
        }
    }
}

#[test]
fn outline_detects_narrow_exterior_notches_between_corners() {
    use crate::stitch::SurfaceUv;
    for x in [-0.73123, 0.12345, 0.67891] {
        for width in [1e-2, 1e-5, 1e-8] {
            struct Notch(f64, f64);
            impl SurfaceMap for Notch {
                fn sample_uv(&self, p: [f64; 2]) -> Option<SurfaceUv> {
                    (p[1] < 0.8 || (p[0] - self.0).abs() > self.1).then_some(SurfaceUv {
                        u: 0.5,
                        v: 0.5,
                        edge: 0.5,
                    })
                }
                fn covers_ndc(&self, lo: [f64; 2], hi: [f64; 2], _: f64) -> bool {
                    hi[1] < 0.8 || hi[0] < self.0 - self.1 || lo[0] > self.0 + self.1
                }
            }
            let maps: Vec<(Box<dyn SurfaceMap>, BlendRule)> =
                vec![(Box::new(Notch(x, width)), BlendRule::Opaque)];
            assert!(!certify_outline_covered(
                &maps, [-1.0; 2], [1.0; 2], 0.0, 2048
            ));
            assert!(!certify_outline_covered(&maps, [-1.0; 2], [1.0; 2], 0.0, 1));
        }
    }
}

#[test]
fn certify_pose_rect_agrees_with_exhaustive_pixels_and_rejects_polar_holes() {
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
            let input = super::super::PreparedInput::new(&cal);
            for (width, height) in [(160, 90), (90, 160), (160, 40)] {
                let size = ViewportSize { width, height };
                let aspect = f64::from(width) / f64::from(height);
                for i in 0..40 {
                    let pose = RenderPose {
                        yaw: -0.9 + (i * 23 % 40) as f32 * 0.045,
                        pitch: -0.4 + (i * 13 % 40) as f32 * 0.02,
                        fov_degrees: 20.0 + (i % 5) as f32 * 10.0,
                    };
                    if !certify_pose_rect(&input, aspect, pose, 512) {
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
    let input = super::super::PreparedInput::new(&cyl360);
    let polar_pose = RenderPose {
        yaw: 0.0,
        pitch: 68.0_f32.to_radians(),
        fov_degrees: 90.0,
    };
    assert!(
        !certify_pose_rect(&input, 160.0 / 90.0, polar_pose, 512),
        "must reject enclosed north-pole hole inside viewport"
    );
}

#[test]
fn certify_pose_rect_rejects_fisheye_antipode_hole_and_multi_camera_ring_hole() {
    // 1. Single >180° fisheye camera covering the entire sphere except a ~0.02 rad cap
    //    around its antipode (0, 0, +1). When the viewport encloses the antipode off-center,
    //    all 4 edges and [0, 0] are covered by the single camera, yet the antipode hole lies
    //    inside the viewport and must be rejected.
    let ultra_wide = Calibration::new(
        vec![Lens::fisheye(
            3840, 3840, 400.0, 400.0, 1920.0, 1920.0, [0.0; 4],
        )],
        CameraRig::single(),
        Framing::default(),
    );
    let wide_input = super::super::PreparedInput::new(&ultra_wide);
    // Looking forward (antipode strictly behind): must certify cleanly.
    assert!(certify_pose_rect(
        &wide_input,
        16.0 / 9.0,
        RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 120.0,
        },
        512
    ));
    // Looking near the antipode (0, 0, +1) with antipode centered AND off-center (so [0, 0] is covered).
    for (yaw, pitch) in [
        (std::f32::consts::PI, 0.0),
        (std::f32::consts::PI + 0.18, 0.12),
    ] {
        let pose = RenderPose {
            yaw,
            pitch,
            fov_degrees: 60.0,
        };
        assert!(
            !certify_pose_rect(&wide_input, 16.0 / 9.0, pose, 512),
            "must reject enclosed fisheye antipode hole for {pose:?}"
        );
    }

    // 2. Four-camera ring leaving a small square interior hole around (0, 0, -1) while
    //    covering all 4 viewport edges and [0, 0] (off-center pose), verifying exact 2D
    //    interior-hole rejection.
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
    let ring_input = super::super::PreparedInput::new(&ring);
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
        assert!(
            ring_maps.iter().any(|(s, _)| s.sample_uv(pt).is_some()),
            "ring fixture corners and center must be covered at {pt:?}"
        );
    }
    assert!(
        exhaustive(&ring_maps, &check_size) > 0,
        "test fixture must actually contain an interior hole"
    );
    assert!(
        !certify_pose_rect(&ring_input, 1.0, hole_pose, 512),
        "must reject multi-camera interior hole"
    );

    // 3. Off-sensor principal point crossing CPU (`r_xy < 1e-12`) and GPU (`r_xy <= 1e-7`)
    //    optical-axis scale-zero cutoffs: verify the continuous projection lands strictly
    //    inside `[0, 1]²` (making this test non-vacuous) while the interval certificates and
    //    `certify_pose_rect` reject the pose so neither CPU nor GPU renders black pixels.
    let lens_l = Lens::fisheye(1000, 1000, 4000.0, 2000.0, -0.00012, 500.0, [0.0; 4]);
    let lens_r = Lens::fisheye(1000, 1000, 4000.0, 2000.0, 1000.00012, 500.0, [0.0; 4]);
    let off_pp = Calibration::new(
        vec![lens_l, lens_r],
        CameraRig::dual_yaw(1.0e-7, 0.0),
        Framing::default(),
    );
    off_pp.validate().expect("off-sensor pp test rig is valid");
    let off_input = super::super::PreparedInput::new(&off_pp);
    let PreparedInput::CameraRig(ref off_rig) = off_input else {
        panic!("expected CameraRig");
    };
    // Verify non-vacuity: across [4e-8, 8e-8] in x (inside the GPU 1e-7 cutoff), the
    // continuous formula `cx/w + (fx/w) * x` is strictly inside (0, 1).
    let cx_norm = -0.00012 / 1000.0;
    let fx_norm = 4000.0 / 1000.0;
    for x in [4.0e-8_f64, 8.0e-8_f64] {
        let u_continuous = cx_norm + fx_norm * x;
        assert!(
            (0.0..=1.0).contains(&u_continuous),
            "test precondition failed: continuous u={u_continuous} must lie in [0, 1]"
        );
    }
    let axis_pose = RenderPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 3.0,
    };
    assert!(
        !certify_pose_rect(&off_input, 1.0, axis_pose, 512),
        "must reject off-sensor principal point crossing GPU/CPU axis cutoff"
    );
    let tiny_box = [
        super::super::interval::Interval::new(4.0e-8, 8.0e-8),
        super::super::interval::Interval::new(-1.0e-8, 1.0e-8),
        super::super::interval::Interval::point(-1.0),
    ];
    assert!(
        !off_rig.cameras[0].covers_cam_ray_interval(tiny_box),
        "covers_cam_ray_interval must reject off-sensor principal point in axis cutoff zone"
    );
    assert!(
        !off_rig.cameras[0].covers_cam_segment(
            [
                super::super::interval::Interval::point(4.0e-8),
                super::super::interval::Interval::point(0.0),
                super::super::interval::Interval::point(-1.0),
            ],
            [
                super::super::interval::Interval::point(8.0e-8),
                super::super::interval::Interval::point(0.0),
                super::super::interval::Interval::point(-1.0),
            ],
        ),
        "covers_cam_segment must reject off-sensor principal point in axis cutoff zone"
    );
}
