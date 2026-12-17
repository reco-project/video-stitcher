use super::*;
use crate::direct::kernel::Pair;
use reco_core::calibration::{Framing, Lens};
use reco_core::projection::CameraRig;

fn test_seed() -> Calibration {
    let lens = Lens::fisheye(640, 480, 384.0, 384.0, 320.0, 240.0, [0.0; 4]);
    Calibration::new(
        vec![lens.clone(), lens],
        CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
        Framing::default(),
    )
}

fn consistent_stage(calibration: &Calibration) -> Stage {
    let points: Vec<_> = (0..49)
        .map(|i| [0.80 + (i % 7) as f64 * 0.002, 0.4 + (i / 7) as f64 * 0.002])
        .collect();
    let right = std::sync::Arc::new(
        (0..64 * 48)
            .map(|i| (i as f64 * 0.37).sin() * 0.1 + 0.4)
            .collect::<Vec<_>>(),
    );
    let construct = |target| {
        Stage::new(
            64,
            48,
            49,
            points.clone(),
            vec![Pair {
                target,
                right: std::sync::Arc::clone(&right),
            }],
        )
        .unwrap()
    };
    let mut target = Vec::new();
    assert_eq!(
        construct(vec![0.0; 49])
            .residual(calibration, &mut target)
            .unwrap(),
        0
    );
    construct(target)
}

#[test]
fn equal_bound_fixed_lenses_are_preserved_bit_for_bit() {
    let seed = test_seed();
    let stage = consistent_stage(&seed);
    let interrupted = AtomicBool::new(false);
    let control = Control {
        interrupted: &interrupted,
        deadline: Instant::now() + Duration::from_secs(10),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();

    // Placement-only locks both lenses.
    let spec_fixed = SolveSpec::placement_only(&seed).unwrap();
    let sol = solve_native(
        seed.clone(),
        vec![0.0; N],
        spec_fixed,
        &stage,
        None,
        &pool,
        &control,
    )
    .unwrap();
    assert!(sol.success, "{}", sol.status);
    assert_eq!(sol.calibration.lenses[0], seed.lenses[0]);
    assert_eq!(sol.calibration.lenses[1], seed.lenses[1]);

    // Mixed optics locks the supplied lens strictly while freeing the peer.
    for fixed in 0..2 {
        let mut free = [true; 2];
        free[fixed] = false;
        let spec = SolveSpec::blind(&seed, free).unwrap();
        let sol = solve_native(
            seed.clone(),
            vec![0.0; N],
            spec,
            &stage,
            None,
            &pool,
            &control,
        )
        .unwrap();
        assert!(sol.success, "{}", sol.status);
        assert_eq!(sol.calibration.lenses[fixed], seed.lenses[fixed]);
    }
}

#[test]
fn supplied_trim_locks_k2_to_k4_and_bounds_fx_k1_cy() {
    let seed = test_seed();
    let spec = SolveSpec::supplied_trim(&seed).unwrap();
    for cam in 0..2 {
        let base = PLACEMENT + cam * OPTICS_PER_CAM;
        assert!(!spec.is_fixed(base)); // fx
        assert!(!spec.is_fixed(base + 1)); // k1
        assert!(spec.is_fixed(base + 2)); // k2 locked
        assert!(spec.is_fixed(base + 3)); // k3 locked
        assert!(spec.is_fixed(base + 4)); // k4 locked
        assert!(!spec.is_fixed(base + 5)); // cy
    }

    // Verify decoded endpoints hit exact ±5% on fx/fy, ±0.05 on k1, ±3% on cy, and lock k2..k4.
    let lo_cal = decode_parameters(&seed, &spec.lower).unwrap();
    let hi_cal = decode_parameters(&seed, &spec.upper).unwrap();
    for cam in 0..2 {
        let s = &seed.lenses[cam];
        let lo = &lo_cal.lenses[cam];
        let hi = &hi_cal.lenses[cam];
        assert!(
            (lo.fx / s.fx - 0.95).abs() < 1e-12,
            "lo.fx={}",
            lo.fx / s.fx
        );
        assert!(
            (hi.fx / s.fx - 1.05).abs() < 1e-12,
            "hi.fx={}",
            hi.fx / s.fx
        );
        assert!((lo.fy / s.fy - 0.95).abs() < 1e-12);
        assert!((hi.fy / s.fy - 1.05).abs() < 1e-12);
        assert!(((lo.distortion[0] - s.distortion[0]) - (-0.05)).abs() < 1e-12);
        assert!(((hi.distortion[0] - s.distortion[0]) - 0.05).abs() < 1e-12);
        for k in 1..4 {
            assert_eq!(lo.distortion[k], s.distortion[k]);
            assert_eq!(hi.distortion[k], s.distortion[k]);
        }
        let dim = f64::from(s.width.max(s.height));
        assert!(((lo.cy - s.cy) / dim - (-0.03)).abs() < 1e-12);
        assert!(((hi.cy - s.cy) / dim - 0.03).abs() < 1e-12);
    }
}

#[test]
fn trf_stays_inside_sensor_domain_via_cushion_and_nan_rejection() {
    let mut seed = test_seed();
    // Place lens[1] just inside the valid equidistant capacity boundary (margin ~5e-5 > 0).
    let capacity = (std::f64::consts::PI - 0.02) - 1e-6;
    seed.lenses[1].fx = 400.0 / (capacity - 5e-5);
    seed.lenses[1].fy = seed.lenses[1].fx;
    assert!(sensor_margin(&seed).unwrap() > 0.0);

    let stage = consistent_stage(&seed);
    let interrupted = AtomicBool::new(false);
    let control = Control {
        interrupted: &interrupted,
        deadline: Instant::now() + Duration::from_secs(10),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let spec = SolveSpec::blind(&seed, [true, true]).unwrap();
    let sol = solve_native(seed, vec![0.0; N], spec, &stage, None, &pool, &control).unwrap();
    assert!(sol.success, "status={}", sol.status);
    assert!(
        sol.margin >= 0.0,
        "TRF must never leave the valid sensor domain, got margin={}",
        sol.margin
    );
}

#[test]
fn infeasible_seed_and_cancellation_are_rejected_cleanly() {
    let mut seed = test_seed();
    let stage = consistent_stage(&seed);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();

    // Cancelled before solve starts.
    let cancelled = AtomicBool::new(true);
    let ctrl_cancel = Control {
        interrupted: &cancelled,
        deadline: Instant::now() + Duration::from_secs(10),
    };
    let spec = SolveSpec::placement_only(&seed).unwrap();
    assert_eq!(
        solve_native(
            seed.clone(),
            vec![0.0; N],
            spec,
            &stage,
            None,
            &pool,
            &ctrl_cancel
        )
        .unwrap_err(),
        "calibration cancelled"
    );

    // Seed outside sensor domain is rejected immediately.
    let capacity = (std::f64::consts::PI - 0.02) - 1e-6;
    seed.lenses[0].fx = 400.0 / (capacity + 1e-3);
    seed.lenses[0].fy = seed.lenses[0].fx;
    assert!(sensor_margin(&seed).unwrap() < 0.0);
    let active = AtomicBool::new(false);
    let ctrl_ok = Control {
        interrupted: &active,
        deadline: Instant::now() + Duration::from_secs(10),
    };
    let spec = SolveSpec::blind(&seed, [true, true]).unwrap();
    assert!(solve_native(seed, vec![0.0; N], spec, &stage, None, &pool, &ctrl_ok).is_err());
}

#[test]
fn trf_recovers_perturbed_rig_placement_on_synthetic_stage() {
    let truth = test_seed();
    let stage = consistent_stage(&truth);
    let mut delta = [0.0; N];
    delta[0] = 0.25;
    delta[1] = -0.20;
    delta[2] = 0.15;
    let perturbed = decode_parameters(&truth, &delta).unwrap();
    let interrupted = AtomicBool::new(false);
    let control = Control {
        interrupted: &interrupted,
        deadline: Instant::now() + Duration::from_secs(10),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let spec = SolveSpec::placement_only(&perturbed).unwrap();
    let sol = solve_native(perturbed, vec![0.0; N], spec, &stage, None, &pool, &control).unwrap();
    assert!(sol.success, "status={}", sol.status);
    let (photo, lost) = photometric_soft_l1_cost(&stage, &sol.calibration, || Ok(())).unwrap();
    assert_eq!(lost, 0);
    assert!(
        photo < 1e-5,
        "expected near-zero photometric cost, got {photo}"
    );
}

#[test]
fn blind_field_corner_residuals_tighten_outer_wing_bow_without_hurting_overlap() {
    use crate::field_corners::{FieldCornerConstraints, level_framing_from_field_corners};
    use nalgebra::Vector3;
    use reco_core::calibration::FieldCorners;
    use reco_core::projection::{
        SourcePoint, camera_rig::NormalizedKb4, spherical_map::rodrigues_matrix,
    };

    // Ground-truth tilted wide-angle rig with barrel distortion (k1 = -0.10) and outer-wing corners.
    let true_lens = Lens::fisheye(
        640,
        480,
        280.0,
        280.0,
        320.0,
        240.0,
        [-0.10, 0.01, 0.0, 0.0],
    );
    let true_rig = CameraRig::dual_yaw(56.0_f64.to_radians(), 0.05);
    let truth = Calibration::new(
        vec![true_lens.clone(), true_lens.clone()],
        true_rig.clone(),
        Framing::default(),
    );
    // Multi-band synthetic overlap stage (9 patches spanning upper/middle/lower overlap)
    // so 15-DOF blind optimization is well-conditioned just like real footage.
    let map01 = truth.source_correspondence(0, 1).unwrap();
    let mut points = Vec::new();
    for &u0 in &[0.72, 0.80, 0.88] {
        for &v0 in &[0.20, 0.50, 0.80] {
            let patch: Vec<[f64; 2]> = (0..49)
                .map(|i| [u0 + (i % 7) as f64 * 0.003, v0 + (i / 7) as f64 * 0.003])
                .collect();
            if patch.iter().all(|&p| map01.map(p).is_some()) {
                points.extend(patch);
            }
        }
    }
    assert!(points.len() >= 49 * 6);
    let right = std::sync::Arc::new(
        (0..64 * 48)
            .map(|i| {
                let (x, y) = ((i % 64) as f64, (i / 64) as f64);
                0.5 + 0.2 * (0.43 * x + 0.31 * y).sin() + 0.15 * (0.29 * x - 0.53 * y).cos()
            })
            .collect::<Vec<_>>(),
    );
    let mut target = Vec::new();
    assert_eq!(
        Stage::new(
            64,
            48,
            49,
            points.clone(),
            vec![Pair {
                target: vec![0.0; points.len()],
                right: std::sync::Arc::clone(&right),
            }],
        )
        .unwrap()
        .residual(&truth, &mut target)
        .unwrap(),
        0
    );
    let stage = Stage::new(64, 48, 49, points, vec![Pair { target, right }]).unwrap();

    // Project a wide tilted field whose far corners sit in the outer wings (~±57 deg azimuth)
    // and whose far_mid sits in camera 1 (no overlap assumption).
    let tilt = 0.42_f64; // ~24 deg downward tilt
    let r_w2r = rodrigues_matrix([tilt, 0.0, 0.0]);
    let optics = NormalizedKb4::from_lens(&true_lens);
    let project = |cam: usize, x: f64, z: f64| -> SourcePoint {
        let ray_rig = r_w2r * Vector3::new(x, -12.0, z).normalize();
        let ray_cam = true_rig.cameras[cam].r_rig_to_cam() * ray_rig;
        SourcePoint {
            camera: cam,
            position: optics.project_ray(ray_cam).expect("inside sensor"),
        }
    };
    let constraints = FieldCornerConstraints {
        corners: FieldCorners {
            corners: [
                project(0, -65.0, -42.0),
                project(1, 65.0, -42.0),
                project(1, 65.0, -14.0),
                project(0, -65.0, -14.0),
            ],
        },
        far_mid: Some(project(1, 4.0, -42.0)),
        near_mid: None,
        is_full_field: true,
    };

    // Start blind refinement with biased distortion (k1 = +0.08 instead of -0.10) and scaled fx.
    let mut perturbed = truth.clone();
    for lens in &mut perturbed.lenses {
        lens.fx *= 1.12;
        lens.fy *= 1.12;
        lens.distortion = [0.08, 0.0, 0.0, 0.0];
    }
    let bow_before = level_framing_from_field_corners(&perturbed, &constraints)
        .unwrap()
        .far_mid_bow_rad
        .unwrap()
        .abs();
    assert!(
        bow_before > 0.004,
        "expected noticeable initial bow, got {bow_before}"
    );

    let interrupted = AtomicBool::new(false);
    let control = Control {
        interrupted: &interrupted,
        deadline: Instant::now() + Duration::from_secs(10),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let spec = SolveSpec::blind(&perturbed, [true, true]).unwrap();
    let sol = solve_native(
        perturbed,
        vec![0.0; N],
        spec,
        &stage,
        Some(&constraints),
        &pool,
        &control,
    )
    .unwrap();
    assert!(sol.success, "status={}", sol.status);
    let leveling = level_framing_from_field_corners(&sol.calibration, &constraints).unwrap();
    let bow_after = leveling.far_mid_bow_rad.unwrap().abs();
    assert!(
        bow_after < bow_before * 0.25,
        "expected far-touchline bow to drop sharply: {bow_before:.5} -> {bow_after:.5}"
    );
    assert!(
        (leveling.framing.tilt - tilt).abs() < 0.02,
        "expected tilt near {tilt:.3}, got {:.3}",
        leveling.framing.tilt
    );
    let (photo, lost) = photometric_soft_l1_cost(&stage, &sol.calibration, || Ok(())).unwrap();
    assert_eq!(lost, 0);
    assert!(photo < 0.02, "expected tight overlap fit, got {photo}");
}
