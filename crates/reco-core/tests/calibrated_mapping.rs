//! External-renderer contract: use calibrated maps without duplicating projection or blend math.

use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::geometry::{RenderPose, WorldPose};
use reco_core::render::planes::Nv12Planes;
use reco_core::render::viewport::ViewportSize;
use reco_core::stitch::CpuExecutor;

fn cals() -> [Calibration; 2] {
    let f = Framing {
        yaw: 0.0,
        tilt: 0.12,
        roll: -0.08,
    };
    [
        Calibration::new(
            vec![Lens::flat(64, 32); 2],
            reco_core::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            f,
        ),
        Calibration::new(
            vec![Lens::flat(64, 32)],
            reco_core::projection::Cylinder::symmetric_deg(180.0, 90.0),
            f,
        ),
    ]
}

fn rp(yaw: f32, pitch: f32, fov_degrees: f32) -> RenderPose {
    RenderPose {
        yaw,
        pitch,
        fov_degrees,
    }
}
fn ndc(s: &ViewportSize, x: u32, y: u32) -> [f64; 2] {
    [
        (f64::from(x) + 0.5) / f64::from(s.width) * 2.0 - 1.0,
        1.0 - (f64::from(y) + 0.5) / f64::from(s.height) * 2.0,
    ]
}

#[test]
fn calibrated_pose_conversion_external_compositor_and_peer_aspect_independence() {
    let size = ViewportSize {
        width: 96,
        height: 54,
    };
    for cal in cals() {
        for yaw in [-0.7, 0.0, 0.8] {
            let w = WorldPose {
                yaw,
                pitch: 0.2,
                fov_degrees: 53.0,
            };
            let r = cal.render_to_world_pose(cal.world_to_render_pose(w));
            assert!(
                (r.yaw - w.yaw).abs() < 1e-5
                    && (r.pitch - w.pitch).abs() < 1e-5
                    && r.fov_degrees == w.fov_degrees
            );
        }
        let count = cal.projection.camera_count();
        let exec =
            CpuExecutor::new(cal.clone(), size.clone(), vec![(64, 32); count], false).unwrap();
        let (mut seen, mut saw_blend, mut saw_uncov) = (vec![false; count], false, false);
        for (yaw, fov) in [(-1.0, 35.0), (0.0, 110.0), (1.0, 110.0)] {
            let pose = rp(yaw, 0.1, fov);
            let maps = cal.surface_maps(&size, pose);
            for active in 0..count {
                let luma: Vec<_> = (0..count)
                    .map(|c| vec![if c == active { 235 } else { 16 }; 64 * 32])
                    .collect();
                let uv = vec![128; 64 * 16];
                let planes: Vec<_> = luma
                    .iter()
                    .map(|y| Nv12Planes::packed(64, y, &uv))
                    .collect();
                let rendered = exec.stitch_nv12(&planes, pose).unwrap();
                for y in 0..size.height {
                    for x in 0..size.width {
                        let ndc = ndc(&size, x, y);
                        let (mut val, mut sup) = (0.0, false);
                        for (c, (map, blend)) in maps.iter().enumerate() {
                            if let Some(s) = map.sample_uv(ndc) {
                                assert!((0.0..=1.0).contains(&s.u) && (0.0..=1.0).contains(&s.v));
                                seen[c] = true;
                                let a = blend.composite_alpha(s.edge, sup);
                                saw_blend |= sup && a > 0.0 && a < 1.0;
                                val += (if c == active { 1.0 } else { 0.0 } - val) * a;
                                sup = true;
                            }
                        }
                        saw_uncov |= !sup;
                        let (exp, off) = (
                            (val * 255.0).round() as u8,
                            ((y * size.width + x) * 4) as usize,
                        );
                        assert!(
                            rendered[off..off + 3].iter().all(|c| c.abs_diff(exp) <= 1)
                                && rendered[off + 3] == 255
                        );
                    }
                }
            }
        }
        assert!(seen.iter().all(|&s| s) && saw_uncov && (count < 2 || saw_blend));
    }

    let mut base = cals()[0].clone();
    base.lenses =
        vec![Lens::fisheye(128, 96, 66.0, 61.0, 62.0, 46.0, [0.03, -0.01, 0.002, 0.0]); 2];
    for cam in 0..2 {
        for corr in [0.0, 0.4, 1.0] {
            base.lenses[cam].correction = corr;
            let mut changed = base.clone();
            changed.lenses[1 - cam] = base.lenses[1 - cam].rescaled(128, 64).unwrap();
            for pt in [[0.3, 0.3], [0.7, 0.7]] {
                let (e, a) = (
                    base.map_source_point(cam, pt).unwrap(),
                    changed.map_source_point(cam, pt).unwrap(),
                );
                assert!((a.yaw - e.yaw).abs() < 1e-6 && (a.pitch - e.pitch).abs() < 1e-6);
            }
            let (ma, mb) = (
                &base.surface_maps(&size, rp(0.0, 0.1, 80.0))[cam].0,
                &changed.surface_maps(&size, rp(0.0, 0.1, 80.0))[cam].0,
            );
            for k in -4..=4 {
                let p = [k as f64 / 4.0, k as f64 / 8.0];
                assert_eq!(
                    ma.covers_ndc(p, [p[0] + 0.02, p[1] + 0.02], 0.002),
                    mb.covers_ndc(p, [p[0] + 0.02, p[1] + 0.02], 0.002)
                );
            }
        }
    }

    let mut mixed = cals()[0].clone();
    mixed.lenses = [96, 64]
        .map(|h| {
            Lens::fisheye(
                128,
                h,
                66.0,
                61.0,
                62.0,
                f64::from(h) * 0.48,
                [0.03, -0.01, 0.002, 0.0],
            )
        })
        .to_vec();
    for c in 0..2 {
        let pt = [0.35f32, 0.65];
        let w = mixed.map_source_point(c, pt).unwrap();
        let p = mixed.world_to_render_pose(WorldPose {
            yaw: w.yaw,
            pitch: w.pitch,
            fov_degrees: 45.0,
        });
        let s = mixed.surface_maps(&size, p)[c]
            .0
            .sample_uv([0.0; 2])
            .unwrap();
        assert!((s.u - f64::from(pt[0])).abs() < 1e-5 && (s.v - f64::from(pt[1])).abs() < 1e-5);
    }
    let (mut cert, mut rej) = (0, 0);
    for (map, _) in mixed.surface_maps(&size, rp(0.0, 0.1, 100.0)) {
        for y in -6..6 {
            for x in -6..6 {
                let min = [x as f64 / 6.0, y as f64 / 6.0];
                let max = [min[0] + 1.0 / 6.0, min[1] + 1.0 / 6.0];
                if map.covers_ndc(min, max, 0.0) {
                    cert += 1;
                    assert!(map.sample_uv(min).is_some() && map.sample_uv(max).is_some());
                } else {
                    rej += 1;
                }
            }
        }
    }
    assert!(cert > 0 && rej > 0);
}
