//! White-frame and gradient image oracles for the coverage candidate.

use super::*;

fn gradient_y() -> Vec<u8> {
    (0..320 * 180)
        .map(|i| {
            let (x, y) = (i % 320, i / 320);
            if x % 32 < 2 || y % 20 < 2 {
                220
            } else {
                (70 + x * 100 / 320 + y * 50 / 180) as u8
            }
        })
        .collect()
}

#[test]
#[ignore = "compares an external pre-refactor image oracle"]
fn normalized_coordinates_preserve_the_recorded_pixel_output() {
    use crate::{render::planes::Nv12Planes, stitch::CpuExecutor};
    let dir = std::path::PathBuf::from(std::env::var("RECO_COVERAGE_ARTIFACT_DIR").unwrap());
    let mut cal = stereo();
    cal.framing.tilt = 0.23;
    cal.framing.roll = 0.17;
    let size = ViewportSize {
        width: 320,
        height: 180,
    };
    let render = {
        let source_sizes = vec![(320, 180); cal.projection.camera_count()];
        CpuExecutor::new(cal, size, source_sizes, false)
    }
    .unwrap();
    let y = gradient_y();
    let left: Vec<_> = (0..320 * 90)
        .map(|i| if i % 2 == 0 { 110 } else { 150 })
        .collect();
    let right: Vec<_> = (0..320 * 90)
        .map(|i| if i % 2 == 0 { 150 } else { 110 })
        .collect();
    let frames = [
        Nv12Planes::packed(320, &y, &left),
        Nv12Planes::packed(320, &y, &right),
    ];
    let csv = std::fs::read_to_string(dir.join("tilted-motion.csv")).unwrap();
    let baseline = std::fs::read(dir.join("tilted-gradient-sheet.ppm")).unwrap();
    let header = b"P6\n960 540\n255\n";
    assert!(baseline.starts_with(header));
    let baseline = &baseline[header.len()..];
    for (i, line) in csv.lines().skip(1).enumerate().step_by(40) {
        let values: Vec<_> = line.split(',').collect();
        let image = render
            .stitch_nv12(
                &frames,
                RenderPose {
                    yaw: values[3].parse().unwrap(),
                    pitch: values[4].parse().unwrap(),
                    fov_degrees: 30.0,
                },
            )
            .unwrap();
        let tile = i / 40;
        for y in 0..180 {
            for x in 0..320 {
                let dst = ((tile / 3 * 180 + y) * 960 + tile % 3 * 320 + x) * 3;
                let src = (y * 320 + x) * 4;
                assert_eq!(
                    &image[src..src + 3],
                    &baseline[dst..dst + 3],
                    "frame={i},x={x},y={y}"
                );
            }
        }
    }
}

#[test]
#[cfg(feature = "gpu")]
fn fitted_random_lenses_and_placements_render_without_gpu_holes() {
    use crate::{
        render::{planes::Nv12Planes, renderer::InputFormat},
        stitch::{GpuExecutor, GpuExecutorConfig, test_support::gpu_or_skip},
    };
    let Some(gpu) = gpu_or_skip() else {
        return;
    };
    let y = vec![235; 320 * 180];
    let uv = vec![128; 320 * 90];
    let frames = [Nv12Planes::packed(320, &y, &uv); 2];
    let mut seed = 1927_u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as u32) as f64 / u32::MAX as f64
    };
    let mut checked = 0;
    for case in 0..120 {
        let mut cal = stereo();
        cal.framing.yaw = (random() - 0.5) * 0.4;
        cal.framing.tilt = (random() - 0.5) * 0.9;
        cal.framing.roll = (random() - 0.5) * 0.9;
        for lens in &mut cal.lenses {
            lens.correction = random() as f32;
            lens.cx = 3840.0 * (0.4 + 0.2 * random());
            lens.cy = 2160.0 * (0.4 + 0.2 * random());
            lens.distortion = [
                (random() - 0.5) * 0.5,
                (random() - 0.5) * 0.4,
                (random() - 0.5) * 0.1,
                (random() - 0.5) * 0.03,
            ];
        }
        if let crate::calibration::Projection::CameraRig(rig) = &mut cal.projection {
            let sep = [45.0_f64, 55.0, 65.0, 75.0, 85.0][case % 5].to_radians();
            rig.cameras[0].rotation =
                [(random() - 0.5) * 0.15, -0.5 * sep, (random() - 0.5) * 0.15];
            rig.cameras[1].rotation = [(random() - 0.5) * 0.15, 0.5 * sep, (random() - 0.5) * 0.15];
        }
        let size = if case % 2 == 0 {
            ViewportSize {
                width: 384,
                height: 96,
            }
        } else {
            ViewportSize {
                width: 96,
                height: 384,
            }
        };
        let mut render = GpuExecutor::new(
            gpu.clone(),
            GpuExecutorConfig {
                viewport_size: size.clone(),
                ..{
                    let source_sizes = vec![(320, 180); cal.projection.camera_count()];
                    GpuExecutorConfig::new(cal.clone(), source_sizes, InputFormat::Nv12)
                }
            },
        )
        .unwrap();
        for yaw in [-1.5, -0.6, 0.0, 0.6, 1.5] {
            let request = cal.world_to_render_pose(crate::geometry::WorldPose {
                yaw,
                pitch: (random() as f32 - 0.5) * 0.4,
                fov_degrees: 120.0,
            });
            let Some(p) = fit_fov(&cal, &size, request) else {
                continue;
            };
            let image = render.stitch(&frames, p).unwrap();
            let missing = image
                .chunks_exact(4)
                .filter(|p| p[..3].iter().any(|v| *v < 250))
                .count();
            assert_eq!(missing, 0, "case={case},{p:?},{cal:?}");
            checked += 1;
        }
    }
    eprintln!("Random boundary fits with GPU white oracle: {checked}/600");
    assert!(checked > 200);
}

#[test]
#[cfg(feature = "gpu")]
fn fitted_viewports_render_white_across_lens_correction_and_aspects() {
    use crate::{
        render::{planes::Nv12Planes, renderer::InputFormat},
        stitch::{GpuExecutor, GpuExecutorConfig, test_support::gpu_or_skip},
    };
    let Some(gpu) = gpu_or_skip() else {
        return;
    };
    eprintln!(
        "GPU fit oracle: {} / {}",
        gpu.gpu_name(),
        gpu.backend_name()
    );
    let y = vec![235; 320 * 180];
    let uv = vec![128; 320 * 90];
    let planes = [Nv12Planes::packed(320, &y, &uv); 2];
    let mut checked = 0;
    for correction in [0.0, 0.4, 1.0] {
        for (tilt, roll) in [(0.0, 0.0), (0.23, 0.17)] {
            let mut cal = stereo();
            cal.framing.tilt = tilt;
            cal.framing.roll = roll;
            cal.lenses[0].correction = correction;
            cal.lenses[1].correction = 1.0 - correction;
            for size in [
                ViewportSize {
                    width: 640,
                    height: 360,
                },
                ViewportSize {
                    width: 360,
                    height: 640,
                },
            ] {
                let mut render = GpuExecutor::new(
                    gpu.clone(),
                    GpuExecutorConfig {
                        viewport_size: size.clone(),
                        ..{
                            let source_sizes = vec![(320, 180); cal.projection.camera_count()];
                            GpuExecutorConfig::new(cal.clone(), source_sizes, InputFormat::Nv12)
                        }
                    },
                )
                .unwrap();
                let cam = cal.virtual_camera();
                for yaw in [-1.5, -0.8, 0.0, 0.8, 1.5] {
                    for pitch in [-0.15, 0.0, 0.15] {
                        let (yaw, pitch) = crate::geometry::world_to_render_angles(
                            &cam,
                            yaw,
                            pitch,
                            tilt as f32,
                            roll as f32,
                        );
                        let Some(pose) = fit_fov(
                            &cal,
                            &size,
                            RenderPose {
                                yaw,
                                pitch,
                                fov_degrees: 70.0,
                            },
                        ) else {
                            continue;
                        };
                        let pixels = render.stitch(&planes, pose).unwrap();
                        let dark = pixels
                            .chunks_exact(4)
                            .filter(|p| p[..3].iter().any(|v| *v < 250))
                            .count();
                        assert_eq!(
                            dark, 0,
                            "correction={correction},tilt={tilt},roll={roll},{size:?},{pose:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    eprintln!("white GPU fitted viewports={checked}");
    assert!(checked >= 100);
}

#[test]
#[cfg(feature = "gpu")]
fn aligned_equirect_and_thin_cylinder_fits_render_without_gpu_border_holes() {
    use crate::{
        projection::{Cylinder, Equirectangular, FitMapRequest},
        render::{planes::Nv12Planes, renderer::InputFormat},
        stitch::{GpuExecutor, GpuExecutorConfig, test_support::gpu_or_skip},
    };
    let Some(gpu) = gpu_or_skip() else {
        return;
    };
    let mut cases = Vec::new();
    for lat_deg in [60.0_f64, 65.0, 75.0, 80.0, 85.0] {
        cases.push((
            format!("equirect_{lat_deg}_to_cyl"),
            Calibration::new(
                vec![Lens::flat(3840, 1280)],
                Equirectangular {
                    lon_min: -std::f64::consts::PI,
                    lon_max: std::f64::consts::PI,
                    lat_min: -lat_deg.to_radians(),
                    lat_max: lat_deg.to_radians(),
                },
                Framing::default(),
            ),
            FitMapRequest::Cylinder,
            Some(3840),
            (640_u32, 216_u32),
        ));
    }
    cases.push((
        "thin_cyl_360_0025".to_string(),
        Calibration::new(
            vec![Lens::flat(3840, 64)],
            Cylinder::symmetric_deg(360.0, 0.025),
            Framing::default(),
        ),
        FitMapRequest::Cylinder,
        Some(1024),
        (640_u32, 64_u32),
    ));
    cases.push((
        "thin_cyl_359_0065".to_string(),
        Calibration::new(
            vec![Lens::flat(3840, 64)],
            Cylinder::symmetric_deg(359.0, 0.065),
            Framing::default(),
        ),
        FitMapRequest::Cylinder,
        Some(1024),
        (640_u32, 64_u32),
    ));
    for (tag, cal, req, max_w, (sw, sh)) in cases {
        let fit = cal
            .fit_map(req, max_w)
            .unwrap_or_else(|e| panic!("{tag}: fit_map failed: {e}"));
        let size = ViewportSize {
            width: fit.width,
            height: fit.height,
        };
        let y = vec![235_u8; (sw * sh) as usize];
        let uv = vec![128_u8; (sw * sh / 2) as usize];
        let planes = [Nv12Planes::packed(sw, &y, &uv)];
        let mut render = GpuExecutor::new(
            gpu.clone(),
            GpuExecutorConfig {
                viewport_size: size.clone(),
                ..GpuExecutorConfig::new(cal, vec![(sw, sh)], InputFormat::Nv12)
            },
        )
        .unwrap();
        render.set_output_chart_override(Some(fit.map)).unwrap();
        let pixels = render.stitch(&planes, RenderPose::default()).unwrap();
        let dark = pixels
            .chunks_exact(4)
            .filter(|p| p[..3].iter().any(|v| *v < 250))
            .count();
        assert_eq!(
            dark,
            0,
            "{tag} rendered {dark} dark border pixels on {} / {} (fit={fit:?})",
            gpu.gpu_name(),
            gpu.backend_name()
        );
    }
}
