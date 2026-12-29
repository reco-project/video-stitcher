//! GPU pixel checks independent of model execution and native decoder APIs.

use super::*;
use reco_core::gpu::GpuContext;
use std::sync::{Arc, Mutex};

fn gpu() -> Option<GpuContext> {
    match GpuContext::new_blocking() {
        Ok(gpu) => {
            eprintln!("preprocess adapter: {}", gpu.gpu_name());
            Some(gpu)
        }
        Err(error) if std::env::var_os("RECO_REQUIRE_GPU").is_none() => {
            eprintln!("GPU unavailable: {error}");
            None
        }
        Err(error) => panic!("GPU required: {error}"),
    }
}

fn dedicated_gpu() -> Option<GpuContext> {
    let base = gpu()?;
    match base.with_limits_blocking(base.device().limits()) {
        Ok(dedicated) => Some(dedicated),
        Err(error) if std::env::var_os("RECO_REQUIRE_GPU").is_none() => {
            eprintln!("dedicated GPU unavailable: {error}");
            None
        }
        Err(error) => panic!("dedicated GPU required: {error}"),
    }
}

fn capture_uncaptured_errors(device: &wgpu::Device) -> Arc<Mutex<Vec<String>>> {
    let errors = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&errors);
    device.on_uncaptured_error(Arc::new(move |err| {
        sink.lock().unwrap().push(err.to_string());
    }));
    errors
}

fn plane(gpu: &GpuContext, size: (u32, u32), uv: bool) -> wgpu::TextureView {
    let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("preprocess fixture"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: if uv {
            wgpu::TextureFormat::Rg8Unorm
        } else {
            wgpu::TextureFormat::R8Unorm
        },
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let row = size.0 * if uv { 2 } else { 1 };
    gpu.queue().write_texture(
        texture.as_image_copy(),
        &vec![if uv { 128 } else { 200 }; (row * size.1) as usize],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row),
            rows_per_image: None,
        },
        texture.size(),
    );
    texture.create_view(&Default::default())
}

#[test]
fn changing_shapes_rotation_and_bit_depth_match_pixels_and_reuse_storage() {
    let Some(gpu) = gpu() else { return };
    let mut preprocess = WgpuPreprocessor::new(gpu.device(), 8).unwrap();
    let tensor_ptr = preprocess.tensor.as_ptr();
    let output_buffer = preprocess.output_buffer.clone();
    let staging_buffer = preprocess.staging_buffer.clone();
    for bits in [8, 10] {
        if bits == 10
            && !gpu
                .device()
                .features()
                .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            eprintln!("10-bit textures unavailable");
            continue;
        }
        let full_bt709 = YuvColor {
            matrix: YuvMatrix::Bt709,
            full_range: true,
            ..YuvColor::default()
        };
        for (w, h) in [(6, 4), (4, 6), (12, 4), (4, 12), (8, 8), (10, 6), (6, 4)] {
            let mut planes = Vec::new();
            for uv in [false, true] {
                let size = if uv { (w / 2, h / 2) } else { (w, h) };
                let channels = if uv { 2 } else { 1 };
                let values: Vec<u8> = (0..size.1)
                    .flat_map(|y| {
                        (0..size.0 * channels).map(move |x| {
                            if uv {
                                [100, 170][x as usize % 2]
                            } else {
                                (32 + 7 * x + 9 * y) as u8
                            }
                        })
                    })
                    .collect();
                let data = if bits == 10 {
                    values
                        .iter()
                        .flat_map(|&v| ((u16::from(v) * 257) & 0xffc0).to_le_bytes())
                        .collect()
                } else {
                    values
                };
                let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
                    label: Some("changing shape fixture"),
                    size: wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: match (uv, bits) {
                        (false, 8) => wgpu::TextureFormat::R8Unorm,
                        (true, 8) => wgpu::TextureFormat::Rg8Unorm,
                        (false, _) => wgpu::TextureFormat::R16Unorm,
                        (true, _) => wgpu::TextureFormat::Rg16Unorm,
                    },
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                gpu.queue().write_texture(
                    texture.as_image_copy(),
                    &data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(size.0 * channels * if bits == 10 { 2 } else { 1 }),
                        rows_per_image: None,
                    },
                    texture.size(),
                );
                planes.push(texture.create_view(&Default::default()));
            }
            for rotation in [0, 180, 0] {
                preprocess.tensor.fill(-99.0);
                let (tensor, _) = preprocess
                    .preprocess(&gpu, (&planes[0], &planes[1]), (w, h), rotation, full_bt709)
                    .unwrap();
                assert_eq!(tensor.as_ptr(), tensor_ptr);
                // Independent scalar oracle, including asymmetric integer padding.
                let scale = 8.0 / w.max(h) as f32;
                let (cw, ch) = (
                    (w as f32 * scale).round() as usize,
                    (h as f32 * scale).round() as usize,
                );
                let (px, py) = ((8 - cw) / 2, (8 - ch) / 2);
                for oy in 0..8 {
                    for ox in 0..8 {
                        let is_pad = ox < px || ox >= px + cw || oy < py || oy >= py + ch;
                        let expected = if is_pad {
                            [114.0 / 255.0; 3]
                        } else {
                            let mut x = ((ox - px) as f32 + 0.5) / scale - 0.5;
                            let mut y = ((oy - py) as f32 + 0.5) / scale - 0.5;
                            if rotation == 180 {
                                x = (w - 1) as f32 - x;
                                y = (h - 1) as f32 - y;
                            }
                            let luma = (32.0
                                + 7.0 * x.clamp(0.0, (w - 1) as f32)
                                + 9.0 * y.clamp(0.0, (h - 1) as f32))
                                / 255.0;
                            let (cb, cr) = (100.0 / 255.0 - 0.5, 170.0 / 255.0 - 0.5);
                            [
                                (luma + 1.5748 * cr).clamp(0.0, 1.0),
                                (luma - 0.1873 * cb - 0.4681 * cr).clamp(0.0, 1.0),
                                (luma + 1.8556 * cb).clamp(0.0, 1.0),
                            ]
                        };
                        let tol = if is_pad { 1e-6 } else { 0.008 };
                        for channel in 0..3 {
                            let actual = tensor[channel * 64 + oy * 8 + ox];
                            assert!(
                                (actual - expected[channel]).abs() < tol,
                                "{w}x{h} {bits}-bit rotation {rotation}, ({ox},{oy}) channel {channel}: {actual} != {}",
                                expected[channel]
                            );
                        }
                    }
                }
            }
        }
        eprintln!("{bits}-bit shape/rotation oracle passed");
    }
    assert_eq!(preprocess.output_buffer, output_buffer);
    assert_eq!(preprocess.staging_buffer, staging_buffer);
}

#[test]
fn malformed_inputs_fail_before_submission_and_valid_input_still_works() {
    let Some(gpu) = gpu() else { return };
    for size in [0, u32::MAX] {
        assert!(WgpuPreprocessor::new(gpu.device(), size).is_err());
    }
    let mut preprocess = WgpuPreprocessor::new(gpu.device(), 8).unwrap();
    let y = plane(&gpu, (6, 4), false);
    let uv = plane(&gpu, (3, 2), true);
    preprocess.tensor.fill(-99.0);
    let color = YuvColor {
        matrix: YuvMatrix::Bt709,
        full_range: true,
        ..YuvColor::default()
    };
    for (size, rotation) in [((0, 4), 0), ((3, 4), 0), ((4, 6), 0), ((6, 4), 90)] {
        assert!(
            preprocess
                .preprocess(&gpu, (&y, &uv), size, rotation, color)
                .is_err()
        );
        assert!(preprocess.tensor.iter().all(|&v| v == -99.0));
    }
    assert!(
        preprocess
            .preprocess(&gpu, (&y, &y), (6, 4), 0, color)
            .is_err()
    );
    assert!(
        preprocess
            .preprocess(&gpu, (&y, &uv), (6, 4), 0, color)
            .unwrap()
            .0
            .iter()
            .all(|v| (0.0..=1.0).contains(v))
    );
}

#[test]
fn destroyed_device_returns_inference_error_without_panic_or_validation_error() {
    let Some(gpu) = dedicated_gpu() else { return };
    let errors = capture_uncaptured_errors(gpu.device());
    let mut preprocess = WgpuPreprocessor::new(gpu.device(), 8).unwrap();
    let y = plane(&gpu, (6, 4), false);
    let uv = plane(&gpu, (3, 2), true);

    let color = YuvColor::default();
    assert!(
        preprocess
            .preprocess(&gpu, (&y, &uv), (6, 4), 0, color)
            .is_ok()
    );

    gpu.device().destroy();
    let first = preprocess.preprocess(&gpu, (&y, &uv), (6, 4), 0, color);
    assert!(
        matches!(first, Err(DetectorError::InferenceFailed(_))),
        "expected InferenceFailed after device destroy, got {first:?}"
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !gpu.is_device_lost() && std::time::Instant::now() < deadline {
        let _ = gpu.device().poll(wgpu::PollType::Poll);
        if !gpu.is_device_lost() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    assert!(gpu.is_device_lost());

    // Once device loss is observed, subsequent calls fail immediately without touching wgpu.
    let second = preprocess.preprocess(&gpu, (&y, &uv), (6, 4), 0, color);
    assert!(
        matches!(second, Err(DetectorError::InferenceFailed(_))),
        "expected InferenceFailed on lost device, got {second:?}"
    );
    assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
}

#[test]
fn failed_mapping_replaces_staging_buffer_so_retry_succeeds() {
    let Some(gpu) = dedicated_gpu() else { return };
    let errors = capture_uncaptured_errors(gpu.device());
    let mut preprocess = WgpuPreprocessor::new(gpu.device(), 8).unwrap();
    let y = plane(&gpu, (6, 4), false);
    let uv = plane(&gpu, (3, 2), true);

    let color = YuvColor::default();
    assert!(
        preprocess
            .preprocess(&gpu, (&y, &uv), (6, 4), 0, color)
            .is_ok()
    );

    let poisoned = preprocess.staging_buffer.clone();
    {
        // Induce a backend mapping failure while the device stays alive: wgpu's frontend
        // marks `map_context` mapped before `wgpu-core` fails the map and delivers `Err`.
        let _scope = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
        preprocess.staging_buffer.destroy();
        let failed = preprocess.preprocess(&gpu, (&y, &uv), (6, 4), 0, color);
        assert!(
            matches!(failed, Err(DetectorError::InferenceFailed(_))),
            "expected InferenceFailed on poisoned buffer, got {failed:?}"
        );
    }
    assert_ne!(
        preprocess.staging_buffer, poisoned,
        "failed mapping must replace the staging buffer instead of returning it to circulation"
    );

    // Retry outside the validation error scope: must succeed cleanly without panicking
    // with `Buffer is already mapped` and without uncaptured validation errors.
    let (retry, _) = preprocess
        .preprocess(&gpu, (&y, &uv), (6, 4), 0, color)
        .unwrap();
    assert!(retry.iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
}

#[test]
fn color_range_and_rectangular_stretch_imagenet_match_cpu_reference() {
    let Some(gpu) = gpu() else { return };
    let y_tex = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("color y"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let uv_tex = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("color uv"),
        size: wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let y_data: [u8; 16] = [
        16, 80, 140, 220, //
        32, 96, 160, 235, //
        48, 112, 180, 200, //
        64, 128, 196, 210,
    ];
    // Chromatic 2x2 UV plane exercises bilinear chroma sampling across boundaries.
    let uv_data: [u8; 8] = [
        40, 220, 210, 60, //
        90, 180, 170, 100,
    ];
    gpu.queue().write_texture(
        y_tex.as_image_copy(),
        &y_data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: None,
        },
        y_tex.size(),
    );
    gpu.queue().write_texture(
        uv_tex.as_image_copy(),
        &uv_data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: None,
        },
        uv_tex.size(),
    );
    let y_view = y_tex.create_view(&Default::default());
    let uv_view = uv_tex.create_view(&Default::default());

    for (matrix, full_range) in [
        (YuvMatrix::Bt709, false),
        (YuvMatrix::Bt709, true),
        (YuvMatrix::Bt601, false),
        (YuvMatrix::Bt2020Ncl, true),
    ] {
        let color = YuvColor {
            matrix,
            full_range,
            ..YuvColor::default()
        };
        let mut gpu_prep = WgpuPreprocessor::with_spec(
            gpu.device(),
            (8, 4),
            ResizeMode::Stretch,
            NormalizeMode::ImageNet,
        )
        .unwrap();
        let (gpu_out, _) = gpu_prep
            .preprocess(&gpu, (&y_view, &uv_view), (4, 4), 0, color)
            .unwrap();

        let mut cpu_prep = crate::preprocess::CpuPreprocessor::new(
            (8, 4),
            ResizeMode::Stretch,
            NormalizeMode::ImageNet,
        )
        .unwrap();
        let yuv_view = reco_core::detect::detector::YuvView {
            planes: reco_core::detect::detector::YuvPlanes::Nv12(
                reco_core::render::planes::Nv12Planes {
                    y: &y_data,
                    uv: &uv_data,
                    y_stride: 4,
                    uv_stride: 4,
                },
            ),
            width: 4,
            height: 4,
            color,
        };
        let (cpu_out, _) = cpu_prep.preprocess_yuv(&yuv_view).unwrap();
        assert_eq!(gpu_out.len(), cpu_out.len());
        // Software Vulkan (lavapipe) quantizes bilinear filter weights to 8-bit fixed point;
        // a 1/256 step across a 160-code chroma edge (~0.005 RGB) amplifies by ~4.5x under
        // ImageNet std division (`1 / 0.224`), so allow 0.03 in normalized ImageNet units.
        for (idx, (&g, &c)) in gpu_out.iter().zip(cpu_out.iter()).enumerate() {
            assert!(
                (g - c).abs() < 3e-2,
                "CPU/wgpu mismatch at {idx} ({matrix:?}, full={full_range}): gpu={g}, cpu={c}"
            );
        }
    }
}
