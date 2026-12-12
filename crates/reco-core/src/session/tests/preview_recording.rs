//! Tests for unified interactive preview + recording via [`StitchSession`]
//! and 4-way camera orientation handling.

use super::*;
use crate::geometry::RenderPose;
use crate::session::{SinkDelivery, SinkErrorPolicy, SinkOptions};
use crate::sink::PixelFormat;

type CapturedFrame = (Option<i64>, u32, u32, Vec<u8>);

struct CaptureNv12 {
    frames: Arc<Mutex<Vec<CapturedFrame>>>,
}

impl OutputSink for CaptureNv12 {
    fn name(&self) -> &str {
        "capture-nv12"
    }

    fn wants(&self) -> SinkInput {
        SinkInput::CpuBytes(PixelFormat::Nv12)
    }

    fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
        self.frames.lock().unwrap().push((
            frame.pts_us,
            frame.width,
            frame.height,
            frame.data.to_vec(),
        ));
        Ok(())
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        Ok(())
    }
}

fn inline_abort() -> SinkOptions {
    SinkOptions {
        delivery: SinkDelivery::Inline,
        on_error: SinkErrorPolicy::Abort,
    }
}

fn luma_frame(y_value: u8) -> FrameSet {
    let mut frame = solid_frame();
    let FrameSet::Yuv420p(cameras) = &mut frame else {
        unreachable!()
    };
    for camera in cameras {
        Arc::make_mut(camera).y.fill(y_value);
    }
    frame
}

#[test]
fn resize_preview_rejected_while_sinks_attached_and_allowed_after_finish_sinks() {
    let mut session = build_cpu_session();
    let first_frames = Arc::new(Mutex::new(Vec::new()));
    session
        .add_sink(
            Box::new(CaptureNv12 {
                frames: Arc::clone(&first_frames),
            }),
            inline_abort(),
        )
        .unwrap();
    assert!(session.has_sinks());

    let err = session.resize_preview(80, 48).unwrap_err();
    assert!(
        matches!(err, SessionError::Config(_)),
        "expected Config error when resizing with sinks attached, got {err:?}"
    );
    assert_eq!(session.core().output_dims(), (W, H));

    session
        .render_frame(&luma_frame(96), RenderPose::default(), Some(1_000))
        .unwrap();
    session.finish_sinks().unwrap();
    assert!(!session.has_sinks());

    // After finish_sinks(), resizing and starting a second recording cycle succeed.
    session.resize_preview(80, 48).unwrap();
    assert_eq!(session.core().output_dims(), (80, 48));

    let second_frames = Arc::new(Mutex::new(Vec::new()));
    session
        .add_sink(
            Box::new(CaptureNv12 {
                frames: Arc::clone(&second_frames),
            }),
            SinkOptions::threaded(2),
        )
        .unwrap();
    session
        .render_frame(&luma_frame(180), RenderPose::default(), Some(2_000))
        .unwrap();
    session.finish_sinks().unwrap();
    assert!(!session.has_sinks());

    let first = first_frames.lock().unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!((first[0].0, first[0].1, first[0].2), (Some(1_000), W, H));

    let second = second_frames.lock().unwrap();
    assert_eq!(second.len(), 1);
    assert_eq!(
        (second[0].0, second[0].1, second[0].2),
        (Some(2_000), 80, 48)
    );
}

#[test]
fn set_camera_rotations_validates_four_way_angles() {
    let mut session = build_cpu_session();
    for valid in [[0, 0], [90, 270], [180, 180], [-90, 360]] {
        session.core_mut().set_camera_rotations(&valid).unwrap();
    }
    assert!(session.core_mut().set_camera_rotations(&[45, 0]).is_err());
    assert!(session.core_mut().set_camera_rotations(&[0, 135]).is_err());
}

#[cfg(feature = "gpu")]
fn readback_rgba_texture(
    gpu: &crate::gpu::GpuContext,
    texture: &crate::wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    use crate::wgpu;

    let bytes_per_row = (width * 4).div_ceil(256) * 256;
    let staging = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("preview_recording test readback"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("preview_recording test copy"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue().submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    rx.recv().unwrap().unwrap();

    let mapped = slice.get_mapped_range();
    let row_bytes = (width * 4) as usize;
    let mut out = Vec::with_capacity(row_bytes * height as usize);
    for row in 0..height as usize {
        let start = row * bytes_per_row as usize;
        out.extend_from_slice(&mapped[start..start + row_bytes]);
    }
    drop(mapped);
    staging.unmap();
    out
}

#[test]
#[cfg(feature = "gpu")]
#[ignore = "requires GPU render and readback"]
fn present_preview_frame_copy_and_blit_match_render_to_view_and_preserve_pts() {
    use crate::render::color::YuvColor;
    use crate::wgpu;

    let mut session = build_test_session(None, None, 1).unwrap();
    session.core_mut().set_constrained_look(false);
    let (w, h) = session.core().output_dims();
    let pose = RenderPose::default();
    let gpu = session.gpu().clone();

    let make_target = |format: wgpu::TextureFormat, with_copy_dst: bool| {
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        if with_copy_dst {
            usage |= wgpu::TextureUsages::COPY_DST;
        }
        gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("preview_recording target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };

    // Baseline render_to_view with no sinks attached.
    let first_prepared = session
        .prepare_preview_frame(luma_frame(48), YuvColor::default(), &[0, 0])
        .unwrap();
    let baseline_tex = make_target(wgpu::TextureFormat::Rgba8Unorm, true);
    let baseline_view = baseline_tex.create_view(&wgpu::TextureViewDescriptor::default());
    session
        .render_to_view(&first_prepared, pose, &baseline_view)
        .unwrap();
    let baseline_rgba = readback_rgba_texture(&gpu, &baseline_tex, w, h);

    // 1. Copy fast path (matching format + COPY_DST) and triple-buffered PTS preservation.
    let copy_frames = Arc::new(Mutex::new(Vec::new()));
    session
        .add_sink(
            Box::new(CaptureNv12 {
                frames: Arc::clone(&copy_frames),
            }),
            SinkOptions::threaded(4),
        )
        .unwrap();
    assert!(session.resize_preview(w + 16, h).is_err());

    let copy_tex = make_target(wgpu::TextureFormat::Rgba8Unorm, true);
    let copy_view = copy_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let times = [0_i64, 33_333, 133_333, 250_000];
    let lumas = [48_u8, 96, 144, 192];

    session
        .present_preview_frame(&first_prepared, pose, &copy_view, Some(times[0]))
        .unwrap();
    let copy_rgba = readback_rgba_texture(&gpu, &copy_tex, w, h);
    assert_eq!(
        copy_rgba, baseline_rgba,
        "copy fast path display output must match render_to_view bit-for-bit"
    );

    let mut _previous = Some(first_prepared);
    for (&pts, &y) in times[1..].iter().zip(&lumas[1..]) {
        let next = session
            .prepare_preview_frame(luma_frame(y), YuvColor::default(), &[0, 0])
            .unwrap();
        session
            .present_preview_frame(&next, pose, &copy_view, Some(pts))
            .unwrap();
        _previous = Some(next);
    }
    session.finish_sinks().unwrap();
    assert!(!session.has_sinks());

    let copy_recorded = copy_frames.lock().unwrap();
    assert_eq!(copy_recorded.len(), times.len());
    assert_eq!(
        copy_recorded.iter().map(|f| f.0).collect::<Vec<_>>(),
        times.iter().copied().map(Some).collect::<Vec<_>>()
    );
    let centre = ((h / 2) * w + (w / 2)) as usize;
    for pair in copy_recorded.windows(2) {
        assert!(
            pair[1].3[centre] > pair[0].3[centre] + 20,
            "triple-buffered PTS must stay paired with its rendered luma"
        );
    }
    let first_copy_nv12 = copy_recorded[0].3.clone();
    drop(copy_recorded);

    // 2. Blit fallback path (no COPY_DST -> forces cached fullscreen blit pass).
    let blit_frames = Arc::new(Mutex::new(Vec::new()));
    session
        .add_sink(
            Box::new(CaptureNv12 {
                frames: Arc::clone(&blit_frames),
            }),
            inline_abort(),
        )
        .unwrap();
    let blit_tex = make_target(wgpu::TextureFormat::Rgba8Unorm, false);
    let blit_view = blit_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let first_again = session
        .prepare_preview_frame(luma_frame(48), YuvColor::default(), &[0, 0])
        .unwrap();
    session
        .present_preview_frame(&first_again, pose, &blit_view, Some(500_000))
        .unwrap();
    let blit_rgba = readback_rgba_texture(&gpu, &blit_tex, w, h);
    assert_eq!(
        blit_rgba, baseline_rgba,
        "blit fallback display output must match render_to_view"
    );
    session.finish_sinks().unwrap();
    let blit_recorded = blit_frames.lock().unwrap();
    assert_eq!(blit_recorded.len(), 1);
    assert_eq!(blit_recorded[0].0, Some(500_000));
    assert_eq!(
        blit_recorded[0].3, first_copy_nv12,
        "blit fallback must deliver identical NV12 to the sink"
    );

    // 3. Resize succeeds after finish_sinks() and a subsequent cycle delivers at new dims.
    session.resize_preview(80, 48).unwrap();
    let resized_frames = Arc::new(Mutex::new(Vec::new()));
    session
        .add_sink(
            Box::new(CaptureNv12 {
                frames: Arc::clone(&resized_frames),
            }),
            inline_abort(),
        )
        .unwrap();
    session
        .render_prepared_frame(&first_again, pose, Some(0))
        .unwrap();
    session.finish_sinks().unwrap();
    let resized = resized_frames.lock().unwrap();
    assert_eq!(resized.len(), 1);
    assert_eq!((resized[0].1, resized[0].2), (80, 48));
}

#[test]
#[cfg(feature = "gpu")]
#[ignore = "requires GPU render and readback"]
fn gpu_four_way_batch_rotations_produce_distinct_outputs() {
    let mut session = build_test_session(None, None, 1).unwrap();
    session.core_mut().set_constrained_look(false);

    // Build an asymmetric directional gradient so every 90-degree step differs.
    let mut y = vec![0u8; (W * H) as usize];
    for row in 0..H as usize {
        for col in 0..W as usize {
            let val = if row < (H as usize / 2) && col < (W as usize / 3) {
                235
            } else if row >= (H as usize / 2) && col > (2 * W as usize / 3) {
                120
            } else {
                32
            };
            y[row * W as usize + col] = val;
        }
    }
    let uv = vec![128u8; ((W / 2) * (H / 2)) as usize];
    let cam = Arc::new(Yuv420pData {
        size: (W, H),
        y,
        u: uv.clone(),
        v: uv,
    });
    let frame = FrameSet::Yuv420p(vec![Arc::clone(&cam), cam]);
    let pose = RenderPose::default();

    let mut outputs = Vec::new();
    for angle in [0, 90, 180, 270] {
        session
            .core_mut()
            .set_camera_rotations(&[angle, angle])
            .unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        session
            .add_sink(
                Box::new(CaptureNv12 {
                    frames: Arc::clone(&captured),
                }),
                inline_abort(),
            )
            .unwrap();
        session.render_frame(&frame, pose, Some(0)).unwrap();
        session.finish_sinks().unwrap();
        outputs.push(captured.lock().unwrap().pop().unwrap().3);
    }

    for i in 0..outputs.len() {
        for j in (i + 1)..outputs.len() {
            assert_ne!(
                outputs[i],
                outputs[j],
                "rotations {}° and {}° must produce distinct stitched outputs",
                i * 90,
                j * 90
            );
        }
    }
}

#[test]
#[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
#[ignore = "requires GPU render and readback"]
fn wgpu_nv12_detection_rejects_quarter_turn_rotations() {
    struct WgpuNv12StubDetector;

    impl Detector for WgpuNv12StubDetector {
        fn name(&self) -> &'static str {
            "wgpu-nv12-stub"
        }

        fn detect(
            &mut self,
            _camera: CameraIndex,
            _frame: &DetectorFrame<'_>,
        ) -> Result<Vec<Detection>, DetectorError> {
            Ok(Vec::new())
        }
    }

    let mut session = build_test_session(None, None, 1).unwrap();
    session.set_detector(Box::new(WgpuNv12StubDetector));
    session.camera_rotations = vec![90, 0];
    let err = session.run_wgpu_nv12_detection(&[], &[]).unwrap_err();
    assert!(
        matches!(err, SessionError::Config(_)),
        "expected Config error for WgpuNv12 with 90° rotation, got {err:?}"
    );
}
