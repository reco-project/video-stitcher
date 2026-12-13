//! CUDA file playback coverage with the GUI's preview bridge and cleanup scope.

use super::*;

use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::geometry::RenderPose;
use reco_core::projection::Cylinder;
use reco_core::render::renderer::GpuPixelFormat;

use crate::preview::PreviewBridge;

fn recorded_pixels(bridge: &mut PreviewBridge, frame: &PreviewFrame, pose: RenderPose) -> Vec<u8> {
    use std::sync::{Arc, Mutex};

    use reco_core::session::{SinkDelivery, SinkErrorPolicy, SinkOptions};
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};

    struct CaptureSink(Arc<Mutex<Vec<Vec<u8>>>>);
    impl OutputSink for CaptureSink {
        fn name(&self) -> &str {
            "capture"
        }
        fn wants(&self) -> SinkInput {
            SinkInput::CpuBytes(PixelFormat::Nv12)
        }
        fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
            self.0.lock().unwrap().push(frame.data.to_vec());
            Ok(())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    let frames = Arc::new(Mutex::new(Vec::new()));
    let session = bridge.session_mut();
    session
        .add_sink(
            Box::new(CaptureSink(Arc::clone(&frames))),
            SinkOptions {
                delivery: SinkDelivery::Inline,
                on_error: SinkErrorPolicy::Abort,
            },
        )
        .unwrap();
    session.render_prepared_frame(frame, pose, None).unwrap();
    session.finish_sinks().unwrap();
    let mut captured = frames.lock().unwrap();
    assert_eq!(captured.len(), 1);
    captured.pop().unwrap()
}

fn exercise_cuda_playback(path: std::ffi::OsString, format: GpuPixelFormat) {
    let gpu = GpuContext::new_blocking().unwrap();
    assert!(gpu.supports_zero_copy());

    let input = FileInput::single(path);
    let inputs = std::slice::from_ref(&input);
    let mut oracle = reco_io::FileSource::open_host(inputs, FrameSync::ZERO, true).unwrap();
    let sizes = oracle.info().stream_sizes().to_vec();
    let (width, height) = sizes[0];
    let lens = Lens::flat(width, height);
    let cal = Calibration::new(
        vec![lens.clone()],
        Cylinder::default(),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    let mut bridge = PreviewBridge::new(gpu.clone(), cal.clone(), sizes.clone(), 64, 48).unwrap();
    let mut reference = PreviewBridge::new(gpu.clone(), cal, sizes, 64, 48).unwrap();
    for target in [&mut bridge, &mut reference] {
        target.session_mut().set_constrained_look(false);
    }

    let cleanup = reco_io::DecoderCleanup::default();
    let mut playback = Playback::new();
    playback
        .open(inputs, Some(&gpu), FrameSync::ZERO, &cleanup)
        .unwrap();
    let Some(source) = &playback.source else {
        panic!("expected file playback");
    };
    assert!(!source.is_live());
    assert!(source.is_gpu_resident(), "{}", source.decode_mode());
    let FrameSet::Native(reco_core::source::NativeFrameSet::Cuda(leases)) =
        playback.decoded_selection().unwrap()
    else {
        panic!("expected CUDA leases");
    };
    assert_eq!(leases[0].pixel_format(), format);
    playback.prepare_preview(bridge.session_mut()).unwrap();
    let pose = RenderPose::default();
    let before = recorded_pixels(&mut bridge, playback.preview().unwrap(), pose);

    // Wait for a seek to become ready, then supersede it without presenting
    // it. Repeated direction changes exercise cancellation with both slots in use.
    playback.seek_frame(20).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !playback.poll_seek().unwrap() {
        assert!(
            Instant::now() < deadline,
            "native seek did not become ready"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    for target in [4, 25, 2, 22, 3, 26, 6, 14] {
        playback.seek_frame(target).unwrap();
        playback.poll_seek().unwrap();
        assert_eq!(playback.frame_index(), 1);
    }
    assert_eq!(
        recorded_pixels(&mut bridge, playback.preview().unwrap(), pose),
        before
    );
    super::tests::finish_seek(&mut playback);
    assert_eq!(playback.frame_index(), 15);
    assert_eq!(playback.state(), PlayState::Paused);
    playback.prepare_preview(bridge.session_mut()).unwrap();

    oracle.seek(14).unwrap();
    let expected = reference
        .session_mut()
        .prepare_preview_frame(
            oracle.next_frame().unwrap().unwrap().images,
            oracle.yuv_color(),
            &oracle.camera_rotations(),
        )
        .unwrap();
    let actual = recorded_pixels(&mut bridge, playback.preview().unwrap(), pose);
    assert_ne!(actual, before, "fixture must distinguish the seek target");
    let assert_pixels = |actual: Vec<u8>, expected: Vec<u8>| {
        assert_eq!(actual.len(), expected.len());
        let max = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| a.abs_diff(b))
            .max()
            .unwrap();
        assert!(max <= 3, "{format:?}: native/host output differs by {max}");
    };
    let selected = actual.clone();
    assert_pixels(actual, recorded_pixels(&mut reference, &expected, pose));

    // The candidate opens successfully, but its first aligned frame is absent.
    let past_end = 2 * playback.total_frames().unwrap() as i64;
    assert!(
        playback
            .open(
                &[input.clone(), input],
                Some(&gpu),
                FrameSync::with_offset(past_end),
                &cleanup,
            )
            .is_err()
    );
    assert_eq!(
        recorded_pixels(&mut bridge, playback.preview().unwrap(), pose),
        selected
    );
    assert_eq!(playback.frame_index(), 15);

    // Preparation can independently fail after decode. The selected frame
    // must remain usable by every paused render path.
    playback.decoded = Some(FrameSet::Yuv420p(Vec::new()));
    assert!(playback.prepare_preview(bridge.session_mut()).is_err());
    assert_eq!(
        recorded_pixels(&mut bridge, playback.preview().unwrap(), pose),
        selected
    );
    bridge.resize(96, 64).unwrap();
    reference.resize(96, 64).unwrap();
    let pose = RenderPose {
        yaw: 0.21,
        fov_degrees: 65.0,
        ..pose
    };
    let displayed = playback.preview().unwrap();
    assert_eq!(
        bridge
            .render_frame(displayed, pose, None)
            .unwrap()
            .size()
            .width,
        96
    );
    assert_eq!(
        bridge
            .render_lens_preview(displayed, 0, (width, height), &lens)
            .unwrap()
            .size()
            .width,
        width,
    );
    assert_pixels(
        recorded_pixels(&mut bridge, displayed, pose),
        recorded_pixels(&mut reference, &expected, pose),
    );
    assert_eq!(playback.toggle(), PlayState::Playing);
    assert!(playback.advance_blocking().unwrap());
    playback.prepare_preview(bridge.session_mut()).unwrap();
    assert_eq!(playback.frame_index(), 16);

    // Cancel and drain with the display context and renderer still alive.
    drop(playback);
    drop(cleanup);
    gpu.device()
        .poll(reco_core::wgpu::PollType::wait_indefinitely())
        .unwrap();
    assert_eq!(bridge.viewport_size(), (96, 64));
}

#[test]
#[ignore = "requires NVIDIA CUDA, Vulkan, and RECO_PLAYBACK_TEST_VIDEO (NV12, at least 30 distinct frames)"]
fn cuda_playback_nv12() {
    exercise_cuda_playback(
        std::env::var_os("RECO_PLAYBACK_TEST_VIDEO").unwrap(),
        GpuPixelFormat::Nv12,
    );
}

#[test]
#[ignore = "requires NVIDIA CUDA, Vulkan, and RECO_PLAYBACK_TEST_P010 (SDR P010, at least 30 distinct frames)"]
fn cuda_playback_p010() {
    exercise_cuda_playback(
        std::env::var_os("RECO_PLAYBACK_TEST_P010").unwrap(),
        GpuPixelFormat::P010,
    );
}
