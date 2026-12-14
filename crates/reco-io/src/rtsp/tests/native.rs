//! Native CUDA RTSP lifetime, pairing reuse, and session delivery smoke tests.

use super::*;
use crate::ffmpeg::decoder::VideoDecoder;
use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
use reco_core::gpu::GpuContext;
use reco_core::gpu::yuv_stack_packer::{OutputTileSize, StackGridLayout, StackedAtlas};
use reco_core::session::StackedReplayGpuRecorder;
use reco_interop::cuda::{cuda_2d_copy_dtoh, cuda_ensure_context};

fn options() -> RtspConfig {
    let mut opts = config();
    opts.software_decode = false;
    opts.open_timeout = Duration::from_secs(5);
    opts.synchronization.max_age_us = 800_000;
    opts
}

fn gpu() -> GpuContext {
    let gpu = GpuContext::new_blocking().unwrap();
    assert!(
        gpu.supports_zero_copy(),
        "NVIDIA Vulkan required: {}",
        gpu.gpu_name()
    );
    gpu
}

fn luma(ptr: u64, pitch: usize, size: (u32, u32)) -> Vec<u8> {
    cuda_ensure_context().unwrap();
    let mut bytes = vec![0; (size.0 * size.1) as usize];
    // SAFETY: `ptr` is a live decoded CUDA luma plane of `size` with row stride `pitch`.
    unsafe {
        cuda_2d_copy_dtoh(
            &mut bytes,
            size.0 as usize,
            ptr,
            pitch,
            size.0 as usize,
            size.1 as usize,
        )
        .unwrap();
    }
    bytes
}

#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan"]
fn retained_rtsp_images_survive_pairing_reuse_and_source_destruction() {
    let gpu = gpu();
    let peers = [Peer::ramp(35, 0, None), Peer::ramp(35, 7_000_000, Some(16))];
    let stop = Arc::new(AtomicBool::new(false));
    let mut source = RtspSource::open_with_audio(
        vec![
            input(&peers[0]),
            RtspInput {
                timestamp_offset_us: -7_000_000,
                ..input(&peers[1])
            },
        ],
        options(),
        stop.clone(),
        None,
        Some(&gpu),
    )
    .unwrap();
    assert!(source.is_gpu_resident());
    assert_eq!(source.info().stream_sizes(), [(128, 96); 2]);
    let retained = match &source.workers.shared().lock().cameras[0]
        .queue
        .front()
        .unwrap()
        .image
    {
        Image::Cuda(frame) => frame.clone(),
        _ => panic!("native owner required"),
    };
    let before = luma(retained.y_ptr, retained.y_pitch, (128, 96));
    let (mut previous, mut reused, mut held) = (None::<Vec<i64>>, false, None);
    for _ in 0..20 {
        let frame = source.next_frame().unwrap().unwrap();
        let capture = frame.capture.unwrap();
        reused |= previous
            .as_ref()
            .is_some_and(|prev| prev.iter().zip(&capture.times_us).any(|(a, b)| a == b));
        previous = Some(capture.times_us.clone());
        let FrameSet::Native(reco_core::source::NativeFrameSet::Cuda(cameras)) = frame.images
        else {
            panic!("native frame required")
        };
        for (cam, lease) in cameras.iter().enumerate() {
            let f = lease.cuda_frame();
            let bytes = luma(f.y_ptr, f.y_pitch, (f.width, f.height));
            let expected =
                32 + ((capture.times_us[cam] + source.media_origin_us) / 100_000) as u8 * 4;
            assert!(bytes.iter().all(|&v| v.abs_diff(expected) <= 2));
        }
        if held.is_none() {
            let f = cameras[0].cuda_frame();
            held = Some((cameras, luma(f.y_ptr, f.y_pitch, (128, 96))));
        }
    }
    assert!(reused);
    stop.store(true, Ordering::Relaxed);
    assert!(source.next_frame().unwrap().is_none());
    drop(source);
    let (cameras, expected) = held.unwrap();
    let f = cameras[0].cuda_frame();
    assert_eq!(luma(f.y_ptr, f.y_pitch, (128, 96)), expected);
    assert_eq!(luma(retained.y_ptr, retained.y_pitch, (128, 96)), before);
    let weak = Arc::downgrade(&retained);
    drop(retained);
    assert!(weak.upgrade().is_none());
}

struct Probe(Arc<Mutex<Vec<Vec<u8>>>>);
impl Detector for Probe {
    fn name(&self) -> &'static str {
        "native-luma"
    }
    fn prefers_cuda_nv12(&self) -> bool {
        true
    }
    fn detect(
        &mut self,
        camera: usize,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        let DetectorFrame::CudaNv12(frame) = frame else {
            panic!("CUDA input required")
        };
        let values = luma(frame.y_ptr, frame.y_pitch, (frame.width, frame.height));
        assert!(values.iter().all(|&v| v.abs_diff(values[0]) <= 2));
        self.0.lock().unwrap()[camera].push(values[0]);
        Ok(Vec::new())
    }
}

struct ReplayProbe(Arc<Mutex<Vec<[u8; 2]>>>);
impl StackedReplayGpuRecorder for ReplayProbe {
    fn record_atlas(&mut self, atlas: &StackedAtlas<'_>) {
        self.0.lock().unwrap().push([atlas.y[0], atlas.y[128 * 96]]);
    }
}

#[test]
#[ignore = "requires NVIDIA CUDA/NVDEC and Vulkan"]
fn native_rtsp_job_preserves_detection_and_encoded_lookahead() {
    for depth in [0.0, 0.3] {
        let peers = [Peer::ramp(40, 0, None), Peer::ramp(40, 0, Some(16))];
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("native.mp4");
        let seen = Arc::new(Mutex::new(vec![Vec::new(); 2]));
        let samples = seen.clone();
        let replay = Arc::new(Mutex::new(Vec::new()));
        let recorded = replay.clone();
        let result = crate::run_stitch_job(
            crate::SourceSpec::rtsp(peers.iter().map(input).collect(), options())
                .unwrap()
                .into(),
            pipeline::calibration().into(),
            &output,
            crate::StitchConfig {
                geometry: crate::OutputGeometry::Fixed {
                    width: 64,
                    height: 32,
                    fixed_pose: None,
                },
                encoder_name: Some("libx264".into()),
                lookahead_secs: depth,
                lookahead_memory_bytes: Some(16 * 1024 * 1024),
                max_frames: Some(20),
                ..Default::default()
            },
            crate::StitchHooks {
                on_session: Some(Box::new(move |session, source| {
                    assert!(source.is_gpu_resident());
                    session.set_constrained_look(false);
                    session.set_detection_interval(1);
                    session.set_detector(Box::new(Probe(samples)));
                    session.enable_gpu_stacked_replay(
                        StackGridLayout::vstack(128, 96, 2).unwrap(),
                        OutputTileSize::unscaled(128, 96),
                    )?;
                    session.set_stacked_gpu_recorder(Box::new(ReplayProbe(recorded)));
                    Ok(())
                })),
                ..Default::default()
            },
            &Arc::default(),
        )
        .unwrap();
        assert_eq!(
            (result.decode_mode.as_str(), result.frames_processed),
            ("RTSP CUDA/Vulkan", 20)
        );
        let obs = seen.lock().unwrap();
        assert_eq!(obs[0].len(), obs[1].len() + 1);
        assert!(obs[0].contains(&96) && !obs[1].contains(&96));
        for s in obs.iter() {
            assert!(s.len() >= 19 && s.windows(2).all(|v| v[1] > v[0]));
        }
        let replay = replay.lock().unwrap();
        assert_eq!(replay.len(), 20);
        for cam in 0..2 {
            let mut s: Vec<_> = replay.iter().map(|p| p[cam]).collect();
            s.dedup();
            assert!(obs[cam].starts_with(&s));
        }
        let mut decoder = VideoDecoder::open_software(&output).unwrap();
        let (mut frames, mut prev) = (0, None);
        while let Some(f) = decoder.next_frame().unwrap() {
            assert!(prev.is_none_or(|p| f.timestamp_us > p) && f.y.iter().any(|&y| y > 32));
            prev = Some(f.timestamp_us);
            frames += 1;
        }
        assert_eq!(frames, 20);
    }
}
