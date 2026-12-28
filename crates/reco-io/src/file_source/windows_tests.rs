//! Native Windows D3D11VA hardware smoke tests.

use crate::ffmpeg::decoder::{
    DecodeBackend, SharedHwDevice, VideoDecoder, create_shared_hw_device,
};
use crate::{FileInput, FileSource};
use reco_core::calibration::FrameSync;
use reco_core::source::{FrameSet, FrameSource};

fn input() -> FileInput {
    let path = std::path::PathBuf::from(std::env::var("RECO_DECODE_TEST_VIDEO").unwrap());
    assert_eq!(
        VideoDecoder::open(&path).unwrap().backend(),
        DecodeBackend::D3d11va
    );
    FileInput::single(path)
}

#[test]
#[ignore = "requires Windows D3D11VA, DX12, and RECO_DECODE_TEST_VIDEO[/OTHER] fixtures"]
fn d3d11_shared_device_drain_close_and_mixed_extents() {
    use reco_interop::d3d11::D3d11StagingPool;

    let first = input();
    let mut reference = VideoDecoder::open_software(first.first()).unwrap();
    let mut expected = 0u64;
    while reference.next_frame().unwrap().is_some() {
        expected += 1;
    }
    assert!(expected > 3);

    // Concurrent shared D3D11 device open + full hardware drain.
    let shared = create_shared_hw_device().unwrap();
    assert_eq!(shared.backend(), DecodeBackend::D3d11va);
    let start = std::sync::Barrier::new(2);
    let decode = |device: SharedHwDevice| {
        start.wait();
        let mut dec = VideoDecoder::open_with_shared_device(first.first(), &device).unwrap();
        let mut count = 0;
        while dec.next_hw_frame().unwrap().is_some() {
            count += 1;
        }
        assert_eq!(count, expected);
    };
    std::thread::scope(|s| {
        let other = shared.try_clone().unwrap();
        let w = s.spawn(|| decode(other));
        decode(shared);
        w.join().unwrap();
    });

    // Stereo drain across sync offsets & clean drop while surfaces are queued.
    let rate = crate::ffmpeg::decoder::probe_recording(first.first())
        .unwrap()
        .rate
        .map(|r| (r.0 as u32, r.1 as u32))
        .unwrap_or((30, 1));
    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    for offset in [-3_i64, 0, 3] {
        let mut src = FileSource::open(
            &[first.clone(), first.clone()],
            &gpu,
            FrameSync::from_frames(offset, rate, 0.0).unwrap(),
        )
        .unwrap();
        assert!(src.is_gpu_resident());
        let mut count = 0;
        while src.next_frame().unwrap().is_some() {
            count += 1;
        }
        assert_eq!(count, expected - offset.unsigned_abs());
        assert!(src.is_exhausted());
    }

    // Mixed-extent staging persists across seek generations and source drop.
    if let Ok(other_path) = std::env::var("RECO_DECODE_TEST_VIDEO_OTHER") {
        let other = FileInput::single(other_path);
        for pair in [[first.clone(), other.clone()], [other, first]] {
            let mut src = FileSource::open(&pair, &gpu, FrameSync::ZERO).unwrap();
            assert!(src.is_gpu_resident());
            let sizes = src.info().stream_sizes().to_vec();
            assert_ne!(sizes[0], sizes[1]);
            let mut staging =
                D3d11StagingPool::new(&gpu, &sizes, 2, &src.gpu_pixel_formats()).unwrap();
            let FrameSet::Native(reco_core::source::NativeFrameSet::D3d11(old)) =
                src.next_frame().unwrap().unwrap().images
            else {
                panic!("expected D3D11VA frames");
            };
            staging.stage_frames(&old, 0).unwrap();
            src.seek(2).unwrap();
            let FrameSet::Native(reco_core::source::NativeFrameSet::D3d11(new)) =
                src.next_frame().unwrap().unwrap().images
            else {
                panic!("expected D3D11VA frames after seek");
            };
            staging.stage_frames(&new, 1).unwrap();
            drop(src);
            staging.stage_frames(&old, 0).unwrap();
        }
    }
}
