//! Native D3D11 ownership checks using a short file fixture.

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
#[ignore = "requires Windows D3D11VA and RECO_DECODE_TEST_VIDEO, a short multi-frame file"]
fn shared_d3d11_decoders_start_concurrently_and_drain() {
    let single = input();
    let chained =
        FileInput::from_segments(vec![single.first().to_owned(), single.first().to_owned()])
            .unwrap();
    for input in [single, chained] {
        let mut reference = VideoDecoder::open_input_software(&input).unwrap();
        let mut expected = 0;
        while reference.next_frame().unwrap().is_some() {
            expected += 1;
        }
        assert!(expected > 3);
        for _ in 0..128 {
            let shared = create_shared_hw_device().unwrap();
            assert_eq!(shared.backend(), DecodeBackend::D3d11va);
            let start = std::sync::Barrier::new(2);
            let decode = |device: SharedHwDevice| {
                start.wait();
                let mut decoder =
                    VideoDecoder::open_input_with_shared_device(&input, &device).unwrap();
                let mut count = 0;
                while decoder.next_hw_frame().unwrap().is_some() {
                    count += 1;
                }
                assert_eq!(count, expected);
            };
            std::thread::scope(|scope| {
                let other = shared.new_ref();
                let worker = scope.spawn(|| decode(other));
                decode(shared);
                worker.join().unwrap();
            });
        }
    }
}

#[test]
#[ignore = "requires Windows D3D11VA and RECO_DECODE_TEST_VIDEO, a short multi-frame file"]
fn d3d11_source_drain_eof_and_propagate_failure() {
    let input = input();
    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    let mut reference = VideoDecoder::open_input_software(&input).unwrap();
    let mut total = 0;
    while reference.next_frame().unwrap().is_some() {
        total += 1;
    }
    assert!(total > 3);
    for offset in [-3_i64, 0, 3] {
        let mut source = FileSource::open(
            &[input.clone(), input.clone()],
            &gpu,
            FrameSync::with_offset(offset),
        )
        .unwrap();
        assert!(source.is_gpu_resident());
        let mut count = 0;
        while source.next_frame().unwrap().is_some() {
            count += 1;
        }
        assert_eq!(count, total - offset.unsigned_abs());
        assert!(source.is_exhausted());
    }
    let dir = tempfile::tempdir().unwrap();
    let later = dir.path().join("later.mp4");
    std::fs::copy(input.first(), &later).unwrap();
    let broken = FileInput::from_segments(vec![input.first().to_owned(), later.clone()]).unwrap();
    for (left, right) in [(&broken, &input), (&input, &broken)] {
        std::fs::copy(input.first(), &later).unwrap();
        let mut source =
            FileSource::open(&[left.clone(), right.clone()], &gpu, FrameSync::ZERO).unwrap();
        assert!(source.is_gpu_resident());
        std::fs::remove_file(&later).unwrap();
        assert!(source.next_frame().is_err());
        assert!(!source.is_exhausted());
    }
}

#[test]
#[ignore = "requires Windows D3D11VA and RECO_DECODE_TEST_VIDEO, a short multi-frame file"]
fn d3d11_source_repeated_close_releases_current_and_queued_frames() {
    let input = input();
    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    for offset in [-3_i64, 0, 3, i64::MIN, i64::MAX] {
        for _ in 0..3 {
            let mut source = FileSource::open(
                &[input.clone(), input.clone()],
                &gpu,
                FrameSync::with_offset(offset),
            )
            .unwrap();
            assert!(source.is_gpu_resident());
            source.start_decoding();
            if offset.unsigned_abs() <= 3 {
                assert!(matches!(
                    source.next_frame().unwrap().map(|frame| frame.images),
                    Some(FrameSet::Native(reco_core::source::NativeFrameSet::D3d11(
                        _
                    )))
                ));
            }
            // Model a stalled consumer so native surfaces remain queued at close.
            std::thread::sleep(std::time::Duration::from_millis(100));
            drop(source);
        }
    }
}

#[test]
#[ignore = "requires DX12 and RECO_DECODE_TEST_VIDEO/RECO_DECODE_TEST_VIDEO_OTHER at different extents"]
fn mixed_extents_keep_one_staging_device_across_seek_generations() {
    use reco_core::interop::d3d11::D3d11StagingPool;

    let first = input();
    let other = FileInput::single(
        std::env::var("RECO_DECODE_TEST_VIDEO_OTHER")
            .unwrap()
            .into(),
    );
    let gpu = reco_core::gpu::GpuContext::new_blocking().unwrap();
    for pair in [[first.clone(), other.clone()], [other, first]] {
        let mut source = FileSource::open(&pair, &gpu, FrameSync::ZERO).unwrap();
        assert!(source.is_gpu_resident());
        let sizes = source.info().stream_sizes().to_vec();
        assert_ne!(sizes[0], sizes[1]);
        let mut staging =
            D3d11StagingPool::new(&gpu, &sizes, 2, source.gpu_pixel_format()).unwrap();
        let FrameSet::Native(reco_core::source::NativeFrameSet::D3d11(old)) =
            source.next_frame().unwrap().unwrap().images
        else {
            panic!("expected D3D11VA frames");
        };
        staging.stage_frames(&old, 0).unwrap();
        source.seek(2).unwrap();
        let FrameSet::Native(reco_core::source::NativeFrameSet::D3d11(new)) =
            source.next_frame().unwrap().unwrap().images
        else {
            panic!("expected D3D11VA frames after seek");
        };
        staging.stage_frames(&new, 1).unwrap();
        drop(source);
        staging.stage_frames(&old, 0).unwrap();
    }
}
