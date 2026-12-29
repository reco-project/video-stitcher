//! NCNN selection at the shared consumer boundary.

use super::*;
use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::detect::detector::{DetectorFrame, YuvColor, YuvView};
use reco_core::projection::CameraRig;
use reco_core::render::viewport::ViewportSize;
use reco_core::stitch::{CpuExecutor, Executor};

fn stereo_session(sizes: Vec<(u32, u32)>) -> reco_core::Session {
    let cal = Calibration::new(
        sizes.iter().map(|&(w, h)| Lens::flat(w, h)).collect(),
        CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
        Framing::default(),
    );
    let exec = CpuExecutor::new(
        cal,
        ViewportSize {
            width: 16,
            height: 16,
        },
        sizes,
        false,
    )
    .unwrap();
    reco_core::Session::with_executor(Executor::Cpu(Box::new(exec)))
}

#[test]
fn host_ncnn_supports_mixed_sizes_in_both_camera_orders() {
    let model = tempfile::tempdir().unwrap();
    std::fs::write(
        model.path().join("model.ncnn.param"),
        "7767517\n2 2\nInput input 0 1 in0\nMemoryData output 0 1 out0 0=1 1=5\n",
    )
    .unwrap();
    let weights: Vec<u8> = [320.0_f32, 320.0, 40.0, 40.0, 0.9]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    std::fs::write(model.path().join("model.ncnn.bin"), weights).unwrap();
    for sizes in [vec![(6, 4), (4, 6)], vec![(4, 6), (6, 4)]] {
        let mut session = stereo_session(sizes.clone());
        let config = AutocamConfig::new(model.path());
        assert!(setup_autocam(&mut session, &config, 30.0, false).unwrap());
        assert!(session.detection_due(0));
        let frames: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(camera, &(width, height))| {
                (
                    camera,
                    DetectorFrame::Yuv(YuvView::packed_nv12(
                        width,
                        height,
                        &[100; 24],
                        &[128; 12],
                        YuvColor::default(),
                    )),
                )
            })
            .collect();
        session.run_detection_frames(&frames, &[]).unwrap();
        let dets = session.last_detections();
        assert_eq!(dets.len(), 2);
        for (camera, d) in dets.iter().enumerate() {
            assert_eq!(d.camera, camera);
            assert!((d.camera_center.0 - 0.5).abs() < 0.01);
            assert!((d.camera_center.1 - 0.5).abs() < 0.01);
        }
    }
}

#[test]
fn gpu_resident_ncnn_fails_setup_instead_of_silently_skipping_detection() {
    let model = tempfile::tempdir().unwrap();
    let mut session = stereo_session(vec![(6, 4); 2]);
    let error =
        setup_autocam(&mut session, &AutocamConfig::new(model.path()), 30.0, true).unwrap_err();
    assert!(error.to_string().contains("NCNN requires host YUV"));
    assert!(!session.detection_due(0));
}
