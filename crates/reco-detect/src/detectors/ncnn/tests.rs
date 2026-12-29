//! Real NCNN tensor and inference regressions, using tiny generated models.

use super::*;
use reco_core::detect::detector::YuvView;

fn model(param: &str, weights: &[f32]) -> tempfile::TempDir {
    let model = tempfile::tempdir().unwrap();
    std::fs::write(model.path().join("model.ncnn.param"), param).unwrap();
    let bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(model.path().join("model.ncnn.bin"), bytes).unwrap();
    model
}

fn detector() -> NcnnYoloDetector {
    let model = model(
        "7767517\n2 2\nInput input 0 1 in0\nMemoryData output 0 1 out0 0=1 1=5\n",
        &[4.0, 4.0, 2.0, 2.0, 0.9],
    );
    NcnnYoloDetector::new(model.path(), 8, 0.25, Vec::new()).unwrap()
}

#[test]
fn ncnn_session_runs_portable_3d_tensor_roundtrip() {
    let dir = model(
        "7767517\n2 2\nInput input 0 1 in0\nSplit output 1 1 in0 out0\n",
        &[],
    );
    // Odd spatial size (5x5 = 25 floats, not 16-byte aligned) exercises NCNN `cstep` channel padding.
    let mut session = NcnnSession::load(
        dir.path(),
        vec![TensorSpec {
            name: "in0".into(),
            dtype: DType::F32,
            shape: vec![1, 3, 5, 5],
        }],
        vec![TensorSpec {
            name: "out0".into(),
            dtype: DType::F32,
            shape: vec![3, 5, 5],
        }],
        2,
    )
    .unwrap();
    let input_vals: Vec<f32> = (0..75).map(|i| i as f32 * 0.25).collect();
    let view = TensorView::f32(&[1, 3, 5, 5], &input_vals).unwrap();
    let outputs = session.run(&[("in0", view)]).unwrap();
    let out = outputs.get("out0").unwrap();
    assert_eq!(out.shape(), &[3, 5, 5]);
    assert_eq!(out.data().as_f32().unwrap(), input_vals.as_slice());
}

#[test]
fn repeated_inference() {
    let mut detector = detector();
    let frame = DetectorFrame::Yuv(YuvView::packed_nv12(
        6,
        4,
        &[200; 24],
        &[128; 12],
        Default::default(),
    ));
    for camera in 0..32 {
        let detections = detector.detect(camera, &frame).unwrap();
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].camera, camera);
    }
}

#[test]
fn alternating_cameras_recover_coordinates() {
    let mut detector = detector();
    for _ in 0..8 {
        for (camera, width, height, center, extent) in [
            (2, 8, 8, (0.5, 0.5), (0.25, 0.25)),
            (0, 6, 4, (0.5, 0.5625), (0.25, 0.375)),
            (1, 4, 6, (0.5625, 0.5), (0.375, 0.25)),
        ] {
            let frame = DetectorFrame::Yuv(YuvView::packed_nv12(
                width,
                height,
                &[200; 64],
                &[128; 32],
                Default::default(),
            ));
            let detections = detector.detect(camera, &frame).unwrap();
            assert_eq!(detections.len(), 1);
            let d = detections[0];
            assert_eq!(d.camera, camera);
            for (actual, expected) in [
                (d.center_x, center.0),
                (d.center_y, center.1),
                (d.width, extent.0),
                (d.height, extent.1),
            ] {
                assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
            }
        }
    }
}

#[test]
fn invalid_frames_are_errors_and_do_not_poison_the_detector() {
    let mut detector = detector();
    let color = reco_core::detect::detector::YuvColor::default();
    for frame in [
        YuvView::packed_nv12(0, 4, &[], &[], color),
        YuvView::packed_nv12(3, 4, &[0; 12], &[0; 6], color),
        YuvView::packed_nv12(4, 3, &[0; 12], &[0; 6], color),
        YuvView::packed_nv12(6, 4, &[0; 23], &[0; 12], color),
        YuvView::packed_nv12(6, 4, &[0; 24], &[0; 11], color),
        YuvView::packed_yuv420p(6, 4, &[0; 24], &[0; 5], &[0; 6], color),
        YuvView::packed_yuv420p(6, 4, &[0; 24], &[0; 6], &[0; 5], color),
        YuvView::packed_nv12(u32::MAX - 1, u32::MAX - 1, &[], &[], color),
    ] {
        assert!(detector.detect(0, &DetectorFrame::Yuv(frame)).is_err());
    }
    assert!(
        detector
            .detect(
                0,
                &DetectorFrame::Yuv(YuvView::packed_nv12(6, 4, &[100; 24], &[128; 12], color))
            )
            .is_ok()
    );
}

#[test]
fn invalid_configuration_is_rejected_before_loading() {
    for input in [0, u32::MAX, i32::MAX as u32, 65536] {
        assert!(
            NcnnYoloDetector::new("unused", input, 0.25, vec![])
                .err()
                .unwrap()
                .to_string()
                .contains("input tensor")
        );
    }
    for threshold in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
        assert!(
            NcnnYoloDetector::new("unused", 8, threshold, vec![])
                .err()
                .unwrap()
                .to_string()
                .contains("confidence")
        );
    }
}

#[test]
fn inference_error_paths_release_native_resources() {
    for param in [
        "7767517\n2 2\nInput input 0 1 wrong_input\nSplit output 1 1 wrong_input out0\n",
        "7767517\n2 2\nInput input 0 1 in0\nSplit output 1 1 in0 wrong_output\n",
    ] {
        let model = model(param, &[]);
        assert!(NcnnYoloDetector::new(model.path(), 8, 0.25, vec![]).is_err());
        let mut session = NcnnSession::load(
            model.path(),
            vec![TensorSpec {
                name: "in0".into(),
                dtype: DType::F32,
                shape: vec![1, 3, 8, 8],
            }],
            vec![TensorSpec {
                name: "out0".into(),
                dtype: DType::F32,
                shape: vec![-1, -1],
            }],
            2,
        )
        .unwrap();
        let zeros = vec![0.0f32; 3 * 8 * 8];
        let view = TensorView::f32(&[1, 3, 8, 8], &zeros).unwrap();
        for _ in 0..4 {
            assert!(session.run(&[("in0", view)]).is_err());
        }
    }
    let wrong_rank = model(
        "7767517\n2 2\nInput input 0 1 in0\nSplit output 1 1 in0 out0\n",
        &[],
    );
    assert!(NcnnYoloDetector::new(wrong_rank.path(), 8, 0.25, vec![]).is_err());
}

#[test]
fn malformed_boxes_are_discarded_and_nms_remains_class_aware() {
    let rows = [
        [4.0, 4.0, 4.0, f32::NAN, 4.0, 4.0, 4.0, 20.0],
        [4.0; 8],
        [2.0, 2.0, 2.0, 2.0, -2.0, 2.0, 2.0, 2.0],
        [2.0; 8],
        [0.9, 0.8, 0.0, 0.9, 0.9, f32::INFINITY, f32::NAN, 0.9],
        [0.0, 0.0, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let model = model(
        "7767517\n2 2\nInput input 0 1 in0\nMemoryData output 0 1 out0 0=8 1=6\n",
        rows.as_flattened(),
    );
    let mut detector = NcnnYoloDetector::new(model.path(), 8, 0.25, vec![]).unwrap();
    let detections = detector
        .detect(
            1,
            &DetectorFrame::Yuv(YuvView::packed_nv12(
                6,
                4,
                &[100; 24],
                &[128; 12],
                Default::default(),
            )),
        )
        .unwrap();
    assert_eq!(detections.len(), 2);
    assert_eq!(detections[0].class_id, 0);
    assert_eq!(detections[0].confidence, 0.9);
    assert_eq!(detections[1].class_id, 1);
    assert_eq!(detections[1].confidence, 0.85);
}

#[test]
fn invalid_output_shape_is_reported() {
    let model = model(
        "7767517\n2 2\nInput input 0 1 in0\nMemoryData output 0 1 out0 0=1 1=4\n",
        &[4.0, 4.0, 2.0, 2.0],
    );
    let error = NcnnYoloDetector::new(model.path(), 8, 0.25, vec![])
        .err()
        .expect("warmup must reject invalid YOLO output feature count");
    assert!(error.to_string().contains("feature count"), "{error}");
}
