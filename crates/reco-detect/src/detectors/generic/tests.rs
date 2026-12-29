use super::*;
use reco_core::detect::detector::{YuvColor, YuvView};
use reco_core::detect::inference::{DType, SessionInfo, SessionOutputs, TensorSpec};

struct StoredRfDetrSession {
    info: SessionInfo,
    box_shape: [usize; 3],
    logit_shape: [usize; 3],
    boxes: Vec<f32>,
    logits: Vec<f32>,
}

impl InferenceSession for StoredRfDetrSession {
    fn info(&self) -> &SessionInfo {
        &self.info
    }

    fn run<'a>(
        &'a mut self,
        inputs: &[(&str, TensorView<'_>)],
    ) -> Result<SessionOutputs<'a>, DetectorError> {
        let [batch, 3, 16, 16] = *inputs[0].1.shape() else {
            return Err(DetectorError::InferenceFailed("bad input shape".into()));
        };
        self.box_shape = [batch, 1, 4];
        self.logit_shape = [batch, 1, 2];
        self.boxes.clear();
        self.logits.clear();
        for b in 0..batch {
            self.boxes
                .extend_from_slice(&[0.25 + 0.25 * b as f32, 0.5, 0.1, 0.2]);
            self.logits.extend_from_slice(&[4.0, 9.0]);
        }
        SessionOutputs::new(vec![
            ("labels", TensorView::f32(&self.logit_shape, &self.logits)?),
            ("dets", TensorView::f32(&self.box_shape, &self.boxes)?),
        ])
    }
}

#[test]
fn session_detector_auto_infers_rf_detr_and_runs_stereo_batch() {
    let session = Box::new(StoredRfDetrSession {
        info: SessionInfo {
            runtime: "fake",
            device: "CPU".into(),
            inputs: vec![TensorSpec {
                name: "input".into(),
                dtype: DType::F32,
                shape: vec![-1, 3, 16, 16],
            }],
            outputs: vec![
                TensorSpec {
                    name: "dets".into(),
                    dtype: DType::F32,
                    shape: vec![-1, 1, 4],
                },
                TensorSpec {
                    name: "labels".into(),
                    dtype: DType::F32,
                    shape: vec![-1, 1, 2],
                },
            ],
        },
        box_shape: [1, 1, 4],
        logit_shape: [1, 1, 2],
        boxes: Vec::new(),
        logits: Vec::new(),
    });
    let labels = vec!["ball".to_string()];
    let head = infer_detector_head(session.as_ref(), 0.5, &labels).unwrap();
    let mut det = SessionDetector::new(session, head, labels).unwrap();

    let y = [128u8; 24];
    let uv = [128u8; 12];
    let f0 = DetectorFrame::Yuv(YuvView::packed_nv12(6, 4, &y, &uv, YuvColor::default()));
    let f1 = DetectorFrame::Yuv(YuvView::packed_nv12(6, 4, &y, &uv, YuvColor::default()));

    let single = det.detect(0, &f0).unwrap();
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].class_id, 0);
    assert!((single[0].center_x - 0.25).abs() < 1e-6);

    let batch = det.detect_batch(&[(0, &f0), (1, &f1)]).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0][0].camera, 0);
    assert!((batch[0][0].center_x - 0.25).abs() < 1e-6);
    assert_eq!(batch[1][0].camera, 1);
    assert!((batch[1][0].center_x - 0.50).abs() < 1e-6);
}

#[cfg(feature = "gpu")]
#[test]
fn wgpu_session_detector_enforces_camera_sizes_and_reuses_tensor_storage() {
    use std::sync::{Arc, Mutex};

    let gpu = match GpuContext::new_blocking() {
        Ok(gpu) => gpu,
        Err(error) if std::env::var_os("RECO_REQUIRE_GPU").is_none() => {
            eprintln!("GPU unavailable: {error}");
            return;
        }
        Err(error) => panic!("GPU required: {error}"),
    };

    struct ProbeSession {
        info: SessionInfo,
        calls: Arc<Mutex<Vec<usize>>>,
        empty_out: [f32; 0],
    }
    impl InferenceSession for ProbeSession {
        fn info(&self) -> &SessionInfo {
            &self.info
        }
        fn run<'a>(
            &'a mut self,
            inputs: &[(&str, TensorView<'_>)],
        ) -> Result<SessionOutputs<'a>, DetectorError> {
            let data = inputs[0].1.data().as_f32().unwrap();
            assert_eq!(data.len(), 3 * 8 * 8);
            self.calls.lock().unwrap().push(data.as_ptr() as usize);
            SessionOutputs::new(vec![("out", TensorView::f32(&[1, 0, 6], &self.empty_out)?)])
        }
    }

    let calls = Arc::new(Mutex::new(Vec::new()));
    let session = Box::new(ProbeSession {
        info: SessionInfo {
            runtime: "probe",
            device: "CPU".into(),
            inputs: vec![TensorSpec {
                name: "images".into(),
                dtype: DType::F32,
                shape: vec![1, 3, 8, 8],
            }],
            outputs: vec![TensorSpec {
                name: "out".into(),
                dtype: DType::F32,
                shape: vec![1, 0, 6],
            }],
        },
        calls: calls.clone(),
        empty_out: [],
    });
    let sizes = vec![(6, 4), (4, 6)];
    let mut det = SessionDetector::new(
        session,
        DetectorHead::YoloEndToEnd {
            confidence_threshold: 0.25,
        },
        Vec::new(),
    )
    .unwrap()
    .with_source_sizes(sizes.clone())
    .unwrap()
    .with_wgpu(gpu.clone())
    .unwrap();

    let planes: Vec<_> = sizes
        .iter()
        .enumerate()
        .map(|(camera, &(w, h))| {
            [false, true].map(|uv| {
                let tex = gpu.device().create_texture(&wgpu::TextureDescriptor {
                    label: Some("session-detector fixture"),
                    size: wgpu::Extent3d {
                        width: if uv { w / 2 } else { w },
                        height: if uv { h / 2 } else { h },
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
                gpu.queue().write_texture(
                    tex.as_image_copy(),
                    &vec![
                        if uv { 128 } else { (200 - camera * 100) as u8 };
                        (w * tex.height()) as usize
                    ],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w),
                        rows_per_image: None,
                    },
                    tex.size(),
                );
                tex.create_view(&Default::default())
            })
        })
        .collect();

    let frame = |cam: usize, (width, height)| DetectorFrame::WgpuNv12 {
        y_view: &planes[cam][0],
        uv_view: &planes[cam][1],
        width,
        height,
        rotation: 0,
        color: YuvColor {
            full_range: true,
            ..Default::default()
        },
    };
    assert!(det.detect(2, &frame(0, sizes[0])).is_err());
    assert!(det.detect(0, &frame(0, sizes[1])).is_err());
    assert!(det.detect(0, &frame(1, sizes[0])).is_err());
    assert!(calls.lock().unwrap().is_empty());

    for cam in [0, 1, 0] {
        det.detect(cam, &frame(cam, sizes[cam])).unwrap();
    }
    let ptrs = calls.lock().unwrap();
    assert_eq!(ptrs.len(), 3);
    assert!(ptrs.iter().all(|&p| p == ptrs[0]));
}

#[test]
fn inspect_and_infer_reject_incompatible_contracts_and_accept_rotated_host_frames() {
    struct StubSession(SessionInfo);
    impl InferenceSession for StubSession {
        fn info(&self) -> &SessionInfo {
            &self.0
        }
        fn run<'a>(
            &'a mut self,
            _: &[(&str, TensorView<'_>)],
        ) -> Result<SessionOutputs<'a>, DetectorError> {
            SessionOutputs::new(Vec::new())
        }
    }

    // Fixed batch > 1, extra required input, and non-F32 input must fail inspection.
    let fixed_b2 = StubSession(SessionInfo {
        runtime: "stub",
        device: "CPU".into(),
        inputs: vec![TensorSpec {
            name: "images".into(),
            dtype: DType::F32,
            shape: vec![2, 3, 640, 640],
        }],
        outputs: vec![],
    });
    assert!(inspect_image_input(&fixed_b2, (640, 640)).is_err());

    let multi_in = StubSession(SessionInfo {
        runtime: "stub",
        device: "CPU".into(),
        inputs: vec![
            TensorSpec {
                name: "images".into(),
                dtype: DType::F32,
                shape: vec![1, 3, 640, 640],
            },
            TensorSpec {
                name: "extra".into(),
                dtype: DType::F32,
                shape: vec![1, 4],
            },
        ],
        outputs: vec![],
    });
    assert!(inspect_image_input(&multi_in, (640, 640)).is_err());

    let f16_in = StubSession(SessionInfo {
        runtime: "stub",
        device: "CPU".into(),
        inputs: vec![TensorSpec {
            name: "images".into(),
            dtype: DType::F16,
            shape: vec![1, 3, 640, 640],
        }],
        outputs: vec![],
    });
    assert!(inspect_image_input(&f16_in, (640, 640)).is_err());

    // F16 outputs must be rejected during head inference since decoders require F32.
    let f16_out = StubSession(SessionInfo {
        runtime: "stub",
        device: "CPU".into(),
        inputs: vec![TensorSpec {
            name: "images".into(),
            dtype: DType::F32,
            shape: vec![1, 3, 640, 640],
        }],
        outputs: vec![TensorSpec {
            name: "output0".into(),
            dtype: DType::F16,
            shape: vec![1, 300, 6],
        }],
    });
    assert!(infer_detector_head(&f16_out, 0.25, &[]).is_err());

    // Proposals-first `[1, 25200, 85]` must be rejected rather than misread as 25,200 features.
    let proposals_first = StubSession(SessionInfo {
        runtime: "stub",
        device: "CPU".into(),
        inputs: vec![TensorSpec {
            name: "images".into(),
            dtype: DType::F32,
            shape: vec![1, 3, 640, 640],
        }],
        outputs: vec![TensorSpec {
            name: "output0".into(),
            dtype: DType::F32,
            shape: vec![1, 25200, 85],
        }],
    });
    assert!(infer_detector_head(&proposals_first, 0.25, &[]).is_err());

    // Rotated 90° host frame (height x width) passes source_sizes validation.
    let mut det = SessionDetector::new(
        Box::new(StoredRfDetrSession {
            info: SessionInfo {
                runtime: "stub",
                device: "CPU".into(),
                inputs: vec![TensorSpec {
                    name: "input".into(),
                    dtype: DType::F32,
                    shape: vec![1, 3, 16, 16],
                }],
                outputs: vec![
                    TensorSpec {
                        name: "dets".into(),
                        dtype: DType::F32,
                        shape: vec![1, 1, 4],
                    },
                    TensorSpec {
                        name: "labels".into(),
                        dtype: DType::F32,
                        shape: vec![1, 1, 2],
                    },
                ],
            },
            box_shape: [1, 1, 4],
            logit_shape: [1, 1, 2],
            boxes: vec![0.5, 0.5, 0.2, 0.2],
            logits: vec![4.0, -4.0],
        }),
        DetectorHead::RfDetr(RfDetrConfig::standard(0.5, Some(1))),
        vec!["ball".into()],
    )
    .unwrap()
    .with_source_sizes(vec![(32, 16)])
    .unwrap();
    let rotated_rgba = vec![128u8; 16 * 32 * 4];
    let res = det.detect(
        0,
        &DetectorFrame::Rgba {
            data: &rotated_rgba,
            width: 16,
            height: 32,
        },
    );
    assert!(res.is_ok(), "rotated host frame must pass: {res:?}");
    det.warmup().expect("valid session warmup must pass");

    // Dynamic last-dim `[1, 300, -1]` with `end2end=true` must select YoloEndToEnd, not raw NMS.
    let e2e_dynamic_last = StubSession(SessionInfo {
        runtime: "stub",
        device: "CPU".into(),
        inputs: vec![TensorSpec {
            name: "images".into(),
            dtype: DType::F32,
            shape: vec![1, 3, 256, 768],
        }],
        outputs: vec![TensorSpec {
            name: "output0".into(),
            dtype: DType::F32,
            shape: vec![1, 300, -1],
        }],
    });
    assert!(matches!(
        infer_detector_head_with_end2end(&e2e_dynamic_last, 0.25, &[], Some(true)),
        Ok(DetectorHead::YoloEndToEnd { .. })
    ));
}
