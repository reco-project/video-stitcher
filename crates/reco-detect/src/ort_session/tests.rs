use super::*;
use reco_core::detect::inference::{InferenceSession, TensorView};
use std::path::PathBuf;

#[test]
fn create_ort_session_nonexistent_model_returns_error() {
    let path = PathBuf::from("/tmp/this_model_does_not_exist_12345.onnx");
    let result = create_ort_session(&path, Vec::new());
    assert!(
        result.is_err(),
        "loading a nonexistent model should return an error"
    );
}

#[test]
fn create_ort_session_rejects_coreml_artifacts_with_native_backend_hint() {
    for artifact in ["models/ball.mlpackage", "models/ball.mlmodelc"] {
        let err = create_ort_session(Path::new(artifact), Vec::new())
            .err()
            .expect("CoreML artifact must be rejected before entering ORT");
        assert!(
            matches!(err, SessionError::UnsupportedModel(_)),
            "expected UnsupportedModel, got {err:?}"
        );
        let msg = err.to_string();
        assert!(msg.contains("native CoreML"), "{msg}");
    }
}

#[test]
fn ort_gate_returns_same_verdict_on_repeat_calls() {
    // The second call must return (not deadlock) and agree with the
    // first - the load-dynamic missing-library case wedges ort's
    // once-lock if Session::builder is entered twice (#446).
    let first = ort_runtime_available();
    let second = ort_runtime_available();
    assert_eq!(first.is_ok(), second.is_ok());
}

#[test]
fn ort_api_version_matches_pinned_desktop_runtime() {
    // Desktop packaging (`scripts/*-desktop.json`, `release.yml`) pins
    // ONNX Runtime 1.24.4. Keep ort's C API target at 24 unless the
    // bundled runtimes are upgraded in lockstep.
    assert_eq!(ort::MINOR_VERSION, 24);
}

#[test]
fn summarize_ep_placement_covers_pure_gpu_full_cpu_fallback_and_mixed_gpu_cpu() {
    let trt_cuda_report = AiProbeResult {
        providers: vec!["TensorRT".into(), "CUDA".into(), "CPU".into()],
        errors: Vec::new(),
    };

    // (a) Pure GPU placement (single GPU EP and multi-EP GPU placement).
    let pure_cuda = summarize_ep_placement(
        Some(&[("CUDAExecutionProvider".into(), 10)]),
        &AiProbeResult {
            providers: vec!["CUDA".into(), "CPU".into()],
            errors: vec!["TensorRT: missing nvinfer".into()],
        },
    );
    assert_eq!(pure_cuda.kind, PlacementKind::AcceleratedOnly);
    assert_eq!(pure_cuda.label, "CUDA");
    assert_eq!(
        pure_cuda.assigned,
        vec![ProviderNodeCount {
            provider: "CUDA".into(),
            nodes: 10,
        }]
    );

    let pure_multi = summarize_ep_placement(
        Some(&[
            ("TensorrtExecutionProvider".into(), 2),
            ("CUDAExecutionProvider".into(), 8),
        ]),
        &trt_cuda_report,
    );
    assert_eq!(pure_multi.kind, PlacementKind::AcceleratedOnly);
    assert_eq!(pure_multi.label, "TensorRT + CUDA");
    assert_eq!(
        pure_multi.assigned,
        vec![
            ProviderNodeCount {
                provider: "TensorRT".into(),
                nodes: 2,
            },
            ProviderNodeCount {
                provider: "CUDA".into(),
                nodes: 8,
            },
        ]
    );

    // (b) Pure CPU fallback (registered GPU EP received 0 nodes, or all GPU EPs failed).
    let silent_cpu_fallback = summarize_ep_placement(
        Some(&[
            ("CUDAExecutionProvider".into(), 0),
            ("CPUExecutionProvider".into(), 12),
        ]),
        &trt_cuda_report,
    );
    assert_eq!(silent_cpu_fallback.kind, PlacementKind::FullCpuFallback);
    assert_eq!(silent_cpu_fallback.label, "CPU (fallback)");
    assert_eq!(
        silent_cpu_fallback.assigned,
        vec![ProviderNodeCount {
            provider: "CPU".into(),
            nodes: 12,
        }]
    );

    let failed_gpu_fallback = summarize_ep_placement(
        Some(&[("CPU".into(), 5)]),
        &AiProbeResult {
            providers: vec!["CPU".into()],
            errors: vec!["TensorRT: missing".into(), "CUDA: failed".into()],
        },
    );
    assert_eq!(failed_gpu_fallback.kind, PlacementKind::FullCpuFallback);
    assert_eq!(failed_gpu_fallback.label, "CPU (fallback)");
    assert_eq!(
        failed_gpu_fallback.assigned,
        vec![ProviderNodeCount {
            provider: "CPU".into(),
            nodes: 5,
        }]
    );

    // Pure CPU build with no GPU provider failures.
    let pure_cpu = summarize_ep_placement(
        Some(&[("CPU".into(), 5)]),
        &AiProbeResult {
            providers: vec!["CPU".into()],
            errors: Vec::new(),
        },
    );
    assert_eq!(pure_cpu.kind, PlacementKind::CpuOnly);
    assert_eq!(pure_cpu.label, "CPU");
    assert_eq!(
        pure_cpu.assigned,
        vec![ProviderNodeCount {
            provider: "CPU".into(),
            nodes: 5,
        }]
    );

    // (c) Mixed GPU + CPU placement preserves all providers and exact node counts,
    //     surfacing partial CPU fallback without claiming full CPU fallback or hiding CPU.
    let mixed = summarize_ep_placement(
        Some(&[
            ("CPUExecutionProvider".into(), 2),
            ("TensorrtExecutionProvider".into(), 1),
            ("CUDAExecutionProvider".into(), 3),
            ("CUDAExecutionProvider".into(), 1),
        ]),
        &trt_cuda_report,
    );
    assert_eq!(mixed.kind, PlacementKind::MixedWithCpuFallback);
    assert_eq!(
        mixed.label,
        "TensorRT=1 + CUDA=4 + CPU=2 (partial CPU fallback)"
    );
    assert_ne!(mixed.label, "CPU (fallback)");
    assert_eq!(
        mixed.assigned,
        vec![
            ProviderNodeCount {
                provider: "TensorRT".into(),
                nodes: 1,
            },
            ProviderNodeCount {
                provider: "CUDA".into(),
                nodes: 4,
            },
            ProviderNodeCount {
                provider: "CPU".into(),
                nodes: 2,
            },
        ]
    );

    // Assignment info unavailable: label honestly as registered rather than active.
    let registered_only = summarize_ep_placement(None, &trt_cuda_report);
    assert_eq!(registered_only.kind, PlacementKind::RegisteredOnly);
    assert_eq!(registered_only.label, "TensorRT + CUDA (registered)");
    assert!(registered_only.assigned.is_empty());

    assert_eq!(
        normalize_ort_ep_name("TensorrtExecutionProvider"),
        "TensorRT"
    );
    assert_eq!(normalize_ort_ep_name("CUDAExecutionProvider"), "CUDA");
    assert_eq!(normalize_ort_ep_name("CoreMLExecutionProvider"), "CoreML");
    assert_eq!(normalize_ort_ep_name("DmlExecutionProvider"), "DirectML");
    assert_eq!(normalize_ort_ep_name("CPUExecutionProvider"), "CPU");
}

#[test]
fn ep_placement_summary_canonicalizes_accelerator_ordering() {
    let report_trt_first = AiProbeResult {
        providers: vec!["TensorRT".into(), "CUDA".into(), "CPU".into()],
        errors: Vec::new(),
    };
    let report_cuda_first = AiProbeResult {
        providers: vec!["CUDA".into(), "TensorRT".into(), "CPU".into()],
        errors: Vec::new(),
    };

    // Reversed [CUDA, TensorRT] vs [TensorRT, CUDA] produce identical labels and vectors.
    let a = summarize_ep_placement(
        Some(&[
            ("CUDAExecutionProvider".into(), 8),
            ("TensorrtExecutionProvider".into(), 2),
        ]),
        &report_cuda_first,
    );
    let b = summarize_ep_placement(
        Some(&[
            ("TensorrtExecutionProvider".into(), 2),
            ("CUDAExecutionProvider".into(), 8),
        ]),
        &report_trt_first,
    );
    assert_eq!(a.kind, PlacementKind::AcceleratedOnly);
    assert_eq!(a.label, "TensorRT + CUDA");
    assert_eq!(a.label, b.label);
    assert_eq!(a.assigned, b.assigned);
    assert_eq!(
        a.assigned,
        vec![
            ProviderNodeCount {
                provider: "TensorRT".into(),
                nodes: 2,
            },
            ProviderNodeCount {
                provider: "CUDA".into(),
                nodes: 8,
            },
        ]
    );

    // Mixed GPU + CPU permutations also match identically, with CPU always last.
    let mixed_a = summarize_ep_placement(
        Some(&[
            ("CPUExecutionProvider".into(), 3),
            ("CUDAExecutionProvider".into(), 7),
            ("TensorrtExecutionProvider".into(), 4),
        ]),
        &report_cuda_first,
    );
    let mixed_b = summarize_ep_placement(
        Some(&[
            ("TensorrtExecutionProvider".into(), 4),
            ("CPUExecutionProvider".into(), 3),
            ("CUDAExecutionProvider".into(), 7),
        ]),
        &report_trt_first,
    );
    assert_eq!(mixed_a.kind, PlacementKind::MixedWithCpuFallback);
    assert_eq!(
        mixed_a.label,
        "TensorRT=4 + CUDA=7 + CPU=3 (partial CPU fallback)"
    );
    assert_eq!(mixed_a.label, mixed_b.label);
    assert_eq!(mixed_a.assigned, mixed_b.assigned);

    // Full canonical precedence: TensorRT -> CUDA -> CoreML -> DirectML -> others lex -> CPU.
    let full = summarize_ep_placement(
        Some(&[
            ("ROCMExecutionProvider".into(), 1),
            ("CPUExecutionProvider".into(), 2),
            ("DmlExecutionProvider".into(), 3),
            ("OpenVINOExecutionProvider".into(), 4),
            ("CoreMLExecutionProvider".into(), 5),
            ("CUDAExecutionProvider".into(), 6),
            ("TensorrtExecutionProvider".into(), 7),
        ]),
        &report_trt_first,
    );
    let providers: Vec<&str> = full.assigned.iter().map(|p| p.provider.as_str()).collect();
    assert_eq!(
        providers,
        vec![
            "TensorRT", "CUDA", "CoreML", "DirectML", "OpenVINO", "ROCM", "CPU"
        ]
    );

    // Registered-only fallback also canonicalizes provider order.
    let reg_a = summarize_ep_placement(None, &report_cuda_first);
    let reg_b = summarize_ep_placement(None, &report_trt_first);
    assert_eq!(reg_a.label, "TensorRT + CUDA (registered)");
    assert_eq!(reg_a.label, reg_b.label);
}

#[test]
fn post_load_ep_graph_assignment_reports_real_ort_nodes() {
    if ort_runtime_available().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("identity.onnx");
    std::fs::write(&model, provider_tests::IDENTITY).unwrap();
    let created = create_ort_session(&model, Vec::new()).unwrap();
    let assigned = assigned_execution_providers(&created.session).unwrap();
    assert!(
        !assigned.is_empty(),
        "ORT 1.24 should report post-load graph assignment when enabled"
    );
    assert!(
        !created.placement.assigned.is_empty(),
        "EpPlacementSummary should preserve post-load provider node counts"
    );
    assert_ne!(
        created.placement.kind,
        PlacementKind::RegisteredOnly,
        "expected post-load assigned EP rather than pre-load registered fallback, got {}",
        created.placement.label
    );
}

// Minimal ONNX protobuf (IR 8, opset 13) encoder for synthetic multi-tensor tests.
fn pb_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            buf.push(b);
            break;
        }
        buf.push(b | 0x80);
    }
}
fn pb_tag(buf: &mut Vec<u8>, field: u32, wire: u32) {
    pb_varint(buf, u64::from((field << 3) | wire));
}
fn pb_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    pb_tag(buf, field, 2);
    pb_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}
fn pb_value_info(name: &str, elem_type: u64, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim_msg = Vec::new();
        pb_tag(&mut dim_msg, 1, 0);
        pb_varint(&mut dim_msg, d as u64);
        pb_bytes(&mut shape, 1, &dim_msg);
    }
    let mut tensor_ty = Vec::new();
    pb_tag(&mut tensor_ty, 1, 0);
    pb_varint(&mut tensor_ty, elem_type);
    pb_bytes(&mut tensor_ty, 2, &shape);

    let mut type_proto = Vec::new();
    pb_bytes(&mut type_proto, 1, &tensor_ty);

    let mut vi = Vec::new();
    pb_bytes(&mut vi, 1, name.as_bytes());
    pb_bytes(&mut vi, 2, &type_proto);
    vi
}
fn pb_node(op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    for &i in inputs {
        pb_bytes(&mut n, 1, i.as_bytes());
    }
    for &o in outputs {
        pb_bytes(&mut n, 2, o.as_bytes());
    }
    pb_bytes(&mut n, 4, op.as_bytes());
    for a in attrs {
        pb_bytes(&mut n, 5, a);
    }
    n
}
fn pb_const_f32_node(out: &str, dims: &[i64], values: &[f32]) -> Vec<u8> {
    let mut tensor = Vec::new();
    for &d in dims {
        pb_tag(&mut tensor, 1, 0);
        pb_varint(&mut tensor, d as u64);
    }
    pb_tag(&mut tensor, 2, 0);
    pb_varint(&mut tensor, 1); // FLOAT
    pb_bytes(&mut tensor, 9, bytemuck::cast_slice(values)); // raw_data

    let mut attr = Vec::new();
    pb_bytes(&mut attr, 1, b"value");
    pb_bytes(&mut attr, 5, &tensor); // t: TensorProto
    pb_tag(&mut attr, 20, 0);
    pb_varint(&mut attr, 4); // AttributeType::TENSOR
    pb_node("Constant", &[], &[out], &[attr])
}
fn pb_model(nodes: &[Vec<u8>], inputs: &[Vec<u8>], outputs: &[Vec<u8>], opset: u64) -> Vec<u8> {
    let mut graph = Vec::new();
    for n in nodes {
        pb_bytes(&mut graph, 1, n);
    }
    pb_bytes(&mut graph, 2, b"test_graph");
    for i in inputs {
        pb_bytes(&mut graph, 11, i);
    }
    for o in outputs {
        pb_bytes(&mut graph, 12, o);
    }

    let mut opset_msg = Vec::new();
    pb_bytes(&mut opset_msg, 1, b"");
    pb_tag(&mut opset_msg, 2, 0);
    pb_varint(&mut opset_msg, opset);

    let mut model = Vec::new();
    pb_tag(&mut model, 1, 0);
    pb_varint(&mut model, 8); // IR version 8
    pb_bytes(&mut model, 7, &graph);
    pb_bytes(&mut model, 8, &opset_msg);
    model
}

#[test]
fn ort_session_multi_tensor_roundtrips_all_portable_dtypes() {
    if ort_runtime_available().is_err() {
        return;
    }
    // ONNX TensorProto DataType codes: 1=FLOAT, 2=UINT8, 6=INT32, 7=INT64, 10=FLOAT16.
    let specs = [
        ("in_f32", "out_f32", 1u64, [1i64, 2]),
        ("in_f16", "out_f16", 10u64, [1i64, 2]),
        ("in_u8", "out_u8", 2u64, [1i64, 3]),
        ("in_i32", "out_i32", 6u64, [1i64, 1]),
        ("in_i64", "out_i64", 7u64, [1i64, 1]),
    ];
    let nodes: Vec<_> = specs
        .iter()
        .map(|&(i, o, _, _)| pb_node("Identity", &[i], &[o], &[]))
        .collect();
    let inputs: Vec<_> = specs
        .iter()
        .map(|&(i, _, dt, dims)| pb_value_info(i, dt, &dims))
        .collect();
    let outputs: Vec<_> = specs
        .iter()
        .map(|&(_, o, dt, dims)| pb_value_info(o, dt, &dims))
        .collect();
    let bytes = pb_model(&nodes, &inputs, &outputs, 13);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multi_dtype.onnx");
    std::fs::write(&path, bytes).unwrap();

    let mut session = OrtSession::load(
        &path,
        &OrtSessionOptions {
            preferred_device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(session.info().inputs.len(), 5);
    assert_eq!(session.info().outputs.len(), 5);

    let f32_in = [1.5f32, -2.25];
    let f16_in = [
        half::f16::from_f32(0.5).to_bits(),
        half::f16::from_f32(-3.0).to_bits(),
    ];
    let u8_in = [10u8, 128, 255];
    let i32_in = [7i32];
    let i64_in = [42i64];

    let out = session
        .run(&[
            ("in_f32", TensorView::f32(&[1, 2], &f32_in).unwrap()),
            ("in_f16", TensorView::f16_bits(&[1, 2], &f16_in).unwrap()),
            ("in_u8", TensorView::u8(&[1, 3], &u8_in).unwrap()),
            ("in_i32", TensorView::i32(&[1, 1], &i32_in).unwrap()),
            ("in_i64", TensorView::i64(&[1, 1], &i64_in).unwrap()),
        ])
        .unwrap();
    assert_eq!(
        out.get("out_f32").unwrap().data().as_f32(),
        Some(&f32_in[..])
    );
    assert_eq!(
        out.get("out_f16").unwrap().data().as_f16_bits(),
        Some(&f16_in[..])
    );
    assert_eq!(out.get("out_u8").unwrap().data().as_u8(), Some(&u8_in[..]));
    assert_eq!(
        out.get("out_i32").unwrap().data().as_i32(),
        Some(&i32_in[..])
    );
    assert_eq!(
        out.get("out_i64").unwrap().data().as_i64(),
        Some(&i64_in[..])
    );
}

#[test]
fn ort_session_drives_synthetic_rf_detr_end_to_end() {
    if ort_runtime_available().is_err() {
        return;
    }
    // Synthetic RF-DETR: consumes `input [1,3,16,16]`, emits named `dets [1,1,4]`
    // (cx=0.35, cy=0.65, w=0.1, h=0.2) and `labels [1,1,2]` (class 0 logit=4.0, bg logit=9.0).
    let nodes = vec![
        pb_const_f32_node("dets", &[1, 1, 4], &[0.35, 0.65, 0.1, 0.2]),
        pb_const_f32_node("labels", &[1, 1, 2], &[4.0, 9.0]),
    ];
    let inputs = vec![pb_value_info("input", 1, &[1, 3, 16, 16])];
    let outputs = vec![
        pb_value_info("dets", 1, &[1, 1, 4]),
        pb_value_info("labels", 1, &[1, 1, 2]),
    ];
    let bytes = pb_model(&nodes, &inputs, &outputs, 13);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rfdetr.onnx");
    std::fs::write(&path, bytes).unwrap();

    let session = OrtSession::load(
        &path,
        &OrtSessionOptions {
            preferred_device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let labels = vec!["ball".to_string()];
    let head = crate::infer_detector_head(&session, 0.5, &labels).unwrap();
    let mut detector = crate::SessionDetector::new(Box::new(session), head, labels).unwrap();

    let y = [128u8; 24];
    let uv = [128u8; 12];
    let frame = reco_core::detect::detector::DetectorFrame::Yuv(
        reco_core::detect::detector::YuvView::packed_nv12(
            6,
            4,
            &y,
            &uv,
            reco_core::detect::detector::YuvColor::default(),
        ),
    );
    let dets = reco_core::detect::detector::Detector::detect(&mut detector, 1, &frame).unwrap();
    assert_eq!(dets.len(), 1);
    assert_eq!(dets[0].camera, 1);
    assert_eq!(dets[0].class_id, 0);
    assert!((dets[0].center_x - 0.35).abs() < 1e-6);
    assert!((dets[0].center_y - 0.65).abs() < 1e-6);
}
