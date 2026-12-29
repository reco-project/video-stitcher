use super::*;

#[test]
fn ffi_dtype_codes_roundtrip_all_portable_dtypes() {
    for dtype in [
        DType::F32,
        DType::F16,
        DType::U8,
        DType::I8,
        DType::I32,
        DType::I64,
    ] {
        let code = dtype_to_ffi_code(dtype);
        assert_eq!(ffi_code_to_dtype(code).unwrap(), dtype);
    }
    assert!(ffi_code_to_dtype(99).is_err());
    assert!(ffi_code_to_dtype(-1).is_err());
}

#[test]
fn decode_raw_output_tensor_handles_all_dtypes_and_rejects_truncation() {
    let f32_bytes: Vec<u8> = [1.5f32, -2.25f32]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
    let t = decode_raw_output_tensor(DType::F32, vec![1, 2], &f32_bytes).unwrap();
    assert_eq!(t.as_view().data().as_f32().unwrap(), &[1.5, -2.25]);

    let f16_bytes: Vec<u8> = [0x3c00u16, 0x4000u16]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    let t = decode_raw_output_tensor(DType::F16, vec![2], &f16_bytes).unwrap();
    assert_eq!(t.as_view().data().as_f16_bits().unwrap(), &[0x3c00, 0x4000]);

    let t = decode_raw_output_tensor(DType::U8, vec![3], &[10, 20, 30]).unwrap();
    assert_eq!(t.as_view().data().as_u8().unwrap(), &[10, 20, 30]);

    let t = decode_raw_output_tensor(DType::I8, vec![2], &[0x80, 0x7f]).unwrap();
    assert_eq!(t.as_view().data().as_i8().unwrap(), &[-128, 127]);

    let i32_bytes: Vec<u8> = [7i32, -9i32]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect();
    let t = decode_raw_output_tensor(DType::I32, vec![2], &i32_bytes).unwrap();
    assert_eq!(t.as_view().data().as_i32().unwrap(), &[7, -9]);

    let i64_bytes: Vec<u8> = [42i64, -100i64]
        .into_iter()
        .flat_map(i64::to_ne_bytes)
        .collect();
    let t = decode_raw_output_tensor(DType::I64, vec![2], &i64_bytes).unwrap();
    assert_eq!(t.as_view().data().as_i64().unwrap(), &[42, -100]);

    assert!(decode_raw_output_tensor(DType::F32, vec![2], &[0u8; 6]).is_err());
}

#[test]
fn find_coreml_fallback_sibling_prefers_mlmodelc_over_mlpackage() {
    let dir = tempfile::tempdir().unwrap();
    let ai_path = dir.path().join("framer.aimodel");
    std::fs::write(&ai_path, b"placeholder").unwrap();
    assert!(find_coreml_fallback_sibling(&ai_path).is_none());

    let pkg = dir.path().join("framer.mlpackage");
    std::fs::create_dir(&pkg).unwrap();
    assert_eq!(find_coreml_fallback_sibling(&ai_path), Some(pkg.clone()));

    let compiled = dir.path().join("framer.mlmodelc");
    std::fs::create_dir(&compiled).unwrap();
    assert_eq!(find_coreml_fallback_sibling(&ai_path), Some(compiled));
}

#[test]
fn compute_unit_codes_and_default_options_match_bridge_contract() {
    assert_eq!(CoreAiComputeUnits::All.ffi_code(), 0);
    assert_eq!(CoreAiComputeUnits::CpuAndNeuralEngine.ffi_code(), 1);
    assert_eq!(CoreAiComputeUnits::CpuAndGpu.ffi_code(), 2);
    assert_eq!(CoreAiComputeUnits::CpuOnly.ffi_code(), 3);

    let opts = CoreAiSessionOptions::default();
    assert_eq!(opts.compute_units, CoreAiComputeUnits::All);
    assert_eq!(opts.function_name, "main");
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn apple_bridge_links_and_reports_clean_error_on_missing_model() {
    let _available = is_coreai_available();
    let err = CoreAiSession::load(
        Path::new("/tmp/reco_nonexistent_coreai_model_12345.aimodel"),
        &CoreAiSessionOptions::default(),
    )
    .err()
    .expect("loading a nonexistent .aimodel must return an error");
    assert!(!err.to_string().is_empty());
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
#[test]
fn non_apple_targets_report_unavailable_cleanly() {
    assert!(!is_coreai_available());
    let err = CoreAiSession::load(Path::new("model.aimodel"), &CoreAiSessionOptions::default())
        .err()
        .expect("non-Apple CoreAiSession::load must error");
    assert!(err.to_string().contains("macOS 27+"));
}
