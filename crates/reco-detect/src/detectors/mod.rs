//! Detection backend implementations.
//!
//! Each submodule implements a specific backend (CPU ORT, GPU ORT,
//! Metal, native TensorRT). Shared postprocessing logic lives here.

#[cfg(feature = "ort")]
pub(crate) mod cpu;
#[cfg(all(feature = "gpu", feature = "ort", target_os = "macos"))]
pub(crate) mod metal;
#[cfg(any(feature = "ort", test))]
pub(crate) mod names;
#[cfg(feature = "ncnn")]
pub(crate) mod ncnn;
#[cfg(all(
    feature = "gpu",
    feature = "ort",
    any(target_os = "linux", target_os = "windows")
))]
pub(crate) mod ort_gpu;
#[cfg(feature = "tensorrt-native")]
pub(crate) mod trt;

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    any(feature = "ort", feature = "tensorrt-native")
))]
mod tensor_probe;

use std::path::Path;

#[cfg(any(feature = "ort", feature = "tensorrt-native", test))]
use reco_core::detect::detector::Detection;
#[cfg(any(feature = "ort", feature = "tensorrt-native", test))]
use reco_core::geometry::CameraIndex;

/// Parse YOLO end-to-end NMS output `[1, N, 6]` into detections.
///
/// Each row is `[x1, y1, x2, y2, confidence, class_id]` in letterboxed
/// pixel coordinates. Coordinates are un-letterboxed and normalized to `[0, 1]`.
///
/// This is the single shared implementation used by all detector backends.
#[cfg(any(feature = "ort", feature = "tensorrt-native", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn postprocess(
    data: &[f32],
    n: usize,
    camera: CameraIndex,
    confidence_threshold: f32,
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    frame_width: u32,
    frame_height: u32,
) -> Vec<Detection> {
    reco_core::profile_scope!("yolo_postprocess");
    let Some(expected_len) = n.checked_mul(6) else {
        log::error!("YOLO output detection count overflow: {n} detections x 6");
        return Vec::new();
    };
    if data.len() < expected_len {
        log::error!(
            "YOLO output buffer too small: got {} floats, expected {} ({} detections x 6)",
            data.len(),
            expected_len,
            n,
        );
        return Vec::new();
    }

    let mut detections = Vec::new();
    let fw = frame_width as f32;
    let fh = frame_height as f32;

    for i in 0..n {
        let base = i * 6;
        let conf = data[base + 4];
        // NaN-safe filter: `NaN < x` is always false, so a naive comparison
        // would let NaN confidences through and poison downstream tracking
        // (`f32::clamp` preserves NaN). Reject non-finite confidence first.
        if !conf.is_finite() || conf < confidence_threshold {
            continue;
        }

        let x1 = data[base];
        let y1 = data[base + 1];
        let x2 = data[base + 2];
        let y2 = data[base + 3];
        if !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
            continue;
        }
        // `f32 as u16` is saturating in release but UB-adjacent for NaN in
        // some toolchains; reject explicitly.
        let class_id_f = data[base + 5];
        if !class_id_f.is_finite() || !(0.0..=u16::MAX as f32).contains(&class_id_f) {
            continue;
        }
        let class_id = class_id_f as u16;

        // Un-letterbox: map from padded input coords to original frame coords.
        let orig_x1 = (x1 - pad_x) / scale;
        let orig_y1 = (y1 - pad_y) / scale;
        let orig_x2 = (x2 - pad_x) / scale;
        let orig_y2 = (y2 - pad_y) / scale;

        // Normalize to [0, 1] center + size.
        let cx = ((orig_x1 + orig_x2) / 2.0) / fw;
        let cy = ((orig_y1 + orig_y2) / 2.0) / fh;
        // Use .abs() for defensive width/height (handles inverted coords from TRT).
        let w = (orig_x2 - orig_x1).abs() / fw;
        let h = (orig_y2 - orig_y1).abs() / fh;

        // Skip if center is outside the frame.
        if !(0.0..=1.0).contains(&cx) || !(0.0..=1.0).contains(&cy) {
            continue;
        }

        detections.push(Detection {
            camera,
            class_id,
            confidence: conf,
            center_x: cx.clamp(0.0, 1.0),
            center_y: cy.clamp(0.0, 1.0),
            width: w.clamp(0.0, 1.0),
            height: h.clamp(0.0, 1.0),
        });
    }

    detections
}

#[cfg(feature = "ort")]
pub(super) fn log_detections(
    prefix: &str,
    camera: CameraIndex,
    detections: &[Detection],
    labels: &[String],
) {
    if detections.is_empty() {
        return;
    }
    log::debug!(
        "{prefix}camera {:?}: {} detection(s) - {}",
        camera,
        detections.len(),
        detections
            .iter()
            .map(|d| {
                let name = labels
                    .get(d.class_id as usize)
                    .map(|s| s.as_str())
                    .unwrap_or("?");
                format!(
                    "{}({:.0}%@{:.2},{:.2})",
                    name,
                    d.confidence * 100.0,
                    d.center_x,
                    d.center_y
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    );
}

#[cfg(feature = "ort")]
fn detection_count(shape: &[i64]) -> Result<usize, reco_core::detect::detector::DetectorError> {
    if let [1, rows, 6] = shape
        && let Ok(n) = usize::try_from(*rows)
        && n.checked_mul(6).is_some()
    {
        return Ok(n);
    }
    Err(reco_core::detect::detector::DetectorError::InferenceFailed(
        format!("expected detector output [1, N, 6], got {shape:?}"),
    ))
}

/// Validated `[1, N, 6]` float32 CoreML output tensor layout.
#[cfg(any(all(feature = "ort", target_os = "macos"), test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CoreMlOutputLayout {
    pub(crate) rows: usize,
    /// Stride in f32 elements between consecutive detection rows (`>= 6` when `rows > 1`).
    pub(crate) row_stride: usize,
    /// Minimum backing buffer length in f32 elements required to read all `rows`.
    pub(crate) required_floats: usize,
}

/// Validate a CoreML output tensor's shape (`[1, N, 6]`), logical element count,
/// and strides before copying float32 rows out of `MLMultiArray`.
#[cfg(any(all(feature = "ort", target_os = "macos"), test))]
pub(crate) fn validate_coreml_output_layout(
    shape: &[i64],
    strides: &[i64],
    count: i64,
) -> Result<CoreMlOutputLayout, String> {
    let [1, rows_i64, 6] = shape else {
        return Err(format!("expected detector output [1, N, 6], got {shape:?}"));
    };
    let rows = usize::try_from(*rows_i64)
        .map_err(|_| format!("invalid CoreML output row count in shape {shape:?}"))?;
    let expected_count = rows
        .checked_mul(6)
        .ok_or_else(|| format!("CoreML output element count overflow for shape {shape:?}"))?;
    let count_usize =
        usize::try_from(count).map_err(|_| format!("negative CoreML output count {count}"))?;
    if count_usize != expected_count {
        return Err(format!(
            "CoreML output count {count} does not match shape {shape:?} (expected {expected_count})"
        ));
    }
    let [_, row_stride_i64, elem_stride_i64] = strides else {
        return Err(format!(
            "expected 3D CoreML output strides for [1, N, 6], got {strides:?}"
        ));
    };
    if rows == 0 {
        return Ok(CoreMlOutputLayout {
            rows: 0,
            row_stride: 6,
            required_floats: 0,
        });
    }
    if *elem_stride_i64 != 1 {
        return Err(format!(
            "unsupported non-unit innermost CoreML output stride {strides:?}"
        ));
    }
    let row_stride = if rows == 1 {
        6
    } else {
        let s = usize::try_from(*row_stride_i64)
            .map_err(|_| format!("invalid CoreML output row stride in {strides:?}"))?;
        if s < 6 {
            return Err(format!(
                "overlapping CoreML output row stride {s} (< 6) in {strides:?}"
            ));
        }
        s
    };
    let required_floats = (rows - 1)
        .checked_mul(row_stride)
        .and_then(|offset| offset.checked_add(6))
        .ok_or_else(|| format!("CoreML output backing size overflow for strides {strides:?}"))?;
    Ok(CoreMlOutputLayout {
        rows,
        row_stride,
        required_floats,
    })
}

/// Copy `[1, rows, 6]` float32 rows from a raw byte buffer according to a
/// validated [`CoreMlOutputLayout`], handling both contiguous and row-padded
/// Apple Silicon IOSurface-backed buffers without forming `&[u8]` over
/// uninitialized inter-row padding.
///
/// # Safety
///
/// The caller must guarantee that for every `row in 0..layout.rows`, the 24
/// bytes at `row * layout.row_stride * 4 .. row * layout.row_stride * 4 + 24`
/// within `bytes` are initialized (when `bytes.len() >= layout.required_floats * 4`).
#[cfg(any(all(feature = "ort", target_os = "macos"), test))]
pub(crate) unsafe fn copy_coreml_output_bytes(
    bytes: &[std::mem::MaybeUninit<u8>],
    layout: CoreMlOutputLayout,
) -> Result<Vec<f32>, String> {
    if layout.rows == 0 {
        return Ok(Vec::new());
    }
    let required_bytes = layout
        .required_floats
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "CoreML output byte size overflow".to_string())?;
    if bytes.len() < required_bytes {
        return Err(format!(
            "CoreML output buffer too small: got {} bytes, need at least {required_bytes} bytes",
            bytes.len()
        ));
    }
    let expected_floats = layout.rows * 6;
    let mut out = vec![0.0f32; expected_floats];
    let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
    let src_ptr = bytes.as_ptr().cast::<u8>();
    let dst_ptr = dst_bytes.as_mut_ptr();
    if layout.row_stride == 6 {
        // SAFETY: `bytes.len() >= expected_floats * 4`, all logical bytes are
        // initialized per caller contract, and `out` is freshly allocated
        // (disjoint from `bytes`).
        unsafe {
            std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, expected_floats * 4);
        }
    } else {
        let src_row_bytes = layout.row_stride * std::mem::size_of::<f32>();
        let dst_row_bytes = 6 * std::mem::size_of::<f32>();
        for row in 0..layout.rows {
            let src_off = row * src_row_bytes;
            let dst_off = row * dst_row_bytes;
            // SAFETY: `src_off + dst_row_bytes <= required_bytes <= bytes.len()`,
            // active row bytes are initialized per caller contract, and `out` is
            // disjoint from `bytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(src_off),
                    dst_ptr.add(dst_off),
                    dst_row_bytes,
                );
            }
        }
    }
    Ok(out)
}

/// Return an actionable error when `path` points to an uncompiled CoreML
/// `.mlpackage` bundle rather than a compiled `.mlmodelc` directory.
#[cfg(any(feature = "ort", test))]
pub(crate) fn uncompiled_coreml_package_error(path: &Path) -> Option<String> {
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mlpackage"))
    {
        return None;
    }
    let out_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let compiled = path.with_extension("mlmodelc");
    Some(format!(
        "uncompiled CoreML package '{}' is not directly loadable; compile it to '{}' first with: xcrun coremlcompiler compile '{}' '{}'",
        path.display(),
        compiled.display(),
        path.display(),
        out_dir.display(),
    ))
}

/// Read class labels from a sidecar `.labels` file (one name per line).
///
/// If the file doesn't exist, returns an empty vec. Labels are used
/// for log messages and tracker class ID resolution.
pub fn read_labels_file(path: impl AsRef<Path>) -> Vec<String> {
    match std::fs::read_to_string(path.as_ref()) {
        Ok(contents) => contents
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect(),
        Err(_) => {
            log::debug!(
                "No labels file at {}, using defaults",
                path.as_ref().display()
            );
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "ort")]
    #[test]
    fn output_requires_one_batch_of_six_value_rows() {
        assert_eq!(super::detection_count(&[1, 0, 6]).unwrap(), 0);
        assert_eq!(super::detection_count(&[1, 7, 6]).unwrap(), 7);
        for shape in [
            &[][..],
            &[1, -1, 6],
            &[2, 5, 6],
            &[1, 6, 5],
            &[5, 6],
            &[1, i64::MAX, 6],
        ] {
            assert!(super::detection_count(shape).is_err());
        }
    }
    use super::*;

    /// Build a synthetic [1, N, 6] flat tensor with the given detections.
    /// Each detection is [x1, y1, x2, y2, confidence, class_id].
    fn make_tensor(rows: &[[f32; 6]]) -> Vec<f32> {
        rows.iter().flat_map(|r| r.iter().copied()).collect()
    }

    // Common test parameters: 640x640 model input, 1920x1080 source frame.
    const FRAME_W: u32 = 1920;
    const FRAME_H: u32 = 1080;
    const MODEL_SIZE: f32 = 640.0;

    fn scale() -> f32 {
        (MODEL_SIZE / FRAME_W as f32).min(MODEL_SIZE / FRAME_H as f32)
    }
    fn pad_x() -> f32 {
        (MODEL_SIZE - (FRAME_W as f32 * scale()).round()) / 2.0
    }
    fn pad_y() -> f32 {
        (MODEL_SIZE - (FRAME_H as f32 * scale()).round()) / 2.0
    }

    fn run_postprocess(rows: &[[f32; 6]], camera: CameraIndex) -> Vec<Detection> {
        let data = make_tensor(rows);
        postprocess(
            &data,
            rows.len(),
            camera,
            0.10,
            scale(),
            pad_x(),
            pad_y(),
            FRAME_W,
            FRAME_H,
        )
    }

    #[test]
    fn postprocess_maps_valid_rows_thresholds_and_bounds() {
        // Empty input and truncated buffer guard.
        assert!(run_postprocess(&[], 0).is_empty());
        assert!(
            postprocess(
                &[1.0, 2.0, 3.0],
                1,
                0,
                0.10,
                scale(),
                pad_x(),
                pad_y(),
                FRAME_W,
                FRAME_H,
            )
            .is_empty()
        );

        // Multiple classes, threshold boundary (0.05 filtered, 0.10 kept), camera propagation.
        let dets = run_postprocess(
            &[
                [300.0, 300.0, 340.0, 340.0, 0.05, 0.0],
                [100.0, 200.0, 120.0, 220.0, 0.10, 0.0],
                [400.0, 300.0, 500.0, 400.0, 0.70, 5.0],
            ],
            1,
        );
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].camera, 1);
        assert_eq!(dets[0].class_id, 0);
        assert!((dets[0].confidence - 0.10).abs() < 1e-6);
        assert_eq!(dets[1].camera, 1);
        assert_eq!(dets[1].class_id, 5);
        assert!(dets[1].width > 0.0 && dets[1].height > 0.0);

        // Frame center un-letterboxes to (0.5, 0.5).
        let cx = pad_x() + (FRAME_W as f32 * scale()) / 2.0;
        let cy = pad_y() + (FRAME_H as f32 * scale()) / 2.0;
        let centered = run_postprocess(
            &[[cx - 10.0, cy - 10.0, cx + 10.0, cy + 10.0, 0.90, 0.0]],
            0,
        );
        assert_eq!(centered.len(), 1);
        assert_eq!(centered[0].camera, 0);
        assert!((centered[0].center_x - 0.5).abs() < 0.02);
        assert!((centered[0].center_y - 0.5).abs() < 0.02);
    }

    #[test]
    fn postprocess_rejects_malformed_and_out_of_bounds_rows() {
        let cases: &[(&str, [f32; 6])] = &[
            ("out of bounds", [-500.0, -500.0, -400.0, -400.0, 0.90, 0.0]),
            // B-28 regression: NaN confidence must not pass `< threshold`.
            (
                "NaN confidence",
                [300.0, 300.0, 340.0, 340.0, f32::NAN, 0.0],
            ),
            (
                "infinite confidence",
                [300.0, 300.0, 340.0, 340.0, f32::INFINITY, 0.0],
            ),
            ("NaN x1", [f32::NAN, 300.0, 340.0, 340.0, 0.80, 0.0]),
            ("NaN y1", [300.0, f32::NAN, 340.0, 340.0, 0.80, 0.0]),
            ("NaN x2", [300.0, 300.0, f32::NAN, 340.0, 0.80, 0.0]),
            ("NaN y2", [300.0, 300.0, 340.0, f32::NAN, 0.80, 0.0]),
            ("NaN class_id", [300.0, 300.0, 340.0, 340.0, 0.80, f32::NAN]),
            (
                "negative class_id",
                [300.0, 300.0, 340.0, 340.0, 0.80, -1.0],
            ),
            (
                "u16-saturating class_id",
                [300.0, 300.0, 340.0, 340.0, 0.80, 1e9],
            ),
        ];
        for &(label, row) in cases {
            let dets = run_postprocess(&[row], 0);
            assert!(dets.is_empty(), "{label} must be filtered, got {dets:?}");
        }

        // Row counts whose `n * 6` overflows `usize` must return empty instead of panicking.
        for huge_n in [usize::MAX, usize::MAX / 6 + 1] {
            assert!(
                postprocess(
                    &[0.0; 6],
                    huge_n,
                    0,
                    0.10,
                    scale(),
                    pad_x(),
                    pad_y(),
                    FRAME_W,
                    FRAME_H,
                )
                .is_empty()
            );
        }
    }

    #[test]
    fn uncompiled_coreml_package_error_guides_compilation() {
        let nested = uncompiled_coreml_package_error(Path::new("models/ball_v0_960.mlpackage"))
            .expect(".mlpackage must produce guidance");
        assert!(nested.contains("ball_v0_960.mlmodelc"), "{nested}");
        assert!(
            nested.contains("xcrun coremlcompiler compile 'models/ball_v0_960.mlpackage' 'models'"),
            "{nested}"
        );

        let local = uncompiled_coreml_package_error(Path::new("yolo.MLPACKAGE/"))
            .expect("case-insensitive trailing-slash .mlpackage must produce guidance");
        assert!(local.contains("yolo.mlmodelc"), "{local}");
        assert!(local.contains("xcrun coremlcompiler compile"), "{local}");
        assert!(local.contains("'.'"), "{local}");

        for ok in ["ball.mlmodelc", "yolo.onnx", "ncnn_model_dir"] {
            assert!(
                uncompiled_coreml_package_error(Path::new(ok)).is_none(),
                "unexpected error for {ok}"
            );
        }
    }

    #[test]
    fn coreml_output_layout_accepts_contiguous_and_row_padded_buffers() {
        let empty = validate_coreml_output_layout(&[1, 0, 6], &[0, 6, 1], 0).unwrap();
        assert_eq!(empty.rows, 0);
        assert!(
            unsafe { copy_coreml_output_bytes(&[], empty) }
                .unwrap()
                .is_empty()
        );

        let single = validate_coreml_output_layout(&[1, 1, 6], &[6, 0, 1], 6).unwrap();
        assert_eq!(single.rows, 1);
        assert_eq!(single.row_stride, 6);
        assert_eq!(single.required_floats, 6);
        let one_row = [1.0f32, 2.0, 3.0, 4.0, 0.9, 0.0];
        let one_row_uninit: Vec<std::mem::MaybeUninit<u8>> = bytemuck::cast_slice(&one_row)
            .iter()
            .copied()
            .map(std::mem::MaybeUninit::new)
            .collect();
        assert_eq!(
            unsafe { copy_coreml_output_bytes(&one_row_uninit, single) }.unwrap(),
            one_row
        );

        // Row-padded layout (e.g. 64-byte IOSurface alignment: stride 16 floats per row)
        // with genuinely uninitialized padding bytes between rows.
        let padded = validate_coreml_output_layout(&[1, 2, 6], &[32, 16, 1], 12).unwrap();
        assert_eq!(padded.rows, 2);
        assert_eq!(padded.row_stride, 16);
        assert_eq!(padded.required_floats, 22);
        let mut backing = vec![std::mem::MaybeUninit::<u8>::uninit(); 32 * 4];
        let write_row =
            |dst: &mut [std::mem::MaybeUninit<u8>], start_float: usize, vals: &[f32; 6]| {
                let src: &[u8] = bytemuck::cast_slice(vals);
                for (slot, &b) in dst[start_float * 4..start_float * 4 + 24]
                    .iter_mut()
                    .zip(src)
                {
                    slot.write(b);
                }
            };
        write_row(&mut backing, 0, &[10.0, 20.0, 30.0, 40.0, 0.8, 0.0]);
        write_row(&mut backing, 16, &[50.0, 60.0, 70.0, 80.0, 0.7, 1.0]);
        let extracted = unsafe { copy_coreml_output_bytes(&backing, padded) }.unwrap();
        assert_eq!(
            extracted,
            vec![
                10.0, 20.0, 30.0, 40.0, 0.8, 0.0, 50.0, 60.0, 70.0, 80.0, 0.7, 1.0
            ]
        );

        // Short buffer rejected cleanly.
        assert!(unsafe { copy_coreml_output_bytes(&backing[..21 * 4], padded) }.is_err());
    }

    #[test]
    fn coreml_output_layout_rejects_incompatible_shapes_counts_and_strides() {
        // Non-end2end YOLO shape like [1, 84, 8400] must be rejected.
        assert!(
            validate_coreml_output_layout(&[1, 84, 8400], &[705_600, 8400, 1], 705_600).is_err()
        );
        assert!(validate_coreml_output_layout(&[2, 5, 6], &[30, 6, 1], 60).is_err());
        assert!(validate_coreml_output_layout(&[1, -1, 6], &[0, 6, 1], 0).is_err());
        assert!(validate_coreml_output_layout(&[1, 5, 6], &[30, 6, 1], 24).is_err());
        assert!(validate_coreml_output_layout(&[1, 5, 6], &[30, 6, 1], -1).is_err());
        assert!(validate_coreml_output_layout(&[1, 5, 6], &[6, 1], 30).is_err());
        assert!(validate_coreml_output_layout(&[1, 5, 6], &[30, 6, 2], 30).is_err());
        assert!(validate_coreml_output_layout(&[1, 5, 6], &[30, 4, 1], 30).is_err());
        assert!(validate_coreml_output_layout(&[1, 5, 6], &[30, -6, 1], 30).is_err());
    }
}
