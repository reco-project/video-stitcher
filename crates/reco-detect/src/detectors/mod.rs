//! Detection backend implementations.
//!
//! Each submodule implements a specific backend (CPU ORT, GPU ORT,
//! Metal, native TensorRT). Shared postprocessing logic lives here.

#[cfg(feature = "ort")]
pub(crate) mod cpu;
#[cfg(all(feature = "ort", target_os = "macos"))]
pub(crate) mod metal;
#[cfg(any(feature = "ort", test))]
pub(crate) mod names;
#[cfg(feature = "ncnn")]
pub(crate) mod ncnn;
#[cfg(all(feature = "ort", any(target_os = "linux", target_os = "windows")))]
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
    let expected_len = n * 6;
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
    {
        return Ok(n);
    }
    Err(reco_core::detect::detector::DetectorError::InferenceFailed(
        format!("expected detector output [1, N, 6], got {shape:?}"),
    ))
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
        for shape in [&[][..], &[1, -1, 6], &[2, 5, 6], &[1, 6, 5], &[5, 6]] {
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
}
