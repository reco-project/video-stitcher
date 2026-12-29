//! Detection backend implementations.
//!
//! Each submodule implements a specific backend (CPU ORT, GPU ORT,
//! Metal, native TensorRT). Shared postprocessing logic lives here.

#[cfg(feature = "ort")]
pub(crate) mod cpu;
pub(crate) mod generic;
#[cfg(all(
    feature = "gpu",
    any(feature = "coreml", feature = "ort"),
    target_os = "macos"
))]
pub(crate) mod metal;
#[cfg(any(
    feature = "ort",
    all(feature = "coreml", any(target_os = "macos", target_os = "ios")),
    test
))]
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

#[cfg(any(
    feature = "ort",
    feature = "tensorrt-native",
    all(feature = "gpu", feature = "coreml", target_os = "macos"),
    test
))]
use reco_core::detect::detector::Detection;
#[cfg(any(
    feature = "ort",
    feature = "tensorrt-native",
    all(feature = "gpu", feature = "coreml", target_os = "macos"),
    test
))]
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

#[cfg(any(
    feature = "ort",
    all(feature = "gpu", feature = "coreml", target_os = "macos")
))]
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

/// Validated N-dimensional CoreML `MLMultiArray` tensor layout (shape + strides).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CoreMlTensorLayout {
    pub(crate) shape: Vec<usize>,
    /// Element strides for each dimension (not byte strides).
    pub(crate) strides: Vec<usize>,
    /// Total logical element count (`product(shape)`).
    pub(crate) logical_elements: usize,
    /// Minimum backing buffer length in elements required to cover every valid index.
    pub(crate) required_elements: usize,
    /// Whether the buffer is tightly packed row-major (allows a single bulk `memcpy`).
    pub(crate) contiguous: bool,
}

/// Validate an arbitrary-rank CoreML `MLMultiArray`'s shape, logical element count,
/// and strides before copying elements out of its backing byte buffer.
pub(crate) fn validate_coreml_tensor_layout(
    shape: &[i64],
    strides: &[i64],
    count: i64,
) -> Result<CoreMlTensorLayout, String> {
    if shape.len() != strides.len() {
        return Err(format!(
            "CoreML shape rank {} does not match strides rank {}",
            shape.len(),
            strides.len()
        ));
    }
    let mut dims = Vec::with_capacity(shape.len());
    let mut logical_elements = 1usize;
    for &d in shape {
        let dim =
            usize::try_from(d).map_err(|_| format!("invalid CoreML dimension in {shape:?}"))?;
        logical_elements = logical_elements
            .checked_mul(dim)
            .ok_or_else(|| format!("CoreML element count overflow for {shape:?}"))?;
        dims.push(dim);
    }
    let count_usize =
        usize::try_from(count).map_err(|_| format!("negative CoreML element count {count}"))?;
    if count_usize != logical_elements {
        return Err(format!(
            "CoreML count {count} does not match shape {shape:?} (expected {logical_elements})"
        ));
    }
    if logical_elements == 0 {
        return Ok(CoreMlTensorLayout {
            shape: dims,
            strides: vec![0; strides.len()],
            logical_elements: 0,
            required_elements: 0,
            contiguous: true,
        });
    }

    let mut stride_usizes = Vec::with_capacity(strides.len());
    let mut expected_contig_stride = 1usize;
    let mut contiguous = true;
    let mut active_axes: Vec<(usize, usize)> = Vec::new();
    let mut max_offset = 0usize;
    for (&dim, &s_i64) in dims.iter().zip(strides.iter()).rev() {
        let stride = if dim <= 1 {
            0
        } else {
            let s = usize::try_from(s_i64)
                .map_err(|_| format!("invalid CoreML stride in {strides:?}"))?;
            if s == 0 {
                return Err(format!(
                    "zero CoreML stride on non-singleton axis in {strides:?} for shape {shape:?}"
                ));
            }
            if s != expected_contig_stride {
                contiguous = false;
            }
            let span = (dim - 1)
                .checked_mul(s)
                .ok_or_else(|| format!("CoreML stride span overflow in {strides:?}"))?;
            max_offset = max_offset
                .checked_add(span)
                .ok_or_else(|| format!("CoreML backing offset overflow in {strides:?}"))?;
            active_axes.push((s, dim));
            s
        };
        expected_contig_stride = expected_contig_stride
            .checked_mul(dim)
            .ok_or_else(|| format!("CoreML contiguous stride overflow for {shape:?}"))?;
        stride_usizes.push(stride);
    }
    stride_usizes.reverse();

    // Sort non-singleton axes by ascending stride and verify each axis's stride
    // strictly exceeds the maximum combined span of all inner axes (exact injectivity).
    active_axes.sort_unstable_by_key(|&(stride, _)| stride);
    let mut covered_max = 0usize;
    for &(stride, dim) in &active_axes {
        if stride <= covered_max {
            return Err(format!(
                "overlapping CoreML stride {stride} (<= {covered_max}) in {strides:?} for shape {shape:?}"
            ));
        }
        let span = (dim - 1)
            .checked_mul(stride)
            .ok_or_else(|| format!("CoreML stride span overflow in {strides:?}"))?;
        covered_max = covered_max
            .checked_add(span)
            .ok_or_else(|| format!("CoreML stride span overflow in {strides:?}"))?;
    }

    let required_elements = max_offset
        .checked_add(1)
        .ok_or_else(|| format!("CoreML backing size overflow for {strides:?}"))?;
    Ok(CoreMlTensorLayout {
        shape: dims,
        strides: stride_usizes,
        logical_elements,
        required_elements,
        contiguous,
    })
}

/// Copy tightly-packed logical elements from a raw CoreML byte buffer into `dst`,
/// handling arbitrary rank and IOSurface row/plane padding without reading
/// uninitialized inter-row padding bytes.
///
/// # Safety
///
/// For every logical coordinate within `layout.shape`, the `elem_size` bytes at its
/// strided offset within `bytes` must be initialized (when `bytes.len() >= layout.required_elements * elem_size`).
#[cfg(any(
    all(feature = "coreml", any(target_os = "macos", target_os = "ios")),
    test
))]
pub(crate) unsafe fn copy_coreml_tensor_bytes_into(
    bytes: &[std::mem::MaybeUninit<u8>],
    layout: &CoreMlTensorLayout,
    elem_size: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    if layout.logical_elements == 0 {
        return Ok(());
    }
    let required_bytes = layout
        .required_elements
        .checked_mul(elem_size)
        .ok_or_else(|| "CoreML output byte size overflow".to_string())?;
    if bytes.len() < required_bytes {
        return Err(format!(
            "CoreML output buffer too small: got {} bytes, need at least {required_bytes} bytes",
            bytes.len()
        ));
    }
    let out_bytes = layout
        .logical_elements
        .checked_mul(elem_size)
        .ok_or_else(|| "CoreML output allocation overflow".to_string())?;
    if dst.len() != out_bytes {
        return Err(format!(
            "CoreML destination buffer length {} != expected {out_bytes}",
            dst.len()
        ));
    }
    let src_ptr = bytes.as_ptr().cast::<u8>();
    let dst_ptr = dst.as_mut_ptr();

    if layout.contiguous {
        // SAFETY: `required_bytes == out_bytes <= bytes.len()`, all logical bytes are
        // initialized per caller contract, and `dst` is disjoint from `bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, out_bytes);
        }
        return Ok(());
    }

    // Find the largest contiguous inner suffix (stride == product of inner dims).
    let rank = layout.shape.len();
    let mut inner_elems = 1usize;
    let mut split = rank;
    while split > 0 {
        let dim = layout.shape[split - 1];
        let stride = layout.strides[split - 1];
        if dim > 1 && stride != inner_elems {
            break;
        }
        inner_elems *= dim;
        split -= 1;
    }
    let chunk_bytes = inner_elems * elem_size;
    let outer_dims = &layout.shape[..split];
    let outer_strides = &layout.strides[..split];
    let outer_total: usize = outer_dims.iter().product();
    let mut coords = vec![0usize; split];
    for chunk_idx in 0..outer_total {
        let mut elem_offset = 0usize;
        for (c, s) in coords.iter().zip(outer_strides.iter()) {
            elem_offset += c * s;
        }
        let src_off = elem_offset * elem_size;
        let dst_off = chunk_idx * chunk_bytes;
        // SAFETY: `elem_offset + inner_elems <= layout.required_elements`, so
        // `src_off + chunk_bytes <= required_bytes <= bytes.len()`, and `dst` is disjoint.
        unsafe {
            std::ptr::copy_nonoverlapping(src_ptr.add(src_off), dst_ptr.add(dst_off), chunk_bytes);
        }
        for axis in (0..split).rev() {
            coords[axis] += 1;
            if coords[axis] < outer_dims[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }
    Ok(())
}

/// Return an actionable error when a CoreML artifact (`.mlpackage` or `.mlmodelc`) is
/// passed to the ONNX Runtime backend instead of the native CoreML backend.
#[cfg(any(feature = "ort", test))]
pub(crate) fn coreml_model_on_ort_error(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_str()?;
    if !ext.eq_ignore_ascii_case("mlpackage") && !ext.eq_ignore_ascii_case("mlmodelc") {
        return None;
    }
    Some(format!(
        "CoreML model '{}' cannot be loaded by ONNX Runtime; use the native CoreML backend (`coreml` feature) on macOS/iOS or export an `.onnx` model",
        path.display()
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
    fn coreml_model_on_ort_error_guides_native_backend() {
        for path in [
            "models/ball_v0_960.mlpackage",
            "yolo.MLPACKAGE/",
            "ball.mlmodelc",
        ] {
            let msg = coreml_model_on_ort_error(Path::new(path))
                .expect("CoreML artifact must produce guidance on ORT");
            assert!(msg.contains("native CoreML"), "{msg}");
        }

        for ok in ["yolo.onnx", "model.engine", "ncnn_model_dir"] {
            assert!(
                coreml_model_on_ort_error(Path::new(ok)).is_none(),
                "unexpected error for {ok}"
            );
        }
    }

    #[test]
    fn coreml_tensor_layout_accepts_contiguous_and_strided_nd_buffers() {
        let empty = validate_coreml_tensor_layout(&[1, 0, 6], &[0, 6, 1], 0).unwrap();
        assert_eq!(empty.logical_elements, 0);
        unsafe { copy_coreml_tensor_bytes_into(&[], &empty, 4, &mut []) }.unwrap();

        let single = validate_coreml_tensor_layout(&[1, 1, 6], &[6, 0, 1], 6).unwrap();
        assert!(single.contiguous);
        let one_row = [1.0f32, 2.0, 3.0, 4.0, 0.9, 0.0];
        let one_row_uninit: Vec<std::mem::MaybeUninit<u8>> = bytemuck::cast_slice(&one_row)
            .iter()
            .copied()
            .map(std::mem::MaybeUninit::new)
            .collect();
        let mut out_single = vec![0.0f32; 6];
        unsafe {
            copy_coreml_tensor_bytes_into(
                &one_row_uninit,
                &single,
                4,
                bytemuck::cast_slice_mut(&mut out_single),
            )
        }
        .unwrap();
        assert_eq!(out_single, one_row);

        // Row-padded 3D layout (e.g. 64-byte IOSurface alignment: stride 16 floats per row)
        // with uninitialized padding bytes between rows.
        let padded = validate_coreml_tensor_layout(&[1, 2, 6], &[32, 16, 1], 12).unwrap();
        assert!(!padded.contiguous);
        assert_eq!(padded.required_elements, 22);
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
        let mut extracted = vec![0.0f32; 12];
        unsafe {
            copy_coreml_tensor_bytes_into(
                &backing,
                &padded,
                4,
                bytemuck::cast_slice_mut(&mut extracted),
            )
        }
        .unwrap();
        assert_eq!(
            extracted,
            vec![
                10.0, 20.0, 30.0, 40.0, 0.8, 0.0, 50.0, 60.0, 70.0, 80.0, 0.7, 1.0
            ]
        );

        // Non-unit innermost stride (e.g., transposed / padded scalar elements) works too.
        let strided_inner = validate_coreml_tensor_layout(&[2, 2], &[8, 2], 4).unwrap();
        let mut buf2 = vec![std::mem::MaybeUninit::<u8>::uninit(); 12 * 4];
        for (off, val) in [(0, 1.0f32), (2, 2.0), (8, 3.0), (10, 4.0)] {
            for (slot, &b) in buf2[off * 4..off * 4 + 4]
                .iter_mut()
                .zip(&val.to_ne_bytes())
            {
                slot.write(b);
            }
        }
        let mut extracted2 = vec![0.0f32; 4];
        unsafe {
            copy_coreml_tensor_bytes_into(
                &buf2,
                &strided_inner,
                4,
                bytemuck::cast_slice_mut(&mut extracted2),
            )
        }
        .unwrap();
        assert_eq!(extracted2, vec![1.0, 2.0, 3.0, 4.0]);

        // Valid transposed layout `[2, 3]` with strides `[1, 2]`: column-major 2x3 matrix.
        let transposed = validate_coreml_tensor_layout(&[2, 3], &[1, 2], 6).unwrap();
        assert!(!transposed.contiguous);
        assert_eq!(transposed.required_elements, 6);
        let col_major = [10.0f32, 40.0, 20.0, 50.0, 30.0, 60.0];
        let col_uninit: Vec<std::mem::MaybeUninit<u8>> = bytemuck::cast_slice(&col_major)
            .iter()
            .copied()
            .map(std::mem::MaybeUninit::new)
            .collect();
        let mut row_major = vec![0.0f32; 6];
        unsafe {
            copy_coreml_tensor_bytes_into(
                &col_uninit,
                &transposed,
                4,
                bytemuck::cast_slice_mut(&mut row_major),
            )
        }
        .unwrap();
        assert_eq!(row_major, vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);

        // Short buffer rejected cleanly.
        assert!(
            unsafe {
                copy_coreml_tensor_bytes_into(
                    &backing[..21 * 4],
                    &padded,
                    4,
                    bytemuck::cast_slice_mut(&mut extracted),
                )
            }
            .is_err()
        );
    }

    #[test]
    fn coreml_tensor_layout_rejects_mismatched_counts_ranks_and_overlapping_strides() {
        assert!(validate_coreml_tensor_layout(&[1, -1, 6], &[0, 6, 1], 0).is_err());
        assert!(validate_coreml_tensor_layout(&[1, 5, 6], &[30, 6, 1], 24).is_err());
        assert!(validate_coreml_tensor_layout(&[1, 5, 6], &[30, 6, 1], -1).is_err());
        assert!(validate_coreml_tensor_layout(&[1, 5, 6], &[6, 1], 30).is_err());
        assert!(validate_coreml_tensor_layout(&[1, 5, 6], &[30, 4, 1], 30).is_err());
        assert!(validate_coreml_tensor_layout(&[1, 5, 6], &[30, -6, 1], 30).is_err());
        // Overlapping equal strides `[2, 2]` on `[2, 2]` collide at index (0, 1) and (1, 0).
        assert!(validate_coreml_tensor_layout(&[2, 2], &[2, 2], 4).is_err());
    }
}
