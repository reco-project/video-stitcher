//! Isolated NCNN CPU runtime implementing [`InferenceSession`] and [`NcnnYoloDetector`].
//!
//! Kept behind `--features ncnn` with zero `ort` or `wgpu` dependencies.
//! [`NcnnYoloDetector`] composes [`CpuPreprocessor`], [`NcnnSession`], and
//! [`YoloRawNmsDecoder`] so color conversion, letterboxing, and class-aware NMS
//! stay shared with every other backend.

use std::ffi::{CString, c_char, c_void};
use std::path::Path;

use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
use reco_core::detect::inference::{
    DType, InferenceSession, OwnedTensor, OwnedTensorData, SessionInfo, SessionOutputs, TensorSpec,
    TensorView,
};
use reco_core::geometry::CameraIndex;

use crate::decode::YoloRawNmsConfig;
use crate::detectors::generic::{DetectorHead, SessionDetector};

unsafe extern "C" {
    fn ncnn_net_create() -> *mut c_void;
    fn ncnn_net_destroy(net: *mut c_void);
    fn ncnn_net_get_option(net: *mut c_void) -> *mut c_void;
    fn ncnn_net_load_param(net: *mut c_void, path: *const c_char) -> i32;
    fn ncnn_net_load_model(net: *mut c_void, path: *const c_char) -> i32;
    fn ncnn_option_set_num_threads(opt: *mut c_void, num_threads: i32);
    fn ncnn_option_set_use_vulkan_compute(opt: *mut c_void, use_vulkan: i32);

    fn ncnn_extractor_create(net: *mut c_void) -> *mut c_void;
    fn ncnn_extractor_destroy(ex: *mut c_void);
    fn ncnn_extractor_input(ex: *mut c_void, name: *const c_char, mat: *const c_void) -> i32;
    fn ncnn_extractor_extract(ex: *mut c_void, name: *const c_char, mat: *mut *mut c_void) -> i32;

    fn ncnn_mat_create_1d(w: i32, allocator: *mut c_void) -> *mut c_void;
    fn ncnn_mat_create_2d(w: i32, h: i32, allocator: *mut c_void) -> *mut c_void;
    fn ncnn_mat_create_3d(w: i32, h: i32, c: i32, allocator: *mut c_void) -> *mut c_void;
    fn ncnn_mat_destroy(mat: *mut c_void);
    fn ncnn_mat_get_dims(mat: *const c_void) -> i32;
    fn ncnn_mat_get_w(mat: *const c_void) -> i32;
    fn ncnn_mat_get_h(mat: *const c_void) -> i32;
    fn ncnn_mat_get_c(mat: *const c_void) -> i32;
    fn ncnn_mat_get_elemsize(mat: *const c_void) -> usize;
    fn ncnn_mat_get_elempack(mat: *const c_void) -> i32;
    fn ncnn_mat_get_data(mat: *const c_void) -> *const f32;
    fn ncnn_mat_get_channel_data(mat: *const c_void, c: i32) -> *mut c_void;
}

// Handles own the C API objects, including an extracted Mat on an error return.
struct Mat(*mut c_void);

impl Mat {
    fn require_data(&self) -> Result<(), DetectorError> {
        if self.0.is_null() || unsafe { ncnn_mat_get_data(self.0) }.is_null() {
            return Err(failed("NCNN returned an empty tensor"));
        }
        Ok(())
    }
}

impl Drop for Mat {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ncnn_mat_destroy(self.0) };
        }
    }
}

struct Extractor(*mut c_void);

impl Drop for Extractor {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ncnn_extractor_destroy(self.0) };
        }
    }
}

fn failed(message: impl Into<String>) -> DetectorError {
    DetectorError::InferenceFailed(message.into())
}

fn dim_to_i32(dim: usize, label: &str) -> Result<i32, DetectorError> {
    if dim == 0 {
        return Err(failed(format!("NCNN {label} dimension must be positive")));
    }
    i32::try_from(dim).map_err(|_| {
        failed(format!(
            "NCNN {label} dimension {dim} exceeds C integer indexing"
        ))
    })
}

fn tensor_view_to_ncnn_mat(view: TensorView<'_>) -> Result<Mat, DetectorError> {
    let data = view.data().as_f32().ok_or_else(|| {
        failed(format!(
            "NCNN session only accepts F32 inputs, got {:?}",
            view.dtype()
        ))
    })?;
    match view.shape() {
        &[w] => {
            let wi = dim_to_i32(w, "width")?;
            let mat = Mat(unsafe { ncnn_mat_create_1d(wi, std::ptr::null_mut()) });
            mat.require_data()?;
            let dst = unsafe { ncnn_mat_get_data(mat.0) }.cast_mut();
            // SAFETY: `ncnn_mat_create_1d(wi)` allocates `w` contiguous `f32` elements.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, w) };
            Ok(mat)
        }
        &[h, w] => {
            let wi = dim_to_i32(w, "width")?;
            let hi = dim_to_i32(h, "height")?;
            let mat = Mat(unsafe { ncnn_mat_create_2d(wi, hi, std::ptr::null_mut()) });
            mat.require_data()?;
            let dst = unsafe { ncnn_mat_get_data(mat.0) }.cast_mut();
            // SAFETY: `ncnn_mat_create_2d(wi, hi)` allocates `w * h` contiguous `f32` elements.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, w * h) };
            Ok(mat)
        }
        &[c, h, w] | &[1, c, h, w] => {
            let wi = dim_to_i32(w, "width")?;
            let hi = dim_to_i32(h, "height")?;
            let ci = dim_to_i32(c, "channels")?;
            let plane = w
                .checked_mul(h)
                .ok_or_else(|| failed("NCNN input plane size overflow"))?;
            let mat = Mat(unsafe { ncnn_mat_create_3d(wi, hi, ci, std::ptr::null_mut()) });
            mat.require_data()?;
            // Copy channel-by-channel via `ncnn_mat_get_channel_data` so NCNN's
            // 16-byte `cstep` channel alignment is respected for arbitrary (w, h).
            for ch in 0..c {
                let dst = unsafe { ncnn_mat_get_channel_data(mat.0, ch as i32) }.cast::<f32>();
                if dst.is_null() {
                    return Err(failed("NCNN input channel pointer was null"));
                }
                // SAFETY: Each NCNN channel plane holds at least `plane` f32 elements
                // and `data.len() == c * plane` (validated by `TensorView`).
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr().add(ch * plane), dst, plane);
                }
            }
            Ok(mat)
        }
        other => Err(failed(format!(
            "NCNN supports 1D, 2D, 3D, or batch-1 4D F32 tensors, got {other:?}"
        ))),
    }
}

fn extract_ncnn_mat(output: &Mat) -> Result<OwnedTensor, DetectorError> {
    output.require_data()?;
    let dims = unsafe { ncnn_mat_get_dims(output.0) };
    let elemsize = unsafe { ncnn_mat_get_elemsize(output.0) };
    let elempack = unsafe { ncnn_mat_get_elempack(output.0) };
    if elemsize != size_of::<f32>() || elempack != 1 {
        return Err(failed(
            "NCNN output must be an unpacked float32 tensor (elemsize=4, elempack=1)",
        ));
    }
    match dims {
        1 => {
            let w = usize::try_from(unsafe { ncnn_mat_get_w(output.0) })
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| failed("NCNN 1D output has non-positive width"))?;
            let data = unsafe { std::slice::from_raw_parts(ncnn_mat_get_data(output.0), w) };
            OwnedTensor::new(vec![w], OwnedTensorData::F32(data.to_vec()))
        }
        2 => {
            let w = usize::try_from(unsafe { ncnn_mat_get_w(output.0) })
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| failed("NCNN 2D output has non-positive width"))?;
            let h = usize::try_from(unsafe { ncnn_mat_get_h(output.0) })
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| failed("NCNN 2D output has non-positive height"))?;
            let len = w
                .checked_mul(h)
                .filter(|&len| len <= isize::MAX as usize / size_of::<f32>())
                .ok_or_else(|| failed("NCNN 2D output size overflow"))?;
            // NCNN owns a contiguous, unpacked 2D Mat for this validated layout.
            let data = unsafe { std::slice::from_raw_parts(ncnn_mat_get_data(output.0), len) };
            OwnedTensor::new(vec![h, w], OwnedTensorData::F32(data.to_vec()))
        }
        3 => {
            let w = usize::try_from(unsafe { ncnn_mat_get_w(output.0) })
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| failed("NCNN 3D output has non-positive width"))?;
            let h = usize::try_from(unsafe { ncnn_mat_get_h(output.0) })
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| failed("NCNN 3D output has non-positive height"))?;
            let c = usize::try_from(unsafe { ncnn_mat_get_c(output.0) })
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| failed("NCNN 3D output has non-positive channels"))?;
            let plane = w
                .checked_mul(h)
                .ok_or_else(|| failed("NCNN 3D output plane overflow"))?;
            let total = plane
                .checked_mul(c)
                .filter(|&len| len <= isize::MAX as usize / size_of::<f32>())
                .ok_or_else(|| failed("NCNN 3D output size overflow"))?;
            let mut out = Vec::with_capacity(total);
            for ch in 0..c {
                let ptr = unsafe { ncnn_mat_get_channel_data(output.0, ch as i32) }.cast::<f32>();
                if ptr.is_null() {
                    return Err(failed("NCNN 3D output channel pointer was null"));
                }
                let slice = unsafe { std::slice::from_raw_parts(ptr, plane) };
                out.extend_from_slice(slice);
            }
            OwnedTensor::new(vec![c, h, w], OwnedTensorData::F32(out))
        }
        other => Err(failed(format!(
            "NCNN output rank {other} unsupported (expected 1, 2, or 3)"
        ))),
    }
}

/// Portable NCNN CPU session implementing [`InferenceSession`].
pub struct NcnnSession {
    net: *mut c_void,
    info: SessionInfo,
    output_names: Vec<CString>,
    output_storage: Vec<(String, OwnedTensor)>,
}

// SAFETY: The owned `ncnn_net_t` and output buffers are accessed exclusively via `&mut self`.
unsafe impl Send for NcnnSession {}

impl NcnnSession {
    /// Load `model.ncnn.param` and `model.ncnn.bin` from `model_dir` with declared I/O specs.
    pub fn load(
        model_dir: impl AsRef<Path>,
        inputs: Vec<TensorSpec>,
        outputs: Vec<TensorSpec>,
        num_threads: i32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if inputs.is_empty() || outputs.is_empty() {
            return Err("NCNN session requires at least one declared input and output".into());
        }
        if num_threads <= 0 {
            return Err("NCNN num_threads must be positive".into());
        }
        let param_path = model_dir.as_ref().join("model.ncnn.param");
        let bin_path = model_dir.as_ref().join("model.ncnn.bin");
        for path in [&param_path, &bin_path] {
            if !path.is_file() {
                return Err(format!("NCNN model file not found: {}", path.display()).into());
            }
        }
        let param_cstr = CString::new(param_path.to_str().ok_or("invalid NCNN model path")?)?;
        let bin_cstr = CString::new(bin_path.to_str().ok_or("invalid NCNN model path")?)?;
        let output_names: Vec<CString> = outputs
            .iter()
            .map(|o| CString::new(o.name.as_str()))
            .collect::<Result<_, _>>()?;

        let net = unsafe { ncnn_net_create() };
        if net.is_null() {
            return Err("failed to create NCNN net".into());
        }
        let session = Self {
            net,
            info: SessionInfo {
                runtime: "ncnn",
                device: "NCNN (CPU)".into(),
                inputs,
                outputs,
            },
            output_names,
            output_storage: Vec::new(),
        };
        unsafe {
            let opt = ncnn_net_get_option(session.net);
            ncnn_option_set_num_threads(opt, num_threads);
            ncnn_option_set_use_vulkan_compute(opt, 0);
            let ret = ncnn_net_load_param(session.net, param_cstr.as_ptr());
            if ret != 0 {
                return Err(format!("Failed to load NCNN param: error {ret}").into());
            }
            let ret = ncnn_net_load_model(session.net, bin_cstr.as_ptr());
            if ret != 0 {
                return Err(format!("Failed to load NCNN model: error {ret}").into());
            }
        }
        Ok(session)
    }
}

fn validate_ncnn_inputs(
    expected: &[TensorSpec],
    provided: &[(&str, TensorView<'_>)],
) -> Result<(), DetectorError> {
    for i in 0..provided.len() {
        if provided[i + 1..].iter().any(|(n, _)| *n == provided[i].0) {
            return Err(failed(format!(
                "duplicate NCNN input name '{}'",
                provided[i].0
            )));
        }
    }
    if provided.len() != expected.len() {
        return Err(failed(format!(
            "NCNN expected {} input(s), got {}",
            expected.len(),
            provided.len()
        )));
    }
    for spec in expected {
        let Some((_, view)) = provided.iter().find(|(n, _)| *n == spec.name) else {
            return Err(failed(format!(
                "missing required NCNN input '{}'",
                spec.name
            )));
        };
        if view.dtype() != spec.dtype {
            return Err(failed(format!(
                "NCNN input '{}' expects dtype {:?}, got {:?}",
                spec.name,
                spec.dtype,
                view.dtype()
            )));
        }
        if view.shape().len() != spec.shape.len() {
            return Err(failed(format!(
                "NCNN input '{}' expects rank {}, got {:?}",
                spec.name,
                spec.shape.len(),
                view.shape()
            )));
        }
        for (axis, (&want, &got)) in spec.shape.iter().zip(view.shape().iter()).enumerate() {
            if want == -1 {
                continue;
            }
            if want <= 0 || got as i64 != want {
                return Err(failed(format!(
                    "NCNN input '{}' axis {axis} expects {want}, got {got}",
                    spec.name
                )));
            }
        }
    }
    Ok(())
}

impl InferenceSession for NcnnSession {
    fn info(&self) -> &SessionInfo {
        &self.info
    }

    fn run<'a>(
        &'a mut self,
        inputs: &[(&str, TensorView<'_>)],
    ) -> Result<SessionOutputs<'a>, DetectorError> {
        reco_core::profile_scope!("ncnn_session_run");
        validate_ncnn_inputs(&self.info.inputs, inputs)?;
        let ex = Extractor(unsafe { ncnn_extractor_create(self.net) });
        if ex.0.is_null() {
            return Err(failed("failed to create NCNN extractor"));
        }
        for &(name, view) in inputs {
            let cname = CString::new(name)
                .map_err(|_| failed(format!("invalid NCNN input name '{name}'")))?;
            let mat = tensor_view_to_ncnn_mat(view)?;
            let ret = unsafe { ncnn_extractor_input(ex.0, cname.as_ptr(), mat.0) };
            if ret != 0 {
                return Err(failed(format!(
                    "NCNN input '{name}' failed with code {ret}"
                )));
            }
        }

        self.output_storage.clear();
        for (spec, cname) in self.info.outputs.iter().zip(self.output_names.iter()) {
            let mut output = Mat(std::ptr::null_mut());
            let ret = unsafe { ncnn_extractor_extract(ex.0, cname.as_ptr(), &mut output.0) };
            if ret != 0 {
                return Err(failed(format!(
                    "NCNN extract '{}' failed with code {ret}",
                    spec.name
                )));
            }
            let owned = extract_ncnn_mat(&output)?;
            self.output_storage.push((spec.name.clone(), owned));
        }

        let views = self
            .output_storage
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.as_view()))
            .collect();
        SessionOutputs::new(views)
    }
}

impl Drop for NcnnSession {
    fn drop(&mut self) {
        if !self.net.is_null() {
            unsafe { ncnn_net_destroy(self.net) };
        }
    }
}

/// CPU YOLO detector backed by [`NcnnSession`] and [`SessionDetector`].
pub struct NcnnYoloDetector {
    inner: SessionDetector,
}

impl NcnnYoloDetector {
    /// Load `model.ncnn.param` and `model.ncnn.bin` from an Ultralytics export.
    ///
    /// Expects RGB input blob `in0` of shape `[1, 3, input_size, input_size]` and
    /// float32 output blob `out0` with shape `[4 + classes, proposals]`.
    pub fn new(
        model_dir: impl AsRef<Path>,
        input_size: u32,
        confidence_threshold: f32,
        labels: Vec<String>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if input_size == 0
            || input_size
                .checked_mul(input_size)
                .and_then(|n| n.checked_mul(3))
                .is_none_or(|n| n > i32::MAX as u32)
        {
            return Err("NCNN input tensor dimensions exceed C integer indexing".into());
        }
        if !confidence_threshold.is_finite() || !(0.0..=1.0).contains(&confidence_threshold) {
            return Err("NCNN confidence threshold must be finite and in [0, 1]".into());
        }
        let session = NcnnSession::load(
            model_dir,
            vec![TensorSpec {
                name: "in0".into(),
                dtype: DType::F32,
                shape: vec![1, 3, i64::from(input_size), i64::from(input_size)],
            }],
            vec![TensorSpec {
                name: "out0".into(),
                dtype: DType::F32,
                shape: vec![-1, -1],
            }],
            4,
        )?;
        let head = DetectorHead::YoloRawNms(YoloRawNmsConfig::ultralytics_v8(confidence_threshold));
        let mut inner = SessionDetector::new(Box::new(session), head, labels)?;
        inner.warmup()?;
        Ok(Self { inner })
    }
}

impl Detector for NcnnYoloDetector {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn execution_provider(&self) -> &str {
        self.inner.execution_provider()
    }

    fn detect(
        &mut self,
        camera: CameraIndex,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        reco_core::profile_scope!("ncnn_yolo_detect");
        self.inner.detect(camera, frame)
    }

    fn class_names(&self) -> Option<&[String]> {
        self.inner.class_names()
    }
}

#[cfg(test)]
mod tests;
