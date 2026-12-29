//! Standalone native CoreML inference session for macOS and iOS.
//!
//! Wraps Apple's CoreML framework via `objc2-core-ml` without depending on
//! ONNX Runtime. Dynamically inspects `MLModelDescription` to discover input
//! and output tensor names, shapes, and data types, compiles `.mlpackage`
//! bundles once into a content-hashed local cache, and implements the portable
//! [`InferenceSession`] trait for single- and multi-tensor models.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use block2::RcBlock;
use hmac_sha256::Hash as Sha256;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{AnyThread, msg_send};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureDescription, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType, MLMultiArrayShapeConstraintType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};

use reco_core::detect::detector::DetectorError;
use reco_core::detect::inference::{
    DType, InferenceSession, OwnedTensor, OwnedTensorData, SessionInfo, SessionOutputs, TensorData,
    TensorSpec, TensorView,
};

/// Compute-unit routing preference for [`CoreMlSession`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CoreMlComputeUnits {
    /// Allow CoreML to schedule across CPU, GPU, and Apple Neural Engine.
    #[default]
    All,
    /// Prefer Apple Neural Engine and CPU (avoiding GPU contention with video rendering).
    CpuAndNeuralEngine,
    /// Run on CPU and GPU only.
    CpuAndGpu,
    /// Restrict execution to CPU only (e.g. tiny temporal heads or deterministic checks).
    CpuOnly,
}

impl CoreMlComputeUnits {
    fn into_ml(self) -> MLComputeUnits {
        match self {
            Self::All => MLComputeUnits::All,
            Self::CpuAndNeuralEngine => MLComputeUnits::CPUAndNeuralEngine,
            Self::CpuAndGpu => MLComputeUnits::CPUAndGPU,
            Self::CpuOnly => MLComputeUnits::CPUOnly,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::All => "CoreML (All)",
            Self::CpuAndNeuralEngine => "CoreML (CPU+ANE)",
            Self::CpuAndGpu => "CoreML (CPU+GPU)",
            Self::CpuOnly => "CoreML (CPU)",
        }
    }
}

/// Configuration options for loading a [`CoreMlSession`].
#[derive(Debug, Clone, Default)]
pub struct CoreMlSessionOptions {
    /// Compute-unit routing preference for this model.
    pub compute_units: CoreMlComputeUnits,
}

/// Standalone native Apple CoreML session implementing [`InferenceSession`].
pub struct CoreMlSession {
    model: Retained<MLModel>,
    info: SessionInfo,
    labels: Vec<String>,
    output_storage: Vec<(String, OwnedTensor)>,
}

// SAFETY: Apple requires serialized access to `MLModel`; `CoreMlSession` owns the
// retained handle exclusively and only invokes predictions via `&mut self` (never `Sync`).
unsafe impl Send for CoreMlSession {}

fn nserror_to_string(e: &Retained<NSError>) -> String {
    e.localizedDescription().to_string()
}

fn coreml_dtype_to_core(ty: MLMultiArrayDataType) -> Result<DType, DetectorError> {
    if ty == MLMultiArrayDataType::Float32 {
        Ok(DType::F32)
    } else if ty == MLMultiArrayDataType::Float16 {
        Ok(DType::F16)
    } else if ty == MLMultiArrayDataType::Int32 {
        Ok(DType::I32)
    } else {
        Err(DetectorError::InferenceFailed(format!(
            "unsupported CoreML MLMultiArrayDataType {ty:?}"
        )))
    }
}

fn core_dtype_to_coreml(dtype: DType) -> Result<MLMultiArrayDataType, DetectorError> {
    match dtype {
        DType::F32 => Ok(MLMultiArrayDataType::Float32),
        DType::F16 => Ok(MLMultiArrayDataType::Float16),
        DType::I32 => Ok(MLMultiArrayDataType::Int32),
        other => Err(DetectorError::InferenceFailed(format!(
            "CoreML MLMultiArray does not natively support {other:?}"
        ))),
    }
}

fn parse_feature_specs(
    dict: &NSDictionary<NSString, MLFeatureDescription>,
) -> Result<Vec<TensorSpec>, DetectorError> {
    let (keys, vals) = dict.to_vecs();
    let mut specs = Vec::with_capacity(keys.len());
    for (k, desc) in keys.into_iter().zip(vals.into_iter()) {
        let name = k.to_string();
        // SAFETY: `desc` is a valid retained `MLFeatureDescription`.
        let constraint = unsafe { desc.multiArrayConstraint() }.ok_or_else(|| {
            DetectorError::InferenceFailed(format!(
                "CoreML feature '{name}' is not an MLMultiArray (only tensor features are supported)"
            ))
        })?;
        // SAFETY: `constraint` is a valid retained `MLMultiArrayConstraint`.
        let ml_dtype = unsafe { constraint.dataType() };
        let dtype = coreml_dtype_to_core(ml_dtype)?;
        // SAFETY: `constraint.shape()` and `shapeConstraint()` return valid retained Objective-C objects.
        let shape_arr = unsafe { constraint.shape() };
        let mut shape: Vec<i64> = (0..shape_arr.count())
            .map(|i| shape_arr.objectAtIndex(i).integerValue() as i64)
            .collect();
        let shape_constraint = unsafe { constraint.shapeConstraint() };
        let constraint_ty = unsafe { shape_constraint.r#type() };
        if constraint_ty == MLMultiArrayShapeConstraintType::Range {
            let ranges = unsafe { shape_constraint.sizeRangeForDimension() };
            for (axis, dim) in shape.iter_mut().enumerate() {
                if axis < ranges.count() {
                    // NSRange.length == 1 denotes a fixed single value; any other span is flexible.
                    let range = unsafe { ranges.objectAtIndex(axis).rangeValue() };
                    if range.length != 1 {
                        *dim = -1;
                    }
                }
            }
        } else if constraint_ty == MLMultiArrayShapeConstraintType::Enumerated {
            let enums = unsafe { shape_constraint.enumeratedShapes() };
            if enums.count() > 1 {
                for (axis, dim) in shape.iter_mut().enumerate() {
                    let first = enums.objectAtIndex(0);
                    if axis >= first.count() {
                        *dim = -1;
                        continue;
                    }
                    let base = first.objectAtIndex(axis).integerValue() as i64;
                    let varies = (1..enums.count()).any(|j| {
                        let cand = enums.objectAtIndex(j);
                        axis >= cand.count()
                            || cand.objectAtIndex(axis).integerValue() as i64 != base
                    });
                    if varies {
                        *dim = -1;
                    }
                }
            }
        }
        specs.push(TensorSpec { name, dtype, shape });
    }
    specs.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(specs)
}

type CoreMlShapeAndStrides = (Retained<NSArray<NSNumber>>, Retained<NSArray<NSNumber>>);

fn row_major_strides_ns(shape: &[usize]) -> Result<CoreMlShapeAndStrides, DetectorError> {
    let mut shape_nums = Vec::with_capacity(shape.len());
    let mut stride_vals = vec![1i64; shape.len()];
    let mut acc = 1i64;
    for (idx, &dim) in shape.iter().enumerate().rev() {
        stride_vals[idx] = acc;
        let dim_i64 = i64::try_from(dim).map_err(|_| {
            DetectorError::InferenceFailed(format!("CoreML dimension {dim} exceeds i64"))
        })?;
        acc = acc.checked_mul(dim_i64).ok_or_else(|| {
            DetectorError::InferenceFailed(format!("CoreML stride overflow for shape {shape:?}"))
        })?;
    }
    for &dim in shape {
        shape_nums.push(NSNumber::new_i64(dim as i64));
    }
    let stride_nums: Vec<Retained<NSNumber>> =
        stride_vals.into_iter().map(NSNumber::new_i64).collect();
    Ok((
        NSArray::from_retained_slice(&shape_nums),
        NSArray::from_retained_slice(&stride_nums),
    ))
}

fn hash_path_recursive(root: &Path) -> std::io::Result<String> {
    fn collect_files(base: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let ft = entry.file_type()?;
            if ft.is_dir() {
                collect_files(base, &path, out)?;
            } else if ft.is_file() {
                let rel = path
                    .strip_prefix(base)
                    .map_err(std::io::Error::other)?
                    .to_path_buf();
                out.push(rel);
            }
        }
        Ok(())
    }

    let mut rels = Vec::new();
    collect_files(root, root, &mut rels)?;
    rels.sort();

    let mut hasher = Sha256::new();
    for rel in rels {
        hasher.update(rel.to_string_lossy().as_bytes());
        hasher.update([0u8]);
        let bytes = std::fs::read(root.join(&rel))?;
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            std::fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

fn resolve_compiled_model_path(path: &Path) -> Result<PathBuf, DetectorError> {
    let is_package = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mlpackage"));
    if !is_package {
        return Ok(path.to_path_buf());
    }

    let hash = hash_path_recursive(path).map_err(|e| {
        DetectorError::InferenceFailed(format!(
            "failed to hash CoreML package '{}': {e}",
            path.display()
        ))
    })?;
    let cache_root = dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("reco")
        .join("coreml-compiled");
    let cached = cache_root.join(format!("{hash}.mlmodelc"));
    if cached.is_dir() {
        log::info!("CoreML: reusing cached compiled model {}", cached.display());
        return Ok(cached);
    }

    std::fs::create_dir_all(&cache_root).map_err(|e| {
        DetectorError::InferenceFailed(format!("failed to create CoreML cache dir: {e}"))
    })?;

    let path_str = path
        .to_str()
        .ok_or_else(|| DetectorError::InferenceFailed("CoreML package path is not UTF-8".into()))?;
    let compiled_tmp = objc2::rc::autoreleasepool(|_| {
        let ns_path = NSString::from_str(path_str);
        let url = NSURL::fileURLWithPath(&ns_path);
        // Synchronous compileModelAtURL has no non-block Rust replacement in objc2-core-ml.
        // SAFETY: `url` is a valid file URL pointing to the `.mlpackage` directory.
        #[allow(deprecated)]
        let out_url = unsafe { MLModel::compileModelAtURL_error(&url) }.map_err(|e| {
            DetectorError::InferenceFailed(format!(
                "CoreML compileModelAtURL failed for '{}': {}",
                path.display(),
                nserror_to_string(&e)
            ))
        })?;
        let out_path = out_url.path().ok_or_else(|| {
            DetectorError::InferenceFailed("CoreML compiler returned URL with no file path".into())
        })?;
        Ok::<PathBuf, DetectorError>(PathBuf::from(out_path.to_string()))
    })?;

    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging = cache_root.join(format!("{hash}.mlmodelc.tmp.{}.{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&staging);
    let copy_res = copy_dir_recursive(&compiled_tmp, &staging);
    let _ = std::fs::remove_dir_all(&compiled_tmp);
    copy_res.map_err(|e| {
        let _ = std::fs::remove_dir_all(&staging);
        DetectorError::InferenceFailed(format!("failed to stage compiled CoreML bundle: {e}"))
    })?;

    if let Err(err) = std::fs::rename(&staging, &cached) {
        let _ = std::fs::remove_dir_all(&staging);
        if !cached.is_dir() {
            return Err(DetectorError::InferenceFailed(format!(
                "failed to commit compiled CoreML cache '{}': {err}",
                cached.display()
            )));
        }
    }
    log::info!(
        "CoreML: compiled '{}' -> '{}'",
        path.display(),
        cached.display()
    );
    Ok(cached)
}

fn extract_coreml_multiarray(output_array: &MLMultiArray) -> Result<OwnedTensor, DetectorError> {
    // SAFETY: `output_array` is a valid retained `MLMultiArray` from a completed prediction.
    let ml_dtype = unsafe { output_array.dataType() };
    let dtype = coreml_dtype_to_core(ml_dtype)?;
    let out_shape = unsafe { output_array.shape() };
    let shape_vec: Vec<i64> = (0..out_shape.count())
        .map(|i| out_shape.objectAtIndex(i).integerValue() as i64)
        .collect();
    let out_strides = unsafe { output_array.strides() };
    let strides_vec: Vec<i64> = (0..out_strides.count())
        .map(|i| out_strides.objectAtIndex(i).integerValue() as i64)
        .collect();
    let count = unsafe { output_array.count() } as i64;
    let layout = crate::detectors::validate_coreml_tensor_layout(&shape_vec, &strides_vec, count)
        .map_err(DetectorError::InferenceFailed)?;

    let elem_size = dtype.byte_size();
    let mut data = match dtype {
        DType::F32 => OwnedTensorData::F32(vec![0.0f32; layout.logical_elements]),
        DType::F16 => OwnedTensorData::F16Bits(vec![0u16; layout.logical_elements]),
        DType::I32 => OwnedTensorData::I32(vec![0i32; layout.logical_elements]),
        DType::U8 | DType::I8 | DType::I64 => unreachable!("rejected by coreml_dtype_to_core"),
    };
    if layout.logical_elements > 0 {
        let dst_bytes: &mut [u8] = match &mut data {
            OwnedTensorData::F32(v) => bytemuck::cast_slice_mut(v),
            OwnedTensorData::F16Bits(v) => bytemuck::cast_slice_mut(v),
            OwnedTensorData::I32(v) => bytemuck::cast_slice_mut(v),
            OwnedTensorData::U8(_) | OwnedTensorData::I8(_) | OwnedTensorData::I64(_) => {
                unreachable!("rejected by coreml_dtype_to_core")
            }
        };
        let dst_cell = std::sync::Mutex::new((dst_bytes, None::<Result<(), String>>));
        let dst_ref = &dst_cell;
        let block = RcBlock::new(
            |bytes: NonNull<c_void>, size: objc2_foundation::NSInteger| {
                let mut guard = dst_ref.lock().unwrap_or_else(|e| e.into_inner());
                let outcome = usize::try_from(size)
                    .map_err(|_| format!("negative CoreML output buffer size {size}"))
                    .and_then(|byte_len| {
                        // SAFETY: CoreML guarantees `bytes` spans `byte_len` readable bytes
                        // synchronously inside `getBytesWithHandler`, with every logical element
                        // initialized (inter-row padding may be uninitialized).
                        let slice = unsafe {
                            std::slice::from_raw_parts(
                                bytes.as_ptr().cast::<std::mem::MaybeUninit<u8>>(),
                                byte_len,
                            )
                        };
                        unsafe {
                            crate::detectors::copy_coreml_tensor_bytes_into(
                                slice, &layout, elem_size, guard.0,
                            )
                        }
                    });
                guard.1 = Some(outcome);
            },
        );
        // SAFETY: `getBytesWithHandler` executes `block` synchronously before returning.
        unsafe { output_array.getBytesWithHandler(&block) };
        drop(block);

        dst_cell
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .ok_or_else(|| {
                DetectorError::InferenceFailed("CoreML getBytesWithHandler was not invoked".into())
            })?
            .map_err(DetectorError::InferenceFailed)?;
    }

    OwnedTensor::new(layout.shape, data)
}

impl CoreMlSession {
    /// Load a compiled `.mlmodelc` directory or auto-compile & cache an `.mlpackage` bundle.
    pub fn load(
        model_path: impl AsRef<Path>,
        options: &CoreMlSessionOptions,
    ) -> Result<Self, DetectorError> {
        let compiled_path = resolve_compiled_model_path(model_path.as_ref())?;
        let path_str = compiled_path.to_str().ok_or_else(|| {
            DetectorError::InferenceFailed("CoreML compiled path is not UTF-8".into())
        })?;

        let (model, inputs, outputs) = objc2::rc::autoreleasepool(|_| unsafe {
            let config = MLModelConfiguration::new();
            config.setComputeUnits(options.compute_units.into_ml());

            let ns_path = NSString::from_str(path_str);
            let url = NSURL::fileURLWithPath(&ns_path);
            let model = MLModel::modelWithContentsOfURL_configuration_error(&url, &config)
                .map_err(|e| {
                    DetectorError::InferenceFailed(format!(
                        "CoreML model load '{}': {}",
                        compiled_path.display(),
                        nserror_to_string(&e)
                    ))
                })?;

            let desc = model.modelDescription();
            let input_dict = desc.inputDescriptionsByName();
            let output_dict = desc.outputDescriptionsByName();
            let inputs = parse_feature_specs(&input_dict)?;
            let outputs = parse_feature_specs(&output_dict)?;
            Ok::<_, DetectorError>((model, inputs, outputs))
        })?;

        let labels =
            crate::detectors::names::coreml_metadata_names(&compiled_path).unwrap_or_default();
        log::info!(
            "CoreML model loaded: {} ({}, {} input(s), {} output(s), {} labels)",
            compiled_path.display(),
            options.compute_units.label(),
            inputs.len(),
            outputs.len(),
            labels.len(),
        );
        let info = SessionInfo {
            runtime: "coreml",
            device: options.compute_units.label().into(),
            inputs,
            outputs,
        };
        Ok(Self {
            model,
            info,
            labels,
            output_storage: Vec::new(),
        })
    }

    /// Class names extracted from CoreML `metadata.json`, if present.
    pub fn class_names(&self) -> &[String] {
        &self.labels
    }

    fn extract_outputs(
        &mut self,
        output_provider: &ProtocolObject<dyn objc2_core_ml::MLFeatureProvider>,
    ) -> Result<(), DetectorError> {
        self.output_storage.clear();
        for spec in &self.info.outputs {
            let ns_name = NSString::from_str(&spec.name);
            // SAFETY: `output_provider` is a valid `MLFeatureProvider` returned by prediction.
            let output_value: Option<Retained<MLFeatureValue>> =
                unsafe { msg_send![output_provider, featureValueForName: &*ns_name] };
            let output_value = output_value.ok_or_else(|| {
                DetectorError::InferenceFailed(format!(
                    "CoreML output feature '{}' not found",
                    spec.name
                ))
            })?;
            // SAFETY: `output_value` is a valid retained `MLFeatureValue`.
            let output_array = unsafe { output_value.multiArrayValue() }.ok_or_else(|| {
                DetectorError::InferenceFailed(format!(
                    "CoreML output '{}' is not an MLMultiArray",
                    spec.name
                ))
            })?;
            let owned = extract_coreml_multiarray(&output_array)?;
            self.output_storage.push((spec.name.clone(), owned));
        }
        Ok(())
    }

    fn borrowed_outputs(&self) -> Result<SessionOutputs<'_>, DetectorError> {
        let views = self
            .output_storage
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.as_view()))
            .collect();
        SessionOutputs::new(views)
    }

    /// Zero-copy fast path for `MetalYoloDetector`: wraps a Metal shared-memory
    /// float32 buffer directly as a CoreML input `MLMultiArray` without copying.
    ///
    /// # Safety
    ///
    /// `ptr` must point to a valid, initialized float32 buffer of at least
    /// `shape.iter().product()` elements that remains readable for the duration of this call.
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    pub(crate) unsafe fn run_single_f32_ptr(
        &mut self,
        input_name: &str,
        shape: &[usize],
        ptr: *mut f32,
    ) -> Result<SessionOutputs<'_>, DetectorError> {
        reco_core::profile_scope!("coreml_native_inference");
        let data_ptr = NonNull::new(ptr.cast::<c_void>())
            .ok_or_else(|| DetectorError::InferenceFailed("null Metal tensor pointer".into()))?;
        let (ns_shape, ns_strides) = row_major_strides_ns(shape)?;
        let ns_input_name = NSString::from_str(input_name);

        objc2::rc::autoreleasepool(|_| unsafe {
            let input_array =
                MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
                    MLMultiArray::alloc(),
                    data_ptr,
                    &ns_shape,
                    MLMultiArrayDataType::Float32,
                    &ns_strides,
                    None,
                )
                .map_err(|e| {
                    DetectorError::InferenceFailed(format!(
                        "CoreML input array: {}",
                        nserror_to_string(&e)
                    ))
                })?;
            let feature_value = MLFeatureValue::featureValueWithMultiArray(&input_array);
            let feature_obj: Retained<AnyObject> =
                Retained::into_super(Retained::into_super(feature_value));
            let dict: Retained<NSDictionary<NSString, AnyObject>> =
                NSDictionary::from_retained_objects(&[&*ns_input_name], &[feature_obj]);
            let provider = MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &dict,
            )
            .map_err(|e| {
                DetectorError::InferenceFailed(format!(
                    "CoreML feature provider: {}",
                    nserror_to_string(&e)
                ))
            })?;
            let input_ref = ProtocolObject::from_ref(&*provider);
            let output = self
                .model
                .predictionFromFeatures_error(input_ref)
                .map_err(|e| {
                    DetectorError::InferenceFailed(format!(
                        "CoreML prediction: {}",
                        nserror_to_string(&e)
                    ))
                })?;
            self.extract_outputs(&output)
        })?;
        self.borrowed_outputs()
    }
}

impl InferenceSession for CoreMlSession {
    fn info(&self) -> &SessionInfo {
        &self.info
    }

    fn run<'a>(
        &'a mut self,
        inputs: &[(&str, TensorView<'_>)],
    ) -> Result<SessionOutputs<'a>, DetectorError> {
        reco_core::profile_scope!("coreml_session_run");
        for i in 0..inputs.len() {
            if inputs[i + 1..].iter().any(|(n, _)| *n == inputs[i].0) {
                return Err(DetectorError::InferenceFailed(format!(
                    "duplicate CoreML input name '{}'",
                    inputs[i].0
                )));
            }
        }

        // CoreML MLMultiArray lacks Int64; keep any checked I64 -> I32 scratch buffers
        // alive until `predictionFromFeatures_error` completes.
        let mut narrowed_i32: Vec<Vec<i32>> = Vec::new();
        for &(name, view) in inputs {
            if let TensorData::I64(vals) = view.data() {
                let expects_i32 = self
                    .info
                    .inputs
                    .iter()
                    .find(|s| s.name == name)
                    .is_some_and(|s| s.dtype == DType::I32);
                if !expects_i32 {
                    return Err(DetectorError::InferenceFailed(format!(
                        "CoreML input '{name}' does not support I64"
                    )));
                }
                let converted: Vec<i32> = vals
                    .iter()
                    .map(|&v| {
                        i32::try_from(v).map_err(|_| {
                            DetectorError::InferenceFailed(format!(
                                "CoreML input '{name}' I64 value {v} overflows Int32"
                            ))
                        })
                    })
                    .collect::<Result<_, _>>()?;
                narrowed_i32.push(converted);
            }
        }

        objc2::rc::autoreleasepool(|_| unsafe {
            let mut key_storage: Vec<Retained<NSString>> = Vec::with_capacity(inputs.len());
            let mut val_storage: Vec<Retained<AnyObject>> = Vec::with_capacity(inputs.len());
            let mut narrowed_idx = 0usize;

            for &(name, view) in inputs {
                let (ns_shape, ns_strides) = row_major_strides_ns(view.shape())?;
                let (raw_ptr, ml_dtype): (*const c_void, MLMultiArrayDataType) = match view.data() {
                    TensorData::F32(s) => (s.as_ptr().cast(), core_dtype_to_coreml(DType::F32)?),
                    TensorData::F16Bits(s) => {
                        (s.as_ptr().cast(), core_dtype_to_coreml(DType::F16)?)
                    }
                    TensorData::I32(s) => (s.as_ptr().cast(), core_dtype_to_coreml(DType::I32)?),
                    TensorData::I64(_) => {
                        let buf = &narrowed_i32[narrowed_idx];
                        narrowed_idx += 1;
                        (buf.as_ptr().cast(), MLMultiArrayDataType::Int32)
                    }
                    TensorData::U8(_) | TensorData::I8(_) => {
                        return Err(DetectorError::InferenceFailed(format!(
                            "CoreML input '{name}' does not natively support 8-bit integer MLMultiArray"
                        )));
                    }
                };
                // SAFETY: CoreML treats input `MLMultiArray` buffers as read-only;
                // Objective-C's `initWithDataPointer:` takes a non-const `void*` for
                // both input and output arrays.
                let data_ptr = NonNull::new(raw_ptr.cast_mut()).ok_or_else(|| {
                    DetectorError::InferenceFailed(format!(
                        "null pointer for CoreML input '{name}'"
                    ))
                })?;
                let input_array =
                    MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
                        MLMultiArray::alloc(),
                        data_ptr,
                        &ns_shape,
                        ml_dtype,
                        &ns_strides,
                        None,
                    )
                    .map_err(|e| {
                        DetectorError::InferenceFailed(format!(
                            "CoreML input array '{name}': {}",
                            nserror_to_string(&e)
                        ))
                    })?;
                let feature_value = MLFeatureValue::featureValueWithMultiArray(&input_array);
                let feature_obj: Retained<AnyObject> =
                    Retained::into_super(Retained::into_super(feature_value));
                key_storage.push(NSString::from_str(name));
                val_storage.push(feature_obj);
            }

            let key_refs: Vec<&NSString> = key_storage.iter().map(|k| &**k).collect();
            let dict: Retained<NSDictionary<NSString, AnyObject>> =
                NSDictionary::from_retained_objects(&key_refs, &val_storage);
            let provider = MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &dict,
            )
            .map_err(|e| {
                DetectorError::InferenceFailed(format!(
                    "CoreML feature provider: {}",
                    nserror_to_string(&e)
                ))
            })?;
            let input_ref = ProtocolObject::from_ref(&*provider);
            let output = self
                .model
                .predictionFromFeatures_error(input_ref)
                .map_err(|e| {
                    DetectorError::InferenceFailed(format!(
                        "CoreML prediction: {}",
                        nserror_to_string(&e)
                    ))
                })?;
            self.extract_outputs(&output)
        })?;

        self.borrowed_outputs()
    }
}
