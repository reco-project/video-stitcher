//! Standalone native Apple Core AI inference session (macOS 27+ / iOS 27+).
//!
//! Bridges Apple's Swift-only Core AI framework (`import CoreAI`) into
//! [`InferenceSession`] via a thin C ABI compiled from `csrc/coreai_bridge.swift`
//! behind the opt-in `coreai` Cargo feature. On macOS 15-26 hosts (or when built
//! without the Xcode 27 SDK), [`is_coreai_available`] returns `false` so callers
//! can fall back cleanly to [`crate::CoreMlSession`].

#[cfg(any(target_os = "macos", target_os = "ios"))]
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};

use reco_core::detect::detector::DetectorError;
#[cfg(any(target_os = "macos", target_os = "ios", test))]
use reco_core::detect::inference::{DType, OwnedTensor, OwnedTensorData};
use reco_core::detect::inference::{InferenceSession, SessionInfo, SessionOutputs, TensorView};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use reco_core::detect::inference::{TensorData, TensorSpec};

/// Compute-unit routing preference for [`CoreAiSession`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CoreAiComputeUnits {
    /// Let Core AI schedule across CPU, GPU, and Apple Neural Engine.
    #[default]
    All,
    /// Prefer Apple Neural Engine alongside CPU.
    CpuAndNeuralEngine,
    /// Prefer GPU alongside CPU.
    CpuAndGpu,
    /// Restrict execution to CPU only.
    CpuOnly,
}

impl CoreAiComputeUnits {
    /// Stable integer code shared with `csrc/coreai_bridge.h`.
    #[cfg(any(target_os = "macos", target_os = "ios", test))]
    pub(crate) const fn ffi_code(self) -> i32 {
        match self {
            Self::All => 0,
            Self::CpuAndNeuralEngine => 1,
            Self::CpuAndGpu => 2,
            Self::CpuOnly => 3,
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const fn label(self) -> &'static str {
        match self {
            Self::All => "CoreAI (All)",
            Self::CpuAndNeuralEngine => "CoreAI (CPU+ANE)",
            Self::CpuAndGpu => "CoreAI (CPU+GPU)",
            Self::CpuOnly => "CoreAI (CPU)",
        }
    }
}

/// Configuration options for loading a [`CoreAiSession`].
#[derive(Debug, Clone)]
pub struct CoreAiSessionOptions {
    /// Compute-unit preference passed to Core AI specialization.
    pub compute_units: CoreAiComputeUnits,
    /// Named inference function entry point inside the `.aimodel` bundle.
    pub function_name: String,
}

impl Default for CoreAiSessionOptions {
    fn default() -> Self {
        Self {
            compute_units: CoreAiComputeUnits::All,
            function_name: "main".to_string(),
        }
    }
}

/// Convert a `DType` to the stable C ABI code defined in `coreai_bridge.h`.
#[cfg(any(target_os = "macos", target_os = "ios", test))]
pub(crate) const fn dtype_to_ffi_code(dtype: DType) -> i32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::U8 => 2,
        DType::I32 => 3,
        DType::I64 => 4,
        DType::I8 => 5,
    }
}

/// Convert a C ABI dtype code from `coreai_bridge.h` back to [`DType`].
#[cfg(any(target_os = "macos", target_os = "ios", test))]
pub(crate) fn ffi_code_to_dtype(code: i32) -> Result<DType, DetectorError> {
    match code {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        2 => Ok(DType::U8),
        3 => Ok(DType::I32),
        4 => Ok(DType::I64),
        5 => Ok(DType::I8),
        other => Err(DetectorError::InferenceFailed(format!(
            "unsupported Core AI dtype code {other}"
        ))),
    }
}

/// Decode tightly packed native-endian output bytes into an aligned [`OwnedTensor`].
///
/// Uses `from_ne_bytes` per element so arbitrary C buffer alignments cannot cause UB.
#[cfg(any(target_os = "macos", target_os = "ios", test))]
pub(crate) fn decode_raw_output_tensor(
    dtype: DType,
    shape: Vec<usize>,
    raw: &[u8],
) -> Result<OwnedTensor, DetectorError> {
    let elem_count = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            DetectorError::InferenceFailed(format!("Core AI output shape overflow: {shape:?}"))
        })?;
    let expected_bytes = elem_count.checked_mul(dtype.byte_size()).ok_or_else(|| {
        DetectorError::InferenceFailed(format!("Core AI output byte size overflow: {shape:?}"))
    })?;
    if raw.len() != expected_bytes {
        return Err(DetectorError::InferenceFailed(format!(
            "Core AI output byte length mismatch for {dtype:?} {shape:?}: expected {expected_bytes}, got {}",
            raw.len()
        )));
    }

    let data = match dtype {
        DType::F32 => {
            let vals = raw
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            OwnedTensorData::F32(vals)
        }
        DType::F16 => {
            let vals = raw
                .chunks_exact(2)
                .map(|c| u16::from_ne_bytes([c[0], c[1]]))
                .collect();
            OwnedTensorData::F16Bits(vals)
        }
        DType::U8 => OwnedTensorData::U8(raw.to_vec()),
        DType::I8 => OwnedTensorData::I8(raw.iter().map(|&b| b as i8).collect()),
        DType::I32 => {
            let vals = raw
                .chunks_exact(4)
                .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            OwnedTensorData::I32(vals)
        }
        DType::I64 => {
            let vals = raw
                .chunks_exact(8)
                .map(|c| i64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            OwnedTensorData::I64(vals)
        }
    };
    OwnedTensor::new(shape, data)
}

/// Find a sibling CoreML model bundle (`.mlmodelc` preferred over `.mlpackage`)
/// next to a `.aimodel` / `.aimodelc` artifact for macOS 15-26 fallback.
pub fn find_coreml_fallback_sibling(aimodel_path: &Path) -> Option<PathBuf> {
    for ext in ["mlmodelc", "mlpackage"] {
        let candidate = aimodel_path.with_extension(ext);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

/// Returns `true` when Apple Core AI is compiled in and available at runtime
/// (macOS 27+ / iOS 27+ built with Xcode 27 SDK).
pub fn is_coreai_available() -> bool {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // SAFETY: `reco_coreai_is_available` takes no pointers and performs only
        // an `@available(macOS 27, iOS 27, *)` check.
        unsafe { ffi::reco_coreai_is_available() != 0 }
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        false
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod ffi;

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn take_ffi_error(err_ptr: *mut c_char, fallback: &str) -> String {
    if err_ptr.is_null() {
        return fallback.to_string();
    }
    // SAFETY: `err_ptr` was allocated by `strdup` inside `coreai_bridge.swift`
    // and is released immediately via `reco_coreai_free_string`.
    let msg = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
    unsafe { ffi::reco_coreai_free_string(err_ptr) };
    msg
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
struct OutputArrayGuard {
    ptr: *mut ffi::RecoCoreAiTensorOutput,
    count: usize,
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl Drop for OutputArrayGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` and `self.count` were allocated by `reco_coreai_run`.
            unsafe { ffi::reco_coreai_free_outputs(self.ptr, self.count) };
        }
    }
}

/// Standalone native Apple Core AI inference session implementing [`InferenceSession`].
pub struct CoreAiSession {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    handle: *mut c_void,
    info: SessionInfo,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    output_storage: Vec<(String, OwnedTensor)>,
}

// SAFETY: Apple documents `CoreAI.InferenceFunction` as `Sendable`; `CoreAiSession`
// owns the opaque handle exclusively and only mutates it via `&mut self`.
unsafe impl Send for CoreAiSession {}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl Drop for CoreAiSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `reco_coreai_load` and is destroyed once.
            unsafe { ffi::reco_coreai_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl CoreAiSession {
    /// Load an `.aimodel` or `.aimodelc` bundle using Apple's Core AI runtime.
    pub fn load(path: &Path, options: &CoreAiSessionOptions) -> Result<Self, DetectorError> {
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (path, options);
            Err(DetectorError::InferenceFailed(
                "Core AI inference is only available on macOS 27+ and iOS 27+".into(),
            ))
        }

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if !is_coreai_available() {
                return Err(DetectorError::InferenceFailed(
                    "Core AI is unavailable on this host (requires macOS 27+ / iOS 27+ built with Xcode 27 SDK)"
                        .into(),
                ));
            }
            let path_str = path.to_str().ok_or_else(|| {
                DetectorError::InferenceFailed(format!(
                    "Core AI model path is not valid UTF-8: {}",
                    path.display()
                ))
            })?;
            let c_path = CString::new(path_str).map_err(|_| {
                DetectorError::InferenceFailed(format!(
                    "Core AI model path contains interior NUL byte: {}",
                    path.display()
                ))
            })?;
            let c_fn = CString::new(options.function_name.as_str()).map_err(|_| {
                DetectorError::InferenceFailed(format!(
                    "Core AI function name contains interior NUL byte: '{}'",
                    options.function_name
                ))
            })?;

            let mut err_ptr: *mut c_char = std::ptr::null_mut();
            // SAFETY: `c_path` and `c_fn` are valid NUL-terminated strings for the duration of the call.
            let handle = unsafe {
                ffi::reco_coreai_load(
                    c_path.as_ptr(),
                    c_fn.as_ptr(),
                    options.compute_units.ffi_code(),
                    &mut err_ptr,
                )
            };
            if handle.is_null() {
                return Err(DetectorError::InferenceFailed(take_ffi_error(
                    err_ptr,
                    "Core AI model load failed",
                )));
            }

            let parse_specs =
                |count: usize, is_input: bool| -> Result<Vec<TensorSpec>, DetectorError> {
                    let mut specs = Vec::with_capacity(count);
                    for idx in 0..count {
                        let mut raw = ffi::RecoCoreAiTensorDesc {
                            name: std::ptr::null(),
                            dtype: 0,
                            rank: 0,
                            shape: std::ptr::null(),
                        };
                        // SAFETY: `handle` is live and `raw` is a valid out-pointer.
                        let ok = unsafe {
                            if is_input {
                                ffi::reco_coreai_input_desc(handle, idx, &mut raw)
                            } else {
                                ffi::reco_coreai_output_desc(handle, idx, &mut raw)
                            }
                        };
                        if ok == 0 || raw.name.is_null() {
                            return Err(DetectorError::InferenceFailed(format!(
                                "Core AI binding descriptor {idx} unavailable"
                            )));
                        }
                        // SAFETY: `raw.name` and `raw.shape` are valid for the lifetime of `handle`.
                        let name = unsafe { CStr::from_ptr(raw.name) }
                            .to_string_lossy()
                            .into_owned();
                        let dtype = ffi_code_to_dtype(raw.dtype)?;
                        let shape = if raw.rank == 0 {
                            Vec::new()
                        } else if raw.shape.is_null() {
                            return Err(DetectorError::InferenceFailed(format!(
                                "Core AI binding '{name}' has rank {} with null shape pointer",
                                raw.rank
                            )));
                        } else {
                            unsafe { std::slice::from_raw_parts(raw.shape, raw.rank) }.to_vec()
                        };
                        specs.push(TensorSpec { name, dtype, shape });
                    }
                    Ok(specs)
                };

            // SAFETY: `handle` is live until owned by `Self` or destroyed on error below.
            let in_count = unsafe { ffi::reco_coreai_input_count(handle) };
            let out_count = unsafe { ffi::reco_coreai_output_count(handle) };
            let inputs = match parse_specs(in_count, true) {
                Ok(s) => s,
                Err(e) => {
                    unsafe { ffi::reco_coreai_destroy(handle) };
                    return Err(e);
                }
            };
            let outputs = match parse_specs(out_count, false) {
                Ok(s) => s,
                Err(e) => {
                    unsafe { ffi::reco_coreai_destroy(handle) };
                    return Err(e);
                }
            };

            Ok(Self {
                handle,
                info: SessionInfo {
                    runtime: "coreai",
                    device: options.compute_units.label().to_string(),
                    inputs,
                    outputs,
                },
                output_storage: Vec::new(),
            })
        }
    }
}

impl InferenceSession for CoreAiSession {
    fn info(&self) -> &SessionInfo {
        &self.info
    }

    fn run<'a>(
        &'a mut self,
        inputs: &[(&str, TensorView<'_>)],
    ) -> Result<SessionOutputs<'a>, DetectorError> {
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = inputs;
            Err(DetectorError::InferenceFailed(
                "Core AI inference is only available on macOS 27+ and iOS 27+".into(),
            ))
        }

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            reco_core::profile_scope!("coreai_session_run");
            for i in 0..inputs.len() {
                if inputs[i + 1..].iter().any(|(n, _)| *n == inputs[i].0) {
                    return Err(DetectorError::InferenceFailed(format!(
                        "duplicate Core AI input name '{}'",
                        inputs[i].0
                    )));
                }
            }

            let mut c_names: Vec<CString> = Vec::with_capacity(inputs.len());
            let mut c_shapes: Vec<Vec<i64>> = Vec::with_capacity(inputs.len());
            for &(name, view) in inputs {
                let c_name = CString::new(name).map_err(|_| {
                    DetectorError::InferenceFailed(format!(
                        "Core AI input name contains interior NUL byte: '{name}'"
                    ))
                })?;
                let shape_i64 = view
                    .shape()
                    .iter()
                    .map(|&d| {
                        i64::try_from(d).map_err(|_| {
                            DetectorError::InferenceFailed(format!(
                                "Core AI input '{name}' dimension {d} exceeds i64"
                            ))
                        })
                    })
                    .collect::<Result<Vec<i64>, _>>()?;
                c_names.push(c_name);
                c_shapes.push(shape_i64);
            }

            let mut ffi_inputs: Vec<ffi::RecoCoreAiTensorInput> = Vec::with_capacity(inputs.len());
            for (idx, &(_, view)) in inputs.iter().enumerate() {
                let (data_ptr, byte_len) = match view.data() {
                    TensorData::F32(s) => (s.as_ptr().cast::<c_void>(), std::mem::size_of_val(s)),
                    TensorData::F16Bits(s) => {
                        (s.as_ptr().cast::<c_void>(), std::mem::size_of_val(s))
                    }
                    TensorData::U8(s) => (s.as_ptr().cast::<c_void>(), std::mem::size_of_val(s)),
                    TensorData::I8(s) => (s.as_ptr().cast::<c_void>(), std::mem::size_of_val(s)),
                    TensorData::I32(s) => (s.as_ptr().cast::<c_void>(), std::mem::size_of_val(s)),
                    TensorData::I64(s) => (s.as_ptr().cast::<c_void>(), std::mem::size_of_val(s)),
                };
                ffi_inputs.push(ffi::RecoCoreAiTensorInput {
                    name: c_names[idx].as_ptr(),
                    dtype: dtype_to_ffi_code(view.dtype()),
                    rank: c_shapes[idx].len(),
                    shape: if c_shapes[idx].is_empty() {
                        std::ptr::null()
                    } else {
                        c_shapes[idx].as_ptr()
                    },
                    data: if byte_len == 0 {
                        std::ptr::null()
                    } else {
                        data_ptr
                    },
                    byte_len,
                });
            }

            let mut out_ptr: *mut ffi::RecoCoreAiTensorOutput = std::ptr::null_mut();
            let mut out_count: usize = 0;
            let mut err_ptr: *mut c_char = std::ptr::null_mut();
            // SAFETY: `self.handle` is live and `ffi_inputs` borrows `c_names`, `c_shapes`,
            // and `inputs` for the entire synchronous call.
            let ok = unsafe {
                ffi::reco_coreai_run(
                    self.handle,
                    if ffi_inputs.is_empty() {
                        std::ptr::null()
                    } else {
                        ffi_inputs.as_ptr()
                    },
                    ffi_inputs.len(),
                    &mut out_ptr,
                    &mut out_count,
                    &mut err_ptr,
                )
            };
            let _guard = OutputArrayGuard {
                ptr: out_ptr,
                count: out_count,
            };
            if ok == 0 {
                return Err(DetectorError::InferenceFailed(take_ffi_error(
                    err_ptr,
                    "Core AI inference failed",
                )));
            }

            self.output_storage.clear();
            if out_count > 0 {
                if out_ptr.is_null() {
                    return Err(DetectorError::InferenceFailed(
                        "Core AI returned non-zero output count with null pointer".into(),
                    ));
                }
                // SAFETY: `out_ptr` points to `out_count` initialized `RecoCoreAiTensorOutput`
                // entries alive until `_guard` drops.
                let slice = unsafe { std::slice::from_raw_parts(out_ptr, out_count) };
                self.output_storage.reserve(slice.len());
                for item in slice {
                    if item.name.is_null() {
                        return Err(DetectorError::InferenceFailed(
                            "Core AI output entry has null name".into(),
                        ));
                    }
                    let name = unsafe { CStr::from_ptr(item.name) }
                        .to_string_lossy()
                        .into_owned();
                    let dtype = ffi_code_to_dtype(item.dtype)?;
                    let shape_i64 = if item.rank == 0 {
                        &[][..]
                    } else if item.shape.is_null() {
                        return Err(DetectorError::InferenceFailed(format!(
                            "Core AI output '{name}' has rank {} with null shape",
                            item.rank
                        )));
                    } else {
                        unsafe { std::slice::from_raw_parts(item.shape, item.rank) }
                    };
                    let shape = shape_i64
                        .iter()
                        .map(|&d| {
                            usize::try_from(d).map_err(|_| {
                                DetectorError::InferenceFailed(format!(
                                    "Core AI output '{name}' has negative dimension {d}"
                                ))
                            })
                        })
                        .collect::<Result<Vec<usize>, _>>()?;
                    let raw = if item.byte_len == 0 {
                        &[][..]
                    } else if item.data.is_null() {
                        return Err(DetectorError::InferenceFailed(format!(
                            "Core AI output '{name}' has byte_len {} with null data pointer",
                            item.byte_len
                        )));
                    } else {
                        unsafe { std::slice::from_raw_parts(item.data.cast::<u8>(), item.byte_len) }
                    };
                    let tensor = decode_raw_output_tensor(dtype, shape, raw)?;
                    self.output_storage.push((name, tensor));
                }
            }

            let borrowed = self
                .output_storage
                .iter()
                .map(|(name, tensor)| (name.as_str(), tensor.as_view()))
                .collect();
            SessionOutputs::new(borrowed)
        }
    }
}

#[cfg(test)]
mod tests;
