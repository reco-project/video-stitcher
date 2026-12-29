//! Portable multi-tensor ONNX Runtime session implementing [`InferenceSession`].

use std::path::{Path, PathBuf};

use ort::session::Session;
use reco_core::detect::detector::DetectorError;
use reco_core::detect::inference::{
    DType, InferenceSession, OwnedTensor, OwnedTensorData, SessionInfo, SessionOutputs, TensorData,
    TensorSpec, TensorView,
};

use super::{EpPlacementSummary, SessionError, build_raw_session};
use crate::detectors::cpu::parse_onnx_names;
/// Preferred execution target when constructing an [`OrtSession`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DevicePreference {
    /// Use compiled/registered hardware accelerators with CPU fallback.
    #[default]
    Auto,
    /// Prefer hardware accelerators (same fallback semantics as [`Self::Auto`]).
    Gpu,
    /// Force CPU execution (skipping GPU execution providers, e.g. for tiny temporal heads).
    Cpu,
}

/// Configuration options for creating a portable [`OrtSession`].
#[derive(Debug, Clone, Default)]
pub struct OrtSessionOptions {
    /// Target device preference for this session (independent per model/stage).
    pub preferred_device: DevicePreference,
    /// Optional Windows DXGI hardware adapter index from `GpuContext::dxgi_adapter_index()`
    /// so DirectML binds to the same GPU selected by `wgpu`.
    pub dxgi_adapter_index: Option<u32>,
    /// Optional dynamic ORT plugin execution provider libraries `(name, shared_lib_path)`
    /// registered via ORT's plugin EP API (`api-22+`), such as `NvTensorRTRTX`, `OpenVINO`,
    /// `MIGraphX`, or `WebGPU`.
    pub plugin_eps: Vec<(String, PathBuf)>,
}

/// Portable multi-tensor ONNX Runtime session implementing [`InferenceSession`].
pub struct OrtSession {
    session: Session,
    info: SessionInfo,
    labels: Vec<String>,
    preferred_input_size: Option<(u32, u32)>,
    end2end: Option<bool>,
    placement: EpPlacementSummary,
    output_storage: Vec<(String, OwnedTensor)>,
}

impl OrtSession {
    /// Load any multi-input/multi-output ONNX model into a portable [`InferenceSession`].
    pub fn load(
        model_path: impl AsRef<Path>,
        options: &OrtSessionOptions,
    ) -> Result<Self, SessionError> {
        let path = model_path.as_ref();
        if let Some(msg) = crate::detectors::coreml_model_on_ort_error(path) {
            return Err(SessionError::UnsupportedModel(msg));
        }
        let (session, placement) = build_raw_session(path, false, options)?;
        let inputs = inspect_ort_bindings(session.inputs())?;
        let outputs = inspect_ort_bindings(session.outputs())?;
        let labels = parse_onnx_names(&session).unwrap_or_default();
        let (preferred_input_size, end2end) =
            session.metadata().ok().map_or((None, None), |meta| {
                let size = meta
                    .custom("imgsz")
                    .and_then(|s| crate::detectors::names::parse_imgsz_string(&s));
                let e2e = meta
                    .custom("end2end")
                    .and_then(|s| crate::detectors::names::parse_bool_string(&s));
                (size, e2e)
            });
        let info = SessionInfo {
            runtime: "ort",
            device: placement.label.clone(),
            inputs,
            outputs,
        };
        Ok(Self {
            session,
            info,
            labels,
            preferred_input_size,
            end2end,
            placement,
            output_storage: Vec::new(),
        })
    }

    /// Class names extracted from ONNX `names` metadata, if present.
    pub fn class_names(&self) -> &[String] {
        &self.labels
    }

    /// Preferred `(width, height)` input raster extracted from ONNX `imgsz` metadata, if present.
    pub const fn preferred_input_size(&self) -> Option<(u32, u32)> {
        self.preferred_input_size
    }

    /// Whether ONNX metadata declares an end-to-end NMS-free detector head (`end2end`), if present.
    pub const fn is_end2end(&self) -> Option<bool> {
        self.end2end
    }

    /// Effective post-load execution provider placement label.
    pub fn execution_provider(&self) -> &str {
        &self.placement.label
    }
}

fn ort_dtype_to_core(ty: ort::value::TensorElementType) -> Result<DType, SessionError> {
    match ty {
        ort::value::TensorElementType::Float32 => Ok(DType::F32),
        ort::value::TensorElementType::Float16 => Ok(DType::F16),
        ort::value::TensorElementType::Uint8 => Ok(DType::U8),
        ort::value::TensorElementType::Int8 => Ok(DType::I8),
        ort::value::TensorElementType::Int32 => Ok(DType::I32),
        ort::value::TensorElementType::Int64 => Ok(DType::I64),
        other => Err(SessionError::UnsupportedModel(format!(
            "unsupported ONNX tensor element type: {other:?}"
        ))),
    }
}

fn inspect_ort_bindings(bindings: &[ort::value::Outlet]) -> Result<Vec<TensorSpec>, SessionError> {
    bindings
        .iter()
        .map(|outlet| match outlet.dtype() {
            ort::value::ValueType::Tensor { shape, ty, .. } => Ok(TensorSpec {
                name: outlet.name().to_string(),
                dtype: ort_dtype_to_core(*ty)?,
                shape: shape.to_vec(),
            }),
            other => Err(SessionError::UnsupportedModel(format!(
                "unsupported non-tensor ONNX binding '{}': {other:?}",
                outlet.name()
            ))),
        })
        .collect()
}

fn tensor_view_to_ort_input<'v>(
    view: TensorView<'v>,
) -> Result<ort::session::SessionInputValue<'v>, DetectorError> {
    use half::slice::HalfBitsSliceExt;
    use ort::session::SessionInputValue;
    use ort::value::TensorRef;

    let shape: Vec<i64> = view
        .shape()
        .iter()
        .map(|&d| {
            i64::try_from(d).map_err(|_| {
                DetectorError::InferenceFailed(format!("tensor dimension {d} exceeds i64"))
            })
        })
        .collect::<Result<_, _>>()?;
    let map_err = |e: ort::Error| DetectorError::InferenceFailed(format!("ort tensor build: {e}"));
    match view.data() {
        TensorData::F32(s) => Ok(SessionInputValue::from(
            TensorRef::from_array_view((shape, s)).map_err(map_err)?,
        )),
        TensorData::F16Bits(s) => {
            let vals: &[half::f16] = s.reinterpret_cast();
            Ok(SessionInputValue::from(
                TensorRef::from_array_view((shape, vals)).map_err(map_err)?,
            ))
        }
        TensorData::U8(s) => Ok(SessionInputValue::from(
            TensorRef::from_array_view((shape, s)).map_err(map_err)?,
        )),
        TensorData::I8(s) => Ok(SessionInputValue::from(
            TensorRef::from_array_view((shape, s)).map_err(map_err)?,
        )),
        TensorData::I32(s) => Ok(SessionInputValue::from(
            TensorRef::from_array_view((shape, s)).map_err(map_err)?,
        )),
        TensorData::I64(s) => Ok(SessionInputValue::from(
            TensorRef::from_array_view((shape, s)).map_err(map_err)?,
        )),
    }
}

fn extract_ort_output(val: &ort::value::DynValue) -> Result<OwnedTensor, DetectorError> {
    let map_err =
        |e: ort::Error| DetectorError::InferenceFailed(format!("ort output extract: {e}"));
    let to_usize_shape = |shape: &ort::value::Shape| -> Result<Vec<usize>, DetectorError> {
        shape
            .iter()
            .map(|&d| {
                usize::try_from(d).map_err(|_| {
                    DetectorError::InferenceFailed(format!("negative ORT output dimension {d}"))
                })
            })
            .collect()
    };
    match val.dtype() {
        ort::value::ValueType::Tensor { ty, .. } => match ty {
            ort::value::TensorElementType::Float32 => {
                let (shape, slice) = val.try_extract_tensor::<f32>().map_err(map_err)?;
                OwnedTensor::new(to_usize_shape(shape)?, OwnedTensorData::F32(slice.to_vec()))
            }
            ort::value::TensorElementType::Float16 => {
                let (shape, slice) = val.try_extract_tensor::<half::f16>().map_err(map_err)?;
                let bits = slice.iter().map(|v| v.to_bits()).collect();
                OwnedTensor::new(to_usize_shape(shape)?, OwnedTensorData::F16Bits(bits))
            }
            ort::value::TensorElementType::Uint8 => {
                let (shape, slice) = val.try_extract_tensor::<u8>().map_err(map_err)?;
                OwnedTensor::new(to_usize_shape(shape)?, OwnedTensorData::U8(slice.to_vec()))
            }
            ort::value::TensorElementType::Int8 => {
                let (shape, slice) = val.try_extract_tensor::<i8>().map_err(map_err)?;
                OwnedTensor::new(to_usize_shape(shape)?, OwnedTensorData::I8(slice.to_vec()))
            }
            ort::value::TensorElementType::Int32 => {
                let (shape, slice) = val.try_extract_tensor::<i32>().map_err(map_err)?;
                OwnedTensor::new(to_usize_shape(shape)?, OwnedTensorData::I32(slice.to_vec()))
            }
            ort::value::TensorElementType::Int64 => {
                let (shape, slice) = val.try_extract_tensor::<i64>().map_err(map_err)?;
                OwnedTensor::new(to_usize_shape(shape)?, OwnedTensorData::I64(slice.to_vec()))
            }
            other => Err(DetectorError::InferenceFailed(format!(
                "unsupported ORT output tensor type: {other:?}"
            ))),
        },
        other => Err(DetectorError::InferenceFailed(format!(
            "unsupported non-tensor ORT output: {other:?}"
        ))),
    }
}

impl InferenceSession for OrtSession {
    fn info(&self) -> &SessionInfo {
        &self.info
    }

    fn run<'a>(
        &'a mut self,
        inputs: &[(&str, TensorView<'_>)],
    ) -> Result<SessionOutputs<'a>, DetectorError> {
        reco_core::profile_scope!("ort_session_run");
        for i in 0..inputs.len() {
            if inputs[i + 1..].iter().any(|(n, _)| *n == inputs[i].0) {
                return Err(DetectorError::InferenceFailed(format!(
                    "duplicate input name '{}'",
                    inputs[i].0
                )));
            }
        }
        let mut ort_inputs: Vec<(&str, ort::session::SessionInputValue<'_>)> =
            Vec::with_capacity(inputs.len());
        for &(name, view) in inputs {
            let val = tensor_view_to_ort_input(view)?;
            ort_inputs.push((name, val));
        }

        let outputs = self
            .session
            .run(ort_inputs)
            .map_err(|e| DetectorError::InferenceFailed(format!("ort run: {e}")))?;

        self.output_storage.clear();
        for (idx, spec) in self.info.outputs.iter().enumerate() {
            let val = outputs.get(&spec.name).unwrap_or(&outputs[idx]);
            let owned = extract_ort_output(val)?;
            self.output_storage.push((spec.name.clone(), owned));
        }
        drop(outputs);

        let views: Vec<(&'a str, TensorView<'a>)> = self
            .output_storage
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.as_view()))
            .collect();
        SessionOutputs::new(views)
    }
}
