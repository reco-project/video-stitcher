//! Portable, modality-agnostic tensor session contracts.
//!
//! Pure-Rust vocabulary shared between `reco-detect`, `reco-autocam`, and
//! external inference backends (such as out-of-tree NPU runtimes). Holds zero
//! GPU or runtime FFI dependencies so `--no-default-features` stays strictly
//! CPU-only and FFI-free.

use super::detector::DetectorError;

/// Element data type for portable host tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum DType {
    /// IEEE-754 32-bit floating point.
    F32,
    /// IEEE-754 16-bit floating point stored as raw `u16` bit patterns.
    F16,
    /// Unsigned 8-bit integer (e.g. raw image bytes).
    U8,
    /// Signed 8-bit integer (quantized edge/NPU tensors).
    I8,
    /// Signed 32-bit integer (portable across ONNX, TensorRT, and CoreML).
    I32,
    /// Signed 64-bit integer.
    I64,
}

impl DType {
    /// Size of a single element in bytes.
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 => 2,
            Self::U8 | Self::I8 => 1,
            Self::I64 => 8,
        }
    }
}

/// Static or symbolic tensor binding description exposed by an [`InferenceSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    /// Tensor name in the model graph.
    pub name: String,
    /// Element data type.
    pub dtype: DType,
    /// Dimensions (`-1` denotes a dynamic or symbolic axis).
    pub shape: Vec<i64>,
}

/// Borrowed typed slice backing a [`TensorView`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TensorData<'a> {
    /// 32-bit floating point elements.
    F32(&'a [f32]),
    /// IEEE-754 binary16 elements represented as raw `u16` bit patterns.
    F16Bits(&'a [u16]),
    /// Unsigned 8-bit elements.
    U8(&'a [u8]),
    /// Signed 8-bit elements.
    I8(&'a [i8]),
    /// Signed 32-bit integer elements.
    I32(&'a [i32]),
    /// Signed 64-bit integer elements.
    I64(&'a [i64]),
}

impl<'a> TensorData<'a> {
    /// Element data type of this slice.
    pub const fn dtype(self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F16Bits(_) => DType::F16,
            Self::U8(_) => DType::U8,
            Self::I8(_) => DType::I8,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
        }
    }

    /// Number of logical elements in this slice.
    pub const fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F16Bits(s) => s.len(),
            Self::U8(s) => s.len(),
            Self::I8(s) => s.len(),
            Self::I32(s) => s.len(),
            Self::I64(s) => s.len(),
        }
    }

    /// Whether this slice contains zero elements.
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Borrow as `&[f32]` when the dtype is [`DType::F32`].
    pub const fn as_f32(self) -> Option<&'a [f32]> {
        match self {
            Self::F32(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow as raw IEEE-754 binary16 bit patterns when the dtype is [`DType::F16`].
    pub const fn as_f16_bits(self) -> Option<&'a [u16]> {
        match self {
            Self::F16Bits(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow as `&[u8]` when the dtype is [`DType::U8`].
    pub const fn as_u8(self) -> Option<&'a [u8]> {
        match self {
            Self::U8(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow as `&[i8]` when the dtype is [`DType::I8`].
    pub const fn as_i8(self) -> Option<&'a [i8]> {
        match self {
            Self::I8(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow as `&[i32]` when the dtype is [`DType::I32`].
    pub const fn as_i32(self) -> Option<&'a [i32]> {
        match self {
            Self::I32(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow as `&[i64]` when the dtype is [`DType::I64`].
    pub const fn as_i64(self) -> Option<&'a [i64]> {
        match self {
            Self::I64(s) => Some(s),
            _ => None,
        }
    }
}

/// Checked element product for a concrete tensor shape.
pub fn checked_element_count(shape: &[usize]) -> Result<usize, DetectorError> {
    shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| {
            DetectorError::InferenceFailed(format!(
                "tensor shape element count overflow: {shape:?}"
            ))
        })
    })
}

/// Validated borrowed row-major host tensor view.
///
/// The constructor guarantees that `checked_element_count(shape) == data.len()`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorView<'a> {
    shape: &'a [usize],
    data: TensorData<'a>,
}

impl<'a> TensorView<'a> {
    /// Construct a validated tensor view, failing if the element count does not match `shape`.
    pub fn new(shape: &'a [usize], data: TensorData<'a>) -> Result<Self, DetectorError> {
        let expected = checked_element_count(shape)?;
        if data.len() != expected {
            return Err(DetectorError::InferenceFailed(format!(
                "tensor data length {} does not match shape {shape:?} (expected {expected})",
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    /// Convenience constructor for a float32 tensor view.
    pub fn f32(shape: &'a [usize], data: &'a [f32]) -> Result<Self, DetectorError> {
        Self::new(shape, TensorData::F32(data))
    }

    /// Convenience constructor for a binary16 tensor view stored as raw `u16` bits.
    pub fn f16_bits(shape: &'a [usize], data: &'a [u16]) -> Result<Self, DetectorError> {
        Self::new(shape, TensorData::F16Bits(data))
    }

    /// Convenience constructor for a uint8 tensor view.
    pub fn u8(shape: &'a [usize], data: &'a [u8]) -> Result<Self, DetectorError> {
        Self::new(shape, TensorData::U8(data))
    }

    /// Convenience constructor for an int8 tensor view.
    pub fn i8(shape: &'a [usize], data: &'a [i8]) -> Result<Self, DetectorError> {
        Self::new(shape, TensorData::I8(data))
    }

    /// Convenience constructor for an int32 tensor view.
    pub fn i32(shape: &'a [usize], data: &'a [i32]) -> Result<Self, DetectorError> {
        Self::new(shape, TensorData::I32(data))
    }

    /// Convenience constructor for an int64 tensor view.
    pub fn i64(shape: &'a [usize], data: &'a [i64]) -> Result<Self, DetectorError> {
        Self::new(shape, TensorData::I64(data))
    }

    /// Concrete tensor dimensions.
    pub const fn shape(&self) -> &'a [usize] {
        self.shape
    }

    /// Underlying typed slice.
    pub const fn data(&self) -> TensorData<'a> {
        self.data
    }

    /// Element data type.
    pub const fn dtype(&self) -> DType {
        self.data.dtype()
    }

    /// Clone into an independently owned [`OwnedTensor`].
    pub fn to_owned_tensor(&self) -> OwnedTensor {
        let data = match self.data {
            TensorData::F32(s) => OwnedTensorData::F32(s.to_vec()),
            TensorData::F16Bits(s) => OwnedTensorData::F16Bits(s.to_vec()),
            TensorData::U8(s) => OwnedTensorData::U8(s.to_vec()),
            TensorData::I8(s) => OwnedTensorData::I8(s.to_vec()),
            TensorData::I32(s) => OwnedTensorData::I32(s.to_vec()),
            TensorData::I64(s) => OwnedTensorData::I64(s.to_vec()),
        };
        OwnedTensor {
            shape: self.shape.to_vec(),
            data,
        }
    }
}

/// Owned typed buffer backing an [`OwnedTensor`].
#[derive(Debug, Clone, PartialEq)]
pub enum OwnedTensorData {
    /// 32-bit floating point elements.
    F32(Vec<f32>),
    /// IEEE-754 binary16 elements stored as raw `u16` bit patterns.
    F16Bits(Vec<u16>),
    /// Unsigned 8-bit elements.
    U8(Vec<u8>),
    /// Signed 8-bit elements.
    I8(Vec<i8>),
    /// Signed 32-bit integer elements.
    I32(Vec<i32>),
    /// Signed 64-bit integer elements.
    I64(Vec<i64>),
}

impl OwnedTensorData {
    /// Element data type of this buffer.
    pub const fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F16Bits(_) => DType::F16,
            Self::U8(_) => DType::U8,
            Self::I8(_) => DType::I8,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
        }
    }

    /// Number of logical elements in this buffer.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16Bits(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
        }
    }

    /// Whether this buffer contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow as a [`TensorData`] slice.
    pub fn as_data(&self) -> TensorData<'_> {
        match self {
            Self::F32(v) => TensorData::F32(v),
            Self::F16Bits(v) => TensorData::F16Bits(v),
            Self::U8(v) => TensorData::U8(v),
            Self::I8(v) => TensorData::I8(v),
            Self::I32(v) => TensorData::I32(v),
            Self::I64(v) => TensorData::I64(v),
        }
    }
}

/// Validated owned row-major host tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnedTensor {
    shape: Vec<usize>,
    data: OwnedTensorData,
}

impl OwnedTensor {
    /// Construct a validated owned tensor, failing if `data.len()` does not match `shape`.
    pub fn new(shape: Vec<usize>, data: OwnedTensorData) -> Result<Self, DetectorError> {
        let expected = checked_element_count(&shape)?;
        if data.len() != expected {
            return Err(DetectorError::InferenceFailed(format!(
                "owned tensor length {} does not match shape {shape:?} (expected {expected})",
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    /// Concrete tensor dimensions.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Element data type.
    pub const fn dtype(&self) -> DType {
        self.data.dtype()
    }

    /// Borrow as a validated [`TensorView`].
    pub fn as_view(&self) -> TensorView<'_> {
        TensorView {
            shape: &self.shape,
            data: self.data.as_data(),
        }
    }
}

/// Named borrowed outputs returned by [`InferenceSession::run`].
///
/// Publicly constructible so out-of-tree backends (e.g. NPU runtimes)
/// can return views over their own reusable host buffers without extra copies.
#[derive(Debug)]
pub struct SessionOutputs<'a> {
    tensors: Vec<(&'a str, TensorView<'a>)>,
}

impl<'a> SessionOutputs<'a> {
    /// Construct named session outputs, rejecting duplicate output names.
    pub fn new(tensors: Vec<(&'a str, TensorView<'a>)>) -> Result<Self, DetectorError> {
        for i in 0..tensors.len() {
            let name = tensors[i].0;
            if tensors[i + 1..].iter().any(|(other, _)| *other == name) {
                return Err(DetectorError::InferenceFailed(format!(
                    "duplicate inference output name '{name}'"
                )));
            }
        }
        Ok(Self { tensors })
    }

    /// Look up an output tensor by exact graph name.
    pub fn get(&self, name: &str) -> Option<TensorView<'a>> {
        self.tensors
            .iter()
            .find_map(|&(n, view)| (n == name).then_some(view))
    }

    /// Return the first output tensor, if any.
    pub fn first(&self) -> Option<(&'a str, TensorView<'a>)> {
        self.tensors.first().copied()
    }

    /// Number of returned output tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether zero output tensors were returned.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Iterate over `(name, TensorView)` pairs in output order.
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, TensorView<'a>)> + '_ {
        self.tensors.iter().copied()
    }
}

/// Static metadata describing a loaded [`InferenceSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionInfo {
    /// Short runtime family identifier (e.g. `"ort"`, `"coreml"`, `"coreai"`, `"tensorrt"`, `"ncnn"`).
    pub runtime: &'static str,
    /// Active execution device / provider label (e.g. `"CUDA"`, `"DirectML"`, `"CoreML (ANE)"`, `"CPU"`).
    pub device: String,
    /// Declared input bindings in graph order.
    pub inputs: Vec<TensorSpec>,
    /// Declared output bindings in graph order.
    pub outputs: Vec<TensorSpec>,
}

/// Portable, modality-agnostic synchronous tensor execution contract.
///
/// Backends must finish reading all borrowed input buffers before [`Self::run`]
/// returns (including on error). Returned outputs borrow session-owned reusable
/// host storage until the next call.
pub trait InferenceSession: Send {
    /// Runtime, device, and binding metadata for this loaded model.
    fn info(&self) -> &SessionInfo;

    /// Run one synchronous forward pass over named host tensor inputs.
    fn run<'a>(
        &'a mut self,
        inputs: &[(&str, TensorView<'_>)],
    ) -> Result<SessionOutputs<'a>, DetectorError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoSession {
        info: SessionInfo,
        out_shape: Vec<usize>,
        out_buf: Vec<f32>,
    }

    impl InferenceSession for EchoSession {
        fn info(&self) -> &SessionInfo {
            &self.info
        }

        fn run<'a>(
            &'a mut self,
            inputs: &[(&str, TensorView<'_>)],
        ) -> Result<SessionOutputs<'a>, DetectorError> {
            let (_, x) = inputs
                .iter()
                .find(|(n, _)| *n == "x")
                .ok_or_else(|| DetectorError::InferenceFailed("missing input 'x'".into()))?;
            let slice = x
                .data()
                .as_f32()
                .ok_or_else(|| DetectorError::InferenceFailed("expected f32 input".into()))?;
            self.out_shape.clear();
            self.out_shape.extend_from_slice(x.shape());
            self.out_buf.clear();
            self.out_buf.extend(slice.iter().map(|v| v * 2.0));
            let view = TensorView::f32(&self.out_shape, &self.out_buf)?;
            SessionOutputs::new(vec![("y", view)])
        }
    }

    #[test]
    fn tensor_view_validates_shapes_overflow_and_dtypes() {
        let f = [1.0f32, 2.0, 3.0, 4.0];
        let v = TensorView::f32(&[2, 2], &f).unwrap();
        assert_eq!(v.dtype(), DType::F32);
        assert_eq!(v.shape(), &[2, 2]);
        assert_eq!(v.data().as_f32(), Some(&f[..]));
        assert_eq!(v.to_owned_tensor().as_view(), v);

        // Length mismatch and overflow rejected.
        assert!(TensorView::f32(&[2, 3], &f).is_err());
        assert!(TensorView::f32(&[usize::MAX, 2], &[]).is_err());

        // Zero-sized axis and scalar rank-0 shapes work cleanly.
        assert_eq!(TensorView::f32(&[1, 0, 6], &[]).unwrap().data().len(), 0);
        assert_eq!(
            TensorView::i32(&[], &[7]).unwrap().data().as_i32(),
            Some(&[7][..])
        );
        assert_eq!(
            TensorView::f16_bits(&[1, 2], &[0x3c00, 0x4000])
                .unwrap()
                .dtype(),
            DType::F16
        );
        assert_eq!(TensorView::u8(&[2], &[10, 20]).unwrap().dtype(), DType::U8);
        assert_eq!(TensorView::i64(&[1], &[42]).unwrap().dtype(), DType::I64);
    }

    #[test]
    fn session_outputs_reject_duplicate_names_and_work_behind_dyn_trait() {
        let a = [1.0f32];
        let v = TensorView::f32(&[1], &a).unwrap();
        assert!(SessionOutputs::new(vec![("out", v), ("out", v)]).is_err());

        let mut session: Box<dyn InferenceSession> = Box::new(EchoSession {
            info: SessionInfo {
                runtime: "mock",
                device: "CPU".into(),
                inputs: vec![TensorSpec {
                    name: "x".into(),
                    dtype: DType::F32,
                    shape: vec![1, 3],
                }],
                outputs: vec![TensorSpec {
                    name: "y".into(),
                    dtype: DType::F32,
                    shape: vec![1, 3],
                }],
            },
            out_shape: Vec::new(),
            out_buf: Vec::new(),
        });

        let input = [1.5f32, -2.0, 3.0];
        let view = TensorView::f32(&[1, 3], &input).unwrap();
        let outputs = session.run(&[("x", view)]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            outputs.get("y").unwrap().data().as_f32().unwrap(),
            &[3.0, -4.0, 6.0]
        );
    }
}
