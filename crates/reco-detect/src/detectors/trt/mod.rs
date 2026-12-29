//! Native TensorRT detection with CUDA PTX preprocessing.
//!
//! Engines must expose static, linear FP32 tensors: `[1, 3, S, S]` input
//! and `[1, N, 6]` end-to-end detection output. Internal engine precision
//! may differ. CUDA inputs stay on device; only detections return to CPU.

mod cuda;
mod engine;
#[cfg(target_os = "linux")]
mod nvmm;
mod sys;
#[cfg(test)]
mod tests;

use std::{ffi::c_void, path::Path};

use reco_core::detect::detector::{
    CudaNv12Frame, Detection, Detector, DetectorError, DetectorFrame, YuvPlanes,
};
use reco_core::detect::inference::{
    DType, InferenceSession, OwnedTensorData, SessionInfo, SessionOutputs, TensorData, TensorSpec,
    TensorView,
};
use reco_core::geometry::CameraIndex;
use reco_interop::cuda::{
    CUdeviceptr, CudaContextGuard, CudaStream, cuda_memcpy_htod_2d_async, is_cuda_available,
};

use self::cuda::CudaBuffer;
use self::engine::{ModelLayout, TrtContext, TrtEngine};
use crate::{cuda_kernels, letterbox::Letterbox};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy)]
struct InputLayout {
    size: (u32, u32),
    letterbox: Letterbox,
}

impl InputLayout {
    fn new(size: (u32, u32), model_size: u32) -> Result<Self> {
        let letterbox = Letterbox::new(size, model_size)?;
        Ok(Self { size, letterbox })
    }
}

/// Native TensorRT detector with per-camera geometry and shared inference buffers.
///
/// Scratch storage is allocated lazily for the largest declared source and reused
/// across cameras. NVMM inputs use one model-sized surface without source-sized scratch.
pub struct TrtGpuDetector {
    // Drain inference before releasing any referenced allocations or context.
    stream: CudaStream,
    context: TrtContext,
    tensor: CudaBuffer,
    output: CudaBuffer,
    output_host: Vec<f32>,
    model: ModelLayout,
    inputs: Vec<InputLayout>,
    max_pixels: usize,
    p010: Option<CudaBuffer>,
    upload_nv12: Option<CudaBuffer>,
    upload_rgba: Option<CudaBuffer>,
    #[cfg(target_os = "linux")]
    nvmm: Option<nvmm::NvmmPreprocessor>,
    confidence_threshold: f32,
    labels: Vec<String>,
}

fn max_pixels(sizes: &[(u32, u32)]) -> Result<usize> {
    if sizes.is_empty()
        || sizes.iter().any(|&(w, h)| {
            w == 0
                || h == 0
                || w > reco_core::calibration::MAX_DIM
                || h > reco_core::calibration::MAX_DIM
        })
    {
        return Err(
            "TensorRT requires nonempty source sizes within the supported dimensions".into(),
        );
    }
    Ok(sizes
        .iter()
        .map(|&(w, h)| w as usize * h as usize)
        .max()
        .unwrap())
}

fn validate_plane(ptr: CUdeviceptr, pitch: usize, row_bytes: usize, rows: u32) -> Result<()> {
    if ptr == 0
        || rows == 0
        || pitch < row_bytes
        || pitch > i32::MAX as usize
        || pitch
            .checked_mul(rows as usize)
            .is_none_or(|bytes| bytes > u32::MAX as usize)
        || ptr
            .checked_add(pitch as u64 * u64::from(rows - 1) + row_bytes as u64)
            .is_none()
    {
        return Err("invalid TensorRT input pointer or plane pitch".into());
    }
    Ok(())
}

fn validate_nv12(size: (u32, u32)) -> Result<()> {
    if !size.0.is_multiple_of(2) || !size.1.is_multiple_of(2) {
        return Err("NV12 detection requires even source dimensions".into());
    }
    Ok(())
}

impl TrtGpuDetector {
    /// Load a static end-to-end `.engine` detector for the declared camera sizes.
    ///
    /// Returns `Ok(None)` if the CUDA driver is unavailable. Model bindings are validated before
    /// inference buffers are allocated. Labels may be empty for numeric class IDs.
    pub fn try_new(
        engine_path: impl AsRef<Path>,
        source_sizes: &[(u32, u32)],
        confidence_threshold: f32,
        labels: Vec<String>,
    ) -> Result<Option<Self>> {
        let max_pixels = max_pixels(source_sizes)?;
        if !confidence_threshold.is_finite() || !(0.0..=1.0).contains(&confidence_threshold) {
            return Err("TensorRT confidence threshold must be between 0 and 1".into());
        }
        if !is_cuda_available() {
            return Ok(None);
        }
        let _ctx = CudaContextGuard::push_primary()?;
        let engine = TrtEngine::from_file(engine_path.as_ref())?;
        let model = ModelLayout::new(&engine.bindings()?)?;
        let inputs = source_sizes
            .iter()
            .map(|&size| InputLayout::new(size, model.size))
            .collect::<Result<Vec<_>>>()?;
        let mut detector = Self {
            stream: CudaStream::new_non_blocking()?,
            context: engine.into_context()?,
            tensor: CudaBuffer::new(model.input_bytes)?,
            output: CudaBuffer::new(model.output_elements * size_of::<f32>())?,
            output_host: vec![0.0; model.output_elements],
            model,
            inputs,
            max_pixels,
            p010: None,
            upload_nv12: None,
            upload_rgba: None,
            #[cfg(target_os = "linux")]
            nvmm: None,
            confidence_threshold,
            labels,
        };
        detector.tensor.fill(0, &detector.stream)?;
        detector.infer()?;
        Ok(Some(detector))
    }

    fn layout(&self, camera: CameraIndex, size: (u32, u32)) -> Result<InputLayout> {
        let layout = self
            .inputs
            .get(camera)
            .ok_or("TensorRT camera index is not configured")?;
        if layout.size != size {
            return Err(format!(
                "TensorRT camera {camera} expects {:?}, got {size:?}",
                layout.size
            )
            .into());
        }
        Ok(*layout)
    }

    fn infer(&mut self) -> Result<()> {
        reco_core::profile_scope!("trt_inference");
        let mut bindings = [
            self.tensor.ptr() as *mut c_void,
            self.output.ptr() as *mut c_void,
        ];
        if self.model.input_index == 1 {
            bindings.swap(0, 1);
        }
        // SAFETY: Validated shapes match these owned buffers. Stream drains before drop.
        if let Err(error) = unsafe { self.context.enqueue(&mut bindings, &self.stream) } {
            self.stream.synchronize()?;
            return Err(error);
        }
        self.output
            .copy_to_host(&mut self.output_host, &self.stream)
    }

    fn preprocess_nv12(&mut self, layout: InputLayout, frame: &CudaNv12Frame) -> Result<()> {
        validate_nv12(layout.size)?;
        let (width, height) = layout.size;
        let row_bytes = width as usize * if frame.is_10bit { 2 } else { 1 };
        validate_plane(frame.y_ptr, frame.y_pitch, row_bytes, height)?;
        validate_plane(frame.uv_ptr, frame.uv_pitch, row_bytes, height / 2)?;
        if frame.is_10bit
            && [
                frame.y_ptr,
                frame.uv_ptr,
                frame.y_pitch as u64,
                frame.uv_pitch as u64,
            ]
            .iter()
            .any(|value| !value.is_multiple_of(2))
        {
            return Err("P010 input pointers and pitches must be aligned to 16-bit samples".into());
        }
        if !matches!(frame.rotation, 0 | 180) {
            return Err("TensorRT NV12 rotation must be 0 or 180 degrees".into());
        }
        let (y, y_pitch, uv, uv_pitch) = if frame.is_10bit {
            reco_core::profile_scope!("p010_to_nv12");
            if self.p010.is_none() {
                self.p010 = Some(CudaBuffer::new(self.max_pixels * 3 / 2)?);
            }
            let y = self.p010.as_ref().unwrap().ptr();
            let uv = y + self.max_pixels as u64;
            cuda_kernels::p010_plane_to_nv12(
                frame.y_ptr,
                frame.y_pitch,
                y,
                width,
                height,
                &self.stream,
            )?;
            cuda_kernels::p010_plane_to_nv12(
                frame.uv_ptr,
                frame.uv_pitch,
                uv,
                width,
                height / 2,
                &self.stream,
            )?;
            (y, width, uv, width)
        } else {
            (
                frame.y_ptr,
                frame.y_pitch as u32,
                frame.uv_ptr,
                frame.uv_pitch as u32,
            )
        };
        reco_core::profile_scope!("nv12_to_rgb_chw");
        cuda_kernels::nv12_to_rgb_chw(
            y,
            uv,
            self.tensor.ptr(),
            y_pitch,
            uv_pitch,
            width,
            height,
            self.model.size,
            self.model.size,
            layout.letterbox.pad_x,
            layout.letterbox.pad_y,
            layout.letterbox.scale,
            frame.rotation,
            frame.matrix,
            frame.is_full_range,
            &self.stream,
        )?;
        Ok(())
    }

    fn preprocess_rgba(&self, layout: InputLayout, ptr: CUdeviceptr, pitch: usize) -> Result<()> {
        validate_plane(ptr, pitch, layout.size.0 as usize * 4, layout.size.1)?;
        reco_core::profile_scope!("rgba_to_rgb_chw");
        cuda_kernels::rgba_to_rgb_chw(
            ptr,
            pitch,
            self.tensor.ptr(),
            layout.size.0,
            layout.size.1,
            self.model.size,
            self.model.size,
            layout.letterbox.pad_x,
            layout.letterbox.pad_y,
            layout.letterbox.scale,
            &self.stream,
        )?;
        Ok(())
    }

    #[cfg(any(target_os = "linux", test))]
    fn normalize_letterboxed(&self, ptr: CUdeviceptr, pitch: usize) -> Result<()> {
        validate_plane(ptr, pitch, self.model.size as usize * 4, self.model.size)?;
        reco_core::profile_scope!("rgba_to_rgb_chw");
        cuda_kernels::rgba_to_rgb_chw(
            ptr,
            pitch,
            self.tensor.ptr(),
            self.model.size,
            self.model.size,
            self.model.size,
            self.model.size,
            0,
            0,
            1.0,
            &self.stream,
        )?;
        Ok(())
    }

    fn preprocess(&mut self, layout: InputLayout, frame: &DetectorFrame<'_>) -> Result<()> {
        let (width, height) = layout.size;
        match frame {
            DetectorFrame::CudaNv12(frame) => self.preprocess_nv12(layout, frame),
            DetectorFrame::Yuv(raw) => {
                let YuvPlanes::Nv12(nv12) = raw.planes else {
                    unreachable!("checked by detect")
                };
                raw.validate()?;
                validate_nv12(layout.size)?;
                if self.upload_nv12.is_none() {
                    self.upload_nv12 = Some(CudaBuffer::new(self.max_pixels * 3 / 2)?);
                }
                let y_ptr = self.upload_nv12.as_ref().unwrap().ptr();
                let uv_ptr = y_ptr + self.max_pixels as u64;
                // SAFETY: `upload_nv12` holds `self.max_pixels * 3 / 2` bytes (`>= width * height * 3 / 2`),
                // `raw.validate()` checked `nv12.y`/`nv12.uv` lengths against `y_stride`/`uv_stride`,
                // and `self.stream.synchronize()` below drains both copies before returning.
                let copy_result = unsafe {
                    cuda_memcpy_htod_2d_async(
                        y_ptr,
                        width as usize,
                        nv12.y,
                        nv12.y_stride,
                        width as usize,
                        height as usize,
                        &self.stream,
                    )
                    .and_then(|()| {
                        cuda_memcpy_htod_2d_async(
                            uv_ptr,
                            width as usize,
                            nv12.uv,
                            nv12.uv_stride,
                            width as usize,
                            height as usize / 2,
                            &self.stream,
                        )
                    })
                };
                // Ensure pageable DMA completes before kernel reads or returning on error.
                let sync_result = self.stream.synchronize();
                copy_result?;
                sync_result?;
                self.preprocess_nv12(
                    layout,
                    &CudaNv12Frame {
                        y_ptr,
                        uv_ptr,
                        y_pitch: width as usize,
                        uv_pitch: width as usize,
                        width,
                        height,
                        rotation: 0,
                        is_10bit: false,
                        matrix: raw.color.matrix,
                        is_full_range: raw.color.full_range,
                    },
                )
            }
            DetectorFrame::Rgba { data, .. } => {
                let pitch = width as usize * 4;
                if data.len() < pitch * height as usize {
                    return Err("TensorRT RGBA input is too small".into());
                }
                if self.upload_rgba.is_none() {
                    self.upload_rgba = Some(CudaBuffer::new(self.max_pixels * 4)?);
                }
                let ptr = self.upload_rgba.as_ref().unwrap().ptr();
                // SAFETY: `upload_rgba` holds `self.max_pixels * 4` bytes (`>= pitch * height`),
                // and `self.stream.synchronize()` below drains the copy before returning.
                let copy_result = unsafe {
                    cuda_memcpy_htod_2d_async(
                        ptr,
                        pitch,
                        data,
                        pitch,
                        pitch,
                        height as usize,
                        &self.stream,
                    )
                };
                let sync_result = self.stream.synchronize();
                copy_result?;
                sync_result?;
                self.preprocess_rgba(layout, ptr, pitch)
            }
            DetectorFrame::CudaRgba { ptr, pitch, .. } => {
                self.preprocess_rgba(layout, *ptr, *pitch)
            }
            #[cfg(target_os = "linux")]
            DetectorFrame::Nvmm(frame) => {
                // The NVMM capture path uses equal-sized camera images.
                if self.inputs.iter().any(|input| input.size != layout.size) {
                    return Err("NVMM detection requires equal camera dimensions".into());
                }
                validate_nv12(layout.size)?;
                if self.nvmm.is_none() {
                    self.nvmm = Some(nvmm::NvmmPreprocessor::new(self.model.size)?);
                }
                let prepared = self.nvmm.as_mut().unwrap();
                let surface_ptr = frame
                    .nvmm_surface_ptr()
                    .ok_or("expected NVMM surface pointer for TRT NVMM detection")?;
                // SAFETY: the borrowed frame retains its mapped native surface through this synchronous call.
                unsafe {
                    prepared.transform(surface_ptr, layout)?;
                }
                let (ptr, pitch) = (prepared.data_ptr, prepared.pitch);
                self.normalize_letterboxed(ptr, pitch)
            }
            _ => unreachable!("checked by detect"),
        }
    }
}

impl Detector for TrtGpuDetector {
    fn name(&self) -> &'static str {
        "tensorrt-native"
    }

    fn execution_provider(&self) -> &str {
        "TensorRT (native)"
    }

    fn prefers_cuda_nv12(&self) -> bool {
        true
    }

    fn detect(
        &mut self,
        camera: CameraIndex,
        frame: &DetectorFrame<'_>,
    ) -> std::result::Result<Vec<Detection>, DetectorError> {
        reco_core::profile_scope!("trt_yolo_detect");
        let size = match frame {
            DetectorFrame::Yuv(raw) if matches!(raw.planes, YuvPlanes::Nv12(_)) => {
                (raw.width, raw.height)
            }
            DetectorFrame::CudaNv12(raw) => (raw.width, raw.height),
            DetectorFrame::Rgba { width, height, .. }
            | DetectorFrame::CudaRgba { width, height, .. } => (*width, *height),
            #[cfg(target_os = "linux")]
            DetectorFrame::Nvmm(frame) => {
                if self.nvmm.is_none() && !nvmm::is_available() {
                    return Err(DetectorError::UnsupportedFrameKind);
                }
                (frame.info().width, frame.info().height)
            }
            _ => return Err(DetectorError::UnsupportedFrameKind),
        };
        let mut run = || -> Result<Vec<Detection>> {
            let layout = self.layout(camera, size)?;
            let _ctx = CudaContextGuard::push_primary()?;
            let result = self.preprocess(layout, frame).and_then(|()| self.infer());
            if result.is_err() {
                // Drain any enqueued preprocessing or inference work before returning
                // so callers can safely reuse or drop borrowed frame buffers.
                let _ = self.stream.synchronize();
            }
            result?;
            Ok(super::postprocess(
                &self.output_host,
                self.model.output_elements / 6,
                camera,
                self.confidence_threshold,
                layout.letterbox.scale,
                layout.letterbox.pad_x as f32,
                layout.letterbox.pad_y as f32,
                size.0,
                size.1,
            ))
        };
        run().map_err(|error| DetectorError::InferenceFailed(format!("TensorRT: {error}")))
    }

    fn class_names(&self) -> Option<&[String]> {
        Some(&self.labels)
    }
}

struct SessionBinding {
    name: String,
    is_input: bool,
    shape: Vec<usize>,
    dtype: DType,
    device: CudaBuffer,
}

struct TrtOutputSlot {
    binding_idx: usize,
    name: String,
    shape: Vec<usize>,
    data: OwnedTensorData,
}

/// Portable multi-tensor native TensorRT session implementing [`InferenceSession`].
///
/// Supports static-shape TensorRT `.engine` files with arbitrary numbers of
/// `F32`, `F16`, `U8`, `I32`, and `I64` input/output bindings on a dedicated
/// nonblocking [`CudaStream`].
pub struct TrtSession {
    // Field order: drain queued CUDA stream work before dropping context/buffers.
    stream: CudaStream,
    context: TrtContext,
    bindings: Vec<SessionBinding>,
    binding_ptrs: Vec<*mut c_void>,
    output_storage: Vec<TrtOutputSlot>,
    info: SessionInfo,
}

// SAFETY: Exclusive ownership of stream, context, and device buffers; all CUDA work
// runs synchronously within `&mut self` with the primary context pushed.
unsafe impl Send for TrtSession {}

impl TrtSession {
    /// Load any static-shape TensorRT `.engine` file into a portable [`InferenceSession`].
    pub fn load(engine_path: impl AsRef<Path>) -> Result<Self> {
        if !is_cuda_available() {
            return Err("CUDA driver unavailable for native TensorRT".into());
        }
        let _ctx = CudaContextGuard::push_primary()?;
        let engine = TrtEngine::from_file(engine_path.as_ref())?;
        let raw_bindings = engine.bindings()?;

        let mut bindings = Vec::with_capacity(raw_bindings.len());
        let mut binding_ptrs = Vec::with_capacity(raw_bindings.len());
        let mut output_storage = Vec::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();

        for (idx, b) in raw_bindings.iter().enumerate() {
            let (shape, dtype, bytes) = b.static_shape_and_bytes()?;
            let spec: TensorSpec = b.to_tensor_spec()?;
            let device = CudaBuffer::new(bytes)?;
            binding_ptrs.push(device.ptr() as *mut c_void);
            if b.is_input {
                inputs.push(spec);
            } else {
                outputs.push(spec);
                let elems: usize = shape.iter().product();
                let data = match dtype {
                    DType::F32 => OwnedTensorData::F32(vec![0.0; elems]),
                    DType::F16 => OwnedTensorData::F16Bits(vec![0; elems]),
                    DType::U8 => OwnedTensorData::U8(vec![0; elems]),
                    DType::I8 => OwnedTensorData::I8(vec![0; elems]),
                    DType::I32 => OwnedTensorData::I32(vec![0; elems]),
                    DType::I64 => OwnedTensorData::I64(vec![0; elems]),
                };
                output_storage.push(TrtOutputSlot {
                    binding_idx: idx,
                    name: b.name.clone(),
                    shape: shape.clone(),
                    data,
                });
            }
            bindings.push(SessionBinding {
                name: b.name.clone(),
                is_input: b.is_input,
                shape,
                dtype,
                device,
            });
        }
        if inputs.is_empty() || outputs.is_empty() {
            return Err("TensorRT engine must declare at least one input and one output".into());
        }

        let stream = CudaStream::new_non_blocking()?;
        let context = engine.into_context()?;
        let info = SessionInfo {
            runtime: "tensorrt-native",
            device: "TensorRT (native)".into(),
            inputs,
            outputs,
        };
        Ok(Self {
            stream,
            context,
            bindings,
            binding_ptrs,
            output_storage,
            info,
        })
    }
}

fn tensor_view_bytes(view: TensorView<'_>) -> &[u8] {
    match view.data() {
        TensorData::F32(s) => bytemuck::cast_slice(s),
        TensorData::F16Bits(s) => bytemuck::cast_slice(s),
        TensorData::U8(s) => s,
        TensorData::I8(s) => bytemuck::cast_slice(s),
        TensorData::I32(s) => bytemuck::cast_slice(s),
        TensorData::I64(s) => bytemuck::cast_slice(s),
    }
}

fn owned_data_bytes_mut(data: &mut OwnedTensorData) -> &mut [u8] {
    match data {
        OwnedTensorData::F32(v) => bytemuck::cast_slice_mut(v),
        OwnedTensorData::F16Bits(v) => bytemuck::cast_slice_mut(v),
        OwnedTensorData::U8(v) => v,
        OwnedTensorData::I8(v) => bytemuck::cast_slice_mut(v),
        OwnedTensorData::I32(v) => bytemuck::cast_slice_mut(v),
        OwnedTensorData::I64(v) => bytemuck::cast_slice_mut(v),
    }
}

impl InferenceSession for TrtSession {
    fn info(&self) -> &SessionInfo {
        &self.info
    }

    fn run<'a>(
        &'a mut self,
        inputs: &[(&str, TensorView<'_>)],
    ) -> std::result::Result<SessionOutputs<'a>, DetectorError> {
        reco_core::profile_scope!("trt_session_run");
        let expected_inputs = self.info.inputs.len();
        if inputs.len() != expected_inputs {
            return Err(DetectorError::InferenceFailed(format!(
                "TensorRT expected {expected_inputs} inputs, got {}",
                inputs.len()
            )));
        }
        for i in 0..inputs.len() {
            if inputs[i + 1..].iter().any(|(n, _)| *n == inputs[i].0) {
                return Err(DetectorError::InferenceFailed(format!(
                    "duplicate TensorRT input '{}'",
                    inputs[i].0
                )));
            }
        }

        let _ctx = CudaContextGuard::push_primary()
            .map_err(|e| DetectorError::InferenceFailed(format!("CUDA context: {e}")))?;

        for &(name, view) in inputs {
            let binding = self
                .bindings
                .iter()
                .find(|b| b.is_input && b.name == name)
                .ok_or_else(|| {
                    DetectorError::InferenceFailed(format!("unknown TensorRT input '{name}'"))
                })?;
            if view.dtype() != binding.dtype || view.shape() != binding.shape.as_slice() {
                return Err(DetectorError::InferenceFailed(format!(
                    "TensorRT input '{name}' expected {:?} {:?}, got {:?} {:?}",
                    binding.dtype,
                    binding.shape,
                    view.dtype(),
                    view.shape()
                )));
            }
            binding
                .device
                .copy_from_host_bytes(tensor_view_bytes(view), &self.stream)
                .map_err(|e| {
                    DetectorError::InferenceFailed(format!("TensorRT H2D '{name}': {e}"))
                })?;
        }

        // SAFETY: `self.binding_ptrs` matches the engine's validated binding count & sizes,
        // and all transfers complete synchronously before returning.
        if let Err(err) = unsafe { self.context.enqueue(&mut self.binding_ptrs, &self.stream) } {
            let _ = self.stream.synchronize();
            return Err(DetectorError::InferenceFailed(format!(
                "TensorRT enqueue: {err}"
            )));
        }

        for slot in &mut self.output_storage {
            self.bindings[slot.binding_idx]
                .device
                .copy_to_host_bytes(owned_data_bytes_mut(&mut slot.data), &self.stream)
                .map_err(|e| {
                    DetectorError::InferenceFailed(format!("TensorRT D2H '{}': {e}", slot.name))
                })?;
        }

        let mut views = Vec::with_capacity(self.output_storage.len());
        for slot in &self.output_storage {
            let view = TensorView::new(&slot.shape, slot.data.as_data())?;
            views.push((slot.name.as_str(), view));
        }
        SessionOutputs::new(views)
    }
}
