//! GPU-resident YOLO detector for the zero-copy pipeline.
//!
//! Runs the entire detection pipeline on GPU: NV12 conversion, letterboxing
//! and CHW normalization in one CUDA kernel,
//! and inference (ORT TensorRT/CUDA EP). Only the small detection output
//! (~7KB for `[1, 300, 6]`) is read back to CPU.

use std::ffi::c_void;
use std::path::Path;

use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::session::Session;
use ort::value::{Shape, TensorRefMut};
use reco_core::detect::detector::{
    CudaNv12Frame, Detection, Detector, DetectorError, DetectorFrame,
};
use reco_core::geometry::CameraIndex;
use reco_interop::cuda::{
    CUdeviceptr, CudaContextGuard, CudaInteropError, CudaStream, cuda_mem_alloc, cuda_mem_free,
};

use super::postprocess;

struct Allocation(CUdeviceptr);

impl Allocation {
    fn new(bytes: usize) -> Result<Self, CudaInteropError> {
        let _ctx = CudaContextGuard::push_primary()?;
        cuda_mem_alloc(bytes).map(Self)
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Err(error) = CudaContextGuard::push_primary().and_then(|_ctx| cuda_mem_free(self.0))
        {
            log::warn!("Failed to free detector CUDA allocation: {error}");
        }
    }
}

/// ORT `Session` wrapper that destroys the session while CUDA device 0's
/// primary context is pushed so ORT's CUDA allocator cleanup (`cudaSetDevice`)
/// cannot replace a caller's active foreign CUDA context.
struct GuardedSession(Option<Session>);

impl GuardedSession {
    fn new(session: Session) -> Self {
        Self(Some(session))
    }

    fn as_mut(&mut self) -> &mut Session {
        self.0.as_mut().expect("ORT session alive until drop")
    }
}

impl Drop for GuardedSession {
    fn drop(&mut self) {
        let Some(session) = self.0.take() else {
            return;
        };
        match CudaContextGuard::push_primary() {
            Ok(_ctx) => drop(session),
            Err(error) => {
                log::warn!("Failed to push CUDA primary context for ORT cleanup: {error}");
                // Retain the session rather than dropping ORT's CUDA allocator
                // unguarded on a foreign context.
                std::mem::forget(session);
            }
        }
    }
}

struct InputLayout {
    size: (u32, u32),
    letterbox: crate::letterbox::Letterbox,
}

/// YOLO detector that operates on GPU-resident NV12 frames via ORT.
///
/// Pre-allocates GPU scratch buffers for the preprocessing pipeline and
/// reuses them across frames. The ORT session runs with TensorRT or CUDA EP
/// for GPU-side inference.
///
/// Created via [`OrtGpuDetector::try_new`], which requires a registered CUDA-compatible inference provider.
pub struct OrtGpuDetector {
    session: GuardedSession,
    input_size: u32,
    confidence_threshold: f32,
    labels: Vec<String>,
    execution_provider: String,
    inputs: Vec<InputLayout>,
    // Drain preprocessing work before freeing owned CUDA buffers.
    stream: CudaStream,
    tensor_f32: Allocation,
    // One conversion allocation sized for the largest declared input. The offset locates UV.
    p010_scratch: Option<(Allocation, usize)>,
    // Cached CUDA device MemoryInfo. Constant for the detector's
    // lifetime; constructing one per inference is measurable
    // per-frame allocation churn.
    cuda_memory_info: MemoryInfo<'static>,
}

impl OrtGpuDetector {
    /// Try to create a GPU YOLO detector.
    ///
    /// Returns `Ok(None)` if no CUDA-compatible ORT provider is compiled in.
    /// Returns `Err` if runtime provider registration, CUDA initialization or model loading fails.
    ///
    /// `source_sizes` declares each camera's decoded dimensions in camera-index order. Each frame must match its camera's declared size. One inference session and tensor are reused across cameras.
    ///
    /// When `is_10bit` is true, one reusable allocation covers P010-to-NV12 conversion for the largest declared input.
    pub fn try_new(
        model_path: impl AsRef<Path>,
        source_sizes: &[(u32, u32)],
        confidence_threshold: f32,
        labels: Vec<String>,
        is_10bit: bool,
    ) -> Result<Option<Self>, Box<dyn std::error::Error>> {
        if source_sizes.is_empty() {
            return Err("at least one source size is required".into());
        }
        let mut max_pixels = 0;
        for &(width, height) in source_sizes {
            if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
                return Err("NV12 frame dimensions must be positive and even".into());
            }
            if width > reco_core::calibration::MAX_DIM || height > reco_core::calibration::MAX_DIM {
                return Err("NV12 frame dimensions exceed supported maximum".into());
            }
            let pixels = (width as usize)
                .checked_mul(height as usize)
                .ok_or("frame dimensions overflow")?;
            max_pixels = max_pixels.max(pixels);
        }
        // GPU detection needs a CUDA-capable EP (TensorRT or CUDA) to
        // process device pointers. Without one, ORT falls back to CPU EP
        // which segfaults on CUDA memory.
        if !cfg!(feature = "tensorrt") && !cfg!(feature = "cuda") {
            log::warn!(
                "OrtGpuDetector: no GPU EP available (need --features tensorrt or --features cuda)"
            );
            return Ok(None);
        }

        let _ctx = CudaContextGuard::push_primary()?;

        let crate::ort_session::CreatedOrtSession {
            session,
            input_size,
            labels,
            placement,
        } = crate::ort_session::create_cuda_ort_session(model_path.as_ref(), labels)?;
        match session.outputs()[0].dtype() {
            ort::value::ValueType::Tensor {
                shape,
                ty: ort::value::TensorElementType::Float32,
                ..
            } if matches!(&shape[..], [1 | -1, _, 6]) => {}
            other => {
                return Err(format!(
                    "OrtGpuDetector requires end-to-end float32 output [1, N, 6], got {other:?}"
                )
                .into());
            }
        }
        let execution_provider = placement.label;

        let inputs = source_sizes
            .iter()
            .map(|&size| {
                let letterbox = crate::letterbox::Letterbox::new(size, input_size)?;
                Ok(InputLayout { size, letterbox })
            })
            .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;

        let stream = CudaStream::new_non_blocking()?;

        // Allocate GPU scratch buffers (checked arithmetic to prevent overflow).
        let tensor_size = (input_size as usize)
            .checked_mul(input_size as usize)
            .and_then(|v| v.checked_mul(3))
            .and_then(|v| v.checked_mul(4))
            .ok_or("input dimensions overflow for tensor_size")?;

        let tensor_f32 = Allocation::new(tensor_size)?;

        // Allocate P010 conversion scratch buffers if needed.
        let p010_scratch = if is_10bit {
            let bytes = max_pixels
                .checked_add(max_pixels / 2)
                .ok_or("P010 scratch dimensions overflow")?;
            Some((Allocation::new(bytes)?, max_pixels))
        } else {
            None
        };

        log::info!(
            "OrtGpuDetector ready: ep={}, input={}x{}, cameras={}, \
             tensor={:.1}MB, 10bit={}",
            execution_provider,
            input_size,
            input_size,
            source_sizes.len(),
            tensor_size as f64 / 1024.0 / 1024.0,
            is_10bit,
        );

        let cuda_memory_info = MemoryInfo::new(
            AllocationDevice::CUDA,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .map_err(|e| format!("CUDA MemoryInfo: {e}"))?;

        let mut detector = Self {
            session: GuardedSession::new(session),
            input_size,
            confidence_threshold,
            labels,
            execution_provider,
            inputs,
            stream,
            tensor_f32,
            p010_scratch,
            cuda_memory_info,
        };

        // Warmup: force TRT EP to eagerly build the engine and initialize
        // CUDA resources. Without this, the first real inference triggers
        // lazy init which can conflict with NVDEC decode thread contexts.
        {
            let sz = input_size as usize;
            let warmup_data = vec![0.0f32; 3 * sz * sz];
            let tensor = ort::value::Tensor::from_array(([1, 3, sz, sz], warmup_data))?;
            detector.session.as_mut().run(ort::inputs![tensor])?;
            log::info!("OrtGpuDetector: warmup inference complete");
        }

        Ok(Some(detector))
    }
}

impl OrtGpuDetector {
    /// CUDA NV12/P010 preprocessing and inference with stage-specific errors.
    fn detect_gpu_raw(
        &mut self,
        camera: CameraIndex,
        frame: &CudaNv12Frame,
    ) -> Result<Vec<Detection>, DetectorError> {
        let CudaNv12Frame {
            y_ptr,
            uv_ptr,
            y_pitch,
            uv_pitch,
            width,
            height,
            rotation,
            is_10bit,
            matrix,
            is_full_range,
        } = *frame;
        reco_core::profile_scope!("gpu_yolo_detect");

        let input = self.inputs.get(camera).ok_or_else(|| {
            DetectorError::InferenceFailed(format!("undeclared camera index {camera}"))
        })?;
        if input.size != (width, height) {
            return Err(DetectorError::InferenceFailed(format!(
                "camera {camera} dimensions changed: expected {:?}, got {width}x{height}",
                input.size
            )));
        }
        let row_bytes = width as usize * if is_10bit { 2 } else { 1 };
        if y_ptr == 0
            || uv_ptr == 0
            || y_pitch < row_bytes
            || uv_pitch < row_bytes
            || y_pitch > u32::MAX as usize
            || uv_pitch > u32::MAX as usize
            || y_pitch
                .checked_mul(height as usize)
                .is_none_or(|n| n > u32::MAX as usize)
            || uv_pitch
                .checked_mul(height as usize / 2)
                .is_none_or(|n| n > u32::MAX as usize)
        {
            return Err(DetectorError::InferenceFailed(
                "invalid CUDA NV12 pointers or strides".into(),
            ));
        }

        // Bind CUDA device 0's retained primary context for the duration of
        // preprocessing and ORT execution so allocations, stream, kernels, and
        // inference always share the same context without clobbering the
        // caller's thread context.
        let _ctx = CudaContextGuard::push_primary()
            .map_err(|e| DetectorError::InferenceFailed(format!("CUDA primary context: {e}")))?;

        // Enqueue P010 (if needed) and NV12 -> RGB CHW preprocessing onto our
        // non-blocking stream, then unconditionally synchronize before either
        // handing `tensor_f32` to ORT or returning an error (so no in-flight
        // kernel keeps reading caller-borrowed frame memory after return).
        let prep_result = (|| -> Result<(), DetectorError> {
            let (nv12_y, nv12_y_pitch, nv12_uv, nv12_uv_pitch) = if is_10bit {
                reco_core::profile_scope!("p010_to_nv12");
                let (scratch, uv_offset) = self.p010_scratch.as_ref().ok_or_else(|| {
                    DetectorError::InferenceFailed(
                        "P010 frame received but no conversion buffers allocated".into(),
                    )
                })?;
                let nv12_8bit_y = scratch.0;
                let nv12_8bit_uv = scratch.0 + *uv_offset as u64;
                // Convert Y plane: width * height samples.
                crate::cuda_kernels::p010_plane_to_nv12(
                    y_ptr,
                    y_pitch,
                    nv12_8bit_y,
                    width,
                    height,
                    &self.stream,
                )
                .map_err(|e| {
                    DetectorError::InferenceFailed(format!("P010->NV12 Y conversion: {e}"))
                })?;
                // Convert UV plane: width * (height/2) samples.
                // UV plane has width/2 pixel pairs, each 2 u16 values = width u16 samples per row.
                crate::cuda_kernels::p010_plane_to_nv12(
                    uv_ptr,
                    uv_pitch,
                    nv12_8bit_uv,
                    width,
                    height / 2,
                    &self.stream,
                )
                .map_err(|e| {
                    DetectorError::InferenceFailed(format!("P010->NV12 UV conversion: {e}"))
                })?;
                // The 8-bit buffers are tightly packed (no pitch padding).
                (nv12_8bit_y, width as usize, nv12_8bit_uv, width as usize)
            } else {
                (y_ptr, y_pitch, uv_ptr, uv_pitch)
            };

            // Combined NV12 -> float32 RGB CHW in one kernel pass using the frame's YUV matrix/range.
            reco_core::profile_scope!("nv12_to_rgb_chw");
            crate::cuda_kernels::nv12_to_rgb_chw(
                nv12_y,
                nv12_uv,
                self.tensor_f32.0,
                nv12_y_pitch as u32,
                nv12_uv_pitch as u32,
                width,
                height,
                self.input_size,
                self.input_size,
                input.letterbox.pad_x,
                input.letterbox.pad_y,
                input.letterbox.scale,
                rotation,
                matrix,
                is_full_range,
                &self.stream,
            )
            .map_err(|e| DetectorError::InferenceFailed(format!("NV12->RGB CHW: {e}")))
        })();

        let sync_result = self
            .stream
            .synchronize()
            .map_err(|e| DetectorError::InferenceFailed(format!("CUDA stream sync: {e}")));
        prep_result?;
        sync_result?;

        // Step 4: Wrap GPU buffer as ORT tensor and run inference.
        let outputs = {
            reco_core::profile_scope!("gpu_ort_inference");

            let sz = self.input_size as i64;
            let tensor: TensorRefMut<'_, f32> = unsafe {
                TensorRefMut::from_raw(
                    self.cuda_memory_info.clone(),
                    self.tensor_f32.0 as *mut c_void,
                    Shape::new([1i64, 3, sz, sz]),
                )
            }
            .map_err(|e| DetectorError::InferenceFailed(format!("GPU tensor wrap: {e}")))?;

            self.session
                .as_mut()
                .run(ort::inputs![tensor])
                .map_err(|e| DetectorError::InferenceFailed(format!("ort run: {e}")))?
        };

        // Step 5: Extract output and postprocess on CPU without
        // materializing an intermediate Vec<f32>. `outputs` owns the
        // backing buffer; `slice` borrows from it. Postprocess runs
        // to completion before we drop `outputs`.
        let (shape, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| DetectorError::InferenceFailed(format!("output extract: {e}")))?;
        let n = super::detection_count(shape)?;

        let detections = postprocess(
            slice,
            n,
            camera,
            self.confidence_threshold,
            input.letterbox.scale,
            input.letterbox.pad_x as f32,
            input.letterbox.pad_y as f32,
            width,
            height,
        );
        drop(outputs);

        super::log_detections("GPU ", camera, &detections, &self.labels);

        Ok(detections)
    }
}

impl Detector for OrtGpuDetector {
    fn name(&self) -> &'static str {
        "ort-cuda"
    }

    fn execution_provider(&self) -> &str {
        &self.execution_provider
    }

    fn prefers_cuda_nv12(&self) -> bool {
        true
    }

    fn detect(
        &mut self,
        camera: CameraIndex,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        match frame {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            DetectorFrame::CudaNv12(gpu_frame) => self.detect_gpu_raw(camera, gpu_frame),
            _ => Err(DetectorError::UnsupportedFrameKind),
        }
    }

    fn class_names(&self) -> Option<&[String]> {
        Some(&self.labels)
    }
}

#[cfg(test)]
mod tests;
