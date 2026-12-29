//! Generic object detector backed by any portable [`InferenceSession`].
//!
//! Decouples model execution ([`InferenceSession`]) from preprocessing
//! ([`CpuPreprocessor`] / [`WgpuPreprocessor`]) and pure-Rust head decoding
//! ([`YoloEndToEndDecoder`], [`YoloRawNmsDecoder`], [`RfDetrDecoder`]).
//! Supports YOLO end-to-end, YOLO raw+NMS, and RF-DETR across every runtime
//! backend (ORT CPU/DirectML/CUDA/Plugin EPs, standalone CoreML, native
//! TensorRT, NCNN, or out-of-tree edge runtimes).

use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
use reco_core::detect::inference::{InferenceSession, TensorView};
use reco_core::geometry::CameraIndex;
#[cfg(feature = "gpu")]
use reco_core::gpu::GpuContext;

use crate::decode::{
    RfDetrConfig, RfDetrDecoder, YoloEndToEndDecoder, YoloRawNmsConfig, YoloRawNmsDecoder,
};
use crate::preprocess::{CpuPreprocessor, ImageTransform, NormalizeMode, ResizeMode};
#[cfg(feature = "gpu")]
use crate::wgpu_preprocess::WgpuPreprocessor;

/// High-level detector head family for constructing a [`SessionDetector`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum DetectorHead {
    /// End-to-end YOLO returning `[B, N, 6]` (`[x1, y1, x2, y2, conf, class_id]`).
    YoloEndToEnd {
        /// Minimum accepted confidence in `[0.0, 1.0]`.
        confidence_threshold: f32,
    },
    /// Raw pre-NMS YOLO head decoded with class-aware greedy NMS in Rust.
    YoloRawNms(YoloRawNmsConfig),
    /// RF-DETR returning named `dets` (`[B, Q, 4]`) and `labels` (`[B, Q, C]`).
    RfDetr(RfDetrConfig),
}

enum HeadDecoder {
    YoloEndToEnd(YoloEndToEndDecoder),
    YoloRawNms(YoloRawNmsDecoder),
    RfDetr(RfDetrDecoder),
}

impl HeadDecoder {
    fn from_head(head: DetectorHead) -> Result<(Self, ResizeMode, NormalizeMode), DetectorError> {
        match head {
            DetectorHead::YoloEndToEnd {
                confidence_threshold,
            } => Ok((
                Self::YoloEndToEnd(YoloEndToEndDecoder::new(confidence_threshold)?),
                ResizeMode::YOLO_LETTERBOX,
                NormalizeMode::Scale01,
            )),
            DetectorHead::YoloRawNms(cfg) => Ok((
                Self::YoloRawNms(YoloRawNmsDecoder::new(cfg)?),
                ResizeMode::YOLO_LETTERBOX,
                NormalizeMode::Scale01,
            )),
            DetectorHead::RfDetr(cfg) => Ok((
                Self::RfDetr(RfDetrDecoder::new(cfg)?),
                ResizeMode::Stretch,
                NormalizeMode::ImageNet,
            )),
        }
    }

    fn decode(
        &self,
        outputs: &reco_core::detect::inference::SessionOutputs<'_>,
        views: &[(CameraIndex, ImageTransform)],
    ) -> Result<Vec<Vec<Detection>>, DetectorError> {
        match self {
            Self::YoloEndToEnd(dec) => {
                let (_, tensor) = outputs.first().ok_or_else(|| {
                    DetectorError::InferenceFailed("YOLO model returned zero outputs".into())
                })?;
                dec.decode_batch(tensor, views)
            }
            Self::YoloRawNms(dec) => {
                let (_, tensor) = outputs.first().ok_or_else(|| {
                    DetectorError::InferenceFailed("raw YOLO model returned zero outputs".into())
                })?;
                dec.decode_batch(tensor, views)
            }
            Self::RfDetr(dec) => dec.decode_batch(outputs, views),
        }
    }
}

/// Logs a warning after sustained empty runs following healthy detections
/// without reloading on genuinely empty scenes.
pub(crate) struct HealthMonitor {
    healthy_frames: u64,
    consecutive_empty: u64,
    warned_empty: bool,
}

impl HealthMonitor {
    pub(crate) const fn new() -> Self {
        Self {
            healthy_frames: 0,
            consecutive_empty: 0,
            warned_empty: false,
        }
    }

    pub(crate) fn record(&mut self, backend: &str, count: usize) {
        if count > 0 {
            self.healthy_frames += 1;
            self.consecutive_empty = 0;
            self.warned_empty = false;
        } else if self.healthy_frames >= 10 {
            self.consecutive_empty += 1;
            if self.consecutive_empty == 120 && !self.warned_empty {
                self.warned_empty = true;
                log::warn!(
                    "Detector '{backend}' produced 0 detections for {} consecutive runs after {} healthy runs",
                    self.consecutive_empty,
                    self.healthy_frames
                );
            }
        }
    }
}

/// Inspect a loaded [`InferenceSession`]'s single declared F32 image input tensor `[B, 3, H, W]`,
/// resolving dynamic spatial dimensions to `default_size`.
pub fn inspect_image_input(
    session: &dyn InferenceSession,
    default_size: (u32, u32),
) -> Result<(String, (u32, u32)), DetectorError> {
    let inputs = &session.info().inputs;
    if inputs.len() != 1 {
        return Err(DetectorError::InferenceFailed(format!(
            "detector model must declare exactly 1 image input tensor, found {}",
            inputs.len()
        )));
    }
    let input = &inputs[0];
    if input.dtype != reco_core::detect::inference::DType::F32 {
        return Err(DetectorError::InferenceFailed(format!(
            "detector input '{}' must be F32, got {:?}",
            input.name, input.dtype
        )));
    }
    let shape = input.shape.as_slice();
    let (h, w) = match shape {
        [b, 3, h, w] if *b == 1 || *b == -1 => {
            if *h > 0 && *w > 0 {
                (
                    u32::try_from(*h).map_err(|_| {
                        DetectorError::InferenceFailed("model height exceeds u32".into())
                    })?,
                    u32::try_from(*w).map_err(|_| {
                        DetectorError::InferenceFailed("model width exceeds u32".into())
                    })?,
                )
            } else if *h == -1 && *w == -1 {
                (default_size.1, default_size.0)
            } else {
                return Err(DetectorError::InferenceFailed(format!(
                    "unsupported partially dynamic image input shape {shape:?}"
                )));
            }
        }
        _ => {
            return Err(DetectorError::InferenceFailed(format!(
                "expected single- or dynamic-batch RGB NCHW input [1|-1, 3, H, W], got {shape:?}"
            )));
        }
    };
    Ok((input.name.clone(), (w, h)))
}

/// Infer a verified [`DetectorHead`] from the model's declared output names and shapes.
///
/// Matches RF-DETR strictly by output names (`"dets"` + `"labels"`), never by shape alone,
/// and distinguishes explicit background slots (`logits_classes == labels.len() + 1`) from
/// pretrained sparse COCO checkpoints (`logits_classes == labels.len()`).
pub fn infer_detector_head(
    session: &dyn InferenceSession,
    confidence_threshold: f32,
    labels: &[String],
) -> Result<DetectorHead, DetectorError> {
    infer_detector_head_with_end2end(session, confidence_threshold, labels, None)
}

/// Like [`infer_detector_head`], using optional model `end2end` metadata to disambiguate
/// dynamic-shape 3D YOLO exports (`[-1, -1, -1]`).
pub fn infer_detector_head_with_end2end(
    session: &dyn InferenceSession,
    confidence_threshold: f32,
    labels: &[String],
    end2end: Option<bool>,
) -> Result<DetectorHead, DetectorError> {
    let outputs = &session.info().outputs;
    if outputs.len() == 2 {
        let boxes = outputs.iter().find(|o| o.name == "dets");
        let logits = outputs.iter().find(|o| o.name == "labels");
        if let (Some(b), Some(l)) = (boxes, logits)
            && b.dtype == reco_core::detect::inference::DType::F32
            && l.dtype == reco_core::detect::inference::DType::F32
            && b.shape.last() == Some(&4)
        {
            let bg = match l.shape.last().copied() {
                Some(c) if !labels.is_empty() && c == (labels.len() as i64) + 1 => {
                    u16::try_from(labels.len()).ok()
                }
                _ => None,
            };
            return Ok(DetectorHead::RfDetr(RfDetrConfig::standard(
                confidence_threshold,
                bg,
            )));
        }
    }
    if outputs.len() == 1 && outputs[0].dtype == reco_core::detect::inference::DType::F32 {
        let shape = outputs[0].shape.as_slice();
        if end2end == Some(true) && matches!(shape, [_, _, 6] | [_, _, -1]) {
            return Ok(DetectorHead::YoloEndToEnd {
                confidence_threshold,
            });
        }
        match shape {
            [_, _, 6] => {
                return Ok(DetectorHead::YoloEndToEnd {
                    confidence_threshold,
                });
            }
            // Channels-first raw YOLO `[1, 4+C, N]`: require `features` within a bounded
            // range and strictly smaller than static proposal count `N` so proposals-first
            // exports like `[1, 25200, 85]` are rejected unless an explicit head is given.
            [_, f, p] | [f, p] if (5..=1004).contains(f) && (*p == -1 || *p > *f) => {
                return Ok(DetectorHead::YoloRawNms(YoloRawNmsConfig::ultralytics_v8(
                    confidence_threshold,
                )));
            }
            // Dynamic-output 3D YOLO exports (e.g. `dynamic=True` ONNX with symbolic dims)
            // resolve cleanly when authoritative `end2end` model metadata is present.
            [_, -1, -1] if end2end == Some(false) => {
                return Ok(DetectorHead::YoloRawNms(YoloRawNmsConfig::ultralytics_v8(
                    confidence_threshold,
                )));
            }
            _ => {}
        }
    }
    Err(DetectorError::InferenceFailed(format!(
        "cannot infer detector head from model outputs: {:?}",
        outputs
            .iter()
            .map(|o| (&o.name, &o.shape))
            .collect::<Vec<_>>()
    )))
}

/// Composable object detector running any [`InferenceSession`] with shared preprocessing
/// and pure-Rust head decoding.
pub struct SessionDetector {
    session: Box<dyn InferenceSession>,
    input_name: String,
    dst_size: (u32, u32),
    #[cfg(feature = "gpu")]
    resize: ResizeMode,
    #[cfg(feature = "gpu")]
    normalize: NormalizeMode,
    decoder: HeadDecoder,
    cpu_preprocess: CpuPreprocessor,
    #[cfg(feature = "gpu")]
    wgpu: Option<(GpuContext, WgpuPreprocessor)>,
    source_sizes: Option<Vec<(u32, u32)>>,
    labels: Vec<String>,
    batch_buf: Vec<f32>,
    health: HealthMonitor,
}

impl SessionDetector {
    /// Wrap a loaded [`InferenceSession`] with an explicit [`DetectorHead`] and class labels.
    pub fn new(
        session: Box<dyn InferenceSession>,
        head: DetectorHead,
        labels: Vec<String>,
    ) -> Result<Self, DetectorError> {
        Self::with_default_input_size(session, head, labels, (1280, 1280))
    }

    /// Wrap a loaded [`InferenceSession`], falling back to `default_input_size` when the
    /// model declares dynamic spatial input dimensions (`[-1, 3, -1, -1]`).
    pub fn with_default_input_size(
        session: Box<dyn InferenceSession>,
        head: DetectorHead,
        labels: Vec<String>,
        default_input_size: (u32, u32),
    ) -> Result<Self, DetectorError> {
        let (input_name, dst_size) = inspect_image_input(session.as_ref(), default_input_size)?;
        let (decoder, resize, normalize) = HeadDecoder::from_head(head)?;
        let cpu_preprocess = CpuPreprocessor::new(dst_size, resize, normalize)?;
        Ok(Self {
            session,
            input_name,
            dst_size,
            #[cfg(feature = "gpu")]
            resize,
            #[cfg(feature = "gpu")]
            normalize,
            decoder,
            cpu_preprocess,
            #[cfg(feature = "gpu")]
            wgpu: None,
            source_sizes: None,
            labels,
            batch_buf: Vec::new(),
            health: HealthMonitor::new(),
        })
    }

    /// Enforce declared per-camera source dimensions before preprocessing or inference.
    pub fn with_source_sizes(mut self, sizes: Vec<(u32, u32)>) -> Result<Self, DetectorError> {
        if sizes.is_empty() || sizes.iter().any(|&(w, h)| w == 0 || h == 0) {
            return Err(DetectorError::InferenceFailed(
                "declared camera dimensions must be nonempty and nonzero".into(),
            ));
        }
        self.source_sizes = Some(sizes);
        Ok(self)
    }

    /// Attach GPU-side wgpu NV12/P010 preprocessing so this detector accepts
    /// [`DetectorFrame::WgpuNv12`] directly.
    #[cfg(feature = "gpu")]
    pub fn with_wgpu(mut self, gpu: GpuContext) -> Result<Self, DetectorError> {
        let prep =
            WgpuPreprocessor::with_spec(gpu.device(), self.dst_size, self.resize, self.normalize)?;
        self.wgpu = Some((gpu, prep));
        Ok(self)
    }

    /// Target model input dimensions `(width, height)`.
    pub const fn input_dimensions(&self) -> (u32, u32) {
        self.dst_size
    }

    /// Run one zero-filled warmup inference and decode pass so incompatible output
    /// contracts or broken runtime executions fail at initialization rather than mid-export.
    pub fn warmup(&mut self) -> Result<(), DetectorError> {
        let (dw, dh) = (self.dst_size.0 as usize, self.dst_size.1 as usize);
        let elems = 3usize
            .checked_mul(dw)
            .and_then(|n| n.checked_mul(dh))
            .ok_or_else(|| DetectorError::InferenceFailed("warmup tensor size overflow".into()))?;
        self.batch_buf.clear();
        self.batch_buf.resize(elems, 0.0);
        let shape = [1, 3, dh, dw];
        let input = TensorView::f32(&shape, &self.batch_buf)?;
        let outputs = self.session.run(&[(self.input_name.as_str(), input)])?;
        let xf = ImageTransform::new(self.dst_size, self.dst_size, ResizeMode::Stretch)?;
        let _ = self.decoder.decode(&outputs, &[(0, xf)])?;
        Ok(())
    }

    /// Run batched detection across `frames` in a single `[B, 3, H, W]` inference pass.
    pub fn detect_batch(
        &mut self,
        frames: &[(CameraIndex, &DetectorFrame<'_>)],
    ) -> Result<Vec<Vec<Detection>>, DetectorError> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let batch = frames.len();
        let (dw, dh) = (self.dst_size.0 as usize, self.dst_size.1 as usize);
        let elems_per_frame = 3 * dw * dh;
        self.batch_buf.clear();
        self.batch_buf.reserve(batch * elems_per_frame);

        let mut views = Vec::with_capacity(batch);
        for &(camera, frame) in frames {
            self.validate_camera_frame(camera, frame)?;
            let (slice, xf) = preprocess_frame(
                &mut self.cpu_preprocess,
                #[cfg(feature = "gpu")]
                self.wgpu.as_mut(),
                frame,
            )?;
            self.batch_buf.extend_from_slice(slice);
            views.push((camera, xf));
        }

        let shape = [batch, 3, dh, dw];
        let input = TensorView::f32(&shape, &self.batch_buf)?;
        let outputs = self.session.run(&[(self.input_name.as_str(), input)])?;
        let decoded = self.decoder.decode(&outputs, &views)?;
        let total: usize = decoded.iter().map(Vec::len).sum();
        self.health.record(self.session.info().runtime, total);
        Ok(decoded)
    }

    fn validate_camera_frame(
        &self,
        camera: CameraIndex,
        frame: &DetectorFrame<'_>,
    ) -> Result<(), DetectorError> {
        let Some(sizes) = self.source_sizes.as_deref() else {
            return Ok(());
        };
        let (actual, allow_rotated) = match frame {
            DetectorFrame::Yuv(yuv) => ((yuv.width, yuv.height), true),
            DetectorFrame::Rgba { width, height, .. } => ((*width, *height), true),
            #[cfg(feature = "gpu")]
            DetectorFrame::WgpuNv12 { width, height, .. } => ((*width, *height), false),
            _ => return Err(DetectorError::UnsupportedFrameKind),
        };
        let Some(&expected) = sizes.get(camera) else {
            return Err(DetectorError::InferenceFailed(format!(
                "camera {camera} out of declared source_sizes range"
            )));
        };
        // Host frames arrive pre-rotated for 90°/270° camera orientations, swapping width/height.
        let matches = actual == expected || (allow_rotated && actual == (expected.1, expected.0));
        if !matches {
            return Err(DetectorError::InferenceFailed(format!(
                "camera {camera} has undeclared source dimensions {}x{} (expected {}x{})",
                actual.0, actual.1, expected.0, expected.1
            )));
        }
        Ok(())
    }
}

fn preprocess_frame<'a>(
    cpu_preprocess: &'a mut CpuPreprocessor,
    #[cfg(feature = "gpu")] wgpu: Option<&'a mut (GpuContext, WgpuPreprocessor)>,
    frame: &DetectorFrame<'_>,
) -> Result<(&'a [f32], ImageTransform), DetectorError> {
    match frame {
        DetectorFrame::Yuv(yuv) => cpu_preprocess.preprocess_yuv(yuv),
        DetectorFrame::Rgba {
            data,
            width,
            height,
        } => cpu_preprocess.preprocess_rgba(data, *width, *height),
        #[cfg(feature = "gpu")]
        DetectorFrame::WgpuNv12 {
            y_view,
            uv_view,
            width,
            height,
            rotation,
            color,
        } => {
            let Some((gpu, prep)) = wgpu else {
                return Err(DetectorError::UnsupportedFrameKind);
            };
            prep.preprocess(gpu, (y_view, uv_view), (*width, *height), *rotation, *color)
        }
        _ => Err(DetectorError::UnsupportedFrameKind),
    }
}

impl Detector for SessionDetector {
    fn name(&self) -> &'static str {
        self.session.info().runtime
    }

    fn execution_provider(&self) -> &str {
        &self.session.info().device
    }

    fn prefers_wgpu_nv12(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.wgpu.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    fn detect(
        &mut self,
        camera: CameraIndex,
        frame: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        self.validate_camera_frame(camera, frame)?;
        let (dw, dh) = (self.dst_size.0 as usize, self.dst_size.1 as usize);
        let (slice, xf) = preprocess_frame(
            &mut self.cpu_preprocess,
            #[cfg(feature = "gpu")]
            self.wgpu.as_mut(),
            frame,
        )?;
        let shape = [1, 3, dh, dw];
        let input = TensorView::f32(&shape, slice)?;
        let outputs = self.session.run(&[(self.input_name.as_str(), input)])?;
        let mut decoded = self.decoder.decode(&outputs, &[(camera, xf)])?;
        let dets = decoded.pop().unwrap_or_default();
        self.health.record(self.session.info().runtime, dets.len());
        Ok(dets)
    }

    fn class_names(&self) -> Option<&[String]> {
        Some(&self.labels)
    }
}

#[cfg(test)]
mod tests;
