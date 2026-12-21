//! Unified native zero-copy delivery shared by file and live RTSP sources.
//!
//! Policy (platform priority, camera topology, plane feature checks, shared
//! hardware devices, and mode labels) is driven directly by
//! [`crate::ffmpeg::decoder::ALL_DECODE_PATHS`].

#[cfg(any(target_os = "linux", target_os = "windows"))]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use reco_core::gpu::GpuContext;
use reco_core::render::{color::YuvColor, renderer::GpuPixelFormat};
use reco_core::source::FrameSet;
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
use reco_core::source::NativeFrameSet;

use crate::decode_stream::Cancel;
#[cfg(target_os = "linux")]
use crate::ffmpeg::decoder::GpuFrame;
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
use crate::ffmpeg::decoder::HwFrame;
use crate::ffmpeg::decoder::catalog::{DecodePathSpec, HOST_FILE_MODE_LABEL, file_zero_copy_path};
#[cfg(target_os = "linux")]
use crate::ffmpeg::decoder::catalog::{HOST_RTSP_MODE_LABEL, rtsp_zero_copy_path};
use crate::ffmpeg::decoder::{DecodeBackend, DecodeError, SharedHwDevice, VideoDecoder};

#[cfg(target_os = "windows")]
use reco_interop::d3d11::D3d11CameraFrame;
#[cfg(target_os = "macos")]
use reco_interop::metal::RetainedCVPixelBuffer;
#[cfg(target_os = "linux")]
use reco_interop::{
    cuda::{CudaInteropError, cuda_2d_copy, cuda_ensure_context, cuda_synchronize},
    cuda_lease::{CudaLease, CudaSlotPool},
    dmabuf::DmaBufFrame,
    vulkan::{Nv12Plane, create_nv12_shared_texture},
};

/// Whether the active GPU device exposes the plane texture features needed for
/// importing separate Y and UV zero-copy planes (`R8`/`RG8` or `R16Unorm`/`RG16Unorm`).
pub(crate) fn supports_native_planes(
    features: reco_core::wgpu::Features,
    format: GpuPixelFormat,
) -> bool {
    features
        .contains(format.y_format().required_features() | format.uv_format().required_features())
}

/// One camera's staged native frame ready for multi-camera assembly into [`FrameSet`].
pub(crate) enum StagedCamera {
    #[cfg(target_os = "linux")]
    Cuda(Box<CudaLease>),
    #[cfg(target_os = "linux")]
    DmaBuf(DmaBufFrame),
    #[cfg(target_os = "windows")]
    D3d11(D3d11CameraFrame),
    #[cfg(target_os = "macos")]
    VideoToolbox(RetainedCVPixelBuffer),
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    _Unsupported(std::convert::Infallible),
}

enum DeliveryKind {
    #[cfg(target_os = "linux")]
    Cuda {
        pools: Vec<CudaSlotPool>,
        formats: Vec<GpuPixelFormat>,
        shared_device: Option<Mutex<SharedHwDevice>>,
    },
    #[cfg(target_os = "linux")]
    Vaapi,
    #[cfg(target_os = "windows")]
    D3d11(Mutex<SharedHwDevice>),
    #[cfg(target_os = "macos")]
    VideoToolbox,
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    _Unsupported(std::convert::Infallible),
}

/// Platform-agnostic native zero-copy delivery state shared by [`crate::FileSource`]
/// and [`crate::rtsp::RtspSource`].
pub(crate) struct NativeDelivery {
    spec: &'static DecodePathSpec,
    kind: DeliveryKind,
}

impl NativeDelivery {
    /// Select and initialize native zero-copy delivery for a probed file source.
    pub(crate) fn select_file(
        gpu: &GpuContext,
        backend: DecodeBackend,
        sizes: &[(u32, u32)],
        pixel_formats: &[GpuPixelFormat],
        color: YuvColor,
        rotations: &[i32],
    ) -> Result<Self, String> {
        if sizes.len() != pixel_formats.len() {
            return Err(format!(
                "camera format count ({}) does not match stream count ({})",
                pixel_formats.len(),
                sizes.len()
            ));
        }
        let spec = file_zero_copy_path(backend)
            .ok_or_else(|| format!("{backend} has no zero-copy file path on this platform"))?;
        if !spec.zero_copy_files.accepts_sizes(sizes) {
            return Err(format!(
                "{backend} zero-copy requires {} (got {} camera(s): {sizes:?})",
                spec.zero_copy_files.label(),
                sizes.len()
            ));
        }
        if spec.requires_plane_feature_check {
            let features = gpu.device().features();
            for (camera, &pixel_format) in pixel_formats.iter().enumerate() {
                if !supports_native_planes(features, pixel_format) {
                    return Err(format!(
                        "camera {camera}: GPU lacks required plane texture features for {pixel_format:?}"
                    ));
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (color, rotations);
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
        {
            match spec.backend {
                #[cfg(target_os = "linux")]
                DecodeBackend::Cuda => cuda_allocate(gpu, sizes, pixel_formats, color, rotations)
                    .map_err(|e| format!("CUDA shared textures unavailable: {e}"))
                    .map(|pools| {
                        let shared_device =
                            crate::ffmpeg::decoder::create_shared_hw_device_for_backend(
                                DecodeBackend::Cuda,
                            )
                            .map(Mutex::new);
                        Self {
                            spec,
                            kind: DeliveryKind::Cuda {
                                pools,
                                formats: pixel_formats.to_vec(),
                                shared_device,
                            },
                        }
                    }),
                #[cfg(target_os = "linux")]
                DecodeBackend::Vaapi => {
                    if !gpu.supports_dmabuf_zero_copy() {
                        return Err("VAAPI DMA-BUF Vulkan import unavailable on this GPU".into());
                    }
                    Ok(Self {
                        spec,
                        kind: DeliveryKind::Vaapi,
                    })
                }
                #[cfg(target_os = "windows")]
                DecodeBackend::D3d11va => {
                    reco_interop::d3d11::D3d11StagingPool::new(gpu, sizes, 1, pixel_formats)
                        .map_err(|e| format!("D3D11 shared textures unavailable: {e}"))?;
                    crate::ffmpeg::decoder::create_shared_d3d11_hw_device_for_gpu(gpu).map(|d| {
                        Self {
                            spec,
                            kind: DeliveryKind::D3d11(Mutex::new(d)),
                        }
                    })
                }
                #[cfg(target_os = "macos")]
                DecodeBackend::VideoToolbox => Ok(Self {
                    spec,
                    kind: DeliveryKind::VideoToolbox,
                }),
                _ => Err(format!("{backend} zero-copy is unsupported on this target")),
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        {
            let _ = (gpu, sizes, pixel_formats, spec);
            Err("native zero-copy delivery is unavailable on this target".into())
        }
    }

    /// Initialize native zero-copy delivery for an RTSP source after layout negotiation.
    #[cfg(target_os = "linux")]
    pub(crate) fn select_rtsp(
        gpu: &GpuContext,
        backend: DecodeBackend,
        sizes: &[(u32, u32)],
        pixel_format: GpuPixelFormat,
        color: YuvColor,
        rotations: &[i32],
    ) -> Result<Self, String> {
        let spec = rtsp_zero_copy_path(backend)
            .ok_or_else(|| format!("RTSP zero-copy is unavailable for {backend}"))?;
        if !spec.zero_copy_files.accepts_sizes(sizes) {
            return Err(format!(
                "RTSP zero-copy does not support {} camera(s) for {backend}",
                sizes.len()
            ));
        }
        if spec.requires_plane_feature_check
            && !supports_native_planes(gpu.device().features(), pixel_format)
        {
            return Err(format!(
                "native {pixel_format:?} plane textures unavailable"
            ));
        }
        let formats = vec![pixel_format; sizes.len()];
        let pools =
            cuda_allocate(gpu, sizes, &formats, color, rotations).map_err(|e| e.to_string())?;
        Ok(Self {
            spec,
            kind: DeliveryKind::Cuda {
                pools,
                formats,
                shared_device: None,
            },
        })
    }

    pub(crate) fn file_mode(&self) -> &'static str {
        self.spec.file_mode_label.unwrap_or(HOST_FILE_MODE_LABEL)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn backend(&self) -> DecodeBackend {
        self.spec.backend
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn rtsp_mode(&self) -> &'static str {
        self.spec.rtsp_mode_label.unwrap_or(HOST_RTSP_MODE_LABEL)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn pixel_formats(&self) -> &[GpuPixelFormat] {
        match &self.kind {
            DeliveryKind::Cuda { formats, .. } => formats,
            DeliveryKind::Vaapi => unreachable!("VAAPI does not enable RTSP zero-copy"),
        }
    }

    /// Clone a handle to the shared hardware device when available (D3D11VA / CUDA).
    pub(crate) fn shared_hw_device(&self) -> Result<Option<SharedHwDevice>, DecodeError> {
        match &self.kind {
            #[cfg(target_os = "windows")]
            DeliveryKind::D3d11(device) => device.lock().unwrap().try_clone().map(Some),
            #[cfg(target_os = "linux")]
            DeliveryKind::Cuda {
                shared_device: Some(device),
                ..
            } => device.lock().unwrap().try_clone().map(Some),
            #[allow(unreachable_patterns)]
            _ => Ok(None),
        }
    }

    /// Retained D3D11 decode device backing D3D11VA zero-copy decode on Windows.
    #[cfg(target_os = "windows")]
    pub(crate) fn d3d11_device(&self) -> Option<reco_core::source::RetainedD3d11Device> {
        let DeliveryKind::D3d11(device) = &self.kind;
        device.lock().unwrap().d3d11_device()
    }

    pub(crate) fn verify_frame(&self, decoder: &VideoDecoder) -> Result<(), DecodeError> {
        decoder.require_native(self.spec.backend, self.spec.hw_pix_fmt)
    }

    /// Whether nonblocking staging can proceed immediately without waiting on a busy lease pool.
    pub(crate) fn has_free_slots(&self) -> bool {
        match &self.kind {
            #[cfg(target_os = "linux")]
            DeliveryKind::Cuda { pools, .. } => pools.iter().all(|p| p.has_available()),
            #[allow(unreachable_patterns)]
            _ => true,
        }
    }

    /// Extract and stage one camera's decoded hardware frame for [`crate::FileSource`].
    pub(crate) fn stage_camera(
        &self,
        decoder: &VideoDecoder,
        camera: usize,
        stop: &Cancel,
        interrupted: Option<&AtomicBool>,
        nonblocking: bool,
    ) -> Result<Option<StagedCamera>, DecodeError> {
        if interrupted.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (camera, stop, nonblocking);
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        let _ = decoder;
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
        let mismatch = || DecodeError::BackendMismatch {
            expected: self.spec.backend.label(),
            actual: decoder.backend(),
        };
        match &self.kind {
            #[cfg(target_os = "linux")]
            DeliveryKind::Cuda { pools, .. } => {
                let Some(mut lease) = ({
                    reco_core::profile_scope!("cuda_lease_acquire");
                    if nonblocking {
                        pools[camera].try_acquire()
                    } else {
                        pools[camera].acquire_with_interrupt(&stop.signal, interrupted)
                    }
                }) else {
                    return Ok(None);
                };
                if interrupted.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                    return Ok(None);
                }
                let frame = decoder
                    .extract_hw_frame()?
                    .into_cuda()
                    .ok_or_else(mismatch)?;
                cuda_stage(&frame, &mut lease)?;
                if interrupted.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                    return Ok(None);
                }
                Ok(Some(StagedCamera::Cuda(Box::new(lease))))
            }
            #[cfg(target_os = "linux")]
            DeliveryKind::Vaapi => {
                let HwFrame::Vaapi(frame) = decoder.extract_hw_frame()? else {
                    return Err(mismatch());
                };
                Ok(Some(StagedCamera::DmaBuf(frame.frame)))
            }
            #[cfg(target_os = "macos")]
            DeliveryKind::VideoToolbox => {
                let HwFrame::VideoToolbox(frame) = decoder.extract_hw_frame()? else {
                    return Err(mismatch());
                };
                Ok(Some(StagedCamera::VideoToolbox(frame.pixel_buffer)))
            }
            #[cfg(target_os = "windows")]
            DeliveryKind::D3d11(_) => {
                let HwFrame::D3d11(frame) = decoder.extract_hw_frame()? else {
                    return Err(mismatch());
                };
                // SAFETY: `frame` owns a cloned AVFrame pinning this texture slice until drop.
                Ok(Some(StagedCamera::D3d11(unsafe {
                    D3d11CameraFrame::from_raw(frame.texture, frame.array_slice, frame)
                })))
            }
            #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
            DeliveryKind::_Unsupported(never) => match *never {},
        }
    }

    /// Assemble per-camera staged frames into a single [`FrameSet`].
    pub(crate) fn assemble(frames: Vec<StagedCamera>) -> FrameSet {
        #[cfg(target_os = "linux")]
        {
            match frames.first() {
                Some(StagedCamera::DmaBuf(_)) => FrameSet::Native(NativeFrameSet::DmaBuf(
                    frames
                        .into_iter()
                        .map(|f| match f {
                            StagedCamera::DmaBuf(frame) => frame,
                            StagedCamera::Cuda(_) => unreachable!("mixed CUDA and DMA-BUF cameras"),
                        })
                        .collect(),
                )),
                _ => FrameSet::Native(NativeFrameSet::Cuda(
                    frames
                        .into_iter()
                        .map(|f| match f {
                            StagedCamera::Cuda(lease) => *lease,
                            StagedCamera::DmaBuf(_) => {
                                unreachable!("mixed CUDA and DMA-BUF cameras")
                            }
                        })
                        .collect(),
                )),
            }
        }
        #[cfg(target_os = "windows")]
        {
            FrameSet::Native(NativeFrameSet::D3d11(
                frames.into_iter().map(|StagedCamera::D3d11(f)| f).collect(),
            ))
        }
        #[cfg(target_os = "macos")]
        {
            FrameSet::Native(NativeFrameSet::Metal(
                frames
                    .into_iter()
                    .map(|StagedCamera::VideoToolbox(b)| b)
                    .collect(),
            ))
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        {
            let _ = frames;
            unreachable!("no native zero-copy delivery is available on this target")
        }
    }

    /// Non-blocking batch staging for paired RTSP CUDA frames.
    #[cfg(target_os = "linux")]
    pub(crate) fn stage_rtsp_cuda(&self, frames: &[&GpuFrame]) -> Result<FrameSet, String> {
        let DeliveryKind::Cuda { pools, .. } = &self.kind else {
            unreachable!("VAAPI does not enable RTSP zero-copy");
        };
        if pools.len() != frames.len() {
            return Err(format!(
                "RTSP native camera count mismatch: expected {}, got {}",
                pools.len(),
                frames.len()
            ));
        }
        let cameras = pools
            .iter()
            .zip(frames)
            .map(|(pool, frame)| {
                let mut lease = {
                    reco_core::profile_scope!("cuda_lease_acquire");
                    pool.try_acquire()
                }
                .ok_or_else(|| "RTSP native delivery still in use by the consumer".to_string())?;
                cuda_stage(frame, &mut lease).map_err(|e| e.to_string())?;
                Ok(lease)
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(FrameSet::Native(NativeFrameSet::Cuda(cameras)))
    }
}

#[cfg(target_os = "linux")]
fn cuda_allocate(
    gpu: &GpuContext,
    sizes: &[(u32, u32)],
    formats: &[GpuPixelFormat],
    color: YuvColor,
    rotations: &[i32],
) -> Result<Vec<CudaSlotPool>, CudaInteropError> {
    // NVIDIA driver workaround for R16Unorm: see issue #134.
    let _warmup = formats
        .contains(&GpuPixelFormat::P010)
        .then(|| {
            Ok::<_, CudaInteropError>((
                create_nv12_shared_texture(gpu, 16, 16, Nv12Plane::Y, GpuPixelFormat::P010)?,
                create_nv12_shared_texture(gpu, 16, 16, Nv12Plane::Uv, GpuPixelFormat::P010)?,
            ))
        })
        .transpose()?;
    sizes
        .iter()
        .zip(formats)
        .enumerate()
        .map(|(i, (&size, &format))| {
            CudaSlotPool::new(
                gpu,
                size,
                format,
                color,
                rotations.get(i).copied().unwrap_or(0),
            )
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn cuda_stage(frame: &GpuFrame, lease: &mut CudaLease) -> Result<(), DecodeError> {
    let dst = lease.cuda_frame();
    if frame.width != dst.width
        || frame.height != dst.height
        || frame.pixel_format != lease.pixel_format()
    {
        return Err(DecodeError::ConversionError(
            "decoded frame layout does not match shared CUDA textures".into(),
        ));
    }
    let stage = || {
        cuda_ensure_context()?;
        let width = dst.width as usize * frame.pixel_format.bytes_per_sample();
        let copies = {
            reco_core::profile_scope!("cuda_stage_copy");
            cuda_2d_copy(
                dst.y_ptr,
                dst.y_pitch,
                frame.y_ptr,
                frame.y_pitch,
                width,
                dst.height as usize,
            )
            .and_then(|()| {
                cuda_2d_copy(
                    dst.uv_ptr,
                    dst.uv_pitch,
                    frame.uv_ptr,
                    frame.uv_pitch,
                    width,
                    dst.height as usize / 2,
                )
            })
        };
        let completed = {
            reco_core::profile_scope!("cuda_stage_sync");
            cuda_synchronize()
        };
        copies.and(completed)
    };
    stage().map_err(|e| DecodeError::ConversionError(format!("CUDA staging: {e}")))
}

#[cfg(test)]
mod tests {
    use super::supports_native_planes;
    use reco_core::render::renderer::GpuPixelFormat;
    use reco_core::wgpu::Features;

    #[test]
    fn native_plane_feature_check_matches_pixel_format_requirements() {
        assert!(supports_native_planes(
            Features::empty(),
            GpuPixelFormat::Nv12
        ));
        assert!(!supports_native_planes(
            Features::empty(),
            GpuPixelFormat::P010
        ));
        assert!(!supports_native_planes(
            Features::TEXTURE_FORMAT_P010,
            GpuPixelFormat::P010
        ));
        assert!(supports_native_planes(
            Features::TEXTURE_FORMAT_16BIT_NORM,
            GpuPixelFormat::P010
        ));
    }
}
