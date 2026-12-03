//! Unified native zero-copy delivery shared by file and live RTSP sources.
//!
//! Policy (platform priority, camera topology, plane feature checks, shared
//! hardware devices, and mode labels) is driven directly by
//! [`crate::ffmpeg::decoder::ALL_DECODE_PATHS`].

#[cfg(target_os = "linux")]
pub(crate) mod cuda;

#[cfg(target_os = "windows")]
use std::sync::Mutex;

use reco_core::gpu::GpuContext;
use reco_core::render::{color::YuvColor, renderer::GpuPixelFormat};
use reco_core::source::{FrameSet, NativeFrameSet};

use crate::decode_stream::Cancel;
#[cfg(target_os = "linux")]
use crate::ffmpeg::decoder::GpuFrame;
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
use crate::ffmpeg::decoder::HwFrame;
use crate::ffmpeg::decoder::catalog::{DecodePathSpec, HOST_FILE_MODE_LABEL, file_zero_copy_path};
#[cfg(target_os = "linux")]
use crate::ffmpeg::decoder::catalog::{HOST_RTSP_MODE_LABEL, rtsp_zero_copy_path};
use crate::ffmpeg::decoder::{DecodeBackend, DecodeError, SharedHwDevice, VideoDecoder};

#[cfg(target_os = "linux")]
use reco_core::interop::cuda_lease::{CudaLease, CudaSlotPool};
#[cfg(target_os = "macos")]
use reco_core::interop::metal::RetainedCVPixelBuffer;
#[cfg(target_os = "windows")]
use reco_core::source::D3d11CameraFrame;
#[cfg(target_os = "linux")]
use reco_core::source::DmaBufFrame;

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
        format: GpuPixelFormat,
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
    ///
    /// Returns `None` (logging the reason on allocation/feature fallback) when the
    /// catalog does not enable zero-copy for this backend/topology or GPU interop
    /// setup fails.
    pub(crate) fn select_file(
        gpu: &GpuContext,
        backend: DecodeBackend,
        sizes: &[(u32, u32)],
        pixel_format: GpuPixelFormat,
        color: YuvColor,
        rotations: &[i32],
    ) -> Option<Self> {
        let spec = file_zero_copy_path(backend)?;
        if !spec.zero_copy_files.accepts_sizes(sizes) {
            return None;
        }
        if spec.requires_plane_feature_check
            && !supports_native_planes(gpu.device().features(), pixel_format)
        {
            log::info!("Native {pixel_format:?} plane textures unavailable");
            return None;
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (color, rotations);
        match spec.backend {
            #[cfg(target_os = "linux")]
            DecodeBackend::Cuda => cuda::allocate(
                gpu,
                sizes,
                pixel_format,
                color,
                [rotations[0], rotations.get(1).copied().unwrap_or(0)],
            )
            .inspect_err(|error| log::info!("CUDA shared textures unavailable: {error}"))
            .ok()
            .map(|pools| Self {
                spec,
                kind: DeliveryKind::Cuda {
                    pools,
                    format: pixel_format,
                },
            }),
            #[cfg(target_os = "linux")]
            DecodeBackend::Vaapi => {
                if !gpu.supports_dmabuf_zero_copy() {
                    log::info!("VAAPI DMA-BUF Vulkan import unavailable on this GPU");
                    return None;
                }
                Some(Self {
                    spec,
                    kind: DeliveryKind::Vaapi,
                })
            }
            #[cfg(target_os = "windows")]
            DecodeBackend::D3d11va => {
                reco_core::interop::d3d11::D3d11StagingPool::new(gpu, sizes, 1, pixel_format)
                    .inspect_err(|error| log::info!("D3D11 shared textures unavailable: {error}"))
                    .ok()?;
                crate::ffmpeg::decoder::create_shared_hw_device()
                    .filter(|device| device.backend() == DecodeBackend::D3d11va)
                    .map(|device| Self {
                        spec,
                        kind: DeliveryKind::D3d11(Mutex::new(device)),
                    })
            }
            #[cfg(target_os = "macos")]
            DecodeBackend::VideoToolbox => Some(Self {
                spec,
                kind: DeliveryKind::VideoToolbox,
            }),
            _ => {
                let _ = (gpu, sizes);
                None
            }
        }
    }

    /// Initialize native zero-copy delivery for an RTSP source after workers have
    /// negotiated a common native layout.
    #[cfg(target_os = "linux")]
    pub(crate) fn select_rtsp(
        gpu: &GpuContext,
        backend: DecodeBackend,
        sizes: &[(u32, u32)],
        pixel_format: GpuPixelFormat,
        color: YuvColor,
        rotations: [i32; 2],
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
        let pools = cuda::allocate(gpu, sizes, pixel_format, color, rotations)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            spec,
            kind: DeliveryKind::Cuda {
                pools,
                format: pixel_format,
            },
        })
    }

    /// Mode string reported by [`crate::FileSource::decode_mode`].
    pub(crate) fn file_mode(&self) -> &'static str {
        self.spec.file_mode_label.unwrap_or(HOST_FILE_MODE_LABEL)
    }

    /// Mode string reported by [`crate::rtsp::RtspSource::decode_mode`].
    #[cfg(target_os = "linux")]
    pub(crate) fn rtsp_mode(&self) -> &'static str {
        self.spec.rtsp_mode_label.unwrap_or(HOST_RTSP_MODE_LABEL)
    }

    /// Pixel format of the active RTSP native delivery pools.
    #[cfg(target_os = "linux")]
    pub(crate) fn pixel_format(&self) -> GpuPixelFormat {
        match &self.kind {
            DeliveryKind::Cuda { format, .. } => *format,
            DeliveryKind::Vaapi => unreachable!("VAAPI does not enable RTSP zero-copy"),
        }
    }

    /// Clone a handle to the shared hardware device when this path requires one
    /// (Windows D3D11VA), so every camera and chained segment shares one device.
    pub(crate) fn shared_hw_device(&self) -> Option<SharedHwDevice> {
        match &self.kind {
            #[cfg(target_os = "windows")]
            DeliveryKind::D3d11(device) => Some(device.lock().unwrap().new_ref()),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Verify that the current decoded frame matches this delivery path's required
    /// hardware backend and pixel format (including frames discarded during seeks).
    pub(crate) fn verify_frame(&self, decoder: &VideoDecoder) -> Result<(), DecodeError> {
        decoder.require_native(self.spec.backend, self.spec.hw_pix_fmt)
    }

    /// Extract and stage one camera's decoded hardware frame for [`crate::FileSource`].
    ///
    /// Returns `Ok(None)` if slot acquisition was cancelled before staging.
    pub(crate) fn stage_camera(
        &self,
        decoder: &VideoDecoder,
        camera: usize,
        stop: &Cancel,
    ) -> Result<Option<StagedCamera>, DecodeError> {
        #[cfg(not(target_os = "linux"))]
        let _ = (camera, stop);
        match &self.kind {
            #[cfg(target_os = "linux")]
            DeliveryKind::Cuda { pools, .. } => {
                let Some(mut lease) = pools[camera].acquire(&stop.signal) else {
                    return Ok(None);
                };
                let Some(frame) = decoder.extract_hw_frame()?.into_cuda() else {
                    return Err(DecodeError::BackendMismatch {
                        expected: self.spec.backend.label(),
                        actual: decoder.backend(),
                    });
                };
                cuda::stage(&frame, &mut lease)?;
                Ok(Some(StagedCamera::Cuda(Box::new(lease))))
            }
            #[cfg(target_os = "linux")]
            DeliveryKind::Vaapi => {
                let HwFrame::Vaapi(frame) = decoder.extract_hw_frame()? else {
                    return Err(DecodeError::BackendMismatch {
                        expected: self.spec.backend.label(),
                        actual: decoder.backend(),
                    });
                };
                Ok(Some(StagedCamera::DmaBuf(frame.frame)))
            }
            #[cfg(target_os = "macos")]
            DeliveryKind::VideoToolbox => {
                let HwFrame::VideoToolbox(frame) = decoder.extract_hw_frame()? else {
                    return Err(DecodeError::BackendMismatch {
                        expected: self.spec.backend.label(),
                        actual: decoder.backend(),
                    });
                };
                Ok(Some(StagedCamera::VideoToolbox(frame.pixel_buffer)))
            }
            #[cfg(target_os = "windows")]
            DeliveryKind::D3d11(_) => {
                let HwFrame::D3d11(frame) = decoder.extract_hw_frame()? else {
                    return Err(DecodeError::BackendMismatch {
                        expected: self.spec.backend.label(),
                        actual: decoder.backend(),
                    });
                };
                // SAFETY: `frame` owns a cloned AVFrame that pins this texture slice until drop.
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
                Some(StagedCamera::DmaBuf(_)) => {
                    let cameras = frames
                        .into_iter()
                        .map(|frame| match frame {
                            StagedCamera::DmaBuf(frame) => frame,
                            StagedCamera::Cuda(_) => {
                                unreachable!("mixed CUDA and DMA-BUF cameras in one FileSource")
                            }
                        })
                        .collect();
                    FrameSet::Native(NativeFrameSet::DmaBuf(cameras))
                }
                _ => {
                    let cameras = frames
                        .into_iter()
                        .map(|frame| match frame {
                            StagedCamera::Cuda(lease) => *lease,
                            StagedCamera::DmaBuf(_) => {
                                unreachable!("mixed CUDA and DMA-BUF cameras in one FileSource")
                            }
                        })
                        .collect();
                    FrameSet::Native(NativeFrameSet::Cuda(cameras))
                }
            }
        }
        #[cfg(target_os = "windows")]
        {
            let cameras = frames
                .into_iter()
                .map(|frame| match frame {
                    StagedCamera::D3d11(frame) => frame,
                })
                .collect();
            FrameSet::Native(NativeFrameSet::D3d11(cameras))
        }
        #[cfg(target_os = "macos")]
        {
            let cameras = frames
                .into_iter()
                .map(|frame| match frame {
                    StagedCamera::VideoToolbox(buffer) => buffer,
                })
                .collect();
            FrameSet::Native(NativeFrameSet::Metal(cameras))
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        {
            let _ = frames;
            unreachable!("no native zero-copy delivery is available on this target")
        }
    }

    /// Non-blocking batch staging for paired RTSP CUDA frames.
    ///
    /// Fails immediately if any camera's CUDA slot pool has no free slot (indicating
    /// the consumer is still holding every slot).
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
                let mut lease = pool.try_acquire().ok_or_else(|| {
                    "RTSP native delivery still in use by the consumer".to_string()
                })?;
                cuda::stage(frame, &mut lease).map_err(|error| error.to_string())?;
                Ok(lease)
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(FrameSet::Native(NativeFrameSet::Cuda(cameras)))
    }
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
