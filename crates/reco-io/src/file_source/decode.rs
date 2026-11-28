//! Per-generation camera decoding and backend-specific frame ownership.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
    mpsc::SyncSender,
};

use crossbeam_channel::Sender;
use reco_core::source::{FrameSet, SourceError, SourceFrame, Yuv420pData};

use crate::InputPath;
use crate::decode_stream::{Cameras, Cancel, Message};
use crate::ffmpeg::decoder::{DecodeError, VideoDecoder};

#[cfg(all(feature = "gpu", target_os = "linux"))]
use reco_core::interop::cuda_lease::CudaSlotPool;
#[cfg(all(feature = "gpu", target_os = "macos"))]
use reco_core::interop::metal::RetainedCVPixelBuffer;
#[cfg(all(feature = "gpu", target_os = "windows"))]
use reco_core::source::D3d11CameraFrame;

pub(super) enum Backend {
    Host {
        software_decode: bool,
    },
    #[cfg(all(feature = "gpu", target_os = "linux"))]
    Cuda(Vec<CudaSlotPool>),
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    VideoToolbox,
    #[cfg(all(feature = "gpu", target_os = "windows"))]
    D3d11(std::sync::Mutex<crate::ffmpeg::decoder::SharedHwDevice>),
}

impl Backend {
    #[cfg(feature = "gpu")]
    pub(super) fn native(gpu: &reco_core::gpu::GpuContext, probe: &super::Probe) -> Option<Self> {
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
        use crate::ffmpeg::decoder::DecodeBackend;

        if !probe.native_eligible {
            return None;
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if !supports_native_planes(gpu.device().features(), probe.pixel_format) {
            log::info!("Native {:?} plane textures unavailable", probe.pixel_format);
            return None;
        }
        let sizes = &probe.info.camera_sizes;
        match probe.backend {
            #[cfg(target_os = "linux")]
            DecodeBackend::Cuda if matches!(sizes.len(), 1 | 2) => {
                let color = reco_core::render::color::YuvColor {
                    full_range: probe.full_range,
                    matrix: probe.matrix,
                    ..Default::default()
                };
                crate::zero_copy::cuda::allocate(
                    gpu,
                    sizes,
                    probe.pixel_format,
                    color,
                    [
                        probe.rotations[0],
                        probe.rotations.get(1).copied().unwrap_or(0),
                    ],
                )
                .inspect_err(|error| log::info!("CUDA shared textures unavailable: {error}"))
                .ok()
                .map(Self::Cuda)
            }
            #[cfg(target_os = "windows")]
            DecodeBackend::D3d11va if sizes.len() == 2 => {
                reco_core::interop::d3d11::D3d11StagingPool::new(gpu, sizes, 1, probe.pixel_format)
                    .inspect_err(|error| log::info!("D3D11 shared textures unavailable: {error}"))
                    .ok()?;
                crate::ffmpeg::decoder::create_shared_hw_device()
                    .filter(|device| device.backend() == DecodeBackend::D3d11va)
                    .map(|device| Self::D3d11(std::sync::Mutex::new(device)))
            }
            #[cfg(target_os = "macos")]
            DecodeBackend::VideoToolbox if matches!(sizes.as_slice(), [left, right] if left == right) => {
                Some(Self::VideoToolbox)
            }
            _ => {
                let _ = (gpu, sizes);
                None
            }
        }
    }

    pub(super) fn is_host(&self) -> bool {
        matches!(self, Self::Host { .. })
    }

    pub(super) fn mode(&self) -> &'static str {
        match self {
            Self::Host { .. } => "Host YUV420P",
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            Self::Cuda(_) => "GPU zero-copy (CUDA/Vulkan)",
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            Self::VideoToolbox => "Metal zero-copy (VideoToolbox)",
            #[cfg(all(feature = "gpu", target_os = "windows"))]
            Self::D3d11(_) => "D3D11VA zero-copy",
        }
    }

    fn open_decoder(&self, input: &InputPath) -> Result<VideoDecoder, DecodeError> {
        match self {
            Self::Host {
                software_decode: true,
            } => VideoDecoder::open_input_software(input),
            #[cfg(all(feature = "gpu", target_os = "windows"))]
            Self::D3d11(device) => {
                let shared = device.lock().unwrap().new_ref();
                VideoDecoder::open_input_with_shared_device(input, &shared)
            }
            _ => VideoDecoder::open_input(input),
        }
    }

    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "decode_file_frame")
    )]
    fn next(&self, decoder: &mut VideoDecoder) -> Result<bool, DecodeError> {
        if !decoder.receive_frame()? {
            return Ok(false);
        }
        #[cfg(all(
            feature = "gpu",
            any(target_os = "linux", target_os = "windows", target_os = "macos")
        ))]
        {
            use crate::ffmpeg::decoder::DecodeBackend;
            use ffmpeg_next::format::Pixel;
            match self {
                #[cfg(target_os = "linux")]
                Self::Cuda(_) => decoder.require_native(DecodeBackend::Cuda, Pixel::CUDA)?,
                #[cfg(target_os = "windows")]
                Self::D3d11(_) => decoder.require_native(DecodeBackend::D3d11va, Pixel::D3D11)?,
                #[cfg(target_os = "macos")]
                Self::VideoToolbox => {
                    decoder.require_native(DecodeBackend::VideoToolbox, Pixel::VIDEOTOOLBOX)?
                }
                _ => {}
            }
        }
        Ok(true)
    }
}

#[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "macos")))]
fn supports_native_planes(
    features: reco_core::wgpu::Features,
    format: reco_core::render::renderer::GpuPixelFormat,
) -> bool {
    features
        .contains(format.y_format().required_features() | format.uv_format().required_features())
}

type Stage<T> = fn(&Backend, &mut VideoDecoder, usize, &Cancel) -> Result<Option<T>, DecodeError>;

pub(super) fn camera_offset(count: usize, camera: usize, offset: i64) -> u64 {
    if count == 2 && camera == usize::from(offset > 0) {
        offset.unsigned_abs()
    } else {
        0
    }
}

struct Input {
    path: InputPath,
    offset: u64,
    verified: AtomicU64,
}

pub(super) struct DecodeInputs {
    pub(super) backend: Backend,
    cameras: Vec<Input>,
}

impl DecodeInputs {
    pub(super) fn new(inputs: &[InputPath], offset: i64, backend: Backend) -> Self {
        Self {
            backend,
            cameras: inputs
                .iter()
                .enumerate()
                .map(|(camera, path)| Input {
                    path: path.clone(),
                    offset: camera_offset(inputs.len(), camera, offset),
                    verified: AtomicU64::new(0),
                })
                .collect(),
        }
    }

    pub(super) fn run(
        self: Arc<Self>,
        target: u64,
        tx: &SyncSender<Message<SourceFrame>>,
        stop: &Cancel,
    ) -> Result<(), SourceError> {
        match &self.backend {
            Backend::Host { .. } => self.collect(
                target,
                tx,
                stop,
                |_, decoder, _, _| {
                    let frame = decoder.extract_yuv()?;
                    Ok(Some(Arc::new(Yuv420pData {
                        size: (frame.width, frame.height),
                        y: frame.y,
                        u: frame.u,
                        v: frame.v,
                    })))
                },
                FrameSet::Yuv420p,
            ),
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            Backend::Cuda(_) => self.collect(
                target,
                tx,
                stop,
                |backend, decoder, camera, stop| {
                    let Backend::Cuda(pools) = backend else {
                        unreachable!()
                    };
                    let Some(mut lease) = pools[camera].acquire(&stop.signal) else {
                        return Ok(None);
                    };
                    crate::zero_copy::cuda::stage(&decoder.extract_gpu_frame()?, &mut lease)?;
                    Ok(Some(lease))
                },
                FrameSet::GpuResident,
            ),
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            Backend::VideoToolbox => self.collect(
                target,
                tx,
                stop,
                |_, decoder, _, _| {
                    let frame = decoder.extract_vt_frame()?;
                    // SAFETY: FFmpeg owns this buffer until the next receive call.
                    Ok(Some(unsafe {
                        RetainedCVPixelBuffer::retain(frame.cv_pixel_buffer)
                    }))
                },
                FrameSet::MetalResident,
            ),
            #[cfg(all(feature = "gpu", target_os = "windows"))]
            Backend::D3d11(_) => self.collect(
                target,
                tx,
                stop,
                |_, decoder, _, _| {
                    let frame = decoder.extract_d3d11_frame()?;
                    // SAFETY: the retained AVFrame pins this texture slice.
                    Ok(Some(unsafe {
                        D3d11CameraFrame::from_raw(frame.texture, frame.array_slice, frame)
                    }))
                },
                FrameSet::D3d11Resident,
            ),
        }
    }

    fn collect<T: Send + 'static>(
        self: &Arc<Self>,
        target: u64,
        tx: &SyncSender<Message<SourceFrame>>,
        stop: &Cancel,
        stage: Stage<T>,
        assemble: fn(Vec<T>) -> FrameSet,
    ) -> Result<(), SourceError> {
        // Take the fast path only when every camera can reach the aligned target.
        // Otherwise walk collection boundaries so a short camera's EOF never
        // hides an error or exposes a later error from the longer camera.
        let fast = target != 0
            && self.cameras.iter().all(|camera| {
                target
                    .checked_add(camera.offset)
                    .is_some_and(|frame| frame < camera.verified.load(Ordering::Relaxed))
            });
        let mut cameras = Cameras::new(stop);
        for index in 0..self.cameras.len() {
            if stop.is_cancelled() {
                return Ok(());
            }
            let inputs = self.clone();
            cameras.spawn(index, move |tx, stop| {
                inputs.decode(index, target, fast, tx, stop, stage)
            })?;
        }
        cameras.collect(if fast { 0 } else { target }, tx, |frames| {
            SourceFrame::untimed(assemble(frames))
        })
    }

    fn decode<T>(
        &self,
        index: usize,
        target: u64,
        fast: bool,
        tx: &Sender<Message<Option<T>>>,
        stop: &Cancel,
        stage: Stage<T>,
    ) -> Result<(), DecodeError> {
        let input = &self.cameras[index];
        let open = || self.backend.open_decoder(&input.path);
        let mut decoder = open()?;
        log::info!(
            "Camera {index} decoder: {} ({}x{})",
            decoder.backend(),
            decoder.width(),
            decoder.height()
        );
        let rate = match input.path {
            InputPath::Single(_) => decoder.zero_origin_frame_rate(),
            InputPath::Chained(_) => None,
        };
        let mut position = 0u64;
        let mut offset = input.offset;
        let mut discard = target;
        let mut ready = false;
        if fast {
            let frame = target + offset;
            ready = rate
                .and_then(|rate| decoder.frame_grid_pts(frame, rate))
                .is_some_and(|pts| self.seek_grid(&mut decoder, pts, stop).unwrap_or(false));
            if ready {
                offset = 0;
            } else {
                if stop.is_cancelled() {
                    return Ok(());
                }
                decoder = open()?;
                // The other cameras already start at the target in this generation.
                offset += target;
            }
            discard = 0;
        }
        while !stop.is_cancelled() {
            if !ready && !self.backend.next(&mut decoder)? {
                break;
            }
            ready = false;
            let frame = if offset > 0 || discard > 0 {
                None
            } else {
                let Some(frame) = stage(&self.backend, &mut decoder, index, stop)? else {
                    break;
                };
                Some(frame)
            };
            if !fast
                && input.verified.load(Ordering::Relaxed) == position
                && rate
                    .and_then(|rate| decoder.frame_grid_pts(position, rate))
                    .is_some_and(|pts| decoder.decoded_pts() == Some(pts))
            {
                input.verified.store(position + 1, Ordering::Relaxed);
            }
            position = position.saturating_add(1);
            if offset > 0 {
                offset -= 1;
                continue;
            }
            discard = discard.saturating_sub(1);
            if tx.send(Ok(Some(frame))).is_err() {
                break;
            }
        }
        Ok(())
    }

    fn seek_grid(
        &self,
        decoder: &mut VideoDecoder,
        target: i64,
        stop: &Cancel,
    ) -> Result<bool, DecodeError> {
        decoder.seek_stream_pts(target)?;
        while !stop.is_cancelled() && self.backend.next(decoder)? {
            match decoder.decoded_pts() {
                Some(pts) if pts < target => continue,
                pts => return Ok(pts == Some(target)),
            }
        }
        Ok(false)
    }
}

#[cfg(all(test, feature = "gpu", any(target_os = "linux", target_os = "macos")))]
mod tests {
    use super::supports_native_planes;
    use reco_core::{render::renderer::GpuPixelFormat, wgpu::Features};

    #[test]
    fn native_p010_planes_require_16bit_norm_on_the_device() {
        assert!(supports_native_planes(
            Features::empty(),
            GpuPixelFormat::Nv12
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
