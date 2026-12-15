//! RTSP-over-TCP live multi-camera source powered by `live_sync`.
//!
//! Explicit per-input offsets map decoded media timestamps onto one common timeline;
//! connection order and packet arrival never fabricate synchronization. Direct opening
//! delivers shared host YUV420P frames; Linux GPU batch jobs can retain CUDA frames
//! through pairing and stage into CUDA/Vulkan slot pools without a host copy.

#[cfg(all(feature = "gpu", target_os = "linux"))]
mod native;
#[cfg(test)]
mod tests;
mod worker;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use reco_core::source::{FrameSet, FrameSource, SourceError, SourceFrame, SourceInfo, Yuv420pData};

use crate::ffmpeg::live_audio::LiveAudio;
use crate::live_sync::{Capture, GroupShared, PlayoutSync, PollStep, QueueMode, WorkerGroup};
use crate::source::{RtspConfig, RtspInput, validate_rtsp_url};

#[derive(Clone, Copy)]
struct Metadata {
    size: (u32, u32),
    full_range: bool,
    color_metadata: crate::ffmpeg::ColorMetadata,
    codec: Option<&'static str>,
    first_time_us: i64,
    first_arrived_us: i64,
    rotation: i32,
}

#[derive(Clone)]
enum Image {
    Host(Arc<Yuv420pData>),
    #[cfg(all(feature = "gpu", target_os = "linux"))]
    Cuda(Arc<crate::ffmpeg::decoder::GpuFrame>),
}

/// Camera-ordered RTSP video frames selected on one explicitly mapped media timeline.
pub struct RtspSource {
    workers: WorkerGroup<Image, Metadata>,
    interrupted: Arc<AtomicBool>,
    start: Instant,
    config: RtspConfig,
    info: SourceInfo,
    full_range: bool,
    matrix: reco_core::render::color::YuvMatrix,
    color_metadata: crate::ffmpeg::ColorMetadata,
    playout: PlayoutSync<Image>,
    #[cfg(all(feature = "gpu", target_os = "linux"))]
    native: Option<crate::zero_copy::NativeDelivery>,
    codecs: Vec<Option<&'static str>>,
    rotations: Vec<i32>,
    media_origin_us: i64,
    wall_shift_us: i64,
    last_read: Instant,
    audio: Option<LiveAudio>,
    exhausted: bool,
    failure: Option<SourceError>,
}

fn format_rtsp_open_summary(sizes: &[(u32, u32)], fps: (u32, u32), delivery_mode: &str) -> String {
    let stream_sizes = sizes
        .iter()
        .map(|(w, h)| format!("{w}x{h}"))
        .collect::<Vec<_>>()
        .join(", ");
    let fps_str = if fps.1 == 1 {
        format!("{}", fps.0)
    } else {
        format!("{:.2}", f64::from(fps.0) / f64::from(fps.1))
    };
    format!(
        "RtspSource opened: {} stream(s) [{stream_sizes}] @ {fps_str} fps, delivery={delivery_mode}",
        sizes.len()
    )
}

fn read_error(reason: impl ToString) -> SourceError {
    SourceError::Read {
        reason: reason.to_string(),
    }
}

fn elapsed_us(start: Instant) -> Result<i64, SourceError> {
    i64::try_from(start.elapsed().as_micros())
        .map_err(|_| read_error("RTSP running clock overflow"))
}

impl RtspSource {
    /// Open all camera inputs concurrently over RTSP/TCP and wait for one initial image per camera.
    pub fn open(
        inputs: Vec<RtspInput>,
        config: RtspConfig,
        interrupted: Arc<AtomicBool>,
    ) -> Result<Self, SourceError> {
        Self::open_with_audio(
            inputs,
            config,
            interrupted,
            None,
            #[cfg(feature = "gpu")]
            None,
        )
    }

    pub(crate) fn open_with_audio(
        inputs: Vec<RtspInput>,
        config: RtspConfig,
        interrupted: Arc<AtomicBool>,
        audio_camera: Option<usize>,
        #[cfg(feature = "gpu")] gpu: Option<&reco_core::gpu::GpuContext>,
    ) -> Result<Self, SourceError> {
        let invalid = |reason: &str| SourceError::Init {
            path: "RTSP capture".into(),
            reason: reason.into(),
        };
        if inputs.is_empty() || inputs.iter().any(|i| validate_rtsp_url(&i.url).is_err()) {
            return Err(invalid(
                "expected nonempty rtsp:// inputs without control characters",
            ));
        }
        if audio_camera.is_some_and(|c| c >= inputs.len()) {
            return Err(invalid("audio camera index exceeds the RTSP input count"));
        }
        if let Err(err) = config.validate() {
            return Err(invalid(&err.to_string()));
        }
        let playout = PlayoutSync::new(inputs.len(), config.synchronization, config.fps)?;
        if interrupted.load(Ordering::Relaxed) {
            return Err(invalid("RTSP opening cancelled"));
        }

        let start = Instant::now();
        let mut workers = WorkerGroup::<Image, Metadata>::new(
            inputs.len(),
            QueueMode::DropOldest(config.synchronization.capacity),
        );
        let audio_slot = Arc::new(Mutex::new(None::<LiveAudio>));
        #[cfg(all(feature = "gpu", target_os = "linux"))]
        let pre_negotiation_fallback: Option<&'static str> = if config.software_decode {
            Some("software decode requested")
        } else if !crate::ffmpeg::decoder::catalog::rtsp_zero_copy_supported_for_count(inputs.len())
        {
            Some("camera count unsupported")
        } else {
            match gpu {
                None => Some("no GPU context"),
                Some(g) if !g.supports_cuda_zero_copy() => {
                    Some("CUDA zero-copy unavailable on GPU")
                }
                Some(_) => None,
            }
        };
        #[cfg(all(feature = "gpu", target_os = "linux"))]
        let barrier = Arc::new(native::NativeBarrier::new(
            inputs.len(),
            pre_negotiation_fallback.is_none(),
            gpu.map_or_else(reco_core::wgpu::Features::empty, |g| g.device().features()),
        ));

        for (camera, input) in inputs.into_iter().enumerate() {
            let interrupted = interrupted.clone();
            let audio_target = (audio_camera == Some(camera)).then(|| audio_slot.clone());
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            let barrier = barrier.clone();
            workers.spawn(
                camera,
                format!("rtsp_{camera}"),
                "RTSP capture",
                move |handle| {
                    worker::decode(
                        camera,
                        input,
                        config,
                        audio_target,
                        handle,
                        interrupted,
                        start,
                        #[cfg(all(feature = "gpu", target_os = "linux"))]
                        barrier,
                    )
                },
            )?;
        }

        let metadata =
            workers.wait_metadata(start, config.open_timeout, &interrupted, "RTSP capture")?;
        let full_range = metadata[0].full_range;
        if metadata.iter().any(|m| m.full_range != full_range) {
            return Err(invalid("RTSP camera color ranges differ"));
        }
        let camera_colors: Vec<_> = metadata.iter().map(|m| m.color_metadata).collect();
        let (color_metadata, matrix) = crate::ffmpeg::ColorMetadata::reconcile(&camera_colors)
            .map_err(|reason| invalid(&reason))?;
        let sizes: Vec<_> = metadata.iter().map(|m| m.size).collect();
        let codecs: Vec<_> = metadata.iter().map(|m| m.codec).collect();
        let rotations: Vec<_> = metadata.iter().map(|m| m.rotation).collect();

        #[cfg(all(feature = "gpu", target_os = "linux"))]
        let native = match barrier.resolved() {
            Some(native::Layout::Cuda(format)) => Some(
                crate::zero_copy::NativeDelivery::select_rtsp(
                    gpu.unwrap(),
                    crate::ffmpeg::decoder::DecodeBackend::Cuda,
                    &sizes,
                    format,
                    reco_core::render::color::YuvColor {
                        matrix,
                        full_range,
                        transfer: color_metadata.transfer_kind(),
                        primaries: color_metadata.primaries_kind(),
                        ..Default::default()
                    },
                    &rotations,
                )
                .map_err(read_error)?,
            ),
            _ => None,
        };

        #[cfg(all(feature = "gpu", target_os = "linux"))]
        let delivery_mode = if native.is_some() {
            "CUDA zero-copy".to_string()
        } else {
            let reason =
                pre_negotiation_fallback.unwrap_or("decoder backend or pixel format incompatible");
            format!("host fallback ({reason})")
        };
        #[cfg(not(all(feature = "gpu", target_os = "linux")))]
        let delivery_mode = {
            let reason = if config.software_decode {
                "software decode requested"
            } else {
                #[cfg(feature = "gpu")]
                {
                    if gpu.is_none() {
                        "no GPU context"
                    } else {
                        "RTSP zero-copy unsupported on this platform"
                    }
                }
                #[cfg(not(feature = "gpu"))]
                {
                    "built without GPU support"
                }
            };
            format!("host fallback ({reason})")
        };

        let media_origin_us = metadata.iter().map(|m| m.first_time_us).min().unwrap();
        let shift = metadata
            .iter()
            .map(|m| {
                i128::from(m.first_time_us)
                    - i128::from(media_origin_us)
                    - i128::from(m.first_arrived_us)
            })
            .max()
            .unwrap();
        let wall_shift_us =
            i64::try_from(shift).map_err(|_| invalid("RTSP clock origin overflow"))?;

        log::info!(
            "{}",
            format_rtsp_open_summary(&sizes, config.fps, &delivery_mode)
        );

        Ok(Self {
            workers,
            interrupted,
            start,
            config,
            info: SourceInfo {
                layout: reco_core::source::StreamLayout::separate(sizes),
                fps: f64::from(config.fps.0) / f64::from(config.fps.1),
                fps_rational: Some((config.fps.0 as i32, config.fps.1 as i32)),
                total_frames: None,
            },
            full_range,
            matrix,
            color_metadata,
            playout,
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            native,
            codecs,
            rotations,
            media_origin_us,
            wall_shift_us,
            last_read: Instant::now(),
            audio: audio_slot.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            exhausted: false,
            failure: None,
        })
    }

    /// Cancel immediately on drop and retire worker joins into `cleanup`.
    pub fn defer_cleanup(&mut self, cleanup: &crate::DecoderCleanup) {
        self.workers.defer_cleanup(cleanup);
    }

    /// Reconciled source colourimetry metadata across all RTSP cameras.
    pub fn color_metadata(&self) -> crate::ffmpeg::ColorMetadata {
        self.color_metadata
    }

    pub(crate) fn audio(&self) -> Option<LiveAudio> {
        self.audio.clone()
    }

    /// Per-stream lowercase input video codec names probed from each RTSP camera.
    pub(crate) fn stream_codecs(&self) -> &[Option<&'static str>] {
        &self.codecs
    }

    pub(crate) fn decode_mode(&self) -> &'static str {
        #[cfg(all(feature = "gpu", target_os = "linux"))]
        if let Some(native) = &self.native {
            return native.rtsp_mode();
        }
        crate::ffmpeg::decoder::catalog::HOST_RTSP_MODE_LABEL
    }

    fn now_us(&self) -> Result<i64, SourceError> {
        elapsed_us(self.start)?
            .checked_add(self.wall_shift_us)
            .ok_or_else(|| read_error("RTSP running clock overflow"))
    }

    fn receive(
        &mut self,
        blocking: bool,
        mut resuming: bool,
    ) -> Result<Option<SourceFrame>, SourceError> {
        loop {
            let shared = self.workers.shared().clone();
            let mut state = shared.lock();
            GroupShared::check_errors(&state)?;
            if self.interrupted.load(Ordering::Relaxed) {
                self.exhausted = true;
                return Ok(None);
            }
            if self.playout.is_uninitialized() {
                // Establish common playout phase from discovery burst without shifting relative offsets.
                for item in state.cameras.iter().flat_map(|c| &c.queue) {
                    let arrived = item.arrived_us.unwrap_or(0);
                    let shift = i128::from(item.time_us)
                        - i128::from(self.media_origin_us)
                        - i128::from(arrived);
                    self.wall_shift_us = self.wall_shift_us.max(
                        i64::try_from(shift)
                            .map_err(|_| read_error("RTSP clock origin overflow"))?,
                    );
                }
            }
            let mut latest = None::<i64>;
            for (camera, slot) in state.cameras.iter_mut().enumerate() {
                while let Some(item) = slot.queue.pop_front() {
                    let time_us = item
                        .time_us
                        .checked_sub(self.media_origin_us)
                        .ok_or_else(|| read_error("RTSP mapped time overflow"))?;
                    let arrived = item
                        .arrived_us
                        .unwrap_or(0)
                        .checked_add(self.wall_shift_us)
                        .ok_or_else(|| read_error("RTSP receipt time overflow"))?;
                    latest = Some(latest.map_or(time_us, |last| last.max(time_us)));
                    self.playout
                        .push(camera, time_us, arrived.max(time_us), item.image)?;
                }
                if slot.terminal.is_some() {
                    self.playout.mark_ended(camera);
                }
            }
            if self.playout.is_drained() {
                self.exhausted = true;
                return Ok(None);
            }
            let now = self.now_us()?;
            match self.playout.poll(now, &mut resuming, latest, 10_000)? {
                PollStep::Ready(batch) => {
                    drop(state);
                    if let Some(audio) = &self.audio {
                        audio.set_origin(
                            self.media_origin_us
                                .checked_add(batch.origin_us)
                                .ok_or_else(|| read_error("RTSP audio clock origin overflow"))?,
                        );
                    }
                    return Ok(Some(SourceFrame {
                        pts_us: Some(batch.pts_us),
                        capture: Some(batch.capture),
                        images: self.deliver(batch.captures)?,
                    }));
                }
                PollStep::Wait(wait_us) => {
                    if !blocking {
                        return Ok(None);
                    }
                    drop(shared.wait_consumer(
                        state,
                        Duration::from_micros(wait_us.clamp(1, 10_000) as u64),
                    ));
                }
            }
        }
    }

    fn read(&mut self, blocking: bool) -> Result<Option<SourceFrame>, SourceError> {
        if let Some(err) = &self.failure {
            return Err(err.clone());
        }
        if self.exhausted {
            return Ok(None);
        }
        let interval_us =
            (1_000_000u64 * u64::from(self.config.fps.1)).div_ceil(u64::from(self.config.fps.0));
        let resuming = self.last_read.elapsed()
            > Duration::from_micros(interval_us.max(self.config.synchronization.wait_us as u64));
        self.last_read = Instant::now();
        let result = self.receive(blocking, resuming);
        match &result {
            Ok(None) if self.exhausted => self.workers.signal_stop(),
            Err(err) => {
                self.failure = Some(err.clone());
                self.workers.signal_stop();
            }
            Ok(_) => {}
        }
        result
    }

    fn deliver(&self, captures: Vec<Capture<Image>>) -> Result<FrameSet, SourceError> {
        #[cfg(all(feature = "gpu", target_os = "linux"))]
        if let Some(native) = &self.native {
            return native::stage_captures(native, &captures);
        }
        let images = captures
            .into_iter()
            .map(|c| match c.image {
                Image::Host(img) => Ok(img),
                #[cfg(all(feature = "gpu", target_os = "linux"))]
                Image::Cuda(_) => Err(read_error("RTSP host image residency changed")),
            })
            .collect::<Result<_, _>>()?;
        Ok(FrameSet::Yuv420p(images))
    }
}

impl crate::stacked_video::replay::ReplaySource for RtspSource {
    fn replay_color_metadata(&self) -> crate::ffmpeg::ColorMetadata {
        self.color_metadata()
    }
}

impl FrameSource for RtspSource {
    fn info(&self) -> SourceInfo {
        self.info.clone()
    }
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        self.read(true)
    }
    fn try_next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        if self.is_gpu_resident() {
            return Err(read_error(
                "native RTSP delivery requires session-driven processing",
            ));
        }
        self.read(false)
    }
    fn is_gpu_resident(&self) -> bool {
        #[cfg(all(feature = "gpu", target_os = "linux"))]
        return self.native.is_some();
        #[cfg(not(all(feature = "gpu", target_os = "linux")))]
        false
    }
    fn is_live(&self) -> bool {
        true
    }
    #[cfg(feature = "gpu")]
    fn gpu_pixel_formats(&self) -> Vec<reco_core::render::renderer::GpuPixelFormat> {
        #[cfg(target_os = "linux")]
        if let Some(native) = &self.native {
            return native.pixel_formats().to_vec();
        }
        vec![reco_core::render::renderer::GpuPixelFormat::Nv12; self.info.stream_count()]
    }
    fn camera_rotations(&self) -> Vec<i32> {
        self.rotations.clone()
    }
    fn yuv_matrix(&self) -> reco_core::render::color::YuvMatrix {
        self.matrix
    }
    fn is_full_range(&self) -> bool {
        self.full_range
    }
    fn yuv_color(&self) -> reco_core::render::color::YuvColor {
        reco_core::render::color::YuvColor {
            matrix: self.matrix,
            full_range: self.full_range,
            samples: self.sample_format(),
            transfer: self.color_metadata.transfer_kind(),
            primaries: self.color_metadata.primaries_kind(),
        }
    }
    fn is_exhausted(&self) -> bool {
        self.exhausted
    }
}
