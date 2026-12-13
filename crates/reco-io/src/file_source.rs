//! Seekable file decoding with host and native frame delivery.

use std::sync::{Arc, mpsc::TryRecvError};

use reco_core::calibration::FrameSync;
use reco_core::render::color::YuvMatrix;
use reco_core::source::{FrameSource, SourceError, SourceFrame, SourceInfo};

use crate::adapters::probe_recordings_with_first;
use crate::decode_stream::{self, Message, Restartable};
use crate::decoder_cleanup::DecoderTask;
use crate::ffmpeg::{
    ColorMetadata,
    decoder::{DecodeBackend, VideoDecoder},
};
use crate::{DecoderCleanup, FileInput};

mod decode;
use decode::{Backend, DecodeInputs};

#[cfg(all(test, feature = "gpu", any(target_os = "windows", target_os = "macos")))]
mod native_tests;
#[cfg(test)]
mod tests;
#[cfg(all(test, feature = "gpu", target_os = "windows"))]
mod windows_tests;

/// Camera-ordered video frames from a file or a chain of recordings.
///
/// # Timeline
///
/// Frame zero is the first complete aligned set. With exactly two cameras,
/// [`FrameSync`] aligns camera 1 to camera 0: a positive sync offset discards
/// leading frames from camera 1, a negative offset discards them from camera 0,
/// and a non-zero relative clock drift slips camera 1 by dropping or repeating
/// a frame whenever `aligned_frame * drift_ppm / 1e6` crosses ±0.5, ±1.5, ...
/// while keeping camera 0 as the unslipped reference timeline. Offset and drift
/// are ignored for all other camera counts. Frame-count metadata is an estimate.
///
/// Seeking schedules an absolute aligned frame number. A short forward host
/// seek may reuse queued frames. Other seeks disconnect the old output and
/// cancel the old generation. Only the latest pending replacement runs, and
/// its decoders open after all previous child receivers have been disconnected
/// and all previous workers have exited. The caller never opens or joins a
/// decoder during seek. An in-flight native call may delay the replacement.
///
/// Workers jump directly to a keyframe for seekable inputs. For containers
/// with a complete per-frame index (such as MP4/MOV/AVI without discarded
/// edit-list frames), workers seek by keyframe index and count exact frame
/// ordinals, handling VFR jitter, timestamp discontinuities, non-zero
/// `start_time`, and open-GOP leading frames. Other seekable containers seek
/// by stream timestamp anchored to the stream's `start_time` with overshoot
/// recovery. Non-seekable inputs and streams without usable seek metadata fall
/// back to sequential decoding from frame zero and discard before staging.
///
/// # Reads and cancellation
///
/// Blocking reads wait for the next requested frame. Polling inspects at most
/// one queued set, including a forward-seek discard. Only explicit EOF sets
/// exhaustion. An error, including an unexpected disconnect, stays visible
/// to both read modes until a new seek. EOF from one camera cannot hide an
/// error at that collection boundary. Pausing means stopping reads. Bounded
/// queues apply backpressure. Native probing may decode one frame per input
/// at open. The delivery workers start on the first read.
///
/// Dropping the source disconnects the output and cancels the workers. It
/// then joins them unless cleanup was transferred to a live
/// [DecoderCleanup](crate::DecoderCleanup) scope.
///
/// # Native ownership
///
/// - Linux CUDA/Vulkan uses one slot pool per camera for the source's
///   lifetime. A worker acquires an exclusive lease before staging. Cancelling
///   a slot wait wakes the worker even when the consumer holds every lease.
///   Queued frames, partial sets and failed sends return their slots on drop.
///   A lease held through GPU completion keeps its slot unavailable across
///   seeks, and the source can close while that lease is alive.
/// - Windows D3D11VA/DX12 uses one device across cameras, segments and seeks.
///   The shared device preserves FFmpeg's first-frame initialization gate and
///   staging synchronizes access to the immediate context. A retained AVFrame
///   pins each slice through staging. Stereo input may have per-camera extents
///   and must share a supported pixel format.
/// - macOS VideoToolbox/Metal retains each CVPixelBuffer before the next
///   decode call. Cancelling drops unused queued references. Automatic native
///   selection requires stereo of equal extents and a common pixel format.
pub struct FileSource {
    // Disconnect the stream before joining its coordinator.
    stream: Option<Restartable<SourceFrame>>,
    cleanup: DecoderTask,
    inputs: Arc<DecodeInputs>,
    probe: Probe,
    current_frame: u64,
    target: u64,
    terminal: Option<Result<(), SourceError>>,
}

fn frame_set_count(segments: &[Option<Vec<u64>>], sync: FrameSync) -> Option<u64> {
    if segments.is_empty() {
        return None;
    }
    let mut totals = Vec::with_capacity(segments.len());
    for counts in segments {
        let total = counts
            .as_ref()?
            .iter()
            .try_fold(0u64, |sum, count| sum.checked_add(*count))?;
        totals.push(total);
    }
    if totals.len() == 2 {
        Some(sync.aligned_frame_count(totals[0], totals[1]))
    } else {
        totals.into_iter().min()
    }
}

/// Keep a common source clock only when every camera has usable, compatible timing.
fn merge_frame_rate(
    info: &mut SourceInfo,
    rate: Option<ffmpeg_next::Rational>,
    path: &std::path::Path,
) -> Result<(), SourceError> {
    match (info.fps_rational, rate) {
        (Some(_), Some(rate)) => {
            let fps = rate.0 as f64 / rate.1 as f64;
            // Permit nominal-rate rounding (30000/1001 vs 30), not camera drift (25 vs 30).
            if (fps - info.fps).abs() > 0.5 {
                return Err(SourceError::Init {
                    path: path.display().to_string(),
                    reason: format!(
                        "frame rate mismatch: this input is {fps:.2} fps but the first input is {:.2} fps; record all cameras at the same frame rate",
                        info.fps
                    ),
                });
            }
        }
        _ => {
            info.fps = 0.0;
            info.fps_rational = None;
        }
    }
    Ok(())
}

struct Probe {
    info: SourceInfo,
    backend: DecodeBackend,
    full_range: bool,
    color: ColorMetadata,
    matrix: YuvMatrix,
    rotations: Vec<i32>,
    camera_fps: Vec<Option<f64>>,
    counts: Vec<Option<Vec<u64>>>,
    exact_counts: Vec<Vec<Option<u64>>>,
    seekable: Vec<bool>,
    #[cfg(feature = "gpu")]
    pixel_format: reco_core::render::renderer::GpuPixelFormat,
    #[cfg(feature = "gpu")]
    native_eligible: bool,
}

impl Probe {
    fn open(
        inputs: &[FileInput],
        sync: FrameSync,
        software: bool,
        #[cfg(feature = "gpu")] gpu: Option<&reco_core::gpu::GpuContext>,
    ) -> Result<Self, SourceError> {
        let Some(first) = inputs.first() else {
            return Err(SourceError::Init {
                path: "(none)".into(),
                reason: "at least one input video is required".into(),
            });
        };
        for input in inputs {
            if input.is_empty() {
                return Err(SourceError::Init {
                    path: "(none)".into(),
                    reason: "a chained camera input requires at least one recording".into(),
                });
            }
            reco_core::source::validate_input_path(input.first())?;
        }

        let open = |input: &FileInput| {
            VideoDecoder::open_input_probe(input, software).map_err(|error| SourceError::Init {
                path: input.first().display().to_string(),
                reason: error.to_string(),
            })
        };
        let decoder = open(first)?;
        let mut first_segments = Vec::with_capacity(inputs.len());
        first_segments.push(decoder.recording_metadata().ok());
        let mut seekable = Vec::with_capacity(inputs.len());
        seekable.push(decoder.is_seekable());
        let fps_rational = decoder.frame_rate().map(|rate| (rate.0, rate.1));
        let mut camera_fps = vec![fps_rational.map(|(num, den)| f64::from(num) / f64::from(den))];
        let mut sizes = vec![(decoder.width(), decoder.height())];
        let mut info = SourceInfo {
            layout: reco_core::source::StreamLayout::separate(sizes.clone()),
            fps: fps_rational.map_or(0.0, |(num, den)| f64::from(num) / f64::from(den)),
            fps_rational,
            total_frames: None,
        };
        let backend = decoder.backend();
        let full_range = decoder.is_full_range();
        let mut rotations = vec![decoder.rotation()];
        let mut colors = vec![decoder.color_metadata()];
        #[cfg(feature = "gpu")]
        let pixel_format = decoder.pixel_format();
        #[cfg(feature = "gpu")]
        let mut native_eligible = {
            let mut decoder = decoder;
            gpu.is_some_and(|gpu| probe_camera_native(&mut decoder, gpu, pixel_format, 0))
        };
        #[cfg(not(feature = "gpu"))]
        drop(decoder);

        for (index, input) in inputs[1..].iter().enumerate() {
            let _ = index;
            let decoder = open(input)?;
            if decoder.is_full_range() != full_range {
                return Err(SourceError::Init {
                    path: input.first().display().to_string(),
                    reason: "camera color ranges differ; mixed full-range and limited-range inputs are not supported".into(),
                });
            }
            let rate = decoder.frame_rate();
            merge_frame_rate(&mut info, rate, input.first())?;
            camera_fps.push(rate.map(|r| f64::from(r.0) / f64::from(r.1)));
            first_segments.push(decoder.recording_metadata().ok());
            seekable.push(decoder.is_seekable());
            sizes.push((decoder.width(), decoder.height()));
            info.layout = reco_core::source::StreamLayout::separate(sizes.clone());
            rotations.push(decoder.rotation());
            colors.push(decoder.color_metadata());
            #[cfg(feature = "gpu")]
            {
                let mut decoder = decoder;
                native_eligible = native_eligible
                    && decoder.backend() == backend
                    && decoder.pixel_format() == pixel_format
                    && gpu.is_some_and(|gpu| {
                        probe_camera_native(&mut decoder, gpu, pixel_format, index + 1)
                    });
            }
        }
        let probed = probe_recordings_with_first(inputs, &first_segments);
        for warning in probed.reports.iter().flat_map(|report| &report.warnings) {
            log::warn!("{warning}");
        }
        info.total_frames = frame_set_count(&probed.counts, sync);
        let (color, matrix) =
            ColorMetadata::reconcile(&colors).map_err(|reason| SourceError::Init {
                path: first.first().display().to_string(),
                reason,
            })?;
        Ok(Self {
            info,
            backend,
            full_range,
            color,
            matrix,
            rotations,
            camera_fps,
            counts: probed.counts,
            exact_counts: probed.exact_counts,
            seekable,
            #[cfg(feature = "gpu")]
            pixel_format,
            #[cfg(feature = "gpu")]
            native_eligible,
        })
    }
}

#[cfg(feature = "gpu")]
fn probe_camera_native(
    decoder: &mut VideoDecoder,
    gpu: &reco_core::gpu::GpuContext,
    pixel_format: reco_core::render::renderer::GpuPixelFormat,
    camera: usize,
) -> bool {
    let backend = decoder.backend();
    let gpu_ready = match backend {
        #[cfg(target_os = "linux")]
        DecodeBackend::Cuda => gpu.supports_cuda_zero_copy(),
        #[cfg(target_os = "linux")]
        DecodeBackend::Vaapi => gpu.supports_dmabuf_zero_copy(),
        _ => gpu.supports_zero_copy(),
    };
    if !gpu_ready || !decoder.probe_native_file_frames() {
        return false;
    }
    #[cfg(target_os = "linux")]
    if backend == DecodeBackend::Vaapi {
        let frame = match decoder.extract_hw_frame() {
            Ok(crate::ffmpeg::decoder::HwFrame::Vaapi(vaapi)) => vaapi.frame,
            Ok(_) => return false,
            Err(error) => {
                log::info!(
                    "VAAPI DRM_PRIME probe failed for camera {camera} ({error}); falling back to host"
                );
                return false;
            }
        };
        let expected_sample = match pixel_format {
            reco_core::render::renderer::GpuPixelFormat::Nv12 => {
                reco_core::render::color::YuvSampleFormat::Unorm8
            }
            reco_core::render::renderer::GpuPixelFormat::P010 => {
                reco_core::render::color::YuvSampleFormat::P010
            }
            _ => return false,
        };
        if frame.info().sample_format != expected_sample {
            log::info!(
                "VAAPI camera {camera} sample format {:?} does not match expected {:?}; falling back to host",
                frame.info().sample_format,
                expected_sample
            );
            return false;
        }
        if let Err(error) = reco_core::interop::dmabuf::probe_dmabuf_import(gpu, frame.info()) {
            log::info!(
                "VAAPI DMA-BUF Vulkan probe failed for camera {camera} ({error}); falling back to host"
            );
            return false;
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (pixel_format, camera);
    true
}

impl FileSource {
    /// Probe and open host YUV420P delivery for one or more cameras.
    ///
    /// With hardware decoding available, the decoder transfers its frames
    /// to host memory. Set `software_decode` to decode entirely on the CPU.
    pub fn open_host(
        inputs: &[FileInput],
        sync: FrameSync,
        software_decode: bool,
    ) -> Result<Self, SourceError> {
        let probe = Probe::open(
            inputs,
            sync,
            software_decode,
            #[cfg(feature = "gpu")]
            None,
        )?;
        Ok(Self::new(
            inputs,
            sync,
            probe,
            Backend::Host { software_decode },
        ))
    }

    /// Probe and select native zero-copy delivery for the supplied GPU and inputs.
    ///
    /// Falls back to host YUV420P at open when interop is unavailable or a
    /// camera's first recording cannot start native decode. Delivery mode stays
    /// fixed for the lifetime of the source, including across later segments.
    #[cfg(feature = "gpu")]
    pub fn open(
        inputs: &[FileInput],
        gpu: &reco_core::gpu::GpuContext,
        sync: FrameSync,
    ) -> Result<Self, SourceError> {
        let probe = Probe::open(inputs, sync, false, Some(gpu))?;
        let backend = Backend::native(gpu, &probe).unwrap_or(Backend::Host {
            software_decode: false,
        });
        Ok(Self::new(inputs, sync, probe, backend))
    }

    fn new(inputs: &[FileInput], sync: FrameSync, probe: Probe, backend: Backend) -> Self {
        log::info!(
            "FileSource: {} ({:?})",
            backend.mode(),
            probe.info.stream_sizes()
        );
        Self {
            stream: None,
            cleanup: DecoderTask::default(),
            inputs: Arc::new(DecodeInputs::new(
                inputs,
                sync,
                backend,
                &probe.seekable,
                &probe.exact_counts,
                probe.info.stream_sizes(),
                &probe.rotations,
                #[cfg(feature = "gpu")]
                Some(probe.pixel_format),
            )),
            probe,
            current_frame: 0,
            target: 0,
            terminal: None,
        }
    }

    /// Whether every underlying input stream supports container seeking.
    pub(crate) fn is_seekable(&self) -> bool {
        self.probe.seekable.iter().all(|&s| s)
    }

    /// The decode backend selected during input probing.
    pub fn decode_backend(&self) -> DecodeBackend {
        self.probe.backend
    }

    /// Human-readable description of the selected delivery path.
    pub fn decode_mode(&self) -> &'static str {
        self.inputs.backend.mode()
    }

    /// Reconciled source colourimetry metadata across all cameras.
    pub fn color_metadata(&self) -> ColorMetadata {
        self.probe.color
    }

    /// Stream rotation in degrees, or zero if this camera is absent.
    pub fn rotation(&self, camera: reco_core::geometry::CameraIndex) -> i32 {
        self.probe.rotations.get(camera).copied().unwrap_or(0)
    }

    /// Probed frame rate for `camera`, preserving per-camera nominal differences
    /// (such as `30` vs `30000/1001`) for audio window origin conversion.
    pub(crate) fn camera_fps(&self, camera: usize) -> Option<f64> {
        self.probe.camera_fps.get(camera).copied().flatten()
    }

    /// Cached per-recording frame-count estimates for a camera, before synchronization.
    ///
    /// Returns `None` if the camera is absent or any of its counts are unknown.
    pub fn segment_frame_counts(&self, camera: usize) -> Option<&[u64]> {
        self.probe.counts.get(camera)?.as_deref()
    }

    /// Transfer the decoder join to an interactive consumer's lifetime scope.
    ///
    /// With a live scope, dropping the source cancels the stream and leaves
    /// the wait to the scope. Otherwise the source joins its workers on drop.
    pub fn defer_cleanup(&mut self, cleanup: &DecoderCleanup) {
        self.cleanup.defer_to(cleanup);
    }

    fn ensure_started(&mut self) -> Result<(), SourceError> {
        if self.stream.is_none() {
            let inputs = self.inputs.clone();
            let target = self.target;
            let (stream, worker) = Restartable::new(move |tx, stop| inputs.run(target, tx, stop))?;
            self.cleanup.set_worker(worker);
            self.stream = Some(stream);
        }
        Ok(())
    }

    fn read(&mut self, blocking: bool) -> Message<SourceFrame> {
        if let Some(terminal) = &self.terminal {
            return terminal.clone().map(|_| None);
        }
        self.ensure_started()
            .inspect_err(|error| self.terminal = Some(Err(error.clone())))?;
        let stream = self.stream.as_ref().unwrap();
        loop {
            let result = if blocking {
                stream.receive()
            } else {
                match stream.try_receive() {
                    Ok(result) => result,
                    Err(TryRecvError::Empty) => return Ok(None),
                    Err(TryRecvError::Disconnected) => Err(decode_stream::disconnected()),
                }
            };
            let Some(frame) =
                result.inspect_err(|error| self.terminal = Some(Err(error.clone())))?
            else {
                self.terminal = Some(Ok(()));
                return Ok(None);
            };
            let index = self.current_frame;
            self.current_frame = self.current_frame.saturating_add(1);
            if index >= self.target {
                return Ok(Some(frame));
            }
            if !blocking {
                return Ok(None);
            }
        }
    }
}

impl crate::stacked_video::replay::ReplaySource for FileSource {
    fn replay_color_metadata(&self) -> ColorMetadata {
        self.color_metadata()
    }
}

impl FrameSource for FileSource {
    fn info(&self) -> SourceInfo {
        self.probe.info.clone()
    }

    fn total_frames(&self) -> Option<u64> {
        self.probe.info.total_frames
    }

    fn next_frame(&mut self) -> Message<SourceFrame> {
        self.read(true)
    }

    fn try_next_frame(&mut self) -> Message<SourceFrame> {
        self.read(false)
    }

    fn seek(&mut self, frame: u64) -> Result<(), SourceError> {
        self.target = frame;
        let short_forward = self.inputs.backend.is_host()
            && frame >= self.current_frame
            && frame - self.current_frame <= (self.probe.info.fps * 10.0) as u64;
        if let Some(stream) = &mut self.stream {
            if short_forward && self.terminal.is_none() {
                return Ok(());
            }
            let inputs = self.inputs.clone();
            stream.replace(move |tx, stop| inputs.run(frame, tx, stop));
        }
        self.current_frame = frame;
        self.terminal = None;
        Ok(())
    }

    fn is_exhausted(&self) -> bool {
        matches!(self.terminal, Some(Ok(())))
    }

    fn is_gpu_resident(&self) -> bool {
        !self.inputs.backend.is_host()
    }

    #[cfg(feature = "gpu")]
    fn gpu_pixel_format(&self) -> reco_core::render::renderer::GpuPixelFormat {
        self.probe.pixel_format
    }

    fn yuv_matrix(&self) -> YuvMatrix {
        self.probe.matrix
    }

    fn is_full_range(&self) -> bool {
        self.probe.full_range
    }

    fn camera_rotations(&self) -> Vec<i32> {
        self.probe.rotations.clone()
    }

    fn start_decoding(&mut self) {
        if self.terminal.is_none()
            && let Err(error) = self.ensure_started()
        {
            self.terminal = Some(Err(error));
        }
    }
}
