//! Seekable file decoding with host and native frame delivery, single-owner
//! segment chaining, two-tier keyframe seek, and optional stacked-grid metadata.

use std::sync::{Arc, mpsc::TryRecvError};

use ffmpeg_next::Rational;
use reco_core::calibration::{FrameSync, PairingSchedule};
use reco_core::render::color::YuvMatrix;
use reco_core::source::{
    AnalysisFrame, FrameSource, SourceError, SourceFrame, SourceInfo, StreamLayout,
};

use crate::decode_stream::{self, Message, Restartable};
use crate::decoder_cleanup::DecoderTask;
use crate::ffmpeg::{
    ColorMetadata,
    decoder::{DecodeBackend, VideoDecoder},
};
use crate::{DecoderCleanup, FileInput};

pub(crate) mod decode;
use decode::{Backend, DecodeInputs, HostFormat};

#[cfg(all(test, feature = "gpu", any(target_os = "windows", target_os = "macos")))]
mod native_tests;
#[cfg(test)]
pub(crate) mod tests;
#[cfg(all(test, feature = "gpu", target_os = "windows"))]
mod windows_tests;

/// Grid geometry for a single frame-packed stacked video file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackedGrid {
    /// Number of tile rows in the packed frame.
    pub rows: u32,
    /// Number of tile columns in the packed frame.
    pub cols: u32,
    /// Number of logical cameras (`1..=rows * cols`, row-major order).
    pub cameras: usize,
}

/// Live handle for resolving the per-camera input codecs actually consumed by a [`FileSource`].
pub(crate) struct FileCodecsTracker {
    inputs: Arc<DecodeInputs>,
    fallback: Vec<Option<&'static str>>,
}

impl FileCodecsTracker {
    pub(crate) fn resolve(&self) -> Vec<Option<String>> {
        self.inputs.resolved_codecs(&self.fallback)
    }
}

/// Camera-ordered video frames from local files, chained recordings, or a
/// frame-packed stacked video file.
///
/// Owns per-camera `SegmentChain` traversal, two-tier keyframe seeking
/// (indexed `AVIndexEntry` exact ordinal seek + timestamp seek with overshoot
/// recovery + sequential fallback), stereo [`FrameSync`] drift-slip pairing,
/// and [`DecoderCleanup`] lifecycle transfer.
pub struct FileSource {
    // Disconnect the stream before joining its coordinator.
    stream: Option<Restartable<AnalysisFrame>>,
    packet_ring: Option<crate::packet_ring::DualCursorRing>,
    cleanup: DecoderTask,
    inputs: Arc<DecodeInputs>,
    probe: Probe,
    current_frame: u64,
    target: u64,
    exact_start: bool,
    analysis_stride: usize,
    stream_analysis_stride: usize,
    terminal: Option<Result<(), SourceError>>,
}

fn frame_set_count(segments: &[Option<Vec<u64>>], schedule: &PairingSchedule) -> Option<u64> {
    if segments.is_empty() {
        return None;
    }
    let mut totals = Vec::with_capacity(segments.len());
    for counts in segments {
        let total = counts
            .as_ref()?
            .iter()
            .try_fold(0u64, |sum, c| sum.checked_add(*c))?;
        totals.push(total);
    }
    Some(schedule.aligned_frame_count(&totals))
}

fn frame_rate_mismatch(
    known: &mut Option<(Rational, Rational)>,
    rate: Option<Rational>,
) -> Option<String> {
    let rate = rate.filter(|r| r.0 > 0 && r.1 > 0)?;
    // Comparing extrema covers every pair, even with unknown chapters between them.
    let (low, high) = known.get_or_insert((rate, rate));
    if rate < *low {
        *low = rate;
    }
    if rate > *high {
        *high = rate;
    }
    // Keep the inclusive half-fps boundary exact even for decimal rates.
    let difference =
        i128::from(high.0) * i128::from(low.1) - i128::from(low.0) * i128::from(high.1);
    (2 * difference > i128::from(low.1) * i128::from(high.1)).then(|| {
        format!(
            "frame rate mismatch: inputs range from {:.2} to {:.2} fps; record all cameras at the same frame rate",
            f64::from(*low), f64::from(*high)
        )
    })
}

struct Probe {
    info: SourceInfo,
    backend: DecodeBackend,
    camera_backends: Vec<DecodeBackend>,
    #[cfg(feature = "gpu")]
    camera_is_chained: Vec<bool>,
    #[cfg(feature = "gpu")]
    hw_allowed: bool,
    #[cfg(feature = "gpu")]
    camera_supports_hw: Vec<bool>,
    #[cfg(feature = "gpu")]
    camera_hw_pool_info: Vec<Option<(usize, usize)>>,
    #[cfg(feature = "gpu")]
    any_hw_decoder: bool,
    full_range: bool,
    color: ColorMetadata,
    matrix: YuvMatrix,
    rotations: Vec<i32>,
    schedule: PairingSchedule,
    counts: Vec<Option<Vec<u64>>>,
    exact_counts: Vec<Vec<Option<u64>>>,
    seekable: Vec<bool>,
    is_10bit: Vec<bool>,
    codecs: Vec<Option<&'static str>>,
    host_nv12: Vec<bool>,
    #[cfg(feature = "gpu")]
    pixel_formats: Vec<reco_core::render::renderer::GpuPixelFormat>,
    #[cfg(feature = "gpu")]
    native_fallback_reason: Option<String>,
    #[cfg(feature = "gpu")]
    hw_decode_failed: bool,
}

impl Probe {
    fn all_10bit(&self) -> bool {
        !self.is_10bit.is_empty() && self.is_10bit.iter().all(|&b| b)
    }

    fn all_host_nv12(&self) -> bool {
        !self.host_nv12.is_empty() && self.host_nv12.iter().all(|&b| b)
    }

    /// Resolve homogeneous host pixel format when native GPU delivery is unused or unavailable.
    ///
    /// Mixed 10-bit + 8-bit host fallback stays on `HostFormat::Yuv420p` so CPU stitching,
    /// host `FrameSet` variants, and replay writers remain homogeneous; native GPU delivery
    /// preserves per-camera `P010` + `Nv12` directly without CPU 10->8 conversion.
    fn host_format(&self, allow_p010: bool) -> HostFormat {
        if allow_p010 && self.all_10bit() {
            HostFormat::P010
        } else if self.all_host_nv12() {
            HostFormat::Nv12
        } else {
            HostFormat::Yuv420p
        }
    }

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
            crate::source::validate_input_path(input.first())?;
        }

        let hw_target = resolve_hw_decode_target(
            software,
            #[cfg(feature = "gpu")]
            gpu,
        );

        let open_first = |input: &FileInput| {
            VideoDecoder::open_with_options(input.first(), None, software, hw_target).map_err(
                |error| SourceError::Init {
                    path: input.first().display().to_string(),
                    reason: error.to_string(),
                },
            )
        };

        let mut decoder = open_first(first)?;
        let mut first_segments = Vec::with_capacity(inputs.len());
        first_segments.push(decoder.recording_metadata().ok());
        let mut seekable = Vec::with_capacity(inputs.len());
        seekable.push(decoder.is_seekable());
        let mut sizes = vec![(decoder.width(), decoder.height())];
        let backend = decoder.backend();
        let mut camera_backends = Vec::with_capacity(inputs.len());
        camera_backends.push(backend);
        #[cfg(feature = "gpu")]
        let mut camera_is_chained = Vec::with_capacity(inputs.len());
        #[cfg(feature = "gpu")]
        camera_is_chained.push(first.is_chained());
        #[cfg(feature = "gpu")]
        let mut camera_supports_hw = Vec::with_capacity(inputs.len());
        #[cfg(feature = "gpu")]
        let first_supports_hw = decoder.supports_hw_backend();
        #[cfg(feature = "gpu")]
        camera_supports_hw.push(first_supports_hw);
        #[cfg(feature = "gpu")]
        let mut camera_hw_pool_info = Vec::with_capacity(inputs.len());
        #[cfg(feature = "gpu")]
        let mut any_hw_decoder = first_supports_hw;
        let full_range = decoder.is_full_range();
        let mut rotations = vec![decoder.rotation()];
        let mut is_10bit = Vec::with_capacity(inputs.len());
        is_10bit.push(decoder.is_10bit());
        let mut codecs = Vec::with_capacity(inputs.len());
        codecs.push(decoder.codec_name());
        let mut host_nv12 = Vec::with_capacity(inputs.len());
        host_nv12.push(decoder.prefers_host_nv12());
        #[cfg(feature = "gpu")]
        let first_pixel_format = decoder.pixel_format();
        #[cfg(feature = "gpu")]
        let mut pixel_formats = Vec::with_capacity(inputs.len());
        #[cfg(feature = "gpu")]
        pixel_formats.push(first_pixel_format);
        #[cfg(feature = "gpu")]
        let (mut native_fallback_reason, mut hw_decode_failed) = {
            let (reason, failed) = probe_camera_hw_or_native(
                &mut decoder,
                gpu,
                first_pixel_format,
                0,
                software,
                first_supports_hw,
                true,
            );
            camera_hw_pool_info.push(decoder.hw_frames_pool_info());
            (reason, failed)
        };
        drop(decoder);

        for (index, input) in inputs[1..].iter().enumerate() {
            let cam = index + 1;
            let mut decoder = open_first(input)?;
            if decoder.is_full_range() != full_range {
                return Err(SourceError::Init {
                    path: input.first().display().to_string(),
                    reason: "camera color ranges differ; mixed full-range and limited-range inputs are not supported".into(),
                });
            }
            first_segments.push(decoder.recording_metadata().ok());
            seekable.push(decoder.is_seekable());
            sizes.push((decoder.width(), decoder.height()));
            rotations.push(decoder.rotation());
            is_10bit.push(decoder.is_10bit());
            codecs.push(decoder.codec_name());
            host_nv12.push(decoder.prefers_host_nv12());
            camera_backends.push(decoder.backend());
            #[cfg(feature = "gpu")]
            {
                camera_is_chained.push(input.is_chained());
                let cam_backend = decoder.backend();
                let cam_supports_hw = decoder.supports_hw_backend();
                camera_supports_hw.push(cam_supports_hw);
                any_hw_decoder |= cam_supports_hw;
                let cam_format = decoder.pixel_format();
                pixel_formats.push(cam_format);
                if cam_backend != backend {
                    if native_fallback_reason.is_none() || backend == DecodeBackend::Software {
                        native_fallback_reason = Some(format!(
                            "camera {cam} uses {cam_backend} while camera 0 uses {backend}; mixed decode backends cannot share native GPU delivery"
                        ));
                    }
                    if !hw_decode_failed {
                        let (_, failed) = probe_camera_hw_or_native(
                            &mut decoder,
                            gpu,
                            cam_format,
                            cam,
                            software,
                            cam_supports_hw,
                            false,
                        );
                        hw_decode_failed |= failed;
                    }
                } else if native_fallback_reason.is_none() && gpu.is_some() {
                    let (reason, failed) = probe_camera_hw_or_native(
                        &mut decoder,
                        gpu,
                        cam_format,
                        cam,
                        software,
                        cam_supports_hw,
                        true,
                    );
                    hw_decode_failed |= failed;
                    if let Some(reason) = reason {
                        native_fallback_reason = Some(reason);
                    }
                } else if !hw_decode_failed {
                    let (_, failed) = probe_camera_hw_or_native(
                        &mut decoder,
                        gpu,
                        cam_format,
                        cam,
                        software,
                        cam_supports_hw,
                        false,
                    );
                    hw_decode_failed |= failed;
                }
                camera_hw_pool_info.push(decoder.hw_frames_pool_info());
            }
            #[cfg(not(feature = "gpu"))]
            let _ = cam;
        }

        let probed = probe_recordings_with_first(inputs, &first_segments);
        #[cfg(feature = "gpu")]
        if !software && !hw_decode_failed && any_hw_decoder {
            // Trailing segments that lack an IRAP first packet (e.g. stream-copy trimmed
            // intra-refresh after a normal segment) can fail hardware decode mid-chain even
            // though segment 0 succeeded. Probe only those rare non-IRAP trailing segments.
            'segment_hw: for (cam, input) in inputs.iter().enumerate() {
                let exacts = probed.exact_counts.get(cam);
                for (seg_idx, path) in input.segments().iter().enumerate().skip(1) {
                    if exacts
                        .and_then(|v| v.get(seg_idx))
                        .copied()
                        .flatten()
                        .is_some()
                    {
                        continue;
                    }
                    if crate::ffmpeg::decoder::probe_first_packet_is_irap(path) {
                        continue;
                    }
                    if let Ok(mut seg_dec) =
                        VideoDecoder::open_with_options(path, None, false, hw_target)
                        && seg_dec.supports_hw_backend()
                        && seg_dec.receive_frame().is_err()
                    {
                        hw_decode_failed = true;
                        if native_fallback_reason.is_none() {
                            native_fallback_reason = Some(format!(
                                "camera {cam} segment {seg_idx} failed hardware frame-0 probe; falling back to software decode"
                            ));
                        }
                        break 'segment_hw;
                    }
                }
            }
        }
        #[cfg(feature = "gpu")]
        let mut backend = backend;
        #[cfg(feature = "gpu")]
        let mut hw_allowed = !software;
        #[cfg(feature = "gpu")]
        if hw_decode_failed {
            // Frame-0 hardware decode itself failed (e.g. bitstream exceeds hardware decoder
            // limits or starts on a non-IDR recovery point); fall back all cameras to
            // software decode and clear hardware reserves.
            backend = DecodeBackend::Software;
            hw_allowed = false;
            host_nv12.fill(false);
            camera_backends.fill(DecodeBackend::Software);
            camera_supports_hw.fill(false);
            camera_hw_pool_info.fill(None);
            any_hw_decoder = false;
        }

        for (cam_seekable, chain_seekable) in seekable.iter_mut().zip(probed.seekable) {
            *cam_seekable &= chain_seekable;
        }
        for warning in unique_report_warnings(&probed.reports) {
            log::warn!("{warning}");
        }
        let mut colors = Vec::with_capacity(inputs.len());
        let mut all_segment_colors = Vec::new();
        for (cam, chain_res) in probed.chain_colors.into_iter().enumerate() {
            let (cam_range, cam_segments) =
                chain_res.map_err(|(path, reason)| SourceError::Init {
                    path: path.display().to_string(),
                    reason,
                })?;
            if cam_range != full_range {
                return Err(SourceError::Init {
                    path: inputs[cam].first().display().to_string(),
                    reason: "camera color ranges differ; mixed full-range and limited-range inputs are not supported".into(),
                });
            }
            let (cam_color, _) =
                ColorMetadata::reconcile(&cam_segments).map_err(|reason| SourceError::Init {
                    path: inputs[cam].first().display().to_string(),
                    reason,
                })?;
            colors.push(cam_color);
            all_segment_colors.extend(cam_segments);
        }

        if inputs.len() > 1
            && let Some((cam, span)) = probed
                .camera_rate_nonuniform
                .iter()
                .enumerate()
                .find_map(|(cam, span)| span.map(|s| (cam, s)))
        {
            return Err(SourceError::Init {
                path: inputs[cam].first().display().to_string(),
                reason: format!(
                    "camera {cam} chained segments have inconsistent frame rates ({:.3} to {:.3} fps); multi-camera pairing requires a constant frame rate within each camera chain",
                    f64::from(span.min.0) / f64::from(span.min.1),
                    f64::from(span.max.0) / f64::from(span.max.1)
                ),
            });
        }

        let schedule = if probed
            .camera_rates
            .iter()
            .all(|r| r.is_some_and(|r| r.0 > 0 && r.1 > 0))
        {
            let rates: Vec<(u32, u32)> = probed
                .camera_rates
                .iter()
                .map(|r| {
                    let r = r.unwrap();
                    (r.0 as u32, r.1 as u32)
                })
                .collect();
            let mixed_fps = rates.windows(2).any(|w| {
                crate::ffmpeg::decoder::compare_rates(w[0], w[1]) != std::cmp::Ordering::Equal
            });
            if mixed_fps
                && let Some((cam, (path, frames, dur_secs))) = probed
                    .camera_vfr_gap
                    .iter()
                    .enumerate()
                    .find_map(|(cam, gap)| gap.as_ref().map(|g| (cam, g)))
            {
                return Err(SourceError::Init {
                    path: path.display().to_string(),
                    reason: format!(
                        "camera {cam} has variable frame timing or frame gap ({frames} frames over {dur_secs:.3}s); mixed-FPS pairing requires constant-frame-rate (CFR) inputs"
                    ),
                });
            }
            PairingSchedule::new(&rates, sync).map_err(|e| SourceError::Init {
                path: first.first().display().to_string(),
                reason: e.to_string(),
            })?
        } else if inputs.len() > 1
            && probed
                .overall_known_fps
                .is_some_and(|span| !crate::ffmpeg::decoder::rates_within_1ppm(span.min, span.max))
        {
            let span = probed.overall_known_fps.unwrap();
            return Err(SourceError::Init {
                path: first.first().display().to_string(),
                reason: format!(
                    "frame rate mismatch: inputs range from {:.2} to {:.2} fps and cannot pair mixed-FPS cameras when one or more segments have unknown frame rate",
                    f64::from(span.min.0) / f64::from(span.min.1),
                    f64::from(span.max.0) / f64::from(span.max.1)
                ),
            });
        } else if inputs.len() != 2 || sync == FrameSync::ZERO {
            PairingSchedule::identity(inputs.len())
        } else {
            return Err(SourceError::Init {
                path: first.first().display().to_string(),
                reason: "cannot apply temporal sync offset/drift when input frame rate is unknown"
                    .into(),
            });
        };
        let info = SourceInfo {
            layout: StreamLayout::separate(sizes),
            fps: schedule.output_fps().unwrap_or(0.0),
            fps_rational: schedule
                .output_fps_rational()
                .map(|(n, d)| (n as i32, d as i32)),
            total_frames: frame_set_count(&probed.counts, &schedule),
        };
        let (mut color, matrix) =
            ColorMetadata::reconcile(&colors).map_err(|reason| SourceError::Init {
                path: first.first().display().to_string(),
                reason,
            })?;
        // Reconcile static HDR side data across every segment of every camera together so
        // conflicts in one camera chain are never revived by another camera.
        color.hdr_static = crate::ffmpeg::HdrStaticMetadata::reconcile(&all_segment_colors);
        let color = color.normalized();
        Ok(Self {
            info,
            backend,
            camera_backends,
            #[cfg(feature = "gpu")]
            camera_is_chained,
            #[cfg(feature = "gpu")]
            hw_allowed,
            #[cfg(feature = "gpu")]
            camera_supports_hw,
            #[cfg(feature = "gpu")]
            camera_hw_pool_info,
            #[cfg(feature = "gpu")]
            any_hw_decoder,
            full_range,
            color,
            matrix,
            rotations,
            schedule,
            counts: probed.counts,
            exact_counts: probed.exact_counts,
            seekable,
            is_10bit,
            codecs,
            host_nv12,
            #[cfg(feature = "gpu")]
            pixel_formats,
            #[cfg(feature = "gpu")]
            native_fallback_reason,
            #[cfg(feature = "gpu")]
            hw_decode_failed,
        })
    }
}

#[cfg(feature = "gpu")]
fn probe_camera_hw_or_native(
    decoder: &mut VideoDecoder,
    gpu: Option<&reco_core::gpu::GpuContext>,
    pixel_format: reco_core::render::renderer::GpuPixelFormat,
    camera: usize,
    software: bool,
    supports_hw: bool,
    probe_native: bool,
) -> (Option<String>, bool) {
    if probe_native && let Some(gpu) = gpu {
        return match probe_camera_native(decoder, gpu, pixel_format, camera) {
            Ok(()) => (None, false),
            Err(err) => {
                let mut failed = err.is_hw_decode_failed();
                if !failed && !software && supports_hw && !decoder.has_decoded_frame() {
                    failed = decoder.receive_frame().is_err();
                }
                (Some(err.into_message()), failed)
            }
        };
    }
    let failed = !software && supports_hw && decoder.receive_frame().is_err();
    let reason = gpu.is_none().then(|| "no GPU context supplied".into());
    (reason, failed)
}

#[cfg(feature = "gpu")]
fn probe_camera_native(
    decoder: &mut VideoDecoder,
    gpu: &reco_core::gpu::GpuContext,
    pixel_format: reco_core::render::renderer::GpuPixelFormat,
    camera: usize,
) -> Result<(), crate::ffmpeg::decoder::NativeProbeError> {
    use crate::ffmpeg::decoder::NativeProbeError;
    let backend = decoder.backend();
    if backend == DecodeBackend::Software {
        return Err(NativeProbeError::InteropUnavailable(format!(
            "camera {camera} uses software decode"
        )));
    }
    let Some(spec) = crate::ffmpeg::decoder::catalog::file_zero_copy_path(backend) else {
        return Err(NativeProbeError::InteropUnavailable(format!(
            "camera {camera}: {backend} has no zero-copy file path on this platform"
        )));
    };
    let gpu_ready = match backend {
        #[cfg(target_os = "linux")]
        DecodeBackend::Cuda => gpu.supports_cuda_zero_copy(),
        #[cfg(target_os = "linux")]
        DecodeBackend::Vaapi => gpu.supports_dmabuf_zero_copy(),
        _ => gpu.supports_zero_copy(),
    };
    if !gpu_ready {
        return Err(NativeProbeError::InteropUnavailable(format!(
            "camera {camera}: GPU does not support {backend} zero-copy interop"
        )));
    }
    if spec.requires_plane_feature_check
        && !crate::zero_copy::supports_native_planes(gpu.device().features(), pixel_format)
    {
        return Err(NativeProbeError::InteropUnavailable(format!(
            "camera {camera}: GPU lacks required plane texture features for {pixel_format:?} (requires TEXTURE_FORMAT_16BIT_NORM for P010)"
        )));
    }
    #[cfg(target_os = "windows")]
    if backend == DecodeBackend::D3d11va {
        if !gpu
            .device()
            .features()
            .contains(pixel_format.wgpu_format().required_features())
        {
            return Err(NativeProbeError::InteropUnavailable(format!(
                "camera {camera}: GPU lacks required DX12 shared texture feature for {pixel_format:?}"
            )));
        }
        if let Some(expected_luid) = gpu.dx12_adapter_luid() {
            match decoder.d3d11_adapter_luid() {
                Some(actual_luid) if actual_luid == expected_luid => {}
                Some(actual_luid) => {
                    log::warn!(
                        "Camera {camera} D3D11VA probe landed on adapter LUID {actual_luid}, \
                         expected DX12 LUID {expected_luid}; falling back to host delivery"
                    );
                    return Err(NativeProbeError::InteropUnavailable(format!(
                        "camera {camera}: D3D11VA adapter LUID {actual_luid} does not match DX12 GPU LUID {expected_luid}"
                    )));
                }
                None => {
                    log::warn!(
                        "Camera {camera} D3D11VA probe could not verify adapter LUID against \
                         DX12 LUID {expected_luid}; falling back to host delivery"
                    );
                    return Err(NativeProbeError::InteropUnavailable(format!(
                        "camera {camera}: could not verify D3D11VA adapter LUID"
                    )));
                }
            }
        }
    }
    decoder
        .probe_native_file_frames()
        .map_err(|err| match err {
            NativeProbeError::HwDecodeFailed(reason) => {
                NativeProbeError::HwDecodeFailed(format!("camera {camera}: {reason}"))
            }
            NativeProbeError::InteropUnavailable(reason) => {
                NativeProbeError::InteropUnavailable(format!("camera {camera}: {reason}"))
            }
        })?;
    #[cfg(target_os = "linux")]
    if backend == DecodeBackend::Vaapi {
        let frame = match decoder.extract_hw_frame() {
            Ok(crate::ffmpeg::decoder::HwFrame::Vaapi(vaapi)) => vaapi.frame,
            Ok(_) => {
                return Err(NativeProbeError::InteropUnavailable(format!(
                    "camera {camera}: VAAPI decoder did not produce a VAAPI frame"
                )));
            }
            Err(error) => {
                return Err(NativeProbeError::InteropUnavailable(format!(
                    "camera {camera}: VAAPI DRM_PRIME probe failed ({error})"
                )));
            }
        };
        let expected_sample = match pixel_format {
            reco_core::render::renderer::GpuPixelFormat::Nv12 => {
                reco_core::render::color::YuvSampleFormat::Unorm8
            }
            reco_core::render::renderer::GpuPixelFormat::P010 => {
                reco_core::render::color::YuvSampleFormat::P010
            }
            other => {
                return Err(NativeProbeError::InteropUnavailable(format!(
                    "camera {camera}: unsupported VAAPI pixel format {other:?}"
                )));
            }
        };
        if frame.info().sample_format != expected_sample {
            return Err(NativeProbeError::InteropUnavailable(format!(
                "camera {camera}: VAAPI sample format {:?} != {:?}",
                frame.info().sample_format,
                expected_sample
            )));
        }
        if let Err(error) = reco_interop::dmabuf::probe_dmabuf_import(gpu, &frame) {
            return Err(NativeProbeError::InteropUnavailable(format!(
                "camera {camera}: VAAPI DMA-BUF Vulkan probe failed ({error})"
            )));
        }
    }
    Ok(())
}

fn resolve_hw_decode_target(
    software: bool,
    #[cfg(feature = "gpu")]
    #[cfg_attr(
        not(any(target_os = "windows", target_os = "linux")),
        allow(unused_variables)
    )]
    gpu: Option<&reco_core::gpu::GpuContext>,
) -> crate::ffmpeg::decoder::HwDecodeTarget {
    if software {
        return crate::ffmpeg::decoder::HwDecodeTarget::default();
    }
    crate::ffmpeg::decoder::HwDecodeTarget {
        #[cfg(all(feature = "gpu", target_os = "windows"))]
        d3d11_adapter_index: resolve_d3d11_adapter_index(gpu),
        #[cfg(not(all(feature = "gpu", target_os = "windows")))]
        d3d11_adapter_index: None,
        #[cfg(all(feature = "gpu", target_os = "linux"))]
        skip_cuda: gpu
            .is_some_and(|g| !g.supports_cuda_zero_copy() && g.supports_dmabuf_zero_copy()),
        #[cfg(all(not(feature = "gpu"), target_os = "linux"))]
        skip_cuda: false,
    }
}

#[cfg(all(feature = "gpu", target_os = "windows"))]
fn resolve_d3d11_adapter_index(gpu: Option<&reco_core::gpu::GpuContext>) -> Option<u32> {
    let gpu = gpu?;
    let luid = gpu.dx12_adapter_luid()?;
    match reco_interop::d3d11::dxgi_adapter_index_for_luid(luid) {
        Ok(Some(idx)) => Some(idx),
        Ok(None) => {
            log::warn!(
                "No hardware DXGI adapter matches DX12 LUID {luid}; \
                 using default FFmpeg D3D11VA adapter for host decode"
            );
            None
        }
        Err(err) => {
            log::warn!("DXGI adapter enumeration failed for DX12 LUID {luid}: {err}");
            None
        }
    }
}

fn host_shared_hw_device(
    software_decode: bool,
    backend: DecodeBackend,
    d3d11_adapter_index: Option<u32>,
) -> Option<std::sync::Mutex<crate::ffmpeg::decoder::SharedHwDevice>> {
    if software_decode || d3d11_adapter_index.is_some() {
        return None;
    }
    let policy = crate::ffmpeg::decoder::DecodeResourcePolicy::for_backend(backend);
    if !policy.share_hw_device {
        return None;
    }
    crate::ffmpeg::decoder::create_shared_hw_device_for_backend(backend).map(std::sync::Mutex::new)
}

#[cfg(feature = "gpu")]
fn select_open_backend(
    gpu: &reco_core::gpu::GpuContext,
    probe: &Probe,
    host_format: HostFormat,
) -> (Backend, Option<String>) {
    match Backend::native(gpu, probe) {
        Ok(native) => (native, None),
        Err(reason) => {
            let software_decode = probe.hw_decode_failed;
            let hw_target = resolve_hw_decode_target(software_decode, Some(gpu));
            let shared_device = host_shared_hw_device(
                software_decode,
                probe.backend,
                hw_target.d3d11_adapter_index,
            );
            let fallback = Backend::Host {
                software_decode,
                format: host_format,
                hw_target,
                shared_device,
            };
            let warning = (probe.any_hw_decoder || probe.hw_decode_failed).then(|| {
                format!(
                    "Native GPU delivery unavailable ({reason}); falling back to {}",
                    fallback.mode()
                )
            });
            (fallback, warning)
        }
    }
}

impl FileSource {
    /// Probe and open host delivery (10-bit P010 when all cameras are 10-bit, NV12 when
    /// hardware-decoded 8-bit, else YUV420P) for one or more cameras.
    pub fn open_host(
        inputs: &[FileInput],
        sync: FrameSync,
        software_decode: bool,
    ) -> Result<Self, SourceError> {
        Self::open_host_inner(
            inputs,
            sync,
            software_decode,
            true,
            #[cfg(feature = "gpu")]
            None,
        )
    }

    pub(crate) fn open_host_inner(
        inputs: &[FileInput],
        sync: FrameSync,
        software_decode: bool,
        allow_p010: bool,
        #[cfg(feature = "gpu")] gpu: Option<&reco_core::gpu::GpuContext>,
    ) -> Result<Self, SourceError> {
        let hw_target = resolve_hw_decode_target(
            software_decode,
            #[cfg(feature = "gpu")]
            gpu,
        );
        let probe = Probe::open(
            inputs,
            sync,
            software_decode,
            #[cfg(feature = "gpu")]
            gpu,
        )?;
        let format = probe.host_format(allow_p010);
        #[cfg(feature = "gpu")]
        let effective_software = software_decode || probe.hw_decode_failed;
        #[cfg(not(feature = "gpu"))]
        let effective_software = software_decode;
        let shared_device = host_shared_hw_device(
            effective_software,
            probe.backend,
            hw_target.d3d11_adapter_index,
        );
        Ok(Self::new(
            inputs,
            probe,
            Backend::Host {
                software_decode: effective_software,
                format,
                hw_target,
                shared_device,
            },
        ))
    }

    /// Probe and select native zero-copy delivery for the supplied GPU and inputs,
    /// falling back to host delivery (10-bit P010 when supported, NV12 for hardware-decoded
    /// 8-bit, else YUV420P) when interop is unavailable.
    #[cfg(feature = "gpu")]
    pub fn open(
        inputs: &[FileInput],
        gpu: &reco_core::gpu::GpuContext,
        sync: FrameSync,
    ) -> Result<Self, SourceError> {
        let probe = Probe::open(inputs, sync, false, Some(gpu))?;
        let allow_p010 = gpu
            .device()
            .features()
            .contains(reco_core::wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);
        let format = probe.host_format(allow_p010);
        let (backend, fallback_warning) = select_open_backend(gpu, &probe, format);
        if let Some(warning) = fallback_warning {
            log::warn!("{warning}");
        }
        Ok(Self::new(inputs, probe, backend))
    }

    /// Attach frame-packed [`StackedGrid`] layout metadata to a single-stream file source.
    pub fn with_stacked_grid(mut self, grid: StackedGrid) -> Result<Self, SourceError> {
        let sizes = self.probe.info.stream_sizes();
        let [(file_w, file_h)] = sizes else {
            return Err(SourceError::Init {
                path: "stacked file".into(),
                reason: "stacked grid layout requires a single packed video stream".into(),
            });
        };
        let (file_w, file_h) = (*file_w, *file_h);
        let invalid = |reason: &str| SourceError::Init {
            path: "stacked file".into(),
            reason: format!(
                "invalid stacked grid {}x{} for {} camera(s) on {file_w}x{file_h} file: {reason}",
                grid.rows, grid.cols, grid.cameras
            ),
        };
        if grid.rows == 0 || grid.cols == 0 {
            return Err(invalid("rows and cols must be positive"));
        }
        let capacity = (grid.rows as usize).saturating_mul(grid.cols as usize);
        if grid.cameras == 0 || grid.cameras > capacity {
            return Err(invalid("cameras must be in 1..=rows*cols"));
        }
        if !file_w.is_multiple_of(grid.cols) || !file_h.is_multiple_of(grid.rows) {
            return Err(invalid("file dimensions are not evenly divisible by grid"));
        }
        let (tile_w, tile_h) = (file_w / grid.cols, file_h / grid.rows);
        if tile_w == 0 || tile_h == 0 || !tile_w.is_multiple_of(2) || !tile_h.is_multiple_of(2) {
            return Err(invalid(
                "tile dimensions must be positive and even for YUV420P",
            ));
        }
        self.probe.info.layout =
            StreamLayout::stacked_grid(tile_w, tile_h, grid.rows, grid.cols, grid.cameras)
                .map_err(|_| invalid("invalid stacked grid geometry"))?;
        Ok(self)
    }

    fn new(inputs: &[FileInput], probe: Probe, backend: Backend) -> Self {
        log::info!(
            "FileSource: {} ({:?})",
            backend.mode(),
            probe.info.stream_sizes()
        );
        Self {
            stream: None,
            packet_ring: None,
            cleanup: DecoderTask::default(),
            inputs: Arc::new(DecodeInputs::new(
                inputs,
                probe.schedule.clone(),
                backend,
                &probe.seekable,
                &probe.exact_counts,
                probe.info.stream_sizes(),
                &probe.rotations,
                probe.full_range,
                probe.color,
                &probe.is_10bit,
            )),
            probe,
            current_frame: 0,
            target: 0,
            exact_start: true,
            analysis_stride: 1,
            stream_analysis_stride: 1,
            terminal: None,
        }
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

    /// Tracker resolving the per-camera codecs actually consumed during a run,
    /// falling back to the probed initial codecs when zero frames were delivered.
    pub(crate) fn stream_codecs_tracker(&self) -> FileCodecsTracker {
        FileCodecsTracker {
            inputs: Arc::clone(&self.inputs),
            fallback: self.probe.codecs.clone(),
        }
    }

    /// Cached per-recording frame-count estimates for a camera, before synchronization.
    pub fn segment_frame_counts(&self, camera: usize) -> Option<&[u64]> {
        self.probe.counts.get(camera)?.as_deref()
    }

    /// Transfer decoder worker join to an interactive consumer's lifetime scope.
    pub fn defer_cleanup(&mut self, cleanup: &DecoderCleanup) {
        self.cleanup.defer_to(cleanup);
    }

    /// Attach a cooperative cancellation flag checked during seeks and decoding.
    pub fn set_interrupted(&mut self, flag: Arc<std::sync::atomic::AtomicBool>) {
        self.inputs.set_interrupted(flag);
    }

    fn estimate_decoder_memory_bytes(&self, for_packet_ring: bool) -> usize {
        let mut total = 0usize;
        for (idx, &size) in self.probe.info.stream_sizes().iter().enumerate() {
            #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
            let mut backend = self
                .probe
                .camera_backends
                .get(idx)
                .copied()
                .unwrap_or(self.probe.backend);
            #[cfg(feature = "gpu")]
            let is_chained = self
                .probe
                .camera_is_chained
                .get(idx)
                .copied()
                .unwrap_or(false);
            // Single-segment software-only codecs (e.g. FFV1) do not allocate GPU
            // decoder pools even when a hardware device context is attached. For
            // chained inputs when hardware decode is allowed, later unprobed segments
            // may switch to a hardware-decoded codec (e.g. FFV1 -> H.264), so reserve
            // a conservative hardware working set instead of 0.
            #[cfg(feature = "gpu")]
            let supports_hw = self
                .probe
                .camera_supports_hw
                .get(idx)
                .copied()
                .unwrap_or(false);
            #[cfg(feature = "gpu")]
            if !supports_hw {
                if is_chained && self.probe.hw_allowed {
                    if backend == DecodeBackend::Software {
                        backend = if self.probe.backend != DecodeBackend::Software {
                            self.probe.backend
                        } else {
                            crate::ffmpeg::decoder::catalog::current_platform_paths()
                                .next()
                                .map_or(DecodeBackend::Software, |p| p.backend)
                        };
                    }
                } else {
                    continue;
                }
            }
            let ten_bit = self.probe.is_10bit.get(idx).copied().unwrap_or(false);
            let policy = crate::ffmpeg::decoder::DecodeResourcePolicy::for_backend(backend);
            // Packet-ring decoders request fewer `extra_hw_frames` than buffered streaming
            // decoders, which only reduces allocations on guaranteed fixed pools (D3D11VA,
            // or a verified live fixed `AVHWFramesContext` pool with `initial_pool_size > 0`).
            // Unprobed or dynamic-pool VAAPI (e.g. FFmpeg 9+) keeps its conservative fallback.
            #[cfg(feature = "gpu")]
            let probed_ring_savings = if for_packet_ring {
                policy.packet_ring_surface_savings()
            } else {
                0
            };
            let policy_ring_savings = if for_packet_ring && backend == DecodeBackend::D3d11va {
                policy.packet_ring_surface_savings()
            } else {
                0
            };
            #[cfg(feature = "gpu")]
            let policy_surfaces = if is_chained {
                policy
                    .max_chained_surfaces_per_camera(backend)
                    .saturating_sub(policy_ring_savings)
            } else {
                policy
                    .estimated_surfaces_per_camera
                    .saturating_sub(policy_ring_savings)
            };
            #[cfg(not(feature = "gpu"))]
            let policy_surfaces = policy
                .estimated_surfaces_per_camera
                .saturating_sub(policy_ring_savings);
            let policy_bytes = policy.estimate_camera_working_set_bytes_for_surfaces(
                size,
                ten_bit,
                policy_surfaces,
            );
            #[cfg(feature = "gpu")]
            let cam_bytes = match self.probe.camera_hw_pool_info.get(idx).copied().flatten() {
                Some((pool_surfaces, surface_bytes)) => {
                    let effective_surfaces = pool_surfaces.saturating_sub(probed_ring_savings);
                    let probed = effective_surfaces
                        .saturating_mul(surface_bytes)
                        .saturating_add(policy.estimated_fixed_bytes_per_camera);
                    // Only treat `AVHWFramesContext::initial_pool_size` as an exact cap
                    // on single-segment non-resizable pools (D3D11VA / VAAPI). Chained
                    // inputs can open later segments with larger reference-frame pools,
                    // and dynamic/resizable pools (CUDA / VideoToolbox) can grow beyond
                    // `initial_pool_size`, so keep the conservative max there.
                    let fixed_single_segment = !is_chained
                        && matches!(backend, DecodeBackend::D3d11va | DecodeBackend::Vaapi);
                    if fixed_single_segment {
                        probed
                    } else {
                        probed.max(policy_bytes)
                    }
                }
                None => policy_bytes,
            };
            #[cfg(not(feature = "gpu"))]
            let cam_bytes = policy_bytes;
            total = total.saturating_add(cam_bytes);
        }
        total
    }

    fn stop_stream(&mut self) {
        self.stream = None;
        let _ = self.cleanup.join_now();
    }

    fn ensure_started(&mut self) -> Result<(), SourceError> {
        if self.stream.is_none() {
            let inputs = self.inputs.clone();
            let target = self.target;
            let exact_only = self.exact_start;
            let stride = self.analysis_stride;
            let (stream, worker) =
                Restartable::new(move |tx, stop| inputs.run(target, exact_only, stride, tx, stop))?;
            self.cleanup.set_worker(worker);
            self.stream = Some(stream);
            self.stream_analysis_stride = stride;
        }
        Ok(())
    }

    fn read_analysis(&mut self, blocking: bool) -> Message<AnalysisFrame> {
        if let Some(terminal) = &self.terminal {
            return terminal.clone().map(|_| None);
        }
        if let Some(stream) = &mut self.stream
            && self.stream_analysis_stride != self.analysis_stride
        {
            let pos = self.current_frame.max(self.target);
            let stride = self.analysis_stride;
            let inputs = self.inputs.clone();
            self.target = pos;
            self.current_frame = pos;
            self.exact_start = true;
            self.inputs.reset_consumed_window();
            stream.replace(move |tx, stop| inputs.run(pos, true, stride, tx, stop));
            self.stream_analysis_stride = stride;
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
                if self.inputs.is_interrupted() {
                    // Cancelled decode worker exited early: drop it so the next read after
                    // clearing `interrupted` spawns a fresh worker at `current_frame`.
                    let resume_at = self.current_frame.max(self.target);
                    self.target = resume_at;
                    self.current_frame = resume_at;
                    self.exact_start = true;
                    self.stop_stream();
                } else {
                    self.terminal = Some(Ok(()));
                }
                return Ok(None);
            };
            let index = self.current_frame;
            self.current_frame = self.current_frame.saturating_add(1);
            if index >= self.target {
                self.inputs.record_consumed_frame(index);
                return Ok(Some(frame));
            }
            if !blocking {
                return Ok(None);
            }
        }
    }

    fn read(&mut self, blocking: bool) -> Message<SourceFrame> {
        match self.read_analysis(blocking)? {
            Some(AnalysisFrame::Frame(frame)) => Ok(Some(frame)),
            Some(AnalysisFrame::Skipped { .. }) => Err(SourceError::Read {
                reason: "unexpected skipped analysis frame during full frame read".into(),
            }),
            None => Ok(None),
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
        if let Some(ring) = &mut self.packet_ring {
            if let Some(terminal) = &self.terminal {
                return terminal.clone().map(|_| None);
            }
            let interrupted = self.inputs.interrupted_flag();
            let frame = ring
                .next_render_frame(&self.inputs.backend, interrupted.as_deref())
                .inspect_err(|error| self.terminal = Some(Err(error.clone())))?;
            if frame.is_some() {
                let consumed = ring.render_cursor().saturating_sub(1);
                self.current_frame = ring.render_cursor();
                self.inputs.record_consumed_frame(consumed);
                let codecs = ring.render_codecs();
                self.inputs.record_observed_codecs(consumed, &codecs);
            } else if !interrupted
                .as_deref()
                .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
            {
                self.terminal = Some(Ok(()));
            }
            return Ok(frame);
        }
        self.read(true)
    }

    fn try_next_frame(&mut self) -> Message<SourceFrame> {
        if let Some(ring) = &mut self.packet_ring {
            if let Some(terminal) = &self.terminal {
                return terminal.clone().map(|_| None);
            }
            let interrupted = self.inputs.interrupted_flag();
            match ring
                .try_next_render_frame(&self.inputs.backend, interrupted.as_deref())
                .inspect_err(|error| self.terminal = Some(Err(error.clone())))?
            {
                crate::packet_ring::TryRenderFrame::Frame(frame) => {
                    let consumed = ring.render_cursor().saturating_sub(1);
                    self.current_frame = ring.render_cursor();
                    self.inputs.record_consumed_frame(consumed);
                    let codecs = ring.render_codecs();
                    self.inputs.record_observed_codecs(consumed, &codecs);
                    return Ok(Some(frame));
                }
                crate::packet_ring::TryRenderFrame::WouldBlock => return Ok(None),
                crate::packet_ring::TryRenderFrame::Eof => {
                    if !interrupted
                        .as_deref()
                        .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
                    {
                        self.terminal = Some(Ok(()));
                    }
                    return Ok(None);
                }
            }
        }
        self.read(false)
    }

    fn seek(&mut self, frame: u64) -> Result<(), SourceError> {
        self.packet_ring = None;
        self.target = frame;
        self.exact_start = frame == 0;
        self.inputs.reset_consumed_window();
        let stride = self.analysis_stride;
        let short_forward = self.inputs.backend.is_host()
            && stride == 1
            && self.stream_analysis_stride == 1
            && frame >= self.current_frame
            && frame - self.current_frame <= (self.probe.info.fps * 10.0) as u64;
        if self.inputs.is_interrupted() {
            self.stop_stream();
        } else if let Some(stream) = &mut self.stream {
            if short_forward && self.terminal.is_none() {
                return Ok(());
            }
            let inputs = self.inputs.clone();
            let exact_only = self.exact_start;
            stream.replace(move |tx, stop| inputs.run(frame, exact_only, stride, tx, stop));
            self.stream_analysis_stride = stride;
        }
        self.current_frame = frame;
        self.terminal = None;
        Ok(())
    }

    fn seek_exact(&mut self, frame: u64) -> Result<(), SourceError> {
        self.packet_ring = None;
        let stride = self.analysis_stride;
        let interrupted = self.inputs.is_interrupted();
        let stride_matches = self.stream.is_none() || self.stream_analysis_stride == stride;
        if !interrupted
            && self.exact_start
            && self.current_frame == frame
            && self.target == frame
            && self.terminal.is_none()
            && stride_matches
        {
            return Ok(());
        }
        self.target = frame;
        self.exact_start = true;
        self.inputs.reset_consumed_window();
        if interrupted {
            // Do not spawn a replacement worker while `interrupted` is still set (it would
            // immediately exit with EOF); tear down the old worker and start lazily on resume.
            self.stop_stream();
        } else if let Some(stream) = &mut self.stream {
            let inputs = self.inputs.clone();
            stream.replace(move |tx, stop| inputs.run(frame, true, stride, tx, stop));
            self.stream_analysis_stride = stride;
        }
        self.current_frame = frame;
        self.terminal = None;
        Ok(())
    }

    fn seek_position(&self) -> Option<u64> {
        self.inputs
            .all_seekable()
            .then_some(self.current_frame.max(self.target))
    }

    fn is_exhausted(&self) -> bool {
        matches!(self.terminal, Some(Ok(())))
    }

    fn is_gpu_resident(&self) -> bool {
        !self.inputs.backend.is_host()
    }

    #[cfg(feature = "gpu")]
    fn input_format(&self) -> reco_core::render::renderer::InputFormat {
        self.inputs.backend.input_format()
    }

    #[cfg(feature = "gpu")]
    fn gpu_pixel_formats(&self) -> Vec<reco_core::render::renderer::GpuPixelFormat> {
        if self.is_gpu_resident() {
            self.probe.pixel_formats.clone()
        } else {
            let fmt = if self.inputs.backend.is_host_p010() {
                reco_core::render::renderer::GpuPixelFormat::P010
            } else {
                reco_core::render::renderer::GpuPixelFormat::Nv12
            };
            vec![fmt; self.probe.info.stream_count()]
        }
    }

    fn sample_format(&self) -> reco_core::render::color::YuvSampleFormat {
        if self.inputs.backend.is_host_p010() {
            return reco_core::render::color::YuvSampleFormat::P010;
        }
        #[cfg(feature = "gpu")]
        if self.is_gpu_resident()
            && !self.probe.pixel_formats.is_empty()
            && self
                .probe
                .pixel_formats
                .iter()
                .all(|&f| f == reco_core::render::renderer::GpuPixelFormat::P010)
        {
            return reco_core::render::color::YuvSampleFormat::P010;
        }
        reco_core::render::color::YuvSampleFormat::Unorm8
    }

    fn yuv_matrix(&self) -> YuvMatrix {
        self.probe.matrix
    }

    fn is_full_range(&self) -> bool {
        self.probe.full_range
    }

    fn yuv_color(&self) -> reco_core::render::color::YuvColor {
        reco_core::render::color::YuvColor {
            matrix: self.probe.matrix,
            full_range: self.probe.full_range,
            samples: self.sample_format(),
            transfer: self.probe.color.transfer_kind(),
            primaries: self.probe.color.primaries_kind(),
        }
    }

    fn camera_rotations(&self) -> Vec<i32> {
        self.probe.rotations.clone()
    }

    #[cfg(all(feature = "gpu", target_os = "windows"))]
    fn d3d11_device(&self) -> Option<reco_core::source::RetainedD3d11Device> {
        self.inputs.backend.d3d11_device()
    }

    fn start_decoding(&mut self) {
        if self.packet_ring.is_some() {
            return;
        }
        if self.terminal.is_none()
            && let Err(error) = self.ensure_started()
        {
            self.terminal = Some(Err(error));
        }
    }

    fn upstream_stats(&self) -> Option<reco_core::telemetry::UpstreamDecodeStats> {
        Some(self.inputs.upstream_stats())
    }

    fn estimated_decoder_memory_bytes(&self) -> usize {
        self.estimate_decoder_memory_bytes(false)
    }

    fn estimated_packet_ring_decoder_memory_bytes(&self) -> usize {
        self.estimate_decoder_memory_bytes(true).saturating_mul(2)
    }

    fn set_analysis_stride(&mut self, stride: usize) {
        self.analysis_stride = stride.max(1);
        if let Some(ring) = &mut self.packet_ring {
            ring.set_analysis_stride(self.analysis_stride);
        }
    }

    fn next_analysis_frame(&mut self) -> Message<AnalysisFrame> {
        if let Some(ring) = &mut self.packet_ring {
            let interrupted = self.inputs.interrupted_flag();
            return ring.next_analysis_frame(&self.inputs.backend, interrupted.as_deref());
        }
        self.read_analysis(true)
    }

    fn supports_packet_ring(&self) -> bool {
        true
    }

    fn enable_packet_ring(&mut self, max_compressed_bytes: usize) -> Result<(), SourceError> {
        // Stop and join any single-cursor background worker so hardware surfaces
        // and CUDA/D3D11 staging leases are released before dual-cursor decoders open.
        self.stream = None;
        let _ = self.cleanup.join_now();
        self.packet_ring = None;
        let start = self.current_frame.max(self.target);
        self.target = start;
        self.current_frame = start;
        self.exact_start = true;
        self.terminal = None;
        self.inputs.reset_consumed_window();
        self.inputs.clear_observed_codecs();
        let ring =
            self.inputs
                .open_packet_ring(start, max_compressed_bytes, self.analysis_stride)?;
        self.packet_ring = Some(ring);
        Ok(())
    }

    fn disable_packet_ring(&mut self) {
        if self.packet_ring.take().is_some() {
            self.target = self.current_frame;
            self.exact_start = true;
        }
    }

    fn packet_ring_budget_full(&self) -> bool {
        self.packet_ring
            .as_ref()
            .is_some_and(crate::packet_ring::DualCursorRing::analysis_budget_full)
    }
}

#[cfg(test)]
impl FileSource {
    pub(crate) fn packet_ring_peak_bytes(&self) -> usize {
        self.packet_ring
            .as_ref()
            .map_or(0, crate::packet_ring::DualCursorRing::peak_bytes)
    }
}

/// Settings differences for one camera, relative to its first recording.
#[derive(Default)]
pub struct RecordingInspection {
    /// Encoded dimensions of the first recording, if probing succeeded.
    pub first_size: Option<(u32, u32)>,
    /// Frame rate of the first recording as a numerator and denominator.
    pub first_rate: Option<(i32, i32)>,
    /// Human-readable inspection warnings, including cross-camera differences.
    pub warnings: Vec<String>,
    /// Diagnostic text for each recording, in input order. Empty entries have no reported issue.
    pub recording_warnings: Vec<String>,
    /// One flag per recording. Cross-camera differences mark the nonbaseline camera.
    pub different: Vec<bool>,
}

/// Inspect every selected recording independently of decoder initialization.
pub fn inspect_recordings(inputs: &[FileInput]) -> Vec<RecordingInspection> {
    probe_recordings_with_first(inputs, &[]).reports
}

/// Deduplicate inspection warnings across per-camera reports in first-seen
/// order so cross-camera diffs attached to multiple cameras log only once.
fn unique_report_warnings(reports: &[RecordingInspection]) -> Vec<&str> {
    let mut seen = std::collections::HashSet::new();
    reports
        .iter()
        .flat_map(|report| report.warnings.iter().map(String::as_str))
        .filter(|warning| seen.insert(*warning))
        .collect()
}

type ChainColorResult = Result<(bool, Vec<ColorMetadata>), (std::path::PathBuf, String)>;

#[derive(Clone, Copy)]
struct RateSpan {
    min: (u32, u32),
    max: (u32, u32),
}

struct ProbedRecordings {
    camera_rates: Vec<Option<Rational>>,
    /// Per-camera rate span when chained segments differ by > 1 ppm.
    camera_rate_nonuniform: Vec<Option<RateSpan>>,
    /// Global min/max rate across all known segments of all cameras.
    overall_known_fps: Option<RateSpan>,
    /// First detected indexed VFR gap `(path, indexed_frames, duration_secs)` per camera.
    camera_vfr_gap: Vec<Option<(std::path::PathBuf, u64, f64)>>,
    counts: Vec<Option<Vec<u64>>>,
    exact_counts: Vec<Vec<Option<u64>>>,
    seekable: Vec<bool>,
    chain_colors: Vec<ChainColorResult>,
    reports: Vec<RecordingInspection>,
}

fn probe_recordings_with_first(
    inputs: &[FileInput],
    first_segments: &[Option<crate::ffmpeg::decoder::RecordingMetadata>],
) -> ProbedRecordings {
    let mut overall_known_fps: Option<RateSpan> = None;
    let mut camera_rates = Vec::with_capacity(inputs.len());
    let mut camera_rate_nonuniform = Vec::with_capacity(inputs.len());
    let mut camera_vfr_gap = Vec::with_capacity(inputs.len());
    let mut reports = Vec::with_capacity(inputs.len());
    let mut cameras = Vec::with_capacity(inputs.len());
    let mut exact_counts = Vec::with_capacity(inputs.len());
    let mut seekable = Vec::with_capacity(inputs.len());
    let mut chain_colors = Vec::with_capacity(inputs.len());

    let counts = inputs
        .iter()
        .enumerate()
        .map(|(camera, input)| {
            let mut issues = RecordingInspection::default();
            let mut baseline = None;
            let mut cam_exact = Vec::with_capacity(input.len());
            let mut cam_seekable = true;
            let mut cam_rate = None;
            let mut cam_known_fps = None;
            let mut cam_rate_extrema: Option<RateSpan> = None;
            let mut cam_vfr: Option<(std::path::PathBuf, u64, f64)> = None;
            let mut cam_color: Option<ChainColorResult> = None;
            let first_path = input.first();

            let seg_counts: Option<Vec<u64>> = input
                .segments()
                .iter()
                .enumerate()
                .map(|(index, path)| {
                    let metadata = if index == 0
                        && let Some(Some(preprobed)) = first_segments.get(camera)
                    {
                        Ok(*preprobed)
                    } else {
                        crate::ffmpeg::decoder::probe_recording(path)
                    };
                    match metadata {
                        Ok(m) => {
                            if let Some(r) = m.rate.filter(|r| r.0 > 0 && r.1 > 0) {
                                let pair = (r.0 as u32, r.1 as u32);
                                let span = cam_rate_extrema.get_or_insert(RateSpan {
                                    min: pair,
                                    max: pair,
                                });
                                if crate::ffmpeg::decoder::compare_rates(pair, span.min).is_lt() {
                                    span.min = pair;
                                }
                                if crate::ffmpeg::decoder::compare_rates(pair, span.max).is_gt() {
                                    span.max = pair;
                                }
                                let global = overall_known_fps.get_or_insert(RateSpan {
                                    min: pair,
                                    max: pair,
                                });
                                if crate::ffmpeg::decoder::compare_rates(pair, global.min).is_lt() {
                                    global.min = pair;
                                }
                                if crate::ffmpeg::decoder::compare_rates(pair, global.max).is_gt() {
                                    global.max = pair;
                                }
                            }
                            if cam_vfr.is_none()
                                && let Some((frames, dur_secs)) = m.vfr_gap
                            {
                                cam_vfr = Some((path.clone(), frames, dur_secs));
                            }
                            if index == 0 {
                                issues.first_size = Some(m.size);
                                issues.first_rate = m.rate.map(|r| (r.0, r.1));
                                cam_rate = m.rate;
                                cam_color = Some(Ok((m.full_range, vec![m.color])));
                            } else if m.rate.is_none() {
                                cam_rate = None;
                            }
                            if let Some(reason) = frame_rate_mismatch(&mut cam_known_fps, m.rate)
                                && cam_color.as_ref().is_some_and(Result::is_ok)
                            {
                                cam_color = Some(Err((path.clone(), reason)));
                            } else if index > 0
                                && let Some(Ok((ref full_range, ref mut seg_colors))) = cam_color
                            {
                                let first_color = seg_colors[0];
                                if m.full_range != *full_range {
                                    cam_color = Some(Err((
                                        path.clone(),
                                        format!(
                                            "chained segment {}: format conversion: segment color ranges differ ({} and {})",
                                            path.display(),
                                            first_path.display(),
                                            path.display()
                                        ),
                                    )));
                                } else {
                                    match first_color.matches_description(m.color) {
                                        Ok(true) => seg_colors.push(m.color),
                                        Ok(false) => {
                                            cam_color = Some(Err((
                                                path.clone(),
                                                format!(
                                                    "chained segment {}: format conversion: segment color metadata differ ({}: {first_color}; {}: {})",
                                                    path.display(),
                                                    first_path.display(),
                                                    path.display(),
                                                    m.color
                                                ),
                                            )));
                                        }
                                        Err(reason) => {
                                            cam_color = Some(Err((
                                                path.clone(),
                                                format!(
                                                    "chained segment {}: format conversion: {reason}",
                                                    path.display()
                                                ),
                                            )));
                                        }
                                    }
                                }
                            }
                            let settings = (m.size, m.rate, m.rotation);
                            let first = *baseline.get_or_insert(settings);
                            issues.different.push(first != settings);
                            let mut warning = String::new();
                            if first != settings {
                                let mut diffs = Vec::new();
                                if first.0 != settings.0 {
                                    diffs.push(format!(
                                        "resolution {} × {} (expected {} × {})",
                                        settings.0.0, settings.0.1, first.0.0, first.0.1
                                    ));
                                }
                                if first.1 != settings.1 {
                                    diffs.push(format!(
                                        "frame rate {} (expected {})",
                                        recording_rate(settings.1),
                                        recording_rate(first.1)
                                    ));
                                }
                                if first.2 != settings.2 {
                                    diffs.push(format!(
                                        "rotation {}° (expected {}°)",
                                        settings.2, first.2
                                    ));
                                }
                                warning = format!(
                                    "{}: {}.",
                                    path.file_name()
                                        .unwrap_or(path.as_os_str())
                                        .to_string_lossy(),
                                    diffs.join("; ")
                                );
                                issues.warnings.push(warning.clone());
                            }
                            issues.recording_warnings.push(warning);
                            cam_exact.push(m.exact_frames);
                            cam_seekable &= m.seekable;
                            m.frames
                        }
                        Err(error) => {
                            cam_seekable = false;
                            if cam_color.as_ref().is_none_or(Result::is_ok) {
                                cam_color = Some(Err((
                                    path.clone(),
                                    format!("chained segment {}: {error}", path.display()),
                                )));
                            }
                            issues.different.push(true);
                            let warning = format!(
                                "{}: recording settings could not be checked: {error}",
                                path.display()
                            );
                            issues.warnings.push(warning.clone());
                            issues.recording_warnings.push(warning);
                            cam_exact.push(None);
                            None
                        }
                    }
                })
                .collect::<Vec<_>>()
                .into_iter()
                .collect();
            exact_counts.push(cam_exact);
            camera_rates.push(cam_rate);
            let nonuniform = cam_rate_extrema
                .filter(|span| !crate::ffmpeg::decoder::rates_within_1ppm(span.min, span.max));
            camera_rate_nonuniform.push(nonuniform);
            camera_vfr_gap.push(cam_vfr);
            seekable.push(cam_seekable);
            chain_colors.push(
                cam_color.unwrap_or_else(|| Ok((false, vec![ColorMetadata::default()]))),
            );
            reports.push(issues);
            cameras.push(baseline);
            seg_counts
        })
        .collect();

    if let Some(Some(first)) = cameras.first() {
        for (index, settings) in cameras.iter().enumerate().skip(1) {
            if let Some(settings) = settings {
                let mut diffs = Vec::new();
                if first.0 != settings.0 {
                    diffs.push(format!(
                        "Camera resolutions differ: {} × {} and {} × {}. Per-camera dimensions are supported; each camera needs its matching lens setup.",
                        first.0.0, first.0.1, settings.0.0, settings.0.1
                    ));
                }
                if let (Some(left), Some(right)) = (first.1, settings.1)
                    && left != right
                {
                    let left_fps = f64::from(left.0) / f64::from(left.1);
                    let right_fps = f64::from(right.0) / f64::from(right.1);
                    diffs.push(format!(
                        "Camera frame rates differ: {left_fps:.3} and {right_fps:.3} fps. Reco pairs frames at the slowest camera rate without frame interpolation."
                    ));
                }
                if !diffs.is_empty() {
                    reports[index].different.fill(true);
                    let joined = diffs.join("\n\n");
                    for warning in &mut reports[index].recording_warnings {
                        if !warning.is_empty() {
                            warning.push_str("\n\n");
                        }
                        warning.push_str(&joined);
                    }
                }
                reports[0].warnings.extend(diffs.clone());
                reports[index].warnings.extend(diffs);
            }
        }
    }

    ProbedRecordings {
        camera_rates,
        camera_rate_nonuniform,
        overall_known_fps,
        camera_vfr_gap,
        counts,
        exact_counts,
        seekable,
        chain_colors,
        reports,
    }
}

fn recording_rate(rate: Option<Rational>) -> String {
    rate.map_or_else(
        || "unknown".into(),
        |r| format!("{:.3} fps", f64::from(r.0) / f64::from(r.1)),
    )
}
