//! Detection scheduling, capture identity dedup, observation-age expiry, and tracker/panner dispatch.

use std::time::{Duration, Instant};

use super::{Session, SessionError};
use crate::detect::detector::{Detection, DetectorError, DetectorFrame, YuvView};
use crate::detect::mapped_detection::MappedDetection;
use crate::detect::panner::PanContext;
use crate::detect::pipeline_event::PipelineEvent;
use crate::detect::tracker::WorldState;
use crate::geometry::{CameraIndex, WorldPose};
use crate::log_throttle::LogThrottle;
use crate::render::color::{YuvColor, YuvSampleFormat};
use crate::render::planes::Nv12Planes;
use crate::source::{CaptureTiming, FrameSet};

impl Session {
    /// Whether detection is scheduled to run at `index` (always true at index 0 when attached).
    pub fn detection_due(&self, index: u64) -> bool {
        self.detector.is_some()
            && self.detection_interval > 0
            && index.is_multiple_of(self.detection_interval)
    }

    pub(super) fn emit_ai_events(
        &mut self,
        frame_start_ms: Option<f64>,
        world_ms: f64,
        detections: Vec<MappedDetection>,
        decision: Option<(WorldState, WorldPose)>,
    ) {
        let debug_event = decision.as_ref().and_then(|_| {
            self.panner
                .as_ref()
                .and_then(|p| p.debug_event(self.frame_count))
        });
        self.emit_ai_events_with_debug(frame_start_ms, world_ms, detections, decision, debug_event);
    }

    pub(super) fn emit_ai_events_with_debug(
        &mut self,
        frame_start_ms: Option<f64>,
        world_ms: f64,
        detections: Vec<MappedDetection>,
        decision: Option<(WorldState, WorldPose)>,
        panner_debug: Option<PipelineEvent>,
    ) {
        let Some(sink) = self.event_sink.as_deref_mut() else {
            return;
        };
        let frame_index = self.frame_count;
        if let Some(timestamp_ms) = frame_start_ms {
            sink.emit(PipelineEvent::FrameStart {
                frame_index,
                timestamp_ms,
            });
        }
        sink.emit(PipelineEvent::MappedDetections {
            frame_index,
            detections,
        });
        if let Some((world, pose)) = decision {
            sink.emit(PipelineEvent::WorldState {
                frame_index,
                timestamp_ms: world_ms,
                players: world.players,
                ball: world.ball,
            });
            sink.emit(PipelineEvent::PanDecision { frame_index, pose });
            if let Some(dbg) = panner_debug {
                sink.emit(dbg);
            }
        }
    }

    pub(super) fn request_current_pose(&mut self) -> WorldPose {
        let ms = self
            .session_start
            .map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
        let idx = self.frame_count;
        let decision = if self.panner.is_some() {
            let world = self.update_trackers(idx, ms);
            let pose = self.decide_pose_with_lookahead(&world, &[], idx, ms);
            Some((world, pose))
        } else {
            self.fresh_cameras.clear();
            None
        };
        let dets = self.last_detections.clone();
        self.emit_ai_events(None, ms, dets, decision);
        self.requested_world_pose
    }

    /// Update trackers only (no panner advance), consuming measurement freshness once.
    pub fn update_trackers(&mut self, _index: u64, timestamp_ms: f64) -> WorldState {
        let world = crate::detect::panner::run_trackers(
            self.player_tracker.as_mut(),
            self.ball_tracker.as_mut(),
            &self.last_detections,
            &self.fresh_cameras,
            timestamp_ms,
        );
        self.fresh_cameras.clear();
        world
    }

    pub(super) fn reset_speculative_tracking(&mut self) {
        self.clear_detection_cache();
        if let Some(f) = &mut self.detection_filter {
            f.reset();
        }
        if let Some(t) = &mut self.ball_tracker {
            t.reset();
        }
        if let Some(t) = &mut self.player_tracker {
            t.reset();
        }
    }

    pub(super) fn reset_autocam_state(&mut self) {
        self.reset_speculative_tracking();
        if let Some(p) = &mut self.panner {
            p.reset();
        }
    }

    pub(crate) fn decide_pose_with_lookahead(
        &mut self,
        world: &WorldState,
        futures: &[WorldState],
        index: u64,
        timestamp_ms: f64,
    ) -> WorldPose {
        let Some(panner) = self.panner.as_mut() else {
            return self.requested_world_pose;
        };
        let ctx = PanContext {
            frame_index: index,
            timestamp_ms,
            previous_pose: self.requested_world_pose,
            calibration: self.executor.calibration(),
        };
        self.requested_world_pose = panner.decide_with_lookahead(world, futures, &ctx);
        self.requested_world_pose
    }

    /// Run the attached detector over per-camera frames with capture-time dedup and world mapping.
    pub fn run_detection_frames(
        &mut self,
        frames: &[(CameraIndex, DetectorFrame<'_>)],
        capture_times_us: &[i64],
    ) -> Result<(), SessionError> {
        self.run_detection_frames_counted(frames, capture_times_us)
            .map(|_| ())
    }

    /// Run detection with capture-time deduplication, returning `true` iff `detector.detect`
    /// actually executed for at least one camera (not all cameras deduplicated/cached).
    fn run_detection_frames_counted(
        &mut self,
        frames: &[(CameraIndex, DetectorFrame<'_>)],
        capture_times_us: &[i64],
    ) -> Result<bool, SessionError> {
        let layout = self.stream_layout();
        let count = self.calibration().projection.camera_count();
        if self.detector.is_some() && layout.is_packed() {
            return Err(SessionError::Config(
                "object detection is not supported on frame-packed (stacked) streams".into(),
            ));
        }
        if (!capture_times_us.is_empty() && capture_times_us.len() != layout.stream_count())
            || capture_times_us.iter().any(|&t| t < 0)
            || frames.iter().any(|(cam, _)| *cam >= count)
        {
            return Err(SessionError::Config(
                "detection cameras and capture times must match the calibration".into(),
            ));
        }
        for (cam, _) in frames {
            if let (Some(&time), Some(Some(last))) = (
                capture_times_us.get(layout.camera_stream(*cam)),
                self.detected_capture_times.get(*cam),
            ) && time < *last
            {
                return Err(SessionError::Config(
                    "capture time precedes an already analysed image".into(),
                ));
            }
        }
        let camera_streams: Vec<usize> = (0..count).map(|c| layout.camera_stream(c)).collect();
        let Some(ref mut detector) = self.detector else {
            return Ok(false);
        };
        self.detected_capture_times.resize(count, None);
        self.detector_error_throttles
            .resize(count, LogThrottle::new());
        let (mut out, mut unsupported, mut executed) = (Vec::new(), None, false);
        for (cam, frame) in frames {
            let cap_t = capture_times_us.get(camera_streams[*cam]).copied();
            if cap_t.is_some() && self.detected_capture_times[*cam] == cap_t {
                continue;
            }
            executed = true;
            match detector.detect(*cam, frame) {
                Ok(v) => {
                    self.detector_error_throttles[*cam].reset();
                    self.detected_capture_times[*cam] = cap_t;
                    if !self.fresh_cameras.contains(cam) {
                        self.fresh_cameras.push(*cam);
                    }
                    self.last_detections.retain(|d| d.camera != *cam);
                    out.retain(|d: &Detection| d.camera != *cam);
                    out.extend(v);
                }
                Err(error) => {
                    if !self.fresh_cameras.contains(cam) {
                        self.last_detections.retain(|d| d.camera != *cam);
                    }
                    match error {
                        DetectorError::UnsupportedFrameKind => {
                            unsupported.get_or_insert_with(|| {
                                SessionError::Config(format!(
                                    "detector '{}' does not support {} input for camera {cam}",
                                    detector.name(),
                                    frame.variant_name()
                                ))
                            });
                        }
                        error => {
                            if let Some(emit) = self.detector_error_throttles[*cam]
                                .record_args(format_args!("{}: {error}", detector.name()))
                            {
                                log::warn!(
                                    "Session detector '{}' {cam:?}: {error}{}",
                                    detector.name(),
                                    emit.suffix()
                                );
                            }
                        }
                    }
                }
            }
        }
        if !out.is_empty() {
            let mapped = match self.map_detections(out) {
                Ok(m) => m,
                Err(error) => {
                    self.clear_detection_cache();
                    return Err(error);
                }
            };
            self.last_detections.extend(mapped);
            self.last_detections.sort_by_key(|d| d.camera);
        }
        unsupported.map_or(Ok(executed), Err)
    }

    pub(crate) fn expire_observations(
        &mut self,
        capture: Option<&CaptureTiming>,
        frame_seconds: f32,
    ) -> Result<(), SessionError> {
        let Some(capture) = capture else {
            return Ok(());
        };
        capture
            .validate(self.stream_layout().stream_count())
            .map_err(SessionError::Config)?;
        let Some(max_age) = capture.max_age_us else {
            return Ok(());
        };
        let interval_us =
            (f64::from(frame_seconds) * 1_000_000.0 * self.detection_interval as f64).ceil();
        if !interval_us.is_finite() || interval_us <= 0.0 || interval_us >= u64::MAX as f64 {
            return Err(SessionError::Config(
                "invalid detection interval duration".into(),
            ));
        }
        let limit = max_age.checked_add(interval_us as u64).ok_or_else(|| {
            SessionError::Config("observation retention duration overflow".into())
        })?;
        let retained = |cam: usize| {
            self.detected_capture_times
                .get(cam)
                .copied()
                .flatten()
                .is_some_and(|t| t <= capture.at_us && (capture.at_us - t) as u64 <= limit)
        };
        self.last_detections.retain(|d| retained(d.camera));
        self.fresh_cameras.retain(|&cam| retained(cam));
        Ok(())
    }

    pub(crate) fn run_cpu_detection(
        &mut self,
        frame: &FrameSet,
        capture_times_us: &[i64],
    ) -> Result<bool, SessionError> {
        if self.detector.is_some() && self.stream_layout().is_packed() {
            return Err(SessionError::Config(
                "object detection is not supported on frame-packed (stacked) streams".into(),
            ));
        }
        frame
            .validate_host_images(self.source_sizes())
            .map_err(SessionError::Config)?;
        let source_color = self.executor.source_color();
        let cpu_8bit_color = YuvColor {
            samples: YuvSampleFormat::Unorm8,
            ..source_color
        };
        let full_range = source_color.full_range;
        let has_detector = self.detector.is_some();
        let rotations = self.executor.camera_rotations();
        let camera_rot = |cam: usize| rotations.get(cam).copied().unwrap_or(0).rem_euclid(360);
        let mut rotated_yuv420p: Vec<Option<crate::source::Yuv420pData>> = Vec::new();
        let mut rotated_nv12: Vec<Option<crate::source::Nv12Data>> = Vec::new();
        let p010_scratch: Vec<crate::source::Nv12Data> = match frame {
            FrameSet::Yuv420p(cams) if has_detector => {
                rotated_yuv420p = cams
                    .iter()
                    .enumerate()
                    .map(|(c, d)| {
                        let rot = camera_rot(c);
                        (rot != 0).then(|| rotate_yuv420p_data(d, rot))
                    })
                    .collect();
                Vec::new()
            }
            FrameSet::Nv12(cams) if has_detector => {
                rotated_nv12 = cams
                    .iter()
                    .enumerate()
                    .map(|(c, d)| {
                        let rot = camera_rot(c);
                        (rot != 0).then(|| rotate_nv12_data(d, rot))
                    })
                    .collect();
                Vec::new()
            }
            FrameSet::P010(cams) => cams
                .iter()
                .enumerate()
                .map(|(c, d)| {
                    let y = d
                        .y
                        .iter()
                        .map(|&s| crate::render::color::downsample_p010_to_u8(s, full_range, false))
                        .collect();
                    let uv = d
                        .uv
                        .iter()
                        .map(|&s| crate::render::color::downsample_p010_to_u8(s, full_range, true))
                        .collect();
                    let nv = crate::source::Nv12Data::new(d.size, y, uv)
                        .expect("validated P010 dimensions match packed NV12 layout");
                    let rot = camera_rot(c);
                    if has_detector && rot != 0 {
                        rotate_nv12_data(&nv, rot)
                    } else {
                        nv
                    }
                })
                .collect(),
            _ => Vec::new(),
        };
        let frames: Vec<_> = match frame {
            FrameSet::Yuv420p(cams) => cams
                .iter()
                .enumerate()
                .map(|(c, d)| {
                    let d = rotated_yuv420p.get(c).and_then(|r| r.as_ref()).unwrap_or(d);
                    (
                        c,
                        DetectorFrame::Yuv(YuvView::packed_yuv420p(
                            d.size.0,
                            d.size.1,
                            &d.y,
                            &d.u,
                            &d.v,
                            cpu_8bit_color,
                        )),
                    )
                })
                .collect(),
            FrameSet::Nv12(cams) => cams
                .iter()
                .enumerate()
                .map(|(c, d)| {
                    let d = rotated_nv12.get(c).and_then(|r| r.as_ref()).unwrap_or(d);
                    let (w, h) = d.size();
                    (
                        c,
                        DetectorFrame::Yuv(YuvView::from_nv12(
                            w,
                            h,
                            Nv12Planes {
                                y: d.y_plane(),
                                uv: d.uv_plane(),
                                y_stride: d.y_stride(),
                                uv_stride: d.uv_stride(),
                            },
                            cpu_8bit_color,
                        )),
                    )
                })
                .collect(),
            FrameSet::P010(_) => p010_scratch
                .iter()
                .enumerate()
                .map(|(c, d)| {
                    let (w, h) = d.size();
                    (
                        c,
                        DetectorFrame::Yuv(YuvView::packed_nv12(
                            w,
                            h,
                            d.y_plane(),
                            d.uv_plane(),
                            cpu_8bit_color,
                        )),
                    )
                })
                .collect(),
            #[cfg(any(
                target_os = "linux",
                all(
                    feature = "gpu",
                    any(target_os = "macos", target_os = "ios", target_os = "windows")
                )
            ))]
            FrameSet::Native(_) => {
                if self.detector.is_some() {
                    return Err(SessionError::Config(
                        "object detection on native resident frames requires the `gpu` feature"
                            .into(),
                    ));
                }
                return Ok(false);
            }
        };
        self.run_detection_frames_counted(&frames, capture_times_us)
    }

    #[cfg(all(
        feature = "gpu",
        any(
            target_os = "linux",
            target_os = "macos",
            target_os = "ios",
            target_os = "windows"
        )
    ))]
    pub(super) fn detect_native(
        &mut self,
        native: &crate::source::NativeFrameSet,
        sequence: u64,
        due: bool,
        capture_times_us: &[i64],
    ) -> Result<bool, SessionError> {
        let _ = sequence;
        if !due {
            return Ok(false);
        }
        if self.stream_layout().is_packed() {
            return Err(SessionError::Config(
                "object detection is not supported on frame-packed (stacked) streams".into(),
            ));
        }
        use crate::source::NativeFrameSet;
        match native {
            #[cfg(target_os = "linux")]
            NativeFrameSet::Cuda(cams) => {
                let prefers_cuda = self
                    .detector
                    .as_ref()
                    .is_some_and(|d| d.prefers_cuda_nv12());
                if !prefers_cuda && self.executor.gpu().is_none() {
                    return Err(SessionError::Config(
                        "non-CUDA object detection on CUDA native frames requires the built-in GPU executor for Vulkan ownership transfer"
                            .into(),
                    ));
                }
                let base_color = self.executor.source_color();
                let frames: Vec<_> = cams
                    .iter()
                    .enumerate()
                    .map(|(cam, lease)| {
                        if prefers_cuda {
                            (cam, DetectorFrame::CudaNv12(lease.cuda_frame()))
                        } else {
                            let ((y_view, uv_view), f) = (lease.views(), lease.cuda_frame());
                            let color = YuvColor {
                                full_range: f.is_full_range,
                                samples: if f.is_10bit {
                                    YuvSampleFormat::P010
                                } else {
                                    YuvSampleFormat::Unorm8
                                },
                                ..base_color
                            };
                            (
                                cam,
                                DetectorFrame::WgpuNv12 {
                                    y_view,
                                    uv_view,
                                    width: f.width,
                                    height: f.height,
                                    rotation: f.rotation,
                                    color,
                                },
                            )
                        }
                    })
                    .collect();
                self.run_detection_frames_counted(&frames, capture_times_us)
            }
            #[cfg(target_os = "linux")]
            NativeFrameSet::DmaBuf(cams) => {
                if cams.iter().all(|f| f.is_nvmm()) {
                    let frames: Vec<_> = cams
                        .iter()
                        .enumerate()
                        .map(|(c, f)| (c, DetectorFrame::Nvmm(f)))
                        .collect();
                    self.run_detection_frames_counted(&frames, capture_times_us)
                } else if let Some(gpu) = self.executor.gpu() {
                    if let Some(views) = gpu.importer.dmabuf_views_for_sequence(sequence) {
                        self.run_wgpu_nv12_detection(&views, capture_times_us)
                    } else {
                        Ok(false)
                    }
                } else {
                    Err(SessionError::Config(
                        "object detection on non-NVMM DMA-BUF frames requires the built-in GPU executor"
                            .into(),
                    ))
                }
            }
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            NativeFrameSet::Metal(cams) => {
                if self
                    .detector
                    .as_ref()
                    .is_some_and(|d| d.prefers_wgpu_nv12())
                    && let Some(exec) = self.executor.gpu_mut()
                {
                    let gpu_ctx = exec.gpu.clone();
                    let imported = exec
                        .importer
                        .import_metal_frame(&gpu_ctx, cams)
                        .map_err(SessionError::ZeroCopy)?;
                    let views = imported.views();
                    return self.run_wgpu_nv12_detection(&views, capture_times_us);
                }
                let frames: Vec<_> = cams
                    .iter()
                    .enumerate()
                    .map(|(c, f)| {
                        (
                            c,
                            DetectorFrame::Metal {
                                cv_pixel_buffer: f.as_ptr(),
                                width: f.width(),
                                height: f.height(),
                            },
                        )
                    })
                    .collect();
                self.run_detection_frames_counted(&frames, capture_times_us)
            }
            #[cfg(target_os = "windows")]
            NativeFrameSet::D3d11(_) => {
                let Some(gpu) = self.executor.gpu() else {
                    return Err(SessionError::Config(
                        "object detection on D3D11 native frames requires the built-in GPU executor"
                            .into(),
                    ));
                };
                let Some(views) = gpu.importer.d3d11_views_for_sequence(sequence) else {
                    return Ok(false);
                };
                let res = self.run_wgpu_nv12_detection(&views, capture_times_us);
                let sync = self
                    .gpu_exec_ref()
                    .importer
                    .mark_d3d11_sequence_read(sequence)
                    .map_err(SessionError::ZeroCopy);
                let ran = res?;
                sync?;
                Ok(ran)
            }
        }
    }

    #[cfg(feature = "gpu")]
    pub(super) fn run_wgpu_nv12_detection(
        &mut self,
        views: &[(wgpu::TextureView, wgpu::TextureView)],
        capture_times_us: &[i64],
    ) -> Result<bool, SessionError> {
        crate::profile_scope!("detect_wgpu_nv12");
        let rotations = self.executor.camera_rotations();
        if rotations
            .iter()
            .any(|&r| !matches!(r.rem_euclid(360), 0 | 180))
        {
            return Err(SessionError::Config(format!(
                "GPU WgpuNv12 detection only supports 0° and 180° camera rotations (got {rotations:?}°)"
            )));
        }
        let sizes = self.source_sizes();
        let color = self.executor.source_color();
        let frames: Vec<_> = views
            .iter()
            .enumerate()
            .map(|(cam, (y_view, uv_view))| {
                let rotation = rotations.get(cam).copied().unwrap_or(0).rem_euclid(360);
                (
                    cam,
                    DetectorFrame::WgpuNv12 {
                        y_view,
                        uv_view,
                        width: sizes[cam].0,
                        height: sizes[cam].1,
                        rotation,
                        color,
                    },
                )
            })
            .collect();
        self.run_detection_frames_counted(&frames, capture_times_us)
    }

    pub(super) fn run_source_detection(
        &mut self,
        frame: &FrameSet,
        sequence: u64,
        capture: Option<&CaptureTiming>,
        frame_seconds: f32,
    ) -> Result<(Duration, Duration, bool), SessionError> {
        let expiry_t0 = Instant::now();
        self.expire_observations(capture, frame_seconds)?;
        let expiry = expiry_t0.elapsed();
        let cap_times = capture.map_or(&[][..], |c| c.times_us.as_slice());
        let due = self.detection_due(sequence);
        let det_t0 = Instant::now();
        let ran = match frame {
            #[cfg(all(
                feature = "gpu",
                any(
                    target_os = "linux",
                    target_os = "macos",
                    target_os = "ios",
                    target_os = "windows"
                )
            ))]
            FrameSet::Native(native) => self.detect_native(native, sequence, due, cap_times)?,
            _ => {
                if due {
                    self.run_cpu_detection(frame, cap_times)?
                } else {
                    false
                }
            }
        };
        Ok((
            expiry,
            if ran {
                det_t0.elapsed()
            } else {
                Duration::ZERO
            },
            ran,
        ))
    }

    fn map_detections(
        &mut self,
        mut detections: Vec<Detection>,
    ) -> Result<Vec<MappedDetection>, SessionError> {
        let cal = self.executor.calibration();
        if let Some(filter) = &mut self.detection_filter {
            filter.retain(cal, &mut detections)?;
        }
        Ok(detections
            .into_iter()
            .map(|d| MappedDetection {
                camera: d.camera,
                class_id: d.class_id,
                confidence: d.confidence,
                camera_center: (d.center_x, d.center_y),
                camera_size: (d.width, d.height),
                position: cal
                    .map_source_point(d.camera, [d.center_x, d.center_y])
                    .ok(),
            })
            .collect())
    }
}

fn rotate_plane_strided(src: &[u8], stride: usize, w: usize, h: usize, rotation: i32) -> Vec<u8> {
    let mut dst = Vec::with_capacity(w * h);
    match rotation.rem_euclid(360) {
        90 => {
            for dy in 0..w {
                for dx in 0..h {
                    dst.push(src[(h - 1 - dx) * stride + dy]);
                }
            }
        }
        180 => {
            for r in (0..h).rev() {
                dst.extend(src[r * stride..r * stride + w].iter().rev().copied());
            }
        }
        270 => {
            for dy in 0..w {
                for dx in 0..h {
                    dst.push(src[dx * stride + (w - 1 - dy)]);
                }
            }
        }
        _ => {
            for r in 0..h {
                dst.extend_from_slice(&src[r * stride..r * stride + w]);
            }
        }
    }
    dst
}

fn rotate_nv12_uv_strided(
    src: &[u8],
    stride: usize,
    uw: usize,
    uh: usize,
    rotation: i32,
) -> Vec<u8> {
    let row_bytes = uw * 2;
    let mut dst = Vec::with_capacity(row_bytes * uh);
    match rotation.rem_euclid(360) {
        90 => {
            for dy in 0..uw {
                for dx in 0..uh {
                    let i = (uh - 1 - dx) * stride + dy * 2;
                    dst.extend_from_slice(&src[i..i + 2]);
                }
            }
        }
        180 => {
            for r in (0..uh).rev() {
                for pair in src[r * stride..r * stride + row_bytes]
                    .chunks_exact(2)
                    .rev()
                {
                    dst.extend_from_slice(pair);
                }
            }
        }
        270 => {
            for dy in 0..uw {
                for dx in 0..uh {
                    let i = dx * stride + (uw - 1 - dy) * 2;
                    dst.extend_from_slice(&src[i..i + 2]);
                }
            }
        }
        _ => {
            for r in 0..uh {
                dst.extend_from_slice(&src[r * stride..r * stride + row_bytes]);
            }
        }
    }
    dst
}

fn rotate_yuv420p_data(
    d: &crate::source::Yuv420pData,
    rotation: i32,
) -> crate::source::Yuv420pData {
    let (w, h) = (d.size.0 as usize, d.size.1 as usize);
    let size = if matches!(rotation.rem_euclid(360), 90 | 270) {
        (d.size.1, d.size.0)
    } else {
        d.size
    };
    crate::source::Yuv420pData {
        size,
        y: rotate_plane_strided(&d.y, w, w, h, rotation),
        u: rotate_plane_strided(&d.u, w / 2, w / 2, h / 2, rotation),
        v: rotate_plane_strided(&d.v, w / 2, w / 2, h / 2, rotation),
    }
}

fn rotate_nv12_data(d: &crate::source::Nv12Data, rotation: i32) -> crate::source::Nv12Data {
    let (dw, dh) = d.size();
    let (w, h) = (dw as usize, dh as usize);
    let size = if matches!(rotation.rem_euclid(360), 90 | 270) {
        (dh, dw)
    } else {
        (dw, dh)
    };
    crate::source::Nv12Data::new(
        size,
        rotate_plane_strided(d.y_plane(), d.y_stride(), w, h, rotation),
        rotate_nv12_uv_strided(d.uv_plane(), d.uv_stride(), w / 2, h / 2, rotation),
    )
    .expect("rotated NV12 dimensions match packed output")
}
