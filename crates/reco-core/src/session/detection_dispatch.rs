//! Detection entry points for [`StitchSession`].
//!
//! Each `detect_and_update_world_pose_*` variant wraps its residency's
//! handles into per-camera [`DetectorFrame`]s and hands them to the
//! engine ([`StitchCore::run_detection_frames`]), which owns the
//! detector, the schedule, panorama mapping, and the tracker/panner
//! chain. The session-side job is purely "wrap residency handles into
//! frames"; these wrappers live beside the platform residency state
//! they read and move wherever that state moves.

use super::StitchSession;
use crate::core::StitchCore;
use crate::detect::detector::DetectorFrame;
use crate::session::types::SessionError;
use crate::source::FrameSet;

impl StitchSession {
    /// Dispatch detection for a native GPU-resident frame set.
    ///
    /// Returns `Ok(true)` if detection actually executed, or `Ok(false)` when
    /// the frame was not due or (on D3D11) had no staged views for `sequence`.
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
        if self.core.stream_layout().is_packed() {
            return Err(SessionError::Config(
                "object detection is not supported on frame-packed (stacked) streams".into(),
            ));
        }
        use crate::source::NativeFrameSet;
        match native {
            #[cfg(target_os = "linux")]
            NativeFrameSet::Cuda(cameras) => {
                let frames: Vec<_> = if self.core.detector_prefers_cuda_nv12() {
                    cameras
                        .iter()
                        .enumerate()
                        .map(|(camera, lease)| {
                            (camera, DetectorFrame::CudaNv12(lease.cuda_frame()))
                        })
                        .collect()
                } else {
                    cameras
                        .iter()
                        .enumerate()
                        .map(|(camera, lease)| {
                            let (y_view, uv_view) = lease.views();
                            let frame = lease.cuda_frame();
                            (
                                camera,
                                DetectorFrame::WgpuNv12 {
                                    y_view,
                                    uv_view,
                                    width: frame.width,
                                    height: frame.height,
                                    rotation: frame.rotation,
                                },
                            )
                        })
                        .collect()
                };
                self.core.run_detection_frames(&frames, capture_times_us)?;
                Ok(true)
            }
            #[cfg(target_os = "linux")]
            NativeFrameSet::DmaBuf(cameras) => {
                if cameras.iter().all(|frame| frame.is_nvmm()) {
                    let frames: Vec<_> = cameras
                        .iter()
                        .enumerate()
                        .map(|(camera, frame)| (camera, DetectorFrame::Nvmm(frame)))
                        .collect();
                    self.core.run_detection_frames(&frames, capture_times_us)?;
                    Ok(true)
                } else {
                    let Some(views) = self
                        .core
                        .executor
                        .gpu()
                        .and_then(|exec| exec.importer.dmabuf_views_for_sequence(sequence))
                    else {
                        return Ok(false);
                    };
                    self.run_wgpu_nv12_detection(&views, capture_times_us)?;
                    Ok(true)
                }
            }
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            NativeFrameSet::Metal(cameras) => {
                let frames: Vec<_> = cameras
                    .iter()
                    .enumerate()
                    .map(|(camera, frame)| {
                        (
                            camera,
                            DetectorFrame::Metal {
                                cv_pixel_buffer: frame.as_ptr(),
                                width: frame.width(),
                                height: frame.height(),
                            },
                        )
                    })
                    .collect();
                self.core.run_detection_frames(&frames, capture_times_us)?;
                Ok(true)
            }
            #[cfg(target_os = "windows")]
            NativeFrameSet::D3d11(_) => {
                let Some(views) = self
                    .gpu_exec_ref()
                    .importer
                    .d3d11_views_for_sequence(sequence)
                else {
                    return Ok(false);
                };
                self.run_wgpu_nv12_detection(&views, capture_times_us)?;
                Ok(true)
            }
        }
    }

    #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
    pub(super) fn run_wgpu_nv12_detection(
        &mut self,
        views: &[(wgpu::TextureView, wgpu::TextureView)],
        capture_times_us: &[i64],
    ) -> Result<(), SessionError> {
        crate::profile_scope!("detect_wgpu_nv12");
        let sizes = self.core.source_sizes();
        if self
            .camera_rotations
            .iter()
            .any(|&rotation| !matches!(rotation.rem_euclid(360), 0 | 180))
        {
            return Err(SessionError::Config(format!(
                "GPU WgpuNv12 detection only supports 0° and 180° camera rotations (got {:?}°)",
                self.camera_rotations
            )));
        }
        let frames: Vec<_> = views
            .iter()
            .enumerate()
            .map(|(camera, (y_view, uv_view))| {
                (
                    camera,
                    DetectorFrame::WgpuNv12 {
                        y_view,
                        uv_view,
                        width: sizes[camera].0,
                        height: sizes[camera].1,
                        rotation: self
                            .camera_rotations
                            .get(camera)
                            .copied()
                            .unwrap_or(0)
                            .rem_euclid(360),
                    },
                )
            })
            .collect();
        self.core.run_detection_frames(&frames, capture_times_us)?;
        Ok(())
    }

    /// Shared detection skeleton: gate by the engine's schedule, let
    /// the closure feed the engine's detector, then drive the
    /// tracker/panner chain.
    ///
    /// Every `detect_and_update_world_pose_*` variant is a one-liner
    /// wrapper that passes a closure here. Adding a new detection
    /// backend means writing one closure, not copying 15 lines.
    fn detect_and_update_world_pose_with(
        &mut self,
        elapsed: std::time::Duration,
        detect_fn: impl FnOnce(&mut StitchCore) -> Result<(), crate::core::types::StitchCoreError>,
    ) -> Result<(), SessionError> {
        let due = self.core.detection_due(self.frame_count);
        if due {
            detect_fn(&mut self.core)?;
        }
        self.update_world_pose(elapsed)
    }

    /// Run detection + trackers only (no panner). For the lookahead
    /// produce phase where we want the WorldState but don't want to
    /// advance the panner.
    pub(crate) fn detect_and_track_only(
        &mut self,
        frame: &FrameSet,
        elapsed: std::time::Duration,
        produce_index: u64,
        capture: Option<&crate::source::CaptureTiming>,
        frame_seconds: f32,
    ) -> Result<
        (
            crate::detect::tracker::WorldState,
            crate::telemetry::FrameTiming,
        ),
        SessionError,
    > {
        let expiry_t0 = std::time::Instant::now();
        self.core.expire_observations(capture, frame_seconds)?;
        let expiry_time = expiry_t0.elapsed();
        let capture_times_us = capture.map_or(&[][..], |capture| capture.times_us.as_slice());
        let due = self.core.detection_due(produce_index);
        let detect_t0 = std::time::Instant::now();
        let ran_detection = match frame {
            #[cfg(all(
                feature = "gpu",
                any(
                    target_os = "linux",
                    target_os = "macos",
                    target_os = "ios",
                    target_os = "windows"
                )
            ))]
            FrameSet::Native(native) => {
                self.detect_native(native, produce_index, due, capture_times_us)?
            }
            _ => {
                if due {
                    self.core.run_cpu_detection(frame, capture_times_us)?;
                }
                due
            }
        };

        let detection = if ran_detection {
            detect_t0.elapsed()
        } else {
            std::time::Duration::ZERO
        };
        let tracking_t0 = std::time::Instant::now();
        let world = self
            .core
            .update_trackers(produce_index, elapsed.as_secs_f64() * 1000.0);
        Ok((
            world,
            crate::telemetry::FrameTiming {
                detection: Some(detection),
                tracking: Some(expiry_time + tracking_t0.elapsed()),
                ..Default::default()
            },
        ))
    }

    /// Run detection on a CPU-resident frame set (YUV420P / NV12).
    /// Capture timing follows [`crate::source::SourceFrame::capture`]. `frame_seconds` is the nominal media frame duration, used to bridge scheduled detection gaps, not processing elapsed time.
    pub fn detect_and_update_world_pose(
        &mut self,
        frame: &FrameSet,
        capture: Option<&crate::source::CaptureTiming>,
        frame_seconds: f32,
        elapsed: std::time::Duration,
    ) -> Result<(), SessionError> {
        self.core.expire_observations(capture, frame_seconds)?;
        let capture_times_us = capture.map_or(&[][..], |capture| capture.times_us.as_slice());
        self.detect_and_update_world_pose_with(elapsed, |core| {
            core.run_cpu_detection(frame, capture_times_us)
        })
    }

    /// Whether detection should run on the current frame.
    pub fn detection_due(&self) -> bool {
        self.core.detection_due(self.frame_count)
    }

    /// Run detection on CPU-resident RGBA frames.
    pub fn detect_and_update_world_pose_rgba(
        &mut self,
        left_rgba: &[u8],
        right_rgba: &[u8],
        width: u32,
        height: u32,
        elapsed: std::time::Duration,
    ) -> Result<(), SessionError> {
        self.detect_and_update_world_pose_with(elapsed, |core| {
            core.run_detection_frames(
                &[
                    (
                        0,
                        DetectorFrame::Rgba {
                            data: left_rgba,
                            width,
                            height,
                        },
                    ),
                    (
                        1,
                        DetectorFrame::Rgba {
                            data: right_rgba,
                            width,
                            height,
                        },
                    ),
                ],
                &[],
            )
        })
    }

    /// Run detection on CUDA-resident RGBA frames (Bayer zero-copy).
    #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
    #[allow(clippy::too_many_arguments)]
    pub fn detect_and_update_world_pose_cuda_rgba(
        &mut self,
        left_ptr: crate::interop::cuda::CUdeviceptr,
        left_pitch: usize,
        right_ptr: crate::interop::cuda::CUdeviceptr,
        right_pitch: usize,
        width: u32,
        height: u32,
        elapsed: std::time::Duration,
    ) -> Result<(), SessionError> {
        self.detect_and_update_world_pose_with(elapsed, |core| {
            core.run_detection_frames(
                &[
                    (
                        0,
                        DetectorFrame::CudaRgba {
                            ptr: left_ptr,
                            pitch: left_pitch,
                            width,
                            height,
                        },
                    ),
                    (
                        1,
                        DetectorFrame::CudaRgba {
                            ptr: right_ptr,
                            pitch: right_pitch,
                            width,
                            height,
                        },
                    ),
                ],
                &[],
            )
        })
    }

    /// Update the requested world pose from cached detections and record tracking telemetry.
    ///
    /// With a panner attached, runs trackers and asks it for a pose. Without one, neither tracking nor the stored request advances. Does not run inference, resolve coverage or render a frame.
    pub fn update_world_pose(&mut self, elapsed: std::time::Duration) -> Result<(), SessionError> {
        let stats = self.core.dispatch_pose(
            self.frame_count,
            elapsed.as_secs_f64() * 1000.0,
            "StitchSession",
        );
        self.telemetry
            .record_detections(stats.detections, stats.active_tracks, stats.ball_present);
        Ok(())
    }
}
