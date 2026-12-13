//! Render and submit methods for [`StitchCore`](super::StitchCore).
//!
//! Contains the `submit_frame` push method (which runs detection,
//! ticks the panner, and reads back RGBA) and the low-level
//! `render_*_at_pose` methods (GPU-only, no readback).

use crate::geometry::RenderPose;
use crate::render::planes::Yuv420pPlanes;
use crate::stitch::Executor;

use super::types::StitchCoreError;

impl super::StitchCore {
    // -----------------------------------------------------------------
    // Submit / render
    // -----------------------------------------------------------------

    /// Submit a CPU-resident frame set and render the current pose.
    ///
    /// The panner-driven push entry for every CPU-resident format:
    /// runs detection on schedule, ticks the panner and coverage
    /// clamping to pick the viewport, renders, and returns tightly
    /// packed RGBA bytes (`output_width * output_height * 4`).
    ///
    /// The set length is validated against the projection's camera
    /// count by the executor. Detection consumes every camera.
    ///
    /// GPU-resident variants (shared-texture slots, D3D11, NVMM,
    /// Metal) are session-managed zero-copy paths, not push submits;
    /// they get a typed error here.
    pub fn submit_frame(
        &mut self,
        frames: &crate::source::FrameSet,
        frame_seconds: f32,
    ) -> Result<&[u8], StitchCoreError> {
        if !matches!(
            frames,
            crate::source::FrameSet::Yuv420p(_) | crate::source::FrameSet::Nv12(_)
        ) {
            return Err(StitchCoreError::Config(
                "submit_frame requires CPU-resident YUV420P or NV12 frames".into(),
            ));
        }
        frames
            .validate_host_images(self.source_sizes())
            .map_err(StitchCoreError::Config)?;
        self.anchor_session_start();
        if self.detection_due(self.frame_count) {
            self.run_cpu_detection(frames, &[])?;
        }
        let requested = self.request_current_pose();
        let pose = self.advance_pose(requested, self.frame_count, frame_seconds)?;
        self.submit_frame_at_pose(frames, pose)
    }

    /// Render CPU-resident inputs without advancing detection or camera control.
    pub(crate) fn submit_frame_at_pose(
        &mut self,
        frames: &crate::source::FrameSet,
        pose: RenderPose,
    ) -> Result<&[u8], StitchCoreError> {
        use crate::source::FrameSet;
        frames
            .validate_host_images(self.source_sizes())
            .map_err(StitchCoreError::Config)?;
        match frames {
            FrameSet::Yuv420p(cams) => {
                self.anchor_session_start();
                match &self.executor {
                    Executor::Cpu(_) => {
                        let planes: Vec<Yuv420pPlanes<'_>> =
                            cams.iter().map(|c| c.as_planes()).collect();
                        self.submit_cpu_yuv(&planes, pose)
                    }
                    #[cfg(feature = "gpu")]
                    Executor::Gpu(_) => self.submit_gpu_frames(frames, pose),
                }
            }
            FrameSet::Nv12(cams) => {
                self.anchor_session_start();
                match &self.executor {
                    Executor::Cpu(_) => {
                        let planes: Vec<crate::render::planes::Nv12Planes<'_>> =
                            cams.iter().map(|c| c.as_planes()).collect();
                        self.submit_cpu_nv12(&planes, pose)
                    }
                    #[cfg(feature = "gpu")]
                    Executor::Gpu(_) => self.submit_gpu_frames(frames, pose),
                }
            }
            _ => Err(StitchCoreError::Config(
                "GPU-resident frame sets are session-managed zero-copy paths; \
                 submit_frame takes CPU-resident sets (YUV420P / NV12)"
                    .into(),
            )),
        }
    }

    #[cfg(feature = "gpu")]
    fn submit_gpu_frames(
        &mut self,
        frames: &crate::source::FrameSet,
        pose: RenderPose,
    ) -> Result<&[u8], StitchCoreError> {
        let cmd = self
            .executor
            .gpu_mut()
            .expect("GPU submit")
            .render_frame_set(frames, pose)?;
        self.deliver_gpu_render(cmd)
    }

    /// CPU arm of the YUV submits: synchronous software stitch to RGBA.
    fn submit_cpu_yuv(
        &mut self,
        planes: &[Yuv420pPlanes<'_>],
        pose: RenderPose,
    ) -> Result<&[u8], StitchCoreError> {
        // Infallible on wgpu-free builds (single-variant enum); the gpu
        // build adds the second arm.
        #[allow(clippy::infallible_destructuring_match)]
        let cpu = match &self.executor {
            Executor::Cpu(cpu) => cpu,
            #[cfg(feature = "gpu")]
            Executor::Gpu(_) => unreachable!("routed from the CPU arm"),
        };
        let rgba = cpu.stitch_yuv(planes, pose)?;
        Ok(self.deliver_rgba_frame(rgba))
    }

    /// NV12 counterpart of [`Self::submit_cpu_yuv`].
    fn submit_cpu_nv12(
        &mut self,
        planes: &[crate::render::planes::Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<&[u8], StitchCoreError> {
        // See submit_cpu_yuv for the wgpu-free lint note.
        #[allow(clippy::infallible_destructuring_match)]
        let cpu = match &self.executor {
            Executor::Cpu(cpu) => cpu,
            #[cfg(feature = "gpu")]
            Executor::Gpu(_) => unreachable!("routed from the CPU arm"),
        };
        let rgba = cpu.stitch_nv12(planes, pose)?;
        Ok(self.deliver_rgba_frame(rgba))
    }

    #[cfg(feature = "gpu")]
    fn deliver_gpu_render(&mut self, cmd: wgpu::CommandBuffer) -> Result<&[u8], StitchCoreError> {
        // Queue ordering: `queue.write_texture` inside `render_frame_set` is
        // already enqueued; the pack submit processes the writes before its
        // compute pass reads the textures, and the subsequent stitch submit
        // reads the same textures into the render target. No-op when packer
        // is not enabled.
        self.pack_replay_from_pipeline();
        let Executor::Gpu(gpu) = &self.executor else {
            unreachable!("routed from the GPU arm");
        };
        let rgba = crate::gpu::readback_rgba_sync(gpu.gpu(), gpu.render_target(), Some(cmd))?;
        Ok(self.deliver_rgba_frame(rgba))
    }

    /// Store a stitched RGBA frame and return a borrowed view into it.
    fn deliver_rgba_frame(&mut self, rgba: Vec<u8>) -> &[u8] {
        self.frame_count += 1;
        self.rgba_frame = rgba;
        &self.rgba_frame
    }

    // -----------------------------------------------------------------
    // Preview mode (engine renders straight to a caller-supplied view)
    // -----------------------------------------------------------------

    /// Prepare a complete candidate for panorama, lens and recording draws.
    ///
    /// Owns the decoded inputs through upload or native staging. Provide the
    /// source's matrix and range and the clockwise rotations of native camera
    /// images in projection order. Host images already have their decoded
    /// orientation, and CUDA leases carry their own color and rotation.
    /// Source owners may be dropped after this call. D3D11 preparation waits
    /// for its staging query before returning a drawable frame.
    ///
    /// Keep the current frame until this returns successfully and release it
    /// when accepting its replacement. At most two frames from this engine
    /// may be held at once. See [`super::PreviewFrame`] for residency and
    /// completion guarantees.
    #[cfg(feature = "gpu")]
    pub fn prepare_preview_frame(
        &mut self,
        frames: crate::source::FrameSet,
        color: crate::render::color::YuvColor,
        rotations: &[i32],
    ) -> Result<super::PreviewFrame, StitchCoreError> {
        let gpu = self
            .executor
            .gpu_mut()
            .ok_or(StitchCoreError::RequiresGpu)?;
        Ok(gpu.prepare_preview_frame(frames, color, rotations)?)
    }

    /// Submit a prepared frame at the supplied pose, without detection or readback.
    ///
    /// The caller owns the target and controls the number of draws in flight.
    /// The view must be full, single-sampled and match the configured viewport,
    /// format and device. Keep any external target owner alive until the returned
    /// render submission completes.
    #[cfg(feature = "gpu")]
    pub fn render_to_view(
        &self,
        frame: &super::PreviewFrame,
        pose: RenderPose,
        view: &wgpu::TextureView,
    ) -> Result<wgpu::SubmissionIndex, StitchCoreError> {
        let gpu = self.executor.gpu().ok_or(StitchCoreError::RequiresGpu)?;
        let cmd = gpu.draw_preview(frame, pose, Some(view))?;
        Ok(gpu.gpu().queue().submit(Some(cmd)))
    }

    /// Render a single prepared camera through KB4 lens undistortion into a fresh
    /// sampleable `wgpu::Texture`.
    ///
    /// `output_size` is independent of the source camera resolution and may be
    /// downscaled. Correction strength comes from `lens.correction`.
    #[cfg(feature = "gpu")]
    pub fn render_lens_preview(
        &mut self,
        frame: &super::PreviewFrame,
        camera: usize,
        output_size: (u32, u32),
        lens: &crate::calibration::Lens,
        output_format: wgpu::TextureFormat,
    ) -> Result<wgpu::Texture, StitchCoreError> {
        let gpu = self
            .executor
            .gpu_mut()
            .ok_or(StitchCoreError::RequiresGpu)?;
        Ok(gpu.render_lens_preview(frame, camera, output_size, lens, output_format)?)
    }

    // Session encoding combines a single frame's rendering and conversion in one submission.

    /// Encode host YUV420P/NV12 input at an explicit pose, returning `(commands, upload_time, stitch_time)`.
    #[cfg(feature = "gpu")]
    pub(crate) fn render_frame_set_at_pose_timed(
        &mut self,
        frames: &crate::source::FrameSet,
        pose: RenderPose,
    ) -> Result<
        (
            wgpu::CommandBuffer,
            std::time::Duration,
            std::time::Duration,
        ),
        StitchCoreError,
    > {
        let Executor::Gpu(gpu) = &mut self.executor else {
            return Err(StitchCoreError::RequiresGpu);
        };
        Ok(gpu.render_frame_set_timed(frames, pose)?)
    }

    /// Encode imported NV12/P010 camera planes. Submit before another render changes the shared uniforms. Encoded commands retain wgpu bindings, not native producer-reuse protection.
    #[cfg(feature = "gpu")]
    pub(crate) fn render_imported_nv12_at_pose(
        &mut self,
        cameras: &[(&wgpu::TextureView, &wgpu::TextureView)],
        pose: RenderPose,
    ) -> Result<wgpu::CommandBuffer, StitchCoreError> {
        let Executor::Gpu(gpu) = &mut self.executor else {
            return Err(StitchCoreError::RequiresGpu);
        };
        Ok(gpu.render_imported_views(cameras, pose)?)
    }
}
