//! Per-frame render and encode methods for [`StitchSession`].
//!
//! These methods are called once per frame to render a frame set,
//! convert to NV12, and fan out to attached sinks.

use super::StitchSession;
use crate::geometry::RenderPose;
use crate::session::types::{FrameLoopContext, SessionError};
use crate::source::FrameSet;

impl StitchSession {
    /// Resolve the latest world-space camera decision for the next submitted frame.
    ///
    /// Manual source loops call this after detection and panner updates, before an explicit render-at-pose method. `frame_seconds` is the output frame duration, independent of processing time. The batch loop calls this automatically after the panner decision, for every frame residency.
    pub fn advance_render_pose(&mut self, frame_seconds: f32) -> Result<RenderPose, SessionError> {
        Ok(self.core.advance_pose(
            self.core.requested_world_pose,
            self.frame_count,
            frame_seconds,
        )?)
    }

    /// Full per-frame pipeline: detect, pose, render, replay, telemetry.
    ///
    /// Dispatches to the correct detection and render path per
    /// [`FrameSet`] variant. Every variant gets the same five stages;
    /// the dispatch inside each stage takes platform shortcuts (CUDA
    /// shared textures, Metal IOSurface import, D3D11 staging, etc.).
    ///
    /// `timing` carries prior producer work; `frame_t0` starts this processing segment.
    /// Queue residence is excluded from the accumulated host processing total.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "session_process_frame_any")
    )]
    pub(crate) fn process_frame_any(
        &mut self,
        frame: Option<&FrameSet>,
        elapsed: std::time::Duration,
        pts_us: Option<i64>,
        mut timing: crate::telemetry::FrameTiming,
        frame_t0: std::time::Instant,
        ctx: &FrameLoopContext,
    ) -> Result<(), SessionError> {
        #[allow(unused_mut)]
        let mut upload_time = std::time::Duration::ZERO;
        #[cfg(all(
            feature = "gpu",
            any(
                target_os = "linux",
                target_os = "macos",
                target_os = "ios",
                target_os = "windows"
            )
        ))]
        if let Some(FrameSet::Native(native)) = frame
            && self.current_vram_slot.is_none()
        {
            let sequence = self.frame_count;
            let lookahead_frames = self.lookahead_frames;
            let pixel_format = self.gpu_pixel_format;
            if let Some(exec) = self.core.executor.gpu_mut() {
                let staging_t0 = std::time::Instant::now();
                if exec
                    .prepare_immediate_native(native, sequence, lookahead_frames, pixel_format)
                    .map_err(SessionError::ZeroCopy)?
                {
                    upload_time = staging_t0.elapsed();
                }
            }
        }

        timing.upload = Some(timing.upload.unwrap_or_default() + upload_time);

        // In the buffered lookahead path, detection already ran during
        // the produce phase. Skip it here and go straight to pose.
        if !ctx.tracking_complete {
            let expiry_t0 = std::time::Instant::now();
            self.core
                .expire_observations(ctx.capture.as_ref(), ctx.frame_seconds)?;
            let expiry_time = expiry_t0.elapsed();
            let capture_times_us = ctx
                .capture
                .as_ref()
                .map_or(&[][..], |capture| capture.times_us.as_slice());
            let frame =
                frame.ok_or_else(|| SessionError::Config("missing input for detection".into()))?;
            let due = self.core.detection_due(self.frame_count);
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
                    self.detect_native(native, self.frame_count, due, capture_times_us)?
                }
                _ => {
                    if due {
                        self.core.run_cpu_detection(frame, capture_times_us)?;
                    }
                    due
                }
            };
            timing.detection = Some(if ran_detection {
                detect_t0.elapsed()
            } else {
                std::time::Duration::ZERO
            });
            let tracking_t0 = std::time::Instant::now();
            self.update_world_pose(elapsed)?;
            timing.tracking = Some(expiry_time + tracking_t0.elapsed());
        }

        // Resolve the presented render-space pose.
        let pose_t0 = std::time::Instant::now();
        let pos = self.advance_render_pose(ctx.frame_seconds)?;
        timing.tracking = Some(timing.tracking.unwrap_or_default() + pose_t0.elapsed());

        // ── 3. Render + replay ─────────────────────────────────────
        let render_t0 = std::time::Instant::now();
        match frame {
            #[cfg(feature = "gpu")]
            None if self.current_vram_slot.is_some() && ctx.tracking_complete => {
                self.render_staged_frame(self.current_vram_slot.unwrap(), pos, pts_us)?;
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
            Some(FrameSet::Native(native)) => {
                self.render_native_frame(native, pos, pts_us)?;
            }
            Some(frame) => {
                self.render_frame(frame, pos, pts_us)?;
            }
            None => {
                return Err(SessionError::Config(
                    "missing staged input for rendering".into(),
                ));
            }
        }
        let render_time = render_t0.elapsed();

        // ── 4. Telemetry (uniform for all paths) ───────────────────
        let stitch_time = render_time
            .saturating_sub(self.last_readback_time)
            .saturating_sub(self.last_submit_time);
        timing.stitch = Some(stitch_time);
        timing.readback = Some(self.last_readback_time);
        timing.submit = Some(self.last_submit_time);
        timing.total = Some(timing.total.unwrap_or_default() + frame_t0.elapsed());
        self.telemetry.record_frame(timing);
        self.publish_telemetry(false);

        Ok(())
    }

    /// Render a frame set at the supplied pose, deliver output to sinks and record replay when enabled.
    ///
    /// Handles CPU YUV420P/NV12 and, on Apple platforms, Metal-resident input. Other GPU inputs use the residency-specific render methods. Does not run detection, update trackers or resolve coverage.
    /// `pts_us` follows [`crate::sink::OutputFrame::pts_us`] and stays with this image through delayed readback.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "session_render_frame")
    )]
    pub fn render_frame(
        &mut self,
        frame: &FrameSet,
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        #[cfg(feature = "gpu")]
        if self.core.executor.gpu().is_some() {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            if let FrameSet::Native(native) = frame {
                return self.render_native_frame(native, pose, pts_us);
            }
            let render_buf = self.core.render_frame_set_at_pose(frame, pose)?;
            self.submit_render_output(render_buf, pts_us)?;
            self.core.pack_replay_from_pipeline();
            return Ok(());
        }

        let (width, height) = self.delivery_dims();
        let render_width = self.core.executor.viewport_size().width;
        let crate::core::types::RenderOutcome::Rgba(rgba) =
            self.core.submit_frame_at_pose(frame, pose)?
        else {
            unreachable!("software rendering is synchronous");
        };
        let convert_t0 = std::time::Instant::now();
        crate::render::nv12_cpu::rgba_to_nv12_with_color_into(
            rgba,
            render_width,
            width,
            height,
            self.delivery_color,
            &mut self.cpu_nv12,
        )?;
        self.last_readback_time = convert_t0.elapsed();
        let submit_t0 = std::time::Instant::now();
        super::sinks::deliver_frame(
            &mut self.sinks,
            crate::sink::OutputFrame {
                data: &self.cpu_nv12,
                width,
                height,
                format: crate::sink::PixelFormat::Nv12,
                pts_us,
            },
        )?;
        self.last_submit_time = submit_t0.elapsed();
        self.frame_count += 1;
        Ok(())
    }

    /// Process a frame from GPU-resident RGBA textures (e.g. Bayer demosaic output).
    ///
    /// Copies the RGBA textures into the stitch pipeline's input planes,
    /// renders the stitch, converts to NV12, and delivers to the sinks.
    /// This is the Bayer/GPU-RGBA equivalent of `render_frame` for
    /// YUV/NV12 paths - session features (sink fan-out, replay recording,
    /// frame counting) work automatically.
    /// `pts_us` follows [`crate::sink::OutputFrame::pts_us`].
    #[cfg(feature = "gpu")]
    pub fn render_frame_gpu_rgba(
        &mut self,
        left_rgba: &wgpu::Texture,
        right_rgba: &wgpu::Texture,
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        let render_buf = self
            .core
            .render_gpu_rgba_at_pose(left_rgba, right_rgba, pose)?;
        self.submit_render_output(render_buf, pts_us)?;
        self.core.pack_replay_from_pipeline();
        Ok(())
    }

    /// Render camera-ordered imported Y/UV views and deliver the output to sinks.
    ///
    /// Each input supplies full-size Y and half-size UV views on this device in matching NV12 or P010 format. Views must select the correct planes. Keep native owners alive and prevent producer reuse through GPU completion. Stereo replay uses the supplied views directly. `pts_us` follows [`crate::sink::OutputFrame::pts_us`].
    #[cfg(feature = "gpu")]
    pub fn render_frame_imported_nv12(
        &mut self,
        cameras: &[(&wgpu::TextureView, &wgpu::TextureView)],
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        let render_buf = self.core.render_imported_nv12_at_pose(cameras, pose)?;
        self.submit_render_output(render_buf, pts_us)?;

        if let [(ly, lu), (ry, ru)] = cameras {
            self.core.pack_gpu_stacked_replay_from_views(
                crate::gpu::yuv_stack_packer::StackedPackSource::Nv12 { y: ly, uv: lu },
                crate::gpu::yuv_stack_packer::StackedPackSource::Nv12 { y: ry, uv: ru },
            );
        }
        Ok(())
    }

    /// Import a native GPU-resident frame set and render it at `pose`.
    #[cfg(all(
        feature = "gpu",
        any(
            target_os = "linux",
            target_os = "macos",
            target_os = "ios",
            target_os = "windows"
        )
    ))]
    fn render_native_frame(
        &mut self,
        native: &crate::source::NativeFrameSet,
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        let sequence = self.frame_count;
        let imported = self
            .gpu_exec()
            .import_native_for_render(native, sequence)
            .map_err(SessionError::ZeroCopy)?;
        let views = imported.views();
        self.render_frame_imported_nv12(&views, pose, pts_us)
    }

    /// Render a staged lookahead slot and pack its stereo planes for replay when enabled.
    #[cfg(feature = "gpu")]
    fn render_staged_frame(
        &mut self,
        slot: usize,
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        let render_buf = self
            .gpu_exec()
            .render_staged_slot(slot, pose)
            .map_err(SessionError::ZeroCopy)?;
        self.submit_render_output(render_buf, pts_us)?;
        if self.core.stacked_atlas_dims().is_some()
            && let Some([[ly, lu], [ry, ru]]) = self.gpu_exec_ref().staged_stereo_views(slot)
        {
            use crate::gpu::yuv_stack_packer::StackedPackSource::Nv12;
            self.core.pack_gpu_stacked_replay_from_views(
                Nv12 { y: &ly, uv: &lu },
                Nv12 { y: &ry, uv: &ru },
            );
        }
        Ok(())
    }

    /// Submit a recorded render and fan the packed frame out to the
    /// attached sinks.
    ///
    /// Used with the zero-copy paths where decode threads write
    /// directly to GPU textures: the executor's render methods produce
    /// the command buffer, and this delivers it.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "session_submit_render")
    )]
    #[cfg(feature = "gpu")]
    pub(crate) fn submit_render_output(
        &mut self,
        render_commands: wgpu::CommandBuffer,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        // Field-path borrow: the output borrows the executor inside
        // `core` for the rest of the function, while the sink fan-out
        // below touches only session-owned fields.
        let readback_t0 = std::time::Instant::now();
        let output = self
            .core
            .executor
            .gpu_mut()
            .expect("the streaming session runs on the GPU executor")
            .convert_delivery(render_commands, pts_us)?;
        self.last_readback_time = readback_t0.elapsed();

        // First two calls return None (triple-buffer warmup).
        // From the third call onward, we get data from 2 frames ago.
        let submit_t0 = std::time::Instant::now();
        if let Some(frame) = output {
            super::sinks::deliver_frame(&mut self.sinks, frame)?;
        }
        self.last_submit_time = submit_t0.elapsed();

        self.frame_count += 1;
        Ok(())
    }

    /// Stage borrowed native images for buffered rendering.
    ///
    /// On Linux: copies from shared CUDA/Vulkan or NVMM textures into `VramPool`.
    /// On Windows: stages D3D11 frames into an expanded staging pool slot.
    /// Returns the rendering slot, or `None` for owned CPU/Metal frames.
    #[cfg(feature = "gpu")]
    pub(crate) fn copy_to_vram_pool(
        &mut self,
        frame: &FrameSet,
        produce_index: u64,
    ) -> Result<Option<usize>, SessionError> {
        #[cfg(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "ios",
            target_os = "windows"
        ))]
        if let FrameSet::Native(native) = frame {
            let lookahead_frames = self.lookahead_frames;
            let pixel_format = self.gpu_pixel_format;
            return self
                .gpu_exec()
                .stage_native_for_lookahead(native, produce_index, lookahead_frames, pixel_format)
                .map_err(SessionError::ZeroCopy);
        }
        let _ = (frame, produce_index);
        Ok(None)
    }

    // -----------------------------------------------------------------
    // Interactive preview + unified single-pass sink delivery
    // -----------------------------------------------------------------

    /// Prepare a complete candidate for interactive panorama, lens, and recording draws.
    ///
    /// Delegates to [`StitchCore::prepare_preview_frame`](crate::core::StitchCore::prepare_preview_frame).
    #[cfg(feature = "gpu")]
    pub fn prepare_preview_frame(
        &mut self,
        frames: FrameSet,
        color: crate::render::color::YuvColor,
        rotations: [i32; 2],
    ) -> Result<crate::core::PreviewFrame, SessionError> {
        Ok(self.core.prepare_preview_frame(frames, color, rotations)?)
    }

    /// Submit a prepared preview frame straight to a caller-supplied display view,
    /// without delivering to attached sinks.
    #[cfg(feature = "gpu")]
    pub fn render_to_view(
        &self,
        frame: &crate::core::PreviewFrame,
        pose: RenderPose,
        view: &wgpu::TextureView,
    ) -> Result<wgpu::SubmissionIndex, SessionError> {
        Ok(self.core.render_to_view(frame, pose, view)?)
    }

    /// Ensure the GPU delivery converter's matrix matches `matrix`, flushing any
    /// in-flight triple-buffered frames into attached sinks before switching.
    #[cfg(feature = "gpu")]
    fn ensure_preview_delivery_matrix(
        &mut self,
        matrix: crate::render::color::YuvMatrix,
    ) -> Result<(), SessionError> {
        let needs_switch = self
            .core
            .executor
            .gpu()
            .ok_or(crate::core::types::StitchCoreError::RequiresGpu)?
            .delivery_matrix_differs(matrix);
        if needs_switch {
            while let Some(exec) = self.core.executor.gpu_mut() {
                let Some(frame) = exec.flush_delivery()? else {
                    break;
                };
                super::sinks::deliver_frame(&mut self.sinks, frame)?;
            }
            if let Some(exec) = self.core.executor.gpu_mut() {
                exec.set_delivery_matrix(matrix);
            }
        }
        Ok(())
    }

    /// Present a prepared preview frame to `view`, and when output sinks are attached,
    /// fan the exact same stitched frame out to every sink in a single stitch render pass.
    ///
    /// When no sinks are attached, this draws directly to `view` with zero readback or
    /// intermediate copy overhead. When sinks are attached, the stitch renders once to
    /// the session's internal target, copies or blits to `view`, and runs GPU YUV
    /// conversion + readback in the same queue submission, preserving `pts_us` through
    /// the triple-buffered readback ring.
    #[cfg(feature = "gpu")]
    pub fn present_preview_frame(
        &mut self,
        frame: &crate::core::PreviewFrame,
        pose: RenderPose,
        view: &wgpu::TextureView,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        if !self.has_sinks() {
            self.core.render_to_view(frame, pose, view)?;
            return Ok(());
        }
        self.ensure_preview_delivery_matrix(frame.camera(0).1.color.matrix)?;
        let cmd = {
            let gpu = self
                .core
                .executor
                .gpu_mut()
                .ok_or(crate::core::types::StitchCoreError::RequiresGpu)?;
            gpu.pipeline.draw_preview_and_present(frame, pose, view)?
        };
        self.submit_render_output(cmd, pts_us)
    }

    /// Render a prepared preview frame to the session's internal target and deliver it
    /// to attached sinks without presenting to a display view.
    ///
    /// Useful for emitting a final hold frame when stopping a paused recording and for
    /// headless preview-to-sink verification.
    #[cfg(feature = "gpu")]
    pub fn render_prepared_frame(
        &mut self,
        frame: &crate::core::PreviewFrame,
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        self.ensure_preview_delivery_matrix(frame.camera(0).1.color.matrix)?;
        let cmd = {
            let gpu = self
                .core
                .executor
                .gpu_mut()
                .ok_or(crate::core::types::StitchCoreError::RequiresGpu)?;
            gpu.pipeline.draw_preview(frame, pose, None)?
        };
        self.submit_render_output(cmd, pts_us)
    }
}
