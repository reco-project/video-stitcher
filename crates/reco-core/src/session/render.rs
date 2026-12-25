//! Frame submission, packed sink delivery, preview presentation, and GPU stacked replay.

use std::time::{Duration, Instant};

use super::sinks::SubmitTiming;
use super::{Session, SessionError};
use crate::geometry::RenderPose;
#[cfg(feature = "gpu")]
use crate::gpu::yuv_stack_packer::{
    OutputTileSize, SourceFormat, StackGridLayout, StackedPackSource, YuvStackPacker,
};
#[cfg(feature = "gpu")]
use crate::render::color::effective_delivery_matrix;
use crate::render::planes::{Nv12Planes, P010Planes, Yuv420pPlanes};
#[cfg(feature = "gpu")]
use crate::render::renderer::InputFormat;
use crate::sink::{
    DeliveryTarget, HostOutputPlanesMut, OutputBufferFrame, PixelFormat, SinkBuffer,
};
use crate::source::FrameSet;
use crate::stitch::Executor;
use crate::telemetry::FrameTiming;

fn add_submit_timing(dst: &mut SubmitTiming, src: SubmitTiming) {
    dst.work += src.work;
    dst.wait += src.wait;
    dst.pacing_wait += src.pacing_wait;
}

fn delivery_color_for_format(
    mut base: crate::render::color::YuvColor,
    format: PixelFormat,
) -> crate::render::color::YuvColor {
    base.samples = if format == PixelFormat::P010 {
        crate::render::color::YuvSampleFormat::P010
    } else {
        crate::render::color::YuvSampleFormat::Unorm8
    };
    base
}

fn render_host_planes(
    executor: &mut Executor,
    frame: &FrameSet,
    pose: RenderPose,
    dims: (u32, u32),
    color: crate::render::color::YuvColor,
    planes: HostOutputPlanesMut<'_>,
) -> Result<Duration, SessionError> {
    let t0 = Instant::now();
    match executor {
        Executor::Cpu(cpu) => cpu.render_delivery_into_planes(frame, pose, dims, color, planes)?,
        Executor::Custom(custom) => {
            custom.render_delivery_into(frame, pose, dims, color, DeliveryTarget::Host(planes))?
        }
        #[cfg(feature = "gpu")]
        Executor::Gpu(_) => unreachable!("routed from non-GPU arm"),
    }
    Ok(t0.elapsed())
}

impl Session {
    /// Submit a CPU-resident frame set, run scheduled detection and pose resolution,
    /// stitch, and return tightly packed RGBA bytes (`output_width * output_height * 4`).
    pub fn submit_frame(
        &mut self,
        frames: &FrameSet,
        frame_seconds: f32,
    ) -> Result<&[u8], SessionError> {
        if !frames.is_host() {
            return Err(SessionError::Config(
                "submit_frame requires CPU-resident YUV420P or NV12 frames".into(),
            ));
        }
        frames
            .validate_host_images(self.source_sizes())
            .map_err(SessionError::Config)?;
        self.anchor_session_start();
        if self.detection_due(self.frame_count) {
            self.run_cpu_detection(frames, &[])?;
        }
        let requested = self.request_current_pose();
        let pose = self.advance_pose_for_current_frame(requested, frame_seconds)?;
        self.submit_frame_at_pose(frames, pose)
    }

    pub(crate) fn submit_frame_at_pose(
        &mut self,
        frames: &FrameSet,
        pose: RenderPose,
    ) -> Result<&[u8], SessionError> {
        frames
            .validate_host_images(self.source_sizes())
            .map_err(SessionError::Config)?;
        self.anchor_session_start();
        let rgba = match &mut self.executor {
            Executor::Cpu(_) => {
                let rgba = self.stitch_cpu_rgba(frames, pose)?;
                let _ = self.record_host_stacked_replay(frames);
                rgba
            }
            #[cfg(feature = "gpu")]
            Executor::Gpu(_) => {
                if !frames.is_host() {
                    return Err(SessionError::Config(
                        "submit_frame requires CPU-resident YUV420P or NV12 frames".into(),
                    ));
                }
                let cmd = self.gpu_exec().render_frame_set(frames, pose)?;
                self.pack_replay_from_pipeline();
                let _ = self.record_host_stacked_replay(frames);
                let gpu = self.gpu_exec_ref();
                let rgba =
                    crate::gpu::readback_rgba_sync(&gpu.gpu, gpu.render_target(), Some(cmd))?;
                gpu.flush_stitch_timestamps();
                rgba
            }
            Executor::Custom(custom) => {
                let rgba = custom.stitch_frame_set(frames, pose)?;
                let _ = self.record_host_stacked_replay(frames);
                rgba
            }
        };
        self.frame_count += 1;
        self.expire_finished_sinks();
        self.rgba_frame = rgba;
        Ok(&self.rgba_frame)
    }

    fn stitch_cpu_rgba(
        &self,
        frames: &FrameSet,
        pose: RenderPose,
    ) -> Result<Vec<u8>, SessionError> {
        let cpu = self.executor.cpu().expect("routed from CPU arm");
        match frames {
            FrameSet::Yuv420p(cams) => {
                let planes: Vec<Yuv420pPlanes<'_>> = cams.iter().map(|c| c.as_planes()).collect();
                Ok(cpu.stitch_yuv(&planes, pose)?)
            }
            FrameSet::Nv12(cams) => {
                let planes: Vec<Nv12Planes<'_>> = cams.iter().map(|c| c.as_planes()).collect();
                Ok(cpu.stitch_nv12(&planes, pose)?)
            }
            FrameSet::P010(cams) => {
                let planes: Vec<P010Planes<'_>> = cams.iter().map(|c| c.as_planes()).collect();
                Ok(cpu.stitch_p010(&planes, pose)?)
            }
            #[cfg(any(
                target_os = "linux",
                all(
                    feature = "gpu",
                    any(target_os = "macos", target_os = "ios", target_os = "windows")
                )
            ))]
            FrameSet::Native(_) => Err(SessionError::Config(
                "submit_frame requires CPU-resident YUV420P, NV12, or P010 frames".into(),
            )),
        }
    }

    fn record_direct_render(&mut self, mut timing: FrameTiming, total: Duration) {
        self.active_lookahead_frames = 0;
        timing.total = total;
        self.telemetry.record_frame_acquired();
        self.telemetry.record_frame(timing);
        self.publish_telemetry(false);
    }

    /// Render a frame set at `pose`, deliver packed output to sinks, and pack replay if enabled.
    ///
    /// Accepts host `Yuv420p` / `Nv12` frames on all targets, plus Apple Metal native
    /// frames on macOS/iOS. Use `render_frame_imported_nv12` (under `gpu`) or [`Self::run`]
    /// for Linux/Windows native GPU frames.
    pub fn render_frame(
        &mut self,
        frame: &FrameSet,
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        self.sync_sink_windows();
        self.expire_finished_sinks();
        let t0 = Instant::now();
        self.telemetry.anchor_manual_start(t0);
        let timing = self.render_frame_timed(frame, pose, pts_us)?;
        self.record_direct_render(timing, t0.elapsed());
        Ok(())
    }

    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "session_render_frame")
    )]
    pub(super) fn render_frame_timed(
        &mut self,
        frame: &FrameSet,
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<FrameTiming, SessionError> {
        #[cfg(feature = "gpu")]
        if self.executor.gpu().is_some() {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            if let FrameSet::Native(native) = frame {
                return self.render_native_frame_timed(native, pose, pts_us);
            }
            let gpu = self.try_gpu()?;
            let matrix = effective_delivery_matrix(gpu.color, gpu.output_color_mode);
            self.ensure_gpu_delivery_matrix(matrix)?;
            let (cmd, upload, stitch) = self.try_gpu_mut()?.render_frame_set_timed(frame, pose)?;
            let mut timing = self.submit_render_output(cmd, pts_us, upload, stitch)?;
            timing.replay =
                self.pack_replay_from_pipeline() + self.record_host_stacked_replay(frame);
            return Ok(timing);
        }

        self.validate_source_frame(frame)?;
        self.anchor_session_start();
        let delivery_format = self.delivery_format();
        let (width, height) = self.delivery_dims();
        if let Some(sink) = self
            .sinks
            .iter()
            .find(|s| s.expected_dims().is_some_and(|exp| exp != (width, height)))
        {
            let exp = sink.expected_dims().expect("matched Some above");
            return Err(SessionError::Config(format!(
                "delivery dimensions {width}x{height} do not match sink '{}' expected {}x{}",
                sink.name(),
                exp.0,
                exp.1
            )));
        }
        let frame_len = delivery_format.frame_bytes(width, height).ok_or_else(|| {
            SessionError::Config(format!(
                "output dimensions {width}x{height} are invalid for {delivery_format:?} delivery"
            ))
        })?;
        let had_sinks = !self.sinks.is_empty();
        let mut rendered_any = false;
        let mut stitch = Duration::ZERO;
        let mut sub = SubmitTiming::default();

        #[cfg(target_os = "linux")]
        self.deliver_dmabuf_sinks(
            frame,
            pose,
            (width, height),
            delivery_format,
            pts_us,
            &mut stitch,
            &mut sub,
            &mut rendered_any,
        )?;

        let cpu_indices: Vec<usize> = self
            .sinks
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (!s.is_dmabuf()).then_some(i))
            .collect();
        let pixel_format = if delivery_format == crate::sink::DeliveryFormat::Nv12
            && !cpu_indices.is_empty()
            && cpu_indices
                .iter()
                .all(|&idx| self.sinks[idx].prefers_yuv420p())
        {
            PixelFormat::Yuv420p
        } else {
            delivery_format.pixel_format()
        };
        let delivery_color = delivery_color_for_format(self.delivery_color, pixel_format);

        let cpu_handled = if cpu_indices.len() == 1 && self.sinks[cpu_indices[0]].has_buffer_pool()
        {
            self.try_deliver_direct_host_sink(
                cpu_indices[0],
                frame,
                pose,
                (width, height),
                delivery_color,
                pixel_format,
                pts_us,
                &mut stitch,
                &mut sub,
                &mut rendered_any,
            )?
        } else {
            false
        };

        if !cpu_handled && (!cpu_indices.is_empty() || !had_sinks) {
            let mut out = self.delivery_pool.checkout(frame_len);
            let planes = HostOutputPlanesMut::from_packed(pixel_format, (width, height), &mut out)
                .map_err(SessionError::Config)?;
            match render_host_planes(
                &mut self.executor,
                frame,
                pose,
                (width, height),
                delivery_color,
                planes,
            ) {
                Ok(dur) => {
                    stitch += dur;
                    rendered_any = true;
                }
                Err(err) => {
                    self.delivery_pool.recycle(out);
                    return Err(err);
                }
            }
            if cpu_indices.is_empty() {
                self.delivery_pool.recycle(out);
            } else {
                let owned = super::sinks::OwnedOutputFrame {
                    data: self.delivery_pool.share(out),
                    width,
                    height,
                    format: pixel_format,
                    pts_us,
                };
                add_submit_timing(
                    &mut sub,
                    super::sinks::deliver_owned_frame(
                        &mut self.sinks,
                        &mut self.retired_sinks,
                        &owned,
                    )?,
                );
            }
        }

        let replay = if frame.is_host() {
            self.record_host_stacked_replay(frame)
        } else {
            Duration::ZERO
        };
        self.frame_count += 1;
        Ok(FrameTiming {
            stitch,
            readback: Duration::ZERO,
            replay,
            submit: sub.work,
            sink_wait: sub.wait,
            pacing_wait: sub.pacing_wait,
            output_delivered: rendered_any,
            skipped_render: !rendered_any,
            ..Default::default()
        })
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn deliver_dmabuf_sinks(
        &mut self,
        frame: &FrameSet,
        pose: RenderPose,
        dims: (u32, u32),
        delivery_format: crate::sink::DeliveryFormat,
        pts_us: Option<i64>,
        stitch: &mut Duration,
        sub: &mut SubmitTiming,
        rendered_any: &mut bool,
    ) -> Result<(), SessionError> {
        let format = delivery_format.pixel_format();
        let color = delivery_color_for_format(self.delivery_color, format);
        let mut i = 0;
        while i < self.sinks.len() {
            if !self.sinks[i].is_dmabuf() {
                i += 1;
                continue;
            }
            let acquired = match self.sinks[i].acquire_buffer(dims.0, dims.1, format) {
                Ok((Some(buf), t)) => {
                    add_submit_timing(sub, t);
                    Ok(buf)
                }
                Ok((None, t)) => {
                    add_submit_timing(sub, t);
                    Err(self.sinks[i]
                        .record_invalid_buffer("DMA-BUF sink returned no output buffer".into()))
                }
                Err(err) => Err(err),
            };
            let mut acquired = match acquired {
                Ok(buf) => buf,
                Err(err) => {
                    super::sinks::handle_sink_error(
                        &mut self.sinks,
                        &mut self.retired_sinks,
                        i,
                        err,
                    )?;
                    continue;
                }
            };
            let validated_info = match &acquired.buffer {
                SinkBuffer::DmaBuf(d) => {
                    let info = d.info();
                    crate::sink::validate_dmabuf_output(&info, dims, format).map(|()| info)
                }
                SinkBuffer::Host(_) => {
                    Err("DMA-BUF sink returned a host buffer instead of a DMA-BUF surface".into())
                }
            };
            let info = match validated_info {
                Ok(info) => info,
                Err(reason) => {
                    drop(acquired);
                    let err = self.sinks[i].record_invalid_buffer(reason);
                    super::sinks::handle_sink_error(
                        &mut self.sinks,
                        &mut self.retired_sinks,
                        i,
                        err,
                    )?;
                    continue;
                }
            };
            let t0 = Instant::now();
            let render_res = match (&mut self.executor, &mut acquired.buffer) {
                (Executor::Custom(custom), SinkBuffer::DmaBuf(d)) => custom.render_delivery_into(
                    frame,
                    pose,
                    dims,
                    color,
                    crate::sink::DeliveryTarget::DmaBuf {
                        info,
                        buffer: d.as_mut(),
                    },
                ),
                (Executor::Cpu(_), _) => unreachable!("DMA-BUF sink requires CustomExecutor"),
                #[cfg(feature = "gpu")]
                (Executor::Gpu(_), _) => unreachable!("routed from non-GPU arm"),
                (_, SinkBuffer::Host(_)) => unreachable!("validated as SinkBuffer::DmaBuf above"),
            };
            if let Err(err) = render_res {
                drop(acquired);
                return Err(err.into());
            }
            *stitch += t0.elapsed();
            *rendered_any = true;
            let out_frame = OutputBufferFrame {
                buffer: acquired.buffer,
                width: dims.0,
                height: dims.1,
                format,
                pts_us,
            };
            match self.sinks[i].deliver_buffer(out_frame, acquired.lease) {
                Ok(t) => {
                    add_submit_timing(sub, t);
                    i += 1;
                }
                Err(err) => super::sinks::handle_sink_error(
                    &mut self.sinks,
                    &mut self.retired_sinks,
                    i,
                    err,
                )?,
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_deliver_direct_host_sink(
        &mut self,
        idx: usize,
        frame: &FrameSet,
        pose: RenderPose,
        dims: (u32, u32),
        color: crate::render::color::YuvColor,
        format: PixelFormat,
        pts_us: Option<i64>,
        stitch: &mut Duration,
        sub: &mut SubmitTiming,
        rendered_any: &mut bool,
    ) -> Result<bool, SessionError> {
        enum RenderOutcome {
            Ok(Duration),
            Invalid(String),
            ExecErr(SessionError),
        }

        let mut acquired = match self.sinks[idx].acquire_buffer(dims.0, dims.1, format) {
            Ok((Some(buf), t)) => {
                add_submit_timing(sub, t);
                buf
            }
            Ok((None, t)) => {
                add_submit_timing(sub, t);
                return Ok(false);
            }
            Err(err) => {
                super::sinks::handle_sink_error(
                    &mut self.sinks,
                    &mut self.retired_sinks,
                    idx,
                    err,
                )?;
                return Ok(true);
            }
        };
        let outcome = match &mut acquired.buffer {
            SinkBuffer::Host(host) if host.dims() != dims => RenderOutcome::Invalid(format!(
                "sink buffer dims {:?} do not match requested {}x{}",
                host.dims(),
                dims.0,
                dims.1
            )),
            SinkBuffer::Host(host) if host.format() != format => RenderOutcome::Invalid(format!(
                "sink buffer format {:?} does not match requested {format:?}",
                host.format()
            )),
            SinkBuffer::Host(host) => {
                let planes = host.planes_mut();
                match planes.validate(dims, format) {
                    Ok(()) => {
                        match render_host_planes(
                            &mut self.executor,
                            frame,
                            pose,
                            dims,
                            color,
                            planes,
                        ) {
                            Ok(dur) => RenderOutcome::Ok(dur),
                            Err(err) => RenderOutcome::ExecErr(err),
                        }
                    }
                    Err(reason) => RenderOutcome::Invalid(reason),
                }
            }
            #[cfg(target_os = "linux")]
            SinkBuffer::DmaBuf(_) => RenderOutcome::Invalid(
                "CpuBytes sink returned a DMA-BUF surface instead of a host buffer".into(),
            ),
        };
        match outcome {
            RenderOutcome::Ok(dur) => {
                *stitch += dur;
                *rendered_any = true;
                let out_frame = OutputBufferFrame {
                    buffer: acquired.buffer,
                    width: dims.0,
                    height: dims.1,
                    format,
                    pts_us,
                };
                match self.sinks[idx].deliver_buffer(out_frame, acquired.lease) {
                    Ok(t) => add_submit_timing(sub, t),
                    Err(err) => super::sinks::handle_sink_error(
                        &mut self.sinks,
                        &mut self.retired_sinks,
                        idx,
                        err,
                    )?,
                }
                Ok(true)
            }
            RenderOutcome::ExecErr(err) => {
                drop(acquired);
                Err(err)
            }
            RenderOutcome::Invalid(reason) => {
                drop(acquired);
                let err = self.sinks[idx].record_invalid_buffer(reason);
                super::sinks::handle_sink_error(
                    &mut self.sinks,
                    &mut self.retired_sinks,
                    idx,
                    err,
                )?;
                Ok(true)
            }
        }
    }

    /// Render camera-ordered imported Y/UV texture views and deliver packed output to sinks.
    #[cfg(feature = "gpu")]
    pub fn render_frame_imported_nv12(
        &mut self,
        cameras: &[(&wgpu::TextureView, &wgpu::TextureView)],
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        self.sync_sink_windows();
        self.expire_finished_sinks();
        let t0 = Instant::now();
        self.telemetry.anchor_manual_start(t0);
        let timing = self.render_frame_imported_nv12_timed(cameras, pose, pts_us)?;
        self.record_direct_render(timing, t0.elapsed());
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(super) fn render_frame_imported_nv12_timed(
        &mut self,
        cameras: &[(&wgpu::TextureView, &wgpu::TextureView)],
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<FrameTiming, SessionError> {
        let gpu = self.try_gpu()?;
        let matrix = effective_delivery_matrix(gpu.color, gpu.output_color_mode);
        self.ensure_gpu_delivery_matrix(matrix)?;
        let t0 = Instant::now();
        let cmd = self.try_gpu_mut()?.render_imported_views(cameras, pose)?;
        let mut timing = self.submit_render_output(cmd, pts_us, Duration::ZERO, t0.elapsed())?;
        if let [(ly, lu), (ry, ru)] = cameras {
            timing.replay = self.pack_gpu_stacked_replay_from_views(
                StackedPackSource::Nv12 { y: ly, uv: lu },
                StackedPackSource::Nv12 { y: ry, uv: ru },
            );
        }
        Ok(timing)
    }

    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "session_render_native")
    )]
    #[cfg(all(
        feature = "gpu",
        any(
            target_os = "linux",
            target_os = "macos",
            target_os = "ios",
            target_os = "windows"
        )
    ))]
    pub(super) fn render_native_frame_timed(
        &mut self,
        native: &crate::source::NativeFrameSet,
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<FrameTiming, SessionError> {
        let seq = self.frame_count;
        let t0 = Instant::now();
        let exec = self.gpu_exec();
        let imported = exec
            .importer
            .import_for_render(&exec.gpu, &exec.stream_layout.stream_sizes, native, seq)
            .map_err(SessionError::ZeroCopy)?;
        let import_time = t0.elapsed();
        let views = imported.views();
        let res = self.render_frame_imported_nv12_timed(&views, pose, pts_us);
        #[cfg(target_os = "windows")]
        let d3d11_sync = {
            let crate::source::NativeFrameSet::D3d11(_) = native;
            self.gpu_exec_ref()
                .importer
                .mark_d3d11_sequence_read(seq)
                .map_err(SessionError::ZeroCopy)
        };
        let mut timing = res?;
        #[cfg(target_os = "windows")]
        d3d11_sync?;
        timing.stitch += import_time;
        Ok(timing)
    }

    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "session_render_staged")
    )]
    #[cfg(feature = "gpu")]
    pub(super) fn render_staged_frame_timed(
        &mut self,
        slot: usize,
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<FrameTiming, SessionError> {
        let gpu = self.try_gpu()?;
        let matrix = effective_delivery_matrix(gpu.color, gpu.output_color_mode);
        self.ensure_gpu_delivery_matrix(matrix)?;
        let t0 = Instant::now();
        let cmd = self
            .gpu_exec()
            .render_staged_slot(slot, pose)
            .map_err(SessionError::ZeroCopy)?;
        let res = self.submit_render_output(cmd, pts_us, Duration::ZERO, t0.elapsed());
        let mut replay = Duration::ZERO;
        if res.is_ok()
            && self.stacked_atlas_dims().is_some()
            && let Some([[ly, lu], [ry, ru]]) =
                self.gpu_exec_ref().importer.staged_stereo_views(slot)
        {
            replay = self.pack_gpu_stacked_replay_from_views(
                StackedPackSource::Nv12 { y: &ly, uv: &lu },
                StackedPackSource::Nv12 { y: &ry, uv: &ru },
            );
        }
        #[cfg(target_os = "windows")]
        let d3d11_sync = self
            .gpu_exec_ref()
            .importer
            .mark_d3d11_slot_read(slot)
            .map_err(SessionError::ZeroCopy);
        let mut timing = res?;
        #[cfg(target_os = "windows")]
        d3d11_sync?;
        timing.replay = replay;
        Ok(timing)
    }

    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "session_submit_render")
    )]
    #[cfg(feature = "gpu")]
    pub(super) fn submit_render_output(
        &mut self,
        render_commands: wgpu::CommandBuffer,
        pts_us: Option<i64>,
        upload: Duration,
        stitch: Duration,
    ) -> Result<FrameTiming, SessionError> {
        self.delivery_delay_frames = crate::gpu::yuv_converter::YuvConverter::LATENCY_FRAMES;
        let t0 = Instant::now();
        let pool = &self.delivery_pool;
        let output = self
            .executor
            .gpu_mut()
            .expect("GPU executor")
            .convert_delivery_into(render_commands, pts_us, |len| pool.checkout(len))?;
        let readback = t0.elapsed();
        let output_delivered = output.is_some();
        let sub = if let Some(out) = output {
            if self.sinks.is_empty() {
                self.delivery_pool.recycle(out.data);
                SubmitTiming::default()
            } else {
                let frame = super::sinks::OwnedOutputFrame {
                    data: self.delivery_pool.share(out.data),
                    width: out.dims.0,
                    height: out.dims.1,
                    format: out.format.pixel_format(),
                    pts_us: out.pts_us,
                };
                super::sinks::deliver_owned_frame(&mut self.sinks, &mut self.retired_sinks, &frame)?
            }
        } else {
            SubmitTiming::default()
        };
        self.frame_count += 1;
        Ok(FrameTiming {
            upload,
            stitch,
            readback,
            submit: sub.work,
            sink_wait: sub.wait,
            pacing_wait: sub.pacing_wait,
            output_delivered,
            ..Default::default()
        })
    }

    #[cfg(feature = "gpu")]
    pub(super) fn copy_to_vram_pool(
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
        if let FrameSet::Native(native) = frame
            && self.executor.gpu().is_some()
        {
            let (lookahead, formats) = (self.lookahead_frames, self.gpu_pixel_formats.clone());
            let exec = self.gpu_exec();
            return exec
                .importer
                .stage_for_lookahead(
                    &exec.gpu,
                    &exec.stream_layout.stream_sizes,
                    native,
                    produce_index,
                    lookahead,
                    &formats,
                )
                .map_err(SessionError::ZeroCopy);
        }
        let _ = (frame, produce_index);
        Ok(None)
    }

    /// Prepare a candidate frame for interactive panorama, lens, and recording draws.
    #[cfg(feature = "gpu")]
    pub fn prepare_preview_frame(
        &mut self,
        frames: FrameSet,
        color: crate::render::color::YuvColor,
        rotations: &[i32],
    ) -> Result<super::PreviewFrame, SessionError> {
        Ok(self
            .try_gpu_mut()?
            .prepare_preview_frame(frames, color, rotations)?)
    }

    /// Submit a prepared preview frame straight to a caller-supplied display view without sink delivery.
    #[cfg(feature = "gpu")]
    pub fn render_to_view(
        &self,
        frame: &super::PreviewFrame,
        pose: RenderPose,
        view: &wgpu::TextureView,
    ) -> Result<wgpu::SubmissionIndex, SessionError> {
        let gpu = self.try_gpu()?;
        let cmd = gpu.draw_preview(frame, pose, Some(view))?;
        let sub = gpu.gpu.queue().submit(Some(cmd));
        frame.mark_d3d11_read()?;
        gpu.collect_stitch_timestamps();
        Ok(sub)
    }

    /// Render a single prepared camera through KB4 lens undistortion into a fresh texture.
    #[cfg(feature = "gpu")]
    pub fn render_lens_preview(
        &mut self,
        frame: &super::PreviewFrame,
        camera: usize,
        output_size: (u32, u32),
        lens: &crate::calibration::Lens,
        output_format: wgpu::TextureFormat,
    ) -> Result<wgpu::Texture, SessionError> {
        Ok(self.try_gpu_mut()?.render_lens_preview(
            frame,
            camera,
            output_size,
            lens,
            output_format,
        )?)
    }

    #[cfg(feature = "gpu")]
    fn ensure_gpu_delivery_matrix(
        &mut self,
        matrix: crate::render::color::YuvMatrix,
    ) -> Result<(), SessionError> {
        if self.try_gpu()?.delivery_matrix_differs(matrix) {
            self.flush_gpu_delivery()?;
        }
        self.try_gpu_mut()?.set_delivery_matrix(matrix);
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn submit_preview_render(
        &mut self,
        frame: &super::PreviewFrame,
        pose: RenderPose,
        present_view: Option<&wgpu::TextureView>,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        self.sync_sink_windows();
        self.expire_finished_sinks();
        let total_t0 = Instant::now();
        self.telemetry.anchor_manual_start(total_t0);
        let matrix = effective_delivery_matrix(frame.camera(0).1.color, self.output_color_mode());
        self.ensure_gpu_delivery_matrix(matrix)?;
        let stitch_t0 = Instant::now();
        let exec = self.try_gpu_mut()?;
        let cmd = match present_view {
            Some(view) => exec.draw_preview_and_present(frame, pose, view)?,
            None => exec.draw_preview(frame, pose, None)?,
        };
        let res = self.submit_render_output(cmd, pts_us, Duration::ZERO, stitch_t0.elapsed());
        let d3d11_sync = frame.mark_d3d11_read();
        let timing = res?;
        d3d11_sync?;
        self.record_direct_render(timing, total_t0.elapsed());
        Ok(())
    }

    /// Present a prepared preview frame to `view`, fanning the same stitched render
    /// out to attached recording sinks in a single stitch pass when sinks are attached.
    #[cfg(feature = "gpu")]
    pub fn present_preview_frame(
        &mut self,
        frame: &super::PreviewFrame,
        pose: RenderPose,
        view: &wgpu::TextureView,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        if !self.has_sinks() {
            self.active_lookahead_frames = 0;
            self.delivery_delay_frames = 0;
            self.render_to_view(frame, pose, view)?;
            self.expire_finished_sinks();
            return Ok(());
        }
        self.submit_preview_render(frame, pose, Some(view), pts_us)
    }

    /// Render a prepared preview frame to the session's internal target and deliver to sinks.
    #[cfg(feature = "gpu")]
    pub fn render_prepared_frame(
        &mut self,
        frame: &super::PreviewFrame,
        pose: RenderPose,
        pts_us: Option<i64>,
    ) -> Result<(), SessionError> {
        self.submit_preview_render(frame, pose, None, pts_us)
    }

    /// Enable the GPU-packed stacked replay path for two equal-sized YUV420P/NV12 cameras.
    #[cfg(feature = "gpu")]
    pub fn enable_gpu_stacked_replay(
        &mut self,
        layout: StackGridLayout,
        output_size: OutputTileSize,
    ) -> Result<(), SessionError> {
        let gpu = self.executor.gpu().ok_or(SessionError::RequiresGpu)?;
        let displayed_equal = match gpu.stream_layout.stream_sizes.as_slice() {
            [l, r] => {
                let l_ori = gpu.orientations.first().copied().unwrap_or(0);
                let r_ori = gpu.orientations.get(1).copied().unwrap_or(0);
                crate::render::displayed_stream_size(*l, l_ori)
                    == crate::render::displayed_stream_size(*r, r_ori)
            }
            _ => false,
        };
        if gpu.calibration.projection.camera_count() != 2
            || gpu.stream_layout.is_packed()
            || !displayed_equal
        {
            return Err(SessionError::Config(
                "GPU stacked replay requires two separate equal-sized camera streams".into(),
            ));
        }
        let source_format = match gpu.input_format {
            InputFormat::Yuv420p => SourceFormat::Yuv420p,
            InputFormat::Nv12 | InputFormat::P010 => SourceFormat::Nv12,
            InputFormat::Rgba => {
                return Err(SessionError::Config(
                    "GPU stacked replay requires YUV420P, NV12, or P010 input".into(),
                ));
            }
        };
        let packer = YuvStackPacker::new(&gpu.gpu, layout, output_size, source_format)?;
        let (aw, ah) = packer.atlas_dims();
        log::info!(
            "reco-core: replay pack path = GPU shader (tiles {}x{}, N={}, atlas {}x{}, {:?})",
            output_size.width,
            output_size.height,
            layout.capacity(),
            aw,
            ah,
            source_format
        );
        self.stacked_packer = Some(packer);
        Ok(())
    }

    /// Attach a host-memory stacked replay recorder (invoked once per rendered frame).
    pub fn set_stacked_host_recorder(
        &mut self,
        recorder: Box<dyn super::StackedReplayHostRecorder>,
    ) {
        self.clear_stacked_host_recorder();
        self.stacked_host_recorder = Some(recorder);
    }

    /// Flush, finalize, and detach the host-memory stacked replay recorder.
    pub fn clear_stacked_host_recorder(&mut self) {
        if let Some(mut recorder) = self.stacked_host_recorder.take() {
            recorder.flush();
            recorder.finish();
        }
    }

    fn record_host_stacked_replay(&mut self, frames: &FrameSet) -> Duration {
        let Some(ref mut recorder) = self.stacked_host_recorder else {
            return Duration::ZERO;
        };
        let t0 = Instant::now();
        recorder.record_frame(frames);
        t0.elapsed()
    }

    /// Attach a GPU-packed stacked replay atlas recorder.
    #[cfg(feature = "gpu")]
    pub fn set_stacked_gpu_recorder(&mut self, recorder: Box<dyn super::StackedReplayGpuRecorder>) {
        self.clear_stacked_gpu_recorder();
        self.stacked_gpu_recorder = Some(recorder);
    }

    /// Flush, finalize, and detach the GPU-packed replay recorder.
    #[cfg(feature = "gpu")]
    pub fn clear_stacked_gpu_recorder(&mut self) {
        if let Some(ref mut recorder) = self.stacked_gpu_recorder {
            if let (Some(packer), Some(exec)) = (&mut self.stacked_packer, self.executor.gpu()) {
                loop {
                    match packer.read_oldest(&exec.gpu) {
                        Ok(Some(atlas)) => recorder.record_atlas(&atlas),
                        Ok(None) => break,
                        Err(err) => {
                            log::warn!(
                                "GPU stacked replay flush readback failed; discarding remaining buffered frames: {err}"
                            );
                            recorder.mark_error();
                            packer.discard_pending();
                            break;
                        }
                    }
                }
            }
            recorder.flush();
        }
        if let Some(mut recorder) = self.stacked_gpu_recorder.take() {
            recorder.finish();
        }
    }

    /// Atlas dimensions `(width, height)` when GPU stacked replay is enabled.
    #[cfg(feature = "gpu")]
    pub fn stacked_atlas_dims(&self) -> Option<(u32, u32)> {
        self.stacked_packer.as_ref().map(|p| p.atlas_dims())
    }

    #[cfg(feature = "gpu")]
    fn pack_gpu_stacked_replay_from_views(
        &mut self,
        left: StackedPackSource<'_>,
        right: StackedPackSource<'_>,
    ) -> Duration {
        crate::profile_scope!("replay_pack_from_views");
        let Some(ref mut packer) = self.stacked_packer else {
            return Duration::ZERO;
        };
        let t0 = Instant::now();
        let exec = self
            .executor
            .gpu()
            .expect("stacked packer implies GPU executor");
        packer.set_full_range(exec.color.full_range);
        packer.set_orientations(&exec.orientations);
        let gpu = &exec.gpu;
        let mut enc = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("session_gpu_stacked_pack_ext"),
            });
        let cap = packer.layout().capacity();
        if cap >= 1 {
            packer.pack_tile_from_views(gpu, &mut enc, 0, left);
        }
        if cap >= 2 {
            packer.pack_tile_from_views(gpu, &mut enc, 1, right);
        }
        {
            crate::profile_scope!("replay_copy_to_staging");
            packer.copy_to_staging(&mut enc);
            let sub = gpu.queue().submit(Some(enc.finish()));
            packer.record_submission(sub);
        }
        {
            crate::profile_scope!("replay_poll_and_record");
            match packer.poll_ready(gpu) {
                Ok(Some(atlas)) => {
                    if let Some(ref mut rec) = self.stacked_gpu_recorder {
                        rec.record_atlas(&atlas);
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    log::warn!("GPU stacked replay readback failed; dropping frame: {err}");
                    if let Some(ref mut rec) = self.stacked_gpu_recorder {
                        rec.mark_error();
                    }
                }
            }
        }
        t0.elapsed()
    }

    #[cfg(feature = "gpu")]
    fn pack_replay_from_pipeline(&mut self) -> Duration {
        crate::profile_scope!("replay_drive_pack");
        if self.stacked_packer.is_none() {
            return Duration::ZERO;
        }
        let exec = self
            .executor
            .gpu()
            .expect("stacked packer implies GPU executor");
        let ((ly, lu, lv), (ry, ru, rv)) = (exec.plane_views(0), exec.plane_views(1));
        let (left, right) = match exec.input_format {
            InputFormat::Yuv420p => (
                StackedPackSource::Yuv420p {
                    y: &ly,
                    u: &lu,
                    v: &lv,
                },
                StackedPackSource::Yuv420p {
                    y: &ry,
                    u: &ru,
                    v: &rv,
                },
            ),
            InputFormat::Nv12 | InputFormat::P010 => (
                StackedPackSource::Nv12 { y: &ly, uv: &lu },
                StackedPackSource::Nv12 { y: &ry, uv: &ru },
            ),
            InputFormat::Rgba => return Duration::ZERO,
        };
        self.pack_gpu_stacked_replay_from_views(left, right)
    }
}
