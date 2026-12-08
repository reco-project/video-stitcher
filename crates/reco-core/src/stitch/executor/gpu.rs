//! GPU executor: rendering, resident-frame imports and readback ownership.

use super::{StitchError, StitchExecutor};
use crate::calibration::Calibration;
use crate::geometry::RenderPose;
use crate::gpu::{
    GpuContext,
    rgba_readback::RgbaReadback,
    yuv_converter::{YuvConvertError, YuvConverter},
};
use crate::render::planes::Nv12Planes;
use crate::render::viewport::ViewportSize;
use crate::render::{pipeline::StitchPipeline, renderer::InputFormat};
use crate::sink::{DeliveryFormat, OutputFrame};
use std::collections::VecDeque;

/// Image storage and its associated timestamps have one invalidation lifetime.
struct GpuDelivery {
    converter: YuvConverter,
    pending_pts: VecDeque<Option<i64>>,
}

/// Configuration for building a [`GpuExecutor`].
///
/// Owns everything the GPU pipeline needs to know about the frames it
/// will stitch: the calibration document, the output viewport, and the
/// source dimensions and pixel formats. The projection is the
/// document's projection (zero-copy). Engine-level concerns (detection,
/// trackers, replay) deliberately live on
/// [`StitchCore`](crate::core::StitchCore), not here.
pub struct GpuExecutorConfig {
    /// Camera calibration document.
    pub calibration: Calibration,
    /// Output viewport dimensions.
    pub viewport_size: ViewportSize,
    /// Fixed decoded `(width, height)` for each camera in projection order.
    pub source_sizes: Vec<(u32, u32)>,
    /// Input pixel format.
    pub input_format: InputFormat,
    /// GPU render-target format. `Rgba8Unorm` suits every compositor
    /// consumer; `Bgra8Unorm` matches native Windows DirectX surfaces
    /// for consumers that prefer to swizzle on upload instead of on
    /// readback. `Rgb10a2Unorm` selects P010 delivery and requires even viewport dimensions.
    ///
    /// Planar (L-shape) GPU compositing tracks base-surface coverage in
    /// destination alpha and requires a 4-channel color format with an alpha
    /// channel (such as `Rgba8Unorm`, `Bgra8Unorm`, `Rgb10a2Unorm`, or
    /// `Rgba16Float`). Alpha-free formats (such as `R8Unorm`, `Rg8Unorm`, or
    /// `Rg11b10Ufloat`) are rejected at construction with
    /// [`StitchError::Pipeline`] wrapping
    /// [`PipelineError::InvalidConfig`](crate::render::pipeline::PipelineError::InvalidConfig).
    pub output_format: wgpu::TextureFormat,
    /// Whether source YUV uses full-range (JPEG) quantization.
    pub full_range: bool,
}

impl GpuExecutorConfig {
    /// New config with required fields only; defaults everywhere else
    /// (1080p viewport, `Rgba8Unorm` output, limited-range YUV).
    pub fn new(
        calibration: Calibration,
        source_sizes: Vec<(u32, u32)>,
        input_format: InputFormat,
    ) -> Self {
        Self {
            calibration,
            viewport_size: ViewportSize {
                width: 1920,
                height: 1080,
            },
            source_sizes,
            input_format,
            output_format: wgpu::TextureFormat::Rgba8Unorm,
            full_range: false,
        }
    }
}

/// GPU executor - the sole owner of the wgpu `StitchPipeline` and of
/// the projection geometry bound to it.
///
/// [`StitchCore`](crate::core::StitchCore) holds one of these as its
/// render substrate and drives the streaming paths (pipelined readback,
/// zero-copy imports, preview-to-view) through it. The synchronous
/// [`StitchExecutor::stitch`] path renders one frame and blocks on a private readback ring,
/// for callers that want "planes in, RGBA out" with no pipelining.
pub struct GpuExecutor {
    pub(crate) pipeline: StitchPipeline,
    /// Native imports and lookahead staging. Populated lazily by the
    /// native import/stage methods; empty for pure CPU-frame consumers.
    pub(crate) importer: crate::interop::importer::NativeImporter,
    /// Prepared 2-slot preview frame storage, sharing native import caches
    /// through `importer`.
    preview: crate::render::preview::PreviewStorage,
    /// Readback ring for the synchronous [`StitchExecutor::stitch`]
    /// path, created on first use so engine-embedded executors (which
    /// read back through the engine's own pipelined ring) never
    /// allocate it. Invalidated when output dimensions change.
    sync_readback: Option<RgbaReadback>,
    /// Triple-buffered delivery for encoders and preview taps.
    /// Invalidated on resize, including when rounded NV12 dimensions are unchanged.
    delivery: Option<GpuDelivery>,
    delivery_format: DeliveryFormat,
    delivery_color: crate::render::color::YuvColor,
}

impl GpuExecutor {
    /// Build a GPU executor. `gpu` is injected so reco-core does not
    /// pull an async runtime into non-test code; callers create it via
    /// [`GpuContext::new`].
    pub fn new(gpu: GpuContext, config: GpuExecutorConfig) -> Result<Self, StitchError> {
        let projection = config.calibration.projection.geometry();
        // Fail fast on CPU-only projections: binding a placeholder
        // program would render garbage frames instead of an error.
        let Some(program) = projection.gpu_program() else {
            log::warn!(
                "GpuExecutor: projection '{}' has no GPU program yet; refusing construction (the CPU executor covers it)",
                projection.name()
            );
            return Err(StitchError::NoGpuProgram {
                projection: projection.name(),
            });
        };
        log::info!(
            "GpuExecutor: projection '{}' from the calibration projection supplies the GPU program and coverage",
            projection.name()
        );
        let delivery_format = if config.output_format == wgpu::TextureFormat::Rgb10a2Unorm {
            YuvConverter::validate_layout(
                &gpu,
                config.viewport_size.width,
                config.viewport_size.height,
                DeliveryFormat::P010,
            )
            .map_err(|error| StitchError::InvalidConfig(error.to_string()))?;
            DeliveryFormat::P010
        } else {
            DeliveryFormat::Nv12
        };
        // Calibration validation happens once, inside with_gpu.
        let mut pipeline = StitchPipeline::with_gpu(
            gpu,
            &program,
            config.calibration,
            config.viewport_size,
            config.source_sizes,
            config.output_format,
            config.input_format,
        )?;
        pipeline.set_full_range(config.full_range);
        Ok(Self {
            pipeline,
            importer: crate::interop::importer::NativeImporter::default(),
            preview: Default::default(),
            sync_readback: None,
            delivery: None,
            delivery_format,
            delivery_color: Default::default(),
        })
    }

    pub(crate) fn prepare_preview_frame(
        &mut self,
        frames: crate::source::FrameSet,
        color: crate::render::color::YuvColor,
        rotations: [i32; 2],
    ) -> Result<crate::render::preview::PreviewFrame, crate::render::pipeline::PipelineError> {
        self.preview.prepare(
            self.pipeline.gpu(),
            self.pipeline.source_sizes(),
            &mut self.importer,
            frames,
            color,
            rotations,
        )
    }

    #[cfg(test)]
    pub(crate) fn preview_plane_transfers(&self) -> usize {
        self.preview.plane_transfers
    }

    pub(super) fn set_source_color(&mut self, color: crate::render::color::YuvColor) {
        self.pipeline.set_source_color(color);
        self.set_delivery_matrix(color.matrix);
    }

    /// True when an active delivery converter exists and was configured for a
    /// different YUV matrix than `matrix` (caller should flush pending frames
    /// before switching).
    pub(crate) fn delivery_matrix_differs(&self, matrix: crate::render::color::YuvMatrix) -> bool {
        self.delivery.is_some()
            && self.delivery_color != crate::render::color::YuvColor::delivery(matrix)
    }

    pub(crate) fn set_delivery_matrix(&mut self, matrix: crate::render::color::YuvMatrix) {
        let delivery = crate::render::color::YuvColor::delivery(matrix);
        if self.delivery_color != delivery {
            self.delivery = None;
            self.delivery_color = delivery;
        }
    }

    /// Accept output dimensions and invalidate every delivery queue before another render.
    pub(super) fn resize(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        if self.delivery_format == DeliveryFormat::P010 {
            YuvConverter::validate_layout(self.pipeline.gpu(), width, height, self.delivery_format)
                .ok()?;
        }
        let changed = self.output_dims() != (width, height);
        let accepted = self.pipeline.resize(width, height)?;
        if changed {
            self.sync_readback = None;
            self.delivery = None;
        }
        Some(accepted)
    }

    /// Render a previously staged lookahead slot (Linux `VramPool` or Windows `D3d11StagingPool`).
    pub(crate) fn render_staged_slot(
        &mut self,
        slot: usize,
        pose: RenderPose,
    ) -> Result<wgpu::CommandBuffer, String> {
        self.importer
            .render_staged_slot(&mut self.pipeline, slot, pose)
    }

    /// Borrow stereo plane views from a staged lookahead slot for GPU stacked replay.
    pub(crate) fn staged_stereo_views(&self, slot: usize) -> Option<[[wgpu::TextureView; 2]; 2]> {
        self.importer.staged_stereo_views(slot)
    }

    /// Stage native frames that require an explicit copy before immediate detection/rendering.
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "windows"
    ))]
    pub(crate) fn prepare_immediate_native(
        &mut self,
        native: &crate::source::NativeFrameSet,
        sequence: u64,
        lookahead_frames: usize,
        pixel_format: crate::render::renderer::GpuPixelFormat,
    ) -> Result<bool, String> {
        let gpu = self.pipeline.gpu();
        let sizes = self.pipeline.source_sizes();
        self.importer.prepare_immediate(
            gpu,
            sizes,
            native,
            sequence,
            lookahead_frames,
            pixel_format,
        )
    }

    /// Stage native frames into a persistent lookahead slot, returning `Some(slot)`
    /// when the caller may immediately drop the source frame.
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "windows"
    ))]
    pub(crate) fn stage_native_for_lookahead(
        &mut self,
        native: &crate::source::NativeFrameSet,
        sequence: u64,
        lookahead_frames: usize,
        pixel_format: crate::render::renderer::GpuPixelFormat,
    ) -> Result<Option<usize>, String> {
        let gpu = self.pipeline.gpu();
        let sizes = self.pipeline.source_sizes();
        self.importer.stage_for_lookahead(
            gpu,
            sizes,
            native,
            sequence,
            lookahead_frames,
            pixel_format,
        )
    }

    /// Import a native frame set for immediate rendering, returning self-contained
    /// views and any completion guard required through queue submission.
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "windows"
    ))]
    pub(crate) fn import_native_for_render<'a>(
        &mut self,
        native: &'a crate::source::NativeFrameSet,
        sequence: u64,
    ) -> Result<crate::interop::importer::ImportedNative<'a>, String> {
        let gpu = self.pipeline.gpu();
        let sizes = self.pipeline.source_sizes();
        self.importer
            .import_for_render(gpu, sizes, native, sequence)
    }

    /// Copy native plane textures directly into the lookahead pool and await completion.
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn stage_textures_to_pool(
        &mut self,
        cameras: &[(&wgpu::Texture, &wgpu::Texture)],
    ) -> Result<Option<usize>, String> {
        self.importer
            .stage_textures_to_pool(self.pipeline.gpu(), cameras)
    }

    /// Allocate the upfront VRAM lookahead pool when this platform uses one.
    pub(crate) fn create_lookahead_pool(
        &mut self,
        slots: usize,
        pixel_format: crate::render::renderer::GpuPixelFormat,
    ) -> Result<(), String> {
        self.importer.create_lookahead_pool(
            self.pipeline.gpu(),
            &self.pipeline,
            slots,
            pixel_format,
        )
    }

    /// Release a lookahead pool slot after its frame rendered.
    pub(crate) fn release_pool_slot(&mut self, slot: usize) {
        self.importer.release_staged_slot(slot);
    }

    /// Drain pending asynchronous native completions and drop per-run import caches.
    pub(crate) fn finish_native_run(&mut self) -> Result<(), String> {
        self.importer.finish_run()
    }

    // -----------------------------------------------------------------
    // Packed delivery (encoders, preview taps)
    // -----------------------------------------------------------------

    /// Packed CPU format produced for encoding.
    pub fn delivery_format(&self) -> DeliveryFormat {
        self.delivery_format
    }

    fn delivery_dims(&self) -> (u32, u32) {
        let vp = self.pipeline.viewport_size();
        self.delivery_format.viewport_dims(vp.width, vp.height)
    }

    /// Allocate converter storage before the first submission if needed.
    pub(crate) fn prepare_delivery(&mut self) -> Result<(), YuvConvertError> {
        if self.delivery.is_none() {
            let (w, h) = self.delivery_dims();
            let vp = self.pipeline.viewport_size();
            if (vp.width, vp.height) != (w, h) {
                log::info!(
                    "GpuExecutor: NV12 delivery rounds {}x{} viewport to {w}x{h}",
                    vp.width,
                    vp.height
                );
            }
            let converter = YuvConverter::with_format(
                self.pipeline.gpu(),
                w,
                h,
                self.delivery_format,
                self.delivery_color,
            )?;
            log::info!(
                "GpuExecutor: {:?} delivery initialized ({w}x{h})",
                self.delivery_format
            );
            self.delivery = Some(GpuDelivery {
                converter,
                pending_pts: VecDeque::with_capacity(3),
            });
        }
        Ok(())
    }

    /// Submit the render and return the oldest frame once two frames are pending.
    pub(crate) fn convert_delivery(
        &mut self,
        render_commands: wgpu::CommandBuffer,
        pts_us: Option<i64>,
    ) -> Result<Option<OutputFrame<'_>>, YuvConvertError> {
        self.prepare_delivery()?;
        let dims = self.delivery_dims();
        let format = self.delivery_format;
        let delivery = self.delivery.as_mut().expect("created above");
        let data = delivery.converter.convert_and_readback(
            self.pipeline.gpu(),
            self.pipeline.render_target(),
            render_commands,
        )?;
        delivery.pending_pts.push_back(pts_us);
        Ok(data.map(|data| delivery_frame(data, dims, format, &mut delivery.pending_pts)))
    }

    /// Drain one pending frame, or return `None` when the queue is empty.
    pub(crate) fn flush_delivery(&mut self) -> Result<Option<OutputFrame<'_>>, YuvConvertError> {
        let dims = self.delivery_dims();
        let format = self.delivery_format;
        match self.delivery.as_mut() {
            Some(delivery) => {
                let data = delivery.converter.flush_pending(self.pipeline.gpu())?;
                Ok(data.map(|data| delivery_frame(data, dims, format, &mut delivery.pending_pts)))
            }
            None => Ok(None),
        }
    }

    /// Drop any pending triple-buffered delivery frames and timestamps after a delivery failure
    /// so a subsequent recording on the same session cannot inherit stale frames.
    pub(crate) fn discard_delivery(&mut self) {
        self.delivery = None;
    }
}

fn delivery_frame<'a>(
    data: &'a [u8],
    (width, height): (u32, u32),
    format: DeliveryFormat,
    pending_pts: &mut VecDeque<Option<i64>>,
) -> OutputFrame<'a> {
    OutputFrame {
        data,
        width,
        height,
        format: format.pixel_format(),
        pts_us: pending_pts
            .pop_front()
            .expect("each converted image has a queued timestamp"),
    }
}

impl StitchExecutor for GpuExecutor {
    fn stitch(
        &mut self,
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        // The synchronous contract is NV12-specific; the underlying
        // upload only debug-asserts the format, so guard it here with
        // a typed error instead of corrupting textures in release.
        if self.pipeline.input_format() != InputFormat::Nv12 {
            return Err(StitchError::InvalidConfig(format!(
                "stitch() consumes NV12 planes but the executor was built \
                 for {:?} input",
                self.pipeline.input_format()
            )));
        }
        // (Re)create the private ring on first use or after a resize.
        let dims = self.output_dims();
        if self.sync_readback.is_none() {
            let ring = RgbaReadback::new(self.pipeline.gpu(), dims.0, dims.1)?;
            self.sync_readback = Some(ring);
        }
        // Record the frame, submit it via the readback, then drain it
        // synchronously: one render in, this frame's RGBA out.
        let cmd = self.pipeline.render_nv12(planes, pose)?;
        let tex = self.pipeline.render_target();
        let ring = self.sync_readback.as_mut().expect("created above");
        ring.readback(self.pipeline.gpu(), tex, cmd)?;
        // A frame was just submitted, so flush_pending always drains it.
        let frame = ring
            .flush_pending(self.pipeline.gpu())?
            .expect("flush_pending yields the just-submitted frame");
        Ok(frame.to_vec())
    }

    fn output_dims(&self) -> (u32, u32) {
        let v = self.pipeline.viewport_size();
        (v.width, v.height)
    }

    fn name(&self) -> &'static str {
        "gpu"
    }
}
