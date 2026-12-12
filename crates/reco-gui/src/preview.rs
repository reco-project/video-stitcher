//! Zero-copy GPU preview bridge: reco-core StitchSession -> Slint Image.
//!
//! Slint uses the same wgpu context as the stitch session. Each frame is
//! rendered into a sampleable texture and transferred to a Slint image,
//! sharing a single stitch render pass with any attached recording sinks.

//! ## Why a fresh texture per frame?
//!
//! `slint::Image::try_from(wgpu::Texture)` takes ownership: Slint holds
//! the texture for as long as the `Image` is referenced by any UI
//! property. Reusing a texture would mean the old `Image` (still
//! displayed until the UI swaps the property) and the new render target
//! alias the same storage. Independent image ownership prevents overwriting a texture that the UI is still displaying.

use reco_core::calibration::{Calibration, Lens};
use reco_core::core::{PreviewFrame, StitchCore};
use reco_core::gpu::GpuContext;
use reco_core::lens::preview::LensPreviewRenderer;
use reco_core::render::pipeline::PipelineError;
use reco_core::render::viewport::ViewportSize;
use reco_core::session::StitchSession;
use reco_core::session::types::SessionError;
use reco_core::stitch::{Executor, GpuExecutor, GpuExecutorConfig};
use reco_core::wgpu;

/// Bridges reco-core GPU rendering and recording to Slint via a shared wgpu device.
///
/// Each `render_frame` call produces a fresh `slint::Image` backed by a
/// GPU texture that Slint can sample directly. When recording sinks are
/// attached to the underlying [`StitchSession`], the same stitch render
/// pass feeds both the Slint display texture and the GPU YUV converter.
pub struct PreviewBridge {
    session: StitchSession,
    viewport_width: u32,
    viewport_height: u32,
    texture_format: wgpu::TextureFormat,
    lens_preview: Option<((u32, u32), LensPreviewRenderer)>,
}

impl PreviewBridge {
    /// Create the stitching session on the context supplied to Slint.
    ///
    /// Slint samples the textures produced by this bridge on the same
    /// device. Work submitted on the shared queue keeps rendering and
    /// sampling in order.
    pub fn new(
        gpu: GpuContext,
        calibration: Calibration,
        source_sizes: Vec<(u32, u32)>,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<Self, SessionError> {
        log::info!(
            "PreviewBridge (zero-copy): GPU={} ({})",
            gpu.gpu_name(),
            gpu.backend_name(),
        );

        let viewport_size = ViewportSize {
            width: viewport_width,
            height: viewport_height,
        };

        // Slint expects textures in a format it can sample. Rgba8Unorm is
        // the safe common denominator across backends (Vulkan/Metal/DX12).
        let texture_format = wgpu::TextureFormat::Rgba8Unorm;

        let executor = GpuExecutor::new(
            gpu,
            GpuExecutorConfig {
                calibration,
                viewport_size,
                stream_layout: reco_core::source::StreamLayout::separate(source_sizes),
                input_format: reco_core::render::renderer::InputFormat::Yuv420p,
                output_format: texture_format,
                full_range: false,
            },
        )
        .map_err(reco_core::core::types::StitchCoreError::from)?;
        let session = StitchSession::with_executor(Executor::Gpu(Box::new(executor)))?;

        Ok(Self {
            session,
            viewport_width,
            viewport_height,
            texture_format,
            lens_preview: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test_session(
        session: StitchSession,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Self {
        Self {
            session,
            viewport_width,
            viewport_height,
            texture_format: wgpu::TextureFormat::Rgba8Unorm,
            lens_preview: None,
        }
    }

    /// Render the prepared frame into a Slint image on the shared device,
    /// delivering to any attached recording sinks in the same stitch pass.
    pub fn render_frame(
        &mut self,
        frame: &PreviewFrame,
        pose: reco_core::geometry::RenderPose,
        pts_us: Option<i64>,
    ) -> Result<slint::Image, SessionError> {
        let device = self.session.gpu().device();

        // Allocate a fresh texture on the shared device. RENDER_ATTACHMENT
        // lets reco-core render directly when idle; COPY_DST enables the
        // zero-shader copy fast path when recording; TEXTURE_BINDING lets
        // Slint sample it in the compositor.
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("reco-gui preview frame"),
            size: wgpu::Extent3d {
                width: self.viewport_width,
                height: self.viewport_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.texture_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Submit to the shared queue before Slint samples the texture.
        self.session
            .present_preview_frame(frame, pose, &view, pts_us)?;

        // Hand the texture to Slint. Ownership transfers; Slint releases
        // it when the Image is no longer referenced by any UI property.
        slint::Image::try_from(texture).map_err(|_| {
            SessionError::Config("slint::Image::try_from(wgpu::Texture) failed".into())
        })
    }

    /// Access the underlying session (recording sinks, delivery dims, preview pipeline).
    pub fn session(&self) -> &StitchSession {
        &self.session
    }

    /// Mutable access to the underlying session.
    pub fn session_mut(&mut self) -> &mut StitchSession {
        &mut self.session
    }

    /// Access the underlying core for viewport and calibration inspection.
    pub fn engine(&self) -> &StitchCore {
        self.session.core()
    }

    /// Mutable access to the underlying core for pose clamping and calibration updates.
    pub fn engine_mut(&mut self) -> &mut StitchCore {
        self.session.core_mut()
    }

    /// Current viewport dimensions.
    pub fn viewport_size(&self) -> (u32, u32) {
        (self.viewport_width, self.viewport_height)
    }

    /// Apply preview dimensions immediately; coverage rebuilds on next pose constraint when aspect changes.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), SessionError> {
        self.session.resize_preview(width, height)?;
        self.viewport_width = width;
        self.viewport_height = height;
        Ok(())
    }

    /// Render a single camera through orthographic projection with
    /// optional lens correction. Returns a Slint image for display.
    ///
    /// Correction strength comes from the selected camera's lens.
    pub fn render_lens_preview(
        &mut self,
        frame: &PreviewFrame,
        camera: usize,
        size: (u32, u32),
        params: &Lens,
    ) -> Result<slint::Image, PipelineError> {
        if self
            .lens_preview
            .as_ref()
            .is_none_or(|(cached, _)| *cached != size)
        {
            self.lens_preview = Some((
                size,
                LensPreviewRenderer::new(self.session.gpu(), size.0, size.1, self.texture_format),
            ));
        }
        let (_, lp) = self.lens_preview.as_mut().expect("prepared lens preview");

        let texture = lp.render(frame, camera, params)?;

        slint::Image::try_from(texture).map_err(|_| PipelineError::InvalidConfig {
            reason: "slint::Image::try_from(wgpu::Texture) failed".into(),
        })
    }
}
