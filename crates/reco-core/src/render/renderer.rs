//! GPU compositing for calibrated projections.
//!
//! Source textures, sampling, colour conversion and output targets are shared.
//! `CameraRig` composites N calibrated KB4 cameras on S² via weighted angular Voronoi
//! blending; mono spherical surfaces (`Panini`, `Equirectangular`, `Cylinder`) use a
//! single fullscreen inverse map.

use crate::calibration::{Calibration, Lens, Projection};
use crate::geometry::{RenderPose, matrix4_to_columns};
use crate::gpu::GpuContext;
use crate::projection::SphericalMap;

use bytemuck::{Pod, Zeroable};
use nalgebra::Matrix4;
use std::sync::OnceLock;
use thiserror::Error;

// ---- Constants ----

/// Errors from the renderer.
#[derive(Debug, Clone, Error)]
pub enum RenderError {
    /// Frame data has wrong size.
    #[error("frame data size mismatch: expected {expected} bytes, got {actual}")]
    FrameSizeMismatch { expected: usize, actual: usize },
}

/// Convert a clockwise camera rotation in degrees (`0`, `90`, `180`, `270`)
/// into the WGSL `VideoSampling.orientation` code (`0=0°`, `1=180°`, `2=90°`, `3=270°`).
pub(crate) fn rotation_to_orientation(rotation: i32) -> Result<u32, String> {
    match rotation.rem_euclid(360) {
        0 => Ok(0),
        180 => Ok(1),
        90 => Ok(2),
        270 => Ok(3),
        _ => Err(format!("unsupported camera rotation {rotation}°")),
    }
}

/// Bit-exact 1:1 fullscreen texture blit fallback used when presenting the
/// internal `render_target` to a view whose underlying texture cannot use
/// `copy_texture_to_texture` (e.g. an sRGB swapchain with a stripped non-sRGB
/// view, or a surface without `COPY_DST`).
const BLIT_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;

@vertex
fn vs_blit(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    let x = f32((idx & 1u) << 2u) - 1.0;
    let y = f32((idx & 2u) << 1u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_blit(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src_tex, vec2<i32>(pos.xy), 0);
}
"#;

// ---- GPU-side structs (retained for standalone lens/preview and lens/undistort) ----

/// Uniform buffer layout for standalone single-lens undistort tools (`fisheye.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct GpuUniforms {
    mvp: [[f32; 4]; 4],
    intrinsics: [f32; 4],
    dist: [f32; 4],
    color_scale: [f32; 4],
    color_offset_blend: [f32; 4],
    flags: [u32; 4],
    pub(crate) lens_preview: [f32; 4],
}

// ---- Renderer ----

struct StreamResources {
    size: (u32, u32),
    uploaded: OnceLock<PlaneTextures>,
}

struct CachedRigGpu {
    cameras: Vec<crate::projection::RigCamera>,
    lenses: Vec<crate::calibration::Lens>,
    framing: crate::calibration::Framing,
    cam_count: usize,
    cams:
        [crate::projection::camera_rig::RigCamGpu; crate::projection::camera_rig::MAX_GPU_CAMERAS],
}

struct UniformSlot {
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
}

struct PlaneTextures {
    y_texture: wgpu::Texture,
    u_texture: wgpu::Texture,
    v_texture: wgpu::Texture,
    texture_bind_group: wgpu::BindGroup,
}

/// Input pixel format for the renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputFormat {
    /// YUV420P: three separate R8 textures (Y full-res, U half-res, V half-res).
    /// Used with software decode or CPU-side conversion.
    Yuv420p,
    /// NV12: Y as R8 (full-res) + interleaved UV as Rg8 (half-res).
    /// NVDEC native output format. V texture is a 1x1 dummy.
    Nv12,
    /// Packed RGBA: a single `Rgba8Unorm` texture at full resolution
    /// holding sRGB-domain RGB, such as demosaiced Bayer capture.
    /// The shader samples the single plane
    /// and writes the RGB triple straight out (no YUV conversion).
    /// `u_texture` / `v_texture` are 1x1 dummies in this mode.
    Rgba,
}

/// GPU-side pixel format for NV12-family zero-copy decode output.
///
/// Determines texture formats and byte widths for CUDA/Vulkan shared
/// texture creation. The shader works unchanged for all variants because
/// wgpu's Unorm normalization maps both 8-bit `[0, 255]` and 16-bit
/// `[0, 65535]` values to `[0.0, 1.0]` in the fragment shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GpuPixelFormat {
    /// 8-bit NV12 (standard H.264/HEVC decode output).
    /// Y plane: `R8Unorm`, UV plane: `Rg8Unorm`, 1 byte per sample.
    Nv12,
    /// 10-bit P010 (e.g. DJI Action 4 HEVC 10-bit).
    /// Y plane: `R16Unorm`, UV plane: `Rg16Unorm`, 2 bytes per sample.
    /// NVDEC stores 10-bit values in the upper bits of each `u16`.
    P010,
}

impl GpuPixelFormat {
    /// wgpu texture format for the Y (luma) plane.
    pub fn y_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Nv12 => wgpu::TextureFormat::R8Unorm,
            Self::P010 => wgpu::TextureFormat::R16Unorm,
        }
    }

    /// wgpu texture format for the UV (chroma) plane.
    pub fn uv_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Nv12 => wgpu::TextureFormat::Rg8Unorm,
            Self::P010 => wgpu::TextureFormat::Rg16Unorm,
        }
    }

    /// Bytes per luma/chroma sample (1 for 8-bit, 2 for 10-bit).
    pub fn bytes_per_sample(self) -> usize {
        match self {
            Self::Nv12 => 1,
            Self::P010 => 2,
        }
    }

    /// wgpu texture format for the full NV12/P010 texture (used for D3D11 import).
    pub fn wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Nv12 => wgpu::TextureFormat::NV12,
            Self::P010 => wgpu::TextureFormat::P010,
        }
    }
}

pub(crate) fn video_compilation_options(
    extended: bool,
) -> wgpu::PipelineCompilationOptions<'static> {
    wgpu::PipelineCompilationOptions {
        constants: if extended {
            &[("extended_video_color", 1.0)]
        } else {
            &[]
        },
        ..Default::default()
    }
}

/// The GPU renderer for spherical stitching (`S²` Input × Output).
///
/// Holds all wgpu resources: fullscreen pipeline, textures, bind groups, and buffers.
/// Created once per pipeline and reused for every frame. Zero mesh/vertex buffers and
/// zero multi-pass `DstAlpha` trickery.
pub(crate) struct Renderer {
    video_pipeline: wgpu::RenderPipeline,
    extended_pipeline: OnceLock<wgpu::RenderPipeline>,
    video_program: crate::render::GpuProgram,
    video_shader: wgpu::ShaderModule,
    video_layout: wgpu::PipelineLayout,
    streams: Vec<StreamResources>,
    stream_layout: crate::source::StreamLayout,
    uniform_slots: Vec<UniformSlot>,
    /// Cached GPU camera descriptors keyed by `(CameraRig, lenses, framing)` to avoid
    /// recomputing `CameraRig::prepare` and KB4 inverse bounds every frame.
    rig_cache: std::sync::Mutex<Option<CachedRigGpu>>,
    /// Caller-owned previews do not allocate an unused internal output texture.
    render_target: OnceLock<(wgpu::Texture, wgpu::TextureView)>,
    /// Lazily compiled fullscreen copy pass for presenting `render_target` to a
    /// target view whose underlying texture cannot use `copy_texture_to_texture`.
    blit_pipeline: OnceLock<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,
    /// Cached bind group for `render_target` used by `blit_pipeline` (cleared on resize).
    blit_bind_group: OnceLock<wgpu::BindGroup>,
    output_format: wgpu::TextureFormat,
    output_width: u32,
    output_height: u32,
    /// Input pixel format (YUV420P, NV12, or RGBA).
    input_format: InputFormat,
    color: super::color::YuvColor,
    /// Stored for creating bind groups from external textures (zero-copy).
    texture_layout: wgpu::BindGroupLayout,
    /// Shared sampler, stored for bind group creation.
    sampler: wgpu::Sampler,
    /// Device handle for creating bind groups (Arc-based, cheap to clone).
    device: wgpu::Device,
    /// WGSL `VideoSampling.orientation` code per input stream
    /// (`0=0°`, `1=180°`, `2=90°`, `3=270°`).
    /// Set by the GPU zero-copy path when the source video carries rotation metadata;
    /// host decoders apply rotation before upload.
    orientations: Vec<u32>,
    /// Draw a thin debug line at the exact rendered seam position. Pure
    /// visualization toggle, not persisted in Calibration.
    show_seam_line: bool,
    /// Optional fixed output chart (`Panini` or `Equirectangular`) overriding per-frame `Perspective(pose)`.
    output_chart_override: Option<SphericalMap>,
}

impl Renderer {
    pub(crate) fn upload_yuv(
        &self,
        gpu: &GpuContext,
        camera: usize,
        data: &super::planes::Yuv420pPlanes<'_>,
    ) -> Result<(), RenderError> {
        upload_yuv(gpu, self.upload_textures(camera), data.y, data.u, data.v)
    }

    pub(crate) fn upload_nv12(
        &self,
        gpu: &GpuContext,
        camera: usize,
        data: &super::planes::Nv12Planes<'_>,
    ) -> Result<(), RenderError> {
        upload_nv12(gpu, self.upload_textures(camera), data.y, data.uv)
    }

    /// Create a new renderer with all GPU resources.
    ///
    /// Allocates uniform buffers and compiles the shader pipeline. Upload
    /// textures are allocated only when the batch path first uses them.
    ///
    /// `input_format` selects between YUV420P (3 separate planes) and
    /// NV12 (Y + interleaved UV). NV12 is the native NVDEC output format.
    pub fn new(
        gpu: &GpuContext,
        program: &crate::render::GpuProgram,
        output_width: u32,
        output_height: u32,
        stream_layout: crate::source::StreamLayout,
        output_format: wgpu::TextureFormat,
        input_format: InputFormat,
    ) -> Self {
        let device = &gpu.device;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("projection_composite"),
            source: wgpu::ShaderSource::Wgsl(program.wgsl.into()),
        });

        let texture_layout = video_texture_layout(device);

        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uniform_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stitch_pipeline_layout"),
            bind_group_layouts: &[&texture_layout, &uniform_layout],
            immediate_size: 0,
        });

        let video_pipeline = Self::create_video_pipeline(
            device,
            program,
            &shader,
            &pipeline_layout,
            output_format,
            false,
        );

        let sampler = video_sampler(device);

        let (uniform_size, slot_count) = match program.pass {
            super::GpuPass::CameraRig => (
                std::mem::size_of::<crate::projection::camera_rig::CameraRigUniforms>(),
                crate::projection::camera_rig::MAX_GPU_CAMERAS,
            ),
            super::GpuPass::MonoSurface => (
                std::mem::size_of::<crate::projection::spherical_map::MonoSurfaceUniforms>(),
                1,
            ),
        };
        let streams = stream_layout
            .stream_sizes
            .iter()
            .map(|&size| StreamResources {
                size,
                uploaded: OnceLock::new(),
            })
            .collect();
        let uniform_slots = (0..slot_count)
            .map(|_| Self::create_uniform_slot(device, &uniform_layout, uniform_size as u64))
            .collect();
        let orientations = vec![0; stream_layout.stream_sizes.len()];

        Self {
            video_pipeline,
            extended_pipeline: OnceLock::new(),
            video_program: *program,
            video_shader: shader,
            video_layout: pipeline_layout,
            streams,
            stream_layout,
            uniform_slots,
            rig_cache: std::sync::Mutex::new(None),
            render_target: OnceLock::new(),
            blit_pipeline: OnceLock::new(),
            blit_bind_group: OnceLock::new(),
            output_format,
            output_width,
            output_height,
            input_format,
            color: super::color::YuvColor::default(),
            texture_layout,
            sampler,
            device: device.clone(),
            orientations,
            show_seam_line: false,
            output_chart_override: None,
        }
    }

    fn create_video_pipeline(
        device: &wgpu::Device,
        program: &crate::render::GpuProgram,
        shader: &wgpu::ShaderModule,
        pipeline_layout: &wgpu::PipelineLayout,
        output_format: wgpu::TextureFormat,
        extended: bool,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("stitch_render_pipeline"),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(program.vs_entry),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(program.fs_entry),
                compilation_options: video_compilation_options(extended),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: Some(program.blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    fn video_pipeline(&self, extended: bool) -> &wgpu::RenderPipeline {
        if !extended {
            return &self.video_pipeline;
        }
        self.extended_pipeline.get_or_init(|| {
            Self::create_video_pipeline(
                &self.device,
                &self.video_program,
                &self.video_shader,
                &self.video_layout,
                self.output_format,
                true,
            )
        })
    }

    fn create_uniform_slot(
        device: &wgpu::Device,
        uniform_layout: &wgpu::BindGroupLayout,
        uniform_size: u64,
    ) -> UniformSlot {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera_uniforms"),
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera_uniform_bg"),
            layout: uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        UniformSlot {
            uniform_buffer,
            uniform_bind_group,
        }
    }

    fn upload_textures(&self, stream: usize) -> &PlaneTextures {
        let stream = &self.streams[stream];
        stream.uploaded.get_or_init(|| {
            use wgpu::TextureFormat::{R8Unorm, Rg8Unorm, Rgba8Unorm};
            let (width, height) = stream.size;
            let texture = |width, height, format| video_plane(&self.device, width, height, format);
            let [y_texture, u_texture, v_texture] = match self.input_format {
                InputFormat::Yuv420p => [
                    texture(width, height, R8Unorm),
                    texture(width / 2, height / 2, R8Unorm),
                    texture(width / 2, height / 2, R8Unorm),
                ],
                InputFormat::Nv12 => [
                    texture(width, height, R8Unorm),
                    texture(width / 2, height / 2, Rg8Unorm),
                    texture(1, 1, R8Unorm),
                ],
                InputFormat::Rgba => [
                    texture(width, height, Rgba8Unorm),
                    texture(1, 1, R8Unorm),
                    texture(1, 1, R8Unorm),
                ],
            };
            let views = [&y_texture, &u_texture, &v_texture]
                .map(|texture| texture.create_view(&Default::default()));
            let texture_bind_group = video_bind_group(
                &self.device,
                &self.texture_layout,
                &self.sampler,
                views.each_ref(),
                "uploaded_camera",
            );
            PlaneTextures {
                y_texture,
                u_texture,
                v_texture,
                texture_bind_group,
            }
        })
    }

    /// Copy a GPU texture into the left input plane (RGBA mode).
    ///
    /// The source must be `Rgba8Unorm` with matching dimensions. The copy is
    /// appended to `encoder` as a GPU-side blit with no CPU involvement.
    pub fn copy_texture_to_left(&self, encoder: &mut wgpu::CommandEncoder, source: &wgpu::Texture) {
        copy_texture_to_plane(encoder, source, &self.upload_textures(0).y_texture);
    }

    /// Copy a GPU texture into the right input plane (RGBA mode).
    pub fn copy_texture_to_right(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture,
    ) {
        copy_texture_to_plane(encoder, source, &self.upload_textures(1).y_texture);
    }

    /// Create a texture bind group from external textures.
    ///
    /// Used for CUDA/Vulkan zero-copy: pre-build one bind group per
    /// double-buffer slot (before the render loop), then select the active
    /// slot each frame by cloning the appropriate pre-built group (cheap
    /// Arc refcount increment) and passing it to
    /// [`Self::set_camera_bind_group`].
    /// `wgpu::BindGroup` implements `Clone`, so no GPU allocation occurs on
    /// the per-frame path.
    pub fn create_texture_bind_group(
        &self,
        y_texture: &wgpu::Texture,
        uv_texture: &wgpu::Texture,
        label: &str,
    ) -> wgpu::BindGroup {
        let y_view = y_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let uv_view = uv_texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.create_bind_group_from_views(&y_view, &uv_view, label)
    }

    /// Create a texture bind group from pre-built texture views.
    ///
    /// Used by the D3D11VA zero-copy path where NV12 plane views require
    /// explicit `TextureAspect::Plane0` / `Plane1` and cannot be obtained
    /// from `TextureViewDescriptor::default()`.
    pub fn create_bind_group_from_views(
        &self,
        y_view: &wgpu::TextureView,
        uv_view: &wgpu::TextureView,
        label: &str,
    ) -> wgpu::BindGroup {
        video_bind_group(
            &self.device,
            &self.texture_layout,
            &self.sampler,
            [y_view, uv_view, uv_view],
            label,
        )
    }

    /// Configure clockwise camera rotations in degrees (`0`, `90`, `180`, `270`)
    /// for the GPU zero-copy sampling path.
    ///
    /// Uses the same `VideoSampling` orientation codes as interactive preview.
    /// Host decoders rotate CPU frames before upload, so host sources keep all zeros.
    pub fn set_camera_rotations(&mut self, rotations: &[i32]) -> Result<(), String> {
        let mut codes = Vec::with_capacity(rotations.len());
        for &deg in rotations {
            codes.push(rotation_to_orientation(deg)?);
        }
        for (cam, binding) in self.stream_layout.cameras.iter().enumerate() {
            if let Some(rect) = binding.rect {
                let orient = codes.get(binding.stream).copied().unwrap_or(0);
                if (orient == 2 || orient == 3)
                    && let Some(&(w, h)) = self.stream_layout.stream_sizes.get(binding.stream)
                    && w != h
                {
                    let subsampled =
                        matches!(self.input_format, InputFormat::Yuv420p | InputFormat::Nv12);
                    rect.validate((h, w), subsampled).map_err(|e| {
                        format!(
                            "camera {cam} tile incompatible with rotated stream {} ({h}x{w}): {e}",
                            binding.stream
                        )
                    })?;
                }
            }
        }
        for (i, slot) in self.orientations.iter_mut().enumerate() {
            *slot = codes.get(i).copied().unwrap_or(0);
        }
        Ok(())
    }

    /// Toggle the seam debug overlay line drawn by the fragment shader.
    pub fn set_show_seam_line(&mut self, show: bool) {
        self.show_seam_line = show;
    }

    /// Override the output projection chart (`Panini` or `Equirectangular`) for all
    /// subsequent render passes, or pass `None` to return to per-frame `Perspective(pose)`.
    pub fn set_output_chart_override(&mut self, chart: Option<SphericalMap>) -> Result<(), String> {
        if let Some(c) = chart {
            c.validate().map_err(|e| e.to_string())?;
        }
        self.output_chart_override = chart;
        Ok(())
    }

    /// Active output chart override, if any.
    pub(crate) fn output_chart_override(&self) -> Option<SphericalMap> {
        self.output_chart_override
    }

    /// Set full-range YUV mode for the shader.
    pub fn set_full_range(&mut self, full_range: bool) {
        self.color.full_range = full_range;
    }

    pub(crate) fn source_full_range(&self) -> bool {
        self.color.full_range
    }

    pub(crate) fn set_source_color(&mut self, color: super::color::YuvColor) {
        self.color = color;
    }

    pub(crate) fn left_plane_views(
        &self,
    ) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
        Self::plane_views(self.upload_textures(0))
    }

    pub(crate) fn right_plane_views(
        &self,
    ) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
        Self::plane_views(self.upload_textures(1))
    }

    fn plane_views(
        plane: &PlaneTextures,
    ) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
        (
            plane
                .y_texture
                .create_view(&wgpu::TextureViewDescriptor::default()),
            plane
                .u_texture
                .create_view(&wgpu::TextureViewDescriptor::default()),
            plane
                .v_texture
                .create_view(&wgpu::TextureViewDescriptor::default()),
        )
    }

    pub(crate) fn input_format(&self) -> InputFormat {
        self.input_format
    }

    /// Encode the unified single-pass `S²` render pass for any calibrated input surface
    /// and any [`SphericalMap`] (`Perspective`, `Panini`, `Equirectangular`, `Cylinder`).
    ///
    /// Returns the command encoder with the render pass already recorded.
    /// Callers handle submission, presentation copy/blit, or readback as needed.
    fn encode_draw_chart_bound<'a>(
        &self,
        gpu: &GpuContext,
        calibration: &Calibration,
        chart: SphericalMap,
        target_view: Option<&wgpu::TextureView>,
        camera: impl Fn(usize) -> (&'a wgpu::BindGroup, VideoSampling),
    ) -> wgpu::CommandEncoder {
        let aspect = f64::from(self.output_width) / f64::from(self.output_height);
        let target_view = target_view.unwrap_or_else(|| &self.output_target().1);
        let draw_count = if chart.validate().is_err() {
            0
        } else {
            let displayed_size = |stream_idx: usize, ori: u32| -> (u32, u32) {
                let (w, h) = self
                    .stream_layout
                    .stream_sizes
                    .get(stream_idx)
                    .copied()
                    .unwrap_or((1, 1));
                if ori == 2 || ori == 3 { (h, w) } else { (w, h) }
            };
            match &calibration.projection {
                Projection::CameraRig(rig) => {
                    let (cam_count, cams_gpu) = {
                        let mut guard = self
                            .rig_cache
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner());
                        let hit = guard.as_ref().is_some_and(|c| {
                            c.cameras == rig.cameras
                                && c.lenses == calibration.lenses
                                && c.framing == calibration.framing
                        });
                        if !hit {
                            let (cam_count, cams) =
                                rig.build_rig_cams_gpu(&calibration.lenses, &calibration.framing);
                            *guard = Some(CachedRigGpu {
                                cameras: rig.cameras.clone(),
                                lenses: calibration.lenses.clone(),
                                framing: calibration.framing,
                                cam_count,
                                cams,
                            });
                        }
                        let c = guard.as_ref().expect("populated above");
                        (c.cam_count, c.cams)
                    };
                    let n = cam_count.min(self.uniform_slots.len());
                    let chart_u = chart.gpu_uniforms(aspect);
                    for (i, slot) in self.uniform_slots.iter().take(n).enumerate() {
                        let binding = self.stream_layout.cameras.get(i).copied().unwrap_or(
                            crate::source::CameraBinding {
                                stream: i.min(self.streams.len() - 1),
                                rect: None,
                            },
                        );
                        let s = binding.stream.min(self.streams.len() - 1);
                        let sampling = camera(s).1;
                        let disp = displayed_size(s, sampling.orientation);
                        let (uv_xform, uv_clamp) = binding.gpu_uv_transform(disp);
                        let uniform = crate::projection::camera_rig::CameraRigUniforms::for_camera(
                            chart_u,
                            i,
                            n,
                            rig.blend_width_rad,
                            self.show_seam_line,
                            sampling.flags(i as u32),
                            uv_xform,
                            uv_clamp,
                            cams_gpu,
                        );
                        gpu.queue.write_buffer(
                            &slot.uniform_buffer,
                            0,
                            bytemuck::bytes_of(&uniform),
                        );
                    }
                    n
                }
                Projection::Panini(_)
                | Projection::Equirectangular(_)
                | Projection::Cylinder(_) => {
                    let in_map = calibration
                        .projection
                        .mono_map()
                        .expect("non-rig projection is mono");
                    let binding = self.stream_layout.cameras.first().copied().unwrap_or(
                        crate::source::CameraBinding {
                            stream: 0,
                            rect: None,
                        },
                    );
                    let s = binding.stream.min(self.streams.len() - 1);
                    let sampling = camera(s).1;
                    let disp = displayed_size(s, sampling.orientation);
                    let (uv_xform, uv_clamp) = binding.gpu_uv_transform(disp);
                    let u = in_map.mono_gpu_uniforms(
                        &calibration.framing,
                        chart,
                        aspect,
                        [1.0, 1.0, 1.0, 0.0],
                        [0.0; 4],
                        sampling.flags(0),
                        uv_xform,
                        uv_clamp,
                    );
                    gpu.queue.write_buffer(
                        &self.uniform_slots[0].uniform_buffer,
                        0,
                        bytemuck::bytes_of(&u),
                    );
                    1
                }
            }
        };

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("stitch_frame"),
            });

        let pipeline = self.video_pipeline((0..self.streams.len()).any(|i| camera(i).1.extended()));
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("stitch_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            for i in 0..draw_count {
                let stream_idx = self.stream_layout.camera_stream(i);
                pass.set_bind_group(0, camera(stream_idx).0, &[]);
                pass.set_bind_group(1, &self.uniform_slots[i].uniform_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        encoder
    }

    /// Encode one stitch render pass and finalize the command buffer.
    pub(crate) fn draw_chart_bound<'a>(
        &self,
        gpu: &GpuContext,
        calibration: &Calibration,
        chart: SphericalMap,
        target_view: Option<&wgpu::TextureView>,
        camera: impl Fn(usize) -> (&'a wgpu::BindGroup, VideoSampling),
    ) -> wgpu::CommandBuffer {
        self.encode_draw_chart_bound(gpu, calibration, chart, target_view, camera)
            .finish()
    }

    /// Render once into the persistent internal `render_target` and copy/blit
    /// that exact image to `present_view` in the same command buffer.
    ///
    /// Used when displaying a frame while output sinks (e.g. preview recording)
    /// are attached: `YuvConverter` then samples `render_target` directly in the
    /// same queue submission without re-running the stitch shader or rebuilding
    /// per-frame descriptor sets.
    pub(crate) fn draw_chart_bound_and_present<'a>(
        &self,
        gpu: &GpuContext,
        calibration: &Calibration,
        chart: SphericalMap,
        present_view: &wgpu::TextureView,
        camera: impl Fn(usize) -> (&'a wgpu::BindGroup, VideoSampling),
    ) -> wgpu::CommandBuffer {
        let mut encoder = self.encode_draw_chart_bound(gpu, calibration, chart, None, camera);
        let (render_target, _) = self.output_target();
        let dst = present_view.texture();
        if dst.format() == render_target.format()
            && dst.width() == render_target.width()
            && dst.height() == render_target.height()
            && dst.usage().contains(wgpu::TextureUsages::COPY_DST)
        {
            encoder.copy_texture_to_texture(
                render_target.as_image_copy(),
                dst.as_image_copy(),
                render_target.size(),
            );
        } else {
            let (_, blit_pipeline) = self.blit_pipeline();
            let blit_bind_group = self.blit_bind_group();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("present_blit_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: present_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(blit_pipeline);
            pass.set_bind_group(0, blit_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.finish()
    }

    fn blit_pipeline(&self) -> &(wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        self.blit_pipeline.get_or_init(|| {
            let layout = self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("present_blit_layout"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    }],
                });
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("present_blit_shader"),
                    source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
                });
            let pipeline_layout =
                self.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("present_blit_pipeline_layout"),
                        bind_group_layouts: &[&layout],
                        immediate_size: 0,
                    });
            let pipeline = self
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("present_blit_pipeline"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_blit"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_blit"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: self.output_format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });
            (layout, pipeline)
        })
    }

    fn blit_bind_group(&self) -> &wgpu::BindGroup {
        self.blit_bind_group.get_or_init(|| {
            let (layout, _) = self.blit_pipeline();
            let (_, view) = self.output_target();
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("present_blit_bind_group"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                }],
            })
        })
    }

    /// Render a stitched frame to the internal render target, without readback.
    ///
    /// Returns the recorded `CommandBuffer` without submitting it.
    /// The caller should submit it (typically together with NV12 conversion
    /// commands) to ensure proper GPU synchronization.
    /// Use [`Self::render_target`] to get a reference to the output texture.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "gpu_render_to_target")
    )]
    pub fn render_to_target(
        &self,
        gpu: &GpuContext,
        calibration: &Calibration,
        pose: RenderPose,
    ) -> wgpu::CommandBuffer {
        self.draw_batch(gpu, calibration, pose, None, self.color)
    }

    pub(crate) fn draw_batch(
        &self,
        gpu: &GpuContext,
        calibration: &Calibration,
        pose: RenderPose,
        groups: Option<&[wgpu::BindGroup]>,
        color: super::color::YuvColor,
    ) -> wgpu::CommandBuffer {
        self.draw_chart_batch(
            gpu,
            calibration,
            self.output_chart_override
                .unwrap_or(SphericalMap::Perspective(pose)),
            groups,
            color,
        )
    }

    pub(crate) fn draw_chart_batch(
        &self,
        gpu: &GpuContext,
        calibration: &Calibration,
        chart: SphericalMap,
        groups: Option<&[wgpu::BindGroup]>,
        color: super::color::YuvColor,
    ) -> wgpu::CommandBuffer {
        self.draw_chart_bound(gpu, calibration, chart, None, |i| {
            let group = groups.map_or_else(
                || &self.upload_textures(i).texture_bind_group,
                |groups| &groups[i],
            );
            (
                group,
                VideoSampling {
                    format: self.input_format,
                    orientation: self.orientations.get(i).copied().unwrap_or(0),
                    color,
                },
            )
        })
    }

    pub(crate) fn source_color(&self) -> super::color::YuvColor {
        self.color
    }

    /// Access the internal render target texture.
    pub fn render_target(&self) -> &wgpu::Texture {
        &self.output_target().0
    }

    /// Configured output format, without allocating internal image storage.
    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.output_format
    }

    /// Invalidate only output storage, retaining shaders and camera resources.
    pub fn resize(&mut self, width: u32, height: u32) {
        if (width, height) != (self.output_width, self.output_height) {
            self.render_target.take();
            self.blit_bind_group.take();
            self.output_width = width;
            self.output_height = height;
        }
    }

    fn output_target(&self) -> &(wgpu::Texture, wgpu::TextureView) {
        self.render_target.get_or_init(|| {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("render_target"),
                size: wgpu::Extent3d {
                    width: self.output_width,
                    height: self.output_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.output_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            (texture, view)
        })
    }
}

// ---- Helper functions ----

/// GPU-to-GPU texture copy into a plane's y_texture.
fn copy_texture_to_plane(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Texture,
    target: &wgpu::Texture,
) {
    encoder.copy_texture_to_texture(
        source.as_image_copy(),
        target.as_image_copy(),
        target.size(),
    );
}

pub(crate) fn video_plane(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("video_plane"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// Upload a tightly packed video plane.
pub(crate) fn write_video_plane(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    data: &[u8],
    row_bytes: u32,
) {
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row_bytes),
            rows_per_image: Some(texture.height()),
        },
        texture.size(),
    );
}

/// Upload YUV420P planes (Y full-res, U/V half-res) to GPU textures.
fn upload_yuv(
    gpu: &GpuContext,
    plane: &PlaneTextures,
    y: &[u8],
    u: &[u8],
    v: &[u8],
) -> Result<(), RenderError> {
    let w = plane.y_texture.width();
    let h = plane.y_texture.height();
    let uv_w = w / 2;
    let uv_h = h / 2;

    if y.len() != (w * h) as usize {
        return Err(RenderError::FrameSizeMismatch {
            expected: (w * h) as usize,
            actual: y.len(),
        });
    }
    if u.len() != (uv_w * uv_h) as usize {
        return Err(RenderError::FrameSizeMismatch {
            expected: (uv_w * uv_h) as usize,
            actual: u.len(),
        });
    }
    if v.len() != (uv_w * uv_h) as usize {
        return Err(RenderError::FrameSizeMismatch {
            expected: (uv_w * uv_h) as usize,
            actual: v.len(),
        });
    }

    write_video_plane(gpu, &plane.y_texture, y, w);
    write_video_plane(gpu, &plane.u_texture, u, uv_w);
    write_video_plane(gpu, &plane.v_texture, v, uv_w);
    Ok(())
}

/// Upload NV12 planes (Y full-res, interleaved UV half-res) to GPU textures.
///
/// UV plane is `Rg8Unorm` at half resolution in each dimension.
/// Each texel contains (U, V) as two bytes.
fn upload_nv12(
    gpu: &GpuContext,
    plane: &PlaneTextures,
    y: &[u8],
    uv: &[u8],
) -> Result<(), RenderError> {
    let w = plane.y_texture.width();
    let h = plane.y_texture.height();
    let uv_w = w / 2;
    let uv_h = h / 2;

    if y.len() != (w * h) as usize {
        return Err(RenderError::FrameSizeMismatch {
            expected: (w * h) as usize,
            actual: y.len(),
        });
    }
    if uv.len() != (uv_w * uv_h * 2) as usize {
        return Err(RenderError::FrameSizeMismatch {
            expected: (uv_w * uv_h * 2) as usize,
            actual: uv.len(),
        });
    }

    write_video_plane(gpu, &plane.y_texture, y, w);
    write_video_plane(gpu, &plane.u_texture, uv, uv_w * 2);
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct VideoSampling {
    pub(crate) format: InputFormat,
    pub(crate) orientation: u32,
    pub(crate) color: super::color::YuvColor,
}

impl VideoSampling {
    fn flags(self, camera: u32) -> [u32; 4] {
        [
            camera,
            self.format as u32,
            self.orientation,
            self.color.flags(),
        ]
    }

    pub(crate) fn extended(self) -> bool {
        self.format != InputFormat::Rgba && self.color.flags() != 0
    }
}

pub(crate) fn video_texture_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let texture_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("texture_layout"),
        entries: &[
            texture_entry(0), // Y plane
            texture_entry(1), // U plane
            texture_entry(2), // V plane
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

pub(crate) fn video_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("video_sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

pub(crate) fn video_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    [y, u, v]: [&wgpu::TextureView; 3],
    label: &str,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(y),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(u),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(v),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// Build the GPU uniform struct for one plane.
pub(crate) fn build_gpu_uniforms(
    mvp: &Matrix4<f32>,
    camera: &Lens,
    is_right: bool,
    blend_width: f32,
    sampling: VideoSampling,
) -> GpuUniforms {
    let w = camera.width as f32;
    let h = camera.height as f32;
    GpuUniforms {
        mvp: matrix4_to_columns(mvp),
        intrinsics: [
            camera.fx as f32 / w,
            camera.fy as f32 / h,
            camera.cx as f32 / w,
            camera.cy as f32 / h,
        ],
        dist: [
            camera.distortion[0] as f32,
            camera.distortion[1] as f32,
            camera.distortion[2] as f32,
            camera.distortion[3] as f32,
        ],
        color_scale: [1.0, 1.0, 1.0, 0.0],
        color_offset_blend: [0.0, 0.0, 0.0, blend_width],
        flags: sampling.flags(u32::from(is_right)),
        // Full correction for normal stitching. LensPreviewRenderer
        // overrides this field for the single-camera preview mode.
        lens_preview: [1.0, 0.0, 0.0, 0.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_output_is_lazy_and_only_size_changes_invalidate_it() {
        use crate::stitch::test_support::{calib, gpu_or_skip};
        let Some(gpu) = gpu_or_skip() else { return };
        let calibration = calib(64, 32);
        let program = calibration.projection.gpu_program().unwrap();
        let mut renderer = Renderer::new(
            &gpu,
            &program,
            80,
            48,
            crate::source::StreamLayout::separate(vec![(64, 32); 2]),
            wgpu::TextureFormat::Rgba8Unorm,
            InputFormat::Nv12,
        );
        assert!(renderer.render_target.get().is_none());
        assert_eq!(renderer.output_format(), wgpu::TextureFormat::Rgba8Unorm);
        renderer.resize(48, 80);
        assert!(renderer.render_target.get().is_none());
        assert_eq!(
            (
                renderer.render_target().width(),
                renderer.render_target().height()
            ),
            (48, 80)
        );
        let retained = renderer.render_target().clone();
        renderer.resize(48, 80);
        assert_eq!(renderer.render_target(), &retained);
        renderer.resize(128, 72);
        assert!(renderer.render_target.get().is_none());
        assert_ne!(renderer.render_target(), &retained);
        assert_eq!(
            (
                renderer.render_target().width(),
                renderer.render_target().height()
            ),
            (128, 72)
        );
    }

    #[test]
    fn uniforms_are_normalized() {
        assert_eq!(std::mem::size_of::<GpuUniforms>(), 160);
        assert_eq!(
            std::mem::size_of::<crate::projection::spherical_map::GpuSphericalMap>(),
            96
        );
        assert_eq!(
            std::mem::size_of::<crate::projection::camera_rig::CameraRigUniforms>(),
            656
        );
        assert_eq!(
            std::mem::size_of::<crate::projection::spherical_map::MonoSurfaceUniforms>(),
            320
        );
        let camera = Lens::fisheye(
            3840,
            2160,
            1796.32,
            1797.22,
            1919.37,
            1063.17,
            [0.0342, 0.0677, -0.0741, 0.0299],
        );
        let mvp = Matrix4::identity();
        let u = build_gpu_uniforms(
            &mvp,
            &camera,
            false,
            0.0,
            VideoSampling {
                format: InputFormat::Yuv420p,
                orientation: 0,
                color: Default::default(),
            },
        );

        // fx/width ≈ 0.4678
        assert!((u.intrinsics[0] - 1796.32 / 3840.0).abs() < 1e-4);
        // cy/height ≈ 0.4922
        assert!((u.intrinsics[3] - 1063.17 / 2160.0).abs() < 1e-4);
        // is_right = 0, use_nv12 = 0
        assert_eq!(u.flags[0], 0);
        assert_eq!(u.flags[1], 0);
    }
}
