//! Unified GPU stitching backend: pipelines, frame upload, native staging,
//! packed YUV delivery, interactive preview, and single-camera lens preview.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};

use super::StitchError;
use crate::calibration::{Calibration, Framing, Lens, Projection};
use crate::geometry::RenderPose;
use crate::gpu::importer::{NativeImporter, PreviewFrame};
use crate::gpu::yuv_converter::{YuvConvertError, YuvConverter};
use crate::gpu::{GpuContext, readback_rgba_sync};
use crate::projection::SphericalMap;
use crate::render::color::{YuvColor, YuvMatrix, YuvSampleFormat};
use crate::render::planes::Nv12Planes;
use crate::render::renderer::{
    GpuPixelFormat, InputFormat, RenderError, VideoSampling, rotation_to_orientation,
    video_bind_group, video_compilation_options, video_plane, video_sampler, video_texture_layout,
    write_video_plane,
};
use crate::render::viewport::ViewportSize;
use crate::render::{GpuPass, GpuProgram, PipelineError};
use crate::sink::{DeliveryFormat, OutputFrame};
use crate::source::{CameraBinding, FrameSet, Nv12Data, StreamLayout, Yuv420pData};

/// Bit-exact 1:1 fullscreen texture blit fallback for presenting `render_target`
/// to a view whose texture cannot use `copy_texture_to_texture`.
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

/// Single-camera KB4 undistorted lens preview shader (reuses shared video sampling
/// and forward KB4 lens mapping with a fullscreen triangle).
const LENS_PREVIEW_WGSL: &str = concat!(
    include_str!("../shaders/video_sampling.wgsl"),
    include_str!("../shaders/lens_mapping.wgsl"),
    r#"
struct LensPreviewUniforms {
    intrinsics: vec4<f32>,
    dist: vec4<f32>,
    flags: vec4<u32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var t_y: texture_2d<f32>;
@group(0) @binding(1) var t_u: texture_2d<f32>;
@group(0) @binding(2) var t_v: texture_2d<f32>;
@group(0) @binding(3) var s_video: sampler;
@group(1) @binding(0) var<uniform> u: LensPreviewUniforms;

struct LensVertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> LensVertexOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: LensVertexOut;
    out.clip_position = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(0.5 * (p.x + 1.0), 0.5 * (1.0 - p.y));
    return out;
}

@fragment
fn fs_main(in: LensVertexOut) -> @location(0) vec4<f32> {
    let uv = in.uv * 2.0 - vec2<f32>(0.5);
    if u.params.x < 0.0 {
        let ddx = dpdx(uv);
        let ddy = dpdy(uv);
        if !(uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        return vec4<f32>(sample_video_aa(uv, ddx, ddy, u.flags).rgb, 1.0);
    }
    let distorted_uv = lens_uv(uv, u.intrinsics, u.dist, u.params.x);
    let ddx = dpdx(distorted_uv);
    let ddy = dpdy(distorted_uv);
    if !(distorted_uv.x >= 0.0 && distorted_uv.x <= 1.0 &&
         distorted_uv.y >= 0.0 && distorted_uv.y <= 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let tex_color = sample_video_aa(distorted_uv, ddx, ddy, u.flags);
    return vec4<f32>(tex_color.rgb, 1.0);
}
"#
);

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct LensPreviewUniforms {
    intrinsics: [f32; 4],
    dist: [f32; 4],
    flags: [u32; 4],
    params: [f32; 4],
}

struct LensPreviewPipelines {
    format: wgpu::TextureFormat,
    base: wgpu::RenderPipeline,
    extended: Option<wgpu::RenderPipeline>,
}

struct LensPreviewState {
    shader: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    pipelines: Option<LensPreviewPipelines>,
}

impl LensPreviewState {
    fn new(
        device: &wgpu::Device,
        texture_layout: &wgpu::BindGroupLayout,
        uniform_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lens_preview"),
            source: wgpu::ShaderSource::Wgsl(LENS_PREVIEW_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lens_preview_layout"),
            bind_group_layouts: &[texture_layout, uniform_layout],
            immediate_size: 0,
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens_preview_uniforms"),
            size: std::mem::size_of::<LensPreviewUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lens_preview_uniform_bg"),
            layout: uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            shader,
            pipeline_layout,
            uniform_buffer,
            uniform_bind_group,
            pipelines: None,
        }
    }

    fn pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        extended: bool,
    ) -> &wgpu::RenderPipeline {
        let make = |ext| {
            fullscreen_pipeline(
                device,
                "lens_preview_pipeline",
                &self.pipeline_layout,
                &self.shader,
                "vs_main",
                "fs_main",
                format,
                None,
                video_compilation_options(ext),
            )
        };
        if self.pipelines.as_ref().is_none_or(|p| p.format != format) {
            self.pipelines = Some(LensPreviewPipelines {
                format,
                base: make(false),
                extended: None,
            });
        }
        let pipelines = self.pipelines.as_mut().expect("populated above");
        if extended {
            pipelines.extended.get_or_insert_with(|| make(true))
        } else {
            &pipelines.base
        }
    }
}

struct PlaneTextures {
    y_texture: wgpu::Texture,
    u_texture: wgpu::Texture,
    v_texture: wgpu::Texture,
    texture_bind_group: wgpu::BindGroup,
}

#[derive(Clone)]
enum UploadedImage {
    Yuv420p(Weak<Yuv420pData>),
    Nv12(Weak<Nv12Data>),
}

struct StreamUpload {
    size: (u32, u32),
    planes: OnceLock<PlaneTextures>,
    uploaded: Option<UploadedImage>,
}

struct UniformSlot {
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
}

struct CachedRigGpu {
    cameras: Vec<crate::projection::RigCamera>,
    lenses: Vec<Lens>,
    framing: Framing,
    cam_count: usize,
    cams:
        [crate::projection::camera_rig::RigCamGpu; crate::projection::camera_rig::MAX_GPU_CAMERAS],
}

struct GpuDelivery {
    converter: YuvConverter,
    pending_pts: VecDeque<Option<i64>>,
}

/// Configuration for building a [`GpuExecutor`].
pub struct GpuExecutorConfig {
    /// Camera calibration document.
    pub calibration: Calibration,
    /// Output viewport dimensions.
    pub viewport_size: ViewportSize,
    /// Physical-stream-to-logical-camera sampling layout.
    pub stream_layout: StreamLayout,
    /// Input pixel format.
    pub input_format: InputFormat,
    /// GPU render-target format (`Rgba8Unorm`, `Bgra8Unorm`, `Rgb10a2Unorm`, etc.).
    pub output_format: wgpu::TextureFormat,
    /// Whether source YUV uses full-range (JPEG) quantization.
    pub full_range: bool,
}

impl GpuExecutorConfig {
    /// New config with required fields only (1080p viewport, `Rgba8Unorm`, limited-range YUV).
    pub fn new(
        calibration: Calibration,
        stream_layout: impl Into<StreamLayout>,
        input_format: InputFormat,
    ) -> Self {
        Self {
            calibration,
            viewport_size: ViewportSize {
                width: 1920,
                height: 1080,
            },
            stream_layout: stream_layout.into(),
            input_format,
            output_format: wgpu::TextureFormat::Rgba8Unorm,
            full_range: false,
        }
    }
}

/// Unified GPU stitching backend.
///
/// Directly owns the wgpu render pipelines, uniforms, lazy output target, host
/// upload textures, native import/lookahead/preview staging, packed YUV delivery
/// converter, and single-camera lens preview pipeline.
pub struct GpuExecutor {
    gpu: GpuContext,
    calibration: Calibration,
    viewport_size: ViewportSize,
    stream_layout: StreamLayout,
    input_format: InputFormat,
    output_format: wgpu::TextureFormat,
    color: YuvColor,
    orientations: Vec<u32>,
    show_seam_line: bool,
    output_chart_override: Option<SphericalMap>,

    video_pipeline: wgpu::RenderPipeline,
    extended_pipeline: OnceLock<wgpu::RenderPipeline>,
    video_program: GpuProgram,
    video_shader: wgpu::ShaderModule,
    video_layout: wgpu::PipelineLayout,
    texture_layout: wgpu::BindGroupLayout,
    uniform_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_slots: Vec<UniformSlot>,
    rig_cache: Mutex<Option<CachedRigGpu>>,
    streams: Vec<StreamUpload>,
    render_target: OnceLock<(wgpu::Texture, wgpu::TextureView)>,
    blit_pipeline: OnceLock<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,
    blit_bind_group: OnceLock<wgpu::BindGroup>,
    lens_preview: Option<LensPreviewState>,

    pub(crate) importer: NativeImporter,
    delivery: Option<GpuDelivery>,
    delivery_format: DeliveryFormat,
    delivery_color: YuvColor,
}

impl GpuExecutor {
    /// Build a GPU backend on an existing [`GpuContext`].
    pub fn new(gpu: GpuContext, config: GpuExecutorConfig) -> Result<Self, StitchError> {
        let projection = &config.calibration.projection;
        let Some(program) = projection.gpu_program() else {
            log::warn!(
                "GpuExecutor: projection '{}' has no GPU program yet; refusing construction",
                projection.name()
            );
            return Err(StitchError::NoGpuProgram {
                projection: projection.name(),
            });
        };
        log::info!(
            "GpuExecutor: projection '{}' supplies the GPU program and coverage",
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

        config
            .calibration
            .validate()
            .map_err(PipelineError::Calibration)?;
        config
            .viewport_size
            .validate()
            .map_err(|reason| PipelineError::InvalidConfig { reason })?;
        let limit = gpu.device().limits().max_texture_dimension_2d;
        if config.viewport_size.width > limit || config.viewport_size.height > limit {
            return Err(PipelineError::InvalidConfig {
                reason: format!("viewport exceeds the device texture dimension limit {limit}"),
            }
            .into());
        }
        config
            .stream_layout
            .validate(
                config.calibration.projection.camera_count(),
                config.input_format != InputFormat::Rgba,
            )
            .map_err(|reason| PipelineError::InvalidConfig { reason })?;
        for (stream, &(width, height)) in config.stream_layout.stream_sizes.iter().enumerate() {
            if width > limit || height > limit {
                return Err(PipelineError::InvalidConfig {
                    reason: format!(
                        "stream {stream} dimensions {width}x{height} exceed the device texture dimension limit {limit}"
                    ),
                }
                .into());
            }
        }

        let device = gpu.device();
        let video_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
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
        let video_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stitch_pipeline_layout"),
            bind_group_layouts: &[&texture_layout, &uniform_layout],
            immediate_size: 0,
        });
        let video_pipeline = fullscreen_pipeline(
            device,
            "stitch_render_pipeline",
            &video_layout,
            &video_shader,
            program.vs_entry,
            program.fs_entry,
            config.output_format,
            Some(program.blend),
            video_compilation_options(false),
        );
        let sampler = video_sampler(device);

        let (uniform_size, slot_count) = match program.pass {
            GpuPass::CameraRig => (
                std::mem::size_of::<crate::projection::camera_rig::CameraRigUniforms>(),
                crate::projection::camera_rig::MAX_GPU_CAMERAS,
            ),
            GpuPass::MonoSurface => (
                std::mem::size_of::<crate::projection::spherical_map::MonoSurfaceUniforms>(),
                1,
            ),
        };
        let uniform_slots = (0..slot_count)
            .map(|_| {
                let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("camera_uniforms"),
                    size: uniform_size as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("camera_uniform_bg"),
                    layout: &uniform_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    }],
                });
                UniformSlot {
                    uniform_buffer,
                    uniform_bind_group,
                }
            })
            .collect();

        let streams = config
            .stream_layout
            .stream_sizes
            .iter()
            .map(|&size| StreamUpload {
                size,
                planes: OnceLock::new(),
                uploaded: None,
            })
            .collect();
        let orientations = vec![0; config.stream_layout.stream_sizes.len()];

        log::info!(
            "GpuExecutor initialized: {}x{} output, GPU: {}",
            config.viewport_size.width,
            config.viewport_size.height,
            gpu.gpu_name()
        );

        Ok(Self {
            gpu,
            calibration: config.calibration,
            viewport_size: config.viewport_size,
            stream_layout: config.stream_layout,
            input_format: config.input_format,
            output_format: config.output_format,
            color: YuvColor {
                full_range: config.full_range,
                ..Default::default()
            },
            orientations,
            show_seam_line: false,
            output_chart_override: None,
            video_pipeline,
            extended_pipeline: OnceLock::new(),
            video_program: program,
            video_shader,
            video_layout,
            texture_layout,
            uniform_layout,
            sampler,
            uniform_slots,
            rig_cache: Mutex::new(None),
            streams,
            render_target: OnceLock::new(),
            blit_pipeline: OnceLock::new(),
            blit_bind_group: OnceLock::new(),
            lens_preview: None,
            importer: NativeImporter::default(),
            delivery: None,
            delivery_format,
            delivery_color: YuvColor::default(),
        })
    }

    // -----------------------------------------------------------------
    // Core accessors & live configuration
    // -----------------------------------------------------------------

    /// Output dimensions `(width, height)` in pixels.
    pub fn output_dims(&self) -> (u32, u32) {
        (self.viewport_size.width, self.viewport_size.height)
    }

    /// Short backend name for logs and diagnostics.
    pub fn name(&self) -> &'static str {
        "gpu"
    }

    /// Packed CPU format produced for encoding.
    pub fn delivery_format(&self) -> DeliveryFormat {
        self.delivery_format
    }

    pub(crate) fn gpu(&self) -> &GpuContext {
        &self.gpu
    }

    pub(crate) fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    pub(crate) fn projection(&self) -> &Projection {
        &self.calibration.projection
    }

    pub(crate) fn viewport_size(&self) -> &ViewportSize {
        &self.viewport_size
    }

    pub(crate) fn stream_layout(&self) -> &StreamLayout {
        &self.stream_layout
    }

    pub(crate) fn source_sizes(&self) -> &[(u32, u32)] {
        &self.stream_layout.stream_sizes
    }

    pub(crate) fn input_format(&self) -> InputFormat {
        self.input_format
    }

    pub(crate) fn source_full_range(&self) -> bool {
        self.color.full_range
    }

    pub(crate) fn render_target(&self) -> &wgpu::Texture {
        &self.output_target().0
    }

    pub(crate) fn apply_calibration(&mut self, calibration: Calibration) {
        self.calibration = calibration;
    }

    pub(crate) fn set_full_range(&mut self, full_range: bool) {
        self.color.full_range = full_range;
    }

    pub(crate) fn set_source_color(&mut self, color: YuvColor) {
        self.color = color;
        self.set_delivery_matrix(color.matrix);
    }

    pub(crate) fn set_show_seam_line(&mut self, show: bool) {
        self.show_seam_line = show;
    }

    pub(crate) fn set_output_chart_override(
        &mut self,
        chart: Option<SphericalMap>,
    ) -> Result<(), PipelineError> {
        if let Some(c) = chart {
            c.validate().map_err(|e| PipelineError::InvalidConfig {
                reason: e.to_string(),
            })?;
        }
        self.output_chart_override = chart;
        Ok(())
    }

    pub(crate) fn set_camera_rotations(&mut self, rotations: &[i32]) -> Result<(), PipelineError> {
        let mut codes = Vec::with_capacity(rotations.len());
        for &deg in rotations {
            codes.push(
                rotation_to_orientation(deg)
                    .map_err(|reason| PipelineError::InvalidConfig { reason })?,
            );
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
                        PipelineError::InvalidConfig {
                            reason: format!(
                                "camera {cam} tile incompatible with rotated stream {} ({h}x{w}): {e}",
                                binding.stream
                            ),
                        }
                    })?;
                }
            }
        }
        for (i, slot) in self.orientations.iter_mut().enumerate() {
            *slot = codes.get(i).copied().unwrap_or(0);
        }
        Ok(())
    }

    /// Resize output viewport and invalidate internal render target and delivery ring.
    pub(crate) fn resize(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        let limit = self.gpu.device().limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > limit || height > limit {
            log::warn!("resize({width}, {height}) ignored: dimensions must be in 1..={limit}");
            return None;
        }
        if self.delivery_format == DeliveryFormat::P010 {
            YuvConverter::validate_layout(&self.gpu, width, height, self.delivery_format).ok()?;
        }
        if (width, height) != (self.viewport_size.width, self.viewport_size.height) {
            self.render_target.take();
            self.blit_bind_group.take();
            self.delivery = None;
            self.viewport_size.width = width;
            self.viewport_size.height = height;
        }
        Some((width, height))
    }

    pub(crate) fn left_plane_views(
        &self,
    ) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
        plane_views(self.upload_textures(0))
    }

    pub(crate) fn right_plane_views(
        &self,
    ) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
        plane_views(self.upload_textures(1))
    }

    // -----------------------------------------------------------------
    // Synchronous stitch & host/imported frame rendering
    // -----------------------------------------------------------------

    /// Stitch one NV12 frame set to tightly packed RGBA bytes.
    pub fn stitch(
        &mut self,
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        let chart = self
            .output_chart_override
            .unwrap_or(SphericalMap::Perspective(pose));
        self.stitch_chart_nv12(planes, chart)
    }

    /// Render one NV12 frame set through any [`SphericalMap`] and read back RGBA bytes.
    pub(crate) fn stitch_chart_nv12(
        &mut self,
        planes: &[Nv12Planes<'_>],
        chart: SphericalMap,
    ) -> Result<Vec<u8>, StitchError> {
        chart
            .validate()
            .map_err(|e| StitchError::InvalidConfig(e.to_string()))?;
        if self.input_format != InputFormat::Nv12 {
            return Err(StitchError::InvalidConfig(format!(
                "stitch_chart_nv12() consumes NV12 planes but the executor was built for {:?} input",
                self.input_format
            )));
        }
        let cmd = self.render_chart_nv12(planes, chart)?;
        Ok(readback_rgba_sync(
            &self.gpu,
            self.render_target(),
            Some(cmd),
        )?)
    }

    pub(crate) fn render_chart_nv12(
        &mut self,
        cameras: &[Nv12Planes<'_>],
        chart: SphericalMap,
    ) -> Result<wgpu::CommandBuffer, PipelineError> {
        self.check_inputs(cameras.len(), InputFormat::Nv12)?;
        for stream in &mut self.streams {
            stream.uploaded = None;
        }
        for (camera, data) in cameras.iter().enumerate() {
            upload_nv12(&self.gpu, self.upload_textures(camera), data.y, data.uv)?;
        }
        Ok(self.draw_chart_batch(chart, None, self.color))
    }

    pub(crate) fn render_frame_set(
        &mut self,
        frames: &FrameSet,
        pose: RenderPose,
    ) -> Result<wgpu::CommandBuffer, PipelineError> {
        self.upload_frame_set(frames)?;
        Ok(self.draw_batch(None, pose, self.color))
    }

    pub(crate) fn render_frame_set_timed(
        &mut self,
        frames: &FrameSet,
        pose: RenderPose,
    ) -> Result<(wgpu::CommandBuffer, Duration, Duration), PipelineError> {
        let upload_t0 = Instant::now();
        self.upload_frame_set(frames)?;
        let upload = upload_t0.elapsed();
        let stitch_t0 = Instant::now();
        let cmd = self.draw_batch(None, pose, self.color);
        let stitch = stitch_t0.elapsed();
        Ok((cmd, upload, stitch))
    }

    /// Render camera-ordered Y/UV views without uploading or retaining input bindings.
    pub(crate) fn render_imported_views(
        &mut self,
        cameras: &[(&wgpu::TextureView, &wgpu::TextureView)],
        pose: RenderPose,
    ) -> Result<wgpu::CommandBuffer, PipelineError> {
        self.check_inputs(cameras.len(), InputFormat::Nv12)?;
        for (camera, (&(y, uv), &(width, height))) in cameras
            .iter()
            .zip(&self.stream_layout.stream_sizes)
            .enumerate()
        {
            let (y, uv) = (y.texture(), uv.texture());
            use wgpu::TextureFormat as F;
            let uv_size = match (y.format(), uv.format()) {
                (F::R8Unorm, F::Rg8Unorm) | (F::R16Unorm, F::Rg16Unorm) => {
                    Some((width / 2, height / 2))
                }
                (F::NV12, F::NV12) | (F::P010, F::P010) if y == uv => Some((width, height)),
                _ => None,
            };
            if (y.width(), y.height()) != (width, height)
                || uv_size != Some((uv.width(), uv.height()))
                || y.format() != cameras[0].0.texture().format()
                || [y, uv].iter().any(|t| {
                    t.dimension() != wgpu::TextureDimension::D2
                        || t.depth_or_array_layers() != 1
                        || t.mip_level_count() != 1
                        || t.sample_count() != 1
                        || !t.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                })
            {
                return Err(PipelineError::InvalidConfig {
                    reason: format!(
                        "camera {camera} requires matching {width}x{height} NV12/P010 plane views"
                    ),
                });
            }
        }
        let device = self.gpu.device();
        let groups: Vec<_> = cameras
            .iter()
            .map(|&(y, uv)| {
                video_bind_group(
                    device,
                    &self.texture_layout,
                    &self.sampler,
                    [y, uv, uv],
                    "imported_camera",
                )
            })
            .collect();
        let samples = match cameras[0].0.texture().format() {
            wgpu::TextureFormat::P010 | wgpu::TextureFormat::R16Unorm => YuvSampleFormat::P010,
            _ => YuvSampleFormat::Unorm8,
        };
        Ok(self.draw_batch(
            Some(&groups),
            pose,
            YuvColor {
                samples,
                ..self.color
            },
        ))
    }

    fn upload_frame_set(&mut self, frames: &FrameSet) -> Result<usize, PipelineError> {
        frames
            .validate_host_images(self.source_sizes())
            .map_err(|reason| PipelineError::InvalidConfig { reason })?;
        let mut uploads = 0;
        match frames {
            FrameSet::Yuv420p(cams) => {
                self.check_inputs(cams.len(), InputFormat::Yuv420p)?;
                for (camera, data) in cams.iter().enumerate() {
                    let identity = Arc::downgrade(data);
                    if matches!(&self.streams[camera].uploaded, Some(UploadedImage::Yuv420p(old)) if old.ptr_eq(&identity))
                    {
                        continue;
                    }
                    self.streams[camera].uploaded = None;
                    let planes = data.as_planes();
                    upload_yuv(
                        &self.gpu,
                        self.upload_textures(camera),
                        planes.y,
                        planes.u,
                        planes.v,
                    )?;
                    self.streams[camera].uploaded = Some(UploadedImage::Yuv420p(identity));
                    uploads += 1;
                }
                Ok(uploads)
            }
            FrameSet::Nv12(cams) => {
                self.check_inputs(cams.len(), InputFormat::Nv12)?;
                for (camera, data) in cams.iter().enumerate() {
                    let identity = Arc::downgrade(data);
                    if matches!(&self.streams[camera].uploaded, Some(UploadedImage::Nv12(old)) if old.ptr_eq(&identity))
                    {
                        continue;
                    }
                    self.streams[camera].uploaded = None;
                    let planes = data.as_planes();
                    upload_nv12(&self.gpu, self.upload_textures(camera), planes.y, planes.uv)?;
                    self.streams[camera].uploaded = Some(UploadedImage::Nv12(identity));
                    uploads += 1;
                }
                Ok(uploads)
            }
            _ => Err(PipelineError::UnsupportedFrameVariant {
                reason: "resident frames require their platform render path",
            }),
        }
    }

    fn check_inputs(&self, count: usize, format: InputFormat) -> Result<(), PipelineError> {
        let expected = self.stream_layout.stream_count();
        if count != expected || format != self.input_format {
            return Err(PipelineError::InvalidConfig {
                reason: format!(
                    "expected {expected} {:?} input stream(s), got {count} {format:?}",
                    self.input_format
                ),
            });
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Preview frames & single-camera lens preview
    // -----------------------------------------------------------------

    pub(crate) fn prepare_preview_frame(
        &mut self,
        frames: FrameSet,
        color: YuvColor,
        rotations: &[i32],
    ) -> Result<PreviewFrame, PipelineError> {
        self.importer.prepare_preview(
            &self.gpu,
            &self.stream_layout.stream_sizes,
            &self.texture_layout,
            &self.sampler,
            frames,
            color,
            rotations,
        )
    }

    #[cfg(test)]
    pub(crate) fn preview_plane_transfers(&self) -> usize {
        self.importer.preview_plane_transfers
    }

    pub(crate) fn draw_preview(
        &self,
        frame: &PreviewFrame,
        pose: RenderPose,
        target: Option<&wgpu::TextureView>,
    ) -> Result<wgpu::CommandBuffer, PipelineError> {
        frame.validate(self.gpu.device(), &self.stream_layout.stream_sizes)?;
        if let Some(view) = target {
            self.validate_target(view)?;
        }
        let chart = self
            .output_chart_override
            .unwrap_or(SphericalMap::Perspective(pose));
        Ok(self
            .encode_draw_chart_bound(chart, target, |i| frame.camera(i))
            .finish())
    }

    pub(crate) fn draw_preview_and_present(
        &self,
        frame: &PreviewFrame,
        pose: RenderPose,
        present_view: &wgpu::TextureView,
    ) -> Result<wgpu::CommandBuffer, PipelineError> {
        frame.validate(self.gpu.device(), &self.stream_layout.stream_sizes)?;
        self.validate_target(present_view)?;
        let chart = self
            .output_chart_override
            .unwrap_or(SphericalMap::Perspective(pose));
        let mut encoder = self.encode_draw_chart_bound(chart, None, |i| frame.camera(i));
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
            let mut pass = begin_clear_pass(&mut encoder, "present_blit_pass", present_view);
            pass.set_pipeline(blit_pipeline);
            pass.set_bind_group(0, blit_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        Ok(encoder.finish())
    }

    /// Render a single prepared camera through KB4 lens undistortion into a fresh
    /// sampleable `wgpu::Texture` with `output_size` independent of the source frame.
    pub(crate) fn render_lens_preview(
        &mut self,
        frame: &PreviewFrame,
        camera: usize,
        output_size: (u32, u32),
        lens: &Lens,
        output_format: wgpu::TextureFormat,
    ) -> Result<wgpu::Texture, PipelineError> {
        let device = self.gpu.device();
        let limit = device.limits().max_texture_dimension_2d;
        if output_size.0 == 0
            || output_size.1 == 0
            || output_size.0 > limit
            || output_size.1 > limit
        {
            return Err(PipelineError::InvalidConfig {
                reason: format!(
                    "lens preview output dimensions {}x{} must be in 1..={limit}",
                    output_size.0, output_size.1
                ),
            });
        }
        if lens.width == 0 || lens.height == 0 {
            return Err(PipelineError::InvalidConfig {
                reason: "lens preview requires non-zero lens dimensions".into(),
            });
        }
        let (texture_bind_group, sampling) = frame.lens_camera(device, camera)?;

        let w = lens.width as f32;
        let h = lens.height as f32;
        let uniforms = LensPreviewUniforms {
            intrinsics: [
                lens.fx as f32 / w,
                lens.fy as f32 / h,
                lens.cx as f32 / w,
                lens.cy as f32 / h,
            ],
            dist: [
                lens.distortion[0] as f32,
                lens.distortion[1] as f32,
                lens.distortion[2] as f32,
                lens.distortion[3] as f32,
            ],
            flags: sampling.flags(0),
            params: [lens.correction, 0.0, 0.0, 0.0],
        };

        let state = self.lens_preview.get_or_insert_with(|| {
            LensPreviewState::new(device, &self.texture_layout, &self.uniform_layout)
        });
        self.gpu
            .queue()
            .write_buffer(&state.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let output = create_texture_2d(
            device,
            "lens_preview_output",
            output_size,
            output_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let output_view = output.create_view(&Default::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lens_preview_encode"),
        });
        let pipeline = state.pipeline(device, output_format, sampling.extended());
        {
            let mut pass = begin_clear_pass(&mut encoder, "lens_preview_pass", &output_view);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, texture_bind_group, &[]);
            pass.set_bind_group(1, &state.uniform_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.gpu.queue().submit(Some(encoder.finish()));
        Ok(output)
    }

    #[cfg(test)]
    fn has_extended_lens_preview_pipeline(&self) -> bool {
        self.lens_preview
            .as_ref()
            .and_then(|s| s.pipelines.as_ref())
            .is_some_and(|p| p.extended.is_some())
    }

    // -----------------------------------------------------------------
    // Native lookahead staging & immediate imports
    // -----------------------------------------------------------------

    pub(crate) fn render_staged_slot(
        &mut self,
        slot: usize,
        pose: RenderPose,
    ) -> Result<wgpu::CommandBuffer, String> {
        let _ = (slot, pose);
        #[cfg(target_os = "linux")]
        {
            let groups = self.importer.vram_bind_groups(slot)?;
            self.check_inputs(groups.len(), InputFormat::Nv12)
                .map_err(|e| e.to_string())?;
            Ok(self.draw_batch(Some(groups), pose, self.color))
        }
        #[cfg(target_os = "windows")]
        {
            let views = self.importer.d3d11_slot_views(slot)?;
            let refs: Vec<_> = views.iter().map(|(y, uv)| (y, uv)).collect();
            self.render_imported_views(&refs, pose)
                .map_err(|e| e.to_string())
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        Err("staged lookahead rendering is unavailable on this platform".into())
    }

    pub(crate) fn staged_stereo_views(&self, slot: usize) -> Option<[[wgpu::TextureView; 2]; 2]> {
        self.importer.staged_stereo_views(slot)
    }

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
        pixel_format: GpuPixelFormat,
    ) -> Result<bool, String> {
        self.importer.prepare_immediate(
            &self.gpu,
            &self.stream_layout.stream_sizes,
            native,
            sequence,
            lookahead_frames,
            pixel_format,
        )
    }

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
        pixel_format: GpuPixelFormat,
    ) -> Result<Option<usize>, String> {
        self.importer.stage_for_lookahead(
            &self.gpu,
            &self.stream_layout.stream_sizes,
            native,
            sequence,
            lookahead_frames,
            pixel_format,
        )
    }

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
    ) -> Result<crate::gpu::importer::ImportedNative<'a>, String> {
        self.importer.import_for_render(
            &self.gpu,
            &self.stream_layout.stream_sizes,
            native,
            sequence,
        )
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn stage_textures_to_pool(
        &mut self,
        cameras: &[(&wgpu::Texture, &wgpu::Texture)],
    ) -> Result<Option<usize>, String> {
        self.importer.stage_textures_to_pool(&self.gpu, cameras)
    }

    pub(crate) fn create_lookahead_pool(
        &mut self,
        slots: usize,
        pixel_format: GpuPixelFormat,
    ) -> Result<(), String> {
        self.importer.create_lookahead_pool(
            &self.gpu,
            &self.stream_layout.stream_sizes,
            &self.texture_layout,
            &self.sampler,
            slots,
            pixel_format,
        )
    }

    pub(crate) fn release_pool_slot(&mut self, slot: usize) {
        self.importer.release_staged_slot(slot);
    }

    pub(crate) fn finish_native_run(&mut self) -> Result<(), String> {
        self.importer.finish_run()
    }

    // -----------------------------------------------------------------
    // Packed YUV delivery (encoders, preview taps)
    // -----------------------------------------------------------------

    pub(crate) fn delivery_matrix_differs(&self, matrix: YuvMatrix) -> bool {
        self.delivery.is_some() && self.delivery_color != YuvColor::delivery(matrix)
    }

    pub(crate) fn set_delivery_matrix(&mut self, matrix: YuvMatrix) {
        let delivery = YuvColor::delivery(matrix);
        if self.delivery_color != delivery {
            self.delivery = None;
            self.delivery_color = delivery;
        }
    }

    fn delivery_dims(&self) -> (u32, u32) {
        self.delivery_format
            .viewport_dims(self.viewport_size.width, self.viewport_size.height)
    }

    pub(crate) fn prepare_delivery(&mut self) -> Result<(), YuvConvertError> {
        if self.delivery.is_none() {
            let (w, h) = self.delivery_dims();
            if (self.viewport_size.width, self.viewport_size.height) != (w, h) {
                log::info!(
                    "GpuExecutor: NV12 delivery rounds {}x{} viewport to {w}x{h}",
                    self.viewport_size.width,
                    self.viewport_size.height
                );
            }
            let converter = YuvConverter::with_format(
                &self.gpu,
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

    pub(crate) fn convert_delivery(
        &mut self,
        render_commands: wgpu::CommandBuffer,
        pts_us: Option<i64>,
    ) -> Result<Option<OutputFrame<'_>>, YuvConvertError> {
        self.prepare_delivery()?;
        let _ = self.output_target();
        let dims = self.delivery_dims();
        let format = self.delivery_format;
        let render_target = &self.render_target.get().expect("initialized above").0;
        let gpu = &self.gpu;
        let delivery = self.delivery.as_mut().expect("created above");
        let data = delivery
            .converter
            .convert_and_readback(gpu, render_target, render_commands)?;
        delivery.pending_pts.push_back(pts_us);
        Ok(data.map(|data| delivery_frame(data, dims, format, &mut delivery.pending_pts)))
    }

    pub(crate) fn flush_delivery(&mut self) -> Result<Option<OutputFrame<'_>>, YuvConvertError> {
        let dims = self.delivery_dims();
        let format = self.delivery_format;
        let gpu = &self.gpu;
        match self.delivery.as_mut() {
            Some(delivery) => {
                let data = delivery.converter.flush_pending(gpu)?;
                Ok(data.map(|data| delivery_frame(data, dims, format, &mut delivery.pending_pts)))
            }
            None => Ok(None),
        }
    }

    pub(crate) fn discard_delivery(&mut self) {
        self.delivery = None;
    }

    // -----------------------------------------------------------------
    // Internal wgpu rendering machinery
    // -----------------------------------------------------------------

    fn video_pipeline(&self, extended: bool) -> &wgpu::RenderPipeline {
        if !extended {
            return &self.video_pipeline;
        }
        self.extended_pipeline.get_or_init(|| {
            fullscreen_pipeline(
                self.gpu.device(),
                "stitch_render_pipeline",
                &self.video_layout,
                &self.video_shader,
                self.video_program.vs_entry,
                self.video_program.fs_entry,
                self.output_format,
                Some(self.video_program.blend),
                video_compilation_options(true),
            )
        })
    }

    fn upload_textures(&self, stream: usize) -> &PlaneTextures {
        let stream = &self.streams[stream];
        stream.planes.get_or_init(|| {
            use wgpu::TextureFormat::{R8Unorm, Rg8Unorm, Rgba8Unorm};
            let (width, height) = stream.size;
            let device = self.gpu.device();
            let [y_texture, u_texture, v_texture] = match self.input_format {
                InputFormat::Yuv420p => [
                    video_plane(device, width, height, R8Unorm),
                    video_plane(device, width / 2, height / 2, R8Unorm),
                    video_plane(device, width / 2, height / 2, R8Unorm),
                ],
                InputFormat::Nv12 => [
                    video_plane(device, width, height, R8Unorm),
                    video_plane(device, width / 2, height / 2, Rg8Unorm),
                    video_plane(device, 1, 1, R8Unorm),
                ],
                InputFormat::Rgba => [
                    video_plane(device, width, height, Rgba8Unorm),
                    video_plane(device, 1, 1, R8Unorm),
                    video_plane(device, 1, 1, R8Unorm),
                ],
            };
            let views = [&y_texture, &u_texture, &v_texture]
                .map(|texture| texture.create_view(&Default::default()));
            let texture_bind_group = video_bind_group(
                device,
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

    fn output_target(&self) -> &(wgpu::Texture, wgpu::TextureView) {
        self.render_target.get_or_init(|| {
            let texture = create_texture_2d(
                self.gpu.device(),
                "render_target",
                (self.viewport_size.width, self.viewport_size.height),
                self.output_format,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let view = texture.create_view(&Default::default());
            (texture, view)
        })
    }

    fn validate_target(&self, view: &wgpu::TextureView) -> Result<(), PipelineError> {
        let texture = view.texture();
        if texture.width() != self.viewport_size.width
            || texture.height() != self.viewport_size.height
            || texture.dimension() != wgpu::TextureDimension::D2
            || texture.depth_or_array_layers() != 1
            || texture.mip_level_count() != 1
            || texture.sample_count() != 1
            || !texture
                .usage()
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            || crate::render::strip_srgb(texture.format())
                != crate::render::strip_srgb(self.output_format)
        {
            return Err(PipelineError::InvalidConfig {
                reason: "render target must match the configured viewport and output format".into(),
            });
        }
        Ok(())
    }

    fn draw_batch(
        &self,
        groups: Option<&[wgpu::BindGroup]>,
        pose: RenderPose,
        color: YuvColor,
    ) -> wgpu::CommandBuffer {
        let chart = self
            .output_chart_override
            .unwrap_or(SphericalMap::Perspective(pose));
        self.draw_chart_batch(chart, groups, color)
    }

    fn draw_chart_batch(
        &self,
        chart: SphericalMap,
        groups: Option<&[wgpu::BindGroup]>,
        color: YuvColor,
    ) -> wgpu::CommandBuffer {
        self.encode_draw_chart_bound(chart, None, |i| {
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
        .finish()
    }

    fn encode_draw_chart_bound<'a>(
        &self,
        chart: SphericalMap,
        target_view: Option<&wgpu::TextureView>,
        camera: impl Fn(usize) -> (&'a wgpu::BindGroup, VideoSampling),
    ) -> wgpu::CommandEncoder {
        let aspect = f64::from(self.viewport_size.width) / f64::from(self.viewport_size.height);
        let target_view = target_view.unwrap_or_else(|| &self.output_target().1);
        let draw_count =
            if chart.validate().is_err() {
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
                match &self.calibration.projection {
                    Projection::CameraRig(rig) => {
                        let (cam_count, cams_gpu) = {
                            let mut guard = self
                                .rig_cache
                                .lock()
                                .unwrap_or_else(|poison| poison.into_inner());
                            let hit = guard.as_ref().is_some_and(|c| {
                                c.cameras == rig.cameras
                                    && c.lenses == self.calibration.lenses
                                    && c.framing == self.calibration.framing
                            });
                            if !hit {
                                let (cam_count, cams) = rig.build_rig_cams_gpu(
                                    &self.calibration.lenses,
                                    &self.calibration.framing,
                                );
                                *guard = Some(CachedRigGpu {
                                    cameras: rig.cameras.clone(),
                                    lenses: self.calibration.lenses.clone(),
                                    framing: self.calibration.framing,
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
                                CameraBinding {
                                    stream: i.min(self.streams.len() - 1),
                                    rect: None,
                                },
                            );
                            let s = binding.stream.min(self.streams.len() - 1);
                            let sampling = camera(s).1;
                            let disp = displayed_size(s, sampling.orientation);
                            let (uv_xform, uv_clamp) = binding.gpu_uv_transform(disp);
                            let uniform =
                                crate::projection::camera_rig::CameraRigUniforms::for_camera(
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
                            self.gpu.queue().write_buffer(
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
                        let in_map = self
                            .calibration
                            .projection
                            .mono_map()
                            .expect("non-rig projection is mono");
                        let binding =
                            self.stream_layout
                                .cameras
                                .first()
                                .copied()
                                .unwrap_or(CameraBinding {
                                    stream: 0,
                                    rect: None,
                                });
                        let s = binding.stream.min(self.streams.len() - 1);
                        let sampling = camera(s).1;
                        let disp = displayed_size(s, sampling.orientation);
                        let (uv_xform, uv_clamp) = binding.gpu_uv_transform(disp);
                        let u = in_map.mono_gpu_uniforms(
                            &self.calibration.framing,
                            chart,
                            aspect,
                            [1.0, 1.0, 1.0, 0.0],
                            [0.0; 4],
                            sampling.flags(0),
                            uv_xform,
                            uv_clamp,
                        );
                        self.gpu.queue().write_buffer(
                            &self.uniform_slots[0].uniform_buffer,
                            0,
                            bytemuck::bytes_of(&u),
                        );
                        1
                    }
                }
            };

        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("stitch_frame"),
                });
        let pipeline = self.video_pipeline((0..self.streams.len()).any(|i| camera(i).1.extended()));
        {
            let mut pass = begin_clear_pass(&mut encoder, "stitch_pass", target_view);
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

    fn blit_pipeline(&self) -> &(wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        self.blit_pipeline.get_or_init(|| {
            let device = self.gpu.device();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("present_blit_shader"),
                source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("present_blit_pipeline_layout"),
                bind_group_layouts: &[&layout],
                immediate_size: 0,
            });
            let pipeline = fullscreen_pipeline(
                device,
                "present_blit_pipeline",
                &pipeline_layout,
                &shader,
                "vs_blit",
                "fs_blit",
                self.output_format,
                None,
                Default::default(),
            );
            (layout, pipeline)
        })
    }

    fn blit_bind_group(&self) -> &wgpu::BindGroup {
        self.blit_bind_group.get_or_init(|| {
            let (layout, _) = self.blit_pipeline();
            let (_, view) = self.output_target();
            self.gpu
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("present_blit_bind_group"),
                    layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    }],
                })
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
    fragment_options: wgpu::PipelineCompilationOptions<'_>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs_entry),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs_entry),
            compilation_options: fragment_options,
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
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

fn begin_clear_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &str,
    view: &'a wgpu::TextureView,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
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
    })
}

fn create_texture_2d(
    device: &wgpu::Device,
    label: &str,
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn plane_views(plane: &PlaneTextures) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
    (
        plane.y_texture.create_view(&Default::default()),
        plane.u_texture.create_view(&Default::default()),
        plane.v_texture.create_view(&Default::default()),
    )
}

fn upload_yuv(
    gpu: &GpuContext,
    plane: &PlaneTextures,
    y: &[u8],
    u: &[u8],
    v: &[u8],
) -> Result<(), RenderError> {
    let (w, h) = (plane.y_texture.width(), plane.y_texture.height());
    let (uv_w, uv_h) = (w / 2, h / 2);
    for (data, expected) in [
        (y, (w * h) as usize),
        (u, (uv_w * uv_h) as usize),
        (v, (uv_w * uv_h) as usize),
    ] {
        if data.len() != expected {
            return Err(RenderError::FrameSizeMismatch {
                expected,
                actual: data.len(),
            });
        }
    }
    write_video_plane(gpu, &plane.y_texture, y, w);
    write_video_plane(gpu, &plane.u_texture, u, uv_w);
    write_video_plane(gpu, &plane.v_texture, v, uv_w);
    Ok(())
}

fn upload_nv12(
    gpu: &GpuContext,
    plane: &PlaneTextures,
    y: &[u8],
    uv: &[u8],
) -> Result<(), RenderError> {
    let (w, h) = (plane.y_texture.width(), plane.y_texture.height());
    let (uv_w, uv_h) = (w / 2, h / 2);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stitch::test_support::{calib, gpu_or_skip, gpu_with_test_limits};

    fn test_exec(gpu: &GpuContext, format: InputFormat) -> GpuExecutor {
        let cal = Calibration::new(
            vec![Lens::flat(64, 32); 2],
            crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        GpuExecutor::new(
            gpu.clone(),
            GpuExecutorConfig {
                viewport_size: ViewportSize {
                    width: 64,
                    height: 32,
                },
                ..GpuExecutorConfig::new(cal, vec![(64, 32); 2], format)
            },
        )
        .unwrap()
    }

    fn test_frames(format: InputFormat, value: u8) -> FrameSet {
        if format == InputFormat::Yuv420p {
            FrameSet::Yuv420p(
                (0..2)
                    .map(|_| {
                        Arc::new(Yuv420pData {
                            size: (64, 32),
                            y: vec![value; 64 * 32],
                            u: vec![128; 32 * 16],
                            v: vec![128; 32 * 16],
                        })
                    })
                    .collect(),
            )
        } else {
            FrameSet::Nv12(
                (0..2)
                    .map(|_| {
                        Arc::new(Nv12Data {
                            size: (64, 32),
                            y: vec![value; 64 * 32],
                            uv: vec![128; 64 * 16],
                        })
                    })
                    .collect(),
            )
        }
    }

    fn readback(exec: &GpuExecutor, cmd: wgpu::CommandBuffer) -> Vec<u8> {
        readback_rgba_sync(exec.gpu(), exec.render_target(), Some(cmd)).unwrap()
    }

    #[test]
    fn internal_output_is_lazy_and_only_size_changes_invalidate_it() {
        let Some(gpu) = gpu_or_skip() else { return };
        let mut exec = GpuExecutor::new(
            gpu,
            GpuExecutorConfig {
                viewport_size: ViewportSize {
                    width: 80,
                    height: 48,
                },
                ..GpuExecutorConfig::new(calib(64, 32), vec![(64, 32); 2], InputFormat::Nv12)
            },
        )
        .unwrap();
        assert!(exec.render_target.get().is_none());
        assert_eq!(exec.resize(48, 80), Some((48, 80)));
        assert!(exec.render_target.get().is_none());
        assert_eq!(
            (exec.render_target().width(), exec.render_target().height()),
            (48, 80)
        );
        let retained = exec.render_target().clone();
        assert_eq!(exec.resize(48, 80), Some((48, 80)));
        assert_eq!(exec.render_target(), &retained);
        assert_eq!(exec.resize(128, 72), Some((128, 72)));
        assert!(exec.render_target.get().is_none());
        assert_ne!(exec.render_target(), &retained);
        assert_eq!(
            (exec.render_target().width(), exec.render_target().height()),
            (128, 72)
        );
        assert_eq!(std::mem::size_of::<LensPreviewUniforms>(), 64);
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
    }

    #[test]
    fn repeated_host_frames_remain_correct_after_mutation_and_borrowed_uploads() {
        let Some(gpu) = gpu_or_skip() else { return };
        for format in [InputFormat::Yuv420p, InputFormat::Nv12] {
            let mut exec = test_exec(&gpu, format);
            let mut input = test_frames(format, 90);
            assert_eq!(exec.upload_frame_set(&input).unwrap(), 2);
            assert_eq!(exec.upload_frame_set(&input).unwrap(), 0);
            let render = |exec: &mut GpuExecutor, f: &FrameSet| {
                let cmd = exec.render_frame_set(f, RenderPose::default()).unwrap();
                readback(exec, cmd)
            };
            let original = render(&mut exec, &input);
            assert!(original.chunks_exact(4).any(|rgba| rgba[0] > 16));
            assert_eq!(exec.upload_frame_set(&input).unwrap(), 0);
            assert_eq!(render(&mut exec, &input), original);

            if let FrameSet::Nv12(cameras) = test_frames(format, 180) {
                let pose = RenderPose::default();
                let left = cameras[0].as_planes();
                let right = cameras[1].as_planes();
                let cmd = exec
                    .render_chart_nv12(&[left, right], SphericalMap::Perspective(pose))
                    .unwrap();
                assert!(exec.streams.iter().all(|s| s.uploaded.is_none()));
                assert_ne!(readback(&exec, cmd), original);
                assert_eq!(exec.upload_frame_set(&input).unwrap(), 2);
                assert_eq!(render(&mut exec, &input), original);

                let invalid = Nv12Planes { uv: &[], ..right };
                assert!(
                    exec.render_chart_nv12(&[left, invalid], SphericalMap::Perspective(pose))
                        .is_err()
                );
                assert_eq!(render(&mut exec, &input), original);
            }

            let mut invalid = test_frames(format, 180);
            match &mut invalid {
                FrameSet::Yuv420p(cams) => Arc::make_mut(&mut cams[1]).y.clear(),
                FrameSet::Nv12(cams) => Arc::make_mut(&mut cams[1]).y.clear(),
                _ => unreachable!(),
            }
            assert!(
                exec.render_frame_set(&invalid, RenderPose::default())
                    .is_err()
            );
            assert_eq!(exec.upload_frame_set(&input).unwrap(), 0);
            assert_eq!(render(&mut exec, &input), original);

            match &mut input {
                FrameSet::Yuv420p(cams) => {
                    assert!(Arc::get_mut(&mut cams[1]).is_none());
                    Arc::make_mut(&mut cams[1]).y.fill(160);
                }
                FrameSet::Nv12(cams) => {
                    assert!(Arc::get_mut(&mut cams[1]).is_none());
                    Arc::make_mut(&mut cams[1]).y.fill(160);
                }
                _ => unreachable!(),
            }
            assert_eq!(exec.upload_frame_set(&input).unwrap(), 1);
            let changed = render(&mut exec, &input);
            assert_ne!(changed, original);
            assert_eq!(exec.upload_frame_set(&input).unwrap(), 0);
            assert_eq!(render(&mut exec, &input), changed);

            drop(input);
            assert!(exec.streams.iter().all(|s| match &s.uploaded {
                Some(UploadedImage::Yuv420p(weak)) => weak.upgrade().is_none(),
                Some(UploadedImage::Nv12(weak)) => weak.upgrade().is_none(),
                None => false,
            }));
            let fresh = test_frames(format, 90);
            assert_eq!(exec.upload_frame_set(&fresh).unwrap(), 2);
            assert_eq!(render(&mut exec, &fresh), original);
        }
    }

    #[test]
    fn sampled_nv12_and_p010_match_independent_color_vectors() {
        use crate::render::color::tests::{P010_VECTORS, RGB_PATCHES, vectors};

        let Some(gpu) = gpu_or_skip() else { return };
        let mut exec = test_exec(&gpu, InputFormat::Nv12);
        let assert_center = |rgba: &[u8], expected: [u8; 3]| {
            let center = (16 * 64 + 32) * 4;
            let rgb = &rgba[center..center + 3];
            assert!(
                rgb.iter().zip(expected).all(|(&a, b)| a.abs_diff(b) <= 2),
                "{rgb:?} vs {expected:?}"
            );
        };
        for (color, codes) in vectors() {
            exec.set_source_color(color);
            for ([y, cb, cr], rgb) in codes.into_iter().zip(RGB_PATCHES) {
                let y = [y; 64 * 32];
                let uv = [cb, cr].repeat(32 * 16);
                let input = Nv12Planes { y: &y, uv: &uv };
                let cmd = exec
                    .render_chart_nv12(
                        &[input; 2],
                        SphericalMap::Perspective(RenderPose::default()),
                    )
                    .unwrap();
                assert_center(&readback(&exec, cmd), rgb);
            }
        }

        if !gpu
            .device()
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            return;
        }
        let y_plane = video_plane(gpu.device(), 64, 32, wgpu::TextureFormat::R16Unorm);
        let uv_plane = video_plane(gpu.device(), 32, 16, wgpu::TextureFormat::Rg16Unorm);
        let y_view = y_plane.create_view(&Default::default());
        let uv_view = uv_plane.create_view(&Default::default());
        for (full_range, [y, cb, cr], rgb) in P010_VECTORS {
            exec.set_source_color(YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                full_range,
                ..Default::default()
            });
            write_video_plane(
                &gpu,
                &y_plane,
                bytemuck::cast_slice(&[y << 6; 64 * 32]),
                128,
            );
            write_video_plane(
                &gpu,
                &uv_plane,
                bytemuck::cast_slice(&[cb << 6, cr << 6].repeat(32 * 16)),
                128,
            );
            let cmd = exec
                .render_imported_views(&[(&y_view, &uv_view); 2], RenderPose::default())
                .unwrap();
            assert_center(&readback(&exec, cmd), rgb);
        }
    }

    #[test]
    fn camera_dimensions_respect_the_consumers_device_limits() {
        let limits = wgpu::Limits {
            max_texture_dimension_2d: 128,
            ..wgpu::Limits::downlevel_defaults()
        };
        let Some(gpu) = gpu_with_test_limits(limits) else {
            return;
        };
        let config = |sizes, format| GpuExecutorConfig {
            viewport_size: ViewportSize {
                width: 64,
                height: 32,
            },
            ..GpuExecutorConfig::new(calib(64, 32), sizes, format)
        };
        for format in [InputFormat::Nv12, InputFormat::Yuv420p, InputFormat::Rgba] {
            for camera in 0..2 {
                for oversized in [(130, 32), (64, 130)] {
                    let mut sizes = vec![(64, 32); 2];
                    sizes[camera] = oversized;
                    let Err(error) = GpuExecutor::new(gpu.clone(), config(sizes, format)) else {
                        panic!("oversized camera accepted")
                    };
                    assert!(
                        error.to_string().contains("device texture dimension limit"),
                        "{error}"
                    );
                }
            }
            assert!(
                GpuExecutor::new(gpu.clone(), config(vec![(128, 32), (64, 128)], format)).is_ok()
            );
        }
    }

    fn lens_preview_exec(gpu: &GpuContext, src_size: (u32, u32)) -> GpuExecutor {
        let cal = Calibration::new(
            vec![Lens::flat(src_size.0, src_size.1)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        GpuExecutor::new(
            gpu.clone(),
            GpuExecutorConfig {
                viewport_size: ViewportSize {
                    width: src_size.0,
                    height: src_size.1,
                },
                ..GpuExecutorConfig::new(cal, vec![src_size], InputFormat::Yuv420p)
            },
        )
        .unwrap()
    }

    fn render_landmark_rgba(
        exec: &mut GpuExecutor,
        src_size: (u32, u32),
        out_size: (u32, u32),
        lens: &Lens,
        (sx, sy): (i32, i32),
        radius: i32,
    ) -> (Vec<u8>, f64, [f64; 2]) {
        let (sw, sh) = src_size;
        let mut y = vec![16u8; (sw * sh) as usize];
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy <= radius * radius {
                    y[((sy + dy) as u32 * sw + (sx + dx) as u32) as usize] = 235;
                }
            }
        }
        let chroma = vec![128u8; (sw * sh / 4) as usize];
        let frame = exec
            .prepare_preview_frame(
                FrameSet::Yuv420p(vec![
                    Yuv420pData {
                        size: src_size,
                        y,
                        u: chroma.clone(),
                        v: chroma,
                    }
                    .into(),
                ]),
                Default::default(),
                &[0; 2],
            )
            .unwrap();
        let output = exec
            .render_lens_preview(&frame, 0, out_size, lens, wgpu::TextureFormat::Rgba8Unorm)
            .unwrap();
        assert_eq!((output.width(), output.height()), out_size);
        let rgba = readback_rgba_sync(exec.gpu(), &output, None).unwrap();
        let (mut weight, mut center) = (0.0, [0.0, 0.0]);
        for (idx, px) in rgba.chunks_exact(4).enumerate() {
            let c = f64::from(px[0].saturating_sub(32));
            weight += c;
            center[0] += (idx % out_size.0 as usize) as f64 * c;
            center[1] += (idx / out_size.0 as usize) as f64 * c;
        }
        (rgba, weight, [center[0] / weight, center[1] / weight])
    }

    #[test]
    fn source_points_follow_rendered_landmarks_at_each_correction_strength() {
        let Some(gpu) = gpu_or_skip() else { return };
        let (width, height) = (256_u32, 144_u32);
        let mut exec = lens_preview_exec(&gpu, (width, height));
        let lens = Lens::fisheye(
            1024,
            576,
            580.0,
            550.0,
            490.0,
            300.0,
            [0.2, -0.06, 0.015, -0.001],
        );
        let folded = Lens::fisheye(
            3840,
            2880,
            1500.0,
            1500.0,
            1920.0,
            1440.0,
            [0.5, 0.0, -0.08, 0.0],
        );
        for (mut lens, corrections, points) in [
            (
                lens,
                &[0.0, 0.35, 1.0][..],
                [(48, 32), (130, 80), (208, 114)],
            ),
            (folded, &[1.0][..], [(16, 12), (130, 80), (240, 132)]),
        ] {
            for &correction in corrections {
                lens.correction = correction;
                for (sx, sy) in points {
                    let point = [
                        (f64::from(sx) + 0.5) / f64::from(width),
                        (f64::from(sy) + 0.5) / f64::from(height),
                    ];
                    let (u, v) = crate::lens::inverse_fisheye(point[0], point[1], &lens).unwrap();
                    let mapped = [(u + 0.5) * 0.5, (v + 0.5) * 0.5];
                    let (_, weight, actual) = render_landmark_rgba(
                        &mut exec,
                        (width, height),
                        (width, height),
                        &lens,
                        (sx, sy),
                        3,
                    );
                    assert!(weight > 100.0, "rendered landmark disappeared");
                    for (axis, extent) in [width, height].into_iter().enumerate() {
                        let expected = mapped[axis] * f64::from(extent) - 0.5;
                        assert!(
                            (expected - actual[axis]).abs() < 0.75,
                            "correction={correction}, source={point:?}, axis={axis}: mapped {expected}, rendered {}",
                            actual[axis]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn lens_preview_initializes_extended_pipeline_only_for_extended_color() {
        let Some(gpu) = gpu_or_skip() else { return };
        let mut exec = lens_preview_exec(&gpu, (8, 8));
        let image = Arc::new(Yuv420pData {
            size: (8, 8),
            y: vec![160; 64],
            u: vec![128; 16],
            v: vec![128; 16],
        });
        let lens = Lens::flat(8, 8);
        for color in [
            YuvColor::default(),
            YuvColor::delivery(YuvMatrix::Bt2020Ncl),
        ] {
            let frame = exec
                .prepare_preview_frame(FrameSet::Yuv420p(vec![image.clone()]), color, &[0; 2])
                .unwrap();
            exec.render_lens_preview(&frame, 0, (8, 8), &lens, wgpu::TextureFormat::Rgba8Unorm)
                .unwrap();
            assert_eq!(
                exec.has_extended_lens_preview_pipeline(),
                crate::render::color::yuv_flags(color) != 0
            );
        }
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    #[test]
    fn renders_downscaled_output_from_larger_source_frame_and_rejects_bad_camera() {
        let Some(gpu) = gpu_or_skip() else { return };
        let (src, out) = ((256_u32, 144_u32), (128_u32, 72_u32));
        let mut exec = lens_preview_exec(&gpu, src);
        let lens = Lens::fisheye(
            src.0,
            src.1,
            145.0,
            140.0,
            122.0,
            75.0,
            [0.2, -0.06, 0.015, -0.001],
        );
        let frame = exec
            .prepare_preview_frame(
                FrameSet::Yuv420p(vec![
                    Yuv420pData {
                        size: src,
                        y: vec![16; (src.0 * src.1) as usize],
                        u: vec![128; (src.0 * src.1 / 4) as usize],
                        v: vec![128; (src.0 * src.1 / 4) as usize],
                    }
                    .into(),
                ]),
                Default::default(),
                &[0; 2],
            )
            .unwrap();
        assert!(matches!(
            exec.render_lens_preview(&frame, 1, out, &lens, wgpu::TextureFormat::Rgba8Unorm),
            Err(PipelineError::InvalidConfig { .. })
        ));
        assert!(matches!(
            exec.render_lens_preview(
                &frame,
                0,
                (0, out.1),
                &lens,
                wgpu::TextureFormat::Rgba8Unorm
            ),
            Err(PipelineError::InvalidConfig { .. })
        ));

        let (sx, sy) = (64_i32, 36_i32);
        let (u, v) = crate::lens::inverse_fisheye(
            (f64::from(sx) + 0.5) / f64::from(src.0),
            (f64::from(sy) + 0.5) / f64::from(src.1),
            &lens,
        )
        .unwrap();
        let mapped = [(u + 0.5) * 0.5, (v + 0.5) * 0.5];
        let (rgba, weight, actual) = render_landmark_rgba(&mut exec, src, out, &lens, (sx, sy), 4);
        assert!(weight > 50.0, "downscaled landmark disappeared");
        for (axis, extent) in [out.0, out.1].into_iter().enumerate() {
            let expected = mapped[axis] * f64::from(extent) - 0.5;
            assert!(
                (expected - actual[axis]).abs() < 0.75,
                "downscaled axis={axis}: mapped {expected}, rendered {}",
                actual[axis]
            );
        }
        let bg = (((out.1 / 2) * out.0 + out.0 / 2) * 4) as usize;
        assert!(
            rgba[bg] < 40,
            "expected dark background at center, got {}",
            rgba[bg]
        );
    }
}
